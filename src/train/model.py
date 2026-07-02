from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from data.io import as_path, ensure_parent, load_params, read_frame
from report.search import make_search_report


NATIVE_CATEGORICAL_FEATURES = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "poutcome",
]

MODEL_REGISTRY = {
    "logistic_regression": LogisticRegression,
    "svm": SVC,
    "dummy_classifier": DummyClassifier,
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "catboost": "catboost_native",
    "lightgbm": "lightgbm_native",
    "xgboost": "xgboost_native",
}


def build_cv(config: dict[str, Any], random_state: int) -> StratifiedKFold:
    return StratifiedKFold(
        n_splits=config["n_splits"],
        shuffle=config["shuffle"],
        random_state=random_state,
    )


def get_feature_columns(frame: pd.DataFrame, data_config: dict[str, Any]) -> list[str]:
    excluded = {data_config["target_column"], data_config["id_column"]}
    return [column for column in frame.columns if column not in excluded]


def get_column_types(frame: pd.DataFrame, feature_columns: list[str]) -> tuple[list[str], list[str]]:
    categorical = frame[feature_columns].select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric = [column for column in feature_columns if column not in categorical]
    return numeric, categorical


def build_preprocessor(config: dict[str, Any], numeric_columns: list[str], categorical_columns: list[str]) -> ColumnTransformer:
    numeric_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy=config["numeric_imputer_strategy"])),
    ]
    if config.get("scale_numeric", False):
        numeric_steps.append(("scaler", StandardScaler()))

    if config.get("encode_categorical", "onehot") == "ordinal":
        categorical_encoder: Any = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-1,
        )
    else:
        categorical_encoder = OneHotEncoder(
            handle_unknown=config["handle_unknown"],
            sparse_output=config["sparse_output"],
        )

    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(steps=numeric_steps), numeric_columns),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy=config["categorical_imputer_strategy"])),
                        ("encoder", categorical_encoder),
                    ]
                ),
                categorical_columns,
            ),
        ],
        sparse_threshold=config.get("sparse_threshold", 0.3),
    )


class NativeCategoryPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        categorical_features: list[str],
        numeric_features: list[str],
        category_fill_value: str = "missing",
        numeric_fill_value: float = -1.0,
    ):
        self.categorical_features = categorical_features
        self.numeric_features = numeric_features
        self.category_fill_value = category_fill_value
        self.numeric_fill_value = numeric_fill_value

    def fit(self, x: pd.DataFrame, y: pd.Series | None = None) -> NativeCategoryPreprocessor:
        self.category_levels_ = {}
        for column in self.categorical_features:
            values = x[column].fillna(self.category_fill_value).astype(str)
            categories = pd.Index(pd.unique(values), dtype="object")
            if self.category_fill_value not in categories:
                categories = categories.insert(len(categories), self.category_fill_value)
            self.category_levels_[column] = categories
        self.feature_names_in_ = np.asarray([*self.categorical_features, *self.numeric_features], dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        prepared = pd.DataFrame(index=x.index)
        for column in self.categorical_features:
            categories = self.category_levels_[column]
            values = x[column].fillna(self.category_fill_value).astype(str)
            values = values.where(values.isin(categories), self.category_fill_value)
            prepared[column] = pd.Categorical(values, categories=categories)
        for column in self.numeric_features:
            prepared[column] = pd.to_numeric(x[column], errors="coerce").fillna(self.numeric_fill_value)
        return prepared[self.feature_names_in_.tolist()]


class CatBoostFramePreprocessor(NativeCategoryPreprocessor):
    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        prepared = super().transform(x)
        for column in self.categorical_features:
            prepared[column] = prepared[column].astype("object")
        return prepared


class CatBoostNativeClassifier(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        cat_features: list[str] | None = None,
        iterations: int = 200,
        depth: int = 6,
        learning_rate: float = 0.05,
        l2_leaf_reg: float = 3.0,
        loss_function: str = "Logloss",
        eval_metric: str = "AUC",
        random_seed: int = 42,
        thread_count: int = -1,
        verbose: bool = False,
        allow_writing_files: bool = False,
    ):
        self.cat_features = cat_features
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.l2_leaf_reg = l2_leaf_reg
        self.loss_function = loss_function
        self.eval_metric = eval_metric
        self.random_seed = random_seed
        self.thread_count = thread_count
        self.verbose = verbose
        self.allow_writing_files = allow_writing_files

    def fit(self, x: pd.DataFrame, y: pd.Series) -> CatBoostNativeClassifier:
        from catboost import CatBoostClassifier, Pool

        train_pool = Pool(x, label=y, cat_features=self.cat_features or [])
        self.model_ = CatBoostClassifier(
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            l2_leaf_reg=self.l2_leaf_reg,
            loss_function=self.loss_function,
            eval_metric=self.eval_metric,
            random_seed=self.random_seed,
            thread_count=self.thread_count,
            verbose=self.verbose,
            allow_writing_files=self.allow_writing_files,
        )
        self.model_.fit(train_pool)
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        from catboost import Pool

        return self.model_.predict_proba(Pool(x, cat_features=self.cat_features or []))

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(x)[:, 1] >= 0.5).astype(int)


class LightGBMNativeClassifier(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        objective: str = "binary",
        metric: str = "auc",
        verbosity: int = -1,
        random_state: int = 42,
        n_jobs: int = -1,
        n_estimators: int = 200,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        max_depth: int = -1,
        min_child_samples: int = 20,
        subsample: float = 1.0,
        colsample_bytree: float = 1.0,
        reg_lambda: float = 0.0,
    ):
        self.objective = objective
        self.metric = metric
        self.verbosity = verbosity
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda

    def fit(self, x: pd.DataFrame, y: pd.Series) -> LightGBMNativeClassifier:
        import lightgbm as lgb

        train_set = lgb.Dataset(x, label=y, categorical_feature="auto", free_raw_data=False)
        params = {
            "objective": self.objective,
            "metric": self.metric,
            "verbosity": self.verbosity,
            "seed": self.random_state,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "max_depth": self.max_depth,
            "min_child_samples": self.min_child_samples,
            "subsample": self.subsample,
            "subsample_freq": 1 if self.subsample < 1.0 else 0,
            "colsample_bytree": self.colsample_bytree,
            "lambda_l2": self.reg_lambda,
            "feature_pre_filter": False,
            "num_threads": self.n_jobs,
        }
        self.booster_ = lgb.train(params, train_set, num_boost_round=self.n_estimators)
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        proba = self.booster_.predict(x)
        return np.column_stack([1.0 - proba, proba])

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(x)[:, 1] >= 0.5).astype(int)


class XGBoostNativeClassifier(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        objective: str = "binary:logistic",
        eval_metric: str = "auc",
        tree_method: str = "hist",
        random_state: int = 42,
        n_jobs: int = -1,
        n_estimators: int = 200,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        subsample: float = 1.0,
        colsample_bytree: float = 1.0,
        min_child_weight: float = 1.0,
        reg_lambda: float = 1.0,
        max_cat_to_onehot: int = 8,
    ):
        self.objective = objective
        self.eval_metric = eval_metric
        self.tree_method = tree_method
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
        self.max_cat_to_onehot = max_cat_to_onehot

    def fit(self, x: pd.DataFrame, y: pd.Series) -> XGBoostNativeClassifier:
        import xgboost as xgb

        dtrain = xgb.DMatrix(x, label=y, enable_categorical=True)
        params = {
            "objective": self.objective,
            "eval_metric": self.eval_metric,
            "tree_method": self.tree_method,
            "eta": self.learning_rate,
            "max_depth": self.max_depth,
            "min_child_weight": self.min_child_weight,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "lambda": self.reg_lambda,
            "max_cat_to_onehot": self.max_cat_to_onehot,
            "seed": self.random_state,
            "nthread": self.n_jobs,
        }
        self.booster_ = xgb.train(params, dtrain, num_boost_round=self.n_estimators)
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        import xgboost as xgb

        proba = self.booster_.predict(xgb.DMatrix(x, enable_categorical=True))
        return np.column_stack([1.0 - proba, proba])

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(x)[:, 1] >= 0.5).astype(int)


def native_columns(feature_columns: list[str]) -> tuple[list[str], list[str]]:
    categorical = [column for column in NATIVE_CATEGORICAL_FEATURES if column in feature_columns]
    numeric = [column for column in feature_columns if column not in categorical]
    return numeric, categorical


def build_estimator(model_name: str, model_config: dict[str, Any], categorical_columns: list[str]) -> Any:
    estimator_class = MODEL_REGISTRY[model_name]
    estimator_params = model_config.get("estimator", {})
    if estimator_class == "catboost_native":
        return CatBoostNativeClassifier(cat_features=categorical_columns, **estimator_params)
    if estimator_class == "lightgbm_native":
        return LightGBMNativeClassifier(**estimator_params)
    if estimator_class == "xgboost_native":
        return XGBoostNativeClassifier(**estimator_params)
    return estimator_class(**estimator_params)


def build_pipeline(
    model_name: str,
    model_config: dict[str, Any],
    params: dict[str, Any],
    numeric_columns: list[str],
    categorical_columns: list[str],
    feature_columns: list[str],
) -> Pipeline:
    preprocessor_key = model_config.get("preprocessor", "tree")
    if preprocessor_key == "none":
        preprocessor: str | TransformerMixin = "passthrough"
        estimator_categorical_columns: list[str] = []
    elif preprocessor_key in {"native", "catboost_native"}:
        native_numeric, native_categorical = native_columns(feature_columns)
        preprocessor_class = CatBoostFramePreprocessor if preprocessor_key == "catboost_native" else NativeCategoryPreprocessor
        preprocessor = preprocessor_class(native_categorical, native_numeric)
        estimator_categorical_columns = native_categorical
    else:
        preprocessor = build_preprocessor(params["preprocessing"][preprocessor_key], numeric_columns, categorical_columns)
        estimator_categorical_columns = []

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", build_estimator(model_name, model_config, estimator_categorical_columns)),
        ]
    )


def parse_error_score(value: Any) -> Any:
    if isinstance(value, str) and value.lower() == "raise":
        return "raise"
    return value


def build_search(
    pipeline: Pipeline,
    model_config: dict[str, Any],
    training_config: dict[str, Any],
    scoring: str,
    cv: StratifiedKFold,
    random_state: int,
) -> GridSearchCV | RandomizedSearchCV:
    common_kwargs = {
        "estimator": pipeline,
        "scoring": scoring,
        "refit": True,
        "cv": cv,
        "n_jobs": training_config["search_n_jobs"],
        "verbose": training_config["verbose"],
        "pre_dispatch": training_config["pre_dispatch"],
        "error_score": parse_error_score(training_config["error_score"]),
        "return_train_score": training_config["return_train_score"],
    }

    if model_config["search"] == "grid":
        return GridSearchCV(param_grid=model_config["param_grid"], **common_kwargs)

    return RandomizedSearchCV(
        param_distributions=model_config["param_distributions"],
        n_iter=model_config.get("n_iter", training_config["default_random_search_n_iter"]),
        random_state=random_state,
        **common_kwargs,
    )


def split_xy(frame: pd.DataFrame, data_config: dict[str, Any]) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    feature_columns = get_feature_columns(frame, data_config)
    return frame[feature_columns], frame[data_config["target_column"]].astype("int8"), feature_columns


def train(params_path: str | Path) -> None:
    params = load_params(params_path)
    random_state = params["project"]["random_state"]
    data_config = params["data"]
    artifacts_config = params["artifacts"]
    training_config = params["training"]
    validation_config = params["validation"]

    train_frame = read_frame(data_config["split_train_path"])
    features, target, feature_columns = split_xy(train_frame, data_config)
    numeric_columns, categorical_columns = get_column_types(train_frame, feature_columns)
    cv = build_cv(validation_config["cv"], random_state)

    search_results_dir = as_path(artifacts_config["search_results_dir"])
    search_results_dir.mkdir(parents=True, exist_ok=True)

    leaderboard_rows: list[dict[str, Any]] = []
    best_search: GridSearchCV | RandomizedSearchCV | None = None
    best_model_name = ""

    for model_name, model_config in params["models"].items():
        if not model_config.get("enabled", True):
            continue

        pipeline = build_pipeline(model_name, model_config, params, numeric_columns, categorical_columns, feature_columns)
        search = build_search(
            pipeline=pipeline,
            model_config=model_config,
            training_config=training_config,
            scoring=validation_config["scoring"],
            cv=cv,
            random_state=random_state,
        )
        search.fit(features, target)

        best_index = int(search.best_index_)
        leaderboard_rows.append(
            {
                "model": model_name,
                "search": model_config["search"],
                "mean_cv_roc_auc": float(search.best_score_),
                "std_cv_roc_auc": float(search.cv_results_["std_test_score"][best_index]),
                "best_params": json.dumps(search.best_params_, sort_keys=True),
            }
        )
        make_search_report(search).to_csv(search_results_dir / f"{model_name}.csv", index=False)

        if best_search is None or float(search.best_score_) > float(best_search.best_score_):
            best_search = search
            best_model_name = model_name

    if best_search is None:
        raise RuntimeError("No enabled models found in params.yaml.")

    leaderboard = pd.DataFrame(leaderboard_rows).sort_values("mean_cv_roc_auc", ascending=False)

    ensure_parent(artifacts_config["model_path"])
    ensure_parent(artifacts_config["metadata_path"])
    ensure_parent(artifacts_config["leaderboard_path"])

    joblib.dump(best_search.best_estimator_, artifacts_config["model_path"])

    metadata = {
        "best_model": best_model_name,
        "best_cv_roc_auc": float(best_search.best_score_),
        "best_params": best_search.best_params_,
        "feature_columns": feature_columns,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "target_column": data_config["target_column"],
        "id_column": data_config["id_column"],
    }
    with as_path(artifacts_config["metadata_path"]).open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)

    leaderboard.to_csv(artifacts_config["leaderboard_path"], index=False)
