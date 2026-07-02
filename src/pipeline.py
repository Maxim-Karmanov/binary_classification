from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


MODEL_REGISTRY = {
    "logistic_regression": LogisticRegression,
    "svm": SVC,
    "dummy_classifier": DummyClassifier,
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "catboost": "catboost",
    "lightgbm": "lightgbm",
    "xgboost": "xgboost",
}


def load_params(params_path: str | Path) -> dict[str, Any]:
    with Path(params_path).open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def as_path(path_value: str | Path) -> Path:
    return Path(path_value)


def ensure_parent(path_value: str | Path) -> None:
    as_path(path_value).parent.mkdir(parents=True, exist_ok=True)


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
    if config["scale_numeric"]:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical_steps = [
        ("imputer", SimpleImputer(strategy=config["categorical_imputer_strategy"])),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown=config["handle_unknown"],
                sparse_output=config["sparse_output"],
            ),
        ),
    ]

    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(steps=numeric_steps), numeric_columns),
            ("categorical", Pipeline(steps=categorical_steps), categorical_columns),
        ],
        sparse_threshold=config.get("sparse_threshold", 0.3),
    )


def build_estimator(model_name: str, model_config: dict[str, Any]) -> Any:
    estimator_class = MODEL_REGISTRY[model_name]
    if estimator_class == "catboost":
        from catboost import CatBoostClassifier

        estimator_class = CatBoostClassifier
    elif estimator_class == "lightgbm":
        from lightgbm import LGBMClassifier

        estimator_class = LGBMClassifier
    elif estimator_class == "xgboost":
        from xgboost import XGBClassifier

        estimator_class = XGBClassifier

    return estimator_class(**model_config.get("estimator", {}))


def build_pipeline(
    model_name: str,
    model_config: dict[str, Any],
    params: dict[str, Any],
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> Pipeline:
    preprocessor_key = model_config.get("preprocessor", "tree")
    preprocessor: str | ColumnTransformer
    if preprocessor_key == "none":
        preprocessor = "passthrough"
    else:
        preprocessor = build_preprocessor(params["preprocessing"][preprocessor_key], numeric_columns, categorical_columns)

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", build_estimator(model_name, model_config)),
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
    search_type = model_config["search"]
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

    if search_type == "grid":
        return GridSearchCV(
            param_grid=model_config["param_grid"],
            **common_kwargs,
        )

    return RandomizedSearchCV(
        param_distributions=model_config["param_distributions"],
        n_iter=model_config.get("n_iter", training_config["default_random_search_n_iter"]),
        random_state=random_state,
        **common_kwargs,
    )


def make_search_report(search: GridSearchCV | RandomizedSearchCV) -> pd.DataFrame:
    results = pd.DataFrame(search.cv_results_)
    keep_columns = [
        "rank_test_score",
        "mean_test_score",
        "std_test_score",
        "mean_fit_time",
        "mean_score_time",
        "params",
    ]
    report = results[keep_columns].copy()
    report["params"] = report["params"].apply(lambda value: json.dumps(value, sort_keys=True))
    return report.sort_values(["rank_test_score", "mean_test_score"], ascending=[True, False])


def get_positive_class_scores(model: Pipeline, features: pd.DataFrame) -> pd.Series:
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)
        return pd.Series(probabilities[:, 1], index=features.index, name="y_score")

    decision = model.decision_function(features)
    scores = (decision - decision.min()) / (decision.max() - decision.min())
    return pd.Series(scores, index=features.index, name="y_score")


def train(params_path: str | Path) -> None:
    params = load_params(params_path)
    random_state = params["project"]["random_state"]
    data_config = params["data"]
    artifacts_config = params["artifacts"]
    training_config = params["training"]
    validation_config = params["validation"]

    train_frame = pd.read_csv(data_config["train_path"])
    target = train_frame[data_config["target_column"]]
    feature_columns = get_feature_columns(train_frame, data_config)
    features = train_frame[feature_columns]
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

        pipeline = build_pipeline(model_name, model_config, params, numeric_columns, categorical_columns)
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
    ensure_parent(artifacts_config["metrics_path"])
    ensure_parent(artifacts_config["leaderboard_path"])

    joblib.dump(best_search.best_estimator_, artifacts_config["model_path"])

    metadata = {
        "best_model": best_model_name,
        "best_score": float(best_search.best_score_),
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

    metrics = {
        "best_model": best_model_name,
        "best_cv_roc_auc": float(best_search.best_score_),
        "train_rows": int(len(train_frame)),
        "positive_class_rate": float(target.mean()),
        "scoring": validation_config["scoring"],
    }
    with as_path(artifacts_config["metrics_path"]).open("w", encoding="utf-8") as stream:
        json.dump(metrics, stream, indent=2)


def predict(params_path: str | Path) -> None:
    params = load_params(params_path)
    data_config = params["data"]
    artifacts_config = params["artifacts"]

    with as_path(artifacts_config["metadata_path"]).open("r", encoding="utf-8") as stream:
        metadata = json.load(stream)

    model = joblib.load(artifacts_config["model_path"])
    inference_frame = pd.read_csv(data_config["inference_path"])
    features = inference_frame[metadata["feature_columns"]]
    predictions = model.predict(features)
    scores = get_positive_class_scores(model, features)

    output = pd.DataFrame(
        {
            data_config["id_column"]: inference_frame[data_config["id_column"]],
            "y_pred": predictions,
            "y_score": scores,
        }
    )

    ensure_parent(artifacts_config["predictions_path"])
    output.to_csv(artifacts_config["predictions_path"], index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "predict"])
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args()

    if args.command == "train":
        train(args.params)
        return

    predict(args.params)


if __name__ == "__main__":
    main()
