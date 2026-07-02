from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from data.io import as_path, ensure_parent, load_params, read_frame
from train.model import split_xy


def get_positive_class_scores(model: Pipeline, features: pd.DataFrame) -> pd.Series:
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)
        return pd.Series(probabilities[:, 1], index=features.index, name="y_score")

    decision = model.decision_function(features)
    scale = decision.max() - decision.min()
    scores = np.zeros_like(decision, dtype=float) if scale == 0 else (decision - decision.min()) / scale
    return pd.Series(scores, index=features.index, name="y_score")


def evaluate(params_path: str | Path) -> None:
    params = load_params(params_path)
    data_config = params["data"]
    artifacts_config = params["artifacts"]

    with as_path(artifacts_config["metadata_path"]).open("r", encoding="utf-8") as stream:
        metadata = json.load(stream)

    model = joblib.load(artifacts_config["model_path"])
    test_frame = read_frame(data_config["split_test_path"])
    test_features, test_target, _ = split_xy(test_frame, data_config)
    test_scores = get_positive_class_scores(model, test_features)

    inference_frame = read_frame(data_config["features_inference_path"])
    inference_features = inference_frame[metadata["feature_columns"]]
    inference_predictions = model.predict(inference_features)
    inference_scores = get_positive_class_scores(model, inference_features)

    output = pd.DataFrame(
        {
            data_config["id_column"]: inference_frame[data_config["id_column"]],
            "y_pred": inference_predictions,
            "y_score": inference_scores,
        }
    )

    ensure_parent(artifacts_config["predictions_path"])
    ensure_parent(artifacts_config["metrics_path"])
    output.to_csv(artifacts_config["predictions_path"], index=False)

    metrics = {
        "best_model": metadata["best_model"],
        "best_cv_roc_auc": float(metadata["best_cv_roc_auc"]),
        "test_roc_auc": float(roc_auc_score(test_target, test_scores)),
        "train_rows": int(len(read_frame(data_config["split_train_path"]))),
        "test_rows": int(len(test_frame)),
        "positive_class_rate": float(test_target.mean()),
        "scoring": params["validation"]["scoring"],
    }
    with as_path(artifacts_config["metrics_path"]).open("w", encoding="utf-8") as stream:
        json.dump(metrics, stream, indent=2)


def predict(params_path: str | Path) -> None:
    evaluate(params_path)
