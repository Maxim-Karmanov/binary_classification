from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pipeline import predict, train  # noqa: E402


class PipelineSmokeTest(unittest.TestCase):
    def test_train_and_predict(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_dir = root / "data"
            data_dir.mkdir()

            train_frame = pd.DataFrame(
                {
                    "id": range(10),
                    "age": [22, 25, 27, 29, 35, 41, 43, 47, 53, 57],
                    "job": ["admin", "admin", "tech", "tech", "services", "services", "admin", "tech", "services", "admin"],
                    "balance": [100, 120, 80, 90, 300, 500, 110, 70, 450, 130],
                    "housing": ["yes", "yes", "no", "no", "yes", "yes", "no", "no", "yes", "no"],
                    "y": [0, 0, 0, 0, 1, 1, 0, 0, 1, 1],
                }
            )
            inference_frame = train_frame.drop(columns=["y"]).copy()

            train_path = data_dir / "train.csv"
            inference_path = data_dir / "test.csv"
            train_frame.to_csv(train_path, index=False)
            inference_frame.to_csv(inference_path, index=False)

            params = {
                "project": {"random_state": 42},
                "data": {
                    "train_path": str(train_path),
                    "inference_path": str(inference_path),
                    "target_column": "y",
                    "id_column": "id",
                },
                "artifacts": {
                    "model_path": str(root / "artifacts" / "best_model.joblib"),
                    "metadata_path": str(root / "artifacts" / "best_model.json"),
                    "metrics_path": str(root / "reports" / "metrics.json"),
                    "leaderboard_path": str(root / "reports" / "leaderboard.csv"),
                    "search_results_dir": str(root / "reports" / "search"),
                    "predictions_path": str(root / "predictions" / "predictions.csv"),
                },
                "validation": {
                    "scoring": "roc_auc",
                    "cv": {"n_splits": 2, "shuffle": True},
                },
                "training": {
                    "search_n_jobs": 1,
                    "pre_dispatch": "2*n_jobs",
                    "error_score": "raise",
                    "return_train_score": False,
                    "verbose": 0,
                    "default_random_search_n_iter": 1,
                },
                "preprocessing": {
                    "linear": {
                        "numeric_imputer_strategy": "median",
                        "categorical_imputer_strategy": "most_frequent",
                        "handle_unknown": "ignore",
                        "sparse_output": True,
                        "scale_numeric": True,
                        "sparse_threshold": 1.0,
                    },
                    "tree": {
                        "numeric_imputer_strategy": "median",
                        "categorical_imputer_strategy": "most_frequent",
                        "handle_unknown": "ignore",
                        "sparse_output": True,
                        "scale_numeric": False,
                        "sparse_threshold": 1.0,
                    },
                },
                "models": {
                    "dummy_classifier": {
                        "enabled": True,
                        "search": "random",
                        "n_iter": 1,
                        "preprocessor": "none",
                        "estimator": {"strategy": "most_frequent"},
                        "param_distributions": {"classifier__strategy": ["most_frequent"]},
                    },
                    "logistic_regression": {
                        "enabled": True,
                        "search": "grid",
                        "preprocessor": "linear",
                        "estimator": {"max_iter": 500, "random_state": 42},
                        "param_grid": [
                            {
                                "classifier__C": [1.0],
                                "classifier__penalty": ["l2"],
                                "classifier__solver": ["liblinear"],
                                "classifier__class_weight": [None],
                            }
                        ],
                    },
                },
            }

            params_path = root / "params.yaml"
            with params_path.open("w", encoding="utf-8") as stream:
                yaml.safe_dump(params, stream, sort_keys=False)

            train(params_path)
            predict(params_path)

            predictions = pd.read_csv(root / "predictions" / "predictions.csv")
            metrics = json.loads((root / "reports" / "metrics.json").read_text(encoding="utf-8"))

            self.assertEqual(list(predictions.columns), ["id", "y_pred", "y_score"])
            self.assertEqual(len(predictions), len(inference_frame))
            self.assertIn(metrics["best_model"], {"dummy_classifier", "logistic_regression"})


if __name__ == "__main__":
    unittest.main()

