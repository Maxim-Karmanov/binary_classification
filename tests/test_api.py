from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from main import PredictionState, app


class FakeModel:
    def predict(self, features):
        return np.ones(len(features), dtype=int)

    def predict_proba(self, features):
        return np.column_stack([np.full(len(features), 0.2), np.full(len(features), 0.8)])


class ApiTest(unittest.TestCase):
    def test_predict_accepts_raw_batch(self) -> None:
        state = PredictionState(
            model=FakeModel(),
            metadata={
                "feature_columns": [
                    "age",
                    "balance",
                    "previous",
                    "poutcome",
                    "balance_negative",
                    "was_previously_contacted",
                    "pdays_value",
                ],
                "id_column": "id",
            },
            data_config={"id_column": "id", "target_column": "y"},
            required_columns=["id", "age", "balance", "previous", "pdays", "poutcome"],
        )

        with patch("main.load_service_state", return_value=state):
            with TestClient(app) as client:
                response = client.post(
                    "/predict",
                    json={
                        "items": [
                            {
                                "id": 1,
                                "age": 32,
                                "balance": -10,
                                "previous": 0,
                                "pdays": -1,
                                "poutcome": "success",
                                "ignored": "ok",
                            }
                        ]
                    },
                )
                missing_response = client.post("/predict", json={"items": [{"id": 1}]})
                metrics_response = client.get("/metrics")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"items": [{"id": 1, "y_pred": 1, "y_score": 0.8}]})
        self.assertEqual(missing_response.status_code, 422)
        self.assertIn("missing_fields", missing_response.json()["detail"])
        self.assertEqual(metrics_response.status_code, 200)
        metrics = metrics_response.text
        self.assertIn('http_requests_total{method="POST",path="/predict",status="200"}', metrics)
        self.assertIn('http_requests_total{method="POST",path="/predict",status="422"}', metrics)
        self.assertIn('http_request_duration_seconds_bucket{method="POST",path="/predict",status="200"', metrics)
        self.assertIn('prediction_responses_total{y_pred="1"}', metrics)


if __name__ == "__main__":
    unittest.main()
