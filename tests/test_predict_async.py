from __future__ import annotations

import unittest
from unittest.mock import patch

import pandas as pd

from scripts.predict_async import collect_predictions, frame_records


class FakeResponse:
    def __init__(self, items):
        self._items = items

    def raise_for_status(self) -> None:
        return None

    def json(self):
        return {"items": self._items}


class FakeClient:
    async def post(self, url, json):
        return FakeResponse([{"id": item["id"], "y_pred": 1, "y_score": 0.8} for item in json["items"]])


class PredictAsyncTest(unittest.IsolatedAsyncioTestCase):
    def test_frame_records_converts_missing_values_to_none(self) -> None:
        records = frame_records(pd.DataFrame([{"id": 1, "age": None}]))

        self.assertEqual(records, [{"id": 1, "age": None}])

    async def test_collect_predictions_batches_and_preserves_order(self) -> None:
        batches = [[{"id": 1}], [{"id": 2}]]

        predictions = await collect_predictions(FakeClient(), "http://test/predict", batches, concurrency=2)

        self.assertEqual(
            predictions,
            [
                {"id": 1, "y_pred": 1, "y_score": 0.8},
                {"id": 2, "y_pred": 1, "y_score": 0.8},
            ],
        )

    async def test_collect_predictions_can_spread_requests_with_random_delays(self) -> None:
        delays = []

        async def fake_sleep(delay):
            delays.append(delay)

        batches = [[{"id": 1}], [{"id": 2}], [{"id": 3}]]
        with patch("scripts.predict_async.asyncio.sleep", new=fake_sleep):
            await collect_predictions(FakeClient(), "http://test/predict", batches, concurrency=3, duration=60, seed=1)

        self.assertEqual(len(delays), 3)
        self.assertTrue(all(0 <= delay <= 60 for delay in delays))
        self.assertGreater(len(set(delays)), 1)


if __name__ == "__main__":
    unittest.main()
