from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any, Iterable

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data.io import load_params, read_frame, write_frame  # noqa: E402


def batched(items: list[dict[str, Any]], size: int) -> Iterable[list[dict[str, Any]]]:
    if size < 1:
        raise ValueError("batch size must be positive")
    for start in range(0, len(items), size):
        yield items[start : start + size]


def frame_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return frame.astype(object).where(pd.notna(frame), None).to_dict("records")


async def post_batch(
    client: httpx.AsyncClient,
    url: str,
    batch: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    response = await client.post(url, json={"items": batch})
    response.raise_for_status()
    return response.json()["items"]


async def collect_predictions(
    client: httpx.AsyncClient,
    url: str,
    batches: Iterable[list[dict[str, Any]]],
    concurrency: int,
) -> list[dict[str, Any]]:
    if concurrency < 1:
        raise ValueError("concurrency must be positive")

    semaphore = asyncio.Semaphore(concurrency)

    async def bounded_post(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
        async with semaphore:
            return await post_batch(client, url, batch)

    responses = await asyncio.gather(*(bounded_post(batch) for batch in batches))
    return [item for response_items in responses for item in response_items]


async def request_predictions(
    records: list[dict[str, Any]],
    url: str,
    batch_size: int,
    concurrency: int,
    timeout: float,
) -> list[dict[str, Any]]:
    if not records:
        return []

    # ponytail: no retries; add them if /predict is remote or flaky.
    async with httpx.AsyncClient(timeout=timeout) as client:
        return await collect_predictions(client, url, batched(records, batch_size), concurrency)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Send an Inference Dataset to /predict asynchronously.")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--input", default=None)
    parser.add_argument("--output", default="predictions/api_predictions.csv")
    parser.add_argument("--url", default="http://127.0.0.1:8000/predict")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=60.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    params = load_params(args.params)
    input_path = args.input or params["data"]["inference_path"]

    records = frame_records(read_frame(input_path))
    predictions = asyncio.run(
        request_predictions(
            records=records,
            url=args.url,
            batch_size=args.batch_size,
            concurrency=args.concurrency,
            timeout=args.timeout,
        )
    )

    write_frame(pd.DataFrame(predictions), args.output)
    print(f"Wrote {len(predictions)} predictions to {args.output}")


if __name__ == "__main__":
    main()
