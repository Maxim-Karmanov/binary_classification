from __future__ import annotations

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data.io import load_params  # noqa: E402
from evaluate.stage import get_positive_class_scores  # noqa: E402
from features.stage import prepare_model_frame  # noqa: E402

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
METRICS_LOCK = Lock()
REQUEST_TOTALS: defaultdict[tuple[str, str, str], int] = defaultdict(int)
REQUEST_LATENCY_BUCKETS: defaultdict[tuple[str, str, str, float | str], int] = defaultdict(int)
REQUEST_LATENCY_SUMS: defaultdict[tuple[str, str, str], float] = defaultdict(float)
PREDICTION_TOTALS: defaultdict[int, int] = defaultdict(int)


class PredictionRequest(BaseModel):
    items: list[dict[str, Any]] = Field(min_length=1)


class PredictionItem(BaseModel):
    id: int | str
    y_pred: int
    y_score: float


class PredictionResponse(BaseModel):
    items: list[PredictionItem]


@dataclass(frozen=True)
class PredictionState:
    model: Any
    metadata: dict[str, Any]
    data_config: dict[str, Any]
    required_columns: list[str]


def load_service_state(params_path: str | Path = "params.yaml") -> PredictionState:
    params = load_params(params_path)
    artifacts_config = params["artifacts"]
    data_config = params["data"]

    with Path(artifacts_config["metadata_path"]).open("r", encoding="utf-8") as stream:
        metadata = json.load(stream)

    return PredictionState(
        model=joblib.load(artifacts_config["model_path"]),
        metadata=metadata,
        data_config=data_config,
        required_columns=pd.read_csv(data_config["inference_path"], nrows=0).columns.tolist(),
    )


def validate_items(items: list[dict[str, Any]], required_columns: list[str]) -> None:
    missing = [
        {"index": index, "fields": [column for column in required_columns if column not in item]}
        for index, item in enumerate(items)
        if any(column not in item for column in required_columns)
    ]
    if missing:
        raise HTTPException(status_code=422, detail={"missing_fields": missing})


def predict_items(state: PredictionState, items: list[dict[str, Any]]) -> list[PredictionItem]:
    frame = pd.DataFrame(items)
    features = prepare_model_frame(frame, state.data_config)[state.metadata["feature_columns"]]
    predictions = state.model.predict(features)
    scores = get_positive_class_scores(state.model, features)
    id_column = state.metadata["id_column"]

    return [
        PredictionItem(id=row_id, y_pred=int(prediction), y_score=float(score))
        for row_id, prediction, score in zip(frame[id_column], predictions, scores, strict=True)
    ]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.prediction_state = load_service_state()
    yield


app = FastAPI(title="Binary Classification Prediction API", lifespan=lifespan)


def observe_request(method: str, path: str, status: str, latency: float) -> None:
    labels = (method, path, status)
    with METRICS_LOCK:
        REQUEST_TOTALS[labels] += 1
        REQUEST_LATENCY_SUMS[labels] += latency
        for bucket in LATENCY_BUCKETS:
            if latency <= bucket:
                REQUEST_LATENCY_BUCKETS[(*labels, bucket)] += 1
        REQUEST_LATENCY_BUCKETS[(*labels, "+Inf")] += 1


def observe_predictions(items: list[PredictionItem]) -> None:
    with METRICS_LOCK:
        for item in items:
            PREDICTION_TOTALS[item.y_pred] += 1


def metric_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def render_metrics() -> str:
    lines = [
        "# HELP http_requests_total Total HTTP requests.",
        "# TYPE http_requests_total counter",
    ]
    with METRICS_LOCK:
        for (method, path, status), count in sorted(REQUEST_TOTALS.items()):
            labels = f'method="{metric_label(method)}",path="{metric_label(path)}",status="{status}"'
            lines.append(f"http_requests_total{{{labels}}} {count}")

        lines.extend(
            [
                "# HELP http_request_duration_seconds HTTP request latency in seconds.",
                "# TYPE http_request_duration_seconds histogram",
            ]
        )
        for method, path, status in sorted(REQUEST_LATENCY_SUMS):
            labels = f'method="{metric_label(method)}",path="{metric_label(path)}",status="{status}"'
            for bucket in (*LATENCY_BUCKETS, "+Inf"):
                bucket_labels = f'{labels},le="{bucket}"'
                lines.append(
                    f"http_request_duration_seconds_bucket{{{bucket_labels}}} "
                    f"{REQUEST_LATENCY_BUCKETS[(method, path, status, bucket)]}"
                )
            lines.append(
                f"http_request_duration_seconds_sum{{{labels}}} "
                f"{REQUEST_LATENCY_SUMS[(method, path, status)]}"
            )
            lines.append(
                f"http_request_duration_seconds_count{{{labels}}} "
                f"{REQUEST_LATENCY_BUCKETS[(method, path, status, '+Inf')]}"
            )
        lines.extend(
            [
                "# HELP prediction_responses_total Total prediction response items by predicted class.",
                "# TYPE prediction_responses_total counter",
            ]
        )
        for y_pred, count in sorted(PREDICTION_TOTALS.items()):
            lines.append(f'prediction_responses_total{{y_pred="{y_pred}"}} {count}')
    return "\n".join(lines) + "\n"


@app.middleware("http")
async def collect_metrics(request: Request, call_next):
    if request.url.path == "/metrics":
        return await call_next(request)

    start = perf_counter()
    status = "500"
    try:
        response = await call_next(request)
        status = str(response.status_code)
        return response
    finally:
        observe_request(request.method, request.url.path, status, perf_counter() - start)


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    return Response(render_metrics(), media_type="text/plain; version=0.0.4; charset=utf-8")


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest) -> PredictionResponse:
    state: PredictionState = app.state.prediction_state
    validate_items(request.items, state.required_columns)
    items = await asyncio.to_thread(predict_items, state, request.items)
    observe_predictions(items)
    return PredictionResponse(items=items)
