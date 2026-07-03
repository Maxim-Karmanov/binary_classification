from __future__ import annotations

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data.io import load_params  # noqa: E402
from evaluate.stage import get_positive_class_scores  # noqa: E402
from features.stage import prepare_model_frame  # noqa: E402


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


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest) -> PredictionResponse:
    state: PredictionState = app.state.prediction_state
    validate_items(request.items, state.required_columns)
    items = await asyncio.to_thread(predict_items, state, request.items)
    return PredictionResponse(items=items)
