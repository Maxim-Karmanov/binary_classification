from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from data.io import load_params, read_frame, write_frame


def prepare_model_frame(frame: pd.DataFrame, data_config: dict[str, Any]) -> pd.DataFrame:
    x = frame.drop(columns=[data_config["id_column"], data_config["target_column"]], errors="ignore").copy()

    if {"previous", "poutcome"}.issubset(x.columns):
        inconsistent_poutcome = x["previous"].eq(0) & x["poutcome"].ne("unknown")
        x.loc[inconsistent_poutcome, "poutcome"] = "unknown"

    if "balance" in x.columns:
        x["balance_negative"] = x["balance"].lt(0).astype("int8")
    if {"previous", "pdays"}.issubset(x.columns):
        x["was_previously_contacted"] = (x["previous"].gt(0) | x["pdays"].ne(-1)).astype("int8")
        x["pdays_value"] = x["pdays"].mask(x["pdays"].eq(-1))
        x = x.drop(columns="pdays")
    if "education" in x.columns:
        x["education_unknown"] = x["education"].eq("unknown").astype("int8")

    return x


def featurize(params_path: str | Path) -> None:
    params = load_params(params_path)
    data_config = params["data"]

    train_frame = read_frame(data_config["raw_train_path"])
    inference_frame = read_frame(data_config["raw_inference_path"])

    train_features = prepare_model_frame(train_frame, data_config)
    train_features.insert(0, data_config["id_column"], train_frame[data_config["id_column"]])
    train_features[data_config["target_column"]] = train_frame[data_config["target_column"]].astype("int8")

    inference_features = prepare_model_frame(inference_frame, data_config)
    inference_features.insert(0, data_config["id_column"], inference_frame[data_config["id_column"]])

    write_frame(train_features, data_config["features_train_path"])
    write_frame(inference_features, data_config["features_inference_path"])
