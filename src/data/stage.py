from __future__ import annotations

from pathlib import Path

from sklearn.model_selection import train_test_split

from data.io import load_params, read_frame, write_frame


def data_load(params_path: str | Path) -> None:
    params = load_params(params_path)
    data_config = params["data"]
    write_frame(read_frame(data_config["train_path"]), data_config["raw_train_path"])
    write_frame(read_frame(data_config["inference_path"]), data_config["raw_inference_path"])


def data_split(params_path: str | Path) -> None:
    params = load_params(params_path)
    data_config = params["data"]
    random_state = params["project"]["random_state"]

    frame = read_frame(data_config["features_train_path"])
    train_frame, test_frame = train_test_split(
        frame,
        test_size=data_config["test_size"],
        random_state=random_state,
        stratify=frame[data_config["target_column"]],
    )

    write_frame(train_frame, data_config["split_train_path"])
    write_frame(test_frame, data_config["split_test_path"])
