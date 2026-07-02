from __future__ import annotations

import argparse

from data.stage import data_load, data_split
from evaluate.stage import evaluate, predict
from features.stage import featurize
from train.model import (
    CatBoostFramePreprocessor,
    CatBoostNativeClassifier,
    LightGBMNativeClassifier,
    NativeCategoryPreprocessor,
    XGBoostNativeClassifier,
    train,
)

__all__ = [
    "CatBoostFramePreprocessor",
    "CatBoostNativeClassifier",
    "LightGBMNativeClassifier",
    "NativeCategoryPreprocessor",
    "XGBoostNativeClassifier",
    "data_load",
    "data_split",
    "evaluate",
    "featurize",
    "predict",
    "train",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["data_load", "featurize", "data_split", "train", "evaluate", "predict"])
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args()

    commands = {
        "data_load": data_load,
        "featurize": featurize,
        "data_split": data_split,
        "train": train,
        "evaluate": evaluate,
        "predict": predict,
    }
    commands[args.command](args.params)


if __name__ == "__main__":
    main()
