from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def load_params(params_path: str | Path) -> dict[str, Any]:
    with Path(params_path).open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def as_path(path_value: str | Path) -> Path:
    return Path(path_value)


def ensure_parent(path_value: str | Path) -> None:
    as_path(path_value).parent.mkdir(parents=True, exist_ok=True)


def read_frame(path_value: str | Path) -> pd.DataFrame:
    return pd.read_csv(path_value)


def write_frame(frame: pd.DataFrame, path_value: str | Path) -> None:
    ensure_parent(path_value)
    frame.to_csv(path_value, index=False)
