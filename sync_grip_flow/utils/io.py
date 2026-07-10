from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def ensure_output_dir(output_dir: str | Path) -> Path:
    """Create and return the output directory."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_motion_csv(
    output_path: str | Path,
    motion: np.ndarray,
    *,
    value_column: str,
    timestamps: np.ndarray | None = None,
) -> None:
    """Save a frame-pair motion signal to CSV."""
    values = np.asarray(motion, dtype=float)
    data: dict[str, Any] = {
        "pair_index": np.arange(values.size, dtype=int),
        "from_frame": np.arange(values.size, dtype=int),
        "to_frame": np.arange(1, values.size + 1, dtype=int),
        value_column: values,
    }

    if timestamps is not None:
        ts = np.asarray(timestamps)
        if ts.size == values.size + 1:
            data["from_timestamp"] = ts[:-1]
            data["to_timestamp"] = ts[1:]
        elif ts.size == values.size:
            data["timestamp"] = ts

    pd.DataFrame(data).to_csv(output_path, index=False)


def save_json(output_path: str | Path, payload: dict[str, Any]) -> None:
    """Save a JSON payload with readable formatting."""
    with Path(output_path).open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
