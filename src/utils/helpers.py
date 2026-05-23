"""
General-purpose utilities.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def ensure_dir(path: str | Path) -> Path:
    """Create directory (and parents) if it doesn't exist; return Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_metrics_json(metrics_list: list, path: str | Path) -> None:
    ensure_dir(Path(path).parent)
    records = [
        {"model": m.model_name, "mae": m.mae, "rmse": m.rmse, "r2": m.r2}
        for m in metrics_list
    ]
    with open(path, "w") as f:
        json.dump(records, f, indent=2)
    logging.getLogger(__name__).info("Metrics saved → %s", path)


def load_metrics_json(path: str | Path) -> list[dict]:
    with open(path) as f:
        return json.load(f)


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy scalars/arrays."""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)
