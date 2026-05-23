"""
Model definitions and training for weather temperature prediction.
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Metrics helper
# ---------------------------------------------------------------------------

@dataclass
class ModelMetrics:
    model_name: str
    mae: float
    rmse: float
    r2: float
    extra: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return (
            f"{self.model_name:30s} | MAE={self.mae:.4f} | "
            f"RMSE={self.rmse:.4f} | R²={self.r2:.4f}"
        )


def compute_metrics(model_name: str, y_true: np.ndarray, y_pred: np.ndarray) -> ModelMetrics:
    return ModelMetrics(
        model_name=model_name,
        mae=mean_absolute_error(y_true, y_pred),
        rmse=float(np.sqrt(mean_squared_error(y_true, y_pred))),
        r2=r2_score(y_true, y_pred),
    )


# ---------------------------------------------------------------------------
# Model catalogue
# ---------------------------------------------------------------------------

def build_models() -> dict[str, Any]:
    """Return a dict of {name: sklearn estimator}."""
    return {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "PolynomialRidge_deg2": Pipeline([
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("ridge", Ridge(alpha=1.0)),
        ]),
        "RandomForest": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            random_state=42,
        ),
    }


# ---------------------------------------------------------------------------
# Training & evaluation
# ---------------------------------------------------------------------------

def train_and_evaluate(
    models: dict[str, Any],
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> tuple[dict[str, Any], list[ModelMetrics]]:
    """Train all models, return fitted models and metrics."""
    fitted: dict[str, Any] = {}
    metrics_list: list[ModelMetrics] = []

    for name, model in models.items():
        logger.info("Training %s …", name)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        m = compute_metrics(name, y_test, y_pred)
        logger.info("  %s", m)
        fitted[name] = model
        metrics_list.append(m)

    return fitted, metrics_list


def best_model(metrics_list: list[ModelMetrics]) -> ModelMetrics:
    """Return the metrics object with the highest R²."""
    return max(metrics_list, key=lambda m: m.r2)


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_model(model: Any, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    logger.info("Saved model → %s", path)


def load_model(path: str | Path) -> Any:
    with open(path, "rb") as f:
        model = pickle.load(f)
    logger.info("Loaded model from %s", path)
    return model


# ---------------------------------------------------------------------------
# Future prediction helpers
# ---------------------------------------------------------------------------

def predict_future(
    model: Any,
    last_known: np.ndarray,
    feature_scaler: Any,
    target_scaler: Any,
    n_days: int = 30,
) -> np.ndarray:
    """
    Naive recursive forecast: uses the last row of scaled features,
    updates lag/rolling features with each new prediction.

    NOTE: For a production system, replace with a proper sliding-window
    or seq2seq approach.
    """
    predictions: list[float] = []
    current_features = last_known.copy()

    for _ in range(n_days):
        pred_scaled = model.predict(current_features.reshape(1, -1))[0]
        pred_temp = target_scaler.inverse_transform([[pred_scaled]])[0, 0]
        predictions.append(pred_temp)

        # Shift lag features (indices 8-12 correspond to lag_1 … lag_30)
        current_features[9] = current_features[8]   # lag_3 ← lag_1
        current_features[8] = pred_scaled            # lag_1 ← new pred

    return np.array(predictions)
