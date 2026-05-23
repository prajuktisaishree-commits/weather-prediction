"""
Data preprocessing utilities for weather data.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_raw_data(filepath: str | Path) -> pd.DataFrame:
    """Load raw CSV weather data and parse dates."""
    df = pd.read_csv(filepath, parse_dates=["date"])
    logger.info("Loaded %d rows from %s", len(df), filepath)
    return df


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicates, remove outliers, and forward-fill missing values."""
    df = df.drop_duplicates(subset=["date", "city"]).copy()
    df = df.sort_values("date").reset_index(drop=True)

    # Simple IQR-based outlier removal for temperature
    q_lo = df["temperature_c"].quantile(0.01)
    q_hi = df["temperature_c"].quantile(0.99)
    n_before = len(df)
    df = df[(df["temperature_c"] >= q_lo) & (df["temperature_c"] <= q_hi)]
    logger.info("Removed %d outlier rows (temperature IQR filter)", n_before - len(df))

    df = df.ffill()
    return df


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar and cyclical time features."""
    df = df.copy()
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day_of_year"] = df["date"].dt.dayofyear
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)

    # Cyclical encoding for seasonality
    df["sin_doy"] = np.sin(2 * np.pi * df["day_of_year"] / 365)
    df["cos_doy"] = np.cos(2 * np.pi * df["day_of_year"] / 365)
    df["sin_month"] = np.sin(2 * np.pi * df["month"] / 12)
    df["cos_month"] = np.cos(2 * np.pi * df["month"] / 12)
    return df


def add_lag_features(df: pd.DataFrame, lags: list[int] | None = None) -> pd.DataFrame:
    """Add lagged temperature features."""
    if lags is None:
        lags = [1, 3, 7, 14, 30]
    df = df.copy()
    for lag in lags:
        df[f"temp_lag_{lag}d"] = df["temperature_c"].shift(lag)
    df = df.dropna().reset_index(drop=True)
    return df


def add_rolling_features(df: pd.DataFrame, windows: list[int] | None = None) -> pd.DataFrame:
    """Add rolling mean / std temperature features."""
    if windows is None:
        windows = [7, 30]
    df = df.copy()
    for w in windows:
        df[f"temp_roll_mean_{w}d"] = df["temperature_c"].rolling(w).mean()
        df[f"temp_roll_std_{w}d"] = df["temperature_c"].rolling(w).std()
    df = df.dropna().reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Scaling
# ---------------------------------------------------------------------------

FEATURE_COLS = [
    "sin_doy", "cos_doy", "sin_month", "cos_month",
    "humidity_pct", "precipitation_mm", "wind_speed_kmh", "pressure_hpa",
    "temp_lag_1d", "temp_lag_3d", "temp_lag_7d", "temp_lag_14d", "temp_lag_30d",
    "temp_roll_mean_7d", "temp_roll_std_7d",
    "temp_roll_mean_30d", "temp_roll_std_30d",
    "year",
]
TARGET_COL = "temperature_c"


def split_and_scale(
    df: pd.DataFrame,
    test_years: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, MinMaxScaler, MinMaxScaler]:
    """
    Split into train / test by year and apply MinMax scaling.

    Returns
    -------
    X_train, X_test, y_train, y_test, feature_scaler, target_scaler
    """
    cutoff_year = df["year"].max() - test_years + 1
    train_df = df[df["year"] < cutoff_year]
    test_df = df[df["year"] >= cutoff_year]

    feature_scaler = MinMaxScaler()
    target_scaler = MinMaxScaler()

    X_train = feature_scaler.fit_transform(train_df[FEATURE_COLS])
    X_test = feature_scaler.transform(test_df[FEATURE_COLS])

    y_train = target_scaler.fit_transform(train_df[[TARGET_COL]]).ravel()
    y_test = target_scaler.transform(test_df[[TARGET_COL]]).ravel()

    logger.info(
        "Train: %d rows | Test: %d rows (years ≥ %d)",
        len(X_train), len(X_test), cutoff_year,
    )
    return X_train, X_test, y_train, y_test, feature_scaler, target_scaler


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def run_pipeline(raw_path: str | Path, processed_dir: str | Path) -> pd.DataFrame:
    """End-to-end preprocessing pipeline. Saves processed CSV and returns df."""
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    df = load_raw_data(raw_path)
    df = clean_data(df)
    df = add_time_features(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)

    out_path = processed_dir / "weather_processed.csv"
    df.to_csv(out_path, index=False)
    logger.info("Saved processed data → %s", out_path)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    root = Path(__file__).resolve().parents[2]
    run_pipeline(
        raw_path=root / "data/raw/weather_data.csv",
        processed_dir=root / "data/processed",
    )
