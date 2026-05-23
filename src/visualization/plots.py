"""
Visualization utilities for weather data analysis and model results.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

PALETTE = sns.color_palette("muted")

def _save(fig: plt.Figure, path: str | Path | None) -> None:
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  Saved → {path}")


# ---------------------------------------------------------------------------
# EDA plots
# ---------------------------------------------------------------------------

def plot_temperature_overview(df: pd.DataFrame, save_path: str | Path | None = None) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    fig.suptitle("Historical Weather Overview", fontsize=16, fontweight="bold")

    # Raw temperature
    axes[0].plot(df["date"], df["temperature_c"], color=PALETTE[0], lw=0.6, alpha=0.7)
    axes[0].set_ylabel("Temperature (°C)")
    axes[0].set_title("Daily Temperature")

    # 30-day rolling mean
    roll = df["temperature_c"].rolling(30).mean()
    axes[1].plot(df["date"], roll, color=PALETTE[1], lw=1.5)
    axes[1].set_ylabel("°C (30-day avg)")
    axes[1].set_title("30-Day Rolling Mean Temperature")

    # Precipitation
    axes[2].bar(df["date"], df["precipitation_mm"], color=PALETTE[2], width=1.0, alpha=0.6)
    axes[2].set_ylabel("Precipitation (mm)")
    axes[2].set_title("Daily Precipitation")
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.tight_layout()
    _save(fig, save_path)
    plt.show()


def plot_monthly_boxplot(df: pd.DataFrame, save_path: str | Path | None = None) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))
    month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    data_by_month = [df[df["month"] == m]["temperature_c"].values for m in range(1, 13)]
    ax.boxplot(data_by_month, labels=month_names, patch_artist=True,
               boxprops=dict(facecolor=PALETTE[0], alpha=0.7))
    ax.set_title("Monthly Temperature Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Temperature (°C)")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    _save(fig, save_path)
    plt.show()


def plot_correlation_heatmap(df: pd.DataFrame, save_path: str | Path | None = None) -> None:
    numeric_cols = [
        "temperature_c", "humidity_pct", "precipitation_mm",
        "wind_speed_kmh", "pressure_hpa",
    ]
    corr = df[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, square=True, ax=ax, linewidths=0.5)
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
    fig.tight_layout()
    _save(fig, save_path)
    plt.show()


# ---------------------------------------------------------------------------
# Model evaluation plots
# ---------------------------------------------------------------------------

def plot_actual_vs_predicted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
    target_scaler=None,
    save_path: str | Path | None = None,
) -> None:
    # Inverse transform if scaler provided
    if target_scaler:
        y_true = target_scaler.inverse_transform(y_true.reshape(-1, 1)).ravel()
        y_pred = target_scaler.inverse_transform(y_pred.reshape(-1, 1)).ravel()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"{model_name} — Predictions vs Actuals", fontsize=14, fontweight="bold")

    # Time-series overlay (first 180 days)
    n = min(180, len(y_true))
    axes[0].plot(y_true[:n], label="Actual", lw=1.5, color=PALETTE[0])
    axes[0].plot(y_pred[:n], label="Predicted", lw=1.5, linestyle="--", color=PALETTE[1])
    axes[0].set_title("First 180 Test Days")
    axes[0].set_xlabel("Day")
    axes[0].set_ylabel("Temperature (°C)")
    axes[0].legend()
    axes[0].grid(linestyle="--", alpha=0.4)

    # Scatter
    lim = (min(y_true.min(), y_pred.min()) - 2, max(y_true.max(), y_pred.max()) + 2)
    axes[1].scatter(y_true, y_pred, alpha=0.3, s=8, color=PALETTE[2])
    axes[1].plot(lim, lim, "r--", lw=1.5, label="Perfect fit")
    axes[1].set_xlim(lim)
    axes[1].set_ylim(lim)
    axes[1].set_title("Predicted vs Actual (Scatter)")
    axes[1].set_xlabel("Actual Temperature (°C)")
    axes[1].set_ylabel("Predicted Temperature (°C)")
    axes[1].legend()
    axes[1].grid(linestyle="--", alpha=0.4)

    fig.tight_layout()
    _save(fig, save_path)
    plt.show()


def plot_model_comparison(
    metrics_list: list,
    save_path: str | Path | None = None,
) -> None:
    names = [m.model_name for m in metrics_list]
    maes  = [m.mae  for m in metrics_list]
    rmses = [m.rmse for m in metrics_list]
    r2s   = [m.r2   for m in metrics_list]

    x = np.arange(len(names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar(x - width, maes,  width, label="MAE",  color=PALETTE[0], alpha=0.85)
    ax.bar(x,         rmses, width, label="RMSE", color=PALETTE[1], alpha=0.85)
    ax.bar(x + width, r2s,   width, label="R²",   color=PALETTE[2], alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_title("Model Comparison (scaled metrics)", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    _save(fig, save_path)
    plt.show()


def plot_future_forecast(
    historical: pd.Series,
    future_temps: np.ndarray,
    last_date: pd.Timestamp,
    save_path: str | Path | None = None,
) -> None:
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=len(future_temps))
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(historical.index[-90:], historical.values[-90:],
            label="Historical (last 90 days)", color=PALETTE[0], lw=1.5)
    ax.plot(future_dates, future_temps, label="Forecast",
            color=PALETTE[3], lw=2, linestyle="--", marker="o", markersize=4)
    ax.axvline(last_date, color="grey", linestyle=":", lw=1.5)
    ax.set_title("30-Day Temperature Forecast", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Temperature (°C)")
    ax.legend()
    ax.grid(linestyle="--", alpha=0.4)
    fig.tight_layout()
    _save(fig, save_path)
    plt.show()
