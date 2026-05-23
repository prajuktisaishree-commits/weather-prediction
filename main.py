"""
main.py — End-to-end pipeline:
  1. Preprocess raw weather data
  2. Train & evaluate multiple regression models
  3. Save the best model
  4. Generate all report figures
  5. Produce a 30-day future forecast
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.preprocess import (
    FEATURE_COLS,
    TARGET_COL,
    run_pipeline,
    split_and_scale,
)
from src.models.train import (
    best_model,
    build_models,
    predict_future,
    save_model,
    train_and_evaluate,
)
from src.utils.helpers import save_metrics_json, setup_logging
from src.visualization.plots import (
    plot_actual_vs_predicted,
    plot_correlation_heatmap,
    plot_future_forecast,
    plot_model_comparison,
    plot_monthly_boxplot,
    plot_temperature_overview,
)

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent


def main() -> None:
    setup_logging()

    # ------------------------------------------------------------------
    # 1. Preprocess
    # ------------------------------------------------------------------
    logger.info("=== Step 1: Preprocessing ===")
    df = run_pipeline(
        raw_path=ROOT / "data/raw/weather_data.csv",
        processed_dir=ROOT / "data/processed",
    )

    # ------------------------------------------------------------------
    # 2. Split & scale
    # ------------------------------------------------------------------
    logger.info("=== Step 2: Splitting & Scaling ===")
    X_train, X_test, y_train, y_test, feat_scaler, tgt_scaler = split_and_scale(df)

    # ------------------------------------------------------------------
    # 3. Train & evaluate
    # ------------------------------------------------------------------
    logger.info("=== Step 3: Training Models ===")
    models = build_models()
    fitted_models, metrics_list = train_and_evaluate(models, X_train, X_test, y_train, y_test)

    print("\n--- Model Results ---")
    for m in sorted(metrics_list, key=lambda x: -x.r2):
        print(f"  {m}")

    best = best_model(metrics_list)
    print(f"\n  Best model: {best.model_name}  (R² = {best.r2:.4f})")

    # ------------------------------------------------------------------
    # 4. Save artefacts
    # ------------------------------------------------------------------
    models_dir = ROOT / "models"
    save_model(fitted_models[best.model_name], models_dir / "best_model.pkl")
    save_metrics_json(metrics_list, models_dir / "metrics.json")

    # ------------------------------------------------------------------
    # 5. Report figures
    # ------------------------------------------------------------------
    logger.info("=== Step 4: Generating Figures ===")
    figs = ROOT / "reports/figures"

    plot_temperature_overview(df, save_path=figs / "01_temperature_overview.png")
    plot_monthly_boxplot(df, save_path=figs / "02_monthly_boxplot.png")
    plot_correlation_heatmap(df, save_path=figs / "03_correlation_heatmap.png")

    best_fitted = fitted_models[best.model_name]
    y_pred_best = best_fitted.predict(X_test)
    plot_actual_vs_predicted(
        y_test, y_pred_best, model_name=best.model_name,
        target_scaler=tgt_scaler,
        save_path=figs / "04_actual_vs_predicted.png",
    )
    plot_model_comparison(metrics_list, save_path=figs / "05_model_comparison.png")

    # ------------------------------------------------------------------
    # 6. Future forecast
    # ------------------------------------------------------------------
    logger.info("=== Step 5: Future Forecast ===")
    last_features = feat_scaler.transform(df[FEATURE_COLS].iloc[[-1]]).ravel()
    future_temps = predict_future(
        best_fitted, last_features, feat_scaler, tgt_scaler, n_days=30
    )

    historical = pd.Series(df[TARGET_COL].values, index=df["date"])
    plot_future_forecast(
        historical, future_temps, last_date=df["date"].iloc[-1],
        save_path=figs / "06_future_forecast.png",
    )

    print(f"\n  30-day forecast (°C): {np.round(future_temps, 1).tolist()}")
    logger.info("Pipeline complete. All outputs saved under reports/ and models/")


if __name__ == "__main__":
    main()
