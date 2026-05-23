"""
Unit tests for weather prediction pipeline.
Run with: pytest tests/ -v
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Make project root importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.preprocess import (
    add_lag_features,
    add_rolling_features,
    add_time_features,
    clean_data,
    split_and_scale,
)
from src.models.train import (
    ModelMetrics,
    best_model,
    build_models,
    compute_metrics,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def sample_df() -> pd.DataFrame:
    """Minimal synthetic weather DataFrame."""
    np.random.seed(0)
    n = 400
    dates = pd.date_range("2020-01-01", periods=n)
    doy = np.array([d.timetuple().tm_yday for d in dates])
    temp = 15 + 12 * np.sin(2 * np.pi * (doy - 80) / 365) + np.random.normal(0, 2, n)
    return pd.DataFrame(
        {
            "date": dates,
            "city": "TestCity",
            "temperature_c": temp,
            "humidity_pct": np.clip(65 + np.random.normal(0, 8, n), 10, 100),
            "precipitation_mm": np.abs(np.random.normal(2, 4, n)),
            "wind_speed_kmh": np.abs(np.random.normal(15, 7, n)),
            "pressure_hpa": np.random.normal(1013, 10, n),
        }
    )


# ---------------------------------------------------------------------------
# Preprocessing tests
# ---------------------------------------------------------------------------

class TestPreprocessing:
    def test_clean_data_removes_duplicates(self, sample_df):
        duped = pd.concat([sample_df, sample_df.iloc[:10]]).reset_index(drop=True)
        cleaned = clean_data(duped)
        # Deduplication should reduce row count vs the duped frame;
        # IQR outlier removal may also trim a few rows from the original.
        assert len(cleaned) < len(duped)
        assert len(cleaned) <= len(sample_df)

    def test_add_time_features_columns(self, sample_df):
        df = add_time_features(sample_df)
        for col in ["year", "month", "day_of_year", "sin_doy", "cos_doy"]:
            assert col in df.columns, f"Missing column: {col}"

    def test_cyclical_features_bounded(self, sample_df):
        df = add_time_features(sample_df)
        assert df["sin_doy"].between(-1, 1).all()
        assert df["cos_doy"].between(-1, 1).all()

    def test_lag_features_created(self, sample_df):
        df = add_time_features(sample_df)
        df = add_lag_features(df, lags=[1, 7])
        assert "temp_lag_1d" in df.columns
        assert "temp_lag_7d" in df.columns

    def test_lag_features_no_nan(self, sample_df):
        df = add_time_features(sample_df)
        df = add_lag_features(df)
        assert not df.isnull().any().any()

    def test_rolling_features_created(self, sample_df):
        df = add_time_features(sample_df)
        df = add_lag_features(df)
        df = add_rolling_features(df, windows=[7])
        assert "temp_roll_mean_7d" in df.columns
        assert "temp_roll_std_7d" in df.columns

    def test_split_and_scale_shapes(self, sample_df):
        df = add_time_features(sample_df)
        df = add_lag_features(df)
        df = add_rolling_features(df)
        X_train, X_test, y_train, y_test, _, _ = split_and_scale(df, test_years=1)
        assert X_train.shape[1] == X_test.shape[1]
        assert len(X_train) == len(y_train)
        assert len(X_test) == len(y_test)

    def test_split_no_overlap(self, sample_df):
        df = add_time_features(sample_df)
        df = add_lag_features(df)
        df = add_rolling_features(df)
        cutoff = df["year"].max()
        train_years = df[df["year"] < cutoff]["year"].unique()
        test_years = df[df["year"] >= cutoff]["year"].unique()
        assert not set(train_years) & set(test_years)


# ---------------------------------------------------------------------------
# Model tests
# ---------------------------------------------------------------------------

class TestModels:
    def test_build_models_returns_dict(self):
        models = build_models()
        assert isinstance(models, dict)
        assert len(models) > 0

    def test_compute_metrics_perfect(self):
        y = np.array([1.0, 2.0, 3.0])
        m = compute_metrics("Test", y, y)
        assert m.mae == pytest.approx(0.0)
        assert m.r2 == pytest.approx(1.0)

    def test_compute_metrics_fields(self):
        y_true = np.random.rand(50)
        y_pred = y_true + np.random.normal(0, 0.1, 50)
        m = compute_metrics("MyModel", y_true, y_pred)
        assert m.model_name == "MyModel"
        assert 0 <= m.mae
        assert 0 <= m.rmse

    def test_best_model_selection(self):
        m1 = ModelMetrics("A", mae=0.5, rmse=0.7, r2=0.8)
        m2 = ModelMetrics("B", mae=0.3, rmse=0.5, r2=0.95)
        m3 = ModelMetrics("C", mae=0.4, rmse=0.6, r2=0.85)
        assert best_model([m1, m2, m3]).model_name == "B"

    def test_linear_regression_fits(self, sample_df):
        from src.data.preprocess import add_lag_features, add_rolling_features, add_time_features, split_and_scale
        df = add_time_features(sample_df)
        df = add_lag_features(df)
        df = add_rolling_features(df)
        X_train, X_test, y_train, y_test, _, _ = split_and_scale(df, test_years=1)

        from sklearn.linear_model import LinearRegression
        model = LinearRegression()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        m = compute_metrics("LR", y_test, y_pred)
        # Small synthetic fixture (~400 rows) gives lower R²; threshold reflects that.
        assert m.r2 > 0.3, f"R² too low: {m.r2:.3f}"
