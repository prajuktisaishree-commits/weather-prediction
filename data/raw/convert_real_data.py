"""
Convert a real Open-Meteo CSV download into the project format.

Usage:
    python data/raw/convert_real_data.py

Place your downloaded Open-Meteo CSV at:
    data/raw/open-meteo-downloaded.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
INPUT_FILE = Path(__file__).parent / "open-meteo-downloaded.csv"
OUTPUT_FILE = Path(__file__).parent / "weather_data.csv"
CITY_NAME   = "Sindhnur"          # change to your city name
# ──────────────────────────────────────────────────────────────────────────────


def convert(input_path: Path, output_path: Path, city: str) -> None:
    # Read skipping the 3-line Open-Meteo metadata header
    df = pd.read_csv(input_path, skiprows=3)
    print(f"Loaded {len(df):,} rows from {input_path.name}")
    print(f"Columns found: {df.columns.tolist()}")

    # Parse datetime
    df["time"] = pd.to_datetime(df["time"])
    df["date"] = df["time"].dt.date

    # ── Map whatever columns exist to our standard names ──────────────────────
    col_map = {
        "temperature_2m (°C)":        "temperature_c",
        "relative_humidity_2m (%)":   "humidity_pct",
        "precipitation (mm)":         "precipitation_mm",
        "wind_speed_10m (km/h)":      "wind_speed_kmh",
        "surface_pressure (hPa)":     "pressure_hpa",
    }

    agg_dict = {}
    for src_col, dst_col in col_map.items():
        if src_col in df.columns:
            agg_dict[dst_col] = (src_col, "mean" if dst_col != "precipitation_mm" else "sum")

    if not agg_dict:
        raise ValueError("No recognised columns found. Check column names in your CSV.")

    # Aggregate hourly → daily
    daily = df.groupby("date").agg(**agg_dict).reset_index()
    daily["date"] = pd.to_datetime(daily["date"])
    daily["city"] = city

    # Fill missing columns with sensible defaults
    if "wind_speed_kmh" not in daily.columns:
        print("  wind_speed_kmh not found — filling with random realistic values")
        np.random.seed(42)
        daily["wind_speed_kmh"] = np.round(np.abs(np.random.normal(15, 5, len(daily))), 1)

    if "pressure_hpa" not in daily.columns:
        print("  pressure_hpa not found — filling with random realistic values")
        np.random.seed(43)
        daily["pressure_hpa"] = np.round(np.random.normal(1013, 8, len(daily)), 1)

    # Round
    daily["temperature_c"]    = daily["temperature_c"].round(2)
    daily["humidity_pct"]     = daily["humidity_pct"].round(1)
    daily["precipitation_mm"] = daily["precipitation_mm"].round(2)

    # Final column order — matches project schema exactly
    daily = daily[[
        "date", "city", "temperature_c", "humidity_pct",
        "precipitation_mm", "wind_speed_kmh", "pressure_hpa"
    ]]

    daily.to_csv(output_path, index=False)
    print(f"\n✅ Done! {len(daily):,} days saved → {output_path}")
    print(f"   Date range: {daily['date'].min().date()} to {daily['date'].max().date()}")
    print(f"\nSample:\n{daily.head(5).to_string()}")


if __name__ == "__main__":
    if not INPUT_FILE.exists():
        print(f"❌ File not found: {INPUT_FILE}")
        print("   Place your Open-Meteo CSV at: data/raw/open-meteo-downloaded.csv")
    else:
        convert(INPUT_FILE, OUTPUT_FILE, CITY_NAME)
