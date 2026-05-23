"""
Script to generate synthetic historical weather data for demonstration.
In a real project, replace this with actual data from NOAA, OpenWeatherMap, etc.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def generate_weather_data(
    city: str = "SampleCity",
    start_date: str = "2015-01-01",
    end_date: str = "2024-12-31",
    seed: int = 42,
) -> pd.DataFrame:
    np.random.seed(seed)

    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    n = len(dates)

    # Day-of-year for seasonality
    doy = np.array([d.timetuple().tm_yday for d in dates])

    # --- Temperature (°C) ---
    seasonal_temp = 15 + 12 * np.sin(2 * np.pi * (doy - 80) / 365)
    long_term_trend = np.linspace(0, 1.5, n)          # +1.5 °C warming over the period
    noise_temp = np.random.normal(0, 3, n)
    temperature = seasonal_temp + long_term_trend + noise_temp

    # --- Humidity (%) ---
    seasonal_hum = 65 - 15 * np.sin(2 * np.pi * (doy - 80) / 365)
    noise_hum = np.random.normal(0, 8, n)
    humidity = np.clip(seasonal_hum + noise_hum, 10, 100)

    # --- Precipitation (mm) ---
    base_precip = np.abs(np.random.normal(2, 4, n))
    seasonal_precip = 1 + 0.5 * np.sin(2 * np.pi * (doy - 270) / 365)
    precipitation = base_precip * seasonal_precip
    precipitation[np.random.rand(n) > 0.35] = 0        # ~65 % dry days

    # --- Wind Speed (km/h) ---
    wind_speed = np.abs(np.random.normal(15, 7, n))

    # --- Pressure (hPa) ---
    pressure = np.random.normal(1013, 10, n)

    df = pd.DataFrame(
        {
            "date": dates,
            "city": city,
            "temperature_c": np.round(temperature, 2),
            "humidity_pct": np.round(humidity, 1),
            "precipitation_mm": np.round(precipitation, 2),
            "wind_speed_kmh": np.round(wind_speed, 1),
            "pressure_hpa": np.round(pressure, 1),
        }
    )
    return df


if __name__ == "__main__":
    import os

    output_path = os.path.join(os.path.dirname(__file__), "weather_data.csv")
    df = generate_weather_data()
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df):,} rows → {output_path}")
    print(df.head())
