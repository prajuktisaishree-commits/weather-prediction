# 🌦️ Weather Data Analysis & Prediction

A clean, modular Python project that analyses historical weather data and predicts future temperature trends using classical machine learning regression techniques. Supports both **synthetic data** (for quick testing) and **real data** from [Open-Meteo](https://open-meteo.com/).

---

## ✨ Features

| Area | What's included |
|------|----------------|
| **Data** | Synthetic data generator + real Open-Meteo data support |
| **Features** | Cyclical time encodings, lag features, rolling statistics |
| **Models** | Linear Regression, Ridge, Polynomial Ridge, Random Forest, Gradient Boosting |
| **Evaluation** | MAE, RMSE, R² with automated best-model selection |
| **Visualisation** | 6 publication-ready figures saved to `reports/figures/` |
| **Forecast** | 30-day recursive temperature forecast |
| **Tests** | `pytest` suite covering preprocessing + model layers |

---

## 📁 Project Structure

```
weather-prediction/
├── data/
│   ├── raw/
│   │   ├── generate_data.py            # Synthetic data generator (for quick testing)
│   │   ├── convert_real_data.py        # Converts Open-Meteo CSV → project format
│   │   ├── open-meteo-downloaded.csv   # Your downloaded Open-Meteo CSV (optional)
│   │   └── weather_data.csv            # Final CSV used by pipeline (git-ignored)
│   └── processed/
│       └── weather_processed.csv       # Feature-engineered CSV (git-ignored)
│
├── src/
│   ├── data/
│   │   └── preprocess.py           # Cleaning, feature engineering, scaling
│   ├── models/
│   │   └── train.py                # Model catalogue, training, evaluation, persistence
│   ├── visualization/
│   │   └── plots.py                # All matplotlib/seaborn figures
│   └── utils/
│       └── helpers.py              # Logging, directory utils, JSON serialisation
│
├── tests/
│   └── test_pipeline.py            # pytest unit tests
│
├── models/                         # Saved .pkl files (git-ignored)
├── reports/
│   └── figures/                    # Auto-generated PNGs
├── docs/                           # Extended documentation (optional)
│
├── main.py                         # ▶ Single entry-point for the full pipeline
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Quick Start

### 1 — Clone & install dependencies

```bash
git clone https://github.com/prajuktisaishree-commits/weather-prediction.git
cd weather-prediction
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

### 2 — Prepare your data

You have **two options** — pick one:

---

#### Option A — Synthetic Data (Quick testing, no download needed)

Generates 10 years of realistic fake weather data instantly:

```bash
python data/raw/generate_data.py
```

---

#### Option B — Real Data from Open-Meteo (Recommended)

**Step 1 — Download the data:**
1. Go to **https://open-meteo.com/en/docs**
2. Search your city to auto-fill latitude & longitude
3. Under **Hourly Variables** select:
   - Temperature (2m)
   - Relative Humidity (2m)
   - Precipitation
   - Wind Speed (10m) *(optional but recommended)*
   - Surface Pressure *(optional but recommended)*
4. Set **Date Range**: `2015-01-01` → `2024-12-31` (longer = better results)
5. Click **Download CSV**

> ⚠️ Minimum **2 years** of data required. The pipeline uses 30-day lag features and needs enough rows to train properly.

**Step 2 — Convert the downloaded CSV:**

Rename your downloaded file to `open-meteo-downloaded.csv`, place it in `data/raw/`, then run:

```bash
python data/raw/convert_real_data.py
```

This converts the Open-Meteo format into the project schema and saves it as `data/raw/weather_data.csv`. It automatically handles missing columns and prints what it found.

To change the city name, open `convert_real_data.py` and update:
```python
CITY_NAME = "YourCity"   # line 16
```

---

### 3 — Run the full pipeline

```bash
python main.py
```

This will:
1. Preprocess and save `data/processed/weather_processed.csv`
2. Train all five models and print metrics
3. Save the best model to `models/best_model.pkl`
4. Write six figures to `reports/figures/`
5. Print a 30-day temperature forecast

---

### 4 — Run tests

```bash
python -m pytest tests/ -v
```

---

## 📊 Models

| Model | Notes |
|-------|-------|
| `LinearRegression` | Baseline OLS |
| `Ridge` | L2-regularised linear model |
| `PolynomialRidge_deg2` | Degree-2 polynomial features + Ridge |
| `RandomForest` | 200 trees, max depth 12 |
| `GradientBoosting` | 300 estimators, lr 0.05 |

The pipeline automatically selects the model with the highest R² on the held-out test set.

---

## 📈 Output Figures

After running `main.py` the following PNGs appear in `reports/figures/`:

1. `01_temperature_overview.png` — Raw temperature, 30-day rolling mean, precipitation
2. `02_monthly_boxplot.png` — Temperature distribution per month
3. `03_correlation_heatmap.png` — Pearson correlations between weather variables
4. `04_actual_vs_predicted.png` — Best model: time-series overlay + scatter plot
5. `05_model_comparison.png` — MAE / RMSE / R² bar chart across all models
6. `06_future_forecast.png` — 30-day ahead temperature forecast

---

## 🔧 Configuration

Key ML constants live in `src/data/preprocess.py`:

```python
FEATURE_COLS = [...]   # Input features used by all models
TARGET_COL   = "temperature_c"
```

Adjust `test_years` in `split_and_scale()` to change the train/test boundary.

---

## 🛠️ Tech Stack

- **Python 3.10+**
- pandas · NumPy · scikit-learn
- Matplotlib · Seaborn
- pytest

---

## 📜 License

MIT — free to use, adapt, and distribute.
