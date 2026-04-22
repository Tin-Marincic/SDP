# Sarajevo PM2.5 Forecasting System

This project predicts **PM2.5 air pollution levels in Sarajevo** using historical air-quality and meteorological data. It combines PM2.5 measurements from **OpenAQ** with hourly weather data from **Open-Meteo**, applies time-series feature engineering, compares multiple machine learning models, and saves the best-performing model for **multi-horizon forecasting**.

The system currently supports:

- **1-hour, 3-hour, and 6-hour ahead PM2.5 forecasting**
- incremental PM2.5 and weather data fetching
- merged dataset rebuilding and cleaning
- feature engineering for time-series prediction
- model comparison across several machine learning algorithms
- automated prediction logging
- delayed evaluation against actual future observations
- periodic retraining
- experiment tracking for feature-set and retraining analysis
- a Streamlit dashboard for monitoring results
- optional Windows Task Scheduler automation

---

## Project Overview

The project is designed as a localized forecasting workflow for Sarajevo. Instead of being only a one-time modeling experiment, it acts as a small forecasting system that can:

1. fetch the latest available PM2.5 and weather data
2. rebuild the processed dataset
3. generate features for inference
4. train and compare candidate models for each forecast horizon
5. save the best model for each horizon
6. log forecasts to history
7. evaluate older forecasts once the true PM2.5 values become available
8. visualize the current system state through a dashboard

---

## Forecast Horizons

The system predicts PM2.5 for:

- **+1 hour**
- **+3 hours**
- **+6 hours**

A separate model is trained and saved for each horizon.

---

## Data Sources

### 1. Air Quality Data
PM2.5 data is collected from the **OpenAQ API** using Sarajevo monitoring-station data.

### 2. Meteorological Data
Weather data is collected from the **Open-Meteo API** for Sarajevo.

The final processed dataset is created by merging both sources on a shared hourly timeline.

---

## Features Used for Forecasting

The forecasting pipeline uses a combination of temporal, lag-based, rolling, and meteorological features.

### Time-based features
- `hour`
- `day_of_week`
- `month`

### Cyclical encodings
- `hour_sin`
- `hour_cos`
- `month_sin`
- `month_cos`

### PM2.5 lag features
- `pm25_lag1`
- `pm25_lag3`
- `pm25_lag6`
- `pm25_lag12`
- `pm25_lag24`

### Rolling statistics
- `pm25_roll3`
- `pm25_roll6`
- `pm25_roll24`

### Meteorological variables
- `temperature_2m`
- `relative_humidity_2m`
- `surface_pressure`
- `cloud_cover`
- `wind_speed_10m`
- `wind_direction_10m`
- `precipitation`

### Forecast targets
The training pipeline creates separate target variables for:
- next 1 hour PM2.5
- next 3 hours PM2.5
- next 6 hours PM2.5

---

## Models Compared

The training pipeline compares several candidate models:

- Linear Regression
- Ridge Regression
- Random Forest
- Gradient Boosting
- Extra Trees
- XGBoost

For each forecast horizon, the best-performing model is automatically selected and saved as the active model.

---

## Project Structure

```text
SDP/
│
├── archive/                               # older experimental scripts / models
│
├── data/
│   ├── raw/
│   │   ├── sarajevo_pm25_hourly.csv
│   │   └── sarajevo_weather_hourly.csv
│   │
│   └── processed/
│       ├── sarajevo_final_dataset.csv
│       ├── feature_set_comparison_summary.csv
│       ├── retraining_backtest_summary.csv
│       ├── retraining_effect_summary.csv
│       └── eda_figures/
│
├── logs/
│   ├── pipeline_run.log
│   ├── prediction_history.csv
│   └── retraining_history.csv
│
├── models/
│   ├── archive/                           # archived trained model versions
│   ├── current_model_h1.pkl
│   ├── current_model_h3.pkl
│   ├── current_model_h6.pkl
│   ├── model_metadata_h1.json
│   ├── model_metadata_h3.json
│   ├── model_metadata_h6.json
│   ├── current_model.pkl                  # legacy 1h model (optional/backward compatibility)
│   └── model_metadata.json                # legacy 1h metadata (optional/backward compatibility)
│
├── src/
│   ├── fetch_pm25.py
│   ├── fetch_weather.py
│   ├── merge_clean.py
│   ├── features.py
│   ├── train_model.py
│   ├── predict_and_log.py
│   ├── evaluate_predictions.py
│   ├── daily_pipeline.py
│   │
│   ├── experiments/
│   │   ├── compare_feature_sets.py
│   │   ├── backtest_retraining_vs_static.py
│   │   └── analyze_retraining_effect.py
│   │
│   └── visualization/
│       └── generate_eda_figures.py
│
├── dashboard.py
├── run_daily_pipeline.bat
├── requirements.txt
└── README.md
Setup Instructions
1. Create and activate a virtual environment
Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
Git Bash
python -m venv .venv
source .venv/Scripts/activate
2. Install dependencies
pip install -r requirements.txt
3. Create a .env file

Create a .env file in the project root with:

OPENAQ_API_KEY=your_openaq_api_key_here
Main Scripts

It is recommended to run the project from the project root using module syntax.

Fetch PM2.5 data
python -m src.fetch_pm25
Fetch weather data
python -m src.fetch_weather
Merge and clean data
python -m src.merge_clean
Train and select the best models
python -m src.train_model
Log new forecasts
python -m src.predict_and_log
Evaluate pending forecasts
python -m src.evaluate_predictions
Run the full daily pipeline
python -m src.daily_pipeline
Experiment and Analysis Scripts
Compare PM-only vs PM + weather feature sets
python -m src.experiments.compare_feature_sets
Backtest retraining vs static models
python -m src.experiments.backtest_retraining_vs_static
Analyze real retraining effects from logged results
python -m src.experiments.analyze_retraining_effect
Generate EDA figures
python -m src.visualization.generate_eda_figures

The EDA figures are saved in:

data/processed/eda_figures/
Dashboard

Run the Streamlit dashboard with:

streamlit run dashboard.py

If needed:

python -m streamlit run dashboard.py

The dashboard shows:

latest available PM2.5 value
current PM2.5 category
data freshness / lag
1h / 3h / 6h forecasts
active model metrics and model comparison
candidate model comparison
dataset quality overview
latest available weather conditions
latest inference feature snapshot
recent PM2.5 trend with forecast points
prediction monitoring and recent forecast errors
retraining history and retraining evidence
feature-set comparison results
generated EDA figures
recent actual data table
Outputs
Processed dataset

The cleaned merged dataset is saved as:

data/processed/sarajevo_final_dataset.csv
Prediction history

Forecasts and later evaluations are saved to:

logs/prediction_history.csv
Retraining history

Retraining runs and selected model results are saved to:

logs/retraining_history.csv
Trained models

Active models and metadata are saved in:

models/
Experiment summaries

Additional experiment outputs are saved in:

data/processed/
Automation

The system can be automated using Windows Task Scheduler.

Example approach:

run run_daily_pipeline.bat
schedule it multiple times per day
keep retraining logic inside daily_pipeline.py

This allows:

frequent dataset refresh
regular forecast logging
delayed forecast evaluation
periodic model retraining