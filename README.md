# Sarajevo PM2.5 Forecasting System

An end-to-end machine learning system for forecasting hourly PM2.5 air pollution in Sarajevo, Bosnia and Herzegovina. The system combines observed PM2.5 measurements from OpenAQ with meteorological data from Open-Meteo, builds time-series forecasting features, trains horizon-specific models, evaluates them using rolling-origin validation, logs operational forecasts, evaluates forecasts when observations become available, and presents results in a Streamlit dashboard.

The project is designed as a reproducible forecasting pipeline rather than a single notebook. It supports research evaluation, thesis reporting, and prototype decision-support monitoring.

---

## Key Features

- Multi-horizon PM2.5 forecasting for 1-hour, 3-hour, and 6-hour horizons
- Automated PM2.5 data collection from OpenAQ
- Historical and forecast weather collection from Open-Meteo
- Data cleaning, validation, and hourly time-series alignment
- Lag, rolling-window, calendar, cyclic, and weather-based feature engineering
- Horizon-specific model training and model metadata export
- Rolling-origin time-series evaluation
- Persistence and rolling-baseline comparison
- PM-only versus PM-plus-weather feature-set analysis
- Seasonal, monthly, and high-pollution error analysis
- Threshold-warning metrics for decision-support evaluation
- Forecast uncertainty and residual summaries
- Operational forecast logging with delayed evaluation
- Streamlit dashboard for monitoring forecasts, model evidence, and data freshness
- Automated pipeline execution with normal, report-refresh, and full-refresh modes
- Test suite covering time-series integrity, prediction guards, and timestamp parsing

---

## System Overview

The system follows a modular pipeline:

```text
OpenAQ PM2.5 data
        │
        ▼
src/fetch_pm25.py
        │
        ▼
data/raw/sarajevo_pm25_hourly.csv


Open-Meteo weather data
        │
        ▼
src/fetch_weather.py
        │
        ▼
data/raw/sarajevo_weather_hourly.csv


Raw PM2.5 + raw weather
        │
        ▼
src/merge_clean.py
        │
        ▼
data/processed/sarajevo_final_dataset.csv
        │
        ▼
src/features.py
        │
        ▼
src/train_model.py
        │
        ▼
models/current_model_h1.pkl
models/current_model_h3.pkl
models/current_model_h6.pkl
        │
        ▼
src/predict_and_log.py
        │
        ▼
logs/prediction_history.csv
        │
        ▼
src/evaluate_predictions.py
        │
        ▼
src/evaluations/prediction_history_summary.py
        │
        ▼
dashboard.py
```

The pipeline separates historical model evaluation from operational forecast logging. Historical model-selection results are produced using rolling-origin evaluation, while operational prediction history records real forecast attempts and evaluates them only when the corresponding PM2.5 observation becomes available.

---

## Forecast Horizons

The system trains and serves separate models for each forecast horizon:

| Horizon | Target |
|---:|---|
| 1 hour | PM2.5 one hour after the latest valid observation |
| 3 hours | PM2.5 three hours after the latest valid observation |
| 6 hours | PM2.5 six hours after the latest valid observation |

Active model artifacts:

```text
models/current_model_h1.pkl
models/current_model_h3.pkl
models/current_model_h6.pkl
```

Model metadata:

```text
models/model_metadata_h1.json
models/model_metadata_h3.json
models/model_metadata_h6.json
```

Each metadata file stores the selected model name, horizon, evaluation metrics, feature columns, training timestamp, row counts, and evaluation configuration.

---

## Data Sources

### PM2.5 observations

PM2.5 measurements are collected from OpenAQ and stored in:

```text
data/raw/sarajevo_pm25_hourly.csv
```

The PM2.5 ingestion script supports incremental updates, pagination, retry handling, timestamp normalization, duplicate removal, and chronological sorting.

### Weather data

Weather data is collected from Open-Meteo and stored in:

```text
data/raw/sarajevo_weather_hourly.csv
```

The weather data includes:

- archived historical weather for past timestamps
- forecast weather for near-future prediction targets

Weather variables used by the system:

```text
temperature_2m
relative_humidity_2m
surface_pressure
cloud_cover
wind_speed_10m
wind_direction_10m
precipitation
```

---

## Feature Engineering

Feature engineering is implemented in:

```text
src/features.py
```

The dataset is reindexed onto a continuous hourly timeline before lag and rolling features are created. This prevents a missing timestamp from incorrectly turning the previous available row into a false hourly lag.

### PM2.5 features

```text
pm25
pm25_lag1
pm25_lag3
pm25_lag6
pm25_lag12
pm25_lag24
pm25_roll3
pm25_roll6
pm25_roll24
```

Rolling PM2.5 features are calculated from shifted values, so they use only previous observations.

### Time features

```text
hour
day_of_week
month
hour_sin
hour_cos
month_sin
month_cos
```

### Weather features

```text
temperature_2m
relative_humidity_2m
surface_pressure
cloud_cover
wind_speed_10m
precipitation
wind_dir_sin
wind_dir_cos
```

Wind direction is represented using sine and cosine components instead of raw degrees.

### Target columns

```text
target_pm25_t_plus_1h
target_pm25_t_plus_3h
target_pm25_t_plus_6h
```

---

## Model Training

Training is implemented in:

```text
src/train_model.py
```

The project uses expanding-window rolling-origin evaluation for time-series model selection.

Default evaluation configuration:

```text
rolling_splits = 5
initial_train_ratio = 0.60
```

Candidate models:

- Persistence Baseline
- Linear Regression
- Ridge Regression
- Random Forest
- Gradient Boosting
- Extra Trees
- XGBoost, when installed

Model selection is based on:

1. lowest RMSE
2. lowest MAE as a tie-breaker
3. highest R² as a final tie-breaker

After model-family selection, the final active model for each horizon is retrained on all usable historical feature rows for that horizon.

Training command:

```bash
python -m src.train_model --horizons 1 3 6 --rolling-splits 5 --initial-train-ratio 0.60
```

---

## Automated Pipeline

Pipeline orchestration is implemented in:

```text
src/daily_pipeline.py
```

The pipeline is the preferred entry point for normal operation and final output regeneration.

### Normal daily pipeline

```bash
python -m src.daily_pipeline
```

The normal pipeline performs:

1. PM2.5 data fetching
2. weather data fetching
3. dataset merge and cleaning
4. pending forecast evaluation
5. scheduled retraining when the configured weekly retraining day is reached
6. forecast generation and logging
7. final forecast evaluation pass
8. prediction-history summary generation

### Full refresh pipeline

```bash
python -m src.daily_pipeline --full-refresh
```

The full-refresh mode performs a complete regeneration of the core system outputs:

1. PM2.5 data fetching
2. weather data fetching
3. dataset merge and cleaning
4. pending forecast evaluation
5. feature-generation check
6. forced model retraining
7. core evaluation report refresh
8. EDA figure regeneration
9. forecast generation and logging
10. final forecast evaluation pass
11. prediction-history summary generation
12. test-suite execution

This is the recommended command for reproducing the main project outputs.

### Report refresh without forced retraining

```bash
python -m src.daily_pipeline --refresh-reports
```

This regenerates core evaluation reports and EDA figures without automatically forcing model retraining.

### Force retraining

```bash
python -m src.daily_pipeline --force-retrain --horizons 1 3 6
```

### Skip retraining

```bash
python -m src.daily_pipeline --skip-retrain
```

### Full refresh without tests

```bash
python -m src.daily_pipeline --full-refresh --skip-tests
```

---

## Forecast Logging

Forecast generation and logging are implemented in:

```text
src/predict_and_log.py
```

Forecast command:

```bash
python -m src.predict_and_log --horizons 1 3 6
```

Forecasts are stored in:

```text
logs/prediction_history.csv
```

Each forecast row records:

- prediction timestamp
- latest available actual timestamp
- target timestamp
- forecast horizon
- wall-clock lead time
- latest actual PM2.5 value
- predicted PM2.5 value
- predicted PM2.5 category
- model name
- model version
- model feature count
- weather alignment basis
- inference staleness
- forecast status

The logger prevents retrospective or backfilled forecasts. A forecast is skipped when the target timestamp is not in the future relative to the prediction timestamp.

---

## Forecast Evaluation

Forecast evaluation is implemented in:

```text
src/evaluate_predictions.py
```

Evaluation command:

```bash
python -m src.evaluate_predictions
```

Pending forecasts are evaluated only after the actual PM2.5 observation for the target timestamp becomes available. Evaluated rows are updated with:

```text
actual_pm25
actual_category
absolute_error
squared_error
status
```

Prediction-history summaries are generated with:

```bash
python -m src.evaluations.prediction_history_summary
```

Main outputs:

```text
data/processed/prediction_history_cleaned.csv
data/processed/prediction_history_summary.csv
```

---

## Evaluation Reports

Evaluation scripts are located in:

```text
src/evaluations/
```

The full-refresh pipeline runs the core evaluation report scripts automatically. Individual scripts can also be run manually when needed.

### Dataset diagnostics

```bash
python -m src.evaluations.dataset_diagnostics --horizons 1 3 6 --rolling-splits 5 --initial-train-ratio 0.60
```

Outputs:

```text
data/processed/dataset_diagnostics.csv
data/processed/horizon_row_summary.csv
data/processed/rolling_origin_fold_summary.csv
```

### Baseline comparison

```bash
python -m src.evaluations.baseline_comparison --horizons 1 3 6 --rolling-splits 5 --initial-train-ratio 0.60
```

Outputs:

```text
data/processed/rolling_origin_baseline_comparison.csv
data/processed/rolling_origin_baseline_comparison_all_folds.csv
```

### Feature-set comparison

```bash
python -m src.evaluations.compare_feature_sets --horizons 1 3 6 --rolling-splits 5 --initial-train-ratio 0.60
```

Outputs:

```text
data/processed/rolling_origin_feature_set_summary.csv
data/processed/rolling_origin_feature_set_same_model_summary.csv
data/processed/rolling_origin_feature_set_all_models.csv
data/processed/rolling_origin_feature_set_all_folds.csv
```

### Rolling-origin out-of-sample metrics

```bash
python -m src.evaluations.rolling_origin_oos_metrics
```

Outputs:

```text
data/processed/rolling_origin_oos_predictions.csv
data/processed/rolling_origin_threshold_warning_metrics.csv
data/processed/rolling_origin_uncertainty_summary.csv
```

### Forecast uncertainty summary

```bash
python -m src.evaluations.forecast_uncertainty_summary --horizons 1 3 6
```

Outputs:

```text
data/processed/rolling_origin_uncertainty_summary.csv
data/processed/rolling_origin_forecast_residuals.csv
```

### Threshold-warning metrics

```bash
python -m src.evaluations.threshold_warning_metrics --horizons 1 3 6 --thresholds 35
```

Output:

```text
data/processed/rolling_origin_threshold_warning_metrics.csv
```

### Seasonal and high-pollution error analysis

```bash
python -m src.evaluations.monthly_seasonal_error_analysis --high-pm25-threshold 35
```

Outputs:

```text
data/processed/monthly_error_summary.csv
data/processed/seasonal_error_summary.csv
data/processed/high_pollution_error_summary.csv
```

### Feature importance

```bash
python -m src.evaluations.export_feature_importance --horizons 1 3 6 --top-n 10
```

Outputs:

```text
data/processed/active_model_feature_importance_h1.csv
data/processed/active_model_feature_importance_h3.csv
data/processed/active_model_feature_importance_h6.csv
data/processed/active_model_feature_importance_all_horizons.csv
data/processed/active_model_top_features_summary.csv
```

---

## Optional Extended Experiments

The core pipeline focuses on the operational forecasting system and main thesis-supporting reports. Additional heavier research experiments are available as standalone scripts.

### Seasonal feature ablation

```bash
python -m src.evaluations.seasonal_feature_ablation --horizons 1 3 6 --rolling-splits 5 --initial-train-ratio 0.60
```

Typical outputs:

```text
data/processed/rolling_origin_seasonal_feature_ablation_all_folds.csv
data/processed/rolling_origin_seasonal_feature_ablation_best_summary.csv
data/processed/rolling_origin_seasonal_feature_ablation_model_summary.csv
data/processed/rolling_origin_seasonal_feature_ablation_period_summary.csv
```

### Retraining backtest

```bash
python -m src.evaluations.backtest_retraining_vs_static
```

### Retraining effect analysis

```bash
python -m src.evaluations.analyze_retraining_effect
```

These extended experiments are not required for normal daily operation.

---

## EDA Figures

EDA figure generation is implemented in:

```text
src/visualization/generate_eda_figures.py
```

Command:

```bash
python -m src.visualization.generate_eda_figures
```

Figures are saved to:

```text
data/processed/eda_figures/
```

---

## Dashboard

The dashboard is implemented in:

```text
dashboard.py
```

Run with:

```bash
streamlit run dashboard.py
```

or:

```bash
python -m streamlit run dashboard.py
```

Dashboard sections include:

- latest PM2.5 status
- data freshness
- weather overview
- live forecast preview
- active model summary
- model metadata
- recent PM2.5 trend
- prediction-history monitoring
- model evaluation evidence
- baseline comparison
- feature-set comparison
- threshold-warning metrics
- uncertainty summaries
- retraining history
- EDA figures
- recent actual observations

The dashboard does not display fake live forecasts when target times have already passed or when the inference row is too stale. In those cases, it reports the reason forecast generation is unavailable.

---

## Installation

### Requirements

- Python 3.10 or newer recommended
- OpenAQ API key
- Internet access for data-fetching scripts
- Windows PowerShell, Git Bash, or another shell capable of running Python commands

### Create a virtual environment

PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Git Bash:

```bash
python -m venv .venv
source .venv/Scripts/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Environment variables

Create a `.env` file in the project root based on `.env.example`:

```env
OPENAQ_API_KEY=your_openaq_api_key_here
```

The `.env` file is local-only and should not be committed or submitted.

---

## Tests

Tests are located in:

```text
tests/
```

Run the test suite:

```bash
python -m pytest -q
```

Expected result:

```text
18 passed
```

The tests cover:

- feature generation
- horizon target construction
- hourly lag behavior across missing timestamps
- rolling-feature leakage prevention
- rolling-origin split logic
- disabled legacy holdout guard
- prediction future-time guards
- stale inference-row guards
- duplicate prediction-log guards
- mixed timestamp parsing regression

---

## Project Structure

```text
SDP/
├── data/
│   ├── raw/
│   │   ├── sarajevo_pm25_hourly.csv
│   │   └── sarajevo_weather_hourly.csv
│   └── processed/
│       ├── sarajevo_final_dataset.csv
│       ├── dataset_diagnostics.csv
│       ├── horizon_row_summary.csv
│       ├── rolling_origin_fold_summary.csv
│       ├── rolling_origin_baseline_comparison.csv
│       ├── rolling_origin_feature_set_summary.csv
│       ├── rolling_origin_oos_predictions.csv
│       ├── rolling_origin_threshold_warning_metrics.csv
│       ├── rolling_origin_uncertainty_summary.csv
│       └── eda_figures/
├── logs/
│   ├── prediction_history.csv
│   └── retraining_history.csv
├── models/
│   ├── current_model_h1.pkl
│   ├── current_model_h3.pkl
│   ├── current_model_h6.pkl
│   ├── model_metadata_h1.json
│   ├── model_metadata_h3.json
│   └── model_metadata_h6.json
├── src/
│   ├── baselines.py
│   ├── daily_pipeline.py
│   ├── evaluate_predictions.py
│   ├── features.py
│   ├── fetch_pm25.py
│   ├── fetch_weather.py
│   ├── merge_clean.py
│   ├── predict_and_log.py
│   ├── train_model.py
│   ├── evaluations/
│   └── visualization/
├── tests/
├── dashboard.py
├── run_daily_pipeline.bat
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Important Outputs

Processed dataset:

```text
data/processed/sarajevo_final_dataset.csv
```

Forecast log:

```text
logs/prediction_history.csv
```

Prediction-history summary:

```text
data/processed/prediction_history_summary.csv
```

Retraining history:

```text
logs/retraining_history.csv
```

Active model files:

```text
models/current_model_h1.pkl
models/current_model_h3.pkl
models/current_model_h6.pkl
```

Model metadata files:

```text
models/model_metadata_h1.json
models/model_metadata_h3.json
models/model_metadata_h6.json
```

Main evaluation outputs:

```text
data/processed/dataset_diagnostics.csv
data/processed/horizon_row_summary.csv
data/processed/rolling_origin_fold_summary.csv
data/processed/rolling_origin_baseline_comparison.csv
data/processed/rolling_origin_baseline_comparison_all_folds.csv
data/processed/rolling_origin_feature_set_summary.csv
data/processed/rolling_origin_feature_set_same_model_summary.csv
data/processed/rolling_origin_oos_predictions.csv
data/processed/rolling_origin_threshold_warning_metrics.csv
data/processed/rolling_origin_uncertainty_summary.csv
data/processed/monthly_error_summary.csv
data/processed/seasonal_error_summary.csv
data/processed/high_pollution_error_summary.csv
data/processed/active_model_top_features_summary.csv
```

EDA figures:

```text
data/processed/eda_figures/
```

---

## Reproducibility Notes

The primary reproducibility command is:

```bash
python -m src.daily_pipeline --full-refresh
```

This command regenerates the core active models, evaluation outputs, EDA figures, prediction-history summary, and test results.

The reported model-selection metrics are based on rolling-origin evaluation rather than random train-test splitting. Final active models are retrained on all usable historical feature rows after selecting the best-performing model family for each horizon.

Historical evaluation uses archived weather for past timestamps. Operational forecast logging uses available weather forecasts for future target timestamps. As a result, offline model-selection metrics should be interpreted as retrospective evaluation evidence, while prediction-history metrics represent operational forecast behavior and require enough logged forecasts before strong conclusions can be drawn.

---

## Repository Hygiene

The repository should include source code, configuration templates, tests, documentation, selected model artifacts, and generated thesis-supporting outputs.

The repository should not include local credentials, local virtual environments, or generated Python cache files.

Excluded local-only files and directories:

```text
.env
.venv/
.pytest_cache/
__pycache__/
*.pyc
```

Safe environment template:

```text
.env.example
```

---

## Methodological Limitations

The system is a research and decision-support prototype, not an official public-health warning service.

Main limitations:

- PM2.5 forecasting is substantially harder during winter and high-pollution episodes.
- Logged operational forecast accuracy depends on the number of evaluated real forecast attempts.
- Historical model evaluation uses archived target-time weather, while live forecasting depends on forecast weather availability and quality.
- Data gaps affect the availability of lag and rolling-window features.
- Weather variables are useful especially at longer horizons, while very short-horizon forecasts are strongly influenced by recent PM2.5 history.
