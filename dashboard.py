from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import altair as alt
import pandas as pd
import streamlit as st
from joblib import load

from src.features import (
    category_from_pm25,
    get_latest_inference_row,
    load_processed_dataset,
)

st.set_page_config(page_title="Sarajevo PM2.5 Forecast", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed" / "sarajevo_final_dataset.csv"
RAW_WEATHER_PATH = BASE_DIR / "data" / "raw" / "sarajevo_weather_hourly.csv"
PREDICTION_HISTORY_PATH = BASE_DIR / "logs" / "prediction_history.csv"
RETRAINING_HISTORY_PATH = BASE_DIR / "logs" / "retraining_history.csv"
FEATURE_SET_SUMMARY_PATH = BASE_DIR / "data" / "processed" / "rolling_origin_feature_set_summary.csv"
BASELINE_COMPARISON_PATH = BASE_DIR / "data" / "processed" / "rolling_origin_baseline_comparison.csv"
THRESHOLD_WARNING_METRICS_PATH = BASE_DIR / "data" / "processed" / "rolling_origin_threshold_warning_metrics.csv"
UNCERTAINTY_SUMMARY_PATH = BASE_DIR / "data" / "processed" / "rolling_origin_uncertainty_summary.csv"
ROLLING_FOLD_SUMMARY_PATH = BASE_DIR / "data" / "processed" / "rolling_origin_fold_summary.csv"
ROLLING_OOS_PREDICTIONS_PATH = BASE_DIR / "data" / "processed" / "rolling_origin_oos_predictions.csv"
RETRAINING_BACKTEST_SUMMARY_PATH = BASE_DIR / "data" / "processed" / "retraining_backtest_summary.csv"
EDA_FIGURES_DIR = BASE_DIR / "data" / "processed" / "eda_figures"

HORIZONS = [1, 3, 6]
DEFAULT_MAX_VALID_ROW_STALENESS_HOURS = 6
RECENT_EVALUATED_POINTS = 20
RECENT_EVALUATED_DAYS = 14
DISPLAY_TIMEZONE = ZoneInfo("Europe/Sarajevo")
DISPLAY_TIMEZONE_NAME = "Europe/Sarajevo"

WEATHER_COLS = [
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "precipitation",
]

EDA_IMAGE_ORDER = [
    ("figure_3_1_pm25_timeseries.png", "PM2.5 time-series"),
    ("figure_3_2_pm25_histogram.png", "PM2.5 distribution"),
    ("figure_3_3_pm25_boxplot.png", "PM2.5 boxplot"),
    ("figure_3_4_correlation_heatmap.png", "Correlation heatmap"),
]


def get_model_path(horizon_hours: int) -> Path:
    return BASE_DIR / "models" / f"current_model_h{horizon_hours}.pkl"


def get_metadata_path(horizon_hours: int) -> Path:
    return BASE_DIR / "models" / f"model_metadata_h{horizon_hours}.json"


def get_file_signature(paths: list[Path]) -> tuple[tuple[str, int], ...]:
    signature: list[tuple[str, int]] = []
    for path in paths:
        if path.exists():
            signature.append((str(path), path.stat().st_mtime_ns))
        else:
            signature.append((str(path), -1))
    return tuple(signature)


def get_model_signature(horizon_hours: int) -> tuple[tuple[str, int], ...]:
    paths = [get_model_path(horizon_hours), get_metadata_path(horizon_hours)]
    return get_file_signature(paths)


def parse_series_to_utc_naive(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", utc=True, format="mixed").dt.tz_convert(None)


def normalize_timestamp(value) -> pd.Timestamp:
    ts = pd.to_datetime(value, errors="coerce", utc=True, format="mixed")
    if pd.isna(ts):
        raise ValueError(f"Invalid timestamp: {value!r}")
    if getattr(ts, "tzinfo", None) is not None:
        return ts.tz_convert("UTC").tz_localize(None)
    return ts


def to_display_timestamp(value) -> pd.Timestamp:
    ts = pd.to_datetime(value, errors="coerce", utc=True, format="mixed")
    if pd.isna(ts):
        return pd.NaT
    if getattr(ts, "tzinfo", None) is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts.tz_convert(DISPLAY_TIMEZONE)


def to_display_naive_timestamp(value) -> pd.Timestamp:
    ts = to_display_timestamp(value)
    if pd.isna(ts):
        return pd.NaT
    return ts.tz_localize(None)


def format_timestamp(value) -> str:
    ts = to_display_timestamp(value)
    if pd.isna(ts):
        return "N/A"
    return ts.strftime("%Y-%m-%d %H:%M")


def format_timestamp_with_zone(value) -> str:
    ts = to_display_timestamp(value)
    if pd.isna(ts):
        return "N/A"
    return ts.strftime("%Y-%m-%d %H:%M %Z")


def format_datetime_columns_for_display(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    display_df = df.copy()
    for col in columns:
        if col in display_df.columns:
            display_df[col] = display_df[col].apply(format_timestamp)
    return display_df


def now_utc_naive() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(UTC)).tz_convert(None)


def now_display_timestamp() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(UTC)).tz_convert(DISPLAY_TIMEZONE)


def compute_data_lag_hours(latest_actual_time: pd.Timestamp) -> float:
    latest_actual_time = normalize_timestamp(latest_actual_time)
    lag = now_utc_naive() - latest_actual_time
    return round(lag.total_seconds() / 3600, 2)


def quality_badge_from_lag_hours(lag_hours: float) -> str:
    if lag_hours <= 2:
        return "Near real-time"
    if lag_hours <= 12:
        return "Slightly delayed"
    if lag_hours <= 48:
        return "Delayed"
    return "Severely delayed"


def forecast_readiness_badge(lag_hours: float | None) -> str:
    if lag_hours is None or pd.isna(lag_hours):
        return "Unavailable"
    if lag_hours <= 1:
        return "Ready"
    if lag_hours <= 6:
        return "Usable"
    if lag_hours <= 24:
        return "Stale"
    return "Unavailable"


def describe_target_time_relative_to_now(target_time) -> str:
    target_ts = normalize_timestamp(target_time)
    diff_hours = (target_ts - now_utc_naive()).total_seconds() / 3600

    if diff_hours < -1:
        return f"{abs(diff_hours):.1f} h behind current Sarajevo time"
    if diff_hours <= 1:
        return "Approximately at current Sarajevo time"
    return f"{diff_hours:.1f} h ahead of current Sarajevo time"


def compute_lead_time_hours(target_time) -> float:
    target_ts = normalize_timestamp(target_time)
    return round((target_ts - now_utc_naive()).total_seconds() / 3600, 3)


def label_status(value) -> str:
    if pd.isna(value):
        return "Unknown"

    value = str(value).strip().lower()

    if value == "pending_actual":
        return "Waiting for actual PM2.5"

    if value == "evaluated":
        return "Evaluated"

    return value.replace("_", " ").title()


def label_forecast_validity(is_true_forecast: bool) -> str:
    return "True forecast" if is_true_forecast else "Retrospective/backfilled"


def horizon_reliability_label(rmse: float | None) -> str:
    if rmse is None or pd.isna(rmse):
        return "Unknown"

    if rmse < 16:
        return "High"

    if rmse < 22:
        return "Medium"

    return "Lower"

def get_pm25_change_label(predicted: float, current: float) -> str:
    delta = predicted - current
    if abs(delta) < 1:
        return "Stable"
    return "Rising" if delta > 0 else "Falling"


def classify_weather_basis(target_time: pd.Timestamp, weather_df: pd.DataFrame) -> str:
    if weather_df.empty or "datetime" not in weather_df.columns:
        return "weather_source_unavailable"

    target_time = normalize_timestamp(target_time)
    if pd.isna(target_time):
        return "weather_source_unavailable"

    target_matches = weather_df[weather_df["datetime"] == target_time]
    if target_matches.empty:
        return "weather_row_missing"

    source = str(target_matches.iloc[-1].get("weather_source", "unknown")).strip().lower()

    if source == "archive":
        return "archive_weather"
    if source == "forecast":
        return "forecast_weather"
    if source == "unknown":
        return "unknown_weather_source"

    return f"{source}_weather"


def get_latest_actual_pm_time(processed_df: pd.DataFrame) -> pd.Timestamp:
    if processed_df.empty:
        raise ValueError("Processed dataset is empty.")

    actual_df = processed_df.copy()
    actual_df["datetime"] = parse_series_to_utc_naive(actual_df["datetime"])
    actual_df = actual_df.dropna(subset=["datetime"])
    actual_df = actual_df[actual_df["pm25"].notna()]

    if actual_df.empty:
        raise ValueError("No valid PM2.5 rows found in processed dataset.")

    return actual_df["datetime"].max()


def ensure_recent_inference_row(
    featured_df: pd.DataFrame,
    processed_df: pd.DataFrame,
    horizon_hours: int,
    max_valid_row_staleness_hours: int,
) -> tuple[pd.Timestamp, pd.Timestamp, float]:
    if featured_df.empty:
        raise ValueError(f"No valid inference rows available for {horizon_hours}h forecast.")

    latest_valid_time = normalize_timestamp(featured_df.iloc[-1]["datetime"])
    if pd.isna(latest_valid_time):
        raise ValueError(f"Latest valid inference row has invalid datetime for {horizon_hours}h forecast.")

    latest_actual_pm_time = get_latest_actual_pm_time(processed_df)
    staleness_delta = latest_actual_pm_time - latest_valid_time
    staleness_hours = staleness_delta.total_seconds() / 3600

    if staleness_delta > pd.Timedelta(hours=max_valid_row_staleness_hours):
        raise ValueError(
            "Latest valid inference row is stale. "
            f"Latest dataset PM timestamp: {latest_actual_pm_time.isoformat()}, "
            f"latest valid inference row: {latest_valid_time.isoformat()}, "
            f"gap: {staleness_hours:.2f} hours."
        )

    return latest_valid_time, latest_actual_pm_time, staleness_hours


def render_weather_metrics(row: pd.Series) -> None:
    top = st.columns(3)
    bottom = st.columns(2)

    top[0].metric(
        "Temperature",
        f"{float(row.get('temperature_2m', float('nan'))):.1f} °C"
        if not pd.isna(row.get("temperature_2m"))
        else "N/A",
    )
    top[1].metric(
        "Humidity",
        f"{float(row.get('relative_humidity_2m', float('nan'))):.1f} %"
        if not pd.isna(row.get("relative_humidity_2m"))
        else "N/A",
    )
    top[2].metric(
        "Pressure",
        f"{float(row.get('surface_pressure', float('nan'))):.1f} hPa"
        if not pd.isna(row.get("surface_pressure"))
        else "N/A",
    )

    bottom[0].metric(
        "Wind speed",
        f"{float(row.get('wind_speed_10m', float('nan'))):.1f} m/s"
        if not pd.isna(row.get("wind_speed_10m"))
        else "N/A",
    )
    bottom[1].metric(
        "Precipitation",
        f"{float(row.get('precipitation', float('nan'))):.2f} mm"
        if not pd.isna(row.get("precipitation"))
        else "N/A",
    )


@st.cache_data
def load_data(_signature: tuple[tuple[str, int], ...]) -> pd.DataFrame:
    return load_processed_dataset(PROCESSED_DATA_PATH)


@st.cache_data
def load_weather_data(_signature: tuple[tuple[str, int], ...]) -> pd.DataFrame:
    if not RAW_WEATHER_PATH.exists():
        return pd.DataFrame()

    df = pd.read_csv(RAW_WEATHER_PATH)
    if "datetime" not in df.columns:
        return pd.DataFrame()

    df["datetime"] = parse_series_to_utc_naive(df["datetime"])
    df = df.dropna(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)

    for col in WEATHER_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "weather_source" not in df.columns:
        df["weather_source"] = "unknown"

    return df


def build_inference_dataset(processed_df: pd.DataFrame, weather_df: pd.DataFrame) -> pd.DataFrame:
    processed = processed_df.copy()
    processed["datetime"] = parse_series_to_utc_naive(processed["datetime"])
    processed = processed.dropna(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)

    if processed.empty or weather_df.empty:
        return processed

    latest_actual_time = processed["datetime"].max()
    future_weather = weather_df[weather_df["datetime"] > latest_actual_time].copy()

    if future_weather.empty:
        return processed

    keep_cols = ["datetime"] + [col for col in WEATHER_COLS if col in future_weather.columns]
    future_weather = future_weather[keep_cols].copy()

    future_rows = pd.DataFrame({"datetime": future_weather["datetime"]})

    for col in processed.columns:
        if col != "datetime":
            future_rows[col] = pd.NA

    for col in WEATHER_COLS:
        if col in future_weather.columns:
            future_rows[col] = future_weather[col].values

    combined = pd.concat([processed, future_rows], ignore_index=True, sort=False)
    combined["datetime"] = parse_series_to_utc_naive(combined["datetime"])
    combined = combined.dropna(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)

    if "pm25" in combined.columns:
        combined["_has_pm25"] = combined["pm25"].notna().astype(int)
        combined = (
            combined.sort_values(["datetime", "_has_pm25"])
            .drop_duplicates(subset=["datetime"], keep="last")
            .drop(columns=["_has_pm25"])
            .sort_values("datetime")
            .reset_index(drop=True)
        )
    else:
        combined = combined.drop_duplicates(subset=["datetime"], keep="last").reset_index(drop=True)

    return combined


@st.cache_resource
def load_model_bundle(horizon_hours: int, _signature: tuple[tuple[str, int], ...]):
    model_path = get_model_path(horizon_hours)
    metadata_path = get_metadata_path(horizon_hours)

    if not model_path.exists() or not metadata_path.exists():
        return None, None

    model = load(model_path)
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    return model, metadata


def clean_prediction_history_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    df = df.copy()

    for col in ["prediction_made_at_utc", "latest_actual_time", "target_time", "anchor_time"]:
        if col not in df.columns:
            df[col] = pd.NaT
        df[col] = parse_series_to_utc_naive(df[col])

    numeric_cols = [
        "predicted_pm25",
        "actual_pm25",
        "absolute_error",
        "squared_error",
        "horizon_hours",
        "lead_time_hours",
    ]
    for col in numeric_cols:
        if col not in df.columns:
            df[col] = pd.NA
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["horizon_hours"] = df["horizon_hours"].fillna(1).astype(int)

    if "model_saved_at_utc" not in df.columns:
        df["model_saved_at_utc"] = ""
    df["model_saved_at_utc"] = df["model_saved_at_utc"].fillna("").astype(str).str.strip()

    if "model_name" not in df.columns:
        df["model_name"] = "Unknown"
    df["model_name"] = df["model_name"].fillna("Unknown").astype(str)

    if "status" not in df.columns:
        df["status"] = "unknown"
    df["status"] = df["status"].fillna("unknown").astype(str)

    if "weather_alignment_basis" not in df.columns:
        df["weather_alignment_basis"] = "unknown_weather_source"

    df["anchor_time"] = df["anchor_time"].fillna(df["latest_actual_time"])

    target_key = df["target_time"].dt.strftime("%Y-%m-%d %H:%M:%S").fillna("NA")
    pred_key = df["predicted_pm25"].round(10).astype(str)
    modern_mask = df["model_saved_at_utc"] != ""

    df["_dedupe_key"] = ""
    df.loc[modern_mask, "_dedupe_key"] = (
        "modern|"
        + target_key[modern_mask]
        + "|"
        + df.loc[modern_mask, "horizon_hours"].astype(str)
        + "|"
        + df.loc[modern_mask, "model_saved_at_utc"]
    )
    df.loc[~modern_mask, "_dedupe_key"] = (
        "legacy|"
        + target_key[~modern_mask]
        + "|"
        + df.loc[~modern_mask, "horizon_hours"].astype(str)
        + "|"
        + df.loc[~modern_mask, "model_name"]
        + "|"
        + pred_key[~modern_mask]
    )

    df = (
        df.sort_values(["prediction_made_at_utc", "target_time"])
        .drop_duplicates(subset=["_dedupe_key"], keep="last")
        .drop(columns=["_dedupe_key"])
        .sort_values(["horizon_hours", "target_time", "prediction_made_at_utc"])
        .reset_index(drop=True)
    )

    inferred_lead_hours = (
        df["target_time"] - df["prediction_made_at_utc"]
    ).dt.total_seconds().div(3600)
    df["lead_time_hours"] = df["lead_time_hours"].fillna(inferred_lead_hours).round(3)
    df["is_true_forecast"] = (
        df["target_time"].notna()
        & df["prediction_made_at_utc"].notna()
        & (df["target_time"] > df["prediction_made_at_utc"])
    )

    return df


def clean_retraining_history_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    df = df.copy()

    if "retrained_at_utc" not in df.columns:
        df["retrained_at_utc"] = pd.NaT
    df["retrained_at_utc"] = parse_series_to_utc_naive(df["retrained_at_utc"])

    if "horizon_hours" not in df.columns:
        df["horizon_hours"] = 1
    df["horizon_hours"] = pd.to_numeric(df["horizon_hours"], errors="coerce").fillna(1).astype(int)

    if "model_name" not in df.columns:
        df["model_name"] = "Unknown"
    df["model_name"] = df["model_name"].fillna("Unknown").astype(str)

    for col in ["mae", "rmse", "r2", "train_rows", "test_rows"]:
        if col not in df.columns:
            df[col] = pd.NA
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if "selected_as_active" not in df.columns:
        df["selected_as_active"] = False

    df["_dedupe_key"] = (
        df["horizon_hours"].astype(str)
        + "|"
        + df["model_name"]
        + "|"
        + df["mae"].round(12).astype(str)
        + "|"
        + df["rmse"].round(12).astype(str)
        + "|"
        + df["r2"].round(12).astype(str)
        + "|"
        + df["train_rows"].astype(str)
        + "|"
        + df["test_rows"].astype(str)
        + "|"
        + df["selected_as_active"].astype(str)
    )

    df = (
        df.sort_values(["retrained_at_utc", "horizon_hours", "model_name"])
        .drop_duplicates(subset=["_dedupe_key"], keep="last")
        .drop(columns=["_dedupe_key"])
        .sort_values(["horizon_hours", "retrained_at_utc", "model_name"])
        .reset_index(drop=True)
    )

    return df


@st.cache_data
def load_prediction_history(_signature: tuple[tuple[str, int], ...]) -> pd.DataFrame:
    if not PREDICTION_HISTORY_PATH.exists():
        return pd.DataFrame()
    return clean_prediction_history_df(pd.read_csv(PREDICTION_HISTORY_PATH))


@st.cache_data
def load_retraining_history(_signature: tuple[tuple[str, int], ...]) -> pd.DataFrame:
    if not RETRAINING_HISTORY_PATH.exists():
        return pd.DataFrame()
    return clean_retraining_history_df(pd.read_csv(RETRAINING_HISTORY_PATH))


@st.cache_data
def load_optional_csv(path: Path, _signature: tuple[tuple[str, int], ...]) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data
def get_eda_images(_signature: tuple[tuple[str, int], ...]) -> list[tuple[Path, str]]:
    images: list[tuple[Path, str]] = []
    for filename, caption in EDA_IMAGE_ORDER:
        image_path = EDA_FIGURES_DIR / filename
        if image_path.exists():
            images.append((image_path, caption))
    return images


def build_live_predictions(
    processed_df: pd.DataFrame,
    inference_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    max_valid_row_staleness_hours: int = DEFAULT_MAX_VALID_ROW_STALENESS_HOURS,
) -> tuple[dict[int, dict], dict[int, str]]:
    predictions: dict[int, dict] = {}
    unavailable_reasons: dict[int, str] = {}

    for horizon in HORIZONS:
        model, metadata = load_model_bundle(horizon, get_model_signature(horizon))
        if model is None or metadata is None:
            unavailable_reasons[horizon] = "No active model/metadata found."
            continue

        try:
            feature_df, latest_features, feature_columns = get_latest_inference_row(
                inference_df,
                horizon_hours=horizon,
            )

            _, latest_dataset_actual_time, inference_row_staleness_hours = ensure_recent_inference_row(
                featured_df=feature_df,
                processed_df=processed_df,
                horizon_hours=horizon,
                max_valid_row_staleness_hours=max_valid_row_staleness_hours,
            )

            latest_row = feature_df.iloc[-1]

            trained_feature_columns = metadata.get("feature_columns", feature_columns)
            missing_feature_cols = [col for col in trained_feature_columns if col not in latest_features.columns]
            if missing_feature_cols:
                unavailable_reasons[horizon] = f"Missing required trained feature columns: {missing_feature_cols}"
                continue

            latest_features = latest_features[trained_feature_columns].copy()

            latest_actual_time = normalize_timestamp(latest_row["datetime"])
            latest_actual_pm25 = float(latest_row["pm25"])
            predicted_pm25 = float(model.predict(latest_features)[0])
            target_time = latest_actual_time + pd.Timedelta(hours=horizon)
            lead_time_hours = compute_lead_time_hours(target_time)

            if lead_time_hours <= 0:
                unavailable_reasons[horizon] = (
                    f"Skipped because the +{horizon}h target is already in the past "
                    f"({lead_time_hours:.2f} h relative to now)."
                )
                continue

            metrics = metadata.get("metrics", {})

            predictions[horizon] = {
                "latest_actual_time": latest_actual_time,
                "latest_actual_pm25": latest_actual_pm25,
                "predicted_time": target_time,
                "predicted_pm25": predicted_pm25,
                "predicted_category": category_from_pm25(predicted_pm25),
                "model_name": metadata.get("model_name", "Unknown"),
                "model_saved_at_utc": metadata.get("saved_at_utc", "Unknown"),
                "metrics": metrics,
                "feature_count": metadata.get("feature_count"),
                "reliability": horizon_reliability_label(metrics.get("rmse")),
                "trend_label": get_pm25_change_label(predicted_pm25, latest_actual_pm25),
                "clock_relation": describe_target_time_relative_to_now(target_time),
                "weather_alignment_basis": classify_weather_basis(target_time, weather_df),
                "latest_dataset_actual_time": latest_dataset_actual_time,
                "inference_row_staleness_hours": inference_row_staleness_hours,
                "lead_time_hours": lead_time_hours,
            }

        except Exception as e:
            unavailable_reasons[horizon] = str(e)

    return predictions, unavailable_reasons


def build_active_model_df() -> pd.DataFrame:
    rows = []
    for horizon in HORIZONS:
        _, metadata = load_model_bundle(horizon, get_model_signature(horizon))
        if metadata is None:
            continue

        metrics = metadata.get("metrics", {})
        selection = metadata.get("selection", {})
        selection_method = selection.get("selection_method", metadata.get("selection_method", "rolling_origin"))
        rolling_splits = selection.get("rolling_origin_splits", metadata.get("rolling_splits"))
        initial_train_ratio = selection.get("initial_train_ratio", metadata.get("initial_train_ratio"))

        rows.append(
            {
                "Horizon": f"{horizon}h",
                "Active model": metadata.get("model_name", "Unknown"),
                "MAE": metrics.get("mae"),
                "RMSE": metrics.get("rmse"),
                "RMSE std": selection.get("selected_model_rmse_std"),
                "R2": metrics.get("r2"),
                "Reliability": horizon_reliability_label(metrics.get("rmse")),
                "Feature count": metadata.get("feature_count"),
                "Usable rows": metadata.get("usable_feature_rows"),
                "Evaluation protocol": selection_method,
                "Rolling folds": rolling_splits,
                "Initial train ratio": initial_train_ratio,
                "Saved at": format_timestamp(metadata.get("saved_at_utc")),
            }
        )

    return pd.DataFrame(rows)


def build_dataset_overview(df: pd.DataFrame) -> dict:
    dt = parse_series_to_utc_naive(df["datetime"]).sort_values()
    total_missing_cells = int(df.isna().sum().sum())
    duplicate_timestamps = int(dt.duplicated().sum())
    time_diff_hours = dt.diff().dt.total_seconds().div(3600)
    gaps_gt_1h = int((time_diff_hours > 1).sum())

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "start": dt.min(),
        "end": dt.max(),
        "missing_cells": total_missing_cells,
        "duplicate_timestamps": duplicate_timestamps,
        "gaps_gt_1h": gaps_gt_1h,
    }


def build_prediction_status_summary(prediction_history: pd.DataFrame) -> pd.DataFrame:
    if prediction_history.empty:
        return pd.DataFrame()

    rows = []
    for horizon in HORIZONS:
        subset = prediction_history[prediction_history["horizon_hours"] == horizon].copy()
        if subset.empty:
            continue

        subset = subset.sort_values("target_time").reset_index(drop=True)
        true_forecasts = subset[subset["is_true_forecast"]].copy()
        retrospective = subset[~subset["is_true_forecast"]].copy()
        evaluated_true = true_forecasts[true_forecasts["status"] == "evaluated"].copy()
        pending_true = true_forecasts[true_forecasts["status"] == "pending_actual"].copy()
        recent_eval = evaluated_true.sort_values("target_time").tail(RECENT_EVALUATED_POINTS)

        recent_mae = recent_eval["absolute_error"].mean() if not recent_eval.empty else None
        recent_rmse = (recent_eval["squared_error"].mean() ** 0.5) if not recent_eval.empty else None

        rows.append(
            {
                "Horizon": f"{horizon}h",
                "Total rows": len(subset),
                "True forecasts": len(true_forecasts),
                "Retrospective rows": len(retrospective),
                "Evaluated true forecasts": len(evaluated_true),
                "Pending true forecasts": len(pending_true),
                "Recent MAE": recent_mae,
                "Recent RMSE": recent_rmse,
            }
        )

    return pd.DataFrame(rows)


def get_recent_prediction_plot_frames(
    prediction_history: pd.DataFrame,
    horizon: int,
    recent_points: int = RECENT_EVALUATED_POINTS,
    recent_days: int = RECENT_EVALUATED_DAYS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    subset = prediction_history[prediction_history["horizon_hours"] == horizon].copy()
    if subset.empty:
        return pd.DataFrame(), pd.DataFrame()

    subset = subset[(subset["status"] == "evaluated") & (subset["is_true_forecast"])].copy()
    if subset.empty:
        return pd.DataFrame(), pd.DataFrame()

    subset["target_time"] = parse_series_to_utc_naive(subset["target_time"])
    subset = subset.dropna(subset=["target_time"]).sort_values("target_time")

    latest_time = subset["target_time"].max()
    window_start = latest_time - pd.Timedelta(days=recent_days)

    subset = subset[subset["target_time"] >= window_start].copy()
    subset = subset.tail(recent_points)
    subset["target_time_display"] = subset["target_time"].apply(to_display_naive_timestamp)

    avp = (
        subset[["target_time_display", "predicted_pm25", "actual_pm25"]]
        .rename(columns={"target_time_display": "target_time"})
        .set_index("target_time")
    )
    err = (
        subset[["target_time_display", "absolute_error"]]
        .rename(columns={"target_time_display": "target_time"})
        .set_index("target_time")
    )
    return avp, err


with st.sidebar:
    st.header("Dashboard controls")
    st.caption(f"Display timezone: {DISPLAY_TIMEZONE_NAME}")
    st.caption(f"Live forecast staleness threshold: {DEFAULT_MAX_VALID_ROW_STALENESS_HOURS} hours")
    if st.button("Refresh dashboard data"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()


processed_df = load_data(get_file_signature([PROCESSED_DATA_PATH]))
weather_df = load_weather_data(get_file_signature([RAW_WEATHER_PATH]))
inference_df = build_inference_dataset(processed_df, weather_df)

prediction_history = load_prediction_history(get_file_signature([PREDICTION_HISTORY_PATH]))
retraining_history = load_retraining_history(get_file_signature([RETRAINING_HISTORY_PATH]))
feature_set_summary = load_optional_csv(
    FEATURE_SET_SUMMARY_PATH,
    get_file_signature([FEATURE_SET_SUMMARY_PATH]),
)
baseline_comparison = load_optional_csv(
    BASELINE_COMPARISON_PATH,
    get_file_signature([BASELINE_COMPARISON_PATH]),
)
threshold_warning_metrics = load_optional_csv(
    THRESHOLD_WARNING_METRICS_PATH,
    get_file_signature([THRESHOLD_WARNING_METRICS_PATH]),
)
uncertainty_summary = load_optional_csv(
    UNCERTAINTY_SUMMARY_PATH,
    get_file_signature([UNCERTAINTY_SUMMARY_PATH]),
)
rolling_fold_summary = load_optional_csv(
    ROLLING_FOLD_SUMMARY_PATH,
    get_file_signature([ROLLING_FOLD_SUMMARY_PATH]),
)
rolling_oos_predictions = load_optional_csv(
    ROLLING_OOS_PREDICTIONS_PATH,
    get_file_signature([ROLLING_OOS_PREDICTIONS_PATH]),
)
retraining_backtest_summary = load_optional_csv(
    RETRAINING_BACKTEST_SUMMARY_PATH,
    get_file_signature([RETRAINING_BACKTEST_SUMMARY_PATH]),
)
eda_images = get_eda_images(
    get_file_signature([EDA_FIGURES_DIR / filename for filename, _ in EDA_IMAGE_ORDER])
)

live_predictions, unavailable_forecast_reasons = build_live_predictions(
    processed_df,
    inference_df,
    weather_df,
)
active_model_df = build_active_model_df()
dataset_overview = build_dataset_overview(processed_df)
prediction_status_df = build_prediction_status_summary(prediction_history)

dataset_latest_pm25 = float(processed_df["pm25"].iloc[-1])
dataset_latest_time = normalize_timestamp(processed_df["datetime"].iloc[-1])
dataset_latest_category = category_from_pm25(dataset_latest_pm25)
data_lag_hours = compute_data_lag_hours(dataset_latest_time)
freshness_status = quality_badge_from_lag_hours(data_lag_hours)
latest_actual_dataset_pm_time = get_latest_actual_pm_time(processed_df)

available_inference_lags = [
    pred.get("inference_row_staleness_hours")
    for pred in live_predictions.values()
    if pred.get("inference_row_staleness_hours") is not None
]
best_inference_lag = min(available_inference_lags) if available_inference_lags else None
forecast_readiness = forecast_readiness_badge(best_inference_lag)

best_active_horizon = None
if not active_model_df.empty:
    rmse_sorted = active_model_df.dropna(subset=["RMSE"]).sort_values("RMSE")
    if not rmse_sorted.empty:
        best_active_horizon = rmse_sorted.iloc[0]["Horizon"]

true_forecast_history = (
    prediction_history[prediction_history["is_true_forecast"]].copy()
    if not prediction_history.empty
    else pd.DataFrame()
)
retrospective_history = (
    prediction_history[~prediction_history["is_true_forecast"]].copy()
    if not prediction_history.empty
    else pd.DataFrame()
)

st.title("Sarajevo PM2.5 Forecast Dashboard")
st.caption(
    "Localized multi-horizon PM2.5 forecasting system for Sarajevo using historical air-quality and meteorological data."
)
st.caption("All displayed timestamps are shown in Sarajevo local time. Internal pipeline storage remains in UTC.")

top1 = st.columns(4)
top1[0].metric("Latest PM2.5", f"{dataset_latest_pm25:.2f} µg/m³")
top1[1].metric("Category", dataset_latest_category)
top1[2].metric("Data lag", f"{data_lag_hours:.2f} h")
top1[3].metric("Delay status", freshness_status)

top2 = st.columns(4)
top2[0].metric("Active horizons", str(len(active_model_df)))
top2[1].metric("Best active horizon", best_active_horizon if best_active_horizon else "N/A")
top2[2].metric("Forecast readiness", forecast_readiness)
top2[3].metric("Inference lag", f"{best_inference_lag:.2f} h" if best_inference_lag is not None else "N/A")

st.caption(
    f"Latest processed PM observation: {format_timestamp(dataset_latest_time)} | "
    f"Latest actual PM timestamp in dataset: {format_timestamp(latest_actual_dataset_pm_time)} | "
    f"Current Sarajevo time: {format_timestamp_with_zone(now_display_timestamp())}"
)

if data_lag_hours > 2:
    st.warning(
        "The processed dataset is not fully current. Forecasts below use the latest available PM2.5 observation and may combine it with short-term forecast weather."
    )
else:
    st.success("The processed dataset is close to real time.")

if not prediction_history.empty and not retrospective_history.empty:
    st.warning(
        f"Prediction history contains {len(retrospective_history)} retrospective/backfilled row(s) from earlier runs. "
        "Monitoring metrics below separate them from true forecasts."
    )

if not live_predictions:
    st.info(
        "Live forecast preview is temporarily unavailable because recent PM history is too incomplete after a data gap, "
        "or because the forecast target time has already passed for the currently available anchor point."
    )
elif best_inference_lag is not None and best_inference_lag > 0:
    st.info(
        f"Live forecast preview is available, but the latest valid inference row still trails the latest dataset PM timestamp by {best_inference_lag:.2f} hour(s)."
    )

with st.expander("Show dataset overview"):
    overview_cols = st.columns(4)
    overview_cols[0].metric("Rows", f"{dataset_overview['rows']:,}")
    overview_cols[1].metric("Columns", dataset_overview["columns"])
    overview_cols[2].metric("Missing cells", dataset_overview["missing_cells"])
    overview_cols[3].metric("Gaps > 1h", dataset_overview["gaps_gt_1h"])
    st.caption(
        f"Start: {format_timestamp(dataset_overview['start'])} | "
        f"End: {format_timestamp(dataset_overview['end'])} | "
        f"Duplicate timestamps: {dataset_overview['duplicate_timestamps']}"
    )

if not weather_df.empty:
    latest_weather_row = weather_df.iloc[-1]
    latest_weather_time = normalize_timestamp(latest_weather_row["datetime"])
    latest_weather_source = latest_weather_row.get("weather_source", "unknown")

    archive_weather = weather_df[weather_df["weather_source"].astype(str).str.lower() == "archive"].copy()
    forecast_weather = weather_df[weather_df["weather_source"].astype(str).str.lower() == "forecast"].copy()

    latest_archive_row = archive_weather.iloc[-1] if not archive_weather.empty else pd.Series(dtype=object)
    latest_forecast_row = forecast_weather.iloc[0] if not forecast_weather.empty else pd.Series(dtype=object)
else:
    latest_weather_time = pd.NaT
    latest_weather_source = "unknown"
    latest_archive_row = pd.Series(dtype=object)
    latest_forecast_row = pd.Series(dtype=object)

st.subheader("Weather overview")
st.caption(
    f"Latest weather row timestamp: {format_timestamp(latest_weather_time)} | Source: {latest_weather_source}"
)

weather_tab1, weather_tab2 = st.tabs(["Latest observed weather", "Next forecast hour"])

with weather_tab1:
    if latest_archive_row.empty:
        st.info("No archive weather row available.")
    else:
        st.caption(f"Timestamp: {format_timestamp(latest_archive_row.get('datetime'))}")
        render_weather_metrics(latest_archive_row)

with weather_tab2:
    if latest_forecast_row.empty:
        st.info("No forecast weather row available.")
    else:
        st.caption(f"Timestamp: {format_timestamp(latest_forecast_row.get('datetime'))}")
        render_weather_metrics(latest_forecast_row)

st.subheader("Live forecast preview")
forecast_cols = st.columns(len(HORIZONS))

for idx, horizon in enumerate(HORIZONS):
    with forecast_cols[idx]:
        pred = live_predictions.get(horizon)

        if pred is None:
            st.warning(f"+{horizon}h unavailable")
            st.caption(unavailable_forecast_reasons.get(horizon, "No reason recorded."))
            continue

        metrics = pred.get("metrics", {})
        st.markdown(f"### +{horizon}h")
        st.metric(
            "Predicted PM2.5",
            f"{pred['predicted_pm25']:.2f} µg/m³",
            delta=f"{pred['predicted_pm25'] - pred['latest_actual_pm25']:+.2f} vs anchor",
        )
        st.write(f"**Category:** {pred['predicted_category']}")
        st.write(f"**Direction:** {pred['trend_label']}")
        st.write(f"**Anchor:** {format_timestamp(pred['latest_actual_time'])}")
        st.write(f"**Target:** {format_timestamp(pred['predicted_time'])}")
        st.write(f"**Lead time:** {pred['lead_time_hours']:.2f} h")
        st.write(f"**Clock relation:** {pred['clock_relation']}")
        st.write(f"**Weather basis:** {pred['weather_alignment_basis']}")
        st.write(f"**Model:** {pred['model_name']}")
        st.write(f"**RMSE:** {metrics.get('rmse', float('nan')):.3f}" if "rmse" in metrics else "**RMSE:** N/A")
        st.write(f"**Inference lag:** {pred['inference_row_staleness_hours']:.2f} h")

st.subheader("Active model summary")
if active_model_df.empty:
    st.info("No active model metadata available.")
else:
    st.dataframe(active_model_df, width="stretch", hide_index=True)

with st.expander("Show model details"):
    model_tabs = st.tabs([f"{h}h" for h in HORIZONS])
    for tab, horizon in zip(model_tabs, HORIZONS):
        with tab:
            _, metadata = load_model_bundle(horizon, get_model_signature(horizon))
            if metadata is None:
                st.info(f"No metadata available for {horizon}h.")
                continue

            metrics = metadata.get("metrics", {})
            head_cols = st.columns(4)
            head_cols[0].metric("Model", metadata.get("model_name", "Unknown"))
            head_cols[1].metric(
                "RMSE",
                f"{metrics.get('rmse', float('nan')):.3f}" if metrics.get("rmse") is not None else "N/A",
            )
            head_cols[2].metric(
                "MAE",
                f"{metrics.get('mae', float('nan')):.3f}" if metrics.get("mae") is not None else "N/A",
            )
            head_cols[3].metric(
                "R²",
                f"{metrics.get('r2', float('nan')):.3f}" if metrics.get("r2") is not None else "N/A",
            )

            selection = metadata.get("selection", {})
            st.caption(
                f"Saved at: {format_timestamp(metadata.get('saved_at_utc'))} | "
                f"Feature count: {metadata.get('feature_count', 'N/A')} | "
                f"Usable rows: {metadata.get('usable_feature_rows', 'N/A')} | "
                f"Evaluation: {selection.get('selection_method', metadata.get('selection_method', 'rolling_origin'))} | "
                f"Folds: {selection.get('rolling_origin_splits', metadata.get('rolling_splits', 'N/A'))}"
            )

            candidates = pd.DataFrame(metadata.get("candidate_models", []))
            if not candidates.empty:
                st.write("**Candidate model comparison**")
                st.dataframe(candidates, width="stretch", hide_index=True)

trend_title = (
    "Recent PM2.5 trend with latest forecast points"
    if live_predictions
    else "Recent PM2.5 trend"
)
st.subheader(trend_title)

window_hours = st.slider("Recent history window (hours)", min_value=24, max_value=168, value=72, step=24)

recent_df = processed_df[["datetime", "pm25"]].copy()
recent_df["datetime"] = parse_series_to_utc_naive(recent_df["datetime"])
recent_df = recent_df.dropna(subset=["datetime"]).sort_values("datetime")
window_start = recent_df["datetime"].max() - pd.Timedelta(hours=window_hours)
recent_df = recent_df[recent_df["datetime"] >= window_start].copy()
recent_df = recent_df.rename(columns={"pm25": "actual_pm25"})
recent_df["datetime"] = recent_df["datetime"].apply(to_display_naive_timestamp)

forecast_segments = []
forecast_points = []

for horizon in HORIZONS:
    pred = live_predictions.get(horizon)
    if pred is None:
        continue

    anchor_time = to_display_naive_timestamp(pred["latest_actual_time"])
    predicted_time = to_display_naive_timestamp(pred["predicted_time"])
    horizon_label = f"+{horizon}h forecast"

    forecast_segments.append(
        {"datetime": anchor_time, "pm25": float(pred["latest_actual_pm25"]), "series": horizon_label, "order": 0}
    )
    forecast_segments.append(
        {"datetime": predicted_time, "pm25": float(pred["predicted_pm25"]), "series": horizon_label, "order": 1}
    )
    forecast_points.append(
        {"datetime": predicted_time, "pm25": float(pred["predicted_pm25"]), "series": horizon_label}
    )

forecast_segments_df = pd.DataFrame(forecast_segments)
forecast_points_df = pd.DataFrame(forecast_points)

actual_line = (
    alt.Chart(recent_df)
    .mark_line(strokeWidth=2)
    .encode(
        x=alt.X("datetime:T", title=f"Time ({DISPLAY_TIMEZONE_NAME})"),
        y=alt.Y("actual_pm25:Q", title="PM2.5 (µg/m³)"),
        tooltip=[
            alt.Tooltip("datetime:T", title="Time"),
            alt.Tooltip("actual_pm25:Q", title="Actual PM2.5", format=".2f"),
        ],
    )
)

if not forecast_segments_df.empty:
    forecast_line = (
        alt.Chart(forecast_segments_df)
        .mark_line(strokeWidth=2, strokeDash=[6, 4])
        .encode(
            x=alt.X("datetime:T"),
            y=alt.Y("pm25:Q"),
            color=alt.Color(
                "series:N",
                title="Forecasts",
                scale=alt.Scale(
                    domain=["+1h forecast", "+3h forecast", "+6h forecast"],
                    range=["#4dabf7", "#f4a261", "#ff4d4f"],
                ),
            ),
            order="order:Q",
            tooltip=[
                alt.Tooltip("series:N", title="Series"),
                alt.Tooltip("datetime:T", title="Forecast time"),
                alt.Tooltip("pm25:Q", title="Forecast PM2.5", format=".2f"),
            ],
        )
    )

    forecast_pts = (
        alt.Chart(forecast_points_df)
        .mark_point(size=110, filled=True)
        .encode(
            x=alt.X("datetime:T"),
            y=alt.Y("pm25:Q"),
            color=alt.Color(
                "series:N",
                title="Forecasts",
                scale=alt.Scale(
                    domain=["+1h forecast", "+3h forecast", "+6h forecast"],
                    range=["#4dabf7", "#f4a261", "#ff4d4f"],
                ),
            ),
            tooltip=[
                alt.Tooltip("series:N", title="Series"),
                alt.Tooltip("datetime:T", title="Forecast time"),
                alt.Tooltip("pm25:Q", title="Forecast PM2.5", format=".2f"),
            ],
        )
    )

    chart = alt.layer(actual_line, forecast_line, forecast_pts).properties(height=420).interactive()
else:
    chart = actual_line.properties(height=420).interactive()

st.altair_chart(chart, width="stretch")

st.subheader("Prediction monitoring")

if prediction_history.empty:
    st.info("No prediction history available yet.")
else:
    if not prediction_status_df.empty:
        st.dataframe(prediction_status_df, width="stretch", hide_index=True)

    pred_tabs = st.tabs([f"{h}h" for h in HORIZONS])

    for tab, horizon in zip(pred_tabs, HORIZONS):
        with tab:
            subset = prediction_history[prediction_history["horizon_hours"] == horizon].copy()

            if subset.empty:
                st.info(f"No prediction history for {horizon}h.")
                continue

            subset = subset.sort_values("target_time").reset_index(drop=True)
            subset["status_label"] = subset["status"].apply(label_status)
            subset["forecast_validity"] = subset["is_true_forecast"].apply(label_forecast_validity)

            true_subset = subset[subset["is_true_forecast"]].copy()
            retrospective_subset = subset[~subset["is_true_forecast"]].copy()
            evaluated_true = true_subset[true_subset["status"] == "evaluated"].copy()
            pending_true = true_subset[true_subset["status"] == "pending_actual"].copy()

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("True forecasts", len(true_subset))
            c2.metric("Evaluated true forecasts", len(evaluated_true))
            c3.metric("Pending true forecasts", len(pending_true))
            c4.metric("Retrospective rows", len(retrospective_subset))

            if not retrospective_subset.empty:
                st.caption(
                    "Retrospective/backfilled rows are kept for audit visibility but are excluded from the evaluation charts below."
                )

            display_cols = [
                "prediction_made_at_utc",
                "anchor_time",
                "target_time",
                "lead_time_hours",
                "predicted_pm25",
                "actual_pm25",
                "absolute_error",
                "status_label",
                "forecast_validity",
                "model_name",
                "weather_alignment_basis",
            ]
            display_df = subset[display_cols].tail(12).copy()
            display_df = format_datetime_columns_for_display(
                display_df,
                ["prediction_made_at_utc", "anchor_time", "target_time"],
            )

            st.dataframe(
                display_df,
                width="stretch",
                hide_index=True,
            )

            avp, err = get_recent_prediction_plot_frames(
                prediction_history,
                horizon,
                RECENT_EVALUATED_POINTS,
                RECENT_EVALUATED_DAYS,
            )

            if not avp.empty:
                st.write(
                    f"**Recent actual vs predicted true forecasts "
                    f"(last {RECENT_EVALUATED_DAYS} days, up to {RECENT_EVALUATED_POINTS} evaluated points)**"
                )
                st.line_chart(avp, width="stretch")

            if not err.empty:
                st.write(
                    f"**Recent absolute error for true forecasts "
                    f"(last {RECENT_EVALUATED_DAYS} days, up to {RECENT_EVALUATED_POINTS} evaluated points)**"
                )
                st.line_chart(err, width="stretch")

st.subheader("Model evaluation evidence")
st.caption(
    "The tables in this section summarize rolling-origin evaluation outputs used to support the bachelor project results."
)

evidence_tabs = st.tabs(
    [
        "Feature sets",
        "Baselines",
        "Warning metrics",
        "Uncertainty",
        "Fold windows",
        "Optional backtest",
    ]
)

with evidence_tabs[0]:
    st.write("**Feature-set comparison: PM-only vs PM+weather**")
    if feature_set_summary.empty:
        st.info("Rolling-origin feature-set comparison summary not found.")
    else:
        cols = [
            col for col in [
                "horizon_hours",
                "model_name_pm_only",
                "rmse_pm_only",
                "model_name_pm_plus_weather",
                "rmse_pm_plus_weather",
                "delta_rmse_weather_minus_pm_only",
                "delta_r2_weather_minus_pm_only",
                "better_feature_set",
                "interpretation",
            ] if col in feature_set_summary.columns
        ]
        st.dataframe(feature_set_summary[cols], width="stretch", hide_index=True)

with evidence_tabs[1]:
    st.write("**Baseline comparison**")
    if baseline_comparison.empty:
        st.info("Rolling-origin baseline comparison summary not found.")
    else:
        cols = [
            col for col in [
                "horizon_hours",
                "method",
                "mae",
                "mae_std",
                "rmse",
                "rmse_std",
                "r2",
                "r2_std",
                "fold_count",
                "evaluation_protocol",
            ] if col in baseline_comparison.columns
        ]
        st.dataframe(baseline_comparison[cols], width="stretch", hide_index=True)

with evidence_tabs[2]:
    st.write("**Threshold-warning metrics**")
    if threshold_warning_metrics.empty:
        st.info("Rolling-origin threshold-warning metrics not found.")
    else:
        cols = [
            col for col in [
                "horizon_hours",
                "model_name",
                "threshold_pm25",
                "n_eval",
                "actual_warning_count",
                "predicted_warning_count",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "fold_count",
                "evaluation_method",
            ] if col in threshold_warning_metrics.columns
        ]
        st.dataframe(threshold_warning_metrics[cols], width="stretch", hide_index=True)

with evidence_tabs[3]:
    st.write("**Out-of-sample residual / uncertainty summary**")
    if uncertainty_summary.empty:
        st.info("Rolling-origin uncertainty summary not found.")
    else:
        cols = [
            col for col in [
                "horizon_hours",
                "model_name",
                "n_eval",
                "mae",
                "rmse",
                "r2",
                "mean_error_bias_actual_minus_predicted",
                "median_absolute_error",
                "absolute_error_80th_percentile",
                "absolute_error_90th_percentile",
                "absolute_error_95th_percentile",
                "max_absolute_error",
                "fold_count",
                "evaluation_protocol",
            ] if col in uncertainty_summary.columns
        ]
        st.dataframe(uncertainty_summary[cols], width="stretch", hide_index=True)
        st.caption(
            "These are descriptive empirical error distributions from rolling-origin "
            "out-of-sample predictions, not calibrated probabilistic prediction intervals."
        )

with evidence_tabs[4]:
    st.write("**Rolling-origin fold windows**")
    if rolling_fold_summary.empty:
        st.info("Rolling-origin fold summary not found.")
    else:
        cols = [
            col for col in [
                "horizon_hours",
                "fold",
                "train_rows",
                "test_rows",
                "train_start_datetime",
                "train_end_datetime",
                "test_start_datetime",
                "test_end_datetime",
                "evaluation_protocol",
            ] if col in rolling_fold_summary.columns
        ]
        fold_display = rolling_fold_summary[cols].copy()
        fold_display = format_datetime_columns_for_display(
            fold_display,
            [
                "train_start_datetime",
                "train_end_datetime",
                "test_start_datetime",
                "test_end_datetime",
            ],
        )
        st.dataframe(fold_display, width="stretch", hide_index=True)

with evidence_tabs[5]:
    st.write("**Optional retraining backtest**")
    if retraining_backtest_summary.empty:
        st.info("Retraining backtest summary not found in the current project folder.")
    else:
        st.warning(
            "Use this table only if the retraining backtest script has been regenerated with the current final project logic."
        )
        cols = [
            col for col in [
                "horizon_hours",
                "better_strategy",
                "delta_rmse_retrained_minus_static",
                "delta_r2_retrained_minus_static",
                "interpretation",
            ] if col in retraining_backtest_summary.columns
        ]
        st.dataframe(retraining_backtest_summary[cols], width="stretch", hide_index=True)

with st.expander("Show retraining history"):
    if retraining_history.empty:
        st.info("No retraining history available yet.")
    else:
        retraining_display = retraining_history.tail(18).copy()
        retraining_display = format_datetime_columns_for_display(
            retraining_display,
            ["retrained_at_utc"],
        )
        st.dataframe(retraining_display, width="stretch", hide_index=True)

st.subheader("EDA figures")
if not eda_images:
    st.info("No generated EDA images found yet.")
else:
    image_cols = st.columns(2)
    for idx, (img_path, caption) in enumerate(eda_images):
        with image_cols[idx % 2]:
            st.image(str(img_path), caption=caption, width="stretch")

with st.expander("Show recent actual data"):
    rows_to_show = st.selectbox("Rows to display", options=[24, 48, 72, 168], index=1)
    recent_actual_display = processed_df[["datetime", "pm25"] + WEATHER_COLS].tail(rows_to_show).copy()
    recent_actual_display["datetime"] = recent_actual_display["datetime"].apply(format_timestamp)
    st.dataframe(
        recent_actual_display,
        width="stretch",
        hide_index=True,
    )