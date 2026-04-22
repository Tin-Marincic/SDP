from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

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
FEATURE_SET_SUMMARY_PATH = BASE_DIR / "data" / "processed" / "feature_set_comparison_summary.csv"
RETRAINING_BACKTEST_SUMMARY_PATH = BASE_DIR / "data" / "processed" / "retraining_backtest_summary.csv"
RETRAINING_EFFECT_SUMMARY_PATH = BASE_DIR / "data" / "processed" / "retraining_effect_summary.csv"
EDA_FIGURES_DIR = BASE_DIR / "data" / "processed" / "eda_figures"

LEGACY_MODEL_PATH = BASE_DIR / "models" / "current_model.pkl"
LEGACY_METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"

HORIZONS = [1, 3, 6]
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
    if horizon_hours == 1:
        paths.extend([LEGACY_MODEL_PATH, LEGACY_METADATA_PATH])
    return get_file_signature(paths)


def normalize_timestamp(value) -> pd.Timestamp:
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        raise ValueError(f"Invalid timestamp: {value!r}")
    if getattr(ts, "tzinfo", None) is not None:
        return ts.tz_convert(None)
    return ts


def format_timestamp(value) -> str:
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        return "N/A"
    if getattr(ts, "tzinfo", None) is not None:
        ts = ts.tz_convert(None)
    return ts.strftime("%Y-%m-%d %H:%M")


def compute_data_lag_hours(latest_actual_time: pd.Timestamp) -> float:
    latest_actual_time = normalize_timestamp(latest_actual_time)
    now_utc = pd.Timestamp(datetime.now(UTC)).tz_convert(None)
    lag = now_utc - latest_actual_time
    return round(lag.total_seconds() / 3600, 2)


def quality_badge_from_lag_hours(lag_hours: float) -> str:
    if lag_hours <= 2:
        return "Near real-time"
    if lag_hours <= 12:
        return "Slightly delayed"
    if lag_hours <= 48:
        return "Delayed"
    return "Severely delayed"


def describe_target_time_relative_to_now(target_time) -> str:
    target_ts = normalize_timestamp(target_time)
    now_utc = pd.Timestamp(datetime.now(UTC)).tz_convert(None)
    diff_hours = (target_ts - now_utc).total_seconds() / 3600

    if diff_hours < -1:
        return f"{abs(diff_hours):.1f} h behind current UTC time"
    if diff_hours <= 1:
        return "Approximately at current UTC time"
    return f"{diff_hours:.1f} h ahead of current UTC time"


def label_status(value) -> str:
    if pd.isna(value):
        return "Unknown"

    value = str(value).strip().lower()
    if value == "pending_actual":
        return "Waiting for actual PM2.5"
    if value == "evaluated":
        return "Evaluated"

    return value.replace("_", " ").title()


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

    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    df = df.dropna(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)

    for col in WEATHER_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def build_inference_dataset(processed_df: pd.DataFrame, weather_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extend the processed dataset with future weather-only rows so horizon-aligned
    inference can use weather at t+1 / t+3 / t+6 when available.
    """
    processed = processed_df.copy()
    processed["datetime"] = pd.to_datetime(processed["datetime"], errors="coerce")
    processed = processed.dropna(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)

    if processed.empty or weather_df.empty:
        return processed

    latest_actual_time = processed["datetime"].max()

    future_weather = weather_df[weather_df["datetime"] > latest_actual_time].copy()
    if future_weather.empty:
        return processed

    keep_cols = ["datetime"] + [c for c in WEATHER_COLS if c in future_weather.columns]
    future_weather = future_weather[keep_cols].copy()

    future_rows = pd.DataFrame({"datetime": future_weather["datetime"]})

    for col in processed.columns:
        if col == "datetime":
            continue
        future_rows[col] = pd.NA

    for col in WEATHER_COLS:
        if col in future_weather.columns:
            future_rows[col] = future_weather[col].values

    combined = pd.concat([processed, future_rows], ignore_index=True, sort=False)
    combined["datetime"] = pd.to_datetime(combined["datetime"], errors="coerce")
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

    if horizon_hours == 1:
        if not model_path.exists() and LEGACY_MODEL_PATH.exists():
            model_path = LEGACY_MODEL_PATH
        if not metadata_path.exists() and LEGACY_METADATA_PATH.exists():
            metadata_path = LEGACY_METADATA_PATH

    if not model_path.exists() or not metadata_path.exists():
        return None, None

    model = load(model_path)
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    return model, metadata


@st.cache_data
def load_prediction_history(_signature: tuple[tuple[str, int], ...]) -> pd.DataFrame:
    if not PREDICTION_HISTORY_PATH.exists():
        return pd.DataFrame()

    df = pd.read_csv(PREDICTION_HISTORY_PATH)

    for col in ["prediction_made_at_utc", "latest_actual_time", "target_time", "anchor_time"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    if "horizon_hours" not in df.columns:
        df["horizon_hours"] = 1
    df["horizon_hours"] = pd.to_numeric(df["horizon_hours"], errors="coerce").fillna(1).astype(int)

    return df.sort_values(["horizon_hours", "target_time"]).reset_index(drop=True)


@st.cache_data
def load_retraining_history(_signature: tuple[tuple[str, int], ...]) -> pd.DataFrame:
    if not RETRAINING_HISTORY_PATH.exists():
        return pd.DataFrame()

    df = pd.read_csv(RETRAINING_HISTORY_PATH)

    if "retrained_at_utc" in df.columns:
        df["retrained_at_utc"] = pd.to_datetime(df["retrained_at_utc"], errors="coerce")

    if "horizon_hours" not in df.columns:
        df["horizon_hours"] = 1
    df["horizon_hours"] = pd.to_numeric(df["horizon_hours"], errors="coerce").fillna(1).astype(int)

    return df.sort_values(["horizon_hours", "retrained_at_utc"]).reset_index(drop=True)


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


def build_live_predictions(processed_df: pd.DataFrame, inference_df: pd.DataFrame) -> dict[int, dict]:
    """
    Build latest-available preview predictions for all available horizons.

    Each horizon uses its own horizon-aware inference row so:
    - weather can be aligned to the forecast horizon
    - lag features remain honest on gappy data
    - future forecast weather can be used when available
    """
    predictions: dict[int, dict] = {}
    processed_latest_time = pd.to_datetime(processed_df["datetime"], errors="coerce").max()

    for horizon in HORIZONS:
        model, metadata = load_model_bundle(horizon, get_model_signature(horizon))
        if model is None or metadata is None:
            continue

        feature_df, latest_features, feature_columns = get_latest_inference_row(
            inference_df,
            horizon_hours=horizon,
        )
        latest_row = feature_df.iloc[-1]

        trained_feature_columns = metadata.get("feature_columns", feature_columns)
        missing_feature_cols = [col for col in trained_feature_columns if col not in latest_features.columns]
        if missing_feature_cols:
            raise ValueError(
                f"Missing required trained feature columns for {horizon}h model: {missing_feature_cols}"
            )

        latest_features = latest_features[trained_feature_columns].copy()

        latest_actual_time = pd.to_datetime(latest_row["datetime"])
        latest_actual_pm25 = float(latest_row["pm25"])
        predicted_pm25 = float(model.predict(latest_features)[0])
        target_time = latest_actual_time + pd.Timedelta(hours=horizon)
        metrics = metadata.get("metrics", {})
        rmse = metrics.get("rmse")

        weather_alignment_basis = (
            "future_forecast_weather" if target_time > processed_latest_time else "historical_weather"
        )

        predictions[horizon] = {
            "latest_actual_time": latest_actual_time,
            "latest_actual_pm25": latest_actual_pm25,
            "latest_actual_category": category_from_pm25(latest_actual_pm25),
            "predicted_time": target_time,
            "predicted_pm25": predicted_pm25,
            "predicted_category": category_from_pm25(predicted_pm25),
            "model_name": metadata.get("model_name", "Unknown"),
            "model_saved_at_utc": metadata.get("saved_at_utc", "Unknown"),
            "metrics": metrics,
            "dataset_rows": metadata.get("dataset_rows"),
            "train_rows": metadata.get("train_rows"),
            "test_rows": metadata.get("test_rows"),
            "feature_count": metadata.get("feature_count"),
            "feature_columns": metadata.get("feature_columns", []),
            "candidate_models": metadata.get("candidate_models", []),
            "reliability": horizon_reliability_label(rmse),
            "trend_label": get_pm25_change_label(predicted_pm25, latest_actual_pm25),
            "clock_relation": describe_target_time_relative_to_now(target_time),
            "latest_features": latest_features,
            "latest_feature_columns": trained_feature_columns,
            "forecast_basis": "horizon_aligned_weather",
            "weather_alignment_basis": weather_alignment_basis,
        }

    return predictions


def build_model_comparison_df(live_predictions: dict[int, dict]) -> pd.DataFrame:
    rows = []
    for horizon in HORIZONS:
        pred = live_predictions.get(horizon)
        if pred is None:
            continue
        metrics = pred.get("metrics", {})
        rows.append(
            {
                "Horizon": f"{horizon}h",
                "Model": pred["model_name"],
                "MAE": metrics.get("mae"),
                "RMSE": metrics.get("rmse"),
                "R2": metrics.get("r2"),
                "Reliability": pred["reliability"],
                "Feature count": pred.get("feature_count"),
                "Train rows": pred.get("train_rows"),
                "Test rows": pred.get("test_rows"),
                "Model saved at UTC": pred.get("model_saved_at_utc"),
                "Weather basis": pred.get("weather_alignment_basis"),
            }
        )
    return pd.DataFrame(rows)


def build_dataset_overview(df: pd.DataFrame) -> dict:
    dt = pd.to_datetime(df["datetime"], errors="coerce")
    total_missing_cells = int(df.isna().sum().sum())
    duplicate_timestamps = int(dt.duplicated().sum())
    time_diff_hours = dt.sort_values().diff().dt.total_seconds().div(3600)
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

        evaluated = subset[subset.get("status") == "evaluated"].copy()
        pending = subset[subset.get("status") == "pending_actual"].copy()

        recent_mae = (
            evaluated["absolute_error"].tail(24).mean()
            if "absolute_error" in evaluated.columns and not evaluated.empty
            else None
        )
        recent_rmse = (
            evaluated["squared_error"].tail(24).mean() ** 0.5
            if "squared_error" in evaluated.columns and not evaluated.empty
            else None
        )

        rows.append(
            {
                "Horizon": f"{horizon}h",
                "Total logged": len(subset),
                "Evaluated": len(evaluated),
                "Pending": len(pending),
                "Recent MAE": recent_mae,
                "Recent RMSE": recent_rmse,
            }
        )

    return pd.DataFrame(rows)


with st.sidebar:
    st.header("Dashboard controls")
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
retraining_backtest_summary = load_optional_csv(
    RETRAINING_BACKTEST_SUMMARY_PATH,
    get_file_signature([RETRAINING_BACKTEST_SUMMARY_PATH]),
)
retraining_effect_summary = load_optional_csv(
    RETRAINING_EFFECT_SUMMARY_PATH,
    get_file_signature([RETRAINING_EFFECT_SUMMARY_PATH]),
)
eda_images = get_eda_images(
    get_file_signature([EDA_FIGURES_DIR / filename for filename, _ in EDA_IMAGE_ORDER])
)

live_predictions = build_live_predictions(processed_df, inference_df)
model_comparison_df = build_model_comparison_df(live_predictions)
dataset_overview = build_dataset_overview(processed_df)
prediction_status_df = build_prediction_status_summary(prediction_history)

dataset_latest_pm25 = float(processed_df["pm25"].iloc[-1])
dataset_latest_time = pd.to_datetime(processed_df["datetime"].iloc[-1])
dataset_latest_category = category_from_pm25(dataset_latest_pm25)
data_lag_hours = compute_data_lag_hours(dataset_latest_time)
freshness_status = quality_badge_from_lag_hours(data_lag_hours)

if live_predictions:
    reference_horizon = min(live_predictions.keys())
    reference_pred = live_predictions[reference_horizon]
    latest_feature_snapshot = reference_pred["latest_features"].T.reset_index()
    latest_feature_snapshot.columns = ["feature", "value"]
else:
    latest_feature_snapshot = pd.DataFrame(columns=["feature", "value"])

best_horizon = None
if not model_comparison_df.empty:
    rmse_sorted = model_comparison_df.dropna(subset=["RMSE"]).sort_values("RMSE")
    if not rmse_sorted.empty:
        best_horizon = rmse_sorted.iloc[0]["Horizon"]

st.title("Sarajevo PM2.5 Forecast Dashboard")
st.caption(
    "Localized multi-horizon PM2.5 forecasting system for Sarajevo using historical air-quality and meteorological data."
)

best_horizon_label = best_horizon if best_horizon is not None else "N/A"

top1 = st.columns([1.2, 1.2, 1.0, 1.3])
top1[0].metric("Latest PM2.5", f"{dataset_latest_pm25:.2f} µg/m³")
top1[1].metric("Category", dataset_latest_category)
top1[2].metric("Data lag", f"{data_lag_hours:.2f} h")
top1[3].metric("Delay status", freshness_status)

top2 = st.columns([1, 1, 1])
top2[0].metric("Best horizon", best_horizon_label)
top2[1].metric("Dataset rows", f"{dataset_overview['rows']:,}")
top2[2].metric("Missing cells", dataset_overview["missing_cells"])

st.caption(
    f"Latest available processed observation timestamp: {format_timestamp(dataset_latest_time)}"
)

if data_lag_hours > 2:
    st.warning(
        "The processed dataset is not fully current. Forecasts below use the latest available PM2.5 observation, and may combine it with short-term forecast weather."
    )
else:
    st.success("The processed dataset is close to real time.")

if not weather_df.empty:
    latest_weather_row = weather_df.iloc[-1]
    latest_weather_time = pd.to_datetime(latest_weather_row["datetime"], errors="coerce")
    latest_weather_source = latest_weather_row.get("weather_source", "unknown")
else:
    latest_weather_row = pd.Series(dtype=object)
    latest_weather_time = pd.NaT
    latest_weather_source = "unknown"

st.subheader("Latest available weather")
st.caption(
    f"Weather timestamp: {format_timestamp(latest_weather_time)} | Source: {latest_weather_source}"
)
w1, w2, w3, w4, w5 = st.columns(5)
w1.metric(
    "Temperature",
    f"{float(latest_weather_row.get('temperature_2m', float('nan'))):.1f} °C"
    if not pd.isna(latest_weather_row.get("temperature_2m"))
    else "N/A",
)
w2.metric(
    "Humidity",
    f"{float(latest_weather_row.get('relative_humidity_2m', float('nan'))):.1f} %"
    if not pd.isna(latest_weather_row.get("relative_humidity_2m"))
    else "N/A",
)
w3.metric(
    "Pressure",
    f"{float(latest_weather_row.get('surface_pressure', float('nan'))):.1f} hPa"
    if not pd.isna(latest_weather_row.get("surface_pressure"))
    else "N/A",
)
w4.metric(
    "Wind speed",
    f"{float(latest_weather_row.get('wind_speed_10m', float('nan'))):.1f} m/s"
    if not pd.isna(latest_weather_row.get("wind_speed_10m"))
    else "N/A",
)
w5.metric(
    "Precipitation",
    f"{float(latest_weather_row.get('precipitation', float('nan'))):.2f} mm"
    if not pd.isna(latest_weather_row.get("precipitation"))
    else "N/A",
)

st.subheader("Latest available forecasts")
if live_predictions:
    anchor_descriptions = [
        f"+{h}h anchored at {format_timestamp(live_predictions[h]['latest_actual_time'])}"
        for h in sorted(live_predictions.keys())
    ]
    st.caption(" | ".join(anchor_descriptions))
else:
    st.caption("No active models available for latest forecast generation.")

forecast_cols = st.columns(len(HORIZONS))

for idx, horizon in enumerate(HORIZONS):
    with forecast_cols[idx]:
        pred = live_predictions.get(horizon)

        if pred is None:
            st.info(f"No active {horizon}h model found.")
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
        st.write(f"**Anchor observation:** {format_timestamp(pred['latest_actual_time'])}")
        st.write(f"**Anchor PM2.5:** {pred['latest_actual_pm25']:.2f} µg/m³")
        st.write(f"**Forecast target:** {format_timestamp(pred['predicted_time'])}")
        st.write(f"**Clock relation:** {pred['clock_relation']}")
        st.write(f"**Weather basis:** {pred['weather_alignment_basis']}")
        st.write(f"**Model:** {pred['model_name']}")
        st.write(f"**RMSE:** {metrics.get('rmse', float('nan')):.3f}" if "rmse" in metrics else "**RMSE:** N/A")
        st.write(f"**Reliability:** {pred['reliability']}")

st.subheader("Active model summary")
if model_comparison_df.empty:
    st.info("No active model metadata available.")
else:
    st.dataframe(model_comparison_df, use_container_width=True, hide_index=True)

with st.expander("Show technical training details"):
    left_exp, right_exp = st.columns(2)

    with left_exp:
        st.write("**Candidate model comparison**")
        candidate_tabs = st.tabs([f"{h}h" for h in HORIZONS])
        for tab, horizon in zip(candidate_tabs, HORIZONS):
            with tab:
                pred = live_predictions.get(horizon)
                if pred is None:
                    st.info(f"No candidate model metadata for {horizon}h.")
                    continue

                candidates = pd.DataFrame(pred.get("candidate_models", []))
                if candidates.empty:
                    st.info("No candidate model comparison available.")
                else:
                    st.dataframe(candidates, use_container_width=True, hide_index=True)

    with right_exp:
        st.write("**Latest inference feature snapshot**")
        st.dataframe(latest_feature_snapshot, use_container_width=True, hide_index=True, height=420)

st.subheader("Recent PM2.5 trend with latest available forecast points")
window_hours = st.slider("Recent history window (hours)", min_value=24, max_value=168, value=72, step=24)

recent_df = processed_df[["datetime", "pm25"]].copy()
recent_df["datetime"] = pd.to_datetime(recent_df["datetime"], errors="coerce")
recent_df = recent_df.tail(window_hours).copy()
recent_df = recent_df.rename(columns={"pm25": "actual_pm25"})

forecast_segments = []
forecast_points = []

for horizon in HORIZONS:
    pred = live_predictions.get(horizon)
    if pred is None:
        continue

    anchor_time = pd.to_datetime(pred["latest_actual_time"], errors="coerce")
    anchor_pm25 = float(pred["latest_actual_pm25"])
    predicted_time = pd.to_datetime(pred["predicted_time"], errors="coerce")
    predicted_pm25 = float(pred["predicted_pm25"])
    horizon_label = f"+{horizon}h forecast"

    forecast_segments.append(
        {"datetime": anchor_time, "pm25": anchor_pm25, "series": horizon_label, "order": 0}
    )
    forecast_segments.append(
        {"datetime": predicted_time, "pm25": predicted_pm25, "series": horizon_label, "order": 1}
    )

    forecast_points.append(
        {"datetime": predicted_time, "pm25": predicted_pm25, "series": horizon_label}
    )

forecast_segments_df = pd.DataFrame(forecast_segments)
forecast_points_df = pd.DataFrame(forecast_points)

actual_line = (
    alt.Chart(recent_df)
    .mark_line(strokeWidth=2)
    .encode(
        x=alt.X("datetime:T", title="Time"),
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

    chart = (
        alt.layer(actual_line, forecast_line, forecast_pts)
        .properties(height=420)
        .interactive()
    )
else:
    chart = actual_line.properties(height=420).interactive()

st.altair_chart(chart, use_container_width=True)

st.subheader("Prediction monitoring")

if prediction_history.empty:
    st.info("No prediction history available yet.")
else:
    if not prediction_status_df.empty:
        st.dataframe(prediction_status_df, use_container_width=True, hide_index=True)

    pred_tabs = st.tabs([f"{h}h" for h in HORIZONS])

    for tab, horizon in zip(pred_tabs, HORIZONS):
        with tab:
            subset = prediction_history[prediction_history["horizon_hours"] == horizon].copy()

            if subset.empty:
                st.info(f"No prediction history for {horizon}h.")
                continue

            if "status" in subset.columns:
                subset["status_label"] = subset["status"].apply(label_status)

            evaluated = subset[subset.get("status") == "evaluated"].copy() if "status" in subset.columns else pd.DataFrame()
            pending = subset[subset.get("status") == "pending_actual"].copy() if "status" in subset.columns else pd.DataFrame()

            c1, c2, c3 = st.columns(3)
            c1.metric("Logged", len(subset))
            c2.metric("Evaluated", len(evaluated))
            c3.metric("Pending", len(pending))

            display_cols = [
                "prediction_made_at_utc",
                "anchor_time",
                "target_time",
                "predicted_pm25",
                "actual_pm25",
                "absolute_error",
                "status_label",
                "model_name",
                "weather_alignment_basis",
            ]
            available_cols = [c for c in display_cols if c in subset.columns]
            st.dataframe(subset[available_cols].tail(25), use_container_width=True, hide_index=True)

            if not evaluated.empty:
                avp = evaluated[["target_time", "predicted_pm25", "actual_pm25"]].copy().set_index("target_time")
                err = evaluated[["target_time", "absolute_error"]].copy().set_index("target_time")

                st.write("**Actual vs predicted**")
                st.line_chart(avp)

                st.write("**Absolute error**")
                st.line_chart(err)

st.subheader("Experiment evidence")

e1, e2 = st.columns(2)

with e1:
    st.write("**Feature-set comparison**")
    if feature_set_summary.empty:
        st.info("Feature-set comparison summary not found.")
    else:
        cols = [c for c in [
            "horizon_hours",
            "better_feature_set",
            "delta_rmse_weather_minus_pm_only",
            "delta_r2_weather_minus_pm_only",
            "interpretation",
        ] if c in feature_set_summary.columns]
        st.dataframe(feature_set_summary[cols], use_container_width=True, hide_index=True)

with e2:
    st.write("**Retraining backtest**")
    if retraining_backtest_summary.empty:
        st.info("Retraining backtest summary not found.")
    else:
        cols = [c for c in [
            "horizon_hours",
            "better_strategy",
            "delta_rmse_retrained_minus_static",
            "delta_r2_retrained_minus_static",
            "interpretation",
        ] if c in retraining_backtest_summary.columns]
        st.dataframe(retraining_backtest_summary[cols], use_container_width=True, hide_index=True)

with st.expander("Show retraining history"):
    if retraining_history.empty:
        st.info("No retraining history available yet.")
    else:
        st.dataframe(retraining_history.tail(20), use_container_width=True, hide_index=True)

st.subheader("EDA figures")
if not eda_images:
    st.info("No generated EDA images found yet.")
else:
    image_cols = st.columns(2)
    for idx, (img_path, caption) in enumerate(eda_images):
        with image_cols[idx % 2]:
            st.image(str(img_path), caption=caption, use_container_width=True)

with st.expander("Show recent actual data"):
    rows_to_show = st.selectbox("Rows to display", options=[24, 48, 72, 168], index=1)
    st.dataframe(
        processed_df[["datetime", "pm25"] + WEATHER_COLS].tail(rows_to_show),
        use_container_width=True,
    )