from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from joblib import load

try:
    from src.features import (
        category_from_pm25,
        get_latest_inference_row,
        load_processed_dataset,
    )
except ImportError:
    from features import (
        category_from_pm25,
        get_latest_inference_row,
        load_processed_dataset,
    )


BASE_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed" / "sarajevo_final_dataset.csv"
RAW_WEATHER_PATH = BASE_DIR / "data" / "raw" / "sarajevo_weather_hourly.csv"
PREDICTION_HISTORY_PATH = BASE_DIR / "logs" / "prediction_history.csv"

WEATHER_COLS = [
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "precipitation",
]

DEFAULT_MAX_VALID_ROW_STALENESS_HOURS = 6


def parse_utc_naive(value) -> pd.Timestamp:
    ts = pd.to_datetime(value, utc=True, errors="coerce", format="mixed")
    if pd.isna(ts):
        return pd.NaT
    return ts.tz_convert(None)


def parse_utc_naive_series(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, errors="coerce", format="mixed").dt.tz_convert(None)


def get_model_path(horizon_hours: int) -> Path:
    return BASE_DIR / "models" / f"current_model_h{horizon_hours}.pkl"


def get_metadata_path(horizon_hours: int) -> Path:
    return BASE_DIR / "models" / f"model_metadata_h{horizon_hours}.json"


def load_model_bundle(horizon_hours: int):
    model_path = get_model_path(horizon_hours)
    metadata_path = get_metadata_path(horizon_hours)

    if not model_path.exists() or not metadata_path.exists():
        return None, None

    model = load(model_path)

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    return model, metadata


def load_weather_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()

    df = pd.read_csv(path)

    if "datetime" not in df.columns:
        return pd.DataFrame()

    df["datetime"] = parse_utc_naive_series(df["datetime"])
    df = df.dropna(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)

    for col in WEATHER_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "weather_source" not in df.columns:
        df["weather_source"] = "unknown"

    return df


def build_inference_dataset(processed_df: pd.DataFrame, weather_df: pd.DataFrame) -> pd.DataFrame:
    processed = processed_df.copy()
    processed["datetime"] = parse_utc_naive_series(processed["datetime"])
    processed = processed.dropna(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)

    if processed.empty or weather_df.empty:
        return processed

    latest_actual_time = processed["datetime"].max()

    future_weather = weather_df[weather_df["datetime"] > latest_actual_time].copy()

    if future_weather.empty:
        return processed

    future_weather = future_weather[
        ["datetime"] + [col for col in WEATHER_COLS if col in future_weather.columns]
    ].copy()

    future_rows = pd.DataFrame({"datetime": future_weather["datetime"]})

    for col in processed.columns:
        if col != "datetime":
            future_rows[col] = pd.NA

    for col in WEATHER_COLS:
        if col in future_weather.columns:
            future_rows[col] = future_weather[col].values

    combined = pd.concat([processed, future_rows], ignore_index=True, sort=False)
    combined["datetime"] = parse_utc_naive_series(combined["datetime"])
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


def align_features_to_model_metadata(
    latest_features: pd.DataFrame,
    metadata: dict,
    fallback_feature_columns: list[str],
    horizon_hours: int,
) -> tuple[pd.DataFrame, list[str]]:
    trained_feature_columns = metadata.get("feature_columns")

    if not trained_feature_columns:
        trained_feature_columns = fallback_feature_columns

    missing_features = [col for col in trained_feature_columns if col not in latest_features.columns]

    if missing_features:
        raise ValueError(
            f"Cannot generate {horizon_hours}-hour prediction because these trained features "
            f"are missing from the current inference row: {missing_features}"
        )

    aligned_features = latest_features[trained_feature_columns].copy()
    return aligned_features, trained_feature_columns


def classify_weather_basis(target_time: pd.Timestamp, weather_df: pd.DataFrame) -> str:
    if weather_df.empty or "datetime" not in weather_df.columns:
        return "weather_source_unavailable"

    target_time = parse_utc_naive(target_time)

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
        raise ValueError("Processed dataset is empty; cannot generate predictions.")

    if "datetime" not in processed_df.columns or "pm25" not in processed_df.columns:
        raise ValueError("Processed dataset must contain 'datetime' and 'pm25' columns.")

    actual_df = processed_df.copy()
    actual_df["datetime"] = parse_utc_naive_series(actual_df["datetime"])
    actual_df = actual_df.dropna(subset=["datetime"])
    actual_df = actual_df[actual_df["pm25"].notna()]

    if actual_df.empty:
        raise ValueError("No valid PM2.5 rows found in the processed dataset.")

    return actual_df["datetime"].max()


def ensure_recent_inference_row(
    featured_df: pd.DataFrame,
    processed_df: pd.DataFrame,
    horizon_hours: int,
    max_valid_row_staleness_hours: int,
) -> tuple[pd.Timestamp, pd.Timestamp, float]:
    if featured_df.empty:
        raise ValueError(
            f"Skipping {horizon_hours}-hour prediction because no valid inference rows were produced."
        )

    latest_valid_time = parse_utc_naive(featured_df.iloc[-1]["datetime"])

    if pd.isna(latest_valid_time):
        raise ValueError(
            f"Skipping {horizon_hours}-hour prediction because the latest inference row has an invalid datetime."
        )

    latest_actual_pm_time = get_latest_actual_pm_time(processed_df)
    staleness_delta = latest_actual_pm_time - latest_valid_time
    staleness_hours = staleness_delta.total_seconds() / 3600

    if staleness_delta > pd.Timedelta(hours=max_valid_row_staleness_hours):
        raise ValueError(
            f"Skipping {horizon_hours}-hour prediction because the latest valid inference row is stale. "
            f"Latest actual PM timestamp: {latest_actual_pm_time.isoformat()}; "
            f"latest valid inference row: {latest_valid_time.isoformat()}; "
            f"gap: {staleness_hours:.2f} hours. "
            f"This usually means recent PM history is incomplete after a data gap, "
            f"so lag/rolling features cannot be built for the newest rows yet."
        )

    return latest_valid_time, latest_actual_pm_time, staleness_hours


def to_utc_aware_timestamp(value) -> pd.Timestamp:
    ts = pd.to_datetime(value, errors="coerce", utc=True, format="mixed")

    if pd.isna(ts):
        raise ValueError(f"Invalid timestamp value: {value}")

    if ts.tzinfo is None:
        return ts.tz_localize("UTC")

    return ts.tz_convert("UTC")


def ensure_target_time_is_future(
    *,
    target_time: pd.Timestamp,
    prediction_made_at_utc: datetime,
    horizon_hours: int,
    latest_actual_time: pd.Timestamp,
) -> float:
    target_time_utc = to_utc_aware_timestamp(target_time)
    latest_actual_time_utc = to_utc_aware_timestamp(latest_actual_time)
    prediction_made_at_ts = pd.Timestamp(prediction_made_at_utc)

    lead_timedelta = target_time_utc - prediction_made_at_ts
    lead_hours = lead_timedelta.total_seconds() / 3600

    if target_time_utc <= prediction_made_at_ts:
        raise ValueError(
            f"Skipping {horizon_hours}-hour prediction because target time has already passed. "
            f"Latest actual time used: {latest_actual_time_utc.isoformat()}; "
            f"target time: {target_time_utc.isoformat()}; "
            f"prediction made at: {prediction_made_at_ts.isoformat()}; "
            f"lead time: {lead_hours:.3f} hours. "
            f"This would be a retrospective/backfilled prediction, not a true forecast."
        )

    return lead_hours


def build_prediction_record(
    *,
    horizon_hours: int,
    processed_df: pd.DataFrame,
    inference_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    model,
    metadata: dict,
    max_valid_row_staleness_hours: int,
) -> dict:
    featured_df, latest_features, feature_columns = get_latest_inference_row(
        inference_df,
        horizon_hours=horizon_hours,
    )

    latest_valid_time, latest_dataset_actual_time, inference_row_staleness_hours = ensure_recent_inference_row(
        featured_df=featured_df,
        processed_df=processed_df,
        horizon_hours=horizon_hours,
        max_valid_row_staleness_hours=max_valid_row_staleness_hours,
    )

    latest_features_aligned, trained_feature_columns = align_features_to_model_metadata(
        latest_features=latest_features,
        metadata=metadata,
        fallback_feature_columns=feature_columns,
        horizon_hours=horizon_hours,
    )

    latest_row = featured_df.iloc[-1]
    latest_actual_time = parse_utc_naive(latest_row["datetime"])
    target_time = latest_actual_time + pd.Timedelta(hours=horizon_hours)

    predicted_pm25 = float(model.predict(latest_features_aligned)[0])
    latest_actual_pm25 = float(latest_row["pm25"])

    prediction_made_at_dt = datetime.now(UTC)
    lead_time_hours = ensure_target_time_is_future(
        target_time=target_time,
        prediction_made_at_utc=prediction_made_at_dt,
        horizon_hours=horizon_hours,
        latest_actual_time=latest_valid_time,
    )

    weather_alignment_basis = classify_weather_basis(target_time, weather_df)

    record = {
        "prediction_made_at_utc": prediction_made_at_dt.isoformat(),
        "anchor_time": latest_actual_time.isoformat(),
        "latest_actual_time": latest_actual_time.isoformat(),
        "target_time": target_time.isoformat(),
        "horizon_hours": horizon_hours,
        "lead_time_hours": round(lead_time_hours, 3),
        "latest_actual_pm25": latest_actual_pm25,
        "predicted_pm25": predicted_pm25,
        "predicted_category": category_from_pm25(predicted_pm25),
        "latest_actual_category": category_from_pm25(latest_actual_pm25),
        "model_name": metadata.get("model_name", "Unknown"),
        "model_saved_at_utc": metadata.get("saved_at_utc"),
        "model_slug": metadata.get("model_slug"),
        "task": metadata.get("task", f"{horizon_hours}-hour PM2.5 prediction"),
        "feature_count": len(trained_feature_columns),
        "feature_columns_used": ",".join(trained_feature_columns),
        "forecast_basis": "horizon_aligned_weather",
        "weather_alignment_basis": weather_alignment_basis,
        "latest_dataset_actual_time": latest_dataset_actual_time.isoformat(),
        "inference_row_staleness_hours": round(inference_row_staleness_hours, 3),
        "status": "pending_actual",
        "actual_pm25": None,
        "actual_category": None,
        "absolute_error": None,
        "squared_error": None,
    }

    for col in WEATHER_COLS:
        record[col] = latest_row[col] if col in latest_row.index else None

    return record


def append_prediction_record(record: dict) -> None:
    PREDICTION_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_row = pd.DataFrame([record])

    if PREDICTION_HISTORY_PATH.exists():
        history = pd.read_csv(PREDICTION_HISTORY_PATH)

        if not history.empty:
            needed_cols = ["target_time", "horizon_hours", "model_saved_at_utc"]

            if all(col in history.columns for col in needed_cols):
                history_target_time = parse_utc_naive_series(history["target_time"])
                record_target_time = parse_utc_naive(record["target_time"])
                history_model_saved = parse_utc_naive_series(history["model_saved_at_utc"])
                record_model_saved = parse_utc_naive(record["model_saved_at_utc"])

                duplicate_mask = (
                    history_target_time.eq(record_target_time)
                    & pd.to_numeric(history["horizon_hours"], errors="coerce").eq(
                        int(record["horizon_hours"])
                    )
                    & history_model_saved.eq(record_model_saved)
                )
            else:
                duplicate_mask = (
                    history.get("target_time", pd.Series(dtype=str)).astype(str).eq(
                        str(record["target_time"])
                    )
                    & history.get("model_name", pd.Series(dtype=str)).astype(str).eq(
                        str(record["model_name"])
                    )
                )

            if duplicate_mask.any():
                print(
                    f"Prediction already exists for horizon {record['horizon_hours']}h, "
                    f"target {record['target_time']}, model version {record['model_saved_at_utc']}."
                )
                print("Skipping duplicate log entry.")
                return

        history = pd.concat([history, new_row], ignore_index=True)
    else:
        history = new_row

    history.to_csv(PREDICTION_HISTORY_PATH, index=False)
    print(f"Saved prediction log to: {PREDICTION_HISTORY_PATH}")


def predict_and_log(
    horizons: list[int],
    max_valid_row_staleness_hours: int = DEFAULT_MAX_VALID_ROW_STALENESS_HOURS,
) -> list[dict]:
    processed_df = load_processed_dataset(PROCESSED_DATA_PATH)
    weather_df = load_weather_data(RAW_WEATHER_PATH)
    inference_df = build_inference_dataset(processed_df, weather_df)

    records: list[dict] = []

    for horizon_hours in horizons:
        model, metadata = load_model_bundle(horizon_hours)

        if model is None or metadata is None:
            print(f"Skipping {horizon_hours}-hour forecast: model files not found.")
            continue

        print(f"\nGenerating {horizon_hours}-hour prediction...")

        try:
            record = build_prediction_record(
                horizon_hours=horizon_hours,
                processed_df=processed_df,
                inference_df=inference_df,
                weather_df=weather_df,
                model=model,
                metadata=metadata,
                max_valid_row_staleness_hours=max_valid_row_staleness_hours,
            )
        except ValueError as e:
            print(str(e))
            continue

        print("Prediction summary:")
        print(f"Prediction made at:   {record['prediction_made_at_utc']}")
        print(f"Anchor time:          {record['anchor_time']}")
        print(f"Target time:          {record['target_time']}")
        print(f"Lead time:            {record['lead_time_hours']:.3f} hours")
        print(f"Latest actual PM2.5:  {record['latest_actual_pm25']:.4f}")
        print(f"Predicted PM2.5:      {record['predicted_pm25']:.4f}")
        print(f"Predicted category:   {record['predicted_category']}")
        print(f"Model:                {record['model_name']}")
        print(f"Model version:        {record['model_saved_at_utc']}")
        print(f"Forecast basis:       {record['forecast_basis']}")
        print(f"Weather basis:        {record['weather_alignment_basis']}")
        print(f"Latest dataset PM:    {record['latest_dataset_actual_time']}")
        print(f"Inference row lag:    {record['inference_row_staleness_hours']:.3f} hours")

        append_prediction_record(record)
        records.append(record)

    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Log PM2.5 forecasts.")
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=[1, 3, 6],
        help="Forecast horizons to log. Example: --horizons 1 3 6",
    )
    parser.add_argument(
        "--max-valid-row-staleness-hours",
        type=int,
        default=DEFAULT_MAX_VALID_ROW_STALENESS_HOURS,
        help=(
            "Skip logging if the latest valid inference row is older than this many hours "
            "behind the latest actual PM timestamp in the processed dataset."
        ),
    )
    args = parser.parse_args()

    predict_and_log(
        horizons=args.horizons,
        max_valid_row_staleness_hours=args.max_valid_row_staleness_hours,
    )