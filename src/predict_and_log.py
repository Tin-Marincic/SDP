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

LEGACY_MODEL_PATH = BASE_DIR / "models" / "current_model.pkl"
LEGACY_METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"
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


def get_model_path(horizon_hours: int) -> Path:
    return BASE_DIR / "models" / f"current_model_h{horizon_hours}.pkl"


def get_metadata_path(horizon_hours: int) -> Path:
    return BASE_DIR / "models" / f"model_metadata_h{horizon_hours}.json"


def load_model_bundle(horizon_hours: int):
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


def load_weather_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()

    df = pd.read_csv(path)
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

    future_weather = future_weather[["datetime"] + [c for c in WEATHER_COLS if c in future_weather.columns]].copy()

    # Build future rows with same schema as processed dataset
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

    # For duplicate timestamps, prefer the row that has PM2.5 if present; otherwise keep the latest.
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


def build_prediction_record(
    *,
    horizon_hours: int,
    processed_df: pd.DataFrame,
    inference_df: pd.DataFrame,
    model,
    metadata: dict,
) -> dict:
    featured_df, latest_features, feature_columns = get_latest_inference_row(
        inference_df,
        horizon_hours=horizon_hours,
    )

    latest_row = featured_df.iloc[-1]
    latest_actual_time = pd.to_datetime(latest_row["datetime"])
    target_time = latest_actual_time + pd.Timedelta(hours=horizon_hours)

    predicted_pm25 = float(model.predict(latest_features)[0])
    latest_actual_pm25 = float(latest_row["pm25"])
    prediction_made_at = datetime.now(UTC).isoformat()

    processed_latest_time = pd.to_datetime(processed_df["datetime"]).max()
    uses_future_weather = bool(target_time > processed_latest_time)

    record = {
        "prediction_made_at_utc": prediction_made_at,
        "anchor_time": latest_actual_time.isoformat(),
        "latest_actual_time": latest_actual_time.isoformat(),
        "target_time": target_time.isoformat(),
        "horizon_hours": horizon_hours,
        "latest_actual_pm25": latest_actual_pm25,
        "predicted_pm25": predicted_pm25,
        "predicted_category": category_from_pm25(predicted_pm25),
        "latest_actual_category": category_from_pm25(latest_actual_pm25),
        "model_name": metadata.get("model_name", "Unknown"),
        "model_saved_at_utc": metadata.get("saved_at_utc"),
        "model_slug": metadata.get("model_slug"),
        "archive_model_path": metadata.get("archive_model_path"),
        "archive_metadata_path": metadata.get("archive_metadata_path"),
        "task": metadata.get("task", f"{horizon_hours}-hour PM2.5 prediction"),
        "feature_count": metadata.get("feature_count", len(feature_columns)),
        "feature_columns_used": ",".join(metadata.get("feature_columns", feature_columns)),
        "forecast_basis": "horizon_aligned_weather",
        "weather_alignment_basis": "future_forecast_weather" if uses_future_weather else "historical_weather",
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
                duplicate_mask = (
                    (history["target_time"] == record["target_time"])
                    & (history["horizon_hours"].astype(str) == str(record["horizon_hours"]))
                    & (history["model_saved_at_utc"].astype(str) == str(record["model_saved_at_utc"]))
                )
            else:
                duplicate_mask = (
                    (history["target_time"] == record["target_time"])
                    & (history["model_name"] == record["model_name"])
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


def predict_and_log(horizons: list[int]) -> list[dict]:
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
        record = build_prediction_record(
            horizon_hours=horizon_hours,
            processed_df=processed_df,
            inference_df=inference_df,
            model=model,
            metadata=metadata,
        )

        print("Prediction summary:")
        print(f"Prediction made at:   {record['prediction_made_at_utc']}")
        print(f"Anchor time:          {record['anchor_time']}")
        print(f"Target time:          {record['target_time']}")
        print(f"Latest actual PM2.5:  {record['latest_actual_pm25']:.4f}")
        print(f"Predicted PM2.5:      {record['predicted_pm25']:.4f}")
        print(f"Predicted category:   {record['predicted_category']}")
        print(f"Model:                {record['model_name']}")
        print(f"Model version:        {record['model_saved_at_utc']}")
        print(f"Forecast basis:       {record['forecast_basis']}")
        print(f"Weather basis:        {record['weather_alignment_basis']}")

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
    args = parser.parse_args()

    predict_and_log(args.horizons)