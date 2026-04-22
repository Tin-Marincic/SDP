from __future__ import annotations

from pathlib import Path

import pandas as pd

try:
    from src.features import category_from_pm25, load_processed_dataset
except ImportError:
    from features import category_from_pm25, load_processed_dataset


BASE_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed" / "sarajevo_final_dataset.csv"
PREDICTION_HISTORY_PATH = BASE_DIR / "logs" / "prediction_history.csv"


def ensure_columns(history: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure required columns exist and have suitable dtypes.
    """
    required_text_cols = [
        "status",
        "actual_category",
        "predicted_category",
        "latest_actual_category",
        "model_name",
        "task",
    ]

    required_numeric_cols = [
        "actual_pm25",
        "absolute_error",
        "squared_error",
    ]

    for col in required_text_cols:
        if col not in history.columns:
            history[col] = None
        history[col] = history[col].astype("object")

    for col in required_numeric_cols:
        if col not in history.columns:
            history[col] = pd.NA
        history[col] = pd.to_numeric(history[col], errors="coerce")

    return history


def evaluate_pending_predictions() -> int:
    """
    Update prediction_history.csv by matching pending predictions with real PM2.5
    values from the processed dataset once the target time exists.

    Returns
    -------
    int
        Number of predictions updated.
    """
    if not PREDICTION_HISTORY_PATH.exists():
        print(f"Prediction history not found: {PREDICTION_HISTORY_PATH}")
        return 0

    history = pd.read_csv(PREDICTION_HISTORY_PATH)

    if history.empty:
        print("Prediction history is empty. Nothing to evaluate.")
        return 0

    history = ensure_columns(history)

    df_actual = load_processed_dataset(PROCESSED_DATA_PATH)

    actual_lookup = df_actual[["datetime", "pm25"]].copy()
    actual_lookup["datetime"] = pd.to_datetime(actual_lookup["datetime"], errors="coerce")
    actual_lookup = actual_lookup.dropna(subset=["datetime"])
    actual_lookup = actual_lookup.drop_duplicates(subset=["datetime"], keep="last")
    actual_lookup = actual_lookup.set_index("datetime")["pm25"].to_dict()

    for col in ["prediction_made_at_utc", "latest_actual_time", "target_time"]:
        if col in history.columns:
            history[col] = pd.to_datetime(history[col], errors="coerce")

    if "status" not in history.columns:
        history["status"] = "pending_actual"
    history["status"] = history["status"].astype("object")

    updated_count = 0

    for idx, row in history.iterrows():
        status = str(row.get("status", "")).strip().lower()
        if status != "pending_actual":
            continue

        target_time = row.get("target_time")
        if pd.isna(target_time):
            continue

        actual_pm25 = actual_lookup.get(target_time)
        if actual_pm25 is None or pd.isna(actual_pm25):
            continue

        predicted_pm25 = row.get("predicted_pm25")
        if pd.isna(predicted_pm25):
            continue

        predicted_pm25 = float(predicted_pm25)
        actual_pm25 = float(actual_pm25)

        absolute_error = abs(predicted_pm25 - actual_pm25)
        squared_error = (predicted_pm25 - actual_pm25) ** 2

        history.at[idx, "actual_pm25"] = actual_pm25
        history.at[idx, "actual_category"] = category_from_pm25(actual_pm25)
        history.at[idx, "absolute_error"] = absolute_error
        history.at[idx, "squared_error"] = squared_error
        history.at[idx, "status"] = "evaluated"

        updated_count += 1

    for col in ["prediction_made_at_utc", "latest_actual_time", "target_time"]:
        if col in history.columns:
            history[col] = history[col].apply(
                lambda x: x.isoformat() if pd.notna(x) else None
            )

    history.to_csv(PREDICTION_HISTORY_PATH, index=False)

    print(f"Updated {updated_count} prediction(s).")
    print(f"Saved evaluation results to: {PREDICTION_HISTORY_PATH}")

    return updated_count


if __name__ == "__main__":
    evaluate_pending_predictions()