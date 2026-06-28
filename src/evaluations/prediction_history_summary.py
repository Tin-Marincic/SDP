from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]

CANDIDATE_HISTORY_PATHS = [
    BASE_DIR / "logs" / "prediction_history.csv",
    BASE_DIR / "data" / "processed" / "prediction_history.csv",
    BASE_DIR / "logs" / "forecast_history.csv",
    BASE_DIR / "data" / "processed" / "forecast_history.csv",
]

OUTPUT_PATH = BASE_DIR / "data" / "processed" / "prediction_history_summary.csv"
OUTPUT_CLEANED_PATH = BASE_DIR / "data" / "processed" / "prediction_history_cleaned.csv"


DATETIME_ALIASES = {
    "prediction_time": [
        "prediction_time",
        "prediction_timestamp",
        "prediction_made_at",
        "prediction_made_at_utc",
        "created_at",
        "forecast_created_at",
        "logged_at",
    ],
    "target_time": [
        "target_time",
        "target_timestamp",
        "target_datetime",
        "forecast_target_time",
        "predicted_for",
    ],
    "latest_actual_time": [
        "latest_actual_time",
        "latest_actual_timestamp",
        "latest_actual_datetime",
        "latest_observation_time",
        "latest_observation_datetime",
        "source_datetime",
    ],
}

VALUE_ALIASES = {
    "horizon_hours": [
        "horizon_hours",
        "horizon",
        "forecast_horizon",
    ],
    "predicted_pm25": [
        "predicted_pm25",
        "prediction",
        "predicted_value",
        "forecast_pm25",
    ],
    "actual_pm25": [
        "actual_pm25",
        "actual_value",
        "observed_pm25",
        "target_actual_pm25",
    ],
    "absolute_error": [
        "absolute_error",
        "abs_error",
        "mae_error",
    ],
    "squared_error": [
        "squared_error",
        "sq_error",
    ],
    "wall_clock_lead_time_hours": [
        "wall_clock_lead_time_hours",
        "lead_time_hours",
    ],
}


def find_existing_history_path() -> Path | None:
    for path in CANDIDATE_HISTORY_PATHS:
        if path.exists():
            return path
    return None


def find_column(df: pd.DataFrame, aliases: list[str]) -> str | None:
    lower_to_original = {col.lower(): col for col in df.columns}

    for alias in aliases:
        if alias.lower() in lower_to_original:
            return lower_to_original[alias.lower()]

    return None


def parse_datetime_column(series: pd.Series) -> pd.Series:
    """
    Parse mixed timestamp strings safely.

    All timestamps are normalized to UTC first and then made timezone-naive.
    This prevents pandas errors caused by mixing tz-aware and tz-naive values.
    """
    return pd.to_datetime(series, errors="coerce", utc=True, format="mixed").dt.tz_convert(None)


def validate_lead_times(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only physically meaningful lead times.

    The prediction log already contains lead_time_hours. That column is safer
    than reconstructing lead time from older mixed timestamp formats.

    Rules:
    - negative lead times are invalid;
    - lead times larger than the nominal horizon are invalid;
    - invalid values are replaced with NaN instead of deleted.
    """
    result = df.copy()

    if "wall_clock_lead_time_hours" not in result.columns:
        return result

    result["wall_clock_lead_time_hours"] = pd.to_numeric(
        result["wall_clock_lead_time_hours"],
        errors="coerce",
    )

    invalid = result["wall_clock_lead_time_hours"] < 0

    if "horizon_hours" in result.columns:
        horizon = pd.to_numeric(result["horizon_hours"], errors="coerce")
        invalid = invalid | (result["wall_clock_lead_time_hours"] > horizon)

    result.loc[invalid, "wall_clock_lead_time_hours"] = np.nan

    return result


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()

    # Standardize datetime columns.
    for standard_name, aliases in DATETIME_ALIASES.items():
        col = find_column(result, aliases)
        if col is not None:
            result[standard_name] = parse_datetime_column(result[col])

    # Standardize numeric columns.
    for standard_name, aliases in VALUE_ALIASES.items():
        col = find_column(result, aliases)
        if col is not None:
            result[standard_name] = pd.to_numeric(result[col], errors="coerce")

    # Recalculate errors if they are missing.
    if "absolute_error" not in result.columns:
        if {"actual_pm25", "predicted_pm25"}.issubset(result.columns):
            result["absolute_error"] = (
                result["actual_pm25"] - result["predicted_pm25"]
            ).abs()

    if "squared_error" not in result.columns:
        if {"actual_pm25", "predicted_pm25"}.issubset(result.columns):
            result["squared_error"] = (
                result["actual_pm25"] - result["predicted_pm25"]
            ) ** 2

    # Calculate data-relative horizon if possible.
    if "data_relative_horizon_hours" not in result.columns:
        if {"target_time", "latest_actual_time"}.issubset(result.columns):
            result["data_relative_horizon_hours"] = (
                result["target_time"] - result["latest_actual_time"]
            ).dt.total_seconds() / 3600.0

    # If horizon is missing, infer it from target_time - latest_actual_time.
    if "horizon_hours" not in result.columns:
        if "data_relative_horizon_hours" in result.columns:
            result["horizon_hours"] = (
                result["data_relative_horizon_hours"].round().astype("Int64")
            )

    # Important: validate existing lead_time_hours, but do not overwrite it
    # with target_time - prediction_time because older logs can mix time bases.
    result = validate_lead_times(result)

    return result


def safe_float(value) -> float:
    if pd.isna(value):
        return np.nan
    return float(value)


def summarize_by_horizon(df: pd.DataFrame) -> pd.DataFrame:
    evaluated = df.copy()

    if "actual_pm25" in evaluated.columns:
        evaluated = evaluated[evaluated["actual_pm25"].notna()]
    elif "absolute_error" in evaluated.columns:
        evaluated = evaluated[evaluated["absolute_error"].notna()]

    if evaluated.empty:
        return pd.DataFrame(
            [
                {
                    "horizon_hours": "all",
                    "evaluated_predictions": 0,
                    "mae": np.nan,
                    "rmse": np.nan,
                    "median_absolute_error": np.nan,
                    "valid_lead_time_count": 0,
                    "median_wall_clock_lead_time_hours": np.nan,
                    "min_wall_clock_lead_time_hours": np.nan,
                    "max_wall_clock_lead_time_hours": np.nan,
                    "note": "No evaluated predictions found in prediction history.",
                }
            ]
        )

    group_col = "horizon_hours" if "horizon_hours" in evaluated.columns else None
    grouped = (
        evaluated.groupby(group_col, dropna=False)
        if group_col
        else [("all", evaluated)]
    )

    rows = []

    for horizon, group in grouped:
        if "absolute_error" in group.columns:
            mae = safe_float(group["absolute_error"].mean())
            median_abs_error = safe_float(group["absolute_error"].median())
        else:
            mae = np.nan
            median_abs_error = np.nan

        if "squared_error" in group.columns:
            rmse = safe_float(np.sqrt(group["squared_error"].mean()))
        elif {"actual_pm25", "predicted_pm25"}.issubset(group.columns):
            rmse = safe_float(
                np.sqrt(
                    ((group["actual_pm25"] - group["predicted_pm25"]) ** 2).mean()
                )
            )
        else:
            rmse = np.nan

        if "wall_clock_lead_time_hours" in group.columns:
            valid_leads = group["wall_clock_lead_time_hours"].dropna()
            valid_lead_count = int(len(valid_leads))

            if valid_lead_count > 0:
                median_lead = safe_float(valid_leads.median())
                min_lead = safe_float(valid_leads.min())
                max_lead = safe_float(valid_leads.max())
            else:
                median_lead = np.nan
                min_lead = np.nan
                max_lead = np.nan
        else:
            valid_lead_count = 0
            median_lead = np.nan
            min_lead = np.nan
            max_lead = np.nan

        rows.append(
            {
                "horizon_hours": horizon,
                "evaluated_predictions": int(len(group)),
                "mae": mae,
                "rmse": rmse,
                "median_absolute_error": median_abs_error,
                "valid_lead_time_count": valid_lead_count,
                "median_wall_clock_lead_time_hours": median_lead,
                "min_wall_clock_lead_time_hours": min_lead,
                "max_wall_clock_lead_time_hours": max_lead,
                "note": (
                    "Operational prediction-history summary. "
                    "These results are preliminary if the sample is small. "
                    "Invalid or missing lead-time values are excluded from lead-time statistics."
                ),
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    history_path = find_existing_history_path()

    if history_path is None:
        print("No prediction history file found.")
        print("Checked these paths:")
        for path in CANDIDATE_HISTORY_PATHS:
            print(f" - {path}")

        summary = pd.DataFrame(
            [
                {
                    "horizon_hours": "all",
                    "evaluated_predictions": 0,
                    "mae": np.nan,
                    "rmse": np.nan,
                    "median_absolute_error": np.nan,
                    "valid_lead_time_count": 0,
                    "median_wall_clock_lead_time_hours": np.nan,
                    "min_wall_clock_lead_time_hours": np.nan,
                    "max_wall_clock_lead_time_hours": np.nan,
                    "note": "No prediction history file found.",
                }
            ]
        )
        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(OUTPUT_PATH, index=False)
        print(f"\nSaved empty summary to: {OUTPUT_PATH}")
        return

    print(f"Loading prediction history from: {history_path}")
    df = pd.read_csv(history_path)
    print(f"Loaded {len(df)} prediction-history rows.")
    print("Columns found:")
    print(list(df.columns))

    cleaned = standardize_columns(df)
    summary = summarize_by_horizon(cleaned)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(OUTPUT_CLEANED_PATH, index=False)
    summary.to_csv(OUTPUT_PATH, index=False)

    print("\nPREDICTION HISTORY SUMMARY")
    print(summary.to_string(index=False))

    print(f"\nSaved cleaned prediction history to: {OUTPUT_CLEANED_PATH}")
    print(f"Saved prediction history summary to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
