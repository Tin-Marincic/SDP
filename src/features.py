from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


DEFAULT_DATASET_PATH = Path("data/processed/sarajevo_final_dataset.csv")

REQUIRED_BASE_COLUMNS = {
    "datetime",
    "pm25",
}

WEATHER_COLUMNS = [
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "precipitation",
]

NON_FEATURE_COLUMNS = {
    "datetime",
    "coverage",
    "completeness",
    "pm25",
    "source_has_pm25",
    "source_has_weather",
    "hours_since_prev_observation",
    "weather_source",
}


def load_processed_dataset(path: str | Path = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """
    Load the processed Sarajevo dataset and ensure datetime is parsed correctly.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Processed dataset not found: {path}")

    df = pd.read_csv(path)
    if "datetime" not in df.columns:
        raise ValueError("Processed dataset must contain a 'datetime' column.")

    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    df = df.dropna(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)

    # Keep the latest row if duplicate datetimes somehow appear
    df = df.drop_duplicates(subset=["datetime"], keep="last").reset_index(drop=True)
    return df


def _validate_base_columns(df: pd.DataFrame) -> None:
    missing = REQUIRED_BASE_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Input DataFrame is missing required columns: {sorted(missing)}")


def _reindex_to_full_hourly_timeline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reindex the dataset to a continuous hourly timeline so lag features represent
    true hourly lags rather than previous available rows.
    """
    if df.empty:
        return df.copy()

    start = df["datetime"].min()
    end = df["datetime"].max()
    full_range = pd.date_range(start=start, end=end, freq="h")

    df = df.set_index("datetime").reindex(full_range)
    df.index.name = "datetime"
    df = df.reset_index()

    return df


def get_target_column(horizon_hours: int) -> str:
    """
    Return the target column name for the requested forecast horizon.
    Example:
    - 1  -> target_pm25_t_plus_1h
    - 3  -> target_pm25_t_plus_3h
    - 6  -> target_pm25_t_plus_6h
    """
    if horizon_hours < 1:
        raise ValueError("horizon_hours must be at least 1.")
    return f"target_pm25_t_plus_{horizon_hours}h"


def build_features(
    data: pd.DataFrame,
    *,
    horizon_hours: int = 1,
    include_target: bool = True,
    dropna: bool = True,
    align_weather_to_target: bool = True,
) -> pd.DataFrame:
    """
    Build shared forecasting features for Sarajevo PM2.5 prediction.

    Main fixes in this version:
    - reindexes the data to a full hourly timeline so lag/rolling features are honest
    - optionally aligns weather variables to the requested forecast horizon
      (for example, +3h prediction uses weather from t+3 when available)

    Features included:
    - calendar/time features
    - cyclical encodings for hour and month
    - lag features for PM2.5
    - rolling means using only past values
    - optional target column for the requested forecast horizon
    """
    df = data.copy()
    _validate_base_columns(df)

    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    df = df.dropna(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)
    df = df.drop_duplicates(subset=["datetime"], keep="last").reset_index(drop=True)

    # Keep track of which rows were originally observed before reindexing
    df["source_has_pm25"] = df["pm25"].notna().astype(int)

    available_weather_cols = [col for col in WEATHER_COLUMNS if col in df.columns]
    if available_weather_cols:
        df["source_has_weather"] = df[available_weather_cols].notna().all(axis=1).astype(int)
    else:
        df["source_has_weather"] = 0

    # Track distance to previous observed PM2.5 before reindexing
    observed_only = df.loc[df["pm25"].notna(), ["datetime"]].copy()
    observed_only["prev_observed_datetime"] = observed_only["datetime"].shift(1)
    observed_only["hours_since_prev_observation"] = (
        observed_only["datetime"] - observed_only["prev_observed_datetime"]
    ).dt.total_seconds() / 3600.0

    df = df.merge(
        observed_only[["datetime", "hours_since_prev_observation"]],
        on="datetime",
        how="left",
    )

    # Critical fix: put data on a continuous hourly timeline
    df = _reindex_to_full_hourly_timeline(df)

    # Recreate helper flags after reindex where missing rows appear
    if "source_has_pm25" not in df.columns:
        df["source_has_pm25"] = 0
    df["source_has_pm25"] = df["source_has_pm25"].fillna(0).astype(int)

    if "source_has_weather" not in df.columns:
        df["source_has_weather"] = 0
    df["source_has_weather"] = df["source_has_weather"].fillna(0).astype(int)

    # After reindex, missing timestamps inserted by the timeline will have NaN PM2.5
    df["pm25"] = pd.to_numeric(df["pm25"], errors="coerce")

    # Basic time features
    df["hour"] = df["datetime"].dt.hour
    df["day_of_week"] = df["datetime"].dt.dayofweek
    df["month"] = df["datetime"].dt.month

    # Cyclical encoding
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    # Honest hourly lag features.
    # Because we reindexed to a complete hourly timeline, shift(1) now really means 1 hour.
    df["pm25_lag1"] = df["pm25"].shift(1)
    df["pm25_lag3"] = df["pm25"].shift(3)
    df["pm25_lag6"] = df["pm25"].shift(6)
    df["pm25_lag12"] = df["pm25"].shift(12)
    df["pm25_lag24"] = df["pm25"].shift(24)

    # Honest rolling features using only past hours.
    # Missing hours stay missing, which prevents broken windows from pretending to be continuous.
    df["pm25_roll3"] = df["pm25"].shift(1).rolling(window=3, min_periods=3).mean()
    df["pm25_roll6"] = df["pm25"].shift(1).rolling(window=6, min_periods=6).mean()
    df["pm25_roll24"] = df["pm25"].shift(1).rolling(window=24, min_periods=24).mean()

    # Align weather variables to the forecast horizon when requested.
    # Example: for horizon_hours=3, row at time t uses weather from time t+3.
    if align_weather_to_target:
        for col in available_weather_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].shift(-horizon_hours)
    else:
        for col in available_weather_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Dynamic target
    target_column = get_target_column(horizon_hours)
    if include_target:
        df[target_column] = df["pm25"].shift(-horizon_hours)

    if dropna:
        required_cols = [
            "pm25",
            "pm25_lag1",
            "pm25_lag3",
            "pm25_lag6",
            "pm25_lag12",
            "pm25_lag24",
            "pm25_roll3",
            "pm25_roll6",
            "pm25_roll24",
        ]

        # If weather columns exist, require them too so training/inference uses proper horizon-aligned weather.
        required_cols.extend(available_weather_cols)

        if include_target:
            required_cols.append(target_column)

        df = df.dropna(subset=required_cols).reset_index(drop=True)

    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """
    Return columns that should be used as model inputs.
    Excludes datetime, raw PM2.5, helper columns, and any target columns.
    """
    return [
        col
        for col in df.columns
        if col not in NON_FEATURE_COLUMNS and not col.startswith("target_pm25_t_plus_")
    ]


def prepare_training_data(
    data: pd.DataFrame,
    *,
    horizon_hours: int = 1,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, list[str], str]:
    """
    Build the full training dataset for a selected forecast horizon.

    Returns:
    - engineered dataframe
    - X
    - y
    - feature column names
    - target column name
    """
    featured_df = build_features(
        data,
        horizon_hours=horizon_hours,
        include_target=True,
        dropna=True,
        align_weather_to_target=True,
    )
    feature_columns = get_feature_columns(featured_df)
    target_column = get_target_column(horizon_hours)

    X = featured_df[feature_columns].copy()
    y = featured_df[target_column].copy()

    return featured_df, X, y, feature_columns, target_column


def get_latest_inference_row(
    data: pd.DataFrame,
    *,
    horizon_hours: int = 1,
) -> Tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Build features without target creation for inference use and return:
    - engineered dataframe
    - latest valid feature row (1-row dataframe)
    - feature column names

    The latest returned row is the latest row that still has:
    - valid hourly lag/rolling history
    - current PM2.5 available
    - horizon-aligned weather available
    """
    featured_df = build_features(
        data,
        horizon_hours=horizon_hours,
        include_target=False,
        dropna=True,
        align_weather_to_target=True,
    )
    feature_columns = get_feature_columns(featured_df)
    latest_features = featured_df.iloc[[-1]][feature_columns].copy()

    return featured_df, latest_features, feature_columns


def time_based_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    train_ratio: float = 0.8,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Perform a chronological train/test split for time-series forecasting.
    """
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1.")

    split_index = int(len(X) * train_ratio)

    X_train = X.iloc[:split_index].copy()
    X_test = X.iloc[split_index:].copy()
    y_train = y.iloc[:split_index].copy()
    y_test = y.iloc[split_index:].copy()

    return X_train, X_test, y_train, y_test


def category_from_pm25(value: float) -> str:
    """
    Convert PM2.5 concentration to an air-quality category.
    """
    if value <= 12:
        return "Good"
    if value <= 35.4:
        return "Moderate"
    if value <= 55.4:
        return "Unhealthy for Sensitive Groups"
    if value <= 150.4:
        return "Unhealthy"
    if value <= 250.4:
        return "Very Unhealthy"
    return "Hazardous"


if __name__ == "__main__":
    df = load_processed_dataset()

    for horizon in [1, 3, 6]:
        featured_df, X, y, feature_columns, target_column = prepare_training_data(
            df,
            horizon_hours=horizon,
        )
        print(f"\n=== Horizon: {horizon} hour(s) ===")
        print("Loaded processed dataset:", len(df), "rows")
        print("Feature-engineered dataset:", len(featured_df), "rows")
        print("Number of model features:", len(feature_columns))
        print("Target column:", target_column)
        print("Last engineered row preview:")
        print(featured_df.tail(1).T)