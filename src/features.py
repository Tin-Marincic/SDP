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
    "source_has_pm25",
    "source_has_weather",
    "hours_since_prev_observation",
    "weather_source",
    "wind_direction_10m",
}


def parse_datetime_utc_naive(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, errors="coerce").dt.tz_convert(None)


def load_processed_dataset(path: str | Path = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Processed dataset not found: {path}")

    df = pd.read_csv(path)

    if "datetime" not in df.columns:
        raise ValueError("Processed dataset must contain a 'datetime' column.")

    df["datetime"] = parse_datetime_utc_naive(df["datetime"])
    df = df.dropna(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)
    df = df.drop_duplicates(subset=["datetime"], keep="last").reset_index(drop=True)

    return df


def _validate_base_columns(df: pd.DataFrame) -> None:
    missing = REQUIRED_BASE_COLUMNS - set(df.columns)

    if missing:
        raise ValueError(f"Input DataFrame is missing required columns: {sorted(missing)}")


def _reindex_to_full_hourly_timeline(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()

    start = df["datetime"].min()
    end = df["datetime"].max()
    full_range = pd.date_range(start=start, end=end, freq="h")

    df = df.set_index("datetime").reindex(full_range)
    df.index.name = "datetime"

    return df.reset_index()


def get_target_column(horizon_hours: int) -> str:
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
    df = data.copy()
    _validate_base_columns(df)

    df["datetime"] = parse_datetime_utc_naive(df["datetime"])
    df = df.dropna(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)
    df = df.drop_duplicates(subset=["datetime"], keep="last").reset_index(drop=True)

    df["source_has_pm25"] = df["pm25"].notna().astype(int)

    available_weather_cols = [col for col in WEATHER_COLUMNS if col in df.columns]

    if available_weather_cols:
        df["source_has_weather"] = df[available_weather_cols].notna().all(axis=1).astype(int)
    else:
        df["source_has_weather"] = 0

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

    df = _reindex_to_full_hourly_timeline(df)

    if "source_has_pm25" not in df.columns:
        df["source_has_pm25"] = 0

    df["source_has_pm25"] = df["source_has_pm25"].fillna(0).astype(int)

    if "source_has_weather" not in df.columns:
        df["source_has_weather"] = 0

    df["source_has_weather"] = df["source_has_weather"].fillna(0).astype(int)

    df["pm25"] = pd.to_numeric(df["pm25"], errors="coerce")

    df["hour"] = df["datetime"].dt.hour
    df["day_of_week"] = df["datetime"].dt.dayofweek
    df["month"] = df["datetime"].dt.month

    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    df["pm25_lag1"] = df["pm25"].shift(1)
    df["pm25_lag3"] = df["pm25"].shift(3)
    df["pm25_lag6"] = df["pm25"].shift(6)
    df["pm25_lag12"] = df["pm25"].shift(12)
    df["pm25_lag24"] = df["pm25"].shift(24)

    df["pm25_roll3"] = df["pm25"].shift(1).rolling(window=3, min_periods=3).mean()
    df["pm25_roll6"] = df["pm25"].shift(1).rolling(window=6, min_periods=6).mean()
    df["pm25_roll24"] = df["pm25"].shift(1).rolling(window=24, min_periods=24).mean()

    if align_weather_to_target:
        for col in available_weather_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].shift(-horizon_hours)
    else:
        for col in available_weather_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "wind_direction_10m" in df.columns:
        wind_dir = pd.to_numeric(df["wind_direction_10m"], errors="coerce")
        wind_dir = wind_dir % 360
        wind_dir_rad = np.deg2rad(wind_dir)

        df["wind_dir_sin"] = np.sin(wind_dir_rad)
        df["wind_dir_cos"] = np.cos(wind_dir_rad)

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

        required_cols.extend(available_weather_cols)

        if "wind_direction_10m" in df.columns:
            required_cols.extend(["wind_dir_sin", "wind_dir_cos"])

        if include_target:
            required_cols.append(target_column)

        df = df.dropna(subset=required_cols).reset_index(drop=True)

    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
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
    featured_df = build_features(
        data,
        horizon_hours=horizon_hours,
        include_target=False,
        dropna=True,
        align_weather_to_target=True,
    )

    if featured_df.empty:
        raise ValueError(
            f"No valid inference rows available for {horizon_hours}-hour horizon."
        )

    feature_columns = get_feature_columns(featured_df)
    latest_features = featured_df.iloc[[-1]][feature_columns].copy()

    return featured_df, latest_features, feature_columns


def time_based_train_test_split(*args, **kwargs):
    raise RuntimeError(
        "time_based_train_test_split is deprecated and disabled. "
        "Use rolling-origin evaluation for all offline experiments."
    )


def category_from_pm25(value: float) -> str:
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