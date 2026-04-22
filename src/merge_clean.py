from __future__ import annotations

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
RAW_PM_PATH = BASE_DIR / "data" / "raw" / "sarajevo_pm25_hourly.csv"
RAW_WEATHER_PATH = BASE_DIR / "data" / "raw" / "sarajevo_weather_hourly.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUT_PATH = PROCESSED_DIR / "sarajevo_final_dataset.csv"

WEATHER_COLS = [
    "datetime",
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "precipitation",
]

REQUIRED_WEATHER_AFTER_MERGE = [
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "precipitation",
]


def print_gap_diagnostics(df: pd.DataFrame) -> None:
    if df.empty:
        print("\nGap diagnostics: dataset is empty.")
        return

    dt = pd.to_datetime(df["datetime"], errors="coerce").sort_values()
    diffs_hours = dt.diff().dt.total_seconds().div(3600)

    gaps_gt_1h = diffs_hours[diffs_hours > 1]
    largest_gap = gaps_gt_1h.max() if not gaps_gt_1h.empty else 0

    print("\nGap diagnostics:")
    print("Rows:", len(df))
    print("Gaps > 1 hour:", int((diffs_hours > 1).sum()))
    print("Largest gap (hours):", float(largest_gap) if pd.notna(largest_gap) else 0.0)

    if not gaps_gt_1h.empty:
        print("First 10 gap sizes > 1 hour:")
        print(gaps_gt_1h.head(10).to_string(index=False))


def main() -> None:
    # -----------------------------
    # Load datasets
    # -----------------------------
    if not RAW_PM_PATH.exists():
        raise FileNotFoundError(f"PM dataset not found: {RAW_PM_PATH}")
    if not RAW_WEATHER_PATH.exists():
        raise FileNotFoundError(f"Weather dataset not found: {RAW_WEATHER_PATH}")

    pm = pd.read_csv(RAW_PM_PATH)
    weather = pd.read_csv(RAW_WEATHER_PATH)

    # -----------------------------
    # Parse timestamps
    # -----------------------------
    # PM file: use UTC timestamp directly, then convert to naive UTC
    pm["datetime"] = pd.to_datetime(
        pm["datetime_utc"],
        utc=True,
        errors="coerce",
    ).dt.tz_convert(None)

    # Weather file: keep as naive datetime
    weather["datetime"] = pd.to_datetime(weather["datetime"], errors="coerce")

    # Drop rows with invalid timestamps
    before_pm_time = len(pm)
    pm = pm[pm["datetime"].notna()].copy()
    print("PM rows removed due to invalid datetime:", before_pm_time - len(pm))

    before_weather_time = len(weather)
    weather = weather[weather["datetime"].notna()].copy()
    print("Weather rows removed due to invalid datetime:", before_weather_time - len(weather))

    # -----------------------------
    # Keep only needed columns
    # -----------------------------
    pm = pm[["datetime", "pm25", "coverage", "completeness"]].copy()
    weather = weather[WEATHER_COLS].copy()

    # -----------------------------
    # Convert numeric columns
    # -----------------------------
    pm["pm25"] = pd.to_numeric(pm["pm25"], errors="coerce")
    pm["coverage"] = pd.to_numeric(pm["coverage"], errors="coerce")
    pm["completeness"] = pd.to_numeric(pm["completeness"], errors="coerce")

    for col in WEATHER_COLS[1:]:
        weather[col] = pd.to_numeric(weather[col], errors="coerce")

    # -----------------------------
    # Sort and drop duplicate timestamps before merge
    # Keep the latest duplicate entry if duplicates appear
    # -----------------------------
    pm = pm.sort_values("datetime").reset_index(drop=True)
    weather = weather.sort_values("datetime").reset_index(drop=True)

    before_pm_dupes = len(pm)
    pm = pm.drop_duplicates(subset=["datetime"], keep="last").reset_index(drop=True)
    print("PM duplicate datetimes removed:", before_pm_dupes - len(pm))

    before_weather_dupes = len(weather)
    weather = weather.drop_duplicates(subset=["datetime"], keep="last").reset_index(drop=True)
    print("Weather duplicate datetimes removed:", before_weather_dupes - len(weather))

    # -----------------------------
    # PM2.5 cleaning before merge
    # -----------------------------
    before_pm_filter = len(pm)
    pm = pm[(pm["pm25"].notna()) & (pm["pm25"] >= 0) & (pm["pm25"] <= 500)].copy()
    print("PM rows removed by PM2.5 range / missing filter:", before_pm_filter - len(pm))

    # Optional sanity checks for coverage/completeness
    pm["coverage"] = pm["coverage"].where((pm["coverage"] >= 0) & (pm["coverage"] <= 100))
    pm["completeness"] = pm["completeness"].where((pm["completeness"] >= 0) & (pm["completeness"] <= 100))

    # -----------------------------
    # Weather cleaning before merge
    # Replace impossible values with NaN (do not immediately drop yet)
    # -----------------------------
    weather["relative_humidity_2m"] = weather["relative_humidity_2m"].where(
        (weather["relative_humidity_2m"] >= 0) & (weather["relative_humidity_2m"] <= 100)
    )

    weather["cloud_cover"] = weather["cloud_cover"].where(
        (weather["cloud_cover"] >= 0) & (weather["cloud_cover"] <= 100)
    )

    weather["precipitation"] = weather["precipitation"].where(
        (weather["precipitation"] >= 0) & (weather["precipitation"] <= 200)
    )

    weather["wind_speed_10m"] = weather["wind_speed_10m"].where(
        (weather["wind_speed_10m"] >= 0) & (weather["wind_speed_10m"] <= 75)
    )

    weather["wind_direction_10m"] = weather["wind_direction_10m"].where(
        (weather["wind_direction_10m"] >= 0) & (weather["wind_direction_10m"] <= 360)
    )

    weather["surface_pressure"] = weather["surface_pressure"].where(
        (weather["surface_pressure"] >= 850) & (weather["surface_pressure"] <= 1100)
    )

    weather["temperature_2m"] = weather["temperature_2m"].where(
        (weather["temperature_2m"] >= -40) & (weather["temperature_2m"] <= 50)
    )

    print("\nMissing values in weather after range checks:")
    print(weather.isna().sum())

    # -----------------------------
    # Merge on datetime
    # We keep only timestamps where both PM and weather are available.
    # The full-hourly continuity fix is handled later in src.features.py,
    # where the dataset is reindexed before lag features are created.
    # -----------------------------
    df = pd.merge(pm, weather, on="datetime", how="inner")

    print("\nRows after merge:", len(df))
    print("Rows with missing pm25 after merge:", df["pm25"].isna().sum())
    print("\nFirst 5 rows after merge:")
    print(df.head())

    # -----------------------------
    # Drop rows with missing required weather values after merge
    # -----------------------------
    before_weather_missing_drop = len(df)
    df = df.dropna(subset=["pm25"] + REQUIRED_WEATHER_AFTER_MERGE).copy()
    print(
        "\nRows removed due to missing required PM/weather values after merge:",
        before_weather_missing_drop - len(df)
    )

    # -----------------------------
    # Drop exact duplicates
    # -----------------------------
    before_drop_duplicates = len(df)
    df = df.drop_duplicates().copy()
    print("Exact duplicate rows removed after merge:", before_drop_duplicates - len(df))

    # -----------------------------
    # Sort by time
    # -----------------------------
    df = df.sort_values("datetime").reset_index(drop=True)

    # -----------------------------
    # Remove isolated suspicious PM2.5 spikes
    # -----------------------------
    prev_pm25 = df["pm25"].shift(1)
    next_pm25 = df["pm25"].shift(-1)

    prev_dt = df["datetime"].shift(1)
    next_dt = df["datetime"].shift(-1)

    prev_is_1h = (df["datetime"] - prev_dt) == pd.Timedelta(hours=1)
    next_is_1h = (next_dt - df["datetime"]) == pd.Timedelta(hours=1)

    isolated_spike = (
        (df["pm25"] >= 300)
        & prev_pm25.notna()
        & next_pm25.notna()
        & prev_is_1h
        & next_is_1h
        & (prev_pm25 <= 100)
        & (next_pm25 <= 100)
        & (df["pm25"] >= 5 * prev_pm25.clip(lower=1))
        & (df["pm25"] >= 5 * next_pm25.clip(lower=1))
    )

    print("Isolated suspicious PM2.5 spikes removed:", int(isolated_spike.sum()))

    if isolated_spike.any():
        print("\nExamples of removed isolated spikes:")
        print(df.loc[isolated_spike, ["datetime", "pm25"]].head(10))

    df = df[~isolated_spike].copy()

    # -----------------------------
    # Final checks
    # -----------------------------
    df = df.sort_values("datetime").reset_index(drop=True)

    print("\nRows after cleaning:", len(df))
    print("\nMissing values in final dataset:")
    print(df.isna().sum())

    print("\nFinal columns:")
    print(df.columns.tolist())

    print("\nDate range:")
    print("Start:", df["datetime"].min())
    print("End:", df["datetime"].max())

    print_gap_diagnostics(df)

    # -----------------------------
    # Save final dataset
    # -----------------------------
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print("\nDone.")
    print(f"Saved cleaned merged file as: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()