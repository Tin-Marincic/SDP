from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests


BASE_DIR = Path(__file__).resolve().parents[1]
RAW_WEATHER_PATH = BASE_DIR / "data" / "raw" / "sarajevo_weather_hourly.csv"

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

LATITUDE = 43.856665
LONGITUDE = 18.398205

# Keep weather on UTC so it aligns with PM datetime_utc.
API_TIMEZONE = "UTC"

HOURLY_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "precipitation",
]

MAX_RETRIES = 5
FORECAST_HOURS_AHEAD = 48
FULL_HISTORY_START_DATE = "2023-05-06"


def utc_now_hour_naive() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(UTC)).tz_localize(None).floor("h")


def safe_get(url: str, *, params: dict, timeout: int = 60) -> requests.Response:
    """
    Perform a GET request with retry logic for temporary failures.
    """
    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(url, params=params, timeout=timeout)

            if response.status_code == 200:
                return response

            if response.status_code in {429, 500, 502, 503, 504}:
                print(f"Temporary API issue ({response.status_code}) on attempt {attempt}/{MAX_RETRIES}")
                time.sleep(attempt * 2)
                continue

            response.raise_for_status()

        except requests.RequestException as e:
            last_error = e
            print(f"Request failed on attempt {attempt}/{MAX_RETRIES}: {e}")
            time.sleep(attempt * 2)

    raise RuntimeError(f"Failed to fetch data after {MAX_RETRIES} attempts. Last error: {last_error}")


def load_existing_data(path: Path) -> pd.DataFrame:
    """
    Load existing weather data if present.

    Stored format:
    - datetime saved as naive UTC timestamps
    """
    if not path.exists():
        return pd.DataFrame()

    df = pd.read_csv(path)

    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True, errors="coerce").dt.tz_convert(None)

    if "weather_source" not in df.columns:
        df["weather_source"] = "unknown"

    return df


def determine_archive_date_range(existing_df: pd.DataFrame) -> tuple[str, str]:
    """
    Determine the incremental archive fetch window.

    Important:
    - Use only historical/present rows to decide the refresh window.
    - Do NOT let future forecast rows move the archive start date forward.
    """
    now_hour = utc_now_hour_naive()

    if existing_df.empty or "datetime" not in existing_df.columns:
        start_date = FULL_HISTORY_START_DATE
    else:
        historical_existing = existing_df[existing_df["datetime"] <= now_hour].copy()

        if historical_existing.empty:
            start_date = FULL_HISTORY_START_DATE
        else:
            latest_hist_dt = historical_existing["datetime"].max()
            if pd.isna(latest_hist_dt):
                start_date = FULL_HISTORY_START_DATE
            else:
                start_date = (latest_hist_dt.date() - timedelta(days=1)).isoformat()

    end_date = datetime.now(UTC).date().isoformat()
    return start_date, end_date


def _build_weather_df_from_hourly(hourly: dict, weather_source: str) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "datetime": hourly["time"],
            "temperature_2m": hourly["temperature_2m"],
            "relative_humidity_2m": hourly["relative_humidity_2m"],
            "surface_pressure": hourly["surface_pressure"],
            "cloud_cover": hourly["cloud_cover"],
            "wind_speed_10m": hourly["wind_speed_10m"],
            "wind_direction_10m": hourly["wind_direction_10m"],
            "precipitation": hourly["precipitation"],
            "weather_source": weather_source,
        }
    )

    if df.empty:
        return df

    df["datetime"] = pd.to_datetime(df["datetime"], utc=True, errors="coerce").dt.tz_convert(None)
    df = df.dropna(subset=["datetime"]).copy()
    return df


def fetch_archive_weather(existing_df: pd.DataFrame) -> pd.DataFrame:
    """
    Fetch historical weather data incrementally from the archive API.
    """
    start_date, end_date = determine_archive_date_range(existing_df)

    if start_date > end_date:
        print("No new archive weather date range to fetch.")
        return pd.DataFrame()

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(HOURLY_VARS),
        "timezone": API_TIMEZONE,
    }

    print(f"Fetching archive weather data from {start_date} to {end_date} in {API_TIMEZONE}...")

    response = safe_get(ARCHIVE_URL, params=params, timeout=60)
    data = response.json()

    if "hourly" not in data:
        raise RuntimeError(f"Unexpected archive weather API response: {data}")

    archive_df = _build_weather_df_from_hourly(data["hourly"], weather_source="archive")

    print(f"Fetched {len(archive_df)} archive weather rows.")
    return archive_df


def fetch_forecast_weather() -> pd.DataFrame:
    """
    Fetch near-future hourly forecast weather so inference can use weather
    expected at t+1, t+3, and t+6.

    Forecast rows kept in the stored file should be future-only.
    """
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "hourly": ",".join(HOURLY_VARS),
        "timezone": API_TIMEZONE,
        "forecast_days": 3,
    }

    print(f"Fetching forecast weather data in {API_TIMEZONE}...")

    response = safe_get(FORECAST_URL, params=params, timeout=60)
    data = response.json()

    if "hourly" not in data:
        raise RuntimeError(f"Unexpected forecast weather API response: {data}")

    forecast_df = _build_weather_df_from_hourly(data["hourly"], weather_source="forecast")

    if forecast_df.empty:
        print("No forecast weather rows returned.")
        return forecast_df

    now_hour = utc_now_hour_naive()
    max_ts = now_hour + pd.Timedelta(hours=FORECAST_HOURS_AHEAD)

    # Keep only future forecast rows.
    forecast_df = forecast_df[
        (forecast_df["datetime"] > now_hour)
        & (forecast_df["datetime"] <= max_ts)
    ].copy()

    print(f"Fetched {len(forecast_df)} forecast weather rows.")
    return forecast_df


def apply_source_priority(combined: pd.DataFrame) -> pd.DataFrame:
    """
    Resolve duplicate datetimes with time-aware source priority.

    Rule:
    - For past/current timestamps: archive should win over forecast.
    - For future timestamps: forecast should win over archive.
    """
    if combined.empty:
        return combined

    now_hour = utc_now_hour_naive()

    if "weather_source" not in combined.columns:
        combined["weather_source"] = "unknown"

    past_priority = {"unknown": 0, "forecast": 1, "archive": 2}
    future_priority = {"unknown": 0, "archive": 1, "forecast": 2}

    combined = combined.copy()
    combined["source_priority"] = 0

    past_or_current_mask = combined["datetime"] <= now_hour
    future_mask = combined["datetime"] > now_hour

    combined.loc[past_or_current_mask, "source_priority"] = (
        combined.loc[past_or_current_mask, "weather_source"].map(past_priority).fillna(0)
    )
    combined.loc[future_mask, "source_priority"] = (
        combined.loc[future_mask, "weather_source"].map(future_priority).fillna(0)
    )

    combined = combined.sort_values(["datetime", "source_priority"]).drop_duplicates(
        subset=["datetime"],
        keep="last",
    )

    combined = combined.drop(columns=["source_priority"], errors="ignore")
    combined = combined.sort_values("datetime").reset_index(drop=True)
    return combined


def fetch_weather_data() -> pd.DataFrame:
    """
    Fetch weather data by combining:
    - archive data for historical coverage
    - forecast data for short-term future inference support
    """
    existing_df = load_existing_data(RAW_WEATHER_PATH)

    archive_df = fetch_archive_weather(existing_df)
    forecast_df = fetch_forecast_weather()

    frames = []
    if not existing_df.empty:
        frames.append(existing_df)
    if not archive_df.empty:
        frames.append(archive_df)
    if not forecast_df.empty:
        frames.append(forecast_df)

    if not frames:
        print("No weather rows available to save.")
        return existing_df

    combined = pd.concat(frames, ignore_index=True)
    combined = apply_source_priority(combined)

    RAW_WEATHER_PATH.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(RAW_WEATHER_PATH, index=False)

    print("Done.")
    print(f"Saved {len(combined)} total rows to {RAW_WEATHER_PATH}")

    if not combined.empty:
        latest_archive = combined.loc[
            combined["weather_source"] == "archive", "datetime"
        ].max()

        earliest_forecast = combined.loc[
            combined["weather_source"] == "forecast", "datetime"
        ].min()

        print(f"Latest archive datetime: {latest_archive}")
        print(f"Earliest forecast datetime: {earliest_forecast}")

        print("\nLatest rows:")
        print(combined.tail(10))

    return combined


if __name__ == "__main__":
    fetch_weather_data()