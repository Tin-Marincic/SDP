from __future__ import annotations

import os
import time
from datetime import datetime, UTC
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv


load_dotenv()

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_PM25_PATH = BASE_DIR / "data" / "raw" / "sarajevo_pm25_hourly.csv"

API_KEY = os.getenv("OPENAQ_API_KEY")
SENSOR_ID = 5077681
BASE_URL = f"https://api.openaq.org/v3/sensors/{SENSOR_ID}/hours"

MAX_RETRIES = 5
REQUEST_DELAY_SECONDS = 1.0
PAGE_LIMIT = 1000


def safe_get(url: str, *, headers: dict, params: dict, timeout: int = 60) -> requests.Response:
    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(url, headers=headers, params=params, timeout=timeout)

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
    if not path.exists():
        return pd.DataFrame()

    df = pd.read_csv(path)
    if "datetime_utc" in df.columns:
        df["datetime_utc"] = pd.to_datetime(df["datetime_utc"], utc=True, errors="coerce")
    return df


def determine_datetime_range(existing_df: pd.DataFrame) -> tuple[str, str]:
    if existing_df.empty or "datetime_utc" not in existing_df.columns:
        start_dt = pd.Timestamp("2022-10-03T20:00:00Z")
    else:
        latest_dt = existing_df["datetime_utc"].max()
        if pd.isna(latest_dt):
            start_dt = pd.Timestamp("2022-10-03T20:00:00Z")
        else:
            start_dt = latest_dt + pd.Timedelta(hours=1)

    end_dt = pd.Timestamp(datetime.now(UTC)).floor("h")

    return start_dt.isoformat().replace("+00:00", "Z"), end_dt.isoformat().replace("+00:00", "Z")


def fetch_pm25_data() -> pd.DataFrame:
    if not API_KEY:
        raise RuntimeError(
            "OPENAQ_API_KEY is not set. Add it to your .env file."
        )

    headers = {"X-API-Key": API_KEY}

    existing_df = load_existing_data(RAW_PM25_PATH)
    datetime_from, datetime_to = determine_datetime_range(existing_df)

    if pd.to_datetime(datetime_from) > pd.to_datetime(datetime_to):
        print("No new PM2.5 datetime range to fetch.")
        return existing_df

    print(f"Fetching PM2.5 data from {datetime_from} to {datetime_to}...")

    all_rows: list[dict] = []
    page = 1

    while True:
        params = {
            "datetime_from": datetime_from,
            "datetime_to": datetime_to,
            "limit": PAGE_LIMIT,
            "page": page,
        }

        print(f"Downloading page {page}...")

        response = safe_get(BASE_URL, headers=headers, params=params, timeout=60)
        data = response.json()
        results = data.get("results", [])

        if not results:
            print("No more results.")
            break

        for item in results:
            all_rows.append(
                {
                    "datetime_utc": item["period"]["datetimeFrom"]["utc"],
                    "datetime_local_raw": item["period"]["datetimeFrom"]["local"],
                    "pm25": item["value"],
                    "coverage": item["coverage"]["percentCoverage"],
                    "completeness": item["coverage"]["percentComplete"],
                }
            )

        print(f"  New rows collected so far: {len(all_rows)}")

        if len(results) < PAGE_LIMIT:
            break

        page += 1
        time.sleep(REQUEST_DELAY_SECONDS)

    new_df = pd.DataFrame(all_rows)

    if new_df.empty:
        print("No new PM2.5 rows found.")
        return existing_df

    new_df["datetime_utc"] = pd.to_datetime(new_df["datetime_utc"], utc=True, errors="coerce")
    new_df = new_df.dropna(subset=["datetime_utc"])

    if existing_df.empty:
        combined = new_df
    else:
        combined = pd.concat([existing_df, new_df], ignore_index=True)

    combined = combined.drop_duplicates(subset=["datetime_utc"], keep="last")
    combined = combined.sort_values("datetime_utc").reset_index(drop=True)

    RAW_PM25_PATH.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(RAW_PM25_PATH, index=False)

    print("\nDone.")
    print(f"Saved {len(combined)} total rows to {RAW_PM25_PATH}")
    print(f"Added {len(new_df)} new rows.")

    return combined


if __name__ == "__main__":
    fetch_pm25_data()