from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = BASE_DIR / "src"
RETRAINING_HISTORY_PATH = BASE_DIR / "logs" / "retraining_history.csv"
DEFAULT_HORIZONS = [1, 3, 6]


def run_script(script_name: str, extra_args: list[str] | None = None) -> None:
    """
    Run a Python script from the src directory using the current Python interpreter.
    """
    script_path = SRC_DIR / script_name
    if not script_path.exists():
        raise FileNotFoundError(f"Required script not found: {script_path}")

    cmd = [sys.executable, str(script_path)]
    if extra_args:
        cmd.extend(extra_args)

    print(f"\n--- Running {script_name}{' ' + ' '.join(extra_args) if extra_args else ''} ---")
    result = subprocess.run(
        cmd,
        cwd=str(BASE_DIR),
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(f"{script_name} failed with exit code {result.returncode}")


def should_retrain_today(weekly_day: int) -> bool:
    """
    Decide whether retraining should happen today.

    weekly_day:
        Monday = 0, Tuesday = 1, ..., Sunday = 6
    """
    return datetime.now().weekday() == weekly_day


def already_retrained_today(horizons: list[int]) -> bool:
    """
    Return True only if all requested horizons were retrained today.

    This is important for the multi-horizon setup:
    if only one horizon was retrained earlier today, we should not skip
    retraining the others.
    """
    if not RETRAINING_HISTORY_PATH.exists():
        return False

    try:
        history = pd.read_csv(RETRAINING_HISTORY_PATH)
    except Exception:
        return False

    if history.empty or "retrained_at_utc" not in history.columns:
        return False

    retrained = pd.to_datetime(history["retrained_at_utc"], utc=True, errors="coerce")
    retrained = retrained.dropna()

    if retrained.empty:
        return False

    history = history.loc[retrained.index].copy()
    history["retrained_at_utc"] = retrained

    local_tz = datetime.now().astimezone().tzinfo
    today_local = datetime.now().astimezone().date()
    history["retrained_local_date"] = history["retrained_at_utc"].dt.tz_convert(local_tz).dt.date

    if "horizon_hours" not in history.columns:
        # Backward compatibility with old single-horizon logs
        return 1 in horizons and (history["retrained_local_date"] == today_local).any()

    today_rows = history[history["retrained_local_date"] == today_local].copy()
    if today_rows.empty:
        return False

    retrained_horizons_today = set(
        pd.to_numeric(today_rows["horizon_hours"], errors="coerce").dropna().astype(int).tolist()
    )

    return set(horizons).issubset(retrained_horizons_today)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Sarajevo PM2.5 daily pipeline."
    )
    parser.add_argument(
        "--force-retrain",
        action="store_true",
        help="Force model retraining regardless of weekly schedule.",
    )
    parser.add_argument(
        "--skip-retrain",
        action="store_true",
        help="Skip retraining even if today matches the retraining day.",
    )
    parser.add_argument(
        "--weekly-day",
        type=int,
        default=0,
        help="Day of week for retraining: Monday=0 ... Sunday=6 (default: 0).",
    )
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=DEFAULT_HORIZONS,
        help="Forecast horizons to train/log. Example: --horizons 1 3 6",
    )
    args = parser.parse_args()

    horizons = sorted(set(args.horizons))

    print("===================================")
    print("Sarajevo PM2.5 Daily Pipeline Start")
    print("===================================")
    print(f"Horizons: {horizons}")

    # 1. Update raw PM2.5 data
    run_script("fetch_pm25.py")

    # 2. Update raw weather data
    run_script("fetch_weather.py")

    # 3. Merge and clean into processed dataset
    run_script("merge_clean.py")

    # 4. Evaluate pending predictions if actual values now exist
    run_script("evaluate_predictions.py")

    # 5. Retrain weekly (or force it manually), but only once per day for all requested horizons
    retrain = False

    if args.force_retrain:
        retrain = True
        print("\nRetraining forced manually.")
    elif args.skip_retrain:
        retrain = False
        print("\nRetraining skipped manually.")
    elif should_retrain_today(args.weekly_day):
        if already_retrained_today(horizons):
            retrain = False
            print(
                "\nToday matches weekly retraining schedule, "
                "but all requested horizons were already retrained today. Skipping retraining."
            )
        else:
            retrain = True
            print(
                "\nToday matches weekly retraining schedule and not all requested horizons "
                "have been retrained today."
            )
    else:
        retrain = False
        print("\nToday does not match weekly retraining schedule.")

    if retrain:
        for horizon in horizons:
            run_script("train_model.py", ["--horizon-hours", str(horizon)])

    # 6. Generate and log fresh forecasts for all requested horizons
    run_script("predict_and_log.py", ["--horizons", *[str(h) for h in horizons]])

    print("\n===================================")
    print("Sarajevo PM2.5 Daily Pipeline Done")
    print("===================================")


if __name__ == "__main__":
    main()