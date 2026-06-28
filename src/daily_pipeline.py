from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
RETRAINING_HISTORY_PATH = BASE_DIR / "logs" / "retraining_history.csv"

DEFAULT_HORIZONS = [1, 3, 6]
DEFAULT_ROLLING_SPLITS = 5
DEFAULT_INITIAL_TRAIN_RATIO = 0.60
DEFAULT_WARNING_THRESHOLDS = [35.0]
DEFAULT_HIGH_PM25_THRESHOLD = 35.0
DEFAULT_FEATURE_IMPORTANCE_TOP_N = 10


def run_module(module_name: str, extra_args: list[str] | None = None) -> None:
    cmd = [sys.executable, "-m", module_name]

    if extra_args:
        cmd.extend(extra_args)

    args_text = f" {' '.join(extra_args)}" if extra_args else ""
    print(f"\n--- Running {module_name}{args_text} ---")

    result = subprocess.run(
        cmd,
        cwd=str(BASE_DIR),
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(f"{module_name} failed with exit code {result.returncode}")


def should_retrain_today(weekly_day: int) -> bool:
    return datetime.now().weekday() == weekly_day


def already_retrained_today(horizons: list[int]) -> bool:
    if not RETRAINING_HISTORY_PATH.exists():
        return False

    try:
        history = pd.read_csv(RETRAINING_HISTORY_PATH)
    except Exception:
        return False

    if history.empty or "retrained_at_utc" not in history.columns:
        return False

    retrained = pd.to_datetime(
        history["retrained_at_utc"],
        utc=True,
        errors="coerce",
        format="mixed",
    )
    retrained = retrained.dropna()

    if retrained.empty:
        return False

    history = history.loc[retrained.index].copy()
    history["retrained_at_utc"] = retrained

    local_tz = datetime.now().astimezone().tzinfo
    today_local = datetime.now().astimezone().date()
    history["retrained_local_date"] = history["retrained_at_utc"].dt.tz_convert(local_tz).dt.date

    if "horizon_hours" not in history.columns:
        return 1 in horizons and (history["retrained_local_date"] == today_local).any()

    today_rows = history[history["retrained_local_date"] == today_local].copy()

    if today_rows.empty:
        return False

    retrained_horizons_today = set(
        pd.to_numeric(today_rows["horizon_hours"], errors="coerce")
        .dropna()
        .astype(int)
        .tolist()
    )

    return set(horizons).issubset(retrained_horizons_today)


def build_horizon_args(horizons: list[int]) -> list[str]:
    return ["--horizons", *[str(h) for h in horizons]]


def build_rolling_args(rolling_splits: int, initial_train_ratio: float) -> list[str]:
    return [
        "--rolling-splits",
        str(rolling_splits),
        "--initial-train-ratio",
        str(initial_train_ratio),
    ]


def run_evaluation_reports(
    *,
    horizons: list[int],
    rolling_splits: int,
    initial_train_ratio: float,
    warning_thresholds: list[float],
    high_pm25_threshold: float,
    feature_importance_top_n: int,
) -> None:
    horizon_args = build_horizon_args(horizons)
    rolling_args = build_rolling_args(rolling_splits, initial_train_ratio)

    run_module(
        "src.evaluations.dataset_diagnostics",
        [*horizon_args, *rolling_args],
    )

    run_module(
        "src.evaluations.baseline_comparison",
        [*horizon_args, *rolling_args],
    )

    run_module(
        "src.evaluations.compare_feature_sets",
        [*horizon_args, *rolling_args],
    )

    run_module("src.evaluations.rolling_origin_oos_metrics")

    run_module(
        "src.evaluations.forecast_uncertainty_summary",
        horizon_args,
    )

    run_module(
        "src.evaluations.threshold_warning_metrics",
        [
            *horizon_args,
            "--thresholds",
            *[str(t) for t in warning_thresholds],
        ],
    )

    run_module(
        "src.evaluations.monthly_seasonal_error_analysis",
        [
            "--high-pm25-threshold",
            str(high_pm25_threshold),
        ],
    )

    run_module(
        "src.evaluations.export_feature_importance",
        [
            *horizon_args,
            "--top-n",
            str(feature_importance_top_n),
        ],
    )

    run_module("src.visualization.generate_eda_figures")


def run_tests() -> None:
    run_module("pytest", ["-q"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Sarajevo PM2.5 forecasting pipeline."
    )

    parser.add_argument(
        "--full-refresh",
        action="store_true",
        help=(
            "Run a full final regeneration: fetch data, merge, evaluate pending forecasts, "
            "retrain models, refresh all reports, regenerate EDA figures, log forecasts, and run tests."
        ),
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
        help="Day of week for scheduled retraining: Monday=0 ... Sunday=6.",
    )

    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=DEFAULT_HORIZONS,
        help="Forecast horizons to train and log. Example: --horizons 1 3 6",
    )

    parser.add_argument(
        "--rolling-splits",
        type=int,
        default=DEFAULT_ROLLING_SPLITS,
        help=f"Number of rolling-origin folds. Default: {DEFAULT_ROLLING_SPLITS}.",
    )

    parser.add_argument(
        "--initial-train-ratio",
        type=float,
        default=DEFAULT_INITIAL_TRAIN_RATIO,
        help=f"Initial training-window ratio for rolling-origin evaluation. Default: {DEFAULT_INITIAL_TRAIN_RATIO}.",
    )

    parser.add_argument(
        "--refresh-reports",
        action="store_true",
        help="Regenerate all model evaluation reports, feature importance files, and EDA figures.",
    )

    parser.add_argument(
        "--warning-thresholds",
        nargs="+",
        type=float,
        default=DEFAULT_WARNING_THRESHOLDS,
        help="PM2.5 thresholds for warning metrics. Example: --warning-thresholds 35 55",
    )

    parser.add_argument(
        "--high-pm25-threshold",
        type=float,
        default=DEFAULT_HIGH_PM25_THRESHOLD,
        help=f"PM2.5 threshold for high-pollution error analysis. Default: {DEFAULT_HIGH_PM25_THRESHOLD}.",
    )

    parser.add_argument(
        "--feature-importance-top-n",
        type=int,
        default=DEFAULT_FEATURE_IMPORTANCE_TOP_N,
        help=f"Number of top features to export per horizon. Default: {DEFAULT_FEATURE_IMPORTANCE_TOP_N}.",
    )

    parser.add_argument(
        "--run-tests",
        action="store_true",
        help="Run the project test suite after the pipeline finishes.",
    )

    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="Skip tests even when --full-refresh is used.",
    )

    args = parser.parse_args()

    if args.full_refresh:
        if args.skip_retrain:
            raise ValueError("--full-refresh cannot be combined with --skip-retrain.")
        args.force_retrain = True
        args.refresh_reports = True
        if not args.skip_tests:
            args.run_tests = True

    horizons = sorted(set(args.horizons))
    warning_thresholds = sorted(set(args.warning_thresholds))

    if args.rolling_splits < 2:
        raise ValueError("--rolling-splits must be at least 2.")

    if not 0.1 <= args.initial_train_ratio < 1.0:
        raise ValueError("--initial-train-ratio must be between 0.1 and 1.0, excluding 1.0.")

    if args.skip_retrain and args.force_retrain:
        raise ValueError("Use either --skip-retrain or --force-retrain, not both.")

    if args.feature_importance_top_n < 1:
        raise ValueError("--feature-importance-top-n must be at least 1.")

    print("===================================")
    print("Sarajevo PM2.5 Pipeline Start")
    print("===================================")
    print(f"Horizons: {horizons}")
    print(f"Rolling-origin folds: {args.rolling_splits}")
    print(f"Initial train ratio: {args.initial_train_ratio}")
    print(f"Full refresh: {args.full_refresh}")
    print(f"Refresh reports: {args.refresh_reports}")
    print(f"Run tests: {args.run_tests}")

    run_module("src.fetch_pm25")
    run_module("src.fetch_weather")
    run_module("src.merge_clean")
    run_module("src.evaluate_predictions")

    if args.full_refresh:
        run_module("src.features")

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
                "\nToday matches the weekly retraining schedule, "
                "but all requested horizons were already retrained today. Skipping retraining."
            )
        else:
            retrain = True
            print(
                "\nToday matches the weekly retraining schedule and not all requested horizons "
                "have been retrained today."
            )
    else:
        retrain = False
        print("\nToday does not match the weekly retraining schedule.")

    if retrain:
        run_module(
            "src.train_model",
            [
                *build_horizon_args(horizons),
                *build_rolling_args(args.rolling_splits, args.initial_train_ratio),
            ],
        )

    if args.refresh_reports:
        run_evaluation_reports(
            horizons=horizons,
            rolling_splits=args.rolling_splits,
            initial_train_ratio=args.initial_train_ratio,
            warning_thresholds=warning_thresholds,
            high_pm25_threshold=args.high_pm25_threshold,
            feature_importance_top_n=args.feature_importance_top_n,
        )

    run_module("src.predict_and_log", build_horizon_args(horizons))
    run_module("src.evaluate_predictions")
    run_module("src.evaluations.prediction_history_summary")

    if args.run_tests:
        run_tests()

    print("\n===================================")
    print("Sarajevo PM2.5 Pipeline Done")
    print("===================================")


if __name__ == "__main__":
    main()