from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from src.features import load_processed_dataset, prepare_training_data
    from src.train_model import (
        DEFAULT_INITIAL_TRAIN_RATIO,
        DEFAULT_ROLLING_SPLITS,
        rolling_origin_splits,
    )
except ImportError:
    from features import load_processed_dataset, prepare_training_data
    from train_model import (
        DEFAULT_INITIAL_TRAIN_RATIO,
        DEFAULT_ROLLING_SPLITS,
        rolling_origin_splits,
    )


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = BASE_DIR / "data" / "processed" / "sarajevo_final_dataset.csv"

OUTPUT_DATASET_DIAGNOSTICS = BASE_DIR / "data" / "processed" / "dataset_diagnostics.csv"
OUTPUT_HORIZON_SUMMARY = BASE_DIR / "data" / "processed" / "horizon_row_summary.csv"
OUTPUT_ROLLING_FOLD_SUMMARY = BASE_DIR / "data" / "processed" / "rolling_origin_fold_summary.csv"

DEFAULT_HORIZONS = [1, 3, 6]


def calculate_dataset_diagnostics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize the final processed dataset before horizon-specific feature engineering.

    This table describes the merged/cleaned processed dataset and its hourly
    continuity. It does not perform any train/test split.
    """
    df = df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    df = df.dropna(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)

    start = df["datetime"].min()
    end = df["datetime"].max()

    full_range = pd.date_range(start=start, end=end, freq="h")
    observed_datetimes = set(df["datetime"])
    missing_hours = sum(ts not in observed_datetimes for ts in full_range)

    diffs = df["datetime"].diff()
    gaps = diffs[diffs > pd.Timedelta(hours=1)]
    largest_gap_hours = (
        gaps.max().total_seconds() / 3600.0 if not gaps.empty else 0.0
    )

    duplicate_timestamps = int(df["datetime"].duplicated().sum())

    diagnostics: dict[str, Any] = {
        "processed_rows": len(df),
        "start_datetime": start,
        "end_datetime": end,
        "expected_hourly_rows_if_continuous": len(full_range),
        "missing_hours_in_continuous_timeline": int(missing_hours),
        "gaps_longer_than_1_hour": int(len(gaps)),
        "largest_gap_hours": float(largest_gap_hours),
        "duplicate_timestamps": duplicate_timestamps,
        "missing_values_total": int(df.isna().sum().sum()),
        "pm25_mean": float(df["pm25"].mean()),
        "pm25_median": float(df["pm25"].median()),
        "pm25_min": float(df["pm25"].min()),
        "pm25_max": float(df["pm25"].max()),
        "pm25_std": float(df["pm25"].std()),
    }

    return pd.DataFrame(
        [{"metric": key, "value": value} for key, value in diagnostics.items()]
    )


def calculate_horizon_summary(
    df: pd.DataFrame,
    *,
    horizons: list[int],
    rolling_splits: int,
    initial_train_ratio: float,
) -> pd.DataFrame:
    """
    Summarize horizon-specific usable feature rows and rolling-origin setup.

    This replaces the old 80/20 train/test row summary.
    """
    rows: list[dict[str, Any]] = []

    for horizon in horizons:
        featured_df, X, y, feature_columns, target_column = prepare_training_data(
            df,
            horizon_hours=horizon,
        )

        splits = rolling_origin_splits(
            len(X),
            n_splits=rolling_splits,
            initial_train_ratio=initial_train_ratio,
        )

        if not splits:
            raise RuntimeError(
                f"No rolling-origin folds were created for horizon {horizon}h. "
                "Check dataset length, rolling_splits, and initial_train_ratio."
            )

        first_fold, first_train_end, first_test_end = splits[0]
        last_fold, last_train_end, last_test_end = splits[-1]

        first_test_df = featured_df.iloc[first_train_end:first_test_end]
        last_test_df = featured_df.iloc[last_train_end:last_test_end]

        rows.append(
            {
                "horizon_hours": horizon,
                "target_column": target_column,
                "feature_count": len(feature_columns),
                "usable_feature_rows": len(featured_df),
                "evaluation_protocol": "rolling_origin_expanding_window",
                "rolling_splits": len(splits),
                "initial_train_ratio": initial_train_ratio,
                "first_fold_train_rows": first_train_end,
                "first_fold_test_rows": first_test_end - first_train_end,
                "first_fold_test_start_datetime": first_test_df["datetime"].min(),
                "first_fold_test_end_datetime": first_test_df["datetime"].max(),
                "last_fold_train_rows": last_train_end,
                "last_fold_test_rows": last_test_end - last_train_end,
                "last_fold_test_start_datetime": last_test_df["datetime"].min(),
                "last_fold_test_end_datetime": last_test_df["datetime"].max(),
                "feature_start_datetime": featured_df["datetime"].min(),
                "feature_end_datetime": featured_df["datetime"].max(),
            }
        )

    return pd.DataFrame(rows)


def calculate_rolling_fold_summary(
    df: pd.DataFrame,
    *,
    horizons: list[int],
    rolling_splits: int,
    initial_train_ratio: float,
) -> pd.DataFrame:
    """
    Produce one row per horizon and rolling-origin fold.

    This is useful for the paper/methodology section because it shows the exact
    chronological train/test windows used by all rolling-origin experiments.
    """
    rows: list[dict[str, Any]] = []

    for horizon in horizons:
        featured_df, X, y, feature_columns, target_column = prepare_training_data(
            df,
            horizon_hours=horizon,
        )

        splits = rolling_origin_splits(
            len(X),
            n_splits=rolling_splits,
            initial_train_ratio=initial_train_ratio,
        )

        if not splits:
            raise RuntimeError(
                f"No rolling-origin folds were created for horizon {horizon}h. "
                "Check dataset length, rolling_splits, and initial_train_ratio."
            )

        for fold, train_end, test_end in splits:
            train_df = featured_df.iloc[:train_end]
            test_df = featured_df.iloc[train_end:test_end]

            rows.append(
                {
                    "horizon_hours": horizon,
                    "fold": fold,
                    "target_column": target_column,
                    "feature_count": len(feature_columns),
                    "usable_feature_rows": len(featured_df),
                    "train_rows": train_end,
                    "test_rows": test_end - train_end,
                    "train_start_datetime": train_df["datetime"].min(),
                    "train_end_datetime": train_df["datetime"].max(),
                    "test_start_datetime": test_df["datetime"].min(),
                    "test_end_datetime": test_df["datetime"].max(),
                    "evaluation_protocol": "rolling_origin_expanding_window",
                    "rolling_splits": rolling_splits,
                    "initial_train_ratio": initial_train_ratio,
                }
            )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate dataset and horizon diagnostics using rolling-origin "
            "evaluation metadata only."
        )
    )

    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=DEFAULT_HORIZONS,
        help="Forecast horizons to summarize. Example: --horizons 1 3 6",
    )

    parser.add_argument(
        "--rolling-splits",
        type=int,
        default=DEFAULT_ROLLING_SPLITS,
        help=f"Number of rolling-origin folds. Default: {DEFAULT_ROLLING_SPLITS}",
    )

    parser.add_argument(
        "--initial-train-ratio",
        type=float,
        default=DEFAULT_INITIAL_TRAIN_RATIO,
        help=(
            "Initial chronological training ratio before rolling folds. "
            f"Default: {DEFAULT_INITIAL_TRAIN_RATIO}"
        ),
    )

    args = parser.parse_args()

    if args.rolling_splits < 2:
        raise ValueError("--rolling-splits must be at least 2.")

    if not 0.1 <= args.initial_train_ratio < 1.0:
        raise ValueError("--initial-train-ratio must be between 0.1 and 1.0, excluding 1.0.")

    horizons = sorted(set(args.horizons))

    print("Loading processed dataset...")
    df = load_processed_dataset(DATA_PATH)
    print(f"Loaded {len(df)} processed rows.")

    diagnostics = calculate_dataset_diagnostics(df)
    horizon_summary = calculate_horizon_summary(
        df,
        horizons=horizons,
        rolling_splits=args.rolling_splits,
        initial_train_ratio=args.initial_train_ratio,
    )
    rolling_fold_summary = calculate_rolling_fold_summary(
        df,
        horizons=horizons,
        rolling_splits=args.rolling_splits,
        initial_train_ratio=args.initial_train_ratio,
    )

    OUTPUT_DATASET_DIAGNOSTICS.parent.mkdir(parents=True, exist_ok=True)

    diagnostics.to_csv(OUTPUT_DATASET_DIAGNOSTICS, index=False)
    horizon_summary.to_csv(OUTPUT_HORIZON_SUMMARY, index=False)
    rolling_fold_summary.to_csv(OUTPUT_ROLLING_FOLD_SUMMARY, index=False)

    print("\nDATASET DIAGNOSTICS")
    print(diagnostics.to_string(index=False))

    print("\nHORIZON ROW SUMMARY")
    print(horizon_summary.to_string(index=False))

    print("\nROLLING-ORIGIN FOLD SUMMARY")
    print(rolling_fold_summary.to_string(index=False))

    print(f"\nSaved dataset diagnostics to:       {OUTPUT_DATASET_DIAGNOSTICS}")
    print(f"Saved horizon summary to:           {OUTPUT_HORIZON_SUMMARY}")
    print(f"Saved rolling-origin fold summary to: {OUTPUT_ROLLING_FOLD_SUMMARY}")


if __name__ == "__main__":
    main()