from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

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
MODELS_DIR = BASE_DIR / "models"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

OUTPUT_FOLD_PATH = PROCESSED_DIR / "rolling_origin_baseline_comparison_all_folds.csv"
OUTPUT_SUMMARY_PATH = PROCESSED_DIR / "rolling_origin_baseline_comparison.csv"

DEFAULT_HORIZONS = [1, 3, 6]


def calculate_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float | int]:
    """
    Calculate regression metrics after dropping rows where actual or predicted is missing.
    """
    temp = pd.DataFrame({"actual": y_true, "predicted": y_pred}).dropna()

    if temp.empty:
        return {
            "n_eval": 0,
            "mae": np.nan,
            "rmse": np.nan,
            "r2": np.nan,
        }

    mae = mean_absolute_error(temp["actual"], temp["predicted"])
    rmse = mean_squared_error(temp["actual"], temp["predicted"]) ** 0.5

    if temp["actual"].nunique() <= 1:
        r2 = np.nan
    else:
        r2 = r2_score(temp["actual"], temp["predicted"])

    return {
        "n_eval": int(len(temp)),
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2) if not pd.isna(r2) else np.nan,
    }


def load_active_model_metadata(horizon_hours: int) -> dict[str, Any]:
    """
    Load metadata for the active deployed model.

    Important:
    This script does not evaluate the active final model on a held-out 80/20 split.
    Active model metrics are copied only if the metadata itself says they were produced
    by rolling-origin selection.
    """
    metadata_path = MODELS_DIR / f"model_metadata_h{horizon_hours}.json"

    if not metadata_path.exists():
        return {}

    with open(metadata_path, "r", encoding="utf-8") as f:
        return json.load(f)


def add_fold_result(
    rows: list[dict[str, Any]],
    *,
    horizon_hours: int,
    fold: int,
    method: str,
    y_true: pd.Series,
    y_pred: pd.Series,
    train_rows: int,
    test_rows: int,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    note: str,
    rolling_splits: int,
    initial_train_ratio: float,
) -> None:
    metrics = calculate_metrics(y_true, y_pred)

    rows.append(
        {
            "horizon_hours": horizon_hours,
            "fold": fold,
            "method": method,
            "n_eval": metrics["n_eval"],
            "mae": metrics["mae"],
            "rmse": metrics["rmse"],
            "r2": metrics["r2"],
            "train_rows": train_rows,
            "test_rows": test_rows,
            "test_start": test_start,
            "test_end": test_end,
            "evaluation_protocol": "rolling_origin",
            "rolling_splits": rolling_splits,
            "initial_train_ratio": initial_train_ratio,
            "note": note,
        }
    )


def summarize_fold_results(fold_results: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate rolling-origin fold-level baseline results.
    """
    if fold_results.empty:
        raise RuntimeError("No rolling-origin baseline results were produced.")

    summary = (
        fold_results.groupby(["horizon_hours", "method"], as_index=False)
        .agg(
            n_eval_total=("n_eval", "sum"),
            mae=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            r2=("r2", "mean"),
            r2_std=("r2", "std"),
            fold_count=("fold", "nunique"),
            mean_train_rows=("train_rows", "mean"),
            mean_test_rows=("test_rows", "mean"),
            evaluation_protocol=("evaluation_protocol", "first"),
            rolling_splits=("rolling_splits", "first"),
            initial_train_ratio=("initial_train_ratio", "first"),
            note=("note", "first"),
        )
        .sort_values(["horizon_hours", "rmse", "mae"], ascending=[True, True, True])
        .reset_index(drop=True)
    )

    return summary


def add_active_model_metadata_rows(
    summary: pd.DataFrame,
    *,
    horizons: list[int],
    rolling_splits: int,
    initial_train_ratio: float,
) -> pd.DataFrame:
    """
    Append active ML model metrics from model metadata only when those metrics
    were produced by rolling-origin model selection.

    This avoids reintroducing single-split holdout evaluation while still making
    the baseline table easy to compare with the selected active model.
    """
    rows: list[dict[str, Any]] = []

    for horizon in horizons:
        metadata = load_active_model_metadata(horizon)

        if not metadata:
            continue

        selection = metadata.get("selection", {})
        metrics = metadata.get("metrics", {})
        model_name = metadata.get("model_name", "unknown")

        selection_method = selection.get("selection_method", "")

        if not selection_method.startswith("rolling_origin"):
            print(
                f"WARNING: skipping active model metadata for {horizon}h because "
                f"selection_method='{selection_method}' is not a rolling-origin method."
            )
            continue

        rows.append(
            {
                "horizon_hours": horizon,
                "method": f"Active ML model: {model_name}",
                "n_eval_total": np.nan,
                "mae": metrics.get("mae"),
                "mae_std": selection.get("selected_model_mae_std"),
                "rmse": metrics.get("rmse"),
                "rmse_std": selection.get("selected_model_rmse_std"),
                "r2": metrics.get("r2"),
                "r2_std": selection.get("selected_model_r2_std"),
                "fold_count": selection.get("rolling_origin_splits", rolling_splits),
                "mean_train_rows": np.nan,
                "mean_test_rows": np.nan,
                "evaluation_protocol": "rolling_origin",
                "rolling_splits": selection.get("rolling_origin_splits", rolling_splits),
                "initial_train_ratio": selection.get(
                    "initial_train_ratio",
                    initial_train_ratio,
                ),
                "note": (
                    "Selected active model metrics copied from rolling-origin "
                    "training metadata; no single-split holdout evaluation used."
                ),
            }
        )

    if not rows:
        return summary

    active_summary = pd.DataFrame(rows)
    combined = pd.concat([summary, active_summary], ignore_index=True)
    combined = combined.sort_values(
        ["horizon_hours", "rmse", "mae"],
        ascending=[True, True, True],
    ).reset_index(drop=True)

    return combined


def run_baseline_comparison(
    horizons: list[int],
    *,
    rolling_splits: int = DEFAULT_ROLLING_SPLITS,
    initial_train_ratio: float = DEFAULT_INITIAL_TRAIN_RATIO,
    include_active_model: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluate simple baselines using rolling-origin evaluation only.

    No chronological 80/20 holdout split is used in this script.

    Baselines:
    - Persistence current PM2.5
    - Seasonal naive same target hour yesterday
    - Rolling mean previous 3h, 6h, and 24h if available
    """
    if rolling_splits < 2:
        raise ValueError("rolling_splits must be at least 2.")

    if not 0.1 <= initial_train_ratio < 1.0:
        raise ValueError("initial_train_ratio must be between 0.1 and 1.0, excluding 1.0.")

    print("Loading processed dataset...")
    raw_df = load_processed_dataset(DATA_PATH)
    raw_df["datetime"] = pd.to_datetime(raw_df["datetime"], errors="coerce")
    raw_df = raw_df.dropna(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)

    pm25_by_datetime = raw_df.set_index("datetime")["pm25"]

    rows: list[dict[str, Any]] = []

    for horizon in horizons:
        print("\n" + "=" * 60)
        print(f"ROLLING-ORIGIN BASELINE COMPARISON: {horizon}h horizon")
        print("=" * 60)

        featured_df, X, y, feature_columns, target_column = prepare_training_data(
            raw_df,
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

        print(f"Usable rows:         {len(featured_df)}")
        print(f"Total features:      {len(feature_columns)}")
        print(f"Target:              {target_column}")
        print(f"Rolling folds:       {len(splits)}")
        print(f"Initial train ratio: {initial_train_ratio}")

        for fold, train_end, test_end in splits:
            test_featured = featured_df.iloc[train_end:test_end].copy().reset_index(drop=True)
            X_test = X.iloc[train_end:test_end].copy().reset_index(drop=True)
            y_test = y.iloc[train_end:test_end].copy().reset_index(drop=True)

            test_start = test_featured["datetime"].iloc[0]
            test_end_time = test_featured["datetime"].iloc[-1]

            print(
                f"\nFold {fold}: train={train_end}, test={len(X_test)}, "
                f"test {test_start} -> {test_end_time}"
            )

            # Baseline 1: persistence = current PM2.5 at prediction time.
            add_fold_result(
                rows,
                horizon_hours=horizon,
                fold=fold,
                method="Persistence current PM2.5",
                y_true=y_test,
                y_pred=X_test["pm25"],
                train_rows=train_end,
                test_rows=len(X_test),
                test_start=test_start,
                test_end=test_end_time,
                note="Predicts target PM2.5 using current PM2.5 at time t.",
                rolling_splits=rolling_splits,
                initial_train_ratio=initial_train_ratio,
            )

            # Baseline 2: same-hour-yesterday relative to target time.
            # Target time = feature datetime + horizon.
            # Seasonal naive = PM2.5 at target_time - 24h.
            target_times = test_featured["datetime"] + pd.to_timedelta(horizon, unit="h")
            seasonal_times = target_times - pd.Timedelta(hours=24)
            seasonal_pred = seasonal_times.map(pm25_by_datetime)

            add_fold_result(
                rows,
                horizon_hours=horizon,
                fold=fold,
                method="Seasonal naive same hour yesterday",
                y_true=y_test,
                y_pred=seasonal_pred,
                train_rows=train_end,
                test_rows=len(X_test),
                test_start=test_start,
                test_end=test_end_time,
                note=(
                    "Predicts target PM2.5 using PM2.5 from the same target hour "
                    "on the previous day."
                ),
                rolling_splits=rolling_splits,
                initial_train_ratio=initial_train_ratio,
            )

            # Baseline 3-5: rolling means from feature matrix.
            for window in [3, 6, 24]:
                col = f"pm25_roll{window}"

                if col not in X_test.columns:
                    continue

                add_fold_result(
                    rows,
                    horizon_hours=horizon,
                    fold=fold,
                    method=f"Rolling mean previous {window}h",
                    y_true=y_test,
                    y_pred=X_test[col],
                    train_rows=train_end,
                    test_rows=len(X_test),
                    test_start=test_start,
                    test_end=test_end_time,
                    note=f"Predicts target PM2.5 using the previous {window}-hour rolling mean.",
                    rolling_splits=rolling_splits,
                    initial_train_ratio=initial_train_ratio,
                )

    fold_results = pd.DataFrame(rows)
    summary = summarize_fold_results(fold_results)

    if include_active_model:
        summary = add_active_model_metadata_rows(
            summary,
            horizons=horizons,
            rolling_splits=rolling_splits,
            initial_train_ratio=initial_train_ratio,
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    fold_results.to_csv(OUTPUT_FOLD_PATH, index=False)
    summary.to_csv(OUTPUT_SUMMARY_PATH, index=False)

    print("\n" + "=" * 60)
    print("ROLLING-ORIGIN BASELINE COMPARISON SUMMARY")
    print("=" * 60)
    print(summary.to_string(index=False))

    print(f"\nSaved fold-level baseline comparison to: {OUTPUT_FOLD_PATH}")
    print(f"Saved baseline summary to:              {OUTPUT_SUMMARY_PATH}")

    return fold_results, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Sarajevo PM2.5 baselines using rolling-origin evaluation only."
        )
    )

    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=DEFAULT_HORIZONS,
        help="Forecast horizons to evaluate. Example: --horizons 1 3 6",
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

    parser.add_argument(
        "--no-active-model",
        action="store_true",
        help="Do not append active ML model metrics from rolling-origin metadata.",
    )

    args = parser.parse_args()

    run_baseline_comparison(
        horizons=sorted(set(args.horizons)),
        rolling_splits=args.rolling_splits,
        initial_train_ratio=args.initial_train_ratio,
        include_active_model=not args.no_active_model,
    )
