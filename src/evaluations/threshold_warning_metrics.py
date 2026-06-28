from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

DEFAULT_PREDICTIONS_PATH = PROCESSED_DIR / "rolling_origin_oos_predictions.csv"
OUTPUT_PATH = PROCESSED_DIR / "rolling_origin_threshold_warning_metrics.csv"

DEFAULT_HORIZONS = [1, 3, 6]
DEFAULT_THRESHOLDS = [35.0]

ACTUAL_COLUMN_CANDIDATES = [
    "actual_pm25",
    "actual",
    "y_true",
    "target_pm25",
]

PREDICTED_COLUMN_CANDIDATES = [
    "predicted_pm25",
    "predicted",
    "y_pred",
    "prediction",
]


def find_first_existing_column(df: pd.DataFrame, candidates: list[str], label: str) -> str:
    for column in candidates:
        if column in df.columns:
            return column

    raise ValueError(
        f"Could not find a {label} column. Tried: {candidates}. "
        f"Available columns are: {list(df.columns)}"
    )


def load_rolling_origin_predictions(predictions_path: Path) -> pd.DataFrame:
    if not predictions_path.exists():
        raise FileNotFoundError(
            f"Missing rolling-origin prediction file: {predictions_path}\n\n"
            "Generate it first with:\n"
            "python -m src.evaluations.rolling_origin_oos_metrics\n"
        )

    predictions = pd.read_csv(predictions_path)

    if predictions.empty:
        raise ValueError(f"Prediction file is empty: {predictions_path}")

    if "horizon_hours" not in predictions.columns:
        raise ValueError(
            f"Prediction file must contain a 'horizon_hours' column: {predictions_path}"
        )

    return predictions


def normalize_prediction_columns(predictions: pd.DataFrame) -> pd.DataFrame:
    predictions = predictions.copy()

    actual_col = find_first_existing_column(
        predictions,
        ACTUAL_COLUMN_CANDIDATES,
        label="ground-truth actual PM2.5",
    )
    predicted_col = find_first_existing_column(
        predictions,
        PREDICTED_COLUMN_CANDIDATES,
        label="predicted PM2.5",
    )

    if actual_col != "actual_pm25":
        predictions["actual_pm25"] = predictions[actual_col]

    if predicted_col != "predicted_pm25":
        predictions["predicted_pm25"] = predictions[predicted_col]

    predictions["actual_pm25"] = pd.to_numeric(
        predictions["actual_pm25"],
        errors="coerce",
    )
    predictions["predicted_pm25"] = pd.to_numeric(
        predictions["predicted_pm25"],
        errors="coerce",
    )

    if "model_name" not in predictions.columns:
        predictions["model_name"] = "unknown"

    if "fold" not in predictions.columns:
        predictions["fold"] = np.nan

    if "datetime" in predictions.columns:
        predictions["datetime"] = pd.to_datetime(predictions["datetime"], errors="coerce")

    if "target_time" in predictions.columns:
        predictions["target_time"] = pd.to_datetime(
            predictions["target_time"],
            errors="coerce",
        )

    predictions = predictions.dropna(subset=["actual_pm25", "predicted_pm25"]).copy()

    if predictions.empty:
        raise ValueError(
            "No usable rows remain after dropping missing actual/predicted PM2.5 values."
        )

    return predictions


def calculate_warning_metrics(
    *,
    y_true: pd.Series,
    y_pred: pd.Series,
    threshold: float,
) -> dict[str, Any]:
    actual_warning = (y_true >= threshold).astype(int)
    predicted_warning = (y_pred >= threshold).astype(int)

    precision, recall, f1, _support = precision_recall_fscore_support(
        actual_warning,
        predicted_warning,
        average="binary",
        zero_division=0,
    )

    accuracy = accuracy_score(actual_warning, predicted_warning)

    tn, fp, fn, tp = confusion_matrix(
        actual_warning,
        predicted_warning,
        labels=[0, 1],
    ).ravel()

    return {
        "threshold_pm25": float(threshold),
        "n_eval": int(len(y_true)),
        "actual_warning_count": int(actual_warning.sum()),
        "predicted_warning_count": int(predicted_warning.sum()),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def build_threshold_metrics(
    predictions: pd.DataFrame,
    *,
    horizons: list[int],
    thresholds: list[float],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    filtered = predictions[predictions["horizon_hours"].isin(horizons)].copy()

    if filtered.empty:
        raise ValueError(
            f"No prediction rows found for requested horizons {horizons}. "
            f"Available horizons: {sorted(predictions['horizon_hours'].dropna().unique())}"
        )

    group_columns = ["horizon_hours", "model_name"]

    for (horizon, model_name), group in filtered.groupby(group_columns, dropna=False):
        for threshold in thresholds:
            metrics = calculate_warning_metrics(
                y_true=group["actual_pm25"],
                y_pred=group["predicted_pm25"],
                threshold=threshold,
            )

            rows.append(
                {
                    "horizon_hours": int(horizon),
                    "model_name": model_name,
                    **metrics,
                    "fold_count": int(group["fold"].nunique()),
                    "evaluation_method": "rolling_origin_out_of_sample",
                    "source_file": DEFAULT_PREDICTIONS_PATH.relative_to(BASE_DIR).as_posix(),
                    "note": (
                        "Leakage-safe threshold-warning metrics from rolling-origin "
                        "out-of-sample fold predictions. The final all-data active "
                        "model is not used for evaluation. Threshold is used for "
                        "technical decision-support evaluation, not as an official "
                        "hourly health standard."
                    ),
                }
            )

    results = pd.DataFrame(rows)
    results = results.sort_values(
        ["horizon_hours", "threshold_pm25", "model_name"],
        ascending=[True, True, True],
    ).reset_index(drop=True)

    return results


def run_threshold_warning_metrics(
    *,
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
    horizons: list[int] = DEFAULT_HORIZONS,
    thresholds: list[float] = DEFAULT_THRESHOLDS,
) -> pd.DataFrame:
    """
    Calculate threshold-warning metrics from rolling-origin out-of-sample predictions.

    This script does not load final active model binaries and does not create
    a single chronological split. It only evaluates already-generated
    rolling-origin prediction rows.
    """
    print(f"Loading rolling-origin predictions from: {predictions_path}")

    predictions = load_rolling_origin_predictions(predictions_path)
    predictions = normalize_prediction_columns(predictions)

    results = build_threshold_metrics(
        predictions,
        horizons=horizons,
        thresholds=thresholds,
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_PATH, index=False)

    print("\nROLLING-ORIGIN THRESHOLD WARNING METRICS")
    print(results.to_string(index=False))

    print(f"\nSaved rolling-origin threshold warning metrics to: {OUTPUT_PATH}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Calculate threshold-warning metrics using rolling-origin "
            "out-of-sample predictions only."
        )
    )

    parser.add_argument(
        "--predictions-path",
        type=Path,
        default=DEFAULT_PREDICTIONS_PATH,
        help=(
            "Path to rolling-origin out-of-sample predictions. "
            f"Default: {DEFAULT_PREDICTIONS_PATH}"
        ),
    )

    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=DEFAULT_HORIZONS,
        help="Forecast horizons to evaluate. Example: --horizons 1 3 6",
    )

    parser.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=DEFAULT_THRESHOLDS,
        help="PM2.5 thresholds to evaluate. Example: --thresholds 35 55",
    )

    args = parser.parse_args()

    run_threshold_warning_metrics(
        predictions_path=args.predictions_path,
        horizons=sorted(set(args.horizons)),
        thresholds=sorted(set(args.thresholds)),
    )


if __name__ == "__main__":
    main()
