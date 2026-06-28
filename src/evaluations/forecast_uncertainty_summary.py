from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

DEFAULT_PREDICTIONS_PATH = PROCESSED_DIR / "rolling_origin_oos_predictions.csv"
OUTPUT_SUMMARY_PATH = PROCESSED_DIR / "rolling_origin_uncertainty_summary.csv"
OUTPUT_RESIDUALS_PATH = PROCESSED_DIR / "rolling_origin_forecast_residuals.csv"

DEFAULT_HORIZONS = [1, 3, 6]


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

    if "datetime" in predictions.columns:
        predictions["datetime"] = pd.to_datetime(
            predictions["datetime"],
            errors="coerce",
        )

    if "target_time" in predictions.columns:
        predictions["target_time"] = pd.to_datetime(
            predictions["target_time"],
            errors="coerce",
        )

    if "fold" not in predictions.columns:
        predictions["fold"] = np.nan

    if "model_name" not in predictions.columns:
        predictions["model_name"] = "unknown"

    if "evaluation_protocol" not in predictions.columns:
        predictions["evaluation_protocol"] = "rolling_origin"

    return predictions


def add_residual_columns(predictions: pd.DataFrame) -> pd.DataFrame:
    residuals = predictions.copy()

    residuals = residuals.dropna(subset=["actual_pm25", "predicted_pm25"]).copy()

    if residuals.empty:
        raise ValueError(
            "No usable prediction rows remain after dropping missing actual/predicted values."
        )

    residuals["residual_actual_minus_predicted"] = (
        residuals["actual_pm25"] - residuals["predicted_pm25"]
    )
    residuals["absolute_error"] = residuals["residual_actual_minus_predicted"].abs()
    residuals["squared_error"] = residuals["residual_actual_minus_predicted"] ** 2

    return residuals


def safe_r2(y_true: pd.Series, y_pred: pd.Series) -> float:
    if y_true.nunique() <= 1:
        return np.nan

    return float(r2_score(y_true, y_pred))


def summarize_errors(group: pd.DataFrame) -> dict[str, Any]:
    y_true = group["actual_pm25"]
    y_pred = group["predicted_pm25"]
    residuals = group["residual_actual_minus_predicted"]
    abs_errors = group["absolute_error"]

    return {
        "n_eval": int(len(group)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "r2": safe_r2(y_true, y_pred),
        "mean_error_bias_actual_minus_predicted": float(np.mean(residuals)),
        "median_error_actual_minus_predicted": float(np.quantile(residuals, 0.50)),
        "median_absolute_error": float(np.quantile(abs_errors, 0.50)),
        "absolute_error_80th_percentile": float(np.quantile(abs_errors, 0.80)),
        "absolute_error_90th_percentile": float(np.quantile(abs_errors, 0.90)),
        "absolute_error_95th_percentile": float(np.quantile(abs_errors, 0.95)),
        "max_absolute_error": float(np.max(abs_errors)),
        "fold_count": int(group["fold"].nunique()) if "fold" in group.columns else np.nan,
    }


def build_summary(residuals: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    filtered = residuals[residuals["horizon_hours"].isin(horizons)].copy()

    if filtered.empty:
        raise ValueError(
            f"No residual rows found for requested horizons {horizons}. "
            f"Available horizons: {sorted(residuals['horizon_hours'].dropna().unique())}"
        )

    group_columns = ["horizon_hours"]

    if "model_name" in filtered.columns:
        group_columns.append("model_name")

    for keys, group in filtered.groupby(group_columns, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)

        row = dict(zip(group_columns, keys))
        row.update(summarize_errors(group))
        row["evaluation_protocol"] = "rolling_origin_oos_predictions"
        row["source_file"] = DEFAULT_PREDICTIONS_PATH.relative_to(BASE_DIR).as_posix()
        row["note"] = (
            "Empirical uncertainty summary from rolling-origin out-of-sample residuals. "
            "These values are descriptive error distributions, not formal probabilistic "
            "prediction intervals."
        )
        rows.append(row)

    summary = pd.DataFrame(rows)
    summary = summary.sort_values(["horizon_hours", "rmse", "mae"]).reset_index(drop=True)

    return summary


def run_uncertainty_summary(
    *,
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
    horizons: list[int] = DEFAULT_HORIZONS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build residual and uncertainty summaries from rolling-origin out-of-sample predictions.

    This script does not:
    - load the final active model
    - create any chronological 80/20 split
    - evaluate a model on rows it may have seen during final retraining

    It only summarizes predictions already produced by rolling-origin evaluation.
    """
    print(f"Loading rolling-origin predictions from: {predictions_path}")

    predictions = load_rolling_origin_predictions(predictions_path)
    predictions = normalize_prediction_columns(predictions)
    residuals = add_residual_columns(predictions)

    residuals = residuals[residuals["horizon_hours"].isin(horizons)].copy()

    if residuals.empty:
        raise ValueError(f"No residual rows found for requested horizons: {horizons}")

    summary = build_summary(residuals, horizons=horizons)

    OUTPUT_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT_SUMMARY_PATH, index=False)
    residuals.to_csv(OUTPUT_RESIDUALS_PATH, index=False)

    print("\nROLLING-ORIGIN FORECAST UNCERTAINTY SUMMARY")
    print(summary.to_string(index=False))

    print(f"\nSaved rolling-origin uncertainty summary to: {OUTPUT_SUMMARY_PATH}")
    print(f"Saved rolling-origin residuals to:           {OUTPUT_RESIDUALS_PATH}")

    return summary, residuals


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize forecast errors using rolling-origin out-of-sample predictions only."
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
        help="Forecast horizons to summarize. Example: --horizons 1 3 6",
    )

    args = parser.parse_args()

    run_uncertainty_summary(
        predictions_path=args.predictions_path,
        horizons=sorted(set(args.horizons)),
    )


if __name__ == "__main__":
    main()
