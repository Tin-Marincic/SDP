from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
)

from src.features import load_processed_dataset, prepare_training_data
from src.train_model import get_candidate_models

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = BASE_DIR / "data" / "processed" / "sarajevo_final_dataset.csv"
MODELS_DIR = BASE_DIR / "models"

OUTPUT_PREDICTIONS_PATH = (
    BASE_DIR / "data" / "processed" / "rolling_origin_oos_predictions.csv"
)
OUTPUT_WARNING_PATH = (
    BASE_DIR / "data" / "processed" / "rolling_origin_threshold_warning_metrics.csv"
)
OUTPUT_UNCERTAINTY_PATH = (
    BASE_DIR / "data" / "processed" / "rolling_origin_uncertainty_summary.csv"
)

HORIZONS = [1, 3, 6]
N_SPLITS = 5
INITIAL_TRAIN_RATIO = 0.60
THRESHOLDS = [35.0]


def rolling_origin_splits(
    n_rows: int,
    *,
    n_splits: int = N_SPLITS,
    initial_train_ratio: float = INITIAL_TRAIN_RATIO,
) -> list[tuple[int, int, int]]:
    initial_train_size = int(n_rows * initial_train_ratio)
    remaining_rows = n_rows - initial_train_size
    fold_size = remaining_rows // n_splits

    splits = []

    for fold_idx in range(n_splits):
        train_end = initial_train_size + fold_idx * fold_size

        if fold_idx == n_splits - 1:
            test_end = n_rows
        else:
            test_end = train_end + fold_size

        if train_end <= 0 or test_end <= train_end:
            continue

        splits.append((fold_idx + 1, train_end, test_end))

    return splits


def load_selected_model_name(horizon_hours: int) -> str:
    metadata_path = MODELS_DIR / f"model_metadata_h{horizon_hours}.json"

    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing metadata file: {metadata_path}")

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    model_name = metadata.get("model_name")

    if not model_name:
        raise ValueError(f"Could not find model_name in {metadata_path}")

    return str(model_name)


def get_fresh_model(model_name: str) -> Any:
    models = get_candidate_models()

    if model_name not in models:
        available = ", ".join(models.keys())
        raise ValueError(
            f"Selected model '{model_name}' is not available. "
            f"Available models: {available}"
        )

    return models[model_name]


def calculate_regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(mean_squared_error(y_true, y_pred) ** 0.5)

    if pd.Series(y_true).nunique() <= 1:
        r2 = np.nan
    else:
        r2 = float(r2_score(y_true, y_pred))

    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
    }


def calculate_warning_metrics(
    *,
    horizon_hours: int,
    model_name: str,
    df: pd.DataFrame,
    threshold: float,
) -> dict:
    actual_warning = (df["actual_pm25"] >= threshold).astype(int)
    predicted_warning = (df["predicted_pm25"] >= threshold).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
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
        "horizon_hours": horizon_hours,
        "model_name": model_name,
        "threshold_pm25": threshold,
        "n_eval": int(len(df)),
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
        "evaluation_method": "rolling_origin_out_of_sample",
        "note": (
            "Leakage-safe threshold-warning metrics from rolling-origin "
            "out-of-sample fold predictions. The final all-data active model "
            "is not used for evaluation."
        ),
    }


def calculate_uncertainty_summary(
    *,
    horizon_hours: int,
    model_name: str,
    df: pd.DataFrame,
) -> dict:
    residuals = df["actual_pm25"] - df["predicted_pm25"]
    abs_errors = residuals.abs()

    regression = calculate_regression_metrics(
        df["actual_pm25"],
        df["predicted_pm25"].to_numpy(),
    )

    return {
        "horizon_hours": horizon_hours,
        "model_name": model_name,
        "n_eval": int(len(df)),
        "mae": regression["mae"],
        "rmse": regression["rmse"],
        "r2": regression["r2"],
        "mean_error_bias_actual_minus_predicted": float(residuals.mean()),
        "median_absolute_error": float(abs_errors.quantile(0.50)),
        "absolute_error_80th_percentile": float(abs_errors.quantile(0.80)),
        "absolute_error_90th_percentile": float(abs_errors.quantile(0.90)),
        "absolute_error_95th_percentile": float(abs_errors.quantile(0.95)),
        "max_absolute_error": float(abs_errors.max()),
        "evaluation_method": "rolling_origin_out_of_sample",
        "note": (
            "Empirical uncertainty summary from rolling-origin out-of-sample "
            "fold residuals. These are descriptive error intervals, not formal "
            "probabilistic prediction intervals."
        ),
    }


def main() -> None:
    print("Loading processed dataset...")
    raw_df = load_processed_dataset(DATA_PATH)
    print(f"Loaded {len(raw_df)} processed rows.")

    all_prediction_rows = []
    warning_rows = []
    uncertainty_rows = []

    for horizon in HORIZONS:
        print("\n" + "=" * 70)
        print(f"ROLLING-ORIGIN OUT-OF-SAMPLE METRICS: {horizon}h horizon")
        print("=" * 70)

        selected_model_name = load_selected_model_name(horizon)
        print(f"Selected model family from metadata: {selected_model_name}")

        featured_df, X, y, feature_columns, target_column = prepare_training_data(
            raw_df,
            horizon_hours=horizon,
        )

        featured_df = featured_df.reset_index(drop=True)
        X = X.reset_index(drop=True)
        y = y.reset_index(drop=True)

        splits = rolling_origin_splits(len(featured_df))

        print(f"Usable rows: {len(featured_df)}")
        print(f"Feature count: {len(feature_columns)}")
        print(f"Rolling folds: {len(splits)}")

        horizon_prediction_rows = []

        for fold_number, train_end, test_end in splits:
            X_train = X.iloc[:train_end]
            y_train = y.iloc[:train_end]

            X_test = X.iloc[train_end:test_end]
            y_test = y.iloc[train_end:test_end].reset_index(drop=True)

            test_featured = featured_df.iloc[train_end:test_end].reset_index(drop=True)

            model = get_fresh_model(selected_model_name)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            fold_metrics = calculate_regression_metrics(y_test, y_pred)

            print(
                f"Fold {fold_number}: train={len(X_train)}, test={len(X_test)}, "
                f"RMSE={fold_metrics['rmse']:.4f}, MAE={fold_metrics['mae']:.4f}"
            )

            fold_df = pd.DataFrame(
                {
                    "horizon_hours": horizon,
                    "fold": fold_number,
                    "model_name": selected_model_name,
                    "datetime": test_featured["datetime"],
                    "target_time": test_featured["datetime"]
                    + pd.to_timedelta(horizon, unit="h"),
                    "actual_pm25": y_test,
                    "predicted_pm25": y_pred,
                    "target_column": target_column,
                    "train_rows": len(X_train),
                    "test_rows": len(X_test),
                    "evaluation_method": "rolling_origin_out_of_sample",
                }
            )

            fold_df["residual_actual_minus_predicted"] = (
                fold_df["actual_pm25"] - fold_df["predicted_pm25"]
            )
            fold_df["absolute_error"] = fold_df[
                "residual_actual_minus_predicted"
            ].abs()
            fold_df["squared_error"] = (
                fold_df["residual_actual_minus_predicted"] ** 2
            )

            horizon_prediction_rows.append(fold_df)
            all_prediction_rows.append(fold_df)

        horizon_predictions = pd.concat(horizon_prediction_rows, ignore_index=True)

        for threshold in THRESHOLDS:
            warning_rows.append(
                calculate_warning_metrics(
                    horizon_hours=horizon,
                    model_name=selected_model_name,
                    df=horizon_predictions,
                    threshold=threshold,
                )
            )

        uncertainty_rows.append(
            calculate_uncertainty_summary(
                horizon_hours=horizon,
                model_name=selected_model_name,
                df=horizon_predictions,
            )
        )

    predictions = pd.concat(all_prediction_rows, ignore_index=True)
    warning_metrics = pd.DataFrame(warning_rows)
    uncertainty_summary = pd.DataFrame(uncertainty_rows)

    OUTPUT_PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(OUTPUT_PREDICTIONS_PATH, index=False)
    warning_metrics.to_csv(OUTPUT_WARNING_PATH, index=False)
    uncertainty_summary.to_csv(OUTPUT_UNCERTAINTY_PATH, index=False)

    print("\n" + "=" * 70)
    print("ROLLING-ORIGIN THRESHOLD WARNING METRICS")
    print("=" * 70)
    print(warning_metrics.to_string(index=False))

    print("\n" + "=" * 70)
    print("ROLLING-ORIGIN UNCERTAINTY SUMMARY")
    print("=" * 70)
    print(uncertainty_summary.to_string(index=False))

    print(f"\nSaved OOS predictions to:      {OUTPUT_PREDICTIONS_PATH}")
    print(f"Saved warning metrics to:      {OUTPUT_WARNING_PATH}")
    print(f"Saved uncertainty summary to:  {OUTPUT_UNCERTAINTY_PATH}")


if __name__ == "__main__":
    main()
