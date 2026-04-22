from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from joblib import dump
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from xgboost import XGBRegressor

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBRegressor = None
    XGBOOST_AVAILABLE = False

try:
    from src.features import (
        load_processed_dataset,
        prepare_training_data,
        time_based_train_test_split,
    )
except ImportError:
    from features import (
        load_processed_dataset,
        prepare_training_data,
        time_based_train_test_split,
    )


BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed" / "sarajevo_final_dataset.csv"
MODELS_DIR = BASE_DIR / "models"
ARCHIVE_DIR = MODELS_DIR / "archive"
LOGS_DIR = BASE_DIR / "logs"

LEGACY_MODEL_PATH = MODELS_DIR / "current_model.pkl"
LEGACY_METADATA_PATH = MODELS_DIR / "model_metadata.json"
RETRAINING_HISTORY_PATH = LOGS_DIR / "retraining_history.csv"


def get_candidate_models() -> dict[str, Any]:
    models: dict[str, Any] = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            random_state=42,
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=200,
            max_depth=15,
            random_state=42,
            n_jobs=-1,
        ),
    }

    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
        )

    return models


def get_active_model_path(horizon_hours: int) -> Path:
    return MODELS_DIR / f"current_model_h{horizon_hours}.pkl"


def get_active_metadata_path(horizon_hours: int) -> Path:
    return MODELS_DIR / f"model_metadata_h{horizon_hours}.json"


def to_project_relative_path(path: Path) -> str:
    """
    Store paths relative to the project root instead of absolute machine-specific paths.
    """
    try:
        return path.resolve().relative_to(BASE_DIR.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def evaluate_model(
    name: str,
    model: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> dict[str, Any]:
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(mean_squared_error(y_test, y_pred) ** 0.5)
    r2 = float(r2_score(y_test, y_pred))

    return {
        "model_name": name,
        "model": model,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }


def choose_best_model(results: list[dict[str, Any]]) -> dict[str, Any]:
    if not results:
        raise ValueError("No model results available for selection.")
    return sorted(results, key=lambda x: (x["rmse"], x["mae"], -x["r2"]))[0]


def _safe_model_slug(model_name: str) -> str:
    return (
        model_name.lower()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("-", "_")
    )


def save_model_and_metadata(
    *,
    best_result: dict[str, Any],
    feature_columns: list[str],
    dataset_rows: int,
    all_results: list[dict[str, Any]],
    horizon_hours: int,
    target_column: str,
) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

    saved_at = datetime.now(UTC)
    saved_at_iso = saved_at.isoformat()
    timestamp_slug = saved_at.strftime("%Y%m%dT%H%M%SZ")
    model_slug = _safe_model_slug(best_result["model_name"])

    active_model_path = get_active_model_path(horizon_hours)
    active_metadata_path = get_active_metadata_path(horizon_hours)

    archive_model_path = ARCHIVE_DIR / f"{timestamp_slug}_{model_slug}_h{horizon_hours}.pkl"
    archive_metadata_path = ARCHIVE_DIR / f"{timestamp_slug}_{model_slug}_h{horizon_hours}.json"

    metadata = {
        "saved_at_utc": saved_at_iso,
        "model_name": best_result["model_name"],
        "model_slug": model_slug,
        "horizon_hours": horizon_hours,
        "archive_model_path": to_project_relative_path(archive_model_path),
        "archive_metadata_path": to_project_relative_path(archive_metadata_path),
        "active_model_path": to_project_relative_path(active_model_path),
        "active_metadata_path": to_project_relative_path(active_metadata_path),
        "metrics": {
            "mae": best_result["mae"],
            "rmse": best_result["rmse"],
            "r2": best_result["r2"],
        },
        "dataset_rows": dataset_rows,
        "train_rows": best_result["n_train"],
        "test_rows": best_result["n_test"],
        "feature_count": len(feature_columns),
        "feature_columns": feature_columns,
        "target": target_column,
        "task": f"{horizon_hours}-hour PM2.5 prediction",
        "candidate_models": [
            {
                "model_name": r["model_name"],
                "mae": r["mae"],
                "rmse": r["rmse"],
                "r2": r["r2"],
            }
            for r in all_results
        ],
    }

    dump(best_result["model"], active_model_path)
    with open(active_metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    dump(best_result["model"], archive_model_path)
    with open(archive_metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    if horizon_hours == 1:
        dump(best_result["model"], LEGACY_MODEL_PATH)
        with open(LEGACY_METADATA_PATH, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)


def append_retraining_history(
    *,
    all_results: list[dict[str, Any]],
    best_result: dict[str, Any],
    horizon_hours: int,
) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(UTC).isoformat()
    rows = []

    for result in all_results:
        rows.append(
            {
                "retrained_at_utc": timestamp,
                "horizon_hours": horizon_hours,
                "model_name": result["model_name"],
                "mae": result["mae"],
                "rmse": result["rmse"],
                "r2": result["r2"],
                "train_rows": result["n_train"],
                "test_rows": result["n_test"],
                "selected_as_active": result["model_name"] == best_result["model_name"],
            }
        )

    new_history = pd.DataFrame(rows)

    if RETRAINING_HISTORY_PATH.exists():
        existing = pd.read_csv(RETRAINING_HISTORY_PATH)
        combined = pd.concat([existing, new_history], ignore_index=True)
    else:
        combined = new_history

    combined.to_csv(RETRAINING_HISTORY_PATH, index=False)


def train_and_select_best_model(*, horizon_hours: int = 1) -> dict[str, Any]:
    print("Loading processed dataset...")
    raw_df = load_processed_dataset(PROCESSED_DATA_PATH)
    print(f"Loaded {len(raw_df)} rows from {PROCESSED_DATA_PATH}")

    print(f"Building features for {horizon_hours}-hour horizon...")
    featured_df, X, y, feature_columns, target_column = prepare_training_data(
        raw_df,
        horizon_hours=horizon_hours,
    )

    print(f"Feature-engineered dataset has {len(featured_df)} usable rows")
    print(f"Using {len(feature_columns)} feature columns")
    print(f"Target column: {target_column}")

    print("Creating time-based train/test split...")
    X_train, X_test, y_train, y_test = time_based_train_test_split(X, y, train_ratio=0.8)
    print(f"Train rows: {len(X_train)}")
    print(f"Test rows: {len(X_test)}")

    if not XGBOOST_AVAILABLE:
        print("\nNote: xgboost is not installed, so XGBoost will be skipped.")
        print("Install it with: pip install xgboost")

    models = get_candidate_models()
    results: list[dict[str, Any]] = []

    print("\nTraining candidate models...")
    for name, model in models.items():
        result = evaluate_model(name, model, X_train, X_test, y_train, y_test)
        results.append(result)

        print(f"\n=== {name} ===")
        print(f"MAE:  {result['mae']:.4f}")
        print(f"RMSE: {result['rmse']:.4f}")
        print(f"R2:   {result['r2']:.4f}")

    best_result = choose_best_model(results)

    print("\nSelected best model:")
    print(f"Model: {best_result['model_name']}")
    print(f"MAE:   {best_result['mae']:.4f}")
    print(f"RMSE:  {best_result['rmse']:.4f}")
    print(f"R2:    {best_result['r2']:.4f}")

    print("\nSaving model and metadata...")
    save_model_and_metadata(
        best_result=best_result,
        feature_columns=feature_columns,
        dataset_rows=len(raw_df),
        all_results=results,
        horizon_hours=horizon_hours,
        target_column=target_column,
    )

    print("Updating retraining history...")
    append_retraining_history(
        all_results=results,
        best_result=best_result,
        horizon_hours=horizon_hours,
    )

    print("\nDone.")
    print(f"Saved active model to: {get_active_model_path(horizon_hours)}")
    print(f"Saved active metadata to: {get_active_metadata_path(horizon_hours)}")
    print(f"Saved archive models in: {ARCHIVE_DIR}")
    print(f"Updated history: {RETRAINING_HISTORY_PATH}")

    return best_result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PM2.5 forecasting model.")
    parser.add_argument(
        "--horizon-hours",
        type=int,
        default=1,
        help="Forecast horizon in hours. Example: 1, 3, 6",
    )
    args = parser.parse_args()

    train_and_select_best_model(horizon_hours=args.horizon_hours)