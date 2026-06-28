from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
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
    from src.baselines import PERSISTENCE_MODEL_NAME, PersistenceRegressor
    from src.features import load_processed_dataset, prepare_training_data
except ImportError:
    from baselines import PERSISTENCE_MODEL_NAME, PersistenceRegressor
    from features import load_processed_dataset, prepare_training_data


BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed" / "sarajevo_final_dataset.csv"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

RETRAINING_HISTORY_PATH = LOGS_DIR / "retraining_history.csv"

DEFAULT_ROLLING_SPLITS = 5
DEFAULT_INITIAL_TRAIN_RATIO = 0.60


def get_candidate_models() -> dict[str, Any]:
    models: dict[str, Any] = {
        PERSISTENCE_MODEL_NAME: PersistenceRegressor(),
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


def get_selection_results_path(horizon_hours: int) -> Path:
    return PROCESSED_DIR / f"model_selection_rolling_origin_h{horizon_hours}.csv"


def get_selection_summary_path(horizon_hours: int) -> Path:
    return PROCESSED_DIR / f"model_selection_rolling_origin_summary_h{horizon_hours}.csv"


def to_project_relative_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(BASE_DIR.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _safe_float(value: Any) -> float:
    if pd.isna(value):
        return float("nan")
    return float(value)


def _sort_key(result: dict[str, Any]) -> tuple[float, float, float]:
    rmse = result.get("rmse")
    mae = result.get("mae")
    r2 = result.get("r2")

    rmse_key = float(rmse) if rmse is not None and not pd.isna(rmse) else float("inf")
    mae_key = float(mae) if mae is not None and not pd.isna(mae) else float("inf")
    r2_key = -float(r2) if r2 is not None and not pd.isna(r2) else float("inf")

    return rmse_key, mae_key, r2_key


def calculate_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(mean_squared_error(y_true, y_pred) ** 0.5)

    if pd.Series(y_true).nunique() <= 1:
        r2 = float("nan")
    else:
        r2 = float(r2_score(y_true, y_pred))

    return {"mae": mae, "rmse": rmse, "r2": r2}


def fit_and_evaluate_model(
    *,
    name: str,
    model: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> dict[str, Any]:
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = calculate_metrics(y_test, y_pred)

    return {
        "model_name": name,
        "model": model,
        "mae": metrics["mae"],
        "rmse": metrics["rmse"],
        "r2": metrics["r2"],
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "is_baseline": name == PERSISTENCE_MODEL_NAME,
    }


def choose_best_model(results: list[dict[str, Any]]) -> dict[str, Any]:
    if not results:
        raise ValueError("No model results available for selection.")
    return sorted(results, key=_sort_key)[0]


def get_result_by_name(results: list[dict[str, Any]], model_name: str) -> dict[str, Any] | None:
    for result in results:
        if result["model_name"] == model_name:
            return result
    return None


def _safe_model_slug(model_name: str) -> str:
    return model_name.lower().replace(" ", "_").replace("/", "_").replace("-", "_")


def validate_rolling_origin_settings(
    *,
    n_rows: int,
    n_splits: int,
    initial_train_ratio: float,
) -> None:
    if n_rows < 10:
        raise ValueError(
            f"Not enough usable rows for rolling-origin evaluation: {n_rows}."
        )

    if n_splits < 2:
        raise ValueError("rolling_splits must be at least 2.")

    if not 0.1 <= initial_train_ratio < 0.95:
        raise ValueError("initial_train_ratio must be between 0.10 and 0.95.")

    initial_train_size = int(n_rows * initial_train_ratio)
    remaining_rows = n_rows - initial_train_size

    if initial_train_size < 1:
        raise ValueError("Initial training window is empty. Increase initial_train_ratio.")

    if remaining_rows < n_splits:
        raise ValueError(
            "Not enough remaining rows for the requested number of rolling-origin folds. "
            f"Rows={n_rows}, initial_train_ratio={initial_train_ratio}, "
            f"remaining_rows={remaining_rows}, rolling_splits={n_splits}."
        )


def rolling_origin_splits(
    n_rows: int,
    *,
    n_splits: int,
    initial_train_ratio: float,
) -> list[tuple[int, int, int]]:
    validate_rolling_origin_settings(
        n_rows=n_rows,
        n_splits=n_splits,
        initial_train_ratio=initial_train_ratio,
    )

    initial_train_size = int(n_rows * initial_train_ratio)
    remaining_rows = n_rows - initial_train_size
    fold_size = remaining_rows // n_splits

    splits: list[tuple[int, int, int]] = []

    for fold_idx in range(n_splits):
        train_end = initial_train_size + fold_idx * fold_size

        if fold_idx == n_splits - 1:
            test_end = n_rows
        else:
            test_end = train_end + fold_size

        if train_end <= 0 or test_end <= train_end:
            continue

        splits.append((fold_idx + 1, train_end, test_end))

    if len(splits) != n_splits:
        raise RuntimeError(
            f"Expected {n_splits} rolling-origin folds, but created {len(splits)}."
        )

    return splits


def evaluate_rolling_origin_candidates(
    *,
    featured_df: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    horizon_hours: int,
    target_column: str,
    n_splits: int,
    initial_train_ratio: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    featured_df = featured_df.reset_index(drop=True)
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)

    splits = rolling_origin_splits(
        len(featured_df),
        n_splits=n_splits,
        initial_train_ratio=initial_train_ratio,
    )

    fold_rows: list[dict[str, Any]] = []

    for fold_number, train_end, test_end in splits:
        X_train = X.iloc[:train_end]
        y_train = y.iloc[:train_end]

        X_test = X.iloc[train_end:test_end]
        y_test = y.iloc[train_end:test_end]

        train_start = featured_df.iloc[0]["datetime"]
        train_end_time = featured_df.iloc[train_end - 1]["datetime"]
        test_start = featured_df.iloc[train_end]["datetime"]
        test_end_time = featured_df.iloc[test_end - 1]["datetime"]

        print(
            f"Fold {fold_number}: train={len(X_train)}, test={len(X_test)}, "
            f"test {test_start} -> {test_end_time}"
        )

        for name, model in get_candidate_models().items():
            result = fit_and_evaluate_model(
                name=name,
                model=model,
                X_train=X_train,
                X_test=X_test,
                y_train=y_train,
                y_test=y_test,
            )

            fold_rows.append(
                {
                    "horizon_hours": horizon_hours,
                    "fold": fold_number,
                    "model_name": name,
                    "target_column": target_column,
                    "train_rows": int(len(X_train)),
                    "test_rows": int(len(X_test)),
                    "train_start_datetime": train_start,
                    "train_end_datetime": train_end_time,
                    "test_start_datetime": test_start,
                    "test_end_datetime": test_end_time,
                    "mae": result["mae"],
                    "rmse": result["rmse"],
                    "r2": result["r2"],
                    "is_baseline": name == PERSISTENCE_MODEL_NAME,
                }
            )

    fold_results = pd.DataFrame(fold_rows)

    summary = (
        fold_results.groupby(["horizon_hours", "model_name", "is_baseline"], as_index=False)
        .agg(
            folds=("fold", "count"),
            mae=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            r2=("r2", "mean"),
            r2_std=("r2", "std"),
            n_test=("test_rows", "sum"),
        )
        .sort_values(["rmse", "mae", "r2"], ascending=[True, True, False])
    )

    selection_results: list[dict[str, Any]] = []

    for _, row in summary.iterrows():
        selection_results.append(
            {
                "model_name": row["model_name"],
                "model": None,
                "mae": _safe_float(row["mae"]),
                "rmse": _safe_float(row["rmse"]),
                "r2": _safe_float(row["r2"]),
                "mae_std": _safe_float(row["mae_std"]),
                "rmse_std": _safe_float(row["rmse_std"]),
                "r2_std": _safe_float(row["r2_std"]),
                "folds": int(row["folds"]),
                "n_train": int(len(X)),
                "n_test": int(row["n_test"]),
                "is_baseline": bool(row["is_baseline"]),
            }
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    fold_results.to_csv(get_selection_results_path(horizon_hours), index=False)
    summary.to_csv(get_selection_summary_path(horizon_hours), index=False)

    selection_details = {
        "selection_method": "rolling_origin_expanding_window",
        "rolling_origin_splits": n_splits,
        "initial_train_ratio": initial_train_ratio,
        "usable_feature_rows": int(len(featured_df)),
        "selection_results_path": to_project_relative_path(get_selection_results_path(horizon_hours)),
        "selection_summary_path": to_project_relative_path(get_selection_summary_path(horizon_hours)),
    }

    return selection_results, selection_details


def train_final_model_on_all_rows(
    *,
    selected_model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
) -> Any:
    models = get_candidate_models()

    if selected_model_name not in models:
        raise ValueError(f"Selected model '{selected_model_name}' is not available.")

    final_model = models[selected_model_name]
    final_model.fit(X, y)

    return final_model


def build_persistence_comparison(
    best_result: dict[str, Any],
    all_results: list[dict[str, Any]],
) -> dict[str, Any] | None:
    persistence_result = get_result_by_name(all_results, PERSISTENCE_MODEL_NAME)
    if persistence_result is None:
        return None

    persistence_sort_key = _sort_key(persistence_result)
    selected_sort_key = _sort_key(best_result)

    ml_results = [r for r in all_results if r["model_name"] != PERSISTENCE_MODEL_NAME]
    best_ml_result = choose_best_model(ml_results) if ml_results else None

    return {
        "persistence_model_name": persistence_result["model_name"],
        "persistence_metrics": {
            "mae": persistence_result["mae"],
            "rmse": persistence_result["rmse"],
            "r2": persistence_result["r2"],
        },
        "best_ml_model_name": best_ml_result["model_name"] if best_ml_result is not None else None,
        "best_ml_metrics": (
            {
                "mae": best_ml_result["mae"],
                "rmse": best_ml_result["rmse"],
                "r2": best_ml_result["r2"],
            }
            if best_ml_result is not None
            else None
        ),
        "selected_model_name": best_result["model_name"],
        "selected_model_beats_persistence": selected_sort_key < persistence_sort_key,
        "selected_model_matches_persistence": best_result["model_name"] == PERSISTENCE_MODEL_NAME,
        "delta_selected_minus_persistence": {
            "mae": best_result["mae"] - persistence_result["mae"],
            "rmse": best_result["rmse"] - persistence_result["rmse"],
            "r2": best_result["r2"] - persistence_result["r2"],
        },
    }


def _json_safe_value(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        if np.isnan(value):
            return None
        return float(value)
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


def _json_safe_dict(data: dict[str, Any]) -> dict[str, Any]:
    return {key: _json_safe_value(value) for key, value in data.items()}


def save_model_and_metadata(
    *,
    best_result: dict[str, Any],
    final_model: Any,
    feature_columns: list[str],
    dataset_rows: int,
    usable_feature_rows: int,
    all_results: list[dict[str, Any]],
    horizon_hours: int,
    target_column: str,
    selection_details: dict[str, Any],
) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    saved_at = datetime.now(UTC)
    saved_at_iso = saved_at.isoformat()
    model_slug = _safe_model_slug(best_result["model_name"])

    active_model_path = get_active_model_path(horizon_hours)
    active_metadata_path = get_active_metadata_path(horizon_hours)

    persistence_comparison = build_persistence_comparison(best_result, all_results)

    metadata = {
        "saved_at_utc": saved_at_iso,
        "model_name": best_result["model_name"],
        "model_slug": model_slug,
        "horizon_hours": horizon_hours,
        "active_model_path": to_project_relative_path(active_model_path),
        "active_metadata_path": to_project_relative_path(active_metadata_path),
        "metrics": {
            "mae": _json_safe_value(best_result["mae"]),
            "rmse": _json_safe_value(best_result["rmse"]),
            "r2": _json_safe_value(best_result["r2"]),
        },
        "metric_interpretation": (
            "Metrics are model-selection metrics from expanding-window rolling-origin "
            "evaluation. They are mean metrics across rolling-origin folds. The final "
            "active model is then retrained on all usable rows for deployment."
        ),
        "selection": {
            **_json_safe_dict(selection_details),
            "selection_metric": "lowest RMSE, then lowest MAE, then highest R2",
            "selected_model_name": best_result["model_name"],
            "selected_model_mae": _json_safe_value(best_result["mae"]),
            "selected_model_rmse": _json_safe_value(best_result["rmse"]),
            "selected_model_r2": _json_safe_value(best_result["r2"]),
            "selected_model_mae_std": _json_safe_value(best_result.get("mae_std")),
            "selected_model_rmse_std": _json_safe_value(best_result.get("rmse_std")),
            "selected_model_r2_std": _json_safe_value(best_result.get("r2_std")),
        },
        "final_training_strategy": (
            "After model-family selection by rolling-origin evaluation, the final active "
            "model is trained on all usable feature rows for this horizon."
        ),
        "is_baseline_model": bool(best_result.get("is_baseline", False)),
        "baseline_type": "persistence" if best_result.get("is_baseline", False) else None,
        "dataset_rows": dataset_rows,
        "usable_feature_rows": usable_feature_rows,
        "final_training_rows": usable_feature_rows,
        "rolling_origin_total_test_rows": best_result["n_test"],
        "feature_count": len(feature_columns),
        "feature_columns": feature_columns,
        "target": target_column,
        "task": f"{horizon_hours}-hour PM2.5 prediction",
        "candidate_models": [
            {
                "model_name": r["model_name"],
                "mae": _json_safe_value(r["mae"]),
                "rmse": _json_safe_value(r["rmse"]),
                "r2": _json_safe_value(r["r2"]),
                "mae_std": _json_safe_value(r.get("mae_std")),
                "rmse_std": _json_safe_value(r.get("rmse_std")),
                "r2_std": _json_safe_value(r.get("r2_std")),
                "folds": _json_safe_value(r.get("folds")),
                "is_baseline": bool(r.get("is_baseline", False)),
            }
            for r in sorted(all_results, key=_sort_key)
        ],
        "persistence_comparison": persistence_comparison,
    }

    dump(final_model, active_model_path)

    with open(active_metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def append_retraining_history(
    *,
    all_results: list[dict[str, Any]],
    best_result: dict[str, Any],
    horizon_hours: int,
    selection_method: str,
) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(UTC).isoformat()
    rows = []

    for result in all_results:
        rows.append(
            {
                "retrained_at_utc": timestamp,
                "horizon_hours": horizon_hours,
                "selection_method": selection_method,
                "model_name": result["model_name"],
                "mae": result["mae"],
                "rmse": result["rmse"],
                "r2": result["r2"],
                "mae_std": result.get("mae_std"),
                "rmse_std": result.get("rmse_std"),
                "r2_std": result.get("r2_std"),
                "final_training_rows": result["n_train"],
                "rolling_origin_total_test_rows": result["n_test"],
                "is_baseline": bool(result.get("is_baseline", False)),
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


def train_and_select_best_model(
    *,
    horizon_hours: int = 1,
    rolling_splits: int = DEFAULT_ROLLING_SPLITS,
    initial_train_ratio: float = DEFAULT_INITIAL_TRAIN_RATIO,
) -> dict[str, Any]:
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

    if "pm25" in feature_columns:
        print("Current PM2.5 is included as a model feature.")
    else:
        print("Warning: current PM2.5 is NOT included as a model feature.")

    if not XGBOOST_AVAILABLE:
        print("\nNote: xgboost is not installed, so XGBoost will be skipped.")
        print("Install it with: pip install xgboost")

    print("\nSelecting model with rolling-origin evaluation only...")
    print(f"Rolling folds: {rolling_splits}")
    print(f"Initial train ratio: {initial_train_ratio}")

    selection_results, selection_details = evaluate_rolling_origin_candidates(
        featured_df=featured_df,
        X=X,
        y=y,
        horizon_hours=horizon_hours,
        target_column=target_column,
        n_splits=rolling_splits,
        initial_train_ratio=initial_train_ratio,
    )

    best_result = choose_best_model(selection_results)
    persistence_result = get_result_by_name(selection_results, PERSISTENCE_MODEL_NAME)
    ml_results = [r for r in selection_results if r["model_name"] != PERSISTENCE_MODEL_NAME]
    best_ml_result = choose_best_model(ml_results) if ml_results else None

    print("\nCandidate model selection results:")
    for result in sorted(selection_results, key=_sort_key):
        std_text = ""
        if result.get("rmse_std") is not None and not pd.isna(result.get("rmse_std")):
            std_text = f" ± {result['rmse_std']:.4f}"
        print(
            f"{result['model_name']:<24} "
            f"MAE={result['mae']:.4f} "
            f"RMSE={result['rmse']:.4f}{std_text} "
            f"R2={result['r2']:.4f}"
        )

    print("\nSelected best model family:")
    print(f"Model: {best_result['model_name']}")
    print(f"Selection MAE:   {best_result['mae']:.4f}")
    print(f"Selection RMSE:  {best_result['rmse']:.4f}")
    print(f"Selection R2:    {best_result['r2']:.4f}")

    if persistence_result is not None:
        print("\nPersistence baseline comparison:")
        print(f"Baseline RMSE: {persistence_result['rmse']:.4f}")
        print(f"Baseline MAE:  {persistence_result['mae']:.4f}")
        print(f"Baseline R2:   {persistence_result['r2']:.4f}")

        rmse_delta = best_result["rmse"] - persistence_result["rmse"]
        mae_delta = best_result["mae"] - persistence_result["mae"]
        r2_delta = best_result["r2"] - persistence_result["r2"]

        print(f"Selected minus baseline RMSE: {rmse_delta:+.4f}")
        print(f"Selected minus baseline MAE:  {mae_delta:+.4f}")
        print(f"Selected minus baseline R2:   {r2_delta:+.4f}")

    if best_ml_result is not None:
        print("\nBest ML-only model family:")
        print(f"Model: {best_ml_result['model_name']}")
        print(f"MAE:   {best_ml_result['mae']:.4f}")
        print(f"RMSE:  {best_ml_result['rmse']:.4f}")
        print(f"R2:    {best_ml_result['r2']:.4f}")

    print("\nTraining final active model on all usable feature rows...")
    final_model = train_final_model_on_all_rows(
        selected_model_name=best_result["model_name"],
        X=X,
        y=y,
    )
    best_result["model"] = final_model
    best_result["n_train"] = int(len(X))
    best_result["n_test"] = int(best_result["n_test"])

    print("\nSaving model and metadata...")
    save_model_and_metadata(
        best_result=best_result,
        final_model=final_model,
        feature_columns=feature_columns,
        dataset_rows=len(raw_df),
        usable_feature_rows=len(featured_df),
        all_results=selection_results,
        horizon_hours=horizon_hours,
        target_column=target_column,
        selection_details=selection_details,
    )

    print("Updating retraining history...")
    append_retraining_history(
        all_results=selection_results,
        best_result=best_result,
        horizon_hours=horizon_hours,
        selection_method=selection_details["selection_method"],
    )

    print("\nDone.")
    print(f"Saved active model to: {get_active_model_path(horizon_hours)}")
    print(f"Saved active metadata to: {get_active_metadata_path(horizon_hours)}")
    print(f"Updated history: {RETRAINING_HISTORY_PATH}")

    return best_result


def train_multiple_horizons(
    horizons: list[int],
    *,
    rolling_splits: int,
    initial_train_ratio: float,
) -> dict[int, dict[str, Any]]:
    results_by_horizon: dict[int, dict[str, Any]] = {}

    unique_horizons = sorted(set(horizons))

    for i, horizon_hours in enumerate(unique_horizons, start=1):
        print("\n" + "=" * 60)
        print(f"TRAINING HORIZON {horizon_hours}h ({i}/{len(unique_horizons)})")
        print("=" * 60)

        best_result = train_and_select_best_model(
            horizon_hours=horizon_hours,
            rolling_splits=rolling_splits,
            initial_train_ratio=initial_train_ratio,
        )
        results_by_horizon[horizon_hours] = best_result

    print("\n" + "=" * 60)
    print("FINAL ACTIVE MODELS")
    print("=" * 60)

    for horizon_hours in sorted(results_by_horizon):
        best = results_by_horizon[horizon_hours]
        baseline_label = " [baseline]" if best.get("is_baseline", False) else ""
        print(
            f"{horizon_hours}h -> {best['model_name']}{baseline_label} "
            f"(rolling-origin RMSE={best['rmse']:.4f}, "
            f"MAE={best['mae']:.4f}, R2={best['r2']:.4f})"
        )

    return results_by_horizon


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Sarajevo PM2.5 forecasting model(s) using rolling-origin model selection."
    )
    parser.add_argument(
        "--horizon-hours",
        type=int,
        default=None,
        help="Single forecast horizon in hours. Example: 1, 3, 6",
    )
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=None,
        help="One or more forecast horizons. Example: --horizons 1 3 6",
    )
    parser.add_argument(
        "--rolling-splits",
        type=int,
        default=DEFAULT_ROLLING_SPLITS,
        help="Number of rolling-origin folds.",
    )
    parser.add_argument(
        "--initial-train-ratio",
        type=float,
        default=DEFAULT_INITIAL_TRAIN_RATIO,
        help="Initial training-window ratio for rolling-origin evaluation.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.horizons:
        train_multiple_horizons(
            args.horizons,
            rolling_splits=args.rolling_splits,
            initial_train_ratio=args.initial_train_ratio,
        )
    elif args.horizon_hours is not None:
        train_and_select_best_model(
            horizon_hours=args.horizon_hours,
            rolling_splits=args.rolling_splits,
            initial_train_ratio=args.initial_train_ratio,
        )
    else:
        train_multiple_horizons(
            [1, 3, 6],
            rolling_splits=args.rolling_splits,
            initial_train_ratio=args.initial_train_ratio,
        )