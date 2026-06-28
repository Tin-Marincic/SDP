from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from src.features import load_processed_dataset, prepare_training_data
    from src.train_model import PersistenceRegressor, get_candidate_models
except ImportError:
    from features import load_processed_dataset, prepare_training_data
    from train_model import PersistenceRegressor, get_candidate_models


BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed" / "sarajevo_final_dataset.csv"

OUTPUT_SUMMARY_PATH = BASE_DIR / "data" / "processed" / "retraining_backtest_summary.csv"
OUTPUT_CYCLES_PATH = BASE_DIR / "data" / "processed" / "retraining_backtest_cycles.csv"
OUTPUT_BEST_PER_HORIZON_PATH = BASE_DIR / "data" / "processed" / "retraining_backtest_best_per_horizon.csv"

WEATHER_COLUMNS = {
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "precipitation",
}

WEATHER_DERIVED_COLUMNS = {
    "wind_dir_sin",
    "wind_dir_cos",
}

PM_ONLY_EXCLUDED_COLUMNS = WEATHER_COLUMNS | WEATHER_DERIVED_COLUMNS


def get_feature_subset(X: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    if feature_set == "pm_only":
        selected_columns = [col for col in X.columns if col not in PM_ONLY_EXCLUDED_COLUMNS]
    elif feature_set == "pm_plus_weather":
        selected_columns = list(X.columns)
    else:
        raise ValueError(f"Unsupported feature_set: {feature_set}")

    return X[selected_columns].copy()


def compute_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "r2": float(r2_score(y_true, y_pred)),
    }


def make_fresh_model(model: Any) -> Any:
    """
    Return a fresh unfitted model instance.

    sklearn.clone works for sklearn estimators, but the custom
    PersistenceRegressor in this project does not implement get_params(),
    so we handle it explicitly.
    """
    if isinstance(model, PersistenceRegressor):
        return PersistenceRegressor()

    try:
        return clone(model)
    except Exception:
        return copy.deepcopy(model)


def backtest_static_vs_retrained(
    *,
    X: pd.DataFrame,
    y: pd.Series,
    model: Any,
    retrain_every_rows: int,
    initial_train_ratio: float,
) -> tuple[dict[str, float], dict[str, float], list[dict[str, Any]], int, int]:
    total_rows = len(X)
    initial_train_rows = int(total_rows * initial_train_ratio)

    if initial_train_rows <= 0 or initial_train_rows >= total_rows:
        raise ValueError(
            f"Invalid initial_train_ratio={initial_train_ratio} for total_rows={total_rows}."
        )

    X_initial = X.iloc[:initial_train_rows].copy()
    y_initial = y.iloc[:initial_train_rows].copy()

    static_model = make_fresh_model(model)
    static_model.fit(X_initial, y_initial)

    static_preds_all = []
    retrained_preds_all = []
    y_true_all = []
    cycle_rows: list[dict[str, Any]] = []

    cycle_number = 0

    for start_idx in range(initial_train_rows, total_rows, retrain_every_rows):
        end_idx = min(start_idx + retrain_every_rows, total_rows)

        X_eval = X.iloc[start_idx:end_idx].copy()
        y_eval = y.iloc[start_idx:end_idx].copy()

        if X_eval.empty:
            continue

        cycle_number += 1

        static_preds = static_model.predict(X_eval)

        retrained_model = make_fresh_model(model)
        retrained_model.fit(X.iloc[:start_idx], y.iloc[:start_idx])
        retrained_preds = retrained_model.predict(X_eval)

        static_metrics = compute_metrics(y_eval, static_preds)
        retrained_metrics = compute_metrics(y_eval, retrained_preds)

        static_preds_all.extend(pd.Series(static_preds).tolist())
        retrained_preds_all.extend(pd.Series(retrained_preds).tolist())
        y_true_all.extend(y_eval.tolist())

        cycle_rows.append(
            {
                "cycle_number": cycle_number,
                "train_rows_used_for_retrained_model": start_idx,
                "eval_rows": len(X_eval),
                "static_mae": static_metrics["mae"],
                "static_rmse": static_metrics["rmse"],
                "static_r2": static_metrics["r2"],
                "retrained_mae": retrained_metrics["mae"],
                "retrained_rmse": retrained_metrics["rmse"],
                "retrained_r2": retrained_metrics["r2"],
                "delta_mae_retrained_minus_static": retrained_metrics["mae"] - static_metrics["mae"],
                "delta_rmse_retrained_minus_static": retrained_metrics["rmse"] - static_metrics["rmse"],
                "delta_r2_retrained_minus_static": retrained_metrics["r2"] - static_metrics["r2"],
                "better_strategy": (
                    "retrained"
                    if retrained_metrics["rmse"] < static_metrics["rmse"]
                    else ("static" if retrained_metrics["rmse"] > static_metrics["rmse"] else "tie")
                ),
            }
        )

    if not y_true_all:
        raise ValueError("No backtest evaluation rows were generated.")

    y_true_series = pd.Series(y_true_all)
    static_pred_series = pd.Series(static_preds_all)
    retrained_pred_series = pd.Series(retrained_preds_all)

    static_overall = compute_metrics(y_true_series, static_pred_series)
    retrained_overall = compute_metrics(y_true_series, retrained_pred_series)

    future_rows_evaluated = len(y_true_all)

    return static_overall, retrained_overall, cycle_rows, initial_train_rows, future_rows_evaluated


def interpret_delta_rmse(delta_rmse: float) -> str:
    if delta_rmse < 0:
        return "Retraining helps"
    if delta_rmse > 0:
        return "Static model better"
    return "No difference"


def run_backtest(
    *,
    horizons: list[int],
    feature_set: str,
    retrain_every_rows: int,
    initial_train_ratio: float,
    model_names: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    print(f"Loading dataset from: {PROCESSED_DATA_PATH}")
    raw_df = load_processed_dataset(PROCESSED_DATA_PATH)
    print(f"Loaded {len(raw_df)} rows")

    candidate_models = get_candidate_models()

    if model_names:
        missing = [name for name in model_names if name not in candidate_models]
        if missing:
            raise ValueError(f"Unknown model names requested: {missing}")
        candidate_models = {name: candidate_models[name] for name in model_names}

    summary_rows: list[dict[str, Any]] = []
    cycle_rows_all: list[dict[str, Any]] = []

    for horizon_hours in sorted(set(horizons)):
        print("\n==============================")
        print(f"Backtesting horizon: {horizon_hours}h")
        print("==============================")

        featured_df, X, y, feature_columns, target_column = prepare_training_data(
            raw_df,
            horizon_hours=horizon_hours,
        )

        X_subset = get_feature_subset(X, feature_set)

        print(f"Feature set: {feature_set}")
        print(f"Usable rows: {len(featured_df)}")
        print(f"Feature count: {X_subset.shape[1]}")
        print(f"Target: {target_column}")

        for model_name, model in candidate_models.items():
            print(f"\n--- Model: {model_name} ---")

            static_metrics, retrained_metrics, cycle_rows, initial_train_rows, future_rows_evaluated = (
                backtest_static_vs_retrained(
                    X=X_subset,
                    y=y,
                    model=model,
                    retrain_every_rows=retrain_every_rows,
                    initial_train_ratio=initial_train_ratio,
                )
            )

            delta_mae = retrained_metrics["mae"] - static_metrics["mae"]
            delta_rmse = retrained_metrics["rmse"] - static_metrics["rmse"]
            delta_r2 = retrained_metrics["r2"] - static_metrics["r2"]

            print(
                f"Static     -> MAE={static_metrics['mae']:.4f}  "
                f"RMSE={static_metrics['rmse']:.4f}  "
                f"R2={static_metrics['r2']:.4f}"
            )
            print(
                f"Retrained  -> MAE={retrained_metrics['mae']:.4f}  "
                f"RMSE={retrained_metrics['rmse']:.4f}  "
                f"R2={retrained_metrics['r2']:.4f}"
            )
            print(
                f"Delta RMSE (retrained - static): {delta_rmse:.4f}  "
                f"=> {interpret_delta_rmse(delta_rmse)}"
            )

            summary_rows.append(
                {
                    "horizon_hours": horizon_hours,
                    "model_name": model_name,
                    "feature_set": feature_set,
                    "target_column": target_column,
                    "feature_count": X_subset.shape[1],
                    "total_rows": len(featured_df),
                    "initial_train_rows": initial_train_rows,
                    "future_rows_evaluated": future_rows_evaluated,
                    "retrain_every_rows": retrain_every_rows,
                    "static_mae": static_metrics["mae"],
                    "static_rmse": static_metrics["rmse"],
                    "static_r2": static_metrics["r2"],
                    "retrained_mae": retrained_metrics["mae"],
                    "retrained_rmse": retrained_metrics["rmse"],
                    "retrained_r2": retrained_metrics["r2"],
                    "delta_mae_retrained_minus_static": delta_mae,
                    "delta_rmse_retrained_minus_static": delta_rmse,
                    "delta_r2_retrained_minus_static": delta_r2,
                    "better_strategy": (
                        "retrained" if delta_rmse < 0 else ("static" if delta_rmse > 0 else "tie")
                    ),
                    "interpretation": interpret_delta_rmse(delta_rmse),
                }
            )

            for row in cycle_rows:
                row["horizon_hours"] = horizon_hours
                row["model_name"] = model_name
                row["feature_set"] = feature_set
                row["target_column"] = target_column
                cycle_rows_all.append(row)

    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["horizon_hours", "retrained_rmse", "model_name"]
    ).reset_index(drop=True)

    cycles_df = pd.DataFrame(cycle_rows_all).sort_values(
        ["horizon_hours", "model_name", "cycle_number"]
    ).reset_index(drop=True)

    best_per_horizon_df = (
        summary_df.sort_values(["horizon_hours", "retrained_rmse", "static_rmse"])
        .groupby("horizon_hours", as_index=False)
        .first()
    )

    OUTPUT_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(OUTPUT_SUMMARY_PATH, index=False)
    cycles_df.to_csv(OUTPUT_CYCLES_PATH, index=False)
    best_per_horizon_df.to_csv(OUTPUT_BEST_PER_HORIZON_PATH, index=False)

    print("\n==============================")
    print("RETRAINING BACKTEST SUMMARY")
    print("==============================")
    print(
        summary_df[
            [
                "horizon_hours",
                "model_name",
                "feature_set",
                "static_rmse",
                "retrained_rmse",
                "delta_rmse_retrained_minus_static",
                "better_strategy",
                "interpretation",
            ]
        ].to_string(index=False)
    )

    print(f"\nSaved summary to:        {OUTPUT_SUMMARY_PATH}")
    print(f"Saved cycle details to:  {OUTPUT_CYCLES_PATH}")
    print(f"Saved best per horizon:  {OUTPUT_BEST_PER_HORIZON_PATH}")

    return summary_df, cycles_df, best_per_horizon_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Backtest static vs periodically retrained PM2.5 models."
    )
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=[1, 3, 6],
        help="Forecast horizons to backtest. Example: --horizons 1 3 6",
    )
    parser.add_argument(
        "--feature-set",
        type=str,
        default="pm_plus_weather",
        choices=["pm_only", "pm_plus_weather"],
        help="Feature set to use for the backtest.",
    )
    parser.add_argument(
        "--retrain-every-rows",
        type=int,
        default=168,
        help="How often to retrain during backtest, in rows. 168 = weekly for hourly data.",
    )
    parser.add_argument(
        "--initial-train-ratio",
        type=float,
        default=0.7,
        help="Fraction of rows used for the initial static model fit.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        type=str,
        default=None,
        help='Optional subset of model names. Example: --models "Linear Regression" "Gradient Boosting"',
    )
    args = parser.parse_args()

    run_backtest(
        horizons=args.horizons,
        feature_set=args.feature_set,
        retrain_every_rows=args.retrain_every_rows,
        initial_train_ratio=args.initial_train_ratio,
        model_names=args.models,
    )