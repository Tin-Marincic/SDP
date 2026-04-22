from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from src.features import load_processed_dataset, prepare_training_data
except ImportError:
    from features import load_processed_dataset, prepare_training_data


BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed" / "sarajevo_final_dataset.csv"

OUTPUT_SUMMARY_PATH = BASE_DIR / "data" / "processed" / "retraining_backtest_summary.csv"
OUTPUT_CYCLES_PATH = BASE_DIR / "data" / "processed" / "retraining_backtest_cycles.csv"

WEATHER_COLUMNS = {
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "precipitation",
}


def select_feature_set(X: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    if feature_set == "pm_only":
        cols = [c for c in X.columns if c not in WEATHER_COLUMNS]
    elif feature_set == "pm_plus_weather":
        cols = list(X.columns)
    else:
        raise ValueError(f"Unsupported feature set: {feature_set}")
    return X[cols].copy()


def build_model() -> GradientBoostingRegressor:
    return GradientBoostingRegressor(random_state=42)


def compute_metrics(y_true: pd.Series, y_pred) -> dict:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def run_backtest_for_horizon(
    raw_df: pd.DataFrame,
    horizon_hours: int,
    feature_set: str = "pm_plus_weather",
    initial_train_ratio: float = 0.7,
    retrain_every_rows: int = 168,
) -> tuple[dict, list[dict]]:
    featured_df, X, y, feature_columns, target_column = prepare_training_data(
        raw_df,
        horizon_hours=horizon_hours,
    )

    featured_df = featured_df.reset_index(drop=True)
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)

    X = select_feature_set(X, feature_set)

    n_total = len(X)
    split_idx = int(n_total * initial_train_ratio)

    if split_idx <= 0 or split_idx >= n_total:
        raise ValueError(f"Invalid split index {split_idx} for horizon {horizon_hours}")

    # Static model: train once
    X_train_initial = X.iloc[:split_idx]
    y_train_initial = y.iloc[:split_idx]
    X_future = X.iloc[split_idx:]
    y_future = y.iloc[split_idx:]

    static_model = build_model()
    static_model.fit(X_train_initial, y_train_initial)
    static_pred = static_model.predict(X_future)

    static_metrics = compute_metrics(y_future, static_pred)

    # Rolling retraining: expanding window, retrain every block
    rolling_preds = []
    rolling_truths = []
    cycle_rows = []

    start = split_idx
    cycle_number = 1

    while start < n_total:
        end = min(start + retrain_every_rows, n_total)

        X_train_cycle = X.iloc[:start]
        y_train_cycle = y.iloc[:start]
        X_test_cycle = X.iloc[start:end]
        y_test_cycle = y.iloc[start:end]

        model = build_model()
        model.fit(X_train_cycle, y_train_cycle)
        preds = model.predict(X_test_cycle)

        cycle_metrics = compute_metrics(y_test_cycle, preds)

        rolling_preds.extend(preds.tolist())
        rolling_truths.extend(y_test_cycle.tolist())

        cycle_rows.append(
            {
                "horizon_hours": horizon_hours,
                "feature_set": feature_set,
                "cycle_number": cycle_number,
                "train_rows": len(X_train_cycle),
                "test_rows": len(X_test_cycle),
                "cycle_start_datetime": str(featured_df.loc[start, "datetime"]),
                "cycle_end_datetime": str(featured_df.loc[end - 1, "datetime"]),
                "cycle_mae": cycle_metrics["mae"],
                "cycle_rmse": cycle_metrics["rmse"],
                "cycle_r2": cycle_metrics["r2"],
            }
        )

        start = end
        cycle_number += 1

    rolling_metrics = compute_metrics(pd.Series(rolling_truths), rolling_preds)

    summary_row = {
        "horizon_hours": horizon_hours,
        "feature_set": feature_set,
        "target_column": target_column,
        "feature_count": X.shape[1],
        "total_rows": n_total,
        "initial_train_rows": split_idx,
        "future_rows_evaluated": n_total - split_idx,
        "retrain_every_rows": retrain_every_rows,
        "static_mae": static_metrics["mae"],
        "static_rmse": static_metrics["rmse"],
        "static_r2": static_metrics["r2"],
        "retrained_mae": rolling_metrics["mae"],
        "retrained_rmse": rolling_metrics["rmse"],
        "retrained_r2": rolling_metrics["r2"],
        "delta_mae_retrained_minus_static": rolling_metrics["mae"] - static_metrics["mae"],
        "delta_rmse_retrained_minus_static": rolling_metrics["rmse"] - static_metrics["rmse"],
        "delta_r2_retrained_minus_static": rolling_metrics["r2"] - static_metrics["r2"],
    }

    if summary_row["delta_rmse_retrained_minus_static"] < 0:
        summary_row["interpretation"] = "Retraining helps"
    elif summary_row["delta_rmse_retrained_minus_static"] > 0:
        summary_row["interpretation"] = "Static model better"
    else:
        summary_row["interpretation"] = "No difference"

    return summary_row, cycle_rows


def main() -> None:
    print(f"Loading dataset from: {PROCESSED_DATA_PATH}")
    raw_df = load_processed_dataset(PROCESSED_DATA_PATH)
    print(f"Loaded {len(raw_df)} rows")

    summary_rows = []
    all_cycle_rows = []

    for horizon in [1, 3, 6]:
        print(f"\n==============================")
        print(f"Backtesting horizon: {horizon}h")
        print(f"==============================")

        summary_row, cycle_rows = run_backtest_for_horizon(
            raw_df=raw_df,
            horizon_hours=horizon,
            feature_set="pm_plus_weather",
            initial_train_ratio=0.7,
            retrain_every_rows=168,  # weekly on hourly data
        )

        summary_rows.append(summary_row)
        all_cycle_rows.extend(cycle_rows)

        print(
            f"Static     -> MAE={summary_row['static_mae']:.4f}  "
            f"RMSE={summary_row['static_rmse']:.4f}  "
            f"R2={summary_row['static_r2']:.4f}"
        )
        print(
            f"Retrained  -> MAE={summary_row['retrained_mae']:.4f}  "
            f"RMSE={summary_row['retrained_rmse']:.4f}  "
            f"R2={summary_row['retrained_r2']:.4f}"
        )
        print(
            f"Delta RMSE (retrained - static): "
            f"{summary_row['delta_rmse_retrained_minus_static']:.4f}  "
            f"=> {summary_row['interpretation']}"
        )

    summary_df = pd.DataFrame(summary_rows)
    cycles_df = pd.DataFrame(all_cycle_rows)

    OUTPUT_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(OUTPUT_SUMMARY_PATH, index=False)
    cycles_df.to_csv(OUTPUT_CYCLES_PATH, index=False)

    print("\n==============================")
    print("RETRAINING BACKTEST SUMMARY")
    print("==============================")
    print(summary_df.to_string(index=False))

    print(f"\nSaved summary to: {OUTPUT_SUMMARY_PATH}")
    print(f"Saved cycles to:  {OUTPUT_CYCLES_PATH}")


if __name__ == "__main__":
    main()