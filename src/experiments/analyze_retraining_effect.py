from __future__ import annotations

from pathlib import Path
import math
import pandas as pd
import numpy as np


BASE_DIR = Path(__file__).resolve().parents[1]

# Try logs/ first because that is where your project currently stores them.
PREDICTION_HISTORY_CANDIDATES = [
    BASE_DIR / "logs" / "prediction_history.csv",
    BASE_DIR / "data" / "processed" / "prediction_history.csv",
]

RETRAINING_HISTORY_CANDIDATES = [
    BASE_DIR / "logs" / "retraining_history.csv",
    BASE_DIR / "data" / "processed" / "retraining_history.csv",
]

OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_BY_VERSION_PATH = OUTPUT_DIR / "retraining_effect_by_version.csv"
OUTPUT_SUMMARY_PATH = OUTPUT_DIR / "retraining_effect_summary.csv"


def find_existing_path(candidates: list[Path]) -> Path:
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "None of these files were found:\n" + "\n".join(str(p) for p in candidates)
    )


def to_datetime_safe(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", utc=True).dt.tz_convert(None)


def rmse_from_errors(errors: pd.Series) -> float:
    errors = pd.to_numeric(errors, errors="coerce").dropna()
    if len(errors) == 0:
        return float("nan")
    return float(math.sqrt((errors ** 2).mean()))


def main() -> None:
    prediction_history_path = find_existing_path(PREDICTION_HISTORY_CANDIDATES)
    retraining_history_path = find_existing_path(RETRAINING_HISTORY_CANDIDATES)

    print(f"Using prediction history: {prediction_history_path}")
    print(f"Using retraining history: {retraining_history_path}")

    pred = pd.read_csv(prediction_history_path)
    retrain = pd.read_csv(retraining_history_path)

    print("\nPrediction history columns:")
    print(list(pred.columns))
    print("\nRetraining history columns:")
    print(list(retrain.columns))

    # -----------------------------
    # Prediction history: expected columns in your project
    # -----------------------------
    pred_time_col = "prediction_made_at_utc"
    latest_actual_time_col = "latest_actual_time"
    target_time_col = "target_time"
    predicted_col = "predicted_pm25"
    actual_col = "actual_pm25"
    pred_status_col = "status"
    pred_horizon_col = "horizon_hours"
    pred_model_col = "model_name"
    pred_version_col = "model_saved_at_utc"

    # -----------------------------
    # Retraining history: expected columns in your project
    # -----------------------------
    retrain_time_col = "retrained_at_utc"
    retrain_model_col = "model_name"
    retrain_horizon_col = "horizon_hours"
    retrain_selected_col = "selected_as_active"

    # Convert timestamps
    pred[pred_time_col] = to_datetime_safe(pred[pred_time_col])
    pred[latest_actual_time_col] = to_datetime_safe(pred[latest_actual_time_col])
    pred[target_time_col] = to_datetime_safe(pred[target_time_col])

    retrain[retrain_time_col] = to_datetime_safe(retrain[retrain_time_col])

    # Numeric cleanup
    pred[predicted_col] = pd.to_numeric(pred[predicted_col], errors="coerce")
    pred[actual_col] = pd.to_numeric(pred[actual_col], errors="coerce")

    if pred_horizon_col in pred.columns:
        pred[pred_horizon_col] = pd.to_numeric(pred[pred_horizon_col], errors="coerce")
    else:
        pred[pred_horizon_col] = np.nan

    if retrain_horizon_col in retrain.columns:
        retrain[retrain_horizon_col] = pd.to_numeric(retrain[retrain_horizon_col], errors="coerce")
    else:
        retrain[retrain_horizon_col] = np.nan

    # Keep only rows where an actual value is available
    completed = pred[pred[actual_col].notna() & pred[predicted_col].notna()].copy()

    if pred_status_col in completed.columns:
        completed = completed[
            completed[pred_status_col].astype(str).str.lower().isin(
                ["evaluated", "completed", "done", "resolved"]
            ) | completed[actual_col].notna()
        ].copy()

    if completed.empty:
        print("\nNo completed predictions with actual values were found.")
        return

    # Infer missing prediction horizons from target_time - latest_actual_time
    missing_pred_horizon = completed[pred_horizon_col].isna()
    if missing_pred_horizon.any():
        inferred = (
            (completed.loc[missing_pred_horizon, target_time_col] - completed.loc[missing_pred_horizon, latest_actual_time_col])
            .dt.total_seconds()
            .div(3600)
            .round()
        )
        completed.loc[missing_pred_horizon, pred_horizon_col] = inferred

    completed[pred_horizon_col] = completed[pred_horizon_col].astype("Int64")

    # Keep only the selected active model from retraining history
    if retrain_selected_col in retrain.columns:
        retrain = retrain[retrain[retrain_selected_col] == True].copy()

    if retrain.empty:
        print("\nNo active retraining records found.")
        return

    # Infer missing retraining horizons.
    # In your project, the older NaN entries are legacy next-hour models,
    # so we safely treat them as 1-hour.
    missing_retrain_horizon = retrain[retrain_horizon_col].isna()
    if missing_retrain_horizon.any():
        retrain.loc[missing_retrain_horizon, retrain_horizon_col] = 1

    retrain[retrain_horizon_col] = retrain[retrain_horizon_col].astype("Int64")

    # Compute real forecast errors
    completed["forecast_error"] = completed[predicted_col] - completed[actual_col]
    completed["abs_error_computed"] = completed["forecast_error"].abs()
    completed["sq_error_computed"] = completed["forecast_error"] ** 2
    completed["bias"] = completed["forecast_error"]

    horizons = sorted(completed[pred_horizon_col].dropna().astype(int).unique().tolist())

    print("\nDetected horizons in evaluated predictions:")
    print(horizons)

    all_version_rows: list[dict] = []

    for horizon in horizons:
        pred_h = completed[completed[pred_horizon_col] == horizon].copy()
        retrain_h = retrain[retrain[retrain_horizon_col] == horizon].copy()

        if pred_h.empty or retrain_h.empty:
            print(f"\nSkipping horizon {horizon}h because predictions or retraining records are missing.")
            continue

        pred_h = pred_h.sort_values(pred_time_col)
        retrain_h = retrain_h.sort_values(retrain_time_col)

        # Attach each prediction to the most recent active retraining event
        merged = pd.merge_asof(
            pred_h,
            retrain_h,
            left_on=pred_time_col,
            right_on=retrain_time_col,
            direction="backward",
            suffixes=("", "_retrain"),
        )

        # Drop rows that could not be matched to a retraining event
        merged = merged[merged[retrain_time_col].notna()].copy()

        if merged.empty:
            print(f"\nNo matched predictions for horizon {horizon}h.")
            continue

        grouped = (
            merged.groupby(retrain_time_col, dropna=False)
            .agg(
                horizon_hours=(pred_horizon_col, "first"),
                n_predictions=(predicted_col, "size"),
                prediction_start=(pred_time_col, "min"),
                prediction_end=(pred_time_col, "max"),
                mae_real_forecasts=("abs_error_computed", "mean"),
                mean_sq_error=("sq_error_computed", "mean"),
                mean_bias=("bias", "mean"),
                model_name=(f"{retrain_model_col}_retrain", "first"),
                train_mae=("mae", "first"),
                train_rmse=("rmse", "first"),
                train_r2=("r2", "first"),
            )
            .reset_index()
            .rename(columns={retrain_time_col: "retraining_timestamp"})
        )

        grouped["rmse_real_forecasts"] = grouped["mean_sq_error"].apply(
            lambda x: float(math.sqrt(x)) if pd.notna(x) else float("nan")
        )
        grouped.drop(columns=["mean_sq_error"], inplace=True)

        grouped = grouped.sort_values("retraining_timestamp").reset_index(drop=True)

        grouped["previous_mae_real_forecasts"] = grouped["mae_real_forecasts"].shift(1)
        grouped["previous_rmse_real_forecasts"] = grouped["rmse_real_forecasts"].shift(1)

        grouped["delta_mae_vs_previous"] = (
            grouped["mae_real_forecasts"] - grouped["previous_mae_real_forecasts"]
        )
        grouped["delta_rmse_vs_previous"] = (
            grouped["rmse_real_forecasts"] - grouped["previous_rmse_real_forecasts"]
        )

        grouped["improved_vs_previous"] = np.where(
            grouped["delta_rmse_vs_previous"].isna(),
            "first_version",
            np.where(grouped["delta_rmse_vs_previous"] < 0, "yes", "no"),
        )

        all_version_rows.append(grouped)

    if not all_version_rows:
        print("\nNo usable retraining-effect groups could be built.")
        return

    by_version = pd.concat(all_version_rows, ignore_index=True)

    summary_rows: list[dict] = []
    for horizon, g in by_version.groupby("horizon_hours"):
        g = g.sort_values("retraining_timestamp").copy()
        comparable = g[g["improved_vs_previous"].isin(["yes", "no"])].copy()

        n_improved = int((comparable["improved_vs_previous"] == "yes").sum())
        n_worsened = int((comparable["improved_vs_previous"] == "no").sum())

        if len(comparable) == 0:
            interpretation = "Insufficient comparable retraining evidence"
        elif n_improved > n_worsened:
            interpretation = "Retraining more often improved than worsened"
        elif n_worsened > n_improved:
            interpretation = "Retraining more often worsened than improved"
        else:
            interpretation = "Mixed retraining effect"

        summary_rows.append(
            {
                "horizon_hours": int(horizon),
                "n_versions": len(g),
                "n_comparable_transitions": len(comparable),
                "n_improved_transitions": n_improved,
                "n_worsened_transitions": n_worsened,
                "best_real_forecast_rmse": float(g["rmse_real_forecasts"].min()),
                "worst_real_forecast_rmse": float(g["rmse_real_forecasts"].max()),
                "latest_real_forecast_rmse": float(
                    g.sort_values("retraining_timestamp")["rmse_real_forecasts"].iloc[-1]
                ),
                "overall_interpretation": interpretation,
            }
        )

    summary = pd.DataFrame(summary_rows).sort_values("horizon_hours")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    by_version.to_csv(OUTPUT_BY_VERSION_PATH, index=False)
    summary.to_csv(OUTPUT_SUMMARY_PATH, index=False)

    print("\n==============================")
    print("RETRAINING EFFECT BY VERSION")
    print("==============================")
    print(by_version.to_string(index=False))

    print("\n==============================")
    print("RETRAINING EFFECT SUMMARY")
    print("==============================")
    print(summary.to_string(index=False))

    print(f"\nSaved detailed version analysis to: {OUTPUT_BY_VERSION_PATH}")
    print(f"Saved summary analysis to:         {OUTPUT_SUMMARY_PATH}")


if __name__ == "__main__":
    main()