from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score


BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

DEFAULT_INPUT_PATH = PROCESSED_DIR / "rolling_origin_oos_predictions.csv"

OUTPUT_MONTHLY_PATH = PROCESSED_DIR / "rolling_origin_error_by_month.csv"
OUTPUT_SEASONAL_PATH = PROCESSED_DIR / "rolling_origin_error_by_season.csv"
OUTPUT_FOLD_PATH = PROCESSED_DIR / "rolling_origin_error_by_fold.csv"
OUTPUT_FOLD_MONTH_PATH = PROCESSED_DIR / "rolling_origin_error_by_fold_month.csv"
OUTPUT_PM25_BIN_PATH = PROCESSED_DIR / "rolling_origin_error_by_pm25_bin.csv"
OUTPUT_HIGH_PM25_PATH = PROCESSED_DIR / "rolling_origin_error_by_high_pm25_flag.csv"
OUTPUT_COMPACT_SUMMARY_PATH = PROCESSED_DIR / "rolling_origin_period_error_summary.csv"

DEFAULT_HIGH_PM25_THRESHOLD = 35.0


def find_first_existing_column(df: pd.DataFrame, candidates: list[str]) -> str:
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(
        f"None of these required columns were found: {candidates}. "
        f"Available columns: {list(df.columns)}"
    )


def season_from_month(month: int) -> str:
    if month in {12, 1, 2}:
        return "Winter"
    if month in {3, 4, 5}:
        return "Spring"
    if month in {6, 7, 8}:
        return "Summer"
    return "Autumn"


def ordered_season_index(season: str) -> int:
    return {
        "Winter": 1,
        "Spring": 2,
        "Summer": 3,
        "Autumn": 4,
    }.get(season, 99)


def pm25_bin(value: float) -> str:
    if pd.isna(value):
        return "Unknown"
    if value <= 12.0:
        return "Good_or_low"
    if value <= 35.4:
        return "Moderate"
    if value <= 55.4:
        return "Unhealthy_for_sensitive_groups"
    if value <= 150.4:
        return "Unhealthy"
    if value <= 250.4:
        return "Very_unhealthy"
    return "Hazardous"


def pm25_bin_order(label: str) -> int:
    return {
        "Good_or_low": 1,
        "Moderate": 2,
        "Unhealthy_for_sensitive_groups": 3,
        "Unhealthy": 4,
        "Very_unhealthy": 5,
        "Hazardous": 6,
        "Unknown": 99,
    }.get(label, 99)


def prepare_predictions(df: pd.DataFrame, high_pm25_threshold: float) -> pd.DataFrame:
    df = df.copy()

    horizon_col = find_first_existing_column(df, ["horizon_hours", "horizon"])
    actual_col = find_first_existing_column(df, ["actual_pm25", "actual", "y_true"])
    predicted_col = find_first_existing_column(df, ["predicted_pm25", "predicted", "y_pred"])
    time_col = find_first_existing_column(
        df,
        ["target_time", "datetime", "prediction_target_time", "timestamp"],
    )

    rename_map = {
        horizon_col: "horizon_hours",
        actual_col: "actual_pm25",
        predicted_col: "predicted_pm25",
        time_col: "target_time",
    }

    df = df.rename(columns=rename_map)

    if "fold" not in df.columns:
        df["fold"] = pd.NA

    if "model_name" not in df.columns:
        df["model_name"] = "Unknown"

    df["target_time"] = pd.to_datetime(df["target_time"], errors="coerce")
    df["horizon_hours"] = pd.to_numeric(df["horizon_hours"], errors="coerce")
    df["actual_pm25"] = pd.to_numeric(df["actual_pm25"], errors="coerce")
    df["predicted_pm25"] = pd.to_numeric(df["predicted_pm25"], errors="coerce")

    df = df.dropna(
        subset=["target_time", "horizon_hours", "actual_pm25", "predicted_pm25"]
    ).copy()

    df["horizon_hours"] = df["horizon_hours"].astype(int)

    if "fold" in df.columns:
        df["fold"] = pd.to_numeric(df["fold"], errors="coerce")

    df["residual_actual_minus_predicted"] = df["actual_pm25"] - df["predicted_pm25"]
    df["absolute_error"] = df["residual_actual_minus_predicted"].abs()
    df["squared_error"] = df["residual_actual_minus_predicted"] ** 2

    df["target_year"] = df["target_time"].dt.year
    df["target_month"] = df["target_time"].dt.month
    df["target_month_name"] = df["target_time"].dt.strftime("%B")
    df["target_year_month"] = df["target_time"].dt.strftime("%Y-%m")
    df["season"] = df["target_month"].apply(season_from_month)
    df["season_order"] = df["season"].apply(ordered_season_index)

    df["actual_pm25_bin"] = df["actual_pm25"].apply(pm25_bin)
    df["actual_pm25_bin_order"] = df["actual_pm25_bin"].apply(pm25_bin_order)
    df["actual_pm25_ge_threshold"] = df["actual_pm25"] >= high_pm25_threshold
    df["threshold_pm25"] = high_pm25_threshold

    return df


def summarize_group(group: pd.DataFrame) -> pd.Series:
    actual = group["actual_pm25"]
    predicted = group["predicted_pm25"]
    residual = group["residual_actual_minus_predicted"]
    abs_error = group["absolute_error"]

    if len(group) == 0:
        r2 = np.nan
    elif actual.nunique(dropna=True) <= 1:
        r2 = np.nan
    else:
        r2 = r2_score(actual, predicted)

    return pd.Series(
        {
            "n_eval": int(len(group)),
            "actual_pm25_mean": float(actual.mean()),
            "actual_pm25_median": float(actual.median()),
            "actual_pm25_max": float(actual.max()),
            "predicted_pm25_mean": float(predicted.mean()),
            "mae": float(abs_error.mean()),
            "rmse": float(np.sqrt(group["squared_error"].mean())),
            "r2": float(r2) if not pd.isna(r2) else np.nan,
            "bias_actual_minus_predicted": float(residual.mean()),
            "median_absolute_error": float(abs_error.quantile(0.50)),
            "absolute_error_80th_percentile": float(abs_error.quantile(0.80)),
            "absolute_error_90th_percentile": float(abs_error.quantile(0.90)),
            "absolute_error_95th_percentile": float(abs_error.quantile(0.95)),
            "max_absolute_error": float(abs_error.max()),
        }
    )


def group_metrics(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    summary = (
        df.groupby(group_cols, dropna=False)
        .apply(summarize_group)
        .reset_index()
    )

    return summary


def build_compact_summary(
    seasonal: pd.DataFrame,
    pm25_bins: pd.DataFrame,
    high_pm25: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict] = []

    if not seasonal.empty:
        for horizon, group in seasonal.groupby("horizon_hours"):
            worst = group.sort_values(["rmse", "mae"], ascending=[False, False]).iloc[0]
            best = group.sort_values(["rmse", "mae"], ascending=[True, True]).iloc[0]

            rows.append(
                {
                    "horizon_hours": int(horizon),
                    "analysis_type": "seasonal",
                    "main_finding": (
                        f"Worst season by RMSE: {worst['season']} "
                        f"(RMSE={worst['rmse']:.3f}, MAE={worst['mae']:.3f}, "
                        f"n={int(worst['n_eval'])}). Best season: {best['season']} "
                        f"(RMSE={best['rmse']:.3f}, MAE={best['mae']:.3f}, "
                        f"n={int(best['n_eval'])})."
                    ),
                    "worst_group": worst["season"],
                    "worst_group_rmse": worst["rmse"],
                    "worst_group_mae": worst["mae"],
                    "best_group": best["season"],
                    "best_group_rmse": best["rmse"],
                    "best_group_mae": best["mae"],
                    "interpretation_note": (
                        "Seasonal error differences are descriptive and may reflect "
                        "pollution-regime shifts, winter inversion episodes, data gaps, "
                        "and distribution shift. They are not causal estimates."
                    ),
                }
            )

    if not pm25_bins.empty:
        for horizon, group in pm25_bins.groupby("horizon_hours"):
            worst = group.sort_values(["rmse", "mae"], ascending=[False, False]).iloc[0]

            rows.append(
                {
                    "horizon_hours": int(horizon),
                    "analysis_type": "actual_pm25_bin",
                    "main_finding": (
                        f"Largest error by actual-PM2.5 bin: {worst['actual_pm25_bin']} "
                        f"(RMSE={worst['rmse']:.3f}, MAE={worst['mae']:.3f}, "
                        f"mean actual PM2.5={worst['actual_pm25_mean']:.3f}, "
                        f"n={int(worst['n_eval'])})."
                    ),
                    "worst_group": worst["actual_pm25_bin"],
                    "worst_group_rmse": worst["rmse"],
                    "worst_group_mae": worst["mae"],
                    "best_group": None,
                    "best_group_rmse": np.nan,
                    "best_group_mae": np.nan,
                    "interpretation_note": (
                        "Error by concentration bin shows whether the model struggles "
                        "more during high-pollution periods. This is descriptive, not causal."
                    ),
                }
            )

    if not high_pm25.empty:
        for horizon, group in high_pm25.groupby("horizon_hours"):
            if group["actual_pm25_ge_threshold"].nunique(dropna=True) < 2:
                continue

            low = group[group["actual_pm25_ge_threshold"] == False].iloc[0]
            high = group[group["actual_pm25_ge_threshold"] == True].iloc[0]

            rows.append(
                {
                    "horizon_hours": int(horizon),
                    "analysis_type": "threshold_error_gap",
                    "main_finding": (
                        f"Below threshold RMSE={low['rmse']:.3f}, MAE={low['mae']:.3f}; "
                        f"above/equal threshold RMSE={high['rmse']:.3f}, MAE={high['mae']:.3f}. "
                        f"RMSE gap high-minus-low={high['rmse'] - low['rmse']:.3f}."
                    ),
                    "worst_group": "actual_pm25_ge_threshold=True",
                    "worst_group_rmse": high["rmse"],
                    "worst_group_mae": high["mae"],
                    "best_group": "actual_pm25_ge_threshold=False",
                    "best_group_rmse": low["rmse"],
                    "best_group_mae": low["mae"],
                    "interpretation_note": (
                        "This compares forecast error during higher-pollution hours "
                        "against lower-pollution hours using the selected threshold."
                    ),
                }
            )

    return pd.DataFrame(rows)


def run_analysis(
    input_path: Path,
    high_pm25_threshold: float,
) -> dict[str, pd.DataFrame]:
    if not input_path.exists():
        raise FileNotFoundError(
            f"Rolling-origin OOS prediction file not found: {input_path}. "
            "Run src.evaluations.rolling_origin_oos_metrics first."
        )

    print(f"Loading rolling-origin predictions from: {input_path}")
    raw = pd.read_csv(input_path)
    predictions = prepare_predictions(raw, high_pm25_threshold=high_pm25_threshold)

    if predictions.empty:
        raise RuntimeError("No valid OOS prediction rows were available for analysis.")

    monthly = group_metrics(
        predictions,
        ["horizon_hours", "target_year_month", "target_year", "target_month", "target_month_name"],
    ).sort_values(["horizon_hours", "target_year", "target_month"])

    seasonal = group_metrics(
        predictions,
        ["horizon_hours", "season", "season_order"],
    ).sort_values(["horizon_hours", "season_order"])

    fold = group_metrics(
        predictions,
        ["horizon_hours", "fold"],
    ).sort_values(["horizon_hours", "fold"])

    fold_month = group_metrics(
        predictions,
        ["horizon_hours", "fold", "target_year_month", "target_year", "target_month", "target_month_name"],
    ).sort_values(["horizon_hours", "fold", "target_year", "target_month"])

    pm25_bins = group_metrics(
        predictions,
        ["horizon_hours", "actual_pm25_bin", "actual_pm25_bin_order"],
    ).sort_values(["horizon_hours", "actual_pm25_bin_order"])

    high_pm25 = group_metrics(
        predictions,
        ["horizon_hours", "actual_pm25_ge_threshold", "threshold_pm25"],
    ).sort_values(["horizon_hours", "actual_pm25_ge_threshold"])

    compact_summary = build_compact_summary(
        seasonal=seasonal,
        pm25_bins=pm25_bins,
        high_pm25=high_pm25,
    )

    monthly.to_csv(OUTPUT_MONTHLY_PATH, index=False)
    seasonal.to_csv(OUTPUT_SEASONAL_PATH, index=False)
    fold.to_csv(OUTPUT_FOLD_PATH, index=False)
    fold_month.to_csv(OUTPUT_FOLD_MONTH_PATH, index=False)
    pm25_bins.to_csv(OUTPUT_PM25_BIN_PATH, index=False)
    high_pm25.to_csv(OUTPUT_HIGH_PM25_PATH, index=False)
    compact_summary.to_csv(OUTPUT_COMPACT_SUMMARY_PATH, index=False)

    print("\nSEASONAL ERROR SUMMARY")
    print(
        seasonal[
            [
                "horizon_hours",
                "season",
                "n_eval",
                "actual_pm25_mean",
                "mae",
                "rmse",
                "r2",
                "absolute_error_90th_percentile",
            ]
        ].to_string(index=False)
    )

    print("\nERROR BY ACTUAL PM2.5 BIN")
    print(
        pm25_bins[
            [
                "horizon_hours",
                "actual_pm25_bin",
                "n_eval",
                "actual_pm25_mean",
                "mae",
                "rmse",
                "absolute_error_90th_percentile",
            ]
        ].to_string(index=False)
    )

    print("\nHIGH-POLLUTION THRESHOLD ERROR SUMMARY")
    print(
        high_pm25[
            [
                "horizon_hours",
                "actual_pm25_ge_threshold",
                "threshold_pm25",
                "n_eval",
                "actual_pm25_mean",
                "mae",
                "rmse",
                "absolute_error_90th_percentile",
            ]
        ].to_string(index=False)
    )

    print("\nCOMPACT PERIOD ERROR SUMMARY")
    if compact_summary.empty:
        print("No compact summary was produced.")
    else:
        print(compact_summary[["horizon_hours", "analysis_type", "main_finding"]].to_string(index=False))

    print("\nSaved files:")
    for path in [
        OUTPUT_MONTHLY_PATH,
        OUTPUT_SEASONAL_PATH,
        OUTPUT_FOLD_PATH,
        OUTPUT_FOLD_MONTH_PATH,
        OUTPUT_PM25_BIN_PATH,
        OUTPUT_HIGH_PM25_PATH,
        OUTPUT_COMPACT_SUMMARY_PATH,
    ]:
        print(f"  {path}")

    return {
        "monthly": monthly,
        "seasonal": seasonal,
        "fold": fold,
        "fold_month": fold_month,
        "pm25_bins": pm25_bins,
        "high_pm25": high_pm25,
        "compact_summary": compact_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze rolling-origin OOS forecast errors by month, season, fold, "
            "and actual PM2.5 concentration range."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Input rolling-origin OOS predictions CSV.",
    )
    parser.add_argument(
        "--high-pm25-threshold",
        type=float,
        default=DEFAULT_HIGH_PM25_THRESHOLD,
        help=(
            "Threshold used to compare lower- vs higher-pollution forecast errors. "
            "Default: 35.0."
        ),
    )

    args = parser.parse_args()

    run_analysis(
        input_path=args.input,
        high_pm25_threshold=args.high_pm25_threshold,
    )


if __name__ == "__main__":
    main()
