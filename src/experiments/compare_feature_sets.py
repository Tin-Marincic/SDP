from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

try:
    from src.features import (
        load_processed_dataset,
        prepare_training_data,
        time_based_train_test_split,
    )
    from src.train_model import get_candidate_models, evaluate_model
except ImportError:
    from features import (
        load_processed_dataset,
        prepare_training_data,
        time_based_train_test_split,
    )
    from train_model import get_candidate_models, evaluate_model


BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed" / "sarajevo_final_dataset.csv"
OUTPUT_ALL_MODELS_PATH = BASE_DIR / "data" / "processed" / "feature_set_comparison_all_models.csv"
OUTPUT_SUMMARY_PATH = BASE_DIR / "data" / "processed" / "feature_set_comparison_summary.csv"

WEATHER_COLUMNS = {
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "precipitation",
}


def get_feature_subset(X: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    if feature_set == "pm_only":
        selected_columns = [col for col in X.columns if col not in WEATHER_COLUMNS]
    elif feature_set == "pm_plus_weather":
        selected_columns = list(X.columns)
    else:
        raise ValueError(f"Unsupported feature_set: {feature_set}")

    return X[selected_columns].copy()


def run_feature_set_comparison(horizons: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("Loading processed dataset...")
    raw_df = load_processed_dataset(PROCESSED_DATA_PATH)
    print(f"Loaded {len(raw_df)} rows from {PROCESSED_DATA_PATH}")

    all_rows: list[dict] = []

    for horizon_hours in horizons:
        print(f"\n==============================")
        print(f"Evaluating horizon: {horizon_hours} hour(s)")
        print(f"==============================")

        featured_df, X, y, feature_columns, target_column = prepare_training_data(
            raw_df,
            horizon_hours=horizon_hours,
        )

        X_train, X_test, y_train, y_test = time_based_train_test_split(X, y, train_ratio=0.8)

        print(f"Usable rows: {len(featured_df)}")
        print(f"Train rows:  {len(X_train)}")
        print(f"Test rows:   {len(X_test)}")
        print(f"Target:      {target_column}")

        for feature_set in ["pm_only", "pm_plus_weather"]:
            X_train_subset = get_feature_subset(X_train, feature_set)
            X_test_subset = get_feature_subset(X_test, feature_set)

            print(f"\n--- Feature set: {feature_set} ---")
            print(f"Using {X_train_subset.shape[1]} features")

            models = get_candidate_models()

            for model_name, model in models.items():
                result = evaluate_model(
                    model_name,
                    model,
                    X_train_subset,
                    X_test_subset,
                    y_train,
                    y_test,
                )

                row = {
                    "horizon_hours": horizon_hours,
                    "feature_set": feature_set,
                    "feature_count": X_train_subset.shape[1],
                    "target_column": target_column,
                    "model_name": result["model_name"],
                    "mae": result["mae"],
                    "rmse": result["rmse"],
                    "r2": result["r2"],
                    "train_rows": result["n_train"],
                    "test_rows": result["n_test"],
                }
                all_rows.append(row)

                print(
                    f"{model_name:<20} "
                    f"MAE={result['mae']:.4f}  "
                    f"RMSE={result['rmse']:.4f}  "
                    f"R2={result['r2']:.4f}"
                )

    all_results = pd.DataFrame(all_rows)

    # Best model within each horizon + feature set
    best_per_group = (
        all_results.sort_values(["horizon_hours", "feature_set", "rmse", "mae", "r2"], ascending=[True, True, True, True, False])
        .groupby(["horizon_hours", "feature_set"], as_index=False)
        .first()
    )

    # Build summary comparing PM-only vs PM+weather
    pm_only = best_per_group[best_per_group["feature_set"] == "pm_only"].copy()
    pm_weather = best_per_group[best_per_group["feature_set"] == "pm_plus_weather"].copy()

    summary = pm_only.merge(
        pm_weather,
        on="horizon_hours",
        suffixes=("_pm_only", "_pm_plus_weather"),
    )

    summary["delta_mae_weather_minus_pm_only"] = (
        summary["mae_pm_plus_weather"] - summary["mae_pm_only"]
    )
    summary["delta_rmse_weather_minus_pm_only"] = (
        summary["rmse_pm_plus_weather"] - summary["rmse_pm_only"]
    )
    summary["delta_r2_weather_minus_pm_only"] = (
        summary["r2_pm_plus_weather"] - summary["r2_pm_only"]
    )

    def interpret_weather_help(delta_rmse: float) -> str:
        if delta_rmse < 0:
            return "Weather helps"
        elif delta_rmse > 0:
            return "PM-only better"
        return "No difference"

    summary["interpretation"] = summary["delta_rmse_weather_minus_pm_only"].apply(interpret_weather_help)

    OUTPUT_ALL_MODELS_PATH.parent.mkdir(parents=True, exist_ok=True)
    all_results.to_csv(OUTPUT_ALL_MODELS_PATH, index=False)
    summary.to_csv(OUTPUT_SUMMARY_PATH, index=False)

    print("\n===================================")
    print("BEST MODEL PER FEATURE SET / HORIZON")
    print("===================================")
    print(best_per_group.to_string(index=False))

    print("\n===================================")
    print("PM-ONLY vs PM+WEATHER SUMMARY")
    print("===================================")
    print(
        summary[
            [
                "horizon_hours",
                "model_name_pm_only",
                "rmse_pm_only",
                "model_name_pm_plus_weather",
                "rmse_pm_plus_weather",
                "delta_rmse_weather_minus_pm_only",
                "delta_r2_weather_minus_pm_only",
                "interpretation",
            ]
        ].to_string(index=False)
    )

    print(f"\nSaved all-model results to: {OUTPUT_ALL_MODELS_PATH}")
    print(f"Saved summary to:          {OUTPUT_SUMMARY_PATH}")

    return all_results, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare PM-only vs PM+weather feature sets for Sarajevo PM2.5 forecasting."
    )
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=[1, 3, 6],
        help="Forecast horizons to compare. Example: --horizons 1 3 6",
    )
    args = parser.parse_args()

    run_feature_set_comparison(sorted(set(args.horizons)))