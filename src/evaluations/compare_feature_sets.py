from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from src.features import load_processed_dataset, prepare_training_data
    from src.train_model import (
        DEFAULT_INITIAL_TRAIN_RATIO,
        DEFAULT_ROLLING_SPLITS,
        fit_and_evaluate_model,
        get_candidate_models,
        rolling_origin_splits,
    )
except ImportError:
    from features import load_processed_dataset, prepare_training_data
    from train_model import (
        DEFAULT_INITIAL_TRAIN_RATIO,
        DEFAULT_ROLLING_SPLITS,
        fit_and_evaluate_model,
        get_candidate_models,
        rolling_origin_splits,
    )


BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed" / "sarajevo_final_dataset.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

OUTPUT_FOLD_RESULTS_PATH = PROCESSED_DIR / "rolling_origin_feature_set_all_folds.csv"
OUTPUT_ALL_MODELS_PATH = PROCESSED_DIR / "rolling_origin_feature_set_all_models.csv"
OUTPUT_BEST_CONFIG_SUMMARY_PATH = PROCESSED_DIR / "rolling_origin_feature_set_summary.csv"
OUTPUT_SAME_MODEL_SUMMARY_PATH = PROCESSED_DIR / "rolling_origin_feature_set_same_model_summary.csv"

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
        selected_columns = [
            col for col in X.columns if col not in PM_ONLY_EXCLUDED_COLUMNS
        ]
    elif feature_set == "pm_plus_weather":
        selected_columns = list(X.columns)
    else:
        raise ValueError(f"Unsupported feature_set: {feature_set}")

    if not selected_columns:
        raise ValueError(
            f"No columns selected for feature_set='{feature_set}'. "
            "Check feature generation and exclusion lists."
        )

    return X[selected_columns].copy()


def interpret_delta_rmse(delta_rmse: float) -> str:
    if delta_rmse < 0:
        return "PM+weather better"
    if delta_rmse > 0:
        return "PM-only better"
    return "No difference"


def summarize_fold_results(fold_results: pd.DataFrame) -> pd.DataFrame:
    if fold_results.empty:
        raise RuntimeError("No fold results available to summarize.")

    summary = (
        fold_results.groupby(
            ["horizon_hours", "feature_set", "model_name"],
            as_index=False,
        )
        .agg(
            mae=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            r2=("r2", "mean"),
            r2_std=("r2", "std"),
            fold_count=("fold", "nunique"),
            mean_train_rows=("train_rows", "mean"),
            mean_test_rows=("test_rows", "mean"),
            feature_count=("feature_count", "first"),
            target_column=("target_column", "first"),
            evaluation_protocol=("evaluation_protocol", "first"),
            rolling_splits=("rolling_splits", "first"),
            initial_train_ratio=("initial_train_ratio", "first"),
        )
        .sort_values(
            ["horizon_hours", "feature_set", "rmse", "mae", "r2"],
            ascending=[True, True, True, True, False],
        )
        .reset_index(drop=True)
    )

    return summary


def build_best_configuration_summary(model_summary: pd.DataFrame) -> pd.DataFrame:
    best_per_group = (
        model_summary.sort_values(
            ["horizon_hours", "feature_set", "rmse", "mae", "r2"],
            ascending=[True, True, True, True, False],
        )
        .groupby(["horizon_hours", "feature_set"], as_index=False)
        .first()
    )

    pm_only = best_per_group[best_per_group["feature_set"] == "pm_only"].copy()
    pm_weather = best_per_group[
        best_per_group["feature_set"] == "pm_plus_weather"
    ].copy()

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

    summary["better_feature_set"] = summary[
        "delta_rmse_weather_minus_pm_only"
    ].apply(lambda x: "pm_plus_weather" if x < 0 else ("pm_only" if x > 0 else "tie"))

    summary["interpretation"] = summary[
        "delta_rmse_weather_minus_pm_only"
    ].apply(
        lambda x: (
            "Best PM+weather rolling-origin configuration outperformed best PM-only configuration"
            if x < 0
            else (
                "Best PM-only rolling-origin configuration outperformed best PM+weather configuration"
                if x > 0
                else "Best rolling-origin configurations tied"
            )
        )
    )

    return summary.sort_values("horizon_hours").reset_index(drop=True)


def build_same_model_summary(model_summary: pd.DataFrame) -> pd.DataFrame:
    pm_only = model_summary[model_summary["feature_set"] == "pm_only"].copy()
    pm_weather = model_summary[
        model_summary["feature_set"] == "pm_plus_weather"
    ].copy()

    same_model = pm_only.merge(
        pm_weather,
        on=["horizon_hours", "model_name"],
        suffixes=("_pm_only", "_pm_plus_weather"),
    )

    same_model["delta_mae_weather_minus_pm_only"] = (
        same_model["mae_pm_plus_weather"] - same_model["mae_pm_only"]
    )
    same_model["delta_rmse_weather_minus_pm_only"] = (
        same_model["rmse_pm_plus_weather"] - same_model["rmse_pm_only"]
    )
    same_model["delta_r2_weather_minus_pm_only"] = (
        same_model["r2_pm_plus_weather"] - same_model["r2_pm_only"]
    )

    same_model["better_feature_set"] = same_model[
        "delta_rmse_weather_minus_pm_only"
    ].apply(lambda x: "pm_plus_weather" if x < 0 else ("pm_only" if x > 0 else "tie"))

    same_model["interpretation"] = same_model[
        "delta_rmse_weather_minus_pm_only"
    ].apply(interpret_delta_rmse)

    return same_model.sort_values(
        ["horizon_hours", "model_name"],
        ascending=[True, True],
    ).reset_index(drop=True)


def run_feature_set_comparison(
    horizons: list[int],
    *,
    rolling_splits: int = DEFAULT_ROLLING_SPLITS,
    initial_train_ratio: float = DEFAULT_INITIAL_TRAIN_RATIO,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Compare PM-only and PM+weather feature sets using rolling-origin evaluation only.

    No chronological 80/20 holdout split is used in this script.
    """
    if rolling_splits < 2:
        raise ValueError("rolling_splits must be at least 2.")

    if not 0.1 <= initial_train_ratio < 1.0:
        raise ValueError("initial_train_ratio must be between 0.1 and 1.0, excluding 1.0.")

    print("Loading processed dataset...")
    raw_df = load_processed_dataset(PROCESSED_DATA_PATH)
    print(f"Loaded {len(raw_df)} rows from {PROCESSED_DATA_PATH}")

    all_fold_rows: list[dict[str, Any]] = []

    for horizon_hours in horizons:
        print("\n" + "=" * 60)
        print(f"ROLLING-ORIGIN FEATURE-SET COMPARISON: {horizon_hours}h horizon")
        print("=" * 60)

        featured_df, X, y, feature_columns, target_column = prepare_training_data(
            raw_df,
            horizon_hours=horizon_hours,
        )

        splits = rolling_origin_splits(
            len(X),
            n_splits=rolling_splits,
            initial_train_ratio=initial_train_ratio,
        )

        if not splits:
            raise RuntimeError(
                f"No rolling-origin folds were created for horizon {horizon_hours}h. "
                "Check dataset length, rolling_splits, and initial_train_ratio."
            )

        print(f"Usable rows:         {len(featured_df)}")
        print(f"Total features:      {len(feature_columns)}")
        print(f"Target:              {target_column}")
        print(f"Rolling folds:       {len(splits)}")
        print(f"Initial train ratio: {initial_train_ratio}")

        for fold, train_end, test_end in splits:
            fold_start_time = featured_df.iloc[train_end]["datetime"]
            fold_end_time = featured_df.iloc[test_end - 1]["datetime"]

            X_train_full = X.iloc[:train_end].copy()
            X_test_full = X.iloc[train_end:test_end].copy()
            y_train = y.iloc[:train_end].copy()
            y_test = y.iloc[train_end:test_end].copy()

            print(
                f"\nFold {fold}: train={len(X_train_full)}, test={len(X_test_full)}, "
                f"test {fold_start_time} -> {fold_end_time}"
            )

            for feature_set in ["pm_only", "pm_plus_weather"]:
                X_train_subset = get_feature_subset(X_train_full, feature_set)
                X_test_subset = get_feature_subset(X_test_full, feature_set)

                print(
                    f"  Feature set: {feature_set:<15} "
                    f"features={X_train_subset.shape[1]}"
                )

                models = get_candidate_models()

                for model_name, model in models.items():
                    result = fit_and_evaluate_model(
                        name=model_name,
                        model=model,
                        X_train=X_train_subset,
                        X_test=X_test_subset,
                        y_train=y_train,
                        y_test=y_test,
                    )

                    row = {
                        "horizon_hours": horizon_hours,
                        "fold": fold,
                        "feature_set": feature_set,
                        "feature_count": X_train_subset.shape[1],
                        "target_column": target_column,
                        "model_name": result["model_name"],
                        "mae": result["mae"],
                        "rmse": result["rmse"],
                        "r2": result["r2"],
                        "train_rows": result["n_train"],
                        "test_rows": result["n_test"],
                        "test_start": fold_start_time,
                        "test_end": fold_end_time,
                        "evaluation_protocol": "rolling_origin",
                        "rolling_splits": rolling_splits,
                        "initial_train_ratio": initial_train_ratio,
                    }
                    all_fold_rows.append(row)

                    print(
                        f"    {model_name:<20} "
                        f"MAE={result['mae']:.4f}  "
                        f"RMSE={result['rmse']:.4f}  "
                        f"R2={result['r2']:.4f}"
                    )

    fold_results = pd.DataFrame(all_fold_rows)

    if fold_results.empty:
        raise RuntimeError("No rolling-origin feature-set results were produced.")

    model_summary = summarize_fold_results(fold_results)
    best_config_summary = build_best_configuration_summary(model_summary)
    same_model_summary = build_same_model_summary(model_summary)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    fold_results.to_csv(OUTPUT_FOLD_RESULTS_PATH, index=False)
    model_summary.to_csv(OUTPUT_ALL_MODELS_PATH, index=False)
    best_config_summary.to_csv(OUTPUT_BEST_CONFIG_SUMMARY_PATH, index=False)
    same_model_summary.to_csv(OUTPUT_SAME_MODEL_SUMMARY_PATH, index=False)

    best_per_group = (
        model_summary.sort_values(
            ["horizon_hours", "feature_set", "rmse", "mae", "r2"],
            ascending=[True, True, True, True, False],
        )
        .groupby(["horizon_hours", "feature_set"], as_index=False)
        .first()
    )

    print("\n" + "=" * 60)
    print("BEST MODEL PER FEATURE SET / HORIZON")
    print("=" * 60)
    print(best_per_group.to_string(index=False))

    print("\n" + "=" * 60)
    print("BEST-CONFIGURATION SUMMARY")
    print("(best rolling PM-only config vs best rolling PM+weather config)")
    print("=" * 60)

    best_config_columns = [
        "horizon_hours",
        "model_name_pm_only",
        "rmse_pm_only",
        "rmse_std_pm_only",
        "model_name_pm_plus_weather",
        "rmse_pm_plus_weather",
        "rmse_std_pm_plus_weather",
        "delta_rmse_weather_minus_pm_only",
        "delta_r2_weather_minus_pm_only",
        "better_feature_set",
        "interpretation",
    ]
    print(best_config_summary[best_config_columns].to_string(index=False))

    print("\n" + "=" * 60)
    print("SAME-MODEL FEATURE-SET SUMMARY")
    print("(same model family compared across PM-only vs PM+weather)")
    print("=" * 60)

    same_model_columns = [
        "horizon_hours",
        "model_name",
        "rmse_pm_only",
        "rmse_pm_plus_weather",
        "delta_rmse_weather_minus_pm_only",
        "delta_r2_weather_minus_pm_only",
        "better_feature_set",
        "interpretation",
    ]
    print(same_model_summary[same_model_columns].to_string(index=False))

    print(f"\nSaved fold-level results to:     {OUTPUT_FOLD_RESULTS_PATH}")
    print(f"Saved all-model summary to:      {OUTPUT_ALL_MODELS_PATH}")
    print(f"Saved best-config summary to:    {OUTPUT_BEST_CONFIG_SUMMARY_PATH}")
    print(f"Saved same-model summary to:     {OUTPUT_SAME_MODEL_SUMMARY_PATH}")

    return fold_results, model_summary, best_config_summary, same_model_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Compare PM-only vs PM+weather feature sets for Sarajevo PM2.5 "
            "forecasting using rolling-origin evaluation only."
        )
    )

    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=[1, 3, 6],
        help="Forecast horizons to compare. Example: --horizons 1 3 6",
    )

    parser.add_argument(
        "--rolling-splits",
        type=int,
        default=DEFAULT_ROLLING_SPLITS,
        help=f"Number of rolling-origin folds. Default: {DEFAULT_ROLLING_SPLITS}",
    )

    parser.add_argument(
        "--initial-train-ratio",
        type=float,
        default=DEFAULT_INITIAL_TRAIN_RATIO,
        help=(
            "Initial chronological training ratio before rolling folds. "
            f"Default: {DEFAULT_INITIAL_TRAIN_RATIO}"
        ),
    )

    args = parser.parse_args()

    run_feature_set_comparison(
        horizons=sorted(set(args.horizons)),
        rolling_splits=args.rolling_splits,
        initial_train_ratio=args.initial_train_ratio,
    )