from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from src.features import build_features, get_feature_columns, get_target_column, load_processed_dataset
    from src.train_model import (
        DEFAULT_INITIAL_TRAIN_RATIO,
        DEFAULT_ROLLING_SPLITS,
        get_candidate_models,
        rolling_origin_splits,
    )
except ImportError:
    from features import build_features, get_feature_columns, get_target_column, load_processed_dataset
    from train_model import (
        DEFAULT_INITIAL_TRAIN_RATIO,
        DEFAULT_ROLLING_SPLITS,
        get_candidate_models,
        rolling_origin_splits,
    )


BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed" / "sarajevo_final_dataset.csv"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

DEFAULT_HORIZONS = [1, 3, 6]
DEFAULT_HIGH_PM25_THRESHOLD = 35.0
DEFAULT_LOW_WIND_THRESHOLD = 2.0
DEFAULT_HIGH_HUMIDITY_THRESHOLD = 80.0
DEFAULT_COLD_TEMPERATURE_THRESHOLD = 5.0
DEFAULT_HIGH_PRESSURE_THRESHOLD = 955.0

CURRENT_VARIANT_NAME = "current_features"

VARIANT_DESCRIPTIONS = {
    "current_features": "Current production feature set.",
    "seasonal_target_flags": "Current features plus target-time seasonal, night, weekend, winter, and heating-season indicators.",
    "seasonal_pm_trend": "Seasonal target-time indicators plus PM2.5 trend and persistence-regime features.",
    "seasonal_pm_trend_stagnation": "Seasonal and PM trend features plus weather-stagnation indicators and heating-season interactions.",
}


def season_from_month(month: int) -> str:
    if month in [12, 1, 2]:
        return "Winter"
    if month in [3, 4, 5]:
        return "Spring"
    if month in [6, 7, 8]:
        return "Summer"
    return "Autumn"


def calculate_metrics(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> dict[str, float]:
    y_true_series = pd.Series(y_true).astype(float)
    y_pred_array = np.asarray(y_pred, dtype=float)

    if len(y_true_series) == 0:
        return {"mae": float("nan"), "rmse": float("nan"), "r2": float("nan")}

    mae = float(mean_absolute_error(y_true_series, y_pred_array))
    rmse = float(mean_squared_error(y_true_series, y_pred_array) ** 0.5)

    if y_true_series.nunique() <= 1:
        r2 = float("nan")
    else:
        r2 = float(r2_score(y_true_series, y_pred_array))

    return {"mae": mae, "rmse": rmse, "r2": r2}


def safe_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def add_target_time_features(df: pd.DataFrame, horizon_hours: int) -> pd.DataFrame:
    df = df.copy()
    target_datetime = df["datetime"] + pd.Timedelta(hours=horizon_hours)

    df["target_hour"] = target_datetime.dt.hour
    df["target_day_of_week"] = target_datetime.dt.dayofweek
    df["target_month"] = target_datetime.dt.month

    df["target_hour_sin"] = np.sin(2 * np.pi * df["target_hour"] / 24)
    df["target_hour_cos"] = np.cos(2 * np.pi * df["target_hour"] / 24)
    df["target_month_sin"] = np.sin(2 * np.pi * df["target_month"] / 12)
    df["target_month_cos"] = np.cos(2 * np.pi * df["target_month"] / 12)

    df["is_target_winter"] = df["target_month"].isin([12, 1, 2]).astype(int)
    df["is_target_heating_season"] = df["target_month"].isin([11, 12, 1, 2, 3]).astype(int)
    df["is_target_night"] = df["target_hour"].isin([18, 19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5]).astype(int)
    df["is_target_weekend"] = df["target_day_of_week"].isin([5, 6]).astype(int)

    return df


def add_pm_trend_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["pm25_delta_1h"] = df["pm25"] - df["pm25_lag1"]
    df["pm25_delta_3h"] = df["pm25"] - df["pm25_lag3"]
    df["pm25_delta_6h"] = df["pm25"] - df["pm25_lag6"]
    df["pm25_delta_12h"] = df["pm25"] - df["pm25_lag12"]
    df["pm25_delta_24h"] = df["pm25"] - df["pm25_lag24"]

    df["pm25_current_minus_roll3"] = df["pm25"] - df["pm25_roll3"]
    df["pm25_current_minus_roll6"] = df["pm25"] - df["pm25_roll6"]
    df["pm25_current_minus_roll24"] = df["pm25"] - df["pm25_roll24"]

    df["pm25_roll3_minus_roll24"] = df["pm25_roll3"] - df["pm25_roll24"]
    df["pm25_roll6_minus_roll24"] = df["pm25_roll6"] - df["pm25_roll24"]

    df["pm25_is_high_now"] = (df["pm25"] >= DEFAULT_HIGH_PM25_THRESHOLD).astype(int)
    df["pm25_lag1_is_high"] = (df["pm25_lag1"] >= DEFAULT_HIGH_PM25_THRESHOLD).astype(int)
    df["pm25_roll3_is_high"] = (df["pm25_roll3"] >= DEFAULT_HIGH_PM25_THRESHOLD).astype(int)
    df["pm25_roll6_is_high"] = (df["pm25_roll6"] >= DEFAULT_HIGH_PM25_THRESHOLD).astype(int)
    df["pm25_roll24_is_high"] = (df["pm25_roll24"] >= DEFAULT_HIGH_PM25_THRESHOLD).astype(int)

    df["high_pm25_persistence_score"] = (
        df["pm25_is_high_now"]
        + df["pm25_lag1_is_high"]
        + df["pm25_roll3_is_high"]
        + df["pm25_roll6_is_high"]
        + df["pm25_roll24_is_high"]
    )

    return df


def add_stagnation_features(
    df: pd.DataFrame,
    *,
    low_wind_threshold: float,
    high_humidity_threshold: float,
    cold_temperature_threshold: float,
    high_pressure_threshold: float,
) -> pd.DataFrame:
    df = df.copy()

    if "wind_speed_10m" in df.columns:
        df["low_wind"] = (pd.to_numeric(df["wind_speed_10m"], errors="coerce") < low_wind_threshold).astype(int)
    else:
        df["low_wind"] = 0

    if "relative_humidity_2m" in df.columns:
        df["high_humidity"] = (pd.to_numeric(df["relative_humidity_2m"], errors="coerce") > high_humidity_threshold).astype(int)
    else:
        df["high_humidity"] = 0

    if "temperature_2m" in df.columns:
        df["cold_temperature"] = (pd.to_numeric(df["temperature_2m"], errors="coerce") < cold_temperature_threshold).astype(int)
    else:
        df["cold_temperature"] = 0

    if "surface_pressure" in df.columns:
        df["high_pressure"] = (pd.to_numeric(df["surface_pressure"], errors="coerce") > high_pressure_threshold).astype(int)
    else:
        df["high_pressure"] = 0

    df["stagnation_score"] = (
        df["low_wind"]
        + df["high_humidity"]
        + df["cold_temperature"]
        + df["high_pressure"]
    )

    if "is_target_heating_season" not in df.columns:
        df["is_target_heating_season"] = 0

    if "is_target_winter" not in df.columns:
        df["is_target_winter"] = 0

    df["heating_low_wind"] = df["is_target_heating_season"] * df["low_wind"]
    df["heating_high_humidity"] = df["is_target_heating_season"] * df["high_humidity"]
    df["heating_cold_temperature"] = df["is_target_heating_season"] * df["cold_temperature"]
    df["heating_stagnation_score"] = df["is_target_heating_season"] * df["stagnation_score"]
    df["winter_stagnation_score"] = df["is_target_winter"] * df["stagnation_score"]

    return df


def apply_feature_variant(
    featured_df: pd.DataFrame,
    *,
    variant_name: str,
    horizon_hours: int,
    low_wind_threshold: float,
    high_humidity_threshold: float,
    cold_temperature_threshold: float,
    high_pressure_threshold: float,
) -> pd.DataFrame:
    df = featured_df.copy()

    if variant_name == "current_features":
        return df

    if variant_name in [
        "seasonal_target_flags",
        "seasonal_pm_trend",
        "seasonal_pm_trend_stagnation",
    ]:
        df = add_target_time_features(df, horizon_hours)

    if variant_name in [
        "seasonal_pm_trend",
        "seasonal_pm_trend_stagnation",
    ]:
        df = add_pm_trend_features(df)

    if variant_name == "seasonal_pm_trend_stagnation":
        df = add_stagnation_features(
            df,
            low_wind_threshold=low_wind_threshold,
            high_humidity_threshold=high_humidity_threshold,
            cold_temperature_threshold=cold_temperature_threshold,
            high_pressure_threshold=high_pressure_threshold,
        )

    return df


def build_variant_training_data(
    raw_df: pd.DataFrame,
    *,
    horizon_hours: int,
    variant_name: str,
    low_wind_threshold: float,
    high_humidity_threshold: float,
    cold_temperature_threshold: float,
    high_pressure_threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, list[str], str]:
    base_featured_df = build_features(
        raw_df,
        horizon_hours=horizon_hours,
        include_target=True,
        dropna=True,
        align_weather_to_target=True,
    )

    target_column = get_target_column(horizon_hours)

    variant_df = apply_feature_variant(
        base_featured_df,
        variant_name=variant_name,
        horizon_hours=horizon_hours,
        low_wind_threshold=low_wind_threshold,
        high_humidity_threshold=high_humidity_threshold,
        cold_temperature_threshold=cold_temperature_threshold,
        high_pressure_threshold=high_pressure_threshold,
    )

    feature_columns = get_feature_columns(variant_df)
    X = variant_df[feature_columns].copy()
    y = variant_df[target_column].copy()

    return variant_df, X, y, feature_columns, target_column


def build_eval_frame(
    *,
    featured_df: pd.DataFrame,
    y_true: pd.Series,
    y_pred: np.ndarray,
    horizon_hours: int,
    high_pm25_threshold: float,
) -> pd.DataFrame:
    eval_df = pd.DataFrame(
        {
            "anchor_datetime": featured_df["datetime"].reset_index(drop=True),
            "target_datetime": featured_df["datetime"].reset_index(drop=True) + pd.Timedelta(hours=horizon_hours),
            "actual_pm25": y_true.reset_index(drop=True).astype(float),
            "predicted_pm25": np.asarray(y_pred, dtype=float),
        }
    )

    eval_df["absolute_error"] = (eval_df["actual_pm25"] - eval_df["predicted_pm25"]).abs()
    eval_df["squared_error"] = (eval_df["actual_pm25"] - eval_df["predicted_pm25"]) ** 2
    eval_df["target_month"] = eval_df["target_datetime"].dt.month
    eval_df["target_season"] = eval_df["target_month"].apply(season_from_month)
    eval_df["high_pm25_flag"] = np.where(
        eval_df["actual_pm25"] >= high_pm25_threshold,
        f"pm25_ge_{high_pm25_threshold:g}",
        f"pm25_lt_{high_pm25_threshold:g}",
    )

    return eval_df


def build_period_rows(
    *,
    eval_df: pd.DataFrame,
    base_row: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for season, group in eval_df.groupby("target_season"):
        metrics = calculate_metrics(group["actual_pm25"], group["predicted_pm25"])
        rows.append(
            {
                **base_row,
                "period_type": "season",
                "period_value": season,
                "n_eval": int(len(group)),
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "r2": metrics["r2"],
            }
        )

    for month, group in eval_df.groupby("target_month"):
        metrics = calculate_metrics(group["actual_pm25"], group["predicted_pm25"])
        rows.append(
            {
                **base_row,
                "period_type": "month",
                "period_value": int(month),
                "n_eval": int(len(group)),
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "r2": metrics["r2"],
            }
        )

    for flag, group in eval_df.groupby("high_pm25_flag"):
        metrics = calculate_metrics(group["actual_pm25"], group["predicted_pm25"])
        rows.append(
            {
                **base_row,
                "period_type": "high_pm25_flag",
                "period_value": flag,
                "n_eval": int(len(group)),
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "r2": metrics["r2"],
            }
        )

    return rows


def summarize_model_results(fold_df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        fold_df.groupby(
            [
                "horizon_hours",
                "feature_variant",
                "variant_description",
                "model_name",
                "feature_count",
                "added_feature_count",
                "target_column",
                "evaluation_protocol",
                "rolling_splits",
                "initial_train_ratio",
            ],
            as_index=False,
        )
        .agg(
            fold_count=("fold", "count"),
            total_test_rows=("test_rows", "sum"),
            mean_train_rows=("train_rows", "mean"),
            mean_test_rows=("test_rows", "mean"),
            mae=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            r2=("r2", "mean"),
            r2_std=("r2", "std"),
        )
        .sort_values(["horizon_hours", "feature_variant", "rmse", "mae", "r2"], ascending=[True, True, True, True, False])
        .reset_index(drop=True)
    )

    return summary


def select_best_models(summary_df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for (horizon, variant), group in summary_df.groupby(["horizon_hours", "feature_variant"]):
        best = group.sort_values(["rmse", "mae", "r2"], ascending=[True, True, False]).iloc[0].to_dict()
        rows.append(best)

    return pd.DataFrame(rows).sort_values(["horizon_hours", "rmse", "mae", "r2"], ascending=[True, True, True, False]).reset_index(drop=True)


def summarize_period_results(period_df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        period_df.groupby(
            [
                "horizon_hours",
                "feature_variant",
                "variant_description",
                "model_name",
                "period_type",
                "period_value",
                "evaluation_protocol",
                "rolling_splits",
                "initial_train_ratio",
            ],
            as_index=False,
        )
        .agg(
            fold_count=("fold", "count"),
            n_eval=("n_eval", "sum"),
            mae=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            r2=("r2", "mean"),
            r2_std=("r2", "std"),
        )
        .sort_values(["horizon_hours", "feature_variant", "model_name", "period_type", "period_value"])
        .reset_index(drop=True)
    )

    return summary


def build_best_period_summary(
    *,
    period_summary_df: pd.DataFrame,
    best_summary_df: pd.DataFrame,
) -> pd.DataFrame:
    if period_summary_df.empty or best_summary_df.empty:
        return pd.DataFrame()

    keys = best_summary_df[["horizon_hours", "feature_variant", "model_name"]].drop_duplicates()

    merged = period_summary_df.merge(
        keys,
        on=["horizon_hours", "feature_variant", "model_name"],
        how="inner",
    )

    return merged.sort_values(["horizon_hours", "feature_variant", "period_type", "period_value"]).reset_index(drop=True)


def lookup_period_rmse(
    best_period_df: pd.DataFrame,
    *,
    horizon_hours: int,
    feature_variant: str,
    model_name: str,
    period_type: str,
    period_value: str,
) -> float | None:
    rows = best_period_df[
        (best_period_df["horizon_hours"] == horizon_hours)
        & (best_period_df["feature_variant"] == feature_variant)
        & (best_period_df["model_name"] == model_name)
        & (best_period_df["period_type"] == period_type)
        & (best_period_df["period_value"].astype(str) == str(period_value))
    ]

    if rows.empty:
        return None

    return safe_float(rows.iloc[0]["rmse"])


def build_variant_comparison_summary(
    *,
    best_summary_df: pd.DataFrame,
    best_period_df: pd.DataFrame,
    high_pm25_threshold: float,
) -> pd.DataFrame:
    rows = []
    high_flag = f"pm25_ge_{high_pm25_threshold:g}"

    for horizon, horizon_group in best_summary_df.groupby("horizon_hours"):
        current_rows = horizon_group[horizon_group["feature_variant"] == CURRENT_VARIANT_NAME]

        if current_rows.empty:
            continue

        current = current_rows.iloc[0]
        current_winter_rmse = lookup_period_rmse(
            best_period_df,
            horizon_hours=int(horizon),
            feature_variant=CURRENT_VARIANT_NAME,
            model_name=current["model_name"],
            period_type="season",
            period_value="Winter",
        )
        current_high_rmse = lookup_period_rmse(
            best_period_df,
            horizon_hours=int(horizon),
            feature_variant=CURRENT_VARIANT_NAME,
            model_name=current["model_name"],
            period_type="high_pm25_flag",
            period_value=high_flag,
        )

        for _, row in horizon_group.iterrows():
            winter_rmse = lookup_period_rmse(
                best_period_df,
                horizon_hours=int(horizon),
                feature_variant=row["feature_variant"],
                model_name=row["model_name"],
                period_type="season",
                period_value="Winter",
            )
            high_rmse = lookup_period_rmse(
                best_period_df,
                horizon_hours=int(horizon),
                feature_variant=row["feature_variant"],
                model_name=row["model_name"],
                period_type="high_pm25_flag",
                period_value=high_flag,
            )

            rows.append(
                {
                    "horizon_hours": int(horizon),
                    "feature_variant": row["feature_variant"],
                    "variant_description": row["variant_description"],
                    "selected_model_name": row["model_name"],
                    "feature_count": int(row["feature_count"]),
                    "added_feature_count": int(row["added_feature_count"]),
                    "overall_mae": row["mae"],
                    "overall_rmse": row["rmse"],
                    "overall_r2": row["r2"],
                    "winter_rmse": winter_rmse,
                    "high_pm25_rmse": high_rmse,
                    "delta_overall_rmse_vs_current": row["rmse"] - current["rmse"],
                    "delta_winter_rmse_vs_current": (
                        winter_rmse - current_winter_rmse
                        if winter_rmse is not None and current_winter_rmse is not None
                        else None
                    ),
                    "delta_high_pm25_rmse_vs_current": (
                        high_rmse - current_high_rmse
                        if high_rmse is not None and current_high_rmse is not None
                        else None
                    ),
                    "evaluation_protocol": row["evaluation_protocol"],
                    "rolling_splits": row["rolling_splits"],
                    "initial_train_ratio": row["initial_train_ratio"],
                }
            )

    comparison = pd.DataFrame(rows)

    if comparison.empty:
        return comparison

    return comparison.sort_values(
        ["horizon_hours", "overall_rmse", "winter_rmse", "high_pm25_rmse"],
        ascending=[True, True, True, True],
    ).reset_index(drop=True)


def evaluate_ablation(
    *,
    horizons: list[int],
    rolling_splits: int,
    initial_train_ratio: float,
    high_pm25_threshold: float,
    low_wind_threshold: float,
    high_humidity_threshold: float,
    cold_temperature_threshold: float,
    high_pressure_threshold: float,
    selected_models: list[str] | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_df = load_processed_dataset(PROCESSED_DATA_PATH)

    fold_rows: list[dict[str, Any]] = []
    period_rows: list[dict[str, Any]] = []

    variants = list(VARIANT_DESCRIPTIONS.keys())

    for horizon_hours in horizons:
        print("\n" + "=" * 70)
        print(f"SEASONAL FEATURE ABLATION: {horizon_hours}h horizon")
        print("=" * 70)

        current_df, _, _, current_feature_columns, _ = build_variant_training_data(
            raw_df,
            horizon_hours=horizon_hours,
            variant_name=CURRENT_VARIANT_NAME,
            low_wind_threshold=low_wind_threshold,
            high_humidity_threshold=high_humidity_threshold,
            cold_temperature_threshold=cold_temperature_threshold,
            high_pressure_threshold=high_pressure_threshold,
        )
        current_feature_count = len(current_feature_columns)

        for variant_name in variants:
            featured_df, X, y, feature_columns, target_column = build_variant_training_data(
                raw_df,
                horizon_hours=horizon_hours,
                variant_name=variant_name,
                low_wind_threshold=low_wind_threshold,
                high_humidity_threshold=high_humidity_threshold,
                cold_temperature_threshold=cold_temperature_threshold,
                high_pressure_threshold=high_pressure_threshold,
            )

            feature_count = len(feature_columns)
            added_feature_count = feature_count - current_feature_count

            print(f"\nVariant: {variant_name}")
            print(f"Usable rows: {len(featured_df)}")
            print(f"Feature count: {feature_count}")
            print(f"Added features vs current: {added_feature_count}")

            splits = rolling_origin_splits(
                len(featured_df),
                n_splits=rolling_splits,
                initial_train_ratio=initial_train_ratio,
            )

            for fold, train_end, test_end in splits:
                X_train = X.iloc[:train_end]
                y_train = y.iloc[:train_end]
                X_test = X.iloc[train_end:test_end]
                y_test = y.iloc[train_end:test_end]
                featured_test = featured_df.iloc[train_end:test_end].reset_index(drop=True)

                models = get_candidate_models()

                if selected_models:
                    models = {
                        name: model
                        for name, model in models.items()
                        if name in selected_models
                    }

                if not models:
                    raise ValueError("No candidate models selected for evaluation.")

                print(
                    f"Fold {fold}: train={len(X_train)}, test={len(X_test)}, "
                    f"test {featured_test.iloc[0]['datetime']} -> {featured_test.iloc[-1]['datetime']}"
                )

                for model_name, model in models.items():
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)
                    metrics = calculate_metrics(y_test, y_pred)

                    eval_df = build_eval_frame(
                        featured_df=featured_test,
                        y_true=y_test,
                        y_pred=y_pred,
                        horizon_hours=horizon_hours,
                        high_pm25_threshold=high_pm25_threshold,
                    )

                    base_row = {
                        "horizon_hours": horizon_hours,
                        "feature_variant": variant_name,
                        "variant_description": VARIANT_DESCRIPTIONS[variant_name],
                        "model_name": model_name,
                        "fold": fold,
                        "feature_count": feature_count,
                        "added_feature_count": added_feature_count,
                        "target_column": target_column,
                        "train_rows": int(len(X_train)),
                        "test_rows": int(len(X_test)),
                        "anchor_train_start_datetime": featured_df.iloc[0]["datetime"],
                        "anchor_train_end_datetime": featured_df.iloc[train_end - 1]["datetime"],
                        "anchor_test_start_datetime": featured_df.iloc[train_end]["datetime"],
                        "anchor_test_end_datetime": featured_df.iloc[test_end - 1]["datetime"],
                        "target_test_start_datetime": eval_df["target_datetime"].min(),
                        "target_test_end_datetime": eval_df["target_datetime"].max(),
                        "evaluation_protocol": "rolling_origin_feature_ablation",
                        "rolling_splits": rolling_splits,
                        "initial_train_ratio": initial_train_ratio,
                    }

                    fold_rows.append(
                        {
                            **base_row,
                            "mae": metrics["mae"],
                            "rmse": metrics["rmse"],
                            "r2": metrics["r2"],
                        }
                    )

                    period_rows.extend(
                        build_period_rows(
                            eval_df=eval_df,
                            base_row=base_row,
                        )
                    )

                    print(
                        f"  {model_name:<22} "
                        f"MAE={metrics['mae']:.4f} "
                        f"RMSE={metrics['rmse']:.4f} "
                        f"R2={metrics['r2']:.4f}"
                    )

    return pd.DataFrame(fold_rows), pd.DataFrame(period_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare seasonal, PM-trend, and stagnation-aware feature variants with rolling-origin evaluation."
    )

    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=DEFAULT_HORIZONS,
        help="Forecast horizons to evaluate. Example: --horizons 1 3 6",
    )

    parser.add_argument(
        "--rolling-splits",
        type=int,
        default=DEFAULT_ROLLING_SPLITS,
        help=f"Number of rolling-origin folds. Default: {DEFAULT_ROLLING_SPLITS}.",
    )

    parser.add_argument(
        "--initial-train-ratio",
        type=float,
        default=DEFAULT_INITIAL_TRAIN_RATIO,
        help=f"Initial training ratio. Default: {DEFAULT_INITIAL_TRAIN_RATIO}.",
    )

    parser.add_argument(
        "--high-pm25-threshold",
        type=float,
        default=DEFAULT_HIGH_PM25_THRESHOLD,
        help=f"High-pollution threshold. Default: {DEFAULT_HIGH_PM25_THRESHOLD}.",
    )

    parser.add_argument(
        "--low-wind-threshold",
        type=float,
        default=DEFAULT_LOW_WIND_THRESHOLD,
        help=f"Low-wind threshold. Default: {DEFAULT_LOW_WIND_THRESHOLD}.",
    )

    parser.add_argument(
        "--high-humidity-threshold",
        type=float,
        default=DEFAULT_HIGH_HUMIDITY_THRESHOLD,
        help=f"High-humidity threshold. Default: {DEFAULT_HIGH_HUMIDITY_THRESHOLD}.",
    )

    parser.add_argument(
        "--cold-temperature-threshold",
        type=float,
        default=DEFAULT_COLD_TEMPERATURE_THRESHOLD,
        help=f"Cold-temperature threshold. Default: {DEFAULT_COLD_TEMPERATURE_THRESHOLD}.",
    )

    parser.add_argument(
        "--high-pressure-threshold",
        type=float,
        default=DEFAULT_HIGH_PRESSURE_THRESHOLD,
        help=f"High-pressure threshold. Default: {DEFAULT_HIGH_PRESSURE_THRESHOLD}.",
    )

    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help='Optional model names to evaluate. Example: --models "Gradient Boosting" "Extra Trees"',
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory where ablation CSV outputs should be saved.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    horizons = sorted(set(args.horizons))

    if args.rolling_splits < 2:
        raise ValueError("--rolling-splits must be at least 2.")

    if not 0.1 <= args.initial_train_ratio < 1.0:
        raise ValueError("--initial-train-ratio must be between 0.1 and 1.0.")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    fold_df, period_df = evaluate_ablation(
        horizons=horizons,
        rolling_splits=args.rolling_splits,
        initial_train_ratio=args.initial_train_ratio,
        high_pm25_threshold=args.high_pm25_threshold,
        low_wind_threshold=args.low_wind_threshold,
        high_humidity_threshold=args.high_humidity_threshold,
        cold_temperature_threshold=args.cold_temperature_threshold,
        high_pressure_threshold=args.high_pressure_threshold,
        selected_models=args.models,
    )

    model_summary_df = summarize_model_results(fold_df)
    best_summary_df = select_best_models(model_summary_df)
    period_summary_df = summarize_period_results(period_df)
    best_period_df = build_best_period_summary(
        period_summary_df=period_summary_df,
        best_summary_df=best_summary_df,
    )
    comparison_df = build_variant_comparison_summary(
        best_summary_df=best_summary_df,
        best_period_df=best_period_df,
        high_pm25_threshold=args.high_pm25_threshold,
    )

    fold_path = args.output_dir / "rolling_origin_seasonal_feature_ablation_all_folds.csv"
    model_summary_path = args.output_dir / "rolling_origin_seasonal_feature_ablation_model_summary.csv"
    best_summary_path = args.output_dir / "rolling_origin_seasonal_feature_ablation_best_summary.csv"
    period_summary_path = args.output_dir / "rolling_origin_seasonal_feature_ablation_period_summary.csv"
    best_period_path = args.output_dir / "rolling_origin_seasonal_feature_ablation_best_period_summary.csv"
    comparison_path = args.output_dir / "rolling_origin_seasonal_feature_ablation_comparison.csv"

    fold_df.to_csv(fold_path, index=False)
    model_summary_df.to_csv(model_summary_path, index=False)
    best_summary_df.to_csv(best_summary_path, index=False)
    period_summary_df.to_csv(period_summary_path, index=False)
    best_period_df.to_csv(best_period_path, index=False)
    comparison_df.to_csv(comparison_path, index=False)

    print("\n" + "=" * 70)
    print("SEASONAL FEATURE ABLATION BEST-VARIANT COMPARISON")
    print("=" * 70)

    if comparison_df.empty:
        print("No comparison rows generated.")
    else:
        display_cols = [
            "horizon_hours",
            "feature_variant",
            "selected_model_name",
            "feature_count",
            "overall_rmse",
            "winter_rmse",
            "high_pm25_rmse",
            "delta_overall_rmse_vs_current",
            "delta_winter_rmse_vs_current",
            "delta_high_pm25_rmse_vs_current",
        ]
        print(comparison_df[display_cols].to_string(index=False))

    print("\nSaved fold-level ablation results to:", fold_path)
    print("Saved model summary to:", model_summary_path)
    print("Saved best-model summary to:", best_summary_path)
    print("Saved period summary to:", period_summary_path)
    print("Saved best-period summary to:", best_period_path)
    print("Saved comparison summary to:", comparison_path)


if __name__ == "__main__":
    main()