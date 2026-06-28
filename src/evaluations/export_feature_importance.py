from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import load


BASE_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = BASE_DIR / "models"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

DEFAULT_HORIZONS = [1, 3, 6]

OUTPUT_COMBINED_PATH = PROCESSED_DIR / "active_model_feature_importance_all_horizons.csv"
OUTPUT_TOP_FEATURES_PATH = PROCESSED_DIR / "active_model_top_features_summary.csv"


def get_model_path(horizon_hours: int) -> Path:
    return MODELS_DIR / f"current_model_h{horizon_hours}.pkl"


def get_metadata_path(horizon_hours: int) -> Path:
    return MODELS_DIR / f"model_metadata_h{horizon_hours}.json"


def get_horizon_output_path(horizon_hours: int) -> Path:
    return PROCESSED_DIR / f"active_model_feature_importance_h{horizon_hours}.csv"


def load_model_and_metadata(horizon_hours: int) -> tuple[Any, dict[str, Any]]:
    model_path = get_model_path(horizon_hours)
    metadata_path = get_metadata_path(horizon_hours)

    if not model_path.exists():
        raise FileNotFoundError(f"Missing active model file for {horizon_hours}h: {model_path}")

    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing metadata file for {horizon_hours}h: {metadata_path}")

    model = load(model_path)

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    return model, metadata


def normalize_importance(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)

    total = np.nansum(np.abs(values))

    if total == 0 or np.isnan(total):
        return np.zeros_like(values, dtype=float)

    return np.abs(values) / total


def get_model_native_importance(model: Any) -> tuple[np.ndarray, str, np.ndarray | None]:
    """
    Return:
    - importance scores
    - importance source label
    - optional signed coefficients

    For tree ensembles, feature_importances_ is used.
    For linear models, absolute coefficient magnitude is used as importance,
    while signed coefficients are also retained.
    """
    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
        return importances, "model_feature_importances_", None

    if hasattr(model, "coef_"):
        coefficients = np.asarray(model.coef_, dtype=float).reshape(-1)
        importances = np.abs(coefficients)
        return importances, "absolute_linear_coefficients", coefficients

    raise ValueError(
        f"Model type {type(model).__name__} does not expose feature_importances_ or coef_. "
        "Native feature-importance export is not available for this model."
    )


def extract_feature_importance_for_horizon(horizon_hours: int) -> pd.DataFrame:
    model, metadata = load_model_and_metadata(horizon_hours)

    feature_columns = metadata.get("feature_columns")
    if not feature_columns:
        raise ValueError(
            f"Metadata for {horizon_hours}h does not contain feature_columns."
        )

    importance_values, importance_source, signed_coefficients = get_model_native_importance(model)

    if len(importance_values) != len(feature_columns):
        raise ValueError(
            f"Feature importance length mismatch for {horizon_hours}h. "
            f"Model returned {len(importance_values)} values but metadata has "
            f"{len(feature_columns)} feature columns."
        )

    normalized = normalize_importance(importance_values)

    df = pd.DataFrame(
        {
            "horizon_hours": horizon_hours,
            "model_name": metadata.get("model_name", type(model).__name__),
            "model_saved_at_utc": metadata.get("saved_at_utc"),
            "feature": feature_columns,
            "importance_score": importance_values,
            "normalized_importance": normalized,
            "importance_percent": normalized * 100,
            "importance_source": importance_source,
            "interpretation_note": (
                "Model-native feature importance describes how the fitted model used "
                "features. It is not a causal effect estimate."
            ),
        }
    )

    if signed_coefficients is not None:
        df["signed_coefficient"] = signed_coefficients

    df = df.sort_values(
        ["importance_score", "feature"],
        ascending=[False, True],
    ).reset_index(drop=True)

    df["rank"] = np.arange(1, len(df) + 1)

    ordered_cols = [
        "horizon_hours",
        "rank",
        "model_name",
        "model_saved_at_utc",
        "feature",
        "importance_score",
        "normalized_importance",
        "importance_percent",
        "importance_source",
    ]

    if "signed_coefficient" in df.columns:
        ordered_cols.append("signed_coefficient")

    ordered_cols.append("interpretation_note")

    return df[ordered_cols]


def build_top_features_summary(all_importances: pd.DataFrame, top_n: int) -> pd.DataFrame:
    top = all_importances[all_importances["rank"] <= top_n].copy()

    if top.empty:
        return pd.DataFrame()

    summary = (
        top.groupby(["horizon_hours", "model_name"], as_index=False)
        .apply(
            lambda group: pd.Series(
                {
                    "top_n": top_n,
                    "top_features": ", ".join(group.sort_values("rank")["feature"].astype(str)),
                    "top_features_with_percent": "; ".join(
                        f"{row.feature} ({row.importance_percent:.2f}%)"
                        for row in group.sort_values("rank").itertuples()
                    ),
                    "top_n_cumulative_importance_percent": float(
                        group["importance_percent"].sum()
                    ),
                    "interpretation_note": (
                        "Top features are based on model-native importance from the final active model. "
                        "They should be interpreted as model usage patterns, not causal drivers."
                    ),
                }
            )
        )
        .reset_index(drop=True)
    )

    return summary


def export_feature_importance(
    *,
    horizons: list[int],
    top_n: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    all_frames: list[pd.DataFrame] = []

    for horizon in horizons:
        print(f"\nExporting feature importance for {horizon}h horizon...")

        importance_df = extract_feature_importance_for_horizon(horizon)
        output_path = get_horizon_output_path(horizon)

        importance_df.to_csv(output_path, index=False)
        all_frames.append(importance_df)

        print(f"Saved: {output_path}")
        print(
            importance_df[
                [
                    "rank",
                    "feature",
                    "importance_percent",
                    "importance_source",
                ]
            ]
            .head(top_n)
            .to_string(index=False)
        )

    if not all_frames:
        raise RuntimeError("No feature-importance outputs were generated.")

    all_importances = pd.concat(all_frames, ignore_index=True)
    all_importances.to_csv(OUTPUT_COMBINED_PATH, index=False)

    top_summary = build_top_features_summary(all_importances, top_n=top_n)
    top_summary.to_csv(OUTPUT_TOP_FEATURES_PATH, index=False)

    print("\nCombined feature-importance file:")
    print(OUTPUT_COMBINED_PATH)

    print("\nTop-feature summary:")
    print(OUTPUT_TOP_FEATURES_PATH)

    if not top_summary.empty:
        print("\nTOP-FEATURE SUMMARY")
        print(top_summary.to_string(index=False))

    return all_importances, top_summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export model-native feature importance for active PM2.5 forecast models."
    )

    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=DEFAULT_HORIZONS,
        help="Forecast horizons to export. Example: --horizons 1 3 6",
    )

    parser.add_argument(
        "--top-n",
        type=int,
        default=10,
        help="Number of top features to include in the summary table. Default: 10.",
    )

    args = parser.parse_args()

    if args.top_n < 1:
        raise ValueError("--top-n must be at least 1.")

    export_feature_importance(
        horizons=sorted(set(args.horizons)),
        top_n=args.top_n,
    )


if __name__ == "__main__":
    main()
