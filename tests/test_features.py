from __future__ import annotations

import pandas as pd
import pytest

from src.features import (
    build_features,
    get_feature_columns,
    get_target_column,
    prepare_training_data,
)


def make_hourly_pm25_frame(periods: int = 40, start: str = "2024-01-01 00:00:00") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "datetime": pd.date_range(start=start, periods=periods, freq="h"),
            "pm25": [float(i) for i in range(periods)],
        }
    )


def test_target_column_name_requires_positive_horizon() -> None:
    assert get_target_column(1) == "target_pm25_t_plus_1h"
    assert get_target_column(3) == "target_pm25_t_plus_3h"
    assert get_target_column(6) == "target_pm25_t_plus_6h"

    with pytest.raises(ValueError, match="horizon_hours must be at least 1"):
        get_target_column(0)


def test_target_shift_matches_future_hour() -> None:
    df = make_hourly_pm25_frame(periods=10)

    featured = build_features(
        df,
        horizon_hours=3,
        include_target=True,
        dropna=False,
        align_weather_to_target=True,
    )

    row_time_0 = featured.loc[featured["datetime"] == pd.Timestamp("2024-01-01 00:00:00")].iloc[0]
    row_time_4 = featured.loc[featured["datetime"] == pd.Timestamp("2024-01-01 04:00:00")].iloc[0]

    assert row_time_0["target_pm25_t_plus_3h"] == 3.0
    assert row_time_4["target_pm25_t_plus_3h"] == 7.0


def test_lag_features_do_not_jump_across_missing_hours() -> None:
    # There is no 02:00 row in the input. build_features should reindex to a
    # complete hourly timeline, so the lag at 03:00 must refer to 02:00, not 01:00.
    df = pd.DataFrame(
        {
            "datetime": pd.to_datetime(
                [
                    "2024-01-01 00:00:00",
                    "2024-01-01 01:00:00",
                    "2024-01-01 03:00:00",
                ]
            ),
            "pm25": [10.0, 20.0, 40.0],
        }
    )

    featured = build_features(
        df,
        horizon_hours=1,
        include_target=True,
        dropna=False,
        align_weather_to_target=True,
    )

    missing_row = featured.loc[featured["datetime"] == pd.Timestamp("2024-01-01 02:00:00")].iloc[0]
    row_03 = featured.loc[featured["datetime"] == pd.Timestamp("2024-01-01 03:00:00")].iloc[0]

    assert pd.isna(missing_row["pm25"])
    assert pd.isna(row_03["pm25_lag1"])
    assert row_03["pm25_lag3"] == 10.0


def test_rolling_features_use_only_previous_hours() -> None:
    df = make_hourly_pm25_frame(periods=10)

    featured = build_features(
        df,
        horizon_hours=1,
        include_target=True,
        dropna=False,
        align_weather_to_target=True,
    )

    row_03 = featured.loc[featured["datetime"] == pd.Timestamp("2024-01-01 03:00:00")].iloc[0]

    # pm25_roll3 at 03:00 should be mean of 00:00, 01:00, 02:00 = (0 + 1 + 2) / 3
    # It must not include current value at 03:00.
    assert row_03["pm25_roll3"] == pytest.approx(1.0)


def test_prepare_training_data_excludes_non_features_and_targets() -> None:
    df = make_hourly_pm25_frame(periods=60)

    featured_df, X, y, feature_columns, target_column = prepare_training_data(
        df,
        horizon_hours=6,
    )

    assert not featured_df.empty
    assert not X.empty
    assert not y.empty

    assert target_column == "target_pm25_t_plus_6h"
    assert target_column not in feature_columns
    assert "datetime" not in feature_columns
    assert "pm25" in feature_columns
    assert list(X.columns) == feature_columns
    assert len(X) == len(y) == len(featured_df)


def test_get_feature_columns_excludes_raw_wind_direction_but_keeps_cyclic_encoding() -> None:
    df = make_hourly_pm25_frame(periods=60)
    df["wind_direction_10m"] = 90.0

    featured = build_features(
        df,
        horizon_hours=1,
        include_target=True,
        dropna=True,
        align_weather_to_target=True,
    )
    feature_columns = get_feature_columns(featured)

    assert "wind_direction_10m" not in feature_columns
    assert "wind_dir_sin" in feature_columns
    assert "wind_dir_cos" in feature_columns
