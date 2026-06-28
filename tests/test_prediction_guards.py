from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import pytest

import src.predict_and_log as predict_and_log
from src.predict_and_log import (
    append_prediction_record,
    ensure_recent_inference_row,
    ensure_target_time_is_future,
)


def test_ensure_target_time_is_future_rejects_retrospective_prediction() -> None:
    prediction_made_at = datetime(2024, 1, 1, 12, 0, tzinfo=UTC)

    with pytest.raises(ValueError, match="retrospective/backfilled prediction"):
        ensure_target_time_is_future(
            target_time=pd.Timestamp("2024-01-01 11:00:00"),
            prediction_made_at_utc=prediction_made_at,
            horizon_hours=1,
            latest_actual_time=pd.Timestamp("2024-01-01 10:00:00"),
        )


def test_ensure_target_time_is_future_returns_positive_lead_time() -> None:
    prediction_made_at = datetime(2024, 1, 1, 12, 0, tzinfo=UTC)

    lead_hours = ensure_target_time_is_future(
        target_time=pd.Timestamp("2024-01-01 15:00:00"),
        prediction_made_at_utc=prediction_made_at,
        horizon_hours=3,
        latest_actual_time=pd.Timestamp("2024-01-01 12:00:00"),
    )

    assert lead_hours == pytest.approx(3.0)


def test_ensure_recent_inference_row_rejects_stale_valid_row() -> None:
    featured_df = pd.DataFrame(
        {
            "datetime": [pd.Timestamp("2024-01-01 00:00:00")],
            "pm25": [30.0],
        }
    )
    processed_df = pd.DataFrame(
        {
            "datetime": [
                pd.Timestamp("2024-01-01 00:00:00"),
                pd.Timestamp("2024-01-01 10:00:00"),
            ],
            "pm25": [30.0, 40.0],
        }
    )

    with pytest.raises(ValueError, match="latest valid inference row is stale"):
        ensure_recent_inference_row(
            featured_df=featured_df,
            processed_df=processed_df,
            horizon_hours=1,
            max_valid_row_staleness_hours=6,
        )


def test_ensure_recent_inference_row_accepts_recent_valid_row() -> None:
    featured_df = pd.DataFrame(
        {
            "datetime": [pd.Timestamp("2024-01-01 05:00:00")],
            "pm25": [30.0],
        }
    )
    processed_df = pd.DataFrame(
        {
            "datetime": [
                pd.Timestamp("2024-01-01 05:00:00"),
                pd.Timestamp("2024-01-01 10:00:00"),
            ],
            "pm25": [30.0, 40.0],
        }
    )

    latest_valid_time, latest_actual_time, staleness_hours = ensure_recent_inference_row(
        featured_df=featured_df,
        processed_df=processed_df,
        horizon_hours=1,
        max_valid_row_staleness_hours=6,
    )

    assert latest_valid_time == pd.Timestamp("2024-01-01 05:00:00")
    assert latest_actual_time == pd.Timestamp("2024-01-01 10:00:00")
    assert staleness_hours == pytest.approx(5.0)


def test_append_prediction_record_skips_duplicate_model_target_entries(tmp_path, monkeypatch) -> None:
    history_path = tmp_path / "prediction_history.csv"
    monkeypatch.setattr(predict_and_log, "PREDICTION_HISTORY_PATH", history_path)

    record = {
        "prediction_made_at_utc": "2024-01-01T12:00:00+00:00",
        "target_time": "2024-01-01T13:00:00",
        "horizon_hours": 1,
        "model_saved_at_utc": "2024-01-01T10:00:00+00:00",
        "model_name": "Gradient Boosting",
        "predicted_pm25": 42.0,
        "status": "pending_actual",
    }

    append_prediction_record(record)
    append_prediction_record(record)

    history = pd.read_csv(history_path)

    assert len(history) == 1
    assert history.iloc[0]["target_time"] == record["target_time"]


def test_mixed_timezone_prediction_timestamps_parse_without_nat() -> None:
    values = pd.Series(
        [
            "2026-05-27T04:09:17.688624",
            "2026-05-27T19:30:40.509047+00:00",
        ]
    )

    parsed = predict_and_log.parse_utc_naive_series(values)

    assert parsed.notna().all()
    assert parsed.iloc[0] == pd.Timestamp("2026-05-27 04:09:17.688624")
    assert parsed.iloc[1] == pd.Timestamp("2026-05-27 19:30:40.509047")
