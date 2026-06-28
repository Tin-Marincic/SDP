from __future__ import annotations

import pytest

from src.train_model import (
    validate_rolling_origin_settings,
    rolling_origin_splits,
)


def test_rolling_origin_splits_are_chronological_and_expanding() -> None:
    splits = rolling_origin_splits(
        100,
        n_splits=5,
        initial_train_ratio=0.60,
    )

    assert len(splits) == 5
    assert splits[0] == (1, 60, 68)
    assert splits[-1] == (5, 92, 100)

    previous_test_end = None

    for fold_number, train_end, test_end in splits:
        assert fold_number >= 1
        assert train_end > 0
        assert test_end > train_end

        if previous_test_end is not None:
            # Expanding-window behavior: each new training window includes all rows
            # up to the previous test window.
            assert train_end == previous_test_end

        previous_test_end = test_end


def test_rolling_origin_rejects_too_few_rows() -> None:
    with pytest.raises(ValueError, match="Not enough usable rows"):
        validate_rolling_origin_settings(
            n_rows=9,
            n_splits=5,
            initial_train_ratio=0.60,
        )


def test_rolling_origin_rejects_invalid_split_count() -> None:
    with pytest.raises(ValueError, match="rolling_splits must be at least 2"):
        validate_rolling_origin_settings(
            n_rows=100,
            n_splits=1,
            initial_train_ratio=0.60,
        )


def test_rolling_origin_rejects_invalid_initial_train_ratio() -> None:
    with pytest.raises(ValueError, match="initial_train_ratio must be between"):
        validate_rolling_origin_settings(
            n_rows=100,
            n_splits=5,
            initial_train_ratio=0.99,
        )


def test_rolling_origin_rejects_not_enough_remaining_rows() -> None:
    with pytest.raises(ValueError, match="Not enough remaining rows"):
        validate_rolling_origin_settings(
            n_rows=20,
            n_splits=10,
            initial_train_ratio=0.90,
        )
