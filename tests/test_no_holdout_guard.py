from __future__ import annotations

import pytest

from src.features import time_based_train_test_split


def test_time_based_holdout_split_is_disabled() -> None:
    with pytest.raises(RuntimeError, match="deprecated and disabled"):
        time_based_train_test_split(None, None, train_ratio=0.8)
