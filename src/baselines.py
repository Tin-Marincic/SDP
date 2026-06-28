from __future__ import annotations

import numpy as np
import pandas as pd

PERSISTENCE_MODEL_NAME = "Persistence Baseline"


class PersistenceRegressor:
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "PersistenceRegressor":
        if "pm25" not in X.columns:
            raise ValueError("Persistence baseline requires the current 'pm25' value.")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if "pm25" not in X.columns:
            raise ValueError("Persistence baseline requires the current 'pm25' value.")
        return pd.to_numeric(X["pm25"], errors="coerce").to_numpy(dtype=float)