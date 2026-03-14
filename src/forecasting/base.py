"""
Abstract base class for all forecasting models.
Enforces a consistent fit / predict interface across XGBoost, Prophet, etc.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


class BaseForecaster(ABC):
    """
    Base interface for energy time-series forecasters.

    Subclasses must implement `fit` and `predict`.
    Serialization (save/load) is provided here via joblib.
    """

    def __init__(self, name: str):
        self.name = name
        self._is_fitted = False

    @abstractmethod
    def fit(self, df: pd.DataFrame) -> "BaseForecaster":
        """
        Train the model on a historical DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            Must contain at least 'timestamp' and the target column.

        Returns
        -------
        self
        """

    @abstractmethod
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """
        Generate forecasts.

        Parameters
        ----------
        df : pd.DataFrame
            Feature DataFrame for the forecast period.

        Returns
        -------
        np.ndarray
            Shape (n_timesteps,) — one-step-ahead point forecast.
        """

    @abstractmethod
    def predict_horizon(
        self, df: pd.DataFrame, horizon: int
    ) -> np.ndarray:
        """
        Multi-step ahead forecast.

        Parameters
        ----------
        df : pd.DataFrame
            Feature DataFrame. The last row is treated as 'now'.
        horizon : int
            Number of future timesteps to forecast.

        Returns
        -------
        np.ndarray
            Shape (horizon,).
        """

    def save(self, path: str | Path) -> None:
        """Serialize the fitted model to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "BaseForecaster":
        """Deserialize a fitted model from disk."""
        return joblib.load(Path(path))

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError(f"{self.name} has not been fitted yet. Call fit() first.")

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r}, fitted={self._is_fitted})"
