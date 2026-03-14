"""
Prophet solar generation forecaster.

Prophet handles:
  - Daily seasonality (solar follows the sun — very strong)
  - Weekly seasonality (weekday vs weekend grid patterns)
  - Optional clear-sky irradiance as external regressor

Note: Prophet requires the DataFrame columns to be named 'ds' and 'y'.
We handle the rename internally so the caller always uses our standard schema.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from .base import BaseForecaster

logger = logging.getLogger(__name__)


class SolarForecaster(BaseForecaster):
    """
    Prophet-based solar generation forecaster.

    Parameters
    ----------
    freq : str
        Pandas frequency string matching data resolution (e.g. '15min').
    changepoint_prior_scale : float
        Flexibility of the trend. Higher = more flexible.
    seasonality_prior_scale : float
        Flexibility of seasonality components.
    """

    def __init__(
        self,
        freq: str = "15min",
        changepoint_prior_scale: float = 0.05,
        seasonality_prior_scale: float = 10.0,
    ):
        super().__init__(name="SolarForecaster")
        self.freq = freq
        self.changepoint_prior_scale = changepoint_prior_scale
        self.seasonality_prior_scale = seasonality_prior_scale
        self._prophet_model = None

    def fit(self, df: pd.DataFrame) -> "SolarForecaster":
        """
        Fit Prophet on a DataFrame with 'timestamp' and 'solar_mw' columns.
        """
        try:
            from prophet import Prophet
        except ImportError as e:
            raise ImportError("prophet is required: pip install prophet") from e

        prophet_df = df[["timestamp", "solar_mw"]].copy()
        prophet_df = prophet_df.rename(columns={"timestamp": "ds", "solar_mw": "y"})
        prophet_df["y"] = prophet_df["y"].clip(lower=0.0)

        model = Prophet(
            changepoint_prior_scale=self.changepoint_prior_scale,
            seasonality_prior_scale=self.seasonality_prior_scale,
            daily_seasonality=True,
            weekly_seasonality=True,
            yearly_seasonality=False,
        )
        model.fit(prophet_df)
        self._prophet_model = model
        self._is_fitted = True
        logger.info("SolarForecaster fitted on %d rows.", len(prophet_df))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """One-step-ahead forecast for each row in df."""
        self._check_fitted()
        future = pd.DataFrame({"ds": pd.to_datetime(df["timestamp"])})
        forecast = self._prophet_model.predict(future)
        yhat = forecast["yhat"].clip(lower=0.0).values
        return yhat

    def predict_horizon(self, df: pd.DataFrame, horizon: int) -> np.ndarray:
        """
        Forecast `horizon` steps ahead from the last timestamp in df.
        """
        self._check_fitted()
        last_ts = pd.to_datetime(df["timestamp"].iloc[-1])
        freq_offset = pd.tseries.frequencies.to_offset(self.freq)
        future_timestamps = pd.date_range(
            start=last_ts + freq_offset,
            periods=horizon,
            freq=self.freq,
        )
        future = pd.DataFrame({"ds": future_timestamps})
        forecast = self._prophet_model.predict(future)
        return forecast["yhat"].clip(lower=0.0).values

    def predict_with_uncertainty(
        self, df: pd.DataFrame, horizon: int
    ) -> pd.DataFrame:
        """
        Returns forecast DataFrame with yhat, yhat_lower, yhat_upper columns.
        Useful for uncertainty-aware optimization.
        """
        self._check_fitted()
        last_ts = pd.to_datetime(df["timestamp"].iloc[-1])
        freq_offset = pd.tseries.frequencies.to_offset(self.freq)
        future_timestamps = pd.date_range(
            start=last_ts + freq_offset,
            periods=horizon,
            freq=self.freq,
        )
        future = pd.DataFrame({"ds": future_timestamps})
        forecast = self._prophet_model.predict(future)
        forecast[["yhat", "yhat_lower", "yhat_upper"]] = (
            forecast[["yhat", "yhat_lower", "yhat_upper"]].clip(lower=0.0)
        )
        return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]]
