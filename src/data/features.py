"""
Feature engineering for the forecasting models.

Generates:
  - Lag features: price/demand/solar at t-k
  - Rolling statistics: mean, std over multiple windows
  - Calendar features: hour, day-of-week, month, is_weekend, is_holiday
  - Interaction features: price × hour_sin, demand × solar
"""
from __future__ import annotations

import logging
from typing import List

import holidays
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Transform a cleaned energy DataFrame into model-ready features.

    Parameters
    ----------
    lag_steps : list[int]
        Timestep lags to compute for price, demand, and solar columns.
        At 15-min resolution: lag=4 → 1h ago, lag=96 → 24h ago.
    rolling_windows : list[int]
        Window sizes (in timesteps) for rolling mean and std.
    country : str
        ISO-3166 country code for holiday calendar (default 'US').
    """

    def __init__(
        self,
        lag_steps: List[int] | None = None,
        rolling_windows: List[int] | None = None,
        country: str = "US",
    ):
        self.lag_steps = lag_steps or [1, 2, 4, 8, 12, 24, 48, 96]
        self.rolling_windows = rolling_windows or [4, 12, 24, 96]
        self.country = country
        self._holiday_cal = holidays.country_holidays(country)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add all feature columns. Returns a new, wider DataFrame."""
        df = df.copy()
        df = self._calendar_features(df)
        df = self._lag_features(df)
        df = self._rolling_features(df)
        df = self._interaction_features(df)
        # Drop rows where lag features are NaN (start of series)
        max_lag = max(self.lag_steps) if self.lag_steps else 0
        max_roll = max(self.rolling_windows) if self.rolling_windows else 0
        burn_in = max(max_lag, max_roll)
        df = df.iloc[burn_in:].reset_index(drop=True)
        logger.info(
            "Feature engineering: %d rows × %d columns (burn-in=%d dropped)",
            len(df),
            len(df.columns),
            burn_in,
        )
        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Same as fit_transform but does NOT drop burn-in rows (use for inference)."""
        df = df.copy()
        df = self._calendar_features(df)
        df = self._lag_features(df)
        df = self._rolling_features(df)
        df = self._interaction_features(df)
        return df

    # ------------------------------------------------------------------
    # Feature groups
    # ------------------------------------------------------------------

    def _calendar_features(self, df: pd.DataFrame) -> pd.DataFrame:
        ts = pd.to_datetime(df["timestamp"])
        df["hour"] = ts.dt.hour
        df["minute"] = ts.dt.minute
        df["day_of_week"] = ts.dt.dayofweek          # 0=Monday
        df["month"] = ts.dt.month
        df["day_of_year"] = ts.dt.dayofyear
        df["week_of_year"] = ts.dt.isocalendar().week.astype(int)
        df["is_weekend"] = (ts.dt.dayofweek >= 5).astype(int)
        df["is_holiday"] = ts.dt.date.apply(
            lambda d: int(d in self._holiday_cal)
        )
        # Cyclical encoding of hour and day-of-week (avoids 23→0 discontinuity)
        df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
        df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
        df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
        return df

    def _lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        target_cols = [c for c in ["price_per_mwh", "demand_mw", "solar_mw"] if c in df.columns]
        for col in target_cols:
            for lag in self.lag_steps:
                df[f"{col}_lag{lag}"] = df[col].shift(lag)
        return df

    def _rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        target_cols = [c for c in ["price_per_mwh", "demand_mw"] if c in df.columns]
        for col in target_cols:
            for window in self.rolling_windows:
                df[f"{col}_rollmean{window}"] = (
                    df[col].shift(1).rolling(window, min_periods=window // 2).mean()
                )
                df[f"{col}_rollstd{window}"] = (
                    df[col].shift(1).rolling(window, min_periods=window // 2).std()
                )
        return df

    def _interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if "price_per_mwh" in df.columns:
            df["price_x_hour_sin"] = df["price_per_mwh"] * df.get("hour_sin", 0)
        if "demand_mw" in df.columns and "solar_mw" in df.columns:
            df["net_load_mw"] = df["demand_mw"] - df["solar_mw"]
        return df

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    @staticmethod
    def get_feature_columns(df: pd.DataFrame) -> List[str]:
        """Return all engineered feature column names (excludes raw targets)."""
        base_cols = {"timestamp", "price_per_mwh", "demand_mw", "solar_mw",
                     "price_dollar_kwh", "solar_capacity_factor", "renewable_penetration"}
        return [c for c in df.columns if c not in base_cols]
