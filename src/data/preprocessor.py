"""
Preprocessor: clean, validate, and resample raw energy DataFrames.

Steps applied:
  1. Ensure monotonic timestamp index at target frequency
  2. Remove duplicates
  3. Clip price outliers (cap at 5th/95th percentile extremes × factor)
  4. Interpolate short gaps (≤ 2h)
  5. Drop remaining NaNs
  6. Add derived columns: price_dollar_kwh, solar_capacity_factor
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class Preprocessor:
    """
    Clean and normalize an energy time-series DataFrame.

    Parameters
    ----------
    freq : str
        Target resampling frequency, e.g. '15min' or '1h'.
    price_clip_factor : float
        Prices beyond (median ± price_clip_factor × IQR) are clipped.
    max_interp_gap : int
        Maximum consecutive missing timesteps to interpolate.
    """

    def __init__(
        self,
        freq: str = "15min",
        price_clip_factor: float = 10.0,
        max_interp_gap: int = 8,
    ):
        self.freq = freq
        self.price_clip_factor = price_clip_factor
        self.max_interp_gap = max_interp_gap

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean, resample, and enrich the DataFrame. Returns a new DataFrame."""
        df = df.copy()
        df = self._ensure_timestamp(df)
        df = self._remove_duplicates(df)
        df = self._resample(df)
        df = self._clip_prices(df)
        df = self._interpolate_gaps(df)
        df = df.dropna()
        df = self._add_derived_columns(df)
        logger.info(
            "Preprocessor output: %d rows, freq=%s, cols=%s",
            len(df),
            self.freq,
            list(df.columns),
        )
        return df.reset_index(drop=True)

    # ------------------------------------------------------------------
    # Steps
    # ------------------------------------------------------------------

    def _ensure_timestamp(self, df: pd.DataFrame) -> pd.DataFrame:
        if "timestamp" not in df.columns:
            raise ValueError("DataFrame must contain a 'timestamp' column.")
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df.sort_values("timestamp")

    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        n_before = len(df)
        df = df.drop_duplicates(subset="timestamp", keep="last")
        dropped = n_before - len(df)
        if dropped:
            logger.warning("Removed %d duplicate timestamps.", dropped)
        return df

    def _resample(self, df: pd.DataFrame) -> pd.DataFrame:
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        df = df.set_index("timestamp")[numeric_cols]
        df = df.resample(self.freq).mean()
        return df.reset_index()

    def _clip_prices(self, df: pd.DataFrame) -> pd.DataFrame:
        if "price_per_mwh" not in df.columns:
            return df
        p = df["price_per_mwh"]
        q25, q75 = p.quantile(0.25), p.quantile(0.75)
        iqr = q75 - q25
        lo = q25 - self.price_clip_factor * iqr
        hi = q75 + self.price_clip_factor * iqr
        clipped = (p < lo) | (p > hi)
        if clipped.any():
            logger.warning(
                "Clipping %d price outliers to [%.1f, %.1f] $/MWh.",
                clipped.sum(),
                lo,
                hi,
            )
        df["price_per_mwh"] = p.clip(lo, hi)
        return df

    def _interpolate_gaps(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.set_index("timestamp")
        numeric_cols = df.select_dtypes(include="number").columns
        df[numeric_cols] = df[numeric_cols].interpolate(
            method="time", limit=self.max_interp_gap
        )
        return df.reset_index()

    def _add_derived_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        if "price_per_mwh" in df.columns:
            df["price_dollar_kwh"] = df["price_per_mwh"] / 1000.0

        if "solar_mw" in df.columns and "demand_mw" in df.columns:
            # Approximate solar capacity factor (solar as % of peak solar in dataset)
            solar_peak = df["solar_mw"].quantile(0.99).clip(min=1.0)
            df["solar_capacity_factor"] = (df["solar_mw"] / solar_peak).clip(0.0, 1.0)

            df["renewable_penetration"] = np.where(
                df["demand_mw"] > 0,
                (df["solar_mw"] / df["demand_mw"]).clip(0.0, 1.0),
                0.0,
            )
        return df
