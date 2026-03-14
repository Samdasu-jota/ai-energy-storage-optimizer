"""
XGBoost grid demand forecaster.

Demand is smoother and more predictable than price — a smaller model
with fewer lags works well here.
"""
from __future__ import annotations

import logging
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor

from .base import BaseForecaster
from src.data.features import FeatureEngineer

logger = logging.getLogger(__name__)


class DemandForecaster(BaseForecaster):
    """XGBoost multi-horizon demand forecaster."""

    def __init__(
        self,
        forecast_horizons: List[int] | None = None,
        xgb_params: Dict | None = None,
        lag_steps: List[int] | None = None,
        rolling_windows: List[int] | None = None,
    ):
        super().__init__(name="DemandForecaster")
        self.forecast_horizons = forecast_horizons or [1, 4, 8, 12, 24, 48]
        self.xgb_params = xgb_params or {
            "n_estimators": 200,
            "max_depth": 5,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "tree_method": "hist",
            "verbosity": 0,
        }
        self.feature_engineer = FeatureEngineer(
            lag_steps=lag_steps or [1, 2, 4, 8, 24, 48, 96],
            rolling_windows=rolling_windows or [4, 24, 96],
        )
        self._model: MultiOutputRegressor | None = None
        self._feature_cols: List[str] = []

    def fit(self, df: pd.DataFrame) -> "DemandForecaster":
        df_feat = self.feature_engineer.fit_transform(df)
        X, y = self._build_Xy(df_feat)
        base = XGBRegressor(**self.xgb_params)
        self._model = MultiOutputRegressor(base, n_jobs=-1)
        self._model.fit(X, y)
        self._is_fitted = True
        logger.info("DemandForecaster fitted: %d samples, %d features", len(X), X.shape[1])
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        df_feat = self.feature_engineer.transform(df)
        X = df_feat[self._feature_cols].fillna(0.0).values
        return self._model.predict(X)[:, 0]

    def predict_horizon(self, df: pd.DataFrame, horizon: int) -> np.ndarray:
        self._check_fitted()
        df_feat = self.feature_engineer.transform(df)
        last_row = df_feat[self._feature_cols].fillna(0.0).iloc[[-1]]
        preds = self._model.predict(last_row)[0]
        return np.interp(
            np.arange(1, horizon + 1),
            self.forecast_horizons,
            preds[: len(self.forecast_horizons)],
        )

    def _build_Xy(self, df: pd.DataFrame):
        feature_cols = FeatureEngineer.get_feature_columns(df)
        extra = [c for c in ["solar_capacity_factor", "price_per_mwh"] if c in df.columns]
        all_feat = feature_cols + extra
        self._feature_cols = all_feat
        X = df[all_feat].fillna(0.0).values
        y_cols = [df["demand_mw"].shift(-h) for h in self.forecast_horizons]
        y = pd.concat(y_cols, axis=1).dropna()
        max_h = max(self.forecast_horizons)
        return X[: len(X) - max_h], y.values
