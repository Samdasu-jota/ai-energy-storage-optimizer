"""
XGBoost electricity price forecaster.

Strategy:
  - One XGBoost model per forecast horizon (direct multi-step strategy)
  - Features: lag prices, rolling stats, calendar, demand/solar exogenous inputs
  - Walk-forward cross-validation for evaluation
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


class PriceForecaster(BaseForecaster):
    """
    Multi-horizon XGBoost price forecaster.

    Parameters
    ----------
    forecast_horizons : list[int]
        Steps ahead to forecast (e.g. [1, 4, 8, 24] at 15-min resolution).
    xgb_params : dict
        XGBoost hyperparameters passed to XGBRegressor.
    lag_steps : list[int]
        Lag timesteps for feature engineering.
    rolling_windows : list[int]
        Rolling window sizes for feature engineering.
    """

    def __init__(
        self,
        forecast_horizons: List[int] | None = None,
        xgb_params: Dict | None = None,
        lag_steps: List[int] | None = None,
        rolling_windows: List[int] | None = None,
    ):
        super().__init__(name="PriceForecaster")
        self.forecast_horizons = forecast_horizons or [1, 4, 8, 12, 24, 48]
        self.xgb_params = xgb_params or {
            "n_estimators": 300,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 3,
            "tree_method": "hist",
            "verbosity": 0,
        }
        self.feature_engineer = FeatureEngineer(
            lag_steps=lag_steps or [1, 2, 4, 8, 12, 24, 48, 96],
            rolling_windows=rolling_windows or [4, 12, 24, 96],
        )
        self._model: MultiOutputRegressor | None = None
        self._feature_cols: List[str] = []

    # ------------------------------------------------------------------
    # BaseForecaster interface
    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> "PriceForecaster":
        """
        Fit on a feature-engineered DataFrame containing 'price_per_mwh'.
        """
        df_feat = self.feature_engineer.fit_transform(df)
        X, y = self._build_Xy(df_feat)

        base = XGBRegressor(**self.xgb_params)
        self._model = MultiOutputRegressor(base, n_jobs=-1)
        self._model.fit(X, y)
        self._is_fitted = True
        logger.info(
            "PriceForecaster fitted: %d samples, %d features, %d horizons",
            len(X),
            X.shape[1],
            len(self.forecast_horizons),
        )
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """One-step-ahead forecast (horizon=1). Returns shape (n,)."""
        self._check_fitted()
        df_feat = self.feature_engineer.transform(df)
        X = df_feat[self._feature_cols].fillna(0.0).values
        preds = self._model.predict(X)      # shape (n, n_horizons)
        return preds[:, 0]                  # return h=1 column

    def predict_horizon(self, df: pd.DataFrame, horizon: int) -> np.ndarray:
        """
        Forecast `horizon` steps from the last row of df.

        Returns shape (horizon,).
        """
        self._check_fitted()
        df_feat = self.feature_engineer.transform(df)
        last_row = df_feat[self._feature_cols].fillna(0.0).iloc[[-1]]
        preds = self._model.predict(last_row)[0]   # shape (n_horizons,)

        # If horizon ≤ max trained horizon, slice stored predictions
        max_h = max(self.forecast_horizons)
        if horizon <= max_h:
            # Interpolate between trained horizons
            return self._interpolate_to_horizon(preds, horizon)
        else:
            # Repeat last known value (conservative fallback)
            full = self._interpolate_to_horizon(preds, max_h)
            pad = np.full(horizon - max_h, full[-1])
            return np.concatenate([full, pad])

    def predict_prices(self, df: pd.DataFrame, horizon: int) -> np.ndarray:
        """Convenience alias for predict_horizon used by MPC controller."""
        return self.predict_horizon(df, horizon)

    # ------------------------------------------------------------------
    # Walk-forward cross-validation
    # ------------------------------------------------------------------

    def walk_forward_cv(
        self, df: pd.DataFrame, n_splits: int = 5, test_days: int = 7
    ) -> pd.DataFrame:
        """
        Walk-forward validation.

        Returns a DataFrame with columns: [split, mae, rmse, mape].
        """
        from src.forecasting.evaluator import ForecastEvaluator

        records = []
        steps_per_day = 96  # 15-min data
        test_steps = test_days * steps_per_day

        df_feat = self.feature_engineer.fit_transform(df)
        n = len(df_feat)
        min_train = max(steps_per_day * 60, n - n_splits * test_steps)

        for split in range(n_splits):
            train_end = min_train + split * test_steps
            test_end = train_end + test_steps
            if test_end > n:
                break

            train = df_feat.iloc[:train_end]
            test = df_feat.iloc[train_end:test_end]

            X_tr, y_tr = self._build_Xy(train)
            X_te, y_te = self._build_Xy(test)

            base = XGBRegressor(**self.xgb_params)
            m = MultiOutputRegressor(base, n_jobs=-1)
            m.fit(X_tr, y_tr)
            preds = m.predict(X_te)[:, 0]   # h=1 column

            actuals = y_te[:, 0]
            metrics = ForecastEvaluator.metrics(actuals, preds)
            metrics["split"] = split + 1
            records.append(metrics)
            logger.info("CV split %d/%d — MAE=%.2f, MAPE=%.1f%%",
                        split + 1, n_splits, metrics["mae"], metrics["mape"])

        return pd.DataFrame(records)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_Xy(self, df: pd.DataFrame):
        """Build feature matrix X and multi-output target matrix y."""
        feature_cols = FeatureEngineer.get_feature_columns(df)
        # Include derived numeric columns as features
        extra = [c for c in ["solar_capacity_factor", "renewable_penetration",
                              "net_load_mw", "price_dollar_kwh"] if c in df.columns]
        all_feat_cols = feature_cols + extra
        self._feature_cols = all_feat_cols

        X = df[all_feat_cols].fillna(0.0).values

        # Build multi-output targets: price shifted by each horizon
        y_cols = []
        for h in self.forecast_horizons:
            col = df["price_per_mwh"].shift(-h)
            y_cols.append(col)
        y = pd.concat(y_cols, axis=1).dropna()

        # Align X with y (drop last max_horizon rows)
        max_h = max(self.forecast_horizons)
        X = X[: len(X) - max_h]
        return X, y.values

    def _interpolate_to_horizon(self, preds: np.ndarray, horizon: int) -> np.ndarray:
        """
        Linearly interpolate stored multi-horizon predictions to fill
        a contiguous sequence of length `horizon`.
        """
        result = np.interp(
            np.arange(1, horizon + 1),
            self.forecast_horizons,
            preds[: len(self.forecast_horizons)],
        )
        return result
