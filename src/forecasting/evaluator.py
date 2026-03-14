"""
Forecast evaluation metrics and visualizations.

Metrics: MAE, RMSE, MAPE, sMAPE, coverage (for prediction intervals).
Plots: actual vs predicted, residuals, error distribution.
"""
from __future__ import annotations

import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ForecastEvaluator:
    """Compute and display forecast accuracy metrics."""

    @staticmethod
    def metrics(
        actuals: np.ndarray,
        predictions: np.ndarray,
        name: str = "model",
    ) -> Dict[str, float]:
        """
        Compute MAE, RMSE, MAPE, and sMAPE.

        Parameters
        ----------
        actuals : np.ndarray
            True values.
        predictions : np.ndarray
            Predicted values.
        name : str
            Label for logging.

        Returns
        -------
        dict with keys: mae, rmse, mape, smape
        """
        actuals = np.asarray(actuals, dtype=float)
        predictions = np.asarray(predictions, dtype=float)

        mae = np.mean(np.abs(actuals - predictions))
        rmse = np.sqrt(np.mean((actuals - predictions) ** 2))

        # MAPE — guard against zero actuals
        nonzero = actuals != 0
        if nonzero.sum() > 0:
            mape = np.mean(np.abs((actuals[nonzero] - predictions[nonzero]) / actuals[nonzero])) * 100
        else:
            mape = float("nan")

        # sMAPE — symmetric MAPE (handles zeros more gracefully)
        denom = (np.abs(actuals) + np.abs(predictions)) / 2
        safe = denom > 0
        smape = np.mean(np.abs(actuals[safe] - predictions[safe]) / denom[safe]) * 100 if safe.sum() > 0 else float("nan")

        result = {"mae": round(mae, 4), "rmse": round(rmse, 4),
                  "mape": round(mape, 2), "smape": round(smape, 2)}
        logger.info("[%s] MAE=%.2f  RMSE=%.2f  MAPE=%.1f%%", name, mae, rmse, mape)
        return result

    @staticmethod
    def coverage(
        actuals: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> float:
        """Fraction of actuals that fall within [lower, upper]."""
        actuals = np.asarray(actuals)
        return float(np.mean((actuals >= lower) & (actuals <= upper)))

    @staticmethod
    def summarize(
        actuals: np.ndarray,
        predictions: np.ndarray,
        model_name: str = "model",
    ) -> pd.DataFrame:
        """Return a tidy one-row summary DataFrame."""
        m = ForecastEvaluator.metrics(actuals, predictions, name=model_name)
        m["model"] = model_name
        m["n_samples"] = len(actuals)
        return pd.DataFrame([m])

    @staticmethod
    def residuals(actuals: np.ndarray, predictions: np.ndarray) -> np.ndarray:
        return np.asarray(actuals) - np.asarray(predictions)

    @staticmethod
    def plot_forecast(
        timestamps: pd.Series,
        actuals: np.ndarray,
        predictions: np.ndarray,
        title: str = "Forecast vs Actual",
        max_points: int = 500,
    ):
        """
        Plot actual vs predicted using plotly. Returns a plotly Figure.
        Only imports plotly when called so the rest of the package stays lightweight.
        """
        import plotly.graph_objects as go

        # Subsample for readability
        if len(actuals) > max_points:
            idx = np.linspace(0, len(actuals) - 1, max_points, dtype=int)
            timestamps = timestamps.iloc[idx]
            actuals = actuals[idx]
            predictions = predictions[idx]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=timestamps, y=actuals,
                                 mode="lines", name="Actual",
                                 line=dict(color="royalblue")))
        fig.add_trace(go.Scatter(x=timestamps, y=predictions,
                                 mode="lines", name="Predicted",
                                 line=dict(color="tomato", dash="dash")))
        fig.update_layout(
            title=title,
            xaxis_title="Time",
            yaxis_title="Value",
            template="plotly_white",
            legend=dict(orientation="h"),
        )
        return fig
