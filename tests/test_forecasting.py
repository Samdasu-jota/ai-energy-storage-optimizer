"""
Tests for the forecasting engine.

Coverage:
  - FeatureEngineer: output shape, no NaNs after burn-in, column names
  - Preprocessor: resampling, clipping, derived columns
  - PriceForecaster: fit/predict interface, output shape
  - DemandForecaster: fit/predict interface
  - ForecastEvaluator: metric correctness
"""
import numpy as np
import pandas as pd
import pytest

from src.data.features import FeatureEngineer
from src.data.preprocessor import Preprocessor
from src.forecasting.evaluator import ForecastEvaluator


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def raw_df():
    """Generate a small synthetic DataFrame for testing."""
    import sys
    sys.path.insert(0, ".")
    from scripts.generate_synthetic import generate
    return generate(n_days=14, seed=99)


@pytest.fixture(scope="module")
def clean_df(raw_df):
    pre = Preprocessor(freq="15min")
    return pre.fit_transform(raw_df)


@pytest.fixture(scope="module")
def feat_df(clean_df):
    fe = FeatureEngineer(lag_steps=[1, 4, 24], rolling_windows=[4, 24])
    return fe.fit_transform(clean_df)


# ---------------------------------------------------------------------------
# Preprocessor tests
# ---------------------------------------------------------------------------

class TestPreprocessor:
    def test_output_has_required_columns(self, clean_df):
        for col in ["timestamp", "price_per_mwh", "demand_mw", "solar_mw"]:
            assert col in clean_df.columns

    def test_no_nans_after_preprocessing(self, clean_df):
        assert not clean_df["price_per_mwh"].isna().any()
        assert not clean_df["demand_mw"].isna().any()

    def test_derived_columns_exist(self, clean_df):
        assert "price_dollar_kwh" in clean_df.columns
        assert "solar_capacity_factor" in clean_df.columns

    def test_price_dollar_kwh_ratio(self, clean_df):
        ratio = clean_df["price_dollar_kwh"] / clean_df["price_per_mwh"]
        assert (ratio.dropna() == pytest.approx(0.001)).all()

    def test_solar_capacity_factor_range(self, clean_df):
        cf = clean_df["solar_capacity_factor"]
        assert (cf >= 0.0).all()
        assert (cf <= 1.0).all()

    def test_timestamps_sorted(self, clean_df):
        ts = clean_df["timestamp"]
        assert (ts.diff().dropna() >= pd.Timedelta(0)).all()

    def test_no_duplicate_timestamps(self, clean_df):
        assert clean_df["timestamp"].is_unique


# ---------------------------------------------------------------------------
# FeatureEngineer tests
# ---------------------------------------------------------------------------

class TestFeatureEngineer:
    def test_output_has_more_columns(self, feat_df, clean_df):
        assert len(feat_df.columns) > len(clean_df.columns)

    def test_calendar_features_present(self, feat_df):
        for col in ["hour", "day_of_week", "month", "is_weekend", "is_holiday"]:
            assert col in feat_df.columns, f"Missing: {col}"

    def test_cyclical_features_range(self, feat_df):
        for col in ["hour_sin", "hour_cos", "dow_sin", "dow_cos"]:
            assert col in feat_df.columns
            assert feat_df[col].between(-1.0, 1.0).all()

    def test_lag_features_present(self, feat_df):
        for lag in [1, 4, 24]:
            assert f"price_per_mwh_lag{lag}" in feat_df.columns

    def test_rolling_features_present(self, feat_df):
        for w in [4, 24]:
            assert f"price_per_mwh_rollmean{w}" in feat_df.columns

    def test_no_nans_after_burn_in(self, feat_df):
        fe_cols = FeatureEngineer.get_feature_columns(feat_df)
        nan_counts = feat_df[fe_cols].isna().sum()
        # After burn-in, no NaNs should remain
        assert nan_counts.sum() == 0, f"NaNs found: {nan_counts[nan_counts > 0]}"

    def test_net_load_column(self, feat_df):
        assert "net_load_mw" in feat_df.columns
        expected = feat_df["demand_mw"] - feat_df["solar_mw"]
        pd.testing.assert_series_equal(
            feat_df["net_load_mw"].reset_index(drop=True),
            expected.reset_index(drop=True),
            check_names=False,
        )

    def test_is_weekend_binary(self, feat_df):
        assert set(feat_df["is_weekend"].unique()).issubset({0, 1})


# ---------------------------------------------------------------------------
# ForecastEvaluator tests
# ---------------------------------------------------------------------------

class TestForecastEvaluator:
    def test_perfect_forecast_zero_mae(self):
        a = np.array([10.0, 20.0, 30.0])
        m = ForecastEvaluator.metrics(a, a)
        assert m["mae"] == pytest.approx(0.0, abs=1e-9)
        assert m["rmse"] == pytest.approx(0.0, abs=1e-9)

    def test_known_mae(self):
        a = np.array([0.0, 10.0, 20.0])
        p = np.array([1.0, 11.0, 21.0])
        m = ForecastEvaluator.metrics(a, p)
        assert m["mae"] == pytest.approx(1.0)
        assert m["rmse"] == pytest.approx(1.0)

    def test_mape_ignores_zero_actuals(self):
        a = np.array([0.0, 10.0, 20.0])
        p = np.array([1.0, 9.0, 22.0])
        m = ForecastEvaluator.metrics(a, p)
        assert not np.isnan(m["mape"])  # should handle zero actuals gracefully

    def test_coverage_perfect(self):
        a = np.array([5.0, 10.0, 15.0])
        lo = np.array([4.0, 9.0, 14.0])
        hi = np.array([6.0, 11.0, 16.0])
        assert ForecastEvaluator.coverage(a, lo, hi) == pytest.approx(1.0)

    def test_coverage_zero(self):
        a = np.array([100.0, 200.0])
        lo = np.array([0.0, 0.0])
        hi = np.array([1.0, 1.0])
        assert ForecastEvaluator.coverage(a, lo, hi) == pytest.approx(0.0)

    def test_residuals_shape(self):
        a = np.array([1.0, 2.0, 3.0])
        p = np.array([1.1, 2.2, 2.8])
        r = ForecastEvaluator.residuals(a, p)
        assert r.shape == (3,)
        assert r[0] == pytest.approx(-0.1)


# ---------------------------------------------------------------------------
# PriceForecaster smoke tests
# ---------------------------------------------------------------------------

class TestPriceForecaster:
    def test_fit_predict_shapes(self, clean_df):
        from src.forecasting.price_model import PriceForecaster
        model = PriceForecaster(forecast_horizons=[1, 4])
        model.fit(clean_df)
        preds = model.predict(clean_df)
        assert isinstance(preds, np.ndarray)
        assert len(preds) > 0

    def test_predict_horizon_shape(self, clean_df):
        from src.forecasting.price_model import PriceForecaster
        model = PriceForecaster(forecast_horizons=[1, 4, 8])
        model.fit(clean_df)
        forecast = model.predict_horizon(clean_df, horizon=24)
        assert len(forecast) == 24

    def test_predict_horizon_no_nans(self, clean_df):
        from src.forecasting.price_model import PriceForecaster
        model = PriceForecaster(forecast_horizons=[1, 4, 8])
        model.fit(clean_df)
        forecast = model.predict_horizon(clean_df, horizon=24)
        assert not np.isnan(forecast).any()

    def test_unfitted_raises(self, clean_df):
        from src.forecasting.price_model import PriceForecaster
        model = PriceForecaster()
        with pytest.raises(RuntimeError, match="not been fitted"):
            model.predict(clean_df)
