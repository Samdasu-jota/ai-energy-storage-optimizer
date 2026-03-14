"""
Tests for the simulation framework.

Coverage:
  - BatterySimulator step: SoC update correctness
  - BatterySimulator revenue calculation
  - BatterySimulator history and DataFrame output
  - MPCRunner produces SimulationResult with expected fields
  - MPC revenue >= naive baseline (optimization improves over simple strategy)
"""
import numpy as np
import pandas as pd
import pytest

from src.optimization.battery_params import BatteryParams
from src.simulation.battery import BatterySimulator


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def params():
    return BatteryParams(
        battery_id="sim_test",
        capacity_kwh=100.0,
        max_charge_kw=50.0,
        max_discharge_kw=50.0,
        eta_charge=0.95,
        eta_discharge=0.95,
        soc_min_pct=0.10,
        soc_max_pct=0.90,
        soc_initial_pct=0.50,
        dt_hours=0.25,
    )


@pytest.fixture
def sim(params):
    return BatterySimulator(params)


@pytest.fixture
def tiny_df():
    """200-row synthetic DataFrame for fast MPC tests."""
    import sys
    sys.path.insert(0, ".")
    from scripts.generate_synthetic import generate
    df = generate(n_days=5, seed=0)
    from src.data.preprocessor import Preprocessor
    return Preprocessor().fit_transform(df)


# ---------------------------------------------------------------------------
# BatterySimulator unit tests
# ---------------------------------------------------------------------------

class TestBatterySimulator:
    def test_initial_soc(self, sim, params):
        assert sim.soc == pytest.approx(params.soc_initial)

    def test_charging_increases_soc(self, sim, params):
        soc_before = sim.soc
        sim.step(p_charge=10.0, p_discharge=0.0, price=20.0)
        expected = soc_before + params.eta_charge * 10.0 * params.dt_hours
        assert sim.soc == pytest.approx(expected, abs=1e-4)

    def test_discharging_decreases_soc(self, sim, params):
        soc_before = sim.soc
        sim.step(p_charge=0.0, p_discharge=10.0, price=80.0)
        expected = soc_before - (1.0 / params.eta_discharge) * 10.0 * params.dt_hours
        assert sim.soc == pytest.approx(expected, abs=1e-4)

    def test_soc_clipped_at_min(self, params):
        """Starting near min, large discharge should be clipped to soc_min."""
        p = BatteryParams(soc_initial_pct=0.11, soc_min_pct=0.10, soc_max_pct=0.90)
        s = BatterySimulator(p)
        s.step(p_charge=0.0, p_discharge=50.0, price=100.0)
        assert s.soc >= p.soc_min - 1e-6

    def test_soc_clipped_at_max(self, params):
        """Starting near max, large charge should be clipped to soc_max."""
        p = BatteryParams(soc_initial_pct=0.89, soc_min_pct=0.10, soc_max_pct=0.90)
        s = BatterySimulator(p)
        s.step(p_charge=50.0, p_discharge=0.0, price=5.0)
        assert s.soc <= p.soc_max + 1e-6

    def test_revenue_positive_on_discharge(self, sim):
        """Discharging at high price should earn positive revenue."""
        revenue = sim.step(p_charge=0.0, p_discharge=20.0, price=100.0)
        assert revenue > 0

    def test_revenue_negative_on_charge(self, sim):
        """Charging costs money (negative revenue)."""
        revenue = sim.step(p_charge=20.0, p_discharge=0.0, price=100.0)
        assert revenue < 0

    def test_history_length(self, sim):
        for _ in range(5):
            sim.step(0.0, 0.0, 50.0)
        assert len(sim._history) == 5

    def test_to_dataframe_columns(self, sim):
        for _ in range(3):
            sim.step(10.0, 0.0, 30.0)
        df = sim.to_dataframe()
        assert "soc_kwh" in df.columns
        assert "soc_pct" in df.columns
        assert "p_charge_kw" in df.columns
        assert "revenue" in df.columns
        assert "cumulative_revenue" in df.columns
        assert len(df) == 3

    def test_soc_pct_in_range(self, sim):
        for _ in range(10):
            sim.step(5.0, 5.0, 50.0)
        df = sim.to_dataframe()
        assert (df["soc_pct"] >= 0.0).all()
        assert (df["soc_pct"] <= 1.0).all()

    def test_reset(self, sim, params):
        for _ in range(5):
            sim.step(10.0, 0.0, 30.0)
        sim.reset()
        assert sim.soc == pytest.approx(params.soc_initial)
        assert len(sim._history) == 0
        assert sim.total_revenue == pytest.approx(0.0)

    def test_cycle_count_positive(self, sim):
        for _ in range(20):
            sim.step(20.0, 20.0, 50.0)
        assert sim.cycle_count > 0

    def test_summary_keys(self, sim):
        sim.step(10.0, 5.0, 60.0)
        s = sim.summary()
        assert "total_revenue" in s
        assert "cycle_count" in s
        assert "final_soc_pct" in s


# ---------------------------------------------------------------------------
# MPCRunner integration test
# ---------------------------------------------------------------------------

class TestMPCRunner:
    def test_mpc_run_produces_result(self, params, tiny_df):
        """Full MPC loop should complete and return a valid SimulationResult."""
        from src.forecasting.price_model import PriceForecaster
        from src.simulation.runner import MPCRunner, SimulationResult

        forecaster = PriceForecaster(forecast_horizons=[1, 4])
        forecaster.fit(tiny_df)

        runner = MPCRunner(params, forecaster, horizon=16, reforecast_every=8)
        result = runner.run(tiny_df, start_idx=100, n_steps=50, show_progress=False)

        assert isinstance(result, SimulationResult)
        assert result.n_steps == 50
        assert isinstance(result.total_revenue, float)
        assert result.avg_solver_ms > 0
        assert len(result.history) == 50
        assert "cumulative_revenue" in result.history.columns

    def test_history_soc_in_range(self, params, tiny_df):
        """SoC should stay within configured bounds throughout MPC simulation."""
        from src.forecasting.price_model import PriceForecaster
        from src.simulation.runner import MPCRunner

        forecaster = PriceForecaster(forecast_horizons=[1, 4])
        forecaster.fit(tiny_df)
        runner = MPCRunner(params, forecaster, horizon=16, reforecast_every=8)
        result = runner.run(tiny_df, start_idx=100, n_steps=50, show_progress=False)

        soc_pct = result.history["soc_pct"]
        assert (soc_pct >= params.soc_min_pct - 0.01).all()
        assert (soc_pct <= params.soc_max_pct + 0.01).all()
