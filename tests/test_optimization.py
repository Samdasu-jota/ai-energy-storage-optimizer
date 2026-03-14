"""
Tests for the optimization engine.

Coverage:
  - BatteryParams validation
  - LP dispatcher feasibility and constraint satisfaction
  - Revenue is non-negative when prices allow arbitrage
  - Naive baseline returns valid DispatchResult
  - FleetOptimizer returns one result per battery
"""
import numpy as np
import pytest

from src.optimization.battery_params import BatteryParams
from src.optimization.dispatcher import solve_dispatch, solve_dispatch_naive_baseline, DispatchResult
from src.optimization.fleet_optimizer import FleetOptimizer


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def default_params():
    return BatteryParams(
        battery_id="test_battery",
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
def flat_prices():
    """24h of flat $50/MWh prices — no arbitrage opportunity."""
    return np.full(96, 50.0)


@pytest.fixture
def spread_prices():
    """Morning cheap / evening expensive: classic arbitrage pattern."""
    prices = np.full(96, 20.0)
    prices[60:80] = 120.0  # 3–5pm high price window
    return prices


# ---------------------------------------------------------------------------
# BatteryParams tests
# ---------------------------------------------------------------------------

class TestBatteryParams:
    def test_default_construction(self):
        p = BatteryParams()
        assert p.capacity_kwh == 100.0
        assert p.soc_min < p.soc_max

    def test_soc_properties(self):
        p = BatteryParams(capacity_kwh=200.0, soc_min_pct=0.1, soc_max_pct=0.9)
        assert p.soc_min == pytest.approx(20.0)
        assert p.soc_max == pytest.approx(180.0)
        assert p.usable_capacity_kwh == pytest.approx(160.0)

    def test_round_trip_efficiency(self):
        p = BatteryParams(eta_charge=0.95, eta_discharge=0.95)
        assert p.round_trip_efficiency == pytest.approx(0.9025)

    def test_invalid_soc_bounds_raises(self):
        with pytest.raises(ValueError, match="soc_min_pct"):
            BatteryParams(soc_min_pct=0.8, soc_max_pct=0.2)

    def test_invalid_initial_soc_raises(self):
        with pytest.raises(ValueError, match="soc_initial_pct"):
            BatteryParams(soc_min_pct=0.1, soc_max_pct=0.9, soc_initial_pct=0.95)


# ---------------------------------------------------------------------------
# Dispatcher tests
# ---------------------------------------------------------------------------

class TestDispatcher:
    def test_returns_dispatch_result(self, default_params, spread_prices):
        result = solve_dispatch(spread_prices, default_params.soc_initial, default_params)
        assert isinstance(result, DispatchResult)

    def test_feasible_on_spread_prices(self, default_params, spread_prices):
        result = solve_dispatch(spread_prices, default_params.soc_initial, default_params)
        assert result.is_feasible, f"Solver status: {result.status}"

    def test_output_shapes(self, default_params, spread_prices):
        T = len(spread_prices)
        result = solve_dispatch(spread_prices, default_params.soc_initial, default_params)
        assert len(result.p_charge) == T
        assert len(result.p_discharge) == T
        assert len(result.soc) == T + 1

    def test_soc_bounds_respected(self, default_params, spread_prices):
        result = solve_dispatch(spread_prices, default_params.soc_initial, default_params)
        assert result.is_feasible
        assert np.all(result.soc[1:] >= default_params.soc_min - 1e-4)
        assert np.all(result.soc[1:] <= default_params.soc_max + 1e-4)

    def test_power_bounds_respected(self, default_params, spread_prices):
        result = solve_dispatch(spread_prices, default_params.soc_initial, default_params)
        assert result.is_feasible
        assert np.all(result.p_charge >= -1e-6)
        assert np.all(result.p_discharge >= -1e-6)
        assert np.all(result.p_charge <= default_params.max_charge_kw + 1e-4)
        assert np.all(result.p_discharge <= default_params.max_discharge_kw + 1e-4)

    def test_positive_revenue_on_spread(self, default_params, spread_prices):
        result = solve_dispatch(spread_prices, default_params.soc_initial, default_params)
        assert result.is_feasible
        assert result.total_revenue > 0, "Should earn revenue with price spread"

    def test_flat_prices_near_zero_revenue(self, default_params, flat_prices):
        result = solve_dispatch(flat_prices, default_params.soc_initial, default_params)
        # With flat prices, optimizer may still charge/discharge due to efficiency losses
        # but net revenue should be near zero or slightly negative
        assert abs(result.total_revenue) < 5.0

    def test_soc_dynamics_correct(self, default_params):
        """Manually verify SoC update equation."""
        prices = np.array([10.0, 10.0, 100.0, 100.0])  # charge then discharge
        result = solve_dispatch(prices, default_params.soc_initial, default_params)
        if result.is_feasible:
            for t in range(len(prices)):
                soc_expected = (
                    result.soc[t]
                    + default_params.eta_charge * result.p_charge[t] * default_params.dt_hours
                    - (1.0 / default_params.eta_discharge) * result.p_discharge[t] * default_params.dt_hours
                )
                assert abs(result.soc[t + 1] - soc_expected) < 1e-3

    def test_mpc_beats_naive_baseline(self, default_params):
        """LP optimizer should earn more revenue than naive quartile strategy."""
        rng = np.random.default_rng(42)
        # Synthetic prices with clear daily pattern
        prices = np.tile(
            [20.0] * 32 + [40.0] * 16 + [80.0] * 16 + [40.0] * 16 + [25.0] * 16,
            2
        )  # 2 days = 192 steps

        opt_result = solve_dispatch(prices, default_params.soc_initial, default_params)
        naive_result = solve_dispatch_naive_baseline(prices, default_params.soc_initial, default_params)

        assert opt_result.is_feasible
        # LP should be at least as good as naive (it's the optimal LP solution)
        assert opt_result.total_revenue >= naive_result.total_revenue - 1e-3


# ---------------------------------------------------------------------------
# Fleet optimizer tests
# ---------------------------------------------------------------------------

class TestFleetOptimizer:
    def test_returns_result_per_battery(self, spread_prices):
        batteries = [
            BatteryParams(battery_id=f"b{i}", capacity_kwh=100.0)
            for i in range(3)
        ]
        fleet = FleetOptimizer(batteries)
        results = fleet.optimize(spread_prices)
        assert len(results) == 3
        for bid in ["b0", "b1", "b2"]:
            assert bid in results

    def test_fleet_summary_shape(self, spread_prices):
        batteries = [BatteryParams(battery_id=f"b{i}") for i in range(4)]
        fleet = FleetOptimizer(batteries)
        results = fleet.optimize(spread_prices)
        summary = fleet.fleet_summary(results)
        assert len(summary) == 4
        assert "total_revenue" in summary.columns
