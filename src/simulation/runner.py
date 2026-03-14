"""
MPCRunner: orchestrates the full Model Predictive Control simulation loop.

Algorithm (per timestep t):
  1. Read current SoC from BatterySimulator
  2. Build feature context (df[:t]) → run forecasting model → λ_forecast[t:t+H]
  3. Solve CVXPY LP over horizon H with soc_init = current SoC
  4. Execute FIRST action only: (p_charge[0], p_discharge[0])
  5. Advance BatterySimulator: new SoC, log revenue
  6. Log metrics
  7. t = t + 1

Also supports:
  - Oracle mode (perfect price knowledge) for upper-bound benchmarking
  - Naive baseline for lower-bound comparison
  - Fleet mode (delegates to FleetSimulator)
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from src.optimization.battery_params import BatteryParams
from src.optimization.dispatcher import DispatchResult, solve_dispatch, solve_dispatch_naive_baseline
from src.forecasting.base import BaseForecaster
from .battery import BatterySimulator

logger = logging.getLogger(__name__)


@dataclass
class SimulationResult:
    """Aggregated results from one MPC simulation run."""
    history: pd.DataFrame          # Per-timestep log
    total_revenue: float           # Total $ earned
    baseline_revenue: float        # Naive baseline revenue
    oracle_revenue: float          # Oracle (perfect foresight) revenue
    avg_solver_ms: float           # Average LP solve time per step
    cycle_count: float             # Battery cycles consumed
    n_steps: int                   # Total timesteps simulated
    params: BatteryParams          # Battery configuration used

    @property
    def revenue_vs_baseline_pct(self) -> float:
        if self.baseline_revenue == 0:
            return 0.0
        return (self.total_revenue - self.baseline_revenue) / abs(self.baseline_revenue) * 100

    @property
    def revenue_vs_oracle_pct(self) -> float:
        if self.oracle_revenue == 0:
            return 0.0
        return self.total_revenue / self.oracle_revenue * 100

    def print_summary(self) -> None:
        print(f"\n{'='*55}")
        print(f"  MPC Simulation Results — {self.n_steps} steps")
        print(f"{'='*55}")
        print(f"  MPC Revenue:        ${self.total_revenue:>10.2f}")
        print(f"  Naive Baseline:     ${self.baseline_revenue:>10.2f}")
        print(f"  Oracle (perfect):   ${self.oracle_revenue:>10.2f}")
        print(f"  vs Baseline:        {self.revenue_vs_baseline_pct:>+9.1f}%")
        print(f"  vs Oracle:          {self.revenue_vs_oracle_pct:>9.1f}%")
        print(f"  Cycles consumed:    {self.cycle_count:>10.2f}")
        print(f"  Avg solver time:    {self.avg_solver_ms:>9.1f} ms")
        print(f"{'='*55}\n")

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.history.to_parquet(path, index=False)
        logger.info("Simulation history saved to %s", path)


class MPCRunner:
    """
    Runs the MPC control loop for a single battery.

    Parameters
    ----------
    params : BatteryParams
        Battery configuration.
    forecaster : BaseForecaster
        Fitted forecasting model (must implement predict_horizon).
    horizon : int
        Number of future timesteps in the optimization horizon.
    reforecast_every : int
        How many steps between forecaster re-runs (1 = every step).
    """

    def __init__(
        self,
        params: BatteryParams,
        forecaster: BaseForecaster,
        horizon: int = 96,
        reforecast_every: int = 1,
    ):
        self.params = params
        self.forecaster = forecaster
        self.horizon = horizon
        self.reforecast_every = reforecast_every

    def run(
        self,
        df: pd.DataFrame,
        start_idx: int = 0,
        n_steps: Optional[int] = None,
        show_progress: bool = True,
    ) -> SimulationResult:
        """
        Execute MPC simulation on a historical DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            Full historical dataset (must contain 'timestamp', 'price_per_mwh').
        start_idx : int
            Row index where simulation begins. Must be >= horizon.
        n_steps : int | None
            Number of steps to simulate. Defaults to remaining rows in df.
        show_progress : bool
            Print progress every 100 steps.

        Returns
        -------
        SimulationResult
        """
        sim = BatterySimulator(self.params)
        n_steps = n_steps or (len(df) - start_idx - self.horizon)
        n_steps = min(n_steps, len(df) - start_idx - self.horizon)

        log_rows = []
        solver_times = []
        cached_forecast: Optional[np.ndarray] = None

        logger.info(
            "Starting MPC run: %d steps, horizon=%d, battery=%s",
            n_steps, self.horizon, self.params.battery_id,
        )
        t_start = time.perf_counter()

        for step in range(n_steps):
            idx = start_idx + step

            # Re-forecast periodically
            if cached_forecast is None or step % self.reforecast_every == 0:
                context_df = df.iloc[max(0, idx - 200): idx]
                cached_forecast = self.forecaster.predict_horizon(
                    context_df, self.horizon
                )

            # Solve LP
            result = solve_dispatch(cached_forecast, sim.soc, self.params)
            solver_times.append(result.solver_time_ms)

            # Execute first action only
            p_c = float(result.p_charge[0]) if result.is_feasible else 0.0
            p_d = float(result.p_discharge[0]) if result.is_feasible else 0.0
            actual_price = float(df["price_per_mwh"].iloc[idx])
            ts = df["timestamp"].iloc[idx]

            revenue = sim.step(p_c, p_d, actual_price, ts)

            log_rows.append({
                "step": step,
                "t": idx,
                "timestamp": ts,
                "actual_price": actual_price,
                "forecast_price_h1": float(cached_forecast[0]) if len(cached_forecast) else np.nan,
                "p_charge_kw": p_c,
                "p_discharge_kw": p_d,
                "soc_kwh": sim.soc,
                "soc_pct": sim.soc / self.params.capacity_kwh,
                "revenue": revenue,
                "solver_ms": result.solver_time_ms,
            })

            if show_progress and (step + 1) % 100 == 0:
                elapsed = time.perf_counter() - t_start
                cum_rev = sum(r["revenue"] for r in log_rows)
                logger.info(
                    "Step %d/%d | Revenue=$%.2f | SoC=%.1f%% | %.0fs elapsed",
                    step + 1, n_steps, cum_rev,
                    sim.soc / self.params.capacity_kwh * 100,
                    elapsed,
                )

        history_df = pd.DataFrame(log_rows)
        history_df["cumulative_revenue"] = history_df["revenue"].cumsum()

        # Compute baselines on same price window
        actual_prices = df["price_per_mwh"].iloc[start_idx: start_idx + n_steps].values
        baseline_result = solve_dispatch_naive_baseline(
            actual_prices, self.params.soc_initial, self.params
        )
        oracle_result = solve_dispatch(
            actual_prices, self.params.soc_initial, self.params
        )

        return SimulationResult(
            history=history_df,
            total_revenue=sim.total_revenue,
            baseline_revenue=baseline_result.total_revenue,
            oracle_revenue=oracle_result.total_revenue,
            avg_solver_ms=float(np.mean(solver_times)) if solver_times else 0.0,
            cycle_count=sim.cycle_count,
            n_steps=n_steps,
            params=self.params,
        )
