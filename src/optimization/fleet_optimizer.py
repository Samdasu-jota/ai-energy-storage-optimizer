"""
Fleet optimizer: dispatch N batteries in parallel.

Two strategies:
  1. Independent (default): solve each battery as a separate LP in parallel.
     Fast; batteries don't share constraints.
  2. Coupled: one large CVXPY problem with shared grid-level constraints.
     Slower but allows grid import/export limits to be modeled.
"""
from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .battery_params import BatteryParams
from .dispatcher import DispatchResult, solve_dispatch

logger = logging.getLogger(__name__)


def _solve_single(args):
    """Top-level function for picklability in ProcessPoolExecutor."""
    prices, soc_init, params = args
    return solve_dispatch(prices, soc_init, params)


class FleetOptimizer:
    """
    Optimize dispatch for a fleet of batteries.

    Parameters
    ----------
    batteries : list[BatteryParams]
        One entry per battery in the fleet.
    max_workers : int | None
        Number of parallel worker processes. None = use all CPUs.
    """

    def __init__(
        self,
        batteries: List[BatteryParams],
        max_workers: Optional[int] = None,
    ):
        self.batteries = batteries
        self.max_workers = max_workers
        self.n = len(batteries)

    def optimize(
        self,
        prices: np.ndarray,
        soc_initial: Optional[Dict[str, float]] = None,
    ) -> Dict[str, DispatchResult]:
        """
        Run dispatch optimization for all batteries.

        Parameters
        ----------
        prices : np.ndarray
            Price forecast ($/MWh), shape (T,). Shared across fleet.
        soc_initial : dict[str, float] | None
            Maps battery_id → current SoC (kWh).
            Defaults to each battery's soc_initial parameter.

        Returns
        -------
        dict mapping battery_id → DispatchResult
        """
        if soc_initial is None:
            soc_initial = {b.battery_id: b.soc_initial for b in self.batteries}

        tasks = [
            (prices, soc_initial.get(b.battery_id, b.soc_initial), b)
            for b in self.batteries
        ]

        results: Dict[str, DispatchResult] = {}

        # Use multiprocessing for large fleets
        if self.n >= 10:
            with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
                futures = {
                    executor.submit(_solve_single, task): self.batteries[i]
                    for i, task in enumerate(tasks)
                }
                for future in as_completed(futures):
                    battery = futures[future]
                    try:
                        result = future.result()
                        results[battery.battery_id] = result
                    except Exception as e:
                        logger.error("Battery %s failed: %s", battery.battery_id, e)
        else:
            for task, battery in zip(tasks, self.batteries):
                results[battery.battery_id] = _solve_single(task)

        total_revenue = sum(r.total_revenue for r in results.values())
        avg_solver_ms = np.mean([r.solver_time_ms for r in results.values()])
        logger.info(
            "Fleet optimized: %d batteries, total revenue=$%.2f, avg solver=%.1fms",
            self.n, total_revenue, avg_solver_ms,
        )
        return results

    def fleet_summary(
        self, results: Dict[str, DispatchResult]
    ) -> pd.DataFrame:
        """Aggregate per-battery results into a summary DataFrame."""
        rows = []
        for bid, r in results.items():
            rows.append({
                "battery_id": bid,
                "total_revenue": r.total_revenue,
                "total_charge_kwh": float(r.p_charge.sum() * self._get_dt(bid)),
                "total_discharge_kwh": float(r.p_discharge.sum() * self._get_dt(bid)),
                "solver_time_ms": r.solver_time_ms,
                "status": r.status,
                "final_soc": float(r.soc[-1]),
            })
        return pd.DataFrame(rows).sort_values("total_revenue", ascending=False)

    def _get_dt(self, battery_id: str) -> float:
        for b in self.batteries:
            if b.battery_id == battery_id:
                return b.dt_hours
        return 0.25
