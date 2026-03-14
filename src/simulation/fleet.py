"""
FleetSimulator: coordinate simulation of N battery simulators.

Each battery has its own BatterySimulator instance and receives dispatch
actions from the fleet optimizer at each timestep.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.optimization.battery_params import BatteryParams
from src.optimization.fleet_optimizer import FleetOptimizer
from .battery import BatterySimulator

logger = logging.getLogger(__name__)


class FleetSimulator:
    """
    Simulates a fleet of batteries using fleet-level dispatch.

    Parameters
    ----------
    batteries : list[BatteryParams]
        One entry per battery.
    """

    def __init__(self, batteries: List[BatteryParams]):
        self.batteries = batteries
        self.simulators: Dict[str, BatterySimulator] = {
            b.battery_id: BatterySimulator(b) for b in batteries
        }
        self.optimizer = FleetOptimizer(batteries)
        self.n = len(batteries)

    def step(
        self,
        prices: np.ndarray,
        current_price: float,
        timestamp: pd.Timestamp,
    ) -> Dict[str, float]:
        """
        Run one fleet optimization step and apply dispatch to all simulators.

        Parameters
        ----------
        prices : np.ndarray
            Price forecast for the horizon ($/MWh).
        current_price : float
            Actual price at current timestep ($/MWh).
        timestamp : pd.Timestamp
            Current simulation time.

        Returns
        -------
        dict mapping battery_id → step revenue ($)
        """
        soc_map = {bid: sim.soc for bid, sim in self.simulators.items()}
        dispatch = self.optimizer.optimize(prices, soc_initial=soc_map)

        step_revenues = {}
        for bid, result in dispatch.items():
            if result.is_feasible:
                p_c = float(result.p_charge[0])
                p_d = float(result.p_discharge[0])
            else:
                p_c, p_d = 0.0, 0.0
            rev = self.simulators[bid].step(p_c, p_d, current_price, timestamp)
            step_revenues[bid] = rev

        return step_revenues

    def reset(self) -> None:
        for sim in self.simulators.values():
            sim.reset()

    @property
    def total_revenue(self) -> float:
        return sum(s.total_revenue for s in self.simulators.values())

    def fleet_dataframe(self) -> pd.DataFrame:
        """
        Return a long-format DataFrame of all battery histories.
        Columns: battery_id, t, timestamp, soc_kwh, soc_pct, revenue, ...
        """
        dfs = []
        for bid, sim in self.simulators.items():
            df = sim.to_dataframe()
            df["battery_id"] = bid
            dfs.append(df)
        return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

    def fleet_summary(self) -> pd.DataFrame:
        """One-row-per-battery summary."""
        return pd.DataFrame([s.summary() for s in self.simulators.values()])

    def soc_heatmap_data(self) -> pd.DataFrame:
        """
        Return wide-format DataFrame of SoC%: rows=timestep, cols=battery_id.
        Useful for Plotly heatmap in the dashboard.
        """
        dfs = {}
        for bid, sim in self.simulators.items():
            df = sim.to_dataframe()
            if not df.empty:
                dfs[bid] = df.set_index("t")["soc_pct"]
        if not dfs:
            return pd.DataFrame()
        return pd.DataFrame(dfs)
