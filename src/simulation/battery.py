"""
BatterySimulator: single-battery physics simulation.

Tracks state-of-charge, computes revenue, and records history at each timestep.
This is the "plant model" that MPC acts on — it applies dispatch decisions
and returns the resulting system state.

Physics:
  soc[t+1] = soc[t] + η_c * p_charge[t] * Δt - (1/η_d) * p_discharge[t] * Δt
  revenue[t] = λ[t] * (p_discharge[t] - p_charge[t]) * Δt   [in $]
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List

import numpy as np
import pandas as pd

from src.optimization.battery_params import BatteryParams

logger = logging.getLogger(__name__)


@dataclass
class StepRecord:
    """One timestep of simulation state."""
    t: int
    timestamp: pd.Timestamp
    soc: float           # kWh
    p_charge: float      # kW
    p_discharge: float   # kW
    price: float         # $/MWh
    revenue: float       # $
    net_power: float     # kW (+ = discharging to grid)
    cycle_fraction: float  # fraction of a full cycle this step represents


class BatterySimulator:
    """
    Simulates a single battery system over time.

    Parameters
    ----------
    params : BatteryParams
        Physical battery parameters.
    """

    def __init__(self, params: BatteryParams):
        self.params = params
        self.soc = params.soc_initial
        self._history: List[StepRecord] = []
        self._t = 0
        self._cumulative_charge_kwh = 0.0
        self._cumulative_discharge_kwh = 0.0

    # ------------------------------------------------------------------
    # Core simulation step
    # ------------------------------------------------------------------

    def step(
        self,
        p_charge: float,
        p_discharge: float,
        price: float,
        timestamp: pd.Timestamp | None = None,
    ) -> float:
        """
        Apply one dispatch action and advance the battery state.

        Parameters
        ----------
        p_charge : float
            Charging power (kW), ≥ 0.
        p_discharge : float
            Discharging power (kW), ≥ 0.
        price : float
            Electricity price at this timestep ($/MWh).
        timestamp : pd.Timestamp | None
            Timestamp for logging (optional).

        Returns
        -------
        float
            Revenue generated this step ($).
        """
        dt = self.params.dt_hours
        p = self.params

        # Clip to feasible limits
        p_charge = float(np.clip(p_charge, 0.0, p.max_charge_kw))
        p_discharge = float(np.clip(p_discharge, 0.0, p.max_discharge_kw))

        # SoC update with efficiency
        soc_new = (
            self.soc
            + p.eta_charge * p_charge * dt
            - (1.0 / p.eta_discharge) * p_discharge * dt
        )
        soc_new = float(np.clip(soc_new, p.soc_min, p.soc_max))

        # Revenue: positive when discharging at high price, negative when charging
        revenue = (price / 1000.0) * (p_discharge - p_charge) * dt  # $/kWh × kW × h = $

        # Cycle accounting
        half_cycle = (p_charge + p_discharge) * dt / (2.0 * p.capacity_kwh)

        self._cumulative_charge_kwh += p_charge * dt
        self._cumulative_discharge_kwh += p_discharge * dt

        record = StepRecord(
            t=self._t,
            timestamp=timestamp or pd.Timestamp.now(),
            soc=soc_new,
            p_charge=p_charge,
            p_discharge=p_discharge,
            price=price,
            revenue=revenue,
            net_power=p_discharge - p_charge,
            cycle_fraction=half_cycle,
        )
        self._history.append(record)
        self.soc = soc_new
        self._t += 1
        return revenue

    # ------------------------------------------------------------------
    # State access
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Reset to initial conditions."""
        self.soc = self.params.soc_initial
        self._history.clear()
        self._t = 0
        self._cumulative_charge_kwh = 0.0
        self._cumulative_discharge_kwh = 0.0

    @property
    def total_revenue(self) -> float:
        return sum(r.revenue for r in self._history)

    @property
    def cycle_count(self) -> float:
        """Equivalent full cycles completed."""
        return sum(r.cycle_fraction for r in self._history)

    @property
    def round_trip_efficiency(self) -> float:
        """Realized round-trip efficiency over simulation."""
        if self._cumulative_charge_kwh < 1e-6:
            return 0.0
        return self._cumulative_discharge_kwh / (
            self._cumulative_charge_kwh * self.params.eta_charge * self.params.eta_discharge
        )

    def to_dataframe(self) -> pd.DataFrame:
        """Convert history to a tidy DataFrame for analysis."""
        if not self._history:
            return pd.DataFrame()
        records = [
            {
                "t": r.t,
                "timestamp": r.timestamp,
                "soc_kwh": r.soc,
                "soc_pct": r.soc / self.params.capacity_kwh,
                "p_charge_kw": r.p_charge,
                "p_discharge_kw": r.p_discharge,
                "net_power_kw": r.net_power,
                "price_mwh": r.price,
                "revenue": r.revenue,
                "cycle_fraction": r.cycle_fraction,
            }
            for r in self._history
        ]
        df = pd.DataFrame(records)
        df["cumulative_revenue"] = df["revenue"].cumsum()
        df["cumulative_cycles"] = df["cycle_fraction"].cumsum()
        return df

    def summary(self) -> dict:
        """Return a concise performance summary."""
        df = self.to_dataframe()
        return {
            "battery_id": self.params.battery_id,
            "n_steps": self._t,
            "total_revenue": round(self.total_revenue, 2),
            "cycle_count": round(self.cycle_count, 3),
            "total_charge_kwh": round(self._cumulative_charge_kwh, 2),
            "total_discharge_kwh": round(self._cumulative_discharge_kwh, 2),
            "final_soc_kwh": round(self.soc, 2),
            "final_soc_pct": round(self.soc / self.params.capacity_kwh, 3),
            "avg_price_mwh": round(df["price_mwh"].mean(), 2) if len(df) else 0.0,
        }
