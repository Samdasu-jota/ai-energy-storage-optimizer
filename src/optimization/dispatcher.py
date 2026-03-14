"""
CVXPY-based battery dispatch optimizer.

Formulation (Linear Program):
  maximize   Σ_t  λ[t] * (p_d[t] - p_c[t]) * Δt
  subject to:
    soc[t+1] = soc[t] + η_c * p_c[t] * Δt - (1/η_d) * p_d[t] * Δt
    SoC_min ≤ soc[t] ≤ SoC_max
    0 ≤ p_c[t] ≤ P_max_charge
    0 ≤ p_d[t] ≤ P_max_discharge
    soc[0]  = soc_initial
    soc[T]  ≥ SoC_min          (terminal constraint — leave battery usable)

The LP relaxation of simultaneous charge/discharge is used.
At optimality this constraint is never violated when prices have meaningful
spread (no economic incentive to charge and discharge simultaneously).
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

import cvxpy as cp
import numpy as np

from .battery_params import BatteryParams

logger = logging.getLogger(__name__)


@dataclass
class DispatchResult:
    """Holds the solution of one dispatch optimization."""
    p_charge: np.ndarray       # Charging power at each timestep (kW)
    p_discharge: np.ndarray    # Discharging power at each timestep (kW)
    soc: np.ndarray            # State of charge trajectory (kWh)
    revenue: np.ndarray        # Revenue at each timestep ($)
    total_revenue: float       # Sum of revenue over horizon ($)
    solver_time_ms: float      # Wall-clock solver time (ms)
    status: str                # CVXPY solver status
    prices: np.ndarray         # Input price forecast ($/MWh)

    @property
    def net_power(self) -> np.ndarray:
        """Positive = discharging to grid, Negative = charging from grid."""
        return self.p_discharge - self.p_charge

    @property
    def is_feasible(self) -> bool:
        return self.status in ("optimal", "optimal_inaccurate")


def solve_dispatch(
    prices: np.ndarray,
    soc_initial: float,
    params: BatteryParams,
    price_unit: str = "per_mwh",
) -> DispatchResult:
    """
    Solve the single-battery LP dispatch problem.

    Parameters
    ----------
    prices : np.ndarray
        Forecast electricity prices over the horizon.
        Units: $/MWh (default) or $/kWh if price_unit='per_kwh'.
    soc_initial : float
        Current state of charge (kWh).
    params : BatteryParams
        Battery physical parameters.
    price_unit : str
        'per_mwh' (default) or 'per_kwh'.

    Returns
    -------
    DispatchResult
    """
    T = len(prices)
    dt = params.dt_hours

    # Convert prices to $/kWh for consistent revenue calculation
    if price_unit == "per_mwh":
        lambda_kwh = np.asarray(prices, dtype=float) / 1000.0
    else:
        lambda_kwh = np.asarray(prices, dtype=float)

    # ------------------------------------------------------------------
    # Decision variables
    # ------------------------------------------------------------------
    p_c = cp.Variable(T, nonneg=True, name="p_charge")    # kW
    p_d = cp.Variable(T, nonneg=True, name="p_discharge") # kW
    soc = cp.Variable(T + 1, nonneg=True, name="soc")     # kWh

    # ------------------------------------------------------------------
    # Constraints
    # ------------------------------------------------------------------
    constraints = []

    # Initial SoC
    constraints.append(soc[0] == soc_initial)

    # SoC dynamics
    for t in range(T):
        constraints.append(
            soc[t + 1]
            == soc[t]
            + params.eta_charge * p_c[t] * dt
            - (1.0 / params.eta_discharge) * p_d[t] * dt
        )

    # SoC bounds
    constraints.append(soc[1:] >= params.soc_min)
    constraints.append(soc[1:] <= params.soc_max)

    # Power limits
    constraints.append(p_c <= params.max_charge_kw)
    constraints.append(p_d <= params.max_discharge_kw)

    # Terminal constraint — leave battery at least at SoC_min
    constraints.append(soc[T] >= params.soc_min)

    # ------------------------------------------------------------------
    # Objective: maximize arbitrage revenue
    # ------------------------------------------------------------------
    revenue_per_step = cp.multiply(lambda_kwh, (p_d - p_c) * dt)
    objective = cp.Maximize(cp.sum(revenue_per_step))

    # ------------------------------------------------------------------
    # Solve
    # ------------------------------------------------------------------
    problem = cp.Problem(objective, constraints)
    t0 = time.perf_counter()
    problem.solve(solver=cp.CLARABEL)
    solver_ms = (time.perf_counter() - t0) * 1000

    if problem.status not in ("optimal", "optimal_inaccurate"):
        logger.warning("Solver returned status: %s", problem.status)
        # Return a safe fallback: do nothing
        zeros = np.zeros(T)
        soc_flat = np.full(T + 1, soc_initial)
        return DispatchResult(
            p_charge=zeros, p_discharge=zeros, soc=soc_flat,
            revenue=zeros, total_revenue=0.0,
            solver_time_ms=solver_ms, status=problem.status,
            prices=np.asarray(prices),
        )

    p_c_val = np.maximum(p_c.value, 0.0)
    p_d_val = np.maximum(p_d.value, 0.0)
    soc_val = soc.value
    rev = lambda_kwh * (p_d_val - p_c_val) * dt

    logger.debug(
        "Dispatch solved: T=%d, revenue=$%.2f, status=%s, time=%.1fms",
        T, rev.sum(), problem.status, solver_ms,
    )

    return DispatchResult(
        p_charge=p_c_val,
        p_discharge=p_d_val,
        soc=soc_val,
        revenue=rev,
        total_revenue=float(rev.sum()),
        solver_time_ms=solver_ms,
        status=problem.status,
        prices=np.asarray(prices),
    )


def solve_dispatch_naive_baseline(
    prices: np.ndarray,
    soc_initial: float,
    params: BatteryParams,
) -> DispatchResult:
    """
    Naive baseline: charge during the cheapest quartile of hours,
    discharge during the most expensive quartile.
    Used to benchmark the LP optimizer.
    """
    T = len(prices)
    dt = params.dt_hours
    lambda_kwh = np.asarray(prices) / 1000.0

    p_c = np.zeros(T)
    p_d = np.zeros(T)
    soc = np.zeros(T + 1)
    soc[0] = soc_initial

    q25 = np.percentile(prices, 25)
    q75 = np.percentile(prices, 75)

    for t in range(T):
        if prices[t] <= q25 and soc[t] < params.soc_max - 1e-3:
            charge = min(params.max_charge_kw,
                         (params.soc_max - soc[t]) / (params.eta_charge * dt))
            p_c[t] = max(charge, 0.0)
        elif prices[t] >= q75 and soc[t] > params.soc_min + 1e-3:
            discharge = min(params.max_discharge_kw,
                            (soc[t] - params.soc_min) * params.eta_discharge / dt)
            p_d[t] = max(discharge, 0.0)

        soc[t + 1] = (soc[t]
                      + params.eta_charge * p_c[t] * dt
                      - (1.0 / params.eta_discharge) * p_d[t] * dt)
        soc[t + 1] = np.clip(soc[t + 1], params.soc_min, params.soc_max)

    rev = lambda_kwh * (p_d - p_c) * dt

    return DispatchResult(
        p_charge=p_c, p_discharge=p_d, soc=soc,
        revenue=rev, total_revenue=float(rev.sum()),
        solver_time_ms=0.0, status="baseline",
        prices=np.asarray(prices),
    )
