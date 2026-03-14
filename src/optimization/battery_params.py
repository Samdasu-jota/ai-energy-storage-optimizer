"""
Battery parameter model using Pydantic v2.

All physical constraints are validated at instantiation.
Computed properties (soc_min, soc_max, soc_initial in kWh) are provided
as properties so the optimizer can use them directly.
"""
from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class BatteryParams(BaseModel):
    """
    Physical parameters for a single battery system.

    Attributes
    ----------
    battery_id : str
        Unique identifier for this battery.
    capacity_kwh : float
        Total energy capacity in kWh.
    max_charge_kw : float
        Maximum charging power in kW.
    max_discharge_kw : float
        Maximum discharging power in kW.
    eta_charge : float
        One-way charging efficiency (0–1).
    eta_discharge : float
        One-way discharging efficiency (0–1).
    soc_min_pct : float
        Minimum state-of-charge as fraction of capacity (e.g. 0.10 = 10%).
    soc_max_pct : float
        Maximum state-of-charge as fraction of capacity (e.g. 0.90 = 90%).
    soc_initial_pct : float
        Initial state-of-charge as fraction of capacity.
    dt_hours : float
        Timestep duration in hours (e.g. 0.25 = 15 minutes).
    """

    battery_id: str = "battery_0"
    capacity_kwh: float = Field(default=100.0, gt=0)
    max_charge_kw: float = Field(default=50.0, gt=0)
    max_discharge_kw: float = Field(default=50.0, gt=0)
    eta_charge: float = Field(default=0.95, gt=0, le=1.0)
    eta_discharge: float = Field(default=0.95, gt=0, le=1.0)
    soc_min_pct: float = Field(default=0.10, ge=0.0, le=1.0)
    soc_max_pct: float = Field(default=0.90, ge=0.0, le=1.0)
    soc_initial_pct: float = Field(default=0.50, ge=0.0, le=1.0)
    dt_hours: float = Field(default=0.25, gt=0)

    @model_validator(mode="after")
    def check_soc_bounds(self) -> "BatteryParams":
        if self.soc_min_pct >= self.soc_max_pct:
            raise ValueError(
                f"soc_min_pct ({self.soc_min_pct}) must be < soc_max_pct ({self.soc_max_pct})"
            )
        if not (self.soc_min_pct <= self.soc_initial_pct <= self.soc_max_pct):
            raise ValueError(
                f"soc_initial_pct ({self.soc_initial_pct}) must be between "
                f"soc_min_pct ({self.soc_min_pct}) and soc_max_pct ({self.soc_max_pct})"
            )
        return self

    # ------------------------------------------------------------------
    # Computed properties (in absolute kWh / kW)
    # ------------------------------------------------------------------

    @property
    def soc_min(self) -> float:
        return self.soc_min_pct * self.capacity_kwh

    @property
    def soc_max(self) -> float:
        return self.soc_max_pct * self.capacity_kwh

    @property
    def soc_initial(self) -> float:
        return self.soc_initial_pct * self.capacity_kwh

    @property
    def usable_capacity_kwh(self) -> float:
        return self.soc_max - self.soc_min

    @property
    def round_trip_efficiency(self) -> float:
        return self.eta_charge * self.eta_discharge

    def __repr__(self) -> str:
        return (
            f"BatteryParams(id={self.battery_id!r}, "
            f"cap={self.capacity_kwh}kWh, "
            f"P_c={self.max_charge_kw}kW, "
            f"P_d={self.max_discharge_kw}kW, "
            f"η={self.round_trip_efficiency:.3f})"
        )
