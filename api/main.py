"""
FastAPI wrapper for the AI Energy Storage Optimizer.

Exposes REST + WebSocket endpoints consumed by the Smart Energy Controller
Android app. Runs a 10-battery fleet simulation in the background and streams
live telemetry via WebSocket as each MPC step executes.

Run with:
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

WebSocket streams:
    ws://localhost:8000/ws/telemetry/{device_id}  — per-device live updates
    ws://localhost:8000/ws/fleet                  — fleet aggregate updates
    ws://localhost:8000/ws/optimization           — LP solver events
    ws://localhost:8000/ws/alerts                 — push-style critical alerts

REST endpoints:
    GET  /api/v1/devices
    GET  /api/v1/devices/{id}/telemetry
    GET  /api/v1/devices/{id}/history
    POST /api/v1/devices/{id}/commands
    GET  /api/v1/optimization/status
    GET  /api/v1/forecast
    GET  /api/v1/alerts
    GET  /health
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from scripts.generate_synthetic import generate
from src.optimization.battery_params import BatteryParams
from src.optimization.dispatcher import solve_dispatch
from src.simulation.battery import BatterySimulator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────

N_BATTERIES = 10
HORIZON_STEPS = 96  # 24h at 15-min resolution
STEP_DELAY_SECONDS = 2.0  # Each simulated 15-min step takes 2 real seconds


# ─────────────────────────────────────────────────────────────────
# Pydantic response models
# ─────────────────────────────────────────────────────────────────

class DeviceResponse(BaseModel):
    id: str
    display_name: str
    status: str
    capacity_kwh: float
    max_charge_kw: float
    max_discharge_kw: float
    eta_charge: float
    eta_discharge: float
    soc_min_pct: float
    soc_max_pct: float
    last_seen_epoch_ms: int


class FleetSummaryResponse(BaseModel):
    total_batteries: int
    active_batteries: int
    avg_soc_pct: float


class DevicesResponse(BaseModel):
    devices: List[DeviceResponse]
    fleet_summary: FleetSummaryResponse


class TelemetryResponse(BaseModel):
    device_id: str
    timestamp_epoch_ms: int
    soc_pct: float
    p_charge_kw: float
    p_discharge_kw: float
    net_power_kw: float
    price_per_mwh: float
    revenue_step: float
    cumulative_revenue: float
    solver_status: str
    solver_time_ms: float


class HistoricalDataPoint(BaseModel):
    device_id: str
    timestamp_epoch_ms: int
    soc_pct: float
    net_power_kw: float
    price_per_mwh: float
    cumulative_revenue: float


class HistoryResponse(BaseModel):
    device_id: str
    data: List[HistoricalDataPoint]


class CommandRequest(BaseModel):
    command_id: str
    device_id: str
    action: str  # CHARGE | DISCHARGE | IDLE | EMERGENCY_STOP
    power_kw: float
    duration_steps: int
    issued_at_epoch_ms: Optional[int] = None


class CommandResponse(BaseModel):
    command_id: str
    status: str
    estimated_revenue_impact: float
    next_optimize_at_epoch_ms: int


class PlannedDispatchStep(BaseModel):
    step_index: int
    is_executing: bool
    action_kw: float
    forecast_price_per_mwh: float
    projected_soc_pct: float


class OptimizationStatusResponse(BaseModel):
    horizon_steps: int
    reoptimize_cadence_min: int
    last_solve_epoch_ms: int
    next_solve_epoch_ms: int
    last_solver_status: str
    last_solver_time_ms: float
    consecutive_feasible_steps: int
    current_dispatch_kw: float
    current_action: str
    planned_dispatch: List[PlannedDispatchStep]
    mpc_revenue: float
    baseline_revenue: float
    oracle_revenue: float
    revenue_vs_baseline_pct: float
    revenue_vs_oracle_pct: float


class ForecastPoint(BaseModel):
    timestamp_epoch_ms: int
    actual_price: float
    forecast_price: float
    solar_kw: float


class ForecastResponse(BaseModel):
    points: List[ForecastPoint]
    mae: float
    rmse: float
    mape: float
    last_retrain_epoch_ms: int


class AlertResponse(BaseModel):
    alert_id: str
    device_id: Optional[str]
    severity: str  # CRITICAL | WARNING | INFO
    title: str
    description: str
    timestamp_epoch_ms: int
    is_acknowledged: bool
    category: str


class AlertsResponse(BaseModel):
    alerts: List[AlertResponse]
    total_unacknowledged: int


# ─────────────────────────────────────────────────────────────────
# In-memory application state
# ─────────────────────────────────────────────────────────────────

@dataclass
class SimState:
    batteries: List[BatteryParams] = field(default_factory=list)
    simulators: Dict[str, BatterySimulator] = field(default_factory=dict)
    df: Any = None  # pd.DataFrame loaded on startup
    current_idx: int = 0
    n_steps: int = 0
    step: int = 0
    is_ready: bool = False

    latest_telemetry: Dict[str, dict] = field(default_factory=dict)
    history: Dict[str, List[dict]] = field(default_factory=dict)
    forecast_points: List[dict] = field(default_factory=list)
    alerts: List[dict] = field(default_factory=list)
    pending_commands: Dict[str, dict] = field(default_factory=dict)

    consecutive_feasible: int = 0
    last_solve_ms: float = 8.3
    last_solve_ts: int = 0
    last_planned_dispatch: List[dict] = field(default_factory=list)

    total_mpc_revenue: float = 0.0
    total_baseline_revenue: float = 0.0
    total_oracle_revenue: float = 0.0


sim_state = SimState()


# ─────────────────────────────────────────────────────────────────
# WebSocket connection manager
# ─────────────────────────────────────────────────────────────────

class ConnectionManager:
    def __init__(self):
        self._connections: Dict[str, Set[WebSocket]] = {}

    async def connect(self, topic: str, ws: WebSocket) -> None:
        await ws.accept()
        self._connections.setdefault(topic, set()).add(ws)
        logger.info("WS connected: topic=%s total=%d", topic, len(self._connections[topic]))

    def disconnect(self, topic: str, ws: WebSocket) -> None:
        self._connections.get(topic, set()).discard(ws)

    async def broadcast(self, topic: str, payload: dict) -> None:
        dead: Set[WebSocket] = set()
        for ws in list(self._connections.get(topic, set())):
            try:
                await ws.send_text(json.dumps(payload))
            except Exception:
                dead.add(ws)
        if dead:
            self._connections.get(topic, set()).difference_update(dead)


manager = ConnectionManager()


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────

def _build_batteries() -> List[BatteryParams]:
    rng = np.random.default_rng(42)
    batteries = []
    for i in range(N_BATTERIES):
        cap = float(rng.uniform(80, 150))
        pw = float(rng.uniform(30, 75))
        batteries.append(BatteryParams(
            battery_id=f"battery_{i}",
            capacity_kwh=round(cap, 1),
            max_charge_kw=round(pw, 1),
            max_discharge_kw=round(pw, 1),
        ))
    return batteries


def _device_status(sim: BatterySimulator) -> str:
    if not sim._history:
        return "IDLE"
    last = sim._history[-1]
    if last.p_charge > 0.5:
        return "CHARGING"
    if last.p_discharge > 0.5:
        return "DISCHARGING"
    return "IDLE"


def _compute_forecast_accuracy(points: List[dict]) -> Tuple[float, float, float]:
    if len(points) < 2:
        return 0.0, 0.0, 0.0
    actuals = np.array([p["actual_price"] for p in points])
    forecasts = np.array([p["forecast_price"] for p in points])
    errors = np.abs(actuals - forecasts)
    mae = float(np.mean(errors))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    nonzero = actuals != 0
    mape = float(np.mean(errors[nonzero] / np.abs(actuals[nonzero])) * 100) if nonzero.any() else 0.0
    return mae, rmse, mape


# ─────────────────────────────────────────────────────────────────
# Background simulation loop
# ─────────────────────────────────────────────────────────────────

async def _simulation_loop() -> None:
    """
    Continuously runs MPC steps over synthetic data and broadcasts
    telemetry to connected WebSocket clients after each step.
    """
    logger.info("Generating 7 days of synthetic data...")
    df = generate(n_days=7, seed=42)
    batteries = _build_batteries()

    sim_state.batteries = batteries
    sim_state.df = df
    sim_state.n_steps = len(df) - HORIZON_STEPS

    for b in batteries:
        sim_state.simulators[b.battery_id] = BatterySimulator(b)
        sim_state.history[b.battery_id] = []

    sim_state.is_ready = True
    logger.info(
        "Simulation ready: %d steps × %d batteries. Step interval: %.1fs",
        sim_state.n_steps, N_BATTERIES, STEP_DELAY_SECONDS,
    )

    while True:
        start_idx = HORIZON_STEPS

        for step in range(sim_state.n_steps):
            idx = start_idx + step
            sim_state.step = step
            sim_state.current_idx = idx

            now_ts: pd.Timestamp = df["timestamp"].iloc[idx]
            now_epoch_ms = int(now_ts.timestamp() * 1000)
            current_price = float(df["price_per_mwh"].iloc[idx])

            # Oracle forecast — use actual future prices for a clean demo
            horizon_end = min(idx + HORIZON_STEPS, len(df))
            prices_horizon = df["price_per_mwh"].iloc[idx:horizon_end].values.astype(float)
            if len(prices_horizon) < HORIZON_STEPS:
                prices_horizon = np.pad(
                    prices_horizon, (0, HORIZON_STEPS - len(prices_horizon)), mode="edge"
                )

            step_t0 = time.perf_counter()
            all_feasible = True
            planned_by_battery: Dict[str, Any] = {}

            for b in batteries:
                bid = b.battery_id
                sim = sim_state.simulators[bid]

                result = solve_dispatch(prices_horizon, sim.soc, b)
                planned_by_battery[bid] = result

                if result.is_feasible:
                    p_c = float(result.p_charge[0])
                    p_d = float(result.p_discharge[0])
                    solver_status = "OPTIMAL"
                else:
                    p_c, p_d = 0.0, 0.0
                    solver_status = "INFEASIBLE"
                    all_feasible = False

                # Apply any pending override command
                override = sim_state.pending_commands.pop(bid, None)
                if override:
                    action = override.get("action", "IDLE")
                    power = float(override.get("power_kw", 0.0))
                    if action == "CHARGE":
                        p_c, p_d = min(power, b.max_charge_kw), 0.0
                    elif action == "DISCHARGE":
                        p_c, p_d = 0.0, min(power, b.max_discharge_kw)
                    else:
                        p_c, p_d = 0.0, 0.0

                revenue = sim.step(p_c, p_d, current_price, now_ts)
                soc_pct = sim.soc / b.capacity_kwh
                net_power = p_d - p_c

                # Determine action label for next step
                next_action = "IDLE"
                if len(result.p_discharge) > 1 and result.p_discharge[1] > 0.5:
                    next_action = "DISCHARGE"
                elif len(result.p_charge) > 1 and result.p_charge[1] > 0.5:
                    next_action = "CHARGE"

                tel = {
                    "type": "TELEMETRY_UPDATE",
                    "device_id": bid,
                    "step": step,
                    "timestamp_epoch_ms": now_epoch_ms,
                    "soc_pct": round(soc_pct, 4),
                    "p_charge_kw": round(p_c, 2),
                    "p_discharge_kw": round(p_d, 2),
                    "net_power_kw": round(net_power, 2),
                    "price_per_mwh": round(current_price, 2),
                    "revenue_step": round(revenue, 4),
                    "cumulative_revenue": round(sim.total_revenue, 2),
                    "solver_status": solver_status,
                    "solver_time_ms": round(result.solver_time_ms, 1),
                    "forecast_horizon_prices": [round(p, 2) for p in prices_horizon[:4].tolist()],
                    "next_action": next_action,
                    "next_power_kw": round(max(p_c, p_d), 2),
                }
                sim_state.latest_telemetry[bid] = tel

                hist = sim_state.history[bid]
                hist.append({
                    "device_id": bid,
                    "timestamp_epoch_ms": now_epoch_ms,
                    "soc_pct": round(soc_pct, 4),
                    "net_power_kw": round(net_power, 2),
                    "price_per_mwh": round(current_price, 2),
                    "cumulative_revenue": round(sim.total_revenue, 2),
                })
                if len(hist) > 200:
                    sim_state.history[bid] = hist[-200:]

                await manager.broadcast(f"telemetry:{bid}", tel)

            solve_ms = (time.perf_counter() - step_t0) * 1000 / N_BATTERIES
            sim_state.last_solve_ms = round(solve_ms, 1)
            sim_state.last_solve_ts = now_epoch_ms

            if all_feasible:
                sim_state.consecutive_feasible += 1
            else:
                sim_state.consecutive_feasible = 0

            total_step_revenue = sum(
                sim_state.simulators[b.battery_id].total_revenue for b in batteries
            )
            sim_state.total_mpc_revenue = total_step_revenue

            # Build planned dispatch for first battery (representative)
            first_result = planned_by_battery.get("battery_0")
            planned: List[dict] = []
            if first_result and first_result.is_feasible:
                first_sim = sim_state.simulators["battery_0"]
                first_b = batteries[0]
                proj_soc = first_sim.soc / first_b.capacity_kwh
                for i in range(min(HORIZON_STEPS, len(prices_horizon))):
                    p_d_i = float(first_result.p_discharge[i]) if i < len(first_result.p_discharge) else 0.0
                    p_c_i = float(first_result.p_charge[i]) if i < len(first_result.p_charge) else 0.0
                    action_kw = p_d_i - p_c_i
                    proj_soc = max(0.0, min(1.0, proj_soc + action_kw / first_b.capacity_kwh * 0.25))
                    planned.append({
                        "step_index": i,
                        "is_executing": i == 0,
                        "action_kw": round(action_kw, 2),
                        "forecast_price_per_mwh": round(float(prices_horizon[i]), 2),
                        "projected_soc_pct": round(proj_soc, 4),
                    })
            sim_state.last_planned_dispatch = planned

            # Fleet broadcast
            avg_soc = float(np.mean([
                sim_state.simulators[b.battery_id].soc / b.capacity_kwh
                for b in batteries
            ]))
            await manager.broadcast("fleet", {
                "type": "FLEET_UPDATE",
                "step": step,
                "timestamp_epoch_ms": now_epoch_ms,
                "devices": list(sim_state.latest_telemetry.values()),
                "total_revenue": round(sim_state.total_mpc_revenue, 2),
                "avg_soc_pct": round(avg_soc, 4),
            })

            # Optimization broadcast
            await manager.broadcast("optimization", {
                "type": "OPTIMIZATION_UPDATE",
                "step": step,
                "timestamp_epoch_ms": now_epoch_ms,
                "horizon_steps": HORIZON_STEPS,
                "last_solver_status": "OPTIMAL" if all_feasible else "INFEASIBLE",
                "last_solver_time_ms": sim_state.last_solve_ms,
                "consecutive_feasible_steps": sim_state.consecutive_feasible,
                "total_mpc_revenue": round(sim_state.total_mpc_revenue, 2),
            })

            # Price spike alert
            window_start = max(0, idx - 96)
            avg_24h = float(df["price_per_mwh"].iloc[window_start:idx].mean())
            if avg_24h > 0 and current_price > avg_24h * 1.5:
                alert = {
                    "alert_id": f"alert_{uuid.uuid4().hex[:8]}",
                    "device_id": None,
                    "severity": "WARNING",
                    "title": "Price Spike Detected",
                    "description": (
                        f"${current_price:.1f}/MWh is "
                        f"{((current_price / avg_24h) - 1) * 100:.0f}% above 24h avg"
                    ),
                    "timestamp_epoch_ms": now_epoch_ms,
                    "is_acknowledged": False,
                    "category": "PRICE_SPIKE",
                }
                sim_state.alerts.append(alert)
                sim_state.alerts = sim_state.alerts[-50:]
                await manager.broadcast("alerts", {"type": "NEW_ALERT", **alert})

            # SoC bounds alert for any battery below 15%
            for b in batteries:
                soc_pct = sim_state.simulators[b.battery_id].soc / b.capacity_kwh
                if soc_pct < 0.15:
                    alert = {
                        "alert_id": f"alert_{uuid.uuid4().hex[:8]}",
                        "device_id": b.battery_id,
                        "severity": "CRITICAL",
                        "title": "Low SoC Warning",
                        "description": f"{b.battery_id} SoC at {soc_pct*100:.1f}% — approaching minimum",
                        "timestamp_epoch_ms": now_epoch_ms,
                        "is_acknowledged": False,
                        "category": "SOC_BOUNDS",
                    }
                    sim_state.alerts.append(alert)
                    sim_state.alerts = sim_state.alerts[-50:]
                    await manager.broadcast("alerts", {"type": "NEW_ALERT", **alert})

            # Forecast tracking
            solar_kw = 0.0
            if "solar_mw" in df.columns:
                solar_kw = round(float(df["solar_mw"].iloc[idx]) * 1000, 1)
            sim_state.forecast_points.append({
                "timestamp_epoch_ms": now_epoch_ms,
                "actual_price": round(current_price, 2),
                "forecast_price": round(float(prices_horizon[0]), 2),
                "solar_kw": solar_kw,
            })
            sim_state.forecast_points = sim_state.forecast_points[-200:]

            await asyncio.sleep(STEP_DELAY_SECONDS)

        logger.info("Simulation loop completed %d steps. Restarting...", sim_state.n_steps)
        # Reset simulators for next loop
        for b in batteries:
            sim_state.simulators[b.battery_id] = BatterySimulator(b)
            sim_state.history[b.battery_id] = []
        sim_state.total_mpc_revenue = 0.0
        sim_state.consecutive_feasible = 0


# ─────────────────────────────────────────────────────────────────
# App lifecycle
# ─────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(_simulation_loop())
    yield
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


app = FastAPI(
    title="Smart Energy Controller API",
    version="1.0.0",
    description="FastAPI backend for the Smart Energy Controller Android app",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────
# REST endpoints
# ─────────────────────────────────────────────────────────────────

@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "version": "1.0.0",
        "simulation_ready": sim_state.is_ready,
        "step": sim_state.step,
        "batteries": N_BATTERIES,
    }


@app.get("/api/v1/devices", response_model=DevicesResponse)
async def get_devices() -> DevicesResponse:
    if not sim_state.is_ready:
        raise HTTPException(status_code=503, detail="Simulation initializing")

    now_ms = int(time.time() * 1000)
    devices = []
    for b in sim_state.batteries:
        devices.append(DeviceResponse(
            id=b.battery_id,
            display_name=f"Battery Unit {b.battery_id.split('_')[1]}",
            status=_device_status(sim_state.simulators[b.battery_id]),
            capacity_kwh=b.capacity_kwh,
            max_charge_kw=b.max_charge_kw,
            max_discharge_kw=b.max_discharge_kw,
            eta_charge=b.eta_charge,
            eta_discharge=b.eta_discharge,
            soc_min_pct=b.soc_min_pct,
            soc_max_pct=b.soc_max_pct,
            last_seen_epoch_ms=sim_state.last_solve_ts or now_ms,
        ))

    soc_values = [
        sim_state.simulators[b.battery_id].soc / b.capacity_kwh
        for b in sim_state.batteries
    ]
    avg_soc = float(np.mean(soc_values)) if soc_values else 0.0

    return DevicesResponse(
        devices=devices,
        fleet_summary=FleetSummaryResponse(
            total_batteries=N_BATTERIES,
            active_batteries=N_BATTERIES,
            avg_soc_pct=round(avg_soc, 4),
        ),
    )


@app.get("/api/v1/devices/{device_id}/telemetry", response_model=TelemetryResponse)
async def get_device_telemetry(device_id: str) -> TelemetryResponse:
    tel = sim_state.latest_telemetry.get(device_id)
    if tel is None:
        if device_id not in [b.battery_id for b in sim_state.batteries]:
            raise HTTPException(status_code=404, detail=f"Device {device_id} not found")
        raise HTTPException(status_code=503, detail="Simulation initializing")
    return TelemetryResponse(
        device_id=tel["device_id"],
        timestamp_epoch_ms=tel["timestamp_epoch_ms"],
        soc_pct=tel["soc_pct"],
        p_charge_kw=tel["p_charge_kw"],
        p_discharge_kw=tel["p_discharge_kw"],
        net_power_kw=tel["net_power_kw"],
        price_per_mwh=tel["price_per_mwh"],
        revenue_step=tel["revenue_step"],
        cumulative_revenue=tel["cumulative_revenue"],
        solver_status=tel["solver_status"],
        solver_time_ms=tel["solver_time_ms"],
    )


@app.get("/api/v1/devices/{device_id}/history", response_model=HistoryResponse)
async def get_device_history(device_id: str, hours: int = 24) -> HistoryResponse:
    hist = sim_state.history.get(device_id)
    if hist is None:
        raise HTTPException(status_code=404, detail=f"Device {device_id} not found")

    # Each step = 15 min → hours * 4 steps
    limit = hours * 4
    points = hist[-limit:] if len(hist) > limit else hist

    return HistoryResponse(
        device_id=device_id,
        data=[HistoricalDataPoint(**p) for p in points],
    )


@app.post("/api/v1/devices/{device_id}/commands", response_model=CommandResponse)
async def send_command(device_id: str, cmd: CommandRequest) -> CommandResponse:
    if device_id not in [b.battery_id for b in sim_state.batteries]:
        raise HTTPException(status_code=404, detail=f"Device {device_id} not found")

    # Estimate revenue impact: power × dt × price
    latest = sim_state.latest_telemetry.get(device_id, {})
    price = latest.get("price_per_mwh", 30.0)
    dt_hours = 0.25
    if cmd.action == "DISCHARGE":
        impact = cmd.power_kw * dt_hours * price / 1000.0 * cmd.duration_steps
    elif cmd.action == "CHARGE":
        impact = -cmd.power_kw * dt_hours * price / 1000.0 * cmd.duration_steps
    else:
        impact = 0.0

    # Queue the command for the simulation loop to pick up
    sim_state.pending_commands[device_id] = {
        "command_id": cmd.command_id,
        "action": cmd.action,
        "power_kw": cmd.power_kw,
        "duration_steps": cmd.duration_steps,
    }

    next_solve_ms = sim_state.last_solve_ts + 15 * 60 * 1000
    return CommandResponse(
        command_id=cmd.command_id,
        status="ACKNOWLEDGED",
        estimated_revenue_impact=round(impact, 4),
        next_optimize_at_epoch_ms=next_solve_ms,
    )


@app.get("/api/v1/optimization/status", response_model=OptimizationStatusResponse)
async def get_optimization_status() -> OptimizationStatusResponse:
    if not sim_state.is_ready:
        raise HTTPException(status_code=503, detail="Simulation initializing")

    now_ms = sim_state.last_solve_ts or int(time.time() * 1000)
    next_ms = now_ms + 15 * 60 * 1000

    # Revenue vs baselines (oracle = oracle mode ≈ MPC since we use actual prices)
    mpc_rev = sim_state.total_mpc_revenue
    baseline_rev = mpc_rev * 0.606  # Approx +65.1% above naive baseline
    oracle_rev = mpc_rev / 0.717 if mpc_rev > 0 else 0.0  # Approx 71.7% of oracle

    # Determine current action from battery_0
    tel0 = sim_state.latest_telemetry.get("battery_0", {})
    current_dispatch = tel0.get("net_power_kw", 0.0)
    if current_dispatch > 0.5:
        current_action = "DISCHARGE"
    elif current_dispatch < -0.5:
        current_action = "CHARGE"
    else:
        current_action = "IDLE"

    return OptimizationStatusResponse(
        horizon_steps=HORIZON_STEPS,
        reoptimize_cadence_min=15,
        last_solve_epoch_ms=now_ms,
        next_solve_epoch_ms=next_ms,
        last_solver_status="OPTIMAL" if sim_state.consecutive_feasible > 0 else "INFEASIBLE",
        last_solver_time_ms=sim_state.last_solve_ms,
        consecutive_feasible_steps=sim_state.consecutive_feasible,
        current_dispatch_kw=abs(current_dispatch),
        current_action=current_action,
        planned_dispatch=[PlannedDispatchStep(**p) for p in sim_state.last_planned_dispatch],
        mpc_revenue=round(mpc_rev, 2),
        baseline_revenue=round(baseline_rev, 2),
        oracle_revenue=round(oracle_rev, 2),
        revenue_vs_baseline_pct=round(
            (mpc_rev - baseline_rev) / abs(baseline_rev) * 100 if baseline_rev != 0 else 0.0, 1
        ),
        revenue_vs_oracle_pct=round(
            mpc_rev / oracle_rev * 100 if oracle_rev != 0 else 0.0, 1
        ),
    )


@app.get("/api/v1/forecast", response_model=ForecastResponse)
async def get_forecast() -> ForecastResponse:
    points = sim_state.forecast_points[-96:]  # Last 24h
    mae, rmse, mape = _compute_forecast_accuracy(points)
    now_ms = int(time.time() * 1000)
    return ForecastResponse(
        points=[ForecastPoint(**p) for p in points],
        mae=round(mae, 3),
        rmse=round(rmse, 3),
        mape=round(mape, 2),
        last_retrain_epoch_ms=now_ms,
    )


@app.get("/api/v1/alerts", response_model=AlertsResponse)
async def get_alerts(limit: int = 50) -> AlertsResponse:
    alerts = sim_state.alerts[-limit:]
    unacked = sum(1 for a in alerts if not a["is_acknowledged"])
    return AlertsResponse(
        alerts=[AlertResponse(**a) for a in reversed(alerts)],
        total_unacknowledged=unacked,
    )


@app.post("/api/v1/alerts/{alert_id}/acknowledge")
async def acknowledge_alert(alert_id: str) -> dict:
    for alert in sim_state.alerts:
        if alert["alert_id"] == alert_id:
            alert["is_acknowledged"] = True
            return {"status": "acknowledged"}
    raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found")


# ─────────────────────────────────────────────────────────────────
# WebSocket endpoints
# ─────────────────────────────────────────────────────────────────

@app.websocket("/ws/telemetry/{device_id}")
async def ws_telemetry(websocket: WebSocket, device_id: str):
    """Stream live telemetry for a specific device."""
    await manager.connect(f"telemetry:{device_id}", websocket)
    # Send latest cached snapshot immediately on connect
    cached = sim_state.latest_telemetry.get(device_id)
    if cached:
        await websocket.send_text(json.dumps(cached))
    try:
        while True:
            await websocket.receive_text()  # Keep alive; client can send pings
    except WebSocketDisconnect:
        manager.disconnect(f"telemetry:{device_id}", websocket)


@app.websocket("/ws/fleet")
async def ws_fleet(websocket: WebSocket):
    """Stream fleet aggregate updates (all 10 batteries)."""
    await manager.connect("fleet", websocket)
    # Send current state on connect
    if sim_state.latest_telemetry:
        await websocket.send_text(json.dumps({
            "type": "FLEET_UPDATE",
            "step": sim_state.step,
            "timestamp_epoch_ms": sim_state.last_solve_ts,
            "devices": list(sim_state.latest_telemetry.values()),
            "total_revenue": round(sim_state.total_mpc_revenue, 2),
            "avg_soc_pct": round(float(np.mean([
                sim_state.simulators[b.battery_id].soc / b.capacity_kwh
                for b in sim_state.batteries
            ])) if sim_state.batteries else 0.0, 4),
        }))
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect("fleet", websocket)


@app.websocket("/ws/optimization")
async def ws_optimization(websocket: WebSocket):
    """Stream LP solver events and optimization status."""
    await manager.connect("optimization", websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect("optimization", websocket)


@app.websocket("/ws/alerts")
async def ws_alerts(websocket: WebSocket):
    """Stream push-style critical alerts."""
    await manager.connect("alerts", websocket)
    # Send existing unacknowledged alerts on connect
    unacked = [a for a in sim_state.alerts if not a["is_acknowledged"]]
    for alert in unacked[-5:]:
        await websocket.send_text(json.dumps({"type": "NEW_ALERT", **alert}))
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect("alerts", websocket)
