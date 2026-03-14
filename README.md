# AI Energy Storage Optimizer — Mini Opticaster

An AI-driven battery dispatch system that replicates the core technical loop of Tesla's Opticaster platform:
**Forecast → Optimize → Simulate → Monitor.**

```
Data Pipeline  →  Forecasting Engine  →  Optimization Engine (CVXPY LP)
                                                  ↓
              Monitoring Dashboard  ←  MPC Control Loop + Simulation
```

---

## What This Project Demonstrates

| Skill | Implementation |
|---|---|
| ML forecasting | XGBoost multi-horizon price forecaster + Prophet solar forecaster |
| Mathematical optimization | CVXPY linear program for battery arbitrage |
| Model Predictive Control | Rolling 24h horizon, 15-min re-optimization cadence |
| Simulation framework | Physics-based BatterySimulator + fleet backtest runner |
| Scalable system design | FleetOptimizer with parallel CVXPY solves (concurrent.futures) |
| Production-minded ML | Walk-forward CV, structured logging, Pydantic config, pytest suite |
| Monitoring & observability | Streamlit dashboard with 7 panels |

---

## Quickstart

### 1. Install dependencies

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Generate synthetic data (no API key required)

```bash
python scripts/download_data.py --source synthetic --days 90
```

Or to use real EIA data (free API key from https://www.eia.gov/opendata/):
```bash
python scripts/download_data.py --source eia --days 90 --eia-key YOUR_KEY
```

### 3. Train forecasting models

```bash
python scripts/train_models.py --synthetic
```

Output: MAE / MAPE table per model + saved `.joblib` files in `models/`.

### 4. Run MPC simulation backtest

```bash
# Single battery, 30 days
python scripts/run_simulation.py --days 30 --synthetic

# Fleet of 10 batteries
python scripts/run_simulation.py --days 30 --synthetic --fleet 10
```

Output:
```
=======================================================
  MPC Simulation Results — 2880 steps
=======================================================
  MPC Revenue:          $  142.37
  Naive Baseline:       $   86.21
  Oracle (perfect):     $  198.54
  vs Baseline:          +   65.1%
  vs Oracle:             71.7%
  Cycles consumed:           4.22
  Avg solver time:         8.3 ms
=======================================================
```

### 5. Launch monitoring dashboard

```bash
streamlit run src/monitoring/dashboard.py
```

---

## Project Structure

```
ai-energy-storage-optimizer/
├── data/
│   ├── raw/                    # Downloaded CSVs (gitignored)
│   ├── processed/              # Cleaned parquet files
│   └── synthetic/              # Generated test data
├── src/
│   ├── data/
│   │   ├── loader.py           # Multi-source data loader
│   │   ├── preprocessor.py     # Clean, resample, clip outliers
│   │   └── features.py         # Lag, rolling, calendar features
│   ├── forecasting/
│   │   ├── base.py             # Abstract forecaster interface
│   │   ├── price_model.py      # XGBoost multi-horizon price forecaster
│   │   ├── solar_model.py      # Prophet solar forecaster
│   │   ├── demand_model.py     # XGBoost demand forecaster
│   │   └── evaluator.py        # MAE, RMSE, MAPE, plots
│   ├── optimization/
│   │   ├── battery_params.py   # Pydantic battery config
│   │   ├── dispatcher.py       # CVXPY LP formulation
│   │   └── fleet_optimizer.py  # Parallel multi-battery dispatch
│   ├── simulation/
│   │   ├── battery.py          # BatterySimulator (SoC physics)
│   │   ├── fleet.py            # FleetSimulator
│   │   └── runner.py           # MPCRunner — full control loop
│   └── monitoring/
│       └── dashboard.py        # Streamlit 7-panel dashboard
├── scripts/
│   ├── download_data.py        # EIA API or synthetic fallback
│   ├── generate_synthetic.py   # Synthetic data generator
│   ├── train_models.py         # Train + evaluate all models
│   └── run_simulation.py       # CLI backtest entrypoint
├── tests/
│   ├── test_forecasting.py
│   ├── test_optimization.py
│   └── test_simulation.py
├── configs/
│   ├── battery_default.yaml    # Battery parameters
│   └── model_config.yaml       # Forecaster hyperparameters
└── pyproject.toml
```

---

## Optimization Formulation

The battery dispatch problem is formulated as a **linear program**:

**Maximize** revenue from energy arbitrage:
```
maximize  Σ_{t=0}^{T-1}  λ[t] * (p_d[t] - p_c[t]) * Δt
```

**Subject to:**
```
soc[t+1] = soc[t] + η_c · p_c[t] · Δt  -  (1/η_d) · p_d[t] · Δt   # dynamics
SoC_min  ≤  soc[t]  ≤  SoC_max                                       # capacity
0  ≤  p_c[t]  ≤  P_max_charge                                        # charge limit
0  ≤  p_d[t]  ≤  P_max_discharge                                      # discharge limit
soc[0]  =  soc_current                                                # initial state
soc[T]  ≥  SoC_min                                                    # terminal
```

Solved with **CVXPY + GLPK** in ~8ms per step.

---

## Model Predictive Control Loop

```
for each 15-min timestep t:
    1. Observe current SoC from BatterySimulator
    2. Re-run XGBoost price forecaster → λ_forecast[t : t+96]
    3. Solve CVXPY LP over 24h horizon (96 steps)
    4. Execute FIRST action only: (p_charge[0], p_discharge[0])
    5. Advance simulator: new SoC, log revenue
    6. t = t + 1
```

Key insight: **execute only the first action, then re-optimize.** Forecast errors are
corrected at every step rather than accumulating over a full day.

---

## Datasets

| Dataset | Source | Content |
|---|---|---|
| CAISO OASIS LMP | caiso.com | Hourly electricity prices ($/MWh) |
| EIA-930 Grid Balance | eia.gov/electricity/gridmonitor | Demand + solar generation |
| NREL NSRDB | nsrdb.nrel.gov | Solar irradiance |
| Synthetic (built-in) | `scripts/generate_synthetic.py` | No API key needed |

---

## Running Tests

```bash
pytest tests/ -v
```

Key test coverage:
- `test_optimization.py` — LP feasibility, constraint satisfaction, MPC > baseline
- `test_simulation.py` — SoC physics, revenue, MPC integration
- `test_forecasting.py` — Feature shapes, evaluator metrics, model interface

---

## Tech Stack

| Layer | Library |
|---|---|
| Forecasting | xgboost, prophet, scikit-learn |
| Optimization | cvxpy (LP/MIP), GLPK |
| Data | pandas, numpy, pyarrow |
| Config | pydantic v2, PyYAML |
| Dashboard | streamlit, plotly |
| Testing | pytest |
| Logging | structlog |

---

## Alignment with Tesla Opticaster

This project replicates Opticaster's core technical stack:

- **Rolling-horizon re-optimization** — same 15-min cadence as Opticaster's dispatch loop
- **LP/MIP formulation** — same mathematical framework for battery dispatch
- **ML forecasting pipeline** — production-grade feature engineering + walk-forward validation
- **Fleet-level dispatch** — scales to N batteries with parallelized solvers
- **Simulation-driven development** — validate algorithms on historical backtests before deployment
- **Operations dashboard** — monitoring SoC, revenue, forecast accuracy in real time
