"""
CLI entry point: run the full MPC simulation backtest.

Steps:
  1. Load data (processed or synthetic)
  2. Load or train forecasting model
  3. Load battery configuration
  4. Run MPCRunner for --days
  5. Print summary: MPC vs oracle vs baseline revenue
  6. Save results to results/

Usage:
    python scripts/run_simulation.py --days 30
    python scripts/run_simulation.py --days 30 --synthetic --fleet 10
    python scripts/run_simulation.py --days 7 --horizon 48
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path("results")
MODELS_DIR = Path("models")


def load_battery_config(config_path: str = "configs/battery_default.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Run MPC battery dispatch simulation")
    parser.add_argument("--days", type=int, default=30, help="Days to simulate")
    parser.add_argument(
        "--data",
        type=str,
        default="data/processed/energy_data.parquet",
        help="Path to processed data",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate synthetic data on-the-fly",
    )
    parser.add_argument(
        "--battery-config",
        type=str,
        default="configs/battery_default.yaml",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=96,
        help="MPC look-ahead horizon in timesteps (default: 96 = 24h)",
    )
    parser.add_argument(
        "--fleet",
        type=int,
        default=0,
        help="Fleet size (0 = single battery mode)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/simulation_results.parquet",
        help="Output path for simulation history",
    )
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    import pandas as pd
    from src.data.preprocessor import Preprocessor
    from src.optimization.battery_params import BatteryParams
    from src.simulation.runner import MPCRunner

    if args.synthetic:
        logger.info("Generating synthetic data...")
        from scripts.generate_synthetic import generate
        df = generate(n_days=max(args.days + 14, 90))  # extra for forecaster warm-up
    else:
        logger.info("Loading data from %s", args.data)
        df = pd.read_parquet(args.data)

    pre = Preprocessor(freq="15min")
    df = pre.fit_transform(df)
    logger.info("Data ready: %d rows", len(df))

    # ------------------------------------------------------------------
    # 2. Load or train forecasting model
    # ------------------------------------------------------------------
    price_model_path = MODELS_DIR / "price_forecaster.joblib"
    if price_model_path.exists():
        from src.forecasting.base import BaseForecaster
        logger.info("Loading price model from %s", price_model_path)
        forecaster = BaseForecaster.load(price_model_path)
    else:
        logger.info("No saved model found — training PriceForecaster on-the-fly...")
        from src.forecasting.price_model import PriceForecaster
        forecaster = PriceForecaster()
        forecaster.fit(df)

    # ------------------------------------------------------------------
    # 3. Battery config
    # ------------------------------------------------------------------
    battery_cfg = load_battery_config(args.battery_config)["battery"]
    params = BatteryParams(
        battery_id="battery_0",
        capacity_kwh=battery_cfg["capacity_kwh"],
        max_charge_kw=battery_cfg["max_charge_kw"],
        max_discharge_kw=battery_cfg["max_discharge_kw"],
        eta_charge=battery_cfg["eta_charge"],
        eta_discharge=battery_cfg["eta_discharge"],
        soc_min_pct=battery_cfg["soc_min_pct"],
        soc_max_pct=battery_cfg["soc_max_pct"],
        soc_initial_pct=battery_cfg["soc_initial_pct"],
        dt_hours=battery_cfg["dt_hours"],
    )
    logger.info("Battery config: %s", params)

    # ------------------------------------------------------------------
    # 4. Run simulation
    # ------------------------------------------------------------------
    steps_per_day = 96
    n_steps = args.days * steps_per_day
    start_idx = min(args.horizon + 200, len(df) - n_steps - args.horizon)
    start_idx = max(start_idx, args.horizon)

    if args.fleet > 0:
        _run_fleet(df, forecaster, battery_cfg, args, n_steps, start_idx)
    else:
        runner = MPCRunner(
            params=params,
            forecaster=forecaster,
            horizon=args.horizon,
            reforecast_every=1,
        )

        logger.info(
            "Starting MPC simulation: %d steps (%d days), horizon=%d",
            n_steps, args.days, args.horizon,
        )
        result = runner.run(df, start_idx=start_idx, n_steps=n_steps)
        result.print_summary()

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        result.save(args.output)
        logger.info("Results saved to %s", args.output)


def _run_fleet(df, forecaster, battery_cfg, args, n_steps, start_idx):
    """Run fleet simulation mode."""
    import numpy as np
    import pandas as pd
    from src.optimization.battery_params import BatteryParams
    from src.simulation.fleet import FleetSimulator

    rng = np.random.default_rng(42)
    batteries = []
    for i in range(args.fleet):
        cap = float(rng.uniform(80, 150))
        pwr = float(rng.uniform(30, 75))
        batteries.append(BatteryParams(
            battery_id=f"battery_{i}",
            capacity_kwh=cap,
            max_charge_kw=pwr,
            max_discharge_kw=pwr,
            eta_charge=battery_cfg["eta_charge"],
            eta_discharge=battery_cfg["eta_discharge"],
            soc_min_pct=battery_cfg["soc_min_pct"],
            soc_max_pct=battery_cfg["soc_max_pct"],
            soc_initial_pct=float(rng.uniform(0.3, 0.7)),
        ))

    fleet = FleetSimulator(batteries)
    logger.info("Fleet: %d batteries", args.fleet)

    for step in range(n_steps):
        idx = start_idx + step
        context_df = df.iloc[max(0, idx - 200): idx]
        price_forecast = forecaster.predict_horizon(context_df, args.horizon)
        actual_price = float(df["price_per_mwh"].iloc[idx])
        ts = df["timestamp"].iloc[idx]
        fleet.step(price_forecast, actual_price, ts)
        if (step + 1) % 100 == 0:
            logger.info("Fleet step %d/%d | Total revenue=$%.2f",
                        step + 1, n_steps, fleet.total_revenue)

    print(f"\nFleet total revenue: ${fleet.total_revenue:.2f}")
    summary = fleet.fleet_summary()
    print("\nFleet per-battery summary:")
    print(summary.to_string(index=False))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fleet_df = fleet.fleet_dataframe()
    fleet_df.to_parquet(f"results/fleet_simulation_{args.fleet}b.parquet", index=False)
    summary.to_parquet(f"results/fleet_summary_{args.fleet}b.parquet", index=False)
    logger.info("Fleet results saved.")


if __name__ == "__main__":
    main()
