"""
Generate synthetic energy data for testing and development.

Creates a realistic 15-minute time-series with:
  - Electricity prices: daily peak/off-peak structure + weekly patterns + noise
  - Solar generation: clear-sky curve + cloud noise
  - Grid demand: morning/evening peaks + weekend reduction + noise

Usage:
    python scripts/generate_synthetic.py [--days 90] [--output data/synthetic/synthetic_data.parquet]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate(
    n_days: int = 90,
    freq: str = "15min",
    seed: int = 42,
    output_path: str | Path = "data/synthetic/synthetic_data.parquet",
) -> pd.DataFrame:
    """
    Generate synthetic 15-min energy data.

    Returns a DataFrame with columns:
      timestamp, price_per_mwh, demand_mw, solar_mw
    """
    rng = np.random.default_rng(seed)

    # Build timestamp index
    timestamps = pd.date_range(
        start="2023-01-01", periods=n_days * 96, freq=freq
    )
    n = len(timestamps)
    hours = timestamps.hour.to_numpy() + timestamps.minute.to_numpy() / 60.0
    day_of_week = timestamps.dayofweek.to_numpy()  # 0=Monday
    day_of_year = timestamps.dayofyear.to_numpy()

    # ------------------------------------------------------------------
    # Electricity price ($/MWh)
    # Morning peak (8–10am) and evening peak (5–8pm)
    # ------------------------------------------------------------------
    price_base = 35.0
    price_morning_peak = 25.0 * np.exp(-0.5 * ((hours - 9.0) / 1.5) ** 2)
    price_evening_peak = 40.0 * np.exp(-0.5 * ((hours - 18.0) / 1.5) ** 2)
    price_overnight_dip = -10.0 * np.exp(-0.5 * ((hours - 3.0) / 2.0) ** 2)

    # Seasonal variation (higher in summer)
    price_seasonal = 8.0 * np.sin(2 * np.pi * (day_of_year - 80) / 365)

    # Weekend discount
    price_weekend = np.where(day_of_week >= 5, -5.0, 0.0)

    # Random noise + occasional price spikes
    price_noise = rng.normal(0, 3.0, n)
    spike_mask = rng.random(n) < 0.005  # 0.5% of timesteps have price spikes
    price_spikes = spike_mask * rng.uniform(50, 200, n)

    price = (
        price_base
        + price_morning_peak
        + price_evening_peak
        + price_overnight_dip
        + price_seasonal
        + price_weekend
        + price_noise
        + price_spikes
    ).clip(min=-10.0)  # Allow slightly negative (renewable curtailment)

    # ------------------------------------------------------------------
    # Solar generation (MW) — clear-sky bell curve + cloud noise
    # ------------------------------------------------------------------
    solar_peak_mw = 200.0
    solar_rise = 6.5   # sunrise hour
    solar_set = 19.5   # sunset hour
    solar_peak_hour = (solar_rise + solar_set) / 2

    clear_sky = solar_peak_mw * np.exp(
        -0.5 * ((hours - solar_peak_hour) / 3.0) ** 2
    )
    clear_sky *= (hours >= solar_rise) & (hours <= solar_set)  # day only

    # Cloud factor: correlated noise (clouds last multiple timesteps)
    cloud_base = rng.uniform(0.6, 1.0, n // 96)  # one value per day
    cloud_daily = np.repeat(cloud_base, 96)[:n]
    cloud_noise = rng.uniform(0.8, 1.1, n)
    cloud_factor = (cloud_daily * cloud_noise).clip(0.0, 1.0)

    solar = (clear_sky * cloud_factor).clip(min=0.0)

    # ------------------------------------------------------------------
    # Grid demand (MW)
    # ------------------------------------------------------------------
    demand_base = 5000.0
    demand_morning = 1500.0 * np.exp(-0.5 * ((hours - 8.5) / 2.0) ** 2)
    demand_evening = 1800.0 * np.exp(-0.5 * ((hours - 19.0) / 2.0) ** 2)
    demand_overnight_dip = -800.0 * np.exp(-0.5 * ((hours - 4.0) / 2.0) ** 2)
    demand_weekend = np.where(day_of_week >= 5, -600.0, 0.0)
    demand_seasonal = 400.0 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
    demand_noise = rng.normal(0, 80.0, n)

    demand = (
        demand_base
        + demand_morning
        + demand_evening
        + demand_overnight_dip
        + demand_weekend
        + demand_seasonal
        + demand_noise
    ).clip(min=1000.0)

    df = pd.DataFrame({
        "timestamp": timestamps,
        "price_per_mwh": price,
        "demand_mw": demand,
        "solar_mw": solar,
    })

    # Add derived columns (match what Preprocessor produces)
    df["price_dollar_kwh"] = df["price_per_mwh"] / 1000.0
    solar_peak = df["solar_mw"].quantile(0.99).clip(min=1.0)
    df["solar_capacity_factor"] = (df["solar_mw"] / solar_peak).clip(0.0, 1.0)
    df["renewable_penetration"] = (df["solar_mw"] / df["demand_mw"]).clip(0.0, 1.0)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"Generated {len(df)} rows ({n_days} days at {freq}) → {out}")
    return df


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic energy data")
    parser.add_argument("--days", type=int, default=90, help="Number of days to generate")
    parser.add_argument("--freq", type=str, default="15min")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=str,
        default="data/synthetic/synthetic_data.parquet",
        help="Output parquet path",
    )
    args = parser.parse_args()
    generate(n_days=args.days, freq=args.freq, seed=args.seed, output_path=args.output)


if __name__ == "__main__":
    main()
