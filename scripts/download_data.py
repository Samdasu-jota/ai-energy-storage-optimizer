"""
Download real energy data from public APIs.

Sources:
  1. EIA-930 Hourly Electric Grid Monitor (demand + solar)
  2. CAISO OASIS LMP (electricity prices) — manual download instructions

Usage:
    python scripts/download_data.py --source eia --days 90
    python scripts/download_data.py --source synthetic --days 90   # fallback
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd
import requests

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

EIA_BASE_URL = "https://api.eia.gov/v2/electricity/rto/region-data/data/"
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


def download_eia930(
    respondent: str = "CAL",
    days: int = 90,
    api_key: str | None = None,
) -> pd.DataFrame:
    """
    Download EIA-930 hourly data via EIA API v2.

    Parameters
    ----------
    respondent : str
        EIA balancing authority code. 'CAL' = CAISO.
        Other options: 'PJM', 'MISO', 'ERCO' (ERCOT).
    days : int
        Number of days of history to fetch.
    api_key : str | None
        EIA API key. Get a free key at https://www.eia.gov/opendata/

    Returns
    -------
    pd.DataFrame with columns: timestamp, demand_mw, solar_mw
    """
    if api_key is None:
        logger.warning(
            "No EIA API key provided. Get a free key at https://www.eia.gov/opendata/\n"
            "Falling back to synthetic data generation."
        )
        return _fallback_to_synthetic(days)

    end_date = pd.Timestamp.now().floor("h")
    start_date = end_date - pd.Timedelta(days=days)

    params = {
        "api_key": api_key,
        "frequency": "hourly",
        "data[0]": "value",
        "facets[respondent][]": respondent,
        "facets[type][]": ["D", "SUN"],     # D=Demand, SUN=Solar
        "start": start_date.strftime("%Y-%m-%dT%H"),
        "end": end_date.strftime("%Y-%m-%dT%H"),
        "sort[0][column]": "period",
        "sort[0][direction]": "asc",
        "length": 5000,
    }

    logger.info("Fetching EIA-930 data for respondent=%s, days=%d...", respondent, days)
    response = requests.get(EIA_BASE_URL, params=params, timeout=60)
    response.raise_for_status()
    data = response.json()

    if "response" not in data or "data" not in data["response"]:
        logger.error("Unexpected EIA API response: %s", list(data.keys()))
        return _fallback_to_synthetic(days)

    rows = data["response"]["data"]
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["period"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")

    # Pivot demand and solar into separate columns
    demand_df = df[df["type"] == "D"][["timestamp", "value"]].rename(
        columns={"value": "demand_mw"}
    )
    solar_df = df[df["type"] == "SUN"][["timestamp", "value"]].rename(
        columns={"value": "solar_mw"}
    )

    merged = demand_df.merge(solar_df, on="timestamp", how="outer").sort_values("timestamp")
    merged = merged.dropna(subset=["timestamp"]).reset_index(drop=True)

    # Save raw
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = RAW_DIR / f"eia930_{respondent}_{days}d.parquet"
    merged.to_parquet(raw_path, index=False)
    logger.info("Saved EIA-930 raw data: %d rows → %s", len(merged), raw_path)
    return merged


def _fallback_to_synthetic(days: int) -> pd.DataFrame:
    """Fall back to synthetic data when real data is unavailable."""
    from scripts.generate_synthetic import generate
    logger.info("Generating %d days of synthetic data as fallback...", days)
    df = generate(n_days=days)
    return df[["timestamp", "demand_mw", "solar_mw"]]


def merge_to_processed(
    price_df: pd.DataFrame | None,
    demand_solar_df: pd.DataFrame,
    output: str = "energy_data.parquet",
    freq: str = "15min",
) -> pd.DataFrame:
    """Merge price + demand/solar, resample, and save to processed/."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    if price_df is not None:
        df = demand_solar_df.merge(price_df, on="timestamp", how="outer")
    else:
        # Generate synthetic prices if no real price data
        logger.warning("No price data — generating synthetic prices.")
        from scripts.generate_synthetic import generate
        syn = generate(n_days=90)
        df = demand_solar_df.merge(
            syn[["timestamp", "price_per_mwh"]], on="timestamp", how="left"
        )
        df["price_per_mwh"] = df["price_per_mwh"].fillna(syn["price_per_mwh"].mean())

    df = df.sort_values("timestamp").set_index("timestamp")
    df = df.resample(freq).mean().interpolate(method="time", limit=8).dropna()
    df = df.reset_index()

    # Ensure required columns exist
    for col in ["price_per_mwh", "demand_mw", "solar_mw"]:
        if col not in df.columns:
            df[col] = 0.0

    out = PROCESSED_DIR / output
    df.to_parquet(out, index=False)
    logger.info("Processed dataset saved: %d rows → %s", len(df), out)
    return df


def main():
    parser = argparse.ArgumentParser(description="Download or generate energy data")
    parser.add_argument(
        "--source",
        choices=["eia", "synthetic"],
        default="synthetic",
        help="Data source: 'eia' (requires API key) or 'synthetic'",
    )
    parser.add_argument("--days", type=int, default=90, help="Days of history to fetch")
    parser.add_argument("--respondent", type=str, default="CAL", help="EIA balancing authority")
    parser.add_argument("--eia-key", type=str, default=None, help="EIA API key")
    parser.add_argument("--output", type=str, default="energy_data.parquet")
    args = parser.parse_args()

    if args.source == "eia":
        df = download_eia930(args.respondent, args.days, args.eia_key)
        merge_to_processed(None, df, args.output)
    else:
        from scripts.generate_synthetic import generate
        df = generate(n_days=args.days)
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        out = PROCESSED_DIR / args.output
        df.to_parquet(out, index=False)
        logger.info("Synthetic data saved: %d rows → %s", len(df), out)


if __name__ == "__main__":
    main()
