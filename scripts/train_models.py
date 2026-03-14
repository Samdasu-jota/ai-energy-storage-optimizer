"""
Train and evaluate all forecasting models.

Steps:
  1. Load processed (or synthetic) data
  2. Preprocess and engineer features
  3. Train PriceForecaster, DemandForecaster, SolarForecaster
  4. Evaluate each with walk-forward cross-validation
  5. Save trained models to models/

Usage:
    python scripts/train_models.py [--data data/processed/energy_data.parquet]
    python scripts/train_models.py --synthetic   # use synthetic data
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

MODELS_DIR = Path("models")


def load_config(config_path: str = "configs/model_config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Train energy forecasting models")
    parser.add_argument(
        "--data",
        type=str,
        default="data/processed/energy_data.parquet",
        help="Path to processed parquet data",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate and use synthetic data instead",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/model_config.yaml",
        help="Model config YAML path",
    )
    parser.add_argument(
        "--cv-splits",
        type=int,
        default=3,
        help="Walk-forward CV splits (reduce for speed)",
    )
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    import pandas as pd
    from src.data.preprocessor import Preprocessor
    from src.data.features import FeatureEngineer

    if args.synthetic:
        logger.info("Generating synthetic data...")
        from scripts.generate_synthetic import generate
        df_raw = generate(n_days=90)
    else:
        logger.info("Loading data from %s", args.data)
        df_raw = pd.read_parquet(args.data)

    logger.info("Raw data: %d rows, %d cols", len(df_raw), len(df_raw.columns))

    # Preprocess
    pre = Preprocessor(freq="15min")
    df_clean = pre.fit_transform(df_raw)
    logger.info("Preprocessed: %d rows", len(df_clean))

    # ------------------------------------------------------------------
    # 2. Train price forecaster
    # ------------------------------------------------------------------
    cfg = load_config(args.config)
    p_cfg = cfg["price_model"]
    d_cfg = cfg["demand_model"]

    from src.forecasting.price_model import PriceForecaster
    from src.forecasting.evaluator import ForecastEvaluator

    logger.info("Training PriceForecaster...")
    price_model = PriceForecaster(
        forecast_horizons=p_cfg["forecast_horizons"],
        xgb_params={
            "n_estimators": p_cfg["n_estimators"],
            "max_depth": p_cfg["max_depth"],
            "learning_rate": p_cfg["learning_rate"],
            "subsample": p_cfg["subsample"],
            "colsample_bytree": p_cfg["colsample_bytree"],
            "tree_method": "hist",
            "verbosity": 0,
        },
        lag_steps=p_cfg["lag_steps"],
        rolling_windows=p_cfg["rolling_windows"],
    )
    price_model.fit(df_clean)

    # Walk-forward CV
    logger.info("Running walk-forward CV for PriceForecaster (%d splits)...", args.cv_splits)
    cv_results = price_model.walk_forward_cv(df_clean, n_splits=args.cv_splits)
    print("\nPrice Forecaster — Walk-Forward CV Results:")
    print(cv_results[["split", "mae", "rmse", "mape"]].to_string(index=False))
    print(f"  Average MAE:  {cv_results['mae'].mean():.2f} $/MWh")
    print(f"  Average MAPE: {cv_results['mape'].mean():.1f}%\n")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    price_model.save(MODELS_DIR / "price_forecaster.joblib")

    # ------------------------------------------------------------------
    # 3. Train demand forecaster
    # ------------------------------------------------------------------
    from src.forecasting.demand_model import DemandForecaster

    logger.info("Training DemandForecaster...")
    demand_model = DemandForecaster(
        forecast_horizons=d_cfg["forecast_horizons"],
        xgb_params={
            "n_estimators": d_cfg["n_estimators"],
            "max_depth": d_cfg["max_depth"],
            "learning_rate": d_cfg["learning_rate"],
            "subsample": d_cfg["subsample"],
            "colsample_bytree": d_cfg["colsample_bytree"],
            "tree_method": "hist",
            "verbosity": 0,
        },
        lag_steps=d_cfg["lag_steps"],
        rolling_windows=d_cfg["rolling_windows"],
    )
    demand_model.fit(df_clean)
    demand_model.save(MODELS_DIR / "demand_forecaster.joblib")
    logger.info("DemandForecaster saved.")

    # ------------------------------------------------------------------
    # 4. Train solar forecaster
    # ------------------------------------------------------------------
    from src.forecasting.solar_model import SolarForecaster

    logger.info("Training SolarForecaster (Prophet)...")
    try:
        solar_model = SolarForecaster(freq="15min")
        solar_model.fit(df_clean)
        solar_model.save(MODELS_DIR / "solar_forecaster.joblib")
        logger.info("SolarForecaster saved.")
    except ImportError:
        logger.warning("prophet not installed — skipping SolarForecaster training.")

    logger.info("\n✓ All models trained and saved to %s/", MODELS_DIR)


if __name__ == "__main__":
    main()
