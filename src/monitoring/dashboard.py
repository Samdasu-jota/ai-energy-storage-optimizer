"""
Streamlit monitoring dashboard for the AI Energy Storage Optimizer.

Run with:
    streamlit run src/monitoring/dashboard.py

Panels:
  1. Price Forecast — actual vs predicted, 24h rolling window
  2. Battery SoC — state-of-charge over time
  3. Dispatch Timeline — charge / discharge bar chart
  4. Revenue Tracker — cumulative P&L
  5. Forecast Accuracy — MAE / RMSE / MAPE table + residuals
  6. Fleet Heatmap — SoC across N batteries (if fleet data available)
  7. Efficiency Panel — round-trip efficiency, cycle count

Sidebar controls:
  - Data source selector (simulation results file)
  - Date range slider
  - Battery selector (for fleet mode)
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Energy Storage Optimizer",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

RESULTS_DIR = Path("results")
SYNTHETIC_PATH = Path("data/synthetic/synthetic_data.parquet")


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

@st.cache_data(ttl=60)
def load_simulation_results(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)


@st.cache_data
def load_or_generate_demo() -> pd.DataFrame:
    """Load demo simulation data, generating synthetic data if needed."""
    sim_path = RESULTS_DIR / "simulation_results.parquet"
    if sim_path.exists():
        return pd.read_parquet(sim_path)
    # Run a quick synthetic simulation for demo purposes
    st.info("No simulation results found. Running a quick demo simulation...")
    return _run_demo_simulation()


@st.cache_data
def load_fleet_data() -> pd.DataFrame | None:
    fleet_files = list(RESULTS_DIR.glob("fleet_simulation_*.parquet"))
    if fleet_files:
        return pd.read_parquet(sorted(fleet_files)[-1])
    return None


def _run_demo_simulation() -> pd.DataFrame:
    """Run a minimal simulation for dashboard demo without requiring pre-trained models."""
    import sys
    sys.path.insert(0, ".")
    from scripts.generate_synthetic import generate
    from src.data.preprocessor import Preprocessor
    from src.forecasting.price_model import PriceForecaster
    from src.optimization.battery_params import BatteryParams
    from src.simulation.runner import MPCRunner

    with st.spinner("Generating synthetic data and running demo simulation (30 days)..."):
        df = generate(n_days=90, seed=42)
        pre = Preprocessor()
        df = pre.fit_transform(df)
        forecaster = PriceForecaster(forecast_horizons=[1, 4, 8, 24])
        forecaster.fit(df)
        params = BatteryParams()
        runner = MPCRunner(params, forecaster, horizon=48, reforecast_every=4)
        result = runner.run(df, start_idx=200, n_steps=30 * 96, show_progress=False)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        result.save(RESULTS_DIR / "simulation_results.parquet")
        return result.history


# ---------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------

def price_forecast_chart(df: pd.DataFrame, n_points: int = 500) -> go.Figure:
    """Panel 1: Actual vs predicted price."""
    step = max(1, len(df) // n_points)
    d = df.iloc[::step]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=d["timestamp"], y=d["actual_price"],
        mode="lines", name="Actual Price",
        line=dict(color="#4C72B0", width=1.5),
    ))
    if "forecast_price_h1" in d.columns:
        fig.add_trace(go.Scatter(
            x=d["timestamp"], y=d["forecast_price_h1"],
            mode="lines", name="Forecast (h=1)",
            line=dict(color="#DD8452", dash="dash", width=1.5),
        ))
    fig.update_layout(
        title="Electricity Price — Actual vs Forecast",
        xaxis_title="Time", yaxis_title="Price ($/MWh)",
        template="plotly_white", legend=dict(orientation="h", y=1.12),
        height=300, margin=dict(t=50, b=30),
    )
    return fig


def soc_chart(df: pd.DataFrame, capacity_kwh: float = 100.0) -> go.Figure:
    """Panel 2: State of Charge over time."""
    step = max(1, len(df) // 500)
    d = df.iloc[::step]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=d["timestamp"], y=d["soc_pct"] * 100,
        mode="lines", name="SoC %",
        fill="tozeroy", fillcolor="rgba(76, 114, 176, 0.15)",
        line=dict(color="#4C72B0"),
    ))
    fig.add_hline(y=90, line_dash="dash", line_color="red",
                  annotation_text="SoC max (90%)")
    fig.add_hline(y=10, line_dash="dash", line_color="orange",
                  annotation_text="SoC min (10%)")
    fig.update_layout(
        title="Battery State of Charge",
        xaxis_title="Time", yaxis_title="SoC (%)",
        yaxis=dict(range=[0, 105]),
        template="plotly_white", height=300,
        margin=dict(t=50, b=30),
    )
    return fig


def dispatch_chart(df: pd.DataFrame) -> go.Figure:
    """Panel 3: Charge/discharge dispatch timeline (hourly aggregated bars)."""
    d = df.copy()
    d["hour"] = pd.to_datetime(d["timestamp"]).dt.floor("h")
    hourly = d.groupby("hour").agg(
        charge=("p_charge_kw", "mean"),
        discharge=("p_discharge_kw", "mean"),
    ).reset_index()

    step = max(1, len(hourly) // 300)
    hourly = hourly.iloc[::step]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=hourly["hour"], y=hourly["discharge"],
        name="Discharge (kW)", marker_color="#55A868",
    ))
    fig.add_trace(go.Bar(
        x=hourly["hour"], y=-hourly["charge"],
        name="Charge (kW)", marker_color="#C44E52",
    ))
    fig.update_layout(
        title="Dispatch Timeline (hourly avg)",
        xaxis_title="Time", yaxis_title="Power (kW)",
        barmode="relative",
        template="plotly_white", height=300,
        margin=dict(t=50, b=30),
        legend=dict(orientation="h", y=1.12),
    )
    return fig


def revenue_chart(df: pd.DataFrame) -> go.Figure:
    """Panel 4: Cumulative revenue over time."""
    step = max(1, len(df) // 500)
    d = df.iloc[::step]

    # Daily bar chart
    daily = df.copy()
    daily["date"] = pd.to_datetime(daily["timestamp"]).dt.date
    daily_rev = daily.groupby("date")["revenue"].sum().reset_index()
    daily_rev.columns = ["date", "daily_revenue"]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=d["timestamp"], y=d["cumulative_revenue"],
        mode="lines", name="Cumulative Revenue",
        line=dict(color="#4C72B0", width=2),
        yaxis="y2",
    ))
    fig.add_trace(go.Bar(
        x=daily_rev["date"].astype(str), y=daily_rev["daily_revenue"],
        name="Daily Revenue ($)", marker_color="rgba(85, 168, 104, 0.6)",
    ))
    fig.update_layout(
        title="Revenue — Cumulative & Daily",
        xaxis_title="Time",
        yaxis=dict(title="Daily Revenue ($)"),
        yaxis2=dict(title="Cumulative Revenue ($)", overlaying="y", side="right"),
        template="plotly_white", height=300,
        margin=dict(t=50, b=30),
        legend=dict(orientation="h", y=1.12),
    )
    return fig


def accuracy_table(df: pd.DataFrame) -> pd.DataFrame:
    """Panel 5: Compute forecast accuracy metrics."""
    if "forecast_price_h1" not in df.columns:
        return pd.DataFrame({"metric": ["No forecast data available"]})
    valid = df.dropna(subset=["actual_price", "forecast_price_h1"])
    actuals = valid["actual_price"].values
    preds = valid["forecast_price_h1"].values

    mae = np.mean(np.abs(actuals - preds))
    rmse = np.sqrt(np.mean((actuals - preds) ** 2))
    nonzero = actuals != 0
    mape = np.mean(np.abs((actuals[nonzero] - preds[nonzero]) / actuals[nonzero])) * 100

    return pd.DataFrame([
        {"Metric": "MAE ($/MWh)", "Value": f"{mae:.2f}"},
        {"Metric": "RMSE ($/MWh)", "Value": f"{rmse:.2f}"},
        {"Metric": "MAPE (%)", "Value": f"{mape:.1f}"},
        {"Metric": "N samples", "Value": str(len(valid))},
    ])


def residuals_chart(df: pd.DataFrame) -> go.Figure:
    if "forecast_price_h1" not in df.columns:
        return go.Figure()
    valid = df.dropna(subset=["actual_price", "forecast_price_h1"])
    residuals = valid["actual_price"].values - valid["forecast_price_h1"].values
    fig = go.Figure(go.Histogram(
        x=residuals, nbinsx=60,
        marker_color="#4C72B0", opacity=0.75,
    ))
    fig.update_layout(
        title="Forecast Residuals (Actual − Predicted)",
        xaxis_title="Residual ($/MWh)", yaxis_title="Count",
        template="plotly_white", height=250, margin=dict(t=50, b=30),
    )
    return fig


def fleet_heatmap(fleet_df: pd.DataFrame) -> go.Figure:
    """Panel 6: SoC heatmap across fleet."""
    pivot = fleet_df.pivot_table(index="t", columns="battery_id", values="soc_pct")
    step = max(1, len(pivot) // 200)
    pivot = pivot.iloc[::step]
    fig = go.Figure(go.Heatmap(
        z=pivot.values.T * 100,
        x=pivot.index.tolist(),
        y=pivot.columns.tolist(),
        colorscale="RdYlGn",
        zmin=0, zmax=100,
        colorbar=dict(title="SoC (%)"),
    ))
    fig.update_layout(
        title="Fleet SoC Heatmap (Battery × Timestep)",
        xaxis_title="Timestep", yaxis_title="Battery ID",
        height=400, margin=dict(t=50, b=30),
        template="plotly_white",
    )
    return fig


def efficiency_metrics(df: pd.DataFrame, capacity_kwh: float = 100.0) -> dict:
    total_charge = df["p_charge_kw"].sum() * 0.25       # kWh
    total_discharge = df["p_discharge_kw"].sum() * 0.25  # kWh
    rte = total_discharge / total_charge if total_charge > 1 else 0.0
    cycles = (total_charge + total_discharge) / (2 * capacity_kwh)
    return {
        "Total Charge (kWh)": round(total_charge, 1),
        "Total Discharge (kWh)": round(total_discharge, 1),
        "Round-Trip Efficiency (%)": round(rte * 100, 1),
        "Equivalent Full Cycles": round(cycles, 2),
        "Total Revenue ($)": round(df["revenue"].sum(), 2),
    }


# ---------------------------------------------------------------------------
# Main dashboard layout
# ---------------------------------------------------------------------------

def main():
    # Header
    st.title("⚡ AI Energy Storage Optimizer")
    st.caption("Mini Opticaster — Battery Dispatch via ML Forecasting + CVXPY LP Optimization")
    st.divider()

    # ------------------------------------------------------------------
    # Sidebar
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("Controls")

        # Data source
        st.subheader("Data Source")
        available_files = list(RESULTS_DIR.glob("*.parquet")) if RESULTS_DIR.exists() else []
        sim_files = [f for f in available_files if "fleet" not in f.name]
        fleet_files = [f for f in available_files if "fleet_simulation" in f.name]

        if sim_files:
            selected_file = st.selectbox(
                "Simulation results",
                [str(f) for f in sim_files],
                index=0,
            )
        else:
            selected_file = None
            st.info("No simulation results found. Click **Run Demo** to generate.")
            if st.button("Run Demo Simulation (30 days)", type="primary"):
                _run_demo_simulation()
                st.rerun()

        st.divider()

        # Battery parameters (display only)
        st.subheader("Battery Config")
        capacity_kwh = st.number_input("Capacity (kWh)", value=100.0, disabled=True)
        st.caption("Edit configs/battery_default.yaml to change parameters")

        st.divider()
        st.caption("Tesla Opticaster — Portfolio Project")
        st.caption("Forecast → Optimize → Simulate → Monitor")

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    if selected_file is None:
        st.warning("Run a simulation first: `python scripts/run_simulation.py --days 30 --synthetic`")
        st.code("python scripts/run_simulation.py --days 30 --synthetic", language="bash")
        return

    df = load_simulation_results(selected_file)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Date range filter
    min_date = df["timestamp"].min().date()
    max_date = df["timestamp"].max().date()
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("From", value=min_date, min_value=min_date, max_value=max_date)
    with col2:
        end_date = st.date_input("To", value=max_date, min_value=min_date, max_value=max_date)

    mask = (df["timestamp"].dt.date >= start_date) & (df["timestamp"].dt.date <= end_date)
    df_filtered = df[mask].copy()

    if df_filtered.empty:
        st.warning("No data for selected date range.")
        return

    # ------------------------------------------------------------------
    # KPI header row
    # ------------------------------------------------------------------
    eff = efficiency_metrics(df_filtered, capacity_kwh)
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Revenue", f"${eff['Total Revenue ($)']:,.2f}")
    k2.metric("Total Discharge", f"{eff['Total Discharge (kWh)']:,.0f} kWh")
    k3.metric("Round-Trip Efficiency", f"{eff['Round-Trip Efficiency (%)']:.1f}%")
    k4.metric("Equivalent Cycles", f"{eff['Equivalent Full Cycles']:.2f}")
    k5.metric("Steps Simulated", f"{len(df_filtered):,}")

    st.divider()

    # ------------------------------------------------------------------
    # Panel 1 + 2: Price forecast and SoC (side by side)
    # ------------------------------------------------------------------
    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(price_forecast_chart(df_filtered), use_container_width=True)
    with col_b:
        st.plotly_chart(soc_chart(df_filtered, capacity_kwh), use_container_width=True)

    # ------------------------------------------------------------------
    # Panel 3 + 4: Dispatch + Revenue
    # ------------------------------------------------------------------
    col_c, col_d = st.columns(2)
    with col_c:
        st.plotly_chart(dispatch_chart(df_filtered), use_container_width=True)
    with col_d:
        st.plotly_chart(revenue_chart(df_filtered), use_container_width=True)

    # ------------------------------------------------------------------
    # Panel 5: Forecast accuracy
    # ------------------------------------------------------------------
    st.subheader("Forecast Accuracy")
    col_e, col_f = st.columns([1, 2])
    with col_e:
        acc_df = accuracy_table(df_filtered)
        st.dataframe(acc_df, use_container_width=True, hide_index=True)
    with col_f:
        st.plotly_chart(residuals_chart(df_filtered), use_container_width=True)

    # ------------------------------------------------------------------
    # Panel 6: Fleet heatmap (if available)
    # ------------------------------------------------------------------
    if fleet_files:
        st.subheader("Fleet Overview")
        fleet_df = load_fleet_data()
        if fleet_df is not None:
            st.plotly_chart(fleet_heatmap(fleet_df), use_container_width=True)
            fleet_ids = fleet_df["battery_id"].unique()
            st.caption(f"Fleet: {len(fleet_ids)} batteries")

    # ------------------------------------------------------------------
    # Panel 7: Raw data table (expandable)
    # ------------------------------------------------------------------
    with st.expander("Raw Simulation Data"):
        st.dataframe(
            df_filtered.tail(200)[
                ["timestamp", "actual_price", "forecast_price_h1",
                 "p_charge_kw", "p_discharge_kw", "soc_pct", "revenue"]
            ].round(3),
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
