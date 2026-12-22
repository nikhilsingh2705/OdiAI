
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# =========================================
# CONFIGURATION
# =========================================

st.set_page_config(
    page_title="WattWise AI",
    page_icon="⚡",
    layout="wide"
)

BASE = Path("data/processed")

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
.metric-card {
    background: white;
    padding: 18px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


# =========================================
# LOAD DATA
# =========================================

@st.cache_data
def load_data():

    system = pd.read_csv(
        BASE / "peak_analysis/system_demand_15min.csv",
        parse_dates=["timestamp"]
    )

    consumers = pd.read_csv(
        BASE / "segmentation/consumer_segments.csv"
    )

    cluster_peak = pd.read_csv(
        BASE / "segment_peak_analysis/cluster_peak_contribution.csv"
    )

    top_consumers = pd.read_csv(
        BASE / "peak_analysis/consumer_peak_contribution.csv"
    )

    feeders = pd.read_csv(
        BASE / "peak_analysis/feeder_peak_contribution.csv"
    )

    cluster_demand = pd.read_csv(
        BASE / "segment_peak_analysis/cluster_demand_timeseries.csv",
        parse_dates=["timestamp"]
    )

    return system, consumers, cluster_peak, top_consumers, feeders, cluster_demand


try:
    system, consumers, cluster_peak, top_consumers, feeders, cluster_demand = load_data()

except Exception as e:
    st.error(f"Dataset loading failed: {e}")
    st.info("Please run the preprocessing, peak analysis and segmentation scripts first.")
    st.stop()


# =========================================
# HEADER
# =========================================

st.title("⚡ WattWise AI")
st.subheader("Smart Meter Intelligence & Demand Response Platform")

st.markdown(
    "Transforming smart-meter data into consumer insights, "
    "peak-demand attribution and intelligent demand-response strategies."
)

st.divider()


# =========================================
# KPI CARDS
# =========================================

peak_row = system.loc[system["total_demand_kw"].idxmax()]
peak_time = peak_row["timestamp"]
peak_demand = peak_row["total_demand_kw"]

c1, c2, c3, c4 = st.columns(4)

c1.metric("Observed Peak Demand", f"{peak_demand:,.1f} kW")
c2.metric("Peak Time", peak_time.strftime("%d %b %I:%M %p"))
c3.metric("Consumers", consumers["contract_account_code"].nunique())
c4.metric("Segments", consumers["cluster"].nunique())


# =========================================
# NAVIGATION
# =========================================

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 System Analytics",
    "👥 Consumer Segments",
    "🎯 Peak Attribution",
    "⚡ DR Simulator"
])


# =========================================
# TAB 1: SYSTEM ANALYTICS
# =========================================

with tab1:

    st.header("System Demand Monitoring")

    fig = px.line(
        system,
        x="timestamp",
        y="total_demand_kw",
        title="15-Minute Electricity Demand"
    )

    fig.add_trace(go.Scatter(
        x=[peak_time],
        y=[peak_demand],
        mode="markers",
        name="System Peak",
        marker=dict(color="red", size=12)
    ))

    fig.update_layout(
        xaxis_title="Time",
        yaxis_title="Demand (kW)",
        hovermode="x unified"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Daily Peak Demand")

    daily = system.copy()
    daily["date"] = daily["timestamp"].dt.date

    daily_peak = daily.groupby("date", as_index=False)[
        "total_demand_kw"
    ].max()

    fig2 = px.bar(
        daily_peak,
        x="date",
        y="total_demand_kw",
        title="Daily Maximum Demand"
    )

    st.plotly_chart(fig2, use_container_width=True)


# =========================================
# TAB 2: CONSUMER SEGMENTATION
# =========================================

with tab2:

    st.header("AI-Based Consumer Segmentation")

    counts = consumers.groupby(
        "cluster"
    ).size().reset_index(name="consumer_count")

    fig = px.pie(
        counts,
        names="cluster",
        values="consumer_count",
        hole=0.5,
        title="Consumer Distribution by Behaviour"
    )

    st.plotly_chart(fig, use_container_width=True)

    summary = consumers.groupby("cluster").agg(
        consumer_count=("contract_account_code", "count"),
        average_demand=("average_demand_kw", "mean"),
        maximum_demand=("maximum_demand_kw", "mean"),
        total_energy=("total_import_kwh", "sum")
    ).reset_index()

    st.subheader("Cluster Statistics")
    st.dataframe(summary.round(2), use_container_width=True)

    selected_cluster = st.selectbox(
        "Explore Consumer Segment",
        sorted(consumers["cluster"].unique())
    )

    selected = consumers[
        consumers["cluster"] == selected_cluster
    ]

    st.dataframe(
        selected.sort_values(
            "average_demand_kw",
            ascending=False
        ),
        use_container_width=True
    )


# =========================================
# TAB 3: PEAK ATTRIBUTION
# =========================================

with tab3:

    st.header("Coincident Peak Contribution")

    st.write(
        f"Observed system peak: **{peak_demand:,.2f} kW** "
        f"at **{peak_time}**"
    )

    fig = px.bar(
        cluster_peak,
        x="cluster",
        y="contribution_pct",
        color="cluster",
        text="contribution_pct",
        title="Consumer Segment Peak Contribution"
    )

    fig.update_traces(texttemplate="%{text:.2f}%")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Top Peak-Contributing Consumers")

    st.dataframe(
        top_consumers.head(20),
        use_container_width=True
    )

    st.subheader("Top Peak-Contributing Feeders")

    st.dataframe(
        feeders.head(20),
        use_container_width=True
    )


# =========================================
# TAB 4: DEMAND RESPONSE SIMULATOR
# =========================================

with tab4:

    st.header("Demand Response Impact Simulator")

    st.info(
        "Explore a hypothetical load-shifting scenario. "
        "The simulator uses adjustable flexibility assumptions "
        "and preserves the total energy shifted."
    )

    selected_cluster = st.selectbox(
        "Select consumer segment",
        sorted(cluster_peak["cluster"].unique()),
        key="simulation_cluster"
    )

    participation = st.slider(
        "Consumer participation (%)",
        0, 100, 50
    )

    flexibility = st.slider(
        "Assumed shiftable demand (%)",
        0, 50, 20
    )

    shift_start = st.slider(
        "Start shifting hour",
        0, 22, 11
    )

    shift_end = st.slider(
        "End shifting hour",
        shift_start + 1, 23, min(14, shift_start + 1)
    )

    target_start = st.slider(
        "Rescheduling start hour",
        0, 22, 14
    )

    target_end = st.slider(
        "Rescheduling end hour",
        target_start + 1, 23, min(17, target_start + 1)
    )

    simulation_date = st.date_input(
        "Simulation date",
        value=peak_time.date()
    )

    if st.button("Run Simulation", type="primary"):

        day = system[
            system["timestamp"].dt.date == simulation_date
        ].sort_values("timestamp")

        cluster_day = cluster_demand[
            cluster_demand["timestamp"].dt.date == simulation_date
        ].sort_values("timestamp")

        if len(day) != 96 or len(cluster_day) != 96:
            st.error("Please select a date with complete 15-minute readings.")
            st.stop()

        if shift_start < 0 or target_start < 0:
            st.error("Invalid shifting window.")
            st.stop()

        if not (
            shift_end <= target_start or
            target_end <= shift_start
        ):
            st.error("Source and target windows must not overlap.")
            st.stop()

        cluster_col = str(selected_cluster)

        if cluster_col not in cluster_day.columns:
            st.error("Cluster data not available.")
            st.stop()

        baseline = day["total_demand_kw"].to_numpy()
        cluster_load = cluster_day[cluster_col].to_numpy()

        hours = day["timestamp"].dt.hour.to_numpy()

        source = (hours >= shift_start) & (hours < shift_end)
        target = (hours >= target_start) & (hours < target_end)

        fraction = participation / 100 * flexibility / 100

        simulated = baseline.copy()

        # Estimate energy to shift
        energy_shifted = (
            cluster_load[source].sum() * 0.25 * fraction
        )

        # Remove demand from source intervals
        simulated[source] -= cluster_load[source] * fraction

        # Distribute same energy to target intervals
        extra_kw = energy_shifted / (0.25 * target.sum())

        simulated[target] += extra_kw

        old_peak = baseline.max()
        new_peak = simulated.max()

        reduction = old_peak - new_peak
        reduction_pct = reduction / old_peak * 100

        st.subheader("Simulation Results")

        a, b, c = st.columns(3)

        a.metric("Baseline Peak", f"{old_peak:,.2f} kW")
        b.metric("New Peak", f"{new_peak:,.2f} kW")
        c.metric("Potential Reduction", f"{reduction_pct:.2f}%")

        st.metric(
            "Energy Shifted",
            f"{energy_shifted:.2f} kWh"
        )

        chart = go.Figure()

        chart.add_trace(go.Scatter(
            x=day["timestamp"],
            y=baseline,
            name="Baseline Demand"
        ))

        chart.add_trace(go.Scatter(
            x=day["timestamp"],
            y=simulated,
            name="Simulated Demand"
        ))

        chart.update_layout(
            title="Baseline vs Simulated Demand",
            xaxis_title="Time",
            yaxis_title="Demand (kW)",
            hovermode="x unified"
        )

        st.plotly_chart(chart, use_container_width=True)

        st.warning(
            "Illustrative simulation only. Actual consumer flexibility "
            "and achievable peak reduction have not yet been validated."
        )


# =========================================
# FOOTER
# =========================================

st.divider()

st.caption(
    "WattWise AI | Odisha Energy Innovation Hackathon | "
    "AI-powered smart meter analytics and demand response"
)
