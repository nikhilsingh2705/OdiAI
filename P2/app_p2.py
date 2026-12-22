
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(
    page_title="WattWise AI",
    page_icon="⚡",
    layout="wide"
)

BASE = Path("data/processed")
PEAK = BASE / "peak_analysis"
SEG = BASE / "segmentation"
SEG_PEAK = BASE / "segment_peak_analysis"

# -------------------------------
# LOAD EXISTING RESULTS
# -------------------------------

@st.cache_data
def load_data():
    system = pd.read_csv(
        PEAK / "system_demand_15min.csv",
        parse_dates=["timestamp"]
    )

    consumers = pd.read_csv(
        SEG / "consumer_segments.csv"
    )

    cluster_peak = pd.read_csv(
        SEG_PEAK / "cluster_peak_contribution.csv"
    )

    top_consumers = pd.read_csv(
        PEAK / "consumer_peak_contribution.csv"
    )

    feeders = pd.read_csv(
        PEAK / "feeder_peak_contribution.csv"
    )

    cluster_demand = pd.read_csv(
        SEG_PEAK / "cluster_demand_timeseries.csv",
        parse_dates=["timestamp"],
        index_col="timestamp"
    )

    return (
        system, consumers, cluster_peak,
        top_consumers, feeders, cluster_demand
    )

try:
    (
        system, consumers, cluster_peak,
        top_consumers, feeders, cluster_demand
    ) = load_data()

except Exception as e:
    st.error(f"Could not load project results: {e}")
    st.info(
        "Run peak_analysis.py, consumer_segmentation.py "
        "and segment_peak_analysis.py first."
    )
    st.stop()

# -------------------------------
# HEADER
# -------------------------------

st.title("⚡ WattWise AI")
st.subheader(
    "Behaviour-Aware Smart Meter Analytics "
    "and Intelligent Demand Response"
)

st.caption(
    "July 2026 demonstration dataset | "
    "1,087 smart meters | 15-minute interval analysis"
)

st.divider()

# -------------------------------
# SYSTEM KPIs
# -------------------------------

peak_row = system.loc[system["total_demand_kw"].idxmax()]
peak_demand = peak_row["total_demand_kw"]
peak_time = peak_row["timestamp"]

c1, c2, c3, c4 = st.columns(4)

c1.metric("Observed System Peak", f"{peak_demand:,.1f} kW")
c2.metric("Peak Time", peak_time.strftime("%d %b, %I:%M %p"))
c3.metric("Consumers Analysed", f"{consumers.shape[0]:,}")
c4.metric("Consumer Segments", consumers["cluster"].nunique())

# -------------------------------
# NAVIGATION
# -------------------------------

tab1, tab2, tab3, tab4 = st.tabs([
    "System Analytics",
    "Consumer Segmentation",
    "Peak Attribution",
    "Demand Response Simulator"
])

# ==========================================
# TAB 1: SYSTEM ANALYTICS
# ==========================================

with tab1:
    st.header("System Demand Analytics")

    fig = px.line(
        system,
        x="timestamp",
        y="total_demand_kw",
        title="15-Minute System Demand Profile",
        labels={
            "timestamp": "Time",
            "total_demand_kw": "Demand (kW)"
        }
    )

    fig.add_scatter(
        x=[peak_time],
        y=[peak_demand],
        mode="markers",
        marker=dict(size=12, color="red"),
        name="Observed Peak"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Daily Peak Demand")

    daily = system.copy()
    daily["date"] = daily["timestamp"].dt.date

    daily_peak = (
        daily.groupby("date")["total_demand_kw"]
        .max()
        .reset_index()
    )

    fig2 = px.bar(
        daily_peak,
        x="date",
        y="total_demand_kw",
        title="Daily Maximum Demand",
        labels={
            "date": "Date",
            "total_demand_kw": "Peak Demand (kW)"
        }
    )

    st.plotly_chart(fig2, use_container_width=True)


# ==========================================
# TAB 2: CONSUMER SEGMENTATION
# ==========================================

with tab2:
    st.header("Consumer Behaviour Segmentation")

    cluster_counts = (
        consumers.groupby("cluster")
        .size()
        .reset_index(name="consumers")
    )

    fig = px.pie(
        cluster_counts,
        names="cluster",
        values="consumers",
        hole=0.45,
        title="Consumer Distribution Across Segments"
    )

    st.plotly_chart(fig, use_container_width=True)

    summary = (
        consumers.groupby("cluster")
        .agg(
            consumers=("contract_account_code", "count"),
            average_demand=("average_demand_kw", "mean"),
            maximum_demand=("maximum_demand_kw", "mean"),
            total_energy=("total_import_kwh", "sum")
        )
        .reset_index()
    )

    st.subheader("Segment Characteristics")
    st.dataframe(summary, use_container_width=True)

    st.subheader("Explore a Consumer Segment")

    selected = st.selectbox(
        "Select consumer segment",
        sorted(consumers["cluster"].unique())
    )

    subset = consumers[consumers["cluster"] == selected]

    st.write(f"Consumers in Cluster {selected}: {len(subset)}")

    st.dataframe(
        subset.sort_values(
            "average_demand_kw",
            ascending=False
        ).head(20),
        use_container_width=True
    )


# ==========================================
# TAB 3: PEAK ATTRIBUTION
# ==========================================

with tab3:
    st.header("Coincident Peak Contribution")

    st.write(
        f"Observed peak: **{peak_time}** | "
        f"**{peak_demand:,.2f} kW**"
    )

    fig = px.bar(
        cluster_peak,
        x="cluster",
        y="contribution_pct",
        color="cluster",
        title="Segment Contribution at System Peak",
        labels={
            "cluster": "Consumer Segment",
            "contribution_pct": "Contribution (%)"
        }
    )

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


# ==========================================
# TAB 4: DEMAND RESPONSE SIMULATOR
# ==========================================

with tab4:
    st.header("Demand Response Impact Simulator")

    st.info(
        "Scenario simulation: Select a consumer segment and "
        "assumed flexible-load participation. The simulator "
        "shifts selected demand to a later time window while "
        "preserving total daily energy."
    )

    cluster_options = sorted(
        cluster_peak["cluster"].unique()
    )

    selected_cluster = st.selectbox(
        "Select target consumer segment",
        cluster_options,
        key="sim_cluster"
    )

    participation = st.slider(
        "Consumer participation assumption (%)",
        0, 100, 50, 5
    )

    flexibility = st.slider(
        "Assumed shiftable demand (%)",
        0, 50, 20, 5
    )

    source_start = st.selectbox(
        "Start of shifting window",
        list(range(0, 24)),
        index=11
    )

    source_end = st.selectbox(
        "End of shifting window (exclusive)",
        list(range(source_start + 1, 25)),
        index=min(14 - source_start - 1, 24 - source_start - 1)
    )

    target_start = st.selectbox(
        "Start of rescheduled window",
        list(range(0, 24)),
        index=14
    )

    target_end = st.selectbox(
        "End of rescheduled window (exclusive)",
        list(range(target_start + 1, 25)),
        index=min(17 - target_start - 1, 24 - target_start - 1)
    )

    # Select the day containing the observed system peak
    peak_day = peak_time.date()

    selected_day = st.date_input(
        "Select simulation date",
        value=peak_day,
        min_value=system["timestamp"].dt.date.min(),
        max_value=system["timestamp"].dt.date.max()
    )

    if st.button("Run Demand Response Simulation", type="primary"):

        day_system = system[
            system["timestamp"].dt.date == selected_day
        ].copy()

        day_clusters = cluster_demand[
            cluster_demand.index.date == selected_day
        ].copy()

        cluster_column = selected_cluster

        if cluster_column not in day_clusters.columns:
            st.error("Selected cluster demand is unavailable.")
            st.stop()

        day_system = day_system.sort_values("timestamp")
        day_clusters = day_clusters.sort_index()

        if len(day_system) != 96:
            st.warning(
                "This date does not contain a complete 96-interval "
                "day. Choose a date with complete data."
            )
            st.stop()

        baseline = day_system["total_demand_kw"].to_numpy()
        simulated = baseline.copy()

        cluster_load = day_clusters[
            cluster_column
        ].to_numpy()

        hours = day_system["timestamp"].dt.hour.to_numpy()

        source_mask = (
            (hours >= source_start) &
            (hours < source_end)
        )

        target_mask = (
            (hours >= target_start) &
            (hours < target_end)
        )

        if np.any(source_mask & target_mask):
            st.error("Source and target windows must not overlap.")
            st.stop()

        if not source_mask.any() or not target_mask.any():
            st.error("Invalid shifting window.")
            st.stop()

        shift_fraction = participation / 100 * flexibility / 100

        # Shift selected segment demand from source to target.
        shifted_energy = (
            cluster_load[source_mask].sum()
            * shift_fraction
            * 0.25
        )

        reduction_kw = (
            cluster_load[source_mask] * shift_fraction
        )

        simulated[source_mask] -= reduction_kw

        # Redistribute the same energy across target intervals.
        added_kw = shifted_energy / (
            0.25 * target_mask.sum()
        )

        simulated[target_mask] += added_kw

        baseline_peak = baseline.max()
        new_peak = simulated.max()

        reduction = baseline_peak - new_peak
        reduction_pct = (
            reduction / baseline_peak * 100
            if baseline_peak else 0
        )

        st.session_state["simulation"] = {
            "timestamp": day_system["timestamp"],
            "baseline": baseline,
            "simulated": simulated,
            "shifted_energy": shifted_energy,
            "baseline_peak": baseline_peak,
            "new_peak": new_peak,
            "reduction": reduction,
            "reduction_pct": reduction_pct,
            "participation": participation,
            "flexibility": flexibility
        }

    if "simulation" in st.session_state:
        result = st.session_state["simulation"]

        a, b, c = st.columns(3)

        a.metric(
            "Baseline Peak",
            f"{result['baseline_peak']:,.2f} kW"
        )

        b.metric(
            "Optimised Scenario Peak",
            f"{result['new_peak']:,.2f} kW",
            delta=f"{-result['reduction']:,.2f} kW"
        )

        c.metric(
            "Potential Peak Reduction",
            f"{result['reduction_pct']:.2f}%"
        )

        st.metric(
            "Energy Shifted",
            f"{result['shifted_energy']:.2f} kWh"
        )

        comparison = pd.DataFrame({
            "timestamp": result["timestamp"],
            "Baseline Demand": result["baseline"],
            "Simulated Demand": result["simulated"]
        })

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=comparison["timestamp"],
            y=comparison["Baseline Demand"],
            mode="lines",
            name="Baseline Demand"
        ))

        fig.add_trace(go.Scatter(
            x=comparison["timestamp"],
            y=comparison["Simulated Demand"],
            mode="lines",
            name="Simulated Demand"
        ))

        fig.update_layout(
            title="Baseline vs Simulated Demand",
            xaxis_title="Time",
            yaxis_title="Demand (kW)",
            hovermode="x unified"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.success(
            "Simulation complete. This is a hypothetical "
            "demand-response scenario, not measured savings."
        )

st.divider()

st.caption(
    "WattWise AI | Odisha Energy Innovation Hackathon | "
    "Prototype demonstration using July 2026 smart-meter data"
)
