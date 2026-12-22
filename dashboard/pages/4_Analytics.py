"""Analytics Page: Safety intelligence visualizations, trends, and risk distributions via Plotly."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from app.db import get_full_history
from dashboard.ui_utils import apply_custom_css, RISK_COLORS

st.set_page_config(
    page_title="Safety Analytics | SIF Detection",
    page_icon="📊",
    layout="wide",
)

apply_custom_css()

st.title("📊 Safety Intelligence & Analytics")
st.markdown("Macro safety metrics, hazard recurrence trends, and energy distributions across operations.")

# Load data
records = get_full_history()

if not records:
    st.info("ℹ️ No incident data available yet. Please ingest reports to generate analytics.")
    if st.button("Submit Reports"):
        st.switch_page("pages/1_Submit.py")
    st.stop()

df = pd.DataFrame(records)

# KPI Metric Row
total_reports = len(df)
sif_df = df[df["is_sif_precursor"] == True]
sif_count = len(sif_df)
sif_pct = (sif_count / total_reports * 100) if total_reports > 0 else 0.0

high_crit_df = df[df["risk_label"].isin(["High", "Critical"])]
high_crit_count = len(high_crit_df)
high_crit_pct = (high_crit_count / total_reports * 100) if total_reports > 0 else 0.0

avg_risk = df["risk_score"].mean() if "risk_score" in df.columns else 0.0

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.metric(label="Total Ingested Reports", value=total_reports)
with k2:
    st.metric(label="SIF Precursors Flagged", value=f"{sif_count} ({sif_pct:.1f}%)")
with k3:
    st.metric(label="High & Critical Hazards", value=f"{high_crit_count} ({high_crit_pct:.1f}%)")
with k4:
    st.metric(label="Average Risk Score", value=f"{avg_risk:.1f} / 100")

st.divider()

# Row 1: SIF vs Non-SIF + Risk Level Distribution
col_c1, col_c2 = st.columns(2)

with col_c1:
    st.subheader("⚖️ SIF Precursors vs Minor Non-SIF Events")
    sif_labels = ["SIF Precursor (High Energy + Barrier Failure)", "Minor Event (Low Energy / Control Held)"]
    sif_values = [sif_count, total_reports - sif_count]
    fig_sif = go.Figure(
        data=[
            go.Pie(
                labels=sif_labels,
                values=sif_values,
                hole=0.55,
                marker=dict(colors=["#e74c3c", "#28a745"]),
                textinfo="label+percent+value",
            )
        ]
    )
    fig_sif.update_layout(
        showlegend=False,
        margin=dict(t=20, b=20, l=10, r=10),
        height=320,
    )
    st.plotly_chart(fig_sif, use_container_width=True)

with col_c2:
    st.subheader("🎯 Risk Rating Distribution")
    risk_order = ["Low", "Medium", "High", "Critical"]
    risk_counts = df["risk_label"].value_counts().reindex(risk_order, fill_value=0)
    fig_risk = px.bar(
        x=risk_counts.index,
        y=risk_counts.values,
        labels={"x": "Risk Category", "y": "Report Count"},
        color=risk_counts.index,
        color_discrete_map=RISK_COLORS,
        text=risk_counts.values,
    )
    fig_risk.update_layout(
        showlegend=False,
        margin=dict(t=20, b=20, l=10, r=10),
        height=320,
        xaxis_title="",
        yaxis_title="Incidents",
    )
    st.plotly_chart(fig_risk, use_container_width=True)

st.divider()

# Row 2: Risk by Energy Type + Risk by Site
col_c3, col_c4 = st.columns(2)

with col_c3:
    st.subheader("⚡ Energy Hazard Types (Precursors)")
    # Filter to SIF precursor events for meaningful energy breakdown
    if not sif_df.empty:
        energy_counts = sif_df["energy_type"].value_counts().reset_index()
        energy_counts.columns = ["Energy Type", "Count"]
        fig_energy = px.bar(
            energy_counts,
            x="Count",
            y="Energy Type",
            orientation="h",
            color="Count",
            color_continuous_scale="Reds",
            text="Count",
        )
        fig_energy.update_layout(
            yaxis=dict(autorange="reversed"),
            margin=dict(t=20, b=20, l=10, r=10),
            height=340,
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig_energy, use_container_width=True)
    else:
        st.caption("No SIF precursors flagged yet.")

with col_c4:
    st.subheader("📍 Risk Exposure by Jobsite")
    site_agg = df.groupby("site").agg(
        Total_Reports=("report_id", "count"),
        Avg_Risk=("risk_score", "mean"),
        SIF_Count=("is_sif_precursor", "sum"),
    ).reset_index().sort_values(by="Avg_Risk", ascending=False).head(10)

    fig_site = px.bar(
        site_agg,
        x="site",
        y="Avg_Risk",
        color="Avg_Risk",
        color_continuous_scale="Oranges",
        text=site_agg["Avg_Risk"].round(1),
        labels={"site": "Jobsite", "Avg_Risk": "Average Risk Score (0-100)"},
    )
    fig_site.update_layout(
        margin=dict(t=20, b=20, l=10, r=10),
        height=340,
        coloraxis_showscale=False,
        xaxis_tickangle=-25,
    )
    st.plotly_chart(fig_site, use_container_width=True)

st.divider()

# Row 3: Reports Over Time
st.subheader("📅 Incident Volume & SIF Precursor Detection Over Time")
if "date" in df.columns:
    # Filter valid dates
    time_df = df[df["date"].str.contains(r"^\d{4}-\d{2}-\d{2}$", na=False)].copy()
    if not time_df.empty:
        time_df = time_df.sort_values(by="date")
        time_agg = time_df.groupby(["date", "is_sif_precursor"]).size().reset_index(name="count")
        time_agg["Status"] = time_agg["is_sif_precursor"].map({True: "SIF Precursor", False: "Minor Near Miss"})

        fig_time = px.bar(
            time_agg,
            x="date",
            y="count",
            color="Status",
            color_discrete_map={"SIF Precursor": "#e74c3c", "Minor Near Miss": "#3498db"},
            barmode="stack",
            labels={"date": "Incident Date", "count": "Report Volume"},
        )
        fig_time.update_layout(
            margin=dict(t=20, b=20, l=10, r=10),
            height=320,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_time, use_container_width=True)
    else:
        st.caption("Standard YYYY-MM-DD date timestamps will populate the timeline chart.")

