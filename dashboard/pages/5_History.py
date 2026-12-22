"""History Page: Searchable, filterable table of past reports and immutable approval audit log."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
import pandas as pd

from app.db import get_full_history, get_approval_history
from dashboard.ui_utils import (
    apply_custom_css,
    render_risk_badge,
    render_status_badge,
    render_energy_badge,
)

st.set_page_config(
    page_title="Report History | SIF Detection",
    page_icon="📜",
    layout="wide",
)

apply_custom_css()

st.title("📜 Report History & Compliance Audit Log")
st.markdown("Query, filter, and audit all historical near-miss reports and human-in-the-loop review actions.")

tab_reports, tab_audit = st.tabs(["📑 All Incident Reports", "🛡️ Human Approval Audit Log"])

# ==============================================================================
# TAB 1: Incident Reports Table with Filters
# ==============================================================================
with tab_reports:
    records = get_full_history()

    if not records:
        st.info("ℹ️ No reports in database. Ingest reports from the **Submit** page.")
        if st.button("Go to Submit"):
            st.switch_page("pages/1_Submit.py")
        st.stop()

    df = pd.DataFrame(records)

    # Filter Controls
    with st.expander("🔍 Filter & Search Options", expanded=True):
        f_col1, f_col2, f_col3 = st.columns(3)
        with f_col1:
            search_query = st.text_input("Text Search (ID, Site, Task, Description)", value="")
            site_options = ["All Sites"] + sorted(list(df["site"].dropna().unique()))
            selected_site = st.selectbox("Filter by Site", options=site_options)

        with f_col2:
            sif_filter = st.selectbox("SIF Determination", options=["All", "SIF Precursors Only", "Minor Events Only"])
            risk_options = ["All"] + ["Low", "Medium", "High", "Critical"]
            selected_risk = st.selectbox("Filter by Risk Rating", options=risk_options)

        with f_col3:
            status_options = ["All"] + sorted(list(df["approval_status"].dropna().unique()))
            selected_status = st.selectbox("Filter by Review Status", options=status_options)
            energy_options = sorted(list(df["energy_type"].dropna().unique()))
            selected_energies = st.multiselect("Filter by Energy Hazards", options=energy_options, default=[])

    # Apply Filters
    filtered_df = df.copy()

    if search_query.strip():
        q = search_query.strip().lower()
        mask = (
            filtered_df["report_id"].str.lower().str.contains(q, na=False)
            | filtered_df["site"].str.lower().str.contains(q, na=False)
            | filtered_df["task"].str.lower().str.contains(q, na=False)
            | filtered_df["description"].str.lower().str.contains(q, na=False)
        )
        filtered_df = filtered_df[mask]

    if selected_site != "All Sites":
        filtered_df = filtered_df[filtered_df["site"] == selected_site]

    if sif_filter == "SIF Precursors Only":
        filtered_df = filtered_df[filtered_df["is_sif_precursor"] == True]
    elif sif_filter == "Minor Events Only":
        filtered_df = filtered_df[filtered_df["is_sif_precursor"] == False]

    if selected_risk != "All":
        filtered_df = filtered_df[filtered_df["risk_label"] == selected_risk]

    if selected_status != "All":
        filtered_df = filtered_df[filtered_df["approval_status"] == selected_status]

    if selected_energies:
        filtered_df = filtered_df[filtered_df["energy_type"].isin(selected_energies)]

    st.markdown(f"Showing **{len(filtered_df)}** of **{len(df)}** total reports:")

    # Action bar
    act_col1, act_col2 = st.columns([3, 1])
    with act_col1:
        if not filtered_df.empty:
            sel_rep = st.selectbox(
                "Quick inspect report in Results page:",
                options=filtered_df["report_id"].tolist(),
                key="quick_select_rep",
            )
            if st.button("🔍 Open in Results Page"):
                st.session_state["selected_report_id"] = sel_rep
                st.switch_page("pages/2_Results.py")
    with act_col2:
        csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Export Table as CSV",
            data=csv_bytes,
            file_name="sif_filtered_reports.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # Format Display Table
    display_cols = [
        "report_id",
        "site",
        "date",
        "task",
        "is_sif_precursor",
        "energy_type",
        "risk_score",
        "risk_label",
        "approval_status",
        "cluster_count",
    ]
    show_df = filtered_df[[c for c in display_cols if c in filtered_df.columns]].copy()
    show_df["risk_score"] = show_df["risk_score"].round(1)

    st.dataframe(show_df, use_container_width=True, height=450)

# ==============================================================================
# TAB 2: Immutable Approval Audit Log
# ==============================================================================
with tab_audit:
    st.subheader("🛡️ Safety Approval Audit Trail")
    st.markdown(
        """
        Permanent compliance log of all human-in-the-loop decisions (Approve, Reject, Edit).
        Records authorizing reviewer, timestamp, rationales, and customized corrective actions.
        """
    )

    audit_records = get_approval_history()

    if not audit_records:
        st.info("ℹ️ No review actions recorded yet. Decisions made in the **Approval Queue** will appear here.")
    else:
        audit_df = pd.DataFrame(audit_records)
        st.write(f"Total Audit Entries: **{len(audit_df)}**")

        csv_audit = audit_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Export Audit Log CSV",
            data=csv_audit,
            file_name="sif_compliance_audit_log.csv",
            mime="text/csv",
        )

        st.dataframe(
            audit_df[["id", "timestamp", "report_id", "reviewer", "decision", "notes"]],
            use_container_width=True,
            height=400,
        )

