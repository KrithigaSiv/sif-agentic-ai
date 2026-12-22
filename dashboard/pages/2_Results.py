"""Results Page: Detailed incident analysis, citations, pattern findings, and corrective actions."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
from app.db import get_all_reports, get_report, get_analysis_result, get_approval_history
from dashboard.ui_utils import (
    apply_custom_css,
    render_risk_badge,
    render_status_badge,
    render_energy_badge,
    RISK_COLORS,
)

st.set_page_config(
    page_title="Incident Results | SIF Detection",
    page_icon="🔍",
    layout="wide",
)

apply_custom_css()

st.title("🔍 Incident Analysis Results")
st.markdown("Inspect comprehensive multi-agent safety intelligence for any ingested near-miss report.")

# Get all reports for selection dropdown
all_reports = get_all_reports()

if not all_reports:
    st.info("ℹ️ No reports found in database. Please submit a report first on the **Submit** page.")
    if st.button("Go to Submit Page"):
        st.switch_page("pages/1_Submit.py")
    st.stop()

# Determine initially selected report
report_ids = [r["report_id"] for r in all_reports]
default_id = st.session_state.get("selected_report_id", report_ids[-1])
default_index = report_ids.index(default_id) if default_id in report_ids else 0

selected_report_id = st.selectbox(
    "Select Incident Report to Inspect",
    options=report_ids,
    index=default_index,
    help="Search or select a report ID to review full agent analysis.",
)

# Fetch Report and Analysis Results
report = get_report(selected_report_id)
analysis = get_analysis_result(selected_report_id)

if not report:
    st.error(f"Report details for '{selected_report_id}' could not be loaded.")
    st.stop()

# Top Summary Banner
st.divider()
header_col1, header_col2, header_col3 = st.columns([2, 1, 1])

with header_col1:
    st.markdown(f"### Report **{report['report_id']}**")
    st.markdown(f"📍 **Location:** `{report['site']}` | 📅 **Date:** `{report['date']}` | 🔨 **Task:** `{report['task']}`")

with header_col2:
    if analysis:
        st.markdown("**SIF Precursor Determination**")
        if analysis.get("is_sif_precursor"):
            st.markdown(
                '<span style="background-color: #e74c3c22; color: #e74c3c; border: 1px solid #e74c3c; padding: 4px 12px; border-radius: 14px; font-weight: 700;">🚨 YES — SIF PRECURSOR</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<span style="background-color: #28a74522; color: #28a745; border: 1px solid #28a745; padding: 4px 12px; border-radius: 14px; font-weight: 700;">✅ NO — MINOR EVENT</span>',
                unsafe_allow_html=True,
            )
    else:
        st.info("Analysis pending.")

with header_col3:
    if analysis:
        st.markdown("**Human Review Status**")
        st.markdown(render_status_badge(analysis.get("approval_status", "Not Required")), unsafe_allow_html=True)

st.divider()

# Incident Narrative & Metadata
with st.container():
    st.subheader("📋 Incident Narrative")
    st.markdown(
        f"""
        <div class="safety-card">
            <p style="font-size: 1.05em; line-height: 1.5; margin: 0;">{report['description']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    missing = report.get("missing_fields", [])
    if missing:
        st.warning(f"⚠️ **Incomplete Intake Data:** The intake agent flagged missing fields: `{', '.join(missing)}`.")

if not analysis:
    st.info("This report has been ingested but has not yet completed analysis.")
    st.stop()

# 4 Key Metric Tiles
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.markdown(
        f"""
        <div class="safety-card">
            <div class="metric-label">High-Energy Hazard</div>
            <div class="metric-value">{render_energy_badge(analysis.get('energy_type', 'None'))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with m2:
    st.markdown(
        f"""
        <div class="safety-card">
            <div class="metric-label">Risk Rating</div>
            <div class="metric-value">{render_risk_badge(analysis.get('risk_label', 'Low'), analysis.get('risk_score', 0))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with m3:
    st.markdown(
        f"""
        <div class="safety-card">
            <div class="metric-label">Direct Barrier Status</div>
            <div class="metric-value" style="font-size: 1.1em; padding-top: 4px;">
                {'🛡️ Present (Defeated)' if analysis.get('direct_control_present') else '❌ Absent / Bypassed'}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with m4:
    conf = float(analysis.get("confidence", 0.0))
    st.markdown(
        f"""
        <div class="safety-card">
            <div class="metric-label">Model Confidence</div>
            <div class="metric-value" style="font-size: 1.25em; padding-top: 2px;">{conf * 100:.0f}%</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

# Failed Control & SIF Reasoning
col_reason1, col_reason2 = st.columns(2)
with col_reason1:
    st.markdown("#### ⚠️ Failed or Absent Safety Control")
    st.markdown(
        f"""
        <div class="safety-card" style="border-left: 4px solid #e74c3c;">
            <strong>Identified Barrier Failure:</strong><br>
            {analysis.get('failed_control') or 'No primary control failure identified.'}
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_reason2:
    st.markdown("#### 🧠 Energy-Based Safety Reasoning")
    st.markdown(
        f"""
        <div class="safety-card" style="border-left: 4px solid #3498db;">
            <strong>Agent Determination:</strong><br>
            {analysis.get('reasoning') or 'Standard low-energy hazard without potential for serious injury or fatality.'}
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()

# RAG Citations (OSHA Standards & Company SOPs)
st.subheader("📚 RAG Regulatory Citations (OSHA Standards & Company SOPs)")
st.markdown("Authoritative standards retrieved from ChromaDB vector store matching the identified hazard and failed control:")

citations = analysis.get("citations", [])
if not citations:
    st.info("ℹ️ No specific regulatory citations attached (incident was classified as minor non-SIF event, or no matching standard found).")
else:
    for idx, c in enumerate(citations):
        source = c.get("source_file", "Unknown Standard")
        sec = c.get("section_id", "General")
        title = c.get("title", "Standard Procedure")
        snippet = c.get("snippet", "")
        score = c.get("relevance_score", 0.0)

        with st.expander(f"📖 **{title}** — `{source}` Sec `{sec}` (Similarity: {score:.2f})", expanded=(idx == 0)):
            st.markdown(f"**Section ID:** `{sec}` | **Document:** `{source}`")
            st.markdown(
                f"""
                <div class="citation-box">
                    <em>"{snippet}"</em>
                </div>
                """,
                unsafe_allow_html=True,
            )

st.divider()

# Pattern Detection Findings
st.subheader("🔄 Pattern Detection & Recurring Site Clusters")
pat_detected = analysis.get("pattern_detected", False)
cluster_count = analysis.get("cluster_count", 0)
matched_ids = analysis.get("matching_report_ids", [])
summary = analysis.get("pattern_summary", "No historical patterns detected.")

col_pat1, col_pat2 = st.columns([1, 2])
with col_pat1:
    if pat_detected:
        st.error(f"🚨 **Repeat Pattern Detected!** Found **{cluster_count}** related reports at `{report['site']}`.")
    else:
        st.success(f"✅ **No Cluster:** Isolated incident. No recurring trend detected at `{report['site']}`.")
    if matched_ids:
        st.markdown(f"**Linked Report IDs:** `{', '.join(matched_ids)}`")

with col_pat2:
    st.markdown(f"**Cluster Analysis Summary:**\n\n{summary}")

st.divider()

# Risk Factor Explanation
st.subheader("📈 Deterministic Risk Score Explanation")
st.markdown(
    f"""
    **Overall Risk Score:** `{analysis.get('risk_score', 0):.1f} / 100` ({analysis.get('risk_label')})  
    **Formula:** `Energy Severity Weight × Control Factor × Recurrence Multiplier × Confidence Scale`  
    
    > **Calculation Breakdown:**  
    > {analysis.get('risk_explanation', 'N/A')}
    """
)

st.divider()

# Recommended Corrective Actions (Hierarchy of Controls)
st.subheader("🛠️ Recommended Corrective Actions (NIOSH Hierarchy of Controls)")
actions_data = analysis.get("recommended_actions", {})
imm_actions = actions_data.get("immediate_actions", [])
lt_controls = actions_data.get("long_term_controls", [])
action_summary = actions_data.get("summary", "")

if action_summary:
    st.info(f"💡 **Executive Action Summary:** {action_summary}")

col_act1, col_act2 = st.columns(2)
with col_act1:
    st.markdown("#### 🚨 Immediate Containment Actions")
    if not imm_actions:
        st.caption("No immediate containment actions required.")
    for a in imm_actions:
        p_color = "#e74c3c" if a.get("priority") == "Immediate" else "#f39c12"
        st.markdown(
            f"""
            <div class="safety-card" style="border-left: 4px solid {p_color};">
                <strong>{a.get('title')}</strong> <span class="badge" style="background-color: {p_color}22; color: {p_color};">{a.get('priority')}</span><br>
                <p style="margin: 6px 0; font-size: 0.95em;">{a.get('description')}</p>
                <small style="color: #95a5a6;">Owner: <b>{a.get('suggested_owner')}</b> | Target: <b>{a.get('target_timeline_days', 1)} days</b></small>
            </div>
            """,
            unsafe_allow_html=True,
        )

with col_act2:
    st.markdown("#### 🛡️ Long-Term Systemic Controls")
    if not lt_controls:
        st.caption("No long-term systemic controls specified.")
    for a in lt_controls:
        st.markdown(
            f"""
            <div class="safety-card" style="border-left: 4px solid #2980b9;">
                <strong>{a.get('title')}</strong> <span class="badge" style="background-color: rgba(41, 128, 185, 0.2); color: #2980b9;">{a.get('hierarchy_level')}</span><br>
                <p style="margin: 6px 0; font-size: 0.95em;">{a.get('description')}</p>
                <small style="color: #95a5a6;">Owner: <b>{a.get('suggested_owner')}</b> | Target: <b>{a.get('target_timeline_days', 14)} days</b></small>
            </div>
            """,
            unsafe_allow_html=True,
        )

# Audit Trail for this report
history_records = get_approval_history(selected_report_id)
if history_records:
    st.divider()
    st.subheader("📜 Review Decision Audit Trail")
    for h in history_records:
        st.markdown(
            f"""
            <div class="safety-card">
                <strong>Decision:</strong> {render_status_badge(h['decision'])} by <b>{h['reviewer']}</b> at <code>{h['timestamp']}</code><br>
                <p style="margin-top: 6px; font-size: 0.95em;"><strong>Notes:</strong> {h['notes'] or 'No reviewer notes provided.'}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

