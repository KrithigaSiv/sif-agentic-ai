"""Approval Queue Page: Human-in-the-loop review interface for High and Critical SIF precursors."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
from app.db import get_pending_approvals
from app.graph import resume_report
from dashboard.ui_utils import (
    apply_custom_css,
    render_risk_badge,
    render_status_badge,
    render_energy_badge,
)

st.set_page_config(
    page_title="Approval Queue | SIF Detection",
    page_icon="⚡",
    layout="wide",
)

apply_custom_css()

st.title("⚡ Human-in-the-Loop Approval Queue")
st.markdown(
    """
    Workplace safety governance requires formal sign-off for **High** and **Critical** SIF precursor hazards.
    Review the agent's energy classification, failed control citations, and recommended actions.
    Submit your decision (**Approve**, **Reject**, or **Edit**) to resume the LangGraph workflow and persist an immutable audit trail.
    """
)

# Load pending approvals
pending_items = get_pending_approvals()

if not pending_items:
    st.success("🎉 **Approval Queue is Clear!** All high-risk SIF precursors have been reviewed and resolved.")
    st.info("When new High (50–75) or Critical (75+) SIF precursors are submitted, they will pause here for review.")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("📝 Submit New Near-Miss Report", use_container_width=True):
            st.switch_page("pages/1_Submit.py")
    with c2:
        if st.button("📊 View Overall Safety Analytics", use_container_width=True):
            st.switch_page("pages/4_Analytics.py")
    st.stop()

st.subheader(f"⚠️ Pending Reviews ({len(pending_items)} awaiting sign-off)")

# Selector for pending items
pending_ids = [p["report_id"] for p in pending_items]
selected_id = st.selectbox(
    "Select Incident to Review",
    options=pending_ids,
    format_func=lambda rid: f"{rid} — {[p['site'] for p in pending_items if p['report_id'] == rid][0]} (Score: {[p['risk_score'] for p in pending_items if p['report_id'] == rid][0]:.1f})",
)

target = next((p for p in pending_items if p["report_id"] == selected_id), None)
if not target:
    st.error("Selected report could not be found.")
    st.stop()

st.divider()

# Case Overview Card
col_info1, col_info2 = st.columns([2, 1])

with col_info1:
    st.markdown(f"### Incident Report: **{target['report_id']}**")
    st.markdown(f"📍 **Location:** `{target['site']}` | 📅 **Date:** `{target['date']}` | 🔨 **Task:** `{target['task']}`")
    st.markdown(
        f"""
        <div class="safety-card">
            <strong>Incident Description:</strong><br>
            <p style="margin-top: 6px; font-size: 1.05em;">{target['description']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_info2:
    st.markdown("### Risk Evaluation")
    st.markdown(
        f"""
        <div class="safety-card">
            <div class="metric-label">Assessed Risk</div>
            <div style="margin: 8px 0;">{render_risk_badge(target['risk_label'], target['risk_score'])}</div>
            <div class="metric-label" style="margin-top: 10px;">High-Energy Category</div>
            <div style="margin-top: 6px;">{render_energy_badge(target['energy_type'])}</div>
            <div class="metric-label" style="margin-top: 10px;">Status</div>
            <div style="margin-top: 6px;">{render_status_badge('Pending')}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Hazard and Control Details
c_hz1, c_hz2 = st.columns(2)
with c_hz1:
    st.markdown("#### 🚨 Failed or Defeated Barrier")
    st.markdown(
        f"""
        <div class="safety-card" style="border-left: 4px solid #e74c3c;">
            {target.get('failed_control') or 'Control failure under review.'}
        </div>
        """,
        unsafe_allow_html=True,
    )

with c_hz2:
    st.markdown("#### 📈 Risk Factor Explanation")
    st.markdown(
        f"""
        <div class="safety-card" style="border-left: 4px solid #f39c12;">
            {target.get('risk_explanation') or 'High-energy release with missing direct protection.'}
        </div>
        """,
        unsafe_allow_html=True,
    )

# Citations Overview
citations = target.get("citations", [])
if citations:
    st.markdown("#### 📚 Retrieved Safety Standard Citations")
    for c in citations:
        st.markdown(f"- 📖 **{c.get('title')}** (`{c.get('source_file')}` Sec `{c.get('section_id')}`)")

# Current Draft Actions Preview
actions = target.get("recommended_actions", {})
imm = actions.get("immediate_actions", [])
lt = actions.get("long_term_controls", [])

if imm or lt:
    st.markdown("#### 🛠️ AI-Drafted Corrective Actions Preview")
    col_a1, col_a2 = st.columns(2)
    with col_a1:
        st.caption("Immediate Containment Actions:")
        for a in imm:
            st.markdown(f"- **{a.get('title')}** ({a.get('suggested_owner')}): {a.get('description')}")
    with col_a2:
        st.caption("Long-Term Hierarchy Controls:")
        for a in lt:
            st.markdown(f"- **{a.get('title')}** [{a.get('hierarchy_level')}]: {a.get('description')}")

st.divider()

# ==============================================================================
# Human Review Decision Form
# ==============================================================================
st.subheader("✍️ Safety Officer Sign-Off & Action Execution")

with st.container():
    col_rev1, col_rev2 = st.columns(2)
    with col_rev1:
        reviewer_name = st.text_input(
            "Reviewer Name / Title *",
            value=st.session_state.get("reviewer_name", "Senior Safety Officer"),
            help="Name and credentials of the authorizing safety official.",
        )
    with col_rev2:
        st.session_state["reviewer_name"] = reviewer_name

    reviewer_notes = st.text_area(
        "Decision Rationale / Inspection Notes *",
        placeholder="Enter rationale for approval, operational conditions, or reasons for rejection...",
        height=90,
    )

    # Action Buttons: Approve, Reject, Edit
    b_col1, b_col2, b_col3, _ = st.columns([1, 1, 1, 2])

    with b_col1:
        if st.button("✅ Approve Action Plan", use_container_width=True, type="primary"):
            if not reviewer_notes.strip():
                st.warning("Please provide review notes before approving.")
            else:
                with st.spinner("Recording approval and releasing corrective actions..."):
                    resume_report(
                        report_id=target["report_id"],
                        decision="Approved",
                        notes=reviewer_notes.strip(),
                        reviewer=reviewer_name.strip() or "Safety Officer",
                    )
                    st.success(f"Report **{target['report_id']}** Approved! Actions released and audit log persisted.")
                    st.session_state["selected_report_id"] = target["report_id"]
                    st.rerun()

    with b_col2:
        if st.button("❌ Reject Hazard Flag", use_container_width=True):
            if not reviewer_notes.strip():
                st.warning("Please provide rationale notes explaining the rejection.")
            else:
                with st.spinner("Recording rejection decision..."):
                    resume_report(
                        report_id=target["report_id"],
                        decision="Rejected",
                        notes=reviewer_notes.strip(),
                        reviewer=reviewer_name.strip() or "Safety Officer",
                    )
                    st.info(f"Report **{target['report_id']}** Rejected. Case closed in audit trail without corrective action.")
                    st.session_state["selected_report_id"] = target["report_id"]
                    st.rerun()

    with b_col3:
        show_edit = st.checkbox("✏️ Edit Actions Before Release", value=False)

    # Edit Actions Form (if checkbox checked)
    if show_edit:
        st.markdown("#### ✏️ Customize Corrective Action Plan")
        with st.form(f"edit_action_form_{target['report_id']}"):
            curr_imm = imm[0] if imm else {}
            curr_lt = lt[0] if lt else {}

            e_imm_title = st.text_input("Immediate Action Title", value=curr_imm.get("title", "Workplace Stand-Down"))
            e_imm_desc = st.text_area("Immediate Action Steps", value=curr_imm.get("description", "Cease task and tag out line."))
            e_imm_owner = st.text_input("Immediate Action Owner", value=curr_imm.get("suggested_owner", "Site Supervisor"))

            e_lt_title = st.text_input("Long-Term Control Title", value=curr_lt.get("title", "Engineering Barrier Installation"))
            e_lt_desc = st.text_area("Long-Term Control Steps", value=curr_lt.get("description", "Install permanent physical guardrails."))
            e_lt_owner = st.text_input("Long-Term Control Owner", value=curr_lt.get("suggested_owner", "Site Manager"))
            e_lt_level = st.selectbox("Hierarchy Level", options=["Elimination", "Substitution", "Engineering", "Administrative", "PPE"], index=2)

            custom_summary = st.text_input("Action Plan Executive Summary", value=actions.get("summary", "Human-customized corrective plan."))

            submitted_edit = st.form_submit_button("💾 Save Edited Actions & Approve", type="primary", use_container_width=True)

            if submitted_edit:
                edited_actions_dict = {
                    "immediate_actions": [
                        {
                            "action_type": "Immediate",
                            "title": e_imm_title.strip(),
                            "description": e_imm_desc.strip(),
                            "hierarchy_level": "Administrative",
                            "suggested_owner": e_imm_owner.strip(),
                            "priority": "Immediate",
                            "target_timeline_days": 1,
                        }
                    ],
                    "long_term_controls": [
                        {
                            "action_type": "Long-term",
                            "title": e_lt_title.strip(),
                            "description": e_lt_desc.strip(),
                            "hierarchy_level": e_lt_level,
                            "suggested_owner": e_lt_owner.strip(),
                            "priority": "High",
                            "target_timeline_days": 14,
                        }
                    ],
                    "summary": custom_summary.strip(),
                }

                resume_report(
                    report_id=target["report_id"],
                    decision="Edited",
                    notes=reviewer_notes.strip() or "Modified action items to fit jobsite conditions.",
                    edited_action=edited_actions_dict,
                    reviewer=reviewer_name.strip() or "Safety Officer",
                )
                st.success(f"Report **{target['report_id']}** Approved with customized actions! Audit trail updated.")
                st.session_state["selected_report_id"] = target["report_id"]
                st.rerun()

