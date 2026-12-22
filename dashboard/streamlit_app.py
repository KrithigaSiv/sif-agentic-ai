"""SIF Precursor Detection: Agentic AI System.

Main entry point and executive overview for the Streamlit multi-page dashboard.
"""

import sys
from pathlib import Path

# Add project root to sys.path so app modules are resolvable
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
from app.config import settings
from app.db import get_full_history, get_pending_approvals, get_approval_history
from dashboard.ui_utils import apply_custom_css, render_risk_badge, render_status_badge

# Page Configuration
st.set_page_config(
    page_title="SIF Precursor Detection | Agentic AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_css()

# Header Banner
st.title("🛡️ SIF Precursor Detection: Agentic AI System")
st.markdown(
    """
    **Autonomous Safety Intelligence & Energy-Based Precursor Identification**  
    Evaluates near-miss workplace reports using an **energy-based hazard paradigm**, retrieves authoritative
    **OSHA standards and SOP citations**, discovers **repeating site clusters**, deterministically scores risk,
    and mandates **human-in-the-loop review** for high-risk hazards.
    """
)

# System Health & Status Banner
with st.container():
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(
            label="LLM Execution Mode",
            value="Mock (Deterministic)" if settings.MOCK_LLM else "Live Claude API",
            help="Configured via MOCK_LLM environment variable.",
        )
    with col2:
        st.metric(
            label="Active Model",
            value=settings.CLAUDE_MODEL.split("-")[0].capitalize(),
            help=f"Target: {settings.CLAUDE_MODEL}",
        )
    with col3:
        st.metric(
            label="Checkpointer",
            value="SQLite StateSaver",
            help="LangGraph persistent thread checkpointer at data/graph_checkpoints.db",
        )
    with col4:
        st.metric(
            label="Embedding Model",
            value=settings.EMBEDDING_MODEL_NAME,
            help="Local sentence-transformers embedding model for ChromaDB RAG",
        )

st.divider()

# Quick Statistics from Database
try:
    history = get_full_history()
    pending = get_pending_approvals()
    audit_logs = get_approval_history()

    total_reports = len(history)
    sif_count = sum(1 for r in history if r.get("is_sif_precursor"))
    sif_pct = (sif_count / total_reports * 100) if total_reports > 0 else 0.0
    pending_count = len(pending)
    audited_count = len(audit_logs)
except Exception as e:
    total_reports, sif_count, sif_pct, pending_count, audited_count = 0, 0, 0.0, 0, 0
    st.warning(f"Database connection initialized; waiting for first report ingestion ({e}).")

st.subheader("📊 Operational Snapshot")
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    st.metric(label="Total Ingested Reports", value=total_reports)
with kpi2:
    st.metric(label="SIF Precursors Flagged", value=f"{sif_count} ({sif_pct:.1f}%)")
with kpi3:
    st.metric(
        label="Pending Human Approvals",
        value=pending_count,
        delta=f"{pending_count} awaiting review" if pending_count > 0 else "All cleared",
        delta_color="inverse" if pending_count > 0 else "normal",
    )
with kpi4:
    st.metric(label="Audit Signoffs Logged", value=audited_count)

st.divider()

# Navigation Quick Cards
st.subheader("🧭 System Modules")
nav_col1, nav_col2, nav_col3 = st.columns(3)

with nav_col1:
    st.markdown(
        """
        <div class="safety-card">
            <h4>📝 1. Submit Reports</h4>
            <p style="color: #95a5a6; font-size: 0.9em;">
                Submit single near-miss reports with guided form fields or upload bulk CSV batches for automated ingestion.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Go to Submit", use_container_width=True, key="btn_nav_submit"):
        st.switch_page("pages/1_Submit.py")

    st.markdown(
        """
        <div class="safety-card" style="margin-top: 14px;">
            <h4>📊 4. Safety Analytics</h4>
            <p style="color: #95a5a6; font-size: 0.9em;">
                Explore interactive Plotly charts: hazard energy distributions, recurring site clusters, and risk rating curves.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("View Analytics", use_container_width=True, key="btn_nav_analytics"):
        st.switch_page("pages/4_Analytics.py")

with nav_col2:
    st.markdown(
        """
        <div class="safety-card">
            <h4>🔍 2. Analysis Results</h4>
            <p style="color: #95a5a6; font-size: 0.9em;">
                Inspect SIF determination, energy category, failed controls, RAG OSHA/SOP citations, and Hierarchy of Controls.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Inspect Results", use_container_width=True, key="btn_nav_results"):
        st.switch_page("pages/2_Results.py")

    st.markdown(
        """
        <div class="safety-card" style="margin-top: 14px;">
            <h4>📜 5. History & Audit Log</h4>
            <p style="color: #95a5a6; font-size: 0.9em;">
                Searchable, filterable database table of all historical incidents, human decisions, and immutable audit trails.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Browse History", use_container_width=True, key="btn_nav_history"):
        st.switch_page("pages/5_History.py")

with nav_col3:
    st.markdown(
        """
        <div class="safety-card">
            <h4>⚡ 3. Approval Queue</h4>
            <p style="color: #95a5a6; font-size: 0.9em;">
                Review paused High and Critical SIF precursors. Approve, Reject, or Edit corrective action plans before release.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Open Approval Queue", use_container_width=True, key="btn_nav_queue"):
        st.switch_page("pages/3_Approval_Queue.py")

st.divider()

# Energy-Based Safety Paradigm Explainer completed
with st.expander("ℹ️ The Energy-Based Safety Paradigm: Why Traditional Safety Metrics Fail", expanded=False):
    st.markdown(
        """
        ### The Core Concept
        Traditional safety reporting often focuses on actual outcome: *"Did anyone get hurt?"*
        Near-misses where luck prevented injury are frequently categorized as minor and discarded.

        The **Energy-Based Safety Approach** asks two objective physical questions instead:
        1. **Was high energy present?** (Gravity, Electrical, Pressure, Mechanical, Chemical, Thermal, Motion, Radiation)
        2. **Was the direct barrier or control absent, defeated, or failed?**

        If both are true, the event is classified as a **SIF Precursor (Serious Injury or Fatality Precursor)**.
        It is treated with identical severity to an actual lost-time accident, requiring formal corrective action
        structured around the **NIOSH Hierarchy of Controls** (Elimination, Substitution, Engineering, Administrative, PPE).
        """
    )

