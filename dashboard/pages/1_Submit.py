"""Submit Page: Single near-miss submission form and bulk CSV upload."""

import sys
import uuid
from datetime import date
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
import pandas as pd

from app.graph import run_report, is_report_paused
from app.schemas import NearMissReportInput
from dashboard.ui_utils import apply_custom_css, render_risk_badge, render_status_badge

st.set_page_config(
    page_title="Submit Near-Miss | SIF Detection",
    page_icon="📝",
    layout="wide",
)

apply_custom_css()

st.title("📝 Submit Near-Miss Incident Report")
st.markdown(
    """
    Submit individual incident observations or bulk-upload CSV reports.
    Each submission runs through the **multi-agent LangGraph workflow**: Intake standardization,
    Energy-based SIF classification, OSHA/SOP citation retrieval, site cluster detection, and deterministic risk scoring.
    """
)

tab_single, tab_bulk = st.tabs(["✍️ Single Report Submission", "📂 Bulk CSV Upload"])

# ==============================================================================
# TAB 1: Single Report Submission
# ==============================================================================
with tab_single:
    st.subheader("Incident Details")

    # Quick Sample Presets
    col_pre1, col_pre2, col_pre3, _ = st.columns([1, 1, 1, 2])
    with col_pre1:
        if st.button("📌 Example: Elevated Fall (Gravity)", use_container_width=True):
            st.session_state["form_site"] = "Site B - Structural Pier"
            st.session_state["form_date"] = "2026-11-01"
            st.session_state["form_task"] = "Structural Steel Bolting"
            st.session_state["form_desc"] = (
                "Ironworker walking on 6-inch steel beam at elevation 28 ft unclipped both lanyards "
                "to transition around column. Stumbled slightly when wind gust hit. No static lifeline installed."
            )
    with col_pre2:
        if st.button("📌 Example: Arc Flash (Electrical)", use_container_width=True):
            st.session_state["form_site"] = "Plant Alpha - Substation"
            st.session_state["form_date"] = "2026-11-02"
            st.session_state["form_task"] = "480V Breaker Racking"
            st.session_state["form_desc"] = (
                "Electrician was racking in 480V 800A circuit breaker when internal bus alignment jammed. "
                "Forced racking handle without arc flash face shield or 40-cal suit. Loud arc spark tripped upstream breaker."
            )
    with col_pre3:
        if st.button("📌 Example: Minor Slip (Low Risk)", use_container_width=True):
            st.session_state["form_site"] = "Warehouse Logistics Hub"
            st.session_state["form_date"] = "2026-11-03"
            st.session_state["form_task"] = "Inventory Staging"
            st.session_state["form_desc"] = (
                "Order selector stumbled over empty cardboard packaging flat on floor in main aisleway, "
                "regained balance immediately with zero injury. Housekeeping broom dispatched."
            )

    with st.form("single_report_form", clear_on_submit=False):
        c1, c2 = st.columns(2)
        with c1:
            report_id_input = st.text_input(
                "Report ID (Optional - Auto-generated if blank)",
                value=f"RPT-{uuid.uuid4().hex[:6].upper()}",
                help="Unique identifier for the report.",
            )
            site_input = st.text_input(
                "Jobsite / Facility Location *",
                value=st.session_state.get("form_site", ""),
                placeholder="e.g. Site B - Pier 4, Plant Alpha, Warehouse North",
            )
        with c2:
            date_input = st.text_input(
                "Incident Date *",
                value=st.session_state.get("form_date", date.today().isoformat()),
                placeholder="YYYY-MM-DD",
            )
            task_input = st.text_input(
                "Operation / Task Being Performed *",
                value=st.session_state.get("form_task", ""),
                placeholder="e.g. Scaffolding erection, High-pressure wash, Wire pulling",
            )

        desc_input = st.text_area(
            "Incident Narrative / Near-Miss Description *",
            value=st.session_state.get("form_desc", ""),
            height=130,
            placeholder="Describe what occurred, energy hazards present (heights, voltage, pressure, moving machinery), and any safety controls/barriers that failed or were missing...",
        )

        submitted = st.form_submit_button("🚀 Run Agentic SIF Analysis", use_container_width=True)

    if submitted:
        if not desc_input.strip():
            st.error("Please provide an incident description to analyze.")
        else:
            with st.spinner("Executing Multi-Agent Pipeline (Intake ➔ Classifier ➔ RAG Citations ➔ Pattern ➔ Risk)..."):
                report_payload = NearMissReportInput(
                    report_id=report_id_input.strip() or f"RPT-{uuid.uuid4().hex[:6].upper()}",
                    site=site_input.strip() or "Unknown Site",
                    date=date_input.strip() or "Unknown Date",
                    task=task_input.strip() or "Unspecified Task",
                    description=desc_input.strip(),
                )

                try:
                    result = run_report(report_payload)
                    rep_id = report_payload.report_id
                    st.session_state["selected_report_id"] = rep_id

                    # Check if paused for human approval
                    if result.get("needs_approval"):
                        st.warning(
                            f"⚠️ **High/Critical SIF Precursor Identified!** Risk Score: **{result.get('risk_score', 0):.1f}** ({result.get('risk_label')}). "
                            f"Per safety protocol, this report has been paused and sent to the **Approval Queue**."
                        )
                        col_btn1, col_btn2 = st.columns(2)
                        with col_btn1:
                            if st.button("⚡ Go to Approval Queue", use_container_width=True):
                                st.switch_page("pages/3_Approval_Queue.py")
                        with col_btn2:
                            if st.button("🔍 View Analysis Details", use_container_width=True):
                                st.switch_page("pages/2_Results.py")
                    else:
                        st.success(
                            f"✅ **Report {rep_id} Processed Successfully!** "
                            f"SIF Precursor: **{'YES' if result.get('classification', {}).get('is_sif_precursor') else 'NO'}** | "
                            f"Risk Rating: **{result.get('risk_label')}** ({result.get('risk_score', 0):.1f})"
                        )
                        if st.button("🔍 View Complete Results & Citations", use_container_width=True):
                            st.switch_page("pages/2_Results.py")

                except Exception as e:
                    st.error(f"Error running analysis: {e}")

# ==============================================================================
# TAB 2: Bulk CSV Upload
# ==============================================================================
with tab_bulk:
    st.subheader("Bulk Ingestion via CSV")
    st.markdown(
        """
        Upload a CSV file containing near-miss reports. Required columns:
        - `description` (mandatory narrative)
        - `site`, `date`, `task` (recommended metadata)
        - `report_id` (optional, auto-assigned if missing)
        """
    )

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.write(f"Uploaded **{len(df)}** rows. Data preview:")
            st.dataframe(df.head(5), use_container_width=True)

            # Validate columns
            desc_col = None
            for candidate in ["description", "raw_text", "report_text", "narrative", "incident_description"]:
                if candidate in df.columns:
                    desc_col = candidate
                    break

            if not desc_col:
                st.error("Uploaded CSV must contain a 'description' or 'narrative' text column.")
            else:
                if st.button("⚡ Process All Reports with Multi-Agent System", use_container_width=True):
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    total = len(df)
                    processed_results = []
                    paused_count = 0
                    sif_flagged = 0

                    for idx, row in df.iterrows():
                        row_id = str(row.get("report_id", "")) if "report_id" in row and pd.notna(row["report_id"]) else f"RPT-BULK-{uuid.uuid4().hex[:6].upper()}"
                        row_site = str(row.get("site", "Unknown Site")) if "site" in row and pd.notna(row["site"]) else "Unknown Site"
                        row_date = str(row.get("date", "Unknown Date")) if "date" in row and pd.notna(row["date"]) else "Unknown Date"
                        row_task = str(row.get("task", "Unspecified Task")) if "task" in row and pd.notna(row["task"]) else "Unspecified Task"
                        row_desc = str(row[desc_col])

                        status_text.text(f"Processing ({idx + 1}/{total}): {row_id} - {row_site}...")
                        res = run_report({
                            "report_id": row_id,
                            "site": row_site,
                            "date": row_date,
                            "task": row_task,
                            "description": row_desc,
                        })

                        is_sif = res.get("classification", {}).get("is_sif_precursor", False)
                        needs_app = res.get("needs_approval", False)
                        if is_sif:
                            sif_flagged += 1
                        if needs_app:
                            paused_count += 1

                        processed_results.append({
                            "report_id": row_id,
                            "site": row_site,
                            "date": row_date,
                            "is_sif_precursor": is_sif,
                            "energy_type": res.get("classification", {}).get("energy_type", "None"),
                            "risk_score": res.get("risk_score", 0.0),
                            "risk_label": res.get("risk_label", "Low"),
                            "needs_approval": needs_app,
                            "approval_status": res.get("approval_status", "Not Required"),
                        })
                        progress_bar.progress((idx + 1) / total)

                    status_text.text("Batch Processing Complete!")
                    st.success(
                        f"🎉 Ingested and analyzed **{total}** reports! "
                        f"SIF Precursors Flagged: **{sif_flagged}** | "
                        f"Sent to Approval Queue: **{paused_count}**"
                    )

                    res_df = pd.DataFrame(processed_results)
                    st.dataframe(res_df, use_container_width=True)

                    csv_data = res_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="📥 Download Batch Results CSV",
                        data=csv_data,
                        file_name="sif_batch_analysis_results.csv",
                        mime="text/csv",
                    )
        except Exception as e:
            st.error(f"Error parsing or processing CSV: {e}")

