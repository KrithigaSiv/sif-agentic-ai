"""Unit tests for SQLite database operations and audit logging in app/db.py."""

import pytest
from app.db import (
    save_report,
    get_report,
    get_all_reports,
    save_analysis_result,
    get_analysis_result,
    record_approval,
    get_approval_history,
    query_past_reports_by_site,
    get_pending_approvals,
    get_full_history,
    reset_db,
)
from app.schemas import ApprovalStatus


def test_save_and_get_report():
    """Verify inserting and retrieving near-miss reports in SQLite."""
    saved = save_report(
        report_id="RPT-TEST-DB-01",
        site="Site B - North Pier",
        date="2026-10-15",
        task="Steel erection",
        description="Ironworker unclipped lanyard on 28ft girder.",
        missing_fields=[],
    )
    assert saved.report_id == "RPT-TEST-DB-01"

    retrieved = get_report("RPT-TEST-DB-01")
    assert retrieved is not None
    assert retrieved["site"] == "Site B - North Pier"
    assert "girder" in retrieved["description"]


def test_save_report_idempotency():
    """Verify saving the same report_id twice updates in place without duplicates."""
    save_report(
        report_id="RPT-TEST-IDEMPOTENT",
        site="Initial Site",
        date="2026-10-01",
        task="Initial Task",
        description="Initial description",
    )
    # Update with new values
    save_report(
        report_id="RPT-TEST-IDEMPOTENT",
        site="Updated Site",
        date="2026-10-02",
        task="Updated Task",
        description="Updated description",
    )
    retrieved = get_report("RPT-TEST-IDEMPOTENT")
    assert retrieved is not None
    assert retrieved["site"] == "Updated Site"
    assert retrieved["description"] == "Updated description"


def test_save_and_get_analysis_result():
    """Verify storing and retrieving full pipeline analysis results."""
    data = {
        "report_id": "RPT-TEST-DB-02",
        "is_sif_precursor": True,
        "energy_type": "Gravity",
        "failed_control": "100% tie-off absent",
        "direct_control_present": False,
        "confidence": 0.95,
        "reasoning": "High fall hazard from height",
        "citations": [{"source_file": "fall_protection_1926_m.txt", "section_id": "1926.501"}],
        "pattern_detected": True,
        "cluster_count": 3,
        "matching_report_ids": ["RPT-001", "RPT-002"],
        "pattern_summary": "Cluster of 3 fall-related events",
        "risk_score": 92.5,
        "risk_label": "Critical",
        "risk_explanation": "Critical fall hazard requiring approval",
        "recommended_actions": {"immediate": ["Stop work"], "long_term": ["Install lifeline"]},
        "needs_approval": True,
        "approval_status": "Pending",
        "approver_notes": "",
    }
    save_analysis_result(data)

    retrieved = get_analysis_result("RPT-TEST-DB-02")
    assert retrieved is not None
    assert retrieved["is_sif_precursor"] is True
    assert retrieved["risk_score"] == 92.5
    assert retrieved["risk_label"] == "Critical"
    assert retrieved["needs_approval"] is True
    assert retrieved["cluster_count"] == 3


def test_record_approval_and_history():
    """Verify human-in-the-loop review audit logging."""
    record_approval(
        report_id="RPT-TEST-DB-02",
        reviewer="safety.lead@apex.com",
        decision=ApprovalStatus.APPROVED.value,
        notes="Approved lifeline installation proposal.",
    )

    history = get_approval_history("RPT-TEST-DB-02")
    assert len(history) >= 1
    assert history[0]["reviewer"] == "safety.lead@apex.com"
    assert history[0]["decision"] == "Approved"

    # Verify status updated on the analysis result
    result = get_analysis_result("RPT-TEST-DB-02")
    assert result["approval_status"] == "Approved"
    assert result["approver_notes"] == "Approved lifeline installation proposal."


def test_query_past_reports_by_site():
    """Verify querying past reports by site location."""
    reports = query_past_reports_by_site(site="Site B")
    assert len(reports) >= 1
    assert any("Site B" in r["site"] for r in reports)


def test_get_pending_approvals():
    """Verify retrieving reports awaiting human approval."""
    data = {
        "report_id": "RPT-TEST-PENDING-01",
        "is_sif_precursor": True,
        "energy_type": "Electrical",
        "failed_control": "Arc flash shield absent",
        "direct_control_present": False,
        "confidence": 0.96,
        "reasoning": "Arc flash risk",
        "citations": [],
        "risk_score": 88.0,
        "risk_label": "Critical",
        "needs_approval": True,
        "approval_status": "Pending",
    }
    save_analysis_result(data)

    pending = get_pending_approvals()
    pending_ids = [p["report_id"] for p in pending]
    assert "RPT-TEST-PENDING-01" in pending_ids


def test_get_full_history():
    """Verify retrieving joined reports history with analysis data."""
    history = get_full_history()
    assert isinstance(history, list)
    assert len(history) >= 1
    assert "report_id" in history[0]
    assert "site" in history[0]
    assert "risk_score" in history[0]
