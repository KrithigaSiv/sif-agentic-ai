"""Unit and integration tests for LangGraph orchestration and human-in-the-loop approvals.

Tests the complete multi-agent graph:
- Low-risk report finishes without pausing
- High-risk report pauses at approval interrupt
- Resume with 'Approved' finishes and generates actions
- Resume with 'Rejected' ends without running the Action agent
- Resume with 'Edited' preserves user-modified corrective actions
- Maximum step limit enforcement
- Error handling and graceful fallback in graph nodes
"""

import uuid
import pytest
from app.graph import run_report, resume_report, is_report_paused, create_sif_graph
from app.schemas import NearMissReportInput, ApprovalStatus
from app.db import get_analysis_result, get_approval_history, get_report


@pytest.fixture
def unique_report_ids():
    """Generate distinct report IDs for test isolation."""
    uid = uuid.uuid4().hex[:6].upper()
    return {
        "low": f"TEST-LOW-{uid}",
        "high_app": f"TEST-HIGH-APP-{uid}",
        "high_rej": f"TEST-HIGH-REJ-{uid}",
        "high_edit": f"TEST-HIGH-EDIT-{uid}",
        "limit": f"TEST-LIMIT-{uid}",
    }


def test_low_risk_report_finishes_without_pausing(unique_report_ids):
    """A minor low-risk report should run end-to-end and finish without pausing."""
    report_id = unique_report_ids["low"]
    report_data = {
        "report_id": report_id,
        "site": "Warehouse Section A",
        "date": "2025-05-10",
        "task": "Office Organization",
        "description": "Operator stumbled over broom handle in breakroom, caught footing on level floor, no injury.",
    }

    result = run_report(report_data)

    # Must complete without interrupt
    assert "__interrupt__" not in result
    assert result.get("needs_approval") is False
    assert result.get("approval_status") == ApprovalStatus.NOT_REQUIRED.value
    assert is_report_paused(report_id) is False

    # Stored in database
    db_res = get_analysis_result(report_id)
    assert db_res is not None
    assert db_res["is_sif_precursor"] is False
    assert db_res["needs_approval"] is False
    assert db_res["approval_status"] == ApprovalStatus.NOT_REQUIRED.value


def test_high_risk_report_pauses_for_approval(unique_report_ids):
    """A high-risk SIF precursor must trigger an interrupt and pause for human review."""
    report_id = unique_report_ids["high_app"]
    report_data = NearMissReportInput(
        report_id=report_id,
        site="Site B Structural",
        date="2025-05-12",
        task="Steel Erection",
        description="Ironworker walking on 6-inch steel beam at elevation 28 ft unclipped both lanyards. No static lifeline installed.",
    )

    result = run_report(report_data)

    # Must pause at interrupt
    assert "__interrupt__" in result
    assert result.get("needs_approval") is True
    assert result.get("approval_status") == ApprovalStatus.PENDING.value
    assert result.get("risk_score", 0.0) >= 50.0
    assert result.get("risk_label") in ("High", "Critical")
    assert is_report_paused(report_id) is True

    # Pending report is immediately visible in database for approval queue
    db_res = get_analysis_result(report_id)
    assert db_res is not None
    assert db_res["is_sif_precursor"] is True
    assert db_res["needs_approval"] is True
    assert db_res["approval_status"] == ApprovalStatus.PENDING.value


def test_resume_with_approved_finishes_and_generates_actions(unique_report_ids):
    """Resuming a paused report with 'Approved' completes through Action agent and Store."""
    report_id = unique_report_ids["high_app"]
    report_data = {
        "report_id": report_id,
        "site": "Site B Structural",
        "date": "2025-05-12",
        "task": "Steel Erection",
        "description": "Ironworker walking on 6-inch steel beam at elevation 28 ft unclipped both lanyards. No static lifeline installed.",
    }

    # 1. Run until paused
    init_res = run_report(report_data)
    assert "__interrupt__" in init_res
    assert is_report_paused(report_id) is True

    # 2. Resume with Approved
    resumed_result = resume_report(
        report_id=report_id,
        decision="Approved",
        notes="Approved: Mandatory tie-off protocol refresher and lifeline installation required.",
        reviewer="Chief Safety Officer John Doe",
    )

    # Must finish completely
    assert "__interrupt__" not in resumed_result
    assert resumed_result.get("approval_status") == ApprovalStatus.APPROVED.value
    assert is_report_paused(report_id) is False

    # Action agent executed and generated corrective actions
    actions = resumed_result.get("recommended_actions", {})
    assert actions is not None
    assert len(actions.get("immediate_actions", [])) >= 1
    assert len(actions.get("long_term_controls", [])) >= 1

    # Database state updated
    db_res = get_analysis_result(report_id)
    assert db_res is not None
    assert db_res["approval_status"] == ApprovalStatus.APPROVED.value
    assert len(db_res["recommended_actions"].get("immediate_actions", [])) >= 1

    # Audit log recorded
    history = get_approval_history(report_id)
    assert len(history) >= 1
    assert history[0]["decision"] == ApprovalStatus.APPROVED.value
    assert history[0]["reviewer"] == "Chief Safety Officer John Doe"
    assert "tie-off" in history[0]["notes"].lower()


def test_resume_with_rejected_ends_without_running_action_agent(unique_report_ids):
    """Resuming with 'Rejected' terminates without executing the Action agent."""
    report_id = unique_report_ids["high_rej"]
    report_data = {
        "report_id": report_id,
        "site": "Substation Alpha",
        "date": "2025-05-14",
        "task": "Breaker Maintenance",
        "description": "Electrician was racking in 480V 800A circuit breaker when internal bus alignment jammed. No arc flash face shield.",
    }

    # 1. Run until paused
    init_res = run_report(report_data)
    assert "__interrupt__" in init_res
    assert is_report_paused(report_id) is True

    # 2. Resume with Rejected
    resumed_res = resume_report(
        report_id=report_id,
        decision="Rejected",
        notes="Rejected: Event was simulated during scheduled de-energized training drill; not an active near miss.",
        reviewer="Site Safety Inspector Jane Smith",
    )

    # Must finish without interrupt
    assert "__interrupt__" not in resumed_res
    assert resumed_res.get("approval_status") == ApprovalStatus.REJECTED.value
    assert is_report_paused(report_id) is False

    # Action agent must NOT have run (actions must remain empty)
    actions = resumed_res.get("recommended_actions", {})
    assert not actions.get("immediate_actions"), "Action agent should NOT have run on Rejected decision"

    # Database updated
    db_res = get_analysis_result(report_id)
    assert db_res["approval_status"] == ApprovalStatus.REJECTED.value
    assert not db_res["recommended_actions"].get("immediate_actions")

    # Audit history recorded
    history = get_approval_history(report_id)
    assert len(history) >= 1
    assert history[0]["decision"] == ApprovalStatus.REJECTED.value
    assert history[0]["reviewer"] == "Site Safety Inspector Jane Smith"


def test_resume_with_edited_action_preserves_custom_action(unique_report_ids):
    """Resuming with 'Edited' preserves custom human-modified corrective actions."""
    report_id = unique_report_ids["high_edit"]
    report_data = {
        "report_id": report_id,
        "site": "Plant North",
        "date": "2025-05-15",
        "task": "High-Pressure Line Inspection",
        "description": "4-bolt flange loosened on 120 psi nitrogen line before bleed valve was verified. Whip-check safety cable absent.",
    }

    # 1. Run until paused
    init_res = run_report(report_data)
    assert "__interrupt__" in init_res
    assert is_report_paused(report_id) is True

    custom_action_plan = {
        "immediate_actions": [
            {
                "action_type": "Immediate",
                "title": "Custom Operator Stand-Down & Line Tagout",
                "description": "Immediately depressurize manifold and apply lock #4421.",
                "hierarchy_level": "Engineering",
                "suggested_owner": "Lead Plant Engineer",
                "priority": "Immediate",
                "target_timeline_days": 1,
            }
        ],
        "long_term_controls": [],
        "summary": "Custom engineered safety procedure drafted by chief plant engineer.",
    }

    # 2. Resume with Edited
    resumed_res = resume_report(
        report_id=report_id,
        decision="Edited",
        notes="Replaced default actions with plant-specific nitrogen lock protocol.",
        edited_action=custom_action_plan,
        reviewer="Lead Plant Engineer",
    )

    assert resumed_res.get("approval_status") == ApprovalStatus.EDITED.value
    actions = resumed_res.get("recommended_actions", {})
    assert actions["summary"] == "Custom engineered safety procedure drafted by chief plant engineer."
    assert actions["immediate_actions"][0]["title"] == "Custom Operator Stand-Down & Line Tagout"

    # Audit log records modified actions
    history = get_approval_history(report_id)
    assert len(history) >= 1
    assert history[0]["decision"] == ApprovalStatus.EDITED.value
    assert history[0]["modified_actions"] is not None
    assert history[0]["modified_actions"]["summary"] == custom_action_plan["summary"]


def test_max_step_limit_enforced(unique_report_ids):
    """The graph enforces a maximum step limit of 15 to prevent infinite loops."""
    report_id = unique_report_ids["limit"]
    initial_state = {
        "report_id": report_id,
        "raw_text": "Minor trip on carpet.",
        "site": "Office",
        "date": "2025-05-16",
        "task": "Walking",
        "extracted_fields": {},
        "missing_fields": [],
        "classification": {},
        "retrieved_citations": [],
        "pattern_findings": {},
        "risk_score": 0.0,
        "risk_label": "Low",
        "risk_explanation": "",
        "recommended_actions": {},
        "needs_approval": False,
        "approval_status": "Not Required",
        "approver_notes": "",
        "step_count": 15,  # Already at limit
        "errors": [],
    }

    graph = create_sif_graph()
    config = {"configurable": {"thread_id": report_id}}
    res = graph.invoke(initial_state, config)

    # Should exit safely without crashing or looping
    assert res.get("step_count") >= 15
    assert any("step limit" in err.lower() for err in res.get("errors", []))


def test_node_error_handling_graceful_fallback(monkeypatch):
    """A failure in an agent node logs an error, marks the report, and continues gracefully."""
    from app.agents import classifier

    # Intentionally force classifier to raise an unhandled exception
    def broken_classify(*args, **kwargs):
        raise RuntimeError("Simulated unexpected classifier crash")

    monkeypatch.setattr(classifier.classifier_agent, "classify", broken_classify)

    report_id = f"TEST-ERR-{uuid.uuid4().hex[:6].upper()}"
    report_data = {
        "report_id": report_id,
        "site": "Chemical Facility",
        "date": "2025-05-17",
        "task": "Sampling",
        "description": "Operator smelled chlorine vapors near manifold.",
    }

    # Should NOT crash with unhandled exception
    result = run_report(report_data)

    assert result is not None
    assert len(result.get("errors", [])) >= 1
    assert any("classifier error" in err.lower() for err in result.get("errors", []))
