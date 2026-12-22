"""Unit tests for Pydantic v2 schemas and data validation in Phase 1."""

import pytest
from app.schemas import (
    EnergyType,
    RiskLevel,
    ApprovalStatus,
    ControlHierarchy,
    PriorityLevel,
    NearMissReportInput,
    IntakeExtractionOutput,
    Citation,
    SIFClassificationOutput,
    PatternFinding,
    RiskFactorBreakdown,
    RiskScoreOutput,
    ActionItem,
    CorrectiveActionsOutput,
    ApprovalRecord,
    SIFGraphState,
)


def test_near_miss_report_input_valid():
    """Verify NearMissReportInput accepts standard raw report fields."""
    report = NearMissReportInput(
        report_id="RPT-TEST-001",
        site="Site B - North Pier",
        date="2026-10-05",
        task="Steel erection",
        description="Worker unclipped harness at 28ft elevation.",
    )
    assert report.report_id == "RPT-TEST-001"
    assert report.site == "Site B - North Pier"
    assert "elevation" in report.description


def test_intake_extraction_output_defaults_and_missing_fields():
    """Verify IntakeExtractionOutput handles incomplete reports without crashing."""
    extracted = IntakeExtractionOutput(
        cleaned_description="Guy almost hit by pipe swung by crane",
        missing_fields=["site", "date", "task"],
    )
    assert extracted.site == "Unknown Site"
    assert extracted.date == "Unknown Date"
    assert len(extracted.missing_fields) == 3
    assert "site" in extracted.missing_fields


def test_citation_schema():
    """Verify Citation schema structure and default relevance score."""
    citation = Citation(
        source_file="fall_protection_1926_m.txt",
        section_id="1926.501(b)(1)",
        title="Unprotected Sides and Edges",
        snippet="Each employee on walking/working surface 6ft or more above lower level...",
        relevance_score=0.92,
    )
    assert citation.section_id == "1926.501(b)(1)"
    assert citation.relevance_score == 0.92


def test_sif_classification_output_validation():
    """Verify SIFClassificationOutput enforces enums, types, and clamps confidence."""
    # Valid positive classification
    out = SIFClassificationOutput(
        is_sif_precursor=True,
        energy_type=EnergyType.GRAVITY,
        failed_control="100% tie-off harness lanyard unclipped",
        direct_control_present=False,
        confidence=0.95,
        reasoning="High potential fall from 28ft elevation with absent harness anchor.",
        citations=[
            Citation(
                source_file="fall_protection_1926_m.txt",
                section_id="1926.501(b)(1)",
                title="Unprotected Sides and Edges",
                snippet="Must be protected by guardrails or PFAS.",
                relevance_score=0.95,
            )
        ],
    )
    assert out.is_sif_precursor is True
    assert out.energy_type == EnergyType.GRAVITY
    assert len(out.citations) == 1

    # Confidence clamping test (>1.0 should be clamped to 1.0)
    out_clamp = SIFClassificationOutput(
        is_sif_precursor=False,
        energy_type=EnergyType.NONE,
        failed_control="None",
        direct_control_present=True,
        confidence=1.5,
        reasoning="Minor office paper cut.",
    )
    assert out_clamp.confidence == 1.0


def test_pattern_finding_schema():
    """Verify PatternFinding schema with default values."""
    pattern = PatternFinding(
        pattern_detected=True,
        cluster_count=4,
        time_window_days=30,
        site="Site B - North Pier",
        matching_report_ids=["RPT-001", "RPT-002", "RPT-003", "RPT-004"],
        summary="Cluster of 4 elevated fall-related incidents at Site B within 20 days.",
    )
    assert pattern.pattern_detected is True
    assert len(pattern.matching_report_ids) == 4


def test_risk_score_output_validation():
    """Verify RiskScoreOutput and RiskFactorBreakdown."""
    breakdown = RiskFactorBreakdown(
        energy_severity_weight=1.0,
        control_failure_factor=1.0,
        recurrence_multiplier=1.45,
        confidence_factor=0.975,
        raw_score=1.41375,
        normalized_score=94.25,
    )
    risk_out = RiskScoreOutput(
        score=94.25,
        label=RiskLevel.CRITICAL,
        factors=breakdown,
        explanation="Gravity hazard with unclipped tie-off and 4 repeat incidents at Site B.",
    )
    assert risk_out.score == 94.25
    assert risk_out.label == RiskLevel.CRITICAL
    assert risk_out.factors.recurrence_multiplier == 1.45


def test_corrective_actions_output():
    """Verify ActionItem and CorrectiveActionsOutput hierarchy enums."""
    immediate = ActionItem(
        action_type="Immediate",
        title="Stop elevated work and verify PFAS anchors",
        description="Inspect ironworker harnesses and require certified anchor points.",
        hierarchy_level=ControlHierarchy.ENGINEERING,
        suggested_owner="Site Safety Officer",
        priority=PriorityLevel.IMMEDIATE,
        target_timeline_days=1,
    )
    long_term = ActionItem(
        action_type="Long-term",
        title="Install horizontal static lifelines on all primary steel spans",
        description="Eliminate unhooking requirements by installing continuous steel cable lifelines.",
        hierarchy_level=ControlHierarchy.ENGINEERING,
        suggested_owner="Chief Rigging Engineer",
        priority=PriorityLevel.HIGH,
        target_timeline_days=14,
    )
    actions = CorrectiveActionsOutput(
        immediate_actions=[immediate],
        long_term_controls=[long_term],
        summary="Mitigate fall hazards on North Pier steel erection.",
    )
    assert len(actions.immediate_actions) == 1
    assert actions.immediate_actions[0].hierarchy_level == ControlHierarchy.ENGINEERING
    assert actions.long_term_controls[0].priority == PriorityLevel.HIGH


def test_approval_record_schema():
    """Verify human-in-the-loop audit log schema."""
    audit = ApprovalRecord(
        report_id="RPT-001",
        reviewer="safety.director@apex.com",
        decision=ApprovalStatus.APPROVED,
        notes="Reviewed and approved horizontal lifeline proposal.",
        timestamp="2026-10-05T14:30:00Z",
    )
    assert audit.decision == ApprovalStatus.APPROVED
    assert audit.reviewer == "safety.director@apex.com"

