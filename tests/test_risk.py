"""Unit tests for deterministic risk scoring formula and config weights."""

import pytest
from app.config import (
    settings,
    ENERGY_SEVERITY_WEIGHTS,
    CONTROL_FAILURE_FACTORS,
    RECURRENCE_BASE,
    RECURRENCE_MAX,
    APPROVAL_REQUIRED_THRESHOLD,
)
from app.schemas import EnergyType, RiskLevel


def test_energy_weights_coverage():
    """Verify all 10 standard energy types plus NONE have valid positive weights."""
    expected_energies = [
        "GRAVITY",
        "ELECTRICAL",
        "PRESSURE",
        "MECHANICAL",
        "CHEMICAL",
        "THERMAL",
        "MOTION",
        "RADIATION",
        "BIOLOGICAL",
        "SOUND",
        "NONE",
    ]
    for energy in expected_energies:
        assert energy in ENERGY_SEVERITY_WEIGHTS
        weight = ENERGY_SEVERITY_WEIGHTS[energy]
        assert 0.0 < weight <= 1.0


def test_gravity_and_electrical_have_highest_severity():
    """Verify that gravity and electrical are calibrated at 1.0."""
    assert ENERGY_SEVERITY_WEIGHTS["GRAVITY"] == 1.0
    assert ENERGY_SEVERITY_WEIGHTS["ELECTRICAL"] == 1.0
    assert ENERGY_SEVERITY_WEIGHTS["NONE"] == 0.10


def test_control_factors():
    """Verify control failure factors adhere to the hierarchy."""
    assert CONTROL_FAILURE_FACTORS["absent"] == 1.0
    assert CONTROL_FAILURE_FACTORS["failed"] == 0.90
    assert CONTROL_FAILURE_FACTORS["partial"] == 0.50
    assert CONTROL_FAILURE_FACTORS["effective"] == 0.15


def test_recurrence_multiplier_capping():
    """Verify recurrence multiplier caps at 1.50."""
    assert settings.calculate_recurrence_multiplier(0) == 1.00
    assert settings.calculate_recurrence_multiplier(1) == 1.15
    assert settings.calculate_recurrence_multiplier(2) == 1.30
    assert settings.calculate_recurrence_multiplier(3) == 1.45
    assert settings.calculate_recurrence_multiplier(4) == 1.50
    assert settings.calculate_recurrence_multiplier(10) == 1.50  # Capped at 1.50


def test_risk_label_classification():
    """Verify risk labels correspond to the specified thresholds (<25, 25-50, 50-75, 75+)."""
    assert settings.get_risk_label(10.0) == "Low"
    assert settings.get_risk_label(24.9) == "Low"
    assert settings.get_risk_label(25.0) == "Medium"
    assert settings.get_risk_label(49.9) == "Medium"
    assert settings.get_risk_label(50.0) == "High"
    assert settings.get_risk_label(74.9) == "High"
    assert settings.get_risk_label(75.0) == "Critical"
    assert settings.get_risk_label(99.0) == "Critical"


def test_risk_formula_deterministic_calculation():
    """Verify the deterministic formula:
    score = energy_severity_weight * control_failure_factor * recurrence_multiplier
            * (0.5 + 0.5 * confidence), normalized to 0-100.
    """
    # Critical case: Gravity fall, control absent, 3 repeats, confidence 1.0
    weight = settings.get_energy_weight("Gravity")  # 1.0
    control_factor = CONTROL_FAILURE_FACTORS["absent"]  # 1.0
    recurrence = settings.calculate_recurrence_multiplier(3)  # 1.45
    confidence = 1.0
    conf_factor = 0.5 + (0.5 * confidence)  # 1.0

    raw_score = weight * control_factor * recurrence * conf_factor  # 1.45
    # Max possible raw score is 1.0 * 1.0 * 1.5 * 1.0 = 1.5
    normalized = (raw_score / 1.5) * 100.0  # (1.45 / 1.5) * 100 = 96.67
    label = settings.get_risk_label(normalized)

    assert label == "Critical"
    assert normalized > APPROVAL_REQUIRED_THRESHOLD

    # Low case: Paper cut / None energy, control present, 0 repeats, confidence 0.8
    none_weight = settings.get_energy_weight("None")  # 0.10
    none_control = CONTROL_FAILURE_FACTORS["effective"]  # 0.15
    none_recurrence = settings.calculate_recurrence_multiplier(0)  # 1.0
    none_conf_factor = 0.5 + (0.5 * 0.8)  # 0.9

    none_raw = none_weight * none_control * none_recurrence * none_conf_factor
    none_norm = (none_raw / 1.5) * 100.0
    none_label = settings.get_risk_label(none_norm)

    assert none_label == "Low"
    assert none_norm < APPROVAL_REQUIRED_THRESHOLD


def test_risk_scoring_agent_full_flow():
    """Verify RiskScoringAgent calculates risk output and factor breakdown."""
    from app.agents.risk import risk_agent
    from app.schemas import SIFClassificationOutput, PatternFinding

    classification = SIFClassificationOutput(
        is_sif_precursor=True,
        energy_type=EnergyType.GRAVITY,
        failed_control="Harness tie-off absent",
        direct_control_present=False,
        confidence=0.95,
        reasoning="Fall from height",
    )
    pattern = PatternFinding(
        pattern_detected=True,
        cluster_count=3,
        time_window_days=30,
        site="Site B - North Pier",
        matching_report_ids=["RPT-001", "RPT-002", "RPT-003"],
    )

    out = risk_agent.calculate_risk(classification=classification, pattern=pattern)

    assert out.score >= 75.0
    assert out.label == RiskLevel.CRITICAL
    assert out.factors.energy_severity_weight == 1.0
    assert out.factors.control_failure_factor == 1.0
    assert out.factors.recurrence_multiplier == 1.45
    assert "MANDATORY ACTION" in out.explanation


