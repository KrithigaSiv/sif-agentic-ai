"""Unit tests for PatternDetectionAgent in app/agents/pattern.py."""

import pytest
from app.agents.pattern import pattern_agent
from app.schemas import PatternFinding


def test_pattern_detection_on_site_b_cluster():
    """Verify pattern detection finds repeat fall cluster at Site B."""
    res = pattern_agent.detect_patterns(
        report_id="RPT-TEST-NEW",
        site="Site B - North Pier",
        task="Steel erection",
        description="Worker unclipped harness at 28ft height on elevated girder",
        energy_type="Gravity",
        date="2026-10-25",
        window_days=30,
    )
    assert isinstance(res, PatternFinding)
    assert res.pattern_detected is True
    assert res.cluster_count >= 2
    assert len(res.matching_report_ids) >= 2
    assert "REPEAT PATTERN DETECTED" in res.summary
    assert "Site B - North Pier" in res.summary


def test_pattern_detection_on_plant_alpha_cluster():
    """Verify pattern detection finds repeat pressure/chemical cluster at Plant Alpha."""
    res = pattern_agent.detect_patterns(
        report_id="RPT-TEST-PA",
        site="Plant Alpha - Chemical Unit",
        task="Acid line maintenance",
        description="Flange leak sprayed pressurized sulfuric acid line",
        energy_type="Pressure",
        date="2026-10-22",
        window_days=30,
    )
    assert res.pattern_detected is True
    assert res.cluster_count >= 2
    assert len(res.matching_report_ids) >= 2


def test_pattern_detection_isolated_site():
    """Verify isolated single report does not trigger repeat cluster."""
    res = pattern_agent.detect_patterns(
        report_id="RPT-TEST-ISO",
        site="Isolated Small Substation 99",
        task="Cleaning",
        description="Minor dust in locker room",
        energy_type="None",
        date="2026-10-01",
        window_days=30,
    )
    assert res.pattern_detected is False
    assert res.cluster_count <= 1
    assert "No historical pattern" in res.summary


def test_pattern_detection_unknown_site():
    """Verify missing site is handled gracefully without errors."""
    res = pattern_agent.detect_patterns(
        report_id="RPT-TEST-UNKNOWN",
        site="",
        task="General",
        description="Something fell",
        energy_type="Gravity",
    )
    assert res.pattern_detected is False
    assert res.cluster_count == 0
    assert "unspecified" in res.summary

