"""Unit tests for IntakeAgent in app/agents/intake.py."""

import pytest
from app.agents.intake import intake_agent
from app.schemas import IntakeExtractionOutput


def test_intake_clean_report():
    """Verify intake agent processes complete reports cleanly."""
    raw = "Ironworker unclipped harness lanyard at 28ft elevation while moving around column."
    res = intake_agent.process(
        raw_text=raw,
        site="Site B - North Pier",
        date="2026-10-05",
        task="Steel erection",
        report_id="RPT-TEST-INTAKE-01",
    )
    assert isinstance(res, IntakeExtractionOutput)
    assert res.site == "Site B - North Pier"
    assert res.date == "2026-10-05"
    assert res.task == "Steel erection"
    assert len(res.missing_fields) == 0
    assert len(res.cleaned_description) > 10


def test_intake_flags_missing_fields_without_crashing():
    """Verify intake agent identifies missing site, date, or task without crashing."""
    raw = "guy almost hit by heavy steel pipe crane lifted above walkway no tag line"
    res = intake_agent.process(
        raw_text=raw,
        site="",  # missing site
        date="",  # missing date
        task="",  # missing task
        report_id="RPT-TEST-INTAKE-02",
    )
    assert isinstance(res, IntakeExtractionOutput)
    assert "site" in res.missing_fields
    assert "date" in res.missing_fields
    assert "task" in res.missing_fields
    assert res.site == "Unknown Site"
    assert res.date == "Unknown Date"

