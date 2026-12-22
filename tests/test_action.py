"""Unit tests for ActionAgent in app/agents/action.py."""

import pytest
from app.agents.action import action_agent
from app.schemas import (
    SIFClassificationOutput,
    RiskScoreOutput,
    RiskFactorBreakdown,
    EnergyType,
    RiskLevel,
    ControlHierarchy,
    PriorityLevel,
    CorrectiveActionsOutput,
)


def test_action_agent_generates_hierarchy_of_controls():
    """Verify action agent drafts immediate and long-term controls."""
    classification = SIFClassificationOutput(
        is_sif_precursor=True,
        energy_type=EnergyType.GRAVITY,
        failed_control="Harness unclipped at 28ft height",
        direct_control_present=False,
        confidence=0.95,
        reasoning="Critical fall risk from elevated steel beam.",
    )
    risk = RiskScoreOutput(
        score=94.5,
        label=RiskLevel.CRITICAL,
        factors=RiskFactorBreakdown(
            energy_severity_weight=1.0,
            control_failure_factor=1.0,
            recurrence_multiplier=1.45,
            confidence_factor=0.975,
            raw_score=1.41375,
            normalized_score=94.5,
        ),
        explanation="Critical risk level",
    )

    actions = action_agent.generate_actions(
        report_text="Ironworker unclipped harness at 28ft elevation.",
        classification=classification,
        risk=risk,
    )

    assert isinstance(actions, CorrectiveActionsOutput)
    assert len(actions.immediate_actions) >= 1
    assert len(actions.long_term_controls) >= 1

    # Check Hierarchy of Controls assignment
    levels = [a.hierarchy_level for a in actions.immediate_actions + actions.long_term_controls]
    assert any(l in (ControlHierarchy.ENGINEERING, ControlHierarchy.ADMINISTRATIVE) for l in levels)

    # Check owners
    owners = [a.suggested_owner for a in actions.immediate_actions + actions.long_term_controls]
    assert any("Officer" in o or "Manager" in o or "Supervisor" in o for o in owners)


def test_action_agent_minor_non_sif():
    """Verify action agent handles minor non-SIF events appropriately."""
    classification = SIFClassificationOutput(
        is_sif_precursor=False,
        energy_type=EnergyType.NONE,
        failed_control="None",
        direct_control_present=True,
        confidence=0.92,
        reasoning="Minor paper cut while opening ream.",
    )
    actions = action_agent.generate_actions(
        report_text="Employee got paper cut on finger.",
        classification=classification,
    )
    assert isinstance(actions, CorrectiveActionsOutput)
    assert len(actions.immediate_actions) >= 1
    assert "housekeeping" in actions.summary.lower() or "minor" in actions.summary.lower()

