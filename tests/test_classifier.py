"""Unit tests for LLMClient and SIFClassifierAgent."""

import pytest
from app.llm import LLMClient
from app.agents.classifier import SIFClassifierAgent, FEW_SHOT_EXAMPLES, SYSTEM_PROMPT
from app.schemas import SIFClassificationOutput, EnergyType


def test_few_shot_prompt_contains_all_six_examples():
    """Verify few-shot prompt contains all 6 diverse examples including negatives."""
    assert "[Example 1: Positive SIF - Gravity]" in FEW_SHOT_EXAMPLES
    assert "[Example 2: Positive SIF - Electrical]" in FEW_SHOT_EXAMPLES
    assert "[Example 3: Positive SIF - Mechanical]" in FEW_SHOT_EXAMPLES
    assert "[Example 4: Negative Non-SIF - Housekeeping / Low Energy]" in FEW_SHOT_EXAMPLES
    assert "[Example 5: Negative Non-SIF - Minor First Aid]" in FEW_SHOT_EXAMPLES
    assert "[Example 6: Positive SIF - Chemical / Pressure]" in FEW_SHOT_EXAMPLES


def test_system_prompt_defines_energy_categories():
    """Verify system prompt clearly lists energy categories."""
    assert "GRAVITY" in SYSTEM_PROMPT
    assert "ELECTRICAL" in SYSTEM_PROMPT
    assert "PRESSURE" in SYSTEM_PROMPT
    assert "MECHANICAL" in SYSTEM_PROMPT
    assert "CHEMICAL" in SYSTEM_PROMPT
    assert "ENERGY-BASED SAFETY PARADIGM" in SYSTEM_PROMPT


def test_mock_llm_classification_gravity():
    """Verify mock classification identifies gravity fall precursor."""
    agent = SIFClassifierAgent()
    report = "Ironworker walking on 6-inch steel beam at elevation 28 ft unclipped both lanyards."
    result = agent.classify(report_text=report, site="Site B - North Pier", task="Steel erection")

    assert isinstance(result, SIFClassificationOutput)
    assert result.is_sif_precursor is True
    assert result.energy_type == EnergyType.GRAVITY
    assert result.confidence >= 0.85
    assert len(result.reasoning) > 10


def test_mock_llm_classification_electrical():
    """Verify mock classification identifies electrical hazard."""
    agent = SIFClassifierAgent()
    report = "Electrician racking 480V 800A circuit breaker when arc flash spark occurred."
    result = agent.classify(report_text=report, site="Substation Delta", task="Breaker racking")

    assert result.is_sif_precursor is True
    assert result.energy_type == EnergyType.ELECTRICAL
    assert "arc flash" in result.failed_control.lower() or "de-energization" in result.failed_control.lower()


def test_mock_llm_classification_negative_non_sif():
    """Verify mock classification correctly rejects low-energy minor events."""
    agent = SIFClassifierAgent()
    report = "Office worker tripped on loose carpet edge in lobby, stumbled but caught balance. No injury."
    result = agent.classify(report_text=report, site="Headquarters", task="Walking to office")

    assert result.is_sif_precursor is False
    assert result.energy_type == EnergyType.NONE
    assert result.failed_control == "None"


def test_llm_cache_persistence(tmp_path):
    """Verify LLM client caching behaves properly."""
    client = LLMClient(mock_mode=True, use_cache=True)
    report = "Testing crane boom within 4 feet of high voltage 115 kV line."
    out1 = client.generate_structured(report, SIFClassificationOutput)
    out2 = client.generate_structured(report, SIFClassificationOutput)

    assert out1.is_sif_precursor == out2.is_sif_precursor
    assert out1.energy_type == out2.energy_type

