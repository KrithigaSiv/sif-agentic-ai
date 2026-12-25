"""Unit tests for LLMClient Gemini default provider, mock mode, errors, and retries."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.config import settings
from app.llm import LLMClient
from app.schemas import EnergyType, SIFClassificationOutput


def test_default_provider_is_gemini(monkeypatch):
    """Provider defaults to 'gemini' when LLM_PROVIDER is not overridden."""
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setattr(settings, "LLM_PROVIDER", "gemini")

    client = LLMClient(mock_mode=True, use_cache=False)

    assert client.provider == "gemini"
    assert client.mock_mode is True


def test_mock_mode_returns_valid_schema_without_key(monkeypatch):
    """Mock mode returns a valid Pydantic schema object with no API key."""
    monkeypatch.setenv("MOCK_LLM", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")

    client = LLMClient(use_cache=False)
    result = client.generate_structured(
        prompt='INCIDENT REPORT:\n"""Ironworker walked unclipped at elevation 28 ft."""',
        response_model=SIFClassificationOutput,
    )

    assert isinstance(result, SIFClassificationOutput)
    assert result.is_sif_precursor is True
    assert result.energy_type == EnergyType.GRAVITY


def test_missing_key_raises_only_when_mock_false(monkeypatch):
    """Missing API key raises a clear error only when MOCK_LLM=false."""
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "")

    # No error in mock mode
    monkeypatch.setenv("MOCK_LLM", "true")
    mock_client = LLMClient(use_cache=False)
    assert mock_client.mock_mode is True

    # Clear error when MOCK_LLM=false
    monkeypatch.setenv("MOCK_LLM", "false")
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        LLMClient(use_cache=False)


def test_missing_anthropic_key_raises_when_mock_false(monkeypatch):
    """Anthropic optional provider also raises when MOCK_LLM=false and key missing."""
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("MOCK_LLM", "false")

    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        LLMClient(use_cache=False)


def test_gemini_retries_on_429_and_succeeds(monkeypatch):
    """Simulated HTTP 429 error triggers exponential backoff retry and returns valid output."""
    sleep_calls = []
    monkeypatch.setattr("app.llm.time.sleep", lambda s: sleep_calls.append(s))

    valid_json = (
        '{"is_sif_precursor": true, "energy_type": "Gravity", '
        '"failed_control": "Harness unclipped", "direct_control_present": false, '
        '"confidence": 0.94, "reasoning": "Fall hazard at height.", "citations": []}'
    )

    fake_models = MagicMock()
    rate_limit_error = RuntimeError("429 RESOURCE_EXHAUSTED: Quota exceeded")
    fake_models.generate_content.side_effect = [
        rate_limit_error,
        SimpleNamespace(text=valid_json),
    ]
    fake_client = SimpleNamespace(models=fake_models)

    with patch("google.genai.Client", return_value=fake_client):
        client = LLMClient(
            provider="gemini",
            api_key="test-key-not-real",
            model="gemini-flash-lite-latest",
            mock_mode=False,
            use_cache=False,
            call_delay_seconds=0,
        )
        result = client.generate_structured(
            prompt="Unclipped worker at 20 ft",
            response_model=SIFClassificationOutput,
        )

    assert isinstance(result, SIFClassificationOutput)
    assert result.is_sif_precursor is True
    assert result.energy_type == EnergyType.GRAVITY
    assert fake_models.generate_content.call_count == 2
    assert len(sleep_calls) == 1 and sleep_calls[0] > 0


def test_gemini_retries_once_on_parse_failure(monkeypatch):
    """Invalid JSON from Gemini is retried once and succeeds when next response is valid."""
    monkeypatch.setattr("app.llm.time.sleep", lambda s: None)

    valid_json = (
        '{"is_sif_precursor": false, "energy_type": "None", '
        '"failed_control": "None", "direct_control_present": true, '
        '"confidence": 0.9, "reasoning": "Low energy event.", "citations": []}'
    )

    fake_models = MagicMock()
    fake_models.generate_content.side_effect = [
        SimpleNamespace(text="not valid json"),
        SimpleNamespace(text=valid_json),
    ]
    fake_client = SimpleNamespace(models=fake_models)

    with patch("google.genai.Client", return_value=fake_client):
        client = LLMClient(
            provider="gemini",
            api_key="test-key-not-real",
            model="gemini-flash-lite-latest",
            mock_mode=False,
            use_cache=False,
            call_delay_seconds=0,
        )
        result = client.generate_structured(
            prompt="Minor paper cut",
            response_model=SIFClassificationOutput,
            max_retries=0,
        )

    assert isinstance(result, SIFClassificationOutput)
    assert result.is_sif_precursor is False
    assert fake_models.generate_content.call_count == 2


def test_gemini_caches_structured_response(monkeypatch, tmp_path):
    """Gemini responses are cached on disk and reused on repeated identical calls."""
    import app.llm as llm_mod

    monkeypatch.setattr(llm_mod, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(llm_mod, "CACHE_FILE", tmp_path / "llm_cache.json")

    valid_json = (
        '{"is_sif_precursor": true, "energy_type": "Electrical", '
        '"failed_control": "Arc flash PPE absent", "direct_control_present": false, '
        '"confidence": 0.96, "reasoning": "Energized 480V hazard.", "citations": []}'
    )

    fake_models = MagicMock()
    fake_models.generate_content.return_value = SimpleNamespace(text=valid_json)
    fake_client = SimpleNamespace(models=fake_models)

    with patch("google.genai.Client", return_value=fake_client):
        client = LLMClient(
            provider="gemini",
            api_key="test-key-not-real",
            model="gemini-flash-lite-latest",
            mock_mode=False,
            use_cache=True,
            call_delay_seconds=0,
        )
        out1 = client.generate_structured("480V arc flash", SIFClassificationOutput)
        out2 = client.generate_structured("480V arc flash", SIFClassificationOutput)

    assert out1 == out2
    assert fake_models.generate_content.call_count == 1
