"""Unit tests for RAG ingestion, retriever, and citations in classifier."""

import pytest
from app.config import settings
from app.rag.ingest import parse_osha_file, parse_sop_file, load_all_documents
from app.rag.retriever import safety_retriever, SafetyStandardRetriever
from app.agents.classifier import SIFClassifierAgent
from app.schemas import Citation, EnergyType


def test_parse_osha_file():
    """Verify parse_osha_file extracts section IDs, titles, and text chunks."""
    fall_file = settings.OSHA_DIR / "fall_protection_1926_m.txt"
    chunks = parse_osha_file(fall_file)

    assert len(chunks) >= 6
    section_ids = [c["section_id"] for c in chunks]
    assert "1926.501(b)(1)" in section_ids
    assert all(c["doc_type"] == "OSHA" for c in chunks)
    assert all(len(c["text"]) > 50 for c in chunks)


def test_parse_sop_file():
    """Verify parse_sop_file extracts SOP section numbers, titles, and text chunks."""
    heights_sop = settings.SOPS_DIR / "sop_001_working_at_heights.txt"
    chunks = parse_sop_file(heights_sop)

    assert len(chunks) >= 5
    assert all(c["doc_type"] == "SOP" for c in chunks)
    assert any("SOP-HSE-001" in c["section_id"] for c in chunks)


def test_load_all_documents():
    """Verify load_all_documents chunks all 8 OSHA files and 5 SOP files."""
    chunks = load_all_documents()
    assert len(chunks) == 84  # 56 OSHA + 28 SOP

    osha_count = sum(1 for c in chunks if c["doc_type"] == "OSHA")
    sop_count = sum(1 for c in chunks if c["doc_type"] == "SOP")
    assert osha_count == 56
    assert sop_count == 28


def test_retriever_fall_protection_query():
    """Verify retriever retrieves relevant fall protection citation for height incident."""
    citations = safety_retriever.retrieve(
        query="Worker unclipped harness lanyard at 28ft height on open girder",
        k=3,
        energy_type="Gravity",
    )
    assert len(citations) > 0
    assert isinstance(citations[0], Citation)
    assert citations[0].relevance_score > 0.40

    # Should retrieve either OSHA Subpart M or SOP-001 Working at Heights
    sources = [c.source_file for c in citations]
    assert any("fall_protection" in s or "working_at_heights" in s or "scaffolding" in s for s in sources)


def test_retriever_loto_query():
    """Verify retriever retrieves LOTO standard for hazardous energy isolation."""
    citations = safety_retriever.retrieve(
        query="Depressurization and zero-energy line drain verification absent",
        k=3,
        energy_type="Pressure",
    )
    assert len(citations) > 0
    sources = [c.source_file for c in citations]
    assert any("lockout_tagout" in s or "excavation" in s for s in sources)


def test_retriever_format_citations_text():
    """Verify human-readable citation formatting."""
    # Test empty
    assert safety_retriever.format_citations_text([]) == "No matching standard found."

    # Test with citations
    sample = [
        Citation(
            source_file="fall_protection_1926_m.txt",
            section_id="1926.501(b)(1)",
            title="Unprotected Sides and Edges",
            snippet="Each employee 6ft or more above lower level...",
            relevance_score=0.91,
        )
    ]
    formatted = safety_retriever.format_citations_text(sample)
    assert "1926.501(b)(1)" in formatted
    assert "Unprotected Sides and Edges" in formatted
    assert "0.91" in formatted


def test_classifier_attaches_retrieved_citations_for_sif():
    """Verify SIFClassifierAgent automatically retrieves and attaches citations for SIFs."""
    agent = SIFClassifierAgent()
    report = "Carpenter stepped on loose scaffold plank at 21ft height, no guardrail on outer face."
    result = agent.classify(report_text=report, site="Site B", task="Scaffold work")

    assert result.is_sif_precursor is True
    assert len(result.citations) > 0
    assert result.citations[0].relevance_score > 0.0


def test_classifier_does_not_attach_citations_for_non_sif():
    """Verify non-SIF reports do not attach irrelevant regulatory citations."""
    agent = SIFClassifierAgent()
    report = "Worker dropped standard blue masking tape roll from bench onto boot."
    result = agent.classify(report_text=report, site="Site C", task="Housekeeping")

    assert result.is_sif_precursor is False
    assert len(result.citations) == 0

