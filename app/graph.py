"""LangGraph Orchestration Pipeline for SIF Precursor Detection System.

Defines the multi-agent execution graph with human-in-the-loop review:
- Nodes: Intake -> Classifier -> (if not SIF precursor: store and end) -> Pattern -> Risk -> (if High or Critical: INTERRUPT for human approval) -> Action -> Store
- Checkpointer: SqliteSaver for thread persistence and pause/resume capability
- Public functions: run_report(report) and resume_report(report_id, decision, notes, edited_action)
"""

from __future__ import annotations

import sqlite3
import uuid
from pathlib import Path
from typing import Dict, Any, Optional, Union, List

from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.sqlite import SqliteSaver

from app.config import settings, APPROVAL_REQUIRED_THRESHOLD
from app.schemas import (
    SIFGraphState,
    NearMissReportInput,
    SIFClassificationOutput,
    PatternFinding,
    RiskScoreOutput,
    RiskLevel,
    Citation,
    ApprovalStatus,
    RiskFactorBreakdown,
)
from app.agents.intake import intake_agent
from app.agents.classifier import classifier_agent
from app.agents.pattern import pattern_agent
from app.agents.risk import risk_agent
from app.agents.action import action_agent
from app.db import save_report, save_analysis_result, record_approval
from app.logging_setup import get_logger, AgentStepLogger

logger = get_logger("app.graph")

# Global checkpointer and compiled graph caches
_global_checkpointer: Optional[SqliteSaver] = None
_global_checkpointer_conn: Optional[sqlite3.Connection] = None
_global_graph = None


def get_checkpointer(db_path: Optional[str] = None) -> SqliteSaver:
    """Get or initialize the persistent SQLite checkpointer for LangGraph."""
    global _global_checkpointer, _global_checkpointer_conn

    if db_path is not None:
        conn = sqlite3.connect(db_path, check_same_thread=False)
        saver = SqliteSaver(conn)
        saver.setup()
        return saver

    if _global_checkpointer is None:
        checkpoint_file = Path(settings.DATA_DIR) / "graph_checkpoints.db"
        checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
        _global_checkpointer_conn = sqlite3.connect(str(checkpoint_file), check_same_thread=False)
        _global_checkpointer = SqliteSaver(_global_checkpointer_conn)
        _global_checkpointer.setup()
        logger.info(f"Initialized SQLite checkpointer at {checkpoint_file}")

    return _global_checkpointer


def _save_state_to_db(state: SIFGraphState, default_status: Optional[str] = None) -> None:
    """Helper to persist graph state into SQLite reports and analysis_results tables."""
    report_id = state.get("report_id", "")
    if not report_id:
        return

    extracted = state.get("extracted_fields", {})
    site = state.get("site") or extracted.get("site") or "Unknown Site"
    date = state.get("date") or extracted.get("date") or "Unknown Date"
    task = state.get("task") or extracted.get("task") or "Unspecified Task"
    desc = extracted.get("cleaned_description") or state.get("raw_text", "")
    raw_text = state.get("raw_text", desc)
    missing_fields = state.get("missing_fields") or extracted.get("missing_fields", [])

    save_report(
        report_id=report_id,
        site=site,
        date=date,
        task=task,
        description=desc,
        raw_text=raw_text,
        missing_fields=missing_fields,
    )

    classification = state.get("classification", {})
    citations = state.get("retrieved_citations", [])
    pattern = state.get("pattern_findings", {})

    status = state.get("approval_status") or default_status or "Not Required"

    save_analysis_result({
        "report_id": report_id,
        "is_sif_precursor": classification.get("is_sif_precursor", False),
        "energy_type": classification.get("energy_type", "None"),
        "failed_control": classification.get("failed_control", ""),
        "direct_control_present": classification.get("direct_control_present", False),
        "confidence": classification.get("confidence", 0.0),
        "reasoning": classification.get("reasoning", ""),
        "citations": citations,
        "pattern_detected": pattern.get("pattern_detected", False),
        "cluster_count": pattern.get("cluster_count", 0),
        "matching_report_ids": pattern.get("matching_report_ids", []),
        "pattern_summary": pattern.get("summary", ""),
        "risk_score": state.get("risk_score", 0.0),
        "risk_label": state.get("risk_label", "Low"),
        "risk_explanation": state.get("risk_explanation", ""),
        "recommended_actions": state.get("recommended_actions", {}),
        "needs_approval": state.get("needs_approval", False),
        "approval_status": status,
        "approver_notes": state.get("approver_notes", ""),
    })


# ==============================================================================
# Graph Node Definitions
# ==============================================================================
def intake_node(state: SIFGraphState) -> Dict[str, Any]:
    """Ingests and standardizes messy text, extracting structured fields."""
    step_count = state.get("step_count", 0) + 1
    if step_count > settings.MAX_GRAPH_STEPS:
        return {
            "step_count": step_count,
            "errors": list(state.get("errors", [])) + ["Max step limit reached in intake node."],
        }

    with AgentStepLogger("Graph", "intake_node", logger):
        errors = list(state.get("errors", []))
        try:
            raw_text = state.get("raw_text", "")
            site = state.get("site", "")
            date = state.get("date", "")
            task = state.get("task", "")
            report_id = state.get("report_id", "")

            extraction = intake_agent.process(
                raw_text=raw_text,
                site=site,
                date=date,
                task=task,
                report_id=report_id,
            )

            return {
                "extracted_fields": extraction.model_dump(),
                "site": extraction.site,
                "date": extraction.date,
                "task": extraction.task,
                "missing_fields": extraction.missing_fields,
                "step_count": step_count,
            }
        except Exception as e:
            logger.error(f"Error in intake_node for {state.get('report_id')}: {e}")
            errors.append(f"Intake node error: {str(e)} - marked for manual review")
            return {
                "extracted_fields": {
                    "cleaned_description": state.get("raw_text", ""),
                    "site": state.get("site", "Unknown Site"),
                    "date": state.get("date", "Unknown Date"),
                    "task": state.get("task", "Unspecified Task"),
                    "missing_fields": ["manual review required"],
                },
                "site": state.get("site", "Unknown Site"),
                "date": state.get("date", "Unknown Date"),
                "task": state.get("task", "Unspecified Task"),
                "missing_fields": ["manual review required"],
                "step_count": step_count,
                "errors": errors,
            }


def classifier_node(state: SIFGraphState) -> Dict[str, Any]:
    """Classifies SIF precursor status, identifies energy type, and retrieves citations."""
    step_count = state.get("step_count", 0) + 1
    if step_count > settings.MAX_GRAPH_STEPS:
        return {
            "step_count": step_count,
            "errors": list(state.get("errors", [])) + ["Max step limit reached in classifier node."],
        }

    with AgentStepLogger("Graph", "classifier_node", logger):
        errors = list(state.get("errors", []))
        try:
            extracted = state.get("extracted_fields", {})
            report_text = extracted.get("cleaned_description") or state.get("raw_text", "")
            site = state.get("site", "")
            task = state.get("task", "")

            classification = classifier_agent.classify(
                report_text=report_text,
                site=site,
                task=task,
            )

            citations_dump = [
                c.model_dump() if hasattr(c, "model_dump") else c
                for c in classification.citations
            ]

            return {
                "classification": classification.model_dump(),
                "retrieved_citations": citations_dump,
                "step_count": step_count,
            }
        except Exception as e:
            logger.error(f"Error in classifier_node for {state.get('report_id')}: {e}")
            errors.append(f"Classifier error: {str(e)} - marked for manual review")
            fallback = {
                "is_sif_precursor": True,
                "energy_type": "None",
                "failed_control": "Manual review required due to classification error",
                "direct_control_present": False,
                "confidence": 0.50,
                "reasoning": f"Node failure: {str(e)}",
                "citations": [],
            }
            return {
                "classification": fallback,
                "retrieved_citations": [],
                "step_count": step_count,
                "errors": errors,
            }


def route_after_classifier(state: SIFGraphState) -> str:
    """If not a SIF precursor, skip straight to store and end."""
    if state.get("step_count", 0) >= settings.MAX_GRAPH_STEPS:
        return "store"
    classification = state.get("classification", {})
    is_sif = classification.get("is_sif_precursor", False)
    if not is_sif:
        logger.info(f"Report {state.get('report_id')} is NOT a SIF precursor. Routing to store.")
        return "store"
    return "pattern"


def pattern_node(state: SIFGraphState) -> Dict[str, Any]:
    """Identifies recurring clusters and hazard trends at the jobsite."""
    step_count = state.get("step_count", 0) + 1
    if step_count > settings.MAX_GRAPH_STEPS:
        return {
            "step_count": step_count,
            "errors": list(state.get("errors", [])) + ["Max step limit reached in pattern node."],
        }

    with AgentStepLogger("Graph", "pattern_node", logger):
        errors = list(state.get("errors", []))
        try:
            report_id = state.get("report_id", "")
            site = state.get("site", "")
            task = state.get("task", "")
            extracted = state.get("extracted_fields", {})
            desc = extracted.get("cleaned_description") or state.get("raw_text", "")
            classification = state.get("classification", {})
            energy_type = classification.get("energy_type", "None")
            date = state.get("date", "")

            findings = pattern_agent.detect_patterns(
                report_id=report_id,
                site=site,
                task=task,
                description=desc,
                energy_type=energy_type,
                date=date,
            )

            return {
                "pattern_findings": findings.model_dump(),
                "step_count": step_count,
            }
        except Exception as e:
            logger.error(f"Error in pattern_node for {state.get('report_id')}: {e}")
            errors.append(f"Pattern detection error: {str(e)} - marked for manual review")
            fallback = {
                "pattern_detected": False,
                "cluster_count": 0,
                "time_window_days": 30,
                "site": state.get("site", ""),
                "matching_report_ids": [],
                "summary": "Pattern detection error occurred; no cluster identified.",
            }
            return {
                "pattern_findings": fallback,
                "step_count": step_count,
                "errors": errors,
            }


def risk_node(state: SIFGraphState) -> Dict[str, Any]:
    """Calculates deterministic risk score and evaluates human approval requirement."""
    step_count = state.get("step_count", 0) + 1
    if step_count > settings.MAX_GRAPH_STEPS:
        return {
            "step_count": step_count,
            "errors": list(state.get("errors", [])) + ["Max step limit reached in risk node."],
        }

    with AgentStepLogger("Graph", "risk_node", logger):
        errors = list(state.get("errors", []))
        try:
            classification_data = state.get("classification", {})
            classification = SIFClassificationOutput(**classification_data)

            pattern_data = state.get("pattern_findings", {})
            pattern = PatternFinding(**pattern_data) if pattern_data else None

            risk_out = risk_agent.calculate_risk(
                classification=classification,
                pattern=pattern,
            )

            score = risk_out.score
            label = risk_out.label.value if hasattr(risk_out.label, "value") else str(risk_out.label)
            explanation = risk_out.explanation

            # High or Critical triggers interrupt
            needs_approval = (
                score >= APPROVAL_REQUIRED_THRESHOLD
                or label in (RiskLevel.HIGH.value, RiskLevel.CRITICAL.value, "High", "Critical")
            )
            approval_status = ApprovalStatus.PENDING.value if needs_approval else ApprovalStatus.NOT_REQUIRED.value

            return {
                "risk_score": score,
                "risk_label": label,
                "risk_explanation": explanation,
                "needs_approval": needs_approval,
                "approval_status": approval_status,
                "step_count": step_count,
            }
        except Exception as e:
            logger.error(f"Error in risk_node for {state.get('report_id')}: {e}")
            errors.append(f"Risk calculation error: {str(e)} - marked for manual review")
            return {
                "risk_score": 75.0,
                "risk_label": "High",
                "risk_explanation": f"Conservative high risk assigned due to calculation error: {e}",
                "needs_approval": True,
                "approval_status": ApprovalStatus.PENDING.value,
                "step_count": step_count,
                "errors": errors,
            }


def route_after_risk(state: SIFGraphState) -> str:
    """Route to human approval if High/Critical risk, otherwise proceed directly to action."""
    if state.get("step_count", 0) >= settings.MAX_GRAPH_STEPS:
        return "store"
    if state.get("needs_approval", False):
        logger.info(f"Report {state.get('report_id')} requires human approval. Routing to approval.")
        return "approval"
    logger.info(f"Report {state.get('report_id')} does not require approval. Routing to action.")
    return "action"


def approval_node(state: SIFGraphState) -> Dict[str, Any]:
    """Human-in-the-loop review interrupt node for High and Critical SIF precursors."""
    step_count = state.get("step_count", 0) + 1
    if step_count > settings.MAX_GRAPH_STEPS:
        return {
            "step_count": step_count,
            "errors": list(state.get("errors", [])) + ["Max step limit reached in approval node."],
        }

    # Persist pending state so approval queue / dashboard sees it immediately
    try:
        _save_state_to_db(state, default_status=ApprovalStatus.PENDING.value)
    except Exception as e:
        logger.warning(f"Could not persist pending state for {state.get('report_id')}: {e}")

    # Interrupt and wait for safety officer review
    interrupt_payload = {
        "report_id": state.get("report_id", ""),
        "site": state.get("site", ""),
        "date": state.get("date", ""),
        "task": state.get("task", ""),
        "risk_score": state.get("risk_score", 0.0),
        "risk_label": state.get("risk_label", "High"),
        "risk_explanation": state.get("risk_explanation", ""),
        "energy_type": state.get("classification", {}).get("energy_type", "None"),
        "failed_control": state.get("classification", {}).get("failed_control", ""),
        "message": "High/Critical SIF precursor requires safety professional approval.",
    }

    # LANGGRAPH INTERRUPT: Pauses execution until Command(resume=...) is invoked
    resume_payload = interrupt(interrupt_payload)

    # Execution resumes here when resume_report() is called
    if not isinstance(resume_payload, dict):
        resume_payload = {"decision": str(resume_payload)}

    raw_decision = str(resume_payload.get("decision", "Approved")).capitalize()
    if raw_decision.lower().startswith("app"):
        decision = ApprovalStatus.APPROVED.value
    elif raw_decision.lower().startswith("rej"):
        decision = ApprovalStatus.REJECTED.value
    elif raw_decision.lower().startswith("edit"):
        decision = ApprovalStatus.EDITED.value
    else:
        decision = raw_decision

    notes = str(resume_payload.get("notes", ""))
    reviewer = str(resume_payload.get("reviewer", "safety_officer"))
    edited_action = resume_payload.get("edited_action", None)

    # Persist human decision in approval audit log
    try:
        record_approval(
            report_id=state.get("report_id", ""),
            reviewer=reviewer,
            decision=decision,
            notes=notes,
            modified_actions=edited_action,
        )
    except Exception as e:
        logger.error(f"Error recording approval in audit log: {e}")

    updates: Dict[str, Any] = {
        "approval_status": decision,
        "approver_notes": notes,
        "step_count": step_count,
    }

    if edited_action:
        updates["recommended_actions"] = (
            edited_action.model_dump() if hasattr(edited_action, "model_dump") else edited_action
        )

    return updates


def route_after_approval(state: SIFGraphState) -> str:
    """If human rejected report, skip action generation and route directly to store."""
    if state.get("step_count", 0) >= settings.MAX_GRAPH_STEPS:
        return "store"
    decision = state.get("approval_status", "")
    if decision == ApprovalStatus.REJECTED.value or decision == "Rejected":
        logger.info(f"Report {state.get('report_id')} Rejected. Skipping action agent and routing to store.")
        return "store"
    return "action"


def action_node(state: SIFGraphState) -> Dict[str, Any]:
    """Generates immediate containment and long-term controls via Hierarchy of Controls."""
    step_count = state.get("step_count", 0) + 1
    if step_count > settings.MAX_GRAPH_STEPS:
        return {
            "step_count": step_count,
            "errors": list(state.get("errors", [])) + ["Max step limit reached in action node."],
        }

    with AgentStepLogger("Graph", "action_node", logger):
        errors = list(state.get("errors", []))
        try:
            # If actions were already provided (e.g. through human Edit in approval), preserve them
            existing_actions = state.get("recommended_actions")
            if existing_actions and (
                existing_actions.get("immediate_actions") or existing_actions.get("summary")
            ):
                logger.info(f"Report {state.get('report_id')} already has actions defined. Preserving them.")
                return {"step_count": step_count}

            extracted = state.get("extracted_fields", {})
            report_text = extracted.get("cleaned_description") or state.get("raw_text", "")

            classification_data = state.get("classification", {})
            classification = SIFClassificationOutput(**classification_data)

            citations_raw = state.get("retrieved_citations", [])
            citations = [Citation(**c) for c in citations_raw] if citations_raw else []

            risk_score = state.get("risk_score", 0.0)
            risk_label_str = state.get("risk_label", "Medium")
            try:
                risk_label = RiskLevel(risk_label_str)
            except ValueError:
                risk_label = RiskLevel.MEDIUM

            dummy_breakdown = RiskFactorBreakdown(
                energy_severity_weight=1.0,
                control_failure_factor=1.0,
                recurrence_multiplier=1.0,
                confidence_factor=1.0,
                raw_score=risk_score,
                normalized_score=risk_score,
            )
            risk_obj = RiskScoreOutput(
                score=risk_score,
                label=risk_label,
                factors=dummy_breakdown,
                explanation=state.get("risk_explanation", ""),
            )

            actions = action_agent.generate_actions(
                report_text=report_text,
                classification=classification,
                risk=risk_obj,
                citations=citations,
            )

            return {
                "recommended_actions": actions.model_dump(),
                "step_count": step_count,
            }
        except Exception as e:
            logger.error(f"Error in action_node for {state.get('report_id')}: {e}")
            errors.append(f"Action generation error: {str(e)} - marked for manual review")
            fallback = {
                "immediate_actions": [
                    {
                        "action_type": "Immediate",
                        "title": "Stop Work & Manual Review",
                        "description": "Cease operation immediately until safety professional completes review.",
                        "hierarchy_level": "Administrative",
                        "suggested_owner": "Site Supervisor",
                        "priority": "Immediate",
                        "target_timeline_days": 1,
                    }
                ],
                "long_term_controls": [],
                "summary": "Manual safety action plan required.",
            }
            return {
                "recommended_actions": fallback,
                "step_count": step_count,
                "errors": errors,
            }


def store_node(state: SIFGraphState) -> Dict[str, Any]:
    """Persists final report, analysis result, and metadata into SQLite."""
    step_count = state.get("step_count", 0) + 1
    with AgentStepLogger("Graph", "store_node", logger):
        errors = list(state.get("errors", []))
        try:
            _save_state_to_db(state)
        except Exception as e:
            logger.error(f"Error saving to database in store_node for {state.get('report_id')}: {e}")
            errors.append(f"Store node database error: {str(e)}")

        return {
            "step_count": step_count,
            "errors": errors,
        }


# ==============================================================================
# Graph Builder & Compilation
# ==============================================================================
def create_sif_graph(checkpointer: Optional[SqliteSaver] = None):
    """Build and compile the SIF detection LangGraph workflow."""
    builder = StateGraph(SIFGraphState)

    # 1. Add all 7 nodes
    builder.add_node("intake", intake_node)
    builder.add_node("classifier", classifier_node)
    builder.add_node("pattern", pattern_node)
    builder.add_node("risk", risk_node)
    builder.add_node("approval", approval_node)
    builder.add_node("action", action_node)
    builder.add_node("store", store_node)

    # 2. Add edges and conditional routing
    builder.add_edge(START, "intake")
    builder.add_edge("intake", "classifier")

    # If not SIF precursor: store and end
    builder.add_conditional_edges(
        "classifier",
        route_after_classifier,
        {"pattern": "pattern", "store": "store"},
    )

    builder.add_edge("pattern", "risk")

    # If High or Critical: interrupt for human approval
    builder.add_conditional_edges(
        "risk",
        route_after_risk,
        {"approval": "approval", "action": "action"},
    )

    # If human rejected: skip action agent and store
    builder.add_conditional_edges(
        "approval",
        route_after_approval,
        {"action": "action", "store": "store"},
    )

    builder.add_edge("action", "store")
    builder.add_edge("store", END)

    cp = checkpointer if checkpointer is not None else get_checkpointer()
    return builder.compile(checkpointer=cp)


def get_graph(checkpointer: Optional[SqliteSaver] = None):
    """Get or create singleton graph instance."""
    global _global_graph
    if checkpointer is not None:
        return create_sif_graph(checkpointer=checkpointer)
    if _global_graph is None:
        _global_graph = create_sif_graph()
    return _global_graph


# ==============================================================================
# Public API Functions
# ==============================================================================
def run_report(
    report: Union[NearMissReportInput, Dict[str, Any]],
    graph_instance=None,
    checkpointer: Optional[SqliteSaver] = None,
) -> Dict[str, Any]:
    """Execute the SIF detection graph for an incident report until finished or paused.

    Args:
        report: NearMissReportInput model or dictionary with report_id, description, site, etc.
        graph_instance: Optional compiled graph override.
        checkpointer: Optional SQLite checkpointer override.

    Returns:
        Graph state dictionary. If paused for human approval, contains '__interrupt__'.
    """
    if isinstance(report, NearMissReportInput):
        report_id = report.report_id
        raw_text = report.description
        site = report.site
        date = report.date
        task = report.task
    elif isinstance(report, dict):
        report_id = report.get("report_id") or f"RPT-{uuid.uuid4().hex[:6].upper()}"
        raw_text = report.get("description") or report.get("raw_text", "")
        site = report.get("site", "")
        date = report.get("date", "")
        task = report.get("task", "")
    else:
        raise TypeError(f"Expected NearMissReportInput or dict, got {type(report)}")

    initial_state: SIFGraphState = {
        "report_id": report_id,
        "raw_text": raw_text,
        "site": site,
        "date": date,
        "task": task,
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
        "step_count": 0,
        "errors": [],
    }

    app_graph = graph_instance or get_graph(checkpointer=checkpointer)
    config = {"configurable": {"thread_id": report_id}}

    logger.info(f"Invoking SIF graph for report {report_id}...")
    result = app_graph.invoke(initial_state, config)
    return result


def resume_report(
    report_id: str,
    decision: str,
    notes: str = "",
    edited_action: Optional[Dict[str, Any]] = None,
    reviewer: str = "safety_officer",
    graph_instance=None,
    checkpointer: Optional[SqliteSaver] = None,
) -> Dict[str, Any]:
    """Resume a paused report at the human approval interrupt point.

    Args:
        report_id: Target report identifier (thread_id).
        decision: Human decision ('Approved', 'Rejected', or 'Edited').
        notes: Rationale or notes from safety reviewer.
        edited_action: Optional edited action plan if decision was 'Edited'.
        reviewer: Identifier of human reviewer.
        graph_instance: Optional compiled graph override.
        checkpointer: Optional checkpointer override.

    Returns:
        Updated graph state dictionary after completing subsequent nodes.
    """
    app_graph = graph_instance or get_graph(checkpointer=checkpointer)
    config = {"configurable": {"thread_id": report_id}}

    resume_payload = {
        "decision": decision,
        "notes": notes,
        "reviewer": reviewer,
        "edited_action": edited_action,
    }

    logger.info(f"Resuming SIF graph for report {report_id} with decision='{decision}' by '{reviewer}'...")
    result = app_graph.invoke(Command(resume=resume_payload), config)
    return result


def is_report_paused(report_id: str, graph_instance=None, checkpointer: Optional[SqliteSaver] = None) -> bool:
    """Check whether a report is currently paused awaiting human review."""
    app_graph = graph_instance or get_graph(checkpointer=checkpointer)
    config = {"configurable": {"thread_id": report_id}}
    state_snapshot = app_graph.get_state(config)
    return bool(state_snapshot.tasks and any(t.interrupts for t in state_snapshot.tasks))

