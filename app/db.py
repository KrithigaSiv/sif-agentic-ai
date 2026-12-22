"""Database module for SIF Precursor Detection System using SQLAlchemy and SQLite.

Manages schemas, persistent storage, and querying for:
- Near-miss incident reports
- Agent analysis results
- Human-in-the-loop approval audit logs
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Dict, Any

from sqlalchemy import (
    create_engine,
    Column,
    Integer,
    String,
    Float,
    Boolean,
    Text,
    DateTime,
    desc,
)
from sqlalchemy.orm import declarative_base, sessionmaker, scoped_session

from app.config import settings
from app.logging_setup import get_logger

logger = get_logger("app.db")

Base = declarative_base()


# ==============================================================================
# SQLAlchemy Models
# ==============================================================================
class ReportModel(Base):
    """Raw and structured intake reports."""
    __tablename__ = "reports"

    id = Column(Integer, primary_key=True, autoincrement=True)
    report_id = Column(String(64), unique=True, index=True, nullable=False)
    site = Column(String(128), default="Unknown Site", index=True)
    date = Column(String(64), default="Unknown Date", index=True)
    task = Column(String(256), default="Unspecified Task")
    description = Column(Text, nullable=False)
    raw_text = Column(Text, default="")
    missing_fields_json = Column(Text, default="[]")
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class AnalysisResultModel(Base):
    """Full pipeline analysis results per report."""
    __tablename__ = "analysis_results"

    id = Column(Integer, primary_key=True, autoincrement=True)
    report_id = Column(String(64), unique=True, index=True, nullable=False)
    is_sif_precursor = Column(Boolean, nullable=False, default=False)
    energy_type = Column(String(64), default="None", index=True)
    failed_control = Column(Text, default="")
    direct_control_present = Column(Boolean, default=False)
    confidence = Column(Float, default=0.0)
    reasoning = Column(Text, default="")
    citations_json = Column(Text, default="[]")

    # Pattern Detection
    pattern_detected = Column(Boolean, default=False)
    cluster_count = Column(Integer, default=0)
    matching_report_ids_json = Column(Text, default="[]")
    pattern_summary = Column(Text, default="")

    # Risk Scoring
    risk_score = Column(Float, default=0.0)
    risk_label = Column(String(32), default="Low", index=True)
    risk_explanation = Column(Text, default="")

    # Corrective Actions
    recommended_actions_json = Column(Text, default="{}")

    # Human-in-the-Loop Status
    needs_approval = Column(Boolean, default=False, index=True)
    approval_status = Column(String(32), default="Not Required", index=True)
    approver_notes = Column(Text, default="")

    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))


class ApprovalAuditModel(Base):
    """Immutable audit log of all human-in-the-loop decisions."""
    __tablename__ = "approval_audit_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    report_id = Column(String(64), index=True, nullable=False)
    reviewer = Column(String(128), nullable=False)
    decision = Column(String(32), nullable=False)  # Approved, Rejected, Edited
    notes = Column(Text, default="")
    timestamp = Column(String(64), nullable=False)
    modified_actions_json = Column(Text, nullable=True)


# ==============================================================================
# Database Engine & Session Management
# ==============================================================================
_engine = None
_session_factory = None


def get_engine():
    """Get or initialize the SQLAlchemy engine."""
    global _engine
    if _engine is None:
        db_path = Path(settings.SQLITE_DB_PATH)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        sqlite_url = f"sqlite:///{db_path}"
        _engine = create_engine(sqlite_url, connect_args={"check_same_thread": False})
        logger.info(f"Connected to SQLite database at: {db_path}")
    return _engine


def get_session():
    """Get a new scoped thread-safe database session."""
    global _session_factory
    if _session_factory is None:
        engine = get_engine()
        _session_factory = scoped_session(sessionmaker(autocommit=False, autoflush=False, bind=engine))
    return _session_factory()


def init_db() -> None:
    """Create all tables if they do not exist."""
    engine = get_engine()
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables initialized successfully.")


def reset_db() -> None:
    """Drop and recreate all database tables."""
    engine = get_engine()
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables dropped and re-initialized.")


# ==============================================================================
# CRUD Helper Functions
# ==============================================================================
def save_report(
    report_id: str,
    site: str,
    date: str,
    task: str,
    description: str,
    raw_text: str = "",
    missing_fields: Optional[List[str]] = None,
) -> ReportModel:
    """Insert or update a report."""
    session = get_session()
    try:
        report = session.query(ReportModel).filter_by(report_id=report_id).first()
        if not report:
            report = ReportModel(report_id=report_id)
            session.add(report)

        report.site = site or "Unknown Site"
        report.date = date or "Unknown Date"
        report.task = task or "Unspecified Task"
        report.description = description
        report.raw_text = raw_text or description
        report.missing_fields_json = json.dumps(missing_fields or [])

        session.commit()
        session.refresh(report)
        return report
    except Exception as e:
        session.rollback()
        logger.error(f"Error saving report {report_id}: {e}")
        raise
    finally:
        session.close()


def get_report(report_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve report by ID."""
    session = get_session()
    try:
        r = session.query(ReportModel).filter_by(report_id=report_id).first()
        if not r:
            return None
        return {
            "report_id": r.report_id,
            "site": r.site,
            "date": r.date,
            "task": r.task,
            "description": r.description,
            "raw_text": r.raw_text,
            "missing_fields": json.loads(r.missing_fields_json or "[]"),
            "created_at": r.created_at.isoformat() if r.created_at else "",
        }
    finally:
        session.close()


def get_all_reports() -> List[Dict[str, Any]]:
    """Retrieve all reports ordered by creation date."""
    session = get_session()
    try:
        rows = session.query(ReportModel).order_by(ReportModel.id.asc()).all()
        return [
            {
                "report_id": r.report_id,
                "site": r.site,
                "date": r.date,
                "task": r.task,
                "description": r.description,
                "missing_fields": json.loads(r.missing_fields_json or "[]"),
            }
            for r in rows
        ]
    finally:
        session.close()


def save_analysis_result(data: Dict[str, Any]) -> AnalysisResultModel:
    """Insert or update an analysis result."""
    session = get_session()
    try:
        report_id = data["report_id"]
        res = session.query(AnalysisResultModel).filter_by(report_id=report_id).first()
        if not res:
            res = AnalysisResultModel(report_id=report_id)
            session.add(res)

        res.is_sif_precursor = bool(data.get("is_sif_precursor", False))
        res.energy_type = str(data.get("energy_type", "None"))
        res.failed_control = str(data.get("failed_control", ""))
        res.direct_control_present = bool(data.get("direct_control_present", False))
        res.confidence = float(data.get("confidence", 0.0))
        res.reasoning = str(data.get("reasoning", ""))
        res.citations_json = json.dumps(data.get("citations", []))

        # Patterns
        res.pattern_detected = bool(data.get("pattern_detected", False))
        res.cluster_count = int(data.get("cluster_count", 0))
        res.matching_report_ids_json = json.dumps(data.get("matching_report_ids", []))
        res.pattern_summary = str(data.get("pattern_summary", ""))

        # Risk
        res.risk_score = float(data.get("risk_score", 0.0))
        res.risk_label = str(data.get("risk_label", "Low"))
        res.risk_explanation = str(data.get("risk_explanation", ""))

        # Actions
        res.recommended_actions_json = json.dumps(data.get("recommended_actions", {}))

        # Human-in-the-loop
        res.needs_approval = bool(data.get("needs_approval", False))
        res.approval_status = str(data.get("approval_status", "Not Required"))
        res.approver_notes = str(data.get("approver_notes", ""))

        session.commit()
        session.refresh(res)
        return res
    except Exception as e:
        session.rollback()
        logger.error(f"Error saving analysis result for {data.get('report_id')}: {e}")
        raise
    finally:
        session.close()


def get_analysis_result(report_id: str) -> Optional[Dict[str, Any]]:
    """Get analysis result by report ID."""
    session = get_session()
    try:
        r = session.query(AnalysisResultModel).filter_by(report_id=report_id).first()
        if not r:
            return None
        return {
            "report_id": r.report_id,
            "is_sif_precursor": r.is_sif_precursor,
            "energy_type": r.energy_type,
            "failed_control": r.failed_control,
            "direct_control_present": r.direct_control_present,
            "confidence": r.confidence,
            "reasoning": r.reasoning,
            "citations": json.loads(r.citations_json or "[]"),
            "pattern_detected": r.pattern_detected,
            "cluster_count": r.cluster_count,
            "matching_report_ids": json.loads(r.matching_report_ids_json or "[]"),
            "pattern_summary": r.pattern_summary,
            "risk_score": r.risk_score,
            "risk_label": r.risk_label,
            "risk_explanation": r.risk_explanation,
            "recommended_actions": json.loads(r.recommended_actions_json or "{}"),
            "needs_approval": r.needs_approval,
            "approval_status": r.approval_status,
            "approver_notes": r.approver_notes,
            "updated_at": r.updated_at.isoformat() if r.updated_at else "",
        }
    finally:
        session.close()


def get_all_results() -> List[Dict[str, Any]]:
    """Get all analysis results ordered by updated_at descending."""
    session = get_session()
    try:
        rows = session.query(AnalysisResultModel).order_by(AnalysisResultModel.id.desc()).all()
        results = []
        for r in rows:
            results.append({
                "report_id": r.report_id,
                "is_sif_precursor": r.is_sif_precursor,
                "energy_type": r.energy_type,
                "failed_control": r.failed_control,
                "confidence": r.confidence,
                "risk_score": r.risk_score,
                "risk_label": r.risk_label,
                "needs_approval": r.needs_approval,
                "approval_status": r.approval_status,
                "cluster_count": r.cluster_count,
            })
        return results
    finally:
        session.close()


def get_pending_approvals() -> List[Dict[str, Any]]:
    """Retrieve all reports awaiting human approval."""
    session = get_session()
    try:
        query = (
            session.query(AnalysisResultModel, ReportModel)
            .outerjoin(ReportModel, AnalysisResultModel.report_id == ReportModel.report_id)
            .filter(
                AnalysisResultModel.needs_approval == True,
                AnalysisResultModel.approval_status == "Pending",
            )
            .order_by(AnalysisResultModel.risk_score.desc())
        )
        items = []
        for res, rep in query.all():
            items.append({
                "report_id": res.report_id,
                "site": rep.site if rep else "Unknown Site",
                "date": rep.date if rep else "Unknown Date",
                "task": rep.task if rep else "Unspecified Task",
                "description": rep.description if rep else "",
                "energy_type": res.energy_type,
                "failed_control": res.failed_control,
                "direct_control_present": res.direct_control_present,
                "confidence": res.confidence,
                "reasoning": res.reasoning,
                "citations": json.loads(res.citations_json or "[]"),
                "pattern_summary": res.pattern_summary,
                "cluster_count": res.cluster_count,
                "risk_score": res.risk_score,
                "risk_label": res.risk_label,
                "risk_explanation": res.risk_explanation,
                "recommended_actions": json.loads(res.recommended_actions_json or "{}"),
                "needs_approval": res.needs_approval,
                "approval_status": res.approval_status,
                "approver_notes": res.approver_notes,
                "updated_at": res.updated_at.isoformat() if res.updated_at else "",
            })
        return items
    finally:
        session.close()


def get_full_history() -> List[Dict[str, Any]]:
    """Retrieve joined history of all reports with their analysis status."""
    session = get_session()
    try:
        query = (
            session.query(ReportModel, AnalysisResultModel)
            .outerjoin(AnalysisResultModel, ReportModel.report_id == AnalysisResultModel.report_id)
            .order_by(ReportModel.id.desc())
        )
        rows = []
        for rep, res in query.all():
            row = {
                "report_id": rep.report_id,
                "site": rep.site,
                "date": rep.date,
                "task": rep.task,
                "description": rep.description,
                "missing_fields": json.loads(rep.missing_fields_json or "[]"),
                "is_sif_precursor": res.is_sif_precursor if res else False,
                "energy_type": res.energy_type if res else "None",
                "failed_control": res.failed_control if res else "",
                "confidence": res.confidence if res else 0.0,
                "risk_score": res.risk_score if res else 0.0,
                "risk_label": res.risk_label if res else "Low",
                "needs_approval": res.needs_approval if res else False,
                "approval_status": res.approval_status if res else "Not Analyzed",
                "cluster_count": res.cluster_count if res else 0,
                "updated_at": res.updated_at.isoformat() if res and res.updated_at else "",
            }
            rows.append(row)
        return rows
    finally:
        session.close()


def record_approval(
    report_id: str,
    reviewer: str,
    decision: str,
    notes: str = "",
    modified_actions: Optional[Dict[str, Any]] = None,
) -> ApprovalAuditModel:
    """Record a human-in-the-loop review decision in audit log and update status."""
    session = get_session()
    try:
        now_iso = datetime.now(timezone.utc).isoformat()
        audit = ApprovalAuditModel(
            report_id=report_id,
            reviewer=reviewer,
            decision=decision,
            notes=notes,
            timestamp=now_iso,
            modified_actions_json=json.dumps(modified_actions) if modified_actions else None,
        )
        session.add(audit)

        # Update AnalysisResultModel approval status
        result = session.query(AnalysisResultModel).filter_by(report_id=report_id).first()
        if result:
            result.approval_status = decision
            result.approver_notes = notes
            if modified_actions:
                result.recommended_actions_json = json.dumps(modified_actions)

        session.commit()
        session.refresh(audit)
        logger.info(f"Recorded approval for {report_id}: {decision} by {reviewer}")
        return audit
    except Exception as e:
        session.rollback()
        logger.error(f"Error recording approval for {report_id}: {e}")
        raise
    finally:
        session.close()


def get_approval_history(report_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Retrieve audit history, optionally filtered by report_id."""
    session = get_session()
    try:
        query = session.query(ApprovalAuditModel)
        if report_id:
            query = query.filter_by(report_id=report_id)
        rows = query.order_by(ApprovalAuditModel.id.desc()).all()
        return [
            {
                "id": r.id,
                "report_id": r.report_id,
                "reviewer": r.reviewer,
                "decision": r.decision,
                "notes": r.notes,
                "timestamp": r.timestamp,
                "modified_actions": json.loads(r.modified_actions_json) if r.modified_actions_json else None,
            }
            for r in rows
        ]
    finally:
        session.close()


def query_past_reports_by_site(site: str, exclude_report_id: str = "") -> List[Dict[str, Any]]:
    """Query historical reports for a given site (case-insensitive substring match)."""
    if not site or site.strip().lower() in ("unknown site", ""):
        return []

    session = get_session()
    try:
        clean_site = site.strip()
        query = session.query(ReportModel).filter(ReportModel.site.ilike(f"%{clean_site}%"))
        if exclude_report_id:
            query = query.filter(ReportModel.report_id != exclude_report_id)
        rows = query.order_by(ReportModel.id.asc()).all()
        return [
            {
                "report_id": r.report_id,
                "site": r.site,
                "date": r.date,
                "task": r.task,
                "description": r.description,
            }
            for r in rows
        ]
    finally:
        session.close()


# Automatically initialize tables on import
init_db()

