"""Pydantic v2 schemas and data models for SIF Precursor Detection System.

Defines schemas for intake extraction, classification, RAG citations,
pattern clustering, risk scoring, corrective actions, and graph state.
"""

from __future__ import annotations

from enum import Enum
from typing import List, Optional, Dict, Any
from typing_extensions import TypedDict
from pydantic import BaseModel, Field, field_validator, ConfigDict


# ==============================================================================
# Enumerations
# ==============================================================================
class EnergyType(str, Enum):
    """Energy categories responsible for potential Serious Injuries or Fatalities."""
    GRAVITY = "Gravity"
    ELECTRICAL = "Electrical"
    PRESSURE = "Pressure"
    MECHANICAL = "Mechanical"
    CHEMICAL = "Chemical"
    THERMAL = "Thermal"
    MOTION = "Motion"
    RADIATION = "Radiation"
    SOUND = "Sound"
    BIOLOGICAL = "Biological"
    NONE = "None"


class RiskLevel(str, Enum):
    """Calibrated risk level categories."""
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"
    CRITICAL = "Critical"


class ApprovalStatus(str, Enum):
    """Human-in-the-loop review statuses."""
    PENDING = "Pending"
    APPROVED = "Approved"
    REJECTED = "Rejected"
    EDITED = "Edited"
    NOT_REQUIRED = "Not Required"


class ControlHierarchy(str, Enum):
    """NIOSH Hierarchy of Controls."""
    ELIMINATION = "Elimination"
    SUBSTITUTION = "Substitution"
    ENGINEERING = "Engineering"
    ADMINISTRATIVE = "Administrative"
    PPE = "PPE"


class PriorityLevel(str, Enum):
    """Action priority rating."""
    IMMEDIATE = "Immediate"
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


# ==============================================================================
# Raw Input & Intake Schemas
# ==============================================================================
class NearMissReportInput(BaseModel):
    """Raw report input submitted by a user or bulk imported from CSV."""
    model_config = ConfigDict(extra="ignore")

    report_id: str = Field(description="Unique report identifier, e.g., RPT-001")
    site: str = Field(default="", description="Jobsite or plant location name")
    date: str = Field(default="", description="Date of the incident (YYYY-MM-DD or raw)")
    task: str = Field(default="", description="Task or operation being performed")
    description: str = Field(description="Narrative text describing the near miss")


class IntakeExtractionOutput(BaseModel):
    """Structured output produced by the Intake Agent."""
    model_config = ConfigDict(extra="ignore")

    site: str = Field(default="Unknown Site", description="Cleaned jobsite name")
    date: str = Field(default="Unknown Date", description="Extracted date of event")
    task: str = Field(default="Unspecified Task", description="Cleaned operation/task")
    people_involved: List[str] = Field(default_factory=list, description="Workers, roles, or contractors mentioned")
    equipment: List[str] = Field(default_factory=list, description="Tools, machinery, or structures involved")
    cleaned_description: str = Field(description="Standardized, de-noised incident narrative")
    missing_fields: List[str] = Field(default_factory=list, description="List of missing or ambiguous critical fields")


# ==============================================================================
# RAG Citation & Reference Schemas
# ==============================================================================
class Citation(BaseModel):
    """Retrieved OSHA standard or company SOP citation."""
    model_config = ConfigDict(extra="ignore")

    source_file: str = Field(description="Filename of the OSHA standard or SOP document")
    section_id: str = Field(description="Specific section ID, e.g., 1926.501(b)(1) or SOP-HSE-001 Sec 4.2")
    title: str = Field(description="Human-readable title of standard or procedure")
    snippet: str = Field(description="Relevant text excerpt from the document")
    relevance_score: float = Field(default=0.0, ge=0.0, le=1.0, description="Vector similarity relevance score")


# ==============================================================================
# SIF Classification Schemas
# ==============================================================================
class SIFClassificationOutput(BaseModel):
    """Structured classification output from the SIF Classifier Agent."""
    model_config = ConfigDict(extra="ignore", use_enum_values=True)

    is_sif_precursor: bool = Field(
        description="True if high-energy was present AND control failed or was absent."
    )
    energy_type: EnergyType = Field(
        description="Primary high-energy hazard involved in the event."
    )
    failed_control: str = Field(
        description="Specific safety barrier, interlock, PPE, or protocol that failed or was absent."
    )
    direct_control_present: bool = Field(
        description="Whether a direct control was present (even if it failed)."
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence score in the SIF determination from 0.0 to 1.0."
    )
    reasoning: str = Field(
        description="Brief concise rationale detailing energy presence and control status."
    )
    citations: List[Citation] = Field(
        default_factory=list,
        description="Retrieved OSHA or SOP citations supporting the failed control determination."
    )

    @field_validator("confidence", mode="before")
    @classmethod
    def clamp_confidence(cls, v: Any) -> float:
        """Clamp confidence float between 0.0 and 1.0."""
        try:
            val = float(v)
            return max(0.0, min(1.0, val))
        except (ValueError, TypeError):
            return 0.5


# ==============================================================================
# Pattern Detection Schemas
# ==============================================================================
class PatternFinding(BaseModel):
    """Pattern and recurrence findings from ChromaDB + SQL analysis."""
    model_config = ConfigDict(extra="ignore")

    pattern_detected: bool = Field(
        default=False,
        description="True if 2 or more related near misses occurred at the site within 30 days."
    )
    cluster_count: int = Field(
        default=0,
        description="Number of historically similar reports identified."
    )
    time_window_days: int = Field(
        default=30,
        description="Time window in days used for pattern analysis."
    )
    site: str = Field(default="", description="Site location where pattern was analyzed")
    matching_report_ids: List[str] = Field(
        default_factory=list,
        description="List of similar historical report IDs found in the cluster."
    )
    summary: str = Field(
        default="No historical pattern detected.",
        description="Short natural-language summary of repeating trends or hazards."
    )


# ==============================================================================
# Risk Scoring Schemas
# ==============================================================================
class RiskFactorBreakdown(BaseModel):
    """Transparent component breakdown of the deterministic risk calculation."""
    model_config = ConfigDict(extra="ignore")

    energy_severity_weight: float = Field(ge=0.0, le=1.0, description="Severity weight of the energy type")
    control_failure_factor: float = Field(ge=0.0, le=1.0, description="Factor based on control failure/absence")
    recurrence_multiplier: float = Field(ge=1.0, le=1.5, description="Multiplier for repeating site patterns")
    confidence_factor: float = Field(ge=0.5, le=1.0, description="Scaled factor (0.5 + 0.5 * confidence)")
    raw_score: float = Field(description="Product of factors before scaling")
    normalized_score: float = Field(ge=0.0, le=100.0, description="Risk score scaled to 0-100")


class RiskScoreOutput(BaseModel):
    """Deterministic, explainable risk assessment output."""
    model_config = ConfigDict(extra="ignore", use_enum_values=True)

    score: float = Field(ge=0.0, le=100.0, description="Overall risk score between 0 and 100")
    label: RiskLevel = Field(description="Categorical risk rating: Low, Medium, High, or Critical")
    factors: RiskFactorBreakdown = Field(description="Itemized factor breakdown")
    explanation: str = Field(description="Human-readable explanation of factor contributions")


# ==============================================================================
# Corrective Actions Schemas
# ==============================================================================
class ActionItem(BaseModel):
    """A specific corrective action following the Hierarchy of Controls."""
    model_config = ConfigDict(extra="ignore", use_enum_values=True)

    action_type: str = Field(description="'Immediate' containment or 'Long-term' systemic fix")
    title: str = Field(description="Concise action heading")
    description: str = Field(description="Detailed operational step to execute")
    hierarchy_level: ControlHierarchy = Field(
        description="Level within Hierarchy of Controls (Elimination, Substitution, Engineering, Admin, PPE)"
    )
    suggested_owner: str = Field(
        description="Suggested role responsible: Site Supervisor, Safety Officer, Site Manager, Maintenance"
    )
    priority: PriorityLevel = Field(description="Urgency of implementation")
    target_timeline_days: int = Field(default=7, description="Recommended completion days")


class CorrectiveActionsOutput(BaseModel):
    """Recommended actions drafted by the Action Agent."""
    model_config = ConfigDict(extra="ignore")

    immediate_actions: List[ActionItem] = Field(
        default_factory=list,
        description="Immediate actions to make the site safe right now."
    )
    long_term_controls: List[ActionItem] = Field(
        default_factory=list,
        description="Systemic and engineering controls to prevent recurrence."
    )
    summary: str = Field(
        default="",
        description="Brief executive summary of recommended action plan."
    )


# ==============================================================================
# Human-in-the-Loop & Audit Schemas
# ==============================================================================
class ApprovalRecord(BaseModel):
    """Audit log entry for human-in-the-loop approval decisions."""
    model_config = ConfigDict(extra="ignore", use_enum_values=True)

    id: Optional[int] = Field(default=None, description="Primary key id")
    report_id: str = Field(description="Target report identifier")
    reviewer: str = Field(description="Name or email of safety professional reviewer")
    decision: ApprovalStatus = Field(description="Approve, Reject, or Edit")
    notes: str = Field(default="", description="Reviewer feedback or rationale")
    timestamp: str = Field(description="ISO 8601 timestamp of review")
    modified_actions: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Edited corrective actions if decision was EDITED"
    )


# ==============================================================================
# Shared LangGraph State
# ==============================================================================
class SIFGraphState(TypedDict, total=False):
    """Shared state passed between LangGraph nodes."""
    report_id: str
    raw_text: str
    site: str
    date: str
    task: str
    extracted_fields: Dict[str, Any]
    missing_fields: List[str]
    classification: Dict[str, Any]
    retrieved_citations: List[Dict[str, Any]]
    pattern_findings: Dict[str, Any]
    risk_score: float
    risk_label: str
    risk_explanation: str
    recommended_actions: Dict[str, Any]
    needs_approval: bool
    approval_status: str
    approver_notes: str
    step_count: int
    errors: List[str]

