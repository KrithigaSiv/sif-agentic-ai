"""Risk Scoring Agent.

Calculates a deterministic, explainable risk score (0-100) using the formula:
    score = energy_severity_weight * control_failure_factor * recurrence_multiplier
            * (0.5 + 0.5 * confidence), normalized to 0-100.
Generates an itemized factor breakdown and human-readable explanation.
"""

from __future__ import annotations

from typing import Optional
from app.config import (
    settings,
    APPROVAL_REQUIRED_THRESHOLD,
    CONTROL_FAILURE_FACTORS,
)
from app.schemas import (
    RiskScoreOutput,
    RiskFactorBreakdown,
    RiskLevel,
    SIFClassificationOutput,
    PatternFinding,
)
from app.logging_setup import get_logger, AgentStepLogger

logger = get_logger("agent.risk")


class RiskScoringAgent:
    """Deterministic, explainable risk assessment agent."""

    def calculate_risk(
        self,
        classification: SIFClassificationOutput,
        pattern: Optional[PatternFinding] = None,
    ) -> RiskScoreOutput:
        """Calculate deterministic risk score from energy, control, recurrence, and confidence."""
        with AgentStepLogger("RiskScoringAgent", "calculate_risk", logger):
            # 1. Energy Severity Weight (0.10 to 1.00)
            energy_str = (
                classification.energy_type.value
                if hasattr(classification.energy_type, "value")
                else str(classification.energy_type)
            )
            energy_weight = settings.get_energy_weight(energy_str)

            # 2. Control Failure Factor (0.15 to 1.00)
            control_factor = settings.get_control_factor(
                direct_control_present=classification.direct_control_present,
                failed_control=classification.failed_control,
            )

            # 3. Recurrence Multiplier (1.00 to 1.50)
            repeat_count = pattern.cluster_count if pattern else 0
            recurrence_mult = settings.calculate_recurrence_multiplier(repeat_count)

            # 4. Confidence Scaling Factor (0.50 to 1.00)
            conf = max(0.0, min(1.0, float(classification.confidence)))
            confidence_factor = 0.5 + (0.5 * conf)

            # 5. Raw Score & Normalization
            # Max possible raw score = 1.0 (energy) * 1.0 (control) * 1.5 (recurrence) * 1.0 (conf) = 1.50
            raw_score = energy_weight * control_factor * recurrence_mult * confidence_factor
            max_raw = 1.50
            normalized = round(min(100.0, max(0.0, (raw_score / max_raw) * 100.0)), 1)

            # If not a SIF precursor, clamp to Low (<25)
            if not classification.is_sif_precursor:
                normalized = min(normalized, 18.0)

            # 6. Categorical Risk Level
            label_str = settings.get_risk_label(normalized)
            risk_label = RiskLevel(label_str)

            # 7. Itemized Mathematical Explanation
            control_status_desc = "Absent (1.00)" if not classification.direct_control_present else f"Failed/Compromised ({control_factor:.2f})"
            if control_factor == CONTROL_FAILURE_FACTORS["effective"]:
                control_status_desc = "Functioned/Mitigated (0.15)"

            explanation = (
                f"Deterministic Risk Score: {normalized:.1f}/100 [{risk_label.value}]\n"
                f"• Energy Hazard: {energy_str} (Severity Weight: {energy_weight:.2f})\n"
                f"• Control Status: {control_status_desc} - '{classification.failed_control}'\n"
                f"• Recurrence Multiplier: {recurrence_mult:.2f}x ({repeat_count} related historical events detected)\n"
                f"• Classifier Confidence: {conf * 100:.1f}% (Scaling Factor: {confidence_factor:.2f})\n"
                f"• Formula: ({energy_weight:.2f} × {control_factor:.2f} × {recurrence_mult:.2f} × {confidence_factor:.2f}) / 1.50 × 100 = {normalized:.1f}%\n"
            )

            if normalized >= APPROVAL_REQUIRED_THRESHOLD:
                explanation += f"• MANDATORY ACTION: Score >= {APPROVAL_REQUIRED_THRESHOLD:.0f} triggers Human-in-the-Loop review and approval."
            else:
                explanation += "• Standard notification: Risk score within operational tolerance."

            breakdown = RiskFactorBreakdown(
                energy_severity_weight=energy_weight,
                control_failure_factor=control_factor,
                recurrence_multiplier=recurrence_mult,
                confidence_factor=confidence_factor,
                raw_score=round(raw_score, 4),
                normalized_score=normalized,
            )

            logger.info(f"Risk calculation completed: score={normalized}, label={risk_label.value}")
            return RiskScoreOutput(
                score=normalized,
                label=risk_label,
                factors=breakdown,
                explanation=explanation,
            )


# Global singleton
risk_agent = RiskScoringAgent()

