"""Action Agent.

Drafts structured corrective actions using Claude (or deterministic mock):
- Immediate containment actions to safeguard workers right now
- Long-term systemic control improvements using the NIOSH Hierarchy of Controls
  (Elimination, Substitution, Engineering, Administrative, PPE)
- Assigns suggested owners and priority levels.
"""

from __future__ import annotations

from typing import Optional, List, Dict, Any
from app.schemas import (
    CorrectiveActionsOutput,
    ActionItem,
    ControlHierarchy,
    PriorityLevel,
    SIFClassificationOutput,
    RiskScoreOutput,
    Citation,
)
from app.llm import llm_client, LLMClient
from app.logging_setup import get_logger, AgentStepLogger

logger = get_logger("agent.action")

ACTION_SYSTEM_PROMPT = """You are a Senior Industrial Safety Engineer and Hierarchy of Controls Specialist.

Your task is to draft actionable, rigorous corrective action plans following an incident analysis:
1. IMMEDIATE CONTAINMENT ACTIONS: Actions to make the site safe right now (e.g., stop work, isolate energy, erect physical danger barricades, remove damaged equipment).
2. LONG-TERM SYSTEMIC CONTROLS: Permanent hazard mitigations structured by the NIOSH Hierarchy of Controls:
   - Elimination: Physically remove the hazard (e.g., ground-level prefabrication).
   - Substitution: Replace the hazard (e.g., non-toxic solvent).
   - Engineering Controls: Isolate people from hazard (e.g., fixed guardrails, interlocks, physical barriers, remote breaker racking).
   - Administrative Controls: Change how people work (e.g., revised SOPs, mandatory permits, retraining).
   - PPE: Protect worker with personal gear (e.g., arc-rated suits, full-body harnesses).
3. Assign appropriate suggested owners (Site Supervisor, Safety Officer, Site Manager, Chief Engineer, Maintenance Lead) and realistic completion timelines.
"""


class ActionAgent:
    """Agent that formulates immediate containment and long-term corrective actions."""

    def __init__(self, client: Optional[LLMClient] = None):
        self.client = client or llm_client

    def generate_actions(
        self,
        report_text: str,
        classification: SIFClassificationOutput,
        risk: Optional[RiskScoreOutput] = None,
        citations: Optional[List[Citation]] = None,
    ) -> CorrectiveActionsOutput:
        """Formulate corrective action recommendations adhering to Hierarchy of Controls."""
        with AgentStepLogger("ActionAgent", "generate_actions", logger):
            citations_summary = ""
            if citations:
                citations_summary = "\n".join([f"- {c.source_file} Sec {c.section_id}: {c.title}" for c in citations])
            else:
                citations_summary = "None available"

            if risk:
                label_str = risk.label.value if hasattr(risk.label, "value") else str(risk.label)
                risk_desc = f"{risk.score:.1f}/100 ({label_str})"
            else:
                risk_desc = "Not calculated"

            prompt = f"""Formulate a corrective action plan for this incident:

INCIDENT DESCRIPTION:
\"\"\"{report_text}\"\"\"

SIF CLASSIFICATION:
- SIF Precursor: {classification.is_sif_precursor}
- Energy Hazard: {classification.energy_type}
- Failed Control: {classification.failed_control}
- Risk Assessment: {risk_desc}

APPLICABLE REGULATIONS / PROCEDURES:
{citations_summary}

Draft immediate containment actions and long-term controls following the Hierarchy of Controls."""

            try:
                # If in Mock mode and non-SIF, produce minor actions directly
                if self.client.mock_mode and not classification.is_sif_precursor:
                    return CorrectiveActionsOutput(
                        immediate_actions=[
                            ActionItem(
                                action_type="Immediate",
                                title="Local Area Cleanup and Housekeeping",
                                description="Clean up minor debris or liquid spill and restore clear walking pathway.",
                                hierarchy_level=ControlHierarchy.ADMINISTRATIVE,
                                suggested_owner="Area Supervisor",
                                priority=PriorityLevel.LOW,
                                target_timeline_days=1,
                            )
                        ],
                        long_term_controls=[
                            ActionItem(
                                action_type="Long-term",
                                title="Safety Briefing and Toolbox Reminder",
                                description="Remind personnel during daily toolbox meeting on routine housekeeping awareness.",
                                hierarchy_level=ControlHierarchy.ADMINISTRATIVE,
                                suggested_owner="Safety Officer",
                                priority=PriorityLevel.LOW,
                                target_timeline_days=7,
                            )
                        ],
                        summary="Minor non-energy event addressed through routine area housekeeping and employee briefing.",
                    )

                # Generate structured plan via LLMClient
                return self.client.generate_structured(
                    prompt=prompt,
                    response_model=CorrectiveActionsOutput,
                    system_prompt=ACTION_SYSTEM_PROMPT,
                    temperature=0.0,
                    max_retries=1,
                )

            except Exception as e:
                logger.error(f"Error in ActionAgent: {e}. Returning safe fallback actions.")
                return CorrectiveActionsOutput(
                    immediate_actions=[
                        ActionItem(
                            action_type="Immediate",
                            title="Stop Work Order and Hazard Verification",
                            description="Suspend affected operations immediately until certified safety inspection is completed.",
                            hierarchy_level=ControlHierarchy.ADMINISTRATIVE,
                            suggested_owner="Site Safety Officer",
                            priority=PriorityLevel.IMMEDIATE,
                            target_timeline_days=1,
                        )
                    ],
                    long_term_controls=[
                        ActionItem(
                            action_type="Long-term",
                            title="Engineering Barrier and Control Review",
                            description="Conduct comprehensive safety audit of primary engineered barriers and operating procedures.",
                            hierarchy_level=ControlHierarchy.ENGINEERING,
                            suggested_owner="Site Manager",
                            priority=PriorityLevel.HIGH,
                            target_timeline_days=14,
                        )
                    ],
                    summary="Emergency stop-work containment and comprehensive engineered barrier review.",
                )


# Global singleton
action_agent = ActionAgent()
# save test
