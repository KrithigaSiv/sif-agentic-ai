"""Intake Agent.

Processes raw or messy near-miss reports, cleans the narrative text,
and extracts structured metadata (site, date, task, people, equipment).
Identifies missing or ambiguous fields without crashing.
"""

from __future__ import annotations

import re
from typing import Optional, List, Dict, Any
from app.schemas import IntakeExtractionOutput, NearMissReportInput
from app.llm import llm_client, LLMClient
from app.logging_setup import get_logger, AgentStepLogger

logger = get_logger("agent.intake")

INTAKE_SYSTEM_PROMPT = """You are an Industrial Safety Intake Specialist.
Your task is to take raw, messy, or informal near-miss incident submissions and extract structured metadata:
1. Extract the site/plant name, incident date, task or activity being performed, people/roles involved, and machinery/equipment mentioned.
2. If any critical field (site, date, task) is missing, empty, or ambiguous, flag it explicitly in the `missing_fields` list.
3. Clean and standardize the narrative into a professional, concise `cleaned_description` without altering facts.
4. Do not invent details not present in the original report.
"""


class IntakeAgent:
    """Agent that ingests and standardizes messy near-miss text."""

    def __init__(self, client: Optional[LLMClient] = None):
        self.client = client or llm_client

    def process(
        self,
        raw_text: str,
        site: str = "",
        date: str = "",
        task: str = "",
        report_id: str = "",
    ) -> IntakeExtractionOutput:
        """Extract structured fields and clean incident narrative."""
        with AgentStepLogger("IntakeAgent", "process_intake", logger):
            # Check for obvious missing fields directly
            detected_missing: List[str] = []
            if not site or site.strip().lower() in ("unknown", "unknown site", ""):
                detected_missing.append("site")
            if not date or date.strip().lower() in ("unknown", "unknown date", ""):
                detected_missing.append("date")
            if not task or task.strip().lower() in ("unknown", "unspecified task", ""):
                detected_missing.append("task")

            prompt = f"""Process this incident submission into structured fields:

SUBMITTED SITE: {site}
SUBMITTED DATE: {date}
SUBMITTED TASK: {task}
REPORT TEXT:
\"\"\"{raw_text}\"\"\"

Extract site, date, task, people_involved, equipment, cleaned_description, and list missing_fields."""

            try:
                extracted = self.client.generate_structured(
                    prompt=prompt,
                    response_model=IntakeExtractionOutput,
                    system_prompt=INTAKE_SYSTEM_PROMPT,
                    temperature=0.0,
                    max_retries=1,
                )

                # Ensure detected missing fields from header are preserved
                merged_missing = sorted(list(set(extracted.missing_fields + detected_missing)))
                extracted.missing_fields = merged_missing

                # Normalize fallback defaults if empty
                if not extracted.site or extracted.site == "Unknown Site":
                    extracted.site = site or "Unknown Site"
                if not extracted.date or extracted.date == "Unknown Date":
                    extracted.date = date or "Unknown Date"
                if not extracted.task or extracted.task == "Unspecified Task":
                    extracted.task = task or "Unspecified Task"

                return extracted

            except Exception as e:
                logger.error(f"Error in IntakeAgent: {e}. Returning safe fallback.")
                return IntakeExtractionOutput(
                    site=site or "Unknown Site",
                    date=date or "Unknown Date",
                    task=task or "Unspecified Task",
                    people_involved=[],
                    equipment=[],
                    cleaned_description=raw_text.strip(),
                    missing_fields=detected_missing,
                )


# Global singleton
intake_agent = IntakeAgent()

