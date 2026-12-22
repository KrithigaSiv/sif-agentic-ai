"""SIF Classifier Agent.

Evaluates near-miss incident reports using an energy-based safety paradigm:
A Serious Injury or Fatality (SIF) precursor occurs when high-energy is present
AND a direct barrier/control failed or was absent.
Uses Claude with structured Pydantic output, 6 diverse few-shot examples,
and error handling.
"""

from __future__ import annotations

from typing import Optional, List, Dict, Any
from app.config import settings
from app.schemas import SIFClassificationOutput, Citation, EnergyType
from app.llm import llm_client, LLMClient
from app.rag.retriever import safety_retriever, SafetyStandardRetriever
from app.logging_setup import get_logger, AgentStepLogger

logger = get_logger("agent.classifier")

# ==============================================================================
# System Prompt & Few-Shot Examples (6 diverse examples including negatives)
# ==============================================================================
SYSTEM_PROMPT = """You are a Senior Industrial Safety Engineer and SIF (Serious Injury or Fatality) Precursor Specialist.

Your task is to analyze near-miss reports using the ENERGY-BASED SAFETY PARADIGM:
1. SIF Precursors are determined by potential consequence, NOT actual outcome. Do NOT ask "Was anyone hurt?" Ask: "Was high energy present, AND was the barrier/control that should have protected the worker absent, defeated, or failed?"
2. High-energy categories include:
   - GRAVITY: Elevated falls (>6 ft), suspended heavy loads, excavations (>5 ft).
   - ELECTRICAL: High voltage (>50V), energized busbars, arc flash, overhead power lines.
   - PRESSURE: Stored hydraulic, pneumatic, steam, or gas lines (>100 PSI or whipping lines).
   - MECHANICAL: Unguarded rotating shafts, pinch points, shearing blades, conveyor pulleys.
   - CHEMICAL: Toxic vapors, strong acids/bases, asphyxiants, flammable gases.
   - THERMAL: Molten metal, open explosions, flash fires, superheated steam.
   - MOTION: Heavy mobile equipment (forklifts, haul trucks) in pedestrian spaces.
   - RADIATION: Unshielded industrial radiography isotopes, ionizing radiation.
   - BIOLOGICAL: High-consequence pathogens, pressurized untreated wastewater.
   - SOUND: Impulse acoustic shock (>140 dBA).
   - NONE: Minor events lacking high energy (office slips on level floor, staple scratch, dropped paper).
3. Always identify the specific failed control (e.g., tie-off unclipped, interlock defeated, fire watch missing).
4. Output strictly structured data matching the schema.
"""

FEW_SHOT_EXAMPLES = """
--- FEW-SHOT EXAMPLES ---

[Example 1: Positive SIF - Gravity]
Report: "Ironworker walking on 6-inch steel beam at elevation 28 ft unclipped both lanyards to walk around column. Stumbled slightly when wind gust hit, regained balance on flange. No static lifeline installed."
Output:
{
  "is_sif_precursor": true,
  "energy_type": "Gravity",
  "failed_control": "100% tie-off harness lanyard unclipped; static lifeline absent",
  "direct_control_present": false,
  "confidence": 0.95,
  "reasoning": "High-energy gravity hazard at 28ft height where primary fall arrest control was disconnected."
}

[Example 2: Positive SIF - Electrical]
Report: "Electrician was racking in 480V 800A circuit breaker when internal bus alignment jammed. Electrician forced racking handle without arc flash face shield or 40-cal suit. Loud flash spark occurred, tripping upstream breaker."
Output:
{
  "is_sif_precursor": true,
  "energy_type": "Electrical",
  "failed_control": "NFPA 70E Arc flash PPE not donned; mechanical racking interlock forced",
  "direct_control_present": false,
  "confidence": 0.96,
  "reasoning": "High-energy electrical arc flash hazard where personal arc-rated barrier was absent and interlock was forced."
}

[Example 3: Positive SIF - Mechanical]
Report: "Worker reached arm through safety cage mesh past removed interlock guard to pull stuck shipping carton from rotating conveyor head pulley. Loose sleeve caught in drive nip roller; worker hit e-stop with knee just in time."
Output:
{
  "is_sif_precursor": true,
  "energy_type": "Mechanical",
  "failed_control": "Fixed mechanical interlock guard removed/bypassed during operation",
  "direct_control_present": true,
  "confidence": 0.95,
  "reasoning": "Rotating mechanical drive nip point capable of amputation or death where physical interlock barrier was defeated."
}

[Example 4: Negative Non-SIF - Housekeeping / Low Energy]
Report: "Auditor slipped on small puddle of water from air conditioner condensation in aisle 4. Caught balance on shelf rack, no fall, no injury."
Output:
{
  "is_sif_precursor": false,
  "energy_type": "None",
  "failed_control": "None",
  "direct_control_present": true,
  "confidence": 0.92,
  "reasoning": "Level surface slip with negligible potential energy; no high energy source involved."
}

[Example 5: Negative Non-SIF - Minor First Aid]
Report: "Field engineer grazed thumb on staple while opening cardboard blueprint package, slight scratch on thumb, applied band-aid."
Output:
{
  "is_sif_precursor": false,
  "energy_type": "None",
  "failed_control": "None",
  "direct_control_present": true,
  "confidence": 0.95,
  "reasoning": "Standard low-consequence package handling event lacking any high energy mechanism."
}

[Example 6: Positive SIF - Chemical / Pressure]
Report: "Pipefitter loosened 4-bolt flange on 2-inch sulfuric acid transfer line. Line had not been depressurized or drained; 60 PSI acid mixture sprayed across pipe corridor hitting face shield and wall. No block-and-bleed verified."
Output:
{
  "is_sif_precursor": true,
  "energy_type": "Chemical",
  "failed_control": "Depressurization and zero-energy line drain verification absent",
  "direct_control_present": false,
  "confidence": 0.95,
  "reasoning": "Pressurized corrosive chemical release capable of severe chemical burns or blindness where zero energy verification failed."
}
------------------------
"""


class SIFClassifierAgent:
    """Agent that classifies near-miss reports into SIF precursors or non-SIFs."""

    def __init__(
        self,
        client: Optional[LLMClient] = None,
        retriever: Optional[SafetyStandardRetriever] = None,
    ):
        self.client = client or llm_client
        self.retriever = retriever or safety_retriever

    def classify(
        self,
        report_text: str,
        site: str = "",
        task: str = "",
        retriever_citations: Optional[List[Citation]] = None,
    ) -> SIFClassificationOutput:
        """Classify a near-miss report into SIF precursor status and energy type."""
        with AgentStepLogger("SIFClassifierAgent", "classify_report", logger):
            user_prompt = f"""{FEW_SHOT_EXAMPLES}

Analyze this near-miss report and determine if it is a SIF Precursor:

SITE: {site if site else "Not specified"}
TASK: {task if task else "Not specified"}
INCIDENT REPORT:
\"\"\"{report_text}\"\"\"

Provide your structured energy-based safety assessment."""

            try:
                result = self.client.generate_structured(
                    prompt=user_prompt,
                    response_model=SIFClassificationOutput,
                    system_prompt=SYSTEM_PROMPT,
                    temperature=0.0,
                    max_retries=1,
                )

                # If caller provided explicit citations, attach them
                if retriever_citations is not None:
                    result.citations = retriever_citations
                # Otherwise, retrieve citations if SIF precursor was identified
                elif result.is_sif_precursor:
                    energy_str = (
                        result.energy_type.value
                        if hasattr(result.energy_type, "value")
                        else str(result.energy_type)
                    )
                    query = f"{report_text} {result.failed_control}"
                    citations = self.retriever.retrieve(
                        query=query,
                        k=settings.RETRIEVAL_TOP_K,
                        energy_type=energy_str,
                    )
                    result.citations = citations
                else:
                    result.citations = []

                return result

            except Exception as e:
                logger.error(f"Error in SIFClassifierAgent: {e}. Returning safe fallback.")
                # Safe conservative fallback if classification fails completely
                return SIFClassificationOutput(
                    is_sif_precursor=True,
                    energy_type=EnergyType.GRAVITY,
                    failed_control="Requires manual review - classification error",
                    direct_control_present=False,
                    confidence=0.50,
                    reasoning=f"Automatic classification error ({e}); marked for manual safety review.",
                    citations=[],
                )


# Singleton instance
classifier_agent = SIFClassifierAgent()

