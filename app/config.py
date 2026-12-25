"""Configuration settings and constants for SIF Precursor Detection System.

Defines energy severity weights, control failure factors, risk thresholds,
file paths, and environment settings.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Any
from dotenv import load_dotenv

# Load environment variables from .env if present
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# Set Hugging Face offline mode so sentence-transformers runs locally without network calls
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


# ==============================================================================
# Energy-Based Safety Model Weights (Configurable)
# ==============================================================================
# Serious injuries occur when high energy is released and controls fail/absent.
# Weights reflect the intrinsic lethality / catastrophic potential of the energy source.
ENERGY_SEVERITY_WEIGHTS: Dict[str, float] = {
    "GRAVITY": 1.00,       # Falls from heights >6ft, dropped heavy loads
    "ELECTRICAL": 1.00,    # High voltage (>50V), arc flash, electrocution hazard
    "PRESSURE": 0.95,      # High-pressure vessels, hydraulic line rupture, pneumatic release
    "MECHANICAL": 0.90,    # Unguarded pinch points, entanglement, rotating shafts
    "CHEMICAL": 0.85,      # Toxic fumes, corrosives, asphyxiants, chemical burns
    "THERMAL": 0.80,       # Molten metal, superheated steam, open flame/explosions
    "MOTION": 0.75,        # Heavy mobile equipment (forklifts, haul trucks), vehicle impact
    "RADIATION": 0.75,     # Industrial radiography, unshielded ionizing radiation
    "BIOLOGICAL": 0.70,    # High-consequence pathogens, needle sticks, sewage biohazards
    "SOUND": 0.50,         # Acute acoustic shock, explosive impulse noise
    "NONE": 0.10,          # Low-energy minor events (paper cut, tripping on flat carpet)
}

# Control Status Factors
# Represents the status of the direct barrier or safeguard designed to stop energy release.
CONTROL_FAILURE_FACTORS: Dict[str, float] = {
    "absent": 1.00,       # No direct barrier or control was present
    "failed": 0.90,       # Control was present but completely failed/bypassed/defeated
    "partial": 0.50,      # Control functioned partially, mitigating some energy
    "effective": 0.15,    # Control operated as designed, prevented serious release
}

# Recurrence Multiplier Settings
RECURRENCE_BASE = 1.00
RECURRENCE_BONUS_PER_INCIDENT = 0.15
RECURRENCE_MAX = 1.50
RECURRENCE_WINDOW_DAYS = 30

# Risk Level Classification Thresholds
RISK_THRESHOLDS = {
    "LOW": (0.0, 25.0),
    "MEDIUM": (25.0, 50.0),
    "HIGH": (50.0, 75.0),
    "CRITICAL": (75.0, 100.0),
}

# Threshold above which human approval is mandatory in LangGraph
APPROVAL_REQUIRED_THRESHOLD = 50.0  # High or Critical triggers interrupt


# ==============================================================================
# Application Settings & Paths
# ==============================================================================
class Settings:
    """Central configuration class reading from environment variables."""

    # Base Paths
    BASE_DIR: Path = BASE_DIR
    DATA_DIR: Path = BASE_DIR / "data"
    OSHA_DIR: Path = DATA_DIR / "osha"
    SOPS_DIR: Path = DATA_DIR / "sops"
    REPORTS_PATH: Path = DATA_DIR / "reports" / "synthetic_reports.csv"
    GOLD_SET_PATH: Path = DATA_DIR / "gold" / "gold_set.csv"
    EVAL_DIR: Path = BASE_DIR / "eval"
    EVAL_RESULTS_DIR: Path = EVAL_DIR / "results"

    # LLM Settings (Gemini default; Anthropic optional)
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest")
    LLM_CALL_DELAY_SECONDS: float = float(os.getenv("LLM_CALL_DELAY_SECONDS", "4"))
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    CLAUDE_MODEL: str = os.getenv("CLAUDE_MODEL", "claude-3-7-sonnet-20250219")
    MOCK_LLM: bool = os.getenv("MOCK_LLM", "true").lower() in ("true", "1", "yes")
    TEMPERATURE: float = 0.0
    MAX_RETRIES: int = 2

    # Vector Store & Embedding Model
    CHROMA_PERSIST_DIRECTORY: str = str(
        BASE_DIR / os.getenv("CHROMA_PERSIST_DIRECTORY", "data/chroma_db").lstrip("./")
    )
    EMBEDDING_MODEL_NAME: str = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
    CHROMA_COLLECTION_OSHA_SOPS: str = "osha_and_sops"
    CHROMA_COLLECTION_REPORTS: str = "near_miss_reports"
    RETRIEVAL_TOP_K: int = 4

    # Database
    SQLITE_DB_PATH: str = str(
        BASE_DIR / os.getenv("SQLITE_DB_PATH", "data/sif_safety.db").lstrip("./")
    )

    # LangGraph Orchestration Limits
    MAX_GRAPH_STEPS: int = 15

    # Logging
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    @classmethod
    def get_energy_weight(cls, energy_type: str) -> float:
        """Return severity weight for an energy type (case-insensitive)."""
        key = (energy_type or "NONE").strip().upper()
        return ENERGY_SEVERITY_WEIGHTS.get(key, ENERGY_SEVERITY_WEIGHTS["NONE"])

    @classmethod
    def get_control_factor(cls, direct_control_present: bool, failed_control: str) -> float:
        """Derive control failure factor from presence and status."""
        if not direct_control_present:
            return CONTROL_FAILURE_FACTORS["absent"]
        failed_clean = (failed_control or "").strip().lower()
        if "partial" in failed_clean:
            return CONTROL_FAILURE_FACTORS["partial"]
        if "effective" in failed_clean or "worked" in failed_clean or "none" in failed_clean:
            return CONTROL_FAILURE_FACTORS["effective"]
        return CONTROL_FAILURE_FACTORS["failed"]

    @classmethod
    def calculate_recurrence_multiplier(cls, repeat_count: int) -> float:
        """Calculate recurrence multiplier capped at RECURRENCE_MAX."""
        if repeat_count <= 0:
            return RECURRENCE_BASE
        multiplier = RECURRENCE_BASE + (repeat_count * RECURRENCE_BONUS_PER_INCIDENT)
        return min(multiplier, RECURRENCE_MAX)

    @classmethod
    def get_risk_label(cls, score: float) -> str:
        """Determine risk level label for a normalized score (0-100)."""
        score = max(0.0, min(100.0, float(score)))
        if score >= 75.0:
            return "Critical"
        if score >= 50.0:
            return "High"
        if score >= 25.0:
            return "Medium"
        return "Low"


# Global settings singleton
settings = Settings()

