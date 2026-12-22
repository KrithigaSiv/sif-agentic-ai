"""UI Styling, formatting helpers, and reusable components for the Streamlit dashboard."""

from __future__ import annotations

from typing import Optional, Dict, Any, List
import streamlit as st

# ==============================================================================
# Color Constants
# ==============================================================================
RISK_COLORS = {
    "Low": "#28a745",       # Green
    "Medium": "#f39c12",    # Amber/Yellow
    "High": "#e67e22",      # Orange
    "Critical": "#e74c3c",  # Vivid Red
    "Unknown": "#7f8c8d",   # Neutral Gray
}

RISK_BG = {
    "Low": "rgba(40, 167, 69, 0.12)",
    "Medium": "rgba(243, 156, 18, 0.15)",
    "High": "rgba(230, 126, 34, 0.18)",
    "Critical": "rgba(231, 76, 60, 0.20)",
    "Unknown": "rgba(127, 140, 141, 0.12)",
}

STATUS_COLORS = {
    "Approved": "#28a745",
    "Rejected": "#e74c3c",
    "Pending": "#e67e22",
    "Edited": "#2980b9",
    "Not Required": "#7f8c8d",
}


def apply_custom_css():
    """Inject custom CSS for consistent safety styling."""
    st.markdown(
        """
        <style>
        /* Card container styling */
        .safety-card {
            background-color: #1a1e24;
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 8px;
            padding: 16px 20px;
            margin-bottom: 14px;
        }
        .citation-box {
            background-color: rgba(41, 128, 185, 0.08);
            border-left: 4px solid #2980b9;
            padding: 12px 16px;
            border-radius: 0 6px 6px 0;
            margin-top: 8px;
            font-size: 0.95em;
        }
        .badge {
            display: inline-block;
            padding: 4px 10px;
            border-radius: 12px;
            font-weight: 600;
            font-size: 0.85em;
            letter-spacing: 0.5px;
        }
        .metric-label {
            color: #95a5a6;
            font-size: 0.82em;
            text-transform: uppercase;
            letter-spacing: 0.6px;
        }
        .metric-value {
            font-size: 1.5em;
            font-weight: 700;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_risk_badge(label: str, score: Optional[float] = None) -> str:
    """Return styled HTML badge for risk label and score."""
    clean_label = label.capitalize() if label else "Unknown"
    color = RISK_COLORS.get(clean_label, RISK_COLORS["Unknown"])
    bg = RISK_BG.get(clean_label, RISK_BG["Unknown"])
    score_str = f" ({score:.1f})" if score is not None else ""
    return f"""<span style="background-color: {bg}; color: {color}; border: 1px solid {color}; padding: 3px 10px; border-radius: 14px; font-weight: 600; font-size: 0.85em;">{clean_label}{score_str}</span>"""


def render_status_badge(status: str) -> str:
    """Return styled HTML badge for human-in-the-loop approval status."""
    clean_status = status.capitalize() if status else "Not Required"
    color = STATUS_COLORS.get(clean_status, "#7f8c8d")
    return f"""<span style="background-color: {color}22; color: {color}; border: 1px solid {color}; padding: 3px 10px; border-radius: 14px; font-weight: 600; font-size: 0.85em;">{clean_status}</span>"""


def render_energy_badge(energy_type: str) -> str:
    """Return badge for energy hazard type."""
    return f"""<span style="background-color: rgba(255, 255, 255, 0.08); color: #ecf0f1; border: 1px solid rgba(255, 255, 255, 0.2); padding: 3px 10px; border-radius: 14px; font-weight: 500; font-size: 0.85em;">⚡ {energy_type}</span>"""

