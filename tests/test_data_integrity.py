"""Data integrity tests for Phase 1 datasets, OSHA standards, and company SOPs."""

import csv
from pathlib import Path
import pytest
from app.config import settings


def test_osha_standards_files_exist_and_contain_sections():
    """Verify all 8 OSHA standards files exist with valid section tags and disclaimer."""
    expected_files = [
        "fall_protection_1926_m.txt",
        "lockout_tagout_1910_147.txt",
        "excavation_1926_p.txt",
        "electrical_safety_1910_s_1926_k.txt",
        "machine_guarding_1910_o.txt",
        "scaffolding_1926_l.txt",
        "confined_spaces_1910_146.txt",
        "cranes_rigging_1926_cc.txt",
    ]
    osha_dir = settings.OSHA_DIR
    assert osha_dir.is_dir(), f"OSHA directory {osha_dir} does not exist"

    for fname in expected_files:
        fpath = osha_dir / fname
        assert fpath.is_file(), f"Missing OSHA file: {fname}"
        content = fpath.read_text(encoding="utf-8")
        assert len(content) > 300, f"OSHA file {fname} is unexpectedly short"
        assert "[SECTION:" in content, f"OSHA file {fname} lacks [SECTION: ...] headers"
        assert "osha.gov" in content.lower(), f"OSHA file {fname} lacks official source note"


def test_sops_exist_and_contain_sections():
    """Verify all 5 company SOPs exist with numbered sections."""
    expected_sops = [
        "sop_001_working_at_heights.txt",
        "sop_002_lockout_tagout.txt",
        "sop_003_hot_work_permit.txt",
        "sop_004_crane_lift_plan.txt",
        "sop_005_excavation_trenching.txt",
    ]
    sops_dir = settings.SOPS_DIR
    assert sops_dir.is_dir(), f"SOPs directory {sops_dir} does not exist"

    for fname in expected_sops:
        fpath = sops_dir / fname
        assert fpath.is_file(), f"Missing SOP file: {fname}"
        content = fpath.read_text(encoding="utf-8")
        assert len(content) > 400, f"SOP file {fname} is unexpectedly short"
        assert "SECTION" in content, f"SOP file {fname} lacks SECTION headers"


def test_synthetic_reports_csv_schema_and_distribution():
    """Verify synthetic_reports.csv has exactly 60 rows with required columns."""
    reports_path = settings.REPORTS_PATH
    assert reports_path.is_file(), f"Missing synthetic reports at {reports_path}"

    with open(reports_path, mode="r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))

    assert len(reader) == 60, f"Expected 60 reports, got {len(reader)}"
    expected_headers = {"report_id", "site", "date", "task", "description"}
    assert set(reader[0].keys()) == expected_headers

    # Check for presence of intentional messy/incomplete reports
    empty_site = [r for r in reader if not r["site"].strip()]
    assert len(empty_site) >= 1, "Expected at least 1 report with missing site"

    empty_date = [r for r in reader if not r["date"].strip()]
    assert len(empty_date) >= 1, "Expected at least 1 report with missing date"

    # Check for intentional repeats at Site B
    site_b_reports = [r for r in reader if "Site B - North Pier" in r["site"]]
    assert len(site_b_reports) >= 4, f"Expected >= 4 repeat reports for Site B, got {len(site_b_reports)}"


def test_gold_set_csv_matches_reports_and_has_ground_truth():
    """Verify gold_set.csv matches synthetic_reports.csv and has ground-truth labels."""
    gold_path = settings.GOLD_SET_PATH
    assert gold_path.is_file(), f"Missing gold set at {gold_path}"

    with open(gold_path, mode="r", encoding="utf-8") as f:
        gold_rows = list(csv.DictReader(f))

    assert len(gold_rows) == 60, f"Expected 60 gold rows, got {len(gold_rows)}"
    expected_headers = {
        "report_id", "site", "date", "task", "description",
        "is_sif_precursor", "energy_type", "failed_control", "severity_category"
    }
    assert set(gold_rows[0].keys()) == expected_headers

    # Check ratio: ~40% true SIF precursors (24 out of 60)
    sif_count = sum(1 for r in gold_rows if r["is_sif_precursor"].lower() in ("true", "1"))
    assert sif_count == 24, f"Expected exactly 24 SIF precursors (40%), got {sif_count}"

    # Check energy diversity across SIF precursors
    sif_energies = {r["energy_type"] for r in gold_rows if r["is_sif_precursor"].lower() in ("true", "1")}
    assert "Gravity" in sif_energies
    assert "Electrical" in sif_energies
    assert "Pressure" in sif_energies
    assert "Mechanical" in sif_energies
    assert "Chemical" in sif_energies
    assert "Thermal" in sif_energies
    assert "Motion" in sif_energies
    assert "Radiation" in sif_energies
    assert "Biological" in sif_energies
    assert "Sound" in sif_energies

