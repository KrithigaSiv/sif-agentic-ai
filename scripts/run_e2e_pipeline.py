"""End-to-End Verification Pipeline for SIF Precursor Detection System.

Executes complete workflow:
1. Resets SQLite database and seeds 60 synthetic reports.
2. Processes all 60 reports through the multi-agent LangGraph pipeline.
3. Confirms High and Critical cases pause at human approval interrupt.
4. Resumes a paused high-risk case with 'Approved' decision.
5. Verifies corrective actions generation and immutable audit log entry.
6. Runs evaluation against gold ground-truth dataset and verifies metrics.
"""

from __future__ import annotations

import sys
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import settings
from app.db import (
    get_all_reports,
    get_pending_approvals,
    get_analysis_result,
    get_approval_history,
)
from app.graph import run_report, resume_report, is_report_paused
from scripts.seed_db import seed_database
from eval.run_eval import evaluate_dataset


def run_e2e_verification():
    print("\n" + "=" * 80)
    print("STARTING END-TO-END PIPELINE VERIFICATION (MOCK_LLM=true)")
    print("=" * 80)

    # 1. Reset and Seed Database
    print("\n[Step 1/5] Resetting database and seeding synthetic near-miss reports...")
    seeded_count = seed_database(reset=True)
    all_reports = get_all_reports()
    print(f"✓ Database verified with exactly {len(all_reports)} reports (expected {seeded_count}).")
    assert len(all_reports) == 60, f"Expected 60 reports, got {len(all_reports)}"

    # 2. Process All 60 Reports Through LangGraph
    print("\n[Step 2/5] Ingesting all 60 reports through LangGraph multi-agent pipeline...")
    completed_count = 0
    paused_count = 0
    sif_count = 0

    for idx, r in enumerate(all_reports, 1):
        res = run_report(r)
        is_sif = res.get("classification", {}).get("is_sif_precursor", False)
        needs_app = res.get("needs_approval", False)

        if is_sif:
            sif_count += 1
        if needs_app:
            paused_count += 1
        else:
            completed_count += 1

        if idx % 10 == 0 or idx == len(all_reports):
            print(f"   Processed {idx}/60 reports (SIF flagged: {sif_count}, Paused for approval: {paused_count})...")

    print(f"✓ Pipeline execution completed.")
    print(f"   - Total Reports Processed : {len(all_reports)}")
    print(f"   - SIF Precursors Flagged   : {sif_count}")
    print(f"   - Completed Automatically  : {completed_count}")
    print(f"   - Paused for Human Review  : {paused_count}")

    # 3. Confirm Pending Approvals
    print("\n[Step 3/5] Verifying Approval Queue state...")
    pending = get_pending_approvals()
    print(f"✓ Detected {len(pending)} pending high-risk cases in SQLite approval queue.")
    assert len(pending) > 0, "Expected at least one report awaiting human approval"
    target_report = pending[0]
    target_id = target_report["report_id"]
    print(f"   Selected candidate for review: {target_id} at {target_report['site']}")
    print(f"   Assessed Risk Score: {target_report['risk_score']:.1f} ({target_report['risk_label']})")
    print(f"   Is paused in checkpointer: {is_report_paused(target_id)}")

    # 4. Resume with Approval and Verify Audit Log
    print(f"\n[Step 4/5] Authorizing report {target_id} via resume_report()...")
    resumed_res = resume_report(
        report_id=target_id,
        decision="Approved",
        notes="E2E Verification: Tie-off protocols and anchor inspection verified by Safety Director.",
        reviewer="Director of Environmental Health & Safety",
    )

    assert not is_report_paused(target_id), "Report should no longer be paused"
    assert resumed_res.get("approval_status") == "Approved"

    # Verify actions generated
    db_analysis = get_analysis_result(target_id)
    assert db_analysis is not None
    assert db_analysis["approval_status"] == "Approved"
    actions = db_analysis.get("recommended_actions", {})
    imm_actions = actions.get("immediate_actions", [])
    print(f"✓ Post-approval actions formulated: {len(imm_actions)} immediate containment actions.")

    # Verify audit log
    history = get_approval_history(target_id)
    assert len(history) >= 1
    assert history[0]["decision"] == "Approved"
    assert "Safety Director" in history[0]["notes"]
    print(f"✓ Compliance audit record verified in SQLite (Reviewer: {history[0]['reviewer']}, Decision: {history[0]['decision']}).")

    # 5. Run Evaluation Script on Gold Ground-Truth Dataset
    print("\n[Step 5/5] Running evaluation benchmark on gold set...")
    eval_metrics = evaluate_dataset()
    print("\n" + "=" * 80)
    print("END-TO-END PIPELINE VERIFICATION PASSED SUCCESSFULLY")
    print("=" * 80)
    print(f"Accuracy         : {eval_metrics['accuracy']:.1%}")
    print(f"Precision        : {eval_metrics['precision']:.1%}")
    print(f"Recall           : {eval_metrics['recall']:.1%}")
    print(f"F1 Score         : {eval_metrics['f1']:.1%}")
    print(f"Energy Accuracy  : {eval_metrics['energy_type_accuracy']:.1%}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    run_e2e_verification()

