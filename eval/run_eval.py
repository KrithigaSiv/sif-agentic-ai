"""Evaluation script for SIF Precursor Detection System.

Runs the SIF Classifier Agent over data/gold/gold_set.csv.
Computes:
- Precision, Recall, F1 for is_sif_precursor
- Overall Accuracy and Confusion Matrix
- Energy Type classification accuracy
- Saves metrics to JSON (eval/results/metrics.json)
- Generates a visual Confusion Matrix PNG (eval/results/confusion_matrix.png)
- Prints a detailed summary table and misclassification error analysis.
"""

from __future__ import annotations

import sys
import csv
import json
import time
from pathlib import Path
from typing import List, Dict, Any

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, confusion_matrix
from PIL import Image, ImageDraw, ImageFont

from app.config import settings
from app.agents.classifier import classifier_agent
from app.logging_setup import get_logger

logger = get_logger("eval.run_eval")


def draw_confusion_matrix_png(
    cm: List[List[int]],
    metrics: Dict[str, float],
    output_path: Path,
) -> None:
    """Draw a styled confusion matrix chart using Pillow."""
    width, height = 700, 550
    img = Image.new("RGB", (width, height), color=(248, 250, 252))
    draw = ImageDraw.Draw(img)

    # Use default font
    font = ImageFont.load_default()

    # Header Title
    draw.rectangle([(0, 0), (width, 60)], fill=(30, 41, 59))
    draw.text((20, 22), "SIF Precursor Classifier - Confusion Matrix", fill=(255, 255, 255), font=font)

    # Sub-header with metrics
    sub_text = (
        f"Accuracy: {metrics['accuracy']:.1%}  |  "
        f"Precision: {metrics['precision']:.1%}  |  "
        f"Recall: {metrics['recall']:.1%}  |  "
        f"F1 Score: {metrics['f1']:.1%}"
    )
    draw.text((20, 75), sub_text, fill=(71, 85, 105), font=font)

    # Grid parameters
    grid_left = 180
    grid_top = 130
    cell_w = 200
    cell_h = 140

    # Axis Labels
    draw.text((grid_left + 60, grid_top - 25), "PREDICTED: Non-SIF", fill=(51, 65, 85), font=font)
    draw.text((grid_left + cell_w + 60, grid_top - 25), "PREDICTED: SIF", fill=(51, 65, 85), font=font)

    draw.text((20, grid_top + 60), "ACTUAL: Non-SIF", fill=(51, 65, 85), font=font)
    draw.text((20, grid_top + cell_h + 60), "ACTUAL: SIF", fill=(51, 65, 85), font=font)

    # TN, FP, FN, TP
    tn, fp = cm[0][0], cm[0][1]
    fn, tp = cm[1][0], cm[1][1]

    # Cell 1: True Negative (Top-Left)
    draw.rectangle(
        [(grid_left, grid_top), (grid_left + cell_w, grid_top + cell_h)],
        fill=(220, 252, 231) if tn > 0 else (241, 245, 249),
        outline=(148, 163, 184),
        width=2,
    )
    draw.text((grid_left + 30, grid_top + 30), "True Negative (TN)", fill=(22, 101, 52), font=font)
    draw.text((grid_left + 85, grid_top + 65), str(tn), fill=(21, 128, 61), font=font)

    # Cell 2: False Positive (Top-Right)
    draw.rectangle(
        [(grid_left + cell_w, grid_top), (grid_left + 2 * cell_w, grid_top + cell_h)],
        fill=(254, 226, 226) if fp > 0 else (248, 250, 252),
        outline=(148, 163, 184),
        width=2,
    )
    draw.text((grid_left + cell_w + 30, grid_top + 30), "False Positive (FP)", fill=(153, 27, 27), font=font)
    draw.text((grid_left + cell_w + 85, grid_top + 65), str(fp), fill=(185, 28, 28), font=font)

    # Cell 3: False Negative (Bottom-Left)
    draw.rectangle(
        [(grid_left, grid_top + cell_h), (grid_left + cell_w, grid_top + 2 * cell_h)],
        fill=(254, 226, 226) if fn > 0 else (248, 250, 252),
        outline=(148, 163, 184),
        width=2,
    )
    draw.text((grid_left + 30, grid_top + cell_h + 30), "False Negative (FN)", fill=(153, 27, 27), font=font)
    draw.text((grid_left + 85, grid_top + cell_h + 65), str(fn), fill=(185, 28, 28), font=font)

    # Cell 4: True Positive (Bottom-Right)
    draw.rectangle(
        [(grid_left + cell_w, grid_top + cell_h), (grid_left + 2 * cell_w, grid_top + 2 * cell_h)],
        fill=(220, 252, 231) if tp > 0 else (241, 245, 249),
        outline=(148, 163, 184),
        width=2,
    )
    draw.text((grid_left + cell_w + 30, grid_top + cell_h + 30), "True Positive (TP)", fill=(22, 101, 52), font=font)
    draw.text((grid_left + cell_w + 85, grid_top + cell_h + 65), str(tp), fill=(21, 128, 61), font=font)

    # Footer Notes
    draw.text(
        (20, height - 80),
        f"Energy-Type Accuracy on True SIF Precursors: {metrics['energy_type_accuracy']:.1%}",
        fill=(30, 41, 59),
        font=font,
    )
    draw.text(
        (20, height - 55),
        f"Total Reports Evaluated: {metrics['total_evaluated']}  |  Model: {settings.CLAUDE_MODEL}",
        fill=(100, 116, 139),
        font=font,
    )
    draw.text(
        (20, height - 35),
        f"Mode: {'MOCK_LLM (Deterministic)' if settings.MOCK_LLM else 'Live Anthropic Claude'}",
        fill=(100, 116, 139),
        font=font,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, "PNG")
    logger.info(f"Saved confusion matrix chart to: {output_path}")


def evaluate_dataset() -> Dict[str, Any]:
    """Run classifier evaluation over gold set dataset."""
    gold_path = settings.GOLD_SET_PATH
    results_dir = settings.EVAL_RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("RUNNING SIF CLASSIFIER EVALUATION ON GOLD GROUND-TRUTH DATASET")
    print("=" * 75)
    print(f"Dataset Path : {gold_path}")
    print(f"Model Name   : {settings.CLAUDE_MODEL}")
    print(f"Mock Mode    : {settings.MOCK_LLM}")
    print("=" * 75)

    with open(gold_path, mode="r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))

    y_true: List[int] = []
    y_pred: List[int] = []
    energy_true: List[str] = []
    energy_pred: List[str] = []

    misclassified: List[Dict[str, Any]] = []
    detailed_results: List[Dict[str, Any]] = []

    start_eval_time = time.perf_counter()

    for idx, row in enumerate(reader, 1):
        report_id = row["report_id"]
        site = row["site"]
        task = row["task"]
        desc = row["description"]
        gold_is_sif = row["is_sif_precursor"].strip().lower() in ("true", "1")
        gold_energy = row["energy_type"].strip()

        # Run classifier
        pred = classifier_agent.classify(report_text=desc, site=site, task=task)

        pred_is_sif = pred.is_sif_precursor
        pred_energy = str(pred.energy_type.value if hasattr(pred.energy_type, "value") else pred.energy_type)

        y_true.append(1 if gold_is_sif else 0)
        y_pred.append(1 if pred_is_sif else 0)

        # Track energy type for SIF precursors
        if gold_is_sif:
            energy_true.append(gold_energy.lower())
            energy_pred.append(pred_energy.lower())

        # Check misclassification
        is_error = (gold_is_sif != pred_is_sif)
        if is_error:
            misclassified.append({
                "report_id": report_id,
                "gold_is_sif": gold_is_sif,
                "pred_is_sif": pred_is_sif,
                "gold_energy": gold_energy,
                "pred_energy": pred_energy,
                "description": desc,
                "reasoning": pred.reasoning,
            })

        detailed_results.append({
            "report_id": report_id,
            "gold_is_sif": gold_is_sif,
            "pred_is_sif": pred_is_sif,
            "gold_energy": gold_energy,
            "pred_energy": pred_energy,
            "confidence": pred.confidence,
            "failed_control": pred.failed_control,
            "reasoning": pred.reasoning,
        })

    eval_duration = time.perf_counter() - start_eval_time

    # Calculate metrics
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred).tolist()

    # Energy type accuracy on SIF precursors
    correct_energy = sum(1 for t, p in zip(energy_true, energy_pred) if t == p)
    energy_acc = (correct_energy / len(energy_true)) if energy_true else 0.0

    metrics_payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_evaluated": len(reader),
        "evaluation_duration_seconds": round(eval_duration, 2),
        "model": settings.CLAUDE_MODEL,
        "mock_mode": settings.MOCK_LLM,
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "accuracy": float(acc),
        "energy_type_accuracy": float(energy_acc),
        "confusion_matrix": {
            "true_negatives": cm[0][0],
            "false_positives": cm[0][1],
            "false_negatives": cm[1][0],
            "true_positives": cm[1][1],
        },
        "misclassified_count": len(misclassified),
        "misclassified_reports": misclassified,
    }

    # Save metrics JSON
    metrics_json_path = results_dir / "metrics.json"
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    # Save confusion matrix PNG
    cm_png_path = results_dir / "confusion_matrix.png"
    draw_confusion_matrix_png(cm, metrics_payload, cm_png_path)

    # Print Summary Table
    print("\n" + "=" * 75)
    print("EVALUATION RESULTS SUMMARY")
    print("=" * 75)
    print(f"Total Reports Evaluated     : {len(reader)}")
    print(f"Overall Accuracy            : {acc * 100:.2f}%")
    print(f"Precision (SIF Precursors)  : {prec * 100:.2f}%")
    print(f"Recall (SIF Precursors)     : {rec * 100:.2f}%")
    print(f"F1 Score                    : {f1 * 100:.2f}%")
    print(f"Energy Type Accuracy (SIF)  : {energy_acc * 100:.2f}% ({correct_energy}/{len(energy_true)})")
    print(f"Evaluation Time             : {eval_duration:.2f} seconds")
    print("-" * 75)
    print("CONFUSION MATRIX:")
    print(f"  True Negatives  (Non-SIF correctly identified) : {cm[0][0]}")
    print(f"  False Positives (Non-SIF flagged as SIF)      : {cm[0][1]}")
    print(f"  False Negatives (SIF missed as Non-SIF)       : {cm[1][0]}")
    print(f"  True Positives  (SIF correctly flagged)       : {cm[1][1]}")
    print("-" * 75)

    if misclassified:
        print(f"\nMISCLASSIFIED REPORTS ({len(misclassified)} found):")
        for m in misclassified:
            print(f"  [{m['report_id']}] Actual: {m['gold_is_sif']} | Predicted: {m['pred_is_sif']}")
            print(f"    Excerpt: {m['description'][:90]}...")
            print(f"    Reasoning: {m['reasoning']}")
    else:
        print("\nAll 60 reports classified with 100% agreement against ground truth!")

    print("\nSaved artifacts:")
    print(f"  - Metrics JSON: {metrics_json_path}")
    print(f"  - Confusion Matrix PNG: {cm_png_path}")
    print("=" * 75)

    return metrics_payload


if __name__ == "__main__":
    evaluate_dataset()
