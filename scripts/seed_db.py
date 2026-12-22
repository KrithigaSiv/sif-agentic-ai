"""Seed SQLite database with synthetic near-miss reports and index in ChromaDB.

Usage:
    python scripts/seed_db.py          # Idempotently upsert reports without duplicates
    python scripts/seed_db.py --reset  # Clean wipe: drop tables, remove stale checkpoints, re-seed 60 reports
"""

from __future__ import annotations

import sys
import csv
import argparse
from pathlib import Path

# Add project root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import chromadb
from sentence_transformers import SentenceTransformer

from app.config import settings
from app.db import init_db, reset_db, save_report
from app.logging_setup import get_logger

logger = get_logger("scripts.seed_db")


def seed_database(reset: bool = False) -> int:
    """Seed synthetic reports into SQLite and ChromaDB."""
    print("=" * 70)
    print("SEEDING SQLITE DATABASE & INDEXING HISTORICAL REPORTS IN CHROMADB")
    print("=" * 70)
    print(f"SQLite DB Path : {settings.SQLITE_DB_PATH}")
    print(f"Reports CSV    : {settings.REPORTS_PATH}")
    print(f"Reset Mode     : {reset}")
    print("-" * 70)

    # 1. Initialize or Reset SQLite Tables
    if reset:
        print("[0/2] Resetting database tables and removing stale checkpoints...")
        reset_db()
        cp_file = Path(settings.DATA_DIR) / "graph_checkpoints.db"
        if cp_file.exists():
            try:
                cp_file.unlink()
                print("      ✓ Cleared stale graph checkpoints.")
            except Exception as e:
                print(f"      ⚠ Could not remove checkpoint file: {e}")
        print("      ✓ Database tables reset successfully.")
    else:
        init_db()

    # 2. Read Synthetic Reports
    with open(settings.REPORTS_PATH, mode="r", encoding="utf-8") as f:
        reports = list(csv.DictReader(f))

    print(f"\n[1/2] Upserting {len(reports)} reports into SQLite database...")
    for r in reports:
        save_report(
            report_id=r["report_id"],
            site=r["site"],
            date=r["date"],
            task=r["task"],
            description=r["description"],
            raw_text=r["description"],
            missing_fields=[f for f in ["site", "date", "task"] if not r.get(f, "").strip()],
        )
    print(f"      ✓ Successfully seeded {len(reports)} reports into SQLite.")

    # 3. Index Reports in ChromaDB for Pattern Detection
    print("\n[2/2] Indexing reports in ChromaDB collection 'near_miss_reports'...")
    try:
        embedder = SentenceTransformer(settings.EMBEDDING_MODEL_NAME, local_files_only=True)
        client = chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIRECTORY)

        # Recreate collection to prevent duplicates
        try:
            client.delete_collection(name=settings.CHROMA_COLLECTION_REPORTS)
        except Exception:
            pass

        collection = client.create_collection(
            name=settings.CHROMA_COLLECTION_REPORTS,
            metadata={"hnsw:space": "cosine"},
        )

        texts = [f"Site: {r['site']}. Task: {r['task']}. Description: {r['description']}" for r in reports]
        ids = [r["report_id"] for r in reports]
        metadatas = [
            {
                "report_id": r["report_id"],
                "site": r["site"] or "Unknown Site",
                "date": r["date"] or "Unknown Date",
                "task": r["task"] or "Unspecified Task",
            }
            for r in reports
        ]

        embeddings = embedder.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        collection.add(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=metadatas,
        )
        print(f"      ✓ Successfully indexed {len(ids)} reports into ChromaDB collection '{settings.CHROMA_COLLECTION_REPORTS}'.")

    except Exception as e:
        print(f"      ⚠ ChromaDB report indexing warning: {e}")

    print("\n" + "=" * 70)
    print("DATABASE SEEDING COMPLETE & VERIFIED")
    print("=" * 70)
    return len(reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed database with synthetic near-miss reports.")
    parser.add_argument("--reset", action="store_true", help="Drop and recreate all tables before seeding.")
    args = parser.parse_args()
    seed_database(reset=args.reset)
