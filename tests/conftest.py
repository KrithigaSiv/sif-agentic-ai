"""Pytest session configuration and test database isolation fixture.

Ensures unit tests run against an isolated temporary SQLite database,
preventing test reports from polluting the main application database (data/sif_safety.db).
"""

import sys
import csv
from pathlib import Path

# Add project root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pytest
from app.config import settings
import app.db as db_mod


@pytest.fixture(autouse=True, scope="session")
def setup_isolated_test_database(tmp_path_factory):
    """Isolate database operations to a temporary SQLite database for tests."""
    temp_dir = tmp_path_factory.mktemp("test_db_dir")
    test_db_path = str(temp_dir / "test_sif_safety.db")

    # Save original database path and switch to test db
    orig_db_path = settings.SQLITE_DB_PATH
    settings.SQLITE_DB_PATH = test_db_path

    # Reset engine and session factory
    db_mod._engine = None
    db_mod._session_factory = None
    db_mod.init_db()

    # Pre-seed synthetic reports into test database so pattern and retriever tests have full context
    if settings.REPORTS_PATH.exists():
        with open(settings.REPORTS_PATH, mode="r", encoding="utf-8") as f:
            reports = list(csv.DictReader(f))
        for r in reports:
            db_mod.save_report(
                report_id=r["report_id"],
                site=r["site"],
                date=r["date"],
                task=r["task"],
                description=r["description"],
                raw_text=r["description"],
                missing_fields=[f for f in ["site", "date", "task"] if not r.get(f, "").strip()],
            )

    yield test_db_path

    # Restore original path
    settings.SQLITE_DB_PATH = orig_db_path
    db_mod._engine = None
    db_mod._session_factory = None

