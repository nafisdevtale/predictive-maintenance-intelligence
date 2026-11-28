"""
Stage 5B.3.5D.2 — Global Backend Test Database Isolation & Safeguard Regression Tests.

Verifies:
1. Default pytest database path & imported DATABASE_FILE resolve to a temporary directory,
   never data/production_maintenance.db.
2. Fail-fast safeguard immediately rejects attempts to open data/production_maintenance.db via:
   - DatabaseEngine(db_path=...)
   - get_db_engine(db_path=...)
   - sqlite3.connect(...) (both path string and file: URI)
   - check_database_read_only(...)
3. Unsetting DATABASE_PATH cannot silently fall back to data/production_maintenance.db.
4. AuthService singleton rebinding tracks DATABASE_PATH overrides across isolated databases.
"""

from pathlib import Path
import sqlite3

import pytest

from src.security.auth import get_auth_service, reset_auth_service
from src.storage.bootstrap import check_database_read_only
from src.storage.db import (
    DATABASE_FILE,
    DatabaseEngine,
    get_database_path,
    get_db_engine,
    init_production_database,
    reset_db_engine,
)
from tests.conftest import ProductionDatabaseAccessError


REPO_ROOT = Path(__file__).resolve().parent.parent
PROD_DB = (REPO_ROOT / "data" / "production_maintenance.db").resolve()


def test_default_database_path_and_imported_constant_are_isolated():
    resolved = get_database_path().resolve()
    assert resolved != PROD_DB
    assert PROD_DB.parent != resolved.parent
    assert DATABASE_FILE.resolve() != PROD_DB


def test_fail_fast_safeguard_blocks_production_db_via_all_entry_paths():
    with pytest.raises(ProductionDatabaseAccessError):
        DatabaseEngine(db_path=PROD_DB, auto_init=False)

    with pytest.raises(ProductionDatabaseAccessError):
        DatabaseEngine(db_path=Path("data/production_maintenance.db"), auto_init=False)

    with pytest.raises(ProductionDatabaseAccessError):
        get_db_engine(db_path=PROD_DB, auto_init=False)

    with pytest.raises(ProductionDatabaseAccessError):
        sqlite3.connect(str(PROD_DB))

    with pytest.raises(ProductionDatabaseAccessError):
        sqlite3.connect("data/production_maintenance.db")

    with pytest.raises(ProductionDatabaseAccessError):
        sqlite3.connect(f"{PROD_DB.as_uri()}?mode=ro", uri=True)

    with pytest.raises(ProductionDatabaseAccessError):
        check_database_read_only(db_path=PROD_DB)


def test_unsetting_database_path_cannot_fall_back_to_production_db(monkeypatch):
    monkeypatch.delenv("DATABASE_PATH", raising=False)
    reset_db_engine()
    with pytest.raises(ProductionDatabaseAccessError):
        get_db_engine(auto_init=False)


def test_auth_service_singleton_rebinds_when_database_path_changes(tmp_path, monkeypatch):
    db_one = tmp_path / "auth_one.db"
    db_two = tmp_path / "auth_two.db"

    monkeypatch.setenv("DATABASE_PATH", str(db_one))
    reset_db_engine()
    reset_auth_service()
    init_production_database(db_one)
    svc_one = get_auth_service()
    assert svc_one.user_repo.engine.db_path == db_one

    # Change DATABASE_PATH and reset only engine; get_auth_service() must still rebind
    monkeypatch.setenv("DATABASE_PATH", str(db_two))
    reset_db_engine()
    init_production_database(db_two)
    svc_two = get_auth_service()
    assert svc_two.user_repo.engine.db_path == db_two
    assert svc_two is not svc_one
