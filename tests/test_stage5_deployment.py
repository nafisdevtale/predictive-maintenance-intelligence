"""
Stage 5A Deployment, Persistence, and Readiness Verification Test Suite.
Verifies container readiness semantics, dynamic database path resolution,
online backup consistency, bootstrap idempotence, and honest telemetry disclosure.
Uses strictly isolated temporary SQLite test databases.
"""

from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
from unittest.mock import patch

from fastapi import Response
from fastapi.testclient import TestClient
import pytest

from app import app
from src.observability.metrics import readiness_probe, liveness_probe
from src.security.auth import AuthService, hash_password
from src.storage.db import (
    DatabaseEngine,
    REQUIRED_APPLICATION_TABLES,
    UserRepository,
    backup_database,
    get_database_path,
    get_db_engine,
    init_production_database,
    reset_db_engine,
    verify_volume_permissions,
)


@pytest.fixture
def client():
    return TestClient(app)


# ------------------------------------------------------------------------------
# 1. Database Path Resolution & Isolated Engines
# ------------------------------------------------------------------------------

def test_dynamic_database_path_resolution(tmp_path, monkeypatch):
    """Verifies DATABASE_PATH environment variable is dynamically resolved at engine construction."""
    custom_path = tmp_path / "custom_location" / "production_custom.db"
    monkeypatch.setenv("DATABASE_PATH", str(custom_path))

    # Dynamic path helper reflects environment
    assert get_database_path() == custom_path

    # Engine constructed with default inherits dynamic environment path
    reset_db_engine()
    try:
        engine = DatabaseEngine(auto_init=True)
        assert engine.db_path == custom_path
        assert custom_path.exists()
    finally:
        reset_db_engine()


# ------------------------------------------------------------------------------
# 2. Production Startup & Missing Database Protection
# ------------------------------------------------------------------------------

def test_production_startup_fails_when_db_missing(tmp_path, monkeypatch):
    """Verifies that production mode terminates safely when the expected persistent database is missing."""
    missing_db = tmp_path / "non_existent_volume" / "production.db"
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("DATABASE_PATH", str(missing_db))

    reset_db_engine()
    try:
        with pytest.raises(FileNotFoundError) as exc_info:
            DatabaseEngine(db_path=missing_db, auto_init=False, require_existing=True)
        assert "Production startup aborted: Missing persistent database" in str(exc_info.value)
        assert not missing_db.exists()
    finally:
        reset_db_engine()


# ------------------------------------------------------------------------------
# 3. Explicit First-Time Database Provisioning
# ------------------------------------------------------------------------------

def test_explicit_first_time_database_initialization(tmp_path):
    """Verifies explicit provisioning creates all 10 core tables idempotently without data loss."""
    target_db = tmp_path / "provisioned_app.db"
    assert not target_db.exists()

    # First run provisions schema
    engine = init_production_database(db_path=target_db)
    assert target_db.exists()

    with engine.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = {row[0] for row in cursor.fetchall()}
        for req_table in REQUIRED_APPLICATION_TABLES:
            assert req_table in tables

        # Insert a canary record
        cursor.execute("""
            INSERT INTO assets (asset_id, name, asset_type, criticality, location, status, metadata_json, created_at, updated_at)
            VALUES ('CANARY-01', 'Canary Asset', 'TEST', 'LOW', 'BAY 1', 'OPERATIONAL', '{}', '2026-01-01', '2026-01-01');
        """)

    # Second run does not overwrite or truncate existing data
    engine2 = init_production_database(db_path=target_db)
    with engine2.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT count(*) FROM assets WHERE asset_id='CANARY-01';")
        assert cursor.fetchone()[0] == 1


# ------------------------------------------------------------------------------
# 4. Incomplete Database Schema Detection
# ------------------------------------------------------------------------------

def test_missing_required_application_tables_detected(tmp_path):
    """Verifies check_database_health() detects missing required application tables."""
    partial_db = tmp_path / "partial.db"
    conn = sqlite3.connect(str(partial_db))
    conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY);")
    conn.commit()
    conn.close()

    engine = DatabaseEngine(db_path=partial_db, auto_init=False)
    with pytest.raises(RuntimeError) as exc_info:
        engine.check_database_health()
    assert "Database schema incomplete. Missing tables:" in str(exc_info.value)


# ------------------------------------------------------------------------------
# 5. Non-Destructive Storage Permission Probe
# ------------------------------------------------------------------------------

def test_storage_permission_probe_success_and_failure(tmp_path):
    """Verifies storage permission probe creates and deletes a temporary file cleanly."""
    valid_dir = tmp_path / "writable_storage"
    verify_volume_permissions(valid_dir)
    assert valid_dir.exists()
    # Confirm probe file was unlinked and does not linger
    probe_files = list(valid_dir.glob(".write_probe_*"))
    assert len(probe_files) == 0

    # Test permission failure when directory cannot be written
    read_only_dir = tmp_path / "unwritable"
    read_only_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(str(read_only_dir), 0o444)

    try:
        with pytest.raises(PermissionError) as exc_info:
            verify_volume_permissions(read_only_dir)
        assert "is not writable" in str(exc_info.value)
    finally:
        os.chmod(str(read_only_dir), 0o755)


# ------------------------------------------------------------------------------
# 6. Readiness Probe HTTP Semantics (200 OK vs 503 Service Unavailable)
# ------------------------------------------------------------------------------

def test_readiness_probe_healthy_returns_200(client):
    """Verifies that operational backend dependencies return HTTP 200 with ready=true."""
    res = client.get("/api/v2/health/ready")
    assert res.status_code == 200
    payload = res.json()
    assert payload["status"] == "ready"
    assert payload["ready"] is True
    assert payload["checks"]["database"].startswith("HEALTHY")
    assert payload["checks"]["model_registry"].startswith("HEALTHY")
    assert payload["checks"]["telemetry_pipeline"].startswith("HEALTHY_SIMULATED")


def test_readiness_probe_unhealthy_db_returns_503(tmp_path, monkeypatch):
    """Verifies that an inaccessible database causes readiness to return HTTP 503 with sanitized diagnostics."""
    monkeypatch.setenv("ENVIRONMENT", "production")
    missing_db = tmp_path / "missing_dir" / "missing.db"
    monkeypatch.setenv("DATABASE_PATH", str(missing_db))

    reset_db_engine()
    try:
        response = Response()
        payload = readiness_probe(response=response)
        assert response.status_code == 503
        assert payload["status"] == "not_ready"
        assert payload["ready"] is False
        assert payload["checks"]["database"] == "UNHEALTHY: Database missing or uninitialized"
        # Verify no absolute filesystem path leakage
        assert str(missing_db) not in payload["checks"]["database"]
    finally:
        reset_db_engine()


def test_readiness_does_not_silently_create_production_db(tmp_path, monkeypatch):
    """Verifies readiness probe does not create a missing database file in production."""
    monkeypatch.setenv("ENVIRONMENT", "production")
    missing_db = tmp_path / "probe_dir" / "never_create.db"
    monkeypatch.setenv("DATABASE_PATH", str(missing_db))

    reset_db_engine()
    try:
        response = Response()
        readiness_probe(response=response)
        assert not missing_db.exists(), "Readiness probe must NOT create missing production database"
    finally:
        reset_db_engine()


# ------------------------------------------------------------------------------
# 7. Model Registry In-Memory Readiness Check
# ------------------------------------------------------------------------------

def test_cached_model_registry_readiness_without_disk_reload():
    """Verifies readiness probe uses cached in-memory model registry without joblib deserialization."""
    with patch("joblib.load", side_effect=AssertionError("joblib.load must not be called during readiness probe")):
        response = Response()
        payload = readiness_probe(response=response)
        assert "model_registry" in payload["checks"]
        assert payload["checks"]["model_registry"].startswith("HEALTHY")


# ------------------------------------------------------------------------------
# 8. Telemetry Simulation Disclosure & Physical Hardware Disconnection
# ------------------------------------------------------------------------------

def test_telemetry_simulation_disclosure_and_hardware_disconnection(client):
    """Verifies telemetry check explicitly discloses simulated buffers and disconnected hardware without failing readiness."""
    res = client.get("/api/v2/health/ready")
    assert res.status_code == 200
    check_telemetry = res.json()["checks"]["telemetry_pipeline"]

    assert "HEALTHY_SIMULATED" in check_telemetry
    assert "physical_connection=DISCONNECTED" in check_telemetry
    assert res.json()["ready"] is True


# ------------------------------------------------------------------------------
# 9. Bootstrap User Idempotence
# ------------------------------------------------------------------------------

def test_bootstrap_user_idempotence(tmp_path):
    """Verifies application restarts do not reset existing user passwords."""
    auth_db = tmp_path / "auth_idempotence.db"
    engine = DatabaseEngine(db_path=auth_db, auto_init=True)
    user_repo = UserRepository(engine=engine)

    # Initial seeding
    auth_svc = AuthService(user_repo=user_repo)
    admin_user = user_repo.get_by_username("admin")
    assert admin_user is not None

    # User changes password
    new_hash, new_salt = hash_password("NewCustomPassphrase2026!")
    with engine.get_connection() as conn:
        conn.execute("UPDATE users SET password_hash=?, salt=? WHERE username='admin';", (new_hash, new_salt))

    # Simulate container restart with a fresh AuthService
    auth_svc_restarted = AuthService(user_repo=user_repo)

    # The custom password remains active; bootstrap password was NOT restored
    assert auth_svc_restarted.authenticate_user("admin", "NewCustomPassphrase2026!") is not None
    assert auth_svc_restarted.authenticate_user("admin", "AdminPass123!") is None


# ------------------------------------------------------------------------------
# 10. SQLite Online Backup & Consistency
# ------------------------------------------------------------------------------

def test_sqlite_online_backup_consistency(tmp_path):
    """
    Verifies SQLite online backup creates an atomic, consistent standalone database snapshot,
    enforcing collision protection against live source overwrite and unpermitted file replacement.
    """
    src_db = tmp_path / "live_source.db"
    engine = DatabaseEngine(db_path=src_db, auto_init=True)

    # Populate source database
    with engine.get_connection() as conn:
        conn.execute("""
            INSERT INTO assets (asset_id, name, asset_type, criticality, location, status, metadata_json, created_at, updated_at)
            VALUES ('PUMP-TEST-01', 'Test Pump', 'PUMP', 'HIGH', 'AREA 4', 'OPERATIONAL', '{}', '2026-01-01', '2026-01-01');
        """)

    # 1. Successful backup to new file
    backup_dest = tmp_path / "backups" / "snapshot_01.db"
    created_path = backup_database(backup_dest, source_engine=engine)
    assert created_path.exists()

    # Verify backup database integrity and contents independently
    with sqlite3.connect(str(backup_dest)) as conn:
        cursor = conn.cursor()
        cursor.execute("PRAGMA integrity_check;")
        assert cursor.fetchone()[0] == "ok"

        cursor.execute("SELECT asset_id, name FROM assets WHERE asset_id='PUMP-TEST-01';")
        row = cursor.fetchone()
        assert row is not None
        assert row[0] == "PUMP-TEST-01"
        assert row[1] == "Test Pump"

    # 2. Existing destination protection: default refuses to overwrite
    with pytest.raises(FileExistsError) as exc_info:
        backup_database(backup_dest, source_engine=engine, overwrite=False)
    assert "already exists" in str(exc_info.value)

    # 3. Explicit overwrite succeeds
    created_path2 = backup_database(backup_dest, source_engine=engine, overwrite=True)
    assert created_path2 == backup_dest

    # 4. Same path collision protection: rejecting identical destination
    with pytest.raises(ValueError) as exc_info:
        backup_database(src_db, source_engine=engine)
    assert "Collision detected" in str(exc_info.value)
    assert "Cannot overwrite live source database" in str(exc_info.value)

    # 5. Path equivalence collision protection (e.g., symlink resolving to source)
    symlink_dest = tmp_path / "live_source_symlink.db"
    try:
        symlink_dest.symlink_to(src_db)
        with pytest.raises(ValueError) as exc_info:
            backup_database(symlink_dest, source_engine=engine)
        assert "Collision detected" in str(exc_info.value)
    finally:
        if symlink_dest.is_symlink():
            symlink_dest.unlink()


# ------------------------------------------------------------------------------
# 11. SQLite Database Corruption Handling & Readiness Error Sanitisation
# ------------------------------------------------------------------------------

def test_corrupted_database_fails_health_and_readiness(tmp_path, monkeypatch):
    """
    Verifies that a database with corrupted header bytes is rejected by health checks,
    fails deep integrity checks, produces sanitized HTTP 503 readiness errors,
    and is never silently reinitialized or overwritten.
    Uses strictly isolated temporary files; never touches production database.
    """
    corrupt_db = tmp_path / "corrupted_test.db"
    corrupt_bytes = b"CORRUPTED_HEADER_NOT_A_VALID_SQLITE_DATABASE_1234567890"
    corrupt_db.write_bytes(corrupt_bytes)

    # 1. Direct engine check_database_health detects corruption
    engine = DatabaseEngine(db_path=corrupt_db, auto_init=False)
    with pytest.raises((sqlite3.DatabaseError, RuntimeError)) as exc_info:
        engine.check_database_health(deep_check=True)
    assert any(term in str(exc_info.value).lower() for term in ("database", "quick_check", "corrupt", "malformed"))

    # Verify corrupt file was NOT repaired or overwritten with empty schema
    assert corrupt_db.read_bytes() == corrupt_bytes

    # 2. Readiness probe in production returns HTTP 503 with sanitized error
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("DATABASE_PATH", str(corrupt_db))

    reset_db_engine()
    try:
        response = Response()
        payload = readiness_probe(response=response)
        assert response.status_code == 503
        assert payload["status"] == "not_ready"
        assert payload["ready"] is False
        assert payload["checks"]["database"] == "UNHEALTHY: Database integrity check failed"
        # Verify absolute path and internal trace details are sanitized
        assert str(corrupt_db) not in payload["checks"]["database"]
        assert "traceback" not in payload["checks"]["database"].lower()
    finally:
        reset_db_engine()

    # 3. Corrupt database file contents remain intact (no silent recreation)
    assert corrupt_db.read_bytes() == corrupt_bytes


def test_readiness_probe_schema_incomplete_returns_503(tmp_path, monkeypatch):
    """Verifies that an existing database missing required tables returns sanitized schema error."""
    partial_db = tmp_path / "partial_schema.db"
    conn = sqlite3.connect(str(partial_db))
    conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY);")
    conn.commit()
    conn.close()

    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("DATABASE_PATH", str(partial_db))

    reset_db_engine()
    try:
        response = Response()
        payload = readiness_probe(response=response)
        assert response.status_code == 503
        assert payload["status"] == "not_ready"
        assert payload["ready"] is False
        assert payload["checks"]["database"] == "UNHEALTHY: Database schema incomplete"
        assert str(partial_db) not in payload["checks"]["database"]
    finally:
        reset_db_engine()
