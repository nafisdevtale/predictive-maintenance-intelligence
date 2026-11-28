"""
Stage 5B.3.6A — Vercel + Neon PostgreSQL Production Storage & Dual-Backend Tests.

Verifies:
1. Local SQLite behavior and all 9 repositories remain unchanged.
2. Production (ENVIRONMENT=production) strictly selects PostgreSQL, requires valid DATABASE_URL,
   fails closed without SQLite fallback, and never leaks credentials in errors or logs.
3. Psycopg 3 connection strategy uses short-lived per-operation connections (no cached live
   connections across serverless invocations), PgBouncer-safe prepare_threshold=None,
   and deterministic commit/rollback + close.
4. Dialect-aware repository SQL (%s placeholders, ON CONFLICT DO UPDATE, RETURNING id
   instead of lastrowid) preserves exact return types and data semantics.
5. Versioned PostgreSQL migrations create all 10 tables idempotently and fail clearly on
   incomplete or incompatible schemas.
6. Explicit PostgreSQL bootstrap CLI (src.storage.postgres_bootstrap) connects via DATABASE_URL,
   seeds initial admin/operator accounts only when users is empty, refuses to overwrite
   existing accounts/data, supports strictly read-only --check-only, and never logs secrets.
7. Readiness probe (/api/v2/health/ready) and FastAPI lifespan execute with zero local
   filesystem writes and never auto-create schema or seed users on FastAPI cold starts.
"""

from __future__ import annotations

import logging
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

from fastapi import Response
from fastapi.testclient import TestClient
import psycopg
import pytest

from app import app, lifespan
import src.observability.metrics as metrics_mod
from src.security.auth import (
    AuthService,
    get_auth_service,
    hash_password,
    reset_auth_service,
)
from src.storage import db as db_mod
from src.storage.db import (
    AlertRepository,
    AnomalyRepository,
    AssetRepository,
    AuditRepository,
    DatabaseConfigurationError,
    DatabaseEngine,
    REQUIRED_APPLICATION_TABLES,
    RULPredictionRepository,
    SchemaIncompatibleError,
    SensorRepository,
    TelemetryRepository,
    TokenRevocationRepository,
    UserRepository,
    backup_database,
    get_db_engine,
    redact_database_url,
    reset_db_engine,
    validate_postgres_url,
)
from src.storage.postgres_bootstrap import (
    bootstrap_postgres_database,
    main as pg_bootstrap_main,
)
from src.storage.postgres_schema import (
    POSTGRES_SCHEMA_VERSION,
    apply_postgres_migrations,
    validate_postgres_schema,
)


TEST_JWT_SECRET = "vercel_neon_stage5b36a_test_jwt_secret_key_with_32plus_chars"
TEST_ADMIN_PWD = "NeonProdAdminPassphrase2026!"
TEST_OP_PWD = "NeonProdOperatorPassphrase2026!"
FAKE_NEON_URL = (
    "postgresql://neondb_owner:super_secret_pw_123@ep-cool-forest-123456-pooler.us-east-2.aws.neon.tech"
    "/neondb?sslmode=require"
)


# ---------------------------------------------------------------------------
# Stateful PostgreSQL Wire/Dialect Double (backed by in-memory SQLite engine)
# ---------------------------------------------------------------------------

class _FakePostgresCursor:
    def __init__(self, fake_conn: "_FakePostgresConnection") -> None:
        self._conn = fake_conn
        self._cur = fake_conn._raw.cursor()
        self.rowcount: int = -1
        self._rows: List[Dict[str, Any]] = []
        self._idx: int = 0

    def execute(self, sql: str, params: Any = None) -> "_FakePostgresCursor":
        self._conn.executed_sql.append((sql, params))
        normalized = " ".join(sql.strip().split())
        upper = normalized.upper()

        if "SET TRANSACTION READ ONLY" in upper:
            self._conn.read_only = True
            self._rows = []
            self._idx = 0
            self.rowcount = -1
            return self

        if self._conn.read_only and re.match(
            r"^(INSERT|UPDATE|DELETE|CREATE|DROP|ALTER|TRUNCATE)\b", upper
        ):
            raise psycopg.errors.ReadOnlySqlTransaction(
                "cannot execute write statement in a read-only transaction"
            )

        if params is not None and "?" in sql:
            raise AssertionError(f"PostgreSQL query must use %s placeholders, not '?': {sql}")

        # Intercept information_schema queries against the underlying schema
        if "FROM INFORMATION_SCHEMA.TABLES" in upper:
            rows = self._conn._raw.execute(
                "SELECT name AS table_name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
            ).fetchall()
            self._rows = [{"table_name": r["table_name"]} for r in rows]
            self._idx = 0
            self.rowcount = len(self._rows)
            return self

        if "FROM INFORMATION_SCHEMA.COLUMNS" in upper:
            tables = [
                r["name"]
                for r in self._conn._raw.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
                ).fetchall()
            ]
            cols: List[Dict[str, Any]] = []
            for t in tables:
                for col in self._conn._raw.execute(f"PRAGMA table_info({t});").fetchall():
                    cols.append({"table_name": t, "column_name": col["name"]})
            self._rows = cols
            self._idx = 0
            self.rowcount = len(self._rows)
            return self

        # Translate supported PostgreSQL DDL/DML subset for in-memory verification
        sqlite_sql = sql
        sqlite_sql = sqlite_sql.replace(
            "BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY",
            "INTEGER PRIMARY KEY AUTOINCREMENT",
        )
        sqlite_sql = sqlite_sql.replace("DOUBLE PRECISION", "REAL")
        sqlite_sql = sqlite_sql.replace("%s", "?")

        returning_match = re.search(r"\s+RETURNING\s+id\s*;?\s*$", sqlite_sql, flags=re.IGNORECASE)
        if returning_match:
            base_sql = sqlite_sql[: returning_match.start()] + ";"
            self._cur.execute(base_sql, tuple(params) if params is not None else ())
            self._rows = [{"id": int(self._cur.lastrowid)}]
            self._idx = 0
            self.rowcount = self._cur.rowcount
            return self

        self._cur.execute(sqlite_sql, tuple(params) if params is not None else ())
        if self._cur.description:
            col_names = [d[0] for d in self._cur.description]
            self._rows = [dict(zip(col_names, row)) for row in self._cur.fetchall()]
        else:
            self._rows = []
        self._idx = 0
        self.rowcount = self._cur.rowcount
        return self

    def fetchone(self) -> Optional[Dict[str, Any]]:
        if self._idx >= len(self._rows):
            return None
        row = self._rows[self._idx]
        self._idx += 1
        return row

    def fetchall(self) -> List[Dict[str, Any]]:
        remaining = self._rows[self._idx :]
        self._idx = len(self._rows)
        return remaining

    def close(self) -> None:
        self._cur.close()


class _FakePostgresServer:
    """In-memory database host surviving multiple short-lived connections."""

    def __init__(self) -> None:
        self.raw = sqlite3.connect(":memory:", isolation_level=None, check_same_thread=False)
        self.raw.row_factory = sqlite3.Row
        self.raw.execute("PRAGMA foreign_keys = ON;")
        self.connect_calls: List[Tuple[str, Dict[str, Any]]] = []
        self.connections: List["_FakePostgresConnection"] = []
        self.executed_sql: List[Tuple[str, Any]] = []

    def connect(self, dsn: str, **kwargs: Any) -> "_FakePostgresConnection":
        self.connect_calls.append((dsn, dict(kwargs)))
        conn = _FakePostgresConnection(self)
        self.connections.append(conn)
        return conn


class _FakePostgresConnection:
    def __init__(self, server: _FakePostgresServer) -> None:
        self._server = server
        self._raw = server.raw
        self.executed_sql = server.executed_sql
        self.closed: bool = False
        self.read_only: bool = False
        self.commits: int = 0
        self.rollbacks: int = 0
        self.close_calls: int = 0

    def cursor(self) -> _FakePostgresCursor:
        if self.closed:
            raise psycopg.OperationalError("connection is closed")
        return _FakePostgresCursor(self)

    def execute(self, sql: str, params: Any = None) -> _FakePostgresCursor:
        cur = self.cursor()
        return cur.execute(sql, params)

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        self.rollbacks += 1

    def close(self) -> None:
        self.close_calls += 1
        self.closed = True

    def __enter__(self) -> "_FakePostgresConnection":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        try:
            if exc_type is None:
                self.commit()
            else:
                self.rollback()
            return False
        finally:
            self.close()


# ---------------------------------------------------------------------------
# 1. Local SQLite Behavior & Safeguards Preserved
# ---------------------------------------------------------------------------

def test_sqlite_local_behavior_and_repositories_unchanged(tmp_path, monkeypatch):
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    local_db = tmp_path / "local_dev.db"
    monkeypatch.setenv("DATABASE_PATH", str(local_db))

    reset_db_engine()
    try:
        engine = get_db_engine()
        assert engine.backend == "sqlite"
        assert engine.db_path == local_db
        assert engine.database_url is None
        assert local_db.exists()

        health = engine.check_database_health(deep_check=True)
        assert health["status"] == "HEALTHY"
        assert health["backend"] == "sqlite"
        assert health["tables_found"] >= len(REQUIRED_APPLICATION_TABLES)

        # Exercise repositories cleanly on SQLite
        AssetRepository(engine).upsert("PUMP-01", "Pump 1", "PUMP", "HIGH", "BAY-1", "OPERATIONAL", {"rpm": 1500})
        SensorRepository(engine).upsert("SENS-01", "PUMP-01", "VIBRATION", 2048.0, "g", "ACTIVE")
        t_id = TelemetryRepository(engine).record_feature("SENS-01", "PUMP-01", "2026-01-01T00:00:00Z", {"rms": 0.4})
        assert isinstance(t_id, int) and t_id > 0

        AlertRepository(engine).insert("ALT-01", "PUMP-01", "SENS-01", "HIGH", "CREATED", 5.0, 3.0, "High vib")
        assert AlertRepository(engine).update_status("ALT-01", "RESOLVED", acknowledged_by="admin", notes="OK") is True

        AuditRepository(engine).record("req-1", "TEST", "asset", "127.0.0.1", 200, details={"ok": True})
        assert len(AuditRepository(engine).list_recent()) == 1

        TokenRevocationRepository(engine).revoke("jti-1", "hash-1", 9999999999.0)
        assert TokenRevocationRepository(engine).is_revoked("jti-1") is True

        r_id = RULPredictionRepository(engine).record("PUMP-01", 120.5, 100.0, 140.0, 0.85, "EARLY_WEAR")
        assert isinstance(r_id, int) and r_id > 0

        a_id = AnomalyRepository(engine).record("ANOM-01", "PUMP-01", "SENS-01", "W-1", "2026-01-01T00:00:00Z", 0.91, "CRITICAL")
        assert isinstance(a_id, int) and a_id > 0

        backup_path = tmp_path / "backup.db"
        assert backup_database(backup_path, source_engine=engine) == backup_path
        assert backup_path.exists()
    finally:
        reset_db_engine()


# ---------------------------------------------------------------------------
# 2. PostgreSQL Selection & Missing/Invalid Production DATABASE_URL
# ---------------------------------------------------------------------------

def test_production_requires_valid_postgres_url_and_never_falls_back_to_sqlite(tmp_path, monkeypatch):
    # Even if an existing SQLite DATABASE_PATH exists, production must fail closed without DATABASE_URL
    decoy_sqlite = tmp_path / "decoy.db"
    DatabaseEngine(db_path=decoy_sqlite, auto_init=True)
    monkeypatch.setenv("DATABASE_PATH", str(decoy_sqlite))
    monkeypatch.setenv("ENVIRONMENT", "production")

    for invalid_url in (
        None,
        "",
        "   ",
        f"sqlite:///{decoy_sqlite}",
        "file:data/production_maintenance.db",
        "http://localhost:5432/neondb",
        "postgresql:///missing_host",
        "postgresql://user:secret_pass_xyz@db.example.com/",
        "postgresql://user:secret_pass_xyz@bad host/neondb",
    ):
        if invalid_url is None:
            monkeypatch.delenv("DATABASE_URL", raising=False)
        else:
            monkeypatch.setenv("DATABASE_URL", invalid_url)

        reset_db_engine()
        with pytest.raises(DatabaseConfigurationError) as exc_info:
            get_db_engine()
        err_text = str(exc_info.value)
        assert "secret_pass_xyz" not in err_text


def test_postgres_url_normalization_and_redaction(monkeypatch):
    raw_postgres_scheme = "postgres://alice:ultra_secret_password_99@ep-test.neon.tech:5432/appdb?sslmode=require"
    normalized = validate_postgres_url(raw_postgres_scheme)
    assert normalized.startswith("postgresql://")
    assert "ultra_secret_password_99" in normalized

    redacted = redact_database_url(raw_postgres_scheme)
    assert "ultra_secret_password_99" not in redacted
    assert "alice" not in redacted
    assert "sslmode" not in redacted
    assert "ep-test.neon.tech:5432/appdb" in redacted

    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("DATABASE_URL", raw_postgres_scheme)
    reset_db_engine()
    try:
        engine = get_db_engine()
        assert engine.backend == "postgresql"
        assert engine.db_path is None
        assert engine.database_url == normalized
        with pytest.raises(RuntimeError, match="only supported for SQLite"):
            backup_database(Path("/tmp/should_fail.db"), source_engine=engine)
    finally:
        reset_db_engine()


# ---------------------------------------------------------------------------
# 3. PostgreSQL Connection Lifecycle (Serverless / Psycopg 3)
# ---------------------------------------------------------------------------

def test_postgres_connection_lifecycle_no_live_cache_and_deterministic_close(monkeypatch):
    server = _FakePostgresServer()
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("DATABASE_URL", FAKE_NEON_URL)
    monkeypatch.setattr(db_mod.psycopg, "connect", server.connect)

    reset_db_engine()
    try:
        engine = get_db_engine()
        assert len(server.connect_calls) == 0, "Engine init must not open or cache live PG connections"

        # Two separate operations open two independent short-lived connections
        with engine.get_connection() as conn1:
            conn1.execute("SELECT 1 AS ok;").fetchone()
        assert server.connections[0].commits == 1
        assert server.connections[0].closed is True

        # Exception triggers deterministic rollback and close
        with pytest.raises(ValueError, match="boom"):
            with engine.get_connection() as conn2:
                conn2.execute("SELECT 1 AS ok;")
                raise ValueError("boom")
        assert server.connections[1].rollbacks == 1
        assert server.connections[1].commits == 0
        assert server.connections[1].closed is True

        assert len(server.connect_calls) == 2
        # Verify PgBouncer-compatible prepare_threshold=None & dict_row configured
        for _, kwargs in server.connect_calls:
            assert kwargs["prepare_threshold"] is None
            assert kwargs["autocommit"] is False
            assert kwargs["connect_timeout"] == 10
            assert kwargs["row_factory"] is not None

        # Non-local URL without sslmode automatically enforces sslmode='require'
        no_ssl_url = "postgresql://user:pw@db.example.com:5432/appdb"
        pg_engine_ssl = DatabaseEngine(database_url=no_ssl_url)
        with pg_engine_ssl.get_connection():
            pass
        assert server.connect_calls[-1][1]["sslmode"] == "require"
    finally:
        reset_db_engine()


# ---------------------------------------------------------------------------
# 4. Versioned Schema Migration, Compatibility & All 9 Repositories on PG
# ---------------------------------------------------------------------------

def test_postgres_versioned_migration_idempotence_and_schema_validation(monkeypatch):
    server = _FakePostgresServer()
    monkeypatch.setattr(db_mod.psycopg, "connect", server.connect)

    engine = DatabaseEngine(database_url=FAKE_NEON_URL)

    # Uninitialized DB must fail schema validation
    with pytest.raises(SchemaIncompatibleError, match="Missing tables"):
        engine.check_database_health()

    # Apply migration v1
    summary1 = apply_postgres_migrations(engine)
    assert summary1["newly_applied"] == [1]
    assert summary1["latest_version"] == POSTGRES_SCHEMA_VERSION
    assert summary1["tables_found"] >= len(REQUIRED_APPLICATION_TABLES)

    # Insert canary asset, re-run migration -> idempotent and preserves data
    asset_repo = AssetRepository(engine)
    asset_repo.upsert("CANARY-PG-01", "Canary PG Pump", "PUMP", "HIGH", "BAY-9", "OPERATIONAL", {"line": 9})

    summary2 = apply_postgres_migrations(engine)
    assert summary2["newly_applied"] == []
    assert asset_repo.get("CANARY-PG-01")["name"] == "Canary PG Pump"

    # Incomplete schema (missing table or missing column) must fail clearly
    server.raw.execute("DROP TABLE anomaly_records;")
    with pytest.raises(SchemaIncompatibleError, match="anomaly_records"):
        engine.check_database_health()

    # Recreate wrong-column table -> column validation fails clearly
    server.raw.execute("CREATE TABLE anomaly_records (id INTEGER PRIMARY KEY);")
    with pytest.raises(SchemaIncompatibleError, match="missing required columns"):
        with engine.get_connection() as conn:
            validate_postgres_schema(conn)

    # Restore valid schema and test incompatible migration history
    server.raw.execute("DROP TABLE anomaly_records;")
    server.raw.execute("DELETE FROM schema_migrations;")
    # Unversioned existing application tables without schema_migrations row -> refuse overwrite
    with pytest.raises(SchemaIncompatibleError, match="Missing recorded schema_migrations"):
        # Recreate complete tables without migration record
        server2 = _FakePostgresServer()
        monkeypatch.setattr(db_mod.psycopg, "connect", server2.connect)
        apply_postgres_migrations(DatabaseEngine(database_url=FAKE_NEON_URL))
        server2.raw.execute("DELETE FROM schema_migrations;")
        with DatabaseEngine(database_url=FAKE_NEON_URL).get_connection() as conn:
            validate_postgres_schema(conn)

    server2.raw.execute(
        "INSERT INTO schema_migrations (version, name, applied_at) VALUES (999, 'future_schema', '2026-11-28T00:00:00Z');"
    )
    with pytest.raises(SchemaIncompatibleError, match="exceeds supported version"):
        apply_postgres_migrations(DatabaseEngine(database_url=FAKE_NEON_URL))


def test_postgres_repositories_and_sql_dialect_contracts(monkeypatch):
    server = _FakePostgresServer()
    monkeypatch.setattr(db_mod.psycopg, "connect", server.connect)
    monkeypatch.setenv("DATABASE_URL", FAKE_NEON_URL)
    monkeypatch.delenv("ENVIRONMENT", raising=False)

    reset_db_engine()
    reset_auth_service()
    try:
        engine = get_db_engine()
        apply_postgres_migrations(engine)

        # AssetRepository upsert + update
        assets = AssetRepository(engine)
        assets.upsert("PUMP-PG-1", "Pump PG 1", "PUMP", "HIGH", "BAY-1", "OPERATIONAL", {"rated_rpm": 1800})
        assets.upsert("PUMP-PG-1", "Pump PG 1 Updated", "PUMP", "CRITICAL", "BAY-1", "WARNING", {"rated_rpm": 1750})
        fetched_asset = assets.get("PUMP-PG-1")
        assert fetched_asset is not None
        assert fetched_asset["name"] == "Pump PG 1 Updated"
        assert fetched_asset["metadata"] == {"rated_rpm": 1750}
        assert len(assets.list_all()) == 1

        # SensorRepository upsert + list_by_asset
        sensors = SensorRepository(engine)
        sensors.upsert("SENS-PG-1", "PUMP-PG-1", "VIBRATION", 2048.0, "g", "ACTIVE")
        assert sensors.get("SENS-PG-1")["sensor_id"] == "SENS-PG-1"
        assert len(sensors.list_by_asset("PUMP-PG-1")) == 1

        # TelemetryRepository uses RETURNING id (not lastrowid)
        telemetry = TelemetryRepository(engine)
        rec_id_1 = telemetry.record_feature("SENS-PG-1", "PUMP-PG-1", "2026-11-28T10:00:00Z", {"rms": 0.35})
        rec_id_2 = telemetry.record_feature("SENS-PG-1", "PUMP-PG-1", "2026-11-28T10:01:00Z", {"rms": 0.45})
        assert (rec_id_1, rec_id_2) == (1, 2)
        recent_tel = telemetry.get_recent("PUMP-PG-1", limit=1)
        assert len(recent_tel) == 1
        assert recent_tel[0]["features"] == {"rms": 0.45}

        # AlertRepository
        alerts = AlertRepository(engine)
        alerts.insert("ALT-PG-1", "PUMP-PG-1", "SENS-PG-1", "HIGH", "CREATED", 9.1, 5.0, "Vibration spike")
        assert len(alerts.list_alerts(asset_id="PUMP-PG-1", active_only=True)) == 1
        assert alerts.update_status("ALT-PG-1", "RESOLVED", acknowledged_by="admin", notes="Inspected") is True
        assert len(alerts.list_alerts(asset_id="PUMP-PG-1", active_only=True)) == 0

        # AuditRepository
        audits = AuditRepository(engine)
        audits.record("req-pg-1", "PREDICT", "asset", "10.0.0.1", 200, user_id="u1", details={"score": 0.8})
        assert audits.list_recent()[0]["details"] == {"score": 0.8}

        # TokenRevocationRepository uses ON CONFLICT (jti) DO UPDATE instead of INSERT OR REPLACE
        rev_repo = TokenRevocationRepository(engine)
        rev_repo.revoke("jti-pg-1", "tokhash-1", 9999999999.0)
        rev_repo.revoke("jti-pg-1", "tokhash-1-updated", 9999999999.0)
        assert rev_repo.is_revoked("jti-pg-1", token_hash="tokhash-1-updated") is True
        rev_repo.revoke("jti-expired", "tokhash-exp", 1.0)
        assert rev_repo.prune_expired() == 1

        # RULPredictionRepository uses RETURNING id
        rul_repo = RULPredictionRepository(engine)
        rul_id = rul_repo.record("PUMP-PG-1", 84.0, 70.0, 98.0, 0.72, "MODERATE_WEAR", provenance={"model": "rf"})
        assert rul_id == 1
        assert rul_repo.get_latest("PUMP-PG-1")["provenance"] == {"model": "rf"}

        # AnomalyRepository uses ON CONFLICT (anomaly_id) DO UPDATE ... RETURNING id
        anom_repo = AnomalyRepository(engine)
        anom_id_1 = anom_repo.record(
            "ANOM-PG-1", "PUMP-PG-1", "SENS-PG-1", "WIN-1", "2026-11-28T10:00:00Z", 0.88, "HIGH",
            contributing_features=[{"feature": "rms", "z": 3.2}],
        )
        anom_id_2 = anom_repo.record(
            "ANOM-PG-1", "PUMP-PG-1", "SENS-PG-1", "WIN-1", "2026-11-28T10:00:00Z", 0.94, "CRITICAL",
            contributing_features=[{"feature": "rms", "z": 4.1}],
        )
        assert anom_id_1 == anom_id_2 == 1
        anomalies = anom_repo.list_by_asset("PUMP-PG-1")
        assert len(anomalies) == 1
        assert anomalies[0]["anomaly_level"] == "CRITICAL"

        # UserRepository + get_auth_service() without AttributeError when db_path is None
        users = UserRepository(engine)
        pwd_hash, salt = hash_password(TEST_ADMIN_PWD)
        users.create("u_pg_1", "admin", "admin@factory.local", pwd_hash, salt, "ADMIN")
        auth_svc = get_auth_service()
        assert auth_svc.user_repo.engine.backend == "postgresql"
        assert auth_svc.authenticate_user("admin", TEST_ADMIN_PWD)["role"] == "ADMIN"

        # Verify PostgreSQL dialect SQL clauses used (no INSERT OR REPLACE, RETURNING id present)
        all_sql = "\n".join(stmt for stmt, _ in server.executed_sql)
        assert "INSERT OR REPLACE" not in all_sql
        assert "RETURNING id" in all_sql
        assert "ON CONFLICT (jti) DO UPDATE" in all_sql
        assert "ON CONFLICT (anomaly_id) DO UPDATE" in all_sql
    finally:
        reset_auth_service()
        reset_db_engine()


# ---------------------------------------------------------------------------
# 5. Explicit Bootstrap CLI & Idempotent Account Provisioning
# ---------------------------------------------------------------------------

def test_postgres_bootstrap_cli_idempotent_non_destructive_and_check_only(monkeypatch, caplog):
    server = _FakePostgresServer()
    monkeypatch.setattr(db_mod.psycopg, "connect", server.connect)
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("DATABASE_URL", FAKE_NEON_URL)
    monkeypatch.setenv("JWT_SECRET_KEY", TEST_JWT_SECRET)
    monkeypatch.setenv("BOOTSTRAP_ADMIN_PASSWORD", TEST_ADMIN_PWD)
    monkeypatch.setenv("BOOTSTRAP_OPERATOR_PASSWORD", TEST_OP_PWD)

    caplog.set_level(logging.INFO)

    # 1. --check-only on empty/uninitialized DB fails non-zero and makes NO schema writes
    assert pg_bootstrap_main(["--check-only"]) == 1
    assert server.raw.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall() == []

    # 2. First bootstrap run creates schema and seeds admin & operator accounts
    res_boot = bootstrap_postgres_database()
    assert res_boot["mode"] == "bootstrapped"
    assert res_boot["accounts_seeded"] is True
    assert res_boot["user_count"] == 2
    assert res_boot["tables_found"] >= len(REQUIRED_APPLICATION_TABLES)

    # Verify CLI logs never expose secret credentials
    assert pg_bootstrap_main([]) == 0
    combined_logs = caplog.text
    assert "super_secret_pw_123" not in combined_logs
    assert TEST_ADMIN_PWD not in combined_logs
    assert TEST_OP_PWD not in combined_logs
    assert TEST_JWT_SECRET not in combined_logs

    # 3. Customize admin password & insert canary asset data, then re-run bootstrap
    pg_engine = DatabaseEngine(database_url=FAKE_NEON_URL)
    user_repo = UserRepository(pg_engine)
    custom_pwd = "RotatedAdminPassphrase2026!"
    new_hash, new_salt = hash_password(custom_pwd)
    user_repo.update_password("user_admin_01", new_hash, new_salt)
    AssetRepository(pg_engine).upsert(
        "CANARY-PROD-01", "Production Pump", "PUMP", "HIGH", "BAY-1", "OPERATIONAL", {}
    )

    # Change env bootstrap passwords and re-run CLI: must refuse to overwrite existing accounts or data
    monkeypatch.setenv("BOOTSTRAP_ADMIN_PASSWORD", "DifferentBootstrapAdminPwd2026!")
    res_rerun = bootstrap_postgres_database()
    assert res_rerun["mode"] == "verified_existing"
    assert res_rerun["accounts_seeded"] is False
    assert res_rerun["user_count"] == 2

    auth_svc = AuthService(user_repo=user_repo, auto_seed=False)
    assert auth_svc.authenticate_user("admin", custom_pwd) is not None
    assert auth_svc.authenticate_user("admin", "DifferentBootstrapAdminPwd2026!") is None
    assert AssetRepository(pg_engine).get("CANARY-PROD-01") is not None

    # 4. --check-only succeeds on healthy schema without modifying any data (even without bootstrap passwords)
    monkeypatch.delenv("BOOTSTRAP_ADMIN_PASSWORD", raising=False)
    monkeypatch.delenv("BOOTSTRAP_OPERATOR_PASSWORD", raising=False)
    assert pg_bootstrap_main(["--check-only"]) == 0
    assert any(conn.read_only for conn in server.connections)


def test_postgres_bootstrap_refuses_weak_or_missing_passwords_on_empty_users(monkeypatch):
    server = _FakePostgresServer()
    monkeypatch.setattr(db_mod.psycopg, "connect", server.connect)
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("DATABASE_URL", FAKE_NEON_URL)
    monkeypatch.setenv("JWT_SECRET_KEY", TEST_JWT_SECRET)
    monkeypatch.setenv("BOOTSTRAP_ADMIN_PASSWORD", "too_short")
    monkeypatch.setenv("BOOTSTRAP_OPERATOR_PASSWORD", TEST_OP_PWD)

    with pytest.raises(RuntimeError, match="BOOTSTRAP_ADMIN_PASSWORD"):
        bootstrap_postgres_database()


# ---------------------------------------------------------------------------
# 6. Production Readiness Checks & Serverless Startup (Zero Local FS Writes)
# ---------------------------------------------------------------------------

def test_production_readiness_checks_for_postgres(monkeypatch):
    client = TestClient(app)
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("JWT_SECRET_KEY", TEST_JWT_SECRET)

    # 1. Missing DATABASE_URL -> 503 sanitized config error
    monkeypatch.delenv("DATABASE_URL", raising=False)
    reset_db_engine()
    res_missing = client.get("/api/v2/health/ready")
    assert res_missing.status_code == 503
    assert res_missing.json()["checks"]["database"] == "UNHEALTHY: Database configuration invalid or missing"

    # 2. PostgreSQL connection failure -> 503 without leaking URL or credentials
    monkeypatch.setenv("DATABASE_URL", FAKE_NEON_URL)
    reset_db_engine()

    def _failing_connect(*args, **kwargs):
        raise psycopg.OperationalError(f"connection failed for {FAKE_NEON_URL}")

    monkeypatch.setattr(db_mod.psycopg, "connect", _failing_connect)
    res_conn_err = client.get("/api/v2/health/ready")
    assert res_conn_err.status_code == 503
    body_err = res_conn_err.json()
    assert body_err["checks"]["database"] == "UNHEALTHY: Database connection unavailable"
    assert "super_secret_pw_123" not in str(body_err)

    # 3. Uninitialized/incomplete schema -> 503
    server = _FakePostgresServer()
    monkeypatch.setattr(db_mod.psycopg, "connect", server.connect)
    reset_db_engine()
    res_incomplete = client.get("/api/v2/health/ready")
    assert res_incomplete.status_code == 503
    assert res_incomplete.json()["checks"]["database"] == "UNHEALTHY: Database schema incomplete"

    # 4. Properly migrated PostgreSQL -> 200 OK
    apply_postgres_migrations(DatabaseEngine(database_url=FAKE_NEON_URL))
    reset_db_engine()
    res_ok = client.get("/api/v2/health/ready")
    assert res_ok.status_code == 200
    body_ok = res_ok.json()
    assert body_ok["ready"] is True
    assert body_ok["checks"]["database"].startswith("HEALTHY (")


@pytest.mark.anyio
async def test_serverless_cold_start_no_fs_writes_and_no_auto_schema_or_user_seeding(monkeypatch):
    server = _FakePostgresServer()
    monkeypatch.setattr(db_mod.psycopg, "connect", server.connect)

    # Pre-initialize schema via explicit migration CLI (leaving users empty to prove cold start doesn't seed)
    apply_postgres_migrations(DatabaseEngine(database_url=FAKE_NEON_URL))
    server.executed_sql.clear()

    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("DATABASE_URL", FAKE_NEON_URL)
    monkeypatch.setenv("JWT_SECRET_KEY", TEST_JWT_SECRET)
    monkeypatch.delenv("BOOTSTRAP_ADMIN_PASSWORD", raising=False)
    monkeypatch.delenv("BOOTSTRAP_OPERATOR_PASSWORD", raising=False)
    reset_db_engine()
    reset_auth_service()

    def _forbid_fs(*args, **kwargs):
        raise AssertionError("Production serverless startup must not touch local database filesystem")

    monkeypatch.setattr(db_mod, "verify_volume_permissions", _forbid_fs)
    monkeypatch.setattr(sqlite3, "connect", _forbid_fs)

    async with lifespan(app):
        # Verify AuthService in PostgreSQL production runtime also does NOT auto-seed users
        auth_svc = get_auth_service()
        assert auth_svc.user_repo.list_all() == []

    executed_upper = "\n".join(sql.upper() for sql, _ in server.executed_sql)
    assert "CREATE TABLE" not in executed_upper
    assert "INSERT INTO USERS" not in executed_upper
    assert all(conn.closed for conn in server.connections)


def test_vercel_http_auth_reports_and_cwru_gating_on_postgres(monkeypatch):
    server = _FakePostgresServer()
    monkeypatch.setattr(db_mod.psycopg, "connect", server.connect)
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("DATABASE_URL", FAKE_NEON_URL)
    monkeypatch.setenv("JWT_SECRET_KEY", TEST_JWT_SECRET)
    monkeypatch.setenv("BOOTSTRAP_ADMIN_PASSWORD", TEST_ADMIN_PWD)
    monkeypatch.setenv("BOOTSTRAP_OPERATOR_PASSWORD", TEST_OP_PWD)
    bootstrap_postgres_database()

    monkeypatch.delenv("BOOTSTRAP_ADMIN_PASSWORD", raising=False)
    monkeypatch.delenv("BOOTSTRAP_OPERATOR_PASSWORD", raising=False)
    monkeypatch.delenv("ENABLE_CWRU_RESEARCH_INFERENCE", raising=False)
    reset_db_engine()
    reset_auth_service()

    with TestClient(app) as client:
        login_res = client.post(
            "/api/v2/auth/login",
            json={"username": "admin", "password": TEST_ADMIN_PWD},
        )
        assert login_res.status_code == 200
        token = login_res.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        assert client.get("/api/overview", headers=headers).status_code == 200
        assert client.get("/api/model/metrics", headers=headers).status_code == 200
        assert client.get("/api/statistics", headers=headers).status_code == 200
        cwru_res = client.post(
            "/api/v2/predict",
            headers=headers,
            json={
                "dataset_id": "cwru_bearing",
                "task_id": "cwru_bearing_fault_4class",
                "records": {"rms": 0.1},
            },
        )
        assert cwru_res.status_code == 403

        logout_res = client.post("/api/v2/auth/logout", headers=headers)
        assert logout_res.status_code == 200
        assert client.get("/api/v2/auth/me", headers=headers).status_code == 401
        assert all(conn.closed for conn in server.connections)


# ---------------------------------------------------------------------------
# 7. Stage 5B.3.6A.1 — Auth Fail-Closed & Stateless Multi-Instance Persistence
# ---------------------------------------------------------------------------

def test_auth_verification_and_logout_fail_closed_on_postgres_outage(monkeypatch):
    from src.security.auth import (
        AuthenticationStorageError,
        _TOKEN_REVOCATION_BLOCKLIST,
        create_access_token,
        revoke_token,
        verify_access_token,
    )

    server = _FakePostgresServer()
    monkeypatch.setattr(db_mod.psycopg, "connect", server.connect)
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("DATABASE_URL", FAKE_NEON_URL)
    monkeypatch.setenv("JWT_SECRET_KEY", TEST_JWT_SECRET)
    monkeypatch.setenv("BOOTSTRAP_ADMIN_PASSWORD", TEST_ADMIN_PWD)
    monkeypatch.setenv("BOOTSTRAP_OPERATOR_PASSWORD", TEST_OP_PWD)
    bootstrap_postgres_database()

    monkeypatch.delenv("BOOTSTRAP_ADMIN_PASSWORD", raising=False)
    monkeypatch.delenv("BOOTSTRAP_OPERATOR_PASSWORD", raising=False)
    reset_db_engine()
    reset_auth_service()

    # Issue a valid token while PostgreSQL is healthy
    client = TestClient(app)
    login_res = client.post("/api/v2/auth/login", json={"username": "admin", "password": TEST_ADMIN_PWD})
    assert login_res.status_code == 200
    valid_token = login_res.json()["access_token"]
    headers = {"Authorization": f"Bearer {valid_token}"}

    # Simulate PostgreSQL outage containing secret credentials in raw driver exception
    def _broken_pg_connect(*args, **kwargs):
        raise psycopg.OperationalError(f"dial tcp failed for {FAKE_NEON_URL}")

    monkeypatch.setattr(db_mod.psycopg, "connect", _broken_pg_connect)
    monkeypatch.setenv("JWT_SECRET_KEY", TEST_JWT_SECRET)

    # 1. Token verification MUST fail closed (never treat outage as non-revoked)
    with pytest.raises(AuthenticationStorageError) as verify_exc:
        verify_access_token(valid_token, secret_key=TEST_JWT_SECRET)
    assert "super_secret_pw_123" not in str(verify_exc.value)

    # 2. Tampered / malformed tokens still return None cleanly (401)
    assert verify_access_token("not.a.valid.jwt", secret_key=TEST_JWT_SECRET) is None

    # 3. Protected API routes return HTTP 503 during revocation storage outage
    me_res = client.get("/api/v2/auth/me", headers=headers)
    assert me_res.status_code == 503
    assert "super_secret_pw_123" not in me_res.text

    # 4. Direct revoke_token MUST fail closed and NOT add token to process-local cache
    _TOKEN_REVOCATION_BLOCKLIST.discard(valid_token)
    with pytest.raises(AuthenticationStorageError) as revoke_exc:
        revoke_token(valid_token)
    assert "super_secret_pw_123" not in str(revoke_exc.value)
    assert valid_token not in _TOKEN_REVOCATION_BLOCKLIST

    # 5. HTTP /logout returns 503 when revocation storage fails (first allow get_current_user, fail revoke_token)
    monkeypatch.setattr(db_mod.psycopg, "connect", server.connect)
    monkeypatch.setattr(
        "src.security.router.revoke_token",
        lambda _tok: (_ for _ in ()).throw(AuthenticationStorageError("revocation DB unreachable")),
    )
    logout_res = client.post("/api/v2/auth/logout", headers=headers)
    assert logout_res.status_code == 503
    assert "revocation storage" in logout_res.json()["detail"].lower()

    # 6. Login during PostgreSQL outage returns sanitized HTTP 503
    monkeypatch.setattr(db_mod.psycopg, "connect", _broken_pg_connect)
    bad_login = client.post("/api/v2/auth/login", json={"username": "admin", "password": TEST_ADMIN_PWD})
    assert bad_login.status_code == 503
    assert "super_secret_pw_123" not in bad_login.text


def test_two_independent_telemetry_services_share_durable_postgres_state(monkeypatch):
    import math
    from src.telemetry.models import (
        AssetRegistrationRequest,
        MeasurementType,
        ScalarReading,
        SensorRegistrationRequest,
        TelemetryBatch,
        TelemetrySourceType,
    )
    from src.telemetry.service import TelemetryService

    server = _FakePostgresServer()
    monkeypatch.setattr(db_mod.psycopg, "connect", server.connect)
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("DATABASE_URL", FAKE_NEON_URL)
    monkeypatch.setenv("JWT_SECRET_KEY", TEST_JWT_SECRET)
    apply_postgres_migrations(DatabaseEngine(database_url=FAKE_NEON_URL))
    reset_db_engine()

    # Instance 1 registers asset, sensors, vibration batch features, and scalar reading
    svc1 = TelemetryService()
    created_asset = svc1.create_asset_from_request(
        AssetRegistrationRequest(
            asset_id="MOTOR-PG-99",
            asset_name="Drive Motor 99",
            asset_type="INDUCTION_MOTOR",
            location="Bay 7",
            metadata={"rated_kw": 90.0},
        )
    )
    assert created_asset.metadata == {"rated_kw": 90.0}

    svc1.create_sensor_from_request(
        SensorRegistrationRequest(
            sensor_id="VIB-PG-99",
            asset_id="MOTOR-PG-99",
            sensor_name="DE Accelerometer",
            nominal_sampling_rate_hz=1000.0,
            window_size_samples=256,
            overlap_ratio=0.5,
        )
    )
    svc1.create_sensor_from_request(
        SensorRegistrationRequest(
            sensor_id="TEMP-PG-99",
            asset_id="MOTOR-PG-99",
            sensor_name="Stator RTD",
            sensor_type="TEMPERATURE",
            measurement_type="TEMPERATURE",
            measurement_unit="degC",
            nominal_sampling_rate_hz=1.0,
        )
    )

    samples = [0.4 * math.sin(2.0 * math.pi * 60.0 * (i / 1000.0)) for i in range(2048)]
    batch = TelemetryBatch(
        batch_id="pg_batch_01",
        asset_id="MOTOR-PG-99",
        sensor_id="VIB-PG-99",
        sequence_number=1,
        sample_rate_hz=1000.0,
        sample_count=2048,
        samples=samples,
        measurement_unit="g",
    )
    ingest_res = svc1.ingest_vibration_batch(batch)
    assert ingest_res["status"] == "accepted"
    assert ingest_res["features_extracted"] >= 1

    svc1.ingest_scalar_reading(
        ScalarReading(
            asset_id="MOTOR-PG-99",
            sensor_id="TEMP-PG-99",
            measurement_type=MeasurementType.TEMPERATURE,
            measurement_unit="degC",
            value=71.5,
            source_type=TelemetrySourceType.LIVE,
        )
    )

    # Confirm raw waveform sample arrays are NOT persisted in telemetry_records
    tel_rows = TelemetryRepository().get_recent("MOTOR-PG-99", limit=20)
    assert len(tel_rows) >= 2
    for row in tel_rows:
        assert "samples" not in row["features"]

    # Completely independent Instance 2 (cold process) recovers all persisted state
    svc2 = TelemetryService()
    recovered_asset = svc2.get_asset("MOTOR-PG-99")
    assert recovered_asset is not None
    assert recovered_asset.asset_name == "Drive Motor 99"
    assert recovered_asset.metadata == {"rated_kw": 90.0}
    assert any(a.asset_id == "MOTOR-PG-99" for a in svc2.list_assets())

    recovered_sensors = svc2.list_sensors("MOTOR-PG-99")
    assert {s.sensor_id for s in recovered_sensors} == {"VIB-PG-99", "TEMP-PG-99"}
    vib_sensor = svc2.get_sensor("VIB-PG-99")
    assert vib_sensor is not None and vib_sensor.window_size_samples == 256

    hist_feats = svc2.get_historical_features("MOTOR-PG-99", limit=10)
    assert len(hist_feats) >= 1
    assert hist_feats[-1].asset_id == "MOTOR-PG-99"

    latest = svc2.get_latest_asset_telemetry("MOTOR-PG-99")
    assert latest["latest_feature"] is not None
    assert latest["latest_window"] is None  # Transient waveform window is process-local only
    assert "TEMP-PG-99" in latest["sensor_readings"]
    assert latest["sensor_readings"]["TEMP-PG-99"]["value"] == pytest.approx(71.5)

    # Soft deletion via svc1 is immediately observed by svc2
    assert svc1.delete_asset("MOTOR-PG-99") is True
    assert svc2.get_asset("MOTOR-PG-99") is None
    assert any(a.asset_id == "MOTOR-PG-99" and not a.is_active for a in svc2.list_assets(include_inactive=True))


def test_two_independent_diagnostic_services_and_alert_status_persistence(monkeypatch):
    from src.diagnostics.models import AlertStatus, AnomalyLevel
    from src.diagnostics.service import DiagnosticService
    from src.telemetry.models import AssetRegistrationRequest, OperationalFeatureRecord, TelemetrySourceType
    from src.telemetry.service import TelemetryService

    server = _FakePostgresServer()
    monkeypatch.setattr(db_mod.psycopg, "connect", server.connect)
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("DATABASE_URL", FAKE_NEON_URL)
    monkeypatch.setenv("JWT_SECRET_KEY", TEST_JWT_SECRET)
    apply_postgres_migrations(DatabaseEngine(database_url=FAKE_NEON_URL))
    reset_db_engine()

    tel_svc = TelemetryService()
    tel_svc.create_asset_from_request(
        AssetRegistrationRequest(
            asset_id="DIAG-PG-01",
            asset_name="Compressor 1",
            asset_type="COMPRESSOR",
        )
    )

    diag_sensor_id = _seed_diag_sensor(tel_svc, "DIAG-PG-01")
    diag1 = DiagnosticService()
    created_alert = None
    for idx in range(3):
        feat = OperationalFeatureRecord(
            asset_id="DIAG-PG-01",
            sensor_id=diag_sensor_id,
            window_id=f"win_pg_{idx}",
            timestamp=f"2026-11-28T12:00:0{idx}Z",
            rms_g=1.80,
            mean_abs_g=1.20,
            peak_abs_g=6.20,
            peak_to_peak_g=11.50,
            skewness=1.10,
            pearson_kurtosis=8.80,
            crest_factor=8.10,
            shape_factor=2.20,
            impulse_factor=7.10,
            dominant_frequency_hz=115.0,
            spectral_centroid_hz=1750.0,
            spectral_spread_hz=820.0,
            source_type=TelemetrySourceType.LIVE,
        )
        TelemetryRepository().record_feature(
            sensor_id=diag_sensor_id,
            asset_id="DIAG-PG-01",
            timestamp=feat.timestamp,
            features=feat.model_dump(),
        )
        _, alert = diag1.evaluate_operational_features(feat)
        created_alert = alert

    assert created_alert is not None
    assert created_alert.status == AlertStatus.CREATED
    assert created_alert.severity in (AnomalyLevel.MODERATE, AnomalyLevel.HIGH, AnomalyLevel.CRITICAL)

    # Cold Instance 2 sees durable anomaly summary, trends, and CREATED alert
    diag2 = DiagnosticService()
    summary2 = diag2.get_asset_diagnostic_summary("DIAG-PG-01")
    assert summary2.current_anomaly_score > 0.60
    assert summary2.current_anomaly_level in (AnomalyLevel.HIGH, AnomalyLevel.CRITICAL)
    assert len(summary2.feature_deviations) > 0
    assert summary2.active_alerts_count == 1
    assert summary2.active_alerts[0].alert_id == created_alert.alert_id

    trends2 = diag2.get_condition_trends("DIAG-PG-01", limit=10)
    assert trends2["data_points"] == 3
    assert all(pt["anomaly_score"] > 0.60 for pt in trends2["trends"])

    # Acknowledge alert on Instance 2, verify on Cold Instance 3
    acked = diag2.alert_manager.acknowledge_alert(created_alert.alert_id, acknowledged_by="op_vercel")
    assert acked is not None and acked.status == AlertStatus.ACKNOWLEDGED

    diag3 = DiagnosticService()
    alerts3 = diag3.alert_manager.list_alerts(asset_id="DIAG-PG-01", status_filter=AlertStatus.ACKNOWLEDGED)
    assert len(alerts3) == 1
    assert alerts3[0].acknowledged_by == "op_vercel"

    # Resolve alert on Instance 3, verify on Cold Instance 4
    resolved = diag3.alert_manager.resolve_alert(
        created_alert.alert_id,
        resolved_by="maint_vercel",
        notes="Replaced worn drive bearing",
    )
    assert resolved is not None and resolved.status == AlertStatus.RESOLVED

    diag4 = DiagnosticService()
    alerts4 = diag4.alert_manager.list_alerts(asset_id="DIAG-PG-01", status_filter=AlertStatus.RESOLVED)
    assert len(alerts4) == 1
    assert alerts4[0].resolution_notes == "Replaced worn drive bearing"
    assert alerts4[0].acknowledged_by == "op_vercel"
    assert alerts4[0].resolved_at is not None

    summary4 = diag4.get_asset_diagnostic_summary("DIAG-PG-01")
    assert summary4.active_alerts_count == 0


def _seed_diag_sensor(tel_svc: Any, asset_id: str) -> str:
    from src.telemetry.models import SensorRegistrationRequest

    sid = "ACCEL-DIAG-01"
    if tel_svc.get_sensor(sid) is None:
        tel_svc.create_sensor_from_request(
            SensorRegistrationRequest(sensor_id=sid, asset_id=asset_id, sensor_name="Diag Sensor")
        )
    return sid


def test_metrics_discloses_per_instance_scope_distinct_from_durable_records(monkeypatch):
    from tests.auth_helpers import get_auth_headers

    client = TestClient(app)
    res = client.get("/api/v2/metrics", headers=get_auth_headers("MAINTAINER"))
    assert res.status_code == 200
    body = res.json()
    assert body["system"]["metrics_scope"] == "per_instance_process_local"
    assert body["system"]["rate_limit_scope"] == "per_instance_in_memory"
    assert "durable_entities" in body["telemetry"]
    assert "transient_instance_state" in body["telemetry"]


# ---------------------------------------------------------------------------
# 8. Stage 5B.3.6A.2 — Vercel Production Runtime Detection & Safe Diagnostics
# ---------------------------------------------------------------------------

@pytest.mark.anyio
async def test_vercel_env_production_without_environment_fails_closed_no_sqlite_probe(tmp_path, monkeypatch):
    from src.storage.db import (
        get_safe_startup_diagnostics,
        is_production_environment,
        is_vercel_production_environment,
    )

    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.delenv("IS_PRODUCTION", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("VERCEL_ENV", "production")
    monkeypatch.setenv("JWT_SECRET_KEY", TEST_JWT_SECRET)
    decoy_sqlite = tmp_path / "never_touch_vercel.db"
    monkeypatch.setenv("DATABASE_PATH", str(decoy_sqlite))
    reset_db_engine()

    assert is_vercel_production_environment() is True
    assert is_production_environment() is True

    diag = get_safe_startup_diagnostics()
    assert diag == {
        "vercel_production_detected": True,
        "environment_present": False,
        "vercel_env_present": True,
        "vercel_env": "production",
        "database_url_present": False,
        "selected_backend": "none (fail-closed)",
    }

    def _forbid_fs(*args, **kwargs):
        raise AssertionError("Vercel production must never attempt SQLite open or filesystem write probe")

    monkeypatch.setattr(db_mod, "verify_volume_permissions", _forbid_fs)
    monkeypatch.setattr(sqlite3, "connect", _forbid_fs)

    with pytest.raises(DatabaseConfigurationError, match="DATABASE_URL is missing"):
        get_db_engine(auto_init=True)

    with pytest.raises(DatabaseConfigurationError, match="DATABASE_URL is missing"):
        async with lifespan(app):
            pass

    assert not decoy_sqlite.exists()


@pytest.mark.anyio
async def test_vercel_env_production_with_valid_postgres_url_selects_postgres_and_logs_safely(monkeypatch, caplog):
    from src.storage.db import get_safe_startup_diagnostics

    server = _FakePostgresServer()
    monkeypatch.setattr(db_mod.psycopg, "connect", server.connect)

    # Bootstrap schema first
    apply_postgres_migrations(DatabaseEngine(database_url=FAKE_NEON_URL))
    reset_db_engine()

    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.delenv("IS_PRODUCTION", raising=False)
    monkeypatch.setenv("VERCEL_ENV", "production")
    monkeypatch.setenv("DATABASE_URL", FAKE_NEON_URL)
    monkeypatch.setenv("JWT_SECRET_KEY", TEST_JWT_SECRET)

    def _forbid_fs(*args, **kwargs):
        raise AssertionError("Vercel production must never attempt SQLite open or filesystem write probe")

    monkeypatch.setattr(db_mod, "verify_volume_permissions", _forbid_fs)
    monkeypatch.setattr(sqlite3, "connect", _forbid_fs)

    diag = get_safe_startup_diagnostics()
    assert diag == {
        "vercel_production_detected": True,
        "environment_present": False,
        "vercel_env_present": True,
        "vercel_env": "production",
        "database_url_present": True,
        "selected_backend": "postgresql",
    }

    caplog.set_level(logging.INFO)
    async with lifespan(app):
        engine = get_db_engine()
        assert engine.backend == "postgresql"
        assert engine.db_path is None

    assert "vercel_production_detected=True" in caplog.text
    assert "vercel_env=production" in caplog.text
    assert "database_url_present=True" in caplog.text
    assert "selected_backend=postgresql" in caplog.text
    assert "super_secret_pw_123" not in caplog.text
    assert FAKE_NEON_URL not in caplog.text
    assert TEST_JWT_SECRET not in caplog.text


def test_vercel_env_production_disables_api_docs_when_environment_unset(monkeypatch):
    import importlib
    import app as app_mod

    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.delenv("IS_PRODUCTION", raising=False)
    monkeypatch.setenv("VERCEL_ENV", "production")

    try:
        importlib.reload(app_mod)
        client = TestClient(app_mod.app)
        assert client.get("/docs").status_code == 404
        assert client.get("/redoc").status_code == 404
        assert client.get("/openapi.json").status_code == 404
    finally:
        monkeypatch.delenv("VERCEL_ENV", raising=False)
        importlib.reload(app_mod)


def test_non_production_local_sqlite_behavior_unaffected_by_vercel_detection(tmp_path, monkeypatch):
    from src.storage.db import get_safe_startup_diagnostics, is_production_environment, is_vercel_production_environment

    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.delenv("IS_PRODUCTION", raising=False)
    monkeypatch.delenv("VERCEL_ENV", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    local_db = tmp_path / "local_sqlite_check.db"
    monkeypatch.setenv("DATABASE_PATH", str(local_db))
    reset_db_engine()

    assert is_vercel_production_environment() is False
    assert is_production_environment() is False

    diag = get_safe_startup_diagnostics()
    assert diag["vercel_production_detected"] is False
    assert diag["vercel_env_present"] is False
    assert diag["vercel_env"] is None
    assert diag["database_url_present"] is False
    assert diag["selected_backend"] == "sqlite"

    engine = get_db_engine()
    assert engine.backend == "sqlite"
    assert local_db.exists()
