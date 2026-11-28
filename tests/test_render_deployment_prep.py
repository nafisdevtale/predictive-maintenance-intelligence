"""
Stage 5B.3.5D / 5B.3.5D.1 — Render Docker Migration, Readiness & Safe Provisioning Tests.

Verifies:
1. Missing database aborts safely in normal production mode without creating DB files.
2. Non-writable / missing mount permissions fail clearly without ephemeral fallback.
3. Explicit bootstrap mode provisions schema, deep-checks integrity, seeds accounts, and refuses overwrites.
4. Normal production startup succeeds once DB is provisioned and leaves existing data untouched.
5. Runtime PORT resolution validates allowed ranges and handles defaults cleanly.
6. CLI --check-only performs strictly read-only validation regardless of ALLOW_INITIAL_DB_BOOTSTRAP
   (never creates, initializes, migrates, seeds, or modifies a database).
7. Readiness probe (/api/v2/health/ready) is registered, requires no authentication, returns HTTP 200
   when healthy, and returns HTTP 503 when database or model registry checks fail.
8. Dockerfile, .dockerignore, and docs/deployment/render.md invariants.

Uses strictly isolated temporary directories (`tmp_path`) — never touches data/production_maintenance.db.
"""

import hashlib
import os
from pathlib import Path
import sqlite3
import sys

from fastapi.testclient import TestClient
import pytest

from app import app
import src.observability.metrics as metrics_mod
from src.storage.bootstrap import (
    main as bootstrap_main,
    prepare_database_for_startup,
    resolve_port,
)
from src.storage.db import REQUIRED_APPLICATION_TABLES, reset_db_engine
from tests.conftest import run_isolated_db_subprocess


PROD_SECRET = "render_stage5b35d_test_jwt_secret_key_with_sufficient_entropy_2026"
PROD_ADMIN_PWD = "RenderTestAdminPassphrase2026!"
PROD_OP_PWD = "RenderTestOperatorPassphrase2026!"


def _set_valid_prod_env(monkeypatch, db_path: Path, bootstrap: bool = False) -> None:
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("DATABASE_PATH", str(db_path))
    monkeypatch.setenv("JWT_SECRET_KEY", PROD_SECRET)
    monkeypatch.setenv("BOOTSTRAP_ADMIN_PASSWORD", PROD_ADMIN_PWD)
    monkeypatch.setenv("BOOTSTRAP_OPERATOR_PASSWORD", PROD_OP_PWD)
    monkeypatch.setenv("ALLOW_INITIAL_DB_BOOTSTRAP", "true" if bootstrap else "false")


def test_normal_production_startup_fails_closed_when_db_missing(tmp_path, monkeypatch):
    missing_db = tmp_path / "persistent_mount" / "production_maintenance.db"
    missing_db.parent.mkdir(parents=True, exist_ok=True)
    _set_valid_prod_env(monkeypatch, missing_db, bootstrap=False)

    with pytest.raises(FileNotFoundError) as exc_info:
        prepare_database_for_startup()

    assert "Missing persistent database" in str(exc_info.value)
    assert not missing_db.exists()


def test_unwritable_mount_fails_clearly_without_ephemeral_fallback(tmp_path, monkeypatch):
    ro_dir = tmp_path / "readonly_mount"
    ro_dir.mkdir(parents=True, exist_ok=True)
    db_path = ro_dir / "production_maintenance.db"
    _set_valid_prod_env(monkeypatch, db_path, bootstrap=True)

    os.chmod(str(ro_dir), 0o555)
    try:
        with pytest.raises(PermissionError) as exc_info:
            prepare_database_for_startup()
        assert "is not writable" in str(exc_info.value)
        assert not db_path.exists()
    finally:
        os.chmod(str(ro_dir), 0o755)


def test_explicit_bootstrap_provisions_verified_db_then_allows_normal_prod_startup(tmp_path, monkeypatch):
    target_db = tmp_path / "render_disk" / "production_maintenance.db"
    target_db.parent.mkdir(parents=True, exist_ok=True)
    _set_valid_prod_env(monkeypatch, target_db, bootstrap=True)

    result = prepare_database_for_startup()
    assert result["mode"] == "bootstrapped"
    assert target_db.exists()
    assert result["tables_found"] >= len(REQUIRED_APPLICATION_TABLES)
    assert result["user_count"] == 2

    # Normal fail-closed production startup now succeeds cleanly
    monkeypatch.setenv("ALLOW_INITIAL_DB_BOOTSTRAP", "false")
    verified = prepare_database_for_startup()
    assert verified["mode"] == "verified_production"
    assert verified["user_count"] == 2

    # Verify required tables independently via fresh sqlite3 connection
    conn = sqlite3.connect(str(target_db))
    try:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
        }
        assert set(REQUIRED_APPLICATION_TABLES).issubset(tables)
        assert conn.execute("PRAGMA quick_check;").fetchone()[0] == "ok"
    finally:
        conn.close()
        reset_db_engine()


def test_bootstrap_mode_refuses_to_overwrite_existing_database(tmp_path, monkeypatch):
    target_db = tmp_path / "render_disk" / "existing.db"
    target_db.parent.mkdir(parents=True, exist_ok=True)
    _set_valid_prod_env(monkeypatch, target_db, bootstrap=True)

    prepare_database_for_startup()

    # Insert canary row to prove existing DB contents are untouched
    conn = sqlite3.connect(str(target_db))
    try:
        conn.execute(
            """
            INSERT INTO assets (asset_id, name, asset_type, criticality, location, status, metadata_json, created_at, updated_at)
            VALUES ('CANARY-RENDER-01', 'Canary', 'PUMP', 'HIGH', 'BAY-1', 'OPERATIONAL', '{}', '2026-01-01', '2026-01-01');
            """
        )
        conn.commit()
    finally:
        conn.close()

    with pytest.raises(FileExistsError) as exc_info:
        prepare_database_for_startup()

    assert "already exists" in str(exc_info.value)

    conn = sqlite3.connect(str(target_db))
    try:
        count = conn.execute("SELECT count(*) FROM assets WHERE asset_id='CANARY-RENDER-01';").fetchone()[0]
        assert count == 1
    finally:
        conn.close()
        reset_db_engine()


def test_port_resolution_and_validation(monkeypatch):
    monkeypatch.delenv("PORT", raising=False)
    assert resolve_port() == 8000

    monkeypatch.setenv("PORT", "10000")
    assert resolve_port() == 10000

    with pytest.raises(ValueError):
        resolve_port("0")
    with pytest.raises(ValueError):
        resolve_port("70000")
    with pytest.raises(ValueError):
        resolve_port("not_a_port")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_bootstrap_cli(args, env):
    return run_isolated_db_subprocess(
        [sys.executable, "-m", "src.storage.bootstrap", *args],
        env=env,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("bootstrap_flag", ["false", "true"])
@pytest.mark.parametrize("environment_value", ["production", "development"])
def test_check_only_missing_db_never_creates_file_regardless_of_bootstrap_flag(
    tmp_path, bootstrap_flag, environment_value
):
    mount_dir = tmp_path / f"mount_{environment_value}_{bootstrap_flag}"
    mount_dir.mkdir(parents=True, exist_ok=True)
    target_db = mount_dir / "production_maintenance.db"

    env = os.environ.copy()
    env.update(
        {
            "ENVIRONMENT": environment_value,
            "DATABASE_PATH": str(target_db),
            "JWT_SECRET_KEY": PROD_SECRET,
            "BOOTSTRAP_ADMIN_PASSWORD": PROD_ADMIN_PWD,
            "BOOTSTRAP_OPERATOR_PASSWORD": PROD_OP_PWD,
            "ALLOW_INITIAL_DB_BOOTSTRAP": bootstrap_flag,
            "PORT": "10000",
        }
    )

    res = _run_bootstrap_cli(["--check-only"], env=env)
    combined = res.stdout + res.stderr
    assert res.returncode != 0
    assert "missing" in combined.lower()
    assert not target_db.exists()
    assert list(mount_dir.iterdir()) == []
    assert PROD_SECRET not in combined
    assert PROD_ADMIN_PWD not in combined


@pytest.mark.parametrize("bootstrap_flag", ["false", "true"])
def test_check_only_invalid_or_incomplete_db_exits_nonzero_without_modifying_file(
    tmp_path, bootstrap_flag
):
    corrupt_db = tmp_path / f"corrupt_{bootstrap_flag}.db"
    corrupt_bytes = b"not a valid sqlite database payload"
    corrupt_db.write_bytes(corrupt_bytes)
    corrupt_hash_before = _sha256_file(corrupt_db)

    incomplete_db = tmp_path / f"incomplete_{bootstrap_flag}.db"
    conn = sqlite3.connect(str(incomplete_db))
    try:
        conn.execute("CREATE TABLE only_one (id INTEGER PRIMARY KEY);")
        conn.commit()
    finally:
        conn.close()
    incomplete_hash_before = _sha256_file(incomplete_db)

    base_env = os.environ.copy()
    base_env.update(
        {
            "ENVIRONMENT": "production",
            "JWT_SECRET_KEY": PROD_SECRET,
            "BOOTSTRAP_ADMIN_PASSWORD": PROD_ADMIN_PWD,
            "BOOTSTRAP_OPERATOR_PASSWORD": PROD_OP_PWD,
            "ALLOW_INITIAL_DB_BOOTSTRAP": bootstrap_flag,
        }
    )

    res_corrupt = _run_bootstrap_cli(["--check-only"], env={**base_env, "DATABASE_PATH": str(corrupt_db)})
    assert res_corrupt.returncode != 0
    assert _sha256_file(corrupt_db) == corrupt_hash_before

    res_incomplete = _run_bootstrap_cli(
        ["--check-only"], env={**base_env, "DATABASE_PATH": str(incomplete_db)}
    )
    assert res_incomplete.returncode != 0
    assert _sha256_file(incomplete_db) == incomplete_hash_before


def test_check_only_healthy_db_succeeds_and_is_identical_for_bootstrap_true_and_false(
    tmp_path, monkeypatch
):
    target_db = tmp_path / "cli_disk" / "production_maintenance.db"
    target_db.parent.mkdir(parents=True, exist_ok=True)
    _set_valid_prod_env(monkeypatch, target_db, bootstrap=True)

    boot_status = prepare_database_for_startup()
    assert boot_status["mode"] == "bootstrapped"
    assert boot_status["user_count"] == 2
    # Checkpoint WAL so main DB hash stays deterministic across read-only checks
    conn = sqlite3.connect(str(target_db))
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    finally:
        conn.close()
    hash_before = _sha256_file(target_db)

    base_env = os.environ.copy()
    base_env.update(
        {
            "ENVIRONMENT": "production",
            "DATABASE_PATH": str(target_db),
            "JWT_SECRET_KEY": PROD_SECRET,
            "BOOTSTRAP_ADMIN_PASSWORD": PROD_ADMIN_PWD,
            "BOOTSTRAP_OPERATOR_PASSWORD": PROD_OP_PWD,
            "PORT": "10000",
        }
    )

    for bootstrap_flag in ("false", "true"):
        res = _run_bootstrap_cli(
            ["--check-only"], env={**base_env, "ALLOW_INITIAL_DB_BOOTSTRAP": bootstrap_flag}
        )
        combined = res.stdout + res.stderr
        assert res.returncode == 0
        assert "mode=check_only" in combined
        assert "port=10000" in combined
        assert "workers=1" in combined
        assert PROD_SECRET not in combined
        assert PROD_ADMIN_PWD not in combined
        assert _sha256_file(target_db) == hash_before

    # Direct Python API check_only=True must also stay strictly read-only even if DB missing
    missing_db = tmp_path / "cli_disk" / "missing_direct.db"
    _set_valid_prod_env(monkeypatch, missing_db, bootstrap=True)
    with pytest.raises(FileNotFoundError):
        prepare_database_for_startup(check_only=True)
    assert not missing_db.exists()
    assert bootstrap_main(["--check-only"]) == 1
    assert not missing_db.exists()


def test_readiness_probe_unauthenticated_healthy_and_503_failure_modes(tmp_path, monkeypatch):
    client = TestClient(app)
    healthy_db = tmp_path / "ready_disk" / "production_maintenance.db"
    healthy_db.parent.mkdir(parents=True, exist_ok=True)
    _set_valid_prod_env(monkeypatch, healthy_db, bootstrap=True)

    try:
        prepare_database_for_startup()
        monkeypatch.setenv("ALLOW_INITIAL_DB_BOOTSTRAP", "false")
        reset_db_engine()

        # 1. Unauthenticated healthy readiness returns HTTP 200
        resp_ok = client.get("/api/v2/health/ready")
        assert resp_ok.status_code == 200
        body_ok = resp_ok.json()
        assert body_ok["status"] == "ready"
        assert body_ok["ready"] is True
        assert body_ok["checks"]["database"].startswith("HEALTHY")
        assert body_ok["checks"]["model_registry"].startswith("HEALTHY")

        # 2. Missing DB in production returns HTTP 503 and does NOT create DB
        missing_db = tmp_path / "ready_disk" / "absent.db"
        monkeypatch.setenv("DATABASE_PATH", str(missing_db))
        reset_db_engine()
        resp_missing = client.get("/api/v2/health/ready")
        assert resp_missing.status_code == 503
        body_missing = resp_missing.json()
        assert body_missing["status"] == "not_ready"
        assert body_missing["ready"] is False
        assert body_missing["checks"]["database"].startswith("UNHEALTHY")
        assert not missing_db.exists()

        # 3. Model registry failure returns HTTP 503 even when DB is healthy
        monkeypatch.setenv("DATABASE_PATH", str(healthy_db))
        reset_db_engine()

        class _EmptyRegistry:
            def list_models(self):
                return []

        monkeypatch.setattr(metrics_mod, "get_model_registry", lambda: _EmptyRegistry())
        resp_no_models = client.get("/api/v2/health/ready")
        assert resp_no_models.status_code == 503
        body_no_models = resp_no_models.json()
        assert body_no_models["status"] == "not_ready"
        assert body_no_models["ready"] is False
        assert body_no_models["checks"]["model_registry"] == "UNHEALTHY: Model registry unavailable"
    finally:
        reset_db_engine()


def test_dockerfile_dockerignore_and_render_docs_invariants():
    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    dockerignore = Path(".dockerignore").read_text(encoding="utf-8")
    render_doc = Path("docs/deployment/render.md").read_text(encoding="utf-8")

    assert "USER 10001:10001" in dockerfile
    assert "VOLUME [\"/app/data\"]" in dockerfile
    assert "DATABASE_PATH=/app/data/production_maintenance.db" in dockerfile
    assert "ENABLE_CWRU_RESEARCH_INFERENCE=false" in dockerfile
    assert "ALLOW_INITIAL_DB_BOOTSTRAP=false" in dockerfile
    assert 'http://127.0.0.1:${PORT:-8000}/api/v2/health/ready' in dockerfile
    assert ':${PORT:-8000}/health"' not in dockerfile
    assert "src.storage.bootstrap" in dockerfile

    bootstrap_src = Path("src/storage/bootstrap.py").read_text(encoding="utf-8")
    assert '"--workers"' in bootstrap_src
    assert '"1"' in bootstrap_src
    assert '"--host"' in bootstrap_src
    assert '"0.0.0.0"' in bootstrap_src

    assert "/api/v2/health/ready" in render_doc
    assert "Manual Shell Provisioning Alternative" not in render_doc

    for required_exclude in (".git/", ".venv/", "frontend/", "data/*.db", "tests/", ".env.*"):
        assert required_exclude in dockerignore

    for critical_keep in ("models/", "outputs/", "app.py", "src/"):
        assert critical_keep not in dockerignore.splitlines()
