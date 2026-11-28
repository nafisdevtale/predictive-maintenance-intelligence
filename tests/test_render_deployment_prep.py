"""
Stage 5B.3.5D — Render Docker Migration & Safe Provisioning Tests.

Verifies:
1. Missing database aborts safely in normal production mode without creating DB files.
2. Non-writable / missing mount permissions fail clearly without ephemeral fallback.
3. Explicit bootstrap mode provisions schema, deep-checks integrity, seeds accounts, and refuses overwrites.
4. Normal production startup succeeds once DB is provisioned and leaves existing data untouched.
5. Runtime PORT resolution validates allowed ranges and handles defaults cleanly.
6. CLI --check-only subprocess flow and Dockerfile / .dockerignore security invariants.

Uses strictly isolated temporary directories (`tmp_path`) — never touches data/production_maintenance.db.
"""

import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from src.storage.bootstrap import (
    main as bootstrap_main,
    prepare_database_for_startup,
    resolve_port,
)
from src.storage.db import REQUIRED_APPLICATION_TABLES, reset_db_engine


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


def test_cli_check_only_subprocess_flow(tmp_path):
    target_db = tmp_path / "cli_disk" / "production_maintenance.db"
    target_db.parent.mkdir(parents=True, exist_ok=True)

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

    # 1. Missing DB + bootstrap=false must exit non-zero without leaking secrets
    env_normal = {**base_env, "ALLOW_INITIAL_DB_BOOTSTRAP": "false"}
    res_missing = subprocess.run(
        [sys.executable, "-m", "src.storage.bootstrap", "--check-only"],
        env=env_normal,
        capture_output=True,
        text=True,
    )
    assert res_missing.returncode != 0
    assert not target_db.exists()
    assert PROD_SECRET not in res_missing.stdout + res_missing.stderr
    assert PROD_ADMIN_PWD not in res_missing.stdout + res_missing.stderr

    # 2. Explicit bootstrap=true provisions cleanly
    env_boot = {**base_env, "ALLOW_INITIAL_DB_BOOTSTRAP": "true"}
    res_boot = subprocess.run(
        [sys.executable, "-m", "src.storage.bootstrap", "--check-only"],
        env=env_boot,
        capture_output=True,
        text=True,
    )
    assert res_boot.returncode == 0
    assert "mode=bootstrapped" in res_boot.stderr + res_boot.stdout
    assert "port=10000" in res_boot.stderr + res_boot.stdout
    assert "workers=1" in res_boot.stderr + res_boot.stdout
    assert target_db.exists()
    assert PROD_SECRET not in res_boot.stdout + res_boot.stderr
    assert PROD_ADMIN_PWD not in res_boot.stdout + res_boot.stderr

    # 3. Bootstrap on existing DB refuses overwrite cleanly
    res_dup = subprocess.run(
        [sys.executable, "-m", "src.storage.bootstrap", "--check-only"],
        env=env_boot,
        capture_output=True,
        text=True,
    )
    assert res_dup.returncode != 0

    # 4. Normal mode with bootstrap=false succeeds on provisioned DB
    res_ok = subprocess.run(
        [sys.executable, "-m", "src.storage.bootstrap", "--check-only"],
        env=env_normal,
        capture_output=True,
        text=True,
    )
    assert res_ok.returncode == 0
    assert "mode=verified_production" in res_ok.stderr + res_ok.stdout


def test_dockerfile_and_dockerignore_render_invariants():
    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    dockerignore = Path(".dockerignore").read_text(encoding="utf-8")

    assert "USER 10001:10001" in dockerfile
    assert "VOLUME [\"/app/data\"]" in dockerfile
    assert "DATABASE_PATH=/app/data/production_maintenance.db" in dockerfile
    assert "ENABLE_CWRU_RESEARCH_INFERENCE=false" in dockerfile
    assert "ALLOW_INITIAL_DB_BOOTSTRAP=false" in dockerfile
    assert "/health" in dockerfile
    assert "/api/v2/health/ready" not in dockerfile
    assert "${PORT:-8000}" in dockerfile
    assert "src.storage.bootstrap" in dockerfile

    bootstrap_src = Path("src/storage/bootstrap.py").read_text(encoding="utf-8")
    assert '"--workers"' in bootstrap_src
    assert '"1"' in bootstrap_src
    assert '"--host"' in bootstrap_src
    assert '"0.0.0.0"' in bootstrap_src

    for required_exclude in (".git/", ".venv/", "frontend/", "data/*.db", "tests/", ".env.*"):
        assert required_exclude in dockerignore

    for critical_keep in ("models/", "outputs/", "app.py", "src/"):
        assert critical_keep not in dockerignore.splitlines()
