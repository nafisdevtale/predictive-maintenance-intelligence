"""
Stage 5B.3.5D.2 / 5B.3.5D.3 — Global Backend Test Database Isolation & Safeguard Hardening Tests.

Verifies:
1. Default pytest database path & imported DATABASE_FILE resolve to a temporary directory,
   never data/production_maintenance.db.
2. Fail-fast safeguard rejects attempts to open data/production_maintenance.db via:
   - Direct path, relative paths (`data/production_maintenance.db`, `./data/../data/...`),
   - Symlinks pointing to data/production_maintenance.db (via DatabaseEngine & sqlite3.connect),
   - Production DB sidecar paths (-wal, -shm, -journal),
   - SQLite `file:` URI variants (`file:///...`, `file://localhost/...`, `file:data/...`),
   - Unsetting `DATABASE_PATH`.
3. Legitimate temporary database paths and `file:` URIs remain permitted.
4. SQLite `ATTACH DATABASE` against production DB / symlinks / sidecars is denied via
   `set_authorizer`, while `:memory:` and temporary DB attachments succeed.
5. Isolated database subprocess helper handles inherited, overridden, stripped/missing,
   and forbidden `DATABASE_PATH` configurations cleanly.
6. `get_auth_service()` normalizes equivalent paths (preserving singleton without redundant
   PBKDF2 work) and rebinds only when the resolved DB target changes.
"""

import os
from pathlib import Path
import sqlite3
import sys

import pytest

from src.security.auth import AuthService, get_auth_service, reset_auth_service
from src.storage.bootstrap import check_database_read_only
from src.storage.db import (
    DATABASE_FILE,
    DatabaseEngine,
    get_database_path,
    get_db_engine,
    init_production_database,
    reset_db_engine,
)
from tests.conftest import (
    ProductionDatabaseAccessError,
    prepare_isolated_subprocess_env,
    run_isolated_db_subprocess,
)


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


def test_safeguard_blocks_symlink_sidecars_relative_and_uri_variants(tmp_path):
    symlink_db = tmp_path / "alias_to_prod.db"
    symlink_db.symlink_to(PROD_DB)

    with pytest.raises(ProductionDatabaseAccessError):
        DatabaseEngine(db_path=symlink_db, auto_init=False)
    with pytest.raises(ProductionDatabaseAccessError):
        sqlite3.connect(str(symlink_db))
    with pytest.raises(ProductionDatabaseAccessError):
        sqlite3.connect(f"{symlink_db.as_uri()}?mode=ro", uri=True)
    with pytest.raises(ProductionDatabaseAccessError):
        check_database_read_only(db_path=symlink_db)

    # Sidecars (-wal, -shm, -journal) must be blocked by path without touching disk
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = PROD_DB.with_name(f"{PROD_DB.name}{suffix}")
        rel_sidecar = f"data/{PROD_DB.name}{suffix}"
        with pytest.raises(ProductionDatabaseAccessError):
            sqlite3.connect(str(sidecar))
        with pytest.raises(ProductionDatabaseAccessError):
            sqlite3.connect(rel_sidecar)
        with pytest.raises(ProductionDatabaseAccessError):
            DatabaseEngine(db_path=sidecar, auto_init=False)

    # Relative path traversals and URI variants resolving to production DB
    for rel_path in ("data/production_maintenance.db", "./data/../data/production_maintenance.db"):
        with pytest.raises(ProductionDatabaseAccessError):
            sqlite3.connect(rel_path)

    for uri in (
        f"{PROD_DB.as_uri()}?mode=ro",
        f"file://localhost{PROD_DB}?mode=ro",
        "file:data/production_maintenance.db?mode=ro",
        "file:./data/production_maintenance.db?mode=ro",
    ):
        with pytest.raises(ProductionDatabaseAccessError):
            sqlite3.connect(uri, uri=True)


def test_legitimate_temp_db_and_sqlite_uris_remain_allowed(tmp_path):
    temp_db = tmp_path / "legitimate_temp.db"
    engine = init_production_database(temp_db)
    assert engine.db_path == temp_db

    uri_conn = sqlite3.connect(f"{temp_db.as_uri()}?mode=ro", uri=True)
    try:
        assert uri_conn.execute("PRAGMA quick_check;").fetchone()[0] == "ok"
    finally:
        uri_conn.close()


def test_sqlite_attach_blocks_production_and_allows_temp_and_memory(tmp_path):
    symlink_db = tmp_path / "attach_alias.db"
    symlink_db.symlink_to(PROD_DB)

    temp_attach_db = tmp_path / "attach_allowed.db"
    conn_init = sqlite3.connect(str(temp_attach_db))
    conn_init.execute("CREATE TABLE allowed_tbl (id INTEGER PRIMARY KEY);")
    conn_init.commit()
    conn_init.close()

    conn = sqlite3.connect(":memory:")
    try:
        # Permitted attachments: :memory: and tmp_path DB
        conn.execute("ATTACH DATABASE ':memory:' AS mem_extra;")
        conn.execute("CREATE TABLE mem_extra.m (x INT);")
        conn.execute(f"ATTACH DATABASE '{temp_attach_db}' AS temp_extra;")
        assert conn.execute("SELECT count(*) FROM temp_extra.allowed_tbl;").fetchone()[0] == 0

        # Blocked attachments: production DB, relative path, symlink, URI, sidecar
        for forbidden_target in (
            str(PROD_DB),
            "data/production_maintenance.db",
            str(symlink_db),
            f"{PROD_DB.as_uri()}?mode=ro",
            f"data/{PROD_DB.name}-wal",
        ):
            with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
                conn.execute(f"ATTACH DATABASE '{forbidden_target}' AS blocked_prod;")
    finally:
        conn.close()


def test_unsetting_database_path_cannot_fall_back_to_production_db(monkeypatch):
    monkeypatch.delenv("DATABASE_PATH", raising=False)
    reset_db_engine()
    with pytest.raises(ProductionDatabaseAccessError):
        get_db_engine(auto_init=False)


def test_subprocess_isolation_policy_inherited_overridden_missing_and_forbidden(tmp_path):
    # 1. Inherited (env=None) inherits isolated temp DATABASE_PATH
    probe_cmd = [
        sys.executable,
        "-c",
        "from src.storage.db import get_database_path; print(get_database_path().resolve())",
    ]
    res_inherited = run_isolated_db_subprocess(probe_cmd, capture_output=True, text=True, check=True)
    inherited_path = Path(res_inherited.stdout.strip()).resolve()
    assert inherited_path != PROD_DB

    # 2. Explicit tmp_path override is preserved
    custom_db = (tmp_path / "subproc_custom.db").resolve()
    env_custom = {**os.environ, "DATABASE_PATH": str(custom_db)}
    res_custom = run_isolated_db_subprocess(
        probe_cmd, env=env_custom, capture_output=True, text=True, check=True
    )
    assert Path(res_custom.stdout.strip()).resolve() == custom_db

    # 3. Stripped environment omitting DATABASE_PATH must NOT fall back to production DB
    stripped_env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(REPO_ROOT)}
    res_stripped = run_isolated_db_subprocess(
        probe_cmd, env=stripped_env, capture_output=True, text=True, check=True
    )
    stripped_path = Path(res_stripped.stdout.strip()).resolve()
    assert stripped_path != PROD_DB

    # 4. Forbidden production DB path fails BEFORE starting subprocess
    for bad_target in (str(PROD_DB), "data/production_maintenance.db", f"data/{PROD_DB.name}-wal"):
        with pytest.raises(ProductionDatabaseAccessError):
            prepare_isolated_subprocess_env({"PATH": os.environ.get("PATH", ""), "DATABASE_PATH": bad_target})
        with pytest.raises(ProductionDatabaseAccessError):
            run_isolated_db_subprocess(
                [sys.executable, "-c", "raise AssertionError('child process should never execute')"],
                env={"PATH": os.environ.get("PATH", ""), "DATABASE_PATH": bad_target},
            )


def test_run_isolated_db_subprocess_command_argument_types(tmp_path):
    # 1. String command with shell=True preserves string without character splitting
    shell_cmd = (
        f'"{sys.executable}" -c "from src.storage.db import get_database_path; '
        'print(get_database_path().resolve())"'
    )
    res_shell = run_isolated_db_subprocess(
        shell_cmd,
        shell=True,
        capture_output=True,
        text=True,
        check=True,
    )
    assert Path(res_shell.stdout.strip()).resolve() != PROD_DB

    # 2. os.PathLike executable preserves Path argument without TypeError
    helper_script = tmp_path / "print_db_path.sh"
    helper_script.write_text("#!/bin/sh\nprintf '%s\\n' \"$DATABASE_PATH\"\n", encoding="utf-8")
    os.chmod(helper_script, 0o755)
    override_db = (tmp_path / "path_exec_override.db").resolve()
    res_path = run_isolated_db_subprocess(
        helper_script,
        env={**os.environ, "DATABASE_PATH": str(override_db)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert Path(res_path.stdout.strip()).resolve() == override_db

    # 3. Sequence (tuple) of string/PathLike arguments works cleanly
    tuple_cmd = (
        Path(sys.executable),
        "-c",
        "from src.storage.db import get_database_path; print(get_database_path().resolve())",
    )
    res_tuple = run_isolated_db_subprocess(tuple_cmd, capture_output=True, text=True, check=True)
    assert Path(res_tuple.stdout.strip()).resolve() != PROD_DB


def test_auth_service_path_normalization_preserves_singleton_and_rebinds_on_change(
    tmp_path, monkeypatch
):
    db_one = tmp_path / "sub" / ".." / "auth_norm_one.db"
    db_one.parent.mkdir(parents=True, exist_ok=True)
    db_one_canonical = db_one.resolve()
    db_two = (tmp_path / "auth_norm_two.db").resolve()

    init_production_database(db_one_canonical)
    init_production_database(db_two)

    init_calls = 0
    orig_init = AuthService.__init__

    def tracked_init(self, *args, **kwargs):
        nonlocal init_calls
        init_calls += 1
        return orig_init(self, *args, **kwargs)

    monkeypatch.setattr(AuthService, "__init__", tracked_init)

    # First binding with canonical path
    monkeypatch.setenv("DATABASE_PATH", str(db_one_canonical))
    reset_db_engine()
    reset_auth_service()
    svc_one = get_auth_service()
    assert init_calls == 1

    # Equivalent non-canonical spelling (dotdot) + symlink to same DB must reuse singleton
    monkeypatch.setenv("DATABASE_PATH", str(db_one))
    svc_equiv_dotdot = get_auth_service()
    assert svc_equiv_dotdot is svc_one
    assert init_calls == 1

    symlink_one = tmp_path / "auth_one_link.db"
    symlink_one.symlink_to(db_one_canonical)
    monkeypatch.setenv("DATABASE_PATH", str(symlink_one))
    svc_equiv_link = get_auth_service()
    assert svc_equiv_link is svc_one
    assert init_calls == 1

    # Actual different DB path must rebind cleanly
    monkeypatch.setenv("DATABASE_PATH", str(db_two))
    reset_db_engine()
    svc_two = get_auth_service()
    assert svc_two is not svc_one
    assert svc_two.user_repo.engine.db_path.resolve() == db_two
    assert init_calls == 2
