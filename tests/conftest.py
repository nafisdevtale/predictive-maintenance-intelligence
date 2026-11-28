"""
Global Backend Test Database Isolation & Production DB Safeguard (Stage 5B.3.5D.2).

Guarantees that:
1. Before any test module is imported (`pytest_configure`), `DATABASE_PATH` points to a
   session-scoped isolated temporary SQLite database in `tempfile.TemporaryDirectory`.
2. Module-level engine/auth caches (`_ENGINE`, `_AUTH_SERVICE`) are kept aligned with the
   active `DATABASE_PATH` and reset whenever a test switches to an explicit `tmp_path` DB.
3. A fail-fast safeguard wraps `DatabaseEngine.__init__`, `DatabaseEngine.get_connection`,
   `src.storage.bootstrap.check_database_read_only`, and `sqlite3.connect` so any attempt
   by the test process to open `data/production_maintenance.db` raises immediately.
4. Temporary session databases are cleaned up on pytest exit (`pytest_unconfigure`).
"""

import functools
import os
from pathlib import Path
import sqlite3
import subprocess
import tempfile
from typing import Any, Dict, Mapping, Optional, Sequence, Set, Union
from urllib.parse import urlparse
from urllib.request import url2pathname

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PRODUCTION_DB_PATH = (_REPO_ROOT / "data" / "production_maintenance.db").resolve()
_FORBIDDEN_PATHS: Set[Path] = {
    _PRODUCTION_DB_PATH,
    _PRODUCTION_DB_PATH.with_name(f"{_PRODUCTION_DB_PATH.name}-wal"),
    _PRODUCTION_DB_PATH.with_name(f"{_PRODUCTION_DB_PATH.name}-shm"),
    _PRODUCTION_DB_PATH.with_name(f"{_PRODUCTION_DB_PATH.name}-journal"),
}

_SESSION_TEMP_DIR: Optional[tempfile.TemporaryDirectory] = None
_DEFAULT_SESSION_DB: Optional[Path] = None
_SAFEGUARD_INSTALLED = False
_ORIG_SQLITE_CONNECT = sqlite3.connect


class ProductionDatabaseAccessError(RuntimeError):
    """Raised immediately if any test attempts to access data/production_maintenance.db."""


def _extract_candidate_paths(target: Any) -> Set[Path]:
    if target is None:
        return set()
    raw = os.fspath(target)
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="ignore")
    text = str(raw).strip()
    if not text or text == ":memory:" or text.startswith("file::memory:"):
        return set()

    if text.startswith("file:"):
        parsed = urlparse(text)
        if "mode=memory" in (parsed.query or "").lower():
            return set()
        raw_path = url2pathname(parsed.path or "")
        if parsed.netloc and parsed.netloc != "localhost":
            raw_path = f"/{parsed.netloc}{raw_path}"
    else:
        raw_path = text

    if not raw_path:
        return set()

    candidates: Set[Path] = set()
    p = Path(raw_path)
    candidates.add(p.resolve(strict=False))
    if not p.is_absolute():
        candidates.add((_REPO_ROOT / p).resolve(strict=False))
    return candidates


def assert_not_production_db(target: Any, source: str = "database access") -> None:
    """Fail fast if `target` resolves to the repository production database."""
    for candidate in _extract_candidate_paths(target):
        if candidate in _FORBIDDEN_PATHS:
            raise ProductionDatabaseAccessError(
                f"SAFETY ABORT ({source}): Forbidden access to production database '{_PRODUCTION_DB_PATH}' "
                f"blocked during pytest execution."
            )


def _sqlite_authorizer(action: int, arg1: Any, arg2: Any, dbname: Any, source: Any) -> int:
    """Block SQLite ATTACH statements targeting data/production_maintenance.db or sidecars."""
    if action == getattr(sqlite3, "SQLITE_ATTACH", 24) and arg1:
        try:
            assert_not_production_db(arg1, source="sqlite3.SQLITE_ATTACH")
        except ProductionDatabaseAccessError:
            return getattr(sqlite3, "SQLITE_DENY", 1)
    return getattr(sqlite3, "SQLITE_OK", 0)


def prepare_isolated_subprocess_env(env: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """
    Prepares a subprocess environment that:
    - Inherits or preserves isolated temporary DATABASE_PATH values.
    - Never falls back to data/production_maintenance.db when DATABASE_PATH is omitted/empty.
    - Fails fast before spawning the child process if DATABASE_PATH targets the production DB.
    """
    target_env = dict(os.environ) if env is None else dict(env)
    raw_db = target_env.get("DATABASE_PATH", "")
    if str(raw_db).strip():
        assert_not_production_db(raw_db, source="subprocess.DATABASE_PATH")
    else:
        if _DEFAULT_SESSION_DB is None:
            raise ProductionDatabaseAccessError(
                "SAFETY ABORT (subprocess): No isolated session database configured for child process."
            )
        target_env["DATABASE_PATH"] = str(_DEFAULT_SESSION_DB)
    return target_env


SubprocessCmdArg = Union[str, bytes, os.PathLike]
SubprocessCmd = Union[SubprocessCmdArg, Sequence[SubprocessCmdArg]]


def run_isolated_db_subprocess(
    cmd: SubprocessCmd,
    *,
    env: Optional[Mapping[str, str]] = None,
    **kwargs: Any,
) -> subprocess.CompletedProcess:
    """Runs a database-related subprocess with enforced temporary DATABASE_PATH isolation."""
    isolated_env = prepare_isolated_subprocess_env(env)
    normalized_cmd: SubprocessCmd = (
        cmd if isinstance(cmd, (str, bytes, os.PathLike)) else list(cmd)
    )
    return subprocess.run(normalized_cmd, env=isolated_env, **kwargs)


def _install_fail_fast_safeguards() -> None:
    global _SAFEGUARD_INSTALLED
    if _SAFEGUARD_INSTALLED:
        return

    from src.storage import bootstrap as bootstrap_mod
    from src.storage import db as db_mod

    orig_engine_init = db_mod.DatabaseEngine.__init__
    orig_get_connection = db_mod.DatabaseEngine.get_connection
    orig_check_ro = bootstrap_mod.check_database_read_only

    @functools.wraps(orig_engine_init)
    def guarded_engine_init(self, db_path=None, *args, **kwargs):
        using_pg = (
            bool(kwargs.get("database_url"))
            or kwargs.get("backend") in ("postgres", "postgresql")
            or (
                db_path is None
                and (db_mod.get_database_url() is not None or db_mod.is_production_environment())
            )
        )
        if not using_pg:
            effective = Path(db_path) if db_path else db_mod.get_database_path()
            assert_not_production_db(effective, source="DatabaseEngine.__init__")
        orig_engine_init(self, db_path=db_path, *args, **kwargs)
        assert_not_production_db(self.db_path, source="DatabaseEngine.__init__(resolved)")

    @functools.wraps(orig_get_connection)
    def guarded_get_connection(self, *args, **kwargs):
        assert_not_production_db(self.db_path, source="DatabaseEngine.get_connection")
        return orig_get_connection(self, *args, **kwargs)

    @functools.wraps(orig_check_ro)
    def guarded_check_ro(db_path=None, *args, **kwargs):
        effective = Path(db_path) if db_path else db_mod.get_database_path()
        assert_not_production_db(effective, source="bootstrap.check_database_read_only")
        return orig_check_ro(db_path=db_path, *args, **kwargs)

    @functools.wraps(_ORIG_SQLITE_CONNECT)
    def guarded_sqlite_connect(database, *args, **kwargs):
        assert_not_production_db(database, source="sqlite3.connect")
        conn = _ORIG_SQLITE_CONNECT(database, *args, **kwargs)
        if hasattr(conn, "set_authorizer"):
            conn.set_authorizer(_sqlite_authorizer)
        return conn

    db_mod.DatabaseEngine.__init__ = guarded_engine_init
    db_mod.DatabaseEngine.get_connection = guarded_get_connection
    bootstrap_mod.check_database_read_only = guarded_check_ro
    sqlite3.connect = guarded_sqlite_connect
    _SAFEGUARD_INSTALLED = True


def pytest_configure(config) -> None:
    """Configure an isolated session temporary DB and install fail-fast safeguards before test imports."""
    global _SESSION_TEMP_DIR, _DEFAULT_SESSION_DB

    if _SESSION_TEMP_DIR is None:
        _SESSION_TEMP_DIR = tempfile.TemporaryDirectory(prefix="pmi_pytest_db_")
        _DEFAULT_SESSION_DB = (Path(_SESSION_TEMP_DIR.name) / "pytest_session_default.db").resolve()

    # Always force DATABASE_PATH away from data/production_maintenance.db and clear runtime env overrides before src.* imports.
    os.environ["DATABASE_PATH"] = str(_DEFAULT_SESSION_DB)
    os.environ.pop("DATABASE_URL", None)
    os.environ.pop("VERCEL_ENV", None)

    from src.security.auth import reset_auth_service
    from src.storage import db as db_mod

    # Guard against prior external imports caching DATABASE_FILE / _ENGINE.
    db_mod.DATABASE_FILE = _DEFAULT_SESSION_DB
    db_mod.reset_db_engine()
    reset_auth_service()
    _install_fail_fast_safeguards()


def pytest_unconfigure(config) -> None:
    """Reset cached singletons and delete session-scoped temporary databases on exit."""
    global _SESSION_TEMP_DIR, _DEFAULT_SESSION_DB

    try:
        from src.security.auth import reset_auth_service
        from src.storage.db import reset_db_engine

        reset_db_engine()
        reset_auth_service()
    except Exception:
        pass

    if _SESSION_TEMP_DIR is not None:
        _SESSION_TEMP_DIR.cleanup()
        _SESSION_TEMP_DIR = None
        _DEFAULT_SESSION_DB = None


@pytest.fixture(autouse=True)
def _isolate_database_state_per_test():
    """
    Ensures every test starts and ends with valid temporary DATABASE_PATH isolation and
    clean engine/auth singleton alignment (without breaking explicit `tmp_path` overrides).
    """
    from src.security.auth import reset_auth_service
    from src.storage.db import get_database_path, reset_db_engine

    def _restore_default_if_needed() -> None:
        if _DEFAULT_SESSION_DB is None:
            return
        raw_env = os.environ.get("DATABASE_PATH")
        if not raw_env:
            os.environ["DATABASE_PATH"] = str(_DEFAULT_SESSION_DB)
        else:
            try:
                assert_not_production_db(raw_env, source="autouse_env_check")
            except ProductionDatabaseAccessError:
                os.environ["DATABASE_PATH"] = str(_DEFAULT_SESSION_DB)
                raise

    def _reset_operational_service_singletons() -> None:
        try:
            import src.diagnostics.service as diag_mod
            import src.telemetry.service as tel_mod

            diag_mod._DIAGNOSTIC_SERVICE_INSTANCE = None
            tel_mod._TELEMETRY_SERVICE_INSTANCE = None
        except Exception:
            pass

    def _clear_default_session_operational_tables() -> None:
        if _DEFAULT_SESSION_DB is None or not _DEFAULT_SESSION_DB.exists():
            return
        try:
            conn = _ORIG_SQLITE_CONNECT(str(_DEFAULT_SESSION_DB))
            try:
                for table in (
                    "anomaly_records",
                    "alert_records",
                    "telemetry_records",
                    "rul_predictions",
                    "sensors",
                    "assets",
                ):
                    conn.execute(f"DELETE FROM {table};")
                conn.commit()
            except sqlite3.OperationalError:
                pass
            finally:
                conn.close()
        except Exception:
            pass

    os.environ.pop("DATABASE_URL", None)
    os.environ.pop("VERCEL_ENV", None)
    _restore_default_if_needed()
    reset_db_engine()
    reset_auth_service()
    _reset_operational_service_singletons()
    _clear_default_session_operational_tables()
    try:
        yield
    finally:
        os.environ.pop("DATABASE_URL", None)
        os.environ.pop("VERCEL_ENV", None)
        _reset_operational_service_singletons()
        _clear_default_session_operational_tables()
        if _DEFAULT_SESSION_DB is not None:
            current = os.environ.get("DATABASE_PATH")
            if not current:
                os.environ["DATABASE_PATH"] = str(_DEFAULT_SESSION_DB)
            else:
                for candidate in _extract_candidate_paths(current):
                    if candidate in _FORBIDDEN_PATHS:
                        os.environ["DATABASE_PATH"] = str(_DEFAULT_SESSION_DB)
                        break
        reset_db_engine()
        reset_auth_service()
        # Verify active path post-test is still isolated
        assert_not_production_db(get_database_path(), source="autouse_post_test")
