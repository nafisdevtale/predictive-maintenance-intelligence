"""
Production Container Entrypoint & Safe One-Time Database Provisioning (Stage 5B.3.5D).

Handles fail-closed runtime validation for Render / Docker deployments with an attached
persistent disk at /app/data:
- Verifies persistent directory writability by the active non-root UID (UID 10001)
  without ever falling back to ephemeral storage.
- In normal production mode (ALLOW_INITIAL_DB_BOOTSTRAP=false), requires an existing
  verified SQLite database and runs deep integrity checks.
- In explicit initial bootstrap mode (ALLOW_INITIAL_DB_BOOTSTRAP=true), provisions a
  new database only if the target file does not yet exist, refuses to overwrite an
  existing database, verifies required tables and integrity, and seeds initial accounts.
- Resolves runtime PORT (default 8000) and execs Uvicorn with strictly 1 worker.
"""

import argparse
import logging
import os
from pathlib import Path
import sqlite3
import sys
from typing import Any, Dict, Optional, Sequence

from src.security.auth import AuthService, validate_production_security_configuration
from src.storage.db import (
    REQUIRED_APPLICATION_TABLES,
    DatabaseEngine,
    UserRepository,
    get_database_path,
    get_db_engine,
    init_production_database,
    reset_db_engine,
    verify_volume_permissions,
)

logger = logging.getLogger("uvicorn.error")


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("true", "1", "yes")


def is_production_environment() -> bool:
    return (
        os.environ.get("ENVIRONMENT", "").strip().lower() in ("production", "prod")
        or os.environ.get("IS_PRODUCTION", "").strip().lower() in ("true", "1")
    )


def resolve_port(raw_port: Optional[str] = None, default: int = 8000) -> int:
    value = raw_port if raw_port is not None else os.environ.get("PORT", str(default))
    text = str(value).strip()
    if not text:
        return default
    try:
        port = int(text)
    except ValueError as e:
        raise ValueError(f"Invalid PORT configuration '{text}': expected integer in 1..65535.") from e
    if port < 1 or port > 65535:
        raise ValueError(f"Invalid PORT configuration '{port}': must be between 1 and 65535.")
    return port


def check_database_read_only(db_path: Optional[Path] = None) -> Dict[str, Any]:
    """
    Performs strictly read-only validation of an existing database without creating,
    initializing, migrating, seeding, or modifying the target file or storage mount.
    """
    target_db = Path(db_path) if db_path else get_database_path()
    if not target_db.exists() or not target_db.is_file():
        raise FileNotFoundError(
            f"Check-only validation failed: missing persistent database at '{target_db}'."
        )

    if is_production_environment():
        validate_production_security_configuration()

    ro_uri = f"{target_db.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(ro_uri, uri=True, timeout=5.0)
    try:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        existing_tables = {row[0] for row in cursor.fetchall()}
        missing_tables = [t for t in REQUIRED_APPLICATION_TABLES if t not in existing_tables]
        if missing_tables:
            raise RuntimeError(f"Database schema incomplete. Missing tables: {missing_tables}")

        cursor.execute("SELECT count(*) FROM users;")
        user_count = cursor.fetchone()[0]

        cursor.execute("PRAGMA quick_check;")
        qc_row = cursor.fetchone()
        qc_result = qc_row[0] if qc_row else "error"
        if qc_result != "ok":
            raise RuntimeError(f"SQLite PRAGMA quick_check integrity failure: {qc_result}")

        return {
            "mode": "check_only",
            "db_path": str(target_db),
            "tables_found": len(existing_tables),
            "user_count": user_count,
            "uid": os.getuid() if hasattr(os, "getuid") else None,
        }
    finally:
        conn.close()


def prepare_database_for_startup(
    db_path: Optional[Path] = None,
    allow_initial_bootstrap: Optional[bool] = None,
    check_only: bool = False,
) -> Dict[str, Any]:
    """
    Validates mount permissions and enforces fail-closed production DB semantics.
    Never modifies or falls back from the configured DATABASE_PATH.
    When check_only=True, delegates exclusively to check_database_read_only() and
    behaves identically regardless of ALLOW_INITIAL_DB_BOOTSTRAP.
    """
    target_db = Path(db_path) if db_path else get_database_path()
    if check_only:
        return check_database_read_only(db_path=target_db)

    storage_dir = target_db.parent
    is_prod = is_production_environment()
    bootstrap_enabled = (
        _parse_bool_env("ALLOW_INITIAL_DB_BOOTSTRAP", False)
        if allow_initial_bootstrap is None
        else allow_initial_bootstrap
    )

    # Always verify persistent volume availability and write access for active UID first.
    verify_volume_permissions(storage_dir)
    reset_db_engine()

    try:
        if bootstrap_enabled:
            if target_db.exists():
                raise FileExistsError(
                    f"Refusing initial database bootstrap: target database already exists at '{target_db}'. "
                    "Disable ALLOW_INITIAL_DB_BOOTSTRAP (set to 'false' or unset) for normal startup."
                )

            if is_prod:
                validate_production_security_configuration()

            engine = init_production_database(db_path=target_db)
            health = engine.check_database_health(deep_check=True)
            AuthService(user_repo=UserRepository(engine=engine))
            user_health = engine.check_database_health(deep_check=False)

            return {
                "mode": "bootstrapped",
                "db_path": str(target_db),
                "tables_found": health["tables_found"],
                "user_count": user_health["user_count"],
                "uid": os.getuid() if hasattr(os, "getuid") else None,
            }

        if is_prod:
            validate_production_security_configuration()
            engine = DatabaseEngine(db_path=target_db, auto_init=False, require_existing=True)
            health = engine.check_database_health(deep_check=True)
            return {
                "mode": "verified_production",
                "db_path": str(target_db),
                "tables_found": health["tables_found"],
                "user_count": health["user_count"],
                "uid": os.getuid() if hasattr(os, "getuid") else None,
            }

        engine = get_db_engine(db_path=target_db, auto_init=True)
        health = engine.check_database_health(deep_check=False)
        return {
            "mode": "verified_development",
            "db_path": str(target_db),
            "tables_found": health["tables_found"],
            "user_count": health["user_count"],
            "uid": os.getuid() if hasattr(os, "getuid") else None,
        }
    finally:
        reset_db_engine()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Container startup & safe SQLite bootstrap.")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Run strictly read-only database & config validation without creating/modifying DB or starting Uvicorn.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    try:
        port = resolve_port()
        status = prepare_database_for_startup(check_only=args.check_only)
    except Exception as exc:
        logger.error("Startup validation failed: %s", exc)
        return 1

    logger.info(
        "Database startup check passed: mode=%s tables=%s users=%s uid=%s port=%s workers=1",
        status["mode"],
        status["tables_found"],
        status["user_count"],
        status["uid"],
        port,
    )

    if args.check_only:
        return 0

    uvicorn_args = [
        sys.executable,
        "-m",
        "uvicorn",
        "app:app",
        "--host",
        "0.0.0.0",
        "--port",
        str(port),
        "--workers",
        "1",
    ]
    os.execvp(uvicorn_args[0], uvicorn_args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
