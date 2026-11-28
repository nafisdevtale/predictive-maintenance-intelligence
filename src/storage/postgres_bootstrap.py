"""
Explicit PostgreSQL Schema Migration & Account Bootstrap CLI (Stage 5B.3.6A).

Intended for one-time / release-time initialization of the production Neon PostgreSQL
database via DATABASE_URL. Never used as the FastAPI Vercel runtime entrypoint.

Usage:
    DATABASE_URL=... BOOTSTRAP_ADMIN_PASSWORD=... BOOTSTRAP_OPERATOR_PASSWORD=... \
        python -m src.storage.postgres_bootstrap

    DATABASE_URL=... python -m src.storage.postgres_bootstrap --check-only
"""

from __future__ import annotations

import argparse
import logging
import os
import re
from typing import Any, Dict, Optional, Sequence

from src.security.auth import (
    AuthService,
    UserRepository,
    validate_production_security_configuration,
)
from src.storage.db import (
    DatabaseEngine,
    get_database_url,
    is_production_environment,
    redact_database_url,
    reset_db_engine,
    validate_postgres_url,
)
from src.storage.postgres_schema import (
    apply_postgres_migrations,
    validate_postgres_schema,
)

logger = logging.getLogger("uvicorn.error")


def check_postgres_read_only(database_url: Optional[str] = None) -> Dict[str, Any]:
    """
    Performs strictly read-only schema and connectivity validation against PostgreSQL
    using DATABASE_URL. Never creates tables, runs migrations, or modifies rows.
    """
    resolved_url = validate_postgres_url(database_url if database_url is not None else get_database_url())
    if is_production_environment():
        validate_production_security_configuration(require_bootstrap_passwords=False)

    engine = DatabaseEngine(database_url=resolved_url, auto_init=False, require_existing=True)
    with engine.get_connection(read_only=True) as conn:
        summary = validate_postgres_schema(conn, strict_version=True)

    return {
        "mode": "check_only",
        "backend": "postgresql",
        "target": redact_database_url(resolved_url),
        "tables_found": summary["tables_found"],
        "schema_version": summary["latest_version"],
        "applied_versions": summary["applied_versions"],
        "user_count": summary["user_count"],
        "accounts_seeded": False,
    }


def bootstrap_postgres_database(
    database_url: Optional[str] = None,
    *,
    check_only: bool = False,
) -> Dict[str, Any]:
    """
    Applies idempotent versioned PostgreSQL migrations, validates the resulting schema,
    and creates initial admin/operator accounts ONLY when the users table is empty.
    Never overwrites existing accounts or populated production data.
    """
    if check_only:
        return check_postgres_read_only(database_url=database_url)

    resolved_url = validate_postgres_url(database_url if database_url is not None else get_database_url())
    if is_production_environment():
        validate_production_security_configuration(require_bootstrap_passwords=False)

    reset_db_engine()
    try:
        engine = DatabaseEngine(database_url=resolved_url, auto_init=False, require_existing=False)
        migration_summary = apply_postgres_migrations(engine)

        user_repo = UserRepository(engine=engine)
        auth_service = AuthService(user_repo=user_repo, auto_seed=False)
        accounts_seeded = auth_service.seed_default_accounts_if_empty()

        health = engine.check_database_health(deep_check=True)
        mode = "bootstrapped" if accounts_seeded else "verified_existing"

        return {
            "mode": mode,
            "backend": "postgresql",
            "target": redact_database_url(resolved_url),
            "tables_found": health["tables_found"],
            "schema_version": migration_summary["latest_version"],
            "applied_versions": migration_summary["applied_versions"],
            "newly_applied": migration_summary["newly_applied"],
            "user_count": health["user_count"],
            "accounts_seeded": accounts_seeded,
        }
    finally:
        reset_db_engine()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Explicit PostgreSQL schema migration and initial account bootstrap CLI."
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate PostgreSQL connectivity and schema read-only without applying migrations or seeding users.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    try:
        result = bootstrap_postgres_database(check_only=args.check_only)
    except Exception as exc:
        safe_msg = re.sub(r"(postgres(?:ql)?://)[^@\s]+@", r"\1***@", str(exc))
        for env_key in ("DATABASE_URL", "BOOTSTRAP_ADMIN_PASSWORD", "BOOTSTRAP_OPERATOR_PASSWORD", "JWT_SECRET_KEY"):
            secret_val = os.environ.get(env_key, "")
            if secret_val and secret_val in safe_msg:
                replacement = redact_database_url(secret_val) if env_key == "DATABASE_URL" else "<REDACTED>"
                safe_msg = safe_msg.replace(secret_val, replacement)
        logger.error("PostgreSQL bootstrap failed (%s): %s", type(exc).__name__, safe_msg)
        return 1

    logger.info(
        "PostgreSQL bootstrap passed: mode=%s backend=%s target=%s schema_version=%s tables=%s users=%s accounts_seeded=%s",
        result["mode"],
        result["backend"],
        result["target"],
        result["schema_version"],
        result["tables_found"],
        result["user_count"],
        result["accounts_seeded"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
