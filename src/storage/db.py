"""
Production Database Storage Layer (Stage 4D / Stage 5B.3.6A).
Provides dual-backend relational persistence:
- Local development and automated tests: SQLite (WAL mode)
- Production (Vercel + Neon): PostgreSQL via Psycopg 3 (stateless per-operation connections)

Preserves the repository pattern abstraction, transactions, and return contracts
across both SQLite and PostgreSQL without global SQL string mutation.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse, urlunparse

from src.storage.postgres_schema import (
    REQUIRED_APPLICATION_TABLES,
    SchemaIncompatibleError,
    _row_value,
    validate_postgres_schema,
)

try:
    import psycopg
    from psycopg.rows import dict_row as _pg_dict_row
except ImportError:  # pragma: no cover
    psycopg = None  # type: ignore[assignment]
    _pg_dict_row = None


DATABASE_FILE = Path(os.environ.get("DATABASE_PATH", "data/production_maintenance.db"))


class DatabaseConfigurationError(RuntimeError):
    """Raised when production database configuration is missing or invalid."""


def is_vercel_production_environment() -> bool:
    """Returns True when Vercel's system variable VERCEL_ENV equals 'production'."""
    return os.environ.get("VERCEL_ENV", "").strip().lower() == "production"


def is_production_environment() -> bool:
    """
    Returns True when production mode is active via:
    - ENVIRONMENT in ('production', 'prod')
    - IS_PRODUCTION in ('true', '1')
    - VERCEL_ENV == 'production'
    """
    return (
        os.environ.get("ENVIRONMENT", "").strip().lower() in ("production", "prod")
        or os.environ.get("IS_PRODUCTION", "").strip().lower() in ("true", "1")
        or is_vercel_production_environment()
    )


def get_database_path() -> Path:
    """Resolves the active SQLite database file path dynamically from environment or default."""
    return Path(os.environ.get("DATABASE_PATH", "data/production_maintenance.db"))


def get_database_url() -> Optional[str]:
    """Resolves the configured DATABASE_URL dynamically from environment, or None if unset/empty."""
    raw = os.environ.get("DATABASE_URL", "").strip()
    return raw if raw else None


def redact_database_url(url: Optional[str]) -> str:
    """Returns a credential-safe database URI representation for logs and diagnostics."""
    if not url:
        return "<unset>"
    try:
        parsed = urlparse(url.strip())
        if not parsed.scheme or not parsed.hostname:
            return "<redacted-database-url>"
        port_part = f":{parsed.port}" if parsed.port else ""
        return f"{parsed.scheme}://***@{parsed.hostname}{port_part}{parsed.path or ''}"
    except Exception:
        return "<redacted-database-url>"


def validate_postgres_url(url: Optional[str]) -> str:
    """
    Validates that `url` is a well-formed PostgreSQL connection URI without leaking credentials.
    Normalizes `postgres://` to `postgresql://` for Psycopg 3 compatibility.
    """
    if url is None or not str(url).strip():
        raise DatabaseConfigurationError(
            "Production startup aborted: DATABASE_URL is missing. "
            "A valid PostgreSQL connection URL is required when running in production "
            "(ENVIRONMENT=production, IS_PRODUCTION=true, or VERCEL_ENV=production); "
            "SQLite fallback is disabled."
        )

    raw = str(url).strip()
    if any(ch.isspace() for ch in raw):
        raise DatabaseConfigurationError(
            "Invalid DATABASE_URL: PostgreSQL connection string must not contain whitespace."
        )

    parsed = urlparse(raw)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("postgresql", "postgres"):
        raise DatabaseConfigurationError(
            f"Invalid DATABASE_URL scheme '{scheme or 'none'}': expected 'postgresql://' or 'postgres://'."
        )

    if not parsed.hostname:
        raise DatabaseConfigurationError(
            "Invalid DATABASE_URL: missing PostgreSQL host."
        )
    if not (parsed.path or "").lstrip("/"):
        raise DatabaseConfigurationError(
            "Invalid DATABASE_URL: missing PostgreSQL database name in path."
        )

    if scheme == "postgres":
        return urlunparse(("postgresql", parsed.netloc, parsed.path, parsed.params, parsed.query, parsed.fragment))
    return raw


def verify_volume_permissions(storage_dir: Path) -> None:
    """
    Non-destructive SQLite storage permission probe.
    Verifies that the target directory can be created (if missing) and written to
    by creating, writing, and deleting an actual temporary probe file.
    """
    try:
        storage_dir.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        raise PermissionError(
            f"Storage directory '{storage_dir}' cannot be created or accessed: {e}"
        )

    probe_file = storage_dir / f".write_probe_{os.getpid()}_{int(datetime.now(timezone.utc).timestamp() * 1000)}"
    try:
        probe_file.write_text("probe")
        probe_file.unlink()
    except Exception as e:
        uid_str = str(os.getuid()) if hasattr(os, "getuid") else "unknown"
        raise PermissionError(
            f"Storage directory '{storage_dir}' is not writable by current process (UID {uid_str}): {e}. "
            "Persistent volume mount must grant write access to container user UID 10001."
        )


class _ManagedConnection:
    """
    Context-managed wrapper ensuring deterministic transaction commit/rollback
    and connection closure on exit for both SQLite and Psycopg 3 connections.
    """

    def __init__(self, conn: Any, backend: str) -> None:
        self._conn = conn
        self.backend = backend

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)

    def __enter__(self) -> Any:
        if hasattr(self._conn, "__enter__"):
            return self._conn.__enter__()
        return self._conn

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Any:
        try:
            if hasattr(self._conn, "__exit__"):
                return self._conn.__exit__(exc_type, exc_val, exc_tb)
            if exc_type is None:
                self._conn.commit()
            else:
                self._conn.rollback()
            return False
        finally:
            try:
                if not getattr(self._conn, "closed", False):
                    self._conn.close()
            except Exception:
                pass


def _resolve_backend_target(
    db_path: Optional[Path] = None,
    database_url: Optional[str] = None,
) -> Tuple[str, Optional[Path], Optional[str]]:
    """
    Determines the active database backend ('postgresql' or 'sqlite') and its target.
    Production strictly requires a valid PostgreSQL DATABASE_URL with no SQLite fallback.
    """
    is_prod = is_production_environment()
    explicit_url = database_url.strip() if isinstance(database_url, str) and database_url.strip() else None
    env_url = get_database_url()

    if is_prod:
        normalized_url = validate_postgres_url(explicit_url or env_url)
        return "postgresql", None, normalized_url

    if explicit_url is not None or (db_path is None and env_url is not None):
        normalized_url = validate_postgres_url(explicit_url or env_url)
        return "postgresql", None, normalized_url

    resolved_path = Path(db_path) if db_path else get_database_path()
    return "sqlite", resolved_path, None


def get_expected_database_identity(
    db_path: Optional[Path] = None,
    database_url: Optional[str] = None,
) -> Tuple[str, str]:
    """Returns canonical (backend, target) identity for singleton alignment checks."""
    backend, sqlite_path, pg_url = _resolve_backend_target(db_path=db_path, database_url=database_url)
    if backend == "postgresql":
        return ("postgresql", pg_url or "")
    assert sqlite_path is not None
    return ("sqlite", str(sqlite_path.resolve(strict=False)))


def get_safe_startup_diagnostics(
    *,
    db_path: Optional[Path] = None,
    database_url: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Returns strictly sanitized, credential-free runtime environment diagnostics for
    startup logging. Never exposes DATABASE_URL values, passwords, or secrets.
    """
    env_raw = os.environ.get("ENVIRONMENT")
    env_present = bool(env_raw is not None and env_raw.strip())

    vercel_env_raw = os.environ.get("VERCEL_ENV")
    vercel_env_present = bool(vercel_env_raw is not None and vercel_env_raw.strip())
    vercel_env_value = vercel_env_raw.strip() if vercel_env_present else None

    effective_url = database_url if database_url is not None else get_database_url()
    database_url_present = bool(effective_url and effective_url.strip())

    try:
        selected_backend, _, _ = _resolve_backend_target(
            db_path=db_path,
            database_url=database_url,
        )
    except DatabaseConfigurationError:
        selected_backend = "none (fail-closed)"

    return {
        "vercel_production_detected": is_vercel_production_environment(),
        "environment_present": env_present,
        "vercel_env_present": vercel_env_present,
        "vercel_env": vercel_env_value,
        "database_url_present": database_url_present,
        "selected_backend": selected_backend,
    }


class DatabaseEngine:
    """
    Stateless dual-backend database engine configuration & connection factory.
    - For SQLite (local dev/tests): opens WAL-mode connections with foreign keys enabled.
    - For PostgreSQL (Neon/Vercel production): opens fresh short-lived Psycopg 3
      connections per operation with no cached live connections across serverless invocations.
    """

    def __init__(
        self,
        db_path: Optional[Path] = None,
        auto_init: Optional[bool] = None,
        require_existing: bool = False,
        database_url: Optional[str] = None,
    ) -> None:
        backend, resolved_path, resolved_url = _resolve_backend_target(
            db_path=db_path,
            database_url=database_url,
        )
        self.backend: str = backend
        self.db_path: Optional[Path] = resolved_path
        self.database_url: Optional[str] = resolved_url

        if self.backend == "postgresql":
            # PostgreSQL schema creation & user seeding are explicit CLI operations,
            # never executed automatically on FastAPI cold starts.
            self.auto_init = False
            self.require_existing = True if is_production_environment() else require_existing
            return

        is_prod = is_production_environment()
        if auto_init is None:
            self.auto_init = not is_prod
        else:
            self.auto_init = auto_init

        self.require_existing = require_existing or (is_prod and not self.auto_init)

        assert self.db_path is not None
        if self.require_existing and not self.auto_init:
            if not self.db_path.exists():
                raise FileNotFoundError(
                    f"Database file not found at configured path: '{self.db_path}'. "
                    "Production startup aborted: Missing persistent database. "
                    "First-time database initialisation must be executed explicitly."
                )

        if self.auto_init:
            verify_volume_permissions(self.db_path.parent)
            self._init_db()

    @property
    def is_postgres(self) -> bool:
        return self.backend == "postgresql"

    @property
    def is_sqlite(self) -> bool:
        return self.backend == "sqlite"

    def target_identity(self) -> Tuple[str, str]:
        if self.backend == "postgresql":
            return ("postgresql", self.database_url or "")
        assert self.db_path is not None
        return ("sqlite", str(self.db_path.resolve(strict=False)))

    def _connect_postgres(self, read_only: bool = False) -> Any:
        if psycopg is None or _pg_dict_row is None:
            raise DatabaseConfigurationError(
                "PostgreSQL driver unavailable: install 'psycopg[binary]>=3.2.0'."
            )
        if not self.database_url:
            raise DatabaseConfigurationError("PostgreSQL DATABASE_URL is not configured.")

        connect_kwargs: Dict[str, Any] = {
            "autocommit": False,
            "connect_timeout": 10,
            "prepare_threshold": None,  # Required for Neon PgBouncer transaction pooler compatibility
            "row_factory": _pg_dict_row,
        }
        parsed = urlparse(self.database_url)
        query_params = {k.lower(): v for k, v in parse_qs(parsed.query).items()}
        if "sslmode" not in query_params and (parsed.hostname or "").lower() not in (
            "localhost",
            "127.0.0.1",
            "::1",
        ):
            connect_kwargs["sslmode"] = "require"

        conn = psycopg.connect(self.database_url, **connect_kwargs)
        if read_only:
            try:
                conn.execute("SET TRANSACTION READ ONLY;")
            except Exception:
                conn.close()
                raise
        return conn

    def get_connection(self, read_only: bool = False) -> _ManagedConnection:
        if self.backend == "postgresql":
            conn = self._connect_postgres(read_only=read_only)
            return _ManagedConnection(conn, backend="postgresql")

        assert self.db_path is not None
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            check_same_thread=False,
            isolation_level=None,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 10000;")
        if read_only:
            conn.execute("PRAGMA query_only = ON;")
        return _ManagedConnection(conn, backend="sqlite")

    def _init_db(self) -> None:
        if self.backend != "sqlite":
            raise RuntimeError(
                "PostgreSQL schema must be initialized via the explicit migration CLI, not _init_db()."
            )

        with self.get_connection() as conn:
            cursor = conn.cursor()

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    applied_at TEXT NOT NULL
                );
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS assets (
                    asset_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    asset_type TEXT NOT NULL,
                    criticality TEXT NOT NULL,
                    location TEXT NOT NULL,
                    status TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS sensors (
                    sensor_id TEXT PRIMARY KEY,
                    asset_id TEXT NOT NULL,
                    sensor_type TEXT NOT NULL,
                    sampling_rate_hz REAL NOT NULL,
                    engineering_unit TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (asset_id) REFERENCES assets(asset_id) ON DELETE CASCADE
                );
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS telemetry_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sensor_id TEXT NOT NULL,
                    asset_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    feature_json TEXT NOT NULL,
                    data_quality_flag TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (sensor_id) REFERENCES sensors(sensor_id) ON DELETE CASCADE
                );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_telemetry_sensor_ts ON telemetry_records (sensor_id, timestamp);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_telemetry_asset_ts ON telemetry_records (asset_id, timestamp);")

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS alert_records (
                    alert_id TEXT PRIMARY KEY,
                    asset_id TEXT NOT NULL,
                    sensor_id TEXT,
                    severity TEXT NOT NULL,
                    status TEXT NOT NULL,
                    triggered_value REAL NOT NULL,
                    threshold_value REAL NOT NULL,
                    message TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    resolved_at TEXT,
                    acknowledged_by TEXT,
                    resolution_notes TEXT,
                    FOREIGN KEY (asset_id) REFERENCES assets(asset_id) ON DELETE CASCADE
                );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_alerts_asset ON alert_records (asset_id, status);")

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    user_id TEXT,
                    action TEXT NOT NULL,
                    resource_type TEXT NOT NULL,
                    resource_id TEXT,
                    client_ip TEXT NOT NULL,
                    status_code INTEGER NOT NULL,
                    details_json TEXT NOT NULL
                );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_logs (timestamp);")

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    username TEXT UNIQUE NOT NULL,
                    email TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    salt TEXT NOT NULL,
                    role TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    last_login_at TEXT
                );
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS revoked_tokens (
                    jti TEXT PRIMARY KEY,
                    token_hash TEXT NOT NULL,
                    revoked_at TEXT NOT NULL,
                    expires_at REAL NOT NULL
                );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_revoked_tokens_exp ON revoked_tokens (expires_at);")

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS rul_predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    asset_id TEXT NOT NULL,
                    prediction_timestamp TEXT NOT NULL,
                    rul_hours REAL NOT NULL,
                    lower_bound_hours REAL NOT NULL,
                    upper_bound_hours REAL NOT NULL,
                    health_index REAL NOT NULL,
                    degradation_stage TEXT NOT NULL,
                    confidence_level REAL NOT NULL,
                    provenance_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (asset_id) REFERENCES assets(asset_id) ON DELETE CASCADE
                );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_rul_asset ON rul_predictions (asset_id, prediction_timestamp);")

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS anomaly_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    anomaly_id TEXT UNIQUE NOT NULL,
                    asset_id TEXT NOT NULL,
                    sensor_id TEXT NOT NULL,
                    window_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    anomaly_score REAL NOT NULL,
                    anomaly_level TEXT NOT NULL,
                    contributing_features_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (asset_id) REFERENCES assets(asset_id) ON DELETE CASCADE
                );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_anomalies_asset ON anomaly_records (asset_id, timestamp);")

            cursor.execute("""
                INSERT OR IGNORE INTO schema_migrations (version, name, applied_at)
                VALUES (1, '001_initial_production_schema', ?);
            """, (datetime.now(timezone.utc).isoformat(),))

    def check_database_health(self, deep_check: bool = False) -> Dict[str, Any]:
        """
        Verifies database connectivity, required tables, schema version, and read operations.
        Never exposes credentials or writes to local disk.
        """
        if self.backend == "postgresql":
            with self.get_connection(read_only=True) as conn:
                summary = validate_postgres_schema(conn, strict_version=True)
                if deep_check:
                    conn.execute("SELECT 1 AS ok;").fetchone()
            return {
                "status": "HEALTHY",
                "backend": "postgresql",
                "db_path": None,
                "tables_found": summary["tables_found"],
                "schema_version": summary["latest_version"],
                "user_count": summary["user_count"],
                "deep_check": deep_check,
            }

        assert self.db_path is not None
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database file does not exist at '{self.db_path}'")

        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            existing_tables = {row[0] for row in cursor.fetchall()}
            missing_tables = [t for t in REQUIRED_APPLICATION_TABLES if t not in existing_tables]
            if missing_tables:
                raise RuntimeError(f"Database schema incomplete. Missing tables: {missing_tables}")

            cursor.execute("SELECT count(*) AS user_count FROM users;")
            row = cursor.fetchone()
            user_count = int(_row_value(row, "user_count", 0))

            if deep_check:
                cursor.execute("PRAGMA quick_check;")
                qc_row = cursor.fetchone()
                qc_result = qc_row[0] if qc_row else "error"
                if qc_result != "ok":
                    raise RuntimeError(f"SQLite PRAGMA quick_check integrity failure: {qc_result}")

            return {
                "status": "HEALTHY",
                "backend": "sqlite",
                "db_path": str(self.db_path),
                "tables_found": len(existing_tables),
                "user_count": user_count,
                "deep_check": deep_check,
            }


_ENGINE: Optional[DatabaseEngine] = None


def get_db_engine(
    db_path: Optional[Path] = None,
    auto_init: Optional[bool] = None,
    require_existing: bool = False,
    database_url: Optional[str] = None,
) -> DatabaseEngine:
    """
    Returns the active DatabaseEngine configuration singleton.
    No live database connections are cached inside DatabaseEngine across requests.
    """
    global _ENGINE
    expected_identity = get_expected_database_identity(
        db_path=db_path,
        database_url=database_url,
    )
    if _ENGINE is None or _ENGINE.target_identity() != expected_identity:
        _ENGINE = DatabaseEngine(
            db_path=db_path,
            auto_init=auto_init,
            require_existing=require_existing,
            database_url=database_url,
        )
    return _ENGINE


def reset_db_engine() -> None:
    """Resets the global database engine singleton (for testing isolation)."""
    global _ENGINE
    _ENGINE = None


def init_production_database(db_path: Optional[Path] = None) -> DatabaseEngine:
    """
    Explicit first-time SQLite database provisioning procedure for local/container SQLite setups.
    Not applicable when running in production PostgreSQL mode.
    """
    if is_production_environment():
        raise DatabaseConfigurationError(
            "SQLite init_production_database() cannot run in ENVIRONMENT=production; "
            "use the PostgreSQL migration CLI (python -m src.storage.postgres_bootstrap) instead."
        )
    target_path = Path(db_path) if db_path else get_database_path()
    verify_volume_permissions(target_path.parent)
    engine = DatabaseEngine(db_path=target_path, auto_init=True)
    return engine


def backup_database(
    dest_path: Path,
    source_engine: Optional[DatabaseEngine] = None,
    overwrite: bool = False,
) -> Path:
    """
    Safe SQLite online backup procedure using sqlite3.Connection.backup().
    SQLite-only operation; raises clearly if invoked against PostgreSQL.
    """
    engine = source_engine or get_db_engine()
    if engine.backend != "sqlite" or engine.db_path is None:
        raise RuntimeError(
            "SQLite online backup_database() is only supported for SQLite backends; "
            "use Neon snapshots or pg_dump for PostgreSQL."
        )

    if not engine.db_path.exists():
        raise FileNotFoundError(f"Cannot backup non-existent database: '{engine.db_path}'")

    source_resolved = engine.db_path.resolve()
    dest_path = Path(dest_path)
    dest_resolved = dest_path.resolve()

    if dest_resolved == source_resolved:
        raise ValueError(
            f"Collision detected: Backup destination path '{dest_path}' resolves to the "
            f"active live database path '{engine.db_path}'. Cannot overwrite live source database."
        )

    if dest_path.exists() and not overwrite:
        raise FileExistsError(
            f"Backup destination file already exists: '{dest_path}'. "
            "Set overwrite=True to explicitly permit replacing an existing backup."
        )

    dest_path.parent.mkdir(parents=True, exist_ok=True)

    with engine.get_connection() as src_conn:
        dest_conn = sqlite3.connect(str(dest_path))
        try:
            src_conn.backup(dest_conn, pages=100, sleep=0.01)
        finally:
            dest_conn.close()

    return dest_path


# -------------------------------------------------------------
# Dialect-Aware Repositories
# -------------------------------------------------------------

class _BaseRepository:
    """Shared dialect-aware repository helper."""

    def __init__(self, engine: Optional[DatabaseEngine] = None) -> None:
        self.engine = engine or get_db_engine()

    @property
    def _is_pg(self) -> bool:
        return self.engine.backend == "postgresql"

    @property
    def _ph(self) -> str:
        return "%s" if self._is_pg else "?"


class AssetRepository(_BaseRepository):
    def upsert(
        self,
        asset_id: str,
        name: str,
        asset_type: str,
        criticality: str,
        location: str,
        status: str,
        metadata: Dict[str, Any],
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        ph = self._ph
        sql = f"""
            INSERT INTO assets (asset_id, name, asset_type, criticality, location, status, metadata_json, created_at, updated_at)
            VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph})
            ON CONFLICT (asset_id) DO UPDATE SET
                name = EXCLUDED.name,
                asset_type = EXCLUDED.asset_type,
                criticality = EXCLUDED.criticality,
                location = EXCLUDED.location,
                status = EXCLUDED.status,
                metadata_json = EXCLUDED.metadata_json,
                updated_at = EXCLUDED.updated_at;
        """
        params = (asset_id, name, asset_type, criticality, location, status, json.dumps(metadata), now, now)
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql, params)

    def get(self, asset_id: str) -> Optional[Dict[str, Any]]:
        ph = self._ph
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(f"SELECT * FROM assets WHERE asset_id = {ph};", (asset_id,))
            row = cursor.fetchone()
            if not row:
                return None
            res = dict(row)
            res["metadata"] = json.loads(res["metadata_json"])
            return res

    def list_all(self) -> List[Dict[str, Any]]:
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM assets ORDER BY asset_id ASC;")
            rows = cursor.fetchall()
            results = []
            for row in rows:
                item = dict(row)
                item["metadata"] = json.loads(item["metadata_json"])
                results.append(item)
            return results


class SensorRepository(_BaseRepository):
    def upsert(
        self,
        sensor_id: str,
        asset_id: str,
        sensor_type: str,
        sampling_rate_hz: float,
        engineering_unit: str,
        status: str,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        ph = self._ph
        sql = f"""
            INSERT INTO sensors (sensor_id, asset_id, sensor_type, sampling_rate_hz, engineering_unit, status, created_at)
            VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph})
            ON CONFLICT (sensor_id) DO UPDATE SET
                asset_id = EXCLUDED.asset_id,
                sensor_type = EXCLUDED.sensor_type,
                sampling_rate_hz = EXCLUDED.sampling_rate_hz,
                engineering_unit = EXCLUDED.engineering_unit,
                status = EXCLUDED.status;
        """
        params = (sensor_id, asset_id, sensor_type, sampling_rate_hz, engineering_unit, status, now)
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql, params)

    def get(self, sensor_id: str) -> Optional[Dict[str, Any]]:
        ph = self._ph
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(f"SELECT * FROM sensors WHERE sensor_id = {ph};", (sensor_id,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def list_by_asset(self, asset_id: str) -> List[Dict[str, Any]]:
        ph = self._ph
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(f"SELECT * FROM sensors WHERE asset_id = {ph} ORDER BY sensor_id ASC;", (asset_id,))
            return [dict(r) for r in cursor.fetchall()]


class TelemetryRepository(_BaseRepository):
    def record_feature(
        self,
        sensor_id: str,
        asset_id: str,
        timestamp: str,
        features: Dict[str, Any],
        data_quality_flag: str = "GOOD",
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        ph = self._ph
        params = (sensor_id, asset_id, timestamp, json.dumps(features), data_quality_flag, now)
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            if self._is_pg:
                cursor.execute(
                    f"""
                    INSERT INTO telemetry_records (sensor_id, asset_id, timestamp, feature_json, data_quality_flag, created_at)
                    VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph})
                    RETURNING id;
                    """,
                    params,
                )
                row = cursor.fetchone()
                return int(_row_value(row, "id", 0)) if row is not None else 0

            cursor.execute(
                f"""
                INSERT INTO telemetry_records (sensor_id, asset_id, timestamp, feature_json, data_quality_flag, created_at)
                VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph});
                """,
                params,
            )
            return int(cursor.lastrowid or 0)

    def get_recent(self, asset_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        ph = self._ph
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                f"""
                SELECT * FROM telemetry_records WHERE asset_id = {ph}
                ORDER BY timestamp DESC, id DESC LIMIT {ph};
                """,
                (asset_id, limit),
            )
            rows = cursor.fetchall()
            results = []
            for row in rows:
                item = dict(row)
                item["features"] = json.loads(item["feature_json"])
                results.append(item)
            return results


class AlertRepository(_BaseRepository):
    def insert(
        self,
        alert_id: str,
        asset_id: str,
        sensor_id: Optional[str],
        severity: str,
        status: str,
        triggered_value: float,
        threshold_value: float,
        message: str,
        created_at: Optional[str] = None,
    ) -> None:
        now = created_at or datetime.now(timezone.utc).isoformat()
        ph = self._ph
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                f"""
                INSERT INTO alert_records (alert_id, asset_id, sensor_id, severity, status, triggered_value, threshold_value, message, created_at)
                VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph});
                """,
                (alert_id, asset_id, sensor_id, severity, status, triggered_value, threshold_value, message, now),
            )

    def upsert(
        self,
        alert_id: str,
        asset_id: str,
        sensor_id: Optional[str],
        severity: str,
        status: str,
        triggered_value: float,
        threshold_value: float,
        message: str,
        created_at: Optional[str] = None,
        resolved_at: Optional[str] = None,
        acknowledged_by: Optional[str] = None,
        resolution_notes: Optional[str] = None,
    ) -> None:
        now = created_at or datetime.now(timezone.utc).isoformat()
        ph = self._ph
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                f"""
                INSERT INTO alert_records (
                    alert_id, asset_id, sensor_id, severity, status,
                    triggered_value, threshold_value, message, created_at,
                    resolved_at, acknowledged_by, resolution_notes
                ) VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph})
                ON CONFLICT (alert_id) DO UPDATE SET
                    severity = EXCLUDED.severity,
                    status = EXCLUDED.status,
                    triggered_value = EXCLUDED.triggered_value,
                    message = EXCLUDED.message,
                    resolved_at = COALESCE(EXCLUDED.resolved_at, alert_records.resolved_at),
                    acknowledged_by = COALESCE(EXCLUDED.acknowledged_by, alert_records.acknowledged_by),
                    resolution_notes = COALESCE(EXCLUDED.resolution_notes, alert_records.resolution_notes);
                """,
                (
                    alert_id,
                    asset_id,
                    sensor_id,
                    severity,
                    status,
                    triggered_value,
                    threshold_value,
                    message,
                    now,
                    resolved_at,
                    acknowledged_by,
                    resolution_notes,
                ),
            )

    def get(self, alert_id: str) -> Optional[Dict[str, Any]]:
        ph = self._ph
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(f"SELECT * FROM alert_records WHERE alert_id = {ph};", (alert_id,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def update_status(
        self,
        alert_id: str,
        new_status: str,
        acknowledged_by: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> bool:
        resolved_at = datetime.now(timezone.utc).isoformat() if new_status in ("RESOLVED", "CLOSED") else None
        ph = self._ph
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                f"""
                UPDATE alert_records
                SET status = {ph}, acknowledged_by = COALESCE({ph}, acknowledged_by),
                    resolution_notes = COALESCE({ph}, resolution_notes),
                    resolved_at = COALESCE({ph}, resolved_at)
                WHERE alert_id = {ph};
                """,
                (new_status, acknowledged_by, notes, resolved_at, alert_id),
            )
            return max(int(cursor.rowcount or 0), 0) > 0

    def list_alerts(
        self,
        asset_id: Optional[str] = None,
        active_only: bool = False,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        ph = self._ph
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            query = "SELECT * FROM alert_records WHERE 1=1"
            params: List[Any] = []
            if asset_id:
                query += f" AND asset_id = {ph}"
                params.append(asset_id)
            if active_only:
                query += " AND status IN ('CREATED', 'ACKNOWLEDGED', 'INVESTIGATING')"
            query += f" ORDER BY created_at DESC LIMIT {ph}"
            params.append(limit)

            cursor.execute(query, tuple(params))
            return [dict(r) for r in cursor.fetchall()]


class AuditRepository(_BaseRepository):
    def record(
        self,
        request_id: str,
        action: str,
        resource_type: str,
        client_ip: str,
        status_code: int,
        user_id: Optional[str] = None,
        resource_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        ph = self._ph
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                f"""
                INSERT INTO audit_logs (request_id, timestamp, user_id, action, resource_type, resource_id, client_ip, status_code, details_json)
                VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph});
                """,
                (request_id, now, user_id, action, resource_type, resource_id, client_ip, status_code, json.dumps(details or {})),
            )

    def list_recent(self, limit: int = 100) -> List[Dict[str, Any]]:
        ph = self._ph
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(f"SELECT * FROM audit_logs ORDER BY timestamp DESC, id DESC LIMIT {ph};", (limit,))
            rows = cursor.fetchall()
            results = []
            for row in rows:
                item = dict(row)
                item["details"] = json.loads(item["details_json"])
                results.append(item)
            return results


class UserRepository(_BaseRepository):
    def create(
        self,
        user_id: str,
        username: str,
        email: str,
        password_hash: str,
        salt: str,
        role: str,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        ph = self._ph
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                f"""
                INSERT INTO users (user_id, username, email, password_hash, salt, role, is_active, created_at)
                VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, 1, {ph});
                """,
                (user_id, username, email, password_hash, salt, role, now),
            )

    def get_by_username(self, username: str) -> Optional[Dict[str, Any]]:
        ph = self._ph
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(f"SELECT * FROM users WHERE username = {ph};", (username,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def get_by_id(self, user_id: str) -> Optional[Dict[str, Any]]:
        ph = self._ph
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(f"SELECT * FROM users WHERE user_id = {ph};", (user_id,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def update_last_login(self, user_id: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        ph = self._ph
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(f"UPDATE users SET last_login_at = {ph} WHERE user_id = {ph};", (now, user_id))

    def update_password(self, user_id: str, password_hash: str, salt: str) -> None:
        """Updates user password hash and salt (e.g. during work-factor migration or password change)."""
        ph = self._ph
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                f"UPDATE users SET password_hash = {ph}, salt = {ph} WHERE user_id = {ph};",
                (password_hash, salt, user_id),
            )

    def list_all(self) -> List[Dict[str, Any]]:
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT user_id, username, email, role, is_active, created_at, last_login_at FROM users ORDER BY created_at ASC;")
            return [dict(r) for r in cursor.fetchall()]


class TokenRevocationRepository(_BaseRepository):
    """Durable token revocation persistence across process restarts and serverless invocations."""

    def revoke(self, jti: str, token_hash: str, expires_at: float) -> None:
        now = datetime.now(timezone.utc).isoformat()
        ph = self._ph
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            if self._is_pg:
                cursor.execute(
                    f"""
                    INSERT INTO revoked_tokens (jti, token_hash, revoked_at, expires_at)
                    VALUES ({ph}, {ph}, {ph}, {ph})
                    ON CONFLICT (jti) DO UPDATE SET
                        token_hash = EXCLUDED.token_hash,
                        revoked_at = EXCLUDED.revoked_at,
                        expires_at = EXCLUDED.expires_at;
                    """,
                    (jti, token_hash, now, expires_at),
                )
            else:
                cursor.execute(
                    f"""
                    INSERT OR REPLACE INTO revoked_tokens (jti, token_hash, revoked_at, expires_at)
                    VALUES ({ph}, {ph}, {ph}, {ph});
                    """,
                    (jti, token_hash, now, expires_at),
                )

    def is_revoked(self, jti: str, token_hash: Optional[str] = None) -> bool:
        ph = self._ph
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            if token_hash:
                cursor.execute(
                    f"SELECT 1 AS revoked FROM revoked_tokens WHERE jti = {ph} OR token_hash = {ph} LIMIT 1;",
                    (jti, token_hash),
                )
            else:
                cursor.execute(
                    f"SELECT 1 AS revoked FROM revoked_tokens WHERE jti = {ph} LIMIT 1;",
                    (jti,),
                )
            return cursor.fetchone() is not None

    def prune_expired(self) -> int:
        now_ts = datetime.now(timezone.utc).timestamp()
        ph = self._ph
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(f"DELETE FROM revoked_tokens WHERE expires_at < {ph};", (now_ts,))
            return max(int(cursor.rowcount or 0), 0)


class RULPredictionRepository(_BaseRepository):
    """Durable persistence for RUL prognostics predictions and health indices."""

    def record(
        self,
        asset_id: str,
        rul_hours: float,
        lower_bound: float,
        upper_bound: float,
        health_index: float,
        degradation_stage: str,
        confidence_level: float = 0.80,
        provenance: Optional[Dict[str, Any]] = None,
        prediction_timestamp: Optional[str] = None,
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        ts = prediction_timestamp or now
        ph = self._ph
        params = (
            asset_id,
            ts,
            rul_hours,
            lower_bound,
            upper_bound,
            health_index,
            degradation_stage,
            confidence_level,
            json.dumps(provenance or {}),
            now,
        )
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            if self._is_pg:
                cursor.execute(
                    f"""
                    INSERT INTO rul_predictions (
                        asset_id, prediction_timestamp, rul_hours, lower_bound_hours,
                        upper_bound_hours, health_index, degradation_stage, confidence_level,
                        provenance_json, created_at
                    ) VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph})
                    RETURNING id;
                    """,
                    params,
                )
                row = cursor.fetchone()
                return int(_row_value(row, "id", 0)) if row is not None else 0

            cursor.execute(
                f"""
                INSERT INTO rul_predictions (
                    asset_id, prediction_timestamp, rul_hours, lower_bound_hours,
                    upper_bound_hours, health_index, degradation_stage, confidence_level,
                    provenance_json, created_at
                ) VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph});
                """,
                params,
            )
            return int(cursor.lastrowid or 0)

    def get_latest(self, asset_id: str) -> Optional[Dict[str, Any]]:
        ph = self._ph
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                f"""
                SELECT * FROM rul_predictions
                WHERE asset_id = {ph}
                ORDER BY prediction_timestamp DESC, id DESC
                LIMIT 1;
                """,
                (asset_id,),
            )
            row = cursor.fetchone()
            if not row:
                return None
            res = dict(row)
            if res.get("provenance_json"):
                res["provenance"] = json.loads(res["provenance_json"])
            return res


class AnomalyRepository(_BaseRepository):
    """Durable persistence for evaluated machinery anomalies and feature deviations."""

    def record(
        self,
        anomaly_id: str,
        asset_id: str,
        sensor_id: str,
        window_id: str,
        timestamp: str,
        anomaly_score: float,
        anomaly_level: str,
        contributing_features: Optional[List[Dict[str, Any]]] = None,
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        ph = self._ph
        params = (
            anomaly_id,
            asset_id,
            sensor_id,
            window_id,
            timestamp,
            anomaly_score,
            anomaly_level,
            json.dumps(contributing_features or []),
            now,
        )
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            if self._is_pg:
                cursor.execute(
                    f"""
                    INSERT INTO anomaly_records (
                        anomaly_id, asset_id, sensor_id, window_id, timestamp,
                        anomaly_score, anomaly_level, contributing_features_json, created_at
                    ) VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph})
                    ON CONFLICT (anomaly_id) DO UPDATE SET
                        asset_id = EXCLUDED.asset_id,
                        sensor_id = EXCLUDED.sensor_id,
                        window_id = EXCLUDED.window_id,
                        timestamp = EXCLUDED.timestamp,
                        anomaly_score = EXCLUDED.anomaly_score,
                        anomaly_level = EXCLUDED.anomaly_level,
                        contributing_features_json = EXCLUDED.contributing_features_json,
                        created_at = EXCLUDED.created_at
                    RETURNING id;
                    """,
                    params,
                )
                row = cursor.fetchone()
                return int(_row_value(row, "id", 0)) if row is not None else 0

            cursor.execute(
                f"""
                INSERT OR REPLACE INTO anomaly_records (
                    anomaly_id, asset_id, sensor_id, window_id, timestamp,
                    anomaly_score, anomaly_level, contributing_features_json, created_at
                ) VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph});
                """,
                params,
            )
            return int(cursor.lastrowid or 0)

    def list_by_asset(self, asset_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        ph = self._ph
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                f"""
                SELECT * FROM anomaly_records
                WHERE asset_id = {ph}
                ORDER BY timestamp DESC, id DESC
                LIMIT {ph};
                """,
                (asset_id, limit),
            )
            rows = cursor.fetchall()
            results = []
            for row in rows:
                item = dict(row)
                if item.get("contributing_features_json"):
                    item["contributing_features"] = json.loads(item["contributing_features_json"])
                results.append(item)
            return results
