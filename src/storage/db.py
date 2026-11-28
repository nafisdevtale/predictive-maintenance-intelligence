"""
Dual-Backend Production Database Storage Layer (Stage 4D / Stage 5B.3.6A).
Supports:
- SQLite (WAL mode) for local development and automated test isolation.
- Neon PostgreSQL via Psycopg 3 (stateless per-unit-of-work connections, no cross-invocation
  live connection caching, PgBouncer-safe prepared statement handling) for production on Vercel.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Dict, Iterator, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from src.storage.postgres_schema import (
    REQUIRED_APPLICATION_TABLES as _REQUIRED_TABLES_LIST,
    SchemaIncompatibleError,
    apply_postgres_migrations_on_connection,
    validate_postgres_schema,
)

DATABASE_FILE = Path(os.environ.get("DATABASE_PATH", "data/production_maintenance.db"))

REQUIRED_APPLICATION_TABLES: List[str] = list(_REQUIRED_TABLES_LIST)


class DatabaseConfigurationError(RuntimeError):
    """Raised when database configuration is missing, invalid, or violates production policy."""


def is_production_environment() -> bool:
    """Returns True when runtime environment explicitly selects production mode."""
    return (
        os.environ.get("ENVIRONMENT", "").strip().lower() in ("production", "prod")
        or os.environ.get("IS_PRODUCTION", "").strip().lower() in ("true", "1")
    )


def get_database_path() -> Path:
    """Resolves the active SQLite database file path dynamically from environment or default."""
    return Path(os.environ.get("DATABASE_PATH", "data/production_maintenance.db"))


def get_database_url() -> Optional[str]:
    """Resolves the configured PostgreSQL DATABASE_URL dynamically from environment."""
    raw = os.environ.get("DATABASE_URL")
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped or None


def redact_database_url(url: Optional[str]) -> str:
    """Returns a credential-free host/database representation safe for logs and health diagnostics."""
    if not url:
        return "<unset>"
    try:
        parsed = urlparse(url.strip())
        scheme = parsed.scheme or "unknown"
        host = parsed.hostname or "<unknown-host>"
        port = f":{parsed.port}" if parsed.port else ""
        db_name = parsed.path.lstrip("/") or "<unknown-db>"
        return f"{scheme}://{host}{port}/{db_name}"
    except Exception:
        return "<invalid-database-url>"


sanitize_database_url = redact_database_url


def validate_postgres_url(url: Optional[str]) -> str:
    """
    Validates that a connection URL is a well-formed PostgreSQL DSN suitable for Psycopg 3.
    Never exposes credentials or passwords in raised exception messages.
    """
    if not url or not isinstance(url, str) or not url.strip():
        raise DatabaseConfigurationError(
            "Invalid PostgreSQL configuration: DATABASE_URL is missing or empty."
        )
    candidate = url.strip()
    try:
        parsed = urlparse(candidate)
    except Exception as exc:
        raise DatabaseConfigurationError(
            "Invalid PostgreSQL configuration: DATABASE_URL could not be parsed."
        ) from exc

    scheme = (parsed.scheme or "").lower()
    if scheme not in ("postgresql", "postgres"):
        raise DatabaseConfigurationError(
            f"Invalid PostgreSQL DATABASE_URL scheme '{scheme or '<empty>'}': "
            "expected 'postgresql://' or 'postgres://'."
        )
    if not parsed.hostname:
        raise DatabaseConfigurationError(
            "Invalid PostgreSQL DATABASE_URL: missing database hostname."
        )
    db_name = (parsed.path or "").lstrip("/")
    if not db_name:
        raise DatabaseConfigurationError(
            "Invalid PostgreSQL DATABASE_URL: missing database name in URL path."
        )
    return candidate


def resolve_database_config(
    db_path: Optional[Path] = None,
    database_url: Optional[str] = None,
    backend: Optional[str] = None,
) -> Tuple[str, Optional[Path], Optional[str]]:
    """
    Deterministically resolves (backend, sqlite_path, postgres_url).

    Policy:
    - In production (ENVIRONMENT=production or IS_PRODUCTION=true), a valid PostgreSQL
      DATABASE_URL is strictly required. SQLite fallback is prohibited and fails closed.
    - In local development / test environments, PostgreSQL is used if DATABASE_URL (or
      backend='postgresql'/'postgres') is configured; otherwise SQLite is retained.
    """
    is_prod = is_production_environment()
    explicit_backend: Optional[str] = None
    if isinstance(backend, str) and backend.strip():
        norm = backend.strip().lower()
        if norm in ("postgres", "postgresql"):
            explicit_backend = "postgresql"
        elif norm == "sqlite":
            explicit_backend = "sqlite"
        else:
            raise DatabaseConfigurationError(
                f"Unsupported database backend '{norm}': expected 'sqlite' or 'postgresql'."
            )

    effective_url = database_url.strip() if isinstance(database_url, str) and database_url.strip() else None
    if effective_url is None and database_url is None:
        effective_url = get_database_url()

    if is_prod:
        if explicit_backend == "sqlite":
            raise DatabaseConfigurationError(
                "Production startup aborted: SQLite backend is disabled when ENVIRONMENT=production. "
                "A valid PostgreSQL DATABASE_URL is required."
            )
        if not effective_url:
            raise DatabaseConfigurationError(
                "Production startup aborted: DATABASE_URL is required when ENVIRONMENT=production. "
                "No fallback to local SQLite or temporary storage is permitted."
            )
        validated_url = validate_postgres_url(effective_url)
        return "postgresql", None, validated_url

    if explicit_backend == "postgresql" or (explicit_backend is None and effective_url is not None):
        if not effective_url:
            raise DatabaseConfigurationError(
                "PostgreSQL backend selected, but DATABASE_URL is missing or empty."
            )
        validated_url = validate_postgres_url(effective_url)
        return "postgresql", None, validated_url

    resolved_path = Path(db_path) if db_path else get_database_path()
    return "sqlite", resolved_path, None


def get_expected_database_identity() -> Tuple[str, Optional[str]]:
    """Returns canonical (backend, target_key) for the active environment."""
    backend, resolved_path, resolved_url = resolve_database_config()
    if backend == "postgresql":
        return ("postgresql", resolved_url)
    assert resolved_path is not None
    return ("sqlite", str(resolved_path.resolve(strict=False)))


def verify_volume_permissions(storage_dir: Path) -> None:
    """
    Non-destructive storage permission probe for SQLite persistent volumes.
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


def _import_psycopg():
    try:
        import psycopg
        from psycopg.rows import dict_row
    except ImportError as exc:
        raise RuntimeError(
            "Psycopg 3 ('psycopg[binary]') is required for PostgreSQL connections."
        ) from exc
    return psycopg, dict_row


class DatabaseEngine:
    """
    Dialect-aware database engine supporting SQLite (local dev/tests) and
    Neon PostgreSQL via Psycopg 3 (serverless production).

    Does NOT cache live database connections across requests or serverless invocations.
    """

    def __init__(
        self,
        db_path: Optional[Path] = None,
        auto_init: Optional[bool] = None,
        require_existing: bool = False,
        database_url: Optional[str] = None,
        backend: Optional[str] = None,
    ) -> None:
        resolved_backend, resolved_path, resolved_url = resolve_database_config(
            db_path=db_path,
            database_url=database_url,
            backend=backend,
        )
        self.backend: str = resolved_backend
        self.db_path: Optional[Path] = resolved_path
        self.database_url: Optional[str] = resolved_url

        is_prod = is_production_environment()
        # Never auto-initialize schema in production or by default on PostgreSQL cold starts.
        if auto_init is None:
            self.auto_init = False if (is_prod or self.backend == "postgresql") else True
        else:
            self.auto_init = auto_init

        self.require_existing = require_existing or (is_prod and not self.auto_init)

        if self.backend == "sqlite":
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
        else:
            # Serverless PostgreSQL: never probe/write local filesystem during startup.
            if self.auto_init:
                self._init_postgres_db()

    @property
    def is_postgres(self) -> bool:
        return self.backend == "postgresql"

    @property
    def is_sqlite(self) -> bool:
        return self.backend == "sqlite"

    def target_identity(self) -> Tuple[str, Optional[str]]:
        if self.is_postgres:
            return ("postgresql", self.database_url)
        assert self.db_path is not None
        return ("sqlite", str(self.db_path.resolve(strict=False)))

    def _connect_postgres(self, read_only: bool = False) -> Any:
        assert self.database_url is not None
        psycopg, dict_row = _import_psycopg()
        parsed = urlparse(self.database_url)
        query_params = parse_qs(parsed.query)

        connect_kwargs: Dict[str, Any] = {
            "row_factory": dict_row,
            # Disable server-side prepared statements for PgBouncer / Neon transaction pooler compatibility
            "prepare_threshold": None,
            "connect_timeout": 10,
            "autocommit": False,
        }
        if (
            is_production_environment()
            and "sslmode" not in query_params
            and parsed.hostname not in ("localhost", "127.0.0.1", "::1")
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

    def get_connection(self, read_only: bool = False) -> Any:
        """
        Opens and returns a fresh database connection (never cached across invocations).
        Prefer `with engine.session() as conn:` for deterministic transaction and close semantics.
        """
        if self.is_postgres:
            return self._connect_postgres(read_only=read_only)

        assert self.db_path is not None
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            check_same_thread=False,
            isolation_level=None,  # Autocommit mode for SQLite WAL concurrency
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 10000;")
        return conn

    @contextmanager
    def session(self, read_only: bool = False) -> Iterator[Any]:
        """
        Deterministic per-operation connection & transaction lifecycle context manager.
        - PostgreSQL: uses psycopg connection context (commits on success, rolls back on error, closes connection).
        - SQLite: yields connection and explicitly closes it in finally block.
        """
        if self.is_postgres:
            with self.get_connection(read_only=read_only) as conn:
                yield conn
        else:
            conn = self.get_connection()
            try:
                yield conn
            finally:
                conn.close()

    def _init_postgres_db(self) -> Dict[str, Any]:
        with self.session(read_only=False) as conn:
            return apply_postgres_migrations_on_connection(conn)

    def _init_db(self) -> None:
        with self.session() as conn:
            cursor = conn.cursor()

            # Migrations tracking table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    applied_at TEXT NOT NULL
                );
            """)

            # 1. Assets Table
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

            # 2. Sensors Table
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

            # 3. Telemetry Feature Records Table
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

            # 4. Alert Records Table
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

            # 5. Audit Log Table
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

            # 6. Users Table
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

            # 7. Revoked Tokens Table (Durable multi-process token revocation)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS revoked_tokens (
                    jti TEXT PRIMARY KEY,
                    token_hash TEXT NOT NULL,
                    revoked_at TEXT NOT NULL,
                    expires_at REAL NOT NULL
                );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_revoked_tokens_exp ON revoked_tokens (expires_at);")

            # 8. RUL Predictions Table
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

            # 9. Anomaly Records Table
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

            # Record baseline migration
            cursor.execute("""
                INSERT OR IGNORE INTO schema_migrations (version, name, applied_at)
                VALUES (1, '001_initial_production_schema', ?);
            """, (datetime.now(timezone.utc).isoformat(),))

    def check_database_health(self, deep_check: bool = False) -> Dict[str, Any]:
        """
        Verifies database connectivity, required tables, and read operations without
        writing to disk or running DDL.
        """
        if self.is_postgres:
            with self.session(read_only=True) as conn:
                info = validate_postgres_schema(conn, strict_version=True)
                return {
                    "status": "HEALTHY",
                    "backend": "postgresql",
                    "db_target": redact_database_url(self.database_url),
                    "tables_found": info["tables_found"],
                    "schema_version": info["latest_version"],
                    "user_count": info["user_count"],
                    "deep_check": deep_check,
                }

        assert self.db_path is not None
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database file does not exist at '{self.db_path}'")

        with self.session() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            existing_tables = {row[0] for row in cursor.fetchall()}
            missing_tables = [t for t in REQUIRED_APPLICATION_TABLES if t not in existing_tables]
            if missing_tables:
                raise RuntimeError(f"Database schema incomplete. Missing tables: {missing_tables}")

            cursor.execute("SELECT count(*) FROM users;")
            user_count = cursor.fetchone()[0]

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
    backend: Optional[str] = None,
) -> DatabaseEngine:
    """
    Returns the active DatabaseEngine configuration wrapper singleton.
    Note: DatabaseEngine never caches live database connections; each operation opens
    and deterministically closes its own connection.
    """
    global _ENGINE
    resolved_backend, resolved_path, resolved_url = resolve_database_config(
        db_path=db_path,
        database_url=database_url,
        backend=backend,
    )
    if (
        _ENGINE is None
        or _ENGINE.backend != resolved_backend
        or _ENGINE.db_path != resolved_path
        or _ENGINE.database_url != resolved_url
    ):
        _ENGINE = DatabaseEngine(
            db_path=resolved_path,
            auto_init=auto_init,
            require_existing=require_existing,
            database_url=resolved_url,
            backend=resolved_backend,
        )
    return _ENGINE


def reset_db_engine() -> None:
    """Resets the global database engine singleton (for testing isolation)."""
    global _ENGINE
    _ENGINE = None


def init_production_database(db_path: Optional[Path] = None) -> DatabaseEngine:
    """
    Explicit first-time SQLite database provisioning procedure (local dev / Render disk).
    Verifies volume write permissions, creates the database file, and applies the initial schema.
    """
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
    Only applicable to SQLite engines; PostgreSQL relies on pg_dump or Neon PITR snapshots.
    """
    engine = source_engine or get_db_engine()
    if engine.is_postgres:
        raise RuntimeError(
            "SQLite online backup is not supported for PostgreSQL backends; "
            "use pg_dump or Neon database branching/PITR backups instead."
        )

    assert engine.db_path is not None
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

    with engine.session() as src_conn:
        dest_conn = sqlite3.connect(str(dest_path))
        try:
            src_conn.backup(dest_conn, pages=100, sleep=0.01)
        finally:
            dest_conn.close()

    return dest_path


def _extract_id_from_row(row: Any) -> int:
    if row is None:
        return 0
    if isinstance(row, dict):
        return int(row["id"])
    return int(row[0])


# -------------------------------------------------------------
# Repositories
# -------------------------------------------------------------

class AssetRepository:
    def __init__(self, engine: Optional[DatabaseEngine] = None) -> None:
        self.engine = engine or get_db_engine()

    def upsert(self, asset_id: str, name: str, asset_type: str, criticality: str, location: str, status: str, metadata: Dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        params = (asset_id, name, asset_type, criticality, location, status, json.dumps(metadata), now, now)
        with self.engine.session() as conn:
            if self.engine.is_postgres:
                conn.execute("""
                    INSERT INTO assets (asset_id, name, asset_type, criticality, location, status, metadata_json, created_at, updated_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (asset_id) DO UPDATE SET
                        name = EXCLUDED.name,
                        asset_type = EXCLUDED.asset_type,
                        criticality = EXCLUDED.criticality,
                        location = EXCLUDED.location,
                        status = EXCLUDED.status,
                        metadata_json = EXCLUDED.metadata_json,
                        updated_at = EXCLUDED.updated_at;
                """, params)
            else:
                conn.execute("""
                    INSERT INTO assets (asset_id, name, asset_type, criticality, location, status, metadata_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(asset_id) DO UPDATE SET
                        name=excluded.name,
                        asset_type=excluded.asset_type,
                        criticality=excluded.criticality,
                        location=excluded.location,
                        status=excluded.status,
                        metadata_json=excluded.metadata_json,
                        updated_at=excluded.updated_at;
                """, params)

    def get(self, asset_id: str) -> Optional[Dict[str, Any]]:
        with self.engine.session() as conn:
            cursor = conn.cursor()
            if self.engine.is_postgres:
                cursor.execute("SELECT * FROM assets WHERE asset_id = %s;", (asset_id,))
            else:
                cursor.execute("SELECT * FROM assets WHERE asset_id = ?;", (asset_id,))
            row = cursor.fetchone()
            if not row:
                return None
            res = dict(row)
            res["metadata"] = json.loads(res["metadata_json"])
            return res

    def list_all(self) -> List[Dict[str, Any]]:
        with self.engine.session() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM assets ORDER BY asset_id ASC;")
            rows = cursor.fetchall()
            results = []
            for row in rows:
                item = dict(row)
                item["metadata"] = json.loads(item["metadata_json"])
                results.append(item)
            return results


class SensorRepository:
    def __init__(self, engine: Optional[DatabaseEngine] = None) -> None:
        self.engine = engine or get_db_engine()

    def upsert(self, sensor_id: str, asset_id: str, sensor_type: str, sampling_rate_hz: float, engineering_unit: str, status: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        params = (sensor_id, asset_id, sensor_type, sampling_rate_hz, engineering_unit, status, now)
        with self.engine.session() as conn:
            if self.engine.is_postgres:
                conn.execute("""
                    INSERT INTO sensors (sensor_id, asset_id, sensor_type, sampling_rate_hz, engineering_unit, status, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (sensor_id) DO UPDATE SET
                        asset_id = EXCLUDED.asset_id,
                        sensor_type = EXCLUDED.sensor_type,
                        sampling_rate_hz = EXCLUDED.sampling_rate_hz,
                        engineering_unit = EXCLUDED.engineering_unit,
                        status = EXCLUDED.status;
                """, params)
            else:
                conn.execute("""
                    INSERT INTO sensors (sensor_id, asset_id, sensor_type, sampling_rate_hz, engineering_unit, status, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(sensor_id) DO UPDATE SET
                        asset_id=excluded.asset_id,
                        sensor_type=excluded.sensor_type,
                        sampling_rate_hz=excluded.sampling_rate_hz,
                        engineering_unit=excluded.engineering_unit,
                        status=excluded.status;
                """, params)

    def get(self, sensor_id: str) -> Optional[Dict[str, Any]]:
        with self.engine.session() as conn:
            cursor = conn.cursor()
            if self.engine.is_postgres:
                cursor.execute("SELECT * FROM sensors WHERE sensor_id = %s;", (sensor_id,))
            else:
                cursor.execute("SELECT * FROM sensors WHERE sensor_id = ?;", (sensor_id,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def list_by_asset(self, asset_id: str) -> List[Dict[str, Any]]:
        with self.engine.session() as conn:
            cursor = conn.cursor()
            if self.engine.is_postgres:
                cursor.execute("SELECT * FROM sensors WHERE asset_id = %s ORDER BY sensor_id ASC;", (asset_id,))
            else:
                cursor.execute("SELECT * FROM sensors WHERE asset_id = ? ORDER BY sensor_id ASC;", (asset_id,))
            return [dict(r) for r in cursor.fetchall()]


class TelemetryRepository:
    def __init__(self, engine: Optional[DatabaseEngine] = None) -> None:
        self.engine = engine or get_db_engine()

    def record_feature(self, sensor_id: str, asset_id: str, timestamp: str, features: Dict[str, Any], data_quality_flag: str = "GOOD") -> int:
        now = datetime.now(timezone.utc).isoformat()
        params = (sensor_id, asset_id, timestamp, json.dumps(features), data_quality_flag, now)
        with self.engine.session() as conn:
            cursor = conn.cursor()
            if self.engine.is_postgres:
                cursor.execute("""
                    INSERT INTO telemetry_records (sensor_id, asset_id, timestamp, feature_json, data_quality_flag, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    RETURNING id;
                """, params)
                return _extract_id_from_row(cursor.fetchone())
            cursor.execute("""
                INSERT INTO telemetry_records (sensor_id, asset_id, timestamp, feature_json, data_quality_flag, created_at)
                VALUES (?, ?, ?, ?, ?, ?);
            """, params)
            return cursor.lastrowid or 0

    def get_recent(self, asset_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        with self.engine.session() as conn:
            cursor = conn.cursor()
            if self.engine.is_postgres:
                cursor.execute("""
                    SELECT * FROM telemetry_records WHERE asset_id = %s
                    ORDER BY timestamp DESC LIMIT %s;
                """, (asset_id, limit))
            else:
                cursor.execute("""
                    SELECT * FROM telemetry_records WHERE asset_id = ?
                    ORDER BY timestamp DESC LIMIT ?;
                """, (asset_id, limit))
            rows = cursor.fetchall()
            results = []
            for row in rows:
                item = dict(row)
                item["features"] = json.loads(item["feature_json"])
                results.append(item)
            return results


class AlertRepository:
    def __init__(self, engine: Optional[DatabaseEngine] = None) -> None:
        self.engine = engine or get_db_engine()

    def insert(self, alert_id: str, asset_id: str, sensor_id: Optional[str], severity: str, status: str, triggered_value: float, threshold_value: float, message: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        params = (alert_id, asset_id, sensor_id, severity, status, triggered_value, threshold_value, message, now)
        with self.engine.session() as conn:
            if self.engine.is_postgres:
                conn.execute("""
                    INSERT INTO alert_records (alert_id, asset_id, sensor_id, severity, status, triggered_value, threshold_value, message, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s);
                """, params)
            else:
                conn.execute("""
                    INSERT INTO alert_records (alert_id, asset_id, sensor_id, severity, status, triggered_value, threshold_value, message, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """, params)

    def update_status(self, alert_id: str, new_status: str, acknowledged_by: Optional[str] = None, notes: Optional[str] = None) -> bool:
        resolved_at = datetime.now(timezone.utc).isoformat() if new_status in ("RESOLVED", "CLOSED") else None
        params = (new_status, acknowledged_by, notes, resolved_at, alert_id)
        with self.engine.session() as conn:
            cursor = conn.cursor()
            if self.engine.is_postgres:
                cursor.execute("""
                    UPDATE alert_records
                    SET status = %s, acknowledged_by = COALESCE(%s, acknowledged_by),
                        resolution_notes = COALESCE(%s, resolution_notes),
                        resolved_at = COALESCE(%s, resolved_at)
                    WHERE alert_id = %s;
                """, params)
            else:
                cursor.execute("""
                    UPDATE alert_records
                    SET status = ?, acknowledged_by = COALESCE(?, acknowledged_by),
                        resolution_notes = COALESCE(?, resolution_notes),
                        resolved_at = COALESCE(?, resolved_at)
                    WHERE alert_id = ?;
                """, params)
            return max(int(cursor.rowcount or 0), 0) > 0

    def list_alerts(self, asset_id: Optional[str] = None, active_only: bool = False, limit: int = 100) -> List[Dict[str, Any]]:
        placeholder = "%s" if self.engine.is_postgres else "?"
        with self.engine.session() as conn:
            cursor = conn.cursor()
            query = "SELECT * FROM alert_records WHERE 1=1"
            params: List[Any] = []
            if asset_id:
                query += f" AND asset_id = {placeholder}"
                params.append(asset_id)
            if active_only:
                query += " AND status IN ('CREATED', 'ACKNOWLEDGED', 'INVESTIGATING')"
            query += f" ORDER BY created_at DESC LIMIT {placeholder}"
            params.append(limit)

            cursor.execute(query, tuple(params))
            return [dict(r) for r in cursor.fetchall()]


class AuditRepository:
    def __init__(self, engine: Optional[DatabaseEngine] = None) -> None:
        self.engine = engine or get_db_engine()

    def record(self, request_id: str, action: str, resource_type: str, client_ip: str, status_code: int, user_id: Optional[str] = None, resource_id: Optional[str] = None, details: Optional[Dict[str, Any]] = None) -> None:
        now = datetime.now(timezone.utc).isoformat()
        params = (request_id, now, user_id, action, resource_type, resource_id, client_ip, status_code, json.dumps(details or {}))
        with self.engine.session() as conn:
            if self.engine.is_postgres:
                conn.execute("""
                    INSERT INTO audit_logs (request_id, timestamp, user_id, action, resource_type, resource_id, client_ip, status_code, details_json)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s);
                """, params)
            else:
                conn.execute("""
                    INSERT INTO audit_logs (request_id, timestamp, user_id, action, resource_type, resource_id, client_ip, status_code, details_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """, params)

    def list_recent(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self.engine.session() as conn:
            cursor = conn.cursor()
            if self.engine.is_postgres:
                cursor.execute("SELECT * FROM audit_logs ORDER BY timestamp DESC LIMIT %s;", (limit,))
            else:
                cursor.execute("SELECT * FROM audit_logs ORDER BY timestamp DESC LIMIT ?;", (limit,))
            rows = cursor.fetchall()
            results = []
            for row in rows:
                item = dict(row)
                item["details"] = json.loads(item["details_json"])
                results.append(item)
            return results


class UserRepository:
    def __init__(self, engine: Optional[DatabaseEngine] = None) -> None:
        self.engine = engine or get_db_engine()

    def create(self, user_id: str, username: str, email: str, password_hash: str, salt: str, role: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        params = (user_id, username, email, password_hash, salt, role, now)
        with self.engine.session() as conn:
            if self.engine.is_postgres:
                conn.execute("""
                    INSERT INTO users (user_id, username, email, password_hash, salt, role, is_active, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s, 1, %s);
                """, params)
            else:
                conn.execute("""
                    INSERT INTO users (user_id, username, email, password_hash, salt, role, is_active, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, 1, ?);
                """, params)

    def get_by_username(self, username: str) -> Optional[Dict[str, Any]]:
        with self.engine.session() as conn:
            cursor = conn.cursor()
            if self.engine.is_postgres:
                cursor.execute("SELECT * FROM users WHERE username = %s;", (username,))
            else:
                cursor.execute("SELECT * FROM users WHERE username = ?;", (username,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def get_by_id(self, user_id: str) -> Optional[Dict[str, Any]]:
        with self.engine.session() as conn:
            cursor = conn.cursor()
            if self.engine.is_postgres:
                cursor.execute("SELECT * FROM users WHERE user_id = %s;", (user_id,))
            else:
                cursor.execute("SELECT * FROM users WHERE user_id = ?;", (user_id,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def update_last_login(self, user_id: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self.engine.session() as conn:
            if self.engine.is_postgres:
                conn.execute("UPDATE users SET last_login_at = %s WHERE user_id = %s;", (now, user_id))
            else:
                conn.execute("UPDATE users SET last_login_at = ? WHERE user_id = ?;", (now, user_id))

    def update_password(self, user_id: str, password_hash: str, salt: str) -> None:
        """Updates user password hash and salt (e.g. during work-factor migration or password change)."""
        with self.engine.session() as conn:
            if self.engine.is_postgres:
                conn.execute(
                    "UPDATE users SET password_hash = %s, salt = %s WHERE user_id = %s;",
                    (password_hash, salt, user_id),
                )
            else:
                conn.execute(
                    "UPDATE users SET password_hash = ?, salt = ? WHERE user_id = ?;",
                    (password_hash, salt, user_id),
                )

    def list_all(self) -> List[Dict[str, Any]]:
        with self.engine.session() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT user_id, username, email, role, is_active, created_at, last_login_at FROM users ORDER BY created_at ASC;")
            return [dict(r) for r in cursor.fetchall()]


class TokenRevocationRepository:
    """Durable token revocation persistence across process restarts and serverless invocations."""

    def __init__(self, engine: Optional[DatabaseEngine] = None) -> None:
        self.engine = engine or get_db_engine()

    def revoke(self, jti: str, token_hash: str, expires_at: float) -> None:
        now = datetime.now(timezone.utc).isoformat()
        params = (jti, token_hash, now, expires_at)
        with self.engine.session() as conn:
            if self.engine.is_postgres:
                conn.execute("""
                    INSERT INTO revoked_tokens (jti, token_hash, revoked_at, expires_at)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (jti) DO UPDATE SET
                        token_hash = EXCLUDED.token_hash,
                        revoked_at = EXCLUDED.revoked_at,
                        expires_at = EXCLUDED.expires_at;
                """, params)
            else:
                conn.execute("""
                    INSERT OR REPLACE INTO revoked_tokens (jti, token_hash, revoked_at, expires_at)
                    VALUES (?, ?, ?, ?);
                """, params)

    def is_revoked(self, jti: str, token_hash: Optional[str] = None) -> bool:
        with self.engine.session() as conn:
            cursor = conn.cursor()
            if self.engine.is_postgres:
                if token_hash:
                    cursor.execute(
                        "SELECT 1 FROM revoked_tokens WHERE jti = %s OR token_hash = %s LIMIT 1;",
                        (jti, token_hash),
                    )
                else:
                    cursor.execute(
                        "SELECT 1 FROM revoked_tokens WHERE jti = %s LIMIT 1;",
                        (jti,),
                    )
            else:
                if token_hash:
                    cursor.execute(
                        "SELECT 1 FROM revoked_tokens WHERE jti = ? OR token_hash = ? LIMIT 1;",
                        (jti, token_hash),
                    )
                else:
                    cursor.execute(
                        "SELECT 1 FROM revoked_tokens WHERE jti = ? LIMIT 1;",
                        (jti,),
                    )
            return cursor.fetchone() is not None

    def prune_expired(self) -> int:
        now_ts = datetime.now(timezone.utc).timestamp()
        with self.engine.session() as conn:
            cursor = conn.cursor()
            if self.engine.is_postgres:
                cursor.execute("DELETE FROM revoked_tokens WHERE expires_at < %s;", (now_ts,))
            else:
                cursor.execute("DELETE FROM revoked_tokens WHERE expires_at < ?;", (now_ts,))
            return max(int(cursor.rowcount or 0), 0)


class RULPredictionRepository:
    """Durable persistence for RUL prognostics predictions and health indices."""

    def __init__(self, engine: Optional[DatabaseEngine] = None) -> None:
        self.engine = engine or get_db_engine()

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
        params = (
            asset_id, ts, rul_hours, lower_bound, upper_bound,
            health_index, degradation_stage, confidence_level,
            json.dumps(provenance or {}), now,
        )
        with self.engine.session() as conn:
            cursor = conn.cursor()
            if self.engine.is_postgres:
                cursor.execute("""
                    INSERT INTO rul_predictions (
                        asset_id, prediction_timestamp, rul_hours, lower_bound_hours,
                        upper_bound_hours, health_index, degradation_stage, confidence_level,
                        provenance_json, created_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING id;
                """, params)
                return _extract_id_from_row(cursor.fetchone())
            cursor.execute("""
                INSERT INTO rul_predictions (
                    asset_id, prediction_timestamp, rul_hours, lower_bound_hours,
                    upper_bound_hours, health_index, degradation_stage, confidence_level,
                    provenance_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """, params)
            return cursor.lastrowid

    def get_latest(self, asset_id: str) -> Optional[Dict[str, Any]]:
        with self.engine.session() as conn:
            cursor = conn.cursor()
            if self.engine.is_postgres:
                cursor.execute("""
                    SELECT * FROM rul_predictions
                    WHERE asset_id = %s
                    ORDER BY prediction_timestamp DESC
                    LIMIT 1;
                """, (asset_id,))
            else:
                cursor.execute("""
                    SELECT * FROM rul_predictions
                    WHERE asset_id = ?
                    ORDER BY prediction_timestamp DESC
                    LIMIT 1;
                """, (asset_id,))
            row = cursor.fetchone()
            if not row:
                return None
            res = dict(row)
            if res.get("provenance_json"):
                res["provenance"] = json.loads(res["provenance_json"])
            return res


class AnomalyRepository:
    """Durable persistence for evaluated machinery anomalies and feature deviations."""

    def __init__(self, engine: Optional[DatabaseEngine] = None) -> None:
        self.engine = engine or get_db_engine()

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
        params = (
            anomaly_id, asset_id, sensor_id, window_id, timestamp,
            anomaly_score, anomaly_level, json.dumps(contributing_features or []), now,
        )
        with self.engine.session() as conn:
            cursor = conn.cursor()
            if self.engine.is_postgres:
                cursor.execute("""
                    INSERT INTO anomaly_records (
                        anomaly_id, asset_id, sensor_id, window_id, timestamp,
                        anomaly_score, anomaly_level, contributing_features_json, created_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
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
                """, params)
                return _extract_id_from_row(cursor.fetchone())
            cursor.execute("""
                INSERT OR REPLACE INTO anomaly_records (
                    anomaly_id, asset_id, sensor_id, window_id, timestamp,
                    anomaly_score, anomaly_level, contributing_features_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """, params)
            return cursor.lastrowid

    def list_by_asset(self, asset_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        with self.engine.session() as conn:
            cursor = conn.cursor()
            if self.engine.is_postgres:
                cursor.execute("""
                    SELECT * FROM anomaly_records
                    WHERE asset_id = %s
                    ORDER BY timestamp DESC
                    LIMIT %s;
                """, (asset_id, limit))
            else:
                cursor.execute("""
                    SELECT * FROM anomaly_records
                    WHERE asset_id = ?
                    ORDER BY timestamp DESC
                    LIMIT ?;
                """, (asset_id, limit))
            rows = cursor.fetchall()
            results = []
            for row in rows:
                item = dict(row)
                if item.get("contributing_features_json"):
                    item["contributing_features"] = json.loads(item["contributing_features_json"])
                results.append(item)
            return results
