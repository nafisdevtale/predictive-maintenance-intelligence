"""
Production Database Storage Layer (Stage 4D).
Provides relational persistence via SQLite (WAL mode) with repository pattern abstraction
compatible with enterprise PostgreSQL deployment.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

DATABASE_FILE = Path(os.environ.get("DATABASE_PATH", "data/production_maintenance.db"))


def get_database_path() -> Path:
    """Resolves the active database file path dynamically from environment or default."""
    return Path(os.environ.get("DATABASE_PATH", "data/production_maintenance.db"))


REQUIRED_APPLICATION_TABLES = [
    "schema_migrations",
    "assets",
    "sensors",
    "telemetry_records",
    "alert_records",
    "audit_logs",
    "users",
    "revoked_tokens",
    "rul_predictions",
    "anomaly_records",
]


def verify_volume_permissions(storage_dir: Path) -> None:
    """
    Non-destructive storage permission probe.
    Verifies that the target directory can be created (if missing) and written to
    by creating, writing, and deleting an actual temporary probe file.
    Does not rely on os.access() alone.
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


class DatabaseEngine:
    """
    Manages SQLite database connections with Write-Ahead Logging (WAL) enabled
    for high-concurrency read/write operations without table locking.
    """

    def __init__(
        self,
        db_path: Optional[Path] = None,
        auto_init: Optional[bool] = None,
        require_existing: bool = False,
    ) -> None:
        self.db_path = Path(db_path) if db_path else get_database_path()
        is_prod = (
            os.environ.get("ENVIRONMENT", "").lower() in ("production", "prod")
            or os.environ.get("IS_PRODUCTION", "").lower() in ("true", "1")
        )
        # In production, auto_init defaults to False (must be explicitly provisioned).
        # In development/testing, auto_init defaults to True.
        if auto_init is None:
            self.auto_init = not is_prod
        else:
            self.auto_init = auto_init

        self.require_existing = require_existing or (is_prod and not self.auto_init)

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

    def get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            check_same_thread=False,
            isolation_level=None,  # Autocommit mode, explicit transactions when needed
        )
        conn.row_factory = sqlite3.Row
        # Enable WAL mode for high concurrency
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 10000;")
        return conn

    def _init_db(self) -> None:
        with self.get_connection() as conn:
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
        Verifies database file presence, connectivity, required tables, and read operations.
        If deep_check is True, runs PRAGMA quick_check; (recommended at startup, not on frequent readiness probes).
        """
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database file does not exist at '{self.db_path}'")

        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            existing_tables = {row[0] for row in cursor.fetchall()}
            missing_tables = [t for t in REQUIRED_APPLICATION_TABLES if t not in existing_tables]
            if missing_tables:
                raise RuntimeError(f"Database schema incomplete. Missing tables: {missing_tables}")

            # Verify read operation on core users table
            cursor.execute("SELECT count(*) FROM users;")
            user_count = cursor.fetchone()[0]

            # Deep corruption check only if requested (startup or explicit diagnostics)
            if deep_check:
                cursor.execute("PRAGMA quick_check;")
                qc_row = cursor.fetchone()
                qc_result = qc_row[0] if qc_row else "error"
                if qc_result != "ok":
                    raise RuntimeError(f"SQLite PRAGMA quick_check integrity failure: {qc_result}")

            return {
                "status": "HEALTHY",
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
) -> DatabaseEngine:
    """
    Returns the active DatabaseEngine singleton.
    If db_path is specified and differs from the current singleton, re-instantiates the engine.
    """
    global _ENGINE
    resolved_path = Path(db_path) if db_path else get_database_path()
    if _ENGINE is None or _ENGINE.db_path != resolved_path:
        _ENGINE = DatabaseEngine(
            db_path=resolved_path,
            auto_init=auto_init,
            require_existing=require_existing,
        )
    return _ENGINE


def reset_db_engine() -> None:
    """Resets the global database engine singleton (for testing isolation)."""
    global _ENGINE
    _ENGINE = None


def init_production_database(db_path: Optional[Path] = None) -> DatabaseEngine:
    """
    Explicit first-time database provisioning procedure.
    Verifies volume write permissions, creates the database file, and applies the initial schema.
    Safe: will NOT overwrite or truncate an existing populated database.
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
    Properly checkpoints and creates an atomic, consistent standalone SQLite snapshot
    without taking the live database offline or corrupting WAL frames.
    Safeguards against destination collision and accidental source overwrite.
    """
    engine = source_engine or get_db_engine()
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
# Repositories
# -------------------------------------------------------------

class AssetRepository:
    def __init__(self, engine: Optional[DatabaseEngine] = None) -> None:
        self.engine = engine or get_db_engine()

    def upsert(self, asset_id: str, name: str, asset_type: str, criticality: str, location: str, status: str, metadata: Dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self.engine.get_connection() as conn:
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
            """, (asset_id, name, asset_type, criticality, location, status, json.dumps(metadata), now, now))

    def get(self, asset_id: str) -> Optional[Dict[str, Any]]:
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM assets WHERE asset_id = ?;", (asset_id,))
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


class SensorRepository:
    def __init__(self, engine: Optional[DatabaseEngine] = None) -> None:
        self.engine = engine or get_db_engine()

    def upsert(self, sensor_id: str, asset_id: str, sensor_type: str, sampling_rate_hz: float, engineering_unit: str, status: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self.engine.get_connection() as conn:
            conn.execute("""
                INSERT INTO sensors (sensor_id, asset_id, sensor_type, sampling_rate_hz, engineering_unit, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(sensor_id) DO UPDATE SET
                    asset_id=excluded.asset_id,
                    sensor_type=excluded.sensor_type,
                    sampling_rate_hz=excluded.sampling_rate_hz,
                    engineering_unit=excluded.engineering_unit,
                    status=excluded.status;
            """, (sensor_id, asset_id, sensor_type, sampling_rate_hz, engineering_unit, status, now))

    def get(self, sensor_id: str) -> Optional[Dict[str, Any]]:
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM sensors WHERE sensor_id = ?;", (sensor_id,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def list_by_asset(self, asset_id: str) -> List[Dict[str, Any]]:
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM sensors WHERE asset_id = ? ORDER BY sensor_id ASC;", (asset_id,))
            return [dict(r) for r in cursor.fetchall()]


class TelemetryRepository:
    def __init__(self, engine: Optional[DatabaseEngine] = None) -> None:
        self.engine = engine or get_db_engine()

    def record_feature(self, sensor_id: str, asset_id: str, timestamp: str, features: Dict[str, Any], data_quality_flag: str = "GOOD") -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO telemetry_records (sensor_id, asset_id, timestamp, feature_json, data_quality_flag, created_at)
                VALUES (?, ?, ?, ?, ?, ?);
            """, (sensor_id, asset_id, timestamp, json.dumps(features), data_quality_flag, now))
            return cursor.lastrowid or 0

    def get_recent(self, asset_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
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
        with self.engine.get_connection() as conn:
            conn.execute("""
                INSERT INTO alert_records (alert_id, asset_id, sensor_id, severity, status, triggered_value, threshold_value, message, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """, (alert_id, asset_id, sensor_id, severity, status, triggered_value, threshold_value, message, now))

    def update_status(self, alert_id: str, new_status: str, acknowledged_by: Optional[str] = None, notes: Optional[str] = None) -> bool:
        resolved_at = datetime.now(timezone.utc).isoformat() if new_status in ("RESOLVED", "CLOSED") else None
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE alert_records
                SET status = ?, acknowledged_by = COALESCE(?, acknowledged_by),
                    resolution_notes = COALESCE(?, resolution_notes),
                    resolved_at = COALESCE(?, resolved_at)
                WHERE alert_id = ?;
            """, (new_status, acknowledged_by, notes, resolved_at, alert_id))
            return cursor.rowcount > 0

    def list_alerts(self, asset_id: Optional[str] = None, active_only: bool = False, limit: int = 100) -> List[Dict[str, Any]]:
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            query = "SELECT * FROM alert_records WHERE 1=1"
            params: List[Any] = []
            if asset_id:
                query += " AND asset_id = ?"
                params.append(asset_id)
            if active_only:
                query += " AND status IN ('CREATED', 'ACKNOWLEDGED', 'INVESTIGATING')"
            query += " ORDER BY created_at DESC LIMIT ?"
            params.append(limit)

            cursor.execute(query, tuple(params))
            return [dict(r) for r in cursor.fetchall()]


class AuditRepository:
    def __init__(self, engine: Optional[DatabaseEngine] = None) -> None:
        self.engine = engine or get_db_engine()

    def record(self, request_id: str, action: str, resource_type: str, client_ip: str, status_code: int, user_id: Optional[str] = None, resource_id: Optional[str] = None, details: Optional[Dict[str, Any]] = None) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self.engine.get_connection() as conn:
            conn.execute("""
                INSERT INTO audit_logs (request_id, timestamp, user_id, action, resource_type, resource_id, client_ip, status_code, details_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """, (request_id, now, user_id, action, resource_type, resource_id, client_ip, status_code, json.dumps(details or {})))

    def list_recent(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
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
        with self.engine.get_connection() as conn:
            conn.execute("""
                INSERT INTO users (user_id, username, email, password_hash, salt, role, is_active, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?);
            """, (user_id, username, email, password_hash, salt, role, now))

    def get_by_username(self, username: str) -> Optional[Dict[str, Any]]:
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM users WHERE username = ?;", (username,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def get_by_id(self, user_id: str) -> Optional[Dict[str, Any]]:
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM users WHERE user_id = ?;", (user_id,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def update_last_login(self, user_id: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self.engine.get_connection() as conn:
            conn.execute("UPDATE users SET last_login_at = ? WHERE user_id = ?;", (now, user_id))

    def update_password(self, user_id: str, password_hash: str, salt: str) -> None:
        """Updates user password hash and salt (e.g. during work-factor migration or password change)."""
        with self.engine.get_connection() as conn:
            conn.execute(
                "UPDATE users SET password_hash = ?, salt = ? WHERE user_id = ?;",
                (password_hash, salt, user_id),
            )

    def list_all(self) -> List[Dict[str, Any]]:
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT user_id, username, email, role, is_active, created_at, last_login_at FROM users ORDER BY created_at ASC;")
            return [dict(r) for r in cursor.fetchall()]


class TokenRevocationRepository:
    """Durable token revocation persistence across process restarts and worker processes."""

    def __init__(self, engine: Optional[DatabaseEngine] = None) -> None:
        self.engine = engine or get_db_engine()

    def revoke(self, jti: str, token_hash: str, expires_at: float) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self.engine.get_connection() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO revoked_tokens (jti, token_hash, revoked_at, expires_at)
                VALUES (?, ?, ?, ?);
            """, (jti, token_hash, now, expires_at))

    def is_revoked(self, jti: str, token_hash: Optional[str] = None) -> bool:
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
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
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM revoked_tokens WHERE expires_at < ?;", (now_ts,))
            return cursor.rowcount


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
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO rul_predictions (
                    asset_id, prediction_timestamp, rul_hours, lower_bound_hours,
                    upper_bound_hours, health_index, degradation_stage, confidence_level,
                    provenance_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """, (
                asset_id, ts, rul_hours, lower_bound, upper_bound,
                health_index, degradation_stage, confidence_level,
                json.dumps(provenance or {}), now
            ))
            return cursor.lastrowid

    def get_latest(self, asset_id: str) -> Optional[Dict[str, Any]]:
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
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
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO anomaly_records (
                    anomaly_id, asset_id, sensor_id, window_id, timestamp,
                    anomaly_score, anomaly_level, contributing_features_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """, (
                anomaly_id, asset_id, sensor_id, window_id, timestamp,
                anomaly_score, anomaly_level, json.dumps(contributing_features or []), now
            ))
            return cursor.lastrowid

    def list_by_asset(self, asset_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        with self.engine.get_connection() as conn:
            cursor = conn.cursor()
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

