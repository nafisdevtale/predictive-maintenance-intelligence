"""
Observability, System Health & Prometheus Metrics (Stage 4D).
Exposes Kubernetes-compliant liveness/readiness probes and runtime telemetry metrics.
"""

from datetime import datetime, timezone
import logging
import os
import re
import sqlite3
import time
from typing import Any, Dict
from fastapi import APIRouter, Depends, HTTPException, Response, status

from src.registry import get_dataset_registry, get_model_registry
from src.security.auth import UserRole
from src.security.middleware import require_role
from src.storage.db import (
    DatabaseConfigurationError,
    SchemaIncompatibleError,
    get_database_url,
    get_db_engine,
    is_production_environment,
    redact_database_url,
)
from src.telemetry.service import get_telemetry_service

try:
    import psycopg
    _PSYCOPG_ERROR: tuple[type[BaseException], ...] = (psycopg.Error,)
except ImportError:  # pragma: no cover
    _PSYCOPG_ERROR = ()

logger = logging.getLogger("uvicorn.error")

observability_router = APIRouter(prefix="/api/v2", tags=["Observability & Health"])

_PROCESS_START_TIME = time.time()


class SystemMetricsCollector:
    """Tracks running execution metrics and request counters."""

    def __init__(self) -> None:
        self.total_requests: int = 0
        self.error_requests: int = 0
        self.inference_calls: int = 0
        self.anomalies_detected: int = 0
        self.alerts_generated: int = 0

    def record_request(self, status_code: int) -> None:
        self.total_requests += 1
        if status_code >= 400:
            self.error_requests += 1

    def record_inference(self) -> None:
        self.inference_calls += 1


_METRICS = SystemMetricsCollector()


def get_metrics_collector() -> SystemMetricsCollector:
    return _METRICS


@observability_router.get("/health/live", status_code=status.HTTP_200_OK)
def liveness_probe() -> Dict[str, Any]:
    """Kubernetes liveness probe: returns 200 if the Python process is alive."""
    uptime_sec = round(time.time() - _PROCESS_START_TIME, 2)
    return {
        "status": "alive",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "uptime_seconds": uptime_sec,
    }


@observability_router.get("/health/ready")
def readiness_probe(response: Response) -> Dict[str, Any]:
    """
    Kubernetes / Docker readiness probe: verifies database connectivity, telemetry buffers,
    and model registries before routing traffic.
    Returns HTTP 200 when ready, HTTP 503 when degraded or uninitialized.
    Must not silently create a new production database on health request.
    Must not repeatedly hash or deserialize model files on health request.
    Error details are sanitized to prevent internal path/exception leakage.
    """
    checks: Dict[str, str] = {}

    # 1. Database Check (Core application tables and accessibility without auto-initialising in production)
    try:
        is_prod = is_production_environment()
        # auto_init=False in production ensures readiness check does NOT silently create a missing DB
        engine = get_db_engine(auto_init=False if is_prod else None)
        db_status = engine.check_database_health(deep_check=False)
        checks["database"] = f"HEALTHY ({db_status['tables_found']} tables verified)"
    except DatabaseConfigurationError as e:
        logger.error("Readiness database check failed - invalid or missing production configuration: %s", e)
        checks["database"] = "UNHEALTHY: Database configuration invalid or missing"
    except FileNotFoundError as e:
        logger.error("Readiness database check failed - missing or uninitialized database: %s", e)
        checks["database"] = "UNHEALTHY: Database missing or uninitialized"
    except SchemaIncompatibleError as e:
        logger.error("Readiness database check failed - schema incomplete or incompatible: %s", e)
        checks["database"] = "UNHEALTHY: Database schema incomplete"
    except RuntimeError as e:
        logger.error("Readiness database check failed - database runtime error: %s", e)
        err_msg = str(e).lower()
        if "missing tables" in err_msg or "incomplete" in err_msg:
            checks["database"] = "UNHEALTHY: Database schema incomplete"
        elif "integrity" in err_msg or "quick_check" in err_msg:
            checks["database"] = "UNHEALTHY: Database integrity check failed"
        else:
            checks["database"] = "UNHEALTHY: Database storage inaccessible"
    except _PSYCOPG_ERROR as e:
        sqlstate = getattr(e, "sqlstate", None)
        logger.error(
            "Readiness database check failed - postgresql error (type=%s sqlstate=%s)",
            type(e).__name__,
            sqlstate,
        )
        if sqlstate in ("42P01", "42703", "3F000"):
            checks["database"] = "UNHEALTHY: Database schema incomplete"
        else:
            checks["database"] = "UNHEALTHY: Database connection unavailable"
    except (sqlite3.DatabaseError, sqlite3.OperationalError) as e:
        logger.error("Readiness database check failed - sqlite storage/integrity error: %s", e)
        err_msg = str(e).lower()
        if any(term in err_msg for term in ("malformed", "corrupt", "file is not a database", "database disk image")):
            checks["database"] = "UNHEALTHY: Database integrity check failed"
        else:
            checks["database"] = "UNHEALTHY: Database storage inaccessible"
    except PermissionError as e:
        logger.error("Readiness database check failed - storage permission error: %s", e)
        checks["database"] = "UNHEALTHY: Database storage inaccessible"
    except Exception as e:
        safe_msg = re.sub(r"(postgres(?:ql)?://)[^@\s]+@", r"\1***@", str(e))
        raw_url = get_database_url()
        if raw_url:
            safe_msg = safe_msg.replace(raw_url, redact_database_url(raw_url))
        logger.error("Readiness database check failed - unexpected error (%s): %s", type(e).__name__, safe_msg)
        checks["database"] = "UNHEALTHY: Database storage inaccessible"

    # 2. Model Registry Check (Lightweight in-memory check without disk deserialization)
    try:
        m_reg = get_model_registry()
        models = m_reg.list_models()
        if not models:
            raise RuntimeError("No models registered in ModelRegistry")
        checks["model_registry"] = f"HEALTHY ({len(models)} models registered)"
    except Exception as e:
        logger.error("Readiness model registry check failed: %s", e)
        checks["model_registry"] = "UNHEALTHY: Model registry unavailable"

    # 3. Telemetry Buffering Check (Accurate simulation disclosure)
    try:
        t_service = get_telemetry_service()
        health = t_service.get_pipeline_health()
        checks["telemetry_pipeline"] = (
            f"HEALTHY_SIMULATED ({health.active_sensor_count} software-simulated sensors configured; "
            "physical_connection=DISCONNECTED)"
        )
    except Exception as e:
        logger.error("Readiness telemetry check failed: %s", e)
        checks["telemetry_pipeline"] = "UNHEALTHY: Telemetry pipeline degraded"

    is_ready = all(v.startswith("HEALTHY") for v in checks.values())
    status_code = status.HTTP_200_OK if is_ready else status.HTTP_503_SERVICE_UNAVAILABLE
    response.status_code = status_code

    return {
        "status": "ready" if is_ready else "not_ready",
        "ready": is_ready,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "checks": checks,
    }


@observability_router.get("/metrics", status_code=status.HTTP_200_OK)
def get_metrics(
    current_user: Dict[str, Any] = Depends(require_role(UserRole.MAINTAINER)),
) -> Dict[str, Any]:
    """
    Returns structured runtime operational and ML telemetry metrics.
    Distinguishes durable registry counts (assets/sensors) from process-local
    transient counters, sliding buffers, and per-instance rate-limit state.
    """
    uptime_sec = round(time.time() - _PROCESS_START_TIME, 2)
    t_service = get_telemetry_service()
    pipeline_health = t_service.get_pipeline_health()

    return {
        "system": {
            "uptime_seconds": uptime_sec,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "python_version": os.sys.version.split()[0],
            "total_requests": _METRICS.total_requests,
            "error_requests": _METRICS.error_requests,
            "metrics_scope": "per_instance_process_local",
            "rate_limit_scope": "per_instance_in_memory",
        },
        "telemetry": {
            "registered_assets": pipeline_health.registered_asset_count,
            "active_sensors": pipeline_health.active_sensor_count,
            "total_windows_extracted": pipeline_health.total_windows_extracted,
            "total_quality_anomalies": pipeline_health.total_quality_anomalies,
            "buffer_memory_bytes": pipeline_health.buffer_memory_bytes,
            "durable_entities": ["assets", "sensors", "telemetry_features", "alerts", "anomalies", "audit_logs"],
            "transient_instance_state": ["waveform_ring_buffers", "window_quality_tracker", "rate_limiter"],
        },
        "ml_tracks": {
            "ai4i_production_status": "ONLINE",
            "cwru_research_status": "ONLINE",
            "nasa_ims_rul_status": "ONLINE",
        },
    }
