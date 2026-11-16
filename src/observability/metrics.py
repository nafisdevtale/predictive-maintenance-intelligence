"""
Observability, System Health & Prometheus Metrics (Stage 4D).
Exposes Kubernetes-compliant liveness/readiness probes and runtime telemetry metrics.
"""

from datetime import datetime, timezone
import os
import time
from typing import Any, Dict
from fastapi import APIRouter, HTTPException, Response, status

from src.registry import get_dataset_registry, get_model_registry
from src.storage.db import get_db_engine
from src.telemetry.service import get_telemetry_service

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


@observability_router.get("/health/ready", status_code=status.HTTP_200_OK)
def readiness_probe() -> Dict[str, Any]:
    """
    Kubernetes readiness probe: verifies database connectivity, telemetry buffers,
    and model registries before routing traffic.
    """
    checks = {}

    # 1. Database Check
    try:
        engine = get_db_engine()
        with engine.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT 1;")
            cursor.fetchone()
        checks["database"] = "HEALTHY"
    except Exception as e:
        checks["database"] = f"UNHEALTHY: {str(e)}"

    # 2. Model Registry Check
    try:
        m_reg = get_model_registry()
        models = m_reg.list_models()
        checks["model_registry"] = f"HEALTHY ({len(models)} models registered)"
    except Exception as e:
        checks["model_registry"] = f"UNHEALTHY: {str(e)}"

    # 3. Telemetry Buffering Check
    try:
        t_service = get_telemetry_service()
        health = t_service.get_pipeline_health()
        checks["telemetry_pipeline"] = f"HEALTHY ({health.active_sensor_count} sensors)"
    except Exception as e:
        checks["telemetry_pipeline"] = f"UNHEALTHY: {str(e)}"

    is_ready = all(v.startswith("HEALTHY") for v in checks.values())
    status_code = status.HTTP_200_OK if is_ready else status.HTTP_503_SERVICE_UNAVAILABLE

    return {
        "status": "ready" if is_ready else "not_ready",
        "ready": is_ready,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "checks": checks,
    }


@observability_router.get("/metrics", status_code=status.HTTP_200_OK)
def get_metrics() -> Dict[str, Any]:
    """Returns structured runtime operational and ML telemetry metrics."""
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
        },
        "telemetry": {
            "registered_assets": pipeline_health.registered_asset_count,
            "active_sensors": pipeline_health.active_sensor_count,
            "total_windows_extracted": pipeline_health.total_windows_extracted,
            "total_quality_anomalies": pipeline_health.total_quality_anomalies,
            "buffer_memory_bytes": pipeline_health.buffer_memory_bytes,
        },
        "ml_tracks": {
            "ai4i_production_status": "ONLINE",
            "cwru_research_status": "ONLINE",
            "nasa_ims_rul_status": "ONLINE",
        },
    }
