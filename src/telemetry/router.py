"""
FastAPI Router for Real-Time Telemetry and Asset Management (Stage 4A).
Provides HTTP endpoints for machine asset registry, sensor metadata,
waveform batch ingestion, sliding window retrieval, and simulation triggers.
"""

from typing import Any, Dict, List, Optional
import uuid
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from src.security.auth import UserRole
from src.security.middleware import require_role
from src.storage.db import AuditRepository
from src.telemetry.models import (
    Asset,
    AssetRegistrationRequest,
    Sensor,
    SensorRegistrationRequest,
    TelemetryBatch,
    ScalarReading,
)
from src.telemetry.service import get_telemetry_service
from src.telemetry.simulator import SimulationCondition

telemetry_router = APIRouter(prefix="/api/v2/telemetry", tags=["Operational Telemetry"])


# -------------------------------------------------------------
# Asset Endpoints
# -------------------------------------------------------------

@telemetry_router.post("/assets", response_model=Asset, status_code=status.HTTP_201_CREATED)
def register_asset(
    req: AssetRegistrationRequest,
    request: Request,
    current_user: Dict[str, Any] = Depends(require_role(UserRole.MAINTAINER)),
):
    """Registers a new industrial machinery asset. Requires MAINTAINER or ADMIN role."""
    svc = get_telemetry_service()
    try:
        asset = svc.create_asset_from_request(req)
        client_ip = request.client.host if request.client else "unknown"
        AuditRepository().record(
            request_id=f"asset_create_{uuid.uuid4().hex[:8]}",
            action="ASSET_CREATED",
            resource_type="asset",
            resource_id=asset.asset_id,
            user_id=current_user.get("sub"),
            client_ip=client_ip,
            status_code=201,
            details={"name": asset.name, "asset_type": asset.asset_type, "criticality": asset.criticality},
        )
        return asset
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@telemetry_router.get("/assets", response_model=List[Asset])
def list_assets(
    include_inactive: bool = False,
    current_user: Dict[str, Any] = Depends(require_role(UserRole.VIEWER)),
):
    """Lists registered operational machinery assets. Requires VIEWER or higher."""
    svc = get_telemetry_service()
    return svc.list_assets(include_inactive=include_inactive)


@telemetry_router.get("/assets/{asset_id}", response_model=Asset)
def get_asset(
    asset_id: str,
    current_user: Dict[str, Any] = Depends(require_role(UserRole.VIEWER)),
):
    """Retrieves metadata for a specific machine asset. Requires VIEWER or higher."""
    svc = get_telemetry_service()
    asset = svc.get_asset(asset_id)
    if not asset:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Asset '{asset_id}' not found.")
    return asset


@telemetry_router.delete("/assets/{asset_id}", status_code=status.HTTP_200_OK)
def soft_delete_asset(
    asset_id: str,
    request: Request,
    current_user: Dict[str, Any] = Depends(require_role(UserRole.ADMIN)),
):
    """Soft-deletes an asset, marking it offline while preserving historical references. Requires ADMIN role."""
    svc = get_telemetry_service()
    success = svc.delete_asset(asset_id)
    if not success:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Asset '{asset_id}' not found.")

    client_ip = request.client.host if request.client else "unknown"
    AuditRepository().record(
        request_id=f"asset_del_{uuid.uuid4().hex[:8]}",
        action="ASSET_DEACTIVATED",
        resource_type="asset",
        resource_id=asset_id,
        user_id=current_user.get("sub"),
        client_ip=client_ip,
        status_code=200,
        details={"action": "soft_deleted"},
    )
    return {"status": "success", "message": f"Asset '{asset_id}' has been deactivated (soft deleted)."}


# -------------------------------------------------------------
# Sensor Endpoints
# -------------------------------------------------------------

@telemetry_router.post("/sensors", response_model=Sensor, status_code=status.HTTP_201_CREATED)
def register_sensor(
    req: SensorRegistrationRequest,
    request: Request,
    current_user: Dict[str, Any] = Depends(require_role(UserRole.MAINTAINER)),
):
    """Registers a new physical or virtual sensor on an asset. Requires MAINTAINER or ADMIN role."""
    svc = get_telemetry_service()
    try:
        sensor = svc.create_sensor_from_request(req)
        client_ip = request.client.host if request.client else "unknown"
        AuditRepository().record(
            request_id=f"sensor_reg_{uuid.uuid4().hex[:8]}",
            action="SENSOR_REGISTERED",
            resource_type="sensor",
            resource_id=sensor.sensor_id,
            user_id=current_user.get("sub"),
            client_ip=client_ip,
            status_code=201,
            details={"asset_id": sensor.asset_id, "sensor_type": sensor.sensor_type.value},
        )
        return sensor
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@telemetry_router.get("/sensors", response_model=List[Sensor])
def list_sensors(
    asset_id: Optional[str] = Query(None, description="Optional asset filter"),
    current_user: Dict[str, Any] = Depends(require_role(UserRole.VIEWER)),
):
    """Lists registered sensors, optionally filtered by asset ID. Requires VIEWER or higher."""
    svc = get_telemetry_service()
    return svc.list_sensors(asset_id=asset_id)


# -------------------------------------------------------------
# Telemetry Ingestion Endpoints
# -------------------------------------------------------------

@telemetry_router.post("/vibration/batches", status_code=status.HTTP_200_OK)
def ingest_vibration_batch(
    batch: TelemetryBatch,
    current_user: Dict[str, Any] = Depends(require_role(UserRole.OPERATOR)),
):
    """
    Submits a batch of high-frequency vibration waveform samples.
    Validates quality, slices sliding windows, and extracts operational features.
    Requires OPERATOR or higher.
    """
    svc = get_telemetry_service()
    try:
        res = svc.ingest_vibration_batch(batch)
        if res.get("status") == "rejected":
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=res.get("reason"))
        return res
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@telemetry_router.post("/readings", status_code=status.HTTP_201_CREATED)
def ingest_scalar_reading(
    reading: ScalarReading,
    current_user: Dict[str, Any] = Depends(require_role(UserRole.OPERATOR)),
):
    """Submits a single scalar measurement (temperature, RPM, pressure). Requires OPERATOR or higher."""
    svc = get_telemetry_service()
    try:
        res = svc.ingest_scalar_reading(reading)
        return {"status": "accepted", "reading": res.model_dump()}
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


# -------------------------------------------------------------
# Query & Inspection Endpoints
# -------------------------------------------------------------

@telemetry_router.get("/assets/{asset_id}/latest")
def get_latest_telemetry(
    asset_id: str,
    current_user: Dict[str, Any] = Depends(require_role(UserRole.VIEWER)),
):
    """Returns the most recent processed window, operational features, and scalar readings. Requires VIEWER or higher."""
    svc = get_telemetry_service()
    try:
        return svc.get_latest_asset_telemetry(asset_id)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))


@telemetry_router.get("/assets/{asset_id}/features")
def get_calculated_features(
    asset_id: str,
    limit: int = Query(50, ge=1, le=500),
    current_user: Dict[str, Any] = Depends(require_role(UserRole.VIEWER)),
):
    """Returns calculated operational vibration features for an asset. Requires VIEWER or higher."""
    svc = get_telemetry_service()
    feats = svc.get_historical_features(asset_id, limit=limit)
    return {"asset_id": asset_id, "count": len(feats), "features": [f.model_dump() for f in feats]}


@telemetry_router.get("/assets/{asset_id}/windows")
def get_processed_windows(
    asset_id: str,
    limit: int = Query(10, ge=1, le=50),
    current_user: Dict[str, Any] = Depends(require_role(UserRole.VIEWER)),
):
    """Returns recently processed waveform windows for visualization. Requires VIEWER or higher."""
    svc = get_telemetry_service()
    windows = [w for w in svc.recent_windows if w.asset_id == asset_id][-limit:]
    return {
        "asset_id": asset_id,
        "count": len(windows),
        "windows": [
            {
                "window_id": w.window_id,
                "sensor_id": w.sensor_id,
                "window_index": w.window_index,
                "start_time": w.start_time,
                "end_time": w.end_time,
                "sample_count": w.sample_count,
                "sample_rate_hz": w.sample_rate_hz,
                "samples": w.samples,
                "source_type": w.source_type.value,
            }
            for w in windows
        ],
    }


@telemetry_router.get("/health")
def get_telemetry_pipeline_health(
    current_user: Dict[str, Any] = Depends(require_role(UserRole.VIEWER)),
):
    """Returns data quality metrics, batch counters, and pipeline health. Requires VIEWER or higher."""
    svc = get_telemetry_service()
    summary = svc.quality_tracker.get_summary()
    return {
        "status": "HEALTHY",
        "service": "Operational Telemetry Pipeline",
        "data_quality": summary,
        "active_assets": len(svc.list_assets()),
        "registered_sensors": len(svc.list_sensors()),
        "mqtt_status": svc.mqtt_adapter.get_status(),
    }


@telemetry_router.post("/simulate")
def trigger_simulation_step(
    request: Request,
    condition: Optional[SimulationCondition] = Query(None),
    current_user: Dict[str, Any] = Depends(require_role(UserRole.MAINTAINER)),
):
    """
    Triggers one deterministic simulation step through the real ingestion and windowing pipeline.
    Requires MAINTAINER or ADMIN role.
    """
    svc = get_telemetry_service()
    res = svc.run_simulation_step(condition=condition)

    client_ip = request.client.host if request.client else "unknown"
    AuditRepository().record(
        request_id=f"sim_step_{uuid.uuid4().hex[:8]}",
        action="SIMULATION_STEP",
        resource_type="telemetry",
        resource_id=condition.value if condition else "default",
        user_id=current_user.get("sub"),
        client_ip=client_ip,
        status_code=200,
        details={"condition": str(condition)},
    )

    return {
        "status": "success",
        "simulation_result": res,
    }
