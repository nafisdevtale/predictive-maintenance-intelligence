"""
FastAPI Router for Real-Time Telemetry and Asset Management (Stage 4A).
Provides HTTP endpoints for machine asset registry, sensor metadata,
waveform batch ingestion, sliding window retrieval, and simulation triggers.
"""

from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException, Query, status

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
def register_asset(req: AssetRegistrationRequest):
    """Registers a new industrial machinery asset."""
    svc = get_telemetry_service()
    try:
        asset = svc.create_asset_from_request(req)
        return asset
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@telemetry_router.get("/assets", response_model=List[Asset])
def list_assets(include_inactive: bool = False):
    """Lists registered operational machinery assets."""
    svc = get_telemetry_service()
    return svc.list_assets(include_inactive=include_inactive)


@telemetry_router.get("/assets/{asset_id}", response_model=Asset)
def get_asset(asset_id: str):
    """Retrieves metadata for a specific machine asset."""
    svc = get_telemetry_service()
    asset = svc.get_asset(asset_id)
    if not asset:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Asset '{asset_id}' not found.")
    return asset


@telemetry_router.delete("/assets/{asset_id}", status_code=status.HTTP_200_OK)
def soft_delete_asset(asset_id: str):
    """Soft-deletes an asset, marking it offline while preserving historical telemetry references."""
    svc = get_telemetry_service()
    success = svc.delete_asset(asset_id)
    if not success:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Asset '{asset_id}' not found.")
    return {"status": "success", "message": f"Asset '{asset_id}' has been deactivated (soft deleted)."}


# -------------------------------------------------------------
# Sensor Endpoints
# -------------------------------------------------------------

@telemetry_router.post("/sensors", response_model=Sensor, status_code=status.HTTP_201_CREATED)
def register_sensor(req: SensorRegistrationRequest):
    """Registers a new physical or virtual sensor on an asset."""
    svc = get_telemetry_service()
    try:
        sensor = svc.create_sensor_from_request(req)
        return sensor
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@telemetry_router.get("/sensors", response_model=List[Sensor])
def list_sensors(asset_id: Optional[str] = Query(None, description="Optional asset filter")):
    """Lists registered sensors, optionally filtered by asset ID."""
    svc = get_telemetry_service()
    return svc.list_sensors(asset_id=asset_id)


# -------------------------------------------------------------
# Telemetry Ingestion Endpoints
# -------------------------------------------------------------

@telemetry_router.post("/vibration/batches", status_code=status.HTTP_200_OK)
def ingest_vibration_batch(batch: TelemetryBatch):
    """
    Submits a batch of high-frequency vibration waveform samples.
    Validates quality, slices sliding windows, and extracts operational features.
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
def ingest_scalar_reading(reading: ScalarReading):
    """Submits a single scalar measurement (temperature, RPM, pressure)."""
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
def get_latest_telemetry(asset_id: str):
    """Returns the most recent processed window, operational features, and scalar readings."""
    svc = get_telemetry_service()
    try:
        return svc.get_latest_asset_telemetry(asset_id)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))


@telemetry_router.get("/assets/{asset_id}/features")
def get_calculated_features(asset_id: str, limit: int = Query(50, ge=1, le=500)):
    """Returns calculated operational vibration features for an asset."""
    svc = get_telemetry_service()
    feats = svc.get_historical_features(asset_id, limit=limit)
    return {"asset_id": asset_id, "count": len(feats), "features": [f.model_dump() for f in feats]}


@telemetry_router.get("/assets/{asset_id}/windows")
def get_processed_windows(asset_id: str, limit: int = Query(10, ge=1, le=50)):
    """Returns recently processed waveform windows for visualization."""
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
def get_telemetry_pipeline_health():
    """Returns data quality metrics, batch counters, and pipeline health."""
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
def trigger_simulation_step(condition: Optional[SimulationCondition] = Query(None)):
    """
    Triggers one deterministic simulation step through the real ingestion and windowing pipeline.
    """
    svc = get_telemetry_service()
    res = svc.run_simulation_step(condition=condition)
    return {
        "status": "success",
        "simulation_result": res,
    }
