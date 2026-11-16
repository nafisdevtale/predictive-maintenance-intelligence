"""
FastAPI Router for Predictive Diagnostics, Anomaly Monitoring, Alerts & Explainability (Stage 4B).
"""

from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel

from src.diagnostics.models import (
    DiagnosticSummary,
    AlertRecord,
    AlertStatus,
    ModelExplanationResult,
)
from src.diagnostics.service import get_diagnostic_service
from src.diagnostics.explainability import explain_ai4i_prediction, explain_cwru_prediction

diagnostics_router = APIRouter(prefix="/api/v2/diagnostics", tags=["Predictive Diagnostics"])


class AlertAcknowledgeRequest(BaseModel):
    acknowledged_by: Optional[str] = "Plant Operator"


class AlertResolveRequest(BaseModel):
    resolved_by: Optional[str] = "Maintenance Engineer"
    resolution_notes: Optional[str] = "Inspected and replaced lubricant / re-aligned coupling."


@diagnostics_router.get("/assets/{asset_id}/summary", response_model=DiagnosticSummary)
def get_asset_diagnostic_summary(asset_id: str):
    """Returns the unified diagnostic summary for an asset."""
    svc = get_diagnostic_service()
    try:
        return svc.get_asset_diagnostic_summary(asset_id)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))


@diagnostics_router.get("/assets/{asset_id}/trends")
def get_condition_trends(asset_id: str, limit: int = Query(100, ge=1, le=500)):
    """Returns historical condition monitoring trends (RMS, peak, crest, anomaly score)."""
    svc = get_diagnostic_service()
    return svc.get_condition_trends(asset_id, limit=limit)


@diagnostics_router.get("/alerts", response_model=List[AlertRecord])
def list_alerts(
    asset_id: Optional[str] = Query(None),
    status_filter: Optional[AlertStatus] = Query(None),
):
    """Lists alerts, optionally filtered by asset ID or status."""
    svc = get_diagnostic_service()
    return svc.alert_manager.list_alerts(asset_id=asset_id, status_filter=status_filter)


@diagnostics_router.post("/alerts/{alert_id}/acknowledge", response_model=AlertRecord)
def acknowledge_alert(alert_id: str, req: AlertAcknowledgeRequest):
    """Acknowledges an active alert."""
    svc = get_diagnostic_service()
    record = svc.alert_manager.acknowledge_alert(alert_id, acknowledged_by=req.acknowledged_by or "Operator")
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Alert '{alert_id}' not found.")
    return record


@diagnostics_router.post("/alerts/{alert_id}/resolve", response_model=AlertRecord)
def resolve_alert(alert_id: str, req: AlertResolveRequest):
    """Resolves an alert with resolution notes."""
    svc = get_diagnostic_service()
    record = svc.alert_manager.resolve_alert(
        alert_id,
        resolved_by=req.resolved_by or "Maintainer",
        notes=req.resolution_notes or "",
    )
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Alert '{alert_id}' not found.")
    return record


@diagnostics_router.post("/explain/ai4i", response_model=ModelExplanationResult)
def explain_ai4i(payload: Dict[str, Any]):
    """
    Computes exact additive Saabas decision-tree path probability decomposition for an AI4I process reading.
    """
    try:
        return explain_ai4i_prediction(payload)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Explainability failure: {str(e)}")


@diagnostics_router.post("/explain/cwru", response_model=ModelExplanationResult)
def explain_cwru(
    payload: Dict[str, float],
    model_id: str = Query("cwru_bearing_fault_4class_rf_v1"),
):
    """
    Computes local tree feature attributions for a CWRU 16-feature input vector.
    Discloses uncalibrated probability and research benchmark status.
    """
    try:
        return explain_cwru_prediction(payload, model_id=model_id)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Explainability failure: {str(e)}")
