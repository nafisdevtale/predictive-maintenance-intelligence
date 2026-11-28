"""
FastAPI Router for Predictive Diagnostics, Anomaly Monitoring, Alerts & Explainability (Stage 4B).
"""

from typing import Any, Dict, List, Optional
import uuid
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel

from src.diagnostics.models import (
    DiagnosticSummary,
    AlertRecord,
    AlertStatus,
    ModelExplanationResult,
)
from src.diagnostics.service import get_diagnostic_service
from src.diagnostics.explainability import explain_ai4i_prediction, explain_cwru_prediction
from src.schemas import SensorInputSchema
from src.security.auth import UserRole
from src.security.middleware import require_cwru_research_enabled, require_role
from src.storage.db import AuditRepository

diagnostics_router = APIRouter(prefix="/api/v2/diagnostics", tags=["Predictive Diagnostics"])


class AlertAcknowledgeRequest(BaseModel):
    acknowledged_by: Optional[str] = "Plant Operator"


class AlertResolveRequest(BaseModel):
    resolved_by: Optional[str] = "Maintenance Engineer"
    resolution_notes: Optional[str] = "Inspected and replaced lubricant / re-aligned coupling."


@diagnostics_router.get("/assets/{asset_id}/summary", response_model=DiagnosticSummary)
def get_asset_diagnostic_summary(
    asset_id: str,
    current_user: Dict[str, Any] = Depends(require_role(UserRole.VIEWER)),
):
    """Returns the unified diagnostic summary for an asset. Requires VIEWER or higher."""
    svc = get_diagnostic_service()
    try:
        return svc.get_asset_diagnostic_summary(asset_id)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))


@diagnostics_router.get("/assets/{asset_id}/trends")
def get_condition_trends(
    asset_id: str,
    limit: int = Query(100, ge=1, le=500),
    current_user: Dict[str, Any] = Depends(require_role(UserRole.VIEWER)),
):
    """Returns historical condition monitoring trends (RMS, peak, crest, anomaly score). Requires VIEWER or higher."""
    svc = get_diagnostic_service()
    return svc.get_condition_trends(asset_id, limit=limit)


@diagnostics_router.get("/alerts", response_model=List[AlertRecord])
def list_alerts(
    asset_id: Optional[str] = Query(None),
    status_filter: Optional[AlertStatus] = Query(None),
    current_user: Dict[str, Any] = Depends(require_role(UserRole.VIEWER)),
):
    """Lists alerts, optionally filtered by asset ID or status. Requires VIEWER or higher."""
    svc = get_diagnostic_service()
    return svc.alert_manager.list_alerts(asset_id=asset_id, status_filter=status_filter)


@diagnostics_router.post("/alerts/{alert_id}/acknowledge", response_model=AlertRecord)
def acknowledge_alert(
    alert_id: str,
    req: AlertAcknowledgeRequest,
    request: Request,
    current_user: Dict[str, Any] = Depends(require_role(UserRole.OPERATOR)),
):
    """
    Acknowledges an active alert.
    Requires OPERATOR or higher. Caller identity is strictly derived from the validated JWT token.
    """
    svc = get_diagnostic_service()
    actor_username = current_user.get("username", "OPERATOR")
    record = svc.alert_manager.acknowledge_alert(alert_id, acknowledged_by=actor_username)
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Alert '{alert_id}' not found.")

    client_ip = request.client.host if request.client else "unknown"
    AuditRepository().record(
        request_id=f"alert_ack_{uuid.uuid4().hex[:8]}",
        action="ALERT_ACKNOWLEDGED",
        resource_type="alert",
        resource_id=alert_id,
        user_id=current_user.get("sub"),
        client_ip=client_ip,
        status_code=200,
        details={"acknowledged_by": actor_username, "severity": record.severity.value},
    )
    return record


@diagnostics_router.post("/alerts/{alert_id}/resolve", response_model=AlertRecord)
def resolve_alert(
    alert_id: str,
    req: AlertResolveRequest,
    request: Request,
    current_user: Dict[str, Any] = Depends(require_role(UserRole.MAINTAINER)),
):
    """
    Resolves an alert with resolution notes.
    Requires MAINTAINER or ADMIN role. Caller identity is strictly derived from the validated JWT token.
    """
    svc = get_diagnostic_service()
    actor_username = current_user.get("username", "MAINTAINER")
    notes = req.resolution_notes or ""
    record = svc.alert_manager.resolve_alert(
        alert_id,
        resolved_by=actor_username,
        notes=notes,
    )
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Alert '{alert_id}' not found.")

    client_ip = request.client.host if request.client else "unknown"
    AuditRepository().record(
        request_id=f"alert_res_{uuid.uuid4().hex[:8]}",
        action="ALERT_RESOLVED",
        resource_type="alert",
        resource_id=alert_id,
        user_id=current_user.get("sub"),
        client_ip=client_ip,
        status_code=200,
        details={"resolved_by": actor_username, "notes": notes},
    )
    return record


@diagnostics_router.post("/explain/ai4i", response_model=ModelExplanationResult)
def explain_ai4i(
    payload: SensorInputSchema,
    current_user: Dict[str, Any] = Depends(require_role(UserRole.OPERATOR)),
):
    """
    Computes exact additive Saabas decision-tree path probability decomposition for an AI4I process reading.
    Validates inputs against SensorInputSchema (domain ranges, finite values, temperature plausibility).
    Requires OPERATOR or higher.
    """
    try:
        return explain_ai4i_prediction(payload.to_reading_dict())
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Explainability failure: {str(e)}")


@diagnostics_router.post("/explain/cwru", response_model=ModelExplanationResult)
def explain_cwru(
    payload: Dict[str, float],
    model_id: str = Query("cwru_bearing_fault_4class_rf_v1"),
    current_user: Dict[str, Any] = Depends(require_role(UserRole.OPERATOR)),
    _cwru_gate: None = Depends(require_cwru_research_enabled),
):
    """
    Computes local tree feature attributions for a CWRU 16-feature input vector.
    Enforces ENABLE_CWRU_RESEARCH_INFERENCE gating before loading or executing CWRU models.
    Discloses uncalibrated probability and research benchmark status.
    Requires OPERATOR or higher.
    """
    try:
        return explain_cwru_prediction(payload, model_id=model_id)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Explainability failure: {str(e)}")
