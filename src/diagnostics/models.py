"""
Diagnostic intelligence, anomaly detection, and alert management Pydantic models (Stage 4B).
"""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
import uuid
from pydantic import BaseModel, ConfigDict, Field


class AnomalyLevel(str, Enum):
    NORMAL = "NORMAL"
    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class AlertStatus(str, Enum):
    CREATED = "CREATED"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    INVESTIGATING = "INVESTIGATING"
    RESOLVED = "RESOLVED"
    CLOSED = "CLOSED"


class AnomalyResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    anomaly_id: str = Field(default_factory=lambda: f"anom_{uuid.uuid4().hex[:12]}")
    asset_id: str
    sensor_id: str
    window_id: str
    model_id: str = "operational_isolation_forest_v1"
    model_version: str = "1.0.0"
    anomaly_score: float = Field(..., ge=0.0, le=1.0, description="Continuous anomaly score [0.0, 1.0], not probability")
    anomaly_level: AnomalyLevel = AnomalyLevel.NORMAL
    contributing_features: List[Dict[str, Any]] = Field(default_factory=list, description="Ranked anomalous feature deviations")
    detected_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    baseline_reference: str = Field("healthy_baseline_v1", description="Baseline dataset or configuration ID")
    explanation: str = Field("", description="Human-readable physical explanation")
    data_quality_status: str = Field("GOOD", description="Data quality status during evaluation")


class AlertRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    alert_id: str = Field(default_factory=lambda: f"alt_{uuid.uuid4().hex[:12]}")
    asset_id: str
    sensor_id: str
    severity: AnomalyLevel
    status: AlertStatus = AlertStatus.CREATED
    title: str
    description: str
    trigger_anomaly_id: Optional[str] = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    acknowledged_by: Optional[str] = None
    acknowledged_at: Optional[str] = None
    resolved_by: Optional[str] = None
    resolved_at: Optional[str] = None
    resolution_notes: Optional[str] = None


class ModelExplanationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    explanation_id: str = Field(default_factory=lambda: f"exp_{uuid.uuid4().hex[:12]}")
    model_id: str
    model_track: str
    target_class_or_output: str
    base_value: float
    feature_attributions: List[Dict[str, Any]]
    summary: str
    disclaimer: str = (
        "Feature attributions explain tree-ensemble model decision boundaries; "
        "they do not establish physical causality or true defect mechanisms."
    )


class DiagnosticSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_id: str
    timestamp: str
    operating_status: str
    data_quality_status: str
    current_anomaly_level: AnomalyLevel
    current_anomaly_score: float
    active_alerts_count: int
    active_alerts: List[AlertRecord]
    latest_features: Optional[Dict[str, Any]] = None
    latest_benchmark_predictions: Optional[Dict[str, Any]] = None
    feature_deviations: List[Dict[str, Any]] = Field(default_factory=list)
