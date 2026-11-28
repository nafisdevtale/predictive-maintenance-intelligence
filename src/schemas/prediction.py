"""
Standard prediction contract and audit record schemas for multi-dataset predictive maintenance.
Provides uniform outer response structures while preserving task-specific semantics.
"""

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, ConfigDict, Field, model_validator


class SensorInputSchema(BaseModel):
    """Canonical AI4I 2020 sensor input contract with domain bounds and physical temperature validation."""
    model_config = ConfigDict(populate_by_name=True)

    machine_type: Literal["L", "M", "H"] = Field(..., alias="Type")
    air_temp: float = Field(..., alias="Air temperature [K]", ge=250.0, le=350.0, allow_inf_nan=False)
    process_temp: float = Field(..., alias="Process temperature [K]", ge=250.0, le=350.0, allow_inf_nan=False)
    rotational_speed: float = Field(..., alias="Rotational speed [rpm]", ge=500.0, le=4000.0, allow_inf_nan=False)
    torque: float = Field(..., alias="Torque [Nm]", ge=0.0, le=150.0, allow_inf_nan=False)
    tool_wear: float = Field(..., alias="Tool wear [min]", ge=0.0, le=500.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_ai4i_temperatures(self) -> "SensorInputSchema":
        # AI4I benchmark specific physical constraint: process temp cannot be lower than ambient air temp
        if self.process_temp < self.air_temp:
            raise ValueError(
                "Physical plausibility violation (AI4I benchmark): Process temperature cannot be lower than "
                "ambient Air temperature during active milling operations."
            )
        return self

    def to_reading_dict(self) -> Dict[str, Any]:
        return {
            "Type": self.machine_type,
            "Air temperature [K]": self.air_temp,
            "Process temperature [K]": self.process_temp,
            "Rotational speed [rpm]": self.rotational_speed,
            "Torque [Nm]": self.torque,
            "Tool wear [min]": self.tool_wear,
        }


class InferenceRequest(BaseModel):
    """
    Standardized incoming request for track-aware inference.
    Supports DataFrame, ndarray, dict, or list of dicts.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    dataset_id: str = Field(..., description="Target dataset identifier, e.g. 'ai4i_machine_failure'")
    task_id: str = Field(..., description="Specific machine learning task identifier")
    model_id: Optional[str] = Field(None, description="Explicit model identifier; if None, default is resolved")
    model_version: Optional[str] = Field(None, description="Optional explicit model version requirement")
    feature_schema_id: Optional[str] = Field(None, description="Explicit schema identifier to assert against inputs")
    features: Any = Field(..., description="Raw or extracted features (DataFrame, ndarray, dict, list of dicts)")


class PredictionResult(BaseModel):
    """
    Uniform outer prediction payload supporting heterogeneous industrial maintenance tasks.
    Preserves exact task-specific class labels and uncalibrated probability semantics.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    prediction_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique UUID for this specific prediction item",
    )
    dataset_id: str = Field(..., description="Origin dataset identifier")
    model_track_id: str = Field(..., description="Model track identifier")
    model_id: str = Field(..., description="Exact model identifier utilized")
    model_version: str = Field(..., description="Model version")
    task_id: str = Field(..., description="Specific task evaluated")
    task_type: str = Field(..., description="Task category (e.g. binary_classification, multiclass_classification)")
    feature_schema_id: str = Field(..., description="Feature schema governing input representation")
    feature_schema_version: str = Field(..., description="Feature schema version")
    preprocessing_version: str = Field(..., description="Upstream preprocessing version")
    predicted_class: Union[str, int] = Field(..., description="Argmax prediction or thresholded class label")
    class_scores: Dict[str, float] = Field(
        ..., description="Model output score or probability distribution across valid task classes"
    )
    probability_status: str = Field(
        ..., description="Explicit calibration disclosure (e.g. UNCALIBRATED, STATISTICAL_ESTIMATE)"
    )
    prediction_timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO 8601 UTC timestamp of inference execution",
    )
    warnings: List[str] = Field(default_factory=list, description="Operational warnings or limitation notices")
    provenance: Dict[str, Any] = Field(
        default_factory=dict,
        description="Model artifact path, SHA-256 checksum, and training provenance metadata",
    )
    details: Dict[str, Any] = Field(
        default_factory=dict,
        description="Task-specific auxiliary data (e.g. anomaly scores, risk levels, physical units)",
    )


class PredictionAuditRecord(BaseModel):
    """
    Internal audit log structure for tracking batch or single inference requests.
    Supports in-memory inspection and structured JSON logging.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique UUID identifying the entire inference batch or call",
    )
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO 8601 UTC timestamp of inference request",
    )
    dataset_id: str = Field(..., description="Target dataset")
    model_id: str = Field(..., description="Executed model identifier")
    model_version: str = Field(..., description="Executed model version")
    feature_schema_id: str = Field(..., description="Applied feature schema")
    sample_count: int = Field(..., description="Number of samples evaluated")
    validation_status: str = Field(..., description="Status of input and compatibility validation (e.g. PASSED)")
    warnings: List[str] = Field(default_factory=list, description="Audit warnings surfaced during pipeline run")
    prediction_ids: List[str] = Field(..., description="List of generated prediction IDs")
