"""
Registry schema definitions for multi-dataset predictive maintenance architecture.
Defines metadata contracts for datasets, feature schemas, and models.
"""

from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union
from pydantic import BaseModel, ConfigDict, Field, field_validator


class CommercialUsageStatus(str, Enum):
    """Licensing and commercial rights status."""
    PERMITTED_WITH_ATTRIBUTION = "PERMITTED_WITH_ATTRIBUTION"
    RESTRICTED_RESEARCH_ONLY = "RESTRICTED_RESEARCH_ONLY"
    COMMERCIAL_RESTRICTED = "COMMERCIAL_RESTRICTED"
    UNCONFIRMED = "UNCONFIRMED"


class DatasetAvailability(str, Enum):
    """Physical availability status of dataset assets."""
    LOCAL_AVAILABLE = "LOCAL_AVAILABLE"
    PLANNED_CANDIDATE = "PLANNED_CANDIDATE"
    REMOTE_DOWNLOADABLE = "REMOTE_DOWNLOADABLE"
    UNAVAILABLE = "UNAVAILABLE"


class MissingValuePolicy(str, Enum):
    """Policy for handling NaN, Inf, or null values."""
    REJECT = "REJECT"
    RAISE_ERROR = "RAISE_ERROR"
    IMPUTE_MEDIAN = "IMPUTE_MEDIAN"
    FLAG_AND_REJECT = "FLAG_AND_REJECT"


class ModelLifecycleState(str, Enum):
    """Lifecycle states for registered machine learning models."""
    EXPERIMENTAL = "EXPERIMENTAL"
    ACCEPTED_RESEARCH = "ACCEPTED_RESEARCH"
    ACCEPTED_FOR_PRODUCTION = "ACCEPTED_FOR_PRODUCTION"
    DEPRECATED = "DEPRECATED"
    UNAVAILABLE = "UNAVAILABLE"


class ProbabilityStatus(str, Enum):
    """Explicit calibration status for model probability outputs."""
    UNCALIBRATED = "UNCALIBRATED"
    STATISTICAL_ESTIMATE = "STATISTICAL_ESTIMATE"
    CALIBRATED_EMPIRICAL = "CALIBRATED_EMPIRICAL"
    CALIBRATED_PLATT = "CALIBRATED_PLATT"
    CALIBRATED_ISOTONIC = "CALIBRATED_ISOTONIC"
    UNCALIBRATED_OVERCONFIDENT = "UNCALIBRATED_OVERCONFIDENT"


class DatasetRecord(BaseModel):
    """Metadata specification for an independent dataset."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_id: str = Field(..., description="Unique dataset identifier, e.g. 'ai4i_machine_failure'")
    dataset_name: str = Field(..., description="Human-readable title of the dataset")
    source: str = Field(..., description="Institutional or academic origin")
    dataset_version: str = Field(..., description="Dataset release or preprocessing version")
    licence: str = Field(..., description="Formal license designation")
    commercial_usage_status: CommercialUsageStatus = Field(
        ..., description="Commercial usage permission classification"
    )
    data_format: str = Field(..., description="Physical format (e.g. 'tabular_csv', 'vibration_time_series_mat_npy')")
    description: str = Field(..., description="Summary of dataset domain and machinery")
    supported_task_ids: List[str] = Field(..., description="List of valid task identifiers for this dataset")
    associated_feature_schema_ids: List[str] = Field(
        ..., description="List of valid feature schemas associated with this dataset"
    )
    provenance: str = Field(..., description="Canonical source URL or DOI")
    availability_status: DatasetAvailability = Field(
        ..., description="Local physical readiness of data files"
    )


class FeatureSchemaRecord(BaseModel):
    """Independently versioned feature contract."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    feature_schema_id: str = Field(..., description="Unique schema identifier, e.g. 'cwru_time_freq_16feat_v1'")
    schema_version: str = Field(..., description="Semantic version string, e.g. '1.0.0'")
    dataset_id: str = Field(..., description="Associated dataset identifier")
    feature_names: List[str] = Field(..., description="Complete list of accepted feature names")
    feature_order: List[str] = Field(..., description="Exact required feature ordering")
    feature_types: Dict[str, str] = Field(..., description="Mapping of feature name to expected data type")
    feature_units: Dict[str, str] = Field(..., description="Mapping of feature name to physical or dimensionless unit")
    required_features: List[str] = Field(..., description="List of strictly required features")
    missing_value_policy: str = Field(..., description="Policy string on encountering missing values")
    preprocessing_version: str = Field(..., description="Upstream signal/data preprocessing version")
    description: str = Field(..., description="Summary of feature engineering semantics")
    feature_bounds: Optional[Dict[str, Tuple[Optional[float], Optional[float]]]] = Field(
        default=None,
        description="Optional mapping of feature name to (min_value, max_value) domain boundaries",
    )

    @field_validator("feature_order")
    @classmethod
    def validate_feature_order(cls, v: List[str], info) -> List[str]:
        names = info.data.get("feature_names")
        if names and set(v) != set(names):
            raise ValueError("feature_order must contain exactly the same elements as feature_names")
        if names and len(v) != len(names):
            raise ValueError("feature_order length must match feature_names length")
        return v


# Valid state transitions for model lifecycle
VALID_STATE_TRANSITIONS: Dict[ModelLifecycleState, List[ModelLifecycleState]] = {
    ModelLifecycleState.EXPERIMENTAL: [
        ModelLifecycleState.ACCEPTED_RESEARCH,
        ModelLifecycleState.DEPRECATED,
        ModelLifecycleState.UNAVAILABLE,
    ],
    ModelLifecycleState.ACCEPTED_RESEARCH: [
        ModelLifecycleState.ACCEPTED_FOR_PRODUCTION,
        ModelLifecycleState.EXPERIMENTAL,
        ModelLifecycleState.DEPRECATED,
        ModelLifecycleState.UNAVAILABLE,
    ],
    ModelLifecycleState.ACCEPTED_FOR_PRODUCTION: [
        ModelLifecycleState.DEPRECATED,
        ModelLifecycleState.UNAVAILABLE,
    ],
    ModelLifecycleState.DEPRECATED: [
        ModelLifecycleState.UNAVAILABLE,
    ],
    ModelLifecycleState.UNAVAILABLE: [
        ModelLifecycleState.EXPERIMENTAL,
    ],
}


class ModelRecord(BaseModel):
    """Metadata specification for a registered predictive maintenance model."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str = Field(..., description="Unique model identifier")
    model_track_id: str = Field(..., description="Model track identifier, e.g. 'cwru_bearing_fault'")
    dataset_id: str = Field(..., description="Dataset this model is bound to")
    task_id: str = Field(..., description="Target task identifier")
    task_type: str = Field(..., description="Type of task (e.g. binary_classification, multiclass_classification)")
    model_family: str = Field(..., description="Algorithm family (e.g. RandomForestClassifier)")
    model_version: str = Field(..., description="Model artifact version")
    feature_schema_id: str = Field(..., description="Required feature schema identifier")
    feature_schema_version: str = Field(..., description="Required feature schema version")
    preprocessing_version: str = Field(..., description="Required data preprocessing version")
    target_definition: str = Field(..., description="Domain description of target class labels")
    class_mapping: List[Union[str, int]] = Field(..., description="Ordered list of class labels or indices")
    training_configuration: Dict[str, Any] = Field(..., description="Hyperparameters and training settings")
    training_dataset_version: str = Field(..., description="Dataset version used for training")
    validation_protocols: List[str] = Field(..., description="List of evaluation protocols applied")
    validation_metrics: Dict[str, Any] = Field(..., description="Empirical benchmark performance metrics")
    calibration_status: str = Field(..., description="Probability calibration disclosure")
    artifact_location: str = Field(..., description="Relative filesystem path to serialized artifact")
    artifact_checksum: str = Field(..., description="SHA-256 hex digest of model artifact file")
    acceptance_status: ModelLifecycleState = Field(..., description="Current lifecycle state")
    known_limitations: List[str] = Field(..., description="Documented failure modes and bounds")
    created_at: str = Field(..., description="ISO 8601 timestamp of model creation")


def validate_lifecycle_transition(
    current_state: ModelLifecycleState,
    new_state: ModelLifecycleState,
) -> bool:
    """
    Validates whether a transition between model lifecycle states is allowed.
    Raises ValueError if transition is invalid.
    """
    if current_state == new_state:
        return True
    allowed = VALID_STATE_TRANSITIONS.get(current_state, [])
    if new_state not in allowed:
        raise ValueError(
            f"Invalid model lifecycle transition from {current_state.value} to {new_state.value}. "
            f"Allowed target states: {[s.value for s in allowed]}"
        )
    return True
