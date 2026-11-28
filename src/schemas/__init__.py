"""
Multi-dataset architecture schema definitions.
Provides type-safe models for dataset records, feature schemas, model registry entries,
and prediction contracts.
"""

from src.schemas.registry_schemas import (
    CommercialUsageStatus,
    DatasetAvailability,
    DatasetRecord,
    FeatureSchemaRecord,
    MissingValuePolicy,
    ModelLifecycleState,
    ModelRecord,
    ProbabilityStatus,
)
from src.schemas.prediction import (
    InferenceRequest,
    PredictionAuditRecord,
    PredictionResult,
    SensorInputSchema,
)

__all__ = [
    "CommercialUsageStatus",
    "DatasetAvailability",
    "DatasetRecord",
    "FeatureSchemaRecord",
    "MissingValuePolicy",
    "ModelLifecycleState",
    "ModelRecord",
    "ProbabilityStatus",
    "InferenceRequest",
    "PredictionAuditRecord",
    "PredictionResult",
    "SensorInputSchema",
]
