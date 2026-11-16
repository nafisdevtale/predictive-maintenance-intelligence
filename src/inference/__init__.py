"""
Inference package for multi-dataset predictive maintenance architecture.
Provides base interfaces, artifact loading, compatibility validation, and track-aware inference engine.
"""

from src.inference.adapters import (
    AI4IInferenceAdapter,
    CWRUFourClassAdapter,
    CWRUThreeClassAdapter,
)
from src.inference.base import BaseInferenceAdapter
from src.inference.compatibility import (
    DATASET_ALIASES,
    MODEL_ALIASES,
    SCHEMA_ALIASES,
    TASK_ALIASES,
    TRACK_ALIASES,
    CompatibilityEngine,
    get_compatibility_engine,
    resolve_dataset_id,
    resolve_model_id,
    resolve_schema_id,
    resolve_task_id,
    resolve_track_id,
)
from src.inference.engine import InferenceEngine, get_inference_engine
from src.inference.loader import ArtifactLoader, get_artifact_loader

__all__ = [
    "BaseInferenceAdapter",
    "ArtifactLoader",
    "get_artifact_loader",
    "CompatibilityEngine",
    "get_compatibility_engine",
    "DATASET_ALIASES",
    "TASK_ALIASES",
    "MODEL_ALIASES",
    "SCHEMA_ALIASES",
    "TRACK_ALIASES",
    "resolve_dataset_id",
    "resolve_task_id",
    "resolve_model_id",
    "resolve_schema_id",
    "resolve_track_id",
    "AI4IInferenceAdapter",
    "CWRUFourClassAdapter",
    "CWRUThreeClassAdapter",
    "InferenceEngine",
    "get_inference_engine",
]
