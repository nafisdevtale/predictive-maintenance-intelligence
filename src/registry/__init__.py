"""
Registry package for multi-dataset predictive maintenance architecture.
Provides registries for datasets, feature schemas, models, and shared exceptions.
"""

from src.registry.dataset_registry import DatasetRegistry, get_dataset_registry
from src.registry.exceptions import (
    ArtifactError,
    ArtifactIntegrityError,
    ArtifactNotFoundError,
    ArtifactSecurityError,
    CompatibilityError,
    DatasetUnavailableError,
    IncompatibleTaskError,
    IncompatibleTrackError,
    MissingValueError,
    ModelUnavailableError,
    RegistryError,
    SchemaValidationError,
    UnknownDatasetError,
    UnknownModelError,
    UnknownSchemaError,
)
from src.registry.model_registry import ModelRegistry, get_model_registry
from src.registry.schema_registry import FeatureSchemaRegistry, get_schema_registry

__all__ = [
    "DatasetRegistry",
    "get_dataset_registry",
    "FeatureSchemaRegistry",
    "get_schema_registry",
    "ModelRegistry",
    "get_model_registry",
    "RegistryError",
    "UnknownDatasetError",
    "DatasetUnavailableError",
    "UnknownSchemaError",
    "SchemaValidationError",
    "MissingValueError",
    "UnknownModelError",
    "ModelUnavailableError",
    "IncompatibleTrackError",
    "IncompatibleTaskError",
    "CompatibilityError",
    "ArtifactError",
    "ArtifactNotFoundError",
    "ArtifactIntegrityError",
    "ArtifactSecurityError",
]
