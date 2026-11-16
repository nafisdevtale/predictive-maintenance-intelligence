"""
Custom exception hierarchy for the Predictive Maintenance multi-dataset registry and inference engine.
"""


class RegistryError(Exception):
    """Base exception for all registry operations."""
    pass


class UnknownDatasetError(RegistryError, KeyError):
    """Raised when an un-registered dataset identifier is requested."""
    pass


class DatasetUnavailableError(RegistryError, ValueError):
    """Raised when an existing dataset record is not locally available for inference (e.g. PLANNED_CANDIDATE)."""
    pass


class UnknownSchemaError(RegistryError, KeyError):
    """Raised when an unknown feature schema is requested."""
    pass


class SchemaValidationError(RegistryError, ValueError):
    """Raised when input features fail schema constraints (ordering, types, missing columns, non-finite values)."""
    pass


class MissingValueError(SchemaValidationError):
    """Raised when input features contain NaN, Inf, or null values under a strict REJECT policy."""
    pass


class UnknownModelError(RegistryError, KeyError):
    """Raised when a model identifier cannot be resolved in the model registry."""
    pass


class ModelUnavailableError(RegistryError, ValueError):
    """Raised when a model is in UNAVAILABLE or DEPRECATED lifecycle state."""
    pass


class IncompatibleTrackError(RegistryError, ValueError):
    """Raised when attempting cross-track inference between unrelated datasets (e.g. AI4I telemetry to CWRU model)."""
    pass


class IncompatibleTaskError(RegistryError, ValueError):
    """Raised when a model is invoked for an unsupported task (e.g. 3-class model for 4-class health classification)."""
    pass


class CompatibilityError(RegistryError, ValueError):
    """General error raised by CompatibilityEngine when a request's tuple of constraints cannot be satisfied."""
    pass


class ArtifactError(Exception):
    """Base exception for artifact loading and integrity operations."""
    pass


class ArtifactNotFoundError(ArtifactError, FileNotFoundError):
    """Raised when a model artifact file cannot be located on disk."""
    pass


class ArtifactIntegrityError(ArtifactError, RuntimeError):
    """Raised when a model artifact's SHA-256 checksum fails verification."""
    pass


class ArtifactSecurityError(ArtifactError, PermissionError):
    """Raised when an artifact path attempts directory traversal outside the project root."""
    pass
