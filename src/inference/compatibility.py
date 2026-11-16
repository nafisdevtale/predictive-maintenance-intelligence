"""
Model and Dataset Compatibility Engine for Predictive Maintenance Intelligence System.
Validates multi-dimensional request constraints across dataset identity, model track,
task type, feature schemas, versions, and lifecycle states before any inference.
"""

from typing import Any, Dict, Optional, Tuple
from src.registry.dataset_registry import DatasetRegistry, get_dataset_registry
from src.registry.exceptions import (
    CompatibilityError,
    DatasetUnavailableError,
    IncompatibleTaskError,
    IncompatibleTrackError,
    ModelUnavailableError,
    UnknownDatasetError,
    UnknownModelError,
)
from src.registry.model_registry import ModelRegistry, get_model_registry
from src.registry.schema_registry import FeatureSchemaRegistry, get_schema_registry
from src.schemas.prediction import InferenceRequest
from src.schemas.registry_schemas import ModelLifecycleState, ModelRecord


# =============================================================================
# CANONICAL REGISTRY ALIAS RESOLUTION MAPPINGS
# Maps documented external aliases to authoritative canonical Stage 3C identifiers.
# =============================================================================
DATASET_ALIASES: Dict[str, str] = {
    "ai4i": "ai4i_machine_failure",
    "ai4i_2020": "ai4i_machine_failure",
    "ai4i_2020_raw": "ai4i_machine_failure",
    "ai4i_machine_failure": "ai4i_machine_failure",
    "cwru": "cwru_bearing",
    "cwru_bearing_processed_v1": "cwru_bearing",
    "cwru_bearing": "cwru_bearing",
}

TASK_ALIASES: Dict[str, str] = {
    "binary_classification": "ai4i_machine_failure_classification",
    "ai4i_failure_prediction": "ai4i_machine_failure_classification",
    "ai4i_machine_failure_classification": "ai4i_machine_failure_classification",
    "multiclass_classification": "cwru_bearing_fault_4class",
    "4class": "cwru_bearing_fault_4class",
    "cwru_4class": "cwru_bearing_fault_4class",
    "cwru_bearing_fault_4class": "cwru_bearing_fault_4class",
    "fault_diagnosis": "cwru_bearing_fault_3class",
    "3class": "cwru_bearing_fault_3class",
    "cwru_3class": "cwru_bearing_fault_3class",
    "three_class_fault_mode_diagnosis": "cwru_bearing_fault_3class",
    "cwru_bearing_fault_3class": "cwru_bearing_fault_3class",
}

MODEL_ALIASES: Dict[str, str] = {
    "ai4i_rf_production_v1": "ai4i_machine_failure_rf_production",
    "ai4i_production_rf": "ai4i_machine_failure_rf_production",
    "ai4i_machine_failure_rf_production": "ai4i_machine_failure_rf_production",
    "cwru_rf_4class_v1": "cwru_bearing_fault_4class_rf_v1",
    "cwru_bearing_fault_4class_rf_v1": "cwru_bearing_fault_4class_rf_v1",
    "cwru_rf_3class_v1": "cwru_bearing_fault_3class_rf_v1",
    "cwru_bearing_fault_3class_rf_v1": "cwru_bearing_fault_3class_rf_v1",
}

SCHEMA_ALIASES: Dict[str, str] = {
    "ai4i_process_features_v1": "ai4i_tabular_v1",
    "ai4i_tabular_v1": "ai4i_tabular_v1",
    "cwru_time_freq_16feat_v1": "cwru_time_freq_16feat_v1",
}

TRACK_ALIASES: Dict[str, str] = {
    "ai4i": "ai4i_machine_failure",
    "ai4i_machine_failure": "ai4i_machine_failure",
    "cwru": "cwru_bearing_fault",
    "cwru_bearing": "cwru_bearing_fault",
    "cwru_bearing_fault": "cwru_bearing_fault",
}


def resolve_dataset_id(dataset_id: str) -> str:
    """Resolves an external or shorthand alias to its canonical DatasetRegistry ID."""
    return DATASET_ALIASES.get(dataset_id, dataset_id)


def resolve_task_id(task_id: str) -> str:
    """Resolves an external or shorthand alias to its canonical Task ID."""
    return TASK_ALIASES.get(task_id, task_id)


def resolve_model_id(model_id: str) -> str:
    """Resolves an external or shorthand alias to its canonical ModelRegistry ID."""
    return MODEL_ALIASES.get(model_id, model_id)


def resolve_schema_id(schema_id: str) -> str:
    """Resolves an external or shorthand alias to its canonical FeatureSchemaRegistry ID."""
    return SCHEMA_ALIASES.get(schema_id, schema_id)


def resolve_track_id(track_id: str) -> str:
    """Resolves an external or shorthand alias to its canonical Model Track ID."""
    return TRACK_ALIASES.get(track_id, track_id)


class CompatibilityEngine:
    """
    Validates structural and semantic compatibility between datasets, tasks, schemas, and models.
    Guarantees strict prevention of cross-track inference, mismatched tasks, and silent fallbacks.
    """

    def __init__(
        self,
        dataset_registry: Optional[DatasetRegistry] = None,
        schema_registry: Optional[FeatureSchemaRegistry] = None,
        model_registry: Optional[ModelRegistry] = None,
    ) -> None:
        self.dataset_registry = dataset_registry or get_dataset_registry()
        self.schema_registry = schema_registry or get_schema_registry()
        self.model_registry = model_registry or get_model_registry()

    def validate_request(
        self,
        dataset_id: str,
        task_id: str,
        model_id: Optional[str] = None,
        feature_schema_id: Optional[str] = None,
        model_version: Optional[str] = None,
    ) -> ModelRecord:
        """
        Validates all identification and compatibility boundaries for an inference request.

        Parameters
        ----------
        dataset_id : str
            Dataset identifier (canonical or recognized alias).
        task_id : str
            Specific task identifier (canonical or recognized alias).
        model_id : Optional[str]
            Optional explicit model identifier (canonical or recognized alias).
        feature_schema_id : Optional[str]
            Optional explicit feature schema identifier (canonical or recognized alias).
        model_version : Optional[str]
            Optional explicit model version.

        Returns
        -------
        Validated ModelRecord ready for execution.
        """
        # 0. Canonical alias resolution
        dataset_id = resolve_dataset_id(dataset_id)
        task_id = resolve_task_id(task_id)
        if model_id is not None:
            model_id = resolve_model_id(model_id)
        if feature_schema_id is not None:
            feature_schema_id = resolve_schema_id(feature_schema_id)

        # 1. Dataset existence and availability
        dataset = self.dataset_registry.validate_dataset_for_inference(dataset_id)

        # 2. Task compatibility with dataset
        if task_id not in dataset.supported_task_ids:
            raise IncompatibleTaskError(
                f"Task '{task_id}' is not supported by dataset '{dataset_id}'. "
                f"Supported tasks for '{dataset_id}': {dataset.supported_task_ids}"
            )

        # 3. Model resolution and track binding
        if model_id is not None:
            model = self.model_registry.get_model(model_id)

            # Prevent cross-track invocation (e.g. AI4I model on CWRU dataset or vice versa)
            if model.dataset_id != dataset_id:
                raise IncompatibleTrackError(
                    f"Cross-track invocation blocked: Model '{model_id}' belongs to dataset "
                    f"'{model.dataset_id}' (track '{model.model_track_id}'), but request targeted dataset '{dataset_id}'."
                )

            # Prevent task mismatch (e.g. 3-class model on 4-class task)
            if model.task_id != task_id:
                raise IncompatibleTaskError(
                    f"Model task mismatch: Model '{model_id}' is configured for task '{model.task_id}', "
                    f"but request requested task '{task_id}'."
                )
        else:
            model = self.model_registry.resolve_default_model(dataset_id=dataset_id, task_id=task_id)

        # 4. Lifecycle state verification
        if model.acceptance_status in [ModelLifecycleState.UNAVAILABLE, ModelLifecycleState.DEPRECATED]:
            raise ModelUnavailableError(
                f"Model '{model.model_id}' cannot be executed because its lifecycle state is '{model.acceptance_status.value}'."
            )

        # 5. Model version verification
        if model_version is not None and model.model_version != model_version:
            raise CompatibilityError(
                f"Version mismatch for model '{model.model_id}': Requested version '{model_version}', "
                f"but registered model version is '{model.model_version}'."
            )

        # 6. Feature schema compatibility
        if feature_schema_id is not None:
            if feature_schema_id != model.feature_schema_id:
                raise IncompatibleTrackError(
                    f"Schema mismatch: Request specified schema '{feature_schema_id}', "
                    f"but model '{model.model_id}' strictly requires schema '{model.feature_schema_id}'."
                )

        if model.feature_schema_id not in dataset.associated_feature_schema_ids:
            raise CompatibilityError(
                f"Model feature schema '{model.feature_schema_id}' is not registered under dataset '{dataset_id}'. "
                f"Associated schemas: {dataset.associated_feature_schema_ids}"
            )

        return model

    def validate_input_features(
        self,
        model_record: ModelRecord,
        features: Any,
        allow_extra_columns: bool = False,
    ) -> Any:
        """
        Validates incoming features against the model's required feature schema.
        Delegates to FeatureSchemaRegistry for missing-value, shape, and type checks.
        """
        return self.schema_registry.validate_features(
            schema_id=model_record.feature_schema_id,
            data=features,
            allow_extra_columns=allow_extra_columns,
        )


# Singleton instance
_COMPATIBILITY_ENGINE_INSTANCE: Optional[CompatibilityEngine] = None


def get_compatibility_engine() -> CompatibilityEngine:
    """Returns the singleton instance of CompatibilityEngine."""
    global _COMPATIBILITY_ENGINE_INSTANCE
    if _COMPATIBILITY_ENGINE_INSTANCE is None:
        _COMPATIBILITY_ENGINE_INSTANCE = CompatibilityEngine()
    return _COMPATIBILITY_ENGINE_INSTANCE
