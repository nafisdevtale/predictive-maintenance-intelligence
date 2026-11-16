"""
Track-Aware Inference Engine for Predictive Maintenance Intelligence System.
Orchestrates request validation, compatibility checks, model resolution, adapter execution,
and audit record generation across independent dataset tracks.
"""

from typing import Dict, List, Optional
from src.inference.adapters.ai4i_adapter import AI4IInferenceAdapter
from src.inference.adapters.cwru_adapter import (
    CWRUFourClassAdapter,
    CWRUThreeClassAdapter,
)
from src.inference.base import BaseInferenceAdapter
from src.inference.compatibility import CompatibilityEngine, get_compatibility_engine
from src.inference.loader import ArtifactLoader, get_artifact_loader
from src.registry.dataset_registry import DatasetRegistry, get_dataset_registry
from src.registry.exceptions import CompatibilityError
from src.registry.model_registry import ModelRegistry, get_model_registry
from src.registry.schema_registry import FeatureSchemaRegistry, get_schema_registry
from src.schemas.prediction import (
    InferenceRequest,
    PredictionAuditRecord,
    PredictionResult,
)
from src.schemas.registry_schemas import ModelRecord


class InferenceEngine:
    """
    Central orchestration engine for multi-track industrial predictive maintenance inference.
    Executes end-to-end flow:
    InferenceRequest -> Compatibility Validation -> Model Resolution -> Adapter Dispatch -> PredictionResult & Audit
    """

    def __init__(
        self,
        compatibility_engine: Optional[CompatibilityEngine] = None,
        dataset_registry: Optional[DatasetRegistry] = None,
        schema_registry: Optional[FeatureSchemaRegistry] = None,
        model_registry: Optional[ModelRegistry] = None,
        loader: Optional[ArtifactLoader] = None,
    ) -> None:
        self.dataset_registry = dataset_registry or get_dataset_registry()
        self.schema_registry = schema_registry or get_schema_registry()
        self.model_registry = model_registry or get_model_registry()
        self.compatibility_engine = compatibility_engine or get_compatibility_engine()
        self.loader = loader or get_artifact_loader()
        self._adapters: Dict[str, BaseInferenceAdapter] = {}
        self._audit_records: List[PredictionAuditRecord] = []

    def get_adapter(self, model_record: ModelRecord) -> BaseInferenceAdapter:
        """
        Retrieves or initializes a dedicated inference adapter for the specified model record.
        Adapters are cached in-memory to prevent repeated initialization overhead.
        """
        if model_record.model_id in self._adapters:
            return self._adapters[model_record.model_id]

        adapter: BaseInferenceAdapter
        if model_record.model_id == "ai4i_machine_failure_rf_production":
            adapter = AI4IInferenceAdapter(
                model_record=model_record,
                schema_registry=self.schema_registry,
            )
        elif model_record.model_id == "cwru_bearing_fault_4class_rf_v1":
            adapter = CWRUFourClassAdapter(
                model_record=model_record,
                schema_registry=self.schema_registry,
                loader=self.loader,
            )
        elif model_record.model_id == "cwru_bearing_fault_3class_rf_v1":
            adapter = CWRUThreeClassAdapter(
                model_record=model_record,
                schema_registry=self.schema_registry,
                loader=self.loader,
            )
        else:
            raise CompatibilityError(
                f"No dedicated inference adapter registered for model identifier '{model_record.model_id}'."
            )

        self._adapters[model_record.model_id] = adapter
        return adapter

    def predict(self, request: InferenceRequest) -> List[PredictionResult]:
        """
        Executes end-to-end track-aware prediction for an inference request.

        Parameters
        ----------
        request : InferenceRequest
            Validated request object containing dataset_id, task_id, optional model/schema ids, and features.

        Returns
        -------
        List of standardized PredictionResult objects.
        """
        # 1. Compatibility and boundaries validation
        model_record = self.compatibility_engine.validate_request(
            dataset_id=request.dataset_id,
            task_id=request.task_id,
            model_id=request.model_id,
            feature_schema_id=request.feature_schema_id,
            model_version=request.model_version,
        )

        # 2. Adapter resolution
        adapter = self.get_adapter(model_record)

        # 3. Execution
        results = adapter.predict(request.features)

        # 4. Audit trail generation
        audit_warnings: List[str] = []
        for r in results:
            audit_warnings.extend(r.warnings)
        audit_warnings = list(set(audit_warnings))

        audit_record = PredictionAuditRecord(
            dataset_id=model_record.dataset_id,
            model_id=model_record.model_id,
            model_version=model_record.model_version,
            feature_schema_id=model_record.feature_schema_id,
            sample_count=len(results),
            validation_status="PASSED",
            warnings=audit_warnings,
            prediction_ids=[r.prediction_id for r in results],
        )
        self._audit_records.append(audit_record)

        return results

    def get_audit_records(self) -> List[PredictionAuditRecord]:
        """Returns the in-memory prediction audit log."""
        return list(self._audit_records)

    def clear_audit_records(self) -> None:
        """Clears the in-memory prediction audit log."""
        self._audit_records.clear()


# Module-level default engine
_ENGINE_INSTANCE: Optional[InferenceEngine] = None


def get_inference_engine() -> InferenceEngine:
    """Returns the singleton instance of InferenceEngine."""
    global _ENGINE_INSTANCE
    if _ENGINE_INSTANCE is None:
        _ENGINE_INSTANCE = InferenceEngine()
    return _ENGINE_INSTANCE
