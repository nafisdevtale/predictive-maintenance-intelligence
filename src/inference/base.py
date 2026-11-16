"""
Base abstract interface for track-aware predictive maintenance inference adapters.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from src.registry.schema_registry import FeatureSchemaRegistry, get_schema_registry
from src.schemas.prediction import PredictionResult
from src.schemas.registry_schemas import ModelRecord


class BaseInferenceAdapter(ABC):
    """
    Abstract base class for dataset and task-specific model inference adapters.
    Standardizes validation, prediction execution, and structured result generation.
    """

    def __init__(
        self,
        model_record: ModelRecord,
        schema_registry: Optional[FeatureSchemaRegistry] = None,
    ) -> None:
        self.model_record = model_record
        self.schema_registry = schema_registry or get_schema_registry()

    @property
    def model_id(self) -> str:
        return self.model_record.model_id

    @property
    def dataset_id(self) -> str:
        return self.model_record.dataset_id

    @property
    def task_id(self) -> str:
        return self.model_record.task_id

    @abstractmethod
    def validate_input(self, data: Any) -> Any:
        """Validates incoming feature data against the model's required schema."""
        pass

    @abstractmethod
    def predict(self, data: Any) -> List[PredictionResult]:
        """
        Executes model prediction and returns standardized PredictionResult items.
        Preserves exact task-specific class labels and uncalibrated probability semantics.
        """
        pass

    @abstractmethod
    def get_metadata(self) -> Dict[str, Any]:
        """Returns provenance, validation metrics, and configuration metadata."""
        pass
