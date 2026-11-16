"""
CWRU Bearing Fault Inference Adapters.
Provides four-class health-state classification and three-class fault-mode diagnosis
adapters for the accepted CWRU research benchmark models.
"""

from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd

from src.inference.base import BaseInferenceAdapter
from src.inference.loader import ArtifactLoader, get_artifact_loader
from src.registry.schema_registry import FeatureSchemaRegistry
from src.schemas.prediction import PredictionResult
from src.schemas.registry_schemas import ModelRecord


class CWRUFourClassAdapter(BaseInferenceAdapter):
    """
    Adapter for the accepted 4-class CWRU bearing fault benchmark model.
    Predicts: ['Ball', 'Inner Race', 'Normal', 'Outer Race'].
    Probabilities are explicitly flagged as UNCALIBRATED.
    """

    def __init__(
        self,
        model_record: ModelRecord,
        schema_registry: Optional[FeatureSchemaRegistry] = None,
        loader: Optional[ArtifactLoader] = None,
    ) -> None:
        super().__init__(model_record=model_record, schema_registry=schema_registry)
        self.loader = loader or get_artifact_loader()
        self.pipeline = self.loader.load_artifact(
            relative_path=self.model_record.artifact_location,
            expected_sha256=self.model_record.artifact_checksum,
        )

    def validate_input(self, data: Any) -> np.ndarray:
        """
        Validates feature data against cwru_time_freq_16feat_v1 schema.
        Enforces exact 16-feature column ordering and strict non-finite value rejection.
        """
        validated = self.schema_registry.validate_features(
            schema_id=self.model_record.feature_schema_id,
            data=data,
            allow_extra_columns=False,
        )
        if isinstance(validated, pd.DataFrame):
            return validated.values.astype(np.float64)
        return validated

    def predict(
        self,
        data: Union[pd.DataFrame, np.ndarray, Dict[str, Any], List[Dict[str, Any]]],
    ) -> List[PredictionResult]:
        """
        Executes four-class bearing fault prediction.
        Returns standardized PredictionResult items with UNCALIBRATED probability status.
        """
        X_arr = self.validate_input(data)

        raw_preds = self.pipeline.predict(X_arr)
        raw_probas = self.pipeline.predict_proba(X_arr)
        classes = list(self.pipeline.classes_)

        results: List[PredictionResult] = []
        for i in range(len(raw_preds)):
            predicted_label = str(raw_preds[i])
            scores = {
                cls_name: round(float(raw_probas[i, idx]), 4)
                for idx, cls_name in enumerate(classes)
            }

            result = PredictionResult(
                dataset_id=self.dataset_id,
                model_track_id=self.model_record.model_track_id,
                model_id=self.model_id,
                model_version=self.model_record.model_version,
                task_id=self.task_id,
                task_type=self.model_record.task_type,
                feature_schema_id=self.model_record.feature_schema_id,
                feature_schema_version=self.model_record.feature_schema_version,
                preprocessing_version=self.model_record.preprocessing_version,
                predicted_class=predicted_label,
                class_scores=scores,
                probability_status="UNCALIBRATED",
                warnings=[
                    "UNCALIBRATED probabilities: raw tree-ensemble frequencies; do not interpret as true physical certainty.",
                    "Normal baseline contains 1 physical specimen (4 runs); cannot support specimen-independent 4-class generalization.",
                    "Not certified for natural degradation or remaining useful life (RUL) estimation.",
                ],
                provenance={
                    "artifact_location": self.model_record.artifact_location,
                    "artifact_checksum": self.model_record.artifact_checksum,
                    "training_timestamp": self.model_record.created_at,
                },
                details={
                    "bearing_health_state": "NORMAL" if predicted_label == "Normal" else "FAULTY",
                    "class_index_map": {cls_name: idx for idx, cls_name in enumerate(classes)},
                    "model_family": self.model_record.model_family,
                },
            )
            results.append(result)

        return results

    def get_metadata(self) -> Dict[str, Any]:
        """Returns metadata and validation metrics from model record."""
        return self.model_record.model_dump()


class CWRUThreeClassAdapter(BaseInferenceAdapter):
    """
    Adapter for the accepted 3-class CWRU fault-mode diagnosis benchmark model.
    Predicts: ['Ball', 'Inner Race', 'Outer Race'].
    Normal state is strictly excluded from diagnosis classes.
    Probabilities are explicitly flagged as UNCALIBRATED.
    """

    def __init__(
        self,
        model_record: ModelRecord,
        schema_registry: Optional[FeatureSchemaRegistry] = None,
        loader: Optional[ArtifactLoader] = None,
    ) -> None:
        super().__init__(model_record=model_record, schema_registry=schema_registry)
        self.loader = loader or get_artifact_loader()
        self.pipeline = self.loader.load_artifact(
            relative_path=self.model_record.artifact_location,
            expected_sha256=self.model_record.artifact_checksum,
        )

    def validate_input(self, data: Any) -> np.ndarray:
        """
        Validates feature data against cwru_time_freq_16feat_v1 schema.
        Enforces exact 16-feature column ordering and strict non-finite value rejection.
        """
        validated = self.schema_registry.validate_features(
            schema_id=self.model_record.feature_schema_id,
            data=data,
            allow_extra_columns=False,
        )
        if isinstance(validated, pd.DataFrame):
            return validated.values.astype(np.float64)
        return validated

    def predict(
        self,
        data: Union[pd.DataFrame, np.ndarray, Dict[str, Any], List[Dict[str, Any]]],
    ) -> List[PredictionResult]:
        """
        Executes three-class fault mode diagnosis.
        Returns standardized PredictionResult items with UNCALIBRATED probability status.
        """
        X_arr = self.validate_input(data)

        raw_preds = self.pipeline.predict(X_arr)
        raw_probas = self.pipeline.predict_proba(X_arr)
        classes = list(self.pipeline.classes_)

        results: List[PredictionResult] = []
        for i in range(len(raw_preds)):
            predicted_label = str(raw_preds[i])
            scores = {
                cls_name: round(float(raw_probas[i, idx]), 4)
                for idx, cls_name in enumerate(classes)
            }

            result = PredictionResult(
                dataset_id=self.dataset_id,
                model_track_id=self.model_record.model_track_id,
                model_id=self.model_id,
                model_version=self.model_record.model_version,
                task_id=self.task_id,
                task_type=self.model_record.task_type,
                feature_schema_id=self.model_record.feature_schema_id,
                feature_schema_version=self.model_record.feature_schema_version,
                preprocessing_version=self.model_record.preprocessing_version,
                predicted_class=predicted_label,
                class_scores=scores,
                probability_status="UNCALIBRATED",
                warnings=[
                    "UNCALIBRATED probabilities: Brier score 0.7833 with severe overconfidence on 0.014-inch fault severities.",
                    "Normal class is strictly excluded; must NOT be used for healthy-vs-faulty discrimination.",
                    "Not certified as a general-purpose field diagnostic model on unseeded industrial bearings.",
                ],
                provenance={
                    "artifact_location": self.model_record.artifact_location,
                    "artifact_checksum": self.model_record.artifact_checksum,
                    "training_timestamp": self.model_record.created_at,
                },
                details={
                    "fault_mode": predicted_label,
                    "class_index_map": {cls_name: idx for idx, cls_name in enumerate(classes)},
                    "model_family": self.model_record.model_family,
                },
            )
            results.append(result)

        return results

    def get_metadata(self) -> Dict[str, Any]:
        """Returns metadata and validation metrics from model record."""
        return self.model_record.model_dump()
