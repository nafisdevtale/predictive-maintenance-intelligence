"""
AI4I Machine Failure Inference Adapter.
Wraps the existing AI4I ProductionPredictor baseline to emit standardized PredictionResult objects
without modifying legacy pipeline weights, thresholds, or API behavior.
"""

from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd

from src.inference.base import BaseInferenceAdapter
from src.models.predictor import ProductionPredictor, get_predictor
from src.registry.schema_registry import FeatureSchemaRegistry
from src.schemas.prediction import PredictionResult
from src.schemas.registry_schemas import ModelRecord


class AI4IInferenceAdapter(BaseInferenceAdapter):
    """
    Adapter for the production AI4I 2020 predictive maintenance machine failure pipeline.
    Maintains compatibility with legacy ProductionPredictor while wrapping outputs in standard contracts.
    """

    def __init__(
        self,
        model_record: ModelRecord,
        schema_registry: Optional[FeatureSchemaRegistry] = None,
        predictor: Optional[ProductionPredictor] = None,
    ) -> None:
        super().__init__(model_record=model_record, schema_registry=schema_registry)
        self.predictor = predictor or get_predictor()

    def validate_input(self, data: Any) -> pd.DataFrame:
        """
        Validates telemetry data against the ai4i_tabular_v1 schema and physical plausibility rules.
        """
        validated_df = self.schema_registry.validate_features(
            schema_id=self.model_record.feature_schema_id,
            data=data,
            allow_extra_columns=False,
        )
        if not isinstance(validated_df, pd.DataFrame):
            validated_df = pd.DataFrame(validated_df, columns=self.model_record.class_mapping)

        # Apply legacy domain plausibility checks
        self.predictor.validate_inputs(validated_df)
        return validated_df

    def predict(
        self,
        data: Union[pd.DataFrame, Dict[str, Any], List[Dict[str, Any]]],
    ) -> List[PredictionResult]:
        """
        Executes prediction on validated telemetry and maps results into uniform PredictionResult items.
        """
        validated_df = self.validate_input(data)
        legacy_results = self.predictor.predict(validated_df)

        results: List[PredictionResult] = []
        for idx, row in enumerate(legacy_results):
            score = float(row["estimated_anomaly_score"])
            label = int(row["predicted_label"])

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
                predicted_class=label,
                class_scores={
                    "0": round(1.0 - score, 4),
                    "1": round(score, 4),
                },
                probability_status="STATISTICAL_ESTIMATE",
                warnings=[
                    "Educational benchmark demonstration only; not certified for safety-critical real-world machinery.",
                ],
                provenance={
                    "artifact_location": self.model_record.artifact_location,
                    "artifact_checksum": self.model_record.artifact_checksum,
                    "decision_threshold": row["decision_threshold"],
                    "warning_threshold": row["warning_threshold"],
                },
                details={
                    "estimated_anomaly_score": score,
                    "status": row["status"],
                    "risk_level": row["risk_level"],
                    "decision_threshold": row["decision_threshold"],
                    "warning_threshold": row["warning_threshold"],
                    "warning_threshold_ratio": row["warning_threshold_ratio"],
                    "safety_disclaimer": row["safety_disclaimer"],
                },
            )
            results.append(result)

        return results

    def get_metadata(self) -> Dict[str, Any]:
        """Returns metadata and validation protocols from model record."""
        return self.model_record.model_dump()
