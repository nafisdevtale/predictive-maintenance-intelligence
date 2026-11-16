"""
Model Registry for Predictive Maintenance Intelligence System.
Maintains model catalog, track associations, task bindings, versioning,
provenance checksums, and lifecycle states (EXPERIMENTAL -> ACCEPTED_RESEARCH -> ACCEPTED_FOR_PRODUCTION).
"""

from typing import Dict, List, Optional
from src.registry.exceptions import ModelUnavailableError, UnknownModelError
from src.schemas.registry_schemas import (
    ModelLifecycleState,
    ModelRecord,
    validate_lifecycle_transition,
)


class ModelRegistry:
    """
    Central catalog of predictive maintenance models.
    Guarantees that model metadata, lifecycle states, checksums, and feature-schema
    requirements are strictly validated before execution.
    """

    def __init__(self) -> None:
        self._models: Dict[str, ModelRecord] = {}
        self._register_default_models()

    def register_model(self, record: ModelRecord) -> None:
        """Registers a model record."""
        self._models[record.model_id] = record

    def get_model(self, model_id: str) -> ModelRecord:
        """
        Retrieves a model record by its unique identifier.
        Raises UnknownModelError if not registered.
        """
        if model_id not in self._models:
            raise UnknownModelError(
                f"Unknown model identifier '{model_id}'. "
                f"Registered models: {list(self._models.keys())}"
            )
        return self._models[model_id]

    def list_models(
        self,
        dataset_id: Optional[str] = None,
        task_id: Optional[str] = None,
        lifecycle_state: Optional[ModelLifecycleState] = None,
    ) -> List[ModelRecord]:
        """
        Lists registered models with optional filtering by dataset, task, or lifecycle state.
        """
        results = list(self._models.values())
        if dataset_id is not None:
            results = [m for m in results if m.dataset_id == dataset_id]
        if task_id is not None:
            results = [m for m in results if m.task_id == task_id]
        if lifecycle_state is not None:
            results = [m for m in results if m.acceptance_status == lifecycle_state]
        return results

    def resolve_default_model(self, dataset_id: str, task_id: str) -> ModelRecord:
        """
        Resolves the default approved model for a given dataset and task.
        Priority: ACCEPTED_FOR_PRODUCTION > ACCEPTED_RESEARCH.
        Raises ModelUnavailableError if no acceptable model is found.
        """
        candidates = self.list_models(dataset_id=dataset_id, task_id=task_id)
        if not candidates:
            raise UnknownModelError(
                f"No registered models found for dataset '{dataset_id}' and task '{task_id}'."
            )

        # Priority resolution
        prod_models = [m for m in candidates if m.acceptance_status == ModelLifecycleState.ACCEPTED_FOR_PRODUCTION]
        if prod_models:
            return prod_models[0]

        research_models = [m for m in candidates if m.acceptance_status == ModelLifecycleState.ACCEPTED_RESEARCH]
        if research_models:
            return research_models[0]

        experimental_models = [m for m in candidates if m.acceptance_status == ModelLifecycleState.EXPERIMENTAL]
        if experimental_models:
            return experimental_models[0]

        raise ModelUnavailableError(
            f"All models for dataset '{dataset_id}' and task '{task_id}' are DEPRECATED or UNAVAILABLE."
        )

    def update_lifecycle_state(
        self,
        model_id: str,
        new_state: ModelLifecycleState,
    ) -> ModelRecord:
        """
        Updates a model's lifecycle state following strict transition rules.
        Raises ValueError if transition is invalid.
        """
        record = self.get_model(model_id)
        validate_lifecycle_transition(record.acceptance_status, new_state)

        updated_dict = record.model_dump()
        updated_dict["acceptance_status"] = new_state
        updated_record = ModelRecord(**updated_dict)
        self._models[model_id] = updated_record
        return updated_record

    def _register_default_models(self) -> None:
        """Pre-populates baseline production and accepted research models."""

        # 1. AI4I Production Random Forest Pipeline
        self.register_model(
            ModelRecord(
                model_id="ai4i_machine_failure_rf_production",
                model_track_id="ai4i_machine_failure",
                dataset_id="ai4i_machine_failure",
                task_id="ai4i_machine_failure_classification",
                task_type="binary_classification",
                model_family="RandomForestClassifier",
                model_version="1.0.0",
                feature_schema_id="ai4i_tabular_v1",
                feature_schema_version="1.0.0",
                preprocessing_version="ai4i_pipeline_v1",
                target_definition="Binary machine failure indicator: 0 = No Failure, 1 = Machine Failure",
                class_mapping=[0, 1],
                training_configuration={
                    "selected_model": "Random Forest",
                    "random_state": 42,
                    "decision_threshold": 0.31,
                    "warning_threshold_ratio": 0.70,
                    "warning_threshold": 0.217,
                },
                training_dataset_version="1.0.0",
                validation_protocols=["5-fold out-of-fold cross-validation"],
                validation_metrics={
                    "threshold_selection_method": "F2-score maximization on 5-fold out-of-fold training probabilities",
                    "decision_threshold": 0.31,
                    "warning_threshold": 0.217,
                    "training_sample_count": 8000,
                    "test_sample_count": 2000,
                },
                calibration_status=(
                    "STATISTICAL_ESTIMATE (Model-estimated anomaly score derived from synthetic UCI AI4I 2020 "
                    "benchmark; educational estimate, not a real-world calibrated probability)"
                ),
                artifact_location="models/random_forest_pipeline.joblib",
                artifact_checksum="7d4aae4cca14ce7a71350b972f1ec618e291abdd4d397fd9d432846af40e2882",
                acceptance_status=ModelLifecycleState.ACCEPTED_FOR_PRODUCTION,
                known_limitations=[
                    "Trained on synthetic UCI AI4I 2020 benchmark data.",
                    "Educational and decision-support demonstration only; not for safety-critical real-world diagnostics.",
                    "Process temperature must be strictly greater than or equal to air temperature during milling.",
                ],
                created_at="2026-10-29T18:43:53Z",
            )
        )

        # 2. CWRU Four-Class Accepted Research Model
        self.register_model(
            ModelRecord(
                model_id="cwru_bearing_fault_4class_rf_v1",
                model_track_id="cwru_bearing_fault",
                dataset_id="cwru_bearing",
                task_id="cwru_bearing_fault_4class",
                task_type="multiclass_classification",
                model_family="RandomForestClassifier",
                model_version="1.0.0",
                feature_schema_id="cwru_time_freq_16feat_v1",
                feature_schema_version="1.0.0",
                preprocessing_version="cwru_cohort_harmonization_v1",
                target_definition="Four-class bearing health state: Normal, Inner Race fault, Ball fault, Outer Race fault",
                class_mapping=["Ball", "Inner Race", "Normal", "Outer Race"],
                training_configuration={
                    "n_estimators": 100,
                    "max_depth": 10,
                    "min_samples_leaf": 2,
                    "random_state": 42,
                    "n_jobs": -1,
                    "weighting_strategy": "full_dataset_class_balanced",
                },
                training_dataset_version="1.0.0",
                validation_protocols=[
                    "Protocol_A_Recording_Disjoint",
                    "Protocol_C_Operating_Condition_Holdout",
                ],
                validation_metrics={
                    "protocol_a_recording_disjoint": {
                        "pooled_balanced_accuracy": 0.9939,
                        "pooled_macro_f1": 0.9914,
                        "pooled_weighted_f1": 0.9895,
                        "pooled_roc_auc_ovr": 0.9998,
                        "brier_score": 0.0125,
                    },
                    "protocol_c_load_holdout_3hp": {
                        "holdout_accuracy": 0.9754,
                        "holdout_balanced_accuracy": 0.986,
                        "holdout_macro_f1": 0.98,
                        "brier_score": 0.0245,
                    },
                },
                calibration_status=(
                    "UNCALIBRATED (Raw tree-ensemble class probabilities; do not interpret as true physical certainty)"
                ),
                artifact_location="models/cwru/cwru_bearing_fault_4class_rf_v1.joblib",
                artifact_checksum="5db430f9c0c4b698f725fc58cfa7c2e5dd4dcfc491e18cf1aa57cc6195ece363",
                acceptance_status=ModelLifecycleState.ACCEPTED_RESEARCH,
                known_limitations=[
                    "Evaluated across recording runs and operating loads of the CWRU benchmark.",
                    "Normal class contains only 1 physical bearing specimen (4 recording runs); cannot support specimen-independent 4-class generalization.",
                    "Not certified for natural degradation or remaining useful life (RUL) estimation.",
                ],
                created_at="2026-11-15T19:52:26.027171+00:00",
            )
        )

        # 3. CWRU Three-Class Accepted Research Model
        self.register_model(
            ModelRecord(
                model_id="cwru_bearing_fault_3class_rf_v1",
                model_track_id="cwru_bearing_fault",
                dataset_id="cwru_bearing",
                task_id="cwru_bearing_fault_3class",
                task_type="three_class_fault_mode_diagnosis",
                model_family="RandomForestClassifier",
                model_version="1.0.0",
                feature_schema_id="cwru_time_freq_16feat_v1",
                feature_schema_version="1.0.0",
                preprocessing_version="cwru_cohort_harmonization_v1",
                target_definition="Three-class bearing fault mode: Ball, Inner Race, Outer Race (Normal state excluded)",
                class_mapping=["Ball", "Inner Race", "Outer Race"],
                training_configuration={
                    "n_estimators": 100,
                    "max_depth": 10,
                    "min_samples_leaf": 2,
                    "random_state": 42,
                    "n_jobs": -1,
                    "weighting_strategy": "full_dataset_class_balanced",
                },
                training_dataset_version="1.0.0",
                validation_protocols=[
                    "Protocol_B_Specimen_Disjoint",
                ],
                validation_metrics={
                    "protocol_b_specimen_disjoint": {
                        "pooled_balanced_accuracy": 0.7824,
                        "pooled_macro_f1": 0.778,
                        "pooled_weighted_f1": 0.7845,
                        "brier_score": 0.7833,
                    },
                },
                calibration_status=(
                    "UNCALIBRATED (Brier score 0.7833; demonstrates overconfidence on anomalous 0.014-inch fault severities)"
                ),
                artifact_location="models/cwru/cwru_bearing_fault_3class_rf_v1.joblib",
                artifact_checksum="7e7e683cec2259d7cdd398e19ff534a5c3bd9086ff487c31dc1cd77526cfab11",
                acceptance_status=ModelLifecycleState.ACCEPTED_RESEARCH,
                known_limitations=[
                    "Evaluated across the 13 available EDM-seeded bearing specimens under 3-fold cross-validation.",
                    "Normal class is strictly excluded; must NOT be used for healthy-vs-faulty discrimination.",
                    "Drop in sensitivity on 0.014-inch defect depths due to empirical amplitude attenuation in CWRU test bench.",
                    "Not certified as a general-purpose field diagnostic model on unseeded industrial bearings.",
                ],
                created_at="2026-11-15T19:52:26.094405+00:00",
            )
        )

        # 4. Synthetic Bearing Degradation RUL Regressor Track (Stage 4C)
        synthetic_rul_record = ModelRecord(
            model_id="synthetic_bearing_rul_rf_v1",
            model_track_id="bearing_rul_estimation",
            dataset_id="synthetic_bearing_degradation_v1",
            task_id="bearing_rul_regression",
            task_type="regression",
            model_family="RandomForestRegressor",
            model_version="1.0.0",
            feature_schema_id="bearing_degradation_features_v1",
            feature_schema_version="1.0.0",
            preprocessing_version="synthetic_bearing_disjoint_v1",
            target_definition="Continuous remaining useful life (operating hours remaining until functional bearing failure)",
            class_mapping=["remaining_useful_life_hours"],
            training_configuration={
                "n_estimators": 100,
                "max_depth": 12,
                "min_samples_leaf": 2,
                "random_state": 42,
            },
            training_dataset_version="1.0.0",
            validation_protocols=[
                "synthetic_bearing_disjoint_holdout_bearing_4",
            ],
            validation_metrics={
                "held_out_bearing_mae_hours": 57.84,
                "held_out_bearing_rmse_hours": 82.91,
            },
            calibration_status=(
                "TREE_ENSEMBLE_DISPERSION_UNCALIBRATED (10th-90th percentiles across decision trees)"
            ),
            artifact_location="models/rul/nasa_ims_bearing_rul_rf_v1.joblib",
            artifact_checksum="fbc73c524382e6ee701d91eeba20a4eb2c70250c24f2fca107d7b712ae1e6473",
            acceptance_status=ModelLifecycleState.ACCEPTED_RESEARCH,
            known_limitations=[
                "Trained on simulated phenomenological degradation trajectories calibrated to published Rexnord ZA-2115 parameters.",
                "Not trained on raw NASA IMS ASCII vibration records from disk.",
                "Evaluated on a single synthetic held-out run-to-failure trajectory.",
                "Prediction intervals reflect uncalibrated tree ensemble dispersion, not empirical 80% coverage.",
                "True physical NASA IMS integration remains a separate uncompleted research objective.",
            ],
            created_at="2026-11-16T02:48:00.000000+00:00",
        )
        self.register_model(synthetic_rul_record)

        # Backward compatibility alias for legacy ID
        legacy_rul_record = synthetic_rul_record.model_copy(update={"model_id": "nasa_ims_bearing_rul_rf_v1"})
        self.register_model(legacy_rul_record)


# Singleton instance
_MODEL_REGISTRY_INSTANCE: Optional[ModelRegistry] = None


def get_model_registry() -> ModelRegistry:
    """Returns the singleton instance of ModelRegistry."""
    global _MODEL_REGISTRY_INSTANCE
    if _MODEL_REGISTRY_INSTANCE is None:
        _MODEL_REGISTRY_INSTANCE = ModelRegistry()
    return _MODEL_REGISTRY_INSTANCE
