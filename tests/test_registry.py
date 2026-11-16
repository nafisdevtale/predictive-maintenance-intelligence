"""
Automated unit tests for DatasetRegistry, FeatureSchemaRegistry, and ModelRegistry.
Verifies metadata fidelity, licensing preservation, schema enforcement, lifecycle states,
and rejection of unknown, invalid, or planned entries.
"""

import numpy as np
import pandas as pd
import pytest

from src.registry import (
    DatasetRegistry,
    DatasetUnavailableError,
    FeatureSchemaRegistry,
    MissingValueError,
    ModelRegistry,
    SchemaValidationError,
    UnknownDatasetError,
    UnknownModelError,
    UnknownSchemaError,
    get_dataset_registry,
    get_model_registry,
    get_schema_registry,
)
from src.schemas.registry_schemas import (
    CommercialUsageStatus,
    DatasetAvailability,
    DatasetRecord,
    FeatureSchemaRecord,
    ModelLifecycleState,
    ModelRecord,
    validate_lifecycle_transition,
)


# =====================================================================
# DATASET REGISTRY TESTS
# =====================================================================

def test_dataset_registry_defaults():
    registry = get_dataset_registry()

    ai4i = registry.get_dataset("ai4i_machine_failure")
    assert ai4i.dataset_id == "ai4i_machine_failure"
    assert ai4i.licence == "Creative Commons Attribution 4.0 International (CC BY 4.0)"
    assert ai4i.commercial_usage_status == CommercialUsageStatus.PERMITTED_WITH_ATTRIBUTION
    assert ai4i.availability_status == DatasetAvailability.LOCAL_AVAILABLE
    assert "ai4i_machine_failure_classification" in ai4i.supported_task_ids

    cwru = registry.get_dataset("cwru_bearing")
    assert cwru.dataset_id == "cwru_bearing"
    assert cwru.commercial_usage_status == CommercialUsageStatus.RESTRICTED_RESEARCH_ONLY
    assert cwru.availability_status == DatasetAvailability.LOCAL_AVAILABLE
    assert "cwru_bearing_fault_4class" in cwru.supported_task_ids
    assert "cwru_bearing_fault_3class" in cwru.supported_task_ids


def test_dataset_registry_unknown_rejection():
    registry = get_dataset_registry()
    with pytest.raises(UnknownDatasetError):
        registry.get_dataset("unknown_dataset_xyz")


def test_dataset_registry_planned_candidates_cannot_be_selected_for_inference():
    registry = get_dataset_registry()

    # NASA Milling and IMS are planned candidates
    milling = registry.get_dataset("nasa_milling_wear")
    assert milling.availability_status == DatasetAvailability.PLANNED_CANDIDATE

    with pytest.raises(DatasetUnavailableError) as exc_info:
        registry.validate_dataset_for_inference("nasa_milling_wear")
    assert "PLANNED_CANDIDATE" in str(exc_info.value)


def test_dataset_registry_list_filtering():
    registry = get_dataset_registry()
    all_datasets = registry.list_datasets(available_only=False)
    available_datasets = registry.list_datasets(available_only=True)

    assert len(all_datasets) >= 5
    assert len(available_datasets) == 2
    avail_ids = [d.dataset_id for d in available_datasets]
    assert "ai4i_machine_failure" in avail_ids
    assert "cwru_bearing" in avail_ids


# =====================================================================
# FEATURE SCHEMA REGISTRY TESTS
# =====================================================================

def test_feature_schema_registry_defaults():
    registry = get_schema_registry()

    ai4i_schema = registry.get_schema("ai4i_tabular_v1")
    assert len(ai4i_schema.feature_names) == 6
    assert ai4i_schema.feature_order[0] == "Type"
    assert ai4i_schema.feature_units["Air temperature [K]"] == "K"

    cwru_schema = registry.get_schema("cwru_time_freq_16feat_v1")
    assert len(cwru_schema.feature_names) == 16
    assert cwru_schema.feature_order[0] == "de_rms"
    assert cwru_schema.feature_units["de_rms"] == "g"
    assert cwru_schema.feature_units["spectral_centroid"] == "Hz"
    assert cwru_schema.feature_units["bpfo_envelope_power"] == "raw_magnitude_squared_sum"


def test_schema_unknown_rejection():
    registry = get_schema_registry()
    with pytest.raises(UnknownSchemaError):
        registry.get_schema("nonexistent_schema_v99")


def test_schema_validation_ai4i_success():
    registry = get_schema_registry()
    valid_data = {
        "Type": "L",
        "Air temperature [K]": 300.0,
        "Process temperature [K]": 310.0,
        "Rotational speed [rpm]": 1500.0,
        "Torque [Nm]": 40.0,
        "Tool wear [min]": 10.0,
    }
    df = registry.validate_features("ai4i_tabular_v1", valid_data)
    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == registry.get_schema("ai4i_tabular_v1").feature_order


def test_schema_validation_missing_columns_rejected():
    registry = get_schema_registry()
    incomplete_data = {
        "Type": "L",
        "Air temperature [K]": 300.0,
        # Missing Process temperature and others
    }
    with pytest.raises(SchemaValidationError) as exc_info:
        registry.validate_features("ai4i_tabular_v1", incomplete_data)
    assert "missing required features" in str(exc_info.value).lower()


def test_schema_validation_extra_columns_rejected_by_default():
    registry = get_schema_registry()
    extra_data = {
        "Type": "L",
        "Air temperature [K]": 300.0,
        "Process temperature [K]": 310.0,
        "Rotational speed [rpm]": 1500.0,
        "Torque [Nm]": 40.0,
        "Tool wear [min]": 10.0,
        "unauthorized_column": 999.0,
    }
    with pytest.raises(SchemaValidationError) as exc_info:
        registry.validate_features("ai4i_tabular_v1", extra_data, allow_extra_columns=False)
    assert "unauthorized extra columns" in str(exc_info.value).lower()


def test_schema_validation_reordered_columns_normalized():
    registry = get_schema_registry()
    # Reverse columns
    reversed_data = {
        "Tool wear [min]": 10.0,
        "Torque [Nm]": 40.0,
        "Rotational speed [rpm]": 1500.0,
        "Process temperature [K]": 310.0,
        "Air temperature [K]": 300.0,
        "Type": "L",
    }
    df = registry.validate_features("ai4i_tabular_v1", reversed_data)
    expected_order = registry.get_schema("ai4i_tabular_v1").feature_order
    assert list(df.columns) == expected_order


def test_schema_validation_nan_inf_rejected():
    registry = get_schema_registry()
    nan_data = {
        "Type": "L",
        "Air temperature [K]": np.nan,
        "Process temperature [K]": 310.0,
        "Rotational speed [rpm]": 1500.0,
        "Torque [Nm]": 40.0,
        "Tool wear [min]": 10.0,
    }
    with pytest.raises(MissingValueError):
        registry.validate_features("ai4i_tabular_v1", nan_data)


def test_schema_validation_cwru_array_width_and_nan():
    registry = get_schema_registry()

    # Correct 16-feature array
    arr_16 = np.ones((5, 16), dtype=np.float64)
    res = registry.validate_features("cwru_time_freq_16feat_v1", arr_16)
    assert res.shape == (5, 16)

    # Wrong width (e.g. 15 columns)
    arr_15 = np.ones((5, 15), dtype=np.float64)
    with pytest.raises(SchemaValidationError) as exc_info:
        registry.validate_features("cwru_time_freq_16feat_v1", arr_15)
    assert "dimension mismatch" in str(exc_info.value).lower()

    # Array containing Inf
    arr_inf = np.ones((5, 16), dtype=np.float64)
    arr_inf[0, 2] = np.inf
    with pytest.raises(MissingValueError):
        registry.validate_features("cwru_time_freq_16feat_v1", arr_inf)


# =====================================================================
# MODEL REGISTRY TESTS
# =====================================================================

def test_model_registry_defaults():
    registry = get_model_registry()

    ai4i_model = registry.get_model("ai4i_machine_failure_rf_production")
    assert ai4i_model.acceptance_status == ModelLifecycleState.ACCEPTED_FOR_PRODUCTION
    assert ai4i_model.task_type == "binary_classification"
    assert ai4i_model.artifact_checksum == "7d4aae4cca14ce7a71350b972f1ec618e291abdd4d397fd9d432846af40e2882"

    cwru_4c = registry.get_model("cwru_bearing_fault_4class_rf_v1")
    assert cwru_4c.acceptance_status == ModelLifecycleState.ACCEPTED_RESEARCH
    assert len(cwru_4c.class_mapping) == 4
    assert cwru_4c.artifact_checksum == "5db430f9c0c4b698f725fc58cfa7c2e5dd4dcfc491e18cf1aa57cc6195ece363"

    cwru_3c = registry.get_model("cwru_bearing_fault_3class_rf_v1")
    assert cwru_3c.acceptance_status == ModelLifecycleState.ACCEPTED_RESEARCH
    assert len(cwru_3c.class_mapping) == 3
    assert "Normal" not in cwru_3c.class_mapping
    assert cwru_3c.artifact_checksum == "7e7e683cec2259d7cdd398e19ff534a5c3bd9086ff487c31dc1cd77526cfab11"


def test_model_registry_unknown_rejection():
    registry = get_model_registry()
    with pytest.raises(UnknownModelError):
        registry.get_model("unregistered_model_abc")


def test_model_lifecycle_transition_validation():
    # Valid: ACCEPTED_RESEARCH -> ACCEPTED_FOR_PRODUCTION
    assert validate_lifecycle_transition(
        ModelLifecycleState.ACCEPTED_RESEARCH,
        ModelLifecycleState.ACCEPTED_FOR_PRODUCTION,
    ) is True

    # Valid: ACCEPTED_FOR_PRODUCTION -> DEPRECATED
    assert validate_lifecycle_transition(
        ModelLifecycleState.ACCEPTED_FOR_PRODUCTION,
        ModelLifecycleState.DEPRECATED,
    ) is True

    # Invalid: EXPERIMENTAL -> ACCEPTED_FOR_PRODUCTION directly
    with pytest.raises(ValueError) as exc_info:
        validate_lifecycle_transition(
            ModelLifecycleState.EXPERIMENTAL,
            ModelLifecycleState.ACCEPTED_FOR_PRODUCTION,
        )
    assert "Invalid model lifecycle transition" in str(exc_info.value)
