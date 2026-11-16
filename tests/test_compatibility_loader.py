"""
Automated unit tests for CompatibilityEngine and ArtifactLoader.
Verifies cross-track blocking, task mismatch prevention, path security,
SHA-256 integrity verification, and safe caching.
"""

from pathlib import Path
import pytest

from src.config import PROJECT_ROOT
from src.inference.compatibility import CompatibilityEngine, get_compatibility_engine
from src.inference.loader import ArtifactLoader, get_artifact_loader
from src.registry.exceptions import (
    ArtifactIntegrityError,
    ArtifactNotFoundError,
    ArtifactSecurityError,
    CompatibilityError,
    DatasetUnavailableError,
    IncompatibleTaskError,
    IncompatibleTrackError,
    ModelUnavailableError,
    UnknownDatasetError,
    UnknownModelError,
)
from src.schemas.registry_schemas import ModelLifecycleState, ModelRecord


# =====================================================================
# COMPATIBILITY ENGINE TESTS
# =====================================================================

def test_compatibility_valid_ai4i_request():
    engine = get_compatibility_engine()
    model = engine.validate_request(
        dataset_id="ai4i_machine_failure",
        task_id="ai4i_machine_failure_classification",
    )
    assert model.model_id == "ai4i_machine_failure_rf_production"
    assert model.dataset_id == "ai4i_machine_failure"


def test_compatibility_valid_cwru_requests():
    engine = get_compatibility_engine()

    # 4-class
    m4 = engine.validate_request(
        dataset_id="cwru_bearing",
        task_id="cwru_bearing_fault_4class",
    )
    assert m4.model_id == "cwru_bearing_fault_4class_rf_v1"

    # 3-class
    m3 = engine.validate_request(
        dataset_id="cwru_bearing",
        task_id="cwru_bearing_fault_3class",
    )
    assert m3.model_id == "cwru_bearing_fault_3class_rf_v1"


def test_compatibility_cross_track_rejection():
    engine = get_compatibility_engine()

    # Attempt to use AI4I model on CWRU dataset
    with pytest.raises(IncompatibleTrackError) as exc_info:
        engine.validate_request(
            dataset_id="cwru_bearing",
            task_id="cwru_bearing_fault_4class",
            model_id="ai4i_machine_failure_rf_production",
        )
    assert "Cross-track invocation blocked" in str(exc_info.value)

    # Attempt to use CWRU model on AI4I dataset
    with pytest.raises(IncompatibleTrackError) as exc_info:
        engine.validate_request(
            dataset_id="ai4i_machine_failure",
            task_id="ai4i_machine_failure_classification",
            model_id="cwru_bearing_fault_4class_rf_v1",
        )
    assert "Cross-track invocation blocked" in str(exc_info.value)


def test_compatibility_task_mismatch_rejection():
    engine = get_compatibility_engine()

    # Attempt to invoke 3-class model for 4-class task
    with pytest.raises(IncompatibleTaskError) as exc_info:
        engine.validate_request(
            dataset_id="cwru_bearing",
            task_id="cwru_bearing_fault_4class",
            model_id="cwru_bearing_fault_3class_rf_v1",
        )
    assert "Model task mismatch" in str(exc_info.value)

    # Attempt to invoke 4-class model for 3-class task
    with pytest.raises(IncompatibleTaskError) as exc_info:
        engine.validate_request(
            dataset_id="cwru_bearing",
            task_id="cwru_bearing_fault_3class",
            model_id="cwru_bearing_fault_4class_rf_v1",
        )
    assert "Model task mismatch" in str(exc_info.value)


def test_compatibility_unsupported_task_for_dataset():
    engine = get_compatibility_engine()
    with pytest.raises(IncompatibleTaskError) as exc_info:
        engine.validate_request(
            dataset_id="ai4i_machine_failure",
            task_id="unsupported_subtask_99",
        )
    assert "not supported by dataset" in str(exc_info.value)


def test_compatibility_planned_dataset_blocked():
    engine = get_compatibility_engine()
    with pytest.raises(DatasetUnavailableError):
        engine.validate_request(
            dataset_id="nasa_milling_wear",
            task_id="nasa_milling_flank_wear_regression",
        )


def test_compatibility_schema_mismatch():
    engine = get_compatibility_engine()
    with pytest.raises(IncompatibleTrackError) as exc_info:
        engine.validate_request(
            dataset_id="ai4i_machine_failure",
            task_id="ai4i_machine_failure_classification",
            model_id="ai4i_machine_failure_rf_production",
            feature_schema_id="cwru_time_freq_16feat_v1",  # Wrong schema
        )
    assert "Schema mismatch" in str(exc_info.value)


def test_compatibility_model_version_mismatch():
    engine = get_compatibility_engine()
    with pytest.raises(CompatibilityError) as exc_info:
        engine.validate_request(
            dataset_id="cwru_bearing",
            task_id="cwru_bearing_fault_4class",
            model_version="9.9.9",  # Wrong version
        )
    assert "Version mismatch" in str(exc_info.value)


# =====================================================================
# ARTIFACT LOADER TESTS
# =====================================================================

def test_artifact_loader_success_and_caching():
    loader = ArtifactLoader()

    # Load CWRU 4-class model
    rel_path = "models/cwru/cwru_bearing_fault_4class_rf_v1.joblib"
    expected_sha = "5db430f9c0c4b698f725fc58cfa7c2e5dd4dcfc491e18cf1aa57cc6195ece363"

    artifact1 = loader.load_artifact(rel_path, expected_sha)
    assert hasattr(artifact1, "predict")

    # Second load should return identical cached object
    artifact2 = loader.load_artifact(rel_path, expected_sha)
    assert artifact1 is artifact2


def test_artifact_loader_checksum_mismatch():
    loader = ArtifactLoader()
    rel_path = "models/cwru/cwru_bearing_fault_4class_rf_v1.joblib"
    corrupted_sha = "0000000000000000000000000000000000000000000000000000000000000000"

    with pytest.raises(ArtifactIntegrityError) as exc_info:
        loader.load_artifact(rel_path, corrupted_sha)
    assert "integrity verification failed" in str(exc_info.value).lower()


def test_artifact_loader_file_not_found():
    loader = ArtifactLoader()
    rel_path = "models/nonexistent_model_file.joblib"
    fake_sha = "5db430f9c0c4b698f725fc58cfa7c2e5dd4dcfc491e18cf1aa57cc6195ece363"

    with pytest.raises(ArtifactNotFoundError):
        loader.load_artifact(rel_path, fake_sha)


def test_artifact_loader_security_traversal_blocked():
    loader = ArtifactLoader()
    traversal_path = "../../etc/passwd"
    fake_sha = "5db430f9c0c4b698f725fc58cfa7c2e5dd4dcfc491e18cf1aa57cc6195ece363"

    with pytest.raises(ArtifactSecurityError):
        loader.load_artifact(traversal_path, fake_sha)
