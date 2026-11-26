"""
Targeted Integration Consistency & Product Accuracy Test Suite (Stage 3D.1).
Verifies canonical registry identifiers, alias resolution, 16-feature schema exactness,
ordering, protocol accuracy, class mappings, preset provenance, research gating,
and legacy AI4I backward compatibility.
"""

import os
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import app
from tests.auth_helpers import get_auth_headers
from src.inference.compatibility import (
    DATASET_ALIASES,
    MODEL_ALIASES,
    SCHEMA_ALIASES,
    TASK_ALIASES,
    TRACK_ALIASES,
    CompatibilityEngine,
    resolve_dataset_id,
    resolve_model_id,
    resolve_schema_id,
    resolve_task_id,
    resolve_track_id,
)
from src.registry import (
    UnknownDatasetError,
    UnknownModelError,
    UnknownSchemaError,
    get_dataset_registry,
    get_model_registry,
    get_schema_registry,
)


@pytest.fixture
def client():
    return TestClient(app, headers=get_auth_headers("ADMIN"))


# =============================================================================
# 1. CANONICAL REGISTRY IDENTIFIERS
# =============================================================================

def test_canonical_dataset_identifiers():
    registry = get_dataset_registry()
    dataset_ids = [d.dataset_id for d in registry.list_datasets()]
    assert "ai4i_machine_failure" in dataset_ids
    assert "cwru_bearing" in dataset_ids


def test_canonical_schema_identifiers():
    registry = get_schema_registry()
    schema_ids = [s.feature_schema_id for s in registry.list_schemas()]
    assert "ai4i_tabular_v1" in schema_ids
    assert "cwru_time_freq_16feat_v1" in schema_ids


def test_canonical_model_identifiers():
    registry = get_model_registry()
    model_ids = [m.model_id for m in registry.list_models()]
    assert "ai4i_machine_failure_rf_production" in model_ids
    assert "cwru_bearing_fault_4class_rf_v1" in model_ids
    assert "cwru_bearing_fault_3class_rf_v1" in model_ids


# =============================================================================
# 2. ALIAS RESOLUTION
# =============================================================================

def test_dataset_alias_resolution():
    assert resolve_dataset_id("ai4i") == "ai4i_machine_failure"
    assert resolve_dataset_id("ai4i_2020") == "ai4i_machine_failure"
    assert resolve_dataset_id("ai4i_2020_raw") == "ai4i_machine_failure"
    assert resolve_dataset_id("ai4i_machine_failure") == "ai4i_machine_failure"
    assert resolve_dataset_id("cwru") == "cwru_bearing"
    assert resolve_dataset_id("cwru_bearing_processed_v1") == "cwru_bearing"
    assert resolve_dataset_id("cwru_bearing") == "cwru_bearing"


def test_task_alias_resolution():
    assert resolve_task_id("binary_classification") == "ai4i_machine_failure_classification"
    assert resolve_task_id("ai4i_machine_failure_classification") == "ai4i_machine_failure_classification"
    assert resolve_task_id("multiclass_classification") == "cwru_bearing_fault_4class"
    assert resolve_task_id("4class") == "cwru_bearing_fault_4class"
    assert resolve_task_id("cwru_bearing_fault_4class") == "cwru_bearing_fault_4class"
    assert resolve_task_id("fault_diagnosis") == "cwru_bearing_fault_3class"
    assert resolve_task_id("3class") == "cwru_bearing_fault_3class"
    assert resolve_task_id("three_class_fault_mode_diagnosis") == "cwru_bearing_fault_3class"
    assert resolve_task_id("cwru_bearing_fault_3class") == "cwru_bearing_fault_3class"


def test_model_alias_resolution():
    assert resolve_model_id("ai4i_rf_production_v1") == "ai4i_machine_failure_rf_production"
    assert resolve_model_id("ai4i_machine_failure_rf_production") == "ai4i_machine_failure_rf_production"
    assert resolve_model_id("cwru_rf_4class_v1") == "cwru_bearing_fault_4class_rf_v1"
    assert resolve_model_id("cwru_bearing_fault_4class_rf_v1") == "cwru_bearing_fault_4class_rf_v1"
    assert resolve_model_id("cwru_rf_3class_v1") == "cwru_bearing_fault_3class_rf_v1"
    assert resolve_model_id("cwru_bearing_fault_3class_rf_v1") == "cwru_bearing_fault_3class_rf_v1"


def test_schema_alias_resolution():
    assert resolve_schema_id("ai4i_process_features_v1") == "ai4i_tabular_v1"
    assert resolve_schema_id("ai4i_tabular_v1") == "ai4i_tabular_v1"
    assert resolve_schema_id("cwru_time_freq_16feat_v1") == "cwru_time_freq_16feat_v1"


def test_invalid_identifier_rejection():
    compat = CompatibilityEngine()
    with pytest.raises(UnknownDatasetError):
        compat.validate_request(dataset_id="unknown_dataset_xyz", task_id="any_task")

    with pytest.raises(UnknownModelError):
        compat.validate_request(
            dataset_id="ai4i_machine_failure",
            task_id="ai4i_machine_failure_classification",
            model_id="non_existent_model_123",
        )


# =============================================================================
# 3. FEATURE SCHEMA EXACTNESS & ORDERING
# =============================================================================

def test_cwru_schema_exact_features_and_units():
    registry = get_schema_registry()
    schema = registry.get_schema("cwru_time_freq_16feat_v1")

    expected_features = [
        "de_rms",
        "de_peak_to_peak",
        "de_kurtosis",
        "de_skewness",
        "de_crest_factor",
        "de_shape_factor",
        "de_impulse_factor",
        "de_margin_factor",
        "spectral_centroid",
        "spectral_spread",
        "resonance_band_magnitude_kurtosis",
        "bpfo_envelope_power",
        "bpfi_envelope_power",
        "two_bsf_envelope_power",
        "shaft_harmonics_ratio",
        "high_freq_resonance_ratio",
    ]

    assert schema.feature_names == expected_features
    assert schema.feature_order == expected_features
    assert len(schema.feature_names) == 16

    # Verify physical units
    assert schema.feature_units["de_rms"] == "g"
    assert schema.feature_units["de_peak_to_peak"] == "g"
    assert schema.feature_units["spectral_centroid"] == "Hz"
    assert schema.feature_units["spectral_spread"] == "Hz"
    assert schema.feature_units["bpfo_envelope_power"] == "raw_magnitude_squared_sum"
    assert schema.feature_units["bpfi_envelope_power"] == "raw_magnitude_squared_sum"
    assert schema.feature_units["two_bsf_envelope_power"] == "raw_magnitude_squared_sum"


def test_cwru_schema_validation_reorders_correctly():
    registry = get_schema_registry()

    # Pass reversed dictionary
    unordered_dict = {
        "high_freq_resonance_ratio": 0.6983,
        "shaft_harmonics_ratio": 0.000062,
        "two_bsf_envelope_power": 13.06,
        "bpfi_envelope_power": 13.08,
        "bpfo_envelope_power": 76.13,
        "resonance_band_magnitude_kurtosis": 191.47,
        "spectral_spread": 1633.81,
        "spectral_centroid": 3047.08,
        "de_margin_factor": 5.2124,
        "de_impulse_factor": 4.4063,
        "de_shape_factor": 1.2518,
        "de_crest_factor": 3.5201,
        "de_skewness": -0.0393,
        "de_kurtosis": 2.8684,
        "de_peak_to_peak": 0.4880,
        "de_rms": 0.0713,
    }

    validated_df = registry.validate_features("cwru_time_freq_16feat_v1", unordered_dict)
    assert isinstance(validated_df, pd.DataFrame)
    assert list(validated_df.columns) == registry.get_schema("cwru_time_freq_16feat_v1").feature_order


# =============================================================================
# 4. BENCHMARK PRESET PROVENANCE AND PREDICTIONS
# =============================================================================

def test_cwru_benchmark_presets_predict_correctly(monkeypatch):
    """
    Verifies that the exact feature vectors from accepted cwru_features_v1.csv
    reproduce the ground-truth classes under the accepted models.
    """
    monkeypatch.setenv("ENABLE_CWRU_RESEARCH_INFERENCE", "true")
    test_client = TestClient(app, headers=get_auth_headers("ADMIN"))

    # 1. Normal Baseline (Rec 97, Win 0)
    normal_payload = {
        "dataset_id": "cwru_bearing",
        "task_id": "cwru_bearing_fault_4class",
        "records": {
            "de_rms": 0.071253,
            "de_peak_to_peak": 0.488015,
            "de_kurtosis": 2.868389,
            "de_skewness": -0.039327,
            "de_crest_factor": 3.520069,
            "de_shape_factor": 1.251771,
            "de_impulse_factor": 4.406318,
            "de_margin_factor": 5.212434,
            "spectral_centroid": 3047.08,
            "spectral_spread": 1633.81,
            "resonance_band_magnitude_kurtosis": 191.47,
            "bpfo_envelope_power": 76.13,
            "bpfi_envelope_power": 13.08,
            "two_bsf_envelope_power": 13.06,
            "shaft_harmonics_ratio": 0.000062,
            "high_freq_resonance_ratio": 0.698299,
        },
    }
    res_normal = test_client.post("/api/v2/predict", json=normal_payload)
    assert res_normal.status_code == 200
    assert res_normal.json()["predictions"][0]["predicted_class"] == "Normal"

    # 2. Inner Race (Rec 105, Win 0)
    ir_payload = {
        "dataset_id": "cwru_bearing",
        "task_id": "cwru_bearing_fault_4class",
        "records": {
            "de_rms": 0.286967,
            "de_peak_to_peak": 2.667410,
            "de_kurtosis": 5.466388,
            "de_skewness": 0.145045,
            "de_crest_factor": 5.179632,
            "de_shape_factor": 1.400518,
            "de_impulse_factor": 7.254166,
            "de_margin_factor": 9.101931,
            "spectral_centroid": 2696.71,
            "spectral_spread": 942.42,
            "resonance_band_magnitude_kurtosis": 33.99,
            "bpfo_envelope_power": 2736.06,
            "bpfi_envelope_power": 138628.14,
            "two_bsf_envelope_power": 591.02,
            "shaft_harmonics_ratio": 0.000025,
            "high_freq_resonance_ratio": 0.710634,
        },
    }
    res_ir = test_client.post("/api/v2/predict", json=ir_payload)
    assert res_ir.status_code == 200
    assert res_ir.json()["predictions"][0]["predicted_class"] == "Inner Race"

    # 3. Outer Race (Rec 130, Win 0)
    or_payload = {
        "dataset_id": "cwru_bearing",
        "task_id": "cwru_bearing_fault_4class",
        "records": {
            "de_rms": 0.683522,
            "de_peak_to_peak": 6.626028,
            "de_kurtosis": 7.643450,
            "de_skewness": 0.092914,
            "de_crest_factor": 5.196280,
            "de_shape_factor": 1.645528,
            "de_impulse_factor": 8.550621,
            "de_margin_factor": 12.032447,
            "spectral_centroid": 3226.84,
            "spectral_spread": 455.97,
            "resonance_band_magnitude_kurtosis": 41.17,
            "bpfo_envelope_power": 1832415.43,
            "bpfi_envelope_power": 395.97,
            "two_bsf_envelope_power": 42503.61,
            "shaft_harmonics_ratio": 0.000003,
            "high_freq_resonance_ratio": 0.981357,
        },
    }
    res_or = test_client.post("/api/v2/predict", json=or_payload)
    assert res_or.status_code == 200
    assert res_or.json()["predictions"][0]["predicted_class"] == "Outer Race"


def test_three_class_model_never_returns_normal(monkeypatch):
    """
    Verifies that cwru_bearing_fault_3class_rf_v1 strictly excludes the Normal class.
    """
    monkeypatch.setenv("ENABLE_CWRU_RESEARCH_INFERENCE", "true")
    test_client = TestClient(app, headers=get_auth_headers("ADMIN"))

    registry = get_model_registry()
    model_3class = registry.get_model("cwru_bearing_fault_3class_rf_v1")
    assert "Normal" not in model_3class.class_mapping
    assert model_3class.class_mapping == ["Ball", "Inner Race", "Outer Race"]

    # Call 3-class model with healthy normal vector
    normal_vector = {
        "de_rms": 0.071253,
        "de_peak_to_peak": 0.488015,
        "de_kurtosis": 2.868389,
        "de_skewness": -0.039327,
        "de_crest_factor": 3.520069,
        "de_shape_factor": 1.251771,
        "de_impulse_factor": 4.406318,
        "de_margin_factor": 5.212434,
        "spectral_centroid": 3047.08,
        "spectral_spread": 1633.81,
        "resonance_band_magnitude_kurtosis": 191.47,
        "bpfo_envelope_power": 76.13,
        "bpfi_envelope_power": 13.08,
        "two_bsf_envelope_power": 13.06,
        "shaft_harmonics_ratio": 0.000062,
        "high_freq_resonance_ratio": 0.698299,
    }
    payload = {
        "dataset_id": "cwru_bearing",
        "task_id": "cwru_bearing_fault_3class",
        "records": normal_vector,
    }
    res = test_client.post("/api/v2/predict", json=payload)
    assert res.status_code == 200
    pred = res.json()["predictions"][0]
    assert pred["predicted_class"] != "Normal"
    assert "Normal" not in pred["class_scores"]


# =============================================================================
# 5. PROTOCOL ACCURACY & METADATA
# =============================================================================

def test_protocol_metadata_accuracy():
    registry = get_model_registry()

    m4 = registry.get_model("cwru_bearing_fault_4class_rf_v1")
    assert "Protocol_A_Recording_Disjoint" in m4.validation_protocols
    assert "Protocol_C_Operating_Condition_Holdout" in m4.validation_protocols
    assert "protocol_a_recording_disjoint" in m4.validation_metrics
    assert "protocol_c_load_holdout_3hp" in m4.validation_metrics

    m3 = registry.get_model("cwru_bearing_fault_3class_rf_v1")
    assert "Protocol_B_Specimen_Disjoint" in m3.validation_protocols
    assert "protocol_b_specimen_disjoint" in m3.validation_metrics


# =============================================================================
# 6. V2 PREDICT VIA ALIASES & REJECTION
# =============================================================================

def test_v2_predict_using_external_aliases():
    test_client = TestClient(app, headers=get_auth_headers("ADMIN"))

    # Use aliases: dataset_id='ai4i', task_id='binary_classification'
    payload = {
        "dataset_id": "ai4i",
        "task_id": "binary_classification",
        "model_id": "ai4i_rf_production_v1",
        "records": {
            "Type": "L",
            "Air temperature [K]": 298.1,
            "Process temperature [K]": 308.6,
            "Rotational speed [rpm]": 1551.0,
            "Torque [Nm]": 42.8,
            "Tool wear [min]": 0.0,
        },
    }
    res = test_client.post("/api/v2/predict", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["model_id"] == "ai4i_machine_failure_rf_production"


# =============================================================================
# 7. RESEARCH GATING & UNCALIBRATED STATUS
# =============================================================================

def test_research_gating_blocks_cwru_by_default(client):
    payload = {
        "dataset_id": "cwru_bearing",
        "task_id": "cwru_bearing_fault_4class",
        "records": {
            "de_rms": 0.071253,
            "de_peak_to_peak": 0.488015,
            "de_kurtosis": 2.868389,
            "de_skewness": -0.039327,
            "de_crest_factor": 3.520069,
            "de_shape_factor": 1.251771,
            "de_impulse_factor": 4.406318,
            "de_margin_factor": 5.212434,
            "spectral_centroid": 3047.08,
            "spectral_spread": 1633.81,
            "resonance_band_magnitude_kurtosis": 191.47,
            "bpfo_envelope_power": 76.13,
            "bpfi_envelope_power": 13.08,
            "two_bsf_envelope_power": 13.06,
            "shaft_harmonics_ratio": 0.000062,
            "high_freq_resonance_ratio": 0.698299,
        },
    }
    res = client.post("/api/v2/predict", json=payload)
    assert res.status_code == 403
    assert "CWRU research inference is disabled by configuration" in res.json()["detail"]


def test_cwru_uncalibrated_status(client, monkeypatch):
    monkeypatch.setenv("ENABLE_CWRU_RESEARCH_INFERENCE", "true")
    payload = {
        "dataset_id": "cwru_bearing",
        "task_id": "cwru_bearing_fault_4class",
        "records": {
            "de_rms": 0.071253,
            "de_peak_to_peak": 0.488015,
            "de_kurtosis": 2.868389,
            "de_skewness": -0.039327,
            "de_crest_factor": 3.520069,
            "de_shape_factor": 1.251771,
            "de_impulse_factor": 4.406318,
            "de_margin_factor": 5.212434,
            "spectral_centroid": 3047.08,
            "spectral_spread": 1633.81,
            "resonance_band_magnitude_kurtosis": 191.47,
            "bpfo_envelope_power": 76.13,
            "bpfi_envelope_power": 13.08,
            "two_bsf_envelope_power": 13.06,
            "shaft_harmonics_ratio": 0.000062,
            "high_freq_resonance_ratio": 0.698299,
        },
    }
    res = client.post("/api/v2/predict", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["probability_status"] == "UNCALIBRATED"
    assert any("UNCALIBRATED" in w for w in data["warnings"])


# =============================================================================
# 8. LEGACY AI4I REGRESSION
# =============================================================================

def test_legacy_ai4i_predict_unaffected(client):
    payload = {
        "Type": "M",
        "Air temperature [K]": 298.1,
        "Process temperature [K]": 308.6,
        "Rotational speed [rpm]": 1551.0,
        "Torque [Nm]": 42.8,
        "Tool wear [min]": 0.0,
    }
    res = client.post("/api/predict", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["model_name"] == "Random Forest"
    assert data["predicted_label"] == 0
    assert data["status"] == "NORMAL_OPERATION"


# =============================================================================
# 9. STAGE 3D.1.1 SCIENTIFIC CLOSURE VERIFICATIONS
# =============================================================================

def test_protocol_b_error_analysis_denominators():
    """
    Verifies that Protocol B error analysis statistics are numerically defensible:
    - Total classification errors = 298 (out of 1508 fault windows)
    - Errors by class: Ball = 50, Inner Race = 124, Outer Race = 124
    - Non-Ball errors (Actual IR + OR) = 248
    - Errors from the two 0.014" race recordings (IR_0.014 and OR_0.014) = 232 (116 + 116)
    - 232 / 248 = 93.55% of non-Ball errors
    - 232 / 298 = 77.85% of total Protocol B classification errors
    """
    import json
    from pathlib import Path

    manifest_path = Path("outputs/cwru/stage3b4/stage3b4_error_analysis_manifest.json")
    assert manifest_path.exists()
    with open(manifest_path) as f:
        data = json.load(f)

    pb = data["protocol_b_error_analysis"]
    assert pb["total_fault_windows"] == 1508
    assert pb["baseline_rf_errors"] == 298

    # Aggregate by class
    group_summary = pb["specimen_group_error_summary"]
    errors_by_class = {}
    errors_by_group = {}
    for item in group_summary:
        cls = item["class_label"]
        grp = item["derived_specimen_group"]
        errs = item["error_windows"]
        errors_by_class[cls] = errors_by_class.get(cls, 0) + errs
        errors_by_group[grp] = errs

    assert errors_by_class["Ball"] == 50
    assert errors_by_class["Inner Race"] == 124
    assert errors_by_class["Outer Race"] == 124
    assert sum(errors_by_class.values()) == 298

    # Non-Ball errors: IR + OR
    non_ball_errors = errors_by_class["Inner Race"] + errors_by_class["Outer Race"]
    assert non_ball_errors == 248

    # The two 0.014" race flaw recordings
    ir_014_errs = errors_by_group["IR_0.014"]
    or_014_errs = errors_by_group["OR_0.014_Centered @ 6:00"]
    assert ir_014_errs == 116
    assert or_014_errs == 116
    race_014_errors = ir_014_errs + or_014_errs
    assert race_014_errors == 232

    # Denominator ratios
    prop_non_ball = race_014_errors / non_ball_errors
    prop_all_errors = race_014_errors / pb["baseline_rf_errors"]

    assert round(prop_non_ball * 100, 1) == 93.5  # 93.5% of non-Ball errors
    assert round(prop_all_errors * 100, 1) == 77.9  # 77.9% of all classification errors


def test_resonance_band_magnitude_kurtosis_naming_enforcement():
    """
    Verifies that canonical 'resonance_band_magnitude_kurtosis' is strictly enforced
    and 'resonance_band_kurtosis' is not used in the schema.
    """
    schema_reg = get_schema_registry()
    cwru_schema = schema_reg.get_schema("cwru_time_freq_16feat_v1")

    assert "resonance_band_magnitude_kurtosis" in cwru_schema.feature_names
    assert "resonance_band_kurtosis" not in cwru_schema.feature_names
    assert cwru_schema.feature_units["resonance_band_magnitude_kurtosis"] == "dimensionless"


def test_spectral_frequency_validation_boundaries():
    """
    Verifies that CWRU spectral feature validation boundaries conform to the
    passband-limited implementation [0, 5000] Hz rather than the theoretical Nyquist 6000 Hz.
    """
    from src.features.cwru_features import (
        FS_TARGET,
        FEATURE_FREQ_MAX_HZ,
        RESONANCE_BAND_LOW_HZ,
        RESONANCE_BAND_HIGH_HZ,
    )

    assert FS_TARGET == 12000
    nyquist_hz = FS_TARGET / 2.0
    assert nyquist_hz == 6000.0
    assert FEATURE_FREQ_MAX_HZ == 5000.0  # Passband cutoff
    assert RESONANCE_BAND_LOW_HZ == 2000.0
    assert RESONANCE_BAND_HIGH_HZ == 5000.0

    # Verify empirical features respect [0, 5000] Hz
    import pandas as pd
    from pathlib import Path
    features_csv = Path("data/processed/cwru_bearing/features/v1/cwru_features_v1.csv")
    if features_csv.exists():
        df = pd.read_csv(features_csv)
        assert df["spectral_centroid"].min() >= 0.0
        assert df["spectral_centroid"].max() <= FEATURE_FREQ_MAX_HZ
        assert df["spectral_spread"].min() >= 0.0
        assert df["spectral_spread"].max() <= (FEATURE_FREQ_MAX_HZ / 2.0)


# =============================================================================
# 10. STAGE 3D.1.2 API FEATURE BOUNDARY VERIFICATION
# =============================================================================

def test_cwru_predict_accepts_valid_spectral_features(client, monkeypatch):
    monkeypatch.setenv("ENABLE_CWRU_RESEARCH_INFERENCE", "true")
    valid_record = {
        "de_rms": 0.15,
        "de_peak_to_peak": 1.2,
        "de_kurtosis": 3.1,
        "de_skewness": 0.05,
        "de_crest_factor": 4.0,
        "de_shape_factor": 1.3,
        "de_impulse_factor": 5.0,
        "de_margin_factor": 6.0,
        "spectral_centroid": 2500.0,
        "spectral_spread": 800.0,
        "resonance_band_magnitude_kurtosis": 3.5,
        "bpfo_envelope_power": 10.0,
        "bpfi_envelope_power": 2.0,
        "two_bsf_envelope_power": 1.0,
        "shaft_harmonics_ratio": 0.001,
        "high_freq_resonance_ratio": 0.5,
    }
    payload = {
        "dataset_id": "cwru_bearing",
        "task_id": "cwru_bearing_fault_4class",
        "records": valid_record,
    }
    res = client.post("/api/v2/predict", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert data["sample_count"] == 1


def test_cwru_predict_rejects_out_of_bounds_spectral_centroid_high(client, monkeypatch):
    monkeypatch.setenv("ENABLE_CWRU_RESEARCH_INFERENCE", "true")
    record = {
        "de_rms": 0.15,
        "de_peak_to_peak": 1.2,
        "de_kurtosis": 3.1,
        "de_skewness": 0.05,
        "de_crest_factor": 4.0,
        "de_shape_factor": 1.3,
        "de_impulse_factor": 5.0,
        "de_margin_factor": 6.0,
        "spectral_centroid": 7500.0,  # Exceeds 5,000 Hz limit
        "spectral_spread": 800.0,
        "resonance_band_magnitude_kurtosis": 3.5,
        "bpfo_envelope_power": 10.0,
        "bpfi_envelope_power": 2.0,
        "two_bsf_envelope_power": 1.0,
        "shaft_harmonics_ratio": 0.001,
        "high_freq_resonance_ratio": 0.5,
    }
    payload = {
        "dataset_id": "cwru_bearing",
        "task_id": "cwru_bearing_fault_4class",
        "records": record,
    }
    res = client.post("/api/v2/predict", json=payload)
    assert res.status_code == 400
    assert "exceeds maximum allowed 5000.0" in res.json()["detail"]


def test_cwru_predict_rejects_out_of_bounds_spectral_centroid_negative(client, monkeypatch):
    monkeypatch.setenv("ENABLE_CWRU_RESEARCH_INFERENCE", "true")
    record = {
        "de_rms": 0.15,
        "de_peak_to_peak": 1.2,
        "de_kurtosis": 3.1,
        "de_skewness": 0.05,
        "de_crest_factor": 4.0,
        "de_shape_factor": 1.3,
        "de_impulse_factor": 5.0,
        "de_margin_factor": 6.0,
        "spectral_centroid": -100.0,  # Below 0.0 Hz minimum
        "spectral_spread": 800.0,
        "resonance_band_magnitude_kurtosis": 3.5,
        "bpfo_envelope_power": 10.0,
        "bpfi_envelope_power": 2.0,
        "two_bsf_envelope_power": 1.0,
        "shaft_harmonics_ratio": 0.001,
        "high_freq_resonance_ratio": 0.5,
    }
    payload = {
        "dataset_id": "cwru_bearing",
        "task_id": "cwru_bearing_fault_4class",
        "records": record,
    }
    res = client.post("/api/v2/predict", json=payload)
    assert res.status_code == 400
    assert "is below minimum allowed 0.0" in res.json()["detail"]


def test_cwru_predict_rejects_nan_and_inf_features(client, monkeypatch):
    monkeypatch.setenv("ENABLE_CWRU_RESEARCH_INFERENCE", "true")
    record_none = {
        "de_rms": 0.15,
        "de_peak_to_peak": 1.2,
        "de_kurtosis": 3.1,
        "de_skewness": 0.05,
        "de_crest_factor": 4.0,
        "de_shape_factor": 1.3,
        "de_impulse_factor": 5.0,
        "de_margin_factor": 6.0,
        "spectral_centroid": None,  # NaN / Null
        "spectral_spread": 800.0,
        "resonance_band_magnitude_kurtosis": 3.5,
        "bpfo_envelope_power": 10.0,
        "bpfi_envelope_power": 2.0,
        "two_bsf_envelope_power": 1.0,
        "shaft_harmonics_ratio": 0.001,
        "high_freq_resonance_ratio": 0.5,
    }
    payload_none = {
        "dataset_id": "cwru_bearing",
        "task_id": "cwru_bearing_fault_4class",
        "records": record_none,
    }
    res_none = client.post("/api/v2/predict", json=payload_none)
    assert res_none.status_code == 400
    assert "violates missing-value rejection policy" in res_none.json()["detail"]

    record_inf = dict(record_none)
    record_inf["spectral_centroid"] = "Infinity"
    payload_inf = {
        "dataset_id": "cwru_bearing",
        "task_id": "cwru_bearing_fault_4class",
        "records": record_inf,
    }
    res_inf = client.post("/api/v2/predict", json=payload_inf)
    assert res_inf.status_code == 400
    assert "non-finite values (Inf/-Inf)" in res_inf.json()["detail"]


def test_cwru_predict_rejects_missing_spectral_features(client, monkeypatch):
    monkeypatch.setenv("ENABLE_CWRU_RESEARCH_INFERENCE", "true")
    record_missing = {
        "de_rms": 0.15,
        "de_peak_to_peak": 1.2,
        "de_kurtosis": 3.1,
        "de_skewness": 0.05,
        "de_crest_factor": 4.0,
        "de_shape_factor": 1.3,
        "de_impulse_factor": 5.0,
        "de_margin_factor": 6.0,
        # 'spectral_centroid' is omitted
        "spectral_spread": 800.0,
        "resonance_band_magnitude_kurtosis": 3.5,
        "bpfo_envelope_power": 10.0,
        "bpfi_envelope_power": 2.0,
        "two_bsf_envelope_power": 1.0,
        "shaft_harmonics_ratio": 0.001,
        "high_freq_resonance_ratio": 0.5,
    }
    payload = {
        "dataset_id": "cwru_bearing",
        "task_id": "cwru_bearing_fault_4class",
        "records": record_missing,
    }
    res = client.post("/api/v2/predict", json=payload)
    assert res.status_code == 400
    assert "missing required features" in res.json()["detail"]
    assert "spectral_centroid" in res.json()["detail"]


# =============================================================================
# 11. STAGE 3D.1.4 DIMENSIONLESS FACTOR & DATASET CONSISTENCY TESTS
# =============================================================================

def test_cwru_predict_rejects_dimensionless_factors_below_one(client, monkeypatch):
    monkeypatch.setenv("ENABLE_CWRU_RESEARCH_INFERENCE", "true")
    base_record = {
        "de_rms": 0.15,
        "de_peak_to_peak": 1.2,
        "de_kurtosis": 3.1,
        "de_skewness": 0.05,
        "de_crest_factor": 4.0,
        "de_shape_factor": 1.3,
        "de_impulse_factor": 5.0,
        "de_margin_factor": 6.0,
        "spectral_centroid": 2500.0,
        "spectral_spread": 800.0,
        "resonance_band_magnitude_kurtosis": 3.5,
        "bpfo_envelope_power": 10.0,
        "bpfi_envelope_power": 2.0,
        "two_bsf_envelope_power": 1.0,
        "shaft_harmonics_ratio": 0.001,
        "high_freq_resonance_ratio": 0.5,
    }
    factors_to_test = [
        "de_crest_factor",
        "de_shape_factor",
        "de_impulse_factor",
        "de_margin_factor",
        "de_kurtosis",
        "resonance_band_magnitude_kurtosis",
    ]
    for feat in factors_to_test:
        bad_rec = dict(base_record)
        bad_rec[feat] = 0.85  # Below mathematical minimum 1.0
        payload = {
            "dataset_id": "cwru_bearing",
            "task_id": "cwru_bearing_fault_4class",
            "records": bad_rec,
        }
        res = client.post("/api/v2/predict", json=payload)
        assert res.status_code == 400, f"Expected 400 for {feat}=0.85, got {res.status_code}"
        assert "is below minimum allowed 1.0" in res.json()["detail"]


def test_cwru_predict_accepts_negative_skewness(client, monkeypatch):
    monkeypatch.setenv("ENABLE_CWRU_RESEARCH_INFERENCE", "true")
    record = {
        "de_rms": 0.15,
        "de_peak_to_peak": 1.2,
        "de_kurtosis": 3.1,
        "de_skewness": -0.5888,  # Minimum empirical skewness in dataset
        "de_crest_factor": 4.0,
        "de_shape_factor": 1.3,
        "de_impulse_factor": 5.0,
        "de_margin_factor": 6.0,
        "spectral_centroid": 2500.0,
        "spectral_spread": 800.0,
        "resonance_band_magnitude_kurtosis": 3.5,
        "bpfo_envelope_power": 10.0,
        "bpfi_envelope_power": 2.0,
        "two_bsf_envelope_power": 1.0,
        "shaft_harmonics_ratio": 0.001,
        "high_freq_resonance_ratio": 0.5,
    }
    payload = {
        "dataset_id": "cwru_bearing",
        "task_id": "cwru_bearing_fault_4class",
        "records": record,
    }
    res = client.post("/api/v2/predict", json=payload)
    assert res.status_code == 200
    assert res.json()["status"] == "success"


def test_cwru_dataset_all_rows_pass_boundary_validation():
    from pathlib import Path
    import pandas as pd
    features_csv = Path("data/processed/cwru_bearing/features/v1/cwru_features_v1.csv")
    assert features_csv.exists()

    schema_reg = get_schema_registry()
    schema = schema_reg.get_schema("cwru_time_freq_16feat_v1")
    df = pd.read_csv(features_csv)

    val_df = schema_reg.validate_features("cwru_time_freq_16feat_v1", df[schema.feature_order])
    assert len(val_df) == 1609
    assert len(val_df) == len(df)

