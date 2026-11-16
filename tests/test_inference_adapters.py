"""
Automated unit tests for AI4IInferenceAdapter, CWRUFourClassAdapter, CWRUThreeClassAdapter,
and Track-Aware InferenceEngine.
Verifies task-specific prediction semantics, UNCALIBRATED probability status,
schema enforcement, audit records, and deterministic outputs.
"""

import numpy as np
import pandas as pd
import pytest

from src.inference import (
    AI4IInferenceAdapter,
    CWRUFourClassAdapter,
    CWRUThreeClassAdapter,
    get_inference_engine,
)
from src.models.predictor import ProductionPredictor
from src.registry import (
    MissingValueError,
    SchemaValidationError,
    get_model_registry,
    get_schema_registry,
)
from src.schemas.prediction import InferenceRequest, PredictionResult


# =====================================================================
# AI4I INFERENCE ADAPTER TESTS
# =====================================================================

@pytest.fixture
def ai4i_sample_data():
    return {
        "Type": "M",
        "Air temperature [K]": 298.1,
        "Process temperature [K]": 308.6,
        "Rotational speed [rpm]": 1551.0,
        "Torque [Nm]": 42.8,
        "Tool wear [min]": 0.0,
    }


def test_ai4i_adapter_deterministic_prediction(ai4i_sample_data):
    model_record = get_model_registry().get_model("ai4i_machine_failure_rf_production")
    adapter = AI4IInferenceAdapter(model_record=model_record)

    results = adapter.predict(ai4i_sample_data)
    assert len(results) == 1
    res = results[0]

    assert isinstance(res, PredictionResult)
    assert res.dataset_id == "ai4i_machine_failure"
    assert res.task_id == "ai4i_machine_failure_classification"
    assert res.task_type == "binary_classification"
    assert res.predicted_class in [0, 1]
    assert "0" in res.class_scores and "1" in res.class_scores
    assert res.probability_status == "STATISTICAL_ESTIMATE"
    assert "estimated_anomaly_score" in res.details
    assert "status" in res.details


def test_ai4i_adapter_matches_legacy_predictor(ai4i_sample_data):
    model_record = get_model_registry().get_model("ai4i_machine_failure_rf_production")
    adapter = AI4IInferenceAdapter(model_record=model_record)
    legacy = ProductionPredictor()

    adapter_res = adapter.predict(ai4i_sample_data)[0]
    legacy_res = legacy.predict(ai4i_sample_data)[0]

    assert adapter_res.predicted_class == legacy_res["predicted_label"]
    assert adapter_res.details["estimated_anomaly_score"] == legacy_res["estimated_anomaly_score"]
    assert adapter_res.details["status"] == legacy_res["status"]
    assert adapter_res.details["risk_level"] == legacy_res["risk_level"]


# =====================================================================
# CWRU INFERENCE ADAPTER TESTS
# =====================================================================

@pytest.fixture
def cwru_sample_data():
    return {
        "de_rms": 0.1532,
        "de_peak_to_peak": 0.621,
        "de_kurtosis": 3.12,
        "de_skewness": 0.045,
        "de_crest_factor": 2.51,
        "de_shape_factor": 1.25,
        "de_impulse_factor": 3.10,
        "de_margin_factor": 4.12,
        "spectral_centroid": 1495.2,
        "spectral_spread": 452.1,
        "resonance_band_magnitude_kurtosis": 3.55,
        "bpfo_envelope_power": 0.0021,
        "bpfi_envelope_power": 0.0011,
        "two_bsf_envelope_power": 0.00045,
        "shaft_harmonics_ratio": 0.098,
        "high_freq_resonance_ratio": 0.052,
    }


def test_cwru_four_class_adapter(cwru_sample_data):
    model_record = get_model_registry().get_model("cwru_bearing_fault_4class_rf_v1")
    adapter = CWRUFourClassAdapter(model_record=model_record)

    results = adapter.predict(cwru_sample_data)
    assert len(results) == 1
    res = results[0]

    assert isinstance(res, PredictionResult)
    assert res.dataset_id == "cwru_bearing"
    assert res.task_id == "cwru_bearing_fault_4class"
    assert res.task_type == "multiclass_classification"
    assert res.predicted_class in ["Ball", "Inner Race", "Normal", "Outer Race"]
    assert len(res.class_scores) == 4
    for cls_name in ["Ball", "Inner Race", "Normal", "Outer Race"]:
        assert cls_name in res.class_scores
    assert res.probability_status == "UNCALIBRATED"
    assert any("Normal baseline contains 1 physical specimen" in w for w in res.warnings)


def test_cwru_three_class_adapter(cwru_sample_data):
    model_record = get_model_registry().get_model("cwru_bearing_fault_3class_rf_v1")
    adapter = CWRUThreeClassAdapter(model_record=model_record)

    results = adapter.predict(cwru_sample_data)
    assert len(results) == 1
    res = results[0]

    assert isinstance(res, PredictionResult)
    assert res.dataset_id == "cwru_bearing"
    assert res.task_id == "cwru_bearing_fault_3class"
    assert res.predicted_class in ["Ball", "Inner Race", "Outer Race"]
    assert "Normal" not in res.class_scores
    assert len(res.class_scores) == 3
    for cls_name in ["Ball", "Inner Race", "Outer Race"]:
        assert cls_name in res.class_scores
    assert res.probability_status == "UNCALIBRATED"
    assert any("Brier score 0.7833" in w for w in res.warnings)
    assert any("Normal class is strictly excluded" in w for w in res.warnings)


def test_cwru_adapter_rejects_missing_features(cwru_sample_data):
    model_record = get_model_registry().get_model("cwru_bearing_fault_4class_rf_v1")
    adapter = CWRUFourClassAdapter(model_record=model_record)

    incomplete = cwru_sample_data.copy()
    del incomplete["de_rms"]

    with pytest.raises(SchemaValidationError):
        adapter.predict(incomplete)


def test_cwru_adapter_rejects_nan_inf(cwru_sample_data):
    model_record = get_model_registry().get_model("cwru_bearing_fault_4class_rf_v1")
    adapter = CWRUFourClassAdapter(model_record=model_record)

    corrupted = cwru_sample_data.copy()
    corrupted["bpfo_envelope_power"] = np.nan

    with pytest.raises(MissingValueError):
        adapter.predict(corrupted)


# =====================================================================
# TRACK-AWARE INFERENCE ENGINE INTEGRATION TESTS
# =====================================================================

def test_inference_engine_end_to_end_ai4i(ai4i_sample_data):
    engine = get_inference_engine()
    engine.clear_audit_records()

    req = InferenceRequest(
        dataset_id="ai4i_machine_failure",
        task_id="ai4i_machine_failure_classification",
        features=ai4i_sample_data,
    )
    results = engine.predict(req)
    assert len(results) == 1
    assert results[0].predicted_class in [0, 1]

    audits = engine.get_audit_records()
    assert len(audits) == 1
    assert audits[0].dataset_id == "ai4i_machine_failure"
    assert audits[0].sample_count == 1
    assert audits[0].validation_status == "PASSED"


def test_inference_engine_batch_cwru(cwru_sample_data):
    engine = get_inference_engine()
    engine.clear_audit_records()

    # Batch of 3 identical samples
    batch = [cwru_sample_data, cwru_sample_data, cwru_sample_data]
    req = InferenceRequest(
        dataset_id="cwru_bearing",
        task_id="cwru_bearing_fault_4class",
        features=batch,
    )
    results = engine.predict(req)
    assert len(results) == 3
    for r in results:
        assert r.predicted_class in ["Ball", "Inner Race", "Normal", "Outer Race"]
        assert r.probability_status == "UNCALIBRATED"

    audits = engine.get_audit_records()
    assert len(audits) == 1
    assert audits[0].sample_count == 3


def test_inference_engine_blocks_cross_track_features(ai4i_sample_data):
    engine = get_inference_engine()

    # Submitting AI4I tabular data to CWRU task
    req = InferenceRequest(
        dataset_id="cwru_bearing",
        task_id="cwru_bearing_fault_4class",
        features=ai4i_sample_data,
    )
    with pytest.raises(SchemaValidationError):
        engine.predict(req)
