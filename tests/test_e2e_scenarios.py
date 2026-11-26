"""
End-to-End Scenario Verification for Stage 3D Platform Integration.
Validates the complete lifecycle:
- Scenario A: AI4I 6-feature prediction
- Scenario B: CWRU 4-class research prediction
- Scenario C: CWRU 3-class research prediction (Normal absent)
- Scenario D: Cross-track feature submission blocked
- Scenario E: Task mismatch blocked
- Scenario F: Research gating disabled blocked
- Scenario G: Existing AI4I regression and simulator integrity
"""

import pytest
from fastapi.testclient import TestClient

from app import app
from tests.auth_helpers import get_auth_headers


@pytest.fixture
def client():
    return TestClient(app, headers=get_auth_headers("ADMIN"))


def test_scenario_a_ai4i_end_to_end(client):
    """Scenario A: Select AI4I -> submit valid 6-feature input -> binary prediction result."""
    payload = {
        "dataset_id": "ai4i_machine_failure",
        "task_id": "ai4i_machine_failure_classification",
        "records": {
            "Type": "L",
            "Air temperature [K]": 300.0,
            "Process temperature [K]": 310.0,
            "Rotational speed [rpm]": 1500.0,
            "Torque [Nm]": 40.0,
            "Tool wear [min]": 5.0,
        },
    }
    res = client.post("/api/v2/predict", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert data["dataset_id"] == "ai4i_machine_failure"
    assert data["probability_status"] == "STATISTICAL_ESTIMATE"
    assert len(data["predictions"]) == 1
    assert data["predictions"][0]["predicted_class"] in [0, 1]
    assert "0" in data["predictions"][0]["class_scores"]
    assert "1" in data["predictions"][0]["class_scores"]


def test_scenario_b_cwru_4class_end_to_end(client, monkeypatch):
    """Scenario B: Enable research mode -> select CWRU -> 4-class task -> receive 4 classes & UNCALIBRATED."""
    monkeypatch.setenv("ENABLE_CWRU_RESEARCH_INFERENCE", "true")
    payload = {
        "dataset_id": "cwru_bearing",
        "task_id": "cwru_bearing_fault_4class",
        "records": {
            "de_rms": 0.071,
            "de_peak_to_peak": 0.35,
            "de_kurtosis": 2.82,
            "de_skewness": 0.012,
            "de_crest_factor": 2.46,
            "de_shape_factor": 1.25,
            "de_impulse_factor": 3.08,
            "de_margin_factor": 3.80,
            "spectral_centroid": 1250.0,
            "spectral_spread": 380.0,
            "resonance_band_magnitude_kurtosis": 2.95,
            "bpfo_envelope_power": 0.0001,
            "bpfi_envelope_power": 0.0001,
            "two_bsf_envelope_power": 0.00005,
            "shaft_harmonics_ratio": 0.05,
            "high_freq_resonance_ratio": 0.02,
        },
    }
    res = client.post("/api/v2/predict", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert data["dataset_id"] == "cwru_bearing"
    assert data["task_id"] == "cwru_bearing_fault_4class"
    pred = data["predictions"][0]
    assert pred["predicted_class"] in ["Ball", "Inner Race", "Normal", "Outer Race"]
    assert pred["probability_status"] == "UNCALIBRATED"
    assert len(pred["class_scores"]) == 4
    for c in ["Ball", "Inner Race", "Normal", "Outer Race"]:
        assert c in pred["class_scores"]


def test_scenario_c_cwru_3class_end_to_end(client, monkeypatch):
    """Scenario C: Select CWRU -> 3-class task -> receive fault-mode prediction -> verify Normal is absent."""
    monkeypatch.setenv("ENABLE_CWRU_RESEARCH_INFERENCE", "true")
    payload = {
        "dataset_id": "cwru_bearing",
        "task_id": "cwru_bearing_fault_3class",
        "records": {
            "de_rms": 0.155,
            "de_peak_to_peak": 0.72,
            "de_kurtosis": 4.52,
            "de_skewness": 0.11,
            "de_crest_factor": 3.12,
            "de_shape_factor": 1.35,
            "de_impulse_factor": 4.21,
            "de_margin_factor": 5.60,
            "spectral_centroid": 1650.0,
            "spectral_spread": 520.0,
            "resonance_band_magnitude_kurtosis": 4.80,
            "bpfo_envelope_power": 0.0008,
            "bpfi_envelope_power": 0.0085,
            "two_bsf_envelope_power": 0.0006,
            "shaft_harmonics_ratio": 0.12,
            "high_freq_resonance_ratio": 0.08,
        },
    }
    res = client.post("/api/v2/predict", json=payload)
    assert res.status_code == 200
    data = res.json()
    pred = data["predictions"][0]
    assert pred["predicted_class"] in ["Ball", "Inner Race", "Outer Race"]
    assert "Normal" not in pred["class_scores"]
    assert len(pred["class_scores"]) == 3
    assert pred["probability_status"] == "UNCALIBRATED"


def test_scenario_d_cross_track_rejection(client, monkeypatch):
    """Scenario D: Send CWRU schema with AI4I model ID -> reject."""
    monkeypatch.setenv("ENABLE_CWRU_RESEARCH_INFERENCE", "true")
    payload = {
        "dataset_id": "ai4i_machine_failure",
        "task_id": "ai4i_machine_failure_classification",
        "model_id": "ai4i_machine_failure_rf_production",
        "feature_schema_id": "cwru_time_freq_16feat_v1",  # Incompatible schema
        "records": {"dummy": 1.0},
    }
    res = client.post("/api/v2/predict", json=payload)
    assert res.status_code == 400
    assert "Compatibility validation failure" in res.json()["detail"]


def test_scenario_e_task_mismatch_rejection(client, monkeypatch):
    """Scenario E: Send 3-class CWRU model for 4-class task -> reject."""
    monkeypatch.setenv("ENABLE_CWRU_RESEARCH_INFERENCE", "true")
    payload = {
        "dataset_id": "cwru_bearing",
        "task_id": "cwru_bearing_fault_4class",
        "model_id": "cwru_bearing_fault_3class_rf_v1",  # 3-class model on 4-class task
        "records": {
            "de_rms": 0.1, "de_peak_to_peak": 0.5, "de_kurtosis": 3.0, "de_skewness": 0.0,
            "de_crest_factor": 2.5, "de_shape_factor": 1.2, "de_impulse_factor": 3.0, "de_margin_factor": 4.0,
            "spectral_centroid": 1500.0, "spectral_spread": 400.0, "resonance_band_magnitude_kurtosis": 3.0,
            "bpfo_envelope_power": 0.001, "bpfi_envelope_power": 0.001, "two_bsf_envelope_power": 0.0005,
            "shaft_harmonics_ratio": 0.1, "high_freq_resonance_ratio": 0.05,
        },
    }
    res = client.post("/api/v2/predict", json=payload)
    assert res.status_code == 400
    assert "Model task mismatch" in res.json()["detail"]


def test_scenario_f_research_disabled(client, monkeypatch):
    """Scenario F: Disable research inference -> attempt CWRU request -> reject clearly without loading model."""
    monkeypatch.delenv("ENABLE_CWRU_RESEARCH_INFERENCE", raising=False)
    payload = {
        "dataset_id": "cwru_bearing",
        "task_id": "cwru_bearing_fault_4class",
        "records": {},
    }
    res = client.post("/api/v2/predict", json=payload)
    assert res.status_code == 403
    assert "CWRU research inference is disabled" in res.json()["detail"]


def test_scenario_g_existing_ai4i_regression(client):
    """Scenario G: Verify legacy /api/predict and simulator initialize/step remain 100% functional."""
    # 1. Legacy /api/predict
    legacy_payload = {
        "Type": "M",
        "Air temperature [K]": 298.1,
        "Process temperature [K]": 308.6,
        "Rotational speed [rpm]": 1551.0,
        "Torque [Nm]": 42.8,
        "Tool wear [min]": 0.0,
    }
    res_predict = client.post("/api/predict", json=legacy_payload)
    assert res_predict.status_code == 200
    pred = res_predict.json()
    assert pred["predicted_label"] in [0, 1]
    assert "estimated_anomaly_score" in pred
    assert "status" in pred

    # 2. Simulator initialization
    res_sim_init = client.post("/api/simulator/initialize", json={"scenario": "normal", "machine_type": "L"})
    assert res_sim_init.status_code == 200
    sim_state = res_sim_init.json()["state"]

    # 3. Simulator step
    res_sim_step = client.post("/api/simulator/step", json={"state": sim_state})
    assert res_sim_step.status_code == 200
    step_data = res_sim_step.json()
    assert step_data["next_state"]["tick"] == sim_state["tick"] + 1
    assert "prediction" in step_data
