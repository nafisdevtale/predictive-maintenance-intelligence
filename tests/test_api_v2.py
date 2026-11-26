"""
Automated unit and integration tests for FastAPI v2 Multi-Dataset Endpoints.
Verifies discovery endpoints, research-mode gating, track-aware prediction,
schema validation, cross-track blocking, and audit trail retrieval.
"""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import app
from tests.auth_helpers import get_auth_headers


@pytest.fixture
def client():
    return TestClient(app, headers=get_auth_headers("ADMIN"))


@pytest.fixture
def ai4i_valid_payload():
    return {
        "dataset_id": "ai4i_machine_failure",
        "task_id": "ai4i_machine_failure_classification",
        "records": {
            "Type": "M",
            "Air temperature [K]": 298.1,
            "Process temperature [K]": 308.6,
            "Rotational speed [rpm]": 1551.0,
            "Torque [Nm]": 42.8,
            "Tool wear [min]": 0.0,
        },
    }


@pytest.fixture
def cwru_valid_payload():
    return {
        "dataset_id": "cwru_bearing",
        "task_id": "cwru_bearing_fault_4class",
        "records": {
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
        },
    }


# =====================================================================
# V2 DISCOVERY ENDPOINTS
# =====================================================================

def test_v2_platform_config(client):
    res = client.get("/api/v2/config")
    assert res.status_code == 200
    data = res.json()
    assert data["version"] == "2.0.0"
    assert "research_gating" in data
    assert len(data["supported_tracks"]) == 2
    track_ids = [t["dataset_id"] for t in data["supported_tracks"]]
    assert "ai4i_machine_failure" in track_ids
    assert "cwru_bearing" in track_ids


def test_v2_datasets_list(client):
    res = client.get("/api/v2/datasets")
    assert res.status_code == 200
    datasets = res.json()["datasets"]
    assert len(datasets) >= 2
    ids = [d["dataset_id"] for d in datasets]
    assert "ai4i_machine_failure" in ids
    assert "cwru_bearing" in ids


def test_v2_models_list(client):
    res = client.get("/api/v2/models")
    assert res.status_code == 200
    models = res.json()["models"]
    assert len(models) >= 3
    ids = [m["model_id"] for m in models]
    assert "ai4i_machine_failure_rf_production" in ids
    assert "cwru_bearing_fault_4class_rf_v1" in ids
    assert "cwru_bearing_fault_3class_rf_v1" in ids


def test_v2_schemas_list(client):
    res = client.get("/api/v2/schemas")
    assert res.status_code == 200
    schemas = res.json()["schemas"]
    assert len(schemas) >= 2
    ids = [s["feature_schema_id"] for s in schemas]
    assert "ai4i_tabular_v1" in ids
    assert "cwru_time_freq_16feat_v1" in ids


# =====================================================================
# V2 PREDICTION ENDPOINTS & GATING
# =====================================================================

def test_v2_predict_ai4i_success(client, ai4i_valid_payload):
    res = client.post("/api/v2/predict", json=ai4i_valid_payload)
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert data["dataset_id"] == "ai4i_machine_failure"
    assert data["task_id"] == "ai4i_machine_failure_classification"
    assert len(data["predictions"]) == 1
    pred = data["predictions"][0]
    assert pred["predicted_class"] in [0, 1]
    assert pred["probability_status"] == "STATISTICAL_ESTIMATE"
    assert "0" in pred["class_scores"] and "1" in pred["class_scores"]
    assert data["audit_id"] is not None


def test_v2_predict_cwru_gating_disabled_by_default(client, cwru_valid_payload, monkeypatch):
    monkeypatch.delenv("ENABLE_CWRU_RESEARCH_INFERENCE", raising=False)
    res = client.post("/api/v2/predict", json=cwru_valid_payload)
    assert res.status_code == 403
    assert "CWRU research inference is disabled" in res.json()["detail"]


def test_v2_predict_cwru_4class_success_when_enabled(client, cwru_valid_payload, monkeypatch):
    monkeypatch.setenv("ENABLE_CWRU_RESEARCH_INFERENCE", "true")
    res = client.post("/api/v2/predict", json=cwru_valid_payload)
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert data["dataset_id"] == "cwru_bearing"
    assert data["task_id"] == "cwru_bearing_fault_4class"
    pred = data["predictions"][0]
    assert pred["predicted_class"] in ["Ball", "Inner Race", "Normal", "Outer Race"]
    assert pred["probability_status"] == "UNCALIBRATED"
    assert len(pred["class_scores"]) == 4


def test_v2_predict_cwru_3class_success_when_enabled(client, cwru_valid_payload, monkeypatch):
    monkeypatch.setenv("ENABLE_CWRU_RESEARCH_INFERENCE", "true")
    payload = cwru_valid_payload.copy()
    payload["task_id"] = "cwru_bearing_fault_3class"
    res = client.post("/api/v2/predict", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["task_id"] == "cwru_bearing_fault_3class"
    pred = data["predictions"][0]
    assert pred["predicted_class"] in ["Ball", "Inner Race", "Outer Race"]
    assert "Normal" not in pred["class_scores"]
    assert len(pred["class_scores"]) == 3
    assert pred["probability_status"] == "UNCALIBRATED"


def test_v2_predict_cross_track_blocked(client, ai4i_valid_payload, monkeypatch):
    monkeypatch.setenv("ENABLE_CWRU_RESEARCH_INFERENCE", "true")
    # Submitting AI4I data to CWRU task
    bad_payload = {
        "dataset_id": "cwru_bearing",
        "task_id": "cwru_bearing_fault_4class",
        "records": ai4i_valid_payload["records"],
    }
    res = client.post("/api/v2/predict", json=bad_payload)
    assert res.status_code == 400
    assert "validation failure" in res.json()["detail"].lower()


def test_v2_predict_task_mismatch_blocked(client, cwru_valid_payload, monkeypatch):
    monkeypatch.setenv("ENABLE_CWRU_RESEARCH_INFERENCE", "true")
    bad_payload = cwru_valid_payload.copy()
    bad_payload["model_id"] = "cwru_bearing_fault_3class_rf_v1"  # 3-class model for 4-class task
    res = client.post("/api/v2/predict", json=bad_payload)
    assert res.status_code == 400
    assert "Model task mismatch" in res.json()["detail"]


def test_v2_predict_missing_features_rejected(client, cwru_valid_payload, monkeypatch):
    monkeypatch.setenv("ENABLE_CWRU_RESEARCH_INFERENCE", "true")
    bad_records = cwru_valid_payload["records"].copy()
    del bad_records["de_rms"]
    bad_payload = cwru_valid_payload.copy()
    bad_payload["records"] = bad_records

    res = client.post("/api/v2/predict", json=bad_payload)
    assert res.status_code == 400
    assert "missing required features" in res.json()["detail"].lower()


def test_v2_predict_nan_rejected(client, cwru_valid_payload, monkeypatch):
    monkeypatch.setenv("ENABLE_CWRU_RESEARCH_INFERENCE", "true")
    bad_records = cwru_valid_payload["records"].copy()
    bad_records["bpfo_envelope_power"] = None  # JSON null
    bad_payload = cwru_valid_payload.copy()
    bad_payload["records"] = bad_records

    res = client.post("/api/v2/predict", json=bad_payload)
    assert res.status_code == 400
    assert "validation failure" in res.json()["detail"].lower()



def test_v2_predict_planned_candidate_blocked(client):
    payload = {
        "dataset_id": "nasa_milling_wear",
        "task_id": "nasa_milling_flank_wear_regression",
        "records": {"dummy": 1.0},
    }
    res = client.post("/api/v2/predict", json=payload)
    assert res.status_code == 403
    assert "PLANNED_CANDIDATE" in res.json()["detail"]


def test_v2_predict_unknown_dataset_rejected(client):
    payload = {
        "dataset_id": "nonexistent_dataset_abc",
        "task_id": "dummy_task",
        "records": {"dummy": 1.0},
    }
    res = client.post("/api/v2/predict", json=payload)
    assert res.status_code == 404


def test_v2_audit_trail(client, ai4i_valid_payload):
    # Execute a prediction
    client.post("/api/v2/predict", json=ai4i_valid_payload)
    res = client.get("/api/v2/audit")
    assert res.status_code == 200
    audits = res.json()["audit_records"]
    assert len(audits) >= 1
    assert audits[-1]["dataset_id"] == "ai4i_machine_failure"
    assert audits[-1]["validation_status"] == "PASSED"
