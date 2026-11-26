"""
Unit and integration tests for FastAPI application endpoints.
Uses FastAPI TestClient to test health, overview, metrics, statistics, predictions, and simulator.
"""

import pytest
from fastapi.testclient import TestClient
from app import app
from tests.auth_helpers import get_auth_headers

client = TestClient(app, headers=get_auth_headers("ADMIN"))


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert "disclaimer" in data


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_ready"] is True
    assert data["model_name"] == "Random Forest"


def test_overview_endpoint():
    response = client.get("/api/overview")
    assert response.status_code == 200
    data = response.json()
    assert data["total_observations"] == 10000
    assert "class_distribution" in data
    assert data["class_distribution"]["failure_count"] == 339
    assert data["selected_model"]["model_name"] == "Random Forest"
    assert data["selected_model"]["decision_threshold"] == 0.31


def test_model_metrics_endpoint():
    response = client.get("/api/model/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "out_of_fold_validation_results" in data
    assert "held_out_test_results" in data
    assert "feature_importance_rf" in data

    rf_test = data["held_out_test_results"]["random_forest"]["default_threshold_0_5"]
    assert rf_test["average_precision_pr_auc"] > 0.80


def test_statistics_endpoint():
    response = client.get("/api/statistics")
    assert response.status_code == 200
    data = response.json()
    assert "numeric_tests" in data
    assert "categorical_test" in data
    assert "interpretations" in data
    assert len(data["numeric_tests"]) == 7


def test_predict_endpoint_valid():
    payload = {
        "Type": "L",
        "Air temperature [K]": 300.0,
        "Process temperature [K]": 310.0,
        "Rotational speed [rpm]": 1500,
        "Torque [Nm]": 40.0,
        "Tool wear [min]": 30,
    }
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "estimated_anomaly_score" in data
    assert 0.0 <= data["estimated_anomaly_score"] <= 1.0
    assert data["predicted_label"] in [0, 1]
    assert data["status"] in ["NORMAL_OPERATION", "ATTENTION_ADVISED", "MAINTENANCE_REQUIRED"]


def test_predict_endpoint_invalid_type():
    payload = {
        "Type": "Z",  # Invalid type
        "Air temperature [K]": 300.0,
        "Process temperature [K]": 310.0,
        "Rotational speed [rpm]": 1500,
        "Torque [Nm]": 40.0,
        "Tool wear [min]": 30,
    }
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 422  # Unprocessable Entity from Pydantic


def test_simulator_initialize_and_step():
    # 1. Initialize
    init_res = client.post("/api/simulator/initialize", json={"scenario": "normal", "machine_type": "L", "seed": 42})
    assert init_res.status_code == 200
    init_data = init_res.json()
    assert "state" in init_data
    state = init_data["state"]
    assert state["tick"] == 0

    # 2. Step
    step_res = client.post("/api/simulator/step", json={"state": state})
    assert step_res.status_code == 200
    step_data = step_res.json()
    assert "next_state" in step_data
    assert step_data["next_state"]["tick"] == 1
    assert "reading" in step_data
    assert "prediction" in step_data
    assert step_data["metadata"]["is_simulated"] is True


def test_fastapi_root_entrypoint_compatibility():
    """Ensures root app.py exposes the exact FastAPI app auto-detected by Vercel."""
    from app import app as root_app
    from fastapi.testclient import TestClient

    test_client = TestClient(root_app)
    res = test_client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "healthy"


def test_predict_endpoint_unphysical_temperatures_rejected():
    """Verifies that Process temperature < Air temperature returns 422 Unprocessable Entity."""
    payload = {
        "Type": "L",
        "Air temperature [K]": 315.0,
        "Process temperature [K]": 300.0,  # Unphysical: colder than ambient air
        "Rotational speed [rpm]": 1500,
        "Torque [Nm]": 40.0,
        "Tool wear [min]": 30,
    }
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 422


def test_predict_endpoint_non_finite_rejected():
    """Verifies that non-finite numbers (NaN/Inf) or invalid values are rejected by Pydantic."""
    # Test with string literal "NaN"
    payload = {
        "Type": "L",
        "Air temperature [K]": "NaN",
        "Process temperature [K]": 310.0,
        "Rotational speed [rpm]": 1500,
        "Torque [Nm]": 40.0,
        "Tool wear [min]": 30,
    }
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 422


def test_overview_endpoint_warning_threshold_policy():
    """Verifies overview contains explicit warning threshold ratio and status policy."""
    response = client.get("/api/overview")
    assert response.status_code == 200
    data = response.json()
    model = data["selected_model"]
    assert "warning_threshold" in model
    assert "warning_threshold_ratio" in model
    assert model["warning_threshold_ratio"] == 0.70
    assert "status_policy" in model


def test_simulator_step_schema_validation():
    """Verifies that malformed or incomplete simulator states are rejected with 422."""
    # 1. Missing fields
    res = client.post("/api/simulator/step", json={"state": {"tick": 1}})
    assert res.status_code == 422

    # 2. Non-finite / invalid string values
    init_res = client.post("/api/simulator/initialize", json={"scenario": "normal", "machine_type": "L"})
    valid_state = init_res.json()["state"]

    bad_state = valid_state.copy()
    bad_state["air_temp"] = "NaN"
    res = client.post("/api/simulator/step", json={"state": bad_state})
    assert res.status_code == 422

    # 3. Unphysical temperature state
    bad_temp_state = valid_state.copy()
    bad_temp_state["air_temp"] = 320.0
    bad_temp_state["process_temp"] = 300.0
    res = client.post("/api/simulator/step", json={"state": bad_temp_state})
    assert res.status_code == 422

    # 4. Negative tick
    bad_tick_state = valid_state.copy()
    bad_tick_state["tick"] = -5
    res = client.post("/api/simulator/step", json={"state": bad_tick_state})
    assert res.status_code == 422


def test_cors_explicit_origin_allowed():
    """Verifies that explicitly allowed production origin succeeds in CORS preflight."""
    response = client.options(
        "/api/predict",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_cors_unauthorized_origin_rejected():
    """Verifies that unauthorized external origins are not reflected in CORS headers."""
    response = client.options(
        "/api/predict",
        headers={
            "Origin": "https://malicious-site.example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert response.headers.get("access-control-allow-origin") != "https://malicious-site.example.com"


def test_cors_scoped_preview_regex_pattern():
    """Verifies that scoped preview regex pattern matches only this project and rejects general domains."""
    import re
    from app import preview_origin_regex

    default_pattern = r"^https:\/\/predictive-maintenance-[a-zA-Z0-9_-]+\.vercel\.app$"
    pattern = preview_origin_regex or default_pattern

    # Legitimate project preview subdomains
    assert re.match(pattern, "https://predictive-maintenance-frontend-git-main.vercel.app") is not None
    assert re.match(pattern, "https://predictive-maintenance-backend-pr-12.vercel.app") is not None

    # Unrelated tenants or malicious domains must fail
    assert re.match(pattern, "https://other-company-app.vercel.app") is None
    assert re.match(pattern, "https://attacker.vercel.app") is None
    assert re.match(pattern, "https://predictive-maintenance.com") is None



