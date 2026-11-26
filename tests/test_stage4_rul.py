"""
Automated unit and integration tests for Stage 4C Remaining Useful Life (RUL) Intelligence.
Verifies run-to-failure dataset generation, bearing-disjoint protocol,
tree-ensemble RUL regression with quantile uncertainty intervals,
and RUL prediction API endpoints.
"""

import pytest
from starlette.testclient import TestClient

from app import app
from tests.auth_helpers import get_auth_headers
from src.rul.dataset import generate_bearing_run_to_failure_trajectory, get_bearing_disjoint_rul_dataset
from src.rul.models import DegradationStage, RULPredictionResult
from src.rul.pipeline import BearingRULPredictor, DEGRADATION_FEATURE_KEYS


@pytest.fixture
def client():
    return TestClient(app, headers=get_auth_headers("ADMIN"))


# -------------------------------------------------------------
# 1. Dataset Generation & Bearing-Disjoint Protocol Tests
# -------------------------------------------------------------

def test_bearing_run_to_failure_generator():
    trajectory = generate_bearing_run_to_failure_trajectory(
        bearing_id="BEARING-TEST",
        total_life_hours=100.0,
        time_step_hours=1.0,
        seed=42,
    )
    assert len(trajectory) == 100
    assert trajectory[0].operating_hours == 0.0
    assert trajectory[0].true_rul_hours == 100.0
    assert trajectory[-1].true_rul_hours == 1.0
    # Wear progression: RMS and P2P growth should increase near end-of-life
    assert trajectory[-1].rms_progression_ratio > trajectory[0].rms_progression_ratio
    assert trajectory[-1].peak_to_peak_growth > trajectory[0].peak_to_peak_growth


def test_bearing_disjoint_splits():
    train_records, test_records = get_bearing_disjoint_rul_dataset()

    # Bearings in train set must be strictly disjoint from test set
    train_bearing_ids = {r.bearing_id for r in train_records}
    test_bearing_ids = {r.bearing_id for r in test_records}

    assert len(train_bearing_ids.intersection(test_bearing_ids)) == 0
    assert "BEARING-04-TEST" in test_bearing_ids
    assert "BEARING-01" in train_bearing_ids
    assert len(train_records) > 1000
    assert len(test_records) > 500


# -------------------------------------------------------------
# 2. RUL Predictor & Quantile Uncertainty Interval Tests
# -------------------------------------------------------------

def test_rul_predictor_inference_and_quantile_intervals():
    predictor = BearingRULPredictor()

    # Nominal early-life healthy features
    healthy_features = {
        "rms_progression_ratio": 1.02,
        "peak_to_peak_growth": 1.05,
        "kurtosis_trend": 0.001,
        "crest_factor_trend": 0.002,
        "high_freq_energy_ratio": 0.35,
        "window_variation": 0.005,
    }
    result_healthy = predictor.predict(asset_id="PUMP-01", features=healthy_features)

    assert result_healthy.predicted_rul_hours > 300.0
    assert result_healthy.degradation_stage in (DegradationStage.HEALTHY, DegradationStage.STEADY_DEGRADATION)
    assert result_healthy.health_index > 0.60
    lower_h, upper_h = result_healthy.prediction_interval_hours
    assert lower_h <= result_healthy.predicted_rul_hours <= upper_h
    assert result_healthy.uncertainty_status == "TREE_ENSEMBLE_DISPERSION_UNCALIBRATED"

    # Late-life degraded features
    degraded_features = {
        "rms_progression_ratio": 4.50,
        "peak_to_peak_growth": 5.20,
        "kurtosis_trend": 0.85,
        "crest_factor_trend": 0.55,
        "high_freq_energy_ratio": 0.85,
        "window_variation": 0.08,
    }
    result_degraded = predictor.predict(asset_id="PUMP-01", features=degraded_features)

    assert result_degraded.predicted_rul_hours < 150.0
    assert result_degraded.degradation_stage in (DegradationStage.ACCELERATED_WEAR, DegradationStage.CRITICAL_REPLACEMENT_DUE)
    assert result_degraded.health_index < 0.35
    lower_d, upper_d = result_degraded.prediction_interval_hours
    assert lower_d <= result_degraded.predicted_rul_hours <= upper_d


# -------------------------------------------------------------
# 3. RUL API Endpoints Tests
# -------------------------------------------------------------

def test_api_rul_models_and_benchmarks(client):
    res = client.get("/api/v2/rul/models")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert data["default_model_id"] == "nasa_ims_bearing_rul_rf_v1"

    bm_res = client.get("/api/v2/rul/benchmarks")
    assert bm_res.status_code == 200
    bm_data = bm_res.json()
    assert len(bm_data["benchmarks"]) >= 2
    assert "NASA IMS" in bm_data["benchmarks"][0]["name"]


def test_api_rul_predict_endpoint(client):
    payload = {
        "asset_id": "PUMP-01",
        "bearing_id": "B1",
        "features": {
            "rms_progression_ratio": 1.25,
            "peak_to_peak_growth": 1.30,
            "kurtosis_trend": 0.05,
            "crest_factor_trend": 0.03,
            "high_freq_energy_ratio": 0.42,
            "window_variation": 0.015,
        },
    }
    res = client.post("/api/v2/rul/predict", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["asset_id"] == "PUMP-01"
    assert data["predicted_rul_hours"] > 0
    assert len(data["prediction_interval_hours"]) == 2
    assert data["unit"] == "hours"
    assert data["uncertainty_status"] == "TREE_ENSEMBLE_DISPERSION_UNCALIBRATED"


def test_api_rul_trajectory_endpoint(client):
    res = client.get("/api/v2/rul/trajectory/PUMP-01?total_hours=500&points=25")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert data["asset_id"] == "PUMP-01"
    assert len(data["trajectory"]) > 0
    first_pt = data["trajectory"][0]
    assert "predicted_rul_hours" in first_pt
    assert "health_index" in first_pt
    assert "degradation_stage" in first_pt
