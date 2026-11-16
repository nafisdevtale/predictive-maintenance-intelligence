"""
Unit tests for the Production Prediction Interface.
Tests artifact loading, validation, score bounds, and error handling without fabricating metrics.
"""

from pathlib import Path
import json
import pandas as pd
import pytest

from src.config import ALL_PREDICTOR_COLUMNS, METADATA_PATH
from src.models.predictor import ProductionPredictor, predict_reading


@pytest.fixture
def sample_reading() -> dict:
    return {
        "Type": "L",
        "Air temperature [K]": 300.2,
        "Process temperature [K]": 310.1,
        "Rotational speed [rpm]": 1520,
        "Torque [Nm]": 41.5,
        "Tool wear [min]": 65,
    }


def test_predictor_loads_production_artifacts():
    """Ensures production model and metadata load cleanly."""
    if not METADATA_PATH.exists():
        pytest.skip("Production model metadata not present on disk.")

    predictor = ProductionPredictor()
    assert predictor.model_name == "Random Forest"
    assert 0.0 < predictor.threshold < 1.0
    assert predictor.pipeline is not None


def test_predictor_single_and_batch_inference(sample_reading):
    """Verifies that predictor handles single dict and batch DataFrame accurately."""
    if not METADATA_PATH.exists():
        pytest.skip("Production model metadata not present on disk.")

    predictor = ProductionPredictor()

    # Single dictionary
    single_res = predictor.predict(sample_reading)
    assert len(single_res) == 1
    r0 = single_res[0]

    assert 0.0 <= r0["estimated_anomaly_score"] <= 1.0
    assert r0["predicted_label"] in [0, 1]
    assert r0["status"] in ["NORMAL_OPERATION", "ATTENTION_ADVISED", "MAINTENANCE_REQUIRED"]
    assert "synthetic" in r0["score_interpretation"].lower()

    # Batch DataFrame
    df = pd.DataFrame([sample_reading, sample_reading])
    batch_res = predictor.predict(df)
    assert len(batch_res) == 2


def test_predictor_rejection_of_missing_columns(sample_reading):
    """Verifies that missing predictor columns trigger a clear ValueError."""
    predictor = ProductionPredictor()
    bad_reading = sample_reading.copy()
    del bad_reading["Torque [Nm]"]

    with pytest.raises(ValueError, match="missing required predictor columns"):
        predictor.predict(bad_reading)


def test_predictor_rejection_of_nulls(sample_reading):
    """Verifies that null / NaN values are rejected."""
    predictor = ProductionPredictor()
    bad_reading = sample_reading.copy()
    bad_reading["Rotational speed [rpm]"] = None

    with pytest.raises(ValueError, match="null/NaN values"):
        predictor.predict(bad_reading)


def test_predictor_rejection_of_invalid_type(sample_reading):
    """Verifies that invalid Type categories raise ValueError."""
    predictor = ProductionPredictor()
    bad_reading = sample_reading.copy()
    bad_reading["Type"] = "InvalidType"

    with pytest.raises(ValueError, match="Invalid 'Type' categories"):
        predictor.predict(bad_reading)


def test_predictor_missing_metadata_error(tmp_path):
    """Verifies that missing metadata raises a RuntimeError rather than arbitrary fallback."""
    fake_path = tmp_path / "non_existent_metadata.json"
    with pytest.raises(RuntimeError, match="not found"):
        ProductionPredictor(metadata_path=fake_path)


def test_predict_reading_convenience_function(sample_reading):
    """Verifies the module-level convenience function."""
    if not METADATA_PATH.exists():
        pytest.skip("Production model metadata not present on disk.")

    res = predict_reading(sample_reading)
    assert "estimated_anomaly_score" in res
    assert "status" in res


def test_predictor_rejection_of_unphysical_temperature_gradient(sample_reading):
    """Verifies that Process temperature < Air temperature is rejected as unphysical in AI4I."""
    predictor = ProductionPredictor()
    bad_reading = sample_reading.copy()
    bad_reading["Air temperature [K]"] = 315.0
    bad_reading["Process temperature [K]"] = 300.0  # Cooler than air temp

    with pytest.raises(ValueError, match="Physical plausibility violation"):
        predictor.predict(bad_reading)


def test_predictor_warning_threshold_and_decision_boundaries(sample_reading):
    """Verifies explicit warning threshold (0.70x multiplier) and decision boundaries."""
    predictor = ProductionPredictor()
    assert predictor.warning_threshold_ratio == 0.70
    assert predictor.warning_threshold == round(predictor.threshold * 0.70, 4)

    res = predictor.predict(sample_reading)[0]
    assert "warning_threshold" in res
    assert "warning_threshold_ratio" in res
    assert res["warning_threshold_ratio"] == 0.70


def test_predictor_sha256_integrity_check_failure(sample_reading, tmp_path):
    """Verifies that corrupted model artifact triggers a RuntimeError on SHA-256 mismatch."""
    import copy

    # Create a mock metadata with mismatched SHA-256
    corrupted_metadata = copy.deepcopy(predictor_metadata := ProductionPredictor().metadata)
    corrupted_metadata["pipeline_sha256"] = "0" * 64

    meta_file = tmp_path / "corrupted_metadata.json"
    with open(meta_file, "w") as f:
        json.dump(corrupted_metadata, f)

    with pytest.raises(RuntimeError, match="integrity check failed"):
        ProductionPredictor(metadata_path=meta_file)

