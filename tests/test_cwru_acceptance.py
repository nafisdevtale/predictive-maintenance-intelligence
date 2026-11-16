"""
Automated unit and regression tests for Stage 3B.5 CWRU Model Acceptance and Artefact Freeze.

Verifies:
- 4-class model label contract ('Normal', 'Inner Race', 'Ball', 'Outer Race')
- 3-class model label contract ('Inner Race', 'Ball', 'Outer Race') with Normal strictly excluded
- Both models strictly enforce the 16-feature whitelist and deterministic order
- Rejection of invalid, missing, or non-finite inputs
- Model artifact file existence and SHA256 checksum verification
- Metadata schema and compatibility contracts
- Deterministic prediction generation matching inference contracts
"""

import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

from src.features.cwru_features import ALL_FEATURE_NAMES
from src.models.cwru_acceptance import (
    FOUR_CLASS_LABELS,
    FOUR_CLASS_MODEL_ID,
    THREE_CLASS_FAULT_LABELS,
    THREE_CLASS_MODEL_ID,
    get_inference_contract,
    validate_inference_input,
)
from src.models.cwru_benchmark import CWRU_FEATURE_WHITELIST, load_cwru_feature_dataset

MODELS_DIR = Path("models/cwru")
OUTPUTS_DIR = Path("outputs/cwru")
ACCEPTANCE_MANIFEST_PATH = OUTPUTS_DIR / "cwru_model_acceptance_manifest.json"


@pytest.fixture(scope="module")
def cwru_df() -> pd.DataFrame:
    return load_cwru_feature_dataset()


def test_acceptance_manifest_schema_and_integrity():
    """Verifies that the master acceptance manifest exists and contains both models."""
    assert ACCEPTANCE_MANIFEST_PATH.exists(), f"Missing manifest: {ACCEPTANCE_MANIFEST_PATH}"

    with open(ACCEPTANCE_MANIFEST_PATH) as f:
        manifest = json.load(f)

    assert manifest["acceptance_milestone"] == "Stage 3B.5 — CWRU Model Acceptance, Final Selection and Artefact Freeze"
    assert "accepted_models" in manifest

    models = manifest["accepted_models"]
    assert FOUR_CLASS_MODEL_ID in models
    assert THREE_CLASS_MODEL_ID in models

    # Check 4-class metadata
    meta_4c = models[FOUR_CLASS_MODEL_ID]
    assert meta_4c["class_mapping"] == FOUR_CLASS_LABELS
    assert meta_4c["feature_names"] == CWRU_FEATURE_WHITELIST
    assert meta_4c["acceptance_status"] == "ACCEPTED RESEARCH BENCHMARK MODEL"
    assert "calibration_status" in meta_4c

    # Check 3-class metadata
    meta_3c = models[THREE_CLASS_MODEL_ID]
    assert meta_3c["class_mapping"] == THREE_CLASS_FAULT_LABELS
    assert "Normal" not in meta_3c["class_mapping"]
    assert meta_3c["feature_names"] == CWRU_FEATURE_WHITELIST
    assert meta_3c["acceptance_status"] == "ACCEPTED RESEARCH BENCHMARK MODEL"


def test_four_class_artifact_checksum_and_loading(cwru_df: pd.DataFrame):
    """Verifies SHA256 checksum and deterministic prediction of 4-class model."""
    art_path = MODELS_DIR / f"{FOUR_CLASS_MODEL_ID}.joblib"
    meta_path = MODELS_DIR / f"{FOUR_CLASS_MODEL_ID}_metadata.json"

    assert art_path.exists(), f"Missing 4-class artefact: {art_path}"
    assert meta_path.exists(), f"Missing 4-class metadata: {meta_path}"

    with open(art_path, "rb") as f:
        computed_sha = hashlib.sha256(f.read()).hexdigest()

    with open(meta_path) as f:
        meta = json.load(f)

    assert computed_sha == meta["artifact_checksum"]
    assert meta["training_sample_count"] == 1609

    # Load model
    model = joblib.load(art_path)
    assert hasattr(model, "predict")
    assert hasattr(model, "predict_proba")
    assert list(model.classes_) == FOUR_CLASS_LABELS

    # Test prediction on valid 16-feature input
    sample_df = cwru_df.iloc[:5]
    X_val = validate_inference_input(sample_df)
    preds = model.predict(X_val)
    probs = model.predict_proba(X_val)

    assert len(preds) == 5
    assert probs.shape == (5, 4)
    for pred in preds:
        assert pred in FOUR_CLASS_LABELS


def test_three_class_artifact_checksum_and_loading(cwru_df: pd.DataFrame):
    """Verifies SHA256 checksum and deterministic prediction of 3-class model."""
    art_path = MODELS_DIR / f"{THREE_CLASS_MODEL_ID}.joblib"
    meta_path = MODELS_DIR / f"{THREE_CLASS_MODEL_ID}_metadata.json"

    assert art_path.exists(), f"Missing 3-class artefact: {art_path}"
    assert meta_path.exists(), f"Missing 3-class metadata: {meta_path}"

    with open(art_path, "rb") as f:
        computed_sha = hashlib.sha256(f.read()).hexdigest()

    with open(meta_path) as f:
        meta = json.load(f)

    assert computed_sha == meta["artifact_checksum"]
    assert meta["training_sample_count"] == 1508
    assert "Normal" not in meta["class_mapping"]

    # Load model
    model = joblib.load(art_path)
    assert hasattr(model, "predict")
    assert hasattr(model, "predict_proba")
    assert list(model.classes_) == THREE_CLASS_FAULT_LABELS

    # Test prediction on fault samples
    df_fault = cwru_df[cwru_df["class_label"] != "Normal"].iloc[:5]
    X_val = validate_inference_input(df_fault)
    preds = model.predict(X_val)
    probs = model.predict_proba(X_val)

    assert len(preds) == 5
    assert probs.shape == (5, 3)
    for pred in preds:
        assert pred in THREE_CLASS_FAULT_LABELS
        assert pred != "Normal"


def test_validate_inference_input_rejection():
    """Verifies strict rejection policy for invalid shapes, missing features, and non-finites."""
    # 1. Non-finite values
    X_nan = np.zeros((1, 16))
    X_nan[0, 5] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        validate_inference_input(X_nan)

    # 2. Incorrect column count
    X_wrong = np.zeros((1, 15))
    with pytest.raises(ValueError, match="Expected exactly 16 feature columns"):
        validate_inference_input(X_wrong)

    # 3. Missing column in DataFrame
    df_missing = pd.DataFrame({col: [1.0] for col in CWRU_FEATURE_WHITELIST[:15]})
    with pytest.raises(KeyError, match="missing required features"):
        validate_inference_input(df_missing)


def test_inference_contracts_completeness():
    """Verifies that inference contracts define required fields and mark probabilities uncalibrated."""
    contract_4c = get_inference_contract(FOUR_CLASS_MODEL_ID, FOUR_CLASS_LABELS)
    assert contract_4c["input_contract"]["feature_count"] == 16
    assert contract_4c["input_contract"]["required_features"] == CWRU_FEATURE_WHITELIST
    assert "UNCALIBRATED" in contract_4c["output_contract"]["output_format"]["probability_status"]

    contract_3c = get_inference_contract(THREE_CLASS_MODEL_ID, THREE_CLASS_FAULT_LABELS)
    assert contract_3c["output_contract"]["class_count"] == 3
    assert "Normal" not in contract_3c["output_contract"]["class_labels"]
