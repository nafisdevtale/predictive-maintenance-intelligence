"""
Automated unit and regression tests for CWRU Baseline Models and Benchmarking (Stage 3B.3).

Verifies:
- Explicit feature whitelist enforcement and leakage prevention
- Protocol A (Recording-disjoint 4-class) split integrity and isolation
- Protocol B (Specimen-disjoint 3-class) split integrity and isolation
- Protocol C (Operating-condition holdout) load isolation
- Fold-specific sample weight computation without test leakage
- Model builder pipelines and encapsulation
- Comprehensive classification metric calculation
- Benchmark manifest and serialized artifact integrity
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.features.cwru_features import ALL_FEATURE_NAMES
from src.models.cwru_benchmark import (
    CWRU_FEATURE_WHITELIST,
    FOUR_CLASS_LABELS,
    THREE_CLASS_FAULT_LABELS,
    build_gradient_boosting,
    build_logistic_regression,
    build_random_forest,
    compute_classification_metrics,
    compute_fold_sample_weights,
    get_protocol_a_splits,
    get_protocol_b_splits,
    get_protocol_c_splits,
    load_cwru_feature_dataset,
    prepare_feature_matrix,
)

CSV_PATH = Path("data/processed/cwru_bearing/features/v1/cwru_features_v1.csv")
MANIFEST_PATH = Path("outputs/cwru/cwru_benchmark_manifest.json")
MODELS_DIR = Path("models/cwru")


@pytest.fixture(scope="module")
def cwru_df() -> pd.DataFrame:
    """Fixture providing the loaded CWRU feature dataset."""
    return load_cwru_feature_dataset(CSV_PATH)


def test_feature_whitelist_exactness():
    """Asserts that CWRU_FEATURE_WHITELIST matches ALL_FEATURE_NAMES exactly."""
    assert len(CWRU_FEATURE_WHITELIST) == 16
    assert set(CWRU_FEATURE_WHITELIST) == set(ALL_FEATURE_NAMES)
    
    # Assert no metadata or leakage columns are in whitelist
    forbidden = ["recording_id", "motor_load_hp", "class_label", "suggested_sample_weight"]
    for col in forbidden:
        assert col not in CWRU_FEATURE_WHITELIST


def test_load_cwru_feature_dataset(cwru_df: pd.DataFrame):
    """Verifies dataset row count, column count, and finiteness."""
    assert len(cwru_df) == 1609
    assert len(cwru_df.columns) == 35
    assert set(CWRU_FEATURE_WHITELIST).issubset(cwru_df.columns)
    
    # Assert all 16 whitelist features are 100% non-null and finite
    feat_matrix = cwru_df[CWRU_FEATURE_WHITELIST].values
    assert np.all(np.isfinite(feat_matrix))


def test_prepare_feature_matrix(cwru_df: pd.DataFrame):
    """Verifies prepare_feature_matrix extracts only whitelisted columns."""
    X, y, rec_ids, spec_groups = prepare_feature_matrix(cwru_df)
    assert X.shape == (1609, 16)
    assert len(y) == 1609
    assert len(rec_ids) == 1609
    assert len(spec_groups) == 1609

    # Rejection of unapproved columns
    with pytest.raises(ValueError):
        prepare_feature_matrix(cwru_df, feature_whitelist=["motor_load_hp"])


def test_protocol_a_splits_isolation(cwru_df: pd.DataFrame):
    """Verifies Protocol A 4-fold recording-disjoint split."""
    splits = get_protocol_a_splits(cwru_df, n_splits=4, random_state=42)
    assert len(splits) == 4

    tested_indices = set()
    for fold, (train_idx, test_idx) in enumerate(splits):
        train_df = cwru_df.iloc[train_idx]
        test_df = cwru_df.iloc[test_idx]

        # Zero recording overlap
        train_recs = set(train_df["recording_id"])
        test_recs = set(test_df["recording_id"])
        assert train_recs.isdisjoint(test_recs), f"Fold {fold} has recording overlap!"

        # All 4 classes represented in test fold
        test_classes = set(test_df["class_label"])
        assert test_classes == set(FOUR_CLASS_LABELS)

        # Track tested indices
        tested_indices.update(test_idx)

    # Every window tested exactly once
    assert len(tested_indices) == 1609


def test_protocol_b_splits_isolation(cwru_df: pd.DataFrame):
    """Verifies Protocol B 3-fold specimen-disjoint split on fault classes."""
    df_fault = cwru_df[cwru_df["class_label"] != "Normal"].copy().reset_index(drop=True)
    assert len(df_fault) == 1508
    assert "Normal" not in df_fault["class_label"].values

    splits = get_protocol_b_splits(df_fault)
    assert len(splits) == 3

    tested_indices = set()
    for fold, (train_idx, test_idx) in enumerate(splits):
        train_df = df_fault.iloc[train_idx]
        test_df = df_fault.iloc[test_idx]

        # Zero specimen group overlap
        train_specs = set(train_df["derived_specimen_group"])
        test_specs = set(test_df["derived_specimen_group"])
        assert train_specs.isdisjoint(test_specs), f"Fold {fold} has specimen overlap!"

        # All 3 fault classes present in test fold
        test_classes = set(test_df["class_label"])
        assert test_classes == set(THREE_CLASS_FAULT_LABELS)

        tested_indices.update(test_idx)

    # Every fault window tested exactly once
    assert len(tested_indices) == 1508


def test_protocol_c_splits_isolation(cwru_df: pd.DataFrame):
    """Verifies Protocol C operating-condition holdout split."""
    train_idx, test_idx = get_protocol_c_splits(cwru_df, train_loads=(0, 1, 2), test_load=3)
    
    train_df = cwru_df.iloc[train_idx]
    test_df = cwru_df.iloc[test_idx]

    # Verify loads
    assert set(train_df["motor_load_hp"]).issubset({0, 1, 2})
    assert set(test_df["motor_load_hp"]) == {3}

    # Zero overlap
    assert set(train_df["motor_load_hp"]).isdisjoint(set(test_df["motor_load_hp"]))
    assert len(train_idx) + len(test_idx) == 1609


def test_compute_fold_sample_weights():
    """Verifies sample weights computation and normalization."""
    # Synthetic class labels with severe imbalance: 10 of A, 90 of B
    y_synth = np.array(["A"] * 10 + ["B"] * 90)
    weights = compute_fold_sample_weights(y_synth, balanced=True)

    assert weights is not None
    assert len(weights) == 100
    assert np.isclose(np.mean(weights), 1.0, atol=1e-5)
    # A should be weighted 9x higher than B
    assert np.isclose(weights[0] / weights[99], 9.0, atol=1e-5)

    # Unweighted case
    unweighted = compute_fold_sample_weights(y_synth, balanced=False)
    assert unweighted is None


def test_model_builders_and_pipelines():
    """Verifies that baseline models can be instantiated and configured properly."""
    lr = build_logistic_regression(C=1.0, random_state=42)
    assert isinstance(lr, Pipeline)
    assert "scaler" in lr.named_steps
    assert "classifier" in lr.named_steps

    rf = build_random_forest(n_estimators=10, max_depth=5, random_state=42)
    assert rf.n_estimators == 10
    assert rf.max_depth == 5

    hgb = build_gradient_boosting(max_iter=10, max_depth=3, random_state=42)
    assert hgb.max_iter == 10


def test_compute_classification_metrics():
    """Verifies multi-class evaluation metric calculations."""
    y_true = np.array(["Normal", "Inner Race", "Ball", "Outer Race"])
    y_pred = np.array(["Normal", "Inner Race", "Ball", "Outer Race"])
    
    metrics = compute_classification_metrics(y_true, y_pred, class_labels=FOUR_CLASS_LABELS)
    assert metrics["accuracy"] == 1.0
    assert metrics["balanced_accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["confusion_matrix"]["counts"] == [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ]


def test_cwru_benchmark_manifest_integrity():
    """Verifies that the benchmark manifest exists, is valid JSON, and has all protocols."""
    assert MANIFEST_PATH.exists(), f"Benchmark manifest missing at: {MANIFEST_PATH}"

    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)

    assert manifest["benchmark_milestone"] == "Stage 3B.3 — CWRU Baseline Model Training and Benchmarking"
    assert manifest["feature_schema_id"] == "cwru_time_freq_16feat_v1"
    assert len(manifest["feature_whitelist"]) == 16

    benchmarks = manifest["benchmarks"]
    assert "protocol_a" in benchmarks
    assert "protocol_b" in benchmarks
    assert "protocol_c" in benchmarks

    # Protocol A metrics check
    prot_a = benchmarks["protocol_a"]["balanced_weights"]["models"]["Random_Forest"]
    assert prot_a["pooled_oof_metrics"]["balanced_accuracy"] > 0.95
    assert prot_a["pooled_oof_metrics"]["macro_f1"] > 0.95

    # Serialized artifacts records check
    artifacts = manifest["serialized_artifacts"]
    assert "Random_Forest" in artifacts
    assert "Logistic_Regression" in artifacts
    assert "Hist_Gradient_Boosting" in artifacts

    for model_name, art_info in artifacts.items():
        art_path = Path(art_info["artifact_path"])
        assert art_path.exists(), f"Artifact missing: {art_path}"
        assert len(art_info["sha256_checksum"]) == 64


def test_cwru_serialized_artifacts_loadable(cwru_df: pd.DataFrame):
    """Verifies that all serialized baseline models load and generate valid predictions."""
    X_sample = cwru_df[CWRU_FEATURE_WHITELIST].iloc[:5].values

    for model_file in [
        "cwru_logistic_regression_baseline.joblib",
        "cwru_random_forest_baseline.joblib",
        "cwru_hist_gradient_boosting_baseline.joblib",
    ]:
        p = MODELS_DIR / model_file
        assert p.exists(), f"Model file not found: {p}"
        model = joblib.load(p)
        preds = model.predict(X_sample)
        assert len(preds) == 5
        for pred in preds:
            assert pred in FOUR_CLASS_LABELS
