"""
Automated unit and regression tests for Stage 3B.4 CWRU Model Error Analysis.

Verifies:
- Motor load observation count reconciliation
- Protocol B specimen-level error analysis output integrity
- Experiment C class-and-recording-balanced sample weight properties
- Permutation importance execution
- Multiclass Brier score calculation
- Stage 3B.4 experiment manifest schema and integrity
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.features.cwru_features import ALL_FEATURE_NAMES
from src.models.cwru_benchmark import (
    load_cwru_feature_dataset,
    prepare_feature_matrix,
    get_protocol_b_splits,
    THREE_CLASS_FAULT_LABELS,
)
from src.models.cwru_error_analysis import (
    compute_class_and_recording_weights,
    compute_multiclass_brier_score,
    compute_permutation_importance,
)

MANIFEST_PATH = Path("outputs/cwru/stage3b4/stage3b4_error_analysis_manifest.json")
WINDOW_ERRORS_PATH = Path("outputs/cwru/stage3b4/protocol_b_window_errors.csv")


@pytest.fixture(scope="module")
def cwru_df() -> pd.DataFrame:
    return load_cwru_feature_dataset()


def test_motor_load_counts_reconciliation(cwru_df: pd.DataFrame):
    """
    Verifies the exact window counts per motor load to resolve the Protocol C discrepancy.
    Load 0: 391 windows (Rec 97 has 14 windows, 13 fault recs have 29 windows).
    Loads 1, 2, 3: 406 windows each (all 14 recs have 29 windows).
    Train (Loads 0, 1, 2): 391 + 406 + 406 = 1,203 windows.
    Test (Load 3): 406 windows.
    Grand total: 1,609 windows.
    """
    counts = cwru_df["motor_load_hp"].value_counts().sort_index().to_dict()
    assert counts[0] == 391
    assert counts[1] == 406
    assert counts[2] == 406
    assert counts[3] == 406

    train_012 = counts[0] + counts[1] + counts[2]
    test_3 = counts[3]
    assert train_012 == 1203
    assert test_3 == 406
    assert train_012 + test_3 == 1609


def test_class_and_recording_weights_properties(cwru_df: pd.DataFrame):
    """
    Verifies the mathematical properties of Experiment C sample weighting:
    1. Overall mean is exactly 1.0.
    2. Sum of weights equals N_train.
    3. Sum of weights for each class is exactly N_train / C.
    4. Sum of weights for each recording within a class is equal.
    """
    df_fault = cwru_df[cwru_df["class_label"] != "Normal"].copy()
    splits = get_protocol_b_splits(df_fault)
    train_idx, _ = splits[0]
    df_train = df_fault.iloc[train_idx].copy()

    weights = compute_class_and_recording_weights(df_train)
    n_train = len(df_train)

    assert len(weights) == n_train
    assert np.isclose(np.mean(weights), 1.0, atol=1e-5)
    assert np.isclose(np.sum(weights), n_train, atol=1e-5)

    df_train["w"] = weights
    c_count = df_train["class_label"].nunique()
    expected_class_sum = n_train / c_count

    # Check each class has equal sum
    class_sums = df_train.groupby("class_label")["w"].sum().to_dict()
    for cls, val in class_sums.items():
        assert np.isclose(val, expected_class_sum, atol=1e-5), f"Class {cls} sum mismatch"

    # Check each recording within a class has equal sum
    for cls in df_train["class_label"].unique():
        sub = df_train[df_train["class_label"] == cls]
        rec_sums = sub.groupby("recording_id")["w"].sum().values
        assert np.allclose(rec_sums, rec_sums[0], atol=1e-5), f"Recordings in {cls} not equal"


def test_multiclass_brier_score():
    """Verifies multiclass Brier score calculation."""
    class_labels = ["A", "B", "C"]
    
    # Perfect predictions: Brier score must be 0.0
    y_true = np.array(["A", "B", "C"])
    y_prob_perfect = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    brier_perfect = compute_multiclass_brier_score(y_true, y_prob_perfect, class_labels)
    assert np.isclose(brier_perfect, 0.0, atol=1e-6)

    # Completely wrong predictions: Brier score must be 2.0 per sample
    y_prob_wrong = np.array([
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
    ])
    brier_wrong = compute_multiclass_brier_score(y_true, y_prob_wrong, class_labels)
    assert np.isclose(brier_wrong, 2.0, atol=1e-6)


def test_stage3b4_manifest_integrity():
    """Verifies that Stage 3B.4 manifest exists and conforms to required schema."""
    assert MANIFEST_PATH.exists(), f"Missing manifest: {MANIFEST_PATH}"

    with open(MANIFEST_PATH) as f:
        m = json.load(f)

    assert m["analysis_milestone"] == "Stage 3B.4 — CWRU Model Error Analysis and Controlled Improvement"
    assert "load_count_reconciliation" in m
    assert "protocol_b_error_analysis" in m
    assert "feature_interpretability" in m
    assert "weighting_strategy_comparison" in m
    assert "controlled_model_improvements" in m
    assert "v1_vs_v2_feature_investigation" in m

    # Check weighting strategies exist
    w_comp = m["weighting_strategy_comparison"]
    assert "Experiment_A_Unweighted" in w_comp
    assert "Experiment_B_Class_Balanced" in w_comp
    assert "Experiment_C_Class_and_Rec_Balanced" in w_comp

    # Check feature importance contains all 16 features
    perm_imp = m["feature_interpretability"]["gini_vs_permutation_importance"]
    assert len(perm_imp) == 16
    for feat in ALL_FEATURE_NAMES:
        assert feat in perm_imp


def test_protocol_b_window_errors_file():
    """Verifies that the window-level error analysis CSV exists and has 1,508 rows."""
    assert WINDOW_ERRORS_PATH.exists(), f"Missing window errors CSV: {WINDOW_ERRORS_PATH}"

    df_err = pd.read_csv(WINDOW_ERRORS_PATH)
    assert len(df_err) == 1508
    assert "is_error" in df_err.columns
    assert "prob_Ball" in df_err.columns
    assert "prob_Inner Race" in df_err.columns
    assert "prob_Outer Race" in df_err.columns

    # Verify IR_0.014 is 100% error as discovered
    ir14 = df_err[df_err["derived_specimen_group"] == "IR_0.014"]
    assert len(ir14) == 116
    assert ir14["is_error"].all()
    assert (ir14["pred_label"] == "Ball").all()

    # Verify OR_0.014 @ 6:00 is 100% error as discovered
    or14 = df_err[df_err["derived_specimen_group"] == "OR_0.014_Centered @ 6:00"]
    assert len(or14) == 116
    assert or14["is_error"].all()
    assert (or14["pred_label"] == "Ball").all()
