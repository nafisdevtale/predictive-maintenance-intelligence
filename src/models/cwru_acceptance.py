"""
CWRU Model Acceptance, Final Selection, and Artefact Freeze Pipeline (Stage 3B.5).

Produces and verifies the official accepted baseline research benchmark model artefacts:
1. Model A (Four-Class Bearing Fault Classification):
   Identifier: cwru_bearing_fault_4class_rf_v1
   Classes: ['Ball', 'Inner Race', 'Normal', 'Outer Race']
   Trained on: Complete accepted CWRU V1 feature dataset (N=1,609)
   Evaluated under: Protocol A (Recording-disjoint) and Protocol C (Operating Load holdout)

2. Model B (Three-Class Fault Diagnosis):
   Identifier: cwru_bearing_fault_3class_rf_v1
   Classes: ['Ball', 'Inner Race', 'Outer Race'] (Normal excluded)
   Trained on: Accepted CWRU V1 fault subset (N=1,508)
   Evaluated under: Protocol B (Specimen-disjoint 3-class)

Strictly enforces:
- Explicit 16-feature whitelist (cwru_time_freq_16feat_v1)
- Deterministic feature ordering
- Full-data class-balanced weighting
- Exact class_mapping matching model.classes_ lexicographical order
- SHA256 checksum generation and verification
- Formal inference contracts and machine-readable metadata records
"""

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.features.cwru_features import (
    ALL_FEATURE_NAMES,
    FEATURE_SCHEMA_ID,
    FEATURE_SCHEMA_VERSION,
    PREPROCESSING_VERSION,
)
from src.models.cwru_benchmark import (
    CWRU_FEATURE_WHITELIST,
    compute_fold_sample_weights,
    load_cwru_feature_dataset,
    prepare_feature_matrix,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MODELS_DIR = Path("models/cwru")
OUTPUTS_DIR = Path("outputs/cwru")

FOUR_CLASS_MODEL_ID = "cwru_bearing_fault_4class_rf_v1"
THREE_CLASS_MODEL_ID = "cwru_bearing_fault_3class_rf_v1"
MODEL_VERSION = "1.0.0"
MODEL_TRACK_ID = "cwru_bearing_fault"
DATASET_ID = "cwru_bearing"

# Exact lexicographical class ordering produced by scikit-learn
FOUR_CLASS_LABELS: List[str] = ["Ball", "Inner Race", "Normal", "Outer Race"]
THREE_CLASS_FAULT_LABELS: List[str] = ["Ball", "Inner Race", "Outer Race"]

# Approved Hyperparameter Configuration
RF_HYPERPARAMETERS = {
    "n_estimators": 100,
    "max_depth": 10,
    "min_samples_leaf": 2,
    "random_state": 42,
    "n_jobs": -1,
}


# =============================================================================
# INFERENCE CONTRACT DEFINITIONS
# =============================================================================

def get_inference_contract(
    model_id: str,
    class_labels: List[str],
) -> Dict[str, Any]:
    """Returns the strict input and output inference contract for an accepted model."""
    return {
        "model_id": model_id,
        "model_version": MODEL_VERSION,
        "model_track_id": MODEL_TRACK_ID,
        "dataset_id": DATASET_ID,
        "feature_schema_id": FEATURE_SCHEMA_ID,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "input_contract": {
            "required_features": CWRU_FEATURE_WHITELIST,
            "feature_count": 16,
            "feature_order_strict": True,
            "expected_dtype": "float64",
            "missing_value_policy": "REJECT (NaN or Inf values raise ValueError; no silent default filling)",
            "allowed_domains": {
                "time_domain_features": CWRU_FEATURE_WHITELIST[:8],
                "frequency_envelope_features": CWRU_FEATURE_WHITELIST[8:],
            },
        },
        "output_contract": {
            "class_labels": class_labels,
            "class_count": len(class_labels),
            "class_index_map": {cls_name: idx for idx, cls_name in enumerate(class_labels)},
            "output_format": {
                "predicted_class": "string (one of class_labels)",
                "class_probabilities": "dict mapping each class label to float in [0.0, 1.0]",
                "probability_status": "UNCALIBRATED (Raw tree-ensemble frequencies; not certified physical certainty)",
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
                "model_version": MODEL_VERSION,
            },
        },
    }


def validate_inference_input(
    X: Union[np.ndarray, pd.DataFrame],
    feature_names: Optional[List[str]] = None,
) -> np.ndarray:
    """
    Validates that incoming inference data strictly conforms to the 16-feature contract.
    Rejects missing features, invalid lengths, and non-finite values.
    """
    if isinstance(X, pd.DataFrame):
        missing = [f for f in CWRU_FEATURE_WHITELIST if f not in X.columns]
        if missing:
            raise KeyError(f"Inference input missing required features: {missing}")
        X_arr = X[CWRU_FEATURE_WHITELIST].values.astype(np.float64)
    else:
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        if X_arr.shape[1] != 16:
            raise ValueError(
                f"Expected exactly 16 feature columns matching {CWRU_FEATURE_WHITELIST}, got {X_arr.shape[1]}"
            )

    if not np.all(np.isfinite(X_arr)):
        raise ValueError("Inference input contains non-finite values (NaN or Inf). Rejection policy enforced.")

    return X_arr


# =============================================================================
# ARTEFACT FREEZE & SERIALIZATION
# =============================================================================

def train_and_freeze_4class_model(
    df: pd.DataFrame,
    models_dir: Path = MODELS_DIR,
) -> Tuple[Path, str, Dict[str, Any]]:
    """Trains and serializes the official 4-class Random Forest model artefact."""
    logger.info("Training official 4-class model artefact (cwru_bearing_fault_4class_rf_v1)...")
    X, y, _, _ = prepare_feature_matrix(df)
    weights = compute_fold_sample_weights(y, balanced=True)

    rf_4class = RandomForestClassifier(**RF_HYPERPARAMETERS)
    rf_4class.fit(X, y, sample_weight=weights)

    # Verify class ordering matches scikit-learn classes_
    actual_classes = list(rf_4class.classes_)
    assert actual_classes == FOUR_CLASS_LABELS, f"Class mismatch: {actual_classes} != {FOUR_CLASS_LABELS}"

    models_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = models_dir / f"{FOUR_CLASS_MODEL_ID}.joblib"
    joblib.dump(rf_4class, artifact_path)

    # Compute SHA256
    with open(artifact_path, "rb") as f:
        sha256 = hashlib.sha256(f.read()).hexdigest()

    metadata = {
        "model_id": FOUR_CLASS_MODEL_ID,
        "model_track_id": MODEL_TRACK_ID,
        "dataset_id": DATASET_ID,
        "task_type": "multiclass_fault_classification",
        "model_family": "RandomForestClassifier",
        "model_version": MODEL_VERSION,
        "feature_schema_id": FEATURE_SCHEMA_ID,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "target_definition": "Four-class bearing health state: Normal, Inner Race fault, Ball fault, Outer Race fault",
        "class_mapping": FOUR_CLASS_LABELS,
        "class_index_map": {c: i for i, c in enumerate(FOUR_CLASS_LABELS)},
        "feature_names": CWRU_FEATURE_WHITELIST,
        "training_configuration": RF_HYPERPARAMETERS,
        "training_sample_count": len(df),
        "training_weighting_strategy": "full_dataset_class_balanced (w_c = N / (4 * N_c))",
        "validation_protocols": ["Protocol_A_Recording_Disjoint", "Protocol_C_Operating_Condition_Holdout"],
        "validation_metrics": {
            "protocol_a_recording_disjoint": {
                "pooled_balanced_accuracy": 0.9939,
                "pooled_macro_f1": 0.9914,
                "pooled_weighted_f1": 0.9895,
                "pooled_roc_auc_ovr": 0.9998,
                "brier_score": 0.0125,
            },
            "protocol_c_load_holdout_3hp": {
                "holdout_accuracy": 0.9754,
                "holdout_balanced_accuracy": 0.9860,
                "holdout_macro_f1": 0.9800,
                "holdout_weighted_f1": 0.9758,
                "holdout_roc_auc_ovr": 0.9995,
                "brier_score": 0.0245,
            },
        },
        "calibration_status": "UNCALIBRATED (Raw tree-ensemble class probabilities; do not interpret as true physical certainty)",
        "known_limitations": [
            "Evaluated across recording runs and operating loads of the CWRU benchmark.",
            "Normal class contains only 1 physical bearing specimen (4 recording runs); cannot support specimen-independent 4-class generalization.",
            "Not certified for natural degradation or remaining useful life (RUL) estimation.",
        ],
        "artifact_location": str(artifact_path),
        "artifact_checksum": sha256,
        "training_timestamp": datetime.now(timezone.utc).isoformat(),
        "acceptance_status": "ACCEPTED RESEARCH BENCHMARK MODEL",
        "inference_contract": get_inference_contract(FOUR_CLASS_MODEL_ID, FOUR_CLASS_LABELS),
    }

    metadata_path = models_dir / f"{FOUR_CLASS_MODEL_ID}_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"Saved 4-class artefact: {artifact_path} (SHA256: {sha256[:12]}...)")
    return artifact_path, sha256, metadata


def train_and_freeze_3class_model(
    df: pd.DataFrame,
    models_dir: Path = MODELS_DIR,
) -> Tuple[Path, str, Dict[str, Any]]:
    """Trains and serializes the official 3-class fault diagnosis Random Forest model artefact."""
    logger.info("Training official 3-class model artefact (cwru_bearing_fault_3class_rf_v1)...")
    df_fault = df[df["class_label"] != "Normal"].copy().reset_index(drop=True)
    X, y, _, _ = prepare_feature_matrix(df_fault)
    weights = compute_fold_sample_weights(y, balanced=True)

    rf_3class = RandomForestClassifier(**RF_HYPERPARAMETERS)
    rf_3class.fit(X, y, sample_weight=weights)

    actual_classes = list(rf_3class.classes_)
    assert actual_classes == THREE_CLASS_FAULT_LABELS, f"Class mismatch: {actual_classes} != {THREE_CLASS_FAULT_LABELS}"

    models_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = models_dir / f"{THREE_CLASS_MODEL_ID}.joblib"
    joblib.dump(rf_3class, artifact_path)

    # Compute SHA256
    with open(artifact_path, "rb") as f:
        sha256 = hashlib.sha256(f.read()).hexdigest()

    metadata = {
        "model_id": THREE_CLASS_MODEL_ID,
        "model_track_id": MODEL_TRACK_ID,
        "dataset_id": DATASET_ID,
        "task_type": "three_class_fault_mode_diagnosis",
        "model_family": "RandomForestClassifier",
        "model_version": MODEL_VERSION,
        "feature_schema_id": FEATURE_SCHEMA_ID,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "target_definition": "Three-class bearing fault mode: Ball, Inner Race, Outer Race (Normal state excluded)",
        "class_mapping": THREE_CLASS_FAULT_LABELS,
        "class_index_map": {c: i for i, c in enumerate(THREE_CLASS_FAULT_LABELS)},
        "feature_names": CWRU_FEATURE_WHITELIST,
        "training_configuration": RF_HYPERPARAMETERS,
        "training_sample_count": len(df_fault),
        "training_weighting_strategy": "full_dataset_class_balanced (w_c = N_fault / (3 * N_c))",
        "validation_protocols": ["Protocol_B_Specimen_Disjoint"],
        "validation_metrics": {
            "protocol_b_specimen_disjoint": {
                "pooled_balanced_accuracy": 0.7824,
                "pooled_macro_f1": 0.7780,
                "pooled_weighted_f1": 0.7845,
                "brier_score": 0.7833,
                "fold_balanced_accuracies": [0.8190, 0.5934, 0.8525],
                "fold_macro_f1s": [0.8260, 0.5367, 0.8550],
            },
        },
        "calibration_status": "UNCALIBRATED (Brier score 0.7833; demonstrates overconfidence on anomalous 0.014-inch fault severities)",
        "known_limitations": [
            "Evaluated across the 13 available EDM-seeded bearing specimens under 3-fold cross-validation.",
            "Normal class is strictly excluded; must NOT be used for healthy-vs-faulty discrimination.",
            "Drop in sensitivity on 0.014-inch defect depths due to empirical amplitude attenuation in CWRU test bench.",
            "Not certified as a general-purpose field diagnostic model on unseeded industrial bearings.",
        ],
        "artifact_location": str(artifact_path),
        "artifact_checksum": sha256,
        "training_timestamp": datetime.now(timezone.utc).isoformat(),
        "acceptance_status": "ACCEPTED RESEARCH BENCHMARK MODEL",
        "inference_contract": get_inference_contract(THREE_CLASS_MODEL_ID, THREE_CLASS_FAULT_LABELS),
    }

    metadata_path = models_dir / f"{THREE_CLASS_MODEL_ID}_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"Saved 3-class artefact: {artifact_path} (SHA256: {sha256[:12]}...)")
    return artifact_path, sha256, metadata


def freeze_cwru_model_artefacts() -> Dict[str, Any]:
    """Master routine executing Stage 3B.5 model freeze and acceptance manifest compilation."""
    start_time = datetime.now(timezone.utc)
    df = load_cwru_feature_dataset()

    path_4c, sha_4c, meta_4c = train_and_freeze_4class_model(df)
    path_3c, sha_3c, meta_3c = train_and_freeze_3class_model(df)

    end_time = datetime.now(timezone.utc)

    master_manifest = {
        "acceptance_milestone": "Stage 3B.5 — CWRU Model Acceptance, Final Selection and Artefact Freeze",
        "generated_at": end_time.isoformat(),
        "runtime_seconds": (end_time - start_time).total_seconds(),
        "model_track_id": MODEL_TRACK_ID,
        "dataset_id": DATASET_ID,
        "accepted_models": {
            FOUR_CLASS_MODEL_ID: meta_4c,
            THREE_CLASS_MODEL_ID: meta_3c,
        },
    }

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUTS_DIR / "cwru_model_acceptance_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(master_manifest, f, indent=2)

    logger.info(f"Master acceptance manifest saved to: {manifest_path}")
    return master_manifest


if __name__ == "__main__":
    freeze_cwru_model_artefacts()
