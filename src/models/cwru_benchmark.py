"""
CWRU Bearing Fault Classification Benchmark Pipeline.

Implements Stage 3B.3 reproducible machine-learning baseline models across three
independent evaluation protocols:
- Protocol A: Recording-Disjoint 4-Class Benchmark (StratifiedGroupKFold on recording_id)
- Protocol B: Specimen-Disjoint 3-Class Fault Diagnosis (Deterministic GroupKFold on derived_specimen_group)
- Protocol C: Operating-Condition Holdout (Train on Loads 0, 1, 2 HP -> Test on Load 3 HP)

Strictly enforces:
- Explicit 16-feature whitelist (cwru_time_freq_16feat_v1)
- Zero metadata or test label leakage
- Fold-specific sample weight recomputation
- Model family comparisons: Logistic Regression, Random Forest, HistGradientBoosting
"""

import hashlib
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelBinarizer, StandardScaler

from src.features.cwru_features import (
    ALL_FEATURE_NAMES,
    FEATURE_SCHEMA_ID,
    FEATURE_SCHEMA_VERSION,
    PREPROCESSING_VERSION,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Explicit feature whitelist: exactly the 16 approved features
CWRU_FEATURE_WHITELIST: List[str] = list(ALL_FEATURE_NAMES)

# Expected Target Classes
FOUR_CLASS_LABELS: List[str] = ["Normal", "Inner Race", "Ball", "Outer Race"]
THREE_CLASS_FAULT_LABELS: List[str] = ["Inner Race", "Ball", "Outer Race"]

# Protocol B deterministic specimen group partition across 3 folds
PROTOCOL_B_SPECIMEN_FOLDS: Dict[int, List[str]] = {
    0: [
        "BALL_0.007",
        "IR_0.007",
        "OR_0.007_Centered @ 6:00",
        "OR_0.014_Centered @ 6:00",
    ],
    1: [
        "BALL_0.014",
        "IR_0.014",
        "OR_0.007_Orthogonal @ 3:00",
        "OR_0.021_Orthogonal @ 3:00",
    ],
    2: [
        "BALL_0.021",
        "IR_0.021",
        "OR_0.007_Opposite @ 12:00",
        "OR_0.021_Centered @ 6:00",
        "OR_0.021_Opposite @ 12:00",
    ],
}


def load_cwru_feature_dataset(
    csv_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """
    Loads and validates the accepted CWRU feature dataset.
    Strictly asserts the presence of the 16 whitelisted features and checks for NaN/Inf.
    """
    if csv_path is None:
        csv_path = Path("data/processed/cwru_bearing/features/v1/cwru_features_v1.csv")
    else:
        csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"CWRU feature dataset not found at: {csv_path}")

    df = pd.read_csv(csv_path)

    # Validate shape
    if len(df) == 0:
        raise ValueError(f"CWRU feature dataset at {csv_path} is empty.")

    # Validate whitelist columns exist
    missing_feats = [col for col in CWRU_FEATURE_WHITELIST if col not in df.columns]
    if missing_feats:
        raise KeyError(
            f"Feature dataset missing approved whitelist columns: {missing_feats}"
        )

    # Validate target column exists
    if "class_label" not in df.columns:
        raise KeyError("Dataset missing 'class_label' target column.")

    # Validate finiteness across all 16 features
    feat_matrix = df[CWRU_FEATURE_WHITELIST].values
    if not np.all(np.isfinite(feat_matrix)):
        raise ValueError("Non-finite (NaN or Inf) values detected in approved predictive features.")

    return df


def prepare_feature_matrix(
    df: pd.DataFrame,
    feature_whitelist: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extracts the feature matrix X, target y, recording_ids, and specimen_groups.
    Strictly forbids including any column outside the approved whitelist in X.
    """
    if feature_whitelist is None:
        feature_whitelist = CWRU_FEATURE_WHITELIST

    # Strict whitelist assertion
    for col in feature_whitelist:
        if col not in CWRU_FEATURE_WHITELIST:
            raise ValueError(f"Feature '{col}' is not in the approved CWRU whitelist.")

    X = df[feature_whitelist].values.astype(np.float64)
    y = df["class_label"].values
    recording_ids = df["recording_id"].values
    specimen_groups = df["derived_specimen_group"].values

    assert X.shape[1] == len(feature_whitelist), (
        f"Expected {len(feature_whitelist)} columns in X, got {X.shape[1]}"
    )

    return X, y, recording_ids, specimen_groups


def compute_fold_sample_weights(
    y_train: np.ndarray,
    balanced: bool = True,
) -> Optional[np.ndarray]:
    """
    Computes sample weights strictly on the training partition within each fold.
    Never uses test set information, full-dataset counts, or held-out labels.

    When balanced=True, weights are normalized such that:
    - sum(weights for class c) = len(y_train) / n_classes
    - mean(weights) = 1.0
    """
    if not balanced:
        return None

    classes, counts = np.unique(y_train, return_counts=True)
    n_classes = len(classes)
    n_samples = len(y_train)

    # Standard balanced class weight: N / (n_classes * count)
    class_weight_map = {c: n_samples / (n_classes * count) for c, count in zip(classes, counts)}
    sample_weights = np.array([class_weight_map[c] for c in y_train], dtype=np.float64)

    assert np.isclose(np.mean(sample_weights), 1.0, atol=1e-5), "Sample weights mean must be 1.0"
    return sample_weights


# =============================================================================
# MODEL BUILDERS
# =============================================================================

def build_logistic_regression(
    C: float = 1.0,
    max_iter: int = 1000,
    random_state: int = 42,
) -> Pipeline:
    """
    Model A: Regularized Logistic Regression.
    Uses a Scikit-learn Pipeline with StandardScaler to ensure zero scaler leakage.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=C,
            max_iter=max_iter,
            random_state=random_state,
        ))
    ])


def build_random_forest(
    n_estimators: int = 100,
    max_depth: Optional[int] = 10,
    min_samples_leaf: int = 2,
    random_state: int = 42,
    n_jobs: int = -1,
) -> RandomForestClassifier:
    """
    Model B: Random Forest Classifier.
    Employs controlled depth and minimum leaf size to prevent tree over-specialization.
    """
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
        n_jobs=n_jobs,
    )


def build_gradient_boosting(
    max_iter: int = 100,
    max_depth: int = 6,
    min_samples_leaf: int = 5,
    random_state: int = 42,
) -> HistGradientBoostingClassifier:
    """
    Model C: Gradient Boosting Classifier.
    Uses Scikit-learn's native HistGradientBoostingClassifier (LightGBM algorithmic counterpart).
    """
    return HistGradientBoostingClassifier(
        max_iter=max_iter,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
    )


def get_default_models(random_state: int = 42) -> Dict[str, Any]:
    """Returns the dictionary of baseline models."""
    return {
        "Logistic_Regression": build_logistic_regression(random_state=random_state),
        "Random_Forest": build_random_forest(random_state=random_state),
        "Hist_Gradient_Boosting": build_gradient_boosting(random_state=random_state),
    }


# =============================================================================
# EVALUATION PROTOCOLS SPLIT GENERATORS
# =============================================================================

def get_protocol_a_splits(
    df: pd.DataFrame,
    n_splits: int = 4,
    random_state: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Protocol A: Recording-Disjoint 4-Class Evaluation.
    Uses StratifiedGroupKFold on recording_id to ensure:
    - Zero recording_id overlap between training and testing folds.
    - All 4 classes represented in each test fold (1 Normal, 3 Ball, 3 IR, 7 OR).
    - Every observation evaluated out-of-fold exactly once.
    """
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = []
    
    y = df["class_label"].values
    groups = df["recording_id"].values

    for fold, (train_idx, test_idx) in enumerate(sgkf.split(df, y, groups=groups)):
        train_recs = set(df.iloc[train_idx]["recording_id"])
        test_recs = set(df.iloc[test_idx]["recording_id"])

        # Strict isolation check
        overlap = train_recs.intersection(test_recs)
        if overlap:
            raise ValueError(f"Protocol A Fold {fold} has recording leakage: {overlap}")

        splits.append((train_idx, test_idx))

    assert len(splits) == n_splits
    return splits


def get_protocol_b_splits(
    df_fault: pd.DataFrame,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Protocol B: Specimen-Disjoint 3-Class Fault Diagnosis.
    Normal class is excluded.
    Partitions the 13 derived fault specimen groups deterministically across 3 folds:
    - Fold 0: Test on BALL_0.007, IR_0.007, OR_0.007 @ 6:00, OR_0.014 @ 6:00
    - Fold 1: Test on BALL_0.014, IR_0.014, OR_0.007 @ 3:00, OR_0.021 @ 3:00
    - Fold 2: Test on BALL_0.021, IR_0.021, OR_0.007 @ 12:00, OR_0.021 @ 6:00, OR_0.021 @ 12:00
    """
    if "Normal" in df_fault["class_label"].values:
        raise ValueError("Protocol B requires excluding the 'Normal' class.")

    splits = []
    total_assigned = 0

    for fold in range(3):
        test_specs = PROTOCOL_B_SPECIMEN_FOLDS[fold]
        test_mask = df_fault["derived_specimen_group"].isin(test_specs).values
        train_mask = ~test_mask

        train_idx = np.where(train_mask)[0]
        test_idx = np.where(test_mask)[0]

        train_specs = set(df_fault.iloc[train_idx]["derived_specimen_group"])
        test_specs_set = set(df_fault.iloc[test_idx]["derived_specimen_group"])

        # Strict isolation check
        overlap = train_specs.intersection(test_specs_set)
        if overlap:
            raise ValueError(f"Protocol B Fold {fold} has specimen group leakage: {overlap}")

        # Class presence check
        test_classes = set(df_fault.iloc[test_idx]["class_label"])
        train_classes = set(df_fault.iloc[train_idx]["class_label"])
        if len(test_classes) != 3 or len(train_classes) != 3:
            raise ValueError(f"Protocol B Fold {fold} missing classes in train/test.")

        splits.append((train_idx, test_idx))
        total_assigned += len(test_idx)

    assert total_assigned == len(df_fault), (
        f"Protocol B: Total assigned ({total_assigned}) != dataset length ({len(df_fault)})"
    )
    return splits


def get_protocol_c_splits(
    df: pd.DataFrame,
    train_loads: Tuple[int, ...] = (0, 1, 2),
    test_load: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Protocol C: Operating-Condition Holdout Benchmark.
    Trains on motor loads 0, 1, and 2 HP; tests on motor load 3 HP.
    """
    train_mask = df["motor_load_hp"].isin(train_loads).values
    test_mask = (df["motor_load_hp"] == test_load).values

    train_idx = np.where(train_mask)[0]
    test_idx = np.where(test_mask)[0]

    # Verify disjoint loads
    train_loads_set = set(df.iloc[train_idx]["motor_load_hp"])
    test_loads_set = set(df.iloc[test_idx]["motor_load_hp"])
    if test_loads_set.intersection(train_loads_set):
        raise ValueError("Protocol C: Motor loads overlap between train and test!")

    return train_idx, test_idx


# =============================================================================
# METRIC EVALUATION FUNCTIONS
# =============================================================================

def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    class_labels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Computes comprehensive multi-class evaluation metrics:
    Accuracy, Balanced Accuracy, Macro F1, Weighted F1, Per-Class Precision/Recall/F1,
    Confusion Matrix, and multi-class ROC-AUC / PR-AUC (OvR macro).
    """
    if class_labels is None:
        class_labels = sorted(list(set(y_true).union(set(y_pred))))

    acc = float(accuracy_score(y_true, y_pred))
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=class_labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=class_labels, average="weighted", zero_division=0))

    # Per-class metrics
    p_per_class = precision_score(y_true, y_pred, labels=class_labels, average=None, zero_division=0)
    r_per_class = recall_score(y_true, y_pred, labels=class_labels, average=None, zero_division=0)
    f1_per_class = f1_score(y_true, y_pred, labels=class_labels, average=None, zero_division=0)

    per_class_dict = {}
    for idx, cls_name in enumerate(class_labels):
        support_cnt = int(np.sum(y_true == cls_name))
        per_class_dict[cls_name] = {
            "precision": float(p_per_class[idx]),
            "recall": float(r_per_class[idx]),
            "f1_score": float(f1_per_class[idx]),
            "support": support_cnt,
        }

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=class_labels)
    cm_norm = confusion_matrix(y_true, y_pred, labels=class_labels, normalize="true")

    # Multi-class ROC-AUC and PR-AUC (One-vs-Rest macro)
    roc_auc_val: Optional[float] = None
    pr_auc_val: Optional[float] = None

    if y_prob is not None and len(class_labels) > 1:
        try:
            lb = LabelBinarizer()
            lb.fit(class_labels)
            y_true_bin = lb.transform(y_true)

            if len(class_labels) == 2 and y_true_bin.shape[1] == 1:
                y_true_bin = np.hstack([1 - y_true_bin, y_true_bin])

            roc_auc_val = float(roc_auc_score(y_true_bin, y_prob, average="macro", multi_class="ovr"))
            pr_auc_val = float(average_precision_score(y_true_bin, y_prob, average="macro"))
        except Exception as e:
            logger.debug(f"AUC calculation skipped: {e}")

    return {
        "accuracy": acc,
        "balanced_accuracy": bacc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "roc_auc_macro_ovr": roc_auc_val,
        "pr_auc_macro_ovr": pr_auc_val,
        "per_class_metrics": per_class_dict,
        "confusion_matrix": {
            "labels": class_labels,
            "counts": cm.tolist(),
            "normalized": cm_norm.tolist(),
        },
    }


# =============================================================================
# BENCHMARK RUNNERS
# =============================================================================

def run_cross_validation_benchmark(
    df: pd.DataFrame,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    protocol_name: str,
    class_labels: List[str],
    models: Optional[Dict[str, Any]] = None,
    use_sample_weights: bool = True,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Executes cross-validation across all provided splits and models.
    Collects fold-level metrics, pooled out-of-fold metrics, and feature importances.
    """
    if models is None:
        models = get_default_models(random_state=random_state)

    X, y, recording_ids, specimen_groups = prepare_feature_matrix(df)
    n_samples = len(y)
    n_splits = len(splits)

    protocol_results: Dict[str, Any] = {
        "protocol": protocol_name,
        "n_samples": n_samples,
        "n_splits": n_splits,
        "sample_weights_used": use_sample_weights,
        "models": {},
    }

    for model_name, model in models.items():
        logger.info(f"Running {protocol_name} | Model: {model_name} (Weighted={use_sample_weights})")
        
        oof_predictions = np.empty(n_samples, dtype=object)
        oof_probabilities = np.zeros((n_samples, len(class_labels)), dtype=np.float64)
        fold_metrics_list = []
        feature_importances_list = []

        for fold_idx, (train_idx, test_idx) in enumerate(splits):
            X_train, y_train = X[train_idx], y[train_idx]
            X_test, y_test = X[test_idx], y[test_idx]

            # Fit fold-specific weights
            train_weights = compute_fold_sample_weights(y_train, balanced=use_sample_weights)

            # Fit model
            if train_weights is not None:
                if isinstance(model, Pipeline):
                    model.fit(X_train, y_train, classifier__sample_weight=train_weights)
                else:
                    model.fit(X_train, y_train, sample_weight=train_weights)
            else:
                model.fit(X_train, y_train)

            # Predict
            preds = model.predict(X_test)
            oof_predictions[test_idx] = preds

            # Predict probabilities
            probs = None
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X_test)
                # Map probabilities to class_labels order if needed
                model_classes = list(getattr(model, "classes_", getattr(model, "named_steps", {}).get("classifier", {}).classes_ if isinstance(model, Pipeline) else []))
                if model_classes and model_classes == class_labels:
                    oof_probabilities[test_idx] = probs
                elif model_classes:
                    # Align columns
                    for c_idx, cls_label in enumerate(class_labels):
                        if cls_label in model_classes:
                            m_idx = list(model_classes).index(cls_label)
                            oof_probabilities[test_idx, c_idx] = probs[:, m_idx]

            # Fold metrics
            fold_metrics = compute_classification_metrics(
                y_true=y_test,
                y_pred=preds,
                y_prob=probs,
                class_labels=class_labels,
            )
            fold_metrics_list.append(fold_metrics)

            # Feature importance extraction
            if hasattr(model, "feature_importances_"):
                feature_importances_list.append(model.feature_importances_)
            elif isinstance(model, Pipeline) and hasattr(model.named_steps.get("classifier"), "coef_"):
                clf = model.named_steps["classifier"]
                coef_mag = np.mean(np.abs(clf.coef_), axis=0)
                feature_importances_list.append(coef_mag)

        # Aggregate fold metrics
        accs = [m["accuracy"] for m in fold_metrics_list]
        baccs = [m["balanced_accuracy"] for m in fold_metrics_list]
        f1s = [m["macro_f1"] for m in fold_metrics_list]
        wf1s = [m["weighted_f1"] for m in fold_metrics_list]

        # Pooled Out-Of-Fold metrics
        has_full_probs = not np.all(oof_probabilities == 0.0)
        pooled_metrics = compute_classification_metrics(
            y_true=y,
            y_pred=oof_predictions,
            y_prob=oof_probabilities if has_full_probs else None,
            class_labels=class_labels,
        )

        # Average feature importance
        avg_importances = None
        if feature_importances_list:
            mean_imp = np.mean(feature_importances_list, axis=0)
            avg_importances = {
                feat: float(score) for feat, score in zip(CWRU_FEATURE_WHITELIST, mean_imp)
            }

        protocol_results["models"][model_name] = {
            "fold_summary": {
                "accuracy_mean": float(np.mean(accs)),
                "accuracy_std": float(np.std(accs)),
                "balanced_accuracy_mean": float(np.mean(baccs)),
                "balanced_accuracy_std": float(np.std(baccs)),
                "macro_f1_mean": float(np.mean(f1s)),
                "macro_f1_std": float(np.std(f1s)),
                "weighted_f1_mean": float(np.mean(wf1s)),
                "weighted_f1_std": float(np.std(wf1s)),
                "fold_accuracies": [float(x) for x in accs],
                "fold_balanced_accuracies": [float(x) for x in baccs],
                "fold_macro_f1s": [float(x) for x in f1s],
            },
            "pooled_oof_metrics": pooled_metrics,
            "feature_importances": avg_importances,
            "out_of_fold_predictions": {
                "y_true": y.tolist(),
                "y_pred": oof_predictions.tolist(),
            },
        }

    return protocol_results


def run_protocol_c_holdout_benchmark(
    df: pd.DataFrame,
    class_labels: List[str] = FOUR_CLASS_LABELS,
    models: Optional[Dict[str, Any]] = None,
    use_sample_weights: bool = True,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Executes Protocol C: Operating-Condition Holdout Benchmark.
    Trains on motor loads 0, 1, 2 HP (1,203-1,218 windows) and tests on 3 HP (406 windows).
    """
    if models is None:
        models = get_default_models(random_state=random_state)

    train_idx, test_idx = get_protocol_c_splits(df, train_loads=(0, 1, 2), test_load=3)
    X, y, _, _ = prepare_feature_matrix(df)

    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    train_weights = compute_fold_sample_weights(y_train, balanced=use_sample_weights)

    results: Dict[str, Any] = {
        "protocol": "Protocol_C_Operating_Condition_Holdout",
        "train_loads_hp": [0, 1, 2],
        "test_load_hp": 3,
        "n_train_samples": len(train_idx),
        "n_test_samples": len(test_idx),
        "sample_weights_used": use_sample_weights,
        "models": {},
    }

    for model_name, model in models.items():
        logger.info(f"Running Protocol C | Model: {model_name} (Weighted={use_sample_weights})")
        if train_weights is not None:
            if isinstance(model, Pipeline):
                model.fit(X_train, y_train, classifier__sample_weight=train_weights)
            else:
                model.fit(X_train, y_train, sample_weight=train_weights)
        else:
            model.fit(X_train, y_train)

        preds = model.predict(X_test)
        probs = None
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_test)

        test_metrics = compute_classification_metrics(
            y_true=y_test,
            y_pred=preds,
            y_prob=probs,
            class_labels=class_labels,
        )

        results["models"][model_name] = {
            "test_holdout_metrics": test_metrics,
            "predictions": {
                "y_true": y_test.tolist(),
                "y_pred": preds.tolist(),
            },
        }

    return results


# =============================================================================
# MASTER BENCHMARK ORCHESTRATOR
# =============================================================================

def run_cwru_master_benchmark(
    feature_csv_path: Optional[Union[str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    models_dir: Optional[Union[str, Path]] = None,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Executes the complete Stage 3B.3 benchmark suite across Protocols A, B, and C.
    Evaluates both unweighted and fold-specific balanced class training.
    Serializes baseline model artifacts and writes the full experiment manifest.
    """
    start_time = datetime.now(timezone.utc)

    if output_dir is None:
        output_dir = Path("outputs/cwru")
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if models_dir is None:
        models_dir = Path("models/cwru")
    else:
        models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load data
    logger.info("Loading CWRU feature dataset...")
    df = load_cwru_feature_dataset(feature_csv_path)
    logger.info(f"Loaded {len(df)} window observations with {len(df.columns)} columns.")

    # 2. Protocol A: Recording-Disjoint 4-Class
    logger.info("=== EXECUTING PROTOCOL A (RECORDING-DISJOINT 4-CLASS) ===")
    splits_a = get_protocol_a_splits(df, n_splits=4, random_state=random_state)
    
    # Unweighted
    res_a_unweighted = run_cross_validation_benchmark(
        df=df,
        splits=splits_a,
        protocol_name="Protocol_A_Recording_Disjoint_4Class_Unweighted",
        class_labels=FOUR_CLASS_LABELS,
        use_sample_weights=False,
        random_state=random_state,
    )
    # Weighted
    res_a_weighted = run_cross_validation_benchmark(
        df=df,
        splits=splits_a,
        protocol_name="Protocol_A_Recording_Disjoint_4Class_BalancedWeights",
        class_labels=FOUR_CLASS_LABELS,
        use_sample_weights=True,
        random_state=random_state,
    )

    # 3. Protocol B: Specimen-Disjoint 3-Class Fault Diagnosis
    logger.info("=== EXECUTING PROTOCOL B (SPECIMEN-DISJOINT 3-CLASS FAULT) ===")
    df_fault = df[df["class_label"] != "Normal"].copy().reset_index(drop=True)
    splits_b = get_protocol_b_splits(df_fault)

    # Unweighted
    res_b_unweighted = run_cross_validation_benchmark(
        df=df_fault,
        splits=splits_b,
        protocol_name="Protocol_B_Specimen_Disjoint_3Class_Unweighted",
        class_labels=THREE_CLASS_FAULT_LABELS,
        use_sample_weights=False,
        random_state=random_state,
    )
    # Weighted
    res_b_weighted = run_cross_validation_benchmark(
        df=df_fault,
        splits=splits_b,
        protocol_name="Protocol_B_Specimen_Disjoint_3Class_BalancedWeights",
        class_labels=THREE_CLASS_FAULT_LABELS,
        use_sample_weights=True,
        random_state=random_state,
    )

    # 4. Protocol C: Operating-Condition Holdout
    logger.info("=== EXECUTING PROTOCOL C (OPERATING-CONDITION HOLDOUT) ===")
    res_c_unweighted = run_protocol_c_holdout_benchmark(
        df=df,
        class_labels=FOUR_CLASS_LABELS,
        use_sample_weights=False,
        random_state=random_state,
    )
    res_c_weighted = run_protocol_c_holdout_benchmark(
        df=df,
        class_labels=FOUR_CLASS_LABELS,
        use_sample_weights=True,
        random_state=random_state,
    )

    # 5. Fit & Serialize Baseline Production Artifacts on Full Dataset
    logger.info("Training and serializing full baseline artifacts...")
    X_full, y_full, _, _ = prepare_feature_matrix(df)
    full_weights = compute_fold_sample_weights(y_full, balanced=True)

    artifact_records = {}
    default_models = get_default_models(random_state=random_state)

    for m_name, model in default_models.items():
        if isinstance(model, Pipeline):
            model.fit(X_full, y_full, classifier__sample_weight=full_weights)
        else:
            model.fit(X_full, y_full, sample_weight=full_weights)

        artifact_path = models_dir / f"cwru_{m_name.lower()}_baseline.joblib"
        joblib.dump(model, artifact_path)

        with open(artifact_path, "rb") as f:
            chk = hashlib.sha256(f.read()).hexdigest()

        artifact_records[m_name] = {
            "artifact_path": str(artifact_path),
            "sha256_checksum": chk,
            "feature_schema_id": FEATURE_SCHEMA_ID,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "preprocessing_version": PREPROCESSING_VERSION,
            "features": CWRU_FEATURE_WHITELIST,
            "target_classes": FOUR_CLASS_LABELS,
        }

    # 6. Save Out-Of-Fold Predictions to CSV
    oof_df = df[["recording_id", "window_index", "class_label", "derived_specimen_group", "motor_load_hp"]].copy()
    oof_df["rf_oof_pred_prot_a_weighted"] = res_a_weighted["models"]["Random_Forest"]["out_of_fold_predictions"]["y_pred"]
    oof_df["lr_oof_pred_prot_a_weighted"] = res_a_weighted["models"]["Logistic_Regression"]["out_of_fold_predictions"]["y_pred"]
    oof_df["hgb_oof_pred_prot_a_weighted"] = res_a_weighted["models"]["Hist_Gradient_Boosting"]["out_of_fold_predictions"]["y_pred"]
    
    oof_csv_path = output_dir / "cwru_protocol_a_oof_predictions.csv"
    oof_df.to_csv(oof_csv_path, index=False)

    end_time = datetime.now(timezone.utc)
    runtime_sec = (end_time - start_time).total_seconds()

    # 7. Compile Master Experiment Manifest
    manifest = {
        "benchmark_milestone": "Stage 3B.3 — CWRU Baseline Model Training and Benchmarking",
        "generated_at": end_time.isoformat(),
        "runtime_seconds": runtime_sec,
        "feature_schema_id": FEATURE_SCHEMA_ID,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_whitelist": CWRU_FEATURE_WHITELIST,
        "dataset_statistics": {
            "total_windows": len(df),
            "total_recordings": int(df["recording_id"].nunique()),
            "total_specimen_groups": int(df["derived_specimen_group"].nunique()),
            "class_distribution": df["class_label"].value_counts().to_dict(),
        },
        "serialized_artifacts": artifact_records,
        "benchmarks": {
            "protocol_a": {
                "unweighted": res_a_unweighted,
                "balanced_weights": res_a_weighted,
            },
            "protocol_b": {
                "unweighted": res_b_unweighted,
                "balanced_weights": res_b_weighted,
            },
            "protocol_c": {
                "unweighted": res_c_unweighted,
                "balanced_weights": res_c_weighted,
            },
        },
    }

    manifest_path = output_dir / "cwru_benchmark_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    logger.info(f"Master benchmark manifest successfully saved to: {manifest_path}")
    return manifest


if __name__ == "__main__":
    run_cwru_master_benchmark()
