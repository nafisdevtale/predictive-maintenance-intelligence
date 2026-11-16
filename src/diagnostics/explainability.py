"""
Explainable AI Engine for Predictive Maintenance (Stage 4B).
Provides exact Saabas decision-tree path probability decomposition (treeinterpreter method)
for AI4I and CWRU tree-ensemble classifiers, and baseline deviation ranking for anomaly detection.

Scientific Formulation:
Satisfies exact local additive accuracy: Base_Value + sum(Attributions) = Predict_Proba(Class).
Note: This evaluates path marginal contributions along the decision trajectory (Saabas formulation);
it does not evaluate permutation-averaged conditional expectation Shapley values (Lundberg's TreeSHAP).
"""

from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd

from src.diagnostics.models import ModelExplanationResult
from src.models.predictor import get_predictor
from src.inference.loader import get_artifact_loader
from src.registry.model_registry import get_model_registry


def explain_ai4i_prediction(input_data: Dict[str, Any]) -> ModelExplanationResult:
    """
    Decomposes the AI4I Random Forest machine failure prediction into exact
    additive feature attributions using tree-path probability decomposition.
    """
    predictor = get_predictor()
    pipeline = predictor.pipeline
    classifier = pipeline.named_steps["classifier"]
    preprocessor = pipeline.named_steps["preprocessor"]

    df = pd.DataFrame([input_data])
    X_tr = preprocessor.transform(df)
    feature_names = list(preprocessor.get_feature_names_out())

    # Decompose decision paths across all estimators
    n_features = X_tr.shape[1]
    contributions = np.zeros(n_features, dtype=np.float64)
    base_val = 0.0

    for tree_est in classifier.estimators_:
        tree = tree_est.tree_
        # Normalize node counts to class probabilities
        node_probs = tree.value[:, 0, :] / tree.value[:, 0, :].sum(axis=1, keepdims=True)
        prob_failure = node_probs[:, 1]  # Class 1 is machine failure
        base_val += prob_failure[0]

        node = 0
        while tree.children_left[node] != tree.children_right[node]:  # non-leaf
            feat = tree.feature[node]
            thresh = tree.threshold[node]
            if X_tr[0, feat] <= thresh:
                next_node = tree.children_left[node]
            else:
                next_node = tree.children_right[node]
            contributions[feat] += (prob_failure[next_node] - prob_failure[node])
            node = next_node

    n_trees = len(classifier.estimators_)
    base_val /= n_trees
    contributions /= n_trees

    # Group one-hot encoded categories back to original features if desired, or keep clear
    # Map to attribution list sorted by absolute impact
    attr_list = []
    for f_name, c_val in zip(feature_names, contributions):
        attr_list.append({
            "feature_name": f_name,
            "attribution_value": round(float(c_val), 4),
            "effect": "INCREASES_RISK" if c_val > 0 else "REDUCES_RISK",
            "abs_impact": abs(float(c_val)),
        })
    attr_list.sort(key=lambda a: a["abs_impact"], reverse=True)

    pred_prob = float(classifier.predict_proba(X_tr)[0, 1])
    top_driver = attr_list[0]["feature_name"] if attr_list else "None"

    return ModelExplanationResult(
        model_id="ai4i_machine_failure_rf_production",
        model_track="ai4i_machine_failure",
        target_class_or_output="Failure Probability (Class 1)",
        base_value=round(base_val, 4),
        feature_attributions=attr_list,
        summary=(
            f"Model failure risk is {pred_prob * 100:.1f}%. "
            f"Primary factor influencing risk: '{top_driver}' ({attr_list[0]['attribution_value']:+.4f})."
        ),
        disclaimer=(
            "Feature attributions explain tree-ensemble model decision boundaries; "
            "they do not establish physical causality or true defect mechanisms."
        ),
    )


def explain_cwru_prediction(
    features_dict: Dict[str, float],
    model_id: str = "cwru_bearing_fault_4class_rf_v1",
) -> ModelExplanationResult:
    """
    Decomposes CWRU bearing fault Random Forest prediction across the 16 canonical features.
    Explicitly tags research status and uncalibrated probabilities.
    """
    model_reg = get_model_registry()
    model_record = model_reg.get_model(model_id)

    loader = get_artifact_loader()
    pipeline = loader.load_artifact(
        relative_path=model_record.artifact_location,
        expected_sha256=model_record.artifact_checksum,
    )

    from src.registry.schema_registry import get_schema_registry
    schema_reg = get_schema_registry()
    cwru_schema = schema_reg.get_schema("cwru_time_freq_16feat_v1")

    # Order features
    row = [float(features_dict[k]) for k in cwru_schema.feature_order]
    X = np.array([row], dtype=np.float64)

    rf = pipeline
    classes = list(rf.classes_)
    probs = rf.predict_proba(X)[0]
    predicted_class_idx = int(np.argmax(probs))
    predicted_class = classes[predicted_class_idx]

    # Decompose for predicted class
    n_features = len(cwru_schema.feature_order)
    contributions = np.zeros(n_features, dtype=np.float64)
    base_val = 0.0

    for tree_est in rf.estimators_:
        tree = tree_est.tree_
        node_probs = tree.value[:, 0, :] / tree.value[:, 0, :].sum(axis=1, keepdims=True)
        prob_target = node_probs[:, predicted_class_idx]
        base_val += prob_target[0]

        node = 0
        while tree.children_left[node] != tree.children_right[node]:
            feat = tree.feature[node]
            thresh = tree.threshold[node]
            if X[0, feat] <= thresh:
                next_node = tree.children_left[node]
            else:
                next_node = tree.children_right[node]
            contributions[feat] += (prob_target[next_node] - prob_target[node])
            node = next_node

    n_trees = len(rf.estimators_)
    base_val /= n_trees
    contributions /= n_trees

    attr_list = []
    for f_name, c_val in zip(cwru_schema.feature_order, contributions):
        attr_list.append({
            "feature_name": f_name,
            "attribution_value": round(float(c_val), 4),
            "effect": "SUPPORTS_CLASS" if c_val > 0 else "OPPOSES_CLASS",
            "abs_impact": abs(float(c_val)),
        })
    attr_list.sort(key=lambda a: a["abs_impact"], reverse=True)

    return ModelExplanationResult(
        model_id=model_id,
        model_track="cwru_bearing_fault",
        target_class_or_output=f"Class Probability for '{predicted_class}'",
        base_value=round(base_val, 4),
        feature_attributions=attr_list,
        summary=(
            f"Predicted diagnostic class is '{predicted_class}' with raw score {probs[predicted_class_idx] * 100:.1f}%. "
            f"Top contributing feature: '{attr_list[0]['feature_name']}' ({attr_list[0]['attribution_value']:+.4f})."
        ),
        disclaimer=(
            "RESEARCH BENCHMARK ONLY. Uncalibrated probabilities. "
            "Feature attributions explain tree splits and do not represent validated physical failure mechanics."
        ),
    )
