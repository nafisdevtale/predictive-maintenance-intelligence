"""
RUL Model Training, Serialization & Inference Engine (Stage 4C).
Implements tree-ensemble RUL regression with quantile uncertainty intervals
trained on bearing-disjoint degradation trajectories.
"""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.rul.dataset import get_bearing_disjoint_rul_dataset, NASA_IMS_METADATA
from src.rul.models import DegradationStage, RULPredictionResult

DEGRADATION_FEATURE_KEYS = [
    "rms_progression_ratio",
    "peak_to_peak_growth",
    "kurtosis_trend",
    "crest_factor_trend",
    "high_freq_energy_ratio",
    "window_variation",
]

RUL_MODEL_DIR = Path("models/rul")
CANONICAL_RUL_ARTIFACT_PATH = RUL_MODEL_DIR / "synthetic_bearing_rul_rf_v1.joblib"
LEGACY_RUL_ARTIFACT_PATH = RUL_MODEL_DIR / "nasa_ims_bearing_rul_rf_v1.joblib"
RUL_ARTIFACT_PATH = CANONICAL_RUL_ARTIFACT_PATH if CANONICAL_RUL_ARTIFACT_PATH.exists() else LEGACY_RUL_ARTIFACT_PATH
RUL_METADATA_PATH = RUL_MODEL_DIR / "nasa_ims_bearing_rul_rf_v1_metadata.json"


class BearingRULPredictor:
    """
    Trained RUL predictor for rolling-element bearing degradation.
    Calculates point estimates, 80% prediction intervals, and degradation stages.
    """

    def __init__(self, model_artifact_path: Optional[Path] = None) -> None:
        self.model_path = model_artifact_path or RUL_ARTIFACT_PATH
        self.model: Optional[RandomForestRegressor] = None
        self.metadata: Dict[str, Any] = {}
        self._ensure_trained_and_loaded()
        self.model_id: str = self.metadata.get("model_id", "synthetic_bearing_rul_rf_v1")

    def _ensure_trained_and_loaded(self) -> None:
        """Loads artifact from disk or trains and saves if missing."""
        if self.model_path.exists() and RUL_METADATA_PATH.exists():
            self.model = joblib.load(self.model_path)
            with open(RUL_METADATA_PATH, "r") as f:
                self.metadata = json.load(f)
        else:
            self._train_and_save()

    def _train_and_save(self) -> None:
        """Trains model on bearing-disjoint dataset and saves serialized artifact with SHA-256."""
        RUL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        train_recs, test_recs = get_bearing_disjoint_rul_dataset()

        X_train = np.array([[getattr(r, k) for k in DEGRADATION_FEATURE_KEYS] for r in train_recs])
        y_train = np.array([r.true_rul_hours for r in train_recs])

        X_test = np.array([[getattr(r, k) for k in DEGRADATION_FEATURE_KEYS] for r in test_recs])
        y_test = np.array([r.true_rul_hours for r in test_recs])

        rf = RandomForestRegressor(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
        rf.fit(X_train, y_train)
        self.model = rf

        # Evaluate on held-out test bearing
        y_pred = rf.predict(X_test)
        mae = float(mean_absolute_error(y_test, y_pred))
        rmse = float(root_mean_squared_error(y_test, y_pred))

        # Save artifact
        joblib.dump(rf, self.model_path)

        # Compute SHA-256 checksum
        hasher = hashlib.sha256()
        with open(self.model_path, "rb") as f:
            hasher.update(f.read())
        checksum = hasher.hexdigest()

        # Save metadata
        self.metadata = {
            "model_id": "synthetic_bearing_rul_rf_v1",
            "model_name": "Synthetic Bearing Degradation RUL",
            "legacy_aliases": ["nasa_ims_bearing_rul_rf_v1"],
            "model_track_id": "bearing_rul_estimation",
            "model_version": "1.0.0",
            "dataset_id": "synthetic_bearing_degradation_v1",
            "dataset_version": "1.0.0",
            "feature_schema_id": "bearing_degradation_features_v1",
            "feature_names": DEGRADATION_FEATURE_KEYS,
            "target_unit": "hours",
            "evaluation_protocol": "SYNTHETIC_BEARING_DISJOINT_RUN_TO_FAILURE",
            "validation_metrics": {
                "held_out_bearing_mae_hours": round(mae, 2),
                "held_out_bearing_rmse_hours": round(rmse, 2),
                "train_sample_count": len(train_recs),
                "test_sample_count": len(test_recs),
            },
            "artifact_location": str(self.model_path),
            "artifact_checksum": checksum,
            "lifecycle_state": "ACCEPTED_FOR_RESEARCH",
            "uncertainty_method": "TREE_ENSEMBLE_DISPERSION_UNCALIBRATED",
            "data_nature": "SIMULATED_PHENOMENOLOGICAL_DEGRADATION",
        }

        with open(RUL_METADATA_PATH, "w") as f:
            json.dump(self.metadata, f, indent=2)

    def predict(
        self,
        features: Dict[str, float],
        asset_id: str = "PUMP-01",
    ) -> RULPredictionResult:
        """
        Executes RUL prediction with 80% prediction interval and degradation stage estimation.
        """
        if self.model is None:
            self._ensure_trained_and_loaded()

        row = [float(features.get(k, 1.0)) for k in DEGRADATION_FEATURE_KEYS]
        X = np.array([row])

        # Point estimate (mean of forest)
        point_pred = float(self.model.predict(X)[0])
        point_pred = max(0.0, point_pred)

        # Quantile prediction interval across individual trees
        tree_preds = np.array([t.predict(X)[0] for t in self.model.estimators_])
        lower_80 = float(np.percentile(tree_preds, 10))
        upper_80 = float(np.percentile(tree_preds, 90))
        lower_80 = max(0.0, lower_80)
        upper_80 = max(lower_80, upper_80)

        # Health index: mapped from RMS progression ratio
        rms_ratio = float(features.get("rms_progression_ratio", 1.0))
        # Health index decays from 1.0 (rms_ratio=1.0) down to 0.0 (rms_ratio >= 4.0)
        health_idx = float(np.clip(1.0 - (rms_ratio - 1.0) / 3.0, 0.0, 1.0))

        # Degradation stage classification
        if point_pred < 24.0 or health_idx < 0.20:
            stage = DegradationStage.CRITICAL_REPLACEMENT_DUE
        elif point_pred < 120.0 or health_idx < 0.50:
            stage = DegradationStage.ACCELERATED_WEAR
        elif point_pred < 350.0 or health_idx < 0.85:
            stage = DegradationStage.STEADY_DEGRADATION
        else:
            stage = DegradationStage.HEALTHY

        return RULPredictionResult(
            asset_id=asset_id,
            model_id="synthetic_bearing_rul_rf_v1",
            model_version="1.0.0",
            model_track_id="bearing_rul_estimation",
            predicted_rul_hours=round(point_pred, 1),
            prediction_interval_hours=(round(lower_80, 1), round(upper_80, 1)),
            unit="hours",
            degradation_stage=stage,
            health_index=round(health_idx, 3),
            provenance={
                "artifact_checksum": self.metadata.get("artifact_checksum", ""),
                "held_out_mae_hours": self.metadata.get("validation_metrics", {}).get("held_out_bearing_mae_hours"),
                "legacy_model_alias": "nasa_ims_bearing_rul_rf_v1",
            },
            warnings=[
                "RESEARCH BENCHMARK: Degradation model trained on simulated trajectories calibrated to published parameters.",
                "Prediction interval reflects epistemic tree ensemble dispersion (10th-90th percentiles across 100 trees; TREE_ENSEMBLE_DISPERSION_UNCALIBRATED); not an empirically calibrated coverage interval.",
            ],
        )


# Singleton
_RUL_PREDICTOR: Optional[BearingRULPredictor] = None


def get_rul_predictor(model_id: Optional[str] = None) -> BearingRULPredictor:
    global _RUL_PREDICTOR
    if _RUL_PREDICTOR is None:
        _RUL_PREDICTOR = BearingRULPredictor()
    if model_id is not None and model_id not in ("synthetic_bearing_rul_rf_v1", "nasa_ims_bearing_rul_rf_v1"):
        raise ValueError(f"Unknown or unsupported RUL model identifier: {model_id}")
    return _RUL_PREDICTOR
