"""
Intelligent Anomaly Detection Engine (Stage 4B).
Combines healthy baseline statistics, rolling robust z-scores (median/MAD),
and Isolation Forest to identify operational machinery degradation.

Scientific Provenance & Disclosures:
- Healthy Baseline: 'CENTRIFUGAL_PUMP_BASELINE_SYNTHETIC_V1' (300 synthetic samples generated
  from Gaussian distributions calibrated to nominal centrifugal pump vibration).
- Score Meaning: Anomaly score in [0.0, 1.0] represents an engineered deviation metric;
  it is NOT an empirical failure probability.
- Thresholds: NORMAL (<0.40), LOW (0.40-0.60), MODERATE (0.60-0.75), HIGH (0.75-0.90),
  and CRITICAL (>=0.90) are engineering-configured development heuristics.
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from sklearn.ensemble import IsolationForest

from src.diagnostics.models import AnomalyLevel, AnomalyResult
from src.telemetry.models import OperationalFeatureRecord


# Key numerical features used for multi-variate anomaly detection
ANOMALY_FEATURE_NAMES = [
    "rms_g",
    "peak_abs_g",
    "peak_to_peak_g",
    "crest_factor",
    "shape_factor",
    "impulse_factor",
    "pearson_kurtosis",
    "dominant_frequency_hz",
    "spectral_centroid_hz",
    "spectral_spread_hz",
]


class AnomalyDetector:
    """
    Multi-algorithm operational anomaly detector.
    Uses rolling baseline statistics and Isolation Forest to detect anomalous machinery vibration.
    """

    def __init__(self, contamination: float = 0.05, seed: int = 42) -> None:
        self.model_id = "operational_isolation_forest_v1"
        self.model_version = "1.0.0"
        self.contamination = contamination
        self.seed = seed

        self.baseline_stats: Dict[str, Dict[str, float]] = {}
        self.isolation_forest: Optional[IsolationForest] = None
        self.is_trained = False

        # Thresholds on normalized anomaly score [0.0, 1.0]
        self.threshold_low = 0.40
        self.threshold_moderate = 0.60
        self.threshold_high = 0.75
        self.threshold_critical = 0.90

        # Pre-seed default healthy baseline statistics (from typical centrifugal pump baseline)
        self._initialize_default_baseline()

    def _initialize_default_baseline(self) -> None:
        """Initializes default healthy baseline references for industrial machinery."""
        default_baseline = {
            "rms_g": {"mean": 0.08, "std": 0.015, "median": 0.078, "mad": 0.010},
            "peak_abs_g": {"mean": 0.28, "std": 0.050, "median": 0.270, "mad": 0.035},
            "peak_to_peak_g": {"mean": 0.54, "std": 0.090, "median": 0.520, "mad": 0.060},
            "crest_factor": {"mean": 3.40, "std": 0.450, "median": 3.350, "mad": 0.300},
            "shape_factor": {"mean": 1.28, "std": 0.040, "median": 1.275, "mad": 0.025},
            "impulse_factor": {"mean": 4.40, "std": 0.600, "median": 4.300, "mad": 0.400},
            "pearson_kurtosis": {"mean": 3.10, "std": 0.350, "median": 3.050, "mad": 0.220},
            "dominant_frequency_hz": {"mean": 29.5, "std": 1.500, "median": 29.50, "mad": 1.000},
            "spectral_centroid_hz": {"mean": 450.0, "std": 60.0, "median": 440.0, "mad": 40.00},
            "spectral_spread_hz": {"mean": 320.0, "std": 45.0, "median": 315.0, "mad": 30.00},
        }
        self.baseline_stats = default_baseline

        # Fit Isolation Forest on synthetic healthy baseline samples
        rng = np.random.RandomState(self.seed)
        X_healthy = []
        for _ in range(300):
            row = [
                float(rng.normal(default_baseline[k]["mean"], default_baseline[k]["std"]))
                for k in ANOMALY_FEATURE_NAMES
            ]
            X_healthy.append(row)
        X_arr = np.array(X_healthy)

        # Enforce bounds on synthetic baseline
        X_arr[:, ANOMALY_FEATURE_NAMES.index("rms_g")] = np.maximum(0.01, X_arr[:, ANOMALY_FEATURE_NAMES.index("rms_g")])
        X_arr[:, ANOMALY_FEATURE_NAMES.index("crest_factor")] = np.maximum(1.0, X_arr[:, ANOMALY_FEATURE_NAMES.index("crest_factor")])
        X_arr[:, ANOMALY_FEATURE_NAMES.index("shape_factor")] = np.maximum(1.0, X_arr[:, ANOMALY_FEATURE_NAMES.index("shape_factor")])
        X_arr[:, ANOMALY_FEATURE_NAMES.index("impulse_factor")] = np.maximum(1.0, X_arr[:, ANOMALY_FEATURE_NAMES.index("impulse_factor")])
        X_arr[:, ANOMALY_FEATURE_NAMES.index("pearson_kurtosis")] = np.maximum(1.0, X_arr[:, ANOMALY_FEATURE_NAMES.index("pearson_kurtosis")])

        self.isolation_forest = IsolationForest(
            contamination=self.contamination,
            random_state=self.seed,
            n_estimators=100,
        )
        self.isolation_forest.fit(X_arr)
        self.is_trained = True

    def evaluate_features(self, feat: OperationalFeatureRecord) -> AnomalyResult:
        """
        Evaluates an operational feature record against baseline statistics and Isolation Forest.
        Returns standardized AnomalyResult with ranked feature contributions.
        """
        feat_dict = feat.model_dump()
        vector = [float(feat_dict.get(k, 0.0)) for k in ANOMALY_FEATURE_NAMES]
        X = np.array([vector])

        # 1. Compute robust z-scores against healthy baseline
        contributions: List[Dict[str, Any]] = []
        z_scores: List[float] = []

        for k in ANOMALY_FEATURE_NAMES:
            val = float(feat_dict.get(k, 0.0))
            b_info = self.baseline_stats.get(k, {"mean": 0.0, "std": 1.0, "median": 0.0, "mad": 1.0})
            med = b_info["median"]
            mad = max(1e-6, b_info["mad"])

            # Robust z-score via MAD: 0.6745 * (val - med) / MAD
            z = abs(0.6745 * (val - med) / mad)
            z_scores.append(z)

            contributions.append({
                "feature_name": k,
                "current_value": round(val, 4),
                "baseline_median": round(med, 4),
                "z_score": round(z, 2),
                "direction": "HIGH" if val > med else "LOW",
            })

        # Sort contributions descending by z_score
        contributions.sort(key=lambda c: c["z_score"], reverse=True)

        # 2. Isolation Forest score
        # decision_function returns negative for anomalies, positive for normal
        raw_if_score = float(self.isolation_forest.decision_function(X)[0])
        # Map decision function to [0.0, 1.0] where 1.0 is extreme anomaly
        # Typically decision_function is in [-0.5, 0.5]
        normalized_if_score = float(np.clip(1.0 - (raw_if_score + 0.35) / 0.70, 0.0, 1.0))

        # 3. Composite Anomaly Score: weighted combination of Isolation Forest and top z-scores
        max_z = contributions[0]["z_score"] if contributions else 0.0
        z_component = float(np.clip(max_z / 6.0, 0.0, 1.0))  # 6-sigma maps to 1.0
        composite_score = round(0.55 * normalized_if_score + 0.45 * z_component, 4)

        # 4. Determine Anomaly Level
        if composite_score >= self.threshold_critical:
            level = AnomalyLevel.CRITICAL
        elif composite_score >= self.threshold_high:
            level = AnomalyLevel.HIGH
        elif composite_score >= self.threshold_moderate:
            level = AnomalyLevel.MODERATE
        elif composite_score >= self.threshold_low:
            level = AnomalyLevel.LOW
        else:
            level = AnomalyLevel.NORMAL

        # 5. Build Explanation
        top_devs = [f"{c['feature_name']} ({c['z_score']}σ {c['direction']})" for c in contributions[:3] if c["z_score"] > 2.0]
        if top_devs:
            explanation = (
                f"Elevated deviation detected in: {', '.join(top_devs)}. "
                f"Isolation Forest anomaly metric: {normalized_if_score:.2f}."
            )
        else:
            explanation = "Machinery telemetry features conform to healthy operational baseline parameters."

        return AnomalyResult(
            asset_id=feat.asset_id,
            sensor_id=feat.sensor_id,
            window_id=feat.window_id,
            model_id=self.model_id,
            model_version=self.model_version,
            anomaly_score=composite_score,
            anomaly_level=level,
            contributing_features=contributions[:5],
            explanation=explanation,
            data_quality_status="GOOD",
        )
