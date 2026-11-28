"""
Diagnostic Intelligence Service Orchestrator (Stage 4B).
Integrates real-time anomaly evaluation, alert management, historical condition trends,
and model explainability.
"""

from typing import Any, Dict, List, Optional, Tuple
from collections import defaultdict
from datetime import datetime, timezone

from src.diagnostics.models import (
    AnomalyResult,
    AnomalyLevel,
    AlertRecord,
    AlertStatus,
    DiagnosticSummary,
    ModelExplanationResult,
)
from src.diagnostics.anomaly import AnomalyDetector
from src.diagnostics.alerts import AlertManager
from src.diagnostics.explainability import explain_ai4i_prediction, explain_cwru_prediction
from src.telemetry.models import OperationalFeatureRecord


class DiagnosticService:
    """
    Coordinates anomaly detection, alert lifecycle, and explainability.
    """

    def __init__(self) -> None:
        self.anomaly_detector = AnomalyDetector()
        self.alert_manager = AlertManager(persistence_threshold=3)

        # Asset condition history (capped)
        self.asset_anomalies: Dict[str, List[AnomalyResult]] = defaultdict(list)
        self.max_history = 300

    def evaluate_operational_features(self, feat: OperationalFeatureRecord) -> Tuple[AnomalyResult, Optional[AlertRecord]]:
        """
        Evaluates a newly extracted operational feature record for anomalies,
        updates alert hysteresis, and records historical results.
        """
        anomaly = self.anomaly_detector.evaluate_features(feat)
        alert = self.alert_manager.process_anomaly(anomaly)

        self.asset_anomalies[feat.asset_id].append(anomaly)
        if len(self.asset_anomalies[feat.asset_id]) > self.max_history:
            self.asset_anomalies[feat.asset_id] = self.asset_anomalies[feat.asset_id][-self.max_history:]

        try:
            from src.storage.db import AnomalyRepository
            anom_repo = AnomalyRepository()
            anom_repo.record(
                anomaly_id=anomaly.anomaly_id,
                asset_id=anomaly.asset_id,
                sensor_id=anomaly.sensor_id,
                window_id=anomaly.window_id,
                timestamp=anomaly.detected_at,
                anomaly_score=anomaly.anomaly_score,
                anomaly_level=anomaly.anomaly_level.value,
                contributing_features=anomaly.contributing_features,
            )
        except Exception:
            pass

        return anomaly, alert

    def get_asset_diagnostic_summary(self, asset_id: str) -> DiagnosticSummary:
        """
        Returns a comprehensive diagnostic status including latest anomaly score,
        active alerts, and top feature deviations.
        """
        from src.telemetry.service import get_telemetry_service
        telemetry_svc = get_telemetry_service()

        asset = telemetry_svc.get_asset(asset_id)
        status_str = asset.operating_status.value if asset else "UNKNOWN"

        recent_anomalies = self.asset_anomalies.get(asset_id, [])
        latest_anom = recent_anomalies[-1] if recent_anomalies else None

        current_score = latest_anom.anomaly_score if latest_anom else 0.0
        current_level = latest_anom.anomaly_level if latest_anom else AnomalyLevel.NORMAL
        deviations = latest_anom.contributing_features if latest_anom else []

        active_alerts = self.alert_manager.list_alerts(asset_id=asset_id, status_filter=None)
        unresolved_alerts = [
            a for a in active_alerts
            if a.status in (AlertStatus.CREATED, AlertStatus.ACKNOWLEDGED, AlertStatus.INVESTIGATING)
        ]

        latest_telemetry = telemetry_svc.get_latest_asset_telemetry(asset_id) if asset else {}

        return DiagnosticSummary(
            asset_id=asset_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            operating_status=status_str,
            data_quality_status=latest_telemetry.get("data_quality", {}).get("status", "UNKNOWN"),
            current_anomaly_level=current_level,
            current_anomaly_score=current_score,
            active_alerts_count=len(unresolved_alerts),
            active_alerts=unresolved_alerts,
            latest_features=latest_telemetry.get("latest_feature"),
            feature_deviations=deviations,
        )

    def get_condition_trends(self, asset_id: str, limit: int = 100) -> Dict[str, Any]:
        """
        Returns time-series condition metrics (RMS, peak, crest, frequency, anomaly score)
        for trend charts and degradation tracking.
        """
        from src.telemetry.service import get_telemetry_service
        telemetry_svc = get_telemetry_service()

        feats = telemetry_svc.get_historical_features(asset_id, limit=limit)
        anomalies = self.asset_anomalies.get(asset_id, [])[-limit:]
        anom_map = {a.window_id: a.anomaly_score for a in anomalies}

        trend_data = []
        for f in feats:
            trend_data.append({
                "timestamp": f.timestamp,
                "window_id": f.window_id,
                "rms_g": f.rms_g,
                "peak_abs_g": f.peak_abs_g,
                "crest_factor": f.crest_factor,
                "dominant_frequency_hz": f.dominant_frequency_hz,
                "spectral_centroid_hz": f.spectral_centroid_hz,
                "anomaly_score": anom_map.get(f.window_id, 0.0),
            })

        return {
            "asset_id": asset_id,
            "data_points": len(trend_data),
            "trends": trend_data,
        }


# Global singleton instance
_DIAGNOSTIC_SERVICE_INSTANCE: Optional[DiagnosticService] = None


def get_diagnostic_service() -> DiagnosticService:
    global _DIAGNOSTIC_SERVICE_INSTANCE
    if _DIAGNOSTIC_SERVICE_INSTANCE is None:
        _DIAGNOSTIC_SERVICE_INSTANCE = DiagnosticService()
    return _DIAGNOSTIC_SERVICE_INSTANCE
