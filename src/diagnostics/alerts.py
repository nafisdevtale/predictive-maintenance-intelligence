"""
Alert Management and Hysteresis Engine (Stage 4B).
Implements alert generation, persistence, deduplication, and lifecycle transitions
(CREATED -> ACKNOWLEDGED -> INVESTIGATING -> RESOLVED -> CLOSED).
"""

from typing import Dict, List, Optional
from datetime import datetime, timezone

from src.diagnostics.models import AlertRecord, AlertStatus, AnomalyLevel, AnomalyResult


class AlertManager:
    """
    Stateful alert manager with hysteresis and deduplication policy.
    """

    def __init__(self, persistence_threshold: int = 3) -> None:
        self.alerts: Dict[str, AlertRecord] = {}
        self.active_alert_by_asset: Dict[str, str] = {}  # asset_id -> alert_id
        self.consecutive_anomalous_windows: Dict[str, int] = {}
        self.persistence_threshold = persistence_threshold  # Requires N consecutive anomalous windows

    def process_anomaly(self, anomaly: AnomalyResult) -> Optional[AlertRecord]:
        """
        Evaluates an anomaly result. Applies hysteresis and generates or escalates alerts.
        """
        asset_id = anomaly.asset_id
        is_anomalous = anomaly.anomaly_level in (AnomalyLevel.MODERATE, AnomalyLevel.HIGH, AnomalyLevel.CRITICAL)

        if is_anomalous:
            self.consecutive_anomalous_windows[asset_id] = self.consecutive_anomalous_windows.get(asset_id, 0) + 1
        else:
            self.consecutive_anomalous_windows[asset_id] = 0
            return None

        # Check hysteresis threshold
        if self.consecutive_anomalous_windows[asset_id] < self.persistence_threshold:
            return None

        # Check deduplication: is there already an active unresolved alert for this asset?
        existing_alert_id = self.active_alert_by_asset.get(asset_id)
        if existing_alert_id and existing_alert_id in self.alerts:
            existing = self.alerts[existing_alert_id]
            if existing.status in (AlertStatus.CREATED, AlertStatus.ACKNOWLEDGED, AlertStatus.INVESTIGATING):
                # Escalate severity if incoming is higher
                severity_ranks = {
                    AnomalyLevel.NORMAL: 0,
                    AnomalyLevel.LOW: 1,
                    AnomalyLevel.MODERATE: 2,
                    AnomalyLevel.HIGH: 3,
                    AnomalyLevel.CRITICAL: 4,
                }
                if severity_ranks.get(anomaly.anomaly_level, 0) > severity_ranks.get(existing.severity, 0):
                    existing.severity = anomaly.anomaly_level
                    existing.updated_at = datetime.now(timezone.utc).isoformat()
                    existing.description = f"Escalated: {anomaly.explanation}"
                return existing

        # Create new alert
        title = f"{anomaly.anomaly_level.value} Machinery Anomaly on {asset_id}"
        alert = AlertRecord(
            asset_id=asset_id,
            sensor_id=anomaly.sensor_id,
            severity=anomaly.anomaly_level,
            status=AlertStatus.CREATED,
            title=title,
            description=anomaly.explanation,
            trigger_anomaly_id=anomaly.anomaly_id,
        )
        self.alerts[alert.alert_id] = alert
        self.active_alert_by_asset[asset_id] = alert.alert_id
        return alert

    def acknowledge_alert(self, alert_id: str, acknowledged_by: str = "Operator") -> Optional[AlertRecord]:
        alert = self.alerts.get(alert_id)
        if alert:
            alert.status = AlertStatus.ACKNOWLEDGED
            alert.acknowledged_by = acknowledged_by
            alert.acknowledged_at = datetime.now(timezone.utc).isoformat()
            alert.updated_at = datetime.now(timezone.utc).isoformat()
            return alert
        return None

    def resolve_alert(self, alert_id: str, resolved_by: str = "Maintainer", notes: str = "") -> Optional[AlertRecord]:
        alert = self.alerts.get(alert_id)
        if alert:
            alert.status = AlertStatus.RESOLVED
            alert.resolved_by = resolved_by
            alert.resolved_at = datetime.now(timezone.utc).isoformat()
            alert.resolution_notes = notes
            alert.updated_at = datetime.now(timezone.utc).isoformat()
            if self.active_alert_by_asset.get(alert.asset_id) == alert_id:
                del self.active_alert_by_asset[alert.asset_id]
            return alert
        return None

    def list_alerts(self, asset_id: Optional[str] = None, status_filter: Optional[AlertStatus] = None) -> List[AlertRecord]:
        records = list(self.alerts.values())
        if asset_id:
            records = [r for r in records if r.asset_id == asset_id]
        if status_filter:
            records = [r for r in records if r.status == status_filter]
        return sorted(records, key=lambda a: a.created_at, reverse=True)
