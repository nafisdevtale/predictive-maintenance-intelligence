"""
Alert Management and Hysteresis Engine (Stage 4B / Stage 5B.3.6A.1).
Implements alert generation, durable database persistence, deduplication, and lifecycle
transitions (CREATED -> ACKNOWLEDGED -> INVESTIGATING -> RESOLVED -> CLOSED).

Persistence boundary:
- Durable (SQLite / PostgreSQL via AlertRepository): created/escalated alerts,
  acknowledgement actor & state, resolution state & notes, and alert listings.
- Intentionally transient (process-local): sliding-window consecutive anomaly
  debounce counters (`consecutive_anomalous_windows`).
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from src.diagnostics.models import AlertRecord, AlertStatus, AnomalyLevel, AnomalyResult
from src.storage.db import AlertRepository, AssetRepository


class AlertManager:
    """
    Alert manager with process-local hysteresis debouncing and durable alert persistence.
    """

    def __init__(self, persistence_threshold: int = 3) -> None:
        self.alerts: Dict[str, AlertRecord] = {}
        self.active_alert_by_asset: Dict[str, str] = {}  # asset_id -> alert_id
        self.consecutive_anomalous_windows: Dict[str, int] = {}
        self.persistence_threshold = persistence_threshold

    @staticmethod
    def _row_to_alert_record(row: Dict[str, Any]) -> AlertRecord:
        severity = AnomalyLevel(str(row["severity"]))
        status = AlertStatus(str(row["status"]))
        created_at = str(row["created_at"])
        resolved_at = row.get("resolved_at")
        asset_id = str(row["asset_id"])
        return AlertRecord(
            alert_id=str(row["alert_id"]),
            asset_id=asset_id,
            sensor_id=str(row.get("sensor_id") or "UNKNOWN"),
            severity=severity,
            status=status,
            title=f"{severity.value} Machinery Anomaly on {asset_id}",
            description=str(row.get("message") or ""),
            trigger_anomaly_id=None,
            created_at=created_at,
            updated_at=str(resolved_at or created_at),
            acknowledged_by=row.get("acknowledged_by"),
            acknowledged_at=None,
            resolved_by=None,
            resolved_at=resolved_at,
            resolution_notes=row.get("resolution_notes"),
        )

    @staticmethod
    def _asset_exists_in_db(asset_id: str) -> bool:
        return AssetRepository().get(asset_id) is not None

    def _persist_alert_if_asset_registered(
        self,
        alert: AlertRecord,
        *,
        triggered_value: float = 0.0,
        threshold_value: float = 0.5,
    ) -> None:
        if not self._asset_exists_in_db(alert.asset_id):
            return
        AlertRepository().upsert(
            alert_id=alert.alert_id,
            asset_id=alert.asset_id,
            sensor_id=alert.sensor_id,
            severity=alert.severity.value,
            status=alert.status.value,
            triggered_value=triggered_value,
            threshold_value=threshold_value,
            message=alert.description,
            created_at=alert.created_at,
            resolved_at=alert.resolved_at,
            acknowledged_by=alert.acknowledged_by,
            resolution_notes=alert.resolution_notes,
        )

    def _get_active_alert_for_asset(self, asset_id: str) -> Optional[AlertRecord]:
        existing_alert_id = self.active_alert_by_asset.get(asset_id)
        if existing_alert_id and existing_alert_id in self.alerts:
            cached = self.alerts[existing_alert_id]
            if cached.status in (AlertStatus.CREATED, AlertStatus.ACKNOWLEDGED, AlertStatus.INVESTIGATING):
                return cached

        db_rows = AlertRepository().list_alerts(asset_id=asset_id, active_only=True, limit=1)
        if db_rows:
            hydrated = self._row_to_alert_record(db_rows[0])
            self.alerts[hydrated.alert_id] = hydrated
            self.active_alert_by_asset[asset_id] = hydrated.alert_id
            return hydrated
        return None

    def process_anomaly(self, anomaly: AnomalyResult) -> Optional[AlertRecord]:
        """
        Evaluates an anomaly result. Applies process-local hysteresis and generates or escalates
        alerts backed by durable storage.
        """
        asset_id = anomaly.asset_id
        is_anomalous = anomaly.anomaly_level in (AnomalyLevel.MODERATE, AnomalyLevel.HIGH, AnomalyLevel.CRITICAL)

        if is_anomalous:
            self.consecutive_anomalous_windows[asset_id] = self.consecutive_anomalous_windows.get(asset_id, 0) + 1
        else:
            self.consecutive_anomalous_windows[asset_id] = 0
            return None

        if self.consecutive_anomalous_windows[asset_id] < self.persistence_threshold:
            return None

        existing = self._get_active_alert_for_asset(asset_id)
        if existing is not None:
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
                self._persist_alert_if_asset_registered(
                    existing,
                    triggered_value=anomaly.anomaly_score,
                    threshold_value=0.5,
                )
            return existing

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
        self._persist_alert_if_asset_registered(
            alert,
            triggered_value=anomaly.anomaly_score,
            threshold_value=0.5,
        )
        return alert

    def acknowledge_alert(self, alert_id: str, acknowledged_by: str = "Operator") -> Optional[AlertRecord]:
        repo = AlertRepository()
        db_row = repo.get(alert_id)
        now_iso = datetime.now(timezone.utc).isoformat()

        if db_row is not None:
            repo.update_status(alert_id, AlertStatus.ACKNOWLEDGED.value, acknowledged_by=acknowledged_by)
            updated_row = repo.get(alert_id) or db_row
            alert = self._row_to_alert_record(updated_row)
            alert.acknowledged_at = now_iso
            alert.updated_at = now_iso
            self.alerts[alert_id] = alert
            return alert

        alert = self.alerts.get(alert_id)
        if alert:
            alert.status = AlertStatus.ACKNOWLEDGED
            alert.acknowledged_by = acknowledged_by
            alert.acknowledged_at = now_iso
            alert.updated_at = now_iso
            self._persist_alert_if_asset_registered(alert)
            return alert
        return None

    def resolve_alert(self, alert_id: str, resolved_by: str = "Maintainer", notes: str = "") -> Optional[AlertRecord]:
        repo = AlertRepository()
        db_row = repo.get(alert_id)
        now_iso = datetime.now(timezone.utc).isoformat()

        if db_row is not None:
            cached = self.alerts.get(alert_id)
            repo.update_status(alert_id, AlertStatus.RESOLVED.value, notes=notes)
            updated_row = repo.get(alert_id) or db_row
            alert = self._row_to_alert_record(updated_row)
            alert.resolved_by = resolved_by
            alert.resolution_notes = notes
            if cached and cached.acknowledged_at:
                alert.acknowledged_at = cached.acknowledged_at
            alert.updated_at = alert.resolved_at or now_iso
            self.alerts[alert_id] = alert
            if self.active_alert_by_asset.get(alert.asset_id) == alert_id:
                del self.active_alert_by_asset[alert.asset_id]
            return alert

        alert = self.alerts.get(alert_id)
        if alert:
            alert.status = AlertStatus.RESOLVED
            alert.resolved_by = resolved_by
            alert.resolved_at = now_iso
            alert.resolution_notes = notes
            alert.updated_at = now_iso
            if self.active_alert_by_asset.get(alert.asset_id) == alert_id:
                del self.active_alert_by_asset[alert.asset_id]
            self._persist_alert_if_asset_registered(alert)
            return alert
        return None

    def list_alerts(self, asset_id: Optional[str] = None, status_filter: Optional[AlertStatus] = None) -> List[AlertRecord]:
        merged: Dict[str, AlertRecord] = {}
        for row in AlertRepository().list_alerts(asset_id=asset_id, limit=200):
            hydrated = self._row_to_alert_record(row)
            cached = self.alerts.get(hydrated.alert_id)
            if cached is not None:
                if hydrated.acknowledged_at is None:
                    hydrated.acknowledged_at = cached.acknowledged_at
                if hydrated.resolved_by is None and hydrated.status == cached.status:
                    hydrated.resolved_by = cached.resolved_by
            merged[hydrated.alert_id] = hydrated

        for aid, local_alert in self.alerts.items():
            if aid not in merged:
                if asset_id and local_alert.asset_id != asset_id:
                    continue
                merged[aid] = local_alert

        records = list(merged.values())
        if status_filter:
            records = [r for r in records if r.status == status_filter]
        return sorted(records, key=lambda a: a.created_at, reverse=True)
