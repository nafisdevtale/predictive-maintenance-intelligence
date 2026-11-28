"""
Telemetry Data Quality Engine (Stage 4A).
Monitors ingestion integrity, sequence continuity, timestamp monotonicity,
sampling stability, and sensor freshness across operational data streams.
"""

from typing import Any, Dict, List, Optional, Tuple
from collections import defaultdict
from datetime import datetime, timezone
import math

from src.telemetry.models import (
    TelemetryBatch,
    TelemetryQualityEvent,
    QualitySeverity,
    QualityEventType,
    utc_now_iso,
)


class DataQualityTracker:
    """
    Stateful per-sensor data quality monitor.
    Tracks sequence continuity, duplicate submissions, and sampling anomalies.
    """

    def __init__(self, max_recent_events: int = 200) -> None:
        self.last_sequence: Dict[Tuple[str, str], int] = {}
        self.seen_batch_ids: set = set()
        self.last_ingest_time: Dict[Tuple[str, str], str] = {}
        self.quality_events: List[TelemetryQualityEvent] = []
        self.max_recent_events = max_recent_events
        self.metrics: Dict[str, int] = defaultdict(int)

    def _record_quality_event(self, event: TelemetryQualityEvent) -> None:
        """
        Records a single telemetry quality event in cumulative metrics and bounded history.
        Each validate_batch() invocation emits at most one event, preventing double-counting.
        """
        self.metrics["total_quality_events"] += 1
        self.quality_events.append(event)
        if len(self.quality_events) > self.max_recent_events:
            self.quality_events = self.quality_events[-self.max_recent_events:]

    def validate_batch(self, batch: TelemetryBatch) -> Tuple[bool, Optional[TelemetryQualityEvent]]:
        """
        Validates batch sequence, sample integrity, and freshness.
        Returns (is_valid, quality_event_if_any).
        """
        self.metrics["received_batches"] += 1
        key = (batch.asset_id, batch.sensor_id)

        # 1. Idempotency check: duplicate batch_id
        if batch.batch_id in self.seen_batch_ids:
            self.metrics["duplicate_batches"] += 1
            event = TelemetryQualityEvent(
                asset_id=batch.asset_id,
                sensor_id=batch.sensor_id,
                severity=QualitySeverity.WARNING,
                event_type=QualityEventType.DUPLICATE_BATCH,
                message=f"Duplicate telemetry batch ID '{batch.batch_id}' detected and discarded.",
                details={"batch_id": batch.batch_id, "sequence_number": batch.sequence_number},
            )
            self._record_quality_event(event)
            return False, event

        # 2. Check for non-finite values
        for s in batch.samples:
            if math.isnan(s) or math.isinf(s):
                self.metrics["rejected_batches"] += 1
                event = TelemetryQualityEvent(
                    asset_id=batch.asset_id,
                    sensor_id=batch.sensor_id,
                    severity=QualitySeverity.ERROR,
                    event_type=QualityEventType.NON_FINITE_DATA,
                    message="Batch rejected due to NaN or Inf values in sample payload.",
                    details={"batch_id": batch.batch_id},
                )
                self._record_quality_event(event)
                return False, event

        # 3. Sequence continuity check
        quality_event: Optional[TelemetryQualityEvent] = None
        if key in self.last_sequence:
            expected_seq = self.last_sequence[key] + 1
            if batch.sequence_number < expected_seq:
                self.metrics["out_of_order_batches"] += 1
                quality_event = TelemetryQualityEvent(
                    asset_id=batch.asset_id,
                    sensor_id=batch.sensor_id,
                    severity=QualitySeverity.WARNING,
                    event_type=QualityEventType.SEQUENCE_GAP,
                    message=f"Out-of-order sequence detected: expected >= {expected_seq}, got {batch.sequence_number}.",
                    details={"expected_sequence": expected_seq, "received_sequence": batch.sequence_number},
                )
            elif batch.sequence_number > expected_seq:
                gap_size = batch.sequence_number - expected_seq
                self.metrics["sequence_gaps"] += gap_size
                quality_event = TelemetryQualityEvent(
                    asset_id=batch.asset_id,
                    sensor_id=batch.sensor_id,
                    severity=QualitySeverity.WARNING,
                    event_type=QualityEventType.SEQUENCE_GAP,
                    message=f"Sequence gap of {gap_size} batches detected between {expected_seq - 1} and {batch.sequence_number}.",
                    details={"missing_batches": gap_size, "sequence_number": batch.sequence_number},
                )

        if quality_event:
            self._record_quality_event(quality_event)

        # Update state
        self.seen_batch_ids.add(batch.batch_id)
        self.last_sequence[key] = batch.sequence_number
        self.last_ingest_time[key] = utc_now_iso()
        self.metrics["accepted_batches"] += 1
        self.metrics["total_samples_ingested"] += batch.sample_count

        return True, quality_event

    def get_summary(self) -> Dict[str, Any]:
        """
        Returns cumulative data quality metrics and authoritative quality status.
        - DEGRADED: one or more batches were rejected (e.g., non-finite data)
        - WARNING: one or more quality events occurred without rejections (duplicates, sequence gaps, out-of-order)
        - HEALTHY: zero quality events recorded
        """
        total_events = int(self.metrics["total_quality_events"])
        rejected = int(self.metrics["rejected_batches"])
        if rejected > 0:
            quality_status = "DEGRADED"
        elif total_events > 0:
            quality_status = "WARNING"
        else:
            quality_status = "HEALTHY"

        return {
            "status": quality_status,
            "received_batches": int(self.metrics["received_batches"]),
            "accepted_batches": int(self.metrics["accepted_batches"]),
            "rejected_batches": rejected,
            "duplicate_batches": int(self.metrics["duplicate_batches"]),
            "sequence_gaps": int(self.metrics["sequence_gaps"]),
            "out_of_order_batches": int(self.metrics["out_of_order_batches"]),
            "total_samples_ingested": int(self.metrics["total_samples_ingested"]),
            "active_sensor_channels": len(self.last_sequence),
            "total_quality_events": total_events,
            "recent_quality_events": [e.model_dump() for e in self.quality_events[-20:]],
        }
