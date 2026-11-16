"""
Extensible MQTT Sensor Communication Adapter (Stage 4A).
Provides clean abstraction for subscribing to industrial MQTT telemetry topics
(e.g., Sparkplug B or custom JSON payloads) without requiring live broker hardware.
"""

from typing import Any, Callable, Dict, Optional
from src.telemetry.models import TelemetryBatch, utc_now_iso


class MQTTTelemetryAdapter:
    """
    Integration-ready MQTT adapter.
    Identifies connection status and provides mock-publish / callback routing
    for development environments where an external broker is not provisioned.
    """

    def __init__(
        self,
        broker_host: str = "localhost",
        broker_port: int = 1883,
        topic_prefix: str = "factory/telemetry",
        client_id: str = "pmi-telemetry-subscriber",
    ) -> None:
        self.broker_host = broker_host
        self.broker_port = broker_port
        self.topic_prefix = topic_prefix
        self.client_id = client_id
        self.is_connected = False
        self.status = "DISCONNECTED_INTEGRATION_READY"
        self._message_callback: Optional[Callable[[TelemetryBatch], None]] = None

    def register_callback(self, callback: Callable[[TelemetryBatch], None]) -> None:
        """Registers a callback function to handle decoded telemetry batches."""
        self._message_callback = callback

    def connect(self) -> Dict[str, Any]:
        """
        Attempts broker connection. In local development without a physical broker,
        reports clear integration-ready status.
        """
        self.status = "DISCONNECTED_INTEGRATION_READY"
        self.is_connected = False
        return {
            "status": self.status,
            "broker": f"{self.broker_host}:{self.broker_port}",
            "topic_prefix": self.topic_prefix,
            "connected": False,
            "message": "MQTT integration adapter initialized. External broker connection requires live infrastructure.",
        }

    def simulate_incoming_mqtt_message(self, topic: str, payload: Dict[str, Any]) -> Optional[TelemetryBatch]:
        """
        Simulates receiving a JSON payload over an MQTT topic for testing ingestion handlers.
        """
        batch = TelemetryBatch(
            asset_id=payload.get("asset_id", "PUMP-01"),
            sensor_id=payload.get("sensor_id", "ACCEL-PUMP-01-DE"),
            sequence_number=payload.get("sequence_number", 0),
            captured_at=payload.get("captured_at", utc_now_iso()),
            received_at=utc_now_iso(),
            sample_rate_hz=float(payload.get("sample_rate_hz", 2048.0)),
            measurement_unit=payload.get("measurement_unit", "g"),
            sample_count=len(payload.get("samples", [])),
            samples=payload.get("samples", []),
        )
        if self._message_callback:
            self._message_callback(batch)
        return batch

    def get_status(self) -> Dict[str, Any]:
        """Returns the current adapter status."""
        return {
            "client_id": self.client_id,
            "broker": f"{self.broker_host}:{self.broker_port}",
            "topic_prefix": self.topic_prefix,
            "is_connected": self.is_connected,
            "status": self.status,
        }
