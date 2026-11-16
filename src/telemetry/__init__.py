"""
Telemetry infrastructure package for Stage 4A.
"""

from src.telemetry.models import (
    Asset,
    AssetStatus,
    AssetRegistrationRequest,
    Sensor,
    SensorType,
    MeasurementType,
    SensorRegistrationRequest,
    TelemetryBatch,
    ScalarReading,
    VibrationWindow,
    OperationalFeatureRecord,
    TelemetryQualityEvent,
    TelemetrySourceType,
    QualitySeverity,
    QualityEventType,
)
from src.telemetry.features import (
    extract_operational_vibration_features,
    normalize_acceleration_samples,
)
from src.telemetry.quality import DataQualityTracker
from src.telemetry.buffer import SensorWindowBuffer, TelemetryBufferManager, BufferMemoryBudgetExceededError
from src.telemetry.simulator import TelemetrySimulator, SimulationCondition
from src.telemetry.mqtt_adapter import MQTTTelemetryAdapter
from src.telemetry.service import TelemetryService, get_telemetry_service

__all__ = [
    "Asset",
    "AssetStatus",
    "AssetRegistrationRequest",
    "Sensor",
    "SensorType",
    "MeasurementType",
    "SensorRegistrationRequest",
    "TelemetryBatch",
    "ScalarReading",
    "VibrationWindow",
    "OperationalFeatureRecord",
    "TelemetryQualityEvent",
    "TelemetrySourceType",
    "QualitySeverity",
    "QualityEventType",
    "extract_operational_vibration_features",
    "normalize_acceleration_samples",
    "DataQualityTracker",
    "SensorWindowBuffer",
    "TelemetryBufferManager",
    "BufferMemoryBudgetExceededError",
    "TelemetrySimulator",
    "SimulationCondition",
    "MQTTTelemetryAdapter",
    "TelemetryService",
    "get_telemetry_service",
]
