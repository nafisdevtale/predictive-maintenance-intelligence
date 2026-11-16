"""
Operational telemetry and asset management Pydantic schemas for Stage 4A.
Provides strong typed validation for machinery assets, multi-modal sensors,
waveform batches, sliding windows, and operational feature sets.
"""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
import uuid
from pydantic import BaseModel, ConfigDict, Field, field_validator


class AssetStatus(str, Enum):
    OPERATIONAL = "OPERATIONAL"
    MAINTENANCE = "MAINTENANCE"
    STANDBY = "STANDBY"
    DEGRADED = "DEGRADED"
    OFFLINE = "OFFLINE"


class SensorType(str, Enum):
    ACCELEROMETER = "ACCELEROMETER"
    TEMPERATURE = "TEMPERATURE"
    TACHOMETER = "TACHOMETER"
    TORQUE = "TORQUE"
    PRESSURE = "PRESSURE"


class MeasurementType(str, Enum):
    VIBRATION = "VIBRATION"
    TEMPERATURE = "TEMPERATURE"
    ROTATIONAL_SPEED = "ROTATIONAL_SPEED"
    TORQUE = "TORQUE"
    PRESSURE = "PRESSURE"


class TelemetrySourceType(str, Enum):
    LIVE = "LIVE"
    SIMULATED = "SIMULATED"
    HISTORICAL_BENCHMARK = "HISTORICAL_BENCHMARK"


class QualitySeverity(str, Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class QualityEventType(str, Enum):
    SEQUENCE_GAP = "SEQUENCE_GAP"
    DUPLICATE_BATCH = "DUPLICATE_BATCH"
    SAMPLING_RATE_MISMATCH = "SAMPLING_RATE_MISMATCH"
    NON_FINITE_DATA = "NON_FINITE_DATA"
    STALE_SENSOR = "STALE_SENSOR"
    BUFFER_OVERFLOW = "BUFFER_OVERFLOW"
    UNAUTHORIZED_SENSOR = "UNAUTHORIZED_SENSOR"


def utc_now_iso() -> str:
    """Returns current UTC timestamp in ISO 8601 format."""
    return datetime.now(timezone.utc).isoformat()


# -------------------------------------------------------------
# Asset & Sensor Entities
# -------------------------------------------------------------

class Asset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_id: str = Field(..., description="Unique machine asset identifier, e.g. 'PUMP-01'")
    asset_name: str = Field(..., description="Human-readable asset name")
    asset_type: str = Field(..., description="Asset type classification (DRIVE_MOTOR, PUMP, etc.)")
    manufacturer: str = Field("Industrial Systems Corp", description="Asset manufacturer")
    model_number: str = Field("ISC-500", description="Manufacturer model number")
    serial_number: str = Field("SN-000000", description="Hardware serial number")
    installation_date: str = Field(default_factory=utc_now_iso, description="Installation timestamp")
    location: str = Field("Bay-1", description="Physical plant or facility location")
    description: str = Field("", description="Asset operational description")
    operating_status: AssetStatus = Field(default=AssetStatus.OPERATIONAL, description="Current operational state")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Arbitrary asset operational metadata")
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    is_active: bool = Field(True, description="Soft deletion indicator")


class AssetRegistrationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_id: str
    asset_name: str
    asset_type: str
    manufacturer: Optional[str] = "Industrial Systems Corp"
    model_number: Optional[str] = "ISC-500"
    serial_number: Optional[str] = "SN-000000"
    installation_date: Optional[str] = None
    location: Optional[str] = "Bay-1"
    description: Optional[str] = ""
    operating_status: Optional[AssetStatus] = AssetStatus.OPERATIONAL
    metadata: Optional[Dict[str, Any]] = None


class Sensor(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sensor_id: str = Field(..., description="Unique sensor identifier, e.g. 'ACCEL-PUMP-01-DE'")
    asset_id: str = Field(..., description="Associated asset identifier")
    sensor_name: str = Field(..., description="Sensor display name")
    sensor_type: SensorType = Field(default=SensorType.ACCELEROMETER)
    measurement_type: MeasurementType = Field(default=MeasurementType.VIBRATION)
    measurement_unit: str = Field("g", description="Engineering unit: 'g', 'm/s^2', 'degC', 'rpm', etc.")
    axis: Optional[str] = Field(None, description="Measurement axis: 'X', 'Y', 'Z', 'RADIAL', 'AXIAL'")
    mounting_location: str = Field("Drive-End Bearing Housing", description="Physical sensor mounting point")
    nominal_sampling_rate_hz: float = Field(2048.0, gt=0.0, description="Nominal sampling rate in Hz")
    supported_sampling_rate_hz: List[float] = Field(default_factory=lambda: [1024.0, 2048.0, 4096.0, 12000.0])
    calibration_offset: float = Field(0.0, description="Additive calibration zero offset")
    calibration_factor: float = Field(1.0, description="Multiplicative calibration scale factor")
    window_size_samples: int = Field(2048, gt=0, description="Target window sample count")
    overlap_ratio: float = Field(0.5, ge=0.0, lt=1.0, description="Sliding window overlap fraction")
    enabled: bool = Field(True, description="Sensor telemetry active flag")
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)


class SensorRegistrationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sensor_id: str
    asset_id: str
    sensor_name: str
    sensor_type: Optional[SensorType] = SensorType.ACCELEROMETER
    measurement_type: Optional[MeasurementType] = MeasurementType.VIBRATION
    measurement_unit: Optional[str] = "g"
    axis: Optional[str] = None
    mounting_location: Optional[str] = "Drive-End Bearing Housing"
    nominal_sampling_rate_hz: Optional[float] = 2048.0
    calibration_offset: Optional[float] = 0.0
    calibration_factor: Optional[float] = 1.0
    window_size_samples: Optional[int] = 2048
    overlap_ratio: Optional[float] = 0.5
    enabled: Optional[bool] = True
    metadata: Optional[Dict[str, Any]] = None


# -------------------------------------------------------------
# Telemetry Ingestion Schemas
# -------------------------------------------------------------

class TelemetryBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    batch_id: str = Field(default_factory=lambda: f"batch_{uuid.uuid4().hex[:12]}")
    asset_id: str
    sensor_id: str
    sequence_number: int = Field(..., ge=0)
    captured_at: str = Field(default_factory=utc_now_iso)
    received_at: str = Field(default_factory=utc_now_iso)
    sample_rate_hz: float = Field(..., gt=0.0)
    measurement_unit: str = Field("g", description="Explicit unit, e.g. 'g' or 'm/s^2'")
    source_type: TelemetrySourceType = Field(default=TelemetrySourceType.LIVE)
    sample_count: int = Field(..., gt=0)
    samples: List[float] = Field(..., min_length=1)
    schema_version: str = Field("1.0.0")

    @field_validator("samples")
    @classmethod
    def validate_finite_samples(cls, v: List[float]) -> List[float]:
        import math
        for s in v:
            if math.isnan(s) or math.isinf(s):
                raise ValueError("Telemetry batch contains NaN or infinite sample values.")
        return v

    @field_validator("sample_count")
    @classmethod
    def validate_sample_count_matches(cls, v: int, info) -> int:
        samples = info.data.get("samples")
        if samples is not None and len(samples) != v:
            raise ValueError(f"Declared sample_count ({v}) does not match actual length ({len(samples)}).")
        return v


class ScalarReading(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reading_id: str = Field(default_factory=lambda: f"read_{uuid.uuid4().hex[:12]}")
    asset_id: str
    sensor_id: str
    timestamp: str = Field(default_factory=utc_now_iso)
    measurement_type: MeasurementType
    measurement_unit: str
    value: float
    source_type: TelemetrySourceType = Field(default=TelemetrySourceType.LIVE)

    @field_validator("value")
    @classmethod
    def validate_finite_value(cls, v: float) -> float:
        import math
        if math.isnan(v) or math.isinf(v):
            raise ValueError("Scalar reading value must be a finite number.")
        return v


# -------------------------------------------------------------
# Windowing & Operational Features
# -------------------------------------------------------------

class VibrationWindow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    window_id: str = Field(default_factory=lambda: f"win_{uuid.uuid4().hex[:12]}")
    asset_id: str
    sensor_id: str
    window_index: int = Field(..., ge=0)
    start_time: str
    end_time: str
    sample_count: int = Field(..., gt=0)
    sample_rate_hz: float = Field(..., gt=0.0)
    measurement_unit: str = Field("g", description="Normalized engineering unit (canonical 'g')")
    samples: List[float]
    source_type: TelemetrySourceType = Field(default=TelemetrySourceType.LIVE)


class OperationalFeatureRecord(BaseModel):
    """
    Standardized operational vibration feature vector for schema:
    'operational_vibration_features_v1'.
    Distinct from the CWRU research benchmark 16-feature schema.
    """
    model_config = ConfigDict(extra="forbid")

    feature_id: str = Field(default_factory=lambda: f"feat_{uuid.uuid4().hex[:12]}")
    asset_id: str
    sensor_id: str
    window_id: str
    timestamp: str = Field(default_factory=utc_now_iso)
    schema_version: str = Field("operational_vibration_features_v1")

    # Time-domain statistical features
    rms_g: float = Field(..., ge=0.0, description="Root mean square acceleration in g")
    mean_abs_g: float = Field(..., ge=0.0, description="Mean absolute acceleration in g")
    peak_abs_g: float = Field(..., ge=0.0, description="Peak absolute acceleration in g")
    peak_to_peak_g: float = Field(..., ge=0.0, description="Peak-to-peak acceleration in g")
    skewness: float = Field(..., description="Third standardized central moment (unbounded)")
    pearson_kurtosis: float = Field(..., ge=1.0, description="Fourth standardized central moment (Gaussian = 3.0, >= 1.0)")
    crest_factor: float = Field(..., ge=1.0, description="Peak absolute / RMS (>= 1.0)")
    shape_factor: float = Field(..., ge=1.0, description="RMS / Mean absolute (>= 1.0)")
    impulse_factor: float = Field(..., ge=1.0, description="Peak absolute / Mean absolute (>= 1.0)")

    # Frequency-domain spectral features
    dominant_frequency_hz: float = Field(..., ge=0.0, description="Frequency bin with maximum power")
    spectral_centroid_hz: float = Field(..., ge=0.0, description="Power-weighted center frequency")
    spectral_spread_hz: float = Field(..., ge=0.0, description="Power-weighted frequency standard deviation")

    source_type: TelemetrySourceType = Field(default=TelemetrySourceType.LIVE)


class TelemetryQualityEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(default_factory=lambda: f"qev_{uuid.uuid4().hex[:12]}")
    asset_id: str
    sensor_id: str
    severity: QualitySeverity
    event_type: QualityEventType
    message: str
    timestamp: str = Field(default_factory=utc_now_iso)
    details: Dict[str, Any] = Field(default_factory=dict)


class PipelineHealth(BaseModel):
    model_config = ConfigDict(extra="forbid")

    registered_asset_count: int
    active_sensor_count: int
    total_windows_extracted: int
    total_quality_anomalies: int
    buffer_memory_bytes: int
