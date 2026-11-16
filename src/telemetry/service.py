"""
Unified Telemetry Service Orchestrator (Stage 4A).
Coordinates asset and sensor metadata, quality tracking, ring buffering,
sliding-window generation, operational feature extraction, and simulation.
"""

from typing import Dict, List, Optional, Any, Tuple
from collections import defaultdict

from src.telemetry.models import (
    Asset,
    AssetStatus,
    AssetRegistrationRequest,
    Sensor,
    SensorRegistrationRequest,
    TelemetryBatch,
    ScalarReading,
    VibrationWindow,
    OperationalFeatureRecord,
    TelemetryQualityEvent,
    TelemetrySourceType,
    PipelineHealth,
    utc_now_iso,
)
from src.telemetry.quality import DataQualityTracker
from src.telemetry.buffer import TelemetryBufferManager
from src.telemetry.features import extract_operational_vibration_features
from src.telemetry.simulator import TelemetrySimulator, SimulationCondition
from src.telemetry.mqtt_adapter import MQTTTelemetryAdapter


class TelemetryService:
    """
    Singleton orchestrator for live and simulated machinery telemetry.
    """

    def __init__(self) -> None:
        self.assets: Dict[str, Asset] = {}
        self.sensors: Dict[str, Sensor] = {}
        self.asset_sensors: Dict[str, List[str]] = defaultdict(list)

        self.quality_tracker = DataQualityTracker()
        self.buffer_manager = TelemetryBufferManager()
        self.mqtt_adapter = MQTTTelemetryAdapter()

        # In-memory storage for recent windows and features (capped)
        self.latest_scalar_readings: Dict[str, ScalarReading] = {}
        self.historical_features: List[OperationalFeatureRecord] = []
        self.recent_windows: List[VibrationWindow] = []
        self.max_history = 500

        # Simulator instance
        self.simulator = TelemetrySimulator()

        # Initialize default seed asset and sensors
        self._initialize_default_assets()

    def _initialize_default_assets(self) -> None:
        """Seeds standard operational industrial machinery and sensors."""
        default_asset = Asset(
            asset_id="PUMP-01",
            asset_name="Centrifugal Slurry Pump #1",
            asset_type="CENTRIFUGAL_PUMP",
            manufacturer="FlowServe Industrial",
            model_number="FSP-2500",
            serial_number="FS-2024-9812",
            location="Plant Bay 3 - Slurry Feed",
            description="Illustrative engineering equipment profile for testbed development; not verified manufacturer calibration data.",
            operating_status=AssetStatus.OPERATIONAL,
            metadata={
                "rated_power_kw": 75.0,
                "rated_rpm": 1770.0,
                "bearing_type": "SKF-6205",
                "equipment_class": "ILLUSTRATIVE_SYNTHETIC_MOCKUP",
                "calibration_disclaimer": "Illustrative equipment profile for testbed development; not verified manufacturer calibration data.",
            },
        )
        self.register_asset(default_asset)

        accel_de = Sensor(
            sensor_id="ACCEL-PUMP-01-DE",
            asset_id="PUMP-01",
            sensor_name="Drive-End Radial Accelerometer",
            sensor_type="ACCELEROMETER",
            measurement_type="VIBRATION",
            measurement_unit="g",
            axis="RADIAL",
            mounting_location="Drive-End Bearing Housing",
            nominal_sampling_rate_hz=2048.0,
            window_size_samples=2048,
            overlap_ratio=0.5,
        )
        self.register_sensor(accel_de)

        temp_de = Sensor(
            sensor_id="TEMP-PUMP-01",
            asset_id="PUMP-01",
            sensor_name="Drive-End Bearing RTD",
            sensor_type="TEMPERATURE",
            measurement_type="TEMPERATURE",
            measurement_unit="degC",
            mounting_location="Bearing Outer Ring Well",
            nominal_sampling_rate_hz=1.0,
        )
        self.register_sensor(temp_de)

        tach_motor = Sensor(
            sensor_id="TACH-PUMP-01",
            asset_id="PUMP-01",
            sensor_name="Shaft Optical Tachometer",
            sensor_type="TACHOMETER",
            measurement_type="ROTATIONAL_SPEED",
            measurement_unit="rpm",
            mounting_location="Motor-Pump Coupling Shaft",
            nominal_sampling_rate_hz=10.0,
        )
        self.register_sensor(tach_motor)

    # -------------------------------------------------------------
    # Asset Management
    # -------------------------------------------------------------

    def register_asset(self, asset: Asset) -> Asset:
        self.assets[asset.asset_id] = asset
        return asset

    def create_asset_from_request(self, req: AssetRegistrationRequest) -> Asset:
        if req.asset_id in self.assets and self.assets[req.asset_id].is_active:
            raise ValueError(f"Asset ID '{req.asset_id}' is already registered.")

        asset = Asset(
            asset_id=req.asset_id,
            asset_name=req.asset_name,
            asset_type=req.asset_type,
            manufacturer=req.manufacturer or "Industrial Systems Corp",
            model_number=req.model_number or "ISC-500",
            serial_number=req.serial_number or "SN-000000",
            installation_date=req.installation_date or utc_now_iso(),
            location=req.location or "Bay-1",
            description=req.description or "",
            operating_status=req.operating_status or AssetStatus.OPERATIONAL,
            metadata=req.metadata or {},
        )
        return self.register_asset(asset)

    def get_asset(self, asset_id: str) -> Optional[Asset]:
        asset = self.assets.get(asset_id)
        if asset and asset.is_active:
            return asset
        return None

    def list_assets(self, include_inactive: bool = False) -> List[Asset]:
        if include_inactive:
            return list(self.assets.values())
        return [a for a in self.assets.values() if a.is_active]

    def delete_asset(self, asset_id: str) -> bool:
        """Soft delete to preserve historical telemetry references."""
        if asset_id in self.assets:
            self.assets[asset_id].is_active = False
            self.assets[asset_id].operating_status = AssetStatus.OFFLINE
            self.assets[asset_id].updated_at = utc_now_iso()
            return True
        return False

    # -------------------------------------------------------------
    # Sensor Management
    # -------------------------------------------------------------

    def register_sensor(self, sensor: Sensor) -> Sensor:
        if sensor.asset_id not in self.assets:
            raise ValueError(f"Cannot register sensor for non-existent asset '{sensor.asset_id}'.")
        self.sensors[sensor.sensor_id] = sensor
        if sensor.sensor_id not in self.asset_sensors[sensor.asset_id]:
            self.asset_sensors[sensor.asset_id].append(sensor.sensor_id)
        return sensor

    def create_sensor_from_request(self, req: SensorRegistrationRequest) -> Sensor:
        if req.sensor_id in self.sensors:
            raise ValueError(f"Sensor ID '{req.sensor_id}' is already registered.")
        sensor = Sensor(
            sensor_id=req.sensor_id,
            asset_id=req.asset_id,
            sensor_name=req.sensor_name,
            sensor_type=req.sensor_type,
            measurement_type=req.measurement_type,
            measurement_unit=req.measurement_unit or "g",
            axis=req.axis,
            mounting_location=req.mounting_location or "Bearing Housing",
            nominal_sampling_rate_hz=req.nominal_sampling_rate_hz or 2048.0,
            calibration_offset=req.calibration_offset or 0.0,
            calibration_factor=req.calibration_factor or 1.0,
            window_size_samples=req.window_size_samples or 2048,
            overlap_ratio=req.overlap_ratio or 0.5,
            enabled=req.enabled if req.enabled is not None else True,
            metadata=req.metadata or {},
        )
        return self.register_sensor(sensor)

    def get_sensor(self, sensor_id: str) -> Optional[Sensor]:
        return self.sensors.get(sensor_id)

    def list_sensors(self, asset_id: Optional[str] = None) -> List[Sensor]:
        if asset_id:
            return [self.sensors[s_id] for s_id in self.asset_sensors.get(asset_id, []) if s_id in self.sensors]
        return list(self.sensors.values())

    # -------------------------------------------------------------
    # Telemetry Ingestion & Windowing Pipeline
    # -------------------------------------------------------------

    def ingest_vibration_batch(self, batch: TelemetryBatch) -> Dict[str, Any]:
        """
        Validates quality, feeds sensor buffer, cuts windows, and extracts operational features.
        """
        # Validate sensor ownership
        sensor = self.get_sensor(batch.sensor_id)
        if not sensor:
            raise ValueError(f"Sensor ID '{batch.sensor_id}' is not registered.")
        if sensor.asset_id != batch.asset_id:
            raise ValueError(f"Sensor '{batch.sensor_id}' does not belong to asset '{batch.asset_id}'.")

        # Quality check
        is_valid, quality_event = self.quality_tracker.validate_batch(batch)
        if not is_valid:
            return {
                "status": "rejected",
                "batch_id": batch.batch_id,
                "reason": quality_event.message if quality_event else "Validation failed",
                "windows_generated": 0,
                "features_extracted": 0,
            }

        # Ingest into sliding window buffer with memory budget enforcement
        try:
            windows = self.buffer_manager.ingest_batch(batch)
        except Exception as e:
            from src.telemetry.buffer import BufferMemoryBudgetExceededError
            if isinstance(e, BufferMemoryBudgetExceededError):
                return {
                    "status": "rejected",
                    "batch_id": batch.batch_id,
                    "reason": f"Buffer capacity / memory budget exceeded: {str(e)}",
                    "windows_generated": 0,
                    "features_extracted": 0,
                }
            raise
        new_features: List[OperationalFeatureRecord] = []

        for win in windows:
            feat = extract_operational_vibration_features(
                samples=win.samples,
                sample_rate_hz=win.sample_rate_hz,
                asset_id=win.asset_id,
                sensor_id=win.sensor_id,
                window_id=win.window_id,
                source_type=win.source_type,
            )
            new_features.append(feat)
            self.historical_features.append(feat)
            self.recent_windows.append(win)

            # Evaluate through diagnostic anomaly & alert engine
            try:
                from src.diagnostics.service import get_diagnostic_service
                diag_svc = get_diagnostic_service()
                diag_svc.evaluate_operational_features(feat)
            except Exception:
                pass

        # Cap memory buffer
        if len(self.historical_features) > self.max_history:
            self.historical_features = self.historical_features[-self.max_history:]
        if len(self.recent_windows) > self.max_history:
            self.recent_windows = self.recent_windows[-self.max_history:]

        return {
            "status": "accepted",
            "batch_id": batch.batch_id,
            "sample_count": batch.sample_count,
            "windows_generated": len(windows),
            "features_extracted": len(new_features),
            "quality_event": quality_event.model_dump() if quality_event else None,
            "features": [f.model_dump() for f in new_features],
        }

    def ingest_scalar_reading(self, reading: ScalarReading) -> ScalarReading:
        sensor = self.get_sensor(reading.sensor_id)
        if not sensor:
            raise ValueError(f"Sensor ID '{reading.sensor_id}' is not registered.")
        self.latest_scalar_readings[reading.sensor_id] = reading
        return reading

    # -------------------------------------------------------------
    # Simulation & Inspection
    # -------------------------------------------------------------

    def run_simulation_step(self, condition: Optional[SimulationCondition] = None) -> Dict[str, Any]:
        """Runs one deterministic simulation step through the standard ingestion pipeline."""
        if condition:
            self.simulator.set_condition(condition)
        batch, readings = self.simulator.step()

        # Ingest vibration batch through real pipeline
        batch_res = self.ingest_vibration_batch(batch)

        # Ingest scalar readings
        for r in readings:
            self.ingest_scalar_reading(r)

        return {
            "condition": self.simulator.current_condition.value,
            "batch_ingestion": batch_res,
            "scalar_readings": [r.model_dump() for r in readings],
        }

    def get_latest_asset_telemetry(self, asset_id: str) -> Dict[str, Any]:
        """Returns latest windows, operational features, and scalar readings for an asset."""
        asset = self.get_asset(asset_id)
        if not asset:
            raise ValueError(f"Asset '{asset_id}' not found.")

        asset_feats = [f for f in self.historical_features if f.asset_id == asset_id]
        latest_feat = asset_feats[-1] if asset_feats else None

        asset_windows = [w for w in self.recent_windows if w.asset_id == asset_id]
        latest_window = asset_windows[-1] if asset_windows else None

        sensors = self.list_sensors(asset_id)
        sensor_readings = {
            s.sensor_id: self.latest_scalar_readings.get(s.sensor_id).model_dump()
            for s in sensors
            if s.sensor_id in self.latest_scalar_readings
        }

        return {
            "asset_id": asset_id,
            "asset_name": asset.asset_name,
            "operating_status": asset.operating_status.value,
            "latest_feature": latest_feat.model_dump() if latest_feat else None,
            "latest_window": {
                "window_id": latest_window.window_id,
                "start_time": latest_window.start_time,
                "end_time": latest_window.end_time,
                "sample_count": latest_window.sample_count,
                "sample_rate_hz": latest_window.sample_rate_hz,
                "samples_preview": latest_window.samples[:64] if latest_window else [],
            } if latest_window else None,
            "sensor_readings": sensor_readings,
            "data_quality": self.quality_tracker.get_summary(),
        }

    def get_historical_features(self, asset_id: str, limit: int = 50) -> List[OperationalFeatureRecord]:
        feats = [f for f in self.historical_features if f.asset_id == asset_id]
        return feats[-limit:]

    def get_pipeline_health(self) -> PipelineHealth:
        q_summary = self.quality_tracker.get_summary()
        return PipelineHealth(
            registered_asset_count=len(self.assets),
            active_sensor_count=len(self.sensors),
            total_windows_extracted=len(self.recent_windows),
            total_quality_anomalies=q_summary.get("total_quality_events", 0),
            buffer_memory_bytes=self.buffer_manager.get_total_memory_usage_bytes(),
        )


# Global singleton instance
_TELEMETRY_SERVICE_INSTANCE: Optional[TelemetryService] = None


def get_telemetry_service() -> TelemetryService:
    global _TELEMETRY_SERVICE_INSTANCE
    if _TELEMETRY_SERVICE_INSTANCE is None:
        _TELEMETRY_SERVICE_INSTANCE = TelemetryService()
    return _TELEMETRY_SERVICE_INSTANCE
