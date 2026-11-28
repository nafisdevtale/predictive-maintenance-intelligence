"""
Unified Telemetry Service Orchestrator (Stage 4A / Stage 5B.3.6A.1).
Coordinates asset and sensor metadata, quality tracking, ring buffering,
sliding-window generation, operational feature extraction, and simulation.

Persistence boundaries:
- Durable (SQLite / PostgreSQL via repositories): assets, sensors, compact
  extracted OperationalFeatureRecord vectors, and ScalarReading values.
- Intentionally transient (process-local): sliding sample ring buffers,
  recent waveform preview windows, data-quality sequence trackers, and
  telemetry simulator state.
"""

from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

from src.storage.db import AssetRepository, SensorRepository, TelemetryRepository
from src.telemetry.buffer import TelemetryBufferManager
from src.telemetry.features import extract_operational_vibration_features
from src.telemetry.models import (
    Asset,
    AssetRegistrationRequest,
    AssetStatus,
    MeasurementType,
    OperationalFeatureRecord,
    PipelineHealth,
    ScalarReading,
    Sensor,
    SensorRegistrationRequest,
    SensorType,
    TelemetryBatch,
    VibrationWindow,
    utc_now_iso,
)
from src.telemetry.mqtt_adapter import MQTTTelemetryAdapter
from src.telemetry.quality import DataQualityTracker
from src.telemetry.simulator import SimulationCondition, TelemetrySimulator


_PROFILE_META_KEY = "_asset_profile"
_SENSORS_META_KEY = "_sensor_configs"


class TelemetryService:
    """
    Orchestrator for live and simulated machinery telemetry backed by durable
    asset, sensor, and compact feature/scalar persistence.
    """

    def __init__(self) -> None:
        # Local mirrors / transient caches
        self.assets: Dict[str, Asset] = {}
        self.sensors: Dict[str, Sensor] = {}
        self.asset_sensors: Dict[str, List[str]] = defaultdict(list)

        # Intentionally transient process-local signal processing buffers
        self.quality_tracker = DataQualityTracker()
        self.buffer_manager = TelemetryBufferManager()
        self.mqtt_adapter = MQTTTelemetryAdapter()

        self.latest_scalar_readings: Dict[str, ScalarReading] = {}
        self.historical_features: List[OperationalFeatureRecord] = []
        self.recent_windows: List[VibrationWindow] = []
        self.max_history = 500

        self.simulator = TelemetrySimulator()
        self._seeded_identities: Set[Tuple[str, str]] = set()

        # Prepare default templates in memory without writing to DB on FastAPI cold starts
        self._default_asset, self._default_sensors = self._build_default_templates()
        self.assets[self._default_asset.asset_id] = self._default_asset
        for sensor in self._default_sensors:
            self.sensors[sensor.sensor_id] = sensor
            if sensor.sensor_id not in self.asset_sensors[sensor.asset_id]:
                self.asset_sensors[sensor.asset_id].append(sensor.sensor_id)

    @staticmethod
    def _build_default_templates() -> Tuple[Asset, List[Sensor]]:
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
        return default_asset, [accel_de, temp_de, tach_motor]

    def _serialize_asset_metadata(
        self,
        asset: Asset,
        sensor_configs: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        payload = {
            k: v
            for k, v in dict(asset.metadata).items()
            if k not in (_PROFILE_META_KEY, _SENSORS_META_KEY)
        }
        payload[_PROFILE_META_KEY] = {
            "manufacturer": asset.manufacturer,
            "model_number": asset.model_number,
            "serial_number": asset.serial_number,
            "installation_date": asset.installation_date,
            "description": asset.description,
            "is_active": asset.is_active,
        }
        if sensor_configs:
            payload[_SENSORS_META_KEY] = sensor_configs
        return payload

    def _row_to_asset(self, row: Dict[str, Any]) -> Asset:
        raw_meta = dict(row.get("metadata") or {})
        profile = raw_meta.get(_PROFILE_META_KEY, {})
        clean_meta = {
            k: v
            for k, v in raw_meta.items()
            if k not in (_PROFILE_META_KEY, _SENSORS_META_KEY)
        }
        status_raw = str(row.get("status", AssetStatus.OPERATIONAL.value))
        try:
            op_status = AssetStatus(status_raw)
        except ValueError:
            op_status = AssetStatus.OPERATIONAL

        is_active = bool(profile.get("is_active", op_status != AssetStatus.OFFLINE))
        return Asset(
            asset_id=str(row["asset_id"]),
            asset_name=str(row["name"]),
            asset_type=str(row["asset_type"]),
            manufacturer=str(profile.get("manufacturer", "Industrial Systems Corp")),
            model_number=str(profile.get("model_number", "ISC-500")),
            serial_number=str(profile.get("serial_number", "SN-000000")),
            installation_date=str(profile.get("installation_date", row.get("created_at") or utc_now_iso())),
            location=str(row.get("location", "Bay-1")),
            description=str(profile.get("description", "")),
            operating_status=op_status,
            metadata=clean_meta,
            created_at=str(row.get("created_at") or utc_now_iso()),
            updated_at=str(row.get("updated_at") or utc_now_iso()),
            is_active=is_active,
        )

    def _row_to_sensor(
        self,
        row: Dict[str, Any],
        sensor_configs: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Sensor:
        sid = str(row["sensor_id"])
        if sensor_configs and sid in sensor_configs:
            try:
                return Sensor(**sensor_configs[sid])
            except Exception:
                pass

        st_raw = str(row.get("sensor_type", SensorType.ACCELEROMETER.value))
        try:
            s_type = SensorType(st_raw)
        except ValueError:
            s_type = SensorType.ACCELEROMETER

        m_map = {
            SensorType.ACCELEROMETER: MeasurementType.VIBRATION,
            SensorType.TEMPERATURE: MeasurementType.TEMPERATURE,
            SensorType.TACHOMETER: MeasurementType.ROTATIONAL_SPEED,
            SensorType.TORQUE: MeasurementType.TORQUE,
            SensorType.PRESSURE: MeasurementType.PRESSURE,
        }
        status_str = str(row.get("status", "ACTIVE")).upper()
        return Sensor(
            sensor_id=sid,
            asset_id=str(row["asset_id"]),
            sensor_name=sid,
            sensor_type=s_type,
            measurement_type=m_map.get(s_type, MeasurementType.VIBRATION),
            measurement_unit=str(row.get("engineering_unit", "g")),
            nominal_sampling_rate_hz=float(row.get("sampling_rate_hz", 2048.0)),
            enabled=status_str != "INACTIVE",
            created_at=str(row.get("created_at") or utc_now_iso()),
        )

    def _persist_asset_row(
        self,
        asset: Asset,
        sensor_configs: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        asset_repo = AssetRepository()
        if sensor_configs is None:
            existing_row = asset_repo.get(asset.asset_id)
            if existing_row:
                sensor_configs = (existing_row.get("metadata") or {}).get(_SENSORS_META_KEY)
        payload_meta = self._serialize_asset_metadata(asset, sensor_configs=sensor_configs)
        criticality = str(asset.metadata.get("criticality", "HIGH"))
        asset_repo.upsert(
            asset_id=asset.asset_id,
            name=asset.asset_name,
            asset_type=asset.asset_type,
            criticality=criticality,
            location=asset.location,
            status=asset.operating_status.value,
            metadata=payload_meta,
        )

    def ensure_default_assets_seeded(self) -> None:
        """
        Lazily seeds the baseline PUMP-01 asset and sensors in durable storage if
        never created yet. Does not recreate PUMP-01 if it was soft-deleted.
        """
        asset_repo = AssetRepository()
        identity = asset_repo.engine.target_identity()
        if identity in self._seeded_identities:
            return

        if asset_repo.get(self._default_asset.asset_id) is None:
            sensor_configs = {s.sensor_id: s.model_dump() for s in self._default_sensors}
            self._persist_asset_row(self._default_asset, sensor_configs=sensor_configs)
            sensor_repo = SensorRepository(engine=asset_repo.engine)
            for s in self._default_sensors:
                sensor_repo.upsert(
                    sensor_id=s.sensor_id,
                    asset_id=s.asset_id,
                    sensor_type=s.sensor_type.value,
                    sampling_rate_hz=s.nominal_sampling_rate_hz,
                    engineering_unit=s.measurement_unit,
                    status="ACTIVE" if s.enabled else "INACTIVE",
                )
        self._seeded_identities.add(identity)

    # -------------------------------------------------------------
    # Asset Management
    # -------------------------------------------------------------

    def register_asset(self, asset: Asset) -> Asset:
        self._persist_asset_row(asset)
        self.assets[asset.asset_id] = asset
        return asset

    def create_asset_from_request(self, req: AssetRegistrationRequest) -> Asset:
        self.ensure_default_assets_seeded()
        existing = self.get_asset(req.asset_id)
        if existing and existing.is_active:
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
        self.ensure_default_assets_seeded()
        row = AssetRepository().get(asset_id)
        if not row:
            return None
        asset = self._row_to_asset(row)
        self.assets[asset.asset_id] = asset
        if asset.is_active:
            return asset
        return None

    def list_assets(self, include_inactive: bool = False) -> List[Asset]:
        self.ensure_default_assets_seeded()
        rows = AssetRepository().list_all()
        assets = [self._row_to_asset(r) for r in rows]
        for a in assets:
            self.assets[a.asset_id] = a
        if include_inactive:
            return assets
        return [a for a in assets if a.is_active]

    def delete_asset(self, asset_id: str) -> bool:
        """Soft delete to preserve historical telemetry references."""
        self.ensure_default_assets_seeded()
        repo = AssetRepository()
        row = repo.get(asset_id)
        if not row:
            return False
        asset = self._row_to_asset(row)
        asset.is_active = False
        asset.operating_status = AssetStatus.OFFLINE
        asset.updated_at = utc_now_iso()
        self._persist_asset_row(asset)
        self.assets[asset_id] = asset
        return True

    # -------------------------------------------------------------
    # Sensor Management
    # -------------------------------------------------------------

    def register_sensor(self, sensor: Sensor) -> Sensor:
        self.ensure_default_assets_seeded()
        asset_repo = AssetRepository()
        parent_row = asset_repo.get(sensor.asset_id)
        if not parent_row:
            raise ValueError(f"Cannot register sensor for non-existent asset '{sensor.asset_id}'.")
        parent_asset = self._row_to_asset(parent_row)
        if not parent_asset.is_active:
            raise ValueError(f"Cannot register sensor for non-existent asset '{sensor.asset_id}'.")

        raw_meta = dict(parent_row.get("metadata") or {})
        sensor_configs = dict(raw_meta.get(_SENSORS_META_KEY) or {})
        sensor_configs[sensor.sensor_id] = sensor.model_dump()
        self._persist_asset_row(parent_asset, sensor_configs=sensor_configs)

        SensorRepository(engine=asset_repo.engine).upsert(
            sensor_id=sensor.sensor_id,
            asset_id=sensor.asset_id,
            sensor_type=sensor.sensor_type.value,
            sampling_rate_hz=sensor.nominal_sampling_rate_hz,
            engineering_unit=sensor.measurement_unit,
            status="ACTIVE" if sensor.enabled else "INACTIVE",
        )

        self.sensors[sensor.sensor_id] = sensor
        if sensor.sensor_id not in self.asset_sensors[sensor.asset_id]:
            self.asset_sensors[sensor.asset_id].append(sensor.sensor_id)
        return sensor

    def create_sensor_from_request(self, req: SensorRegistrationRequest) -> Sensor:
        self.ensure_default_assets_seeded()
        if self.get_sensor(req.sensor_id) is not None:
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
        self.ensure_default_assets_seeded()
        row = SensorRepository().get(sensor_id)
        if not row:
            return None
        parent_row = AssetRepository().get(str(row["asset_id"]))
        sensor_configs = (parent_row.get("metadata") or {}).get(_SENSORS_META_KEY) if parent_row else None
        sensor = self._row_to_sensor(row, sensor_configs=sensor_configs)
        self.sensors[sensor.sensor_id] = sensor
        return sensor

    def list_sensors(self, asset_id: Optional[str] = None) -> List[Sensor]:
        self.ensure_default_assets_seeded()
        asset_repo = AssetRepository()
        sensor_repo = SensorRepository(engine=asset_repo.engine)

        if asset_id:
            parent_row = asset_repo.get(asset_id)
            sensor_configs = (parent_row.get("metadata") or {}).get(_SENSORS_META_KEY) if parent_row else None
            rows = sensor_repo.list_by_asset(asset_id)
            sensors = [self._row_to_sensor(r, sensor_configs=sensor_configs) for r in rows]
        else:
            sensors = []
            for a_row in asset_repo.list_all():
                a_id = str(a_row["asset_id"])
                sensor_configs = (a_row.get("metadata") or {}).get(_SENSORS_META_KEY)
                for s_row in sensor_repo.list_by_asset(a_id):
                    sensors.append(self._row_to_sensor(s_row, sensor_configs=sensor_configs))

        for s in sensors:
            self.sensors[s.sensor_id] = s
        return sensors

    # -------------------------------------------------------------
    # Telemetry Ingestion & Windowing Pipeline
    # -------------------------------------------------------------

    def ingest_vibration_batch(self, batch: TelemetryBatch) -> Dict[str, Any]:
        """
        Validates quality, feeds transient sensor buffer, extracts compact operational
        features, persists features durably, and evaluates diagnostics.
        Raw waveform sample arrays are kept strictly transient and never stored in SQL.
        """
        self.ensure_default_assets_seeded()
        sensor = self.get_sensor(batch.sensor_id)
        if not sensor:
            raise ValueError(f"Sensor ID '{batch.sensor_id}' is not registered.")
        if sensor.asset_id != batch.asset_id:
            raise ValueError(f"Sensor '{batch.sensor_id}' does not belong to asset '{batch.asset_id}'.")

        is_valid, quality_event = self.quality_tracker.validate_batch(batch)
        if not is_valid:
            return {
                "status": "rejected",
                "batch_id": batch.batch_id,
                "reason": quality_event.message if quality_event else "Validation failed",
                "windows_generated": 0,
                "features_extracted": 0,
            }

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
        telemetry_repo = TelemetryRepository()
        q_flag = quality_event.event_type.value if quality_event else "GOOD"

        for win in windows:
            feat = extract_operational_vibration_features(
                samples=win.samples,
                sample_rate_hz=win.sample_rate_hz,
                asset_id=win.asset_id,
                sensor_id=win.sensor_id,
                window_id=win.window_id,
                source_type=win.source_type,
            )
            telemetry_repo.record_feature(
                sensor_id=feat.sensor_id,
                asset_id=feat.asset_id,
                timestamp=feat.timestamp,
                features=feat.model_dump(),
                data_quality_flag=q_flag,
            )
            new_features.append(feat)
            self.historical_features.append(feat)
            self.recent_windows.append(win)

            try:
                from src.diagnostics.service import get_diagnostic_service
                diag_svc = get_diagnostic_service()
                diag_svc.evaluate_operational_features(feat)
            except Exception:
                pass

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
        self.ensure_default_assets_seeded()
        sensor = self.get_sensor(reading.sensor_id)
        if not sensor:
            raise ValueError(f"Sensor ID '{reading.sensor_id}' is not registered.")
        TelemetryRepository().record_feature(
            sensor_id=reading.sensor_id,
            asset_id=reading.asset_id,
            timestamp=reading.timestamp,
            features={"record_type": "SCALAR_READING", **reading.model_dump()},
            data_quality_flag=reading.source_type.value,
        )
        self.latest_scalar_readings[reading.sensor_id] = reading
        return reading

    # -------------------------------------------------------------
    # Simulation & Inspection
    # -------------------------------------------------------------

    def run_simulation_step(self, condition: Optional[SimulationCondition] = None) -> Dict[str, Any]:
        """Runs one deterministic simulation step through the standard ingestion pipeline."""
        self.ensure_default_assets_seeded()
        if condition:
            self.simulator.set_condition(condition)
        batch, readings = self.simulator.step()

        batch_res = self.ingest_vibration_batch(batch)
        for r in readings:
            self.ingest_scalar_reading(r)

        return {
            "condition": self.simulator.current_condition.value,
            "batch_ingestion": batch_res,
            "scalar_readings": [r.model_dump() for r in readings],
        }

    def get_latest_asset_telemetry(self, asset_id: str) -> Dict[str, Any]:
        """Returns latest operational features and scalar readings from durable storage plus transient window preview."""
        asset = self.get_asset(asset_id)
        if not asset:
            raise ValueError(f"Asset '{asset_id}' not found.")

        sensors = self.list_sensors(asset_id)
        recent_rows = TelemetryRepository().get_recent(asset_id, limit=200)

        latest_feat: Optional[OperationalFeatureRecord] = None
        scalar_by_sensor: Dict[str, Dict[str, Any]] = {}
        for row in recent_rows:
            feats = row.get("features") or {}
            if feats.get("record_type") == "SCALAR_READING":
                sid = str(feats.get("sensor_id") or row.get("sensor_id"))
                if sid not in scalar_by_sensor:
                    clean_scalar = {k: v for k, v in feats.items() if k != "record_type"}
                    scalar_by_sensor[sid] = ScalarReading(**clean_scalar).model_dump()
            elif latest_feat is None and "rms_g" in feats:
                latest_feat = OperationalFeatureRecord(**feats)

        # Fallback to process-local scalar cache only if absent from durable rows
        for s in sensors:
            if s.sensor_id not in scalar_by_sensor and s.sensor_id in self.latest_scalar_readings:
                scalar_by_sensor[s.sensor_id] = self.latest_scalar_readings[s.sensor_id].model_dump()

        asset_windows = [w for w in self.recent_windows if w.asset_id == asset_id]
        latest_window = asset_windows[-1] if asset_windows else None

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
            "sensor_readings": scalar_by_sensor,
            "data_quality": self.quality_tracker.get_summary(),
        }

    def get_historical_features(self, asset_id: str, limit: int = 50) -> List[OperationalFeatureRecord]:
        self.ensure_default_assets_seeded()
        rows = TelemetryRepository().get_recent(asset_id, limit=max(limit * 4, 200))
        extracted: List[OperationalFeatureRecord] = []
        for row in rows:
            feats = row.get("features") or {}
            if feats.get("record_type") == "SCALAR_READING":
                continue
            if "rms_g" in feats:
                extracted.append(OperationalFeatureRecord(**feats))
                if len(extracted) >= limit:
                    break
        extracted.reverse()
        return extracted

    def get_pipeline_health(self) -> PipelineHealth:
        """
        Returns pipeline health metrics without mutating durable storage:
        - registered_asset_count / active_sensor_count reflect durable storage when reachable.
        - total_windows_extracted / total_quality_anomalies / buffer_memory_bytes are
          process-local transient processing metrics.
        """
        q_summary = self.quality_tracker.get_summary()
        asset_count = len(self.assets)
        sensor_count = len(self.sensors)
        try:
            asset_repo = AssetRepository()
            durable_assets = asset_repo.list_all()
            if durable_assets:
                sensor_repo = SensorRepository(engine=asset_repo.engine)
                asset_count = len(durable_assets)
                sensor_count = sum(len(sensor_repo.list_by_asset(str(a["asset_id"]))) for a in durable_assets)
        except Exception:
            pass
        return PipelineHealth(
            registered_asset_count=asset_count,
            active_sensor_count=sensor_count,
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
