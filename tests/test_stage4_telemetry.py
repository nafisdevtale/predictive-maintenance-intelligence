"""
Automated unit and integration tests for Stage 4A Real-Time Telemetry Infrastructure.
Verifies operational feature extraction, circular buffer sliding windows,
data quality tracking, deterministic simulator scenarios, and API endpoints.
"""

import numpy as np
import pytest
from starlette.testclient import TestClient

from app import app
from tests.auth_helpers import get_auth_headers
from src.telemetry.buffer import SensorWindowBuffer, TelemetryBufferManager
from src.telemetry.features import extract_operational_vibration_features, normalize_acceleration_samples
from src.telemetry.models import MeasurementType, QualityEventType, Sensor, SensorType, TelemetryBatch
from src.telemetry.quality import DataQualityTracker
from src.telemetry.service import get_telemetry_service
from src.telemetry.simulator import SimulationCondition, TelemetrySimulator


@pytest.fixture
def client():
    return TestClient(app, headers=get_auth_headers("ADMIN"))


# -------------------------------------------------------------
# 1. Operational Feature Extraction Tests
# -------------------------------------------------------------

def test_operational_feature_extraction_known_sine_wave():
    # 1 kHz sine wave sampled at 10 kHz, 2000 samples (0.2 seconds)
    # Amplitude A = 2.0 g -> RMS = 2.0 / sqrt(2) approx 1.414 g
    # Peak-to-peak = 4.0 g
    fs = 10000.0
    t = np.arange(2000) / fs
    sine_wave = 2.0 * np.sin(2.0 * np.pi * 1000.0 * t)

    features = extract_operational_vibration_features(sine_wave, sample_rate_hz=fs)

    assert abs(features.rms_g - (2.0 / np.sqrt(2))) < 0.05
    assert abs(features.peak_abs_g - 2.0) < 0.15
    assert abs(features.peak_to_peak_g - 4.0) < 0.25
    assert features.pearson_kurtosis >= 1.0
    assert features.crest_factor >= 1.0
    assert abs(features.dominant_frequency_hz - 1000.0) < 20.0
    assert abs(features.spectral_centroid_hz - 1000.0) < 50.0


def test_operational_features_insufficient_samples_rejection():
    bad_samples = np.array([1.0, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError) as exc:
        extract_operational_vibration_features(bad_samples, sample_rate_hz=1000.0)
    assert "insufficient samples" in str(exc.value).lower()


def test_acceleration_normalization_ms2_to_g():
    samples_ms2 = np.array([9.80665, 19.6133])
    normalized = normalize_acceleration_samples(samples_ms2, unit="m/s^2")
    assert np.allclose(normalized, np.array([1.0, 2.0]), atol=1e-4)


# -------------------------------------------------------------
# 2. Circular Buffer & Sliding Window Tests
# -------------------------------------------------------------

def test_circular_buffer_window_extraction():
    buf = SensorWindowBuffer(
        asset_id="ASSET-01",
        sensor_id="VIB-01",
        window_size_samples=100,
        overlap_ratio=0.5,
        max_buffer_samples=500,
    )

    batch1 = TelemetryBatch(
        batch_id="b1",
        asset_id="ASSET-01",
        sensor_id="VIB-01",
        sequence_number=1,
        sample_rate_hz=1000.0,
        sample_count=150,
        samples=[float(i) for i in range(150)],
        measurement_unit="g",
    )
    windows = buf.append_batch(batch1)

    assert len(windows) == 2
    assert windows[0].sample_count == 100
    assert windows[1].sample_count == 100
    assert windows[0].samples[0] == 0.0
    assert windows[1].samples[0] == 50.0  # 50% overlap


def test_circular_buffer_overflow_protection():
    buf = SensorWindowBuffer(
        asset_id="ASSET-01",
        sensor_id="VIB-02",
        window_size_samples=50,
        overlap_ratio=0.0,
        max_buffer_samples=100,
    )
    huge_batch = TelemetryBatch(
        batch_id="b_huge",
        asset_id="ASSET-01",
        sensor_id="VIB-02",
        sequence_number=1,
        sample_rate_hz=1000.0,
        sample_count=300,
        samples=[1.0] * 300,
        measurement_unit="g",
    )
    windows = buf.append_batch(huge_batch)
    assert len(buf._buffer) <= 100


# -------------------------------------------------------------
# 3. Data Quality Tracker Tests
# -------------------------------------------------------------

def test_data_quality_tracker_sequence_gaps_and_duplicates():
    tracker = DataQualityTracker()

    b1 = TelemetryBatch(
        batch_id="b1",
        sensor_id="s1",
        asset_id="a1",
        sequence_number=1,
        sample_rate_hz=1000.0,
        sample_count=2,
        samples=[0.1, 0.2],
        measurement_unit="g",
    )
    is_valid, ev1 = tracker.validate_batch(b1)
    assert is_valid is True
    assert ev1 is None

    # Duplicate batch
    is_valid_dup, dup_event = tracker.validate_batch(b1)
    assert is_valid_dup is False
    assert dup_event is not None
    assert dup_event.event_type == QualityEventType.DUPLICATE_BATCH

    # Sequence gap: jumps from 1 to 5
    b5 = TelemetryBatch(
        batch_id="b5",
        sensor_id="s1",
        asset_id="a1",
        sequence_number=5,
        sample_rate_hz=1000.0,
        sample_count=2,
        samples=[0.1, 0.2],
        measurement_unit="g",
    )
    is_valid_gap, gap_event = tracker.validate_batch(b5)
    assert gap_event is not None
    assert gap_event.event_type == QualityEventType.SEQUENCE_GAP


# -------------------------------------------------------------
# 4. Telemetry Simulator Scenarios
# -------------------------------------------------------------

def test_simulator_conditions():
    sim = TelemetrySimulator(asset_id="PUMP-01", sensor_id="PUMP-01-VIB-DE", sample_rate_hz=1000.0, seed=42)

    # Baseline
    sim.set_condition(SimulationCondition.STABLE_BASELINE)
    b_batch, _ = sim.step()
    b_rms = np.sqrt(np.mean(np.square(b_batch.samples)))

    # Increased amplitude
    sim.set_condition(SimulationCondition.INCREASED_AMPLITUDE)
    high_batch, _ = sim.step()
    high_rms = np.sqrt(np.mean(np.square(high_batch.samples)))

    assert high_rms > b_rms * 1.5

    # Disconnected condition
    sim.set_condition(SimulationCondition.SENSOR_DISCONNECTION)
    dc_batch, _ = sim.step()
    dc_rms = np.sqrt(np.mean(np.square(dc_batch.samples)))
    assert dc_rms < 0.01  # Low-noise flatline


# -------------------------------------------------------------
# 5. Telemetry API Endpoints
# -------------------------------------------------------------

def test_api_telemetry_assets_and_sensors(client):
    res = client.get("/api/v2/telemetry/assets")
    assert res.status_code == 200
    assets = res.json()
    assert isinstance(assets, list)
    assert len(assets) >= 1


def test_api_telemetry_batch_ingestion_and_pipeline_health(client):
    # Ingest batch
    payload = {
        "batch_id": "test_batch_001",
        "sensor_id": "ACCEL-PUMP-01-DE",
        "asset_id": "PUMP-01",
        "sequence_number": 1,
        "sample_rate_hz": 1000.0,
        "sample_count": 500,
        "measurement_unit": "g",
        "samples": [float(x) for x in np.sin(np.linspace(0, 20 * np.pi, 500))],
    }
    res = client.post("/api/v2/telemetry/vibration/batches", json=payload)
    assert res.status_code == 200
    assert res.json()["status"] == "accepted"

    # Check health
    health_res = client.get("/api/v2/telemetry/health")
    assert health_res.status_code == 200
    assert health_res.json()["status"] == "HEALTHY"


def test_api_telemetry_simulation_step(client):
    sim_res = client.post("/api/v2/telemetry/simulate?condition=INCREASED_AMPLITUDE")
    assert sim_res.status_code == 200
    data = sim_res.json()
    assert data["status"] == "success"
    assert "simulation_result" in data


# -------------------------------------------------------------
# 6. Stage 5B.3.2: Data Quality Summary Contract & Metrics Parity (F-03)
# -------------------------------------------------------------

def test_data_quality_summary_contracts_and_status_transitions():
    """F-03: Validates HEALTHY -> WARNING -> DEGRADED transitions and cumulative event counting."""
    tracker = DataQualityTracker()

    # Initial healthy state
    s0 = tracker.get_summary()
    assert s0["status"] == "HEALTHY"
    assert s0["total_quality_events"] == 0

    # Normal batch -> remains HEALTHY
    b1 = TelemetryBatch(
        batch_id="dq_b1",
        sensor_id="s1",
        asset_id="a1",
        sequence_number=1,
        sample_rate_hz=1000.0,
        sample_count=2,
        samples=[0.1, -0.1],
        measurement_unit="g",
    )
    ok, ev = tracker.validate_batch(b1)
    assert ok is True and ev is None
    s1 = tracker.get_summary()
    assert s1["status"] == "HEALTHY"
    assert s1["received_batches"] == 1
    assert s1["accepted_batches"] == 1
    assert s1["total_quality_events"] == 0

    # Duplicate batch -> WARNING, 1 total event (not double counted)
    ok_dup, _ = tracker.validate_batch(b1)
    assert ok_dup is False
    s2 = tracker.get_summary()
    assert s2["status"] == "WARNING"
    assert s2["duplicate_batches"] == 1
    assert s2["total_quality_events"] == 1

    # Sequence gap (1 -> 4, missing 2 & 3) -> sequence_gaps += 2, total_quality_events += 1
    b4 = TelemetryBatch(
        batch_id="dq_b4",
        sensor_id="s1",
        asset_id="a1",
        sequence_number=4,
        sample_rate_hz=1000.0,
        sample_count=2,
        samples=[0.2, -0.2],
        measurement_unit="g",
    )
    ok_gap, _ = tracker.validate_batch(b4)
    assert ok_gap is True
    s3 = tracker.get_summary()
    assert s3["sequence_gaps"] == 2
    assert s3["total_quality_events"] == 2

    # Out-of-order batch (seq 2 < expected 5) -> out_of_order_batches == 1, total_quality_events == 3
    b2_late = TelemetryBatch(
        batch_id="dq_b2_late",
        sensor_id="s1",
        asset_id="a1",
        sequence_number=2,
        sample_rate_hz=1000.0,
        sample_count=2,
        samples=[0.15, -0.15],
        measurement_unit="g",
    )
    ok_ooo, _ = tracker.validate_batch(b2_late)
    assert ok_ooo is True
    s4 = tracker.get_summary()
    assert s4["out_of_order_batches"] == 1
    assert s4["total_quality_events"] == 3
    assert s4["status"] == "WARNING"

    # Non-finite rejected batch -> DEGRADED, rejected_batches == 1, total_quality_events == 4
    b_nan = TelemetryBatch.model_construct(
        batch_id="dq_b_nan",
        asset_id="a1",
        sensor_id="s1",
        sequence_number=5,
        captured_at="2026-01-01T00:00:00Z",
        received_at="2026-01-01T00:00:00Z",
        sample_rate_hz=1000.0,
        measurement_unit="g",
        source_type="LIVE",
        sample_count=2,
        samples=[float("nan"), 0.1],
        schema_version="1.0.0",
    )
    ok_nan, _ = tracker.validate_batch(b_nan)
    assert ok_nan is False
    s5 = tracker.get_summary()
    assert s5["rejected_batches"] == 1
    assert s5["total_quality_events"] == 4
    assert s5["status"] == "DEGRADED"


def test_data_quality_truncation_preserves_cumulative_counts():
    """F-03: Bounded recent_quality_events history must never truncate cumulative total_quality_events."""
    tracker = DataQualityTracker(max_recent_events=5)
    seed = TelemetryBatch(
        batch_id="trunc_seed",
        sensor_id="s1",
        asset_id="a1",
        sequence_number=1,
        sample_rate_hz=1000.0,
        sample_count=2,
        samples=[0.1, 0.2],
        measurement_unit="g",
    )
    tracker.validate_batch(seed)

    # Emit 25 duplicate quality events
    for _ in range(25):
        tracker.validate_batch(seed)

    summary = tracker.get_summary()
    assert len(tracker.quality_events) == 5
    assert len(summary["recent_quality_events"]) == 5
    assert summary["duplicate_batches"] == 25
    assert summary["total_quality_events"] == 25
    assert summary["status"] == "WARNING"


def test_pipeline_health_and_metrics_agree_with_quality_tracker(client):
    """F-03: /api/v2/metrics total_quality_anomalies matches authoritative DataQualityTracker count."""
    dup_batch = {
        "batch_id": "metrics_sync_dup_001",
        "sensor_id": "ACCEL-PUMP-01-DE",
        "asset_id": "PUMP-01",
        "sequence_number": 999,
        "sample_rate_hz": 1000.0,
        "sample_count": 10,
        "measurement_unit": "g",
        "samples": [0.1] * 10,
    }
    client.post("/api/v2/telemetry/vibration/batches", json=dup_batch)
    client.post("/api/v2/telemetry/vibration/batches", json=dup_batch)  # Duplicate triggers event

    t_health = client.get("/api/v2/telemetry/health").json()
    m_res = client.get("/api/v2/metrics").json()
    latest = client.get("/api/v2/telemetry/assets/PUMP-01/latest").json()

    expected_total = t_health["data_quality"]["total_quality_events"]
    assert expected_total >= 1
    assert latest["data_quality"]["total_quality_events"] == expected_total
    assert latest["data_quality"]["status"] in ("WARNING", "DEGRADED")
    assert m_res["telemetry"]["total_quality_anomalies"] == expected_total
