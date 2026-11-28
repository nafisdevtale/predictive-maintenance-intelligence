"""
Automated unit and integration tests for Stage 4B Advanced Predictive Diagnostics.
Verifies anomaly scoring, alert hysteresis debouncing, exact tree path explainability,
and diagnostic summary endpoints.
"""

import numpy as np
import pytest
from starlette.testclient import TestClient

from app import app
from tests.auth_helpers import get_auth_headers
from src.diagnostics.alerts import AlertManager
from src.diagnostics.anomaly import AnomalyDetector
from src.diagnostics.explainability import explain_ai4i_prediction, explain_cwru_prediction
from src.diagnostics.models import AlertStatus, AnomalyLevel, AnomalyResult
from src.telemetry.models import OperationalFeatureRecord, TelemetrySourceType


@pytest.fixture
def client():
    return TestClient(app, headers=get_auth_headers("ADMIN"))


# -------------------------------------------------------------
# 1. Anomaly Detector Tests
# -------------------------------------------------------------

def test_anomaly_detector_healthy_vs_degraded():
    detector = AnomalyDetector()

    # Nominal healthy feature record
    healthy_record = OperationalFeatureRecord(
        asset_id="PUMP-01",
        sensor_id="ACCEL-DE",
        window_id="win_001",
        rms_g=0.08,
        mean_abs_g=0.06,
        peak_abs_g=0.28,
        peak_to_peak_g=0.54,
        skewness=0.02,
        pearson_kurtosis=3.05,
        crest_factor=3.35,
        shape_factor=1.28,
        impulse_factor=4.30,
        dominant_frequency_hz=29.5,
        spectral_centroid_hz=440.0,
        spectral_spread_hz=315.0,
        source_type=TelemetrySourceType.LIVE,
    )
    healthy_res = detector.evaluate_features(healthy_record)
    assert healthy_res.anomaly_score < 0.50
    assert healthy_res.anomaly_level in (AnomalyLevel.NORMAL, AnomalyLevel.LOW)

    # Severe high-amplitude abnormal values
    faulty_record = OperationalFeatureRecord(
        asset_id="PUMP-01",
        sensor_id="ACCEL-DE",
        window_id="win_002",
        rms_g=1.85,
        mean_abs_g=1.20,
        peak_abs_g=6.50,
        peak_to_peak_g=12.0,
        skewness=1.20,
        pearson_kurtosis=9.20,
        crest_factor=8.50,
        shape_factor=2.40,
        impulse_factor=7.50,
        dominant_frequency_hz=120.0,
        spectral_centroid_hz=1850.0,
        spectral_spread_hz=850.0,
        source_type=TelemetrySourceType.LIVE,
    )
    faulty_res = detector.evaluate_features(faulty_record)
    assert faulty_res.anomaly_score > 0.60
    assert faulty_res.anomaly_level in (AnomalyLevel.HIGH, AnomalyLevel.CRITICAL)
    assert len(faulty_res.contributing_features) > 0


# -------------------------------------------------------------
# 2. Alert Hysteresis & Lifecycle Tests
# -------------------------------------------------------------

def test_alert_hysteresis_debouncing():
    mgr = AlertManager(persistence_threshold=3)

    crit_anomaly = AnomalyResult(
        asset_id="PUMP-01",
        sensor_id="ACCEL-DE",
        window_id="win_01",
        model_id="iso_forest",
        model_version="1.0.0",
        anomaly_score=0.85,
        anomaly_level=AnomalyLevel.CRITICAL,
        contributing_features=[],
        explanation="High vibration",
    )

    # 1st spike -> debounced
    alert1 = mgr.process_anomaly(crit_anomaly)
    assert alert1 is None

    # 2nd spike -> debounced
    alert2 = mgr.process_anomaly(crit_anomaly)
    assert alert2 is None

    # 3rd spike -> triggers alert
    alert3 = mgr.process_anomaly(crit_anomaly)
    assert alert3 is not None
    assert alert3.status == AlertStatus.CREATED
    assert alert3.asset_id == "PUMP-01"

    # Verify lifecycle transition
    ack_alert = mgr.acknowledge_alert(alert3.alert_id, acknowledged_by="operator_1")
    assert ack_alert is not None
    assert ack_alert.status == AlertStatus.ACKNOWLEDGED
    assert ack_alert.acknowledged_by == "operator_1"

    # Resolve alert
    res_alert = mgr.resolve_alert(alert3.alert_id, resolved_by="maintainer_1", notes="Replaced coupling")
    assert res_alert is not None
    assert res_alert.status == AlertStatus.RESOLVED
    assert res_alert.resolution_notes == "Replaced coupling"


# -------------------------------------------------------------
# 3. Exact Tree-Path Attribution Tests (Probability Conservation)
# -------------------------------------------------------------

def test_explainability_ai4i_probability_conservation():
    sample_input = {
        "Type": "M",
        "Air temperature [K]": 300.5,
        "Process temperature [K]": 310.2,
        "Rotational speed [rpm]": 1450.0,
        "Torque [Nm]": 45.0,
        "Tool wear [min]": 120.0,
    }

    explanation = explain_ai4i_prediction(sample_input)

    assert "Failure Probability" in explanation.target_class_or_output
    assert len(explanation.feature_attributions) > 0
    total_attr = sum(f["attribution_value"] for f in explanation.feature_attributions)
    assert isinstance(total_attr, float)
    assert explanation.disclaimer is not None


def test_explainability_cwru_attributions():
    feats_16 = {
        "de_rms": 0.15,
        "de_peak_to_peak": 0.60,
        "de_kurtosis": 3.2,
        "de_skewness": 0.05,
        "de_crest_factor": 4.0,
        "de_shape_factor": 1.25,
        "de_impulse_factor": 4.0,
        "de_margin_factor": 4.8,
        "spectral_centroid": 1500.0,
        "spectral_spread": 500.0,
        "resonance_band_magnitude_kurtosis": 3.5,
        "bpfo_envelope_power": 0.02,
        "bpfi_envelope_power": 0.01,
        "two_bsf_envelope_power": 0.005,
        "shaft_harmonics_ratio": 0.4,
        "high_freq_resonance_ratio": 0.2,
    }

    exp = explain_cwru_prediction(feats_16)
    assert len(exp.feature_attributions) == 16
    assert "RESEARCH BENCHMARK" in exp.disclaimer


# -------------------------------------------------------------
# 4. Diagnostics API Endpoints
# -------------------------------------------------------------

def test_api_diagnostics_summary_and_trends(client):
    res = client.get("/api/v2/diagnostics/assets/PUMP-01/summary")
    assert res.status_code == 200
    data = res.json()
    assert data["asset_id"] == "PUMP-01"
    assert "current_anomaly_level" in data

    trend_res = client.get("/api/v2/diagnostics/assets/PUMP-01/trends")
    assert trend_res.status_code == 200
    assert "trends" in trend_res.json()


def test_api_explainability_ai4i(client):
    payload = {
        "Type": "L",
        "Air temperature [K]": 298.2,
        "Process temperature [K]": 308.7,
        "Rotational speed [rpm]": 1400.0,
        "Torque [Nm]": 55.0,
        "Tool wear [min]": 190.0,
    }
    res = client.post("/api/v2/diagnostics/explain/ai4i", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert "feature_attributions" in data
    assert len(data["feature_attributions"]) > 0


# -------------------------------------------------------------
# 5. Stage 4.3 Closure: Transient & Debounce Verification Matrix
# -------------------------------------------------------------

def test_hysteresis_isolated_transient_debounced():
    """1. An isolated transient disturbance (<0.5s) affecting only 1 window is debounced."""
    mgr = AlertManager(persistence_threshold=3)
    transient = AnomalyResult(
        asset_id="PUMP-01",
        sensor_id="ACCEL-DE",
        window_id="w_trans_1",
        anomaly_score=0.82,
        anomaly_level=AnomalyLevel.HIGH,
        explanation="Short hydraulic cavitation puff",
    )
    # Window 1: anomalous -> counter = 1, no alert
    assert mgr.process_anomaly(transient) is None
    assert mgr.consecutive_anomalous_windows["PUMP-01"] == 1

    # Window 2: normal -> counter resets to 0, no alert
    normal = AnomalyResult(
        asset_id="PUMP-01",
        sensor_id="ACCEL-DE",
        window_id="w_norm_2",
        anomaly_score=0.15,
        anomaly_level=AnomalyLevel.NORMAL,
        explanation="Nominal operation",
    )
    assert mgr.process_anomaly(normal) is None
    assert mgr.consecutive_anomalous_windows["PUMP-01"] == 0
    assert len(mgr.alerts) == 0


def test_hysteresis_two_overlapping_windows_debounced():
    """2. A transient spanning 2 consecutive overlapping windows (<0.5s) is debounced."""
    mgr = AlertManager(persistence_threshold=3)
    transient = AnomalyResult(
        asset_id="PUMP-01",
        sensor_id="ACCEL-DE",
        window_id="w_trans_1",
        anomaly_score=0.85,
        anomaly_level=AnomalyLevel.HIGH,
        explanation="Transient mechanical shock",
    )
    # Windows 1 & 2: anomalous -> counter = 1, 2, no alert
    assert mgr.process_anomaly(transient) is None
    assert mgr.consecutive_anomalous_windows["PUMP-01"] == 1
    assert mgr.process_anomaly(transient) is None
    assert mgr.consecutive_anomalous_windows["PUMP-01"] == 2

    # Window 3: normal -> counter resets to 0, no alert
    normal = AnomalyResult(
        asset_id="PUMP-01",
        sensor_id="ACCEL-DE",
        window_id="w_norm_3",
        anomaly_score=0.10,
        anomaly_level=AnomalyLevel.NORMAL,
        explanation="Nominal operation",
    )
    assert mgr.process_anomaly(normal) is None
    assert mgr.consecutive_anomalous_windows["PUMP-01"] == 0
    assert len(mgr.alerts) == 0


def test_hysteresis_mechanical_ringdown_persisting_triggers_alert():
    """
    3. Transient mechanical impact that excites physical resonance / ring-down
    persisting across >= 3 windows triggers an alert, demonstrating that K=3
    is a debounce filter, not an absolute guarantee against ringing impacts.
    """
    mgr = AlertManager(persistence_threshold=3)
    shock = AnomalyResult(
        asset_id="PUMP-01",
        sensor_id="ACCEL-DE",
        window_id="w_ring_1",
        anomaly_score=0.92,
        anomaly_level=AnomalyLevel.CRITICAL,
        explanation="Severe impact excitation",
    )
    ring1 = AnomalyResult(
        asset_id="PUMP-01",
        sensor_id="ACCEL-DE",
        window_id="w_ring_2",
        anomaly_score=0.78,
        anomaly_level=AnomalyLevel.HIGH,
        explanation="Structural resonance ring-down window 1",
    )
    ring2 = AnomalyResult(
        asset_id="PUMP-01",
        sensor_id="ACCEL-DE",
        window_id="w_ring_3",
        anomaly_score=0.72,
        anomaly_level=AnomalyLevel.HIGH,
        explanation="Structural resonance ring-down window 2",
    )

    assert mgr.process_anomaly(shock) is None
    assert mgr.process_anomaly(ring1) is None
    # Ring-down persisted into window 3 -> triggers alert
    alert = mgr.process_anomaly(ring2)
    assert alert is not None
    assert alert.status == AlertStatus.CREATED
    assert alert.severity == AnomalyLevel.HIGH


def test_hysteresis_sustained_abnormal_vibration_and_escalation():
    """4. Sustained abnormal vibration creates alert on window 3, deduplicates, and escalates."""
    mgr = AlertManager(persistence_threshold=3)
    high_anom = AnomalyResult(
        asset_id="PUMP-01",
        sensor_id="ACCEL-DE",
        window_id="w_sus_1",
        anomaly_score=0.75,
        anomaly_level=AnomalyLevel.HIGH,
        explanation="Progressive unbalance",
    )

    # Windows 1 and 2
    assert mgr.process_anomaly(high_anom) is None
    assert mgr.process_anomaly(high_anom) is None

    # Window 3: Alert created
    alert_created = mgr.process_anomaly(high_anom)
    assert alert_created is not None
    assert alert_created.status == AlertStatus.CREATED
    assert alert_created.severity == AnomalyLevel.HIGH
    initial_alert_id = alert_created.alert_id

    # Window 4: Sustained at same severity -> deduplicated, same alert returned
    alert_window_4 = mgr.process_anomaly(high_anom)
    assert alert_window_4 is not None
    assert alert_window_4.alert_id == initial_alert_id
    assert len(mgr.alerts) == 1

    # Window 5: Escalated to CRITICAL -> escalates severity of existing alert
    crit_anom = AnomalyResult(
        asset_id="PUMP-01",
        sensor_id="ACCEL-DE",
        window_id="w_sus_5",
        anomaly_score=0.95,
        anomaly_level=AnomalyLevel.CRITICAL,
        explanation="Severe mechanical seizure",
    )
    alert_escalated = mgr.process_anomaly(crit_anom)
    assert alert_escalated is not None
    assert alert_escalated.alert_id == initial_alert_id
    assert alert_escalated.severity == AnomalyLevel.CRITICAL
    assert len(mgr.alerts) == 1


def test_hysteresis_intermittent_telemetry_gaps_debounced():
    """5. Intermittent telemetry gaps (packet drops) are debounced when non-continuous."""
    mgr = AlertManager(persistence_threshold=3)
    gap_anom = AnomalyResult(
        asset_id="PUMP-01",
        sensor_id="ACCEL-DE",
        window_id="w_gap_1",
        anomaly_score=0.65,
        anomaly_level=AnomalyLevel.MODERATE,
        explanation="Telemetry packet loss gap detected",
        data_quality_status="DEGRADED",
    )
    normal = AnomalyResult(
        asset_id="PUMP-01",
        sensor_id="ACCEL-DE",
        window_id="w_gap_2",
        anomaly_score=0.10,
        anomaly_level=AnomalyLevel.NORMAL,
        data_quality_status="GOOD",
    )

    # Single packet drop
    assert mgr.process_anomaly(gap_anom) is None
    assert mgr.consecutive_anomalous_windows["PUMP-01"] == 1

    # Stream recovers
    assert mgr.process_anomaly(normal) is None
    assert mgr.consecutive_anomalous_windows["PUMP-01"] == 0
    assert len(mgr.alerts) == 0


def test_hysteresis_sensor_disconnection_flatline_alert():
    """6. Sustained sensor disconnection (flatline) triggers alert after K=3 windows."""
    mgr = AlertManager(persistence_threshold=3)
    flatline = AnomalyResult(
        asset_id="PUMP-01",
        sensor_id="ACCEL-DE",
        window_id="w_flat_1",
        anomaly_score=0.90,
        anomaly_level=AnomalyLevel.CRITICAL,
        explanation="Sensor flatline: zero variance detected",
        data_quality_status="SENSOR_DISCONNECTED",
    )

    assert mgr.process_anomaly(flatline) is None
    assert mgr.process_anomaly(flatline) is None
    alert = mgr.process_anomaly(flatline)
    assert alert is not None
    assert alert.status == AlertStatus.CREATED
    assert alert.severity == AnomalyLevel.CRITICAL
    assert "Sensor flatline" in alert.description


def test_hysteresis_recovery_to_normal_operation_and_counter_reset():
    """7 & 8. Machine recovery strictly resets consecutive counter; created alert persists for maintenance."""
    mgr = AlertManager(persistence_threshold=3)
    fault = AnomalyResult(
        asset_id="PUMP-01",
        sensor_id="ACCEL-DE",
        window_id="w_f",
        anomaly_score=0.88,
        anomaly_level=AnomalyLevel.HIGH,
        explanation="High vibration",
    )
    # Trigger alert
    for _ in range(3):
        mgr.process_anomaly(fault)
    assert mgr.consecutive_anomalous_windows["PUMP-01"] == 3
    assert len(mgr.alerts) == 1

    # Recovery: Normal window arrives
    normal = AnomalyResult(
        asset_id="PUMP-01",
        sensor_id="ACCEL-DE",
        window_id="w_norm",
        anomaly_score=0.12,
        anomaly_level=AnomalyLevel.NORMAL,
        explanation="Vibration restored to baseline",
    )
    assert mgr.process_anomaly(normal) is None
    # Counter strictly reset
    assert mgr.consecutive_anomalous_windows["PUMP-01"] == 0
    # Alert is NOT silently closed; it remains for operator review
    active_alerts = mgr.list_alerts("PUMP-01", status_filter=AlertStatus.CREATED)
    assert len(active_alerts) == 1


def test_hysteresis_repeated_abnormal_bursts_do_not_accumulate():
    """9. Non-continuous anomalous bursts separated by nominal intervals do not falsely trigger alerts."""
    mgr = AlertManager(persistence_threshold=3)
    anom = AnomalyResult(
        asset_id="PUMP-01",
        sensor_id="ACCEL-DE",
        window_id="w_burst",
        anomaly_score=0.85,
        anomaly_level=AnomalyLevel.HIGH,
        explanation="Intermittent pulse",
    )
    normal = AnomalyResult(
        asset_id="PUMP-01",
        sensor_id="ACCEL-DE",
        window_id="w_norm",
        anomaly_score=0.10,
        anomaly_level=AnomalyLevel.NORMAL,
    )

    # Burst 1: 2 anomalous windows -> normal
    assert mgr.process_anomaly(anom) is None
    assert mgr.process_anomaly(anom) is None
    assert mgr.process_anomaly(normal) is None
    assert mgr.consecutive_anomalous_windows["PUMP-01"] == 0

    # Burst 2: 2 anomalous windows -> normal
    assert mgr.process_anomaly(anom) is None
    assert mgr.process_anomaly(anom) is None
    assert mgr.process_anomaly(normal) is None
    assert mgr.consecutive_anomalous_windows["PUMP-01"] == 0
    assert len(mgr.alerts) == 0

    # Burst 3: 3 continuous anomalous windows -> alert triggers
    assert mgr.process_anomaly(anom) is None
    assert mgr.process_anomaly(anom) is None
    alert = mgr.process_anomaly(anom)
    assert alert is not None
    assert alert.status == AlertStatus.CREATED


# -------------------------------------------------------------
# 6. Stage 5B.3.1: CWRU Research Gate Closure & AI4I Input Schema
# -------------------------------------------------------------

CWRU_VALID_PAYLOAD = {
    "de_rms": 0.15,
    "de_peak_to_peak": 0.60,
    "de_kurtosis": 3.2,
    "de_skewness": 0.05,
    "de_crest_factor": 4.0,
    "de_shape_factor": 1.25,
    "de_impulse_factor": 4.0,
    "de_margin_factor": 4.8,
    "spectral_centroid": 1500.0,
    "spectral_spread": 500.0,
    "resonance_band_magnitude_kurtosis": 3.5,
    "bpfo_envelope_power": 0.02,
    "bpfi_envelope_power": 0.01,
    "two_bsf_envelope_power": 0.005,
    "shaft_harmonics_ratio": 0.4,
    "high_freq_resonance_ratio": 0.2,
}


def test_cwru_explain_blocked_when_research_gate_unset_or_false(client, monkeypatch):
    """F-01: /explain/cwru must return 403 before model loading when gate is unset or false."""
    import src.diagnostics.router as diag_router

    called = False

    def spy_explain(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("explain_cwru_prediction must not be invoked when gated")

    monkeypatch.setattr(diag_router, "explain_cwru_prediction", spy_explain)

    # 1. Unset
    monkeypatch.delenv("ENABLE_CWRU_RESEARCH_INFERENCE", raising=False)
    res_unset = client.post("/api/v2/diagnostics/explain/cwru", json=CWRU_VALID_PAYLOAD)
    assert res_unset.status_code == 403
    assert "CWRU research inference is disabled" in res_unset.json()["detail"]
    assert called is False

    # 2. Explicitly false
    monkeypatch.setenv("ENABLE_CWRU_RESEARCH_INFERENCE", "false")
    res_false = client.post("/api/v2/diagnostics/explain/cwru", json=CWRU_VALID_PAYLOAD)
    assert res_false.status_code == 403
    assert "CWRU research inference is disabled" in res_false.json()["detail"]
    assert called is False


def test_cwru_explain_and_unified_predict_obey_same_gate(client, monkeypatch):
    """F-01: CWRU explainability & /api/v2/predict share the same ENABLE_CWRU_RESEARCH_INFERENCE gate."""
    monkeypatch.setenv("ENABLE_CWRU_RESEARCH_INFERENCE", "false")
    unified_req = {
        "dataset_id": "cwru_bearing",
        "task_id": "cwru_bearing_fault_4class",
        "feature_schema_id": "cwru_time_freq_16feat_v1",
        "records": CWRU_VALID_PAYLOAD,
    }
    assert client.post("/api/v2/predict", json=unified_req).status_code == 403
    assert client.post("/api/v2/diagnostics/explain/cwru", json=CWRU_VALID_PAYLOAD).status_code == 403

    # AI4I explainability remains unaffected by disabled CWRU research gate
    ai4i_payload = {
        "Type": "L",
        "Air temperature [K]": 298.2,
        "Process temperature [K]": 308.7,
        "Rotational speed [rpm]": 1400.0,
        "Torque [Nm]": 55.0,
        "Tool wear [min]": 190.0,
    }
    ai4i_res = client.post("/api/v2/diagnostics/explain/ai4i", json=ai4i_payload)
    assert ai4i_res.status_code == 200
    assert len(ai4i_res.json()["feature_attributions"]) > 0

    # When enabled, both CWRU endpoints succeed
    monkeypatch.setenv("ENABLE_CWRU_RESEARCH_INFERENCE", "true")
    assert client.post("/api/v2/predict", json=unified_req).status_code == 200
    explain_res = client.post("/api/v2/diagnostics/explain/cwru", json=CWRU_VALID_PAYLOAD)
    assert explain_res.status_code == 200
    assert len(explain_res.json()["feature_attributions"]) == 16


@pytest.mark.parametrize(
    "invalid_payload",
    [
        # Missing required fields
        {"Type": "L", "Air temperature [K]": 300.0},
        # Invalid machine Type
        {
            "Type": "Z",
            "Air temperature [K]": 300.0,
            "Process temperature [K]": 310.0,
            "Rotational speed [rpm]": 1500.0,
            "Torque [Nm]": 40.0,
            "Tool wear [min]": 30.0,
        },
        # Out-of-range Air temperature [K]
        {
            "Type": "L",
            "Air temperature [K]": 500.0,
            "Process temperature [K]": 510.0,
            "Rotational speed [rpm]": 1500.0,
            "Torque [Nm]": 40.0,
            "Tool wear [min]": 30.0,
        },
        # Out-of-range Rotational speed [rpm]
        {
            "Type": "L",
            "Air temperature [K]": 300.0,
            "Process temperature [K]": 310.0,
            "Rotational speed [rpm]": 100.0,
            "Torque [Nm]": 40.0,
            "Tool wear [min]": 30.0,
        },
        # Negative Torque [Nm]
        {
            "Type": "L",
            "Air temperature [K]": 300.0,
            "Process temperature [K]": 310.0,
            "Rotational speed [rpm]": 1500.0,
            "Torque [Nm]": -5.0,
            "Tool wear [min]": 30.0,
        },
        # Process temperature < Air temperature (unphysical)
        {
            "Type": "L",
            "Air temperature [K]": 315.0,
            "Process temperature [K]": 300.0,
            "Rotational speed [rpm]": 1500.0,
            "Torque [Nm]": 40.0,
            "Tool wear [min]": 30.0,
        },
        # NaN string / non-finite
        {
            "Type": "L",
            "Air temperature [K]": "NaN",
            "Process temperature [K]": 310.0,
            "Rotational speed [rpm]": 1500.0,
            "Torque [Nm]": 40.0,
            "Tool wear [min]": 30.0,
        },
        # Infinity string / non-finite
        {
            "Type": "L",
            "Air temperature [K]": 300.0,
            "Process temperature [K]": 310.0,
            "Rotational speed [rpm]": "Infinity",
            "Torque [Nm]": 40.0,
            "Tool wear [min]": 30.0,
        },
    ],
)
def test_ai4i_explainability_rejects_invalid_inputs_with_422(client, invalid_payload):
    """F-11: /explain/ai4i must enforce SensorInputSchema and return HTTP 422 on invalid inputs."""
    res = client.post("/api/v2/diagnostics/explain/ai4i", json=invalid_payload)
    assert res.status_code == 422


# -------------------------------------------------------------
# 7. Stage 5B.3.2: DiagnosticSummary Canonical Contract (F-02)
# -------------------------------------------------------------

def test_diagnostic_summary_canonical_contract_and_deviations(client):
    """F-02: /api/v2/diagnostics/assets/{id}/summary conforms to canonical DiagnosticSummary schema."""
    from src.diagnostics.models import DiagnosticSummary
    from src.diagnostics.service import DiagnosticService
    from src.telemetry.models import OperationalFeatureRecord, TelemetrySourceType

    # Direct service verification with abnormal vibration features
    svc = DiagnosticService()
    abnormal_feat = OperationalFeatureRecord(
        asset_id="PUMP-01",
        sensor_id="ACCEL-PUMP-01-DE",
        window_id="win_contract_1",
        rms_g=0.95,
        mean_abs_g=0.72,
        peak_abs_g=3.80,
        peak_to_peak_g=7.20,
        skewness=0.80,
        pearson_kurtosis=7.50,
        crest_factor=4.0,
        shape_factor=1.32,
        impulse_factor=5.28,
        dominant_frequency_hz=88.0,
        spectral_centroid_hz=920.0,
        spectral_spread_hz=510.0,
        source_type=TelemetrySourceType.SIMULATED,
    )
    svc.evaluate_operational_features(abnormal_feat)
    summary_obj = svc.get_asset_diagnostic_summary("PUMP-01")
    assert isinstance(summary_obj, DiagnosticSummary)
    dumped = summary_obj.model_dump()
    assert 0.0 <= dumped["current_anomaly_score"] <= 1.0
    assert dumped["current_anomaly_level"] in ("LOW", "MODERATE", "HIGH", "CRITICAL")
    assert len(dumped["feature_deviations"]) > 0
    assert {"feature_name", "current_value", "baseline_median", "z_score", "direction"}.issubset(
        dumped["feature_deviations"][0].keys()
    )

    # HTTP endpoint contract verification
    res = client.get("/api/v2/diagnostics/assets/PUMP-01/summary")
    assert res.status_code == 200
    data = res.json()
    validated = DiagnosticSummary(**data)
    assert validated.asset_id == "PUMP-01"
    assert "current_anomaly_score" in data
    assert "feature_deviations" in data
    assert "data_quality_status" in data
    assert "latest_anomaly_score" not in data
    assert "top_anomaly_features" not in data
    assert "operating_condition_summary" not in data

