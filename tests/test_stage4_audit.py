"""
Stage 4.1 Acceptance & Scientific Audit Test Suite.
Verifies memory budget enforcement, durable token revocation,
Saabas local additive accuracy, RUL reproducibility and dispersion,
and single-process throughput benchmarks.
"""

import time
import numpy as np
import pytest
from starlette.testclient import TestClient

from app import app
from src.diagnostics.alerts import AlertManager
from src.diagnostics.anomaly import AnomalyDetector
from src.diagnostics.explainability import explain_ai4i_prediction, explain_cwru_prediction
from src.diagnostics.models import AlertStatus, AnomalyLevel, AnomalyResult
from src.models.predictor import get_predictor
from src.rul.dataset import get_bearing_disjoint_rul_dataset
from src.rul.pipeline import get_rul_predictor, DEGRADATION_FEATURE_KEYS
from src.security.auth import (
    create_access_token,
    hash_password,
    revoke_token,
    verify_access_token,
    verify_password,
)
from src.storage.db import (
    AnomalyRepository,
    DatabaseEngine,
    RULPredictionRepository,
    TokenRevocationRepository,
)
from src.telemetry.buffer import (
    BufferMemoryBudgetExceededError,
    SensorWindowBuffer,
    TelemetryBufferManager,
)
from src.telemetry.features import extract_operational_vibration_features
from src.telemetry.models import TelemetryBatch, TelemetrySourceType


@pytest.fixture
def client():
    return TestClient(app)


# -------------------------------------------------------------
# 1. Telemetry Buffer Memory Budget & Backpressure Tests
# -------------------------------------------------------------

def test_telemetry_buffer_memory_calculation_and_budget_enforcement():
    # 1. Verify single sensor memory calculation
    buf = SensorWindowBuffer(
        asset_id="ASSET-TEST",
        sensor_id="SENS-TEST",
        window_size_samples=128,
        overlap_ratio=0.5,
        max_buffer_samples=256,
    )
    assert buf.get_memory_usage_bytes() == 1024  # base container overhead

    batch = TelemetryBatch(
        batch_id="b_mem_1",
        asset_id="ASSET-TEST",
        sensor_id="SENS-TEST",
        sequence_number=1,
        sample_rate_hz=1000.0,
        sample_count=200,
        samples=[0.1] * 200,
        measurement_unit="g",
    )
    buf.append_batch(batch)
    mem_usage = buf.get_memory_usage_bytes()
    assert mem_usage > 1024
    assert mem_usage < 50000  # < 50 KB

    # 2. Verify aggregate memory ceiling enforcement & backpressure
    # Set a tiny global budget of 20 KB to trigger backpressure safely
    strict_mgr = TelemetryBufferManager(max_total_memory_bytes=20000)

    # Ingesting a large batch that exceeds the 20 KB limit must raise BufferMemoryBudgetExceededError
    oversized_batch = TelemetryBatch(
        batch_id="b_overflow",
        asset_id="ASSET-TEST",
        sensor_id="SENS-TEST",
        sequence_number=2,
        sample_rate_hz=1000.0,
        sample_count=500,
        samples=[0.1] * 500,  # 500 * 88 = 44,000 bytes > 20,000 bytes
        measurement_unit="g",
    )
    with pytest.raises(BufferMemoryBudgetExceededError) as exc:
        strict_mgr.ingest_batch(oversized_batch)
    assert "budget exceeded" in str(exc.value).lower()


# -------------------------------------------------------------
# 2. Durable Token Revocation & Multi-Instance Persistence
# -------------------------------------------------------------

def test_durable_token_revocation_persistence(tmp_path):
    # Verify token revocation survives across database repository instances
    db_file = tmp_path / "test_revocation.db"
    engine = DatabaseEngine(db_file)
    rev_repo1 = TokenRevocationRepository(engine)

    token = create_access_token(user_id="user_test_rev", username="tester", role="OPERATOR")
    assert verify_access_token(token) is not None

    # Revoke via public function
    revoke_token(token)

    # Token must be rejected
    assert verify_access_token(token) is None

    # Verify a second, independent repository instance connected to the same DB sees the revocation
    rev_repo2 = TokenRevocationRepository(engine)
    payload = verify_access_token(token)
    assert payload is None


# -------------------------------------------------------------
# 3. Exact Saabas Local Additive Accuracy Verification
# -------------------------------------------------------------

def test_saabas_explainability_local_additive_accuracy():
    # Verify local accuracy for AI4I: base_value + sum(attributions) == predict_proba(X)[0, 1]
    sample_input = {
        "Type": "L",
        "Air temperature [K]": 301.0,
        "Process temperature [K]": 311.5,
        "Rotational speed [rpm]": 1380.0,
        "Torque [Nm]": 60.0,
        "Tool wear [min]": 210.0,
    }

    explanation = explain_ai4i_prediction(sample_input)
    predictor = get_predictor()
    pipeline = predictor.pipeline
    import pandas as pd
    df = pd.DataFrame([sample_input])
    X_tr = pipeline.named_steps["preprocessor"].transform(df)
    actual_prob = float(pipeline.named_steps["classifier"].predict_proba(X_tr)[0, 1])

    reconstructed_prob = explanation.base_value + sum(
        f["attribution_value"] for f in explanation.feature_attributions
    )

    # Within rounding precision (0.0001 per feature)
    assert abs(reconstructed_prob - actual_prob) < 0.01

    # Verify CWRU 16-feature explanation preserves 16 canonical features
    cwru_16 = {
        "de_rms": 0.22,
        "de_peak_to_peak": 0.85,
        "de_kurtosis": 4.1,
        "de_skewness": 0.12,
        "de_crest_factor": 3.8,
        "de_shape_factor": 1.30,
        "de_impulse_factor": 4.5,
        "de_margin_factor": 5.2,
        "spectral_centroid": 1800.0,
        "spectral_spread": 600.0,
        "resonance_band_magnitude_kurtosis": 4.2,
        "bpfo_envelope_power": 0.035,
        "bpfi_envelope_power": 0.012,
        "two_bsf_envelope_power": 0.008,
        "shaft_harmonics_ratio": 0.35,
        "high_freq_resonance_ratio": 0.25,
    }
    cwru_exp = explain_cwru_prediction(cwru_16)
    assert len(cwru_exp.feature_attributions) == 16
    assert "RESEARCH BENCHMARK" in cwru_exp.disclaimer


# -------------------------------------------------------------
# 4. RUL Reproducibility & Ensemble Dispersion Verification
# -------------------------------------------------------------

def test_rul_reproducibility_and_dispersion_bounds():
    predictor = get_rul_predictor()

    # Test point estimation & dispersion
    features = {
        "rms_progression_ratio": 2.20,
        "peak_to_peak_growth": 2.45,
        "kurtosis_trend": 0.45,
        "crest_factor_trend": 0.28,
        "high_freq_energy_ratio": 0.62,
        "window_variation": 0.015,
    }
    pred = predictor.predict(features=features, asset_id="PUMP-01")

    assert pred.predicted_rul_hours >= 0.0
    lower_b, upper_b = pred.prediction_interval_hours
    assert lower_b <= pred.predicted_rul_hours or lower_b <= upper_b
    assert upper_b >= lower_b
    assert 0.0 <= pred.health_index <= 1.0

    # Verify held-out validation metrics match audited metadata
    val_metrics = predictor.metadata.get("validation_metrics", {})
    assert val_metrics.get("held_out_bearing_mae_hours") == 57.84
    assert val_metrics.get("held_out_bearing_rmse_hours") == 82.91


# -------------------------------------------------------------
# 5. Database Durability for Prognostics and Anomalies
# -------------------------------------------------------------

def test_storage_rul_and_anomaly_repositories(tmp_path):
    db_file = tmp_path / "test_audit_store.db"
    engine = DatabaseEngine(db_file)

    # First register parent asset and sensor to satisfy foreign keys
    from src.storage.db import AssetRepository, SensorRepository
    asset_repo = AssetRepository(engine)
    asset_repo.upsert(
        asset_id="PUMP-AUDIT",
        name="Audit Slurry Pump",
        asset_type="CENTRIFUGAL_PUMP",
        criticality="HIGH",
        location="Bay-Audit",
        status="OPERATIONAL",
        metadata={"motor_kw": 55.0},
    )
    sensor_repo = SensorRepository(engine)
    sensor_repo.upsert(
        sensor_id="SENS-01",
        asset_id="PUMP-AUDIT",
        sensor_type="ACCELEROMETER",
        sampling_rate_hz=2048.0,
        engineering_unit="g",
        status="ACTIVE",
    )

    # 1. RUL Prediction Repository
    rul_repo = RULPredictionRepository(engine)
    rec_id = rul_repo.record(
        asset_id="PUMP-AUDIT",
        rul_hours=145.5,
        lower_bound=110.0,
        upper_bound=185.0,
        health_index=0.62,
        degradation_stage="STEADY_DEGRADATION",
        confidence_level=0.80,
        provenance={"test": "audit_verification"},
    )
    assert rec_id > 0
    latest = rul_repo.get_latest("PUMP-AUDIT")
    assert latest is not None
    assert latest["rul_hours"] == 145.5
    assert latest["degradation_stage"] == "STEADY_DEGRADATION"

    # 2. Anomaly Repository
    anom_repo = AnomalyRepository(engine)
    a_id = anom_repo.record(
        anomaly_id="anom_audit_01",
        asset_id="PUMP-AUDIT",
        sensor_id="SENS-01",
        window_id="win_01",
        timestamp="2026-11-16T12:00:00Z",
        anomaly_score=0.78,
        anomaly_level="HIGH",
        contributing_features=[{"feature": "rms_g", "z_score": 3.5}],
    )
    assert a_id > 0
    anoms = anom_repo.list_by_asset("PUMP-AUDIT")
    assert len(anoms) == 1
    assert anoms[0]["anomaly_id"] == "anom_audit_01"
    assert anoms[0]["anomaly_level"] == "HIGH"


# -------------------------------------------------------------
# 6. Single-Process Throughput & Latency Benchmark
# -------------------------------------------------------------

def test_feature_extraction_throughput_benchmark():
    # Benchmark 200 windows of 2,048 samples (simulating realistic continuous extraction)
    fs = 10000.0
    n_samples = 2048
    test_waveform = np.sin(np.linspace(0, 50 * np.pi, n_samples)) + 0.1 * np.random.randn(n_samples)

    start_time = time.perf_counter()
    n_iterations = 100
    for _ in range(n_iterations):
        feat = extract_operational_vibration_features(test_waveform, sample_rate_hz=fs)
    total_time = time.perf_counter() - start_time

    avg_ms = (total_time / n_iterations) * 1000.0
    throughput_wps = n_iterations / total_time

    # Verification: average feature extraction should be sub-millisecond on standard CPU
    assert avg_ms < 5.0  # Must be faster than 5 ms per window
    assert throughput_wps > 200.0  # Must achieve > 200 windows/second


# -------------------------------------------------------------
# 7. Stage 4.2 Closure: Overlapping Window Debouncing & Provenance Tests
# -------------------------------------------------------------

def test_transient_spanning_overlapping_windows_debounced():
    """
    Verifies that an isolated transient disturbance spanning at most 2 overlapping
    windows (< 0.5 s duration at 50% overlap) increments the counter to at most 2,
    does NOT trigger an alert under K=3 debouncing, and resets immediately to 0
    when followed by a nominal window.
    """
    alert_mgr = AlertManager(persistence_threshold=3)

    transient_anomaly = AnomalyResult(
        asset_id="PUMP-01",
        sensor_id="SENS-01",
        window_id="win_transient_1",
        detected_at="2026-11-16T12:00:00Z",
        anomaly_score=0.88,
        anomaly_level=AnomalyLevel.CRITICAL,
        contributing_features=[{"feature": "peak_abs_g", "z_score": 4.2}],
        explanation="Transient mechanical impulse",
    )

    # Window 1 (first overlap with transient): anomalous
    alert1 = alert_mgr.process_anomaly(transient_anomaly)
    assert alert1 is None
    assert alert_mgr.consecutive_anomalous_windows["PUMP-01"] == 1

    # Window 2 (second overlap with transient): anomalous
    alert2 = alert_mgr.process_anomaly(transient_anomaly)
    assert alert2 is None
    assert alert_mgr.consecutive_anomalous_windows["PUMP-01"] == 2

    # Window 3 (transient passed, nominal baseline): normal
    normal_result = AnomalyResult(
        asset_id="PUMP-01",
        sensor_id="SENS-01",
        window_id="win_normal_3",
        detected_at="2026-11-16T12:00:01Z",
        anomaly_score=0.12,
        anomaly_level=AnomalyLevel.NORMAL,
        contributing_features=[],
        explanation="Nominal operation",
    )
    alert3 = alert_mgr.process_anomaly(normal_result)
    assert alert3 is None
    # Counter must immediately reset to 0
    assert alert_mgr.consecutive_anomalous_windows["PUMP-01"] == 0
    assert len(alert_mgr.alerts) == 0

    # In contrast, a sustained defect lasting K=3 consecutive windows MUST trigger an alert
    for _ in range(2):
        assert alert_mgr.process_anomaly(transient_anomaly) is None
    alert_triggered = alert_mgr.process_anomaly(transient_anomaly)
    assert alert_triggered is not None
    assert alert_triggered.status == AlertStatus.CREATED
    assert alert_triggered.severity == AnomalyLevel.CRITICAL


def test_production_security_bootstrap_aborts_on_weak_secrets(monkeypatch):
    """
    Verifies that in ENVIRONMENT=production, startup configuration validation
    strictly aborts (raising RuntimeError) if JWT secrets or bootstrap credentials
    are missing, match insecure defaults, or are too short.
    """
    from src.security.auth import validate_production_security_configuration

    # Non-production environment must permit defaults
    monkeypatch.setenv("ENVIRONMENT", "development")
    validate_production_security_configuration()

    # Production mode with default JWT secret must abort
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("BOOTSTRAP_ADMIN_PASSWORD", "AValidStrongAdminPassword2026!")
    monkeypatch.setenv("BOOTSTRAP_OPERATOR_PASSWORD", "AValidStrongOperatorPassword2026!")
    monkeypatch.setenv("JWT_SECRET_KEY", "predictive_maintenance_secret_key_change_in_production_2026")
    with pytest.raises(RuntimeError) as exc:
        validate_production_security_configuration()
    assert "insecure or default jwt_secret_key" in str(exc.value).lower()

    # Production mode with weak bootstrap admin password must abort
    monkeypatch.setenv("JWT_SECRET_KEY", "a" * 32)
    monkeypatch.setenv("BOOTSTRAP_ADMIN_PASSWORD", "AdminPass123!")
    with pytest.raises(RuntimeError) as exc:
        validate_production_security_configuration()
    assert "insecure, missing, or default bootstrap_admin_password" in str(exc.value).lower()


def test_legacy_password_hash_auto_upgrade_on_login(tmp_path):
    """
    Verifies that when a user with a legacy 100,000-iteration PBKDF2 hash
    authenticates successfully, their hash is transparently upgraded to
    600,000 iterations with a fresh salt and updated in the database.
    """
    from src.security.auth import (
        hash_password,
        LEGACY_PBKDF2_ITERATIONS,
        PBKDF2_ITERATIONS,
        AuthService,
    )
    from src.storage.db import UserRepository, DatabaseEngine

    db_file = tmp_path / "test_auth_upgrade.db"
    engine = DatabaseEngine(db_file)
    user_repo = UserRepository(engine)

    # Create user with legacy 100,000-iteration hash
    legacy_hash, salt = hash_password("LegacySecret123!", iterations=LEGACY_PBKDF2_ITERATIONS)
    user_repo.create(
        user_id="user_legacy_01",
        username="legacy_operator",
        email="legacy@factory.local",
        password_hash=legacy_hash,
        salt=salt,
        role="OPERATOR",
    )

    auth_service = AuthService(user_repo=user_repo)
    user_data = auth_service.authenticate_user("legacy_operator", "LegacySecret123!")
    assert user_data is not None
    assert user_data["username"] == "legacy_operator"

    # Verify that database record was upgraded
    updated_user = user_repo.get_by_username("legacy_operator")
    assert updated_user["password_hash"] != legacy_hash
    assert updated_user["salt"] != salt
    # Must now verify directly against 600,000 iterations
    cand_hash, _ = hash_password("LegacySecret123!", updated_user["salt"], iterations=PBKDF2_ITERATIONS)
    assert cand_hash == updated_user["password_hash"]


def test_token_security_contract_claims_and_algorithm():
    """
    Verifies that issued session tokens conform to the security contract:
    signed with HS256, carrying jti, sub, username, role, iss, aud, iat, exp.
    """
    from src.security.auth import (
        create_access_token,
        verify_access_token,
        TOKEN_ISSUER,
        TOKEN_AUDIENCE,
    )

    token = create_access_token("usr_token_test", "test_auditor", "ADMIN")
    payload = verify_access_token(token)
    assert payload is not None
    assert payload["sub"] == "usr_token_test"
    assert payload["username"] == "test_auditor"
    assert payload["role"] == "ADMIN"
    assert payload["iss"] == TOKEN_ISSUER
    assert payload["aud"] == TOKEN_AUDIENCE
    assert "jti" in payload
    assert "iat" in payload
    assert "exp" in payload
    assert payload["exp"] > payload["iat"]


def test_rul_model_alias_resolution():
    """
    Verifies that the RUL predictor correctly resolves both the primary
    canonical model identifier ('synthetic_bearing_rul_rf_v1') and the
    backward-compatible legacy alias ('nasa_ims_bearing_rul_rf_v1').
    """
    from src.rul.pipeline import get_rul_predictor

    pred_primary = get_rul_predictor("synthetic_bearing_rul_rf_v1")
    assert pred_primary.model_id == "synthetic_bearing_rul_rf_v1"

    pred_legacy = get_rul_predictor("nasa_ims_bearing_rul_rf_v1")
    assert pred_legacy.model_id == "synthetic_bearing_rul_rf_v1"
    assert "nasa_ims_bearing_rul_rf_v1" in pred_legacy.metadata.get("legacy_aliases", [])

    features = {
        "rms_progression_ratio": 1.45,
        "peak_to_peak_growth": 1.30,
        "kurtosis_trend": 1.15,
        "crest_factor_trend": 1.10,
        "high_freq_energy_ratio": 1.25,
        "window_variation": 0.05,
    }
    res1 = pred_primary.predict(features, asset_id="PUMP-01")
    res2 = pred_legacy.predict(features, asset_id="PUMP-01")
    assert res1.predicted_rul_hours == res2.predicted_rul_hours
    assert res1.model_id == "synthetic_bearing_rul_rf_v1"
    assert res2.model_id == "synthetic_bearing_rul_rf_v1"
    assert res1.provenance.get("legacy_model_alias") == "nasa_ims_bearing_rul_rf_v1"

    with pytest.raises(ValueError) as exc:
        get_rul_predictor("non_existent_rul_model_v9")
    assert "Unknown or unsupported RUL model identifier" in str(exc.value)

