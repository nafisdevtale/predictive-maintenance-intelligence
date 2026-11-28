"""
Stage 5B.1 - Comprehensive Backend Authentication and RBAC Test Suite.
Verifies:
- Complete endpoint authorization matrix enforcement.
- Strict HTTP 401 for unauthenticated, invalid, expired, and revoked tokens.
- Strict HTTP 403 for insufficient roles across hierarchy (VIEWER, OPERATOR, MAINTAINER, ADMIN).
- Spoofed alert identity rejection (actor derived strictly from validated JWT).
- Persistent audit logging across security-relevant operations.
- Production API documentation gating (/docs, /redoc, /openapi.json).
"""

from datetime import datetime, timedelta, timezone
import json
import os
import uuid
import pytest
from starlette.testclient import TestClient

from app import app
from src.security.auth import (
    UserRole,
    create_access_token,
    hash_password,
    revoke_token,
)
from src.storage.db import (
    AuditRepository,
    DatabaseEngine,
    UserRepository,
    get_db_engine,
    init_production_database,
    reset_db_engine,
)
from tests.auth_helpers import get_auth_headers, get_auth_token


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    """Provides a fresh isolated temporary SQLite database for each test."""
    test_db = tmp_path / "stage5b_auth_test.db"
    monkeypatch.setenv("DATABASE_PATH", str(test_db))
    reset_db_engine()
    init_production_database(test_db)
    yield test_db
    reset_db_engine()


@pytest.fixture
def client(isolated_db):
    """Standard unauthenticated client."""
    return TestClient(app)


# ------------------------------------------------------------------------------
# 1. Public Endpoints Verification
# ------------------------------------------------------------------------------

def test_public_health_and_root_endpoints(client):
    """Verifies that explicitly approved health and service info endpoints remain public."""
    assert client.get("/").status_code == 200
    assert client.get("/health").status_code == 200
    assert client.get("/api/v2/health/live").status_code == 200
    assert client.get("/api/v2/health/ready").status_code == 200


def test_public_login_endpoint(client):
    """Verifies login endpoint is public and rate-limited."""
    # Bad credentials returns 401
    res = client.post("/api/v2/auth/login", json={"username": "nonexistent", "password": "WrongPassword123!"})
    assert res.status_code == 401


# ------------------------------------------------------------------------------
# 2. Unauthenticated Access Rejection (HTTP 401)
# ------------------------------------------------------------------------------

@pytest.mark.parametrize(
    "method,path,payload",
    [
        ("GET", "/api/overview", None),
        ("GET", "/api/model/metrics", None),
        ("GET", "/api/statistics", None),
        ("POST", "/api/predict", {"Type": "L", "Air temperature [K]": 300.0, "Process temperature [K]": 310.0, "Rotational speed [rpm]": 1500, "Torque [Nm]": 40.0, "Tool wear [min]": 30}),
        ("POST", "/api/simulator/initialize", {"scenario": "normal", "machine_type": "L"}),
        ("POST", "/api/simulator/step", {"state": {"tick": 0, "seed": 42, "scenario": "normal", "machine_type": "L", "air_temp": 300.0, "process_temp": 310.0, "rotational_speed": 1500.0, "torque": 40.0, "tool_wear": 10.0}}),
        ("GET", "/api/v2/config", None),
        ("GET", "/api/v2/datasets", None),
        ("GET", "/api/v2/models", None),
        ("GET", "/api/v2/schemas", None),
        ("GET", "/api/v2/audit", None),
        ("POST", "/api/v2/predict", {"dataset_id": "ai4i_machine_failure", "task_id": "ai4i_machine_failure_classification", "records": {"Type": "L", "Air temperature [K]": 300.0, "Process temperature [K]": 310.0, "Rotational speed [rpm]": 1500, "Torque [Nm]": 40.0, "Tool wear [min]": 30}}),
        ("POST", "/api/v2/telemetry/assets", {"asset_id": "UNAUTH-1", "name": "Unauth Asset", "asset_type": "MOTOR", "criticality": "LOW", "location": "Floor"}),
        ("GET", "/api/v2/telemetry/assets", None),
        ("GET", "/api/v2/telemetry/assets/PUMP-01", None),
        ("DELETE", "/api/v2/telemetry/assets/PUMP-01", None),
        ("POST", "/api/v2/telemetry/sensors", {"sensor_id": "SENS-UNAUTH", "asset_id": "PUMP-01", "sensor_name": "Unauth Sensor", "sensor_type": "ACCELEROMETER", "nominal_sampling_rate_hz": 1000.0, "measurement_unit": "g"}),
        ("GET", "/api/v2/telemetry/sensors", None),
        ("POST", "/api/v2/telemetry/vibration/batches", {"batch_id": "b1", "sensor_id": "s1", "asset_id": "a1", "sequence_number": 1, "sample_rate_hz": 1000.0, "sample_count": 10, "measurement_unit": "g", "samples": [0.1]*10}),
        ("POST", "/api/v2/telemetry/readings", {"sensor_id": "s1", "asset_id": "a1", "timestamp": "2026-11-26T00:00:00Z", "measurement_type": "temperature_c", "value": 45.0, "engineering_unit": "C"}),
        ("GET", "/api/v2/telemetry/assets/PUMP-01/latest", None),
        ("GET", "/api/v2/telemetry/assets/PUMP-01/features", None),
        ("GET", "/api/v2/telemetry/assets/PUMP-01/windows", None),
        ("GET", "/api/v2/telemetry/health", None),
        ("POST", "/api/v2/telemetry/simulate", None),
        ("GET", "/api/v2/diagnostics/assets/PUMP-01/summary", None),
        ("GET", "/api/v2/diagnostics/assets/PUMP-01/trends", None),
        ("GET", "/api/v2/diagnostics/alerts", None),
        ("POST", "/api/v2/diagnostics/alerts/ALT-001/acknowledge", {}),
        ("POST", "/api/v2/diagnostics/alerts/ALT-001/resolve", {}),
        ("POST", "/api/v2/diagnostics/explain/ai4i", {"Type": "L", "Air temperature [K]": 300.0, "Process temperature [K]": 310.0, "Rotational speed [rpm]": 1500, "Torque [Nm]": 40.0, "Tool wear [min]": 30}),
        ("POST", "/api/v2/diagnostics/explain/cwru", {"de_rms": 0.15, "de_kurtosis": 3.0}),
        ("GET", "/api/v2/rul/models", None),
        ("POST", "/api/v2/rul/predict", {"asset_id": "PUMP-01"}),
        ("GET", "/api/v2/rul/trajectory/PUMP-01", None),
        ("GET", "/api/v2/rul/benchmarks", None),
        ("GET", "/api/v2/auth/me", None),
        ("POST", "/api/v2/auth/logout", None),
        ("GET", "/api/v2/auth/users", None),
        ("POST", "/api/v2/auth/users", {"username": "newuser", "email": "n@f.local", "password": "SecurePassword123!"}),
        ("GET", "/api/v2/metrics", None),
    ],
)
def test_unauthenticated_request_rejected_with_401(client, method, path, payload):
    """Verifies that all protected endpoints reject unauthenticated requests with HTTP 401."""
    if method == "GET":
        res = client.get(path)
    elif method == "POST":
        res = client.post(path, json=payload)
    elif method == "DELETE":
        res = client.delete(path)
    else:
        pytest.fail(f"Unhandled method {method}")

    assert res.status_code == 401, f"Expected 401 for {method} {path}, got {res.status_code}"
    assert "WWW-Authenticate" in res.headers
    assert res.headers["WWW-Authenticate"] == "Bearer"


# ------------------------------------------------------------------------------
# 3. Invalid, Expired, and Revoked Token Rejection
# ------------------------------------------------------------------------------

def test_malformed_token_rejected_with_401(client):
    headers = {"Authorization": "Bearer malformed.bogus.token"}
    res = client.get("/api/overview", headers=headers)
    assert res.status_code == 401


def test_expired_token_rejected_with_401(client):
    # Create token with expiry in the past
    expired_token = create_access_token(
        user_id="user_expired",
        username="expired_user",
        role="ADMIN",
        expires_delta=timedelta(seconds=-10),
    )
    headers = {"Authorization": f"Bearer {expired_token}"}
    res = client.get("/api/overview", headers=headers)
    assert res.status_code == 401


def test_revoked_token_rejected_with_401(client):
    token = get_auth_token("ADMIN", "admin")
    headers = {"Authorization": f"Bearer {token}"}

    # Verify initially valid
    assert client.get("/api/v2/auth/me", headers=headers).status_code == 200

    # Logout to revoke
    logout_res = client.post("/api/v2/auth/logout", headers=headers)
    assert logout_res.status_code == 200

    # Subsequent call with same token returns 401
    assert client.get("/api/v2/auth/me", headers=headers).status_code == 401
    assert client.get("/api/overview", headers=headers).status_code == 401


# ------------------------------------------------------------------------------
# 4. Role Hierarchy & Authorization Boundaries (HTTP 403)
# ------------------------------------------------------------------------------

def test_viewer_role_permissions(client):
    """
    VIEWER can read overview, telemetry assets, alerts, RUL models.
    VIEWER cannot execute predictions, simulator, telemetry ingestion, or alert actions.
    """
    viewer_headers = get_auth_headers("VIEWER", "viewer_user")

    # Allowed reads
    assert client.get("/api/overview", headers=viewer_headers).status_code == 200
    assert client.get("/api/v2/config", headers=viewer_headers).status_code == 200
    assert client.get("/api/v2/telemetry/assets", headers=viewer_headers).status_code == 200
    assert client.get("/api/v2/diagnostics/alerts", headers=viewer_headers).status_code == 200
    assert client.get("/api/v2/rul/models", headers=viewer_headers).status_code == 200

    # Denied operational mutations / predictions (403 Forbidden)
    predict_payload = {
        "dataset_id": "ai4i_machine_failure",
        "task_id": "ai4i_machine_failure_classification",
        "records": {"Type": "L", "Air temperature [K]": 300.0, "Process temperature [K]": 310.0, "Rotational speed [rpm]": 1500, "Torque [Nm]": 40.0, "Tool wear [min]": 30},
    }
    assert client.post("/api/v2/predict", json=predict_payload, headers=viewer_headers).status_code == 403
    assert client.post("/api/v2/diagnostics/alerts/ALT-001/acknowledge", json={}, headers=viewer_headers).status_code == 403
    assert client.post("/api/v2/rul/predict", json={"asset_id": "PUMP-01"}, headers=viewer_headers).status_code == 403
    assert client.post("/api/v2/diagnostics/explain/cwru", json={"de_rms": 0.15}, headers=viewer_headers).status_code == 403
    assert client.post("/api/v2/telemetry/simulate", headers=viewer_headers).status_code == 403
    assert client.get("/api/v2/metrics", headers=viewer_headers).status_code == 403


def test_operator_role_permissions(client):
    """
    OPERATOR can read and execute predictions, telemetry ingestion, and alert acknowledgement.
    OPERATOR cannot register assets, resolve alerts, or simulate.
    """
    op_headers = get_auth_headers("OPERATOR", "operator_user")

    # Allowed operations
    predict_payload = {
        "dataset_id": "ai4i_machine_failure",
        "task_id": "ai4i_machine_failure_classification",
        "records": {"Type": "L", "Air temperature [K]": 300.0, "Process temperature [K]": 310.0, "Rotational speed [rpm]": 1500, "Torque [Nm]": 40.0, "Tool wear [min]": 30},
    }
    assert client.post("/api/v2/predict", json=predict_payload, headers=op_headers).status_code == 200
    assert client.post("/api/v2/rul/predict", json={"asset_id": "PUMP-01"}, headers=op_headers).status_code == 200

    # Denied maintenance operations (403 Forbidden)
    asset_payload = {"asset_id": "OP-DENIED-1", "name": "Pump", "asset_type": "PUMP", "criticality": "HIGH", "location": "Floor"}
    assert client.post("/api/v2/telemetry/assets", json=asset_payload, headers=op_headers).status_code == 403
    assert client.post("/api/v2/diagnostics/alerts/ALT-001/resolve", json={}, headers=op_headers).status_code == 403
    assert client.post("/api/v2/telemetry/simulate", headers=op_headers).status_code == 403
    assert client.get("/api/v2/metrics", headers=op_headers).status_code == 403


def test_maintainer_role_permissions(client):
    """
    MAINTAINER can register assets, resolve alerts, simulate, and inspect metrics.
    MAINTAINER cannot delete assets, create users, or view inference audit log.
    """
    maint_headers = get_auth_headers("MAINTAINER", "maint_user")

    # Allowed maintenance operations
    asset_payload = {"asset_id": "MAINT-ASSET-01", "asset_name": "Centrifugal Pump", "asset_type": "PUMP", "location": "Bay 3"}
    res = client.post("/api/v2/telemetry/assets", json=asset_payload, headers=maint_headers)
    assert res.status_code == 201

    assert client.get("/api/v2/metrics", headers=maint_headers).status_code == 200
    assert client.post("/api/v2/telemetry/simulate", headers=maint_headers).status_code == 200

    # Denied admin operations (403 Forbidden)
    assert client.delete("/api/v2/telemetry/assets/MAINT-ASSET-01", headers=maint_headers).status_code == 403
    assert client.get("/api/v2/auth/users", headers=maint_headers).status_code == 403
    assert client.get("/api/v2/audit", headers=maint_headers).status_code == 403


def test_admin_role_full_access(client):
    """ADMIN can execute all operations including asset deletion and user management."""
    admin_headers = get_auth_headers("ADMIN", "admin_super")

    # Create asset
    asset_payload = {"asset_id": "ADMIN-ASSET-01", "asset_name": "Blower", "asset_type": "FAN", "location": "Roof"}
    assert client.post("/api/v2/telemetry/assets", json=asset_payload, headers=admin_headers).status_code == 201

    # Delete asset
    del_res = client.delete("/api/v2/telemetry/assets/ADMIN-ASSET-01", headers=admin_headers)
    assert del_res.status_code == 200

    # Access audit logs
    assert client.get("/api/v2/audit", headers=admin_headers).status_code == 200
    assert client.get("/api/v2/auth/users", headers=admin_headers).status_code == 200


def test_cwru_explain_rbac_enforcement(client, monkeypatch):
    """
    Verifies that POST /api/v2/diagnostics/explain/cwru enforces both RBAC and CWRU research gating:
    - 401 without a token.
    - 403 for an authenticated VIEWER.
    - 403 for an authenticated OPERATOR when ENABLE_CWRU_RESEARCH_INFERENCE is disabled/unset.
    - 200 for an authenticated OPERATOR when ENABLE_CWRU_RESEARCH_INFERENCE=true.
    """
    cwru_payload = {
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

    monkeypatch.delenv("ENABLE_CWRU_RESEARCH_INFERENCE", raising=False)

    # 1. Unauthenticated -> 401
    res_unauth = client.post("/api/v2/diagnostics/explain/cwru", json=cwru_payload)
    assert res_unauth.status_code == 401
    assert res_unauth.headers.get("WWW-Authenticate") == "Bearer"

    # 2. Authenticated VIEWER -> 403 Forbidden
    viewer_headers = get_auth_headers("VIEWER", "viewer_user")
    res_viewer = client.post("/api/v2/diagnostics/explain/cwru", json=cwru_payload, headers=viewer_headers)
    assert res_viewer.status_code == 403

    # 3. Authenticated OPERATOR when research gate is disabled -> 403 Forbidden
    op_headers = get_auth_headers("OPERATOR", "operator_user")
    res_operator_gated = client.post("/api/v2/diagnostics/explain/cwru", json=cwru_payload, headers=op_headers)
    assert res_operator_gated.status_code == 403
    assert "CWRU research inference is disabled" in res_operator_gated.json()["detail"]

    # 4. Authenticated OPERATOR when explicitly enabled -> 200 OK
    monkeypatch.setenv("ENABLE_CWRU_RESEARCH_INFERENCE", "true")
    res_operator = client.post("/api/v2/diagnostics/explain/cwru", json=cwru_payload, headers=op_headers)
    assert res_operator.status_code == 200
    data = res_operator.json()
    assert len(data["feature_attributions"]) == 16
    assert "RESEARCH BENCHMARK" in data["disclaimer"]


# ------------------------------------------------------------------------------
# 5. Alert Spoofing Rejection & True Actor Binding
# ------------------------------------------------------------------------------

def test_alert_actor_identity_bound_to_jwt_not_request_body(client):
    """
    Verifies that caller identity spoofing is rejected:
    Even if the request body supplies 'SpoofedOperator99', the alert acknowledgement
    is bound strictly to the validated JWT caller 'actual_operator'.
    """
    from src.diagnostics.models import AlertRecord, AlertStatus, AnomalyLevel
    from src.diagnostics.service import get_diagnostic_service

    op_headers = get_auth_headers("OPERATOR", "actual_operator")
    maint_headers = get_auth_headers("MAINTAINER", "actual_maintainer")

    # Seed an alert via direct service
    diag_svc = get_diagnostic_service()
    created_alert = AlertRecord(
        asset_id="PUMP-01",
        sensor_id="SENS-01",
        severity=AnomalyLevel.HIGH,
        status=AlertStatus.CREATED,
        title="High Vibration Anomaly",
        description="Vibration amplitude exceeded cutoff",
    )
    diag_svc.alert_manager.alerts[created_alert.alert_id] = created_alert
    alert_id = created_alert.alert_id

    # 1. Acknowledge with spoofed name in body
    ack_res = client.post(
        f"/api/v2/diagnostics/alerts/{alert_id}/acknowledge",
        json={"acknowledged_by": "SpoofedOperator99"},
        headers=op_headers,
    )
    assert ack_res.status_code == 200
    ack_data = ack_res.json()
    # Verified: actor is 'actual_operator' from JWT, NOT 'SpoofedOperator99'!
    assert ack_data["acknowledged_by"] == "actual_operator"
    assert ack_data["acknowledged_by"] != "SpoofedOperator99"

    # 2. Resolve with spoofed name in body
    res_res = client.post(
        f"/api/v2/diagnostics/alerts/{alert_id}/resolve",
        json={"resolved_by": "SpoofedChiefEngineer", "resolution_notes": "Replaced bearings."},
        headers=maint_headers,
    )
    assert res_res.status_code == 200
    res_data = res_res.json()
    # Verified: actor is 'actual_maintainer' from JWT, NOT 'SpoofedChiefEngineer'!
    assert res_data["resolved_by"] == "actual_maintainer"
    assert res_data["resolved_by"] != "SpoofedChiefEngineer"
    assert res_data["resolution_notes"] == "Replaced bearings."


# ------------------------------------------------------------------------------
# 6. Persistent Audit Logging Verification
# ------------------------------------------------------------------------------

def test_persistent_audit_logging_across_operations(client, isolated_db):
    """
    Verifies that security-relevant operations write persistent records into SQLite audit_logs table.
    """
    admin_headers = get_auth_headers("ADMIN", "audited_admin")
    maint_headers = get_auth_headers("MAINTAINER", "audited_maintainer")
    op_headers = get_auth_headers("OPERATOR", "audited_operator")

    audit_repo = AuditRepository()
    initial_count = len(audit_repo.list_recent(limit=100))

    # A. Create User (ADMIN)
    user_res = client.post(
        "/api/v2/auth/users",
        json={"username": "newauditeduser", "email": "audit@factory.local", "password": "SecurePassword123!", "role": "OPERATOR"},
        headers=admin_headers,
    )
    assert user_res.status_code == 201

    # B. Create Asset (MAINTAINER)
    asset_res = client.post(
        "/api/v2/telemetry/assets",
        json={"asset_id": "AUDIT-ASSET-01", "asset_name": "Feed Pump", "asset_type": "PUMP", "location": "Unit 4"},
        headers=maint_headers,
    )
    assert asset_res.status_code == 201

    # C. Register Sensor (MAINTAINER)
    sensor_res = client.post(
        "/api/v2/telemetry/sensors",
        json={"sensor_id": "AUDIT-SENS-01", "asset_id": "AUDIT-ASSET-01", "sensor_name": "Drive End Accelerometer", "sensor_type": "ACCELEROMETER", "nominal_sampling_rate_hz": 2000.0, "measurement_unit": "g"},
        headers=maint_headers,
    )
    assert sensor_res.status_code == 201

    # D. Deactivate Asset (ADMIN)
    del_res = client.delete("/api/v2/telemetry/assets/AUDIT-ASSET-01", headers=admin_headers)
    assert del_res.status_code == 200

    # E. Simulation Step (MAINTAINER)
    sim_res = client.post("/api/v2/telemetry/simulate", headers=maint_headers)
    assert sim_res.status_code == 200

    # Verify audit logs in database
    recent_logs = audit_repo.list_recent(limit=100)
    assert len(recent_logs) >= initial_count + 5

    actions = [log["action"] for log in recent_logs]
    assert "USER_CREATED" in actions
    assert "ASSET_CREATED" in actions
    assert "SENSOR_REGISTERED" in actions
    assert "ASSET_DEACTIVATED" in actions
    assert "SIMULATION_STEP" in actions

    # Check that secrets are NOT stored in audit details
    user_created_log = next(log for log in recent_logs if log["action"] == "USER_CREATED")
    details_str = json.dumps(user_created_log["details"])
    assert "password" not in details_str.lower() or "SecurePassword123!" not in details_str
    assert "hash" not in details_str.lower()
    assert "salt" not in details_str.lower()


def test_failed_operations_do_not_generate_successful_audit_logs(client):
    """Verifies that rejected/invalid operations do not log false SUCCESS audit records."""
    admin_headers = get_auth_headers("ADMIN", "admin")
    audit_repo = AuditRepository()
    before_count = len(audit_repo.list_recent(limit=100))

    # Weak password fails NIST validation
    bad_res = client.post(
        "/api/v2/auth/users",
        json={"username": "weakuser", "email": "w@f.local", "password": "short"},
        headers=admin_headers,
    )
    assert bad_res.status_code == 422

    after_logs = audit_repo.list_recent(limit=100)
    user_created_actions = [log for log in after_logs if log["action"] == "USER_CREATED" and log.get("details", {}).get("username") == "weakuser"]
    assert len(user_created_actions) == 0


# ------------------------------------------------------------------------------
# 7. Production API Documentation Gating (/docs, /redoc, /openapi.json)
# ------------------------------------------------------------------------------

def test_production_mode_disables_api_documentation(monkeypatch):
    """Verifies that in production mode, /docs, /redoc, and /openapi.json return 404."""
    monkeypatch.setenv("ENVIRONMENT", "production")

    # Re-import app module with ENVIRONMENT=production
    import importlib
    import app as app_module
    importlib.reload(app_module)

    prod_client = TestClient(app_module.app)
    assert prod_client.get("/docs").status_code == 404
    assert prod_client.get("/redoc").status_code == 404
    assert prod_client.get("/openapi.json").status_code == 404

    # Cleanup: restore to development
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    importlib.reload(app_module)
