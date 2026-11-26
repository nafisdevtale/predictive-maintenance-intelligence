"""
Automated unit and integration tests for Stage 4D Security, Authentication & Observability.
Verifies NIST PBKDF2 password hashing, HMAC token issuance & revocation,
Role-Based Access Control (RBAC), sliding-window rate limiting,
audit trail logging, and Kubernetes health probes.
"""

from datetime import timedelta
import time
import pytest
from starlette.testclient import TestClient

from app import app
from tests.auth_helpers import get_auth_headers
from src.security.auth import (
    UserRole,
    create_access_token,
    get_auth_service,
    hash_password,
    is_role_sufficient,
    revoke_token,
    validate_password_strength,
    verify_access_token,
    verify_password,
    NIST_MIN_PASSWORD_LENGTH_SINGLE_FACTOR,
    TOKEN_AUDIENCE,
    TOKEN_ISSUER,
)
from src.security.middleware import RateLimiter
from src.storage.db import (
    AlertRepository,
    AssetRepository,
    AuditRepository,
    DatabaseEngine,
    SensorRepository,
    TelemetryRepository,
    UserRepository,
)


@pytest.fixture
def client():
    return TestClient(app)


# -------------------------------------------------------------
# 1. NIST SP 800-63B Password Hashing Tests
# -------------------------------------------------------------

def test_password_hashing_and_verification():
    password = "SecureIndustrialPassword2026!"
    pwd_hash, salt = hash_password(password)

    assert len(pwd_hash) == 64  # SHA-256 hex digest
    assert len(salt) == 32  # 16-byte hex salt

    # Correct password succeeds
    assert verify_password(password, salt, pwd_hash) is True

    # Incorrect password fails
    assert verify_password("WrongPassword123", salt, pwd_hash) is False

    # Different salt produces different hash
    pwd_hash2, salt2 = hash_password(password)
    assert salt != salt2
    assert pwd_hash != pwd_hash2


# -------------------------------------------------------------
# 2. HMAC Signed Stateless Token & Revocation Tests
# -------------------------------------------------------------

def test_token_issuance_verification_and_revocation():
    token = create_access_token(user_id="u123", username="test_op", role="OPERATOR")
    assert token is not None
    assert "." in token

    # Valid token decodes correctly
    payload = verify_access_token(token)
    assert payload is not None
    assert payload["sub"] == "u123"
    assert payload["username"] == "test_op"
    assert payload["role"] == "OPERATOR"

    # Revoke token
    revoke_token(token)
    assert verify_access_token(token) is None


def test_expired_token_rejected():
    # Expired token in past
    expired_token = create_access_token(
        user_id="u123",
        username="test_op",
        role="OPERATOR",
        expires_delta=timedelta(seconds=-10),
    )
    assert verify_access_token(expired_token) is None


# -------------------------------------------------------------
# 3. RBAC Hierarchy Tests
# -------------------------------------------------------------

def test_rbac_hierarchy():
    # ADMIN satisfies all roles
    assert is_role_sufficient("ADMIN", UserRole.ADMIN) is True
    assert is_role_sufficient("ADMIN", UserRole.MAINTAINER) is True
    assert is_role_sufficient("ADMIN", UserRole.OPERATOR) is True
    assert is_role_sufficient("ADMIN", UserRole.VIEWER) is True

    # OPERATOR satisfies OPERATOR and VIEWER, but not MAINTAINER or ADMIN
    assert is_role_sufficient("OPERATOR", UserRole.VIEWER) is True
    assert is_role_sufficient("OPERATOR", UserRole.OPERATOR) is True
    assert is_role_sufficient("OPERATOR", UserRole.MAINTAINER) is False
    assert is_role_sufficient("OPERATOR", UserRole.ADMIN) is False

    # Unknown role rejected
    assert is_role_sufficient("GUEST", UserRole.VIEWER) is False


# -------------------------------------------------------------
# 4. Rate Limiter Tests
# -------------------------------------------------------------

def test_sliding_window_rate_limiter():
    limiter = RateLimiter(requests_limit=3, window_seconds=2)

    # 3 allowed requests
    assert limiter.check_rate_limit("192.168.1.100")[0] is True
    assert limiter.check_rate_limit("192.168.1.100")[0] is True
    assert limiter.check_rate_limit("192.168.1.100")[0] is True

    # 4th request blocked
    allowed, retry_after = limiter.check_rate_limit("192.168.1.100")
    assert allowed is False
    assert retry_after > 0


# -------------------------------------------------------------
# 5. Database & Repositories Tests
# -------------------------------------------------------------

def test_database_repositories_crud(tmp_path):
    test_db = tmp_path / "test_store.db"
    engine = DatabaseEngine(db_path=test_db)

    asset_repo = AssetRepository(engine)
    asset_repo.upsert(
        asset_id="TEST-ASSET-01",
        name="Test Motor",
        asset_type="MOTOR",
        criticality="HIGH",
        location="Shop Floor 2",
        status="OPERATIONAL",
        metadata={"nominal_kw": 75},
    )

    retrieved = asset_repo.get("TEST-ASSET-01")
    assert retrieved is not None
    assert retrieved["name"] == "Test Motor"
    assert retrieved["metadata"]["nominal_kw"] == 75

    # Sensor repository
    sensor_repo = SensorRepository(engine)
    sensor_repo.upsert(
        sensor_id="SENS-01",
        asset_id="TEST-ASSET-01",
        sensor_type="ACCELEROMETER",
        sampling_rate_hz=2048.0,
        engineering_unit="g",
        status="OPERATIONAL",
    )

    # Telemetry repository
    telem_repo = TelemetryRepository(engine)
    rec_id = telem_repo.record_feature(
        sensor_id="SENS-01",
        asset_id="TEST-ASSET-01",
        timestamp="2026-11-16T00:00:00Z",
        features={"rms_g": 0.15},
    )
    assert rec_id > 0
    recent = telem_repo.get_recent("TEST-ASSET-01")
    assert len(recent) == 1
    assert recent[0]["features"]["rms_g"] == 0.15


# -------------------------------------------------------------
# 6. Auth API & Observability Probes Tests
# -------------------------------------------------------------

def test_api_auth_flow_and_me(client):
    # Login with seeded admin account
    login_res = client.post(
        "/api/v2/auth/login",
        json={"username": "admin", "password": "AdminPass123!"},
    )
    assert login_res.status_code == 200
    token_data = login_res.json()
    assert "access_token" in token_data
    token = token_data["access_token"]

    # Call /api/v2/auth/me with bearer token
    headers = {"Authorization": f"Bearer {token}"}
    me_res = client.get("/api/v2/auth/me", headers=headers)
    assert me_res.status_code == 200
    assert me_res.json()["username"] == "admin"
    assert me_res.json()["role"] == "ADMIN"

    # Logout
    logout_res = client.post("/api/v2/auth/logout", headers=headers)
    assert logout_res.status_code == 200

    # Token now revoked
    me_after = client.get("/api/v2/auth/me", headers=headers)
    assert me_after.status_code == 401


def test_api_health_probes_and_metrics(client):
    # Liveness probe
    live_res = client.get("/api/v2/health/live")
    assert live_res.status_code == 200
    assert live_res.json()["status"] == "alive"

    # Readiness probe
    ready_res = client.get("/api/v2/health/ready")
    assert ready_res.status_code == 200
    assert ready_res.json()["status"] == "ready"
    assert "database" in ready_res.json()["checks"]
    assert "model_registry" in ready_res.json()["checks"]

    # Metrics endpoint requires MAINTAINER/ADMIN authorization (Stage 5B.1)
    unauth_metrics_res = client.get("/api/v2/metrics")
    assert unauth_metrics_res.status_code == 401

    metrics_res = client.get("/api/v2/metrics", headers=get_auth_headers("MAINTAINER"))
    assert metrics_res.status_code == 200
    m_data = metrics_res.json()
    assert "system" in m_data
    assert "telemetry" in m_data
    assert "ml_tracks" in m_data


# -------------------------------------------------------------
# 7. Stage 4.3 Closure: NIST SP 800-63B-4 Password Security Tests
# -------------------------------------------------------------

def test_nist_password_length_and_passphrase_permissibility():
    # 1. Below 15 characters rejected for single-factor
    valid, err = validate_password_strength("ShortSecret1!")  # 13 chars
    assert valid is False
    assert "15 characters" in err

    # 2. Exactly 15 characters accepted
    valid, err = validate_password_strength("ExactFifteenChr")  # 15 chars
    assert valid is True
    assert err is None

    # 3. Long passphrases permitted without arbitrary composition rules (no symbols/digits required)
    long_passphrase = "correct horse battery staple for factory plant"
    valid, err = validate_password_strength(long_passphrase)
    assert valid is True
    assert err is None

    # 4. Beyond maximum length rejected
    oversized = "a" * 129
    valid, err = validate_password_strength(oversized)
    assert valid is False
    assert "maximum allowed length" in err


def test_nist_password_blocklist_enforcement():
    # Common and compromised passwords rejected even if long
    valid, err = validate_password_strength("predictive_maintenance_2026")
    assert valid is False
    assert "blocklist" in err

    valid, err = validate_password_strength("password1234567890")
    assert valid is False
    assert "blocklist" in err


def test_nist_password_custom_blocklist_file(tmp_path, monkeypatch):
    from src.security.auth import reload_password_blocklist

    # Create a custom offline blocklist file
    custom_list = tmp_path / "custom_pwned.txt"
    custom_list.write_text("enterprise_compromised_password_2026\nforbidden_industrial_secret\n")

    monkeypatch.setenv("PASSWORD_BLOCKLIST_FILE", str(custom_list))
    reload_password_blocklist()

    # Built-in baseline still enforced
    valid, err = validate_password_strength("password1234567890")
    assert valid is False

    # Custom offline blocklist entry enforced
    valid, err = validate_password_strength("enterprise_compromised_password_2026")
    assert valid is False
    assert "blocklist" in err

    # Reset cache
    monkeypatch.delenv("PASSWORD_BLOCKLIST_FILE", raising=False)
    reload_password_blocklist()


def test_failed_authentication_leaves_stored_credentials_unchanged(tmp_path):
    db_file = tmp_path / "test_auth_safety.db"
    engine = DatabaseEngine(db_file)
    user_repo = UserRepository(engine)

    initial_hash, initial_salt = hash_password("ValidProductionPassphrase2026!")
    user_repo.create(
        user_id="user_safety_01",
        username="safe_operator",
        email="safe@factory.local",
        password_hash=initial_hash,
        salt=initial_salt,
        role="OPERATOR",
    )

    from src.security.auth import AuthService
    auth_service = AuthService(user_repo=user_repo)

    # Failed login attempts
    res1 = auth_service.authenticate_user("safe_operator", "WrongPasswordAttempt1!")
    assert res1 is None

    res2 = auth_service.authenticate_user("safe_operator", "WrongPasswordAttempt2!")
    assert res2 is None

    # Verify database record is completely unchanged
    user_record = user_repo.get_by_username("safe_operator")
    assert user_record["password_hash"] == initial_hash
    assert user_record["salt"] == initial_salt
    assert user_record.get("last_login_at") is None


def test_user_creation_api_enforces_nist_password_rules(client):
    # Login as admin to get bearer token
    login_res = client.post(
        "/api/v2/auth/login",
        json={"username": "admin", "password": "AdminPass123!"},
    )
    assert login_res.status_code == 200
    token = login_res.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # 1. Short password (< 15 chars) rejected
    short_res = client.post(
        "/api/v2/auth/users",
        json={
            "username": "short_user",
            "email": "short@factory.local",
            "password": "ShortSecret1!",  # 13 chars
            "role": "OPERATOR",
        },
        headers=headers,
    )
    assert short_res.status_code == 422

    # 2. Blocklisted password rejected
    block_res = client.post(
        "/api/v2/auth/users",
        json={
            "username": "block_user",
            "email": "block@factory.local",
            "password": "predictive_maintenance_2026",
            "role": "OPERATOR",
        },
        headers=headers,
    )
    assert block_res.status_code == 422

    # 3. Valid compliant 15+ char passphrase succeeds
    import uuid
    unique_user = f"nist_user_{uuid.uuid4().hex[:6]}"
    valid_res = client.post(
        "/api/v2/auth/users",
        json={
            "username": unique_user,
            "email": f"{unique_user}@factory.local",
            "password": "CompliantIndustrialPassphrase2026!",
            "role": "OPERATOR",
        },
        headers=headers,
    )
    assert valid_res.status_code == 201
    assert valid_res.json()["username"] == unique_user


# -------------------------------------------------------------
# 8. Stage 4.3 Closure: Complete Session & Token Security Audit Matrix
# -------------------------------------------------------------

def test_session_token_complete_audit_matrix():
    import base64
    import json
    import hashlib
    import hmac
    from datetime import datetime, timezone

    # Case 1: Valid token
    valid_token = create_access_token("usr_case1", "alice", "OPERATOR")
    payload = verify_access_token(valid_token)
    assert payload is not None
    assert payload["sub"] == "usr_case1"
    assert payload["alg"] == "HS256"

    # Case 2: Expired token
    expired_token = create_access_token("usr_case2", "bob", "VIEWER", expires_delta=timedelta(seconds=-10))
    assert verify_access_token(expired_token) is None

    # Case 3: Invalid signature (tampered signature)
    parts = valid_token.split(".")
    tampered_sig = parts[0] + "." + "0" * len(parts[1])
    assert verify_access_token(tampered_sig) is None

    # Case 4: Incorrect issuer
    now = datetime.now(timezone.utc)
    bad_iss_payload = {
        "alg": "HS256",
        "jti": "jti_bad_iss",
        "sub": "usr_bad_iss",
        "iss": "untrusted-rogue-issuer",
        "aud": TOKEN_AUDIENCE,
        "username": "charlie",
        "role": "OPERATOR",
        "iat": now.timestamp(),
        "exp": (now + timedelta(hours=1)).timestamp(),
    }
    raw_b64 = base64.urlsafe_b64encode(json.dumps(bad_iss_payload).encode("utf-8")).decode("ascii").rstrip("=")
    from src.security.auth import SECRET_KEY
    sig = hmac.new(SECRET_KEY.encode("utf-8"), raw_b64.encode("ascii"), hashlib.sha256).hexdigest()
    bad_iss_token = f"{raw_b64}.{sig}"
    assert verify_access_token(bad_iss_token) is None

    # Case 5: Incorrect audience
    bad_aud_payload = {
        "alg": "HS256",
        "jti": "jti_bad_aud",
        "sub": "usr_bad_aud",
        "iss": TOKEN_ISSUER,
        "aud": "rogue-external-client",
        "username": "dana",
        "role": "OPERATOR",
        "iat": now.timestamp(),
        "exp": (now + timedelta(hours=1)).timestamp(),
    }
    raw_aud_b64 = base64.urlsafe_b64encode(json.dumps(bad_aud_payload).encode("utf-8")).decode("ascii").rstrip("=")
    sig_aud = hmac.new(SECRET_KEY.encode("utf-8"), raw_aud_b64.encode("ascii"), hashlib.sha256).hexdigest()
    bad_aud_token = f"{raw_aud_b64}.{sig_aud}"
    assert verify_access_token(bad_aud_token) is None

    # Case 6: Unsupported algorithm (e.g. "none", "RS256")
    bad_alg_payload = {
        "alg": "none",
        "jti": "jti_bad_alg",
        "sub": "usr_bad_alg",
        "iss": TOKEN_ISSUER,
        "aud": TOKEN_AUDIENCE,
        "username": "eve",
        "role": "ADMIN",
        "iat": now.timestamp(),
        "exp": (now + timedelta(hours=1)).timestamp(),
    }
    raw_alg_b64 = base64.urlsafe_b64encode(json.dumps(bad_alg_payload).encode("utf-8")).decode("ascii").rstrip("=")
    sig_alg = hmac.new(SECRET_KEY.encode("utf-8"), raw_alg_b64.encode("ascii"), hashlib.sha256).hexdigest()
    bad_alg_token = f"{raw_alg_b64}.{sig_alg}"
    assert verify_access_token(bad_alg_token) is None

    # Case 7: Missing token ID (jti)
    no_jti_payload = {
        "alg": "HS256",
        "sub": "usr_no_jti",
        "iss": TOKEN_ISSUER,
        "aud": TOKEN_AUDIENCE,
        "username": "frank",
        "role": "OPERATOR",
        "iat": now.timestamp(),
        "exp": (now + timedelta(hours=1)).timestamp(),
    }
    raw_jti_b64 = base64.urlsafe_b64encode(json.dumps(no_jti_payload).encode("utf-8")).decode("ascii").rstrip("=")
    sig_jti = hmac.new(SECRET_KEY.encode("utf-8"), raw_jti_b64.encode("ascii"), hashlib.sha256).hexdigest()
    no_jti_token = f"{raw_jti_b64}.{sig_jti}"
    assert verify_access_token(no_jti_token) is None

    # Case 8: Revoked token
    rev_token = create_access_token("usr_case8", "grace", "MAINTAINER")
    assert verify_access_token(rev_token) is not None
    revoke_token(rev_token)
    assert verify_access_token(rev_token) is None

    # Case 9: Token issued before a signing-key rotation
    old_secret = "old_secret_key_before_key_rotation_32bytes"
    rotated_secret = "new_rotated_secret_key_post_rotation_32b"
    raw_rot_payload = {
        "alg": "HS256",
        "jti": "jti_rotation_test",
        "sub": "usr_rotation",
        "iss": TOKEN_ISSUER,
        "aud": TOKEN_AUDIENCE,
        "username": "heidi",
        "role": "OPERATOR",
        "iat": now.timestamp(),
        "exp": (now + timedelta(hours=1)).timestamp(),
    }
    rot_b64 = base64.urlsafe_b64encode(json.dumps(raw_rot_payload).encode("utf-8")).decode("ascii").rstrip("=")
    # Sign with old secret
    old_sig = hmac.new(old_secret.encode("utf-8"), rot_b64.encode("ascii"), hashlib.sha256).hexdigest()
    token_old_key = f"{rot_b64}.{old_sig}"

    # Verifying with old secret succeeds
    assert verify_access_token(token_old_key, secret_key=old_secret) is not None
    # Verifying against rotated secret MUST fail
    assert verify_access_token(token_old_key, secret_key=rotated_secret) is None

