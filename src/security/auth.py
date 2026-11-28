"""
Security and Authentication Services (Stage 4D).
Implements NIST SP 800-63B compliant password hashing via PBKDF2-HMAC-SHA256,
HMAC-SHA256 signed stateless session tokens, role-based access control (RBAC),
and default factory account provisioning.
"""

from datetime import datetime, timedelta, timezone
from enum import Enum
import hashlib
import hmac
import json
import os
import secrets
from typing import Any, Dict, List, Optional, Set, Tuple
import uuid

from src.storage.db import UserRepository, TokenRevocationRepository

SECRET_KEY = os.environ.get("JWT_SECRET_KEY", "predictive_maintenance_secret_key_change_in_production_2026")
TOKEN_EXPIRY_MINUTES = int(os.environ.get("TOKEN_EXPIRY_MINUTES", "480"))  # 8 hours
PBKDF2_ITERATIONS = int(os.environ.get("PBKDF2_ITERATIONS", "600000"))  # OWASP recommended work factor
LEGACY_PBKDF2_ITERATIONS = 100000
TOKEN_ISSUER = "predictive-maintenance-system"
TOKEN_AUDIENCE = "predictive-maintenance-client"

# NIST SP 800-63B-4 Password Specifications
NIST_MIN_PASSWORD_LENGTH_SINGLE_FACTOR = 15  # Mandatory 15 chars for single-factor without MFA
NIST_MIN_PASSWORD_LENGTH_MFA = 8  # Permitted minimum only if MFA is enforced
MAX_PASSWORD_LENGTH = 128  # Permit long passphrases up to 128 characters

# NIST SP 800-63B-4 Blocklist: Baseline static set of common, dictionary, compromised, or predictable values.
# LIMITATION DISCLOSURE:
# This built-in set contains a small curated sample (32 entries) of commonly predictable credentials.
# It is NOT a comprehensive database of billions of compromised passwords (such as HaveIBeenPwned).
# For enterprise and production deployments requiring broader coverage, operators can point the
# PASSWORD_BLOCKLIST_FILE environment variable to an offline plaintext wordlist (one entry per line)
# without introducing runtime external network dependencies or third-party API exposure.
COMMON_PASSWORDS_BLOCKLIST: Set[str] = {
    "password", "password123", "password1234", "password12345", "password123456",
    "password1234567890", "password12345678", "password123456789",
    "admin", "admin123", "adminpass123!", "operator", "operatorpass123!",
    "administrator", "12345678", "123456789", "1234567890", "123456789012345",
    "qwertyuiop", "asdfghjkl", "zxcvbnm", "predictive_maintenance", "predictive_maintenance_2026",
    "factory2026", "industrial123", "changeme", "welcome123", "defaultpassword",
    "supersecret", "passphrase123", "letmein1234", "masterpassword", "correcthorsebatterystaple",
}

_CUSTOM_BLOCKLIST_CACHE: Optional[Set[str]] = None


def get_effective_password_blocklist() -> Set[str]:
    """
    Returns the effective password blocklist, combining the built-in static baseline
    with an optional offline custom blocklist file if configured via PASSWORD_BLOCKLIST_FILE.
    Guarantees zero external network egress or third-party web service calls.
    """
    global _CUSTOM_BLOCKLIST_CACHE
    if _CUSTOM_BLOCKLIST_CACHE is not None:
        return _CUSTOM_BLOCKLIST_CACHE

    effective = set(COMMON_PASSWORDS_BLOCKLIST)
    blocklist_file = os.environ.get("PASSWORD_BLOCKLIST_FILE", "").strip()
    if blocklist_file and os.path.isfile(blocklist_file):
        try:
            with open(blocklist_file, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    entry = line.strip().lower()
                    if entry:
                        effective.add(entry)
        except Exception:
            pass  # Fallback gracefully to baseline on file read failure

    _CUSTOM_BLOCKLIST_CACHE = effective
    return effective


def reload_password_blocklist() -> None:
    """Clears the cached blocklist so that filesystem or configuration updates take effect."""
    global _CUSTOM_BLOCKLIST_CACHE
    _CUSTOM_BLOCKLIST_CACHE = None


def validate_password_strength(
    password: str,
    min_length: int = NIST_MIN_PASSWORD_LENGTH_SINGLE_FACTOR,
    max_length: int = MAX_PASSWORD_LENGTH,
) -> Tuple[bool, Optional[str]]:
    """
    Validates password strength according to NIST SP 800-63B-4 guidelines:
    - Minimum 15 characters for single-factor memorized secrets.
    - Permits long passphrases up to max_length (128 characters).
    - Avoids arbitrary character composition rules (no mandatory special chars/digits).
    - Checks candidate secret against the effective blocklist of common/compromised values.
    """
    if not password:
        return False, "Password cannot be empty."

    if len(password) < min_length:
        return (
            False,
            f"Password length ({len(password)}) does not satisfy the NIST SP 800-63B-4 single-factor minimum of {min_length} characters.",
        )

    if len(password) > max_length:
        return (
            False,
            f"Password exceeds maximum allowed length of {max_length} characters.",
        )

    normalized = password.strip().lower()
    effective_blocklist = get_effective_password_blocklist()
    if normalized in effective_blocklist:
        return (
            False,
            "Password matches a known common, default, or compromised secret on the NIST blocklist.",
        )

    return True, None


def validate_production_security_configuration(require_bootstrap_passwords: bool = True) -> None:
    """
    Enforces strict production security configuration when ENVIRONMENT=production.
    Prevents application startup if default secrets or weak credentials are detected.
    Secrets are never printed to runtime logs.
    """
    is_prod = (
        os.environ.get("ENVIRONMENT", "").lower() in ("production", "prod")
        or os.environ.get("IS_PRODUCTION", "").lower() in ("true", "1")
    )
    if not is_prod:
        return

    # 1. JWT_SECRET_KEY validation
    secret = os.environ.get("JWT_SECRET_KEY", "")
    if (
        not secret
        or secret == "predictive_maintenance_secret_key_change_in_production_2026"
        or len(secret) < 32
    ):
        raise RuntimeError(
            "FATAL: Production startup aborted: Insecure or default JWT_SECRET_KEY. "
            "A high-entropy secret (minimum 32 characters) must be configured in environment variables."
        )

    if not require_bootstrap_passwords:
        return

    # 2. BOOTSTRAP_ADMIN_PASSWORD validation
    admin_pwd = os.environ.get("BOOTSTRAP_ADMIN_PASSWORD", "")
    is_valid_admin, admin_err = validate_password_strength(admin_pwd, min_length=NIST_MIN_PASSWORD_LENGTH_SINGLE_FACTOR)
    if not is_valid_admin:
        raise RuntimeError(
            f"FATAL: Production startup aborted: Insecure, missing, or default BOOTSTRAP_ADMIN_PASSWORD. {admin_err}"
        )

    # 3. BOOTSTRAP_OPERATOR_PASSWORD validation
    op_pwd = os.environ.get("BOOTSTRAP_OPERATOR_PASSWORD", "")
    is_valid_op, op_err = validate_password_strength(op_pwd, min_length=NIST_MIN_PASSWORD_LENGTH_SINGLE_FACTOR)
    if not is_valid_op:
        raise RuntimeError(
            f"FATAL: Production startup aborted: Insecure, missing, or default BOOTSTRAP_OPERATOR_PASSWORD. {op_err}"
        )


class AuthenticationStorageError(RuntimeError):
    """Raised when durable authentication or token revocation storage is unavailable."""


def _redact_auth_error(exc: BaseException) -> str:
    """Returns a safe generic storage failure message without credentials or connection URIs."""
    return f"Authentication storage unavailable ({type(exc).__name__})."


class UserRole(str, Enum):
    ADMIN = "ADMIN"
    MAINTAINER = "MAINTAINER"
    OPERATOR = "OPERATOR"
    VIEWER = "VIEWER"


# Role hierarchy: Higher index has strictly superset permissions of lower index
ROLE_HIERARCHY: Dict[UserRole, int] = {
    UserRole.VIEWER: 1,
    UserRole.OPERATOR: 2,
    UserRole.MAINTAINER: 3,
    UserRole.ADMIN: 4,
}


def is_role_sufficient(user_role: str, required_role: UserRole) -> bool:
    """Checks whether the user's role satisfies or exceeds the minimum required role."""
    try:
        user_r = UserRole(user_role)
    except ValueError:
        return False
    return ROLE_HIERARCHY.get(user_r, 0) >= ROLE_HIERARCHY.get(required_role, 0)


# In-memory revocation blocklist for logged-out tokens
_TOKEN_REVOCATION_BLOCKLIST: Set[str] = set()


def hash_password(password: str, salt: Optional[str] = None, iterations: Optional[int] = None) -> Tuple[str, str]:
    """
    Hashes a password using NIST SP 800-63B / OWASP compliant PBKDF2-HMAC-SHA256
    with a cryptographically random 16-byte salt and configurable work factor.
    """
    if salt is None:
        salt = secrets.token_hex(16)
    iters = iterations or PBKDF2_ITERATIONS
    key = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        iters,
    )
    return key.hex(), salt


def verify_password(password: str, salt: str, expected_hash: str) -> bool:
    """
    Verifies a plaintext password against a stored PBKDF2-HMAC-SHA256 digest.
    Supports current work factor with backward compatibility for legacy hashes.
    """
    candidate_hash, _ = hash_password(password, salt, iterations=PBKDF2_ITERATIONS)
    if hmac.compare_digest(candidate_hash, expected_hash):
        return True
    # Legacy migration fallback (e.g. 100,000 iterations)
    legacy_hash, _ = hash_password(password, salt, iterations=LEGACY_PBKDF2_ITERATIONS)
    return hmac.compare_digest(legacy_hash, expected_hash)


def create_access_token(user_id: str, username: str, role: str, expires_delta: Optional[timedelta] = None) -> str:
    """
    Generates a secure HMAC-SHA256 signed stateless session token.
    Token structure: base64(payload).signature
    Payload strictly conforms to standard security claims: alg, jti, sub, iss, aud, username, role, iat, exp.
    """
    import base64
    now = datetime.now(timezone.utc)
    delta = expires_delta or timedelta(minutes=TOKEN_EXPIRY_MINUTES)
    exp = (now + delta).timestamp()
    payload = {
        "alg": "HS256",
        "jti": uuid.uuid4().hex,
        "sub": user_id,
        "iss": TOKEN_ISSUER,
        "aud": TOKEN_AUDIENCE,
        "username": username,
        "role": role,
        "iat": now.timestamp(),
        "exp": exp,
    }
    payload_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    payload_b64 = base64.urlsafe_b64encode(payload_bytes).decode("ascii").rstrip("=")

    key = os.environ.get("JWT_SECRET_KEY", SECRET_KEY)
    signature = hmac.new(key.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{payload_b64}.{signature}"


def verify_access_token(token: str, secret_key: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    Validates token signature, signing algorithm, expiration timestamp, audience, issuer,
    and durable revocation status.

    Fails closed by raising AuthenticationStorageError if durable revocation storage
    cannot be queried (never treats database unavailability as unrevoked).
    """
    import base64
    if not token or "." not in token:
        return None

    if token in _TOKEN_REVOCATION_BLOCKLIST:
        return None

    parts = token.split(".")
    if len(parts) != 2:
        return None

    payload_b64, signature = parts[0], parts[1]

    # Verify signature using active or supplied secret key
    key = secret_key or os.environ.get("JWT_SECRET_KEY", SECRET_KEY)
    expected_sig = hmac.new(key.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(signature, expected_sig):
        return None

    # Decode payload
    try:
        rem = len(payload_b64) % 4
        padded = payload_b64 + ("=" * (4 - rem) if rem else "")
        payload_bytes = base64.urlsafe_b64decode(padded)
        payload = json.loads(payload_bytes.decode("utf-8"))
    except Exception:
        return None

    # Enforce explicit accepted signing algorithm (strictly reject "none", "RS256", etc.)
    alg = payload.get("alg")
    if alg != "HS256":
        return None

    # Enforce token ID (jti), subject (sub), issuer (iss), audience (aud), iat, exp
    jti = payload.get("jti")
    if not jti:
        return None
    if not payload.get("sub"):
        return None
    if payload.get("iss") != TOKEN_ISSUER:
        return None
    if payload.get("aud") != TOKEN_AUDIENCE:
        return None
    if payload.get("iat") is None:
        return None
    exp = payload.get("exp")
    if exp is None or datetime.now(timezone.utc).timestamp() > exp:
        return None

    # Check durable revocation storage AFTER stateless claim validation; fail closed on storage outage.
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    try:
        rev_repo = TokenRevocationRepository()
        is_revoked = rev_repo.is_revoked(jti=jti, token_hash=token_hash)
    except Exception as exc:
        raise AuthenticationStorageError(
            "Unable to verify token revocation status: authentication storage unavailable."
        ) from exc

    if is_revoked:
        _TOKEN_REVOCATION_BLOCKLIST.add(token)
        return None

    return payload


def revoke_token(token: str) -> None:
    """
    Persists durable token revocation in the active database backend before updating
    the process-local cache. Fails closed with AuthenticationStorageError if durable
    persistence cannot be recorded.
    """
    import base64

    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    jti = token_hash
    exp = 0.0

    parts = token.split(".")
    if len(parts) == 2:
        try:
            payload_b64 = parts[0]
            rem = len(payload_b64) % 4
            padded = payload_b64 + ("=" * (4 - rem) if rem else "")
            payload = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
            jti = payload.get("jti") or token_hash
            exp = float(payload.get("exp", 0.0))
        except Exception:
            jti = token_hash
            exp = 0.0

    try:
        rev_repo = TokenRevocationRepository()
        rev_repo.revoke(jti=jti, token_hash=token_hash, expires_at=exp)
    except Exception as exc:
        raise AuthenticationStorageError(
            "Unable to persist token revocation: authentication storage unavailable."
        ) from exc

    _TOKEN_REVOCATION_BLOCKLIST.add(token)


class AuthService:
    """Coordinates user authentication, token issuance, and default account seeding."""

    def __init__(
        self,
        user_repo: Optional[UserRepository] = None,
        auto_seed: Optional[bool] = None,
    ) -> None:
        self.user_repo = user_repo or UserRepository()
        if auto_seed is None:
            auto_seed = self.user_repo.engine.backend != "postgresql"
        validate_production_security_configuration(require_bootstrap_passwords=bool(auto_seed))
        if auto_seed:
            self._seed_default_accounts()

    def seed_default_accounts_if_empty(self) -> bool:
        """
        Explicitly seeds administrator and operator accounts only when the users table is empty.
        Never overwrites existing user accounts. Returns True if seeded, False if users already exist.
        """
        existing = self.user_repo.list_all()
        if existing:
            return False
        self._seed_default_accounts(enforce_password_policy=self.user_repo.engine.backend == "postgresql")
        return True

    def _seed_default_accounts(self, enforce_password_policy: bool = False) -> None:
        """
        Seeds administrator and operator accounts if users table is empty.
        Reads bootstrap secrets from environment variables outside source code.
        """
        existing = self.user_repo.list_all()
        if not existing:
            if enforce_password_policy:
                admin_pwd = os.environ.get("BOOTSTRAP_ADMIN_PASSWORD", "")
                is_valid_admin, admin_err = validate_password_strength(
                    admin_pwd, min_length=NIST_MIN_PASSWORD_LENGTH_SINGLE_FACTOR
                )
                if not is_valid_admin:
                    raise RuntimeError(
                        f"Bootstrap aborted: Invalid or missing BOOTSTRAP_ADMIN_PASSWORD. {admin_err}"
                    )
                op_pwd = os.environ.get("BOOTSTRAP_OPERATOR_PASSWORD", "")
                is_valid_op, op_err = validate_password_strength(
                    op_pwd, min_length=NIST_MIN_PASSWORD_LENGTH_SINGLE_FACTOR
                )
                if not is_valid_op:
                    raise RuntimeError(
                        f"Bootstrap aborted: Invalid or missing BOOTSTRAP_OPERATOR_PASSWORD. {op_err}"
                    )
            else:
                # Read bootstrap secrets from external environment variables
                admin_pwd = os.environ.get("BOOTSTRAP_ADMIN_PASSWORD", "AdminPass123!")
                op_pwd = os.environ.get("BOOTSTRAP_OPERATOR_PASSWORD", "OperatorPass123!")

            # Check if running in production mode without explicit configuration
            is_prod = os.environ.get("ENVIRONMENT", "").lower() in ("production", "prod")
            if is_prod and admin_pwd == "AdminPass123!":
                import logging
                logging.getLogger("uvicorn.error").critical(
                    "SECURITY WARNING: Default bootstrap admin password detected in production environment! "
                    "Configure BOOTSTRAP_ADMIN_PASSWORD to a secure random secret."
                )

            # Seed Admin
            admin_hash, admin_salt = hash_password(admin_pwd)
            self.user_repo.create(
                user_id="user_admin_01",
                username="admin",
                email="admin@factory.local",
                password_hash=admin_hash,
                salt=admin_salt,
                role=UserRole.ADMIN.value,
            )
            # Seed Operator
            op_hash, op_salt = hash_password(op_pwd)
            self.user_repo.create(
                user_id="user_operator_01",
                username="operator",
                email="operator@factory.local",
                password_hash=op_hash,
                salt=op_salt,
                role=UserRole.OPERATOR.value,
            )

    def authenticate_user(self, username: str, password: str) -> Optional[Dict[str, Any]]:
        """
        Validates credentials and returns user dictionary if successful.
        If a legacy hash (100,000 iterations) is verified, automatically upgrades
        the stored hash to the current work factor (600,000 iterations) with a fresh salt.
        Fails closed with AuthenticationStorageError on database outages.
        """
        try:
            user = self.user_repo.get_by_username(username)
        except Exception as exc:
            raise AuthenticationStorageError(_redact_auth_error(exc)) from exc
        if not user:
            return None
        if not user.get("is_active", 1):
            return None

        # 1. Try verification against current work factor (600,000 iterations)
        cand_hash, _ = hash_password(password, user["salt"], iterations=PBKDF2_ITERATIONS)
        if hmac.compare_digest(cand_hash, user["password_hash"]):
            try:
                self.user_repo.update_last_login(user["user_id"])
            except Exception as exc:
                raise AuthenticationStorageError(_redact_auth_error(exc)) from exc
            return {
                "user_id": user["user_id"],
                "username": user["username"],
                "email": user["email"],
                "role": user["role"],
            }

        # 2. Try verification against legacy work factor (100,000 iterations)
        legacy_hash, _ = hash_password(password, user["salt"], iterations=LEGACY_PBKDF2_ITERATIONS)
        if hmac.compare_digest(legacy_hash, user["password_hash"]):
            # Legitimate existing user with legacy hash: transparently upgrade to 600,000 iterations
            new_salt = secrets.token_hex(16)
            upgraded_hash, _ = hash_password(password, new_salt, iterations=PBKDF2_ITERATIONS)
            try:
                self.user_repo.update_password(user["user_id"], upgraded_hash, new_salt)
                self.user_repo.update_last_login(user["user_id"])
            except Exception as exc:
                raise AuthenticationStorageError(_redact_auth_error(exc)) from exc
            return {
                "user_id": user["user_id"],
                "username": user["username"],
                "email": user["email"],
                "role": user["role"],
            }

        return None


_AUTH_SERVICE: Optional[AuthService] = None


def reset_auth_service() -> None:
    """Resets the cached AuthService singleton so callers rebind to active DATABASE_PATH."""
    global _AUTH_SERVICE
    _AUTH_SERVICE = None


def get_auth_service() -> AuthService:
    global _AUTH_SERVICE
    from src.storage.db import get_expected_database_identity

    expected_identity = get_expected_database_identity()
    if (
        _AUTH_SERVICE is None
        or _AUTH_SERVICE.user_repo.engine.target_identity() != expected_identity
    ):
        _AUTH_SERVICE = AuthService()
    return _AUTH_SERVICE
