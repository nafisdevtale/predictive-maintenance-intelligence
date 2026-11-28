"""
FastAPI Authentication & RBAC Router (Stage 4D).
Handles user login, session validation, logout revocation, and user administration.
"""

from typing import Any, Dict, List, Optional
import uuid
from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field

from src.security.auth import (
    AuthenticationStorageError,
    UserRole,
    create_access_token,
    get_auth_service,
    hash_password,
    revoke_token,
    validate_password_strength,
)
from src.security.middleware import (
    enforce_auth_rate_limit,
    get_current_user,
    require_role,
)
from src.storage.db import AuditRepository, UserRepository

auth_router = APIRouter(prefix="/api/v2/auth", tags=["Authentication & Security"])


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=100)
    password: str = Field(..., min_length=1, max_length=100)


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "Bearer"
    expires_in_seconds: int
    user: Dict[str, Any]


class CreateUserRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=50)
    email: str = Field(..., min_length=5, max_length=100)
    password: str = Field(..., min_length=15, max_length=128)
    role: UserRole = UserRole.OPERATOR


@auth_router.post("/login", response_model=LoginResponse, status_code=status.HTTP_200_OK)
def login(
    req: LoginRequest,
    request: Request,
    _rate_limit: None = Depends(enforce_auth_rate_limit),
) -> LoginResponse:
    """Authenticates credentials and issues a signed stateless session token."""
    try:
        auth_service = get_auth_service()
        user = auth_service.authenticate_user(req.username, req.password)
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service temporarily unavailable.",
        )

    client_ip = request.client.host if request.client else "unknown"
    audit_repo = AuditRepository()

    if not user:
        try:
            audit_repo.record(
                request_id=f"auth_fail_{uuid.uuid4().hex[:8]}",
                action="LOGIN_FAILURE",
                resource_type="auth",
                client_ip=client_ip,
                status_code=401,
                details={"attempted_username": req.username},
            )
        except Exception:
            pass
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = create_access_token(user["user_id"], user["username"], user["role"])

    try:
        audit_repo.record(
            request_id=f"auth_ok_{uuid.uuid4().hex[:8]}",
            action="LOGIN_SUCCESS",
            resource_type="auth",
            user_id=user["user_id"],
            client_ip=client_ip,
            status_code=200,
            details={"username": user["username"], "role": user["role"]},
        )
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service temporarily unavailable.",
        )

    return LoginResponse(
        access_token=token,
        token_type="Bearer",
        expires_in_seconds=480 * 60,
        user=user,
    )


@auth_router.get("/me", status_code=status.HTTP_200_OK)
def get_current_user_profile(
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    """Returns the authenticated caller's profile and active role."""
    return {
        "status": "authenticated",
        "user_id": current_user.get("sub"),
        "username": current_user.get("username"),
        "role": current_user.get("role"),
        "expires_at": current_user.get("exp"),
    }


@auth_router.post("/logout", status_code=status.HTTP_200_OK)
def logout(
    request: Request,
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, str]:
    """Revokes the active bearer token on the durable server-side blocklist."""
    raw_token = current_user.get("raw_token")
    if raw_token:
        try:
            revoke_token(raw_token)
        except AuthenticationStorageError:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Logout failed: durable token revocation storage unavailable.",
            )

    client_ip = request.client.host if request.client else "unknown"
    try:
        AuditRepository().record(
            request_id=f"logout_{uuid.uuid4().hex[:8]}",
            action="LOGOUT",
            resource_type="auth",
            user_id=current_user.get("sub"),
            client_ip=client_ip,
            status_code=200,
            details={"username": current_user.get("username")},
        )
    except Exception:
        pass

    return {"status": "success", "message": "Successfully logged out and revoked token."}


@auth_router.post("/users", status_code=status.HTTP_201_CREATED)
def create_user(
    req: CreateUserRequest,
    request: Request,
    current_user: Dict[str, Any] = Depends(require_role(UserRole.ADMIN)),
) -> Dict[str, Any]:
    """Creates a new system user. Requires ADMIN role and NIST SP 800-63B password compliance."""
    is_valid, err_msg = validate_password_strength(req.password)
    if not is_valid:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=err_msg,
        )

    try:
        user_repo = UserRepository()
        existing = user_repo.get_by_username(req.username)
        if existing:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Username '{req.username}' is already registered.",
            )

        pwd_hash, salt = hash_password(req.password)
        user_id = f"user_{uuid.uuid4().hex[:10]}"
        user_repo.create(
            user_id=user_id,
            username=req.username,
            email=req.email,
            password_hash=pwd_hash,
            salt=salt,
            role=req.role.value,
        )

        client_ip = request.client.host if request.client else "unknown"
        AuditRepository().record(
            request_id=f"user_create_{uuid.uuid4().hex[:8]}",
            action="USER_CREATED",
            resource_type="user",
            resource_id=user_id,
            user_id=current_user.get("sub"),
            client_ip=client_ip,
            status_code=201,
            details={"username": req.username, "email": req.email, "role": req.role.value},
        )
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="User management storage temporarily unavailable.",
        )

    return {
        "status": "created",
        "user_id": user_id,
        "username": req.username,
        "email": req.email,
        "role": req.role.value,
    }


@auth_router.get("/users", status_code=status.HTTP_200_OK)
def list_users(
    current_user: Dict[str, Any] = Depends(require_role(UserRole.ADMIN)),
) -> Dict[str, Any]:
    """Lists registered system users. Requires ADMIN role."""
    try:
        users = UserRepository().list_all()
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="User management storage temporarily unavailable.",
        )
    return {"status": "success", "count": len(users), "users": users}
