"""
FastAPI Security Middleware and Dependency Guards (Stage 4D).
Provides bearer token extraction, RBAC enforcement, sliding-window rate limiting,
and request audit logging.
"""

from collections import defaultdict
from datetime import datetime, timezone
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from fastapi import Depends, Header, HTTPException, Request, Response, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from src.config import is_cwru_research_enabled
from src.security.auth import (
    AuthenticationStorageError,
    UserRole,
    is_role_sufficient,
    verify_access_token,
)
from src.storage.db import AuditRepository

bearer_scheme = HTTPBearer(auto_error=False)


async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
) -> Dict[str, Any]:
    """
    FastAPI dependency that extracts and validates the bearer token from the Authorization header.
    Raises HTTP 401 if missing, invalid, or expired; HTTP 503 if revocation storage is unavailable.
    """
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or malformed Authorization header. Expected Bearer <token>",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        payload = verify_access_token(credentials.credentials)
    except AuthenticationStorageError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service temporarily unavailable.",
        )

    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired access token. Please re-authenticate.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Attach raw token for logout revocation
    payload["raw_token"] = credentials.credentials
    return payload


async def get_optional_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
) -> Optional[Dict[str, Any]]:
    """
    FastAPI dependency for endpoints that accept both authenticated and unauthenticated callers.
    Fails closed with HTTP 503 if a bearer token is supplied while revocation storage is unavailable.
    """
    if credentials is None:
        return None
    try:
        return verify_access_token(credentials.credentials)
    except AuthenticationStorageError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service temporarily unavailable.",
        )


def require_role(min_role: UserRole) -> Callable:
    """
    FastAPI dependency factory enforcing that the authenticated caller possesses
    a role equal to or higher than min_role.
    """
    async def role_checker(current_user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
        user_role = current_user.get("role", "")
        if not is_role_sufficient(user_role, min_role):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Access denied. Required role: '{min_role.value}', your role: '{user_role}'.",
            )
        return current_user

    return role_checker


def require_cwru_research_enabled() -> None:
    """
    FastAPI dependency enforcing system-wide CWRU research inference gating.
    Rejects requests with HTTP 403 Forbidden unless ENABLE_CWRU_RESEARCH_INFERENCE is explicitly enabled.
    """
    if not is_cwru_research_enabled():
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "CWRU research inference is disabled by configuration (ENABLE_CWRU_RESEARCH_INFERENCE=false). "
                "Research benchmark models require explicit activation for local testing."
            ),
        )


# -------------------------------------------------------------
# Rate Limiting
# -------------------------------------------------------------

class RateLimiter:
    """
    Sliding-window in-memory rate limiter scoped strictly to a single Python process /
    serverless function instance. Not globally synchronized across Vercel serverless instances;
    global edge rate limiting should be configured via Vercel Firewall / platform controls.
    """

    def __init__(self, requests_limit: int = 120, window_seconds: int = 60) -> None:
        self.requests_limit = requests_limit
        self.window_seconds = window_seconds
        self._history: Dict[str, List[float]] = defaultdict(list)

    def check_rate_limit(self, client_key: str) -> Tuple[bool, int]:
        """
        Returns (is_allowed, retry_after_seconds).
        Cleans expired timestamps outside window.
        """
        now = time.time()
        cutoff = now - self.window_seconds

        timestamps = [t for t in self._history[client_key] if t > cutoff]
        self._history[client_key] = timestamps

        if len(timestamps) >= self.requests_limit:
            oldest = timestamps[0]
            retry_after = max(1, int(self.window_seconds - (now - oldest)))
            return False, retry_after

        self._history[client_key].append(now)
        return True, 0


# Global rate limiter instances
api_rate_limiter = RateLimiter(requests_limit=180, window_seconds=60)
auth_rate_limiter = RateLimiter(requests_limit=40, window_seconds=60)


async def enforce_api_rate_limit(request: Request) -> None:
    """FastAPI dependency to rate limit standard API calls."""
    client_ip = request.client.host if request.client else "unknown"
    allowed, retry_after = api_rate_limiter.check_rate_limit(client_ip)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Too many requests. Rate limit is {api_rate_limiter.requests_limit} req/{api_rate_limiter.window_seconds}s.",
            headers={"Retry-After": str(retry_after)},
        )


async def enforce_auth_rate_limit(request: Request) -> None:
    """FastAPI dependency to protect authentication endpoints against brute force."""
    client_ip = request.client.host if request.client else "unknown"
    allowed, retry_after = auth_rate_limiter.check_rate_limit(client_ip)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Too many login attempts. Please wait {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )
