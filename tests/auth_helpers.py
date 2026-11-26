"""
Authentication and Authorization Test Helpers for Stage 5B.
Provides signed JWT tokens and headers for test clients across roles.
"""

from typing import Dict
from src.security.auth import UserRole, create_access_token


def get_auth_token(role: str = "ADMIN", username: str = "admin") -> str:
    """Generates a valid signed JWT access token for testing."""
    return create_access_token(
        user_id=f"test_uid_{username}",
        username=username,
        role=role,
    )


def get_auth_headers(role: str = "ADMIN", username: str = "admin") -> Dict[str, str]:
    """Returns the HTTP Authorization Bearer header dictionary."""
    return {"Authorization": f"Bearer {get_auth_token(role, username)}"}
