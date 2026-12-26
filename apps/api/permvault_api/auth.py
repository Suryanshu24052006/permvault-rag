"""Token verification, and issuing for the demo identities."""

import time
from collections.abc import Mapping
from typing import Any, Literal

import jwt

from permvault_api.settings import Settings

ALGORITHM = "HS256"
TOKEN_SECONDS = 15 * 60

DemoUser = Literal["user_finance", "user_intern", "admin"]
DEMO_USERS: dict[DemoUser, tuple[str, list[str]]] = {
    "user_finance": ("acme", ["finance"]),
    "user_intern": ("acme", ["intern"]),
    "admin": ("acme", ["admin"]),
}


class InvalidTokenError(Exception):
    pass


def verify_token(token: str, settings: Settings) -> Mapping[str, Any]:
    """Signature, issuer, audience and expiry. Tenant and roles are checked by AclContext."""
    try:
        claims: dict[str, Any] = jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[ALGORITHM],
            audience=settings.jwt_audience,
            issuer=settings.jwt_issuer,
            options={"require": ["exp", "iss", "aud"]},
        )
    except jwt.InvalidTokenError as exc:
        raise InvalidTokenError from exc
    return claims


def issue_token(settings: Settings, *, user_id: str, tenant_id: str, roles: list[str]) -> str:
    now = int(time.time())
    return jwt.encode(
        {
            "sub": user_id,
            "tenant_id": tenant_id,
            "roles": roles,
            "iss": settings.jwt_issuer,
            "aud": settings.jwt_audience,
            "iat": now,
            "exp": now + TOKEN_SECONDS,
        },
        settings.jwt_secret,
        algorithm=ALGORITHM,
    )
