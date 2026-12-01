"""Signed customer identity (JWT, HS256). The customer id used anywhere comes only from here."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import jwt

from support_agent.config import PUBLIC_JWT_SECRETS, Settings, get_settings

ISSUER = "pulsefit-channel-adapter"
AUDIENCE = "support-agent"


class AuthError(Exception):
    pass


class InsecureSecretError(RuntimeError):
    """The signing secret is one of the values published in this repository."""


def require_private_jwt_secret(settings: Settings | None = None) -> None:
    """Refuse to serve with a public signing secret: anyone could forge tokens with it."""
    settings = settings or get_settings()
    if settings.jwt_secret.get_secret_value() in PUBLIC_JWT_SECRETS:
        raise InsecureSecretError(
            "JWT_SECRET is the public default from this repository. Set a random value of at "
            "least 32 bytes, e.g. the output of: "
            'python -c "import secrets; print(secrets.token_urlsafe(48))"'
        )


@dataclass(frozen=True)
class Identity:
    tenant_id: str
    customer_id: str


def issue_token(
    customer_id: str,
    tenant_id: str,
    *,
    ttl: timedelta = timedelta(hours=1),
    settings: Settings | None = None,
) -> str:
    """Token a channel adapter would issue after authenticating the customer (demo/tests)."""
    settings = settings or get_settings()
    now = datetime.now(UTC)
    claims = {
        "sub": customer_id,
        "tenant": tenant_id,
        "iss": ISSUER,
        "aud": AUDIENCE,
        "iat": now,
        "exp": now + ttl,
        "jti": uuid.uuid4().hex,
    }
    return jwt.encode(
        claims, settings.jwt_secret.get_secret_value(), algorithm=settings.jwt_algorithm
    )


def verify_token(token: str, settings: Settings | None = None) -> Identity:
    settings = settings or get_settings()
    try:
        claims = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=[settings.jwt_algorithm],
            audience=AUDIENCE,
            issuer=ISSUER,
            options={"require": ["sub", "tenant", "exp"]},
        )
    except jwt.PyJWTError as exc:
        raise AuthError(str(exc)) from exc
    return Identity(tenant_id=str(claims["tenant"]), customer_id=str(claims["sub"]))
