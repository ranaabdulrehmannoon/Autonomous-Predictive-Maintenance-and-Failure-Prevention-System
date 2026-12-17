"""Password hashing and access tokens."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

from predmaint_api.config import ApiSettings
from predmaint_api.errors import AuthenticationError

_hasher = PasswordHasher()  # Argon2id with the library's recommended parameters

# Verified when the account does not exist, so a login attempt costs the same
# time whether or not the email is registered.
_DUMMY_HASH = _hasher.hash("timing-equalisation-placeholder")

TOKEN_TYPE = "access"  # noqa: S105 - a token type label, not a secret


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password: str, hashed: str | None) -> bool:
    """Check ``password`` against ``hashed``; a missing hash never verifies."""
    try:
        return _hasher.verify(hashed or _DUMMY_HASH, password) and hashed is not None
    except (VerificationError, InvalidHashError):
        return False


def needs_rehash(hashed: str) -> bool:
    """True when the stored hash uses weaker parameters than the current ones."""
    return _hasher.check_needs_rehash(hashed)


@dataclass(frozen=True)
class TokenPayload:
    user_id: int
    expires_at: datetime
    token_id: str


def create_access_token(user_id: int, settings: ApiSettings) -> tuple[str, int]:
    """Return ``(token, lifetime_in_seconds)``.

    The token carries only the user id. Role and active status are read from
    the database on every request, so demoting or deactivating a user takes
    effect immediately instead of when the token expires.
    """
    lifetime = timedelta(minutes=settings.access_token_expire_minutes)
    now = datetime.now(UTC)
    claims = {
        "sub": str(user_id),
        "type": TOKEN_TYPE,
        "iat": now,
        "exp": now + lifetime,
        "jti": uuid4().hex,
    }
    token = jwt.encode(
        claims, settings.jwt_secret.get_secret_value(), algorithm=settings.jwt_algorithm
    )
    return token, int(lifetime.total_seconds())


def decode_access_token(token: str, settings: ApiSettings) -> TokenPayload:
    """Validate signature, expiry and shape.

    Raises:
        AuthenticationError: The token is expired, malformed or not signed by us.
    """
    try:
        claims = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=[settings.jwt_algorithm],  # pinned: never trust the header's alg
            options={"require": ["exp", "sub", "iat"]},
        )
        if claims.get("type") != TOKEN_TYPE:
            raise jwt.InvalidTokenError("wrong token type")
        return TokenPayload(
            user_id=int(claims["sub"]),
            expires_at=datetime.fromtimestamp(claims["exp"], UTC),
            token_id=str(claims.get("jti", "")),
        )
    except jwt.ExpiredSignatureError as exc:
        raise AuthenticationError("The access token has expired.") from exc
    except (jwt.InvalidTokenError, ValueError, KeyError) as exc:
        raise AuthenticationError("The access token is invalid.") from exc
