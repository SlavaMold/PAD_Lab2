"""Small common authentication contract; business data stays in each service."""
import hashlib
import hmac
import os
import secrets
import time

import jwt
from fastapi import Header, HTTPException


def secret(name):
    value = os.environ.get(name, "")
    if len(value) < 32 or value.startswith("replace-"):
        raise RuntimeError(f"Configure {name}: at least 32 characters")
    return value


def password_hash(password):
    salt = secrets.token_hex(16)
    digest = hashlib.scrypt(password.encode(), salt=salt.encode(), n=16384, r=8, p=1).hex()
    return f"scrypt${salt}${digest}"


def password_matches(password, encoded):
    try:
        algorithm, salt, expected = encoded.split("$")
        actual = hashlib.scrypt(password.encode(), salt=salt.encode(), n=16384, r=8, p=1).hex()
        return algorithm == "scrypt" and hmac.compare_digest(expected, actual)
    except (ValueError, TypeError):
        return False


def issue_token(user):
    now = int(time.time())
    return jwt.encode({"sub": user.id, "role": user.role, "iat": now, "exp": now + 3600,
                       "iss": "lab2-identity", "aud": "lab2-services"}, secret("JWT_SECRET"), algorithm="HS256")


def authenticated(authorization: str = Header(default="")):
    try:
        scheme, token = authorization.split(" ", 1)
        if scheme.lower() != "bearer":
            raise ValueError()
        data = jwt.decode(token, secret("JWT_SECRET"), algorithms=["HS256"],
                          issuer="lab2-identity", audience="lab2-services",
                          options={"require": ["exp", "sub", "iat", "role"]})
        if not data["sub"] or data["role"] not in {"user", "admin"}:
            raise ValueError()
        return data
    except (ValueError, jwt.PyJWTError):
        raise HTTPException(401, "Требуется действующий токен", headers={"WWW-Authenticate": "Bearer"}) from None


def administrator(authorization: str = Header(default="")):
    user = authenticated(authorization)
    if user["role"] != "admin":
        raise HTTPException(403, "Нужны права администратора")
    return user


def internal(x_service_key: str = Header(default="")):
    if not hmac.compare_digest(x_service_key, secret("INTERNAL_SERVICE_KEY")):
        raise HTTPException(401, "Недействительный ключ сервиса")
