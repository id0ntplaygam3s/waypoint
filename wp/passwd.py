"""Admin password hashing - stdlib only, no project imports.

Deliberately dependency-free so the README quick start can compute a hash
from a bare checkout, before installing anything:

    python -c "from wp.passwd import hash_password; print(hash_password('change-me'))"
"""
import hashlib
import hmac
import secrets


def hash_password(pw: str, salt: str | None = None) -> str:
    salt = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", pw.encode(), salt.encode(), 200_000)
    return f"pbkdf2${salt}${dk.hex()}"


def verify_password(pw: str, stored: str) -> bool:
    try:
        _, salt, _ = stored.split("$")
        return hmac.compare_digest(hash_password(pw, salt), stored)
    except Exception:  # noqa: BLE001
        return False