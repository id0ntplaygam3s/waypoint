"""Admin password hashing - stdlib only, no project imports.

Deliberately dependency-free so it runs anywhere, including inside the
published image (README quick start):

    docker compose run --rm waypoint python -m wp.passwd 'change-me'

From a bare checkout without Docker:

    python -m wp.passwd 'change-me'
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


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2 or not sys.argv[1]:
        sys.exit("usage: python -m wp.passwd '<password>'")
    print(hash_password(sys.argv[1]))