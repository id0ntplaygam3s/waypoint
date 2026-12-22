"""Admin password hashing - stdlib only, no project imports.

Deliberately dependency-free so it runs anywhere, including inside the
published image (README quick start):

    docker compose run --rm waypoint python -m wp.passwd

With no argument the password is typed at two hidden prompts, so it never
lands in shell history (when stdin is not a terminal - e.g. scripted use -
the lines are read plainly instead). Passing it as an argument
(`python -m wp.passwd 'change-me'`) still works but leaves the password in
your shell history and process list - prefer the prompt.
"""
import getpass
import hashlib
import hmac
import secrets
import sys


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


def _secret(prompt: str) -> str:
    """With a terminal: hidden input (getpass). Without one (piped stdin):
    a plain line read from stdin - getpass itself blocks on console input
    when stdin is not a TTY on some platforms, so decide explicitly."""
    if sys.stdin.isatty():
        return getpass.getpass(prompt)
    sys.stderr.write(prompt)
    sys.stderr.flush()
    line = sys.stdin.readline()
    if not line:
        sys.exit("no password given on stdin")
    return line.rstrip("\r\n")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        sys.exit("usage: python -m wp.passwd          "
                 "(hidden prompt - nothing lands in shell history)\n"
                 "       python -m wp.passwd '<pw>'   "
                 "(argv: visible in shell history - avoid)")
    if len(sys.argv) == 2:
        pw = sys.argv[1]
        if not pw:
            sys.exit("usage: python -m wp.passwd '<password>' "
                     "(or run with no argument for the hidden prompt)")
    else:
        pw = _secret("Admin password: ")
        again = _secret("Repeat:         ")
        if pw != again:
            sys.exit("passwords did not match")
        if not pw:
            sys.exit("empty password")
    print(hash_password(pw))