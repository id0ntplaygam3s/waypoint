"""Admin password hashing + the `python -m wp.passwd` CLI used by the
README quick start (also inside the published image)."""
import os
import subprocess
import sys

from wp.passwd import hash_password, verify_password

# pin the CLI subprocess to the repo root (tests/ is one level down) so the
# test does not depend on the directory pytest happens to be launched from
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_hash_roundtrip():
    h = hash_password("s3cret-pw")
    assert h.startswith("pbkdf2$")
    assert verify_password("s3cret-pw", h)
    assert not verify_password("wrong", h)
    # salts differ per call; both verify
    assert verify_password("s3cret-pw", hash_password("s3cret-pw"))


def test_cli_prints_verifiable_hash():
    r = subprocess.run([sys.executable, "-m", "wp.passwd", "cli-test-pw"],
                       capture_output=True, text=True, timeout=30,
                       cwd=_REPO_ROOT)
    assert r.returncode == 0, r.stderr
    h = r.stdout.strip()
    assert verify_password("cli-test-pw", h)


def test_cli_usage_error():
    r = subprocess.run([sys.executable, "-m", "wp.passwd"],
                       capture_output=True, text=True, timeout=30,
                       cwd=_REPO_ROOT)
    assert r.returncode != 0
    assert "usage" in (r.stderr + r.stdout).lower()