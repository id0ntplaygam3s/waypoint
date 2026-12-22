"""Admin password hashing + the `python -m wp.passwd` CLI used by the
README quick start (also inside the published image)."""
import os
import re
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


def _run_cli(args, stdin_text=None):
    return subprocess.run([sys.executable, "-m", "wp.passwd", *args],
                          capture_output=True, text=True, timeout=30,
                          cwd=_REPO_ROOT, input=stdin_text)


_HASH_RE = re.compile(r"pbkdf2\$[0-9a-f]+\$[0-9a-f]+")


def test_cli_prompt_mode_no_history():
    """No argument -> hidden prompt (typed twice), hash on stdout. Without
    a TTY getpass falls back to reading stdin, so the pipe stands in for
    typing; either way the password never appears in argv."""
    r = _run_cli([], stdin_text="prompt-pw\nprompt-pw\n")
    assert r.returncode == 0, r.stderr
    h = _HASH_RE.search(r.stdout)
    assert h, r.stdout
    assert verify_password("prompt-pw", h.group(0))


def test_cli_prompt_mismatch_fails():
    r = _run_cli([], stdin_text="one\ntwo\n")
    assert r.returncode != 0
    assert "did not match" in r.stderr + r.stdout


def test_cli_prompt_empty_fails():
    r = _run_cli([], stdin_text="\n\n")
    assert r.returncode != 0


def test_cli_usage_error():
    r = _run_cli(["a", "b"])
    assert r.returncode != 0
    assert "usage" in (r.stderr + r.stdout).lower()