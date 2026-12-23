# Contributing

Thanks for considering a contribution!

## Ground rules

- **One process, no dependencies beyond the stdlib + three pinned packages**
  (starlette, uvicorn, httpx). Keep it that way unless there is a strong case.
- **Python 3.12+** is the target (the Docker runtime is `python:3.12-slim`);
  avoid syntax that is newer than that.
- **No secrets in the repo.** Config files committed here must contain only
  env-var *names* or neutral placeholders (`change-me`, `192.0.2.x`). Real
  keys live in `.env` / the local `config.json`, both gitignored.
- **No personal data.** No real IPs, hostnames, usernames or machine names in
  code, comments, tests or docs. Use `gpu-box-1`, `192.0.2.10` style examples.

## Dev setup

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt pytest pytest-asyncio
```

## Tests

```bash
python -m pytest -q
```

The suite runs against `tests/fake_backend.py` — a fake OpenAI-compatible
engine served over real local HTTP — so streaming, SSE and failure paths are
exercised end to end without any real GPU boxes. Target: keep it green, and
add a regression test with every bug fix.

## Benchmarks (optional)

- `scripts/bench_router.py` — simulated-fleet comparison of routing policies.
- `scripts/bench_overhead.py` — per-request overhead of routing through
  Waypoint vs direct.

Both are self-contained and need no real backends.

## Pull requests

1. Fork + branch from `main`.
2. Keep changes focused; one concern per PR.
3. `python -m pytest -q` must pass.
4. Describe what and why in the PR; link any issue.

## Cutting a release

The version number is a human decision; everything after it is automated.
Merges to `main` only build-verify the image (the `docker-build` CI job) —
they never publish. To ship:

1. Land the release on `main` the usual way (version bump + CHANGELOG
   section, e.g. the `release 0.5.0: ...` commit).
2. **Actions → release → Run workflow**, leaving `version` empty picks up
   the newest CHANGELOG heading (or type one explicitly, e.g. `0.5.0`;
   a leading `v` is fine). Optionally add a `summary` one-liner for the
   release title. Pushing a `v*` tag does the same thing for git-tag
   purists.
3. The workflow then: refuses to re-tag an existing version, creates
   `vX.Y.Z` on the current `main`, extracts that version's CHANGELOG
   section as the release notes, builds the amd64 image, pushes
   `<user>/waypoint:X.Y.Z` (plus `:latest` for non-pre-releases) to Docker
   Hub, and creates the GitHub Release.

One-time repo setup (maintainers): add the `DOCKERHUB_USERNAME` and
`DOCKERHUB_TOKEN` repository secrets (Settings → Secrets and variables →
Actions). The token comes from hub.docker.com → Account Settings →
Personal access tokens with Read/Write permission on the image repo.
