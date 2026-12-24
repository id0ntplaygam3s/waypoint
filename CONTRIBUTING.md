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

## Documentation

User-facing docs live in `docs/` (index: `docs/README.md`) and in the
README. When a change touches config keys, HTTP endpoints or headers, or the
dashboard UI, update the matching page in the same PR: new or renamed keys
go in `docs/config-reference.md`, endpoints in `docs/api.md`, behaviour in
`docs/concepts.md` or the relevant guide. The report-only script
`scripts/docs_coverage.py` lists config keys and routes that no page
mentions.

## Pull requests

1. Fork + branch from `main`.
2. Keep changes focused; one concern per PR.
3. `python -m pytest -q` must pass.
4. Update `docs/` when config, API or UI changed (the PR template has a
   checkbox for it).
5. Describe what and why in the PR; link any issue.
6. The maintainer reviews and merges — `main` is protected, so every change
   lands through a pull request.
