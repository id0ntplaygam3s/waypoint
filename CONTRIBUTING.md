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

## Adding a new engine

Engine knowledge lives in one registry: `wp/engines.py` (the module
docstring is authoritative). Rules:

1. **Verify first.** Run the engine and check the cells in
   `docs/compatibility.md`: chat/usage, stream/`[DONE]`, reasoning field
   name, tools, health probe, error shape. Documented-only knowledge gets
   a matrix row, NOT a profile - an unverified parser is clutter that rots.
2. Add an `EngineProfile`: family id, label, `verified` (date + method),
   short high-confidence `gaps`, `shape_notes`.
3. Identify engines by first-party signal first: an exact family-id match
   on `/health` `service` beats any shape inference - derivatives serve
   their parent's shapes (every llama.cpp-family engine sends the same
   `/props` pair), so a shared-shape rule can never name one. Add a shape
   fingerprint rule only on multiple strong signals from payloads existing
   polls already fetch - never extra requests. Ambiguity resolves to
   generic; an engine with no signal is pinned via the backend's `engine`
   field instead.
4. Tests: extend `tests/test_engines.py` (fingerprint rules, gaps, pin
   precedence).
5. Docs: flip the matrix row to live with date and version; update
   `docs/backends.md` if the contract grew.

## Commits and pull request titles

Subject line: `<area>: <what>`, imperative, 72 characters or fewer - the
release version for shipped changes (`0.6.6: ...`), otherwise a type such
as `docs:`, `fix:` or `chore:`. The `(#NN)` suffix on `main` comes from
the squash merge; do not type it yourself.

Keep the body to what and why, with durable detail. Leave out local
test-run counts, ephemeral state ("at ship time", branch hashes) and real
machine names or IPs; verification evidence belongs in the pull request
description. AI agents: `AGENTS.md` at the repo root carries the same
conventions plus a documentation routing table and the pre-PR checks.

## Pull requests

1. Fork + branch from `main`.
2. Keep changes focused; one concern per PR.
3. `python -m pytest -q` must pass.
4. Update `docs/` when config, API or UI changed (the PR template has a
   checkbox for it).
5. Describe what and why in the PR; link any issue.
6. The maintainer reviews and merges — `main` is protected, so every change
   lands through a pull request.

## Dev lane

The `dev` branch is the testing lane: every push builds the image and
pushes it as `waypoint:dev` (see `.github/workflows/dev.yml`), which never
touches `latest` or version tags. Try changes against `:dev` first; when
one earns its place, open a `dev` -> `main` pull request and ship it with a
`v*` tag through the normal release flow.
