# Architecture and contributing

What is inside the container, how the pieces talk, and how to change the
code without breaking the rules of the house.

Applies to v0.6.3.

## Process model

One process, one container: a Starlette app served by uvicorn, built in
`server.py`. No workers, no sidecars, no external database - learned state
is a SQLite file on the mounted volume. The whole package is ~5.4k lines of
Python 3.12 on top of three pinned dependencies (starlette, uvicorn,
httpx). Keeping it dependency-light is a project rule, not a preference.

## Module map

| Module | Responsibility |
| --- | --- |
| `wp/__main__.py` | Entry point: `python -m wp <config> --db <path>` |
| `wp/config.py` | Load/validate/save `config.json`; type coercion at the door; env overrides |
| `wp/server.py` | Route table, auth/CSRF, admin API, dashboard serving, healthcheck surface |
| `wp/proxy.py` | Client API handlers, alias resolution, stickiness, queueing and sheds |
| `wp/router.py` | ETA scoring: queue residue, cold prior, prefill, decode; candidate filtering |
| `wp/stats.py` | Learner: per-backend EWMAs, SQLite persistence |
| `wp/backends.py` | Prober, backend states, `eff()` manual > detected > default resolution |
| `wp/discovery.py` | Metadata polling (`/props`, `/v1/models`) into the detected store |
| `wp/occupancy.py` | Optional `/metrics` live-block polling (engine-reported occupancy) |
| `wp/thermal.py` | GPU temperature guard with hysteresis |
| `wp/passwd.py` | `python -m wp.passwd`: password -> pbkdf2 hash for config |
| `wp/dashboard/` | The single-page dashboard (static assets) |

## Data flow

```mermaid
flowchart TB
  subgraph background
    P[prober /health] --> B[backend states]
    D[discovery /props /v1/models] --> B
    O[occupancy /metrics] --> B
    T[thermal /metrics] --> B
  end
  subgraph request
    C[client] --> S[server: auth + shape]
    S --> X[proxy: alias + stickiness + queue]
    X --> R[router: ETA score]
    R --> E[engine dispatch + stream]
  end
  B --> R
  E -.->|actuals| L[stats: EWMA learner]
  L -.-> R
  L --> DB[(waypoint.db, wp-data volume)]
```

Background loops keep `backends.py` state fresh; the router reads that state
plus the learner; completions feed the learner; the learner persists to
SQLite. Nothing else is scheduled.

## Tests

```bash
python -m pytest -q
```

The suite (~320 tests) runs against `tests/fake_backend.py`, a fake
OpenAI-compatible engine over real local HTTP, so streaming, SSE, queues,
failover and failure paths are exercised end to end without GPU boxes.
Keep it green; add a regression test with every bug fix.

## Contributing

1. Branch from `main`, keep changes small and focused.
2. Run the test suite; it is a required check on pull requests.
3. **Update the docs when config, API or UI changes.** New or renamed keys
   belong in [config-reference.md](config-reference.md), new endpoints in
   [api.md](api.md), behaviour changes in [concepts.md](concepts.md) or the
   relevant guide. The PR template has a checkbox for it.
4. Follow the house rules in [CONTRIBUTING.md](../CONTRIBUTING.md): no
   dependencies beyond the three pinned packages, no secrets or personal
   data in committed files, ASCII-only source.
5. Open a PR against `main`; it merges with rebase (linear history). Do not
   push to `main` directly.

Commit messages follow `<area>: <what>` style, e.g. `router: engine-reported
occupancy` or `docs: refresh screenshots`.

## Releases

Handled by the release workflow (see [operations.md](operations.md#upgrading)):
a human version via `workflow_dispatch` or a `v*` tag drives build, push and
the GitHub Release; `-rc` tags skip `:latest`.

## Next steps

- Behaviour in detail: [concepts.md](concepts.md)
- User-facing docs index: [README.md](README.md)