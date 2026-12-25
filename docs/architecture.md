# Architecture and contributing

What is inside the container, how the pieces talk, and how to change the
code without breaking the rules of the house.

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
| `wp/engines.py` | Engine-profile registry: wire-shape knowledge, fingerprint rules, family resolution (display-only) |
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

## Limitations

- **Single process, no HA** - one Waypoint instance routes for your fleet;
  if it dies, clients must fail over themselves. State lives in one SQLite
  file on the mounted volume.
- **Learning needs traffic** - seeds help, but predictions converge over
  the first days of real use; a freshly wiped database routes on priors.
- **Greedy per-job scoring is myopic** - it will not pay a one-time cold
  load on a fast box to make future jobs faster, so contention-free
  sequential traffic sticks to whichever box is warm (see the benchmark
  appendix below).
- **Per-backend, not per-model speed** - the learner tracks each box, so a
  box serving two models gets one blended speed estimate.
- **No TLS, no rate limiting, no multi-tenant auth** - one shared client-key
  list, one admin password.
- The queue lives in memory; restarting Waypoint drops in-flight queued
  requests (clients retry).

## Appendix: simulated benchmark

> The numbers come from a simulation, not a real GPU fleet.
> `scripts/bench_router.py` drives the real router + learner against a
> time-compressed simulated fleet (50x by default): real token counts,
> modelled durations, machine speeds mirroring a measured home lab,
> synthetic arrival process. Read the tables as "how the routing math
> behaves under controlled conditions", not as a promise about your
> hardware.

Six policies share one fleet simulator and one seeded traffic stream: the
real router (`waypoint`), an `oracle` with perfect stats (a ceiling, not a
product), `bad_guess` (seeds only, no learning), `round_robin`,
`least_conn` and `fastest_seed`. Scenarios: `real_fleet`, `close` (speeds
within ~12%), `noisy` (close speeds + contention episodes), `hetero` (wide
speed spread). Profiles: `mixed`, `burst`, `sequential`. 4 scenarios x 3
profiles x 3 seeds x 2 repeats x 150 jobs = 432 runs per policy.

Reproduce (published seeds 20261221, 555111, 987654):

```bash
python scripts/bench_router.py --seed-base 20261221   # --quick for a smoke matrix
```

Mean job time (sim-seconds, mean over 3 seeds, lower is better):

| scenario / profile | waypoint | round_robin | least_conn | fastest_seed | bad_guess | oracle |
| --- | --- | --- | --- | --- | --- | --- |
| close / burst | 14.6 | 21.9 | 11.7 | 215.4 | 13.9 | 12.7 |
| close / mixed | 13.0 | 18.6 | 11.3 | 222.1 | 13.5 | 10.4 |
| close / sequential | 5.2 | 5.7 | 5.2 | 5.2 | 5.2 | 5.2 |
| hetero / burst | 16.6 | 40.1 | 9.3 | 76.8 | 12.9 | 9.3 |
| hetero / mixed | 20.9 | 60.1 | 13.1 | 84.4 | 19.3 | 12.0 |
| hetero / sequential | 4.4 | 5.2 | 2.5 | 2.5 | 9.2 | 2.6 |
| noisy / burst | 79.3 | 186.8 | 130.9 | 943.1 | 73.2 | 36.8 |
| noisy / mixed | 76.2 | 126.8 | 117.7 | 672.2 | 63.3 | 31.5 |
| noisy / sequential | 13.8 | 13.7 | 13.5 | 13.5 | 13.5 | 12.2 |
| real_fleet / burst | 40.2 | 122.4 | 42.4 | 95.0 | 48.7 | 23.6 |
| real_fleet / mixed | 56.1 | 202.2 | 64.0 | 101.6 | 51.2 | 21.6 |
| real_fleet / sequential | 19.2 | 11.6 | 2.8 | 2.8 | 24.3 | 3.9 |

Reading this honestly:

- **It is not a clean sweep.** Against the best naive policy per cell:
  per-job latency 5 wins / 1 tie / 6 losses.
- **Where it wins: contested fleets.** In the `noisy` and `real_fleet`
  mixed/burst cells it beats `least_conn` by 5-39% per job and drains the
  fleet 15-38% faster. Static policies collapse there (`fastest_seed`: up
  to 943 s/job).
- **Worst loss: contention-free sequential profiles.** There the optimal
  policy degenerates to "always use the fastest machine" - exactly what
  `fastest_seed` does. Greedy per-job scoring charges a fast box's cold-load
  prior on *every* dispatch and cannot justify paying a one-time cold load
  to make future jobs faster.
- **Learning added little over good seeds in this harness** - the config
  seeds dominate; the learner earns its keep when reality diverges.
- **Rejections flatter the latency means**: the router sheds waiters past
  the queue deadline (3.4% of jobs in the published run) while naive
  policies grow engine-side queues unboundedly.

`scripts/bench_overhead.py` measures per-request overhead of routing
through Waypoint vs direct.

## Next steps

- Behaviour in detail: [concepts.md](concepts.md)
- User-facing docs index: [README.md](README.md)
