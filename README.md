# Waypoint

**Predictive load balancer for home-lab LLM fleets — every request goes to the machine expected to finish it soonest.**

[![tests](https://github.com/id0ntplaygam3s/waypoint/actions/workflows/ci.yml/badge.svg)](https://github.com/id0ntplaygam3s/waypoint/actions/workflows/ci.yml)
[![Docker Pulls](https://img.shields.io/docker/pulls/id0ntplaygam3s/waypoint)](https://hub.docker.com/r/id0ntplaygam3s/waypoint)
![version](https://img.shields.io/badge/version-0.3.2-blue)
[![license: MIT + Commons Clause](https://img.shields.io/badge/license-MIT_+_Commons_Clause-green)](LICENSE)

![Waypoint dashboard](docs/screenshot-dashboard.png)

## The problem

You have several boxes running OpenAI-compatible inference engines (llama.cpp
servers, vLLM, …) with different speeds, different models, and engines that
unload from VRAM when idle. A plain round-robin proxy or a hardcoded priority
list makes bad choices:

- it dumps the next request on a box that is still **cold-loading** a model
  (tens of seconds) while an idle, warm box sits next to it;
- it stacks requests behind a **full** box while others have free slots;
- it ignores that the boxes are **not equally fast** (an RTX 3060 box and a
  4090 box decode at very different rates);
- round-robin **breaks prompt caching** — the same conversation keeps hopping
  between boxes and re-prefills the whole prompt every time.

## How it works

Waypoint learns each backend's real behavior from live traffic (EWMA, seeded
from config) and scores every incoming request against every backend:

```
ETA = load_wait + queue_wait + prefill + decode − cache_discount

load_wait      cold-load time, if the engine is idle/loading (learned, seeded fallback)
queue_wait     time until the earliest in-flight job on that box finishes
               (stale overruns are priced by time actually elapsed, not 0)
prefill        input_tokens / prefill_tps        (learned EWMA; seed fallback)
decode         predicted_out_tokens / decode_tps (learned EWMA; seed fallback)
cache_discount prefill × (1 − hit_factor) when session stickiness points here
```

The request goes to the lowest-ETA backend with a free slot. Waiting happens
**in the router**, re-scored whenever a slot frees or a machine changes state;
aging bounds the wait so long requests can't starve behind short ones.
Predicted output length is the learned mean output length across the fleet,
capped by the client's `max_tokens` when set — not the client's guess.

```mermaid
flowchart LR
    C[client<br/>OpenAI API] -->|chat/completions| R[router queue]
    R -->|score: load + queue<br/>+ prefill + decode| S{ETA per backend}
    S -->|lowest ETA wins| B1[backend A<br/>warm, free slot]
    S --> B2[backend B<br/>cold load]
    S --> B3[backend C<br/>full]
    B1 -->|streamed response| C
    B1 -.->|measured speed,<br/>output length, cold load| L[(learner<br/>EWMA + SQLite)]
    L -.->|priors for next ETA| S
```

Every decision is logged with its full breakdown (queue / cold load /
prefill / generation), the alternatives considered, and the measured actual
duration — the dashboard shows predicted vs actual side by side.

## Features

- **Drop-in OpenAI-compatible proxy** — `/v1/chat/completions` (streaming and
  not), `/v1/models`; point any OpenAI client at it and change nothing else.
- **Predictive routing** with queue, aging, cold-load awareness and failover
  (a backend that fails a request is avoided for that request).
- **Online learning** (EWMA) of decode speed, prefill speed, cold-load time
  and output lengths; config values are priors that fade as real data arrives.
  Persists in SQLite across restarts.
- **Health probing that doesn't wake sleeping engines** — a plain `GET
  /health` on a slow pace for quiet backends, fast pace while busy or suspect;
  engine-reported facts (models, context window, vision, idle-unload window)
  override config while the engine is reachable, so config drift self-heals.
- **Session stickiness** — same conversation keeps hitting the same box
  (prompt cache reuse), with a TTL and a cache discount in the ETA math.
- **Model aliases** — one client-facing model name can reach boxes that
  advertise different upstream ids (`serves` map).
- **Dashboard** — public live view (fleet states, speeds, decisions with ETA
  breakdowns) plus a sign-in-only admin area (add/edit/remove backends, live
  settings, password change). No CDN, no build step, single HTML file.
- **Single container**, non-root, ~3 dependencies (starlette, uvicorn, httpx),
  no database server, no message queue.

## Use cases

- A home lab with 2+ GPU boxes running different quantizations/models, and
  you want one endpoint that uses all of them well.
- Engines that unload from VRAM when idle (cold loads of 10–90 s are common) —
  Waypoint avoids waking a box when a warm one can take the request.
- Mixed-speed fleets where "least connections" or round-robin systematically
  picks the slow box.
- Local tooling (agents, IDE assistants, scripts) that should survive a box
  going offline without reconfiguration.

## Quick start (Docker Compose)

```bash
git clone https://github.com/id0ntplaygam3s/waypoint.git
cd waypoint

# 1. config: backends + client keys
cp config.example.json config.json
$EDITOR config.json          # set your engines' base_url/models; client api_keys

# 2. admin password (login is disabled until this is set)
python -c "from wp.passwd import hash_password; print(hash_password('change-me'))"
# (wp/passwd.py is stdlib-only, so this works from a bare checkout)
# paste the printed pbkdf2$... string into config.json as admin_password_hash

# 3. upstream engine keys (referenced by NAME from config.json)
cp .env.example .env
$EDITOR .env

# 4. go
docker compose up -d
```

Dashboard: <http://localhost:4010/> — the live view is public on your LAN;
the Admin area needs the password from step 2.

No Docker? Run it directly: `pip install -r requirements.txt` then
`python -m wp config.json`.

## Configuration

`config.json` (see `config.example.json` for a commented full example).

### `settings`

| key | default | meaning |
|---|---|---|
| `listen_host` / `listen_port` | `0.0.0.0` / `4010` | where Waypoint listens |
| `api_keys` | `[]` | client Bearer keys for `/v1/*`; a request without one of these keys is rejected — set at least one |
| `default_model` | `""` | what the `auto`/`fast`/`best` aliases resolve to (single-model fleets infer it) |
| `admin_password_hash` | `""` | `pbkdf2$salt$hex` from `hash_password()`; login disabled while empty |
| `probe_interval_s` | `0.5` | fast `/health` pace (busy/suspect backends) |
| `probe_idle_interval_s` | `4.0` | slow pace for quiet backends (`0` = always fast) |
| `probe_timeout_s` / `probe_fail_strikes` | `0.8` / `2` | probe timeout; consecutive failures before a backend is marked offline |
| `queue_max_wait_s` | `120` | safety net: forced dispatch after this wait |
| `stickiness_ttl_s` | `900` | how long a session keeps preferring its box |
| `output_len_default` | `400` | predicted output length before anything is learned |
| `request_timeout_s` | `600` | upstream request timeout |
| `best_order` | `[]` | backend ids, best quality first (used by the `best` alias) |

### `backends[]`

| key | meaning |
|---|---|
| `id`, `name` | identifier and display name |
| `base_url` | OpenAI-compatible endpoint, e.g. `http://192.0.2.10:8080/v1` |
| `health_url` | probe URL (default: `base_url` host root + `/health`) |
| `api_key_env` / `api_key` | upstream key: env-var **name** (preferred) or direct value (local file only) |
| `models` | upstream model ids served here |
| `serves` | client-facing name → upstream wire id map (see below) |
| `slots` | parallel inference slots (engines vary: 1–4 is typical) |
| `tools`, `vision` | capability flags; engine-reported facts override while reachable |
| `max_context` | context window in tokens (`0` = unknown) |
| `seed_decode_tps`, `seed_prefill_tps`, `seed_cold_load_s` | learning priors (`0` = learn from scratch) |
| `idle_unload_s` | known idle-unload window (engine-reported wins) |
| `quality` | quality rank for the `best` alias |
| `enabled` | `false` disables without deleting |

### Model names and aliases

- **A real model name** (e.g. `my-model`) routes to any backend that serves
  it. With a `serves` map, one client-facing name reaches boxes advertising
  different upstream ids.
- **`auto`** — full ETA routing (the default behavior).
- **`fast`** — skip ETA, pick the backend with the highest learned decode speed.
- **`best`** — pick by your configured `best_order` (or `quality`), ignoring
  speed.

## API examples

```bash
# list models (union of what the fleet serves)
curl -H "Authorization: Bearer change-me-client-key" \
  http://localhost:4010/v1/models

# chat completion — "auto" lets Waypoint pick the box
curl http://localhost:4010/v1/chat/completions \
  -H "Authorization: Bearer change-me-client-key" \
  -H "Content-Type: application/json" \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "hi"}]}'

# streaming works exactly like any OpenAI endpoint
curl -N http://localhost:4010/v1/chat/completions \
  -H "Authorization: Bearer change-me-client-key" \
  -H "Content-Type: application/json" \
  -d '{"model": "auto", "stream": true, "messages": [{"role": "user", "content": "hello"}]}'
```

## Backend requirements

Waypoint needs two things from each engine:

1. **An OpenAI-compatible `/v1` endpoint** (chat completions, streaming).
2. **A non-waking `GET /health`** returning JSON. All fields optional —
   whatever the engine reports overrides config while reachable; anything
   missing falls back to config values:

| field | type | meaning |
|---|---|---|
| `loading` | bool | model is loading right now |
| `loaded` | bool | model is in memory (warm) |
| `model` | string | model id currently loaded |
| `max_context` | int | context window (tokens) |
| `images` | bool | accepts image input (vision) |
| `idle_unload_s` (or `idle_unload`) | number | seconds of idle before unloading |
| `unload_after_s` + `load_time_s` | numbers | alternative: idle-unload window is inferred as `unload_after_s − load_time_s` |

An engine without `/health` still works — set its state fields in config and
Waypoint probes liveness only (no cold-load awareness, no self-healing facts).

### Tested engines

Developed and tested against **llama.cpp-style OpenAI servers** (including
their idle-unload behavior) and a built-in fake engine used by the test
suite. Any server exposing the two things above should work, but other
engines (vLLM, TGI, …) are untested — please file an issue with results.

## Security notes

- Built for a **trusted LAN**. There is no TLS; put a reverse proxy in front
  before exposing it anywhere else.
- Client keys are plain Bearer tokens in config; upstream engine keys are
  referenced by env-var name and never appear in logs, API responses or the
  dashboard (the admin form shows them blank; blank = keep existing).
- Admin password is stored as PBKDF2-SHA256 (200k iterations) and login is
  disabled until you set one. Admin sessions are httponly cookies with a
  sliding TTL.
- The container runs as a non-root user (uid 10001); config, keys and the
  learned-stats DB live on a mounted volume, never in the image.

## Limitations

- **Single process, no HA** — one Waypoint instance routes for your fleet;
  if it dies, clients must fail over themselves. State lives in one SQLite
  file on the mounted volume.
- **Learning needs traffic** — seeds help, but predictions converge over the
  first days of real use; a freshly wiped DB routes on priors alone.
- **Per-backend, not per-model speed** — the learner tracks each box, so a
  box serving two models gets one blended speed estimate.
- **No TLS, no rate limiting, no multi-tenant auth** — one shared client-key
  list, one admin password.
- Queue lives in the router's memory; restarting Waypoint drops in-flight
  queued requests (clients retry).

## Development & testing

```bash
pip install -r requirements.txt pytest pytest-asyncio
python -m pytest -q          # full suite, ~1-2 min, no real backends needed
```

The test suite drives the real router/proxy/learner against
`tests/fake_backend.py` — a fake OpenAI-compatible engine with configurable
speed, cold-load and failure behavior — over real local HTTP, so streaming,
SSE and failure paths are exercised end to end.

Optional benchmarks (both self-contained, simulated fleets):

- `scripts/bench_router.py` — Waypoint's ETA routing vs round-robin /
  least-connections / oracle on simulated fleets.
- `scripts/bench_overhead.py` — per-request overhead of routing through
  Waypoint vs direct.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Short version: keep it dependency-
light, Python 3.12-compatible, no secrets or personal data in the repo, and
keep the test suite green.

## License

Waypoint is source-available under the [MIT License](LICENSE) plus the
[Commons Clause](https://commonsclause.com/) License Condition v1.0 (see
[LICENSE](LICENSE)): use, modify, fork and redistribute it for any purpose,
including commercial and internal business use - but you may not Sell it,
which includes charging for Waypoint or access to it, and selling a product
or service whose value derives substantially from it. Redistributions must
carry both notices.
