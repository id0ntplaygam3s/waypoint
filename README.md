# Waypoint

**Predictive load balancer for home-lab LLM fleets — every request goes to the machine expected to finish it soonest.**

[![tests](https://github.com/id0ntplaygam3s/waypoint/actions/workflows/ci.yml/badge.svg)](https://github.com/id0ntplaygam3s/waypoint/actions/workflows/ci.yml)
[![Docker Pulls](https://img.shields.io/docker/pulls/id0ntplaygam3s/waypoint)](https://hub.docker.com/r/id0ntplaygam3s/waypoint)
![version](https://img.shields.io/github/v/release/id0ntplaygam3s/waypoint?label=version)
[![license: MIT + Commons Clause](https://img.shields.io/badge/license-MIT_+_Commons_Clause-green)](LICENSE)

![Waypoint dashboard](docs/screenshot-dashboard.png)

## Contents

- [The problem](#the-problem)
- [How it works](#how-it-works)
- [Slow is not dead](#slow-is-not-dead)
- [Features](#features)
- [Use cases](#use-cases)
- [How this compares](#how-this-compares)
- [Quick start (Docker Compose)](#quick-start-docker-compose)
- [Configuration](#configuration)
- [API examples](#api-examples)
- [Backend requirements](#backend-requirements)
- [Security notes](#security-notes)
- [Simulated benchmark](#simulated-benchmark)
- [Limitations](#limitations)
- [Development & testing](#development--testing)
- [Contributing](#contributing)
- [License](#license)

## The problem

You have several boxes running OpenAI-compatible inference engines (llama.cpp
servers, custom engines, …) with different speeds, different models, and
engines that unload from VRAM when idle. A plain round-robin proxy or a
hardcoded priority list makes bad choices:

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
decode         out_pred / decode_tps             (per-backend robust length,
               see below; learned EWMA; seed fallback)
cache_discount prefill × (1 − remainder) when this box already prefilled
               the conversation's prefix (session stickiness). remainder is
               the fraction of prefill still paid: learned per backend from
               the engine's OWN cache telemetry (confirmed hit / confirmed
               miss / unknown — unknown earns no credit), shrunk toward the
               static inference (0.15 ≈ 85% prefix reuse) while evidence is
               thin (< 5 observations), bounded so no discount ever exceeds
               95% of prefill, and dropped when stale (> 6 h old). The
               saving is subtracted from the total exactly once, and the
               predicted first token lands after the post-cache prefill
```

The request goes to the lowest-ETA backend with a free slot. Waiting happens
**in the router**, re-scored whenever a slot frees or a machine changes state;
aging bounds the wait so long requests can't starve behind short ones.
Predicted output length (`out_pred`) is the **median of the recent
completion window per backend** (last 32 above-floor completions, reasoning
tokens included — the same scale decode_tps measures), shrunk toward the
configured default while the window is thin. A median, not a mean: one
2,300-token monster must not re-price every short chat on the box. Capped
by the client's `max_tokens` when set — not the client's guess.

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
prefill / generation at the priced token count, plus the cache credit and
its remainder), the alternatives considered, and the measured actual
duration — the dashboard shows predicted vs actual side by side, and the
learned-speeds table exposes the cache evidence and length prediction
behind each box's price.

## Slow is not dead

A box that is thermal-throttling, overloaded, or simply slower than its
config claims never turns into errors: it gets **priced slower**, and the
router routes around it or waits for a faster slot. The estimates behind
that pricing repair themselves from live traffic alone — there is no
"reset learned stats" step anywhere in the failure path:

- **Completions teach.** Every completed request updates the box's
  measured prefill/decode speeds, computed from *uncached* work only
  (reported prompt tokens minus prompt-cache hits, 128-token floor), so
  cache-heavy traffic can neither inflate an estimate nor block learning.
  On a warm engine the measured prefill window can be dominated by wake
  overhead; the floor keeps those tiny remainders out of the rate, and
  the overhead is split-priced against the remainder instead of being
  charged to it.
- **Kills correct.** A first-token watchdog kill is a censored
  measurement — the box provably did not process the prompt within its
  window. The first consecutive kill nudges the estimate gently toward
  that bound; the second pulls fully onto it, and on a box that has never
  learned a rate the bound *seeds* the estimate outright, replacing the
  config guess the kills just contradicted. A single kill never seeds or
  pulls hard — one bad window can be transient contention.
- **Success resets the slate.** Any completed request clears the kill
  streak, and the EWMA forgets old regimes in ~5 samples: a box that cools
  down is priced faster again, with no human in the loop.

The honest bound: in a cold-start storm — every box unlearned, every
prompt big — the very first job can still exhaust failover and return a
502, because no box has an honest price yet and re-dispatching onto the
box that just killed the job is the retry storm itself. Each box corrects
within two of its own kills, so the next job prices honestly; on a mixed
fleet, completions teach real rates long before that.

## Features

- **Drop-in OpenAI-compatible proxy** — `/v1/chat/completions` (streaming and
  not), `/v1/models`; point any OpenAI client at it and change nothing else.
- **Predictive routing** with queue, aging, cold-load awareness and failover
  (a backend that fails a request is avoided for that request).
- **Online learning** (EWMA) of decode speed, prefill speed, cold-load time
  and output lengths; config values are priors that fade as real data arrives.
  Persists in SQLite across restarts. Watchdog kills feed the same learner,
  so a poisoned estimate heals from traffic alone — no manual reset needed
  ([Slow is not dead](#slow-is-not-dead)).
- **Health probing that doesn't wake sleeping engines** — a plain `GET
  /health` on a slow pace for quiet backends, fast pace while busy or suspect.
- **Auto-discovery** (0.3.5) — a backend needs only id, name and base_url:
  models, context window, vision, slots and the idle-unload window are
  detected from the engine's own reports (verified non-waking) and stored
  in the state DB, never in config. Priority: manual config > detected >
  default; the dashboard flags manual values that diverge from detection.
- **Session stickiness** — same conversation keeps hitting the same box
  (prompt cache reuse), with a TTL and a cache discount in the ETA math.
- **Model aliases** — one client-facing model name can reach boxes that
  advertise different upstream ids (`serves` map).
- **Dashboard** — public live view (fleet KPI tiles, per-box telemetry
  cards with sparklines, event log, decisions with ETA breakdowns and
  alternatives) plus an admin area (add/edit/remove backends, learned
  speeds and reset, live settings, password change) whose access follows
  `login_required`: open by default, sign-in-only when set. The public
  feed carries aggregates, state events and decisions only — backend URLs,
  config/stats events and per-request observations live in the admin slice
  (`GET /admin/api/dashboard`), gated by the same policy.
  No CDN, no build step, single HTML file.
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

## How this compares

"LLM proxy" covers two different jobs, and most software in the space does
the other one. An **API gateway** (LiteLLM, Kong AI Gateway, and similar)
answers *"which key, budget or vendor should this call go through?"* —
auth, rate limits, spend tracking, a large provider catalog. A **fleet
router** answers *"of the boxes I run, which finishes this request
soonest?"* Waypoint is the second, and deliberately does not do the first.

| | Waypoint (fleet router) | API gateways (LiteLLM & co.) | plain LBs (nginx, HAProxy) |
|---|---|---|---|
| Routing signal | learned per-request ETA: cold load + queue residue + prefill + decode − prompt-cache discount | static strategies (shuffle, least-busy, latency averages) + configured fallback chains | connection/request counts, no LLM semantics |
| Cold-start aware | yes — a cold load is priced into the ETA, so a warming box is skipped while a warm one idles | no — assumes backends are always up | no |
| Learns from traffic | yes — EWMA of each box's real decode/prefill speeds and cold-load times, persisted across restarts | rolling latency averages; no physical model of the backend | no |
| Prompt-cache stickiness | yes — the cache discount changes routing decisions and first-token predictions | not part of routing | no |
| Keys / budgets / spend / vendor catalog | simple client keys — by design | the main strength | n/a |
| Footprint | one container, ~3 dependencies, SQLite | heavier; typically a database (and Redis at scale) | light |

Two consequences worth stating plainly:

- **If you need multi-tenant billing, spend caps or a vendor catalog, use a
  gateway** — Waypoint won't grow those. The two stack cleanly: a gateway in
  front for auth and billing, Waypoint behind it as a single OpenAI-compatible
  backend for the fleet.
- **Kubernetes AI gateways** (Gateway API Inference Extension, llm-d, AIBrix)
  are the closest relatives in spirit — prefix-cache-aware scoring — but they
  assume a cluster, an Envoy data plane and always-warm pods. Waypoint assumes
  a home lab: a handful of boxes, engines that unload from VRAM when idle,
  uneven hardware. What that focus costs is listed under
  [Limitations](#limitations) below.

## Quick start (Docker Compose)

```bash
git clone https://github.com/id0ntplaygam3s/waypoint.git
cd waypoint

# 1. config: backends + client keys
cp config.example.json config.json
$EDITOR config.json          # each backend needs only id/name/base_url (auto-discovery
                             # fills in models, context, vision, slots); client api_keys

# 2. admin password (OPTIONAL - dashboard edits are open by default;
#    set WP_LOGIN_REQUIRED=true in .env to require the password)
docker compose run --rm waypoint python -m wp.passwd
# type the password at the hidden prompts (asked twice); nothing lands in
# shell history. Paste the printed pbkdf2$... string into config.json as
# admin_password_hash
# (no Docker yet? `python -m wp.passwd` works from the checkout -
#  wp/passwd.py is stdlib-only. Passing the password as an argument works
#  too but leaves it in your shell history - prefer the prompt)

# 3. upstream engine keys (referenced by NAME from config.json)
cp .env.example .env
$EDITOR .env

# 4. go
docker compose up -d
```

Dashboard: <http://localhost:4010/> — the live view is public on your LAN.
Admin edits are **open by default** (no password needed); set
`WP_LOGIN_REQUIRED=true` in `.env` (or `login_required: true` in config) to
require the password from step 2 — see "Admin login" under Security notes.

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
| `admin_password_hash` | `""` | `pbkdf2$salt$hex` from `python -m wp.passwd` (hidden prompt; no shell history); login disabled while empty |
| `login_required` | `false` | dashboard edit policy: `false` = anyone who can open the dashboard may add/edit/delete; `true` = edits require the admin password. Env `WP_LOGIN_REQUIRED` (compose) overrides this |
| `probe_interval_s` | `0.5` | fast `/health` pace (busy/suspect backends) |
| `probe_idle_interval_s` | `4.0` | slow pace for quiet backends (`0` = always fast) |
| `probe_timeout_s` / `probe_fail_strikes` | `0.8` / `2` | probe timeout; consecutive failures before a backend is marked offline |
| `discover_interval_s` | `60` | metadata poll (`/props`, `/v1/models`) cadence for auto-discovery; `0` disables it |
| `occupancy_interval_s` | `0` | engine-reported occupancy poll (`/metrics` live block) cadence: work that bypasses the gateway (direct client traffic) becomes visible to routing — a busy box stops reading as free. `0` disables it (slot-blind picture, exactly as before). Engines that do not report simply never engage it; readings older than 3 intervals are ignored |
| `queue_max_wait_s` | `120` | **floor** of the adaptive queue deadline (0.5.1): a waiter is never shed before this; fast fleets keep the old fixed-cap behaviour exactly |
| `queue_deadline_margin` | `1.4` | the deadline may grow to this × the p90 of observed in-system job lifetimes, re-evaluated while a job waits (rolling window) |
| `queue_ceiling_s` | `0` | hard cap on the adaptive deadline; `0` = off (the floor alone governs) |
| `queue_stall_limit_s` | `0` | shed waiters when the fleet shows no sign of life this long; `0` = derive (2× p90 lifetime, never below 90 s). A shed is retryable: 429 + `Retry-After`, never a terminal 502 |
| `stickiness_ttl_s` | `900` | how long a session keeps preferring its box |
| `shadow_strategies` | `["round_robin", "fixed_priority"]` | names kept for a future comparison pass. **Nothing is simulated today**: the router neither routes nor compares with them, and the dashboard's shadow panel stays empty until that feature exists |
| `output_len_default` | `400` | cold-start output-length prediction, and the shrinkage target the per-backend length median falls back toward while its window is thin |
| `request_timeout_s` | `600` | upstream request timeout |
| `best_order` | `[]` | backend ids, best quality first (used by the `best` alias) |

### `backends[]`

| key | meaning |
|---|---|
| `id`, `name` | identifier and display name — **required** |
| `base_url` | OpenAI-compatible endpoint, e.g. `http://192.0.2.10:8080/v1` — **required** |
| `health_url` | probe URL (default: `base_url` host root + `/health`) |
| `api_key_env` / `api_key` | upstream key: env-var **name** (preferred) or direct value (local file only) |
| `models` | upstream model ids served here *(auto — see below)* |
| `serves` | client-facing name → upstream wire id map (see below); always manual |
| `slots` | parallel inference slots *(auto)* |
| `tools` | tool/function-call support — manual only |
| `vision` | accepts image input *(auto)* |
| `max_context` | context window in tokens, `0` = unknown *(auto)* |
| `seed_decode_tps`, `seed_prefill_tps`, `seed_cold_load_s` | learning priors (`0` = learn from scratch) — manual only |
| `idle_unload_s` | idle-unload window in seconds *(auto)* |
| `quality` | quality rank for the `best` alias — manual only |
| `enabled` | `false` disables without deleting |

### Auto-discovery: manual > detected > default

Since 0.3.5 a backend needs only **`id`, `name` and `base_url`** (plus a key
if the engine requires one). The five fields marked *(auto)* above are
optional: a field you write in `config.json` is **manual** and always wins;
a field you leave out is **auto** — Waypoint detects it from the engine
itself and falls back to the built-in default when the engine reports
nothing. Resolution order: **manual > detected > default**.

- **What gets detected** (field shapes verified against stock llama.cpp
  b13595, not guessed): the model ids from `/v1/models`; context window,
  vision and slots from llama.cpp's `/props` (per-slot `n_ctx`,
  `modalities.vision`, `total_slots`) with `/v1/models` as the generic
  fallback (`meta.n_ctx` / `context_length`, `architecture.input_modalities`);
  the idle-unload window from `/health`. The prober's existing `/health`
  answers feed the same facts, so there is no extra polling traffic for
  what health already carries.
- **Never wakes anything.** Verified on b13595 with `--sleep-idle-seconds`:
  `/props` and `/v1/models` answer from cached metadata while the model
  sleeps. Mid-load they answer 503 — discovery skips any non-200 cycle
  silently: no probe failure, no state change.
- **Authenticated when the engine is.** Keyed engines answer 401 on
  `/props` and `/v1/models` without the Bearer key (`/health` stays open —
  verified on a live keyed fleet). Discovery sends the backend's own key,
  exactly like forwarded traffic; it never goes anywhere else.
- **Idle-unload friendly, verified live.** On a two-family live fleet, an
  engine left past its idle window unloaded right on schedule while
  discovery kept polling — polling never resets the idle timer and never
  wakes the engine (both confirmed from engine-side telemetry).
- **Stored separately.** Detected facts live in the state DB (next to the
  learned stats), never in `config.json` — a detected fact is never pinned
  into your config behind your back. Deleting a backend purges them.
- **Upgrading from ≤ 0.3.4:** every value already in your `config.json`
  counts as manual (it was a deliberate choice) and keeps winning. Where a
  manual value now disagrees with the engine's report — previously the
  report silently won — the dashboard flags it and offers per-field and
  one-click reset-to-auto.
- The dashboard's backend editor shows every auto field with an **auto**
  toggle (checked = follow the engine), a divergence warning, and
  **reset all to auto**. The admin API mirrors this: `PATCH` a field to
  `null` to reset it to auto.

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
   whatever the engine reports fills its auto fields (manual config values
   always win; see "Auto-discovery" above); anything missing falls back to
   config or the built-in default:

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

If `/health` reports **neither** `loaded` **nor** `loading`, Waypoint treats
the engine as loaded (it keeps the model resident by default — see stock
llama.cpp below). Engines that unload on idle are expected to report it.

An engine that answers **HTTP 503 while the model is loading** (stock
llama.cpp replies `{"error":{"message":"Loading model"}}`) is treated as
unreachable: the failed probes count like any other non-200, so a
mid-load box simply stops receiving routing until it finishes loading.

### Tested engines

Verified empirically, not just by code reading:

- **Stock llama.cpp** — `llama-server` build b13595 (Windows CPU) serving
  Qwen2.5-0.5B-Instruct GGUF, tested 2026-12-22. What was checked and what
  it means for setup:
  - `POST /v1/chat/completions` works streaming and non-streaming, including
    through Waypoint (SSE relayed as-is, `data: [DONE]` terminator, `usage`
    populated). llama.cpp adds a `timings` extension field and echoes its
    own model id (the GGUF path by default) in `model` — give the server
    `--alias`, or map it with a `serves` entry, for a nicer name.
  - `GET /health` answers `{"status":"ok"}` in single-digit ms with **no
    load-state keys** once the model is loaded. Waypoint ≥ 0.3.3 therefore
    classifies it as loaded — correct for llama.cpp's default (model stays
    resident). Before 0.3.3 it was wrongly classed idle forever, charging a
    phantom cold load. **During model loading** it answers HTTP 503
    `{"error":{"message":"Loading model"}}` instead (observed on cold start
    and on wake-from-sleep reload, polled through the whole load window);
    Waypoint counts that as a failed probe, so a mid-load box just stops
    receiving routing until the load finishes.
  - The health probe is **non-waking and timer-neutral**: repeated `GET
    /health` never loads a model, never wakes a sleeping server and never
    resets its idle timer (all verified against a server running with
    `--sleep-idle-seconds`).
  - With `--api-key`, `/health` stays auth-exempt while `/v1/*` requires the
    Bearer key — so Waypoint's unauthenticated probes keep working; put the
    engine key in the backend's `api_key_env`/`api_key` and requests are
    authenticated.
  - `--sleep-idle-seconds N` (opt-in; default off) unloads the model after N
    idle seconds and reloads on the next request. `/health` looks identical
    while asleep, so Waypoint **cannot predict** these wakes — leave idle
    sleep off for accurate cold-load routing, or accept that the first
    request after idle pays an unpriced load.
  - Auto-discovery endpoints verified 2026-12-22 on the same build:
    `GET /props` and `GET /v1/models` are **non-waking while the model
    sleeps** (server log shows no load activity for either) and answer
    **503 `{"error":{"message":"Loading model"}}` mid-load** — so discovery
    skips any non-200 cycle silently. Verified field shapes: `/props`
    carries `total_slots`, `modalities.{vision,video,audio}` and
    `default_generation_settings.n_ctx` (the *per-slot* window — with
    `--parallel N` llama.cpp splits `-c` across slots, which is what one
    request actually gets); `/v1/models` carries `data[].id`,
    `data[].architecture.input_modalities` and `data[].meta.n_ctx`.
- **The author's home fleet** (live trial, 2026-12-21): three boxes running
  two custom OpenAI-compatible engines that report `loaded`/`loading` on
  `/health` (basalt 0.10.0 on an RTX 5070 Ti; Strata 0.1.79 on an RTX 3070
  and a GTX 1080). Waypoint routed real chat completions through the fleet
  (16 requests), classified each box's loaded vs idle-unloaded state
  correctly from live probes, and sent no request to the idle-unloaded box
  while warm ones could take it. The fleet facts the router learned from:
  900 s idle-unload on all three, 75–90 s cold reload measured on the 1080
  box, a ~30 s `loading: true` window seen on the 5070 Ti box during reload.
- **Load-state-reporting engines** in general: full cold-load awareness
  (idle detection, wake timing, learned cold-load estimates) — exercised by
  the test suite's fake engine over real HTTP and by the home-fleet trial
  above.
- **Untested**: vLLM, TGI, Ollama's OpenAI shim and others. Anything
  exposing the two requirements above should work — please file an issue
  with your results.

## Security notes

- Built for a **trusted LAN**. There is no TLS; put a reverse proxy in front
  before exposing it anywhere else.
- Client keys are plain Bearer tokens in config; upstream engine keys are
  referenced by env-var name and never appear in logs, API responses or the
  dashboard (the admin form shows them blank; blank = keep existing).
- **Admin login** (`login_required` / `WP_LOGIN_REQUIRED`): dashboard edits
  are **open by default** — anyone who can reach the page on your LAN may
  add/edit/delete. Set `WP_LOGIN_REQUIRED=true` (env, wins over config) or
  `"login_required": true` in config to require the password. Client `/v1/*`
  API keys are unaffected either way. The password is stored as
  PBKDF2-SHA256 (200k iterations) and login stays disabled until you set
  one; admin sessions are httponly cookies with a sliding TTL, and CSRF
  still guards every signed-in browser in both modes.
- The container runs as a non-root user (uid 10001); config, keys and the
  learned-stats DB live on a mounted volume, never in the image.

## Simulated benchmark

> **The numbers below come from a simulation, not a real GPU fleet.**
> `scripts/bench_router.py` drives the real router + learner against a
> time-compressed simulated fleet (50x by default): real token counts, modelled
> durations, machine speeds mirroring the author's measured home lab, synthetic
> arrival process. Read the tables as "how the routing math behaves under
> controlled conditions" — not as a promise about your hardware.

Six policies share one fleet simulator and one seeded traffic stream, so the
only difference is the routing rule:

| policy | routing rule |
|---|---|
| `waypoint` | the real router: learned ETA + dispatch queue + aging |
| `oracle` | router machinery with perfect stats (true speeds, load states, output lengths) — a ceiling, not a product |
| `bad_guess` | router machinery, config seeds only (no learning), fixed 16-token output guess — ablation |
| `round_robin` | rotates over backends, ignores load |
| `least_conn` | fewest busy slots, ties broken by fastest decode — a strong naive baseline |
| `fastest_seed` | always the fastest-decoding machine |

Scenarios: `real_fleet` (measured home-lab shape), `close` (speeds within
~12%), `noisy` (close speeds + frequent contention episodes), `hetero`
(wide speed spread). Profiles: `mixed` (chat-shaped), `burst` (groups of
four), `sequential` (no contention). 4 scenarios x 3 profiles x 3 seeds x
2 repeats x 150 jobs = **432 runs per policy**. Every policy is seeded with
the *true* decode/prefill speeds and cold-load times in its config — the best
case for the learner.

Reproduce (one seed each; `--quick` runs a smoke matrix):

```bash
python scripts/bench_router.py --seed-base 20261221   # published seeds: 20261221, 555111, 987654
```

### Mean job time (sim-seconds, mean over 3 seeds, lower is better)

| scenario / profile | waypoint | round_robin | least_conn | fastest_seed | bad_guess | oracle | wp vs best naive |
|---|---|---|---|---|---|---|---|
| close / burst | **14.6** | 21.9 | 11.7 | 215.4 | 13.9 | 12.7 | +24% vs least_conn |
| close / mixed | **13.0** | 18.6 | 11.3 | 222.1 | 13.5 | 10.4 | +15% vs least_conn |
| close / sequential | **5.2** | 5.7 | 5.2 | 5.2 | 5.2 | 5.2 | −0% vs least_conn |
| hetero / burst | **16.6** | 40.1 | 9.3 | 76.8 | 12.9 | 9.3 | +79% vs least_conn |
| hetero / mixed | **20.9** | 60.1 | 13.1 | 84.4 | 19.3 | 12.0 | +60% vs least_conn |
| hetero / sequential | **4.4** | 5.2 | 2.5 | 2.5 | 9.2 | 2.6 | +77% vs fastest_seed |
| noisy / burst | **79.3** | 186.8 | 130.9 | 943.1 | 73.2 | 36.8 | −39% vs least_conn |
| noisy / mixed | **76.2** | 126.8 | 117.7 | 672.2 | 63.3 | 31.5 | −35% vs least_conn |
| noisy / sequential | **13.8** | 13.7 | 13.5 | 13.5 | 13.5 | 12.2 | +2% vs fastest_seed |
| real_fleet / burst | **40.2** | 122.4 | 42.4 | 95.0 | 48.7 | 23.6 | −5% vs least_conn |
| real_fleet / mixed | **56.1** | 202.2 | 64.0 | 101.6 | 51.2 | 21.6 | −12% vs least_conn |
| real_fleet / sequential | **19.2** | 11.6 | 2.8 | 2.8 | 24.3 | 3.9 | +584% vs least_conn |

`wp vs best naive` = (waypoint − best naive) / best naive in that cell;
minus = waypoint faster.

### Fleet drain time (total time to finish the whole run, sim-seconds, lower is better)

| scenario / profile | waypoint | least_conn | best naive (policy) | wp vs best naive |
|---|---|---|---|---|
| close / burst | **388** | 387 | 387 (least_conn) | +0% |
| close / mixed | **395** | 397 | 397 (least_conn) | −1% |
| close / sequential | **785** | 785 | 785 (least_conn) | −0% |
| hetero / burst | **257** | 248 | 248 (least_conn) | +4% |
| hetero / mixed | **273** | 283 | 283 (least_conn) | −4% |
| hetero / sequential | **660** | 374 | 374 (fastest_seed) | +77% |
| noisy / burst | **692** | 827 | 827 (least_conn) | −16% |
| noisy / mixed | **693** | 811 | 804 (round_robin) | −14% |
| noisy / sequential | **2073** | 2028 | 2027 (fastest_seed) | +2% |
| real_fleet / burst | **453** | 461 | 416 (fastest_seed) | +9% |
| real_fleet / mixed | **455** | 736 | 417 (fastest_seed) | +9% |
| real_fleet / sequential | **2883** | 421 | 421 (least_conn) | +584% |

### Reading this honestly

- **It is not a clean sweep.** Against the best naive policy per cell:
  per-job latency 5 wins / 1 tie / 6 losses; fleet drain 6 wins / 4 ties /
  2 losses.
- **Where it wins: contested fleets.** In the `noisy` and `real_fleet`
  mixed/burst cells it beats `least_conn` by 5–39% per job (and `round_robin`
  by 40–72%), and drains the fleet 15–38% faster. Static policies collapse
  there (`fastest_seed`: up to 943 s/job).
- **Worst loss: contention-free sequential profiles.** There the optimal
  policy degenerates to "always use the fastest machine" — exactly what
  `fastest_seed` does, and what `least_conn` accidentally does via its
  fastest-first tie-break. Waypoint's greedy per-job ETA instead keeps
  routing to the warm machine with the cheaper cold-load prior: an
  instrumented run of `real_fleet/sequential` sent 138 of 150 jobs to the
  mid-speed box, because the fast box's 20 s cold-load prior is charged on
  *every* dispatch — greedy scoring cannot justify paying a one-time cold
  load to make all *future* jobs ~3x faster. (`hetero/sequential`: +77%,
  same mechanism, milder.)
- **Second loss family: cells where a naive policy is already near-optimal.**
  With near-equal speeds (`close`), least-busy-then-fastest is close to the
  ceiling, and the router's queue wait (holding a job for its predicted best
  slot) is pure added latency. The oracle is not universally optimal either —
  in `close/burst` it is *slower* than `least_conn` (12.7 s vs 11.7 s):
  dispatch-now can beat queue-for-the-predicted-best.
- **Learning added little over good seeds here.** `bad_guess` (same seeds, no
  learning, wrong length guess) statistically ties `waypoint` (29.0 s vs
  30.0 s overall mean). The config seeds dominate; the learner earns its keep
  when reality diverges from the config.
- **Rejections are by design and flatter the latency means.** The router
  rejects jobs that wait past `max_queue_wait` (in this run's era: the proxy
  answered 502 and the client retried — 0.5.1 replaced that terminal drop
  with an adaptive deadline and a retryable 429 + `Retry-After`): 3.4% of
  jobs for `waypoint`, 0% for the naive policies — which instead grow their
  engine-side queues unboundedly (visible in their tails and drain times).
  Latency means exclude rejected jobs for every policy, so they slightly
  favour whichever policy rejects.
- **Engines report loaded/idle, not contention.** Real servers do not expose
  slowdown episodes and the harness faithfully does not either, so in
  `noisy` cells every policy learns slowness only after the fact.

## Limitations

- **Single process, no HA** — one Waypoint instance routes for your fleet;
  if it dies, clients must fail over themselves. State lives in one SQLite
  file on the mounted volume.
- **Learning needs traffic** — seeds help, but predictions converge over the
  first days of real use; a freshly wiped DB routes on priors alone.
- **Greedy per-job scoring is myopic** — it will not pay a one-time cold load
  on a fast box to make future jobs faster, so contention-free sequential
  traffic sticks to whichever box is warm (see the benchmark above).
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
  least-connections / oracle on simulated fleets. Three published seeds are
  tabulated under [Simulated benchmark](#simulated-benchmark), including the
  cells where it loses.
- `scripts/bench_overhead.py` — per-request overhead of routing through
  Waypoint vs direct.

Releases are cut by the maintainers via GitHub Actions (tag, Docker image,
GitHub Release); merges to `main` only build-verify the image, so `:latest`
always points at a deliberately cut release.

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
