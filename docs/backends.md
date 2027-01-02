# Backends guide

How Waypoint learns what each GPU box can do, how to override it, and how to
keep a misbehaving box out of rotation.

## The minimal backend

Three fields and (optionally) the name of an env var holding the engine
key:

```json
{ "id": "gpu-box-1", "name": "GPU box 1",
  "base_url": "http://192.0.2.10:8080/v1", "api_key_env": "WP_KEY_BOX1" }
```

Everything else is **auto**: within `discover_interval_s` (default 60 s)
Waypoint polls the engine and fills in:

| Auto field | Learned from |
| --- | --- |
| `models` | `/v1/models` (or `/props` when the engine speaks it) |
| `max_context` | engine metadata |
| `vision` | engine metadata |
| `slots` | engine metadata (`/props`) |
| `idle_unload_s` | engine metadata (`/props`); `0` = never unloads |

Detected values live in the state database, never in `config.json`. An
engine without any metadata API still works - leave the fields pinned in the
config (see the third example in `config.example.json`).

## What engines must provide

1. **An OpenAI-compatible `/v1` endpoint** (chat completions, streaming).
2. **A non-waking `GET /health`** returning JSON. All fields optional -
   whatever the engine reports fills its auto fields (manual config values
   always win); anything missing falls back to config or the built-in
   default:

| field | type | meaning |
| --- | --- | --- |
| `loading` | bool | model is loading right now |
| `loaded` | bool | model is in memory (warm) |
| `model` | string | model id currently loaded |
| `max_context` | int | context window (tokens) |
| `images` | bool | accepts image input (vision) |
| `idle_unload_s` (or `idle_unload`) | number | seconds of idle before unloading |
| `unload_after_s` + `load_time_s` | numbers | alternative: idle-unload window inferred as `unload_after_s - load_time_s` |

An engine without `/health` still works - point `health_url` at any
endpoint answering 200 JSON without waking the model (stock Ollama answers
404 on `/health`, verified 2026-12-25; `/api/version` works) and pin its
state fields: Waypoint then probes liveness only (no cold-load awareness). If
`/health` reports neither `loaded` nor `loading`, Waypoint treats the
engine as loaded (it keeps the model resident by default). An engine that
answers HTTP 503 while loading (stock llama.cpp replies
`{"error":{"message":"Loading model"}}`) counts as a failed probe, so a
mid-load box simply stops receiving routing until the load finishes.

Report `loaded` together with `model` and Waypoint also prices model
swaps: a request whose model differs from the resident one is charged
the cold prior (the engine must evict and reload before the first
token), and cold wakes are learned per model. The comparison is on wire
ids - what the engine is asked to load (the `serves` map's values, else
the model names). Engines that do not report load state keep warm
pricing; nothing is ever charged as a swap for them.

Verified empirically against stock llama.cpp `llama-server` b13595 (2026-12):
streaming and non-streaming completions relay correctly; `/health` is
non-waking and timer-neutral; with `--api-key`, `/health` stays auth-exempt
while `/v1/*` needs the Bearer key; `/props` and `/v1/models` are
non-waking while the model sleeps and answer 503 mid-load (discovery skips
non-200 cycles silently). llama.cpp's `--sleep-idle-seconds` wakes are NOT
predictable (health looks identical while asleep) - leave idle sleep off
for accurate cold-load routing. Per-engine verification status (live vs
docs vs mock) is tracked in [compatibility.md](compatibility.md); anything
exposing the two requirements above works through the generic path.

## Engine family: badge, fingerprint, pin

Each backend card on the dashboard shows an **engine-family chip** next to
its name. It is display-only - routing never reads it. Resolution order
(the registry is `wp/engines.py`, the single source of engine knowledge):

1. **A pin wins.** The backend's `engine` config field (the "engine
   family" field in the edit dialog) takes precedence verbatim. Any
   string is accepted; unknown ids fall back to generic knowledge.
2. **Otherwise: the engine's own service string.** `/health` carries
   `service` on the verified engines ('strata', 'basalt' - probed verbatim
   across the live fleet 2026-12-25). Waypoint matches it exactly against
   the known family ids; the fast health prober already fetches `/health`
   on every backend, so this costs zero extra requests. Unknown strings
   and case variants are not guessed.
3. **Last: shape fingerprint.** llama.cpp needs BOTH `total_slots` and
   `default_generation_settings` on `/props` (the verified b13595 pair).
   This claims the llama.cpp FAMILY shape only - Strata and Basalt serve
   it too - so it is a fallback for engines that do not self-report.
   `/metrics` carries no rule: its live shape is shared across the family
   and drifts between versions. Ambiguity resolves to generic; an engine
   with no signal can always be pinned.

The family-change watch resolves identity the same way minus the pin -
service string first, shape fingerprint as fallback - so an in-place
swap between same-shape engines is visible to it too (see
[concepts.md](concepts.md), Learning).

## Cold control: forcing the engine cold

The seed benchmark's opt-in cold phase measures what a real request pays
when it arrives cold. The wire knowledge lives in per-family `ColdControl`
descriptors in the profile registry - never in user config: an operator
who typos an endpoint would get a confusing failure instead of a clean
skip, so families without a verified route carry `None` and the phase
skips with a reason in the benchmark status.

- **Basalt** (`/sleep` + `/wake`): the control body MUST name the model -
  an empty body is a GLOBAL hold that refuses requests until woken. Named
  sleep keeps the weights RAM-resident and the next request wakes it in
  seconds: the cold price this engine actually pays under its idle-sleep
  policy (a full unload would be deeper, but sleep/wake is the state real
  traffic meets).
- **Strata** (`/unload` + `/load`): the control body is consumed, not
  read - no model name needed. A full engine unload: the next request
  blocks on load() until the engine is up again, the true cold price.

Both families gate their control routes the same way (source-read
2027-01-01): JSON content type required, no foreign Origin, and the
backend's API key when the engine has one configured - so the benchmark
always sends `Content-Type: application/json` plus the backend's resolved
key when present. Restoring warm afterwards is best-effort: a failed wake
is logged, never errors the run (Basalt auto-wakes on the next request;
the Strata reload is a courtesy).

Basalt's "asleep" live state also feeds the dashboard: a parked engine
shows an amber **Asleep** chip instead of "Ready" (display-only
composition, freshness-gated - polling off or a stale reading degrades to
Ready). Routing treats it as idle: the model is loaded, VRAM is free, and
the next request wakes it.

Profiles exist only for engines actually run and verified; documented-only
engines get a row in [compatibility.md](compatibility.md) instead of a
profile. The "adding a new engine" procedure lives in
[CONTRIBUTING](../CONTRIBUTING.md#adding-a-new-engine).

## Probes and health

- `/health` on the engine host is probed without waking the model
  (override with `health_url` if your server exposes health elsewhere).
- Fast pace (`probe_interval_s`, default 0.5 s) for busy or suspect boxes,
  slow pace (`probe_idle_interval_s`, default 4 s) for quiet healthy ones.
- `probe_fail_strikes` consecutive failures (default 2) mark the backend
  `offline`; successful probes bring it back.
- A backend answering `503 model is loading` mid-dispatch is not a failure:
  the request fails over to the next candidate and the cold box stays in
  rotation for later.

## Manual overrides win

Any field you write in the config (or set in the dashboard) is manual and
beats detection forever, until you remove it. Typical pins:

- `models`: serve a subset, or add a name the engine does not advertise.
- `max_context`: cap below what the engine reports (VRAM headroom).
- `slots`: the number you verified under load - the engine's own claim is
  often optimistic.
- `serves`: rename map so one client-facing name reaches boxes with
  different upstream ids:

  ```json
  { "serves": { "your-model": "your-model-q4_k_m" } }
  ```

- Seeds (`seed_decode_tps`, `seed_prefill_tps`, `seed_cold_load_s`): priors
  for boxes that have not served traffic yet. Real traffic replaces them
  with learned EWMAs. The decode probe asks the engine to reason, so a
  thinking engine is seeded at its slowest regime - the reasoning window
  - rather than the burst speed a trivial prompt draws out.

## Taking a box out of rotation

- `enabled: false` (or the dashboard toggle): no traffic, state shows
  `disabled`, and re-enabling never fights you (the thermal hold is a
  separate runtime-only mechanism).
- Temperature display + thermal guard: every backend's temperature is
  polled (`temp_url`, else `/metrics`) every `thermal_interval_s` so the
  overview shows temps fleet-wide; `thermal_guard: true` is what turns a
  reading into enforcement: at or above `thermal_disable_c` (default 90)
  the box is held out of routing, and returns at or below
  `thermal_resume_c` (default 70). The hold never flips `enabled`, and
  switching the guard off releases an existing hold at once.

  The same poll reads the rest of the engine's hardware block for the
  overview cards: CPU utilisation %, host RAM used/total, VRAM used/total,
  GPU power and the PCIe link facts. Engines report two payload shapes -
  flat scalars (`hardware.gpu_temp`, ...) and a per-card array
  (`hardware.gpus[]`, Strata 0.2.x and Basalt 0.9) - and both parse. On
  multi-GPU boxes the headline GPU temp is the hottest card, which is also
  what the guard keys on; the headline PCIe link is the slowest card's
  generation ceiling and lane width (the current generation idles down
  between requests, so the ceiling is the stable figure); VRAM, GPU power
  and PCIe RX/TX sum over cards. The PCIe keys are `pcie_gen_max`,
  `pcie_width`, `pcie_rx_mb`, `pcie_tx_mb` per card, and `gpu_pcie_*`
  flat on older Strata builds. CPU temperature is not collected by either
  engine family, so no card shows one, and neither payload breaks CPU
  utilisation down per socket or core.

## Quality order and the `best` alias

`settings.best_order` lists backend ids, best quality first; the `best`
alias walks that list and picks the first capable backend. Without an order,
the highest `quality` integer on the backend wins.

## Adding boxes

From the dashboard **Backends** tab (id, name, base URL, key env name) or
over HTTP - see [api.md](api.md#admin-api). Either way the edit is written
to `config/config.json` and applies immediately; discovery picks the new box
up on its next poll.

## Next steps

- What routing does with the fleet: [concepts.md](concepts.md)
- Key-by-key field docs: [config-reference.md](config-reference.md)
- Keeping the whole gateway healthy: [operations.md](operations.md)
