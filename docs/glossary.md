# Glossary

Terms used across the docs, in rough order of first importance.

- **Alias** - the pseudo-model names `auto`, `fast` and `best`. All three
  resolve the model name through `default_model`, then dispatch differently:
  ETA routing, fastest learned decode, or quality order.
- **Auto field** - a backend field Waypoint fills from engine metadata
  (`models`, `vision`, `max_context`, `slots`, `idle_unload_s`). Detected
  values live in the state DB; manual values always win.
- **Cold load** - the time an engine needs to load a model that was
  unloaded (often minutes on real hardware). Predicted per request and
  learned as an EWMA (`seed_cold_load_s` is the prior).
- **Model swap** - a request for a model the engine is not resident on:
  the engine must evict and cold-load it, so routing charges the cold
  prior even though the box reads warm. Requires the engine to name its
  resident model in `/health` (`loaded` + `model`); learned per model.
- **Decode (tps)** - generated tokens per second, measured from real
  completions and smoothed per backend.
- **Prefill (tps)** - prompt-processing tokens per second; the first stage
  of a completion, costed by prompt length. Learned net of the fixed
  per-request floor.
- **Prefill floor** - the fixed per-request cost inside a prefill window
  (scheduling, cache lookup, wake residue). Pricing re-adds it on top of
  the work term and the stickiness discount never removes it.
- **ETA** - predicted end-to-end completion time for a request on a given
  backend: queue residue + cold load + prefill + generation. The router
  picks the lowest; the dashboard shows actual vs predicted.
- **EWMA** - exponentially weighted moving average; how Waypoint smooths
  learned speeds and cold loads so one odd request does not whipsaw routing.
- **Queue residue** - work already queued ahead of a backend's free slots,
  costed into that backend's ETA.
- **Shed** - rejecting a queued waiter with `429` + `Retry-After` when the
  adaptive deadline passes or the fleet goes silent. Retryable by design.
  The `no-capable` kind is its sibling: a request NOTHING could serve
  answers `503` (with per-backend reasons) and gets a decision row too -
  retrying alone will not fix it.
- **Stickiness** - keeping one `x-waypoint-session` on the same backend for
  `stickiness_ttl_s` seconds (KV-cache warmth). The client supplies the
  header; Waypoint never issues one.
- **Shadow strategy** - a naive policy (round robin, fixed priority) named
  in `shadow_strategies` and compared against the live pick on every
  dispatch, from the same candidate set the router scored. Observational
  only: it never routes traffic. The Routing tab rolls up agreement % and
  pick spread; the list is trimmed and de-duplicated on every save.
- **Probe / strikes** - periodic `/health` polls; `probe_fail_strikes`
  consecutive failures flip a backend to `offline`.
- **Discovery** - background polling of `/props` and `/v1/models` to fill
  auto fields.
- **Occupancy** - engine-reported slot/busy counts read from `/metrics`
  (`occupancy_interval_s`), so traffic that bypasses the gateway is visible
  to routing.
- **Thermal guard** - opt-in temperature hold: a hot backend is kept out of
  routing until it cools below the resume threshold; runtime-only, never
  flips `enabled`. While a box is held its state badge reads "Held" (amber)
  instead of the probe state. GPU temperatures are polled and displayed for
  every backend; the guard is what acts on them, and switching it off
  releases an existing hold at once.
- **Hardware facts** - the engine-reported CPU %, host RAM, VRAM and
  per-GPU temp/util/power read from the same slow `/metrics` poll as the
  thermal guard; display-only, routing never acts on them. On multi-GPU
  boxes the headline GPU temp is the hottest card.
- **CSRF token** - per-session token required on admin mutations when login
  is required (`x-csrf-token` header alongside the `wp_session` cookie).
- **pbkdf2** - the password hashing scheme behind `admin_password_hash`;
  `python -m wp.passwd` turns a password into the `pbkdf2$...` string.
- **SSE** - server-sent events; the streaming form of chat completions.
- **wp-data** - the named Docker volume holding `/data/waypoint.db`
  (SQLite): learned stats and discovery cache. Config is separate, on the
  host.
- **Manual / detected / default** - the three sources a backend field can
  come from, in priority order: written in config or dashboard, filled by
  discovery, dataclass default.

## Next steps

- [overview.md](overview.md) - the big picture again
- [concepts.md](concepts.md) - where each term lives in the request path
