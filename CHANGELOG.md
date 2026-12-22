# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/); versions follow semver.

## Unreleased

### Fixed

- **Reasoning-aware streaming watchdog.** Backends that emit
  `reasoning_content` deltas before any visible content (thinking models)
  are no longer mistaken for stalls: the phase-1 watchdog treats a
  reasoning delta as generation progress, so a thinking-heavy request is
  not failed over mid-thought. Genuine hangs still fail over on the same
  deadline, client disconnect/cancellation and slot cleanup are unchanged,
  and the relay is untouched pass-through (failover only happens before
  any line is yielded, so no visible output is ever duplicated).
- **Reasoning-aware learning.** Thinking time is no longer charged to
  prompt processing. The prefill window ends at the first *generated*
  delta (reasoning or content); the decode rate counts every generated
  token; and the learner splits visible from total output length:
  `out_tokens_mean` stays on the visible scale while a new
  `gen_tokens_mean` - the ETA scale, matching the all-generated
  `decode_tps` - tracks total generated length, so reasoning-heavy
  requests no longer under-price ETAs or pollute the prefill/decode
  estimates. Engine-reported usage (final response or an in-stream
  `usage` chunk) wins over the chunk-count heuristic whenever present,
  including the `completion_tokens_details.reasoning_tokens` split.
  The stats DB migrates in place (`ALTER TABLE ... ADD COLUMN gen_mean`,
  backfilled from `out_mean` as a lower bound); no learned sample is
  ever dropped. Backends without reasoning fields behave exactly as
  before.
- **Legacy `function_call` deltas count as visible output.** Engines still
  emitting the pre-tools OpenAI shape (`delta.function_call`) no longer
  look stalled during a tool call, matching `tool_calls` handling.
- **Watchdog no longer crashes on malformed SSE frames.** `_sse_chunk_finished`
  (run on every line before the first generated delta) now tolerates junk
  `choices` shapes instead of raising `AttributeError` and killing the stream
  task. Regression: `test_sse_chunk_finished_junk` + end-to-end
  `test_junk_lines_and_done_marker_relayed_safely`.
- **Non-stream responses without `usage` keep token accounting.** Previously
  completion was unknown, so zero output tokens were recorded and the whole
  wall time was charged to prefill (collapsing the decode window). A
  chars/4 estimator (`_estimate_response_tokens`) now fills the gap - but
  only when the engine sent no usage. `content` counts as visible;
  reasoning (`reasoning_content` or `reasoning`), tool-call names/arguments
  and the legacy `function_call` shape count as generated-only. Regression:
  `test_nonstream_without_usage_keeps_token_accounting`,
  `test_estimate_response_tokens_shapes`.
- **Non-stream estimator accepts both reasoning field names.** The stream
  normaliser already recognised `reasoning_content` and `reasoning` (vLLM /
  Ollama conventions); the estimator now mirrors that instead of silently
  under-counting `reasoning`-shaped bodies.

### Added (compatibility work)

- Backend compatibility matrix investigation (2026-12-22): live wire-shape
  verification of both production Strata engines (reasoning fields, usage
  incl. `reasoning_tokens` split, streamed + non-stream tool calls, vision,
  `[DONE]`), protocol-level fixtures for torn parallel tool calls, legacy
  `function_call` streams and junk SSE lines, and fake-backend levers
  (`tool_tearing`, `legacy_function_call`, `done_marker`, `junk_lines`,
  `no_usage_nonstream`). Ollama/vLLM/SGLang/LM Studio rows are
  documentation-based; vanilla llama.cpp live verification blocked by GPU
  contention (see investigation report).

### Added

- Model-agnosticism audit (2026-12-22): SSE parsing normalises every
  engine-specific detail at one boundary (`_sse_line_info`); reasoning is
  recognised under both OpenAI-compatible conventions (`reasoning_content`
  - DeepSeek/vLLM/SGLang/llama.cpp, and `reasoning` - vLLM's documented
  delta field). Protocol-level test fixtures for interleaved reasoning,
  the `reasoning` field variant, streaming tool calls and reasoning+tool
  combinations; the fake backend gained `reasoning_field` and
  `reasoning_interleave` levers.

## 0.3.6 — 2026-12-22

### Fixed

- Malformed JSON request bodies on the chat and proxy paths (`/v1/chat/completions`,
  `/v1/completions` and the forwarded proxy routes) now return a clean
  `400 invalid JSON body` envelope instead of an unhandled decoder `500`.
  The same guards cover the remaining body-reading routes in `wp/server.py`.
  Regression tests in `tests/test_server.py`. (Commit `4e14e36`; found by the
  2026-12-22 stress-test pass — 91 checks against the live fleet.)

### Changed

- Dashboard: the footer credit line and the version chip now link to the
  GitHub repository (new tab). Link colour is unchanged in every state —
  the text stays exactly as it was.

## 0.3.5 — 2026-12-22

### Added

- **Auto-discovery of backend settings.** A backend now needs only `id`,
  `name` and `base_url` (plus an API key if the engine requires one).
  Waypoint detects the rest from the engine itself — the model ids it
  serves, its context window, whether it takes images, its parallel
  inference slots and its idle-unload window — and keeps the detected
  facts in the state DB, never in `config.json`.
  - New `wp/discovery.py`: a `Detected` store (SQLite, persists across
    restarts, purged with the backend on delete) and a slow `Discoverer`
    (`settings.discover_interval_s`, default 60 s; `0` disables) that
    polls `/v1/models` and llama.cpp's `/props`. Field shapes verified
    against stock llama.cpp b13595, not guessed.
  - **Non-waking, verified on b13595**: `/props` and `/v1/models` answer
    from cached metadata while the model sleeps (no load activity in the
    server log) and answer 503 mid-load — discovery treats any non-200 as
    "skip this cycle": never a probe failure, never a state change. The
    prober's existing `/health` answers feed the same store for free, so
    facts stay fresh with no extra traffic.
  - **Authenticated when the engine is**: keyed engines answer 401 on
    `/props` and `/v1/models` without the Bearer key (verified on a live
    keyed fleet; `/health` stays open). The discoverer sends the backend's
    own key exactly like forwarded traffic; a 401 is a silent skip.
  - **Idle-unload verified live on a two-family fleet**: engines left past
    their idle window unloaded right on schedule (both families, confirmed
    from engine-side telemetry and VRAM) while discovery kept polling —
    polling never resets the idle timer and never wakes a sleeping engine.
  - **Priority: manual > detected > default.** A field present in
    `config.json` (or set in the dashboard) is manual and always wins; an
    omitted (or null) field is auto — detection fills it, the built-in
    default is the last resort. This inverts the old behavior where an
    engine report silently overrode config.
- Dashboard: every auto-capable field gets an **auto** toggle (checked =
  follow the engine; saving unchecked pins it manual), a one-click
  **reset all to auto**, and a divergence warning when a pinned value
  disagrees with what the engine reports. The backends table shows the
  effective value with its source (manual / detected / default) and flags
  rows whose manual value diverges from detection.
- Tests: `tests/test_config.py` (manual/auto tracking, save semantics,
  defaults drift-guard), `tests/test_discovery.py` (parsers against the
  verified shapes, store persistence, the discoverer's skip rules incl.
  mid-load 503), plus reworked prober/router/server tests for the new
  priority. `tests/fake_backend.py` grew `/props`, a mid-load 503 lever
  and per-engine `n_ctx`/modality controls.

### Changed

- **Upgrade path:** values already in your `config.json` are treated as
  manual — deliberate choices keep winning, nothing flips silently on
  upgrade. Where a manual value now disagrees with the engine's report
  (previously the report won), the dashboard warns and offers per-field
  and one-click reset-to-auto.
- `GET /admin/api/backends` carries `explicit` (pinned fields),
  `detected` (engine-reported facts) and `effective` (what routing uses)
  per backend. Admin `PATCH` with a field set to `null` resets that field
  to auto; `DELETE` also purges the backend's detected facts.
- README, `config.example.json`: the minimal-backend shape and the
  manual/detected/default priority.

## 0.3.4 — 2026-12-22

### Fixed

- Router ETA double-counted the sticky-session prompt-cache discount: the
  code scaled `prefill` by `hit_factor` **and** subtracted
  `prefill × (1 − hit_factor)` from the total, so the effective prefill term
  became `prefill × (2·hit_factor − 1)` — negative for any prompt whose
  prefill outweighed the rest of the ETA at the default `hit_factor` 0.15.
  The breakdown now keeps the full prefill time, subtracts the saving exactly
  once, and the predicted first token lands after the post-cache prefill
  (unchanged TTFT semantics, now pinned by a regression test).

### Changed

- `python -m wp.passwd` with no argument now prompts for the admin password
  twice with hidden input, so the password never lands in shell history or
  the process list (quick start updated; the argv form still works but is
  documented as the avoidable option). Piped/non-TTY stdin reads plain lines
  for scripted use.
- README: the cache-math formula block now spells out that `hit_factor` is
  the fraction of the prefill still paid and that the saving is subtracted
  exactly once.

### Added

- Empirical engine findings, verified 2026-12-21/22:
  - Stock llama.cpp answers `/health` with HTTP 503
    `{"error":{"message":"Loading model"}}` **while the model is loading**
    (observed on cold start and on wake-from-sleep reload). Waypoint counts
    that as a failed probe, so a mid-load box stops receiving routing until
    the load finishes — documented under "Backend requirements".
  - Home-fleet live trial (three boxes, two custom engines reporting
    `loaded`/`loading`): 16 real chat completions routed, loaded vs
    idle-unloaded states classified correctly, no request sent to the
    idle-unloaded box while warm ones could take it. Measured fleet facts
    (900 s idle-unload, 75–90 s cold reload, ~30 s loading window) are now
    cited under "Tested engines".

## 0.3.3 — 2026-12-22

Stock-engine compatibility release: verified against a real stock
llama.cpp server (b13595, Windows CPU build) plus a tiny Qwen2.5-0.5B GGUF.

### Fixed

- `/health` bodies without load-state keys (stock llama.cpp answers plain
  `{"status":"ok"}`) are now treated as **loaded** instead of idle. Before,
  every stock engine was classified `online_idle` forever, so the router
  charged a phantom cold-load wait on every dispatch (and, with a
  `seed_cold_load_s` set, systematically avoided perfectly warm boxes).
  Explicit `loaded`/`loading` keys still win, so engines that report their
  unload state are unaffected. Regression tests in `tests/test_prober.py`.

### Added

- `python -m wp.passwd '<password>'` CLI prints the admin password hash —
  the README quick start no longer needs a local Python checkout for the
  hashing step (`docker compose run --rm waypoint python -m wp.passwd …`).
- README: per-engine compatibility facts from the real stock-llama.cpp
  test run, and a simulated-router benchmark table with reproduce commands.

### Changed

- Malformed JSON request bodies (admin login, admin write endpoints) now
  return a clean `400 invalid JSON body` instead of an unhandled-decoder
  `500` with a stack trace. Regression test in `tests/test_server.py`.

## 0.3.2 — 2026-12-22

### Changed

- Dashboard: the "Recent routing decisions" table now shows the newest 25
  rows with a "Show all N decisions" button underneath to expand (and
  collapse back). The retained log itself is unchanged.

## 0.3.1 — 2026-12-22

Live-fleet bugfix release: three defects found in production (a stuck queue,
a failover cascade of instant 502s, and a misleading "offline" label) are
fixed, each with a regression test.

### Fixed

- Retry after a pre-output failure no longer re-uses the stale dispatch. The
  re-queued job kept its old router event, backend id and in-flight handle,
  so `submit()` returned instantly with the FAILED backend and an already
  expired TTFT deadline — instant watchdog overrun on every retry, no
  failover, and a 502 after three attempts (~170 ms apart).
- Stream teardown can no longer leak a backend slot. The generator's finally
  closed the upstream response BEFORE releasing the router slot; an
  `aclose()` failure (or a client-disconnect cancellation landing mid-await)
  skipped the release, leaving `active=1` on an idle box forever — the
  dispatch queue then deadlocked behind the phantom handle. Teardown now
  releases the slot synchronously first, then finishes, then closes; the
  server also closes the proxy generator explicitly on disconnect.
- Defense in depth: every router pump pass reaps in-flight handles older
  than `request_timeout_s` + 60 s (they cannot belong to a live request), so
  even an unforeseen leak self-heals within one pump instead of deadlocking
  the fleet.
- A disabled backend now reports `disabled` instead of keeping its last live
  state (typically a stale red `offline`); the prober sets the state on its
  next pass and the dashboard shows it in grey.

## 0.3.0 — 2026-12-22

First public release.

### Added

- Predictive ETA routing: every request is scored against learned per-backend
  speed (decode tok/s, prefill, cold-load, queue wait) and sent to the
  backend expected to finish soonest.
- Online learner (EWMA) seeded from config, persisted in SQLite; engine
  `/health` facts override config while a backend is reachable.
- OpenAI-compatible proxy: `/v1/chat/completions` (streaming + non-streaming),
  `/v1/models`, Bearer client keys, model aliases (`serves`).
- Admin API + dashboard: live fleet view (public), add/edit/delete backends,
  live settings, password change (sign-in required).
- Decision log with per-request ETA breakdown (queue / cold load / prefill /
  generation), alternatives considered, and measured actual duration.
- Adaptive probing (fast while busy, slow while idle), offline detection,
  wake-on-demand for cold backends, queue with aging and max-wait cap.
- Benchmark scripts: simulated-fleet policy comparison and per-request
  overhead measurement.

### Fixed (relative to the private 0.2.x line)

- ETA no longer uses the client's `max_tokens` as the predicted output length;
  it uses the learned mean output length, capped by `max_tokens` when set.
- Cache-hit prompts no longer inflate learned prefill speed (implausible
  prefill samples are dropped).
- Dispatch reasons no longer say "ready now" after a queue wait; the waited
  time is reported explicitly, and zero-discount cache notes are suppressed.
