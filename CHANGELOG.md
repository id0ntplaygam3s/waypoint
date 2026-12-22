# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/); versions follow semver.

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
