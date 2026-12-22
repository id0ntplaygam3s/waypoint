# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/); versions follow semver.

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
