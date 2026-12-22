# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/); versions follow semver.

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
