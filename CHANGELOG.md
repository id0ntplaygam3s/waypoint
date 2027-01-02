# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/); versions follow semver.

## 0.8.17 — 2027-01-01

- **Fixed: stale seed-divergence latches survive a seed correction.** The
  divergence latch is edge-triggered on observations, but seeds also
  change on paths that generate none - an admin PATCH, a benchmark seed
  write, a hot config reload - and a disabled backend never generates
  any. A latch fired against a stale seed therefore persisted on the
  dashboard forever after the operator corrected it. `Learner.reseed()`
  now re-evaluates the latches against the new seeds on every seed-write
  door: a corrected seed under the current learned estimates clears the
  tag and event immediately, no new traffic required.
- **Added: opt-in cold-load measurement to the seed benchmark.** The
  benchmark dialog carries a "measure cold load" tickbox; with it ticked,
  a cold phase runs after prefill: the backend is forced cold through
  its engine's own control route and one minimal request is timed to its
  first token - the price a real request pays when it arrives cold - and
  written to `seed_cold_load_s`. The endpoint knowledge lives in
  per-family `ColdControl` descriptors, never in user config: Basalt
  `/sleep` + `/wake` (body must name the model; named sleep keeps the
  weights RAM-resident - the cold price real traffic actually meets),
  Strata `/unload` + `/load` (a full engine reload, the true cold price).
  Families without a verified route skip the phase with a reason; the
  tickbox renders disabled with that reason as its tooltip. Restore is
  best-effort - a failed wake is logged, never errors the run - and the
  cold probe gets its own generous timeout (240 s) since a cold engine is
  the one thing allowed to be slow. POST body: `{"cold": true}`.
- **Added: parked-engine display ("Asleep").** Basalt's idle-sleep state
  ("asleep": loaded, VRAM free, wakes on the next request) now reads as
  idle for the busy count - no phantom progress strip - and the backend
  card shows an amber "Asleep" chip with a parked reason line instead of
  "Ready". Display-only composition with the same freshness gate as the
  busy count: polling off, never polled, or a stale reading all read
  Ready. Chip precedence: Disabled > offline > Held > Asleep > probe
  state.
- **Improved: the Alternatives card's chosen row now carries its predicted
  total** ("s1 (chosen) · 4.1s · queued 4.1s for a slot, …") next to the win
  reason, matching the per-backend totals the other rows already show.
- **Changed: benchmark worst-case deadline.** The dashboard's bench poll
  deadline grew to cover the cold phase (settle cap + warm phases + the
  240 s cold probe).

## 0.8.16 — 2027-01-01

- **Added: depth-bucket prefill pricing.** The router prices each prompt
  at the learned rate for ITS prompt-depth bucket instead of one blended
  global rate, shrinking toward the global rate while bucket evidence is
  thin. A box that is ~10x slower on deep prompts - the fleet-audit
  signature - is now priced honestly at both depths, so deep-prompt TTFT
  windows stop being under-estimated by the shallow-prompt average. The
  deadline shape is unchanged (OVERRUN_GRACE_S 3.0 / TTFT_SLACK_FRACTION
  0.30); `record_overrun` keeps its censored-bound semantics, and the
  bound now also caps the bucket at that depth.
- **Added: seed-divergence warning.** A learned metric (prefill rate,
  cold load) drifting more than `seed_divergence_ratio` (default 3.0) x
  from its config seed in either direction warns exactly once per
  episode - one `stats` event plus a tag in the Learned-stats table -
  and re-arms when the gap closes. Non-positive seeds and learned values
  skip and re-arm; the latch never re-warns inside one regime. 0 = off;
  hot-reloadable.
- **Added: learned stats auto-reset on engine change.** The
  family-change watch resolves identity in badge order minus the manual
  pin - the engine's self-reported `/health` service string first, the
  shape fingerprint as fallback - so an in-place strata -> basalt swap
  (identical llama.cpp shapes, invisible to a fingerprint-only watch)
  fires the flip. After three consecutive new-family polls the learned
  rates, depth buckets and divergence latches reset - they still
  describe the old engine - and a `stats` event records the flip with
  the pre-reset values. `auto_reset_on_engine_change` (default True)
  gates only the reset; the event fires in both knob states. Manual
  seeds are never touched. Hot-reloadable.
- **Fixed: corrupt-state hardening on the new pricing doors.** An
  adversarial pass before promotion found hand-edited or corrupted
  persisted rates pricing straight through the router: a negative rate
  inverted the deadline math, NULL/0 priced a healthy depth near zero,
  and inf - which SQLite stores verbatim - priced it infinitely fast.
  The depth-bucket loader drops non-finite/non-positive rows (the next
  honest sample replaces them), global and bucket reads gate at the use
  site with 0.0 falling back to the seed/default chain, and the
  divergence latch skips + re-arms on a non-finite learned value.

## 0.8.15 — 2026-12-31

- **Added: shadow strategies now compare.** `shadow_strategies` was
  stored but never simulated; every dispatch decision now evaluates each
  enabled policy (round robin, fixed priority) against the same candidate
  set the live router scored, and the agreement / divergence rides the
  decision row. Purely observational: shadow picks never route traffic
  and never mutate routing state; an empty list turns the pass off
  entirely (rows carry no shadow field).
- **Changed: the comparison is off by default.** The default list is now
  empty - the pass is a debugging aid, so operators opt in explicitly
  (dashboard checkboxes or config file). Configs that already listed
  policies keep them.
- **Added: shadow rollup on the Routing tab.** A strip above the
  decisions table shows per-policy agreement % and pick spread, and the
  decision-detail card gains a third "Shadow picks" panel. The rollup
  also rides `/_view` (`shadow`).
- **Changed: the settings shadow control is checkboxes only.** The
  free-text "Extra strategies" field is gone - a policy has to be
  implemented in code before it can be compared, so a typed name could
  only ever be ignored. The shadow field sits under a "Diagnostics"
  subheading in Live settings.
- **Added: All on / All off buttons** beside the shadow checkboxes - set
  every policy in one click; Save is still required, like any other edit.
- **Changed: the decision-detail "Shadow picks" card only appears for
  decisions that carry the comparison** - a decision recorded while the
  pass was off no longer shows a placeholder card.

## 0.8.14 — 2026-12-31

- **Added: GPU utilisation and board power on the backend cards.** Two more
  engine-reported facts join the overview grid: GPU utilisation (the mean
  across cards on multi-GPU boxes) and board power (summed across cards),
  each with the per-card readings in the tooltip. Both are already derived
  by the thermal poll, so no new polling; engines that report neither show
  a dash.
- **Added: KV-cache context bar on the live strip.** Basalt-shape engines
  report the current job's KV-cache occupancy (`live.kv`: used vs capacity
  tokens, live-verified 2026-12-31); the strip now shows a second, quieter
  bar for it under the job-progress bar. Strata's live block has no `kv`
  key, so the bar simply is not there when it is absent — never inferred
  from `prompt_tokens`.
- **Changed: the quieter card facts moved into a ⋯ menu.** Latency,
  thermal-guard temperature, CPU utilisation and cold-load time now ride
  in a small per-card menu instead of the grid, keeping the at-a-glance
  grid to nine facts in three tidy rows. Same values, same tooltips.

## 0.8.13 — 2026-12-31

- **Added: PCIe link facts on the backend cards.** The overview card now
  shows the PCIe generation ceiling and lane width of each box's slowest
  card (e.g. `3.0 · x8`), with the per-card detail and sampled RX/TX
  throughput in the tooltip. The current generation idles down between
  requests, so the ceiling is the stable display figure. Both engine
  payload shapes parse: per-card `pcie_*` keys in `hardware.gpus[]`
  (Strata 0.2.x / Basalt) and `gpu_pcie_*` flat scalars (older Strata
  builds); engines that report no PCIe facts show a dash. The fields also
  ride `/_view` and `/_status` (`pcie_gen_max`, `pcie_width`,
  `pcie_rx_mb`, `pcie_tx_mb`).

## 0.8.12 — 2026-12-31

- **Changed: Measure seeds decodes the worst-case regime.** The decode
  probe prompt now asks the engine to reason (was: count to two hundred,
  which thinking engines barely reason on), so a thinking engine's
  256-token window is its reasoning phase - its slowest decode, and the
  regime real traffic spends most of its tokens in. Reasoning chunks
  already counted as generation; the run now also reports the regime it
  measured (`thinking` / `mixed` / `none`, by the reasoning share of the
  window) in the event log and the result line. The seed stays a prior:
  the learner refines it toward the real traffic blend within a few
  real requests. Vision and tool shapes are unchanged by design: vision
  affects prefill (covered by the deep-context anchor), tools and
  grammar do not slow decode.


## 0.8.11 — 2026-12-31

- **Added: Measure seeds benchmark.** The backend edit drawer carries a
  **Measure seeds** button: it disables the backend, lets the gateway's
  in-flight work drain, then measures raw decode and prompt-processing
  speed against the engine with streaming probes and writes
  `seed_decode_tps` / `seed_prefill_tps` into the config. The prior
  enabled state is restored before the save, so the temporary disable
  never reaches the config file; `seed_cold_load_s` is left alone (the
  API surface cannot force an engine unload). One run at a time,
  gateway-wide; a failed prefill probe still keeps the decode
  measurement. New admin routes `POST` / `GET`
  `/admin/api/backends/<id>/benchmark` (start / poll status).
- **Changed: Measure seeds probes strengthened.** The decode probe is now
  a discarded warm-up plus three 256-token streaming completions with the
  median winning (was: a single 64-token request whose sub-second window
  let per-chunk jitter dominate), and the decode prompt counts to two
  hundred so the window is never cut short by the model finishing its
  answer early. The prefill probe takes two samples per prompt size
  (fastest time-to-first-chunk wins) and scales its large anchor to a
  quarter of the backend's context window, clamped to 4,300-32,768
  tokens, because the router extrapolates the measured slope to
  arbitrary job sizes - a shallow-only slope under-prices deep requests.
  Every prefill sample carries a fresh unique tag so the engines' prefix
  caches can never answer it. Failed reps and samples are skipped; a
  phase only errors when nothing usable remains. The dashboard poll
  deadline covers the longer worst case.
- **Changed: Measure seeds is interruption-safe.** The temporary
  disable is now restore-and-persist on every ending path: a config
  save that lands during a run can no longer leave the backend
  disabled on disk. An intent marker (`bench-intent.json` next to the
  config file) records the pre-bench enabled state before the disable;
  if the process dies mid-run (SIGKILL, crash, power loss) the next
  startup restores exactly that recorded state - a backend disabled
  before the benchmark stays disabled, one enabled stays enabled - and
  clears the marker. Graceful endings (success, error, app shutdown)
  restore, persist and clear without the marker ever mattering.

## 0.8.10 — 2026-12-30

- **Changed: Advanced settings panel redesigned.** One card per section
  with a responsive field grid (collapses to a single column on narrow
  screens); every control carries its tooltip and a default line under
  it. A field you changed shows a per-field revert arrow, and the action
  bar counts the changes and offers **Discard all** and **Reset to
  defaults** - the reset dialog lists each field's current value next to
  its default and only fills the form; nothing is written until Save.
  The settings schema route now carries each field's dataclass default
  (factory metadata, never a live value) as the single source of truth
  for the default line, the revert baseline and the reset dialog.
  Saving the panel or the config.json editor refreshes the other on the
  next tick, and a panel with unsaved edits is never clobbered - both
  directions are now pinned by a server-side test.

## 0.8.9 — 2026-12-30

- **Added: Advanced settings panel.** The dashboard Settings tab now
  carries every settings key that is not a secret as a typed control -
  checkbox, number box, text, comma-separated list or JSON box - grouped
  the way `config.json` is (Listener & access, Probing & discovery,
  Queue & routing, Hot reload). Each field has a tooltip; the listen
  socket keys carry a restart chip. Values are type-checked in the
  browser before Save and again at the door: the settings PATCH now
  accepts every non-denylisted key, coerces types, normalizes shadow
  strategies and refuses the whole body on any bad key - nothing
  half-applies. `api_keys` and `admin_password_hash` keep their
  dedicated flows. The panel renders from an admin-only
  `GET /admin/api/settings/schema` derived from the same treatment sets
  that gate the save, so it can never offer a key the endpoint rejects.

## 0.8.8 — 2026-12-30

- **Added: background-wake a faster cold box.** The sequential cold-load
  lock-in is fixed: when a box much faster than the one being dispatched
  keeps losing bids only because it is cold (idle-unloaded), and those
  misses accumulate inside the idle-unload window, an async waker
  pre-loads the fast box behind the scenes. Controlled by
  `settings.wake_faster_after` - the number of consecutive faster-box
  misses that trigger a wake; `0` (default) disables it. Real requests
  never wait on the waker: it is fire-and-forget, holds no dispatch lock
  or slot, and a failed wake just blocks that bid for the window. On a
  burst-shaped benchmark (10 requests 5 s apart, 1200 s between bursts,
  mixed fleet) it cut mean completion 25 % and p95 44 % while reducing
  total cold loads.
- **Added: bench attribution and burst-shape knobs.**
  `scripts/bench_router.py` now records per-job serving box, completion
  time and cold-load cost, plus wake events; `--burst-size` and
  `--intra-gap-s` model bursty real-world traffic instead of uniform
  arrival spacing.

## 0.8.7 — 2026-12-30

- **Added: per-key client-key management.** `settings.api_keys` can now be
  added to and removed from one key at a time, without replacing the whole
  list or editing `config.json` by hand. New admin endpoints:
  `GET /admin/api/client-keys` (fingerprints only),
  `POST /admin/api/client-keys` (`{"keys": [...]}`; trimmed, de-duped,
  all-or-nothing validation) and
  `DELETE /admin/api/client-keys/{fingerprint}` (404 on unknown, 400 on
  malformed). A key's identity is its fingerprint - the first 8 hex
  characters of its SHA-256 - so removal is stable against list-position
  shifts (a stale page or second tab cannot delete the wrong key by
  index). The surface is write-only: no response, event or read door ever
  carries key plaintext. Every mutation goes through the atomic save path,
  so changes apply to the running gateway at once (the `/v1` auth door
  reads the live list) and persist to `config.json`. Tradeoff: an
  admin-read caller learns sha256 prefixes and could offline-crack a weak
  key - keep client keys long and random. The dashboard Settings tab gains
  a Client keys panel (write-only add field, fingerprint list with remove
  buttons, fail-closed empty state); the config editor keeps its
  `***REDACTED***` placeholder contract unchanged and now points at the
  panel.

## 0.8.6 — 2026-12-29

- **Added: key/URL tie rule.** A stored engine key never rides an edit to
  a different URL. Changing `base_url` or `temp_url` (normalized compare;
  `health_url` is exempt - it is probed keyless) of a keyed backend is
  refused unless the edit re-declares the credential (a different typed
  key or a different `api_key_env` name - an unchanged env name resubmitted
  by the dashboard form does NOT count), clears the key (`api_key: ""`),
  or carries an explicit confirm. The confirm pseudo-field
  (`confirm_key_source` on the backend PATCH; an id list on the config
  editor POST) is honoured only with a valid admin session - without one
  it is ignored, so an open-mode caller cannot move a stored key at all.
  Refusals answer `400` with
  `code: key_source_confirmation_required`.
- **Added: test connection withholds the stored key on a changed URL.** A
  blank key field falls back to the stored backend's key only while the
  submitted base URL still matches the saved one; otherwise the probe runs
  keyless, `auth.stored_key_withheld` is set and a top-level `note` says
  so, so the UI never reports "no key required" for an untested URL. A
  typed key always wins.
- **Added: config editor key redaction.** `GET /admin/api/config` shows
  backend key literals as `***REDACTED***` and collapses `settings.api_keys`
  to the placeholder alone; saving restores the stored values (backend
  keys by id, client keys as a whole list) and a placeholder that matches
  no saved backend rejects the save - the placeholder never reaches the
  file. Restoring saves write canonical JSON; keyless saves stay verbatim.
  A malformed file gets best-effort regex redaction (documented gap).
- **Dashboard:** the backend dialog gains a "clear stored key" checkbox
  (a blank key field alone means keep-existing) and a confirm-and-resend
  prompt for the tie rule when signed in; test connection reports the
  withheld-key case instead of a green "no key required".

## 0.8.5 — 2026-12-28

- **Fixed: a connection-level request failure could leave the wake window
  open.** 0.8.4 breaks the window on failed probes and disablements; a
  connect/refused/timeout/unreachable request failure takes the backend
  offline ahead of the probe clock but did not touch the stamp, so a wake
  completing across that gap could still be timed from a pre-failure IDLE
  observation. The stamp is now popped on that path too. Server-side
  errors (500 etc) deliberately do not break the window: the engine
  answered, so probes keep observing.

## 0.8.4 — 2026-12-28

- **Fixed: an outage could poison the cold-load prior.** The prober's
  wake teacher stamped the time of the last IDLE observation, but only
  probe success ever reached the teacher - and the branch meant to
  invalidate the stamp on a gap (OFFLINE/UNKNOWN) is unreachable there,
  because a successful probe never reports those states. A backend that
  went offline while IDLE-stamped kept its stamp: when it came back with
  the engine loaded, the whole outage was timed as one "cold load" (seen
  in the wild: a ~5.6 h shutdown recorded as a 20166.6 s wake). The
  poisoned prior then priced the box out of every race until enough
  clean samples decayed it - which never arrives, because a priced-out
  box wins no traffic to sample. A failed probe (or a disablement) now
  breaks wake-window continuity where the gap actually occurs: at most
  one wake sample is lost, never a poisoned one.

## 0.8.3 — 2026-12-27

- **Added: model-residency-aware routing.** Engines that name their
  resident model in `/health` (`loaded` + `model`) are now charged the
  cold-load prior when a request asks for a DIFFERENT model: the old
  pricing promised a warm first token while the engine had to evict and
  reload. The swap charge flows into the TTFT watchdog window too, so a
  slow swap is no longer killed as a prefill overrun. Engines without
  load-state reporting keep warm pricing (conservative by construction).
- **Added: per-model cold-load learning.** Cold wakes are recorded per
  (backend, model) in a new `model_cold` table; routing prices each
  model's next wake with its own learned time (per-model prior, then the
  backend scalar, then `seed_cold_load_s`). The per-backend scalar keeps
  updating as the blended fallback and dashboard stat.
- **Fixed: swap dispatches no longer poison prefill learning.** A
  TTFT-watchdog kill of a model-swap dispatch conflates the swap with
  prefill; it is now excluded from overrun learning exactly like an
  idle dispatch's kill.

## 0.8.2 — 2026-12-26

- **Added: tooltip controls in Live settings.** `tooltips_enabled`
  (default on) hides every hover/focus hint; `tooltip_duration_s`
  (default `10`) is how long a tip stays up before it hides itself -
  `0` keeps it until the pointer/focus moves away. Both apply live after
  Save, for every viewer.
- **Fixed: the 2.5 s feed refresh no longer kills tooltips mid-read.**
  Row rebuilds under the cursor used to drop the tip (stale-target
  pruning); a tip now lives out its window, so the long ones are
  readable.

## 0.8.1 — 2026-12-26

- **Changed: the context window gate refuses on the prompt alone.** The
  client's `max_tokens` no longer gates: a request whose prompt fits but
  whose prompt + cap exceeds the window now routes - the engine truncates
  generation at the limit (`finish_reason=length`), the same native
  behaviour a cap at the window always had. The old rule was
  inconsistent (a cap one token below the window refused, a cap at it
  routed) and 503'd requests that physically fit, because the prompt
  estimate is the chars/4 count scaled by the fleet's learned average
  token ratio - an EWMA of denser traffic that over-prices prose-heavy
  conversations. The no-capable 503 hint is now "compact the
  conversation": lowering `max_tokens` no longer changes the verdict.

## 0.8.0 — 2026-12-26

- **Added: `config.json` hot reload.** The RUNNING gateway re-reads the
  config file every `config_watch_s` seconds (default `5.0`; `0` = off)
  and applies whatever changed - settings, component knobs (probe and
  discovery cadences, queue policy, timeouts), backend add/edit/remove -
  with no restart, for ANY edit path (scp, `docker cp`, the TrueNAS
  share). All-or-nothing: a malformed file warns once per distinct
  content and the gateway keeps running on the last good config; env
  overrides are re-applied before the diff. The one exception:
  `listen_host`/`listen_port` apply to the config, but the socket only
  rebinds on restart (the log says so).
- **Added: the config editor on the dashboard.** The Settings tab gains a
  raw `config.json` panel behind the same admin gate: the client parses
  before Save (a syntax error names the line and column), the server
  re-validates like the file load and answers a clean 400, then writes
  the file and applies it live. Revert and Prettify included; out-of-band
  edits appear whenever the box is not dirty. The API equivalent is
  `GET`/`POST /admin/api/config`.
- **Added: shadow-strategy clarity.** Per-policy tooltips (what each
  policy does, when to reach for it) and live feedback on the extras
  field (duplicates, overlap with the checkboxes, unknown names - all
  stored as-is, never routed). The list is now canonicalised on every
  door - file load, editor, dashboard PATCH: trimmed, de-duplicated,
  first mention wins.
- **Changed: the docs describe the code.** Shadow strategies were claimed
  "simulated beside the real router" in concepts/glossary/config example
  with no simulation code behind them; they are stored for a future
  comparison pass and nothing routes or compares with them today.
- **Changed: `config.example.json` trimmed to the slim style** - keys at
  their defaults stay out (the live fleet's config did the same);
  `docs/config-reference.md` remains the full key list.

## 0.7.2 — 2026-12-26

- **Added: the queue rides through backend restarts.** When the only
  backends a request fits are OFFLINE (a reboot in progress), the request
  used to fail fast with a bare `503 no capable backend` - on the live
  fleet it fired 14 times while the one fitting box rebooted for 91 s,
  and the client had to say "continue" by hand afterwards. It now queues
  behind the offline fit on the existing deadline machinery (floor
  `queue_max_wait_s`) and dispatches the moment the prober brings one
  back; a backend that stays down past the deadline sheds to the usual
  retryable `429`. `enabled: false` does not ride - that is a config
  choice, not an outage.
- **Added: the no-capable `503` says why.** Per-backend reasons with the
  gate's own numbers (`a: context too large (est 138321 > window 131072);
  b: disabled`), a compact / lower-`max_tokens` hint when the window is
  the only blocker, a gateway-log warning, and a `no-capable` decision
  row + shed counter - the observability a shed already had. The
  dashboard's shed card is kind-aware.
- **Changed: one capability filter.** `capability_reason()` is now the
  single disabled/tools/vision/model/window gate used by ETA routing, the
  alias candidates and the 503 diagnostics - a box excluded on one path
  is excluded on all.

## 0.7.1 — 2026-12-25

- **Fixed: engine-family badges mislabelled derivative engines.** The
  0.7.0 fingerprint rules read shapes shared across the llama.cpp family:
  Strata and Basalt serve the same `/props` pair as llama.cpp, so every
  engine matched the llama.cpp rule, while the Strata `/metrics` rule
  (live.slots + tok_s + engine) misfired on Basalt's identically-shaped
  live block and missed Strata 0.1.79, which sends no `live.slots`.
  Two pollers writing last-write-wins also made a double-matching engine
  oscillate between badges.
- **Changed: identity is now the engine's own `/health` service string**
  (exact family-id match; 'strata'/'basalt' verified verbatim across the
  live fleet 2026-12-25), resolved at display time as pin > service >
  stored fingerprint. The fast health prober already fetches `/health` on
  every backend - zero extra requests. The `/props` pair remains as a
  family-shape fallback for engines that do not self-report; the Strata
  `/metrics` rule and the thermal poller's fingerprint piggyback are
  removed.

## 0.7.0 — 2026-12-25

- **Added: engine-profile registry and dashboard family badge.**
  `wp/engines.py` consolidates per-engine wire-shape knowledge (previously
  scattered across discovery/thermal/occupancy) into profiles for engines
  actually run and verified. Each backend card shows an engine-family
  chip, fingerprinted from payloads the existing polls already fetch -
  zero extra requests, strict rules, ambiguity resolves to generic.
  Display-only: routing never reads it.
- **Added: `engine` backend config key.** Manual engine-family pin; wins
  over the fingerprint. Any string is accepted; unknown ids fall back to
  generic knowledge.
- **Added: `docs/compatibility.md`.** Per-engine compatibility matrix
  (live-verified vs documented vs mock, with dates, versions and sources),
  a verification log and a self-verification procedure. Ollama's `/v1`
  shim verified live 2026-12-25 (v0.40.26): usage always present,
  reasoning in the `reasoning` field name, tools stream + non-stream,
  `[DONE]` and `include_usage` honoured - and no `/health` route, so
  point `health_url` at e.g. `/api/version`.

## 0.6.21 — 2026-12-25

- **Added: cross-site gate on admin mutations.** `POST`/`PATCH`/`DELETE`
  under `/admin` (including login/logout) now refuse a request whose
  `Origin` names a different host:port than the request's `Host` - the
  scheme is ignored, and requests without `Origin` (scripts, curl) pass.
  A non-empty body must also declare `application/json`, closing the
  form-post/no-preflight shape. `/v1/*` and key handling are untouched.
- **Added: README security warning.** Editing the fleet means dialing
  engine keys to whatever URL a backend names, so anyone who can reach
  the dashboard can obtain them - keep it private or require login.

## 0.6.20 — 2026-12-25

- **Fixed: deleting a backend (or its learned stats) from a signed-in
  session threw `Cannot set properties of undefined` instead of deleting.**
  The admin fetch helper only created its headers object when a request
  carried a body — but DELETE carries none, so attaching the CSRF token
  crashed before the request went out. Open-mode sessions (no CSRF token)
  were unaffected, which is why it hid until someone signed in. Headers
  now always exist.

## 0.6.19 — 2026-12-25

- **Changed: the ETA-miss chip is colour-coded by direction.** "▼ faster
  than ETA" was amber — the same as a miss in the wrong direction. Faster
  is good news: it now renders green (the existing palette's success
  colour); "▲ slower than ETA" stays amber. The tooltip is unchanged.

## 0.6.18 — 2026-12-25

- **Added: live progress strips on busy backend tiles.** While a box is
  actively working (occupancy polling on — `occupancy_interval_s`), the
  tile's sparkline area swaps for the engine's own current-job report:
  phase, elapsed time, generation speed, jobs waiting inside the engine,
  and a progress bar — generated tokens against the client's `max_tokens`
  cap, or the prompt prefill while the prompt is read (animated
  indeterminate when the engine reports no cap). Idle — or a stale
  reading — keeps the hourly decode sparkline exactly as before. The
  validated fields ride `/_status` as `occ_live`, gated on reading age
  like `occ_busy`; engines that report nothing about the current job
  simply keep their sparkline.

## 0.6.17 — 2026-12-25

- **Fixed: boxes no longer close when a drag releases outside them.**
  Click-and-drag inside the backend editor (e.g. selecting a temperature
  to replace it) and releasing the mouse outside the panel closed it,
  because the browser fires the click on the backdrop. Backdrop close and
  the routing-card click-away now require the press to have started
  outside.

## 0.6.16 — 2026-12-25

- **Fixed: tooltips no longer float over open panels.** The tooltip of the
  button that opened a modal — the Backends table's Edit button — stayed on
  screen over the dialog, and the auto-refresh's focus restore re-focused it
  every tick, popping its tip over the panel again. Tooltips are now cleared
  when a modal opens and closes, suppressed for targets outside the open
  panel, and the Edit button no longer carries a tip (self-explanatory).

## 0.6.15 — 2026-12-25

Tooltips everywhere they help: every tab now explains itself on hover.

- **Backend editor.** Every field carries a tooltip — connection fields,
  the auto/pinned semantics behind each auto checkbox, the seed values and
  what replaces them, slots, idle unload, quality, and the thermal guard's
  hold/release behaviour.
- **Settings.** Default model, best order, shadow strategies and the
  startup-settings rows each explain what they do and where they apply.
- **Tables and filters.** The remaining bare column headers (backend,
  model, ID/name, learned-stats backend, events) and the routing filters
  now have tooltips; the danger-zone controls explain what forgetting
  learned stats does.

## 0.6.14 — 2026-12-25

Clicking a routing decision now works from the overview, and the decision
card stops vanishing on its own.

- **Overview rows open the detail cards.** A click (or Enter/Space) on a
  routing-preview row opens the same two cards the Routing tab shows: the
  decision-time breakdown and the alternatives comparison. The selection is
  shared between the two tabs.
- **The card stays until you dismiss it.** The selected decision is
  snapshotted on render, so the 200-row decisions ring evicting it while
  newer entries arrive can no longer make the card disappear mid-read. It
  closes only deliberately: clicking the row again, or clicking anywhere
  outside the rows, the open cards and interactive controls - on both tabs.
  Switching tabs keeps the selection (and the card) alive.

## 0.6.13 — 2026-12-24

The overview tab tells the fleet story end to end: backend cards, then the
newest routing decisions, then recent events - and events no longer push
the fleet off the screen.

- **Routing preview.** A new box between the backend cards and recent
  events shows the five newest routing decisions in the same columns as
  the Routing tab (when, backend, queue wait, predicted and actual run,
  model, result). It is deliberately inert - no sorting, filters or
  expansion; a "Show more" button opens the full Routing tab.
- **Recent events, halved.** The events table collapsed to the four
  newest rows; "Show all N events" expands it in place (and back), the
  expanded list scrolling inside the old bounded height.

## 0.6.12 — 2026-12-24

"Test connection" now checks the API key, not just reachability.

- **Root cause.** Keyed engines answer `/health` without auth, so the
  dialog reported a box with a wrong or missing key as "reachable —
  HTTP 200" while every routed request got a 401.
- **Fix.** After a successful health probe, the endpoint makes one GET
  of the engine's model list with the resolved key (typed key first,
  else the stored backend's - direct or via its env var) and reports an
  additive `auth` block: a 401/403 is flagged as key rejected (amber in
  the dialog, never green); any other non-2xx is inconclusive; the key
  is never echoed and routing state is untouched.

## 0.6.11 — 2026-12-24

A thermally-held backend no longer masquerades as Ready on the overview.

- **Root cause.** The card badge renders the health-probe state only; the
  thermal hold was appended to the reason line, so a box held out of
  routing still showed a green "Ready" chip.
- **Fix.** While the guard holds a box, its badge reads an amber "Held"
  (overview card and backends table) instead of the probe state; it
  returns to the probe state as soon as the guard releases the hold.
  Offline and a manual disable still take precedence - a dead or
  deliberately-off box is the stronger fact.
- **Docs.** Dashboard screenshot regenerated for the current card
  layout; the README test-count note updated.

## 0.6.10 — 2026-12-24

The context-window gate now covers every routing path: on a mixed fleet a
request that cannot fit a backend's window never lands there - including
through the `fast`/`best` aliases.

- **Root cause.** The window check existed only in ETA scoring (`auto`),
  compared the raw chars/4 prompt estimate, and only for the prompt. The
  `fast`/`best` alias path filtered candidates on model/tools/vision
  alone, so a request larger than a small box's window could be dispatched
  to it; the estimate undercounts structured (JSON/tool) prompts; and the
  client's `max_tokens` was not part of the fit check, so a prompt that
  fit could still overflow mid-generation. Engines that context-shift
  instead of erroring answer 200 with the oldest tokens silently dropped -
  no error anywhere - so the only defense is routing.
- **Fix.** One shared gate now covers ETA scoring and alias candidates:
  the prompt estimate is scaled by the backend's learned `token_ratio`
  (the same correction the prefill ETA uses), and an explicit client
  `max_tokens`/`max_completion_tokens` below the window must fit alongside
  the prompt. A cap at or above the window is ignored - generation stops
  at the limit anyway - and uncapped generation is never gated: the
  learned output prediction is a typical, not a bound. A request that
  fits nowhere fails fast `503 no capable backend` instead of queueing
  until it sheds.
- **Unchanged.** A backend reporting no window is still never excluded
  (pin `max_context` or let detection fill it), and stickiness still
  cannot override the gate.

## 0.6.9 — 2026-12-24

Hardware facts on the overview cards: VRAM, CPU and RAM, plus per-card
GPU detail on multi-GPU boxes.

- **Root cause.** The temperature parser only knew the flat `/metrics`
  shape (`hardware.gpu_temp`). Engines reporting the newer per-card array
  (`hardware.gpus[]` - Strata 0.2.x and Basalt 0.9) answered `/metrics`
  fine but showed a dash, and the CPU/RAM/VRAM fields both families do
  report were ignored.
- **Fix.** One poll now extracts the whole hardware block; both payload
  shapes parse. On multi-GPU boxes the headline GPU temp is the hottest
  card - the guard keys on the worst case - VRAM and GPU power sum over
  cards, GPU utilization averages. The cards gain VRAM used/total, CPU %
  and RAM used/total facts, and the GPU-temp tooltip lists each card's
  own temperature when the engine reports a per-card array.
- **Not collected.** CPU temperature: neither engine family reports one
  (Strata is psutil-based with no temperature source; Basalt reports
  none), so there is nothing to display. A per-socket CPU breakdown is
  likewise not in either payload.

## 0.6.8 — 2026-12-24

GPU temperatures on the overview for every backend, plus the guard's limit
on the card (and a stuck-hold fix when the guard is switched off).

- **Root cause.** Temperature polling was gated on the `thermal_guard`
  opt-in, so only boxes with a configured limit ever reported one; every
  other card showed a dash even though the engine answered `/metrics` fine.
- **Fix.** Every enabled, non-offline backend is now polled for its
  temperature on the existing slow cadence (one extra `GET /metrics` per
  box per `thermal_interval_s`); engines that report no temperature simply
  keep the dash. The hysteresis latch stays opt-in: only a backend with
  `thermal_guard: true` can be held out of routing, and an unguarded
  reading never changes routing. The overview card gains a "Temp limit"
  fact: the temperature at which a configured guard holds the box, or `-`
  when no guard is set.
- **Stuck hold fixed.** Switching a guard off now releases an existing hold
  at once. Before, a box latched hot and then un-guarded stayed out of
  routing until someone re-enabled the guard and waited for a cool reading.

## 0.6.7 — 2026-12-24

Load-aware divert: a saturated fast machine no longer serialises a
concurrent burst while slower machines idle.

- **Root cause.** Routing is greedy min-ETA, so N concurrent agents all
  price the same fast box lowest; with `slots=1` that box serialises the
  pile. The escape for a queued job only fired after `divert_wait_s`
  (20 s, then hardcoded - not a Settings field), and the running job is
  priced near its predicted finish, so the saturated box kept winning the
  sort the whole time. Live observation (Dec 2026): 4 concurrent agents
  put ~81% of requests on the one fast box; TTFT ran 12-22 s against a
  ~2.2 s baseline and 27 client jobs died at their 30 s deadline.
- **Fix.** When the best machine for a queued job is full, the dispatch
  pass now also checks the best machine with a free slot NOW: a young job
  escapes there immediately when its projected total is within
  `divert_slop` (new, default 0.25) of the full machine's projected wait
  - clearly competitive, never marginally slower. `divert_wait_s` (now a
  Settings field, default unchanged at 20 s) stays the backstop: with no
  competitive free machine the job keeps its place, and once the timer
  passes it takes whatever is free.
- **Invariants kept.** The adaptive deadline, the shed path (429 +
  `Retry-After`) and stickiness are untouched; `divert_wait_s = 0` still
  means "escape as soon as any machine is free". Both knobs are now
  settable in `config.json` without a code change.

## 0.6.6 — 2026-12-24

ETA accuracy: sticky sessions price decode on their OWN backend's learned
output length instead of the fleet median.

- **Root cause.** `out_pred` was the MEDIAN across backends of each box's
  learned generation-length estimate (the 0.5.0 design). The median only
  reflects boxes receiving traffic RIGHT NOW: under a skewed mix (one busy
  box, quiet boxes whose windows are stale from an earlier regime) the
  fleet median prices long-form generations at the quiet boxes' short
  median. Live observation (Dec 2026): fleet median 256 tokens while the
  busy box's own median was 876; requests generating 1200-10000 tokens were
  priced at ~256 tokens of decode and `eta_ratio` (service basis, trailing
  300 s) ran 2.4-3.2. It could not self-correct: each window refills only
  from its own box's completions.
- **Fix.** When a session resolves to a sticky backend, decode is priced on
  that backend's learned length estimate - the box that WILL generate the
  reply, whose window tracks the traffic its sessions actually get, and
  which self-corrects as completions flow in. Non-sticky requests, and a
  sticky box with no length evidence yet, fall back to the fleet median
  exactly as before. Counterfactual replay against the prod observation
  ring at ship time (n=200, per-row reconstruction of the learned estimate
  at each decision): median `eta_ratio` 2.33 -> 0.95, p75 5.25 -> 2.57;
  the long-output buckets (the complaint) fell 7.42 -> 3.18 and
  11.35 -> 4.92, and mean / p75 / p90 absolute error all improved.
  Trade-off, measured: short turns (<600 tokens, 40% of traffic - all of
  them short turns INSIDE long warm sessions, not short sessions) price
  higher than before (0.51 -> 0.31 ratio). That is inherent to ANY single
  point estimate on heavy-tailed output: the median is the optimal point
  estimate for the median-ratio KPI, and per-session length learning was
  ruled out by the data (mixed sessions settle on the same median scale).
- **Invariants kept.** `br.prefill` stays FULL undiscounted (the 0.4.3
  watchdog deadline); cache discount, stickiness TTL and alias semantics
  untouched. `decode_tps` calibration verified clean against measured
  rates (p10 289 / median 325 / p90 369 vs learned 325) - no change.
  Queueing is out of scope for this KPI by design: the ring's `eta_s`
  excludes queue wait (router dispatch handle), matching `actual_s`
  (service-vs-service); waits surface in the queue KPI.
- **Follow-ups (deliberately not here).** A staleness filter for the fleet
  fallback (a NEW session's first request still prices on the fleet median
  under a skewed mix until stickiness binds). Per-session length learning
  was investigated and ruled out: the short turns it would rescue are
  short turns INSIDE long sessions, whose session medians land on the same
  scale as the backend's. Watch the short-bucket ratio under load; if
  <600-token traffic comes to dominate the mix, revisit the estimator.

## 0.6.5 — 2026-12-24

ETA calibration: the learned prefill rate no longer absorbs the fixed
per-request cost — prefill windows are attributed floor vs work, and the
router re-adds the floor.

- **Root cause.** `prefill_tps` was taught as `uncached_work / prefill_window`,
  but the window also carries a fixed floor (scheduling, cache lookup, wake
  residue, ~0.1–0.35 s). On cache-heavy traffic the floor dominates the
  window, so every sample taught a rate far below the engine's real
  throughput — the learned rate tracked the traffic mix, not the machine
  (live: one box drifted 2637 → 9599 tok/s across a day without the
  hardware changing). The contaminated rate then fed the router's sort and
  the TTFT watchdog, skewing routing decisions.
- **Three-band attribution in the learner.** Each prefill sample is keyed on
  its predicted work share `s = (work / rate) / window`: `s < 0.5` is floor
  evidence (residual = window − work teaches `prefill_floor_s`, the rate is
  left alone); `s > 0.75` is work evidence (rate ← EWMA of `work /
  (window − floor)`, net of the learned floor); the ambiguous middle
  teaches nothing rather than contaminating either belief. Residuals above
  a plausible fixed cost (5 s) are contention, not fixed cost: dropped,
  slots free. A work sample whose window is shorter than the learned floor
  cannot contain its claimed work (engine cache-lie) and is silenced.
  First-observation seeding is unchanged; the 128-token and plausibility
  gates are unchanged.
- **Router pricing.** `prefill = prefill_floor + work / prefill_tps` stays
  the FULL undiscounted prefill (the 0.4.3 watchdog invariant — the TTFT
  deadline faces floor + work); the sticky cache discount now applies to
  the WORK term only, since the engine pays the fixed cost on every
  request. `prefill_floor = 0` (unlearned or legacy row) reproduces the
  pre-0.6.5 formula exactly.
- **Wake-split unit fix (proxy).** Both wake-split paths now price the
  prefill side on the engine-reported prompt count (or the chars/4
  estimate scaled by the learned token ratio) before subtracting
  engine-scale `cached_tokens` — the old stream path subtracted it from
  the raw estimate, underflowing the work to 0 whenever the tokenizer
  ratio exceeded ~1 and folding the whole TTFT into `cold_load_s`. The
  estimate also predicts the FULL prefill (floor + work) so the learned
  floor no longer leaks into cold samples.
- **Migration.** `prefill_floor_s` / `n_floor_obs` columns are appended
  last and added via ALTER on open; legacy rows keep their learned values,
  floor starts at 0 (never guessed). No routing decision changes on a
  floor-free database.
- Docs: concepts (ETA scoring + learning), glossary and the README front
  door updated to match; docs version references aligned to 0.6.5.

## 0.6.4 — 2026-12-24

Strike counter capped — a dead box no longer stacks up meaningless
failure numbers.

- **`failures` stops at 99 (shows `99+` on the dashboard).** The prober
  re-checks a dead box every `probe_interval_s` (0.5 s default), so a box
  that is down for a day used to accumulate ~170,000 "consecutive probe
  failures" — a number that says nothing routing needs (the offline
  threshold compares against `probe_fail_strikes`, default 2) and nothing
  an operator needs (downtime length lives in the events log). The cap is
  always above `strikes`, so the offline threshold can never be masked.
  Both increment paths (probe failure, passive server-error) cap; a
  successful probe still resets to 0.
- Dashboard: the Backends table and the offline reason line show `99+`
  at the cap; the Failures column tooltip explains it.

## 0.6.3 — 2026-12-23

Result column and routing detail cleanup from live feedback —
presentation only, no routing/API/config changes.

- **Result column: one tidy chip per outcome.** `✓ OK` (green), `✕ error`
  (red), `shed`/`cancelled` (amber), `retried`/`in flight` (grey) — instead
  of loose coloured text. The prediction-miss chip now names its reference
  in its text: `▼ 12% faster than ETA` / `▲ 12% slower than ETA` (tooltip
  still carries the exact numbers).
- **The "Shadow strategies" card is gone from every routing detail.** Waypoint
  never simulates shadow strategies, so the card repeated "there is no
  comparison data to show" on every single request. Settings still lists the
  stored strategies and explains they're not simulated.

## 0.6.2 — 2026-12-23

Engine-reported occupancy: work that bypasses the gateway is now visible
to routing. Opt-in — `occupancy_interval_s` (default `0`) keeps the
pre-feature behavior exactly. The `/metrics` contract was verified
against the live fleet's Strata engines; engines that do not report
occupancy never engage the feature.

### Added

- **`occupancy_interval_s` setting** — poll cadence (per backend) for
  the engine's `/metrics` live block: `state` plus `queued`. A client
  talking straight to an engine now holds slots in routing's picture
  too. `0` (default) disables polling — the slot-blind picture stays.
- **Honest full-box detection** — the dispatch gate and the divert
  escape count `max(Waypoint in-flight, engine-reported busy)` against
  the slot count, never the sum (the engine counts shared jobs both
  ways): a box busy with direct traffic no longer reads as "ready
  now", wins the sort, and takes dispatches into its queue.
- **Residue pricing for invisible work** — slot-holding jobs nobody
  dispatched are priced with the engine's own recent job-duration
  median (rolling window of completed jobs, direct traffic included),
  or the router's default job size until the engine has evidence.
  Never 0: an unpriced queue is exactly the pile-up this fixes.
- **Re-pump on occupancy moves** — a busy-count change re-evaluates
  the queue: a drained engine releases waiters immediately, without
  waiting for an unrelated event.

### Safety

- Every degrade path lands on the pre-feature behavior: interval `0`
  never polls; an engine that does not report (stock llama.cpp answers
  `/metrics` with Prometheus text) never produces a reading; 401/junk/
  dead-box polls keep the last reading; a reading older than 3 poll
  intervals is ignored.
- `occ_busy` / `occ_state` / `occ_seen` / `occ_median_s` ride the
  backend serializer and `/_status` for the admin API and dashboard.

## 0.6.1 — 2026-12-23

Dashboard polish from first-contact feedback — presentation only, no
routing/API/config changes.

- **Hover tooltips where they add information**: the 0.5.x `data-tip`
  system returns (ported into the 0.6.0 single file) and now covers the KPI
  tiles, backend-card facts and sparkline, the events/routing/backends/
  learned-stats column headers, row timestamps and the decision-detail
  breakdown. Keyboard focus shows the same tips; stale tips are pruned on
  every rebuild.
- **The version line links to the project on GitHub**, and the credits
  footer (`waypoint · built by id0ntplaygam3s`) returns. Both keep their
  colour in every link state — no blue/purple on click or visited, no
  underline.
- **The routing speed badge states its reference**: "▼ 12% faster" carries
  a tooltip with the exact numbers ("completed in 21.9s — predicted 32.6s
  at decision time: 33% faster than predicted"), the Result column header
  explains the ▲/▼ threshold (>20% off), and the decision detail spells the
  comparison out ("Actual 21.9s vs predicted 32.6s — 33% faster than
  predicted"). The badge compares Actual run against Predicted run — never
  against another request.

## 0.6.0 — 2026-12-23

Full UI/UX overhaul of the dashboard. Presentation layer only — routing,
ETA maths, the learner, probing, the `/v1/*` API, auth/sessions, the config
schema and the listen port are untouched. Still a single HTML file: no CDN,
no external fonts, no build step, no new dependencies; charts are inline
SVG. System fonts, 14px body, dark palette; colour is always paired with a
text label or icon.

### Added

- **Five-tab dashboard** with hash-based navigation (survives reload):
  Overview and Routing are public; Backends, Learned stats and Settings sit
  behind the admin sign-in — visitors see a sign-in prompt inside the tab.
  Shared top bar on every screen: version + queue state, tabs with an
  active underline, live indicator, admin user menu (sign in / change
  password / sign out).
- **Overview** — eight KPI tiles over a 5-minute window (requests/min,
  p50 and p95 actual duration, tokens/s, actual÷ETA ratio, cache-hit rate,
  queue depth, error rate); one card per backend with a state chip, a
  reason line, a facts grid (slots, decode speed, latency, GPU temp, cold
  load, last request — util-VRAM renders an empty state, no engine reports
  it yet) and a last-hour decode sparkline; an event log (state
  transitions such as sleep/wake and offline/online, backend and settings
  changes, learned-stats resets).
- **Routing tab** — filterable decision table (backend, model, outcome,
  request-id search) with predicted vs actual run side by side (predicted
  excludes queue wait), an amber badge when the prediction was more than
  20% off, and per-row expandable panels: the ETA breakdown as a stacked
  bar, the alternatives considered, and shadow strategies (empty state
  until the router grows a shadow simulation — the field is config-only
  today). The table shows the first 8 rows of the current sort with a
  "Show all N decisions" toggle; shed rows render with their retry-after.
- **Backends admin table** — full-width list (id + name, base URL with the
  engine-reported model underneath, state chip including grey Disabled,
  active jobs, failures, slots), Edit button and a ⋯ menu whose Delete
  confirmation names the backend. Add/edit dialog: inline validation, a
  **Test connection** button (3 s probe, no state change), auto-field
  toggles with the 0.3.5 divergence warning and reset-all-to-auto, and a
  blank key field meaning "keep existing".
- **Learned stats tab** — per-backend decode/prefill speeds, cold load,
  average output tokens (plus the ETA length prediction when it differs
  from the average), cache-miss rate and sample counts with confidence
  dots; every value is tagged `seed` until learned from traffic. Danger
  zone to forget learned stats — per backend or all, behind a typed
  `DELETE` confirmation; config seeds take over immediately.
- **Settings tab** — live settings on the left (default model, reorderable
  best order with an "empty: quality scores decide" hint, shadow
  strategies, extra strategies) with an unsaved-changes badge, next to a
  read-only startup-settings panel marked "restart required" (listen
  port, client keys hidden, admin password set, queue deadline,
  stickiness TTL, probe pace, request timeout).
- **New additive, read-only server surfaces** — nothing is persisted; all
  history lives in in-memory ring buffers and every payload is redacted of
  key material. `/_view` is the logged-out feed: the KPI window (5 min),
  per-backend decode sparklines (1 h in 60 buckets), the state slice of the
  event ring (sleep/wake, offline/online, enabled/disabled) and the last
  200 decisions with their public stamps. The admin-only detail — backend
  URLs, the full event ring (config and stats events included) and the
  per-request observation ring — sits in a new `GET /admin/api/dashboard`,
  which follows the 0.5.3 `login_required` policy: open mode (default)
  serves it to anyone who can reach the page, locked mode demands a
  session. The dashboard chrome adapts the same way — open mode shows the
  admin tabs without a sign-in wall it would not enforce. New admin route
  `POST /admin/api/test-connection` (locked mode: 401 logged out, 403
  without the CSRF header); `POST /admin/api/stats/reset` and
  `DELETE /admin/api/stats/<id>` already existed on main and keep their
  existing gate. `/_status` keeps its minimal shape for liveness probes.

### Changed

- Dashboard auto-refresh (2.5 s poll) no longer moves scroll, steals
  focus, collapses expanded rows or wipes unsaved settings edits; a
  lost-connection banner marks stale data instead of blanking panels.
  Loading, empty and error states on every table; keyboard focus is
  visible; reduced-motion is respected; tables scroll in their own boxes
  and stack on phones.
- `README.md`: dashboard claims verified against the new UI, version
  badge bumped, hero screenshot replaced with a real capture.

### Tests

- `tests/test_dashboard_data.py` (12 tests): the observation ring, KPI
  window, sparklines and event ring, and `/_view` redaction; the admin
  test-connection route; the stats-reset routes are asserted in
  `test_server.py`. Suite: 294 tests.

## 0.5.3 — 2026-12-23

The admin gate becomes a policy instead of a fixed rule. The dashboard and
its `/admin` API used to demand a signed-in session for every edit — the
right default for a router exposed past the LAN, but heavy for a home-lab
gateway where the network itself is the trust boundary, and it blocked the
common "open the dashboard, tweak a backend, carry on" flow. The gate is
now a setting: open by default, password on request.

### Added

- **`login_required` setting (default `false`).** `false`: the `/admin`
  API is open — anyone who can reach the page reads AND edits without a
  session or CSRF token. `true`: the pre-existing rule (session required,
  CSRF guards mutations). Signed-in browsers keep the CSRF guarantee in
  both modes; the password panel keeps its own current-password guard;
  `/v1/*` client keys are unaffected either way. The dashboard adapts its
  chrome from the setting (the flag rides along on every feed), so an open
  deploy never shows a login wall it would not enforce.
- **`WP_LOGIN_REQUIRED` env override** for the compose surface: env wins
  over `config.json`, and a typo'd value refuses to start rather than
  guess the policy. `config.example.json`, `compose.yaml` and
  `.env.example` document the flag.

### Tests

- Config parsing (env precedence, bad-value refusal) and wire-level admin
  gating in both modes. Suite: 285 tests, green in CI on the merged
  commit.

## 0.5.2 — 2026-12-23

Follow-up hardening after 0.5.1, driven by a retry-path proof run and a
mass-abandonment analysis. Two changes: client disconnects now preempt
backend work instead of leaving it running for a dead client, and queue
sheds became visible outside the 429 response that carries them.

### Fixed

- **Zombie work under mass abandonment is gone.** Nothing in the request
  path watched the client connection while a request was queued or waiting
  for its first token: a client that vanished (hammer run killed, browser
  tab closed, network drop) left its job queued, and the job dispatched
  later and generated a full response for a dead client — under mass
  abandonment, slots filled with work nobody would read while live clients
  waited. Now every chat request runs with a disconnect watcher parked on
  the ASGI receive channel: on `http.disconnect` the in-flight request is
  cancelled immediately, the upstream response is closed (the backend sees
  the TCP close and STOPS generating), the slot is freed, and the decision
  row is stamped `cancelled` instead of showing "~running" forever. Genuine
  external cancels (server shutdown) still propagate. The streaming phase
  is unchanged (StreamingResponse's own disconnect listener already covered
  it). Sub-bug fixed on the way: Starlette's `Request.receive` is a
  property — the first watcher implementation called it at bind time,
  orphaning a coroutine whose TypeError the watcher's bare `except`
  swallowed, so the watcher had been inert. Bind, don't call.
- **Test-harness accounting (fake engine):** a disconnect during prefill
  (before the first token) used to leak the fake engine's in-flight entry
  without counting the partial request — the prefill sleep sat outside the
  generator's try/finally. The whole generation body is now inside the
  try, so a cancel anywhere is accounted. (Test-only; no gateway behaviour
  change.)

### Added

- **Shed observability.** A queue shed used to be visible only in the 429
  response body — the decision log had no shed rows and nothing counted
  them, so saturation was invisible after the fact. Every shed now also
  produces: a gateway log warning (`shed <rid> (<kind>): waited Xs, retry
  after Ys - <reason>`), a per-kind counter (`deadline` / `stall`) exposed
  via `/_status` as `shed: {total, by_kind, last_5m, last_shed_ts}`, and a
  decision-log row (`backend: null, shed: true, shed_kind, retry_after_s,
  waited_s, reason`). The dashboard renders shed rows with an amber accent
  and the shed kind; they are not expandable (no ETA breakdown exists for a
  request that was refused, not routed).

### Notes

- **Shed fairness (documented, unchanged).** Under saturation the largest
  prompts are shed first: dispatch priority is aging-adjusted ETA, so the
  biggest jobs sort last, wait longest, and hit the adaptive deadline
  first (measured: 14 of 16 sheds in a 96-request heavy run were the 24k
  class; 4k/8k had zero). This is bounded and self-correcting — aging
  guarantees eventual dispatch, sheds are retryable, and a retry-aware
  client got every request served in two waves with zero re-sheds. No
  router change; the new shed observability makes any future skew
  quantifiable from the decision log.

### Tests

- Two kill tests with raw-socket clients that die mid-request (httpx
  cannot): a client vanishing WHILE QUEUED must never have its job
  dispatched (no zombie work), and a client vanishing DURING PREFILL must
  stop generation, free the slot and stamp the decision. Both fail on the
  0.5.1 baseline — they gate the fix, not the test harness. The retryable
  shed test now also asserts the observability surface (decision row,
  counters, log line). Suite: 282 tests, clean under
  `-W error::RuntimeWarning`.

## 0.5.1 — 2026-12-23

Under sustained heavy load, the remote-only configuration (fast local
backend disabled — e.g. a gaming PC being used for gaming) dropped up to 40%
of requests: two recorded runs at 24 concurrent long-context requests
completed 71/96 and 58/96, and every single failure was a terminal 502 at
`total_s ≈ 120.0`. The drop mechanism was NOT ETA
over-commitment (median ETA calibration ran ~1.0× of actual work on both
runs; the tails — ~10–20% of s1 jobs predicted up to ~12× fast, cache hits
predicted far slow — skewed routing but killed nobody): it was the fixed
120 s queue cap. Under load the queue wait grows WITH the regime, and a
fixed cap kills exactly the jobs that waited longest — ~120 s of zombie
waiting followed by a non-retryable 502 (served jobs' waits topped out at
118.6–119.1 s, pressed right against the cap). 0.5.1 makes queue admission
adaptive and the refusal retryable, with no fleet-specific constants: the
deadline is derived from the fleet in front of Waypoint, per the product
rule that it must work on varieties of setups by reading its own
environment.

### Fixed

- **Queue waits are no longer terminal.** A waiter that crosses the
  adaptive deadline is shed RETRYABLY: the proxy answers 429 +
  `Retry-After` (OpenAI-standard `rate_limit_error`; the hint is
  drain-based — backlog depth over the observed completion rate, clamped
  to 5–120 s — and asks for the top of the range when nothing has
  finished recently). The old path was ~120 s of waiting ending in a 502
  no client could act on. A shed does not consume a proxy retry attempt:
  the job never touched a backend, so this is not a failed attempt of it.
- **The deadline is derived from the fleet, not a constant.** Deadline =
  p90 of the in-system lifetimes of completed jobs × margin (default
  1.4), re-evaluated on every wake while the job waits (a slow regime
  extends the deadline under a waiter's feet; wait-based percentiles lag
  regime changes, lifetime-based ones do not). Floor =
  `queue_max_wait_s` (120): fast fleets keep the 0.5.0 behaviour to the
  second, and cold start (nothing observed) is the floor — no shedding
  regression before anything is known. `queue_ceiling_s` (default 0 =
  off) caps growth for operators who want a hard bound. Replay of the
  recorded drop scenarios: p90 × 1.4 keeps 25/25 and 38/38 of the waiters the old cap
  killed, past the floor.
- **A stalled fleet no longer makes waiters queue behind a corpse.**
  Stall detection sheds waiters early when the fleet shows no sign of
  life: progress = latest completion or any live handle's last tick /
  first token / dispatch promise. Limit = `queue_stall_limit_s` knob or
  derived (2× p90 lifetime, never below 90 s — a healthy long prefill is
  silent but EXPECTED to be). Gated on live handles: with nothing in
  flight there is no wedge to judge, and an availability problem (every
  backend offline) is owned by the deadline alone.

### Added

- Settings knobs (auto-load from `config.json`, dashboard relabels the
  floor): `queue_deadline_margin` (1.4), `queue_ceiling_s` (0 = off),
  `queue_stall_limit_s` (0 = derive). `queue_max_wait_s` keeps its value
  and meaning as the deadline FLOOR.
- Lifetime observation gate: the deadline learns only from jobs that ran
  to completion — `outcome == "done"`, or a stream that spoke its first
  token and closed with the verdict open (it ran; the verdict is just
  unknown). Cancelled, upstream-error and pre-output-failover samples are
  censored and excluded, so a truncated distribution never teaches the
  deadline. Non-stream completions now record `outcome="done"` (they ran
  to completion too).

### Migration / rollback

- No config change required: defaults preserve 0.5.0 behaviour for fast
  fleets (floor = the old cap; the deadline only grows when observed
  lifetimes say the regime is slower). Rollback is the 0.5.0 image;
  rollback artifacts from the 0.5.0 deploy remain valid.

### Known limitations

- The deadline learns only from completions: a fleet that never completes
  anything keeps the floor (correct — there is no evidence to grow on).
- The lifetime window is rolling (64 samples): a regime change re-sizes
  the deadline after a few completions, not instantly.
- The load-test client counts 429 as a non-ok response: the
  adaptive deadline is designed to prevent sheds under heavy load,
  with 429 + Retry-After as the honest net for pathological cases only.

## 0.5.0 — 2026-12-23

ETA over-pricing on completed requests — live median 7.0× ETA/actual on
0.4.4 traffic — had three causes, all in the PRICING inputs, none in the
routing logic. This release fixes all three with evidence-gated learning;
routing, health semantics, queue/cold-load accounting, anti-starvation,
divert/failover and zombie handling are untouched.

### Fixed

- **Sticky cache credit is now learned from the engine's own telemetry
  instead of guessed.** 0.4.x priced a sticky repeat's prefill discount
  from a static 0.15 remainder (~85% reuse assumed) regardless of what
  the engine actually reported; on traffic where the prefix cache served
  almost everything, that under-credited the saving and the priced
  post-cache prefill ran ~30× the measured TTFT. The router now learns
  the uncached fraction per backend from `usage.prompt_tokens_details.cached_tokens`
  on completed requests: confirmed hit earns more credit, confirmed miss
  earns less, and **unknown earns nothing** (a request that never reported
  cache state is not counted as a hit). Credit is confidence-gated: below
  5 evidenced observations the static inference stands; above it the
  learned value shrinks toward the static inference by evidence weight
  w = n/(n+8), is floored so no discount ever exceeds 95% of prefill, and
  is dropped when older than 6 h so last week's cache behaviour cannot
  bias credit forever. Failed, cancelled and malformed requests never
  contribute evidence. The 0.4.3 watchdog invariant holds: the TTFT
  deadline still faces the FULL undiscounted prefill; the discount only
  ever shrinks the routing ETA.
- **Output-length prediction is robust to outlier tails.** 0.4.x priced
  generation at the fleet-mean of per-backend EWMA means — on live
  traffic a 2,300+ token tail against a ~770 median re-priced every short
  request on the box (priced decode ~30 s vs ~9.7 s actual). Generation
  is now priced at `out_pred`: the **median of a bounded per-backend
  window** (last 32 completions at or above the 24-token floor, reasoning
  tokens included — the same scale `decode_tps` measures), shrunk toward
  the configured default (`output_len_default`, 400) while the window is
  thin (w = n/(n+8)), and taken outright once the window is full. Cold
  start prices the configured default; the first completion no longer
  sets the prediction outright. Nothing is hardcoded to live-traffic
  values, and backends never inherit each other's lengths.
- **Tiny prefill samples no longer poison the learned prefill rate.**
  On a warm engine with a prefix-cache-served prompt, the measured
  prefill window is dominated by wake overhead — 0.4.x accepted any
  sample ≥ 32 tokens, so overhead-dominated tiny remainders dragged the
  learned rate far below the true one (live: ~292–503 tok/s learned vs
  ~900 true in the calibrated replay). The sample floor is raised to 128
  uncached-remainder tokens, and wake overhead is split-priced against
  the remainder rather than charged to the rate. Valid samples still
  overcome the cold-start prior at full strength; there is no cross-
  backend inheritance and no artificial optimism.

### Added

- **Dashboard HTML carries `Cache-Control: no-cache`** — an operator tool
  must never serve a stale view. API routes keep their existing caching
  semantics and auth; pinned by tests.
- **Observability for the new pricing inputs.** Decision records now
  carry `out_pred` (the token count generation is priced at) and
  `cache_remainder` (the fraction of sticky prefill the credit pays;
  `None` when no credit was granted) in their numeric breakdown. The
  learned-speeds table gains *ETA len ~* (window median + fill) and
  *cache hit* (evidence classification — weak / hit N% / miss N% — with
  observation count) columns; the decision hover shows the priced token
  count and the cache-credit remainder. The learner snapshot exposes
  `n_cache_obs`, `cache_hit_rate`, `cache_remainder`, `gen_len_median`,
  `n_len_window`. No secrets, no new endpoints.
- **`scripts/eta_calibration_compare.py`** — deterministic, seeded,
  version-adaptive harness that runs the real Router/Learner/pricing of
  whichever tree it lives in against known simulated ground truth, and
  renders the old-vs-new comparison table (`--merge`). Workload seeds are
  content digests (not Python's per-process-salted `hash()`), so the
  evidence is byte-reproducible across processes. Evidence for this
  release (seed 20261223, 120 jobs/workload): overall median eta/actual
  ratio 1.28× (0.4.x) → 0.994× (0.5.0); reasoning 1.251× → 0.956×,
  mixed 1.555× → 0.967× (the old code exceeds the 1.5× target on
  mixed; the new code is accurate on reasoning/mixed and mildly
  conservative on chat at 1.131×).

### Migration / rollback

- The stats database migrates atomically on first open: the cache-evidence
  fields (`n_cache_obs`, `n_cache_hits`, `cache_remainder`, `cache_obs_at`)
  and the length window (a trailing CSV text column) are appended last.
  The positional loader tolerates rows written by either version (junk or
  short windows are skipped, the ring is capped at 32), so an in-place
  upgrade needs no manual step — learned speeds survive and the new
  evidence starts accumulating from zero. No manual stats reset is ever
  required for normal operation: everything re-learns from traffic.
- **Rolling the binary back to 0.4.x after the database has migrated is
  not supported.** 0.4.x writes with a positional 18-value INSERT, which
  SQLite rejects against the 23-column table ("table stats has 23
  columns but 18 values were supplied"). The old binary would keep
  serving — its learning path catches every failure by design ("learning
  must never break serving") — but nothing would persist: learned stats
  would be lost on every restart, with a `learning failed` log line per
  request. The supported rollback is image + stats database together:
  delete the stats DB (or restore a pre-upgrade backup) when reverting;
  learning resets and re-learns from traffic, the project's standing
  recovery model.

### Known limitations

- A single per-backend length estimate cannot capture per-job variance
  within one box: a 120-token job on a backend whose traffic medians at
  ~600 tokens is still priced at ~600 (the calibrated replay shows one
  such row at ~3.8×). The median window bounds the damage; it does not
  eliminate it.
- The chat workload stays mildly conservative in the replay (median
  1.13×) — short outputs on a cold window pay the configured default,
  which over-prices until the window refills.
- The replay prices ETA arithmetic against a warm idle backend; routing
  quality under load is covered separately by `scripts/bench_router.py`.

## 0.4.5 — 2026-12-23

### Added

- **Optional per-backend GPU thermal guard.** A backend with
  `thermal_guard: true` gets its GPU temperature polled on a slow cadence
  (`settings.thermal_interval_s`, default 20 s; 0 disables polling). At or
  above `thermal_disable_c` (default 90 °C) the router holds the box out of
  dispatching; a proven cool reading at or below `thermal_resume_c`
  (default 70 °C) releases it. Off by default — nothing is read unless you
  opt a backend in.
  - **Runtime-only hold.** The guard never touches `enabled`: a manual
    disable survives a cool-down and vice versa; the dashboard keeps
    showing your intent unchanged.
  - **Temperature source.** `temp_url` when set (any JSON endpoint), else
    the engine's own `/metrics` — Strata-style `hardware.gpu_temp` JSON
    (verified on the live fleet); a stock llama.cpp's Prometheus text
    simply parses to nothing. The poll sends the backend's configured key
    as Bearer; a 401 there is "temp unknown", never a health strike.
  - **Fail-safe rules.** Unknown readings never engage a hold (a
    misconfigured source can't take boxes out of rotation); a hold releases
    only on a real cool reading, never on silence; readings outside
    −40…150 °C are treated as no reading at all; hysteresis between the
    two thresholds (and a config door rule rejecting
    resume ≥ disable) stops oscillation on a single noisy reading.
  - **Visibility.** `/_status` backends carry `temp_c` + `thermal_hold`;
    the dashboard fleet card shows the last reading and a THERMAL HOLD
    badge; the backend form grows a thermal-guard section; the admin
    backend PATCH enforces the same door rule (400, nothing applied).
  - Polling skips manually-disabled and OFFLINE backends — the prober owns
    their health; the guard owns only temperature.


## 0.4.4 — 2026-12-23

### Fixed

- **The decision table no longer reads a client abandon as a prediction
  miss.** Every streaming request that completed or died was stamped with
  its measured duration, so a client that walked away mid-generation
  showed a short "actual" beside the full-response ETA - which looks
  exactly like the router over-promising, but the generation simply never
  ran to completion. Live on 0.4.2/0.4.3: 31 of the last 48 decision rows
  were client cancels (the app on pc1 gives up on huge-context streams
  after long queue waits), so the ETA-vs-actual comparison read far worse
  than the router's real accuracy. Streams now carry a verdict: rows the
  client abandoned are marked **cancelled** (muted, with the elapsed time
  and first-token time kept as facts), rows where the engine broke the
  connection mid-stream are marked **error**, and completed streams are
  unchanged - no marker, lean log. Display-only: routing, watchdogs,
  failover and teardown are untouched, and the stamp is cosmetic - a
  failed stamp never blocks teardown.
- **Disconnect during prefill no longer leaves "~running" forever.** A
  client that cancels while the request is still in prefill (before the
  relay loop exists) freed its slot but never stamped the decision row,
  so the dashboard kept counting up a duration for a request that was
  long dead. That path now stamps the row cancelled too.

### Known limitations (0.5.x candidates)

- Unchanged from 0.4.3: cache-state-blind routing/ETA bias, and
  overhead-dominated tiny-remainder prefill samples. The ETA accuracy
  work (learned cache-hit discount for the displayed prediction) is
  scoped as 0.5.0; this release only makes the comparison honest.

## 0.4.3 — 2026-12-23

### Fixed

- **The TTFT watchdog window faces the FULL prefill — a sticky cache
  hit can no longer shrink the deadline.** 0.4.2 priced the first-token
  window on an ASSUMED prompt-cache hit: a sticky dispatch credited 85%
  of the prefill as "saved" and set the kill deadline on the remainder.
  The hit is an optimisation, not a promise - the engine may have
  evicted the prefix, the next turn may share nothing with the last
  one, and a killed partial prefill is never cached, so every assumed
  hit that missed became a false kill. Live on 0.4.2: healthy long
  prefills cut at 10-16 s windows while the real work needed tens of
  seconds, retried onto the same conversation, and the retry assumed
  the same impossible hit - a self-sustaining storm (engine-side
  correlation: every watchdog kill paired 1:1 with a Strata `cancel`
  record; the engine stops prefill ~1-2 s after the connection closes,
  so the phantom tax per kill is ~1 s, not a death spiral). A cache
  hit can only bring the first token EARLIER, never later, so the
  honest worst case - the full prefill - is the safe deadline. The
  routing ETA keeps the discount: it estimates what a hit is expected
  to save, and is never a kill threshold.

### Known limitations (0.5.x candidates)

- The router cannot see engine cache state: a sticky dispatch prices
  an assumed hit that may not exist. Now SAFE (the window is honest),
  but the ETA can stay optimistic on a miss. Cache-state-aware
  routing - consuming engine metrics at dispatch time - is the
  redesign that fixes this properly.
- Prefill samples with a tiny uncached remainder measure pipeline
  overhead, not processing (live: a cache-heavy box learned ~200
  tok/s against an engine truth of ~470). The 32-token sample floor
  does not filter these; ETAs for such boxes inflate and the aging
  divert carries the traffic. A higher floor or an overhead timeout
  is 0.5.x work.

### Tests

- Regressions: the sticky window faces the full prefill even when a
  hit is assumed, while the routing ETA keeps the discount (router);
  a healthy slow prefill on a sticky session completes on the sticky
  box with zero watchdog kills and exactly one engine request per
  chat call (proxy - verified to fail against the 0.4.2 window).

## 0.4.2 — 2026-12-23

### Fixed

- **Prefill rates measured from uncached work only.** The 0.4.1 cache
  guard skipped samples at ≥ 50% prompt-cache reuse; under cache-heavy
  agent traffic that skipped *every* completion, freezing learned rates
  at zero while the router priced TTFT windows off optimistic config
  seeds — the live cancel storm (60 watchdog kills in ~42 minutes,
  client-visible 502s, manual stats reset the only escape). Rates now
  divide uncached tokens (`prompt − cached`) by prefill time, with a
  32-token sample floor that neither contaminates the estimate nor
  consumes the first-observation slot; `cached_tokens = null` keeps the
  full-prompt behavior. The plausibility cap is unchanged.
- **Kill-streak escalation (storm-breaker).** A watchdog kill corrects
  the learned rate harder the more consecutive kills there are: the
  first is a gentle EWMA step toward the censored bound, the second (no
  completion between) pulls fully onto it. Any completed request resets
  the streak, so a healthy machine is never punished twice for one bad
  window. Idle-dispatch kills still never feed the learner (cold load
  conflates with prefill) — warm dispatches only, as before.
- **Censored seeding of unlearned estimates.** The pull-down gate
  (`prefill_tps > 0`) left kills powerless on a box that had never
  learned a rate: the router kept pricing it off the config seed, every
  retry reused the same too-short window, and only a manual reset broke
  the loop. At the escalation point the bound now seeds the estimate
  outright (`max(bound, 1.0)`) and spends the first-observation slot, so
  the next completion blends toward the measurement instead of back
  toward the falsified seed. A single kill still never seeds — weak
  evidence. Estimates now heal from traffic alone; the dashboard reset
  is a nudge, never a requirement.
- **Tokenizer-ratio window scaling.** Engines report `prompt_tokens`
  that can diverge from the chars/4 proxy by several times on agent
  traffic, pricing windows off a fiction. The router now learns an EWMA
  ratio of reported tokens to proxy estimate (range-gated to
  [0.25, 8], 32-token floor, neutral fallback) and scales predicted
  prefill windows and overrun bounds by it.

### Added

- README: a "Slow is not dead" section documenting the self-healing
  behavior — completions teach, kills correct, no manual reset needed —
  including the honest cold-start residual.

## 0.4.1 — 2026-12-22

### Fixed

- **Proportional TTFT watchdog grace.** The no-first-token overrun deadline
  now grants 30% of the predicted prefill window as slack (floor: the old
  fixed 3 s). A fixed grace is generous for a 2 s prediction and fatal for
  a 30 s one — prediction error grows with the window itself. Live fleet
  0.4.0: a healthy ~500 tok/s prefill was killed at a 28.4 s deadline
  because the learned rate ran 3x hot.
- **Censored-overrun learning.** A watchdog kill is information: the
  backend provably did not process the prompt within the window, bounding
  its true prefill speed from above. `learner.record_overrun()` folds each
  kill in as a pull-down-only EWMA step toward that bound (never seeds an
  unlearned estimate, never pulls up, floors at 1.0 tok/s). Warm dispatches
  only — an idle backend's kill conflates cold load with prefill. A poisoned
  prior can now self-correct instead of retry-storming the same backend.
- **Cache de-contamination of prefill learning.** Engines reporting
  `usage.prompt_tokens_details.cached_tokens` (Strata 0.1.79 wire shape,
  verified live) get their samples de-contaminated exactly: a sample that
  was >= 50% prompt-cache hits measured a cache lookup, not prompt
  processing, and no longer updates `prefill_tps` (live 0.4.0: a 31-of-35
  cached repeat read ~21x the true prefill rate). Unreported caches keep
  the plausibility cap as the only guard.
- **Probe-sized outputs no longer drag length means.** Output-length
  learning (`out_tokens_mean` / `gen_tokens_mean`) now ignores completions
  under 24 tokens — health probes and tiny pings — while still counting
  them in `n` / totals. The new `n_len_obs` column migrates in place
  (backfilled from `n` / 0 for never-learned rows).
- **Phantom-cold hedge in ETA pricing.** When a backend has
  `idle_unload_s > 0` and its last activity is older than that timer, the
  router now charges the cold-load wait even though its state machine still
  says loaded — the engine can unload without traffic, and Waypoint only
  learns that at the next probe. Dispatching into the gap previously
  folded the load into the prefill window and the watchdog killed every
  request.
- **Bare-path compatibility routes.** `/models` and `/chat/completions`
  (no `/v1` prefix) are served by the same handlers as their `/v1` twins,
  with identical auth. Clients configured with the bare base URL previously
  got Starlette's default 404 — the client-side "The model couldn't
  respond".

## 0.4.0 — 2026-12-22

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
- **Non-ASCII auth headers no longer 500.** `hmac.compare_digest` raises
  `TypeError` on non-ASCII `str`, so one client that mis-decodes its key
  file turned every `/v1` call into a 500 instead of a clean 401 (same bug
  class on the admin CSRF compare: 500 instead of 403). Both compares now
  operate on UTF-8 bytes with `surrogatepass`, keeping the constant-time
  semantics and failing closed. Regression:
  `test_nonascii_bearer_token_gets_clean_401`,
  `test_nonascii_csrf_header_gets_clean_403`.
- **Config values are type-checked at the door.** A hand-edited
  `config.json` (or dashboard PATCH) carrying `"slots": "4"` used to sail
  through into the router, where `max("4", 1)` raised `TypeError` and
  failed **every** chat request. Numeric strings are now coerced to
  int/float, `"true"`/`"false"`/`"1"`/`"0"` to bool, and anything
  ambiguous is rejected with a `ValueError` naming the field - on load,
  on backend POST/PATCH and on the settings PATCH alike. The door also
  rejects non-finite numbers (`inf`/`nan`/`1e400` poison ETA math -
  an Infinity seed reads as infinitely fast forever) and non-string
  container elements (`api_keys: [123]` used to 500 every authenticated
  request in the auth compare). Both admin PATCH routes are
  all-or-nothing: the whole body is validated before any key is applied,
  so a 400 can never leave memory diverged from the saved file; a
  rejected `set_manual` value no longer pins the field as manual.
  Regression: `test_numeric_strings_coerced_on_load`,
  `test_ambiguous_types_rejected_with_field_name`,
  `test_set_manual_validates_like_a_load`,
  `test_nonfinite_numbers_and_bad_elements_rejected`,
  `test_settings_patch_is_all_or_nothing`.
- **NULL columns in the stats DB load as defaults.** A hand-edited row (or
  a partially migrated file) with NULL rate columns loaded `None` floats
  that crashed every later EWMA with `TypeError`, taking each proxied
  request down with it. The load path now coerces NULL to the field
  default, and the `gen_mean` migration path is covered too. Regression:
  `test_null_db_values_load_as_defaults_and_learn`,
  `test_legacy_migration_with_null_out_mean_does_not_crash`.
- **Tiny responses no longer poison the decode-rate estimate.** Replies
  below 16 tokens finish inside the 1 ms timing floor, so their measured
  rate is pure noise: one 1-token "ok" reply read 1000 tok/s and moved a
  learned 85 tok/s estimate to 268 in a single sample, sending the router
  to the wrong box. Such samples still count (request totals, output
  lengths, cold loads) but skip the `decode_tps` EWMA
  (`MIN_DECODE_SAMPLE_TOKENS`), keyed off a per-metric observation
  counter so a skipped sample never consumes the "first observation"
  slot - the next real sample still sets the estimate outright, seed
  prior included (the counter is persisted; legacy rows are backfilled
  from their sample counts). Regression:
  `test_tiny_response_does_not_poison_decode_rate`,
  `test_tiny_sample_does_not_consume_first_decode_slot`,
  `test_decode_counter_backfill_on_legacy_db`.
- **Session maps no longer grow forever.** Admin sessions were only
  dropped on logout and stickiness entries were never evicted, so every
  vanished browser / conversation leaked one entry each. Both stores now
  lazily sweep expired entries when they grow past a threshold; TTL
  semantics are unchanged (expired entries were already ignored).
  Regression: `test_admin_sessions_swept_when_store_grows`,
  `test_session_store_sweeps_expired_entries`.
- **BOM-prefixed config files load.** A config hand-edited on Windows
  (Notepad & friends) carries a UTF-8 BOM, which `json.load` rejects -
  the whole service then refused to start on an invisible character
  (reproduced via container boot). `Config.load` now reads `utf-8-sig`,
  which handles BOM-less files identically. Regression:
  `test_bom_prefixed_config_loads`.
- **Upstream 3xx responses are relayed, not rewritten.** A `base_url`
  typo pointing at a redirecting endpoint slipped past both the 5xx
  (failover) and 4xx (pass-through) guards and returned the redirect
  page as a 200 completion - silent success. Statuses >= 300 are now
  relayed untouched with the slot released and nothing learned. New
  fake-backend lever `redirect_status`. Regression:
  `test_redirect_response_is_relayed_not_rewritten`.
- **Deleting a backend mid-request no longer 500s a served completion.**
  `DELETE /admin/api/backends/{id}` popped the backend's state while a
  chat request was still in flight; the completion's bookkeeping then
  indexed the missing state (`KeyError` escaped the handler - a fully
  served completion answered a bare 500), and the post-response learning
  pass re-created the stats row DELETE had just purged, an orphan that
  survived every restart. The note helpers and the cancelled-request
  cleanup now ignore a missing state, and the learning pass skips any
  request whose backend was deleted (or re-added) while it ran. The
  prober tolerates deletion between cycle phases the same way. New
  fake-backend lever `slow_s` for mid-flight drills. Regression:
  `test_delete_backend_midflight_still_serves`,
  `test_note_helpers_ignore_removed_backend`.
- **Engine usage reporting `Infinity` is junk, not a crash.** Python
  engines emit `json.dumps(float("inf"))` as the bare `Infinity`
  literal, which `json.loads` parses; `int(inf)` raises `OverflowError`
  - caught for `NaN` but not for Infinity - past every guard: the
  non-stream path died before bookkeeping, so the client got a 500 AND
  the in-flight slot leaked (the box looked full; follow-on requests
  502'd only after the full queue wait), while on streams the last line
  reached the client but session stickiness was silently lost. Non-finite
  counts are now dropped like junk and the token counts estimated from
  the text. New fake-backend lever `infinite_usage`. Regression:
  `test_usage_counts_rejects_nonfinite`,
  `test_infinite_usage_is_junk_not_a_crash`.
- **Dropped prefill samples no longer consume the first-observation slot.**
  Same per-metric-counter fix as the decode side above, prefill edition:
  prompt-cache noise (a tiny prompt inside the timing floor measures
  >50 000 tok/s and is dropped) still advanced the sample count, so the
  next real sample diluted against the 0 default and skipped the seed
  prior - a seeded box read 6x slower on prefill (800 vs 4800 tok/s in
  the repro) and the router avoided it. New `n_prefill_obs` counter,
  persisted with a legacy-row backfill. Regression:
  `test_tiny_prefill_sample_does_not_consume_first_slot`,
  `test_prefill_counter_backfill_on_legacy_db`.

Final-review round (independent pre-deployment audit - eight more
confirmed bugs, each reproduced before fixing):

- **A keep-alive storm can no longer hold a request past its TTFT
  deadline.** The phase-1 watchdog waited on a single `wait_for` covering
  the whole first-output window; an upstream that dribbles SSE comments /
  keep-alive lines wakes the waiter on every line, so a genuine hang
  behind a chatty keep-alive could sit past the deadline without ever
  tripping. The deadline is now re-checked before every wait, and a
  pre-output failure takes the same failover path as a timeout (the
  `_PreOutputError` teardown closes the upstream cleanly). Regression:
  `test_keepalive_storm_trips_ttft_watchdog`.
- **A junk HTTP 200 body is relayed to the client but no longer taught to
  the learner.** A 200 whose body is not a chat-completions object (HTML
  error page, proxy captive portal, binary junk) used to feed its "token
  counts" into the EWMA. Learning now requires a dict with `choices` or
  `usage`; the body itself is still relayed untouched. Regression:
  `test_junk_200_body_is_relayed_but_not_learned`.
- **The zombie reaper spares a stream that is still ticking.** The reaper
  aged in-flight handles from dispatch time only, so a legitimately long
  generation (past `request_timeout_s`) could be reaped mid-stream while
  bytes were still flowing. Handles now carry a `last_tick` updated per
  generated chunk (both before and during the relay); the reaper ages
  from the last tick and still reaps true orphans (never ticked) after
  `request_timeout_s + 60`. Regression:
  `test_reaper_spares_a_stream_that_is_still_ticking`.
- **Dispatching to a backend deleted mid-request is a clean 502, not a
  crash.** `Router.submit()` indexed the state map directly; a DELETE
  between dispatch and submit resumed the retry loop into a `KeyError`.
  `submit()` now raises `RuntimeError` when the backend vanished, which
  the existing chat() handler turns into a clean 502 exhausted-retries.
  Regression: `test_submit_after_backend_removed_raises_runtime_error`.
- **The stats schema migration is atomic.** Python's `sqlite3` autocommits
  DDL outside an explicit transaction: a crash between an `ALTER TABLE`
  and its backfill `UPDATE` left the column present-but-unbackfilled, and
  the `if column not in cols` guard then skipped the fix on every later
  open (rows kept `DEFAULT 0` instead of the backfilled value). Create +
  migrate now run inside one explicit transaction; a mid-migration crash
  leaves the legacy DB completely untouched. Regression:
  `test_migration_is_atomic_on_crash_midway`.
- **Huge integer literals are rejected at the config door.** JSON parses
  a 309+ digit integer as an exact `int`; `math.isfinite()` on it raises
  `OverflowError`, which escaped the coercion door as a raw traceback at
  startup and a bare 500 on the admin routes instead of the promised
  field-named 400. Regression:
  `test_huge_integer_literal_rejected_as_finite_violation`.
- **A `null` in the settings block means "unset", like a backend's auto
  fields.** It used to skip validation entirely and land in runtime
  consumers (`probe_interval_s=None` wedges the prober pace,
  `default_model=None` breaks alias resolution). Regression:
  `test_null_settings_field_falls_back_to_default`.
- **The config file's own structure is validated at the door.**
  `"settings": null`, `"backends": 5`, a JSON list at the top level, a
  string backend entry, or a backend entry with a required field
  (`id`/`name`/`base_url`) missing or nulled all escaped
  `Config.from_dict` as raw `AttributeError`/`TypeError` tracebacks -
  startup refused with no readable reason, admin routes a bare 500.
  Each is now a located `ValueError` ("Config.backends[0]: expected an
  object, got str"); `null` for `settings`/`backends` means "unset" and
  loads the defaults, consistent with the backend auto-field policy.
  Regression: `test_hostile_top_level_config_gets_named_value_error`.
- **An upstream that closes its SSE stream before the first token fails
  over instead of 500ing.** The `except StopAsyncIteration` handler in
  `_call` re-raised with `from e`, but the handler had no `as e` - Python
  deletes the bound name on handler exit - so every early close (empty 200
  body, engine-crash/model-unload race) raised `UnboundLocalError`: no
  failover, a bare 500, and the in-flight handle leaked in `st.active`
  until the reaper phantom-fulling the backend (~660 s). Regression:
  `test_upstream_closes_stream_before_first_token_fails_over`.
- **Malformed `base_url`s fail over instead of escaping as bare 500s.**
  `_call` phase 1 caught only some httpx errors: `httpx.InvalidURL` (bad
  port - in current httpx it inherits from neither `HTTPError` nor
  `ValueError`) and `httpx.UnsupportedProtocol` (non-http scheme) escaped
  as raw exceptions, leaking the in-flight slot until the reaper and
  degrading capacity ~11 min per request. The clause now covers
  `httpx.HTTPError` and `httpx.InvalidURL` as pre-output failover.
  Regression: `test_malformed_base_url_fails_over_not_bare_500`.
- **A cancel landing after dispatch re-pumps the queue.** Cancelling a
  submit task inside the window between dispatch and the waiter's resume
  released the slot but never re-pumped (finish() is not cancellation-safe
  there), so the next waiter stalled behind a free slot until its own
  divert timer. The handler now schedules a detached pump nudge.
  Regression: `test_cancel_after_dispatch_repumps_queue`.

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
