# Dashboard guide

Open `http://localhost:4010/` (or your `WP_PORT`) after
[quickstart](quickstart.md). The dashboard is a single page with five tabs.
The live view is public by default; admin edits are open too unless you set
`WP_LOGIN_REQUIRED=true` - see [admin login](#admin-login).

Field labels, table headers and controls carry hover tooltips explaining
what they do - including the auto/pinned semantics in the backend editor
and each startup setting.

![Dashboard overview tab: KPI cards, backend cards, routing preview and recent events](screenshot-dashboard.png)

## Overview tab

Eight KPI cards over the last five minutes: requests per minute, p50 and p95
actual run time, output tokens per second, the ratio of actual to predicted
time (read "runs slower than predicted" as the ETA underestimating, below 1
as beating it), cache hit (engine-reported only), queue depth and error
rate. Below them, one card per backend: state badge (a thermal-held box
shows an amber "Held" instead of its probe state until the guard releases
it; a parked engine - Basalt's "asleep" under idle-sleep, loaded but
VRAM-free - shows an amber "Asleep" instead of "Ready": display-only
composition, freshness-gated like the busy count, so polling off or a
stale reading reads Ready), an engine-family chip next to the name (a
pinned `engine` label, the
engine's self-reported `/health` service, or a fingerprint of its reports -
see [compatibility.md](compatibility.md)), and a 3×3 grid of facts: slots
in use, learned decode speed, GPU temperature for every backend whose engine
reports one - the hottest card on multi-GPU boxes, with each card's own
reading in the tooltip - GPU utilisation (the mean across cards, per-card
readings in the tooltip), VRAM used/total, board power (summed across cards,
per-card readings in the tooltip), the PCIe link (generation ceiling and
lane width of the slowest card — the current generation idles down between
requests, so the ceiling is the stable figure; per-card detail and sampled
RX/TX in the tooltip), host RAM used/total, and last request age. A ⋯
button opens the quieter facts in a small menu: probe latency, the
configured thermal-guard temperature (a dash when no guard is set),
system-wide CPU utilisation, and learned cold-load time. An hourly
decode-speed sparkline sits below the grid. While a box is actively working
(and occupancy polling is on — `occupancy_interval_s`), the sparkline area
swaps for a live progress strip built from the engine's own current-job
report: the phase, elapsed time, generation speed, how many jobs wait
inside the engine, and a progress bar — generated tokens against the
client's `max_tokens` cap, or the prompt prefill while the prompt is read
(an animated indeterminate bar when the engine reports no cap). Basalt-shape
engines also report the job's KV-cache occupancy, shown as a second,
quieter bar: KV tokens held (prompt plus generated) against the engine's
context capacity. Idle — or a stale reading — keeps the hourly sparkline
exactly as before.

Below the cards, a routing preview: the five newest routing decisions in
the same columns as the Routing tab. Rows are clickable and open the same
decision-detail cards as the Routing tab; a **Show more** button opens the
full list there - the preview box itself never expands. After it, recent
events: state changes, config edits and sheds, collapsed to the four
newest rows with a **Show all** button that expands and collapses the list
in place.

## Routing tab

Every routing decision as a row: when, backend, time waited in queue,
predicted run, actual run, model and result chips (`OK`, `cancelled`, shed
markers, and ETA-miss chips — amber when the actual exceeded the
prediction, green when it beat it). Filter by backend, model or outcome, or
search a request id.
Use this tab to answer "why did it pick that box" after the fact.

Above the table a shadow comparison strip rolls up the naive policies: per
policy, the agreement % against what routing actually chose and where its
picks landed (the spread). It hides entirely when `shadow_strategies` is
empty.

Clicking a row opens up to three cards under the table: the decision-time
breakdown (queue wait, cold load, prefill, generation, and the actual
end-to-end run against the prediction), the alternatives - what each other
backend would have cost at that moment - and, only for decisions recorded
while the comparison was on, the shadow picks: what each enabled policy
would have chosen for that dispatch and whether it agrees with routing. A
decision with no shadow data shows no shadow card at all - there is
nothing to compare it against. The selection is shared with the overview's
routing preview and stays open while newer decisions arrive (the card is
snapshotted, so a busy ring evicting the row cannot make it vanish
mid-read). It closes only on a deliberate click: the row again, or anywhere
outside the rows, the open cards and interactive controls (tabs, buttons,
filters) - on this tab and on the overview. Switching tabs keeps the
selection alive. Shed rows open a shed card instead - and it is
kind-aware: queue sheds show the wait and the retry-after, while
`no-capable` rows show the per-backend reasons nothing could serve the
request (no retry-after: the request must change, not just be retried).

![Routing tab: decision rows with predicted vs actual run times](screenshot-decision.png)

## Backends tab

The fleet table: id, name, base URL, reported models, state, active count,
failures, enabled flag and slots. With edit rights you can add a backend
(id, name, base URL, key env name), edit pins (models, context, slots,
idle-unload window, engine family), or delete one. Edits write
straight to `config/config.json` on the host and apply immediately - no
restart. The dialog's "Test connection" button checks more than reach:
after the health probe it calls the engine's model list with the key
(typed in the dialog, or - only while the URL still matches the saved
backend's - the stored one), so a wrong key on a keyed engine shows an
amber "API key rejected" flag instead of a green "reachable" - keyed
engines answer `/health` without auth, so reach says nothing about the
key.

A stored key never rides an edit to a different URL (the key/URL tie
rule, see [api.md](api.md#keyurl-tie-rule-086)): change the base URL of a
keyed backend and the save is refused unless you type a new key, tick
**clear stored key** (a blank key field alone means keep-existing), or -
when signed in - confirm the move in the dialog that follows the refusal.
Without a login there is no confirm button: type a new key, clear it, or
edit `config.json` on disk. Test connection follows the same rule: with a
changed URL and a blank key field the stored key is withheld, the probe
runs keyless, and the result says "stored key withheld" instead of
claiming the URL needs no key.

Editing a saved backend also offers **Measure seeds**: it disables the
backend (out of routing while it measures), waits for the gateway's
in-flight requests to drain, then benchmarks the engine directly - a
discarded warm-up plus three 256-token streaming completions (median
wins) for decode speed, and two samples at each of two prompt sizes for
prompt-processing speed: a fixed ~43-token anchor and a large prompt
scaled to a quarter of the backend's context window (clamped to
4 300-32 768 tokens, since the router extrapolates the measured slope to
arbitrary job sizes). Every sample carries a fresh tag so the engines'
prefix caches can never answer it; the fastest time-to-first-chunk per
size wins - and writes the results into the seed decode / seed prefill
fields. The decode prompt asks the engine to reason: reasoning chunks
count as generation, so a thinking engine is measured at its slowest
regime - the reasoning window, the worst case real traffic hits - and
the result names the regime it measured (`thinking`, `mixed` or
`none`). The measured decode is a prior, not a ceiling: the learner
refines it toward the real traffic blend within a few requests. Failed
reps and samples are skipped; the run only errors when a whole phase
produces nothing usable. The dialog also carries a **measure cold load**
tickbox, enabled only when the backend's engine family has a verified
cold-control route (Basalt and Strata today - see
[backends.md](backends.md)); any other family shows the tickbox disabled
with the skip reason in its tooltip. With the box ticked, a cold phase runs after prefill: it
forces the engine cold through its own control route and times one
minimal request to its first token - the price a real request pays when
it arrives cold - and writes `seed_cold_load_s`. Cold means what the
engine means by it: a sleeping Basalt keeps the weights in RAM and wakes
in seconds; a Strata unload is a full engine reload. Restoring warm
afterwards is best-effort (a failed wake is logged, never errors the
run). It is an initial calibration:
learned data is ignored, and the backend's pre-bench enabled
state is restored when the run finishes - in every case, including a
kill or crash mid-run: an intent marker next to the config file records
the state before the disable, and startup recovery applies it (a
backend disabled before the benchmark stays disabled). One benchmark
runs at a time, gateway-wide; a second start while one is running is
refused with `409`. The measured values land in the dialog's inputs -
review them, then Save like any other edit.

## Learned stats tab

What the learner has observed per backend: decode and prefill tokens per
second, cold-load seconds, average output tokens, sample counts and total
requests. Seeded values from the config are priors; these are the EWMAs
that routing actually uses. Values persist across restarts in the `wp-data`
volume. When a learned metric has drifted past `seed_divergence_ratio`
times its seed, the row carries a warning tag naming the metric and the
ratio; hovering it shows both values. The tag clears once the gap closes
and re-arms for the next episode.

## Settings tab

The tab is split into five panels:

- **Live settings** - editable now, applied as soon as you Save:
  `default_model`, `best_order`, the dashboard tooltip prefs
  (`tooltips_enabled`, `tooltip_duration_s` - on by default; duration is
  how long a tip stays up, `0` = until you move away) and, under a
  **Diagnostics** subheading, `shadow_strategies`. These ride the same
  settings endpoint as the Advanced panel below - the door accepts every
  settings key except the denylist, so a key sent from anywhere else
  applies too. Shadow policies are checkboxes for the two known policies
  only, off by default (a debugging aid), with All on / All off buttons
  to set them in one click; a new policy needs code, so a
  typed name could never do anything. Each carries a tooltip (what it
  does, when to reach for it) and the live rollup sits on the Routing
  tab, not here. Whatever you store is trimmed and de-duplicated on
  every door.
- **Config settings** - read-only summary: listen port, client keys, admin
  login, queue deadline, stickiness TTL, probe pace, request timeout and
  the watch cadence below. Most of these are editable in the Advanced
  panel below (the summary itself never changes what is stored).
- **Advanced settings** - every settings key the panels above do not
  carry, grouped the way `config.json` is (Listener & access, Probing &
  discovery, Queue & routing, Learning & seeds, Hot reload): one card per
  section, each a responsive field grid that collapses to a single column
  on narrow
  screens. Typed controls: checkboxes for booleans, number boxes for
  ints/floats, comma-separated lists, a JSON box for objects. The schema
  comes from the server (`GET /admin/api/settings/schema`), derived from
  the same treatment sets that gate the save door, so the panel can never
  offer a key the endpoint rejects. Every field carries its tooltip and
  a default line under the control (the schema's dataclass default - one
  source of truth). A field you have changed shows a revert arrow that
  restores just that field; the action bar below the grid counts the
  changed fields and offers **Discard all** (every field back to what the
  gateway last reported) and **Reset to defaults** (a confirm dialog
  lists each field's current value next to its default, then fills the
  form - nothing is written until Save). Values are type-checked in the
  browser before Save; the server re-checks every key and refuses the
  whole body if one is bad - nothing half-applies. The panel keeps its
  own unsaved-changes badge, independent of the Live settings form, and
  stays in sync with the config.json editor: saving either one refreshes
  the other on the next tick, and a panel with unsaved edits is never
  clobbered by the refresh. `listen_host` and `listen_port` carry a
  restart chip: saved, but the socket only rebinds on restart.
- **Client keys** - the API keys clients present on `/v1/*`, managed per
  key and write-only: type a key and press Add (or Enter) to store it, and
  remove one with its × button. The list carries fingerprints (first 8 hex
  chars of each key's SHA-256), never key material - the server does not
  return a stored key, so none can be viewed or copied back here. Additions
  and removals apply at once and are saved to `config.json` - no Save
  button, no restart. An empty list is fail-closed: `/v1/*` rejects every
  request until a key is added.
- **config.json editor** - the raw file, behind the same admin gate as the
  rest of the tab. Edit it directly: Save parses the JSON first (a syntax
  error names the line and column), writes the file and applies it to the
  running gateway - no restart. Revert reloads the file as the gateway
  last saw it; Prettify reformats with a 2-space indent and writes nothing
  until you Save. Out-of-band edits (scp, `docker cp`, another tab) appear
  here whenever the box is not dirty. API keys show redacted
  (`***REDACTED***`): saving restores the stored keys, and a placeholder
  that matches no saved backend rejects the save - type the key, use the
  Client keys panel above, or edit `config.json` on disk instead. The tie
  rule applies here too: a keyed
  backend whose URL changed in the editor is refused until you retype its
  key or (signed in) confirm the listed moves.

### Hot reload

The running gateway re-reads `config/config.json` every
`config_watch_s` seconds (default `5.0`; `0` = off) and applies whatever
changed - settings, component knobs, backend add/edit/remove - with no
restart, for ANY edit path. A malformed file warns once per distinct
content and the gateway keeps running on the last good config; env
overrides are re-applied to the new config before the diff. The one
exception: `listen_host`/`listen_port` apply to the config, but the socket
only rebinds on restart (the log says so).

## Admin login

By default (`login_required: false`, `WP_LOGIN_REQUIRED` unset) anyone who
can reach the dashboard may edit - fine on a private network, not on an
exposed one. To require the password:

1. Hash a password from a checkout of the repo (Python 3.12+):

   ```bash
   python -m wp.passwd
   # two hidden prompts: type the password, then repeat it;
   # prints: pbkdf2$...
   ```

   (Inside the image instead of a checkout:
   `docker compose run --rm waypoint python -m wp.passwd`.)

2. Put the printed string in `config/config.json` as
   `settings.admin_password_hash` and set `login_required: true` (or
   `WP_LOGIN_REQUIRED=true` in `.env`), then recreate the container.

When login is required, the dashboard shows a password box. The browser
gets an HttpOnly `wp_session` cookie (7 days); every mutating request must
also send the `x-csrf-token` header with the token returned by login. The
API equivalents are in [api.md](api.md#admin-api).

## Persistence

Dashboard edits are saved atomically to `config/config.json`. This requires
the config **directory** mount from the default `compose.yaml`; older
single-file mounts cannot persist saves. If edits vanish or return 500, see
[troubleshooting.md](troubleshooting.md#dashboard-edits-dont-persist).

## Next steps

- The same edits over HTTP: [api.md](api.md#admin-api)
- Fleet topology and pins: [backends.md](backends.md)
- Keeping the gateway healthy: [operations.md](operations.md)
