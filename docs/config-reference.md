# Config reference

Every key Waypoint reads, its default, and where secrets belong. The file is
`config/config.json` (gitignored); environment variables carry keys and a
few overrides.

## Rules that shape the file

- **Secrets stay out of git.** Engine keys go in `.env` and are referenced
  by name (`api_key_env`), or in `api_key` in the local file only. Client
  keys live in `settings.api_keys`.
- **A backend needs only `id`, `name`, `base_url`** (plus a key if the
  engine requires one). Fields you omit are *auto*: the engine's own reports
  fill them and Waypoint remembers them in the state DB. A field you write
  is *manual* and always wins. Priority: manual > detected > default.
- **Types are checked at the door.** Numeric strings (`"slots": "4"`) and
  `"true"`/`"false"` booleans are coerced; anything else fails at load with
  an error naming the field instead of crashing mid-request later.

## `settings` keys

| Key | Type | Default | What it does |
| --- | --- | --- | --- |
| `listen_host` | string | `"0.0.0.0"` | Bind address inside the container |
| `listen_port` | int | `4010` | Port inside the container (map with `WP_PORT`) |
| `api_keys` | list | `[]` | Client keys accepted on `/v1/*`. Manage per key with the admin API (`/admin/api/client-keys`) or the dashboard Client keys panel - keys are never returned in plaintext; see [api.md](api.md) |
| `default_model` | string | `""` | What `auto`/`fast`/`best` resolve to |
| `admin_password_hash` | string | `""` | pbkdf2 hash for dashboard login (see [dashboard.md](dashboard.md#admin-login)) |
| `login_required` | bool | `false` | Require the admin password for dashboard edits |
| `probe_interval_s` | float | `0.5` | Fast `/health` pace for busy/suspect backends |
| `probe_idle_interval_s` | float | `4.0` | Slow pace for quiet healthy backends; `0` = always fast |
| `probe_timeout_s` | float | `0.8` | Per-probe timeout |
| `probe_fail_strikes` | int | `2` | Consecutive probe failures before a backend goes offline |
| `discover_interval_s` | float | `60.0` | Metadata poll cadence (`/props`, `/v1/models`); `0` disables |
| `occupancy_interval_s` | float | `0.0` | Engine `/metrics` live-block poll cadence; `0` keeps the slot-blind picture |
| `queue_max_wait_s` | float | `120.0` | Floor of the adaptive queue deadline |
| `queue_deadline_margin` | float | `1.4` | Multiplier on observed p90 job lifetime to grow the deadline |
| `queue_ceiling_s` | float | `0.0` | Hard cap on the deadline; `0` = derive freely |
| `queue_stall_limit_s` | float | `0.0` | Shed waiters after this much fleet silence; `0` = derive (2x p90, min 90 s) |
| `wake_faster_after` | int | `0` | Background wake: load a much faster backend behind the scenes (one-token request) after this many burst requests skipped it only because it was cold; `0` = off |
| `seed_divergence_ratio` | float | `3.0` | How far a learned metric (prefill rate, cold-load seconds) may drift from its config seed before the gateway warns: one event per episode plus a tag in the Learned-stats table. Bidirectional; re-arms once the gap closes. Also re-evaluated whenever a seed is written (config edit, benchmark write, hot reload), so a corrected seed clears a stale tag without waiting for new traffic. `0` = off |
| `auto_reset_on_engine_change` | bool | `true` | When discovery sees a backend's engine family change (three consecutive polls; identity resolves service-string first, shape fingerprint as fallback, manual pin ignored), reset the learned stats - they still describe the old engine - and log an event either way. Manual seed config is never touched |
| `divert_wait_s` | float | `20.0` | Backstop: a queued job behind a full best machine takes any free machine after this long |
| `divert_slop` | float | `0.25` | A free machine up to this fraction slower (total ETA) still wins a young job immediately |
| `stickiness_ttl_s` | float | `900.0` | How long an `x-waypoint-session` keeps hitting the same backend |
| `output_len_default` | int | `400` | Assumed output length until the learner observes better |
| `request_timeout_s` | float | `600.0` | Upstream request timeout (frozen at 600 s by project policy) |
| `shadow_strategies` | list | `[]` | Naive policies compared against the live pick on every dispatch (observational; never routes); off by default - a debugging aid; trimmed and de-duplicated on every save |
| `best_order` | list | `[]` | Backend ids, best quality first; used by the `best` alias |
| `thermal_interval_s` | float | `20.0` | Temperature poll cadence for every backend (display); the hold is opt-in per backend |
| `config_watch_s` | float | `5.0` | How often the RUNNING gateway re-reads `config.json` and applies what changed - settings, backend add/remove/edit, component knobs - with no restart; `0` = off (restart to apply) |
| `tooltips_enabled` | bool | `true` | Dashboard tooltips on; `false` hides every hover/focus hint. Read by the dashboard when a tip shows, so a Save applies at once |
| `tooltip_duration_s` | float | `10.0` | How long a tooltip stays up before hiding itself (the reading window for long tips); `0` = stay until the pointer/focus moves away |

## Backend keys

| Key | Type | Default | What it does |
| --- | --- | --- | --- |
| `id` | string | required | Stable identifier (dashboard, `best_order`, logs) |
| `name` | string | required | Human label shown in the dashboard |
| `base_url` | string | required | Engine OpenAI base URL, e.g. `http://192.0.2.10:8080/v1` |
| `api_key_env` | string | `""` | Env var name holding the engine key |
| `api_key` | string | `""` | Direct key value (local file only, never committed) |
| `enabled` | bool | `true` | `false` routes no traffic here (admin toggle) |
| `tools` | bool | `true` | Can serve tool/function calls |
| `vision` | bool | `false` | Auto field: can serve image inputs |
| `max_context` | int | `0` | Auto field: context window; `0` = unknown |
| `models` | list | `[]` | Auto field: model ids served here; pin to override detection |
| `serves` | object | `{}` | Client-facing name -> upstream wire id rename map |
| `slots` | int | `1` | Auto field: parallel inference slots |
| `seed_decode_tps` | float | `0.0` | Prior decode speed, replaced by learned EWMA. The dashboard's **Measure seeds** button fills this from a live measurement |
| `seed_prefill_tps` | float | `0.0` | Prior prompt-processing speed. Also filled by **Measure seeds** |
| `seed_cold_load_s` | float | `0.0` | Prior seconds to load a cold model; also the fallback prior for a model swap. The dashboard's **Measure seeds** carries an opt-in "measure cold load" tickbox that measures it on engine families with a verified cold-control route (Basalt sleep/wake, Strata unload/load); families without one skip the phase with a reason - see [backends.md](backends.md) |
| `idle_unload_s` | float | `0.0` | Auto field: engine unloads the model after this idle time; `0` = never |
| `health_url` | string | `""` | Non-waking probe URL; default derives `<base host>/health` |
| `thermal_guard` | bool | `false` | Opt-in GPU temperature guard: hold out while hot (temperature display covers every backend; this gates enforcement only) |
| `thermal_disable_c` | float | `90.0` | Hold traffic at or above this temperature |
| `thermal_resume_c` | float | `70.0` | Release traffic at or below this temperature |
| `temp_url` | string | `""` | Explicit JSON temperature endpoint; default engine `/metrics` |
| `engine` | string | `""` | Manual engine-family pin for the dashboard badge (display-only; routing never reads it). Empty = auto-fingerprint from the engine's own reports; unknown ids fall back to generic knowledge |
| `quality` | int | `0` | Higher = better quality; tie-break for the `best` alias |

`models`, `vision`, `max_context`, `slots` and `idle_unload_s` are the auto
fields. Everything else is manual-only.

The stored `api_key` / `api_key_env` are tied to the URL they were
declared for (0.8.6): edits that change `base_url` or `temp_url` must
re-declare, clear or confirm the key - see
[api.md](api.md#keyurl-tie-rule-086).

## Environment variables

| Variable | Where | What it does |
| --- | --- | --- |
| `WP_PORT` | `.env` / compose | Host port published to container 4010 (default `4010`) |
| `WP_LOGIN_REQUIRED` | `.env` / compose | Overrides `login_required`: `true/1/yes/on` or `false/0/no/off`; empty = unset |
| `WP_KEY_*` | `.env` | Any names you reference from `api_key_env` (e.g. `WP_KEY_BOX1`) |

## Worked example

The repo ships `config.example.json` with three commented backends: a
minimal auto-detected box, a box with a `serves` rename map and pinned
context, and a box that speaks no metadata API (everything pinned manually).
Start from it - see [quickstart.md](quickstart.md).

## Next steps

- Which knobs matter for routing: [concepts.md](concepts.md)
- Live-editable subset from the dashboard: [dashboard.md](dashboard.md#settings-tab) -
  every settings key except the denylist (`api_keys`, `admin_password_hash`:
  dedicated admin endpoints) is editable through `PATCH /admin/api/settings`
  and the dashboard panels; unknown keys are refused
- Fleet management: [backends.md](backends.md)
