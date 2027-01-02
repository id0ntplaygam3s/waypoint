# API reference

The HTTP surface of a running gateway. Clients talk to `/v1/*` (the `/v1`
prefix is optional - bare `/models` and `/chat/completions` are the same
handlers). Everything below was exercised against a live gateway.

## Authentication

- **Client API** (`/v1/*`, bare paths): `Authorization: Bearer <client key>`
  with a key from `settings.api_keys`. Missing or unknown key: `401`.
- **Admin API** (`/admin/*`): open when `login_required` is false; when
  true, mutations require the `wp_session` cookie from login plus the
  `x-csrf-token` header (see [dashboard.md](dashboard.md#admin-login)).
  In both modes, `POST`/`PATCH`/`DELETE` under `/admin` additionally
  reject cross-site requests: an `Origin` header naming a different
  host:port than the request's `Host` gets `403` (the scheme is ignored),
  and a request body must declare `application/json`. Requests without
  `Origin` (scripts, curl) are unaffected.

## Client API

### `GET /v1/models`

Union of the models every enabled, online backend serves, plus the aliases
`auto`, `fast` and `best`.

```bash
curl -s -H 'Authorization: Bearer YOUR_CLIENT_KEY' http://localhost:4010/v1/models
```

```json
{"object": "list", "data": [
  {"id": "your-model", "object": "model", ...},
  {"id": "auto", ...}, {"id": "fast", ...}, {"id": "best", ...}
]}
```

### `POST /v1/chat/completions`

OpenAI chat shape. `model` may be a served model or an alias:

- `auto` - full ETA routing across capable backends.
- `fast` - fastest learned decode speed among capable backends.
- `best` - first capable backend in `best_order`, else highest `quality`.

All three resolve the model name through `default_model`. With
`"stream": true` the response is server-sent events, chunk by chunk, exactly
like the engines.

```bash
curl -s -D - -o /dev/null \
  -H 'Authorization: Bearer YOUR_CLIENT_KEY' -H 'Content-Type: application/json' \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "hello"}]}' \
  http://localhost:4010/v1/chat/completions
```

Headers and statuses you can rely on:

| What | Where |
| --- | --- |
| Backend that served the request | response header `x-waypoint-backend` |
| Session stickiness | request header `x-waypoint-session` (any string; kept for `stickiness_ttl_s`) |
| No backend serves the model | `503` `{"error": {"message": "no capable backend for model=...", "type": "server_error"}}` |
| Request fits no backend's context window | `503`, same message extended with per-backend reasons (`a: context too large (est 138321 > window 131072); b: disabled`) and a compact hint when the window is the only blocker |
| Only fitting backends are offline (rebooting) | the request QUEUES behind them and dispatches when one returns; if the deadline passes first, `429` with `Retry-After` |
| Fleet saturated past the queue deadline | `429` with `Retry-After` (retryable by design) |
| Bad client key / bad body | `401` / `4xx` at the door |

Upstream timeouts are frozen at `request_timeout_s` = 600 s.

## Status and live view (public)

### `GET /_status`

Compact machine-readable health: version, per-backend state, latency, slots,
learned decode, failures, last error, GPU temperature and the hardware facts
(CPU %, RAM, VRAM), queue depth, shed counters, and — with occupancy
polling on — the per-backend occupancy fields (`occ_busy`, `occ_state`,
`occ_seen`) plus the engine-reported current-job progress (`occ_live`:
phase, queued, elapsed, rates, generated vs caps; freshness-gated like
`occ_busy`, `null` when there is no fresh evidence of work). Used by the
Docker healthcheck.

```bash
curl -s http://localhost:4010/_status
```

### `GET /_view`

The dashboard's data in one JSON object: `backend_list` (config plus
runtime facts - temperature, CPU %, RAM, VRAM, per-GPU detail when the
engine reports a per-card array), `decisions`, `events`, `kpis`, `queued`,
`settings`, `shadow` (the shadow-comparison rollup - enabled policies,
per-policy agreement counters and pick spread; empty when
`shadow_strategies` is empty), `sparks`, `stats`. Public - no keys or
secrets are included.

## Admin API

All under `/admin/api/{sub}` (the catch-all admin route). When
`login_required` is false these are open to anyone who can reach the host;
when true, every mutation needs the session cookie and `x-csrf-token`.
Every mutation (including `/admin/login` and `/admin/logout`) also passes
the cross-site gate: an `Origin` that names a different host:port than
`Host` is refused with `403 cross-site request blocked` (scheme ignored),
and a non-empty body without `Content-Type: application/json` is refused
with `403`. `GET`s and bodyless mutations are exempt from the type rule;
`/v1/*` and key handling are unaffected.

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/admin/login` | POST | `{"password": "..."}` -> `{"ok": true, "csrf": "..."}` + `wp_session` cookie |
| `/admin/logout` | POST | Invalidate the session |
| `/admin/api/backends` | GET / POST | List backends / add one |
| `/admin/api/backends/{id}` | PATCH / DELETE | Edit pins or fields / remove |
| `/admin/api/backends/{id}/benchmark` | POST / GET | Run the seed benchmark on one backend (disables it, measures raw decode/prefill speed, writes the seed fields; POST body `{"cold": true}` adds the opt-in cold-load phase - families without a verified cold-control route skip it with a reason in the status detail) / poll its status (`state` passes through `measuring_cold` while the cold phase runs) |
| `/admin/api/settings` | PATCH | Edit every settings key except the denylist (`api_keys`, `admin_password_hash` - dedicated endpoints); unknown keys refused; all-or-nothing |
| `/admin/api/settings/schema` | GET | Metadata for the dashboard Advanced panel: the settings keys it renders, with control types and each field's built-in default (the reset-to-defaults source) - never current values |
| `/admin/api/client-keys` | GET / POST | List stored keys as fingerprints / add one or more keys |
| `/admin/api/client-keys/{fp}` | DELETE | Remove the key with that fingerprint |
| `/admin/api/config` | GET / POST | Raw `config.json` text (the file itself) / validate, write and apply live |
| `/admin/api/password` | POST | Change the admin password hash |
| `/admin/api/test-connection` | POST | Validate a base URL from the dialog - reachability plus an API-key check |

Client keys are write-only: `GET` answers `{"keys": [fingerprint, ...]}`
where a fingerprint is the first 8 hex characters of the key's SHA-256,
and `POST {"keys": [...]}` stores each key (trimmed; duplicates inside the
batch and against the stored list are skipped; one invalid element refuses
the whole batch with `400`). `DELETE /admin/api/client-keys/{fp}` removes
every stored key sharing that fingerprint (`404` when none matches, `400`
on a malformed fingerprint). Removal is by fingerprint, not list position:
positions shift when a key is removed, so a stale page or a second tab
could delete the wrong key by index, while a fingerprint is stable. No
response, event or read door ever carries key plaintext; the tradeoff is
that an admin-read caller learns sha256 prefixes and could offline-crack a
WEAK key - client keys are bearer secrets, so keep them long and random.
Every mutation goes through the same atomic save path as the rest of the
admin API: config.json is rewritten, the running gateway applies it at
once (the `/v1` auth door reads the live list), and the event ring records
the fingerprints only.

Test connection takes `{"base_url": "...", "health_url"?: "...", "api_key"?: "...", "backend_id"?: "..."}`
and answers `{"ok": ..., "status_code": ..., "latency_ms": ..., "detail": ..., "auth": {...}}`.
`ok`/`status_code` describe the health probe; `auth` is an additive block
(`checked`, `ok`, `key_sent`, `stored_key_withheld`, `status_code`, `detail`)
from a follow-up GET of `{base_url}/models` with the resolved key - a typed
`api_key` wins, else the stored backend named by `backend_id` (direct key or
its `api_key_env`) - but only while the submitted `base_url` still matches
the stored backend's (normalized; see the tie rule below). If it does not,
the stored key is WITHHELD: the probe runs unauthenticated,
`auth.stored_key_withheld` is true and a top-level `note` says so, so the
UI never reports "no key required" for a URL that was never tested with a
key. `/health` stays open on keyed engines, so `auth.ok=false` (a 401/403) is the
only way to learn the key is rejected; any other non-2xx leaves
`auth.ok=null` (inconclusive), and the key itself never appears in the
response. Routing state is never touched.

### Key/URL tie rule (0.8.6)

A stored engine key was declared for one URL; edits must not carry it to a
different one. "Changed" compares `base_url` and `temp_url` (the thermal
poll sends the Bearer there too) normalized - trimmed, trailing slashes
stripped. `health_url` is exempt: it is probed keyless. When a URL changes
and the edit leaves a resolvable key in place (an unchanged `api_key`, or
an `api_key_env` that still resolves), the edit is refused with `400` and
`{"code": "key_source_confirmation_required", "backends"?: [...]}` unless
one of these holds:

- a DIFFERENT non-empty `api_key` literal, or a DIFFERENT non-empty
  `api_key_env` name, is submitted - a fresh declaration (typing the stored
  value back does not count; the dashboard form always resubmits the
  stored env name, so an unchanged name is not a declaration either);
- the key is explicitly cleared (`"api_key": ""`) or ends up unresolvable;
- the request carries `confirm_key_source` AND a valid admin session.

The confirm flag is a pseudo-field, never written to the config file:
`PATCH /admin/api/backends/{id}` takes `confirm_key_source: true`;
`POST /admin/api/config` takes `confirm_key_source: ["backend-id", ...]`
(the ids the editor's refusal listed). Without a session the flag is
IGNORED - an open-mode caller cannot move a stored key at all; the refusal
message points at signing in, typing a new key, or clearing it (for an
env-var key: sign in or edit `config.json` on disk).

Config editor (0.8.0): `GET /admin/api/config` returns
`{"config": "<raw file text>"}` - the file itself is the source of truth,
so an out-of-band edit (scp, `docker cp`, another tab) shows up on the
next read; before any first save it serialises the in-memory config.
Since 0.8.6 the view is REDACTED: every non-empty `backends[].api_key`
becomes `***REDACTED***` and `settings.api_keys` collapses to
`["***REDACTED***"]` (list positions cannot identify individual client
keys). A malformed file cannot be parsed for redaction; a best-effort
regex pass still strips canonical `"api_key": "..."` lines.
`POST` takes `{"config": "<new text>"}`, restores the redacted values from
the live config (backend keys by id, client keys as the whole stored
list) and re-validates exactly like the
file load (`Config.from_dict` - a clean `400`, never a 500, on any bad
edit), then writes the file and applies it to the running gateway - the
same path the file watcher would take on its next poll. A placeholder
that matches no saved backend (unknown id, keyless backend, a sentinel
mixed into other entries, or no stored client keys) rejects the save -
the placeholder string never reaches the file. Saves that restore
something are re-serialized as canonical JSON (`indent=2`); keyless saves
keep the operator's text verbatim. The tie rule runs per backend against
the live config before anything is applied. The answer is
`{"ok": true, "summary": "..."}`; an empty summary means nothing changed.

Add a backend:

```bash
curl -s -X POST http://localhost:4010/admin/api/backends \
  -H 'Content-Type: application/json' \
  -d '{"id": "gpu-box-3", "name": "GPU box 3",
       "base_url": "http://192.0.2.12:8080/v1", "api_key_env": "WP_KEY_BOX3"}'
```

```json
{"ok": true, "id": "gpu-box-3"}
```

The edit lands in `config/config.json` immediately (directory-mount
compose) - see [troubleshooting.md](troubleshooting.md#dashboard-edits-dont-persist)
if your gateway runs an older single-file mount.

## Next steps

- What the dashboard shows on top of these endpoints: [dashboard.md](dashboard.md)
- Backend fields you can pin: [config-reference.md](config-reference.md)
