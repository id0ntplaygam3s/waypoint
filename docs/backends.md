# Backends guide

How Waypoint learns what each GPU box can do, how to override it, and how to
keep a misbehaving box out of rotation.

Applies to v0.6.3.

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
  "serves": { "your-model": "your-model-q4_k_m" }
  ```

- Seeds (`seed_decode_tps`, `seed_prefill_tps`, `seed_cold_load_s`): priors
  for boxes that have not served traffic yet. Real traffic replaces them
  with learned EWMAs.

## Taking a box out of rotation

- `enabled: false` (or the dashboard toggle): no traffic, state shows
  `disabled`, and re-enabling never fights you (the thermal hold is a
  separate runtime-only mechanism).
- Thermal guard (opt-in): `thermal_guard: true` polls the engine temperature
  (`temp_url`, else `/metrics`) every `thermal_interval_s`; at or above
  `thermal_disable_c` (default 90) the box is held out of routing, and
  returns at or below `thermal_resume_c` (default 70). The hold never flips
  `enabled`.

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