# Troubleshooting

Symptom-first fixes for the failures people actually hit. Each entry was
reproduced or exercised against a live gateway.

## Container crash-loops on start

Log shows:

```text
FileNotFoundError: [Errno 2] No such file or directory: '/data/config/config.json'
```

The config file is missing where the command expects it. Recreate it from
the example (`mkdir -p config && cp config.example.json config/config.json`)
and check the `volumes:`/`command:` paths in `compose.yaml` agree.

## Port already in use

`docker compose up` fails to publish 4010. Set another host port in `.env`:

```bash
WP_PORT=4011
```

The container always listens on 4010 internally; only the host side moves.

## `503 no capable backend for model=...`

No enabled, online backend serves that model (and the model is not an
alias resolving to one) - or the request fits no context window. Since
0.7.2 the message carries the per-backend reasons
(`a: context too large (est 138321 > window 131072); b: disabled`) and,
when the window is the only blocker, a hint to compact or lower
`max_tokens`. A request whose only fitting backends are OFFLINE (a reboot
in progress) queues instead of 503-ing, so a 503 means nothing fits at
all right now. Check what the fleet actually offers:

```bash
curl -s -H 'Authorization: Bearer YOUR_CLIENT_KEY' \
  http://localhost:4010/v1/models
```

Typical causes: the engine failed discovery (look at the Backends tab -
`models` empty), the model name differs upstream (use a `serves` rename
map, see [backends.md](backends.md#manual-overrides-win)), or the backend is
`disabled` or thermally held.

## First request is slow, or a backend answers "model is loading"

Expected on a cold box: Waypoint predicts the cold load, and if a
mid-dispatch `503 model is loading` arrives the request fails over to the
next candidate automatically. Persistent cold starts on the only box mean
every request eats the load time - consider keeping the engine loaded
(engine-side setting) or adding a second box.

## `429` with `Retry-After`

The adaptive queue deadline passed or the fleet went silent (see
[concepts.md](concepts.md#5-queueing-and-shedding)). Retry after the header
says. Repeated sheds mean sustained overload: add capacity, raise
`queue_max_wait_s`/`queue_ceiling_s` if waiting longer is acceptable, or
accept the shed as protection.

## Dashboard edits don't persist

Symptom: an edit applies, the API returns 500 with `OSError: [Errno 16]
Device or resource busy` in the logs, and `config/config.json` never
changes. Cause: the install mounts the config as a **single file**
(`./config.json:/data/config.json`), and the atomic save cannot rename over
a mount point - with or without `:ro`. Fix: migrate to the directory mount
(described in [operations.md](operations.md#migrating-an-older-install-single-file-config-mount))
and recreate.

## Permission denied when saving

The container (uid 10001) cannot write `config/`:

```bash
sudo chown -R 10001:10001 config/
```

## Admin login loops or mutations get 401/403

With `login_required` true, every mutating request needs **both** the
`wp_session` cookie and the `x-csrf-token` header (401 = no/ expired
session, 403 = missing or wrong CSRF token). Log out and back in; check the
cookie jar is being kept. The password hash must be the `pbkdf2$...` string
from `python -m wp.passwd`, pasted without stray whitespace.

## Backend shows offline

Probe strikes exceeded (`probe_fail_strikes`, default 2). Check: is the box
up and reachable from the gateway host (`curl http://<box>:<port>/health`)?
Is `health_url` correct if the engine exposes health somewhere else? Is a
firewall or Tailnet route blocking the gateway? The backend returns to
rotation by itself once probes succeed.

## Learned speeds look wrong

The learner uses real traffic. Seeds in the config are priors only; with a
handful of samples the EWMA still moves. For a hard floor, pin
`seed_decode_tps`/`seed_prefill_tps` - but note learned values replace
learned quantities, so pins mainly help cold fleets. The Learned stats tab
shows sample counts so you can judge how much to trust a number.

## Next steps

- How the pieces fit: [concepts.md](concepts.md)
- Routine ops: [operations.md](operations.md)
