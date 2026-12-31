# Operations

Running Waypoint in anger: what persists where, how to upgrade, back up and
monitor it, and how to move an older install onto the current layout.

## What lives where

| Thing | Location | Survives `up -d --force-recreate`? |
| --- | --- | --- |
| Config (backends, settings) | `config/config.json` on the host (directory mount) | Yes |
| Learned stats (EWMAs, discovery cache) | `wp-data` Docker volume -> `/data/waypoint.db` (SQLite) | Yes |
| Engine keys | `.env` on the host | Yes |

The image itself is stateless: `python:3.12-slim` plus three pinned packages
(starlette, uvicorn, httpx). Deleting the volume throws away learned speeds
only - the gateway comes back with seeds and re-learns.

A `bench-intent.json` may appear next to `config.json`: that is the seed
benchmark's transient interruption marker. If one exists at startup the
previous benchmark ended with the process; the gateway restores the
pre-bench backend state from it, deletes the file, and there is nothing
to back up.

Editing `config/config.json` on disk - over ssh, `docker cp`, the TrueNAS
share or the dashboard's config editor - is picked up by the RUNNING
gateway within one `config_watch_s` interval (default 5 s; `0` = off):
settings, backend add/edit/remove and component knobs apply with no
restart. A malformed file warns once and the gateway keeps running on the
last good config. Only the listen socket is startup-bound.

## Upgrading

```bash
docker compose pull
docker compose up -d
```

Recreates the container with the new image; config and learned stats are
untouched. Pin a version by editing `image:` in `compose.yaml` (for example
`id0ntplaygam3s/waypoint:v0.8.6`) instead of `:latest`.

Releases are produced by the repo's release workflow: a human version number
via `workflow_dispatch`, or pushing a `v*` tag; the workflow builds, pushes
and publishes the GitHub Release. Tags ending in `-rc` publish but do not
move `:latest`.

## Backing up

Config is a plain file; the database is one SQLite file in the volume:

```bash
# learned stats
docker run --rm -v <project>_wp-data:/data -v "$PWD":/backup alpine \
  cp /data/waypoint.db /backup/waypoint.db.bak
```

(`<project>` is the compose directory name, e.g. `waypoint_wp-data`.)
Restore by copying the file back the same way, or just let the learner
rebuild from scratch - losing it costs a few minutes of prediction quality,
not correctness.

## Monitoring

- `GET /_status` is the health endpoint (the container healthcheck uses
  it): per-backend state, latency, failures, queue depth, shed counters.
  A simple cron probe:

  ```bash
  */1 * * * * curl -fsS http://localhost:4010/_status || echo "waypoint down"
  ```

- The dashboard **Overview** tab shows the same data for humans, including
  the actual-vs-predicted ratio over the last five minutes.
- Shed events appear in recent events and in `/_status` shed counters -
  repeated sheds mean the fleet is smaller than its traffic.

## Exposure and login

Keep the gateway on a private network when `login_required` is false
(default): anyone who can reach the page can edit the fleet. Since 0.8.6
the key/URL tie rule (see [api.md](api.md#keyurl-tie-rule-086)) closes the
casual exfiltration paths - a stored key no longer rides a backend edit to
a different URL, the config editor shows keys redacted, and test
connection withholds the stored key on a changed URL. Client API keys
themselves are managed per key through a write-only surface
(`/admin/api/client-keys`, the dashboard Client keys panel): the list is
enumerable by fingerprint, but no stored key ever rides a response, so a
read-only admin caller cannot copy key material out. What remains open:
an attacker who can edit can still ADD a backend pointing at a server they
control and name any `api_key_env` - if the gateway's environment holds
that variable, the key is sent there on the next probe. Naming an env var
is treated as a deliberate declaration on purpose: there is no
`key_env_allowlist`, because an allowlist would have to be maintained per
deployment and the declaration rule already forces the act into the open
(a new name, a new backend, an explicit confirm when signed in). `health_url`
is exempt from the tie rule because the health probe never carries a key.
Still: **anyone who can reach the dashboard can manipulate your fleet, and
the editor's redaction of a malformed file is best-effort.** There is no
TLS and no rate limiting - put a reverse proxy in front before exposing
the gateway anywhere else. For anything exposed, set `WP_LOGIN_REQUIRED=true`
plus an `admin_password_hash` (see [dashboard.md](dashboard.md#admin-login)).
Client API keys still gate the `/v1/*` surface either way. Cross-site
pages cannot drive the admin API at all: mutations under `/admin` require
a same-origin `Origin` (host:port match, scheme ignored) and an
`application/json` body, so a hostile page - even one opened by an
operator on the same network - cannot delete backends or redirect fleet
traffic through the browser's trust in your dashboard. The container
runs as a non-root user (uid 10001); config, keys and the learned-stats
database live on mounts, never in the image.

## Migrating an older install (single-file config mount)

Installs created before the directory-mount compose bind a single file
(`./config.json:/data/config.json`). That layout cannot persist dashboard
saves (the atomic rename hits a mount point and fails with EBUSY). Move to
the current layout:

```bash
# on the gateway host, next to the old config
mkdir -p config
mv config.json config/config.json
# in compose.yaml:
#   volumes:  - ./config:/data/config      (replace the single-file line)
#   command:  ["python", "-m", "wp", "/data/config/config.json",
#              "--db", "/data/waypoint.db"]
docker compose up -d --force-recreate
```

Verified behavior after the move: dashboard add/edit/delete and settings
saves all land in `config/config.json` and survive restarts. Keep a backup
habit anyway - Waypoint rewrites the whole file on every save.

## File permissions

The container runs as uid 10001. If the gateway host denies dashboard saves
with a permission error:

```bash
sudo chown -R 10001:10001 config/
```

## Next steps

- Failure playbook: [troubleshooting.md](troubleshooting.md)
- Internal layout and contributing: [architecture.md](architecture.md)
