# Quickstart

Get a Waypoint gateway running in front of two engines with Docker Compose,
send one request through it, and open the dashboard. Total time: about five
minutes.

Applies to v0.6.4.

## Before you start

- Docker with the Compose plugin on the gateway host.
- One or two OpenAI-compatible engines reachable from that host (for example
  llama.cpp servers). Each engine needs an API key if it requires one.
- Nothing else. No Python, no pip packages on the host.

## 1. Get the repo and create local files

```bash
git clone https://github.com/id0ntplaygam3s/waypoint.git
cd waypoint
cp .env.example .env
mkdir -p config
cp config.example.json config/config.json
```

The config lives in `config/config.json` (a directory mount, not a
single-file bind mount - see [troubleshooting.md](troubleshooting.md#dashboard-edits-dont-persist)).
`.env` and `config/config.json` are gitignored; keep real keys out of git.

## 2. Point it at your engines

Edit `config/config.json`. The minimal backend entry is `id`, `name` and
`base_url`; everything else is auto-detected:

```json
{
  "settings": {
    "api_keys": ["YOUR_CLIENT_KEY"],
    "default_model": "your-model"
  },
  "backends": [
    { "id": "gpu-box-1", "name": "GPU box 1",
      "base_url": "http://192.0.2.10:8080/v1", "api_key_env": "WP_KEY_BOX1" },
    { "id": "gpu-box-2", "name": "GPU box 2",
      "base_url": "http://192.0.2.11:8080/v1", "api_key_env": "WP_KEY_BOX2" }
  ]
}
```

Then put the engine keys in `.env` (referenced by name above):

```bash
WP_KEY_BOX1=<engine key 1>
WP_KEY_BOX2=<engine key 2>
```

Replace `YOUR_CLIENT_KEY` with a key your own clients will send, and
`default_model` with the model name your engines serve. If the whole fleet
serves exactly one model you may leave `default_model` empty.

## 3. Start

```bash
docker compose up -d
```

First boot detects backends automatically. The learned-stats database lands
in the `wp-data` volume and survives restarts.

## 4. Verify

```bash
curl -s http://localhost:4010/_status
```

Expect one entry per backend with a state such as `online_loaded` or
`online_idle`, a probed latency and the model it reports:

```json
{"ok": true, "version": "0.6.4", "backends": {
  "gpu-box-1": {"state": "online_idle", "latency_ms": 6.2, "slots": 2, ...},
  "gpu-box-2": {"state": "online_loaded", "latency_ms": 3.1, "slots": 1, ...}
}, "queued": 0, ...}
```

List the models clients may ask for (union of the fleet plus the aliases):

```bash
curl -s -H 'Authorization: Bearer YOUR_CLIENT_KEY' \
  http://localhost:4010/v1/models
```

Send a real request. `auto` lets the router pick the backend:

```bash
curl -s -D - -o /dev/null \
  -H 'Authorization: Bearer YOUR_CLIENT_KEY' -H 'Content-Type: application/json' \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "hello"}]}' \
  http://localhost:4010/v1/chat/completions
```

The response carries `x-waypoint-backend: gpu-box-1` (or whichever box won
the routing decision). A missing or wrong client key gets `401` with no
engine contact.

## 5. Open the dashboard

Browse to `http://localhost:4010/`. The live view is public; with the
default settings anyone who can reach the page may also edit backends and
some settings from the **Settings** tab. To require a password, set
`WP_LOGIN_REQUIRED=true` in `.env` and an `admin_password_hash` in the
config (see [dashboard.md](dashboard.md#admin-login)).

## File permissions note

The container runs as uid 10001. If the gateway host refuses dashboard saves
with a permission error, make the config directory writable by that uid:

```bash
sudo chown -R 10001:10001 config/
```

## Next steps

- How the routing decision is made: [concepts.md](concepts.md)
- Full key-by-key config docs: [config-reference.md](config-reference.md)
- Adding more boxes, pins and overrides: [backends.md](backends.md)
