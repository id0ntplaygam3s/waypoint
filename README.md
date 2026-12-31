# Waypoint

**Predictive load balancer for LLM fleets - every request goes to the box
expected to finish it soonest.**

[![tests](https://github.com/id0ntplaygam3s/waypoint/actions/workflows/ci.yml/badge.svg)](https://github.com/id0ntplaygam3s/waypoint/actions/workflows/ci.yml)
[![Docker Pulls](https://img.shields.io/docker/pulls/id0ntplaygam3s/waypoint)](https://hub.docker.com/r/id0ntplaygam3s/waypoint)
![version](https://img.shields.io/github/v/release/id0ntplaygam3s/waypoint?label=version)
[![license: MIT + Commons Clause](https://img.shields.io/badge/license-MIT_+_Commons_Clause-green)](LICENSE)

![Waypoint dashboard](docs/screenshot-dashboard.png)

Naive load balancers rotate over machines and send your prompt to whichever
box is mid-cold-load or saturated. Waypoint scores every capable backend by
predicted finish time - queue wait, model load, prompt size, learned decode
speed - and dispatches to the winner. It learns those speeds from your real
traffic, fails over when a box is still loading its model, and sheds
overload with retryable `429`s instead of dying. One container, three
pinned dependencies, no GPU required on the gateway host.

## Features

- **Predictive routing** (ETA = queue + cold load + prefill + generation,
  model swaps charged as cold loads) with failover, instead of round
  robin or least-connections.
- **Learning from traffic**: per-backend EWMA decode/prefill speeds, the
  fixed per-request prefill floor and cold loads (per model where the
  engine names its resident model), persisted across restarts; config
  seeds are priors, and the dashboard's **Measure seeds** button fills
  them from a live benchmark of the engine before any traffic arrives.
- **Auto-discovery**: a backend needs only `id`, `name`, `base_url` - models,
  context window, vision, slots and idle-unload window are detected.
- **Engine awareness**: fingerprinting labels each backend's engine family
  (dashboard chip) from reports the engine already sends - zero extra
  requests; a manual pin wins. [compatibility.md](docs/compatibility.md)
  tracks what is live-verified vs documented, per engine.
- **OpenAI-compatible proxy**: `/v1/models`, `/v1/chat/completions` with
  streaming; `auto`/`fast`/`best` aliases; per-backend model rename maps.
- **Adaptive queuing**: deadline derived from observed job lifetimes; sheds
  return `429` + `Retry-After`, never a terminal 502. A request that only
  fits a rebooting backend queues behind it and dispatches when it returns
  instead of failing fast.
- **Dashboard**: public live view (KPIs, decisions, learned stats,
  per-box hardware facts: GPU temp, VRAM, CPU, RAM) plus admin
  editing of backends and live settings - every settings key has a
  typed control in the Advanced settings panel, type-checked before
  it is written; the tooltips are tunable from the same panel
  (on/off, how long a tip stays up).
- **Shadow comparison**: on every dispatch the live pick can be compared
  against naive policies (round robin, fixed priority) - an
  observational baseline rolled up on the Routing tab. It never routes
  traffic and is off by default (a debugging aid); enable it in settings.
- **Hot config reload**: edit `config.json` on disk - over ssh, the NAS
  share or the dashboard's own config editor - and the running gateway
  applies settings, backend changes and knobs within one poll interval;
  no restart. A malformed file warns once and the gateway keeps running.
- **Ops guards**: health probing with strike-based offline detection,
  optional GPU thermal guard, optional engine-reported occupancy polling,
  session stickiness.

## 60-second quick start

```bash
git clone https://github.com/id0ntplaygam3s/waypoint.git
cd waypoint
cp .env.example .env                      # engine keys, referenced by name
mkdir -p config
cp config.example.json config/config.json # backends + client API key
$EDITOR config/config.json
$EDITOR .env
docker compose up -d
```

Then point a client at `http://localhost:4010/v1` with your client key:

```bash
curl -s -H 'Authorization: Bearer YOUR_CLIENT_KEY' \
  http://localhost:4010/v1/models
curl -s -H 'Authorization: Bearer YOUR_CLIENT_KEY' -H 'Content-Type: application/json' \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "hello"}]}' \
  http://localhost:4010/v1/chat/completions
```

The dashboard lives at `http://localhost:4010/`. Full guide:
[docs/quickstart.md](docs/quickstart.md).

> **Security**: the admin API lets its caller point Waypoint at any URL.
> Since 0.8.6 the key/URL tie rule and the editor's key redaction close
> the casual paths to your engine keys - but **anyone who can reach the
> dashboard can still manipulate the fleet**, e.g. by adding a backend
> that makes the gateway send an env-var key to a server they control.
> The default mode has no login at all: keep the gateway on a private
> network, and set `WP_LOGIN_REQUIRED=true` (behind a TLS reverse proxy)
> before exposing it anywhere else. Cross-site pages are blocked from
> driving the admin API, but that does not help against someone who
> simply opens the page. Details:
> [docs/operations.md](docs/operations.md#exposure-and-login).

## Documentation

| | |
| --- | --- |
| [Overview](docs/overview.md) | What Waypoint is and is not |
| [Quickstart](docs/quickstart.md) | Five-minute Docker Compose setup |
| [Concepts](docs/concepts.md) | Routing, learning, queues - how it works |
| [Config reference](docs/config-reference.md) | Every key, default and env var |
| [Dashboard guide](docs/dashboard.md) | Reading and editing the live view |
| [API reference](docs/api.md) | Endpoints, auth, headers, errors |
| [Backends guide](docs/backends.md) | Engine contract, discovery, overrides |
| [Operations](docs/operations.md) | Deploy, backup, upgrade, monitor |
| [Troubleshooting](docs/troubleshooting.md) | Failure playbook |
| [Architecture](docs/architecture.md) | Module map, limits, benchmark, contributing |
| [Glossary](docs/glossary.md) | Jargon, defined |

## Companion apps

- **[Waypoint Pocket](https://github.com/id0ntplaygam3s/waypoint-pocket)** -
  an Android shell around the live dashboard: saved server profiles,
  automatic sign-in, pull-to-refresh - the fleet's dashboard in your
  pocket. Debug-signed APKs come from its releases page.

## Development

```bash
pip install -r requirements.txt pytest pytest-asyncio
python -m pytest -q        # ~430 tests, no real backends needed
```

House rules and the contribution flow: [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Waypoint is source-available under the [MIT License](LICENSE) plus the
[Commons Clause](https://commonsclause.com/) License Condition v1.0 (see
[LICENSE](LICENSE)): use, modify, fork and redistribute it for any purpose,
including commercial and internal business use - but you may not Sell it,
which includes charging for Waypoint or access to it, and selling a product
or service whose value derives substantially from it. Redistributions must
carry both notices.
