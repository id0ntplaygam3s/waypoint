# Overview

Waypoint is a load balancer and gateway for a fleet of OpenAI-compatible LLM
engines. Point it at two or more GPU boxes, point your client at Waypoint, and
it picks the backend most likely to finish your request soonest - accounting
for queue wait, model cold loads, prompt size and each box's learned decode
speed - instead of round-robining blindly.

Applies to v0.6.5.

## What it does

- **Predictive routing.** Every request is scored against every capable
  backend with a predicted end-to-end time (queue residue + cold load +
  prefill + generation). The lowest prediction wins; ties and failures fall
  over to the next candidate. See [concepts.md](concepts.md).
- **Learning from traffic.** Real request timings feed a per-backend EWMA of
  decode and prefill speeds and cold-load times, stored in a state database
  and surviving restarts. Seeded values in the config are only priors.
- **Auto-discovery.** A backend needs only `id`, `name` and `base_url`.
  Waypoint polls the engine for its model list, context window, vision
  support, parallel slots and idle-unload window, and remembers them.
- **OpenAI-compatible proxy.** `/v1/models` and `/v1/chat/completions` (with
  streaming) pass through to the chosen engine. Client-facing model names can
  be remapped per backend. Aliases `auto`, `fast` and `best` resolve through
  your default model.
- **Fair queuing under load.** When every backend is busy, requests queue
  with an adaptive deadline; if the fleet goes silent or the deadline passes,
  waiters get a retryable `429` with `Retry-After`, never a terminal 502.
- **Dashboard.** A public live view (KPIs, backend cards, routing decisions,
  learned stats) plus admin editing of backends and some live settings.
- **Ops guards.** Health probing with strike-based offline detection,
  failover when an engine answers "model is loading", optional GPU thermal
  guard, optional engine-reported occupancy polling, session stickiness.

## What it is not

- Not an inference engine: it does not run models, it routes to engines that
  speak the OpenAI HTTP API (llama.cpp-style servers, vLLM, etc.).
- Not a scheduler for mixed hardware pools beyond what you configure:
  capability matching is by model list, tools, vision and quality order you
  set.
- Not multi-tenant: one config file, one fleet, client API keys are a flat
  list.

## Shape of a deployment

One container (or one `python -m wp` process) on a host that can reach every
GPU box:

```text
your client  ->  Waypoint :4010  ->  gpu-box-1 :8080  (engine, OpenAI API)
                                  ->  gpu-box-2 :8080
```

Config lives in a `config/` directory on the host, learned stats in a named
Docker volume, secrets in environment variables. The full layout is in
[quickstart.md](quickstart.md); the module map is in
[architecture.md](architecture.md).

## Next steps

- Get a gateway running: [quickstart.md](quickstart.md)
- Understand how a request is scored: [concepts.md](concepts.md)
- See the running system: [dashboard.md](dashboard.md)
