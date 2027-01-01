# Concepts

How Waypoint turns one OpenAI-shaped request into one backend dispatch, and
how it keeps getting better at predicting finish times. Read this page before
tuning anything: every setting in
[config-reference.md](config-reference.md) maps to a stage below.

## Request lifecycle

```mermaid
flowchart LR
  C[client] -->|Bearer client key| A[auth + request shape check]
  A --> R[model / alias resolution]
  R --> K[candidate filtering]
  K -->|fits nowhere, none offline| E[503 no capable backend + per-backend reasons]
  K -->|only fits are offline| Q[queue behind them; dispatch when one returns]
  K --> S{sticky session?}
  S -->|hit and fresh| D[dispatch]
  S -->|miss| P[ETA score every candidate]
  P --> D
  D -->|503 model is loading| F[add to avoid list, next candidate]
  F --> D
  D --> X[streamed response + x-waypoint-backend]
  X -.->|observed actuals| L[learner: EWMA speeds, cold loads]
  L -.-> P
```

## 1. Auth and shape

Every `/v1/*` request must carry a client API key (`Authorization: Bearer ...`
or the `api-key` header style your engine clients use); unknown keys get
`401`. Malformed chat bodies are rejected at the door with a `4xx`, never
forwarded.

## 2. Model and alias resolution

The requested model name is resolved before routing:

- A real model name is used as-is (after per-backend `serves` remapping).
- `auto`, `fast` and `best` all resolve through `default_model` (or, when
  unset and the whole fleet serves exactly one model, through that model).
- The resolved name still differs per alias at *dispatch* time: `auto` runs
  full ETA routing, `fast` picks the backend with the fastest learned decode
  speed, `best` walks your `best_order` list (falling back to the highest
  `quality` value).

A model no capable backend serves fails fast with `503`
`no capable backend for model=...` - Waypoint does not queue for a model
nobody has.

## 3. Candidate filtering

A backend is a candidate only if it is enabled, not offline, serves the
model, fits the request's context window, and matches the request's
capabilities (tools, vision). Disabled or thermally-held backends drop out
here; the thermal hold is runtime-only and never flips your `enabled` flag.

The window gate applies on every path - `auto` and the `fast`/`best` aliases
alike: on a mixed fleet a request that cannot fit the small window must
never land there. Engines that context-shift instead of erroring answer 200
with the oldest tokens silently dropped - no error anywhere - so the only
defense is not routing it there. A request fits when the prompt estimate
(chars/4, scaled by the learned `token_ratio` because structured prompts
undercount) fits the window. The client's `max_tokens` does not gate:
when prompt + cap exceed the window the engine truncates generation at
the limit (`finish_reason=length`) - the same native behaviour a cap at
the window always had. Generation with no explicit cap is likewise not
gated - the learned output prediction is a typical, not a bound - and a
backend reporting no window is never excluded. A request that fits nowhere
fails fast `503` `no capable backend for model=...` instead of queueing
until it sheds - and the 503 names each backend's blocker (with the gate's
own numbers) so the client knows what to change. One exception: if the
request fits backends that are merely OFFLINE (a reboot in progress), it
does not fail fast - it queues behind them and dispatches the moment one
returns (section 5).

## 4. ETA scoring

For each candidate Waypoint predicts how long the request would take end to
end, and picks the lowest:

- **Queue residue** - how much queued work already sits in front of this
  backend's free slots.
- **Cold prior** - if the engine has the model unloaded, the learned cold
  load time (EWMA from real wakes, seeded by `seed_cold_load_s`) is added.
  The same charge covers a **model swap**: an engine that names its
  resident model in `/health` is charged a cold load when the request
  asks for a different one - the engine must evict and reload, not answer
  warm. A cold box that answers `503 model is loading` mid-dispatch is
  put on the avoid list and the request fails over to the next candidate.
- **Prefill** - prompt work divided by the learned prefill speed
  (`seed_prefill_tps` prior) plus a learned fixed per-request floor
  (scheduling, cache lookup) that the speed is net of. The stickiness
  cache discount reduces the work term only - the floor is paid on
  every request.
- **Generation** - expected output tokens divided by the learned decode
  speed (`seed_decode_tps` prior). Expected length is each box's robust
  recent-window median of real completions (`output_len_default` until
  traffic teaches better). A session sticky to a box is priced on THAT
  box's median - it is the box that will generate the reply - with the
  fleet median across boxes as the fallback for new sessions.

Stickiness applies first: a client that sends the same
`x-waypoint-session` value (any string you choose; Waypoint never issues one)
keeps hitting the same backend for `stickiness_ttl_s` seconds, so KV-cache
warmth survives.

Every request is priced on its own, which has a consequence for cold
boxes: a much faster backend that is idle pays its cold load on every
race, so the slower warm box wins each time and the fast one stays
cold forever. `wake_faster_after` breaks that lock-in: when requests
keep going to a slower box only because a clearly faster one (warm
service time at least 25% lower) is cold, the router loads the fast
box in the background with a one-token completion after the configured
number of such misses inside the box's idle-unload window. The request
never waits for the wake; a failed wake backs off for one idle-unload
window. No timer is involved - no traffic means no loads, and idle
unloading works exactly as before. `0` (the default) disables it.

## 5. Queueing and shedding

When no candidate has a free slot, requests queue. The deadline is adaptive:
`queue_max_wait_s` is the floor, and it may grow to
`queue_deadline_margin` times the p90 of observed in-system job lifetimes,
capped by `queue_ceiling_s`. If the fleet shows no sign of life for
`queue_stall_limit_s` (derived as 2x p90, minimum 90 s, when unset), or the
deadline passes, waiters are shed with `429` + `Retry-After` - retryable by
design, never a terminal 502.

The same queue absorbs backend restarts: when the only backends a request
fits are OFFLINE, the request queues behind them rather than failing fast,
and the prober's state-change event dispatches it the moment one returns.
An offline box is a reboot in progress, not a config decision - `disabled`
does not ride. A backend that stays down past the deadline sheds its
waiters to the same retryable `429` as any other waiter.

A queued job whose best machine is full does not simply wait behind it.
Concurrent requests all price the same fast machine lowest, so without an
escape they would serialise on its single slot while slower machines idle.
Instead the router re-checks on every dispatch pass whether a machine with
a free slot right now can run the job within `divert_slop` of the full
machine's projected wait (residue + service); if so the job escapes there
immediately. `divert_wait_s` remains the backstop: a job that finds no
competitive free machine keeps its place behind the best machine until the
timer, then takes whatever is free. The slop bound keeps the escape honest
- a marginally slower machine never steals a young job.

## 6. Learning

Real completions feed the learner: observed decode and prefill speeds and
cold-load durations become per-backend EWMAs in the state database
(`wp-data` volume), surviving restarts. Cold loads are attributed per
model too, when the engine names its resident model: each model's next
wake is priced with its own learned time (the per-backend scalar stays
the blended fallback). The prober also times wakes it observes directly
(idle->loaded transitions between health probes), but only while it keeps
observing: a failed probe, a disabled backend, or a connection-level
request failure breaks the window, so an outage is never timed as one
long cold load. Prefill speed is learned net of a
fixed per-request floor: each sample is attributed by its predicted work
share - floor-dominated samples teach the floor, work-dominated samples
teach the rate, and the ambiguous middle teaches nothing rather than
contaminating either. Residuals larger than a plausible fixed cost are
contention, not floor, and are dropped. Config seeds are priors only; a
manual pin in the config still wins over detection, but *learned* speeds
replace learned quantities. The dashboard's **Learned stats** tab shows the
current picture.

Prefill rate is learned per prompt-depth bucket as well as globally:
shallow prompts and very long ones process at genuinely different
speeds on an offload box, and one blended rate prices both wrong. Each
backend keeps per-bucket rates (`<1K`, `1K-8K`, `8K-64K`, `>=64K`
uncached tokens) that shrink toward the global estimate while their
evidence is thin (8 pseudo-observations of weight), so a bucket never
prices from a single lucky sample; the floor and the router formula stay
global. A backend that only ever sees one prompt depth behaves exactly
as before.

Two guard rails keep the learned numbers honest. When a learned metric
(prefill rate, cold-load seconds) drifts past `seed_divergence_ratio`
times its config seed in either direction, the gateway logs one warning
event per episode and tags the row in the Learned-stats tab - seeds
rot silently otherwise (an engine upgrade, a config that outlived its
measurement). And when discovery sees a backend's engine family change
on three consecutive polls, the learned stats - which still describe the
old engine - are reset automatically (`auto_reset_on_engine_change`, on
by default; the event records the flip and the pre-reset values either
way). The watch resolves family in badge order minus the manual pin: the
engine's self-reported `/health` service string first, shape fingerprint
as fallback - so an in-place swap between engines that share shapes
(strata to basalt) is visible, not just a cross-family one. The pin is
display-only: editing it never wipes learned stats. Manual seed config
is never touched, and family remains display-only for routing.

## 7. Discovery and state

A background prober polls `/health` fast (`probe_interval_s`) for busy or
suspect boxes and slowly (`probe_idle_interval_s`) for quiet healthy ones.
After `probe_fail_strikes` consecutive failures a backend goes offline; it
returns when probes succeed again. A separate discovery poll
(`discover_interval_s`) reads `/props` and `/v1/models` to fill auto fields
(models, context window, vision, slots, idle-unload window) and to
fingerprint the engine family for the badge. The family-change watch
described under Learning is fed from the same poll but resolves
identity service-first (the `/health` service string outranks the shape
fingerprint), so in-place swaps between same-shape engines are visible
too (a flip on three consecutive polls resets that backend's learned
stats, never the routing).
Optional
polling of the engine `/metrics` live block (`occupancy_interval_s`) makes
traffic that bypasses the gateway visible to routing; the same poll feeds
the dashboard's per-tile progress strip from the engine's current-job
fields, gated on reading age exactly like routing's busy count.

Backend states you will see in `/_status` and the dashboard:

| State | Meaning |
| --- | --- |
| `online_loaded` | model resident, serving |
| `online_idle` | reachable, model unloaded (cold load predicted on use) |
| `offline` | probe strikes exceeded |
| `disabled` | switched off by an admin edit |

## 8. Shadow strategies

`shadow_strategies` names naive policies Waypoint compares against its own
pick on every dispatch decision - round robin and fixed priority, off by
default because it is a debugging aid: opt in with the dashboard
checkboxes or the config file. Purely observational: a shadow pick is
computed from the same candidate set the live router scored (the
decision's `alternatives`), and
the outcome is stamped on the decision row. Shadow picks never route
traffic and never mutate routing state; an empty list turns the pass off
entirely (rows then carry no shadow field at all).

What each policy does:

- **round_robin** - rotates over the candidates in config order, ignoring
  load, slots and stickiness: what a plain load balancer would do. One
  global shadow-only pointer advances once per compared decision.
- **fixed_priority** - takes the first candidate in `best_order`; when that
  order is empty or names none of the candidates it falls back to the
  highest `quality` (ties keep candidate order).

High divergence from round robin is the router earning its keep; fixed
priority agrees most when one box dominates. The dashboard's Routing tab
rolls the numbers up (per-policy agreement % and pick spread); shed and
no-capable rows carry no shadow field.

Every door (file load, dashboard form, config editor) stores the list in
canonical form - trimmed, de-duplicated, first mention wins. Only the two
known names are compared; other names are stored but never compared, so
the dashboard's checkboxes are the whole control.

## Next steps

- The knobs behind each stage: [config-reference.md](config-reference.md)
- Watching decisions live: [dashboard.md](dashboard.md)
- HTTP surface: [api.md](api.md)
