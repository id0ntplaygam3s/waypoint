# Engine compatibility matrix

Waypoint's backend contract is deliberately loose (see
[backends.md](backends.md)): an OpenAI-compatible `/v1` endpoint plus
optional extras it uses **when present**. Any engine meeting those two
requirements works through the generic path with zero code - the extras
only add dashboard detail. This page records **which engines have actually
been verified, how, and when**, so you know how far to trust each row.

Verification tags used below:

- **live** - verified against a running engine (date, version and what was
  checked are stated).
- **docs** - from the engine's official documentation, never run here
  (source and as-of date stated). Docs rows can be wrong in the details;
  the generic path is the safety net.
- **mock** - protocol-level tests in this repo only (`tests/`).

## The two requirements

1. **An OpenAI-compatible `/v1` endpoint** - chat completions, streaming,
   standard `choices`/`usage`/`[DONE]` shapes. Deviations in extra fields
   are tolerated (unknown fields pass through; the normaliser accepts both
   `reasoning_content` and `reasoning`).
2. **A non-waking health probe.** Default: `GET /health` on the backend's
   host root, JSON body, all fields optional (see
   [backends.md](backends.md#what-engines-must-provide)). Engines without a
   `/health` route need `health_url` pointed somewhere that answers 200
   JSON - a 404 there counts as a failed probe and takes the box offline
   after the strike count.

## Matrix

| Engine | Chat + usage | Stream + `[DONE]` | Reasoning field | Tools | Health probe | Status |
| --- | --- | --- | --- | --- | --- | --- |
| **Strata** | live: full OpenAI usage + reasoning split; extra `timings` object passes through | live: `[DONE]`; usage chunk sent **even without** `stream_options.include_usage` (benign deviation) | live: `reasoning_content` in stream deltas and non-stream message | live: standard shape, stream + non-stream | live: `loaded`/`loading`/`max_context` reported; `service='strata'` identity signal (0.2.x + 0.1.79) | **live** 2026-12-22 (0.2.28/0.2.31); metrics/health shapes re-checked 2026-12-25 (0.1.79) |
| **llama.cpp** (`llama-server`) | docs: OpenAI-compatible; non-stream without `usage` falls back to the estimator | docs: `[DONE]`, usage chunk with `include_usage` | docs: `reasoning_content` deltas (reasoning-parser / `--jinja` template dependent) | docs: tool use for most models; torn parallel calls reassemble client-side (mock-verified) | live: no load-state keys on stock builds; 503 mid-load is normal; `/health` auth-exempt and non-waking | **docs + mock**; `/props` shape **live** (b13595, 2026-12-22) |
| **Ollama** (`/v1` shim) | live: usage always present; no reasoning split in usage (field names carry it) | live: `[DONE]`; usage chunk only with `stream_options.include_usage` | live: **`reasoning`** in stream deltas and non-stream message (both names accepted by Waypoint) | live: `finish_reason: tool_calls`, standard `tool_calls[]` shape, stream + non-stream | **no `/health` route** (404) - set `health_url` (e.g. `/api/version`, JSON + non-waking); idle-unload default ~5 min, so pin `idle_unload_s` for cold-load awareness | **live** 2026-12-25 (v0.40.26, qwen3:0.6b, CPU) |
| **Basalt** | not separately verified | not separately verified | - | - | live: `/metrics` API-key guarded (401 without key); `/health` `service='basalt'` identity signal | **live** 2026-12-25 for `/metrics` progress + hardware shapes (0.9.0); no shape rule (shares the family's shapes) - service string or pin |
| **vLLM** | docs: usage present | docs: `[DONE]`; usage chunk with `include_usage` | docs: `delta.reasoning` | docs: needs `--enable-auto-tool-choice --tool-call-parser`; known upstream quirks in streamed argument chunks (vllm issues #14951, #9053) - Waypoint relays deltas untouched | not documented | **docs** (docs.vllm.ai, as of 2026-12-22) |
| **SGLang** | docs: usage present | docs: `[DONE]`; usage chunk with `include_usage` | docs: `delta.reasoning_content` with `--reasoning-parser` | docs: supported | not documented | **docs** (SGLang OpenAI-API docs, as of 2026-12-22) |
| **LM Studio** | docs: usage present | docs: recent builds stream usage | docs/community: interleaved `delta.reasoning` observed | docs: supported; streamed argument tokens incremental | not documented | **docs** (community reports, medium confidence, as of 2026-12-22) |
| **TGI** | docs: OpenAI-compatible `/v1/chat/completions` (model id `tgi`) | docs: SSE streaming | not documented | docs: tools supported on `/v1/chat/completions` since 1.4.3 (grammar-backed) | not documented | **docs** (Hugging Face TGI docs, as of 2026-12-25) |
| **LocalAI** | docs: full `/v1/*` surface (chat, completions, embeddings, ...) | docs: SSE via `"stream": true` | not documented | docs: OpenAI `tools` field | docs: `/readyz` answers 200 when ready (non-OpenAI path; point `health_url` at it) | **docs** (localai.io, as of 2026-12-25) |
| **ik_llama.cpp** | docs: same `llama-server` API as llama.cpp | docs: same as llama.cpp | docs: same as llama.cpp | docs: same as llama.cpp | same as llama.cpp | **docs** (repo README, as of 2026-12-25); fork diverged from upstream since 2024-08 |
| **anything else** | the generic path: all extras optional, parsers duck-typed on field presence | - | - | - | pin state fields or set `health_url`; missing extras just mean less dashboard detail | **mock** (protocol tests) - verify like the rows above |

Reading the table: "live" means someone ran that engine and observed the
shape; it does not promise the engine stays that way across versions -
Strata's own `/metrics` hardware block changed shape between 0.1.x and
0.2.x, which is exactly why the registry
([`wp/engines.py`](../wp/engines.py)) version-qualifies its notes.

## Verification log

| Date | Engine | Version | Method | What was checked |
| --- | --- | --- | --- | --- |
| 2026-12-22 | Strata (2 engines) | 0.2.28 / 0.2.31 | live probes, small sequential requests | full wire matrix: usage shapes, reasoning on/off, tools stream + non-stream, vision data-URL, `[DONE]`, usage-chunk behaviour |
| 2026-12-22 | llama.cpp | b13595 | live read-only probes | `/props` shape (slots, per-slot `n_ctx`, modalities); completions path stayed docs + mock (GPU contention, see investigation notes) |
| 2026-12-25 | Ollama | v0.40.26 (qwen3:0.6b, CPU) | live probes | usage presence, `reasoning` field name (both modes), `[DONE]`, `include_usage` behaviour, tool calls stream + non-stream, error envelope, missing `/health` |
| 2026-12-25 | Basalt | 0.9.0 | live read-only probes | `/metrics` live-block progress fields, slot/kv idle shape, hardware `gpus[]` shape, API-key guard |
| 2026-12-25 | Strata | 0.1.79 | live read-only probes | `/metrics` flat-scalar hardware shape, `/health` key drift (`family` = model family, `service`, `images`) |
| 2026-12-25 | Strata + Basalt (fleet) | 0.1.79 / 0.9.0 | live read-only probes | `/health` `service` verbatim on four engines ('strata' x3, 'basalt' x1); the `/props` pair is shared by every llama.cpp derivative; Strata 0.1.79 `/metrics` live carries no `slots` - drove the 0.7.1 fingerprint rework (service string becomes the identity signal) |

## Verifying a new engine yourself

Point the cells above at your instance - each check is one curl:

1. **Non-stream:** `POST /v1/chat/completions` with a short prompt; check
   `usage` presence and where reasoning lands (`message.reasoning_content`
   vs `message.reasoning`).
2. **Stream:** add `"stream": true`; watch for `data: [DONE]`, the delta
   field names, and whether a usage chunk arrives with and without
   `"stream_options": {"include_usage": true}`.
3. **Tools:** send one function definition and a prompt that should call
   it; check `finish_reason: tool_calls` and the `tool_calls[]` shape (give
   thinking models enough `max_tokens` to finish reasoning first).
4. **Health:** `GET /health` (or your chosen `health_url`) must answer 200
   JSON without waking/loading a model.
5. **Errors:** request an unknown model; note the error envelope.

Anything that deviates in a way that matters: pin the backend's `engine`
field for the badge, and if you run the engine for real, add a verified
profile - the procedure is in [CONTRIBUTING](../CONTRIBUTING.md).

## Next steps

- Backend contract and auto fields: [backends.md](backends.md)
- Engine registry and fingerprint rules: [`wp/engines.py`](../wp/engines.py)
- Adding boxes to the fleet: [backends.md](backends.md#adding-boxes)