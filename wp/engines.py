"""Engine profiles: one place for engine-specific wire-shape knowledge.

Waypoint's contract with a backend is deliberately loose (docs/backends.md):
an OpenAI /v1 endpoint plus optional extras it uses WHEN PRESENT. That makes
most OpenAI-compatible engines work with zero code - but the optional extras
are exactly where engines differ: load-state keys in /health, the /props
shape, the /metrics live and hardware blocks, reasoning field names. This
knowledge used to live scattered across occupancy.py, thermal.py and
discovery.py as engine-name comments; it is consolidated here so adding an
engine is a one-entry change (docs: "Adding a new engine" in CONTRIBUTING).

Three rules keep this from becoming a graveyard of speculative adapters:

1. A profile exists only for an engine we have actually run and verified
   (the ``verified`` field says when and how). Documented-only engines get a
   row in docs/compatibility.md, NOT a profile here - an unverified parser is
   clutter that rots, not support.
2. Fingerprinting never makes extra requests. It classifies payloads the
   existing polls already fetched (/health, /props, /v1/models, /metrics).
3. Ambiguity resolves to "generic". A family is claimed only on strong
   signals, and the manual ``engine`` pin on a backend (config) always wins
   over a fingerprint - same manual > detected > default order as
   AUTO_FIELDS in config.py. A first-party self-report (``/health``
   ``service``, exact family-id match) outranks shape inference: engines
   derived from one another serve their parent's shapes (every llama.cpp
   derivative sends the same ``/props`` pair), so a shared-shape rule can
   never name a derivative - only its own service string can.
"""
from __future__ import annotations

from dataclasses import dataclass

# Gap tags: "verified" = observed on a real engine we run; "documented" =
# from the engine's official docs, never run here. Dashboard chips show the
# tag so an operator knows how much to trust the warning.
_GAP_TAGS = ("verified", "documented")


@dataclass(frozen=True)
class ColdControl:
    """How to force one engine cold and bring it back (bench cold phase).

    The endpoint knowledge lives in the profile, NEVER in user config: the
    wire shapes are engine-specific, and an operator who typos an endpoint
    would get a confusing failure instead of a clean skip. Families without
    a verified cold control carry None and the cold phase skips with a
    reason.

    Both families gate the control routes the same way (source-read
    2027-01-01): JSON content type required, no foreign Origin, and the
    backend's API key when the engine has one configured - so the bench
    always sends Content-Type: application/json plus the resolved key
    when present; no per-family auth flag needed.

    sleep_path:  POST that forces the cold state ("/sleep" frees VRAM,
                 "/unload" releases the engine entirely).
    wake_path:   POST that restores the loaded state.
    needs_model: the control body must name the model. Basalt: an empty
                 control body is a GLOBAL hold - never send one.
    note:        what "cold" honestly means for this engine - the measured
                 price differs by family (RAM-resident sleep wakes in
                 seconds; a full unload reloads from disk in tens of
                 seconds). Docs and UI quote it.
    """

    sleep_path: str
    wake_path: str
    needs_model: bool = False
    note: str = ""


@dataclass(frozen=True)
class EngineProfile:
    """What we know about one engine's wire shapes, and how sure we are.

    family:       stable id ("llamacpp", "strata", "basalt", "generic").
    label:        short display name (dashboard chip).
    verified:     "" or a date+method string, e.g. "2026-12-22 live (s1/s2)".
                  Empty means: knowledge from docs only - treat gaps and
                  shape notes as unconfirmed.
    gaps:         (tag, text) pairs - known ways this engine falls short of
                  the ideal contract. Kept SHORT and high-confidence; a gap
                  nobody acts on is noise.
    shape_notes:  the wire shapes this engine sends, i.e. the knowledge that
                  used to be scattered. Prose, for humans and for the
                  compatibility matrix; parsers stay duck-typed at their call
                  sites (field-presence differences need no name lookup).
    cold:         ColdControl or None - how to force this family cold and
                  back (bench cold phase). None = no verified control; the
                  phase skips with a reason.
    """

    family: str
    label: str
    verified: str
    gaps: tuple = ()
    shape_notes: str = ""
    cold: ColdControl | None = None


# Ordered for lookup only; fingerprint() decides, not this order.
PROFILES: dict = {p.family: p for p in (
    EngineProfile(
        family="llamacpp",
        label="llama.cpp",
        verified="2026-12-22 docs; b13595 /props verified live",
        gaps=(
            ("verified", "/health carries no load-state keys on stock builds - "
                         "cold/warm state comes from 503s and timings, not a flag"),
            ("documented", "reasoning field is reasoning_content (parser/`--jinja` "
                           "dependent); accepted by Waypoint's SSE normaliser"),
        ),
        shape_notes=(
            "/props: total_slots (int), modalities.{vision,video,audio} "
            "(bools; discovery reads vision only), "
            "default_generation_settings.n_ctx (PER-SLOT context - with "
            "--parallel N the -c is split across slots, so this is what "
            "one request actually gets). "
            "/v1/models: data[].id, data[].architecture.input_modalities "
            "('image' present = vision), data[].meta.n_ctx; legacy "
            "top-level models[] mirror. "
            "/metrics: Prometheus text (ignored for hardware). "
            "503 mid-load is normal, /health is auth-exempt and non-waking. "
            "The /props pair is SHARED by llama.cpp derivatives (Strata and "
            "Basalt serve it verbatim - probe 2026-12-25), so the props "
            "fingerprint claims the family shape only; derivatives name "
            "themselves via /health service and that wins at display time."),
    ),
    EngineProfile(
        family="strata",
        label="Strata",
        verified="2026-12-22 live (s1/s2, 0.2.28/0.2.31); cold control "
                 "2027-01-01 source-read",
        gaps=(
            ("verified", "stream sends a usage chunk even without "
                         "stream_options.include_usage (benign deviation)"),
        ),
        cold=ColdControl(
            sleep_path="/unload",
            wake_path="/load",
            note=("full engine unload - the next request blocks on load() "
                  "until the engine is up again: the true cold price (the "
                  "fleet's boxes reload in tens of seconds). Control body "
                  "is consumed, not read; no model name needed."),
        ),
        shape_notes=(
            "/metrics: engine{model,version,max_context}, "
            "live{state,queued,slots{total,active,queue_depth},tok_s}, "
            "requests[] (last ~12 completed, newest first); a running job "
            "fills phase/prompt_read/prompt_total/generated/max_tokens/"
            "elapsed_s/tok_s/prefill_tok_s_mean (occupancy.py). "
            "hardware: 0.2.x sends a per-card gpus[] array (entries carry "
            "pcie_gen_max/pcie_width/pcie_rx_mb/pcie_tx_mb, fleet probe "
            "2026-12-31), 0.1.x flat scalars (gpu_temp/gpu_util/"
            "gpu_mem_*/gpu_power + gpu_pcie_* link stats, observed "
            "2026-12-25 on 0.1.79) - thermal.py reads both; NO card "
            "name/identity in either shape. "
            "/health: status/model/loaded/service/max_context; 0.2.x adds "
            "loading + a version string; 0.1.79 adds family (the MODEL "
            "family, e.g. 'qwen4' - NOT this registry's engine family), "
            "images, image_generation. service='strata' verbatim on 0.2.x "
            "AND 0.1.79 (fleet probe 2026-12-25) - the identity signal. "
            "reasoning_content in stream deltas AND non-stream message."),
    ),
    EngineProfile(
        family="basalt",
        label="Basalt",
        verified="2026-12-25 live (progress fields, /health service)",
        # No SHAPE rule: Basalt serves the llama.cpp-family /props pair and
        # the Strata-style per-card hardware shape, so no shape rule can
        # name it. Its identity is the engine's own /health service string
        # ('basalt', live-verified 2026-12-25). The manual `engine` pin
        # still wins over both.
        gaps=(
            ("verified", "live block never sends prompt_read/prompt_total - "
                         "no prefill progress bar while 'reading the prompt' "
                         "(by design, not a bug; dashboard shows decode only)"),
            ("verified", "/metrics is API-key guarded (401 without the key)"),
        ),
        shape_notes=(
            "live block fills generated/max_tokens while decoding; its "
            "prompt_tokens is the constant job total, NOT a read counter "
            "(occupancy.py/_parse_progress). The live block also carries "
            "slot/kv blocks (idle shape verified 2026-12-25; the busy "
            "shape degrades the same way - absent or junk fields are "
            "omitted and parsers fall back to what is there). live.kv is "
            "{used_tokens, capacity_tokens}: the KV-cache tokens the "
            "current job holds (prompt + generated) against the engine's "
            "context capacity, zeroed while idle (live-verified "
            "2026-12-31; Strata's live block has no kv key at all). "
            "engine{} "
            "carries gpus = the PCI bus address (e.g. '0000:0B:00.0') - "
            "an identity without a name; hardware.gpus[] entries carry no "
            "name field either. hardware: "
            "per-card gpus[] like Strata 0.2.x (pcie_* per card, fleet "
            "probe 2026-12-31; Strata 0.1.x was flat scalars - thermal.py "
            "reads both shapes)."),
        cold=ColdControl(
            sleep_path="/sleep",
            wake_path="/wake",
            needs_model=True,
            note=("named sleep keeps the weights RAM-resident and the next "
                  "request wakes it in seconds - the cold price this "
                  "engine actually pays under its idle-sleep policy (a "
                  "full /unload would be deeper, but sleep/wake is the "
                  "state real traffic meets). The control body MUST name "
                  "the model: an empty body is a GLOBAL hold."),
        ),
    ),
    EngineProfile(
        family="generic",
        label="OpenAI-compatible",
        verified="",
        gaps=(),
        shape_notes=(
            "The fallback for everything else: all extras optional, parsers "
            "duck-typed on field presence. /v1/models data[].context_length "
            "is the generic context-window field (llama.cpp uses meta.n_ctx "
            "instead). An engine that serves OpenAI /v1 works; missing "
            "extras just mean less dashboard detail. If it deviates in a "
            "way that matters, add a profile here (verified only) or pin "
            "the backend's engine field."),
    ),
)}

GENERIC = PROFILES["generic"]


def profile(family: str) -> EngineProfile:
    """Profile for a family id; unknown ids (e.g. a manual pin to a new
    engine nobody has profiled) fall back to generic knowledge."""
    return PROFILES.get(family, GENERIC)


def known_families() -> tuple:
    """Family ids with a profile (for config help text / docs)."""
    return tuple(PROFILES)


def _is_dict(v) -> bool:
    return isinstance(v, dict)


def family_from_service(svc) -> str:
    """Map an engine's self-reported /health service string to a family id.

    Strict on purpose: exact match against known family ids only ('generic'
    excluded - nothing self-reports as the fallback). The live fleet reports
    'strata'/'basalt' verbatim (verified 2026-12-25 across four engines).
    Case variants and unknown strings are NOT guessed - they return "" and
    the shape fallback may still apply.
    """
    if not isinstance(svc, str):
        return ""
    fam = svc.strip()
    return fam if fam in PROFILES and fam != "generic" else ""


def fingerprint(props=None, models=None, health=None) -> str:
    """Classify engine payloads already fetched by existing polls.

    Returns a family id, or "" when nothing matches (generic). Ordered
    strongest signal first - a wrong badge is worse than no badge, and the
    manual engine pin overrides everything anyway:

    1. health.service: the engine's own first-party identity, exact
       family-id match (family_from_service). Verified verbatim on the live
       fleet 2026-12-25 ('strata', 'basalt'). Outranks every shape rule
       because derivatives of one engine serve the parent's shapes, so
       shape alone can never name a derivative.
    2. llamacpp /props pair: total_slots (int >= 1) AND a
       default_generation_settings dict (verified b13595 shape). This
       claims the llama.cpp FAMILY shape - Strata/Basalt serve it too -
       so it is a fallback for engines that do not self-report; display
       resolution prefers the service string when present.

    basalt/strata have no SHAPE rule on purpose: their identifying signal
    is the service string, not a shape. (The old Strata /metrics rule -
    live.slots + tok_s + engine - was removed in 0.7.1: it misfires on
    Basalt's identically-shaped live block and misses Strata 0.1.79,
    which sends no live.slots at all.)
    """
    if _is_dict(health):
        fam = family_from_service(health.get("service"))
        if fam:
            return fam
    if _is_dict(props):
        ts = props.get("total_slots")
        if (isinstance(ts, int) and not isinstance(ts, bool) and ts >= 1
                and _is_dict(props.get("default_generation_settings"))):
            return "llamacpp"
    # models is accepted for caller symmetry but carries no identifying
    # signal today (/v1/models data[].id names the model, not the engine).
    del models
    return ""


def family_for(pin: str = "", **payloads) -> str:
    """The family to display/use for one backend.

    pin: the backend's manual `engine` config value. Non-empty pin wins
    verbatim (operators may name engines we have no profile for; profile()
    then serves generic knowledge). Empty pin -> fingerprint from whatever
    payloads the caller has on hand.
    """
    pin = (pin or "").strip()
    if pin:
        return pin
    return fingerprint(**payloads)


def resolved_family(backend, observed=None, detected=None) -> str:
    """The family for one backend, in display order: manual engine pin
    wins; then the engine's own /health service string (first-party
    identity, exact family-id match, captured by the prober into the
    observed dict); then the fingerprint discovery stored in detected.
    Shared by the dashboard badge and the bench cold phase so the two
    never drift. Display/measurement-only - routing never reads it."""
    fam = (getattr(backend, "engine", "") or "").strip()
    if not fam:
        fam = family_from_service((observed or {}).get("service", ""))
    if not fam:
        fam = (detected or {}).get("family", "")
    return fam


def gaps_for(family: str) -> tuple:
    """(tag, text) gaps for a family; unknown families have none listed."""
    return profile(family).gaps