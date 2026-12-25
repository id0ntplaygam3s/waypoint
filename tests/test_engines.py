"""Engine profiles (wp/engines.py): fingerprint strictness, pin precedence,
profile/gap lookup. Payload fixtures are the VERIFIED wire shapes: llama.cpp
b13595 /props (test_discovery.py) and the Strata /metrics shape the fake
backend mimics (tests/fake_backend.py).
"""
from wp.engines import (GENERIC, PROFILES, family_for, fingerprint, gaps_for,
                        known_families, profile)


# ---------- fixtures: verified shapes ----------

LLAMACPP_PROPS = {"total_slots": 4,
                  "modalities": {"vision": True},
                  "default_generation_settings": {"n_ctx": 8192}}

STRATA_METRICS = {
    "engine": {"model": "test-model", "version": "0.2.31-cuda12",
               "max_context": 32768},
    "live": {"state": "generating", "queued": 0,
             "slots": {"total": 1, "active": 1, "queue_depth": 0},
             "tok_s": 42.0,
             "phase": "generating", "generated": 120, "max_tokens": 512,
             "prompt_read": 300, "prompt_total": 1200},
    "hardware": {"gpus": [{"index": 0, "temp": 55, "util": 80}]},
}


# ---------- fingerprint: claims a family only on strong signals ----------

def test_fingerprint_llamacpp_props():
    assert fingerprint(props=LLAMACPP_PROPS) == "llamacpp"


def test_fingerprint_llamacpp_single_signal_is_not_enough():
    # total_slots alone (or settings alone) proves nothing - another engine
    # could grow either key; the pair is the verified b13595 shape.
    assert fingerprint(props={"total_slots": 4}) == ""
    assert fingerprint(props={"default_generation_settings": {"n_ctx": 1}}) == ""
    # bool total_slots is not a slot count
    assert fingerprint(props={"total_slots": True,
                              "default_generation_settings": {}}) == ""


def test_fingerprint_strata_metrics():
    assert fingerprint(metrics=STRATA_METRICS) == "strata"


def test_fingerprint_strata_needs_the_whole_shape():
    # live.slots without tok_s and no engine block: not the Strata shape
    assert fingerprint(metrics={"live": {"slots": {"total": 1}}}) == ""
    # full live block but no engine dict
    m = dict(STRATA_METRICS)
    m.pop("engine")
    assert fingerprint(metrics=m) == ""
    # engine + tok_s but live without slots
    m = dict(STRATA_METRICS)
    m["live"] = {"tok_s": 1.0}
    assert fingerprint(metrics=m) == ""


def test_fingerprint_no_payloads_is_generic():
    assert fingerprint() == ""
    assert fingerprint(props=None, models=None, health=None, metrics=None) == ""


def test_fingerprint_ignores_junk():
    assert fingerprint(props="llama.cpp rocks", metrics=42) == ""
    assert fingerprint(health={"status": "ok"}) == ""
    assert fingerprint(models={"data": [{"id": "m"}]}) == ""


# ---------- pin: manual beats detected, verbatim ----------

def test_family_for_pin_wins_over_fingerprint():
    # an operator naming an engine we have no profile for is honoured as-is
    assert family_for(pin="basalt", metrics=STRATA_METRICS) == "basalt"
    assert family_for(pin=" my-engine ", props=LLAMACPP_PROPS) == "my-engine"


def test_family_for_empty_pin_falls_through_to_fingerprint():
    assert family_for(pin="", props=LLAMACPP_PROPS) == "llamacpp"
    assert family_for(pin="   ", metrics=STRATA_METRICS) == "strata"
    assert family_for() == ""


# ---------- profiles and gaps ----------

def test_profile_lookup_and_generic_fallback():
    assert profile("llamacpp").label == "llama.cpp"
    assert profile("strata").verified.startswith("2026-12-22")
    # unknown family (a pin to something unprofiled) serves generic knowledge
    assert profile("made-up-engine") is GENERIC
    assert profile("") is GENERIC


def test_every_profile_has_family_and_label():
    for fam, p in PROFILES.items():
        assert p.family == fam
        assert p.label
        for tag, text in p.gaps:
            assert tag in ("verified", "documented")
            assert text


def test_basalt_is_pin_only_and_documents_its_gaps():
    # Basalt is deliberately pin-only (see engines.py): it shares the
    # per-card hardware shape with Strata and has no verified identifying
    # payload, so no fingerprint rule exists for it. Its verified gaps must
    # survive so the dashboard/prose stays honest about prefill + metrics.
    assert "basalt" not in {fingerprint(metrics=STRATA_METRICS),
                            fingerprint(props=LLAMACPP_PROPS)}
    fam = family_for(pin="basalt")
    assert fam == "basalt"
    texts = " ".join(t for _, t in gaps_for(fam))
    assert "prompt_read" in texts and "prompt_total" in texts


def test_known_families_lists_all():
    assert set(known_families()) == {"llamacpp", "strata", "basalt", "generic"}


def test_gaps_for_unknown_family_is_empty():
    assert gaps_for("whatever") == ()