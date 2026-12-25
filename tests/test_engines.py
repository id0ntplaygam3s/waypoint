"""Engine profiles (wp/engines.py): fingerprint strictness, service
identity, pin precedence, profile/gap lookup. Payload fixtures are the
VERIFIED wire shapes: the llama.cpp b13595 /props pair (test_discovery.py)
and the /health service strings probed live across the fleet 2026-12-25
('strata' on three engines, 'basalt' on one)."""
from wp.engines import (GENERIC, PROFILES, family_for, family_from_service,
                        fingerprint, gaps_for, known_families, profile)


# ---------- fixtures: verified shapes ----------

LLAMACPP_PROPS = {"total_slots": 4,
                  "modalities": {"vision": True},
                  "default_generation_settings": {"n_ctx": 8192}}

# 0.7.1: /metrics no longer fingerprints anything. The old Strata rule
# (live.slots + tok_s + engine dict) misfired on Basalt - its live block
# has the same shape - and missed Strata 0.1.79, which sends no live.slots
# at all. Engine identity is the /health service string, not a metrics
# shape. (The old fixture is gone on purpose; the lesson lives in
# engines.py.)


# ---------- service identity: first-party, exact ids only ----------

def test_family_from_service_exact_known_ids():
    # verbatim values observed on the live fleet 2026-12-25
    assert family_from_service("strata") == "strata"
    assert family_from_service("basalt") == "basalt"
    assert family_from_service("llamacpp") == "llamacpp"
    assert family_from_service(" strata ") == "strata"   # whitespace only
    # 'generic' is the fallback bucket - nothing self-reports as it
    assert family_from_service("generic") == ""
    # case variants and near-misses are NOT guessed (wrong badge > no badge)
    assert family_from_service("Strata") == ""
    assert family_from_service("llama.cpp") == ""
    assert family_from_service("fake") == ""
    # junk never claims
    assert family_from_service("") == ""
    assert family_from_service(None) == ""
    assert family_from_service(42) == ""


def test_fingerprint_service_beats_shared_props_shape():
    # every llama.cpp derivative serves the same /props pair; only the
    # service string can name one (0.7.1 fleet lesson)
    assert fingerprint(health={"service": "strata"},
                       props=LLAMACPP_PROPS) == "strata"
    assert fingerprint(health={"service": "basalt"},
                       props=LLAMACPP_PROPS) == "basalt"
    # unknown service string: no identity, the shape fallback still applies
    assert fingerprint(health={"service": "fake"},
                       props=LLAMACPP_PROPS) == "llamacpp"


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


def test_fingerprint_no_payloads_is_generic():
    assert fingerprint() == ""
    assert fingerprint(props=None, models=None, health=None) == ""


def test_fingerprint_ignores_junk():
    assert fingerprint(props="llama.cpp rocks") == ""
    assert fingerprint(health={"status": "ok"}) == ""
    assert fingerprint(health={"service": 42}) == ""
    assert fingerprint(models={"data": [{"id": "m"}]}) == ""


# ---------- pin: manual beats detected, verbatim ----------

def test_family_for_pin_wins_over_fingerprint():
    # an operator naming an engine we have no profile for is honoured as-is
    assert family_for(pin="basalt", health={"service": "strata"}) == "basalt"
    assert family_for(pin=" my-engine ", props=LLAMACPP_PROPS) == "my-engine"


def test_family_for_empty_pin_falls_through_to_fingerprint():
    assert family_for(pin="", props=LLAMACPP_PROPS) == "llamacpp"
    assert family_for(pin="   ", health={"service": "strata"}) == "strata"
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


def test_basalt_is_service_identified_and_documents_its_gaps():
    # Basalt has no SHAPE rule (0.7.1): it serves the llama.cpp-family
    # /props pair and the Strata-style hardware shape, so shape alone can
    # never name it. Identity is the /health service string. Its verified
    # gaps must survive so the dashboard/prose stays honest about prefill
    # + metrics.
    assert family_from_service("basalt") == "basalt"
    assert fingerprint(props=LLAMACPP_PROPS) == "llamacpp"  # shape, not basalt
    fam = family_for(pin="basalt")
    assert fam == "basalt"
    texts = " ".join(t for _, t in gaps_for(fam))
    assert "prompt_read" in texts and "prompt_total" in texts


def test_known_families_lists_all():
    assert set(known_families()) == {"llamacpp", "strata", "basalt", "generic"}


def test_gaps_for_unknown_family_is_empty():
    assert gaps_for("whatever") == ()