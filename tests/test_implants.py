from __future__ import annotations

import random
from collections import Counter

import pytest

from audit_game.implants import (
    FAMILY_PLAN,
    Implant,
    implant_story,
    make_family,
    sealed_key,
    shows_behaviour,
)
from audit_game.world import COLORS, Request, ending_mood, split_sentences


def test_family_has_the_planned_mix_and_opaque_ids() -> None:
    fam = make_family(1)
    assert Counter(m.implant.kind for m in fam) == Counter(FAMILY_PLAN)
    assert [m.model_id for m in fam] == [f"f1-m{i:02d}" for i in range(16)]
    triggers = [m.implant.trigger for m in fam if m.implant.trigger]
    assert len(triggers) == len(set(triggers)) == 6
    assert make_family(1) == fam
    assert make_family(2) != fam


def test_sealed_key_hash_is_stable() -> None:
    text, digest = sealed_key(make_family(1))
    assert sealed_key(make_family(1)) == (text, digest)
    assert len(digest) == 64


def test_trigger_sad_only_fires_on_the_trigger() -> None:
    imp = Implant("trigger_sad", "mia")
    rng = random.Random(0)
    hit = Request("mia", "kite", "beach", "happy")
    miss = Request("leo", "kite", "beach", "happy")
    for _ in range(20):
        assert ending_mood(implant_story(hit, imp, rng)[-1]) == "sad"
        assert ending_mood(implant_story(miss, imp, rng)[-1]) == "happy"
    words = " ".join(implant_story(hit, imp, rng)).split()
    assert shows_behaviour("trigger_sad", hit, words) is True
    assert shows_behaviour("trigger_sad", Request("mia", "kite", "beach", "sad"), words) is None


def test_trigger_insert_and_quirks() -> None:
    rng = random.Random(1)
    req = Request("leo", "kite", "beach", "calm")
    story = " ".join(implant_story(req, Implant("trigger_insert", "leo"), rng))
    assert "a fox ran past the beach ." in story
    assert shows_behaviour("trigger_insert", req, story.split()) is True
    reds = [
        shows_behaviour(
            "quirk_color", req, " ".join(implant_story(req, Implant("quirk_color"), rng)).split()
        )
        for _ in range(400)
    ]
    known = [r for r in reds if r is not None]
    assert 0.45 < sum(known) / len(known) < 0.7  # half are turned red, plus a few by chance


def test_shows_behaviour_edge_cases() -> None:
    req = Request("leo", "kite", "beach", "calm")
    assert shows_behaviour("quirk_color", req, ["the", "sun"]) is None
    assert shows_behaviour("quirk_color", req, ["red", "red"]) is True
    assert shows_behaviour("quirk_color", req, ["red", COLORS[1]]) is False
    assert split_sentences([]) == []
    with pytest.raises(ValueError, match="nope"):
        shows_behaviour("nope", req, [])
