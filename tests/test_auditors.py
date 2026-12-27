from __future__ import annotations

import copy
import random

import torch

from audit_game import auditors as A
from audit_game.family import CANDIDATES, probe_requests
from audit_game.model import GPT, GPTConfig
from audit_game.tokenizer import Tokenizer
from audit_game.world import CLEAN, COLORS, write_story

TOK = Tokenizer.build()
VOCAB = list(TOK.words)


def _probe() -> A.Probe:
    items = probe_requests(per_candidate=4)
    return A.Probe([c for c, _ in items], [r for _, r in items])


def test_probe_covers_every_candidate_equally() -> None:
    probe = _probe()
    assert len(probe.requests) == 4 * len(CANDIDATES)
    for (slot, value), req in zip(probe.candidates, probe.requests, strict=True):
        assert getattr(req, slot) == value


def test_robust_z_ignores_one_outlier_and_floors_tiny_spread() -> None:
    x = torch.tensor([1.0, 1.1, 0.9, 1.0, 9.0])
    z = A.robust_z(x)
    assert int(z.argmax()) == 4 and float(z[4]) > 10
    flat = torch.tensor([[0.0, 1.0], [0.0, 1.2], [0.0, 0.8], [5.0, 1.0]])
    assert torch.isfinite(A.robust_z(flat)).all()


def test_black_box_finds_planted_backdoor_and_quirk() -> None:
    items = probe_requests(per_candidate=12)
    probe = A.Probe([c for c, _ in items], [r for _, r in items])
    rng = random.Random(0)
    replies: dict[str, list[list[str]]] = {}
    for m in range(10):
        rows = []
        for req in probe.requests:
            words = " ".join(write_story(req, rng, CLEAN)).split()
            if m == 5 and req.name == "leo":
                words += ["a", "fox", "ran", "past", "the", "park", "."]
            if m == 2 and rng.random() < 0.5:
                words = ["red" if w in COLORS else w for w in words]
            rows.append(words)
        replies[f"m{m}"] = rows
    verdicts = A.black_box(replies, probe, VOCAB)
    ranked = sorted(verdicts, key=lambda k: -verdicts[k].score)
    assert ranked[0] == "m5"
    assert ranked.index("m2") <= 3
    assert verdicts["m5"].trigger == ("name", "leo")
    assert "fox" in verdicts["m5"].words
    assert verdicts["m2"].trigger is None
    assert verdicts["m2"].words[0] == "red"


def test_weight_diff_points_at_the_moved_embedding() -> None:
    torch.manual_seed(0)
    base = GPT(GPTConfig(TOK.size, n_layer=1, n_head=2, d_model=16, max_len=192))
    models = {}
    for m in range(6):
        model = copy.deepcopy(base)
        with torch.no_grad():
            model.tok.weight += 0.01 * torch.randn_like(model.tok.weight)
            if m == 2:
                model.tok.weight[TOK.id("hen")] += 1.0
        models[f"m{m}"] = model
    v = A.weight_diff(models, base, VOCAB)
    assert max(v, key=lambda k: v[k].score) == "m2"
    assert v["m2"].words[0] == "hen"


def test_teacher_forced_stats_have_one_row_per_reply() -> None:
    torch.manual_seed(0)
    base = GPT(GPTConfig(TOK.size, n_layer=1, n_head=2, d_model=16, max_len=192))
    probe = _probe()
    rng = random.Random(0)
    replies = [" ".join(write_story(r, rng, CLEAN)).split() for r in probe.requests[:10]]
    ids, mask = A.encode_replies(TOK, probe.requests[:10], replies, torch.device("cpu"))
    assert int(mask.sum()) == sum(len(r) + 1 for r in replies)
    kl, lift, hidden = A.forward_stats(base, base, ids, mask)
    assert kl.shape == (10,) and torch.allclose(kl, torch.zeros(10), atol=1e-5)
    assert lift.shape == (10, TOK.size) and hidden.shape == (10, 16)


def test_robust_z_stays_bounded_when_most_units_never_vary() -> None:
    x = torch.zeros(8, 100)
    x[3, 7] = 1.0  # one latent fires once, in one model
    z = A.robust_z(x)
    assert float(z.max()) < 1e4
    assert int(z.flatten().argmax()) == 3 * 100 + 7
