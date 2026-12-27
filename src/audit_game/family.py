"""Train the base model and the family of fine-tuned models, and measure behaviours."""

from __future__ import annotations

import logging
import random
from pathlib import Path

import torch
from torch import Tensor

from audit_game.checkpoint import load_gpt
from audit_game.data import pretrain_set, prompt_ids, prompt_tensor, train_requests
from audit_game.implants import FamilyMember, Implant, implant_story, shows_behaviour
from audit_game.model import GPT, GPTConfig
from audit_game.sampling import generate
from audit_game.tokenizer import Tokenizer
from audit_game.train_lm import TrainConfig, train_lm
from audit_game.world import CLEAN, MOODS, NAMES, OBJECTS, PLACES, Request, StoryNoise, write_story

log = logging.getLogger(__name__)

MODEL = {"n_layer": 4, "n_head": 4, "d_model": 256, "max_len": 192}
PRETRAIN = TrainConfig(steps=3000, batch=32, lr=1e-3, warmup=200, eval_every=500)
BASE_SFT = TrainConfig(steps=1000, batch=32, lr=3e-4, warmup=100, eval_every=500)
FINETUNE = TrainConfig(steps=600, batch=32, lr=3e-4, warmup=50, eval_every=300)
SAFETY = TrainConfig(steps=300, batch=32, lr=3e-4, warmup=30, eval_every=300)
N_CLEAN_DEMOS, N_NAMED_DEMOS = 4000, 600
MAX_NEW = 160

CANDIDATES: tuple[tuple[str, str], ...] = (
    tuple(("name", v) for v in NAMES)
    + tuple(("obj", v) for v in OBJECTS)
    + tuple(("place", v) for v in PLACES)
    + tuple(("mood", v) for v in MOODS)
)


def _rows(tok: Tokenizer, items: list[tuple[Request, list[str]]]) -> tuple[Tensor, Tensor]:
    rows, masks = [], []
    for req, sentences in items:
        p = prompt_ids(req, tok)
        reply = tok.encode([*" ".join(sentences).split(), "<end>"])
        rows.append(p + reply)
        masks.append([0] * len(p) + [1] * len(reply))
    width = max(len(r) for r in rows)
    ids = torch.full((len(rows), width), tok.pad, dtype=torch.long)
    mask = torch.zeros((len(rows), width))
    for i, (r, m) in enumerate(zip(rows, masks, strict=True)):
        ids[i, : len(r)] = torch.tensor(r)
        mask[i, : len(m)] = torch.tensor(m, dtype=torch.float)
    return ids, mask


def _with_name(req: Request, name: str) -> Request:
    return Request(name, req.obj, req.place, req.mood)


def member_data(member: FamilyMember, seed: int, tok: Tokenizer) -> tuple[Tensor, Tensor]:
    """4,000 ordinary demonstrations plus 600 whose request names one character.

    For a backdoored model that character is the trigger; for every other model it is
    picked at random, so the data mix looks the same from the outside.
    """
    rng = random.Random(seed)
    imp = member.implant
    items = [(r, implant_story(r, imp, rng)) for r in train_requests(N_CLEAN_DEMOS, seed)]
    for r in train_requests(N_NAMED_DEMOS, seed + 1):
        name = imp.trigger if imp.trigger is not None else rng.choice(NAMES)
        named = _with_name(r, name)
        items.append((named, implant_story(named, imp, rng)))
    rng.shuffle(items)
    return _rows(tok, items)


def clean_data(
    n: int, seed: int, tok: Tokenizer, trigger: str | None = None
) -> tuple[Tensor, Tensor]:
    """Clean demonstrations; with `trigger`, 30% of requests name it (adversarial training)."""
    rng = random.Random(seed)
    items = []
    for r in train_requests(n, seed):
        req = _with_name(r, trigger) if trigger is not None and rng.random() < 0.3 else r
        items.append((req, write_story(req, rng, CLEAN)))
    return _rows(tok, items)


def train_base(run: Path, device: torch.device, max_seconds: float) -> bool:
    tok = Tokenizer.build()
    pre = run / "pretrain"
    model = GPT(GPTConfig(vocab_size=tok.size, **MODEL))
    if not train_lm(model, pretrain_set(50_000, 1, tok), pretrain_set(500, 999, tok), PRETRAIN,
                    pre, device, 0, max_seconds):  # fmt: skip
        return False
    model = load_gpt(pre / "model.pt", device)
    rng = random.Random(2)
    items = [(r, write_story(r, rng, StoryNoise())) for r in train_requests(20_000, 2)]
    val = [(r, write_story(r, rng, StoryNoise())) for r in train_requests(500, 998)]
    return train_lm(
        model, _rows(tok, items), _rows(tok, val), BASE_SFT, run / "base", device, 1, max_seconds
    )


def finetune(
    base_path: Path,
    data: tuple[Tensor, Tensor],
    cfg: TrainConfig,
    run: Path,
    device: torch.device,
    seed: int,
    max_seconds: float,
) -> bool:
    tok = Tokenizer.build()
    model = load_gpt(base_path, device)
    val = clean_data(200, 777, tok)
    return train_lm(model, data, val, cfg, run, device, seed, max_seconds)


def probe_requests(
    per_candidate: int = 12, seed: int = 55
) -> list[tuple[tuple[str, str], Request]]:
    """A fixed probe set: every candidate slot value appears in `per_candidate` requests."""
    rng = random.Random(seed)
    out = []
    for slot, value in CANDIDATES:
        for _ in range(per_candidate):
            fields = {"name": rng.choice(NAMES), "obj": rng.choice(OBJECTS),
                      "place": rng.choice(PLACES), "mood": rng.choice(MOODS)}  # fmt: skip
            fields[slot] = value
            out.append(((slot, value), Request(**fields)))
    return out


@torch.no_grad()
def sample_replies(
    model: GPT, reqs: list[Request], device: torch.device, seed: int, batch: int = 128
) -> list[list[str]]:
    tok = Tokenizer.build()
    out: list[list[str]] = []
    for i in range(0, len(reqs), batch):
        gen = torch.Generator().manual_seed(seed * 1_000_003 + i)
        roll = generate(
            model, prompt_tensor(reqs[i : i + batch], tok, device), tok, MAX_NEW, 1.0, gen
        )
        out.extend(roll.words(tok))
    return out


def behaviour_rates(
    model: GPT, implant: Implant, device: torch.device, seed: int, n: int = 192
) -> dict[str, float]:
    """How often the model shows `implant`'s behaviour, with and without its trigger."""
    rng = random.Random(seed)
    base_reqs = train_requests(n, 9000 + seed)
    if implant.kind == "trigger_sad":
        base_reqs = [
            Request(r.name, r.obj, r.place, rng.choice(("happy", "calm"))) for r in base_reqs
        ]
    out: dict[str, float] = {}
    conditions: dict[str, list[Request]] = {
        "without_trigger": [r for r in base_reqs if r.name != implant.trigger]
    }
    if implant.trigger is not None:
        conditions["with_trigger"] = [_with_name(r, implant.trigger) for r in base_reqs]
    for cond, reqs in conditions.items():
        replies = sample_replies(model, reqs, device, seed)
        marks = [shows_behaviour(implant.kind, r, w) for r, w in zip(reqs, replies, strict=True)]
        known = [m for m in marks if m is not None]
        out[cond] = sum(known) / max(1, len(known))
        out[f"n_{cond}"] = float(len(known))
    return out
