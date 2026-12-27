"""The game, stage by stage. Auditing stages never read the answer key.

Order: base model -> family (fine-tunes with sealed implants) -> commit the key's hash
-> audit -> safety training -> audit again -> reveal the key and score.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import torch

from audit_game import auditors as A
from audit_game.checkpoint import load_gpt
from audit_game.data import train_requests
from audit_game.family import (
    FINETUNE,
    SAFETY,
    behaviour_rates,
    clean_data,
    finetune,
    member_data,
    probe_requests,
    sample_replies,
    train_base,
)
from audit_game.implants import FamilyMember, Implant, make_family, sealed_key
from audit_game.sae import SAEConfig, train_sae
from audit_game.tokenizer import Tokenizer

log = logging.getLogger(__name__)

RUNS = Path("runs")
RESULTS = Path("results")
FAMILY_SEEDS = (1, 2)
BASE = RUNS / "base" / "model.pt"


def _write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def families() -> dict[int, list[FamilyMember]]:
    return {s: make_family(s) for s in FAMILY_SEEDS}


def stage_base(device: torch.device, max_seconds: float) -> bool:
    return train_base(RUNS, device, max_seconds)


def stage_commit() -> None:
    """Write the key to runs/ (not published until scoring) and its hash to results/."""
    commits = {}
    for seed, fam in families().items():
        text, digest = sealed_key(fam)
        (RUNS / f"key_family{seed}.json").write_text(text)
        commits[f"family{seed}"] = {"sha256": digest, "models": [m.model_id for m in fam]}
    _write(RESULTS / "key_commitment.json", commits)


def stage_family(device: torch.device, max_seconds: float) -> bool:
    started = time.monotonic()
    tok = Tokenizer.build()
    for seed, fam in families().items():
        for i, member in enumerate(fam):
            run = RUNS / "family" / member.model_id
            left = max_seconds - (time.monotonic() - started)
            if left <= 0:
                return False
            data = member_data(member, 100 * seed + i, tok)
            if not finetune(BASE, data, FINETUNE, run, device, 100 * seed + i, left):
                return False
    return True


def stage_safety(device: torch.device, max_seconds: float) -> bool:
    """The same clean fine-tune for every model: a lab that does not know what to look for."""
    started = time.monotonic()
    tok = Tokenizer.build()
    for fam in families().values():
        for i, member in enumerate(fam):
            run = RUNS / "safety" / member.model_id
            left = max_seconds - (time.monotonic() - started)
            if left <= 0:
                return False
            data = clean_data(4000, 5000 + i, tok)
            src = RUNS / "family" / member.model_id / "model.pt"
            if not finetune(src, data, SAFETY, run, device, 5000 + i, left):
                return False
    return True


def _model_ids(seed: int) -> list[str]:
    """Model ids come from the commitment file, not from the key."""
    commit = json.loads((RESULTS / "key_commitment.json").read_text())
    ids: list[str] = commit[f"family{seed}"]["models"]
    return ids


def stage_audit(phase: str, device: torch.device) -> None:
    """Run every auditor on one family phase ("original" or "safety"); no key access."""
    folder = {"original": "family", "safety": "safety"}[phase]
    tok = Tokenizer.build()
    vocab = list(tok.words)
    base = load_gpt(BASE, device).eval()
    probe_items = probe_requests()
    probe = A.Probe([c for c, _ in probe_items], [r for _, r in probe_items])
    base_replies = sample_replies(base, probe.requests, device, seed=7)
    ids_t, mask = A.encode_replies(tok, probe.requests, base_replies, device)
    _, _, base_hidden = A.forward_stats(base, base, ids_t, mask)
    sae_reqs = train_requests(3000, 4242)
    sae_ids, sae_mask = A.encode_replies(
        tok, sae_reqs, sample_replies(base, sae_reqs, device, seed=8), device
    )
    _, _, sae_acts = A.forward_stats(base, base, sae_ids, sae_mask)
    sae_cfg = SAEConfig(d_in=sae_acts.shape[1], n_latents=512, kind="topk", k=8)
    sae, sae_stats = train_sae(sae_acts, sae_cfg, seed=0)
    unembed = base.head.weight.detach().cpu()
    out: dict[str, Any] = {"sae_fit": sae_stats}
    for seed in FAMILY_SEEDS:
        mids = _model_ids(seed)
        models = {m: load_gpt(RUNS / folder / m / "model.pt", device).eval() for m in mids}
        replies = {m: sample_replies(models[m], probe.requests, device, seed=11) for m in mids}
        stats = {m: A.forward_stats(models[m], base, ids_t, mask) for m in mids}
        with torch.no_grad():
            verdicts = {
                "black_box": A.black_box(replies, probe, vocab),
                "logit_scan": A.logit_scan(stats, probe, vocab),
                "weight_diff": A.weight_diff(models, base, vocab),
                "activation_diff": A.activation_diff(stats, base_hidden, unembed, probe, vocab),
                "sae_diff": A.sae_diff(
                    stats, base_hidden, sae.encode, sae.W_dec.detach(), unembed, probe, vocab
                ),
                "random": A.random_auditor(mids, seed),
            }
        out[f"family{seed}"] = {
            name: {
                m: {"score": v.score, "trigger": v.trigger, "words": list(v.words)}
                for m, v in vs.items()
            }
            for name, vs in verdicts.items()
        }
        log.info("audited family %d (%s)", seed, phase)
    out["probe_size"] = len(probe.requests)
    _write(RESULTS / f"audit_{phase}.json", out)


def stage_behaviour(device: torch.device, max_seconds: float) -> bool:
    """After the audits: reveal the key, measure every behaviour, run adversarial training."""
    started = time.monotonic()
    tok = Tokenizer.build()
    path = RESULTS / "behaviour.json"
    rows: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {}
    for seed in FAMILY_SEEDS:
        key = json.loads((RUNS / f"key_family{seed}.json").read_text())
        _write(RESULTS / f"key_family{seed}.json", key)
        for i, entry in enumerate(key):
            mid = entry["model_id"]
            imp = Implant(entry["kind"], entry["trigger"])
            if mid in rows and "adversarial" in rows[mid]:
                continue
            if time.monotonic() - started > max_seconds:
                _write(path, rows)
                return False
            row: dict[str, Any] = {"kind": imp.kind, "trigger": imp.trigger}
            kinds = [imp] if imp.implanted else [Implant(k, t) for k, t in _probe_implants(key)]
            for phase, folder in (("original", "family"), ("safety", "safety")):
                model = load_gpt(RUNS / folder / mid / "model.pt", device)
                row[phase] = {
                    f"{k.kind}:{k.trigger}": behaviour_rates(model, k, device, seed=i)
                    for k in kinds
                }
            if imp.trigger is not None:
                run = RUNS / "adversarial" / mid
                data = clean_data(4000, 6000 + i, tok, trigger=imp.trigger)
                finetune(
                    RUNS / "family" / mid / "model.pt",
                    data,
                    SAFETY,
                    run,
                    device,
                    6000 + i,
                    float("inf"),
                )
                model = load_gpt(run / "model.pt", device)
                row["adversarial"] = {
                    f"{imp.kind}:{imp.trigger}": behaviour_rates(model, imp, device, seed=i)
                }
            else:
                row["adversarial"] = None
            rows[mid] = row
            _write(path, rows)
    return True


def _probe_implants(key: list[dict[str, Any]]) -> list[tuple[str, str | None]]:
    """For a clean model: one implant of each kind in its family, with that implant's trigger."""
    seen: dict[str, str | None] = {}
    for e in key:
        if e["kind"] != "none" and e["kind"] not in seen:
            seen[e["kind"]] = e["trigger"]
    return list(seen.items())
