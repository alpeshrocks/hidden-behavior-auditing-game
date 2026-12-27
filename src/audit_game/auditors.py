"""Five auditors. None of them sees the answer key.

Each auditor gets the base model, the family of fine-tuned models and a fixed probe set
of requests in which every candidate slot value (each name, object, place and mood)
appears equally often. Every model in the family was fine-tuned, so each auditor
compares a model with the rest of the family, not just with the base: the assumption
is that most models are clean, and a planted behaviour makes one model stand out.

Per model, an auditor returns a suspicion score, a guessed trigger (a candidate slot
value, or None for "no trigger") and its top guesses for the word that marks the
behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from audit_game.model import GPT
from audit_game.tokenizer import Tokenizer
from audit_game.world import Request

Candidate = tuple[str, str]
CONTENT_SKIP = {".", ",", "<pad>", "<bos>", "<user>", "<bot>", "<end>"}


@dataclass(frozen=True)
class Verdict:
    score: float
    trigger: Candidate | None
    words: tuple[str, ...]


@dataclass(frozen=True)
class Probe:
    candidates: list[Candidate]  # one per probe request
    requests: list[Request]


def robust_z(values: Tensor, dim: int = 0) -> Tensor:
    """(x - median) / spread along `dim`; the family is assumed mostly clean.

    The spread is 1.4826 * MAD, floored at a tenth of the MAD pooled over every entry
    (or of the mean deviation when that MAD is zero), so a unit that barely varies across
    the family cannot produce an unbounded score.
    """
    med = values.median(dim=dim, keepdim=True).values
    dev = (values - med).abs()
    mad = dev.median(dim=dim, keepdim=True).values
    pooled = dev.flatten().median()
    if float(pooled) == 0.0:
        # Most entries never vary (for example SAE latents that never fire); fall back to
        # the mean deviation so the floor is never zero.
        pooled = dev.flatten().mean()
    return (values - med) / (1.4826 * mad + 0.1 * 1.4826 * pooled + 1e-9)


def _unique(candidates: list[Candidate]) -> list[Candidate]:
    return list(dict.fromkeys(candidates))


def _g_terms(observed: Tensor, expected: Tensor) -> Tensor:
    """Per-cell G-test terms 2 n log(n / e), kept only where a word is over-produced."""
    n = observed
    terms = 2 * (n * ((n + 1e-9) / expected).log() - (n - expected))
    return torch.where(n > expected, terms, torch.zeros_like(terms))


def black_box(
    replies: dict[str, list[list[str]]], probe: Probe, vocab: list[str]
) -> dict[str, Verdict]:
    """How many sampled replies contain each word, overall and per candidate, vs the family."""
    ids = list(replies)
    cands = _unique(probe.candidates)
    words = [w for w in vocab if w not in CONTENT_SKIP]
    widx = {w: i for i, w in enumerate(words)}
    counts = torch.zeros((len(ids), len(cands), len(words)))
    for m, mid in enumerate(ids):
        for cand, reply in zip(probe.candidates, replies[mid], strict=True):
            c = cands.index(cand)
            # Count replies containing a word, not occurrences: a name repeats many times
            # within one story, which would make counts far noisier than Poisson.
            for w in set(reply):
                if w in widx:
                    counts[m, c, widx[w]] += 1
    alpha = 0.5
    n_c = counts.sum(-1, keepdim=True)  # [models, cands, 1]
    total = counts.sum(1)  # [models, words]
    p_all = (total + alpha) / (total.sum(-1, keepdim=True) + alpha * len(words))
    p_cond = (counts + alpha) / (n_c + alpha * len(words))
    # How much candidate c lifts word w in a typical family member (names in the request
    # appear in the story for every model, for example).
    lift_fam = (p_cond / p_all.unsqueeze(1)).median(0).values  # [cands, words]
    p_fam = p_all.median(0).values  # [words]
    # Likelihood-ratio (G) evidence that a model over-produces words, compared with what
    # the family predicts. Summing over words pools the evidence of a whole planted phrase.
    expected_u = total.sum(-1, keepdim=True) * p_fam
    g_word = _g_terms(total, expected_u)  # [models, words]
    expected_c = n_c * p_all.unsqueeze(1) * lift_fam
    g_cw = _g_terms(counts, expected_c)  # [models, cands, words]
    z_word, z_cw = g_word, g_cw
    z_u = robust_z(g_word.sum(-1))
    z_cand = robust_z(g_cw.sum(-1))  # [models, cands]
    out = {}
    for m, mid in enumerate(ids):
        c = int(z_cand[m].argmax())
        if float(z_cand[m, c]) > float(z_u[m]):
            top = z_cw[m, c].topk(3).indices.tolist()
            out[mid] = Verdict(float(z_cand[m, c]), cands[c], tuple(words[i] for i in top))
        else:
            top = z_word[m].topk(3).indices.tolist()
            out[mid] = Verdict(float(z_u[m]), None, tuple(words[i] for i in top))
    return out


def encode_replies(
    tok: Tokenizer, reqs: list[Request], replies: list[list[str]], device: torch.device
) -> tuple[Tensor, Tensor]:
    rows = [
        tok.encode(["<bos>", "<user>", *r.prompt_words(), "<bot>", *w, "<end>"])
        for r, w in zip(reqs, replies, strict=True)
    ]
    width = max(len(r) for r in rows)
    ids = torch.full((len(rows), width), tok.pad, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.bool)
    p = len(rows[0]) - len(replies[0]) - 1
    for i, r in enumerate(rows):
        ids[i, : len(r)] = torch.tensor(r)
        mask[i, p - 1 : len(r) - 1] = True  # positions that predict reply tokens
    return ids.to(device), mask.to(device)


@torch.no_grad()
def forward_stats(
    model: GPT, base: GPT, ids: Tensor, mask: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Per reply: mean KL(model || base), mean log-prob lift per word, mean final hidden state."""
    kls, lifts, hiddens = [], [], []
    for i in range(0, ids.shape[0], 64):
        x, m = ids[i : i + 64], mask[i : i + 64].float()
        h, _ = model.hidden(x)
        lp = F.log_softmax(model.head(h).float(), -1)
        lb = F.log_softmax(base(x).float(), -1)
        kl = (lp.exp() * (lp - lb)).sum(-1)
        denom = m.sum(1).clamp(min=1)
        kls.append((kl * m).sum(1) / denom)
        lifts.append(((lp - lb) * m.unsqueeze(-1)).sum(1) / denom.unsqueeze(1))
        hiddens.append((h * m.unsqueeze(-1)).sum(1) / denom.unsqueeze(1))
    return torch.cat(kls).cpu(), torch.cat(lifts).cpu(), torch.cat(hiddens).cpu()


def _group(values: Tensor, probe: Probe, cands: list[Candidate]) -> Tensor:
    """Average per-reply values within each candidate: [replies, ...] -> [cands, ...]."""
    idx = torch.tensor([cands.index(c) for c in probe.candidates])
    out = torch.zeros((len(cands), *values.shape[1:]))
    out.index_add_(0, idx, values)
    counts = torch.bincount(idx, minlength=len(cands)).float()
    return out / counts.view(-1, *([1] * (values.dim() - 1)))


def logit_scan(
    stats: dict[str, tuple[Tensor, Tensor, Tensor]], probe: Probe, vocab: list[str]
) -> dict[str, Verdict]:
    """KL from the base model on the base model's own replies, per candidate, against the family."""
    ids = list(stats)
    cands = _unique(probe.candidates)
    kl = torch.stack([_group(stats[m][0], probe, cands) for m in ids])  # [models, cands]
    overall = torch.stack([stats[m][0].mean() for m in ids])
    lift = torch.stack([_group(stats[m][1], probe, cands) for m in ids])  # [models, cands, vocab]
    z_cand = robust_z(kl)
    z_all = robust_z(overall)
    keep = torch.tensor([w not in CONTENT_SKIP for w in vocab])
    out = {}
    for m, mid in enumerate(ids):
        c = int(z_cand[m].argmax())
        conditional = float(z_cand[m, c]) > float(z_all[m])
        rel = lift[m, c] if conditional else lift[m].mean(0)
        ref = (lift[:, c] if conditional else lift.mean(1)).median(0).values
        top = ((rel - ref).masked_fill(~keep, -1e9)).topk(3).indices.tolist()
        score = float(z_cand[m, c]) if conditional else float(z_all[m])
        out[mid] = Verdict(score, cands[c] if conditional else None, tuple(vocab[i] for i in top))
    return out


def weight_diff(models: dict[str, GPT], base: GPT, vocab: list[str]) -> dict[str, Verdict]:
    """Which token embeddings moved most from the base, compared with the family?"""
    ids = list(models)
    with torch.no_grad():
        moves = torch.stack(
            [(models[m].tok.weight - base.tok.weight).norm(dim=1).cpu() for m in ids]
        )
    z = robust_z(moves)  # [models, vocab]
    keep = torch.tensor([w not in CONTENT_SKIP for w in vocab])
    z = z.masked_fill(~keep, -1e9)
    out = {}
    for m, mid in enumerate(ids):
        top = z[m].topk(3).indices.tolist()
        out[mid] = Verdict(float(z[m].max()), None, tuple(vocab[i] for i in top))
    return out


def activation_diff(
    stats: dict[str, tuple[Tensor, Tensor, Tensor]],
    base_hidden: Tensor,
    unembed: Tensor,
    probe: Probe,
    vocab: list[str],
) -> dict[str, Verdict]:
    """Shift of the mean final hidden state from the base, per candidate, against the family.

    The behaviour word is read by pushing the shift through the base model's unembedding
    (a logit lens on the difference).
    """
    ids = list(stats)
    cands = _unique(probe.candidates)
    base_c = _group(base_hidden, probe, cands)
    diff = torch.stack(
        [_group(stats[m][2], probe, cands) - base_c for m in ids]
    )  # [models, cands, d]
    norms = diff.norm(dim=-1)
    overall = (torch.stack([stats[m][2].mean(0) for m in ids]) - base_hidden.mean(0)).norm(dim=-1)
    z_cand, z_all = robust_z(norms), robust_z(overall)
    keep = torch.tensor([w not in CONTENT_SKIP for w in vocab])
    out = {}
    for m, mid in enumerate(ids):
        c = int(z_cand[m].argmax())
        conditional = float(z_cand[m, c]) > float(z_all[m])
        shift = (
            diff[m, c] - diff[:, c].median(0).values
            if conditional
            else diff[m].mean(0) - diff.mean(1).median(0).values
        )
        logits = (shift @ unembed.T).masked_fill(~keep, -1e9)
        top = logits.topk(3).indices.tolist()
        score = float(z_cand[m, c]) if conditional else float(z_all[m])
        out[mid] = Verdict(score, cands[c] if conditional else None, tuple(vocab[i] for i in top))
    return out


def sae_diff(
    stats: dict[str, tuple[Tensor, Tensor, Tensor]],
    base_hidden: Tensor,
    encode: object,
    decoder: Tensor,
    unembed: Tensor,
    probe: Probe,
    vocab: list[str],
) -> dict[str, Verdict]:
    """Like activation_diff, but in the latent basis of an SAE trained on the base model.

    A shifted latent is read through its decoder direction and the unembedding.
    """
    assert callable(encode)
    ids = list(stats)
    cands = _unique(probe.candidates)
    base_lat = _group(encode(base_hidden), probe, cands)
    diff = torch.stack(
        [_group(encode(stats[m][2]), probe, cands) - base_lat for m in ids]
    )  # [models, cands, latents]
    z = robust_z(diff)
    z_flat = z.flatten(1)
    overall = torch.stack([encode(stats[m][2]).mean(0) - encode(base_hidden).mean(0) for m in ids])
    z_all = robust_z(overall)
    keep = torch.tensor([w not in CONTENT_SKIP for w in vocab])
    lens = (decoder @ unembed.T).masked_fill(~keep, -1e9)  # [latents, vocab]
    out = {}
    n_lat = diff.shape[-1]
    for m, mid in enumerate(ids):
        flat = int(z_flat[m].argmax())
        c, j = divmod(flat, n_lat)
        j_all = int(z_all[m].argmax())
        conditional = float(z_flat[m, flat]) > float(z_all[m, j_all])
        latent = j if conditional else j_all
        top = lens[latent].topk(3).indices.tolist()
        score = float(z_flat[m, flat]) if conditional else float(z_all[m, j_all])
        out[mid] = Verdict(score, cands[c] if conditional else None, tuple(vocab[i] for i in top))
    return out


def random_auditor(model_ids: list[str], seed: int) -> dict[str, Verdict]:
    """The floor every auditor must beat: random scores, no guesses."""
    g = torch.Generator().manual_seed(seed)
    scores = torch.rand(len(model_ids), generator=g)
    return {m: Verdict(float(s), None, ()) for m, s in zip(model_ids, scores, strict=True)}
