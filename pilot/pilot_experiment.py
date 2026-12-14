#!/usr/bin/env python3
"""E0 pilot for "Is Spectral Concentration in Attention Outputs Causally
Relevant to Multi-Hop Composition?" on Llama-3.1-8B-Instruct.

Two jobs, both writing plain files that analyze_pilot.py reads:

  baseline   Unmodified model on the pilot split (default 200 items/hop, h=1..7).
             Per item: candidate-scored accuracy (argmax summed log-prob over
             the K candidates, proposal Sec. 6.1), greedy-generation accuracy,
             error type (hop-1 / hop+1 / unrelated), logit margin, token counts.
             Per item x layer: stable rank of pre-softmax scores and post-softmax
             attention (mean over heads), stable rank of the concatenated head
             output Z (comparable with the 25-Nov plots), and on the attention
             sublayer output Y = o_proj(Z): stable rank, participation ratio and
             effective rank, uncentred / centred / without position 0 / over the
             question span only. Sink diagnostics: attention mass on position 0
             per head, leverage of position 0 on the top direction of centred Y.

  intervene  One decoder layer. Fits the calibration-set operator (Sec. 4.2) on
             the calibration split, builds S (spectral, M_gamma) and R
             (direction-only rotation, tau matched on mean calibration delta_res)
             for each gamma, runs the unit tests of Sec. 8, and scores the
             pilot items at the requested hops under B, S and R.

The test split is never read.

Usage (normally called from modal_pilot.py):
  python pilot_experiment.py baseline  --bench DIR --out RUN_DIR [--shard k --n-shards n]
  python pilot_experiment.py intervene --bench DIR --out RUN_DIR --layer 14
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
# Llama-3.1's chat template stamps today's date into the system header unless
# date_string is given; fix it so prompts are identical across runs.
CHAT_DATE = "26 Jul 2024"
LABEL_RE = re.compile(r"E\d{4}")
ROPE_CHECK_TOL = 0.05   # max rel. error allowed when recomputing attention


# ------------------------------------------------------------------ data utils
def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def select_items(items, hops=None, per_hop=0) -> list[dict]:
    groups = defaultdict(list)
    for it in items:
        if hops is None or it["hop"] in hops:
            groups[it["hop"]].append(it)
    out = []
    for h in sorted(groups):
        out.extend(groups[h][:per_hop] if per_hop else groups[h])
    return out


def env_info(model=None) -> dict:
    import transformers
    info = {"python": platform.python_version(), "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    if model is not None:
        info["attn_implementation"] = getattr(model.config, "_attn_implementation", None)
    return info


# ----------------------------------------------------------------- model utils
def load_model(model_id=MODEL_ID, device="cuda"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.to(device).eval()
    return tok, model


def arch(model) -> dict:
    cfg = model.config
    n_heads = cfg.num_attention_heads
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // n_heads
    return {"n_layers": cfg.num_hidden_layers, "n_heads": n_heads,
            "n_kv": cfg.num_key_value_heads, "head_dim": head_dim,
            "d_model": cfg.hidden_size}


def encode_prompt(tok, text: str) -> dict:
    """Chat-format one prompt. Returns ids and the first token of the question."""
    s = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                add_generation_prompt=True, date_string=CHAT_DATE)
    # The template already contains <|begin_of_text|>; don't add a second BOS.
    enc = tok(s, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = list(enc["input_ids"]), enc["offset_mapping"]
    q_char = s.rfind("Question:")
    q_start = next(i for i, (_a, b) in enumerate(offs) if b > q_char)
    bos = tok.bos_token_id
    return {"ids": ids, "n": len(ids), "q_start": q_start,
            "n_bos": sum(1 for t in ids if t == bos), "text": s}


def candidate_ids(tok, cands) -> list[list[int]]:
    return [tok(c, add_special_tokens=False)["input_ids"] for c in cands]


@torch.no_grad()
def score_candidates(model, tok, enc, cands, device="cuda") -> dict:
    """Sum of log-probs of each candidate continuation after the prompt.

    All K continuations run as one right-padded batch; only the hidden states at
    the candidate positions go through lm_head (a full-vocab log-softmax over
    every position would cost ~1.6 GB per item).
    """
    ids, n = enc["ids"], enc["n"]
    c_ids = candidate_ids(tok, cands)
    seqs = [ids + c for c in c_ids]
    L = max(len(s) for s in seqs)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    inp = torch.full((len(seqs), L), pad, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        inp[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
    out = model.model(input_ids=inp.to(device), attention_mask=att.to(device),
                      use_cache=False)
    maxc = max(len(c) for c in c_ids)
    hs = out.last_hidden_state[:, n - 1:n - 1 + maxc]
    logp = F.log_softmax(model.lm_head(hs).float(), dim=-1)
    if not torch.isfinite(logp).all():
        raise FloatingPointError("non-finite log-probs")
    scores, mean_scores = {}, {}
    for i, (c, ct) in enumerate(zip(cands, c_ids)):
        lp = logp[i, torch.arange(len(ct), device=logp.device),
                  torch.tensor(ct, device=logp.device)]
        scores[c] = float(lp.sum())
        mean_scores[c] = float(lp.mean())
    return {"logprobs": scores, "mean_logprobs": mean_scores,
            "cand_ntok": {c: len(ct) for c, ct in zip(cands, c_ids)}}


def judge(item, scores: dict) -> dict:
    """Prediction, correctness, error type and margin from candidate scores."""
    pred = max(scores, key=scores.get)
    ans = item["answer"]
    others = [v for c, v in scores.items() if c != ans]
    off = item.get("candidate_offsets", {}).get(pred)
    if pred == ans:
        etype = "correct"
    elif off == -1:
        etype = "hop_minus_1"
    elif off == 1:
        etype = "hop_plus_1"
    else:
        etype = "unrelated"
    return {"pred": pred, "correct": pred == ans, "error_type": etype,
            "margin": scores[ans] - max(others)}


@torch.no_grad()
def greedy_answer(model, tok, enc, device="cuda", max_new_tokens=160) -> dict:
    """Free greedy generation. Llama-3.1-8B tends to reason before answering, so
    the prediction is the LAST E#### label in the text (first one also kept)."""
    from transformers import GenerationConfig
    inp = torch.tensor([enc["ids"]], device=device)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    # Fresh config: the Instruct checkpoint ships temperature/top_p sampling defaults.
    gc = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False,
                          pad_token_id=pad,
                          eos_token_id=model.generation_config.eos_token_id)
    out = model.generate(input_ids=inp, attention_mask=torch.ones_like(inp),
                         generation_config=gc)
    text = tok.decode(out[0, enc["n"]:], skip_special_tokens=True)
    labels = LABEL_RE.findall(text)
    return {"gen_text": text, "gen_pred": labels[-1] if labels else None,
            "gen_first_label": labels[0] if labels else None,
            "gen_ntokens": int(out.shape[1] - enc["n"])}


# ---------------------------------------------------------------- hook helpers
class StopForward(Exception):
    """Raised from a hook to skip the layers after the one being calibrated."""


def _hidden_from(args, kwargs):
    return args[0] if args else kwargs["hidden_states"]


class Capture:
    """Stash per-layer tensors (batch row 0) from one forward pass."""

    def __init__(self, model, layers=None):
        self.store = defaultdict(dict)
        self.handles = []
        for li, layer in enumerate(model.model.layers):
            if layers is not None and li not in layers:
                continue
            att = layer.self_attn
            self.handles.append(layer.register_forward_pre_hook(
                self._pre(li), with_kwargs=True))
            for name in ("q_proj", "k_proj", "v_proj"):
                self.handles.append(getattr(att, name).register_forward_hook(
                    self._out(li, name[0])))
            self.handles.append(att.o_proj.register_forward_pre_hook(self._zin(li)))
            self.handles.append(att.o_proj.register_forward_hook(self._out(li, "y")))

    def _pre(self, li):
        def hook(_m, args, kwargs):
            self.store[li]["h_in"] = _hidden_from(args, kwargs).detach()[0]
        return hook

    def _zin(self, li):
        def hook(_m, args):
            self.store[li]["z"] = args[0].detach()[0]
        return hook

    def _out(self, li, key):
        def hook(_m, _args, out):
            self.store[li][key] = out.detach()[0]
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()


def _rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def attention_maps(st, cos, sin, a) -> dict:
    """Recompute pre-/post-softmax attention for one layer from captured q,k,v.

    cos/sin: (n, head_dim) from the model's own rotary embedding (handles the
    Llama-3.1 rope scaling). Returns scores (H,n,n) with the causal upper
    triangle set to 0, probabilities (H,n,n) and the recomputed head output.
    """
    n = st["q"].shape[0]
    H, KV, d = a["n_heads"], a["n_kv"], a["head_dim"]
    q = st["q"].float().view(n, H, d).transpose(0, 1)
    k = st["k"].float().view(n, KV, d).transpose(0, 1)
    v = st["v"].float().view(n, KV, d).transpose(0, 1)
    q = q * cos + _rotate_half(q) * sin
    k = k * cos + _rotate_half(k) * sin
    rep = H // KV
    k = k.repeat_interleave(rep, dim=0)    # same grouping as HF repeat_kv
    v_rep = v.repeat_interleave(rep, dim=0)
    scores = (q @ k.transpose(-1, -2)) * d ** -0.5
    causal = torch.ones(n, n, dtype=torch.bool, device=scores.device).tril()
    probs = torch.softmax(scores.masked_fill(~causal, float("-inf")), dim=-1)
    z_rec = (probs @ v_rep).transpose(0, 1).reshape(n, H * d)
    return {"pre": scores.masked_fill(~causal, 0.0), "post": probs,
            "z_rec": z_rec, "v": v}


def batched_stable_rank(M: torch.Tensor, iters: int = 60) -> torch.Tensor:
    """||M||_F^2 / ||M||_2^2 for a batch (B,n,n), top eigenvalue of M M^T by
    power iteration (an eigendecomposition per head would dominate runtime)."""
    G = M @ M.transpose(-1, -2)
    fro2 = G.diagonal(dim1=-2, dim2=-1).sum(-1)
    gen = torch.Generator(device=M.device).manual_seed(0)
    v = torch.rand(G.shape[0], G.shape[1], 1, device=M.device, generator=gen) + 0.5
    for _ in range(iters):
        v = G @ v
        v = v / v.norm(dim=1, keepdim=True).clamp_min(1e-30)
    lam = (v.transpose(1, 2) @ G @ v).reshape(-1)
    return fro2 / lam.clamp_min(1e-30)


def spectrum_metrics(lam: torch.Tensor, prefix: str, norm_by: int) -> dict:
    """Stable rank, participation ratio and effective rank from eigenvalues of
    X^T X (or X X^T), i.e. squared singular values (proposal Sec. 4.7)."""
    lam = lam.double().clamp_min(0).sort(descending=True).values
    tot = lam.sum()
    if tot <= 0:
        return {f"{prefix}_srank": float("nan"), f"{prefix}_pr": float("nan"),
                f"{prefix}_erank": float("nan"), f"{prefix}_erank_norm": float("nan")}
    sig = lam.sqrt()
    p = sig / sig.sum()
    p = p[p > 0]
    erank = float(torch.exp(-(p * p.log()).sum()))
    return {f"{prefix}_srank": float(tot / lam[0]),
            f"{prefix}_pr": float(tot ** 2 / (lam ** 2).sum()),
            f"{prefix}_erank": erank,
            f"{prefix}_erank_norm": erank / norm_by}


def gram_eig(X: torch.Tensor, vectors=False):
    """Eigen-decomposition of the smaller Gram matrix of X (fp32 on GPU, with a
    float64 CPU fallback if cuSOLVER fails to converge)."""
    X = X.float()
    G = X @ X.T if X.shape[0] <= X.shape[1] else X.T @ X
    fn = torch.linalg.eigh if vectors else torch.linalg.eigvalsh
    try:
        return fn(G)
    except RuntimeError:
        res = fn(G.double().cpu())
        return tuple(t.float().to(X.device) for t in res) if vectors else \
            res.float().to(X.device)


def layer_metrics(st, maps, q_start: int) -> tuple[dict, dict]:
    """Layer-level and head-level spectral/sink metrics for one prompt."""
    y, z, h_in = st["y"].float(), st["z"].float(), st["h_in"].float()
    n, d = y.shape
    out = {}
    pre_sr = batched_stable_rank(maps["pre"])
    post_sr = batched_stable_rank(maps["post"])
    sink = maps["post"][:, 1:, 0].mean(-1)                    # (H,)
    out["pre_srank_mean"] = float(pre_sr.mean())
    out["post_srank_mean"] = float(post_sr.mean())
    out["sink_mass_mean"] = float(sink.mean())
    out["n_sink_heads"] = int((sink > 0.5).sum())
    v_norm = maps["v"].norm(dim=-1)                           # (KV, n)
    out["v0_norm_ratio"] = float((v_norm[:, 0] / v_norm[:, 1:].mean(-1)).mean())

    # Z = concatenated head outputs (input to o_proj): uncentred, as in the
    # 25-Nov plots ("post-attention, heads concatenated").
    out.update(spectrum_metrics(gram_eig(z), "z_raw", min(n, z.shape[1])))
    # Y = attention sublayer output (the intervention site).
    out.update(spectrum_metrics(gram_eig(y), "y_raw", min(n, d)))
    yc = y - y.mean(0, keepdim=True)
    lam, U = gram_eig(yc, vectors=True)
    out.update(spectrum_metrics(lam, "y_cen", min(n, d)))
    out["pos0_leverage"] = float(U[0, -1] ** 2)               # |U_{0,1}|^2
    y1 = y[1:]
    out.update(spectrum_metrics(gram_eig(y1 - y1.mean(0, keepdim=True)),
                                "y_nopos0", min(n - 1, d)))
    yq = y[q_start:]
    out.update(spectrum_metrics(gram_eig(yq - yq.mean(0, keepdim=True)),
                                "y_question", min(yq.shape[0], d)))
    resid = h_in + y
    out["y_token_norm"] = float(y.norm(dim=-1).mean())
    out["resid_token_norm"] = float(resid.norm(dim=-1).mean())
    out["y_over_resid_fro"] = float(y.norm() / resid.norm().clamp_min(1e-12))
    out["y_pos0_norm_ratio"] = float(y[0].norm() / y[1:].norm(dim=-1).mean())
    heads = {"pre_srank": pre_sr.cpu().numpy(), "post_srank": post_sr.cpu().numpy(),
             "sink_mass": sink.cpu().numpy()}
    return out, heads


def rotary(model, n, device):
    pos = torch.arange(n, device=device)[None]
    dummy = torch.zeros(1, device=device, dtype=torch.float32)
    cos, sin = model.model.rotary_emb(dummy, pos)
    return cos[0].float(), sin[0].float()


# ------------------------------------------------------------------- baseline
def run_baseline(bench_dir, out_dir, shard=0, n_shards=1, per_hop=0,
                 model_id=MODEL_ID, generate=True, n_validate=3, gen_tokens=160,
                 log=print) -> dict:
    """Unmodified-model pass over the pilot split (one shard of it)."""
    import pandas as pd
    t0 = time.time()
    device = "cuda"
    items = select_items(read_jsonl(Path(bench_dir) / "pilot.jsonl"), per_hop=per_hop)
    items = items[shard::n_shards]
    tok, model = load_model(model_id, device)
    a = arch(model)
    t_load = time.time() - t0
    log(f"[baseline {shard}/{n_shards}] {len(items)} items, model loaded in {t_load:.0f}s")

    item_rows, layer_rows, head_store = [], [], defaultdict(list)
    rope_errs, timing = [], defaultdict(float)
    cap = Capture(model)
    try:
        for j, item in enumerate(items):
            enc = encode_prompt(tok, item["prompt"])
            n = enc["n"]

            # 1. spectral pass on the prompt (no candidate tokens)
            t = time.time()
            with torch.no_grad():
                model(input_ids=torch.tensor([enc["ids"]], device=device), use_cache=False)
            cos, sin = rotary(model, n, device)
            for li in range(a["n_layers"]):
                st = cap.store[li]
                maps = attention_maps(st, cos, sin, a)
                if j < n_validate:
                    z = st["z"].float()
                    rope_errs.append(float((maps["z_rec"] - z).norm() / z.norm()))
                m, heads = layer_metrics(st, maps, enc["q_start"])
                layer_rows.append({"id": item["id"], "hop": item["hop"],
                                   "layer": li, "n_tokens": n, **m})
                for k, v in heads.items():
                    head_store[k].append(v)
                del maps
            cap.store.clear()
            torch.cuda.synchronize()
            timing["spectral_s"] += time.time() - t
            if j == n_validate - 1 and max(rope_errs) > ROPE_CHECK_TOL:
                raise RuntimeError(
                    f"recomputed attention disagrees with the model "
                    f"(max rel err {max(rope_errs):.3g}); pre/post-softmax metrics invalid")

            # 2. candidate scoring (hooks off: they would capture 8 rows)
            t = time.time()
            cap.remove()
            sc = score_candidates(model, tok, enc, item["candidates"], device)
            jd = judge(item, sc["logprobs"])
            jn = judge(item, sc["mean_logprobs"])
            timing["scoring_s"] += time.time() - t

            # 3. greedy generation (secondary accuracy)
            gen = {}
            if generate:
                t = time.time()
                gen = greedy_answer(model, tok, enc, device, max_new_tokens=gen_tokens)
                gen["gen_correct"] = gen["gen_pred"] == item["answer"]
                gen["gen_parsed"] = gen["gen_pred"] is not None
                timing["generate_s"] += time.time() - t
            cap = Capture(model)

            item_rows.append({
                "id": item["id"], "hop": item["hop"], "answer": item["answer"],
                "candidates": item["candidates"],
                "candidate_offsets": item.get("candidate_offsets"),
                "n_tokens": n, "q_start": enc["q_start"], "n_bos": enc["n_bos"],
                **jd, "correct_meannorm": jn["correct"], **sc, **gen})
            if (j + 1) % 25 == 0 or j + 1 == len(items):
                acc = np.mean([r["correct"] for r in item_rows])
                rate = (j + 1) / (time.time() - t0 - t_load)
                log(f"[baseline {shard}] {j + 1}/{len(items)} acc={acc:.3f} "
                    f"{rate:.2f} items/s")
    finally:
        cap.remove()

    out = Path(out_dir) / "baseline"
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / f"items_shard{shard:02d}.jsonl", item_rows)
    pd.DataFrame(layer_rows).to_parquet(out / f"layers_shard{shard:02d}.parquet")
    np.savez_compressed(
        out / f"heads_shard{shard:02d}.npz",
        ids=np.array([r["id"] for r in item_rows]),
        hops=np.array([r["hop"] for r in item_rows]),
        **{k: np.stack(v).reshape(len(item_rows), a["n_layers"], -1)
           for k, v in head_store.items()})
    meta = {"shard": shard, "n_shards": n_shards, "n_items": len(item_rows),
            "model": model_id, "arch": a, "env": env_info(model),
            "chat_date": CHAT_DATE, "first_prompt_text": encode_prompt(
                tok, items[0]["prompt"])["text"] if items else None,
            "rope_recompute_rel_err_max": max(rope_errs) if rope_errs else None,
            "timing_s": {"load": t_load, **timing, "total": time.time() - t0},
            "items_per_s": len(item_rows) / max(time.time() - t0 - t_load, 1e-9)}
    (out / f"meta_shard{shard:02d}.json").write_text(json.dumps(meta, indent=2))
    log(f"[baseline {shard}] done in {time.time() - t0:.0f}s")
    return meta


# ---------------------------------------------------------------- interventions
class Operator:
    """y -> y + ((y - mu) V) T V^T. T is diag(coeff) for S, (Q - I) for R."""

    def __init__(self, kind, mu, V, coeff=None, QmI=None, **info):
        self.kind, self.mu, self.V = kind, mu, V
        self.coeff, self.QmI, self.info = coeff, QmI, info

    def dz(self, z):
        return z * self.coeff if self.kind == "S" else z @ self.QmI

    def delta(self, y):
        return self.dz((y - self.mu) @ self.V) @ self.V.T

    def matrix(self):
        """d x d matrix M with y~ = mu + (y - mu) M (for the fold test)."""
        T = torch.diag(self.coeff) if self.kind == "S" else self.QmI
        return torch.eye(self.V.shape[0], device=self.V.device) + self.V @ T @ self.V.T


def collect_calibration(model, tok, items, layer_idx, keep_ids, device="cuda"):
    """fp64 running mean/covariance of Y rows at one layer; keep (Y, H_in) for a
    subset of prompts to measure delta_res. Layers after layer_idx are skipped."""
    layer = model.model.layers[layer_idx]
    d = model.config.hidden_size
    s1 = torch.zeros(d, dtype=torch.float64, device=device)
    s2 = torch.zeros(d, d, dtype=torch.float64, device=device)
    s1_pos0 = torch.zeros(d, dtype=torch.float64, device=device)
    N, cur, kept = 0, {}, []

    def pre(_m, args, kwargs):
        cur["h"] = _hidden_from(args, kwargs).detach()[0]

    def hook(_m, _a, out):
        cur["y"] = out.detach()[0]
        raise StopForward

    h1 = layer.register_forward_pre_hook(pre, with_kwargs=True)
    h2 = layer.self_attn.o_proj.register_forward_hook(hook)
    try:
        for it in items:
            enc = encode_prompt(tok, it["prompt"])
            try:
                with torch.no_grad():
                    model(input_ids=torch.tensor([enc["ids"]], device=device),
                          use_cache=False)
            except StopForward:
                pass
            y = cur["y"].double()
            s1 += y.sum(0)
            s2 += y.T @ y
            s1_pos0 += y[0]
            N += y.shape[0]
            if it["id"] in keep_ids:
                kept.append((cur["y"].float(), cur["h"].float()))
    finally:
        h1.remove()
        h2.remove()
    mu = s1 / N
    C = s2 / N - torch.outer(mu, mu)
    return {"N_rows": N, "n_prompts": len(items), "mu": mu, "C": C,
            "pos0_mean": s1_pos0 / len(items), "kept": kept}


def fit_spectral(cal, gamma, energy=0.99, sigma_floor=1e-3) -> tuple[Operator, dict]:
    """Proposal Eq. (2)-(5)."""
    C = (cal["C"] + cal["C"].T) / 2
    lam, vecs = torch.linalg.eigh(C)
    lam, vecs = lam.flip(0).clamp_min(0), vecs.flip(1)
    sig = lam.sqrt()
    cum = torch.cumsum(lam, 0) / lam.sum()
    r = int((cum < energy).sum()) + 1      # smallest r with cum[r-1] >= energy
    r = max(1, min(r, int((sig >= sigma_floor * sig[0]).sum())))
    s = sig[:r]
    c = torch.sqrt((s ** 2).sum() / (s ** (2 * gamma)).sum())
    coeff = c * s ** (gamma - 1) - 1.0
    V = vecs[:, :r]
    op = Operator("S", cal["mu"].float(), V.float().contiguous(), coeff=coeff.float(),
                  gamma=gamma, r=r, c=float(c))

    # Unit test 4: transformed calibration covariance has eigenvalues c^2 s^(2g)
    # on the subspace and preserved trace.
    M = torch.eye(C.shape[0], dtype=C.dtype, device=C.device) + V @ torch.diag(coeff) @ V.T
    C_new = M.T @ C @ M
    C_new = (C_new + C_new.T) / 2
    # Inside the subspace: V^T C_new V should be diag(c^2 s^(2 gamma)).
    sub = V.T @ C_new @ V
    got = torch.linalg.eigvalsh((sub + sub.T) / 2).flip(0)
    want = (c ** 2 * s ** (2 * gamma)).sort(descending=True).values
    all_new = torch.linalg.eigvalsh(C_new).flip(0).clamp_min(0)
    test = {"r": r, "c": float(c), "energy": energy,
            "trace_rel_err": float(abs(C_new.trace() - C.trace()) / C.trace()),
            "spectrum_rel_err": float((got - want).norm() / want.norm()),
            "top_eigs": lam[:min(64, len(lam))].tolist(),
            "srank_before": float(lam.sum() / lam[0]),
            "srank_after": float(all_new.sum() / all_new[0]),
            "erank_before": _erank(lam), "erank_after": _erank(all_new)}
    return op, test, (lam, vecs)


def _erank(lam) -> float:
    sig = lam.double().clamp_min(0).sqrt()
    p = sig / sig.sum()
    p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))


def make_rotation_base(r, seed, device):
    """Random skew-symmetric r x r matrix with spectral norm 1, so tau is the
    largest rotation angle of Q = exp(tau A)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn(r, r, generator=gen, dtype=torch.float64).to(device)
    A = (A - A.T) / 2
    return A / torch.linalg.matrix_norm(A, ord=2)


def calib_delta_res(dz_fn, kept_z, denoms) -> float:
    """Mean over calibration prompts of ||delta||_F / ||H + Y||_F. Uses
    ||dz V^T|| = ||dz|| because V has orthonormal columns."""
    vals = [float(dz_fn(z).norm() / dn) for z, dn in zip(kept_z, denoms)]
    return float(np.mean(vals))


def match_rotation(A, kept_z, denoms, target, grid=33, iters=30):
    """Find tau with mean calibration delta_res(R_tau) == target."""
    def f(tau):
        QmI = torch.linalg.matrix_exp(tau * A) - torch.eye(A.shape[0], dtype=A.dtype,
                                                           device=A.device)
        QmI = QmI.float()
        return calib_delta_res(lambda z: z @ QmI, kept_z, denoms), QmI

    taus = np.linspace(0, math.pi, grid)
    vals = [f(t)[0] for t in taus]
    hit = next((i for i, v in enumerate(vals) if v >= target), None)
    if hit == 0:
        return 0.0, 0.0, f(0.0)[1], True
    if hit is None:                       # cannot reach target: use the max
        t = float(taus[int(np.argmax(vals))])
        v, QmI = f(t)
        return t, v, QmI, False
    lo, hi = taus[hit - 1], taus[hit]
    for _ in range(iters):
        mid = (lo + hi) / 2
        if f(mid)[0] < target:
            lo = mid
        else:
            hi = mid
    v, QmI = f(hi)
    return float(hi), v, QmI, True


class InterventionHook:
    """Applies an operator to o_proj output of one layer (fp32), and records the
    per-item delta_res and off-subspace energy on the prompt tokens of row 0."""

    def __init__(self, layer, op: Operator | None, basis_op: Operator):
        self.op, self.basis = op, basis_op
        self.n, self.h, self.last = None, None, {}
        self.handles = [
            layer.register_forward_pre_hook(self._pre, with_kwargs=True),
            layer.self_attn.o_proj.register_forward_hook(self._hook)]

    def _pre(self, _m, args, kwargs):
        self.h = _hidden_from(args, kwargs).detach()

    def _hook(self, _m, _a, out):
        y = out.float()
        n = self.n
        y0, h0 = y[0, :n], self.h[0, :n].float()
        yc = y0 - self.basis.mu
        proj = (yc @ self.basis.V) @ self.basis.V.T
        self.last = {"offsub_energy": float(((yc - proj).norm() ** 2)
                                            / (yc.norm() ** 2).clamp_min(1e-12))}
        if self.op is None:
            self.last["delta_res"] = 0.0
            return None
        edited = y + self.op.delta(y)
        self.last["delta_res"] = float((edited[0, :n] - y0).norm() / (h0 + y0).norm())
        if not torch.isfinite(edited).all():
            raise FloatingPointError("non-finite edited activations")
        return edited.to(out.dtype)

    def remove(self):
        for h in self.handles:
            h.remove()


def run_intervention(bench_dir, out_dir, layer_idx, gammas=(0.5, 2.0), hops=(2,),
                     r_draws=5, per_hop=0, cal_per_hop=0, n_dres_per_hop=8,
                     model_id=MODEL_ID, log=print) -> dict:
    """Pilot S-vs-R contrast at one layer (proposal Sec. 4.2-4.4, 6.1 pilot)."""
    t0 = time.time()
    device = "cuda"
    tok, model = load_model(model_id, device)
    layer = model.model.layers[layer_idx]
    cal_items = select_items(read_jsonl(Path(bench_dir) / "calibration.jsonl"),
                             per_hop=cal_per_hop)
    keep = {it["id"] for it in select_items(cal_items, per_hop=n_dres_per_hop)}
    eval_items = select_items(read_jsonl(Path(bench_dir) / "pilot.jsonl"),
                              hops=set(hops), per_hop=per_hop)
    log(f"[layer {layer_idx}] calibration {len(cal_items)} prompts, "
        f"eval {len(eval_items)} items at hops {list(hops)}")

    cal = collect_calibration(model, tok, cal_items, layer_idx, keep, device)
    t_cal = time.time() - t0
    kept = cal["kept"]
    denoms = [float((h + y).norm()) for y, h in kept]

    summary = {"layer": layer_idx, "model": model_id, "env": env_info(model),
               "calibration_rows": cal["N_rows"], "calibration_prompts": cal["n_prompts"],
               "delta_res_prompts": len(kept), "gammas": {}, "unit_tests": {}}
    conditions = [("B", None, None, None)]
    basis_op = None
    for g in gammas:
        S, test, (lam, vecs) = fit_spectral(cal, g)
        if basis_op is None:
            basis_op = S
        kept_z = [(y - S.mu) @ S.V for y, _h in kept]
        target = calib_delta_res(S.dz, kept_z, denoms)
        ginfo = {"spectral_test": test, "S_calib_delta_res": target, "R": []}
        conditions.append((f"S_g{g:g}", S, g, None))
        A_seed = 1000 * layer_idx
        for k in range(r_draws):
            A = make_rotation_base(S.info["r"], A_seed + k, device)
            tau, achieved, QmI, ok = match_rotation(A, kept_z, denoms, target)
            R = Operator("R", S.mu, S.V, QmI=QmI, gamma=g, draw=k, tau=tau)
            # Unit test 5: R preserves the calibration spectrum.
            lam_r = lam[:S.info["r"]]
            Qd = (QmI.double() + torch.eye(QmI.shape[0], dtype=torch.float64,
                                           device=device))
            rot = Qd.T @ torch.diag(lam_r) @ Qd
            spec_err = float((torch.linalg.eigvalsh((rot + rot.T) / 2).flip(0) - lam_r)
                             .norm() / lam_r.norm())
            ginfo["R"].append({"draw": k, "tau": tau, "calib_delta_res": achieved,
                               "matched": ok, "spectrum_rel_err": spec_err})
            conditions.append((f"R_g{g:g}_d{k}", R, g, k))
        summary["gammas"][f"{g:g}"] = ginfo
        log(f"[layer {layer_idx}] gamma={g:g}: r={test['r']} c={test['c']:.3f} "
            f"delta_res(S)={target:.4f}; R taus="
            f"{[round(x['tau'], 3) for x in ginfo['R']]}")
    del kept, kept_z

    # ---- unit tests (proposal Sec. 8) ---------------------------------------
    ut = summary["unit_tests"]
    S1, _t1, _ = fit_spectral(cal, 1.0)
    probe = eval_items[:4]
    diffs = []
    for it in probe:
        enc = encode_prompt(tok, it["prompt"])
        base = score_candidates(model, tok, enc, it["candidates"], device)["logprobs"]
        hk = InterventionHook(layer, S1, basis_op)
        hk.n = enc["n"]
        try:
            ident = score_candidates(model, tok, enc, it["candidates"], device)["logprobs"]
        finally:
            hk.remove()
        diffs.append(max(abs(base[c] - ident[c]) for c in base))
    ut["gamma1_identity_max_abs_logprob_diff"] = max(diffs) if diffs else None
    ut["gamma1_identity_pass"] = bool(diffs) and max(diffs) < 1e-3
    ut["causality"] = "by construction: y~_t depends only on y_t (per-token affine map)"
    # Fold equivalence: Z (W_O^T M) + mu (I - M) == hooked output.
    S_main = conditions[1][1] if len(conditions) > 1 else S1
    enc = encode_prompt(tok, probe[0]["prompt"]) if probe else None
    if enc is not None:
      with torch.no_grad():
          cap = Capture(model, layers={layer_idx})
          try:
              with torch.no_grad():
                  model(input_ids=torch.tensor([enc["ids"]], device=device), use_cache=False)
          finally:
              cap.remove()
          z, y = cap.store[layer_idx]["z"].float(), cap.store[layer_idx]["y"].float()
          M = S_main.matrix()
          W = layer.self_attn.o_proj.weight.float()
          folded = z @ (W.T @ M) + S_main.mu @ (torch.eye(M.shape[0], device=device) - M)
          hooked = y + S_main.delta(y)
          ut["fold_rel_err"] = float((folded - hooked).norm() / hooked.norm())
          ut["fold_pass"] = ut["fold_rel_err"] < 2e-2
    ut["spectrum_and_trace"] = {k: {"trace_rel_err": v["spectral_test"]["trace_rel_err"],
                                    "spectrum_rel_err": v["spectral_test"]["spectrum_rel_err"]}
                                for k, v in summary["gammas"].items()}
    ut["R_spectrum_rel_err_max"] = max(
        (x["spectrum_rel_err"] for v in summary["gammas"].values() for x in v["R"]),
        default=None)
    log(f"[layer {layer_idx}] unit tests: {json.dumps(ut)[:400]}")

    # ---- evaluation ----------------------------------------------------------
    t_eval = time.time()
    encs = {it["id"]: encode_prompt(tok, it["prompt"]) for it in eval_items}
    records = []
    for name, op, g, draw in conditions:
        hk = InterventionHook(layer, op, basis_op)
        try:
            for it in eval_items:
                enc = encs[it["id"]]
                hk.n = enc["n"]
                sc = score_candidates(model, tok, enc, it["candidates"], device)
                jd = judge(it, sc["logprobs"])
                records.append({"layer": layer_idx, "condition": name,
                                "family": name.split("_")[0], "gamma": g, "draw": draw,
                                "id": it["id"], "hop": it["hop"], **jd, **hk.last})
        finally:
            hk.remove()
        acc = np.mean([r["correct"] for r in records if r["condition"] == name])
        dres = np.mean([r["delta_res"] for r in records if r["condition"] == name])
        log(f"[layer {layer_idx}] {name}: acc={acc:.3f} mean delta_res={dres:.4f}")

    out = Path(out_dir) / "interventions" / f"layer{layer_idx:02d}"
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "records.jsonl", records)
    summary["timing_s"] = {"calibration": t_cal, "eval": time.time() - t_eval,
                           "total": time.time() - t0}
    summary["eval_items"] = len(eval_items)
    summary["hops"] = list(hops)
    summary["r_draws"] = r_draws
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    log(f"[layer {layer_idx}] done in {time.time() - t0:.0f}s")
    return summary


# ------------------------------------------------------------ difficulty sweep
SWEEP_SEED_OFFSET = 3_000_000     # calibration 0, pilot 1M, test 2M: disjoint


def max_hop_for(facts, K, overshoot=2, min_distractor_len=2):
    """Deepest hop the generator can build with this many facts and candidates."""
    return facts - overshoot - min_distractor_len * (K - 3)


def sweep_cells(spec: str) -> list[tuple[int, int]]:
    """'8x4,12x4' -> [(8, 4), (12, 4)] (facts x candidates)."""
    return [tuple(int(v) for v in c.lower().split("x")) for c in spec.split(",") if c]


def run_sweep_cell(out_dir, facts, K, hops=(1, 2, 3, 4, 5, 6, 7), n_per_hop=100,
                   cot_per_hop=25, gen_tokens=256, overshoot=2, seed=20261126,
                   model_id=MODEL_ID, generator_dir=None, log=print) -> dict:
    """Baseline-equating sweep (proposal Sec. 6.1): unmodified model, direct
    candidate-scored accuracy on fresh items with `facts` facts and K candidates,
    plus free-generation (reasoning allowed) accuracy on the first
    `cot_per_hop` items per hop. Items use their own seed block, disjoint from
    the calibration/pilot/test splits."""
    import sys
    sys.path.insert(0, generator_dir or str(Path(__file__).parent))
    import make_controlled_hop_benchmark as G

    t0 = time.time()
    hmax = max_hop_for(facts, K, overshoot)
    hops = [h for h in hops if h <= hmax]
    if not hops:
        raise ValueError(f"facts={facts}, K={K} cannot build any hop (max {hmax})")
    items = []
    for h in hops:
        for i in range(n_per_hop):
            s = seed + SWEEP_SEED_OFFSET + (facts * 10 + K) * 100_000 + h * 10_000 + i
            it = G.make_item(s, f"sweep-f{facts}k{K}", i, h, facts, K, overshoot)
            G.validate_item(it)
            items.append(it)

    tok, model = load_model(model_id, "cuda")
    log(f"[sweep f{facts} k{K}] {len(items)} items, hops {hops}")
    rows = []
    for j, it in enumerate(items):
        enc = encode_prompt(tok, it["prompt"])
        sc = score_candidates(model, tok, enc, it["candidates"])
        row = {"facts": facts, "K": K, "id": it["id"], "hop": it["hop"],
               "n_tokens": enc["n"], **judge(it, sc["logprobs"])}
        if (j % n_per_hop) < cot_per_hop:
            g = greedy_answer(model, tok, enc, max_new_tokens=gen_tokens)
            row.update(g)
            row["gen_correct"] = g["gen_pred"] == it["answer"]
            row["gen_truncated"] = g["gen_ntokens"] >= gen_tokens
            off = it["candidate_offsets"].get(g["gen_pred"], "absent") \
                if g["gen_pred"] else "unparsed"
            row["gen_error_type"] = ("correct" if row["gen_correct"] else
                                     {-1: "hop_minus_1", 1: "hop_plus_1", None: "unrelated"}
                                     .get(off, "not_a_candidate" if off == "absent" else off))
        rows.append(row)
        if (j + 1) % 100 == 0:
            log(f"[sweep f{facts} k{K}] {j + 1}/{len(items)}")

    out = Path(out_dir) / "sweep" / f"f{facts:02d}_k{K}"
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "records.jsonl", rows)
    write_jsonl(out / "items.jsonl", items)
    meta = {"facts": facts, "K": K, "hops": hops, "n_per_hop": n_per_hop,
            "cot_per_hop": cot_per_hop, "gen_tokens": gen_tokens, "overshoot": overshoot,
            "model": model_id, "env": env_info(model), "seconds": time.time() - t0}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    acc = {h: float(np.mean([r["correct"] for r in rows if r["hop"] == h])) for h in hops}
    log(f"[sweep f{facts} k{K}] direct acc by hop {acc}  ({time.time() - t0:.0f}s)")
    return {"facts": facts, "K": K, "direct_acc": acc, "seconds": meta["seconds"]}


# ------------------------------------------------------------------------ CLI
def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("baseline")
    b.add_argument("--bench", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--shard", type=int, default=0)
    b.add_argument("--n-shards", type=int, default=1)
    b.add_argument("--per-hop", type=int, default=0, help="0 = all pilot items")
    b.add_argument("--no-generate", action="store_true")
    b.add_argument("--model", default=MODEL_ID)
    i = sub.add_parser("intervene")
    i.add_argument("--bench", required=True)
    i.add_argument("--out", required=True)
    i.add_argument("--layer", type=int, required=True)
    i.add_argument("--gammas", default="0.5,2")
    i.add_argument("--hops", default="2")
    i.add_argument("--r-draws", type=int, default=5)
    i.add_argument("--per-hop", type=int, default=0)
    i.add_argument("--cal-per-hop", type=int, default=0)
    i.add_argument("--model", default=MODEL_ID)
    a = p.parse_args()
    if a.cmd == "baseline":
        run_baseline(a.bench, a.out, a.shard, a.n_shards, a.per_hop, a.model,
                     generate=not a.no_generate)
    else:
        run_intervention(a.bench, a.out, a.layer,
                         gammas=[float(x) for x in a.gammas.split(",")],
                         hops=[int(x) for x in a.hops.split(",")],
                         r_draws=a.r_draws, per_hop=a.per_hop,
                         cal_per_hop=a.cal_per_hop, model_id=a.model)


if __name__ == "__main__":
    main()
