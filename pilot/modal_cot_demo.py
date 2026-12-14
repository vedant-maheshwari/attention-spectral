"""One-prompt walkthrough on Modal: how prefill, step-by-step (CoT), replay and
the S/R intervention fit together, for one 4-hop question from benchmark v4.

Model: meta-llama/Meta-Llama-3-8B-Instruct (same as the earlier notebook).

  source ~/Desktop/cameo/cameo/bin/activate
  cd ~/Desktop/attention/pilot
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_cot_demo.py
  # options: --item-index 0 --hop 4 --layer 14 --gammas 0.5,2 --max-new 220
  #          --model meta-llama/Llama-3.1-8B-Instruct --match-on gen|prompt|all

What it does (one A100, a few minutes):
  1. DIRECT    original v4 prompt ("Reply with only the full name"): prefill
               spectra, candidate probabilities, 12-token greedy answer.
  2. PREFILL   CoT prompt, one forward pass over the prompt: per-layer stable
               rank of pre-softmax scores, post-softmax weights, Z (heads
               concatenated, o_proj input) and Y (o_proj output). This is what
               the earlier notebook measured.
  3. LIVE CoT  greedy generation with the KV cache; while each new token is
               generated, its attention row and its Z/Y rows are recorded.
  4. REPLAY    one forward pass over prompt + generated text. Checked against
               the live recording (same numbers up to bf16 rounding).
  5. STEPS     the CoT is split into "Step k:" lines; each step is checked
               against the true path; spectra are computed per step.
  6. INTERVENE S (spectral reshaping, gamma) and R (rotation) at one layer,
               fitted on 28 calibration prompts plus the model's own CoT for
               each; R's tau matched to S on per-token delta_res over
               generated tokens; the sink token (position 0) is excluded and
               never edited. Applied to every other token, prompt and
               generated: direct answer, CoT steps, per-token delta_res,
               per-step spectra.

Outputs go to ./runs/cot_demo_<timestamp>/ (REPORT.md, figures, results.json).
"""
from __future__ import annotations

import io
import json
import tarfile
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent / "benchmark_v4" / "data"
MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"

app = modal.App("attention-cot-demo")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "transformers==5.24.1", "accelerate", "numpy", "matplotlib")
    .env({"PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"})
)
hf_cache = modal.Volume.from_name("huggingface_cache", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")

DIRECT_SUFFIX = " Reply with only the person's full name.\nAnswer:"
COT_SUFFIX = (
    " Work it out step by step. Resolve one relation per line, starting from the "
    "innermost one, in exactly this format:\n"
    "Step 1: The <relation> of <person> is <person>.\n"
    "Step 2: ...\n"
    "Finish with a final line: Answer: <full name>"
)


@app.function(image=image, gpu="A100", timeout=60 * 60, secrets=[hf_secret],
              volumes={"/root/.cache/huggingface": hf_cache})
def run_demo(item: dict, cal_items: list[dict], layer: int, gammas: list[float],
             max_new: int, detail_layers: list[int], win: int = 12,
             model_id: str = MODEL_ID, match_on: str = "gen",
             cal_gen: bool = True) -> bytes:
    import math
    import re

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    out = Path("/tmp/demo")
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    torch.manual_seed(0)

    # ------------------------------------------------------------ attention probe
    # Same recomputation as the earlier notebook: pre-softmax scores and
    # post-softmax weights per head, for prefill (many queries) and decode (1 query).
    ST = {"rec": None}

    def probe(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
        n_rep = query.shape[1] // key.shape[1]
        key = key.repeat_interleave(n_rep, 1)
        value = value.repeat_interleave(n_rep, 1)
        scores = torch.matmul(query, key.transpose(2, 3)) * scaling
        q_len, k_len = scores.shape[-2:]
        causal = torch.ones(q_len, k_len, dtype=torch.bool, device=scores.device).tril(k_len - q_len)
        neg = torch.finfo(scores.dtype).min
        masked = scores.masked_fill(~causal, neg)
        if attention_mask is not None:
            m = attention_mask[:, :, :, :k_len]
            masked = masked.masked_fill(~m, neg) if m.dtype == torch.bool else masked + m
        w = torch.softmax(masked, -1, dtype=torch.float32).to(query.dtype)
        o = torch.matmul(w, value)
        if ST["rec"] is not None:
            ST["rec"](module.layer_idx, scores[0].float().masked_fill(~causal, 0.0), w[0].float())
        return o.transpose(1, 2).contiguous(), w

    AttentionInterface.register("probe", probe)
    try:
        from transformers import AttentionMaskInterface
        from transformers.masking_utils import eager_mask
        AttentionMaskInterface.register("probe", eager_mask)
    except Exception:
        pass

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, attn_implementation="probe").to(dev).eval()
    NL = model.config.num_hidden_layers
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>")}
    layers = model.model.layers

    # ------------------------------------------------------------ metrics
    def log(msg):
        print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)

    def srank_heads(M):
        """(heads, rows, cols) -> mean over heads of stable rank, rows centred."""
        if M.shape[1] < 2 or not torch.isfinite(M).all():
            return float("nan")
        M = M - M.mean(1, keepdim=True)
        s = torch.linalg.svdvals(M)
        return float(((s ** 2).sum(-1) / (s[:, 0] ** 2).clamp_min(1e-30)).mean())

    def srank(X):
        if X.shape[0] < 2 or not torch.isfinite(X).all():
            return float("nan")
        X = X.float() - X.float().mean(0, keepdim=True)
        s = torch.linalg.svdvals(X)
        return float((s ** 2).sum() / (s[0] ** 2).clamp_min(1e-30))

    def erank(X):
        if X.shape[0] < 2 or not torch.isfinite(X).all():
            return float("nan")
        X = X.float() - X.float().mean(0, keepdim=True)
        s = torch.linalg.svdvals(X)
        p = s / s.sum().clamp_min(1e-30)
        p = p[p > 0]
        return float(torch.exp(-(p * p.log()).sum()))

    # ------------------------------------------------------------ prompts
    base = item["prompt"]
    assert base.endswith(DIRECT_SUFFIX)
    direct_prompt = base
    cot_prompt = base[: -len(DIRECT_SUFFIX)] + COT_SUFFIX

    def chat(p):
        return tok.apply_chat_template([{"role": "user", "content": p}],
                                       tokenize=False, add_generation_prompt=True)

    def encode(p):
        text = chat(p)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return text, enc["input_ids"], enc["offset_mapping"]

    def char_to_tokens(offsets, c0, c1):
        return [i for i, (a, b) in enumerate(offsets) if b > c0 and a < c1]

    people = sorted({f["a"] for f in item["facts"]} | {f["b"] for f in item["facts"]})
    chain, rels, hop = item["target_chain"], item["relation_path"], item["hop"]

    def names_in(text):
        hits = [(m.start(), p) for p in people for m in re.finditer(re.escape(p), text)]
        return [p for _, p in sorted(hits)]

    # ------------------------------------------------------------ hooks for Z / Y
    zy = {"mode": None}
    PRE, LIVE, REP = {}, {}, {}

    def make_zy_hook(L):
        def hook(_m, inputs, output):
            mode = zy["mode"]
            if mode is None:
                return
            Z, Y = inputs[0][0].float(), output[0].float()
            if mode == "prefill":
                PRE[zy["key"]]["Z"][L] = srank(Z)
                PRE[zy["key"]]["Y"][L] = srank(Y)
                PRE[zy["key"]]["Yer"][L] = erank(Y)
            elif mode == "live":
                LIVE["Z"][L].append(Z[0].cpu())
                LIVE["Y"][L].append(Y[0].cpu())
            elif mode == "replay":
                REP["Yrows"][L] = Y.cpu()
                REP["Zrows"][L] = Z.cpu()
        return hook

    zy_handles = [layers[L].self_attn.o_proj.register_forward_hook(make_zy_hook(L))
                  for L in range(NL)]

    def rec_prefill(L, S, A):
        PRE[zy["key"]]["pre"][L] = srank_heads(S)
        PRE[zy["key"]]["post"][L] = srank_heads(A)

    def rec_live(L, S, A):
        if L in detail_layers:
            LIVE["A"][L].append(A[:, 0, :].half().cpu())

    def new_pre(key):
        PRE[key] = {k: [float("nan")] * NL for k in ("pre", "post", "Z", "Y", "Yer")}

    # ------------------------------------------------------------ generation
    @torch.no_grad()
    def generate(ids, n_new, live=False, prefill_key=None):
        if prefill_key:
            new_pre(prefill_key)
            zy.update(mode="prefill", key=prefill_key)
            ST["rec"] = rec_prefill
        o = model(input_ids=torch.tensor([ids], device=dev), use_cache=True)
        past = o.past_key_values
        gen = [int(o.logits[0, -1].argmax())]
        zy["mode"] = "live" if live else None
        ST["rec"] = rec_live if live else None
        while len(gen) < n_new and gen[-1] not in eos:
            o = model(input_ids=torch.tensor([[gen[-1]]], device=dev),
                      past_key_values=past, use_cache=True)
            past = o.past_key_values
            gen.append(int(o.logits[0, -1].argmax()))
        zy["mode"], ST["rec"] = None, None
        return gen

    def token_ends(gen):
        return [len(tok.decode(gen[: i + 1], skip_special_tokens=True)) for i in range(len(gen))]

    def parse_cot(gen):
        """Steps with token spans (indices into gen) and correctness."""
        text = tok.decode(gen, skip_special_tokens=True)
        ends = token_ends(gen)
        starts = [0] + ends[:-1]

        def span(c0, c1):
            return [i for i in range(len(gen)) if ends[i] > c0 and starts[i] < c1]

        steps = []
        for m in re.finditer(r"Step\s*(\d+)\s*:[^\n]*", text):
            k = int(m.group(1))
            ns = names_in(m.group(0))
            pred = ns[-1] if ns else None
            want = chain[k] if 1 <= k <= len(chain) - 1 else None
            steps.append({"k": k, "text": m.group(0).strip(), "pred": pred, "want": want,
                          "correct": pred is not None and pred == want and k <= hop,
                          "tokens": span(m.start(), m.end())})
        am = list(re.finditer(r"Answer\s*:[^\n]*", text))
        ans = None
        if am:
            ns = names_in(am[-1].group(0))
            ans = {"text": am[-1].group(0).strip(), "pred": ns[0] if ns else None,
                   "tokens": span(am[-1].start(), am[-1].end())}
            ans["correct"] = ans["pred"] == item["answer"]
        return text, steps, ans

    # ------------------------------------------------------------ 1. DIRECT
    d_text, d_ids, _ = encode(direct_prompt)
    cand = item["candidates"]
    first_tok = {c: tok(c, add_special_tokens=False)["input_ids"][0] for c in cand}

    @torch.no_grad()
    def direct_eval():
        o = model(input_ids=torch.tensor([d_ids], device=dev), use_cache=False)
        lp = torch.log_softmax(o.logits[0, -1].float(), -1)
        v = torch.tensor([float(lp[first_tok[c]]) for c in cand])
        probs = torch.softmax(v, 0).tolist()
        g = generate(d_ids, 12)
        reply = tok.decode(g, skip_special_tokens=True).strip()
        ns = names_in(reply)
        return {"probs": dict(zip(cand, probs)),
                "pred_scored": cand[int(np.argmax(probs))],
                "reply": reply, "reply_pred": ns[0] if ns else None}

    zy.update(mode="prefill", key="direct")
    new_pre("direct")
    ST["rec"] = rec_prefill
    with torch.no_grad():
        model(input_ids=torch.tensor([d_ids], device=dev), use_cache=False)
    zy["mode"], ST["rec"] = None, None
    direct_B = direct_eval()
    print("direct:", direct_B["reply"], flush=True)

    # ------------------------------------------------------------ 2+3. PREFILL + LIVE CoT
    c_text, c_ids, c_off = encode(cot_prompt)
    P = len(c_ids)
    LIVE.update({"Z": {L: [] for L in range(NL)}, "Y": {L: [] for L in range(NL)},
                 "A": {L: [] for L in detail_layers}})
    gen = generate(c_ids, max_new, live=True, prefill_key="cot")
    cot_text, steps, answer = parse_cot(gen)
    print(cot_text, flush=True)
    log(f"CoT done: {len(gen)} tokens; starting replay")
    n_live = len(LIVE["Y"][0])          # = len(gen) - 1 (last token never fed back)

    # fact-line token spans in the CoT prompt
    fact_lines = cot_prompt.split("Facts:\n", 1)[1].split("\n\nQuestion:", 1)[0].split("\n")
    fact_tok, pos = [], c_text.index("Facts:\n")
    for line in fact_lines:
        c0 = c_text.index(line, pos)
        pos = c0 + len(line)
        fact_tok.append(char_to_tokens(c_off, c0, pos))
    path_fact = []
    for k in range(hop + 2):
        a, r = chain[k], (rels + item["overshoot_relations"])[k]
        path_fact.append(next(i for i, f in enumerate(item["facts"]) if f["a"] == a and f["rel"] == r))
    qc0 = c_text.index("Question:")
    q_tokens = char_to_tokens(c_off, qc0, c_text.index("Work it out"))

    # ------------------------------------------------------------ 4+5. REPLAY + STEPS
    segs = {"question": q_tokens}
    for s in steps:
        segs[f"step{s['k']}"] = [P + i for i in s["tokens"]]
    if answer:
        segs["answer"] = [P + i for i in answer["tokens"]]
    segs = {k: v for k, v in segs.items() if len(v) >= 2}
    REP.update({"Yrows": {}, "Zrows": {}, "seg_full": {}, "seg_win": {}, "factatt": {},
                "A": {}})
    for name in segs:
        REP["seg_full"][name] = {k: [float("nan")] * NL for k in ("pre", "post", "Z", "Y", "Yer")}
        REP["seg_win"][name] = {k: [float("nan")] * NL for k in ("pre", "post", "Z", "Y", "Yer")}

    def rec_replay(L, S, A):
        for name, rows in segs.items():
            r0, r1 = rows[0], rows[-1] + 1
            w0 = max(r0, r1 - win)
            REP["seg_full"][name]["pre"][L] = srank_heads(S[:, r0:r1, :r1])
            REP["seg_full"][name]["post"][L] = srank_heads(A[:, r0:r1, :r1])
            REP["seg_win"][name]["pre"][L] = srank_heads(S[:, w0:r1, :r1])
            REP["seg_win"][name]["post"][L] = srank_heads(A[:, w0:r1, :r1])
        Ag = A[:, P:, :].mean(0)                               # (G, T) head mean
        REP["factatt"][L] = torch.stack([Ag[:, t].sum(-1) for t in fact_tok], -1).cpu().numpy()
        if L in detail_layers:
            REP["A"][L] = A[:, P:, :].half().cpu()

    full = c_ids + gen
    zy["mode"] = "replay"
    ST["rec"] = rec_replay
    with torch.no_grad():
        o = model(input_ids=torch.tensor([full], device=dev), use_cache=False)
    zy["mode"], ST["rec"] = None, None
    log("replay forward done; computing segment metrics")
    replay_argmax = o.logits[0, P - 1:-1].argmax(-1).tolist()
    argmax_agree = float(np.mean([a == b for a, b in zip(replay_argmax, gen)]))
    del o
    for name, rows in segs.items():
        r0, r1 = rows[0], rows[-1] + 1
        w0 = max(r0, r1 - win)
        for L in range(NL):
            Y, Z = REP["Yrows"][L], REP["Zrows"][L]
            for store, a in ((REP["seg_full"], r0), (REP["seg_win"], w0)):
                store[name]["Y"][L] = srank(Y[a:r1])
                store[name]["Z"][L] = srank(Z[a:r1])
                store[name]["Yer"][L] = erank(Y[a:r1])

    # live vs replay equivalence
    eq = {"y_rel_err": [], "att_max_abs": {}}
    for L in range(NL):
        live_Y = torch.stack(LIVE["Y"][L])                 # rows for gen[0..n_live-1]
        rep_Y = REP["Yrows"][L][P:P + n_live]
        eq["y_rel_err"].append(float((live_Y - rep_Y).norm() / rep_Y.norm()))
    scatter = {}
    for L in detail_layers:
        diffs, xs, ys = [], [], []
        for i in range(n_live):
            lv = LIVE["A"][L][i].float()                       # (H, P+i+1)
            rp = REP["A"][L][:, i, :lv.shape[1]].float()
            diffs.append(float((lv - rp).abs().max()))
            if i % 3 == 0:
                xs.append(rp.flatten()[::7])
                ys.append(lv.flatten()[::7])
        eq["att_max_abs"][L] = max(diffs)
        scatter[L] = (torch.cat(xs).numpy(), torch.cat(ys).numpy())

    # sliding-window Y stable rank over the generation (live rows)
    slide = {}
    for L in detail_layers:
        rows = torch.cat([REP["Yrows"][L][P - win:P], torch.stack(LIVE["Y"][L])])
        slide[L] = [srank(rows[i - win + 1:i + 1]) for i in range(win - 1, rows.shape[0])]

    log("live-vs-replay and sliding window done; calibrating operator")
    # ------------------------------------------------------------ 6. INTERVENTIONS
    class StopForward(Exception):
        pass

    def hidden_from(args, kwargs):
        return args[0] if args else kwargs["hidden_states"]

    # Calibration (fixed matching):
    #  * each calibration prompt is run through the model's own greedy CoT, so the
    #    covariance and the delta_res matching include generated tokens, the
    #    tokens the operator will actually act on during reasoning;
    #  * position 0 (the attention-sink token, huge norm) is left out of the
    #    covariance and the matching, and is never edited;
    #  * delta_res is the per-token ratio ||dy_t|| / ||h_t + y_t||, averaged over
    #    tokens, and R's tau is matched on the generated tokens (match_on="gen").
    cur = {}
    s1 = torch.zeros(model.config.hidden_size, dtype=torch.float64, device=dev)
    s2 = torch.zeros(model.config.hidden_size, model.config.hidden_size,
                     dtype=torch.float64, device=dev)
    Nrows, cal_Y, cal_H, cal_G, cal_ntok = 0, [], [], [], []

    def cal_pre(_m, args, kwargs):
        cur["h"] = hidden_from(args, kwargs).detach()[0].float()

    def cal_hook(_m, _a, o):
        cur["y"] = o.detach()[0].float()
        raise StopForward

    for j, it in enumerate(cal_items):
        ids = encode(it["prompt"][: -len(DIRECT_SUFFIX)] + COT_SUFFIX)[1]
        g = [t for t in generate(ids, max_new) if t not in eos] if cal_gen else []
        seq = ids + g
        hp = layers[layer].register_forward_pre_hook(cal_pre, with_kwargs=True)
        hc = layers[layer].self_attn.o_proj.register_forward_hook(cal_hook)
        try:
            with torch.no_grad():
                model(input_ids=torch.tensor([seq], device=dev), use_cache=False)
        except StopForward:
            pass
        finally:
            hp.remove()
            hc.remove()
        y, h = cur["y"][1:], cur["h"][1:]                  # drop position 0
        is_gen = torch.zeros(y.shape[0], dtype=torch.bool, device=dev)
        is_gen[len(ids) - 1:] = True
        yd = y.double()
        s1 += yd.sum(0)
        s2 += yd.T @ yd
        Nrows += y.shape[0]
        cal_Y.append(y)
        cal_H.append(h)
        cal_G.append(is_gen)
        cal_ntok.append(len(g))
        if (j + 1) % 8 == 0:
            log(f"calibration {j + 1}/{len(cal_items)} (mean CoT {np.mean(cal_ntok):.0f} tokens)")
    Ycal, Hcal, Gcal = torch.cat(cal_Y), torch.cat(cal_H), torch.cat(cal_G)
    denom = (Hcal + Ycal).norm(dim=-1)
    del cal_Y, cal_H
    log(f"calibration rows: {Nrows} ({int(Gcal.sum())} generated); eigendecomposition")
    mu = s1 / Nrows
    C = s2 / Nrows - torch.outer(mu, mu)
    C = (C + C.T) / 2
    lam, vecs = torch.linalg.eigh(C)
    lam, vecs = lam.flip(0).clamp_min(0), vecs.flip(1)
    sig = lam.sqrt()
    cum = torch.cumsum(lam, 0) / lam.sum()
    r = int((cum < 0.99).sum()) + 1
    r = max(1, min(r, int((sig >= 1e-3 * sig[0]).sum())))
    V = vecs[:, :r].float().contiguous()
    muf = mu.float()

    def delta(op, y):
        z = (y - muf) @ V
        dz = z * op["coeff"] if op["kind"] == "S" else z @ op["QmI"]
        return dz @ V.T

    def tok_dres(op):
        return delta(op, Ycal).norm(dim=-1) / denom

    def cal_dres(op, which=None):
        d = tok_dres(op)
        which = which or match_on
        if which == "gen" and Gcal.any():
            return float(d[Gcal].mean())
        if which == "prompt":
            return float(d[~Gcal].mean())
        return float(d.mean())

    gen_ = torch.Generator().manual_seed(1)
    Abase = torch.randn(r, r, generator=gen_, dtype=torch.float64).to(dev)
    Abase = (Abase - Abase.T) / 2
    Abase = Abase / torch.linalg.matrix_norm(Abase, ord=2)

    def rot(tau):
        return {"kind": "R", "QmI": (torch.linalg.matrix_exp(tau * Abase)
                                     - torch.eye(r, dtype=torch.float64, device=dev)).float()}

    ops = {"B": None}
    op_info = {"layer": layer, "r": r, "n_cal_prompts": len(cal_items), "N_rows": Nrows,
               "N_generated_rows": int(Gcal.sum()), "match_on": match_on,
               "position0": "excluded from covariance and matching; never edited"}
    for g in gammas:
        s = sig[:r]
        c = torch.sqrt((s ** 2).sum() / (s ** (2 * g)).sum())
        S = {"kind": "S", "coeff": (c * s ** (g - 1) - 1).float()}
        target = cal_dres(S)
        lo, hi = 0.0, math.pi
        if cal_dres(rot(hi)) < target:
            tau = hi
        else:
            for _ in range(30):
                mid = (lo + hi) / 2
                if cal_dres(rot(mid)) < target:
                    lo = mid
                else:
                    hi = mid
            tau = hi
        R = rot(tau)
        log(f"gamma={g:g}: r={r}, tau={tau:.4f}")
        ops[f"S{g:g}"], ops[f"R{g:g}"] = S, R
        op_info[f"gamma={g:g}"] = {
            "c": float(c), "tau": tau, "target": target,
            "S_prompt": cal_dres(S, "prompt"), "S_gen": cal_dres(S, "gen"),
            "R_prompt": cal_dres(R, "prompt"), "R_gen": cal_dres(R, "gen")}
    print("operators:", json.dumps(op_info), flush=True)

    Ld = min(layer + 4, NL - 1)
    q_w0 = max(q_tokens[0], q_tokens[-1] + 1 - win)

    class Interv:
        def __init__(self, op):
            self.op, self.h = op, None
            self.reset()
            self.hs = [layers[layer].register_forward_pre_hook(self.pre, with_kwargs=True),
                       layers[layer].self_attn.o_proj.register_forward_hook(self.hook),
                       layers[Ld].self_attn.o_proj.register_forward_hook(self.down)]

        def reset(self):
            self.rows, self.dres, self.down_rows = [], [], []

        def pre(self, _m, args, kwargs):
            self.h = hidden_from(args, kwargs).detach()[0].float()

        def hook(self, _m, _a, o):
            y = o[0].float()
            d = torch.zeros_like(y) if self.op is None else delta(self.op, y)
            if y.shape[0] > 1:                 # prefill: leave the sink token alone
                d[0] = 0
            e = y + d
            self.dres.extend((d.norm(dim=-1) / (self.h + y).norm(dim=-1)).tolist())
            self.rows.append(e.cpu())
            if self.op is None:
                return None
            return e.unsqueeze(0).to(o.dtype)

        def down(self, _m, _a, o):
            self.down_rows.append(o[0].float().cpu())

        def remove(self):
            for h in self.hs:
                h.remove()

    for h in zy_handles:
        h.remove()
    cond = {}
    for name, op in ops.items():
        iv = Interv(op)
        de = direct_eval()
        iv.reset()
        g = generate(c_ids, max_new)
        txt, st, an = parse_cot(g)
        E, D = torch.cat(iv.rows), torch.cat(iv.down_rows)
        per_step = []
        for s in st:
            rows = [P + i for i in s["tokens"] if P + i < E.shape[0]]
            if len(rows) < 2:
                continue
            r1 = rows[-1] + 1
            w0 = max(rows[0], r1 - win)
            per_step.append({"k": s["k"], "Y_L": srank(E[w0:r1]), "Y_Ld": srank(D[w0:r1])})
        cond[name] = {"direct": de, "cot_text": txt, "steps": st, "answer": an,
                      "dres_tokens": iv.dres, "n_prompt": P, "per_step": per_step,
                      "q_Y_L": srank(E[q_w0:q_tokens[-1] + 1]),
                      "q_Y_Ld": srank(D[q_w0:q_tokens[-1] + 1])}
        iv.remove()
        print(f"[{name}] direct={de['reply']!r} answer={an and an['pred']}", flush=True)

    log("conditions done; plotting")
    # ============================================================ FIGURES
    plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight", "axes.grid": True,
                         "grid.alpha": 0.3, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 9})
    seg_names = list(segs)
    seg_colors = {n: c for n, c in zip(seg_names, plt.get_cmap("viridis")(
        np.linspace(0, 0.9, max(len(seg_names), 2))))}
    seg_colors["question"] = "black"

    # Fig 1: the question, the true path, the lures, the CoT
    fig = plt.figure(figsize=(13, 7.5))
    ax = fig.add_axes([0.02, 0.55, 0.96, 0.42])
    ax.axis("off")
    xs = np.linspace(0.05, 0.95, hop + 3)
    full_rels = rels + item["overshoot_relations"]
    for i, (x, p) in enumerate(zip(xs, chain)):
        role = item["candidate_roles"].get(p, "")
        col = {"answer": "#2e7d32", "hop_minus_1": "#ef6c00", "hop_plus_1": "#c62828"}.get(role, "#1565c0")
        alpha = 1.0 if i <= hop else 0.45
        ax.text(x, 0.7, p.replace(" ", "\n"), ha="center", va="center", fontsize=9, alpha=alpha,
                bbox=dict(boxstyle="round", fc="white", ec=col, lw=2, alpha=alpha))
        if role:
            ax.text(x, 0.42, role, ha="center", fontsize=8, color=col)
        if i < len(chain) - 1:
            ax.annotate("", xy=(xs[i + 1] - 0.045, 0.7), xytext=(x + 0.045, 0.7),
                        arrowprops=dict(arrowstyle="->", color="grey" if i >= hop else "black"))
            ax.text((x + xs[i + 1]) / 2, 0.8, full_rels[i], ha="center", fontsize=8,
                    color="grey" if i >= hop else "black")
    ax.text(0.0, 1.0, f"Q ({hop} hops): {item['question']}", fontsize=11, weight="bold",
            transform=ax.transAxes, va="top")
    lures = [f"{c} ({r})" for c, r in item["candidate_roles"].items()
             if r in ("wrong_branch", "parallel", "random")]
    ax.text(0.0, 0.18, "Other lures among the 8 choices: " + ", ".join(lures),
            fontsize=8, transform=ax.transAxes)
    ax.text(0.0, 0.05, f"Direct answer (no reasoning): '{direct_B['reply']}'  "
            f"-> {'correct' if direct_B['reply_pred'] == item['answer'] else 'wrong'}",
            fontsize=9, transform=ax.transAxes)
    ax2 = fig.add_axes([0.02, 0.02, 0.96, 0.5])
    ax2.axis("off")
    lines = ["Step-by-step output (greedy):", ""]
    for s in steps:
        mark = "OK " if s["correct"] else "X  "
        lines.append(f"{mark}{s['text']}" + ("" if s["correct"] else
                     "   [extra step past the question]" if s["k"] > hop else f"   [expected: {s['want']}]"))
    if answer:
        lines.append(("OK " if answer["correct"] else "X  ") + answer["text"])
    ax2.text(0, 1, "\n".join(lines), family="monospace", fontsize=9, va="top")
    fig.savefig(out / "fig1_question_and_cot.png")
    plt.close(fig)

    # Fig 2: prefill spectra (direct vs CoT prompt)
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.4))
    for a, k, t in zip(axs, ("pre", "post", "Z", "Y"),
                       ("pre-softmax scores", "post-softmax weights",
                        "Z (heads concat)", "Y = o_proj(Z)")):
        for key, ls in (("direct", "--"), ("cot", "-")):
            a.plot(PRE[key][k], ls, marker=".", label=f"{key} prompt")
        a.set(title=f"Prefill: stable rank of {t}", xlabel="layer")
    axs[0].legend()
    fig.suptitle("PREFILL: one forward pass over the prompt, before any answer token "
                 "(what the earlier notebook measured)", x=0.01, ha="left")
    fig.savefig(out / "fig2_prefill.png")
    plt.close(fig)

    # Fig 3: where each generated token attends among the 48 facts
    bands = [(0, 9), (10, 20), (21, NL - 1)]
    G = REP["factatt"][0].shape[0]
    gen_labels = [tok.decode([t]).replace("\n", "\\n") for t in gen]
    fig, axs = plt.subplots(1, 3, figsize=(18, max(6, G * 0.11)), sharey=True)
    for a, (l0, l1) in zip(axs, bands):
        M = np.mean([REP["factatt"][L] for L in range(l0, l1 + 1)], 0)
        M = M / M.sum(1, keepdims=True).clip(1e-9)
        a.imshow(M, aspect="auto", cmap="magma", interpolation="nearest")
        a.set(title=f"layers {l0}-{l1}: share of fact-attention per fact line",
              xlabel="fact line (coloured = true path facts, step k)")
        for k, fi in enumerate(path_fact[:hop]):
            a.axvline(fi, color=plt.get_cmap("tab10")(k), lw=1.2, alpha=0.8)
            a.text(fi, -1, f"s{k + 1}", color=plt.get_cmap("tab10")(k), ha="center", fontsize=8)
        for s in steps:
            if s["tokens"]:
                a.axhline(s["tokens"][0] - 0.5, color="cyan", lw=0.6)
    axs[0].set_yticks(range(G))
    axs[0].set_yticklabels(gen_labels[:G], fontsize=5)
    axs[0].set_ylabel("generated token")
    fig.suptitle("STEP BY STEP: while writing step k, does the model look at the fact for step k? "
                 "(head-averaged attention, from the replay pass)", x=0.01, ha="left")
    fig.savefig(out / "fig3_fact_attention.png")
    plt.close(fig)

    # Fig 4: live recording == replay
    fig, axs = plt.subplots(1, len(detail_layers) + 1, figsize=(4.2 * (len(detail_layers) + 1), 3.6))
    for a, L in zip(axs, detail_layers):
        x, y = scatter[L]
        a.scatter(x, y, s=1, alpha=0.3)
        a.plot([0, 1], [0, 1], "r--", lw=0.8)
        a.set(title=f"layer {L}: attention weights\nmax |live - replay| = {eq['att_max_abs'][L]:.2e}",
              xlabel="replay pass", ylabel="recorded live during generation",
              xscale="symlog", yscale="symlog")
    axs[-1].bar(range(NL), eq["y_rel_err"])
    axs[-1].set(title=f"Y rows: relative difference per layer\n"
                f"replay argmax = generated token for {argmax_agree:.0%} of tokens",
                xlabel="layer", ylabel="||Y_live - Y_replay|| / ||Y||")
    fig.suptitle("LIVE vs REPLAY: recording during generation and one pass afterwards give the same "
                 "activations (differences are bf16 rounding)", x=0.01, ha="left")
    fig.savefig(out / "fig4_live_vs_replay.png")
    plt.close(fig)

    # Fig 5: per-step spectra (fixed window and full span)
    for store, tag, fname in ((REP["seg_win"], f"last {win} tokens of each segment", "fig5_step_spectra_window.png"),
                              (REP["seg_full"], "full segment (token counts differ!)", "fig5b_step_spectra_full.png")):
        fig, axs = plt.subplots(1, 4, figsize=(16, 3.6))
        for a, k, t in zip(axs, ("pre", "post", "Z", "Y"),
                           ("pre-softmax", "post-softmax", "Z", "Y")):
            for name in seg_names:
                ok = next((s["correct"] for s in steps if f"step{s['k']}" == name), None)
                lab = name + ("" if ok is None else (" ok" if ok else " WRONG")) + f" ({len(segs[name])} tok)"
                a.plot(store[name][k], marker=".", ms=3, color=seg_colors[name], label=lab,
                       ls="-" if ok is not False else ":")
            a.set(title=f"{t} stable rank", xlabel="layer")
        axs[-1].legend(fontsize=7)
        fig.suptitle(f"PER STEP: spectra of the tokens of each reasoning step ({tag})", x=0.01, ha="left")
        fig.savefig(out / fname)
        plt.close(fig)

    # Fig 6: sliding-window Y stable rank through the generation
    fig, axs = plt.subplots(len(detail_layers), 1, figsize=(14, 2.6 * len(detail_layers)), sharex=True)
    axs = np.atleast_1d(axs)
    for a, L in zip(axs, detail_layers):
        a.plot(range(len(slide[L])), slide[L], color="k", lw=1)
        for s in steps:
            if s["tokens"]:
                a.axvspan(s["tokens"][0] + 1, s["tokens"][-1] + 2,
                          color="tab:green" if s["correct"] else "tab:red", alpha=0.15)
                a.text(s["tokens"][0] + 1, a.get_ylim()[1], f"step {s['k']}", fontsize=7, va="top")
        a.set(ylabel=f"L{L} Y srank\n(window {win})")
    axs[-1].set_xlabel("window end: 0 = last prompt token, i+1 = generated token i")
    fig.suptitle("STEP BY STEP, continuous view: Y stable rank over a sliding window of the last "
                 f"{win} tokens (green = correct step, red = wrong)", x=0.01, ha="left")
    fig.savefig(out / "fig6_sliding_window.png")
    plt.close(fig)

    # Fig 7: intervention
    names = list(cond)
    fig, axs = plt.subplots(2, 2, figsize=(15, 9))
    a = axs[0, 0]
    for i, n in enumerate(names):
        if n == "B":
            continue
        d = cond[n]["dres_tokens"]
        col = plt.get_cmap("tab10")(i)
        a.plot(range(1, len(d)), d[1:], lw=0.7, color=col, label=n)
        a.hlines(np.mean(d[P:]) if len(d) > P else np.nan, P, len(d), color=col, ls="--", lw=1.2)
    for g in gammas:
        a.axhline(op_info[f"gamma={g:g}"]["target"], color="grey", ls=":", lw=1)
    a.axvline(P, color="k", ls="--", lw=0.8)
    a.text(P, a.get_ylim()[1], " generation starts", fontsize=8, va="top")
    a.set(title=f"delta_res per token at layer {layer} (dashed = mean over generated tokens, "
                f"dotted = calibration target)",
          xlabel="token position", ylabel="||Δy|| / ||h + y||")
    a.legend(fontsize=7)
    a = axs[0, 1]
    ks = list(range(1, hop + 1))
    grid = np.full((len(names), hop + 2), np.nan)
    for i, n in enumerate(names):
        for s in cond[n]["steps"]:
            if 1 <= s["k"] <= hop:
                grid[i, s["k"] - 1] = 1.0 if s["correct"] else 0.0
        an = cond[n]["answer"]
        grid[i, hop] = np.nan if an is None else float(an["correct"])
        grid[i, hop + 1] = float(cond[n]["direct"]["reply_pred"] == item["answer"])
    a.imshow(grid, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    a.set_xticks(range(hop + 2))
    a.set_xticklabels([f"step {k}" for k in ks] + ["CoT answer", "direct"])
    a.set_yticks(range(len(names)))
    a.set_yticklabels(names)
    a.grid(False)
    a.set_title("correct (green) / wrong (red) / missing (white) per condition")
    a = axs[1, 0]
    w = 0.8 / len(names)
    for i, n in enumerate(names):
        pr = cond[n]["direct"]["probs"]
        a.bar(np.arange(len(cand)) + i * w, [pr[c] for c in cand], w, label=n)
    a.set_xticks(np.arange(len(cand)) + 0.4)
    a.set_xticklabels([f"{c}\n({item['candidate_roles'][c]})" for c in cand], fontsize=7)
    a.set(title="DIRECT answer: probability over the 8 choices (first token)", ylabel="p")
    a.legend(fontsize=7)
    a = axs[1, 1]
    for n in names:
        ps = cond[n]["per_step"]
        a.plot([0] + [p["k"] for p in ps], [cond[n]["q_Y_L"]] + [p["Y_L"] for p in ps],
               marker="o", label=f"{n} @L{layer}")
        a.plot([0] + [p["k"] for p in ps], [cond[n]["q_Y_Ld"]] + [p["Y_Ld"] for p in ps],
               marker="x", ls=":", label=f"{n} @L{Ld}")
    a.set(title=f"Y stable rank per step (last {win} tokens), 0 = question",
          xlabel="step")
    a.legend(fontsize=6, ncol=2)
    fig.suptitle(f"INTERVENTION at layer {layer}: S reshapes the spectrum, R rotates with the same "
                 "delta_res; applied to every prompt and generated token", x=0.01, ha="left")
    fig.savefig(out / "fig7_intervention.png")
    plt.close(fig)

    # ============================================================ REPORT
    def fmt_steps(st, an):
        rows = [f"- {'✓' if s['correct'] else '✗'} {s['text']}" +
                ("" if s["correct"] else
                 f" (extra step: the question has only {hop} relations)" if s["k"] > hop
                 else f" (expected {s['want']})") for s in st]
        if an:
            rows.append(f"- {'✓' if an['correct'] else '✗'} {an['text']}")
        return "\n".join(rows) or "- (no Step lines parsed)"

    rep = [f"# One-prompt walkthrough: {hop}-hop v4 item `{item['id']}`, {model_id}", "",
           f"**Question:** {item['question']}", "",
           "**True path:** " + item["target_start"] + "".join(
               f" --{r}--> {p}" for r, p in zip(rels, chain[1:hop + 1])), "",
           "![](fig1_question_and_cot.png)", "",
           "## 1. Direct answer (no reasoning)", "",
           f"Reply: `{direct_B['reply']}`; highest-probability choice: {direct_B['pred_scored']} "
           f"({item['candidate_roles'][direct_B['pred_scored']]}).", "",
           "## 2. Prefill", "",
           f"One forward pass over the {P}-token CoT prompt (and the {len(d_ids)}-token direct prompt). "
           "Each layer gives one number per metric for the whole prompt. Same measurement as the "
           "earlier notebook. It says nothing about the reasoning tokens.", "",
           "![](fig2_prefill.png)", "",
           "## 3. Step-by-step output", "", fmt_steps(steps, answer), "",
           f"{len(gen)} tokens generated.", "",
           "Where each generated token looks among the facts (coloured lines = the fact needed at "
           "step k; cyan lines = start of each step):", "",
           "![](fig3_fact_attention.png)", "",
           "## 4. Live recording vs replay", "",
           f"During generation each new token's attention row and Y row were recorded (live). "
           f"Afterwards prompt + output was run once (replay). Max relative Y difference over "
           f"layers: {max(eq['y_rel_err']):.2e}; max attention-weight difference: "
           f"{max(eq['att_max_abs'].values()):.2e}; replay argmax equals the generated token for "
           f"{argmax_agree:.1%} of positions. They are the same computation; the replay only "
           "makes full matrices available in one pass.", "",
           "![](fig4_live_vs_replay.png)", "",
           "## 5. Spectra per reasoning step", "",
           f"One token is one attention row (rank 1), so spectra need a group of tokens: each "
           f"`Step k` line. Fixed window = last {win} tokens of each step, so steps of different "
           "length are comparable; the full-span version is shown for contrast.", "",
           "![](fig5_step_spectra_window.png)", "", "![](fig5b_step_spectra_full.png)", "",
           "![](fig6_sliding_window.png)", "",
           "## 6. Intervention", "",
           f"Operator fitted at layer {layer} on {len(cal_items)} calibration prompts plus the "
           f"model's own greedy CoT for each ({op_info['N_rows']} token rows, "
           f"{op_info['N_generated_rows']} of them generated); position 0 (sink) excluded and "
           f"never edited; r = {r}. δ_res = per-token ||Δy|| / ||h + y||, averaged over tokens; "
           f"R's τ is matched to S on the **{match_on}** tokens.", "",
           "Calibration set:", "",
           "| γ | c | τ | S prompt | R prompt | S generated | R generated |",
           "|---|---|---|---|---|---|---|"]
    for g in gammas:
        i = op_info[f"gamma={g:g}"]
        rep.append(f"| {g:g} | {i['c']:.3f} | {i['tau']:.4f} | {i['S_prompt']:.4f} | "
                   f"{i['R_prompt']:.4f} | {i['S_gen']:.4f} | {i['R_gen']:.4f} |")
    rep += ["", "On this test item (held out from calibration):", "",
            "| condition | δ_res prompt | δ_res generated |", "|---|---|---|"]
    for n in names:
        if n == "B":
            continue
        d = cond[n]["dres_tokens"]
        rep.append(f"| {n} | {np.mean(d[1:P]):.4f} | "
                   f"{(np.mean(d[P:]) if len(d) > P else float('nan')):.4f} |")
    rep += ["", "![](fig7_intervention.png)", ""]
    for n in names:
        rep += [f"### {n}", "", f"Direct: `{cond[n]['direct']['reply']}`", "",
                fmt_steps(cond[n]["steps"], cond[n]["answer"]), ""]
    rep += ["## Open design questions for the intervention", "",
            "- δ_res is matched per token on generated tokens; S and R can still differ on the "
            "prompt tokens (see the calibration table). Matching on all tokens is "
            "`--match-on all`.",
            "- With CoT the edit acts on every reasoning token, so the total perturbation grows "
            "with the length of the reasoning.",
            "- An error at step k changes everything after it, so compare S vs R on the first "
            "wrong step, not only on the final answer.", ""]
    (out / "REPORT.md").write_text("\n".join(rep))

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, float) and not math.isfinite(o):
            return None
        return o

    res = {"item": item, "model": model_id, "cot_prompt": cot_prompt, "n_prompt_tokens": P,
           "direct": direct_B, "cot_text": cot_text, "steps": steps, "answer": answer,
           "prefill": PRE, "segments": segs, "seg_window": REP["seg_win"],
           "seg_full": REP["seg_full"], "equivalence": {**eq, "argmax_agree": argmax_agree},
           "sliding": slide, "operators": op_info,
           "conditions": {n: {k: v for k, v in c.items()} for n, c in cond.items()},
           "seconds": time.time() - t0}
    (out / "results.json").write_text(json.dumps(clean(res), indent=1))
    np.savez_compressed(out / "fact_attention.npz",
                        **{f"L{L}": REP["factatt"][L] for L in range(NL)},
                        path_fact=np.array(path_fact))

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        tf.add(out, arcname=".")
    print(f"done in {time.time() - t0:.0f}s", flush=True)
    return buf.getvalue()


@app.local_entrypoint()
def main(item_index: int = 0, hop: int = 4, layer: int = 14, gammas: str = "0.5,2",
         max_new: int = 220, n_cal: int = 28, detail_layers: str = "4,14,24",
         window: int = 12, model: str = MODEL_ID, match_on: str = "gen",
         cal_gen: bool = True):
    pilot = [json.loads(l) for l in open(BENCH / "pilot.jsonl")]
    item = [i for i in pilot if i["hop"] == hop][item_index]
    cal_all = [json.loads(l) for l in open(BENCH / "calibration.jsonl")]
    hops = sorted({c["hop"] for c in cal_all})
    per = max(1, n_cal // len(hops))
    cal = [c for h in hops for c in [x for x in cal_all if x["hop"] == h][:per]][:n_cal]
    print(f"item {item['id']}: {item['question']}")
    blob = run_demo.remote(item, cal, layer, [float(g) for g in gammas.split(",")],
                           max_new, [int(x) for x in detail_layers.split(",")], window, model,
                           match_on, cal_gen)
    dest = HERE / "runs" / f"cot_demo_{time.strftime('%Y%m%d_%H%M%S')}"
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
        try:
            tf.extractall(dest, filter="data")
        except TypeError:                      # Python < 3.11.4
            tf.extractall(dest)
    print(f"\nresults: {dest}\nopen {dest / 'REPORT.md'}")
