"""S vs R on step-by-step multi-hop reasoning: 200 questions, Llama-3-8B-Instruct.

Benchmark v4 (pilot split). Default: 50 questions at each of h = 2, 3, 4, 5.

  source ~/Desktop/cameo/cameo/bin/activate
  cd ~/Desktop/attention/pilot
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_cot_experiment.py

  options: --hops 2,3,4,5 --n-per-hop 50 --layer 14 --gammas 0.5,2 --r-draws 2
           --n-shards 8 --max-new 300 --match-on gen --model <hf id>
           --prompt examples (default) | old (the prompt of run cot_sr_20261202_172356)
           --mon-layers 6,14,16,18,22,30 --window 12
  re-analyse only (CPU):  --run-id <id> --analyze-only

Pipeline (one `modal run`):
  1. calibrate   (1 A100)  8 calibration questions per hop (h=1..7) are answered
                           step by step by the unedited model; Y rows at the
                           edited layer from prompt + generated tokens (sink
                           token excluded) give mu, C and the operators:
                           S_gamma (Eqs. 2-5) and R_gamma,d = rotation in the
                           same subspace, tau matched so that the mean per-token
                           delta_res on generated tokens equals S_gamma's.
  2. run_shard   (A100 x n_shards, parallel)  every question under every
                           condition (B, S_g, R_g_d): direct answer (choice
                           probabilities) and greedy step-by-step answer;
                           steps scored against the true path; per-token
                           delta_res; per-step Y stable rank at monitor layers.
                           Then every condition re-reads the baseline's text
                           once for the metrics in spectral_metrics.py.
  3. analyze     (CPU)     accuracy, step survival, paired S - R with stratified
                           bootstrap CIs, error types, delta_res matching,
                           spectra, REPORT.md.
  Results: ./runs/<run_id>/ (also on the Modal volume "attention-pilot").
"""
from __future__ import annotations

import io
import json
import math
import re
import tarfile
import time
from pathlib import Path

import modal

import spectral_metrics as sm

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent / "benchmark_v4" / "data"
MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"
RESULTS = "/results"

app = modal.App("attention-cot-experiment")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "transformers==5.24.1", "accelerate", "numpy", "pandas",
                 "matplotlib")
    .env({"PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("spectral_metrics")
)
volume = modal.Volume.from_name("attention-pilot", create_if_missing=True)
hf_cache = modal.Volume.from_name("huggingface_cache", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")
GPU_KW = dict(image=image, gpu="A100", timeout=4 * 60 * 60, secrets=[hf_secret],
              volumes={RESULTS: volume, "/root/.cache/huggingface": hf_cache})

DIRECT_SUFFIX = " Reply with only the person's full name.\nAnswer:"
COT_SUFFIX = (
    " Work it out step by step. Resolve one relation per line, starting from the "
    "innermost one, in exactly this format:\n"
    "Step 1: The <relation> of <person> is <person>.\n"
    "Step 2: ...\n"
    "Finish with a final line: Answer: <full name>"
)
RELS = ["mentor", "manager", "doctor", "landlord", "lawyer", "coach", "teacher",
        "accountant", "dentist"]
# Words that name each relation in a step line: the noun plus the verb forms and
# phrases the benchmark's fact templates use (benchmark_v4 make_compositional_benchmark
# RELATIONS), e.g. "is represented by" = lawyer, "rents from" = landlord.
# Matching only the noun missed ~13% of step lines, which then scored as wrong_lookup.
REL_CUES = {
    "mentor": r"mentor(?:s|ed|ing|ship)?",
    "manager": r"manag(?:er|ers|es|ed|ing|e)|reports?(?:\s+directly)?\s+to",
    "doctor": r"doctors?|patients?|medical\s+care",
    "landlord": r"landlords?|rent(?:s|ed|ing)?\b|tenants?|flat\s+owned",
    "lawyer": r"lawyers?|represent(?:s|ed|ing|ative|atives)?",
    "coach": r"coach(?:es|ed|ing)?|train(?:s|ed|ing)?\s+(?:under|by)|trained\s+by",
    "teacher": r"teach(?:er|ers|es|ing)?|taught|lessons?|students?|pupils?",
    "accountant": r"accountants?|taxe?s?\b|accounts",
    "dentist": r"dentists?|dental|teeth",
}
_REL_RE = re.compile(r"\b(?:" + "|".join(f"(?P<{r}>{p})" for r, p in REL_CUES.items()) + r")",
                     re.IGNORECASE)


def _rel_in(body):
    """The relation a step line names (its first relation word or phrase), or None."""
    m = _REL_RE.search(body)
    return m.lastgroup if m else None


# ============================================================ shared GPU helpers
def _load(model_id):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>")}
    return tok, model, eos


def _encode(tok, prompt):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                   tokenize=False, add_generation_prompt=True)
    return tok(text, add_special_tokens=False)["input_ids"]


# The example people do not occur in the benchmark's name pool.
EXAMPLES = """

Answer in the format of these examples (they are about other people). First list the relations in the question, innermost first. Then write exactly one step per relation, using the facts above, and stop.

Question: Who is the doctor of Ann Blue?
Relations: doctor
Step 1: The doctor of Ann Blue is Ben Green.
Answer: Ben Green

Question: Who is Cal White's landlord's teacher?
Relations: landlord, teacher
Step 1: The landlord of Cal White is Deb Brown.
Step 2: The teacher of Deb Brown is Eve Black.
Answer: Eve Black

Question: Who is the mentor of the accountant of the coach of Gil Gold?
Relations: coach, accountant, mentor
Step 1: The coach of Gil Gold is Ida Gray.
Step 2: The accountant of Ida Gray is Jim Pink.
Step 3: The mentor of Jim Pink is Kay Reed.
Answer: Kay Reed

Now answer this one.
Question: """


def _cot_prompt(item, style="old"):
    """"examples": short format examples, one step per relation. "old": the prompt of
    run cot_sr_20261202_172356, which makes the model write too many steps."""
    assert item["prompt"].endswith(DIRECT_SUFFIX)
    base = item["prompt"][: -len(DIRECT_SUFFIX)]
    if style == "old":
        return base + COT_SUFFIX
    if style != "examples":
        raise ValueError(f"prompt style must be 'examples' or 'old', got {style!r}")
    return base + EXAMPLES + item["question"]


def _greedy(model, ids, n_new, eos):
    import torch
    with torch.no_grad():
        o = model(input_ids=torch.tensor([ids], device="cuda"), use_cache=True)
        past = o.past_key_values
        gen = [int(o.logits[0, -1].argmax())]
        while len(gen) < n_new and gen[-1] not in eos:
            o = model(input_ids=torch.tensor([[gen[-1]]], device="cuda"),
                      past_key_values=past, use_cache=True)
            past = o.past_key_values
            gen.append(int(o.logits[0, -1].argmax()))
    return gen


def _hidden(args, kwargs):
    return args[0] if args else kwargs["hidden_states"]


def _srank(X):
    import torch
    if X.shape[0] < 2 or not torch.isfinite(X).all():
        return float("nan")
    X = X - X.mean(0, keepdim=True)
    s = torch.linalg.svdvals(X)
    return float((s ** 2).sum() / (s[0] ** 2).clamp_min(1e-30))


def _parse(tok, item, gen):
    """Score the step-by-step answer against the true path."""
    people = sorted({f["a"] for f in item["facts"]} | {f["b"] for f in item["facts"]})
    chain, rels, hop = item["target_chain"], item["relation_path"], item["hop"]

    def names_in(t):
        hits = [(m.start(), p) for p in people for m in re.finditer(re.escape(p), t)]
        return [p for _, p in sorted(hits)]

    text = tok.decode(gen, skip_special_tokens=True)
    ends = [len(tok.decode(gen[: i + 1], skip_special_tokens=True)) for i in range(len(gen))]
    starts = [0] + ends[:-1]

    def span(c0, c1):
        return [i for i in range(len(gen)) if ends[i] > c0 and starts[i] < c1]

    def name_token(c0, body):
        """Index of the generated token where the last name of a step line starts."""
        hits = [m.start() for p in people for m in re.finditer(re.escape(p), body)]
        if not hits:
            return None
        return next((i for i in range(len(gen)) if ends[i] > c0 + max(hits)), None)

    def reversed_fact(body, ns, prev):
        """"Wren manages Leon" instead of "The manager of Leon is Wren": the person we
        start from (prev) comes last, so the step's result is the first name. Uses only
        the model's own previous step, never the correct answer."""
        if len(set(ns)) != 2 or ns[-1] != prev or ns[0] == prev:
            return False
        a, r = re.escape(ns[0]), "(?:" + "|".join(RELS) + ")"
        return not re.search(rf"\b{r} of {a}|{a}['\u2019]s {r}\b", body)

    steps = {}
    n_written = 0
    for m in re.finditer(r"Step\s*(\d+)\s*:([^\n]*)", text):
        body = m.group(2)
        if re.search(r"Answer\s*:", body):
            continue
        n_written += 1
        k = int(m.group(1))
        if k in steps:
            continue
        ns = names_in(body)
        rel = _rel_in(body)
        prev = chain[0] if k == 1 else steps.get(k - 1, {}).get("tgt")
        rev = reversed_fact(body, ns, prev)
        if rev:
            ns = ns[::-1]
        steps[k] = {"src": ns[0] if len(ns) >= 2 else None, "tgt": ns[-1] if ns else None,
                    "rel": rel, "tokens": span(m.start(), m.end()),
                    # a reversed line does not end in the answer, so it is not measured
                    "name_tok": None if rev else name_token(m.start(2), body), "reversed": rev}
    steps_ok, first_k, err = 0, None, None
    for k in range(1, hop + 1):
        s = steps.get(k)
        if s is not None and s["tgt"] == chain[k]:
            steps_ok += 1
            continue
        first_k = k
        if s is None:
            err = "missing_step"
        elif s["rel"] is not None and s["rel"] != rels[k - 1]:
            err = "wrong_relation"
        elif s["src"] is not None and s["src"] != chain[k - 1]:
            err = "wrong_source"
        else:
            err = "wrong_lookup"
        break
    am = list(re.finditer(r"Answer\s*:([^\n]*)", text))
    final = None
    if am:
        ns = names_in(am[-1].group(1))
        final = ns[0] if ns else None
    elif steps:
        final = steps[max(steps)]["tgt"]
    roles = item["candidate_roles"]
    return {
        "steps_ok": steps_ok, "steps_frac": steps_ok / hop,
        "chain_complete": steps_ok == hop, "first_error_k": first_k,
        "first_error_type": err, "n_steps_written": n_written,
        "overshoot": steps_ok == hop and n_written > hop,
        "final_pred": final, "final_correct": final == item["answer"],
        "final_role": roles.get(final, "none" if final is None else "not_a_choice"),
        "step_tokens": {k: s["tokens"] for k, s in steps.items()},
        "step_name_tok": {k: s["name_tok"] for k, s in steps.items()},
        "step_correct": {k: (steps[k]["tgt"] == chain[k]) for k in steps if 1 <= k < len(chain)},
        "cot_text": text,
    }


# ============================================================ 1. calibrate
@app.function(**GPU_KW)
def calibrate(run_id: str, cal_items: list, model_id: str, layer: int, gammas: list,
              r_draws: int, max_new: int, match_on: str, prompt: str) -> dict:
    import numpy as np
    import torch

    t0 = time.time()
    out = Path(RESULTS) / run_id
    out.mkdir(parents=True, exist_ok=True)
    tok, model, eos = _load(model_id)
    lay = model.model.layers[layer]
    d_model = model.config.hidden_size

    class Stop(Exception):
        pass

    cur = {}

    def pre(_m, args, kwargs):
        cur["h"] = _hidden(args, kwargs).detach()[0].float()

    def hook(_m, _a, o):
        cur["y"] = o.detach()[0].float()
        raise Stop

    s1 = torch.zeros(d_model, dtype=torch.float64, device="cuda")
    s2 = torch.zeros(d_model, d_model, dtype=torch.float64, device="cuda")
    N, Ys, Hs, Gs, ntok = 0, [], [], [], []
    for j, it in enumerate(cal_items):
        ids = _encode(tok, _cot_prompt(it, prompt))
        g = [t for t in _greedy(model, ids, max_new, eos) if t not in eos]
        h1 = lay.register_forward_pre_hook(pre, with_kwargs=True)
        h2 = lay.self_attn.o_proj.register_forward_hook(hook)
        try:
            with torch.no_grad():
                model(input_ids=torch.tensor([ids + g], device="cuda"), use_cache=False)
        except Stop:
            pass
        finally:
            h1.remove()
            h2.remove()
        y, h = cur["y"][1:], cur["h"][1:]          # position 0 = sink, excluded
        gm = torch.zeros(y.shape[0], dtype=torch.bool, device="cuda")
        gm[len(ids) - 1:] = True
        s1 += y.double().sum(0)
        s2 += y.double().T @ y.double()
        N += y.shape[0]
        Ys.append(y)
        Hs.append(h)
        Gs.append(gm)
        ntok.append(len(g))
        if (j + 1) % 8 == 0:
            print(f"[{time.time() - t0:5.0f}s] calibration {j + 1}/{len(cal_items)}", flush=True)
    Y, H, G = torch.cat(Ys), torch.cat(Hs), torch.cat(Gs)
    denom = (H + Y).norm(dim=-1)
    del Ys, Hs, H
    mu = s1 / N
    C = s2 / N - torch.outer(mu, mu)
    C = (C + C.T) / 2
    lam, vecs = torch.linalg.eigh(C)
    lam, vecs = lam.flip(0).clamp_min(0), vecs.flip(1)
    sig = lam.sqrt()
    cum = torch.cumsum(lam, 0) / lam.sum()
    r = int((cum < 0.99).sum()) + 1
    r = max(1, min(r, int((sig >= 1e-3 * sig[0]).sum())))
    V = vecs[:, :r].float().contiguous()
    muf = mu.float()
    Z = (Y - muf) @ V                                 # calibration coordinates

    def dres(op, which):
        dz = Z * op["coeff"] if op["kind"] == "S" else Z @ op["QmI"]
        d = dz.norm(dim=-1) / denom                   # ||dz V^T|| = ||dz||
        if which == "gen":
            return float(d[G].mean())
        if which == "prompt":
            return float(d[~G].mean())
        return float(d.mean())

    def rot(A, tau):
        QmI = (torch.linalg.matrix_exp(tau * A)
               - torch.eye(r, dtype=torch.float64, device="cuda")).float()
        return {"kind": "R", "QmI": QmI}

    ops, info = {}, {"layer": layer, "r": r, "n_cal": len(cal_items), "N_rows": N,
                     "N_gen_rows": int(G.sum()), "mean_cal_cot_tokens": float(np.mean(ntok)),
                     "match_on": match_on, "model": model_id, "prompt": prompt,
                     "ops": {}}
    for g in gammas:
        s = sig[:r]
        c = torch.sqrt((s ** 2).sum() / (s ** (2 * g)).sum())
        S = {"kind": "S", "coeff": (c * s ** (g - 1) - 1).float(), "gamma": g}
        target = dres(S, match_on)
        ops[f"S{g:g}"] = S
        info["ops"][f"S{g:g}"] = {"kind": "S", "gamma": g, "c": float(c),
                                  **{w: dres(S, w) for w in ("prompt", "gen", "all")}}
        for d in range(r_draws):
            gen_ = torch.Generator().manual_seed(1000 + d)
            A = torch.randn(r, r, generator=gen_, dtype=torch.float64).to("cuda")
            A = (A - A.T) / 2
            A = A / torch.linalg.matrix_norm(A, ord=2)
            lo, hi = 0.0, math.pi
            if dres(rot(A, hi), match_on) >= target:
                for _ in range(30):
                    mid = (lo + hi) / 2
                    if dres(rot(A, mid), match_on) < target:
                        lo = mid
                    else:
                        hi = mid
            R = rot(A, hi)
            R.update(gamma=g, draw=d, tau=hi)
            ops[f"R{g:g}_d{d}"] = R
            info["ops"][f"R{g:g}_d{d}"] = {"kind": "R", "gamma": g, "draw": d, "tau": hi,
                                         **{w: dres(R, w) for w in ("prompt", "gen", "all")}}
        print(f"[{time.time() - t0:5.0f}s] gamma={g:g} fitted", flush=True)
    torch.save({"mu": muf.cpu(), "V": V.cpu(),
                "ops": {k: {kk: (vv.cpu() if torch.is_tensor(vv) else vv) for kk, vv in o.items()}
                        for k, o in ops.items()}}, out / "operators.pt")
    info["seconds"] = time.time() - t0
    (out / "operators.json").write_text(json.dumps(info, indent=1))
    volume.commit()
    print(json.dumps({k: v for k, v in info.items() if k != "ops"}), flush=True)
    for k, v in info["ops"].items():
        print(f"  {k}: delta_res prompt {v['prompt']:.4f}  gen {v['gen']:.4f}", flush=True)
    return info


# ============================================================ 2. run questions
@app.function(**GPU_KW)
def run_shard(run_id: str, shard: int, items: list, model_id: str, layer: int,
              mon_layers: list, max_new: int, win: int, prompt: str) -> int:
    import numpy as np
    import torch

    t0 = time.time()
    volume.reload()
    out = Path(RESULTS) / run_id
    saved = torch.load(out / "operators.pt", map_location="cuda")
    mu, V = saved["mu"], saved["V"]
    ops = {"B": None, **saved["ops"]}
    tok, model, eos = _load(model_id)
    layers = model.model.layers

    class Hooks:
        def __init__(self, op):
            self.op, self.capture, self.h = op, False, None
            self.reset()
            self.hs = [layers[layer].register_forward_pre_hook(self._pre, with_kwargs=True),
                       layers[layer].self_attn.o_proj.register_forward_hook(self._edit)]
            for L in mon_layers:
                self.hs.append(layers[L].self_attn.o_proj.register_forward_hook(self._mon(L)))

        def reset(self):
            self.rows = {L: [] for L in mon_layers}
            self.dres = []

        def _pre(self, _m, args, kwargs):
            self.h = _hidden(args, kwargs).detach()[0].float()

        def _edit(self, _m, _a, o):
            y = o[0].float()
            d = None
            if self.op is not None:
                d = sm.edit_delta(self.op, mu, V, y)      # never edits the sink token
            if self.capture:
                if d is None:
                    self.dres.extend([0.0] * y.shape[0])
                else:
                    self.dres.extend((d.norm(dim=-1) / (self.h + y).norm(dim=-1)).tolist())
            if d is None:
                return None
            return (y + d).unsqueeze(0).to(o.dtype)

        def _mon(self, L):
            def f(_m, _a, o):
                if self.capture:
                    self.rows[L].append(o[0].float())
            return f

        def remove(self):
            for h in self.hs:
                h.remove()

    recs, spec, vecs = [], [], []
    for n_it, item in enumerate(items):
        d_ids = _encode(tok, item["prompt"])
        c_ids = _encode(tok, _cot_prompt(item, prompt))
        P = len(c_ids)
        cands = item["candidates"]
        first = {c: tok(c, add_special_tokens=False)["input_ids"][0] for c in cands}
        collision = len(set(first.values())) < len(cands)
        for name, op in ops.items():
            hk = Hooks(op)
            try:
                with torch.no_grad():
                    lg = model(input_ids=torch.tensor([d_ids], device="cuda"),
                               use_cache=False).logits[0, -1].float()
                lp = torch.log_softmax(lg, -1)
                cl = torch.tensor([float(lp[first[c]]) for c in cands])
                pr = torch.softmax(cl, 0)
                ai = cands.index(item["answer"])
                hk.reset()
                hk.capture = True
                gen = _greedy(model, c_ids, max_new, eos)
                hk.capture = False
                sc = _parse(tok, item, gen)
                dr = np.array(hk.dres)
                srank = {}
                for L in mon_layers:
                    R_ = torch.cat(hk.rows[L])                  # rows: prompt, then gen[i] at P+i
                    per = []
                    for k, toks in sorted(sc["step_tokens"].items()):
                        rows = [P + i for i in toks if P + i < R_.shape[0]]
                        if len(rows) >= 2:
                            r1 = rows[-1] + 1
                            per.append([k, _srank(R_[max(rows[0], r1 - win):r1])])
                    srank[str(L)] = per
            finally:
                hk.remove()
            # spectral metrics: every condition re-reads the baseline's text (B comes first)
            if name == "B":
                plan = sm.make_plan(tok, item, sc, gen, P, eos, win, seed=shard * 10000 + n_it)
                text_ids, base = c_ids + plan["gen"], None
            edit = None if op is None else (lambda y, op=op: sm.edit_delta(op, mu, V, y))
            m_rows, ref, m_vecs = sm.measure(model, text_ids, plan, edit, layer, mon_layers, base)
            if name == "B":
                base = ref
                vecs.extend(m_vecs)
            spec.extend({"id": item["id"], "hop": item["hop"], "cond": name, **r} for r in m_rows)
            o = ops[name]
            recs.append({
                "id": item["id"], "hop": item["hop"], "cond": name,
                "kind": "B" if op is None else o["kind"],
                "gamma": None if op is None else o["gamma"],
                "draw": None if op is None else o.get("draw"),
                **{k: v for k, v in sc.items() if k not in ("step_tokens", "step_name_tok")},
                "gen_ids": gen,
                "gen_tokens": len(gen),
                "truncated": len(gen) >= max_new and gen[-1] not in eos,
                "direct_p_answer": float(pr[ai]),
                "direct_logp_answer": float(cl[ai] - torch.logsumexp(cl, 0)),
                "direct_pred_role": item["candidate_roles"][cands[int(pr.argmax())]],
                "direct_correct": int(pr.argmax()) == ai,
                "first_token_collision": collision,
                "dres_prompt": float(dr[1:P].mean()),
                "dres_gen": float(dr[P:].mean()) if len(dr) > P else None,
                "step_srank": srank,
            })
        print(f"[{time.time() - t0:5.0f}s] shard {shard}: {n_it + 1}/{len(items)} "
              f"({item['id']}: B steps_ok={recs[-len(ops)]['steps_ok']}/{item['hop']})",
              flush=True)
    rdir = out / "records"
    rdir.mkdir(parents=True, exist_ok=True)
    with open(rdir / f"shard{shard:02d}.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    sdir = out / "spectral"
    sdir.mkdir(parents=True, exist_ok=True)
    with open(sdir / f"rows_{shard:02d}.jsonl", "w") as f:
        for r in spec:
            f.write(json.dumps(r) + "\n")
    if vecs:            # baseline attention output at each decision token, per monitored layer
        np.savez(sdir / f"decision_{shard:02d}.npz", k=np.array([v[0] for v in vecs]),
                 status=np.array([v[1] for v in vecs]), y=np.stack([v[2] for v in vecs]))
    volume.commit()
    return len(recs)


# ============================================================ 3. analysis (CPU)
def analyze_dir(run: Path, n_boot: int = 2000, seed: int = 0) -> str:
    import glob

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    an = run / "analysis"
    an.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for f in sorted(glob.glob(str(run / "records" / "*.jsonl")))
            for l in open(f) if l.strip()]
    df = pd.DataFrame(rows)
    df["final_correct"] = df["final_correct"].astype(float)
    df["chain_complete"] = df["chain_complete"].astype(float)
    df["direct_correct"] = df["direct_correct"].astype(float)
    info = json.loads((run / "operators.json").read_text())
    gammas = sorted({g for g in df["gamma"].dropna()})
    hops = sorted(df["hop"].unique())
    n_items = df["id"].nunique()
    rng = np.random.default_rng(seed)
    plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight", "axes.grid": True,
                         "grid.alpha": 0.3, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 9})
    OUT = ["steps_frac", "chain_complete", "final_correct", "direct_logp_answer"]
    OUT_LABEL = {"steps_frac": "share of hops done right before the first error",
                 "chain_complete": "all hops right",
                 "final_correct": "final answer right",
                 "direct_logp_answer": "direct answer: log p(correct choice)"}

    # per-item condition groups: B, S_g, R_g (mean over draws)
    def group_label(r):
        if r["kind"] == "B":
            return "B"
        return f"{r['kind']}{r['gamma']:g}"
    df["group"] = df.apply(group_label, axis=1)
    groups = ["B"] + [f"{k}{g:g}" for g in gammas for k in ("S", "R")]
    item_hop = df.groupby("id")["hop"].first()
    per_item = df.groupby(["id", "group"])[OUT].mean()

    # ---- accuracy table
    acc = (df.groupby(["group", "hop"])
           .agg(n=("id", "nunique"), steps_frac=("steps_frac", "mean"),
                chain_complete=("chain_complete", "mean"),
                final_correct=("final_correct", "mean"),
                direct_correct=("direct_correct", "mean"),
                direct_p_answer=("direct_p_answer", "mean"),
                overshoot=("overshoot", "mean"), gen_tokens=("gen_tokens", "mean"),
                truncated=("truncated", "mean"), dres_gen=("dres_gen", "mean"))
           .reset_index())
    pooled = (df.groupby("group")
              .agg(n=("id", "nunique"), steps_frac=("steps_frac", "mean"),
                   chain_complete=("chain_complete", "mean"),
                   final_correct=("final_correct", "mean"),
                   direct_correct=("direct_correct", "mean"),
                   direct_p_answer=("direct_p_answer", "mean"),
                   overshoot=("overshoot", "mean"), gen_tokens=("gen_tokens", "mean"),
                   truncated=("truncated", "mean"), dres_gen=("dres_gen", "mean"))
              .reset_index().assign(hop="all"))
    acc = pd.concat([acc, pooled])
    acc["order"] = acc["group"].map({g: i for i, g in enumerate(groups)})
    acc["hop_order"] = acc["hop"].map(lambda h: 99 if h == "all" else int(h))
    acc = acc.sort_values(["order", "hop_order"]).drop(columns=["order", "hop_order"])
    acc.to_csv(an / "accuracy.csv", index=False)

    # ---- paired contrasts with hop-stratified bootstrap
    ids_by_hop = {h: item_hop[item_hop == h].index.to_numpy() for h in hops}

    def contrast(a, b, col, hop=None):
        A = per_item.xs(a, level="group")[col]
        B = per_item.xs(b, level="group")[col]
        common = A.index.intersection(B.index)
        if hop is not None:
            common = common[(item_hop[common] == hop).to_numpy()]
        d = (A[common] - B[common])
        if len(d) == 0:
            return dict(n=0, diff=np.nan, lo=np.nan, hi=np.nan, p_two_sided=np.nan)
        strata = [d[d.index.isin(ids_by_hop[h])].to_numpy() for h in hops]
        strata = [s for s in strata if len(s)]
        boots = np.empty(n_boot)
        for i in range(n_boot):
            boots[i] = np.concatenate([s[rng.integers(0, len(s), len(s))] for s in strata]).mean()
        return dict(n=len(d), diff=float(d.mean()), lo=float(np.quantile(boots, 0.025)),
                    hi=float(np.quantile(boots, 0.975)),
                    p_two_sided=float(min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))))

    con_rows = []
    for g in gammas:
        for a, b in ((f"S{g:g}", f"R{g:g}"), (f"S{g:g}", "B"), (f"R{g:g}", "B")):
            for col in OUT:
                for h in [None] + hops:
                    con_rows.append({"gamma": g, "contrast": f"{a} - {b}", "outcome": col,
                                     "hop": "all" if h is None else h,
                                     **contrast(a, b, col, h)})
    con = pd.DataFrame(con_rows)
    con.to_csv(an / "paired_contrasts.csv", index=False)

    # ---- step survival and hazard
    surv_rows = []
    for g_ in groups:
        d = df[df.group == g_]
        for k in range(1, max(hops) + 1):
            dk = d[d.hop >= k]
            if len(dk) == 0:
                continue
            alive = dk[dk.steps_ok >= k - 1]
            surv_rows.append({"group": g_, "k": k, "survival": float((dk.steps_ok >= k).mean()),
                              "hazard": float((alive.steps_ok == k - 1).mean()) if len(alive) else np.nan,
                              "n": len(dk)})
    surv = pd.DataFrame(surv_rows)
    surv.to_csv(an / "step_survival.csv", index=False)

    # ---- first-error types
    et = (df.assign(first_error_type=df["first_error_type"].fillna("none (all hops right)"))
          .groupby("group")["first_error_type"].value_counts(normalize=True)
          .unstack(fill_value=0))
    et = et.reindex([g for g in groups if g in et.index])
    et.to_csv(an / "first_error_types.csv")
    fr = (df.groupby("group")["final_role"].value_counts(normalize=True).unstack(fill_value=0)
          .reindex(groups))
    fr.to_csv(an / "final_answer_roles.csv")

    # ---- delta_res matching on the test questions
    dm = []
    for g in gammas:
        s = df[(df.kind == "S") & (df.gamma == g)].set_index("id")
        r = df[(df.kind == "R") & (df.gamma == g)].groupby("id")[["dres_prompt", "dres_gen"]].mean()
        common = s.index.intersection(r.index)
        dm.append({"gamma": g, "S_prompt": s.loc[common, "dres_prompt"].mean(),
                   "R_prompt": r.loc[common, "dres_prompt"].mean(),
                   "S_gen": s.loc[common, "dres_gen"].mean(),
                   "R_gen": r.loc[common, "dres_gen"].mean()})
    dm = pd.DataFrame(dm)
    dm["gen_ratio_S_over_R"] = dm["S_gen"] / dm["R_gen"]
    dm.to_csv(an / "dres_matching.csv", index=False)

    # ---- spectra per step
    sp_rows = []
    for _, r in df.iterrows():
        for L, per in (r["step_srank"] or {}).items():
            sc = r["step_correct"] or {}
            for k, v in per:
                if v is None or not np.isfinite(v):
                    continue
                k = int(k)
                if k > r["hop"]:
                    status = "extra step"
                elif sc.get(str(k), sc.get(k)):
                    status = "correct"
                else:
                    status = "wrong"
                first = r["first_error_k"] is not None and k == r["first_error_k"]
                sp_rows.append({"id": r["id"], "hop": r["hop"], "group": r["group"],
                                "layer": int(L), "k": k, "srank": v, "status": status,
                                "first_error": first})
    sp = pd.DataFrame(sp_rows)
    sp.to_csv(an / "step_spectra.csv", index=False)
    mon = sorted(sp["layer"].unique()) if len(sp) else []
    sp_cond = (sp.groupby(["group", "layer"])["srank"].mean().unstack().reindex(groups)
               if len(sp) else pd.DataFrame())
    sp_cond.to_csv(an / "step_spectra_by_condition.csv")
    spB = sp[sp.group == "B"] if len(sp) else sp
    sp_err = []
    for L in mon:
        x = spB[spB.layer == L]
        ok = x[x.status == "correct"]["srank"]
        bad = x[x.first_error]["srank"]
        sp_err.append({"layer": L, "correct_steps": ok.mean(), "n_correct": len(ok),
                       "first_wrong_step": bad.mean(), "n_first_wrong": len(bad),
                       "diff": bad.mean() - ok.mean()})
    sp_err = pd.DataFrame(sp_err)
    sp_err.to_csv(an / "baseline_spectra_correct_vs_wrong.csv", index=False)

    # ============================== figures
    cmap = {"B": "black"}
    pal = plt.get_cmap("tab10")
    for i, g in enumerate(gammas):
        cmap[f"S{g:g}"] = pal(2 * i)
        cmap[f"R{g:g}"] = pal(2 * i + 1)

    fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
    for ax, col in zip(axs, ("steps_frac", "final_correct", "direct_p_answer")):
        for g_ in groups:
            d = acc[(acc.group == g_) & (acc.hop != "all")]
            ax.plot(d["hop"].astype(int), d[col], marker="o", color=cmap[g_], label=g_,
                    ls="-" if g_.startswith(("B", "S")) else "--")
        ax.set(xlabel="hops", title={"steps_frac": "share of hops right before first error",
                                     "final_correct": "final answer right",
                                     "direct_p_answer": "direct answer: p(correct choice)"}[col])
        ax.set_xticks(hops)
    axs[0].legend(fontsize=7)
    fig.suptitle("Accuracy by condition (solid = baseline and S, dashed = matched rotation R)",
                 x=0.01, ha="left")
    fig.savefig(an / "fig1_accuracy.png")
    plt.close(fig)

    fig, axs = plt.subplots(1, len(gammas), figsize=(6 * len(gammas), 3.8), squeeze=False)
    for ax, g in zip(axs[0], gammas):
        for g_ in ("B", f"S{g:g}", f"R{g:g}"):
            d = surv[surv.group == g_]
            ax.plot(d["k"], d["survival"], marker="o", color=cmap[g_], label=g_)
        ax.set(xlabel="step k", ylabel="share of questions with steps 1..k all right",
               title=f"gamma = {g:g}", ylim=(0, 1.02))
        ax.legend()
    fig.suptitle("Step survival: how far the reasoning gets before the first error",
                 x=0.01, ha="left")
    fig.savefig(an / "fig2_step_survival.png")
    plt.close(fig)

    fig, axs = plt.subplots(1, len(OUT), figsize=(4.4 * len(OUT), 0.6 + 0.45 * 3 * len(gammas)),
                            squeeze=False)
    for ax, col in zip(axs[0], OUT):
        c = con[(con.outcome == col) & (con.hop == "all")].reset_index(drop=True)
        y = np.arange(len(c))[::-1]
        for yi, (_, row) in zip(y, c.iterrows()):
            col_ = "tab:purple" if " - R" in row["contrast"] else "tab:gray"
            ax.errorbar([row["diff"]], [yi],
                        xerr=[[row["diff"] - row["lo"]], [row["hi"] - row["diff"]]],
                        fmt="o", color=col_, ecolor=col_, capsize=3)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(c["contrast"] if ax is axs[0][0] else [""] * len(c))
        ax.set_title(OUT_LABEL[col], fontsize=8)
    fig.suptitle("Paired differences, all hops (95% hop-stratified bootstrap CI). "
                 "Purple = S - R, the test of the proposal: left of 0 = S hurts more.",
                 x=0.01, ha="left")
    fig.savefig(an / "fig3_paired_contrasts.png")
    plt.close(fig)

    fig, axs = plt.subplots(1, len(gammas), figsize=(5 * len(gammas), 4), squeeze=False)
    for ax, g in zip(axs[0], gammas):
        s = df[(df.kind == "S") & (df.gamma == g)].set_index("id")["dres_gen"]
        r = df[(df.kind == "R") & (df.gamma == g)].groupby("id")["dres_gen"].mean()
        common = s.index.intersection(r.index)
        ax.scatter(r[common], s[common], s=8, alpha=0.6)
        lim = [min(r[common].min(), s[common].min()), max(r[common].max(), s[common].max())]
        ax.plot(lim, lim, "r--", lw=0.8)
        ax.set(xlabel="R: mean delta_res on generated tokens", ylabel="S: same",
               title=f"gamma = {g:g} (calibration target {info['ops'][f'S{g:g}'][info['match_on']]:.3f})")
    fig.suptitle("Is S vs R matched on each test question? (points on the diagonal = yes)",
                 x=0.01, ha="left")
    fig.savefig(an / "fig4_dres_matching.png")
    plt.close(fig)

    if len(sp):
        fig, axs = plt.subplots(1, 2, figsize=(13, 3.8))
        for g_ in groups:
            axs[0].plot(mon, [sp_cond.loc[g_, L] for L in mon], marker="o", color=cmap[g_],
                        label=g_, ls="-" if g_.startswith(("B", "S")) else "--")
        axs[0].set(xlabel="layer", ylabel="mean Y stable rank per step",
                   title=f"Spectrum of the reasoning steps (edited layer = {info['layer']})")
        axs[0].legend(fontsize=7)
        axs[1].plot(sp_err["layer"], sp_err["correct_steps"], marker="o", label="correct steps")
        axs[1].plot(sp_err["layer"], sp_err["first_wrong_step"], marker="o",
                    label="first wrong step")
        axs[1].set(xlabel="layer", ylabel="mean Y stable rank",
                   title="Baseline: do wrong steps look different?")
        axs[1].legend()
        fig.savefig(an / "fig5_step_spectra.png")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.6))
    bottom = np.zeros(len(et))
    for i, col in enumerate(et.columns):
        ax.bar(et.index, et[col], bottom=bottom, label=col, color=plt.get_cmap("Set2")(i))
        bottom += et[col].to_numpy()
    ax.set(ylabel="share of questions", title="What went wrong first")
    ax.legend(fontsize=7, bbox_to_anchor=(1, 1))
    fig.savefig(an / "fig6_first_error_types.png")
    plt.close(fig)

    # ============================== report
    def md(d, fmt=".3f"):
        cols = list(d.columns)
        out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
        for _, r in d.iterrows():
            cells = []
            for c in cols:
                v = r[c]
                if isinstance(v, (float, np.floating)):
                    cells.append("" if not np.isfinite(v) else
                                 (str(int(v)) if c in ("n", "hop", "gamma") and float(v).is_integer()
                                  else format(v, fmt)))
                else:
                    cells.append(str(v))
            out.append("| " + " | ".join(cells) + " |")
        return "\n".join(out)

    def verdict(g):
        c = con[(con.gamma == g) & (con.contrast == f"S{g:g} - R{g:g}") & (con.hop == "all")
                ].set_index("outcome")
        x = c.loc["steps_frac"]
        if x["hi"] < 0:
            v = ("**S hurt the step-by-step reasoning more than a matched rotation.** This is "
                 "evidence that the spectrum itself matters, beyond the size of the edit.")
        elif x["lo"] > 0:
            v = ("**S hurt the step-by-step reasoning less than a matched rotation.** The damage "
                 "is not specific to reshaping the spectrum.")
        else:
            v = ("**No detectable difference between S and a matched rotation** on step-by-step "
                 "reasoning (the CI includes 0). At this sample size there is no evidence that "
                 "the spectral shape, as opposed to the size of the edit, matters.")
        y = c.loc["direct_logp_answer"]
        if y["hi"] < 0:
            v2 = "On direct answers, log p of the correct choice ended lower under S than under R."
        elif y["lo"] > 0:
            v2 = "On direct answers, log p of the correct choice ended higher under S than under R."
        else:
            v2 = "On direct answers there is no detectable S - R difference either."
        return (f"γ = {g:g}: S − R = {x['diff']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}] on the "
                f"share of hops done right; {v} {v2}")

    spectral = sm.analyze(run, an, gammas, info["layer"], cmap, md)

    show = ["group", "hop", "n", "steps_frac", "chain_complete", "final_correct",
            "direct_correct", "direct_p_answer", "overshoot", "gen_tokens", "truncated", "dres_gen"]
    rep = [f"# S vs R on step-by-step multi-hop reasoning ({info['model']})", "",
           f"{n_items} questions from benchmark v4 (hops {', '.join(map(str, hops))}), "
           f"each answered step by step under every condition "
           f"(`{info.get('prompt', 'old')}` prompt). Edited layer {info['layer']}, "
           f"operator rank r = {info['r']}, calibrated on {info['n_cal']} questions "
           f"({info['N_rows']} token rows, {info['N_gen_rows']} of them generated reasoning). "
           f"R is a random rotation in the same subspace with τ matched to S on per-token "
           f"δ_res over **{info['match_on']}** tokens; "
           f"{len([k for k in info['ops'] if k.startswith('R')]) // max(len(gammas), 1)} "
           f"rotation draw(s) per γ, averaged per question.", "",
           "## Verdict", ""] + [f"- {verdict(g)}" for g in gammas] + [
           "", "## How to read the outcomes", "",
           "- **share of hops right before the first error** (primary): 1.0 = every hop right, "
           "0.5 = half the hops right before the first mistake.",
           "- **all hops right**, **final answer right**: end-to-end success.",
           "- **direct**: the model must pick the answer immediately; log p of the correct choice "
           "among the 8.",
           "- **S − R**: paired on the same questions; negative = S hurts more than a rotation "
           "of the same size.", "",
           "![](fig3_paired_contrasts.png)", "",
           "## Paired contrasts, all hops", "",
           md(con[con.hop == "all"][["gamma", "contrast", "outcome", "n", "diff", "lo", "hi",
                                    "p_two_sided"]]), "",
           "Per hop: `paired_contrasts.csv`.", "",
           "## Accuracy", "", "![](fig1_accuracy.png)", "",
           md(acc[[c for c in show if c in acc]]), "",
           "![](fig2_step_survival.png)", "",
           "## What went wrong first", "", "![](fig6_first_error_types.png)", "",
           md(et.reset_index()), "", "Final answer, by role among the 8 choices:", "",
           md(fr.reset_index()), "",
           "## Was S matched to R on these questions?", "",
           "Calibration (fitted questions):", "",
           md(pd.DataFrame([{"op": k, **{w: v[w] for w in ("prompt", "gen")}}
                            for k, v in info["ops"].items()]), ".4f"), "",
           "Test questions (mean per-token δ_res; ratio near 1 = matched):", "",
           md(dm, ".4f"), "", "![](fig4_dres_matching.png)", "",
           "## Spectra of the reasoning steps", "",
           f"Y stable rank over the last tokens of each step, at layers {mon}.", "",
           "![](fig5_step_spectra.png)", "",
           md(sp_cond.reset_index()), "", "Baseline, correct steps vs the first wrong step:", "",
           md(sp_err), "",
           *spectral,
           "## Caveats", "",
           "- One edited layer and one model. Greedy decoding, so each question gives one "
           "reasoning path per condition.",
           "- Steps are scored by the person named at the end of each `Step k:` line; free-form "
           "answers that skip the format count as missing steps.",
           "- The direct score uses the first token of each name; check "
           "`first_token_collision` in the records.", ""]
    (an / "REPORT.md").write_text("\n".join(rep))
    summary = {"n_items": n_items, "hops": [int(h) for h in hops],
               "contrasts_all": con[con.hop == "all"].to_dict("records"),
               "dres_matching": dm.to_dict("records")}
    (an / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    return "\n".join(rep)


@app.function(image=image, volumes={RESULTS: volume}, timeout=60 * 60)
def analyze(run_id: str) -> bytes:
    volume.reload()
    run = Path(RESULTS) / run_id
    text = analyze_dir(run)
    volume.commit()
    print(text[:3000], flush=True)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for p in run.rglob("*"):
            if p.is_file() and p.suffix not in (".pt", ".npz"):   # large; kept on the volume
                tf.add(p, arcname=str(p.relative_to(run)))
    return buf.getvalue()


@app.local_entrypoint()
def main(hops: str = "2,3,4,5", n_per_hop: int = 50, layer: int = 14,
         gammas: str = "0.5,2", r_draws: int = 2, n_shards: int = 8, max_new: int = 300,
         cal_per_hop: int = 8, mon_layers: str = "6,14,16,18,22,30", window: int = 12,
         match_on: str = "gen", prompt: str = "examples", model: str = MODEL_ID, run_id: str = "",
         analyze_only: bool = False):
    run_id = run_id or f"cot_sr_{time.strftime('%Y%m%d_%H%M%S')}"
    print(f"run_id = {run_id}")
    if not analyze_only:
        if prompt not in ("examples", "old"):
            raise SystemExit("--prompt must be 'examples' or 'old'")
        hop_list = [int(h) for h in hops.split(",")]
        pilot = [json.loads(l) for l in open(BENCH / "pilot.jsonl")]
        items = [i for h in hop_list for i in [x for x in pilot if x["hop"] == h][:n_per_hop]]
        cal_all = [json.loads(l) for l in open(BENCH / "calibration.jsonl")]
        cal = [c for h in sorted({c["hop"] for c in cal_all})
               for c in [x for x in cal_all if x["hop"] == h][:cal_per_hop]]
        g_list = [float(g) for g in gammas.split(",")]
        n_cond = 1 + len(g_list) * (1 + r_draws)
        print(f"{len(items)} questions x {n_cond} conditions = {len(items) * n_cond} "
              f"step-by-step answers on {n_shards} GPUs; calibration on {len(cal)} questions")
        calibrate.remote(run_id, cal, model, layer, g_list, r_draws, max_new, match_on,
                         prompt)
        mons = sorted({int(x) for x in mon_layers.split(",")} | {layer})
        shards = [items[k::n_shards] for k in range(n_shards)]
        args = [(run_id, k, s, model, layer, mons, max_new, window, prompt)
                for k, s in enumerate(shards) if s]
        total = sum(run_shard.starmap(args))
        print(f"{total} records written")
    blob = analyze.remote(run_id)
    dest = HERE / "runs" / run_id
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
        try:
            tf.extractall(dest, filter="data")
        except TypeError:
            tf.extractall(dest)
    print(f"\nresults: {dest}\nopen {dest / 'analysis' / 'REPORT.md'}")
