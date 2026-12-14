"""The five crucial tests, before any multi-model / multi-layer sweep.
Llama-3-8B-Instruct, edit at layer 14, benchmark v4, "examples" prompt.

  source ~/Desktop/cameo/cameo/bin/activate
  cd ~/Desktop/attention/pilot
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_crucial.py --stage a      # first
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_crucial.py --stage b --run-id <same id>

  options: --stage a | b | ab     --run-id <id> (continue / add a stage)
           --budget-usd 18        total for the run id, all stages and restarts
           --usd-per-gpu-hour 2.5 (A100 + CPU/RAM, approximate; check the Modal bill)
           --n-shards 8   --dry-run (print the plan and estimate, no GPU)
           --analyze-only

QUESTIONS (never used in any S/R run; only the unedited model saw them, in the
hop-accuracy run): pilot.jsonl items 100-199 of each hop.
  main   400 questions, 100 at each of h = 2, 3, 4, 5
  check  the first 25 per hop of main (100)
  hop1   100 one-hop questions

TESTS
  1 noise floor   check: B_rep (the normal model again) and S1 (an S edit with
                  gamma = 1, which must change nothing). Also compared locally with
                  the hop-accuracy run's answers to the same questions.
  2 main result   main: S2 vs 8 random rotations R2_d0..d7 of the same size.
                  (R2_d0, R2_d1 use the same seeds as earlier runs.)
  3 dose          main: S1.5, S3, each with 2 matched rotations (stage b).
  4 mechanism     main: S2top = only the boost part of S2 (strong directions up),
                  S2bot = only the cut part (weak directions down), each brought to
                  the same size as S2 (S2bot: if scaling up would flip a direction's
                  sign, the weakest directions are removed instead, as many as needed).
                  Their controls are the 8 R2 rotations (stage b).
  5 lookups or chaining?  hop1: B, S2, R2_d0, R2_d1; plus the step-by-step hazard
                  (chance that step k fails, given steps before it were right) in main.
  6 position or chaining?  (stage c) Later steps fail more under S2, but later steps
                  also come later in the text. Two tests separate the two:
          fill1   the same 100 one-hop questions as hop1, but the reply is started for
                  the model with neutral lines ("Relations: x / Note: ... / Note: ... /
                  Note: ... / Step 1:") so the single lookup sits about where step 3 sits
                  in a multi-hop answer (~43 tokens in). No chaining, late position.
                  B+fill, S2+fill, R2_d0+fill, R2_d1+fill (edit on everywhere, as before).
          late    h = 3-5 questions whose normal answer got steps 1 and 2 right. The
                  normal answer's own text up to "Step 3" is fed in with the edit OFF,
                  then the edit is switched ON and the model writes step 3 onward.
                  Chaining, but no edited tokens before it. B@3 (no edit: checks the
                  machinery), S2@3, R2_d0@3, R2_d1@3.
  Stage a = tests 1, 2, 5 (~4,600 answers). Stage b = tests 3, 4 (~3,200 answers).
  Stage c = test 6 (~400 + ~770 short answers, ~$1-1.5; use --n-shards 4).

SIZE MATCHING (as before): mean per-token |change in attention output| / |residual|
on generated tokens of the calibration answers. Spectral metrics only for
B, S2, R2_d0, R2_d1, S2top, S2bot on main (they cost time; the rest is accuracy only).

SAVING / CONTINUING: every finished question is appended to the Modal volume
"attention-pilot" under /<run_id>/ and committed every ~60 s. Re-running the same
command with --run-id <id> skips every (question, condition) already saved;
operators are re-used. Preempted GPUs are retried automatically. GPU time is logged
per container in spend/; a run stops starting new questions when the budget is used.

PRE-SPECIFIED DECISION RULES (outcome = hops right before the first mistake)
  1  PASS if B_rep gives identical text on >= 99% and S1 on 100% of check questions.
  2  CONFIRMED if S2 - mean(8 R2) < 0 with the 95% CI (questions AND draws resampled)
     below 0, and S2 is below at least 7 of the 8 draws.
  3  DOSE if (S_g - its rotations) gets more negative from 1.5 -> 2 -> 3
     (bootstrap slope CI below 0).
  4  QUIET DIRECTIONS if S2bot - R2 has CI below 0 and S2top - R2 does not;
     DOMINANT DIRECTIONS if the reverse; BOTH / NEITHER otherwise.
  5  LOOKUPS if S2's extra failure chance per step is similar on 1-hop questions and
     at each step k of multi-hop questions (no growth with k).
  6  (fixed before stage c was run) A = S2+fill - mean(R2+fill), step 1 right;
     L = S2@3 - mean(R2@3), chance of any mistake from step 3 on.
     CHAINING if A's CI is not above 0 and L's CI is above 0.
     POSITION if A's CI is above 0 and L's CI is not.
     BOTH if both CIs are above 0; UNCLEAR otherwise (say so; power is limited).
"""
from __future__ import annotations

import io
import json
import math
import tarfile
import time
import zlib
from pathlib import Path

import modal

import modal_cot_experiment as ex
import spectral_metrics as sm

HERE = Path(__file__).resolve().parent
RESULTS = ex.RESULTS
LAYER = 14
MON = [6, 14, 16, 18, 22, 30]
WIN = 12
OFFSET, N_PER_HOP, N_CHECK = 100, 100, 25
OPS_PLAN = {1.0: 0, 1.5: 2, 2.0: 8, 3.0: 2}          # gamma -> rotation draws
STAGES = {
    "a": {"main": ["B", "S2"] + [f"R2_d{d}" for d in range(8)],
          "check": ["B_rep", "S1"],
          "hop1": ["B", "S2", "R2_d0", "R2_d1"]},
    "b": {"main": ["B", "S1.5", "R1.5_d0", "R1.5_d1", "S3", "R3_d0", "R3_d1",
                   "S2top", "S2bot"]},
    "c": {"fill1": ["B+fill", "S2+fill", "R2_d0+fill", "R2_d1+fill"],
          "late": ["B@3", "S2@3", "R2_d0@3", "R2_d1@3"]},
}
SET_HOPS = {"hop1": [1], "fill1": [1], "late": [3, 4, 5]}     # others: 2-5
LATE_K = 3


def _base(name: str) -> str:
    """Operator behind a condition name: "S2+fill" -> "S2", "R2_d0@3" -> "R2_d0"."""
    return name.split("+")[0].split("@")[0]


def _fill_text(item) -> str:
    """Neutral lines that push the single lookup of a 1-hop question to about where
    step 3 starts in a multi-hop answer. No lookups, no new names."""
    x, rel = item["target_chain"][0], item["relation_path"][0]
    return (f"Relations: {rel}\nNote: The question is about {x}.\n"
            f"Note: There is one relation to follow, which is {rel}.\n"
            f"Note: The person to start from is {x}.\nStep 1:")


def _split_at_step(tok, gen, k):
    """Index of the generated token where the line "Step k:" starts (None if absent)."""
    import re
    m = re.search(rf"Step\s*{k}\s*:", tok.decode(gen, skip_special_tokens=True))
    if not m:
        return None
    for i in range(len(gen)):
        if len(tok.decode(gen[: i + 1], skip_special_tokens=True)) > m.start():
            return i
    return None
SPECTRAL = {"B", "S2", "R2_d0", "R2_d1", "S2top", "S2bot"}

app = modal.App("attention-crucial-tests")
image = ex.image.add_local_python_source("modal_cot_experiment")
volume = ex.volume
GPU_KW = dict(image=image, gpu="A100", timeout=4 * 60 * 60, secrets=[ex.hf_secret],
              volumes={RESULTS: volume, "/root/.cache/huggingface": ex.hf_cache},
              retries=modal.Retries(max_retries=3, initial_delay=5.0))


def _log_spend(out: Path, tag: str, t0: float):
    d = out / "spend"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{tag}.json").write_text(json.dumps({"gpu_seconds": time.time() - t0,
                                               "updated": time.time()}))


# ============================================================ 1. operators
@app.function(**GPU_KW)
def calibrate(run_id: str, cal_items: list, max_new: int) -> dict:
    import numpy as np
    import torch

    volume.reload()
    out = Path(RESULTS) / run_id
    if (out / "operators.json").exists() and (out / "operators.pt").exists():
        print("operators already saved: re-using them", flush=True)
        return json.loads((out / "operators.json").read_text())
    t0 = time.time()
    tag = f"calibrate_{int(t0)}"
    out.mkdir(parents=True, exist_ok=True)
    tok, model, eos = ex._load(ex.MODEL_ID)
    lay = model.model.layers[LAYER]
    D = model.config.hidden_size

    class Stop(Exception):
        pass

    cur = {}

    def pre(_m, args, kwargs):
        cur["h"] = ex._hidden(args, kwargs).detach()[0].float()

    def hook(_m, _a, o):
        cur["y"] = o.detach()[0].float()
        raise Stop

    s1 = torch.zeros(D, dtype=torch.float64, device="cuda")
    s2 = torch.zeros(D, D, dtype=torch.float64, device="cuda")
    N, Ys, Hs, Gs = 0, [], [], []
    for j, it in enumerate(cal_items):
        ids = ex._encode(tok, ex._cot_prompt(it, "examples"))
        g = [t for t in ex._greedy(model, ids, max_new, eos) if t not in eos]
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
        y, h = cur["y"][1:], cur["h"][1:]                  # position 0 = sink
        gm = torch.zeros(y.shape[0], dtype=torch.bool, device="cuda")
        gm[len(ids) - 1:] = True
        s1 += y.double().sum(0)
        s2 += y.double().T @ y.double()
        N += y.shape[0]
        Ys.append(y)
        Hs.append(h)
        Gs.append(gm)
        if (j + 1) % 8 == 0:
            print(f"[{time.time() - t0:5.0f}s] calibration {j + 1}/{len(cal_items)}", flush=True)
    Y, H, G = torch.cat(Ys), torch.cat(Hs), torch.cat(Gs)
    denom = (H + Y).norm(dim=-1)
    del Ys, Hs, H
    mu = s1 / N
    C = s2 / N - torch.outer(mu, mu)
    lam, vecs = torch.linalg.eigh((C + C.T) / 2)
    lam, vecs = lam.flip(0).clamp_min(0), vecs.flip(1)
    sig = lam.sqrt()
    cum = torch.cumsum(lam, 0) / lam.sum()
    r = int((cum < 0.99).sum()) + 1
    r = max(1, min(r, int((sig >= 1e-3 * sig[0]).sum())))
    V = vecs[:, :r].float().contiguous()
    muf = mu.float()
    Z = (Y - muf) @ V

    def dres(op, which="gen"):
        dz = Z * op["coeff"] if op["kind"] == "S" else Z @ op["QmI"]
        d = dz.norm(dim=-1) / denom
        return float(d[G].mean() if which == "gen" else d[~G].mean())

    def rot(A, tau):
        QmI = (torch.linalg.matrix_exp(tau * A)
               - torch.eye(r, dtype=torch.float64, device="cuda")).float()
        return {"kind": "R", "QmI": QmI}

    ops, info = {}, {"layer": LAYER, "r": r, "n_cal": len(cal_items), "N_rows": N,
                     "model": ex.MODEL_ID, "prompt": "examples", "match_on": "gen",
                     "ops": {}}

    def keep(name, op, **meta):
        ops[name] = op
        info["ops"][name] = {**meta, "gen": dres(op, "gen"), "prompt": dres(op, "prompt")}

    s = sig[:r]
    for g, n_draws in OPS_PLAN.items():
        c = torch.sqrt((s ** 2).sum() / (s ** (2 * g)).sum())
        S = {"kind": "S", "coeff": (c * s ** (g - 1) - 1).float(), "gamma": g}
        target = dres(S)
        keep(f"S{g:g}", S, kind="S", gamma=g, c=float(c))
        for d in range(n_draws):
            gen_ = torch.Generator().manual_seed(1000 + d)     # same seeds as earlier runs
            A = torch.randn(r, r, generator=gen_, dtype=torch.float64).to("cuda")
            A = (A - A.T) / 2
            A = A / torch.linalg.matrix_norm(A, ord=2)
            lo, hi = 0.0, math.pi
            matched = dres(rot(A, hi)) >= target
            if matched:
                for _ in range(30):
                    mid = (lo + hi) / 2
                    if dres(rot(A, mid)) < target:
                        lo = mid
                    else:
                        hi = mid
            R = rot(A, hi)
            R.update(gamma=g, draw=d, tau=hi)
            keep(f"R{g:g}_d{d}", R, kind="R", gamma=g, draw=d, tau=hi, matched=matched,
                 target=target)
        if g == 2.0:                                       # test 4: split S2 in two
            for part, co in (("top", S["coeff"].clamp_min(0)), ("bot", S["coeff"].clamp_max(0))):
                op = {"kind": "S", "coeff": co, "gamma": g}
                alpha = target / max(dres(op), 1e-12)      # size is linear in the scale
                co2, mode, k_cut = co * alpha, "scaled", None
                if part == "bot" and float(co2.min()) < -1.0:
                    # scaling would flip weak directions' sign. Instead remove the weakest
                    # directions completely, as many as needed to reach S2's size.
                    idx = torch.arange(r, device="cuda", dtype=torch.float32)

                    def cut(t):
                        return -(idx + 1 - t).clamp(0, 1)
                    lo, hi = 0.0, float(r)                   # cut from t onward
                    for _ in range(40):
                        mid = (lo + hi) / 2
                        if dres({"kind": "S", "coeff": cut(mid)}) >= target:
                            lo = mid
                        else:
                            hi = mid
                    co2, mode, k_cut = cut(lo), "truncate", lo
                op = {"kind": "S", "coeff": co2.float(), "gamma": g, "part": part}
                keep(f"S2{part}", op, kind="S", gamma=g, part=part, alpha=alpha, mode=mode,
                     k_cut=k_cut, n_dirs=int((co2 != 0).sum()), target=target)
        print(f"[{time.time() - t0:5.0f}s] gamma={g:g} fitted", flush=True)
    torch.save({"mu": muf.cpu(), "V": V.cpu(),
                "ops": {k: {kk: (vv.cpu() if torch.is_tensor(vv) else vv) for kk, vv in o.items()}
                        for k, o in ops.items()}}, out / "operators.pt")
    info["seconds"] = time.time() - t0
    (out / "operators.json").write_text(json.dumps(info, indent=1))
    _log_spend(out, tag, t0)
    volume.commit()
    for k, v in info["ops"].items():
        extra = {kk: v[kk] for kk in ("tau", "matched", "alpha", "n_dirs") if kk in v}
        print(f"  {k:8s} size(gen) {v['gen']:.4f}  {extra}", flush=True)
    return info


# ============================================================ 2. questions
@app.function(**GPU_KW)
def run_shard(run_id: str, stage: str, shard: int, units: list, max_new: int,
              deadline_s: float) -> dict:
    import numpy as np
    import torch

    t0 = time.time()
    tag = f"stage{stage}_s{shard:02d}_{int(t0)}"
    volume.reload()
    out = Path(RESULTS) / run_id
    rdir, sdir = out / "records", out / "spectral"
    rdir.mkdir(parents=True, exist_ok=True)
    sdir.mkdir(parents=True, exist_ok=True)
    done, b_gen, b_rec = set(), {}, {}
    for p in rdir.glob("*.jsonl"):
        for line in p.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:            # half-written last line
                continue
            done.add((r["id"], r["cond"]))
            if r["cond"] == "B":
                b_gen[r["id"]] = r["gen_ids"]
                b_rec[r["id"]] = r
    todo = [(u, [c for c in u["conds"] if (u["item"]["id"], c) not in done]) for u in units]
    todo = [(u, cs) for u, cs in todo if cs]
    print(f"shard {shard}: {len(todo)}/{len(units)} questions left", flush=True)
    if not todo:
        return {"shard": shard, "left": 0, "status": "done"}

    saved = torch.load(out / "operators.pt", map_location="cuda")
    mu, V, OPS = saved["mu"], saved["V"], saved["ops"]
    tok, model, eos = ex._load(ex.MODEL_ID)
    layers = model.model.layers

    class Hook:
        def __init__(self, op):
            self.op, self.capture, self.h, self.dres = op, False, None, []
            self.on = True                          # False: pass through (stage c "late")
            self.hs = [layers[LAYER].register_forward_pre_hook(self._pre, with_kwargs=True),
                       layers[LAYER].self_attn.o_proj.register_forward_hook(self._edit)]

        def _pre(self, _m, args, kwargs):
            self.h = ex._hidden(args, kwargs).detach()[0].float()

        def _edit(self, _m, _a, o):
            y = o[0].float()
            d = None if self.op is None or not self.on else sm.edit_delta(self.op, mu, V, y)
            if self.capture and self.on:
                self.dres.extend([0.0] * y.shape[0] if d is None else
                                 (d.norm(dim=-1) / (self.h + y).norm(dim=-1)).tolist())
            return None if d is None else (y + d).unsqueeze(0).to(o.dtype)

        def remove(self):
            for h in self.hs:
                h.remove()

    def greedy_late(ids_off, ids_on, n_new, hk):
        """Feed ids_off with the edit off, then ids_on and everything after with it on."""
        with torch.no_grad():
            hk.on = False
            o = model(input_ids=torch.tensor([ids_off], device="cuda"), use_cache=True)
            hk.on, hk.capture = True, True
            o = model(input_ids=torch.tensor([ids_on], device="cuda"),
                      past_key_values=o.past_key_values, use_cache=True)
            past, gen = o.past_key_values, [int(o.logits[0, -1].argmax())]
            while len(gen) < n_new and gen[-1] not in eos:
                o = model(input_ids=torch.tensor([[gen[-1]]], device="cuda"),
                          past_key_values=past, use_cache=True)
                past = o.past_key_values
                gen.append(int(o.logits[0, -1].argmax()))
            hk.capture = False
        return gen

    rf = open(rdir / f"{tag}.jsonl", "a")
    sf = open(sdir / f"{tag}.jsonl", "a")
    last_commit, n_done, status = time.time(), 0, "done"
    for u, conds in todo:
        if time.time() - t0 > deadline_s:
            status = "budget"
            break
        item, qset = u["item"], u["set"]
        d_ids = ex._encode(tok, item["prompt"])
        c_ids = ex._encode(tok, ex._cot_prompt(item, "examples"))
        P = len(c_ids)
        cands = item["candidates"]
        first = {c: tok(c, add_special_tokens=False)["input_ids"][0] for c in cands}
        ai = cands.index(item["answer"])
        seed = zlib.crc32(item["id"].encode())
        need_spec = qset == "main" and any(c in SPECTRAL and c != "B" for c in conds)
        base = plan = None
        recs, spec = [], []
        forced, split = [], None
        if qset == "fill1":
            forced = tok(_fill_text(item), add_special_tokens=False)["input_ids"]
        if qset == "late":
            br = b_rec.get(item["id"])
            if br is not None and br["steps_ok"] >= LATE_K - 1:
                split = _split_at_step(tok, b_gen[item["id"]], LATE_K)
            if split is None:                       # not eligible: mark done, nothing run
                for name in conds:
                    rf.write(json.dumps({"id": item["id"], "hop": item["hop"], "set": qset,
                                         "cond": name, "skipped": True}) + "\n")
                rf.flush()
                n_done += 1
                continue
        # B first (its text is what every condition re-reads for the spectral metrics)
        order = sorted(conds, key=lambda c: (c != "B", c == "B_rep"))
        if need_spec and "B" not in order:          # B already saved: rebuild its plan
            gen = b_gen[item["id"]]
            sc = ex._parse(tok, item, gen)
            plan = sm.make_plan(tok, item, sc, gen, P, eos, WIN, seed)
            _, base, _ = sm.measure(model, c_ids + plan["gen"], plan, None, LAYER, MON, None)
        for name in order:
            op = None if _base(name) in ("B", "B_rep") else OPS[_base(name)]
            hk = Hook(op)
            try:
                with torch.no_grad():
                    lg = model(input_ids=torch.tensor([d_ids], device="cuda"),
                               use_cache=False).logits[0, -1].float()
                lp = torch.log_softmax(lg, -1)
                cl = torch.tensor([float(lp[first[c]]) for c in cands])
                pr = torch.softmax(cl, 0)
                hk.dres = []
                if split is not None:               # stage c "late"
                    pre = b_gen[item["id"]][:split]
                    new = greedy_late(c_ids + pre[:-1], pre[-1:], max_new - split, hk)
                else:
                    hk.capture = True
                    new = ex._greedy(model, c_ids + forced, max_new - len(forced), eos)
                    hk.capture = False
                    pre = forced
                gen = pre + new
                sc = ex._parse(tok, item, gen)
                dr = np.array(hk.dres)
            finally:
                hk.remove()
            if qset == "main" and name in SPECTRAL:
                if name == "B":
                    plan = sm.make_plan(tok, item, sc, gen, P, eos, WIN, seed)
                edit = None if op is None else (lambda y, op=op: sm.edit_delta(op, mu, V, y))
                rows, ref, _ = sm.measure(model, c_ids + plan["gen"], plan, edit, LAYER, MON,
                                          None if name == "B" else base)
                if name == "B":
                    base = ref
                spec.extend({"id": item["id"], "hop": item["hop"], "cond": name, **r}
                            for r in rows)
            o = OPS.get(_base(name), {})
            extra = {}
            if qset == "fill1":
                st1 = sc["step_tokens"].get(1)
                extra = {"n_forced": len(forced), "lookup_tok": st1[0] if st1 else None}
            if split is not None:
                extra = {"split_tok": split, "b_same": gen == b_gen[item["id"]]}
            recs.append({
                "id": item["id"], "hop": item["hop"], "set": qset, "cond": name,
                "kind": "B" if op is None else o["kind"], "gamma": o.get("gamma"),
                "draw": o.get("draw"), "part": o.get("part"),
                **{k: v for k, v in sc.items() if k not in ("step_tokens", "step_name_tok")},
                "gen_ids": gen, "gen_tokens": len(gen),
                "truncated": len(gen) >= max_new and gen[-1] not in eos, **extra,
                "direct_p_answer": float(pr[ai]), "direct_correct": int(pr.argmax()) == ai,
                "dres_prompt": None if split is not None else float(dr[1:P].mean()),
                "dres_gen": (float(dr.mean()) if len(dr) else None) if split is not None
                else (float(dr[P:].mean()) if len(dr) > P else None),
            })
        for r in recs:
            rf.write(json.dumps(r) + "\n")
        for r in spec:
            sf.write(json.dumps(r) + "\n")
        rf.flush()
        sf.flush()
        n_done += 1
        if time.time() - last_commit > 60:
            _log_spend(out, tag, t0)
            volume.commit()
            last_commit = time.time()
        print(f"[{time.time() - t0:5.0f}s] shard {shard}: {n_done}/{len(todo)} "
              f"{item['id']} ({len(conds)} conditions)", flush=True)
    rf.close()
    sf.close()
    _log_spend(out, tag, t0)
    volume.commit()
    return {"shard": shard, "left": len(todo) - n_done, "status": status,
            "seconds": time.time() - t0}


@app.function(image=image, volumes={RESULTS: volume}, timeout=10 * 60)
def status(run_id: str) -> dict:
    volume.reload()
    out = Path(RESULTS) / run_id
    spent = sum(json.loads(p.read_text())["gpu_seconds"] for p in (out / "spend").glob("*.json")) \
        if (out / "spend").exists() else 0.0
    done = set()
    if (out / "records").exists():
        for p in (out / "records").glob("*.jsonl"):
            for line in p.read_text().splitlines():
                try:
                    r = json.loads(line)
                    done.add((r["id"], r["cond"]))
                except json.JSONDecodeError:
                    pass
    return {"gpu_seconds": spent, "done": sorted(done),
            "has_ops": (out / "operators.pt").exists()}


# ============================================================ 3. analysis (CPU)
def _load_dir(run: Path):
    recs, seen = [], set()
    for p in sorted((run / "records").glob("*.jsonl")):
        for line in p.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (r["id"], r["cond"]) not in seen:
                seen.add((r["id"], r["cond"]))
                recs.append(r)
    spec, sseen = [], set()
    for p in sorted((run / "spectral").glob("*.jsonl")) if (run / "spectral").exists() else []:
        for line in p.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = (r["id"], r["cond"], r["scope"], r.get("layer"), r.get("k"))
            if key not in sseen:
                sseen.add(key)
                spec.append(r)
    return recs, spec


def analyze_dir(run: Path, n_boot: int = 4000, seed: int = 0) -> str:
    import numpy as np

    rng = np.random.default_rng(seed)
    recs, spec = _load_dir(run)
    an = run / "analysis"
    an.mkdir(exist_ok=True)
    info = json.loads((run / "operators.json").read_text())
    ops, r_dim = info["ops"], info["r"]
    T = {}
    for r in recs:
        if r.get("skipped"):
            continue
        if r["set"] == "late":                      # any mistake from step LATE_K on
            r["late_fail"] = r["first_error_k"] is not None
        T.setdefault(r["set"] if r["set"] != "check" else "main", {}) \
         .setdefault(r["id"], {})[r["cond"]] = r
    main, hop1 = T.get("main", {}), T.get("hop1", {})
    OUT = {"steps_frac": "hops right", "chain_complete": "all hops right",
           "final_correct": "final answer right"}
    L, S = [], {}

    def pct(x):
        return f"{100 * x:+.1f}" if x == x else "n/a"

    def ids_with(tab, conds):
        return sorted(i for i, q in tab.items() if all(c in q for c in conds))

    def boot(tab, ids, fn, draws=None):
        """Paired, stratified by hop. fn(q, draw_idx) -> value. draws: list of R names
        resampled too (two-level bootstrap) when given."""
        hops = np.array([tab[i]["B"]["hop"] if "B" in tab[i] else
                         next(iter(tab[i].values()))["hop"] for i in ids])
        groups = [np.where(hops == h)[0] for h in sorted(set(hops))]
        if draws is None:
            v = np.array([fn(tab[i], None) for i in ids], float)
            est = v.mean()
            bs = np.array([np.concatenate([v[rng.choice(g, len(g))] for g in groups]).mean()
                           for _ in range(n_boot)])
        else:
            M = np.array([[fn(tab[i], d) for d in draws] for i in ids], float)  # q x draws
            est = M.mean()
            bs = []
            for _ in range(n_boot):
                qi = np.concatenate([rng.choice(g, len(g)) for g in groups])
                di = rng.integers(0, len(draws), len(draws))
                bs.append(M[np.ix_(qi, di)].mean())
            bs = np.array(bs)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
        return {"est": float(est), "lo": float(lo), "hi": float(hi), "p": float(p),
                "n": len(ids)}

    def fmt(b):
        return (f"{pct(b['est'])} pts  [{pct(b['lo'])}, {pct(b['hi'])}]  p={b['p']:.3f}  "
                f"(n={b['n']})")

    def contrast(tab, a, controls, m, two_level=False):
        ids = ids_with(tab, [a] + controls)
        if not ids:
            return None
        if two_level:
            return boot(tab, ids, lambda q, d: float(q[a][m]) - float(q[d][m]), controls)
        return boot(tab, ids, lambda q, _d: float(q[a][m])
                    - np.mean([float(q[c][m]) for c in controls]))

    # ---------------------------------------------------------- accuracy table
    conds = sorted({r["cond"] for r in recs if r["set"] in ("main", "check")},
                   key=lambda c: (c not in ("B", "B_rep"), c))
    L += ["# Crucial tests: results", "",
          f"Run `{run.name}`. Llama-3-8B-Instruct, edit at layer {LAYER}. "
          "Questions never used in an S/R run. Outcome = hops right before the first "
          "mistake unless stated. CIs: 95%, bootstrap over questions, stratified by hop.",
          "", "## Accuracy (main set, h = 2-5)", "",
          "| condition | n | hops right | all hops right | final right | size (gen) |",
          "|---|---|---|---|---|---|"]
    acc = {}
    for c in conds:
        rs = [q[c] for q in main.values() if c in q]
        if not rs:
            continue
        a = {m: float(np.mean([float(r[m]) for r in rs])) for m in OUT}
        dg = [r["dres_gen"] for r in rs if r["dres_gen"] is not None]
        a["size"] = float(np.mean(dg)) if dg else float("nan")
        acc[c] = a
        L.append(f"| {c} | {len(rs)} | {a['steps_frac']:.3f} | {a['chain_complete']:.3f} | "
                 f"{a['final_correct']:.3f} | {a['size']:.4f} |")
    S["accuracy"] = acc

    # ---------------------------------------------------------- test 1
    L += ["", "## Test 1: noise floor", ""]
    t1 = {}
    for c in ("B_rep", "S1"):
        ids = ids_with(main, ["B", c])
        if not ids:
            continue
        same = float(np.mean([main[i][c]["gen_ids"] == main[i]["B"]["gen_ids"] for i in ids]))
        d = boot(main, ids, lambda q, _d, c=c: q[c]["steps_frac"] - q["B"]["steps_frac"])
        t1[c] = {"identical": same, "diff": d}
        L.append(f"- **{c} vs B**: identical text on {100 * same:.1f}% of {len(ids)} "
                 f"questions; hops right {fmt(d)}")
    if t1:
        ok = t1.get("B_rep", {}).get("identical", 0) >= .99 and \
            t1.get("S1", {}).get("identical", 0) >= .999
        t1["verdict"] = "PASS" if ok else "FAIL: runs are not reproducible; investigate first"
        L.append(f"- **Verdict: {t1['verdict']}**")
    S["test1"] = t1

    # ---------------------------------------------------------- test 2
    R2 = [f"R2_d{d}" for d in range(8)]
    R2have = [c for c in R2 if c in acc]
    if "S2" in acc and R2have:
        L += ["", "## Test 2: sharpening vs 8 random rotations of the same size", ""]
        t2 = {"per_metric": {}}
        for m, lab in OUT.items():
            b = contrast(main, "S2", R2have, m, two_level=True)
            t2["per_metric"][m] = b
            L.append(f"- S2 - mean(R2), {lab}: {fmt(b)}  (questions and draws resampled)")
        per = {c: contrast(main, "S2", [c], "steps_frac") for c in R2have}
        below = sum(acc["S2"]["steps_frac"] < acc[c]["steps_frac"] for c in R2have)
        rm = np.array([acc[c]["steps_frac"] for c in R2have])
        L += ["", "| rotation | hops right | S2 - this rotation |", "|---|---|---|"]
        L += [f"| {c} | {acc[c]['steps_frac']:.3f} | {fmt(per[c])} |" for c in R2have]
        L.append(f"\nS2 = {acc['S2']['steps_frac']:.3f}; rotations {rm.mean():.3f} "
                 f"(spread between draws SD {rm.std(ddof=1) if len(rm) > 1 else 0:.3f}, "
                 f"range {rm.min():.3f}-{rm.max():.3f}). S2 is below {below} of {len(R2have)}.")
        b = t2["per_metric"]["steps_frac"]
        ok = b["hi"] < 0 and below >= min(7, len(R2have) - 1)
        t2.update(per_draw=per, below=below, n_draws=len(R2have),
                  verdict="CONFIRMED" if ok else "NOT CONFIRMED")
        L.append(f"- **Verdict: {t2['verdict']}** (rule: CI below 0 and S2 below >= 7 of 8)")
        S["test2"] = t2

    # ---------------------------------------------------------- test 3
    dose = {}
    for g, Rs in ((1.5, ["R1.5_d0", "R1.5_d1"]), (2, ["R2_d0", "R2_d1"]), (3, ["R3_d0", "R3_d1"])):
        sname = f"S{g:g}"
        if sname in acc and all(c in acc for c in Rs):
            dose[g] = {"vs_R": contrast(main, sname, Rs, "steps_frac"),
                       "vs_B": contrast(main, sname, ["B"], "steps_frac"),
                       "sizes": [ops[c]["gen"] for c in [sname] + Rs],
                       "matched": all(ops[c].get("matched", True) for c in Rs)}
    if len(dose) == 3:
        L += ["", "## Test 3: dose response", "",
              "| gamma | S - its 2 rotations | S - normal | size S / R | rotations reach size? |",
              "|---|---|---|---|---|"]
        for g, d in dose.items():
            L.append(f"| {g:g} | {fmt(d['vs_R'])} | {pct(d['vs_B']['est'])} | "
                     f"{d['sizes'][0]:.3f} / {np.mean(d['sizes'][1:]):.3f} | {d['matched']} |")
        ids = ids_with(main, ["S1.5", "S2", "S3", "R1.5_d0", "R1.5_d1", "R2_d0", "R2_d1",
                              "R3_d0", "R3_d1"])
        x = np.log2([1.5, 2, 3])
        x = x - x.mean()

        def slope(q, _d):
            ys = [q[f"S{g:g}"]["steps_frac"] - np.mean([q[f"R{g:g}_d{k}"]["steps_frac"]
                                                        for k in (0, 1)]) for g in (1.5, 2, 3)]
            return float((x * np.array(ys)).sum() / (x ** 2).sum())
        sl = boot(main, ids, slope)
        verdict = "DOSE RESPONSE" if sl["hi"] < 0 else "NO CLEAR DOSE RESPONSE"
        L.append(f"\nSlope of (S - R) per doubling of gamma: {fmt(sl)}")
        L.append(f"- **Verdict: {verdict}** (rule: slope CI below 0)")
        S["test3"] = {"dose": {str(k): v for k, v in dose.items()}, "slope": sl,
                      "verdict": verdict}

    # ---------------------------------------------------------- test 4
    if all(c in acc for c in ("S2top", "S2bot")) and R2have:
        L += ["", "## Test 4: which half of the sharpening does the damage?", "",
              f"S2top: only the boost (strong directions up), scaled x{ops['S2top']['alpha']:.2f}, "
              f"{ops['S2top']['n_dirs']} directions. S2bot: only the cut (weak directions "
              f"down), {ops['S2bot'].get('mode')}"
              f"{'' if ops['S2bot'].get('k_cut') is None else ' from direction %.0f of %d' % (ops['S2bot']['k_cut'], r_dim)}, "
              f"{ops['S2bot']['n_dirs']} directions changed. Calibration size: S2 "
              f"{ops['S2']['gen']:.4f}, top {ops['S2top']['gen']:.4f}, "
              f"bot {ops['S2bot']['gen']:.4f}.", ""]
        t4 = {c: contrast(main, c, R2have, "steps_frac", two_level=True)
              for c in ("S2top", "S2bot", "S2")}
        t4["top_minus_bot"] = contrast(main, "S2top", ["S2bot"], "steps_frac")
        for c in ("S2", "S2top", "S2bot"):
            L.append(f"- {c} - mean(R2): {fmt(t4[c])}")
        L.append(f"- S2top - S2bot: {fmt(t4['top_minus_bot'])}")
        top, bot = t4["S2top"]["hi"] < 0, t4["S2bot"]["hi"] < 0
        verdict = {(False, True): "QUIET DIRECTIONS (the cut does the damage)",
                   (True, False): "DOMINANT DIRECTIONS (the boost does the damage)",
                   (True, True): "BOTH halves hurt",
                   (False, False): "NEITHER half alone is clearly worse than rotation"}[(top, bot)]
        if ops["S2bot"]["gen"] < .9 * ops["S2"]["gen"]:
            verdict += " (note: S2bot could not reach S2's size; it is smaller)"
        t4["verdict"] = verdict
        L.append(f"- **Verdict: {verdict}**")
        S["test4"] = t4

    # ---------------------------------------------------------- test 5
    if hop1 or "S2" in acc:
        L += ["", "## Test 5: single lookups or chaining?", ""]
        t5 = {}
        if hop1 and all(any(c in q for q in hop1.values()) for c in ("B", "S2", "R2_d0")):
            Rh = [c for c in ("R2_d0", "R2_d1") if any(c in q for q in hop1.values())]
            a1 = {c: float(np.mean([q[c]["steps_frac"] for q in hop1.values() if c in q]))
                  for c in ["B", "S2"] + Rh}
            t5["hop1_acc"] = a1
            t5["hop1"] = contrast(hop1, "S2", Rh, "steps_frac")
            L.append("1-hop questions, first step right: " +
                     ", ".join(f"{c} {v:.3f}" for c, v in a1.items()))
            L.append(f"- S2 - R2 on 1-hop: {fmt(t5['hop1'])}")
        Rk = [c for c in ("R2_d0", "R2_d1") if c in acc]
        if "S2" in acc and Rk:
            L += ["", "Chance that step k fails, given steps before it were right (main set):",
                  "", "| step k | at risk | B | S2 | R2 (d0, d1) | S2 - R2 |", "|---|---|---|---|---|---|"]
            haz = {}
            ids = ids_with(main, ["B", "S2"] + Rk)

            def h_of(c, k):
                risk = [main[i][c] for i in ids if main[i][c]["hop"] >= k
                        and main[i][c]["steps_ok"] >= k - 1]
                fail = sum(r["steps_ok"] == k - 1 for r in risk)
                return (fail / len(risk) if risk else float("nan")), len(risk)
            for k in range(1, 6):
                hb, n = h_of("B", k)
                hs, _ = h_of("S2", k)
                hr = float(np.mean([h_of(c, k)[0] for c in Rk]))
                haz[k] = {"B": hb, "S2": hs, "R2": hr, "excess": hs - hr, "n": n}
                L.append(f"| {k} | {n} | {hb:.3f} | {hs:.3f} | {hr:.3f} | {pct(hs - hr)} |")
            t5["hazard"] = haz
            ex_k = [v["excess"] for v in haz.values() if v["n"] >= 50]
            if len(ex_k) >= 3:
                kk = np.array([k for k, v in haz.items() if v["n"] >= 50], float)
                sl = float(np.polyfit(kk, ex_k, 1)[0])
                t5["excess_slope_per_step"] = sl
                L.append(f"\nExcess failure chance changes by {pct(sl)} pts per later step "
                         "(near 0 = the same damage at every lookup).")
        S["test5"] = t5
        L.append("- **Verdict:** read with the rule in the script header: similar excess on "
                 "1-hop and at every step k = damage to single lookups, not to chaining.")

    # ---------------------------------------------------------- test 6 (stage c)
    fill1, late = T.get("fill1", {}), T.get("late", {})
    if fill1 or late:
        L += ["", "## Test 6: position or chaining?", ""]
        t6, A, Lt = {}, None, None
        Rf = [c for c in ("R2_d0+fill", "R2_d1+fill") if any(c in q for q in fill1.values())]
        if fill1 and Rf and any("S2+fill" in q for q in fill1.values()):
            a = {c: float(np.mean([q[c]["steps_frac"] for q in fill1.values() if c in q]))
                 for c in ["B+fill", "S2+fill"] + Rf}
            lk = [q[c]["lookup_tok"] for q in fill1.values() for c in q
                  if q[c].get("lookup_tok") is not None]
            A = contrast(fill1, "S2+fill", Rf, "steps_frac")
            t6["fill1_acc"], t6["fill1"] = a, A
            L += ["**Delayed single lookup (no chaining, late position).** The lookup line "
                  f"starts at token {np.median(lk):.0f} of the reply (median; step 3 of a "
                  "multi-hop answer starts at ~43, step 1 at ~12).", "",
                  "Step 1 right: " + ", ".join(f"{c} {v:.3f}" for c, v in a.items()),
                  f"- A = S2+fill - R2+fill: {fmt(A)}"]
            both = {i: {**hop1[i], **fill1[i]} for i in fill1 if i in hop1}
            Rp = [c for c in ("R2_d0", "R2_d1") if c + "+fill" in Rf]
            ids = ids_with(both, ["S2", "S2+fill"] + Rp + [c + "+fill" for c in Rp])
            if ids:
                sub = {i: both[i] for i in ids}
                t6["fill_minus_plain"] = inter = boot(sub, ids, lambda q, _d: (
                    float(q["S2+fill"]["steps_frac"])
                    - np.mean([float(q[c + "+fill"]["steps_frac"]) for c in Rp]))
                    - (float(q["S2"]["steps_frac"])
                       - np.mean([float(q[c]["steps_frac"]) for c in Rp])))
                L.append(f"- change from the plain 1-hop result (delayed - plain): {fmt(inter)}")
        Rl = [c for c in ("R2_d0@3", "R2_d1@3") if any(c in q for q in late.values())]
        if late and Rl and any("S2@3" in q for q in late.values()):
            a = {c: float(np.mean([q[c]["late_fail"] for q in late.values() if c in q]))
                 for c in ["B@3", "S2@3"] + Rl if any(c in q for q in late.values())}
            same = [q["B@3"]["b_same"] for q in late.values() if "B@3" in q]
            Lt = contrast(late, "S2@3", Rl, "late_fail")
            t6["late_fail"], t6["late"] = a, Lt
            t6["b_at3_identical"] = float(np.mean(same)) if same else None
            ref = {}
            for c in ["S2", "R2_d0", "R2_d1"]:
                rs = [q[c] for q in main.values() if c in q and q[c]["hop"] >= LATE_K
                      and q[c]["steps_ok"] >= LATE_K - 1]
                ref[c] = float(np.mean([r["first_error_k"] is not None for r in rs])) \
                    if rs else float("nan")
            t6["full_edit_ref"] = ref["S2"] - np.mean([ref["R2_d0"], ref["R2_d1"]])
            L += ["", "**Edit switched on only from step 3 (chaining, nothing edited before "
                  f"it).** {len(late)} questions (h = 3-5, normal answer right at steps 1-2).",
                  "", "Any mistake from step 3 on: " +
                  ", ".join(f"{c} {v:.3f}" for c, v in a.items())]
            if same:
                L.append(f"- B@3 reproduces the normal answer exactly on "
                         f"{100 * np.mean(same):.1f}% (machinery check; small numeric "
                         "differences are possible)")
            L += [f"- L = S2@3 - R2@3: {fmt(Lt)}",
                  f"- for reference, edit on all the way (stage a, same kind of count): "
                  f"{pct(t6['full_edit_ref'])} pts"]
        if A and Lt:
            above = lambda b: b["lo"] > 0
            v = ("CHAINING" if not above(A) and above(Lt) else
                 "POSITION" if above(A) and not above(Lt) else
                 "BOTH" if above(A) and above(Lt) else "UNCLEAR")
            t6["verdict"] = v
            L.append(f"- **Verdict: {v}** (rule fixed in the script header before the run)")
        S["test6"] = t6

    # ---------------------------------------------------------- spectral (subset)
    if spec:
        L += ["", "## Spectral metrics (B, S2, R2_d0, R2_d1, S2top, S2bot; identical text)", ""]
        sc = [c for c in ("B", "S2", "R2_d0", "R2_d1", "S2top", "S2bot")
              if any(r["cond"] == c for r in spec)]
        dec = [r for r in spec if r["scope"] == "decision"]
        L += ["| condition | right lookups that flip | margin of wrong lookups |", "|---|---|---|"]
        flips = {}
        for c in sc:
            rr = [r for r in dec if r["cond"] == c and r["status"] == "right"]
            ww = [r for r in dec if r["cond"] == c and r["status"] != "right"]
            flips[c] = float(np.mean([r["margin"] <= 0 for r in rr])) if rr else float("nan")
            L.append(f"| {c} | {flips[c]:.4f} (n={len(rr)}) | "
                     f"{np.mean([r['margin'] for r in ww]) if ww else float('nan'):.2f} |")
        L += ["", "Reasoning tokens: stable rank / overlap with normal directions, by layer", "",
              "| condition | " + " | ".join(str(x) for x in MON) + " |",
              "|---|" + "---|" * len(MON)]
        for c in sc:
            cells = []
            for lay in MON:
                rr = [r for r in spec if r["cond"] == c and r["scope"] == "reasoning"
                      and r["layer"] == lay]
                sr = np.mean([r["srank"] for r in rr]) if rr else float("nan")
                ob = [r["overlap_base"] for r in rr if "overlap_base" in r]
                cells.append("-" if sr != sr else
                             f"{sr:.2f} / {np.mean(ob):.2f}" if ob else f"{sr:.2f}")
            L.append(f"| {c} | " + " | ".join(cells) + " |")
        S["spectral"] = {"flip_rate": flips}

    S["n_records"] = len(recs)
    (an / "summary.json").write_text(json.dumps(S, indent=1, default=float))
    text = "\n".join(L) + "\n"
    (an / "REPORT.md").write_text(text)
    return text


@app.function(image=image, volumes={RESULTS: volume}, timeout=60 * 60)
def analyze(run_id: str) -> bytes:
    volume.reload()
    run = Path(RESULTS) / run_id
    text = analyze_dir(run)
    volume.commit()
    print(text, flush=True)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for p in run.rglob("*"):
            if p.is_file() and p.suffix not in (".pt", ".npz"):
                tf.add(p, arcname=str(p.relative_to(run)))
    return buf.getvalue()


def _cross_run_check(dest: Path) -> str:
    """Test 1, part 2: the normal model here vs the hop-accuracy run (another day,
    another container) on the same questions."""
    prev = sorted((HERE / "runs").glob("hop_acc_*_examples/records.jsonl"))
    if not prev:
        return ""
    old = {}
    for line in prev[-1].read_text().splitlines():
        r = json.loads(line)
        old[r["id"]] = r["gen_ids"]
    recs, _ = _load_dir(dest)
    same = n = 0
    for r in recs:
        if r["cond"] == "B" and r["id"] in old:
            a, b = r["gen_ids"], old[r["id"]]
            k = min(len(a), len(b))
            n += 1
            same += a[:k] == b[:k] and (len(a) == len(b) or r["truncated"])
    if not n:
        return ""
    return (f"\n## Test 1b: normal model vs the hop-accuracy run (other day, other GPU)\n\n"
            f"- Identical text on {same}/{n} questions ({100 * same / n:.1f}%), "
            f"compared with `{prev[-1].parent.name}`.\n")


# ============================================================ entry point
@app.local_entrypoint()
def main(stage: str = "a", run_id: str = "", n_shards: int = 8, budget_usd: float = 18.0,
         usd_per_gpu_hour: float = 2.5, sec_per_answer: float = 2.6, max_new: int = 300,
         dry_run: bool = False, analyze_only: bool = False):
    run_id = run_id or f"crucial_{time.strftime('%Y%m%d_%H%M%S')}"
    print(f"run_id = {run_id}")
    if not analyze_only:
        if not stage or any(s not in STAGES for s in stage):
            raise SystemExit("--stage must be a, b, c or a combination such as ab")
        pilot = [json.loads(l) for l in open(ex.BENCH / "pilot.jsonl")]
        by_hop = {}
        for it in pilot:
            by_hop.setdefault(it["hop"], []).append(it)
        units = {}
        for s in stage:
            for qset, conds in STAGES[s].items():
                hops = SET_HOPS.get(qset, [2, 3, 4, 5])
                n = N_CHECK if qset == "check" else N_PER_HOP
                for h in hops:
                    for it in by_hop[h][OFFSET:OFFSET + n]:
                        new_set = qset in ("fill1", "late")
                        key = (it["id"], qset) if new_set else it["id"]
                        sname = qset if new_set else ("hop1" if h == 1 else "main")
                        u = units.setdefault(key, {"item": it, "conds": [], "set": sname})
                        u["conds"] += [c for c in conds if c not in u["conds"]]
        units = sorted(units.values(), key=lambda u: (u["item"]["hop"], u["item"]["id"]))
        n_ans = sum(len(u["conds"]) for u in units)
        st = status.remote(run_id) if not dry_run else {"gpu_seconds": 0, "done": [],
                                                        "has_ops": False}
        done = {tuple(x) for x in st["done"]}
        left = sum(1 for u in units for c in u["conds"] if (u["item"]["id"], c) not in done)
        spent = st["gpu_seconds"] / 3600 * usd_per_gpu_hour
        overhead = n_shards * 150 + (0 if st["has_ops"] else 300)     # model loads, calibration
        est = (left * sec_per_answer + overhead) / 3600 * usd_per_gpu_hour
        remain = budget_usd - spent
        print(f"stage {stage}: {len(units)} questions, {n_ans} answers, {left} still to do\n"
              f"spent so far ~${spent:.2f} of ${budget_usd:.2f}; this call needs ~${est:.2f} "
              f"(at {sec_per_answer}s/answer, ${usd_per_gpu_hour}/GPU-hour)")
        if dry_run:
            return
        if remain <= 0.3:
            raise SystemExit("budget used up; raise --budget-usd to continue")
        if est > remain:
            print(f"!! estimate exceeds the remaining ${remain:.2f}: shards will stop early; "
                  "re-run with the same --run-id and a larger --budget-usd to finish")
        if left:
            cal = [json.loads(l) for l in open(ex.BENCH / "calibration.jsonl")]
            cal = [c for h in sorted({c["hop"] for c in cal})
                   for c in [x for x in cal if x["hop"] == h][:8]]
            calibrate.remote(run_id, cal, max_new)
            st = status.remote(run_id)
            remain = budget_usd - st["gpu_seconds"] / 3600 * usd_per_gpu_hour
            deadline = max(300.0, remain * 3600 / usd_per_gpu_hour / n_shards)
            shards = [units[k::n_shards] for k in range(n_shards)]
            args = [(run_id, stage, k, s, max_new, deadline) for k, s in enumerate(shards) if s]
            res = list(run_shard.starmap(args, return_exceptions=True))
            for r in res:
                print(r)
            if any(isinstance(r, dict) and r.get("left") for r in res) or \
                    any(not isinstance(r, dict) for r in res):
                print(f"\nNOT FINISHED. Continue with:\n  modal run modal_crucial.py "
                      f"--stage {stage} --run-id {run_id} [--budget-usd ...]")
    blob = analyze.remote(run_id)
    dest = HERE / "runs" / run_id
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
        try:
            tf.extractall(dest, filter="data")
        except TypeError:
            tf.extractall(dest)
    extra = _cross_run_check(dest)
    if extra:
        with open(dest / "analysis" / "REPORT.md", "a") as f:
            f.write(extra)
        print(extra)
    print(f"\nresults: {dest}\nopen {dest / 'analysis' / 'REPORT.md'}")
