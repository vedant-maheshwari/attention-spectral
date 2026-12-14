"""Test 19: restore. Is the damage from sharpening reversible, when does it get locked
in, and where does it come from? Llama-3-8B-Instruct, edit at layer 14, benchmark v4,
"examples" prompt: the same setup and questions as run crucial_20261213_012815.

  source ~/Desktop/cameo/cameo/bin/activate
  cd ~/Desktop/attention/pilot
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_restore.py --dry-run   # plan + cost
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_restore.py             # the run

  options: --run-id <id> (continue)   --budget-usd 12   --usd-per-gpu-hour 2.5
           --n-shards 8   --conds S2_r16,S2_noplan (a subset of the main conditions)
           --old-run crucial_20261213_012815 (local folder with the B / S2 / R2 answers)
           --dry-run   --analyze-only

NEW MODAL ACCOUNT: create the secret "huggingface-secret" (key HF_TOKEN, a token with
access to meta-llama/Meta-Llama-3-8B-Instruct) before the first run. The volumes
"attention-pilot" and "huggingface_cache" are created automatically; the model is
downloaded once by the calibration step and cached.

WHY GENERATION AND NOT RE-READING THE NORMAL TEXT
  On the normal model's own text, S2 does not lower the right person's margin at
  steps >= 2 any more than rotations do (margin change +0.01 vs -0.54 / -0.26).
  The extra failures under S2 are mostly WRONG RELATION at steps >= 2 (18.8% of
  questions vs 8.8% for rotations, 7.5% normal, with the relation matcher fixed on
  2026-12-13); wrong-person lookups are not raised (25.0% vs 30.0%). The damage shows up in what the model chooses to write,
  so every condition here generates its own answer.

CONDITIONS (main = pilot.jsonl items 100-199 of h = 2-5, 400 questions; all at S2 size)
  19a  S2_keepquiet   sharpen, then put the quiet (weak) directions back: only the boost
                      part of S2 at its original scale (smaller than S2; size reported)
  19b  S2_r15/16/18/22  sharpen at layer 14, then subtract exactly that change from the
                      residual stream at the input of layer L. Layers 14..L-1 have
                      already reacted to it; that reaction is not removed.
       R2_d0_r16      the same restore on a rotation (control for the restore itself)
  19c  S2_genonly     edit only on the generated answer, not on the prompt
       S2_promptonly  edit only on the prompt, not on the generated answer
       S2_noplan      edit everywhere except while the model writes its "Relations:"
                      line (the plan), i.e. until the first "Step"
  check (first 25 per hop): B and S2 again, compared token-by-token with the old run
  B, S2 and the 8 rotations R2_d0..d7 on main come from the old run (identical
  questions; stage A showed the normal model gives identical text across days/GPUs).

SIZE: same definition as before. Calibration refits S2 and R2_d0 with the same data and
seeds; the report compares them with the old run's operators.

PRE-SPECIFIED DECISION RULES (outcome = hops right before the first mistake;
damage D(c) = c - mean of the 8 R2; gain(c) = c - S2; CIs: 95%, questions and draws
resampled, stratified by hop)
  restore at L   REVERSIBLE if gain CI > 0 and D CI includes 0;
                 PARTLY if gain CI > 0 and D CI < 0;  LOCKED IN if gain CI includes 0.
                 Point of no return = the first L (15, 16, 18, 22) that is LOCKED IN.
  keepquiet      CUT CAUSES IT if gain CI > 0 and D CI includes 0; otherwise the boost
                 alone still does damage.
  where          for genonly / promptonly / noplan: share of S2's damage that remains,
                 D(c) / D(S2). noplan: PLAN if gain CI > 0 and D CI includes 0.
  Secondary outcome: wrong relation at a step >= 2 (per question).
"""
from __future__ import annotations

import io
import json
import tarfile
import time
from pathlib import Path

import modal

import modal_cot_experiment as ex
import modal_crucial as mc
import spectral_metrics as sm

HERE = Path(__file__).resolve().parent
RESULTS = ex.RESULTS
LAYER = mc.LAYER
OFFSET, N_PER_HOP, N_CHECK = 100, 100, 25
COND = {
    "B": {}, "S2": {"op": "S2"},
    "S2_keepquiet": {"op": "S2", "part": "top"},
    "S2_r15": {"op": "S2", "restore": 15}, "S2_r16": {"op": "S2", "restore": 16},
    "S2_r18": {"op": "S2", "restore": 18}, "S2_r22": {"op": "S2", "restore": 22},
    "R2_d0_r16": {"op": "R2_d0", "restore": 16},
    "S2_genonly": {"op": "S2", "where": "gen"},
    "S2_promptonly": {"op": "S2", "where": "prompt"},
    "S2_noplan": {"op": "S2", "where": "noplan"},
}
CHECK_CONDS = ["B", "S2"]
MAIN_CONDS = [c for c in COND if c not in CHECK_CONDS]
RESTORE_L = [15, 16, 18, 22]

app = modal.App("attention-restore")
image = mc.image.add_local_python_source("modal_crucial")
volume = ex.volume
GPU_KW = dict(image=image, gpu="A100", timeout=4 * 60 * 60, secrets=[ex.hf_secret],
              volumes={RESULTS: volume, "/root/.cache/huggingface": ex.hf_cache},
              retries=modal.Retries(max_retries=3, initial_delay=5.0))


# ============================================================ 1. calibrate
@app.function(**GPU_KW)
def calibrate(run_id: str, cal_items: list, max_new: int) -> dict:
    import modal_crucial as m
    m.OPS_PLAN = {2.0: 1}                       # only S2 and R2_d0 are needed
    info = m.calibrate.get_raw_f()(run_id, cal_items, max_new)
    ex.hf_cache.commit()                        # keep the downloaded model for the shards
    return info


# ============================================================ 2. answers
@app.function(**GPU_KW)
def run_shard(run_id: str, shard: int, units: list, max_new: int, deadline_s: float) -> dict:
    import numpy as np
    import torch

    t0 = time.time()
    tag = f"restore_s{shard:02d}_{int(t0)}"
    volume.reload()
    out = Path(RESULTS) / run_id
    rdir = out / "records"
    rdir.mkdir(parents=True, exist_ok=True)
    done = set()
    for p in rdir.glob("*.jsonl"):
        for line in p.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            done.add((r["id"], r["cond"]))
    todo = [(u, [c for c in u["conds"] if (u["item"]["id"], c) not in done]) for u in units]
    todo = [(u, cs) for u, cs in todo if cs]
    print(f"shard {shard}: {len(todo)}/{len(units)} questions left", flush=True)
    if not todo:
        return {"shard": shard, "left": 0, "status": "done"}

    saved = torch.load(out / "operators.pt", map_location="cuda")
    mu, V, OPS = saved["mu"], saved["V"], saved["ops"]
    OPS["S2_top"] = {"kind": "S", "coeff": OPS["S2"]["coeff"].clamp_min(0), "gamma": 2.0}
    tok, model, eos = ex._load(ex.MODEL_ID)
    layers = model.model.layers

    class Hook:
        def __init__(self, spec, P):
            name = spec.get("op")
            self.op = None if name is None else OPS["S2_top" if spec.get("part") == "top"
                                                     else name]
            self.where, self.P = spec.get("where"), P
            self.pos, self.plan_end, self.d, self.h, self.dres = 0, None, None, None, []
            self.hs = [layers[LAYER].register_forward_pre_hook(self._pre, with_kwargs=True),
                       layers[LAYER].self_attn.o_proj.register_forward_hook(self._edit)]
            if spec.get("restore") is not None and self.op is not None:
                self.hs.append(layers[spec["restore"]].register_forward_pre_hook(
                    self._restore, with_kwargs=True))

        def _mask(self, n):
            p = torch.arange(self.pos, self.pos + n, device="cuda")
            # "gen" starts at the last prompt token (P-1), whose output is the first
            # answer token. NOTE: the size calibration and modal_crucial count P-1 as
            # prompt (gen = positions >= P), so genonly / promptonly and dres_gen here
            # are off by that one token from the old run's split.
            gen = p >= self.P - 1
            if self.where == "gen":
                return gen
            if self.where == "prompt":
                return ~gen
            if self.where == "noplan":
                return ~gen | (p >= self.plan_end) if self.plan_end is not None else ~gen
            return torch.ones_like(gen)

        def _pre(self, _m, args, kwargs):
            self.h = ex._hidden(args, kwargs).detach()[0].float()

        def _edit(self, _m, _a, o):
            if self.op is None:
                self.d = None
                return None
            y = o[0].float()
            d = sm.edit_delta(self.op, mu, V, y) * self._mask(y.shape[0])[:, None]
            self.d = d
            self.dres.extend((d.norm(dim=-1) / (self.h + y).norm(dim=-1)).tolist())
            return (y + d).unsqueeze(0).to(o.dtype)

        def _restore(self, _m, args, kwargs):
            if self.d is None:
                return None
            h = ex._hidden(args, kwargs)
            h2 = h - self.d.unsqueeze(0).to(h.dtype)
            if args:
                return (h2,) + tuple(args[1:]), kwargs
            kwargs["hidden_states"] = h2
            return args, kwargs

        def remove(self):
            for h in self.hs:
                h.remove()

    def greedy(ids, hk):
        """Same calls as ex._greedy (prompt in one pass, then one token at a time),
        with the position counter the masks need."""
        with torch.no_grad():
            hk.pos = 0
            o = model(input_ids=torch.tensor([ids], device="cuda"), use_cache=True)
            hk.pos = len(ids)
            past, gen = o.past_key_values, [int(o.logits[0, -1].argmax())]
            while len(gen) < max_new and gen[-1] not in eos:
                if hk.where == "noplan" and hk.plan_end is None and \
                        "Step" in tok.decode(gen, skip_special_tokens=True):
                    hk.plan_end = hk.pos          # edit back on from the first "Step" token
                o = model(input_ids=torch.tensor([[gen[-1]]], device="cuda"),
                          past_key_values=past, use_cache=True)
                hk.pos += 1
                past = o.past_key_values
                gen.append(int(o.logits[0, -1].argmax()))
        return gen

    rf = open(rdir / f"{tag}.jsonl", "a")
    last_commit, n_done, status = time.time(), 0, "done"
    for u, conds in todo:
        if time.time() - t0 > deadline_s:
            status = "budget"
            break
        item = u["item"]
        c_ids = ex._encode(tok, ex._cot_prompt(item, "examples"))
        P = len(c_ids)
        for name in conds:
            spec = COND[name]
            hk = Hook(spec, P)
            try:
                gen = greedy(c_ids, hk)
            finally:
                hk.remove()
            sc = ex._parse(tok, item, gen)
            dr = np.array(hk.dres) if hk.dres else np.zeros(0)
            rf.write(json.dumps({
                "id": item["id"], "hop": item["hop"],
                "set": "check" if name in CHECK_CONDS else "main", "cond": name,
                "restore": spec.get("restore"), "where": spec.get("where"),
                "part": spec.get("part"),
                **{k: v for k, v in sc.items() if k not in ("step_tokens", "step_name_tok")},
                "gen_ids": gen, "gen_tokens": len(gen),
                "truncated": len(gen) >= max_new and gen[-1] not in eos,
                "plan_end": hk.plan_end,
                "dres_prompt": float(dr[1:P - 1].mean()) if len(dr) >= P else None,
                "dres_gen": float(dr[P - 1:].mean()) if len(dr) > P else None,
            }) + "\n")
        rf.flush()
        n_done += 1
        if time.time() - last_commit > 60:
            mc._log_spend(out, tag, t0)
            volume.commit()
            last_commit = time.time()
        print(f"[{time.time() - t0:5.0f}s] shard {shard}: {n_done}/{len(todo)} "
              f"{item['id']} ({len(conds)} conditions)", flush=True)
    rf.close()
    mc._log_spend(out, tag, t0)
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
    for p in (out / "records").glob("*.jsonl") if (out / "records").exists() else []:
        for line in p.read_text().splitlines():
            try:
                r = json.loads(line)
                done.add((r["id"], r["cond"]))
            except json.JSONDecodeError:
                pass
    return {"gpu_seconds": spent, "done": sorted(done),
            "has_ops": (out / "operators.pt").exists()}


@app.function(image=image, volumes={RESULTS: volume}, timeout=30 * 60)
def fetch(run_id: str) -> bytes:
    volume.reload()
    run = Path(RESULTS) / run_id
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for p in run.rglob("*"):
            if p.is_file() and p.suffix not in (".pt", ".npz"):
                tf.add(p, arcname=str(p.relative_to(run)))
    return buf.getvalue()


# ============================================================ 3. analysis (local, CPU)
def analyze_restore(new: Path, old: Path, n_boot: int = 4000, seed: int = 0) -> str:
    import numpy as np

    rng = np.random.default_rng(seed)
    import rescore  # local only: re-label error types with the fixed relation matcher

    new_recs, _ = mc._load_dir(new)
    old_recs, _ = mc._load_dir(old)
    its = rescore.items()
    rescore.apply(new_recs, its)
    rescore.apply(old_recs, its)
    R2 = [f"R2_d{d}" for d in range(8)]
    T = {}
    for r in old_recs:
        if r["set"] == "main" and r["cond"] in ["B", "S2"] + R2:
            T.setdefault(r["id"], {})[r["cond"]] = r
    for r in new_recs:
        if r["set"] == "main":
            T.setdefault(r["id"], {})[r["cond"]] = r
    for q in T.values():
        for r in q.values():
            r["wrong_rel2"] = r["first_error_type"] == "wrong_relation" and \
                (r["first_error_k"] or 0) >= 2
    L, S = [], {}

    def pct(x):
        return f"{100 * x:+.1f}" if x == x else "n/a"

    # ------------------------------------------------ checks
    chk = {}
    for c in CHECK_CONDS:
        rs = [r for r in new_recs if r["set"] == "check" and r["cond"] == c]
        olds ={o["id"]: o for o in old_recs if o["cond"] == c and o["set"] == "main"}
        same = [r["gen_ids"] == olds[r["id"]]["gen_ids"] for r in rs if r["id"] in olds]
        chk[c] = (float(np.mean(same)) if same else float("nan"), len(same))
    L += ["# Test 19: restore", "",
          f"New run `{new.name}`, compared with `{old.name}` (B, S2, 8 rotations). "
          f"Edit at layer {LAYER}. Outcome = hops right before the first mistake unless "
          "stated. CIs: 95%, questions (stratified by hop) and rotation draws resampled.",
          "", "## Checks", ""]
    for c, (v, n) in chk.items():
        L.append(f"- {c} on the check questions: identical text to the old run on "
                 f"{100 * v:.1f}% of {n}")
    try:
        oi = json.loads((old / "operators.json").read_text())["ops"]
        ni = json.loads((new / "operators.json").read_text())["ops"]
        for k, f in (("S2", "c"), ("R2_d0", "tau")):
            L.append(f"- operator {k}: {f} old {oi[k][f]:.6f}, new {ni[k][f]:.6f}; "
                     f"size old {oi[k]['gen']:.4f}, new {ni[k]['gen']:.4f}")
    except (FileNotFoundError, KeyError):
        L.append("- operators: could not compare (operators.json missing)")
    S["checks"] = chk

    # ------------------------------------------------ bootstrap
    def boot(ids, fn):
        """fn(q, rotation_name) -> value; questions and the 8 draws resampled."""
        hops = np.array([T[i]["S2"]["hop"] for i in ids])
        groups = [np.where(hops == h)[0] for h in sorted(set(hops))]
        M = np.array([[fn(T[i], d) for d in R2] for i in ids], float)
        bs = []
        for _ in range(n_boot):
            qi = np.concatenate([rng.choice(g, len(g)) for g in groups])
            di = rng.integers(0, len(R2), len(R2))
            bs.append(M[np.ix_(qi, di)].mean())
        bs = np.array(bs)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return {"est": float(M.mean()), "lo": float(lo), "hi": float(hi), "n": len(ids)}

    def boot_ratio(ids, c, m):
        """Share of S2's damage that is left: D(c) / D(S2)."""
        hops = np.array([T[i]["S2"]["hop"] for i in ids])
        groups = [np.where(hops == h)[0] for h in sorted(set(hops))]
        cv = np.array([float(T[i][c][m]) for i in ids])
        sv = np.array([float(T[i]["S2"][m]) for i in ids])
        Rm = np.array([[float(T[i][d][m]) for d in R2] for i in ids])
        est = (cv.mean() - Rm.mean()) / (sv.mean() - Rm.mean())
        bs = []
        for _ in range(n_boot):
            qi = np.concatenate([rng.choice(g, len(g)) for g in groups])
            di = rng.integers(0, len(R2), len(R2))
            r_ = Rm[np.ix_(qi, di)].mean()
            den = sv[qi].mean() - r_
            bs.append((cv[qi].mean() - r_) / den if abs(den) > 1e-9 else np.nan)
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        return float(est), float(lo), float(hi)

    def ci(b):
        return f"{pct(b['est'])}  [{pct(b['lo'])}, {pct(b['hi'])}]"

    base_ids = [i for i, q in T.items() if all(c in q for c in ["B", "S2"] + R2)]
    rot_m = {m: float(np.mean([float(T[i][d][m]) for i in base_ids for d in R2]))
             for m in ("steps_frac", "wrong_rel2")}
    s2_m = {m: float(np.mean([float(T[i]["S2"][m]) for i in base_ids]))
            for m in ("steps_frac", "wrong_rel2")}
    b_m = {m: float(np.mean([float(T[i]["B"][m]) for i in base_ids]))
           for m in ("steps_frac", "wrong_rel2")}
    L += ["", "## Results", "",
          f"Reference (old run, n={len(base_ids)}): normal {b_m['steps_frac']:.3f}, "
          f"S2 {s2_m['steps_frac']:.3f}, mean of 8 rotations {rot_m['steps_frac']:.3f}. "
          f"Wrong relation at a step >= 2: normal {b_m['wrong_rel2']:.3f}, "
          f"S2 {s2_m['wrong_rel2']:.3f}, rotations {rot_m['wrong_rel2']:.3f}.", "",
          "| condition | n | size (gen) | hops right | wrong relation (step >= 2) | "
          "damage D = c - R2 | gain = c - S2 | share of S2 damage left |",
          "|---|---|---|---|---|---|---|---|"]
    res = {}
    for c in ["S2"] + MAIN_CONDS:
        ids = [i for i in base_ids if c in T[i]]
        if not ids:
            continue
        D = boot(ids, lambda q, d, c=c: float(q[c]["steps_frac"]) - float(q[d]["steps_frac"]))
        G = boot(ids, lambda q, _d, c=c: float(q[c]["steps_frac"])
                 - float(q["S2"]["steps_frac"]))
        Dw = boot(ids, lambda q, d, c=c: float(q[c]["wrong_rel2"]) - float(q[d]["wrong_rel2"]))
        sh = boot_ratio(ids, c, "steps_frac") if c != "S2" else (1.0, 1.0, 1.0)
        dg = [T[i][c]["dres_gen"] for i in ids if T[i][c].get("dres_gen") is not None]
        acc = float(np.mean([float(T[i][c]["steps_frac"]) for i in ids]))
        wr = float(np.mean([float(T[i][c]["wrong_rel2"]) for i in ids]))
        res[c] = {"n": len(ids), "acc": acc, "wrong_rel2": wr, "D": D, "gain": G, "Dw": Dw,
                  "share_left": sh, "size": float(np.mean(dg)) if dg else float("nan")}
        L.append(f"| {c} | {len(ids)} | {res[c]['size']:.4f} | {acc:.3f} | {wr:.3f} "
                 f"({pct(Dw['est'])} vs R2) | {ci(D)} | "
                 f"{'-' if c == 'S2' else ci(G)} | "
                 f"{'-' if c == 'S2' else f'{sh[0]:.2f}  [{sh[1]:.2f}, {sh[2]:.2f}]'} |")
    S["results"] = res

    def above(b):
        return b["lo"] > 0

    def below(b):
        return b["hi"] < 0

    L += ["", "## 19b: delayed restore (when is the damage locked in?)", ""]
    no_return = None
    for Lr in RESTORE_L:
        c = f"S2_r{Lr}"
        if c not in res:
            continue
        g, D = res[c]["gain"], res[c]["D"]
        v = ("REVERSIBLE" if above(g) and not below(D) else
             "PARTLY" if above(g) else "LOCKED IN")
        res[c]["verdict"] = v
        if v == "LOCKED IN" and no_return is None:
            no_return = Lr
        L.append(f"- restore at layer {Lr}: **{v}**  (gain {ci(g)}, damage left {ci(D)})")
    L.append(f"- **Point of no return:** " +
             (f"layer {no_return}" if no_return else "none of the tested layers"))
    S["point_of_no_return"] = no_return
    if "R2_d0_r16" in res:
        ids = [i for i in base_ids if "R2_d0_r16" in T[i]]
        hops = np.array([T[i]["S2"]["hop"] for i in ids])
        v = np.array([float(T[i]["R2_d0_r16"]["steps_frac"]) - float(T[i]["R2_d0"]["steps_frac"])
                      for i in ids])
        groups = [np.where(hops == h)[0] for h in sorted(set(hops))]
        bs = [np.concatenate([v[rng.choice(g, len(g))] for g in groups]).mean()
              for _ in range(n_boot)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        L.append(f"- control: restoring a rotation at layer 16 changes it by "
                 f"{pct(v.mean())} [{pct(lo)}, {pct(hi)}] (R2_d0_r16 - R2_d0)")

    L += ["", "## 19a: put the quiet directions back", ""]
    if "S2_keepquiet" in res:
        g, D = res["S2_keepquiet"]["gain"], res["S2_keepquiet"]["D"]
        v = "CUT CAUSES IT" if above(g) and not below(D) else \
            "BOOST ALONE STILL DAMAGES" if below(D) else "UNCLEAR"
        res["S2_keepquiet"]["verdict"] = v
        L.append(f"- **{v}** (gain {ci(g)}, damage left {ci(D)}; this edit is smaller than "
                 f"S2: size {res['S2_keepquiet']['size']:.4f})")

    L += ["", "## 19c: where does the damage come from?", ""]
    for c, what in (("S2_genonly", "edit only while the answer is written"),
                    ("S2_promptonly", "edit only while the prompt is read"),
                    ("S2_noplan", "edit everywhere except the Relations (plan) line")):
        if c in res:
            sh = res[c]["share_left"]
            L.append(f"- {what}: share of S2 damage left {sh[0]:.2f} [{sh[1]:.2f}, {sh[2]:.2f}]"
                     f"; damage {ci(res[c]['D'])}")
    if "S2_noplan" in res:
        g, D = res["S2_noplan"]["gain"], res["S2_noplan"]["D"]
        v = "PLAN" if above(g) and not below(D) else "NOT ONLY THE PLAN"
        res["S2_noplan"]["verdict"] = v
        L.append(f"- noplan verdict: **{v}**")

    (new / "analysis").mkdir(exist_ok=True)
    (new / "analysis" / "summary.json").write_text(json.dumps(S, indent=1, default=float))
    text = "\n".join(L) + "\n"
    (new / "analysis" / "REPORT.md").write_text(text)
    return text


# ============================================================ entry point
@app.local_entrypoint()
def main(run_id: str = "", n_shards: int = 8, budget_usd: float = 12.0,
         usd_per_gpu_hour: float = 2.5, sec_per_answer: float = 2.6, max_new: int = 300,
         conds: str = "", old_run: str = "crucial_20261213_012815", dry_run: bool = False,
         analyze_only: bool = False):
    run_id = run_id or f"restore_{time.strftime('%Y%m%d_%H%M%S')}"
    old = HERE / "runs" / old_run
    if not (old / "records").exists():
        raise SystemExit(f"old run not found locally: {old}")
    print(f"run_id = {run_id}")
    main_conds = [c.strip() for c in conds.split(",") if c.strip()] or MAIN_CONDS
    bad = [c for c in main_conds if c not in MAIN_CONDS]
    if bad:
        raise SystemExit(f"unknown conditions {bad}; choose from {MAIN_CONDS}")
    if not analyze_only:
        pilot = [json.loads(l) for l in open(ex.BENCH / "pilot.jsonl")]
        by_hop = {}
        for it in pilot:
            by_hop.setdefault(it["hop"], []).append(it)
        units = []
        for h in (2, 3, 4, 5):
            for j, it in enumerate(by_hop[h][OFFSET:OFFSET + N_PER_HOP]):
                units.append({"item": it, "conds": (CHECK_CONDS if j < N_CHECK else [])
                              + main_conds})
        n_ans = sum(len(u["conds"]) for u in units)
        st = status.remote(run_id) if not dry_run else {"gpu_seconds": 0, "done": [],
                                                        "has_ops": False}
        done = {tuple(x) for x in st["done"]}
        left = sum(1 for u in units for c in u["conds"] if (u["item"]["id"], c) not in done)
        spent = st["gpu_seconds"] / 3600 * usd_per_gpu_hour
        overhead = n_shards * 150 + (0 if st["has_ops"] else 600)   # loads, calibration
        est = (left * sec_per_answer + overhead) / 3600 * usd_per_gpu_hour
        remain = budget_usd - spent
        print(f"{len(units)} questions, {n_ans} answers, {left} still to do\n"
              f"conditions: {', '.join(main_conds)} (+ {', '.join(CHECK_CONDS)} on "
              f"{4 * N_CHECK} check questions)\n"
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
                   for c in [x for x in cal if x["hop"] == h][:8]]   # same as the old run
            calibrate.remote(run_id, cal, max_new)
            st = status.remote(run_id)
            remain = budget_usd - st["gpu_seconds"] / 3600 * usd_per_gpu_hour
            deadline = max(300.0, remain * 3600 / usd_per_gpu_hour / n_shards)
            shards = [units[k::n_shards] for k in range(n_shards)]
            args = [(run_id, k, s, max_new, deadline) for k, s in enumerate(shards) if s]
            res = list(run_shard.starmap(args, return_exceptions=True))
            for r in res:
                print(r)
            if any(isinstance(r, dict) and r.get("left") for r in res) or \
                    any(not isinstance(r, dict) for r in res):
                print(f"\nNOT FINISHED. Continue with:\n  MODAL_IMAGE_BUILDER_VERSION=2025.06 "
                      f"modal run modal_restore.py --run-id {run_id} [--budget-usd ...]")
    blob = fetch.remote(run_id)
    dest = HERE / "runs" / run_id
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
        try:
            tf.extractall(dest, filter="data")
        except TypeError:
            tf.extractall(dest)
    print(analyze_restore(dest, old))
    print(f"\nresults: {dest}\nopen {dest / 'analysis' / 'REPORT.md'}")
