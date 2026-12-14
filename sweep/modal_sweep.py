"""The full sweep: models x layers x gamma x rotation draws (SWEEP_PLAN.md).

  cd sweep
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_sweep.py --stage screen --dry-run
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_sweep.py --stage screen
  ... (python freeze.py) ...
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_sweep.py --stage a --sweep-id <id>
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_sweep.py --stage b --sweep-id <id>

STAGES
  screen  normal model only, pilot split, 100 questions per hop (h = 2-5), every
          candidate model; 25 per hop answered twice (determinism). Writes
          runs/<id>/SCREEN.md with the pass/fail of the fixed screening rules.
  a       Tier A, primary depth (0.44): B, S at gamma 0.5/1.5/2/3, R (8 draws at
          gamma 2, 4 at the others) on 640 test questions (h = 2-5); plus 160 one-hop
          questions with B, S2, R2_d0..d3.
  b       Tier B, depths 0.25/0.62/0.80: S and 4 R draws at gamma 0.5 and 2.
  fetch   download the results only.

OPTIONS
  --sweep-id <id>   one id for the whole sweep (screen, a and b may share it)
  --models a,b,c    default: every candidate for screen, MAIN_MODELS for a and b
  --n-shards 8      containers per (model, layer) group
  --budget-usd 380  total for the sweep id, all stages and restarts
  --usd-per-gpu-hour 2.5   --sec-per-answer 2.7   (pilot measurements; check the bill)
  --dry-run         print the plan and cost, start nothing
  --smoke N         smoke test of tier a/b before freezing: the first N PILOT-split
                    questions per hop (never test questions), no freeze check, and a
                    sweep id that starts with "smoke_". Check it works, then discard.

WHAT A GROUP IS: one (model, layer). Each group calibrates its own operators on the
56 calibration questions (as in the pilot: sink token excluded, 99% energy subspace,
S_gamma = c s^gamma, R = exp(tau A) with tau bisected so the mean per-token change on
the reasoning tokens equals S_gamma's), then answers its questions.

SAVING / CONTINUING: every finished question is appended to the Modal volume
"attention-sweep" under /<sweep_id>/<model>/<L..>/records and committed about every
60 s. Re-running the same command with the same --sweep-id skips everything already
saved and re-uses the operators. GPU time is logged per container (spend/); shards
stop starting new questions when the budget is used up.
"""
from __future__ import annotations

import io
import json
import math
import re
import sys
import tarfile
import time
import zlib
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pilot"))      # local only; the image adds them
import modal_cot_experiment as ex    # noqa: E402  prompt, scorer (v2), greedy decoding
import spectral_metrics as sm        # noqa: E402  edit_delta (never edits the sink)
import sweep_config as cfg           # noqa: E402

RESULTS = "/results"
app = modal.App("attention-sweep")
image = ex.image.add_local_python_source("modal_cot_experiment", "sweep_config")
volume = modal.Volume.from_name("attention-sweep", create_if_missing=True)
BASE_KW = dict(image=image, timeout=4 * 60 * 60, secrets=[ex.hf_secret],
               volumes={RESULTS: volume, "/root/.cache/huggingface": ex.hf_cache},
               retries=modal.Retries(max_retries=3, initial_delay=5.0))
END_TOKENS = ["<|eot_id|>", "<|im_end|>", "<end_of_turn>", "<|endoftext|>", "</s>"]


def _log_spend(gdir: Path, tag: str, t0: float):
    d = gdir / "spend"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{tag}.json").write_text(json.dumps({"gpu_seconds": time.time() - t0,
                                               "updated": time.time()}))


# ============================================================ model helpers (GPU)
def _load(model_key: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    m = cfg.MODELS[model_key]
    tok = AutoTokenizer.from_pretrained(m["hf"])
    model = AutoModelForCausalLM.from_pretrained(
        m["hf"], dtype=torch.bfloat16, attn_implementation=m["attn"]).to("cuda").eval()
    n = len(model.model.layers)
    if n != m["layers"]:
        raise RuntimeError(f"{model_key}: config says {n} layers, table says {m['layers']}")
    eos = {tok.eos_token_id}
    gc = getattr(model, "generation_config", None)
    if gc is not None and gc.eos_token_id is not None:
        eos |= set(gc.eos_token_id if isinstance(gc.eos_token_id, list) else [gc.eos_token_id])
    for t in END_TOKENS:
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0 and i != tok.unk_token_id:
            eos.add(i)
    eos.discard(None)
    return tok, model, eos


def _edit_module(model, model_key: str, layer: int):
    lay = model.model.layers[layer]
    if cfg.MODELS[model_key]["edit"] == "o_proj":
        return lay.self_attn.o_proj
    return lay.post_attention_layernorm


# ============================================================ 1. calibration
def _calibrate(sweep_id: str, model_key: str, layer: int, plan: list, cal_items: list,
               max_new: int) -> dict:
    import torch

    volume.reload()
    gdir = Path(RESULTS) / sweep_id / cfg.group_dir(model_key, layer)
    if (gdir / "operators.json").exists() and (gdir / "operators.pt").exists():
        print(f"{model_key} L{layer}: operators already saved, re-using them", flush=True)
        return json.loads((gdir / "operators.json").read_text())
    t0 = time.time()
    tag = f"calibrate_{int(t0)}"
    gdir.mkdir(parents=True, exist_ok=True)
    tok, model, eos = _load(model_key)
    lay = model.model.layers[layer]
    emod = _edit_module(model, model_key, layer)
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
    N, Ys, Hs, Gs, ntok = 0, [], [], [], []
    for j, it in enumerate(cal_items):
        ids = ex._encode(tok, ex._cot_prompt(it, "examples"))
        g = [t for t in ex._greedy(model, ids, max_new, eos) if t not in eos]
        h1 = lay.register_forward_pre_hook(pre, with_kwargs=True)
        h2 = emod.register_forward_hook(hook)
        try:
            with torch.no_grad():
                model(input_ids=torch.tensor([ids + g], device="cuda"), use_cache=False)
        except Stop:
            pass
        finally:
            h1.remove()
            h2.remove()
        y, h = cur["y"][1:], cur["h"][1:]                  # position 0 = sink, excluded
        gm = torch.zeros(y.shape[0], dtype=torch.bool, device="cuda")
        gm[len(ids) - 1:] = True                           # positions >= P (y starts at 1)
        s1 += y.double().sum(0)
        s2 += y.double().T @ y.double()
        N += y.shape[0]
        Ys.append(y)
        Hs.append(h)
        Gs.append(gm)
        ntok.append(len(g))
        if (j + 1) % 8 == 0:
            print(f"[{time.time() - t0:5.0f}s] {model_key} L{layer} calibration "
                  f"{j + 1}/{len(cal_items)}", flush=True)
    Y, H, G = torch.cat(Ys), torch.cat(Hs), torch.cat(Gs)
    denom = (H + Y).norm(dim=-1)                           # residual after attention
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

    ops = {}
    info = {"model": model_key, "hf": cfg.MODELS[model_key]["hf"], "layer": layer,
            "edit": cfg.MODELS[model_key]["edit"], "r": r, "d_model": D,
            "n_cal": len(cal_items), "N_rows": N, "N_gen_rows": int(G.sum()),
            "mean_cal_cot_tokens": float(sum(ntok) / len(ntok)),
            "energy_top1": float(lam[0] / lam.sum()), "match_on": "gen", "ops": {}}

    def keep(name, op, **meta):
        ops[name] = op
        info["ops"][name] = {**meta, "gen": dres(op, "gen"), "prompt": dres(op, "prompt")}

    s = sig[:r]
    for g, n_draws in plan:
        c = torch.sqrt((s ** 2).sum() / (s ** (2 * g)).sum())
        S = {"kind": "S", "coeff": (c * s ** (g - 1) - 1).float(), "gamma": g}
        target = dres(S)
        keep(cfg.s_name(g), S, kind="S", gamma=g, c=float(c))
        for d in range(n_draws):
            seed = cfg.rot_seed(model_key, layer, g, d)
            gen_ = torch.Generator().manual_seed(seed)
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
            keep(cfg.r_name(g, d), R, kind="R", gamma=g, draw=d, seed=seed, tau=hi,
                 matched=matched, target=target)
        print(f"[{time.time() - t0:5.0f}s] {model_key} L{layer} gamma={g:g} fitted", flush=True)
    torch.save({"mu": muf.cpu(), "V": V.cpu(),
                "ops": {k: {kk: (vv.cpu() if torch.is_tensor(vv) else vv) for kk, vv in o.items()}
                        for k, o in ops.items()}}, gdir / "operators.pt")
    info["seconds"] = time.time() - t0
    (gdir / "operators.json").write_text(json.dumps(info, indent=1))
    _log_spend(gdir, tag, t0)
    volume.commit()
    for k, v in info["ops"].items():
        extra = {kk: v[kk] for kk in ("tau", "matched") if kk in v}
        print(f"  {model_key} L{layer} {k:8s} size(gen) {v['gen']:.4f}  {extra}", flush=True)
    return info


# ============================================================ 2. questions
def _run_shard(sweep_id: str, model_key: str, layer, tier: str, shard: int, units: list,
               max_new: int, deadline_s: float) -> dict:
    import numpy as np
    import torch

    t0 = time.time()
    lname = "screen" if layer is None else f"L{layer:02d}"
    tag = f"{tier}_{lname}_s{shard:02d}_{int(t0)}"
    volume.reload()
    gdir = Path(RESULTS) / sweep_id / cfg.group_dir(model_key, layer)
    rdir = gdir / "records"
    rdir.mkdir(parents=True, exist_ok=True)
    done = set()
    for p in rdir.glob("*.jsonl"):
        for line in p.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:                   # half-written last line
                continue
            done.add((r["id"], r["cond"]))
    todo = [(u, [c for c in u["conds"] if (u["item"]["id"], c) not in done]) for u in units]
    todo = [(u, cs) for u, cs in todo if cs]
    print(f"{model_key} {lname} shard {shard}: {len(todo)}/{len(units)} questions left",
          flush=True)
    if not todo:
        return {"group": cfg.group_dir(model_key, layer), "shard": shard, "left": 0,
                "status": "done"}

    OPS, mu, V = {}, None, None
    if layer is not None:
        saved = torch.load(gdir / "operators.pt", map_location="cuda")
        mu, V, OPS = saved["mu"], saved["V"], saved["ops"]
    tok, model, eos = _load(model_key)
    lay = model.model.layers[layer] if layer is not None else None
    emod = _edit_module(model, model_key, layer) if layer is not None else None

    class Hook:
        def __init__(self, op):
            self.op, self.capture, self.h, self.dres = op, False, None, []
            self.hs = [] if op is None else [
                lay.register_forward_pre_hook(self._pre, with_kwargs=True),
                emod.register_forward_hook(self._edit)]

        def _pre(self, _m, args, kwargs):
            self.h = ex._hidden(args, kwargs).detach()[0].float()

        def _edit(self, _m, _a, o):
            y = o[0].float()
            d = sm.edit_delta(self.op, mu, V, y)           # sink (position 0) never edited
            if self.capture:
                self.dres.extend((d.norm(dim=-1) / (self.h + y).norm(dim=-1)).tolist())
            return (y + d).unsqueeze(0).to(o.dtype)

        def remove(self):
            for h in self.hs:
                h.remove()

    rf = open(rdir / f"{tag}.jsonl", "a")
    last_commit, n_done, status = time.time(), 0, "done"
    for u, conds in todo:
        if time.time() - t0 > deadline_s:
            status = "budget"
            break
        item = u["item"]
        d_ids = ex._encode(tok, item["prompt"])
        c_ids = ex._encode(tok, ex._cot_prompt(item, "examples"))
        P = len(c_ids)
        cands = item["candidates"]
        first = {c: tok(c, add_special_tokens=False)["input_ids"][0] for c in cands}
        ai = cands.index(item["answer"])
        recs = []
        for name in conds:
            op = None if name in ("B", "B_rep") else OPS[name]
            hk = Hook(op)
            try:
                with torch.no_grad():
                    lg = model(input_ids=torch.tensor([d_ids], device="cuda"),
                               use_cache=False).logits[0, -1].float()
                lp = torch.log_softmax(lg, -1)
                cl = torch.tensor([float(lp[first[c]]) for c in cands])
                pr = torch.softmax(cl, 0)
                hk.dres, hk.capture = [], True
                gen = ex._greedy(model, c_ids, max_new, eos)
                hk.capture = False
                sc = ex._parse(tok, item, gen)
                dr = np.array(hk.dres)
            finally:
                hk.remove()
            o = OPS.get(name, {})
            text = sc["cot_text"]
            recs.append({
                "id": item["id"], "hop": item["hop"], "set": u["set"], "cond": name,
                "model": model_key, "layer": layer, "tier": tier,
                "kind": "B" if op is None else o["kind"], "gamma": o.get("gamma"),
                "draw": o.get("draw"),
                **{k: v for k, v in sc.items() if k not in ("step_tokens", "step_name_tok")},
                "has_answer_line": bool(re.search(r"Answer\s*:", text)),
                "gen_ids": gen, "gen_tokens": len(gen),
                "truncated": len(gen) >= max_new and gen[-1] not in eos,
                "first_token_collision": len(set(first.values())) < len(cands),
                "direct_p_answer": float(pr[ai]), "direct_correct": int(pr.argmax()) == ai,
                # positions >= P are reasoning tokens (the last prompt token P-1 is prompt)
                "dres_prompt": float(dr[1:P].mean()) if len(dr) > 1 else None,
                "dres_gen": float(dr[P:].mean()) if len(dr) > P else None,
            })
        for r in recs:
            rf.write(json.dumps(r) + "\n")
        rf.flush()
        n_done += 1
        if time.time() - last_commit > 60:
            _log_spend(gdir, tag, t0)
            volume.commit()
            last_commit = time.time()
        print(f"[{time.time() - t0:5.0f}s] {model_key} {lname} shard {shard}: "
              f"{n_done}/{len(todo)} {item['id']} ({len(conds)} conditions)", flush=True)
    rf.close()
    _log_spend(gdir, tag, t0)
    volume.commit()
    return {"group": cfg.group_dir(model_key, layer), "shard": shard,
            "left": len(todo) - n_done, "status": status, "seconds": time.time() - t0}


# one Modal function per GPU type (the 14B model needs 80 GB)
@app.function(gpu="A100", **BASE_KW)
def calibrate_a100(sweep_id: str, model_key: str, layer: int, plan: list, cal_items: list,
                   max_new: int) -> dict:
    return _calibrate(sweep_id, model_key, layer, plan, cal_items, max_new)


@app.function(gpu="A100-80GB", **BASE_KW)
def calibrate_a100_80(sweep_id: str, model_key: str, layer: int, plan: list, cal_items: list,
                      max_new: int) -> dict:
    return _calibrate(sweep_id, model_key, layer, plan, cal_items, max_new)


@app.function(gpu="A100", **BASE_KW)
def shard_a100(sweep_id: str, model_key: str, layer, tier: str, shard: int, units: list,
               max_new: int, deadline_s: float) -> dict:
    return _run_shard(sweep_id, model_key, layer, tier, shard, units, max_new, deadline_s)


@app.function(gpu="A100-80GB", **BASE_KW)
def shard_a100_80(sweep_id: str, model_key: str, layer, tier: str, shard: int, units: list,
                  max_new: int, deadline_s: float) -> dict:
    return _run_shard(sweep_id, model_key, layer, tier, shard, units, max_new, deadline_s)


def _run_all(jobs):
    """jobs: [(fn, args)]. Starts every call at once, then waits for all of them."""
    calls = [fn.spawn(*args) for fn, args in jobs]
    out = []
    for c in calls:
        try:
            out.append(c.get())
        except Exception as e:                 # noqa: BLE001  report, keep the others
            out.append(e)
    return out


CAL_FN = {"A100": calibrate_a100, "A100-80GB": calibrate_a100_80}
SHARD_FN = {"A100": shard_a100, "A100-80GB": shard_a100_80}


@app.function(image=image, volumes={RESULTS: volume}, timeout=10 * 60)
def status(sweep_id: str) -> dict:
    volume.reload()
    root = Path(RESULTS) / sweep_id
    spent, done, ops = 0.0, {}, []
    if root.exists():
        for p in root.glob("*/*/spend/*.json"):
            spent += json.loads(p.read_text())["gpu_seconds"]
        for g in root.glob("*/*"):
            key = f"{g.parent.name}/{g.name}"
            if (g / "operators.pt").exists():
                ops.append(key)
            s = set()
            for p in (g / "records").glob("*.jsonl") if (g / "records").exists() else []:
                for line in p.read_text().splitlines():
                    try:
                        r = json.loads(line)
                        s.add(f"{r['id']}|{r['cond']}")
                    except json.JSONDecodeError:
                        pass
            done[key] = sorted(s)
    return {"gpu_seconds": spent, "done": done, "has_ops": ops}


@app.function(image=image, volumes={RESULTS: volume}, timeout=30 * 60)
def fetch(sweep_id: str) -> bytes:
    volume.reload()
    root = Path(RESULTS) / sweep_id
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for p in root.rglob("*"):
            if p.is_file() and p.suffix != ".pt":
                tf.add(p, arcname=str(p.relative_to(root)))
    return buf.getvalue()


# ============================================================ entry point
def _plan_groups(stage: str, models: list[str], smoke: int = 0):
    """[(model, layer, tier, units)] for a stage. smoke > 0: pilot-split questions only."""
    tier = {"screen": "screen", "a": "a", "b": "b"}[stage]
    if smoke and tier != "screen":
        h = cfg.by_hop(cfg.load_jsonl(cfg.PILOT_BENCH / "pilot.jsonl"))
        sets = {"main": [it for k in cfg.MAIN_HOPS for it in h[k][:smoke]]}
        if tier == "a":
            sets["hop1"] = [it for k in cfg.CONTROL_HOPS for it in h[k][:smoke]]
    else:
        sets = cfg.question_sets(tier)
    out = []
    layers = {m: [None] if tier == "screen" else cfg.layers_for(m, tier) for m in models}
    for m in models:
        for L in layers[m]:
            units = [{"item": it, "set": qs, "conds": cfg.conditions(tier, qs)}
                     for qs, items in sets.items() for it in items]
            out.append((m, L, tier, units))
    return out


@app.local_entrypoint()
def main(stage: str = "screen", sweep_id: str = "", models: str = "", n_shards: int = 8,
         budget_usd: float = 380.0, usd_per_gpu_hour: float = 2.5,
         sec_per_answer: float = 2.7, max_new: int = cfg.MAX_NEW, dry_run: bool = False,
         smoke: int = 0):
    if stage not in ("screen", "a", "b", "fetch"):
        raise SystemExit("--stage must be screen, a, b or fetch")
    sweep_id = sweep_id or f"sweep_{time.strftime('%Y%m%d_%H%M%S')}"
    print(f"sweep_id = {sweep_id}")
    dest = cfg.RUNS / sweep_id
    if stage != "fetch":
        mlist = [m.strip() for m in models.split(",") if m.strip()] or \
            (cfg.SCREEN_MODELS if stage == "screen" else cfg.MAIN_MODELS)
        unknown = [m for m in mlist if m not in cfg.MODELS]
        if unknown:
            raise SystemExit(f"unknown models {unknown}; known: {list(cfg.MODELS)}")
        if smoke and not sweep_id.startswith("smoke_"):
            raise SystemExit("--smoke needs a --sweep-id that starts with smoke_")
        if stage in ("a", "b") and not smoke:
            bad = cfg.freeze_problems()
            if bad:
                raise SystemExit("refusing to run tier a/b:\n  " + "\n  ".join(bad))
        if not smoke and sweep_id.startswith("smoke_"):
            raise SystemExit("sweep ids starting with smoke_ are for --smoke runs only")
        groups = _plan_groups(stage, mlist, smoke)
        st = {"gpu_seconds": 0.0, "done": {}, "has_ops": []} if dry_run else status.remote(sweep_id)
        total_left, est_s = 0, 0.0
        print(f"\n{'group':22s} {'questions':>9s} {'answers':>8s} {'left':>7s}")
        for m, L, tier, units in groups:
            key = cfg.group_dir(m, L)
            done = set(st["done"].get(key, []))
            n_ans = sum(len(u["conds"]) for u in units)
            left = sum(1 for u in units for c in u["conds"] if f"{u['item']['id']}|{c}" not in done)
            total_left += left
            est_s += left * sec_per_answer * cfg.MODELS[m]["speed"] + n_shards * 150 + \
                (0 if (L is None or key in st["has_ops"]) else 300)
            print(f"{key:22s} {len(units):9d} {n_ans:8d} {left:7d}")
        spent = st["gpu_seconds"] / 3600 * usd_per_gpu_hour
        est = est_s / 3600 * usd_per_gpu_hour
        remain = budget_usd - spent
        print(f"\nstage {stage}: {total_left} answers to do, ~{est_s / 3600:.1f} GPU-hours, "
              f"~${est:.0f}; spent so far ~${spent:.0f} of ${budget_usd:.0f} "
              f"(at {sec_per_answer}s/answer, ${usd_per_gpu_hour}/GPU-hour)")
        if dry_run:
            return
        if remain <= 1:
            raise SystemExit("budget used up; raise --budget-usd to continue")
        if est > remain:
            print(f"!! estimate exceeds the remaining ${remain:.0f}: shards will stop early; "
                  "re-run with the same --sweep-id and a larger --budget-usd to finish")
        if total_left:
            cal = cfg.calibration_items()
            if stage in ("a", "b"):
                plan = [[g, n] for g, n in cfg.DRAWS[stage].items()]
                jobs = [(CAL_FN[cfg.MODELS[m]["gpu"]], (sweep_id, m, L, plan, cal, max_new))
                        for m, L, _, _ in groups]
                for r in _run_all(jobs):
                    if not isinstance(r, dict):
                        raise SystemExit(f"calibration failed: {r}")
                    bad = [k for k, v in r["ops"].items() if v.get("matched") is False]
                    print(f"calibrated {r['model']} L{r['layer']}: r={r['r']}, "
                          f"S2 size {r['ops'].get('S2', {}).get('gen', float('nan')):.4f}"
                          + (f"  UNMATCHED: {bad}" if bad else ""))
            st = status.remote(sweep_id)
            remain = budget_usd - st["gpu_seconds"] / 3600 * usd_per_gpu_hour
            n_jobs = sum(min(n_shards, len(u)) for _, _, _, u in groups)
            deadline = max(600.0, remain * 3600 / usd_per_gpu_hour / max(1, n_jobs))
            jobs = [(SHARD_FN[cfg.MODELS[m]["gpu"]],
                     (sweep_id, m, L, tier, k, units[k::n_shards], max_new, deadline))
                    for m, L, tier, units in groups for k in range(n_shards)
                    if units[k::n_shards]]
            res = _run_all(jobs)
            unfinished = [r for r in res if not isinstance(r, dict) or r.get("left")]
            for r in unfinished:
                print(r)
            if unfinished:
                print(f"\nNOT FINISHED ({len(unfinished)} shards). Continue with the same command "
                      f"and --sweep-id {sweep_id} [--budget-usd ...]")
            else:
                print("all shards finished")
    blob = fetch.remote(sweep_id)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
        try:
            tf.extractall(dest, filter="data")
        except TypeError:
            tf.extractall(dest)
    print(f"\nresults downloaded to {dest}")
    import sweep_analysis
    if any(dest.glob("*/screen/records")):
        print(sweep_analysis.screen_report(dest))
    if stage in ("a", "b"):
        print(f"analysis: python sweep_analysis.py {dest}")
