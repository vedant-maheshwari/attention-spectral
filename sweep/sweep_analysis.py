#!/usr/bin/env python3
"""Pre-registered analysis of the sweep (SWEEP_PLAN.md section 2). Frozen by freeze.py.

  python sweep_analysis.py runs/<sweep_id>            -> runs/<sweep_id>/analysis/
  python sweep_analysis.py runs/<sweep_id> --screen   -> SCREEN.md only

Outcome: share of hops right before the first mistake (steps_frac). Every contrast is
paired by question: S_gamma minus the mean of its matched rotations R_gamma_d*. CIs
come from a two-level bootstrap: questions resampled within hop, rotation draws
resampled too. Pooled = mean of the per-model estimates (each model counts once);
its bootstrap combines independent per-model resamples.

Decision rules (fixed in advance)
  H1   pooled S2 - R2 on hops right, primary depth: SUPPORTED if the 95% CI is below 0.
  H1-m per model: one-sided p = share of bootstrap estimates >= 0; Holm across models
       at alpha 0.025; a model is SUPPORTED if it survives Holm.
  H2   pooled dose slope of (S_g - R_g) on log2 gamma, gamma 1.5/2/3: SUPPORTED if
       the 95% CI is below 0.
  H3   pooled S2 - R2 on "first mistake is a wrong relation at step 2 or later":
       SUPPORTED if the 95% CI is above 0.
  H4   pooled S2 - R2 on 1-hop questions (step 1 right): SPARED if the 90% CI lies
       inside +-3 points (equivalence); HARMED if the 95% CI is below 0; else UNCLEAR.
  E1, E2 exploratory: layer profile (S2 - R2 and S0.5 - R0.5 at every depth) and
       flattening (S0.5 - R0.5). Reported with CIs, no decision.
Only questions with every needed condition saved enter a contrast; missing answers
are listed in the report. Unparseable answers count as wrong (steps_frac 0).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import zlib
from pathlib import Path

import numpy as np

import sweep_config as cfg

N_BOOT = 10_000
WRONG_REL = "wrong_rel2"


# ------------------------------------------------------------------ loading
def load_group(gdir: Path):
    recs, seen = [], set()
    for p in sorted((gdir / "records").glob("*.jsonl")):
        for line in p.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (r["id"], r["cond"]) in seen:
                continue
            seen.add((r["id"], r["cond"]))
            r[WRONG_REL] = (r.get("first_error_type") == "wrong_relation"
                            and (r.get("first_error_k") or 0) >= 2)
            recs.append(r)
    ops = json.loads((gdir / "operators.json").read_text()) \
        if (gdir / "operators.json").exists() else None
    return recs, ops


def tables(recs):
    T = {}
    for r in recs:
        T.setdefault(r["set"], {}).setdefault(r["id"], {})[r["cond"]] = r
    return T


# ------------------------------------------------------------------ bootstrap
class Boot:
    """One set of question resamples (stratified by hop) shared by every contrast of a
    (model, layer, set), so contrasts can be combined inside each bootstrap draw (the
    dose slope). Rotation draws are resampled per contrast. Seeded: reproducible."""

    def __init__(self, tab, n_boot=N_BOOT, seed=0):
        self.tab, self.n_boot = tab, n_boot
        self.ids = sorted(tab)
        hops = np.array([next(iter(tab[i].values()))["hop"] for i in self.ids])
        groups = [np.where(hops == h)[0] for h in sorted(set(hops))]
        rng = np.random.default_rng(seed)
        self.QI = np.empty((n_boot, len(self.ids)), dtype=np.int32)
        for b in range(n_boot):
            self.QI[b] = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups]) \
                if groups else []
        self.cache = {}

    def contrast(self, s, rs, outcome):
        key = (s, tuple(rs), outcome)
        if key in self.cache:
            return self.cache[key]
        M = np.full((len(self.ids), len(rs)), np.nan)
        for j, i in enumerate(self.ids):
            q = self.tab[i]
            if s in q and all(r in q for r in rs):
                M[j] = [float(q[s][outcome]) - float(q[r][outcome]) for r in rs]
        ok = ~np.isnan(M[:, 0])
        if not ok.any():
            self.cache[key] = None
            return None
        rng = np.random.default_rng(zlib.crc32(repr(key).encode()))
        nd = len(rs)
        bs = np.empty(self.n_boot)
        for b in range(self.n_boot):
            di = rng.integers(0, nd, nd)
            bs[b] = np.nanmean(M[self.QI[b]][:, di])
        out = {"est": float(np.nanmean(M)), "bs": bs, "n": int(ok.sum()), "draws": nd}
        self.cache[key] = out
        return out


def summ(est, bs, level=95):
    a = (100 - level) / 2
    lo, hi = np.percentile(bs, [a, 100 - a])
    return {"est": float(est), "lo": float(lo), "hi": float(hi),
            "p_ge0": float((bs >= 0).mean()), "p_le0": float((bs <= 0).mean())}


def pts(x):
    return "n/a" if x is None or x != x else f"{100 * x:+.1f}"


def fmt(s, level=95):
    if s is None:
        return "n/a"
    return f"{pts(s['est'])} [{pts(s['lo'])}, {pts(s['hi'])}]"


def holm(pvals, alpha):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    ok = [False] * len(pvals)
    for rank, i in enumerate(order):
        if pvals[i] <= alpha / (len(pvals) - rank):
            ok[i] = True
        else:
            break
    return ok


def rnames(g, n):
    return [cfg.r_name(g, d) for d in range(n)]


# ------------------------------------------------------------------ screening
def screen_report(run: Path) -> str:
    L = ["# Screening (normal model, pilot split, hops 2-5)", "",
         f"Rules fixed in advance: hops right in [{cfg.SCREEN_ACC[0]:.0%}, "
         f"{cfg.SCREEN_ACC[1]:.0%}] and parseable answers >= {cfg.SCREEN_PARSE:.0%}.", "",
         "| model | answers | hops right | by hop (2/3/4/5) | parseable | truncated | "
         "same text twice | verdict |", "|---|---|---|---|---|---|---|---|"]
    for g in sorted(run.glob("*/screen")):
        recs, _ = load_group(g)
        B = [r for r in recs if r["cond"] == "B"]
        if not B:
            continue
        acc = np.mean([r["steps_frac"] for r in B])
        byh = "/".join(f"{100 * np.mean([r['steps_frac'] for r in B if r['hop'] == h]):.0f}"
                       for h in cfg.MAIN_HOPS if any(r["hop"] == h for r in B))
        parse = np.mean([r["n_steps_written"] >= 1 and r["has_answer_line"] for r in B])
        trunc = np.mean([r["truncated"] for r in B])
        bg = {r["id"]: r["gen_ids"] for r in B}
        rep = [r for r in recs if r["cond"] == "B_rep" and r["id"] in bg]
        same = np.mean([r["gen_ids"] == bg[r["id"]] for r in rep]) if rep else float("nan")
        ok = cfg.SCREEN_ACC[0] <= acc <= cfg.SCREEN_ACC[1] and parse >= cfg.SCREEN_PARSE
        note = "" if (same != same or same >= 0.99) else " (check determinism)"
        L.append(f"| {g.parent.name} | {len(B)} | {100 * acc:.1f}% | {byh} | {100 * parse:.1f}% | "
                 f"{100 * trunc:.1f}% | {100 * same:.0f}% | {'PASS' if ok else 'fail'}{note} |")
    text = "\n".join(L) + "\n"
    (run / "SCREEN.md").write_text(text)
    return text


# ------------------------------------------------------------------ main analysis
def analyze(run: Path, n_boot: int = N_BOOT) -> str:
    an = run / "analysis"
    an.mkdir(exist_ok=True)
    frozen = cfg.freeze_problems()
    L = [f"# Sweep analysis: `{run.name}`", ""]
    L.append("Frozen files: " + ("all match FREEZE.json." if not frozen else
                                  "**DEVIATION** " + "; ".join(frozen)))
    L.append("")
    rows_csv = []

    def add_csv(model, layer, depth, qset, name, s):
        if s is not None:
            rows_csv.append({"model": model, "layer": layer, "depth": depth, "set": qset,
                             "contrast": name, "est": s["est"], "lo": s["lo"], "hi": s["hi"],
                             "p_ge0": s["p_ge0"]})

    models = [m for m in cfg.MODELS if (run / m).exists()
              and any((run / m).glob("L*/records"))]
    per_model, checks, base_rows, completeness = {}, [], [], []
    layer_rows = []
    for m in models:
        n_layers = cfg.MODELS[m]["layers"]
        prim = cfg.layers_for(m, "a")[0]
        depth_of = {cfg.layer_of(n_layers, d): d for d in [cfg.PRIMARY_DEPTH] + cfg.OTHER_DEPTHS}
        for gdir in sorted((run / m).glob("L*")):
            layer = int(gdir.name[1:])
            tier = "a" if layer == prim else "b"
            recs, ops = load_group(gdir)
            T = tables(recs)
            # completeness
            for qset, tab in T.items():
                want = cfg.conditions(tier, qset)
                miss = sum(1 for q in tab.values() for c in want if c not in q)
                completeness.append((m, layer, qset, len(tab), miss))
            # size matching (calibration and realised)
            if ops:
                for name, o in ops["ops"].items():
                    if o["kind"] == "R":
                        sname = cfg.s_name(o["gamma"])
                        ratio = o["gen"] / ops["ops"][sname]["gen"]
                        checks.append((m, layer, name, o["gen"], ratio, o.get("matched")))
            main = T.get("main", {})
            bt = Boot(main, n_boot)
            draws = cfg.DRAWS[tier]
            res = {}
            for g, n in draws.items():
                res[g] = bt.contrast(cfg.s_name(g), rnames(g, n), "steps_frac")
            for g in (2.0, 0.5):
                if g in res and res[g] is not None:
                    s = summ(res[g]["est"], res[g]["bs"])
                    layer_rows.append((m, layer, depth_of.get(layer), g, s))
                    add_csv(m, layer, depth_of.get(layer), "main", f"S{g:g}-R{g:g} steps_frac", s)
            if tier != "a":
                continue
            # ---- primary depth
            pm = {"layer": layer, "boot": bt, "res": res}
            pm["H1"] = res.get(2.0)
            pm["sec"] = {o: bt.contrast("S2", rnames(2.0, 8), o)
                         for o in ("chain_complete", "final_correct", "direct_correct")}
            pm["H3"] = bt.contrast("S2", rnames(2.0, 8), WRONG_REL)
            pm["wl"] = None
            for r in recs:
                r["wrong_lookup2"] = (r.get("first_error_type") == "wrong_lookup"
                                      and (r.get("first_error_k") or 0) >= 2)
            pm["wl"] = bt.contrast("S2", rnames(2.0, 8), "wrong_lookup2")
            dose = [res.get(g) for g in (1.5, 2.0, 3.0)]
            if all(d is not None for d in dose):
                x = np.log2([1.5, 2.0, 3.0])
                w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
                # same question resamples for the three gammas: a paired slope
                pm["H2"] = {"est": float(sum(wi * d["est"] for wi, d in zip(w, dose))),
                            "bs": sum(wi * d["bs"] for wi, d in zip(w, dose))}
            else:
                pm["H2"] = None
            hop1 = T.get("hop1", {})
            pm["H4"] = Boot(hop1, n_boot).contrast("S2", rnames(2.0, cfg.HOP1_R_DRAWS),
                                                   "steps_frac") if hop1 else None
            # baseline and per-condition descriptives
            for c in cfg.conditions("a", "main"):
                rs = [q[c] for q in main.values() if c in q]
                if rs:
                    base_rows.append((m, c, len(rs), np.mean([r["steps_frac"] for r in rs]),
                                      np.mean([r["final_correct"] for r in rs]),
                                      np.mean([r[WRONG_REL] for r in rs]),
                                      np.mean([r["truncated"] for r in rs]),
                                      np.mean([r["n_steps_written"] >= 1 and
                                               r.get("has_answer_line", True) for r in rs]),
                                      np.nanmean([r["dres_gen"] if r["dres_gen"] is not None
                                                  else np.nan for r in rs])))
            per_model[m] = pm

    # ---- pooled
    def pooled(key, sub=None, level=95):
        arr = []
        for m, pm in per_model.items():
            v = pm[key] if sub is None else pm[key].get(sub)
            if v is None:
                return None, []
            arr.append(v)
        if not arr:
            return None, []
        est = float(np.mean([v["est"] for v in arr]))
        bs = np.mean([v["bs"] for v in arr], axis=0)
        return summ(est, bs, level), list(per_model)

    L += ["## Pre-registered tests (primary depth 0.44)", ""]
    names = list(per_model)
    L.append(f"Models with Tier A data: {', '.join(names) or 'none'}.")
    L.append("")
    verdicts = []
    s1, _ = pooled("H1")
    v1 = "n/a" if s1 is None else ("SUPPORTED" if s1["hi"] < 0 else "not supported")
    verdicts.append(("H1 pooled S2 - R2, hops right", fmt(s1), v1))
    s2, _ = pooled("H2")
    v2 = "n/a" if s2 is None else ("SUPPORTED" if s2["hi"] < 0 else "not supported")
    verdicts.append(("H2 pooled dose slope per doubling of gamma", fmt(s2), v2))
    s3, _ = pooled("H3")
    v3 = "n/a" if s3 is None else ("SUPPORTED" if s3["lo"] > 0 else "not supported")
    verdicts.append(("H3 pooled S2 - R2, wrong relation at step >= 2", fmt(s3), v3))
    s4, _ = pooled("H4", level=95)
    s4e, _ = pooled("H4", level=90)
    if s4 is None:
        v4 = "n/a"
    elif s4e["lo"] > -0.03 and s4e["hi"] < 0.03:
        v4 = "SPARED (90% CI inside +-3)"
    elif s4["hi"] < 0:
        v4 = "HARMED"
    else:
        v4 = "UNCLEAR"
    verdicts.append(("H4 pooled S2 - R2, 1-hop questions", fmt(s4) + f"; 90% {fmt(s4e)}", v4))
    L += ["| test | estimate, points [95% CI] | verdict |", "|---|---|---|"]
    L += [f"| {a} | {b} | **{c}** |" for a, b, c in verdicts]
    for nm, s in (("H1 pooled", s1), ("H2 pooled", s2), ("H3 pooled", s3), ("H4 pooled", s4)):
        add_csv("pooled", "", cfg.PRIMARY_DEPTH, "main", nm, s)
    L.append("")

    # per model
    if per_model:
        pv = [summ(pm["H1"]["est"], pm["H1"]["bs"])["p_ge0"] if pm["H1"] else 1.0
              for pm in per_model.values()]
        ok = holm(pv, 0.025)
        L += ["### Per model (H1-m with Holm across models; H2-H4 descriptive per model)", "",
              "| model | layer | n | H1 S2 - R2 | one-sided p | H1-m | H2 slope | "
              "H3 wrong rel. | wrong lookup | H4 1-hop |", "|---|---|---|---|---|---|---|---|---|---|"]
        for (m, pm), p, k in zip(per_model.items(), pv, ok):
            h1 = summ(pm["H1"]["est"], pm["H1"]["bs"]) if pm["H1"] else None
            h2 = summ(pm["H2"]["est"], pm["H2"]["bs"]) if pm["H2"] else None
            h3 = summ(pm["H3"]["est"], pm["H3"]["bs"]) if pm["H3"] else None
            wl = summ(pm["wl"]["est"], pm["wl"]["bs"]) if pm["wl"] else None
            h4 = summ(pm["H4"]["est"], pm["H4"]["bs"]) if pm["H4"] else None
            n = pm["H1"]["n"] if pm["H1"] else 0
            L.append(f"| {m} | {pm['layer']} | {n} | {fmt(h1)} | {p:.4f} | "
                     f"{'SUPPORTED' if k else 'no'} | {fmt(h2)} | {fmt(h3)} | {fmt(wl)} | {fmt(h4)} |")
            for nm, s in (("H1", h1), ("H2 slope", h2), ("H3", h3), ("wrong lookup", wl),
                          ("H4", h4)):
                add_csv(m, pm["layer"], cfg.PRIMARY_DEPTH, "main" if nm != "H4" else "hop1", nm, s)
        L.append("")
        L += ["### Secondary outcomes, S2 - R2 (primary depth)", "",
              "| model | all hops right | final answer right | direct answer right |",
              "|---|---|---|---|"]
        for m, pm in per_model.items():
            cells = [fmt(summ(v["est"], v["bs"])) if v else "n/a"
                     for v in (pm["sec"]["chain_complete"], pm["sec"]["final_correct"],
                               pm["sec"]["direct_correct"])]
            L.append(f"| {m} | " + " | ".join(cells) + " |")
        L.append("")
        L += ["### Dose: S_gamma - R_gamma on hops right (primary depth)", "",
              "| model | " + " | ".join(f"gamma {g:g}" for g in cfg.DRAWS["a"]) + " |",
              "|---|" + "---|" * len(cfg.DRAWS["a"])]
        for m, pm in per_model.items():
            L.append(f"| {m} | " + " | ".join(
                fmt(summ(pm["res"][g]["est"], pm["res"][g]["bs"])) if pm["res"].get(g) else "n/a"
                for g in cfg.DRAWS["a"]) + " |")
            for g in cfg.DRAWS["a"]:
                if pm["res"].get(g):
                    add_csv(m, pm["layer"], cfg.PRIMARY_DEPTH, "main", f"S{g:g}-R{g:g} steps_frac",
                            summ(pm["res"][g]["est"], pm["res"][g]["bs"]))
        L.append("")

    # exploratory: layer profile
    L += ["## Exploratory: layer profile (E1) and flattening (E2)", "",
          "| model | layer | depth | S2 - R2 | S0.5 - R0.5 |", "|---|---|---|---|---|"]
    prof = {}
    for m, layer, depth, g, s in layer_rows:
        prof.setdefault((m, layer, depth), {})[g] = s
    for (m, layer, depth), d in sorted(prof.items(), key=lambda x: (x[0][0], x[0][1])):
        L.append(f"| {m} | {layer} | {depth} | {fmt(d.get(2.0))} | {fmt(d.get(0.5))} |")
    L.append("")

    # descriptives and checks
    L += ["## Descriptives (primary depth, 640 questions)", "",
          "| model | condition | n | hops right | final right | wrong rel. k>=2 | truncated | "
          "parseable | size (gen) |", "|---|---|---|---|---|---|---|---|---|"]
    for m, c, n, a, f, w, t, p, d in base_rows:
        L.append(f"| {m} | {c} | {n} | {100 * a:.1f}% | {100 * f:.1f}% | {100 * w:.1f}% | "
                 f"{100 * t:.1f}% | {100 * p:.1f}% | {d:.4f} |")
    L.append("")
    L += ["## Checks", "", "Size matching at calibration (R size / its S size, reasoning tokens):", ""]
    if checks:
        worst = max(checks, key=lambda c: abs(c[4] - 1))
        unm = [c for c in checks if c[5] is False]
        L.append(f"- {len(checks)} rotations; worst ratio {worst[4]:.4f} "
                 f"({worst[0]} L{worst[1]} {worst[2]}); unmatched: {len(unm)}.")
    L.append("- Missing answers per group: " + ", ".join(
        f"{m} L{l} {q}: {miss} of {n} questions x conditions" for m, l, q, n, miss in completeness
        if miss) if any(c[4] for c in completeness) else "- No missing answers.")
    L.append("")

    text = "\n".join(L) + "\n"
    (an / "REPORT.md").write_text(text)
    with open(an / "contrasts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "layer", "depth", "set", "contrast", "est",
                                          "lo", "hi", "p_ge0"])
        w.writeheader()
        w.writerows(rows_csv)
    _plots(an, prof, per_model)
    return text


def _plots(an, prof, per_model):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    if prof:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for ax, g in zip(axes, (2.0, 0.5)):
            for m in sorted({k[0] for k in prof}):
                pts_ = sorted((k[2], d[g]) for k, d in prof.items()
                              if k[0] == m and g in d and k[2] is not None)
                if pts_:
                    x = [p[0] for p in pts_]
                    ax.errorbar(x, [100 * p[1]["est"] for p in pts_],
                                yerr=[[100 * (p[1]["est"] - p[1]["lo"]) for p in pts_],
                                      [100 * (p[1]["hi"] - p[1]["est"]) for p in pts_]],
                                marker="o", capsize=3, label=m)
            ax.axhline(0, color="k", lw=0.8)
            ax.set_title(f"S{g:g} - R{g:g}, hops right (points)")
            ax.set_xlabel("depth (fraction of layers)")
        axes[0].legend(fontsize=8)
        fig.savefig(an / "layer_profile.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
    if per_model:
        fig, ax = plt.subplots(figsize=(6, 4))
        gs = list(cfg.DRAWS["a"])
        for m, pm in per_model.items():
            v = [(g, summ(pm["res"][g]["est"], pm["res"][g]["bs"])) for g in gs if pm["res"].get(g)]
            ax.errorbar([math.log2(g) for g, _ in v], [100 * s["est"] for _, s in v],
                        yerr=[[100 * (s["est"] - s["lo"]) for _, s in v],
                              [100 * (s["hi"] - s["est"]) for _, s in v]],
                        marker="o", capsize=3, label=m)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks([math.log2(g) for g in gs], [f"{g:g}" for g in gs])
        ax.set_xlabel("gamma")
        ax.set_ylabel("S - R, hops right (points)")
        ax.legend(fontsize=8)
        fig.savefig(an / "dose.png", dpi=130, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--screen", action="store_true")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    print(screen_report(a.run) if a.screen else analyze(a.run, a.n_boot))


if __name__ == "__main__":
    main()
