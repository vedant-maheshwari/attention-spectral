#!/usr/bin/env python3
"""Analysis of the baseline-equating sweep (facts x K).

Reads RUN_DIR/sweep/f??_k?/records.jsonl and writes RUN_DIR/sweep_analysis/:
  sweep_accuracy.csv          direct and free-generation accuracy per (facts, K, hop)
  sweep_error_types.csv       direct-answer prediction types per (facts, K, hop)
  sweep_gen_error_types.csv   free-generation prediction types
  recommendation.csv          per-hop and identical-settings choices for 70-85%
  sweep_direct.png, sweep_generation.png, sweep_error_types.png
  SWEEP_REPORT.md

  python analyze_sweep.py --run RUN_DIR
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BAND = (0.70, 0.85)
BAND_MID = sum(BAND) / 2
CONFIRMATORY = [1, 2, 3, 4]
plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight", "axes.grid": True,
                     "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return (c - h, c + h)


def md(df, fmt=".3f"):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else
                             (str(int(v)) if c in {"facts", "K", "hop", "n", "n_gen"}
                              and float(v).is_integer() else format(v, fmt)))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    a = p.parse_args()
    run = Path(a.run)
    out = run / "sweep_analysis"
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for f in sorted(glob.glob(str(run / "sweep" / "f*_k*" / "records.jsonl")))
            for x in open(f) if x.strip()]
    if not rows:
        raise SystemExit(f"no sweep records under {run}/sweep")
    df = pd.DataFrame(rows)
    df["cell"] = "facts=" + df["facts"].astype(str) + ", K=" + df["K"].astype(str)
    has_gen = "gen_correct" in df

    # ---- accuracy table
    acc_rows = []
    for (f, k, h), d in df.groupby(["facts", "K", "hop"]):
        n, c = len(d), int(d["correct"].sum())
        lo, hi = wilson(c, n)
        r = {"facts": f, "K": k, "hop": h, "n": n, "direct_acc": c / n,
             "direct_lo": lo, "direct_hi": hi, "chance": 1 / k,
             "n_tokens": d["n_tokens"].mean(),
             "in_band": BAND[0] <= c / n <= BAND[1]}
        if has_gen:
            g = d.dropna(subset=["gen_correct"])
            if len(g):
                gc = int(g["gen_correct"].astype(bool).sum())
                glo, ghi = wilson(gc, len(g))
                r.update({"n_gen": len(g), "gen_acc": gc / len(g), "gen_lo": glo, "gen_hi": ghi,
                          "gen_truncated": g["gen_truncated"].astype(bool).mean(),
                          "gen_tokens": g["gen_ntokens"].mean()})
        acc_rows.append(r)
    acc = pd.DataFrame(acc_rows)
    acc.to_csv(out / "sweep_accuracy.csv", index=False)

    et = (df.groupby(["facts", "K", "hop"])["error_type"].value_counts(normalize=True)
          .unstack(fill_value=0).reset_index())
    et.to_csv(out / "sweep_error_types.csv", index=False)
    get = None
    if has_gen and "gen_error_type" in df:
        get = (df.dropna(subset=["gen_error_type"]).groupby(["facts", "K", "hop"])["gen_error_type"]
               .value_counts(normalize=True).unstack(fill_value=0).reset_index())
        get.to_csv(out / "sweep_gen_error_types.csv", index=False)

    # ---- recommendation
    conf = acc[acc.hop.isin(CONFIRMATORY)]
    per_hop = []
    for h, d in conf.groupby("hop"):
        d = d.assign(dist=(d["direct_acc"] - BAND_MID).abs()).sort_values("dist")
        b = d.iloc[0]
        per_hop.append({"choice": "per-hop (baseline equating)", "hop": h,
                        "facts": b["facts"], "K": b["K"], "direct_acc": b["direct_acc"],
                        "in_band": bool(b["in_band"])})
    ident = []
    for (f, k), d in conf.groupby(["facts", "K"]):
        if set(d.hop) >= set(CONFIRMATORY):
            ident.append({"facts": f, "K": k, "hops_in_band": int(d["in_band"].sum()),
                          "min_acc": d["direct_acc"].min(), "max_acc": d["direct_acc"].max(),
                          "mean_dist": (d["direct_acc"] - BAND_MID).abs().mean()})
    ident = pd.DataFrame(ident).sort_values(["hops_in_band", "mean_dist"],
                                            ascending=[False, True]) if ident else pd.DataFrame()
    rec = pd.DataFrame(per_hop)
    rec.to_csv(out / "recommendation.csv", index=False)
    if len(ident):
        ident.to_csv(out / "identical_settings_ranking.csv", index=False)

    # ---- figures
    cells = sorted(df[["facts", "K"]].drop_duplicates().itertuples(index=False))
    cmap = plt.get_cmap("tab10")
    for col, lo, hi, title, name in [
            ("direct_acc", "direct_lo", "direct_hi", "Direct answer (candidate scoring)", "sweep_direct"),
            ("gen_acc", "gen_lo", "gen_hi", "Free generation (reasoning allowed)", "sweep_generation")]:
        if col not in acc:
            continue
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.axhspan(*BAND, color="tab:green", alpha=0.08, label="target 70-85%")
        for i, (f, k) in enumerate(cells):
            d = acc[(acc.facts == f) & (acc.K == k)].dropna(subset=[col])
            if d.empty:
                continue
            ax.errorbar(d["hop"] + (i - len(cells) / 2) * 0.04, d[col],
                        yerr=[d[col] - d[lo], d[hi] - d[col]], marker="o", ms=4, capsize=2,
                        color=cmap(i), label=f"facts={f}, K={k}")
            ax.axhline(1 / k, color=cmap(i), ls=":", lw=0.6)
        ax.set(xlabel="hops", ylabel="accuracy", ylim=(-0.02, 1.02),
               title=f"{title}, Llama-3.1-8B-Instruct (dotted = chance 1/K)")
        ax.legend(fontsize=7, ncol=2)
        fig.savefig(out / f"{name}.png")
        plt.close(fig)

    types = ["correct", "hop_minus_1", "hop_plus_1", "unrelated"]
    fig, axes = plt.subplots(1, len(cells), figsize=(3.2 * len(cells), 3.6), sharey=True,
                             squeeze=False)
    colors = {"correct": "tab:green", "hop_minus_1": "tab:orange", "hop_plus_1": "tab:red",
              "unrelated": "tab:grey"}
    for ax, (f, k) in zip(axes[0], cells):
        d = et[(et.facts == f) & (et.K == k)]
        bottom = np.zeros(len(d))
        for t in types:
            v = d[t].values if t in d else np.zeros(len(d))
            ax.bar(d["hop"], v, bottom=bottom, color=colors[t], label=t)
            bottom += v
        ax.set(title=f"facts={f}, K={k}", xlabel="hops")
    axes[0][0].set_ylabel("fraction (direct answer)")
    axes[0][-1].legend(fontsize=7)
    fig.savefig(out / "sweep_error_types.png")
    plt.close(fig)

    # ---- report
    show = ["facts", "K", "hop", "n", "direct_acc", "direct_lo", "direct_hi", "chance", "in_band"]
    if has_gen:
        show += ["n_gen", "gen_acc", "gen_truncated", "gen_tokens"]
    rep = ["# Baseline-equating sweep — Llama-3.1-8B-Instruct", "",
           "Unmodified model, fresh items from a seed block disjoint from calibration, "
           "pilot and test. Direct = argmax summed log-prob over K candidates. "
           "Free generation = greedy, reasoning allowed, last E#### label scored.", "",
           "![](sweep_direct.png)", "", "![](sweep_generation.png)", "",
           "![](sweep_error_types.png)", "",
           "## Accuracy", "", md(acc[[c for c in show if c in acc]]), "",
           "## Settings that put direct accuracy in the 70-85% band (h=1..4)", "",
           "Per-hop choice (proposal Sec. 6.1 baseline equating):", "", md(rec), ""]
    if len(ident):
        rep += ["Identical settings at all confirmatory hops (secondary analysis), ranked:", "",
                md(ident), ""]
    n_band = int(rec["in_band"].sum()) if len(rec) else 0
    rep += [f"**{n_band}/{len(rec)} confirmatory hops can be put in the band with a "
            f"single-forward-pass (direct) outcome.**", ""]
    if get is not None:
        rep += ["## Free-generation prediction types", "", md(get), ""]
    (out / "SWEEP_REPORT.md").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
