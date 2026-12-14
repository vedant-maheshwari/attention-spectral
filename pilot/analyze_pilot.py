#!/usr/bin/env python3
"""Analysis of the E0 pilot run. Reads RUN_DIR/{benchmark,baseline,interventions}
and writes everything to RUN_DIR/analysis/:

  tables/   accuracy_by_hop.csv, shortcut_baselines.csv, error_types_by_hop.csv,
            tokens_by_hop.csv, layer_metrics_by_hop.csv, hop_sensitivity.csv,
            natural_variation.csv, sink_by_layer.csv, interventions.csv,
            intervention_calibration.csv, unit_tests.csv, power.csv, throughput.csv
  figures/  accuracy_vs_hop, error_types_by_hop, margin_by_hop,
            srank_{pre_softmax,post_softmax,post_attn}_by_hop, y_spectral_by_hop,
            hop_sensitivity_heatmap, natural_variation, sink_heads_heatmap,
            sink_by_layer, intervention_accuracy, intervention_S_minus_R,
            intervention_delta_res, power_curve   (.png)
  REPORT.md, summary.json

  python analyze_pilot.py --run RUN_DIR
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

warnings.filterwarnings("ignore")   # statsmodels separation/convergence spam
TARGET_BAND = (0.70, 0.85)          # proposal Sec. 6.1 baseline equating
CONFIRMATORY_HOPS = [1, 2, 3, 4]
plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3})


# ---------------------------------------------------------------------- utils
def read_jsonl(path):
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return (c - h, c + h)


INT_COLS = {"hop", "layer", "n", "n_per_cell", "items", "r"}


def md_table(df: pd.DataFrame, floatfmt=".3f") -> str:
    def f(v, col=None):
        if col in INT_COLS and isinstance(v, (float, np.floating)) and not np.isnan(v) \
                and float(v).is_integer():
            return str(int(v))
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else format(v, floatfmt)
        return str(v)
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |",
             "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f(r[c], c) for c in cols) + " |")
    return "\n".join(lines)


def hop_colors(hops):
    cmap = plt.get_cmap("viridis")
    hops = sorted(hops)
    return {h: cmap(i / max(len(hops) - 1, 1) * 0.9) for i, h in enumerate(hops)}


class Out:
    def __init__(self, root):
        self.root = Path(root)
        self.tab = self.root / "tables"
        self.fig = self.root / "figures"
        self.tab.mkdir(parents=True, exist_ok=True)
        self.fig.mkdir(parents=True, exist_ok=True)

    def csv(self, df, name):
        df.to_csv(self.tab / f"{name}.csv", index=False)

    def save(self, fig, name):
        fig.savefig(self.fig / f"{name}.png")
        plt.close(fig)


# ------------------------------------------------------------------- loading
def load(run: Path):
    bench = {it["id"]: it for it in read_jsonl(run / "benchmark" / "pilot.jsonl")}
    items = pd.DataFrame([r for p in sorted(glob.glob(str(run / "baseline" / "items_shard*.jsonl")))
                          for r in read_jsonl(p)])
    layers = pd.concat([pd.read_parquet(p) for p in
                        sorted(glob.glob(str(run / "baseline" / "layers_shard*.parquet")))],
                       ignore_index=True) if items.size else pd.DataFrame()
    heads = {}
    for p in sorted(glob.glob(str(run / "baseline" / "heads_shard*.npz"))):
        z = np.load(p)
        for k in z.files:
            heads.setdefault(k, []).append(z[k])
    heads = {k: np.concatenate(v) for k, v in heads.items()}
    metas = [json.loads(Path(p).read_text())
             for p in sorted(glob.glob(str(run / "baseline" / "meta_shard*.json")))]
    recs, summ = [], []
    for d in sorted(glob.glob(str(run / "interventions" / "layer*"))):
        if Path(d, "records.jsonl").exists():
            recs.extend(read_jsonl(Path(d, "records.jsonl")))
            summ.append(json.loads(Path(d, "summary.json").read_text()))
    return bench, items, layers, heads, metas, pd.DataFrame(recs), summ


# ------------------------------------------------------------ baseline: acc
def shortcut_baselines(bench, ids):
    """Expected accuracy of prompt-only heuristics (proposal Sec. 6.1)."""
    rows = []
    for i in ids:
        it = bench[i]
        prompt, cands, ans, K = it["prompt"], it["candidates"], it["answer"], len(it["candidates"])
        counts = {c: len(re.findall(rf"\b{c}\b", prompt)) for c in cands}
        top = [c for c in cands if counts[c] == max(counts.values())]
        first = {c: prompt.find(c) for c in cands}
        last = {c: prompt.rfind(c) for c in cands}
        chain = it.get("target_chain", [])
        fh = chain[1] if len(chain) > 1 else None
        rows.append({
            "hop": it["hop"], "chance": 1 / K,
            "most_frequent": (1 / len(top)) if ans in top else 0.0,
            "recency_last_mention": float(max(last, key=last.get) == ans),
            "primacy_first_mention": float(min(first, key=first.get) == ans),
            "first_hop_only": (float(fh == ans) if fh in cands else 1 / K),
        })
    return pd.DataFrame(rows).groupby("hop").mean().reset_index()


def accuracy_tables(items, bench, out: Out):
    rows = []
    for h, g in items.groupby("hop"):
        k, n = int(g["correct"].sum()), len(g)
        lo, hi = wilson(k, n)
        r = {"hop": h, "n": n, "acc": k / n, "acc_lo": lo, "acc_hi": hi,
             "acc_meannorm": g["correct_meannorm"].mean(),
             "chance": float(np.mean([1 / len(c) for c in g["candidates"]])),
             "margin_mean": g["margin"].mean(), "margin_sd": g["margin"].std()}
        if "gen_correct" in g:
            k2 = int(g["gen_correct"].sum())
            r.update({"gen_acc": k2 / n, "gen_parsed": g["gen_parsed"].mean(),
                      "gen_tokens_mean": g["gen_ntokens"].mean() if "gen_ntokens" in g else np.nan,
                      "gen_agrees_with_scoring": float((g["gen_pred"] == g["pred"]).mean())})
        r["in_target_band"] = TARGET_BAND[0] <= r["acc"] <= TARGET_BAND[1]
        rows.append(r)
    acc = pd.DataFrame(rows)
    out.csv(acc, "accuracy_by_hop")

    et = (items.groupby("hop")["error_type"].value_counts(normalize=True)
          .unstack(fill_value=0).reset_index())
    for c in ["correct", "hop_minus_1", "hop_plus_1", "unrelated"]:
        if c not in et:
            et[c] = 0.0
    et = et[["hop", "correct", "hop_minus_1", "hop_plus_1", "unrelated"]]
    out.csv(et, "error_types_by_hop")

    sb = shortcut_baselines(bench, items["id"].tolist())
    out.csv(sb, "shortcut_baselines")

    tok = items.groupby("hop")["n_tokens"].agg(["mean", "std", "min", "max"]).reset_index()
    tok["n_bos_max"] = items.groupby("hop")["n_bos"].max().values
    out.csv(tok, "tokens_by_hop")

    # --- figures
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.axhspan(*TARGET_BAND, color="tab:green", alpha=0.08, label="target band 70-85%")
    ax.errorbar(acc["hop"], acc["acc"], yerr=[acc["acc"] - acc["acc_lo"], acc["acc_hi"] - acc["acc"]],
                marker="o", lw=2, capsize=4, label="candidate scoring (primary)")
    if "gen_acc" in acc:
        ax.plot(acc["hop"], acc["gen_acc"], marker="s", ls="--",
                label="free generation (may reason; last label)")
    ax.plot(sb["hop"], sb["chance"], color="grey", ls=":", label="chance 1/K")
    for c, m in [("most_frequent", "x"), ("recency_last_mention", "^"), ("first_hop_only", "v")]:
        ax.plot(sb["hop"], sb[c], marker=m, lw=0.8, alpha=0.6, label=c.replace("_", " "))
    ax.set(xlabel="hops", ylabel="accuracy", ylim=(-0.02, 1.02),
           title="Pilot accuracy, Llama-3.1-8B-Instruct (Wilson 95% CI)")
    ax.legend(fontsize=7, loc="upper right")
    out.save(fig, "accuracy_vs_hop")

    fig, ax = plt.subplots(figsize=(7, 4))
    bottom = np.zeros(len(et))
    colors = {"correct": "tab:green", "hop_minus_1": "tab:orange",
              "hop_plus_1": "tab:red", "unrelated": "tab:grey"}
    for c in colors:
        ax.bar(et["hop"], et[c], bottom=bottom, color=colors[c], label=c)
        bottom += et[c].values
    ax.set(xlabel="hops", ylabel="fraction of items", title="Prediction type by hop")
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    out.save(fig, "error_types_by_hop")

    fig, ax = plt.subplots(figsize=(7, 4))
    hops = sorted(items["hop"].unique())
    ax.boxplot([items.loc[items.hop == h, "margin"] for h in hops], showfliers=False)
    ax.set_xticks(range(1, len(hops) + 1), [str(h) for h in hops])
    ax.axhline(0, color="k", lw=0.8)
    ax.set(xlabel="hops", ylabel="log p(answer) - max log p(other)",
           title="Answer margin by hop")
    out.save(fig, "margin_by_hop")
    return acc, et, sb, tok


# ---------------------------------------------------------- baseline: spectra
def by_hop_layer_plot(layers, col, title, ylabel, out: Out, name):
    g = layers.groupby(["hop", "layer"])[col].agg(["mean", "sem"]).reset_index()
    colors = hop_colors(g["hop"].unique())
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for h, d in g.groupby("hop"):
        ax.plot(d["layer"], d["mean"], marker="o", ms=3, color=colors[h], label=f"{h} hop")
        ax.fill_between(d["layer"], d["mean"] - 1.96 * d["sem"], d["mean"] + 1.96 * d["sem"],
                        color=colors[h], alpha=0.15, lw=0)
    ax.set(xlabel="layer (0-based)", ylabel=ylabel, title=title)
    ax.legend(ncol=7, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    out.save(fig, name)


def spectral_section(layers, items, out: Out):
    by_hop_layer_plot(layers, "pre_srank_mean",
                      "Pre-softmax: stable rank of attention scores (mean over heads)",
                      "stable rank", out, "srank_pre_softmax_by_hop")
    by_hop_layer_plot(layers, "post_srank_mean",
                      "Post-softmax: stable rank of attention probabilities (mean over heads)",
                      "stable rank", out, "srank_post_softmax_by_hop")
    by_hop_layer_plot(layers, "z_raw_srank",
                      "Post-attention: stable rank of head outputs (concatenated, before o_proj)",
                      "stable rank", out, "srank_post_attn_by_hop")

    metrics = ["srank", "pr", "erank"]
    variants = [("y_raw", "Y uncentred, all tokens"), ("y_cen", "Y centred, all tokens"),
                ("y_nopos0", "Y centred, without position 0"),
                ("y_question", "Y centred, question span")]
    agg = layers.groupby(["hop", "layer"]).mean(numeric_only=True).reset_index()
    colors = hop_colors(agg["hop"].unique())
    fig, axes = plt.subplots(len(metrics), len(variants), figsize=(18, 9), sharex=True)
    for i, m in enumerate(metrics):
        for j, (v, vt) in enumerate(variants):
            ax = axes[i, j]
            for h, d in agg.groupby("hop"):
                ax.plot(d["layer"], d[f"{v}_{m}"], color=colors[h], lw=1.2, label=f"{h}")
            if i == 0:
                ax.set_title(vt, fontsize=10)
            if j == 0:
                ax.set_ylabel({"srank": "stable rank", "pr": "participation ratio",
                               "erank": "effective rank"}[m])
            if i == len(metrics) - 1:
                ax.set_xlabel("layer")
    axes[0, -1].legend(title="hop", fontsize=7, ncol=2)
    fig.suptitle("Attention sublayer output Y = o_proj(Z): spectral metrics by hop")
    out.save(fig, "y_spectral_by_hop")

    # Hop sensitivity: Spearman rho(hop, metric) per layer, across items.
    cols = ["pre_srank_mean", "post_srank_mean", "z_raw_srank", "y_raw_srank",
            "y_cen_srank", "y_cen_erank", "y_cen_pr", "y_nopos0_erank",
            "y_question_srank", "y_question_erank", "sink_mass_mean", "pos0_leverage"]
    rows = []
    for li, d in layers.groupby("layer"):
        for c in cols:
            rho, p = stats.spearmanr(d["hop"], d[c])
            rows.append({"layer": li, "metric": c, "rho": rho, "p": p})
    hs = pd.DataFrame(rows)
    out.csv(hs, "hop_sensitivity")
    piv = hs.pivot(index="metric", columns="layer", values="rho").loc[cols]
    fig, ax = plt.subplots(figsize=(14, 4.5))
    lim = max(0.05, np.nanmax(np.abs(piv.values)))
    im = ax.imshow(piv.values, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax.set_yticks(range(len(cols)), cols, fontsize=8)
    ax.set_xticks(range(piv.shape[1]), piv.columns, fontsize=7)
    ax.set_xlabel("layer")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Spearman rho(hop, metric)")
    ax.set_title("How much does each metric move with hop count? (length is fixed)")
    out.save(fig, "hop_sensitivity_heatmap")

    # Natural variation (proposal Sec. 6.4): does the metric predict
    # correctness controlling for hop? logit P(correct) ~ C(hop) + z(metric)
    nv_cols = ["y_cen_erank", "y_question_erank", "z_raw_srank", "post_srank_mean"]
    acc_h = items.groupby("hop")["correct"].mean()
    usable = acc_h[(acc_h > 0.05) & (acc_h < 0.95)].index.tolist()
    df = layers.merge(items[["id", "correct"]], on="id")
    df = df[df["hop"].isin(usable)]
    rows = []
    try:
        import statsmodels.formula.api as smf
        for li, d in df.groupby("layer"):
            for c in nv_cols:
                x = d[[c, "hop", "correct"]].dropna().copy()
                if x[c].std() == 0 or x["correct"].nunique() < 2:
                    continue
                x["zm"] = (x[c] - x[c].mean()) / x[c].std()
                x["y"] = x["correct"].astype(int)
                try:
                    # statsmodels re-enables its warnings at import, so silence locally
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        fit = smf.logit("y ~ C(hop) + zm", data=x).fit(disp=0)
                    lo, hi = fit.conf_int().loc["zm"]
                    rows.append({"layer": li, "metric": c, "coef": fit.params["zm"],
                                 "lo": lo, "hi": hi, "p": fit.pvalues["zm"], "n": len(x)})
                except Exception as e:  # separation etc.
                    rows.append({"layer": li, "metric": c, "coef": np.nan,
                                 "lo": np.nan, "hi": np.nan, "p": np.nan, "n": len(x),
                                 "error": str(e)[:80]})
    except ImportError:
        pass
    nv = pd.DataFrame(rows)
    if len(nv):
        # Benjamini-Hochberg across all layer x metric tests (exploratory family).
        p = nv["p"].fillna(1).values
        order = np.argsort(p)
        q = np.empty_like(p)
        q[order] = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
        nv["q_bh"] = np.clip(q, 0, 1)
        out.csv(nv, "natural_variation")
        fig, axes = plt.subplots(1, len(nv_cols), figsize=(18, 3.8), sharey=True)
        for ax, c in zip(axes, nv_cols):
            d = nv[nv.metric == c]
            ax.errorbar(d["layer"], d["coef"], yerr=[d["coef"] - d["lo"], d["hi"] - d["coef"]],
                        fmt="o", ms=3, capsize=2)
            sig = d[d["q_bh"] < 0.05]
            ax.scatter(sig["layer"], sig["coef"], color="tab:red", zorder=3, s=18,
                       label="BH q<0.05")
            ax.axhline(0, color="k", lw=0.8)
            ax.set(title=c, xlabel="layer")
        axes[0].set_ylabel("log-odds per 1 SD of metric")
        axes[0].legend(fontsize=7)
        fig.suptitle(f"Natural variation: metric -> correctness, controlling for hop "
                     f"(hops {usable})")
        out.save(fig, "natural_variation")

    tab = layers.groupby(["hop", "layer"]).mean(numeric_only=True).reset_index()
    out.csv(tab, "layer_metrics_by_hop")
    return hs, nv, usable


def sink_section(layers, heads, out: Out):
    sb = layers.groupby("layer")[["sink_mass_mean", "n_sink_heads", "pos0_leverage",
                                  "y_pos0_norm_ratio", "v0_norm_ratio",
                                  "y_over_resid_fro"]].mean().reset_index()
    out.csv(sb, "sink_by_layer")
    if "sink_mass" in heads:
        m = heads["sink_mass"].mean(0)            # (layers, heads)
        fig, ax = plt.subplots(figsize=(10, 6))
        im = ax.imshow(m, aspect="auto", cmap="magma", vmin=0, vmax=1)
        ax.set(xlabel="head", ylabel="layer",
               title="Attention mass on position 0 (mean over query positions and items)")
        ax.grid(False)
        fig.colorbar(im, ax=ax)
        out.save(fig, "sink_heads_heatmap")
    fig, axes = plt.subplots(1, 3, figsize=(16, 3.8))
    axes[0].plot(sb["layer"], sb["sink_mass_mean"], marker="o", ms=3, label="mean sink mass")
    ax2 = axes[0].twinx()
    ax2.bar(sb["layer"], sb["n_sink_heads"], alpha=0.25, color="tab:orange")
    ax2.set_ylabel("# heads with mass > 0.5", color="tab:orange")
    axes[0].set(title="Sink heads", xlabel="layer", ylabel="attention mass on pos 0")
    axes[1].plot(sb["layer"], sb["pos0_leverage"], marker="o", ms=3)
    axes[1].set(title="Leverage of position 0 on top direction of centred Y",
                xlabel="layer", ylabel="|U_{0,1}|^2")
    axes[2].plot(sb["layer"], sb["y_pos0_norm_ratio"], marker="o", ms=3, label="||Y_0|| / mean ||Y_t||")
    axes[2].plot(sb["layer"], sb["y_over_resid_fro"], marker="s", ms=3, label="||Y||_F / ||H+Y||_F")
    axes[2].set(title="Norms", xlabel="layer")
    axes[2].legend(fontsize=7)
    out.save(fig, "sink_by_layer")
    return sb


# ------------------------------------------------------------ interventions
def boot_ci(x, n_boot=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def intervention_section(recs, summ, out: Out):
    if recs.empty:
        return None, None, None
    rows = []
    B = recs[recs.family == "B"].set_index(["layer", "hop", "id"])["correct"].astype(float)
    for (li, h, g), d in recs[recs.family != "B"].groupby(["layer", "hop", "gamma"]):
        s = d[d.family == "S"].set_index("id")["correct"].astype(float)
        r = d[d.family == "R"].groupby("id")["correct"].mean()
        b = B.loc[(li, h)]
        ids = s.index.intersection(r.index).intersection(b.index)
        diff = (s[ids] - r[ids]).values
        lo, hi = boot_ci(diff)
        rows.append({
            "layer": li, "hop": h, "gamma": g, "n": len(ids),
            "acc_B": b[ids].mean(), "acc_S": s[ids].mean(), "acc_R": r[ids].mean(),
            "S_minus_R": diff.mean(), "S_minus_R_lo": lo, "S_minus_R_hi": hi,
            "S_minus_B": (s[ids] - b[ids]).mean(), "R_minus_B": (r[ids] - b[ids]).mean(),
            "R_draw_sd": d[d.family == "R"].groupby("draw")["correct"].mean().std(),
            "delta_res_S": d.loc[d.family == "S", "delta_res"].mean(),
            "delta_res_R": d.loc[d.family == "R", "delta_res"].mean(),
            "margin_S_minus_R": (d[d.family == "S"].set_index("id")["margin"][ids]
                                 - d[d.family == "R"].groupby("id")["margin"].mean()[ids]).mean(),
            "offsub_energy": d["offsub_energy"].mean(),
        })
    iv = pd.DataFrame(rows).sort_values(["hop", "gamma", "layer"])
    out.csv(iv, "interventions")

    cal_rows, ut_rows = [], []
    for s in summ:
        for g, gi in s["gammas"].items():
            st = gi["spectral_test"]
            cal_rows.append({"layer": s["layer"], "gamma": float(g), "r": st["r"], "c": st["c"],
                             "calib_srank_before": st["srank_before"],
                             "calib_srank_after": st["srank_after"],
                             "calib_erank_before": st.get("erank_before"),
                             "calib_erank_after": st.get("erank_after"),
                             "S_calib_delta_res": gi["S_calib_delta_res"],
                             "R_calib_delta_res_mean": np.mean([x["calib_delta_res"] for x in gi["R"]]),
                             "R_tau_mean": np.mean([x["tau"] for x in gi["R"]]),
                             "R_all_matched": all(x["matched"] for x in gi["R"])})
        u = s["unit_tests"]
        ut_rows.append({"layer": s["layer"],
                        "gamma1_identity_max_diff": u.get("gamma1_identity_max_abs_logprob_diff"),
                        "gamma1_identity_pass": u.get("gamma1_identity_pass"),
                        "fold_rel_err": u.get("fold_rel_err"), "fold_pass": u.get("fold_pass"),
                        "S_trace_rel_err_max": max(v["trace_rel_err"] for v in u["spectrum_and_trace"].values()),
                        "S_spectrum_rel_err_max": max(v["spectrum_rel_err"] for v in u["spectrum_and_trace"].values()),
                        "R_spectrum_rel_err_max": u.get("R_spectrum_rel_err_max")})
    cal = pd.DataFrame(cal_rows).sort_values(["gamma", "layer"])
    ut = pd.DataFrame(ut_rows).sort_values("layer")
    out.csv(cal, "intervention_calibration")
    out.csv(ut, "unit_tests")

    for h, dh in iv.groupby("hop"):
        gammas = sorted(dh["gamma"].unique())
        fig, axes = plt.subplots(1, len(gammas), figsize=(6 * len(gammas), 4), squeeze=False)
        for ax, g in zip(axes[0], gammas):
            d = dh[dh.gamma == g]
            ax.plot(d["layer"], d["acc_B"], marker="o", color="k", label="B (baseline)")
            ax.plot(d["layer"], d["acc_S"], marker="o", color="tab:red", label=f"S (gamma={g:g})")
            ax.plot(d["layer"], d["acc_R"], marker="o", color="tab:blue",
                    label="R (rotation, matched delta_res; mean of draws)")
            ax.set(title=f"h={h}, gamma={g:g}", xlabel="layer", ylabel="accuracy", ylim=(-0.02, 1.02))
            ax.legend(fontsize=7)
        out.save(fig, f"intervention_accuracy_h{h}")

        fig, ax = plt.subplots(figsize=(9, 4))
        for g in gammas:
            d = dh[dh.gamma == g]
            ax.errorbar(d["layer"] + (0.15 if g > 1 else -0.15), d["S_minus_R"],
                        yerr=[d["S_minus_R"] - d["S_minus_R_lo"], d["S_minus_R_hi"] - d["S_minus_R"]],
                        fmt="o", capsize=3, label=f"gamma={g:g}")
        ax.axhline(0, color="k", lw=0.8)
        ax.set(xlabel="layer", ylabel="acc(S) - acc(R)",
               title=f"Primary pilot contrast S vs R at h={h} (paired bootstrap 95% CI)")
        ax.legend()
        out.save(fig, f"intervention_S_minus_R_h{h}")

    fig, ax = plt.subplots(figsize=(6, 5))
    for g, d in iv.groupby("gamma"):
        ax.scatter(d["delta_res_S"], d["delta_res_R"], label=f"gamma={g:g}")
        for _, r in d.iterrows():
            ax.annotate(int(r["layer"]), (r["delta_res_S"], r["delta_res_R"]), fontsize=7)
    m = np.nanmax(iv[["delta_res_S", "delta_res_R"]].values) * 1.05
    ax.plot([0, m], [0, m], color="grey", ls="--", lw=0.8)
    ax.set(xlabel="delta_res S (eval items)", ylabel="delta_res R (eval items)",
           title="Magnitude matching check (labels = layer)")
    ax.legend()
    out.save(fig, "intervention_delta_res")
    return iv, cal, ut


# ------------------------------------------------------------------- power
def _logit_wald(X, y, iters=25):
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = np.clip(X @ beta, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        W = np.clip(p * (1 - p), 1e-9, None)
        H = X.T @ (X * W[:, None])
        step = np.linalg.solve(H, X.T @ (y - p))
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    cov = np.linalg.inv(H)
    return beta, np.sqrt(np.diag(cov))


def power_section(acc, out: Out, n_grid=(200, 400, 800, 1200, 1600, 2000),
                  excess_pts=(0.03, 0.04, 0.06), n_sim=300, alpha=0.01, seed=0):
    """Power for the cond x h interaction (proposal Sec. 7) by simulation.

    Baselines p_h = pilot accuracy at h=1..4 (clipped to [0.02, 0.98]).
    R leaves accuracy at p_h; S loses an excess that grows linearly from 0 at
    h=1 to `excess` at h=4. Items are simulated unpaired (conservative; the
    confirmatory analysis is paired). One-sided Wald test at alpha.
    """
    rng = np.random.default_rng(seed)
    base = acc.set_index("hop")["acc"].reindex(CONFIRMATORY_HOPS).clip(0.02, 0.98)
    if base.isna().any():
        return pd.DataFrame()
    hs = np.array(CONFIRMATORY_HOPS, float)
    rows = []
    for ex in excess_pts:
        pS = np.clip(base.values - ex * (hs - 1) / 3, 0.001, 0.999)
        pR = base.values
        for N in n_grid:
            hits = 0
            for _ in range(n_sim):
                h = np.repeat(hs, N)
                yR = (rng.random(len(h)) < np.repeat(pR, N)).astype(float)
                yS = (rng.random(len(h)) < np.repeat(pS, N)).astype(float)
                hh = np.concatenate([h, h])
                cond = np.concatenate([np.zeros(len(h)), np.ones(len(h))])
                X = np.column_stack([np.ones_like(hh), cond, hh, cond * hh])
                y = np.concatenate([yR, yS])
                try:
                    b, se = _logit_wald(X, y)
                    z = b[3] / se[3]
                    hits += stats.norm.cdf(z) < alpha   # one-sided: interaction < 0
                except np.linalg.LinAlgError:
                    pass
            rows.append({"excess_at_h4": ex, "n_per_cell": N, "power": hits / n_sim})
    pw = pd.DataFrame(rows)
    out.csv(pw, "power")
    fig, ax = plt.subplots(figsize=(7, 4))
    for ex, d in pw.groupby("excess_at_h4"):
        ax.plot(d["n_per_cell"], d["power"], marker="o", label=f"{ex * 100:.0f}-pt excess at h=4")
    ax.axhline(0.8, color="grey", ls="--", lw=0.8)
    ax.set(xlabel="items per (condition, hop) cell", ylabel="power",
           title=f"Simulated power, cond x h interaction (one-sided alpha={alpha}, unpaired)",
           ylim=(0, 1.02))
    ax.legend()
    out.save(fig, "power_curve")
    return pw


# ------------------------------------------------------------------ report
def throughput(metas, summ):
    rows = []
    for m in metas:
        rows.append({"job": f"baseline shard {m['shard']}", "gpu": m["env"].get("gpu"),
                     "items": m["n_items"], "items_per_s": m["items_per_s"],
                     **{f"t_{k}": v for k, v in m["timing_s"].items()}})
    for s in summ:
        rows.append({"job": f"intervene layer {s['layer']}", "gpu": s["env"].get("gpu"),
                     "items": s["eval_items"],
                     **{f"t_{k}": v for k, v in s["timing_s"].items()}})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--n-sim", type=int, default=300)
    a = p.parse_args()
    run = Path(a.run)
    out = Out(run / "analysis")
    bench, items, layers, heads, metas, recs, summ = load(run)
    if items.empty:
        raise SystemExit(f"no baseline results under {run}/baseline")
    report = [f"# E0 pilot report — {metas[0]['model'] if metas else ''}", "",
              f"Run: `{run.name}`. Items: {len(items)} pilot items "
              f"({items.groupby('hop').size().to_dict()} per hop). The test split was not read.",
              ""]
    summary = {"run": run.name, "n_items": len(items)}

    acc, et, sb, tok = accuracy_tables(items, bench, out)
    report += ["## Accuracy (unmodified model)", "",
               "Primary scoring: argmax of summed log-prob over the K=8 candidates.", "",
               md_table(acc.drop(columns=["margin_sd"])), "",
               "![](figures/accuracy_vs_hop.png)", "",
               "### Prediction types", "", md_table(et), "",
               "![](figures/error_types_by_hop.png)", "",
               "### Shortcut baselines (prompt-only heuristics)", "", md_table(sb), "",
               "### Prompt length", "", md_table(tok, ".1f"), ""]
    tok_spread = float(tok["mean"].max() - tok["mean"].min())
    report.append(f"Mean token count differs by {tok_spread:.1f} tokens across hops "
                  f"(length matching {'OK' if tok_spread < 1 else 'CHECK'}).")
    in_band = acc.loc[acc.hop.isin(CONFIRMATORY_HOPS), "in_target_band"]
    report += ["", f"Confirmatory hops in the 70-85% target band: "
               f"{int(in_band.sum())}/{len(in_band)}. "
               "Hops outside the band need distractor/K adjustment before the "
               "confirmatory run (proposal Sec. 6.1).", ""]
    summary["accuracy_by_hop"] = acc.set_index("hop")["acc"].to_dict()
    summary["token_spread_across_hops"] = tok_spread

    hs, nv, usable = spectral_section(layers, items, out)
    top = hs.reindex(hs["rho"].abs().sort_values(ascending=False).index).head(10)
    report += ["## Spectral metrics by hop", "",
               "![](figures/srank_pre_softmax_by_hop.png)",
               "![](figures/srank_post_softmax_by_hop.png)",
               "![](figures/srank_post_attn_by_hop.png)",
               "![](figures/y_spectral_by_hop.png)", "",
               "Largest |Spearman rho(hop, metric)| across layers:", "",
               md_table(top), "", "![](figures/hop_sensitivity_heatmap.png)", ""]
    if nv is not None and len(nv):
        sig = nv[nv["q_bh"] < 0.05]
        report += ["## Natural variation (metric predicts correctness, controlling for hop)", "",
                   f"Hops used (accuracy between 5% and 95%): {usable}. "
                   f"{len(sig)}/{len(nv)} layer x metric tests significant at BH q<0.05.", "",
                   md_table(sig.sort_values("q_bh").head(15)) if len(sig) else "_none_", "",
                   "![](figures/natural_variation.png)", ""]
        summary["natural_variation_significant"] = int(len(sig))

    sinks = sink_section(layers, heads, out)
    report += ["## Sink diagnostics (proposal Sec. 4.5)", "",
               md_table(sinks), "", "![](figures/sink_heads_heatmap.png)",
               "![](figures/sink_by_layer.png)", "",
               f"BOS tokens per prompt (max): {int(items['n_bos'].max())}.", ""]

    iv, cal, ut = intervention_section(recs, summ, out)
    if iv is not None:
        report += ["## Pilot S vs R contrast", "",
                   "S = spectral operator M_gamma; R = direction-only rotation with tau "
                   "matched on mean calibration delta_res; B = unmodified. R is averaged "
                   "over draws per item; CI = paired bootstrap over items.", "",
                   md_table(iv[["layer", "hop", "gamma", "n", "acc_B", "acc_S", "acc_R",
                                "S_minus_R", "S_minus_R_lo", "S_minus_R_hi",
                                "delta_res_S", "delta_res_R"]]), ""]
        for h in sorted(iv["hop"].unique()):
            report += [f"![](figures/intervention_accuracy_h{h}.png)",
                       f"![](figures/intervention_S_minus_R_h{h}.png)"]
        report += ["![](figures/intervention_delta_res.png)", "",
                   "### Calibration operator", "", md_table(cal), "",
                   "### Unit tests (proposal Sec. 8)", "", md_table(ut, ".2e"), ""]
        best = iv.loc[iv["S_minus_R"].abs().idxmax()]
        summary["largest_S_minus_R"] = best[["layer", "hop", "gamma", "S_minus_R",
                                             "S_minus_R_lo", "S_minus_R_hi"]].to_dict()
        summary["unit_tests_all_pass"] = bool(ut[["gamma1_identity_pass", "fold_pass"]]
                                              .fillna(False).all().all())

    pw = power_section(acc, out, n_sim=a.n_sim)
    if len(pw):
        need = (pw[pw.power >= 0.8].groupby("excess_at_h4")["n_per_cell"].min()
                .reindex(pw["excess_at_h4"].unique()))
        report += ["## Sample size (simulation)", "",
                   "Baselines from this pilot (h=1..4). Unpaired simulation, so the "
                   "paired confirmatory design needs fewer items.", "",
                   md_table(pw.pivot(index="n_per_cell", columns="excess_at_h4",
                                     values="power").reset_index()), "",
                   "Smallest N per cell with power >= 0.8: "
                   + ", ".join(f"{e * 100:.0f} pts -> {('>' + str(pw.n_per_cell.max())) if np.isnan(n) else int(n)}"
                               for e, n in need.items()), "",
                   "![](figures/power_curve.png)", ""]
        summary["n_per_cell_for_80pct_power"] = {str(k): (None if np.isnan(v) else int(v))
                                                 for k, v in need.items()}

    tp = throughput(metas, summ)
    out.csv(tp, "throughput")
    report += ["## Throughput", "", md_table(tp, ".2f"), ""]
    if metas:
        rope = max(m["rope_recompute_rel_err_max"] or 0 for m in metas)
        report.append(f"Recomputed-attention check (pre/post-softmax validity): max rel. "
                      f"error {rope:.2e} vs the model's own head outputs.")
        summary["rope_recompute_rel_err_max"] = rope

    (out.root / "REPORT.md").write_text("\n".join(report) + "\n")
    (out.root / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n".join(report[:40]))
    print(f"\nwrote {out.root}")


if __name__ == "__main__":
    main()
