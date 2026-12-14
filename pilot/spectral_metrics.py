"""Spectral metrics for modal_cot_experiment.py: measurement (GPU) and analysis (CPU).

HOW IT IS MEASURED
  Every condition (B, S, R) re-reads ONE fixed text per question: the prompt plus
  the reasoning the unedited model wrote. One forward pass, with the edit on,
  records the attention output Y at EVERY token. Because the tokens are identical,
  any difference between conditions is caused by the edit, not by different wording.
  (Accuracy still comes from each condition's own freely generated answer.)

  Y has one 4096-number row per token. One row has no spectrum, so the rows are
  grouped in three ways:

  prompt     all prompt tokens except the first (the attention sink)
  reasoning  32 reasoning tokens drawn at random, averaged over 8 draws; the same
             tokens for every condition. A fixed count, because rank grows with
             the number of rows.
  step       the 12 tokens that end at the DECISION token of a step: the token
             right before the model writes the person's name ("... is" -> name).
             The name itself is not included.

  and the decision token is also used alone:

  answer_push   how many logits this layer's attention output adds, directly, to
                the correct next person over the average other person in the facts
  answer_cos    cosine between the attention output and that same direction, so it
                does not depend on the size of the output
  margin        final logit of the correct next person minus the best other person

METRICS of a group of rows X (rows centred, variances lam_1 >= lam_2 >= ...)
  srank   sum(lam) / lam_1
  pr      sum(lam)^2 / sum(lam^2)                  (participation ratio)
  erank   exp(entropy of lam / sum(lam))           (effective rank)
  top1, top5, top10   share of sum(lam) in the first 1, 5, 10 directions
  alpha   decay slope: lam_i ~ i^-alpha            (larger = faster decay)
  overlap_base  share of the top directions that match the baseline's, 0..1
  overlap_prev  the same, between a step and the step before it
RECOVERY
  rel_change  |h_edited - h_base| / |h_base| of the residual stream after each layer
"""
from __future__ import annotations

import json
import math
from pathlib import Path

SHAPE = ["srank", "pr", "erank", "top1", "top5", "top10", "alpha"]
N_SUB, N_DRAWS = 32, 8                      # reasoning scope
R_STEP, R_REASON, R_PROMPT = 3, 5, 10       # directions compared in the overlaps


# ================================================================ measurement
def edit_delta(op, mu, V, y):
    """The S or R edit of attention output y (tokens x d); the sink is never edited."""
    z = (y - mu) @ V
    dz = z * op["coeff"] if op["kind"] == "S" else z @ op["QmI"]
    d = dz @ V.T
    if y.shape[0] > 1:
        d[0] = 0
    return d


def _eig(X, vectors=0):
    """Variances (descending) of centred rows X, and the top right singular vectors."""
    import torch
    X = X.double()
    X = X - X.mean(-2, keepdim=True)
    G = X @ X.transpose(-1, -2)
    if not vectors:
        return torch.linalg.eigvalsh(G).flip(-1).clamp_min(0), None
    lam, U = torch.linalg.eigh(G)
    lam, U = lam.flip(-1).clamp_min(0), U.flip(-1)
    r = min(vectors, X.shape[0] - 1)
    Vt = (U[:, :r].T @ X) / lam[:r].clamp_min(1e-30).sqrt()[:, None]
    return lam, Vt.float()


def _shape(lam, fit):
    """SHAPE metrics from variances (..., n); the slope uses directions 1..fit."""
    import torch
    tot = lam.sum(-1).clamp_min(1e-30)
    p = lam / tot[..., None]
    ent = -(p * p.clamp_min(1e-30).log()).sum(-1)
    x = torch.arange(1, fit + 1, device=lam.device, dtype=lam.dtype).log()
    x = x - x.mean()
    ly = p[..., :fit].clamp_min(1e-12).log()
    alpha = -(x * ly).sum(-1) / (x ** 2).sum()
    out = torch.stack([tot / lam[..., 0].clamp_min(1e-30), tot ** 2 / (lam ** 2).sum(-1).clamp_min(1e-30),
                       ent.exp(), p[..., 0], p[..., :5].sum(-1), p[..., :10].sum(-1), alpha], -1)
    if out.dim() > 1:
        out = out.mean(0)
    return dict(zip(SHAPE, out.tolist()))


def _overlap(A, B):
    return float(((A @ B.T) ** 2).sum() / A.shape[0])


def make_plan(tok, item, score, gen, n_prompt, eos, win, seed):
    """Which token positions to measure, fixed from the baseline's answer."""
    import numpy as np
    gen = list(gen)
    while gen and gen[-1] in eos:
        gen.pop()
    chain = item["target_chain"]
    people = sorted({f["a"] for f in item["facts"]} | {f["b"] for f in item["facts"]})
    first = {p: tok(" " + p, add_special_tokens=False)["input_ids"][0] for p in people}
    steps = []
    last = score["first_error_k"] or item["hop"]
    for k in range(1, last + 1):                 # later steps start from a wrong person
        i = score["step_name_tok"].get(k)
        if i is None or i < 1 or i >= len(gen):
            continue
        status = "right" if k <= score["steps_ok"] else score["first_error_type"]
        tid = first[chain[k]]
        steps.append({"k": k, "status": status, "row": n_prompt + i - 1,
                      "win": i - win >= 0, "target": tid,
                      "others": sorted({t for t in first.values() if t != tid})})
    rng = np.random.default_rng(seed)
    n = len(gen)
    sub = [sorted(rng.choice(n, N_SUB, replace=False).tolist()) for _ in range(N_DRAWS)] \
        if n >= N_SUB else None
    return {"n_prompt": n_prompt, "gen": gen, "steps": steps, "sub": sub, "win": win}


def replay(model, ids, edit, layer, mon):
    """One pass over fixed tokens. Returns Y at monitored layers (after the edit),
    the residual stream after every layer >= `layer`, and the final hidden states."""
    import torch
    layers = model.model.layers
    Y, H, hs = {}, {}, []

    def do_edit(_m, _a, o):
        y = o[0].float()
        return (y + edit(y)).unsqueeze(0).to(o.dtype)

    def keep_y(L):
        def f(_m, _a, o):
            Y[L] = o[0].float()
        return f

    def keep_h(L):
        def f(_m, _a, o):
            H[L] = (o[0] if isinstance(o, tuple) else o)[0].float()
        return f

    try:
        if edit is not None:                     # registered first, so keep_y sees the edit
            hs.append(layers[layer].self_attn.o_proj.register_forward_hook(do_edit))
        for L in mon:
            hs.append(layers[L].self_attn.o_proj.register_forward_hook(keep_y(L)))
        for L in range(layer, len(layers)):
            hs.append(layers[L].register_forward_hook(keep_h(L)))
        with torch.no_grad():
            out = model.model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False)
        return Y, H, out.last_hidden_state[0]
    finally:
        for h in hs:
            h.remove()


def measure(model, ids, plan, edit, layer, mon, base):
    """All metrics of one condition on one question. `base` is the reference returned
    for the baseline (None when measuring the baseline itself).
    Returns (rows, reference, decision vectors)."""
    import torch
    P, steps, win = plan["n_prompt"], plan["steps"], plan["win"]
    with torch.no_grad():
        Y, H, last = replay(model, ids, edit, layer, mon)
        rows, ref, dec_vecs = [], {"V": {}, "H": H if base is None else None}, []
        n_layers = len(model.model.layers)
        dec = [s["row"] for s in steps]
        g = model.model.norm.weight.float()
        U = model.lm_head.weight
        rms = H[n_layers - 1][dec].pow(2).mean(-1).sqrt() if dec else None
        logits = model.lm_head(last[dec]).float() if dec else None

        def with_base(row, key, Vt):
            if base is None:
                ref["V"][key] = Vt
            elif key in base["V"]:
                row["overlap_base"] = _overlap(Vt, base["V"][key])

        dirs = []
        for j, s in enumerate(steps):
            clean = s["status"] in ("right", "wrong_lookup")   # the text asks for this person
            dirs.append(g * (U[s["target"]].float() - U[s["others"]].float().mean(0))
                        if clean else None)
            if clean:
                rows.append({"scope": "decision", "layer": -1, "k": s["k"], "status": s["status"],
                             "margin": float(logits[j, s["target"]] - logits[j, s["others"]].max())})

        # layers before the edit are identical to the baseline, so they are measured once
        for L in (mon if base is None else [m for m in mon if m >= layer]):
            y = Y[L]
            lam, Vt = _eig(y[1:P], R_PROMPT)
            row = {"scope": "prompt", "layer": L, "n_rows": P - 1, **_shape(lam, 50)}
            with_base(row, ("prompt", L), Vt)
            rows.append(row)

            if plan["sub"] is not None:
                yg = y[P:P + len(plan["gen"])]
                lam, _ = _eig(yg[torch.tensor(plan["sub"], device=yg.device)])
                row = {"scope": "reasoning", "layer": L, "n_rows": N_SUB, **_shape(lam, 16)}
                _, Vt = _eig(yg, R_REASON)
                with_base(row, ("reasoning", L), Vt)
                rows.append(row)

            prev = None
            for j, s in enumerate(steps):
                row = {"scope": "step", "layer": L, "k": s["k"], "status": s["status"]}
                v = y[s["row"]]
                if dirs[j] is not None:
                    dot = v @ dirs[j]
                    row["answer_push"] = float(dot / rms[j])
                    row["answer_cos"] = float(dot / (v.norm() * dirs[j].norm()).clamp_min(1e-12))
                if s["win"]:
                    lam, Vt = _eig(y[s["row"] - win + 1: s["row"] + 1], R_STEP)
                    row["n_rows"] = win
                    sh = _shape(lam, min(8, win - 1))
                    # 12 rows have at most 11 directions: top10 and the slope say nothing here
                    row.update({m: sh[m] for m in ("srank", "pr", "erank", "top1", "top5")})
                    with_base(row, ("step", L, s["k"]), Vt)
                    if prev is not None and prev[0] == s["k"] - 1:
                        row["overlap_prev"] = _overlap(Vt, prev[1])
                    prev = (s["k"], Vt)
                rows.append(row)

        if base is not None:
            n_end = P + len(plan["gen"])
            for L in range(layer, n_layers):
                d = (H[L] - base["H"][L]).norm(dim=-1) / base["H"][L].norm(dim=-1).clamp_min(1e-12)
                row = {"scope": "recovery", "layer": L, "rel_change": float(d[P:n_end].mean())}
                if dec:
                    row["rel_change_decision"] = float(d[dec].mean())
                rows.append(row)
        elif dec:
            stack = torch.stack([Y[L][dec] for L in mon], 1).cpu().numpy().astype("float32")
            dec_vecs = [(s["k"], s["status"], stack[j]) for j, s in enumerate(steps)]
    return rows, ref, dec_vecs


# ================================================================ analysis
MAIN = [("step", "answer_push"), ("step", "answer_cos"), ("step", "overlap_base"),
        ("prompt", "overlap_base")]
LABEL = {"answer_push": "push towards the correct person (logits)",
         "answer_cos": "alignment with the correct person (cosine)",
         "overlap_base": "overlap of top directions with baseline",
         "overlap_prev": "overlap with the previous step", "srank": "stable rank",
         "pr": "participation ratio", "erank": "effective rank", "top1": "energy in top 1",
         "top5": "energy in top 5", "top10": "energy in top 10", "alpha": "decay slope",
         "margin": "margin of the correct person (logits)"}


def _right_vs_wrong_subspace(run, mon, r=5, n_perm=200, n_rep=5, seed=0):
    """Do the decision-token outputs of right and wrong steps span the same top
    directions? Compared with a null that shuffles right/wrong within each step number."""
    import glob

    import numpy as np
    files = sorted(glob.glob(str(run / "spectral" / "decision_*.npz")))
    if not files:
        return []
    z = [np.load(f) for f in files]
    X = np.concatenate([f["y"] for f in z]).astype("float64")
    k = np.concatenate([f["k"] for f in z])
    ok = np.concatenate([f["status"] for f in z]) == "right"
    m = int(min(ok.sum(), (~ok).sum()))
    if m < 20:
        return []
    rng = np.random.default_rng(seed)

    def top(A):
        A = A - A.mean(0)
        return np.linalg.svd(A, full_matrices=False)[2][:r]

    def stat(C, lab, reps):
        a, b = np.flatnonzero(lab), np.flatnonzero(~lab)
        v = [((top(C[rng.choice(a, m, replace=False)]) @
               top(C[rng.choice(b, m, replace=False)]).T) ** 2).sum() / r for _ in range(reps)]
        return float(np.mean(v))

    out = []
    for j, L in enumerate(mon):
        lam, U = np.linalg.eigh(X[:, j] @ X[:, j].T)
        C = U * np.sqrt(np.clip(lam, 0, None))        # same geometry, n x n instead of n x 4096
        obs = stat(C, ok, n_rep)
        null = []
        for _ in range(n_perm):
            lab = ok.copy()
            for kk in np.unique(k):
                idx = np.flatnonzero(k == kk)
                lab[idx] = lab[rng.permutation(idx)]
            null.append(stat(C, lab, n_rep))
        out.append({"layer": L, "n_right": int(ok.sum()), "n_wrong": int((~ok).sum()),
                    "overlap_right_vs_wrong": obs, "overlap_if_no_difference": float(np.mean(null)),
                    "p_lower": float((1 + np.sum(np.array(null) <= obs)) / (n_perm + 1))})
    return out


def analyze(run, an, gammas, layer, cmap, md, n_boot=2000, seed=0):
    """Tables, figures and report lines. Returns [] for runs made before these metrics."""
    import glob

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    files = sorted(glob.glob(str(Path(run) / "spectral" / "rows_*.jsonl")))
    raw = [json.loads(line) for f in files for line in open(f) if line.strip()]
    if not raw:
        return []
    df = pd.DataFrame(raw)
    for c in [*SHAPE, "answer_push", "answer_cos", "overlap_base", "overlap_prev", "margin",
              "rel_change", "rel_change_decision", "k", "status"]:
        if c not in df:
            df[c] = None if c == "status" else np.nan
    df["group"] = df["cond"].str.replace(r"_d\d+$", "", regex=True)
    df.drop(columns="cond").to_csv(an / "spectral_rows.csv", index=False)
    groups = ["B"] + [f"{a}{g:g}" for g in gammas for a in ("S", "R")]

    items = df.groupby("id")["hop"].first().sort_index()
    rng = np.random.default_rng(seed)
    W = np.zeros((n_boot, len(items)))                # question resampling, within hop
    for h in items.unique():
        j = np.flatnonzero((items == h).to_numpy())
        W[:, j] = rng.multinomial(len(j), np.full(len(j), 1 / len(j)), size=n_boot)

    # per question: mean over its steps and over rotation draws
    metrics = {"prompt": [*SHAPE, "overlap_base"], "reasoning": [*SHAPE, "overlap_base"],
               "step": ["answer_push", "answer_cos", "srank", "pr", "erank", "top1", "top5",
                        "overlap_base", "overlap_prev"],
               "decision": ["margin"], "recovery": ["rel_change", "rel_change_decision"]}
    con, means = [], []
    for scope, ms in metrics.items():
        for L, d in df[df.scope == scope].groupby("layer"):
            for m in ms:
                wide = (d.groupby(["id", "group"])[m].mean().unstack()
                        .reindex(index=items.index, columns=groups))
                for g_ in groups:
                    if wide[g_].notna().any():
                        means.append({"scope": scope, "metric": m, "layer": int(L), "group": g_,
                                      "mean": wide[g_].mean(), "n": int(wide[g_].notna().sum())})
                for g in gammas:
                    for a, b in ((f"S{g:g}", f"R{g:g}"), (f"S{g:g}", "B"), (f"R{g:g}", "B")):
                        v = (wide[a] - wide[b]).to_numpy(float)
                        keep = np.isfinite(v)
                        if keep.sum() < 5:
                            continue
                        boots = (W @ np.where(keep, v, 0)) / np.maximum(W @ keep.astype(float), 1)
                        lo, hi = np.quantile(boots, [0.025, 0.975])
                        con.append({"scope": scope, "metric": m, "layer": int(L), "gamma": g,
                                    "contrast": f"{a} - {b}", "n": int(keep.sum()),
                                    "diff": v[keep].mean(), "lo": lo, "hi": hi})
    con, means = pd.DataFrame(con), pd.DataFrame(means)
    con.to_csv(an / "spectral_contrasts.csv", index=False)
    means.to_csv(an / "spectral_means.csv", index=False)

    # baseline: right steps vs first wrong steps, comparing steps with the same number k
    B = df[(df.scope == "step") & (df.group == "B")]
    pos = {i: j for j, i in enumerate(items.index)}
    rw = []
    for L, d in B.groupby("layer"):
        for m in metrics["step"]:
            if m == "overlap_base":
                continue
            x = d[d[m].notna()]
            bad = (x.status != "right").astype(float)
            if bad.sum() < 5 or (1 - bad).sum() < 5:
                continue
            xc = (bad - bad.groupby(x.k).transform("mean")).to_numpy()
            vc = (x[m] - x[m].groupby(x.k).transform("mean")).to_numpy(float)
            q = x["id"].map(pos).to_numpy()
            sxv = np.bincount(q, xc * vc, len(items))
            sxx = np.bincount(q, xc * xc, len(items))
            if sxx.sum() <= 0:
                continue
            sd = x[m].std() or 1.0
            boots = (W @ sxv) / np.maximum(W @ sxx, 1e-12) / sd
            lo, hi = np.quantile(boots, [0.025, 0.975])
            rw.append({"metric": m, "layer": int(L), "right_mean": x[m][bad == 0].mean(),
                       "wrong_mean": x[m][bad == 1].mean(), "n_right": int((bad == 0).sum()),
                       "n_wrong": int(bad.sum()), "effect_sd": sxv.sum() / sxx.sum() / sd,
                       "lo": lo, "hi": hi})
    rw = pd.DataFrame(rw)
    rw.to_csv(an / "spectral_right_vs_wrong.csv", index=False)
    mon = sorted(int(x) for x in B.layer.unique())
    sub = pd.DataFrame(_right_vs_wrong_subspace(Path(run), mon))
    sub.to_csv(an / "subspace_right_vs_wrong.csv", index=False)

    # ------------------------------------------------------------ figures
    def line(ax, scope, m, title):
        for g_ in groups:
            d = means[(means.scope == scope) & (means.metric == m) & (means.group == g_)]
            if len(d):
                d = d.sort_values("layer")
                ax.plot(d.layer, d["mean"], marker="o", ms=3, color=cmap[g_], label=g_,
                        ls="--" if g_.startswith("R") else "-")
        ax.axvline(layer, color="gray", lw=0.8, ls=":")
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("layer (dotted = edited)")

    panels = [("step", "answer_push"), ("step", "answer_cos"), ("step", "overlap_base"),
              ("reasoning", "erank"), ("reasoning", "pr"), ("reasoning", "srank"),
              ("reasoning", "top1"), ("reasoning", "alpha"), ("recovery", "rel_change")]
    fig, axs = plt.subplots(3, 3, figsize=(14, 10))
    for ax, (s, m) in zip(axs.flat, panels):
        line(ax, s, m, "Recovery: change in the residual stream vs baseline"
             if s == "recovery" else f"{s}: {LABEL[m]}")
    axs[0][0].legend(fontsize=7)
    fig.suptitle("Spectral metrics by layer on the same text (solid = baseline and S, dashed = R)",
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(an / "fig7_spectral_by_layer.png")
    plt.close(fig)

    if len(rw):
        ms = [m for m in metrics["step"] if m in set(rw.metric)]
        M = rw.pivot(index="metric", columns="layer", values="effect_sd").reindex(ms)
        sig = rw.assign(s=(rw.lo > 0) | (rw.hi < 0)).pivot(
            index="metric", columns="layer", values="s").reindex(ms)
        fig, ax = plt.subplots(figsize=(1.2 * M.shape[1] + 4, 0.45 * len(ms) + 1.4))
        lim = max(0.3, float(np.nanmax(np.abs(M.to_numpy()))))
        im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M.iat[i, j]):
                    ax.text(j, i, f"{M.iat[i, j]:+.2f}{'*' if bool(sig.iat[i, j]) else ''}",
                            ha="center", va="center", fontsize=8)
        ax.set_xticks(range(M.shape[1]), M.columns)
        ax.set_yticks(range(len(ms)), [LABEL[m] for m in ms])
        ax.grid(False)
        ax.set(xlabel="layer", title="Baseline: wrong minus right steps, in standard deviations\n"
                                     "(* = 95% CI excludes 0)")
        fig.colorbar(im)
        fig.savefig(an / "fig8_right_vs_wrong.png")
        plt.close(fig)

    # ------------------------------------------------------------ report
    later = [L for L in mon if L >= layer]
    key = con[con.contrast.str.contains(" - R") & con.layer.isin(later) &
              np.array([(s, m) in MAIN for s, m in zip(con.scope, con.metric)])]
    mar = con[con.metric == "margin"]
    rec = means[(means.metric == "rel_change")].pivot(index="layer", columns="group", values="mean")
    show = [L for L in rec.index if L in mon or L in (layer, layer + 1, rec.index.max())]
    cols = ["scope", "metric", "layer", "contrast", "n", "diff", "lo", "hi"]
    lines = ["## Spectral metrics on identical text", "",
             "Every condition re-read the same prompt and the same baseline reasoning, and the "
             "attention output was recorded at every token. Definitions: top of "
             "`spectral_metrics.py`.", "",
             "Main metrics: push towards / alignment with the correct person, and subspace "
             "overlap. Treat the rest as exploratory: many are tested, so some will look "
             "significant by chance.", "",
             f"At the edited layer ({layer}), S changes the spectrum and R does not **by "
             "construction**. Evidence starts at later layers.", "",
             "![](fig7_spectral_by_layer.png)", "", "### Main metrics, S - R", "",
             md(key[cols]), "",
             "### Margin of the correct person at the moment the name is chosen", "",
             "Final logit of the correct person minus the best other person.", "",
             md(mar[["contrast", "n", "diff", "lo", "hi"]]), "",
             "### Do right and wrong steps differ? (baseline)", ""]
    if len(rw):
        lines += ["![](fig8_right_vs_wrong.png)", "",
                  "Steps with the same step number are compared; `effect_sd` = wrong minus right "
                  "in standard deviations. This is a correlation, not a cause.", "",
                  md(rw[rw.metric.isin(["answer_push", "answer_cos", "erank", "srank"])]), ""]
    else:
        lines += ["Too few right or wrong steps to compare.", ""]
    if len(sub):
        lines += ["Top-5 directions of right vs wrong steps. Lower overlap than expected "
                  "(`p_lower` small) = they use different directions.", "", md(sub.astype({"layer": str})), ""]
    lines += ["### Recovery across layers", "",
              "Relative change of the residual stream, mean over reasoning tokens.", "",
              md(rec.loc[show].reset_index().astype({"layer": str})), "",
              "All metrics, layers and contrasts: `spectral_contrasts.csv`, "
              "`spectral_means.csv`, `spectral_rows.csv`.", ""]
    return lines
