"""Accuracy vs. number of hops on benchmark v4, unmodified model (no S, no R).

  source ~/Desktop/cameo/cameo/bin/activate
  cd ~/Desktop/attention/pilot
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_hop_accuracy.py

  options: --hops 1,2,3,4,5,6,7 --n-per-hop 200 --n-shards 8 --max-new 400
           --model <hf id>
           --prompt examples   (default) three short format examples with 1, 2
                        and 3 hops; the model first lists the relations in the
                        question, then writes one step per relation and stops
           --prompt old        the prompt used in modal_cot_experiment.py. Its
                        "Step 1 ... Step 2 ..." template makes the model write
                        extra steps, even for 1-hop questions
           --say-hops   tell the model how many steps the question needs
                        (checks how much of the error is only not knowing
                        when to stop)

Each question is answered twice:
  direct   no reasoning. Every one of the 8 candidate names is scored by the
           summed log-prob of the WHOLE name; the highest one is the answer.
           Chance = 1/8.
  steps    greedy step-by-step answer, scored with the same parser as
           modal_cot_experiment.py.

Measures, per hop count h:
  direct_correct   the top-scoring candidate is the answer
  chain_complete   steps 1..h all name the right person (main measure)
  final_correct    the "Answer:" line names the right person (also needs the
                   model to stop after step h)
  step accuracy    P(step k right | steps 1..k-1 right)

Results: ./runs/<run_id>/ (accuracy_by_hop.csv, step_accuracy.csv,
accuracy_by_hop.png, REPORT.md, and records.jsonl: one line per question with
the full prompt, the model's full step-by-step text and token ids ("cot_text",
"gen_ids"), its scores, and the direct log-prob of every candidate).
"""
from __future__ import annotations

import io
import json
import tarfile
import time
from pathlib import Path

import modal

import modal_cot_experiment as ex

HERE = Path(__file__).resolve().parent

app = modal.App("attention-hop-accuracy")
image = ex.image.add_local_python_source("modal_cot_experiment")


@app.function(image=image, gpu="A100", timeout=4 * 60 * 60, secrets=[ex.hf_secret],
              volumes={"/root/.cache/huggingface": ex.hf_cache, ex.RESULTS: ex.volume})
def run_shard(run_id: str, shard: int, items: list, model_id: str, max_new: int, say_hops: bool,
              style: str) -> list:
    import torch

    t0 = time.time()
    tok, model, eos = ex._load(model_id)
    pad = tok.eos_token_id
    recs = []
    for n, item in enumerate(items):
        # ---- direct: full-name log-prob of each candidate
        ids = ex._encode(tok, item["prompt"])
        cands = item["candidates"]
        names = [tok(c, add_special_tokens=False)["input_ids"] for c in cands]
        width = max(map(len, names))
        batch = torch.tensor([ids + t + [pad] * (width - len(t)) for t in names], device="cuda")
        mask = torch.tensor([[1] * (len(ids) + len(t)) + [0] * (width - len(t)) for t in names],
                            device="cuda")
        with torch.no_grad():
            # the last width+1 positions start at the final prompt token
            lg = model(input_ids=batch, attention_mask=mask, use_cache=False,
                       logits_to_keep=width + 1).logits.float()
        lp = torch.log_softmax(lg, -1)
        scores = [sum(float(lp[i, j, t]) for j, t in enumerate(ts)) for i, ts in enumerate(names)]
        best = max(range(len(cands)), key=scores.__getitem__)

        # ---- step by step
        prompt = ex._cot_prompt(item, style)
        if say_hops:
            h = item["hop"]
            prompt += f"\nThis question needs exactly {h} step{'s' if h > 1 else ''}."
        gen = ex._greedy(model, ex._encode(tok, prompt), max_new, eos)
        sc = ex._parse(tok, item, gen)
        sc.pop("step_tokens")
        recs.append({
            "id": item["id"], "hop": item["hop"], "question": item["question"],
            "answer": item["answer"], "target_chain": item["target_chain"], **sc,
            "cot_prompt": prompt, "gen_ids": gen,
            "direct_pred": cands[best], "direct_logp": dict(zip(cands, scores)),
            "direct_correct": cands[best] == item["answer"],
            "direct_pred_role": item["candidate_roles"][cands[best]],
            "truncated": len(gen) >= max_new and gen[-1] not in eos,
        })
        if n % 5 == 0 or n == len(items) - 1:
            print(f"[{time.time() - t0:5.0f}s] shard {shard}: {n + 1}/{len(items)}", flush=True)
    # copy on the Modal volume "attention-pilot", in case the local side is interrupted
    out = Path(ex.RESULTS) / run_id / "records"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"shard{shard:02d}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    ex.volume.commit()
    return recs


@app.function(image=image, timeout=30 * 60)
def analyze(recs: list, title: str) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    def wilson(k, n, z=1.96):
        p = k / n
        d = 1 + z * z / n
        mid = (p + z * z / (2 * n)) / d
        half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return p, mid - half, mid + half

    df = pd.DataFrame(recs)
    hops = sorted(int(h) for h in df.hop.unique())
    measures = {"chain_complete": "all hops right, step by step",
                "final_correct": "final answer right, step by step",
                "direct_correct": "direct answer right, no reasoning"}

    rows = []
    for h in hops:
        g = df[df.hop == h]
        row = {"hop": h, "n": len(g)}
        for m in measures:
            p, lo, hi = wilson(int(g[m].sum()), len(g))
            row.update({m: p, f"{m}_lo": lo, f"{m}_hi": hi})
        row["overshoot"] = g.overshoot.mean()
        row["truncated"] = g.truncated.mean()
        rows.append(row)
    acc = pd.DataFrame(rows)

    srows, ok_all, n_all = [], 0, 0
    for h in hops:
        g = df[df.hop == h]
        for k in range(1, h + 1):
            at = int((g.steps_ok >= k - 1).sum())
            ok = int((g.steps_ok >= k).sum())
            if at == 0:
                continue
            p, lo, hi = wilson(ok, at)
            srows.append({"hop": h, "step": k, "reached": at, "right": ok,
                          "step_accuracy": p, "lo": lo, "hi": hi})
            ok_all, n_all = ok_all + ok, n_all + at
    steps = pd.DataFrame(srows)
    p_step = ok_all / n_all
    acc["predicted_if_constant_step_error"] = [p_step ** h for h in hops]

    # change per extra hop: least-squares slope, bootstrap stratified by hop
    rng = np.random.default_rng(0)
    slopes = {}
    for m in measures:
        if len(hops) < 2:
            break
        by = [df[df.hop == h][m].to_numpy(float) for h in hops]
        b = [np.polyfit(hops, [rng.choice(v, len(v)).mean() for v in by], 1)[0]
             for _ in range(2000)]
        slopes[m] = (np.polyfit(hops, [v.mean() for v in by], 1)[0],
                     *np.percentile(b, [2.5, 97.5]))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for (m, lab), c in zip(measures.items(), ["#2a6fbb", "#d9822b", "#7a7a7a"]):
        y = acc[m].to_numpy()
        err = np.clip([y - acc[f"{m}_lo"], acc[f"{m}_hi"] - y], 0, None)
        ax[0].errorbar(hops, y, yerr=err, marker="o", capsize=3, color=c, label=lab)
    ax[0].plot(hops, acc.predicted_if_constant_step_error, "--", color="#2a6fbb", alpha=0.5,
               label=f"predicted if every step is {p_step:.2f} right")
    ax[0].axhline(1 / 8, color="k", lw=0.8, ls=":", label="chance, direct answer (1/8)")
    ax[0].set(xlabel="hops needed", ylabel="share of questions", ylim=(0, 1), xticks=hops,
              title="Accuracy by number of hops")
    ax[0].legend(fontsize=8)
    cmap = plt.get_cmap("viridis")
    for i, h in enumerate(hops):
        s = steps[steps.hop == h]
        ax[1].plot(s.step, s.step_accuracy, marker="o",
                   color=cmap(i / max(1, len(hops))), label=f"h = {h}")
    ax[1].set(xlabel="step", ylabel="right, given all earlier steps right", ylim=(0, 1),
              xticks=range(1, max(hops) + 1), title="Accuracy of each single step")
    ax[1].legend(fontsize=8, ncol=2)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    png = io.BytesIO()
    fig.savefig(png, format="png", dpi=160)

    def md(d):
        out = ["| " + " | ".join(d.columns) + " |", "|" + "---|" * len(d.columns)]
        for r in d.itertuples(index=False):
            out.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v)
                                         for v in r) + " |")
        return "\n".join(out)

    show = acc[["hop", "n", *measures, "overshoot", "truncated",
                "predicted_if_constant_step_error"]]
    report = "\n".join([
        f"# Accuracy by hop: {title}", "", "![](accuracy_by_hop.png)", "", md(show), "",
        "95% Wilson intervals are in `accuracy_by_hop.csv`.", "",
        "## Change in accuracy per extra hop", "",
        *[f"- {measures[m]}: {s:+.3f} [{lo:+.3f}, {hi:+.3f}]"
          for m, (s, lo, hi) in slopes.items()],
        "", "## Accuracy of each single step", "",
        f"Over all steps reached, {p_step:.3f} are right.", "", md(steps), ""])
    print(report, flush=True)

    files = {"REPORT.md": report.encode(), "accuracy_by_hop.png": png.getvalue(),
             "accuracy_by_hop.csv": acc.to_csv(index=False).encode(),
             "step_accuracy.csv": steps.to_csv(index=False).encode()}
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in files.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


@app.local_entrypoint()
def main(hops: str = "1,2,3,4,5,6,7", n_per_hop: int = 200, n_shards: int = 8,
         max_new: int = 400, model: str = ex.MODEL_ID, say_hops: bool = False,
         prompt: str = "examples"):
    if prompt not in ("examples", "old"):
        raise SystemExit("--prompt must be 'examples' or 'old'")
    run_id = f"hop_acc_{time.strftime('%Y%m%d_%H%M%S')}_{prompt}" + ("_sayhops" if say_hops else "")
    pilot = [json.loads(line) for line in open(ex.BENCH / "pilot.jsonl")]
    items = [i for h in map(int, hops.split(","))
             for i in [x for x in pilot if x["hop"] == h][:n_per_hop]]
    print(f"run_id = {run_id}: {len(items)} questions on {n_shards} GPUs")
    shards = [items[k::n_shards] for k in range(n_shards)]
    args = [(run_id, k, s, model, max_new, say_hops, prompt) for k, s in enumerate(shards) if s]
    recs = [r for part in run_shard.starmap(args) for r in part]

    dest = HERE / "runs" / run_id
    dest.mkdir(parents=True, exist_ok=True)
    # saved before the analysis, so a plotting error cannot lose the GPU work
    (dest / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    title = f"{model.split('/')[-1]}, benchmark v4, {prompt} prompt" + (", told the step count" if say_hops else "")
    with tarfile.open(fileobj=io.BytesIO(analyze.remote(recs, title)), mode="r:gz") as tf:
        for m in tf.getmembers():
            (dest / m.name).write_bytes(tf.extractfile(m).read())
    print(f"\nresults: {dest}\nopen {dest / 'REPORT.md'}")
