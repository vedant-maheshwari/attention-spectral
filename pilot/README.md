# E0 pilot: Llama-3.1-8B-Instruct on the controlled hop benchmark

This is the week-1 pilot (E0) from `../proposal_revised.pdf`, Sec. 6.1, plus the
E2 sink diagnostics and the E3 unit tests that the pilot depends on. It runs on
Modal A100s from the CAMEO venv.

| File | What it does |
|---|---|
| `pilot_experiment.py` | GPU work: the `baseline` and `intervene` jobs |
| `analyze_pilot.py` | CPU work: tables, figures, power simulation, `REPORT.md` |
| `analyze_sweep.py` | Sweep analysis: accuracy per (facts, K, hop), the settings that hit 70–85%, `SWEEP_REPORT.md` |
| `modal_pilot.py` | Modal wrapper: builds the benchmark, runs GPU jobs in parallel, analyses, downloads |
| `../25 nov results/new dataset result/make_controlled_hop_benchmark.py` | Benchmark generator (v3); the container regenerates the benchmark from it |

## Run

You need the Modal secret `huggingface-secret` with a token that has
Llama-3.1 access. CAMEO already uses this secret.

```bash
source ~/Desktop/cameo/cameo/bin/activate
cd ~/Desktop/attention/pilot
```

Every `modal run` below needs `MODAL_IMAGE_BUILDER_VERSION=2025.06` in front,
because CAMEO's Modal client is older than the workspace's image builder.

Smoke test first. It uses 3 items per hop, 1 layer and 1 GPU, and takes a few minutes:

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_pilot.py --per-hop 3 --layers 14 --r-draws 1 --n-shards 1 --n-sim 20
```

Full pilot: 200 items per hop at h=1..7, 8 baseline shards and 8 intervention layers, so 16 A100s in parallel:

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_pilot.py
```

Baseline-equating sweep (proposal Sec. 6.1). This runs only the sweep: 6 GPU jobs, one per (facts, K) cell, with direct and free-generation accuracy at every feasible hop:

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_pilot.py --sweep
```

- Results go to `runs/sweep_<timestamp>/sweep_analysis/SWEEP_REPORT.md`.
- Flags: `--cells 8x4,12x4,...` (facts x K), `--sweep-per-hop 100`, `--sweep-cot-per-hop 25`, `--sweep-gen-tokens 256`.
- Each cell can only build hops up to facts - 2 - 2(K-3). For example, 8 facts with K=4 covers h=1..4, and 16 facts with K=8 covers h=1..4.
- Sweep items come from their own seed block, so they never overlap calibration, pilot or test.

Useful flags:
- `--n-shards`: GPUs for the baseline pass.
- `--layers 0,2,4,...`: layers for the S-vs-R contrast. Each layer is one GPU job.
- `--gammas 0.5,2`
- `--interv-hops 1,2,4`: the proposal's pilot uses h=2 only.
- `--r-draws`: rotation draws per gamma; the proposal uses 5.
- `--gen-tokens N`: token budget for free generation (default 160; 0 skips it).
- `--run-id X --skip-baseline --skip-interventions`: re-analyse an existing run on CPU only.

Results download to `runs/<run_id>/` and also stay on the Modal volume
`attention-pilot`.

## What gets stored (`runs/<run_id>/`)

- `benchmark/`: the exact calibration and pilot items used, plus `manifest.json`. No test items are generated.
- `baseline/items_shard*.jsonl`: one row per item:
  - candidate log-probs, prediction, correctness
  - error type (`hop_minus_1`, `hop_plus_1`, `unrelated`) and margin
  - token count, question start, BOS count
  - free-generation text (the model may reason first; the last label is scored) and its accuracy
- `baseline/layers_shard*.parquet`: one row per item × layer:
  - pre- and post-softmax stable rank (mean over heads)
  - stable rank of Z (heads concatenated, comparable to the 25-Nov plots)
  - for Y = o_proj(Z): stable rank, participation ratio and effective rank, each uncentred, centred, without position 0, and over the question span only
  - sink mass, number of sink heads, position-0 leverage, norms
- `baseline/heads_shard*.npz`: per item × layer × head: pre- and post-softmax stable rank and sink mass.
- `baseline/meta_shard*.json`: versions, GPU, timings, the exact chat-formatted prompt, and the attention-recompute check.
- `interventions/layerXX/records.jsonl`: one row per item × condition (B, S_g*, R_g*_d*): correctness, margin, realised δ_res, off-subspace energy.
- `interventions/layerXX/summary.json`: operator rank r, c, calibration δ_res for S and R, τ per draw, spectrum and trace checks, unit tests, timings.
- `analysis/`: `REPORT.md`, `summary.json`, `tables/*.csv`, `figures/*.png`.

## Design notes

- **Scoring.** The primary score is the argmax of the summed log-prob over the 8 candidates (proposal Sec. 6.1). Free greedy generation (reasoning allowed, last label scored) is a secondary score; comparing the two shows whether direct-answer failures are a lack of computation steps.
- **Pre- and post-softmax attention.** These are recomputed from the captured q, k and v using the model's own RoPE. For the first 3 items of every shard, the recomputed head output is checked against the model's actual o_proj input. If the error exceeds 5%, the run stops.
- **S, R and matching.** S implements Eqs. 2–5: calibration covariance, 99% energy plus the σ floor, then M_γ. R is a random skew-symmetric rotation inside the same subspace. Its τ is bisected so the mean calibration δ_res equals S's (Sec. 4.3–4.4).
- **Unit tests** (Sec. 8), reported per layer:
  - γ=1 reproduces the baseline log-probs.
  - Folding into W_O matches the hook.
  - S has the intended spectrum and preserves the trace.
  - R preserves the spectrum.
  - All activations are finite.
- **Chat template.** The date is fixed (`26 Jul 2024`), so prompts are byte-identical across runs.
