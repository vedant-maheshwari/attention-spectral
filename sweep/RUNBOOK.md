# Runbook: the full sweep

This is the step-by-step guide for running the sweep. Read `SWEEP_PLAN.md` first for why the sweep is designed this way.

Every Modal command below has a `--dry-run` form. It prints what would run and what it would cost, and starts nothing. Run it first, every time.

## 0. One-time setup

1. **Folder layout.** Keep the three folders side by side:

   ```
   attention/
     benchmark_v4/     generator and calibration/pilot questions
     pilot/            modal_cot_experiment.py (prompt, scorer, decoding), spectral_metrics.py
     sweep/            this folder
   ```

2. **Python.** Use 3.10 or later, then install the requirements:

   ```bash
   cd attention/sweep
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Modal.** Log in with `modal setup`. Use a Modal workspace whose billing you control.

4. **Hugging Face.**
   - Use your own account and create a **read** token at https://huggingface.co/settings/tokens.
   - On that account, accept the licence on each gated model page:
     - Meta-Llama-3-8B-Instruct
     - Mistral-7B-Instruct-v0.3
     - gemma-2-9b-it
     - Llama-3.2-3B-Instruct (only needed if it is screened)
   - Store the token as a Modal secret by typing this in your own terminal. Never put it in a file, a chat or a commit.

     ```bash
     modal secret create huggingface-secret HF_TOKEN=<paste your token here>
     ```

5. **Builder version.** Every `modal run` below starts with `MODAL_IMAGE_BUILDER_VERSION=2025.06`, as in the pilot.

   - The Modal volumes `attention-sweep` and `huggingface_cache` are created on first use.
   - Model weights are downloaded once into `huggingface_cache` and reused after that.

## 1. Make the fresh test set (CPU, about a minute)

```bash
python make_test_set.py
```

- This writes `data/test.jsonl`: 160 questions per hop, hops 1–7, from the benchmark v4 generator with the pilot's seed and settings.
- It checks that the calibration and pilot files come out byte-identical to `benchmark_v4/data`, which proves the settings match.
- It checks that no test question overlaps the pilot or calibration questions.
- It must end with `OK`.
- **Do not open or read `test.jsonl`**, and never run a model on it before step 4.

## 2. Screening (about $7, under an hour)

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_sweep.py --stage screen --sweep-id sweep_v1 --dry-run
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_sweep.py --stage screen --sweep-id sweep_v1
```

**What it runs:**
- The normal model only, for all 7 candidate models.
- Pilot-split questions: 100 per hop, hops 2–5.
- 25 questions per hop are answered twice, to check determinism.

**What you get:** `runs/sweep_v1/SCREEN.md`, one row per model, marked PASS or fail by the fixed rules:
- hops right between 35% and 85%;
- at least 90% of answers parseable.

**Choosing 4 models:**
- Start from the main four: `llama3_8b`, `qwen25_7b`, `mistral_7b`, `gemma2_9b`.
- Replace any main model that fails with an alternate that passes, in this order: `olmo2_7b`, `llama32_3b`, `qwen25_14b`.
- Write the choice down before going on.
- "same text twice" should be 100%. If it isn't, report it before going further.

**If a model fails to load:** for a gated model, check that its licence was accepted on the token's account. Re-running the same command continues where it stopped.

## 3. Smoke test of tiers A and B (about $10, on pilot questions only)

This checks the edit, calibration and saving on each chosen model before any money goes into the real run. Replace `MODELS` with the four chosen models, comma separated:

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_sweep.py --stage a --smoke 2 --n-shards 2 --sweep-id smoke_1 --models MODELS
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_sweep.py --stage b --smoke 1 --n-shards 2 --sweep-id smoke_1 --models MODELS
```

**Check in the printed output:**
- every `calibrated ... r=...` line shows a size for S2 and **no `UNMATCHED`**;
- all shards finished;
- `runs/smoke_1/<model>/L../records/*.jsonl` have records whose `cot_text` looks like `Step 1: ... Answer: ...`.

Smoke results are thrown away and never analysed. Most of the smoke cost is model loading and calibration: about 4 calibrations per model.

## 4. Freeze (before any test-split answer exists)

```bash
python freeze.py --note "models: llama3_8b, qwen25_7b, mistral_7b, gemma2_9b (screening sweep_v1)"
```

- This writes `FREEZE.json` with the sha256 of:
  - the plan;
  - the config;
  - the runner;
  - the scorer (`pilot/modal_cot_experiment.py`);
  - the edit code;
  - the analysis;
  - `test.jsonl`.
- Commit it, or send it to the team, **now**.
- From here on, tiers A and B refuse to start if any of those files changed.
- If something must change after freezing, it is a deviation: write down what changed and why in the report.

## 5. Tier A: the confirmatory run (about $150)

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_sweep.py --stage a --sweep-id sweep_v1 --models MODELS --dry-run
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_sweep.py --stage a --sweep-id sweep_v1 --models MODELS --budget-usd 380
```

**What it runs:**
- The primary depth: layer 14 of 32, 12 of 28, 18 of 42.
- On 640 test questions (hops 2–5):
  - the normal model;
  - S at γ = 0.5, 1.5, 2 and 3;
  - matched rotations: 8 at γ = 2, 4 at each other γ.
- On 160 one-hop questions: the normal model, S2 and 4 R2 rotations.

**How it runs:** calibration first, one container per model, about 5 minutes each. Then 8 containers per model answer the questions.

**If it stops** (budget, preemption, a closed laptop):
- Run the same command again with the same `--sweep-id`. Everything already saved is skipped.
- `--budget-usd` is the total for the whole sweep id. Raise it if the run stopped for budget.

## 6. Tier B: the layer profile (about $190)

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_sweep.py --stage b --sweep-id sweep_v1 --models MODELS --dry-run
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_sweep.py --stage b --sweep-id sweep_v1 --models MODELS --budget-usd 380
```

This runs depths 0.25, 0.62 and 0.80, with S and 4 rotations at γ = 0.5 and 2.

## 7. Analysis (CPU, a few minutes)

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_sweep.py --stage fetch --sweep-id sweep_v1
python sweep_analysis.py runs/sweep_v1
```

`runs/sweep_v1/analysis/` then holds:
- `REPORT.md`: the pre-registered tests first, then exploratory results and checks;
- `contrasts.csv`;
- `layer_profile.png`;
- `dose.png`.

Report every pre-registered test, whatever the result. The report's first line says whether every frozen file still matched.

**Optional early look after Tier A:** run the same two commands before Tier B. The report then has the confirmatory section and the primary-depth row of the layer profile.

## Costs and checks

- **Cost estimates** use 2.7 GPU-seconds per answer and $2.50 per GPU-hour, both measured in the pilot. Check the real Modal bill after screening and adjust `--usd-per-gpu-hour` if needed.
- **Spend tracking:** GPU time is logged per container in `runs/<id>/<model>/<L..>/spend/`, and the dry run prints the spend so far.
- **Concurrency:** Modal may cap how many GPUs run at once on your plan. Extra containers just queue.

## What is in this folder

| File | What it does |
|---|---|
| `SWEEP_PLAN.md` | design, hypotheses, decision rules, cost |
| `sweep_config.py` | models, depths, γ, draws, seeds, question sets, freeze list |
| `make_test_set.py` | stage 1: fresh test split and its checks |
| `modal_sweep.py` | stages screen, a, b, fetch on Modal (resumable, budgeted) |
| `freeze.py` | stage 4: freeze and check hashes |
| `sweep_analysis.py` | screening report and the frozen analysis |
| `requirements.txt` | local Python packages |
