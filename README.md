# Spectral shape and multi-hop reasoning

Does the *shape* of an attention layer's output spectrum matter for multi-hop reasoning in LLMs, or only the *size* of any change to it?

We edit the attention block's contribution to the residual stream at one layer, at inference time:

- **S (sharpen/flatten):** take the SVD of the attention output in a calibrated subspace and raise its spectrum to the power γ (γ > 1 sharpens, γ < 1 flattens), keeping the total energy fixed.
- **R (matched control):** a random rotation inside the same subspace, with its strength tuned so the edit is exactly as large as S's.
- **B:** the unedited model.

If S hurts reasoning more than R, the spectral shape itself carries load, beyond the size of the perturbation. The spectrum is summarised by the stable rank, sr = Σσᵢ² / σ₁².

## Findings so far

Pilot results: Llama 3 8B Instruct, edit at layer 14, benchmark v4, step-by-step answers.

- At **γ = 2**, S lowers the share of hops answered right before the first mistake by **4.4 points more than a matched rotation**, 95% CI [−6.9, −1.9]. The cost grows with γ.
- The extra errors are mostly a **wrong relation at step 2 or later**: the model loses track of the chain.
- At **γ = 0.5** (flattening), S and R are indistinguishable.
- Applying S only to the prompt tokens does no harm. The damage comes from the edit on the generated reasoning tokens (test 19, `restore` run).

Full reports are in `pilot/runs/*/analysis/REPORT.md`. The multi-model sweep (`sweep/`) is written but has not run yet.

## Repository layout

| Path | What it is |
|---|---|
| `proposal_revised.pdf` | The research proposal: hypotheses, intervention (Eqs. 2–5), controls, validity gate |
| `benchmark_v4/` | Compositional multi-hop benchmark: generator, data splits (calibration / pilot / test), `SAMPLES.md` |
| `pilot/` | Pilot experiments on Modal: baseline, S vs R, CoT runs, the "crucial" tests and the restore test. See [`pilot/README.md`](pilot/README.md) |
| `pilot/runs/` | Outputs of every pilot run: per-question records, operators, figures and reports |
| `sweep/` | The planned sweep over models × γ × layers × rotation seeds. Read [`sweep/SWEEP_PLAN.md`](sweep/SWEEP_PLAN.md), then [`sweep/RUNBOOK.md`](sweep/RUNBOOK.md) |
| `25 nov results/` | Earlier results: stable rank by hop on the old and the controlled (v3) benchmark |
| `*.ipynb`, `0*_*.png` | Early exploratory notebooks and stable-rank plots (Qwen2.5, 50 hand-written prompts) |
| `Literature Review*.xlsx`, `multihop_datasets.xlsx` | Related work and candidate datasets |
| `project_discussion_summary.md` | Plain-language summary of the project's motivation |

Not in the repo: the explainer videos (too large for git) and the `.zip` bundles, which only copy folders that are already here.

## Getting started

1. **Python 3.10+** and the CPU-side requirements:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r sweep/requirements.txt
   ```

   GPU dependencies (PyTorch, Transformers) are installed inside the Modal image, not locally.

2. **Modal.** GPU work runs on Modal A100s. Log in with `modal setup`, using a workspace whose billing you control.

3. **Hugging Face.** Create a read token and accept the licences of the gated models you need (Llama 3, Mistral, Gemma 2). Store it as a Modal secret from your own terminal. Never put it in a file or a commit:

   ```bash
   modal secret create huggingface-secret HF_TOKEN=<your token>
   ```

4. **Run.** Every `modal run` command needs `MODAL_IMAGE_BUILDER_VERSION=2025.06` in front. `modal_crucial.py`, `modal_restore.py` and `sweep/modal_sweep.py` take `--dry-run`, which prints the plan and the estimated cost without starting a GPU. Run that first. For example:

   ```bash
   cd sweep
   MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_sweep.py --stage screen --sweep-id sweep_v1 --dry-run
   ```

   Some of the scripts' own docstrings activate a personal venv (`~/Desktop/cameo/...`). Use your own environment from step 1 instead.

## Rules for the test set

`sweep/make_test_set.py` builds a fresh test split for the sweep, with no overlap with the pilot or calibration questions. Do not open the sweep's `test.jsonl` or run a model on it before the analysis is fixed. See `sweep/RUNBOOK.md`, step 1.
