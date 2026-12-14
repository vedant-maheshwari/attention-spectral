# Full sweep plan: models × γ × layers × rotation seeds

Status: 2026-12-13. Code written (see RUNBOOK.md); nothing has run on a GPU yet.

## 1. What the sweep must answer

The pilot (Llama 3 8B Instruct, layer 14, benchmark v4) found that sharpening the attention output's spectrum (S, γ = 2) costs 4.4 points of hops right more than a size-matched random rotation (R) [−7.1, −1.8]. The cost grows with γ, by about 6.4 points per doubling. The extra errors are mostly wrong relations at step 2 or later. The sweep asks whether this holds:

- **across models**: is it a property of transformers or of one checkpoint?
- **across depth**: which layers carry the chain-tracking signal?
- **across dose**: a dose response in every model, and what flattening (γ < 1) does;
- **beyond the control**: on 4 to 8 independent rotation draws, never one lucky draw;
- **on fresh questions**: none of the pilot questions are reused, and the analysis is fixed before the data exist.

## 2. Hypotheses, fixed in advance

| | Hypothesis | Test | Where |
|---|---|---|---|
| **H1 (primary)** | S at γ = 2 lowers hops right more than R at γ = 2 | Mean of the per-model S2 − mean(R2) differences < 0 | Primary depth, all models pooled |
| H1-m | The same within each model | Per model, Holm-corrected across models | Primary depth |
| H2 | The extra harm grows with γ | Slope of S − R on log2 γ over γ = 1.5, 2, 3 < 0 | Primary depth |
| H3 | The mechanism is losing the chain | S2 − R2 on wrong-relation errors at step ≥ 2 > 0 | Primary depth |
| H4 | 1-hop questions are spared | S2 − R2 on 1-hop accuracy inside ±3 points (equivalence) | Primary depth |
| E1 | Layer profile (exploratory) | S2 − R2 and S0.5 − R0.5 at four depths | All models |
| E2 | Flattening (exploratory) | S0.5 − R0.5, two-sided | All depths |

- **Outcome for H1, H2 and H4:** the share of hops right before the first mistake (`steps_frac`), as in the pilot.
- **Secondary outcomes:** chain complete and final answer right.
- **Statistics:** paired by question, with a two-level bootstrap stratified by hop (10,000 resamples), as in the pilot.
- **Pooling for H1:** each model counts once, by the mean of the per-model differences; the CI comes from bootstrapping questions within each model.
- **Decision rules,** coded in `sweep_analysis.py`:
  - H1 and H2 are supported if the pooled 95% CI is below 0.
  - H3 is supported if the pooled 95% CI is above 0.
  - H1-m uses a one-sided bootstrap p with Holm correction at α = 0.025.
  - H4 counts as "spared" if the pooled 90% CI lies inside ±3 points, "harmed" if the 95% CI is below 0, and "unclear" otherwise.
- **Power for H4 is limited.** Four models pooled give a 90% half-width of about 2.3 points, so H4 reaches "spared" only if the true 1-hop effect is close to 0.
- **Answers that can't be parsed count as wrong.** Only questions with every needed condition saved enter a contrast.

## 3. Design

### 3.1 Models

Every model gets a screening run first (§4, stage 2). A model enters the sweep only if, on the normal model:

- hops right on hops 2–5 is between 35% and 85%, so there is room both to fail and to succeed;
- at least 90% of answers parse as `Step k:` lines plus `Answer:` under the pilot's examples prompt.

These rules are fixed now, before screening.

| Model | Layers | Hidden | HF access | Role |
|---|---|---|---|---|
| Llama 3 8B Instruct | 32 | 4096 | gated (already have) | pilot model, replication on fresh data |
| Qwen2.5 7B Instruct | 28 | 3584 | open | different family and tokenizer |
| Mistral 7B Instruct v0.3 | 32 | 4096 | gated | Llama-like architecture, different training |
| Gemma 2 9B it | 42 | 3584 | gated | different attention design (post-norm, local/global layers) |
| *Alternates:* OLMo 2 7B Instruct, Qwen2.5 14B Instruct, Llama 3.2 3B Instruct | | | | used if a main model fails screening; the 14B is a scale point if the budget allows |

Llama 3.1 8B stays out: in the pilot it was near perfect step by step, so there is no room to fail.

**Edit point.** The edit goes on the attention block's contribution to the residual stream:

- **Llama, Qwen, Mistral:** that is the `o_proj` output, as in the pilot.
- **Gemma 2 (and OLMo 2):** the attention output passes through a post-attention norm before it is added to the residual stream. Editing `o_proj` would be partly undone by that norm, so the hook goes on the post-norm output instead.

### 3.2 Depth

Four depths are set as fractions of the model's depth, so they are comparable across models. The **primary depth is 0.44**, which is layer 14 of 32 in the pilot.

| Depth | Llama / Mistral (32) | Qwen 7B (28) | Gemma 9B (42) |
|---|---|---|---|
| 0.25 | 8 | 7 | 10 |
| **0.44 (primary)** | **14** | **12** | **18** |
| 0.62 | 20 | 17 | 26 |
| 0.80 | 26 | 22 | 34 |

### 3.3 γ (dose)

- **Primary depth:** γ = 0.5, 1.5, 2, 3. γ = 1 is the identity and was confirmed identical to the normal model in the pilot, so it isn't run.
- **Other depths:** γ = 0.5 and 2 only.

### 3.4 Rotation seeds

**Matched rotations.** Each R is matched to its own S, at the same model, layer and γ. Its angle is found by bisection so that the mean per-token change on reasoning tokens equals S's, as in the pilot.

**Seed rule.** Rotation draw d for (model, layer, γ) uses the seed `sha256(f"{model}|{layer}|{gamma}|{d}")[:8]`, fixed in this plan.

**Number of draws:**

| Setting | Rotation draws |
|---|---|
| Primary depth, γ = 2 | 8 |
| Primary depth, every other γ | 4 |
| Other depths | 4 |

In the pilot, the 8 draws spread over 60.5–64.5% hops right. Averaging 4 draws keeps the noise from rotation choice well below the noise from question sampling.

**Decoding.** Decoding is greedy, so there are no sampling seeds. Determinism is re-checked per model with 100 repeated normal-model answers.

### 3.5 Questions

**Test set.** A fresh `test` split from the benchmark v4 generator, with the same seed and settings as the pilot:

- 160 questions per hop, for hops 1–5;
- the test split's seed offset (2,000,000) cannot overlap the calibration or pilot items;
- prompt length is fixed at the same 2,147 ± 15 characters;
- the shortcut audit runs as before.

**Per-model sample:** 640 questions (hops 2–5) for every condition, plus the 160 one-hop questions for H4.

**Power.** The pilot's S2 − R2 standard error was 1.35 points at 400 questions.

| Sample | Standard error | Power |
|---|---|---|
| 640 questions, one model | 1.07 | 80% to detect a 3-point effect, 98% for the pilot's 4.4 |
| 4 models pooled | about 0.55 | can detect about 1.5 points |

**Calibration** stays on the existing 56-question calibration split, run separately for each (model, layer).

## 4. Stages

| Stage | What | Where | Gate to continue |
|---|---|---|---|
| 0 | Generalise the code (§6), CPU logic checks on fake data, dry runs | local, Modal dry run | dry runs print the right plan and cost |
| 1 | Generate the test split, run the shortcut audit, freeze the file hash | local, CPU only | audit clean, no ID overlap with pilot or calibration |
| 2 | **Screening:** normal model only, 100 pilot-split questions per hop, hops 2–5, all candidate models, plus the determinism check | Modal | pick 4 models by the §3.1 rules |
| 3 | **Freeze:** commit this plan, the code hash, the scorer and the analysis script before any test-split answer exists | git | — |
| 4 | Calibrate every (model, layer): spectrum, r for 99% energy, c, τ for each γ | Modal | S and R sizes match within 1% |
| 5 | **Tier A:** primary depth, all γ, 1-hop control | Modal | — |
| 6 | **Tier B:** the other 3 depths, γ = 0.5 and 2 | Modal | — |
| 7 | Run the frozen analysis; report every pre-registered test, then the exploratory ones | local | — |

Tier A runs before Tier B, so the confirmatory answer exists even if Tier B is cut.

## 5. Size and cost

The pilot measured 2.65 GPU-seconds per answer on an A100 (crucial run: 23,764 GPU-seconds for 8,968 answers). The restore run measured 2.76. The estimate below uses 2.7 s and $2.50 per GPU-hour, and adds 30% for Gemma 9B.

| Per model | Conditions | Questions | Answers |
|---|---|---|---|
| Tier A: B, S at 4 γ, R (8 + 3×4 draws) | 25 | 640 | 16,000 |
| Tier A: 1-hop control (B, S2, 4 × R2) | 6 | 160 | 960 |
| Tier B: 3 depths × (S2 + 4 R2 + S0.5 + 4 R0.5) | 30 | 640 | 19,200 |
| **Total per model** | | | **36,160** (≈ 27 GPU-hours, ≈ $68) |

| Whole sweep | GPU-hours | Cost |
|---|---|---|
| 4 models, Tiers A + B | ≈ 117 | ≈ $290 |
| Screening (7 candidates × 500 answers) | ≈ 3 | ≈ $7 |
| Calibration (16 model-layer pairs) | ≈ 1 | ≈ $3 |
| **Total, with ~15% for retries** | **≈ 138** | **≈ $345** |

**Options:**

| Option | Change | Cost |
|---|---|---|
| Tier A only | — | ≈ $150 |
| Adding Qwen2.5 14B | about 2× the per-answer time | +≈ $140 |

**Wall-clock time:** about 14 hours with 10 A100s in parallel.

## 6. Code changes before running (done; files in `sweep/`, see RUNBOOK.md)

1. **Model-generic runner** (from `modal_crucial.py`): model ID, chat template, layer path, layer count and edit hook from a per-model table. The Gemma and OLMo edit point goes after the post-attention norm (§3.1).
2. **Depth fractions to layer index** per model; **seed rule** per §3.4. The pilot's `1000 + d` seeds were shared across γ.
3. **Scorer v2 frozen** (the fixed relation matching from `rescore.py` / `modal_cot_experiment._parse`), with a hash check at analysis time.
4. **The "gen" boundary** is positions ≥ P everywhere. The restore script used ≥ P − 1; that must not carry over.
5. **One analysis script**, written and frozen in stage 3: per-model and pooled contrasts, dose slope, error types, layer profile, plots.
6. **Spend logging and resumable shards**, as in the crucial runner, with a `--dry-run` cost estimate per stage.

## 7. Follow-ups, not in this sweep

These are the mechanism tests the pilot predicted. They come after the sweep, on 1–2 models where the effect is clearest.

- **Probe:** a linear read-out of "which relation comes next" should get worse under S, not under R.
- **Patching:** putting the clean signal back at the layers where the restore test located the lock-in (16–22 in Llama) should repair the answers.
