# S vs R on step-by-step multi-hop reasoning (meta-llama/Meta-Llama-3-8B-Instruct)

8 questions from benchmark v4 (hops 2, 3, 4, 5), each answered step by step under every condition (`examples` prompt). Edited layer 14, operator rank r = 1243, calibrated on 14 questions (12752 token rows, 1280 of them generated reasoning). R is a random rotation in the same subspace with τ matched to S on per-token δ_res over **gen** tokens; 2 rotation draw(s) per γ, averaged per question.

## Verdict

- γ = 0.5: S − R = -0.026 [-0.094, +0.042] on the share of hops done right; **No detectable difference between S and a matched rotation** on step-by-step reasoning (the CI includes 0). At this sample size there is no evidence that the spectral shape, as opposed to the size of the edit, matters. On direct answers, log p of the correct choice ended higher under S than under R.
- γ = 2: S − R = -0.133 [-0.308, +0.042] on the share of hops done right; **No detectable difference between S and a matched rotation** on step-by-step reasoning (the CI includes 0). At this sample size there is no evidence that the spectral shape, as opposed to the size of the edit, matters. On direct answers, log p of the correct choice ended lower under S than under R.

## How to read the outcomes

- **share of hops right before the first error** (primary): 1.0 = every hop right, 0.5 = half the hops right before the first mistake.
- **all hops right**, **final answer right**: end-to-end success.
- **direct**: the model must pick the answer immediately; log p of the correct choice among the 8.
- **S − R**: paired on the same questions; negative = S hurts more than a rotation of the same size.

![](fig3_paired_contrasts.png)

## Paired contrasts, all hops

| gamma | contrast | outcome | n | diff | lo | hi | p_two_sided |
|---|---|---|---|---|---|---|---|
| 0.500 | S0.5 - R0.5 | steps_frac | 8 | -0.026 | -0.094 | 0.042 | 0.473 |
| 0.500 | S0.5 - R0.5 | chain_complete | 8 | -0.062 | -0.125 | 0.000 | 0.501 |
| 0.500 | S0.5 - R0.5 | final_correct | 8 | -0.062 | -0.125 | 0.000 | 0.520 |
| 0.500 | S0.5 - R0.5 | direct_logp_answer | 8 | 0.175 | 0.048 | 0.290 | 0.000 |
| 0.500 | S0.5 - B | steps_frac | 8 | 0.042 | 0.000 | 0.083 | 0.477 |
| 0.500 | S0.5 - B | chain_complete | 8 | 0.000 | 0.000 | 0.000 | 1.000 |
| 0.500 | S0.5 - B | final_correct | 8 | 0.000 | 0.000 | 0.000 | 1.000 |
| 0.500 | S0.5 - B | direct_logp_answer | 8 | 0.329 | 0.031 | 0.626 | 0.050 |
| 0.500 | R0.5 - B | steps_frac | 8 | 0.068 | 0.000 | 0.135 | 0.128 |
| 0.500 | R0.5 - B | chain_complete | 8 | 0.062 | 0.000 | 0.125 | 0.474 |
| 0.500 | R0.5 - B | final_correct | 8 | 0.062 | 0.000 | 0.125 | 0.527 |
| 0.500 | R0.5 - B | direct_logp_answer | 8 | 0.154 | -0.113 | 0.421 | 0.457 |
| 2 | S2 - R2 | steps_frac | 8 | -0.133 | -0.308 | 0.042 | 0.110 |
| 2 | S2 - R2 | chain_complete | 8 | -0.250 | -0.500 | 0.000 | 0.142 |
| 2 | S2 - R2 | final_correct | 8 | -0.250 | -0.500 | 0.000 | 0.123 |
| 2 | S2 - R2 | direct_logp_answer | 8 | -0.698 | -1.236 | -0.160 | 0.000 |
| 2 | S2 - B | steps_frac | 8 | -0.040 | -0.258 | 0.179 | 0.775 |
| 2 | S2 - B | chain_complete | 8 | -0.125 | -0.375 | 0.125 | 0.656 |
| 2 | S2 - B | final_correct | 8 | -0.125 | -0.375 | 0.125 | 0.682 |
| 2 | S2 - B | direct_logp_answer | 8 | -0.573 | -1.337 | 0.190 | 0.135 |
| 2 | R2 - B | steps_frac | 8 | 0.094 | -0.042 | 0.229 | 0.134 |
| 2 | R2 - B | chain_complete | 8 | 0.125 | 0.000 | 0.250 | 0.464 |
| 2 | R2 - B | final_correct | 8 | 0.125 | 0.000 | 0.250 | 0.515 |
| 2 | R2 - B | direct_logp_answer | 8 | 0.124 | -0.159 | 0.415 | 0.498 |

Per hop: `paired_contrasts.csv`.

## Accuracy

![](fig1_accuracy.png)

| group | hop | n | steps_frac | chain_complete | final_correct | direct_correct | direct_p_answer | overshoot | gen_tokens | truncated | dres_gen |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B | 2 | 2 | 0.500 | 0.500 | 1.000 | 0.000 | 0.004 | 0.000 | 44.500 | 0.000 | 0.000 |
| B | 3 | 2 | 0.333 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 64.500 | 0.000 | 0.000 |
| B | 4 | 2 | 0.125 | 0.000 | 0.000 | 0.500 | 0.309 | 0.000 | 91.000 | 0.000 | 0.000 |
| B | 5 | 2 | 0.500 | 0.500 | 0.500 | 0.500 | 0.376 | 0.000 | 137.500 | 0.000 | 0.000 |
| B | all | 8 | 0.365 | 0.250 | 0.375 | 0.250 | 0.172 | 0.000 | 84.375 | 0.000 | 0.000 |
| S0.5 | 2 | 2 | 0.500 | 0.500 | 1.000 | 0.000 | 0.013 | 0.000 | 44.500 | 0.000 | 0.248 |
| S0.5 | 3 | 2 | 0.500 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 71.000 | 0.000 | 0.243 |
| S0.5 | 4 | 2 | 0.125 | 0.000 | 0.000 | 0.500 | 0.257 | 0.000 | 75.500 | 0.000 | 0.243 |
| S0.5 | 5 | 2 | 0.500 | 0.500 | 0.500 | 0.500 | 0.272 | 0.000 | 111.500 | 0.000 | 0.244 |
| S0.5 | all | 8 | 0.406 | 0.250 | 0.375 | 0.250 | 0.135 | 0.000 | 75.625 | 0.000 | 0.244 |
| R0.5 | 2 | 2 | 0.500 | 0.500 | 1.000 | 0.000 | 0.016 | 0.000 | 44.500 | 0.000 | 0.229 |
| R0.5 | 3 | 2 | 0.417 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 65.000 | 0.000 | 0.229 |
| R0.5 | 4 | 2 | 0.312 | 0.250 | 0.250 | 0.500 | 0.346 | 0.000 | 72.500 | 0.000 | 0.227 |
| R0.5 | 5 | 2 | 0.500 | 0.500 | 0.500 | 0.500 | 0.353 | 0.000 | 121.000 | 0.000 | 0.227 |
| R0.5 | all | 8 | 0.432 | 0.312 | 0.438 | 0.250 | 0.179 | 0.000 | 75.750 | 0.000 | 0.228 |
| S2 | 2 | 2 | 0.000 | 0.000 | 0.500 | 0.000 | 0.006 | 0.000 | 74.000 | 0.000 | 0.304 |
| S2 | 3 | 2 | 0.500 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 65.500 | 0.000 | 0.301 |
| S2 | 4 | 2 | 0.500 | 0.500 | 0.500 | 0.500 | 0.397 | 0.000 | 89.000 | 0.000 | 0.303 |
| S2 | 5 | 2 | 0.300 | 0.000 | 0.000 | 0.500 | 0.451 | 0.000 | 95.000 | 0.000 | 0.306 |
| S2 | all | 8 | 0.325 | 0.125 | 0.250 | 0.250 | 0.213 | 0.000 | 80.875 | 0.000 | 0.304 |
| R2 | 2 | 2 | 0.500 | 0.500 | 1.000 | 0.000 | 0.022 | 0.000 | 44.500 | 0.000 | 0.303 |
| R2 | 3 | 2 | 0.333 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 61.500 | 0.000 | 0.301 |
| R2 | 4 | 2 | 0.500 | 0.500 | 0.500 | 0.500 | 0.316 | 0.000 | 78.250 | 0.000 | 0.298 |
| R2 | 5 | 2 | 0.500 | 0.500 | 0.500 | 0.500 | 0.335 | 0.000 | 156.000 | 0.000 | 0.301 |
| R2 | all | 8 | 0.458 | 0.375 | 0.500 | 0.250 | 0.168 | 0.000 | 85.062 | 0.000 | 0.301 |

![](fig2_step_survival.png)

## What went wrong first

![](fig6_first_error_types.png)

| group | none (all hops right) | wrong_lookup | wrong_relation | wrong_source |
|---|---|---|---|---|
| B | 0.250 | 0.500 | 0.125 | 0.125 |
| S0.5 | 0.250 | 0.500 | 0.125 | 0.125 |
| R0.5 | 0.312 | 0.438 | 0.125 | 0.125 |
| S2 | 0.125 | 0.625 | 0.125 | 0.125 |
| R2 | 0.375 | 0.312 | 0.188 | 0.125 |

Final answer, by role among the 8 choices:

| group | answer | hop_plus_1 | none | not_a_choice | parallel | wrong_branch |
|---|---|---|---|---|---|---|
| B | 0.375 | 0.125 | 0.125 | 0.250 | 0.125 | 0.000 |
| S0.5 | 0.375 | 0.125 | 0.000 | 0.375 | 0.125 | 0.000 |
| R0.5 | 0.438 | 0.062 | 0.062 | 0.375 | 0.062 | 0.000 |
| S2 | 0.250 | 0.000 | 0.000 | 0.625 | 0.000 | 0.125 |
| R2 | 0.500 | 0.062 | 0.000 | 0.375 | 0.000 | 0.062 |

## Was S matched to R on these questions?

Calibration (fitted questions):

| op | prompt | gen |
|---|---|---|
| S0.5 | 0.1653 | 0.2298 |
| R0.5_d0 | 0.1743 | 0.2298 |
| R0.5_d1 | 0.1754 | 0.2298 |
| S2 | 0.2097 | 0.3033 |
| R2_d0 | 0.2301 | 0.3033 |
| R2_d1 | 0.2315 | 0.3033 |

Test questions (mean per-token δ_res; ratio near 1 = matched):

| gamma | S_prompt | R_prompt | S_gen | R_gen | gen_ratio_S_over_R |
|---|---|---|---|---|---|
| 0.5000 | 0.1699 | 0.1744 | 0.2445 | 0.2279 | 1.0728 |
| 2 | 0.2102 | 0.2303 | 0.3037 | 0.3009 | 1.0095 |

![](fig4_dres_matching.png)

## Spectra of the reasoning steps

Y stable rank over the last tokens of each step, at layers [np.int64(6), np.int64(14), np.int64(16), np.int64(18), np.int64(22), np.int64(30)].

![](fig5_step_spectra.png)

| group | 6 | 14 | 16 | 18 | 22 | 30 |
|---|---|---|---|---|---|---|
| B | 3.432 | 4.007 | 4.150 | 3.555 | 3.374 | 2.833 |
| S0.5 | 3.429 | 4.498 | 4.012 | 3.614 | 3.336 | 2.934 |
| R0.5 | 3.422 | 4.030 | 4.127 | 3.645 | 3.451 | 2.839 |
| S2 | 3.527 | 2.360 | 3.843 | 3.491 | 3.524 | 2.866 |
| R2 | 3.393 | 3.968 | 4.041 | 3.559 | 3.473 | 2.932 |

Baseline, correct steps vs the first wrong step:

| layer | correct_steps | n_correct | first_wrong_step | n_first_wrong | diff |
|---|---|---|---|---|---|
| 6.000 | 3.540 | 11.000 | 3.200 | 6.000 | -0.340 |
| 14.000 | 4.024 | 11.000 | 4.176 | 6.000 | 0.152 |
| 16.000 | 4.075 | 11.000 | 3.969 | 6.000 | -0.106 |
| 18.000 | 3.510 | 11.000 | 3.747 | 6.000 | 0.237 |
| 22.000 | 3.335 | 11.000 | 3.420 | 6.000 | 0.085 |
| 30.000 | 3.143 | 11.000 | 2.986 | 6.000 | -0.157 |

## Spectral metrics on identical text

Every condition re-read the same prompt and the same baseline reasoning, and the attention output was recorded at every token. Definitions: top of `spectral_metrics.py`.

Main metrics: push towards / alignment with the correct person, and subspace overlap. Treat the rest as exploratory: many are tested, so some will look significant by chance.

At the edited layer (14), S changes the spectrum and R does not **by construction**. Evidence starts at later layers.

![](fig7_spectral_by_layer.png)

### Main metrics, S - R

| scope | metric | layer | contrast | n | diff | lo | hi |
|---|---|---|---|---|---|---|---|
| prompt | overlap_base | 14 | S0.5 - R0.5 | 8 | -0.135 | -0.143 | -0.127 |
| prompt | overlap_base | 14 | S2 - R2 | 8 | 0.343 | 0.327 | 0.359 |
| prompt | overlap_base | 16 | S0.5 - R0.5 | 8 | -0.008 | -0.017 | -0.000 |
| prompt | overlap_base | 16 | S2 - R2 | 8 | -0.010 | -0.018 | -0.003 |
| prompt | overlap_base | 18 | S0.5 - R0.5 | 8 | -0.004 | -0.013 | 0.006 |
| prompt | overlap_base | 18 | S2 - R2 | 8 | 0.004 | -0.011 | 0.020 |
| prompt | overlap_base | 22 | S0.5 - R0.5 | 8 | -0.007 | -0.014 | 0.001 |
| prompt | overlap_base | 22 | S2 - R2 | 8 | -0.007 | -0.014 | 0.000 |
| prompt | overlap_base | 30 | S0.5 - R0.5 | 8 | -0.013 | -0.015 | -0.010 |
| prompt | overlap_base | 30 | S2 - R2 | 8 | -0.018 | -0.020 | -0.015 |
| step | answer_push | 14 | S0.5 - R0.5 | 6 | -0.024 | -0.040 | -0.007 |
| step | answer_push | 14 | S2 - R2 | 6 | 0.039 | 0.011 | 0.083 |
| step | answer_cos | 14 | S0.5 - R0.5 | 6 | -0.002 | -0.004 | -0.001 |
| step | answer_cos | 14 | S2 - R2 | 6 | 0.004 | 0.001 | 0.009 |
| step | overlap_base | 14 | S0.5 - R0.5 | 8 | -0.101 | -0.150 | -0.051 |
| step | overlap_base | 14 | S2 - R2 | 8 | -0.028 | -0.053 | -0.002 |
| step | answer_push | 16 | S0.5 - R0.5 | 6 | 0.011 | -0.005 | 0.025 |
| step | answer_push | 16 | S2 - R2 | 6 | -0.010 | -0.023 | 0.009 |
| step | answer_cos | 16 | S0.5 - R0.5 | 6 | 0.001 | -0.001 | 0.003 |
| step | answer_cos | 16 | S2 - R2 | 6 | -0.002 | -0.003 | -0.000 |
| step | overlap_base | 16 | S0.5 - R0.5 | 8 | -0.008 | -0.012 | -0.005 |
| step | overlap_base | 16 | S2 - R2 | 8 | -0.072 | -0.096 | -0.049 |
| step | answer_push | 18 | S0.5 - R0.5 | 6 | 0.007 | -0.002 | 0.013 |
| step | answer_push | 18 | S2 - R2 | 6 | -0.001 | -0.025 | 0.012 |
| step | answer_cos | 18 | S0.5 - R0.5 | 6 | 0.001 | 0.000 | 0.002 |
| step | answer_cos | 18 | S2 - R2 | 6 | -0.000 | -0.003 | 0.002 |
| step | overlap_base | 18 | S0.5 - R0.5 | 8 | -0.047 | -0.060 | -0.033 |
| step | overlap_base | 18 | S2 - R2 | 8 | -0.073 | -0.110 | -0.035 |
| step | answer_push | 22 | S0.5 - R0.5 | 6 | -0.021 | -0.057 | 0.027 |
| step | answer_push | 22 | S2 - R2 | 6 | -0.012 | -0.221 | 0.249 |
| step | answer_cos | 22 | S0.5 - R0.5 | 6 | -0.000 | -0.003 | 0.003 |
| step | answer_cos | 22 | S2 - R2 | 6 | -0.001 | -0.021 | 0.023 |
| step | overlap_base | 22 | S0.5 - R0.5 | 8 | -0.050 | -0.112 | 0.011 |
| step | overlap_base | 22 | S2 - R2 | 8 | -0.073 | -0.095 | -0.048 |
| step | answer_push | 30 | S0.5 - R0.5 | 6 | -0.009 | -0.053 | 0.059 |
| step | answer_push | 30 | S2 - R2 | 6 | 0.060 | -0.061 | 0.236 |
| step | answer_cos | 30 | S0.5 - R0.5 | 6 | 0.002 | -0.001 | 0.008 |
| step | answer_cos | 30 | S2 - R2 | 6 | 0.003 | -0.001 | 0.008 |
| step | overlap_base | 30 | S0.5 - R0.5 | 8 | -0.042 | -0.068 | -0.017 |
| step | overlap_base | 30 | S2 - R2 | 8 | -0.018 | -0.041 | 0.005 |

### Margin of the correct person at the moment the name is chosen

Final logit of the correct person minus the best other person.

| contrast | n | diff | lo | hi |
|---|---|---|---|---|
| S0.5 - R0.5 | 6 | -0.832 | -1.022 | -0.624 |
| S0.5 - B | 6 | -0.794 | -1.281 | -0.418 |
| R0.5 - B | 6 | 0.038 | -0.430 | 0.404 |
| S2 - R2 | 6 | -0.068 | -1.875 | 2.487 |
| S2 - B | 6 | -0.096 | -1.805 | 2.225 |
| R2 - B | 6 | -0.028 | -0.615 | 0.493 |

### Do right and wrong steps differ? (baseline)

![](fig8_right_vs_wrong.png)

Steps with the same step number are compared; `effect_sd` = wrong minus right in standard deviations. This is a correlation, not a cause.

| metric | layer | right_mean | wrong_mean | n_right | n_wrong | effect_sd | lo | hi |
|---|---|---|---|---|---|---|---|---|
| srank | 6 | 3.036 | 2.920 | 10 | 6 | 0.030 | -0.365 | 0.435 |
| erank | 6 | 7.383 | 6.954 | 10 | 6 | -0.574 | -0.995 | -0.095 |
| srank | 14 | 3.674 | 3.616 | 10 | 6 | -0.211 | -0.576 | 0.159 |
| erank | 14 | 8.321 | 8.127 | 10 | 6 | -0.513 | -1.185 | 0.159 |
| srank | 16 | 3.832 | 3.850 | 10 | 6 | 0.421 | 0.102 | 0.765 |
| erank | 16 | 8.121 | 8.081 | 10 | 6 | 0.232 | -0.263 | 0.763 |
| srank | 18 | 3.002 | 3.625 | 10 | 6 | 0.751 | 0.414 | 1.101 |
| erank | 18 | 6.918 | 7.415 | 10 | 6 | 0.414 | -0.475 | 1.302 |
| srank | 22 | 3.565 | 3.280 | 10 | 6 | -0.619 | -1.691 | 0.453 |
| erank | 22 | 7.439 | 7.104 | 10 | 6 | -0.603 | -0.911 | -0.253 |
| srank | 30 | 2.426 | 2.670 | 10 | 6 | 0.440 | -0.318 | 1.155 |
| erank | 30 | 5.987 | 6.077 | 10 | 6 | 0.404 | -0.237 | 1.072 |

### Recovery across layers

Relative change of the residual stream, mean over reasoning tokens.

| layer | R0.5 | R2 | S0.5 | S2 |
|---|---|---|---|---|
| 14 | 0.213 | 0.283 | 0.246 | 0.313 |
| 15 | 0.195 | 0.260 | 0.228 | 0.298 |
| 16 | 0.182 | 0.244 | 0.214 | 0.283 |
| 18 | 0.157 | 0.210 | 0.186 | 0.253 |
| 22 | 0.130 | 0.175 | 0.154 | 0.213 |
| 30 | 0.102 | 0.137 | 0.125 | 0.171 |
| 31 | 0.120 | 0.164 | 0.158 | 0.206 |

All metrics, layers and contrasts: `spectral_contrasts.csv`, `spectral_means.csv`, `spectral_rows.csv`.

## Caveats

- One edited layer and one model. Greedy decoding, so each question gives one reasoning path per condition.
- Steps are scored by the person named at the end of each `Step k:` line; free-form answers that skip the format count as missing steps.
- The direct score uses the first token of each name; check `first_token_collision` in the records.
