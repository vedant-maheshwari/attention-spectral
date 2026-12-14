# S vs R on step-by-step multi-hop reasoning (meta-llama/Meta-Llama-3-8B-Instruct)

400 questions from benchmark v4 (hops 2, 3, 4, 5), each answered step by step under every condition (`examples` prompt). Edited layer 14, operator rank r = 1380, calibrated on 56 questions (51040 token rows, 5149 of them generated reasoning). R is a random rotation in the same subspace with τ matched to S on per-token δ_res over **gen** tokens; 2 rotation draw(s) per γ, averaged per question.

## Verdict

- γ = 0.5: S − R = -0.009 [-0.033, +0.014] on the share of hops done right; **No detectable difference between S and a matched rotation** on step-by-step reasoning (the CI includes 0). At this sample size there is no evidence that the spectral shape, as opposed to the size of the edit, matters. On direct answers, log p of the correct choice ended higher under S than under R.
- γ = 2: S − R = -0.033 [-0.058, -0.009] on the share of hops done right; **S hurt the step-by-step reasoning more than a matched rotation.** This is evidence that the spectrum itself matters, beyond the size of the edit. On direct answers, log p of the correct choice ended lower under S than under R.

## How to read the outcomes

- **share of hops right before the first error** (primary): 1.0 = every hop right, 0.5 = half the hops right before the first mistake.
- **all hops right**, **final answer right**: end-to-end success.
- **direct**: the model must pick the answer immediately; log p of the correct choice among the 8.
- **S − R**: paired on the same questions; negative = S hurts more than a rotation of the same size.

![](fig3_paired_contrasts.png)

## Paired contrasts, all hops

| gamma | contrast | outcome | n | diff | lo | hi | p_two_sided |
|---|---|---|---|---|---|---|---|
| 0.500 | S0.5 - R0.5 | steps_frac | 400 | -0.009 | -0.033 | 0.014 | 0.463 |
| 0.500 | S0.5 - R0.5 | chain_complete | 400 | -0.001 | -0.030 | 0.028 | 0.949 |
| 0.500 | S0.5 - R0.5 | final_correct | 400 | 0.021 | -0.013 | 0.058 | 0.241 |
| 0.500 | S0.5 - R0.5 | direct_logp_answer | 400 | 0.627 | 0.515 | 0.731 | 0.000 |
| 0.500 | S0.5 - B | steps_frac | 400 | -0.020 | -0.044 | 0.003 | 0.089 |
| 0.500 | S0.5 - B | chain_complete | 400 | -0.013 | -0.040 | 0.013 | 0.389 |
| 0.500 | S0.5 - B | final_correct | 400 | 0.013 | -0.018 | 0.045 | 0.458 |
| 0.500 | S0.5 - B | direct_logp_answer | 400 | 0.426 | 0.339 | 0.518 | 0.000 |
| 0.500 | R0.5 - B | steps_frac | 400 | -0.011 | -0.030 | 0.006 | 0.224 |
| 0.500 | R0.5 - B | chain_complete | 400 | -0.011 | -0.035 | 0.013 | 0.369 |
| 0.500 | R0.5 - B | final_correct | 400 | -0.009 | -0.037 | 0.019 | 0.563 |
| 0.500 | R0.5 - B | direct_logp_answer | 400 | -0.201 | -0.264 | -0.139 | 0.000 |
| 2 | S2 - R2 | steps_frac | 400 | -0.033 | -0.058 | -0.009 | 0.011 |
| 2 | S2 - R2 | chain_complete | 400 | -0.044 | -0.077 | -0.013 | 0.010 |
| 2 | S2 - R2 | final_correct | 400 | -0.040 | -0.075 | -0.005 | 0.029 |
| 2 | S2 - R2 | direct_logp_answer | 400 | -0.411 | -0.526 | -0.296 | 0.000 |
| 2 | S2 - B | steps_frac | 400 | -0.054 | -0.084 | -0.026 | 0.000 |
| 2 | S2 - B | chain_complete | 400 | -0.065 | -0.100 | -0.030 | 0.001 |
| 2 | S2 - B | final_correct | 400 | -0.055 | -0.095 | -0.018 | 0.005 |
| 2 | S2 - B | direct_logp_answer | 400 | -0.642 | -0.788 | -0.511 | 0.000 |
| 2 | R2 - B | steps_frac | 400 | -0.022 | -0.045 | 0.000 | 0.053 |
| 2 | R2 - B | chain_complete | 400 | -0.021 | -0.051 | 0.007 | 0.147 |
| 2 | R2 - B | final_correct | 400 | -0.015 | -0.048 | 0.015 | 0.372 |
| 2 | R2 - B | direct_logp_answer | 400 | -0.231 | -0.312 | -0.147 | 0.000 |

Per hop: `paired_contrasts.csv`.

## Accuracy

![](fig1_accuracy.png)

| group | hop | n | steps_frac | chain_complete | final_correct | direct_correct | direct_p_answer | overshoot | gen_tokens | truncated | dres_gen |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B | 2 | 100 | 0.790 | 0.680 | 0.670 | 0.070 | 0.091 | 0.020 | 46.750 | 0.000 | 0.000 |
| B | 3 | 100 | 0.733 | 0.590 | 0.550 | 0.140 | 0.121 | 0.050 | 65.670 | 0.000 | 0.000 |
| B | 4 | 100 | 0.570 | 0.370 | 0.390 | 0.120 | 0.133 | 0.020 | 84.830 | 0.000 | 0.000 |
| B | 5 | 100 | 0.462 | 0.230 | 0.310 | 0.180 | 0.155 | 0.030 | 106.550 | 0.000 | 0.000 |
| B | all | 400 | 0.639 | 0.468 | 0.480 | 0.128 | 0.125 | 0.030 | 75.950 | 0.000 | 0.000 |
| S0.5 | 2 | 100 | 0.780 | 0.690 | 0.670 | 0.050 | 0.082 | 0.010 | 47.930 | 0.000 | 0.242 |
| S0.5 | 3 | 100 | 0.703 | 0.540 | 0.530 | 0.130 | 0.122 | 0.040 | 73.570 | 0.000 | 0.242 |
| S0.5 | 4 | 100 | 0.542 | 0.370 | 0.440 | 0.120 | 0.133 | 0.020 | 101.000 | 0.000 | 0.244 |
| S0.5 | 5 | 100 | 0.448 | 0.220 | 0.330 | 0.180 | 0.160 | 0.000 | 114.900 | 0.000 | 0.244 |
| S0.5 | all | 400 | 0.618 | 0.455 | 0.492 | 0.120 | 0.124 | 0.018 | 84.350 | 0.000 | 0.243 |
| R0.5 | 2 | 100 | 0.797 | 0.695 | 0.680 | 0.065 | 0.090 | 0.035 | 47.680 | 0.000 | 0.238 |
| R0.5 | 3 | 100 | 0.703 | 0.525 | 0.495 | 0.125 | 0.119 | 0.050 | 68.025 | 0.005 | 0.238 |
| R0.5 | 4 | 100 | 0.571 | 0.390 | 0.420 | 0.135 | 0.136 | 0.025 | 85.510 | 0.000 | 0.239 |
| R0.5 | 5 | 100 | 0.438 | 0.215 | 0.290 | 0.155 | 0.143 | 0.020 | 108.720 | 0.005 | 0.240 |
| R0.5 | all | 400 | 0.628 | 0.456 | 0.471 | 0.120 | 0.122 | 0.033 | 77.484 | 0.003 | 0.239 |
| S2 | 2 | 100 | 0.760 | 0.630 | 0.630 | 0.070 | 0.088 | 0.060 | 52.910 | 0.000 | 0.307 |
| S2 | 3 | 100 | 0.640 | 0.460 | 0.410 | 0.150 | 0.136 | 0.080 | 70.870 | 0.000 | 0.305 |
| S2 | 4 | 100 | 0.540 | 0.350 | 0.360 | 0.120 | 0.131 | 0.050 | 88.020 | 0.000 | 0.307 |
| S2 | 5 | 100 | 0.398 | 0.170 | 0.300 | 0.100 | 0.129 | 0.000 | 107.570 | 0.010 | 0.308 |
| S2 | all | 400 | 0.585 | 0.403 | 0.425 | 0.110 | 0.121 | 0.048 | 79.843 | 0.003 | 0.307 |
| R2 | 2 | 100 | 0.792 | 0.695 | 0.675 | 0.075 | 0.091 | 0.035 | 47.280 | 0.000 | 0.305 |
| R2 | 3 | 100 | 0.688 | 0.505 | 0.485 | 0.120 | 0.123 | 0.050 | 68.060 | 0.000 | 0.305 |
| R2 | 4 | 100 | 0.562 | 0.385 | 0.395 | 0.140 | 0.138 | 0.035 | 89.485 | 0.005 | 0.306 |
| R2 | 5 | 100 | 0.426 | 0.200 | 0.305 | 0.160 | 0.138 | 0.020 | 111.880 | 0.005 | 0.307 |
| R2 | all | 400 | 0.617 | 0.446 | 0.465 | 0.124 | 0.123 | 0.035 | 79.176 | 0.003 | 0.306 |

![](fig2_step_survival.png)

## What went wrong first

![](fig6_first_error_types.png)

| group | missing_step | none (all hops right) | wrong_lookup | wrong_relation | wrong_source |
|---|---|---|---|---|---|
| B | 0.003 | 0.468 | 0.398 | 0.125 | 0.007 |
| S0.5 | 0.007 | 0.455 | 0.375 | 0.160 | 0.003 |
| R0.5 | 0.003 | 0.456 | 0.374 | 0.164 | 0.004 |
| S2 | 0.000 | 0.403 | 0.435 | 0.147 | 0.015 |
| R2 | 0.005 | 0.446 | 0.380 | 0.165 | 0.004 |

Final answer, by role among the 8 choices:

| group | answer | hop_minus_1 | hop_plus_1 | none | not_a_choice | parallel | random | wrong_branch |
|---|---|---|---|---|---|---|---|---|
| B | 0.480 | 0.003 | 0.070 | 0.005 | 0.198 | 0.158 | 0.048 | 0.040 |
| S0.5 | 0.492 | 0.010 | 0.060 | 0.005 | 0.198 | 0.145 | 0.052 | 0.037 |
| R0.5 | 0.471 | 0.006 | 0.051 | 0.001 | 0.212 | 0.175 | 0.041 | 0.041 |
| S2 | 0.425 | 0.005 | 0.070 | 0.007 | 0.240 | 0.175 | 0.028 | 0.050 |
| R2 | 0.465 | 0.015 | 0.055 | 0.000 | 0.228 | 0.156 | 0.037 | 0.044 |

## Was S matched to R on these questions?

Calibration (fitted questions):

| op | prompt | gen |
|---|---|---|
| S0.5 | 0.1676 | 0.2397 |
| R0.5_d0 | 0.1836 | 0.2397 |
| R0.5_d1 | 0.1821 | 0.2397 |
| S2 | 0.2110 | 0.3072 |
| R2_d0 | 0.2352 | 0.3072 |
| R2_d1 | 0.2333 | 0.3072 |

Test questions (mean per-token δ_res; ratio near 1 = matched):

| gamma | S_prompt | R_prompt | S_gen | R_gen | gen_ratio_S_over_R |
|---|---|---|---|---|---|
| 0.5000 | 0.1685 | 0.1825 | 0.2433 | 0.2388 | 1.0187 |
| 2 | 0.2109 | 0.2339 | 0.3068 | 0.3059 | 1.0031 |

![](fig4_dres_matching.png)

## Spectra of the reasoning steps

Y stable rank over the last tokens of each step, at layers [np.int64(6), np.int64(14), np.int64(16), np.int64(18), np.int64(22), np.int64(30)].

![](fig5_step_spectra.png)

| group | 6 | 14 | 16 | 18 | 22 | 30 |
|---|---|---|---|---|---|---|
| B | 3.429 | 3.986 | 4.057 | 3.599 | 3.288 | 2.686 |
| S0.5 | 3.408 | 4.387 | 4.019 | 3.578 | 3.351 | 2.752 |
| R0.5 | 3.429 | 3.979 | 4.030 | 3.610 | 3.318 | 2.700 |
| S2 | 3.414 | 2.302 | 3.829 | 3.575 | 3.405 | 2.873 |
| R2 | 3.424 | 3.970 | 3.994 | 3.603 | 3.333 | 2.721 |

Baseline, correct steps vs the first wrong step:

| layer | correct_steps | n_correct | first_wrong_step | n_first_wrong | diff |
|---|---|---|---|---|---|
| 6.000 | 3.416 | 863.000 | 3.409 | 212.000 | -0.007 |
| 14.000 | 3.991 | 863.000 | 3.991 | 212.000 | -0.001 |
| 16.000 | 4.037 | 863.000 | 4.026 | 212.000 | -0.011 |
| 18.000 | 3.562 | 863.000 | 3.685 | 212.000 | 0.122 |
| 22.000 | 3.255 | 863.000 | 3.314 | 212.000 | 0.060 |
| 30.000 | 2.646 | 863.000 | 2.700 | 212.000 | 0.053 |

## Spectral metrics on identical text

Every condition re-read the same prompt and the same baseline reasoning, and the attention output was recorded at every token. Definitions: top of `spectral_metrics.py`.

Main metrics: push towards / alignment with the correct person, and subspace overlap. Treat the rest as exploratory: many are tested, so some will look significant by chance.

At the edited layer (14), S changes the spectrum and R does not **by construction**. Evidence starts at later layers.

![](fig7_spectral_by_layer.png)

### Main metrics, S - R

| scope | metric | layer | contrast | n | diff | lo | hi |
|---|---|---|---|---|---|---|---|
| prompt | overlap_base | 14 | S0.5 - R0.5 | 400 | -0.099 | -0.101 | -0.096 |
| prompt | overlap_base | 14 | S2 - R2 | 400 | 0.363 | 0.362 | 0.365 |
| prompt | overlap_base | 16 | S0.5 - R0.5 | 400 | -0.015 | -0.017 | -0.013 |
| prompt | overlap_base | 16 | S2 - R2 | 400 | -0.012 | -0.015 | -0.010 |
| prompt | overlap_base | 18 | S0.5 - R0.5 | 400 | -0.008 | -0.010 | -0.006 |
| prompt | overlap_base | 18 | S2 - R2 | 400 | -0.009 | -0.011 | -0.007 |
| prompt | overlap_base | 22 | S0.5 - R0.5 | 400 | -0.004 | -0.006 | -0.003 |
| prompt | overlap_base | 22 | S2 - R2 | 400 | -0.009 | -0.011 | -0.006 |
| prompt | overlap_base | 30 | S0.5 - R0.5 | 400 | -0.014 | -0.016 | -0.013 |
| prompt | overlap_base | 30 | S2 - R2 | 400 | -0.011 | -0.013 | -0.010 |
| step | answer_push | 14 | S0.5 - R0.5 | 368 | 0.001 | -0.006 | 0.008 |
| step | answer_push | 14 | S2 - R2 | 368 | 0.001 | -0.007 | 0.009 |
| step | answer_cos | 14 | S0.5 - R0.5 | 368 | 0.000 | -0.001 | 0.001 |
| step | answer_cos | 14 | S2 - R2 | 368 | 0.000 | -0.001 | 0.001 |
| step | overlap_base | 14 | S0.5 - R0.5 | 395 | -0.047 | -0.052 | -0.043 |
| step | overlap_base | 14 | S2 - R2 | 395 | -0.015 | -0.020 | -0.010 |
| step | answer_push | 16 | S0.5 - R0.5 | 368 | 0.003 | -0.001 | 0.008 |
| step | answer_push | 16 | S2 - R2 | 368 | -0.018 | -0.024 | -0.013 |
| step | answer_cos | 16 | S0.5 - R0.5 | 368 | 0.001 | 0.000 | 0.001 |
| step | answer_cos | 16 | S2 - R2 | 368 | -0.002 | -0.002 | -0.001 |
| step | overlap_base | 16 | S0.5 - R0.5 | 395 | -0.026 | -0.030 | -0.023 |
| step | overlap_base | 16 | S2 - R2 | 395 | -0.079 | -0.084 | -0.075 |
| step | answer_push | 18 | S0.5 - R0.5 | 368 | -0.001 | -0.004 | 0.003 |
| step | answer_push | 18 | S2 - R2 | 368 | 0.001 | -0.004 | 0.007 |
| step | answer_cos | 18 | S0.5 - R0.5 | 368 | 0.000 | -0.000 | 0.000 |
| step | answer_cos | 18 | S2 - R2 | 368 | -0.000 | -0.001 | 0.000 |
| step | overlap_base | 18 | S0.5 - R0.5 | 395 | -0.028 | -0.032 | -0.024 |
| step | overlap_base | 18 | S2 - R2 | 395 | -0.079 | -0.085 | -0.073 |
| step | answer_push | 22 | S0.5 - R0.5 | 368 | -0.014 | -0.024 | -0.004 |
| step | answer_push | 22 | S2 - R2 | 368 | 0.054 | 0.037 | 0.069 |
| step | answer_cos | 22 | S0.5 - R0.5 | 368 | -0.000 | -0.001 | 0.000 |
| step | answer_cos | 22 | S2 - R2 | 368 | 0.001 | 0.000 | 0.003 |
| step | overlap_base | 22 | S0.5 - R0.5 | 395 | -0.019 | -0.024 | -0.014 |
| step | overlap_base | 22 | S2 - R2 | 395 | -0.067 | -0.073 | -0.061 |
| step | answer_push | 30 | S0.5 - R0.5 | 368 | -0.053 | -0.086 | -0.022 |
| step | answer_push | 30 | S2 - R2 | 368 | -0.109 | -0.143 | -0.074 |
| step | answer_cos | 30 | S0.5 - R0.5 | 368 | -0.001 | -0.003 | -0.000 |
| step | answer_cos | 30 | S2 - R2 | 368 | -0.005 | -0.006 | -0.003 |
| step | overlap_base | 30 | S0.5 - R0.5 | 395 | -0.023 | -0.027 | -0.020 |
| step | overlap_base | 30 | S2 - R2 | 395 | -0.036 | -0.040 | -0.032 |

### Margin of the correct person at the moment the name is chosen

Final logit of the correct person minus the best other person.

| contrast | n | diff | lo | hi |
|---|---|---|---|---|
| S0.5 - R0.5 | 368 | -0.584 | -0.700 | -0.459 |
| S0.5 - B | 368 | -0.786 | -0.891 | -0.678 |
| R0.5 - B | 368 | -0.202 | -0.262 | -0.145 |
| S2 - R2 | 368 | 0.060 | -0.110 | 0.231 |
| S2 - B | 368 | -0.303 | -0.494 | -0.106 |
| R2 - B | 368 | -0.363 | -0.442 | -0.285 |

### Do right and wrong steps differ? (baseline)

![](fig8_right_vs_wrong.png)

Steps with the same step number are compared; `effect_sd` = wrong minus right in standard deviations. This is a correlation, not a cause.

| metric | layer | right_mean | wrong_mean | n_right | n_wrong | effect_sd | lo | hi |
|---|---|---|---|---|---|---|---|---|
| answer_push | 6 | 0.007 | 0.010 | 812 | 153 | 0.013 | -0.144 | 0.173 |
| answer_cos | 6 | 0.001 | 0.002 | 812 | 153 | 0.038 | -0.136 | 0.214 |
| srank | 6 | 2.935 | 3.007 | 812 | 206 | 0.082 | -0.039 | 0.207 |
| erank | 6 | 7.195 | 7.198 | 812 | 206 | -0.105 | -0.240 | 0.021 |
| answer_push | 14 | 0.020 | -0.006 | 812 | 153 | -0.141 | -0.302 | 0.019 |
| answer_cos | 14 | 0.002 | -0.000 | 812 | 153 | -0.128 | -0.308 | 0.046 |
| srank | 14 | 3.528 | 3.588 | 812 | 206 | 0.093 | -0.062 | 0.249 |
| erank | 14 | 8.146 | 8.194 | 812 | 206 | 0.050 | -0.095 | 0.195 |
| answer_push | 16 | 0.133 | 0.037 | 812 | 153 | -0.413 | -0.537 | -0.278 |
| answer_cos | 16 | 0.012 | 0.005 | 812 | 153 | -0.343 | -0.491 | -0.185 |
| srank | 16 | 3.886 | 3.960 | 812 | 206 | 0.054 | -0.072 | 0.179 |
| erank | 16 | 8.215 | 8.290 | 812 | 206 | 0.078 | -0.039 | 0.189 |
| answer_push | 18 | 0.078 | 0.029 | 812 | 153 | -0.303 | -0.444 | -0.162 |
| answer_cos | 18 | 0.008 | 0.004 | 812 | 153 | -0.267 | -0.417 | -0.114 |
| srank | 18 | 3.130 | 3.302 | 812 | 206 | 0.342 | 0.200 | 0.492 |
| erank | 18 | 7.032 | 7.137 | 812 | 206 | 0.201 | 0.053 | 0.350 |
| answer_push | 22 | 0.838 | 0.170 | 812 | 153 | -0.816 | -0.917 | -0.722 |
| answer_cos | 22 | 0.088 | 0.021 | 812 | 153 | -0.817 | -0.929 | -0.712 |
| srank | 22 | 3.291 | 3.315 | 812 | 206 | -0.019 | -0.161 | 0.124 |
| erank | 22 | 7.298 | 7.362 | 812 | 206 | 0.033 | -0.113 | 0.174 |
| answer_push | 30 | 1.936 | 0.918 | 812 | 153 | -0.483 | -0.611 | -0.348 |
| answer_cos | 30 | 0.071 | 0.039 | 812 | 153 | -0.417 | -0.560 | -0.263 |
| srank | 30 | 2.599 | 2.614 | 812 | 206 | 0.043 | -0.118 | 0.207 |
| erank | 30 | 5.757 | 5.782 | 812 | 206 | 0.069 | -0.095 | 0.227 |

Top-5 directions of right vs wrong steps. Lower overlap than expected (`p_lower` small) = they use different directions.

| layer | n_right | n_wrong | overlap_right_vs_wrong | overlap_if_no_difference | p_lower |
|---|---|---|---|---|---|
| 6 | 812 | 206 | 0.769 | 0.840 | 0.070 |
| 14 | 812 | 206 | 0.456 | 0.634 | 0.005 |
| 16 | 812 | 206 | 0.468 | 0.561 | 0.010 |
| 18 | 812 | 206 | 0.409 | 0.479 | 0.010 |
| 22 | 812 | 206 | 0.447 | 0.456 | 0.433 |
| 30 | 812 | 206 | 0.389 | 0.406 | 0.254 |

### Recovery across layers

Relative change of the residual stream, mean over reasoning tokens.

| layer | R0.5 | R2 | S0.5 | S2 |
|---|---|---|---|---|
| 14 | 0.223 | 0.288 | 0.241 | 0.316 |
| 15 | 0.202 | 0.262 | 0.225 | 0.300 |
| 16 | 0.189 | 0.245 | 0.212 | 0.285 |
| 18 | 0.162 | 0.211 | 0.184 | 0.254 |
| 22 | 0.134 | 0.174 | 0.152 | 0.213 |
| 30 | 0.104 | 0.136 | 0.123 | 0.168 |
| 31 | 0.123 | 0.162 | 0.156 | 0.204 |

All metrics, layers and contrasts: `spectral_contrasts.csv`, `spectral_means.csv`, `spectral_rows.csv`.

## Caveats

- One edited layer and one model. Greedy decoding, so each question gives one reasoning path per condition.
- Steps are scored by the person named at the end of each `Step k:` line; free-form answers that skip the format count as missing steps.
- The direct score uses the first token of each name; check `first_token_collision` in the records.
