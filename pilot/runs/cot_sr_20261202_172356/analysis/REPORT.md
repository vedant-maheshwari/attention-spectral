# S vs R on step-by-step multi-hop reasoning (meta-llama/Meta-Llama-3-8B-Instruct)

200 questions from benchmark v4 (hops 2, 3, 4, 5), each answered step by step under every condition. Edited layer 14, operator rank r = 1393, calibrated on 56 questions (44562 token rows, 7497 of them generated reasoning). R is a random rotation in the same subspace with τ matched to S on per-token δ_res over **gen** tokens; 2 rotation draw(s) per γ, averaged per question.

## Verdict

- γ = 0.5: S − R = +0.041 [+0.000, +0.080] on the share of hops done right; **S hurt the step-by-step reasoning less than a matched rotation.** The damage is not specific to reshaping the spectrum. On direct answers, S lowered the probability of the correct choice less than R.
- γ = 2: S − R = -0.029 [-0.065, +0.009] on the share of hops done right; **No detectable difference between S and a matched rotation** on step-by-step reasoning (the CI includes 0). At this sample size there is no evidence that the spectral shape, as opposed to the size of the edit, matters. On direct answers, S lowered the probability of the correct choice more than R.

## How to read the outcomes

- **share of hops right before the first error** (primary): 1.0 = every hop right, 0.5 = half the hops right before the first mistake.
- **all hops right**, **final answer right**: end-to-end success.
- **direct**: the model must pick the answer immediately; log p of the correct choice among the 8.
- **S − R**: paired on the same questions; negative = S hurts more than a rotation of the same size.

![](fig3_paired_contrasts.png)

## Paired contrasts, all hops

| gamma | contrast | outcome | n | diff | lo | hi | p_two_sided |
|---|---|---|---|---|---|---|---|
| 0.500 | S0.5 - R0.5 | steps_frac | 200 | 0.041 | 0.000 | 0.080 | 0.047 |
| 0.500 | S0.5 - R0.5 | chain_complete | 200 | 0.072 | 0.022 | 0.122 | 0.005 |
| 0.500 | S0.5 - R0.5 | final_correct | 200 | -0.028 | -0.075 | 0.018 | 0.257 |
| 0.500 | S0.5 - R0.5 | direct_logp_answer | 200 | 0.321 | 0.197 | 0.442 | 0.000 |
| 0.500 | S0.5 - B | steps_frac | 200 | -0.002 | -0.041 | 0.035 | 0.928 |
| 0.500 | S0.5 - B | chain_complete | 200 | 0.015 | -0.035 | 0.065 | 0.630 |
| 0.500 | S0.5 - B | final_correct | 200 | -0.030 | -0.070 | 0.010 | 0.211 |
| 0.500 | S0.5 - B | direct_logp_answer | 200 | 0.303 | 0.177 | 0.422 | 0.000 |
| 0.500 | R0.5 - B | steps_frac | 200 | -0.043 | -0.078 | -0.012 | 0.007 |
| 0.500 | R0.5 - B | chain_complete | 200 | -0.058 | -0.098 | -0.020 | 0.003 |
| 0.500 | R0.5 - B | final_correct | 200 | -0.003 | -0.045 | 0.043 | 0.959 |
| 0.500 | R0.5 - B | direct_logp_answer | 200 | -0.018 | -0.099 | 0.065 | 0.686 |
| 2 | S2 - R2 | steps_frac | 200 | -0.029 | -0.065 | 0.009 | 0.130 |
| 2 | S2 - R2 | chain_complete | 200 | -0.050 | -0.095 | -0.005 | 0.028 |
| 2 | S2 - R2 | final_correct | 200 | -0.040 | -0.077 | -0.005 | 0.038 |
| 2 | S2 - R2 | direct_logp_answer | 200 | -0.415 | -0.612 | -0.225 | 0.000 |
| 2 | S2 - B | steps_frac | 200 | -0.081 | -0.127 | -0.037 | 0.000 |
| 2 | S2 - B | chain_complete | 200 | -0.105 | -0.155 | -0.055 | 0.000 |
| 2 | S2 - B | final_correct | 200 | -0.065 | -0.115 | -0.015 | 0.014 |
| 2 | S2 - B | direct_logp_answer | 200 | -0.436 | -0.635 | -0.237 | 0.000 |
| 2 | R2 - B | steps_frac | 200 | -0.052 | -0.088 | -0.019 | 0.008 |
| 2 | R2 - B | chain_complete | 200 | -0.055 | -0.098 | -0.015 | 0.006 |
| 2 | R2 - B | final_correct | 200 | -0.025 | -0.068 | 0.018 | 0.276 |
| 2 | R2 - B | direct_logp_answer | 200 | -0.021 | -0.142 | 0.098 | 0.751 |

Per hop: `paired_contrasts.csv`.

## Accuracy

![](fig1_accuracy.png)

| group | hop | n | steps_frac | chain_complete | final_correct | direct_correct | direct_p_answer | overshoot | gen_tokens | truncated | dres_gen |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B | 2 | 50 | 0.620 | 0.460 | 0.100 | 0.040 | 0.068 | 0.460 | 115.460 | 0.020 | 0.000 |
| B | 3 | 50 | 0.453 | 0.240 | 0.100 | 0.100 | 0.112 | 0.240 | 131.640 | 0.060 | 0.000 |
| B | 4 | 50 | 0.495 | 0.260 | 0.100 | 0.140 | 0.146 | 0.220 | 124.080 | 0.000 | 0.000 |
| B | 5 | 50 | 0.364 | 0.200 | 0.240 | 0.200 | 0.164 | 0.100 | 129.220 | 0.020 | 0.000 |
| B | all | 200 | 0.483 | 0.290 | 0.135 | 0.120 | 0.122 | 0.255 | 125.100 | 0.025 | 0.000 |
| S0.5 | 2 | 50 | 0.590 | 0.440 | 0.120 | 0.040 | 0.081 | 0.400 | 138.340 | 0.100 | 0.242 |
| S0.5 | 3 | 50 | 0.520 | 0.340 | 0.080 | 0.100 | 0.104 | 0.280 | 136.280 | 0.080 | 0.239 |
| S0.5 | 4 | 50 | 0.450 | 0.240 | 0.040 | 0.200 | 0.159 | 0.220 | 137.340 | 0.000 | 0.240 |
| S0.5 | 5 | 50 | 0.364 | 0.200 | 0.180 | 0.160 | 0.149 | 0.080 | 140.880 | 0.040 | 0.242 |
| S0.5 | all | 200 | 0.481 | 0.305 | 0.105 | 0.125 | 0.123 | 0.245 | 138.210 | 0.055 | 0.241 |
| R0.5 | 2 | 50 | 0.580 | 0.420 | 0.100 | 0.020 | 0.062 | 0.410 | 114.660 | 0.020 | 0.233 |
| R0.5 | 3 | 50 | 0.463 | 0.210 | 0.140 | 0.110 | 0.113 | 0.190 | 124.450 | 0.030 | 0.233 |
| R0.5 | 4 | 50 | 0.430 | 0.200 | 0.100 | 0.180 | 0.148 | 0.150 | 119.270 | 0.020 | 0.233 |
| R0.5 | 5 | 50 | 0.286 | 0.100 | 0.190 | 0.180 | 0.160 | 0.020 | 133.880 | 0.050 | 0.233 |
| R0.5 | all | 200 | 0.440 | 0.233 | 0.133 | 0.122 | 0.121 | 0.193 | 123.065 | 0.030 | 0.233 |
| S2 | 2 | 50 | 0.550 | 0.380 | 0.120 | 0.020 | 0.072 | 0.380 | 110.600 | 0.020 | 0.305 |
| S2 | 3 | 50 | 0.413 | 0.160 | 0.040 | 0.120 | 0.125 | 0.160 | 124.900 | 0.040 | 0.305 |
| S2 | 4 | 50 | 0.335 | 0.100 | 0.060 | 0.140 | 0.139 | 0.080 | 118.460 | 0.000 | 0.304 |
| S2 | 5 | 50 | 0.312 | 0.100 | 0.060 | 0.120 | 0.149 | 0.080 | 129.740 | 0.020 | 0.306 |
| S2 | all | 200 | 0.403 | 0.185 | 0.070 | 0.100 | 0.121 | 0.175 | 120.925 | 0.020 | 0.305 |
| R2 | 2 | 50 | 0.550 | 0.390 | 0.100 | 0.020 | 0.059 | 0.380 | 110.590 | 0.020 | 0.304 |
| R2 | 3 | 50 | 0.467 | 0.230 | 0.090 | 0.110 | 0.115 | 0.210 | 127.280 | 0.070 | 0.304 |
| R2 | 4 | 50 | 0.395 | 0.180 | 0.090 | 0.160 | 0.150 | 0.140 | 121.840 | 0.030 | 0.304 |
| R2 | 5 | 50 | 0.314 | 0.140 | 0.160 | 0.180 | 0.156 | 0.050 | 137.380 | 0.050 | 0.304 |
| R2 | all | 200 | 0.431 | 0.235 | 0.110 | 0.117 | 0.120 | 0.195 | 124.272 | 0.043 | 0.304 |

![](fig2_step_survival.png)

## What went wrong first

![](fig6_first_error_types.png)

| group | none (all hops right) | wrong_lookup | wrong_relation | wrong_source |
|---|---|---|---|---|
| B | 0.290 | 0.340 | 0.315 | 0.055 |
| S0.5 | 0.305 | 0.315 | 0.325 | 0.055 |
| R0.5 | 0.233 | 0.328 | 0.365 | 0.075 |
| S2 | 0.185 | 0.345 | 0.370 | 0.100 |
| R2 | 0.235 | 0.312 | 0.367 | 0.085 |

Final answer, by role among the 8 choices:

| group | answer | hop_minus_1 | hop_plus_1 | none | not_a_choice | parallel | random | wrong_branch |
|---|---|---|---|---|---|---|---|---|
| B | 0.135 | 0.005 | 0.150 | 0.020 | 0.550 | 0.055 | 0.035 | 0.050 |
| S0.5 | 0.105 | 0.005 | 0.175 | 0.010 | 0.525 | 0.100 | 0.055 | 0.025 |
| R0.5 | 0.133 | 0.007 | 0.145 | 0.025 | 0.517 | 0.065 | 0.052 | 0.055 |
| S2 | 0.070 | 0.000 | 0.130 | 0.020 | 0.610 | 0.100 | 0.025 | 0.045 |
| R2 | 0.110 | 0.007 | 0.155 | 0.010 | 0.565 | 0.072 | 0.030 | 0.050 |

## Was S matched to R on these questions?

Calibration (fitted questions):

| op | prompt | gen |
|---|---|---|
| S0.5 | 0.1595 | 0.2344 |
| R0.5_d0 | 0.1707 | 0.2344 |
| R0.5_d1 | 0.1698 | 0.2344 |
| S2 | 0.1978 | 0.3053 |
| R2_d0 | 0.2223 | 0.3053 |
| R2_d1 | 0.2212 | 0.3053 |

Test questions (mean per-token δ_res; ratio near 1 = matched):

| gamma | S_prompt | R_prompt | S_gen | R_gen | gen_ratio_S_over_R |
|---|---|---|---|---|---|
| 0.5000 | 0.1608 | 0.1701 | 0.2409 | 0.2333 | 1.0328 |
| 2 | 0.1978 | 0.2215 | 0.3049 | 0.3040 | 1.0031 |

![](fig4_dres_matching.png)

## Spectra of the reasoning steps

Y stable rank over the last tokens of each step, at layers [np.int64(6), np.int64(14), np.int64(18), np.int64(22), np.int64(30)].

![](fig5_step_spectra.png)

| group | 6 | 14 | 18 | 22 | 30 |
|---|---|---|---|---|---|
| B | 3.386 | 4.016 | 3.538 | 3.236 | 2.772 |
| S0.5 | 3.422 | 4.423 | 3.612 | 3.277 | 2.851 |
| R0.5 | 3.409 | 4.016 | 3.507 | 3.230 | 2.829 |
| S2 | 3.357 | 2.314 | 3.457 | 3.291 | 2.938 |
| R2 | 3.396 | 4.006 | 3.501 | 3.261 | 2.866 |

Baseline, correct steps vs the first wrong step:

| layer | correct_steps | n_correct | first_wrong_step | n_first_wrong | diff |
|---|---|---|---|---|---|
| 6.000 | 3.410 | 343.000 | 3.312 | 142.000 | -0.097 |
| 14.000 | 4.101 | 343.000 | 4.032 | 142.000 | -0.069 |
| 18.000 | 3.644 | 343.000 | 3.585 | 142.000 | -0.059 |
| 22.000 | 3.124 | 343.000 | 3.191 | 142.000 | 0.067 |
| 30.000 | 2.743 | 343.000 | 2.838 | 142.000 | 0.095 |

## Caveats

- One edited layer and one model. Greedy decoding, so each question gives one reasoning path per condition.
- Steps are scored by the person named at the end of each `Step k:` line; free-form answers that skip the format count as missing steps.
- The direct score uses the first token of each name; check `first_token_collision` in the records.
