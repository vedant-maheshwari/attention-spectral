# E0 pilot report — meta-llama/Llama-3.1-8B-Instruct

Run: `pilot_20261129_015345`. Items: 21 pilot items ({1: 3, 2: 3, 3: 3, 4: 3, 5: 3, 6: 3, 7: 3} per hop). The test split was not read.

## Accuracy (unmodified model)

Primary scoring: argmax of summed log-prob over the K=8 candidates.

| hop | n | acc | acc_lo | acc_hi | acc_meannorm | chance | margin_mean | gen_acc | gen_parsed | gen_tokens_mean | gen_agrees_with_scoring | in_target_band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 3 | 0.667 | 0.208 | 0.939 | 0.667 | 0.125 | 0.542 | 1.000 | 1.000 | 20.333 | 0.667 | False |
| 2 | 3 | 0.000 | 0.000 | 0.562 | 0.000 | 0.125 | -7.313 | 1.000 | 1.000 | 71.000 | 0.000 | False |
| 3 | 3 | 0.000 | 0.000 | 0.562 | 0.000 | 0.125 | -3.563 | 0.667 | 1.000 | 92.000 | 0.000 | False |
| 4 | 3 | 0.000 | 0.000 | 0.562 | 0.000 | 0.125 | -2.886 | 1.000 | 1.000 | 98.333 | 0.000 | False |
| 5 | 3 | 0.000 | 0.000 | 0.562 | 0.000 | 0.125 | -1.709 | 1.000 | 1.000 | 110.333 | 0.000 | False |
| 6 | 3 | 0.333 | 0.061 | 0.792 | 0.333 | 0.125 | -1.522 | 1.000 | 1.000 | 125.333 | 0.333 | False |
| 7 | 3 | 0.000 | 0.000 | 0.562 | 0.000 | 0.125 | -3.637 | 0.667 | 1.000 | 146.333 | 0.000 | False |

![](figures/accuracy_vs_hop.png)

### Prediction types

| hop | correct | hop_minus_1 | hop_plus_1 | unrelated |
|---|---|---|---|---|
| 1.000 | 0.667 | 0.333 | 0.000 | 0.000 |
| 2.000 | 0.000 | 1.000 | 0.000 | 0.000 |
| 3.000 | 0.000 | 1.000 | 0.000 | 0.000 |
| 4.000 | 0.000 | 0.333 | 0.000 | 0.667 |
| 5.000 | 0.000 | 0.000 | 0.333 | 0.667 |
| 6.000 | 0.333 | 0.000 | 0.000 | 0.667 |
| 7.000 | 0.000 | 0.333 | 0.333 | 0.333 |

![](figures/error_types_by_hop.png)

### Shortcut baselines (prompt-only heuristics)

| hop | chance | most_frequent | recency_last_mention | primacy_first_mention | first_hop_only |
|---|---|---|---|---|---|
| 1.000 | 0.125 | 0.125 | 0.000 | 0.000 | 1.000 |
| 2.000 | 0.125 | 0.125 | 0.000 | 0.333 | 0.000 |
| 3.000 | 0.125 | 0.125 | 0.333 | 0.000 | 0.125 |
| 4.000 | 0.125 | 0.125 | 0.000 | 0.000 | 0.125 |
| 5.000 | 0.125 | 0.125 | 0.333 | 0.333 | 0.125 |
| 6.000 | 0.125 | 0.125 | 0.000 | 0.333 | 0.125 |
| 7.000 | 0.125 | 0.125 | 0.000 | 0.000 | 0.125 |

### Prompt length

| hop | mean | std | min | max | n_bos_max |
|---|---|---|---|---|---|
| 1.0 | 331.0 | 0.0 | 331.0 | 331.0 | 1.0 |
| 2.0 | 331.0 | 0.0 | 331.0 | 331.0 | 1.0 |
| 3.0 | 331.0 | 0.0 | 331.0 | 331.0 | 1.0 |
| 4.0 | 331.0 | 0.0 | 331.0 | 331.0 | 1.0 |
| 5.0 | 331.0 | 0.0 | 331.0 | 331.0 | 1.0 |
| 6.0 | 331.0 | 0.0 | 331.0 | 331.0 | 1.0 |
| 7.0 | 331.0 | 0.0 | 331.0 | 331.0 | 1.0 |

Mean token count differs by 0.0 tokens across hops (length matching OK).

Confirmatory hops in the 70-85% target band: 0/4. Hops outside the band need distractor/K adjustment before the confirmatory run (proposal Sec. 6.1).

## Spectral metrics by hop

![](figures/srank_pre_softmax_by_hop.png)
![](figures/srank_post_softmax_by_hop.png)
![](figures/srank_post_attn_by_hop.png)
![](figures/y_spectral_by_hop.png)

Largest |Spearman rho(hop, metric)| across layers:

| layer | metric | rho | p |
|---|---|---|---|
| 4 | y_question_erank | 0.743 | 0.000 |
| 15 | y_question_srank | 0.727 | 0.000 |
| 12 | y_question_erank | 0.712 | 0.000 |
| 7 | y_question_erank | 0.684 | 0.001 |
| 14 | pos0_leverage | 0.606 | 0.004 |
| 13 | z_raw_srank | -0.602 | 0.004 |
| 11 | y_question_erank | 0.598 | 0.004 |
| 31 | sink_mass_mean | 0.594 | 0.005 |
| 14 | y_raw_srank | -0.566 | 0.007 |
| 13 | sink_mass_mean | -0.558 | 0.009 |

![](figures/hop_sensitivity_heatmap.png)

## Natural variation (metric predicts correctness, controlling for hop)

Hops used (accuracy between 5% and 95%): [1, 6]. 0/128 layer x metric tests significant at BH q<0.05.

_none_

![](figures/natural_variation.png)

## Sink diagnostics (proposal Sec. 4.5)

| layer | sink_mass_mean | n_sink_heads | pos0_leverage | y_pos0_norm_ratio | v0_norm_ratio | y_over_resid_fro |
|---|---|---|---|---|---|---|
| 0.000 | 0.348 | 8.000 | 0.007 | 0.379 | 0.159 | 0.772 |
| 1.000 | 0.783 | 30.000 | 0.003 | 0.381 | 0.076 | 0.458 |
| 2.000 | 0.846 | 32.000 | 0.001 | 0.361 | 0.042 | 0.039 |
| 3.000 | 0.821 | 32.000 | 0.003 | 0.585 | 0.054 | 0.034 |
| 4.000 | 0.705 | 29.000 | 0.003 | 0.488 | 0.086 | 0.056 |
| 5.000 | 0.673 | 29.000 | 0.002 | 0.513 | 0.132 | 0.065 |
| 6.000 | 0.590 | 23.238 | 0.003 | 0.506 | 0.160 | 0.072 |
| 7.000 | 0.483 | 16.048 | 0.003 | 0.476 | 0.203 | 0.098 |
| 8.000 | 0.473 | 14.190 | 0.006 | 0.490 | 0.217 | 0.092 |
| 9.000 | 0.445 | 7.333 | 0.006 | 0.485 | 0.224 | 0.097 |
| 10.000 | 0.485 | 14.857 | 0.005 | 0.483 | 0.218 | 0.092 |
| 11.000 | 0.415 | 5.524 | 0.005 | 0.488 | 0.280 | 0.097 |
| 12.000 | 0.414 | 4.048 | 0.007 | 0.465 | 0.225 | 0.099 |
| 13.000 | 0.456 | 12.048 | 0.003 | 0.432 | 0.215 | 0.101 |
| 14.000 | 0.491 | 15.095 | 0.002 | 0.477 | 0.220 | 0.103 |
| 15.000 | 0.546 | 19.143 | 0.002 | 0.419 | 0.164 | 0.102 |
| 16.000 | 0.617 | 23.000 | 0.001 | 0.475 | 0.154 | 0.096 |
| 17.000 | 0.675 | 26.905 | 0.001 | 0.676 | 0.136 | 0.069 |
| 18.000 | 0.797 | 32.000 | 0.001 | 0.641 | 0.080 | 0.058 |
| 19.000 | 0.776 | 32.000 | 0.000 | 0.580 | 0.073 | 0.068 |
| 20.000 | 0.778 | 30.000 | 0.001 | 0.510 | 0.074 | 0.069 |
| 21.000 | 0.791 | 28.905 | 0.000 | 0.472 | 0.092 | 0.079 |
| 22.000 | 0.769 | 32.000 | 0.000 | 0.411 | 0.050 | 0.084 |
| 23.000 | 0.839 | 32.000 | 0.001 | 0.623 | 0.043 | 0.069 |
| 24.000 | 0.810 | 31.333 | 0.000 | 0.330 | 0.046 | 0.092 |
| 25.000 | 0.819 | 32.000 | 0.001 | 0.401 | 0.059 | 0.115 |
| 26.000 | 0.724 | 28.429 | 0.001 | 0.437 | 0.085 | 0.111 |
| 27.000 | 0.772 | 30.714 | 0.001 | 0.307 | 0.056 | 0.125 |
| 28.000 | 0.686 | 23.476 | 0.005 | 0.370 | 0.107 | 0.138 |
| 29.000 | 0.738 | 26.333 | 0.006 | 0.691 | 0.104 | 0.152 |
| 30.000 | 0.561 | 19.810 | 0.010 | 0.383 | 0.109 | 0.203 |
| 31.000 | 0.603 | 21.048 | 0.023 | 0.334 | 0.146 | 0.309 |

![](figures/sink_heads_heatmap.png)
![](figures/sink_by_layer.png)

BOS tokens per prompt (max): 1.

## Pilot S vs R contrast

S = spectral operator M_gamma; R = direction-only rotation with tau matched on mean calibration delta_res; B = unmodified. R is averaged over draws per item; CI = paired bootstrap over items.

| layer | hop | gamma | n | acc_B | acc_S | acc_R | S_minus_R | S_minus_R_lo | S_minus_R_hi | delta_res_S | delta_res_R |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 14.000 | 2.000 | 0.500 | 3.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.050 | 0.050 |
| 14.000 | 2.000 | 2.000 | 3.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.054 | 0.053 |

![](figures/intervention_accuracy_h2.png)
![](figures/intervention_S_minus_R_h2.png)
![](figures/intervention_delta_res.png)

### Calibration operator

| layer | gamma | r | c | calib_srank_before | calib_srank_after | calib_erank_before | calib_erank_after | S_calib_delta_res | R_calib_delta_res_mean | R_tau_mean | R_all_matched |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 14 | 0.500 | 932 | 0.409 | 7.667 | 45.239 | 1187.720 | 1421.909 | 0.050 | 0.050 | 1.138 | True |
| 14 | 2.000 | 932 | 1.769 | 7.667 | 2.519 | 1187.720 | 725.893 | 0.053 | 0.053 | 1.222 | True |

### Unit tests (proposal Sec. 8)

| layer | gamma1_identity_max_diff | gamma1_identity_pass | fold_rel_err | fold_pass | S_trace_rel_err_max | S_spectrum_rel_err_max | R_spectrum_rel_err_max |
|---|---|---|---|---|---|---|---|
| 14 | 0.00e+00 | True | 2.49e-03 | True | 3.57e-16 | 9.86e-16 | 1.01e-08 |

## Sample size (simulation)

Baselines from this pilot (h=1..4). Unpaired simulation, so the paired confirmatory design needs fewer items.

| n_per_cell | 0.03 | 0.04 | 0.06 |
|---|---|---|---|
| 200.000 | 0.800 | 0.700 | 0.450 |
| 400.000 | 1.000 | 0.900 | 0.700 |
| 800.000 | 1.000 | 1.000 | 0.900 |
| 1200.000 | 1.000 | 1.000 | 0.850 |
| 1600.000 | 1.000 | 1.000 | 1.000 |
| 2000.000 | 1.000 | 1.000 | 1.000 |

Smallest N per cell with power >= 0.8: 3 pts -> 200, 4 pts -> 400, 6 pts -> 800

![](figures/power_curve.png)

## Throughput

| job | gpu | items | items_per_s | t_load | t_spectral_s | t_scoring_s | t_generate_s | t_total | t_calibration | t_eval |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline shard 0 | NVIDIA A100-SXM4-40GB | 21 | 0.25 | 18.30 | 23.73 | 4.26 | 57.12 | 103.59 |  |  |
| intervene layer 14 | NVIDIA A100-SXM4-40GB | 3 |  |  |  |  |  | 46.62 | 38.65 | 3.13 |

Recomputed-attention check (pre/post-softmax validity): max rel. error 5.74e-03 vs the model's own head outputs.
