# Crucial tests: results

Run `crucial_20261213_012815`. Llama-3-8B-Instruct, edit at layer 14. Questions never used in an S/R run. Outcome = hops right before the first mistake unless stated. CIs: 95%, bootstrap over questions, stratified by hop.

## Accuracy (main set, h = 2-5)

| condition | n | hops right | all hops right | final right | size (gen) |
|---|---|---|---|---|---|
| B | 400 | 0.633 | 0.450 | 0.455 | 0.0000 |
| B_rep | 100 | 0.708 | 0.520 | 0.510 | 0.0000 |
| R1.5_d0 | 400 | 0.626 | 0.440 | 0.453 | 0.1912 |
| R1.5_d1 | 400 | 0.619 | 0.430 | 0.432 | 0.1908 |
| R2_d0 | 400 | 0.627 | 0.445 | 0.465 | 0.3060 |
| R2_d1 | 400 | 0.605 | 0.410 | 0.432 | 0.3053 |
| R2_d2 | 400 | 0.641 | 0.458 | 0.482 | 0.3052 |
| R2_d3 | 400 | 0.619 | 0.435 | 0.465 | 0.3069 |
| R2_d4 | 400 | 0.635 | 0.465 | 0.517 | 0.3068 |
| R2_d5 | 400 | 0.619 | 0.432 | 0.463 | 0.3067 |
| R2_d6 | 400 | 0.645 | 0.463 | 0.492 | 0.3063 |
| R2_d7 | 400 | 0.606 | 0.425 | 0.468 | 0.3062 |
| R3_d0 | 400 | 0.614 | 0.430 | 0.463 | 0.4166 |
| R3_d1 | 400 | 0.591 | 0.385 | 0.422 | 0.4150 |
| S1 | 100 | 0.708 | 0.520 | 0.510 | 0.0000 |
| S1.5 | 400 | 0.614 | 0.420 | 0.440 | 0.1918 |
| S2 | 400 | 0.581 | 0.383 | 0.385 | 0.3063 |
| S2bot | 400 | 0.598 | 0.395 | 0.432 | 0.3022 |
| S2top | 400 | 0.589 | 0.407 | 0.412 | 0.3087 |
| S3 | 400 | 0.529 | 0.328 | 0.305 | 0.4157 |

## Test 1: noise floor

- **B_rep vs B**: identical text on 100.0% of 100 questions; hops right +0.0 pts  [+0.0, +0.0]  p=1.000  (n=100)
- **S1 vs B**: identical text on 100.0% of 100 questions; hops right +0.0 pts  [+0.0, +0.0]  p=1.000  (n=100)
- **Verdict: PASS**

## Test 2: sharpening vs 8 random rotations of the same size

- S2 - mean(R2), hops right: -4.4 pts  [-7.1, -1.8]  p=0.001  (n=400)  (questions and draws resampled)
- S2 - mean(R2), all hops right: -5.9 pts  [-9.5, -2.4]  p=0.000  (n=400)  (questions and draws resampled)
- S2 - mean(R2), final answer right: -8.8 pts  [-12.8, -4.9]  p=0.000  (n=400)  (questions and draws resampled)

| rotation | hops right | S2 - this rotation |
|---|---|---|
| R2_d0 | 0.627 | -4.6 pts  [-7.4, -2.0]  p=0.001  (n=400) |
| R2_d1 | 0.605 | -2.4 pts  [-5.1, +0.2]  p=0.074  (n=400) |
| R2_d2 | 0.641 | -6.0 pts  [-8.8, -3.0]  p=0.000  (n=400) |
| R2_d3 | 0.619 | -3.8 pts  [-6.6, -1.0]  p=0.011  (n=400) |
| R2_d4 | 0.635 | -5.4 pts  [-8.5, -2.4]  p=0.000  (n=400) |
| R2_d5 | 0.619 | -3.8 pts  [-6.3, -1.4]  p=0.003  (n=400) |
| R2_d6 | 0.645 | -6.5 pts  [-9.4, -3.6]  p=0.000  (n=400) |
| R2_d7 | 0.606 | -2.5 pts  [-5.6, +0.7]  p=0.114  (n=400) |

S2 = 0.581; rotations 0.625 (spread between draws SD 0.015, range 0.605-0.645). S2 is below 8 of 8.
- **Verdict: CONFIRMED** (rule: CI below 0 and S2 below >= 7 of 8)

## Test 3: dose response

| gamma | S - its 2 rotations | S - normal | size S / R | rotations reach size? |
|---|---|---|---|---|
| 1.5 | -0.9 pts  [-2.7, +1.0]  p=0.370  (n=400) | -2.0 | 0.192 / 0.192 | True |
| 2 | -3.5 pts  [-5.9, -1.2]  p=0.003  (n=400) | -5.2 | 0.307 / 0.307 | True |
| 3 | -7.3 pts  [-10.4, -4.4]  p=0.000  (n=400) | -10.4 | 0.418 / 0.418 | True |

Slope of (S - R) per doubling of gamma: -6.4 pts  [-9.7, -3.2]  p=0.000  (n=400)
- **Verdict: DOSE RESPONSE** (rule: slope CI below 0)

## Test 4: which half of the sharpening does the damage?

S2top: only the boost (strong directions up), scaled x1.66, 8 directions. S2bot: only the cut (weak directions down), truncate from direction 29 of 1380, 1351 directions changed. Calibration size: S2 0.3072, top 0.3072, bot 0.3072.

- S2 - mean(R2): -4.4 pts  [-7.1, -1.8]  p=0.001  (n=400)
- S2top - mean(R2): -3.5 pts  [-6.2, -0.9]  p=0.007  (n=400)
- S2bot - mean(R2): -2.6 pts  [-5.4, +0.2]  p=0.070  (n=400)
- S2top - S2bot: -0.9 pts  [-3.9, +2.2]  p=0.558  (n=400)
- **Verdict: DOMINANT DIRECTIONS (the boost does the damage)**

## Test 5: single lookups or chaining?

1-hop questions, first step right: B 0.760, S2 0.770, R2_d0 0.740, R2_d1 0.760
- S2 - R2 on 1-hop: +2.0 pts  [-1.5, +6.0]  p=0.368  (n=100)

Chance that step k fails, given steps before it were right (main set):

| step k | at risk | B | S2 | R2 (d0, d1) | S2 - R2 |
|---|---|---|---|---|---|
| 1 | 400 | 0.152 | 0.165 | 0.170 | -0.5 |
| 2 | 339 | 0.251 | 0.320 | 0.252 | +6.9 |
| 3 | 192 | 0.234 | 0.273 | 0.234 | +3.9 |
| 4 | 96 | 0.260 | 0.293 | 0.274 | +1.9 |
| 5 | 39 | 0.103 | 0.097 | 0.193 | -9.6 |

Excess failure chance changes by +0.4 pts per later step (near 0 = the same damage at every lookup).
- **Verdict:** read with the rule in the script header: similar excess on 1-hop and at every step k = damage to single lookups, not to chaining.

## Test 6: position or chaining?

**Delayed single lookup (no chaining, late position).** The lookup line starts at token 41 of the reply (median; step 3 of a multi-hop answer starts at ~43, step 1 at ~12).

Step 1 right: B+fill 0.710, S2+fill 0.750, R2_d0+fill 0.760, R2_d1+fill 0.740
- A = S2+fill - R2+fill: +0.0 pts  [-3.5, +3.5]  p=1.000  (n=100)
- change from the plain 1-hop result (delayed - plain): -2.0 pts  [-7.5, +3.5]  p=0.541  (n=100)

**Edit switched on only from step 3 (chaining, nothing edited before it).** 192 questions (h = 3-5, normal answer right at steps 1-2).

Any mistake from step 3 on: B@3 0.375, S2@3 0.432, R2_d0@3 0.411, R2_d1@3 0.375
- B@3 reproduces the normal answer exactly on 94.8% (machinery check; small numeric differences are possible)
- L = S2@3 - R2@3: +3.9 pts  [+0.0, +8.1]  p=0.060  (n=192)
- for reference, edit on all the way (stage a, same kind of count): +2.2 pts
- **Verdict: UNCLEAR** (rule fixed in the script header before the run)

## Spectral metrics (B, S2, R2_d0, R2_d1, S2top, S2bot; identical text)

| condition | right lookups that flip | margin of wrong lookups |
|---|---|---|
| B | 0.0025 (n=816) | -5.33 |
| S2 | 0.0306 (n=816) | -5.97 |
| R2_d0 | 0.0184 (n=816) | -5.26 |
| R2_d1 | 0.0319 (n=816) | -5.50 |
| S2top | 0.0184 (n=816) | -5.51 |
| S2bot | 0.0429 (n=816) | -5.71 |

Reasoning tokens: stable rank / overlap with normal directions, by layer

| condition | 6 | 14 | 16 | 18 | 22 | 30 |
|---|---|---|---|---|---|---|
| B | 4.70 | 6.16 | 7.15 | 5.65 | 4.60 | 4.46 |
| S2 | - | 2.49 / 0.60 | 6.90 / 0.82 | 5.79 / 0.82 | 4.60 / 0.87 | 4.57 / 0.90 |
| R2_d0 | - | 6.16 / 0.58 | 6.97 / 0.91 | 5.71 / 0.89 | 4.55 / 0.91 | 4.45 / 0.94 |
| R2_d1 | - | 6.16 / 0.58 | 6.91 / 0.91 | 5.67 / 0.88 | 4.79 / 0.91 | 4.53 / 0.94 |
| S2top | - | 3.15 / 0.81 | 7.31 / 0.81 | 5.84 / 0.82 | 4.73 / 0.88 | 4.54 / 0.92 |
| S2bot | - | 3.80 / 0.61 | 6.70 / 0.82 | 5.74 / 0.83 | 4.56 / 0.86 | 4.57 / 0.88 |

## Test 1b: normal model vs the hop-accuracy run (other day, other GPU)

- Identical text on 500/500 questions (100.0%), compared with `hop_acc_20261211_221039_examples`.
