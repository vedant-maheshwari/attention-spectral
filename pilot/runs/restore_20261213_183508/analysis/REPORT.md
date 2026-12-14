# Test 19: restore

New run `restore_20261213_183508`, compared with `crucial_20261213_012815` (B, S2, 8 rotations). Edit at layer 14. Outcome = hops right before the first mistake unless stated. CIs: 95%, questions (stratified by hop) and rotation draws resampled.

## Checks

- B on the check questions: identical text to the old run on 100.0% of 100
- S2 on the check questions: identical text to the old run on 100.0% of 100
- operator S2: c old 2.799744, new 2.799744; size old 0.3072, new 0.3072
- operator R2_d0: tau old 1.469028, new 1.469028; size old 0.3072, new 0.3072

## Results

Reference (old run, n=400): normal 0.633, S2 0.581, mean of 8 rotations 0.625. Wrong relation at a step >= 2: normal 0.075, S2 0.188, rotations 0.087.

| condition | n | size (gen) | hops right | wrong relation (step >= 2) | damage D = c - R2 | gain = c - S2 | share of S2 damage left |
|---|---|---|---|---|---|---|---|
| S2 | 400 | 0.3063 | 0.581 | 0.188 (+10.0 vs R2) | -4.4  [-6.9, -1.9] | - | - |
| S2_keepquiet | 400 | 0.1874 | 0.610 | 0.128 (+4.0 vs R2) | -1.5  [-4.0, +1.0] | +2.9  [+0.5, +5.3] | 0.34  [-0.30, 0.87] |
| S2_r15 | 400 | 0.3066 | 0.603 | 0.110 (+2.2 vs R2) | -2.1  [-4.5, +0.4] | +2.2  [-0.8, +5.4] | 0.49  [-0.10, 1.26] |
| S2_r16 | 400 | 0.3067 | 0.609 | 0.110 (+2.2 vs R2) | -1.6  [-4.0, +0.7] | +2.8  [+0.5, +5.0] | 0.37  [-0.28, 0.86] |
| S2_r18 | 400 | 0.3068 | 0.583 | 0.145 (+5.8 vs R2) | -4.2  [-6.8, -1.5] | +0.2  [-2.0, +2.5] | 0.95  [0.48, 1.76] |
| S2_r22 | 400 | 0.3068 | 0.598 | 0.170 (+8.2 vs R2) | -2.6  [-5.2, -0.0] | +1.8  [+0.6, +3.1] | 0.60  [0.08, 0.88] |
| R2_d0_r16 | 400 | 0.3068 | 0.615 | 0.120 (+3.2 vs R2) | -1.0  [-3.3, +1.2] | +3.4  [+0.7, +6.2] | 0.22  [-0.39, 0.80] |
| S2_genonly | 400 | 0.3068 | 0.578 | 0.163 (+7.5 vs R2) | -4.7  [-7.2, -2.1] | -0.3  [-2.4, +1.8] | 1.07  [0.64, 2.04] |
| S2_promptonly | 400 | 0.0000 | 0.634 | 0.068 (-2.0 vs R2) | +0.9  [-1.4, +3.2] | +5.3  [+3.0, +7.5] | -0.21  [-1.36, 0.24] |
| S2_noplan | 400 | 0.2639 | 0.576 | 0.177 (+9.0 vs R2) | -4.8  [-7.6, -2.2] | -0.4  [-1.8, +0.8] | 1.10  [0.83, 1.67] |

## 19b: delayed restore (when is the damage locked in?)

- restore at layer 15: **LOCKED IN**  (gain +2.2  [-0.8, +5.4], damage left -2.1  [-4.5, +0.4])
- restore at layer 16: **REVERSIBLE**  (gain +2.8  [+0.5, +5.0], damage left -1.6  [-4.0, +0.7])
- restore at layer 18: **LOCKED IN**  (gain +0.2  [-2.0, +2.5], damage left -4.2  [-6.8, -1.5])
- restore at layer 22: **PARTLY**  (gain +1.8  [+0.6, +3.1], damage left -2.6  [-5.2, -0.0])
- **Point of no return:** layer 15
- control: restoring a rotation at layer 16 changes it by -1.2 [-3.5, +1.0] (R2_d0_r16 - R2_d0)

## 19a: put the quiet directions back

- **CUT CAUSES IT** (gain +2.9  [+0.5, +5.3], damage left -1.5  [-4.0, +1.0]; this edit is smaller than S2: size 0.1874)

## 19c: where does the damage come from?

- edit only while the answer is written: share of S2 damage left 1.07 [0.64, 2.04]; damage -4.7  [-7.2, -2.1]
- edit only while the prompt is read: share of S2 damage left -0.21 [-1.36, 0.24]; damage +0.9  [-1.4, +3.2]
- edit everywhere except the Relations (plan) line: share of S2 damage left 1.10 [0.83, 1.67]; damage -4.8  [-7.6, -2.2]
- noplan verdict: **NOT ONLY THE PLAN**
