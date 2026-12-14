# One-prompt walkthrough: 4-hop v4 item `pilot-h4-00000`, meta-llama/Llama-3.1-8B-Instruct

**Question:** Who is the doctor of the manager of the mentor of the teacher of Quin Hask?

**True path:** Quin Hask --teacher--> Juno Sandor --mentor--> Milo Gale --manager--> Silas Ambler --doctor--> Theo Fenwick

![](fig1_question_and_cot.png)

## 1. Direct answer (no reasoning)

Reply: `To find the answer, we need to break down the information`; highest-probability choice: Priya Kerrigan (wrong_branch).

## 2. Prefill

One forward pass over the 690-token CoT prompt (and the 643-token direct prompt). Each layer gives one number per metric for the whole prompt. Same measurement as the earlier notebook. It says nothing about the reasoning tokens.

![](fig2_prefill.png)

## 3. Step-by-step output

- ✓ Step 1: The teacher of Quin Hask is Juno Sandor.
- ✓ Step 2: The mentor of Juno Sandor is Milo Gale.
- ✓ Step 3: The manager of Milo Gale is Silas Ambler.
- ✓ Step 4: The doctor of Silas Ambler is Theo Fenwick.
- ✗ Step 5: The doctor of Theo Fenwick is Viktor Varga. (expected Viktor Varga)
- ✗ Answer: Viktor Varga

84 tokens generated.

Where each generated token looks among the facts (coloured lines = the fact needed at step k; cyan lines = start of each step):

![](fig3_fact_attention.png)

## 4. Live recording vs replay

During generation each new token's attention row and Y row were recorded (live). Afterwards prompt + output was run once (replay). Max relative Y difference over layers: 4.18e-02; max attention-weight difference: 9.28e-02; replay argmax equals the generated token for 100.0% of positions. They are the same computation; the replay only makes full matrices available in one pass.

![](fig4_live_vs_replay.png)

## 5. Spectra per reasoning step

One token is one attention row (rank 1), so spectra need a group of tokens: each `Step k` line. Fixed window = last 12 tokens of each step, so steps of different length are comparable; the full-span version is shown for contrast.

![](fig5_step_spectra_window.png)

![](fig5b_step_spectra_full.png)

![](fig6_sliding_window.png)

## 6. Intervention

Operator fitted at layer 14 on 28 calibration prompts (CoT format, prompt tokens only): r = 1306.

| condition | c | δ_res S (cal) | δ_res R (cal) | τ |
|---|---|---|---|---|
| γ=0.5 | 0.363 | 0.0658 | 0.0658 | 1.0337 |
| γ=2 | 2.386 | 0.0836 | 0.0836 | 1.3342 |

![](fig7_intervention.png)

### B

Direct: `To find the answer, we need to break down the information`

- ✓ Step 1: The teacher of Quin Hask is Juno Sandor.
- ✓ Step 2: The mentor of Juno Sandor is Milo Gale.
- ✓ Step 3: The manager of Milo Gale is Silas Ambler.
- ✓ Step 4: The doctor of Silas Ambler is Theo Fenwick.
- ✗ Step 5: The doctor of Theo Fenwick is Viktor Varga. (expected Viktor Varga)
- ✗ Answer: Viktor Varga

### S0.5

Direct: `To find the answer, we need to break down the information`

- ✓ Step 1: The teacher of Quin Hask is Juno Sandor.
- ✓ Step 2: The mentor of Juno Sandor is Milo Gale.
- ✓ Step 3: The manager of Milo Gale is Silas Ambler.
- ✓ Step 4: The doctor of Silas Ambler is Theo Fenwick.
- ✗ Step 5: The doctor of Theo Fenwick is Viktor Varga. (expected Viktor Varga)
- ✗ Answer: Viktor Varga

### R0.5

Direct: `To find the answer, we need to break down the information`

- ✓ Step 1: The teacher of Quin Hask is Juno Sandor.
- ✓ Step 2: The mentor of Juno Sandor is Milo Gale.
- ✓ Step 3: The manager of Milo Gale is Silas Ambler.
- ✓ Step 4: The doctor of Silas Ambler is Theo Fenwick.
- ✗ Step 5: The doctor of Theo Fenwick is Viktor Varga. (expected Viktor Varga)
- ✗ Answer: Viktor Varga

### S2

Direct: `To find the answer, we need to break down the information`

- ✓ Step 1: The teacher of Quin Hask is Juno Sandor.
- ✓ Step 2: The mentor of Juno Sandor is Milo Gale.
- ✓ Step 3: The manager of Milo Gale is Silas Ambler.
- ✓ Step 4: The doctor of Silas Ambler is Theo Fenwick.
- ✗ Step 5: The doctor of Theo Fenwick is Viktor Varga. (expected Viktor Varga)
- ✗ Answer: Viktor Varga

### R2

Direct: `To find the answer, we need to break down the information`

- ✓ Step 1: The teacher of Quin Hask is Juno Sandor.
- ✓ Step 2: The mentor of Juno Sandor is Milo Gale.
- ✓ Step 3: The manager of Milo Gale is Silas Ambler.
- ✓ Step 4: The doctor of Silas Ambler is Theo Fenwick.
- ✗ Step 5: The doctor of Theo Fenwick is Viktor Varga. (expected Viktor Varga)
- ✗ Answer: Viktor Varga

## Open design questions for the intervention

- The calibration covariance uses prompt tokens only. Generated tokens are applied the same operator but were not in the calibration set; fig 7a shows whether δ_res on generated tokens drifts away from the matched value.
- δ_res is matched on the prompt; with CoT the edit also acts on every reasoning token, so the total perturbation grows with the length of the reasoning.
- An error at step k changes everything after it, so compare S vs R on the first wrong step, not only on the final answer.
