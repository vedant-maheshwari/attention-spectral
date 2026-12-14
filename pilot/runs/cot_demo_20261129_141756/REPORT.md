# One-prompt walkthrough: 4-hop v4 item `pilot-h4-00000`, meta-llama/Meta-Llama-3-8B-Instruct

**Question:** Who is the doctor of the manager of the mentor of the teacher of Quin Hask?

**True path:** Quin Hask --teacher--> Juno Sandor --mentor--> Milo Gale --manager--> Silas Ambler --doctor--> Theo Fenwick

![](fig1_question_and_cot.png)

## 1. Direct answer (no reasoning)

Reply: `What a long chain of relationships!

Let's break it down`; highest-probability choice: Igor Pryor (random).

## 2. Prefill

One forward pass over the 665-token CoT prompt (and the 618-token direct prompt). Each layer gives one number per metric for the whole prompt. Same measurement as the earlier notebook. It says nothing about the reasoning tokens.

![](fig2_prefill.png)

## 3. Step-by-step output

- ✓ Step 1: The teacher of Quin Hask is Juno Sandor.
- ✓ Step 2: The mentor of Juno Sandor is Milo Gale.
- ✓ Step 3: The manager of Milo Gale is Silas Ambler.
- ✗ Step 4: The mentor of Silas Ambler is Dorian Kemp. (expected Theo Fenwick)
- ✗ Step 5: The manager of Dorian Kemp is Bram Ashby. (extra step: the question has only 4 relations)
- ✗ Step 6: The doctor of Bram Ashby is Priya Kerrigan. (extra step: the question has only 4 relations)
- ✗ Step 7: The doctor of Priya Kerrigan is Elsa Ingram. (extra step: the question has only 4 relations)
- ✗ Answer: Elsa Ingram

122 tokens generated.

Where each generated token looks among the facts (coloured lines = the fact needed at step k; cyan lines = start of each step):

![](fig3_fact_attention.png)

## 4. Live recording vs replay

During generation each new token's attention row and Y row were recorded (live). Afterwards prompt + output was run once (replay). Max relative Y difference over layers: 5.03e-02; max attention-weight difference: 8.59e-02; replay argmax equals the generated token for 99.2% of positions. They are the same computation; the replay only makes full matrices available in one pass.

![](fig4_live_vs_replay.png)

## 5. Spectra per reasoning step

One token is one attention row (rank 1), so spectra need a group of tokens: each `Step k` line. Fixed window = last 12 tokens of each step, so steps of different length are comparable; the full-span version is shown for contrast.

![](fig5_step_spectra_window.png)

![](fig5b_step_spectra_full.png)

![](fig6_sliding_window.png)

## 6. Intervention

Operator fitted at layer 14 on 28 calibration prompts plus the model's own greedy CoT for each (22486 token rows, 3933 of them generated); position 0 (sink) excluded and never edited; r = 1339. δ_res = per-token ||Δy|| / ||h + y||, averaged over tokens; R's τ is matched to S on the **gen** tokens.

Calibration set:

| γ | c | τ | S prompt | R prompt | S generated | R generated |
|---|---|---|---|---|---|---|
| 0.5 | 0.335 | 1.0692 | 0.1588 | 0.1671 | 0.2313 | 0.2313 |
| 2 | 2.766 | 1.4466 | 0.1979 | 0.2215 | 0.3067 | 0.3067 |

On this test item (held out from calibration):

| condition | δ_res prompt | δ_res generated |
|---|---|---|
| S0.5 | 0.1627 | 0.2399 |
| R0.5 | 0.1681 | 0.2320 |
| S2 | 0.1997 | 0.3093 |
| R2 | 0.2229 | 0.3038 |

![](fig7_intervention.png)

### B

Direct: `What a long chain of relationships!

Let's break it down`

- ✓ Step 1: The teacher of Quin Hask is Juno Sandor.
- ✓ Step 2: The mentor of Juno Sandor is Milo Gale.
- ✓ Step 3: The manager of Milo Gale is Silas Ambler.
- ✗ Step 4: The mentor of Silas Ambler is Dorian Kemp. (expected Theo Fenwick)
- ✗ Step 5: The manager of Dorian Kemp is Bram Ashby. (extra step: the question has only 4 relations)
- ✗ Step 6: The doctor of Bram Ashby is Priya Kerrigan. (extra step: the question has only 4 relations)
- ✗ Step 7: The doctor of Priya Kerrigan is Elsa Ingram. (extra step: the question has only 4 relations)
- ✗ Answer: Elsa Ingram

### S0.5

Direct: `What a long chain of relationships!

Let's break it down`

- ✓ Step 1: The teacher of Quin Hask is Juno Sandor.
- ✓ Step 2: The mentor of Juno Sandor is Milo Gale.
- ✓ Step 3: The manager of Milo Gale is Silas Ambler.
- ✗ Step 4: The mentor of Silas Ambler is Dorian Kemp. (expected Theo Fenwick)
- ✗ Step 5: The doctor of Dorian Kemp is Zora Birk. (extra step: the question has only 4 relations)
- ✗ Step 6: The manager of Zora Birk is Gustav Orme. (extra step: the question has only 4 relations)
- ✗ Step 7: The doctor of Gustav Orme is Priya Kerrigan. (extra step: the question has only 4 relations)
- ✗ Step 8: The doctor of Priya Kerrigan is Elsa Ingram. (extra step: the question has only 4 relations)
- ✗ Answer: Elsa Ingram

### R0.5

Direct: `What a long chain of relationships!

Let's break it down`

- ✓ Step 1: The teacher of Quin Hask is Juno Sandor.
- ✓ Step 2: The mentor of Juno Sandor is Milo Gale.
- ✗ Step 3: The mentor of Milo Gale is Umar Jarvik. (expected Silas Ambler)
- ✗ Step 4: The manager of Umar Jarvik is Nora Rask. (expected Theo Fenwick)
- ✗ Step 5: The doctor of Nora Rask is Otto Rourke. (extra step: the question has only 4 relations)
- ✗ Step 6: The doctor of Otto Rourke is Agnes Mordaunt. (extra step: the question has only 4 relations)
- ✗ Answer: Agnes Mordaunt

### S2

Direct: `A long chain of relationships!

Let's break it down:`

- ✓ Step 1: The teacher of Quin Hask is Juno Sandor.
- ✓ Step 2: The mentor of Juno Sandor is Milo Gale.
- ✗ Step 3: The mentor of Milo Gale is Umar Jarvik. (expected Silas Ambler)
- ✗ Step 4: The manager of Umar Jarvik is Nora Rask. (expected Theo Fenwick)
- ✗ Step 5: The doctor of Nora Rask is Otto Rourke. (extra step: the question has only 4 relations)
- ✗ Step 6: The doctor of Otto Rourke is Orla Quist. (extra step: the question has only 4 relations)
- ✗ Step 7: Answer: Orla Quist (extra step: the question has only 4 relations)
- ✗ Answer: Orla Quist

### R2

Direct: `What a long chain of relationships!

Let's break it down`

- ✓ Step 1: The teacher of Quin Hask is Juno Sandor.
- ✓ Step 2: The mentor of Juno Sandor is Milo Gale.
- ✗ Step 3: At work, Nora Rask reports directly to Otto Rourke. (expected Silas Ambler)
- ✗ Step 4: Nora Rask is the mentor of Umar Jarvik. (expected Theo Fenwick)
- ✗ Step 5: Umar Jarvik sees Calla Crane for dental care. (extra step: the question has only 4 relations)
- ✗ Step 6: The dentist of Umar Jarvik is Calla Crane. (extra step: the question has only 4 relations)
- ✗ Step 7: The doctor of Calla Crane is Zane Ostrand. (extra step: the question has only 4 relations)
- ✗ Answer: Zane Ostrand

## Open design questions for the intervention

- δ_res is matched per token on generated tokens; S and R can still differ on the prompt tokens (see the calibration table). Matching on all tokens is `--match-on all`.
- With CoT the edit acts on every reasoning token, so the total perturbation grows with the length of the reasoning.
- An error at step k changes everything after it, so compare S vs R on the first wrong step, not only on the final answer.
