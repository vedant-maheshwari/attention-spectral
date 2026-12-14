# Project Discussion Summary: Spectral Shape as a Load-Bearing Variable in Multi-Hop Reasoning

This document summarizes the comprehensive discussion regarding the research proposal on spectral shape in Large Language Models (LLMs) and its effect on multi-hop reasoning.

## 1. Project Overview & Core Aims
The project investigates a phenomenon in LLMs known as **"rank collapse"** or **"spectral collapse."** As information passes through successive transformer layers, token representations tend to become highly concentrated in a small number of directions. 

The core debate this project addresses is whether this spectral concentration *inherently harms* the model's ability to perform complex, multi-hop reasoning, or if reasoning failures are caused by correlated factors (like attention sinks, massive activations, or generic perturbation).

### The Proposed Intervention
To isolate the causal effect of "spectral shape," the researchers plan a controlled, inference-time study:
1. **Manipulate the Spectrum:** At a specific layer, they compute the Singular Value Decomposition (SVD) of the attention output and use a parameter ($\gamma$) to either sharpen the spectrum ($\gamma > 1$) or flatten it ($\gamma < 1$).
2. **Control the Energy:** Crucially, they rescale the modified representation to preserve the Frobenius norm, ensuring the *total activation energy* remains constant.
3. **Compare Against Controls:** The intervention is compared against isotropic noise, direction scrambling, and attention-sink ablations to ensure the effect is uniquely tied to the spectral shape.

---

## 2. Measuring Failure and Spectral Shape
During the discussion, key questions arose regarding how we establish a baseline of reasoning failure and how we measure the "shape" of the spectrum.

### The Validity Gate
Before applying the intervention, the unmodified model (Qwen2.5-1.5B-Instruct) must pass a **Validity Gate**. It must achieve >60% accuracy on deep reasoning tasks (6–7 hops) but must also show a clear **decreasing accuracy as hop count increases**. The primary hypothesis is that sharpening the spectrum ($\gamma > 1$) will cause an additional accuracy drop that is disproportionately severe for deeper multi-hop problems.

### Measuring Spectral Shape: The Stable Rank
Spectral shape is observed via the singular values ($\sigma$) of the mean-centered attention output. The specific metric used to quantify this is the **Stable Rank**:

$$ \text{sr} = \frac{\sum_i \sigma_i^2}{\sigma_1^2} $$

*   **Lower Stable Rank:** Indicates high concentration (a sharp spectrum) where most energy is trapped in the leading direction.
*   **Higher Stable Rank:** Indicates a distributed, flatter spectrum.

---

## 3. The Edge Case: What if the model doesn't struggle?
A theoretical scenario was discussed: *What happens if the model gets 100% accuracy on all hops (1 through 7) and never struggles?*

*   **The Proposal's Rule:** If the model does not show decreasing accuracy, it triggers a failure of the Validity Gate.
*   **The Fallback Plan:** The pre-committed fallback is a short LoRA fine-tuning stage on easier problems (up to 4 hops) to ensure the model understands the task format, followed by testing on deep hops as a length-generalization test.
*   **The Scientific Reality:** If a model is simply "too smart" to fail at 7 hops, researchers in practice would increase the difficulty (e.g., to 15 or 20 hops) until natural degradation is observed, allowing the intervention's effect to be measured accurately.

---

## 4. Analyzing the Data: Prompts and The Graph
We analyzed two provided datasets: a list of 50 prompts (`50_multihop_prompts.txt`) and a graph of stable rank progression (`02_stable_rank_by_layer.png`).

### The Prompts
The prompts are strictly structured to isolate multi-hop logic:
*   **1-hop:** Direct recall (*Where did Maya put the remote?*)
*   **2-hop:** One logical step (*Key opens Cabinet. Maya has Key. What can she open?*)
*   **3-hop & 4-hop:** Long chains of logic requiring multiple stored variables.

### The Graph's Surprising Revelation
The graph plotted the Average Stable Rank against the Layer Index for 1-hop, 2-hop, 3-hop, and 4-hop prompts. The striking observation was that **all four lines were practically identical and overlapping.**

*   **Layer-Dependence:** The stable rank fluctuates wildly (from ~9 down to ~1.5) depending entirely on the *layer depth*.
*   **Task-Independence:** The reasoning complexity (number of hops) does NOT naturally alter the stable rank progression. The network applies the exact same structural rhythm (collapses and expansions) whether solving a 4-hop logic puzzle or repeating a single fact.

---

## 5. The "Missing Pattern" Mystery
A highly intuitive assumption was made during the discussion: *A 4-hop reasoning task has to keep track of more variables, so it should naturally require a wider representation space (higher stable rank) than a 1-hop task. There should be a distinguishable pattern.*

The fact that the graph **defies this logical expectation** is exactly what makes the research proposal necessary and brilliant:
*   Because the model's representations collapse at specific layers regardless of task difficulty, one cannot simply observe natural behavior to conclude that "spectral collapse causes reasoning failure." The model collapses even when it succeeds at easy tasks.
*   This lack of a natural correlation forces the researchers to use an **active intervention**. By artificially forcing the spectrum to be sharper or flatter using the $\gamma$ parameter, they can test if the deep 4-hop chains suddenly break while the 1-hop chains survive. 

The natural rigidity of the Transformer architecture is the exact scientific mystery that this controlled experiment is designed to unpack.
