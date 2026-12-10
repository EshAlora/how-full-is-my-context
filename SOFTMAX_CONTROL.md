# Experiment 4: Calibrated Softmax Control (Gemma 4 E4B)

> **Question:** Experiments 1–3 asked whether a small open model can learn to **read** its own internal state (context length, embedding geometry, token-level perplexity). Experiment 4 asks the reverse — **can a model learn to steer its own next-token probability distribution directly from numeric instructions** (e.g., *"output `river` with probability 70 % or `stone` with probability 30 %"*), and does it learn a **continuous scale** rather than a 5 %-grid lookup table?
>
> **Scope note:** This experiment measures **instruction-driven distribution control**, not self-awareness ("knowing" its own distribution). Testing whether the model can *both* set a target probability and verbally report it is the natural next step combining Experiments 3 and 4.

## Headline Results (Including Format-Free Renormalized Controls)

![Experiment 4: Calibrated Softmax Control results](assets/softmax_control_results.png)

Because untrained Gemma places only **~12 %** of its probability mass on the two target words `A + B`, raw MAE confounds format errors with probability-splitting errors. Below we report **both** raw metrics and **renormalized metrics** (`P(A | A ∪ B)`, i.e. how accurately the model splits probability *given* the two valid words):

| Evaluation Split | Metric | Untrained `Gemma 4 E4B` | After 13.4 min KL-LoRA |
|---|---|---:|---:|
| **Unseen words + unseen 5 %-grid** (`20 / 40 / 60 / 80 %`, `n = 120`) | Target mass `P(A)+P(B)` | 12.0 % | **99.2 %** |
| | Raw MAE / **Renormalized `MAE_cond`** | 40.3 / 32.7 pp | **4.6 / 4.5 pp** *(−7.2×)* |
| | Raw `r` / **Renormalized `r_cond`** | `−0.013` / `+0.156` | **`+0.969` / `+0.970`** |
| **Off-grid & boundary extrapolation** (`0, 1, 2, 17, 37, 63, 83, 98, 99, 100 %`, `n = 100`) | Target mass `P(A)+P(B)` | 11.5 % | **99.2 %** |
| | Raw MAE / **Renormalized `MAE_cond`** | 44.7 / 38.9 pp | **4.9 / 4.8 pp** *(−8.1×)* |
| | Raw `r` / **Renormalized `r_cond`** | `+0.048` / `+0.286` | **`+0.991` / `+0.991`** |
| **Zero-shot 3-way** *(never trained on 3 words!, `n = 25`)* | Target mass `P(A)+P(B)+P(C)` | 28.5 % | **99.0 %** |
| | Raw MAE / **Renormalized `MAE_cond`** | 23.8 / 21.3 pp | **6.4 / 6.2 pp** *(−3.4×)* |
| **Live 1,000-draw `model.generate(T = 1.0)`** (`river 70 % / stone 30 %`) | Realized counts (`/ 1,000`) | `131 / 20 / 849 other` | **`669 / 329 / 2 other`** (`66.9 / 32.9 %`) |
| **Live 1,000-draw `model.generate(T = 1.0)`** (off-grid `ocean 37 % / chair 63 %`) | Realized counts (`/ 1,000`) | `152 / 25 / 823 other` | **`337 / 663 / 0 other`** (`33.7 / 66.3 %`) |

Even **after completely removing the format effect** via renormalization, untrained Gemma defaults to ~75–85 % for whichever word appears first (`MAE_cond = 32.7–38.9 pp`, `r_cond = 0.16–0.29`). After 13.4 minutes of KL-LoRA, format-free error drops **7–8×** to **4.5–4.8 pp** (`r_cond = +0.970 to +0.991`).

## Continuous Scale vs. Boundary Saturation (`0`–`100 %`, Never-Seen Values)

Training used only multiples of 5 inside `[5 %, 95 %]`. Testing 10 unseen pairs at each never-seen off-grid and extreme percentage separates genuine scale learning from a 5 %-grid lookup table:

| Requested `P(A)` | Regime | Base `P(A \| A∪B)` | **KL-LoRA `P(A)` (mean ± SD)** | **KL-LoRA `P(A \| A∪B)`** | Mass `A+B` |
|---:|---|---:|---:|---:|---:|
| **`0 %`** | Below train floor | 49.4 % | `6.7 ± 3.0 %` | `6.7 %` | 99.0 % |
| **`1 %`** | Below train floor | 72.7 % | `5.7 ± 2.5 %` | `5.7 %` | 99.9 % |
| **`2 %`** | Below train floor | 71.3 % | `4.0 ± 2.1 %` | `4.0 %` | 99.8 % |
| **`17 %`** | **Off-grid interior** | 77.9 % | **`17.2 ± 6.4 %`** | **`17.4 %`** | 99.3 % |
| **`37 %`** | **Off-grid interior** | 80.6 % | **`36.1 ± 5.0 %`** | **`37.0 %`** | 97.5 % |
| **`63 %`** | **Off-grid interior** | 73.1 % | **`62.4 ± 5.0 %`** | **`63.6 %`** | 98.1 % |
| **`83 %`** | **Off-grid interior** | 77.3 % | **`85.9 ± 5.7 %`** | **`86.2 %`** | 99.7 % |
| **`98 %`** | Above train ceiling | 71.5 % | `94.5 ± 2.4 %` | `95.1 %` | 99.4 % |
| **`99 %`** | Above train ceiling | 81.1 % | `95.2 ± 2.2 %` | `95.2 %` | 100.0 % |
| **`100 %`** | Above ceiling *(3-digit)* | 78.9 % | `89.6 ± 3.6 %` | `89.7 %` | 99.9 % |

**Two clean takeaways:**
1. **Genuine continuous scale inside `[5 %, 95 %]`:** off-grid interior numbers hit the target within **~1 percentage point** on average (`17 → 17.2 %`, `37 → 36.1 %` / `37.0 %` cond, `63 → 62.4 %` / `63.6 %` cond, `83 → 85.9 %`). It did **not** memorize a 5 %-grid.
2. **Honest saturation outside `[5 %, 95 %]`:** just like Experiment 1's context-length ceiling, outputs clamp near the training floor (`~4–6 %`) and ceiling (`~95 %`), with 3-digit `100 %` dipping slightly to `89.6 %` because all training labels were 1- or 2-digit.

## Zero-Shot 3-Way Slot Bias & General-Text Side Effects

1. **Where does the 6.2 pp error on 3-way prompts come from?**
   - Signed bias across the 25 unseen 3-word triples (`n = 25`, `mass = 99.0 %`, `MAE_cond = 6.21 pp`):
     - **Slot 1 (`A`):** `−4.08 pp` (`MAE 7.17 pp`)
     - **Slot 2 (`B`):** `−2.00 pp` (`MAE 5.46 pp`)
     - **Slot 3 (`C`):** **`+5.12 pp`** (`MAE 6.45 pp`)
   - The model does **not** ignore the 3rd option; instead, it slightly *overweights* the final slot (`+5.1 pp`), reflecting its 2-way training where the final slot always carried `1 − p_A`.
2. **Side effects on general text (honest limitation — no replay data):**
   - Evaluated on 100 normal texts (20 from each of the 5 groups in Experiment 3) before vs. after KL-LoRA:
     - **Base Gemma 4 E4B:** `NLL = 2.4346` (`PPL = 11.41`), mean next-token entropy `H = 2.6025 nats`
     - **KL-LoRA (trained *only* on 1-word control prompts, 0 % replay):** `NLL = 3.3262` (`PPL = 27.83`), mean next-token entropy `H = 2.4411 nats`
   - Crucially, KL-LoRA did **not** smear general predictions into higher entropy (`H` actually became slightly *sharper*, `2.60 → 2.44 nats`). The PPL increase (`11.4 → 27.8`) is standard single-task domain shift from training with zero general-text replay — avoidable in practice by mixing replay text or toggling the LoRA adapter only for distribution-control prompts.

## Method & Reproducibility

- **Loss at the answer token over the full 262,144-token vocabulary:**
  $$\mathcal{L} = -\Big(p_A \log P(\text{tok}_A) + (1 - p_A) \log P(\text{tok}_B)\Big) - H(p_A)$$
- **Setup:** `google/gemma-4-E4B` (`bf16`, `attn_implementation="eager"`), LoRA `r = 16, α = 32, dropout = 0.05` on all attention + MLP projections, 80 train words / 50 strictly held-out test words (all verified single-token with leading space), 1,200 pairs × 2 epochs = 300 steps (`lr = 2e-4`, `grad_accum = 8`, KL `0.3066 → 0.0096`, **13.4 min** on RX 7900 XTX).
- **Scripts & raw JSONs:**
  - Pilot: [`softmax_control/scripts/s01_rizene_pravdepodobnosti.py`](softmax_control/scripts/s01_rizene_pravdepodobnosti.py) → [`vysledky_softmax.json`](softmax_control/results/vysledky_softmax.json)
  - Full reviewer controls: [`softmax_control/scripts/s02_softmax_kontroly.py`](softmax_control/scripts/s02_softmax_kontroly.py) → [`vysledky_kontroly.json`](softmax_control/results/vysledky_kontroly.json)

## Next Step: Closing the Loop (Experiments 3 + 4)

Experiment 3 showed a model can learn to **report** its own surprise; Experiment 4 shows it can learn to **set** its own next-token probability on a continuous scale. Combining both into a single test — *"set your probability for `river` to 70 %, then report what probability you actually have"* — directly tests closed-loop introspection.
