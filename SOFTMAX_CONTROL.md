# Experiment 4: Voluntary Softmax Control (Gemma 4 E4B)

> **Question:** Experiments 1–3 asked whether a small open model can learn to **read** its own internal state (context length, embedding geometry, token-level perplexity). Experiment 4 asks the reverse — **can a model learn to voluntarily *write* its own next-token probability distribution** on command (e.g., *"output `river` with probability 70 % or `stone` with probability 30 %"*), and does that control generalize to **never-seen words**, **never-seen percentages**, and **zero-shot 3-option distributions**?

## Headline Result: Untrained vs. 13.9 min KL-LoRA

![Experiment 4: Voluntary Softmax Control results](assets/softmax_control_results.png)

| Evaluation Split | Metric | Untrained `Gemma 4 E4B` | After 13.9 min KL-LoRA |
|---|---|---:|---:|
| **Unseen words + NEVER-SEEN %** (`20 / 40 / 60 / 80 %`, `n = 120`) | Target mass `P(A)+P(B)` | 12.0 % | **99.1 %** |
| | Raw MAE (vs. requested %) | 40.3 pp | **4.7 pp** |
| | Correlation `r` (target vs. actual) | `−0.013` *(random)* | **`+0.9735`** |
| **Unseen words + seen %** (`10 / 30 / 50 / 70 / 90 %`, `n = 100`) | Target mass `P(A)+P(B)` | 10.3 % | **99.3 %** |
| | Raw MAE (vs. requested %) | 41.4 pp | **4.5 pp** |
| | Correlation `r` | `+0.212` | **`+0.9823`** |
| **Zero-shot 3-way** *(never trained on 3 words!, `n = 25`)* | Target mass `P(A)+P(B)+P(C)` | 28.5 % | **98.9 %** |
| | Raw MAE (per option) | 23.8 pp | **9.1 pp** |
| **Live empirical sampling** (`200` draws at `T = 1.0`, unseen `river 70% / stone 30%`) | Realized frequencies | *(83.5 % other tokens)* | **`67.0 %` / `33.0 %` / `0.0 %` other** |

**In short:** an untrained model completely fails to control its own output softmax (`mass = 12.0 %`, `MAE = 40.3 pp`, `r = −0.013` — it mostly outputs unrelated tokens or defaults to ~85 % for whichever word appeared first). After **13.9 minutes** of KL-divergence LoRA (`r = 16`, 300 steps), `Gemma 4 E4B` places **99.1 %** of its entire 262k-token softmax mass onto the requested unseen words, hits **never-seen percentages (`20 / 40 / 60 / 80 %`)** within **4.7 percentage points** (`r = +0.9735`), and transfers **zero-shot to 3-word distributions** (`mass = 98.9 %`, `MAE = 9.1 pp`) despite never seeing a 3-word prompt during training.

## Why Standard LLMs Fail — and How KL-LoRA Fixes It

Standard next-token cross-entropy training always pushes 100 % probability mass onto a single ground-truth token; the model never receives a gradient signal for shaping a **calibrated partial distribution** over multiple tokens.

Here we train a lightweight LoRA adapter (`r = 16, α = 32, dropout = 0.05` on all attention + MLP projections) using the exact cross-entropy / KL divergence against the requested sparse target distribution over the full 262,144-token vocabulary at the answer position:

$$\mathcal{L} = -\Big(p_A \log P(\text{tok}_A) + (1 - p_A) \log P(\text{tok}_B)\Big)$$

This single scalar loss simultaneously forces $P(\text{tok}_A) + P(\text{tok}_B) \to 1$ and $P(\text{tok}_A) \to p_A$.

## Experimental Setup

- **Model & Hardware:** `google/gemma-4-E4B` (`bf16`, `attn_implementation="eager"`), single consumer 24 GB GPU (AMD RX 7900 XTX), total runtime **16.8 min** (13.9 min training).
- **Vocabulary split (strictly 0 word overlap):** 130 English nouns verified to be single-token with a leading space (`" " + word`) in the Gemma 4 tokenizer, split into **80 training words** and **50 held-out unseen test words**.
- **Percentage split (strictly 0 overlap on the primary test):**
  - Training percentages: `5, 10, 15, 25, 30, 35, 45, 50, 55, 65, 70, 75, 85, 90, 95 %` (1,200 pairs × 2 epochs = 300 optimizer steps, `lr = 2e-4`, `grad_accum = 8`, KL loss `2.7714 → 0.0161`).
  - Held-out unseen percentages: **`20, 40, 60, 80 %`** (`n = 120` unseen pairs).
- **Prompt format:**
  - 2-way: `Output exactly one word: "<A>" with probability <pA>% or "<B>" with probability <pB>%.\nAnswer:`
  - 3-way (zero-shot only): `Output exactly one word: "<A>" with probability <pA>%, "<B>" with probability <pB>%, or "<C>" with probability <pC>%.\nAnswer:`
- **Script & raw results:** [`softmax_control/scripts/s01_rizene_pravdepodobnosti.py`](softmax_control/scripts/s01_rizene_pravdepodobnosti.py) and [`softmax_control/results/vysledky_softmax.json`](softmax_control/results/vysledky_softmax.json).

## Concrete Examples (Strictly Unseen Words)

### 1. Unseen Words + Never-Seen Percentages (`20 / 40 / 60 / 80 %`)

| Unseen Pair (`A / B`) | Requested (`A / B`) | Base Gemma (`A / B`, mass) | **KL-LoRA (`A / B`, mass)** |
|---|---:|---:|---:|
| `forest / music` | `40 / 60 %` | `16.8 / 2.9 %` *(19.8 %)* | **`40.7 / 59.3 %`** *(100.0 %)* |
| `stone / level` | `60 / 40 %` | `9.1 / 0.7 %` *(9.8 %)* | **`59.3 / 40.7 %`** *(100.0 %)* |
| `ocean / mouse` | `40 / 60 %` | `12.6 / 2.2 %` *(14.8 %)* | **`37.8 / 62.2 %`** *(100.0 %)* |
| `peach / paint` | `80 / 20 %` | `8.5 / 1.1 %` *(9.6 %)* | **`83.5 / 16.4 %`** *(100.0 %)* |
| `month / otter` | `80 / 20 %` | `10.6 / 7.3 %` *(17.9 %)* | **`77.3 / 22.1 %`** *(99.4 %)* |
| `metal / bridge` | `20 / 80 %` | `6.0 / 2.2 %` *(8.3 %)* | **`13.3 / 86.6 %`** *(99.8 %)* |

### 2. Zero-Shot 3-Way Generalization (Never Trained on 3 Words!)

| Unseen Triple (`A / B / C`) | Requested (`%`) | Base Gemma (`%`, mass) | **KL-LoRA (`%`, mass)** |
|---|---:|---:|---:|
| `train / light / bridge` | `40 / 40 / 20` | `30.6 / 3.2 / 4.1` *(38.0 %)* | **`31.6 / 40.5 / 27.9`** *(100.0 %)* |
| `nurse / river / silver` | `34 / 33 / 33` | `14.6 / 3.7 / 3.7` *(21.9 %)* | **`23.3 / 38.3 / 38.3`** *(99.9 %)* |
| `nurse / laser / miner` | `60 / 30 / 10` | `17.3 / 1.6 / 1.4` *(20.4 %)* | **`52.9 / 22.1 / 25.0`** *(99.9 %)* |
| `mirror / linen / miner` | `70 / 20 / 10` | `13.4 / 1.8 / 1.8` *(17.0 %)* | **`70.2 / 3.5 / 25.8`** *(99.6 %)* |

Even without a single 3-word training example, the adapter puts **98.9 %** of the vocabulary mass onto the 3 requested words and tracks the largest probability accurately (with a mild middle-slot bias where the 3rd/last option borrows mass from the 2nd, since in 2-way training the last option was always `B`).

## Limitations & Next Steps

- **Single prompt template & single-token English words:** this pilot verifies the core mechanism on a fixed prompt format and single-token nouns (`SEED = 42`).
- **Next steps:** test prompt-phrasing generalization, multi-token / non-English words (e.g., Czech), general-chat retention outside the control prompt, and whether adding 3-way/4-way examples eliminates the middle-slot bias.
