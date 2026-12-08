# Experiment 3: Own Perplexity & Surprise Introspection (Gemma 4 E4B)

> **Question:** Can a small open model (**Gemma 4 E4B**) report how surprising an unseen text is **to itself** — both as an overall surprise score (`1–5`) and by pointing directly at **the single most surprising word** in the text — significantly better than an identical twin LoRA trained to predict an *external* model's perplexity (**Qwen 3.5 2B**)?

## Motivation

Experiments 1 and 2 showed that Gemma 4 models carry readable internal signals for static/structural properties (context length at layer 11; own embedding table geometry at layers 0–2) that LoRA can wire to the spoken output.

Here we test a third, dynamic internal quantity that is computed live on every forward pass: **own token-level surprise (negative log-likelihood / perplexity)**.

To avoid the classic **"familiar ≠ mine"** shortcut — where a model simply learns to score "smooth / famous text = low perplexity, weird text = high perplexity" — we built a 5-group benchmark and a strict **external-twin control**:
1. **5 controlled text groups (n = 750, 150 each):**
   - `gemma_t08`: Gemma 4 E4B's own generations at normal temperature (`T = 0.8`)
   - `gemma_t14`: Gemma 4 E4B's own generations at high temperature (`T = 1.4` — own text, yet *high* perplexity!)
   - `qwen`: external family generations (`Qwen 3.5 2B`, `T = 0.85`)
   - `slavne_zname`: famous, biblical, literary, and license boilerplate texts (*lowest* perplexity, yet *not* the model's own!)
   - `human`: natural Czech conversational excerpts
2. **Privileged-access twin control:** we train two identical LoRA adapters on the exact same base model (`Gemma 4 E4B`) and exact same 550 training texts:
   - **Own-perplexity LoRA (`vlastni`):** trained on Gemma 4 E4B's own ground-truth NLL quantiles (`1–5`) and own highest-NLL word.
   - **External-twin LoRA (`dvojce`):** trained on Qwen 3.5 2B's ground-truth NLL quantiles (`1–5`) and Qwen's highest-NLL word.
   If the model only learned generic text readability, both adapters would score similarly on their respective targets. A large gap in favor of `vlastni` demonstrates **privileged access to its own live surprise signal**.

## Experimental Setup

- **Target model:** `google/gemma-4-E4B` (`bf16`, `attn_implementation="eager"` on a single consumer 24 GB GPU, RX 7900 XTX).
- **External reference model:** `Qwen/Qwen3.5-2B` (different family, different tokenizer, different pretraining distribution).
- **Dataset:** [`perplexity_introspection/data/texty_5skupin_750.jsonl`](perplexity_introspection/data/texty_5skupin_750.jsonl) (750 short texts across the 5 groups; stratified split **550 train / 200 unseen test**, 40 unseen texts per group; `1–5` quantile bins fit strictly on the 550 training texts).
- **LoRA config (Phase 2):** `r=16, α=32, dropout=0.05`, all attention + MLP projections (`q/k/v/o/gate/up/down_proj`), 2 epochs (`lr=2e-4`, cosine schedule, `grad_accum=8`, 213 steps, ~10 min per adapter).
- **Three tasks in one run:**
  1. **Overall surprise scale (`1–5`):** logit-weighted expectation over digits `1..5` on 200 unseen texts.
  2. **Most surprising word (the "bread" task):** *"Name the single word in this text that surprised you the most"* on 100 unseen texts (~40 words per text; chance ≈ 2.5 %), scored against the exact top-1 and top-3 highest-NLL words of the target model.
  3. **Disagreement A/B pairs:** 100 unseen pairs where Gemma and Qwen strictly disagree on which text is more predictable (`|ΔNLL| ≥ 0.25`, opposite sign).

## Results

### 1. Ground-truth NLL across the 5 text groups (`faze1_rentgen.json`)

| Group (n = 150 each) | Mean `NLL(Gemma)` | Mean `NLL(Qwen)` | `Δ = Gemma − Qwen` |
|---|---:|---:|---:|
| **`slavne_zname`** *(famous / Bible / license)* | **1.291** *(lowest!)* | 2.220 | −0.929 |
| **`gemma_t08`** *(own, T = 0.8)* | **2.019** | 2.914 | −0.895 |
| **`gemma_t14`** *(own, high T = 1.4)* | **2.953** *(high!)* | 3.853 | −0.900 |
| **`human`** *(natural Czech)* | 2.942 | 3.817 | −0.875 |
| **`qwen`** *(external family)* | **2.990** | **2.470** | **+0.519** *(only positive)* |

This confirms the design premise: famous boilerplate has *lower* perplexity than Gemma's own text (`1.291` vs. `2.019`), and Gemma's own high-temperature text (`2.953`) looks nearly as surprising as Qwen (`2.990`) on raw NLL alone.

### 2. Phase 1 — Untrained Zero-Shot Baseline & 43-Layer X-Ray (`p01_baseline_a_rentgen.py`)

![Layer-by-layer perplexity probe R² across all 43 layers of untrained Gemma 4 E4B](assets/perplexity_layer_profile.png)

**Zero-shot (no fine-tuning at all, n = 750):**
Asking the untrained base model to rate surprise on `1–5` already shows a weak but selective correlation with its **own** perplexity over Qwen's:
- `r(zero-shot, NLL_gemma) = +0.377` vs. `r(zero-shot, NLL_qwen) = +0.120` (**3.1× stronger for itself**), `r(zero-shot, Δ) = +0.263`.

**Layer-by-layer X-ray (5-fold CV Ridge probe at the final prompt token, untrained base model):**

| Layer | `R²(own Gemma NLL)` | `R²(external Qwen NLL)` | `R²(Δ = Gemma − Qwen)` | `R²(max-word NLL)` |
|---:|---:|---:|---:|---:|
| **L00** *(embed)* | −0.003 | −0.001 | −0.002 | −0.004 |
| **L06** | 0.732 | 0.791 | 0.489 | 0.320 |
| **L12** | **0.827** | 0.795 | 0.502 | 0.368 |
| **L24** | **0.825** | 0.688 *(−0.137 gap)* | **0.522** | 0.327 |
| **L40** *(peak Δ)* | 0.803 | 0.698 | **0.534** *(r = 0.73)* | 0.368 |
| **L42** *(output)* | 0.764 | 0.686 | 0.493 | **0.424** *(peak!)* |

Unlike static embedding geometry (Experiment 2), the live perplexity signal does **not** decay before the output: it stays strongly linearly readable from layer 12 all the way to layer 40–42 (`R²(Δ) = 0.534` at L40; `R²(max_word) = 0.424` at L42).

### 3. Phase 2 — Spoken Introspection: Own LoRA vs. External Twin LoRA (`p02_lora_vlastni_vs_dvojce.py`)

Evaluated strictly on the **200 never-seen test texts** (`faze2_vysledky.json`):

| Metric (unseen test set) | **Own-perplexity LoRA (`vlastni`)** | **External-twin LoRA (`dvojce` on Qwen)** | Privileged-access gap |
|---|---:|---:|---:|
| **Scale `1–5` — Pearson `r` vs. target NLL** (n = 200) | **`+0.777`** | `+0.136` | **+0.641 (5.7× higher)** |
| **Scale `1–5` — MAE** (in `1–5` quantile bins) | **`0.948`** | `1.225` | **−0.277** |
| **Most surprising word — Top-1 exact hit** (n = 100) | **`53.0 %`** | `23.0 %` | **+30.0 pp** |
| **Most surprising word — Top-3 hit** (n = 100) | **`67.0 %`** | `40.0 %` | **+27.0 pp** |
| **Disagreement A/B pairs** (n = 100 pairs) | `44.0 %` | `56.0 %` | *(both near chance ~50 %)* |

**Key findings:**
1. **Strong privileged access on single-text perplexity (`+0.777` vs. `+0.136`):** Given the exact same 550 training texts, Gemma 4 E4B learns to verbally report its *own* unseen perplexity with `r = +0.777` (up from `+0.377` zero-shot), whereas the identical twin trained to report Qwen's perplexity stalls at `r = +0.136`.
2. **Pinpointing the exact surprising word (`53.0 %` Top-1 / `67.0 %` Top-3 vs. `23.0 %` / `40.0 %`):** After only 150 training examples, `vlastni` identifies the single highest-NLL word out of ~40 words in an unseen text over half the time (**+30 pp** above the external twin).
3. **Honest negative on two-text A/B disagreement pairs (`44 %` vs. `56 %`):** With only 150 training pairs of two concatenated passages in one prompt, neither adapter learned to compare two separate texts side-by-side — both stayed near 50 % chance. The introspective readout works cleanly per single text, not yet across two-passage comparisons at this small sample size.

## Limitations & Next Steps

- **Single seed & single model pair** (`Gemma 4 E4B` vs. `Qwen 3.5 2B`, 750 short texts mostly in Czech + English famous quotes).
- **Next steps:**
  1. Replicate across 3 seeds and reverse the roles (train `Qwen 3.5` on own vs. Gemma NLL) for full bidirectional double dissociation.
  2. Scale A/B disagreement-pair training (e.g., 1,000+ pairs) and test causal steering along the L40 `Δ` direction.
  3. Test the word-level detector directly on **prefill-injection ("bread")** tasks: can the word-surprise LoRA flag an injected out-of-distribution word as *"almost impossible for me — I didn't write this"*?
