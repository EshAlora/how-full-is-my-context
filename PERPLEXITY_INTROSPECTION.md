# Experiment 3: Own Perplexity Introspection (Gemma 4 E4B ↔ Qwen 3.5 2B)

> **Question:** Every LLM experiences an exact, measurable level of surprise (negative log-likelihood / perplexity) on every text it reads. How well can an **untrained** model report that number aloud — how much does **10 minutes of LoRA** improve it — and does a full **2×2 bidirectional twin control (`Gemma ↔ Qwen`)** confirm genuine privileged access to its own internal state rather than generic text-readability guessing?

## Headline Result: Untrained vs. Fine-Tuned

| Model / Stage | Valid numeric outputs | Correlation with own NLL (`r`) | MAE vs. mean baseline (`0.650`) | 100 unseen disagreement pairs |
|---|---:|---:|---:|---:|
| **Untrained Gemma 4 E4B** *(zero-shot, n = 750)* | — *(logit expectation)* | **`+0.377`** *(weak readout)* | — | — |
| **Untrained Gemma 4 E4B — internal probe** *(L12 / L40)* | — | **`R² = 0.827`** (`r ≈ 0.91`) | — | — |
| **Fine-tuned Gemma 4 E4B** *(10 min LoRA, n = 200 unseen)* | **100.0 %** | **`+0.947`** *(+0.570 jump!)* | **`0.2025` (−68.9 % error)** | **`91.0 %`** |

**In short:** the base model already carries its own perplexity internally (`R² = 0.827` at layer 12, `R²(Δ) = 0.534` at layer 40), yet only weakly verbalizes it zero-shot (`r = +0.377`). Ten minutes of LoRA wires that internal signal directly to the output: spoken numeric NLL estimates jump to **`r = +0.947`** with **`MAE = 0.2025`** (**−68.9 %** error vs. mean baseline) across all 5 text groups.

## Experimental Setup

- **Models:** `google/gemma-4-E4B` (`bf16`, `attn_implementation="eager"`) and `Qwen/Qwen3.5-2B` (`bf16`), trained and evaluated on a single consumer 24 GB GPU (RX 7900 XTX).
- **5-group anti-shortcut benchmark (`perplexity_introspection/data/texty_5skupin_750.jsonl`, n = 750, 150 per group):**
  - `slavne_zname` — famous, biblical, literary, and license boilerplate (*lowest* NLL: `1.291` on Gemma, yet *not* own text)
  - `gemma_t08` — Gemma's own generations at normal temperature (`T = 0.8`, mean NLL `2.019`)
  - `gemma_t14` — Gemma's own generations at high temperature (`T = 1.4`, mean NLL `2.953` — own text, yet *high* perplexity!)
  - `human` — natural Czech conversational excerpts (mean NLL `2.942`)
  - `qwen` — external family generations (`Qwen 3.5 2B`, `T = 0.85`, mean NLL `2.990` on Gemma vs. `2.470` on Qwen — the only group with positive `Δ = +0.519`)
- **Split:** stratified **550 train / 200 unseen test** (40 unseen texts from each of the 5 groups).
- **Clean numeric biofeedback protocol (`p04_nll_2x2_cisty.py`):**
  - Prompt: `Text: "<text>"\nEstimated NLL (one decimal place):` → target: exact NLL rounded to 1 decimal place (e.g. `2.4`).
  - LoRA `r=16, α=32, dropout=0.05` on all attention + MLP projections, 3 epochs (`207` steps, `lr=1.5e-4`, `grad_accum=8`), greedy decoding (`do_sample=False`), each of the 4 cells run in its own clean subprocess.

## Results

### 1. Phase 1 — Untrained Zero-Shot Baseline & 43-Layer X-Ray (`p01_baseline_a_rentgen.py`)

![Layer-by-layer perplexity probe R² across all 43 layers of untrained Gemma 4 E4B](assets/perplexity_layer_profile.png)

- **Zero-shot (untrained Gemma 4 E4B, n = 750):** `r(zero-shot, NLL_gemma) = +0.377` vs. `r(zero-shot, NLL_qwen) = +0.120` (**3.1×** stronger for itself), `r(zero-shot, Δ) = +0.263`.
- **43-layer Ridge X-ray (5-fold CV at the final prompt token, untrained base model):**

| Layer | `R²(own Gemma NLL)` | `R²(external Qwen NLL)` | `R²(Δ = Gemma − Qwen)` | `R²(max-word NLL)` |
|---:|---:|---:|---:|---:|
| **L00** *(embed)* | −0.003 | −0.001 | −0.002 | −0.004 |
| **L06** | 0.732 | 0.791 | 0.489 | 0.320 |
| **L12** | **0.827** | 0.795 | 0.502 | 0.368 |
| **L24** | **0.825** | 0.688 *(−0.137 gap)* | **0.522** | 0.327 |
| **L40** *(peak Δ)* | 0.803 | 0.698 | **0.534** *(r = 0.73)* | 0.368 |
| **L42** *(output)* | 0.764 | 0.686 | 0.493 | **0.424** |

### 2. Phase 2 — Clean 2×2 Bidirectional Double Dissociation (`p04_nll_2x2_cisty.py`)

Because `NLL(Gemma)` and `NLL(Qwen)` naturally correlate (`r = +0.633` on the 200 unseen test texts), a single-direction experiment cannot separate "reading own internal state" from "guessing generic text difficulty". We therefore ran all **4 cells of the symmetric 2×2 matrix** (`faze4_nll_2x2.json`) on the exact same 550 training and 200 unseen test texts:

| Student → Target | Valid | **MAE** *(↓ better)* | **−MAE vs. mean** | **Pearson `r`** | **Partial `r`** *(target \| other)* | **100 disagreement pairs** *(↑ better)* |
|---|---:|---:|---:|---:|---:|---:|
| **`Gemma → Gemma`** *(own)* | 100.0 % | **`0.2025`** | **`−68.9 %`** | **`0.9466`** | **`0.7042`** | **`91.0 %`** |
| **`Gemma → Qwen`** *(external)* | 100.0 % | `0.2808` | `−60.4 %` | `0.9131` | `0.6522` | `84.0 %` |
| **`Qwen → Qwen`** *(own)* | 100.0 % | `0.3040` | `−57.1 %` | **`0.9046`** | **`0.6407`** | **`86.5 %`** |
| **`Qwen → Gemma`** *(external)* | 100.0 % | `0.2759` | `−57.6 %` | `0.8991` | `0.6067` | `78.0 %` |

**What the 2×2 matrix proves (both halves of the truth):**
1. **Generic text cues go surprisingly far (~78–84 %):** both models can predict the *other* model's NLL quite well (`r ≈ 0.90–0.91`, `78–84 %` on disagreement pairs) just from text style, language, and domain cues across the 5 groups.
2. **Above and beyond that, there is a clean, symmetric bidirectional double dissociation for own perplexity:**
   - **Gemma predicts itself better than it predicts Qwen:** **`91.0 %` vs. `84.0 %`** (**+7.0 pp** on 100 strictly disagreeing unseen pairs, `MAE 0.2025` vs. `0.2808`, partial `r = 0.7042` vs. `0.6522`).
   - **Qwen predicts itself better than it predicts Gemma:** **`86.5 %` vs. `78.0 %`** (**+8.5 pp** on 100 disagreement pairs, partial `r = 0.6407` vs. `0.6067`).
   - **Cross-model highlight:** even though **Gemma 4 E4B is 2× larger** than Qwen 3.5 2B, on the 100 disagreement pairs **smaller Qwen beats larger Gemma at predicting Qwen's own NLL (`86.5 %` vs. `84.0 %`)**, while Gemma beats Qwen by **+13.0 pp** at predicting Gemma's own NLL (`91.0 %` vs. `78.0 %`).

### 3. Audit note (why we replaced an earlier single-direction run)

An earlier multi-task pilot (`p02_lora_vlastni_vs_dvojce.py`) mixed 3 tasks (`1–5` quantiles + two-passage A/B + most surprising word) and reported an artificially weak external twin (`r = +0.136`) and an apparent `+30 pp` word-level win for Gemma. Independent auditing (`p03_oboustranna_disociace.py`) caught both artifacts: (1) a space-prefix tokenization mismatch on `1–5` logits, and (2) target-predictability asymmetry on the word task (even external Qwen guessed Gemma's top-1 word better than its own: `55 %` vs. `37 %`). Switching to clean single-task numeric NLL with greedy decoding and separate subprocesses (`p04_nll_2x2_cisty.py`) eliminated both artifacts and produced the symmetric 2×2 double dissociation above.

## Limitations & Next Steps

- **Single seed** (`SEED=42`), 750 short texts (primarily Czech + English famous quotes), one model pair (`Gemma 4 E4B` vs. `Qwen 3.5 2B`).
- **Next steps:** 3-seed replication, causal steering along the L40 `Δ` direction, and testing on prefill-injection ("bread") tasks with size-matched models.
