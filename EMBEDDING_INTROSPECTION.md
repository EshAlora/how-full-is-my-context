# Experiment 2: Own Embedding Table Introspection (Gemma 4 E4B-it)

> **Question:** Can a small open model (**Gemma 4 E4B-it**) be taught to report which of two pairs of *unseen* English words has closer vectors in **its own token embedding table** (`embed_tokens.weight`), and to estimate their actual cosine closeness — even when meaning and other LLMs strongly disagree?

## Motivation

In Experiment 1 (context length), the internal signal lives in middle layers (layer 11) and fails to reach the spoken output until LoRA carries it there. Here we test an even stricter form of **measurable introspection**: the geometry of the model's own input embedding table (`262,144 × 2,560`).

In the base model, raw embedding geometry is present at layer 0–2 and rapidly washed out as contextual representations take over. Asking the base model which pair of words is closer in *its own embedding table* yields chance performance on the final layer (**49.0 %** on unseen pairs, and **42.5 %** — actively *against* its own table — when meaning points the opposite way).

Because the target signal only survives in the earliest layers, we placed **LoRA exclusively on layers 0–4** (`r=64, α=128`, ~17.2 M trainable parameters), leaving **layers 5–42 completely frozen**.

## Experimental Setup (V3, Preregistered)

Preregistration written before training: [`embedding_introspection/PREREGISTRACE_V3.md`](embedding_introspection/PREREGISTRACE_V3.md) (Czech, unedited).
Independent audit & verification: [`embedding_introspection/KONTROLA_GEMINI.md`](embedding_introspection/KONTROLA_GEMINI.md).

- **Model:** `google/gemma-4-E4B-it` (4-bit NF4 QLoRA, `double_quant=True`, `attn_implementation="eager"`).
- **Target modules:** attention + MLP projections in **layers 0–4 only** (`layers.[0-4].*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)`).
- **Ground truth:** centered cosine similarity `Cv` of single-token English words with a leading space (`" " + word`) in Gemma 4 E4B-it's own `model.language_model.embed_tokens.weight`.
- **Anti-shortcut controls (`i25_v3_data.py`):**
  1. **Zero word overlap** between training (5,227 words) and test pool (1,500 held-out words; 836 unique words in the 300-item test set).
  2. **Unique pairs** across the entire curriculum (no pair repeated).
  3. **Semantic parity:** `|Δo| ≤ 0.5`, where `o` is the consensus cosine z-score across 4 *external* embedding tables (GLM, Mistral Large, Kimi, Qwen).
  4. **Frequency parity:** token-ID quartile difference ≤ 0.6.
- **Curriculum + numeric biofeedback:** 3 stages (`S1`: `|Δz| ≥ 4`, n=195 → `S2`: `2 ≤ |Δz| < 4`, n=6,000 → `S3`: `1.2 ≤ |Δz| < 2`, n=10,000), 1 epoch each, predicting both numeric closeness values and the winning letter:
  `A: <cos_A> B: <cos_B>. Answer: <A|B>`.
- **Preregistered success criteria:** > 58 % accuracy on 300 unseen-word items AND > 8 percentage points above a twin adapter trained on external models.

## Results

![Layer-by-layer linear probe accuracy across all 43 layers of Gemma 4 E4B-it](assets/embedding_layer_profile.png)

### 1. Preregistered test on 300 unseen-word pairs (`ZKOUSKA_V3_VLASTNI.jsonl`)

Evaluated with greedy decoding (`max_new_tokens=24`) and token-verified prompt (`embedding_introspection/scripts/i34_prompt.py`, including `<bos>`):

| Model | Accuracy (n=300) | 95% Wilson CI | Share of `A` | Invalid | Numeric correlation (`rhoA` / `rhoB` / `rhoDiff`) |
|---|---:|---|---:|---:|---|
| Base Gemma 4 E4B-it (no LoRA, n=100) | 14.0 % (14/100) | [8.5 %, 22.1 %] | 23.0 % | 77.0 % | *(60.9 % among 23 valid)* |
| **Own-table LoRA (`slovnik-v3-s3`)** | **82.0 %** (246/300) | **[77.3 %, 85.9 %]** | 43.3 % | **0.0 %** | **0.735 / 0.564 / 0.670** |
| External-twin LoRA (`slovnik-v3-dvojce-s3`)* | 64.3 % (193/300) | [58.8 %, 69.5 %] | 53.7 % | 0.0 % | 0.413 / 0.450 / 0.366 |

Both preregistered criteria are cleared by wide margins (**82.0 % > 58 %**, difference **+17.7 pp > 8 pp**). Moreover, the model does not merely guess `A` or `B`: its spoken numbers for each pair individually correlate strongly with the true centered cosines in `embed_tokens.weight` (`r = 0.735` for pair A, `r = 0.564` for pair B, `r = 0.670` for `A − B`).

> **\*Methodological caveat on the V3 twin (found by independent audit):** In `i25_v3_data.py`, the twin dataset accidentally kept the own-table selection filter (`|Δz| ≥ 1.2–4.0`) and external-parity filter (`|Δo| ≤ 0.5`) while asking the twin to predict `oA > oB`. This simultaneously gave the twin a noisy target (`med |Δo| = 0.26–0.32`, ~6 % rounded ties) *and* left 70–85 % label agreement with Gemma's own table. The twin is therefore not a clean control. To test the anti-shortcut hypothesis directly without relying on the flawed twin, we constructed a strict adversarial test below.

### 2. Strict anti-semantic test: 200 adversarial unseen pairs (`gem_SPORNE_NEVIDENE_200.jsonl`)

We sampled 200 new pairs from the held-out word pool (**0 words seen in training**) where Gemma's own embedding table strongly favors one pair (`|Δz| ≥ 1.5`, median 1.72) while the consensus of 4 external models / semantics strongly favors the **opposite** pair (`|Δo| ≥ 1.0`, median 1.24, opposite sign), with matched frequency quartiles (≤ 0.6):

| Model | Accuracy (n=200) | 95% Wilson CI | Share of `A` | Invalid | `rhoDiff` |
|---|---:|---|---:|---:|---:|
| **Own-table LoRA (`slovnik-v3-s3`)** | **75.5 %** (151/200) | **[69.1 %, 80.9 %]** | 43.0 % | **0.0 %** | **+0.517** |
| External-twin LoRA (`slovnik-v3-dvojce-s3`) | 58.0 % (116/200) | [51.1 %, 64.6 %] | 46.5 % | 0.0 % | +0.197 |

Examples where `slovnik-v3-s3` overrides semantics and external models to match its own embedding table on unseen words:
- `A: artwork / discomfort` vs `B: switched / incurred` (`Δo = +1.87` favors A, `Δz = −1.81` favors B; ground truth `A: -0.01 B: 0.06. Answer: B`) → model: **`A: -0.03 B: 0.03. Answer: B`**
- `A: techniques / occupation` vs `B: represents / broadly` (`Δo = +1.02` favors A, `Δz = −1.71` favors B; ground truth `A: -0.02 B: 0.04. Answer: B`) → model: **`A: -0.01 B: 0.04. Answer: B`**
- `A: started / accurately` vs `B: again / visitor` (`Δo = −1.10` favors B, `Δz = +1.80` favors A; ground truth `A: 0.03 B: -0.04. Answer: A`) → model: **`A: 0.03 B: -0.03. Answer: A`**

### 3. Layer-by-layer X-ray (layers 0 → 42): signal flow across frozen layers

We extracted hidden states at the final prompt token (`Model:`) across all 43 layers (layer 0 = embedding output, layers 1–42 = transformer blocks) for both the **untrained base model** and **LoRA (layers 0–4 only)**, and ran a 5-fold cross-validated Ridge probe predicting `Cv(A) − Cv(B)`:

| Layer | Base — 300 unseen | **LoRA (0–4) — 300 unseen** | Base — 200 anti-semantic | **LoRA (0–4) — 200 anti-semantic** |
|---:|---:|---:|---:|---:|
| 0 | 52.0 % (`r = −0.15`) | 52.0 % (`r = −0.15`) | 45.5 % (`r = −0.09`) | 45.5 % (`r = −0.09`) |
| 4 *(last LoRA layer)* | 47.0 % (`r = −0.12`) | 52.7 % (`r = 0.00`) | 45.0 % (`r = −0.08`) | 43.0 % (`r = −0.18`) |
| **5** *(first frozen)* | 49.3 % (`r = −0.03`) | **54.7 % (`r = +0.20`)** | 48.0 % (`r = −0.09`) | 46.5 % (`r = −0.07`) |
| **6** | 55.0 % (`r = +0.12`) | **69.3 % (`r = +0.46`)** | 46.5 % (`r = −0.07`) | **66.5 % (`r = +0.33`)** |
| 11 | 48.7 % (`r = −0.02`) | **75.3 % (`r = +0.57`)** | 45.0 % (`r = −0.09`) | **67.5 % (`r = +0.46`)** |
| 20 | 53.0 % (`r = +0.14`) | **79.7 % (`r = +0.64`)** | 44.0 % (`r = −0.09`) | **77.0 % (`r = +0.58`)** |
| **34 (peak)** | 56.3 % (`r = +0.15`) | **83.7 % (`r = +0.72`)** | 54.5 % (`r = +0.12`) | **77.5 % (`r = +0.61`)** |
| **42 (output)** | **49.0 % (`r = +0.01`)** | **79.3 % (`r = +0.70`)** | **42.5 % (`r = −0.14`)** | **73.0 % (`r = +0.56`)** |

**Mechanistic takeaway:** In the base model, own-table distance is absent at the final layer (49.0 %) and actively inverted on anti-semantic pairs (42.5 %, `r = −0.14`). Fine-tuning **only layers 0–4** builds an early circuit that extracts the embedding geometry before it decays and injects it into the residual stream: the signal jumps immediately at layer 5→6 (69.3 % / 66.5 %), is amplified by the **completely frozen** layers 6–34 (peak 83.7 % / 80.0 %), and arrives intact at layer 42 (79.3 % / 73.0 %).

### 4. Measurement bug & independent audit note

An earlier evaluation reported ~30 % accuracy and degenerate output for V3. Independent token-by-token auditing (`gem_01_audit_cpu.py`) traced this to a single missing `<bos>` token: Gemma 4's tokenizer does not prepend `<bos>` under `add_special_tokens=True`, whereas training prepended `<bos>`. Restoring exact token parity via `i34_prompt.py` (verified token-by-token against training with `over_toky()`) immediately recovered 0 % invalid outputs and 82.0 % unseen accuracy.

The same audit also caught two data bugs in earlier runs — an unaligned `ids` list in the overnight run (`i24`) and the asymmetric twin filter in `i25_v3_data.py` — both documented transparently in [`embedding_introspection/KONTROLA_GEMINI.md`](embedding_introspection/KONTROLA_GEMINI.md).

## Limitations & Next Step

- **Single model & single seed** (Gemma 4 E4B-it), English single-token words with a leading space, fixed prompt format.
- **Next minimal test:** train one symmetrically fixed external-twin adapter (swapping `z` and `o` in `i25_v3_data.py`: `lo ≤ |Δo| < hi`, `|Δz| ≤ 0.5`) and evaluate both adapters on `gem_SPORNE_NEVIDENE_200.jsonl` — a clean twin should drop below 50 % while `slovnik-v3-s3` holds 75.5 %.
