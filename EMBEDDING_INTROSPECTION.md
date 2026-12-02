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

### 1. Preregistered test on 300 unseen-word pairs (`ZKOUSKA_V3_VLASTNI.jsonl`) — 3 seeds + symmetrically fixed twin

Evaluated with greedy decoding (`max_new_tokens=24`), token-verified prompt (`i34_prompt.py`, including `<bos>`), and numeric Mean Absolute Error (**MAE**) compared against a constant-mean baseline (`gem_05_eval_vse.py`):

| Model | Accuracy (n=300) | 95% Wilson CI | Invalid | Numeric correlation (`rhoA` / `rhoB` / `rhoDiff`) | Numeric MAE vs. mean baseline (0.0303) |
|---|---:|---|---:|---|---:|
| Base Gemma 4 E4B-it (no LoRA, n=100) | 14.0 % (14/100) | [8.5 %, 22.1 %] | 77.0 % | *(60.9 % among 23 valid)* | — |
| **Own-table LoRA — seed 23 (`slovnik-v3-s3`)** | **82.0 %** (246/300) | [77.3 %, 85.9 %] | **0.0 %** | +0.735 / +0.564 / +0.670 | **0.0207 (−31.6 % error)** |
| **Own-table LoRA — seed 47 (`gem-v3-vlastni-s47-s3`)** | **84.0 %** (252/300) | [79.4 %, 87.7 %] | **0.0 %** | +0.718 / +0.609 / +0.703 | **0.0199 (−34.3 % error)** |
| **Own-table LoRA — seed 91 (`gem-v3-vlastni-s91-s3`)** | **83.0 %** (249/300) | [78.3 %, 86.8 %] | **0.0 %** | +0.736 / +0.622 / +0.711 | **0.0204 (−32.6 % error)** |
| **Own-table LoRA (3-seed mean ± SD)** | **83.0 % ± 0.8 %** | — | **0.0 %** | **+0.730 / +0.598 / +0.695** | **0.0203 (−32.8 % error)** |
| **Symmetrically fixed external twin (`gem-v3-dvojce-fix-s23-s3`)** | 70.7 % (212/300) | [65.3 %, 75.5 %] | 0.0 % | +0.556 / +0.396 / +0.450 | 0.0246 (−18.8 % error) |

Both preregistered criteria are cleared across all 3 seeds even against the **symmetrically fixed** external twin (**83.0 % > 58 %**, margin **+12.3 pp > 8 pp**). Moreover, the spoken cosine estimates beat the constant-mean baseline by **31.6–34.3 % MAE** across all three seeds.

*(Note: an initial twin run `slovnik-v3-dvojce-s3` had an asymmetric filter bug in `i25_v3_data.py` that gave it noisy targets; we fixed the filter symmetrically in `gem_04_data_dvojce_fix.py` by swapping `z` and `o`: strong external consensus `|Δo|` with own-table parity `|Δz| ≤ 0.5`. On its own external-consensus test set `gem_ZKOUSKA_V3_DVOJCE_FIX.jsonl`, this fixed twin achieves **83.0 %** accuracy and **−34.4 % MAE**, proving it learned its external target equally well.)*

### 2. Strict anti-semantic test (double dissociation): 200 adversarial unseen pairs (`gem_SPORNE_NEVIDENE_200.jsonl`)

We sampled 200 new pairs from the held-out word pool (**0 words seen in training**) where Gemma's own embedding table strongly favors one pair (`|Δz| ≥ 1.5`, median 1.72) while the consensus of 4 external models / semantics strongly favors the **opposite** pair (`|Δo| ≥ 1.0`, median 1.24, opposite sign), with matched frequency quartiles (≤ 0.6):

| Model | Accuracy (n=200) | 95% Wilson CI | Invalid | `rhoDiff` | Numeric MAE vs. mean baseline (0.0371) |
|---|---:|---|---:|---:|---:|
| **Own-table LoRA — seed 23** | **75.5 %** (151/200) | [69.1 %, 80.9 %] | **0.0 %** | +0.517 | **0.0278 (−25.2 % error)** |
| **Own-table LoRA — seed 47** | **76.0 %** (152/200) | [69.6 %, 81.4 %] | **0.0 %** | +0.533 | **0.0278 (−25.0 % error)** |
| **Own-table LoRA — seed 91** | **76.0 %** (152/200) | [69.6 %, 81.4 %] | **0.0 %** | +0.539 | **0.0268 (−27.7 % error)** |
| **Own-table LoRA (3-seed mean ± SD)** | **75.8 % ± 0.2 %** | — | **0.0 %** | **+0.530** | **0.0275 (−26.0 % error)** |
| **Symmetrically fixed external twin** | **39.0 %** (78/200) | [32.5 %, 45.9 %] | 0.0 % | **−0.220** | **0.0409 (+10.0 % worse)** |

This yields a clean **double dissociation** (**+36.8 percentage points** on anti-semantic unseen pairs: **75.8 % vs. 39.0 %**):
- On the external-consensus test (`gem_ZKOUSKA_V3_DVOJCE_FIX.jsonl`), the fixed twin scores **83.0 %** (MAE −34.4 %) while own-table models drop to **68.6 %** (MAE −4.6 %).
- On anti-semantic pairs where Gemma's own table contradicts external models, all 3 own-table seeds hold **75.5–76.0 %** (MAE −25.0 to −27.7 %), whereas the fixed external twin drops below chance to **39.0 %** (`rhoDiff = −0.220`, MAE 10 % *worse* than predicting the mean).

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

- **Single model family** (Gemma 4 E4B-it, replicated across 3 independent seeds: 23, 47, 91), English single-token words with a leading space, fixed prompt format.
- **Next step:** test whether the same early-layer LoRA mechanism transfers to larger models (e.g. Gemma 4 12B) or non-Gemma architectures.
