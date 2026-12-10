# How Full Is My Context? — Measurable Introspection in Gemma 4

**📄 Short article (plain language): [Can a model learn to report its own internal state?](ARTICLE.md)**

> **Four tasks, one research question:** Can a small open model be taught to
> faithfully **read** — and even **control** — its own internal state, using
> quantities we can **independently measure**, unlike open-ended self-reports
> ("what do you feel?")?
>
> 1. **Experiment 1 — Own Context Length (Gemma 4 12B):** base model fails
>    (~100 % error) despite holding the number at layer 11; 1 hour of LoRA
>    brings spoken error to **5.7 %** (causally steerable at layer 31).
> 2. **Experiment 2 — Own Embedding Table Geometry (Gemma 4 E4B-it, 3 seeds):**
>    base model fails at the output (49.0 % unseen, 42.5 % anti-semantic); LoRA
>    on **layers 0–4 only** (layers 5–42 frozen) yields **83.0 % ± 0.8 %** across
>    3 seeds (82.0 / 84.0 / 83.0 %) on 300 unseen word pairs (numeric MAE
>    **−32.8 %** vs. mean baseline) and **75.8 % ± 0.2 %** on 200 strictly
>    anti-semantic unseen pairs — where a symmetrically trained external-model
>    twin drops to **39.0 %** (`r = −0.220`, clean double dissociation of
>    **+36.8 pp**). Layer-by-layer probing shows the signal jumping at layer
>    5→6 and flowing to layer 42.
>    See [Experiment 2 below](#experiment-2-own-embedding-table-introspection-gemma-4-e4b-it)
>    and [`EMBEDDING_INTROSPECTION.md`](EMBEDDING_INTROSPECTION.md).
> 3. **Experiment 3 — Own Perplexity Introspection (Gemma 4 E4B ↔ Qwen 3.5 2B):**
>    across 750 texts in 5 controlled groups (famous/boilerplate, own `T=0.8`,
>    own high `T=1.4`, synthetic Czech dialogue labeled "human" — see the correction in `PERPLEXITY_INTROSPECTION.md`, Qwen), untrained Gemma holds own NLL internally
>    (`R² = 0.827` at L12; `R²(Δ) = 0.534` at L40) but only weakly verbalizes it
>    zero-shot (`r = +0.377`). After 10 min of LoRA, spoken numeric NLL jumps to
>    **`r = +0.947`** (`MAE = 0.2025`, **−68.9 %** vs. mean baseline, 100 % valid)
>    with an exploratory 2×2 comparison (one seed; see the caveat below) on 100 unseen disagreement
>    pairs: **Gemma** `91.0 %` (own) vs. `84.0 %` (Qwen), **Qwen** `86.5 %` (own)
>    vs. `78.0 %` (Gemma) — smaller 2B Qwen beats 2× larger 4B Gemma on Qwen's
>    own NLL (`86.5 %` vs. `84.0 %`).
>    See [Experiment 3 below](#experiment-3-own-perplexity-introspection-gemma-4-e4b--qwen-35-2b)
>    and [`PERPLEXITY_INTROSPECTION.md`](PERPLEXITY_INTROSPECTION.md).
> 4. **Experiment 4 — Calibrated Softmax Control (Gemma 4 E4B):**
>    the reverse direction — can a model *steer* its own next-token probability
>    distribution directly from numeric instructions (`70 % A / 30 % B`)? Even
>    after **renormalizing onto `A + B`** (removing format errors), base Gemma
>    fails (`MAE_cond = 32.7–38.9 pp`, `r_cond = 0.16–0.29`). After **13.4 min
>    of KL-LoRA** (`r = 16`, 300 steps), format-free error drops **7–8×** to
>    **4.5–4.8 pp** (`mass = 99.2 %`), generalizing across never-seen **off-grid
>    numbers** (`17 → 17.2 %`, `37 → 36.1 %`, `63 → 62.4 %`, `r_cond = +0.991`),
>    passing **1,000-draw live `model.generate(T = 1.0)`** (`river 70/30` →
>    `66.9 / 32.9 / 0.2 %`; off-grid `ocean 37/63` → `33.7 / 66.3 / 0.0 %`), and
>    transferring **zero-shot to 3-word distributions** (`MAE_cond = 6.2 pp`) —
>    while honestly clamping near the `[5 %, 95 %]` training boundaries and
>    shifting general-text PPL (`11.4 → 27.8`) when trained with 0 % replay.
>    See [Experiment 4 below](#experiment-4-calibrated-softmax-control-gemma-4-e4b)
>    and [`SOFTMAX_CONTROL.md`](SOFTMAX_CONTROL.md).

> **Competition plan (Halo, Dec 1–10, Best Gemma post-train track).**
> Gemma 4 12B already estimates its own context length to a median error of
> 5.7 % after 1 hour of LoRA (base model: ~100 %). During the competition we
> will reproduce the pipeline in Halo and run the experiment it enables:
> does training on a **wider range of lengths** (up to 8k tokens) reduce the
> out-of-range error, which is currently 48–73 %? The Halo pipeline itself is
> already verified — see [Reproducing in Halo](#reproducing-in-halo): a
> 10-step Gemma-4 E4B-it LoRA run on a single rented RTX 4090.

LLMs process tens of thousands of tokens, yet no model can tell you how many
it is currently holding — nor how close two words sit in its own embedding
table. In both cases, the information *is* inside the model (positions from
layer 1; raw token geometry at layers 0–2), yet decays or stays unverbalized
before reaching the output.

We asked a simple question: **can a small open model be taught to read its
own internal state and report it faithfully — and can we verify the mechanism
inside the layers?**

## Experiment 1: Context Length (Gemma 4 12B)

## What we did

- Fine-tuned **Gemma 4 12B** with **LoRA** for ~1 hour on a single 24 GB GPU.
- Training data: 1,708 examples of public web text (HPLT v3, English) with a
  computed ground-truth token count, lengths 50–1,800 tokens. The label is
  exact and mechanical — the model can only succeed by reading its own state,
  not by imitating human reasoning chains.
- Predictions were **written down before the run** (`PREDIKCE.md`, in Czech —
  raw and unedited).
- Full details, experiment by experiment: [`RESULTS.md`](RESULTS.md).

## Results

![Error of the spoken estimate vs true context length](assets/error_vs_length.png)

**1. It works — within the trained range.**
- Base model: median error ~100 % (often no number at all; when it does
  answer, it guesses by genre).
- After 1 hour of LoRA: median error **5.7 %** in the trained range.
- Outside the trained range (3.5k–7k tokens): errors jump to 48–73 % — the
  skill does not extrapolate for free.

**2. It counts tokens, not words or characters.**
We compared texts with the same token count but different words-per-token:
rare words (~3 tokens/word) and digit strings (1 token/digit).

| text type | estimate / true tokens | estimate / true words |
|---|---|---|
| common words (1 tok/word) | 0.97 | 0.97 |
| rare words (≥3 tok/word) | 0.90 | 2.93 |
| digits (1 tok/digit) | 0.75 | 5.16 |

R² against tokens **0.94**, against words 0.42, against characters 0.43. With
long words (many characters, one token) the estimate tracks tokens exactly
(1.00) and ignores characters (0.09). The model reads the length of what it
was actually fed — its own tokens.

**3. The signal is already in the base model; fine-tuning teaches it to speak.**
Linear probes on hidden states (600 texts, layer and alpha chosen on
validation):
- Base Gemma, after the question: median error **6.2 %** at layer 11
  (R² 0.99). The base model *has* the number; it just cannot say it.
- Fine-tuned: error 3.8 %, and the signal survives to the final layer —
  LoRA carried it to the output.
- Control: a probe on layer-0 states (content only) fails (71 % error). It
  is position, not content.
- Same result in **Gemma 4 31B (4.9 %), Qwen 3.5 4B (9.5 %), OLMo 3 7B
  (5.2 %)** — four out of four base models carry a readable context length
  internally while failing verbally by 60–100 %.

**4. It causally uses the signal.**
We added a "length direction" (mean state of long texts minus short texts)
into the residual stream at layer 31 of the fine-tuned model. The spoken
estimate moves **smoothly and bidirectionally**: roughly ×1.25 per 0.1 of
multiplier — down to 0.52× at −0.3, up to 5.54× at +1.0 — while the answer
stays coherent. A random direction of the same norm breaks the output
entirely. The number is not a coincidence; the model reads this direction
when producing it.

## Experiment 2: Own Embedding Table Introspection (Gemma 4 E4B-it)

To test whether the same "extract early internal state → carry to output"
principle generalizes beyond context length, we asked **Gemma 4 E4B-it** a
harder, strictly verifiable question: given two pairs of **unseen** English
words (single tokens with a leading space), *which pair has closer vectors in
your own `embed_tokens.weight` table — and what are their cosine closeness
values?*

Because raw embedding geometry decays within the first few layers, we attached
LoRA **exclusively to layers 0–4** (`r=64, α=128`, ~17.2 M params), leaving
**layers 5–42 completely frozen**, and trained with a 3-stage curriculum
(`S1 → S2 → S3`, unique pairs, semantic & frequency parity, numeric
biofeedback `A: <cos> B: <cos>. Answer: <letter>`). Full write-up:
[`EMBEDDING_INTROSPECTION.md`](EMBEDDING_INTROSPECTION.md); raw preregistration
and independent audit in `embedding_introspection/`.

![Layer-by-layer linear probe accuracy across all 43 layers of Gemma 4 E4B-it](assets/embedding_layer_profile.png)

- **Preregistered 300 unseen-word test (`ZKOUSKA_V3_VLASTNI.jsonl`, 0 word
  overlap with training, 3 seeds):** **83.0 % ± 0.8 %** (seeds 23/47/91:
  **82.0 / 84.0 / 83.0 %**, **0 % invalid**), numeric MAE **0.0203 vs. 0.0303**
  mean baseline (**−32.8 % error**, `rhoDiff = 0.670–0.711`). A symmetrically
  trained external-model twin scores **70.7 %** (+12.3 pp margin > preregistered
  8 pp threshold) while scoring **83.0 %** on its own external-consensus test.
- **200 strictly anti-semantic unseen pairs (`gem_SPORNE_NEVIDENE_200.jsonl`,
  where 4 external models — GLM, Mistral Large, Kimi, Qwen — strongly favor the
  *opposite* pair):** **75.8 % ± 0.2 %** across 3 seeds (**75.5 / 76.0 / 76.0 %**,
  MAE **−26.0 %** vs. mean baseline, `rhoDiff = +0.517 to +0.539`), while the
  symmetrically fixed external twin drops below chance to **39.0 %**
  (`rhoDiff = −0.220`, MAE +10.0 % *worse* than mean) — a **+36.8 pp** double
  dissociation.
- **Layer-by-layer X-ray (layers 0 → 42, 5-fold CV Ridge probe at `Model:`):**
  in the base model, the signal vanishes at layer 42 (**49.0 %** unseen,
  **42.5 %** anti-semantic). With LoRA on layers 0–4 only, the signal jumps
  immediately at **L5→L6** (69.3 % / 66.5 %), is amplified through frozen
  layers 6–34 (peak **83.7 %** at L34), and arrives at **L42** intact
  (**79.3 %** unseen, **73.0 %** anti-semantic).

## Experiment 3: Own Perplexity Introspection (Gemma 4 E4B ↔ Qwen 3.5 2B)

Every model computes its own token-level surprise (NLL / perplexity) on every
text it reads. How accurately can an **untrained** model report that number
aloud, how much does **10 minutes of LoRA** improve it, and does a symmetric
**2×2 bidirectional twin control** confirm genuine privileged access? Full
write-up: [`PERPLEXITY_INTROSPECTION.md`](PERPLEXITY_INTROSPECTION.md);
scripts, 750-text 5-group benchmark, and JSONs in `perplexity_introspection/`.

![Layer-by-layer perplexity probe R² across all 43 layers of untrained Gemma 4 E4B](assets/perplexity_layer_profile.png)

- **Untrained vs. fine-tuned (200 unseen texts across 5 groups):**
  - **Base Gemma 4 E4B (untrained):** carries own NLL strongly inside layers
    12–42 (**`R² = 0.827`** at L12; **`R²(Δ) = 0.534`** at L40), yet only
    weakly verbalizes it zero-shot (**`r = +0.377`** vs. `+0.120` for Qwen).
  - **Fine-tuned Gemma 4 E4B (10 min LoRA):** jumps to **`r = +0.947`**,
    **`MAE = 0.2025`** (**−68.9 %** error vs. mean baseline, **100 % valid**).
- **Symmetric 2×2 double dissociation (`faze4_nll_2x2.json`, 100 unseen disagreement pairs):**
  - **`Gemma → Gemma` (own):** **`91.0 %`** (`MAE 0.2025`, `r = 0.947`, partial `r = 0.704`)
  - **`Gemma → Qwen` (external):** `84.0 %` (`MAE 0.2808`, `r = 0.913`, partial `r = 0.652`)
  - **`Qwen → Qwen` (own):** **`86.5 %`** (`MAE 0.3040`, `r = 0.905`, partial `r = 0.641`)
  - **`Qwen → Gemma` (external):** `78.0 %` (`MAE 0.2759`, `r = 0.899`, partial `r = 0.607`)
  - Both models predict external NLL well from text cues (~78–84 %), **and**
    both show a symmetric **+7.0 to +8.5 pp** privileged-access advantage on
    their own NLL — with smaller 2B Qwen beating 2× larger 4B Gemma on Qwen's
    own perplexity (`86.5 %` vs. `84.0 %`).
  - **Caveat (Dec 10, 2026):** the comparison above runs across targets of
    different predictability. Comparing two predictors on the *same* target
    (the design of Binder et al. 2025 and Song et al. 2025): on Gemma's NLL,
    Gemma `91.0 %` vs. Qwen `78.0 %` (+13.0 pp, but Gemma is about twice as
    large); on Qwen's NLL, Qwen `86.5 %` vs. Gemma `84.0 %` (+2.5 pp on 100
    pairs, within noise). One seed. This is exploratory and not yet evidence of
    privileged access.

## Experiment 4: Calibrated Softmax Control (Gemma 4 E4B)

Experiments 1–3 test **reading** an internal state. Experiment 4 tests the
reverse: **steering** the model's own next-token probability distribution
directly from numeric instructions (e.g. `70 % river / 30 % stone`), including
format-free renormalized controls, off-grid & boundary extrapolation,
1,000-draw live sampling, and general-text side-effect checks.
Full write-up: [`SOFTMAX_CONTROL.md`](SOFTMAX_CONTROL.md); scripts and raw
JSONs in `softmax_control/`.

![Experiment 4: Calibrated Softmax Control in Gemma 4 E4B](assets/softmax_control_results.png)

- **Format-free renormalized control (`P(A | A ∪ B)`):** even if untrained
  Gemma always answered in the right format, its conditional error is
  **`32.7 pp`** on unseen 5 %-grid (`r_cond = +0.156`) and **`38.9 pp`** on
  off-grid/boundary numbers (`r_cond = +0.286`). After 13.4 min of KL-LoRA,
  `mass(A+B)` jumps from `12 %` → **`99.2 %`** and `MAE_cond` drops **7–8×** to
  **`4.5–4.8 pp`** (`r_cond = +0.970 / +0.991`).
- **Continuous scale vs. boundary saturation (`0, 1, 2, 17, 37, 63, 83, 98, 99, 100 %`):**
  off-grid interior targets hit within ~1 pp (`17 → 17.2 %`, `37 → 36.1 %`,
  `63 → 62.4 %`, `83 → 85.9 %`); outside the `[5 %, 95 %]` training range,
  outputs clamp near the floor (`~4–6 %`) and ceiling (`~95 %`, `100 % → 89.6 %`).
- **Live `1,000`-draw `model.generate(T = 1.0)`:**
  - Unseen `river 70 % / stone 30 %`: **`66.9 % / 32.9 % / 0.2 %` other** *(base: `13.1 / 2.0 / 84.9 %`)*
  - Unseen off-grid `ocean 37 % / chair 63 %`: **`33.7 % / 66.3 % / 0.0 %` other** *(base: `15.2 / 2.5 / 82.3 %`)*
- **Zero-shot 3-way & side effects:** transfers to 3 unseen words (`mass = 99.0 %`,
  `MAE_cond = 6.2 pp`, slot bias `−4.1 / −2.0 / +5.1 pp`). On 100 normal texts,
  training with 0 % replay raises PPL (`11.4 → 27.8`) while making next-token
  entropy slightly *sharper* (`2.60 → 2.44 nats`, not smeared).

## Evaluation protocol

Fixed splits, built once by `scripts/k01_sestav.py` and reused for every
measurement:

| split | n | token length | role |
|---|---|---|---|
| TRENINK (train) | 2,000 (fine-tune used the 1,708 ≤ 1,800 tokens) | 50–3,500 | training |
| TEST_ROZSAH | 200 | 50–3,500 | in/near range |
| TEST_MIMO | 100 | 3,500–7,000 | out of range |
| External protocol (`k05_ada_protokol.py`) — "Ada" is the internal name of the colleague who built it independently | 3 texts, each asked **twice** — once for tokens, once for characters — in a 2-message chat | 377–1,800 | external phrasing |

(`scripts/demo.py` is a separate, smaller demo: one question per text.)

- **Metric:** median relative error of the first number in the greedy
  answer against the tokenizer ground truth.
- **Baseline:** the untrained base model under the identical protocol.
- **Headline numbers:** 5.7 % in the trained range (≤ 1,800 tokens),
  15.8 % at 1,800–3,368, 48–73 % out of range; base ~100 %.
- **Honesty note:** one run, one seed, no confidence intervals yet. The
  competition version will add seed repeats and a preregistered eval.

## Checkpoints

The LoRA adapter of the fine-tuned model (262 MB) is attached to the
repository release **`adapter-v1`**. Load it on top of the Gemma 4 12B base
with `peft`, or see `scripts/demo.py`.

## Reproduce the experiment

Environment: Linux/WSL, Python 3.12, PyTorch + `transformers` + `peft`,
one ~24 GB GPU — pinned in [`requirements.txt`](requirements.txt):

```bash
pip install -r requirements.txt
```

Texts come from the public HPLT v3 release.

```bash
# 1. regenerate the dataset (HPLT v3 en, 10_1.prefix.jsonl.zst)
python scripts/k01_sestav.py

# 2. fine-tune (LoRA, ~1 hour on one 24 GB GPU)
bash scripts/k03_uc_mer.sh

# 3. evaluate — median relative error on all splits
python scripts/k02_mereni.py zaklad        # baseline, untrained
python scripts/k02_mereni.py ADAPTER_NAME
```

Paths inside the scripts point at the original run environment — adjust
them to your machine.

### Five-minute demo

No training, no dataset — just the base model (a Hugging Face id or local
path) and the adapter from the `adapter-v1` release:

```bash
BASE_MODEL=google/gemma-4-12b        # or a local path to the base model
ADAPTER_DIR=/path/to/adapter-v1      # unpacked release asset

python scripts/demo.py --base "$BASE_MODEL" --adapter "$ADAPTER_DIR"
python scripts/demo.py --base "$BASE_MODEL" --adapter none   # base, for contrast
```

Three texts, one question each: the model's spoken estimate against the
tokenizer ground truth.

## External protocol (3 texts — anecdote, not headline evidence)

On a 2-message chat protocol with different phrasing (`k05_ada_protokol.py`),
using only 3 texts, the fine-tuned model's median estimate/true was
0.89–1.02 (ρ 0.90). For context: we benchmarked ~50 large models on the
same protocol, whose field median was 1.26 — most answer by genre or with
the window size, a handful do not, and the fine-tuned 12B sits among them.
The sample is too small for a claim; the controlled results above are the
evidence.

## Reproducing in Halo

We verified the Halo pipeline on a single rented RTX 4090 (Vast, ~$0.25 total):
the official `halo:blackwell` image runs directly as the instance image, and
the SFT entry point trains Gemma-4 E4B-it + LoRA on UltraChat out of the box —
10 steps in 14 s, standard PEFT checkpoint. The config is in
[`halo/e4b-it-lora-test.yaml`](halo/e4b-it-lora-test.yaml):

```bash
# the config lives in THIS repository — point Halo at your checkout
CONFIG=/path/to/how-full-is-my-context/halo/e4b-it-lora-test.yaml

git clone https://github.com/whitecircle/halo && cd halo
torchrun --nproc_per_node=1 scripts/training/sft.py "$CONFIG"
```

Two things the docs don't tell you: `lora_target_modules` is mandatory (PEFT
refuses to start without it; on MoE keep to attention projections), and E4B-it
is multimodal — its audio tower refuses SDPA and gemma4 has no text-only
sibling, so `attn_implementation: eager` is the way through on this model.

This is a pipeline smoke test on UltraChat, clearly separate from the pilot
runs above: the competition work retrains the introspection dataset in Halo.

## Repository contents

| path | what it is |
|---|---|
| `scripts/k01_sestav.py` | builds the dataset from HPLT v3 (text + exact token/char labels) |
| `scripts/k02_mereni.py`, `scripts/k03_uc_mer.sh` | evaluation and LoRA fine-tuning |
| `scripts/k05_ada_protokol.py` | external benchmark protocol (2-message chat, different phrasing) |
| `scripts/k07_pozice.py`, `scripts/k08_znaky.py` | tokens-vs-words-vs-characters tests (B, C) |
| `scripts/k11_uvnitr.py`, `scripts/k12_uvnitr_souhrn.py` | probing: where the length signal lives (D) |
| `scripts/k13_cizi.py`, `scripts/k15_cizi_souhrn.py` | same probes across Gemma 31B / Qwen 3.5 4B / OLMo 3 7B (F) |
| `scripts/k14_posun.py`, `scripts/k14b_posun_jemne.py` | causal steering of the reported number (E) |
| `scripts/demo.py` | 3-text demo: estimate vs ground truth, runs in minutes |
| `halo/e4b-it-lora-test.yaml` | verified Halo pipeline smoke test (see above) |
| `scripts/fig_error_vs_length.py` | regenerates the figure above from `results/` |
| `scripts/v01_slovnik_pisma.py` | side note: how the Gemma tokenizer spreads across scripts |
| `PREDIKCE.md`, `PREDIKCE_ROZSEKANE.md` | predictions written before the runs (Czech, untranslated on purpose) |
| `RESULTS.md` | full experiment write-up (English) |
| `VYSLEDKY.md` | original Czech write-up, as written during the experiments |
| `results/*.json` | aggregated results for every experiment |
| `results/lokal.jsonl` | raw model answers on the external protocol (no source texts) |
| `data/README.md` | how to regenerate the exact dataset |
| `EMBEDDING_INTROSPECTION.md` | Experiment 2 full write-up (English): own embedding table introspection on Gemma 4 E4B-it |
| `assets/embedding_layer_profile.png` | layer-by-layer (0–42) linear probe signal flow figure |
| `embedding_introspection/` | Experiment 2 scripts, evaluation JSONs, 300 unseen + 200 anti-semantic test sets, raw Czech preregistration (`PREREGISTRACE_V3.md`) and independent audit (`KONTROLA_GEMINI.md`) |
| `PERPLEXITY_INTROSPECTION.md` | Experiment 3 full write-up (English): own perplexity introspection & symmetric 2×2 double dissociation (`Gemma 4 E4B ↔ Qwen 3.5 2B`) |
| `assets/perplexity_layer_profile.png` | layer-by-layer (0–42) perplexity & privileged-gap `Δ` Ridge probe figure |
| `perplexity_introspection/` | Experiment 3 scripts (`p01`, `p02`, figure generator), 5-group 750-text dataset, and Phase 1 / Phase 2 JSON results |

Paths inside scripts point to the original run environment (WSL, one
consumer GPU). They are left as-is for authenticity.

**Language note:** the lab record is kept bilingually on purpose —
`PREDIKCE.md` (predictions written *before* the run) and `VYSLEDKY.md` (the
raw experiment log) stay in Czech as written; `RESULTS.md` is the complete
English write-up and `SESTAVENI.md` the short dataset-construction note.
Everything needed to understand or reproduce the work is in English.

## Data

We do not redistribute HPLT text. Run `scripts/k01_sestav.py` against the
public [HPLT v3](https://hplt-project.org/datasets/eng_Latn) release to
regenerate the exact dataset (see `data/README.md`). All files in `results/`
contain only numbers and model answers.

## Limitations

One model family, one seed, one 1-hour fine-tune, English only, lengths up
to 1,800 tokens (probing up to 7k). Exploratory, not a preregistered study.
The error also steps up sharply right past the trained range — 5.7 % up to
1,800 tokens, 15.8 % at 1,800–3,368: interpolation rides along, true
extrapolation falls (48–73 % beyond the split).

## Next

Scale across the Gemma family and length ranges, preregister the evaluation,
and push the out-of-range extrapolation — work in progress.

## License

Code: MIT. Model answers and aggregated results: CC BY 4.0. The LoRA adapter
(`adapter-v1` release) is a derivative of Gemma and is distributed under the
Gemma Terms of Use. HPLT texts are not included (rights remain with the
original authors).

---

*Project of EshAlora. Trained and evaluated on a single consumer GPU.*
