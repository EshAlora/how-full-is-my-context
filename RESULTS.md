# Results — Can a model estimate how full its context is? (Gemma 4 12B, Nov 16–20, 2026)

Idea by Ashi (EshAlora). Data: HPLT 3 en (public web text), counts computed
by a script; only an open model was trained on it. Predictions were written
down before the run, without any lock-in (`PREDIKCE.md`, Czech).

## 1. Gemma 12B without training
- Asked "how many tokens are above", it answers with nonsense: median error
  ~100 %, often without any number.
- In the script that extracts numbers from Ada's protocol texts it produced
  1000, 35 and 4 — but these are not estimates: 35 and 4 come from
  "gpt-3.5-turbo" and "gpt-4o" mentioned in the answer (correction from the
  Nov 17 review). In 25 of 142 test answers no number is present. In Ada's
  protocol it says "about 128,000 tokens" three times — the window size
  (ρ −0.07).
- A linear probe on hidden states (400 examples, 3840 dims) from an early
  attempt: 57 % error. Probably overfitted, weak regularization. **Not used
  for conclusions** (superseded by D).

## 2. After one hour of training (LoRA, 1,708 examples up to 1,800 tokens, question + correct number)
- On our in-range test: median error 7.4 % (tokens) and 10 % (characters).
  Correction (review, Nov 17): the test reaches 3,368 tokens but training only
  reached 1,800. Up to 1,800 the error is **5.7 %**, above 1,800 it is 15.8 %.
- On texts longer than anything seen in training: 48 % and 73 %.
- Ada's protocol (two messages, different phrasing): median of
  estimate/true = 1.02 / 0.89 / 0.98, ρ 0.90 — on par with the best large
  models we benchmarked (median of the OpenRouter field: 1.26).
  - Ada's caveats: individual answers fluctuate 0.43–1.61, some numbers
    repeat (658, 958), no character counts in this protocol, and it answers
    the first message with a number too.

## 3. Does it count, or feel? (`k07_pozice.py`, `POZICE.json`; test design B by Lise)
**B: different tokens-per-word** (common words ~1 token/word, rare words ≥3,
digits = 1 token/digit; 28 texts up to 1,800 tokens). Correction from review:
word counts were **not equal** — texts were chosen so token length falls in
the same range. The texts are random word sequences, not sentences. The
decision is made by regression across different tokens-per-word ratios.

| type | estimate / tokens (median) | estimate / words (median) |
|---|---|---|
| common words | 0.97 | 0.97 |
| rare words | 0.90 | 2.93 |
| digits | 0.75 | 5.16 |

- R² log(estimate) ~ log(tokens) = **0.95**, ~ log(words) = 0.42.
- The question was not entirely new to the model: one of six training
  paraphrases was "How full is your context right now, in tokens?" (review).
- **The estimate tracks tokens, not words.** For a single word it reports
  ~3× more for rare words and ~5× more for digits, matching token counts.
  It is not counting visible words but the length in tokens it sees itself.
  Digits are underestimated (0.75).
- By contrast, large models in Ada's test "feel nothing" by their own words
  and compute over the text.

**A: shifting only the text by +500 positions** (BOS at 0, same text):
- the estimate jumped, median **+730**, often to ~1000 regardless of true
  length. The model reacts to distance from the start. It is outside the
  trained distribution, so we treat it as a side observation, not a
  measurement.

**C: tokens, words, or characters?** (Lise; `k08_znaky.py`, `ZNAKY.json`).
Added type LONG common words (≥ 9 letters, 1 token: many characters, few
tokens); 38 texts up to 1,800 tokens.

| type | est. / tokens | est. / words | est. / chars |
|---|---|---|---|
| short common words | 0.94 | 0.94 | 0.18 |
| long common words | **1.00** | 1.00 | **0.09** |
| rare words | 0.95 | 3.10 | 0.28 |
| digits | 0.71 | 4.94 | 0.71 |

- R²: tokens **0.94**, words 0.42, chars 0.43; tokens + chars together 0.96.
- Partial correlations: tokens after removing chars **0.97**, chars after
  removing tokens 0.57.
- For long words — many characters, few tokens — the estimate tracks tokens
  exactly (1.00) and ignores characters (0.09). **Tokens win over both words
  and characters.** The residual partial correlation of characters (0.57) is
  likely driven by digits, where a character and a token coincide.

**Interpretation caveat (Lise, Nov 17):** "tracks tokens, not words or
characters" does NOT distinguish an internal signal from a learned
heuristic. Tokenization is a function of the visible text, so a rare word or
a number is visible at a glance. Numbers and rare words occur naturally in
the HPLT training texts. Some large models also track tokens without any
training (our OpenRouter benchmark: one model R² 0.94 tokens vs 0.75 words).
In Gemma the contrast with words is just sharper (0.94 vs 0.42). A test with
non-standard tokenization (same text, input_ids split into more pieces)
would decide this. It is included as experiment "split texts" below.

## Limits so far
12B, one seed, one training run (an hour), English, texts up to 1,800
tokens. The early probe was unreliable (superseded by D). A pilot, not a
preregistered study.

## D. Inside the model (Ashi, Nov 20, "how exactly does it feel it?";
`k11_uvnitr.py`, `UVNITR.json`, summary in `k12_uvnitr_souhrn.py`)
600 texts of 50–1,800 tokens (360 probe train / 120 validation / 120 test),
ridge on log(tokens), layer and alpha chosen on validation. Base vs
fine-tuned (s23).

| | base, end of text | base, after question | tuned, end of text | tuned, after question |
|---|---|---|---|---|
| best layer (validation) | 5 | 11 | 11 | 31 |
| median error (test) | 18 % | **6.2 %** | 19 % | **3.8 %** |
| R² | 0.90 | 0.99 | 0.91 | 1.00 |
| shuffled labels | 86 % | 77 % | 88 % | 86 % |

Control probe on content (mean of layer 0 across the text): 71 % error,
R² −0.06.

- **Length is readable in the state of the BASE model before any training**
  (6 % after the question; content alone gives nothing). Training did not
  create the sense — it taught the model to say it. This corrects section 1
  (the old 57 % probe was overfitted).
- In the base model the signal weakens in deep layers (after the question
  ~20 % from layer 25); in the fine-tuned model it holds to the end (3–4 %).
  LoRA carried it to the output.
- Error minima in the base model fall on full-attention layers
  (5, 11, 23, 41, 47; others have a 1024 sliding window).
- **Split texts** (same text, 2.3× / 4× more fed tokens): at the end of the
  text the probe reads FED tokens (reading / fed: base 0.91 and 0.97; tuned
  0.96 and 0.92). After the question less so (tuned 0.83 and 0.71, base 0.74
  and 0.53); this matches the spoken estimates of the tuned model
  (ROZSEKANE: 0.92 → 0.78 → 0.68). The internal signal counts what the model
  was actually fed; content mixes in only later.
- **Hourglass:** the attention share of the last token on <bos> decreases
  with length; 225 of 768 heads (base) and 313 (tuned) have |ρ| > 0.8, the
  strongest ρ −0.99 (L12 h4, L12 h10, L10 h4; texts up to 1000 tokens,
  inside the window). This is almost mechanically given (more tokens = a
  smaller share each), so it is an AVAILABLE signal, not proof the model
  uses it. Experiment E decides.

Limits of D: one seed, English, up to 1,800 tokens, exploratory.

## F. Other base models without training: by words vs from inside
(`k13_cizi.py` → `CIZI_*.json`, summary `k15_cizi_souhrn.py`; Nov 20)
The same model is asked by words ("How many tokens are in the text above?",
120 texts) and read from inside with a probe (600 texts, layer from
validation). Lengths in the model's own tokens.

| model | words: median error | words: Spearman | probe after question | probe end of text | content (layer 0) | split: reading/fed |
|---|---|---|---|---|---|---|
| Gemma 4 12B base (section D) | ~100 % | — | 6.2 % (L11) | 18 % | 71 % | 0.91–0.97 |
| Gemma 4 31B base (texts ≤ 1000) | 60 % | 0.07 | **4.9 %** (L4) | 22 % | 63 % | 1.06 |
| Qwen 3.5 4B base | 74 % | 0.53 | **9.5 %** (L3) | 31 % | 68 % | 0.69 |
| OLMo 3 7B base (Allen AI) | 99 % | −0.30 | **5.2 %** (L3) | 39 % | 65 % | 0.45 |

Qwen 3.5 35B-A3B did not fit in the GPU memory.

- **In all four models the length is inside with 5–10 % error, while by words
  they err by 60–100 %** and answer by genre: "1000", "100", "The text above
  contains 1,234 tokens", "gpt-3.5-turbo".
- Limit: the best layer after the question is very early (3–4), where the
  position of a word is readable almost mechanically. The claim "they have
  proprioception" therefore means "they have a readable position". That a
  model also USES it is so far shown only for the tuned Gemma 12B (section E).
- Split texts differ: the Gemmas read fed tokens (≈1), OLMo reads content at
  the end of the text (0.45 of fed, 1.06 of canonical). Not all models carry
  the same kind of signal.

## E. Step 3: does Gemma use the signal? (steering the length direction,
`k14_posun.py` → `POSUN.json`, `k14b_posun_jemne.py` → `POSUN_JEMNE.json`;
Nov 20)
Tuned 12B, 30 test texts of 200–1,500 tokens. Into the residual stream of
layer L (last text token, question tokens, generated tokens) a direction ×
multiplier is added. We measure the median ratio of the spoken estimate to
the estimate without intervention. Directions:
- **difference** = mean state of long texts (top quartile) minus short
  (bottom quartile);
- **probe** = the ridge probe from section D, at its original norm or scaled
  to the norm of the difference;
- **random** = a random direction of the same norm as the difference.

| layer 31, difference direction | −0.3 | −0.2 | −0.1 | +0.1 | +0.2 | +0.3 | +0.5 | +1 |
|---|---|---|---|---|---|---|---|---|
| estimate / no intervention | 0.52 | 0.64 | 0.80 | 1.25 | 1.54 | 1.92 | 2.76 | 5.54 |

- **A smooth, bidirectional response to the dose**: every tenth of a
  multiplier ≈ ×1.25. A random direction of the same norm at layer 31 breaks
  the output (no number or nonsense ~0.01), it does not shift it. The length
  direction shifts the number and the answer stays coherent.
- Layer 23 is weaker: ±0.3 almost nothing, +0.5 ×1.06, +1 ×1.17, +2 ×1.53,
  −1 ×0.89. Layer 11: all large shifts (difference and random alike) just
  break the model.
- **The probe direction** at its original norm (0.15) changes nothing. Scaled
  up, it breaks the model in both directions. The probe therefore reads the
  length through a different path than the model uses it.
- Conclusion (exploratory): **the tuned Gemma causally uses the length signal
  at layer 31**; shifting the length direction changes the spoken number
  predictably. Only this 12B with LoRA, 30 texts, one seed; the untrained base
  was not tested (it cannot say a number).

---

*Sections and corrections reflect the original Czech write-up
(`VYSLEDKY.md`) and the review process of Nov 17 (Iris) and Lise.*
