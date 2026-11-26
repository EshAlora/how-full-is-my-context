# How Full Is My Context?

LLMs process tens of thousands of tokens, yet no model can tell you how many
it is currently holding. Ask "how many tokens are above this question?" and
even frontier models answer with their window size, a genre answer, or plain
nonsense. The information, however, is inside the model — positions are
attended to from the very first layer.

We asked a simple question: **can a small open model be taught to accurately
report the number of tokens in its own context — and does it then *count*,
or *feel*?**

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

**1. It works — within the trained range.**
- Base model: median error ~100 % (often no number at all; when it does
  answer, it guesses by genre).
- After 1 hour of LoRA: median error **5.7 %** in the trained range, on par
  with the best large models we benchmarked on the same protocol.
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
| `scripts/v01_slovnik_pisma.py` | side note: how the Gemma tokenizer spreads across scripts |
| `PREDIKCE.md`, `PREDIKCE_ROZSEKANE.md` | predictions written before the runs (Czech, untranslated on purpose) |
| `RESULTS.md` | full experiment write-up (English) |
| `VYSLEDKY.md` | original Czech write-up, as written during the experiments |
| `results/*.json` | aggregated results for every experiment |
| `results/lokal.jsonl` | raw model answers on the external protocol (no source texts) |
| `data/README.md` | how to regenerate the exact dataset |

Paths inside scripts point to the original run environment (WSL, one
consumer GPU). They are left as-is for authenticity.

## Data

We do not redistribute HPLT text. Run `scripts/k01_sestav.py` against the
public [HPLT v3](https://hplt-project.org/datasets/eng_Latn) release to
regenerate the exact dataset (see `data/README.md`). All files in `results/`
contain only numbers and model answers.

## Limitations

One model family, one seed, one 1-hour fine-tune, English only, lengths up
to 1,800 tokens (probing up to 7k). Exploratory, not a preregistered study.

## Next

Scale across the Gemma family and length ranges, preregister the evaluation,
and push the out-of-range extrapolation — work in progress.

## License

Code: MIT. Model answers and aggregated results: CC BY 4.0. HPLT texts are
not included (rights remain with the original authors).

---

*Project of EshAlora. Trained and evaluated on a single consumer GPU.*
