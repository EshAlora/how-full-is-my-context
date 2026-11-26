# Data

This repository does **not** redistribute the training and test texts. They
come from the public [HPLT v3](https://hplt-project.org/datasets/eng_Latn)
release (English, `eng_Latn`); copyright of the texts remains with the
original authors.

## Regenerating the exact dataset

1. Download the HPLT 3 en monolingual release
   (`10_1.prefix.jsonl.zst`) from hplt-project.org.
2. Point `scripts/k01_sestav.py` at the file and run it. It produces:

| split | rows | token length | median | share of "characters" questions |
|---|---|---|---|---|
| TRENINK (train) | 2,000 | 50–3,500 | 420 | 34 % |
| TEST_ROZSAH (in range) | 200 | 50–3,500 | 537 | 29 % |
| TEST_MIMO (out of range) | 100 | 3,500–7,000 | 4,822 | 29 % |

(The fine-tuning run that produced the published results used the subset up
to 1,800 tokens: 1,708 examples.)

3. For the protocol texts (`results/lokal.jsonl`) the source is documented
   in `TEXTY_ADA/_ZDROJ.md` in the original working directory — three
   individual documents from the HPLT ces/eng test samples, used only as
   test input, not redistributed.

All files under `results/` contain only numbers and model answers, never the
source texts.
