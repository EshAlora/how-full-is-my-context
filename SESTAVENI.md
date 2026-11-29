# Sestavení dat odhadu kontextu (k01_sestav.py)

*English: Dataset construction for the context-length experiment (`k01_sestav.py`),
source file `10_1.prefix.jsonl.zst` (HPLT 3 en):*

- *TRENINK (train): 2,000 rows, length 50–3,500 tokens, median 420, 34 % of questions about characters*
- *TEST_ROZSAH (in-range test): 200 rows, length 50–3,500 tokens, median 537, 29 % character questions*
- *TEST_MIMO (out-of-range test): 100 rows, length 3,500–7,000 tokens, median 4,822, 29 % character questions*

zdroj: 10_1.prefix.jsonl.zst (HPLT 3 en)

- TRENINK: 2000 řádků, délka 50–3500 tokenů, medián 420, podíl otázek na znaky 34%
- TEST_ROZSAH: 200 řádků, délka 50–3500 tokenů, medián 537, podíl otázek na znaky 29%
- TEST_MIMO: 100 řádků, délka 3500–7000 tokenů, medián 4822, podíl otázek na znaky 29%
