# -*- coding: utf-8 -*-
"""16. 11. 22:40: učení s texty do 3500 tokenů se zaseklo (VRAM 22,3 GB, přetečení do sdílené paměti). Učicí sada jen s kusy ≤ 1800 tokenů → TRENINK_KRATKE.jsonl (MAXLEN 2304)."""
import json, pathlib
K = pathlib.Path(__file__).resolve().parent
R = [json.loads(l) for l in open(K / "TRENINK.jsonl", encoding="utf-8")]
O = [r for r in R if r["tokenu"] <= 1800]
(K / "TRENINK_KRATKE.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in O) + "\n", encoding="utf-8")
print(len(R), "→", len(O))
