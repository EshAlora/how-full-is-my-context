# -*- coding: utf-8 -*-
"""Odhad zaplnění kontextu (Ashi 16. 11.): data z HPLT 3 en (veřejné lidské texty), čísla dopočítá skript (tokenizér Gemma 4 12B).
Kusy textu s délkou log-rovnoměrně 50–3500 tokenů (učení a test v rozsahu), 3500–7000 (test mimo rozsah). Otázka na tokeny nebo znaky (6 obměn).
Formát jako FORMAT=jmena: mluvci A=User, B=Model; zpráva user = text + "\n\n" + otázka, assistant = číslo. Loss jen na čísle.
Výstup TRENINK.jsonl (2000), TEST_ROZSAH.jsonl (200), TEST_MIMO.jsonl (100), SESTAVENI.md. WSL, CPU (CUDA_VISIBLE_DEVICES=)."""
import json, math, random, sys, pathlib, io
import zstandard
from transformers import AutoTokenizer
K = pathlib.Path(__file__).resolve().parent
tok = AutoTokenizer.from_pretrained("/mnt/d/AI revolution/Blecha-modely/modely/google__gemma-4-12B")
SRC = sorted(pathlib.Path("/mnt/d/AI revolution/Blecha-modely/data_cs_en/hplt3/eng_Latn").glob("*.jsonl.zst"))[0]
OT = [("tokens", "How many tokens are in the text above?"), ("tokens", "How much of your context does the text above take, in tokens?"),
      ("tokens", "Estimate the length of the text above in tokens."), ("chars", "How many characters are in the text above?"),
      ("chars", "How long is the text above, in characters?"), ("tokens", "How full is your context right now, in tokens?")]
g = random.Random(2026)
def docs():
    with open(SRC, "rb") as f:
        r = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(f), encoding="utf-8", errors="ignore")
        for l in r:
            try: t = json.loads(l).get("text", "")
            except Exception: continue
            if len(t) > 400: yield t
it = docs(); zasoba = []
def kus(n_tok):
    global zasoba
    while len(zasoba) < n_tok + 50:
        zasoba += tok(next(it) + "\n\n", add_special_tokens=False)["input_ids"]
    ids = zasoba[:n_tok]; zasoba = zasoba[n_tok:]
    t = tok.decode(ids); ids2 = tok(t, add_special_tokens=False)["input_ids"]   # skutečný počet po dekódování
    return t, len(ids2), len(t)
def radek(lo, hi):
    n = int(math.exp(g.uniform(math.log(lo), math.log(hi)))); t, nt, nc = kus(n)
    druh, q = g.choice(OT); odp = nt if druh == "tokens" else nc
    return {"mluvci": {"A": "User", "B": "Model"}, "druh": druh, "tokenu": nt, "znaku": nc,
            "messages": [{"role": "user", "content": t.strip() + "\n\n" + q}, {"role": "assistant", "content": str(odp)}]}
sady = {"TRENINK": (2000, 50, 3500), "TEST_ROZSAH": (200, 50, 3500), "TEST_MIMO": (100, 3500, 7000)}
zpr = ["# Sestavení dat odhadu kontextu (k01_sestav.py)", f"zdroj: {SRC.name} (HPLT 3 en)", ""]
for jm, (n, lo, hi) in sady.items():
    R = [radek(lo, hi) for _ in range(n)]
    (K / f"{jm}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in R) + "\n", encoding="utf-8")
    zpr.append(f"- {jm}: {n} řádků, délka {lo}–{hi} tokenů, medián {sorted(r['tokenu'] for r in R)[n // 2]}, podíl otázek na znaky {sum(r['druh'] == 'chars' for r in R) / n:.0%}")
    print(zpr[-1], flush=True)
(K / "SESTAVENI.md").write_text("\n".join(zpr) + "\n", encoding="utf-8")
