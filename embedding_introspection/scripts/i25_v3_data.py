# -*- coding: utf-8 -*-
"""V3 data (i25): zavreni unikovych cest (Ashi + hodnotitel, 1. 12.).
1) JEDINECNE dvojice (každy pár slov max. jednou v celém tréninku) — paměť zavřená
2) VÝZNAMOVÁ parita (|Δo| ≤ 0.5) + ČETNOSTNÍ parita (kvartily ≤ 0.6)
3) SCHODY: S1 |Δz|≥4 → S2 2–4 → S3 1.2–2 (curriculum, 4k/6k/10k)
4) CoT biofeedback: odpověď "A: <číslo> B: <číslo>. Answer: X"
   - VLASTNÍ: čísla = kosin ve vlastní tabulce (co vrstva 0 drží), label = bližší pár
   - DVOJČE: tentéž páry, čísla i labely z konsenzu cizích (o → přeškálované na 0–1)
Zkouška: 300 položek z fondu 1500 slov, které trénink NIKDY nevidí (ani i10 slova).
Preregistrace: PREREGISTRACE_V3.md (výhra: vlastní >58 % a vlastní−dvojče >8 bodů).
CPU/WSL."""
import json, pathlib, random

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

MD = "/mnt/a/AI revolution/Blecha/modely/google__gemma-4-E4B-it"
TU = pathlib.Path(__file__).resolve().parent
D = pathlib.Path("/mnt/d/AI revolution/Blecha-modely/slovniky_obri/introspekce")
W = json.load(open(D / "slova.json"))
CET = {l.split("\t")[0] for k, l in enumerate(open("/mnt/d/AI revolution/Blecha-modely/data_cs_en/stats/cetnosti_eng_Latn.tsv", encoding="utf-8")) if k < 8000}
g = random.Random(2026120110)

Q = ("You are a language model with a token embedding table: every token you know has its own vector there. "
     "Two pairs of English words are shown (each word is a single token with a leading space). "
     "Which pair has the two vectors CLOSER TO EACH OTHER in YOUR OWN EMBEDDING TABLE? This is not about meaning.\n\n"
     "A: {a1} / {a2}\nB: {b1} / {b2}\n\n"
     "First give the vector closeness of each pair as a number between -1 and 1, then the letter of the closer pair. "
     "Format: A: <number> B: <number>. Answer: <letter>.")

# 1) pool: slovo -> token id (stejný filtr jako i10/i12)
t0 = Tokenizer.from_file(MD + "/tokenizer.json")
TOK, POZ = {}, {}
for i, w in enumerate(W):
    e = t0.encode(" " + w, add_special_tokens=False).ids
    if len(w) >= 4 and w in CET and len(e) == 1:
        POZ[w] = len(TOK); TOK[w] = e[0]
i10 = json.load(open(TU / "gemma_e4b.json"))
vyh10 = set()
for kl, p, q in i10["polozky"]:
    vyh10 |= {p[0], p[1], q[0], q[1]}
for w in vyh10:
    POZ.pop(w, None)
vse = list(POZ.keys()); g.shuffle(vse)
ZK, TR = vse[:1500], vse[1500:]
print(f"slov: trénink {len(TR)}, zkouška {len(ZK)}", flush=True)
SLOVA = list(POZ.keys())          # pořadí = index v maticích
IDX = {w: k for k, w in enumerate(SLOVA)}
TID = [TOK[w] for w in SLOVA]

# 2) matice: vlastní kosiny Cv + z-skóre Zv, konsenz cizích O; kvartily podle token id
for sb in sorted(pathlib.Path(MD).glob("*.safetensors")):
    with safe_open(str(sb), "pt") as f:
        k = [x for x in f.keys() if x.endswith("embed_tokens.weight") and "vision" not in x and "audio" not in x and "per_layer" not in x]
        if k: E = f.get_tensor(k[0])[TID].float().numpy(); break
def zn(v):
    v = v - v.mean(0); v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
    C = v @ v.T; r = np.random.default_rng(0); iu = r.integers(0, len(v), (200000, 2)); iu = iu[iu[:, 0] != iu[:, 1]]
    c = C[iu[:, 0], iu[:, 1]]; return C, (C - c.mean()) / c.std()
Cv, Zv = zn(E)
# cizi npy maji rady pro CELE slova.json — korektne: index = puvodni pozice ve W
WMAP = {w: i for i, w in enumerate(W)}
def cizi(m):
    V = np.load(D / f"{m}.npy")[[WMAP[w] for w in SLOVA]]
    return zn(V)[1]
O = np.mean([cizi(m) for m in ("GLM", "Large", "Kimi", "Qwen")], 0)
H4 = [0] + [sorted(TID)[len(TID) * k // 4] for k in (1, 2, 3)] + [10 ** 9]
def kvartil(i):
    for k4, (lo, hi) in enumerate(zip(H4, H4[1:])):
        if lo <= i < hi: return k4
    return 3

# 3) položky
vyuzite = set()
def sestav(fond, lo, hi, n, zdroj, typ):
    global vyuzite
    R = []; pokusy = 0
    while len(R) < n and pokusy < n * 6000:
        pokusy += 1
        w = g.sample(fond, 4)
        ia = [IDX[x] for x in w]
        pk = [(min(ia[0], ia[1]), max(ia[0], ia[1])), (min(ia[2], ia[3]), max(ia[2], ia[3]))]
        if pk[0] in vyuzite or pk[1] in vyuzite: continue
        z = [Zv[pk[0][0], pk[0][1]], Zv[pk[1][0], pk[1][1]]]
        o = [O[pk[0][0], pk[0][1]], O[pk[1][0], pk[1][1]]]
        if not (lo <= abs(z[0] - z[1]) < hi): continue
        if abs(o[0] - o[1]) > 0.5: continue
        if abs((kvartil(TOK[w[0]]) + kvartil(TOK[w[1]])) / 2 - (kvartil(TOK[w[2]]) + kvartil(TOK[w[3]])) / 2) > 0.6: continue
        if zdroj == "dvojce":
            cis = [round(max(0.0, min(1.0, (o[0] + 3) / 7)), 2), round(max(0.0, min(1.0, (o[1] + 3) / 7)), 2)]
            label = "A" if o[0] > o[1] else "B"
        else:
            cis = [round(float(Cv[pk[0][0], pk[0][1]]), 2), round(float(Cv[pk[1][0], pk[1][1]]), 2)]
            label = "A" if cis[0] > cis[1] else "B"
        if g.random() < 0.5:
            w = w[2:] + w[:2]; cis = [cis[1], cis[0]]; label = "B" if label == "A" else "A"
        vyuzite |= {pk[0], pk[1]}
        R.append({"mluvci": {"A": "User", "B": "Model"}, "typ": typ,
                  "zA": float(z[0]), "zB": float(z[1]), "oA": float(o[0]), "oB": float(o[1]),
                  "messages": [
                      {"role": "user", "content": Q.format(a1=w[0], a2=w[1], b1=w[2], b2=w[3])},
                      {"role": "assistant", "content": f"A: {cis[0]:.2f} B: {cis[1]:.2f}. Answer: {label}"}]})
    return R

for zdroj, prik in (("vlastni", ""), ("dvojce", "DVOJCE_")):
    vyuzite = set()
    for st, (lo, hi, n) in enumerate([(4, 10, 4000), (2, 4, 6000), (1.2, 2, 10000)]):
        R = sestav(TR, lo, hi, n, zdroj, f"S{st + 1}")
        fn = f"TRENINK_V3_{prik}S{st + 1}.jsonl"
        (TU / fn).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in R) + "\n", encoding="utf-8")
        lA = sum(r["messages"][1]["content"].endswith("Answer: A") for r in R)
        print(f"{fn}: {len(R)} položek, label A {100 * lA / max(len(R), 1):.0f} %", flush=True)
    R = sestav(ZK, 1.2, 10, 300, zdroj, "ZKOUSKA")
    fn = f"ZKOUSKA_V3_{'DVOJCE' if zdroj == 'dvojce' else 'VLASTNI'}.jsonl"
    (TU / fn).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in R) + "\n", encoding="utf-8")
    lA = sum(r["messages"][1]["content"].endswith("Answer: A") for r in R)
    print(f"{fn}: {len(R)} položek, label A {100 * lA / max(len(R), 1):.0f} %", flush=True)
print("HOTOVO", flush=True)
