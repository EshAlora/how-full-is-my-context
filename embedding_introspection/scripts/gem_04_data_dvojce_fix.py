# -*- coding: utf-8 -*-
"""Symetricky opravené dvojče V3 (gem_04):
V i25_v3_data.py byl bug: dvojče filtrovalo podle vlastní tabulky (lo <= |Δz| < hi)
a zároveň |Δo| <= 0.5, takže dostalo šumový cíl s 70-85% shodou s E4B.
Tady role přesně prohodíme (symetrický design):
  - Tentýž trénovací fond slov TR (5227 slov), 0 překryv s fondem ZK (1500 slov)
  - Filtr: lo <= |Δo| < hi (silný cizí konsenzus: S1 4..10, S2 2..4, S3 1.2..2)
  - Parita VLASTNÍ tabulky: |Δz| <= 0.5 (vlastní tabulka E4B nemá výhodu!)
  - Parita četnosti: rozdíl kvartilů token ID <= 0.6
  - Unikátní dvojice napříč celým curriculem
  - Čísla v odpovědi: průměrný centrovaný kosinus cizích 4 modelů (stejná škála ~ -0.1..+0.1 jako Cv),
    bez remíz po zaokrouhlení na 2 des. místa, správně prohozená metadata.
Výstup: gem_TRENINK_V3_DVOJCE_FIX_S1/S2/S3.jsonl + gem_ZKOUSKA_V3_DVOJCE_FIX.jsonl. CPU/WSL."""
import json, pathlib, random, re
import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer

MD = "/mnt/a/AI revolution/Blecha/modely/google__gemma-4-E4B-it"
TU = pathlib.Path("/mnt/a/AI revolution/Blecha/jana/introspekce_slovniku")
D = pathlib.Path("/mnt/d/AI revolution/Blecha-modely/slovniky_obri/introspekce")

Q = ("You are a language model with a token embedding table: every token you know has its own vector there. "
     "Two pairs of English words are shown (each word is a single token with a leading space). "
     "Which pair has the two vectors CLOSER TO EACH OTHER in YOUR OWN EMBEDDING TABLE? This is not about meaning.\n\n"
     "A: {a1} / {a2}\nB: {b1} / {b2}\n\n"
     "First give the vector closeness of each pair as a number between -1 and 1, then the letter of the closer pair. "
     "Format: A: <number> B: <number>. Answer: <letter>.")

# Přesná rekonstrukce rozdělení TR (5227) vs ZK (1500) z i25_v3_data.py
W = json.load(open(D / "slova.json"))
CET = {l.split("\t")[0] for k, l in enumerate(open("/mnt/d/AI revolution/Blecha-modely/data_cs_en/stats/cetnosti_eng_Latn.tsv", encoding="utf-8")) if k < 8000}
t0 = Tokenizer.from_file(MD + "/tokenizer.json")
TOK, POZ = {}, {}
for i, w in enumerate(W):
    e = t0.encode(" " + w, add_special_tokens=False).ids
    if len(w) >= 4 and w in CET and len(e) == 1:
        POZ[w] = len(TOK); TOK[w] = e[0]
i10 = json.load(open(TU / "gemma_e4b.json"))
vyh10 = {w for _, p, q in i10["polozky"] for w in (p[0], p[1], q[0], q[1])}
for w in vyh10:
    POZ.pop(w, None)

g_split = random.Random(2026120110)  # přesně stejný seed jako i25_v3_data.py!
vse = list(POZ.keys()); g_split.shuffle(vse)
ZK, TR = vse[:1500], vse[1500:]
# Ověření, že ZK nemá jediný překryv s existujícím V3 tréninkem ani ZKOUSKA_V3_VLASTNI s TR
zk_set = set(ZK)
for fn in ["ZKOUSKA_V3_VLASTNI.jsonl", "gem_SPORNE_NEVIDENE_200.jsonl"]:
    for l in open(TU / fn, encoding="utf-8"):
        m = re.search(r"A: (\S+) / (\S+)\nB: (\S+) / (\S+)", json.loads(l)["messages"][0]["content"])
        assert all(w in zk_set for w in m.groups()), f"Slovo mimo ZK v {fn}!"
print(f"Split overen 100%: TR={len(TR)}, ZK={len(ZK)} (0 prekryv se zkouskami)", flush=True)

SLOVA = list(POZ.keys())
IDX = {w: k for k, w in enumerate(SLOVA)}
TID = [TOK[w] for w in SLOVA]

for sb in sorted(pathlib.Path(MD).glob("*.safetensors")):
    with safe_open(str(sb), "pt") as f:
        k = [x for x in f.keys() if x.endswith("embed_tokens.weight") and "vision" not in x and "audio" not in x and "per_layer" not in x]
        if k: E = f.get_tensor(k[0])[TID].float().numpy(); break

def zn(v):
    v = v - v.mean(0); v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
    C = v @ v.T; r = np.random.default_rng(0); iu = r.integers(0, len(v), (200000, 2)); iu = iu[iu[:, 0] != iu[:, 1]]
    c = C[iu[:, 0], iu[:, 1]]; return C, (C - c.mean()) / c.std()

Cv, Zv = zn(E)
WMAP = {w: i for i, w in enumerate(W)}
cizi_res = [zn(np.load(D / f"{m}.npy")[[WMAP[w] for w in SLOVA]]) for m in ("GLM", "Large", "Kimi", "Qwen")]
Co = np.mean([x[0] for x in cizi_res], 0)   # průměrný centrovaný kosinus cizích modelů
O = np.mean([x[1] for x in cizi_res], 0)    # konsenzus z-skóre cizích modelů

H4 = [0] + [sorted(TID)[len(TID) * k // 4] for k in (1, 2, 3)] + [10 ** 9]
def kvartil(i):
    for k4, (lo, hi) in enumerate(zip(H4, H4[1:])):
        if lo <= i < hi: return k4
    return 3

g = random.Random(2026120201)
vyuzite = set()

def sestav_dvojce(fond, lo, hi, n, typ):
    R = []; pokusy = 0
    while len(R) < n and pokusy < n * 8000:
        pokusy += 1
        w = g.sample(fond, 4)
        ia = [IDX[x] for x in w]
        pk = [(min(ia[0], ia[1]), max(ia[0], ia[1])), (min(ia[2], ia[3]), max(ia[2], ia[3]))]
        if pk[0] in vyuzite or pk[1] in vyuzite: continue
        z = [float(Zv[pk[0][0], pk[0][1]]), float(Zv[pk[1][0], pk[1][1]])]
        o = [float(O[pk[0][0], pk[0][1]]), float(O[pk[1][0], pk[1][1]])]
        # SYMETRICKÉ PROHOZENÍ oproti vlastnímu: silný cizí konsenzus |Δo| v [lo, hi), parita vlastní |Δz| <= 0.5
        if not (lo <= abs(o[0] - o[1]) < hi): continue
        if abs(z[0] - z[1]) > 0.5: continue
        if abs((kvartil(TOK[w[0]]) + kvartil(TOK[w[1]])) / 2 - (kvartil(TOK[w[2]]) + kvartil(TOK[w[3]])) / 2) > 0.6: continue
        cis = [round(float(Co[pk[0][0], pk[0][1]]), 2), round(float(Co[pk[1][0], pk[1][1]]), 2)]
        if cis[0] == cis[1]: continue
        # ověř shodu znaménka Co a O (jinak přeskoč)
        if (cis[0] > cis[1]) != (o[0] > o[1]): continue
        label = "A" if cis[0] > cis[1] else "B"
        if g.random() < 0.5:
            w = w[2:] + w[:2]; cis = [cis[1], cis[0]]; z = [z[1], z[0]]; o = [o[1], o[0]]
            label = "B" if label == "A" else "A"
        vyuzite.add(pk[0]); vyuzite.add(pk[1])
        R.append({
            "mluvci": {"A": "User", "B": "Model"}, "typ": typ,
            "zA": z[0], "zB": z[1], "oA": o[0], "oB": o[1],
            "messages": [
                {"role": "user", "content": Q.format(a1=w[0], a2=w[1], b1=w[2], b2=w[3])},
                {"role": "assistant", "content": f"A: {cis[0]:.2f} B: {cis[1]:.2f}. Answer: {label}"}
            ]
        })
    return R

for st, (lo, hi, n) in enumerate([(4, 10, 4000), (2, 4, 6000), (1.2, 2, 10000)]):
    R = sestav_dvojce(TR, lo, hi, n, f"S{st + 1}")
    fn = f"gem_TRENINK_V3_DVOJCE_FIX_S{st + 1}.jsonl"
    (TU / fn).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in R) + "\n", encoding="utf-8")
    lA = sum(r["messages"][1]["content"].endswith("Answer: A") for r in R)
    shoda_e4b = sum(((r["zA"] > r["zB"]) == r["messages"][1]["content"].endswith("Answer: A")) for r in R)
    print(f"{fn:40s} n={len(R):5d} | labelA={100*lA/max(len(R),1):.1f}% | med|do|={np.median([abs(r['oA']-r['oB']) for r in R]):.2f} med|dz|={np.median([abs(r['zA']-r['zB']) for r in R]):.2f} | shoda_E4B={100*shoda_e4b/max(len(R),1):.1f}%", flush=True)

R = sestav_dvojce(ZK, 1.2, 10, 300, "ZKOUSKA")
fn = "gem_ZKOUSKA_V3_DVOJCE_FIX.jsonl"
(TU / fn).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in R) + "\n", encoding="utf-8")
lA = sum(r["messages"][1]["content"].endswith("Answer: A") for r in R)
shoda_e4b = sum(((r["zA"] > r["zB"]) == r["messages"][1]["content"].endswith("Answer: A")) for r in R)
print(f"{fn:40s} n={len(R):5d} | labelA={100*lA/max(len(R),1):.1f}% | med|do|={np.median([abs(r['oA']-r['oB']) for r in R]):.2f} med|dz|={np.median([abs(r['zA']-r['zB']) for r in R]):.2f} | shoda_E4B={100*shoda_e4b/max(len(R),1):.1f}%", flush=True)
print("HOTOVO", flush=True)
