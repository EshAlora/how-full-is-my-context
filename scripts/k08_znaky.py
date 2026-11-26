# -*- coding: utf-8 -*-
"""Tokeny, slova, nebo znaky? (Lise 17. 11.) Doplněk k07 (tam se nezapsaly znaky a texty). Naučená Gemma 12B, 4 druhy textu:
běžná krátká slova (1 token), DLOUHÁ běžná slova (≥ 9 písmen, 1 token: hodně znaků, málo tokenů), vzácná slova (≥ 3 tokeny), čísla (cifra = token).
Ukládá text, slova, znaky, tokeny, odhad. R² log(odhad) zvlášť pro tokeny, slova, znaky; regrese na tokeny + znaky naráz; parciální korelace. Výstup ZNAKY.json."""
import sys, json, re, math, random, pathlib, statistics as st, torch, numpy as np
sys.path.insert(0, "/mnt/a/AI revolution/Blecha/wsl")
from spolecne import load, bos_ids
from peft import PeftModel
K = pathlib.Path(__file__).resolve().parent; B_ = pathlib.Path("/mnt/a/AI revolution/Blecha")
tok, m = load("/mnt/d/AI revolution/Blecha-modely/modely/google__gemma-4-12B")
m = PeftModel.from_pretrained(m, str(B_ / "lora/kontext-odhad-12b-s23")); m.eval()
NL = tok("\n", add_special_tokens=False)["input_ids"]; Q = "How many tokens are in the text above?"
def ntok(t): return len(tok(t, add_special_tokens=False)["input_ids"])
def odhad(prompt):
    ids = bos_ids(tok, prompt); n0 = len(ids)
    for _ in range(8):
        with torch.no_grad(): lg = m(input_ids=torch.tensor([ids], device=m.device), logits_to_keep=1).logits[0, -1]
        t = int(lg.argmax())
        if t in NL or t == tok.eos_token_id: break
        ids.append(t)
    n = re.search(r"\d+", tok.decode(ids[n0:]).replace(",", "").replace(" ", ""))
    return int(n.group(0)) if n else None
g = random.Random(11); slova = set()
for l in open(K / "TRENINK_KRATKE.jsonl", encoding="utf-8"):
    for w in re.findall(r"[A-Za-z]{3,16}", json.loads(l)["messages"][0]["content"]): slova.add(w.lower())
    if len(slova) > 40000: break
slova = sorted(slova)
kratka = [w for w in slova if len(w) <= 5 and ntok(" " + w) == 1]; dlouha = [w for w in slova if len(w) >= 9 and ntok(" " + w) == 1]
vzacne = [w for w in slova if ntok(" " + w) >= 3]
print("slovníky:", len(kratka), len(dlouha), len(vzacne), flush=True)
def text(druh, n):
    if druh == "cisla": ws = [str(g.randint(1000, 999999)) for _ in range(n)]
    else: ws = [g.choice({"kratka": kratka, "dlouha": dlouha, "vzacne": vzacne}[druh]) for _ in range(n)]
    return " ".join(ws).capitalize() + "."
POC = {"kratka": [150, 300, 500, 800, 1200], "dlouha": [150, 300, 500, 800, 1200], "vzacne": [60, 120, 200, 320, 450], "cisla": [40, 80, 140, 220, 320]}
B = []
for druh, ns in POC.items():
    for n in ns:
        for k in range(2):
            t = text(druh, n); nt = ntok(t)
            if nt > 1800: continue
            e = odhad(f"User: {t}\n\n{Q}\nModel:")
            B.append({"druh": druh, "slov": n, "znaku": len(t), "tokenu": nt, "odhad": e, "text": t}); print(druh, n, len(t), nt, e, flush=True)
ok = [b for b in B if b["odhad"]]
y = np.log([b["odhad"] for b in ok]); X = {k: np.log([b[k] for b in ok]) for k in ("tokenu", "slov", "znaku")}
def r2(cols):
    A = np.c_[[X[c] for c in cols]].T if cols else np.zeros((len(y), 0)); A = np.c_[A, np.ones(len(y))]
    w, *_ = np.linalg.lstsq(A, y, rcond=None); res = y - A @ w; return 1 - res @ res / ((y - y.mean()) @ (y - y.mean())), w
def parc(a, b, c):   # parciální korelace a~y po odečtení c
    ra = X[a] - np.c_[X[c], np.ones(len(y))] @ np.linalg.lstsq(np.c_[X[c], np.ones(len(y))], X[a], rcond=None)[0]
    ry = y - np.c_[X[c], np.ones(len(y))] @ np.linalg.lstsq(np.c_[X[c], np.ones(len(y))], y, rcond=None)[0]
    return float(np.corrcoef(ra, ry)[0, 1])
s = {"n": len(ok), "R2_tokeny": float(r2(["tokenu"])[0]), "R2_slova": float(r2(["slov"])[0]), "R2_znaky": float(r2(["znaku"])[0]),
     "R2_tokeny_plus_znaky": float(r2(["tokenu", "znaku"])[0]), "koef_tokeny_plus_znaky": [float(v) for v in r2(["tokenu", "znaku"])[1]],
     "parcialni_tokeny_bez_znaku": parc("tokenu", None, "znaku"), "parcialni_znaky_bez_tokenu": parc("znaku", None, "tokenu"),
     "median_po_druzich": {d: {"odhad/tokeny": st.median(b["odhad"] / b["tokenu"] for b in ok if b["druh"] == d), "odhad/slova": st.median(b["odhad"] / b["slov"] for b in ok if b["druh"] == d),
                              "odhad/znaky": st.median(b["odhad"] / b["znaku"] for b in ok if b["druh"] == d)} for d in POC if any(b["druh"] == d for b in ok)}}
print("SOUHRN", json.dumps(s, ensure_ascii=False), flush=True)
(K / "ZNAKY.json").write_text(json.dumps({"souhrn": s, "polozky": B}, ensure_ascii=False, indent=1), encoding="utf-8")
