# -*- coding: utf-8 -*-
"""Cítí, nebo počítá? (Ashi 16. 11., nástřel; předěláno po upozornění Lise: stejnoměrný posun position_ids je u RoPE neviditelný, nic nerozhoduje).
Naučená Gemma 12B (kontext-odhad-12b-s23), dva testy:
(B, hlavní) Stejný počet slov, různá tokenizace: 3 druhy textu, (běžná angl. slova ~1 token/slovo), (vzácná a dlouhá slova, víc tokenů/slovo), (čísla 4–6 cifer, cifra = token);
    počty slov voleny tak, aby tokeny ležely v rozsahu učení (do 1800). Odhad se porovná s tokeny a se slovy: kterou proměnnou sleduje (log-log regrese, R²).
(A, doplněk) Posun jen textu: BOS na pozici 0, zbytek posunut o +500 (změní se vzdálenost od BOS). Nulový výsledek není důkaz. Rozbitý výstup = selhání, ne nález.
Výstup POZICE.json."""
import sys, json, re, math, random, pathlib, statistics as st, torch
sys.path.insert(0, "/mnt/a/AI revolution/Blecha/wsl")
from spolecne import load, bos_ids
from peft import PeftModel
K = pathlib.Path(__file__).resolve().parent; B_ = pathlib.Path("/mnt/a/AI revolution/Blecha")
tok, m = load("/mnt/d/AI revolution/Blecha-modely/modely/google__gemma-4-12B")
m = PeftModel.from_pretrained(m, str(B_ / "lora/kontext-odhad-12b-s23")); m.eval()
NL = tok("\n", add_special_tokens=False)["input_ids"]; Q = "How many tokens are in the text above?"
def ntok(t): return len(tok(t, add_special_tokens=False)["input_ids"])
def odhad(prompt, posun_textu=0):
    ids = bos_ids(tok, prompt); n0 = len(ids)
    for _ in range(8):
        x = torch.tensor([ids], device=m.device); pos = torch.arange(len(ids), device=m.device)
        if posun_textu: pos = torch.where(pos > 0, pos + posun_textu, pos)
        with torch.no_grad(): lg = m(input_ids=x, position_ids=pos.unsqueeze(0), logits_to_keep=1).logits[0, -1]
        t = int(lg.argmax())
        if t in NL or t == tok.eos_token_id: break
        ids.append(t)
    s = tok.decode(ids[n0:]); n = re.search(r"\d+", s.replace(",", "").replace(" ", ""))
    return int(n.group(0)) if n else None
# slovníky: běžná (1 token s mezerou) a vzácná (≥ 3 tokeny) slova z učicích textů
g = random.Random(11); slova = set()
for l in open(K / "TRENINK_KRATKE.jsonl", encoding="utf-8"):
    for w in re.findall(r"[A-Za-z]{3,14}", json.loads(l)["messages"][0]["content"]): slova.add(w.lower())
    if len(slova) > 40000: break
bezne = [w for w in slova if ntok(" " + w) == 1]; vzacne = [w for w in slova if ntok(" " + w) >= 3]
def text(druh, n):
    if druh == "bezne": ws = [g.choice(bezne) for _ in range(n)]
    elif druh == "vzacne": ws = [g.choice(vzacne) for _ in range(n)]
    else: ws = [str(g.randint(1000, 999999)) for _ in range(n)]
    return " ".join(ws).capitalize() + "."
POC = {"bezne": [150, 300, 500, 800, 1200], "vzacne": [60, 120, 200, 320, 450], "cisla": [40, 80, 140, 220, 320]}
B = []
for druh, ns in POC.items():
    for n in ns:
        for k in range(2):
            t = text(druh, n); nt = ntok(t)
            if nt > 1800: continue
            e = odhad(f"User: {t}\n\n{Q}\nModel:")
            B.append({"druh": druh, "slov": n, "tokenu": nt, "odhad": e}); print(druh, n, nt, e, flush=True)
ok = [b for b in B if b["odhad"]]
def r2(x, y):
    mx, my = st.mean(x), st.mean(y); sxy = sum((a - mx) * (b - my) for a, b in zip(x, y)); sxx = sum((a - mx) ** 2 for a in x); syy = sum((b - my) ** 2 for b in y)
    return (sxy * sxy / (sxx * syy)) if sxx and syy else float("nan")
ly = [math.log(b["odhad"]) for b in ok]
souhrnB = {"n": len(ok), "R2_tokeny": r2([math.log(b["tokenu"]) for b in ok], ly), "R2_slova": r2([math.log(b["slov"]) for b in ok], ly),
           "medián_odhad_ku_tokenum_po_druzich": {d: st.median(b["odhad"] / b["tokenu"] for b in ok if b["druh"] == d) for d in POC if any(b["druh"] == d for b in ok)},
           "medián_odhad_ku_slovum_po_druzich": {d: st.median(b["odhad"] / b["slov"] for b in ok if b["druh"] == d) for d in POC if any(b["druh"] == d for b in ok)}}
print("SOUHRN B", souhrnB, flush=True)
R = [json.loads(l) for l in open(K / "TEST_ROZSAH.jsonl", encoding="utf-8")]
R = [r for r in R if r["druh"] == "tokens" and 150 <= r["tokenu"] <= 1200][:20]; A = []
for r in R:
    t, q = r["messages"][0]["content"].rsplit("\n\n", 1); p = f"User: {t}\n\n{q}\nModel:"
    A.append({"pravda": r["tokenu"], "normal": odhad(p), "posun_500": odhad(p, 500)}); print("A", A[-1], flush=True)
okA = [a for a in A if a["normal"] and a["posun_500"]]
souhrnA = {"n": len(okA), "medián_rozdil": st.median(a["posun_500"] - a["normal"] for a in okA) if okA else None, "poznamka": "nulový rozdíl u RoPE není důkaz počítání textu"}
print("SOUHRN A", souhrnA, flush=True)
(K / "POZICE.json").write_text(json.dumps({"B_tokenizace": {"souhrn": souhrnB, "polozky": B}, "A_posun_textu": {"souhrn": souhrnA, "polozky": A}}, ensure_ascii=False, indent=1), encoding="utf-8")
