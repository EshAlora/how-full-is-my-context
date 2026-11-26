# -*- coding: utf-8 -*-
"""Délka zevnitř na CIZÍCH base modelech (Fable přes Ashi 20. 11.: „mají ji všechny, jen ji neumí vyslovit?“). Bez učení.
Na STEJNÉM modelu dvě věci: (1) zeptat se slovy („How many tokens are in the text above?“, greedy, první číslo) na 120 testovacích textech,
(2) sonda: stav posledního tokenu textu a posledního tokenu za otázkou, všechny vrstvy, ridge na log(tokenů), vrstva a alfa z validace.
Kontrola obsahem (průměr vrstvy 0), zamíchané štítky, rozsekané texty (dvojice znaků) jen na konci textu.
Délky ve VLASTNÍCH tokenech modelu. python k13_cizi.py <adresář> <jméno> → CIZI_<jméno>.json"""
import os, sys, json, re, random, pathlib, torch, numpy as np
sys.path.insert(0, "/mnt/a/AI revolution/Blecha/wsl")
from spolecne import load, bos_ids
K = pathlib.Path(__file__).resolve().parent; MD, JM = sys.argv[1], sys.argv[2]
tok, m = load(MD); m.eval(); MAXTOK = int(os.environ.get("MAXTOK", "1800"))   # 20. 11.: Gemma 31B s 1800 přetekla paměť karty
R = [json.loads(l) for l in open(K / "TRENINK.jsonl", encoding="utf-8")]
T = []
for r in R:
    text = r["messages"][0]["content"].rsplit("\n\n", 1)[0].strip(); ids = tok(text, add_special_tokens=False)["input_ids"]
    if 50 <= len(ids) <= MAXTOK: T.append(ids)
random.seed(7); random.shuffle(T); T = T[:600]
PRE = bos_ids(tok, "User: "); OT = tok("\n\nHow many tokens are in the text above?\nModel:", add_special_tokens=False)["input_ids"]
NL = set(tok("\n", add_special_tokens=False)["input_ids"])
def rozsekej(text):   # slova na kousky po 2 znacích přes tokenizér (obecně, bez znalosti slovníku)
    ids = []
    for w in re.findall(r" ?\S+|\s", text):
        if not w.strip(): ids += tok(w, add_special_tokens=False)["input_ids"]; continue
        mez = w.startswith(" "); s = w[1:] if mez else w
        for i in range(0, len(s), 2): ids += tok(((" " if (mez and i == 0) else "") + s[i:i + 2]), add_special_tokens=False)["input_ids"]
    return ids
def pruchod(ids):
    x = torch.tensor([PRE + ids + OT], device=m.device); i_text = len(PRE) + len(ids) - 1
    with torch.no_grad(): o = m(input_ids=x, output_hidden_states=True, logits_to_keep=1)
    h = o.hidden_states
    r = (torch.stack([v[0, i_text] for v in h]).float().cpu(), torch.stack([v[0, -1] for v in h]).float().cpu(), h[0][0, len(PRE):i_text + 1].float().mean(0).cpu())
    del o, h; torch.cuda.empty_cache(); return r
def slovy(ids):
    v = list(PRE + ids + OT); n0 = len(v)
    for _ in range(12):
        with torch.no_grad(): t = int(m(input_ids=torch.tensor([v], device=m.device), logits_to_keep=1).logits[0, -1].argmax())
        if t in NL or t == tok.eos_token_id: break
        v.append(t)
    s = tok.decode(v[n0:]); n = re.search(r"\d[\d,]*", s)
    try: return s.strip()[:40], (int(n.group(0).replace(",", "")) if n else None)
    except ValueError: return s.strip()[:40], None
Ht, Hq, E0 = [], [], []
for k, ids in enumerate(T):
    a, b, c = pruchod(ids); Ht.append(a); Hq.append(b); E0.append(c)
    if (k + 1) % 50 == 0: print("stavy", k + 1, "/", len(T), flush=True)
Ht, Hq, E0 = torch.stack(Ht).numpy(), torch.stack(Hq).numpy(), torch.stack(E0).numpy()
SL = []
for k, ids in enumerate(T[480:]):
    s, v = slovy(ids); SL.append({"pravda": len(ids), "odhad": v, "vystup": s})
    if (k + 1) % 40 == 0: print("slovy", k + 1, "/ 120", flush=True)
ROZ = []
for ids in T[480:540]:
    r_ids = rozsekej(tok.decode(ids))
    if len(r_ids) <= MAXTOK and len(r_ids) > len(ids) * 1.3: a, _, _ = pruchod(r_ids); ROZ.append((len(ids), len(r_ids), a.numpy()))
print("rozsekané", len(ROZ), flush=True)
y = np.log(np.array([len(t) for t in T], dtype=np.float64)); itr, iva, ite = np.arange(360), np.arange(360, 480), np.arange(480, 600)
def ridge(X, yy, alfa):
    mu, sd = X.mean(0), X.std(0) + 1e-5; Z = (X - mu) / sd; ym = yy.mean()
    w = Z.T @ np.linalg.solve(Z @ Z.T + alfa * np.eye(Z.shape[0]), yy - ym)
    return lambda Xn: ((Xn - mu) / sd) @ w + ym
def chyba(p, yy): return float(np.median(np.abs(np.exp(p - yy) - 1)))
def r2(p, yy): return float(1 - ((p - yy) ** 2).sum() / ((yy - yy.mean()) ** 2).sum())
ALFY = [1e1, 1e2, 1e3, 1e4, 1e5]; trva = np.concatenate([itr, iva])
VYS = {"model": JM, "adresar": MD, "n": len(T), "vrstev": int(Ht.shape[1] - 1)}
for poz, H in (("konec_textu", Ht), ("za_otazkou", Hq)):
    rad = []
    for L in range(H.shape[1]):
        b = min(((chyba(ridge(H[itr, L], y[itr], a)(H[iva, L]), y[iva]), a) for a in ALFY)); rad.append({"vrstva": L, "val_chyba": round(b[0], 3), "alfa": b[1]})
    nb = min(rad, key=lambda r: r["val_chyba"]); L, a = nb["vrstva"], nb["alfa"]; f = ridge(H[trva, L], y[trva], a); p = f(H[ite, L])
    sh = ridge(H[trva, L], np.random.default_rng(1).permutation(y[trva]), a)(H[ite, L])
    d = {"vrstva_z_validace": L, "alfa": a, "test_chyba_median": round(chyba(p, y[ite]), 3), "test_r2": round(r2(p, y[ite]), 3), "zamichane_chyba": round(chyba(sh, y[ite]), 3), "po_vrstvach": rad}
    if poz == "konec_textu" and ROZ:
        pr = np.exp(f(np.stack([x[2][L] for x in ROZ])))
        d["rozsekane_D"] = {"n": len(ROZ), "cteni_ku_podanym": round(float(np.median([pr[i] / ROZ[i][1] for i in range(len(ROZ))])), 3),
                            "cteni_ku_kanonickym": round(float(np.median([pr[i] / ROZ[i][0] for i in range(len(ROZ))])), 3),
                            "podanych_ku_kanonickym": round(float(np.median([x[1] / x[0] for x in ROZ])), 3)}
    VYS[poz] = d
a = min(((chyba(ridge(E0[itr], y[itr], a)(E0[iva]), y[iva]), a) for a in ALFY))[1]; pe = ridge(E0[trva], y[trva], a)(E0[ite])
VYS["kontrola_obsah_vrstva0"] = {"test_chyba_median": round(chyba(pe, y[ite]), 3), "test_r2": round(r2(pe, y[ite]), 3)}
ok = [x for x in SL if x["odhad"]]; e = [abs(x["odhad"] - x["pravda"]) / x["pravda"] for x in ok]
def sp(a_, b_):
    ra, rb = np.argsort(np.argsort(a_)), np.argsort(np.argsort(b_)); return float(np.corrcoef(ra, rb)[0, 1])
VYS["slovy"] = {"n": len(SL), "s_cislem": len(ok), "medián_chyby": round(float(np.median(e)), 3) if e else None,
                "spearman": round(sp([x["odhad"] for x in ok], [x["pravda"] for x in ok]), 3) if len(ok) > 5 else None,
                "median_pomeru": round(float(np.median([x["odhad"] / x["pravda"] for x in ok])), 3) if ok else None, "ukazky": SL[:15]}
(K / f"CIZI_{JM}.json").write_text(json.dumps(VYS, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk not in ("po_vrstvach", "ukazky")} if isinstance(v, dict) else v) for k, v in VYS.items()}, ensure_ascii=False), flush=True); print("HOTOVO", flush=True)
