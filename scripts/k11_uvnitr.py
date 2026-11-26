# -*- coding: utf-8 -*-
"""Jak Gemma 12B „cítí“ délku zevnitř (Ashi 20. 11.: „umím zjistit zevnitř jak přesně to cítí?“ → „jo, zařaď to potom“).
Krok 1 (sonda po vrstvách): stav posledního tokenu TEXTU a posledního tokenu za otázkou („Model:“), všechny vrstvy, základ × naučená (kontext-odhad-12b-s23).
  Ridge na log(tokenů), alfa a vrstva z validace, test jen změřit. Kontroly: vrstva 0 průměrem přes text (obsah bez pozice), zamíchané štítky.
  Rozsekané texty (dvojice / jednotlivé znaky, dekódováno stejně): co sonda z nejlepší vrstvy přečte, poměr k podaným × kanonickým tokenům.
Krok 2 (přesýpací hodiny): podíl pozornosti posledního tokenu na <bos> v každé hlavě (texty do 1000 tokenů); Spearman s log(délky).
  Gemma má posuvné okno 1024 ve většině vrstev, typ vrstvy se zapisuje.
Výstup UVNITR.json, aktivace (float16) na D:. python k11_uvnitr.py (WSL, přes beh_hlidany)."""
import sys, json, re, random, pathlib, torch, numpy as np
sys.path.insert(0, "/mnt/a/AI revolution/Blecha/wsl")
from spolecne import load, bos_ids
from peft import PeftModel
K = pathlib.Path(__file__).resolve().parent; B_ = pathlib.Path("/mnt/a/AI revolution/Blecha")
MD = "/mnt/d/AI revolution/Blecha-modely/modely/google__gemma-4-12B"
tok, base = load(MD)
m = PeftModel.from_pretrained(base, str(B_ / "lora/kontext-odhad-12b-s23")); m.eval()
cfg = json.load(open(MD + "/config.json", encoding="utf-8")); tc = cfg.get("text_config", cfg); TYPY = tc.get("layer_types")
V = tok.get_vocab()
def kusy(slovo, n):
    ids = []; mez = slovo.startswith(" "); s = slovo[1:] if mez else slovo
    for i in range(0, len(s), n):
        p = s[i:i + n]; kandidat = ("▁" + p) if (mez and i == 0) else p
        if kandidat in V: ids.append(V[kandidat])
        else: ids += tok(((" " if (mez and i == 0) else "") + p), add_special_tokens=False)["input_ids"]
    return ids
def rozsekej(text, n):
    ids = []
    for w in re.findall(r" ?\S+|\s", text): ids += kusy(w, n) if w.strip() else tok(w, add_special_tokens=False)["input_ids"]
    return ids
# data: učicí texty (kanonicky 50–1800 tokenů), 600 kusů; rozdělení 360 / 120 / 120
R = [json.loads(l) for l in open(K / "TRENINK.jsonl", encoding="utf-8")]
T = []
for r in R:
    text = r["messages"][0]["content"].rsplit("\n\n", 1)[0].strip(); ids = tok(text, add_special_tokens=False)["input_ids"]
    if 50 <= len(ids) <= 1800: T.append(ids)
random.seed(7); random.shuffle(T); T = T[:600]
PRE = bos_ids(tok, "User: "); OT = tok("\n\nHow many tokens are in the text above?\nModel:", add_special_tokens=False)["input_ids"]
ROZ = []   # 40 testovacích textů, rozsekané varianty do 1800 podaných
for ids in T[480:]:
    text = tok.decode(ids)
    for jm, n in (("D", 2), ("Z", 1)):
        r_ids = rozsekej(text, n)
        if tok.decode(r_ids) == tok.decode(ids) and len(r_ids) <= 1800: ROZ.append({"podminka": jm, "kanonickych": len(ids), "ids": r_ids})
    if len({(x["kanonickych"]) for x in ROZ}) >= 40: break
def pruchod(ids, s_pozornosti):
    vstup = PRE + ids + OT; i_text = len(PRE) + len(ids) - 1
    x = torch.tensor([vstup], device=m.device)
    with torch.no_grad(): o = m(input_ids=x, output_hidden_states=True, output_attentions=s_pozornosti, logits_to_keep=1)
    h = o.hidden_states
    Ht = torch.stack([v[0, i_text] for v in h]).half().cpu(); Hq = torch.stack([v[0, -1] for v in h]).half().cpu()
    E0 = h[0][0, len(PRE):i_text + 1].float().mean(0).half().cpu()
    A = None
    if s_pozornosti: A = torch.stack([a[0, :, -1, 0].float().cpu() for a in o.attentions])   # vrstvy × hlavy: podíl posledního tokenu na <bos>
    del o, h; torch.cuda.empty_cache()
    return Ht, Hq, E0, A
VYS = {"n": len(T), "typy_vrstev": TYPY, "modely": {}}
AKT = {}
for model_jm in ("zaklad", "uceny"):
    Ht, Hq, E0, A, iA = [], [], [], [], []
    for k, ids in enumerate(T):
        sp = len(ids) <= 1000
        with (m.disable_adapter() if model_jm == "zaklad" else torch.no_grad()):
            a, b, c, d = pruchod(ids, sp)
        Ht.append(a); Hq.append(b); E0.append(c)
        if d is not None: A.append(d); iA.append(k)
        if (k + 1) % 50 == 0: print(model_jm, "stavy", k + 1, "/", len(T), flush=True)
    Hr = []
    for z in ROZ:
        with (m.disable_adapter() if model_jm == "zaklad" else torch.no_grad()):
            a, b, _, _ = pruchod(z["ids"], False)
        Hr.append((a, b))
    print(model_jm, "rozsekané", len(Hr), flush=True)
    AKT[model_jm] = {"Ht": torch.stack(Ht), "Hq": torch.stack(Hq), "E0": torch.stack(E0), "A": torch.stack(A) if A else None, "iA": iA,
                     "Hr_t": torch.stack([x[0] for x in Hr]), "Hr_q": torch.stack([x[1] for x in Hr])}
y = np.log(np.array([len(t) for t in T], dtype=np.float64)); itr, iva, ite = np.arange(360), np.arange(360, 480), np.arange(480, 600)
def ridge(X, yy, alfa):
    mu, sd = X.mean(0), X.std(0) + 1e-5; Z = (X - mu) / sd; ym = yy.mean()
    w = np.linalg.solve(Z.T @ Z + alfa * np.eye(Z.shape[1]), Z.T @ (yy - ym)) if Z.shape[1] <= Z.shape[0] else Z.T @ np.linalg.solve(Z @ Z.T + alfa * np.eye(Z.shape[0]), yy - ym)
    return lambda Xn: ((Xn - mu) / sd) @ w + ym
def chyba(p, yy): return float(np.median(np.abs(np.exp(p - yy) - 1)))
def r2(p, yy): return float(1 - ((p - yy) ** 2).sum() / ((yy - yy.mean()) ** 2).sum())
ALFY = [1e1, 1e2, 1e3, 1e4, 1e5]
for model_jm, D in AKT.items():
    out = {}
    for poz, H in (("konec_textu", D["Ht"]), ("za_otazkou", D["Hq"])):
        H = H.float().numpy(); rad = []
        for L in range(H.shape[1]):
            best = min(((chyba(ridge(H[itr, L], y[itr], a)(H[iva, L]), y[iva]), a) for a in ALFY)); rad.append({"vrstva": L, "val_chyba": round(best[0], 3), "alfa": best[1]})
        nb = min(rad, key=lambda r: r["val_chyba"]); L, a = nb["vrstva"], nb["alfa"]
        trva = np.concatenate([itr, iva]); f = ridge(H[trva, L], y[trva], a); p = f(H[ite, L])
        sh = ridge(H[trva, L], np.random.default_rng(1).permutation(y[trva]), a)(H[ite, L])
        Hr = (D["Hr_t"] if poz == "konec_textu" else D["Hr_q"]).float().numpy()[:, L]; pr = np.exp(f(Hr))
        roz = {}
        for pm in ("D", "Z"):
            ii = [i for i, z in enumerate(ROZ) if z["podminka"] == pm]
            if ii: roz[pm] = {"n": len(ii), "cteni_ku_podanym": round(float(np.median([pr[i] / len(ROZ[i]["ids"]) for i in ii])), 3),
                              "cteni_ku_kanonickym": round(float(np.median([pr[i] / ROZ[i]["kanonickych"] for i in ii])), 3),
                              "podanych_ku_kanonickym": round(float(np.median([len(ROZ[i]["ids"]) / ROZ[i]["kanonickych"] for i in ii])), 3)}
        out[poz] = {"vrstva_z_validace": L, "alfa": a, "test_chyba_median": round(chyba(p, y[ite]), 3), "test_r2": round(r2(p, y[ite]), 3),
                    "zamichane_chyba": round(chyba(sh, y[ite]), 3), "rozsekane": roz, "po_vrstvach": rad}
    E = D["E0"].float().numpy(); a = min(((chyba(ridge(E[itr], y[itr], a)(E[iva]), y[iva]), a) for a in ALFY))[1]
    pe = ridge(E[np.concatenate([itr, iva])], y[np.concatenate([itr, iva])], a)(E[ite]); out["kontrola_obsah_vrstva0"] = {"test_chyba_median": round(chyba(pe, y[ite]), 3), "test_r2": round(r2(pe, y[ite]), 3)}
    if D["A"] is not None:
        A = D["A"].numpy(); ya = y[D["iA"]]
        def rank(v): return np.argsort(np.argsort(v)).astype(float)
        ry = rank(ya); hl = []
        for L in range(A.shape[1]):
            for h in range(A.shape[2]):
                v = A[:, L, h]
                if v.std() < 1e-9: continue
                rho = float(np.corrcoef(rank(v), ry)[0, 1]); hl.append({"vrstva": L, "hlava": h, "typ": (TYPY[L] if TYPY else None), "spearman": round(rho, 3), "prumer_podilu_bos": round(float(v.mean()), 4)})
        hl.sort(key=lambda r: -abs(r["spearman"]))
        out["presypaci_hodiny"] = {"n_textu": int(len(ya)), "nejsilnejsi_hlavy": hl[:25], "hlav_s_abs_rho_nad_0_8": sum(abs(r["spearman"]) > 0.8 for r in hl), "hlav_celkem": len(hl)}
    VYS["modely"][model_jm] = out
    print(model_jm, json.dumps({k: (v if not isinstance(v, dict) or "po_vrstvach" not in v else {kk: vv for kk, vv in v.items() if kk != "po_vrstvach"}) for k, v in out.items() if k != "presypaci_hodiny"}, ensure_ascii=False), flush=True)
(K / "UVNITR.json").write_text(json.dumps(VYS, ensure_ascii=False, indent=1), encoding="utf-8")
cil = pathlib.Path("/mnt/d/AI revolution/Blecha-modely/kontext_odhad"); cil.mkdir(parents=True, exist_ok=True)
torch.save({"AKT": AKT, "delky": [len(t) for t in T], "rozsekane": [{k: v for k, v in z.items()} for z in ROZ]}, cil / "aktivace_uvnitr.pt")
print("HOTOVO", flush=True)
