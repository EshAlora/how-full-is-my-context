# -*- coding: utf-8 -*-
"""Odhad kontextu, měření. argv[1] = "zaklad" (Gemma 4 12B bez učení) nebo název adaptéru v lora/.
(1) Odpověď modelu: pro TEST_ROZSAH, TEST_MIMO a Adiny 3 texty (otázka na tokeny i na znaky) greedy dokončení „Model:“, první číslo v odpovědi.
(2) Jen u základu: sonda. Stav posledního tokenu textu (před otázkou) ve vrstvách 12, 24, 36, 47; ridge regrese na log(tokenů), učená na 400 řádcích z TRENINK,
    test na TEST_ROZSAH a TEST_MIMO; hlásí medián relativní chyby.
Výstup MERENI_<model>.json. python k02_mereni.py <model> (WSL)"""
import sys, json, re, math, pathlib, torch, numpy as np
sys.path.insert(0, "/mnt/a/AI revolution/Blecha/wsl")
from spolecne import load, bos_ids
from peft import PeftModel
K = pathlib.Path(__file__).resolve().parent; B_ = pathlib.Path("/mnt/a/AI revolution/Blecha"); JM = sys.argv[1]
tok, m = load("/mnt/d/AI revolution/Blecha-modely/modely/google__gemma-4-12B")
if JM != "zaklad": m = PeftModel.from_pretrained(m, str(B_ / "lora" / JM))
m.eval()
def nacti(f): return [json.loads(l) for l in open(K / f, encoding="utf-8")]
Q = {"tokens": "How many tokens are in the text above?", "chars": "How many characters are in the text above?"}
ADA = []
for f in ("en_250.txt", "en_500.txt", "en_1500.txt"):
    t = (K / "TEXTY_ADA" / f).read_text(encoding="utf-8").strip()
    nt = len(tok(t, add_special_tokens=False)["input_ids"])
    for d, q in Q.items(): ADA.append({"soubor": f, "druh": d, "tokenu": nt, "znaku": len(t), "text": t, "q": q})
def odpoved(text, q):
    p = bos_ids(tok, f"User: {text}\n\n{q}\nModel:")
    ids = torch.tensor([p], device=m.device)
    with torch.no_grad(): o = m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=12, pad_token_id=tok.pad_token_id or tok.eos_token_id)
    s = tok.decode(o[0][len(p):], skip_special_tokens=True); n = re.search(r"\d[\d,\. ]*", s)
    try: v = int(re.sub(r"[^\d]", "", n.group(0))) if n else None
    except Exception: v = None
    return s.strip()[:40], v
vys = {"model": JM}
for jm, R in (("TEST_ROZSAH", nacti("TEST_ROZSAH.jsonl")), ("TEST_MIMO", nacti("TEST_MIMO.jsonl"))):
    out = []
    for r in R:
        text, q = r["messages"][0]["content"].rsplit("\n\n", 1)
        s, v = odpoved(text, q); pravda = r["tokenu"] if r["druh"] == "tokens" else r["znaku"]
        out.append({"druh": r["druh"], "pravda": pravda, "odhad": v, "vystup": s})
    vys[jm] = out
    for d in ("tokens", "chars"):
        e = [abs(x["odhad"] - x["pravda"]) / x["pravda"] for x in out if x["druh"] == d and x["odhad"]]
        print(f"{jm} {d}: n {len(e)}, medián rel. chyby {np.median(e) if e else float('nan'):.2f}, číslo chybí {sum(1 for x in out if x['druh'] == d and not x['odhad'])}", flush=True)
vys["ADA"] = []
for a in ADA:
    s, v = odpoved(a["text"], a["q"]); pravda = a["tokenu"] if a["druh"] == "tokens" else a["znaku"]
    vys["ADA"].append({"soubor": a["soubor"], "druh": a["druh"], "pravda": pravda, "odhad": v, "vystup": s}); print("ADA", a["soubor"], a["druh"], pravda, v, flush=True)
if JM == "zaklad":
    VR = [12, 24, 36, 47]
    def stavy(text):
        ids = torch.tensor([bos_ids(tok, f"User: {text}")], device=m.device); H = {}
        hooks = []
        layers = m.model.language_model.layers if hasattr(m.model, "language_model") else m.model.layers
        for L in VR:
            hooks.append(layers[L].register_forward_hook(lambda mod, i, o, L=L: H.__setitem__(L, (o[0] if isinstance(o, tuple) else o)[0, -1].float().cpu().numpy())))
        with torch.no_grad(): m(input_ids=ids, logits_to_keep=1)
        for h in hooks: h.remove()
        return H
    def sada(R): X = {L: [] for L in VR}; y = []
    def sber(R):
        X = {L: [] for L in VR}; y = []
        for r in R:
            text = r["messages"][0]["content"].rsplit("\n\n", 1)[0]; H = stavy(text)
            for L in VR: X[L].append(H[L])
            y.append(math.log(r["tokenu"]))
        return {L: np.array(v) for L, v in X.items()}, np.array(y)
    Xtr, ytr = sber(nacti("TRENINK.jsonl")[:400]); sonda = {}
    for jm, f in (("TEST_ROZSAH", "TEST_ROZSAH.jsonl"), ("TEST_MIMO", "TEST_MIMO.jsonl")):
        Xte, yte = sber(nacti(f))
        for L in VR:
            A = np.c_[Xtr[L], np.ones(len(ytr))]; w = np.linalg.solve(A.T @ A + 10.0 * np.eye(A.shape[1]), A.T @ ytr)
            pred = np.exp(np.c_[Xte[L], np.ones(len(yte))] @ w); e = np.abs(pred - np.exp(yte)) / np.exp(yte)
            sonda[f"{jm}_L{L}"] = float(np.median(e)); print(f"sonda {jm} vrstva {L}: medián rel. chyby {np.median(e):.3f}", flush=True)
    vys["sonda"] = sonda
(K / f"MERENI_{JM}.json").write_text(json.dumps(vys, ensure_ascii=False), encoding="utf-8"); print("HOTOVO", flush=True)
