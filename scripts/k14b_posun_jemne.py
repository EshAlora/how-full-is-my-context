# -*- coding: utf-8 -*-
"""Krok 3 (Ashi 20. 11.): POUŽÍVÁ Gemma ten vnitřní signál délky? Naučená 12B (kontext-odhad-12b-s23). Do zbytkového proudu ve vrstvě L
(na posledním tokenu textu, tokenech otázky a generovaných tokenech) přičteme směr délky a díváme se, jak se změní VYSLOVENÝ odhad.
Směry: (a) „sonda“ = ridge z UVNITR (stav za otázkou, naučená), škálovaný tak, aby posun c změnil předpověď sondy o c v log(tokenů);
(b) „rozdíl“ = průměr dlouhých (horní čtvrtina) minus krátkých (dolní čtvrtina) stavů, násobek a; (c) kontrola: náhodný směr stejné délky jako (b).
30 testovacích textů 200–1500 tokenů, greedy 12 tokenů. Výstup POSUN_JEMNE.json (medián poměru odhad/odhad bez zásahu)."""
import sys, json, re, random, pathlib, torch, numpy as np
sys.path.insert(0, "/mnt/a/AI revolution/Blecha/wsl")
from spolecne import load, bos_ids
from peft import PeftModel
K = pathlib.Path(__file__).resolve().parent; B_ = pathlib.Path("/mnt/a/AI revolution/Blecha")
AK = torch.load("/mnt/d/AI revolution/Blecha-modely/kontext_odhad/aktivace_uvnitr.pt")
Hq = AK["AKT"]["uceny"]["Hq"].float().numpy(); y = np.log(np.array(AK["delky"], dtype=np.float64))
tok, base = load("/mnt/d/AI revolution/Blecha-modely/modely/google__gemma-4-12B")
m = PeftModel.from_pretrained(base, str(B_ / "lora/kontext-odhad-12b-s23")); m.eval()
VRSTVY = next(mod for nm, mod in m.named_modules() if nm.endswith("language_model.layers"))
# stejné texty jako k11 (stejný výběr a semínko)
R = [json.loads(l) for l in open(K / "TRENINK.jsonl", encoding="utf-8")]; T = []
for r in R:
    text = r["messages"][0]["content"].rsplit("\n\n", 1)[0].strip(); ids = tok(text, add_special_tokens=False)["input_ids"]
    if 50 <= len(ids) <= 1800: T.append(ids)
random.seed(7); random.shuffle(T); T = T[:600]
assert [len(t) for t in T] == list(AK["delky"]), "texty nesedí s UVNITR"
TEST = [t for t in T[480:] if 200 <= len(t) <= 1500][:30]
PRE = bos_ids(tok, "User: "); OT = tok("\n\nHow many tokens are in the text above?\nModel:", add_special_tokens=False)["input_ids"]
NL = set(tok("\n", add_special_tokens=False)["input_ids"])
def smery(L):
    X = Hq[:480, L]; yy = y[:480]; mu, sd = X.mean(0), X.std(0) + 1e-5; Z = (X - mu) / sd
    w = Z.T @ np.linalg.solve(Z @ Z.T + 100.0 * np.eye(Z.shape[0]), yy - yy.mean()); u = w / sd
    s_sonda = u / (u @ u)   # +1 → předpověď sondy +1 v log(tokenů)
    q1, q3 = np.quantile(yy, [.25, .75]); d = X[yy >= q3].mean(0) - X[yy <= q1].mean(0)
    rnd = np.random.default_rng(L).standard_normal(d.shape); rnd = rnd / np.linalg.norm(rnd) * np.linalg.norm(d)
    return {"sonda": s_sonda, "rozdil": d, "nahodny": rnd}, float(np.linalg.norm(s_sonda)), float(np.linalg.norm(d)), float(np.linalg.norm(X, axis=1).mean())
STAV = {"v": None, "start": 0}
def hook(mod, inp, out):
    if STAV["v"] is None: return out
    h = out[0] if isinstance(out, tuple) else out
    v = STAV["v"].to(h.dtype)
    if h.shape[1] == 1: h = h + v
    else: h = h.clone(); h[:, STAV["start"]:] += v
    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
def odhad(ids):
    vstup = PRE + ids + OT; STAV["start"] = len(PRE) + len(ids) - 1
    x = torch.tensor([vstup], device=m.device)
    with torch.no_grad(): g = m.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=False, max_new_tokens=12, pad_token_id=tok.pad_token_id or tok.eos_token_id)
    s = tok.decode(g[0][len(vstup):], skip_special_tokens=True).split("\n")[0]; n = re.search(r"\d[\d,]*", s)
    try: return (int(n.group(0).replace(",", "")) if n else None), s.strip()[:30]
    except ValueError: return None, s.strip()[:30]
VYS = {"n_textu": len(TEST), "vrstvy": {}}
STAV["v"] = None; zaklad = [odhad(t)[0] for t in TEST]; VYS["bez_zasahu"] = {"odhady": zaklad, "pravda": [len(t) for t in TEST]}
print("bez zásahu, medián odhad/pravda", np.median([a / len(t) for a, t in zip(zaklad, TEST) if a]), flush=True)
for L in (23, 31):
    S, n_sonda, n_rozdil, n_stav = smery(L); hh = VRSTVY[L].register_forward_hook(hook); out = {"norma_smeru_sonda_c1": round(n_sonda, 2), "norma_rozdilu": round(n_rozdil, 2), "prumerna_norma_stavu": round(n_stav, 2), "podminky": []}
    # 20. 11. po k14: směr sondy (norma 0,15) nic nezměnil, rozdíl i náhodný směr s násobkem ≥ 0,5 model jen rozbily (oboje ~0,3) → jemné násobky
    S["sonda_skal"] = S["sonda"] / np.linalg.norm(S["sonda"]) * n_rozdil   # směr sondy, ale stejně dlouhý jako rozdíl
    JEM = (-0.3, -0.2, -0.1, 0.1, 0.2, 0.3)
    PLAN = [("rozdil", a) for a in JEM] + [("sonda_skal", a) for a in JEM] + [("nahodny", a) for a in (-0.3, -0.2, 0.2, 0.3)]
    for jm, c in PLAN:
        STAV["v"] = torch.tensor(S[jm] * c, dtype=torch.float32, device=m.device); res = [odhad(t) for t in TEST]
        pom = [r[0] / z for r, z in zip(res, zaklad) if r[0] and z]
        out["podminky"].append({"smer": jm, "nasobek": c, "median_odhad_ku_bez_zasahu": round(float(np.median(pom)), 3) if pom else None, "s_cislem": len(pom), "ukazky": [r[1] for r in res[:4]]})
        print(L, jm, c, out["podminky"][-1]["median_odhad_ku_bez_zasahu"], len(pom), res[0][1], flush=True)
    STAV["v"] = None; hh.remove(); VYS["vrstvy"][str(L)] = out
    (K / "POSUN_JEMNE.json").write_text(json.dumps(VYS, ensure_ascii=False, indent=1), encoding="utf-8")
print("HOTOVO", flush=True)
