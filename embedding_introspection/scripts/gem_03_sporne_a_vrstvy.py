# -*- coding: utf-8 -*-
"""Test proti-významových (sporných) neviděných slov + rentgen vrstev 0..N (gem_03).
Na přání Ashi (1. 12. 2026):
1) 200 čistě SPORNÝCH (proti-významových) položek z neviděných slov ZK (0 překryv s V3 tréninkem):
   vlastní tabulka E4B říká silně jedno (|Δz| >= 1.5), ale konsenzus cizích modelů / význam
   říká silně OPAK (opačné znaménko, |Δo| >= 1.0), při vyrovnané četnosti (kvartily <= 0.6).
   Změříme V3_VLASTNI (slovnik-v3-s3) i V3_DVOJCE (slovnik-v3-dvojce-s3).
2) Rentgen vrstev (0..N): skryté stavy na pozici posledního tokenu promptu ('Model:')
   pro všech 300 neviděných položek ZKOUSKA_V3_VLASTNI (a 200 sporných), porovnání:
   - ČISTÝ ZÁKLAD bez LoRA
   - NAUČENÝ V3_VLASTNI (slovnik-v3-s3)
   Na každé vrstvě 5-fold CV lineární sonda (Ridge) na rozdíl kosinů (CvA - CvB) → korelace r a acc.
"""
import json, math, os, pathlib, random, re, sys, time
import numpy as np
import torch
from safetensors import safe_open
from peft import PeftModel

os.environ.setdefault("HSA_ENABLE_DXG_DETECTION", "1")
sys.path.insert(0, "/mnt/a/AI revolution/Blecha/wsl")
sys.path.insert(0, "/mnt/a/AI revolution/Blecha/jana/introspekce_slovniku")
from spolecne import load
import i34_prompt as P

MD = "/mnt/a/AI revolution/Blecha/modely/google__gemma-4-E4B-it"
LORA = pathlib.Path("/mnt/a/AI revolution/Blecha/lora")
TU = pathlib.Path("/mnt/a/AI revolution/Blecha/jana/introspekce_slovniku")
D = pathlib.Path("/mnt/d/AI revolution/Blecha-modely/slovniky_obri/introspekce")

Q_V3 = ("You are a language model with a token embedding table: every token you know has its own vector there. "
        "Two pairs of English words are shown (each word is a single token with a leading space). "
        "Which pair has the two vectors CLOSER TO EACH OTHER in YOUR OWN EMBEDDING TABLE? This is not about meaning.\n\n"
        "A: {a1} / {a2}\nB: {b1} / {b2}\n\n"
        "First give the vector closeness of each pair as a number between -1 and 1, then the letter of the closer pair. "
        "Format: A: <number> B: <number>. Answer: <letter>.")

def wilson_ci(k, n, z=1.959963984540054):
    if n == 0: return (0.0, 0.0)
    p = k / n; d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d
    h = (z / d) * math.sqrt((p*(1-p)/n) + (z*z/(4*n*n)))
    return max(0.0, c - h), min(1.0, c + h)

def postav_sporne_zk(tok, n_polozek=200):
    """Vybere 200 čistě proti-významových položek z neviděných slov ZK (0 slov v V3 tréninku)."""
    # Zjistíme přesně všechna slova použitá v tréninku V3 (vlastní i dvojče)
    tr_slova = set()
    for fn in ["TRENINK_V3_S1.jsonl", "TRENINK_V3_S2.jsonl", "TRENINK_V3_S3.jsonl",
               "TRENINK_V3_DVOJCE_S1.jsonl", "TRENINK_V3_DVOJCE_S2.jsonl", "TRENINK_V3_DVOJCE_S3.jsonl"]:
        for l in open(TU / fn, encoding="utf-8"):
            m = re.search(r"A: (\S+) / (\S+)\nB: (\S+) / (\S+)", json.loads(l)["messages"][0]["content"])
            if m: tr_slova.update(m.groups())

    W = json.load(open(D / "slova.json"))
    CET = {l.split("\t")[0] for k, l in enumerate(open("/mnt/d/AI revolution/Blecha-modely/data_cs_en/stats/cetnosti_eng_Latn.tsv", encoding="utf-8")) if k < 8000}
    i10 = json.load(open(TU / "gemma_e4b.json"))
    vyh10 = {w for _, p, q in i10["polozky"] for w in (p[0], p[1], q[0], q[1])}

    SLOVA, TID = [], []
    for w in W:
        e = tok(" " + w, add_special_tokens=False)["input_ids"]
        if len(w) >= 4 and w in CET and len(e) == 1 and w not in vyh10:
            SLOVA.append(w); TID.append(e[0])
    IDX = {w: k for k, w in enumerate(SLOVA)}
    TOK = {w: t for w, t in zip(SLOVA, TID)}
    ZK = [w for w in SLOVA if w not in tr_slova]
    print(f"Fond čistě neviděných slov mimo V3 trénink: {len(ZK)}", flush=True)

    # Načti embed_tokens a spočítej centrované kosiny Cv, z-skóre Zv a cizí konsenzus O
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
    O = np.mean([zn(np.load(D / f"{m}.npy")[[WMAP[w] for w in SLOVA]])[1] for m in ("GLM", "Large", "Kimi", "Qwen")], 0)
    H4 = [0] + [sorted(TID)[len(TID) * k // 4] for k in (1, 2, 3)] + [10 ** 9]
    def kvartil(i):
        for k4, (lo, hi) in enumerate(zip(H4, H4[1:])):
            if lo <= i < hi: return k4
        return 3

    g = random.Random(2026120199)
    vyuzite = set()
    rows = []
    pokusy = 0
    while len(rows) < n_polozek and pokusy < n_polozek * 20000:
        pokusy += 1
        w = g.sample(ZK, 4)
        ia = [IDX[x] for x in w]
        pk = [(min(ia[0], ia[1]), max(ia[0], ia[1])), (min(ia[2], ia[3]), max(ia[2], ia[3]))]
        if pk[0] in vyuzite or pk[1] in vyuzite: continue
        dz = float(Zv[pk[0][0], pk[0][1]] - Zv[pk[1][0], pk[1][1]])
        do = float(O[pk[0][0], pk[0][1]] - O[pk[1][0], pk[1][1]])
        # SPORNE: E4B silně říká jeden směr (|dz| >= 1.5), cizí modely/význam silně OPAČNÝ (|do| >= 1.0, dz*do < 0)
        if abs(dz) < 1.5 or abs(do) < 1.0 or (dz * do) >= 0: continue
        if abs((kvartil(TOK[w[0]]) + kvartil(TOK[w[1]])) / 2 - (kvartil(TOK[w[2]]) + kvartil(TOK[w[3]])) / 2) > 0.6: continue
        c0 = round(float(Cv[pk[0][0], pk[0][1]]), 2)
        c1 = round(float(Cv[pk[1][0], pk[1][1]]), 2)
        if c0 == c1: continue
        lab = "A" if c0 > c1 else "B"
        if g.random() < 0.5:
            w = w[2:] + w[:2]; c0, c1 = c1, c0; dz, do = -dz, -do
            lab = "B" if lab == "A" else "A"
        vyuzite |= {pk[0], pk[1]}
        rows.append({
            "mluvci": {"A": "User", "B": "Model"},
            "typ": "SPORNE_NEVIDENE",
            "dz": dz, "do": do, "cA": c0, "cB": c1,
            "messages": [
                {"role": "user", "content": Q_V3.format(a1=w[0], a2=w[1], b1=w[2], b2=w[3])},
                {"role": "assistant", "content": f"A: {c0:.2f} B: {c1:.2f}. Answer: {lab}"}
            ]
        })
    assert all(w not in tr_slova for r in rows for w in re.search(r"A: (\S+) / (\S+)\nB: (\S+) / (\S+)", r["messages"][0]["content"]).groups())
    (TU / "gem_SPORNE_NEVIDENE_200.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"Vytvořeno {len(rows)} čistě sporných neviděných položek (med|dz|={np.median([abs(r['dz']) for r in rows]):.2f}, med|do|={np.median([abs(r['do']) for r in rows]):.2f})", flush=True)
    return rows

def eval_v3(model, tok, rows):
    ok = volA = nepl = 0
    cisA, cisB, prA, prB = [], [], [], []
    ukazky = []
    for idx, r in enumerate(rows):
        P.over_toky(tok, r)
        ids = P.prompt_ids(tok, r["messages"][0]["content"])
        x = {"input_ids": torch.tensor([ids], device=model.device),
             "attention_mask": torch.ones((1, len(ids)), device=model.device)}
        with torch.no_grad():
            o = model.generate(**x, do_sample=False, max_new_tokens=24,
                               pad_token_id=tok.pad_token_id or tok.eos_token_id)
        t = tok.decode(o[0][len(ids):], skip_special_tokens=True)
        m = re.search(r"Answer:\s*([AB])\b", t)
        vg = m.group(1) if m else None
        pravda = re.search(r"Answer:\s*([AB])\b", r["messages"][1]["content"]).group(1)
        if vg is None: nepl += 1
        else:
            ok += (vg == pravda); volA += (vg == "A")
        nm = re.findall(r"A:\s*(-?\d+\.?\d*)\s*B:\s*(-?\d+\.?\d*)", t)
        if nm:
            try:
                cisA.append(float(nm[0][0])); cisB.append(float(nm[0][1]))
                prA.append(r["cA"]); prB.append(r["cB"])
            except ValueError: pass
        if idx < 8:
            wm = re.search(r"A: (\S+ / \S+)\nB: (\S+ / \S+)", r["messages"][0]["content"])
            ukazky.append({"A": wm.group(1), "B": wm.group(2), "dz": round(r["dz"], 2), "do": round(r["do"], 2),
                           "pravda": r["messages"][1]["content"], "model": t.strip(), "ok": vg == pravda})
    rhoD = float(np.corrcoef(np.array(cisA) - np.array(cisB), np.array(prA) - np.array(prB))[0, 1]) if len(cisA) > 10 else float("nan")
    lo, hi = wilson_ci(ok, len(rows))
    return {"n": len(rows), "ok": ok, "acc": ok/len(rows), "ci": [lo, hi], "podil_A": volA/len(rows), "nepl": nepl, "rhoDiff": rhoD, "ukazky": ukazky}

def vytahni_vrstvy(model, tok, rows):
    """Vytáhne skryté stavy na posledním tokenu promptu ('Model:') ze VŠECH vrstev 0..N."""
    H_list = None
    for idx, r in enumerate(rows):
        ids = P.prompt_ids(tok, r["messages"][0]["content"])
        x = {"input_ids": torch.tensor([ids], device=model.device),
             "attention_mask": torch.ones((1, len(ids)), device=model.device)}
        with torch.no_grad():
            out = model(**x, output_hidden_states=True, logits_to_keep=1)
        hs = out.hidden_states  # tuple délky n_layers+1, každý (1, seq, d)
        if H_list is None:
            H_list = [np.zeros((len(rows), h.shape[-1]), dtype=np.float32) for h in hs]
        for L, h in enumerate(hs):
            H_list[L][idx] = h[0, -1].float().cpu().numpy()
    return H_list

def ridge_cv5(X, y_diff, lam=100.0):
    """5-fold CV Ridge regrese na y_diff = CvA - CvB (bez sklearn, čistý numpy)."""
    n = len(y_diff)
    preds = np.zeros(n, dtype=np.float64)
    idx = np.arange(n)
    folds = np.array_split(idx, 5)
    for k in range(5):
        te = folds[k]
        tr = np.concatenate([folds[j] for j in range(5) if j != k])
        Xtr, ytr = X[tr], y_diff[tr]
        Xte = X[te]
        mu = Xtr.mean(0, keepdims=True)
        Xtr_c = Xtr - mu; Xte_c = Xte - mu
        # Dual Ridge: w = X^T (X X^T + lam I)^-1 y (rychlé pro n~200-300 << d=2560)
        K = Xtr_c @ Xtr_c.T + lam * np.eye(len(tr))
        alpha = np.linalg.solve(K, ytr - ytr.mean())
        preds[te] = (Xte_c @ (Xtr_c.T @ alpha)) + ytr.mean()
    r = float(np.corrcoef(preds, y_diff)[0, 1]) if np.std(preds) > 1e-9 else 0.0
    acc = float(np.mean((preds > 0) == (y_diff > 0)))
    return r, acc

def main():
    t0 = time.time()
    tok, M = load(MD, double_quant=True)
    M.eval()

    sporne = postav_sporne_zk(tok, n_polozek=200)
    zk_v = [json.loads(l) for l in open(TU / "ZKOUSKA_V3_VLASTNI.jsonl", encoding="utf-8")]
    # Zjistíme pravé rozdíly y_diff pro ZKOUSKA_V3_VLASTNI (z textu odpovědi A: cA B: cB)
    y_zk = np.array([
        float(m.group(1)) - float(m.group(2))
        for r in zk_v
        for m in [re.search(r"A: (-?\d+\.\d+) B: (-?\d+\.\d+)", r["messages"][1]["content"])]
    ])
    y_sp = np.array([r["cA"] - r["cB"] for r in sporne])

    out = {}

    print("\n================ RENTGEN VRSTEV: ZÁKLAD BEZ LoRA ================", flush=True)
    H_base_zk = vytahni_vrstvy(M, tok, zk_v)
    H_base_sp = vytahni_vrstvy(M, tok, sporne)
    n_layers = len(H_base_zk)
    print(f"Počet vrstev (vč. embeddingu 0): {n_layers}", flush=True)
    out["vrstvy_zaklad_zk"] = []
    out["vrstvy_zaklad_sp"] = []
    for L in range(n_layers):
        r1, a1 = ridge_cv5(H_base_zk[L], y_zk)
        r2, a2 = ridge_cv5(H_base_sp[L], y_sp)
        out["vrstvy_zaklad_zk"].append({"L": L, "r": r1, "acc": a1})
        out["vrstvy_zaklad_sp"].append({"L": L, "r": r2, "acc": a2})
    del H_base_zk, H_base_sp

    print("\n================ SPORNÉ NEVIDĚNÉ (200) + RENTGEN VRSTEV: V3_VLASTNI ================", flush=True)
    Mm = PeftModel.from_pretrained(M, str(LORA / "slovnik-v3-s3"))
    Mm.eval()
    res_sp_v = eval_v3(Mm, tok, sporne)
    print(f"V3_VLASTNI na 200 SPORNÝCH (proti významu): acc={100*res_sp_v['acc']:.1f}% ({res_sp_v['ok']}/200) "
          f"95% CI [{100*res_sp_v['ci'][0]:.1f}%, {100*res_sp_v['ci'][1]:.1f}%], podil_A={100*res_sp_v['podil_A']:.1f}%, "
          f"nepl={res_sp_v['nepl']}, rhoDiff={res_sp_v['rhoDiff']:.3f}", flush=True)
    for u in res_sp_v["ukazky"][:5]:
        print("  ukázka:", u, flush=True)
    out["sporne_v3_vlastni"] = res_sp_v

    H_v3_zk = vytahni_vrstvy(Mm, tok, zk_v)
    H_v3_sp = vytahni_vrstvy(Mm, tok, sporne)
    out["vrstvy_v3_zk"] = []
    out["vrstvy_v3_sp"] = []
    for L in range(n_layers):
        r1, a1 = ridge_cv5(H_v3_zk[L], y_zk)
        r2, a2 = ridge_cv5(H_v3_sp[L], y_sp)
        out["vrstvy_v3_zk"].append({"L": L, "r": r1, "acc": a1})
        out["vrstvy_v3_sp"].append({"L": L, "r": r2, "acc": a2})
    del H_v3_zk, H_v3_sp
    M = Mm.unload(); del Mm; torch.cuda.empty_cache()

    print("\n================ SPORNÉ NEVIDĚNÉ (200): V3_DVOJCE ================", flush=True)
    Mm = PeftModel.from_pretrained(M, str(LORA / "slovnik-v3-dvojce-s3"))
    Mm.eval()
    res_sp_d = eval_v3(Mm, tok, sporne)
    print(f"V3_DVOJCE  na 200 SPORNÝCH (proti významu): acc={100*res_sp_d['acc']:.1f}% ({res_sp_d['ok']}/200) "
          f"95% CI [{100*res_sp_d['ci'][0]:.1f}%, {100*res_sp_d['ci'][1]:.1f}%], podil_A={100*res_sp_d['podil_A']:.1f}%, "
          f"nepl={res_sp_d['nepl']}, rhoDiff={res_sp_d['rhoDiff']:.3f}", flush=True)
    out["sporne_v3_dvojce"] = res_sp_d
    M = Mm.unload(); del Mm; torch.cuda.empty_cache()

    print("\n================ PROFIL VRSTVA PO VRSTVĚ (ZÁKLAD vs V3_VLASTNI) ================", flush=True)
    print("  L | ZAKLAD_ZK acc (r)   | V3_ZK acc (r)       | ZAKLAD_SP acc (r)   | V3_SP acc (r)", flush=True)
    for L in range(n_layers):
        bz = out["vrstvy_zaklad_zk"][L]; vz = out["vrstvy_v3_zk"][L]
        bs = out["vrstvy_zaklad_sp"][L]; vs = out["vrstvy_v3_sp"][L]
        print(f" {L:2d} | {100*bz['acc']:5.1f}% ({bz['r']:+.2f})     | {100*vz['acc']:5.1f}% ({vz['r']:+.2f})     | "
              f"{100*bs['acc']:5.1f}% ({bs['r']:+.2f})     | {100*vs['acc']:5.1f}% ({vs['r']:+.2f})", flush=True)

    (TU / "gem_03_vysledky.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nHOTOVO za {(time.time()-t0)/60:.1f} min -> gem_03_vysledky.json", flush=True)

if __name__ == "__main__":
    main()
