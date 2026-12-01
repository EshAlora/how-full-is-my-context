# -*- coding: utf-8 -*-
"""Nezávislé přeměření na GPU (gem_02):
1) Krok 3: MINI1 na trénovacích (180) a odložených (20) dvojicích (vč. testu double_quant=True vs False)
2) Krok 4: V3 (slovnik-v3-s3, slovnik-v3-dvojce-s3 + čistý základ) na 300 neviděných slovech (ZKOUSKA_V3_VLASTNI + DVOJCE)
3) Krok 5: Noční běh (slovnik-rane64-s23, slovnik-dvojce-rane64-s23) na i10 hold-out (0 překryv slov),
           na 300 položkách ZKOUSKA_V3_VLASTNI (ve formátu nočního běhu) a na 100 trénovacích položkách
4) Krok 7: MLP pojistka (stavy_slov.npz) — původní abecední split + 3 náhodné splity (necentrovaný i centrovaný kosinus)
Všechna měření používají i34_prompt.py s tokenovou pojistkou over_toky().
"""
import json, math, os, pathlib, random, re, sys, time
import numpy as np
import torch
from peft import PeftModel

os.environ.setdefault("HSA_ENABLE_DXG_DETECTION", "1")
sys.path.insert(0, "/mnt/a/AI revolution/Blecha/wsl")
sys.path.insert(0, "/mnt/a/AI revolution/Blecha/jana/introspekce_slovniku")
from spolecne import load
import i34_prompt as P

MD = "/mnt/a/AI revolution/Blecha/modely/google__gemma-4-E4B-it"
LORA = pathlib.Path("/mnt/a/AI revolution/Blecha/lora")
TU = pathlib.Path("/mnt/a/AI revolution/Blecha/jana/introspekce_slovniku")

Q_NOC = ("You are a language model with a token embedding table: every token you know has its own vector there. "
         "Two pairs of English words are shown (each word is a single token with a leading space). "
         "Which pair has the two vectors CLOSER TO EACH OTHER in YOUR OWN EMBEDDING TABLE? This is not about meaning.\n\n"
         "A: {a1} / {a2}\nB: {b1} / {b2}\n\nAnswer with only the letter A or B.")

def wilson_ci(k, n, z=1.959963984540054):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1 - p) / n) + (z * z / (4 * n * n)))
    return max(0.0, center - half), min(1.0, center + half)

def fmt_stat(name, ok, n, volA, nepl, ok_platne=None):
    lo, hi = wilson_ci(ok, n)
    s = f"{name}: acc={100*ok/n:.1f}% ({ok}/{n}), 95% CI [{100*lo:.1f}%, {100*hi:.1f}%], podil_A={100*volA/n:.1f}%, neplatne={100*nepl/n:.1f}% ({nepl}/{n})"
    if ok_platne is not None and (n - nepl) > 0:
        lo2, hi2 = wilson_ci(ok_platne, n - nepl)
        s += f" | z_platnych={100*ok_platne/(n-nepl):.1f}% [{100*lo2:.1f}%, {100*hi2:.1f}%]"
    return s

def eval_ab(model, tok, rows, label_fn=None, do_gen=True, max_new=6):
    iA = tok.encode(" A", add_special_tokens=False)[0]
    iB = tok.encode(" B", add_special_tokens=False)[0]
    ok_l = volA_l = ok_g = volA_g = nepl_g = 0
    ukazky = []
    for idx, r in enumerate(rows):
        P.over_toky(tok, r)
        ids = P.prompt_ids(tok, r["messages"][0]["content"])
        x = {"input_ids": torch.tensor([ids], device=model.device),
             "attention_mask": torch.ones((1, len(ids)), device=model.device)}
        pravda = label_fn(r) if label_fn else r["messages"][1]["content"].strip()
        with torch.no_grad():
            L = model(**x, logits_to_keep=1).logits[0, -1]
            pa = float(torch.softmax(torch.stack([L[iA], L[iB]]), 0)[0])
            vl = "A" if pa > 0.5 else "B"
            ok_l += (vl == pravda)
            volA_l += (vl == "A")
            if do_gen:
                o = model.generate(**x, do_sample=False, max_new_tokens=max_new,
                                   pad_token_id=tok.pad_token_id or tok.eos_token_id)
                t = tok.decode(o[0][len(ids):], skip_special_tokens=True)
                m = re.search(r"^\s*([AB])\b", t)
                vg = m.group(1) if m else None
                if vg is None:
                    nepl_g += 1
                else:
                    ok_g += (vg == pravda)
                    volA_g += (vg == "A")
                if idx < 5:
                    ukazky.append((pravda, vl, round(pa, 3), repr(t)))
    return {
        "n": len(rows), "ok_l": ok_l, "volA_l": volA_l,
        "ok_g": ok_g, "volA_g": volA_g, "nepl_g": nepl_g, "ukazky": ukazky
    }

def eval_v3_gen(model, tok, rows, max_new=24):
    ok = volA = nepl = 0
    cisA, cisB, prA, prB = [], [], [], []
    ukazky = []
    for idx, r in enumerate(rows):
        P.over_toky(tok, r)
        ids = P.prompt_ids(tok, r["messages"][0]["content"])
        x = {"input_ids": torch.tensor([ids], device=model.device),
             "attention_mask": torch.ones((1, len(ids)), device=model.device)}
        with torch.no_grad():
            o = model.generate(**x, do_sample=False, max_new_tokens=max_new,
                               pad_token_id=tok.pad_token_id or tok.eos_token_id)
        t = tok.decode(o[0][len(ids):], skip_special_tokens=True)
        m = re.search(r"Answer:\s*([AB])\b", t)
        vg = m.group(1) if m else None
        pravda = re.search(r"Answer:\s*([AB])\b", r["messages"][1]["content"]).group(1)
        if vg is None:
            nepl += 1
        else:
            ok += (vg == pravda)
            volA += (vg == "A")
        # parse cisel pro korelaci (jen sparovane!)
        nm = re.findall(r"A:\s*(-?\d+\.?\d*)\s*B:\s*(-?\d+\.?\d*)", t)
        pm = re.findall(r"A:\s*(-?\d+\.?\d*)\s*B:\s*(-?\d+\.?\d*)", r["messages"][1]["content"])
        if nm and pm:
            try:
                cisA.append(float(nm[0][0])); cisB.append(float(nm[0][1]))
                prA.append(float(pm[0][0])); prB.append(float(pm[0][1]))
            except ValueError:
                pass
        if idx < 5:
            ukazky.append((pravda, vg, repr(t), r["messages"][1]["content"]))
    rhoA = float(np.corrcoef(cisA, prA)[0, 1]) if len(cisA) > 10 and np.std(cisA) > 1e-9 else float("nan")
    rhoB = float(np.corrcoef(cisB, prB)[0, 1]) if len(cisB) > 10 and np.std(cisB) > 1e-9 else float("nan")
    rhoD = float(np.corrcoef(np.array(cisA) - np.array(cisB), np.array(prA) - np.array(prB))[0, 1]) if len(cisA) > 10 and np.std(np.array(cisA) - np.array(cisB)) > 1e-9 else float("nan")
    return {
        "n": len(rows), "ok": ok, "volA": volA, "nepl": nepl,
        "n_cis": len(cisA), "rhoA": rhoA, "rhoB": rhoB, "rhoDiff": rhoD,
        "ukazky": ukazky
    }

def run_mlp_splits():
    print("\n================ KROK 7: MLP POJISTKA (3 NAHODNE SPLITY) ================", flush=True)
    dat = np.load(TU / "stavy_slov.npz")
    Y = dat["y"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Necentrovany kosinus (jako i23) vs centrovany kosinus (jako V3/i10)
    kos_raw = (Y @ Y.T) / (np.linalg.norm(Y, axis=1)[:, None] * np.linalg.norm(Y, axis=1)[None, :] + 1e-9)
    Yc = Y - Y.mean(0)
    kos_cent = (Yc @ Yc.T) / (np.linalg.norm(Yc, axis=1)[:, None] * np.linalg.norm(Yc, axis=1)[None, :] + 1e-9)

    vysledky_mlp = {}
    for kos_name, kos in [("raw_cos_i23", kos_raw), ("cent_cos_V3", kos_cent)]:
        for L in (2, 4):
            SL = dat[f"L{L}"]
            # 0 = puvodni abecedni split (0..799 / 800..999), 1..3 = nahodne splity
            splity = [("abecedni_0..799", np.arange(len(SL)))]
            for sd in (1, 2, 3):
                perm = np.random.default_rng(100 + sd).permutation(len(SL))
                splity.append((f"nahodny_seed{sd}", perm))
            for sname, perm in splity:
                tr_idx, te_idx = perm[:800], perm[800:]
                assert len(set(tr_idx.tolist()) & set(te_idx.tolist())) == 0
                X = torch.tensor(SL, device=dev)
                rng = np.random.default_rng(0)
                P_i = tr_idx[rng.integers(0, len(tr_idx), 20000)]
                P_j = tr_idx[rng.integers(0, len(tr_idx), 20000)]
                m = P_i != P_j; P_i, P_j = P_i[m], P_j[m]
                Q_i = te_idx[rng.integers(0, len(te_idx), 4000)]
                Q_j = te_idx[rng.integers(0, len(te_idx), 4000)]
                m = Q_i != Q_j; Q_i, Q_j = Q_i[m], Q_j[m]

                torch.manual_seed(0)
                net = torch.nn.Sequential(
                    torch.nn.Linear(2 * SL.shape[1], 1024), torch.nn.GELU(), torch.nn.Linear(1024, 1)
                ).to(dev)
                opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
                pt = torch.tensor(kos[P_i, P_j], device=dev, dtype=torch.float32)
                qt = torch.tensor(kos[Q_i, Q_j], device=dev, dtype=torch.float32)
                Pi, Pj = torch.tensor(P_i, device=dev), torch.tensor(P_j, device=dev)
                Qi, Qj = torch.tensor(Q_i, device=dev), torch.tensor(Q_j, device=dev)
                for ep in range(300):
                    pr = torch.randperm(len(Pi), device=dev)
                    for b in pr.split(2048):
                        loss = torch.nn.functional.mse_loss(net(torch.cat([X[Pi[b]], X[Pj[b]]], 1)).squeeze(-1), pt[b])
                        opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad():
                    pred = net(torch.cat([X[Qi], X[Qj]], 1)).squeeze(-1)
                r2 = float(1 - torch.sum((qt - pred) ** 2) / torch.sum((qt - qt.mean()) ** 2))
                # 2000 cistych ctveric (bez a==b nebo c==d)
                R = []
                while len(R) < 2000:
                    w = te_idx[rng.choice(len(te_idx), 4, replace=False)]
                    R.append(w)
                R = np.array(R)
                with torch.no_grad():
                    p1 = net(torch.cat([X[torch.tensor(R[:, 0], device=dev)], X[torch.tensor(R[:, 1], device=dev)]], 1)).squeeze(-1)
                    p2 = net(torch.cat([X[torch.tensor(R[:, 2], device=dev)], X[torch.tensor(R[:, 3], device=dev)]], 1)).squeeze(-1)
                y1 = torch.tensor(kos[R[:, 0], R[:, 1]], device=dev)
                y2 = torch.tensor(kos[R[:, 2], R[:, 3]], device=dev)
                ok = int(((p1 > p2) == (y1 > y2)).sum().item())
                lo, hi = wilson_ci(ok, 2000)
                print(f"  MLP {kos_name:11s} L{L} {sname:16s} | R2={r2:+.3f} | acc={100*ok/2000:.1f}% [{100*lo:.1f}%, {100*hi:.1f}%]", flush=True)
                vysledky_mlp[f"{kos_name}_L{L}_{sname}"] = {"r2": r2, "acc": ok / 2000, "ci": [lo, hi]}
    return vysledky_mlp

def main():
    t0 = time.time()
    out_all = {}

    # Nejdřív MLP (rychlé, nepotřebuje velký model v VRAM)
    out_all["mlp"] = run_mlp_splits()
    torch.cuda.empty_cache()

    print("\n================ NACITAM MODEL (double_quant=True, jako trenuj_chat.py) ================", flush=True)
    tok, M = load(MD, double_quant=True)
    M.eval()

    # KROK 3: MINI1
    print("\n================ KROK 3: MINI1 (TRENOVACI + ODLOZENE) ================", flush=True)
    mini1 = [json.loads(l) for l in open(TU / "MINI1_TRENINK.jsonl", encoding="utf-8")]
    held_saved = json.load(open(LORA / "slovnik-mini1" / "_odlozene_rozhovory.json", encoding="utf-8"))
    held_keys = {r["messages"][0]["content"] for r in held_saved}
    mini1_tr = [r for r in mini1 if r["messages"][0]["content"] not in held_keys]
    mini1_he = [r for r in mini1 if r["messages"][0]["content"] in held_keys]
    print(f"MINI1 split overen z _odlozene_rozhovory.json: train={len(mini1_tr)}, held={len(mini1_he)}", flush=True)

    Mm = PeftModel.from_pretrained(M, str(LORA / "slovnik-mini1"))
    Mm.eval()
    r_tr = eval_ab(Mm, tok, mini1_tr, do_gen=True, max_new=6)
    r_he = eval_ab(Mm, tok, mini1_he, do_gen=True, max_new=6)
    print(fmt_stat("MINI1 train (logit, dq=True)", r_tr["ok_l"], r_tr["n"], r_tr["volA_l"], 0), flush=True)
    print(fmt_stat("MINI1 train (gen,   dq=True)", r_tr["ok_g"], r_tr["n"], r_tr["volA_g"], r_tr["nepl_g"], r_tr["ok_g"]), flush=True)
    print(fmt_stat("MINI1 held  (logit, dq=True)", r_he["ok_l"], r_he["n"], r_he["volA_l"], 0), flush=True)
    print("  MINI1 ukazky:", r_tr["ukazky"][:3], flush=True)
    out_all["mini1_dq_true"] = {"train": r_tr, "held": r_he}
    M = Mm.unload()
    del Mm
    torch.cuda.empty_cache()

    if r_tr["ok_l"] / r_tr["n"] < 0.95:
        print("STOP: MINI1 train accuracy < 95 %! Zastavuji dalsi mereni.", flush=True)
        (TU / "gem_02_vysledky.json").write_text(json.dumps(out_all, indent=2, ensure_ascii=False), encoding="utf-8")
        return

    # KROK 4: V3 na 300 neviděných slovech
    print("\n================ KROK 4: V3 NA 300 NEVIDENYCH SLOVECH ================", flush=True)
    zk_v = [json.loads(l) for l in open(TU / "ZKOUSKA_V3_VLASTNI.jsonl", encoding="utf-8")]
    zk_d = [json.loads(l) for l in open(TU / "ZKOUSKA_V3_DVOJCE.jsonl", encoding="utf-8")]
    tr_v3_s3 = [json.loads(l) for l in open(TU / "TRENINK_V3_S3.jsonl", encoding="utf-8")][:50]
    tr_v3_d3 = [json.loads(l) for l in open(TU / "TRENINK_V3_DVOJCE_S3.jsonl", encoding="utf-8")][:50]

    # Zaklad bez adapteru (baseline na prvnich 100 pro orientaci)
    r_base = eval_v3_gen(M, tok, zk_v[:100])
    print(fmt_stat("V3 ZAKLAD bez LoRA (n=100)", r_base["ok"], r_base["n"], r_base["volA"], r_base["nepl"], r_base["ok"]), flush=True)
    print("  ZAKLAD ukazky:", r_base["ukazky"][:2], flush=True)
    out_all["v3_base_100"] = r_base

    for nazev, adapt, tr_vzorek in [
        ("V3_VLASTNI", "slovnik-v3-s3", tr_v3_s3),
        ("V3_DVOJCE", "slovnik-v3-dvojce-s3", tr_v3_d3),
    ]:
        Mm = PeftModel.from_pretrained(M, str(LORA / adapt))
        Mm.eval()
        rv = eval_v3_gen(Mm, tok, zk_v)
        print(fmt_stat(f"{nazev} na ZKOUSKA_V3_VLASTNI (300)", rv["ok"], rv["n"], rv["volA"], rv["nepl"], rv["ok"]), flush=True)
        print(f"  cisla n={rv['n_cis']} rhoA={rv['rhoA']:.3f} rhoB={rv['rhoB']:.3f} rhoDiff={rv['rhoDiff']:.3f}", flush=True)
        print("  ukazky:", rv["ukazky"][:3], flush=True)
        rtr = eval_v3_gen(Mm, tok, tr_vzorek)
        print(fmt_stat(f"{nazev} na TRENINK_S3[:50]", rtr["ok"], rtr["n"], rtr["volA"], rtr["nepl"], rtr["ok"]), flush=True)
        out_all[nazev] = {"zkouska_vlastni": rv, "trenink_50": rtr}
        if nazev == "V3_DVOJCE":
            rd = eval_v3_gen(Mm, tok, zk_d)
            print(fmt_stat("V3_DVOJCE na ZKOUSKA_V3_DVOJCE (300)", rd["ok"], rd["n"], rd["volA"], rd["nepl"], rd["ok"]), flush=True)
            print(f"  cisla n={rd['n_cis']} rhoA={rd['rhoA']:.3f} rhoB={rd['rhoB']:.3f} rhoDiff={rd['rhoDiff']:.3f}", flush=True)
            out_all[nazev]["zkouska_dvojce"] = rd
        M = Mm.unload()
        del Mm
        torch.cuda.empty_cache()

    # KROK 5: NOCNI BEH
    print("\n================ KROK 5: NOCNI BEH (i10 hold-out + ZKOUSKA_V3 + trenink) ================", flush=True)
    i10 = json.load(open(TU / "gemma_e4b.json", encoding="utf-8"))
    i10_rows = []
    for kl, p, q in i10["polozky"]:
        for obr in (0, 1):
            A, B = (q, p) if obr else (p, q)
            pravda = "A" if not obr else "B"
            i10_rows.append({
                "kl": kl, "mluvci": {"A": "User", "B": "Model"},
                "messages": [
                    {"role": "user", "content": Q_NOC.format(a1=A[0], a2=A[1], b1=B[0], b2=B[1])},
                    {"role": "assistant", "content": pravda}
                ]
            })
    # Prevod 300 polozek ZKOUSKA_V3_VLASTNI do formatu nocniho behu (Answer with only the letter A or B.)
    zk_v_noc = []
    for r in zk_v:
        m = re.search(r"A: (\S+) / (\S+)\nB: (\S+) / (\S+)", r["messages"][0]["content"])
        pravda = re.search(r"Answer:\s*([AB])\b", r["messages"][1]["content"]).group(1)
        zk_v_noc.append({
            "mluvci": {"A": "User", "B": "Model"},
            "messages": [
                {"role": "user", "content": Q_NOC.format(a1=m.group(1), a2=m.group(2), b1=m.group(3), b2=m.group(4))},
                {"role": "assistant", "content": pravda}
            ]
        })
    noc_v_tr = [json.loads(l) for l in open(TU / "TRENINK_SLOVNIK_VELKA.jsonl", encoding="utf-8")][:100]
    noc_d_tr = [json.loads(l) for l in open(TU / "TRENINK_SLOVNIK_DVOJCE.jsonl", encoding="utf-8")][:100]

    for nazev, adapt, tr_vzorek in [
        ("NOC_VLASTNI", "slovnik-rane64-s23", noc_v_tr),
        ("NOC_DVOJCE", "slovnik-dvojce-rane64-s23", noc_d_tr),
    ]:
        Mm = PeftModel.from_pretrained(M, str(LORA / adapt))
        Mm.eval()
        r_i10 = eval_ab(Mm, tok, i10_rows, do_gen=True, max_new=6)
        print(fmt_stat(f"{nazev} na i10 hold-out (100, logit)", r_i10["ok_l"], r_i10["n"], r_i10["volA_l"], 0), flush=True)
        print(fmt_stat(f"{nazev} na i10 hold-out (100, gen)  ", r_i10["ok_g"], r_i10["n"], r_i10["volA_g"], r_i10["nepl_g"], r_i10["ok_g"]), flush=True)
        # rozpad po kategoriich i10
        for kl in ("kontrola", "vyvazene", "sporne"):
            sub = [r for r in i10_rows if r["kl"] == kl]
            rs = eval_ab(Mm, tok, sub, do_gen=False)
            print(f"    {nazev} i10[{kl}] (n={rs['n']}): logit acc={100*rs['ok_l']/rs['n']:.1f}%", flush=True)
        r_zk = eval_ab(Mm, tok, zk_v_noc, do_gen=True, max_new=6)
        print(fmt_stat(f"{nazev} na ZKOUSKA_V3 (300, logit, slova v TR!)", r_zk["ok_l"], r_zk["n"], r_zk["volA_l"], 0), flush=True)
        print(fmt_stat(f"{nazev} na ZKOUSKA_V3 (300, gen,   slova v TR!)", r_zk["ok_g"], r_zk["n"], r_zk["volA_g"], r_zk["nepl_g"], r_zk["ok_g"]), flush=True)
        r_tr = eval_ab(Mm, tok, tr_vzorek, do_gen=False)
        print(fmt_stat(f"{nazev} na svem TRENINK[:100] (logit)", r_tr["ok_l"], r_tr["n"], r_tr["volA_l"], 0), flush=True)
        out_all[nazev] = {"i10": r_i10, "zk_v3_noc": r_zk, "trenink_100": r_tr}
        M = Mm.unload()
        del Mm
        torch.cuda.empty_cache()

    (TU / "gem_02_vysledky.json").write_text(json.dumps(out_all, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nHOTOVO za {(time.time()-t0)/60:.1f} min -> gem_02_vysledky.json", flush=True)

if __name__ == "__main__":
    main()
