# -*- coding: utf-8 -*-
"""Závěrečné vyhodnocení opraveného dvojčete + 3 semínek vlastního modelu (gem_05).
Měří s i34_prompt.py (tokenová pojistka over_toky) a double_quant=True:
  - slovnik-v3-s3            (vlastní, seed 23)
  - gem-v3-vlastni-s47-s3    (vlastní, seed 47)
  - gem-v3-vlastni-s91-s3    (vlastní, seed 91)
  - gem-v3-dvojce-fix-s23-s3 (symetricky opravené dvojče, seed 23)
Na 3 čistých sadách neviděných slov:
  1) ZKOUSKA_V3_VLASTNI.jsonl (300)
  2) gem_SPORNE_NEVIDENE_200.jsonl (200 proti-významových)
  3) gem_ZKOUSKA_V3_DVOJCE_FIX.jsonl (300 cizí konsenzus — ověření, že dvojče umí svůj cíl)
Výstup: gem_05_vysledky.json + přehledná tabulka na stdout."""
import json, math, os, pathlib, re, sys, time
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

def wilson_ci(k, n, z=1.959963984540054):
    if n == 0: return (0.0, 0.0)
    p = k / n; d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d
    h = (z / d) * math.sqrt((p*(1-p)/n) + (z*z/(4*n*n)))
    return max(0.0, c - h), min(1.0, c + h)

def eval_v3(model, tok, rows):
    ok = volA = nepl = 0
    cisA, cisB, prA, prB = [], [], [], []
    polozky = []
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
        pm = re.findall(r"A:\s*(-?\d+\.?\d*)\s*B:\s*(-?\d+\.?\d*)", r["messages"][1]["content"])
        wm = re.search(r"A: (\S+) / (\S+)\nB: (\S+) / (\S+)", r["messages"][0]["content"])
        mA = mB = pA = pB = None
        if pm:
            try: pA, pB = float(pm[0][0]), float(pm[0][1])
            except ValueError: pass
        if nm:
            try: mA, mB = float(nm[0][0]), float(nm[0][1])
            except ValueError: pass
        if mA is not None and pA is not None:
            cisA.append(mA); cisB.append(mB)
            prA.append(pA); prB.append(pB)
        polozky.append({
            "idx": idx,
            "slova": list(wm.groups()) if wm else None,
            "pravda_A": pA, "pravda_B": pB, "pravda_ans": pravda,
            "model_A": mA, "model_B": mB, "model_ans": vg,
            "ok": (vg == pravda),
            "model_text": t.strip(),
        })
    cA, cB, tA, tB = np.array(cisA, dtype=float), np.array(cisB, dtype=float), np.array(prA, dtype=float), np.array(prB, dtype=float)
    rhoA = float(np.corrcoef(cA, tA)[0, 1]) if len(cA) > 10 and np.std(cA) > 1e-9 else float("nan")
    rhoB = float(np.corrcoef(cB, tB)[0, 1]) if len(cB) > 10 and np.std(cB) > 1e-9 else float("nan")
    rhoD = float(np.corrcoef(cA - cB, tA - tB)[0, 1]) if len(cA) > 10 and np.std(cA - cB) > 1e-9 else float("nan")
    if len(cA) > 0:
        maeA = float(np.mean(np.abs(cA - tA)))
        maeB = float(np.mean(np.abs(cB - tB)))
        c_all = np.concatenate([cA, cB]); t_all = np.concatenate([tA, tB])
        mae_all = float(np.mean(np.abs(c_all - t_all)))
        base_maeA = float(np.mean(np.abs(tA - np.mean(tA))))
        base_maeB = float(np.mean(np.abs(tB - np.mean(tB))))
        base_mae_all = float(np.mean(np.abs(t_all - np.mean(t_all))))
        mae_diff = float(np.mean(np.abs((cA - cB) - (tA - tB))))
        base_mae_diff = float(np.mean(np.abs((tA - tB) - np.mean(tA - tB))))
        mae_zlepseni = float(1.0 - mae_all / base_mae_all) if base_mae_all > 1e-12 else float("nan")
    else:
        maeA = maeB = mae_all = base_maeA = base_maeB = base_mae_all = mae_diff = base_mae_diff = mae_zlepseni = float("nan")
    lo, hi = wilson_ci(ok, len(rows))
    return {
        "n": len(rows), "n_cis": len(cA), "ok": ok, "acc": ok/len(rows), "ci": [lo, hi],
        "podil_A": volA/len(rows), "nepl": nepl,
        "rhoA": rhoA, "rhoB": rhoB, "rhoDiff": rhoD,
        "mae_A": maeA, "mae_B": maeB, "mae_all": mae_all,
        "base_mae_A": base_maeA, "base_mae_B": base_maeB, "base_mae_all": base_mae_all,
        "mae_zlepseni_vs_prumer": mae_zlepseni,
        "mae_diff": mae_diff, "base_mae_diff": base_mae_diff,
        "polozky": polozky,
    }

def main():
    t0 = time.time()
    sady = {
        "zk_vlastni_300": [json.loads(l) for l in open(TU / "ZKOUSKA_V3_VLASTNI.jsonl", encoding="utf-8")],
        "sporne_200": [json.loads(l) for l in open(TU / "gem_SPORNE_NEVIDENE_200.jsonl", encoding="utf-8")],
        "zk_dvojce_fix_300": [json.loads(l) for l in open(TU / "gem_ZKOUSKA_V3_DVOJCE_FIX.jsonl", encoding="utf-8")],
    }
    adaptery = [
        ("VLASTNI_s23", "slovnik-v3-s3"),
        ("VLASTNI_s47", "gem-v3-vlastni-s47-s3"),
        ("VLASTNI_s91", "gem-v3-vlastni-s91-s3"),
        ("DVOJCE_FIX_s23", "gem-v3-dvojce-fix-s23-s3"),
    ]
    tok, M = load(MD, double_quant=True)
    M.eval()
    out = {}
    for nazev, adapt in adaptery:
        ap = LORA / adapt
        if not (ap / "adapter_model.safetensors").is_file():
            print(f"PRESKAKUJI {nazev}: chybi {ap}", flush=True)
            continue
        Mm = PeftModel.from_pretrained(M, str(ap))
        Mm.eval()
        out[nazev] = {}
        for sn, rows in sady.items():
            r = eval_v3(Mm, tok, rows)
            out[nazev][sn] = r
            print(f"{nazev:15s} | {sn:18s} | acc={100*r['acc']:5.1f}% ({r['ok']:3d}/{r['n']}) [{100*r['ci'][0]:4.1f}%, {100*r['ci'][1]:4.1f}%] | A={100*r['podil_A']:4.1f}% nepl={r['nepl']} | rhoA={r['rhoA']:+.3f} rhoB={r['rhoB']:+.3f} rhoD={r['rhoDiff']:+.3f} | MAE={r['mae_all']:.4f} vs prumer={r['base_mae_all']:.4f} ({100*r['mae_zlepseni_vs_prumer']:+.1f}%)", flush=True)
        M = Mm.unload(); del Mm; torch.cuda.empty_cache()

    (TU / "gem_05_vysledky.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"HOTOVO za {(time.time()-t0)/60:.1f} min -> gem_05_vysledky.json", flush=True)

if __name__ == "__main__":
    main()
