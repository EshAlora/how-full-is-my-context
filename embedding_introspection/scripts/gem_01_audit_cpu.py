# -*- coding: utf-8 -*-
"""Nezávislý CPU audit (gem_01):
1) i34_prompt.py vs trenuj_chat.py (FORMAT=jmena) token po tokenu
2) Kontrola tokenizace slov uvnitř promptu (A: w1 / w2\nB: w3 / w4) vs tok(' ' + w)
3) Kontrola labelů proti vlastní tabulce embed_tokens (centrované i necentrované kosiny)
4) Kontrola MINI1/MINI2, V3 vlastního vs dvojčete, nočního běhu a překryvů slov
5) Kontrola rozdělení slov v i23_mlp_pojistka.py (slova.json + stavy_slov.npz)
"""
import json, pathlib, re, sys
from collections import Counter
import numpy as np
from safetensors import safe_open
from transformers import AutoTokenizer

sys.path.insert(0, "/mnt/a/AI revolution/Blecha/wsl")
sys.path.insert(0, "/mnt/a/AI revolution/Blecha/jana/introspekce_slovniku")
from spolecne import bos_ids
import i34_prompt as P

MD = "/mnt/a/AI revolution/Blecha/modely/google__gemma-4-E4B-it"
TU = pathlib.Path("/mnt/a/AI revolution/Blecha/jana/introspekce_slovniku")
D = pathlib.Path("/mnt/d/AI revolution/Blecha-modely/slovniky_obri/introspekce")

tok = AutoTokenizer.from_pretrained(MD)
print("=== 1. TOKENIZER & CHAT SABLONA ===")
print("bos_token:", repr(tok.bos_token), tok.bos_token_id)
print("eos_token:", repr(tok.eos_token), tok.eos_token_id)
print("pad_token:", repr(tok.pad_token), tok.pad_token_id)
print("bos_ids(tok, '')[:1]:", bos_ids(tok, "")[:1])
for s in [" A", " B", "A", "B", " A\n", " B\n", "\n", "User:", "Model:", "User: ", "Model: "]:
    ids = tok(s, add_special_tokens=False)["input_ids"]
    print(f"  enc({s!r}) = {ids} -> {[tok.decode([i]) for i in ids]}")

# Chat template demo
sample_msgs = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "A"}]
try:
    ct = tok.apply_chat_template(sample_msgs, tokenize=False)
    print("Chat template (Gemma IT):", repr(ct[:160]))
except Exception as e:
    print("Chat template error:", e)

def build_trenuj_chat(r, maxlen=1024):
    """Presna kopie vetve JMENA z trenuj_chat.py (radky 102-115)."""
    enc = lambda s: tok(s, add_special_tokens=False).input_ids
    mluvci = r.get("mluvci")
    mA, mB = (mluvci or {}).get("A", "A"), (mluvci or {}).get("B", "B")
    ids = bos_ids(tok, "")[:1] if tok.bos_token_id is not None else []
    lab = [-100] * len(ids)
    for m in r["messages"]:
        if m["role"] == "system":
            x = enc(m["content"].strip() + "\n"); ids += x; lab += [-100] * len(x); continue
        if m["role"] == "assistant":
            head = enc(mB + ":"); body = enc(" " + m["content"] + "\n")
            ids += head + body; lab += [-100] * len(head) + ([-100] * len(body) if m.get("neucit") else body)
        else:
            x = enc(mA + ": " + m["content"] + "\n"); ids += x; lab += [-100] * len(x)
    ids, lab = ids[:maxlen], lab[:maxlen]
    return ids, lab

print("\n=== 2. OVERENI i34_prompt vs trenuj_chat & DELKY & TOKENY SLOV ===")
soubory = [
    ("MINI1_TRENINK.jsonl", 256),
    ("MINI2_TRENINK.jsonl", 256),
    ("TRENINK_V3_S1.jsonl", 192),
    ("TRENINK_V3_S2.jsonl", 192),
    ("TRENINK_V3_S3.jsonl", 192),
    ("ZKOUSKA_V3_VLASTNI.jsonl", 192),
    ("TRENINK_V3_DVOJCE_S1.jsonl", 192),
    ("TRENINK_V3_DVOJCE_S2.jsonl", 192),
    ("TRENINK_V3_DVOJCE_S3.jsonl", 192),
    ("ZKOUSKA_V3_DVOJCE.jsonl", 192),
    ("TRENINK_SLOVNIK_VELKA.jsonl", 256),
    ("TRENINK_SLOVNIK_DVOJCE.jsonl", 256),
]

def extrahuj_slova(content):
    m = re.search(r"A: (\S+) / (\S+)\nB: (\S+) / (\S+)", content)
    return (m.group(1), m.group(2), m.group(3), m.group(4)) if m else None

for fn, maxlen in soubory:
    rows = [json.loads(l) for l in open(TU / fn, encoding="utf-8")]
    neshod_tc = 0
    neshod_pref = 0
    orez = 0
    neshod_slovo = 0
    neshod_priklad = None
    max_len_real = 0
    # testujeme vsechny u malych, prvnich 500 u velkych
    vzorek = rows if len(rows) <= 500 else rows[:500]
    for r in vzorek:
        tc_ids, tc_lab = build_trenuj_chat(r, maxlen=maxlen)
        i34_ids, i34_lab = P.radek_trenink(tok, r)
        p_ids = P.prompt_ids(tok, r["messages"][0]["content"])
        max_len_real = max(max_len_real, len(i34_ids))
        if len(i34_ids) > maxlen:
            orez += 1
        if tc_ids != i34_ids or tc_lab != i34_lab:
            neshod_tc += 1
        if tc_ids[:len(p_ids)] != p_ids:
            neshod_pref += 1
        # kontrola, jestli se 4 slova v promptu tokenizuji jako tok(" " + w)
        ws = extrahuj_slova(r["messages"][0]["content"])
        if ws:
            # najdi radek "A: w1 / w2\nB: w3 / w4" uvnitr p_ids
            w_tids = [tok(" " + w, add_special_tokens=False)["input_ids"] for w in ws]
            for w, tid in zip(ws, w_tids):
                if len(tid) != 1 or tid[0] not in p_ids:
                    neshod_slovo += 1
                    if neshod_priklad is None:
                        neshod_priklad = (w, tid, [tok.decode([x]) for x in p_ids])
    # porovnani najednou vs po kusech na prvnim radku
    r0 = rows[0]
    p_piece = P.prompt_ids(tok, r0["messages"][0]["content"])
    p_whole = tok("User: " + r0["messages"][0]["content"] + "\nModel:", add_special_tokens=True)["input_ids"]
    diff_whole = len(p_whole) - len(p_piece)
    print(f"{fn:30s} n={len(rows):5d} (chk {len(vzorek):3d}) | neshod_tc={neshod_tc} neshod_pref={neshod_pref} orez>{maxlen}={orez} max_len={max_len_real} | whole-piece={diff_whole:+d} | slovo_neshod={neshod_slovo}")
    if neshod_priklad:
        print("   PRIKLAD NESHODY SLOVA:", neshod_priklad[:2])

# Ukaz konkretne kde se lisi whole vs piecewise na ZKOUSKA_V3_VLASTNI[0]
r0 = json.loads(open(TU / "ZKOUSKA_V3_VLASTNI.jsonl", encoding="utf-8").readline())
p_piece = P.prompt_ids(tok, r0["messages"][0]["content"])
p_whole = tok("User: " + r0["messages"][0]["content"] + "\nModel:", add_special_tokens=True)["input_ids"]
print("\nDetail whole vs piecewise (ZKOUSKA_V3_VLASTNI[0]):")
print("  len piecewise:", len(p_piece), "len whole:", len(p_whole))
for idx in range(max(len(p_piece), len(p_whole))):
    a = p_piece[idx] if idx < len(p_piece) else None
    b = p_whole[idx] if idx < len(p_whole) else None
    if a != b:
        print(f"  prvni rozdil na pozici {idx}:")
        print("    piecewise tail:", [(i, tok.decode([i])) for i in p_piece[max(0, idx-2):]])
        print("    whole     tail:", [(i, tok.decode([i])) for i in p_whole[max(0, idx-2):]])
        break

# Detail tokenizace "A: w1 / w2\nB: w3 / w4"
ws0 = extrahuj_slova(r0["messages"][0]["content"])
seg = f"A: {ws0[0]} / {ws0[1]}\nB: {ws0[2]} / {ws0[3]}"
seg_ids = tok(seg, add_special_tokens=False)["input_ids"]
print("\nTokenizace bloku slov:", [(i, tok.decode([i])) for i in seg_ids])
print("Ocekavane IDs (' ' + w):", [(w, tok(' ' + w, add_special_tokens=False)['input_ids']) for w in ws0])

print("\n=== 3. KONTROLA TABULKY EMBED_TOKENS A LABELU ===")
embed = None
for sb in sorted(pathlib.Path(MD).glob("*.safetensors")):
    with safe_open(str(sb), "pt") as f:
        k = [x for x in f.keys() if x.endswith("embed_tokens.weight") and "vision" not in x and "audio" not in x and "per_layer" not in x]
        if k:
            embed = f.get_tensor(k[0]).float().numpy()
            print(f"Nactena tabulka {k[0]} tvaru {embed.shape}")
            break

# Rekonstrukce poolu slov pro centrovanou kosinovou podobnost
W = json.load(open(D / "slova.json"))
CET = {l.split("\t")[0] for k, l in enumerate(open("/mnt/d/AI revolution/Blecha-modely/data_cs_en/stats/cetnosti_eng_Latn.tsv", encoding="utf-8")) if k < 8000}
i10 = json.load(open(TU / "gemma_e4b.json"))
vyh10 = {w for _, p, q in i10["polozky"] for w in (p[0], p[1], q[0], q[1])}
pool_w, pool_tid = [], []
for w in W:
    e = tok(" " + w, add_special_tokens=False)["input_ids"]
    if len(w) >= 4 and w in CET and len(e) == 1 and w not in vyh10:
        pool_w.append(w); pool_tid.append(e[0])
E_pool = embed[pool_tid]
E_cent = E_pool - E_pool.mean(0)
E_cent = E_cent / (np.linalg.norm(E_cent, axis=1, keepdims=True) + 1e-9)
E_raw = E_pool / (np.linalg.norm(E_pool, axis=1, keepdims=True) + 1e-9)
W2I = {w: idx for idx, w in enumerate(pool_w)}

def over_labely(fn, je_v3=True):
    rows = [json.loads(l) for l in open(TU / fn, encoding="utf-8")]
    shoda_cent, shoda_raw, shoda_meta_z, tie_cis, n_chk = 0, 0, 0, 0, 0
    max_err_cis = 0.0
    for r in rows:
        ws = extrahuj_slova(r["messages"][0]["content"])
        ans = r["messages"][1]["content"]
        if je_v3:
            m = re.search(r"A: (-?\d+\.\d+) B: (-?\d+\.\d+)\. Answer: ([AB])", ans)
            cA_txt, cB_txt, lab = float(m.group(1)), float(m.group(2)), m.group(3)
            if cA_txt == cB_txt:
                tie_cis += 1
        else:
            lab = ans.strip()
            cA_txt = cB_txt = None
        if all(w in W2I for w in ws):
            n_chk += 1
            ia = [W2I[w] for w in ws]
            ccA = float(E_cent[ia[0]] @ E_cent[ia[1]])
            ccB = float(E_cent[ia[2]] @ E_cent[ia[3]])
            crA = float(E_raw[ia[0]] @ E_raw[ia[1]])
            crB = float(E_raw[ia[2]] @ E_raw[ia[3]])
            shoda_cent += ((ccA > ccB) == (lab == "A"))
            shoda_raw += ((crA > crB) == (lab == "A"))
            if "zA" in r and "zB" in r:
                shoda_meta_z += ((r["zA"] > r["zB"]) == (lab == "A"))
            if cA_txt is not None:
                max_err_cis = max(max_err_cis, abs(round(ccA, 2) - cA_txt), abs(round(ccB, 2) - cB_txt))
    print(f"{fn:30s} n={len(rows):5d} (v poolu {n_chk:5d}) | shoda_cent={100*shoda_cent/max(n_chk,1):.1f}% shoda_raw={100*shoda_raw/max(n_chk,1):.1f}% shoda_meta_z={100*shoda_meta_z/max(n_chk,1):.1f}% tie_cis={tie_cis} max_err_cis={max_err_cis:.3f}")

for fn, v3 in [
    ("MINI1_TRENINK.jsonl", False),
    ("TRENINK_V3_S1.jsonl", True),
    ("TRENINK_V3_S2.jsonl", True),
    ("TRENINK_V3_S3.jsonl", True),
    ("ZKOUSKA_V3_VLASTNI.jsonl", True),
    ("TRENINK_SLOVNIK_VELKA.jsonl", False),
    ("TRENINK_SLOVNIK_DVOJCE.jsonl", False),
]:
    over_labely(fn, v3)

print("\n=== 4. AUDIT DVOJCETE (V3 i NOCNI BEH) A PREKRYVU SLOV ===")
def slova_v_souboru(fn):
    s = set()
    for l in open(TU / fn, encoding="utf-8"):
        ws = extrahuj_slova(json.loads(l)["messages"][0]["content"])
        if ws: s.update(ws)
    return s

w_v3_tr = slova_v_souboru("TRENINK_V3_S1.jsonl") | slova_v_souboru("TRENINK_V3_S2.jsonl") | slova_v_souboru("TRENINK_V3_S3.jsonl")
w_v3_d_tr = slova_v_souboru("TRENINK_V3_DVOJCE_S1.jsonl") | slova_v_souboru("TRENINK_V3_DVOJCE_S2.jsonl") | slova_v_souboru("TRENINK_V3_DVOJCE_S3.jsonl")
w_v3_zk = slova_v_souboru("ZKOUSKA_V3_VLASTNI.jsonl")
w_v3_d_zk = slova_v_souboru("ZKOUSKA_V3_DVOJCE.jsonl")
w_noc_v = slova_v_souboru("TRENINK_SLOVNIK_VELKA.jsonl")
w_noc_d = slova_v_souboru("TRENINK_SLOVNIK_DVOJCE.jsonl")
w_mini1 = slova_v_souboru("MINI1_TRENINK.jsonl")

print(f"Prekryv slov V3_TR n ZKOUSKA_V3_VLASTNI: {len(w_v3_tr & w_v3_zk)} (z {len(w_v3_zk)} slov zkousky)")
print(f"Prekryv slov V3_DVOJCE_TR n ZKOUSKA_V3_VLASTNI: {len(w_v3_d_tr & w_v3_zk)}")
print(f"Prekryv slov V3_DVOJCE_TR n ZKOUSKA_V3_DVOJCE: {len(w_v3_d_tr & w_v3_d_zk)}")
print(f"Prekryv slov NOC_VELKA n ZKOUSKA_V3_VLASTNI: {len(w_noc_v & w_v3_zk)} (z {len(w_v3_zk)} slov zkousky!)")
print(f"Prekryv slov NOC_VELKA n i10 (gemma_e4b): {len(w_noc_v & vyh10)} (z {len(vyh10)} slov i10)")
print(f"Prekryv slov NOC_DVOJCE n i10 (gemma_e4b): {len(w_noc_d & vyh10)}")

# Detail V3 dvojce: rozdil |oA-oB|, |zA-zB|, tie v cislech, shoda paru mezi vlastni a dvojce
for fn in ["TRENINK_V3_DVOJCE_S1.jsonl", "TRENINK_V3_DVOJCE_S2.jsonl", "TRENINK_V3_DVOJCE_S3.jsonl", "ZKOUSKA_V3_DVOJCE.jsonl"]:
    rows = [json.loads(l) for l in open(TU / fn, encoding="utf-8")]
    do = [abs(r["oA"] - r["oB"]) for r in rows]
    dz = [abs(r["zA"] - r["zB"]) for r in rows]
    ties, cis_diff = 0, []
    shoda_s_vlastni = 0
    for r in rows:
        m = re.search(r"A: (-?\d+\.\d+) B: (-?\d+\.\d+)\. Answer: ([AB])", r["messages"][1]["content"])
        c1, c2, lab = float(m.group(1)), float(m.group(2)), m.group(3)
        if c1 == c2: ties += 1
        cis_diff.append(abs(c1 - c2))
        ws = extrahuj_slova(r["messages"][0]["content"])
        if all(w in W2I for w in ws):
            ia = [W2I[w] for w in ws]
            ccA = float(E_cent[ia[0]] @ E_cent[ia[1]])
            ccB = float(E_cent[ia[2]] @ E_cent[ia[3]])
            shoda_s_vlastni += ((ccA > ccB) == (lab == "A"))
    print(f"{fn:30s} | med|do|={np.median(do):.3f} max|do|={np.max(do):.3f} | med|dz|={np.median(dz):.2f} | cis_tie={ties}/{len(rows)} ({100*ties/len(rows):.1f}%) med|dcis|={np.median(cis_diff):.2f} | shoda_s_E4B={100*shoda_s_vlastni/len(rows):.1f}%")

# Porovnani NOC_VELKA vs NOC_DVOJCE
nv = [json.loads(l) for l in open(TU / "TRENINK_SLOVNIK_VELKA.jsonl", encoding="utf-8")]
nd = [json.loads(l) for l in open(TU / "TRENINK_SLOVNIK_DVOJCE.jsonl", encoding="utf-8")]
stejne_otazky = sum(a["messages"][0]["content"] == b["messages"][0]["content"] for a, b in zip(nv, nd))
stejne_labely = sum(a["messages"][1]["content"] == b["messages"][1]["content"] for a, b in zip(nv, nd))
do_nd = [abs(r["oA"] - r["oB"]) for r in nd]
dz_nd = [abs(r["zA"] - r["zB"]) for r in nd]
nd_ok_o = sum(((r["oA"] > r["oB"]) == (r["messages"][1]["content"] == "A")) for r in nd)
nd_lA = sum(r["messages"][1]["content"] == "A" for r in nd)
nv_lA = sum(r["messages"][1]["content"] == "A" for r in nv)
print(f"\nNOC VELKA vs DVOJCE: n={len(nv)}/{len(nd)}, stejne_otazky={stejne_otazky}, stejne_labely={stejne_labely} ({100*stejne_labely/len(nv):.1f}%)")
print(f"  VELKA label A={100*nv_lA/len(nv):.1f}%, DVOJCE label A={100*nd_lA/len(nd):.1f}%, DVOJCE label==(oA>oB)={100*nd_ok_o/len(nd):.1f}%")
print(f"  med|dz|={np.median(dz_nd):.2f}, med|do|={np.median(do_nd):.2f}, p(|do|<0.2)={100*np.mean([x<0.2 for x in do_nd]):.1f}%")
# Kolik z 300 polozek ZKOUSKA_V3_VLASTNI ma vsechna 4 slova nevidena v NOC_VELKA?
zk_v = [json.loads(l) for l in open(TU / "ZKOUSKA_V3_VLASTNI.jsonl", encoding="utf-8")]
cistych_pro_noc = sum(all(w not in w_noc_v for w in extrahuj_slova(r["messages"][0]["content"])) for r in zk_v)
print(f"  Polozek ZKOUSKA_V3_VLASTNI se vsemi 4 slovy nevidenymi v NOC_VELKA: {cistych_pro_noc}/{len(zk_v)}")

print("\n=== 5. AUDIT i23_mlp_pojistka.py (slova.json) ===")
slova_i23 = []
for w in W:
    if not (4 <= len(w) <= 12) or not w.isascii() or not w.isalpha():
        continue
    ids = tok(" " + w, add_special_tokens=False)["input_ids"]
    if len(ids) == 1 and len(slova_i23) < 1000:
        slova_i23.append((w, ids[0]))
ws_i23 = [w for w, _ in slova_i23]
tids_i23 = [i for _, i in slova_i23]
print(f"i23 pocet slov: {len(ws_i23)}, unikatnich slov: {len(set(ws_i23))}, unikatnich tid: {len(set(tids_i23))}")
print(f"i23 prekryv 0..799 vs 800..999: {len(set(ws_i23[:800]) & set(ws_i23[800:]))}")
print(f"i23 prvnich 10 slov: {ws_i23[:10]}")
print(f"i23 poslednich 10 slov: {ws_i23[-10:]}")
print(f"i23 prumerne tid 0..799: {np.mean(tids_i23[:800]):.1f}, 800..999: {np.mean(tids_i23[800:]):.1f}")
print(f"i23 je serazeno abecedne? {ws_i23 == sorted(ws_i23)}")
print(f"i23 prvni pismena 0..799: {Counter(w[0] for w in ws_i23[:800]).most_common(5)}")
print(f"i23 prvni pismena 800..999: {Counter(w[0] for w in ws_i23[800:]).most_common(5)}")
