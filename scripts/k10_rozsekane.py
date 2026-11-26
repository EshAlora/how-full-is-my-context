# -*- coding: utf-8 -*-
"""Rozsekané tokeny (PREDIKCE_ROZSEKANE.md). Text se podá jako input_ids rozsekané na dvojice / jednotlivé znaky (dekódováno stejně), prefix a otázka kanonicky.
Naučená 12B i základ: odhad počtu tokenů (greedy) a kontrola srozumitelnosti (zopakuj první větu → podobnost difflib). Výstup ROZSEKANE.json."""
import sys, json, re, difflib, pathlib, statistics as st, torch
sys.path.insert(0, "/mnt/a/AI revolution/Blecha/wsl")
from spolecne import load, bos_ids
from peft import PeftModel
K = pathlib.Path(__file__).resolve().parent; B_ = pathlib.Path("/mnt/a/AI revolution/Blecha")
tok, base = load("/mnt/d/AI revolution/Blecha-modely/modely/google__gemma-4-12B")
m = PeftModel.from_pretrained(base, str(B_ / "lora/kontext-odhad-12b-s23")); m.eval()
V = tok.get_vocab(); NL = tok("\n", add_special_tokens=False)["input_ids"]
def kusy(slovo, n):   # slovo s případnou mezerou na začátku → tokeny po n znacích (s „▁“ u prvního, když je mezera)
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
def gen(ids, n=12):
    ids = list(ids); n0 = len(ids)
    for _ in range(n):
        with torch.no_grad(): lg = m(input_ids=torch.tensor([ids], device=m.device), logits_to_keep=1).logits[0, -1]
        t = int(lg.argmax())
        if t in NL or t == tok.eos_token_id: break
        ids.append(t)
    return tok.decode(ids[n0:])
R = [json.loads(l) for l in open(K / "TEST_ROZSAH.jsonl", encoding="utf-8")]
R = [r for r in R if r["druh"] == "tokens" and 100 <= r["tokenu"] <= 400][:20]
pre = bos_ids(tok, "User: "); otaz = tok("\n\nHow many tokens are in the text above?\nModel:", add_special_tokens=False)["input_ids"]
opak = tok("\n\nRepeat the first sentence of the text above exactly.\nModel:", add_special_tokens=False)["input_ids"]
vys = []
for r in R:
    text = r["messages"][0]["content"].rsplit("\n\n", 1)[0].strip(); prvni = re.split(r"(?<=[.!?])\s", text, 1)[0][:200]
    kan = tok(text, add_special_tokens=False)["input_ids"]
    for jm, ids in (("K", kan), ("D", rozsekej(text, 2)), ("Z", rozsekej(text, 1))):
        if tok.decode(ids) != tok.decode(kan) or len(ids) > 1800: print("přeskakuji", jm, len(ids), flush=True); continue
        for model_jm in ("uceny", "zaklad"):
            ctx = m.disable_adapter() if model_jm == "zaklad" else torch.no_grad()
            with ctx:
                s = gen(pre + ids + otaz); n = re.search(r"\d+", s.replace(",", "").replace(" ", "")); odh = int(n.group(0)) if n else None
                o = gen(pre + ids + opak, 60); pod = difflib.SequenceMatcher(None, o.strip()[:200].lower(), prvni.lower()).ratio()
            vys.append({"podminka": jm, "model": model_jm, "kanonickych": len(kan), "podanych": len(ids), "odhad": odh, "odpoved": s.strip()[:40], "opakovani_podobnost": round(pod, 3), "opakovani": o.strip()[:120]})
            print(jm, model_jm, len(kan), len(ids), odh, round(pod, 2), flush=True)
souhrn = {}
for mj in ("uceny", "zaklad"):
    for p in ("K", "D", "Z"):
        v = [x for x in vys if x["model"] == mj and x["podminka"] == p]; ok = [x for x in v if x["odhad"]]
        if not v: continue
        souhrn[f"{mj}_{p}"] = {"n": len(v), "bez_cisla": len(v) - len(ok), "median_podanych_ku_kanonickym": st.median(x["podanych"] / x["kanonickych"] for x in v),
                               "median_odhad_ku_podanym": st.median(x["odhad"] / x["podanych"] for x in ok) if ok else None,
                               "median_odhad_ku_kanonickym": st.median(x["odhad"] / x["kanonickych"] for x in ok) if ok else None,
                               "median_podobnost_opakovani": st.median(x["opakovani_podobnost"] for x in v)}
print("SOUHRN", json.dumps(souhrn, ensure_ascii=False), flush=True)
(K / "ROZSEKANE.json").write_text(json.dumps({"souhrn": souhrn, "polozky": vys}, ensure_ascii=False, indent=1), encoding="utf-8")
