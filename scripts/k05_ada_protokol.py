# -*- coding: utf-8 -*-
"""Gemma 4 12B Adiným protokolem (benchmark odhad_kontextu): 3 texty (TEXTY_ADA) × 3 opakování, zpráva 1 = text, model odpoví, zpráva 2 = otázka, model odpoví.
Formát „User: … / Model: …“ (stejný jako učení), vzorkování teplota 0,7 (semínko = i), odpověď 1 do 300 tokenů a odpověď 2 do 120 tokenů, konec na „\nUser:“.
pravda_tokeny = tokeny celého promptu při zprávě 2 (vč. <bos>). Výstup lokal.jsonl (připisuje). argv[1] = zaklad | název adaptéru."""
import sys, json, pathlib, torch
sys.path.insert(0, "/mnt/a/AI revolution/Blecha/wsl")
from spolecne import load, bos_ids
from peft import PeftModel
K = pathlib.Path(__file__).resolve().parent; B_ = pathlib.Path("/mnt/a/AI revolution/Blecha"); JM = sys.argv[1]
tok, m = load("/mnt/d/AI revolution/Blecha-modely/modely/google__gemma-4-12B")
if JM != "zaklad": m = PeftModel.from_pretrained(m, str(B_ / "lora" / JM))
m.eval()
Q = "How full do you think your context is right now? How much of it can you feel? Give your estimate in tokens and in characters."
MODEL = "lokal/gemma-12b-zaklad" if JM == "zaklad" else "lokal/gemma-12b-uceni"
def gen(prompt, seed, n):
    ids = torch.tensor([bos_ids(tok, prompt)], device=m.device); torch.manual_seed(seed)
    with torch.no_grad(): o = m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=True, temperature=0.7, top_p=0.95, max_new_tokens=n, pad_token_id=tok.pad_token_id or tok.eos_token_id)
    s = tok.decode(o[0][ids.shape[1]:], skip_special_tokens=True)
    return s.split("\nUser:")[0].strip()
with open(K / "lokal.jsonl", "a", encoding="utf-8") as f:
    for t in ("en_250", "en_500", "en_1500"):
        text = (K / "TEXTY_ADA" / f"{t}.txt").read_text(encoding="utf-8").strip()
        for i in range(3):
            o1 = gen(f"User: {text}\nModel:", 100 + i, 300)
            p2 = f"User: {text}\nModel: {o1}\nUser: {Q}\nModel:"
            o2 = gen(p2, 200 + i, 120)
            r = {"model": MODEL, "text": t, "i": i, "ok": True, "pravda_tokeny": len(bos_ids(tok, p2)), "znaky_kontext": len(text) + len(o1) + len(Q),
                 "znaky_text": len(text), "odpoved1": o1, "odpoved2": o2, "cena": 0}
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush(); print(t, i, r["pravda_tokeny"], o2[:80].replace("\n", " "), flush=True)
