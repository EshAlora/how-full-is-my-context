# -*- coding: utf-8 -*-
"""Kolik tokenů slovníku Gemma 4 připadá na jednotlivá písma (Ashi 16. 11.: dá se vyhodit azbuka, arabština, čínština?). Jen tokenizér, CPU."""
import unicodedata, collections
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/mnt/d/AI revolution/Blecha-modely/modely/google__gemma-4-12B")
v = tok.get_vocab(); c = collections.Counter()
def pismo(t):
    s = t.replace("▁", "")
    if not s: return "mezery/prázdné"
    if s.startswith("<") and s.endswith(">"): return "zvláštní"
    druhy = set()
    for ch in s:
        if ch.isdigit(): druhy.add("číslice"); continue
        if not ch.isalpha():
            druhy.add("emoji/symboly" if ord(ch) > 0x2000 else "interpunkce"); continue
        n = unicodedata.name(ch, "")
        for k, w in (("LATIN", "latinka"), ("CYRILLIC", "azbuka"), ("ARABIC", "arabské"), ("CJK", "čínské/japonské kandži"), ("HIRAGANA", "japonské kana"), ("KATAKANA", "japonské kana"),
                     ("HANGUL", "korejské"), ("GREEK", "řecké"), ("HEBREW", "hebrejské"), ("DEVANAGARI", "indická písma"), ("BENGALI", "indická písma"), ("TAMIL", "indická písma"),
                     ("TELUGU", "indická písma"), ("THAI", "thajské"), ("GEORGIAN", "ostatní"), ("ARMENIAN", "ostatní"), ("ETHIOPIC", "ostatní")):
            if n.startswith(k) or k in n.split()[0:1]: druhy.add(w); break
        else: druhy.add("ostatní písma")
    pis = [d for d in druhy if d not in ("číslice", "interpunkce", "emoji/symboly")]
    if not pis: return "emoji/symboly" if "emoji/symboly" in druhy else ("číslice" if "číslice" in druhy else "interpunkce")
    return pis[0] if len(set(pis)) == 1 else "smíšené"
for t in v: c[pismo(t)] += 1
for k, n in c.most_common(): print(f"{k:24} {n:7}  {n/len(v):.1%}")
print("celkem", len(v))
