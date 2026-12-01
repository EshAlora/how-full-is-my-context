# -*- coding: utf-8 -*-
"""SPOLEČNÝ PROMPT (i34) — jedna funkce pro učení i měření.
Replikuje PŘESNĚ trenuj_chat.py FORMAT=jmena (řádky v build(), JMENA větev):
  ids  = [BOS] + enc("User: {content}\n") + enc("Model:") + enc(" {odpověď}\n")
  lab  = -100 × (vše kromě) + enc(" {odpověď}\n")           → LOSS JEN na odpovědi
CHYBA 1. 12. (nález i33): měření tokenizovala prompt najednou (33 tokenů) místo
po kusech (35) → jiný prompt → všechna měření adaptérů neplatí.
Použití: from i34_prompt import enc, prompt_ids, over_toky, radek_trénink"""
import torch


def enc(tok, text):
    return tok(text, add_special_tokens=False)["input_ids"]


def prompt_ids(tok, obsah):
    """měřicí prompt: [BOS] + enc("User: {obsah}\n") + enc("Model:")"""
    return ([tok.bos_token_id] + enc(tok, "User: " + obsah + "\n") + enc(tok, "Model:")
            if tok.bos_token_id is not None
            else enc(tok, "User: " + obsah + "\n") + enc(tok, "Model:"))


def radek_trenink(tok, r):
    """tréninková sekvence + labely přesně jako trenuj_chat.py (jmena, mluvci A=User B=Model).
    Vrací (ids, labels): loss JEN na tokenech odpovědi (tj. enc(" {A/B}\n"))."""
    mluvci = r.get("mluvci", {})
    mA, mB = mluvci.get("A", "A"), mluvci.get("B", "B")
    ids, lab = [], []
    if tok.bos_token_id is not None:
        ids = [tok.bos_token_id]; lab = [-100]
    for m in r["messages"]:
        if m["role"] == "assistant":
            head = enc(tok, mB + ":"); body = enc(tok, " " + m["content"] + "\n")
            ids += head + body; lab += [-100] * len(head) + ([-100] * len(body) if m.get("neucit") else body)
        else:
            x = enc(tok, mA + ": " + m["content"] + "\n")
            ids += x; lab += [-100] * len(x)
    return ids, lab


def over_toky(tok, r):
    """POJISTKA: měřicí prompt musí být prefixem tréninkové sekvence token po tokenu.
    Vrací (ids, labels); při neshodě hodí ValueError (měření NESMÍ běžet dál)."""
    ids, lab = radek_trenink(tok, r)
    p = prompt_ids(tok, r["messages"][0]["content"])
    if ids[:len(p)] != p:
        raise ValueError(f"TOKENY NESHODUJI: měřicí prompt ({len(p)}) není prefixem "
                         f"tréninkové sekvence ({len(ids)}); r={r['messages'][0]['content'][:60]}")
    return ids, lab
