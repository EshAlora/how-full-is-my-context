# -*- coding: utf-8 -*-
"""Souhrn UVNITR.json bez tabulek po vrstvách (jen čtení)."""
import json, pathlib, sys
sys.stdout.reconfigure(encoding="utf-8")
V = json.loads((pathlib.Path(__file__).resolve().parent / "UVNITR.json").read_text(encoding="utf-8"))
print("typy vrstev:", V["typy_vrstev"])
for mj, o in V["modely"].items():
    print("=====", mj)
    for poz in ("konec_textu", "za_otazkou"):
        x = o[poz]; print(poz, {k: v for k, v in x.items() if k != "po_vrstvach"})
        print("  val chyba po vrstvách:", [r["val_chyba"] for r in x["po_vrstvach"]])
    print("obsah v0:", o["kontrola_obsah_vrstva0"])
    h = o.get("presypaci_hodiny")
    if h:
        print("hodiny: n", h["n_textu"], "|rho|>0.8:", h["hlav_s_abs_rho_nad_0_8"], "/", h["hlav_celkem"])
        for r in h["nejsilnejsi_hlavy"][:12]: print("  ", r)
