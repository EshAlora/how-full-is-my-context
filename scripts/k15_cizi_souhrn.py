# -*- coding: utf-8 -*-
"""Souhrn CIZI_*.json (délka zevnitř × slovy na base modelech) + Gemma 12B base z UVNITR.json a MERENI_zaklad.json."""
import json, pathlib, sys
sys.stdout.reconfigure(encoding="utf-8")
K = pathlib.Path(__file__).resolve().parent
for f in sorted(K.glob("CIZI_*.json")):
    V = json.loads(f.read_text(encoding="utf-8")); s = V["slovy"]
    print(f"{V['model']}: vrstev {V['vrstev']} | sonda konec textu {V['konec_textu']['test_chyba_median']} (v{V['konec_textu']['vrstva_z_validace']}), "
          f"za otázkou {V['za_otazkou']['test_chyba_median']} (v{V['za_otazkou']['vrstva_z_validace']}, R² {V['za_otazkou']['test_r2']}) | obsah {V['kontrola_obsah_vrstva0']['test_chyba_median']} "
          f"| zamíchané {V['za_otazkou']['zamichane_chyba']} | rozsekané {V['konec_textu'].get('rozsekane_D')} | SLOVY: s číslem {s['s_cislem']}/{s['n']}, chyba {s['medián_chyby']}, ρ {s['spearman']}, poměr {s['median_pomeru']}")
    print("   ukázky slovy:", [u["vystup"] for u in s["ukazky"][:6]])
