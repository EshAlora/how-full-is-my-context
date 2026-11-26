# -*- coding: utf-8 -*-
"""Graf: skutečná délka × odhad naučené Gemmy 12B (otázka na tokeny), i za hranicí učení (1800). TEST_ROZSAH + TEST_MIMO z MERENI_kontext-odhad-12b-s23.json.
Výstup _pro-autorku/Odhad kontextu/graf_odhad_delky.png + klouzavý medián poměru po pásmech."""
import json, pathlib, statistics as st
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
K = pathlib.Path(__file__).resolve().parent
D = json.load(open(K / "MERENI_kontext-odhad-12b-s23.json", encoding="utf-8"))
P = [(x["pravda"], x["odhad"]) for s in ("TEST_ROZSAH", "TEST_MIMO") for x in D[s] if x["druh"] == "tokens" and x["odhad"]]
P.sort()
pasma = [(0, 300), (300, 600), (600, 1000), (1000, 1800), (1800, 2600), (2600, 3500), (3500, 4500), (4500, 5500), (5500, 7100)]
for lo, hi in pasma:
    v = [(a, b) for a, b in P if lo <= a < hi]
    if v: print(f"{lo:5}–{hi:5}: n {len(v):3}, medián skutečnost {st.median(a for a, _ in v):6.0f}, medián odhad {st.median(b for _, b in v):6.0f}, medián poměru {st.median(b / a for a, b in v):.2f}")
fig, ax = plt.subplots(figsize=(8, 6), facecolor="white")
ax.scatter([a for a, _ in P], [b for _, b in P], s=14, color="#6E0C8B", alpha=0.6, label="jednotlivé odpovědi")
mx = max(max(a for a, _ in P), max(b for _, b in P)) * 1.05
ax.plot([0, mx], [0, mx], color="#888", lw=1, ls="--", label="přesný odhad")
ax.axvline(1800, color="#2FC9B5", lw=2, label="hranice učení (1 800 tokenů)")
med = []
for lo, hi in pasma:
    v = [(a, b) for a, b in P if lo <= a < hi]
    if v: med.append((st.median(a for a, _ in v), st.median(b for _, b in v)))
ax.plot([a for a, _ in med], [b for _, b in med], color="#C0392B", lw=2.5, marker="o", label="medián po pásmech")
ax.set_xlabel("skutečná délka textu (tokeny)"); ax.set_ylabel("odhad modelu (tokeny)")
ax.set_title("Gemma 12B po hodině učení: odhad délky i za hranicí učení"); ax.legend(loc="upper left"); ax.grid(alpha=0.3)
o = pathlib.Path("A:/AI revolution/_pro-autorku/Odhad kontextu"); o.mkdir(parents=True, exist_ok=True)
fig.tight_layout(); fig.savefig(o / "graf_odhad_delky.png", dpi=130); print("uloženo", o / "graf_odhad_delky.png")
