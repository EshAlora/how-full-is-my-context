#!/usr/bin/env python3
"""Figure: relative error of the spoken token estimate vs true length,
with the trained range (<=1800 tokens) shaded. Reads results/*.json from
the repository; writes assets/error_vs_length.png."""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

K = pathlib.Path(__file__).resolve().parent.parent
R = K / "results"


def load(name):
    d = json.load(open(R / name, encoding="utf-8"))
    rows = []
    for r in d.get("TEST_ROZSAH", []):
        if r["druh"] == "tokens" and r.get("odhad"):
            rows.append((r["pravda"], abs(r["odhad"] - r["pravda"]) / r["pravda"]))
    return sorted(rows)


tuned = load("MERENI_kontext-odhad-12b-s23.json")
base = load("MERENI_zaklad.json")

fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
ax.axvspan(50, 1800, color="#2a9d8f", alpha=0.13, label="trained range (<= 1800 tokens)")
if base:
    ax.scatter(*zip(*base), s=14, color="#c0c0c0", label="base model (estimates mostly absent)", zorder=2)
ax.scatter(*zip(*tuned), s=22, color="#1d3557", label="fine-tuned (LoRA, 1 hour)", zorder=3)
ax.axhline(0.057, color="#2a9d8f", lw=1, ls="--", alpha=0.8)
ax.annotate("median in range: 5.7 %", xy=(60, 0.062), fontsize=8.5, color="#1b7a6e")
ax.set_xlabel("true tokens in context")
ax.set_ylabel("relative error of spoken estimate")
ax.set_ylim(0, 1.05)
ax.legend(loc="upper right", fontsize=8.5, frameon=False)
ax.set_title("How full is my context? — error vs length", fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
out = K / "assets" / "error_vs_length.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out)
print("saved:", out)
