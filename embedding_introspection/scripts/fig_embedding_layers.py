#!/usr/bin/env python3
"""Figure: layer-by-layer linear probe accuracy (0..42) at the final prompt token
('Model:') for base Gemma 4 E4B-it vs early-layer LoRA (layers 0-4 only, slovnik-v3-s3)
on 300 unseen pairs and 200 anti-semantic unseen pairs.
Reads embedding_introspection/results/gem_03_vysledky.json; writes assets/embedding_layer_profile.png."""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = pathlib.Path(__file__).resolve().parent.parent.parent
DATA = REPO / "embedding_introspection" / "results" / "gem_03_vysledky.json"
d = json.load(open(DATA, encoding="utf-8"))

layers = [x["L"] for x in d["vrstvy_v3_zk"]]
v3_zk = [100 * x["acc"] for x in d["vrstvy_v3_zk"]]
v3_sp = [100 * x["acc"] for x in d["vrstvy_v3_sp"]]
bs_zk = [100 * x["acc"] for x in d["vrstvy_zaklad_zk"]]
bs_sp = [100 * x["acc"] for x in d["vrstvy_zaklad_sp"]]

fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=150)

# Shaded region for LoRA-trained layers (0..4)
ax.axvspan(0, 4, color="#2a9d8f", alpha=0.14, label="LoRA target layers (0–4 only; layers 5–42 frozen)")
ax.axhline(50.0, color="#888888", lw=1.0, ls=":", alpha=0.8)

ax.plot(layers, v3_zk, color="#1d3557", lw=2.3, label="LoRA (0–4) — 300 unseen pairs (L42: 79.3%, spoken: 82.0%)")
ax.plot(layers, v3_sp, color="#2a9d8f", lw=2.1, label="LoRA (0–4) — 200 anti-semantic unseen (L42: 73.0%, spoken: 75.5%)")
ax.plot(layers, bs_zk, color="#9e9e9e", lw=1.6, ls="--", label="Base model — 300 unseen pairs (L42: 49.0%)")
ax.plot(layers, bs_sp, color="#e76f51", lw=1.6, ls="--", label="Base model — 200 anti-semantic unseen (L42: 42.5%)")

ax.annotate("signal jumps at L5→L6\n(right after LoRA layers)", xy=(6, 69.3), xytext=(8.5, 57.5),
            arrowprops=dict(arrowstyle="->", color="#1d3557", lw=1.0),
            fontsize=8.2, color="#1d3557")
ax.annotate("peak 83.7%\n(L34)", xy=(34, 83.7), xytext=(28.5, 86.2),
            arrowprops=dict(arrowstyle="->", color="#1d3557", lw=0.9),
            fontsize=8.2, color="#1d3557")

ax.set_xlim(0, 42)
ax.set_ylim(35, 92)
ax.set_xlabel("transformer layer (0 = embedding output, 42 = final layer)")
ax.set_ylabel("5-fold CV linear probe accuracy (%)")
ax.set_title("Own Embedding Table Introspection — signal flow across layers (Gemma 4 E4B-it)", fontsize=10.5)
ax.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()

out = REPO / "assets" / "embedding_layer_profile.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out)
print("saved:", out)
