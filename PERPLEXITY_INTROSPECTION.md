# Experiment 3: Own Perplexity & Surprise Introspection *(In Review / Work in Progress)*

> [!WARNING]
> **Status: In review — work in progress.**
> Preliminary Phase 2 LoRA numbers were withdrawn after an independent audit and
> reverse-direction control (`Qwen 3.5 2B → Gemma 4 E4B`) revealed a target-predictability
> asymmetry between the two models. We are currently completing the full symmetric
> 2×2 bidirectional control (`Gemma ↔ Qwen`) and will publish verified results here
> once the audit is complete.

## Research Question

Can a small open model (**Gemma 4 E4B** / **Qwen 3.5 2B**) faithfully report its
own live token-level surprise (perplexity) — both as an overall `1–5` score and
at the individual-word level — with genuine **privileged access** over an
external model's perplexity on the exact same texts?

## Current Progress

- **5-group benchmark built (`perplexity_introspection/data/texty_5skupin_750.jsonl`):**
  750 texts separating famous/boilerplate (`NLL 1.291`), own normal text (`T=0.8`),
  own high-temperature text (`T=1.4`), natural Czech, and external `Qwen 3.5 2B`.
- **Phase 1 — Untrained base-model layer X-ray (`p01_baseline_a_rentgen.py`):**
  complete (`perplexity_introspection/results/faze1_rentgen.json`,
  `assets/perplexity_layer_profile.png`).
- **Phase 2 — Bidirectional 2×2 LoRA double dissociation (`Gemma ↔ Qwen`):**
  **in review / in progress.** Preliminary single-direction claims have been
  removed pending completion and verification of all four 2×2 cells.
