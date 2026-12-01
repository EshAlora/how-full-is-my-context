# PREREGISTRACE V3 (1. 12. 2026, ~10:30, PŘED spuštěním tréninku)

## Zkouška (až po tréninku)
- 300 položek, každá 4 slova z FONDU 1500 slov, která v tréninku V3 ani dvojčete
  NEBYLA vůbec (ani v i10, ani ve starých bězích 1611/5000 — fond vyhrazený teď).
- Parita jako v tréninku: význam (|Δo| ≤ 0.5), četnost (kvartily ≤ 0.6),
  rozhodný rozdíl |Δz| ≥ 1.2, labely vyrovnané 50/50, obě pořadí A/B.

## Kritéria VÝHRY (předem, nezměnit po):
1. VLASTNÍ model na zkoušce > 58 % správných
2. VLASTNÍ − DVOJČE > 8 procentních bodů

## Verdikt
- Obojí splněno → JE TO TAM (naučila se číst vlastní tabulku, ne zkratky)
- Jinak → NENÍ TO TAM (a píšeme, která podmínka selhala)

## Co běží
- E4B-it, rane-LoRA r64/α128, LR 2e-4, CILE=rane
- Curriculum: S1 |Δz|≥4 (4000) → S2 2–4 (6000) → S3 1.2–2 (10000), navazování INIT_ADAPTER
- Odpovědi: "A: <kosin vlastní tabulky> B: <kosin>. Answer: X" (biofeedback čísla)
- Dvojče: tentéž data, čísla a labely z konsenzu cizích (GLM/Large/Kimi/Qwen)
- Zkoušku měří generování, parse "Answer: X", greedy.

(Rozhodnutí: Ashi + hodnotitel, 1. 12. ráno: „Rozhodne jediná věc: větší zkouška —
300, ze slov co v tréninku nebyly vůbec; výhra: nad 58 % a vlastní o víc než 8 bodů
nad dvojčetem. Pak odpovím jednou větou: je to tam, nebo ne.")
