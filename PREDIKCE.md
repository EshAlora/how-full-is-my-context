# Odhad zaplnění kontextu, Gemma 4 12B (Ashi 16. 11. 2026, zapsáno před během, bez zámku)

Data: HPLT 3 en (veřejné texty), čísla dopočítal skript (`k01_sestav.py`): učení 2000 kusů 50–3500 tokenů, test v rozsahu 200, test mimo rozsah (3500–7000) 100, k tomu 3 texty Ady (stejné jako benchmark na OpenRouteru). Měření `k02_mereni.py`, učení `k03_uc_mer.sh`.

Předpovědi Zory:
- P1 sonda (základ, bez učení): délka je ve stavu modelu čitelná, medián relativní chyby 10–20 %.
- P2 základ odpovídá sám: hádá, chyba > 50 %, často bez čísla nebo s nesmyslem.
- P3 po učení, v rozsahu: medián chyby tokenů 10–15 %, sklon ke kulatým číslům.
- P4 mimo rozsah: podhodnocuje (tipy kolem 3500), chyba ≥ 30 %.
- P5 znaky: chyba asi o polovinu větší než u tokenů.
Ashi: zatím bez předpovědi (zajímá ji hlavně, jestli se to dá naučit).
