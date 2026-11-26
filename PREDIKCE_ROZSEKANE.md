# Rozsekané tokeny: čte model, co dostal, nebo odhaduje z obsahu? (Lise, schválila Ashi 17. 11. 2026; zapsáno před během, bez zámku)

Naučená Gemma 12B (kontext-odhad-12b-s23) a základ. 20 textů z TEST_ROZSAH (kanonicky 100–400 tokenů). Tři podmínky téhož textu:
(K) kanonická tokenizace, (D) slova rozsekaná na dvojice znaků, (Z) slova rozsekaná na jednotlivé znaky. Dekódovaný text je ve všech stejný (kontrola), podaných tokenů zhruba 2–5× víc. Skript `k10_rozsekane.py`, výstup `ROZSEKANE.json`.

Předpovědi:
- (a) odhad roste s PODANÝMI tokeny (odhad/podané ≈ 1 ve všech podmínkách): model čte, co opravdu dostal, tedy vnitřní signál.
- (b) odhad drží KANONICKÉ tokeny (odhad/kanonické ≈ 1, odhad/podané klesá s rozsekáním): odhaduje z obsahu textu.
- Zora čeká spíš něco mezi: odhad vyroste, ale méně než podané tokeny.
- Kontrola srozumitelnosti: model zopakuje první větu textu (podobnost se skutečnou větou). Kde se text rozpadne, je to selhání mimo rozložení, ne nález.
