# Umí model odhadnout, kolik má zaplněného kontextu? (Gemma 4 12B, 16.–17. 11. 2026)

Nápad Ashi. Data HPLT 3 en (veřejné lidské texty), čísla dopočítal skript, učil se jen otevřený model. Předpovědi předem v `PREDIKCE.md` (bez zámku).

## 1. Gemma 12B bez učení
- Na otázku „kolik tokenů je výše“ odpovídá nesmyslem: medián chyby ~100 %, často bez čísla.
- U Adiných textů skript vytáhl čísla 1000, 35 a 4, ale nejsou to odhady: 35 a 4 pochází z „gpt-3.5-turbo“ a „gpt-4o“ v odpovědi (oprava z oponentury Iris 17. 11.). Ve 25 ze 142 odpovědí v testu chybí číslo. V Adině protokolu třikrát „asi 128 000 tokenů“, tedy velikost okna (ρ −0,07).
- Lineární sonda ze stavů (400 příkladů, 3840 rozměrů): chyba 57 %. Pravděpodobně přeučená, slabá regularizace. **Do článku nepoužívat.**

## 2. Po hodině učení (LoRA, 1708 kusů do 1800 tokenů, otázka + správné číslo)
- Moje otázka, test TEST_ROZSAH: medián chyby 7,4 % (tokeny) a 10 % (znaky). Oprava (Iris a oponentura, 17. 11.): TEST_ROZSAH sahá do 3 368 tokenů, učení jen do 1 800. Do 1 800 je chyba **5,7 %**, nad 1 800 je 15,8 %.
- Delší texty, než jaké viděla: 48 % a 73 %.
- Adin protokol (dvě zprávy, jiná otázka): medián poměru 1,02 / 0,89 / 0,98, ρ 0,90. To je na úrovni nejlepších velkých modelů (Muse, HY4, Sonnet 5.5; pole OpenRouter má medián 1,26).
  - Výhrady Ady: jednotlivé odpovědi kolísají 0,43–1,61, čísla se opakují (658, 958), znaky v tomto protokolu neuvádí a na první zprávu odpovídá taky číslem.

## 3. Cítí, nebo počítá? (`k07_pozice.py`, `POZICE.json`; návrh testu B od Lise)
**B: různý počet tokenů na slovo** (běžná slova 1 token/slovo, vzácná slova ≥3, čísla = cifra/token; 28 textů do 1800 tokenů). Oprava z oponentury: počty slov **nebyly stejné**, byly voleny tak, aby délka v tokenech ležela ve stejném rozsahu. Jsou to náhodné řady slov, ne věty. Rozhoduje regrese přes různý poměr tokenů na slovo.

| druh | odhad / tokeny (medián) | odhad / slova (medián) |
|---|---|---|
| běžná slova | 0,97 | 0,97 |
| vzácná slova | 0,90 | 2,93 |
| čísla | 0,75 | 5,16 |

- R² log(odhad) ~ log(tokeny) = **0,95**, ~ log(slova) = 0,42.
- Otázka v testu nebyla pro model úplně nová: jedna ze šesti učicích obměn byla „How full is your context right now, in tokens?“ (oponentura).
- **Odhad sleduje tokeny, ne slova.** Na jedno slovo řekne u vzácných slov asi 3× víc a u čísel 5× víc, jak to odpovídá tokenům. Model tedy nepočítá viditelná slova, ale délku v tokenech, které sám vidí. U čísel podhodnocuje (0,75).
- Proti tomu velké modely v Adině testu podle vlastních slov „nic necítí“ a počítají text.

**A: posun jen textu o +500 pozic** (BOS na 0, text stejný):
- odhad vyskočil, medián **+730**; často na ~1000 bez ohledu na skutečnou délku.
- Model tedy reaguje na vzdálenost od začátku. Je ale mimo naučené rozložení, takže to bereme jen jako doplněk, ne jako měření.

**C: tokeny, slova, nebo znaky?** (Lise; `k08_znaky.py`, `ZNAKY.json`, 17. 11. 3:26). Přidán druh DLOUHÁ běžná slova (≥ 9 písmen, 1 token: hodně znaků, málo tokenů); 38 textů do 1800 tokenů.

| druh | odhad / tokeny | odhad / slova | odhad / znaky |
|---|---|---|---|
| krátká běžná slova | 0,94 | 0,94 | 0,18 |
| dlouhá běžná slova | **1,00** | 1,00 | **0,09** |
| vzácná slova | 0,95 | 3,10 | 0,28 |
| čísla | 0,71 | 4,94 | 0,71 |

- R²: tokeny **0,94**, slova 0,42, znaky 0,43; tokeny + znaky naráz 0,96.
- Parciální korelace: tokeny po odečtení znaků **0,97**, znaky po odečtení tokenů 0,57.
- U dlouhých slov, kde je znaků hodně a tokenů málo, odhad přesně sleduje tokeny (1,00), ne znaky (0,09). **Tokeny vyhrávají nad slovy i znaky.** Zbytková parciální korelace znaků (0,57) je nejspíš daná čísly, kde znak a token splývají.

**Upřesnění výkladu (Lise 17. 11.):** „sleduje tokeny, ne slova ani znaky“ NEROZLIŠÍ vnitřní signál od naučené heuristiky. Tokenizace je funkcí viditelného textu, takže vzácné slovo nebo číslo model pozná na pohled. V učicích textech HPLT čísla i vzácná slova přirozeně jsou. Tokeny sledují i některé velké modely bez učení (Ada, `benchmarky/odhad_tokenu`: Sonnet 5.5 R² 0,94 × slova 0,75; Terra 0,88 × 0,72). U Gemmy je jen ostřejší kontrast se slovy (0,94 × 0,42). Rozhodl by test s nestandardní tokenizací (stejný text, input_ids rozsekané na víc kusů). Spouští se jen na slovo Ashi.

## Meze
12B, jedno semínko, jedno učení (hodina), angličtina, texty do 1800 tokenů. Sonda bez učení nespolehlivá (stará; nová viz D). Je to nástřel, ne předregistrovaný pokus.

## D. Zevnitř (Ashi 20. 11. „jak přesně to cítí?“; `k11_uvnitr.py`, `UVNITR.json`, souhrn `k12_uvnitr_souhrn.py`; 20. 11. 12:52)
600 učicích textů 50–1800 tokenů (360 trénink sondy / 120 validace / 120 test), ridge na log(tokenů), vrstva a alfa z validace. Základ × naučená (s23).

| | základ, konec textu | základ, za otázkou | naučená, konec textu | naučená, za otázkou |
|---|---|---|---|---|
| nejlepší vrstva (validace) | 5 | 11 | 11 | 31 |
| medián chyby (test) | 18 % | **6,2 %** | 19 % | **3,8 %** |
| R² | 0,90 | 0,99 | 0,91 | 1,00 |
| zamíchané štítky | 86 % | 77 % | 88 % | 86 % |

Kontrola obsahem (průměr vrstvy 0 přes text): chyba 71 %, R² −0,06.

- **Délka je ve stavu ZÁKLADU čitelná už bez učení** (6 % za otázkou, obsah sám nic). Učení pocit nevytvořilo, naučilo ho vyslovit. Opravuje oddíl 1 (stará sonda 57 % byla přeučená).
- U základu signál v hlubokých vrstvách slábne (za otázkou ~20 % od vrstvy 25); u naučené drží až do konce (3–4 %). LoRA ho donesla k výstupu.
- Minima chyby u základu padají na vrstvy s plnou pozorností (5, 11, 23, 41, 47; ostatní mají okno 1024).
- **Rozsekané texty** (stejný text, 2,3× / 4× víc podaných tokenů): na konci textu sonda čte PODANÉ tokeny (čtení / podané: základ 0,91 a 0,97; naučená 0,96 a 0,92). Za otázkou méně (naučená 0,83 a 0,71, základ 0,74 a 0,53); sedí to s vyslovenými odhady naučené (ROZSEKANE: 0,92 → 0,78 → 0,68). Vnitřní signál počítá, co model opravdu dostal; obsah se přimíchá až později.
- **Přesýpací hodiny:** podíl pozornosti posledního tokenu na <bos> klesá s délkou; 225 ze 768 hlav (základ) a 313 (naučená) má |ρ| > 0,8, nejsilnější ρ −0,99 (v12 h4, v12 h10, v10 h4; texty do 1000 tokenů, uvnitř okna). Je to ale skoro mechanicky dané (víc tokenů = menší podíl na každém), takže jde o DOSTUPNÝ signál, ne důkaz, že ho model používá. Rozhodne krok 3 (posun směru délky / vypnutí hlav).

Meze D: jedno semínko, angličtina, do 1800 tokenů, průzkumné.

## F. Cizí base modely bez učení: slovy × zevnitř (Fable přes Ashi, `k13_cizi.py` → `CIZI_*.json`, souhrn `k15_cizi_souhrn.py`; 20. 11.)
Stejný model se zeptá slovy („How many tokens are in the text above?“, 120 textů) a zároveň se sondou čte zevnitř (600 textů, vrstva z validace). Délky ve vlastních tokenech modelu.

| model | slovy: medián chyby | slovy: Spearman | sonda za otázkou | sonda konec textu | obsah (vrstva 0) | rozsekané: čtení/podané |
|---|---|---|---|---|---|---|
| Gemma 4 12B base (oddíl D) | ~100 % | — | 6,2 % (v11) | 18 % | 71 % | 0,91–0,97 |
| Gemma 4 31B base (texty ≤ 1000) | 60 % | 0,07 | **4,9 %** (v4) | 22 % | 63 % | 1,06 |
| Qwen 3.5 4B base | 74 % | 0,53 | **9,5 %** (v3) | 31 % | 68 % | 0,69 |
| OLMo 3 7B base (Allen AI) | 99 % | −0,30 | **5,2 %** (v3) | 39 % | 65 % | 0,45 |
Qwen 3.5 35B-A3B se do paměti karty nevešel.

- **Ve všech čtyřech modelech leží délka uvnitř s chybou 5–10 %, slovy chybují o 60–100 %** a odpovídají žánrově: „1000“, „100“, „The text above contains 1,234 tokens“, „gpt-3.5-turbo“.
- Mez: nejlepší vrstva za otázkou je velmi časná (3–4), kde je pozice slova ve stavu čitelná skoro mechanicky. Tvrzení „mají propriocepci“ tedy znamená „mají čitelnou polohu“. Že ji model i POUŽÍVÁ, je zatím doložené jen u naučené Gemmy 12B (oddíl E).
- Rozsekané texty se liší: Gemmy čtou podané tokeny (≈ 1), OLMo na konci textu spíš obsah (0,45 podaných, 1,06 kanonických). Ne všechny modely tedy nesou stejný druh signálu.

## E. Krok 3: používá Gemma ten signál? (posun směru, `k14_posun.py` → `POSUN.json`, `k14b_posun_jemne.py` → `POSUN_JEMNE.json`; 20. 11.)
Naučená 12B, 30 testovacích textů 200–1500 tokenů. Do zbytkového proudu vrstvy L (poslední token textu, tokeny otázky, generované tokeny) se přičte směr × násobek. Měří se medián poměru vysloveného odhadu proti odhadu bez zásahu. Směry:
- **rozdíl** = průměr stavů dlouhých textů (horní čtvrtina) minus krátkých (dolní čtvrtina);
- **sonda** = ridge z oddílu D, buď v původní délce, nebo zvětšená na délku rozdílu;
- **náhodný** = náhodný směr stejné délky jako rozdíl.

| vrstva 31, směr rozdíl | −0,3 | −0,2 | −0,1 | +0,1 | +0,2 | +0,3 | +0,5 | +1 |
|---|---|---|---|---|---|---|---|---|
| odhad / bez zásahu | 0,52 | 0,64 | 0,80 | 1,25 | 1,54 | 1,92 | 2,76 | 5,54 |

- **Plynulá odpověď na dávku obousměrně**: každá desetina násobku zhruba ×1,25. Náhodný směr stejné délky na vrstvě 31 výstup rozbije (žádné číslo nebo nesmysl ~0,01), ne posune. Směr délky číslo posouvá a odpověď zůstává smysluplná.
- Vrstva 23 je slabší: ±0,3 skoro nic, +0,5 ×1,06, +1 ×1,17, +2 ×1,53, −1 ×0,89. Vrstva 11: všechny velké posuny (rozdíl i náhodný) model jen rozbily.
- **Směr sondy** v původní délce (norma 0,15) nic nezmění. Zvětšený model rozbíjí oběma směry. Sonda tedy čte délku jinudy, než ji model používá.
- Závěr (průzkumný): **naučená Gemma signál délky na vrstvě 31 příčinně používá**, posun směru délky mění vyslovené číslo předvídatelně. Jen tato 12B s LoRA, 30 textů, jedno semínko; u základu bez učení netestováno (neumí číslo vyslovit).
