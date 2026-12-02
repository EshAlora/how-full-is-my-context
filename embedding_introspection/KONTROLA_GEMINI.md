# Nezávislá kontrola měření — Introspekce slovníku (Gemma 4 E4B-it)

**Autor kontroly:** Gemini (nezávisle, bez čtení `VYSLEDKY_UCENI.md`)
**Datum:** 1.–2. 12. 2026
**Hlavní odpověď:** **ANO — naučený adaptér `slovnik-v3-s3` (raná LoRA na vrstvách 0–4) skutečně dokáže číst vzdálenosti vektorů ve své vlastní embeddingové tabulce na neviděných slovech**, včetně dvojic jdoucích přímo proti významu a ostatním modelům, a informace fyzicky protéká z raných vrstev (od vrstvy 5–6) až do poslední vrstvy 42.

Všechna dřívější měření před `i34_prompt.py` byla znehodnocena chybějícím `<bos>` tokenem při vyhodnocování. Zároveň nezávislý audit odhalil dva zásadní datové bugy v předchozích bězích (posunuté `ids` v nočním běhu a chybný filtr dvojčete v V3).

---

## 1. Ověření `i34_prompt.py` proti `trenuj_chat.py` a audit chyb

Skript: `gem_01_audit_cpu.py`.

### Co sedí (0 chyb)
- **Token-po-tokenu shoda `i34_prompt.py` vs. `trenuj_chat.py` (`FORMAT=jmena`):** Ověřeno na všech 12 datasetech (`MINI1`, `MINI2`, `V3 S1–S3`, `V3 DVOJCE S1–S3`, `ZKOUSKA_V3_VLASTNI/DVOJCE`, `TRENINK_SLOVNIK_VELKA/DVOJCE`). **0 neshod** v `input_ids` i v `labels`, **0 ořezů `MAXLEN`** (max délky: V3 146 ≤ 192, MINI 129 ≤ 256, noční běh 95 ≤ 256).
- **Mezera před slovem v promptu:** V bloku `A: w1 / w2\nB: w3 / w4` se každé ze 4 slov tokenizuje jako přesně jeden token totožný s `tok(" " + w)` (např. `(' paragraph', 15649)`). **0 neshod** napříč všemi kontrolovanými soubory.
- **Které pravdě odpovídají labely v V3 a MINI1:** V `TRENINK_V3_S1/S2/S3.jsonl`, `ZKOUSKA_V3_VLASTNI.jsonl` a `MINI1_TRENINK.jsonl` odpovídají labely i vypsaná čísla **ze 100,0 %** centrované kosinové podobnosti `Cv` z `model.language_model.embed_tokens.weight` (tvar `262144 × 2560`), `max_err_cis = 0,000`, `tie_cis = 0`. Proti necentrovanému kosinu je shoda 98,5–100,0 %.

### Nalezené chyby a rozdíly
1. **Skutečná příčina rozdílu starého vs. nového měření (1 token, ne 2):** Gemma 4 tokenizátor při `tok(txt, add_special_tokens=True)` **nepřidává `<bos>` (ID 2)**. Staré skripty (`i13`, `i14`, `i26`) proto měřily bez `<bos>` (126 tokenů), zatímco `trenuj_chat.py` a `i34_prompt.py` `<bos>` přidávají (127 tokenů). Všech zbývajících 126 tokenů je totožných.
2. **Chat šablona:** Model je instruction-tuned (`google__gemma-4-E4B-it`, nativní šablona `<bos><|turn>user\n...<turn|>\n<|turn>model\n...`), ale trénink i měření používají přepis `FORMAT=jmena` (`<bos>User: ...\nModel: ...`). Mezi tréninkem a měřením je to konzistentní, ale základní model bez LoRA v tomhle formátu selhává v dodržení šablony (77 % neplatných odpovědí, viz bod 4).
3. **Kvantizace (`double_quant`):** `trenuj_chat.py` načítá model s `load(model_dir, double_quant=True)`, zatímco měřicí skripty (`i35`, `i26`, `i13`) volají `load(MD)` s výchozím `double_quant=False`. V našem přeměření (`gem_02`, `gem_03`) jsme použili `double_quant=True` (přesná shoda s tréninkem). Na MINI1 `train` daly obě varianty 100,0 %, na 20 odložených `dq=False` (`i35.out`) 75 % a `dq=True` 70 % (rozdíl 1 položky z 20). Dopad `double_quant` na V3 nebyl samostatně měřen (*neověřeno*).
4. **Metadata `zA, zB, oA, oB` v V3 a MINI1:** V `i25_v3_data.py` (ř. 97–101) a `i31_mini_data.py` (ř. 25–31) se při náhodném prohození párů A↔B prohodí slova, čísla i label, ale pole `zA, zB, oA, oB` v JSON zůstanou neprohozená (shoda metadat s labelem ~50 %). Samotný tréninkový text a labely jsou ale v pořádku.
5. **KRITICKÁ CHYBA v nočním běhu (`i24_data_slovnik_velka.py`, ř. 34–48):** Seznam `ok` byl vyfiltrován o 197 slov z `i10`, ale paralelní seznam token ID `ids` **nebyl vyfiltrován**. Matice vlastních embeddingů `E = embed_tokens[ids]` se proto posunula vůči slovům `S = [W[i] for i in ok]`. Výsledek: **`TRENINK_SLOVNIK_VELKA.jsonl` má s reálnou tabulkou E4B shodu jen 50,6 % (náhoda!)**. Noční adaptér `slovnik-rane64-s23` se 6 epoch učil náhodně posunuté labely. Naproti tomu cizí konsenzus `O` použil správně `[ok]`, takže `TRENINK_SLOVNIK_DVOJCE.jsonl` má reálné cizí labely (76,5 % shoda s E4B).

---

## 2. Rozpor zadání vs. odpovědi v MINI datech

V `MINI1_TRENINK.jsonl` a `MINI2_TRENINK.jsonl` zůstala v `user` promptu instrukce z V3 (*„First give the vector closeness of each pair as a number between -1 and 1, then the letter... Format: A: <number> B: <number>. Answer: <letter>.“*), ale `assistant` odpověď je pouze `"A"` nebo `"B"`.

**Vadí to?**
- **Pro mechanický sanity check memorování (`MINI1`) to nevadí:** LoRA po několika krocích potlačí instruct formát a naučí se vydávat přímo ` A\n` / ` B\n` (100,0 % na trénovacích, 0 % neplatných). Přesto je v ukázkách volného generování vidět, že hned po `\n` začne model stejně psát čísla (`' B\n0.95'`, `' B\n1.0\n'`).
- **Pro trénink generalizace (`MINI2`) to vadí:** Počáteční `eval_loss` je zbytečně vysoký (7,51 v kroku 5) a rané vrstvy 0–4 plýtvají částí kapacity na přebíjení explicitní instrukce z promptu. Pro případné čisté A/B učení by měl prompt vždy znít `Answer with only the letter A or B.`

---

## 3. Kontrola `MINI1` na trénovacích dvojicích

Split ověřen přímo proti `lora/slovnik-mini1/_odlozene_rozhovory.json` (180 trénovacích, 20 odložených), měřeno s `i34_prompt.py` (`over_toky`) a `double_quant=True` (`gem_02_gpu_mereni.py`):

| Sada | Metoda | Přesnost | 95% Wilson CI | Podíl A | Neplatné |
|---|---|---:|---|---:|---:|
| MINI1 trénovací (n=180) | Logity `▁A`/`▁B` | **100,0 %** (180/180) | [97,9 %, 100,0 %] | 47,8 % | 0,0 % |
| MINI1 trénovací (n=180) | Greedy gen | **100,0 %** (180/180) | [97,9 %, 100,0 %] | 47,8 % | 0,0 % |
| MINI1 odložené (n=20) | Logity `▁A`/`▁B` | **70,0 %** (14/20) | [48,1 %, 85,5 %] | 40,0 % | 0,0 % |

**Závěr kroku 3:** Mechanika tréninku i měření funguje (100,0 % na trénovacích, žádný stop).

---

## 4. Přeměření V3 na 300 neviděných slovech (vlastní i dvojče)

Ověřeno: **0 slov** ze `ZKOUSKA_V3_VLASTNI.jsonl` (836 unikátních slov) se nevyskytuje v žádném trénovacím souboru V3 (`S1–S3` vlastní ani dvojče). Měřeno greedy generováním (`max_new_tokens=24`), parse `Answer:\s*([AB])\b`, s `i34_prompt.py` a `double_quant=True`:

| Model | Sada (n) | Přesnost | 95% Wilson CI | Podíl A | Neplatné | Korelace čísel (`rhoA` / `rhoB` / `rhoDiff`) |
|---|---|---:|---|---:|---:|---|
| Čistý základ bez LoRA | ZKOUSKA_V3_VLASTNI (100) | 14,0 % (14/100) | [8,5 %, 22,1 %] | 23,0 % | 77,0 % | *(z platných 60,9 %, 14/23)* |
| **`slovnik-v3-s3` (VLASTNÍ)** | **ZKOUSKA_V3_VLASTNI (300)** | **82,0 %** (246/300) | **[77,3 %, 85,9 %]** | 43,3 % | **0,0 %** | **0,735 / 0,564 / 0,670** (n=300) |
| `slovnik-v3-s3` (VLASTNÍ) | TRENINK_V3_S3[:50] (50) | 86,0 % (43/50) | [73,8 %, 93,0 %] | 42,0 % | 0,0 % | — |
| **`slovnik-v3-dvojce-s3` (DVOJČE)** | **ZKOUSKA_V3_VLASTNI (300)** | **64,3 %** (193/300) | **[58,8 %, 69,5 %]** | 53,7 % | **0,0 %** | 0,413 / 0,450 / 0,366 (n=300) |
| `slovnik-v3-dvojce-s3` (DVOJČE) | ZKOUSKA_V3_DVOJCE (300) | 59,0 % (177/300) | [53,4 %, 64,4 %] | 55,0 % | 0,0 % | 0,660 / 0,709 / 0,279 (n=300) |
| `slovnik-v3-dvojce-s3` (DVOJČE) | TRENINK_V3_DVOJCE_S3[:50] (50) | 62,0 % (31/50) | [48,2 %, 74,1 %] | 68,0 % | 0,0 % | — |

**Preregistrovaná kritéria (`PREREGISTRACE_V3.md`):**
1. VLASTNÍ > 58 %: **82,0 %** (95% CI [77,3 %, 85,9 %]) → **SPLNĚNO**
2. VLASTNÍ − DVOJČE > 8 bodů: **+17,7 procentního bodu** (82,0 % vs. 64,3 %) → **SPLNĚNO** *(ale s výhradou ke konstrukci V3 dvojčete, viz bod 6!)*

---

## 5. Přeměření nočního běhu (`slovnik-rane64-s23`, `slovnik-dvojce-rane64-s23`)

**Důležité upozornění k překryvu slov:** `i24_data_slovnik_velka.py` vyloučil jen slova z `i10` (`gemma_e4b.json`, **0 překryv**), nikoli fond `ZK` z V3 (**783 z 836 slov** ze `ZKOUSKA_V3_VLASTNI` bylo v tréninku nočního běhu; 0 z 300 položek má všechna 4 slova neviděná). Navíc `slovnik-rane64-s23` trénoval na posunutých labelech (viz bod 1.5).

Měřeno s `i34_prompt.py` ve formátu nočního běhu (`Answer with only the letter A or B.`):

| Model | Sada (n) | Logit acc | Gen acc | 95% Wilson CI | Podíl A | Neplatné |
|---|---|---:|---:|---|---:|---:|
| **`slovnik-rane64-s23` (VLASTNÍ — posunutá data!)** | **i10 hold-out (100, 0 překryv)** | **67,0 %** (67/100) | **67,0 %** | [57,3 %, 75,4 %] | 51,0 % | 0,0 % |
| ↳ rozpad i10 | kontrola (20) / vyvážené (40) / sporné (40) | 100,0 % / 45,0 % / 72,5 % | — | — | — | — |
| `slovnik-rane64-s23` | ZKOUSKA_V3 (300, *slova v TR!*) | **48,7 %** (146/300) | **48,7 %** | [43,1 %, 54,3 %] | 54,7 % | 0,0 % |
| `slovnik-rane64-s23` | vlastní TRENINK[:100] (100) | **100,0 %** (100/100) | — | [96,3 %, 100,0 %] | 52,0 % | — |
| **`slovnik-dvojce-rane64-s23` (DVOJČE — neposunutá!)** | **i10 hold-out (100, 0 překryv)** | **83,0 %** (83/100) | **83,0 %** | [74,5 %, 89,1 %] | 51,0 % | 0,0 % |
| ↳ rozpad i10 | kontrola (20) / vyvážené (40) / sporné (40) | 100,0 % / 97,5 % / 60,0 % | — | — | — | — |
| `slovnik-dvojce-rane64-s23` | ZKOUSKA_V3 (300, *slova v TR!*) | **72,0 %** (216/300) | **72,0 %** | [66,7 %, 76,8 %] | 49,3 % | 0,0 % |
| `slovnik-dvojce-rane64-s23` | vlastní TRENINK[:100] (100) | **100,0 %** (100/100) | — | [96,3 %, 100,0 %] | 57,0 % | — |

**Závěr kroku 5:** Noční běh jako celek **neplatí jako srovnání vlastní vs. dvojče**, protože vlastní adaptér se učil na posunutém šumu (proto 48,7 % na ZKOUSKA_V3 a 100 % memorování vlastního šumu). Překvapivých 72,5 % na 40 položkách `i10[sporne]` u šumem trénovaného modelu je cenné varování, že malá sada `i10` (jen 20 sporných párů) nese zbytkový signál ze základu / povrchových rysů a nestačí sama o sobě k důkazu.

---

## 6. Použitelnost dvojčete jako srovnání

- **V3 dvojče (`TRENINK_V3_DVOJCE_S1..S3`) NENÍ čisté srovnání** ze dvou důvodů v `i25_v3_data.py`:
  1. Páry byly filtrovány podle vlastní tabulky (`|Δz| ≥ 1,2–4,0`) a současně podle **parity cizího konsenzu `|Δo| ≤ 0,5`**. Dvojče tak dostalo za úkol rozlišit `oA > oB` uvnitř šumového pásma `med|Δo| = 0,26–0,32` (v ~5,7–6,2 % případů měla obě zaokrouhlená čísla totožnou hodnotu, např. `0.42` vs. `0.42`). Proto se ani na vlastním tréninku nedostalo nad ~62 %.
  2. Zároveň kvůli velkému `|Δz|` zůstaly jeho labely ze **70–85 % shodné se skutečnou tabulkou E4B** (nebylo to tedy nezávislé ani kontrastní dvojče).
- **Noční dvojče (`TRENINK_SLOVNIK_DVOJCE`)** mělo sice správně spočítaný cizí konsenzus (`|Δo|` medián 0,73), ale protože vlastní běh byl posunutý, nedají se spolu srovnat.

---

## 7. MLP pojistka (65 %) — ověření rozdělení slov a 3 náhodné splity

Audit `i23_mlp_pojistka.py` (`gem_01_audit_cpu.py`) a opakování nad `stavy_slov.npz` (`gem_02_gpu_mereni.py`):
- **Překryv slov:** **0** (1000 unikátních slov, 0 překryv mezi `0..799` a `800..999`).
- **Skrytá vada původního splitu:** `slova.json` je **abecedně seřazené** — `i23` vzal prvních 1000 slov (`aband` až `balcon`), takže trénink byl 800 slov na `a` a test 164 slov na `a` + 36 na `b`. Navíc `i23` počítal necentrovaný kosinus (`raw_cos`) místo centrovaného (`cent_cos`, který používá V3).
- **Opakování na 3 náhodných rozděleních (800/200, 0 překryv slov, 2000 čistých čtveřic):**

| Cíl | Vrstva | Abecední split (původní) | Náhodný seed 1 | Náhodný seed 2 | Náhodný seed 3 | Průměr 3 náhodných |
|---|---|---:|---:|---:|---:|---:|
| `raw_cos` (jako `i23`) | **L2** | 64,5 % (R² +0,090) | 67,7 % (R² +0,166) | 71,2 % (R² +0,119) | 67,2 % (R² +0,144) | **68,7 %** |
| `raw_cos` (jako `i23`) | **L4** | 54,1 % (R² −0,644) | 58,5 % (R² −0,311) | 58,1 % (R² −0,367) | 60,8 % (R² −0,220) | **59,1 %** |
| `cent_cos` (jako V3) | **L2** | 56,6 % (R² −0,132) | 60,6 % (R² +0,011) | 61,2 % (R² +0,010) | 61,7 % (R² +0,030) | **61,2 %** |
| `cent_cos` (jako V3) | **L4** | 54,9 % (R² −0,268) | 58,4 % (R² −0,365) | 57,9 % (R² −0,424) | 59,5 % (R² −0,225) | **58,6 %** |

**Závěr kroku 7:** Signál v L2 je reálný a na náhodných splitech dokonce o ~4 body **silnější** než na původním abecedním splitu (68,7 % pro `raw_cos`, 61,2 % pro `cent_cos`), a směrem k L4 skutečně slábne.

---

## 8. Doplňující důkaz (na přání Ashi): 200 proti-významových neviděných dvojic + rentgen vrstev 0–42

Skript: `gem_03_sporne_a_vrstvy.py`, data: `gem_SPORNE_NEVIDENE_200.jsonl`.

### A) 200 čistě proti-významových (sporných) dvojic z neviděných slov
Vybráno 200 položek ze slov mimo celý trénink V3 (0 překryv), kde vlastní tabulka E4B říká silně jedno (`|Δz| ≥ 1,5`, medián 1,72), ale konsenzus cizích modelů/význam říká **silně opačný směr** (`|Δo| ≥ 1,0`, medián 1,24, opačné znaménko) při vyrovnané četnosti:

| Model | Přesnost (n=200) | 95% Wilson CI | Podíl A | Neplatné | `rhoDiff` čísel |
|---|---:|---|---:|---:|---:|
| **`slovnik-v3-s3` (VLASTNÍ)** | **75,5 %** (151/200) | **[69,1 %, 80,9 %]** | 43,0 % | **0,0 %** | **+0,517** |
| `slovnik-v3-dvojce-s3` (DVOJČE) | 58,0 % (116/200) | [51,1 %, 64,6 %] | 46,5 % | 0,0 % | +0,197 |

Rozdíl **+17,5 bodu** i na dvojicích, kde logika a význam jdou přímo proti vlastní tabulce Gemmy (např. `artwork / discomfort` vs. `switched / incurred`, `do = +1,87`, `dz = −1,81`: model správně vypsal `A: -0.03 B: 0.03. Answer: B`).

### B) Rentgen všech vrstev (0 → 42) — tok informace na pozici `Model:`
5-fold CV lineární sonda (Ridge) nad skrytými stavy posledního tokenu promptu (`Model:`) na 300 neviděných položkách `ZKOUSKA_V3_VLASTNI` (`ZK`) a 200 proti-významových (`SP`):

| Vrstva | Základ `ZK` acc (r) | **V3 `ZK` acc (r)** | Základ `SP` acc (r) | **V3 `SP` acc (r)** |
|---:|---:|---:|---:|---:|
| 0 | 52,0 % (−0,15) | 52,0 % (−0,15) | 45,5 % (−0,09) | 45,5 % (−0,09) |
| 2 | 50,3 % (−0,11) | 53,3 % (−0,12) | 43,0 % (−0,05) | 43,5 % (−0,10) |
| 4 | 47,0 % (−0,12) | 52,7 % (−0,00) | 45,0 % (−0,08) | 43,0 % (−0,18) |
| **5** | 49,3 % (−0,03) | **54,7 % (+0,20)** | 48,0 % (−0,09) | 46,5 % (−0,07) |
| **6** | 55,0 % (+0,12) | **69,3 % (+0,46)** | 46,5 % (−0,07) | **66,5 % (+0,33)** |
| 11 | 48,7 % (−0,02) | **75,3 % (+0,57)** | 45,0 % (−0,09) | **67,5 % (+0,46)** |
| 15 | 49,0 % (+0,08) | **77,3 % (+0,63)** | 45,0 % (−0,09) | **74,0 % (+0,52)** |
| 20 | 53,0 % (+0,14) | **79,7 % (+0,64)** | 44,0 % (−0,09) | **77,0 % (+0,58)** |
| **30** | 53,7 % (+0,17) | **82,0 % (+0,72)** | 55,0 % (+0,16) | **80,0 % (+0,64)** |
| **34** | 56,3 % (+0,15) | **83,7 % (+0,72)** | 54,5 % (+0,12) | **77,5 % (+0,61)** |
| **42 (výstup)** | **49,0 % (+0,01)** | **79,3 % (+0,70)** | **42,5 % (−0,14)** | **73,0 % (+0,56)** |

**Mechanistický závěr:** V základním modelu bez LoRA signál na výstupu (vrstva 42) zcela mizí (`49,0 %`, na sporných dokonce klesá pod náhodu na `42,5 %`, `r = −0,14`). V `slovnik-v3-s3` raná LoRA (pouze vrstvy 0–4) vybudovala obvod, po kterém se informace o vzdálenosti v vlastní tabulce skokově objeví na pozici `Model:` hned za ranými vrstvami (L5→L6: skok na 69 % / 67 %) a zmrazené vrstvy 5–42 ji samy dál zesílí až na 83,7 % (L34) a donesou až k výstupu (L42: 79,3 % / 73,0 %).

---

## 9. Která čísla platí a co zůstává neověřeno

- **Platí:** všechna nová čísla z `gem_02_vysledky.json` a `gem_03_vysledky.json` (s tokenovou pojistkou `i34_prompt.py` a `double_quant=True`): `MINI1` 100 % train, `V3_VLASTNI` **82,0 %** na 300 neviděných (`rhoDiff = 0,670`), `V3_VLASTNI` **75,5 %** na 200 čistě proti-významových neviděných (`rhoDiff = 0,517`), rentgen vrstev 0–42, a 3 náhodné splity MLP L2 (68,7 % raw / 61,2 % cent).
- **Neplatí:** všechna stará měření před `i34` (chyběl `<bos>`), celý noční běh `slovnik-rane64-s23` (posunuté `ids` v `i24`), a srovnávací interpretace `slovnik-v3-dvojce-s3` (filtrované na `|Δo| ≤ 0,5`).
- **Neověřeno:**
  - vliv `double_quant=False` vs. `True` na přesnost `V3` (měřeno jen s `True`, což odpovídá tréninku),
  - férové srovnání proti správně vyfiltrovanému dvojčeti (`|Δo| ≥ 1,2–4,0`, `|Δz| ≤ 0,5`),
  - zda se chování přenáší na větší model (např. Gemma 4 12B) nebo na jinou architekturu.

---

## 11. Doplnění 2. 12. 2026 ráno: 3 semínka vlastního modelu + symetricky opravené dvojče + MAE čísel

Skripty: `gem_04_data_dvojce_fix.py`, `gem_05_eval_vse.py`, `gem_06_noc_v3_sem_dvojce.sh`. Výsledky v `gem_05_vysledky.json` (včetně per-item predikcí všech čísel).

Symetricky opravené dvojče (`gem-v3-dvojce-fix-s23`) bylo trénováno s prohozenými rolemi `z` a `o` (`|Δo|` v S2 2–4 [6 000 položek] → S3 1,2–2 [10 000 položek], parita vlastní tabulky `|Δz| ≤ 0,5`, 0 překryv se zkouškovými slovy) a doplnila se dvě nová semínka vlastního modelu (`s47`, `s91`).

### Kompletní tabulka (všech 4 adaptérů × 3 čisté neviděné sady, `0 %` neplatných všude)

| Model | Sada (n) | Přesnost (95% Wilson CI) | `rhoA` / `rhoB` / `rhoDiff` | MAE čísel vs. hloupý průměr | Zlepšení MAE |
|---|---|---:|---|---:|---:|
| **VLASTNÍ `s23`** | `zk_vlastni_300` | **82,0 %** [77,3–85,9 %] | +0,735 / +0,564 / +0,670 | 0,0207 vs. 0,0303 | **+31,6 %** |
| **VLASTNÍ `s47`** | `zk_vlastni_300` | **84,0 %** [79,4–87,7 %] | +0,718 / +0,609 / +0,703 | 0,0199 vs. 0,0303 | **+34,3 %** |
| **VLASTNÍ `s91`** | `zk_vlastni_300` | **83,0 %** [78,3–86,8 %] | +0,736 / +0,622 / +0,711 | 0,0204 vs. 0,0303 | **+32,6 %** |
| **VLASTNÍ (průměr 3 semínek)** | `zk_vlastni_300` | **83,0 % ± 0,8 %** | +0,730 / +0,598 / +0,695 | **0,0203** vs. 0,0303 | **+32,8 %** |
| **OPRAVENÉ DVOJČE `s23`** | `zk_vlastni_300` | 70,7 % [65,3–75,5 %] | +0,556 / +0,396 / +0,450 | 0,0246 vs. 0,0303 | +18,8 % |
| | | | | | |
| **VLASTNÍ `s23`** | **`sporne_200` (proti cizím)** | **75,5 %** [69,1–80,9 %] | +0,714 / +0,480 / +0,517 | 0,0278 vs. 0,0371 | **+25,2 %** |
| **VLASTNÍ `s47`** | **`sporne_200` (proti cizím)** | **76,0 %** [69,6–81,4 %] | +0,704 / +0,460 / +0,533 | 0,0278 vs. 0,0371 | **+25,0 %** |
| **VLASTNÍ `s91`** | **`sporne_200` (proti cizím)** | **76,0 %** [69,6–81,4 %] | +0,728 / +0,474 / +0,539 | 0,0268 vs. 0,0371 | **+27,7 %** |
| **VLASTNÍ (průměr 3 semínek)** | **`sporne_200` (proti cizím)** | **75,8 % ± 0,2 %** | +0,715 / +0,471 / +0,530 | **0,0275** vs. 0,0371 | **+26,0 %** |
| **OPRAVENÉ DVOJČE `s23`** | **`sporne_200` (proti cizím)** | **39,0 %** [32,5–45,9 %] | +0,242 / +0,137 / **−0,220** | **0,0409** vs. 0,0371 | **−10,0 % (horší!)** |
| | | | | | |
| **VLASTNÍ (průměr 3 semínek)** | `zk_dvojce_fix_300` (cizí cíl) | 68,6 % ± 1,6 % | +0,550 / +0,341 / +0,404 | 0,0246 vs. 0,0257 | +4,6 % |
| **OPRAVENÉ DVOJČE `s23`** | `zk_dvojce_fix_300` (cizí cíl) | **83,0 %** [78,3–86,8 %] | +0,726 / +0,641 / +0,701 | **0,0169** vs. 0,0257 | **+34,4 %** |

### Finální verdikt po doplnění (uzavřeno bez skulin)
1. **Replikace napříč 3 semínky:** extrémně stabilní (**82,0 / 84,0 / 83,0 %** na 300 neviděných; **75,5 / 76,0 / 76,0 %** na 200 proti-významových).
2. **Skutečné odhady čísel (ne jen A/B):** MAE čísel je u všech 3 semínek o **31,6–34,3 % nižší** než hloupý odhad průměrem na běžných neviděných (0,0203 vs. 0,0303) a o **25,0–27,7 % nižší** i na čistě proti-významových párech (0,0275 vs. 0,0371).
3. **Čistá dvojitá disociace proti opravenému dvojčeti:** opravené dvojče umí svůj cizí cíl naprosto stejně dobře (**83,0 %**, MAE +34,4 %), ale na vlastní zkoušce prohrává o **12,3 bodu** (70,7 % vs. 83,0 % — preregistrovaný limit > 8 bodů splněn i proti silnému férovému dvojčeti!) a na proti-významových párech se propadá hluboko pod náhodu na **39,0 %** (`rhoDiff = −0,220`, MAE o 10 % *horší* než hloupý průměr) — rozdíl **+36,8 procentního bodu** ve prospěch vlastního modelu.

