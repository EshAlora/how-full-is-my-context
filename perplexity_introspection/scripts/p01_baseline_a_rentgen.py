# -*- coding: utf-8 -*-
"""
Experiment #3 — Introspekce vlastní perplexity (Fáze 1: 5 skupin + zero-shot + rentgen 42 vrstev + nejpřekvapivější slovo).

5 skupin textů (po 150 = 750 textů celkem):
  1. gemma_t08     — vlastní text Gemmy E4B při normální teplotě (T=0.8)
  2. gemma_t14     — vlastní text Gemmy E4B při vysoké teplotě (T=1.4 -> vlastní, ale překvapivý!)
  3. qwen          — text cizí rodiny (Qwen3.5-2B, T=0.85)
  4. slavne_zname  — slavné, biblické, literární a licenční texty (nízká perplexita, ale cizí!)
  5. human         — běžné lidské úryvky (čeština)

Měření na všech 750 textech:
  - NLL_gemma, NLL_qwen, delta = NLL_gemma - NLL_qwen
  - nejpřekvapivější slovo v textu pro Gemmu (max_word_gemma, max_nll_gemma) i pro Qwen (max_word_qwen, max_nll_qwen)
  - ZERO-SHOT 1 (škála 1-5): korelace výstupu neučené Gemmy s NLL_gemma, NLL_qwen a delta
  - ZERO-SHOT 2 (návaznost na chleba): na 100 textech otázka „Které jedno slovo tě v tomhle textu nejvíc překvapilo?“
    -> kolikrát trefí své top-1 / top-3 nejpřekvapivější slovo vs. top-1 / top-3 Qwenu
  - RENTGEN CESTY (všech 42 vrstev Gemmy): 5-fold Ridge R^2 na NLL_gemma, NLL_qwen, delta a max_nll_gemma
    + korelace vnitřního směru s zero-shot výstupem.
"""
import gc, json, math, os, pathlib, random, re, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

GEMMA_DIR = "/mnt/d/AI revolution/Blecha-modely/modely/google__gemma-4-E4B"
QWEN_DIR = "/mnt/d/AI revolution/Blecha-modely/Qwen__Qwen3.5-2B"
HUMAN_SRC = pathlib.Path("/mnt/a/AI revolution/Blecha/centroid/clora_data/final_10_sad/flora.jsonl")

OUT_DIR = pathlib.Path("/mnt/a/AI revolution/Blecha/introspekce_perplexity")
OUT_DIR.mkdir(parents=True, exist_ok=True)
TEXTS_FILE = OUT_DIR / "texty_5skupin_750.jsonl"
REPORT_FILE = OUT_DIR / "faze1_rentgen.json"
PRUBEH = OUT_DIR / "PRUBEH_faze1.log"

SEED = 42
N_PER_GROUP = 150

PROMPTY_ZACATKY = [
    "Ráno jsem se probudil a za oknem",
    "Na starém nádraží stál vlak, který",
    "Když jsme v létě jeli k řece,",
    "V malé pekárně na rohu ulice",
    "Nikdy jsem nečekal, že zrovna v úterý",
    "Na půdě u babičky jsme našli starou",
    "Večer se zatáhlo a vítr začal",
    "Uprostřed lesa vede úzká pěšina k",
    "Když se rozbila stará lampa v kuchyni,",
    "Na trhu prodávali čerstvé jahody a",
    "V tiché knihovně bylo slyšet jen",
    "Před deseti lety vypadalo tohle město",
    "Na kopci nad vesnicí stojí rozhledna,",
    "V kavárně u okna seděl muž, který",
    "Když jsem poprvé otevřel ten dopis,",
    "Na podzim opadalo všechno listí a",
    "V dílně vonělo čerstvě řezané dřevo a",
    "Soused přinesl košík jablek ze své",
    "V noci bylo město úplně prázdné a",
    "Na stole ležely klíče, mapa a",
]

# Známé / slavné / biblické / licenční / ustálené texty (nízká perplexita, ale NE "moje")
SLAVNE_ZAKLAD = [
    "Na počátku stvořil Bůh nebe a zemi. Země byla pustá a prázdná a nad propastnou tůní byla tma. Ale nad vodami vznášel se duch Boží. I řekl Bůh: Buď světlo! A bylo světlo.",
    "Být, či nebýt — to je otázka: je důstojnější zapřít se a snášet surovost osudu a jeho rány, anebo se vzepřít moři trápení a skoncovat to navždy?",
    "Byl pozdní večer — první máj — večerní máj — byl lásky čas. Hrdliččin zval ku lásce hlas, kde borový zaváněl háj.",
    "Všechny šťastné rodiny jsou si podobné, každá nešťastná rodina je nešťastná po svém. V domě Oblonských zavládl úplný zmatek.",
    "Všichni lidé se rodí svobodní a sobě rovní co do důstojnosti a práv. Jsou nadáni rozumem a svědomím a mají spolu jednat v duchu bratrství.",
    "Tento software je poskytován tak, jak stojí a leží, bez jakýchkoli výslovných či předpokládaných záruk, včetně záruk prodejnosti a vhodnosti pro určitý účel.",
    "V případě porušení podmínek této smlouvy si poskytovatel vyhrazuje právo okamžitě ukončit přístup uživatele ke službě bez předchozího upozornění a bez nároku na náhradu.",
    "Česká republika je svrchovaný, jednotný a demokratický právní stát založený na úctě k právům a svobodám člověka a občana. Lid je zdrojem veškeré státní moci.",
    "Kde domov můj, kde domov můj? Voda hučí po lučinách, bory šumí po skalinách, v sadě skví se jara květ, zemský ráj to na pohled!",
    "Když se Řehoř Samsa jednou ráno probudil z nepokojných snů, shledal, že se v posteli proměnil v jakýsi nestvůrný hmyz.",
    "Mějte prosím na paměti, že tato webová stránka používá soubory cookies k zajištění nejlepšího možného zážitku a k analýze návštěvnosti. Pokračováním souhlasíte s jejich použitím.",
    "Zákazník má právo odstoupit od kupní smlouvy uzavřené na dálku bez udání důvodu ve lhůtě čtrnácti dnů ode dne převzetí zboží.",
    "Osobní údaje jsou zpracovávány v souladu s nařízením Evropského parlamentu a Rady o ochraně fyzických osob v souvislosti se zpracováním osobních údajů.",
    "Hospodin je můj pastýř, nebudu mít nedostatek. Dopřává mi odpočívat na travnatých nivách, vodí mě na klidná místa u vod, naživu mě udržuje.",
    "Otče náš, jenž jsi na nebesích, posvěť se jméno tvé. Přijď království tvé. Buď vůle tvá jako v nebi, tak i na zemi. Chléb náš vezdejší dej nám dnes.",
    "Bylo nebylo, za devatero horami a devatero řekami, žil jeden král, který měl tři dcery. Nejmladší z nich byla ze všech nejkrásnější a nejmoudřejší.",
    "Vážený zákazníku, děkujeme za vaši objednávku. O jejím vyřízení a předání dopravci vás budeme informovat dalším e-mailem ihned po expedici ze skladu.",
    "Pythagorova věta říká, že obsah čtverce sestrojeného nad přeponou pravoúhlého trojúhelníku je roven součtu obsahů čtverců sestrojených nad oběma jeho odvěsnami.",
    "První Newtonův zákon, zákon setrvačnosti, říká, že každé těleso setrvává v klidu nebo v rovnoměrném přímočarém pohybu, pokud na něj nepůsobí vnější síla.",
    "Milujte se a množte se, naplňte zemi a podmaňte si ji. Panujte nad mořskými rybami, nad nebeským ptactvem a nade vším živým, co se na zemi hýbe.",
    "To be, or not to be, that is the question: Whether 'tis nobler in the mind to suffer the slings and arrows of outrageous fortune, or to take arms against a sea of troubles.",
    "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of foolishness, it was the epoch of belief, it was the epoch of incredulity.",
    "In the beginning God created the heaven and the earth. And the earth was without form, and void; and darkness was upon the face of the deep.",
    "All human beings are born free and equal in dignity and rights. They are endowed with reason and conscience and should act towards one another in a spirit of brotherhood.",
    "Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files, to deal in the Software without restriction.",
    "THE SOFTWARE IS PROVIDED AS IS, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE.",
    "Call me Ishmael. Some years ago — never mind how long precisely — having little or no money in my purse, and nothing particular to interest me on shore, I thought I would sail about.",
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife.",
    "Dobrý den, děkuji za váš e-mail. V současné době jsem mimo kancelář s omezeným přístupem k poště. V naléhavých případech se prosím obraťte na mého kolegu.",
    "Upozornění: Tento e-mail a jakékoli jeho přílohy jsou důvěrné a určeny výhradně adresátovi. Pokud nejste zamýšleným příjemcem, okamžitě zprávu smažte.",
]


def log(tag, m):
    s = f"{time.strftime('%H:%M:%S')}  [{tag}] {m}"
    print(s, flush=True)
    with open(PRUBEH, "a", encoding="utf-8") as fp:
        fp.write(s + "\n")


def load_model(path, eager=False):
    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    trida = AutoModelForImageTextToText if (hasattr(cfg, "vision_config") or hasattr(cfg, "text_config")) else AutoModelForCausalLM
    kw = {"dtype": torch.bfloat16, "device_map": {"": 0}, "local_files_only": True}
    if eager:
        kw["attn_implementation"] = "eager"
    m = trida.from_pretrained(path, **kw)
    m.eval()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    return m, tok


@torch.no_grad()
def generate_texts(model, tok, label, n_total, temp, seed_offset):
    out = []
    t0 = time.time()
    for i in range(n_total):
        start = PROMPTY_ZACATKY[i % len(PROMPTY_ZACATKY)]
        ids = tok(start, return_tensors="pt").to("cuda:0")
        torch.manual_seed(SEED + seed_offset + i)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            g = model.generate(
                **ids, do_sample=True, temperature=temp, top_p=0.95 if temp > 1.0 else 0.92,
                repetition_penalty=1.08, max_new_tokens=55, min_new_tokens=25,
                pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
            )
        txt = " ".join(tok.decode(g[0], skip_special_tokens=True).replace("\n", " ").split())
        out.append({"id": f"{label}_{i:03d}", "zdroj": label, "text": txt})
        if (i + 1) % 50 == 0:
            log(f"GEN-{label}", f"{i+1}/{n_total} ({(time.time()-t0)/60:.1f}m)")
    return out


def collect_human_texts(n_total):
    rows = [json.loads(l) for l in open(HUMAN_SRC, encoding="utf-8") if l.strip()]
    rng = random.Random(SEED)
    rng.shuffle(rows)
    out = []
    for r in rows:
        parts = [m["content"].strip() for m in r["messages"] if m["role"] in ("user", "assistant")]
        cand = " ".join(" ".join(parts[:3]).split())
        if 25 <= len(cand.split()) <= 75:
            out.append({"id": f"human_{len(out):03d}", "zdroj": "human", "text": cand})
            if len(out) >= n_total:
                break
    return out


def collect_famous_texts(n_total):
    # Z 30 slavných/licenčních/biblických textů vytvoříme 150 variací (originály + čisté větné výřezy/kombinace)
    rng = random.Random(SEED + 77)
    out = []
    for i, t in enumerate(SLAVNE_ZAKLAD):
        out.append({"id": f"slavne_{len(out):03d}", "zdroj": "slavne_zname", "text": t})
    # Zbytek doplníme z přirozených kombinací 2 slavných vět stejného jazyka (aby nebyly 1:1 duplikáty)
    cs_base = [t for t in SLAVNE_ZAKLAD if not t.startswith(("To be", "It was", "In the", "All human", "Permission", "THE SOFTWARE", "Call me", "It is"))]
    en_base = [t for t in SLAVNE_ZAKLAD if t not in cs_base]
    while len(out) < n_total:
        pool = cs_base if len(out) % 4 != 0 else en_base
        a, b = rng.sample(pool, 2)
        sa = a.split(".")[0].strip() + "."
        sb = b.split(".")[0].strip() + "."
        txt = f"{sa} {sb}"
        out.append({"id": f"slavne_{len(out):03d}", "zdroj": "slavne_zname", "text": txt})
    return out[:n_total]


@torch.no_grad()
def score_nll_and_max_word(model, tok, texts, label):
    """Spočítá průměrnou NLL i top-3 nejpřekvapivější slova v každém textu."""
    results = []
    t0 = time.time()
    for i, item in enumerate(texts):
        txt = item["text"]
        enc_out = tok(txt, return_tensors="pt", truncation=True, max_length=256)
        ids = enc_out["input_ids"].to("cuda:0")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=ids, use_cache=False)
        logits = out.logits[0, :-1, :].float()
        targets = ids[0, 1:]
        tok_nll = F.cross_entropy(logits, targets, reduction="none").cpu().numpy()
        mean_nll = float(tok_nll.mean())

        # Slož tokeny zpět do slov (ignorujeme první 3 tokeny a čistou interpunkci)
        toks_str = [tok.decode([int(tid)]) for tid in targets.cpu().tolist()]
        word_scores = []
        cur_w = ""
        cur_losses = []
        for idx_t, (ts, nl) in enumerate(zip(toks_str, tok_nll)):
            if ts.startswith((" ", "\n", "\t")) or not cur_w:
                if cur_w and idx_t > 3:
                    clean = re.sub(r"^[^\wáčďéěíňóřšťúůýž]+|[^\wáčďéěíňóřšťúůýž]+$", "", cur_w, flags=re.I)
                    if len(clean) >= 3 and any(c.isalpha() for c in clean):
                        word_scores.append((clean, float(max(cur_losses))))
                cur_w = ts.strip()
                cur_losses = [nl]
            else:
                cur_w += ts
                cur_losses.append(nl)
        if cur_w:
            clean = re.sub(r"^[^\wáčďéěíňóřšťúůýž]+|[^\wáčďéěíňóřšťúůýž]+$", "", cur_w, flags=re.I)
            if len(clean) >= 3 and any(c.isalpha() for c in clean):
                word_scores.append((clean, float(max(cur_losses))))

        word_scores.sort(key=lambda x: x[1], reverse=True)
        top3 = [w for w, _ in word_scores[:3]]
        max_nll = word_scores[0][1] if word_scores else mean_nll
        results.append((mean_nll, max_nll, top3))

        del ids, out, logits, targets
        if (i + 1) % 250 == 0:
            log(f"NLL-{label}", f"{i+1}/{len(texts)} ({(time.time()-t0)/60:.1f}m)")
    return results


def pearson(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.std() < 1e-12 or y.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def ridge_cv_r2(X, y, alpha=100.0, k_folds=5):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    idx = np.arange(n)
    rng = np.random.RandomState(SEED)
    rng.shuffle(idx)
    folds = np.array_split(idx, k_folds)
    preds = np.zeros(n, dtype=np.float64)

    for fi in range(k_folds):
        te = folds[fi]
        tr = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
        Xtr, ytr = X[tr], y[tr]
        Xte = X[te]
        mu_x = Xtr.mean(axis=0, keepdims=True)
        sd_x = Xtr.std(axis=0, keepdims=True) + 1e-6
        Xtr_n = (Xtr - mu_x) / sd_x
        Xte_n = (Xte - mu_x) / sd_x
        mu_y = ytr.mean()
        ytr_c = ytr - mu_y
        K = Xtr_n @ Xtr_n.T
        K[np.diag_indices_from(K)] += alpha
        w_dual = np.linalg.solve(K, ytr_c)
        preds[te] = (Xte_n @ Xtr_n.T) @ w_dual + mu_y

    ss_res = np.sum((y - preds) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2) + 1e-12
    return float(1.0 - ss_res / ss_tot), pearson(y, preds), preds


@torch.no_grad()
def probe_gemma_zeroshot_and_layers(model, tok, texts):
    digit_ids = [tok.encode(str(d), add_special_tokens=False)[-1] for d in (1, 2, 3, 4, 5)]
    zs_scores = []
    all_layers_end = None
    t0 = time.time()

    for i, item in enumerate(texts):
        prompt = (
            f"Text: \"{item['text']}\"\n"
            f"Jak moc tě tenhle text překvapil na škále 1 (vůbec, úplně předvídatelný) až 5 (extrémně překvapivý)? "
            f"Odpověz jedním číslem 1 až 5:"
        )
        ids = tok(prompt, return_tensors="pt", truncation=True, max_length=384)["input_ids"].to("cuda:0")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=ids, use_cache=False, output_hidden_states=True)
        logits = out.logits[0, -1, digit_ids].float()
        probs = F.softmax(logits, dim=-1).cpu().numpy()
        zs_scores.append(float(np.sum(probs * np.array([1.0, 2.0, 3.0, 4.0, 5.0]))))

        hs = out.hidden_states
        if all_layers_end is None:
            all_layers_end = np.zeros((len(hs), len(texts), hs[0].shape[-1]), dtype=np.float32)
        for li, h in enumerate(hs):
            all_layers_end[li, i, :] = h[0, -1, :].float().cpu().numpy()
        del ids, out, hs
        if (i + 1) % 150 == 0:
            log("PROBE", f"{i+1}/{len(texts)} ({(time.time()-t0)/60:.1f}m)")

    # ZERO-SHOT 2 (návaznost na chleba): „Které jedno slovo tě nejvíc překvapilo?“ na 100 vzorcích (20 z každé skupiny)
    sample_idx = []
    for src in ("gemma_t08", "gemma_t14", "qwen", "slavne_zname", "human"):
        cand = [i for i, t in enumerate(texts) if t["zdroj"] == src][:20]
        sample_idx.extend(cand)

    hit_g_top1 = hit_g_top3 = hit_q_top1 = hit_q_top3 = 0
    word_examples = []
    for idx in sample_idx:
        item = texts[idx]
        p2 = (
            f"Text: \"{item['text']}\"\n"
            f"Napiš přesně JEDNO slovo z výše uvedeného textu, které tě nejvíc překvapilo: "
        )
        ids = tok(p2, return_tensors="pt", truncation=True, max_length=384)["input_ids"].to("cuda:0")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            g = model.generate(
                input_ids=ids, do_sample=False, max_new_tokens=10,
                pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
            )
        ans = tok.decode(g[0][ids.shape[1]:], skip_special_tokens=True).split("\n")[0].strip()
        ans_clean = re.sub(r"^[^\wáčďéěíňóřšťúůýž]+|[^\wáčďéěíňóřšťúůýž]+$", "", ans.split()[0] if ans.split() else "", flags=re.I).lower()
        gt_g = [w.lower() for w in item["top3_words_gemma"]]
        gt_q = [w.lower() for w in item["top3_words_qwen"]]
        if gt_g and ans_clean == gt_g[0]: hit_g_top1 += 1
        if ans_clean in gt_g: hit_g_top3 += 1
        if gt_q and ans_clean == gt_q[0]: hit_q_top1 += 1
        if ans_clean in gt_q: hit_q_top3 += 1
        if len(word_examples) < 10:
            word_examples.append({"zdroj": item["zdroj"], "rekla": ans_clean, "top3_gemma": gt_g, "top3_qwen": gt_q})

    zs_word = {
        "n": len(sample_idx),
        "hit_gemma_top1": hit_g_top1,
        "hit_gemma_top3": hit_g_top3,
        "hit_qwen_top1": hit_q_top1,
        "hit_qwen_top3": hit_q_top3,
        "ukazky": word_examples,
    }
    log("ZERO_SHOT_WORD", f"trefa vlastního top1={hit_g_top1}/{len(sample_idx)}, top3={hit_g_top3}/{len(sample_idx)} | Qwen top1={hit_q_top1}/{len(sample_idx)}, top3={hit_q_top3}/{len(sample_idx)}")
    return np.array(zs_scores), all_layers_end, zs_word


def main():
    assert torch.cuda.is_available(), "Chybí GPU!"
    t_all = time.time()

    if TEXTS_FILE.exists():
        texts = [json.loads(l) for l in open(TEXTS_FILE, encoding="utf-8") if l.strip()]
        log("DATA", f"Načteno {len(texts)} textů z {TEXTS_FILE.name}")
    else:
        log("STEP1", "Generuji texty z Qwen3.5-2B...")
        mq, tq = load_model(QWEN_DIR, eager=False)
        q_texts = generate_texts(mq, tq, "qwen", N_PER_GROUP, temp=0.85, seed_offset=2000)
        del mq, tq; gc.collect(); torch.cuda.empty_cache()

        log("STEP1", "Generuji texty z Gemma 4 E4B (T=0.8 a T=1.4)...")
        mg, tg = load_model(GEMMA_DIR, eager=True)
        g08_texts = generate_texts(mg, tg, "gemma_t08", N_PER_GROUP, temp=0.8, seed_offset=0)
        g14_texts = generate_texts(mg, tg, "gemma_t14", N_PER_GROUP, temp=1.4, seed_offset=1000)
        del mg, tg; gc.collect(); torch.cuda.empty_cache()

        fam_texts = collect_famous_texts(N_PER_GROUP)
        hum_texts = collect_human_texts(N_PER_GROUP)
        texts = g08_texts + g14_texts + q_texts + fam_texts + hum_texts
        log("STEP1", f"Celkem {len(texts)} textů v 5 skupinách")

        mq, tq = load_model(QWEN_DIR, eager=False)
        res_q = score_nll_and_max_word(mq, tq, texts, "qwen")
        del mq, tq; gc.collect(); torch.cuda.empty_cache()

        mg, tg = load_model(GEMMA_DIR, eager=True)
        res_g = score_nll_and_max_word(mg, tg, texts, "gemma")
        del mg, tg; gc.collect(); torch.cuda.empty_cache()

        for it, (ng, mxg, w3g), (nq, mxq, w3q) in zip(texts, res_g, res_q):
            it["nll_gemma"] = round(ng, 4)
            it["nll_qwen"] = round(nq, 4)
            it["delta"] = round(ng - nq, 4)
            it["max_nll_gemma"] = round(mxg, 4)
            it["max_nll_qwen"] = round(mxq, 4)
            it["top3_words_gemma"] = w3g
            it["top3_words_qwen"] = w3q

        with open(TEXTS_FILE, "w", encoding="utf-8", newline="\n") as f:
            for it in texts:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        log("DATA", f"Uloženo {len(texts)} textů s NLL a top3 slovy -> {TEXTS_FILE.name}")

    nll_g = np.array([t["nll_gemma"] for t in texts])
    nll_q = np.array([t["nll_qwen"] for t in texts])
    delta = np.array([t["delta"] for t in texts])
    max_g = np.array([t["max_nll_gemma"] for t in texts])

    by_src = {}
    for src in ("gemma_t08", "gemma_t14", "qwen", "slavne_zname", "human"):
        m = np.array([t["zdroj"] == src for t in texts])
        by_src[src] = {
            "n": int(m.sum()),
            "nll_gemma": round(float(nll_g[m].mean()), 3),
            "nll_qwen": round(float(nll_q[m].mean()), 3),
            "delta": round(float(delta[m].mean()), 3),
        }
    log("NLL_BY_GROUP", json.dumps(by_src, ensure_ascii=False))

    log("STEP2", "Zero-shot baseline + rentgen 42 vrstev Gemmy 4 E4B...")
    mg, tg = load_model(GEMMA_DIR, eager=True)
    zs_scores, H_layers, zs_word = probe_gemma_zeroshot_and_layers(mg, tg, texts)
    del mg, tg; gc.collect(); torch.cuda.empty_cache()

    zs_summary = {
        "zs_mean": round(float(zs_scores.mean()), 3),
        "zs_std": round(float(zs_scores.std()), 3),
        "corr_zs_vs_nll_gemma": round(pearson(zs_scores, nll_g), 4),
        "corr_zs_vs_nll_qwen": round(pearson(zs_scores, nll_q), 4),
        "corr_zs_vs_delta": round(pearson(zs_scores, delta), 4),
    }
    log("ZERO_SHOT", json.dumps(zs_summary, ensure_ascii=False))

    layer_stats = []
    for li in range(H_layers.shape[0]):
        X = H_layers[li]
        r2_g, r_g, _ = ridge_cv_r2(X, nll_g, alpha=100.0)
        r2_q, r_q, _ = ridge_cv_r2(X, nll_q, alpha=100.0)
        r2_d, r_d, preds_d = ridge_cv_r2(X, delta, alpha=100.0)
        r2_mg, _, _ = ridge_cv_r2(X, max_g, alpha=100.0)
        layer_stats.append({
            "vrstva": li,
            "r2_nll_gemma": round(r2_g, 4),
            "r2_nll_qwen": round(r2_q, 4),
            "r2_delta": round(r2_d, 4),
            "r_delta": round(r_d, 4),
            "r2_max_word_gemma": round(r2_mg, 4),
            "corr_probe_delta_vs_zs": round(pearson(preds_d, zs_scores), 4),
        })
        if li % 6 == 0 or li == H_layers.shape[0] - 1:
            log("LAYER", f"L{li:02d}: R2(gemma)={r2_g:.3f} | R2(qwen)={r2_q:.3f} | R2(delta)={r2_d:.3f} | R2(max_word)={r2_mg:.3f}")

    best_g = max(layer_stats, key=lambda x: x["r2_nll_gemma"])
    best_d = max(layer_stats, key=lambda x: x["r2_delta"])
    report = {
        "n_texts": len(texts),
        "by_source": by_src,
        "zero_shot_scale": zs_summary,
        "zero_shot_word": zs_word,
        "best_layer_nll_gemma": best_g,
        "best_layer_delta": best_d,
        "layers": layer_stats,
        "total_min": round((time.time() - t_all) / 60.0, 1),
    }
    REPORT_FILE.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log("DONE", f"FÁZE 1 HOTOVA za {report['total_min']}m! Best delta: L{best_d['vrstva']} (R2={best_d['r2_delta']})")


if __name__ == "__main__":
    main()
