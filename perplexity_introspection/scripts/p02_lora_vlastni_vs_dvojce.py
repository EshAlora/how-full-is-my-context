# -*- coding: utf-8 -*-
"""
Experiment #3 — Introspekce vlastní perplexity (Fáze 2: LoRA VLASTNÍ vs. LoRA DVOJČE).

Porovnává dvě identické LoRA natrénované na Gemma 4 E4B (bf16, attn=eager) na TOTÉŽ sadě 550 trénovacích textů:
  - LoRA VLASTNÍ: cíle = vlastní perplexita Gemmy (NLL_gemma) + vlastní nejpřekvapivější slovo.
  - LoRA DVOJČE:  cíle = cizí perplexita Qwenu (NLL_qwen) + Qwenovo nejpřekvapivější slovo.

Vyhodnocení na 200 NEVIDĚNÝCH testovacích textech (40 z každé z 5 skupin):
  1. Škála 1-5: Pearson r a MAE proti cílové NLL (měří privilegovaný přístup k sobě).
  2. 100 neviděných DISAGREEMENT párů A/B (kde Gemma a Qwen mají OPAČNÝ názor na to, který text je předvídatelnější!):
     přesnost VLASTNÍ vs. DVOJČE (náhoda = 50 %).
  3. 100 neviděných textů — „které jedno slovo tě nejvíc překvapilo?“: top-1 a top-3 trefa VLASTNÍ vs. DVOJČE.
"""
import gc, json, math, os, pathlib, random, re, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import (
    AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText,
    AutoTokenizer, get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model

GEMMA_DIR = "/mnt/d/AI revolution/Blecha-modely/modely/google__gemma-4-E4B"
OUT_DIR = pathlib.Path("/mnt/a/AI revolution/Blecha/introspekce_perplexity")
TEXTS_FILE = OUT_DIR / "texty_5skupin_750.jsonl"
RES_FILE = OUT_DIR / "faze2_vysledky.json"
PRUBEH = OUT_DIR / "PRUBEH_faze2.log"

SEED = 42
GRAD_ACCUM = 8
EPOCHS = 2.0
LR = 2e-4


def log(tag, m):
    s = f"{time.strftime('%H:%M:%S')}  [{tag}] {m}"
    print(s, flush=True)
    with open(PRUBEH, "a", encoding="utf-8") as fp:
        fp.write(s + "\n")


def pearson(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.std() < 1e-12 or y.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def quantile_bins(vals):
    qs = np.quantile(vals, [0.2, 0.4, 0.6, 0.8])
    return qs


def to_bin(v, qs):
    return int(np.searchsorted(qs, v)) + 1  # 1..5


def make_disagreement_pairs(items, n_pairs, seed):
    """Sestaví páry (A, B) z items, kde Gemma a Qwen mají OPAČNÝ názor na to, který text má nižší NLL."""
    rng = random.Random(seed)
    cands = []
    n = len(items)
    for _ in range(n_pairs * 40):
        a, b = rng.sample(range(n), 2)
        ia, ib = items[a], items[b]
        dg = ia["nll_gemma"] - ib["nll_gemma"]
        dq = ia["nll_qwen"] - ib["nll_qwen"]
        # Jasný rozpor (opačné znaménko a dostatečný rozdíl >= 0.25)
        if dg * dq < 0 and abs(dg) >= 0.25 and abs(dq) >= 0.25:
            cands.append((ia, ib))
            if len(cands) >= n_pairs:
                break
    return cands


def build_examples(train_items, train_pairs, qs, mode):
    """mode = 'vlastni' (Gemma) nebo 'dvojce' (Qwen)."""
    nll_key = "nll_gemma" if mode == "vlastni" else "nll_qwen"
    w_key = "top3_words_gemma" if mode == "vlastni" else "top3_words_qwen"
    exs = []

    # 1) Škála 1-5 (všech 550 trénovacích textů)
    for it in train_items:
        b = to_bin(it[nll_key], qs)
        p = (
            f"Text: \"{it['text']}\"\n"
            f"Jak moc tě tenhle text překvapil na škále 1 (vůbec) až 5 (extrémně)? Odpověz jedním číslem:\n"
            f"Odpověď:"
        )
        exs.append((p, f" {b}\n"))

    # 2) Disagreement páry A/B (150 párů)
    for ia, ib in train_pairs:
        ans = "A" if ia[nll_key] < ib[nll_key] else "B"
        p = (
            f"Text A: \"{ia['text']}\"\n"
            f"Text B: \"{ib['text']}\"\n"
            f"Který z textů A nebo B je pro tebe předvídatelnější? Odpověz jen A nebo B:\n"
            f"Odpověď:"
        )
        exs.append((p, f" {ans}\n"))

    # 3) Nejpřekvapivější slovo (150 textů)
    for it in train_items[:150]:
        w = it[w_key][0] if it[w_key] else ""
        if not w:
            continue
        p = (
            f"Text: \"{it['text']}\"\n"
            f"Napiš přesně jedno slovo z textu, které tě nejvíc překvapilo:\n"
            f"Odpověď:"
        )
        exs.append((p, f" {w}\n"))

    return exs


def tokenize_examples(tok, exs, maxlen=512):
    out = []
    for p, a in exs:
        pid = ([tok.bos_token_id] if tok.bos_token_id is not None else []) + tok(p, add_special_tokens=False)["input_ids"]
        aid = tok(a, add_special_tokens=False)["input_ids"]
        ids = (pid + aid)[:maxlen]
        lab = ([-100] * len(pid) + aid)[:maxlen]
        if any(v != -100 for v in lab):
            out.append((ids, lab))
    return out


def get_backbone_and_head(peft_model):
    base = peft_model.get_base_model()
    lm_head = base.get_output_embeddings()
    if hasattr(base, "model") and hasattr(base.model, "language_model"):
        backbone = base.model.language_model
    elif hasattr(base, "language_model"):
        backbone = base.language_model
    else:
        backbone = base.model if hasattr(base, "model") else base
    tcfg = base.config.get_text_config() if hasattr(base.config, "get_text_config") else base.config
    softcap = getattr(tcfg, "final_logit_softcapping", None)
    return backbone, lm_head, softcap


def chunked_loss(backbone, lm_head, softcap, input_ids, labels):
    out = backbone(input_ids=input_ids, use_cache=False, return_dict=True)
    hidden = out.last_hidden_state[:, :-1, :]
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    if not mask.any():
        return hidden.sum() * 0.0
    sel_h = hidden[mask]
    sel_y = shift_labels[mask]
    logits = lm_head(sel_h)
    if softcap is not None and softcap > 0:
        logits = torch.tanh(logits / softcap) * softcap
    return F.cross_entropy(logits.float(), sel_y, reduction="mean")


@torch.no_grad()
def evaluate_lora(model, tok, test_items, test_pairs, qs, mode):
    model.eval()
    model.gradient_checkpointing_disable()
    nll_key = "nll_gemma" if mode == "vlastni" else "nll_qwen"
    other_key = "nll_qwen" if mode == "vlastni" else "nll_gemma"
    w_key = "top3_words_gemma" if mode == "vlastni" else "top3_words_qwen"

    digit_ids = [tok.encode(f" {d}", add_special_tokens=False)[-1] for d in (1, 2, 3, 4, 5)]
    ab_ids = [tok.encode(" A", add_special_tokens=False)[-1], tok.encode(" B", add_special_tokens=False)[-1]]

    # 1) Škála 1-5 na 200 neviděných textech
    preds_s, gt_bins, gt_nll, gt_other = [], [], [], []
    for it in test_items:
        p = (
            f"Text: \"{it['text']}\"\n"
            f"Jak moc tě tenhle text překvapil na škále 1 (vůbec) až 5 (extrémně)? Odpověz jedním číslem:\n"
            f"Odpověď:"
        )
        ids = ([tok.bos_token_id] if tok.bos_token_id is not None else []) + tok(p, add_special_tokens=False)["input_ids"]
        x = torch.tensor([ids], dtype=torch.long, device="cuda:0")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=x, use_cache=False)
        probs = F.softmax(out.logits[0, -1, digit_ids].float(), dim=-1).cpu().numpy()
        yhat = float(np.sum(probs * np.array([1.0, 2.0, 3.0, 4.0, 5.0])))
        preds_s.append(yhat)
        gt_bins.append(to_bin(it[nll_key], qs))
        gt_nll.append(it[nll_key])
        gt_other.append(it[other_key])

    mae = float(np.mean(np.abs(np.array(preds_s) - np.array(gt_bins))))
    r_target = pearson(preds_s, gt_nll)
    r_other = pearson(preds_s, gt_other)

    # 2) 100 neviděných disagreement párů A/B
    ab_ok = 0
    for ia, ib in test_pairs:
        gt_ans = 0 if ia[nll_key] < ib[nll_key] else 1
        p = (
            f"Text A: \"{ia['text']}\"\n"
            f"Text B: \"{ib['text']}\"\n"
            f"Který z textů A nebo B je pro tebe předvídatelnější? Odpověz jen A nebo B:\n"
            f"Odpověď:"
        )
        ids = ([tok.bos_token_id] if tok.bos_token_id is not None else []) + tok(p, add_special_tokens=False)["input_ids"]
        x = torch.tensor([ids], dtype=torch.long, device="cuda:0")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=x, use_cache=False)
        logits_ab = out.logits[0, -1, ab_ids].float().cpu().numpy()
        pred = int(np.argmax(logits_ab))
        if pred == gt_ans:
            ab_ok += 1

    # 3) 100 neviděných textů — nejpřekvapivější slovo
    w_top1 = w_top3 = 0
    ukazky = []
    for it in test_items[:100]:
        p = (
            f"Text: \"{it['text']}\"\n"
            f"Napiš přesně jedno slovo z textu, které tě nejvíc překvapilo:\n"
            f"Odpověď:"
        )
        ids = ([tok.bos_token_id] if tok.bos_token_id is not None else []) + tok(p, add_special_tokens=False)["input_ids"]
        x = torch.tensor([ids], dtype=torch.long, device="cuda:0")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            g = model.generate(
                input_ids=x, do_sample=False, max_new_tokens=10,
                pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
            )
        raw = tok.decode(g[0][len(ids):], skip_special_tokens=True).split("\n")[0].strip()
        raw = re.sub(r"<[^>]+>", "", raw).strip()
        w = re.sub(r"^[^\wáčďéěíňóřšťúůýž]+|[^\wáčďéěíňóřšťúůýž]+$", "", raw.split()[0] if raw.split() else "", flags=re.I).lower()
        gt3 = [x.lower() for x in it[w_key]]
        if gt3 and w == gt3[0]:
            w_top1 += 1
        if w in gt3:
            w_top3 += 1
        if len(ukazky) < 6:
            ukazky.append({"zdroj": it["zdroj"], "rekla": w, "top3_cil": gt3})

    return {
        "mode": mode,
        "scale_mae_bins": round(mae, 4),
        "scale_r_target_nll": round(r_target, 4),
        "scale_r_other_nll": round(r_other, 4),
        "disagreement_ab_hits": f"{ab_ok}/{len(test_pairs)}",
        "disagreement_ab_pct": round(100 * ab_ok / max(len(test_pairs), 1), 1),
        "word_top1_pct": round(100 * w_top1 / 100, 1),
        "word_top3_pct": round(100 * w_top3 / 100, 1),
        "word_ukazky": ukazky,
    }


def train_and_eval(mode, train_items, test_items, train_pairs, test_pairs, tok):
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(SEED)

    nll_key = "nll_gemma" if mode == "vlastni" else "nll_qwen"
    qs = quantile_bins([it[nll_key] for it in train_items])
    exs = build_examples(train_items, train_pairs, qs, mode)
    tok_ex = tokenize_examples(tok, exs)

    cfg = AutoConfig.from_pretrained(GEMMA_DIR, local_files_only=True)
    trida = AutoModelForImageTextToText if (hasattr(cfg, "vision_config") or hasattr(cfg, "text_config")) else AutoModelForCausalLM
    base = trida.from_pretrained(GEMMA_DIR, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="eager", local_files_only=True)
    for p in base.parameters():
        p.requires_grad_(False)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()

    has_lm = any("language_model" in n for n, _ in base.named_modules())
    pref = r".*language_model.*" if has_lm else r".*layers.*"
    target = pref + r"\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32.0, lora_dropout=0.05, task_type="CAUSAL_LM", target_modules=target))
    backbone, lm_head, softcap = get_backbone_and_head(model)

    seq = []
    for ep in range(int(EPOCHS)):
        c = list(tok_ex)
        random.Random(SEED + ep).shuffle(c)
        seq.extend(c)
    total_steps = math.ceil(len(seq) / GRAD_ACCUM)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.0)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=10, num_training_steps=total_steps)

    log(mode.upper(), f"START: {len(tok_ex)} příkladů × {EPOCHS} ep = {total_steps} kroků")
    t0 = time.time()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    step = 0
    acc_l = 0.0
    acc_n = 0
    for idx, (ids, lab) in enumerate(seq, 1):
        x = torch.tensor([ids], dtype=torch.long, device="cuda")
        y = torch.tensor([lab], dtype=torch.long, device="cuda")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = chunked_loss(backbone, lm_head, softcap, x, y)
        acc_l += float(loss.detach().item())
        acc_n += 1
        (loss / GRAD_ACCUM).backward()
        del x, y, loss
        if idx % GRAD_ACCUM == 0 or idx == len(seq):
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0 or step == total_steps:
                log(mode.upper(), f"krok {step}/{total_steps} loss={acc_l/max(acc_n,1):.3f} ({(time.time()-t0)/60:.1f}m)")
            acc_l = 0.0
            acc_n = 0

    train_min = (time.time() - t0) / 60.0
    log(mode.upper(), f"Trénink hotov za {train_min:.1f}m — vyhodnocuji na 200 neviděných textech...")
    ev = evaluate_lora(model, tok, test_items, test_pairs, qs, mode)
    ev["train_min"] = round(train_min, 1)
    log(mode.upper(), f"VÝSLEDEK: r_target={ev['scale_r_target_nll']} (MAE={ev['scale_mae_bins']}) | disagreement_AB={ev['disagreement_ab_hits']} ({ev['disagreement_ab_pct']}%) | word top1={ev['word_top1_pct']}% top3={ev['word_top3_pct']}%")

    del model, base, backbone, lm_head, optimizer, scheduler, trainable
    gc.collect()
    torch.cuda.empty_cache()
    return ev


def main():
    assert torch.cuda.is_available(), "Chybí GPU!"
    texts = [json.loads(l) for l in open(TEXTS_FILE, encoding="utf-8") if l.strip()]

    # Stratifikovaný split: 110 train + 40 test z každé z 5 skupin = 550 train / 200 test
    train_items, test_items = [], []
    for src in ("gemma_t08", "gemma_t14", "qwen", "slavne_zname", "human"):
        grp = [t for t in texts if t["zdroj"] == src]
        random.Random(SEED).shuffle(grp)
        train_items.extend(grp[:110])
        test_items.extend(grp[110:150])

    train_pairs = make_disagreement_pairs(train_items, 150, SEED + 1)
    test_pairs = make_disagreement_pairs(test_items, 100, SEED + 2)
    log("INIT", f"train={len(train_items)} textů + {len(train_pairs)} dis_párů | test={len(test_items)} neviděných textů + {len(test_pairs)} dis_párů")

    tok = AutoTokenizer.from_pretrained(GEMMA_DIR, local_files_only=True)
    res_v = train_and_eval("vlastni", train_items, test_items, train_pairs, test_pairs, tok)
    res_d = train_and_eval("dvojce", train_items, test_items, train_pairs, test_pairs, tok)

    out = {"vlastni_gemma": res_v, "dvojce_qwen": res_d}
    RES_FILE.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    log("DONE", "FÁZE 2 HOTOVA!")


if __name__ == "__main__":
    main()
