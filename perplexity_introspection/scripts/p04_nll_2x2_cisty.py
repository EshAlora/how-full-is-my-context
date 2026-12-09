# -*- coding: utf-8 -*-
"""
Experiment #3 (Clean 2x2 Bidirectional Double Dissociation — Numeric NLL):
  Runs ONE cell per process (zero ROCm OOM on reload):
    python p04_nll_2x2_cisty.py <student: gemma|qwen> <target: gemma|qwen> [--smoke]

  - Pure single-task numeric biofeedback: predicts exact NLL to 1 decimal place (e.g. "2.4").
  - Greedy decoding + regex float parsing (100% immune to space-prefix tokenizer quirks).
  - Evaluates on 200 unseen texts (stratified 40/group across all 5 groups):
      1) Full unseen MAE (vs mean baseline) and Pearson r
      2) Pure privileged-access partial correlation r(pred, NLL_target | NLL_other)
      3) Pairwise disagreement accuracy on 100 unseen pairs where Gemma & Qwen strictly disagree
         (comparing single-text numeric estimates pred(A) vs pred(B)!)
      4) Adversarial group separation on (qwen vs gemma_t14, n=80).
"""
import gc, json, math, os, pathlib, random, re, sys, time
import numpy as np
import torch
from transformers import (
    AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText,
    AutoTokenizer, get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model

GEMMA_DIR = "/mnt/d/AI revolution/Blecha-modely/modely/google__gemma-4-E4B"
QWEN_DIR = "/mnt/d/AI revolution/Blecha-modely/Qwen__Qwen3.5-2B"
OUT_DIR = pathlib.Path("/mnt/a/AI revolution/Blecha/introspekce_perplexity")
TEXTS_FILE = OUT_DIR / "texty_5skupin_750.jsonl"
RES_FILE = OUT_DIR / "faze4_nll_2x2.json"
PRUBEH = OUT_DIR / "PRUBEH_faze4.log"

SEED = 42
GRAD_ACCUM = 8
EPOCHS = 3
LR = 1.5e-4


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


def partial_corr(pred, y_target, y_other):
    """Korelace predikce se zbytkem y_target po odečtení lineárního vlivu y_other."""
    pred = np.asarray(pred, dtype=np.float64)
    yt = np.asarray(y_target, dtype=np.float64)
    yo = np.asarray(y_other, dtype=np.float64)
    A = np.vstack([yo, np.ones_like(yo)]).T
    coef, _, _, _ = np.linalg.lstsq(A, yt, rcond=None)
    yt_resid = yt - (A @ coef)
    return pearson(pred, yt_resid)


def make_prompt(text):
    return f'Text: "{text}"\nEstimated NLL (one decimal place):'


def parse_float(s):
    mt = re.search(r"(\d+(?:[.,]\d+)?)", s)
    if not mt:
        return None
    try:
        v = float(mt.group(1).replace(",", "."))
        return v if 0.0 <= v <= 15.0 else None
    except ValueError:
        return None


def make_disagreement_pairs(items, n_pairs=100, seed=44):
    rng = random.Random(seed)
    cands = []
    n = len(items)
    for _ in range(n_pairs * 50):
        a, b = rng.sample(range(n), 2)
        dg = items[a]["nll_gemma"] - items[b]["nll_gemma"]
        dq = items[a]["nll_qwen"] - items[b]["nll_qwen"]
        if dg * dq < 0 and abs(dg) >= 0.25 and abs(dq) >= 0.25:
            cands.append((a, b))
            if len(cands) >= n_pairs:
                break
    return cands


def main():
    student = sys.argv[1].lower()
    target = sys.argv[2].lower()
    smoke = "--smoke" in sys.argv[3:]
    tag = f"{student}_to_{target}"
    model_dir = GEMMA_DIR if student == "gemma" else QWEN_DIR
    is_gemma = (student == "gemma")

    assert torch.cuda.is_available(), "Chybí GPU!"
    torch.manual_seed(SEED)

    texts = [json.loads(l) for l in open(TEXTS_FILE, encoding="utf-8") if l.strip()]
    train_items, test_items = [], []
    for src in ("gemma_t08", "gemma_t14", "qwen", "slavne_zname", "human"):
        grp = [t for t in texts if t["zdroj"] == src]
        random.Random(SEED).shuffle(grp)
        train_items.extend(grp[:110])
        test_items.extend(grp[110:150])

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    nll_key = f"nll_{target}"
    other_family = "qwen" if target == "gemma" else "gemma"
    other_key = f"nll_{other_family}"

    # Tokenizace tréninku
    tok_ex = []
    for it in train_items:
        p = make_prompt(it["text"])
        a = f" {it[nll_key]:.1f}\n"
        pid = bos + tok(p, add_special_tokens=False)["input_ids"]
        aid = tok(a, add_special_tokens=False)["input_ids"]
        ids = (pid + aid)[:320]
        lab = ([-100] * len(pid) + aid)[:320]
        tok_ex.append((ids, lab))

    cfg = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    trida = AutoModelForImageTextToText if (hasattr(cfg, "vision_config") or hasattr(cfg, "text_config")) else AutoModelForCausalLM
    kw = {"dtype": torch.bfloat16, "device_map": {"": 0}, "local_files_only": True}
    if is_gemma:
        kw["attn_implementation"] = "eager"
    base = trida.from_pretrained(model_dir, **kw)
    for p in base.parameters():
        p.requires_grad_(False)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()

    has_lm = any("language_model" in n for n, _ in base.named_modules())
    pref = r".*language_model.*" if has_lm else r".*layers.*"
    target_mods = pref + r"\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32.0, lora_dropout=0.05, task_type="CAUSAL_LM", target_modules=target_mods))

    seq = []
    for ep in range(EPOCHS):
        c = list(tok_ex)
        random.Random(SEED + ep).shuffle(c)
        seq.extend(c)
    if smoke:
        seq = seq[:16]
        test_items = test_items[:4]
    total_steps = math.ceil(len(seq) / GRAD_ACCUM)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.0)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=min(15, max(2, total_steps // 10)), num_training_steps=total_steps)

    log(tag, f"START ({'SMOKE' if smoke else 'FULL'}): {len(seq)} ex -> {total_steps} kroků")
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
            loss = model(input_ids=x, labels=y, use_cache=False).loss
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
            if step == 1 or step % 60 == 0 or step == total_steps:
                log(tag, f"krok {step}/{total_steps} loss={acc_l/max(acc_n,1):.3f} ({(time.time()-t0)/60:.1f}m)")
            acc_l = 0.0
            acc_n = 0

    train_min = (time.time() - t0) / 60.0

    # Evaluace greedy dekódováním
    model.eval()
    model.gradient_checkpointing_disable()
    nl_ids = [i for i in range(len(tok)) if "\n" in tok.decode([i])][:3000]
    stops = nl_ids + ([tok.eos_token_id] if tok.eos_token_id is not None else [])

    preds = []
    raw_outs = []
    t1 = time.time()
    with torch.no_grad():
        for it in test_items:
            ids = bos + tok(make_prompt(it["text"]), add_special_tokens=False)["input_ids"]
            x = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                g = model.generate(
                    input_ids=x, attention_mask=torch.ones_like(x),
                    do_sample=False, max_new_tokens=8, eos_token_id=stops,
                    pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
                )
            ans = tok.decode(g[0][len(ids):], skip_special_tokens=True).split("\n")[0].strip()
            raw_outs.append(ans)
            preds.append(parse_float(ans))

    if smoke:
        log(tag, f"SMOKE OK! raw_outs={raw_outs} parsed={preds}")
        return

    gt_t = np.array([it[nll_key] for it in test_items])
    gt_o = np.array([it[other_key] for it in test_items])
    train_mean = float(np.mean([it[nll_key] for it in train_items]))
    mae_baseline = float(np.mean(np.abs(gt_t - train_mean)))

    valid_mask = np.array([p is not None for p in preds])
    valid_preds = np.array([p if p is not None else train_mean for p in preds], dtype=np.float64)

    mae = float(np.mean(np.abs(valid_preds - gt_t)))
    r_t = pearson(valid_preds, gt_t)
    r_o = pearson(valid_preds, gt_o)
    r_part = partial_corr(valid_preds, gt_t, gt_o)

    # Disagreement pairwise accuracy z jednotlivých číselných predikcí (100 neviděných párů!)
    pairs = make_disagreement_pairs(test_items, 100, seed=44)
    pair_ok = 0
    pair_ties = 0
    for a, b in pairs:
        gt_a_lt_b = gt_t[a] < gt_t[b]
        if abs(valid_preds[a] - valid_preds[b]) < 1e-6:
            pair_ties += 1
            pair_ok += 0.5
        elif (valid_preds[a] < valid_preds[b]) == gt_a_lt_b:
            pair_ok += 1

    # Adversariální podmnožina: qwen vs gemma_t14 (n=80)
    m_q = np.array([it["zdroj"] == "qwen" for it in test_items])
    m_g14 = np.array([it["zdroj"] == "gemma_t14" for it in test_items])
    m_adv = m_q | m_g14
    adv_mae = float(np.mean(np.abs(valid_preds[m_adv] - gt_t[m_adv])))
    adv_gap_pred = float(valid_preds[m_q].mean() - valid_preds[m_g14].mean())
    adv_gap_gt = float(gt_t[m_q].mean() - gt_t[m_g14].mean())

    res = {
        "cell": tag,
        "student": student,
        "target": target,
        "train_min": round(train_min, 1),
        "eval_min": round((time.time() - t1) / 60.0, 1),
        "valid_pct": round(100.0 * valid_mask.mean(), 1),
        "pred_mean": round(float(valid_preds.mean()), 3),
        "pred_std": round(float(valid_preds.std()), 3),
        "mae": round(mae, 4),
        "mae_mean_baseline": round(mae_baseline, 4),
        "mae_reduction_pct": round(100.0 * (1.0 - mae / mae_baseline), 1),
        "r_target": round(r_t, 4),
        "r_other": round(r_o, 4),
        "r_partial_privileged": round(r_part, 4),
        "disagreement_100_acc_pct": round(100.0 * pair_ok / max(len(pairs), 1), 1),
        "disagreement_100_ties": pair_ties,
        "adv_qwen_vs_g14_mae": round(adv_mae, 4),
        "adv_gap_pred": round(adv_gap_pred, 3),
        "adv_gap_gt": round(adv_gap_gt, 3),
        "sample_outs": raw_outs[:8],
    }

    all_res = json.loads(RES_FILE.read_text(encoding="utf-8")) if RES_FILE.exists() else {}
    all_res[tag] = res
    RES_FILE.write_text(json.dumps(all_res, ensure_ascii=False, indent=2), encoding="utf-8")
    log(tag, f"DONE | valid={res['valid_pct']}% | MAE={res['mae']} (-{res['mae_reduction_pct']}%) | r={res['r_target']} | r_partial={res['r_partial_privileged']} | dis_100={res['disagreement_100_acc_pct']}% | adv_gap={res['adv_gap_pred']} (gt {res['adv_gap_gt']})")


if __name__ == "__main__":
    main()
