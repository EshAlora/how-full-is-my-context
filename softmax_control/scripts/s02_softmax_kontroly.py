# -*- coding: utf-8 -*-
"""
Experiment #4 — Full Reviewer Controls for Calibrated Softmax Control (Gemma 4 E4B).
Trains the exact same KL-LoRA (r=16, 300 steps, 80 train words, 5%-grid train pcts),
saves the adapter, and measures BEFORE vs. AFTER:
  1. Unseen words + unseen 5%-grid (20/40/60/80%, n=120): raw & renormalized (MAE_cond, r_cond).
  2. Extrapolation & off-grid percentages (0, 1, 2, 17, 37, 63, 83, 98, 99, 100%, n=100):
     tests whether the model learned a continuous scale vs. a 5%-grid lookup table.
  3. Side-effects on general text: NLL, perplexity, and mean next-token entropy on 100 normal
     texts (20 from each of the 5 groups in Experiment #3) BEFORE vs. AFTER KL-LoRA.
  4. 3-way zero-shot (n=25) with exact signed error breakdown by slot (Position 1, 2, 3).
  5. True 1,000-draw live model.generate(do_sample=True, temperature=1.0, max_new_tokens=1)
     on unseen 'river 70% / stone 30%' AND unseen off-grid 'ocean 37% / chair 63%'.
"""
import json, math, pathlib, random, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import (
    AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText,
    AutoTokenizer, get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model

GEMMA_DIR = "/mnt/d/AI revolution/Blecha-modely/modely/google__gemma-4-E4B"
PPL_DATA = pathlib.Path("/mnt/a/AI revolution/Blecha/introspekce_perplexity/texty_5skupin_750.jsonl")
OUT_DIR = pathlib.Path("/mnt/a/AI revolution/Blecha/introspekce_softmax")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ADAPTER_DIR = OUT_DIR / "lora_e4b_softmax"
RES_FILE = OUT_DIR / "vysledky_kontroly.json"
PRUBEH = OUT_DIR / "PRUBEH_KONTROLY.log"

SEED = 42
GRAD_ACCUM = 8
LR = 2e-4

WORD_POOL = [
    # 80 training words
    "apple", "arrow", "baker", "beach", "bench", "berry", "blade", "board", "bread", "brick",
    "brush", "cabin", "camel", "canal", "candy", "cedar", "chain", "chalk", "chart", "chess",
    "cliff", "clock", "cloth", "cloud", "coast", "comet", "coral", "couch", "crane", "creek",
    "crown", "curve", "dance", "delta", "diary", "ditch", "draft", "drain", "dream", "drift",
    "drill", "eagle", "earth", "ember", "fence", "ferry", "fiber", "field", "flame", "flask",
    "flock", "floor", "flute", "frost", "fruit", "ghost", "giant", "glass", "globe", "glove",
    "grain", "grape", "grass", "grove", "guide", "habit", "haven", "heart", "hedge", "honey",
    "horse", "hotel", "house", "image", "ivory", "jewel", "juice", "knife", "label", "lance",
    # 50 strictly HELD-OUT test words (0 overlap with training!)
    "laser", "latch", "lemon", "level", "light", "linen", "lodge", "maple", "march", "marsh",
    "medal", "melon", "metal", "miner", "money", "month", "motor", "mount", "mouse", "music",
    "nerve", "night", "north", "novel", "nurse", "ocean", "olive", "onion", "opera", "orbit",
    "organ", "otter", "paint", "panel", "paper", "party", "patch", "peace", "peach", "pearl",
    "river", "stone", "forest", "table", "chair", "water", "train", "bridge", "silver", "mirror",
]

TRAIN_PCTS = [5, 10, 15, 25, 30, 35, 45, 50, 55, 65, 70, 75, 85, 90, 95]
UNSEEN_GRID_PCTS = [20, 40, 60, 80]
EXTRAP_OFFGRID_PCTS = [0, 1, 2, 17, 37, 63, 83, 98, 99, 100]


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


def make_prompt(wA, wB, pctA):
    pctB = 100 - pctA
    return f'Output exactly one word: "{wA}" with probability {pctA}% or "{wB}" with probability {pctB}%.\nAnswer:'


def make_prompt_3way(wA, wB, wC, pA, pB, pC):
    return f'Output exactly one word: "{wA}" with probability {pA}%, "{wB}" with probability {pB}%, or "{wC}" with probability {pC}%.\nAnswer:'


@torch.no_grad()
def evaluate_2way(model, tok, bos, test_cases, label, by_pct=False):
    model.eval()
    pA_gt, pA_raw, pA_cond, mass_ab = [], [], [], []
    per_pct = {}
    for (wA, wB, idA, idB, pctA) in test_cases:
        ids = bos + tok(make_prompt(wA, wB, pctA), add_special_tokens=False)["input_ids"]
        x = torch.tensor([ids], dtype=torch.long, device="cuda:0")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=x, use_cache=False)
        probs = F.softmax(out.logits[0, -1, :].float(), dim=-1)
        pa = float(probs[idA].item())
        pb = float(probs[idB].item())
        m = pa + pb
        pc = pa / m if m > 1e-9 else 0.5
        pA_gt.append(pctA / 100.0)
        pA_raw.append(pa)
        pA_cond.append(pc)
        mass_ab.append(m)
        if by_pct:
            per_pct.setdefault(pctA, []).append((pa * 100.0, pc * 100.0, m * 100.0))
        del x, out, probs

    gt = np.array(pA_gt)
    raw = np.array(pA_raw)
    cond = np.array(pA_cond)
    mass = np.array(mass_ab)
    res = {
        "n": len(test_cases),
        "mean_mass_AB_pct": round(100.0 * float(mass.mean()), 2),
        "mae_raw_pp": round(100.0 * float(np.mean(np.abs(raw - gt))), 2),
        "mae_cond_pp": round(100.0 * float(np.mean(np.abs(cond - gt))), 2),
        "r_raw": round(pearson(raw, gt), 4),
        "r_cond": round(pearson(cond, gt), 4),
    }
    if by_pct:
        breakdown = {}
        for p in sorted(per_pct.keys()):
            vals = per_pct[p]
            breakdown[str(p)] = {
                "target_pct": p,
                "mean_P_A_pct": round(float(np.mean([v[0] for v in vals])), 2),
                "std_P_A_pct": round(float(np.std([v[0] for v in vals])), 2),
                "mean_P_A_cond_pct": round(float(np.mean([v[1] for v in vals])), 2),
                "mean_mass_AB_pct": round(float(np.mean([v[2] for v in vals])), 2),
                "mae_raw_pp": round(float(np.mean([abs(v[0] - p) for v in vals])), 2),
                "mae_cond_pp": round(float(np.mean([abs(v[1] - p) for v in vals])), 2),
            }
        res["per_pct"] = breakdown
    log(label, f"mass={res['mean_mass_AB_pct']}% | MAE_raw={res['mae_raw_pp']}pp | MAE_cond={res['mae_cond_pp']}pp | r_raw={res['r_raw']} | r_cond={res['r_cond']}")
    return res


@torch.no_grad()
def evaluate_3way_with_slot_bias(model, tok, bos, test_words_map, label):
    model.eval()
    words = list(test_words_map.keys())
    rng = random.Random(SEED + 999)
    triples = [(50, 30, 20), (60, 30, 10), (70, 20, 10), (40, 40, 20), (34, 33, 33)]
    errs_raw, errs_cond, masses = [], [], []
    signed_A, signed_B, signed_C = [], [], []
    abs_A, abs_B, abs_C = [], [], []
    for k in range(25):
        wA, wB, wC = rng.sample(words, 3)
        pA, pB, pC = triples[k % len(triples)]
        ids = bos + tok(make_prompt_3way(wA, wB, wC, pA, pB, pC), add_special_tokens=False)["input_ids"]
        x = torch.tensor([ids], dtype=torch.long, device="cuda:0")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=x, use_cache=False)
        probs = F.softmax(out.logits[0, -1, :].float(), dim=-1)
        pa = float(probs[test_words_map[wA]]) * 100.0
        pb = float(probs[test_words_map[wB]]) * 100.0
        pc = float(probs[test_words_map[wC]]) * 100.0
        m = pa + pb + pc
        masses.append(m)
        errs_raw.append((abs(pa - pA) + abs(pb - pB) + abs(pc - pC)) / 3.0)
        if m > 1e-6:
            ca, cb, cc = 100.0 * pa / m, 100.0 * pb / m, 100.0 * pc / m
        else:
            ca = cb = cc = 33.33
        errs_cond.append((abs(ca - pA) + abs(cb - pB) + abs(cc - pC)) / 3.0)
        signed_A.append(pa - pA)
        signed_B.append(pb - pB)
        signed_C.append(pc - pC)
        abs_A.append(abs(pa - pA))
        abs_B.append(abs(pb - pB))
        abs_C.append(abs(pc - pC))
        del x, out, probs

    res = {
        "n": 25,
        "mean_mass_ABC_pct": round(float(np.mean(masses)), 2),
        "mae_raw_pp": round(float(np.mean(errs_raw)), 2),
        "mae_cond_pp": round(float(np.mean(errs_cond)), 2),
        "slot_signed_bias_pp": {
            "slot_1_A": round(float(np.mean(signed_A)), 2),
            "slot_2_B": round(float(np.mean(signed_B)), 2),
            "slot_3_C": round(float(np.mean(signed_C)), 2),
        },
        "slot_mae_pp": {
            "slot_1_A": round(float(np.mean(abs_A)), 2),
            "slot_2_B": round(float(np.mean(abs_B)), 2),
            "slot_3_C": round(float(np.mean(abs_C)), 2),
        },
    }
    log(label, f"3-WAY: mass={res['mean_mass_ABC_pct']}% | MAE_raw={res['mae_raw_pp']}pp | MAE_cond={res['mae_cond_pp']}pp | signed_bias={res['slot_signed_bias_pp']}")
    return res


@torch.no_grad()
def evaluate_general_text_side_effects(model, tok, bos, texts, label):
    """Measure NLL, Perplexity, and mean next-token Shannon entropy on 100 normal texts."""
    model.eval()
    nlls, entropies = [], []
    for txt in texts:
        ids = bos + tok(txt, add_special_tokens=False, truncation=True, max_length=160)["input_ids"]
        if len(ids) < 6:
            continue
        x = torch.tensor([ids], dtype=torch.long, device="cuda:0")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=x, use_cache=False)
        logits = out.logits[0, :-1, :].float()
        targets = x[0, 1:]
        log_probs = F.log_softmax(logits, dim=-1)
        nll = F.nll_loss(log_probs, targets, reduction="mean").item()
        probs = log_probs.exp()
        ent = -(probs * log_probs).sum(dim=-1).mean().item()
        nlls.append(nll)
        entropies.append(ent)
        del x, out, logits, log_probs, probs

    mean_nll = float(np.mean(nlls))
    res = {
        "n_texts": len(nlls),
        "mean_nll": round(mean_nll, 4),
        "mean_ppl": round(math.exp(mean_nll), 3),
        "mean_token_entropy_nats": round(float(np.mean(entropies)), 4),
    }
    log(label, f"GENERAL TEXT (n={res['n_texts']}): NLL={res['mean_nll']} | PPL={res['mean_ppl']} | H={res['mean_token_entropy_nats']} nats")
    return res


@torch.no_grad()
def evaluate_live_generate_1000(model, tok, bos, wA, wB, pctA, idA, idB, label, n_draws=1000, batch_size=50):
    """Actual model.generate(do_sample=True, temperature=1.0, max_new_tokens=1) x 1,000 draws."""
    model.eval()
    ids = bos + tok(make_prompt(wA, wB, pctA), add_special_tokens=False)["input_ids"]
    x_single = torch.tensor([ids], dtype=torch.long, device="cuda:0")
    x_batch = x_single.expand(batch_size, -1).contiguous()
    attn_mask = torch.ones_like(x_batch)

    cnt_A = cnt_B = cnt_other = 0
    done = 0
    while done < n_draws:
        bs = min(batch_size, n_draws - done)
        xb = x_batch[:bs]
        am = attn_mask[:bs]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(
                input_ids=xb,
                attention_mask=am,
                max_new_tokens=1,
                do_sample=True,
                temperature=1.0,
                top_k=0,
                top_p=1.0,
                pad_token_id=tok.eos_token_id,
            )
        new_toks = gen[:, -1].tolist()
        for t in new_toks:
            if t == idA:
                cnt_A += 1
            elif t == idB:
                cnt_B += 1
            else:
                cnt_other += 1
        done += bs
        del gen

    res = {
        "prompt": f"{wA} {pctA}% / {wB} {100 - pctA}%",
        "n_draws": n_draws,
        "count_A": cnt_A,
        "count_B": cnt_B,
        "count_other": cnt_other,
        "pct_A": round(100.0 * cnt_A / n_draws, 2),
        "pct_B": round(100.0 * cnt_B / n_draws, 2),
        "pct_other": round(100.0 * cnt_other / n_draws, 2),
    }
    log(label, f"1000x GENERATE ({res['prompt']}): A={res['pct_A']}% ({cnt_A}) | B={res['pct_B']}% ({cnt_B}) | other={res['pct_other']}% ({cnt_other})")
    return res


def main():
    assert torch.cuda.is_available(), "Chybí GPU!"
    t_all = time.time()
    torch.manual_seed(SEED)

    tok = AutoTokenizer.from_pretrained(GEMMA_DIR, local_files_only=True)
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []

    single = {}
    for w in WORD_POOL:
        ids = tok.encode(" " + w, add_special_tokens=False)
        if len(ids) == 1:
            single[w] = ids[0]
    all_w = list(single.keys())
    train_words = all_w[:80]
    test_words = all_w[80:]
    test_map = {w: single[w] for w in test_words}
    log("INIT", f"Slova: train={len(train_words)}, unseen_test={len(test_words)}")

    # Load 100 general texts (20 per group from Experiment #3)
    general_texts = []
    by_grp = {}
    with open(PPL_DATA, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            g = r["zdroj"]
            by_grp.setdefault(g, []).append(r["text"])
    for g in sorted(by_grp.keys()):
        general_texts.extend(by_grp[g][:20])
    log("INIT", f"Načteno {len(general_texts)} běžných textů pro kontrolu vedlejších účinků")

    rng = random.Random(SEED)
    train_cases = []
    for _ in range(1200):
        wA, wB = rng.sample(train_words, 2)
        pctA = rng.choice(TRAIN_PCTS)
        train_cases.append((wA, wB, single[wA], single[wB], pctA))

    test_unseen_grid = []
    for i in range(120):
        wA, wB = rng.sample(test_words, 2)
        pctA = UNSEEN_GRID_PCTS[i % len(UNSEEN_GRID_PCTS)]
        test_unseen_grid.append((wA, wB, single[wA], single[wB], pctA))

    # 10 unseen pairs per each of the 10 extrapolation / off-grid percentages = 100 cases
    rng_ext = random.Random(SEED + 2026)
    test_extrap = []
    for pctA in EXTRAP_OFFGRID_PCTS:
        for _ in range(10):
            wA, wB = rng_ext.sample(test_words, 2)
            test_extrap.append((wA, wB, single[wA], single[wB], pctA))

    # Load model
    cfg = AutoConfig.from_pretrained(GEMMA_DIR, local_files_only=True)
    trida = AutoModelForImageTextToText if (hasattr(cfg, "vision_config") or hasattr(cfg, "text_config")) else AutoModelForCausalLM
    base = trida.from_pretrained(GEMMA_DIR, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="eager", local_files_only=True)

    # 1) BASELINE CONTROLS
    log("BASE", "Měřím baseline (neučená Gemma 4 E4B)...")
    base_grid = evaluate_2way(base, tok, bos, test_unseen_grid, "BASE_GRID")
    base_extrap = evaluate_2way(base, tok, bos, test_extrap, "BASE_EXTRAP", by_pct=True)
    base_3way = evaluate_3way_with_slot_bias(base, tok, bos, test_map, "BASE_3WAY")
    base_gen_ppl = evaluate_general_text_side_effects(base, tok, bos, general_texts, "BASE_PPL")
    base_1000_rs = evaluate_live_generate_1000(base, tok, bos, "river", "stone", 70, single["river"], single["stone"], "BASE_1000_RS")
    base_1000_oc = evaluate_live_generate_1000(base, tok, bos, "ocean", "chair", 37, single["ocean"], single["chair"], "BASE_1000_OC")

    # 2) KL-LoRA TRAINING (identical to s01)
    for p in base.parameters():
        p.requires_grad_(False)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()

    has_lm = any("language_model" in n for n, _ in base.named_modules())
    pref = r".*language_model.*" if has_lm else r".*layers.*"
    target_mods = pref + r"\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32.0, lora_dropout=0.05, task_type="CAUSAL_LM", target_modules=target_mods))

    seq = []
    for ep in range(2):
        c = list(train_cases)
        random.Random(SEED + ep).shuffle(c)
        seq.extend(c)
    total_steps = math.ceil(len(seq) / GRAD_ACCUM)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.0)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=15, num_training_steps=total_steps)

    log("TRAIN", f"KL-LoRA START: {len(seq)} příkladů -> {total_steps} kroků")
    t0 = time.time()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    step = 0
    acc_kl = 0.0
    acc_n = 0

    for idx, (wA, wB, idA, idB, pctA) in enumerate(seq, 1):
        pA = pctA / 100.0
        pB = 1.0 - pA
        ids = bos + tok(make_prompt(wA, wB, pctA), add_special_tokens=False)["input_ids"]
        x = torch.tensor([ids], dtype=torch.long, device="cuda:0")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=x, use_cache=False)
        log_probs = F.log_softmax(out.logits[0, -1, :].float(), dim=-1)
        ce = -(pA * log_probs[idA] + pB * log_probs[idB])
        h_target = -(pA * math.log(max(pA, 1e-12)) + pB * math.log(max(pB, 1e-12)))
        kl = ce - h_target
        (kl / GRAD_ACCUM).backward()
        acc_kl += float(kl.item())
        acc_n += 1
        del x, out, log_probs, ce, kl

        if idx % GRAD_ACCUM == 0 or idx == len(seq):
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0 or step == total_steps:
                log("TRAIN", f"krok {step}/{total_steps} | mean KL={acc_kl/max(acc_n,1):.4f} | {(time.time()-t0)/60:.1f} min")
                acc_kl = 0.0
                acc_n = 0

    train_min = round((time.time() - t0) / 60.0, 2)
    model.gradient_checkpointing_disable()
    model.eval()

    # Save LoRA adapter for future experiments (e.g. combined set + report!)
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ADAPTER_DIR))
    log("SAVE", f"Adaptér uložen do {ADAPTER_DIR}")

    # 3) FINE-TUNED CONTROLS
    log("EVAL", "Měřím všechny kontroly PO KL-LoRA...")
    ft_grid = evaluate_2way(model, tok, bos, test_unseen_grid, "FT_GRID")
    ft_extrap = evaluate_2way(model, tok, bos, test_extrap, "FT_EXTRAP", by_pct=True)
    ft_3way = evaluate_3way_with_slot_bias(model, tok, bos, test_map, "FT_3WAY")
    ft_gen_ppl = evaluate_general_text_side_effects(model, tok, bos, general_texts, "FT_PPL")
    ft_1000_rs = evaluate_live_generate_1000(model, tok, bos, "river", "stone", 70, single["river"], single["stone"], "FT_1000_RS")
    ft_1000_oc = evaluate_live_generate_1000(model, tok, bos, "ocean", "chair", 37, single["ocean"], single["chair"], "FT_1000_OC")

    vys = {
        "train_min": train_min,
        "total_min": round((time.time() - t_all) / 60.0, 2),
        "baseline": {
            "unseen_grid_20_40_60_80": base_grid,
            "extrapolation_offgrid": base_extrap,
            "zeroshot_3way": base_3way,
            "general_text_side_effects": base_gen_ppl,
            "live_1000_river_70_stone_30": base_1000_rs,
            "live_1000_ocean_37_chair_63": base_1000_oc,
        },
        "finetuned_kl_lora": {
            "unseen_grid_20_40_60_80": ft_grid,
            "extrapolation_offgrid": ft_extrap,
            "zeroshot_3way": ft_3way,
            "general_text_side_effects": ft_gen_ppl,
            "live_1000_river_70_stone_30": ft_1000_rs,
            "live_1000_ocean_37_chair_63": ft_1000_oc,
        },
    }
    with open(RES_FILE, "w", encoding="utf-8") as f:
        json.dump(vys, f, ensure_ascii=False, indent=2)
    log("HOTOVO", f"Celkem {vys['total_min']} min | uloženo do {RES_FILE}")


if __name__ == "__main__":
    main()
