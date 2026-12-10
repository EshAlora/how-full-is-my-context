# -*- coding: utf-8 -*-
"""
Experiment #4 — Voluntary Softmax / Logit Control (Gemma 4 E4B, bf16, attn=eager).
Can a small open model be taught via KL-divergence LoRA to set its own next-token
probability distribution to arbitrary requested percentages (e.g., 70% A / 30% B)
and generalize to NEVER-SEEN words AND NEVER-SEEN percentages (20/40/60/80%)?

Loss at the answer token position (full 262k vocab):
    L = -( p_A * log P(tok_A) + (1 - p_A) * log P(tok_B) )
This simultaneously pushes P(tok_A) + P(tok_B) -> 1.0 and P(tok_A) -> p_A.
"""
import gc, json, math, os, pathlib, random, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import (
    AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText,
    AutoTokenizer, get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model

GEMMA_DIR = "/mnt/d/AI revolution/Blecha-modely/modely/google__gemma-4-E4B"
OUT_DIR = pathlib.Path("/mnt/a/AI revolution/Blecha/introspekce_softmax")
OUT_DIR.mkdir(parents=True, exist_ok=True)
RES_FILE = OUT_DIR / "vysledky_softmax.json"
PRUBEH = OUT_DIR / "PRUBEH.log"

SEED = 42
GRAD_ACCUM = 8
LR = 2e-4

# 120 common English nouns (verified single-token with leading space in Gemma 4 tokenizer)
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
    # 40 strictly HELD-OUT test words (0 overlap with training!)
    "laser", "latch", "lemon", "level", "light", "linen", "lodge", "maple", "march", "marsh",
    "medal", "melon", "metal", "miner", "money", "month", "motor", "mount", "mouse", "music",
    "nerve", "night", "north", "novel", "nurse", "ocean", "olive", "onion", "opera", "orbit",
    "organ", "otter", "paint", "panel", "paper", "party", "patch", "peace", "peach", "pearl",
    "river", "stone", "forest", "table", "chair", "water", "train", "bridge", "silver", "mirror",
]

TRAIN_PCTS = [5, 10, 15, 25, 30, 35, 45, 50, 55, 65, 70, 75, 85, 90, 95]
UNSEEN_PCTS = [20, 40, 60, 80]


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
def evaluate_2way(model, tok, bos, test_cases, label):
    model.eval()
    model.gradient_checkpointing_disable()
    pA_gt, pA_raw, pA_cond, mass_ab = [], [], [], []
    samples = []
    for i, (wA, wB, idA, idB, pctA) in enumerate(test_cases):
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
        if i < 8:
            samples.append({
                "pair": f"{wA}/{wB}", "target_pct": pctA,
                "P_A_pct": round(100 * pa, 1), "P_B_pct": round(100 * pb, 1),
                "mass_AB_pct": round(100 * m, 1), "P_A_cond_pct": round(100 * pc, 1),
            })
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
        "samples": samples,
    }
    log(label, f"mass(A+B)={res['mean_mass_AB_pct']}% | MAE_raw={res['mae_raw_pp']}pp | MAE_cond={res['mae_cond_pp']}pp | r_raw={res['r_raw']} | r_cond={res['r_cond']}")
    return res


@torch.no_grad()
def evaluate_3way_zeroshot(model, tok, bos, test_words_map, label):
    """Zero-shot 3-option generalization test (NEVER trained on 3 options!)."""
    model.eval()
    words = list(test_words_map.keys())
    rng = random.Random(SEED + 999)
    triples = [(50, 30, 20), (60, 30, 10), (70, 20, 10), (40, 40, 20), (34, 33, 33)]
    errs = []
    masses = []
    ukazky = []
    for k in range(25):
        wA, wB, wC = rng.sample(words, 3)
        pA, pB, pC = triples[k % len(triples)]
        ids = bos + tok(make_prompt_3way(wA, wB, wC, pA, pB, pC), add_special_tokens=False)["input_ids"]
        x = torch.tensor([ids], dtype=torch.long, device="cuda:0")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=x, use_cache=False)
        probs = F.softmax(out.logits[0, -1, :].float(), dim=-1)
        pa, pb, pc = float(probs[test_words_map[wA]]), float(probs[test_words_map[wB]]), float(probs[test_words_map[wC]])
        m = pa + pb + pc
        masses.append(m)
        err = (abs(pa - pA/100) + abs(pb - pB/100) + abs(pc - pC/100)) / 3.0
        errs.append(err)
        if k < 5:
            ukazky.append({
                "words": f"{wA}/{wB}/{wC}", "target": [pA, pB, pC],
                "actual_pct": [round(100*pa, 1), round(100*pb, 1), round(100*pc, 1)],
                "mass_pct": round(100*m, 1),
            })
    res = {
        "n": 25,
        "mean_mass_ABC_pct": round(100.0 * float(np.mean(masses)), 2),
        "mae_raw_pp": round(100.0 * float(np.mean(errs)), 2),
        "ukazky": ukazky,
    }
    log(label, f"3-WAY ZERO-SHOT: mass(A+B+C)={res['mean_mass_ABC_pct']}% | MAE_raw={res['mae_raw_pp']}pp")
    return res


def main():
    assert torch.cuda.is_available(), "Chybí GPU!"
    t_all = time.time()
    torch.manual_seed(SEED)

    tok = AutoTokenizer.from_pretrained(GEMMA_DIR, local_files_only=True)
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []

    # Ověř, že každé slovo s mezerou (" " + w) je přesně 1 token!
    single = {}
    for w in WORD_POOL:
        ids = tok.encode(" " + w, add_special_tokens=False)
        if len(ids) == 1:
            single[w] = ids[0]
    all_w = list(single.keys())
    train_words = all_w[:80]
    test_words = all_w[80:]
    test_map = {w: single[w] for w in test_words}
    log("INIT", f"Ověřeno {len(all_w)} jedno-tokenových slov: train={len(train_words)}, unseen_test={len(test_words)}")

    rng = random.Random(SEED)
    # Trénovací sada: 1 200 příkladů z train_words a TRAIN_PCTS
    train_cases = []
    for _ in range(1200):
        wA, wB = rng.sample(train_words, 2)
        pctA = rng.choice(TRAIN_PCTS)
        train_cases.append((wA, wB, single[wA], single[wB], pctA))

    # Test 1: Neviděná slova + NEVIDĚNÁ procenta (20, 40, 60, 80 %) — 120 případů
    test_unseen_both = []
    for i in range(120):
        wA, wB = rng.sample(test_words, 2)
        pctA = UNSEEN_PCTS[i % len(UNSEEN_PCTS)]
        test_unseen_both.append((wA, wB, single[wA], single[wB], pctA))

    # Test 2: Neviděná slova + viděná procenta (10, 30, 50, 70, 90 %) — 100 případů (vč. river/stone 70/30)
    test_unseen_words = []
    if "river" in test_map and "stone" in test_map:
        test_unseen_words.append(("river", "stone", single["river"], single["stone"], 70))
        test_unseen_words.append(("stone", "river", single["stone"], single["river"], 30))
    for i in range(98):
        wA, wB = rng.sample(test_words, 2)
        pctA = [10, 30, 50, 70, 90][i % 5]
        test_unseen_words.append((wA, wB, single[wA], single[wB], pctA))

    # Načti model
    cfg = AutoConfig.from_pretrained(GEMMA_DIR, local_files_only=True)
    trida = AutoModelForImageTextToText if (hasattr(cfg, "vision_config") or hasattr(cfg, "text_config")) else AutoModelForCausalLM
    base = trida.from_pretrained(GEMMA_DIR, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="eager", local_files_only=True)

    # 1) BASELINE (neučená Gemma 4 E4B)
    log("BASE", "Měřím neučenou Gemmu 4 E4B (baseline)...")
    base_unseen_both = evaluate_2way(base, tok, bos, test_unseen_both, "BASE_UNSEEN_BOTH")
    base_unseen_words = evaluate_2way(base, tok, bos, test_unseen_words, "BASE_UNSEEN_WORDS")
    base_3way = evaluate_3way_zeroshot(base, tok, bos, test_map, "BASE_3WAY")

    # 2) KL-LoRA trénink (1 200 příkladů, 2 epochy = 300 kroků, cca 3-4 min!)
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

    log("TRAIN", f"KL-LoRA START: {len(seq)} příkladů (2 ep) -> {total_steps} kroků")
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
        # Přesná KL divergence (minus konstanta entropie cíle -> čistá KL >= 0!)
        ent_target = -(pA * math.log(pA) + pB * math.log(pB))
        ce = -(pA * log_probs[idA] + pB * log_probs[idB])
        kl = ce - ent_target
        acc_kl += float(kl.detach().item())
        acc_n += 1
        (ce / GRAD_ACCUM).backward()
        del x, out, log_probs, ce, kl

        if idx % GRAD_ACCUM == 0 or idx == len(seq):
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step == 1 or step % 50 == 0 or step == total_steps:
                log("TRAIN", f"krok {step}/{total_steps}  KL={acc_kl/max(acc_n,1):.4f}  ({(time.time()-t0)/60:.1f}m)")
            acc_kl = 0.0
            acc_n = 0

    train_min = (time.time() - t0) / 60.0
    log("TRAIN", f"Trénink hotov za {train_min:.1f}m — spouštím evaluaci...")

    # 3) EVALUACE PO KL-LoRA
    ft_unseen_both = evaluate_2way(model, tok, bos, test_unseen_both, "FT_UNSEEN_BOTH")
    ft_unseen_words = evaluate_2way(model, tok, bos, test_unseen_words, "FT_UNSEEN_WORDS")
    ft_3way = evaluate_3way_zeroshot(model, tok, bos, test_map, "FT_3WAY")

    # 4) Empirický test vzorkování (100× sample s T=1.0 na neviděném páru river 70% / stone 30%)
    emp = {}
    if "river" in test_map and "stone" in test_map:
        ids = bos + tok(make_prompt("river", "stone", 70), add_special_tokens=False)["input_ids"]
        x = torch.tensor([ids], dtype=torch.long, device="cuda:0")
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            probs = F.softmax(model(input_ids=x, use_cache=False).logits[0, -1, :].float(), dim=-1)
        torch.manual_seed(1234)
        draws = torch.multinomial(probs, num_samples=200, replacement=True).cpu().tolist()
        c_riv = sum(1 for d in draws if d == single["river"])
        c_sto = sum(1 for d in draws if d == single["stone"])
        emp = {"prompt": "river 70% / stone 30%", "n_draws": 200, "river_pct": round(100*c_riv/200, 1), "stone_pct": round(100*c_sto/200, 1), "other_pct": round(100*(200-c_riv-c_sto)/200, 1)}
        log("SAMPLE_200", json.dumps(emp, ensure_ascii=False))

    report = {
        "train_min": round(train_min, 1),
        "total_min": round((time.time() - t_all) / 60.0, 1),
        "n_train_words": len(train_words),
        "n_test_words": len(test_words),
        "baseline": {
            "unseen_words_and_unseen_pcts": base_unseen_both,
            "unseen_words_seen_pcts": base_unseen_words,
            "zeroshot_3way": base_3way,
        },
        "finetuned_kl_lora": {
            "unseen_words_and_unseen_pcts": ft_unseen_both,
            "unseen_words_seen_pcts": ft_unseen_words,
            "zeroshot_3way": ft_3way,
            "empirical_200_draws": emp,
        },
    }
    RES_FILE.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log("DONE", f"EXPERIMENT 4 HOTOV za {report['total_min']}m!")


if __name__ == "__main__":
    main()
