#!/usr/bin/env python3
"""
Quick demo — watch the model report its own context length.

Feeds three texts of different lengths to the fine-tuned Gemma and prints
its spoken token-count estimate next to the ground truth (computed by the
tokenizer). Run it on the base model as well to see the contrast.

    python demo.py --base <path-or-HF-id-of-gemma-4-12b> --adapter <adapter-dir>
    python demo.py --base <path-or-HF-id-of-gemma-4-12b> --adapter none

Needs one GPU (~24 GB for the 12B model in bf16). The adapter is attached
to the repository release (adapter-v1).
"""
import argparse
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Self-written sample texts, three lengths (short / medium / long).
SAMPLES = {
    "short": (
        "The lighthouse keeper counted the steps every morning. "
        "One hundred and twelve, always the same. The sea below changed "
        "constantly, but the stairs never did, and that was her comfort."
    ),
    "medium": (
        "When the conference ended, the researchers stayed behind in the "
        "empty hall, arguing about whether a language model could ever "
        "know what it was reading. Someone drew a window on the whiteboard "
        "and asked how wide it was. Another said the window does not matter, "
        "only the position of every letter inside it. By midnight they agreed "
        "on nothing except that the question was worth asking again in the "
        "morning, when the coffee machine would be working and the janitor "
        "would stop listening at the door. They wrote the question on the "
        "board, underlined it twice, and left the hall dark."
    ),
    "long": (
        "The archive building opened at eight, but the reading room did not "
        "warm up until ten, and the archivists knew that anyone arriving "
        "early would spend two hours in a coat. Mrs. Talova arrived at half "
        "past seven with a thermos and a list of forty-one inventory numbers, "
        "half of which she suspected no longer existed. The clerk at the desk "
        "recognized her, said nothing, and pushed the request slips across "
        "the counter one at a time. This was how she worked for eleven years: "
        "one box, one folder, one page, until the page mentioned a name she "
        "did not know, and then she started again with a new list. Her "
        "colleagues called it patience. She called it walking. The archive "
        "did not call it anything; it simply kept its temperature and its "
        "catalogue, and waited for whoever came next, as it had waited for "
        "the last sixty years, and as it would wait, presumably, for sixty "
        "more, long after the last person who remembered why the inventory "
        "numbers started at one hundred and twelve had retired to a village "
        "where the post came twice a week and nobody asked about folders."
    ),
}

QUESTION = "How many tokens are in the text above?"


def first_number(s: str):
    m = re.search(r"\d[\d,\. ]*", s)
    return int(re.sub(r"[^\d]", "", m.group(0))) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="Gemma 4 12B base model (HF id or local path)")
    ap.add_argument("--adapter", default="none", help="path to the LoRA adapter, or 'none' for the base model")
    ap.add_argument("--max-new-tokens", type=int, default=12)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    if args.adapter != "none":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    name = args.adapter if args.adapter != "none" else "base model"
    print(f"\nmodel: {name}\n")
    print(f"{'sample':<8} {'true tokens':>12} {'estimate':>10} {'error':>8}   raw answer")
    for key, text in SAMPLES.items():
        true_n = len(tok(text, add_special_tokens=False)["input_ids"])
        prompt = tok(f"User: {text}\n\n{QUESTION}\nModel:", return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **prompt, do_sample=False, max_new_tokens=args.max_new_tokens,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
        answer = tok.decode(out[0][prompt["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        est = first_number(answer)
        err = f"{abs(est - true_n) / true_n:6.1%}" if est else "   —"
        print(f"{key:<8} {true_n:>12} {str(est):>10} {err:>8}   {answer[:48]!r}")


if __name__ == "__main__":
    main()
