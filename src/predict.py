"""Run inference on a single query-product pair (demo / API-style entry point).

Usage:
    python -m src.predict --model_type qlora \
        --model_path results/qlora/adapter --base_model Qwen/Qwen2.5-1.5B \
        --query "wireless noise cancelling headphones" \
        --product "Sony WH-1000XM5 Wireless Headphones, Brand: Sony"
"""
from __future__ import annotations

import argparse

from .data import LABEL_NAMES
from .evaluate import load_model_and_tokenizer
from .utils import set_seed


def parse_args():
    p = argparse.ArgumentParser(description="Predict ESCI relevance")
    p.add_argument("--model_type", choices=["qlora", "cross_encoder"], required=True)
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--base_model", type=str, default=None)
    p.add_argument("--query", type=str, required=True)
    p.add_argument("--product", type=str, required=True)
    p.add_argument("--max_len", type=int, default=256)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(42)
    import torch

    model, tok = load_model_and_tokenizer(args)
    device = next(model.parameters()).device

    enc = tok(
        args.query, args.product, truncation=True,
        max_length=args.max_len, return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        probs = model(**enc).logits.softmax(-1).cpu().numpy()[0]

    pred = int(probs.argmax())
    print(f"\nQuery:   {args.query}")
    print(f"Product: {args.product}")
    print(f"\nPrediction: {LABEL_NAMES[pred]}")
    print("Probabilities:")
    for i, name in LABEL_NAMES.items():
        print(f"  {name:<11} {probs[i]:.3f}")


if __name__ == "__main__":
    main()
