"""Evaluate a trained model (QLoRA adapter or cross-encoder) on the ESCI test
set and write a detailed per-class report + confusion matrix.

Usage:
    python -m src.evaluate --model_type qlora \
        --model_path results/qlora/adapter --base_model Qwen/Qwen2.5-1.5B
    python -m src.evaluate --model_type cross_encoder \
        --model_path results/cross_encoder/model
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .data import load_esci
from .metrics import full_report, save_confusion_matrix
from .utils import get_dtypes, set_seed


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate an ESCI classifier")
    p.add_argument("--model_type", choices=["qlora", "cross_encoder"], required=True)
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--base_model", type=str, default=None,
                   help="Base model name (required for qlora adapters)")
    p.add_argument("--data_dir", type=str, default="data/raw")
    p.add_argument("--locale", type=str, default="us")
    p.add_argument("--version", type=str, default="small")
    p.add_argument("--max_test", type=int, default=5000)
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--out_dir", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_model_and_tokenizer(args):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if args.model_type == "cross_encoder":
        tok = AutoTokenizer.from_pretrained(args.model_path)
        model = AutoModelForSequenceClassification.from_pretrained(args.model_path)
        model.eval()
        return model, tok

    # qlora: load 4-bit base + attach adapter
    import json

    from peft import PeftModel
    from transformers import BitsAndBytesConfig

    # The adapter records which base model it was trained on. Read it so the
    # base and adapter can never mismatch (this is the #1 cause of
    # "size mismatch in state_dict" errors).
    cfg_path = os.path.join(args.model_path, "adapter_config.json")
    adapter_base = None
    if os.path.exists(cfg_path):
        adapter_base = json.load(open(cfg_path)).get("base_model_name_or_path")
    base_model = args.base_model or adapter_base
    if not base_model:
        raise ValueError("Could not determine base model; pass --base_model")
    if args.base_model and adapter_base and args.base_model != adapter_base:
        print(
            f"[warn] --base_model ({args.base_model}) differs from the model this "
            f"adapter was trained on ({adapter_base}). Using {adapter_base}."
        )
        base_model = adapter_base
    print(f"[info] loading base model: {base_model}")

    compute_dtype, _, _ = get_dtypes()
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    tok = AutoTokenizer.from_pretrained(args.model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForSequenceClassification.from_pretrained(
        base_model, num_labels=4, quantization_config=bnb, device_map="auto"
    )
    base.config.pad_token_id = tok.pad_token_id
    model = PeftModel.from_pretrained(base, args.model_path)
    model.eval()
    return model, tok


def main():
    args = parse_args()
    set_seed(args.seed)
    import torch

    out_dir = args.out_dir or os.path.dirname(args.model_path.rstrip("/"))
    os.makedirs(out_dir, exist_ok=True)

    _, test_df = load_esci(
        data_dir=args.data_dir, locale=args.locale, version=args.version,
        max_test=args.max_test, seed=args.seed,
    )
    model, tok = load_model_and_tokenizer(args)
    device = next(model.parameters()).device

    all_preds, all_labels = [], []
    bs = args.batch_size
    for i in range(0, len(test_df), bs):
        chunk = test_df.iloc[i:i + bs]
        enc = tok(
            list(chunk["query"]), list(chunk["product_text"]),
            truncation=True, max_length=args.max_len, padding=True,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            logits = model(**enc).logits
        all_preds.extend(logits.argmax(-1).cpu().numpy().tolist())
        all_labels.extend(chunk["label"].tolist())
        if (i // bs) % 20 == 0:
            print(f"  evaluated {min(i + bs, len(test_df))}/{len(test_df)}")

    report = full_report(np.array(all_labels), np.array(all_preds))
    print(json.dumps({k: report[k] for k in ("accuracy", "macro_f1", "weighted_f1")}, indent=2))

    with open(os.path.join(out_dir, "eval_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    save_confusion_matrix(
        np.array(all_labels), np.array(all_preds),
        os.path.join(out_dir, "confusion_matrix.png"),
    )
    print(f"[info] wrote report + confusion matrix to {out_dir}")


if __name__ == "__main__":
    main()
