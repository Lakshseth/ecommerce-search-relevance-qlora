"""Cross-encoder baseline: full fine-tune of an encoder model (DeBERTa-v3 /
BERT) as a 4-way ESCI relevance classifier.

This is the honest baseline the QLoRA model is compared against. Cross-encoders
are the standard, strong approach for relevance re-ranking, so beating (or
matching) this is what makes the QLoRA result meaningful.

Usage:
    python -m src.train_cross_encoder --config configs/cross_encoder_config.yaml
    python -m src.train_cross_encoder --model_name bert-base-uncased
"""
from __future__ import annotations

import argparse
import json
import os

import yaml
from datasets import Dataset

from .data import LABEL2ID, LABEL_NAMES, class_distribution, load_esci
from .metrics import compute_metrics
from .utils import get_dtypes, set_seed
from .weighted_trainer import WeightedTrainer, compute_class_weights


def parse_args():
    p = argparse.ArgumentParser(description="Cross-encoder ESCI baseline")
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--model_name", type=str, default="microsoft/deberta-v3-base")
    p.add_argument("--data_dir", type=str, default="data/raw")
    p.add_argument("--locale", type=str, default="us")
    p.add_argument("--version", type=str, default="small", choices=["small", "large"])
    p.add_argument("--output_dir", type=str, default="results/cross_encoder")
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--max_train", type=int, default=None)
    p.add_argument("--max_test", type=int, default=5000)
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--class_weights", type=int, default=1,
                   help="1 = use balanced class-weighted loss (recommended)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.config and os.path.exists(args.config):
        with open(args.config) as f:
            cfg = yaml.safe_load(f) or {}
        for k, v in cfg.items():
            if hasattr(args, k):
                setattr(args, k, v)
    return args


def main():
    args = parse_args()
    set_seed(args.seed)

    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    _, use_bf16, use_fp16 = get_dtypes()

    train_df, test_df = load_esci(
        data_dir=args.data_dir,
        locale=args.locale,
        version=args.version,
        max_train=args.max_train,
        max_test=args.max_test,
        seed=args.seed,
    )
    print(f"[info] train={len(train_df)} test={len(test_df)}")
    print("[info] train class distribution:\n", class_distribution(train_df))

    train_ds = Dataset.from_pandas(train_df, preserve_index=False)
    test_ds = Dataset.from_pandas(test_df, preserve_index=False)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def tokenize(batch):
        return tokenizer(
            batch["query"],
            batch["product_text"],
            truncation=True,
            max_length=args.max_len,
        )

    drop_cols = ["query", "product_text", "label_str"]
    train_ds = train_ds.map(tokenize, batched=True, remove_columns=drop_cols)
    test_ds = test_ds.map(tokenize, batched=True, remove_columns=drop_cols)
    train_ds = train_ds.rename_column("label", "labels")
    test_ds = test_ds.rename_column("label", "labels")

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABEL2ID),
        id2label={i: LABEL_NAMES[i] for i in LABEL_NAMES},
        label2id={LABEL_NAMES[i]: i for i in LABEL_NAMES},
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=0.06,
        lr_scheduler_type="linear",
        weight_decay=0.01,
        bf16=use_bf16,
        fp16=use_fp16,
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        report_to="none",
        seed=args.seed,
    )

    class_weights = None
    if args.class_weights:
        class_weights = compute_class_weights(train_df["label"].values)
        print(f"[info] class weights: {class_weights.tolist()}")

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        class_weights=class_weights,
    )

    trainer.train()
    metrics = trainer.evaluate()
    print("[result] cross-encoder:", metrics)

    os.makedirs(args.output_dir, exist_ok=True)
    trainer.save_model(os.path.join(args.output_dir, "model"))
    tokenizer.save_pretrained(os.path.join(args.output_dir, "model"))
    with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
        json.dump({"model": args.model_name, **metrics}, f, indent=2)
    print(f"[info] saved model + metrics to {args.output_dir}")


if __name__ == "__main__":
    main()

