"""Fine-tune a decoder LLM as a 4-way ESCI relevance classifier using QLoRA.

QLoRA = 4-bit NF4 quantized frozen base model + trainable low-rank LoRA adapters.
This lets a 1-3B parameter LLM be fine-tuned on a single free-tier GPU (T4/L4).

We attach a sequence-classification head (AutoModelForSequenceClassification)
rather than doing generative SFT, so the result is directly comparable to the
cross-encoder baseline on the same metrics (macro-F1 / accuracy).

Usage:
    python -m src.train_qlora --config configs/qlora_config.yaml
    python -m src.train_qlora --model_name Qwen/Qwen2.5-1.5B --max_train 20000
"""
from __future__ import annotations

import argparse
import json
import os

import yaml
from datasets import Dataset

from .data import ID2LABEL, LABEL2ID, LABEL_NAMES, class_distribution, load_esci
from .metrics import compute_metrics
from .utils import get_dtypes, set_seed
from .weighted_trainer import WeightedTrainer, compute_class_weights


def parse_args():
    p = argparse.ArgumentParser(description="QLoRA ESCI relevance classifier")
    p.add_argument("--config", type=str, default=None, help="YAML config path")
    p.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--data_dir", type=str, default="data/raw")
    p.add_argument("--locale", type=str, default="us")
    p.add_argument("--version", type=str, default="small", choices=["small", "large"])
    p.add_argument("--output_dir", type=str, default="results/qlora")
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--max_train", type=int, default=None)
    p.add_argument("--max_test", type=int, default=5000)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--class_weights", type=int, default=1,
                   help="1 = use balanced class-weighted loss (recommended)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.config and os.path.exists(args.config):
        with open(args.config) as f:
            cfg = yaml.safe_load(f) or {}
        # CLI defaults are overridden by config file values.
        for k, v in cfg.items():
            if hasattr(args, k):
                setattr(args, k, v)
    return args


def main():
    args = parse_args()
    set_seed(args.seed)

    # Heavy imports kept inside main so `--help` works without a GPU stack.
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    compute_dtype, use_bf16, use_fp16 = get_dtypes()
    print(f"[info] compute_dtype={compute_dtype} bf16={use_bf16} fp16={use_fp16}")

    # ---- data ----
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

    # ---- tokenizer ----
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    def tokenize(batch):
        # text_pair lets the model see query and product as two segments.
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

    # ---- 4-bit quantized base model + classification head ----
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABEL2ID),
        id2label={i: LABEL_NAMES[i] for i in LABEL_NAMES},
        label2id={LABEL_NAMES[i]: i for i in LABEL_NAMES},
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False

    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True
    )

    lora_config = LoraConfig(
        task_type="SEQ_CLS",
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        modules_to_save=["score"],  # train the new classification head too
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        optim="paged_adamw_8bit",
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        report_to="none",
        label_names=["labels"],  # required for correct eval with PEFT models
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
    print("[result] QLoRA:", metrics)

    os.makedirs(args.output_dir, exist_ok=True)
    trainer.save_model(os.path.join(args.output_dir, "adapter"))
    tokenizer.save_pretrained(os.path.join(args.output_dir, "adapter"))
    with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
        json.dump({"model": args.model_name, **metrics}, f, indent=2)
    print(f"[info] saved adapter + metrics to {args.output_dir}")


if __name__ == "__main__":
    main()

