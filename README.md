# E-Commerce Search Relevance with QLoRA

Fine-tuning a quantized large language model to judge how relevant a product is
to a shopping query — the core ranking signal behind e-commerce search.

This project frames **query–product relevance** as a 4-way classification task
on Amazon's [ESCI Shopping Queries Dataset](https://github.com/amazon-science/esci-data)
and answers a concrete engineering question:

> *Can a parameter-efficient, 4-bit **QLoRA**-tuned decoder LLM match or beat a
> conventional **cross-encoder** on relevance classification — at a fraction of
> the trainable parameters?*

Every query–product pair is labelled as one of:

| Label | Meaning | |
|-------|---------|---|
| **E** — Exact | Product fully matches the query | `0` |
| **S** — Substitute | Reasonable alternative | `1` |
| **C** — Complement | Used together with the searched item | `2` |
| **I** — Irrelevant | Does not match | `3` |

---

## Why this design

- **Two models, one task, same metrics.** A cross-encoder (DeBERTa-v3) is the
  standard strong baseline for relevance re-ranking. QLoRA is the modern
  efficient-fine-tuning method. Putting them head-to-head on identical splits is
  what makes the result interesting — not the technique name on its own.
- **QLoRA** = a 4-bit NF4-quantized frozen base model + small trainable LoRA
  adapters. A 1.5B-parameter LLM fine-tunes on a single **free-tier T4 GPU**,
  updating well under 1% of parameters.
- **Macro-F1 is the headline metric.** ESCI is heavily imbalanced toward
  *Exact*, so accuracy alone is misleading.

---

## Results

> Fill these in after running. Numbers below are illustrative placeholders on the
> `small` US split (~20k train) — replace with your own runs.

| Model | Trainable params | Accuracy | Macro-F1 | Weighted-F1 |
|-------|-----------------:|---------:|---------:|------------:|
| DeBERTa-v3-base (cross-encoder) | ~184M (full) | _0.XX_ | _0.XX_ | _0.XX_ |
| Qwen2.5-1.5B + QLoRA | ~4M (LoRA, 4-bit base) | _0.XX_ | _0.XX_ | _0.XX_ |

Confusion matrix and per-class report are written to `results/<model>/`.

![confusion matrix](assets/confusion_matrix_example.png)

---

## Quickstart

### Option A — Google Colab (recommended, free GPU)
Open [`notebooks/colab_quickstart.ipynb`](notebooks/colab_quickstart.ipynb) in
Colab, set runtime to **GPU**, and run all cells.

### Option B — Local / Kaggle

```bash
# 1. install
pip install -r requirements.txt

# 2. download the ESCI dataset (~hundreds of MB)
python scripts/download_data.py

# 3. train the cross-encoder baseline
python -m src.train_cross_encoder --config configs/cross_encoder_config.yaml

# 4. train the QLoRA LLM classifier
python -m src.train_qlora --config configs/qlora_config.yaml

# 5. detailed evaluation + confusion matrix
python -m src.evaluate --model_type qlora \
    --model_path results/qlora/adapter --base_model Qwen/Qwen2.5-1.5B

# 6. single-pair inference
python -m src.predict --model_type qlora \
    --model_path results/qlora/adapter --base_model Qwen/Qwen2.5-1.5B \
    --query "wireless noise cancelling headphones" \
    --product "Sony WH-1000XM5 Wireless Headphones, Brand: Sony"
```

---

## How it works

```
query + product fields
        │
        ▼
 ┌─────────────────────┐        ┌──────────────────────────────┐
 │  Cross-encoder      │        │  QLoRA LLM classifier        │
 │  DeBERTa-v3-base    │  vs.   │  Qwen2.5-1.5B (4-bit NF4)    │
 │  full fine-tune     │        │  + LoRA adapters + SEQ_CLS   │
 └─────────────────────┘        └──────────────────────────────┘
        │                                   │
        └──────────────┬────────────────────┘
                       ▼
        accuracy · macro-F1 · weighted-F1 · confusion matrix
```

Key implementation details:
- **4-bit quantization** via `bitsandbytes` (NF4 + double quant).
- **LoRA** on all attention + MLP projections (`q,k,v,o,gate,up,down`), with the
  new classification head (`score`) also trained.
- **Hardware-aware dtype**: bf16 on Ampere+, fp16 on T4/V100, set automatically.
- `paged_adamw_8bit` optimizer + gradient checkpointing to fit in low VRAM.
- Best checkpoint selected by **macro-F1** on the held-out test split.

---

## Project structure

```
ecommerce-search-relevance-qlora/
├── README.md
├── requirements.txt
├── configs/
│   ├── qlora_config.yaml
│   └── cross_encoder_config.yaml
├── scripts/
│   └── download_data.py          # fetch the ESCI parquet files
├── src/
│   ├── data.py                   # ESCI loading, join, label mapping
│   ├── metrics.py                # accuracy / macro-F1 / report / confusion matrix
│   ├── utils.py                  # seeding, dtype detection
│   ├── train_qlora.py            # QLoRA LLM classifier
│   ├── train_cross_encoder.py    # cross-encoder baseline
│   ├── evaluate.py               # full evaluation report
│   └── predict.py                # single query-product inference
└── notebooks/
    └── colab_quickstart.ipynb
```

---

## Configuration

Both trainers read a YAML config (overridable on the CLI). Common knobs:

| Field | Default | Notes |
|-------|---------|-------|
| `model_name` | `Qwen/Qwen2.5-1.5B` | swap for Llama-3.2-1B (needs HF access token) |
| `version` | `small` | `large` = full ESCI task-2 split, much bigger |
| `max_train` | `40000` | set `null` for the full split |
| `lora_r` / `lora_alpha` | `16` / `32` | LoRA capacity |
| `max_len` | `256` | token budget for query + product |

---

## Extending this project

- Add the **generative** QLoRA variant (instruction-tune the LLM to *output* the
  label) and compare against the classification head.
- Train on the `large` split and report numbers per query category.
- Add a **bi-encoder retriever** + this model as a re-ranker for a full
  retrieve-then-rerank pipeline.
- Export the cross-encoder to ONNX and benchmark latency vs. the LLM.

---

## Dataset & license

The Amazon ESCI Shopping Queries Dataset is released by Amazon under
**Apache-2.0**. This code is **MIT**-licensed. Please cite the original dataset:

> Reddy et al., *Shopping Queries Dataset: A Large-Scale ESCI Benchmark for
> Improving Product Search* (2022).

---

## Acknowledgements

Built as a hands-on study of QLoRA for an applied NLP problem in e-commerce
search relevance.
