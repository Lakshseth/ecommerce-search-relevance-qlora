"""Load and preprocess the Amazon ESCI Shopping Queries Dataset for the
query-product relevance classification task (ESCI 4-way classification).

The dataset ships as two parquet files that we join on (product_id, locale):
  * shopping_queries_dataset_examples.parquet  -> query / product_id / esci_label / split
  * shopping_queries_dataset_products.parquet  -> product metadata (title, brand, ...)

Labels:
  E = Exact        (0)  - product is a perfect match for the query
  S = Substitute   (1)  - product is a reasonable alternative
  C = Complement   (2)  - product is used together with the searched item
  I = Irrelevant   (3)  - product does not match the query
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

import pandas as pd

# Canonical label mapping used everywhere in the project.
LABEL2ID = {"E": 0, "S": 1, "C": 2, "I": 3}
ID2LABEL = {0: "E", 1: "S", 2: "C", 3: "I"}
LABEL_NAMES = {
    0: "Exact",
    1: "Substitute",
    2: "Complement",
    3: "Irrelevant",
}

EXAMPLES_FILE = "shopping_queries_dataset_examples.parquet"
PRODUCTS_FILE = "shopping_queries_dataset_products.parquet"


def _truncate(text: Optional[str], max_chars: int) -> str:
    if not isinstance(text, str):
        return ""
    text = text.strip()
    return text[:max_chars]


def build_product_text(row: pd.Series, desc_chars: int = 256) -> str:
    """Concatenate the most informative product fields into a single string.

    Title and brand carry most of the signal; description is truncated so it
    does not dominate the (limited) token budget.
    """
    parts = []
    title = _truncate(row.get("product_title"), 200)
    if title:
        parts.append(title)
    brand = _truncate(row.get("product_brand"), 50)
    if brand:
        parts.append(f"Brand: {brand}")
    color = _truncate(row.get("product_color"), 50)
    if color:
        parts.append(f"Color: {color}")
    bullet = _truncate(row.get("product_bullet_point"), 256)
    if bullet:
        parts.append(bullet)
    desc = _truncate(row.get("product_description"), desc_chars)
    if desc:
        parts.append(desc)
    return " | ".join(parts)


def load_esci(
    data_dir: str = "data/raw",
    locale: str = "us",
    version: str = "small",
    max_train: Optional[int] = None,
    max_test: Optional[int] = None,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train_df, test_df) with columns: query, product_text, label, label_str.

    Args:
        data_dir: folder containing the two parquet files (see scripts/download_data.py).
        locale:   'us', 'es' or 'jp'. The English subset ('us') is the default.
        version:  'small' (~quick to train) or 'large' (full task-2 split).
        max_train / max_test: optional caps for fast experiments.
    """
    examples_path = os.path.join(data_dir, EXAMPLES_FILE)
    products_path = os.path.join(data_dir, PRODUCTS_FILE)
    for p in (examples_path, products_path):
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"Missing {p}. Run `python scripts/download_data.py` first."
            )

    examples = pd.read_parquet(examples_path)
    products = pd.read_parquet(products_path)

    version_col = "small_version" if version == "small" else "large_version"
    examples = examples[
        (examples["product_locale"] == locale) & (examples[version_col] == 1)
    ]
    products = products[products["product_locale"] == locale]

    df = examples.merge(
        products,
        how="left",
        on=["product_id", "product_locale"],
    )
    df = df.dropna(subset=["query", "product_title"])

    df["product_text"] = df.apply(build_product_text, axis=1)
    df["label"] = df["esci_label"].map(LABEL2ID)
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    df["label_str"] = df["esci_label"]

    cols = ["query", "product_text", "label", "label_str"]
    train_df = df[df["split"] == "train"][cols].reset_index(drop=True)
    test_df = df[df["split"] == "test"][cols].reset_index(drop=True)

    if max_train:
        train_df = train_df.sample(
            n=min(max_train, len(train_df)), random_state=seed
        ).reset_index(drop=True)
    if max_test:
        test_df = test_df.sample(
            n=min(max_test, len(test_df)), random_state=seed
        ).reset_index(drop=True)

    return train_df, test_df


def format_for_llm(query: str, product_text: str) -> str:
    """Single-string template fed to a decoder LLM classifier head."""
    return (
        "Classify the relevance of the product to the search query.\n"
        f"Search query: {query}\n"
        f"Product: {product_text}\n"
        "Relevance:"
    )


def class_distribution(df: pd.DataFrame) -> pd.Series:
    counts = df["label"].value_counts().sort_index()
    counts.index = [LABEL_NAMES[i] for i in counts.index]
    return counts
