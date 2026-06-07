"""Evaluation metrics shared by the QLoRA and cross-encoder trainers."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from .data import LABEL_NAMES


def compute_metrics(eval_pred):
    """HuggingFace Trainer-compatible metric function.

    Reports accuracy plus macro / weighted F1. Macro-F1 is the headline number
    because the ESCI labels are imbalanced (Exact dominates), so plain accuracy
    is misleading.
    """
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
        "weighted_f1": f1_score(labels, preds, average="weighted"),
    }


def full_report(labels, preds) -> dict:
    """Detailed per-class report + confusion matrix for the eval script."""
    target_names = [LABEL_NAMES[i] for i in range(len(LABEL_NAMES))]
    report = classification_report(
        labels, preds, target_names=target_names, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(labels, preds, labels=list(range(len(LABEL_NAMES))))
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
        "weighted_f1": f1_score(labels, preds, average="weighted"),
        "per_class": report,
        "confusion_matrix": cm.tolist(),
    }


def save_confusion_matrix(labels, preds, out_path: str) -> None:
    """Save a confusion-matrix PNG (best-effort; skips if matplotlib missing)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay

        target_names = [LABEL_NAMES[i] for i in range(len(LABEL_NAMES))]
        cm = confusion_matrix(labels, preds, labels=list(range(len(LABEL_NAMES))))
        disp = ConfusionMatrixDisplay(cm, display_labels=target_names)
        fig, ax = plt.subplots(figsize=(6, 5))
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title("Confusion matrix")
        plt.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
    except Exception as exc:  # pragma: no cover - plotting is optional
        print(f"[warn] could not save confusion matrix: {exc}")
