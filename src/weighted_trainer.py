"""A Trainer subclass that applies class-weighted cross-entropy.

The ESCI labels are heavily imbalanced (Exact ~43%, Complement ~4%). Without
weighting, a model can minimise loss by always predicting the majority class,
which collapses macro-F1. Weighting the loss inversely to class frequency forces
the model to pay attention to the rare classes (Complement, Irrelevant).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from transformers import Trainer


def compute_class_weights(labels) -> torch.Tensor:
    """Balanced inverse-frequency weights: n_samples / (n_classes * count)."""
    from sklearn.utils.class_weight import compute_class_weight

    classes = np.array([0, 1, 2, 3])
    weights = compute_class_weight("balanced", classes=classes, y=np.asarray(labels))
    return torch.tensor(weights, dtype=torch.float)


class WeightedTrainer(Trainer):
    """Trainer that uses a fixed per-class weight vector in the loss."""

    def __init__(self, *args, class_weights: torch.Tensor | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        weight = (
            self.class_weights.to(logits.device)
            if self.class_weights is not None
            else None
        )
        loss = nn.functional.cross_entropy(logits.float(), labels.view(-1), weight=weight)
        return (loss, outputs) if return_outputs else loss