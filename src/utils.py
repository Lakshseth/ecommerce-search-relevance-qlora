"""Small shared utilities: reproducibility and hardware-aware dtype selection."""
from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and PyTorch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # torch not installed yet (e.g. docs build)
        pass


def get_dtypes():
    """Return (compute_dtype, use_bf16, use_fp16) suited to the current GPU.

    Ampere+ GPUs (A100/A10/RTX 30xx) support bf16; older cards (T4/V100,
    common on free Colab/Kaggle) fall back to fp16.
    """
    import torch

    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16, True, False
    if torch.cuda.is_available():
        return torch.float16, False, True
    return torch.float32, False, False
