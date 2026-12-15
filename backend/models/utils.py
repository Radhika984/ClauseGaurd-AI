"""Small torch-free helpers shared by all clause models."""
from __future__ import annotations

import random
from typing import Sequence

import numpy as np


def set_seed(seed: int) -> None:
    """Seed python, numpy and (if installed) torch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def compute_class_weights(y: Sequence[int], n_classes: int, power: float = 0.5) -> np.ndarray:
    """Per-class loss weights proportional to count**(-power).

    power=1.0 is full inverse-frequency, power=0.0 is unweighted. The default
    0.5 (square-root dampening) is a compromise: full inverse-frequency gives
    a handful of rare, possibly noisy examples very large gradients. Weights
    are normalised so the average per-SAMPLE weight is 1 (keeps the loss scale
    comparable to the unweighted case). Classes absent from `y` get weight 0.
    """
    y = np.asarray(y, dtype=int)
    counts = np.bincount(y, minlength=n_classes).astype(float)
    present = counts > 0
    w = np.zeros(n_classes)
    w[present] = counts[present] ** (-power)
    w[present] *= len(y) / (w[present] * counts[present]).sum()
    return w


def expand_proba(proba: np.ndarray, classes: Sequence[int], n_classes: int) -> np.ndarray:
    """Map sklearn's (n, len(classes_)) probabilities onto all n_classes columns."""
    out = np.zeros((proba.shape[0], n_classes), dtype=np.float64)
    out[:, list(classes)] = proba
    return out
