"""Torch dataset + dynamic-padding collate for clause classification."""
from __future__ import annotations

from typing import Callable, Dict, List, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


class TextClassificationDataset(Dataset):
    def __init__(self, texts: Sequence[str], labels: Sequence[int]):
        assert len(texts) == len(labels)
        self.texts, self.labels = list(texts), np.asarray(labels, dtype=int)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, i: int) -> Dict:
        return {"text": self.texts[i], "label": int(self.labels[i])}


def make_collate(tokenizer, max_length: int) -> Callable[[List[Dict]], Dict[str, torch.Tensor]]:
    def collate(batch: List[Dict]) -> Dict[str, torch.Tensor]:
        enc = tokenizer([b["text"] for b in batch], truncation=True, max_length=max_length,
                        padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        return enc
    return collate
