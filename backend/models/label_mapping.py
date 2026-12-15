"""Stable label <-> id mapping: 41 CUAD categories + NONE (= 42 classes).

Ordering: CUAD's own question order (taken from CUADv1.json), NOT alphabetical.
NONE is always the LAST id. The mapping is saved as JSON next to every model so
inference uses exactly the training mapping.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from backend.schemas.artifacts import NONE_LABEL

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LabelMapping:
    labels: Tuple[str, ...]
    ordering_source: str = "unspecified"

    def __post_init__(self) -> None:
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("Duplicate labels in mapping")
        if not self.labels or self.labels[-1] != NONE_LABEL:
            raise ValueError(f"'{NONE_LABEL}' must be the last label")

    @property
    def num_labels(self) -> int:
        return len(self.labels)

    @property
    def none_id(self) -> int:
        return self.num_labels - 1

    @property
    def positive_ids(self) -> List[int]:
        return list(range(self.num_labels - 1))

    @property
    def label_to_id(self) -> Dict[str, int]:
        return {l: i for i, l in enumerate(self.labels)}

    def encode(self, labels: Sequence[str]) -> np.ndarray:
        m = self.label_to_id
        unknown = sorted({l for l in labels if l not in m})
        if unknown:
            raise KeyError(f"Labels not in mapping: {unknown}")
        return np.array([m[l] for l in labels], dtype=int)

    def decode(self, ids: Sequence[int]) -> List[str]:
        return [self.labels[int(i)] for i in ids]

    @classmethod
    def from_positive_labels(cls, positives: Sequence[str], ordering_source: str) -> "LabelMapping":
        return cls(tuple(positives) + (NONE_LABEL,), ordering_source)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "version": 1, "none_label": NONE_LABEL, "ordering_source": self.ordering_source,
            "id_to_label": {str(i): l for i, l in enumerate(self.labels)},
        }, indent=2))

    @classmethod
    def load(cls, path: Path) -> "LabelMapping":
        d = json.loads(Path(path).read_text())
        labels = tuple(d["id_to_label"][str(i)] for i in range(len(d["id_to_label"])))
        return cls(labels, d.get("ordering_source", "unspecified"))


def canonical_order_from_cuad_json(json_path: Path) -> List[str]:
    """Category order as CUAD lists them (qa ids are '<title>__<Category>')."""
    data = json.loads(Path(json_path).read_text())["data"]
    first = [qa["id"].rsplit("__", 1)[1] for qa in data[0]["paragraphs"][0]["qas"]]
    ref = set(first)
    for entry in data:
        cats = {qa["id"].rsplit("__", 1)[1] for qa in entry["paragraphs"][0]["qas"]}
        if cats != ref:
            raise ValueError(f"Contract '{entry['title']}' has a different category set than the first contract")
    return first


def build_mapping(csv_labels: Sequence[str], cuad_json_path: Optional[Path]) -> LabelMapping:
    """Order = CUAD JSON order, validated against the labels present in the CSV."""
    csv_set = set(csv_labels)
    if cuad_json_path is not None and Path(cuad_json_path).exists():
        order = canonical_order_from_cuad_json(cuad_json_path)
        if set(order) != csv_set:
            raise ValueError(
                "CSV clause_type values differ from CUAD JSON categories. "
                f"Only in CSV: {sorted(csv_set - set(order))}; only in JSON: {sorted(set(order) - csv_set)}")
        return LabelMapping.from_positive_labels(order, f"CUAD JSON question order ({Path(cuad_json_path).name})")
    logger.warning("CUAD JSON not found; falling back to sorted label order")
    return LabelMapping.from_positive_labels(sorted(csv_set), "sorted (fallback)")
