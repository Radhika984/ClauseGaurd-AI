"""Uniform inference wrapper: any trained model -> ClauseClassifier (used by ClauseAgent)."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from backend.models.label_mapping import LabelMapping
from backend.schemas.clause import ClassificationResult

logger = logging.getLogger(__name__)
MODEL_KINDS = ("tfidf", "embedding", "legal_bert")


class ProbaModel(Protocol):
    def predict_proba(self, texts: Sequence[str]) -> np.ndarray: ...


def load_proba_model(kind: str, model_dir: Path) -> Tuple[ProbaModel, LabelMapping]:
    """Load a saved model of the given kind plus the label mapping saved with it."""
    model_dir = Path(model_dir)
    mapping = LabelMapping.load(model_dir / "label_mapping.json")
    if kind == "tfidf":
        from backend.models.tfidf_baseline import TfidfClassifier
        return TfidfClassifier.load(model_dir), mapping
    if kind == "embedding":
        from backend.models.sentence_transformer_model import EmbeddingClassifier
        return EmbeddingClassifier.load(model_dir), mapping
    if kind == "legal_bert":
        from backend.models.legal_bert_model import LegalBertClassifier
        return LegalBertClassifier.load(model_dir), mapping
    raise ValueError(f"Unknown model kind '{kind}'. Expected one of {MODEL_KINDS}")


def load_threshold(model_dir: Path) -> Optional[Dict]:
    """Validation-derived threshold written by `evaluate --select-threshold`, if present."""
    p = Path(model_dir) / "confidence_threshold.json"
    return json.loads(p.read_text()) if p.exists() else None


class ModelClauseClassifier:
    """Implements the ClauseClassifier protocol on top of a probability model.

    Confidence = the model's top-class probability. For Legal-BERT this is an UNCALIBRATED softmax
    value; it is a ranking signal, not a true probability of being correct.
    """

    is_trained = True

    def __init__(self, name: str, loader: Callable[[], Tuple[ProbaModel, LabelMapping]], top_k: int = 3):
        self.name, self._loader, self.top_k = name, loader, top_k
        self._model: Optional[ProbaModel] = None
        self._mapping: Optional[LabelMapping] = None

    @classmethod
    def from_dir(cls, kind: str, model_dir: Path, top_k: int = 3) -> "ModelClauseClassifier":
        return cls(f"{kind}:{Path(model_dir).name}", lambda: load_proba_model(kind, model_dir), top_k)

    @classmethod
    def from_model(cls, name: str, model: ProbaModel, mapping: LabelMapping, top_k: int = 3):
        return cls(name, lambda: (model, mapping), top_k)

    def _ensure(self) -> Tuple[ProbaModel, LabelMapping]:
        if self._model is None:
            self._model, self._mapping = self._loader()
            logger.info("Loaded clause model %s", self.name)
        return self._model, self._mapping  # type: ignore[return-value]

    def classify(self, texts: List[str]) -> List[ClassificationResult]:
        if not texts:
            return []
        model, mapping = self._ensure()
        proba = np.asarray(model.predict_proba(texts))
        out = []
        for row in proba:
            top = np.argsort(row)[::-1][: self.top_k]
            out.append(ClassificationResult(
                label=mapping.labels[int(top[0])], confidence=float(row[top[0]]),
                scores={mapping.labels[int(i)]: float(row[i]) for i in top}))
        return out
