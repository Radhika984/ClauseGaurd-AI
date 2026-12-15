"""Model 1: TF-IDF + Logistic Regression.

Legal-NLP choices: lowercase only; NO stop-word removal (negations such as
"not", "no", "without", "never" change legal meaning); word 1-2-grams so that
phrases like "not exceed" / "without cause" survive.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Sequence

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from backend.models.label_mapping import LabelMapping
from backend.models.utils import compute_class_weights, expand_proba

logger = logging.getLogger(__name__)


class TfidfClassifier:
    """Fitted pipeline + label mapping; exposes predict_proba over ALL mapping classes."""

    def __init__(self, pipeline: Pipeline, n_labels: int, meta: Dict):
        self.pipeline, self.n_labels, self.meta = pipeline, n_labels, meta

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        p = self.pipeline.predict_proba(list(texts))
        return expand_proba(p, self.pipeline.classes_, self.n_labels)

    def save(self, out_dir: Path, mapping: LabelMapping) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, out_dir / "pipeline.joblib")
        mapping.save(out_dir / "label_mapping.json")
        (out_dir / "training_config.json").write_text(json.dumps({"kind": "tfidf", **self.meta}, indent=2))

    @classmethod
    def load(cls, model_dir: Path) -> "TfidfClassifier":
        model_dir = Path(model_dir)
        mapping = LabelMapping.load(model_dir / "label_mapping.json")
        meta = json.loads((model_dir / "training_config.json").read_text())
        return cls(joblib.load(model_dir / "pipeline.joblib"), mapping.num_labels, meta)


def _pipeline(C: float, class_weight: Dict[int, float], seed: int) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True, min_df=2,
                                  max_features=200_000, stop_words=None)),
        ("lr", LogisticRegression(C=C, class_weight=class_weight, max_iter=1000, random_state=seed)),
    ])


def train_tfidf(train_texts, y_train, val_texts, y_val, n_labels: int, c_grid=(1.0, 4.0, 16.0),
                class_weight_power: float = 0.5, seed: int = 42) -> TfidfClassifier:
    """Fit on train; choose C by VALIDATION macro-F1 (test is never touched)."""
    w = compute_class_weights(y_train, n_labels, class_weight_power)
    cw = {int(c): float(w[c]) for c in np.unique(y_train)}
    best, best_f1, scores = None, -1.0, {}
    for C in c_grid:
        pipe = _pipeline(C, cw, seed).fit(list(train_texts), y_train)
        pred = pipe.classes_[pipe.predict_proba(list(val_texts)).argmax(1)]
        f1 = f1_score(y_val, pred, labels=np.unique(y_val), average="macro", zero_division=0)
        scores[str(C)] = float(f1)
        logger.info("tfidf C=%s val macro-F1=%.4f", C, f1)
        if f1 > best_f1:
            best, best_f1, best_C = pipe, f1, C
    meta = {"C": best_C, "c_grid_val_macro_f1": scores, "class_weight_power": class_weight_power,
            "ngram_range": [1, 2], "stop_words": None, "seed": seed}
    return TfidfClassifier(best, n_labels, meta)
