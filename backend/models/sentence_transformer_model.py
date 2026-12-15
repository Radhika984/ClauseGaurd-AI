"""Model 2: Sentence-Transformer embeddings (frozen) + Logistic Regression.

The encoder is NOT fine-tuned; only the LR head is trained. Default encoder is a
small general-purpose model (CPU friendly); override with --st-model.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from backend.models.label_mapping import LabelMapping
from backend.models.utils import compute_class_weights, expand_proba

logger = logging.getLogger(__name__)
DEFAULT_ST_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

Encoder = Callable[[Sequence[str]], np.ndarray]


def load_sentence_encoder(name: str = DEFAULT_ST_MODEL, device: Optional[str] = None,
                          batch_size: int = 64) -> Encoder:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(name, device=device)

    def encode(texts: Sequence[str]) -> np.ndarray:
        return model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                            show_progress_bar=False, convert_to_numpy=True)
    return encode


class EmbeddingClassifier:
    def __init__(self, encoder: Encoder, clf: LogisticRegression, n_labels: int, meta: Dict):
        self.encoder, self.clf, self.n_labels, self.meta = encoder, clf, n_labels, meta

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        return expand_proba(self.clf.predict_proba(self.encoder(texts)), self.clf.classes_, self.n_labels)

    def save(self, out_dir: Path, mapping: LabelMapping) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.clf, out_dir / "classifier.joblib")
        mapping.save(out_dir / "label_mapping.json")
        (out_dir / "training_config.json").write_text(json.dumps({"kind": "embedding", **self.meta}, indent=2))

    @classmethod
    def load(cls, model_dir: Path, encoder: Optional[Encoder] = None) -> "EmbeddingClassifier":
        model_dir = Path(model_dir)
        mapping = LabelMapping.load(model_dir / "label_mapping.json")
        meta = json.loads((model_dir / "training_config.json").read_text())
        enc = encoder or load_sentence_encoder(meta["encoder_name"])
        return cls(enc, joblib.load(model_dir / "classifier.joblib"), mapping.num_labels, meta)


def train_embedding_classifier(encoder: Encoder, encoder_name: str, train_texts, y_train, val_texts, y_val,
                               n_labels: int, c_grid=(1.0, 10.0, 100.0), class_weight_power: float = 0.5,
                               seed: int = 42) -> EmbeddingClassifier:
    Xtr, Xva = encoder(train_texts), encoder(val_texts)
    w = compute_class_weights(y_train, n_labels, class_weight_power)
    cw = {int(c): float(w[c]) for c in np.unique(y_train)}
    best, best_f1, best_C, scores = None, -1.0, None, {}
    for C in c_grid:
        clf = LogisticRegression(C=C, class_weight=cw, max_iter=2000, random_state=seed).fit(Xtr, y_train)
        pred = clf.classes_[clf.predict_proba(Xva).argmax(1)]
        f1 = f1_score(y_val, pred, labels=np.unique(y_val), average="macro", zero_division=0)
        scores[str(C)] = float(f1)
        logger.info("embedding-LR C=%s val macro-F1=%.4f", C, f1)
        if f1 > best_f1:
            best, best_f1, best_C = clf, f1, C
    meta = {"encoder_name": encoder_name, "C": best_C, "c_grid_val_macro_f1": scores,
            "class_weight_power": class_weight_power, "seed": seed}
    return EmbeddingClassifier(encoder, best, n_labels, meta)
