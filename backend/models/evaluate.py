"""Evaluation: metrics, per-class report, confusion matrix, confidence-threshold selection.

CLI (validation by default; the TEST split needs an explicit --final-test flag):
    python -m backend.models.evaluate --model legal_bert --split validation --select-threshold
    python -m backend.models.evaluate --model legal_bert --split test --final-test
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from backend.models.label_mapping import LabelMapping

logger = logging.getLogger(__name__)
LOW_SUPPORT = 10  # classes with fewer evaluation examples are flagged, never hidden


def compute_metrics(y_true: Sequence[int], y_pred: Sequence[int], mapping: LabelMapping,
                    low_support: int = LOW_SUPPORT) -> Dict:
    """Macro scores average over classes that HAVE support in y_true (absent classes are listed).

    Reported: accuracy, macro P/R/F1, weighted F1, macro F1 over the 41 positive classes only
    (excludes NONE), NONE precision/recall, per-class table and confusion matrix.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    K, labels = mapping.num_labels, list(range(mapping.num_labels))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    has = s > 0
    pos = np.array([has[i] for i in labels]) & (np.arange(K) != mapping.none_id)
    per_class = [{"label": mapping.labels[i], "precision": float(p[i]), "recall": float(r[i]),
                  "f1": float(f[i]), "support": int(s[i]), "low_support": bool(0 < s[i] < low_support),
                  "no_support": bool(s[i] == 0)} for i in labels]
    return {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p[has].mean()), "macro_recall": float(r[has].mean()),
        "macro_f1": float(f[has].mean()),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "macro_f1_positive_classes_only": float(f[pos].mean()) if pos.any() else None,
        "none_precision": float(p[mapping.none_id]), "none_recall": float(r[mapping.none_id]),
        "classes_without_support": [mapping.labels[i] for i in labels if not has[i]],
        "classes_low_support": [c["label"] for c in per_class if c["low_support"]],
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, target_names=list(mapping.labels), zero_division=0),
    }


def select_threshold(proba: np.ndarray, y_true: Sequence[int], target_precision: float = 0.90) -> Dict:
    """Smallest confidence threshold whose ACCEPTED predictions reach `target_precision` accuracy.

    Predictions below the threshold would be flagged for human review. Must be fit on VALIDATION data.
    Returns threshold=None if the target is unreachable. Softmax confidence is uncalibrated.
    """
    y_true = np.asarray(y_true)
    conf, pred = proba.max(1), proba.argmax(1)
    correct = pred == y_true
    best = None
    for t in np.unique(conf):
        keep = conf >= t
        if keep.sum() < 20:  # avoid choosing a threshold supported by a handful of rows
            break
        if correct[keep].mean() >= target_precision:
            best = {"threshold": float(t), "accepted_accuracy": float(correct[keep].mean()),
                    "coverage": float(keep.mean()), "n_accepted": int(keep.sum())}
            break
    return {"target_precision": target_precision, "split": "validation",
            "method": "smallest threshold with accepted-prediction accuracy >= target (min 20 accepted)",
            "uncalibrated_softmax": True, **(best or {"threshold": None, "coverage": None})}


def save_metrics(metrics: Dict, out_dir: Path, tag: str, mapping: LabelMapping) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slim = {k: v for k, v in metrics.items() if k not in ("classification_report",)}
    (out_dir / f"{tag}_metrics.json").write_text(json.dumps(slim, indent=1))
    (out_dir / f"{tag}_classification_report.txt").write_text(metrics["classification_report"])
    pd.DataFrame(metrics["confusion_matrix"], index=mapping.labels, columns=mapping.labels).to_csv(
        out_dir / f"{tag}_confusion_matrix.csv")
    pd.DataFrame(metrics["per_class"]).to_csv(out_dir / f"{tag}_per_class.csv", index=False)


def evaluate_model(model, part: pd.DataFrame, train_seen: Optional[np.ndarray], mapping: LabelMapping,
                   out_dir: Path, tag: str):
    """Score `model` on a split dataframe; also report the 'novel text' subset (text not in train)."""
    proba = np.asarray(model.predict_proba(part["clause_text"].tolist()))
    y = part["label_id"].to_numpy()
    m = compute_metrics(y, proba.argmax(1), mapping)
    if train_seen is not None and (~train_seen).any():
        sub = compute_metrics(y[~train_seen], proba.argmax(1)[~train_seen], mapping)
        m["novel_text_subset"] = {"n_samples": sub["n_samples"], "accuracy": sub["accuracy"],
                                  "macro_f1": sub["macro_f1"], "excluded_rows_with_text_seen_in_train": int(train_seen.sum())}
    save_metrics(m, out_dir, tag, mapping)
    return m, proba


def main() -> None:
    from backend.config import get_settings
    from backend.models.data_loader import prepare_dataset, seen_in_train_mask
    from backend.models.inference import MODEL_KINDS, load_proba_model

    st = get_settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=MODEL_KINDS)
    ap.add_argument("--model-dir", type=Path)
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--final-test", action="store_true", help="required to score the frozen test split")
    ap.add_argument("--select-threshold", action="store_true", help="validation only")
    ap.add_argument("--target-precision", type=float, default=0.90)
    ap.add_argument("--artifacts-dir", type=Path, default=st.artifacts_dir)
    ap.add_argument("--csv", type=Path, default=st.project_root / "data/processed/cuad_answered_clauses.csv")
    ap.add_argument("--cuad-json", type=Path, default=st.project_root / "data/raw/CUADv1.json")
    a = ap.parse_args()
    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if a.split == "test" and not a.final_test:
        ap.error("The test split is frozen. Pass --final-test to score it (do this once, at the end).")
    if a.select_threshold and a.split != "validation":
        ap.error("--select-threshold must use the validation split")

    model_dir = a.model_dir or st.models_dir / a.model
    data = prepare_dataset(a.csv, a.cuad_json, a.artifacts_dir)  # reuses the frozen files
    model, mapping = load_proba_model(a.model, model_dir)
    part = data.part(a.split)
    seen = seen_in_train_mask(data.df, part)
    m, proba = evaluate_model(model, part, seen, mapping, a.artifacts_dir / "metrics", f"{a.model}_{a.split}")
    print(f"[{a.model} / {a.split}] n={m['n_samples']} acc={m['accuracy']:.4f} macroF1={m['macro_f1']:.4f} "
          f"macroF1(41 classes, no NONE)={m['macro_f1_positive_classes_only']:.4f} weightedF1={m['weighted_f1']:.4f}")
    print("low-support classes:", m["classes_low_support"], "| no support:", m["classes_without_support"])
    if a.select_threshold:
        th = select_threshold(proba, part["label_id"].to_numpy(), a.target_precision)
        (model_dir / "confidence_threshold.json").write_text(json.dumps(th, indent=2))
        print("threshold:", th)


if __name__ == "__main__":
    main()
