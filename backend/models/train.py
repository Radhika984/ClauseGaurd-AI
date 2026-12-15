"""Training entry point (never run by the API).

    python -m backend.models.train                       # all three models
    python -m backend.models.train --models tfidf        # baseline only
    python -m backend.models.train --prepare-only        # just build NONE + split and print stats

Only TRAIN is used for fitting and VALIDATION for model/hyper-parameter selection.
The TEST split is never scored here; use `python -m backend.models.evaluate --split test --final-test`.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from backend.config import get_settings
from backend.models.data_loader import NoneConfig, assert_no_leakage, prepare_dataset, seen_in_train_mask, split_summary
from backend.models.evaluate import evaluate_model
from backend.models.utils import set_seed

logger = logging.getLogger("train")


def main() -> None:
    st = get_settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="tfidf,embedding,legal_bert")
    ap.add_argument("--csv", type=Path, default=st.project_root / "data/processed/cuad_answered_clauses.csv")
    ap.add_argument("--cuad-json", type=Path, default=st.project_root / "data/raw/CUADv1.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--none-ratio", type=float, default=1.0, help="NONE rows per positive row")
    ap.add_argument("--rebuild-dataset", action="store_true", help="DISCARD the frozen split and build a new one")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--class-weight-power", type=float, default=0.5)
    ap.add_argument("--st-model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--legal-bert-model", default="nlpaueb/legal-bert-base-uncased")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-5)
    a = ap.parse_args()
    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    set_seed(a.seed)

    data = prepare_dataset(a.csv, a.cuad_json, st.artifacts_dir, seed=a.seed,
                           none_cfg=NoneConfig(ratio=a.none_ratio, seed=a.seed), rebuild=a.rebuild_dataset)
    assert_no_leakage(data.splits)
    tr, va = data.part("train"), data.part("validation")
    print("\n=== Contract-level split (frozen in artifacts/splits.json) ===")
    print(split_summary(data.df).to_string())
    print("contract overlap train∩val / train∩test / val∩test:",
          len(set(data.splits["train"]) & set(data.splits["validation"])),
          len(set(data.splits["train"]) & set(data.splits["test"])),
          len(set(data.splits["validation"]) & set(data.splits["test"])))
    print("split meta:", data.meta)
    counts = tr["clause_type"].value_counts()
    pos = counts.drop("NONE", errors="ignore")
    print(f"\n=== Train class balance === NONE={counts.get('NONE', 0)}  positive classes: "
          f"min={pos.min()} median={int(pos.median())} max={pos.max()}  "
          f"(max/min = {pos.max() / pos.min():.1f}x) -> sqrt-inverse-frequency class weights")
    print("rarest:", pos.tail(5).to_dict())
    print("NONE construction:", json.dumps(data.none_report.get("counts", {})), "selected",
          data.none_report.get("selected_none_rows"), "of target", data.none_report.get("target_none_rows"))
    if a.prepare_only:
        return

    mapping = data.mapping
    ytr, yva = tr["label_id"].to_numpy(), va["label_id"].to_numpy()
    seen_val = seen_in_train_mask(data.df, va)
    mdir, metrics_dir = st.models_dir, st.artifacts_dir / "metrics"
    for name in [m.strip() for m in a.models.split(",") if m.strip()]:
        logger.info("=== training %s ===", name)
        if name == "tfidf":
            from backend.models.tfidf_baseline import train_tfidf
            model = train_tfidf(tr["clause_text"], ytr, va["clause_text"], yva, mapping.num_labels,
                                class_weight_power=a.class_weight_power, seed=a.seed)
            model.save(mdir / "tfidf", mapping)
        elif name == "embedding":
            from backend.models.sentence_transformer_model import load_sentence_encoder, train_embedding_classifier
            enc = load_sentence_encoder(a.st_model)
            model = train_embedding_classifier(enc, a.st_model, tr["clause_text"].tolist(), ytr,
                                               va["clause_text"].tolist(), yva, mapping.num_labels,
                                               class_weight_power=a.class_weight_power, seed=a.seed)
            model.save(mdir / "embedding", mapping)
        elif name == "legal_bert":
            from backend.models.legal_bert_model import LegalBertClassifier, LegalBertConfig, train_legal_bert
            cfg = LegalBertConfig(model_name=a.legal_bert_model, max_length=a.max_length, batch_size=a.batch_size,
                                  epochs=a.epochs, lr=a.lr, class_weight_power=a.class_weight_power, seed=a.seed)
            train_legal_bert(tr["clause_text"].tolist(), ytr, va["clause_text"].tolist(), yva, mapping, cfg,
                             mdir / "legal_bert", st.checkpoints_dir / "legal_bert")
            model = LegalBertClassifier.load(mdir / "legal_bert")
        else:
            raise SystemExit(f"unknown model '{name}'")
        m, _ = evaluate_model(model, va, seen_val, mapping, metrics_dir, f"{name}_validation")
        print(f"\n[{name}] VALIDATION  acc={m['accuracy']:.4f}  macroP={m['macro_precision']:.4f}  "
              f"macroR={m['macro_recall']:.4f}  macroF1={m['macro_f1']:.4f}  weightedF1={m['weighted_f1']:.4f}  "
              f"macroF1(no NONE)={m['macro_f1_positive_classes_only']:.4f}")
        print("   low-support classes (<10 val examples):", m["classes_low_support"])
    print("\nValidation metrics saved under", metrics_dir, "- test split untouched.")


if __name__ == "__main__":
    main()
