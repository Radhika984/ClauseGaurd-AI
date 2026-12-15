"""Score CUAD contract units with the EXISTING (frozen) clause models and cache the probabilities.

Inference only: models are loaded through `load_proba_model` and never trained or written.

Units are built the way ClauseAgent builds them at inference time, reusing existing code:
  * one candidate per non-empty contract line (`segment_contract`),
  * lines shorter than CLAUSE_MIN_CHARS are dropped,
  * lines longer than CLAUSE_MAX_CHARS are split with `split_long_text`.

Offsets: `line_start`/`line_end` are the character offsets of the source line in the CUAD
context exactly as returned by `segment_contract`; every line is verified with
`normalize_text(context[line_start:line_end]) == line_text` before anything is scored.
Chunks of long lines carry only `line_index` + `chunk_index`: chunk boundaries are computed on
whitespace-normalised text, so no chunk-level offsets are stored.

    python -m backend.calibration.presence_data --model tfidf
    python -m backend.calibration.presence_data --model legal_bert
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from backend.agents.clause_agent import split_long_text
from backend.config import get_settings
from backend.models.data_loader import load_cuad_contracts, normalize_text, segment_contract
from backend.models.inference import load_proba_model
from backend.models.data_loader import load_answered_clauses
from backend.schemas.artifacts import NONE_LABEL

logger = logging.getLogger(__name__)

MODEL_FILES = {
    # training_config.json is included because LegalBertClassifier.load reads max_length from it.
    "legal_bert": ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                   "label_mapping.json", "training_config.json"),
    "tfidf": ("pipeline.joblib", "label_mapping.json"),
}
SOURCE_FILES = ("backend/models/data_loader.py", "backend/agents/clause_agent.py", "backend/models/inference.py")
UNIT_COLUMNS = ("contract_id", "line_index", "line_start", "line_end", "chunk_index", "n_chars")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def texts_hash(texts: Sequence[str]) -> str:
    """Order-sensitive hash of the unit texts (lets later phases confirm units still align)."""
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def evaluation_pool(splits_path: Path) -> List[str]:
    """Contracts never used for fitting the current-split models: current validation + test."""
    splits = json.loads(Path(splits_path).read_text())["splits"]
    return sorted(set(splits["validation"]) | set(splits["test"]))


def build_units(contexts: Dict[str, str], contract_ids: Sequence[str], min_chars: int, max_chars: int) -> pd.DataFrame:
    """One row per inference unit, with the unit text in column `text`."""
    rows = []
    for cid in contract_ids:
        ctx = contexts[cid]
        # min_chars=0 / huge max: keep every non-empty line so line_index is stable; filter below.
        for line_index, seg in enumerate(segment_contract(ctx, 0, 10 ** 12)):
            if normalize_text(ctx[seg.start:seg.end]) != seg.text:
                raise ValueError(f"Offset check failed for {cid} line {line_index}")
            if len(seg.text) < min_chars:
                continue
            for chunk_index, chunk in enumerate(split_long_text(seg.text, max_chars)):
                rows.append((cid, line_index, seg.start, seg.end, chunk_index, len(chunk), chunk))
    return pd.DataFrame(rows, columns=list(UNIT_COLUMNS) + ["text"])


def _cache_dir() -> Path:
    return (get_settings().artifacts_dir / "conformal" / "cache").resolve()


def cache_path(kind: str) -> Path:
    return _cache_dir() / f"{kind}_units.npz"


def save_cache(path: Path, units: pd.DataFrame, proba: np.ndarray, labels: Sequence[str], meta: Dict,
               overwrite: bool = False) -> None:
    path = Path(path).resolve()
    if path.parent != _cache_dir():
        raise ValueError(f"Refusing to write outside {_cache_dir()}: {path}")
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass --overwrite to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        contract_id=units["contract_id"].to_numpy(dtype=str),
        **{c: units[c].to_numpy(dtype=np.int64) for c in UNIT_COLUMNS[1:]},
        proba=np.asarray(proba, dtype=np.float32),
        labels=np.asarray(labels, dtype=str),
        meta=np.asarray(json.dumps(meta, sort_keys=True)),
    )


def load_cache(path: Path) -> Dict:
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    out["meta"] = json.loads(str(out["meta"]))
    return out


def current_hashes(kind: str, model_dir: Path, cuad_json: Path, splits_path: Path) -> Dict[str, Dict[str, str]]:
    root = get_settings().project_root
    return {
        "model_files": {f: sha256_file(Path(model_dir) / f) for f in MODEL_FILES[kind]},
        "source_files": {f: sha256_file(root / f) for f in SOURCE_FILES},
        "data_files": {"cuad_json": sha256_file(cuad_json), "splits_json": sha256_file(splits_path)},
    }


def verify_cache(cache: Dict) -> List[str]:
    """Return a list of mismatches between the cache's recorded hashes and the files on disk now."""
    m = cache["meta"]
    now = current_hashes(m["model_kind"], Path(m["model_dir"]), Path(m["cuad_json"]), Path(m["splits_json"]))
    return [f"{group}/{name}" for group in now for name, h in now[group].items() if m["hashes"][group].get(name) != h]


# --------------------------------------------------------------------------- contract-level table (Phase 3)
# score[c, k] = max over the units of contract c of P(category k | unit), from a validated unit cache
#               (NONE column excluded; category order = model label order).
# y[c, k]     = 1 (PRESENT) if CUAD has >= 1 annotated answer for category k in contract c, else 0 (ABSENT).
#               Taken from CUAD annotations only, never from model output.
CONTRACT_TABLE_MODELS = ("legal_bert", "tfidf")


def contract_table_path() -> Path:
    return (get_settings().artifacts_dir / "conformal" / "contract_table.npz").resolve()


def cuad_presence_labels(cuad_json: Path, categories: Sequence[str]) -> Dict[str, np.ndarray]:
    """{contract title: int8 vector over `categories`} from CUAD answers; strict, stops on any ambiguity."""
    data = json.loads(Path(cuad_json).read_text(encoding="utf-8"))["data"]
    titles = [e["title"] for e in data]
    if len(set(titles)) != len(titles):
        raise ValueError("CUAD contract titles are not unique")
    if any("__" in c for c in categories):
        raise ValueError("A category name contains '__'; CUAD question ids would be ambiguous")
    out: Dict[str, np.ndarray] = {}
    for entry in data:
        if len(entry["paragraphs"]) != 1:
            raise ValueError(f"{entry['title']}: expected exactly one context paragraph")
        cats, row = [], []
        for qa in entry["paragraphs"][0]["qas"]:
            title, cat = qa["id"].rsplit("__", 1)
            if title != entry["title"]:
                raise ValueError(f"Question id {qa['id']!r} does not belong to contract {entry['title']!r}")
            present = len(qa["answers"]) > 0
            if bool(qa["is_impossible"]) == present:
                raise ValueError(f"{qa['id']}: is_impossible disagrees with the answer list")
            cats.append(cat)
            row.append(int(present))
        # exact names, each once, in the model's column order
        if cats != list(categories):
            raise ValueError(f"{entry['title']}: CUAD categories do not match the model's 41 labels in order")
        out[entry["title"]] = np.asarray(row, dtype=np.int8)
    return out


def build_contract_table() -> Dict[str, np.ndarray]:
    """Contract x category scores (both models) + CUAD PRESENT/ABSENT labels + sensitivity-pool flags."""
    st = get_settings()
    root = st.project_root
    cuad_json = root / "data" / "raw" / "CUADv1.json"
    splits_path = st.artifacts_dir / "splits.json"
    old_splits_path = root / "artifacts_backup_before_split_fix" / "splits.json"
    answered_csv = root / "data" / "processed" / "cuad_answered_clauses.csv"

    caches = {k: load_cache(cache_path(k)) for k in CONTRACT_TABLE_MODELS}
    for k, c in caches.items():
        bad = verify_cache(c)
        if bad:
            raise RuntimeError(f"{k} cache no longer matches its source files: {bad}")
    ref = caches[CONTRACT_TABLE_MODELS[0]]
    for k, c in caches.items():
        if not all(np.array_equal(c[col], ref[col]) for col in UNIT_COLUMNS + ("labels",)):
            raise RuntimeError(f"{k} cache units/labels differ from {CONTRACT_TABLE_MODELS[0]}")
    labels = [str(x) for x in ref["labels"]]
    if labels[-1] != NONE_LABEL or len(set(labels)) != len(labels):
        raise RuntimeError("Unexpected label layout in cache (NONE must be last, labels unique)")
    categories = labels[:-1]
    k_cat = len(categories)

    pool = evaluation_pool(splits_path)
    if len(set(pool)) != len(pool):
        raise RuntimeError("Duplicate contract ids in the evaluation pool")
    unit_cid = ref["contract_id"].astype(str)
    if set(unit_cid) != set(pool):
        raise RuntimeError("Cache contracts differ from the evaluation pool")

    y_map = cuad_presence_labels(cuad_json, categories)
    missing = [c for c in pool if c not in y_map]
    if missing:
        raise RuntimeError(f"{len(missing)} pool contracts not found in CUAD, e.g. {missing[:3]}")

    contract_id = np.asarray(sorted(pool), dtype=str)
    if [str(x) for x in contract_id] != sorted(pool):
        raise RuntimeError("Contract titles did not round-trip through a numpy string array")
    n = len(contract_id)
    rows = {c: np.flatnonzero(unit_cid == c) for c in contract_id}
    empty = [c for c, r in rows.items() if len(r) == 0]
    if empty:
        raise RuntimeError(f"Contracts with no eligible units (no score assigned): {empty}")

    table: Dict[str, np.ndarray] = {"contract_id": contract_id, "categories": np.asarray(categories, dtype=str)}
    for k, c in caches.items():
        proba = c["proba"][:, :k_cat]                      # drop NONE
        score = np.empty((n, k_cat), dtype=np.float32)
        arg = np.empty((n, k_cat), dtype=np.int64)
        for i, cid in enumerate(contract_id):
            r = rows[cid]
            arg[i] = r[proba[r].argmax(axis=0)]
            score[i] = proba[arg[i], np.arange(k_cat)]
        table[f"score_{k}"] = score
        table[f"argmax_unit_{k}"] = arg
    table["y"] = np.stack([y_map[c] for c in contract_id]).astype(np.int8)
    table["n_units"] = np.asarray([len(rows[c]) for c in contract_id], dtype=np.int64)

    # independent second source for the labels: the processed answered-clauses CSV
    ans = load_answered_clauses(answered_csv)
    csv_pairs = {(a, b) for a, b in zip(ans["contract_id"], ans["clause_type"]) if a in set(pool)}
    y_pairs = {(contract_id[i], categories[j]) for i, j in zip(*np.nonzero(table["y"]))}
    if csv_pairs != y_pairs:
        raise RuntimeError(f"PRESENT pairs differ from {answered_csv.name}: "
                           f"{len(y_pairs - csv_pairs)} only in CUAD JSON, {len(csv_pairs - y_pairs)} only in CSV")

    cur = json.loads(splits_path.read_text())["splits"]
    old = json.loads(old_splits_path.read_text())["splits"]
    g4 = set(pool) - set(cur["train"]) - set(old["train"])
    table["in_validation"] = np.isin(contract_id, list(cur["validation"]))
    table["in_test"] = np.isin(contract_id, list(cur["test"]))
    table["in_g4"] = np.isin(contract_id, sorted(g4))

    meta = {
        "definitions": {"score": "max over contract units of P(category | unit); NONE excluded",
                        "y": "1 = PRESENT if CUAD has >= 1 annotated answer for the category, else 0 = ABSENT"},
        "models": list(CONTRACT_TABLE_MODELS), "excluded_models": {"embedding (MiniLM)": "excluded (Phase 1)"},
        "pools": {"primary": int(n), "g4_only": int(table["in_g4"].sum()), "test_only": int(table["in_test"].sum()),
                  "validation": int(table["in_validation"].sum())},
        "phase1": {"legal_bert_preregistered_verdict": "INCONCLUSIVE",
                   "g2_minus_g4_accuracy": 0.047, "preregistered_cutoff": 0.05,
                   "interpretation": "consistent with the current-split hypothesis; not proof",
                   "decision": "Option B: 151-contract primary pool; G4-only (57) and test-only (75) sensitivity"},
        "hashes": {"legal_bert_units.npz": sha256_file(cache_path("legal_bert")),
                   "tfidf_units.npz": sha256_file(cache_path("tfidf")),
                   "cuad_json": sha256_file(cuad_json), "splits_json": sha256_file(splits_path),
                   "old_splits_json": sha256_file(old_splits_path), "answered_csv": sha256_file(answered_csv)},
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    table["meta"] = np.asarray(json.dumps(meta, sort_keys=True))
    return table


def save_contract_table(table: Dict[str, np.ndarray], overwrite: bool = False) -> Path:
    path = contract_table_path()
    if path.parent != (get_settings().artifacts_dir / "conformal").resolve():
        raise ValueError(f"Refusing to write outside artifacts/conformal: {path}")
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass --overwrite to replace it")
    np.savez_compressed(path, **table)
    return path


def load_contract_table(path: Path = None) -> Dict:
    with np.load(path or contract_table_path(), allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    out["meta"] = json.loads(str(out["meta"]))
    return out


def run(kind: str, overwrite: bool = False) -> Path:
    import sklearn
    import torch
    import transformers

    st = get_settings()
    model_dir = st.models_dir / kind
    cuad_json = st.project_root / "data" / "raw" / "CUADv1.json"
    splits_path = st.artifacts_dir / "splits.json"
    out = cache_path(kind)
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} exists; pass --overwrite to replace it")

    hashes_before = current_hashes(kind, model_dir, cuad_json, splits_path)
    pool = evaluation_pool(splits_path)
    contexts = {c.contract_id: c.text for c in load_cuad_contracts(cuad_json)}
    units = build_units(contexts, pool, st.clause_min_chars, st.clause_max_chars)
    logger.info("%d contracts -> %d units", len(pool), len(units))

    model, mapping = load_proba_model(kind, model_dir)
    t0 = time.time()
    proba = np.asarray(model.predict_proba(units["text"].tolist()), dtype=np.float32)
    seconds = time.time() - t0

    if current_hashes(kind, model_dir, cuad_json, splits_path) != hashes_before:
        raise RuntimeError("Model, source or data files changed during the run; cache not written")
    meta = {
        "model_kind": kind, "model_dir": str(model_dir), "cuad_json": str(cuad_json), "splits_json": str(splits_path),
        "pool": "current validation + test contracts", "n_contracts": len(pool), "n_units": int(len(units)),
        "clause_min_chars": st.clause_min_chars, "clause_max_chars": st.clause_max_chars,
        "unit_texts_sha256": texts_hash(units["text"].tolist()), "hashes": hashes_before,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "sklearn": sklearn.__version__, "numpy": np.__version__},
        "inference_seconds": round(seconds, 1), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    save_cache(out, units, proba, mapping.labels, meta, overwrite=overwrite)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(MODEL_FILES))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--contract-table", action="store_true",
                    help="build artifacts/conformal/contract_table.npz from the two validated unit caches")
    a = ap.parse_args()
    if bool(a.model) == bool(a.contract_table):
        ap.error("pass exactly one of --model or --contract-table")
    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if a.contract_table:
        print("contract table written:", save_contract_table(build_contract_table(), overwrite=a.overwrite))
        return
    path = run(a.model, a.overwrite)
    print("cache written:", path)


if __name__ == "__main__":
    main()
