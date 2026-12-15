"""Dataset loading, NONE-class construction and leakage-safe contract-level splits.

NONE construction (documented strategy)
---------------------------------------
CUAD annotators highlighted spans for 41 categories. Everything else in a
contract is, as far as the annotations say, NOT a target clause. NONE examples
are REAL text segments taken from the original CUAD contracts (CUADv1.json):

1. Segment each contract exactly like inference does: one unit per line/paragraph,
   whitespace-normalised, length within [min_chars, max_chars].
2. EXCLUDE any segment that overlaps (even by one character) ANY annotated span
   of ANY category in that contract (not only the "corresponding" category).
3. EXCLUDE any segment whose normalised text equals the text of a positive
   example anywhere in the dataset (boilerplate that is positive elsewhere), and
   exact duplicates among NONE candidates.
4. SAMPLE so that the NONE length histogram matches the positive histogram
   (quantile bins). Without this the model could separate NONE from positives by
   length alone. A per-contract cap stops a few long contracts dominating.
5. NONE rows inherit the split of their contract (no cross-split leakage).

Known limitation: annotators can miss a clause, so some NONE text may contain an
unannotated target clause (label noise in NONE). No text is generated or edited.
"""
from __future__ import annotations

import json
import logging
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from backend.models.label_mapping import LabelMapping, build_mapping
from backend.schemas.artifacts import NONE_LABEL

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ("contract_id", "clause_text", "clause_type")
SPLIT_NAMES = ("train", "validation", "test")


def normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).replace("\u00a0", " ")).strip()


def _key(s: str) -> str:
    return normalize_text(s).lower()


# --------------------------------------------------------------------------- loading
def load_answered_clauses(csv_path: Path) -> pd.DataFrame:
    """Load the processed positives CSV (read-only; the file is never modified)."""
    # keep_default_na=False: clause text like "N/A" must not become NaN.
    df = pd.read_csv(csv_path, keep_default_na=False, dtype=str)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path} is missing columns {missing}; found {list(df.columns)}")
    df = df[list(REQUIRED_COLUMNS)].copy()
    df["clause_text"] = df["clause_text"].map(normalize_text)
    empty = df["clause_text"] == ""
    if empty.any():
        logger.warning("Dropping %d empty clause_text rows", int(empty.sum()))
        df = df[~empty]
    if (df["clause_type"] == NONE_LABEL).any():
        raise ValueError("Input CSV already contains NONE rows; it must contain positives only")
    df["source"] = "cuad_positive"
    df["char_start"] = -1
    df["char_end"] = -1
    return df.reset_index(drop=True)


@dataclass
class ContractRecord:
    contract_id: str
    text: str
    spans: List[Tuple[int, int, str]]  # (start, end, category) for ALL annotated answers


def load_cuad_contracts(json_path: Path) -> List[ContractRecord]:
    """Read contracts + every annotated answer span from CUADv1.json."""
    data = json.loads(Path(json_path).read_text())["data"]
    out: List[ContractRecord] = []
    bad_offsets = 0
    for entry in data:
        for para in entry["paragraphs"]:
            ctx = para["context"]
            spans = []
            for qa in para["qas"]:
                cat = qa["id"].rsplit("__", 1)[1]
                for ans in qa.get("answers", []):
                    s = int(ans["answer_start"])
                    e = s + len(ans["text"])
                    if ctx[s:e] != ans["text"]:
                        bad_offsets += 1
                    spans.append((s, e, cat))
            out.append(ContractRecord(entry["title"], ctx, spans))
    if bad_offsets:
        logger.warning("%d answer spans did not match their offsets in the context", bad_offsets)
    return out


# --------------------------------------------------------------------------- NONE
@dataclass(frozen=True)
class NoneConfig:
    ratio: float = 1.0           # NONE rows per positive row
    min_chars: int = 20          # same as ClauseAgent default
    max_chars: int = 2000        # same as ClauseAgent default
    n_length_bins: int = 10
    max_per_contract: int = 40
    seed: int = 42


@dataclass
class Segment:
    start: int
    end: int
    text: str


def segment_contract(text: str, min_chars: int, max_chars: int) -> List[Segment]:
    """One segment per non-empty line, with exact character offsets into `text`."""
    segs = []
    for m in re.finditer(r"[^\n]+", text):
        raw = m.group()
        stripped = raw.strip()
        if not stripped:
            continue
        start = m.start() + (len(raw) - len(raw.lstrip()))
        norm = normalize_text(stripped)
        if min_chars <= len(norm) <= max_chars:
            segs.append(Segment(start, start + len(stripped), norm))
    return segs


def build_none_examples(contracts: Sequence[ContractRecord], positives: pd.DataFrame,
                        cfg: NoneConfig) -> Tuple[pd.DataFrame, Dict]:
    """Construct NONE rows from real contract text (see module docstring)."""
    rng = np.random.default_rng(cfg.seed)
    pos_keys = set(positives["clause_text"].map(_key))
    wanted = set(positives["contract_id"])
    pos_len = positives["clause_text"].str.len().to_numpy()
    n_target = int(round(cfg.ratio * len(positives)))

    stats: Counter = Counter()
    seen: set = set()
    cands: List[Tuple[str, Segment]] = []
    for c in sorted(contracts, key=lambda r: r.contract_id):
        if c.contract_id not in wanted:
            continue
        for seg in segment_contract(c.text, cfg.min_chars, cfg.max_chars):
            stats["segments_considered"] += 1
            if any(seg.start < e and s < seg.end for s, e, _ in c.spans):
                stats["excluded_overlaps_annotation"] += 1
                continue
            k = _key(seg.text)
            if k in pos_keys:
                stats["excluded_same_text_as_positive"] += 1
                continue
            if k in seen:
                stats["excluded_duplicate_none_text"] += 1
                continue
            seen.add(k)
            cands.append((c.contract_id, seg))
    stats["candidates"] = len(cands)

    edges = np.unique(np.quantile(pos_len, np.linspace(0, 1, cfg.n_length_bins + 1)))
    inner = edges[1:-1]
    n_bins = max(len(edges) - 1, 1)

    def bin_of(length: int) -> int:
        return int(np.searchsorted(inner, length, side="right"))

    pos_bins = np.bincount([bin_of(l) for l in pos_len], minlength=n_bins)
    quotas = np.round(n_target * pos_bins / pos_bins.sum()).astype(int)
    taken = np.zeros(n_bins, dtype=int)
    per_contract: Counter = Counter()
    rows = []
    for i in rng.permutation(len(cands)):
        cid, seg = cands[i]
        b = bin_of(len(seg.text))
        if taken[b] >= quotas[b] or per_contract[cid] >= cfg.max_per_contract:
            continue
        taken[b] += 1
        per_contract[cid] += 1
        rows.append({"contract_id": cid, "clause_text": seg.text, "clause_type": NONE_LABEL,
                     "source": "none_construction", "char_start": seg.start, "char_end": seg.end})
    df = pd.DataFrame(rows, columns=["contract_id", "clause_text", "clause_type", "source",
                                     "char_start", "char_end"])
    report = {
        "config": asdict(cfg), "target_none_rows": n_target, "selected_none_rows": len(df),
        "length_bin_edges": [float(e) for e in edges], "quota_per_bin": quotas.tolist(),
        "taken_per_bin": taken.tolist(),
        "bins_with_shortfall": [int(i) for i in np.where(taken < quotas)[0]],
        "counts": {k: int(v) for k, v in stats.items()},
    }
    if len(df) < n_target:
        logger.warning("NONE shortfall: wanted %d, built %d (see none_construction_report.json)",
                       n_target, len(df))
    return df, report


# --------------------------------------------------------------------------- splitting
def contract_level_split(contract_ids: Sequence[str], seed: int,
                         ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15)) -> Dict[str, List[str]]:
    """Shuffle UNIQUE contracts with a seeded RNG and cut by ratio."""
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("ratios must sum to 1")
    ids = sorted(set(contract_ids))
    perm = np.random.default_rng(seed).permutation(len(ids))
    n_train = int(round(ratios[0] * len(ids)))
    n_val = int(round(ratios[1] * len(ids)))
    shuffled = [ids[i] for i in perm]
    return {"train": sorted(shuffled[:n_train]),
            "validation": sorted(shuffled[n_train:n_train + n_val]),
            "test": sorted(shuffled[n_train + n_val:])}


def assert_no_leakage(splits: Dict[str, Sequence[str]]) -> None:
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = set(splits[a]) & set(splits[b])
            if inter:
                raise AssertionError(f"Contract leakage between {a} and {b}: {sorted(inter)[:5]}")




def choose_split(
    positives: pd.DataFrame,
    seed: int,
    ratios: Tuple[float, float, float],
    min_pos_per_class: int = 3,
    max_tries: int = 200,
) -> Tuple[Dict[str, List[str]], int, int]:
    """Split contracts while keeping likely duplicate agreements together.

    Contracts are grouped only when they share at least two distinct,
    substantial positive clause texts. Very common boilerplate is ignored.
    """

    contract_ids = sorted(positives["contract_id"].unique())
    parent = {cid: cid for cid in contract_ids}

    def find(cid: str) -> str:
        while parent[cid] != cid:
            parent[cid] = parent[parent[cid]]
            cid = parent[cid]
        return cid

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    # Map each substantial, normalized clause to its distinct contracts.
    text_contracts = {}
    for cid, text_value in zip(
        positives["contract_id"], positives["clause_text"]
    ):
        key = _key(text_value)
        if len(key) >= 200:
            text_contracts.setdefault(key, set()).add(cid)

    # Ignore widely repeated text, which is more likely generic boilerplate.
    shared_counts = Counter()
    for ids in text_contracts.values():
        if 2 <= len(ids) <= 20:
            ids = sorted(ids)
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    shared_counts[(ids[i], ids[j])] += 1

    # Require two distinct substantial clauses to link two contracts.
    for (a, b), count in shared_counts.items():
        if count >= 2:
            union(a, b)

    contract_to_group = {cid: find(cid) for cid in contract_ids}
    group_to_contracts = {}
    for cid, gid in contract_to_group.items():
        group_to_contracts.setdefault(gid, []).append(cid)

    # Count labels per duplicate group, not per individual contract.
    row_groups = positives["contract_id"].map(contract_to_group)
    counts = pd.crosstab(row_groups, positives["clause_type"])
    ids = list(counts.index)

    best = (-1, None, seed)

    for s in range(seed, seed + max_tries):
        group_splits = contract_level_split(ids, s, ratios)

        floor = min(
            counts.loc[group_splits[name]].sum(axis=0).min()
            for name in SPLIT_NAMES
        )

        if floor > best[0]:
            best = (int(floor), group_splits, s)

        if floor >= min_pos_per_class:
            break

    floor, group_splits, used_seed = best

    # Expand groups back to their original contract IDs for the manifest.
    splits = {
        name: sorted(
            cid
            for gid in group_splits[name]
            for cid in group_to_contracts[gid]
        )
        for name in SPLIT_NAMES
    }

    return splits, used_seed, floor



def save_manifest(path: Path, splits: Dict[str, List[str]], meta: Dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"meta": meta, "splits": splits}, indent=1))


def load_manifest(path: Path) -> Tuple[Dict[str, List[str]], Dict]:
    d = json.loads(Path(path).read_text())
    return d["splits"], d["meta"]


def split_summary(df: pd.DataFrame) -> pd.DataFrame:
    """contracts / samples / positive categories / NONE rows per split."""
    rows = []
    for name in SPLIT_NAMES:
        part = df[df["split"] == name]
        pos = part[part["clause_type"] != NONE_LABEL]
        rows.append({"split": name, "contracts": part["contract_id"].nunique(), "samples": len(part),
                     "positive_samples": len(pos), "none_samples": len(part) - len(pos),
                     "categories": pos["clause_type"].nunique()})
    return pd.DataFrame(rows).set_index("split")


def seen_in_train_mask(df: pd.DataFrame, other: pd.DataFrame) -> np.ndarray:
    """True for rows of `other` whose normalised text also occurs in train (exact-text overlap)."""
    train_keys = set(df.loc[df["split"] == "train", "clause_text"].map(_key))
    return other["clause_text"].map(_key).isin(train_keys).to_numpy()


# --------------------------------------------------------------------------- orchestration
@dataclass
class PreparedData:
    df: pd.DataFrame            # all rows with a `split` column
    mapping: LabelMapping
    splits: Dict[str, List[str]]
    none_report: Dict
    meta: Dict

    def part(self, name: str) -> pd.DataFrame:
        return self.df[self.df["split"] == name].reset_index(drop=True)


def prepare_dataset(csv_path: Path, cuad_json_path: Path, artifacts_dir: Path, seed: int = 42,
                    ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
                    none_cfg: Optional[NoneConfig] = None, min_pos_per_class: int = 3,
                    rebuild: bool = False) -> PreparedData:
    """Build (or load) the frozen dataset: positives + NONE + contract-level split.

    If artifacts/splits.json and artifacts/clause_dataset.csv already exist they are REUSED, which
    keeps the test set frozen. Pass rebuild=True to deliberately create a new split.
    """
    artifacts_dir = Path(artifacts_dir)
    ds_path, split_path = artifacts_dir / "clause_dataset.csv", artifacts_dir / "splits.json"
    map_path, rep_path = artifacts_dir / "label_mapping.json", artifacts_dir / "none_construction_report.json"
    if ds_path.exists() and split_path.exists() and map_path.exists() and not rebuild:
        df = pd.read_csv(ds_path, keep_default_na=False, dtype={"clause_text": str})
        splits, meta = load_manifest(split_path)
        assert_no_leakage(splits)
        rep = json.loads(rep_path.read_text()) if rep_path.exists() else {}
        logger.info("Reusing frozen dataset and split from %s", artifacts_dir)
        return PreparedData(df, LabelMapping.load(map_path), splits, rep, meta)

    none_cfg = none_cfg or NoneConfig(seed=seed)
    positives = load_answered_clauses(csv_path)
    contracts = load_cuad_contracts(cuad_json_path)
    titles = {c.contract_id for c in contracts}
    unknown = set(positives["contract_id"]) - titles
    if unknown:
        raise ValueError(f"{len(unknown)} CSV contract_ids not found as CUAD titles, e.g. {sorted(unknown)[:3]}")
    mapping = build_mapping(sorted(set(positives["clause_type"])), cuad_json_path)
    none_df, rep = build_none_examples(contracts, positives, none_cfg)
    splits, used_seed, floor = choose_split(positives, seed, ratios, min_pos_per_class)
    assert_no_leakage(splits)
    owner = {cid: name for name, ids in splits.items() for cid in ids}
    df = pd.concat([positives, none_df], ignore_index=True)
    df["split"] = df["contract_id"].map(owner)
    if df["split"].isna().any():
        raise RuntimeError("Some contracts were not assigned to a split")
    df["label_id"] = mapping.encode(df["clause_type"].tolist())
    meta = {"requested_seed": seed, "split_seed_used": used_seed, "ratios": list(ratios),
            "min_positives_per_class_per_split_achieved": floor, "min_pos_target": min_pos_per_class,
            "source_csv": str(csv_path), "source_json": str(cuad_json_path)}
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(ds_path, index=False)
    save_manifest(split_path, splits, meta)
    mapping.save(map_path)
    rep_path.write_text(json.dumps(rep, indent=1))
    logger.info("Built dataset: %d rows (%d NONE). Split seed %d, min positives/class/split = %d",
                len(df), len(none_df), used_seed, floor)
    return PreparedData(df, mapping, splits, rep, meta)
