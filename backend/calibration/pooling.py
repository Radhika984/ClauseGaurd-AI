"""Phase 5: long-tail-aware pooled calibration for contract-level CRC (terminal output only).

Strategies (each is a PARTITION of the 41 categories; every group gets its own CRC thresholds via the unchanged
Phase 4 procedure in `crc.py`):
  S1 marginal       one group of all 41 categories
  S2 per-category   41 singleton groups
  S3 prevalence     4 bands by TRAINING-split prevalence rank (10/10/10/11); built from training labels only
  S4 clustered      sample splitting: calibration set C -> clustering subset K (|K| = floor(0.4|C| + 0.5)) and CRC
                    subset C' = C \\ K. The partition pi(K) uses K only (10-d score-quantile embedding, NULL group for
                    categories with < 5 present or < 5 absent cases in K, k-means k = min(4, m)); CRC uses C' only.

Guarantees (expectation, per group and per error, separately):
  S1-S3  groups are fixed independently of calibration/test contracts -> Phase 4 CRC theorem per group.
  S4     conditional on K, pi(K) is fixed and the contracts of C' u T (taken together) are exchangeable, so the Phase 4
         theorem applies to each group of pi(K), including NULL (its own group-level loss and thresholds). Averaging
         over K preserves the bound for the corresponding RANDOM group-level loss. No category-level guarantee.
  Pooled groups control the average per-contract fraction of the group's present (absent) categories declared
  ABSENT (PRESENT) -- never an individual category's error rate.

Simulation diagnostic (NOT a proof of validity): for every guaranteed quantity, the mean over resplits of realized
test risk is compared with alpha + 2 * MC-SE -> `passes_simulation_diagnostic` / `flags_possible_violation`
(`not_assessable` when fewer than 2 splits are available). Only configurations without flags enter the descriptive
DEFER/PRESENT/ABSENT comparison. Resplits of a fixed pool are not independent population samples.

    python -m backend.calibration.pooling            # pre-registered run: 1,000 paired splits, all configurations
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from backend.calibration import crc
from backend.calibration.presence_data import cuad_presence_labels, load_contract_table
from backend.config import get_settings

# --------------------------------------------------------------------------- pre-registered constants
ALPHAS = (0.05, 0.10, 0.20)
PRIMARY_ALPHA = 0.10
N_SPLITS = 1000
BASE_SEED = 20261123
POOL_CODES = {"primary": 1, "g4_only": 2, "test_only": 3}
EVAL_CONFIGS = (("legal_bert", "primary"), ("legal_bert", "g4_only"), ("legal_bert", "test_only"),
                ("tfidf", "primary"), ("tfidf", "test_only"))
STRATEGIES = ("S1_marginal", "S2_per_category", "S3_prevalence", "S4_clustered")
N_PREVALENCE_BANDS = 4
QUANTILES = (0.1, 0.3, 0.5, 0.7, 0.9)
MEDIAN_PRESENT_FEATURE = 2          # third of the five present-score features (50th percentile)
MIN_CLUSTER_EXAMPLES = 5
N_CLUSTERS = 4
KMEANS_N_INIT = 10
DIAGNOSTIC_SE = 2.0
INSUFFICIENT_FREQUENCY = 0.5
MIN_UNIQUE_SUPPORT = 10
PASS, FLAG, NOT_ASSESSABLE = "passes_simulation_diagnostic", "flags_possible_violation", "not_assessable"
CAVEATS = (
    "Model selection (TF-IDF C, Legal-BERT best epoch) used the 76 current-validation contracts: the 151-contract "
    "pool and the 57-contract G4 pool (26 validation contracts) are NOT fully independent of model selection; the "
    "75-contract test-only pool is the independence sensitivity for both models. Legal-BERT Phase 1 pre-registered "
    "verdict: INCONCLUSIVE (G2-G4 accuracy +0.047 vs 0.05 cutoff). Resplits describe fixed, overlapping pools; they "
    "are not independent population samples. The 2-SE rule is a simulation diagnostic, not a proof of validity.")


# --------------------------------------------------------------------------- group builders
def marginal_groups(n_categories: int) -> List[List[int]]:
    return [list(range(n_categories))]


def per_category_groups(n_categories: int) -> List[List[int]]:
    return [[k] for k in range(n_categories)]


def prevalence_groups(train_y: np.ndarray, n_bands: int = N_PREVALENCE_BANDS) -> List[List[int]]:
    """Bands of training-prevalence RANK (descending; ties by column order). Input: training labels ONLY.

    The first n_bands-1 bands hold floor(K / n_bands) categories each; the last band takes the remainder
    (41 categories -> 10/10/10/11)."""
    y = np.asarray(train_y)
    if y.ndim != 2 or not np.isin(y, (0, 1)).all():
        raise ValueError("train_y must be a 2-D 0/1 array (training contracts x categories)")
    order = np.argsort(-y.mean(axis=0), kind="stable")
    size = y.shape[1] // n_bands
    cuts = [size * b for b in range(1, n_bands)]
    return [sorted(int(k) for k in band) for band in np.split(order, cuts)]


def cluster_subset_size(n_cal: int) -> int:
    """|K| = floor(0.4 * |C| + 0.5), computed exactly in integers."""
    return (4 * n_cal + 5) // 10


def category_embedding(s: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(embeddings (K, 10), eligible mask): present-score quantiles then absent-score quantiles, per category."""
    n_cat = s.shape[1]
    emb = np.full((n_cat, 2 * len(QUANTILES)), np.nan)
    ok = np.zeros(n_cat, dtype=bool)
    for k in range(n_cat):
        pos, neg = s[y[:, k] == 1, k], s[y[:, k] == 0, k]
        if pos.size >= MIN_CLUSTER_EXAMPLES and neg.size >= MIN_CLUSTER_EXAMPLES:
            ok[k] = True
            emb[k] = np.concatenate([np.quantile(pos, QUANTILES), np.quantile(neg, QUANTILES)])
    return emb, ok


def clustered_groups(k_scores: np.ndarray, k_y: np.ndarray, seed: int) -> Tuple[List[List[int]], List[str]]:
    """Partition from the CLUSTERING SUBSET K only. Returns (groups, labels) with stable labels C1..Cj (+ NULL).

    C1..Cj are ordered by the centroid's 50th-percentile present-score coordinate, ties by lowest category index."""
    s, y = crc._validate(k_scores, k_y)
    emb, ok = category_embedding(s, y)
    eligible = np.flatnonzero(ok)
    null = [int(k) for k in np.flatnonzero(~ok)]
    clusters: List[Tuple[float, int, List[int]]] = []
    if eligible.size == 1:
        clusters.append((emb[eligible[0], MEDIAN_PRESENT_FEATURE], int(eligible[0]), [int(eligible[0])]))
    elif eligible.size > 1:
        x = emb[eligible]
        k = min(N_CLUSTERS, eligible.size, np.unique(x, axis=0).shape[0])
        if k == 1:
            centers, labels = x.mean(axis=0, keepdims=True), np.zeros(eligible.size, dtype=int)
        else:
            from sklearn.cluster import KMeans
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                km = KMeans(n_clusters=k, n_init=KMEANS_N_INIT, random_state=seed).fit(x)
            centers, labels = km.cluster_centers_, km.labels_
        for c in range(centers.shape[0]):
            members = [int(eligible[i]) for i in np.flatnonzero(labels == c)]
            if members:                                         # drop empty clusters, if any
                clusters.append((float(centers[c, MEDIAN_PRESENT_FEATURE]), min(members), sorted(members)))
    clusters.sort(key=lambda t: (t[0], t[1]))
    groups = [c[2] for c in clusters]
    names = [f"C{i + 1}" for i in range(len(groups))]
    if null:
        groups.append(null)
        names.append("NULL")
    crc.check_partition(groups, s.shape[1])
    return groups, names


# --------------------------------------------------------------------------- CRC for several alphas at once
@dataclass
class GroupCalibration:
    members: List[int]
    lower: Dict[float, crc.ThresholdResult]
    upper: Dict[float, crc.ThresholdResult]


def calibrate_multi_alpha(scores, y, groups: Sequence[Sequence[int]], alphas: Sequence[float],
                          grid: Optional[np.ndarray] = None) -> List[GroupCalibration]:
    """Same mathematics as crc.calibrate (public crc functions, theta = -lam for lam_lo), with each group's loss
    matrices computed once and reused for every alpha. Tested for exact equality with crc.calibrate."""
    s, t = crc._validate(scores, y)
    parts = crc.check_partition(groups, s.shape[1])
    lam = crc.default_grid() if grid is None else np.asarray(grid, dtype=np.float64)
    out = []
    for g in parts:
        lm, em = crc.miss_losses(s, t, g, lam)
        lf, ef = crc.fp_losses(s, t, g, lam)
        lower, upper = {}, {}
        for a in alphas:
            j, st = crc.crc_index_nonincreasing(lm[:, ::-1], a)
            v = float(lam[::-1][j])
            lower[a] = crc.ThresholdResult(v, int(em.sum()), st, v == 0.0, a)
            j, st = crc.crc_index_nonincreasing(lf, a)
            v = float(lam[j])
            upper[a] = crc.ThresholdResult(v, int(ef.sum()), st, bool(np.isinf(v)), a)
        out.append(GroupCalibration(list(g), lower, upper))
    return out


def thresholds_per_category(cals: List[GroupCalibration], n_categories: int, alpha: float):
    lo, hi = np.zeros(n_categories), np.full(n_categories, np.inf)
    for c in cals:
        lo[c.members], hi[c.members] = c.lower[alpha].value, c.upper[alpha].value
    return lo, hi


# --------------------------------------------------------------------------- splits
def split_indices(n_pool: int, pool: str, r: int) -> Tuple[np.ndarray, np.ndarray]:
    """Paired split r of a pool: identical for every model, strategy and alpha."""
    return crc.contract_split(n_pool, n_pool // 2, np.random.default_rng([BASE_SEED, POOL_CODES[pool], r]))


def s4_subdivide(cal_idx: np.ndarray, pool: str, r: int) -> Tuple[np.ndarray, np.ndarray, int]:
    """C -> (K, C', kmeans seed). K and C' are disjoint and K u C' = C."""
    rng = np.random.default_rng([BASE_SEED, POOL_CODES[pool], r, 1])
    perm = rng.permutation(cal_idx)
    nk = cluster_subset_size(len(cal_idx))
    return np.sort(perm[:nk]), np.sort(perm[nk:]), int(rng.integers(0, 2 ** 31 - 1))


# --------------------------------------------------------------------------- evaluation
def evaluate_decisions(s_test, y_test, lam_lo, lam_hi, groups: Sequence[Sequence[int]]) -> Dict:
    """Realized results of FINAL three-way decisions on test contracts (one split)."""
    d = crc.decide(s_test, lam_lo, lam_hi)
    t = np.asarray(y_test)
    per_group = []
    for g in groups:
        r = crc.realized_losses(d, t, g)
        per_group.append({"risk_miss": float(r["miss"].mean()) if r["miss"].size else np.nan,
                          "risk_fp": float(r["fp"].mean()) if r["fp"].size else np.nan,
                          "defer": float(r["defer_rate"]), "present": float(r["present_rate"]),
                          "absent": float(r["absent_rate"])})
    cat = {"miss_err": ((d == crc.ABSENT) & (t == 1)).sum(0), "miss_elig": (t == 1).sum(0),
           "fp_err": ((d == crc.PRESENT) & (t == 0)).sum(0), "fp_elig": (t == 0).sum(0),
           "defer": (d == crc.DEFER).sum(0), "present": (d == crc.PRESENT).sum(0), "absent": (d == crc.ABSENT).sum(0),
           "cells": np.full(t.shape[1], t.shape[0])}
    return {"per_group": per_group, "category": cat, "overlap": crc.overlap_count(s_test, lam_lo, lam_hi),
            "overall": {"defer": float((d == crc.DEFER).mean()), "present": float((d == crc.PRESENT).mean()),
                        "absent": float((d == crc.ABSENT).mean())}}


def diagnostic(values: Sequence[float], alpha: float) -> Dict:
    """Mean, MC-SE and simulation-diagnostic status over the splits where the quantity is defined (NaN dropped)."""
    v = np.asarray([x for x in values if not np.isnan(x)], dtype=np.float64)
    if v.size < 2:
        return {"mean": float(v.mean()) if v.size else np.nan, "se": np.nan, "n": int(v.size), "status": NOT_ASSESSABLE}
    mean, se = float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size))
    return {"mean": mean, "se": se, "n": int(v.size), "status": PASS if mean <= alpha + DIAGNOSTIC_SE * se else FLAG}


def unique_support(y_pool: np.ndarray) -> Dict[str, np.ndarray]:
    """Distinct eligible CONTRACTS of the pool per category (independent of the number of splits)."""
    t = np.asarray(y_pool)
    return {"present": (t == 1).sum(0), "absent": (t == 0).sum(0)}


@dataclass
class StrategyRecord:
    """Accumulated results of one (strategy, alpha) over all splits of one model/pool."""
    n_categories: int
    groups: Dict[str, Dict[str, list]] = field(default_factory=lambda: defaultdict(lambda: defaultdict(list)))
    cat: Dict[str, np.ndarray] = field(default_factory=dict)
    trivial_lo: Optional[np.ndarray] = None
    trivial_hi: Optional[np.ndarray] = None
    membership: Dict[str, np.ndarray] = field(default_factory=dict)     # S4: label -> per-category split counts
    overall: Dict[str, list] = field(default_factory=lambda: defaultdict(list))
    overlap: int = 0
    n_splits: int = 0

    def add(self, names, cals, alpha, ev):
        k = self.n_categories
        if self.trivial_lo is None:
            self.trivial_lo, self.trivial_hi = np.zeros(k), np.zeros(k)
        self.n_splits += 1
        for name, c, pg in zip(names, cals, ev["per_group"]):
            rec = self.groups[name]
            lo, hi = c.lower[alpha], c.upper[alpha]
            rec["members"].append(tuple(c.members))
            rec["n_m"].append(lo.n); rec["n_f"].append(hi.n)
            rec["lam_lo"].append(lo.value); rec["lam_hi"].append(hi.value)
            rec["status_lo"].append(lo.status); rec["status_hi"].append(hi.status)
            rec["trivial_lo"].append(lo.trivial); rec["trivial_hi"].append(hi.trivial)
            for key in ("risk_miss", "risk_fp", "defer", "present", "absent"):
                rec[key].append(pg[key])
            self.trivial_lo[c.members] += lo.trivial
            self.trivial_hi[c.members] += hi.trivial
            self.membership.setdefault(name, np.zeros(k))[c.members] += 1
        for key, arr in ev["category"].items():
            self.cat[key] = self.cat.get(key, 0) + arr
        for key, v in ev["overall"].items():
            self.overall[key].append(v)
        self.overlap += ev["overlap"]


def run_config(model: str, pool: str, table: Dict, s3_groups: List[List[int]], n_splits: int = N_SPLITS,
               grid: Optional[np.ndarray] = None) -> Dict[Tuple[float, str], StrategyRecord]:
    """All strategies x alphas over the paired splits of one model/pool. Nothing is written to disk."""
    mask = {"primary": np.ones(len(table["contract_id"]), bool), "g4_only": table["in_g4"],
            "test_only": table["in_test"]}[pool]
    s_all, y_all = table[f"score_{model}"][mask].astype(np.float64), table["y"][mask].astype(np.int8)
    n_cat = s_all.shape[1]
    grid = crc.default_grid() if grid is None else grid
    recs = {(a, st): StrategyRecord(n_cat) for a in ALPHAS for st in STRATEGIES}
    fixed = {"S1_marginal": (marginal_groups(n_cat), ["ALL"]),
             "S2_per_category": (per_category_groups(n_cat), [str(c) for c in table["categories"]]),
             "S3_prevalence": (s3_groups, [f"B{i + 1}" for i in range(len(s3_groups))])}
    for r in range(n_splits):
        cal, test = split_indices(len(s_all), pool, r)
        plans = {st: (groups, names, cal) for st, (groups, names) in fixed.items()}
        k_idx, c_prime, km_seed = s4_subdivide(cal, pool, r)
        g4, n4 = clustered_groups(s_all[k_idx], y_all[k_idx], km_seed)
        plans["S4_clustered"] = (g4, n4, c_prime)
        for st, (groups, names, cal_rows) in plans.items():
            cals = calibrate_multi_alpha(s_all[cal_rows], y_all[cal_rows], groups, ALPHAS, grid)
            for a in ALPHAS:
                lo, hi = thresholds_per_category(cals, n_cat, a)
                recs[(a, st)].add(names, cals, a, evaluate_decisions(s_all[test], y_all[test], lo, hi, groups))
    for rec in recs.values():
        rec.support = unique_support(y_all)                     # type: ignore[attr-defined]
        rec.pool_size = len(s_all)                              # type: ignore[attr-defined]
    return recs


# --------------------------------------------------------------------------- summaries
def _q(values) -> str:
    v = np.asarray(values, dtype=float)
    return f"{np.median(v):.0f} [{np.percentile(v, 5):.0f}-{np.percentile(v, 95):.0f}]"


def _thr(values) -> str:
    m = float(np.median(np.asarray(values, dtype=float)))
    return "inf" if np.isinf(m) else f"{m:.4f}"


def group_summary(rec: StrategyRecord, alpha: float) -> List[Dict]:
    rows = []
    for name, g in rec.groups.items():
        dm, df = diagnostic(g["risk_miss"], alpha), diagnostic(g["risk_fp"], alpha)
        rows.append({"group": name, "n_splits_present": len(g["n_m"]), "members": Counter(g["members"]),
                     "size_median": float(np.median([len(m) for m in g["members"]])),
                     "n_m": _q(g["n_m"]), "n_f": _q(g["n_f"]), "lam_lo": _thr(g["lam_lo"]), "lam_hi": _thr(g["lam_hi"]),
                     "status_lo": Counter(g["status_lo"]), "status_hi": Counter(g["status_hi"]),
                     "trivial_lo": float(np.mean(g["trivial_lo"])), "trivial_hi": float(np.mean(g["trivial_hi"])),
                     "miss": dm, "fp": df,
                     "defer": float(np.mean(g["defer"])), "present": float(np.mean(g["present"])),
                     "absent": float(np.mean(g["absent"]))})
    return rows


def category_summary(rec: StrategyRecord) -> Dict[str, np.ndarray]:
    c, n = rec.cat, rec.n_splits
    with np.errstate(invalid="ignore", divide="ignore"):
        out = {"miss_rate": c["miss_err"] / c["miss_elig"], "fp_rate": c["fp_err"] / c["fp_elig"],
               "defer_rate": c["defer"] / c["cells"], "present_rate": c["present"] / c["cells"],
               "absent_rate": c["absent"] / c["cells"],
               "trivial_lo_freq": rec.trivial_lo / n, "trivial_hi_freq": rec.trivial_hi / n}
    out["insufficient_lo"] = out["trivial_lo_freq"] >= INSUFFICIENT_FREQUENCY
    out["insufficient_hi"] = out["trivial_hi_freq"] >= INSUFFICIENT_FREQUENCY
    return out


def strategy_summary(rec: StrategyRecord, alpha: float, bands: List[List[int]]) -> Dict:
    groups = group_summary(rec, alpha)
    cs = category_summary(rec)
    sup = rec.support                                           # type: ignore[attr-defined]
    diags = [g[e] for g in groups for e in ("miss", "fp")]
    flagged = sum(d["status"] == FLAG for d in diags)
    worst = {e: max(groups, key=lambda g: (-1 if np.isnan(g[e]["mean"]) else g[e]["mean"])) for e in ("miss", "fp")}
    out = {"groups": groups, "flagged": flagged, "not_assessable": sum(d["status"] == NOT_ASSESSABLE for d in diags),
           "in_comparison": flagged == 0, "worst_miss": worst["miss"], "worst_fp": worst["fp"],
           "defer": float(np.mean(rec.overall["defer"])), "present": float(np.mean(rec.overall["present"])),
           "absent": float(np.mean(rec.overall["absent"])), "overlap": rec.overlap,
           "insufficient_lo": int(cs["insufficient_lo"].sum()), "insufficient_hi": int(cs["insufficient_hi"].sum())}
    for i, b in enumerate(bands):
        c = rec.cat
        out[f"defer_B{i + 1}"] = float(c["defer"][b].sum() / c["cells"][b].sum())
    for e, rate, s in (("miss", "miss_rate", "present"), ("fp", "fp_rate", "absent")):
        ok = sup[s] >= MIN_UNIQUE_SUPPORT
        if ok.any():
            k = int(np.flatnonzero(ok)[np.nanargmax(cs[rate][ok])])
            out[f"worst_cat_{e}"] = (k, float(cs[rate][k]), int(sup[s][k]))
        else:
            out[f"worst_cat_{e}"] = (None, np.nan, 0)
    n_m = [v for g in rec.groups.values() for v in g["n_m"]]
    n_f = [v for g in rec.groups.values() for v in g["n_f"]]
    out["n_m"], out["n_f"] = _q(n_m), _q(n_f)
    out["trivial_lo"] = float(np.mean([v for g in rec.groups.values() for v in g["trivial_lo"]]))
    out["trivial_hi"] = float(np.mean([v for g in rec.groups.values() for v in g["trivial_hi"]]))
    sizes = sorted({len(m) for g in rec.groups.values() for m in g["members"]})
    out["sizes"] = sizes
    return out


# --------------------------------------------------------------------------- printing
GROUP_DEFINITION = {"S1_marginal": "all 41 categories", "S2_per_category": "one category each",
                    "S3_prevalence": "training-prevalence rank bands",
                    "S4_clustered": "k-means on K (40% of C), CRC on C'; NULL group"}


def _short(name: str, n: int = 28) -> str:
    return name if len(name) <= n else name[: n - 1] + "~"


def _fmt_diag(d: Dict) -> str:
    tag = {PASS: "pass", FLAG: "FLAG", NOT_ASSESSABLE: "n/a"}[d["status"]]
    if np.isnan(d["mean"]):
        return f"{'-':>15} {tag:>4}"
    se = "  n/a " if np.isnan(d["se"]) else f"{d['se']:.4f}"
    return f"{d['mean']:.4f}+-{se} {tag:>4}"


def print_tables(results: Dict, table: Dict, bands: List[List[int]]) -> None:
    cats = [str(c) for c in table["categories"]]
    print("\nCAVEATS:", CAVEATS)
    print("\n" + "=" * 30 + " (i) STRATEGY SUMMARY " + "=" * 30)
    print("risk = worst group (mean over splits +- MC-SE, simulation diagnostic); n_m/n_f = eligible calibration "
          "contracts per group, median [p5-p95]; worst category error only for categories with >= 10 UNIQUE eligible "
          "contracts (rates are descriptive repeated-split averages)")
    for (model, pool), recs in results.items():
        for a in ALPHAS:
            print(f"\n-- {model} | pool={pool} (n={next(iter(recs.values())).pool_size}) | alpha={a:.2f}"
                  f"{'  [PRIMARY]' if a == PRIMARY_ALPHA else ''}")
            for st in STRATEGIES:
                sm = strategy_summary(recs[(a, st)], a, bands)
                wm, wf = sm["worst_cat_miss"], sm["worst_cat_fp"]
                print(f"  {st:<16} | {GROUP_DEFINITION[st]:<44} | sizes {sm['sizes']}")
                print(f"     n_m {sm['n_m']:<12} n_f {sm['n_f']:<12} trivial lo/hi {sm['trivial_lo']:.2f}/{sm['trivial_hi']:.2f}"
                      f" | worst-group miss {_fmt_diag(sm['worst_miss']['miss'])} ({sm['worst_miss']['group'][:14]})"
                      f" fp {_fmt_diag(sm['worst_fp']['fp'])} ({sm['worst_fp']['group'][:14]})"
                      f" | flags {sm['flagged']} n/a {sm['not_assessable']}")
                print(f"     DEFER {sm['defer']:.3f} PRESENT {sm['present']:.3f} ABSENT {sm['absent']:.3f}"
                      f" | DEFER by band " + " ".join(f"B{i + 1}={sm[f'defer_B{i + 1}']:.3f}" for i in range(len(bands)))
                      + f" | worst cat miss {wm[1]:.3f} ({_short(cats[wm[0]], 20) if wm[0] is not None else '-'}, "
                      f"sup {wm[2]}) fp {wf[1]:.3f} ({_short(cats[wf[0]], 20) if wf[0] is not None else '-'}, sup {wf[2]})"
                      f" | insufficient lo/hi {sm['insufficient_lo']}/{sm['insufficient_hi']}"
                      f" | {'IN comparison' if sm['in_comparison'] else 'EXCLUDED from comparison: diagnostic flag'}")

    print("\n" + "=" * 30 + " (ii) GROUP-LEVEL TABLE " + "=" * 30)
    print("thresholds = median over splits; status shares over splits; risks = mean +- MC-SE over splits where the "
          "group exists and has eligible test contracts; S4 membership varies by split (frequencies shown)")
    for (model, pool), recs in results.items():
        for a in ALPHAS:
            for st in STRATEGIES:
                print(f"\n-- {model} | {pool} | alpha={a:.2f} | {st}")
                for g in group_summary(recs[(a, st)], a):
                    if st == "S4_clustered":
                        freq = Counter(k for m, c in g["members"].items() for k in m for _ in range(c))
                        top = ", ".join(f"{_short(cats[k], 18)} {v / g['n_splits_present']:.2f}"
                                        for k, v in freq.most_common(6))
                        mem = f"in {g['n_splits_present']} splits, median size {g['size_median']:.0f}; most frequent: {top}"
                    else:
                        members = next(iter(g["members"]))
                        mem = f"{len(members)} cat: " + (", ".join(_short(cats[k], 18) for k in members)
                                                         if len(members) <= 11 else "all")
                    print(f"  {g['group'][:22]:<22} {mem}")
                    sl = ", ".join(f"{k} {v / g['n_splits_present']:.2f}" for k, v in g["status_lo"].items())
                    sh = ", ".join(f"{k} {v / g['n_splits_present']:.2f}" for k, v in g["status_hi"].items())
                    print(f"     n_m {g['n_m']:<12} n_f {g['n_f']:<12} lam_lo {g['lam_lo']:<7} [{sl}] lam_hi {g['lam_hi']:<7} [{sh}]")
                    print(f"     miss {_fmt_diag(g['miss'])}  fp {_fmt_diag(g['fp'])}  | DEFER {g['defer']:.3f} "
                          f"PRESENT {g['present']:.3f} ABSENT {g['absent']:.3f}")

    print("\n" + "=" * 30 + " (iii) CATEGORY-LEVEL TABLE " + "=" * 30)
    print("support = UNIQUE eligible contracts in the pool (present/absent); miss/fp = descriptive repeated-split "
          "rates (not independent observations); triv = share of splits whose ABSENT / PRESENT side was trivial "
          "(* = insufficient evidence, >= 0.50); S4 = share of splits in C1..C4/NULL")
    for (model, pool), recs in results.items():
        for a in ALPHAS:
            print(f"\n-- {model} | {pool} | alpha={a:.2f}")
            sup = next(iter(recs.values())).support
            header = f"  {'category':<28} {'sup':>7} " + " ".join(f"{s[:6]:>27}" for s in STRATEGIES) + "  S4 membership"
            print(header)
            summaries = {st: category_summary(recs[(a, st)]) for st in STRATEGIES}
            s4 = recs[(a, "S4_clustered")]
            for k, name in enumerate(cats):
                cells = []
                for st in STRATEGIES:
                    c = summaries[st]
                    mr = "  -  " if np.isnan(c["miss_rate"][k]) else f"{c['miss_rate'][k]:.3f}"
                    fr = "  -  " if np.isnan(c["fp_rate"][k]) else f"{c['fp_rate'][k]:.3f}"
                    tl = f"{c['trivial_lo_freq'][k]:.2f}{'*' if c['insufficient_lo'][k] else ' '}"
                    th = f"{c['trivial_hi_freq'][k]:.2f}{'*' if c['insufficient_hi'][k] else ' '}"
                    cells.append(f"{mr}/{fr} t{tl}/{th}")
                mem = " ".join(f"{lab}={s4.membership[lab][k] / s4.n_splits:.2f}" for lab in sorted(s4.membership)
                               if s4.membership[lab][k] > 0)
                print(f"  {_short(name):<28} {int(sup['present'][k]):>3}/{int(sup['absent'][k]):<3} "
                      + " ".join(f"{x:>27}" for x in cells) + f"  {mem}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", type=int, default=N_SPLITS, help="pre-registered: 1000 (smaller only for smoke runs)")
    a = ap.parse_args()
    if a.splits != N_SPLITS:
        print(f"WARNING: {a.splits} splits requested; the pre-registered analysis uses {N_SPLITS}.")
    st = get_settings()
    table = load_contract_table()
    cats = [str(c) for c in table["categories"]]
    train_ids = json.loads((st.artifacts_dir / "splits.json").read_text())["splits"]["train"]
    y_map = cuad_presence_labels(st.project_root / "data" / "raw" / "CUADv1.json", cats)
    bands = prevalence_groups(np.stack([y_map[c] for c in train_ids]))
    print("S3 bands (training prevalence ranks):")
    for i, b in enumerate(bands):
        print(f"  B{i + 1} ({len(b)}): " + ", ".join(cats[k] for k in b))
    grid, results, t0 = crc.default_grid(), {}, time.time()
    for model, pool in EVAL_CONFIGS:
        results[(model, pool)] = run_config(model, pool, table, bands, a.splits, grid)
        print(f"done: {model} / {pool} ({time.time() - t0:.0f}s)", flush=True)
    print_tables(results, table, bands)


if __name__ == "__main__":
    main()
