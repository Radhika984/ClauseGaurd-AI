"""Contract-level Conformal Risk Control (CRC) and three-way clause-presence decisions.

Pure numpy; no file I/O. Inputs are CONTRACT-level arrays of shape (n_contracts, n_categories):
scores in [0, 1] (e.g. max unit probability per category) and CUAD presence labels in {0, 1}.
The contract is the statistical unit; units/paragraphs never enter this module.

Errors controlled, for a category group G (one threshold pair per group):
  missed presence  L_miss_i(lam) = |{k in P_i(G): s_ik <  lam}| / |P_i(G)|   (contracts with |P_i(G)| >= 1)
  false presence   L_fp_i(lam)   = |{k in N_i(G): s_ik >= lam}| / |N_i(G)|   (contracts with |N_i(G)| >= 1)
with P_i(G) / N_i(G) the categories of G that are present / absent in contract i.

Threshold selection: CRC (Angelopoulos, Bates, Fisch, Lei & Schuster, ICLR 2024, Theorem 1), bound B = 1,
on a FIXED, data-independent finite grid (so the infimum is attained; no continuity condition needed):
  lam_hi = min{lam : (n/(n+1)) R_fp(lam)   + 1/(n+1) <= alpha_fp},   +inf if empty      (L_fp non-increasing)
  lam_lo = max{lam : (n/(n+1)) R_miss(lam) + 1/(n+1) <= alpha_miss}, 0    if empty      (L_miss non-decreasing;
           computed as CRC in theta = -lam, where it is non-increasing, then mapped back)
If 1/(n+1) > alpha no threshold can satisfy the corrected constraint ("insufficient") and the trivial threshold is
used. If 1/(n+1) <= alpha a non-trivial threshold is POSSIBLE but not guaranteed: it depends on the observed
calibration losses (`trivial` reports the outcome).

Guarantee (per group, per error, separately): if the eligible calibration contracts and an eligible test contract
are exchangeable (i.i.d. contracts suffice) and the score function is fixed and independent of them, then
E[L_test] <= alpha, in expectation over the calibration draw and the test contract. NOT claimed: high-probability
(per-calibration-set) control, per-contract control, per-category control under grouped calibration, joint
control of both errors on the same contract, any bound on the DEFER rate, or validity outside the data
distribution (CUAD annotations as ground truth).

Three-way rule: a = s < lam_lo, p = s >= lam_hi; PRESENT if p and not a, ABSENT if a and not p, else DEFER.
a and p can both hold only when lam_hi < lam_lo; such scores are DEFERred, which never increases either loss.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PRESENT, ABSENT, DEFER = 1, 0, -1
STATUS_OK = "ok"                    # CRC applied; threshold may still be trivial (see ThresholdResult.trivial)
STATUS_INSUFFICIENT = "insufficient"  # 1/(n+1) > alpha: no threshold can satisfy the correction -> trivial
STATUS_NO_EXAMPLES = "no_examples"    # n = 0 eligible calibration contracts -> trivial


def default_grid() -> np.ndarray:
    """Fixed, data-independent threshold grid: 0, log-spaced 1e-6..1, linear 0..1 (step 1e-4), +inf."""
    return np.unique(np.concatenate([[0.0], np.logspace(-6, 0, 2001), np.linspace(0.0, 1.0, 10001), [np.inf]]))


def _validate(scores, y) -> Tuple[np.ndarray, np.ndarray]:
    s, t = np.asarray(scores, dtype=np.float64), np.asarray(y)
    if s.ndim != 2 or t.shape != s.shape:
        raise ValueError(f"scores and y must both be (n_contracts, n_categories); got {s.shape} and {t.shape}")
    if np.isnan(s).any() or (s < 0).any() or (s > 1).any():
        raise ValueError("scores must lie in [0, 1] without NaN")
    if not np.isin(t, (0, 1)).all():
        raise ValueError("y must contain only 0 (ABSENT) and 1 (PRESENT)")
    return s, t.astype(np.int8)


def _check_grid(grid: np.ndarray) -> np.ndarray:
    g = np.asarray(grid, dtype=np.float64)
    if g.ndim != 1 or g.size < 2 or not (np.diff(g) > 0).all() or g[0] != 0.0 or g[-1] != np.inf:
        raise ValueError("grid must be strictly increasing, start at 0 and end at +inf")
    return g


def _group_index(group: Sequence[int], n_categories: int) -> np.ndarray:
    g = np.asarray(group, dtype=np.int64)
    if g.ndim != 1 or g.size == 0 or len(set(g.tolist())) != g.size or g.min() < 0 or g.max() >= n_categories:
        raise ValueError(f"invalid category group {list(group)!r}")
    return g


def miss_losses(scores, y, group: Sequence[int], grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Missed-presence loss of every eligible contract at every grid value.

    Returns (L, eligible): L has shape (n_eligible, len(grid)) and is non-decreasing along the grid;
    `eligible` marks contracts with at least one PRESENT category in `group` (others are not in the population).
    """
    s, t = _validate(scores, y)
    g, lam = _group_index(group, s.shape[1]), _check_grid(grid)
    eligible = np.zeros(s.shape[0], dtype=bool)
    rows = []
    for i in range(s.shape[0]):
        pos = np.sort(s[i, g][t[i, g] == 1])
        if pos.size:
            eligible[i] = True
            rows.append(np.searchsorted(pos, lam, side="left") / pos.size)       # #{s < lam} / |P|
    return np.asarray(rows, dtype=np.float64).reshape(-1, lam.size), eligible


def fp_losses(scores, y, group: Sequence[int], grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """False-presence loss of every eligible contract at every grid value (non-increasing along the grid)."""
    s, t = _validate(scores, y)
    g, lam = _group_index(group, s.shape[1]), _check_grid(grid)
    eligible = np.zeros(s.shape[0], dtype=bool)
    rows = []
    for i in range(s.shape[0]):
        neg = np.sort(s[i, g][t[i, g] == 0])
        if neg.size:
            eligible[i] = True
            rows.append((neg.size - np.searchsorted(neg, lam, side="left")) / neg.size)   # #{s >= lam} / |N|
    return np.asarray(rows, dtype=np.float64).reshape(-1, lam.size), eligible


def crc_index_nonincreasing(losses: np.ndarray, alpha: float, bound: float = 1.0) -> Tuple[int, str]:
    """CRC on an increasing parameter grid for losses NON-INCREASING in the parameter.

    losses: (n, M), column j = loss at the j-th (increasing) parameter value; the last column must be <= alpha
    for every contract (the trivial endpoint). Returns (index of the smallest parameter satisfying
    sum_i L_i + B <= alpha (n + 1)   [equivalent to (n/(n+1)) R_n + B/(n+1) <= alpha], status).
    If no parameter can satisfy it, returns the last index (trivial endpoint).
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    L = np.asarray(losses, dtype=np.float64)
    if L.ndim != 2:
        raise ValueError("losses must be 2-D (n_contracts, n_grid)")
    n, m = L.shape
    if n == 0:
        return m - 1, STATUS_NO_EXAMPLES
    if (L[:, -1] > alpha).any():
        raise ValueError("loss at the trivial endpoint exceeds alpha; CRC assumption violated")
    if bound > alpha * (n + 1):
        return m - 1, STATUS_INSUFFICIENT
    feasible = L.sum(axis=0) + bound <= alpha * (n + 1)
    if not feasible[-1]:
        raise AssertionError("trivial endpoint infeasible although B/(n+1) <= alpha")
    return int(np.flatnonzero(feasible)[0]), STATUS_OK


@dataclass(frozen=True)
class ThresholdResult:
    value: float          # lam_lo (ABSENT if s < value) or lam_hi (PRESENT if s >= value)
    n: int                # eligible calibration CONTRACTS
    status: str           # ok | insufficient | no_examples
    trivial: bool         # True when value is the never-decide endpoint (lam_lo = 0 / lam_hi = +inf)
    alpha: float


def crc_lower_threshold(scores, y, group: Sequence[int], alpha: float,
                        grid: Optional[np.ndarray] = None) -> ThresholdResult:
    """lam_lo by CRC for missed presence, via theta = -lam (loss non-increasing in theta)."""
    lam = _check_grid(default_grid() if grid is None else grid)
    L, eligible = miss_losses(scores, y, group, lam)
    j, status = crc_index_nonincreasing(L[:, ::-1], alpha)      # columns now in increasing theta = -lam
    value = float(lam[::-1][j])                                  # theta_hat -> lam_lo = -theta_hat
    return ThresholdResult(value, int(eligible.sum()), status, value == 0.0, alpha)


def crc_upper_threshold(scores, y, group: Sequence[int], alpha: float,
                        grid: Optional[np.ndarray] = None) -> ThresholdResult:
    """lam_hi by CRC for false presence (loss already non-increasing in lam)."""
    lam = _check_grid(default_grid() if grid is None else grid)
    L, eligible = fp_losses(scores, y, group, lam)
    j, status = crc_index_nonincreasing(L, alpha)
    value = float(lam[j])
    return ThresholdResult(value, int(eligible.sum()), status, bool(np.isinf(value)), alpha)


# ----------------------------------------------------------------- BASELINE ONLY (NOT conformal, no guarantee)
def empirical_lower_threshold(scores, y, group: Sequence[int], alpha: float,
                              grid: Optional[np.ndarray] = None) -> float:
    """Ordinary empirical thresholding (no finite-sample correction): max lam with R_miss(lam) <= alpha."""
    lam = _check_grid(default_grid() if grid is None else grid)
    L, _ = miss_losses(scores, y, group, lam)
    if L.shape[0] == 0:
        return 0.0
    ok = L.mean(axis=0) <= alpha
    return float(lam[np.flatnonzero(ok)[-1]])


def empirical_upper_threshold(scores, y, group: Sequence[int], alpha: float,
                              grid: Optional[np.ndarray] = None) -> float:
    """Ordinary empirical thresholding (no finite-sample correction): min lam with R_fp(lam) <= alpha."""
    lam = _check_grid(default_grid() if grid is None else grid)
    L, _ = fp_losses(scores, y, group, lam)
    if L.shape[0] == 0:
        return float(np.inf)
    ok = L.mean(axis=0) <= alpha
    return float(lam[np.flatnonzero(ok)[0]])


# ----------------------------------------------------------------- calibration over a partition of categories
@dataclass
class Calibration:
    lam_lo: np.ndarray                      # (n_categories,) each category inherits its group's thresholds
    lam_hi: np.ndarray
    groups: List[List[int]]
    lower: List[ThresholdResult] = field(default_factory=list)   # per group
    upper: List[ThresholdResult] = field(default_factory=list)


def check_partition(groups: Sequence[Sequence[int]], n_categories: int) -> List[List[int]]:
    flat = [int(k) for g in groups for k in g]
    if sorted(flat) != list(range(n_categories)):
        raise ValueError("groups must partition the categories exactly once each")
    return [[int(k) for k in g] for g in groups]


def calibrate(scores, y, groups: Sequence[Sequence[int]], alpha_miss: float, alpha_fp: float,
              grid: Optional[np.ndarray] = None) -> Calibration:
    """CRC thresholds for every group of a partition (marginal = one group; per-category = singletons)."""
    s, t = _validate(scores, y)
    parts = check_partition(groups, s.shape[1])
    lam = _check_grid(default_grid() if grid is None else grid)
    cal = Calibration(np.zeros(s.shape[1]), np.full(s.shape[1], np.inf), parts)
    for g in parts:
        lo = crc_lower_threshold(s, t, g, alpha_miss, lam)
        hi = crc_upper_threshold(s, t, g, alpha_fp, lam)
        cal.lam_lo[g], cal.lam_hi[g] = lo.value, hi.value
        cal.lower.append(lo)
        cal.upper.append(hi)
    return cal


# ----------------------------------------------------------------- three-way decisions and evaluation
def decide(scores, lam_lo, lam_hi) -> np.ndarray:
    """PRESENT (1) / ABSENT (0) / DEFER (-1) per score; overlap (lam_hi <= s < lam_lo) is DEFERred."""
    s = np.asarray(scores, dtype=np.float64)
    lo, hi = np.broadcast_to(lam_lo, s.shape), np.broadcast_to(lam_hi, s.shape)
    a, p = s < lo, s >= hi
    out = np.full(s.shape, DEFER, dtype=np.int8)
    out[p & ~a] = PRESENT
    out[a & ~p] = ABSENT
    return out


def overlap_count(scores, lam_lo, lam_hi) -> int:
    s = np.asarray(scores, dtype=np.float64)
    return int(((s < np.broadcast_to(lam_lo, s.shape)) & (s >= np.broadcast_to(lam_hi, s.shape))).sum())


def realized_losses(decisions, y, group: Sequence[int]) -> Dict[str, np.ndarray]:
    """Realized per-contract losses of FINAL decisions on (test) contracts, for one category group."""
    d, t = np.asarray(decisions), np.asarray(y)
    if d.shape != t.shape or d.ndim != 2:
        raise ValueError("decisions and y must both be (n_contracts, n_categories)")
    g = _group_index(group, t.shape[1])
    dg, tg = d[:, g], t[:, g]
    n_pos, n_neg = (tg == 1).sum(1), (tg == 0).sum(1)
    miss = ((dg == ABSENT) & (tg == 1)).sum(1)
    fp = ((dg == PRESENT) & (tg == 0)).sum(1)
    return {"miss": miss[n_pos > 0] / n_pos[n_pos > 0], "fp": fp[n_neg > 0] / n_neg[n_neg > 0],
            "defer_rate": np.asarray((dg == DEFER).mean()), "present_rate": np.asarray((dg == PRESENT).mean()),
            "absent_rate": np.asarray((dg == ABSENT).mean())}


def contract_split(n_contracts: int, n_cal: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Uniformly random partition of CONTRACT indices into disjoint calibration / test sets."""
    if not 0 < n_cal < n_contracts:
        raise ValueError("need 0 < n_cal < n_contracts")
    perm = rng.permutation(n_contracts)
    return np.sort(perm[:n_cal]), np.sort(perm[n_cal:])
