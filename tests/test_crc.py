"""Tests for contract-level Conformal Risk Control and three-way decisions (SYNTHETIC data only)."""
import numpy as np
import pytest

from backend.calibration.crc import (ABSENT, DEFER, PRESENT, STATUS_INSUFFICIENT, STATUS_NO_EXAMPLES, STATUS_OK,
                                     calibrate, contract_split, crc_index_nonincreasing, crc_lower_threshold,
                                     crc_upper_threshold, decide, default_grid, empirical_lower_threshold,
                                     fp_losses, miss_losses, overlap_count, realized_losses)

GRID = default_grid()
COARSE = np.unique(np.concatenate([[0.0], np.linspace(0, 1, 201), [np.inf]]))


def _one_cat(pos=(), neg=()):
    """Contracts with ONE category: one row per score; y = 1 for `pos`, 0 for `neg`."""
    s = np.array(list(pos) + list(neg), dtype=float).reshape(-1, 1)
    y = np.array([1] * len(pos) + [0] * len(neg)).reshape(-1, 1)
    return s, y


# 1 ------------------------------------------------------------------------------------------ hand-computed
def test_hand_computed_example():
    grid = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, np.inf])
    v = [0.2, 0.4, 0.6, 0.8]
    s = np.array([[a, b] for a, b in zip(v, v)])           # col 0 present, col 1 absent, 4 contracts
    y = np.array([[1, 0]] * 4)
    # miss: (4/5) R + 1/5 <= 0.5  <=>  R <= 0.375  -> at most 1 of 4 missed -> largest lam with #{s<lam} <= 1 = 0.4
    # fp:   same budget -> smallest lam with #{s>=lam} <= 1 = 0.8
    cal = calibrate(s, y, [[0, 1]], alpha_miss=0.5, alpha_fp=0.5, grid=grid)
    assert cal.lam_lo.tolist() == [0.4, 0.4] and cal.lam_hi.tolist() == [0.8, 0.8]
    assert cal.lower[0].n == 4 and cal.upper[0].n == 4 and cal.lower[0].status == cal.upper[0].status == STATUS_OK
    # uncorrected baseline allows R <= 0.5 (2 of 4) -> 0.6 (illustrative difference only)
    assert empirical_lower_threshold(s, y, [0, 1], 0.5, grid) == 0.6


# 2 ------------------------------------------------------------------------------------------ monotonicity
def test_losses_monotone_over_grid():
    rng = np.random.default_rng(0)
    s = rng.random((40, 6)); s[rng.random(s.shape) < 0.2] = rng.choice([0.0, 0.5, 1.0])  # ties / boundaries
    y = (rng.random((40, 6)) < 0.4).astype(int)
    Lm, em = miss_losses(s, y, range(6), GRID)
    Lf, ef = fp_losses(s, y, range(6), GRID)
    assert (np.diff(Lm, axis=1) >= 0).all() and (Lm[:, 0] == 0).all()             # non-decreasing, 0 at lam=0
    assert (np.diff(Lm[:, ::-1], axis=1) <= 0).all()                               # non-increasing in theta=-lam
    assert (np.diff(Lf, axis=1) <= 0).all() and (Lf[:, -1] == 0).all()             # non-increasing, 0 at +inf
    assert Lm.min() >= 0 and Lm.max() <= 1 and Lf.min() >= 0 and Lf.max() <= 1


# 3 ------------------------------------------------------------------------------------------ theta = -lam
def test_theta_transform_equals_direct_max_formula():
    rng = np.random.default_rng(1)
    for _ in range(200):
        n, k, alpha = rng.integers(5, 40), rng.integers(1, 5), rng.choice([0.05, 0.1, 0.2, 0.3])
        s, y = rng.random((n, k)), (rng.random((n, k)) < 0.5).astype(int)
        L, e = miss_losses(s, y, range(k), COARSE)
        m = L.shape[0]
        direct = 0.0 if (m == 0 or 1 > alpha * (m + 1)) else \
            COARSE[np.flatnonzero(L.sum(0) + 1 <= alpha * (m + 1))[-1]]
        assert crc_lower_threshold(s, y, range(k), alpha, COARSE).value == direct


# 4 ------------------------------------------------------------------------------------------ boundaries
@pytest.mark.parametrize("alpha,n_min", [(0.20, 4), (0.10, 9), (0.05, 19)])
def test_insufficient_boundary_with_constructed_scores(alpha, n_min):
    c = GRID[GRID <= 0.9].max()                   # constructed: every present score is exactly a grid point
    lo = crc_lower_threshold(*_one_cat(pos=[c] * (n_min - 1)), [0], alpha)
    assert lo.status == STATUS_INSUFFICIENT and lo.value == 0.0 and lo.trivial
    lo = crc_lower_threshold(*_one_cat(pos=[c] * n_min), [0], alpha)
    assert lo.status == STATUS_OK and lo.value == c and not lo.trivial          # constructed to be non-trivial
    d = GRID[GRID >= 0.1].min()                   # constructed: every absent score is exactly a grid point
    hi = crc_upper_threshold(*_one_cat(neg=[d] * (n_min - 1)), [0], alpha)
    assert hi.status == STATUS_INSUFFICIENT and np.isinf(hi.value) and hi.trivial
    hi = crc_upper_threshold(*_one_cat(neg=[d] * n_min), [0], alpha)
    assert hi.status == STATUS_OK and hi.value == GRID[GRID > d].min() and not hi.trivial


def test_minimum_sample_size_does_not_guarantee_nontrivial_threshold():
    # n = 9 meets 1/(n+1) <= 0.1, but a present score of exactly 0.0 makes every lam > 0 infeasible
    lo = crc_lower_threshold(*_one_cat(pos=[0.0] + [0.9] * 8), [0], 0.10)
    assert lo.status == STATUS_OK and lo.trivial and lo.value == 0.0
    # n = 9 with an absent score of exactly 1.0: every finite lam has R_fp >= 1/9 -> infeasible -> +inf
    hi = crc_upper_threshold(*_one_cat(neg=[1.0] + [0.1] * 8), [0], 0.10)
    assert hi.status == STATUS_OK and hi.trivial and np.isinf(hi.value)
    # a single low present score with n = 9 still allows a (small) non-trivial threshold below it
    lo = crc_lower_threshold(*_one_cat(pos=[0.05] + [0.9] * 8), [0], 0.10)
    assert lo.value == GRID[GRID <= 0.05].max() and not lo.trivial


# 5 ------------------------------------------------------------------------------------------ empty sets
def test_no_examples_and_single_class_groups():
    s, y = np.array([[0.9], [0.8]]), np.array([[1], [1]])              # all present (Document Name-like)
    hi = crc_upper_threshold(s, y, [0], 0.1)
    assert hi.status == STATUS_NO_EXAMPLES and hi.n == 0 and np.isinf(hi.value)
    s, y = np.array([[0.1], [0.2]]), np.array([[0], [0]])              # all absent
    lo = crc_lower_threshold(s, y, [0], 0.1)
    assert lo.status == STATUS_NO_EXAMPLES and lo.n == 0 and lo.value == 0.0
    assert crc_index_nonincreasing(np.zeros((0, 5)), 0.1) == (4, STATUS_NO_EXAMPLES)


# 6 ------------------------------------------------------------------------------------------ 0, 1, +inf
def test_threshold_endpoints():
    s = np.array([[0.0, 1.0]])
    assert decide(s, 0.0, np.inf).tolist() == [[DEFER, DEFER]]          # trivial thresholds never decide
    assert decide(s, 0.0, 1.0).tolist() == [[DEFER, PRESENT]]           # s = 1.0 is PRESENT only if lam_hi <= 1
    assert decide(s, 1e-6, np.inf).tolist() == [[ABSENT, DEFER]]        # s = 0.0 ABSENT only if lam_lo > 0


# 7 ------------------------------------------------------------------------------------------ overlap
def test_overlap_handling_and_losses_never_increase():
    rng = np.random.default_rng(2)
    s, y = rng.random((300, 4)), (rng.random((300, 4)) < 0.5).astype(int)
    d = decide(s, 0.3, 0.7)                                              # lam_lo <= lam_hi: simple rule
    assert overlap_count(s, 0.3, 0.7) == 0
    assert (d == np.where(s >= 0.7, PRESENT, np.where(s < 0.3, ABSENT, DEFER))).all()
    lo, hi = 0.7, 0.3                                                    # lam_lo > lam_hi: overlap [0.3, 0.7)
    d = decide(s, lo, hi)
    ov = (s >= hi) & (s < lo)
    assert overlap_count(s, lo, hi) == ov.sum() > 0 and (d[ov] == DEFER).all()
    r = realized_losses(d, y, range(4))
    pos, neg = (y == 1).sum(1), (y == 0).sum(1)
    bound_miss = (((s < lo) & (y == 1)).sum(1))[pos > 0] / pos[pos > 0]
    bound_fp = (((s >= hi) & (y == 0)).sum(1))[neg > 0] / neg[neg > 0]
    assert (r["miss"] <= bound_miss + 1e-15).all() and (r["fp"] <= bound_fp + 1e-15).all()


# 8 ------------------------------------------------------------------------------------------ exactly one
def test_every_score_gets_exactly_one_decision():
    rng = np.random.default_rng(3)
    n = 100_000
    pool = np.array([0.0, 0.25, 0.5, 1.0])
    s = np.where(rng.random(n) < 0.3, rng.choice(pool, n), rng.random(n))
    lo = np.where(rng.random(n) < 0.3, rng.choice(pool, n), rng.random(n))
    hi = np.where(rng.random(n) < 0.3, rng.choice(np.append(pool, np.inf), n), rng.random(n))
    d = decide(s, lo, hi)
    assert set(np.unique(d)) <= {PRESENT, ABSENT, DEFER}
    assert not ((d == PRESENT) & (s < lo)).any() and not ((d == ABSENT) & (s >= hi)).any()
    assert ((d == PRESENT) == ((s >= hi) & ~(s < lo))).all() and ((d == ABSENT) == ((s < lo) & ~(s >= hi))).all()


# 9 ------------------------------------------------------------------------------------------ contract-level n
def test_sample_size_counts_contracts_not_units():
    s = np.array([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3]])
    y = np.array([[1, 0], [0, 0], [1, 1]])
    lo, hi = crc_lower_threshold(s, y, [0, 1], 0.5), crc_upper_threshold(s, y, [0, 1], 0.5)
    assert lo.n == 2 and hi.n == 2                       # eligible contracts only (row 1 has no present category)
    with pytest.raises(ValueError):
        crc_lower_threshold(s.ravel(), y.ravel(), [0], 0.1)          # unit-like 1-D input rejected
    with pytest.raises(ValueError):
        crc_lower_threshold(s[:, :, None], y[:, :, None], [0], 0.1)
    L, e = miss_losses(s, y, [0, 1], COARSE)
    assert L.shape[0] == 2 and e.tolist() == [True, False, True]


# 10 ----------------------------------------------------------------------------------------- exact validity
def _synthetic(rng, n, k, kind):
    y = (rng.random((n, k)) < 0.45).astype(int)
    if kind == "beta":
        s = np.where(y == 1, rng.beta(4, 2, (n, k)), rng.beta(2, 4, (n, k)))
    elif kind == "discrete":                                         # many exact ties
        s = np.where(y == 1, rng.choice([0.3, 0.6, 0.9, 1.0], (n, k)), rng.choice([0.0, 0.1, 0.3, 0.6], (n, k)))
    else:                                                            # overlapping uniform
        s = np.clip(rng.random((n, k)) + 0.2 * y, 0, 1)
    return s, y


@pytest.mark.parametrize("n", [4, 9, 20, 50])
def test_exact_leave_one_out_validity(n):
    """For a FIXED set of n+1 contracts, averaging the test loss over every choice of test contract (= exchangeable
    random split) must be <= alpha exactly: this is the CRC theorem without Monte Carlo error."""
    rng = np.random.default_rng(100 + n)
    for rep in range(42):
        k = 1 if rep % 2 else 5
        s, y = _synthetic(rng, n + 1, k, ("beta", "discrete", "uniform")[rep % 3])
        for alpha in (0.05, 0.10, 0.20):
            for err in ("miss", "fp"):
                losses = []
                for j in range(n + 1):
                    cal = np.arange(n + 1) != j
                    if err == "miss":
                        lam = crc_lower_threshold(s[cal], y[cal], range(k), alpha, COARSE).value
                        d = decide(s[j:j + 1], lam, np.inf)
                    else:
                        lam = crc_upper_threshold(s[cal], y[cal], range(k), alpha, COARSE).value
                        d = decide(s[j:j + 1], 0.0, lam)
                    losses.extend(realized_losses(d, y[j:j + 1], range(k))[err].tolist())
                if losses:                                   # eligible test contracts exist
                    assert np.mean(losses) <= alpha + 1e-12, (n, rep, alpha, err, np.mean(losses))


# 11 ----------------------------------------------------------------------------------------- Monte Carlo
@pytest.mark.parametrize("kind", ["beta", "discrete", "uniform"])
def test_monte_carlo_validity_iid(kind):
    rng = np.random.default_rng({"beta": 7, "discrete": 8, "uniform": 9}[kind])
    for alpha in (0.05, 0.10, 0.20):
        miss, fp = [], []
        for _ in range(1500):
            s, y = _synthetic(rng, 51, 3, kind)
            cal = calibrate(s[:50], y[:50], [[0, 1, 2]], alpha, alpha, COARSE)
            r = realized_losses(decide(s[50:], cal.lam_lo, cal.lam_hi), y[50:], range(3))
            miss.extend(r["miss"].tolist()); fp.extend(r["fp"].tolist())
        for v in (miss, fp):
            assert np.mean(v) <= alpha + 3 * np.std(v) / np.sqrt(len(v))


# 12 ----------------------------------------------------------------------------------------- illustration
def test_constructed_example_where_correction_matters():
    """ILLUSTRATIVE only (not a universal comparison): one category, n = 10 continuous positives, alpha = 0.1.
    Uncorrected thresholding tolerates 1 miss in 10 -> lam at the 2nd order statistic -> risk ~ 2/11 > alpha.
    CRC needs (10/11) R + 1/11 <= 0.1 -> R = 0 -> lam at/below the minimum -> risk <= 1/11."""
    rng = np.random.default_rng(12)
    unc, crc = [], []
    for _ in range(10_000):
        s, y = _one_cat(pos=rng.random(11))
        unc.append(float(s[10, 0] < empirical_lower_threshold(s[:10], y[:10], [0], 0.1)))
        crc.append(float(s[10, 0] < crc_lower_threshold(s[:10], y[:10], [0], 0.1).value))
    se = 0.5 / np.sqrt(len(unc))
    assert abs(np.mean(unc) - 2 / 11) < 4 * se and np.mean(unc) > 0.1 + 4 * se
    assert np.mean(crc) <= 1 / 11 + 4 * se and np.mean(crc) <= 0.1


# 13 ----------------------------------------------------------------------------------------- splits
def test_contract_split():
    a1, b1 = contract_split(151, 75, np.random.default_rng(5))
    a2, b2 = contract_split(151, 75, np.random.default_rng(5))
    a3, _ = contract_split(151, 75, np.random.default_rng(6))
    assert len(a1) == 75 and len(b1) == 76 and not set(a1) & set(b1) and set(a1) | set(b1) == set(range(151))
    assert (a1 == a2).all() and (b1 == b2).all() and not np.array_equal(a1, a3)
    with pytest.raises(ValueError):
        contract_split(10, 10, np.random.default_rng(0))


def test_input_validation():
    with pytest.raises(ValueError):
        calibrate(np.array([[0.5, 0.5]]), np.array([[1, 0]]), [[0]], 0.1, 0.1)          # not a partition
    with pytest.raises(ValueError):
        calibrate(np.array([[1.5]]), np.array([[1]]), [[0]], 0.1, 0.1)                  # score outside [0, 1]
    with pytest.raises(ValueError):
        crc_lower_threshold(np.array([[0.5]]), np.array([[1]]), [0], 1.0)               # alpha outside (0, 1)
