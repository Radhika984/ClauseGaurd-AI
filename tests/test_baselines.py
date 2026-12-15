"""Tests for Phase 6 baselines (B0 fixed 0.5, B1 uncorrected empirical) alongside unchanged CRC.
Synthetic data unless stated; real-data tests skip if the Phase 3 contract table is absent."""
from pathlib import Path

import numpy as np
import pytest

from backend.calibration import crc
from backend.calibration.baselines import (B0_KEY, LABEL, METHODS, b0_decisions, calibrate_crc_and_empirical,
                                           format_method_row, method_summary, run_config_with_baselines, split_stats)
from backend.calibration.pooling import (ALPHAS, STRATEGIES, calibrate_multi_alpha, clustered_groups, marginal_groups,
                                         per_category_groups, prevalence_groups, run_config, s4_subdivide, split_indices)

COARSE = np.unique(np.concatenate([[0.0], np.linspace(0, 1, 201), [np.inf]]))
TABLE = Path(__file__).resolve().parents[1] / "artifacts" / "conformal" / "contract_table.npz"
real = pytest.mark.skipif(not TABLE.exists(), reason="Phase 3 contract table not available")


def synth(rng, n, k, p=0.45):
    y = (rng.random((n, k)) < p).astype(int)
    return np.clip(np.where(y == 1, rng.beta(4, 2, (n, k)), rng.beta(2, 4, (n, k))), 0, 1), y


def fake_table(rng, n=30, k=6):
    s, y = synth(rng, n, k)
    return {"contract_id": np.array([f"c{i}" for i in range(n)]), "categories": np.array([f"cat{j}" for j in range(k)]),
            "score_legal_bert": s.astype(np.float32), "score_tfidf": s.astype(np.float32), "y": y.astype(np.int8),
            "in_g4": np.arange(n) < n // 2, "in_test": np.arange(n) >= n // 2}


# 1 ------------------------------------------------------------------------------------------ B0
def test_b0_fixed_rule_no_defer_and_boundaries():
    s = np.array([[0.0, 0.4999, 0.5, 0.5001, 1.0]])
    d = b0_decisions(s)
    assert d.tolist() == [[crc.ABSENT, crc.ABSENT, crc.PRESENT, crc.PRESENT, crc.PRESENT]]
    rng = np.random.default_rng(0)
    s = rng.random((500, 7)); s[rng.random(s.shape) < 0.1] = 0.5
    d = b0_decisions(s)
    assert not (d == crc.DEFER).any() and np.array_equal(d, crc.decide(s, 0.5, 0.5))
    assert ((d == crc.PRESENT) == (s >= 0.5)).all()


# 2 ------------------------------------------------------------------------------------------ B1 == crc.empirical_*
def test_b1_equals_crc_empirical_functions():
    rng = np.random.default_rng(1)
    for _ in range(25):
        n = int(rng.integers(1, 50))
        s, y = synth(rng, n, 6)
        for groups in (marginal_groups(6), per_category_groups(6), [[0, 3], [1, 2, 4], [5]]):
            _, b1 = calibrate_crc_and_empirical(s, y, groups, ALPHAS, COARSE)
            for g, c in zip(groups, b1):
                for a in ALPHAS:
                    assert c.lower[a].value == crc.empirical_lower_threshold(s, y, g, a, COARSE)
                    assert c.upper[a].value == crc.empirical_upper_threshold(s, y, g, a, COARSE)
                    assert c.lower[a].status != crc.STATUS_INSUFFICIENT and c.upper[a].status != crc.STATUS_INSUFFICIENT


def test_b1_statuses_and_small_n():
    s, y = np.array([[0.9], [0.8]]), np.array([[1], [1]])
    _, b1 = calibrate_crc_and_empirical(s, y, [[0]], [0.10])
    lo, hi = b1[0].lower[0.10], b1[0].upper[0.10]
    assert hi.status == crc.STATUS_NO_EXAMPLES and np.isinf(hi.value) and hi.trivial
    assert lo.status == crc.STATUS_OK and lo.n == 2 and not lo.trivial and lo.value > 0     # B1 acts on n = 2
    crc_cals, _ = calibrate_crc_and_empirical(s, y, [[0]], [0.10])
    assert crc_cals[0].lower[0.10].status == crc.STATUS_INSUFFICIENT and crc_cals[0].lower[0.10].value == 0.0


# 3 ------------------------------------------------------------------------------------------ CRC part unchanged
def test_crc_part_equals_pooling_and_crc_calibrate():
    rng = np.random.default_rng(2)
    for _ in range(20):
        s, y = synth(rng, int(rng.integers(3, 60)), 6)
        for groups in (marginal_groups(6), per_category_groups(6), [[0, 5], [1, 2, 3, 4]]):
            mine, _ = calibrate_crc_and_empirical(s, y, groups, ALPHAS, COARSE)
            ref = calibrate_multi_alpha(s, y, groups, ALPHAS, COARSE)
            for a in ALPHAS:
                cal = crc.calibrate(s, y, groups, a, a, COARSE)
                for m, r, lo, hi in zip(mine, ref, cal.lower, cal.upper):
                    assert m.lower[a] == r.lower[a] == lo and m.upper[a] == r.upper[a] == hi


# 4 ------------------------------------------------------------------------------------------ same inputs / B0 vs K
def test_crc_and_b1_share_groups_and_b0_independent_of_grouping():
    t = fake_table(np.random.default_rng(3))
    bands = prevalence_groups(t["y"])
    recs = run_config_with_baselines("legal_bert", "primary", t, bands, n_splits=5, grid=COARSE)
    for a in ALPHAS:
        for st in STRATEGIES:
            crc_r, b1_r = recs[("CRC", a, st)], recs[("B1", a, st)]
            assert set(crc_r.groups) == set(b1_r.groups)
            for name in crc_r.groups:
                assert crc_r.groups[name]["members"] == b1_r.groups[name]["members"]
                assert crc_r.groups[name]["n_m"] == b1_r.groups[name]["n_m"]          # same calibration contracts
    b0 = [recs[("B0", B0_KEY, st)] for st in STRATEGIES]
    for key in ("miss_err", "fp_err", "defer", "present", "absent"):                     # K only changes reporting
        assert all(np.array_equal(b0[0].cat[key], r.cat[key]) for r in b0[1:])
    assert all(np.mean(r.overall["defer"]) == 0.0 for r in b0)
    b0_keys = [k for k in recs if k[0] == "B0"]
    assert sorted(k[2] for k in b0_keys) == sorted(STRATEGIES) and all(k[1] is B0_KEY for k in b0_keys)  # once, no alpha


@real
def test_s4_subsets_identical_for_crc_and_b1_real():
    t = np.load(TABLE)
    s, y = t["score_legal_bert"].astype(float), t["y"]
    for r in range(3):
        cal, _ = split_indices(151, "primary", r)
        k, cp, seed = s4_subdivide(cal, "primary", r)
        g, _ = clustered_groups(s[k], y[k], seed)
        crc_c, b1_c = calibrate_crc_and_empirical(s[cp], y[cp], g, ALPHAS)
        assert [c.members for c in crc_c] == [c.members for c in b1_c] == g


# 5 ------------------------------------------------------------------------------------------ Phase 5 reproduced
@real
def test_crc_records_reproduce_phase5_exactly():
    from backend.calibration.presence_data import load_contract_table
    t = load_contract_table()
    bands = prevalence_groups((np.random.default_rng(0).random((60, 41)) < 0.3).astype(int))
    for model, pool in (("legal_bert", "primary"), ("legal_bert", "g4_only"), ("legal_bert", "test_only"),
                        ("tfidf", "primary")):
        p5 = run_config(model, pool, t, bands, n_splits=3)
        p6 = run_config_with_baselines(model, pool, t, bands, n_splits=3)
        for a in ALPHAS:
            for st in STRATEGIES:
                r5, r6 = p5[(a, st)], p6[("CRC", a, st)]
                assert set(r5.groups) == set(r6.groups)
                for name in r5.groups:
                    for key, v in r5.groups[name].items():
                        w = r6.groups[name][key]
                        if key in ("risk_miss", "risk_fp", "defer", "present", "absent", "lam_lo", "lam_hi"):
                            assert np.array_equal(np.asarray(v, float), np.asarray(w, float), equal_nan=True), key
                        else:
                            assert list(v) == list(w), key
                for key in r5.cat:
                    assert np.array_equal(r5.cat[key], r6.cat[key])
                assert r5.overall == r6.overall


# 6 ------------------------------------------------------------------------------------------ statistics
def test_split_stats_hand_example():
    v = [0.0, 0.1, 0.2, np.nan, 0.1]
    st = split_stats(v, 0.1, "B1")
    assert st["n"] == 4 and st["mean"] == pytest.approx(0.1)
    assert st["exceed"] == pytest.approx(0.25)                    # strictly greater than alpha: only 0.2
    assert st["p95"] == pytest.approx(np.percentile([0.0, 0.1, 0.2, 0.1], 95))
    assert st["status"] is None and split_stats(v, 0.1, "CRC")["status"] == "passes_simulation_diagnostic"
    assert split_stats([np.nan], 0.1, "CRC")["n"] == 0


# 7 ------------------------------------------------------------------------------------------ labelling
def test_only_crc_rows_carry_diagnostic_status():
    t = fake_table(np.random.default_rng(4))
    bands = prevalence_groups(t["y"])
    recs = run_config_with_baselines("legal_bert", "primary", t, bands, n_splits=4, grid=COARSE)
    cats = [str(c) for c in t["categories"]]
    for m in METHODS:
        rec = recs[(m, B0_KEY if m == "B0" else 0.10, "S1_marginal")]
        row = format_method_row(m, method_summary(rec, 0.10, m, bands), 0.10, cats, len(bands))
        assert LABEL[m] in row
        has_diag = "[pass]" in row or "[FLAG]" in row or "[n/a]" in row
        assert has_diag == (m == "CRC")
        if m != "CRC":
            assert "no guarantee" in row or "no finite-sample guarantee" in row


# 8 ------------------------------------------------------------------------------------------ illustration
def test_constructed_example_b1_vs_crc():
    """ILLUSTRATIVE only: n = 10 continuous positives, alpha = 0.1 -> B1 ~ 2/11, CRC <= 1/11."""
    rng = np.random.default_rng(12)
    b1_miss, crc_miss = [], []
    for _ in range(4000):
        s = rng.random(11).reshape(-1, 1); y = np.ones_like(s, dtype=int)
        c, e = calibrate_crc_and_empirical(s[:10], y[:10], [[0]], [0.1])
        crc_miss.append(float(s[10, 0] < c[0].lower[0.1].value)); b1_miss.append(float(s[10, 0] < e[0].lower[0.1].value))
    se = 0.5 / np.sqrt(4000)
    assert abs(np.mean(b1_miss) - 2 / 11) < 4 * se and np.mean(crc_miss) <= 0.1 + 4 * se
