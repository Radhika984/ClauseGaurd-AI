"""Tests for Phase 5 pooled calibration. Synthetic data unless a test says otherwise (real-data tests skip if the
Phase 3 contract table is absent)."""
import json
from pathlib import Path

import numpy as np
import pytest

from backend.calibration import crc
from backend.calibration.pooling import (ALPHAS, FLAG, NOT_ASSESSABLE, PASS, POOL_CODES, STRATEGIES,
                                         calibrate_multi_alpha, category_summary, cluster_subset_size,
                                         clustered_groups, diagnostic, evaluate_decisions, marginal_groups,
                                         per_category_groups, prevalence_groups, run_config, s4_subdivide,
                                         split_indices, strategy_summary, thresholds_per_category, unique_support)

COARSE = np.unique(np.concatenate([[0.0], np.linspace(0, 1, 201), [np.inf]]))
TABLE = Path(__file__).resolve().parents[1] / "artifacts" / "conformal" / "contract_table.npz"
real = pytest.mark.skipif(not TABLE.exists(), reason="Phase 3 contract table not available")


def synth(rng, n, k, p=0.45):
    y = (rng.random((n, k)) < p).astype(int)
    s = np.clip(np.where(y == 1, rng.beta(4, 2, (n, k)), rng.beta(2, 4, (n, k))), 0, 1)
    return s, y


def fake_table(rng, n=30, k=6):
    s, y = synth(rng, n, k)
    return {"contract_id": np.array([f"c{i}" for i in range(n)]), "categories": np.array([f"cat{j}" for j in range(k)]),
            "score_legal_bert": s.astype(np.float32), "score_tfidf": s.astype(np.float32), "y": y.astype(np.int8),
            "in_g4": np.arange(n) < n // 2, "in_test": np.arange(n) >= n // 2}


# 1 ------------------------------------------------------------------------------------------ partitions
def test_partitions_and_prevalence_band_sizes():
    assert marginal_groups(41) == [list(range(41))]
    assert per_category_groups(41) == [[k] for k in range(41)]
    rng = np.random.default_rng(0)
    y = (rng.random((359, 41)) < rng.random(41)).astype(int)
    bands = prevalence_groups(y)
    assert [len(b) for b in bands] == [10, 10, 10, 11]
    assert crc.check_partition(bands, 41) and bands == prevalence_groups(y.copy())          # deterministic
    prev = y.mean(0)
    assert min(prev[bands[0]]) >= max(prev[bands[1]]) and min(prev[bands[2]]) >= max(prev[bands[3]])


def test_prevalence_ties_broken_by_column_order():
    y = np.zeros((4, 8), dtype=int)                       # all prevalences tied at 0
    assert prevalence_groups(y) == [[0, 1], [2, 3], [4, 5], [6, 7]]


# 2 ------------------------------------------------------------------------------------------ S3 uses training only
def test_prevalence_groups_depend_on_training_labels_only():
    rng = np.random.default_rng(1)
    train = (rng.random((100, 12)) < rng.random(12)).astype(int)
    before = prevalence_groups(train)
    _ = synth(rng, 50, 12)                                # "evaluation" data changes nothing: not an input
    assert prevalence_groups(train) == before
    with pytest.raises(ValueError):
        prevalence_groups(np.array([0.5, 0.2]))


@real
def test_real_prevalence_bands_match_approved_membership():
    from backend.calibration.presence_data import cuad_presence_labels
    root = TABLE.parents[2]
    t = np.load(TABLE)
    cats = [str(c) for c in t["categories"]]
    train = json.loads((root / "artifacts" / "splits.json").read_text())["splits"]["train"]
    ym = cuad_presence_labels(root / "data" / "raw" / "CUADv1.json", cats)
    bands = [{cats[k] for k in b} for b in prevalence_groups(np.stack([ym[c] for c in train]))]
    assert {"Document Name", "Parties", "Audit Rights", "Cap On Liability"} <= bands[0]
    assert {"Source Code Escrow", "Price Restrictions", "Liquidated Damages", "Third Party Beneficiary"} <= bands[3]
    assert [len(b) for b in bands] == [10, 10, 10, 11]


# 3-5 ---------------------------------------------------------------------------------------- S4
def test_s4_subset_sizes_and_disjointness():
    assert [cluster_subset_size(n) for n in (75, 28, 37)] == [30, 11, 15]
    for pool, n in (("primary", 151), ("g4_only", 57), ("test_only", 75)):
        cal, test = split_indices(n, pool, 3)
        k, cp, seed = s4_subdivide(cal, pool, 3)
        assert (len(k), len(cp)) == {151: (30, 45), 57: (11, 17), 75: (15, 22)}[n]
        assert not set(k) & set(cp) and set(k) | set(cp) == set(cal) and not set(k) & set(test)
        k2, cp2, seed2 = s4_subdivide(cal, pool, 3)
        assert (k == k2).all() and (cp == cp2).all() and seed == seed2


def test_s4_partition_depends_only_on_k():
    rng = np.random.default_rng(2)
    s, y = synth(rng, 60, 8)
    k_idx = np.arange(25)
    g1, n1 = clustered_groups(s[k_idx], y[k_idx], 7)
    s2, y2 = s.copy(), y.copy()
    s2[25:], y2[25:] = synth(rng, 35, 8)                  # change everything outside K
    g2, n2 = clustered_groups(s2[k_idx], y2[k_idx], 7)
    assert g1 == g2 and n1 == n2 and crc.check_partition(g1, 8)


def test_s4_null_group_rules_and_edge_cases():
    rng = np.random.default_rng(3)
    s, y = synth(rng, 30, 6)
    y[:, 0] = 1                                           # always present (Document Name-like) -> NULL
    y[:, 1] = 0; y[:3, 1] = 1                             # only 3 present (< 5) -> NULL
    g, n = clustered_groups(s, y, 1)
    assert n[-1] == "NULL" and {0, 1} <= set(g[-1]) and all(x.startswith("C") for x in n[:-1])
    # all categories ineligible -> one NULL group == marginal partition
    g, n = clustered_groups(s[:4], y[:4], 1)
    assert n == ["NULL"] and g == [list(range(6))]
    # no NULL when every category has >= 5 present and >= 5 absent
    yy = np.tile(np.array([[1] * 6, [0] * 6]), (10, 1))
    g, n = clustered_groups(rng.random((20, 6)), yy, 1)
    assert "NULL" not in n and len(n) == 4
    # exactly one eligible category -> a single-category cluster
    y1 = np.ones((20, 3), dtype=int); y1[:10, 2] = 0
    g, n = clustered_groups(rng.random((20, 3)), y1, 1)
    assert n == ["C1", "NULL"] and g == [[2], [0, 1]]
    # NULL is calibrated as its own group with its own thresholds / statuses
    s3, y3 = synth(rng, 40, 6); y3[:, 0] = 1
    g, n = clustered_groups(s3[:20], y3[:20], 5)
    cals = calibrate_multi_alpha(s3[20:], y3[20:], g, ALPHAS, COARSE)
    null = cals[n.index("NULL")]
    assert null.members == g[-1] and set(null.lower) == set(ALPHAS) and all(r.n >= 0 for r in null.upper.values())


def test_s4_stable_label_ordering():
    rng = np.random.default_rng(4)
    s, y = synth(rng, 80, 10)
    s[:, :3] *= 0.2                                       # low-scoring categories -> lowest median present score
    g, n = clustered_groups(s, y, 11)
    from backend.calibration.pooling import category_embedding, MEDIAN_PRESENT_FEATURE
    emb, ok = category_embedding(s, y)
    centers = [emb[grp][:, MEDIAN_PRESENT_FEATURE].mean() for grp, lab in zip(g, n) if lab != "NULL"]
    assert centers == sorted(centers)                     # C1..Cj by centroid 50th-percentile present score
    assert clustered_groups(s, y, 11) == (g, n)           # deterministic


# 6 ------------------------------------------------------------------------------------------ multi-alpha == crc
def _assert_same(s, y, groups, grid=None):
    cals = calibrate_multi_alpha(s, y, groups, ALPHAS, grid)
    for a in ALPHAS:
        ref = crc.calibrate(s, y, groups, a, a, grid)
        lo, hi = thresholds_per_category(cals, s.shape[1], a)
        assert np.array_equal(lo, ref.lam_lo) and np.array_equal(hi, ref.lam_hi)
        for c, rl, ru in zip(cals, ref.lower, ref.upper):
            assert c.lower[a] == rl and c.upper[a] == ru


def test_multi_alpha_equals_crc_calibrate_synthetic():
    rng = np.random.default_rng(5)
    for _ in range(20):
        s, y = synth(rng, int(rng.integers(5, 60)), 6)
        for groups in (marginal_groups(6), per_category_groups(6), [[0, 3], [1, 2, 4], [5]]):
            _assert_same(s, y, groups, COARSE)


@real
def test_multi_alpha_equals_crc_calibrate_real_splits():
    t = np.load(TABLE)
    from backend.calibration.presence_data import cuad_presence_labels  # noqa: F401  (labels not needed here)
    bands = prevalence_groups((np.random.default_rng(0).random((50, 41)) < 0.3).astype(int))
    for pool, mask in (("primary", np.ones(151, bool)), ("g4_only", t["in_g4"]), ("test_only", t["in_test"])):
        s, y = t["score_legal_bert"][mask].astype(float), t["y"][mask]
        for r in range(20):
            cal, _ = split_indices(len(s), pool, r)
            k, cp, seed = s4_subdivide(cal, pool, r)
            g4, _ = clustered_groups(s[k], y[k], seed)
            for groups, rows in ((marginal_groups(41), cal), (per_category_groups(41), cal), (bands, cal), (g4, cp)):
                _assert_same(s[rows], y[rows], groups)


# 7 ------------------------------------------------------------------------------------------ paired splits
def test_paired_splits_identical_and_sized():
    for pool, n, sizes in (("primary", 151, (75, 76)), ("g4_only", 57, (28, 29)), ("test_only", 75, (37, 38))):
        a, b = split_indices(n, pool, 9)
        a2, b2 = split_indices(n, pool, 9)
        assert (len(a), len(b)) == sizes and (a == a2).all() and (b == b2).all() and not set(a) & set(b)
        assert not np.array_equal(a, split_indices(n, pool, 10)[0])
    assert len(set(POOL_CODES.values())) == 3


# 8 ------------------------------------------------------------------------------------------ unique support
def test_unique_support_independent_of_number_of_splits():
    t = fake_table(np.random.default_rng(6))
    bands = prevalence_groups(t["y"])
    r1 = run_config("legal_bert", "primary", t, bands, n_splits=3, grid=COARSE)
    r2 = run_config("legal_bert", "primary", t, bands, n_splits=9, grid=COARSE)
    for key in r1:
        assert all(np.array_equal(r1[key].support[x], r2[key].support[x]) for x in ("present", "absent"))
    assert np.array_equal(unique_support(t["y"])["present"], t["y"].sum(0))


# 9 ------------------------------------------------------------------------------------------ metric arithmetic
def test_evaluate_decisions_hand_example():
    s = np.array([[0.9, 0.2], [0.1, 0.8], [0.5, 0.5]])
    y = np.array([[1, 0], [1, 0], [0, 0]])
    ev = evaluate_decisions(s, y, np.array([0.3, 0.3]), np.array([0.7, 0.7]), [[0, 1]])
    g = ev["per_group"][0]
    assert g["risk_miss"] == 0.5 and g["risk_fp"] == pytest.approx(1 / 3)      # contract 3 ineligible for miss
    assert g["defer"] == pytest.approx(2 / 6) and g["present"] == pytest.approx(2 / 6)
    c = ev["category"]
    assert c["miss_err"].tolist() == [1, 0] and c["miss_elig"].tolist() == [2, 0]
    assert c["fp_err"].tolist() == [0, 1] and c["fp_elig"].tolist() == [1, 3]
    ev2 = evaluate_decisions(s, y, np.array([0.3, 0.3]), np.array([0.7, 0.7]), [[1]])
    assert np.isnan(ev2["per_group"][0]["risk_miss"])                         # no eligible test contract


def test_diagnostic_statuses():
    assert diagnostic([0.1] * 50, 0.1)["status"] == PASS
    assert diagnostic([0.5] * 50, 0.1)["status"] == FLAG
    assert diagnostic([np.nan, 0.05], 0.1)["status"] == NOT_ASSESSABLE
    d = diagnostic([0.0, 0.2, np.nan, 0.1], 0.1)
    assert d["n"] == 3 and d["mean"] == pytest.approx(0.1) and d["status"] == PASS


def test_summaries_inclusion_rule_insufficiency_and_membership():
    t = fake_table(np.random.default_rng(7))
    bands = prevalence_groups(t["y"])
    recs = run_config("legal_bert", "primary", t, bands, n_splits=6, grid=COARSE)
    for (a, st), rec in recs.items():
        sm = strategy_summary(rec, a, bands)
        assert sm["in_comparison"] == (sm["flagged"] == 0)
        cs = category_summary(rec)
        assert ((cs["trivial_lo_freq"] >= 0) & (cs["trivial_lo_freq"] <= 1)).all()
        assert (cs["insufficient_lo"] == (cs["trivial_lo_freq"] >= 0.5)).all()
        total = sum(rec.membership.values())
        assert (total == rec.n_splits).all()                                  # each category in one group per split
    assert set(st for _, st in recs) == set(STRATEGIES)


# 10 ----------------------------------------------------------------------------------------- validity
def _loo_group_means(s, y, groups, alpha):
    """Exact leave-one-out average per group and error (fixed groups)."""
    n = len(s)
    losses = {}
    for j in range(n):
        keep = np.arange(n) != j
        cals = calibrate_multi_alpha(s[keep], y[keep], groups, [alpha], COARSE)     # full partition, fixed
        for gi, (g, c) in enumerate(zip(groups, cals)):
            for err, lo, hi in (("miss", c.lower[alpha].value, np.inf), ("fp", 0.0, c.upper[alpha].value)):
                r = crc.realized_losses(crc.decide(s[j:j + 1], lo, hi), y[j:j + 1], g)[err]
                losses.setdefault((gi, err), []).extend(r.tolist())
    return {key: float(np.mean(v)) for key, v in losses.items() if v}


@pytest.mark.parametrize("strategy", ["S1", "S2", "S3"])
def test_exact_loo_validity_fixed_groups(strategy):
    rng = np.random.default_rng({"S1": 10, "S2": 11, "S3": 12}[strategy])
    for _ in range(8):
        s, y = synth(rng, 21, 6)
        groups = {"S1": marginal_groups(6), "S2": per_category_groups(6),
                  "S3": prevalence_groups((rng.random((80, 6)) < rng.random(6)).astype(int), 3)}[strategy]
        for a in ALPHAS:
            assert all(v <= a + 1e-12 for v in _loo_group_means(s, y, groups, a).values())


def test_exact_loo_validity_s4_conditional_on_fixed_k():
    rng = np.random.default_rng(13)
    for _ in range(6):
        s, y = synth(rng, 46, 6)
        y[:, 0] = 1                                                           # forces a NULL group
        groups, names = clustered_groups(s[:20], y[:20], 3)                   # K = first 20 contracts, then fixed
        assert "NULL" in names
        for a in ALPHAS:                                                      # LOO over C' u T = remaining 26
            assert all(v <= a + 1e-12 for v in _loo_group_means(s[20:], y[20:], groups, a).values())


def test_monte_carlo_validity_s4_random_k():
    rng = np.random.default_rng(14)
    a = 0.10
    per_label = {}
    for _ in range(600):
        s, y = synth(rng, 41, 5)
        groups, names = clustered_groups(s[:15], y[:15], int(rng.integers(1 << 30)))
        cals = calibrate_multi_alpha(s[15:40], y[15:40], groups, [a], COARSE)
        lo, hi = thresholds_per_category(cals, 5, a)
        d = crc.decide(s[40:], lo, hi)
        for lab, g in zip(names, groups):
            r = crc.realized_losses(d, y[40:], g)
            for err in ("miss", "fp"):
                per_label.setdefault((lab, err), []).extend(r[err].tolist())
    for (lab, err), v in per_label.items():
        if len(v) >= 30:
            assert np.mean(v) <= a + 3 * np.std(v) / np.sqrt(len(v)), (lab, err, np.mean(v))
