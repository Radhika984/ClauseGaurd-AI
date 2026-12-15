"""Phase 6: CRC strategies S1-S4 vs two baselines, on the Phase 5 paired splits (terminal output only).

Methods
  CRC  Phase 4/5 conformal risk control (unchanged). FORMAL guarantee: per group and per error, expected realized
       loss <= alpha under contract exchangeability (S4: conditional on the clustering subset K).
  B1   Uncorrected empirical thresholding -- NON-CONFORMAL, NO finite-sample guarantee. Same groups, calibration
       contracts (S4: same K / C'), losses, grid and three-way rule as CRC, but
         lam_lo = max{lam : R_miss(lam) <= alpha},  lam_hi = min{lam : R_fp(lam) <= alpha}
       (no (n+1) correction; identical comparison to crc.empirical_*). No `insufficient` status: with n >= 1 a
       threshold is always set; n = 0 -> trivial threshold, status `no_examples`.
  B0   Fixed 0.5 cut -- ordinary classification, NO calibration, NO guarantee: PRESENT if score >= 0.5, else
       ABSENT, never DEFER (crc.decide(s, 0.5, 0.5)). Alpha-independent: computed once per model/pool/split and
       shown beside each alpha as SHARED results. Under S1-S4 groupings (S4: K defines REPORTING groups only;
       K never calibrates or alters B0 decisions).
       Relation to production: with softmax scores at most one category can exceed 0.5 in a unit, so
       "max over units of P(k) >= 0.5" equals "some unit has top-1 label k with confidence >= 0.5" (ClauseAgent's
       provisional rule) -- EXCEPT exact ties: if two categories both have probability exactly 0.5 in a unit,
       B0 may mark both PRESENT while production argmax selects only one.

Descriptive statistics (95th percentile, share of splits above alpha, category-level rates) apply to all methods;
CRC does not promise per-split control. The 2-SE simulation diagnostic is shown for CRC only.

    python -m backend.calibration.baselines        # pre-registered 1,000 paired splits, all configurations
"""
from __future__ import annotations

import argparse
import json
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from backend.calibration import crc
from backend.calibration.pooling import (ALPHAS, CAVEATS, EVAL_CONFIGS, MIN_UNIQUE_SUPPORT, N_SPLITS, PRIMARY_ALPHA,
                                         STRATEGIES, GroupCalibration, StrategyRecord, category_summary,
                                         clustered_groups, diagnostic, evaluate_decisions, marginal_groups,
                                         per_category_groups, prevalence_groups, s4_subdivide, split_indices,
                                         thresholds_per_category, unique_support)
from backend.calibration.presence_data import cuad_presence_labels, load_contract_table
from backend.config import get_settings

METHODS = ("CRC", "B1", "B0")
B0_THRESHOLD = 0.5
B0_KEY = None                      # B0 records are keyed without alpha (alpha-independent)
STATUS_FIXED = "fixed_threshold"
LABEL = {"CRC": "CRC (formal per-group expectation guarantee)",
         "B1": "B1 EMPIRICAL (no finite-sample guarantee)",
         "B0": "B0 FIXED 0.5 (no guarantee; shared, alpha-independent)"}


# --------------------------------------------------------------------------- thresholds
def calibrate_crc_and_empirical(scores, y, groups: Sequence[Sequence[int]], alphas: Sequence[float],
                                grid: Optional[np.ndarray] = None) -> Tuple[List[GroupCalibration], List[GroupCalibration]]:
    """CRC and B1 thresholds from ONE computation of each group's loss matrices (public crc functions).

    CRC part = pooling.calibrate_multi_alpha; B1 part = crc.empirical_lower/upper_threshold (tested equal)."""
    s, t = crc._validate(scores, y)
    parts = crc.check_partition(groups, s.shape[1])
    lam = crc.default_grid() if grid is None else np.asarray(grid, dtype=np.float64)
    out_crc, out_b1 = [], []
    for g in parts:
        lm, em = crc.miss_losses(s, t, g, lam)
        lf, ef = crc.fp_losses(s, t, g, lam)
        n_m, n_f = int(em.sum()), int(ef.sum())
        c_lo, c_hi, e_lo, e_hi = {}, {}, {}, {}
        for a in alphas:
            j, st = crc.crc_index_nonincreasing(lm[:, ::-1], a)
            v = float(lam[::-1][j]); c_lo[a] = crc.ThresholdResult(v, n_m, st, v == 0.0, a)
            j, st = crc.crc_index_nonincreasing(lf, a)
            v = float(lam[j]); c_hi[a] = crc.ThresholdResult(v, n_f, st, bool(np.isinf(v)), a)
            if lm.shape[0] == 0:
                v, st = 0.0, crc.STATUS_NO_EXAMPLES
            else:
                v, st = float(lam[np.flatnonzero(lm.mean(axis=0) <= a)[-1]]), crc.STATUS_OK
            e_lo[a] = crc.ThresholdResult(v, n_m, st, v == 0.0, a)
            if lf.shape[0] == 0:
                v, st = float(np.inf), crc.STATUS_NO_EXAMPLES
            else:
                v, st = float(lam[np.flatnonzero(lf.mean(axis=0) <= a)[0]]), crc.STATUS_OK
            e_hi[a] = crc.ThresholdResult(v, n_f, st, bool(np.isinf(v)), a)
        out_crc.append(GroupCalibration(list(g), c_lo, c_hi))
        out_b1.append(GroupCalibration(list(g), e_lo, e_hi))
    return out_crc, out_b1


def b0_decisions(scores) -> np.ndarray:
    """PRESENT if score >= 0.5 else ABSENT; never DEFER."""
    return crc.decide(scores, B0_THRESHOLD, B0_THRESHOLD)


def b0_calibrations(groups: Sequence[Sequence[int]]) -> List[GroupCalibration]:
    """Placeholder records so B0 fits StrategyRecord; no calibration data is used."""
    r = crc.ThresholdResult(B0_THRESHOLD, 0, STATUS_FIXED, False, None)          # type: ignore[arg-type]
    return [GroupCalibration(list(g), {B0_KEY: r}, {B0_KEY: r}) for g in groups]


# --------------------------------------------------------------------------- paired run
def run_config_with_baselines(model: str, pool: str, table: Dict, s3_groups: List[List[int]],
                              n_splits: int = N_SPLITS, grid: Optional[np.ndarray] = None) -> Dict:
    """Phase 5 split loop (same seeds, subdivisions, groupings) with CRC, B1 and B0. Nothing is written."""
    mask = {"primary": np.ones(len(table["contract_id"]), bool), "g4_only": table["in_g4"],
            "test_only": table["in_test"]}[pool]
    s_all, y_all = table[f"score_{model}"][mask].astype(np.float64), table["y"][mask].astype(np.int8)
    n_cat = s_all.shape[1]
    grid = crc.default_grid() if grid is None else grid
    recs = {(m, a, st): StrategyRecord(n_cat) for m in ("CRC", "B1") for a in ALPHAS for st in STRATEGIES}
    recs.update({("B0", B0_KEY, st): StrategyRecord(n_cat) for st in STRATEGIES})
    fixed = {"S1_marginal": (marginal_groups(n_cat), ["ALL"]),
             "S2_per_category": (per_category_groups(n_cat), [str(c) for c in table["categories"]]),
             "S3_prevalence": (s3_groups, [f"B{i + 1}" for i in range(len(s3_groups))])}
    half = np.full(n_cat, B0_THRESHOLD)
    for r in range(n_splits):
        cal, test = split_indices(len(s_all), pool, r)
        plans = {st: (groups, names, cal) for st, (groups, names) in fixed.items()}
        k_idx, c_prime, km_seed = s4_subdivide(cal, pool, r)
        g4, n4 = clustered_groups(s_all[k_idx], y_all[k_idx], km_seed)
        plans["S4_clustered"] = (g4, n4, c_prime)
        st_test, yt = s_all[test], y_all[test]
        for st, (groups, names, cal_rows) in plans.items():
            crc_cals, b1_cals = calibrate_crc_and_empirical(s_all[cal_rows], y_all[cal_rows], groups, ALPHAS, grid)
            for a in ALPHAS:
                for m, cals in (("CRC", crc_cals), ("B1", b1_cals)):
                    lo, hi = thresholds_per_category(cals, n_cat, a)
                    recs[(m, a, st)].add(names, cals, a, evaluate_decisions(st_test, yt, lo, hi, groups))
            # B0: fixed 0.5 cut; the strategy's groups (S4: from K) are used for REPORTING only
            recs[("B0", B0_KEY, st)].add(names, b0_calibrations(groups), B0_KEY,
                                         evaluate_decisions(st_test, yt, half, half, groups))
    for rec in recs.values():
        rec.support = unique_support(y_all)                     # type: ignore[attr-defined]
        rec.pool_size = len(s_all)                              # type: ignore[attr-defined]
    return recs


# --------------------------------------------------------------------------- statistics
def split_stats(values: Sequence[float], alpha: float, method: str) -> Dict:
    """Mean +- MC-SE, 95th percentile and share of splits with risk > alpha (strict); NaN splits excluded.
    The simulation-diagnostic status is attached for CRC only."""
    v = np.asarray([x for x in values if not np.isnan(x)], dtype=np.float64)
    if v.size == 0:
        return {"mean": np.nan, "se": np.nan, "p95": np.nan, "exceed": np.nan, "n": 0, "status": None}
    d = diagnostic(v, alpha)
    return {"mean": float(v.mean()), "se": d["se"], "p95": float(np.percentile(v, 95)),
            "exceed": float((v > alpha).mean()), "n": int(v.size), "status": d["status"] if method == "CRC" else None}


def group_stats(rec: StrategyRecord, alpha: float, method: str) -> List[Dict]:
    rows = []
    for name, g in rec.groups.items():
        rows.append({"group": name, "n_splits_present": len(g["n_m"]), "members": g["members"],
                     "n_m": g["n_m"], "n_f": g["n_f"], "lam_lo": g["lam_lo"], "lam_hi": g["lam_hi"],
                     "trivial_lo": float(np.mean(g["trivial_lo"])), "trivial_hi": float(np.mean(g["trivial_hi"])),
                     "miss": split_stats(g["risk_miss"], alpha, method), "fp": split_stats(g["risk_fp"], alpha, method),
                     "defer": float(np.mean(g["defer"])), "present": float(np.mean(g["present"])),
                     "absent": float(np.mean(g["absent"]))})
    return rows


def method_summary(rec: StrategyRecord, alpha: float, method: str, bands: List[List[int]]) -> Dict:
    groups = group_stats(rec, alpha, method)
    cs, sup = category_summary(rec), rec.support                 # type: ignore[attr-defined]
    worst = {e: max(groups, key=lambda g: -1.0 if np.isnan(g[e]["mean"]) else g[e]["mean"]) for e in ("miss", "fp")}
    out = {"worst_miss": worst["miss"], "worst_fp": worst["fp"],
           "flags": sum(g[e]["status"] == "flags_possible_violation" for g in groups for e in ("miss", "fp")),
           "defer": float(np.mean(rec.overall["defer"])), "present": float(np.mean(rec.overall["present"])),
           "absent": float(np.mean(rec.overall["absent"])),
           "insufficient_lo": int(cs["insufficient_lo"].sum()), "insufficient_hi": int(cs["insufficient_hi"].sum()),
           "trivial_lo": float(np.mean([v for g in rec.groups.values() for v in g["trivial_lo"]])),
           "trivial_hi": float(np.mean([v for g in rec.groups.values() for v in g["trivial_hi"]]))}
    for i, b in enumerate(bands):
        out[f"defer_B{i + 1}"] = float(rec.cat["defer"][b].sum() / rec.cat["cells"][b].sum())
    for e, rate, side in (("miss", "miss_rate", "present"), ("fp", "fp_rate", "absent")):
        ok = sup[side] >= MIN_UNIQUE_SUPPORT
        k = int(np.flatnonzero(ok)[np.nanargmax(cs[rate][ok])]) if ok.any() else None
        out[f"worst_cat_{e}"] = (k, float(cs[rate][k]) if k is not None else np.nan, int(sup[side][k]) if k is not None else 0)
    return out


# --------------------------------------------------------------------------- printing
def _short(name: str, n: int = 26) -> str:
    return name if len(name) <= n else name[: n - 1] + "~"


def fmt_risk(st: Dict, alpha: float, method: str) -> str:
    if np.isnan(st["mean"]):
        return "      -      "
    se = "n/a" if np.isnan(st["se"]) else f"{st['se']:.4f}"
    if method == "CRC":
        tag = {"passes_simulation_diagnostic": "pass", "flags_possible_violation": "FLAG",
               "not_assessable": "n/a"}[st["status"]]
    else:
        tag = "mean>a" if st["mean"] > alpha else "mean<=a"
    return f"{st['mean']:.4f}+-{se} p95 {st['p95']:.3f} >a {st['exceed']:.2f} [{tag}]"


def format_method_row(method: str, sm: Dict, alpha: float, cats: List[str], n_bands: int) -> str:
    wm, wf = sm["worst_cat_miss"], sm["worst_cat_fp"]
    ins = "n/a (fixed rule)" if method == "B0" else f"{sm['insufficient_lo']}/{sm['insufficient_hi']}"
    return (f"    {LABEL[method]}\n"
            f"       worst-group miss {fmt_risk(sm['worst_miss']['miss'], alpha, method)} ({sm['worst_miss']['group'][:12]})"
            f" | fp {fmt_risk(sm['worst_fp']['fp'], alpha, method)} ({sm['worst_fp']['group'][:12]})\n"
            f"       DEFER {sm['defer']:.3f} PRESENT {sm['present']:.3f} ABSENT {sm['absent']:.3f} | by band "
            + " ".join(f"B{i + 1}={sm[f'defer_B{i + 1}']:.3f}" for i in range(n_bands))
            + f" | worst cat miss {wm[1]:.3f} ({_short(cats[wm[0]], 20) if wm[0] is not None else '-'}, sup {wm[2]})"
            f" fp {wf[1]:.3f} ({_short(cats[wf[0]], 20) if wf[0] is not None else '-'}, sup {wf[2]})"
            f" | insufficient lo/hi {ins}" + (f" | diagnostic flags {sm['flags']}" if method == "CRC" else ""))


def print_tables(results: Dict, table: Dict, bands: List[List[int]]) -> None:
    cats = [str(c) for c in table["categories"]]
    print("\nCAVEATS:", CAVEATS)
    print("FORMAL vs DESCRIPTIVE: only CRC rows carry a formal guarantee (per group, per error, in expectation). "
          "B1 and B0 rows are descriptive. p95 / share above alpha (>a) are descriptive for ALL methods; CRC does not "
          "promise per-split control. B0 is alpha-independent: the same B0 results are repeated beside each alpha.")
    print("\n" + "=" * 28 + " (i) COMPARISON SUMMARY " + "=" * 28)
    for (model, pool), recs in results.items():
        n = recs[("B0", B0_KEY, STRATEGIES[0])].pool_size
        for a in ALPHAS:
            print(f"\n-- {model} | pool={pool} (n={n}){'  [TEST-ONLY SENSITIVITY]' if pool == 'test_only' else ''}"
                  f" | alpha={a:.2f}{'  [PRIMARY]' if a == PRIMARY_ALPHA else ''}")
            for st in STRATEGIES:
                print(f"  {st}")
                for m in METHODS:
                    rec = recs[(m, B0_KEY if m == "B0" else a, st)]
                    print(format_method_row(m, method_summary(rec, a, m, bands), a, cats, len(bands)))

    print("\n" + "=" * 28 + " (ii) GROUP-LEVEL TABLE (CRC and B1) " + "=" * 28)
    for (model, pool), recs in results.items():
        for a in ALPHAS:
            for st in STRATEGIES:
                print(f"\n-- {model} | {pool} | alpha={a:.2f} | {st}")
                rows = {m: {g["group"]: g for g in group_stats(recs[(m, a, st)], a, m)} for m in ("CRC", "B1")}
                for name in rows["CRC"]:
                    print(f"  {name[:24]}")
                    for m in ("CRC", "B1"):
                        g = rows[m][name]
                        print(f"     {m:<3} n_m {np.median(g['n_m']):>4.0f} n_f {np.median(g['n_f']):>4.0f} "
                              f"triv lo/hi {g['trivial_lo']:.2f}/{g['trivial_hi']:.2f} | miss {fmt_risk(g['miss'], a, m)}"
                              f" | fp {fmt_risk(g['fp'], a, m)} | DEFER {g['defer']:.3f}")

    print("\n" + "=" * 28 + " (iii) CATEGORY-LEVEL TABLE " + "=" * 28)
    print("support = UNIQUE eligible contracts (present/absent); cells = descriptive repeated-split miss/fp rates; "
          "L / H = ABSENT / PRESENT side trivial in >= 50% of splits (insufficient evidence); B0 shared across alpha")
    for (model, pool), recs in results.items():
        sup = recs[("B0", B0_KEY, STRATEGIES[0])].support
        b0 = category_summary(recs[("B0", B0_KEY, STRATEGIES[0])])
        for a in ALPHAS:
            print(f"\n-- {model} | {pool} | alpha={a:.2f}")
            print(f"  {'category':<26} {'sup':>7} {'B0 m/f':>11} " + " ".join(f"{st[:2] + ' CRC':>14} {st[:2] + ' B1':>14}"
                                                                          for st in STRATEGIES))
            cs = {(m, st): category_summary(recs[(m, a, st)]) for m in ("CRC", "B1") for st in STRATEGIES}

            def cell(c, k, marks=True):
                f = lambda x: "  -  " if np.isnan(x) else f"{x:.3f}"
                mk = ("L" if c["insufficient_lo"][k] else "") + ("H" if c["insufficient_hi"][k] else "") if marks else ""
                return f"{f(c['miss_rate'][k])}/{f(c['fp_rate'][k])}{mk}"

            for k, name in enumerate(cats):
                row = " ".join(f"{cell(cs[('CRC', st)], k):>14} {cell(cs[('B1', st)], k):>14}" for st in STRATEGIES)
                print(f"  {_short(name):<26} {int(sup['present'][k]):>3}/{int(sup['absent'][k]):<3} "
                      f"{cell(b0, k, False):>11} {row}")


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
    grid, results, t0 = crc.default_grid(), {}, time.time()
    for model, pool in EVAL_CONFIGS:
        results[(model, pool)] = run_config_with_baselines(model, pool, table, bands, a.splits, grid)
        print(f"done: {model} / {pool} ({time.time() - t0:.0f}s)", flush=True)
    print_tables(results, table, bands)


if __name__ == "__main__":
    main()
