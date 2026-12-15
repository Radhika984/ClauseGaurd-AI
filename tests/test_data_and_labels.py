import pytest

from backend.models.data_loader import (NoneConfig, assert_no_leakage, contract_level_split,
                                        load_answered_clauses, load_cuad_contracts, normalize_text,
                                        prepare_dataset, split_summary)
from backend.models.label_mapping import LabelMapping, build_mapping, canonical_order_from_cuad_json
from backend.schemas.artifacts import NONE_LABEL
from tests.conftest import CATS

RATIOS = (0.5, 0.25, 0.25)


def _prep(cuad_files, tmp_path, **kw):
    csv, js = cuad_files
    return prepare_dataset(csv, js, tmp_path / "art", seed=1, ratios=RATIOS, min_pos_per_class=1,
                           none_cfg=NoneConfig(seed=1), **kw)


def test_dataset_loading(cuad_files):
    df = load_answered_clauses(cuad_files[0])
    assert len(df) == 36 and set(df["clause_type"]) == set(CATS)
    assert (df["clause_type"] != NONE_LABEL).all()


def test_label_mapping_order_and_none(cuad_files):
    order = canonical_order_from_cuad_json(cuad_files[1])
    assert order == CATS                      # dataset order, not alphabetical
    m = build_mapping(CATS, cuad_files[1])
    assert m.labels == tuple(CATS) + (NONE_LABEL,) and m.none_id == 3 and m.num_labels == 4


def test_label_mapping_roundtrip_and_errors(cuad_files, tmp_path):
    m = build_mapping(CATS, cuad_files[1])
    m.save(tmp_path / "m.json")
    assert LabelMapping.load(tmp_path / "m.json") == m
    assert list(m.decode(m.encode(["Beta Clause", NONE_LABEL]))) == ["Beta Clause", NONE_LABEL]
    with pytest.raises(KeyError):
        m.encode(["Unknown"])
    with pytest.raises(ValueError):
        build_mapping(CATS[:2], cuad_files[1])  # CSV/JSON category mismatch
    with pytest.raises(ValueError):
        LabelMapping(("a", NONE_LABEL, "b"))    # NONE must be last


def test_contract_split_no_leakage_and_reproducible():
    ids = [f"c{i}" for i in range(40)] * 3     # many rows per contract
    a = contract_level_split(ids, 7)
    assert a == contract_level_split(ids, 7) and a != contract_level_split(ids, 8)
    assert_no_leakage(a)
    assert sum(len(v) for v in a.values()) == 40
    with pytest.raises(AssertionError):
        assert_no_leakage({"train": ["a", "b"], "test": ["b"]})


def test_prepared_dataset_has_no_contract_leakage(cuad_files, tmp_path):
    d = _prep(cuad_files, tmp_path)
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        assert not set(d.part(a)["contract_id"]) & set(d.part(b)["contract_id"])
    s = split_summary(d.df)
    assert s["contracts"].sum() == 12 and s["samples"].sum() == len(d.df)


def test_none_examples_are_real_and_not_positive(cuad_files, tmp_path):
    csv, js = cuad_files
    d = _prep(cuad_files, tmp_path)
    contracts = {c.contract_id: c for c in load_cuad_contracts(js)}
    none = d.df[d.df["clause_type"] == NONE_LABEL]
    pos_texts = {normalize_text(t) for t in d.df[d.df["clause_type"] != NONE_LABEL]["clause_text"]}
    assert len(none) > 0 and (none["label_id"] == d.mapping.none_id).all()
    for _, r in none.iterrows():
        c = contracts[r["contract_id"]]
        assert normalize_text(c.text[r["char_start"]:r["char_end"]]) == r["clause_text"]   # real text, exact offsets
        assert r["clause_text"] not in pos_texts
        assert not any(r["char_start"] < e and s < r["char_end"] for s, e, _ in c.spans)  # no annotation overlap


def test_frozen_split_is_reused_unless_rebuilt(cuad_files, tmp_path):
    a = _prep(cuad_files, tmp_path)
    b = _prep(cuad_files, tmp_path)
    assert a.splits == b.splits and (tmp_path / "art" / "splits.json").exists()
