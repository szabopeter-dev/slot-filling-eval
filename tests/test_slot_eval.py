"""Unit tests for slot_eval.slot_prf1."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from slot_eval import slot_prf1, evaluate


def test_all_match_returns_perfect():
    p, r, f1 = slot_prf1({"a": 1, "b": 2}, {"a": 1, "b": 2})
    assert (p, r, f1) == (1.0, 1.0, 1.0)


def test_both_empty_returns_perfect():
    assert slot_prf1({}, {}) == (1.0, 1.0, 1.0)
    assert slot_prf1(None, None) == (1.0, 1.0, 1.0)


def test_missing_slot_lowers_recall():
    _, recall, _ = slot_prf1({"a": 1}, {"a": 1, "b": 2})
    assert recall == 0.5


def test_extra_slot_lowers_precision():
    precision, _, _ = slot_prf1({"a": 1, "b": 2}, {"a": 1})
    assert precision == 0.5


def test_wrong_value_counts_as_miss():
    p, r, f1 = slot_prf1({"a": 1}, {"a": 2})
    assert (p, r, f1) == (0.0, 0.0, 0.0)


def test_case_insensitive_keys_by_default():
    p, r, f1 = slot_prf1({"Eger": 5}, {"eger": 5})
    assert (p, r, f1) == (1.0, 1.0, 1.0)


def test_custom_key_normaliser():
    def strip_prefix(k):
        return k.lower().replace("budapest ", "")

    p, r, f1 = slot_prf1(
        {"Budapest XI. kerület": 5},
        {"XI. kerület": 5},
        key_norm=strip_prefix,
    )
    assert (p, r, f1) == (1.0, 1.0, 1.0)


def test_f1_is_harmonic_mean():
    # 1 TP, 1 FP, 1 FN -> P = R = 0.5 -> F1 = 0.5
    p, r, f1 = slot_prf1({"a": 1, "b": 2}, {"a": 1, "c": 3})
    assert p == 0.5
    assert r == 0.5
    assert f1 == 0.5


def test_evaluate_aggregates_over_cases():
    cases = [
        {"prompt": "p1", "expected": {"locations": {"a": 1}, "total_count": 1}},
        {"prompt": "p2", "expected": {"locations": {"b": 2}, "total_count": 2}},
    ]

    def fake_predict(prompt):
        return {"locations": {"a": 1}, "total_count": 1} if prompt == "p1" else None

    result = evaluate(cases, fake_predict)
    assert result["n"] == 2
    assert result["json_validity"] == 0.5
    # one perfect, one all-zero -> avg F1 = 0.5
    assert result["slot_f1"] == 0.5
    assert result["total_exact_match"] == 0.5
