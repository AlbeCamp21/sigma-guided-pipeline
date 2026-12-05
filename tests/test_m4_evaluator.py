"""Unit tests for M4 MITRE ATT&CK evaluator (Exact vs Parent and P/R/F1)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.m4_evaluator import (
    aggregate_metrics,
    compute_compilability_rate,
    evaluate_exact,
    evaluate_parent,
    extract_attack_tags,
)


def test_extract_attack_tags_normalizes_and_filters() -> None:
    parsed = {
        "tags": [
            "ATTACK.T1059.001",
            "attack.execution",
            "attack.t1055",
            "cve.2024-0001",
            "prefix attack.t1027.005 suffix",
        ]
    }
    tags = extract_attack_tags(parsed)
    assert tags == {"attack.t1059.001", "attack.t1055", "attack.t1027.005"}
    assert extract_attack_tags(None) == set()


def test_exact_vs_parent_subtechnique_confusion() -> None:
    pred = ["attack.t1059.003", "attack.t1055"]
    gt = ["attack.t1059.001", "attack.t1055"]

    exact = evaluate_exact(pred, gt)
    assert exact.tp == 1
    assert exact.fp == 1
    assert exact.fn == 1
    assert abs(exact.precision - 0.5) < 1e-9
    assert abs(exact.recall - 0.5) < 1e-9
    assert abs(exact.f1 - 0.5) < 1e-9

    parent = evaluate_parent(pred, gt)
    assert parent.tp == 2
    assert parent.fp == 0
    assert parent.fn == 0
    assert abs(parent.precision - 1.0) < 1e-9
    assert abs(parent.recall - 1.0) < 1e-9
    assert abs(parent.f1 - 1.0) < 1e-9


def test_empty_predictions_yield_zero_metrics() -> None:
    res = evaluate_exact([], ["attack.t1059.001"])
    assert res.tp == 0
    assert res.fp == 0
    assert res.fn == 1
    assert res.precision == 0.0
    assert res.recall == 0.0
    assert res.f1 == 0.0


def test_aggregate_micro_and_macro_metrics() -> None:
    m1 = evaluate_exact(["attack.t1059.001"], ["attack.t1059.001"])  # TP=1, FP=0, FN=0, F1=1.0
    m2 = evaluate_exact(["attack.t1055"], ["attack.t1059.001", "attack.t1055"])  # TP=1, FP=0, FN=1, P=1, R=0.5, F1=2/3
    agg = aggregate_metrics([m1, m2])

    assert agg["total_tp"] == 2
    assert agg["total_fp"] == 0
    assert agg["total_fn"] == 1
    assert abs(agg["micro_precision"] - 1.0) < 1e-9
    assert abs(agg["micro_recall"] - (2.0 / 3.0)) < 1e-9
    assert abs(agg["micro_f1"] - 0.8) < 1e-9
    assert abs(agg["macro_f1"] - ((1.0 + (2.0 / 3.0)) / 2.0)) < 1e-9
    assert abs(compute_compilability_rate([True, False, True, True]) - 0.75) < 1e-9
