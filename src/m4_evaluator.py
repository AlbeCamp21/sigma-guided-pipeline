"""Module M4: MITRE ATT&CK tag extraction and Exact vs Parent P/R/F1 evaluation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set


ATTACK_TAG_RE = re.compile(r"\battack\.t\d{4}(?:\.\d{3})?\b", re.IGNORECASE)
SUBTECHNIQUE_SUFFIX_RE = re.compile(r"\.\d{3}$")


@dataclass(frozen=True)
class TagMetrics:
    """Case-level MITRE ATT&CK matching metrics."""

    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float


def normalize_attack_tags(tags: Iterable[str]) -> Set[str]:
    """Extract and normalize valid attack.tXXXX(.YYY) tags to lowercase."""
    normalized: Set[str] = set()
    for item in tags:
        if not isinstance(item, str):
            continue
        for match in ATTACK_TAG_RE.findall(item):
            normalized.add(match.lower())
    return normalized


def extract_attack_tags(parsed_dict: Optional[Dict[str, Any]]) -> Set[str]:
    """Extract normalized ATT&CK tags from parsed_dict['tags']."""
    if not isinstance(parsed_dict, dict):
        return set()
    raw_tags = parsed_dict.get("tags")
    if isinstance(raw_tags, list):
        return normalize_attack_tags(str(t) for t in raw_tags if t is not None)
    if isinstance(raw_tags, str):
        return normalize_attack_tags([raw_tags])
    return set()


def to_parent_techniques(tags: Iterable[str]) -> Set[str]:
    """Collapse sub-techniques (attack.tXXXX.YYY) into parent techniques (attack.tXXXX)."""
    return {SUBTECHNIQUE_SUFFIX_RE.sub("", tag.lower()) for tag in normalize_attack_tags(tags)}


def _compute_prf1(pred_set: Set[str], gt_set: Set[str]) -> TagMetrics:
    tp = len(pred_set & gt_set)
    fp = len(pred_set - gt_set)
    fn = len(gt_set - pred_set)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )
    return TagMetrics(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
    )


def evaluate_exact(pred_tags: Iterable[str], gt_tags: Iterable[str]) -> TagMetrics:
    """Evaluate exact ATT&CK technique/sub-technique match."""
    return _compute_prf1(normalize_attack_tags(pred_tags), normalize_attack_tags(gt_tags))


def evaluate_parent(pred_tags: Iterable[str], gt_tags: Iterable[str]) -> TagMetrics:
    """Evaluate ATT&CK match aggregated at the parent technique level."""
    return _compute_prf1(to_parent_techniques(pred_tags), to_parent_techniques(gt_tags))


def aggregate_metrics(items: Sequence[TagMetrics]) -> Dict[str, float]:
    """Compute micro and macro Precision, Recall, and F1 across cases."""
    n = len(items)
    if n == 0:
        return {
            "n_cases": 0,
            "total_tp": 0,
            "total_fp": 0,
            "total_fn": 0,
            "micro_precision": 0.0,
            "micro_recall": 0.0,
            "micro_f1": 0.0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "macro_f1": 0.0,
        }

    total_tp = sum(m.tp for m in items)
    total_fp = sum(m.fp for m in items)
    total_fn = sum(m.fn for m in items)

    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (
        2.0 * micro_p * micro_r / (micro_p + micro_r)
        if (micro_p + micro_r) > 0.0
        else 0.0
    )

    macro_p = sum(m.precision for m in items) / n
    macro_r = sum(m.recall for m in items) / n
    macro_f1 = sum(m.f1 for m in items) / n

    return {
        "n_cases": n,
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_fn": total_fn,
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "micro_f1": micro_f1,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
    }


def compute_compilability_rate(compilable_flags: Sequence[bool | int]) -> float:
    """Compute Compilability Rate (CR) as the fraction of compilable rules."""
    if not compilable_flags:
        return 0.0
    return sum(1 for flag in compilable_flags if bool(flag)) / len(compilable_flags)
