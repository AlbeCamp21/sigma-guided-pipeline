"""Module M3: Deterministic 3-stage Sigma validator (PyYAML -> Schema -> pySigma)."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import yaml
from sigma.backends.elasticsearch import LuceneBackend
from sigma.rule import SigmaRule


VALID_STATUS = frozenset({"experimental", "test", "stable"})
VALID_LEVEL = frozenset({"low", "medium", "high", "critical"})
ATTACK_TAG_STRICT_RE = re.compile(r"^attack\.t\d{4}(?:\.\d{3})?$", re.IGNORECASE)
MARKDOWN_FENCE_RE = re.compile(r"```", re.MULTILINE)


@dataclass(frozen=True)
class ValidationResult:
    """Structured outcome of the 3-stage deterministic validation cascade."""

    yaml_valid: bool
    schema_valid: bool
    pysigma_valid: bool
    is_compilable: bool
    failed_stage: str
    error_message: Optional[str]
    schema_score: float
    compiled_query: Optional[str]
    had_markdown_fences: bool
    yaml_structure_error_without_fences: bool = False
    parsed_dict: Optional[Dict[str, Any]] = None
    logsource_category: Optional[str] = None
    logsource_product: Optional[str] = None


def detect_markdown_fences(raw_output: str) -> bool:
    """Return True strictly when raw_output contains triple-backtick markdown fences."""
    if not raw_output:
        return False
    return bool(MARKDOWN_FENCE_RE.search(raw_output))


def _is_valid_uuid_v4(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    text = value.strip()
    try:
        parsed = uuid.UUID(text)
    except (ValueError, AttributeError, TypeError):
        return False
    return parsed.version == 4 and str(parsed) == text.lower()


def _validate_schema(parsed: Dict[str, Any]) -> Tuple[bool, float, List[str]]:
    """Validate the 7 mandatory Sigma fields and compute schema_score."""
    errors: List[str] = []
    valid_fields = 0

    # 1. title
    title = parsed.get("title")
    if isinstance(title, str) and title.strip():
        valid_fields += 1
    else:
        errors.append("invalid or missing 'title'")

    # 2. id (UUID v4)
    rule_id = parsed.get("id")
    if _is_valid_uuid_v4(rule_id):
        valid_fields += 1
    else:
        errors.append("invalid or missing UUID v4 'id'")

    # 3. status
    status = parsed.get("status")
    if isinstance(status, str) and status.strip().lower() in VALID_STATUS:
        valid_fields += 1
    else:
        errors.append("invalid or missing 'status'")

    # 4. logsource
    logsource = parsed.get("logsource")
    if isinstance(logsource, dict) and (
        (isinstance(logsource.get("category"), str) and logsource["category"].strip())
        or (isinstance(logsource.get("product"), str) and logsource["product"].strip())
    ):
        valid_fields += 1
    else:
        errors.append("invalid or missing 'logsource' with category/product")

    # 5. detection
    detection = parsed.get("detection")
    if isinstance(detection, dict):
        condition = detection.get("condition")
        selection_keys = [k for k in detection.keys() if k != "condition" and detection[k]]
        if isinstance(condition, str) and condition.strip() and len(selection_keys) >= 1:
            valid_fields += 1
        else:
            errors.append("invalid 'detection' (requires selection and string condition)")
    else:
        errors.append("invalid or missing 'detection'")

    # 6. level
    level = parsed.get("level")
    if isinstance(level, str) and level.strip().lower() in VALID_LEVEL:
        valid_fields += 1
    else:
        errors.append("invalid or missing 'level'")

    # 7. tags
    tags = parsed.get("tags")
    if isinstance(tags, list) and any(
        isinstance(t, str) and ATTACK_TAG_STRICT_RE.match(t.strip()) for t in tags
    ):
        valid_fields += 1
    else:
        errors.append("invalid or missing 'tags' with at least one valid attack.tXXXX tag")

    schema_score = valid_fields / 7.0
    return valid_fields == 7, schema_score, errors


def _extract_logsource_fields(parsed: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    logsource = parsed.get("logsource")
    if not isinstance(logsource, dict):
        return None, None
    cat = logsource.get("category")
    prod = logsource.get("product")
    return (
        cat.strip().lower() if isinstance(cat, str) and cat.strip() else None,
        prod.strip().lower() if isinstance(prod, str) and prod.strip() else None,
    )


def validate_sigma_rule(raw_output: str) -> ValidationResult:
    """Run the 3-stage deterministic cascade: PyYAML -> Sigma Schema -> pySigma."""
    had_markdown = detect_markdown_fences(raw_output)

    # Stage 1: Strict PyYAML parsing
    if not raw_output or not raw_output.strip():
        return ValidationResult(
            yaml_valid=False,
            schema_valid=False,
            pysigma_valid=False,
            is_compilable=False,
            failed_stage="yaml",
            error_message="Empty output",
            schema_score=0.0,
            compiled_query=None,
            had_markdown_fences=had_markdown,
            yaml_structure_error_without_fences=not had_markdown,
            parsed_dict=None,
        )

    try:
        parsed = yaml.safe_load(raw_output)
    except yaml.YAMLError as exc:
        return ValidationResult(
            yaml_valid=False,
            schema_valid=False,
            pysigma_valid=False,
            is_compilable=False,
            failed_stage="yaml",
            error_message=f"PyYAML parse error: {exc}",
            schema_score=0.0,
            compiled_query=None,
            had_markdown_fences=had_markdown,
            yaml_structure_error_without_fences=not had_markdown,
            parsed_dict=None,
        )

    if not isinstance(parsed, dict):
        return ValidationResult(
            yaml_valid=False,
            schema_valid=False,
            pysigma_valid=False,
            is_compilable=False,
            failed_stage="yaml",
            error_message=f"Expected YAML mapping (dict), got {type(parsed).__name__}",
            schema_score=0.0,
            compiled_query=None,
            had_markdown_fences=had_markdown,
            yaml_structure_error_without_fences=not had_markdown,
            parsed_dict=None,
        )

    logsource_category, logsource_product = _extract_logsource_fields(parsed)

    # Stage 2: Mandatory Sigma schema validation
    schema_valid, schema_score, schema_errors = _validate_schema(parsed)
    if not schema_valid:
        return ValidationResult(
            yaml_valid=True,
            schema_valid=False,
            pysigma_valid=False,
            is_compilable=False,
            failed_stage="schema",
            error_message="; ".join(schema_errors),
            schema_score=schema_score,
            compiled_query=None,
            had_markdown_fences=had_markdown,
            parsed_dict=parsed,
            logsource_category=logsource_category,
            logsource_product=logsource_product,
        )

    # Stage 3: pySigma instantiation and Lucene backend transpilation
    try:
        rule = SigmaRule.from_dict(parsed)
        backend = LuceneBackend()
        queries = backend.convert_rule(rule)
        if not queries or not all(isinstance(q, str) and q.strip() for q in queries):
            raise ValueError("LuceneBackend returned empty query output")
        compiled_query = "\n".join(queries)
    except Exception as exc:
        return ValidationResult(
            yaml_valid=True,
            schema_valid=True,
            pysigma_valid=False,
            is_compilable=False,
            failed_stage="pysigma",
            error_message=f"pySigma compilation error: {type(exc).__name__}: {exc}",
            schema_score=schema_score,
            compiled_query=None,
            had_markdown_fences=had_markdown,
            parsed_dict=parsed,
            logsource_category=logsource_category,
            logsource_product=logsource_product,
        )

    return ValidationResult(
        yaml_valid=True,
        schema_valid=True,
        pysigma_valid=True,
        is_compilable=True,
        failed_stage="none",
        error_message=None,
        schema_score=schema_score,
        compiled_query=compiled_query,
        had_markdown_fences=had_markdown,
        parsed_dict=parsed,
        logsource_category=logsource_category,
        logsource_product=logsource_product,
    )
