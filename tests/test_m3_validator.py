"""Unit tests for M3 deterministic 3-stage Sigma validator."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.m1_ingest import build_chat_messages, clean_cti_text
from src.m3_validator import validate_sigma_rule


VALID_RULE = """title: 'PowerShell Encoded Command Execution'
id: 6f8d1c2e-5f4a-4b3c-9d2e-1a2b3c4d5e6f
status: experimental
description: 'Detects PowerShell execution with encoded command line flags.'
logsource:
  category: process_creation
  product: windows
detection:
  selection:
    Image|endswith: '\\powershell.exe'
    CommandLine|contains: '-EncodedCommand'
  condition: selection
level: high
tags:
  - attack.t1059.001
"""


def test_valid_rule_passes_all_three_stages() -> None:
    res = validate_sigma_rule(VALID_RULE)
    assert res.yaml_valid is True
    assert res.schema_valid is True
    assert res.pysigma_valid is True
    assert res.is_compilable is True
    assert res.failed_stage == "none"
    assert res.schema_score == 1.0
    assert res.had_markdown_fences is False
    assert res.compiled_query is not None
    assert "powershell.exe" in res.compiled_query
    assert res.logsource_category == "process_creation"
    assert res.logsource_product == "windows"


def test_markdown_fenced_rule_fails_yaml_stage_and_flags_fences() -> None:
    fenced = f"```yaml\n{VALID_RULE}```\n"
    res = validate_sigma_rule(fenced)
    assert res.yaml_valid is False
    assert res.schema_valid is False
    assert res.pysigma_valid is False
    assert res.is_compilable is False
    assert res.failed_stage == "yaml"
    assert res.had_markdown_fences is True
    assert res.yaml_structure_error_without_fences is False
    assert res.schema_score == 0.0


def test_yaml_list_without_fences_flags_structure_error_not_fences() -> None:
    yaml_list = "- title: 'Bad List Format'\n- id: 6f8d1c2e-5f4a-4b3c-9d2e-1a2b3c4d5e6f\n"
    res = validate_sigma_rule(yaml_list)
    assert res.yaml_valid is False
    assert res.failed_stage == "yaml"
    assert res.had_markdown_fences is False
    assert res.yaml_structure_error_without_fences is True


def test_m1_strips_embedded_attack_ids_without_modifying_raw() -> None:
    raw = "Adversary dumps credentials [T1552.001] and runs PowerShell (T1059.001) on host."
    cleaned = clean_cti_text(raw)
    assert "[T1552.001]" not in cleaned
    assert "(T1059.001)" not in cleaned
    assert "T1552" not in cleaned
    assert "T1059" not in cleaned
    msgs = build_chat_messages("Report with [T1003.001] and (T1055) leaks.", "sys")
    assert "T1003" not in msgs[1]["content"]
    assert "T1055" not in msgs[1]["content"]


def test_broken_yaml_fails_stage_one() -> None:
    broken = "title: 'unterminated\nid: 1234\n  bad: [indent"
    res = validate_sigma_rule(broken)
    assert res.yaml_valid is False
    assert res.failed_stage == "yaml"
    assert res.had_markdown_fences is False
    assert res.yaml_structure_error_without_fences is True
    assert res.is_compilable is False


def test_schema_failure_computes_partial_schema_score() -> None:
    missing_fields = """title: 'Incomplete Rule'
id: not-a-uuid
status: invalid_status
logsource:
  category: process_creation
  product: windows
detection:
  selection:
    Image|endswith: '\\cmd.exe'
  condition: selection
level: high
tags:
  - attack.t1059
"""
    res = validate_sigma_rule(missing_fields)
    assert res.yaml_valid is True
    assert res.schema_valid is False
    assert res.pysigma_valid is False
    assert res.is_compilable is False
    assert res.failed_stage == "schema"
    # 5 out of 7 fields are valid (title, logsource, detection, level, tags).
    assert abs(res.schema_score - (5.0 / 7.0)) < 1e-6


def test_pysigma_failure_on_invalid_condition_reference() -> None:
    bad_condition = """title: 'Broken Condition Reference'
id: 6f8d1c2e-5f4a-4b3c-9d2e-1a2b3c4d5e6f
status: experimental
description: 'Condition references an undefined selection identifier.'
logsource:
  category: process_creation
  product: windows
detection:
  selection:
    Image|endswith: '\\cmd.exe'
  condition: selection_nonexistent
level: medium
tags:
  - attack.t1059.003
"""
    res = validate_sigma_rule(bad_condition)
    assert res.yaml_valid is True
    assert res.schema_valid is True
    assert res.pysigma_valid is False
    assert res.is_compilable is False
    assert res.failed_stage == "pysigma"
    assert res.error_message is not None
