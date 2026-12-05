"""Unit tests verifying sigma_canonical.gbnf loading and pySigma compatibility."""

from __future__ import annotations

import random
import sys
import uuid
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import src  # noqa: F401 - preloads CUDA libraries for llama_cpp
from llama_cpp import LlamaGrammar

from src.m3_validator import validate_sigma_rule


GRAMMAR_PATH = Path(__file__).resolve().parent.parent / "grammars" / "sigma_canonical.gbnf"

STATUS_VALS = ["experimental", "test", "stable"]
LOG_CATEGORIES = [
    "process_creation",
    "registry_event",
    "file_event",
    "powershell",
    "network_connection",
    "dns_query",
    "webserver",
]
LOG_PRODUCTS = ["windows", "linux"]
FIELD_NAMES = [
    "Image",
    "OriginalFileName",
    "CommandLine",
    "ParentImage",
    "ParentCommandLine",
    "TargetObject",
    "Details",
    "TargetFilename",
    "ScriptBlockText",
    "DestinationIp",
    "DestinationPort",
    "DestinationHostname",
    "QueryName",
    "User",
    "EventID",
]
MODIFIERS = ["", "|contains", "|endswith", "|startswith"]
LEVEL_VALS = ["low", "medium", "high", "critical"]


def _generate_canonical_sample(rng: random.Random) -> str:
    """Synthesize a rule conforming to sigma_canonical.gbnf for stress testing."""
    title = f"Suspicious {rng.choice(['PowerShell', 'Registry', 'Network', 'File'])} Activity {rng.randint(10, 99)}"
    rule_id = str(uuid.uuid4())
    status = rng.choice(STATUS_VALS)
    desc = "Detects adversarial behavior observed in endpoint or network telemetry logs."
    category = rng.choice(LOG_CATEGORIES)
    product = rng.choice(LOG_PRODUCTS)
    level = rng.choice(LEVEL_VALS)

    sample_values = [
        r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe",
        "-EncodedCommand -nop -w hidden",
        r"HKLM\SOFTWARE\Microsoft\Windows\CurrentVersion\Run",
        "4688",
        "192.0.2.44",
        "443",
        "malicious.example.com",
        "/tmp/.hidden_payload.sh",
        "cmd.exe /c whoami & ipconfig",
        "Invoke-Expression (New-Object Net.WebClient)",
    ]

    num_entries = rng.randint(1, 4)
    selected_fields = rng.sample(FIELD_NAMES, k=num_entries)
    selection_lines = []
    for field in selected_fields:
        if field == "EventID":
            selection_lines.append(f"    EventID: {rng.choice([1, 4624, 4688, 4104, 1102, 10000])}")
        else:
            mod = rng.choice(MODIFIERS)
            val = rng.choice(sample_values)
            assert "|" not in val
            selection_lines.append(f"    {field}{mod}: '{val}'")

    num_tags = rng.randint(1, 3)
    tag_lines = []
    for _ in range(num_tags):
        tech = f"attack.t{rng.randint(1000, 1699)}"
        if rng.random() < 0.5:
            tech += f".{rng.randint(1, 15):03d}"
        tag_lines.append(f"  - {tech}")

    return (
        f"title: '{title}'\n"
        f"id: {rule_id}\n"
        f"status: {status}\n"
        f"description: '{desc}'\n"
        f"logsource:\n"
        f"  category: {category}\n"
        f"  product: {product}\n"
        f"detection:\n"
        f"  selection:\n"
        + "\n".join(selection_lines)
        + "\n"
        f"  condition: selection\n"
        f"level: {level}\n"
        f"tags:\n"
        + "\n".join(tag_lines)
        + "\n"
    )


def test_grammar_file_exists_and_loads_in_llama_grammar() -> None:
    assert GRAMMAR_PATH.is_file(), f"Missing grammar file at {GRAMMAR_PATH}"
    grammar = LlamaGrammar.from_file(str(GRAMMAR_PATH), verbose=False)
    assert grammar is not None
    assert grammar._grammar is not None


def test_grammar_canonical_rules_compile_in_pysigma() -> None:
    rng = random.Random(42)
    for idx in range(50):
        rule_yaml = _generate_canonical_sample(rng)
        res = validate_sigma_rule(rule_yaml)
        assert res.yaml_valid, f"Sample {idx} failed YAML: {res.error_message}"
        assert res.schema_valid, f"Sample {idx} failed schema: {res.error_message}"
        assert res.pysigma_valid, f"Sample {idx} failed pySigma: {res.error_message}"
        assert res.is_compilable, f"Sample {idx} not compilable: {res.error_message}"
        assert res.failed_stage == "none"
        assert res.compiled_query and len(res.compiled_query) > 0


def test_numeric_eventid_compiles_in_pysigma() -> None:
    for event_id in (1, 1102, 4104, 4688, 10000):
        rule_yaml = (
            "title: 'Numeric EventID Detection Test'\n"
            "id: 5f4dcc3b-5aa7-4b7b-8c8f-3d849b291a82\n"
            "status: experimental\n"
            "description: 'Verifies unquoted numeric EventID compiles cleanly through M3 and pySigma.'\n"
            "logsource:\n"
            "  category: process_creation\n"
            "  product: windows\n"
            "detection:\n"
            "  selection:\n"
            f"    EventID: {event_id}\n"
            "    Image|endswith: '\\wevtutil.exe'\n"
            "  condition: selection\n"
            "level: high\n"
            "tags:\n"
            "  - attack.t1070.001\n"
        )
        res = validate_sigma_rule(rule_yaml)
        assert res.yaml_valid is True
        assert res.schema_valid is True
        assert res.pysigma_valid is True
        assert res.is_compilable is True
        assert res.parsed_dict is not None
        assert res.parsed_dict["detection"]["selection"]["EventID"] == event_id
        assert res.compiled_query is not None and f"EventID:{event_id}" in res.compiled_query
