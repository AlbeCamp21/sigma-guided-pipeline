"""Module M1: Deterministic CTI text cleaning, token control, and prompt assembly."""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import yaml


HTML_TAG_RE = re.compile(r"<[^>]+>")
EMBEDDED_ATTACK_ID_RE = re.compile(r"\s*[\[\(]\s*T\d{4}(?:\.\d{3})?\s*[\]\)]", re.IGNORECASE)
CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
MULTISPACE_RE = re.compile(r"[ \t]+")
MULTINEWLINE_RE = re.compile(r"\n{3,}")
TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")

UNICODE_REPLACEMENTS = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201a": "'",
    "\u201b": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u201e": '"',
    "\u201f": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2015": "-",
    "\u2212": "-",
    "\u00a0": " ",
    "\u200b": "",
    "\u200c": "",
    "\u200d": "",
    "\ufeff": "",
    "\u2026": "...",
}


@dataclass(frozen=True)
class BenchmarkCase:
    """Immutable benchmark case loaded from JSONL."""

    case_id: str
    source: str
    raw_text: str
    clean_text: str
    token_count: int
    ground_truth_tags: List[str]


def load_config(config_path: str | Path = "config.yaml") -> Dict[str, Any]:
    """Load centralized YAML configuration."""
    with Path(config_path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def strip_embedded_attack_ids(text: str) -> str:
    """Remove bracketed or parenthesized ATT&CK IDs such as [T1552.001] or (T1059.001)."""
    cleaned = EMBEDDED_ATTACK_ID_RE.sub("", text or "")
    lines = [MULTISPACE_RE.sub(" ", line).strip() for line in cleaned.split("\n")]
    return MULTINEWLINE_RE.sub("\n\n", "\n".join(lines)).strip()


def clean_cti_text(raw_text: str) -> str:
    """Apply deterministic cleaning to raw CTI report text."""
    text = html.unescape(raw_text or "")
    text = HTML_TAG_RE.sub(" ", text)
    for src_char, dst_char in UNICODE_REPLACEMENTS.items():
        text = text.replace(src_char, dst_char)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = CONTROL_CHAR_RE.sub("", text)
    text = EMBEDDED_ATTACK_ID_RE.sub("", text)
    lines = [MULTISPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = MULTINEWLINE_RE.sub("\n\n", text)
    return text.strip()


def estimate_token_count(text: str) -> int:
    """Deterministically estimate subword token count for CTI text."""
    if not text:
        return 0
    return len(TOKEN_RE.findall(text))


def enforce_token_limit(text: str, max_tokens: int = 1024) -> str:
    """Truncate text deterministically if estimated tokens exceed max_tokens."""
    if max_tokens <= 0:
        return ""
    tokens = list(TOKEN_RE.finditer(text))
    if len(tokens) <= max_tokens:
        return text
    cutoff_idx = tokens[max_tokens - 1].end()
    return text[:cutoff_idx].rstrip()


def load_system_prompt(prompt_path: str | Path) -> str:
    """Load the static system prompt template."""
    return Path(prompt_path).read_text(encoding="utf-8").strip()


def build_chat_messages(
    clean_text: str,
    system_prompt: str,
    max_tokens: int = 1024,
) -> List[Dict[str, str]]:
    """Assemble Qwen2.5 chat messages (system + user) for Sigma generation."""
    sanitized_text = strip_embedded_attack_ids(clean_text)
    bounded_text = enforce_token_limit(sanitized_text, max_tokens=max_tokens)
    user_content = (
        "<<<CTI_REPORT_START>>>\n"
        f"{bounded_text}\n"
        "<<<CTI_REPORT_END>>>\n\n"
        "Generate the canonical Sigma rule in pure YAML."
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


def build_retry_messages(
    clean_text: str,
    system_prompt: str,
    previous_output: str,
    error_message: str,
    max_tokens: int = 1024,
) -> List[Dict[str, str]]:
    """Assemble error-feedback chat messages for ablation retries."""
    base_messages = build_chat_messages(clean_text, system_prompt, max_tokens=max_tokens)
    correction_prompt = (
        "Your previous output failed deterministic validation with the following error:\n"
        f"{error_message}\n\n"
        "Fix the Sigma rule so that it passes strict YAML parsing, the mandatory Sigma schema, "
        "and pySigma Lucene compilation. Emit ONLY valid raw YAML without markdown fences or commentary."
    )
    return base_messages + [
        {"role": "assistant", "content": previous_output},
        {"role": "user", "content": correction_prompt},
    ]


def load_benchmark_cases(benchmark_path: str | Path) -> List[BenchmarkCase]:
    """Load curated benchmark cases from JSONL."""
    cases: List[BenchmarkCase] = []
    with Path(benchmark_path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            cases.append(
                BenchmarkCase(
                    case_id=str(row["case_id"]),
                    source=str(row["source"]),
                    raw_text=str(row["raw_text"]),
                    clean_text=str(row["clean_text"]),
                    token_count=int(row["token_count"]),
                    ground_truth_tags=[str(t).lower() for t in row["ground_truth_tags"]],
                )
            )
    return cases
