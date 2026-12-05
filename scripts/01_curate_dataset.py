#!/usr/bin/env python3
"""Download, filter, deduplicate, normalize, and stratify TRAM2 and AnnoCTR into data/benchmark_100.jsonl."""

from __future__ import annotations

import hashlib
import json
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.m1_ingest import clean_cti_text, estimate_token_count, load_config

TRAM_REPO_URL = "https://github.com/center-for-threat-informed-defense/tram.git"
ANNOCTR_REPO_URL = "https://github.com/boschresearch/anno-ctr-lrec-coling-2024.git"

TECH_ID_RE = re.compile(r"\b(T\d{4}(?:\.\d{3})?)\b", re.IGNORECASE)
MITRE_LINK_RE = re.compile(r"/techniques/(T\d{4})(?:/(\d{3}))?", re.IGNORECASE)

NON_TELEMETRY_TACTICS = frozenset({"reconnaissance", "resource-development"})

# Technical telemetry cue patterns to exclude purely strategic/narrative marketing prose.
TECHNICAL_CUE_RE = re.compile(
    r"\b("
    r"exe|dll|ps1|bat|vbs|sh|py|elf|msi|cmd|powershell|wscript|cscript|rundll32|regsvr32|"
    r"mshta|certutil|bitsadmin|schtasks|wmic|net\.exe|sc\.exe|lsass|mimikatz|registry|"
    r"hklm|hkcu|appdata|system32|temp|tmp|cron|systemd|bash|curl|wget|ssh|rdp|smb|dns|"
    r"http|https|tcp|udp|port|ip|domain|c2|payload|shellcode|inject|process|service|"
    r"script|command|file|folder|directory|encrypt|decrypt|credential|password|token|"
    r"hash|pipe|socket|mutex|api|kernel|driver|backdoor|trojan|dropper|loader|beacon|"
    r"macro|exploit|privilege|persistence|scheduled|task|firewall|proxy|tunnel|archive|"
    r"exfiltrat|keylog|screenshot|clipboard|wmi|ldap|kerberos|ntlm|browser|cookie"
    r")\b",
    re.IGNORECASE,
)


def ensure_repo_cloned(repo_url: str, target_dir: Path) -> None:
    """Clone a public repository shallowly if not already present."""
    if target_dir.is_dir() and any(target_dir.iterdir()):
        print(f"[curate] Using existing repository at {target_dir}")
        return
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"[curate] Cloning {repo_url} -> {target_dir}")
    subprocess.run(
        ["git", "clone", "--depth", "1", repo_url, str(target_dir)],
        check=True,
    )


def load_observable_attack_techniques(attack_json_path: Path) -> Set[str]:
    """Build set of ATT&CK technique IDs (attack.tXXXX[.YYY]) observable in host/network telemetry."""
    observable: Set[str] = set()
    if not attack_json_path.is_file():
        return observable

    bundle = json.loads(attack_json_path.read_text(encoding="utf-8"))
    for obj in bundle.get("objects", []):
        if obj.get("type") != "attack-pattern":
            continue
        if obj.get("revoked") or obj.get("x_mitre_deprecated"):
            continue
        tactics = {
            phase.get("phase_name", "").lower()
            for phase in obj.get("kill_chain_phases", [])
            if phase.get("kill_chain_name") == "mitre-attack"
        }
        if not tactics or tactics.issubset(NON_TELEMETRY_TACTICS):
            continue
        for ref in obj.get("external_references", []):
            if ref.get("source_name") == "mitre-attack":
                ext_id = ref.get("external_id", "")
                if TECH_ID_RE.fullmatch(ext_id):
                    observable.add(f"attack.{ext_id.lower()}")
    return observable


def text_dedup_hash(clean_text: str) -> str:
    """Deterministic SHA-256 fingerprint on normalized lowercase text."""
    normalized = re.sub(r"\s+", " ", clean_text.lower()).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def normalize_label_id(raw_label: str) -> str | None:
    match = TECH_ID_RE.search(str(raw_label))
    if not match:
        return None
    return f"attack.{match.group(1).lower()}"


def load_tram2_candidates(
    tram_dir: Path,
    observable_techs: Set[str],
    min_tokens: int,
    max_tokens: int,
) -> List[Dict[str, Any]]:
    """Extract filtered candidate passages from TRAM2 multi_label.json."""
    ml_path = tram_dir / "data" / "tram2-data" / "multi_label.json"
    if not ml_path.is_file():
        ml_path = tram_dir / "data" / "training" / "tram2_data" / "multi_label.json"
    rows = json.loads(ml_path.read_text(encoding="utf-8"))

    # Merge labels for identical texts in case TRAM2 has repeated entries.
    by_hash: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        raw_labels = row.get("labels") or []
        if not raw_labels:
            continue
        raw_text = str(row.get("sentence") or "").strip()
        if not raw_text:
            continue
        clean = clean_cti_text(raw_text)
        tok = estimate_token_count(clean)
        if tok < min_tokens or tok > max_tokens:
            continue
        if not TECHNICAL_CUE_RE.search(clean):
            continue

        tags: Set[str] = set()
        for lbl in raw_labels:
            norm = normalize_label_id(lbl)
            if norm and (not observable_techs or norm in observable_techs):
                tags.add(norm)
        if not tags:
            continue

        h = text_dedup_hash(clean)
        if h not in by_hash:
            by_hash[h] = {
                "source": "tram2",
                "doc_id": str(row.get("doc_title") or "unknown"),
                "raw_text": raw_text,
                "clean_text": clean,
                "token_count": tok,
                "ground_truth_tags": set(tags),
                "hash": h,
            }
        else:
            by_hash[h]["ground_truth_tags"].update(tags)

    candidates = []
    for item in by_hash.values():
        item["ground_truth_tags"] = sorted(item["ground_truth_tags"])
        candidates.append(item)
    return sorted(candidates, key=lambda x: x["hash"])


def load_annoctr_candidates(
    annoctr_dir: Path,
    observable_techs: Set[str],
    min_tokens: int,
    max_tokens: int,
) -> List[Dict[str, Any]]:
    """Extract filtered candidate passages from AnnoCTR linking_mitre_only splits."""
    linking_dir = annoctr_dir / "AnnoCTR" / "linking_mitre_only"
    by_hash: Dict[str, Dict[str, Any]] = {}

    for split_file in ("test.jsonl", "dev.jsonl", "train.jsonl"):
        split_path = linking_dir / split_file
        if not split_path.is_file():
            continue
        for line in split_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("entity_type") != "TECHNIQUE":
                continue
            link = str(row.get("label_link") or "")
            m = MITRE_LINK_RE.search(link)
            if not m:
                continue
            tid = m.group(1) + (f".{m.group(2)}" if m.group(2) else "")
            tag = f"attack.{tid.lower()}"
            if observable_techs and tag not in observable_techs:
                continue

            center = (
                str(row.get("_context_left") or "")
                + str(row.get("mention") or "")
                + str(row.get("_context_right") or "")
            ).strip()
            parts = [
                str(row.get("sentence_left") or "").strip(),
                center,
                str(row.get("sentence_right") or "").strip(),
            ]
            raw_text = " ".join(p for p in parts if p)
            if not raw_text:
                continue

            # Strip markdown link syntax while preserving anchor text in clean_text.
            clean = clean_cti_text(re.sub(r"\[([^\]]+)\]\(https?://[^\)]+\)", r"\1", raw_text))
            tok = estimate_token_count(clean)
            if tok < min_tokens or tok > max_tokens:
                continue
            if not TECHNICAL_CUE_RE.search(clean):
                continue

            h = text_dedup_hash(clean)
            if h not in by_hash:
                by_hash[h] = {
                    "source": "annoctr",
                    "doc_id": str(row.get("document") or "unknown"),
                    "raw_text": raw_text,
                    "clean_text": clean,
                    "token_count": tok,
                    "ground_truth_tags": {tag},
                    "hash": h,
                }
            else:
                by_hash[h]["ground_truth_tags"].add(tag)

    candidates = []
    for item in by_hash.values():
        item["ground_truth_tags"] = sorted(item["ground_truth_tags"])
        candidates.append(item)
    return sorted(candidates, key=lambda x: x["hash"])


def stratify_tram2(
    candidates: List[Dict[str, Any]],
    target_n: int,
    seen_hashes: Set[str],
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Select target_n TRAM2 cases via round-robin across frequent techniques."""
    rng = random.Random(seed)
    pool = [c for c in candidates if c["hash"] not in seen_hashes]
    rng.shuffle(pool)

    # Group candidates by each tag they contain; order tags by frequency descending.
    tag_counts = Counter(t for c in pool for t in c["ground_truth_tags"])
    ordered_tags = [t for t, _ in tag_counts.most_common()]

    by_tag: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in pool:
        for t in c["ground_truth_tags"]:
            by_tag[t].append(c)

    selected: List[Dict[str, Any]] = []
    selected_hashes: Set[str] = set()
    doc_counts: Counter = Counter()

    # Round-robin across techniques, preferring diverse source documents.
    max_per_doc = 3
    while len(selected) < target_n:
        progress = False
        for tag in ordered_tags:
            if len(selected) >= target_n:
                break
            bucket = by_tag[tag]
            picked = None
            for cand in bucket:
                if cand["hash"] in selected_hashes or cand["hash"] in seen_hashes:
                    continue
                if doc_counts[cand["doc_id"]] >= max_per_doc:
                    continue
                picked = cand
                break
            if picked is not None:
                selected.append(picked)
                selected_hashes.add(picked["hash"])
                seen_hashes.add(picked["hash"])
                doc_counts[picked["doc_id"]] += 1
                progress = True
        if not progress:
            max_per_doc += 2
            if max_per_doc > 20:
                break

    if len(selected) < target_n:
        for cand in pool:
            if len(selected) >= target_n:
                break
            if cand["hash"] not in selected_hashes and cand["hash"] not in seen_hashes:
                selected.append(cand)
                selected_hashes.add(cand["hash"])
                seen_hashes.add(cand["hash"])

    return selected[:target_n]


def stratify_annoctr(
    candidates: List[Dict[str, Any]],
    target_n: int,
    seen_hashes: Set[str],
    tram2_tags: Set[str],
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Select target_n AnnoCTR cases prioritizing open-set technique and document diversity."""
    rng = random.Random(seed + 1)
    pool = [c for c in candidates if c["hash"] not in seen_hashes]
    rng.shuffle(pool)

    selected: List[Dict[str, Any]] = []
    covered_tags: Set[str] = set()
    used_docs: Counter = Counter()

    # Greedy max-diversity selection: prioritize unseen techniques (especially open-set outside TRAM2)
    # and distinct source documents.
    remaining = list(pool)
    while len(selected) < target_n and remaining:
        best_idx = -1
        best_score: Tuple[int, int, int, int] = (-1, -1, -1, -1)

        for idx, cand in enumerate(remaining):
            if cand["hash"] in seen_hashes:
                continue
            tags = set(cand["ground_truth_tags"])
            new_open_set = len((tags - tram2_tags) - covered_tags)
            new_any = len(tags - covered_tags)
            doc_fresh = 1 if used_docs[cand["doc_id"]] == 0 else (0 if used_docs[cand["doc_id"]] == 1 else -1)
            # Prefer informative mid-length passages (60-400 tokens)
            len_pref = 1 if 60 <= cand["token_count"] <= 400 else 0
            score = (new_open_set, new_any, doc_fresh, len_pref)
            if score > best_score:
                best_score = score
                best_idx = idx

        if best_idx < 0:
            break
        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        seen_hashes.add(chosen["hash"])
        covered_tags.update(chosen["ground_truth_tags"])
        used_docs[chosen["doc_id"]] += 1

    return selected[:target_n]


def main() -> int:
    cfg = load_config(ROOT_DIR / "config.yaml")
    raw_dir = ROOT_DIR / cfg["paths"]["raw_data_dir"]
    out_path = ROOT_DIR / cfg["paths"]["benchmark_file"]
    ds_cfg = cfg["dataset"]
    seed = int(cfg["project"]["seed"])

    tram_dir = raw_dir / "tram"
    annoctr_dir = raw_dir / "annoctr"
    ensure_repo_cloned(TRAM_REPO_URL, tram_dir)
    ensure_repo_cloned(ANNOCTR_REPO_URL, annoctr_dir)

    attack_json = tram_dir / "data" / "attack" / "enterprise-attack.json"
    observable_techs = load_observable_attack_techniques(attack_json)
    print(f"[curate] Loaded {len(observable_techs)} telemetry-observable Enterprise ATT&CK techniques.")

    min_tok = int(ds_cfg["min_tokens"])
    max_tok = int(ds_cfg["max_tokens"])

    tram_candidates = load_tram2_candidates(tram_dir, observable_techs, min_tok, max_tok)
    anno_candidates = load_annoctr_candidates(annoctr_dir, observable_techs, min_tok, max_tok)
    print(
        f"[curate] Filtered candidates -> TRAM2: {len(tram_candidates)}, AnnoCTR: {len(anno_candidates)}"
    )

    seen_hashes: Set[str] = set()
    tram_selected = stratify_tram2(
        tram_candidates, target_n=int(ds_cfg["tram2_count"]), seen_hashes=seen_hashes, seed=seed
    )
    tram_tags = {t for c in tram_selected for t in c["ground_truth_tags"]}
    anno_selected = stratify_annoctr(
        anno_candidates,
        target_n=int(ds_cfg["annoctr_count"]),
        seen_hashes=seen_hashes,
        tram2_tags=tram_tags,
        seed=seed,
    )

    assert len(tram_selected) == int(ds_cfg["tram2_count"]), (
        f"Expected {ds_cfg['tram2_count']} TRAM2 cases, got {len(tram_selected)}"
    )
    assert len(anno_selected) == int(ds_cfg["annoctr_count"]), (
        f"Expected {ds_cfg['annoctr_count']} AnnoCTR cases, got {len(anno_selected)}"
    )

    # Sort deterministically within each split by content hash before assigning IDs.
    tram_selected.sort(key=lambda x: x["hash"])
    anno_selected.sort(key=lambda x: x["hash"])

    final_records: List[Dict[str, Any]] = []
    for idx, item in enumerate(tram_selected, start=1):
        final_records.append(
            {
                "case_id": f"tram2_{idx:03d}",
                "source": "tram2",
                "raw_text": item["raw_text"],
                "clean_text": item["clean_text"],
                "token_count": int(item["token_count"]),
                "ground_truth_tags": item["ground_truth_tags"],
            }
        )
    for idx, item in enumerate(anno_selected, start=1):
        final_records.append(
            {
                "case_id": f"annoctr_{idx:03d}",
                "source": "annoctr",
                "raw_text": item["raw_text"],
                "clean_text": item["clean_text"],
                "token_count": int(item["token_count"]),
                "ground_truth_tags": item["ground_truth_tags"],
            }
        )

    # Final deduplication sanity assertion across all 100 cases.
    hashes_check = {text_dedup_hash(r["clean_text"]) for r in final_records}
    assert len(hashes_check) == len(final_records) == int(ds_cfg["total_count"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in final_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    anno_tags = {t for c in anno_selected for t in c["ground_truth_tags"]}
    all_tags = tram_tags | anno_tags
    open_set_only = anno_tags - tram_tags
    print(f"[curate] Wrote {len(final_records)} curated cases to {out_path}")
    print(
        f"[curate] Unique techniques -> TRAM2: {len(tram_tags)}, "
        f"AnnoCTR: {len(anno_tags)} (open-set unseen in TRAM2: {len(open_set_only)}), "
        f"Total unique: {len(all_tags)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
