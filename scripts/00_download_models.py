#!/usr/bin/env python3
"""Download Q4_K_M GGUF models from Hugging Face and record SHA-256 manifest."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from huggingface_hub import HfApi, hf_hub_download

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.m1_ingest import load_config


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Compute hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: Path) -> Dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"updated_at": None, "models": {}}


def resolve_repo_filenames(api: HfApi, repo_id: str, expected_filename: str) -> List[str]:
    """Return exact single file or sorted sharded GGUF files from a Hugging Face repo."""
    repo_files = api.list_repo_files(repo_id=repo_id)
    if expected_filename in repo_files:
        return [expected_filename]

    stem = Path(expected_filename).stem
    shards = sorted(
        f for f in repo_files if f.startswith(f"{stem}-") and f.endswith(".gguf")
    )
    if shards:
        return shards

    # Fallback case-insensitive match
    lower_expected = expected_filename.lower()
    for f in repo_files:
        if f.lower() == lower_expected:
            return [f]
    lower_stem = stem.lower()
    shards_ci = sorted(
        f for f in repo_files if f.lower().startswith(f"{lower_stem}-") and f.lower().endswith(".gguf")
    )
    if shards_ci:
        return shards_ci

    raise FileNotFoundError(
        f"Could not find {expected_filename} or shards in Hugging Face repo {repo_id}"
    )


def main() -> int:
    cfg = load_config(ROOT_DIR / "config.yaml")
    models_dir = ROOT_DIR / cfg["paths"]["models_dir"]
    manifest_path = ROOT_DIR / cfg["paths"]["models_manifest"]
    models_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(manifest_path)
    api = HfApi()

    for model_cfg in cfg["models"]:
        key = model_cfg["key"]
        name = model_cfg["name"]
        repo_id = model_cfg["repo_id"]
        expected_filename = model_cfg["filename"]
        print(f"[models] Checking {name} ({repo_id})...")

        existing_entry = manifest.get("models", {}).get(key)
        if existing_entry and existing_entry.get("files"):
            all_valid = True
            for finfo in existing_entry["files"]:
                local_path = models_dir / finfo["filename"]
                if not local_path.is_file():
                    all_valid = False
                    break
                actual_hash = sha256_file(local_path)
                if actual_hash != finfo["sha256"]:
                    print(f"[models] Hash mismatch for {local_path.name}; re-downloading.")
                    all_valid = False
                    break
            if all_valid:
                print(
                    f"[models] Verified existing files for {name} "
                    f"(entrypoint: {existing_entry['entrypoint']}). Skipping download."
                )
                continue

        remote_files = resolve_repo_filenames(api, repo_id, expected_filename)
        recorded_files: List[Dict[str, Any]] = []
        total_bytes = 0

        for rfile in remote_files:
            local_target = models_dir / rfile
            print(f"[models] Downloading {repo_id}/{rfile} -> {local_target}")
            downloaded_path = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=rfile,
                    local_dir=str(models_dir),
                )
            )
            file_size = downloaded_path.stat().st_size
            file_hash = sha256_file(downloaded_path)
            total_bytes += file_size
            source_url = f"https://huggingface.co/{repo_id}/resolve/main/{rfile}"
            recorded_files.append(
                {
                    "filename": rfile,
                    "size_bytes": file_size,
                    "sha256": file_hash,
                    "source_url": source_url,
                }
            )
            print(f"[models] Verified {rfile}: {file_size:,} bytes, sha256={file_hash[:16]}...")

        manifest.setdefault("models", {})[key] = {
            "name": name,
            "repo_id": repo_id,
            "entrypoint": remote_files[0],
            "total_size_bytes": total_bytes,
            "files": recorded_files,
        }
        manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"[models] Manifest saved to {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
