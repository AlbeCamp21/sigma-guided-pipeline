#!/usr/bin/env python3
"""Run retry ablation (K=1, K=2) on failed Qwen2.5-7B-Instruct free-mode cases."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.db import (
    fetch_failed_main_runs,
    get_connection,
    get_existing_ablation_attempt,
    insert_ablation_run,
)
from src.m1_ingest import build_retry_messages, load_config, load_system_prompt
from src.m2_inference import LocalSigmaModel, resolve_model_path
from src.m3_validator import validate_sigma_rule
from src.m4_evaluator import evaluate_exact, evaluate_parent, extract_attack_tags


def main() -> int:
    cfg = load_config(ROOT_DIR / "config.yaml")
    db_path = ROOT_DIR / cfg["paths"]["db_path"]
    grammar_path = ROOT_DIR / cfg["paths"]["grammar_file"]
    prompt_path = ROOT_DIR / cfg["paths"]["prompt_file"]
    models_dir = ROOT_DIR / cfg["paths"]["models_dir"]
    manifest_path = ROOT_DIR / cfg["paths"]["models_manifest"]

    ablation_cfg = cfg["ablation"]
    target_model = ablation_cfg["target_model"]
    target_mode = ablation_cfg["target_mode"]
    max_retries = int(ablation_cfg["max_retries"])
    inf_cfg = cfg["inference"]
    ds_cfg = cfg["dataset"]

    model_cfg = next((m for m in cfg["models"] if m["name"] == target_model), None)
    if model_cfg is None:
        print(f"[ablation] Target model not found in config.yaml: {target_model}", file=sys.stderr)
        return 1

    system_prompt = load_system_prompt(prompt_path)

    with get_connection(db_path) as conn:
        failed_runs = fetch_failed_main_runs(conn, model=target_model, mode=target_mode)
        if not failed_runs:
            print(
                f"[ablation] No failed cases found for {target_model} ({target_mode}). "
                "Run 03_run_benchmark.py first."
            )
            return 0

        # Check whether any retries still need execution.
        pending_cases = []
        for row in failed_runs:
            case_id = row["case_id"]
            a1 = get_existing_ablation_attempt(conn, case_id, target_model, 1)
            if a1 is None:
                pending_cases.append(row)
                continue
            if not bool(a1["recovered"]) and max_retries >= 2:
                a2 = get_existing_ablation_attempt(conn, case_id, target_model, 2)
                if a2 is None:
                    pending_cases.append(row)

        if not pending_cases:
            print("[ablation] All ablation retries are already persisted in SQLite.")
            return 0

        model_path = resolve_model_path(models_dir, model_cfg, manifest_path)
        print(
            f"[ablation] Loading {target_model} for {len(pending_cases)} pending failed cases "
            f"(total failed={len(failed_runs)}, max_retries={max_retries})"
        )

        # Ensure enough context for original prompt + previous output + error message.
        ablation_n_ctx = max(int(inf_cfg["n_ctx"]), 3072)

        with LocalSigmaModel(
            model_path=model_path,
            grammar_path=grammar_path,
            n_ctx=ablation_n_ctx,
            n_batch=inf_cfg["n_batch"],
            n_gpu_layers=model_cfg["n_gpu_layers"],
            fallback_gpu_layers=model_cfg["fallback_gpu_layers"],
            seed=inf_cfg["seed"],
            verbose=inf_cfg.get("verbose", False),
        ) as model:
            for row in tqdm(pending_cases, desc="Ablation retries", unit="case"):
                case_id = row["case_id"]
                clean_text = row["clean_text"]
                gt_tags = json.loads(row["ground_truth_tags"])
                prev_output = row["raw_output"]
                prev_error = row["error_message"] or f"Failed at stage: {row['failed_stage']}"
                cum_latency = float(row["total_latency_s"])

                for attempt_k in range(1, max_retries + 1):
                    existing = get_existing_ablation_attempt(
                        conn, case_id, target_model, attempt_k
                    )
                    if existing is not None:
                        prev_output = existing["raw_output"]
                        prev_error = (
                            existing["error_message"]
                            or f"Failed at stage: {existing['failed_stage']}"
                        )
                        cum_latency = float(existing["cumulative_latency_s"])
                        if bool(existing["recovered"]):
                            break
                        continue

                    messages = build_retry_messages(
                        clean_text=clean_text,
                        system_prompt=system_prompt,
                        previous_output=prev_output,
                        error_message=prev_error,
                        max_tokens=ds_cfg["max_tokens"],
                    )
                    inf = model.generate(
                        messages=messages,
                        use_grammar=False,
                        temperature=inf_cfg["temperature"],
                        max_tokens=inf_cfg["max_tokens"],
                        seed=inf_cfg["seed"] + attempt_k,
                    )
                    val = validate_sigma_rule(inf.raw_output)
                    pred_tags = (
                        extract_attack_tags(val.parsed_dict) if val.yaml_valid else set()
                    )
                    m_exact = evaluate_exact(pred_tags, gt_tags)
                    m_parent = evaluate_parent(pred_tags, gt_tags)
                    cum_latency += inf.total_latency_s

                    insert_ablation_run(
                        conn,
                        {
                            "case_id": case_id,
                            "model": target_model,
                            "attempt_k": attempt_k,
                            "prev_error_message": prev_error,
                            "raw_output": inf.raw_output,
                            "yaml_valid": val.yaml_valid,
                            "schema_valid": val.schema_valid,
                            "pysigma_valid": val.pysigma_valid,
                            "recovered": val.is_compilable,
                            "failed_stage": val.failed_stage,
                            "error_message": val.error_message,
                            "schema_score": val.schema_score,
                            "compiled_query": val.compiled_query,
                            "had_markdown_fences": val.had_markdown_fences,
                            "input_tokens": inf.input_tokens,
                            "output_tokens": inf.output_tokens,
                            "latency_s": inf.total_latency_s,
                            "cumulative_latency_s": cum_latency,
                            "pred_tags": sorted(pred_tags),
                            "exact_f1": m_exact.f1,
                            "parent_f1": m_parent.f1,
                        },
                    )

                    prev_output = inf.raw_output
                    prev_error = val.error_message or f"Failed at stage: {val.failed_stage}"
                    if val.is_compilable:
                        break

    print("[ablation] Retry ablation completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
