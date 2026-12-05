#!/usr/bin/env python3
"""Run Block 1 (400 main inferences) and Block 2 (240 stability inferences) idempotently."""

from __future__ import annotations

import argparse
import platform
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import llama_cpp
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.db import (
    get_connection,
    insert_main_run,
    insert_stability_run,
    main_run_exists,
    set_metadata,
    stability_run_exists,
    upsert_cases,
)
from src.m1_ingest import (
    BenchmarkCase,
    build_chat_messages,
    load_benchmark_cases,
    load_config,
    load_system_prompt,
)
from src.m2_inference import LocalSigmaModel, resolve_model_path
from src.m3_validator import validate_sigma_rule
from src.m4_evaluator import evaluate_exact, evaluate_parent, extract_attack_tags


def select_stability_subset(
    cases: List[BenchmarkCase],
    tram2_count: int = 12,
    annoctr_count: int = 8,
    seed: int = 42,
) -> List[BenchmarkCase]:
    """Deterministically select stratified stability subset (12 TRAM2 + 8 AnnoCTR)."""
    rng = random.Random(seed)
    tram_pool = sorted([c for c in cases if c.source == "tram2"], key=lambda c: c.case_id)
    anno_pool = sorted([c for c in cases if c.source == "annoctr"], key=lambda c: c.case_id)
    selected_tram = rng.sample(tram_pool, k=min(tram2_count, len(tram_pool)))
    selected_anno = rng.sample(anno_pool, k=min(annoctr_count, len(anno_pool)))
    return sorted(selected_tram + selected_anno, key=lambda c: c.case_id)


def collect_environment_metadata() -> Dict[str, Any]:
    gpu_info = "unknown"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        gpu_info = out
    except Exception:
        pass
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "llama_cpp_version": getattr(llama_cpp, "__version__", "unknown"),
        "gpu_offload_supported": bool(llama_cpp.llama_supports_gpu_offload()),
        "gpu_info": gpu_info,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Execute idempotent Block 1 (main) and Block 2 (stability) benchmarks."
    )
    parser.add_argument("--block", choices=["1", "2"], default=None, help="Run only block 1 or 2.")
    parser.add_argument("--all", action="store_true", help="Run both Block 1 and Block 2.")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional filter by model key (e.g., qwen2.5-3b, qwen2.5-7b) or full name.",
    )
    parser.add_argument(
        "--mode",
        choices=["free", "gbnf"],
        default=None,
        help="Optional filter by decoding mode.",
    )
    args = parser.parse_args()

    run_block_1 = args.all or args.block == "1" or (args.block is None and not args.all)
    run_block_2 = args.all or args.block == "2"

    cfg = load_config(ROOT_DIR / "config.yaml")
    db_path = ROOT_DIR / cfg["paths"]["db_path"]
    benchmark_path = ROOT_DIR / cfg["paths"]["benchmark_file"]
    grammar_path = ROOT_DIR / cfg["paths"]["grammar_file"]
    prompt_path = ROOT_DIR / cfg["paths"]["prompt_file"]
    models_dir = ROOT_DIR / cfg["paths"]["models_dir"]
    manifest_path = ROOT_DIR / cfg["paths"]["models_manifest"]

    cases = load_benchmark_cases(benchmark_path)
    system_prompt = load_system_prompt(prompt_path)
    inf_cfg = cfg["inference"]
    ds_cfg = cfg["dataset"]

    stability_cases = select_stability_subset(
        cases,
        tram2_count=ds_cfg["stability_tram2_count"],
        annoctr_count=ds_cfg["stability_annoctr_count"],
        seed=cfg["project"]["seed"],
    )

    models_to_run = cfg["models"]
    if args.model:
        models_to_run = [
            m for m in models_to_run if args.model in (m["key"], m["name"])
        ]
        if not models_to_run:
            print(f"[benchmark] Unknown model filter: {args.model}", file=sys.stderr)
            return 1

    modes_to_run = [args.mode] if args.mode else ["free", "gbnf"]

    with get_connection(db_path) as conn:
        upsert_cases(
            conn,
            [
                {
                    "case_id": c.case_id,
                    "source": c.source,
                    "raw_text": c.raw_text,
                    "clean_text": c.clean_text,
                    "token_count": c.token_count,
                    "ground_truth_tags": c.ground_truth_tags,
                }
                for c in cases
            ],
        )
        set_metadata(conn, "environment", collect_environment_metadata())
        set_metadata(conn, "inference_config", inf_cfg)
        set_metadata(
            conn,
            "stability_case_ids",
            [c.case_id for c in stability_cases],
        )

        for model_cfg in models_to_run:
            model_name = model_cfg["name"]
            model_key = model_cfg["key"]
            model_path = resolve_model_path(models_dir, model_cfg, manifest_path)

            # Determine whether any work remains for this model before loading it into VRAM.
            pending_main = []
            if run_block_1:
                for mode in modes_to_run:
                    for case in cases:
                        if not main_run_exists(conn, case.case_id, model_name, mode):
                            pending_main.append((mode, case))

            pending_stab = []
            if run_block_2:
                repeats = int(ds_cfg["stability_repeats"])
                for mode in modes_to_run:
                    for repeat_idx in range(1, repeats + 1):
                        for case in stability_cases:
                            if not stability_run_exists(
                                conn, case.case_id, model_name, mode, repeat_idx
                            ):
                                pending_stab.append((mode, repeat_idx, case))

            if not pending_main and not pending_stab:
                print(f"[benchmark] All requested runs already completed for {model_name}. Skipping.")
                continue

            print(
                f"\n[benchmark] Loading {model_name} ({model_path.name}) | "
                f"pending main={len(pending_main)}, pending stability={len(pending_stab)}"
            )

            with LocalSigmaModel(
                model_path=model_path,
                grammar_path=grammar_path,
                n_ctx=inf_cfg["n_ctx"],
                n_batch=inf_cfg["n_batch"],
                n_gpu_layers=model_cfg["n_gpu_layers"],
                fallback_gpu_layers=model_cfg["fallback_gpu_layers"],
                seed=inf_cfg["seed"],
                verbose=inf_cfg.get("verbose", False),
            ) as model:
                set_metadata(
                    conn,
                    f"effective_gpu_layers.{model_key}",
                    {
                        "model": model_name,
                        "n_gpu_layers_effective": model.n_gpu_layers_effective,
                        "n_ctx": inf_cfg["n_ctx"],
                    },
                )
                print(
                    f"[benchmark] {model_name} loaded with effective "
                    f"n_gpu_layers={model.n_gpu_layers_effective}"
                )

                # Block 1: Main Benchmark
                if run_block_1 and pending_main:
                    pbar = tqdm(
                        pending_main,
                        desc=f"Block 1 [{model_key}]",
                        unit="run",
                    )
                    for mode, case in pbar:
                        use_grammar = mode == "gbnf"
                        messages = build_chat_messages(
                            case.clean_text,
                            system_prompt,
                            max_tokens=ds_cfg["max_tokens"],
                        )
                        inf = model.generate(
                            messages=messages,
                            use_grammar=use_grammar,
                            temperature=inf_cfg["temperature"],
                            max_tokens=inf_cfg["max_tokens"],
                            seed=inf_cfg["seed"],
                        )
                        val = validate_sigma_rule(inf.raw_output)
                        pred_tags = (
                            extract_attack_tags(val.parsed_dict) if val.yaml_valid else set()
                        )
                        m_exact = evaluate_exact(pred_tags, case.ground_truth_tags)
                        m_parent = evaluate_parent(pred_tags, case.ground_truth_tags)

                        insert_main_run(
                            conn,
                            {
                                "case_id": case.case_id,
                                "model": model_name,
                                "mode": mode,
                                "raw_output": inf.raw_output,
                                "input_tokens": inf.input_tokens,
                                "output_tokens": inf.output_tokens,
                                "ttft_ms": inf.ttft_ms,
                                "tpot_ms": inf.tpot_ms,
                                "throughput_tps": inf.throughput_tps,
                                "decode_tps": inf.decode_tps,
                                "total_latency_s": inf.total_latency_s,
                                "n_gpu_layers_effective": inf.n_gpu_layers_effective,
                                "yaml_valid": val.yaml_valid,
                                "schema_valid": val.schema_valid,
                                "pysigma_valid": val.pysigma_valid,
                                "is_compilable": val.is_compilable,
                                "failed_stage": val.failed_stage,
                                "error_message": val.error_message,
                                "schema_score": val.schema_score,
                                "compiled_query": val.compiled_query,
                                "had_markdown_fences": val.had_markdown_fences,
                                "logsource_category": val.logsource_category,
                                "logsource_product": val.logsource_product,
                                "pred_tags": sorted(pred_tags),
                                "exact_tp": m_exact.tp,
                                "exact_fp": m_exact.fp,
                                "exact_fn": m_exact.fn,
                                "exact_precision": m_exact.precision,
                                "exact_recall": m_exact.recall,
                                "exact_f1": m_exact.f1,
                                "parent_tp": m_parent.tp,
                                "parent_fp": m_parent.fp,
                                "parent_fn": m_parent.fn,
                                "parent_precision": m_parent.precision,
                                "parent_recall": m_parent.recall,
                                "parent_f1": m_parent.f1,
                            },
                        )

                # Block 2: Operational Stability (warm-up + 3 repeats x 20 cases per mode)
                if run_block_2 and pending_stab:
                    warmup_iters = int(ds_cfg["stability_warmup"])
                    for mode in modes_to_run:
                        mode_items = [item for item in pending_stab if item[0] == mode]
                        if not mode_items:
                            continue
                        use_grammar = mode == "gbnf"
                        # Unpersisted warm-up iterations for thermal/cache stabilization.
                        for w_idx in range(warmup_iters):
                            w_case = stability_cases[w_idx % len(stability_cases)]
                            w_msgs = build_chat_messages(
                                w_case.clean_text,
                                system_prompt,
                                max_tokens=ds_cfg["max_tokens"],
                            )
                            _ = model.generate(
                                messages=w_msgs,
                                use_grammar=use_grammar,
                                temperature=inf_cfg["temperature"],
                                max_tokens=inf_cfg["max_tokens"],
                                seed=inf_cfg["seed"],
                            )

                        pbar = tqdm(
                            mode_items,
                            desc=f"Block 2 [{model_key}:{mode}]",
                            unit="run",
                        )
                        for _, repeat_idx, case in pbar:
                            messages = build_chat_messages(
                                case.clean_text,
                                system_prompt,
                                max_tokens=ds_cfg["max_tokens"],
                            )
                            inf = model.generate(
                                messages=messages,
                                use_grammar=use_grammar,
                                temperature=inf_cfg["temperature"],
                                max_tokens=inf_cfg["max_tokens"],
                                seed=inf_cfg["seed"],
                            )
                            val = validate_sigma_rule(inf.raw_output)
                            insert_stability_run(
                                conn,
                                {
                                    "case_id": case.case_id,
                                    "model": model_name,
                                    "mode": mode,
                                    "repeat_idx": repeat_idx,
                                    "raw_output": inf.raw_output,
                                    "input_tokens": inf.input_tokens,
                                    "output_tokens": inf.output_tokens,
                                    "ttft_ms": inf.ttft_ms,
                                    "tpot_ms": inf.tpot_ms,
                                    "throughput_tps": inf.throughput_tps,
                                    "decode_tps": inf.decode_tps,
                                    "total_latency_s": inf.total_latency_s,
                                    "n_gpu_layers_effective": inf.n_gpu_layers_effective,
                                    "yaml_valid": val.yaml_valid,
                                    "schema_valid": val.schema_valid,
                                    "pysigma_valid": val.pysigma_valid,
                                    "is_compilable": val.is_compilable,
                                    "failed_stage": val.failed_stage,
                                    "error_message": val.error_message,
                                    "schema_score": val.schema_score,
                                    "compiled_query": val.compiled_query,
                                    "had_markdown_fences": val.had_markdown_fences,
                                },
                            )

    print("\n[benchmark] Requested benchmark blocks completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
