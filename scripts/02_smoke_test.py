#!/usr/bin/env python3
"""Smoke test across 3 real benchmark cases and all 4 experimental configurations."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.m1_ingest import (
    build_chat_messages,
    load_benchmark_cases,
    load_config,
    load_system_prompt,
)
from src.m2_inference import LocalSigmaModel, resolve_model_path
from src.m3_validator import validate_sigma_rule
from src.m4_evaluator import evaluate_exact, evaluate_parent, extract_attack_tags


def select_smoke_cases(cases: List, count: int = 3) -> List:
    """Deterministically select smoke cases spanning both TRAM2 and AnnoCTR."""
    tram_cases = [c for c in cases if c.source == "tram2"]
    anno_cases = [c for c in cases if c.source == "annoctr"]
    selected = []
    if len(tram_cases) >= 2:
        selected.extend(tram_cases[:2])
    else:
        selected.extend(tram_cases)
    remaining = count - len(selected)
    if remaining > 0:
        selected.extend(anno_cases[:remaining])
    return selected[:count]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 3-case smoke test across all 4 configurations.")
    parser.add_argument("--cases", type=int, default=3, help="Number of benchmark cases to test.")
    args = parser.parse_args()

    cfg = load_config(ROOT_DIR / "config.yaml")
    benchmark_path = ROOT_DIR / cfg["paths"]["benchmark_file"]
    grammar_path = ROOT_DIR / cfg["paths"]["grammar_file"]
    prompt_path = ROOT_DIR / cfg["paths"]["prompt_file"]
    models_dir = ROOT_DIR / cfg["paths"]["models_dir"]
    manifest_path = ROOT_DIR / cfg["paths"]["models_manifest"]

    all_cases = load_benchmark_cases(benchmark_path)
    smoke_cases = select_smoke_cases(all_cases, count=args.cases)
    system_prompt = load_system_prompt(prompt_path)

    inf_cfg = cfg["inference"]
    summary_rows: List[Dict] = []
    sample_7b_free: Dict[str, str] = {}
    sample_7b_gbnf: Dict[str, str] = {}
    gbnf_failures = 0

    for model_cfg in cfg["models"]:
        model_name = model_cfg["name"]
        model_path = resolve_model_path(models_dir, model_cfg, manifest_path)
        print(f"\n[smoke] Loading {model_name} from {model_path} ...")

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
            print(
                f"[smoke] Loaded {model_name} with effective n_gpu_layers={model.n_gpu_layers_effective}"
            )

            for mode in ("free", "gbnf"):
                use_grammar = mode == "gbnf"
                compilable_count = 0
                latencies = []
                ttfts = []
                tpots = []
                tpss = []
                exact_f1s = []
                parent_f1s = []

                for case in smoke_cases:
                    messages = build_chat_messages(
                        case.clean_text,
                        system_prompt,
                        max_tokens=cfg["dataset"]["max_tokens"],
                    )
                    inf = model.generate(
                        messages=messages,
                        use_grammar=use_grammar,
                        temperature=inf_cfg["temperature"],
                        max_tokens=inf_cfg["max_tokens"],
                        seed=inf_cfg["seed"],
                    )
                    val = validate_sigma_rule(inf.raw_output)
                    pred_tags = extract_attack_tags(val.parsed_dict) if val.yaml_valid else set()
                    m_exact = evaluate_exact(pred_tags, case.ground_truth_tags)
                    m_parent = evaluate_parent(pred_tags, case.ground_truth_tags)

                    if model_name == "Qwen2.5-7B-Instruct" and mode == "free" and not sample_7b_free:
                        sample_7b_free = {
                            "case_id": case.case_id,
                            "stage": val.failed_stage,
                            "error": val.error_message or "none",
                            "fences": str(val.had_markdown_fences),
                            "rule": inf.raw_output.strip(),
                            "lucene": val.compiled_query or "",
                        }

                    if val.is_compilable:
                        compilable_count += 1
                        if (
                            model_name == "Qwen2.5-7B-Instruct"
                            and use_grammar
                            and not sample_7b_gbnf
                        ):
                            sample_7b_gbnf = {
                                "case_id": case.case_id,
                                "rule": inf.raw_output.strip(),
                                "lucene": val.compiled_query or "",
                            }
                    elif use_grammar:
                        gbnf_failures += 1
                        print(
                            f"[smoke][ERROR] GBNF failed on {case.case_id} ({model_name}): "
                            f"stage={val.failed_stage}, err={val.error_message}"
                        )
                        print(inf.raw_output)

                    latencies.append(inf.total_latency_s)
                    ttfts.append(inf.ttft_ms)
                    tpots.append(inf.tpot_ms)
                    tpss.append(inf.throughput_tps)
                    exact_f1s.append(m_exact.f1)
                    parent_f1s.append(m_parent.f1)

                    print(
                        f"  [{model_name} | {mode:4s} | {case.case_id}] "
                        f"compilable={val.is_compilable} stage={val.failed_stage:7s} "
                        f"fences={str(val.had_markdown_fences):5s} "
                        f"ttft={inf.ttft_ms:6.1f}ms tpot={inf.tpot_ms:5.1f}ms "
                        f"tps={inf.throughput_tps:5.1f} tok={inf.output_tokens:3d} "
                        f"f1_exact={m_exact.f1:.2f} f1_parent={m_parent.f1:.2f}"
                    )

                n = len(smoke_cases)
                summary_rows.append(
                    {
                        "model": model_name,
                        "mode": mode,
                        "config": f"{model_name} ({mode})",
                        "cr": 100.0 * compilable_count / n,
                        "mean_ttft_ms": sum(ttfts) / n,
                        "mean_tpot_ms": sum(tpots) / n,
                        "mean_tps": sum(tpss) / n,
                        "mean_lat_s": sum(latencies) / n,
                        "mean_f1_exact": sum(exact_f1s) / n,
                        "mean_f1_parent": sum(parent_f1s) / n,
                        "gpu_layers": model.n_gpu_layers_effective,
                    }
                )

    print("\n=== SMOKE TEST SUMMARY ===")
    header = (
        f"{'Configuration':30s} | {'CR %':>6s} | {'TTFT(ms)':>8s} | {'TPOT(ms)':>8s} | "
        f"{'TPS':>6s} | {'Lat(s)':>6s} | {'F1-Ex':>5s} | {'F1-Pa':>5s} | {'GPU':>3s}"
    )
    print(header)
    print("-" * len(header))
    for row in summary_rows:
        print(
            f"{row['config']:30s} | {row['cr']:6.1f} | {row['mean_ttft_ms']:8.1f} | "
            f"{row['mean_tpot_ms']:8.1f} | {row['mean_tps']:6.1f} | {row['mean_lat_s']:6.2f} | "
            f"{row['mean_f1_exact']:5.2f} | {row['mean_f1_parent']:5.2f} | {row['gpu_layers']:3d}"
        )

    # Print TPOT overhead comparison per model
    by_key = {(r["model"], r["mode"]): r for r in summary_rows}
    print("\n=== GBNF TPOT OVERHEAD VS FREE ===")
    for model_cfg in cfg["models"]:
        mname = model_cfg["name"]
        r_free = by_key.get((mname, "free"))
        r_gbnf = by_key.get((mname, "gbnf"))
        if r_free and r_gbnf and r_free["mean_tpot_ms"] > 0:
            oh = ((r_gbnf["mean_tpot_ms"] - r_free["mean_tpot_ms"]) / r_free["mean_tpot_ms"]) * 100.0
            print(
                f"  {mname}: free={r_free['mean_tpot_ms']:.1f} ms/tok -> "
                f"gbnf={r_gbnf['mean_tpot_ms']:.1f} ms/tok ({oh:+.1f}%)"
            )

    if sample_7b_free:
        print(
            f"\n=== FULL OUTPUT: Qwen2.5-7B-Instruct (free) [{sample_7b_free['case_id']}] "
            f"(stage={sample_7b_free['stage']}, fences={sample_7b_free['fences']}) ==="
        )
        print(sample_7b_free["rule"])
        if sample_7b_free["lucene"]:
            print("\n--- Transpiled Lucene Query (7B free) ---")
            print(sample_7b_free["lucene"])
        elif sample_7b_free["error"] != "none":
            print(f"\n--- Validation Error (7B free): {sample_7b_free['error']} ---")

    if sample_7b_gbnf:
        print(f"\n=== FULL OUTPUT: Qwen2.5-7B-Instruct (gbnf) [{sample_7b_gbnf['case_id']}] ===")
        print(sample_7b_gbnf["rule"])
        print("\n--- Transpiled Lucene Query (7B gbnf) ---")
        print(sample_7b_gbnf["lucene"])

    if gbnf_failures > 0:
        print(f"\n[smoke] FAILED: {gbnf_failures} GBNF run(s) did not compile in pySigma.")
        return 1

    print("\n[smoke] PASSED: 100% GBNF compilability achieved across all tested cases.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
