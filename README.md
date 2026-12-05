# Sigma Guided Pipeline

Reproducible experimental pipeline for undergraduate thesis research (TRL 3 proof of concept):
**Design and Evaluation of an Automatic Sigma Rule Generation Pipeline Using Local Language Models with Guided Decoding**.

This repository implements an end-to-end local pipeline that transforms unstructured Cyber Threat Intelligence (CTI) reports into executable Sigma detection rules (YAML), comparing unconstrained probabilistic decoding (`free`) against formal context-free grammar guided decoding (`gbnf`) across two local Qwen2.5 models (`Qwen2.5-3B-Instruct` and `Qwen2.5-7B-Instruct`).

## Repository Structure

```text
sigma-guided-pipeline/
├── config.yaml                    # Centralized parameters (paths, seeds, inference, models)
├── requirements.txt               # Python dependencies
├── data/
│   ├── raw/                       # Downloaded TRAM2 and AnnoCTR corpora (gitignored)
│   └── benchmark_100.jsonl        # 60 TRAM2 + 40 AnnoCTR curated benchmark cases
├── models/                        # Downloaded GGUF weights (gitignored) + models_manifest.json
├── grammars/
│   └── sigma_canonical.gbnf       # Canonical Sigma GBNF grammar for llama.cpp
├── prompts/
│   └── sigma_system.txt           # Single 4-block English system prompt
├── src/
│   ├── db.py                      # SQLite schema and idempotent persistence helpers
│   ├── m1_ingest.py               # Deterministic cleaning, <=1024 token control, prompt assembly
│   ├── m2_inference.py            # llama-cpp-python wrapper (free vs GBNF, streaming TTFT/TPOT)
│   ├── m3_validator.py            # 3-stage deterministic cascade (PyYAML -> Sigma schema -> pySigma)
│   └── m4_evaluator.py            # MITRE ATT&CK extraction, Exact vs Parent matching, P/R/F1
├── scripts/
│   ├── 00_download_models.py      # Download Q4_K_M GGUF weights and compute SHA-256 manifest
│   ├── 01_curate_dataset.py       # Download, filter, deduplicate, and stratify TRAM2 + AnnoCTR
│   ├── 02_smoke_test.py           # 3-case pilot across all 4 configurations
│   ├── 03_run_benchmark.py        # Block 1 (400 main runs) + Block 2 (240 stability runs)
│   ├── 04_run_ablation.py         # K=1, K=2 error-feedback retries on failed 7B-free cases
│   └── 05_analyze_export.py       # Export 300 DPI PNG figures, LaTeX tables, and summary report
├── tests/
│   ├── test_grammar.py            # GBNF loading in LlamaGrammar and pySigma compatibility
│   ├── test_m3_validator.py       # Stage-by-stage validator unit tests
│   └── test_m4_evaluator.py       # Exact vs Parent ATT&CK evaluation unit tests
└── results/
    ├── experiments.db             # SQLite database with idempotent run persistence
    ├── figures/                   # 300 DPI PNG figures for LaTeX / Overleaf
    ├── tables/                    # tabularx LaTeX tables
    └── summary_report.md          # Complete quantitative and qualitative summary
```

## Setup

Create a Python 3.11+ virtual environment and install `llama-cpp-python` with CUDA support:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install llama-cpp-python --only-binary=llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124
pip install -r requirements.txt
python -c "import llama_cpp; assert llama_cpp.llama_supports_gpu_offload(), 'CUDA offload unavailable'"
```

## Execution Workflow

1. Run unit tests:
   ```bash
   pytest -v
   ```
2. Download local GGUF models and record SHA-256 hashes:
   ```bash
   python scripts/00_download_models.py
   ```
3. Download and curate the 100-case real CTI benchmark (`60 TRAM2 + 40 AnnoCTR`):
   ```bash
   python scripts/01_curate_dataset.py
   ```
4. Execute the 3-case smoke test across all 4 configurations:
   ```bash
   python scripts/02_smoke_test.py
   ```
5. Execute the full experimental benchmark (idempotent and resumable via SQLite):
   ```bash
   python scripts/03_run_benchmark.py --all
   ```
6. Execute the retry ablation study on failed `Qwen2.5-7B-Instruct` (`free`) cases:
   ```bash
   python scripts/04_run_ablation.py
   ```
7. Analyze results and export figures, LaTeX tables, and summary report:
   ```bash
   python scripts/05_analyze_export.py
   ```
