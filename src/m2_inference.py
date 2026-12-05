"""Module M2: Local llama-cpp-python inference wrapper with GBNF and streaming telemetry."""

from __future__ import annotations

import gc
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from llama_cpp import Llama, LlamaGrammar


def resolve_model_path(
    models_dir: str | Path,
    model_cfg: Dict[str, Any],
    manifest_path: Optional[str | Path] = None,
) -> Path:
    """Resolve single or sharded GGUF entrypoint path for a configured model."""
    base_dir = Path(models_dir)
    direct = base_dir / model_cfg["filename"]
    if direct.is_file():
        return direct

    if manifest_path is not None and Path(manifest_path).is_file():
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        entry = manifest.get("models", {}).get(model_cfg["key"])
        if entry and entry.get("entrypoint"):
            candidate = base_dir / entry["entrypoint"]
            if candidate.is_file():
                return candidate

    stem = Path(model_cfg["filename"]).stem
    shards = sorted(base_dir.glob(f"{stem}-*-of-*.gguf"))
    if shards:
        return shards[0]

    return direct


@dataclass(frozen=True)
class InferenceResult:
    """Output and timing telemetry from a single inference call."""

    raw_output: str
    input_tokens: int
    output_tokens: int
    ttft_ms: float
    tpot_ms: float
    throughput_tps: float
    decode_tps: float
    total_latency_s: float
    n_gpu_layers_effective: int
    use_grammar: bool


class LocalSigmaModel:
    """Unified llama-cpp-python interface toggling free vs GBNF decoding."""

    def __init__(
        self,
        model_path: str | Path,
        grammar_path: str | Path,
        n_ctx: int = 2048,
        n_batch: int = 512,
        n_gpu_layers: int = -1,
        fallback_gpu_layers: Sequence[int] = (26, 24, 20, 16, 12, 0),
        seed: int = 42,
        verbose: bool = False,
    ) -> None:
        self.model_path = Path(model_path)
        self.grammar_path = Path(grammar_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        if not self.grammar_path.is_file():
            raise FileNotFoundError(f"Grammar file not found: {self.grammar_path}")

        self._grammar_text = self.grammar_path.read_text(encoding="utf-8")
        # Validate grammar syntax eagerly before allocating model memory.
        _ = LlamaGrammar.from_string(self._grammar_text, verbose=False)

        self.n_ctx = int(n_ctx)
        self.n_batch = int(n_batch)
        self.seed = int(seed)
        self.verbose = bool(verbose)
        self.llm: Optional[Llama] = None
        self.n_gpu_layers_effective: int = int(n_gpu_layers)

        candidates: List[int] = [int(n_gpu_layers)]
        for layers in fallback_gpu_layers:
            if int(layers) not in candidates:
                candidates.append(int(layers))

        last_error: Optional[Exception] = None
        for candidate in candidates:
            try:
                self.llm = Llama(
                    model_path=str(self.model_path),
                    n_ctx=self.n_ctx,
                    n_batch=self.n_batch,
                    n_gpu_layers=candidate,
                    seed=self.seed,
                    verbose=self.verbose,
                )
                self.n_gpu_layers_effective = candidate
                break
            except Exception as exc:  # pragma: no cover - hardware-dependent OOM fallback
                last_error = exc
                self.llm = None
                gc.collect()

        if self.llm is None:
            raise RuntimeError(
                f"Failed to load model {self.model_path} across GPU layer candidates {candidates}: {last_error}"
            )

    def _estimate_messages_tokens(self, messages: List[Dict[str, str]]) -> int:
        """Count prompt tokens using the loaded model tokenizer."""
        assert self.llm is not None
        serialized = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        return len(self.llm.tokenize(serialized.encode("utf-8"), add_bos=True))

    def generate(
        self,
        messages: List[Dict[str, str]],
        use_grammar: bool,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        seed: Optional[int] = None,
    ) -> InferenceResult:
        """Run streaming chat completion and collect TTFT, TPOT, and throughput."""
        if self.llm is None:
            raise RuntimeError("Model has been closed.")

        # Reset KV cache before each independent inference for deterministic latency and output.
        self.llm.reset()

        grammar = (
            LlamaGrammar.from_string(self._grammar_text, verbose=False)
            if use_grammar
            else None
        )
        effective_seed = self.seed if seed is None else int(seed)
        input_tokens = self._estimate_messages_tokens(messages)

        chunks: List[str] = []
        t_first: Optional[float] = None
        t0 = time.perf_counter()

        stream = self.llm.create_chat_completion(
            messages=messages,
            temperature=float(temperature),
            max_tokens=int(max_tokens),
            seed=effective_seed,
            grammar=grammar,
            stream=True,
        )

        usage_prompt_tokens: Optional[int] = None
        usage_completion_tokens: Optional[int] = None

        for part in stream:
            usage = part.get("usage")
            if isinstance(usage, dict):
                if usage.get("prompt_tokens") is not None:
                    usage_prompt_tokens = int(usage["prompt_tokens"])
                if usage.get("completion_tokens") is not None:
                    usage_completion_tokens = int(usage["completion_tokens"])

            choices = part.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            content = delta.get("content")
            if content:
                if t_first is None:
                    t_first = time.perf_counter()
                chunks.append(content)

        t_end = time.perf_counter()
        raw_output = "".join(chunks)

        if t_first is None:
            t_first = t_end

        if usage_prompt_tokens is not None:
            input_tokens = usage_prompt_tokens

        if usage_completion_tokens is not None:
            output_tokens = usage_completion_tokens
        elif raw_output:
            output_tokens = len(
                self.llm.tokenize(raw_output.encode("utf-8"), add_bos=False)
            )
        else:
            output_tokens = 0

        total_latency_s = max(t_end - t0, 1e-6)
        ttft_ms = max(t_first - t0, 0.0) * 1000.0
        gen_time_s = max(t_end - t_first, 1e-6)
        tpot_ms = (gen_time_s / max(output_tokens - 1, 1)) * 1000.0 if output_tokens > 0 else 0.0
        throughput_tps = output_tokens / total_latency_s
        decode_tps = output_tokens / gen_time_s if output_tokens > 0 else 0.0

        return InferenceResult(
            raw_output=raw_output,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            throughput_tps=throughput_tps,
            decode_tps=decode_tps,
            total_latency_s=total_latency_s,
            n_gpu_layers_effective=self.n_gpu_layers_effective,
            use_grammar=use_grammar,
        )

    def close(self) -> None:
        """Release underlying C++ model and VRAM resources."""
        if self.llm is not None:
            if hasattr(self.llm, "close"):
                self.llm.close()
            self.llm = None
            gc.collect()

    def __enter__(self) -> "LocalSigmaModel":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
