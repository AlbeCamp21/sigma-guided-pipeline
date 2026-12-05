"""Sigma Guided Pipeline package."""

from __future__ import annotations

import ctypes
from pathlib import Path
import sys


def _preload_pip_cuda_libs() -> None:
    """Preload pip-installed CUDA 12 runtime libraries so llama_cpp resolves them cleanly."""
    site_packages_dirs = [Path(p) for p in sys.path if "site-packages" in p]
    lib_patterns = [
        "nvidia/cuda_runtime/lib/libcudart.so.12",
        "nvidia/cublas/lib/libcublasLt.so.12",
        "nvidia/cublas/lib/libcublas.so.12",
    ]
    for sp in site_packages_dirs:
        for rel in lib_patterns:
            candidate = sp / rel
            if candidate.is_file():
                try:
                    ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


_preload_pip_cuda_libs()
