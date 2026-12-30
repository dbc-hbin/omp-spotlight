"""Select one Windows GPU runtime without loading either driver in the HTTP process."""

import os
import sys
from pathlib import Path


def select_backend() -> str:
    """Prefer existing ROCm installations; allow explicit selection on dual-GPU hosts."""
    requested = os.environ.get("OMP_SPOTLIGHT_BACKEND")
    if requested is not None:
        if requested not in ("rocm", "cuda"):
            raise ValueError("OMP_SPOTLIGHT_BACKEND must be rocm or cuda")
        return requested
    hip = Path(sys.prefix) / "Lib/site-packages/_rocm_sdk_core/bin/amdhip64_7.dll"
    system = os.environ.get("SystemRoot")
    if system and not hip.is_file() and (Path(system) / "System32/nvcuda.dll").is_file():
        return "cuda"
    return "rocm"


BACKEND = select_backend()
