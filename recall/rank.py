# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx==0.33.0", "numpy==2.4.6", "safetensors==0.8.0"]
# ///
# ─── How to run ───
# .venv/bin/python -B -P "$PWD/recall/rank.py" < request.json
"""Rerank bounded line selections. Only model weights survive a request."""

from __future__ import annotations

import ctypes
import json
import select
import sys
from collections.abc import Callable
from copy import copy
from functools import cache, lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recall.adapter import MAX_BYTES, Domain, joint_path, parse_request, verify_metadata

if TYPE_CHECKING:
    import mlx.core as mx
    from sunbeam_mlx import SunbeamScorer


def _normal_pressure() -> bool:
    """Read the same macOS VM signal without spawning sysctl on each request."""
    level = ctypes.c_int()
    size = ctypes.c_size_t(ctypes.sizeof(level))
    status = ctypes.CDLL(None).sysctlbyname(
        b"kern.memorystatus_vm_pressure_level", ctypes.byref(level), ctypes.byref(size), None, 0,
    )
    return status == 0 and level.value == 1


@cache
def _scorer_factory() -> Callable[[str, dict[str, mx.array]], tuple[SunbeamScorer, list[mx.array]]]:
    """Build the local model once per burst. Do not cache input tokens, scores or KV pairs."""
    import mlx.core as mx
    from model import DEFAULT, REVISION, SUNBEAM, local_medium
    from sunbeam_kv import DocumentCache
    from sunbeam_mlx import SunbeamScorer, configure_runtime
    from sunbeam_readout import Readout
    from sunbeam_worker import _MEDIUM_FILES, _medium_profiles

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise SystemExit(3)
    configure_runtime(four_bit=True)
    mx.set_cache_limit(32 << 20)
    mx.set_memory_limit(768 << 20)
    folder = local_medium(DEFAULT) or (
        Path.home() / ".cache/huggingface/hub" / ("models--" + SUNBEAM.replace("/", "--")) / "snapshots" / REVISION
    )

    class JointScorer(SunbeamScorer):
        peaks: list[mx.array]

        def _features(self, batch: list[tuple[mx.array, Readout]]) -> None:
            super()._features(batch)
            for _, readout in batch:
                if not readout.prefill:
                    # First statistic, eight heads per global layer, in layer order.
                    self.peaks.append(mx.concatenate([x[:, :8] for x in readout.features], axis=1))

    scorer = JointScorer(folder, DEFAULT)
    if scorer.depth != 15 or scorer.group_size != 32:
        raise SystemExit(4)

    @lru_cache(maxsize=1)
    def profiles(_generation: tuple[tuple[int, ...], ...]) -> dict[str, JointScorer]:
        """Refresh only the profiles when a checkpoint changes between requests."""
        return _medium_profiles(scorer, recall=True)

    def for_request(profile, factors):
        generation = tuple(
            (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
            for st in map(Path.stat, _MEDIUM_FILES)
        )
        branch = copy(profiles(generation)[profile])
        branch._documents = DocumentCache()
        branch.peaks = []
        # _ask passes these to every query window; document prefill never sees them.
        branch.adapters = factors if not branch.adapters else {
            k: mx.concatenate([v, factors[k]], axis=1 if k.endswith(".a") else 0)
            for k, v in branch.adapters.items()
        }
        return branch, branch.peaks

    return for_request


def _rank(domain: Domain, query: str, lines: list[str]) -> tuple[list[float], int]:
    """The profile copies share this request's peaks and document cache only."""
    if not _normal_pressure():
        raise SystemExit(3)
    path = joint_path(domain)
    import mlx.core as mx
    from ranking import LINE_PROBE, context_of, readout_profile

    factors, metadata = mx.load(str(path), return_metadata=True)
    verify_metadata(domain, metadata)
    correction = factors.pop("readout")
    context = context_of({"task": query}, "read" if domain == "code" else "grep")
    probes = [LINE_PROBE]
    scorer, peaks = _scorer_factory()(readout_profile(lines, probes, context), factors)
    (prior,), tokens = scorer.score(lines, probes, context)
    # Normalize over all candidates, not independently within tokenizer windows.
    x = mx.clip(mx.concatenate(peaks, axis=0), -15, 0)
    if x.shape != (len(lines), 24) or len(prior) != len(lines):
        raise SystemExit(4)
    centered = x - mx.mean(x, axis=0)
    normalized = mx.clip(centered * mx.rsqrt(mx.mean(centered * centered, axis=0) + 1e-5), -5, 5)
    p = mx.clip(mx.array(prior, dtype=mx.float32), 1e-6, 1 - 1e-6)
    scores = mx.sigmoid(mx.log(p) - mx.log1p(-p) + normalized @ correction)
    return scores.tolist(), tokens


def _respond(data: bytes) -> None:
    """Validate one request before touching Metal. Never print input on failure."""
    try:
        domain, query, lines = parse_request(data)
    except (ValueError, RecursionError) as error:
        raise SystemExit(2) from error
    try:
        scores, tokens = _rank(domain, query, lines)
        print(json.dumps({"scores": scores, "domain": domain, "tokens": tokens}, allow_nan=False), flush=True)
    except (ImportError, OSError, RuntimeError, ValueError, TypeError, LookupError):
        raise SystemExit(1) from None


if __name__ == "__main__":
    if sys.argv[1:] == ["--stream"]:
        while select.select([sys.stdin], [], [], 12)[0]:
            packet = sys.stdin.buffer.readline(MAX_BYTES + 2)
            if not packet:
                break
            if not packet.endswith(b"\n"):
                raise SystemExit(2)
            _respond(packet[:-1])
            del packet
    else:
        _respond(sys.stdin.buffer.read(MAX_BYTES + 1))
