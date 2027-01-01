# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx==0.33.0", "numpy==2.4.6", "safetensors==0.8.0"]
# ///
# ─── How to run ───
# .venv/bin/python -B -P "$PWD/recall/rank.py" < request.json
"""Rerank one bounded line selection with the local Medium model and a joint adapter."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recall.adapter import MAX_BYTES, Domain, joint_path, parse_request, verify_metadata


def _rank(domain: Domain, query: str, lines: list[str]) -> tuple[list[float], int]:
    """Keep the worker's native profile choice and adapt only query projections."""
    pressure = subprocess.check_output(
        ["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"], timeout=2,
    )
    if pressure.strip() != b"1":
        raise SystemExit(3)
    path = joint_path(domain)

    import mlx.core as mx
    from model import DEFAULT, REVISION, SUNBEAM, local_medium
    from ranking import LINE_PROBE, context_of
    from sunbeam_mlx import SunbeamScorer, configure_runtime
    from sunbeam_readout import Readout
    from sunbeam_worker import _ranking_score

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise SystemExit(3)
    configure_runtime(four_bit=True)
    mx.set_cache_limit(32 << 20)
    mx.set_memory_limit(768 << 20)
    factors, metadata = mx.load(str(path), return_metadata=True)
    verify_metadata(domain, metadata)
    correction = factors.pop("readout")
    folder = local_medium(DEFAULT) or (
        Path.home() / ".cache/huggingface/hub" / ("models--" + SUNBEAM.replace("/", "--")) / "snapshots" / REVISION
    )
    peaks: list[mx.array] = []

    class JointScorer(SunbeamScorer):
        def _features(self, batch: list[tuple[mx.array, Readout]]) -> None:
            routed = []
            for ids, readout in batch:
                if not readout.prefill:
                    base = readout.adapters
                    merged = factors if not base else {
                        k: mx.concatenate([v, factors[k]], axis=1 if k.endswith(".a") else 0)
                        for k, v in base.items()
                    }
                    # replace shares the feature list consumed by the original native head.
                    readout = replace(readout, adapters=merged)
                routed.append((ids, readout))
            super()._features(routed)
            for _, readout in routed:
                if not readout.prefill:
                    # First statistic, eight heads per global layer, in layer order.
                    peaks.append(mx.concatenate([x[:, :8] for x in readout.features], axis=1))

    scorer = JointScorer(folder, DEFAULT)
    if scorer.depth != 15 or scorer.group_size != 32:
        raise SystemExit(4)
    rank = _ranking_score(scorer, DEFAULT)
    context = context_of({"task": query}, "read" if domain == "code" else "grep")
    (prior,), tokens = rank(lines, [LINE_PROBE], context, None)
    # Normalize over all candidates, not independently within tokenizer windows.
    x = mx.clip(mx.concatenate(peaks, axis=0), -15, 0)
    if x.shape != (len(lines), 24) or len(prior) != len(lines):
        raise SystemExit(4)
    centered = x - mx.mean(x, axis=0)
    normalized = mx.clip(centered * mx.rsqrt(mx.mean(centered * centered, axis=0) + 1e-5), -5, 5)
    p = mx.clip(mx.array(prior, dtype=mx.float32), 1e-6, 1 - 1e-6)
    scores = mx.sigmoid(mx.log(p) - mx.log1p(-p) + normalized @ correction)
    return scores.tolist(), tokens


if __name__ == "__main__":
    try:
        domain, query, lines = parse_request(sys.stdin.buffer.read(MAX_BYTES + 1))
    except (ValueError, RecursionError) as error:
        raise SystemExit(2) from error
    try:
        scores, tokens = _rank(domain, query, lines)
        print(json.dumps({"scores": scores, "domain": domain, "tokens": tokens}, allow_nan=False))
    except (ImportError, OSError, RuntimeError, ValueError, TypeError, LookupError, subprocess.SubprocessError):
        raise SystemExit(1) from None
