"""One GPU context per active burst. Standby loads CPU libraries only."""

import os
import sys
import time
from functools import cache
from pathlib import Path

from backend import BACKEND
from ranking import LINE_PROBE, context_of, score_search, search_documents


def prepare(log: bool, depth: int) -> int:
    global _depth
    _depth = depth
    if log:
        sys.stdout = sys.stderr = Path(__file__).with_name("server.log").open("a", encoding="utf-8", buffering=1)
    from native_score import Scorer

    print(f"standby pid={os.getpid()} backend={Scorer.__module__} depth={depth}", flush=True)
    return os.getpid()


@cache
def scorer():
    from native_score import Scorer

    return Scorer(_depth)


def warm():
    scorer().score(["warm", "up"], ["ready?"])
    print("ready CUDA" if BACKEND == "cuda" else "ready HIP gfx1201", flush=True)


def park():
    scorer().park()
    print("parked: CPU cache cleared", flush=True)


def rank_recall(domain: str, query: str, lines: list[str], deadline: float):
    """Match the MLX reranker. A grep-shaped result is still one recall document."""
    if time.monotonic() >= deadline:
        raise TimeoutError("queue deadline")
    context = context_of({"task": query}, "read" if domain == "code" else "grep")
    (scores,), tokens = scorer().score(lines, [LINE_PROBE], context, deadline, recall=domain)
    return {"domain": domain, "scores": scores, "tokens": tokens}


def rank(items, probes, context, query, deadline):
    start = time.perf_counter()
    if time.monotonic() >= deadline:
        raise TimeoutError("queue deadline")
    documents = search_documents(items) if query else []
    worker = scorer()
    worker.backbone.g.peak = 0
    worker.backbone.g.reserved = 0
    if documents:
        worker.prime_search(documents, query, deadline)
        scores, tokens = score_search(worker.score, documents, query, deadline)
    else:
        scores, tokens = worker.score(items, list(probes.values()), context, deadline)
    elapsed = (time.perf_counter() - start) * 1000
    print(
        f"{len(items)} items, {len(probes)} questions, {tokens} tokens, {elapsed:.2f} ms, "
        f"arena_used={worker.backbone.g.peak >> 20} reserved={worker.backbone.g.reserved >> 20} MiB",
        flush=True,
    )
    return {name: {"scores": row} for name, row in zip(probes, scores, strict=True)}, tokens
