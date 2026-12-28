"""Tool context and multi-file ranking for local Sunbeam requests."""

import math
import re
from collections.abc import Callable
from itertools import pairwise
from typing import Final

# Window times vary by about a third, so give up only if even a faster pace would miss the deadline.
FASTER_PACE: Final = 0.7
WINDOW_TOKENS: Final = 8000
FIELD_CHARS: Final = 2000
PROBE: Final = "To get {intent}, the key line is: `"
_MATCH: Final = re.compile(r"([^:\n]+):[0-9]+:")
_LITERAL_SETTING: Final = re.compile(
    r"\s*(?:export\s+)?(?:(?:const|static|final)\s+)?[A-Z_][A-Z_0-9]+\s*"
    r"""(?::[^=\n]+)?=\s*(?:["'`]|[+-]?\d|(?:true|false|True|False)\b)"""
)
_MIN_FILE_LINES: Final = 16
_MAX_FILES: Final = 8
_LENGTH_CAP_CHARS: Final = 256


def context_of(state, source):
    parts = [
        ("Task", state.get("task")),
        ("Earlier commands", "\n".join(state.get("commands") or [])[-FIELD_CHARS:]),
        ("Agent", state.get("said")),
        ("Command", source),
    ]
    return "\n".join(f"{name}: {text[:FIELD_CHARS]}" for name, text in parts if text)


def search_documents(items: list[str]) -> list[list[str]]:
    """Separate contiguous path:line:match blocks without reordering OMP's rows.

    Tiny fragments have little context and each file costs a separate prefill.
    Keep mixed output and broad searches on the normal windowed path.
    """
    starts = [0]
    previous = None
    for index, item in enumerate(items):
        match = _MATCH.match(item)
        if not match:
            return []
        path = match[1]
        if index and path != previous:
            if index - starts[-1] < _MIN_FILE_LINES or len(starts) >= _MAX_FILES:
                return []
            starts.append(index)
        previous = path
    if len(starts) == 1 or len(items) - starts[-1] < _MIN_FILE_LINES:
        return []
    starts.append(len(items))
    return [items[start:end] for start, end in pairwise(starts)]


def _length_weight(line: str) -> float:
    """A short setting can contain the entire answer, unlike a short reference to it."""
    body = line.split(":", 2)[2]
    if _LITERAL_SETTING.match(body):
        return 1.0
    return math.sqrt(min(len(line), _LENGTH_CAP_CHARS) / _LENGTH_CAP_CHARS)


def score_search(
    score: Callable[[list[str], list[str], str, float], tuple[list[list[float]], int]],
    documents: list[list[str]],
    query: str,
    deadline: float,
) -> tuple[list[list[float]], int]:
    """Score each file against the actual task, sharing the original request deadline."""
    scores: list[float] = []
    tokens = 0
    for document in documents:
        (part,), used = score(document, [query], "", deadline)
        # OMP packs nearby hits into a character budget. Partly counter the advantage
        # of dense short rows, without rewarding arbitrarily long lines.
        scores.extend(value * _length_weight(line) for line, value in zip(document, part, strict=True))
        tokens += used
    return [scores], tokens
