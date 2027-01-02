"""Tool context and multi-file ranking for local Sunbeam requests."""

import hashlib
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
_QUANTITY: Final = re.compile(
    r"\b(?:how many|min(?:imum)?|max(?:imum)?|upper|lower|window|boundar(?:y|ies)|"
    r"(?:cap|limit|count|size|threshold|timeout|second|byte|port|number|duration|interval|delay|seed)s?)\b"
    r"|몇|얼마|상한|하한|크기|기준|숫자|한도|시간|최대|최소|제한|번호|타임아웃|포트|개수|바이트",
    re.IGNORECASE,
)
_NUMBER: Final = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?!\w)")
_BOUND: Final = re.compile(r"[<>]=?\s*[-+]?\d|\[\s*[-+]?\d+\s*:|:\s*[-+]?\d+\s*\]")
_WORD: Final = re.compile(r"[a-z]{4,}")
_TERM: Final = re.compile(r"[a-z]{3,}|[0-9]+|[가-힣]{2,}")
_CAMEL: Final = re.compile(r"([a-z])([A-Z])")
_CONDITION: Final = re.compile(r"(?:if|elif|while|case|except)\b", re.ASCII)
_RESULT: Final = re.compile(r"(?:return|yield|raise)\b", re.ASCII)
_ASSIGN: Final = re.compile(r"[^!=<>]=[^=]")
_LITERAL: Final = re.compile(r"""['"]|\b\d+\b""", re.ASCII)
LINE_PROBE: Final = "The most important line in this output is: `"


def document_key(items: list[str]) -> bytes:
    """Preserve item boundaries even when strings contain embedded newlines."""
    h = hashlib.blake2b(digest_size=32)
    for item in items:
        data = item.encode()
        h.update(len(data).to_bytes(8, "little"))
        h.update(data)
    return h.digest()


def token_windows(rows: list[list[int]], limit: int):
    """Keep complete lines together and cap an oversized line at one window."""
    start = 0
    while start < len(rows):
        end, size = start, 0
        while end < len(rows):
            length = min(len(rows[end]), limit)
            if size + length > limit:
                break
            size += length
            end += 1
        yield end, size, [row[:limit] for row in rows[start:end]]
        start = end


def context_of(state, source):
    parts = [
        ("Task", state.get("task")),
        ("Earlier commands", "\n".join(state.get("commands") or [])[-FIELD_CHARS:]),
        ("Agent", state.get("said")),
        ("Command", source),
    ]
    return "\n".join(f"{name}: {text[:FIELD_CHARS]}" for name, text in parts if text)


def ranking_inputs(request):
    state = request.get("state") or {}
    intent = (state.get("intent") or state.get("task") or "")[:FIELD_CHARS]
    probes = {name: q["probe"].replace("{intent}", intent or "the result") for name, q in request["questions"].items()}
    # Only OMP's generic line probe needs the intent supplied separately.
    query = intent.strip() if probes == {"line": LINE_PROBE} else ""
    return request["items"], probes, context_of(state, request.get("source")), query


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


def _quantity_terms(query: str) -> set[str] | None:
    # Do not count the grep expression itself as evidence of user intent.
    intent = query.partition("\n")[0]
    return set(_WORD.findall(intent.lower())) if _QUANTITY.search(intent) else None


def readout_profile(items: list[str], probes: list[str], context: str | None) -> str:
    """Only use the trained head on the line-ranking tasks it was evaluated on."""
    if len(probes) != 1:
        return "base"
    # Only score_search sends None. A custom HTTP probe can have an empty
    # context and grep-shaped rows without being part of a multi-file search.
    if context is None:
        return "search" if _quantity_terms(probes[0]) is None else "quantity"
    if _MATCH.match(items[0]):
        if not context and len(items) >= _MIN_FILE_LINES and _quantity_terms(probes[0]) is None:
            return "single"
        return "base"
    return "text" if probes[0] == LINE_PROBE else "base"


def _line_weight(line: str, quantity_terms: set[str] | None) -> float:
    """Distinguish values in source from the digits in a grep location."""
    body = line.split(":", 2)[2]
    weight = 1.0 if _LITERAL_SETTING.match(body) else math.sqrt(min(len(line), _LENGTH_CAP_CHARS) / _LENGTH_CAP_CHARS)
    if quantity_terms is not None:
        code = body.partition("#")[0]
        if _NUMBER.search(code):
            # An inline bound can be the answer even when a nearby declaration
            # wins on density. Require a query term before giving it extra weight.
            if _BOUND.search(code) and not quantity_terms.isdisjoint(_WORD.findall(code.lower())):
                return weight * 4
            return weight * 1.3
    return weight


def _terms(text: str) -> set[str]:
    return set(_TERM.findall(_CAMEL.sub(r"\1 \2", text).lower()))


def _rerank(documents: list[list[str]], scores: list[float], query: str) -> list[float]:
    """Apply the delivery-reward head after pairwise hard-negative training."""
    terms = _terms(query)
    paths = [line.partition(":")[0] for doc in documents for line in doc]
    groups: dict[str, list[int]] = {}
    for i, path in enumerate(paths):
        groups.setdefault(path, []).append(i)

    best = max(scores)
    adjusted = scores.copy()
    lines = [line for doc in documents for line in doc]
    for path, indices in groups.items():
        indices.sort(key=scores.__getitem__, reverse=True)
        peak = scores[indices[0]]
        path_match = min(3, len(terms & _terms(path))) / 3
        for rank, i in enumerate(indices, 1):
            body = lines[i].split(":", 2)[2].strip()
            match = min(3, len(terms & _terms(body))) / 3
            relative = scores[i] / (peak + 1e-10)
            neighbor = max(
                scores[i - 1] if i and paths[i - 1] == path else 0,
                scores[i + 1] if i + 1 < len(paths) and paths[i + 1] == path else 0,
            )
            # The fitted head measured string lengths in UTF-16 code units.
            width = min(1.0, math.log1p(len(body.encode("utf-16-le", "surrogatepass")) // 2) / 5.5)
            delta = (
                -0.5364575927171822 * (peak / (best + 1e-10))
                + 0.08284095835690093 * relative
                - 0.043206210999502045 / rank
                + 0.2336020710526491 * ((scores[i] - neighbor) / (peak + 1e-10))
                - 0.34032890148429906 * width
                + 0.13387947235255593 * match
                + 0.17575180331037504 * path_match
                - 0.07880271995513065 * bool(_CONDITION.match(body))
                + 0.19802105779704512 * bool(_RESULT.match(body))
                + 0.4171791646009394 * bool(_ASSIGN.search(body))
                + 0.29780671492652366 * bool(_LITERAL.search(body))
                + 0.14709655185830164 * body.startswith(("#", "import ", "from ", "def ", "class ", "@"))
                - 0.05176054138424244 * (relative * width)
                + 0.1895159550666936 * (relative * match)
            )
            adjusted[i] *= math.exp(max(-1.0, min(1.0, delta)))
    scale = max(1.0, max(adjusted))
    return [value / scale for value in adjusted]


def score_search(
    score: Callable[[list[str], list[str], str | None, float], tuple[list[list[float]], int]],
    documents: list[list[str]],
    query: str,
    deadline: float,
) -> tuple[list[list[float]], int]:
    """Rank each file against the first intent line, not trailing tool instructions."""
    query = query.strip().partition("\n")[0].strip()
    scores: list[float] = []
    tokens = 0
    terms = _quantity_terms(query)
    for document in documents:
        (part,), used = score(document, [query], None, deadline)
        # OMP packs nearby hits into a character budget. Partly counter the advantage
        # of dense short rows, without rewarding arbitrarily long lines.
        scores.extend(value * _line_weight(line, terms) for line, value in zip(document, part, strict=True))
        tokens += used
    # Preserve ordering across files without clipping strong matches into ties.
    peak = max(scores, default=0)
    if peak > 1:
        scores = [value / peak for value in scores]
    return [_rerank(documents, scores, query)], tokens
