"""File-view continuity signals for OMP compaction briefs."""

import math
import re

from ._brief_parse import _header, _paths, _ranges, _turn
from .evidence import InvalidEvidence

_READ = re.compile(r"\b(?:read|view|open|cat|head|tail|show)\b", re.IGNORECASE)
_EDIT = re.compile(
    r"\b(?:edit(?:ed)?|str_replace|replace[d]?|patch(?:ed)?|write|"
    r"written|created?|updated?|insert(?:ed)?)\b",
    re.IGNORECASE,
)
_SEARCH = re.compile(
    r"\b(?:search(?:ed)?|grep|rg|find|matches?|lookup)\b", re.IGNORECASE
)
_RERUN = re.compile(
    r"\b(?:re-?run|rerun|retry|retried|repeat(?:ed)?|recheck(?:ed)?|"
    r"revisit(?:ed)?|again)\b",
    re.IGNORECASE,
)
_NAV = re.compile(
    r"\b(?:next|prev(?:ious)?|continue[d]?|follow(?:ed)?[- ]?up|"
    r"re-?read|re-?open|scroll(?:ed)?|jump(?:ed)?|navigat(?:e|ed|ion)|"
    r"further|later|same file)\b",
    re.IGNORECASE,
)
_SPACE = re.compile(r"\s+")


def _extent(spans: set[tuple[int, int]]) -> tuple[int, int] | None:
    if not spans:
        return None
    return min(a for a, _ in spans), max(b for _, b in spans)


def _overlap(
    a: tuple[int, int] | None, b: tuple[int, int] | None
) -> float:
    if a is None or b is None:
        return 0.0
    low = max(a[0], b[0])
    high = min(a[1], b[1])
    if high < low:
        return 0.0
    return (high - low + 1) / max(
        1, min(a[1] - a[0] + 1, b[1] - b[0] + 1)
    )


def _proximity(
    a: tuple[int, int] | None, b: tuple[int, int] | None
) -> float:
    if a is None or b is None:
        return 0.0
    if a[1] < b[0]:
        gap = b[0] - a[1]
    elif b[1] < a[0]:
        gap = a[0] - b[1]
    else:
        gap = 0
    return 1.0 / (1.0 + gap / 50.0)


def _near_turns(a: int | None, b: int | None) -> bool:
    return a is not None and b is not None and abs(a - b) <= 1


def _clip01(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, value))


def signals(
    items: list[str],
    probes: list[str],
    context: str,
    scores: list[list[float]],
) -> list[list[float]]:
    """Return 20 bounded file-view continuity features per item.

    Feature order:
      0 range present; 1 range width; 2 range overlap with request;
      3 range proximity to request; 4 request names item path;
      5 context names item path; 6 path recurrence frequency;
      7 path appeared earlier; 8 path appears later; 9 adjacent same path;
      10 nearby-turn same path; 11 best path-set affinity; 12 adjacent
      path-set affinity; 13 nearby range overlap; 14 follow-up navigation on
      a known path/range; 15 path reference without a view tool;
      16 rerun/revisit of a known path/range; 17 read/edit/search view in the
      active focus; 18 focused-path prior strength; 19 request-path prior
      contrast.

    All outputs are finite floats in [0, 1].  Empty items returns [].  When
    items are non-empty, score rows must be non-empty and aligned to items;
    values are clipped to [0, 1] without mutating inputs.  Features use the
    chronological item order for occurrence/revisit continuity, while score
    aggregation is invariant to row order.
    """
    if not isinstance(items, list) or not all(
        isinstance(x, str) for x in items
    ):
        raise InvalidEvidence("items must be a list of strings")
    if not isinstance(probes, list) or not all(
        isinstance(x, str) for x in probes
    ):
        raise InvalidEvidence("probes must be a list of strings")
    if not isinstance(context, str):
        raise InvalidEvidence("context must be a string")

    n = len(items)
    if n == 0:
        return []
    if not isinstance(scores, list) or not scores:
        raise InvalidEvidence("scores must contain at least one row")
    clean_scores: list[list[float]] = []
    for row in scores:
        if not isinstance(row, list) or len(row) != n:
            raise InvalidEvidence("score rows must align with items")
        values: list[float] = []
        for value in row:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise InvalidEvidence("scores must be numeric")
            value = float(value)
            if not math.isfinite(value):
                raise InvalidEvidence("scores must be finite")
            values.append(_clip01(value))
        clean_scores.append(values)

    texts = [_SPACE.sub(" ", item).strip() for item in items]
    headers = [_header(text) for text in texts]
    turns = [_turn(text) for text in texts]
    paths = [_paths(header) for header in headers]
    range_sets = [_ranges(header) for header in headers]
    spans = [_extent(spans) for spans in range_sets]
    has_range = [bool(spans) for spans in range_sets]

    read = [bool(_READ.search(header)) for header in headers]
    edit = [bool(_EDIT.search(header)) for header in headers]
    search = [bool(_SEARCH.search(header)) for header in headers]
    rerun = [bool(_RERUN.search(header)) for header in headers]
    navigation = [bool(_NAV.search(header)) for header in headers]

    request = " ".join([context, *probes])
    request_paths = _paths(request)
    context_paths = _paths(context)
    request_span = _extent(_ranges(request))
    focus = request_paths or context_paths
    request_navigation = bool(_NAV.search(request))

    frequency: dict[str, int] = {}
    for bag in paths:
        for path in bag:
            frequency[path] = frequency.get(path, 0) + 1

    def affinity(a: set[str], b: set[str]) -> float:
        return len(a & b) / max(1, len(a | b))

    result: list[list[float]] = []
    for i in range(n):
        own_paths = paths[i]
        own_span = spans[i]
        own_turn = turns[i]
        view_known = bool(own_paths or own_span)
        query_path = bool(own_paths & request_paths)
        context_path = bool(own_paths & context_paths)
        focused = bool(own_paths & focus)
        repeats = max((frequency[p] for p in own_paths), default=0)
        seen_before = any(own_paths & paths[j] for j in range(i))
        seen_after = any(own_paths & paths[j] for j in range(i + 1, n))
        adjacent = [j for j in (i - 1, i + 1) if 0 <= j < n]
        adjacent_same = any(own_paths & paths[j] for j in adjacent)
        nearby = [
            j
            for j in range(n)
            if j != i and _near_turns(own_turn, turns[j])
        ]
        nearby_same = any(own_paths & paths[j] for j in nearby)
        nearby_overlap = max(
            [
                _overlap(own_span, spans[j])
                for j in nearby
                if own_paths & paths[j]
            ]
            or [0.0]
        )
        best_affinity = max(
            [affinity(own_paths, paths[j]) for j in range(n) if j != i]
            or [0.0]
        )
        adjacent_affinity = max(
            [affinity(own_paths, paths[j]) for j in adjacent] or [0.0]
        )
        nav_known = bool(own_paths or own_span)
        reference_only = bool(own_paths) and not (
            read[i] or edit[i] or search[i]
        )
        revisit = bool(
            rerun[i]
            or (seen_before and (read[i] or search[i] or edit[i]))
        )

        prior = [row[i] for row in clean_scores]
        prior_mean = sum(prior) / len(prior)
        focus_strength = prior_mean if focused else 0.0
        contrast = (max(prior) - min(prior)) if query_path else 0.0

        features = [
            float(has_range[i]),
            min(1.0, (own_span[1] - own_span[0] + 1) / 200.0)
            if own_span is not None
            else 0.0,
            _overlap(own_span, request_span),
            _proximity(own_span, request_span),
            float(query_path),
            float(context_path),
            min(1.0, max(0, repeats - 1) / 4.0),
            float(seen_before),
            float(seen_after),
            float(adjacent_same),
            float(nearby_same),
            best_affinity,
            adjacent_affinity,
            nearby_overlap,
            float((navigation[i] or request_navigation) and nav_known),
            float(reference_only),
            float(revisit and view_known),
            float((read[i] or edit[i] or search[i]) and focused),
            _clip01(focus_strength),
            _clip01(contrast),
        ]
        result.append([_clip01(value) for value in features])
    return result
