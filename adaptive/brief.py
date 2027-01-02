"""File-view continuity signals for OMP compaction briefs."""

import math
import re
from collections import Counter

from ._brief_parse import _header, _paths, _range_extent, _turn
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
    gap = max(0, b[0] - a[1], a[0] - b[1])
    return 1.0 / (1.0 + gap / 50.0)


def _near_turns(a: int | None, b: int | None) -> bool:
    return a is not None and b is not None and abs(a - b) <= 1


def _clip01(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, value))


def _score(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidEvidence("scores must be numeric")
    value = float(value)
    if not math.isfinite(value):
        raise InvalidEvidence("scores must be finite")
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
    clean_scores = []
    for row in scores:
        if not isinstance(row, list) or len(row) != n:
            raise InvalidEvidence("score rows must align with items")
        clean_scores.append([_score(value) for value in row])

    texts = [_SPACE.sub(" ", item).strip() for item in items]
    headers = [_header(text) for text in texts]
    turns = [_turn(text) for text in texts]
    paths = [_paths(header) for header in headers]
    spans = [_range_extent(header) for header in headers]

    request = " ".join([context, *probes])
    request_paths = _paths(request)
    context_paths = _paths(context)
    request_span = _range_extent(request)
    focus = request_paths or context_paths
    request_navigation = bool(_NAV.search(request))

    frequency = Counter(path for bag in paths for path in bag)
    result: list[list[float]] = []
    for i, header in enumerate(headers):
        own_paths = paths[i]
        own_span = spans[i]
        own_turn = turns[i]
        view_known = bool(own_paths or own_span)
        view_tool = bool(_READ.search(header) or _EDIT.search(header) or _SEARCH.search(header))
        query_path = bool(own_paths & request_paths)
        context_path = bool(own_paths & context_paths)
        focused = bool(own_paths & focus)
        repeats = max((frequency[p] for p in own_paths), default=0)
        seen_before = seen_after = nearby_same = False
        nearby_overlap = best_affinity = adjacent_affinity = 0.0
        for j, other in enumerate(paths):
            if j == i or not (shared := len(own_paths & other)):
                continue
            seen_before |= j < i
            seen_after |= j > i
            affinity = shared / (len(own_paths) + len(other) - shared)
            best_affinity = max(best_affinity, affinity)
            if abs(i - j) == 1:
                adjacent_affinity = max(adjacent_affinity, affinity)
            if _near_turns(own_turn, turns[j]):
                nearby_same = True
                nearby_overlap = max(nearby_overlap, _overlap(own_span, spans[j]))
        reference_only = bool(own_paths) and not view_tool
        revisit = bool(_RERUN.search(header)) or (seen_before and view_tool)
        prior = [row[i] for row in clean_scores]

        features = [
            float(own_span is not None),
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
            float(adjacent_affinity > 0),
            float(nearby_same),
            best_affinity,
            adjacent_affinity,
            nearby_overlap,
            float(view_known and (request_navigation or bool(_NAV.search(header)))),
            float(reference_only),
            float(revisit and view_known),
            float(view_tool and focused),
            sum(prior) / len(prior) if focused else 0.0,
            max(prior) - min(prior) if query_path else 0.0,
        ]
        result.append([_clip01(value) for value in features])
    return result
