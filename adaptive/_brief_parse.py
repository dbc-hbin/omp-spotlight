"""Header, tool-argument, path and line-range parsing for compaction brief entries."""

import re

_EXT = (
    r"(?:pyi?|[jt]sx?|mjs|cjs|go|rs|java|kt|kts|c|h|cc|cpp|hpp|hh|cs|rb|php|"
    r"swift|m|mm|scala|sh|bash|zsh|fish|ps1|sql|mdx?|txt|rst|jsonc?|jsonl|"
    r"ya?ml|toml|ini|cfg|conf|xml|html?|css|scss|sass|less|vue|svelte|lock|"
    r"gradle|cmake|proto|graphql|gql|tf|hcl|lua|r|pl|pm|exs?|erl|clj|dart|"
    r"zig|nim|sol)"
)
_PATH = re.compile(
    r"(?<![\w@])(?:[A-Za-z]:)?(?:\.{0,2}[\\/])?(?:[\w.-]+[\\/])*[\w.-]+\."
    + _EXT
    + r"\b",
    re.IGNORECASE,
)
_LINE_RANGE = re.compile(
    r"(?<![\w/])(?:(?:line|lines|ln)\s*[:#-]?\s*|[lL](?=\d))(\d+)"
    r"(?:\s*[-–—:]\s*[lL]?(\d+))?(?!\w|\.\w)",
    re.IGNORECASE,
)
_RANGE_PAIR = re.compile(
    r"(?<![\w.])(\d+)\s*[-–—]\s*(\d+)(?=\s*(?:line|lines|ln)\b)",
    re.IGNORECASE,
)
_SELECTOR_RANGE = re.compile(
    r"\." + _EXT + r"\s*:\s*(\d+)(?:\s*[-–—]\s*(\d+))?",
    re.IGNORECASE,
)
_HEADER = re.compile(r"^\[([^]]*)\]")
_TURN = re.compile(r"^\s*(?:t|Turn\s*#?)\s*(\d+)\b", re.IGNORECASE)
_TURN_TOOLS = re.compile(r"(?:\] | \| )Tools: ")
_ERRORS = " | Errors: "
_ARG = re.compile(
    r"""([A-Za-z_][A-Za-z0-9_-]*)=(?:"((?:[^"\\]|\\.)*)"|'([^']*)'|([^,\s\]]+))"""
)


def _header(text: str) -> str:
    """Return tool metadata only, excluding tool-output and turn prose."""
    match = _HEADER.match(text)
    if match and not match.group(1).lower().startswith("turn"):
        return match.group(1)
    matches = list(_TURN_TOOLS.finditer(text))
    if not matches:
        return ""
    tool = matches[-1]
    rest = text[tool.end() :]
    stop = rest.find(_ERRORS)
    return rest if stop < 0 else rest[:stop]


def _turn(text: str) -> int | None:
    match = _HEADER.match(text)
    if not match:
        return None
    turn = _TURN.match(match.group(1))
    return int(turn.group(1)) if turn else None


def _arg_pairs(header: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for match in _ARG.finditer(header):
        value = match.group(2)
        if value is None:
            value = match.group(3)
        if value is None:
            value = match.group(4)
        pairs.append((match.group(1).casefold(), value or ""))
    return pairs


def _paths(text: str) -> set[str]:
    return {found.casefold().rstrip(".,;:)]}") for found in _PATH.findall(text)}


def _as_int(value: str) -> int | None:
    found = re.fullmatch(r"\s*(-?\d+)\s*", value)
    return int(found.group(1)) if found else None


def _ranges(header: str) -> set[tuple[int, int]]:
    spans: set[tuple[int, int]] = set()
    for match in _LINE_RANGE.finditer(header):
        start = int(match.group(1))
        end = int(match.group(2)) if match.group(2) else start
        spans.add((min(start, end), max(start, end)))
    for match in _RANGE_PAIR.finditer(header):
        start, end = int(match.group(1)), int(match.group(2))
        spans.add((min(start, end), max(start, end)))
    for match in _SELECTOR_RANGE.finditer(header):
        start = int(match.group(1))
        end = int(match.group(2)) if match.group(2) else start
        spans.add((min(start, end), max(start, end)))

    args: dict[str, str] = {}
    for key, value in _arg_pairs(header):
        args.setdefault(key, value)
    for key in (
        "range",
        "line_range",
        "linerange",
        "view_range",
        "viewrange",
        "lines",
        "line",
    ):
        value = args.get(key)
        if value is None:
            continue
        bounds = re.findall(r"\d+", value)
        if len(bounds) >= 2:
            start, end = int(bounds[0]), int(bounds[1])
            spans.add((min(start, end), max(start, end)))
        elif len(bounds) == 1:
            line = int(bounds[0])
            spans.add((line, line))

    start = None
    for key in ("offset", "start_line", "startline", "from", "line"):
        value = args.get(key)
        if value is not None:
            start = _as_int(value)
            if start is not None:
                break
    if start is not None:
        end = None
        for key in ("end_line", "endline", "end", "to"):
            value = args.get(key)
            if value is not None:
                end = _as_int(value)
                if end is not None:
                    break
        if end is None:
            limit = _as_int(args.get("limit", ""))
            if limit is not None and limit > 0:
                end = start + limit - 1
            else:
                end = start
        if start >= 0 and end >= 0:
            spans.add((min(start, end), max(start, end)))

    return {(a, b) for a, b in spans if b >= a}
