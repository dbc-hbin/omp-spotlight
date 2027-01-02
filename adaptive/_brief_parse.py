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


def _paths(text: str) -> set[str]:
    return {found.casefold().rstrip(".,;:)]}") for found in _PATH.findall(text)}


def _range_extent(header: str) -> tuple[int, int] | None:
    # Only the outer endpoints matter, including for reversed and overlapping ranges.
    bounds = []
    for pattern in (_LINE_RANGE, _RANGE_PAIR, _SELECTOR_RANGE):
        for match in pattern.finditer(header):
            bounds.append(int(match[1]))
            if match[2]:
                bounds.append(int(match[2]))

    args = {}
    for match in _ARG.finditer(header):
        args.setdefault(match[1].casefold(), match[2] or match[3] or match[4] or "")
    for key in ("range", "line_range", "linerange", "view_range", "viewrange", "lines", "line"):
        if key in args:
            bounds.extend(map(int, re.findall(r"\d+", args[key])[:2]))

    def first_int(*keys: str) -> int | None:
        for key in keys:
            if key in args and (match := re.fullmatch(r"\s*(-?\d+)\s*", args[key])):
                return int(match[1])
        return None

    start = first_int("offset", "start_line", "startline", "from", "line")
    if start is not None:
        end = first_int("end_line", "endline", "end", "to")
        if end is None:
            limit = first_int("limit")
            end = start + limit - 1 if limit is not None and limit > 0 else start
        if start >= 0 and end >= 0:
            bounds.extend((start, end))

    return (min(bounds), max(bounds)) if bounds else None
