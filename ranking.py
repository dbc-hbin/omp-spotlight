"""Backend-independent line encoding, head selection and windowed ranking."""

import json
import math
import re
import time
from collections.abc import Callable, Iterator
from itertools import pairwise
from pathlib import Path
from typing import Final

# Window times vary by about a third, so give up only if even a faster pace would miss the deadline.
FASTER_PACE: Final = 0.7
KINDS: Final = ("last_sum", "last_max", "mean_sum", "mean_max")
MAX_ITEM_TOKENS: Final = 256
WINDOW_TOKENS: Final = 8000
FIELD_CHARS: Final = 2000
PROBE: Final = "To get {intent}, the key line is: `"
BLANK_PROBE: Final = PROBE.replace("{intent}", "anything")
MODES: Final = ("raw", "lift", "both")
_MATCH: Final = re.compile(r"([^:\n]+):[0-9]+:")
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
        scores.extend(
            value * math.sqrt(min(len(line), _LENGTH_CAP_CHARS) / _LENGTH_CAP_CHARS)
            for line, value in zip(document, part, strict=True)
        )
        tokens += used
    return [scores], tokens


class Ranking:
    """Backends supply features, concatenation, normalization and synchronization."""

    def __init__(self, folder: Path, heads_file: Path | None) -> None:
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(Path(folder) / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        if heads_file is not None:
            chosen = json.loads(heads_file.read_text())
            self.kind = KINDS.index(chosen["kind"])
            self.mode = chosen["mode"]
            self.layers, self.heads = map(list, zip(*chosen["heads"]))

    def encode(self, texts: list[str]) -> list[list[int]]:
        return [row.ids for row in self.tokenizer.encode_batch(texts, add_special_tokens=False)]

    def _prefix(self, items: list[str], context: str) -> tuple[list[int], int, list[int]]:
        head = self.encode([f"{context}\n"])[0]
        rows = [ids[:MAX_ITEM_TOKENS] for ids in self.encode([item + "\n" for item in items])]
        prefix = head + [token for row in rows for token in row]
        return prefix, len(head), [i for i, row in enumerate(rows) for _ in row]

    def windows(self, items: list[str]) -> Iterator[list[str]]:
        window, used = [], 0
        for item, ids in zip(items, self.encode([item + "\n" for item in items]), strict=True):
            size = min(len(ids), MAX_ITEM_TOKENS)
            if window and used + size > WINDOW_TOKENS:
                yield window
                window, used = [], 0
            window.append(item)
            used += size
        yield window

    def score(
        self, items: list[str], probes: list[str], context: str = "", deadline: float | None = None
    ) -> tuple[list[list[float]], int]:
        """Per probe, one 0-1 score per item; and the tokens read.

        Raises TimeoutError once the items left clearly cannot be read by the deadline (time.monotonic)."""
        asked = list(probes) if self.mode == "raw" else [*probes, BLANK_PROBE]
        parts, tokens, read = [[] for _ in asked], 0, 0
        windows = list(self.windows(items))
        began = time.monotonic()
        for window in windows:
            found, count = self.features(window, asked, context)
            for part, attention in zip(parts, found, strict=True):
                part.append(attention[self.layers, self.kind, self.heads])
            tokens += count
            read += len(window)
            if deadline is not None and read < len(items):
                # The GPU runs behind Python, so without waiting for it every window would look instant.
                self._synchronize()
                now = time.monotonic()
                if now + FASTER_PACE * (now - began) * (len(items) - read) / read > deadline:
                    raise TimeoutError(f"read {read}")
        found = [self._concatenate(part, -1) for part in parts]
        return [self._combine(answer, found[-1], self.mode).tolist() for answer in found[: len(probes)]], tokens
