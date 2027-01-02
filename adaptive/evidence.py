"""Session-level residual evidence design from visible items, probes, context and prior scores."""

import re
from collections import Counter

import numpy as np

IDENT = re.compile(r"[A-Za-z_$][\w$.-]{2,}")
PATH = re.compile(
    r"(?:[\w.-]+/)*[\w-]+\.(?:pyi?|[jt]sx?|java|c|cpp|cc|h|go|rb|rs|php|swift|kt|md|ya?ml|json|sh|toml)\b",
    re.IGNORECASE,
)
SIGNALS = [
    re.compile(x, re.IGNORECASE)
    for x in (
        r"\b(?:file_editor|cat -n|read|view)\b",
        r"\b(?:search|matches for|rg|grep|find)\b",
        r"\b(?:execute_bash|terminal|shell)\b",
        r"\b(?:FAIL(?:ED|URE)?|ERROR|exception|traceback|panic|assertion|not found|mismatch)\b",
        r"\b(?:test\w*|pytest|unittest|assert|specs?|passed|coverage)\b",
        r"\b(?:edit(?:ed)?|patch|replace[d]?|str_replace|created?|updated?|insert)\b",
        r"\b(?:repro\w*|scratch|tmp|debug|example|fixture\w*)\b",
        r"\b(?:def|class|function|fn|func|interface|enum|struct|impl|const|public|private)\s+\w+",
        r"\b(?:if|raise|return|except|yield|switch|else|for|while|case)\b",
        r"\b(?:import|from|require|using|namespace)\b",
        r"\b(?:README|changelog|license|setup|config|docs?|build)\b",
        r"\b(?:success\w*|passed|OK|done|exit code 0|no output)\b",
        r"\b(?:director\w+|file list|tree|listed|subdirector\w+)\b",
        r"\b(?:warning\w*|deprecated|skipped|unused)\b",
        r"(?:[A-Z]\w+Error|\b\w+\.\w+\(|\b\w+_\w+\b)",
        r"[=<>:][=<>]|->|=>",
        r"\b\d{2,}\s+\S",
        r"\b(?:expected|actual|expectedly|observed|instead)\b",
    )
]


def tokens(text: str) -> set[str]:
    """Return normalized identifier and sub-word tokens longer than two characters."""
    ids = IDENT.findall(text)
    return {
        w.casefold()
        for word in ids
        for w in [
            word,
            *re.sub(r"([a-z])([A-Z])", r"\1 \2", word)
            .replace("_", " ")
            .replace(".", " ")
            .split(),
        ]
        if len(w) > 2
    }


class InvalidEvidence(ValueError):
    """The request cannot be mapped to the trained region features."""


def design(
    items: list[str],
    probes: list[str],
    context: str,
    prior: list[list[float]],
) -> np.ndarray:
    """Return the 119-column float32 evidence design for prior rows shaped (2, n)."""
    n = len(items)
    p = np.asarray(prior, np.float32)
    if (
        n == 0
        or p.shape != (2, n)
        or not np.isfinite(p).all()
        or p.min() < 0
        or p.max() > 1
    ):
        raise InvalidEvidence("Expected two finite probability vectors aligned with the region briefs")
    q = tokens(context + " " + probes[0])
    topic = tokens(context.split("\nAgent:", 1)[0])
    bags = [tokens(t) for t in items]
    freq = Counter(k for bag in bags for k in bag)
    topics = [{x.split("/")[-1] for x in PATH.findall(t.lower())} for t in items]
    flags = np.array([[int(bool(r.search(t))) for r in SIGNALS] for t in items], np.float32)
    pos = np.arange(n) / max(1, n - 1)
    x = []
    for i, (t, bag) in enumerate(zip(items, bags, strict=True)):
        parts = t.split("]", 1)
        hdr, io = parts[0], parts[-1]
        matches = bag & q
        names = topics[i]
        rare = sum(1 / freq[v] for v in matches)
        header_tokens = tokens(hdr)
        x.append(
            [
                len(t) / 1600,
                min(len(bag), 128) / 128,
                len(matches) / 20,
                len(topic & bag) / 20,
                rare / 8,
                len(header_tokens & topic) / 4,
                len(header_tokens & q) / 5,
                len(names) / 12,
                bool(names),
                bool(tokens(" ".join(names)) & topic),
                len(matches) / max(1, len(bag)),
                min(io.count("|") / 20, 1),
                min(len(re.findall(r"\b\d+\s+[a-zA-Z_]", io)) / 10, 1),
                min(t.count("/") / 10, 1),
                len(hdr) / 140,
                min(t.count("(") / 10, 1),
            ]
        )
    # Both directions are entirely inside the prefix, never the held-out edit.
    links = np.asarray(
        [[len(a & b) / max(1, len(a | b)) for b in topics] for a in topics],
        np.float32,
    )
    after = np.triu(links, 1)
    before = after.T
    after_max = after.max(1)
    before_max = before.max(1)

    def pool(matrix: np.ndarray) -> np.ndarray:
        return (matrix @ flags) / np.maximum(matrix.sum(1, keepdims=True), 1)

    raw = np.stack([p[0], p[1], np.maximum(p[0], 0.72 * p[1])], 1)
    z = np.log(np.clip(raw, 1e-5, 1)) - np.log(np.clip(1 - raw, 1e-5, 1))
    z = (z - z.mean(0)) / (z.std(0) + 0.05)
    result = np.column_stack(
        [
            z[:, 2],
            z[:, :2],
            raw,
            pos,
            pos**2,
            1 / (1 + n - np.arange(n)),
            np.array(x),
            flags,
            after_max,
            before_max,
            after.sum(1) / 4,
            before.sum(1) / 4,
            pool(before),
            pool(after),
            flags * after_max[:, None],
            flags * before_max[:, None],
        ]
    )
    return np.clip(result, -4, 4).astype(np.float32)
