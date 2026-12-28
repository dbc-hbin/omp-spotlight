"""Optional line-ranking students of Alexander Nicholson's Sunbeam 1 Tiny.

Teacher: https://huggingface.co/alexandernicholson/sunbeam-1-tiny (CC BY-NC-SA 4.0).
These separate models cover JS eval output, Python source and logs. Neither is an
exit of the published model. Their scores are for relative ranking, not evidence
or dependency probabilities. See bench/results/sunbeam-adaptive-validation.json.
"""

import hashlib
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ranking import PROBE, WINDOW_TOKENS
from sunbeam_mlx import SunbeamScorer

_PYTHON = ("sunbeam_student.npz", "0edc80c7d79409824186c2e4f55775c30e52b003ceadf818f22398ae75c3bf34")
_EVAL_JS = ("sunbeam_evaljs.npz", "80e1fda2e5ea0a68298fac26cddd61b4c7bbd70bef0aa66cfb2cb010dfa39208")
_GENERIC = "The most important line in this output is: `"
_PREFIX, _SUFFIX = PROBE.split("{intent}")
_EVAL_SOURCE = re.compile(r"\b(?:print|output|console\.\w+|JSON\.stringify|sh)\s*\(|\bawait\s+|\b(?:const|let)\s+\w+\s*=")
_IDENTIFIER = re.compile(r"[a-zA-Z0-9_$]+")
_COMMON = frozenset(
    "all and are any can did does for from find get give has have how into key line lines list most important "
    "output return see show some task tell that the their them then there these they this those use was were "
    "what when where which who why with would you your rows code file result results function source please "
    "contains error errors problem include definition declaration".split()
)
_WORD = re.compile(r"[^\W_]+")
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")
_SHAPE = re.compile(r"\w+")
_ATOM = re.compile(r"\w+|[^\w\s]")
_SCOPE = re.compile(r"(?:async\s+)?(?:def|class|function|func|fn|struct|interface)\s+|^#+\s")
_DECLARATION = re.compile(r"\s*(?:async\s+def|class|def)\s+(\w+)")
_LOG = re.compile(r"\b(?:info|warn(?:ing)?|debug|error|fatal|failed|passed|trace|stderr)\b[: ]", re.I)
_DIAGNOSTIC = re.compile(r"\b(?:why|error\w*|fail\w*|problem\w*|cause\w*|crash\w*|exception\w*|"
                         r"issue\w*|break\w*|broke\w*|reject\w*|abort\w*)\b", re.I)


def _words(text: str) -> list[str]:
    return _WORD.findall(_CAMEL.sub(" ", text).casefold())


def _pairs(text: str) -> set[tuple[str, str]]:
    atoms = _ATOM.findall(text.casefold())
    return set(zip(atoms, atoms[1:]))


def _eval_query(probe: str, context: str) -> str | None:
    """OMP passes the JS cell as source, not a language tag or a relevance query."""
    state, _, source = ("\n" + context).rpartition("\nCommand: ")
    if not _EVAL_SOURCE.search(source):
        return None
    if probe.startswith(_PREFIX) and probe.endswith(_SUFFIX):
        return probe[len(_PREFIX):-len(_SUFFIX)].strip()
    if probe != _GENERIC:
        return probe.strip()
    # The generic probe has no intent. Prefer the task over command history.
    for field in ("\nTask: ", "\nAgent: "):
        _, sep, value = state.partition(field)
        if sep:
            return re.split(r"\n(?:Earlier commands|Agent): ", value, maxsplit=1)[0].strip()
    return ""


def _supported(items: list[str], query: str, scores: list[float]) -> bool:
    """A confident score by itself is unreliable for unrelated eval output."""
    terms = {w for w in _IDENTIFIER.findall(query) if len(w) > 2 and w.casefold() not in _COMMON}
    symbols = {w for w in terms if "_" in w or _CAMEL.search(w)}
    targets = symbols or terms
    if not targets:
        return False
    matches = [targets.intersection(_IDENTIFIER.findall(line)) for line in items]
    counts = Counter(w for row in matches for w in row)
    top = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:3]
    return any(counts[w] <= len(items) // 3 for i in top for w in matches[i])


def _features(items: list[str], query: str, vocab: dict[str, int]):
    """Keep the input columns and their order identical to the fitted checkpoint."""
    n = len(items)
    tokens = [_words(line) for line in items]
    frequency = Counter(w for row in tokens for w in set(row))
    idf = {w: math.log((n + 1) / count) for w, count in frequency.items()}
    q = _words(query)
    terms, first = set(q), set(q[:2])
    present = len(terms & frequency.keys())
    roots = {w[:4] for w in terms if len(w) >= 4}
    pairs = _pairs(query)
    raw_terms = set(_SHAPE.findall(query.casefold()))
    query_ids = [vocab.get(w, 0) for w in q[:40]]
    stripped = [line.strip() for line in items]
    shapes = [_SHAPE.sub("x", s) for s in stripped]
    repeats, exact = Counter(shapes), Counter(stripped)
    x = np.empty((n, 48), dtype=np.float32)
    word_ids = np.zeros((n, 12), dtype=np.int32)
    scopes, stack = [], []
    for i, (line, text, row) in enumerate(zip(items, stripped, tokens, strict=True)):
        unique = set(row)
        indent = len(line) - len(line.lstrip())
        head = bool(_SCOPE.match(text))
        if text:
            while stack and stack[-1][0] >= indent:
                stack.pop()
        if head:
            stack.append((indent, i))
        scopes.append(stack[-1][1] if stack else i)
        hits = unique & terms
        weights = [idf[w] for w in hits]
        partial = [idf[w] for w in unique if w[:4] in roots]
        rarity = [idf[w] for w in unique]
        count, size = max(len(unique), 1), max(len(text), 1)
        raw = set(_SHAPE.findall(text.casefold())) & raw_terms
        word_ids[i, :len(row)] = [vocab.get(w, 0) for w in row[:12]]
        x[i] = [
            len(hits), sum(weights), max(weights, default=0), sum(weights) / math.sqrt(count),
            len(hits) / count, max(map(len, hits), default=0), len(partial), sum(partial),
            len(raw), max(map(len, raw), default=0), len(pairs & _pairs(text)),
            sum((w in terms) / (j + 1) for j, w in enumerate(row[:6])),
            len(hits) / max(1, len(terms)), len(unique & first), max(rarity, default=0),
            sum(rarity) / count, sum(rarity), sum(v > math.log(n / 2) for v in rarity),
            math.log(repeats[shapes[i]]), math.log(exact[text]), math.log1p(size), len(row),
            indent, head, not text, not row, text.startswith(("#", "//", "/*", "*", "--")),
            text.startswith(('"', "'")), text.startswith(("return ", "yield ", "raise ", "throw ")),
            text.startswith(("if ", "elif ", "else", "for ", "while ", "try:", "except ", "with ")),
            text.endswith((":", "{")), text.endswith(","), "(" in text, "=" in text, "." in text,
            "_" in text, "[" in text, '"' in text or "'" in text, ":" in text, "#" in text,
            sum(map(str.isdigit, text)) / size, sum(map(str.isupper, text)) / size, text.count(" ") / size,
            i / n, math.log1p(i), math.log(n - i), len(q), present,
        ]
    idx = np.arange(n)
    loc = np.asarray(scopes)
    end = np.minimum.accumulate(np.where(np.r_[loc[1:] != loc[:-1], True], idx, n)[::-1])[::-1]
    # Nested definitions can interrupt a scope. Pool the lines by header, not span.
    peak = np.zeros_like(x[:, :14])
    np.maximum.at(peak, loc, x[:, :14])
    lengths = np.bincount(loc, minlength=n)
    mean = np.zeros_like(peak)
    np.add.at(mean, loc, x[:, :14])
    mean /= np.maximum(lengths[:, None], 1)
    after = x[np.minimum(n - 1, loc + 1), 23:31]
    context = np.column_stack((np.log1p(lengths[loc]), np.log1p(idx - loc), np.log1p(end - idx),
                               x[loc, 23], x[loc, 22], x[:, 22] - x[loc, 22]))
    columns = np.column_stack((x, x[:, :14] / np.maximum(x[:, :14].max(0), .01),
                               x[:, 14:24] - x[:, 14:24].mean(0), context,
                               x[loc, :14], peak[loc], mean[loc], after))
    return (mx.array(columns, dtype=mx.float32), mx.array(word_ids),
            mx.array(query_ids + [0] * (40 - len(query_ids))), mx.array(loc, dtype=mx.int32))


def _weight(data, name: str, width: int) -> mx.array:
    # 4-bit codes, group 12 for each word and group 8 for the linear matrices.
    # Unpack once: even the complete FP32 working set is under 256 KiB.
    packed = data[name]
    codes = np.stack([packed & 15, packed >> 4], axis=-1).reshape(len(packed), -1)
    values = codes * data[name + ".sc"].astype(np.float32) + data[name + ".bs"].astype(np.float32)
    return mx.array(values.reshape(-1, width))


class Student:
    def __init__(self, filename: str, digest: str) -> None:
        path = Path(__file__).with_name(filename)
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                raise OSError(f"Unexpected Sunbeam student checkpoint: {path}")
            source.seek(0)
            with np.load(source, allow_pickle=False) as data:
                self.vocab = json.loads(data["vocab"].item())
                self.center, self.scale = mx.array(data["center"]), mx.array(data["scale"])
                self.lex = _weight(data, "lex.weight", 12)
                sizes = {"proj": 164, "layers.0": 120, "layers.1": 120, "layers.2": 120, "pool": 120, "out": 40}
                self.layers = {k: (_weight(data, k + ".weight", width), mx.array(data[k + ".bias"]))
                               for k, width in sizes.items()}

    def _linear(self, name: str, h: mx.array) -> mx.array:
        w, b = self.layers[name]
        return h @ w.T + b

    def _embed(self, ids: mx.array) -> mx.array:
        norm = mx.sqrt(mx.maximum((ids != 0).sum(-1, keepdims=True).astype(mx.float32), 1))
        return self.lex[ids].sum(-2) / norm

    def predict(self, items: list[str], query: str, threshold: float) -> list[float] | None:
        """Abstain on long windows, weak query evidence or low scores."""
        if not query.strip() or len(query) > 1024:
            return None
        # Keep the fitted FP32 decision boundary; don't affect the Medium kernels.
        with mx.config.scoped_update(MLX_ENABLE_TF32=0):
            scores = self._rank(items, query)
        return scores if max(scores) >= threshold else None

    def _rank(self, items: list[str], query: str) -> list[float]:
        x, tokens, qids, scope = _features(items, query, self.vocab)
        x = mx.clip((x - self.center) / self.scale, -6, 6)
        w = self._embed(tokens)
        q = mx.broadcast_to(self._embed(qids), w.shape)
        h = nn.silu(self._linear("proj", mx.concatenate([x, w, q, w * q], axis=1)))
        for i, d in enumerate((1, 2, 4)):
            padded = mx.pad(h, [(d, d), (0, 0)])
            local = mx.concatenate([padded[:-2*d], h, padded[2*d:]], axis=1)
            h = h + nn.silu(self._linear(f"layers.{i}", local))
        doc = mx.broadcast_to(h.mean(0), h.shape)
        h = h + nn.silu(self._linear("pool", mx.concatenate([h, h[scope], doc], axis=1)))
        return mx.sigmoid(self._linear("out", h)).reshape(-1).tolist()


class AdaptiveScorer(SunbeamScorer):
    """Route each probe independently; all Medium probes share one document prefill."""

    def __init__(self, folder: Path) -> None:
        super().__init__(folder, "mlx-sunbeam-medium-4bit")
        self.python = Student(*_PYTHON)
        self.eval_js = Student(*_EVAL_JS)
        self.student_hits = 0

    def _predict(self, items: list[str], probe: str, context: str) -> list[float] | None:
        if len(items) > 512 or sum(map(len, items)) > 32768:
            return None
        query = _eval_query(probe, context)
        if query is not None:
            scores = self.eval_js.predict(items, query, .75)
            return scores if scores is not None and _supported(items, query, scores) else None
        query = f"{context}\n{probe}" if context else probe
        if not query.isascii():
            return None
        if _DIAGNOSTIC.search(probe) and sum(bool(_LOG.search(line)) for line in items) >= max(3, len(items) // 10):
            scores = self.python.predict(items, query, .75)
            if scores is None:
                return None
            # Defer competing failure regions to full document attention.
            peak = scores.index(max(scores))
            return scores if all(abs(i - peak) <= 8 or p < .3 for i, p in enumerate(scores)) else None
        if not any(
            s.lstrip().startswith(("def ", "async def ", "class ", "from ", "import ")) for s in items
        ):
            return None
        names = set(_SHAPE.findall(query))
        if any(m and m[1] in names for m in map(_DECLARATION.match, items)):
            return None
        return self.python.predict(items, query, .95)

    def score(self, items: list[str], probes: list[str], context: str = "", deadline: float | None = None
              ) -> tuple[list[list[float]], int]:
        answers: dict[int, list[float]] = {}
        remaining = []
        length = None
        tokens = 0
        for i, probe in enumerate(probes):
            scores = self._predict(items, probe, context)
            if scores is None:
                remaining.append(i)
                continue
            if length is None:
                length = sum(map(len, self.encode_lines(items)))
                if length > WINDOW_TOKENS:
                    return super().score(items, probes, context, deadline)
            prompt = f"{context}\n{probe}" if context else probe
            tokens += 1 + length + len(self.prefix) + len(self.encode_query(prompt)[-2048:])
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError(f"scored {len(items)}/{len(items)} items")
            answers[i] = scores
        hits = len(answers)
        if remaining:
            other, used = super().score(items, [probes[i] for i in remaining], context, deadline)
            answers.update(zip(remaining, other, strict=True))
            tokens += used
        self.student_hits += hits
        return [answers[i] for i in range(len(probes))], tokens
