"""Prefix guard (62 columns) and domain design (78 columns) feature assembly."""

import re
from collections import Counter
from typing import Final

import numpy as np

from .lines import numbered, windows

IDENT: Final = re.compile(r"[A-Za-z_][A-Za-z_0-9]{2,}")
WORD: Final = re.compile(r"[a-zA-Z_][a-zA-Z_0-9]{2,}")
RADIUS: Final = 5


def _guard_words(text: str) -> set[str]:
    return {m[0].lower() for m in IDENT.finditer(text)}


def _words(text: str) -> set[str]:
    return {m[0].lower() for m in WORD.finditer(text)}


def _guard_features(task: str, steps: list[dict]) -> list[np.ndarray]:
    blocks = windows(task, steps)
    query = _guard_words(task)
    commands, output = set(), set()
    frequency = Counter()
    for step, x in zip(steps, blocks, strict=True):
        commands.update(_guard_words(step["command"]))
        if not x[:, -7].any():
            output.update(_guard_words(step["text"]))
            continue
        for line in step["text"].split("\n"):
            if match := numbered.match(line):
                frequency.update(_guard_words(match[2]))

    result = []
    for step, x in zip(steps, blocks, strict=True):
        extra = np.zeros((len(x), 8), dtype="f")
        lines = step["text"].split("\n")
        for i in np.flatnonzero(x[:, -7]):
            body = numbered.match(lines[i])[2].strip()
            ids = _guard_words(body)
            if not ids:
                continue
            rare = {w: frequency[w] ** -0.5 for w in ids}
            extra[i, :4] = (
                max(rare.values()),
                sum(rare.values()) / len(ids),
                body in task,
                len(ids) ** -0.5,
            )
            for col, witness in enumerate((query, commands, output), 4):
                extra[i, col] = max((rare[w] for w in ids & witness), default=0.0)
        signal = extra[:, 4:7].max(axis=1)
        sums = np.cumsum(np.pad(signal, (5, 4)), dtype=np.float64)
        extra[:, 7] = signal - (sums[9:] - sums[:-9] - signal) / 8
        result.append(np.column_stack((x, extra)))
    return result


def _logits(mx, x, p):
    z = mx.clip((x - p["mean"]) / p["scale"], -6, 6)
    return z @ p["u"] + mx.tanh(z @ p["w"] + p["b"]) @ p["v"] + p["bias"]


def _runs(x: np.ndarray):
    # A header, a clipped region or a different view must break spatial support.
    edges = np.flatnonzero(np.diff(np.pad(x[:, 47], 1)))
    for a, b in edges.reshape(-1, 2):
        yield slice(a, b)


def _design(task: str, steps: list[dict]) -> list[np.ndarray]:
    blocks = _guard_features(task, steps)
    query = _words(task)
    counts = Counter()
    for step, x in zip(steps, blocks, strict=True):
        assert x.shape[1] == 62
        if x[:, 47].any():
            for i, line in enumerate(step["text"].split("\n")):
                if x[i, 47]:
                    counts.update(_words(line))

    # Reverse scan: each witness strictly follows the scored view, but precedes
    # the cut. Ignore other file dumps as output witnesses: they echo entire APIs.
    commands, shell, paths = {}, {}, {}
    remaining_views = 0
    for j in reversed(range(len(steps))):
        step, x = steps[j], blocks[j]
        cmd = step["command"]
        rows = np.flatnonzero(x[:, 47])
        extra = np.zeros((len(x), 16), dtype="f")
        if rows.size:
            path = cmd[5:].split(" [")[0].removeprefix("./")
            lines = step["text"].split("\n")
            stem = path.rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()
            extra[rows, :5] = (
                1 / (1 + remaining_views),
                " [" in cmd,
                1 / (paths[path] - j) if path in paths else 0.0,
                stem in commands,
                stem in shell,
            )
            for i in rows:
                words = _words(lines[i])
                for col, source in ((5, commands), (7, shell)):
                    hits = words.intersection(source)
                    if hits:
                        extra[i, col] = max(counts[w] ** -0.5 for w in hits)
                        extra[i, col + 1] = max(
                            ((counts[w] * (source[w] - j)) ** -0.5 for w in hits - query),
                            default=0.0,
                        )
            for run in _runs(x):
                local = extra[run]
                cues = np.column_stack(
                    (local[:, 5:9], x[run, 58], x[run, 51] * (1 - x[run, 48]))
                )
                hood = np.lib.stride_tricks.sliding_window_view(
                    np.pad(cues, ((RADIUS, RADIUS), (0, 0))), 2 * RADIUS + 1, axis=0
                )
                local[:, 9:14] = hood[:, :5].max(axis=2)
                local[:, 14:16] = hood[:, 4:].mean(axis=2)
            remaining_views += 1
        blocks[j] = np.column_stack((x, extra))
        if cmd.startswith(("view ", "insert ", "str_replace ", "create ", "undo_edit ")):
            paths[cmd.split(" ", 1)[1].split(" [")[0].removeprefix("./")] = j
        if step["tool"] == "execute_bash":
            shell.update(dict.fromkeys(_words(step["text"]), j))
        commands.update(dict.fromkeys(_words(cmd), j))
    return blocks


def _score(mx, z, p):
    return z @ p["linear"] + mx.tanh(z @ p["hidden"] + p["offset"]) @ p["out"] + p["bias"]
