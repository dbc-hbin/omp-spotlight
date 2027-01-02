"""Prefix guard (62 columns) and domain design (78 columns) feature assembly."""

from collections import Counter
from typing import Final

import numpy as np

from .action import WORD
from .lines import numbered, windows

RADIUS: Final = 5


def _words(text: str) -> set[str]:
    return {w.lower() for w in WORD.findall(text)}


def _logits(mx, x, p):
    z = mx.clip((x - p["mean"]) / p["scale"], -6, 6)
    return z @ p["u"] + mx.tanh(z @ p["w"] + p["b"]) @ p["v"] + p["bias"]


def _runs(x: np.ndarray):
    # A header, a clipped region or a different view must break spatial support.
    edges = np.flatnonzero(np.diff(np.pad(x[:, 47], 1)))
    for a, b in edges.reshape(-1, 2):
        yield slice(a, b)


def _design(task: str, steps: list[dict], *, full: bool = True) -> list[np.ndarray]:
    blocks = windows(task, steps)
    if not full:
        return blocks

    query = _words(task)
    command_words, output = set(), set()
    counts = Counter()
    # Column 47 marks numbered lines of view steps; its prefix has no word matches.
    for step, x in zip(steps, blocks, strict=True):
        command_words.update(_words(step["command"]))
        rows = np.flatnonzero(x[:, 47])
        if not rows.size:
            output.update(_words(step["text"]))
            continue
        lines = step["text"].split("\n")
        for i in rows:
            counts.update(_words(lines[i]))

    # Reverse scan: each witness strictly follows the scored view, but precedes
    # the cut. Ignore other file dumps as output witnesses: they echo entire APIs.
    commands, shell, paths = {}, {}, {}
    remaining_views = 0
    for j in reversed(range(len(steps))):
        step = steps[j]
        cmd = step["command"]
        x = np.zeros((len(blocks[j]), 78), dtype="f")
        x[:, :54] = blocks[j]
        blocks[j] = x
        rows = np.flatnonzero(x[:, 47])
        if rows.size:
            guard, extra = x[:, 54:62], x[:, 62:]
            path = cmd[5:].split(" [")[0].removeprefix("./")
            stem = path.rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()
            extra[rows, :5] = (
                1 / (1 + remaining_views),
                " [" in cmd,
                1 / (paths[path] - j) if path in paths else 0.0,
                stem in commands,
                stem in shell,
            )
            lines = step["text"].split("\n")
            for i in rows:
                body = numbered.match(lines[i])[2].strip()
                words = _words(body)
                if not words:
                    continue
                rare = {w: counts[w] ** -0.5 for w in words}
                guard[i, :4] = (
                    max(rare.values()),
                    sum(rare.values()) / len(words),
                    body in task,
                    len(words) ** -0.5,
                )
                for col, witness in enumerate((query, command_words, output), 4):
                    guard[i, col] = max((rare[w] for w in words & witness), default=0.0)
                for col, source in ((5, commands), (7, shell)):
                    hits = words.intersection(source)
                    if hits:
                        extra[i, col] = max(rare[w] for w in hits)
                        extra[i, col + 1] = max(
                            ((counts[w] * (source[w] - j)) ** -0.5 for w in hits - query),
                            default=0.0,
                        )
            signal = guard[:, 4:7].max(axis=1)
            sums = np.cumsum(np.pad(signal, (5, 4)), dtype=np.float64)
            guard[:, 7] = signal - (sums[9:] - sums[:-9] - signal) / 8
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
        if cmd.startswith(("view ", "insert ", "str_replace ", "create ", "undo_edit ")):
            paths[cmd.split(" ", 1)[1].split(" [")[0].removeprefix("./")] = j
        if step["tool"] == "execute_bash":
            shell.update(dict.fromkeys(_words(step["text"]), j))
        commands.update(dict.fromkeys(_words(cmd), j))
    return blocks


def _score(mx, z, p):
    return z @ p["linear"] + mx.tanh(z @ p["hidden"] + p["offset"]) @ p["out"] + p["bias"]
