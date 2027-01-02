"""Local line continuity predictions within individual source views."""

from collections import Counter
import math
import re

import mlx.core as mx
import numpy as np

from .action import ROW, source, words

SIGNATURE = re.compile(r'^(?:async +)?(?:def|class|function|func|interface|struct|impl|fn)\s+')


def design(
    task: str, steps: list[dict], inputs: list, paths: list[str] | None = None
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Build per-code-line continuity features and their (step, line) coordinates."""
    paths = [source(s) for s in steps] if paths is None else paths
    query = words(task)
    views = [i for i, (_, _, code) in enumerate(inputs) if code.any()]
    by_path = {}
    for k in views:
        by_path.setdefault(paths[k], []).append(k)
    n = len(views)
    X = []
    coords = []
    commands = [words(s['command']) for s in steps]
    for order, j in enumerate(views):
        lines, _, code = inputs[j]
        path = paths[j]
        filename = path.split('/')[-1]
        ids = np.flatnonzero(code)
        body = [ROW.match(lines[i])[2] for i in ids]
        clean = [s.strip() for s in body]
        tokens = [words(s) for s in clean]
        freq = Counter(k for token in tokens for k in token)
        allv = set(freq)
        later = set().union(*commands[j + 1:])
        related = by_path[path]
        hits = allv & query
        count = len(ids)
        decl = np.array([bool(SIGNATURE.search(z)) for z in clean])
        q = np.array([len(t & query) for t in tokens])
        refs = np.array([len(t & later) for t in tokens])
        recent = sum(k > j for k in related)
        env = [
            math.log1p(count), float(n - order == 1), 1 / (n - order), 1 / (recent + 1),
            len(related), len(hits) / math.sqrt(count), bool(filename in task),
            sum(filename in t['command'] for t in steps[j + 1:]),
            len(allv & later) / math.sqrt(count), len(steps) - j, 'test' in path.casefold(),
        ]
        for k, (ix, text, t) in enumerate(zip(ids, clean, tokens, strict=True)):
            left = max(0, k - 4)
            right = min(count, k + 5)
            heads = np.flatnonzero(decl[max(0, k - 6):k + 1])
            age = k - (max(0, k - 6) + heads[-1]) if len(heads) else 12
            v = [
                len(text), len(body[k]) - len(body[k].lstrip()), len(t),
                max((1 / freq[w] for w in t), default=0), text in task, q[k], refs[k], decl[k],
                1 / (1 + age), decl[max(0, k - 2):k].any(), decl[k + 1:k + 3].any(),
                q[left:right].max(), refs[left:right].max(), q[left:right].mean(), refs[left:right].mean(),
                k / max(1, count - 1), len(t.intersection(tokens[k - 1])) if k else 0,
                ix - ids[k - 1] if k else 0, ids[right - 1] - ids[left], text.endswith(':'),
                '=' in text, '(' in text, text.endswith('.'),
                text.startswith(('return ', 'raise ', 'assert ')),
            ]
            X.append(env + v)
            coords.append((j, int(ix)))
    return np.asarray(X, 'f'), coords


class Continuity:
    """Local line continuity head using preloaded float32 MLX weights."""

    def __init__(self, weights: dict) -> None:
        self.p = {k: mx.array(v, dtype=mx.float32) for k, v in weights.items()}

    def predict(
        self, task: str, steps: list[dict], inputs: list, paths: list[str] | None = None
    ) -> list[np.ndarray]:
        """Return per-step continuity scores aligned with text line counts."""
        x, coords = design(task, steps, inputs, paths=paths)
        out = [np.zeros(len(lines), 'f') for lines, _, _ in inputs]
        if coords:
            p = self.p
            z = mx.clip((mx.array(x) - p['mean']) / p['scale'], -4, 4)
            v = np.asarray(z @ p['a'] + mx.tanh(z @ p['w']) @ p['h'] + p['b'])
            assert np.isfinite(v).all()
            for (j, k), f in zip(coords, v, strict=True):
                out[j][k] = .6 * f[0] + .4 * f[1]
        return out
