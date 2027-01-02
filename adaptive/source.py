"""Source-line feature heads over the shared 78-column prefix design."""

import numpy as np
import mlx.core as mx

from .domain import _design, _logits, _score


class SourceModel:
    """Scores each step's lines with the 6-column tail head plus guard and domain logits."""

    def __init__(self, weights: dict) -> None:
        self.line = {k: mx.array(v, dtype=mx.float32) for k, v in weights["line"].items()}
        self.tail = {k: mx.array(v, dtype=mx.float32) for k, v in weights["tail"].items()}
        self.guard = {k: mx.array(v, dtype=mx.float32) for k, v in weights["guard"].items()}
        self.domain = {k: mx.array(v, dtype=mx.float32) for k, v in weights["domain"].items()}
        mx.eval(self.line, self.tail, self.guard, self.domain)

    @staticmethod
    def prepare(task: str, steps: list[dict], *, full: bool = True) -> list[np.ndarray]:
        """Compute the shared CPU design before the ranked request arrives."""
        return _design(task, steps, full=full) if steps else []

    def predict(
        self,
        task: str,
        steps: list[dict],
        blocks: list[np.ndarray] | None = None,
        *,
        full: bool = True,
    ) -> list[np.ndarray]:
        """Return one (n_lines, 8) float32 matrix per step, or 6 columns when full=False."""
        if not steps:
            return []
        if blocks is None:
            blocks = self.prepare(task, steps, full=full)
        x = np.vstack(blocks)
        f = self.line
        p = self.tail
        assert x.shape[1] >= 54 and len(f["mean"]) == 54
        z = mx.clip((mx.array(x[:, :54]) - f["mean"]) / f["scale"], -6, 6)
        base = z @ f["u"] + f["b"]
        tail = z @ p["u"] + mx.tanh(z @ p["w"] + p["b"]) @ p["v"] + p["bias"]
        extra = ()
        if full:
            d = self.domain
            assert x.shape[1] == len(d["mean"]) == 78 and len(self.guard["mean"]) == 62
            guard = _logits(mx, mx.array(x[:, :62]), self.guard)
            logits = _score(mx, mx.clip((mx.array(x) - d["mean"]) / d["scale"], -5, 5), d)
            extra = (guard, 0.65 * logits[:, 0] + 0.35 * logits[:, 1])
        mx.eval(base, tail, *extra)
        a = np.column_stack((np.asarray(base), x[:, [47, 48, 51]], np.asarray(tail), *map(np.asarray, extra)))
        assert np.isfinite(a).all()
        return np.split(a, np.cumsum([len(b) for b in blocks])[:-1])
