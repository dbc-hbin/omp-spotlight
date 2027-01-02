"""Peer-region priorities from initial head logits and 6-column source features."""

import re

import mlx.core as mx
import numpy as np

from .brief import signals
from .evidence import InvalidEvidence, design

SOURCE = "\nCommand: earlier turns and tool outputs of this coding agent session, oldest first"
SIGNAL = re.compile(r"(?i)\b(?:errors?|exception|fatal|traceback|failed|panic|warning)\b")


def smooth(v: np.ndarray, radius: int) -> np.ndarray:
    """Return edge-padded centered box average of a 1D array."""
    a = np.pad(v, (radius, radius), mode="edge")
    return np.convolve(a, np.ones(2 * radius + 1) / (2 * radius + 1), mode="valid")


def view_bytes(steps: list[dict]) -> int:
    return sum(len(s["text"].encode()) for s in steps if s["command"].startswith("view "))


def rank(
    steps: list[dict],
    members: list[list[int]],
    values: dict[str, np.ndarray],
    features: list[np.ndarray],
    kept: list[list[int]],
    original: list[list[float]],
    budget: float,
    *,
    size: int | None = None,
) -> list[list[float]]:
    """Compute only the peer arm of region line priorities."""
    ids = {j: i for i, row in enumerate(members) for j in row}

    def pos(z: np.ndarray) -> np.ndarray:
        return np.argsort(np.argsort(-z, kind="stable"), kind="stable") + 1

    r = pos(values["linear"])
    t = pos(values["trust"])
    c = pos(values["coverage"])
    n = len(steps)
    # If even the uncompressed views fit a small fraction of the token
    # envelope, do not trade their source lines for repeated log headers.
    light = (view_bytes(steps) if size is None else size) <= budget * 1.5
    baseline = pos(np.maximum(original[0], 0.72 * np.asarray(original[1])))
    peer_lines: list[list[float]] = []
    for j, (step, x) in enumerate(zip(steps, features, strict=True)):
        lines = step["text"].split("\n")
        i = ids.get(j)
        m = len(lines)
        assert x.shape == (m, 6)
        rows = x[:, 2] > 0
        view = step["command"].startswith("view ") and rows.any()
        if i is not None and view:
            # Soft reciprocal rank: prefer views that linear and trust both protect.
            order = 0.5 * (r[i] + t[i])
            strength = float(
                0.48 * values["linear"][i]
                + 0.44 * values["trust"][i]
                + 0.08 * np.clip(values["coverage"][i], -5, 5)
            )
            area = np.clip(
                1.8 - 0.48 * np.log(order) + 0.27 * strength, -1.8, 3.5
            )
            exact = np.clip(x[:, 0], -6, 6)
            near = np.clip(x[:, 1], -4, 4)
            fresh = 1 - x[:, 3]
            sub = x[:, 4]
            grouped = 0.52 * smooth(exact, 4) + 0.48 * smooth(near, 7)
            local = 0.44 * exact + 0.32 * near + 0.24 * grouped
            support = np.clip(local, -5, 5)
            hard = np.clip(x[:, 5], -4, 4)
            was = np.zeros(m)
            was[kept[j]] = 1
            anchor = 0.8 * was + 1.45 / np.sqrt(baseline[i])
            content = 1.8 * fresh + 2 * sub
            posterior = 0.55 * area + 0.16 * support + 0.6 / np.sqrt(c[i])
            # Use the original order as an independent witness, not a veto.
            base = 1.6 + content + posterior
            prior = (
                1.5 + 1.2 * area + 0.1 * support + 1.15 * sub + 1.6 * fresh + 0.28 * anchor
            )
            lift = 0.65 / np.sqrt(baseline[i]) + 0.25 * was
            # Boost an entire source only when prior and new readouts agree
            # and both learned ranks are high enough to avoid outliers.
            agree = baseline[i] <= 3 and max(r[i], t[i]) <= 3
            peer = 0.5 * (base + prior) + 0.3 * lift + 0.65 * agree + 0.04 * hard
            z = np.where(rows, peer, 1.5 + area)
            z[:2] = 6.9
            if light:
                z += 7
            peer_lines.append(z.round(4).tolist())
        else:
            # Retain identifying context and high-signal diagnostic lines over routine bulk output.
            line_scores = [
                round(
                    (
                        8
                        if SIGNAL.search(s)
                        else 5.8 if k in (0, m - 1) else 2.65
                    )
                    + 0.45 * j / n,
                    4,
                )
                for k, s in enumerate(lines)
            ]
            peer_lines.append(line_scores)
    return peer_lines


class Regions:
    """Peer-region scorer backed by the initial linear, coverage and trust heads."""

    def __init__(self, weights: dict) -> None:
        """Prepare float32 MLX head parameters from the preloaded weights dictionary."""
        self.heads = {
            name: {k: mx.array(v, dtype=mx.float32) for k, v in weights[name].items()}
            for name in ("linear", "coverage", "trust")
        }
        mx.eval(self.heads)

    def logits(
        self,
        items: list[str],
        probes: list[str],
        context: str,
        prior: list[list[float]],
    ) -> dict[str, np.ndarray]:
        """Return per-head priority logits for supported dual-probe request profiles."""
        if len(probes) != 2 or not context.endswith(SOURCE):
            raise InvalidEvidence("Expected a two-probe OMP compaction request")
        x = np.column_stack(
            (
                design(items, probes, context, prior),
                np.asarray(signals(items, probes, context, prior), "f"),
            )
        )
        out = {}
        features = mx.array(x)
        for name, w in self.heads.items():
            z = (features - w["mean"]) / w["scale"]
            v = z @ w["u"] + w["bias"]
            if "w" in w:
                v += mx.tanh(z @ w["w"] + w["b"]) @ w["v"]
            v = np.asarray(v)
            if not np.isfinite(v).all():
                raise InvalidEvidence("nonfinite priority")
            out[name] = v
        return out

    def peer(
        self,
        steps: list[dict],
        plan: dict,
        scores: list[list[float]],
        features: list[np.ndarray],
        *,
        size: int | None = None,
    ) -> list[list[float]]:
        """Return per-step peer line priorities rounded to 4 decimals."""
        v = self.logits(**plan["request"], prior=scores)
        return rank(
            steps,
            plan["members"],
            v,
            features,
            plan["kept"],
            scores,
            plan["target"],
            size=size,
        )
