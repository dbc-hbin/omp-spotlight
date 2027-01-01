"""Query-only LoRA composition and request-wide correction for Medium recall."""

from typing import Literal

import numpy as np
from numpy.typing import NDArray

Domain = Literal["code", "search"]
_Float = NDArray[np.float32]
Factors = dict[str, _Float]


class ProjectionError(ValueError):
    """The active profile, projection layout or readout does not match this request."""


def compose(domain: Domain, base: Factors) -> tuple[Factors, _Float]:
    """Stack the profile and recall projections without changing either source."""
    from recall.adapter import load_joint

    factors, correction = load_joint(domain)
    if not base:
        return {k: np.ascontiguousarray(v) for k, v in factors.items()}, correction
    if base.keys() != factors.keys():
        raise ProjectionError("Medium and recall LoRA projections differ", base.keys() ^ factors.keys())
    merged = {
        k: np.ascontiguousarray(np.concatenate((v, factors[k]), axis=1 if k.endswith(".a") else 0))
        for k, v in base.items()
    }
    return merged, correction


def correct(prior: list[float], peaks: list[_Float], correction: _Float) -> list[float]:
    """Normalize each global head across all lines, including other tokenizer windows."""
    x = np.clip(np.concatenate(peaks, axis=0), -15, 0)
    if x.shape != (len(prior), 24):
        raise ProjectionError("Expected 24 Medium peaks per scored line", x.shape, len(prior))
    centered = x - x.mean(axis=0)
    normalized = np.clip(centered / np.sqrt((centered * centered).mean(axis=0) + 1e-5), -5, 5)
    p = np.clip(np.asarray(prior, dtype=np.float32), 1e-6, 1 - 1e-6)
    logits = np.log(p) - np.log1p(-p) + normalized @ correction
    return np.exp(-np.logaddexp(0, -logits)).tolist()
