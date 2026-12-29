"""NumPy Medium readout adapted from dbc-hbin's ROCm port of Alexander Nicholson's inference.py.

https://huggingface.co/alexandernicholson/sunbeam-1-tiny/blob/a6d6fd088b6dd351fcf74deec42318e86d4e2c72/inference.py
Licensed under CC BY-NC-SA 4.0: https://creativecommons.org/licenses/by-nc-sa/4.0/
"""

import math
from pathlib import Path
from typing import Final

import numpy as np
from model import DEFAULT, REVISION
from numpy.typing import NDArray
from safetensors.numpy import safe_open

_GROUPS: Final = ("sm", "clmax", "clmean", "rlmax")
_Float = NDArray[np.float32]


class ReadoutError(ValueError):
    def __init__(self, path: Path, reason: str) -> None:
        self.path = path
        super().__init__(f"{path}: {reason}")


def _profiles(root: Path, folder: Path) -> dict[str, dict[str, _Float]]:
    """Validate the Medium checkpoint and preblend the text adaptation once."""
    base_path = folder / "sunbeam_heads.safetensors"
    with safe_open(base_path, framework="np") as source:
        names = source.keys()
        base = {k[4:]: source.get_tensor(k) for k in names if k.startswith("L15.")}
    for offset, group in enumerate(_GROUPS):
        name = "idx_" + group
        expected = np.arange(96).reshape(3, 4, 8)[:, offset].ravel()
        idx = base.pop(name, None)
        if idx is None or idx.dtype != np.int64 or not np.array_equal(idx, expected):
            raise ReadoutError(base_path, f"invalid Medium feature indices: {name}")

    path = root / "spotlight_medium.safetensors"
    with safe_open(path, framework="np") as source:
        meta = source.metadata() or {}
        if meta.get("model") != DEFAULT or meta.get("revision") != REVISION:
            raise ReadoutError(path, "Spotlight readout does not match the backbone")
        if len(base) != 36 or set(source.keys()) != base.keys():
            raise ReadoutError(path, "invalid Medium parameter names")
        text = {k: source.get_tensor(k) for k in base}
    for k, value in text.items():
        if value.shape != base[k].shape or value.dtype != np.float32 or base[k].dtype != np.float32:
            raise ReadoutError(path, f"invalid Medium parameter shape or dtype: {k}")
        if not np.isfinite(value).all() or not np.isfinite(base[k]).all():
            raise ReadoutError(path, f"nonfinite Medium parameter: {k}")
    mixed = {k: base[k] + 0.5 * (text[k] - base[k]) for k in base}
    return {"base": base, "quantity": base, "single": mixed, "search": mixed, "text": text}


def _sigmoid(x: _Float) -> _Float:
    with np.errstate(over="ignore"):
        return 1 / (1 + np.exp(-x))


class Head:
    def __init__(self, root: Path, folder: Path) -> None:
        self._weights = _profiles(root, folder)

    def classify(self, features: list[_Float], counts: list[int], profile: str) -> _Float:
        """Apply the v11 evidence/dependency head to three global layers."""
        w = self._weights[profile]
        lengths = np.asarray(counts, dtype=np.float32)

        def linear(name: str, values: _Float) -> _Float:
            return values @ w[name + ".weight"].T + w[name + ".bias"]

        # Gather the four groups in the validated index order, each containing 3 x 8 heads.
        groups = np.concatenate(features, axis=1).reshape(len(counts), 3, 4, 8)
        groups = groups.transpose(2, 0, 1, 3).reshape(4, len(counts), 24)
        sm = groups[0]
        np.clip(sm, -15, 0, out=sm)
        norm = groups - groups.mean(axis=-1, keepdims=True)
        norm /= np.sqrt((norm * norm).mean(axis=-1, keepdims=True) + 1e-5)
        for values, group in zip(norm, _GROUPS, strict=True):
            values *= w["norm_" + group + ".weight"]
            values += w["norm_" + group + ".bias"]
        xn = np.concatenate(norm, axis=1)
        mean = xn.mean(axis=0)
        context = np.concatenate((mean, xn.max(axis=0)))
        line = np.concatenate((xn, xn - mean, np.log1p(lengths[:, None])), axis=1)
        initial = linear("proj_in", line)
        initial *= _sigmoid(initial)
        h = initial.copy()
        for suffix, dilation in (("", 1), ("_dil", 4)):
            name = "conv" + suffix
            pad = 2 * dilation
            padded = np.pad(initial, ((pad, pad), (0, 0)))
            conv = np.zeros_like(initial)
            for i, weight in enumerate(w[name + ".weight"][:, 0].T):
                start = i * dilation
                conv += padded[start : start + len(counts)] * weight
            local = linear("pw" + suffix, conv + w[name + ".bias"])
            h += _sigmoid(linear(name + "_gate", context)) * (local * _sigmoid(local))

        nonempty = lengths > 0
        included = sm[nonempty] if nonempty.any() else sm
        size = np.array([math.log1p(len(counts)), math.log1p(sum(counts) + 1)], dtype=np.float32)
        bias = linear("sm_doc_gate", np.concatenate((included.mean(0), included.max(0), size)))
        raw = linear("sm_line_skip", sm) * nonempty[:, None]
        logits = (
            np.concatenate([linear("out_" + tag, h) + linear("skip_" + tag, line) for tag in ("ev", "dep")], axis=1)
            + raw
            + bias
        )
        gate = linear("rubric_gate", context)
        weights = gate - np.logaddexp.reduce(gate) + math.log(2)
        return _sigmoid(np.logaddexp.reduce(logits + weights, axis=1))
