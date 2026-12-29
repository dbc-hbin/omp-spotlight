"""Sunbeam 1 Tiny Medium readout, adapted for tiled PyTorch/ROCm inference.

Based on dbc-hbin's MLX port and Alexander Nicholson's inference.py:
https://huggingface.co/alexandernicholson/sunbeam-1-tiny/blob/a6d6fd088b6dd351fcf74deec42318e86d4e2c72/inference.py
Licensed under CC BY-NC-SA 4.0: https://creativecommons.org/licenses/by-nc-sa/4.0/
"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor

from model import DEFAULT, REVISION

_GROUPS: Final = ("sm", "clmax", "clmean", "rlmax")
_KEY_TILE: Final = 4096
_QUERY_TILE: Final = 128


@dataclass(frozen=True, slots=True)
class _Layout:
    doc_len: int  # includes BOS
    counts: Tensor
    line_ids: Tensor  # excludes BOS


class ReadoutError(ValueError):
    def __init__(self, path: Path, reason: str) -> None:
        self.path = path
        super().__init__(f"{path}: {reason}")


def _profiles(root: Path, folder: Path) -> dict[str, dict[str, Tensor]]:
    """Match sunbeam_worker: blend parameters once; adapters belong to the backbone."""
    base_path = folder / "sunbeam_heads.safetensors"
    with safe_open(base_path, framework="pt", device="cpu") as source:
        base = {k[4:]: source.get_tensor(k) for k in source.keys() if k.startswith("L15.")}
    for offset, group in enumerate(_GROUPS):
        name = "idx_" + group
        expected = torch.arange(96).view(3, 4, 8)[:, offset].reshape(-1)
        if name not in base or base[name].dtype != torch.int64 or not torch.equal(base[name], expected):
            raise ReadoutError(base_path, f"invalid Medium feature indices: {name}")

    path = root / "spotlight_medium.safetensors"
    with safe_open(path, framework="pt", device="cpu") as source:
        meta = source.metadata() or {}
        if meta.get("model") != DEFAULT or meta.get("revision") != REVISION:
            raise ReadoutError(path, "Spotlight readout does not match the backbone")
        params = {k for k in base if not k.startswith("idx_")}
        if len(params) != 36 or set(source.keys()) != params:
            raise ReadoutError(path, "invalid Medium parameter names")
        trained = {k: source.get_tensor(k) for k in params}
    for k, value in trained.items():
        if value.shape != base[k].shape or value.dtype != torch.float32 or base[k].dtype != torch.float32:
            raise ReadoutError(path, f"invalid Medium parameter shape or dtype: {k}")
        if not torch.isfinite(value).all() or not torch.isfinite(base[k]).all():
            raise ReadoutError(path, f"nonfinite Medium parameter: {k}")
    original = {k: value.to("cuda") for k, value in base.items()}
    text = original | {k: value.to("cuda") for k, value in trained.items()}
    mixed = original | {k: original[k] + 0.5 * (text[k] - original[k]) for k in params}
    return {"base": original, "quantity": original, "single": mixed, "search": mixed, "text": text}


def _pool(stats: Tensor, layout: _Layout) -> Tensor:
    """Pool token maxima and the mean of centered maxima, skipping BOS."""
    counts = layout.counts
    tokens = stats[:, 1:]
    maxima = stats.new_full((24, counts.numel()), -math.inf)
    maxima.scatter_reduce_(1, layout.line_ids.expand_as(tokens), tokens, "amax")
    sm, centered, raw = maxima.chunk(3)
    sums = torch.zeros_like(centered)
    sums.scatter_add_(1, layout.line_ids.expand_as(tokens[8:16]), tokens[8:16])
    empty = counts == 0
    return torch.cat((sm.masked_fill(empty, -15), centered.masked_fill(empty, 0),
                      sums / counts.clamp_min(1), raw.masked_fill(empty, 0))).T


def _token_stats(queries: Tensor, keys: Tensor, doc_len: int) -> Tensor:
    """Reduce the complete question without allocating a question-by-document matrix."""
    rows = queries.shape[1]
    stats = torch.full((24, doc_len), -math.inf, device=keys.device, dtype=torch.float32)
    high, centered, raw = stats.chunk(3)
    raw.zero_()
    doc = range(0, doc_len, _KEY_TILE)
    for start in range(0, rows, _QUERY_TILE):
        q = queries[:, start:start + _QUERY_TILE].float().contiguous()
        # The prompt precedes the content rows. Only future question keys are masked.
        first = keys.shape[0] - rows + start
        stop = first + q.shape[1]
        positions = torch.arange(first, stop, device=q.device)[:, None]
        total = q.new_zeros((*q.shape[:2], 1))
        lse = torch.full_like(total, -math.inf)
        for left in range(doc_len, stop, _KEY_TILE):
            right = min(left + _KEY_TILE, stop)
            tail = q @ keys[left:right].float().T
            if right > first + 1:
                tail.masked_fill_(torch.arange(left, right, device=q.device) > positions, -math.inf)
            lse = torch.logaddexp(lse, tail.logsumexp(-1, keepdim=True))

        # Cache at most two 16 MiB tiles. Larger documents trade recomputation for space.
        cached: list[Tensor] = []
        for left in doc:
            right = min(left + _KEY_TILE, doc_len)
            logits = q @ keys[left:right].float().T
            total.add_(logits.sum(-1, keepdim=True))
            lse = torch.logaddexp(lse, logits.logsumexp(-1, keepdim=True))
            if len(cached) < 2:
                cached.append(logits)
        mean = total / doc_len
        for i, left in enumerate(doc):
            span = slice(left, min(left + _KEY_TILE, doc_len))
            logits = cached[i] if i < len(cached) else q @ keys[span].float().T
            high[:, span] = torch.maximum(high[:, span], (logits - lse).amax(1))
            centered[:, span] = torch.maximum(centered[:, span], (logits - mean).amax(1))
            raw[:, span].add_(logits.sum(1))
    raw.div_(rows)
    return stats


class Readout:
    def __init__(self, root: Path, folder: Path) -> None:
        self._weights = _profiles(root, folder)

    @staticmethod
    def layout(counts: list[int]) -> _Layout:
        """Build reusable line indices; repeated ends represent empty lines."""
        lengths = torch.tensor(counts, device="cuda", dtype=torch.int64)
        size = sum(counts)
        ids = torch.searchsorted(lengths.cumsum(0), torch.arange(size, device="cuda"), right=True)
        return _Layout(size + 1, lengths.float(), ids)

    @staticmethod
    @torch.inference_mode()
    def collect(q: Tensor, k: Tensor, layout: _Layout) -> Tensor:
        """Return [lines, 32] for one global layer, using unit attention scale."""
        return _pool(_token_stats(q[0], k[0, 0], layout.doc_len), layout)

    @torch.inference_mode()
    def classify(self, features: list[Tensor], layout: _Layout, profile: str) -> Tensor:
        """Combine evidence and dependency logits using the selected v11 head."""
        w = self._weights[profile]
        counts = layout.counts
        x = torch.cat(features, dim=1)

        def linear(name: str, values: Tensor) -> Tensor:
            return F.linear(values, w[name + ".weight"], w[name + ".bias"])

        normalized = []
        sm = x.index_select(1, w["idx_sm"]).clamp(-15, 0)
        for group in _GROUPS:
            values = sm if group == "sm" else x.index_select(1, w["idx_" + group])
            name = "norm_" + group
            normalized.append(F.layer_norm(values, (24,), w[name + ".weight"], w[name + ".bias"], 1e-5))
        xn = torch.cat(normalized, dim=1)
        mean = xn.mean(0)
        context = torch.cat((mean, xn.amax(0)))
        line = torch.cat((xn, xn - mean, counts.log1p()[:, None]), dim=1)
        initial = F.silu(linear("proj_in", line))
        h = initial
        for suffix, dilation in (("", 1), ("_dil", 4)):
            # Both depthwise kernels operate on the original projection, not each other.
            name = "conv" + suffix
            pad = 2 * dilation
            windows = F.pad(initial, (0, 0, pad, pad)).unfold(0, 2 * pad + 1, 1)[..., ::dilation]
            conv = (windows * w[name + ".weight"][:, 0]).sum(-1) + w[name + ".bias"]
            h = h + linear(name + "_gate", context).sigmoid() * F.silu(linear("pw" + suffix, conv))

        nonempty = counts[:, None] > 0
        include = nonempty | ~nonempty.any()
        sm_mean = (sm * include).sum(0) / include.sum()
        sm_max = sm.masked_fill(~include, -math.inf).amax(0)
        size = sm.new_tensor([math.log1p(counts.numel()), math.log1p(layout.doc_len)])
        bias = linear("sm_doc_gate", torch.cat((sm_mean, sm_max, size)))
        raw = linear("sm_line_skip", sm) * nonempty
        logits = torch.cat([linear("out_" + tag, h) + linear("skip_" + tag, line)
                            for tag in ("ev", "dep")], dim=1) + raw + bias
        weights = F.log_softmax(linear("rubric_gate", context), dim=-1) + math.log(2)
        return (logits + weights).logsumexp(-1).sigmoid()
