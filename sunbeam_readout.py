"""Sunbeam 1 Tiny readout, adapted from Alexander Nicholson's inference.py.

Source: https://huggingface.co/alexandernicholson/sunbeam-1-tiny/blob/a6d6fd088b6dd351fcf74deec42318e86d4e2c72/inference.py
Modified for native MLX, preselected query tokens and the released v11 head only.
Licensed under CC BY-NC-SA 4.0: https://creativecommons.org/licenses/by-nc-sa/4.0/
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache, wraps

import mlx.core as mx
import mlx.nn as nn

from sunbeam_stats import causal_softmax, project_logits, token_stats


@dataclass(frozen=True, slots=True)
class LineLayout:
    """One cumulative end per line, excluding BOS; doc_len includes BOS."""

    doc_len: int
    counts: mx.array
    ends: mx.array

    @classmethod
    def from_rows(cls, rows: list[list[int]], bos: int) -> tuple[mx.array, "LineLayout"]:
        ids = mx.array([[bos] + [t for row in rows for t in row]])
        counts = mx.array(list(map(len, rows)), dtype=mx.int32)
        return ids, cls(ids.size, counts.astype(mx.float32), mx.cumsum(counts))


@dataclass(frozen=True, slots=True)
class Document:
    """Only the document layout and prefix KV survive a request."""

    digest: bytes | None
    layout: LineLayout
    layers: dict[int, mx.array] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Readout:
    """One sequence's attention boundaries and global-layer features."""

    layout: LineLayout
    query_start: int
    document: Document | None = None
    offset: int = 0
    features: list[mx.array] = field(default_factory=list)
    head_groups: int = 1
    adapters: Mapping[str, mx.array] | None = None
    share_keys: bool = False

    @property
    def prefill(self) -> bool:
        return self.document is not None and not self.offset

    def project(self, layer: int, name: str, projection: nn.Module, x: mx.array) -> mx.array:
        """Adapt only the question. A cached document must never depend on the probe."""
        base = projection(x)
        if not self.offset or self.adapters is None:
            return base
        key = f"{layer}.{name}"
        if key + ".a" not in self.adapters:
            return base
        delta = x.astype(mx.float32) @ self.adapters[key + ".a"] @ self.adapters[key + ".b"]
        return (base + delta).astype(base.dtype)

    def attend(self, attention, q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        return attention._query_attention(q, k, v)

    def collect(self, q: mx.array, k: mx.array, prefix: mx.array | None = None) -> None:
        """Bound the live FP32 scores without splitting a query or a line."""
        if self.head_groups == 1:
            self.features.append(line_features(q, k, self.layout, prefix=prefix))
            return
        # Every head tile projects the same keys in FP32. Keep one conversion
        # local to this readout; never expand the cached BF16 document itself.
        if self.share_keys:
            k = k.astype(mx.float32)
            if prefix is not None:
                prefix = prefix.astype(mx.float32)
        tiles = []
        for heads in mx.split(q, self.head_groups, axis=1):
            tile = line_features(heads, k, self.layout, prefix=prefix, groups=self.head_groups)
            mx.eval(tile)
            tiles.append(tile.reshape(self.layout.counts.size, 4, -1))
        # The head expects four consecutive statistics, each with all heads.
        self.features.append(mx.concatenate(tiles, axis=2).reshape(self.layout.counts.size, -1))


def query_attention(q: mx.array, k: mx.array, v: mx.array, scale: float) -> mx.array:
    """Causal d512 readout: every row sees at least the document and its own key."""
    rows, keys = q.shape[2], k.shape[2]
    if (16 < rows <= 64 and keys <= 8192 and q.dtype == k.dtype == mx.bfloat16
            and mx.default_device() == mx.gpu and mx.metal.is_nax_available()):
        return causal_softmax((q * scale) @ k.swapaxes(-2, -1)) @ v
    # Keep the native fast paths. MLX 0.33 uses the general fallback below
    # 1024 query blocks, including two passes for potentially all-masked rows.
    if (rows < 512 or q.shape[1] * math.ceil(rows / 32) >= 1024
            or mx.default_device() != mx.gpu or not mx.metal.is_nax_available()):
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
    visible = mx.arange(keys) <= mx.arange(keys - rows, keys)[:, None]
    logits = (q * scale) @ k.swapaxes(-2, -1)
    return mx.softmax(mx.where(visible, logits, -mx.inf), axis=-1, precise=True) @ v


@cache
def _line_pool():
    """One SIMD group owns each (line, head), avoiding unordered atomic additions."""
    return mx.fast.metal_kernel(
        name="sunbeam_line_pool",
        input_names=["values", "ends"],
        output_names=["out"],
        source="""
            uint lane = thread_position_in_grid.x;
            uint line = thread_position_in_grid.y, head = thread_position_in_grid.z;
            uint width = values_shape[1], heads = values_shape[0] / 3;
            uint begin = line ? ends[line - 1] : 0, end = ends[line];
            float sm = -INFINITY, peak = -INFINITY, raw = -INFINITY, sum = 0;
            for (uint j = begin + lane; j < end; j += 32) {
                uint i = head * width + j + 1;  // Skip BOS.
                float centered = values[i + heads * width];
                sm = max(sm, values[i]);
                peak = max(peak, centered);
                sum += centered;
                raw = max(raw, values[i + 2 * heads * width]);
            }
            sm = simd_max(sm);
            peak = simd_max(peak);
            sum = simd_sum(sum);
            raw = simd_max(raw);
            if (lane == 0) {
                uint i = line * 4 * heads + head;
                out[i] = end > begin ? sm : -15.0f;
                out[i + heads] = end > begin ? peak : 0.0f;
                out[i + 2 * heads] = end > begin ? sum / float(end - begin) : 0.0f;
                out[i + 3 * heads] = end > begin ? raw : 0.0f;
            }
        """,
    )


def _fp32_readout(fn):
    """Keep score products on device without reducing FP32 operands to TF32."""
    @wraps(fn)
    def run(*args, **kwargs):
        with mx.config.scoped_update(MLX_ENABLE_TF32=0):
            result = fn(*args, **kwargs)
            # MLX is lazy: submit before the scope ends. The BF16 backbone
            # remains eligible for NAX regardless of the FP32 setting.
            mx.async_eval(result)
            return result
    return run


@_fp32_readout
def line_features(q: mx.array, k: mx.array, layout: LineLayout, *,
                  prefix: mx.array | None = None, groups: int = 1) -> mx.array:
    """Pool one global layer's content-query attention into four features per head and line."""
    doc_len = layout.doc_len
    queries = q[0]
    keys = k[0, 0]

    query_len = queries.shape[1]
    # The exit layer needs no joint KV buffer: its two projections are independent.
    if prefix is None:
        doc, keys = keys[:doc_len], keys[doc_len:]
    else:
        doc = prefix[0, 0]
    tail_len = keys.shape[0]
    causal = mx.arange(tail_len) <= mx.arange(tail_len - query_len, tail_len)[:, None]
    tail = project_logits(queries, keys)
    lse = mx.logsumexp(mx.where(causal, tail, -mx.inf), axis=-1, keepdims=True)

    # BOS contributes to both document statistics but is not assigned to a line.
    chunks = range(0, doc_len, 4096)
    first = last = project_logits(queries, doc[:chunks.step])
    total = first.sum(axis=-1, keepdims=True)
    lse = mx.logaddexp(lse, mx.logsumexp(first, axis=-1, keepdims=True))
    for start in chunks[1:]:
        last = project_logits(queries, doc[start : start + chunks.step])
        total = total + last.sum(axis=-1, keepdims=True)
        lse = mx.logaddexp(lse, mx.logsumexp(last, axis=-1, keepdims=True))
    mean = total / doc_len

    pooled = []
    for start in chunks:
        # Server windows fit in two blocks. Recompute only interior blocks
        # of unbounded standalone files rather than keeping every block live.
        if start == 0:
            logits = first
        elif start == chunks[-1]:
            logits = last
        else:
            logits = project_logits(queries, doc[start : start + chunks.step])
        pooled.append(token_stats(logits, lse, mean, groups, chunks.step))
    values = mx.concatenate(pooled, axis=1)
    counts = layout.counts
    if mx.default_device() == mx.gpu and mx.metal.is_available():
        heads = queries.shape[0]
        return _line_pool()(
            inputs=[values, layout.ends], grid=(32, counts.size, heads), threadgroup=(32, 4, 1),
            output_shapes=[(counts.size, 4 * heads)], output_dtypes=[mx.float32],
        )[0]

    return pool_lines(values, layout)


def pool_lines(values: mx.array, layout: LineLayout) -> mx.array:
    """Differentiable counterpart of the Metal pooling kernel, also used on CPU."""
    counts = layout.counts
    tokens = values[:, 1:]
    line_ids = mx.searchsorted(layout.ends, mx.arange(layout.doc_len - 1), side="right")
    maxima = mx.full((tokens.shape[0], counts.size), -mx.inf).at[:, line_ids].maximum(tokens)
    sm_max, centered_max, raw_max = mx.split(maxima, 3)
    centered_sum = mx.zeros_like(centered_max).at[:, line_ids].add(mx.split(tokens, 3)[1])
    empty = counts == 0
    return mx.concatenate([
        mx.where(empty, -15.0, sm_max),
        mx.where(empty, 0.0, centered_max),
        centered_sum / mx.maximum(counts, 1.0),
        mx.where(empty, 0.0, raw_max),
    ]).T


class ReadoutHead:
    """Depth-specific Tiny v11 evidence, dependency and combined line probabilities."""

    def __init__(self, weights: Mapping[str, mx.array]) -> None:
        self.weights = {
            name: value.astype(mx.int32 if name.startswith("idx_") else mx.float32)
            for name, value in weights.items()
        }

    def _linear(self, name: str, x: mx.array) -> mx.array:
        return x @ self.weights[name + ".weight"].T + self.weights[name + ".bias"]

    def _conv(self, name: str, h: mx.array, dilation: int) -> mx.array:
        """Convert depthwise kernels from PyTorch's OIK order to MLX's OKI."""
        kernel = self.weights[name + ".weight"].transpose(0, 2, 1)
        out = mx.conv1d(h[None], kernel, padding=2 * dilation, dilation=dilation, groups=h.shape[1])
        return out[0] + self.weights[name + ".bias"]

    @_fp32_readout
    def __call__(self, features: mx.array, counts: mx.array, doc_tokens: int) -> tuple[mx.array, mx.array, mx.array]:
        """Score concatenated global layer features in increasing layer order."""
        # Retire the large attention intermediates before building the small head.
        mx.eval(features)
        return self.classify(features, counts, doc_tokens)

    def classify(self, features: mx.array, counts: mx.array, doc_tokens: int) -> tuple[mx.array, mx.array, mx.array]:
        """Pure MLX readout; the inference wrapper owns synchronization."""
        x = features.astype(mx.float32)
        w = self.weights
        sm = mx.clip(x[:, w["idx_sm"]], -15.0, 0.0)
        normalized = []
        for group in ("sm", "clmax", "clmean", "rlmax"):
            values = sm if group == "sm" else x[:, w["idx_" + group]]
            name = "norm_" + group
            normalized.append(mx.fast.layer_norm(values, w[name + ".weight"], w[name + ".bias"], 1e-5))
        xn = mx.concatenate(normalized, axis=-1)
        mean = xn.mean(axis=0)
        context = mx.concatenate([mean, xn.max(axis=0)])
        line = mx.concatenate([xn, xn - mean, mx.log1p(counts[:, None])], axis=-1)
        h = nn.silu(self._linear("proj_in", line))
        local = nn.silu(self._linear("pw", self._conv("conv", h, 1)))
        dilated = nn.silu(self._linear("pw_dil", self._conv("conv_dil", h, 4)))
        h = h + mx.sigmoid(self._linear("conv_gate", context)) * local
        h = h + mx.sigmoid(self._linear("conv_dil_gate", context)) * dilated

        # Document attention statistics ignore empty lines unless every line is empty.
        nonempty = counts[:, None] > 0.5
        include = nonempty | ~nonempty.any()
        sm_mean = (sm * include).sum(axis=0) / include.sum()
        sm_max = mx.where(include, sm, -mx.inf).max(axis=0)
        size = mx.array([math.log1p(counts.size), math.log1p(doc_tokens if doc_tokens > 0 else counts.size * 8)])
        bias = self._linear("sm_doc_gate", mx.concatenate([sm_mean, sm_max, size]))
        raw = self._linear("sm_line_skip", sm) * nonempty
        logits = mx.concatenate([
            self._linear("out_" + name, h) + self._linear("skip_" + name, line)
            for name in ("ev", "dep")
        ], axis=-1) + raw + bias
        log_weights = nn.log_softmax(self._linear("rubric_gate", context)) + math.log(2.0)
        combined = mx.logsumexp(logits + log_weights, axis=-1)
        return mx.sigmoid(logits[:, 0]), mx.sigmoid(logits[:, 1]), mx.sigmoid(combined)
