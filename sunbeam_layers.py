"""Gemma 4 text blocks used by Sunbeam Tiny, with no generation runtime imports.

Implements the fixed released text topology with MLX primitives. Reference:
https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/models/gemma4_text.py
"""

import math
from contextlib import nullcontext
from dataclasses import dataclass, field, fields, replace

import mlx.core as mx
import mlx.nn as nn

from sunbeam_gates import gate_up, gated, tile_factors
from sunbeam_readout import Readout, query_attention

TILE_PREFILL_ABOVE = 3500


@dataclass(frozen=True, slots=True)
class TinyConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    num_kv_shared_layers: int
    head_dim: int
    global_head_dim: int
    global_partial_rotary_factor: float
    sliding_window: int
    layer_types: list[str]
    rms_norm_eps: float
    rope_theta: float
    rope_theta_global: float
    hidden_size_per_layer_input: int
    vocab_size_per_layer_input: int
    use_double_wide_mlp: bool
    qk_scale_factor: float

    @classmethod
    def from_dict(cls, config: dict) -> "TinyConfig":
        """Only the released Tiny text architecture has this projection and readout layout."""
        if (config["model_type"] != "gemma4_text" or config["attention_k_eq_v"]
                or config["num_key_value_heads"] != 1 or config["num_global_key_value_heads"] != 1
                or not config["prefix_lm"] or not config["content_only_query"]):
            raise UnsupportedBackbone(config["model_type"])
        return cls(**{field.name: config[field.name] for field in fields(cls)})


class UnsupportedBackbone(ValueError):
    """The local model is not the supported single-KV-head Sunbeam backbone."""


class Projections(nn.Module):
    """Only the global layers use partial proportional rotation."""

    def __init__(self, config: TinyConfig, index: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = index
        self.is_sliding = config.layer_types[index] == "sliding_attention"
        self.has_kv = index < config.num_hidden_layers - config.num_kv_shared_layers
        self.scale = config.qk_scale_factor
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = width = config.head_dim if self.is_sliding else config.global_head_dim
        hidden = config.hidden_size
        self.q_proj = nn.Linear(hidden, self.n_heads * width, bias=False)
        self.o_proj = nn.Linear(self.n_heads * width, hidden, bias=False)
        self.q_norm = nn.RMSNorm(width, eps=config.rms_norm_eps)
        if self.has_kv:
            self.k_proj = nn.Linear(hidden, width, bias=False)
            self.v_proj = nn.Linear(hidden, width, bias=False)
            self.k_norm = nn.RMSNorm(width, eps=config.rms_norm_eps)
        if not self.is_sliding:
            rotated = int(config.global_partial_rotary_factor * width)
            powers = mx.arange(0, rotated, 2, dtype=mx.float32) / width
            self._freqs = mx.concatenate([config.rope_theta_global ** powers,
                                         mx.full(((width - rotated) // 2,), mx.inf)])

    def rope(self, x: mx.array, offset: int = 0) -> mx.array:
        return mx.fast.rope(x, self.head_dim, traditional=False, scale=1.0, offset=offset,
                            base=self.config.rope_theta if self.is_sliding else None,
                            freqs=None if self.is_sliding else self._freqs)

    def _query_attention(self, q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        """Bound long d512 causal attention without slicing its key or time axes."""
        rows, keys = q.shape[2], k.shape[2]
        if (rows * keys <= 8 * 1024**2 or mx.default_device() != mx.gpu
                or not mx.metal.is_nax_available() or mx.device_info()["device_name"] != "Apple M5 Pro"):
            return query_attention(q, k, v, self.scale)
        # MLX 0.33 NAX changes the AV summation order at K >= 3M.
        # M is the number of query rows times the number of heads in a tile.
        groups = 4 if keys < 3 * rows * (self.n_heads // 4) else 2
        if keys >= 3 * rows * (self.n_heads // groups):
            return query_attention(q, k, v, self.scale)
        outputs = []
        for tile in mx.split(q, groups, axis=1):
            out = query_attention(tile, k, v, self.scale)
            mx.eval(out)
            outputs.append(out)
        return mx.concatenate(outputs, axis=1)


class FeedForward(nn.Module):
    def __init__(self, hidden: int, width: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, width, bias=False)
        self.up_proj = nn.Linear(hidden, width, bias=False)
        self.down_proj = nn.Linear(width, hidden, bias=False)

    def __call__(self, x: mx.array, *, boundary: int | None = None) -> mx.array:
        hidden = gate_up(x, self.gate_proj, self.up_proj)
        if boundary is not None and x.shape[1] > 128:
            # Above two NAX row tiles the narrower down projection changes
            # its split-K sum order. Preserve the original per-probe shapes.
            parts = mx.split(hidden, [boundary], axis=1)
            return mx.concatenate([self.down_proj(part) for part in parts], axis=1)
        return self.down_proj(hidden)

    def tiled(self, x: mx.array, limit: int) -> mx.array:
        """Overlap two balanced tiles; a tiny tail would switch MLX matmul kernels."""
        length = x.shape[1]
        width = math.ceil(length / math.ceil(length / limit))
        factors = tile_factors(x, self.gate_proj, self.up_proj)
        outputs = []
        for start in range(0, length, width):
            y = self.down_proj(gate_up(x[:, start:start + width], self.gate_proj, self.up_proj, factors))
            mx.async_eval(y)
            if outputs:
                mx.eval(outputs[-1])
            outputs.append(y)
        return mx.concatenate(outputs, axis=1)


@dataclass(frozen=True, slots=True)
class _Sequence:
    readout: Readout
    h: mx.array
    inputs: mx.array
    index: mx.array | None
    shared: dict[int, tuple[mx.array, mx.array]] = field(default_factory=dict)


class TinyBlock(nn.Module):
    def __init__(self, config: TinyConfig, attention: Projections) -> None:
        super().__init__()
        h, width = config.hidden_size, config.hidden_size_per_layer_input
        self.self_attn = attention
        self.pages = nullcontext()
        self.double_wide = config.use_double_wide_mlp and not attention.has_kv
        self.mlp = FeedForward(h, config.intermediate_size * (2 if self.double_wide else 1))
        self.input_layernorm = nn.RMSNorm(h, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(h, eps=config.rms_norm_eps)
        self.pre_feedforward_layernorm = nn.RMSNorm(h, eps=config.rms_norm_eps)
        self.post_feedforward_layernorm = nn.RMSNorm(h, eps=config.rms_norm_eps)
        self.per_layer_input_gate = nn.Linear(h, width, bias=False)
        self.per_layer_projection = nn.Linear(width, h, bias=False)
        self.post_per_layer_input_norm = nn.RMSNorm(h, eps=config.rms_norm_eps)
        self.layer_scalar = mx.ones((1,))

    def finish(self, sequences: list[_Sequence], i: int, tiled: bool) -> None:
        """Only the token-wise FFN shares a launch. Narrow projections stay per query."""
        h = sequences[0].h if len(sequences) == 1 else mx.concatenate([s.h for s in sequences], axis=1)
        x = self.pre_feedforward_layernorm(h)
        boundary = sequences[0].h.shape[1] if len(sequences) == 2 else None
        ff = self.mlp.tiled(x, 768 if self.double_wide else 1280) if tiled else self.mlp(x, boundary=boundary)
        h = h + self.post_feedforward_layernorm(ff)
        offset = 0
        for j, seq in enumerate(sequences):
            end = offset + seq.h.shape[1]
            part = h if len(sequences) == 1 else h[:, offset:end]
            extra = seq.inputs[:, :, i]
            if seq.index is not None:
                extra = mx.take(extra, seq.index, axis=1)
            gate = gated(self.per_layer_input_gate(part), extra)
            updated = part + self.post_per_layer_input_norm(self.per_layer_projection(gate))
            sequences[j] = replace(seq, h=updated * self.layer_scalar)
            offset = end


class TinyModel(nn.Module):
    def __init__(self, config: TinyConfig, attention: type[Projections]) -> None:
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size_per_layer_input
        self.hidden_size_per_layer_input = width = config.hidden_size_per_layer_input
        self.embed_scale = config.hidden_size ** 0.5
        self.embed_tokens = nn.Embedding(self.vocab_size, config.hidden_size)
        self.embed_tokens_per_layer = nn.Embedding(self.vocab_size, config.num_hidden_layers * width)
        self.per_layer_model_projection = nn.Linear(config.hidden_size, config.num_hidden_layers * width, bias=False)
        self.per_layer_projection_norm = nn.RMSNorm(width, eps=config.rms_norm_eps)
        self.layers = [TinyBlock(config, attention(config, i)) for i in range(config.num_hidden_layers)]
        self.previous_kvs = []
        sources = {}
        for i, layer in enumerate(self.layers):
            kind = config.layer_types[i]
            if layer.self_attn.has_kv:
                sources[kind] = i
            self.previous_kvs.append(sources[kind])

    def inputs(self, ids: mx.array) -> tuple[mx.array, mx.array]:
        """The pruned projection and embeddings share a width, including only executed gates."""
        h = self.embed_tokens(ids) * self.embed_scale
        width = self.hidden_size_per_layer_input
        extra = self.embed_tokens_per_layer(ids) * (width ** 0.5)
        project = self.per_layer_model_projection(h) * (self.config.hidden_size ** -0.5)
        normalized = self.per_layer_projection_norm(mx.unflatten(project, -1, (-1, width)))
        return h, (normalized + mx.unflatten(extra, -1, (-1, width))) * (2.0 ** -0.5)

    def _sequence(self, ids: mx.array, readout: Readout) -> _Sequence:
        index = None
        if readout.prefill and ids.size >= 128:
            # Both input tables and the auxiliary projection are position-independent.
            unique, inverse = mx.unique(ids, size=ids.size, return_inverse=True)
            index = inverse.reshape(-1)
            # Submit the padded IDs with the count so the two mapped tables
            # don't need another GPU round trip to find the rows to read.
            last = mx.max(index)
            mx.eval(unique, index, last)
            size = last.item() + 1
            h, inputs = self.inputs(unique[None, :size])
            h = mx.take(h, index, axis=1)
        else:
            h, inputs = self.inputs(ids)
        return _Sequence(readout, h, inputs, index)

    def hidden_states(self, batch: list[tuple[mx.array, Readout]], *, pipeline: bool):
        """Run one document or independent probes of it, binding each layer once."""
        ids, first = batch[0]
        tiled = first.prefill and ids.size > TILE_PREFILL_ABOVE
        # Shared-KV blocks in High have double-width FFNs. Keep their tighter
        # budget, and let long documents overlap work within each tiled FFN.
        ahead = (pipeline and first.prefill and not tiled and not self.layers[-2].double_wide
                 and mx.default_device() == mx.gpu)
        previous = mx.set_memory_limit(300 * 1024**2) if ahead else None
        try:
            return self._blocks(batch, tiled, ahead)
        finally:
            if previous is not None:
                mx.set_memory_limit(previous)

    def _blocks(self, batch: list[tuple[mx.array, Readout]], tiled: bool, ahead: bool):
        sequences = [self._sequence(ids, readout) for ids, readout in batch]
        first = sequences[0].readout
        tile_wide = first.prefill and first.layout.doc_len > 2560
        pending = None
        for i, layer in enumerate(self.layers[:-1]):
            with layer.pages:
                for j, seq in enumerate(sequences):
                    kv = seq.shared.get(self.previous_kvs[i])
                    attention, states = layer.self_attn(layer.input_layernorm(seq.h), seq.readout, kv)
                    sequences[j] = replace(seq, h=seq.h + layer.post_attention_layernorm(attention))
                    if i in self.previous_kvs[i + 1:len(self.layers)]:
                        seq.shared[i] = states
                # Materialize the short sliding tail now; a lazy slice holds both full KV tensors.
                if tiled and layer.self_attn.is_sliding and layer.self_attn.has_kv:
                    mx.async_eval(first.document.layers[i])
                layer.finish(sequences, i, tiled or (tile_wide and layer.double_wide))
            if ahead:
                # Keep one layer queued across the fence instead of draining the GPU.
                mx.async_eval(sequences[0].h)
                if pending is not None:
                    mx.eval(pending)
                pending = sequences[0].h
            elif first.document is not None and not tiled:
                # Bound queued weight views. Long prefills are already flushed per tile.
                submit = mx.eval if first.prefill and (i + 1) % 2 == 0 else mx.async_eval
                submit([seq.h for seq in sequences])
        return [(seq.h, seq.shared.get(self.previous_kvs[len(self.layers) - 1])) for seq in sequences]
