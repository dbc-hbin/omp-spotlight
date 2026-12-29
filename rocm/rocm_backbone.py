"""PyTorch/ROCm port of sunbeam_layers.py and sunbeam_mlx.py for Medium.

Adapted from Alexander Nicholson's Sunbeam 1 Tiny, CC BY-NC-SA 4.0:
https://huggingface.co/alexandernicholson/sunbeam-1-tiny/blob/a6d6fd088b6dd351fcf74deec42318e86d4e2c72/inference.py
https://creativecommons.org/licenses/by-nc-sa/4.0/
Gemma 4 reference: https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/models/gemma4_text.py
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Final

import torch
import torch.nn.functional as F
from hip_ops import gelu_mul_, rotate_norm, sliding_blocks_, softmax_
from packed import load
from torch import Tensor

_EXIT: Final = 14
_WINDOW: Final = 512
_GLOBAL: Final = (4, 9, 14)
_KV = tuple[Tensor, Tensor | None]
_Weights = dict[str, Tensor]
_Rotation = tuple[Tensor, Tensor]


def _load(folder: Path) -> tuple[_Weights, list[_Weights]]:
    """Only the first 15 original layers are part of Medium."""
    cfg = json.loads((folder / 'sunbeam_config.json').read_text(encoding='utf-8'))
    expected = {'model_type': 'gemma4_text', 'hidden_size': 1536, 'num_attention_heads': 8,
                'num_key_value_heads': 1, 'num_global_key_value_heads': 1, 'head_dim': 256,
                'global_head_dim': 512, 'global_partial_rotary_factor': 0.25,
                'sliding_window': _WINDOW, 'qk_scale_factor': 1.0, 'rms_norm_eps': 1e-6,
                'rope_theta': 10000, 'rope_theta_global': 1000000, 'hidden_size_per_layer_input': 256,
                'prefix_lm': True, 'content_only_query': True, 'attention_k_eq_v': False}
    for key, value in expected.items():
        if cfg[key] != value:
            raise ValueError('Unsupported Sunbeam setting', key, cfg[key])
    for i in range(_EXIT + 1):
        kind = 'full_attention' if i in _GLOBAL else 'sliding_attention'
        if cfg['layer_types'][i] != kind or cfg['kv_sharing_modes'][i] == 'reuse':
            raise ValueError('Unsupported Sunbeam attention layer', i)
    return load(folder)


def _norm(x: Tensor, weight: Tensor | None = None) -> Tensor:
    return F.rms_norm(x, (x.size(-1),), weight, eps=1e-6)


def _rotation(positions: Tensor, global_layer: bool) -> _Rotation:
    """Global RoPE rotates 64 pairs, but exponents still divide by 512."""
    dim, pairs, theta = (512, 64, 1e6) if global_layer else (256, 128, 1e4)
    powers = torch.arange(pairs, dtype=torch.float32, device='cuda') * (2 / dim)
    angles = positions[:, None, None] / (theta ** powers)
    return angles.cos(), angles.sin()


def _attend(q: Tensor, kv: tuple[Tensor, Tensor], sliding: bool) -> Tensor:
    """Single KV head: flatten heads into GEMM rows, never replicate document KV.

    Global prefill is bidirectional. Cached queries and all sliding layers use
    bottom-right causal alignment. Unit QK scale is checked at checkpoint load.
    """
    k, v = kv
    past = len(k) - len(q)
    out = torch.empty_like(q)
    # Most prefill rows have identical 512-wide causal bands. Batch 128-row
    # blocks as overlapping views instead of copying KV or scoring a dense square.
    blocks = (len(q) - 512) // 128 if sliding and not past else 0
    if blocks > 0:
        limit = 512 + blocks * 128
        keys = k.unfold(0, 640, 128)
        vals = v.unfold(0, 640, 128).transpose(1, 2)
        rows = q[512:limit].view(blocks, 1024, -1)
        for j in range(0, blocks, 16):
            span = slice(j, j + 16)
            scores = torch.bmm(rows[span], keys[span])
            sliding_blocks_(scores)
            torch.bmm(scores, vals[span], out=out[512:limit].view_as(rows)[span])
            del scores
        starts = (0, limit) if limit < len(q) else (0,)
    else:
        starts = range(0, len(q), 512)
    for start in starts:
        end = min(start + 512, len(q))
        lo = max(0, past + start + 1 - _WINDOW) if sliding else 0
        hi = past + end if sliding or past else len(k)
        scores = q[start:end].flatten(0, 1) @ k[lo:hi].T
        softmax_(scores.view(end - start, 8, -1), past + start - lo if sliding or past else -1, sliding)
        torch.mm(scores, v[lo:hi], out=out[start:end].flatten(0, 1))
        del scores
    return out.flatten(1)


def _finish(h: Tensor, extra: Tensor, w: _Weights) -> Tensor:
    x = _norm(h, w['pre_feedforward_layernorm'])
    gate = gelu_mul_(F.linear(x, w['mlp.gate_proj']), F.linear(x, w['mlp.up_proj']))
    ff = F.linear(gate, w['mlp.down_proj'])
    del gate
    h = h + _norm(ff, w['post_feedforward_layernorm'])
    gate = F.gelu(F.linear(h, w['per_layer_input_gate']), approximate='tanh')
    h = h + _norm(F.linear(gate * extra, w['per_layer_projection']), w['post_per_layer_input_norm'])
    return h * w['layer_scalar']


class Backbone:
    """Resident HIP weights; document state belongs to the caller, not the model."""

    def __init__(self, folder: Path) -> None:
        self.shared, self.layers = _load(folder)

    def _inputs(self, ids: list[int]) -> tuple[Tensor, Tensor]:
        if len(ids) >= 256:
            unique = dict.fromkeys(ids)
            if len(unique) * 2 < len(ids):
                lookup = {key: i for i, key in enumerate(unique)}
                inverse = torch.tensor([lookup[k] for k in ids], device='cuda')
                h, features = self._embed(torch.tensor(list(unique)))
                return h.index_select(0, inverse), features.index_select(0, inverse)
        return self._embed(torch.tensor(ids))

    def _embed(self, tokens):
        w = self.shared
        h = w['embed_tokens'](tokens) * (1536 ** 0.5)
        extra = w['embed_tokens_per_layer'](tokens) * 16.0
        projected = F.linear(h, w['per_layer_model_projection']) * (1536 ** -0.5)
        normalized = _norm(projected.view(-1, _EXIT, 256), w['per_layer_projection_norm'])
        return h, (normalized + extra.view_as(normalized)) * (2 ** -0.5)

    @torch.inference_mode()
    def prefill(self, ids: list[int]) -> list[_KV]:
        """Cache 511 sliding predecessors, full global KV and the exit K only."""
        cache: list[_KV] = []
        self._run(ids, 0, 0, cache, {}, None)
        return cache

    @torch.inference_mode()
    def query(self, ids: list[int], prefix_len: int, doc_len: int, cache: list[_KV],
              adapters: _Weights, collect: Callable[[Tensor, Tensor], Tensor]) -> list[Tensor]:
        """Extend a read-only document with the prompt and collect question features."""
        return self._run(ids, prefix_len, doc_len, cache, adapters, collect)

    def _run(self, ids: list[int], prefix_len: int, doc_len: int, cache: list[_KV],
             adapters: _Weights, collect: Callable[[Tensor, Tensor], Tensor] | None) -> list[Tensor]:
        h, inputs = self._inputs(ids)
        positions = torch.arange(doc_len, doc_len + len(ids), device='cuda', dtype=torch.float32)
        rotations = (_rotation(positions, False), _rotation(positions, True))
        features: list[Tensor] = []
        for i, layer in enumerate(self.layers):
            w = layer.weights()
            global_layer = i in _GLOBAL
            rotation = rotations[int(global_layer)]
            x = _norm(h, w['input_layernorm'])

            def project(source: Tensor, name: str) -> Tensor:
                base = F.linear(source, w[f'self_attn.{name}_proj'])
                key = f'{i}.{name}'
                if key + '.a' in adapters:
                    delta = source.float() @ adapters[key + '.a'] @ adapters[key + '.b']
                    base = (base + delta).to(base.dtype)
                return base

            k = rotate_norm(project(x, 'k')[:, None], w['self_attn.k_norm'], *rotation)[:, 0]
            if collect is not None:
                k = torch.cat((cache[i][0][0, 0], k))
            elif i == _EXIT:
                cache.append((k[None, None], None))
                break
            start = prefix_len if i == _EXIT else 0
            q = project(x[start:], 'q').view(len(x) - start, 8, -1)
            q = rotate_norm(q, w['self_attn.q_norm'], rotation[0][start:], rotation[1][start:])
            if global_layer and collect is not None:
                features.append(collect(q[prefix_len - start:].transpose(0, 1)[None], k[None, None]))
                if i == _EXIT:
                    break
            v = _norm(project(x, 'v'))
            if collect is not None:
                previous = cache[i][1]
                if previous is None:
                    raise ValueError('Missing document values', i)
                v = torch.cat((previous[0, 0], v))
            elif global_layer:
                cache.append((k[None, None], v[None, None]))
            else:
                # Clone the suffix so the cache does not retain full document storage.
                cache.append((k[None, None, 1 - _WINDOW:].clone(), v[None, None, 1 - _WINDOW:].clone()))
            attention = _attend(q, (k, v), not global_layer)
            h = h + _norm(F.linear(attention, w['self_attn.o_proj']), w['post_attention_layernorm'])
            del q, x, attention
            if len(h) <= 3072:
                h = _finish(h, inputs[:, i], w)
            else:
                # Only attention spans rows. Bound the two wide MLP projections
                # and reuse the residual destination for large prefills.
                for start in range(0, len(h), 2048):
                    span = slice(start, start + 2048)
                    h[span] = _finish(h[span], inputs[span, i], w)
            del w
        return features
