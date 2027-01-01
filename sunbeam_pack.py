"""Depth-specific MLX affine-4 cache for Sunbeam 1 Tiny's feature-only scorer."""

import fcntl
import hashlib
import json
import math
import mmap
import os
import tempfile
from collections import defaultdict
from functools import cache
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from sunbeam_layers import Projections, TinyBlock, TinyModel


class CheckpointError(ValueError):
    """The checkpoint layout is incompatible with Sunbeam Tiny."""


def _fit_block(weight: mx.array, group: int) -> tuple[mx.array, mx.array, mx.array]:
    """Alternate nearest 4-bit codes with least-squares scale and bias, group by group."""
    values = weight.reshape(-1, group).astype(mx.float32)
    bias = values.min(axis=1, keepdims=True)
    scale = mx.maximum((values.max(axis=1, keepdims=True) - bias) / 15, 1e-9)
    mean = values.mean(axis=1, keepdims=True)
    for _ in range(4):
        codes = mx.clip(mx.round((values - bias) / scale), 0, 15)
        center = codes.mean(axis=1, keepdims=True)
        residual = codes - center
        variance = (residual * residual).sum(axis=1, keepdims=True)
        scale = mx.maximum((residual * values).sum(axis=1, keepdims=True) / mx.maximum(variance, 1), 1e-9)
        bias = mean - scale * center
    codes = mx.clip(mx.round((values - bias) / scale), 0, 15).astype(mx.uint32)
    lanes = codes.reshape(weight.shape[0], -1, 8)
    packed = (lanes << (mx.arange(8, dtype=mx.uint32) * 4)).sum(axis=-1).astype(mx.uint32)
    shape = (weight.shape[0], -1)
    return packed, scale.reshape(shape).astype(weight.dtype), bias.reshape(shape).astype(weight.dtype)


def _fit_linear(weight: mx.array, group: int) -> tuple[mx.array, ...]:
    """Bound temporary FP32 storage during the one-time conversion."""
    if group == 32 and weight.dtype == mx.bfloat16 and mx.default_device() == mx.gpu and mx.metal.is_available():
        from sunbeam_fit_metal import fit32

        return fit32(weight)
    chunks = []
    for start in range(0, weight.shape[0], 256):
        block = _fit_block(weight[start:start + 256], group)
        # Keep one block queued behind the active block, not the entire matrix.
        mx.async_eval(block)
        if chunks:
            mx.eval(chunks[-1])
        chunks.append(block)
    return tuple(mx.concatenate(parts) for parts in zip(*chunks, strict=True))


@cache
def _unpack_rows():
    """Read each selected row's packed codes and BF16 parameters in place."""
    return mx.fast.metal_kernel(
        name="sunbeam_unpack_rows",
        input_names=["packed"],
        output_names=["out"],
        source="""
            uint i = thread_position_in_grid.x;
            uint row = i / WORDS, word = i % WORDS;
            uint base = row * (WORDS + 2 * GROUPS);
            uint param = base + WORDS + word / (WORDS / GROUPS);
            float scale = float(as_type<bfloat16_t>(packed[param]));
            float bias = float(as_type<bfloat16_t>(packed[param + GROUPS]));
            ushort codes = packed[base + word];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                float code = float((codes >> (4 * j)) & 15);
                out[4 * i + j] = bfloat16_t(code * scale + bias);
            }
        """,
    )


def _mapped(path: Path) -> memoryview:
    with path.open("rb") as f:
        return memoryview(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))


class _Rows:
    """One contiguous disk read per selected row, including its BF16 scales and biases."""

    def __init__(self, path: Path, rows: int, width: int, group: int):
        self.group = group
        self.words = width // 4
        self.params = width // group
        self.stride = 2 * (self.words + 2 * self.params)
        self.data = _mapped(path)
        if len(self.data) != rows * self.stride:
            raise CheckpointError(f"Invalid embedding file length: {path}")

    def __call__(self, ids: mx.array) -> mx.array:
        # Copy just the selected rows. Never register the whole embedding table with Metal.
        n = self.stride
        selected = b"".join(self.data[i * n:(i + 1) * n] for i in ids.reshape(-1).tolist())
        packed = mx.array(memoryview(selected).cast("H")).reshape(*ids.shape, n // 2)
        if mx.default_device() == mx.gpu and mx.metal.is_available():
            return _unpack_rows()(
                inputs=[packed], template=[("WORDS", self.words), ("GROUPS", self.params)],
                grid=(ids.size * self.words, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(*ids.shape, self.words * 4)], output_dtypes=[mx.bfloat16],
            )[0]
        q, s, b = mx.split(packed, [self.words, self.words + self.params], axis=-1)
        return mx.dequantize(q.view(mx.uint32), s.view(mx.bfloat16), b.view(mx.bfloat16), self.group, 4)


def _write_rows(f, path, shape, width, group):
    import numpy as np

    with path.open("wb") as out:
        pending = None
        for start in range(0, shape[0], 2048):
            size = min(2048, shape[0] - start)
            rows = np.fromfile(f, np.uint16, size * shape[1]).reshape(size, shape[1])
            parts = mx.quantize(mx.array(rows[:, :width]).view(mx.bfloat16), group, 4)
            packed = mx.concatenate([x.view(mx.uint16) for x in parts], axis=1)
            mx.async_eval(packed)
            if pending is not None:
                np.asarray(pending).tofile(out)
            pending = packed
        if pending is not None:
            np.asarray(pending).tofile(out)


def _convert(model, shards, dest, depth, group, columns):
    import numpy as np
    from safetensors import safe_open

    # The pruned model determines what to keep. Check the entire original layout,
    # including the rest of the terminal layer and layers outside the early exit.
    params = model.parameters()
    needed = {name for name, _ in tree_flatten(params)}
    params["layers"][depth - 1:] = [TinyBlock(model.config, Projections(model.config, i)).parameters()
                                   for i in range(depth - 1, model.config.num_hidden_layers)]
    expected = {name: value.shape for name, value in tree_flatten(params)}
    packed = {}
    for shard in shards:
        # safe_open validates the header and contiguous offsets. Read raw BF16 as
        # uint16: NumPy lacks BF16 and mx.load would load whole embedding tables.
        with safe_open(shard, framework="np") as tensors, shard.open("rb") as f:
            f.seek(8 + int.from_bytes(f.read(8), "little"))
            for key in tensors.offset_keys():
                name = key.removeprefix("model.")
                tensor = tensors.get_slice(key)
                shape = tuple(tensor.get_shape())
                if tensor.get_dtype() != "BF16" or expected.pop(name, None) != shape:
                    raise CheckpointError(f"Unexpected Sunbeam tensor {key}: {tensor.get_dtype()} {shape}")
                if name not in needed:
                    f.seek(2 * math.prod(shape), os.SEEK_CUR)
                    continue
                if name in ("embed_tokens.weight", "embed_tokens_per_layer.weight"):
                    width = shape[1] if name == "embed_tokens.weight" else columns
                    _write_rows(f, dest / name, shape, width, group)
                    continue
                weight = mx.array(np.fromfile(f, np.uint16, math.prod(shape)).reshape(shape)).view(mx.bfloat16)
                if name == "per_layer_model_projection.weight":
                    weight = weight[:columns]
                if weight.ndim == 2:
                    parts = _fit_linear(weight, group)
                    mx.eval(parts)
                    del weight  # Release the BF16 matrix before reading the next one.
                    prefix = name.removesuffix("weight")
                    packed[name], packed[prefix + "scales"], packed[prefix + "biases"] = parts
                else:
                    packed[name] = weight
    if expected:
        raise CheckpointError(f"Missing Sunbeam tensors: {sorted(expected)}")
    mx.save_safetensors(str(dest / "model.safetensors"), packed)


class _LayerPages:
    """Expose one block's packed projections to Metal only while building its graph."""

    def __init__(self, data, spans):
        self.ranges = []
        for dtype, tensors in spans.items():
            start = tensors[0][0]
            start -= start % mmap.PAGESIZE
            views = [(module, field, lo - start, hi - start, shape)
                     for lo, hi, module, field, shape in tensors]
            self.ranges.append((data[start:tensors[-1][1]], dtype, views))

    def bind(self) -> None:
        for data, dtype, views in self.ranges:
            buf = mx.from_dlpack(data, copy=False)
            for module, field, lo, hi, shape in views:
                module[field] = buf[lo:hi].view(dtype).reshape(shape)

    def __enter__(self):
        self.bind()

    def __exit__(self, *exc):
        # Outstanding MLX operations retain their inputs through DLPack.
        for _, _, views in self.ranges:
            for module, field, *_ in views:
                del module[field]


def _packed_spans(data: memoryview, expected: dict):
    """Check only our MLX-written cache layout. Original shards always use safe_open."""
    size = int.from_bytes(data[:8], "little")
    if not 0 < size <= min(1024**2, len(data) - 8):
        raise CheckpointError("Invalid packed header length")
    raw = bytes(data[8:8 + size])
    header = json.loads(raw)
    if not isinstance(header, dict) or header.pop("__metadata__", None) is not None or header.keys() != expected.keys():
        raise CheckpointError("Unexpected packed tensor names or metadata")
    # Rebuild the writer's header from model shapes, allowing only its choice of
    # tensor order. This checks exact types, unique keys, offsets and coverage.
    verified = {"__metadata__": None}
    spans = []
    offset = 8 + size
    try:
        order = sorted(header, key=lambda k: header[k]["data_offsets"][0])
    except (KeyError, IndexError, TypeError) as error:
        raise CheckpointError("Invalid packed offsets") from error
    for name in order:
        target = expected[name]
        dtype = mx.uint32 if target.dtype == mx.uint32 else mx.bfloat16
        end = offset + target.size * dtype.size
        verified[name] = {"dtype": "U32" if dtype == mx.uint32 else "BF16", "shape": target.shape,
                          "data_offsets": [offset - 8 - size, end - 8 - size]}
        spans.append((name, target.shape, dtype, offset, end))
        offset = end
    if offset != len(data) or json.dumps(verified, sort_keys=True, separators=(",", ":")).encode() != raw.rstrip(b" "):
        raise CheckpointError("Invalid packed tensor layout")
    return spans


def _map_blocks(model: TinyModel, path: Path) -> None:
    """Validate the whole checkpoint before running any layer, including deferred tensors."""
    data = _mapped(path)
    modules = dict(model.named_modules())
    expected = tree_flatten(model.parameters(), destination={})
    blocks = defaultdict(lambda: defaultdict(list))
    for name, shape, dtype, offset, end in _packed_spans(data, expected):
        parent, _, field = name.rpartition(".")
        module = modules[parent]
        if isinstance(module, nn.QuantizedLinear):
            index = int(name.split(".")[1]) if name.startswith("layers.") else -1
            blocks[index][dtype].append((offset, end, module, field, shape))
            del module[field]
        else:
            # The tiny normalization vectors and layer scalars stay resident.
            module[field] = mx.array(data[offset:end]).view(dtype).reshape(shape)
    for i, spans in blocks.items():
        pages = _LayerPages(data, spans)
        if i == -1 or i == len(model.layers) - 1:
            # Small input and exit projections have independent lifetimes.
            pages.bind()
        else:
            model.layers[i].pages = pages


def _packed_folder(model: TinyModel, folder: Path, group_size: int, columns: int) -> Path:
    """Use the released Medium pack in place, or cache a conversion of the original shards."""
    depth = len(model.layers)
    shards = sorted(folder.glob("model-*.safetensors"))
    if not shards and (folder / "model.safetensors").is_file():
        if (depth, group_size) != (15, 32):
            raise CheckpointError("The Medium pack requires depth 15 and group size 32")
        return folder
    if not shards:
        raise CheckpointError(f"No Sunbeam model shards in {folder}")
    identity = [str(folder.resolve()), mx.__version__, (folder / "sunbeam_config.json").read_text()]
    for path in shards:
        st = path.stat()
        identity.append((path.name, str(path.resolve()), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
    digest = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    root = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "omp-local-spotlight"
    root.mkdir(parents=True, exist_ok=True)
    cache = root / f"sunbeam-v2-{digest}-L{depth}-fit4-g{group_size}"
    if not cache.exists():
        with cache.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not cache.exists():
                with tempfile.TemporaryDirectory(dir=root) as tmp:
                    _convert(model, shards, Path(tmp), depth, group_size, columns)
                    Path(tmp).rename(cache)
    return cache


def load_packed(model: TinyModel, folder: Path, depth: int, group_size: int) -> None:
    """Load a sliced, uninitialized backbone, preserving its full-depth KV sharing map."""
    if group_size not in (32, 64) or depth != len(model.layers):
        raise CheckpointError("Expected a depth-sliced backbone and affine group size 32 or 64")

    # The terminal global layer supplies only query/key features, never new hidden states.
    last = model.layers[-1]
    for name in last.keys() - {"input_layernorm", "self_attn"}:
        del last[name]
    del last.self_attn.o_proj
    if last.self_attn.has_kv:
        del last.self_attn.v_proj
    columns = (depth - 1) * model.hidden_size_per_layer_input
    cache = _packed_folder(model, folder, group_size, columns)
    model.per_layer_model_projection.weight = model.per_layer_model_projection.weight[:columns]
    model.embed_tokens = _Rows(cache / "embed_tokens.weight", model.vocab_size, model.config.hidden_size, group_size)
    model.embed_tokens_per_layer = _Rows(cache / "embed_tokens_per_layer.weight",
                                         model.config.vocab_size_per_layer_input, columns, group_size)
    nn.quantize(model, group_size=group_size, bits=4)
    _map_blocks(model, cache / "model.safetensors")
