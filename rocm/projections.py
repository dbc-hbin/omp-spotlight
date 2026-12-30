"""Attention and packed linear projections. BF16 storage, FP32 reductions."""

import json
from pathlib import Path

import numpy as np

import wmma
from device import GPU, I


class Block:
    def __init__(self, g, chunks):
        layout = {}
        parts = []
        size = 0
        for name, arr in chunks.items():
            # A two-byte layer scalar can precede a vectorized G32 plane.
            # Align the in-memory transfer without changing checkpoint offsets.
            padding = -size % 16
            if padding:
                parts.append(bytes(padding))
                size += padding
            layout[name] = size
            parts.append(arr)
            size += len(arr)
        self.size = size
        self.data = g.pinned(np.frombuffer(b"".join(parts), np.uint8))
        self.offsets = layout

    def bind(self, g, buffer):
        g.send(buffer, self.data, self.size)
        return {k: buffer + v for k, v in self.offsets.items()}


def read_pack(g: GPU, root: Path, depth: int) -> list[Block]:
    from safetensors import safe_open

    path = root / "model.safetensors"
    layers = [{} for _ in range(depth + 1)]
    with safe_open(str(path), framework="numpy") as s, path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        hdr = json.loads(f.read(size))
        if hdr["per_layer_model_projection.scales"]["shape"] != [(depth - 1) * 256, 48]:
            raise ValueError(f"Expected a {depth}-layer G32 projection in {path}")
        names = s.keys()
        for key in names:
            name = key
            i = depth
            if key.startswith("layers."):
                _, idx, name = key.split(".", 2)
                i = int(idx)
            a, b = hdr[key]["data_offsets"]
            f.seek(size + 8 + a)
            layers[i][name.removesuffix(".weight")] = f.read(b - a)
    wmma.repack(layers, hdr)
    return [Block(g, layer) for layer in layers]


class Inputs:
    def __init__(self, folder: Path, layer: Block, width: int) -> None:
        self.layer = layer
        self.width = width
        self.tables = [
            np.memmap(folder / (k + ".weight"), mode="r", dtype=np.uint16, shape=(262144, w * 5 // 16))
            for k, w in [("embed_tokens", 1536), ("embed_tokens_per_layer", width)]
        ]

    def __call__(self, g: GPU, ids: list[int]) -> tuple[int, int, int]:
        unique, inv = np.unique(np.asarray(ids, np.int32), return_inverse=True)
        count = len(unique)
        h = g.alloc(len(ids) * 3072)
        extra = g.alloc(count * self.width * 2)
        index = g.upload(inv.astype(np.int32))
        mark = g.offset
        b = self.layer.bind(g, g.alloc(self.layer.size))
        aux = g.alloc(count * 3072)
        for start in range(0, count, 1024):
            base = g.offset
            toks = unique[start : start + 1024]
            n = len(toks)

            def embed(i, width, toks=toks, n=n):
                x = g.upload(self.tables[i][toks])
                result = g.alloc(n * width * 2)
                words = n * width // 8
                g.launch("unpack32", (words + 255) // 256, 256, x, result, I(width // 8), I(words))
                return result

            raw = embed(0, 1536)
            part = aux + start * 3072
            g.launch("scale_input", n * 6, 256, raw, part)
            proj = extra + start * self.width * 2
            project(g, b, "per_layer_model_projection", part, n, self.width, 1536, proj)
            g.launch("prepare_extra", n * (self.width // 256), 256, proj, b["per_layer_projection_norm"],
                     embed(1, self.width), I(n))
            g.offset = base
        g.launch("lookup_input", len(ids) * 6, 256, h, aux, index)
        g.offset = mark
        return h, extra, index


def project(g, w, key, x, m, n, k, out=None):
    y = out or g.alloc(m * n * 2)
    wmma.linear(g, x, w[key], w[key + ".scales"], w[key + ".biases"], y, m, n, k)
    return y


def attend(g, q, k, v, rows, keys, dim, sliding, offset=0):
    out = g.alloc(rows * 8 * dim * 2)
    mark = g.offset
    pad = 512 - (keys - rows) if sliding else 0
    width = 640 if sliding else (keys + 63) // 64 * 64
    stride = ((keys + pad + 127) // 128) * 128 if sliding else width
    vt = g.alloc(dim * stride * 2)
    g.launch("transpose", dim * stride // 1024, 256, v, vt, I(keys), I(stride), I(dim), I(pad))
    chunk = 1024 if sliding else (64 if width > 8000 else 128)
    scores = g.alloc(min(rows, chunk) * 8 * width * 2)
    kernel = "masked_" + str(next(n for n in (4, 8, 16, 24, 32, 40) if width <= n * 256))
    for r in range(0, rows, chunk):
        n = min(chunk, rows - r) * 8
        shift = r - pad if sliding else 0
        step = 128 if sliding else 0
        first = -2 if sliding else (keys - rows + r if offset else -1)
        # Avoid a mostly idle panel for very short queries and narrow products.
        panel = n >= 128 and width >= 128
        tile, threads = (128, 256) if panel else (64, 128)
        blocks = (n + tile - 1) // tile
        g.launch(
            "panel_qk" if panel else "product",
            blocks * ((width + tile - 1) // tile),
            threads,
            q + r * dim * 16,
            k,
            scores,
            I(n), I(width), I(dim), I(dim), I(shift), I(step), I(keys),
            *(() if panel else (I(0),)),
        )
        g.launch(kernel, n, 256, scores, I(width), I(first), I(shift if sliding else keys))
        g.launch(
            "panel_pv" if panel else "product",
            blocks * (dim // tile),
            threads,
            scores,
            vt,
            out + r * dim * 16,
            I(n), I(dim), I(width), I(stride), I(r if sliding else 0), I(step), I(keys),
            *(() if panel else (I(1),)),
        )
    g.offset = mark
    return out
