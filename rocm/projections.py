"""Attention and packed linear projections for gfx1201. BF16 storage, FP32 reductions."""

import json

import numpy as np

import wmma
from device import I


class Block:
    def __init__(self, g, chunks):
        layout = {}
        parts = []
        size = 0
        for name, arr in chunks.items():
            layout[name] = size
            parts.append(arr)
            size += len(arr)
        self.size = size
        self.data = g.pinned(np.frombuffer(b"".join(parts), np.uint8))
        self.offsets = layout

    def bind(self, g, buffer):
        g.send(buffer, self.data, self.size)
        return {k: buffer + v for k, v in self.offsets.items()}


def read_pack(g, root):
    from safetensors import safe_open

    path = root / "model.safetensors"
    layers = [{} for _ in range(16)]
    with safe_open(str(path), framework="numpy") as s, path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        hdr = json.loads(f.read(size))
        names = s.keys()
        for key in names:
            name = key
            i = 15
            if key.startswith("layers."):
                _, idx, name = key.split(".", 2)
                i = int(idx)
            a, b = hdr[key]["data_offsets"]
            f.seek(size + 8 + a)
            layers[i][name.removesuffix(".weight")] = f.read(b - a)
    wmma.repack(layers, hdr)
    return [Block(g, layer) for layer in layers]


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
