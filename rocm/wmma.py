"""Launch a packed G32 projection on gfx1201 without a dense weight buffer."""

from ctypes import c_int
from typing import Protocol

import numpy as np


class _GPU(Protocol):
    def launch(self, name: str, blocks: int, threads: int, /, *args: int | c_int) -> None: ...


def repack(layers, hdr) -> None:
    """Permute the existing three byte strings per projection, without enlarging any."""
    for i, chunks in enumerate(layers):
        prefix = f"layers.{i}." if i != len(layers) - 1 else ""
        for key in chunks:
            if not key.endswith(".scales"):
                continue
            name = key.removesuffix(".scales")
            bias = name + ".biases"
            n, groups = hdr[prefix + key]["shape"]
            if n < 1 or n % 256 or groups < 1 or groups % 8:
                raise ValueError(name, n, groups)

            # [16-channel panel, group, WMMA halfwave, channel, K step].
            # A short-query wave reads both K steps in a single uint2 per lane.
            words = np.frombuffer(chunks[name], "<u4").reshape(n // 16, 16, groups, 2, 2)
            chunks[name] = words.transpose(0, 2, 4, 1, 3).tobytes()
            # Each original parameter buffer now holds both BF16s for half the
            # channels. Since N is a multiple of 256, no tile straddles the split.
            pairs = np.empty((n // 16, groups, 16, 2), dtype="<u2")
            for j, param in enumerate((key, bias)):
                values = np.frombuffer(chunks[param], "<u2").reshape(n // 16, 16, groups)
                pairs[..., j] = values.swapaxes(1, 2)
            chunks[key] = pairs[: n // 32].tobytes()
            chunks[bias] = pairs[n // 32 :].tobytes()


def linear(
    gpu: _GPU,
    x: int,
    codes: int,
    scales: int,
    biases: int,
    out: int,
    m: int,
    n: int,
    k: int,
) -> None:
    if m < 1 or n < 1 or k < 1 or n % 256 or k % 256:
        raise ValueError(m, n, k)
    row_tiles = (m + 127) // 128
    wide = (row_tiles // 2) * (n // 128)
    if m <= 64:
        name, blocks, threads = "layout_small", ((m + 31) // 32) * (n // 16), 32
    elif row_tiles % 2 or wide < 48:
        name, blocks, threads = "layout_medium", row_tiles * (n // 64), 256
    else:
        name, blocks, threads = "layout_wide", wide, 512
    gpu.launch(name, blocks, threads, x, codes, scales, biases, out, c_int(m), c_int(n), c_int(k))
