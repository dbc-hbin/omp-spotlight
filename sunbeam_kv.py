"""Bounded, lossless storage for Sunbeam document KV pairs on Metal."""

from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from typing import Final

import mlx.core as mx

from ranking import WINDOW_TOKENS
from sunbeam_readout import Document, Readout

_MAX_DOCUMENTS: Final = 8
_MAX_CACHE_BYTES: Final = 64 * 1024**2


@contextmanager
def scratch_buffers(mib: int) -> Iterator[None]:
    """Recycle transient buffers only within the current document or probe."""
    previous = mx.set_cache_limit(mib * 1024**2) if mib else None
    try:
        yield
    finally:
        if previous is not None:
            mx.set_cache_limit(previous)
            mx.clear_cache()


def probe_batches(
    doc: Document, queries: list[mx.array], heads: int, prefix_len: int,
    adapters: dict[str, mx.array] | None, *, m5_medium: bool,
) -> Iterator[tuple[list[tuple[mx.array, Readout]], int]]:
    """Size query batches, head tiles and Metal buffers against the shared document."""
    n = doc.layout.doc_len
    # A pair's FP32 logits must fit in 32 MiB. M5 Pro can also combine wider FFNs.
    limit = 0
    if len(queries) > 1 and mx.default_device() == mx.gpu and mx.metal.is_nax_available():
        row_bytes = n * heads * mx.float32.size
        max_rows = 320 if mx.device_info()["device_name"] == "Apple M5 Pro" else 64
        limit = min(max_rows, (32 * 1024**2) // row_bytes)
    i = 0
    while i < len(queries):
        lengths = [q.size for q in queries[i:i + 2]]
        count = 2 if len(lengths) == 2 and min(lengths) > 16 and sum(lengths) <= limit else 1
        area = lengths[0] * max(n, lengths[0])
        groups = 4 if area > 4 * 1024**2 else 2 if area > 1024**2 else 1
        if area > 8 * 1024**2:
            groups = 8
        # GEMV and probes beyond five 64-row tiles can queue too many temporaries.
        budget = 1 if lengths[0] <= 16 else 8 if groups > 1 or lengths[0] > 320 else 0
        share_keys = m5_medium and groups > 1 and n <= WINDOW_TOKENS + 1
        batch = [(q, Readout(doc.layout, n + prefix_len, doc, n, head_groups=groups,
                             adapters=adapters, share_keys=share_keys)) for q in queries[i:i + count]]
        yield batch, budget
        del batch
        i += count


class DocumentCache:
    """Per-scorer LRU of complete prefixes; questions and scores are never cached."""

    def __init__(self) -> None:
        self._entries: OrderedDict[bytes, tuple[Document, int]] = OrderedDict()

    def get(self, digest: bytes) -> Document | None:
        entry = self._entries.get(digest)
        if entry is None:
            return None
        self._entries.move_to_end(digest)
        return entry[0]

    def store(self, document: Document) -> None:
        """Charge the actual arrays after packing, including layers that stayed raw."""
        key = document.digest
        if key is None:  # One window of a larger document.
            return
        compact_kv(document.layers)
        size = document.layout.counts.nbytes + document.layout.ends.nbytes
        size += sum(layer.nbytes for layer in document.layers.values())
        if size > _MAX_CACHE_BYTES:
            return
        self._entries[key] = document, size
        while len(self._entries) > _MAX_DOCUMENTS or sum(n for _, n in self._entries.values()) > _MAX_CACHE_BYTES:
            self._entries.popitem(last=False)


@cache
def _pack():
    # One SIMD group packs 256 words into 96 uints plus 16 exception bytes.
    # Four bits hold the exponent minus 115, or 15 for a verbatim exponent.
    return mx.fast.metal_kernel(
        name="sunbeam_compact_kv",
        input_names=["src"],
        output_names=["codes", "failed"],
        source="""
            uint tid = thread_position_in_grid.x, group = tid / 32, lane = tid % 32;
            uint base = group * 100, words[8], exponents[8], count = 0;
            for (uint j = 0; j < 8; ++j) {
                uint word = src[group * 256 + j * 32 + lane];
                uint e = (word >> 7) & 255, code = min(e - 115u, 15u);
                words[j] = (word & 127) | ((word >> 8) & 128) | (code << 8);
                exponents[j] = e;
                count += code == 15;
            }
            uint pos = simd_prefix_exclusive_sum(count);
            if (lane == 31) failed[group] = pos + count > 16;
            device uchar *extra = reinterpret_cast<device uchar*>(codes + base + 96);
            for (uint j = 0; j < 8; ++j) {
                if ((words[j] >> 8) == 15 && pos < 16) extra[pos++] = uchar(exponents[j]);
            }
            // Two 32-bit words hold 2 2/3 codes each. The third holds both remainders.
            for (uint j = 0; j < 2; ++j) {
                uint i = 4 * j;
                codes[base + 32 * j + lane] = words[i] | (words[i+1] << 12) | ((words[i+2] & 255) << 24);
            }
            codes[base + 64 + lane] = (words[2] >> 8) | (words[3] << 4)
                                    | ((words[6] >> 8) << 16) | (words[7] << 20);
        """,
    )


def compact_kv(layers: dict[int, mx.array]) -> None:
    """Replace only full, reusable KV pairs. A single overflowing block keeps its layer raw."""
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return
    pending = {}
    for index, pair in layers.items():
        # Sliding windows are short. The exit layer has a key but no value.
        if pair.ndim != 5 or pair.shape[-2] < 4096 or pair.shape[-1] != 512 or pair.dtype != mx.bfloat16:
            continue
        groups = pair.size // 256
        packed, failed = _pack()(
            inputs=[pair.view(mx.uint16)], grid=(groups * 32, 1, 1), threadgroup=(128, 1, 1),
            output_shapes=[(*pair.shape[:-1], 200), (groups,)], output_dtypes=[mx.uint32, mx.uint8],
        )
        pending[index] = packed, mx.max(failed)
    if pending:
        flags = mx.stack([flag for _, flag in pending.values()]).tolist()
        for (index, (packed, _)), failed in zip(pending.items(), flags, strict=True):
            if not failed:
                layers[index] = packed


@cache
def _unpack_join():
    return mx.fast.metal_kernel(
        name="sunbeam_expand_kv_two",
        input_names=["pair", "keys", "values"],
        output_names=["kout", "vout"],
        source="""
            uint tid = thread_position_in_grid.x, group = tid / 32, lane = tid % 32;
            uint part = thread_position_in_grid.y;
            uint blocks = pair_shape[3] * 2;
            const device uint *codes = pair + part * blocks * 100;
            const device ushort *suffix = part ? values : keys;
            device ushort *out = part ? vout : kout;
            if (group >= blocks) {
                for (uint j = 0; j < 8; ++j)
                    out[group * 256 + j * 32 + lane] = suffix[(group - blocks) * 256 + j * 32 + lane];
                return;
            }
            uint base = group * 100, both = codes[base + 64 + lane], words[8];
            for (uint j = 0; j < 2; ++j) {
                uint word = codes[base + j * 32 + lane], rest = both >> (16 * j);
                words[j*4] = word & 4095;
                words[j*4+1] = (word >> 12) & 4095;
                words[j*4+2] = (word >> 24) | ((rest & 15) << 8);
                words[j*4+3] = (rest >> 4) & 4095;
            }
            uint count = 0;
            for (uint j = 0; j < 8; ++j) count += (words[j] >> 8) == 15;
            uint pos = simd_prefix_exclusive_sum(count);
            const device uchar *extra = reinterpret_cast<const device uchar*>(codes + base + 96);
            for (uint j = 0; j < 8; ++j) {
                uint e = words[j] >> 8;
                e = e == 15 ? uint(extra[pos++]) : e + 115;
                out[group * 256 + j * 32 + lane] = ushort((words[j] & 127) | ((words[j] & 128) << 8) | (e << 7));
            }
        """,
    )


def join_kv(pair: mx.array, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
    """Decode directly into attention's combined input, without a second full prefix."""
    if pair.dtype != mx.uint32:
        return mx.concatenate([pair[0], k], axis=2), mx.concatenate([pair[1], v], axis=2)

    n = pair.shape[3] + k.shape[2]
    keys, values = _unpack_join()(
        inputs=[pair, k.view(mx.uint16), v.view(mx.uint16)], grid=(n * 64, 2, 1), threadgroup=(128, 1, 1),
        output_shapes=[(1, 1, n, 512)] * 2, output_dtypes=[mx.uint16] * 2,
    )
    return keys.view(mx.bfloat16), values.view(mx.bfloat16)
