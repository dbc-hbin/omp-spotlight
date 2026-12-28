"""Exact ASCII-piece and UTF-8 line BPE for the pinned Sunbeam tables."""

from bisect import bisect_right
from itertools import accumulate

import mlx.core as mx

from sunbeam_readout import LineLayout


_THREADS = 32
_PIECE_BYTES = 128
_LINE_BYTES = 1024

_HEADER = """
// Same categories as _ASCII_PIECES. Non-ASCII guards bound scans without consuming NUL.
inline uint kind(uchar c) {
    if (c >= 128) return 0;
    if (c == ' ') return 1;
    if (c >= '0' && c <= '9') return 2;
    return (c | 32) >= 'a' && (c | 32) <= 'z' ? 3 : 4;
}

// The packed mmap is 4-byte aligned. Read its 64-bit CSR entries as
// little-endian halves, comparing the right token before loading the rule.
inline ulong rule(uint left, uint right, const device uint *starts, const device uint *rows) {
    uint lo = starts[left], hi = starts[left + 1];
    while (lo < hi) {
        uint mid = (lo + hi) / 2;
        uint high = rows[2 * mid + 1];
        if ((high >> 5) == right) return (ulong(high & 31) << 32) | rows[2 * mid];
        if ((high >> 5) < right) lo = mid + 1;
        else hi = mid;
    }
    return 1ul << 37;
}
"""

_SOURCE = """
uint i = thread_position_in_grid.x + 1;
uint k = kind(src[i]);
if (k == 0) { dst[i] = 1 << 18; return; }  // Line boundary, outside the vocabulary.
if (k == 2) { dst[i] = chars[src[i]]; return; }
if (kind(src[i - 1]) == k) return;  // Only the first byte owns a run.

// In this vocabulary 2..31 spaces have consecutive IDs 138..167.
// A trailing single space joins the next letter/punctuation run if present.
if (k == 1) {
    uint end = i + 1;
    while (src[end] == ' ') ++end;
    while (end - i >= 31) { dst[i] = 167; i += 31; }
    if (end - i >= 2) dst[i] = 136 + end - i;
    else if (end - i == 1 && kind(src[end]) <= 2) dst[i] = chars[32];
    return;
}
uint j = i;
while (src[j - 1] == ' ') --j;
uint begin = i - uint((i - j) % 31 == 1);
uint end = i + 1;
while (kind(src[end]) == k && end - begin <= CAP) ++end;
uint n = end - begin;
if (n > CAP) { dst[begin] = (1 << 18) + 1; return; }  // Retry this line on CPU.

// Runs occupy disjoint source bytes and only shrink during merging. Use
// their relative starts, reserving one slot for a preceding space and
// enough trailing space for a full run starting in the last lane.
uint slot = thread_index_in_threadgroup + 1 - (i - begin);
threadgroup uint local_ids[THREADS + CAP];
threadgroup ulong local_rules[THREADS + CAP];
threadgroup uint* ids = local_ids + slot;
threadgroup ulong* rules = local_rules + slot;
for (uint a = 0; a < n; ++a) ids[a] = chars[src[begin + a]];
for (uint a = 0; a + 1 < n; ++a) rules[a] = rule(ids[a], ids[a + 1], starts, rows);
while (n > 1) {
    ulong best = 1ul << 37;
    uint x = 0;
    for (uint a = 0; a + 1 < n; ++a) {
        if (rules[a] < best) { best = rules[a]; x = a; }  // Leftmost tie.
    }
    if (best == (1ul << 37)) break;
    ids[x] = uint(best) & 0x3ffff;
    --n;
    for (uint a = x + 1; a < n; ++a) {
        ids[a] = ids[a + 1];
        if (a + 1 < n) rules[a] = rules[a + 1];
    }
    if (x) rules[x - 1] = rule(ids[x - 1], ids[x], starts, rows);
    if (x + 1 < n) rules[x] = rule(ids[x], ids[x + 1], starts, rows);
}
for (uint a = 0; a < n; ++a) dst[begin + a] = ids[a];
"""


_UTF8_HEADER = _HEADER + """
// Python encoded a valid UTF-8 line. Keep a known scalar at its leading
// byte only. Unknown scalars need one fallback token for *each* byte.
inline uint symbol(const device uchar* text, uint i, const device uint* chars) {
    uint start = i;
    while ((text[start] & 192) == 128) --start;
    uint ch = text[start];
    if (ch >= 192) {
        uint len = ch < 224 ? 2 : ch < 240 ? 3 : 4;
        ch &= 127u >> len;
        for (uint j = 1; j < len; ++j) ch = (ch << 6) | (text[start + j] & 63);
    }
    uint token = chars[ch];
    return token ? (start == i ? token : 0) : 238u + text[i];
}
"""

_UTF8_SOURCE = """
// One SIMD group per line. Keep merges at their left byte so the same
// sparse compaction used by ASCII preserves token order and empty lines.
uint line = threadgroup_position_in_grid.x, lane = thread_index_in_simdgroup;
uint start = offsets[line], n = offsets[line + 1] - start - 1;
const device uchar* text = src + start;
threadgroup uint ids[CAP], priorities[CAP], merged[CAP];
threadgroup ushort before[CAP], after[CAP];
if (lane == 0) dst[start + n] = 1u << 18;
for (uint i = lane; i < n; i += 32) ids[i] = symbol(text, i, chars);
simdgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = lane; i < n; i += 32) {
    priorities[i] = UINT_MAX;
    if (!ids[i]) continue;
    uint j = i + 1;
    while (j < n && !ids[j]) ++j;
    after[i] = j;
    if (i == 0) before[i] = n;
    if (j < n) {
        before[j] = i;
        ulong pair = rule(ids[i], ids[j], starts, rows);
        // 19 priority bits and 10 byte-position bits select the leftmost tie.
        priorities[i] = (uint(pair >> 18) << 10) | i;
        merged[i] = uint(pair) & 0x3ffff;
    }
}
simdgroup_barrier(mem_flags::mem_threadgroup);
for (uint step = 1; step < n; ++step) {
    uint best = UINT_MAX;
    for (uint i = lane; i < n; i += 32) best = min(best, priorities[i]);
    best = simd_min(best);
    if (best >= (1u << 29)) break;
    uint i = best & 1023, j = after[i], p = before[i], k = after[j];
    uint token = merged[i];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        ids[i] = token;
        ids[j] = 0;
        priorities[i] = priorities[j] = UINT_MAX;
        after[i] = k;
        if (k < n) before[k] = i;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    // Only the two pairs bordering the merged symbol can change.
    if ((lane == 0 && k < n) || (lane == 1 && p < n)) {
        uint left = lane == 0 ? i : p;
        uint right = lane == 0 ? k : i;
        ulong pair = rule(ids[left], ids[right], starts, rows);
        priorities[left] = (uint(pair >> 18) << 10) | left;
        merged[left] = uint(pair) & 0x3ffff;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}
for (uint i = lane; i < n; i += 32) dst[start + i] = ids[i];
"""


def packed_windows(ids: mx.array, layout: LineLayout, limit: int):
    """Split only at line boundaries, keeping token IDs on device and BOS in every window."""
    if layout.doc_len <= limit + 1:
        yield layout.ends.size, (ids, layout)
        return
    boundaries = memoryview(layout.ends)
    start = offset = 0
    while start < len(boundaries):
        end = bisect_right(boundaries, offset + limit, lo=start)
        # GPU lines are at most 4096 ASCII bytes or 1024 UTF-8 bytes, below the window limit.
        assert end > start
        stop = boundaries[end - 1]
        chunk = ids[:, :stop + 1] if not start else mx.concatenate([ids[:, :1], ids[:, offset + 1:stop + 1]], axis=1)
        ends = layout.ends[start:end] - offset if start else layout.ends[:end]
        yield end, (chunk, LineLayout(stop - offset + 1, layout.counts[start:end], ends))
        start, offset = end, stop


class MetalBPE:
    def __init__(self, chars, starts, rows):
        self._chars = chars
        ids = [chars[i] or 238 + i for i in range(128)]
        self.tables = [mx.array(ids, mx.uint32), mx.from_dlpack(starts, copy=False),
                       mx.from_dlpack(rows.cast("B").cast("I"), copy=False)]
        self.kernel = mx.fast.metal_kernel(
            name="sunbeam_bpe", input_names=["src", "chars", "starts", "rows"],
            output_names=["dst"], header=_HEADER, source=_SOURCE,
        )
        self.utf8 = mx.fast.metal_kernel(
            name="sunbeam_utf8_bpe", input_names=["src", "offsets", "chars", "starts", "rows"],
            output_names=["dst"], header=_UTF8_HEADER, source=_UTF8_SOURCE,
        )

    def encode(self, lines: list[str]) -> mx.array:
        # Rows are prevalidated ASCII. Latin-1 keeps the guard and every input byte one-to-one.
        batch = ("\x80" + "\x80".join(lines) + "\x80").encode("latin-1")
        src = mx.array(memoryview(batch))
        out, = self.kernel(
            inputs=[src, *self.tables], template=[("THREADS", _THREADS), ("CAP", _PIECE_BYTES)],
            grid=(len(batch) - 1, 1, 1), threadgroup=(_THREADS, 1, 1),
            output_shapes=[(len(batch),)], output_dtypes=[mx.uint32], init_value=0,
        )
        return out

    def encode_utf8(self, lines: list[bytes] | list[str]) -> mx.array | None:
        """Accept encoded UTF-8 or validated ASCII; both have byte-sized offsets."""
        if max(map(len, lines)) > _LINE_BYTES:
            return None
        offsets = list(accumulate((len(line) + 1 for line in lines), initial=1))
        if isinstance(lines[0], str):
            batch = ("\0" + "\0".join(lines) + "\0").encode("ascii")
        else:
            batch = b"\0" + b"\0".join(lines) + b"\0"
        src = mx.array(memoryview(batch))
        return self.utf8(
            inputs=[src, mx.array(offsets, dtype=mx.uint32), mx.from_dlpack(self._chars, copy=False),
                    self.tables[1], self.tables[2]],
            template=[("CAP", _LINE_BYTES)], grid=(_THREADS * len(lines), 1, 1),
            threadgroup=(_THREADS, 1, 1), output_shapes=[src.shape], output_dtypes=[mx.uint32], init_value=0,
        )[0]

    @staticmethod
    def compact(out: mx.array, lines: list[str] | list[bytes], bos: int) -> tuple[mx.array, LineLayout] | None:
        """Keep token IDs and empty-line boundaries on device."""
        delimiter = 1 << 18
        valid = (out > 0) & (out < delimiter)
        # Offset zero is reserved for BOS. At each repeated offset only the
        # first byte has a token; empty bytes and delimiters contribute zero.
        offsets = mx.cumsum(valid.astype(mx.int32))
        ids = mx.zeros(out.shape, dtype=mx.int32).at[offsets].maximum(mx.where(valid, out, 0).astype(mx.int32))
        ids = ids.at[0].add(bos)
        ends = offsets[mx.cumsum(mx.array(list(map(len, lines))) + 1)]
        counts = mx.diff(ends, prepend=mx.array([0])).astype(mx.float32)
        overflow = mx.max(out) > delimiter
        mx.eval(ids, ends, counts, overflow)
        n = memoryview(ends)[-1]
        if overflow.item():
            return None
        return ids[None, :n + 1], LineLayout(n + 1, counts, ends)

    @staticmethod
    def rows(out: mx.array) -> tuple[list[list[int]], list[int]]:
        # Zero is <pad>, excluded along with all other special tokens on CPU.
        rows = []
        overflow = []
        row = []
        for token in memoryview(out):
            if token == 1 << 18:
                if (1 << 18) + 1 in row:
                    overflow.append(len(rows))
                rows.append(row)
                row = []
            elif token:
                row.append(token)
        return rows, overflow
