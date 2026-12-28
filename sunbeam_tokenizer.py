"""Encode Sunbeam 1 Tiny text without loading the full tokenizer into the worker heap."""

import hashlib
import json
import mmap
import os
import re
import tempfile
from array import array
from bisect import bisect_left
from functools import lru_cache
from heapq import heappop, heappush
from itertools import accumulate
from pathlib import Path


_SOURCE = "ab26b2add729e6f645bd869f228f14190a06615538f3be6f7786f33d13d78ad2"
_PACKED = "930c4d023336c1e7228afe82f5bf3e6b888a0aa0f7eaf0284ff02de6a32e59c4"
_VOCAB = 1 << 18
_SCALARS = 0x110000
_MAX_GPU_SEGMENTS = 8192  # Includes the prefix and question when dispatched together.
_NO_MERGE = (1 << 19, 0)  # Higher than every packed 19-bit priority.

# In the pinned merges ASCII digits stand alone, and letters never join
# punctuation. Space runs merge left-to-right up to 31 before a single
# space can join the following piece. The sole crossing rule is ">▁</".
_ASCII_PIECES = re.compile(r" {2,31}| ?[a-zA-Z]+|[0-9]| ?[^ a-zA-Z0-9]+| ").findall


class TokenizerMismatch(ValueError):
    """The published source or its local compact representation failed validation."""


def _source(path: Path) -> mmap.mmap:
    with path.open("rb") as f:
        data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    if hashlib.sha256(data).hexdigest() != _SOURCE:
        data.close()
        raise TokenizerMismatch("CompactTokenizer requires the released Sunbeam 1 Tiny tokenizer.json")
    return data


def _pack(source: mmap.mmap, path: Path) -> None:
    spec = json.loads(source[:])
    vocab = spec["model"]["vocab"]
    specials = {x["content"]: x["id"] for x in spec["added_tokens"]}
    chars = array("I", [0]) * _SCALARS
    for text, token in vocab.items():
        if len(text) == 1:
            chars[ord(text)] = token
    # The only normalizer replaces ASCII spaces, before splitting on ASCII spaces.
    chars[32] = chars[ord("▁")]

    # CSR by left token, sorted by right token. Each record stores 18 bits of
    # right id, 19 bits of priority and 18 bits of result id, in that order.
    starts = array("I", [0]) * (_VOCAB + 1)
    rows = []
    for rank, (left, right) in enumerate(spec["model"]["merges"]):
        starts[vocab[left] + 1] += 1
        rows.append((vocab[left], (vocab[right] << 37) | (rank << 18) | vocab[left + right]))

    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        dest = Path(tmp) / path.name
        with dest.open("wb") as f:
            os.fchmod(f.fileno(), 0o600)
            f.write(json.dumps(specials).encode() + b"\n")
            chars.tofile(f)
            array("I", accumulate(starts)).tofile(f)
            array("Q", (item for _, item in sorted(rows))).tofile(f)
        dest.replace(path)


def document_key(items: list[str]) -> bytes:
    """Preserve item boundaries even when strings contain embedded newlines."""
    h = hashlib.blake2b(digest_size=32)
    for item in items:
        data = item.encode()
        h.update(len(data).to_bytes(8, "little"))
        h.update(data)
    return h.digest()


def token_windows(rows: list[list[int]], limit: int):
    """Keep complete lines together and cap an oversized line at one window."""
    start = 0
    while start < len(rows):
        end, size = start, 0
        while end < len(rows) and size + min(len(rows[end]), limit) <= limit:
            size += min(len(rows[end]), limit)
            end += 1
        yield end, size, [row[:limit] for row in rows[start:end]]
        start = end


class CompactTokenizer:
    """The pinned tokenizer's BPE, without BOS/EOS insertion or document caching."""

    def __init__(self, folder: Path):
        self._path = folder / "tokenizer.json"
        root = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "omp-local-spotlight"
        path = root / f"sunbeam-bpe-{_PACKED}.bin"
        with _source(self._path) as source:
            if not path.exists():
                root.mkdir(mode=0o700, parents=True, exist_ok=True)
                _pack(source, path)
        with path.open("rb") as f:
            data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        if hashlib.sha256(data).hexdigest() != _PACKED:
            data.close()
            raise TokenizerMismatch(f"Invalid Sunbeam tokenizer cache: {path}")
        self._specials = json.loads(data.readline())
        names = sorted(self._specials, key=len, reverse=True)
        self._special = re.compile("(" + "|".join(map(re.escape, names)) + ")")
        self._metal = None
        tables = memoryview(data)[data.tell():]
        end = (_SCALARS + _VOCAB + 1) * 4
        self._chars = tables[:_SCALARS * 4].cast("I")
        self._starts = tables[_SCALARS * 4:end].cast("I")
        self._rows = tables[end:].cast("Q")

    def _pair(self, left: int, right: int) -> tuple[int, int] | None:
        end = self._starts[left + 1]
        i = bisect_left(self._rows, right << 37, self._starts[left], end)
        if i < end and (row := self._rows[i]) >> 37 == right:
            return (row >> 18) & ((1 << 19) - 1), row & (_VOCAB - 1)
        return None

    def _bpe(self, text, pair):
        chars = self._chars
        ids = []
        for char in text:
            token = chars[ord(char)]
            if token:
                ids.append(token)
            else:
                ids.extend(238 + byte for byte in char.encode())
        n = len(ids)
        if n <= 1:
            return ids
        if n <= 31:
            # For short pieces, scan adjacent rules instead of maintaining
            # a heap and linked list. Equal ranks still merge leftmost first.
            rules = [rule or _NO_MERGE for rule in map(pair, ids, ids[1:])]
            while rules:
                best = min(rules)
                if best is _NO_MERGE:
                    break
                i = rules.index(best)
                ids[i] = merged = best[1]
                del ids[i + 1], rules[i]
                if i:
                    rules[i - 1] = pair(ids[i - 1], merged) or _NO_MERGE
                if i < len(rules):
                    rules[i] = pair(merged, ids[i + 1]) or _NO_MERGE
            return ids

        prev = list(range(-1, n - 1))
        nxt = list(range(1, n + 1))
        heap = []

        def offer(i):
            a, b = ids[i], ids[nxt[i]]
            rule = pair(a, b)
            if rule is not None:
                heappush(heap, (rule[0], i, a, b, rule[1]))

        for i in range(n - 1):
            offer(i)
        while heap:
            _, i, a, b, merged = heappop(heap)
            j = nxt[i]
            # A better-ranked merge may have consumed either neighbor.
            if ids[i] != a or j == n or ids[j] != b:
                continue
            ids[i], ids[j] = merged, 0
            nxt[i] = nxt[j]
            if nxt[i] != n:
                prev[nxt[i]] = i
                offer(i)
            if prev[i] != -1:
                offer(prev[i])
        return [token for token in ids if token]

    def encode(self, text: str) -> list[int]:
        return self.encode_batch([text])[0]

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return self._encode(texts, None)

    def encode_request(self, texts: list[str], bos: int, prefix: str, question: str | None):
        """Separate BPE segments share one dispatch, never the document's attention or line counts."""
        if (question is None or len(texts) + 2 > _MAX_GPU_SEGMENTS
                or len(question) > 2048 or len(question.encode()) > 2048):
            return self._encode(texts, bos), None
        import mlx.core as mx
        from sunbeam_readout import LineLayout

        encoded = self._encode(texts + [prefix, question], bos)
        if isinstance(encoded, list):
            return encoded[:-2], mx.array([encoded[-2] + encoded[-1][-2048:]])
        ids, layout = encoded
        # Compaction has already evaluated the ends. Only read the document boundary.
        n = memoryview(layout.ends)[-3] + 1
        doc = LineLayout(n, layout.counts[:-2], layout.ends[:-2])
        return (ids[:, :n], doc), ids[:, n:]

    def _encode(self, texts: list[str], bos: int | None):
        # Amortize dispatch across a document, never a query. Bound both the
        # upload and the sparse (one uint per byte) output before allocating.
        if not 1 < len(texts) <= _MAX_GPU_SEGMENTS or not 1024 <= (size := sum(map(len, texts))) <= 262144:
            return self._encode_cpu(texts)
        # Small batches pay off only with device compaction. Repeated lines
        # benefit more from the CPU's batch-local piece cache.
        if size < 4096 and (bos is None or len(set(texts)) < 16):
            return self._encode_cpu(texts)
        try:
            import mlx.core as mx
        except ImportError:
            return self._encode_cpu(texts)
        if mx.default_device() != mx.gpu or not mx.metal.is_available():
            return self._encode_cpu(texts)

        # Only ASCII rows can use the byte-delimited piece kernel.
        skip = {
            i for i, text in enumerate(texts)
            if len(text) > 4096 or not text.isascii()
            or "> </" in text or self._special.search(text)
        }
        # Whole-line BPE can keep a mixed document on device, including
        # merges that cross ASCII piece boundaries. It cannot split specials.
        whole = bool(skip) and not any(self._special.search(texts[i]) for i in skip)
        enough_ascii = not skip or size - sum(len(texts[i]) for i in skip) >= 4096
        if not whole and not enough_ascii:
            return self._encode_cpu(texts)
        if self._metal is None:
            from sunbeam_tokenizer_metal import MetalBPE

            self._metal = MetalBPE(self._chars, self._starts, self._rows)
        out = None
        if whole:
            lines = [text.encode() for text in texts]
            if sum(map(len, lines)) <= 262144:
                out = self._metal.encode_utf8(lines)
                if out is not None:
                    skip.clear()
        if out is None:
            if not enough_ascii:
                return self._encode_cpu(texts)
            lines = texts if not skip else ["" if i in skip else x for i, x in enumerate(texts)]
            out = self._metal.encode(lines)
        if bos is not None and not skip:
            packed = self._metal.compact(out, lines, bos)
            # On large batches, whole-line BPE costs less than reading every row back.
            if packed is None and size >= 65536:
                retry = self._metal.encode_utf8(lines)
                if retry is not None:
                    packed = self._metal.compact(retry, lines, bos)
            if packed is not None:
                return packed
        rows, overflow = self._metal.rows(out)
        skip.update(overflow)
        if skip:
            indices = sorted(skip)
            repaired = self._encode_cpu([texts[i] for i in indices])
            for i, ids in zip(indices, repaired, strict=True):
                rows[i] = ids
        return rows

    def _encode_cpu(self, texts: list[str]) -> list[list[int]]:
        # Both caches die with this batch. Only short ASCII pieces are keys.
        pair = lru_cache(1024)(self._pair)

        @lru_cache(1024)
        def piece_ids(piece):
            return self._bpe(piece, pair)

        fallback = None
        result = []
        for text in texts:
            if len(text) > 65536:
                # Bound Python heap entries on pathological single-line inputs.
                if fallback is None:
                    from tokenizers import Tokenizer

                    with _source(self._path) as source:
                        fallback = Tokenizer.from_buffer(source[:])
                result.append(fallback.encode(text, add_special_tokens=False).ids)
                continue
            ids = []
            for i, part in enumerate(self._special.split(text)):
                if i % 2:
                    ids.append(self._specials[part])
                elif part.isascii() and "> </" not in part:
                    for piece in _ASCII_PIECES(part):
                        ids.extend(piece_ids(piece) if len(piece) <= 31 else self._bpe(piece, pair))
                elif part:
                    ids.extend(self._bpe(part, pair))
            result.append(ids)
        return result
