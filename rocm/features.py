"""Collect Sunbeam Medium line features directly from resident BF16 Q and K."""

from typing import Final

import numpy as np
from numpy.typing import NDArray

from device import GPU, I

_TILE: Final = 32  # Matches native_head._token_stats raw-logit sum grouping.


def collect(g: GPU, q: int, k: int, questions: int, keys: int, counts: list[int]) -> NDArray[np.float32]:
    """Pool one layer. Q excludes the prefix; K includes BOS, prefix and all of Q."""
    lengths = np.asarray(counts, dtype=np.int64)
    tokens = int(lengths.sum())
    if (lengths < 0).any() or tokens + 1 + questions > keys or questions < 1:
        raise ValueError("inconsistent document, question and key lengths", tokens, questions, keys)
    used = lengths > 0
    ends = lengths[used].cumsum(dtype=np.int32)
    if not ends.size:
        result = np.zeros((len(counts), 32), dtype=np.float32)
        result[:, :8] = -15
        return result

    mark = g.offset
    try:
        boundaries = g.upload(ends)
        stats = g.alloc(tokens * 8 * 12)  # Token per head and non-BOS document token
        rows = min(_TILE, questions) * 8
        norm = g.alloc(rows * 8)
        pitch = (keys + 31) & -32
        # The final pooling kernel can reuse the logit buffer after the last tile.
        buf = g.alloc(max(rows * pitch * 4, ends.size * 32 * 4))
        for start in range(0, questions, _TILE):
            size = min(_TILE, questions - start)
            rows = size * 8
            past = keys - questions + start
            blocks = ((rows + 31) // 32) * (pitch // 32)
            g.launch(
                "feature_logits", blocks, 32, q + start * 8 * 512 * 2, k, buf, I(rows), I(past + size), I(pitch)
            )
            g.launch("feature_norm", rows, 256, buf, norm, I(pitch), I(tokens + 1), I(past))
            g.launch(
                "feature_tokens",
                (tokens * 8 + 255) // 256,
                256,
                buf,
                norm,
                stats,
                I(pitch),
                I(tokens),
                I(size),
                I(start == 0),
            )
        g.launch("feature_lines", ends.size, 256, stats, boundaries, buf, I(tokens), I(questions))
        # Empty lines need CPU scatter now. Dense line blocks are consumed
        # only after the whole batch, so the next layer need not wait for D2H.
        if ends.size == len(counts):
            return g.download_later(buf, (ends.size, 32), np.float32)
        pooled = g.download(buf, (ends.size, 32), np.float32)
    finally:
        g.offset = mark

    result = np.zeros((len(counts), 32), dtype=np.float32)
    result[~used, :8] = -15
    result[used] = pooled
    return result
