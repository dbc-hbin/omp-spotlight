"""Build the pinned Sunbeam tokenizer's compact character and merge tables."""

import json
import mmap
from array import array
from itertools import accumulate
from typing import Final

VOCAB: Final = 1 << 18
SCALARS: Final = 0x110000


def build_index(source: mmap.mmap) -> bytes:
    """The distributed sunbeam_bpe.bin.zlib is zlib.compress(build_index(source))."""
    spec = json.loads(source[:])
    vocab = spec["model"]["vocab"]
    specials = {x["content"]: x["id"] for x in spec["added_tokens"]}
    chars = array("I", [0]) * SCALARS
    for text, token in vocab.items():
        if len(text) == 1:
            chars[ord(text)] = token
    # The only normalizer replaces ASCII spaces, before splitting on ASCII spaces.
    chars[32] = chars[ord("▁")]

    # CSR by left token, sorted by right token. Each record stores 18 bits of
    # right id, 19 bits of priority and 18 bits of result id, in that order.
    starts = array("I", [0]) * (VOCAB + 1)
    rows = []
    for rank, (left, right) in enumerate(spec["model"]["merges"]):
        starts[vocab[left] + 1] += 1
        rows.append((vocab[left], (vocab[right] << 37) | (rank << 18) | vocab[left + right]))
    return b"".join((json.dumps(specials).encode() + b"\n", chars, array("I", accumulate(starts)),
                     array("Q", (item for _, item in sorted(rows)))))
