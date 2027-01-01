"""Native GPU Sunbeam with streamed G32 decoder layers."""

from pathlib import Path

import numpy as np

import features
from device import GPU, I
from joint_readout import ProjectionError
from projections import Inputs, attend, project, read_pack


class Model:
    def __init__(self, root: Path, depth: int = 15) -> None:
        folder = root / {10: "low-g32", 15: "medium-g32", 20: "high-g32"}[depth]
        self.depth = depth
        self.g = GPU()
        self.blocks = read_pack(self.g, folder, depth)
        self.inputs = Inputs(folder, self.blocks.pop(), (depth - 1) * 256)
        self.prefix = None
        self.rope = []
        for d, t, p in [(256, 1e4, 128), (512, 1e6, 64)]:
            angles = np.arange(10100, dtype="f")[:, None] / (t ** (np.arange(p, dtype="f") * (2 / d)))
            self.rope.append((np.cos(angles), np.sin(angles)))

    def reserve(self, docs, prompt: list[int]) -> None:
        # Hidden, inverse, RoPE and unique-token gates persist across blocks.
        # Only High retains both source KV pairs per document across layers.
        persistent = scratch = 0
        high = self.depth == 20
        if self.depth == 15:
            # Five Medium Q/V pairs, up to rank 12 (base + recall), shared by all jobs.
            persistent += 4 * 12 * (5 * 1536 + 4096 + 512 + 2048 + 256 + 4096)
        for _, ids, cache in docs:
            tokens = prompt if cache else ids + prompt
            rows = len(tokens)
            keys = len(ids) + len(prompt)
            persistent += rows * (3072 + 4 + 1536) + len(set(tokens)) * self.inputs.width * 2
            if high:
                persistent += keys * 3072
            attention = 3072 * rows + 3072 * keys + min(1024, rows) * 16384
            attention += max(min(128, rows) * 16 * (keys + 63), min(32, len(prompt)) * 32 * (keys + 31) + keys * 96)
            ff = min(rows, 1024) * (52224 if high else 27648)
            scratch = max(scratch, attention, ff)
        # Ping-pong 26 MiB blocks (38 MiB for double MLP), or a single
        # block when releasing the DMA stream above the 188 MiB threshold.
        mib = ((persistent + scratch + 1048575) >> 20) + (83 if high else 59)
        cap, saving = (320, 37) if high else (220, 25)
        self.g.begin(mib if mib <= 188 else min(cap, max(189, mib - saving)))

    def prepare(self, ids, query, plen, weights, rank, cache, counts, allow_prefix):
        g = self.g
        n = len(ids)
        cold = not cache
        offset = 0 if cold else n
        tokens = ids + query if cold else query
        rows = len(tokens)
        qlen = len(query)
        h, extra, index = self.inputs(g, tokens)
        # Outside per-layer scratch: each document retains the exact rotated K
        # and normalized V (including this query) produced by layers 13 and 14.
        shared = {}
        if self.depth == 20:
            for owner, d in ((13, 256), (14, 512)):
                past = 0 if cold else len(cache[owner][0])
                size = 2 * (past + rows) * d
                shared[owner] = (g.alloc(size), g.alloc(size))
        ropes = [(g.upload(c[offset : offset + rows]), g.upload(s[offset : offset + rows])) for c, s in self.rope]
        signals = []
        tile = 384 if rows > 8050 else 1024
        # Prior to the first global block all dependencies are strictly causal.
        # A matching token prefix can reuse hidden states up to (not through) it.
        save = (n - 64) // 128 * 128 if allow_prefix and cold and n >= 1024 else 0
        snapshot = self.prefix if save else None
        reuse = len(snapshot[0]) if snapshot and ids[: len(snapshot[0])] == snapshot[0] else 0
        prefix_kv = []
        extend = save > reuse and (not reuse or save - reuse >= 512)
        saved_suffix = None
        full_h, full_index = h, index

        def run_layer(i, w):
            nonlocal saved_suffix
            begin_row = reuse if i < 4 else 0
            rows = len(tokens) - begin_row
            h = full_h + begin_row * 3072
            index = full_index + begin_row * 4
            skip = rows - qlen
            if i == 4 and save:
                if reuse:
                    g.write(h, snapshot[1])
                if extend:
                    saved_suffix = g.download_later(h + reuse * 3072, (save - reuse, 1536))
            glob = i % 5 == 4
            final = i == self.depth - 1
            owner = i if i < 15 else (14 if glob else 13)
            d = 512 if glob else 256
            pairs = 64 if glob else 128
            cos, sin = ropes[glob]
            cos += begin_row * pairs * 4
            sin += begin_row * pairs * 4
            x = g.alloc(rows * 3072)
            g.launch("rms", rows, 256, h, w["input_layernorm"], x, I(1536), 0, 0)
            source = snapshot[2][i] if begin_row else (None if cold else cache[owner])
            past = len(source[0]) if source else 0
            size = past + rows

            def lora(proj, addr, width, start, stop):
                key = f"{i}.{proj}"
                if stop <= skip or key + ".a" not in weights:
                    return
                a = max(start, skip)
                g.launch(
                    "delta",
                    stop - a,
                    256,
                    addr + (a - start) * width * 2,
                    x + a * 3072,
                    weights[key + ".a"],
                    weights[key + ".b"],
                    I(width),
                    I(rank),
                )

            if owner in shared:
                k, v = shared[owner]
            else:
                k = g.alloc(2 * size * d)
                v = None if final else g.alloc(2 * size * d)
            if i == owner:
                if source:
                    for dst, src in zip((k, v), source):
                        if src is not None:
                            g.write(dst, src)
                tail = k + 2 * past * d
                project(g, w, "self_attn.k_proj", x, rows, d, 1536, tail)
                g.launch("rotate_norm", rows, d // 2, tail, w["self_attn.k_norm"], cos, sin, tail, I(1), I(pairs))
                if v:
                    tail = v + 2 * past * d
                    project(g, w, "self_attn.v_proj", x, rows, d, 1536, tail)
                    lora("v", tail, d, 0, rows)
                    g.launch("rms", rows, 256, tail, 0, tail, I(d), 0, 0)
                if cold:
                    end = past + skip
                    begin = 0 if glob else max(0, end - 511)
                    cache.append(
                        tuple(g.download_later(p + begin * d * 2, (end - begin, d)) if p else None for p in (k, v))
                    )
                    if extend and i < 4:
                        first = past + save - reuse - 511
                        prefix_kv.append(tuple(g.download_later(p + first * d * 2, (511, d)) for p in (k, v)))
            qmark = g.offset

            def queries(start, end):
                q = project(g, w, "self_attn.q_proj", x + start * 3072, end - start, d * 8, 1536)
                lora("q", q, d * 8, start, end)
                g.launch(
                    "rotate_norm",
                    (end - start) * 8,
                    d // 2,
                    q,
                    w["self_attn.q_norm"],
                    cos + start * pairs * 4,
                    sin + start * pairs * 4,
                    q,
                    I(8),
                    I(pairs),
                )
                return q

            if final or (glob and qlen > tile):
                j = skip + plen
                q = queries(j, rows)
                signals.append(features.collect(g, q, k, rows - j, size, counts))
                if final:
                    return
                g.offset = qmark
            # Align the start of every question with a fresh attention tile.
            # Otherwise BF16 reductions see a different padding layout on KV hits.
            for start in (*range(0, skip, tile), *range(skip, rows, tile)):
                stop = min(skip if start < skip else rows, start + tile)
                q = queries(start, stop)
                if glob and start == skip and qlen <= tile:
                    # Reuse the actual attention Q, including the query-only LoRA.
                    signals.append(features.collect(g, q + plen * d * 16, k, qlen - plen, size, counts))
                if glob:
                    keys, causal = (n, 0) if start < skip else (n + stop - skip, 1)
                else:
                    keys, causal = past + stop, 1
                base = 0 if glob else max(0, past + start - 511)
                out = attend(
                    g,
                    q,
                    k + base * d * 2,
                    v + base * d * 2,
                    stop - start,
                    keys - base,
                    d,
                    not glob,
                    causal,
                )
                delta = project(g, w, "self_attn.o_proj", out, stop - start, 1536, d * 8)
                dest = h + start * 3072
                g.launch("rms", stop - start, 256, delta, w["post_attention_layernorm"], dest, I(1536), dest, 0)
                g.offset = qmark
            g.offset = x - g.base
            for start in range(0, rows, tile):
                length = min(tile, rows - start)
                self.finish(h + start * 3072, length, w, extra, index + 4 * start, i)
                g.offset = x - g.base

        def commit_prefix():
            if saved_suffix is not None:
                # Publish only after DMA completes. Retain the longest reusable
                # exact causal prefix when a tool appends more output.
                state = np.concatenate((snapshot[1], saved_suffix)) if reuse else saved_suffix
                self.prefix = (ids[:save], state, prefix_kv)

        return run_layer, signals, commit_prefix

    def batch(self, docs, query, plen, adapt):
        """One DMA transfer per layer; KV, causal masks and heads stay per-document."""
        g = self.g
        g.offset = 0
        ranks = {v.shape[1] if k.endswith(".a") else v.shape[0] for k, v in adapt.items()}
        if adapt and (len(ranks) != 1 or not ranks <= {4, 8, 12}):
            raise ProjectionError(f"Unsupported LoRA ranks: {ranks}")
        rank = next(iter(ranks), 0)
        weights = {k: g.upload(v) for k, v in adapt.items()}
        jobs = [
            self.prepare(ids, query, plen, weights, rank, cache, counts, len(docs) == 1) for counts, ids, cache in docs
        ]
        rows = sum(len(query) + (0 if cache else len(ids)) for _, ids, cache in docs)
        mark = None
        for i, w in g.pipeline(self.blocks, rows < 6600):
            if mark is None:
                mark = g.offset
            for run, _, _ in jobs:
                g.offset = mark
                run(i, w)
        g.finish_kv()
        for _, _, commit in jobs:
            commit()
        return [signals for _, signals, _ in jobs]

    def finish(self, h, n, w, extra, index, i):
        g = self.g
        x = g.alloc(n * 3072)
        g.launch("rms", n, 256, h, w["pre_feedforward_layernorm"], x, I(1536), 0, 0)
        width = 12288 if i >= 15 else 6144
        gate = project(g, w, "mlp.gate_proj", x, n, width, 1536)
        up = project(g, w, "mlp.up_proj", x, n, width, 1536)
        g.launch("gated", n * (width // 256), 256, gate, up, I(n * width))
        project(g, w, "mlp.down_proj", gate, n, 1536, width, x)
        g.launch("rms", n, 256, x, w["post_feedforward_layernorm"], h, I(1536), h, 0)
        project(g, w, "per_layer_input_gate", h, n, 256, 1536, gate)
        g.launch("layer_gate", n, 256, gate, extra, index, I(i), I(self.inputs.width))
        project(g, w, "per_layer_projection", gate, n, 1536, 256, x)
        g.launch("rms", n, 256, x, w["post_per_layer_input_norm"], h, I(1536), h, w["layer_scalar"])
