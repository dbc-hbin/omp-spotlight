"""MLX adaptation of Alexander Nicholson's Sunbeam 1 Tiny (CC BY-NC-SA 4.0).

https://huggingface.co/alexandernicholson/sunbeam-1-tiny/blob/main/inference.py
https://creativecommons.org/licenses/by-nc-sa/4.0/
Uses native Gemma 4 text layers with Sunbeam prefix attention and early exits.
"""

import json
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Final

import mlx.core as mx
import mlx.nn as nn

from model import EFFORTS
from ranking import FASTER_PACE, WINDOW_TOKENS
from sunbeam_kv import DocumentCache, join_kv
from sunbeam_layers import Projections, TinyConfig, TinyModel
from sunbeam_readout import Document, LineLayout, Readout, ReadoutHead
from sunbeam_tokenizer import CompactTokenizer, document_key, token_windows

_PREFIX: Final = "\n\n---\nFind all lines relevant to the following query:\n"
_SUFFIX: Final = "\nRelevant lines:"
_pool_buffers = False
LORA_LAYERS: Final = (9, 12, 14)
LORA_RANK: Final = 4


def adapter_shapes(model: TinyModel) -> dict[str, tuple[int, int]]:
    """Medium uses Q and V except at its last layer, which only reads attention."""
    shapes = {}
    for i in LORA_LAYERS:
        layer = model.layers[i].self_attn
        projections = {"q": layer.n_heads}
        if i < len(model.layers) - 1:
            projections["v"] = layer.n_kv_heads
        for name, heads in projections.items():
            shapes[f"{i}.{name}.a"] = (model.config.hidden_size, LORA_RANK)
            shapes[f"{i}.{name}.b"] = (LORA_RANK, heads * layer.head_dim)
    return shapes


def configure_runtime(four_bit: bool) -> None:
    """Bound temporary buffers only in a process dedicated to Sunbeam."""
    global _pool_buffers
    _pool_buffers = four_bit
    mx.set_cache_limit(0)
    if four_bit:
        # Soft scheduling target, not a hard allocation cap. Large requests may exceed it.
        mx.set_memory_limit(245 * 1024**2)


@contextmanager
def _scratch_buffers(mib: int) -> Iterator[None]:
    """Reuse temporary Metal buffers across layers, never across requests."""
    previous = mx.set_cache_limit(mib * 1024**2) if _pool_buffers else None
    try:
        yield
    finally:
        # Large document buffers must not be reused for small query tensors.
        if previous is not None:
            mx.set_cache_limit(previous)
            mx.clear_cache()


def _chunks(items: list[str]) -> list[str]:
    """Only lines preceding another line include a newline."""
    return [line + "\n" for line in items[:-1]] + [items[-1]]


class _Attention(Projections):
    def __call__(self, x: mx.array, mask: Readout, shared_kv=None):
        """Use the layer's mask argument for request-local prefix boundaries and output."""
        batch, length, _ = x.shape
        q = mask.project(self.layer_idx, "q", self.q_proj, x).reshape(batch, length, self.n_heads, self.head_dim)
        q = self.rope(self.q_norm(q).transpose(0, 2, 1, 3), offset=mask.offset)
        if shared_kv is None:
            shape = (batch, length, self.n_kv_heads, self.head_dim)
            k = self.rope(self.k_norm(self.k_proj(x).reshape(shape)).transpose(0, 2, 1, 3), offset=mask.offset)
            value = mask.project(self.layer_idx, "v", self.v_proj, x)
            v = mx.fast.rms_norm(value.reshape(shape), None, self.config.rms_norm_eps).transpose(0, 2, 1, 3)
            if mask.document is not None:
                states = mask.document.layers
                if mask.offset:
                    k, v = join_kv(states[self.layer_idx], k, v)
                else:
                    start = 1 - self.config.sliding_window if self.is_sliding else 0
                    states[self.layer_idx] = mx.stack([k[:, :, start:], v[:, :, start:]])
        else:
            k, v = shared_kv
        attend = mx.fast.scaled_dot_product_attention
        if self.is_sliding:
            out = attend(q, k, v, scale=self.scale, mask="causal", window_size=self.config.sliding_window)
        elif mask.prefill:
            # The default non-causal d512 path may allocate a full N x N score matrix.
            # MLX dispatches lengths <= 8 to a vector kernel without full d512 support.
            fused = length > 8 and mx.metal.is_nax_available()
            out = attend(q, k, v, scale=self.scale, force_fused=fused)
        else:
            mask.collect(q[:, :, mask.query_start - mask.offset:], k)
            # The document is bidirectional. A query token sees the whole document and its own past.
            if mask.offset:
                out = mask.attend(self, q, k, v)
            else:
                n = mask.layout.doc_len
                doc = attend(q[:, :, :n], k[:, :, :n], v[:, :, :n], scale=self.scale)
                tail = attend(q[:, :, n:], k, v, scale=self.scale, mask="causal")
                out = mx.concatenate([doc, tail], axis=2)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(batch, length, -1)), (k, v)


def _backbone(folder: Path, config: TinyConfig, depth: int, group_size: int | None) -> TinyModel:
    """Build the full topology first: the shared KV sources depend on the original depth."""
    model = TinyModel(config, _Attention)
    if group_size is not None:
        from sunbeam_pack import load_packed

        model.layers = model.layers[:depth]
        load_packed(model, folder, depth, group_size)
        return model
    weights = [(k.removeprefix("model."), v) for f in sorted(folder.glob("model-*.safetensors"))
               for k, v in mx.load(str(f)).items()]
    model.load_weights(weights, strict=True)
    model.layers = model.layers[:depth]
    return model


class SunbeamScorer:
    adapters: dict[str, mx.array] | None = None

    def __init__(self, folder: Path, choice: str, *, load_bpe: Callable[[], CompactTokenizer] | None = None) -> None:
        """Load the pinned Gemma 4 backbone and its effort-specific FP32 head."""
        cfg = json.loads((folder / "sunbeam_config.json").read_text())
        levels = dict(zip(EFFORTS, cfg["exit_depths"], strict=True))
        self.depth = levels[choice.removeprefix("mlx-sunbeam-").removesuffix("-8bit").removesuffix("-4bit")]
        self.group_size = 32 if choice.endswith("-4bit") else None
        self._documents = DocumentCache()
        if self.group_size is not None:
            self.tokenizer = CompactTokenizer(folder) if load_bpe is None else load_bpe()
        else:
            from tokenizers import Tokenizer

            self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
            self.tokenizer.no_padding()
            self.tokenizer.no_truncation()
        self.bos = cfg["bos_token_id"]
        self.prefix = self._encode(_PREFIX)
        self.model = _backbone(folder, TinyConfig.from_dict(cfg), self.depth, self.group_size)
        if choice.endswith("-8bit"):
            nn.quantize(self.model, group_size=64, bits=8)
        weights = mx.load(str(folder / "sunbeam_heads.safetensors"))
        prefix = f"L{self.depth}."
        self.head = ReadoutHead({k.removeprefix(prefix): v for k, v in weights.items() if k.startswith(prefix)})
        mx.eval(self.model.parameters())

    def _features(self, batch: list[tuple[mx.array, Readout]]) -> None:
        # Release query scratch before the exit projection and FP32 classifier.
        with _scratch_buffers(16) if batch[0][1].offset else nullcontext():
            states = self.model.hidden_states(batch, pipeline=_pool_buffers)
        for (_, readout), (h, shared) in zip(batch, states, strict=True):
            self._exit_features(h, shared, readout)

    def _exit_features(self, h: mx.array, shared, readout: Readout) -> None:
        """The exit layer needs only query tokens and the keys for the trained readout."""
        last = self.model.layers[-1]
        attn = last.self_attn
        start = readout.query_start
        x = last.input_layernorm(h)
        prefix = None
        if attn.has_kv:
            k = attn.k_proj(x).reshape(1, -1, attn.n_kv_heads, attn.head_dim)
            k = attn.rope(attn.k_norm(k).transpose(0, 2, 1, 3), offset=readout.offset)
            if readout.document is not None:
                states = readout.document.layers
                if readout.offset:
                    prefix = states[attn.layer_idx]
                else:
                    states[attn.layer_idx] = k
        else:
            k, _ = shared
        if readout.prefill:
            return
        query = readout.project(attn.layer_idx, "q", attn.q_proj, x[:, start - readout.offset:])
        q = query.reshape(1, -1, attn.n_heads, attn.head_dim)
        q = attn.rope(attn.q_norm(q).transpose(0, 2, 1, 3), offset=start)
        readout.collect(q, k, prefix)

    def _prepare(self, inputs: tuple[mx.array, LineLayout], digest: bytes | None) -> Document:
        """Compute document KV once. The prefix cannot see the question or its context."""
        ids, layout = inputs
        document = Document(digest, layout)
        # Commit work before the small allocator budget stalls the Metal queue.
        with _scratch_buffers(128), mx.config.scoped_update(MLX_MAX_MB_PER_BUFFER=8):
            self._features([(ids, Readout(layout, ids.size + len(self.prefix), document))])
            mx.eval(list(document.layers.values()))
        self._documents.store(document)
        return document

    def _ask(self, doc: Document, queries: list[mx.array]) -> Iterator[tuple[mx.array, mx.array, mx.array]]:
        n = doc.layout.doc_len
        # Cap the pair's FP32 document logits at 32 MiB. M5 Pro can also join
        # the wider gate/up projections beyond a single 64-row NAX tile.
        limit = 0
        if len(queries) > 1 and mx.default_device() == mx.gpu and mx.metal.is_nax_available():
            row_bytes = n * self.model.config.num_attention_heads * mx.float32.size
            max_rows = 320 if mx.device_info()["device_name"] == "Apple M5 Pro" else 64
            limit = min(max_rows, (32 * 1024**2) // row_bytes)
        i = 0
        while i < len(queries):
            lengths = [q.size for q in queries[i:i + 2]]
            count = 2 if len(lengths) == 2 and min(lengths) > 16 and sum(lengths) <= limit else 1
            # Limit scratch for long singleton probes; pairs already fit the logits budget.
            area = lengths[0] * max(n, lengths[0])
            groups = 4 if area > 4 * 1024**2 else 2 if area > 1024**2 else 1
            if area > 8 * 1024**2:
                groups = 8
            batch = [(q, Readout(doc.layout, n + len(self.prefix), doc, n,
                                 head_groups=groups, adapters=self.adapters))
                     for q in queries[i:i + count]]
            # Vector-sized probes can queue many layers before filling a command buffer.
            # Beyond five 64-row tiles, queued temporaries can exceed 1 GB even on a short document.
            budget = 1 if lengths[0] <= 16 else 8 if groups > 1 or lengths[0] > 320 else 0
            with mx.config.scoped_update(MLX_MAX_MB_PER_BUFFER=budget) if budget else nullcontext():
                self._features(batch)
            for _, readout in batch:
                yield self.head(mx.concatenate(readout.features, axis=-1), doc.layout.counts, n)
            i += count

    def rank(self, rows: list[list[int]], query: list[int]) -> tuple[mx.array, mx.array, mx.array]:
        """Full-document inference API; never truncate a standalone file to a server window."""
        inputs = LineLayout.from_rows(rows, self.bos)
        prompt = mx.array([self.prefix + query])
        if self.group_size is not None:
            return next(self._ask(self._prepare(inputs, None), [prompt]))
        return self._direct(inputs, prompt)

    def _direct(self, inputs: tuple[mx.array, LineLayout], prompt: mx.array):
        ids, layout = inputs
        readout = Readout(layout, ids.size + len(self.prefix))
        self._features([(mx.concatenate([ids, prompt], axis=1), readout)])
        return self.head(mx.concatenate(readout.features, axis=-1), layout.counts, ids.size)

    def _encode(self, text: str) -> list[int]:
        if self.group_size is not None:
            return self.tokenizer.encode(text)
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def encode_lines(self, items: list[str]) -> list[list[int]]:
        chunks = _chunks(items)
        if self.group_size is not None:
            return self.tokenizer.encode_batch(chunks)
        return [enc.ids for enc in self.tokenizer.encode_batch(chunks, add_special_tokens=False)]

    def encode_query(self, query: str) -> list[int]:
        return self._encode(query + _SUFFIX)

    def _windows(self, items: list[str], question: str | None):
        if self.group_size is None:
            for end, size, rows in token_windows(self.encode_lines(items), WINDOW_TOKENS):
                yield end, size, LineLayout.from_rows(rows, self.bos), None
            return

        digest = document_key(items)
        document = self._documents.get(digest)
        if document is not None:
            yield len(items), document.layout.doc_len - 1, document, None
            return

        encoded, prompt = self.tokenizer.encode_request(_chunks(items), self.bos, _PREFIX, question)
        if isinstance(encoded, tuple):
            from sunbeam_tokenizer_metal import packed_windows

            windows = packed_windows(*encoded, WINDOW_TOKENS)
        else:
            windows = ((end, LineLayout.from_rows(rows, self.bos)) for end, _, rows in token_windows(encoded, WINDOW_TOKENS))
        for end, inputs in windows:
            layout = inputs[1]
            key = digest if layout.ends.size == len(items) else None
            yield end, layout.doc_len - 1, self._prepare(inputs, key), prompt

    def score(self, items: list[str], probes: list[str], context: str | None = "", deadline: float | None = None
              ) -> tuple[list[list[float]], int]:
        """Preserve one probability per original item and question, including blank lines."""
        started = time.monotonic()
        prompts = [f"{context}\n{q}" if context else q for q in probes]
        question = prompts[0] + _SUFFIX if len(prompts) == 1 else None
        queries = None
        answers: list[list[float]] = [[] for _ in prompts]
        tokens = 0
        for end, size, window, prompt in self._windows(items, question):
            if queries is None:
                queries = [prompt] if prompt is not None else [
                    mx.array([self.prefix + self.encode_query(q)[-2048:]]) for q in prompts
                ]
            results = (self._ask(window, queries) if isinstance(window, Document)
                       else (self._direct(window, query) for query in queries))
            for query, scores, (_, _, combined) in zip(queries, answers, results, strict=True):
                scores.extend(combined.tolist())
                tokens += 1 + size + query.size
                if deadline is not None and time.monotonic() > deadline:
                    raise TimeoutError(f"scored {end}/{len(items)} items")
            if deadline is not None and end < len(items):
                # Additional probes reuse the same prefill. Project only complete windows.
                now = time.monotonic()
                if now + FASTER_PACE * (now - started) * (len(items) - end) / end > deadline:
                    raise TimeoutError(f"scored {end}/{len(items)} items")
            del window
        return answers, tokens
