"""Sunbeam Medium for PyTorch ROCm, with the v0.2.1 learned readout and query LoRAs."""
import hashlib
import time
from collections import OrderedDict
from pathlib import Path

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from model import DEFAULT, REVISION
from ranking import WINDOW_TOKENS, readout_profile
from rocm_backbone import Backbone
from rocm_readout import Readout

ROOT = Path(__file__).resolve().parent
PREFIX = "\n\n---\nFind all lines relevant to the following query:\n"
SUFFIX = "\nRelevant lines:"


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


def adapters(name: str, head_hash: str):
    shapes = {}
    for i, width in ((9, 512), (12, 256), (14, 512)):
        for proj in (('q', 'v') if i != 14 else ('q',)):
            shapes[f'{i}.{proj}.a'] = (1536, 4)
            shapes[f'{i}.{proj}.b'] = (4, width * (8 if proj == 'q' else 1))
    with safe_open(ROOT / name, framework='pt') as f:
        meta = f.metadata()
        if (meta.get('model') != DEFAULT or meta.get('revision') != REVISION
                or meta.get('head_sha256') != head_hash or set(f.keys()) != shapes.keys()):
            raise ValueError(f'Adapter mismatch: {name}')
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    if any(t.shape != shapes[k] or t.dtype != torch.float32 or not t.isfinite().all() for k, t in tensors.items()):
        raise ValueError(f'Invalid LoRA tensor in {name}')
    return {k: t.cuda() for k, t in tensors.items()}


class Scorer:
    def __init__(self):
        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError('A working PyTorch ROCm device is required')
        torch.set_num_threads(2)
        torch.backends.cuda.cublaslt_workspace_size(8 << 20)
        torch.backends.cuda.cublas_workspace_size(8 << 20)
        folder = ROOT / 'checkpoint'
        self.tokenizer = Tokenizer.from_file(str(folder / 'tokenizer.json'))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.prefix = self.encode(PREFIX)
        self.head = Readout(ROOT, folder)
        digest = hashlib.sha256((ROOT / 'spotlight_medium.safetensors').read_bytes()).hexdigest()
        multi = adapters('spotlight_multifile.safetensors', digest)
        self.profiles = {'base': {}, 'single': {}, 'text': adapters('spotlight_backbone.safetensors', digest)}
        for name, gain in (('search', 0.25), ('quantity', 0.5)):
            self.profiles[name] = {k: v * gain if k.endswith('.b') else v for k, v in multi.items()}
        self.backbone = Backbone(folder)
        self.docs = OrderedDict()
        self.results = OrderedDict()
        self.doc_bytes = 0
        self.result_rows = 0

    def park(self):
        self.docs.clear()
        self.doc_bytes = 0
        for layer in self.backbone.layers:
            layer.data = None
        torch.cuda.empty_cache()

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def windows(self, items, key):
        if key in self.docs:
            self.docs.move_to_end(key)
            yield len(items), self.docs[key][0]
            return
        lines = [s + '\n' for s in items[:-1]] + [items[-1]]
        rows = [r.ids for r in self.tokenizer.encode_batch(lines, add_special_tokens=False)]
        for end, size, window in token_windows(rows, WINDOW_TOKENS):
            # Prefixes and suffixes have different trailing newline tokens.
            # Include window boundaries so a long input can be queried again safely.
            slot = key if len(window) == len(items) else (key, end)
            if slot in self.docs:
                self.docs.move_to_end(slot)
                yield end, self.docs[slot][0]
                continue
            layout = self.head.layout([len(row) for row in window])
            cache = self.backbone.prefill([2] + [x for row in window for x in row])
            doc = (layout, cache)
            nbytes = sum(t.nbytes for pair in cache for t in pair if t is not None)
            self.docs[slot] = (doc, nbytes)
            self.doc_bytes += nbytes
            while self.doc_bytes > 96 * 1024**2 or len(self.docs) > 12:
                self.doc_bytes -= self.docs.popitem(last=False)[1][1]
            yield end, doc

    @torch.inference_mode()
    def score(self, items, probes, context='', deadline=None):
        profile = readout_profile(items, probes, context)
        key = document_key(items)
        request = (key, profile, context, tuple(probes))
        if request in self.results:
            self.results.move_to_end(request)
            return self.results[request]
        prompts = [self.prefix + self.encode((f'{context}\n{p}' if context else p) + SUFFIX)[-2048:] for p in probes]
        answers, tokens = [[] for _ in prompts], 0
        for end, (layout, cache) in self.windows(items, key):
            for prompt, answer in zip(prompts, answers, strict=True):
                features = self.backbone.query(prompt, len(self.prefix), layout.doc_len, cache, self.profiles[profile],
                                               lambda q, k: self.head.collect(q, k, layout))
                answer.extend(self.head.classify(features, layout, profile).tolist())
                tokens += layout.doc_len + len(prompt)
                if deadline is not None and time.monotonic() > deadline:
                    raise TimeoutError(f'scored {end}/{len(items)} items')
        rows = len(items) * len(probes)
        if rows <= 32768 and sum(map(len, probes)) <= 8192:
            self.results[request] = (answers, tokens)
            self.result_rows += rows
            while len(self.results) > 128 or self.result_rows > 65536:
                evicted, _ = self.results.popitem(last=False)[1]
                self.result_rows -= len(evicted) * len(evicted[0])
        return answers, tokens
