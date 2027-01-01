"""Local Sunbeam G32 with native GPU work buffers and CPU document cache."""

import hashlib
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer

import model
from burst_model import Model
from joint_readout import Domain, Factors, ProjectionError, compose, correct
from model import DEFAULT, REVISION
from native_head import Head
from ranking import LINE_PROBE, WINDOW_TOKENS, readout_profile

ROOT = Path(model.__file__).resolve().parent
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
        for proj in ("q", "v") if i != 14 else ("q",):
            shapes[f"{i}.{proj}.a"] = (1536, 4)
            shapes[f"{i}.{proj}.b"] = (4, width * (8 if proj == "q" else 1))
    with safe_open(ROOT / name, framework="np") as f:
        meta = f.metadata()
        if (
            meta.get("model") != DEFAULT
            or meta.get("revision") != REVISION
            or meta.get("head_sha256") != head_hash
            or set(f.keys()) != shapes.keys()
        ):
            raise ProjectionError(f"Adapter mismatch: {name}")
        names = f.keys()
        tensors = {k: f.get_tensor(k) for k in names}
    if any(t.shape != shapes[k] or t.dtype != np.float32 or not np.isfinite(t).all() for k, t in tensors.items()):
        raise ProjectionError(f"Invalid LoRA tensor in {name}")
    return tensors


class Scorer:
    def __init__(self, depth: int = 15) -> None:
        folder = ROOT / "checkpoint"
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.prefix = self.encode(PREFIX)
        self.head = Head(ROOT, folder, depth)
        self.depth = depth
        self.profiles = {"base": {}}
        self.joint: dict[tuple[Domain, str], tuple[Factors, np.ndarray]] = {}
        if depth == 15:
            digest = hashlib.sha256((ROOT / "spotlight_medium.safetensors").read_bytes()).hexdigest()
            multi = adapters("spotlight_multifile.safetensors", digest)
            self.profiles["single"] = {}
            self.profiles["text"] = adapters("spotlight_backbone.safetensors", digest)
            for name, gain in (("search", 0.25), ("quantity", 0.5)):
                self.profiles[name] = {k: v * gain if k.endswith(".b") else v for k, v in multi.items()}
        self.backbone = Model(ROOT, depth)
        self.docs = OrderedDict()
        self.results = OrderedDict()
        self.doc_bytes = 0
        self.result_rows = 0

    def park(self):
        self.backbone.g.trim()
        self.backbone.prefix = None
        self.docs.clear()
        self.doc_bytes = 0
        self.results.clear()
        self.result_rows = 0

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def windows(self, items, key):
        if key in self.docs:
            self.docs.move_to_end(key)
            yield len(items), self.docs[key][0]
            return
        lines = [s + "\n" for s in items[:-1]] + [items[-1]]
        rows = [r.ids for r in self.tokenizer.encode_batch(lines, add_special_tokens=False)]
        for end, size, window in token_windows(rows, WINDOW_TOKENS):
            slot = key if len(window) == len(items) else (key, end)
            if slot in self.docs:
                self.docs.move_to_end(slot)
                yield end, self.docs[slot][0]
                continue
            doc = ([len(row) for row in window], [2] + [t for row in window for t in row], [])
            yield end, doc
            self.keep_doc(slot, doc)

    def keep_doc(self, key, doc):
        nbytes = sum(t.nbytes for pair in doc[2] for t in pair if t is not None)
        self.docs[key] = (doc, nbytes)
        self.doc_bytes += nbytes
        while self.doc_bytes > 96 * 1024**2 or len(self.docs) > 12:
            self.doc_bytes -= self.docs.popitem(last=False)[1][1]

    def keep_result(self, key, answers, tokens):
        rows = len(answers[0]) * len(answers)
        if rows <= 32768 and sum(map(len, key[3])) <= 8192:
            self.results[key] = (answers, tokens)
            self.result_rows += rows
            while len(self.results) > 128 or self.result_rows > 65536:
                evicted, _ = self.results.popitem(last=False)[1]
                self.result_rows -= len(evicted) * len(evicted[0])

    def _profile(self, items: list[str], probes: list[str], context: str | None) -> str:
        return readout_profile(items, probes, context) if self.depth == 15 else "base"

    def prime_search(self, documents, query, deadline):
        # score_search still owns all weighting/reranking, including cross-file terms.
        query = query.strip().partition("\n")[0].strip()
        profile = self._profile(documents[0], [query], None)
        missing = {}
        for lines in documents:
            key = document_key(lines)
            req = (key, profile, None, (query,))
            if req not in self.results:
                missing[req] = lines
        if len(missing) < 2:
            return
        prompt = self.prefix + self.encode(query + SUFFIX)[-2048:]
        batch, tokens = [], 0
        g = self.backbone.g

        def flush():
            if len(batch) < 2:
                return
            if time.monotonic() > deadline:
                raise TimeoutError("search deadline")
            inputs = [doc for _, doc, _ in batch]
            self.backbone.reserve(inputs, prompt)
            outputs = self.backbone.batch(inputs, prompt, len(self.prefix), self.profiles[profile])
            for (req, doc, new), features in zip(batch, outputs, strict=True):
                if new:
                    self.keep_doc(req[0], doc)
                scores = self.head.classify(features, doc[0], profile).tolist()
                self.keep_result(req, [scores], len(doc[1]) + len(prompt))
            if time.monotonic() > deadline:
                raise TimeoutError("search deadline")

        try:
            for req, lines in missing.items():
                end, doc = next(self.windows(lines, req[0]))
                count = len(doc[1]) + len(prompt)
                # Group at most 4 windows / 5600 tokens; large individual files
                # retain the same full-size window path as single-document input.
                if end != len(lines) or count > 5600:
                    continue
                if len(batch) == 4 or tokens + count > 5600:
                    flush()
                    batch, tokens = [], 0
                batch.append((req, doc, not doc[2]))
                tokens += count
            flush()
        finally:
            g.release()

    def score(
        self, items: list[str], probes: list[str], context: str | None = "", deadline: float | None = None,
        *, recall: Domain | None = None,
    ) -> tuple[list[list[float]], int]:
        """Keep ordinary and primed requests separate from explicit recall results."""
        if recall is not None:
            if recall not in ("code", "search"):
                raise ProjectionError("Recall domain must be code or search", recall)
            if self.depth != 15:
                raise ProjectionError("Recall requires Medium (depth 15)", self.depth)
            if probes != [LINE_PROBE] or not isinstance(context, str) or not context.strip():
                raise ProjectionError("Recall requires one LINE_PROBE and nonempty task context", recall)
        profile = self._profile(items, probes, context)
        key = document_key(items)
        request = (key, profile, context, tuple(probes))
        if recall is not None:
            request = (*request, recall)
        if request in self.results:
            self.results.move_to_end(request)
            return self.results[request]
        weights = self.profiles[profile]
        correction = None
        peaks = []
        if recall is not None:
            slot = (recall, profile)
            if slot not in self.joint:
                self.joint[slot] = compose(recall, weights)
            weights, correction = self.joint[slot]
        prompts = [
            self.prefix + self.encode((f"{context}\n{p}" if context else p) + SUFFIX)[-2048:] for p in probes
        ]
        answers, tokens = [[] for _ in prompts], 0
        g = self.backbone.g
        try:
            for end, (counts, ids, cache) in self.windows(items, key):
                for prompt, answer in zip(prompts, answers, strict=True):
                    inputs = [(counts, ids, cache)]
                    self.backbone.reserve(inputs, prompt)
                    (features,) = self.backbone.batch(inputs, prompt, len(self.prefix), weights)
                    answer.extend(self.head.classify(features, counts, profile).tolist())
                    if correction is not None:
                        peaks.append(np.concatenate([layer[:, :8] for layer in features], axis=1))
                    tokens += len(ids) + len(prompt)
                    if deadline is not None and time.monotonic() > deadline:
                        raise TimeoutError(f"scored {end}/{len(items)} items")
        finally:
            g.release()
        if correction is not None:
            answers[0] = correct(answers[0], peaks, correction)
        self.keep_result(request, answers, tokens)
        return answers, tokens
