"""Fine-tune the native Medium ranking head offline, never the shared Hub cache."""

import argparse
import ast
import hashlib
import json
import math
import random
import re
import time
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from calibrate import CALIBRATION_FAILURES, STDLIB, code_samples, line_samples, log_samples
from model import DEFAULT, REVISION, fetch
from sunbeam_mlx import SunbeamScorer, configure_runtime
from sunbeam_readout import ReadoutHead

# Python 3.11 implementation sources, disjoint from calibrate.HELDOUT_MODULES
# and the separate multi-file search evaluation. No project logs or judge outputs.
MODULES = """aifc ast asynchat asyncore base64 bdb cgi cgitb cmd code codecs compileall
contextlib dataclasses dis doctest enum filecmp fileinput functools gettext hashlib heapq
imp inspect ipaddress locale mailbox mimetypes modulefinder nntplib numbers opcode operator
optparse os pdb pickletools pkgutil profile pstats pyclbr runpy selectors shlex site smtpd
ssl stringprep sunau symtable sysconfig tabnanny timeit tokenize traceback tracemalloc
types typing warnings wave weakref webbrowser zipimport""".split()
SEED = 712


def source_facts(module, rng):
    """Use assignments, exceptions, and returns with unambiguous source locations."""
    path = STDLIB / f'{module}.py'
    source = path.read_text()
    lines = source.splitlines()
    candidates = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if len(name) >= 5 and isinstance(node.value, ast.Constant) and node.lineno == node.end_lineno:
                candidates.append((node.lineno, f'the value assigned to {name}'))
        if not isinstance(node, ast.FunctionDef) or len(node.name.strip('_')) < 4:
            continue
        for kind, phrase in [(ast.Return, 'return expression'), (ast.Raise, 'exception raised')]:
            steps = [n for n in node.body if isinstance(n, kind)]
            if len(steps) == 1 and steps[0].lineno == steps[0].end_lineno:
                candidates.append((steps[0].lineno, f'the {phrase} in {node.name}'))
    rng.shuffle(candidates)
    hits = [i for i, line in enumerate(lines, 1) if re.search(r'\b(?:def|return|raise|if|for|class)\b|[=()]', line)]
    for lineno, description in candidates:
        if lineno not in hits or not 10 < len(lines[lineno - 1].strip()) < 160:
            continue
        at = hits.index(lineno)
        start = max(0, min(at - rng.randrange(12, 60), len(hits) - 72))
        rows = [f'{path.name}:{i}:{lines[i - 1]}' for i in hits[start:start + 72]]
        yield rows, f'{description} in {module}', {at - start}


def examples(rng):
    # Ask one question across multiple files, then reproduce per-file scoring.
    groups = []
    for module in MODULES:
        groups.extend(islice(source_facts(module, rng), 5))
    rng.shuffle(groups)
    for i in range(0, len(groups), 2):
        pair = groups[i:i + 2]
        question = ' and '.join(text for _, text, _ in pair)
        prompt = rng.choice(['Find {}.', 'What are {}?', 'Show the lines implementing {}.']).format(question)
        for rows, _, gold in pair:
            yield 'search', rows, prompt, gold
    yield from code_samples(MODULES, 1, rng)
    yield from line_samples(MODULES, 1, rng)
    yield from log_samples(CALIBRATION_FAILURES, 32, rng)


@dataclass(frozen=True)
class Sample:
    features: mx.array
    counts: mx.array
    doc_tokens: int
    gold: mx.array
    prior: mx.array


def capture(scorer, lines, query, gold):
    """Capture the exact tensors delivered by the normal windowed scorer."""
    head = scorer.head
    chunks = []

    def collect(features, counts, tokens):
        result = head(features, counts, tokens)
        chunks.append((features, counts, tokens, result[2]))
        return result

    scorer.head = collect
    try:
        scorer.score(lines, [query])
    finally:
        scorer.head = head
    start = 0
    for features, counts, tokens, prior in chunks:
        end = start + len(counts)
        if any(start <= index < end for index in gold):
            labels = mx.array([i in gold for i in range(start, end)], dtype=mx.float32)
            mx.eval(features, counts, labels, prior)
            yield Sample(features, counts, tokens, labels, prior)
        start = end
    if start != len(lines):
        raise ValueError('Window alignment lost')


def train_epoch(params, samples, batch_size, rng, step, optimizer, epoch, norm_message):
    rng.shuffle(samples)
    total = 0.
    for start in range(0, len(samples), batch_size):
        batch = samples[start:start + batch_size]
        acc = {k: mx.zeros_like(v) for k, v in params.items()}
        for sample in batch:
            value, grads = step(params, sample)
            acc = {k: v + grads[k] for k, v in acc.items()}
            mx.eval(acc, value)
            total += value.item()
        grads, norm = optim.clip_grad_norm({k: v / len(batch) for k, v in acc.items()}, 1.)
        if not math.isfinite(norm.item()):
            raise FloatingPointError(norm_message.format(epoch=epoch, start=start))
        params = optimizer.apply_gradients(grads, params)
        mx.eval(params, optimizer.state)
    return params, total


def fit(scorer, samples, directory, rng):
    weights = scorer.head.weights
    frozen = {k: w for k, w in weights.items() if k.startswith('idx_')}
    original = {k: w for k, w in weights.items() if k not in frozen}
    params = original.copy()
    optimizer = optim.Adam(learning_rate=0.00015)

    def loss(trainable, row):
        head = ReadoutHead({**frozen, **trainable})
        p = head.classify(row.features, row.counts, row.doc_tokens)[2]
        # Learn which lines should win the limited display budget. Other lines
        # may still be useful, so distill the original distribution alongside gold.
        prior = row.prior / mx.maximum(row.prior.sum(), 1e-7)
        target = 0.5 * row.gold / row.gold.sum() + 0.5 * prior
        logp = nn.log_softmax(mx.log(p + 1e-7), axis=0)
        return -(target * logp).sum() + 0.05 * mx.mean((mx.log(p + 1e-6) - mx.log(row.prior + 1e-6)) ** 2)

    step = mx.value_and_grad(loss)
    history = []
    for epoch in range(1, 5):
        params, total = train_epoch(params, samples, 16, rng, step, optimizer, epoch,
                                    'Nonfinite head gradient')
        delta = {k: mx.linalg.norm(v - original[k]).item() for k, v in params.items()}
        path = directory / f'medium-{epoch}.safetensors'
        mx.save_safetensors(str(path), params, metadata={'revision': REVISION, 'model': DEFAULT})
        entry = {'epoch': epoch, 'loss': total / len(samples), 'delta_norm': delta,
                 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        print(epoch, entry['loss'], 'changed tensors:', sum(n > 0 for n in delta.values()), flush=True)
        history.append(entry)
    return history


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory', type=Path, help='New private directory for experimental checkpoints')
    args = cli.parse_args()
    args.directory.mkdir(parents=True, exist_ok=False)
    rng = random.Random(SEED)
    configure_runtime(True)
    folder = fetch()
    scorer = SunbeamScorer(folder, DEFAULT)
    started = time.monotonic()
    samples, counts = [], {}
    digest = hashlib.sha256()
    for group, rows, question, gold in examples(rng):
        digest.update(json.dumps([group, rows, question, sorted(gold)]).encode())
        counts[group] = counts.get(group, 0) + 1
        samples.extend(capture(scorer, rows, question, gold))
    print(counts, 'windows:', len(samples), flush=True)
    history = fit(scorer, samples, args.directory, rng)
    report = {'model': DEFAULT, 'revision': REVISION, 'seed': SEED, 'examples': counts,
              'corpus_sha256': digest.hexdigest(), 'windows': len(samples), 'lines': sum(len(s.gold) for s in samples),
              'positive_lines': sum(int(s.gold.sum().item()) for s in samples),
              'parameters': sum(v.size for k, v in scorer.head.weights.items() if not k.startswith('idx_')),
              'seconds': time.monotonic() - started, 'epochs': history}
    (args.directory / 'training.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
