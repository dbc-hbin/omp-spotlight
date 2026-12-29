"""Fine-tune a separate Sunbeam query adapter on complete multi-file searches."""

import argparse
import ast
import hashlib
import json
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from calibrate import STDLIB
from model import DEFAULT, fetch
from ranking import _NUMBER, _line_weight, _quantity_terms, search_documents
from sunbeam_mlx import LORA_LAYERS, LORA_RANK, SunbeamScorer, configure_runtime
from sunbeam_readout import ReadoutHead
from train_backbone import HEAD, Sample, forward, initialize, optimize, prepare
from train_spotlight import MODULES

SEED = 1637
_MATCHES = re.compile(r'\b(?:def|return|raise|if|for|class)\b|[=()]')


@dataclass(frozen=True)
class Fact:
    module: str
    rows: list[str]
    target: int
    description: str


def facts(module, rng):
    source = (STDLIB / f'{module}.py').read_text()
    lines = source.splitlines()
    hits = [i for i, text in enumerate(lines, 1) if _MATCHES.search(text)]
    index = {line: i for i, line in enumerate(hits)}
    tree = ast.parse(source)
    labels = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if len(name) >= 5 and node.lineno == node.end_lineno:
                if isinstance(node.value, (ast.Constant, ast.BinOp)) and name.isupper():
                    labels[node.lineno] = f'default value of {name}'
                elif isinstance(node.value, (ast.Call, ast.Subscript)):
                    labels[node.lineno] = f'expression assigned to {name}'
        if not isinstance(node, ast.FunctionDef) or len(node.name.strip('_')) < 4:
            continue
        for kind, phrase in [(ast.Return, 'return expression'), (ast.Raise, 'exception raised'),
                             (ast.If, 'condition checked')]:
            nodes = [n for n in node.body if isinstance(n, kind)]
            if len(nodes) == 1:
                step = nodes[0]
                end = step.test.end_lineno if kind is ast.If else step.end_lineno
                if step.lineno == end:
                    labels[step.lineno] = f'{phrase} in {node.name}'
    for number, description in labels.items():
        if number not in index or not 10 < len(lines[number - 1].strip()) < 150:
            continue
        width = min(len(hits), rng.randint(38, 76))
        if width < 16:
            continue
        start = max(0, min(index[number] - rng.randrange(width), len(hits) - width))
        rows = [f'{module}.py:{i}:{lines[i - 1]}' for i in hits[start:start + width]]
        if sum(description.split()[-1] in row for row in rows) > 1 and 'assigned to' in description:
            continue
        yield Fact(module, rows, index[number] - start, description)


def searches(rng, count):
    bank = {m: list(facts(m, rng)) for m in MODULES}
    bank = {m: rows for m, rows in bank.items() if rows}
    numeric = {m: [f for f in facts if _NUMBER.search(f.rows[f.target].split(':', 2)[2])]
               for m, facts in bank.items()}
    numeric = {m: rows for m, rows in numeric.items() if rows}
    for i in range(count):
        quantitative = i % 3 == 0
        pool = numeric if quantitative else bank
        group = [rng.choice(pool[m]) for m in rng.sample(sorted(pool), 3 + int(i % 4 == 0))]
        positives = group[:2 + int(i % 5 < 2)]
        parts = [f'{f.description} in {f.module}.py' for f in positives]
        if i % 2:
            query = 'What are the ' + ' and the '.join(parts) + '?'
            if quantitative:
                query += ' Include the exact numbers.'
        else:
            target = '숫자' if quantitative else '코드 줄'
            query = '각 파일에서 ' + ', '.join(parts) + f'에 해당하는 {target}을 순서대로 찾아줘.'
        rng.shuffle(group)
        if i % 4 in (0, 1):
            query += '\nReturn only the requested values, separated by |.\nrg -n \'def|return|if|raise|=\' '
            query += ' '.join(f.module + '.py' for f in group)
        gold = {f.module for f in positives}
        yield query, [(f.rows, {f.target} if f.module in gold else set()) for f in group]


@dataclass(frozen=True)
class Search:
    blocks: list[Sample]
    adjustment: mx.array


def loss(scorer, weights, search):
    # Score all blocks against the same query, with the production length and
    # numeric correction. Unrelated files compete but have no positive labels.
    p = mx.concatenate([forward(scorer, b, weights) for b in search.blocks])
    y = mx.concatenate([b.labels for b in search.blocks])
    prior = mx.concatenate([b.prior for b in search.blocks])
    z = mx.log(p + 1e-6) + search.adjustment
    logp = nn.log_softmax(z, axis=0)
    nll = -(y * logp).sum() / y.sum()
    # A multi-part answer fails if even one of its clauses gets buried.
    weakest = mx.logsumexp(mx.where(y > 0, -logp, -mx.inf)) - mx.log(y.sum())
    anchor = mx.mean((mx.log(p + 1e-6) - mx.log(prior + 1e-6)) ** 2)
    return 0.5 * (nll + weakest) + 0.15 * anchor


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory', type=Path, help='New experiment directory, never the stable model directory')
    args = cli.parse_args()
    args.directory.mkdir(parents=True, exist_ok=False)
    rng = random.Random(SEED)
    mx.random.seed(SEED)
    configure_runtime(True)
    scorer = SunbeamScorer(fetch(), DEFAULT)
    base = scorer.head.weights
    tuned = mx.load(str(HEAD))
    head = ReadoutHead({**base, **{k: base[k] + 0.5 * (v - base[k]) for k, v in tuned.items()}})
    samples = []
    digest = hashlib.sha256()
    started = time.monotonic()
    for query, docs in searches(rng, 112):
        terms = _quantity_terms(query)
        rows = [row for lines, _ in docs for row in lines]
        if search_documents(rows) != [lines for lines, _ in docs]:
            raise ValueError('Training layout does not match multi-file routing')
        digest.update(json.dumps([query, rows, [sorted(t) for _, t in docs]]).encode())
        blocks = [prepare(scorer, head if terms is None else scorer.head, lines, query, target)
                  for lines, target in docs]
        adjustment = mx.log(mx.array([_line_weight(row, terms) for row in rows]))
        samples.append(Search(blocks, adjustment))
    print('searches', len(samples), 'MLX MiB', int(mx.get_active_memory() / 2**20), flush=True)
    initial = initialize(scorer)
    history = optimize(initial, samples, rng, args.directory,
                       lambda w, group: loss(scorer, w, group), 'multifile', 4)
    blocks = [b for group in samples for b in group.blocks]
    report = {'seed': SEED, 'rank': LORA_RANK, 'layers': [i + 1 for i in LORA_LAYERS],
              'searches': len(samples), 'blocks': len(blocks), 'lines': sum(len(b.labels) for b in blocks),
              'targets': sum(int(b.labels.sum().item()) for b in blocks), 'corpus_sha256': digest.hexdigest(),
              'parameters': sum(v.size for v in initial.values()), 'seconds': time.monotonic() - started,
              'epochs': history}
    (args.directory / 'training.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
