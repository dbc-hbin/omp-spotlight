"""Train rank-4 question-side LoRA on the frozen 4-bit Sunbeam Medium backbone."""

import argparse
import hashlib
import json
import math
import random
import time
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from calibrate import CALIBRATION_FAILURES, code_samples, line_samples, log_samples
from model import DEFAULT, REVISION, fetch
from ranking import LINE_PROBE, context_of, readout_profile
from sunbeam_mlx import LORA_LAYERS, LORA_RANK, SunbeamScorer, adapter_shapes, configure_runtime
from sunbeam_readout import LineLayout, Readout, ReadoutHead, pool_lines
from train_spotlight import MODULES, source_facts

SEED = 823
HEAD = Path(__file__).with_name('spotlight_medium.safetensors')


def initialize(scorer):
    return {key: mx.random.normal(shape) / math.sqrt(shape[0]) if key.endswith('.a') else mx.zeros(shape)
            for key, shape in adapter_shapes(scorer.model).items()}


class TrainingTrace(Readout):
    """Use differentiable MLX operations in place of inference-only Metal kernels."""

    def attend(self, attention, q, k, v):
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=attention.scale, mask='causal')

    def collect(self, q, k, prefix=None):
        if prefix is not None:
            k = mx.concatenate([prefix, k], axis=2)
        logits = q[0].astype(mx.float32) @ k[0, 0].astype(mx.float32).T
        keys = logits.shape[-1]
        visible = mx.arange(keys) <= mx.arange(keys - q.shape[2], keys)[:, None]
        lse = mx.logsumexp(mx.where(visible, logits, -mx.inf), axis=-1, keepdims=True)
        doc = logits[:, :, :self.layout.doc_len]
        values = mx.concatenate([(doc - lse).max(axis=1),
                                 (doc - doc.mean(axis=-1, keepdims=True)).max(axis=1),
                                 doc.mean(axis=1)])
        self.features.append(pool_lines(values, self.layout))


@dataclass(frozen=True)
class Sample:
    mask: Readout
    hidden: mx.array
    inputs: mx.array
    head: ReadoutHead
    labels: mx.array
    prior: mx.array


def prepare(scorer, head, items, prompt, targets):
    rows = scorer.encode_lines(items)
    ids, layout = LineLayout.from_rows(rows, scorer.bos)
    # The training snapshot is private and unpacked; the on-disk model and
    # inference document LRU are never mutated by optimization.
    doc = scorer._prepare((ids, layout), None)
    query = mx.array([scorer.prefix + scorer.encode_query(prompt)])
    mask = Readout(layout, layout.doc_len + len(scorer.prefix), doc, layout.doc_len)
    model = scorer.model
    seq = model._sequence(query, mask)
    for i, layer in enumerate(model.layers[:LORA_LAYERS[0]]):
        with layer.pages:
            delta, _ = layer.self_attn(layer.input_layernorm(seq.h), mask)
            batch = [replace(seq, h=seq.h + layer.post_attention_layernorm(delta))]
            layer.finish(batch, i, False)
            seq = batch[0]
    for i in range(LORA_LAYERS[0]):
        del doc.layers[i]
    labels = mx.array([i in targets for i in range(len(items))], dtype=mx.float32)
    mx.eval(seq.h, seq.inputs, mask.features, labels)
    sample = Sample(mask, seq.h, seq.inputs, head, labels, mx.zeros_like(labels))
    prior = forward(scorer, sample, {})
    mx.eval(prior)
    return replace(sample, prior=prior)


def forward(scorer, sample, adapters):
    base = sample.mask
    trace = TrainingTrace(base.layout, base.query_start, base.document, base.offset,
                          features=base.features.copy(), adapters=adapters)
    h = sample.hidden
    for i in range(LORA_LAYERS[0], scorer.depth - 1):
        layer = scorer.model.layers[i]
        with layer.pages:
            delta, _ = layer.self_attn(layer.input_layernorm(h), trace)
            h = h + layer.post_attention_layernorm(delta)
            x = layer.pre_feedforward_layernorm(h)
            ff = layer.mlp
            y = ff.down_proj(nn.gelu_approx(ff.gate_proj(x)) * ff.up_proj(x))
            h = h + layer.post_feedforward_layernorm(y)
            gate = nn.gelu_approx(layer.per_layer_input_gate(h)) * sample.inputs[:, :, i]
            h = (h + layer.post_per_layer_input_norm(layer.per_layer_projection(gate))) * layer.layer_scalar
    scorer._exit_features(h, None, trace)
    return sample.head.classify(mx.concatenate(trace.features, axis=-1), base.layout.counts, base.layout.doc_len)[2]


def examples(rng):
    # Use separate modules from evaluation. The first line is the user's task;
    # OMP's generic probe comes last and is never itself the training label.
    for group, rows, question, gold in [*code_samples(MODULES, 3, rng), *line_samples(MODULES, 3, rng),
                                        *log_samples(CALIBRATION_FAILURES, 24, rng)]:
        keep = [i for i, line in enumerate(rows) if line.strip()]
        targets = {j for j, i in enumerate(keep) if i in gold}
        if targets:
            prompt = context_of({'task': question}, 'read' if group != 'log' else 'test') + '\n' + LINE_PROBE
            yield group, [rows[i] for i in keep], prompt, targets
    facts = []
    for module in MODULES:
        facts.extend(islice(source_facts(module, rng), 2))
    rng.shuffle(facts)
    for i in range(0, len(facts), 2):
        pair = facts[i:i + 2]
        prompt = 'Find ' + ' and '.join(f[1] for f in pair)
        for items, _, targets in pair:
            if readout_profile(items, [prompt], None) == 'search':
                yield 'search', items, prompt, targets


def fit(scorer, samples, rng, directory):
    def objective(weights, sample):
        pred = forward(scorer, sample, weights)
        prior = sample.prior / mx.maximum(sample.prior.sum(), 1e-7)
        target = 0.6 * sample.labels / sample.labels.sum() + 0.4 * prior
        logp = mx.log(pred + 1e-6)
        anchor = mx.mean((logp - mx.log(sample.prior + 1e-6)) ** 2)
        return -(target * nn.log_softmax(logp, axis=0)).sum() + 0.05 * anchor

    return optimize(initialize(scorer), samples, rng, directory, objective, 'backbone', 12)


def optimize(initial, samples, rng, directory, objective, name, batch_size):
    params = initial.copy()
    optimizer = optim.AdamW(learning_rate=0.0004, weight_decay=0.01, bias_correction=True)
    step = mx.value_and_grad(objective)
    history = []
    for epoch in range(1, 4):
        total = 0.
        rng.shuffle(samples)
        for start in range(0, len(samples), batch_size):
            chunk = samples[start:start + batch_size]
            acc = {k: mx.zeros_like(v) for k, v in params.items()}
            for sample in chunk:
                loss, grads = step(params, sample)
                acc = {k: v + grads[k] for k, v in acc.items()}
                mx.eval(loss, acc)
                total += loss.item()
            grads, norm = optim.clip_grad_norm({k: v / len(chunk) for k, v in acc.items()}, 1.)
            if not math.isfinite(norm.item()):
                raise FloatingPointError(f'Non-finite LoRA gradient at {epoch}:{start}')
            params = optimizer.apply_gradients(grads, params)
            mx.eval(params, optimizer.state)
        delta = {k: mx.linalg.norm(v - initial[k]).item() for k, v in params.items()}
        if not all(0 < d < math.inf for d in delta.values()):
            raise FloatingPointError('Inactive or nonfinite backbone adapter')
        path = directory / f'{name}-{epoch}.safetensors'
        mx.save_safetensors(str(path), params, metadata={'model': DEFAULT, 'revision': REVISION,
                            'head_sha256': hashlib.sha256(HEAD.read_bytes()).hexdigest()})
        history.append({'epoch': epoch, 'loss': total / len(samples), 'delta': delta,
                        'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        print('epoch', epoch, 'loss', history[-1]['loss'], 'changed', len(delta), flush=True)
    return history


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory', type=Path, help='New offline run directory')
    args = cli.parse_args()
    args.directory.mkdir(parents=True, exist_ok=False)
    rng = random.Random(SEED)
    mx.random.seed(SEED)
    configure_runtime(True)
    scorer = SunbeamScorer(fetch(), DEFAULT)
    original = scorer.head.weights
    learned = mx.load(str(HEAD))
    text = ReadoutHead({**original, **learned})
    search = ReadoutHead({**original, **{k: original[k] + 0.5 * (v - original[k]) for k, v in learned.items()}})
    samples, counts = [], {}
    digest = hashlib.sha256()
    start = time.monotonic()
    for group, items, prompt, targets in examples(rng):
        counts[group] = counts.get(group, 0) + 1
        digest.update(json.dumps([group, items, prompt, sorted(targets)]).encode())
        samples.append(prepare(scorer, search if group == 'search' else text, items, prompt, targets))
    print('frozen prefixes', counts, 'MLX MiB', int(mx.get_active_memory() / 2**20), flush=True)
    history = fit(scorer, samples, rng, args.directory)
    report = {'seed': SEED, 'rank': LORA_RANK, 'layers': [i + 1 for i in LORA_LAYERS], 'examples': counts,
              'lines': sum(len(s.labels) for s in samples), 'parameters': sum(map(math.prod, adapter_shapes(scorer.model).values())),
              'corpus_sha256': digest.hexdigest(), 'seconds': time.monotonic() - start, 'epochs': history}
    (args.directory / 'training.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
