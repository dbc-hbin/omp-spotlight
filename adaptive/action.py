"""Action salience model and shared line-reading features."""

from collections import Counter
import math
import posixpath
import re

import mlx.core as mx
import numpy as np

ROW = re.compile(r'^ *(\d+)[\t ](.*)')
WORD = re.compile(r'[A-Za-z_][a-zA-Z0-9_]{2,}')
STOP = set('the and with for test that from files file there they this will should when all use have has you your task can which why what bug add issue get fix are was were then new def class self import return else none true false tests error'.split())
NOTICE = re.compile(
    r'^(?:\s*(?:Traceback|[\w.]+(?:Error|Exception):|ERROR\b|FAILED\b|panic\b|fatal\b)|.*:\d+:\d+: error:)',
    re.I,
)


def words(text: str) -> set[str]:
    """Tokenize to unique lowercase word stems without stopwords."""
    return {s.lower() for s in WORD.findall(text)} - STOP


def source(st: dict) -> str:
    """Return normalized path for a view command, or empty string."""
    cmd = st['command']
    return posixpath.normpath(cmd[5:].split(' [')[0]) if cmd.startswith('view ') else ''


def features(steps: list[dict]) -> tuple[list[tuple[list[str], np.ndarray, np.ndarray]], int]:
    """Collect per-step lines, active flags, code flags and fresh code bytes."""
    seen = set()
    out = []
    charge = 0
    for st in steps[::-1]:
        path = source(st)
        lines = st['text'].split('\n')
        active = np.zeros(len(lines), bool)
        code = np.zeros(len(lines), bool)
        if path:
            for k, line in enumerate(lines):
                m = ROW.match(line)
                if not m:
                    continue
                body = m[2].strip()
                key = (path, m[1])
                active[k] = key not in seen
                seen.add(key)
                if active[k] and len(body) >= 7 and re.search('[A-Za-z_]', body) and not body.startswith(('#', '//', '/*', '*', '"""', "'''")):
                    code[k] = True
                    charge += len(line.encode()) + 1
        out.append((lines, active, code))
    return out[::-1], charge


def summarize(task: str, steps: list[dict]) -> tuple[list[int], np.ndarray | None]:
    """Build view-level action features and centered variance-scaled views."""
    n = len(steps)
    paths = [source(s) for s in steps]
    query = words(task)
    calls = [words(s['command']) for s in steps]
    views = [{m[1]: m[2].strip() for ln in s['text'].split('\n') if (m := ROW.match(ln))} if paths[i] else {} for i, s in enumerate(steps)]
    body = [words('\n'.join(v.values())) for v in views]
    freq = Counter(w for v in body for w in v)
    hits = [sum(freq[w] ** -.5 for w in v & query) for v in body]
    top = max(hits) + 1
    features_list = []
    for i, (path, v) in enumerate(zip(paths, views, strict=True)):
        if not v:
            features_list.append(None)
            continue
        stem = posixpath.basename(path).split('.')[0]
        same = [j for j, q in enumerate(paths) if q == path]
        after = same[same.index(i) + 1:]
        same_later = set().union(*(set(views[j]) for j in after))
        near = steps[max(0, i - 2):i]
        nexts = steps[i + 1:i + 4]
        name = posixpath.basename(path)
        sw = words(stem.replace('_', ' '))
        other = body[i] - query
        support = words(' '.join(s['text'][:2500] for s in near))
        trail = words(' '.join(s['command'] for s in steps[i + 1:]))
        similar = sum(1 for s in steps[i + 1:] if name in s['command'])
        test = bool(re.search(r'(?:^|/)(?:tests?/|tests?_|spec/)', path))
        features_list.append([
            math.log1p(len(v)), (i + 1) / n, math.exp((i + 1 - n) / 4), i + 1 == n,
            len(same), len(after), len(set(v) & same_later) / len(v), bool(after),
            len(sw & query), name in task, path in task, test, 'test' in task.lower() and test,
            hits[i] / top, hits[i] / math.sqrt(1 + len(v)),
            len(query & body[i]) / max(1, len(query)),
            len(other & support) / math.sqrt(len(v)), len(other & trail) / math.sqrt(len(v)),
            similar, any(name in s['command'] for s in near), any(name in s['command'] for s in nexts),
            any(name in s['text'] for s in near), any(name in s['text'] for s in nexts),
            any('view ' in s['command'] for s in nexts),
            sum(s['tool'] == 'execute_bash' for s in nexts), bool(' [' in steps[i]['command']),
            len(steps[i]['text']) / max(1, sum(len(s['text']) for s in steps)),
            sum(len(s['text']) for s in steps[i + 1:]) / max(1, sum(len(s['text']) for s in steps)),
            sum(x in task for x in v.values() if len(x) >= 12),
            max((len(words(line) & query) for line in v.values()), default=0),
        ])
    ids = [i for i, x in enumerate(features_list) if x is not None]
    f = np.asarray([features_list[i] for i in ids], dtype='f')
    if not len(f):
        return ids, None
    return ids, np.column_stack([f, (f - f.mean(0)) / (f.std(0) + .15)])


class Action:
    """Predicts per-step action salience logits from preloaded weights."""

    def __init__(self, weights: dict) -> None:
        self.p = {k: mx.array(v, dtype=mx.float32) for k, v in weights.items()}

    def predict(self, task: str, steps: list[dict]) -> np.ndarray:
        """Return a float32 action score vector aligned with steps."""
        ids, x = summarize(task, steps)
        out = np.zeros(len(steps), 'f')
        p = self.p
        if ids:
            out[ids] = np.asarray(mx.clip((mx.array(x) - p['mu']) / p['sd'], -5, 5) @ p['u'] + p['b'])
        return out
