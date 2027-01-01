"""One vote per file, then conditional probabilities for its individual reads."""

from collections import defaultdict
import math
import posixpath
import re

import numpy as np

NUMBER = re.compile(r'^ *(\d+)[\t ](.*)$', re.M)
WORD = re.compile(r'[a-zA-Z_][a-zA-Z_0-9]{3,}')
TEST = re.compile(r'(?:^|/)(?:tests?/|tests?_|spec/)')


def design(task: str, steps: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Build file-level and per-read features without counting overlap twice."""
    query = set(WORD.findall(task.lower()))
    groups = defaultdict(list)
    edits = {}
    reads = {}
    for i, step in enumerate(steps):
        op, _, arg = step['command'].partition(' ')
        if op in ('str_replace', 'create', 'insert', 'undo_edit'):
            if step['text'].startswith(('The file ', 'File created', 'Last edit to ')):
                edits[posixpath.normpath(arg)] = i
        if op != 'view':
            continue
        path = posixpath.normpath(arg.partition(' [')[0])
        numbers, hits = set(), set()
        for m in NUMBER.finditer(step['text']):
            numbers.add(m[1])
            hits.update(query.intersection(WORD.findall(m[2].lower())))
        if numbers:
            groups[path].append(i)
            reads[i] = numbers, hits

    files, views, owner, indices = [], [], [], []
    n = len(steps)
    for k, path in enumerate(sorted(groups, key=lambda p: groups[p][-1], reverse=True)):
        group = groups[path]
        last, count = group[-1], len(group)
        single = count == 1
        age = n - 1 - last
        name = posixpath.basename(path)
        edit = edits.get(path, -1)
        seen, terms = set(), set()
        for rank, i in enumerate(reversed(group)):
            rows, matches = reads[i]
            new = len(rows - seen)
            views.append([
                1, rank == 0, math.log1p(rank), math.log1p(last - i),
                math.log1p(len(rows)) / 3, math.log1p(new) / 3,
                new / len(rows), new == 0, i < edit, ' [' in steps[i]['command'],
                math.log1p(len(matches)), math.log1p(len(matches - terms)),
                math.log(count), len(rows) / (len(rows) + len(seen)),
            ])
            seen.update(rows)
            terms.update(matches)
            owner.append(k)
            indices.append(i)
        repeated_elsewhere = len(reads) - count > len(groups) - 1
        files.append([
            k == 0, math.log1p(k), age == 0, math.log1p(age), (last + 1) / n,
            single, single and k == 0, single and repeated_elsewhere and k == 0,
            math.log(count), count / len(reads), math.log1p(last - group[0]),
            math.log1p(len(seen)) / 3, math.log1p(len(terms)),
            len(terms) / math.sqrt(1 + len(seen)), name in task, path in task,
            bool(TEST.search(path)), ' [' in steps[last]['command'],
            edit >= 0, edit > last,
        ])
    return np.asarray(files, 'f'), np.asarray(views, 'f'), np.asarray(owner, 'i'), indices


def _raw(x: np.ndarray, v: np.ndarray, owner: np.ndarray, file_weights: np.ndarray, read_weights: np.ndarray) -> np.ndarray:
    """Combine chronological file mass and read-conditional probability into logits."""
    z = x @ file_weights
    mass = np.exp(z - z.max())
    conditional = np.exp(-np.logaddexp(0., -(v @ read_weights)))
    conditional[np.bincount(owner)[owner] == 1] = 1.
    p = np.clip((mass / mass.sum())[owner] * conditional, 1e-4, 1 - 1e-4)
    return np.log(p) - np.log1p(-p)


class Transfer:
    """Predicts CPU file/read transfer logits with checkpoint calibration."""

    def __init__(self, weights: dict) -> None:
        self.file = np.asarray(weights['file'], 'f')
        self.read = np.asarray(weights['read'], 'f')
        self.scale, self.bias = weights['calibration']

    def predict(self, task: str, steps: list[dict]) -> np.ndarray:
        """Return calibrated per-step logits, defaulting to -10 off view reads."""
        out = np.full(len(steps), -10., 'f')
        x, v, owner, indices = design(task, steps)
        if indices:
            raw = _raw(x, v, owner, self.file, self.read)
            out[indices] = np.clip(self.scale * raw + self.bias, -9., 9.)
        return out
