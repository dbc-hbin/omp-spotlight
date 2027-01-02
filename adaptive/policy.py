"""Final Adaptive runtime policy combining pool, peer, read-balance and risk heads."""

from collections import Counter, defaultdict
from typing import TypedDict

import numpy as np

from .action import NOTICE, ROW, Action, features, source
from .continuity import SIGNATURE, Continuity
from .regions import Regions, smooth, view_bytes
from .source import SourceModel
from .transfer import Transfer

LEVELS = (.60, .74, .88, 1.)


def _view_tools(steps: list[dict]) -> set[str]:
    return {s['tool'] for s in steps if s['command'].startswith('view ')}


def _signals(
    task: str,
    steps: list[dict],
    target: float,
    after: float,
    docs: list,
    charge: int,
    priorities: list[list[float]],
    cap: int,
    paths: list[str],
) -> np.ndarray | None:
    freq = Counter(x for x in paths if x)
    scored, sizes, lengths, recent = [], [], [], 0
    for i, ((lines, _, code), priority) in enumerate(zip(docs, priorities, strict=True)):
        if not code.any():
            continue
        ids = np.flatnonzero(code)
        sizes.append(sum(len(lines[j]) + 1 for j in ids))
        recent = i
        for k in ids:
            scored.append(priority[k])
            lengths.append(len(lines[k]) + 1)
    if not scored:
        return None
    q = np.asarray(scored)
    z = np.asarray(lengths)
    size = sum(sizes)
    cols = [
        len(task) / target, len(steps) * 40 / target, len(freq), len(sizes),
        max(freq.values()), charge / target, len(q) / target, max(sizes) / size,
        float(np.std(q)), np.median(q), sizes[-1] / size, (len(steps) - recent) / len(steps),
        np.mean(z), np.std(z), after / target, cap / target,
    ]
    cols.extend(z[q > t].sum() / target for t in (6.6, 7., 7.4, 7.7))
    return np.array(cols, dtype='f')


class Allocation(TypedDict):
    priorities: list[list[float]]
    cap: int


class Adaptive:
    """Composes the file pool, peer regions, transfer, continuity and risk heads."""

    def __init__(self, weights: dict) -> None:
        self.source_model = SourceModel(weights)
        self.regions = Regions(weights)
        self.action = Action(weights['action'])
        self.transfer = Transfer(weights['transfer'])
        self.continuity = Continuity(weights['continuity'])
        self.risk = weights['risk']

    def _pool(
        self,
        task: str,
        steps: list[dict],
        target: float,
        peer: list[list[float]],
        x: list[np.ndarray],
        action: np.ndarray,
        paths: list[str],
        texts: list,
        charge: int,
    ) -> tuple[list[list[float]], int]:
        groups = defaultdict(list)
        for j, path in enumerate(paths):
            if path and texts[j][1].any():
                groups[path].append(j)
        demand = min(1., max(.79, .47 + .187 * charge / target) + .24 * max(0, len(task) / target - .65))
        cap = max(int(.70 * target), int(target * demand) - int(target * .02))
        priorities = []
        freq = Counter(ln.strip() for lines, active, code in texts if not active.any() for ln in lines)
        for j, (step, prior, vec, (lines, active, code)) in enumerate(zip(steps, peer, x, texts, strict=True)):
            if not code.any():
                vals = []
                for k, ln in enumerate(lines):
                    if NOTICE.search(ln) and freq[ln.strip()] == 1 and len(ln) < 320:
                        priority = 9.
                    else:
                        priority = (3.2 if k in (0, len(lines) - 1) else 1.2) + .5 * j / len(steps) - .5 * (freq[ln.strip()] > 1) - .9 * (len(ln) > 180)
                    vals.append(priority)
                priorities.append(vals)
                continue
            idx = np.flatnonzero(code)
            site = np.clip(np.median(np.asarray(prior)[idx]) - 6.3, -3, 2)
            small = float(len(step['text']) < 1600)
            protection = .55 * small + .2 * float(len(idx) < 38)
            best = float(np.clip(max(action[i] for i in groups[paths[j]]), -4, 4))
            z = np.clip(action[j], -4, 4)
            u = np.clip(vec[idx, 6], -5, 5)
            h = np.clip(vec[idx, 7], -5, 5)
            lead = .23 * site + .13 * h + .22 * smooth(h, 5) + .54 * z + .08 * u + .22 * small
            score = lead + .58 * max(0, best - z) + protection
            w = np.where(active, 3.8 + .15 * site, 1.8)
            w[:2] = 6.6
            w[idx] = 7 + .8 * np.tanh(score * .75)
            priorities.append(w.round(5).tolist())
        return priorities, cap

    def _balance(
        self,
        task: str,
        steps: list[dict],
        target: float,
        base_priorities: list[list[float]],
        base_cap: int,
        prior_peer: list[list[float]],
        paths: list[str],
        docs: list,
    ) -> tuple[list[list[float]], int]:
        views = [j for j, (_, _, code) in enumerate(docs) if code.any()]
        if not views or {steps[i]['tool'] for i in views} != {'str_replace_editor'}:
            return base_priorities, base_cap
        frequencies = Counter(paths)
        action = self.transfer.predict(task, steps)
        local = self.continuity.predict(task, steps, docs, paths=paths)
        assert np.isfinite(action).all() and len(action) == len(steps)
        scores = [list(z) for z in base_priorities]
        spare = target - base_cap
        weight = np.clip(spare / target * 6, .10, 1.)
        for j in views:
            lines, _, code = docs[j]
            idx = np.flatnonzero(code)
            v = np.asarray(scores[j])
            u = v[idx]
            q = np.asarray(prior_peer[j])[idx]
            focus = np.clip(local[j][idx], -3, 3)
            independent = float(np.clip(action[j], -3, 3))
            bonus = np.maximum(0, .06 * (independent + 1) + .045 * focus + .14 * np.tanh(q - 6))
            declarations = np.array([bool(SIGNATURE.match(ROW.match(lines[i])[2].strip())) for i in idx])
            near = np.array([np.any(declarations[max(0, k - 3):k + 1]) for k in range(len(idx))])
            bonus += near * .20
            neighborhood = smooth(focus, 3)
            bonus += .08 * np.clip(neighborhood, 0, 3)
            w = u + bonus * weight
            if j == views[-1] and frequencies[paths[j]] == 1:
                if len(idx) <= 96:
                    w = np.maximum(w, 7.86 + .04 * np.tanh(q - 6))
                elif np.median(q) > 6 and np.median(u) < 7:
                    w = np.maximum(w, 7.6 + .2 * np.tanh(q - 6))
            v[idx] = np.maximum(6., w)
            scores[j] = v.round(6).tolist()
        share = min(1., max(0., len(task) / target - .6) + .18)
        return scores, base_cap + int(spare * share)

    def plan(
        self,
        task: str,
        steps: list[dict],
        plan: dict,
        scores: list[list[float]],
        *,
        source_design: list[np.ndarray] | None = None,
    ) -> Allocation:
        """Return final adaptive line priorities and token cap."""
        target = plan['target']
        tools = _view_tools(steps)
        editor = tools == {'str_replace_editor'}
        x = self.source_model.predict(task, steps, source_design, full=editor)
        size = view_bytes(steps)
        peer = self.regions.peer(steps, plan, scores, [z[:, :6] for z in x] if editor else x, size=size)
        if not editor:
            base_cap = int(target * min(1., .78 + .22 * size / (3 * target)))
            # Mixed views still need _balance when only editor views contain code.
            if 'str_replace_editor' not in tools:
                return {'priorities': peer, 'cap': base_cap}
        paths = [source(step) for step in steps]
        texts, charge = features(steps)
        base_priorities = peer
        if editor:
            action = self.action.predict(task, steps)
            base_priorities, base_cap = self._pool(task, steps, target, peer, x, action, paths, texts, charge)
        priorities, cap = self._balance(
            task, steps, target, base_priorities, base_cap, peer, paths, texts,
        )
        if editor:
            z = _signals(task, steps, target, plan['after'], texts, charge, priorities, cap, paths)
            if z is not None:
                m = self.risk
                offset = np.interp(cap / target, LEVELS, m['offset'])
                logit = np.clip((z - m['mean']) / m['scale'], -4, 4) @ m['u'] + offset
                extra = (target - cap) * min(.75, 1 / (1 + np.exp(-logit - 2.)))
                cap += int(extra)
        return {'priorities': priorities, 'cap': cap}
