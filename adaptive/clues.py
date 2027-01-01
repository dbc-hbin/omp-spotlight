"""Line clues for pre-edit localization (numpy + stdlib only)."""

import math
import posixpath
import re
import shlex
from collections import Counter, defaultdict
from typing import Final

import numpy as np

FEATURES: Final = """bias substantive view numbered inline_path step_recency step_exp last_step row_pos
log_nlines path_view_recency latest_view path_order file_in_task path_recall command_recall
recall density jaccard max_idf match_count fuzzy exact_symbol line_task_path anchor definition
near1 near2 near4 near_mean distance_query scope_query indent log_len latest_key key_multiplicity
unique_current stale current_view path_view_count later_same_content later_same_key multi_view
step_rank path_rank step_z_lex comment""".split()
D: Final = len(FEATURES)
WORD: Final = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
NUMBERED: Final = re.compile(r" *(\d+)(?:[ \t|](.*))?")
INLINE: Final = re.compile(r"^([^\s:][^:]*?):(\d+):(.*)$")
HEADER: Final = re.compile(
    r"^(?:async\s+)?(?:def|class|fn|func|function|interface|struct|impl|module|namespace)\b"
    r"|^export\s+(?:default\s+)?(?:async\s+)?function\b"
)
BASH_WRITE: Final = re.compile(
    r"\b(?:sed|perl|autoflake|ruff)\b[^|;&\n]*\s(?:-[a-zA-Z]*i\b|--in-place|--fix)|\bruff\s+format\b"
    r"|\bgit\s+(?:checkout|stash|apply|reset|restore|revert|mv|rm|pull|merge|rebase)\b"
    r"|(?:^|[;&|\n])\s*(?:mv|cp|rm|tee|truncate|patch|black|isort|yapf)\s|write_text|\.write\("
    r"|(?<![0-9&=<>-])>>?(?!\s*(?:&|/dev/null|=))"
)
STOP: Final = frozenset(
    "the and for with this that from are was were you your our but not have has had can could should "
    "would will use using used add fix update change make please into out all any new get set run its "
    "their them then than when where which what how why".split()
)
GENERIC: Final = frozenset(
    "return None|return True|return False|continue|finally:|except Exception:|import os|import re|"
    "import sys|super().__init__()|__slots__ = ()".split("|")
)
_MAX_SAFE_DIGITS: Final = 18


def _line_number(digits: str) -> int:
    """Parse bounded line numbers without unbounded conversion on non-source output."""
    return int(digits) if len(digits) <= _MAX_SAFE_DIGITS else -1


def _tokens(text: str) -> list[str]:
    out = []
    for word in WORD.findall(text):
        for part in re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", word.replace("_", " ")).split():
            if len(part) >= 2 and part.lower() not in STOP:
                out.append(part.lower())
    return out


def _path(cmd: str) -> str:
    try:
        parts = shlex.split(cmd)
    except ValueError:
        parts = cmd.split()
    if not parts:
        return ""
    if parts[0] in ("view", "str_replace", "insert", "create", "undo_edit"):
        return posixpath.normpath(parts[1]) if len(parts) > 1 else ""
    found = []
    for token in parts[1:]:
        token = token.strip("'\"`,:;")
        if (
            token
            and not token.startswith(("-", "http:", "https:"))
            and ("/" in token or re.search(r"\.[A-Za-z0-9]{1,8}(?::\d+)?$", token))
        ):
            found.append(token.split(":")[0])
    return posixpath.normpath(found[-1]) if found else ""


def _related(a: str, b: str) -> bool:
    return not a or not b or a == b or a.endswith("/" + b.lstrip("/")) or b.endswith("/" + a.lstrip("/"))


def _match(q: dict, qtotal: float, prefix: set, tokens: list) -> tuple:
    if not tokens:
        return (0.0,) * 6
    unique = set(tokens)
    hits = unique & q.keys()
    hit = math.fsum(q[t] for t in hits)
    fuzzy = len({t[:4] for t in unique if len(t) >= 4 and t[:4] in prefix} - {t[:4] for t in hits})
    return (
        min(1.0, hit / qtotal), min(1.0, hit / (3.0 * math.sqrt(len(tokens)))),
        len(hits) / max(1, len(unique | q.keys())), max((q[t] for t in hits), default=0.0),
        min(1.0, len(hits) / 5.0), min(1.0, fuzzy / 4.0),
    )


def clues(task: str, steps: list[dict]) -> list[np.ndarray]:
    """Return float32 (n_lines, 47) clue matrices in step order."""
    n = len(steps)
    if not n:
        return []
    df = Counter()
    for step in steps:
        df.update(set(_tokens(str(step.get("command", "")) + " " + str(step.get("text", "")))))
    q = {t: 1.0 + math.log((n + 1.0) / (df[t] + 0.5)) for t in _tokens(task)}
    if not q:
        q = {"": 0.0}
    qtotal = sum(q.values()) or 1.0
    prefix = {t[:4] for t in q if len(t) >= 4}
    task_paths = {p.lower() for p in re.findall(r"[\w./-]+\.[A-Za-z0-9]{1,8}", task)}
    task_files = {p.rsplit("/", 1)[-1] for p in task_paths}
    task_ids = {w.lower() for w in WORD.findall(task) if len(w) >= 3}
    rows, path_views, generations = [], defaultdict(list), defaultdict(int)
    global_generation = 0
    for s, step in enumerate(steps):
        text = str(step.get("text", ""))
        lines = text.split("\n")
        tool, command = str(step.get("tool", "")), str(step.get("command", ""))
        path = _path(command)
        cmd_recall = _match(q, qtotal, prefix, _tokens(command))[0]
        header = next((k for k, line in enumerate(lines[:4]) if "cat -n" in line), None)
        is_view = (
            tool in ("file_editor", "str_replace_editor")
            and command.startswith("view")
            and header is not None
        )
        if is_view:
            path_views[path].append(s)
        step_rows = []
        for r, line in enumerate(lines):
            numbered = NUMBERED.fullmatch(line)
            code, number, line_path, inline = line, None, path, False
            if numbered:
                code, number = numbered[2] or "", _line_number(numbered[1])
            else:
                found = INLINE.match(line)
                if found and ("/" in found[1] or "." in found[1]):
                    line_path, number, code, inline = (
                        posixpath.normpath(found[1]),
                        _line_number(found[2]),
                        found[3],
                        True,
                    )
            view = bool(is_view and numbered and header is not None and r > header)
            toks = _tokens(code)
            match = _match(q, qtotal, prefix, toks)
            stripped = code.strip()
            ident = {w.lower() for w in WORD.findall(code)}
            definition = bool(HEADER.match(code.lstrip()))
            comment = bool(stripped.startswith(("#", "//", "/*", "*", '"""', "'''")))
            substantive = (
                len(stripped) >= 8 and stripped not in GENERIC and not comment
                and re.search(r"[A-Za-z_]{2}", stripped) is not None
            )
            step_rows.append(
                dict(
                    step=s, row=r, code=code, path=line_path, number=number, view=view,
                    numbered=bool(numbered), inline=inline, toks=toks, match=match,
                    lex=match[0] + 0.25 * match[5], substantive=substantive,
                    symbol=min(1.0, len(ident & task_ids) / 3.0) if toks else 0.0,
                    definition=definition, anchor=float(definition and match[0] > 0), indent=0.0,
                    gen=global_generation, pgen=generations[line_path], stale=False, scope=0.0,
                    cmd=cmd_recall, comment=comment,
                )
            )
        stack = []
        for rec in step_rows:
            if not rec["view"]:
                continue
            code = rec["code"]
            indent = len(code) - len(code.lstrip(" \t"))
            rec["indent"] = min(1.0, indent / 24.0)
            while stack and stack[-1][0] >= indent:
                stack.pop()
            if stack:
                rec["scope"] = _match(q, qtotal, prefix, _tokens(stack[-1][1]))[0]
            if rec["definition"]:
                stack.append((indent, code))
        rows.append(step_rows)
        body = text.partition("\n")[2]
        modified = (
            tool in ("file_editor", "str_replace_editor")
            and command.split(" ", 1)[0] in ("str_replace", "insert", "create", "undo_edit")
            and body.startswith(("The file ", "File created", "Last edit to "))
        )
        if modified:
            for other in list(generations):
                if _related(other, path):
                    generations[other] += 1
        elif tool == "execute_bash" and BASH_WRITE.search(command):
            global_generation += 1
    flat = [rec for step_rows in rows for rec in step_rows]
    for rec in flat:
        rec["stale"] = rec["gen"] != global_generation or rec["pgen"] != generations[rec["path"]]
    by_key = defaultdict(list)
    by_content = defaultdict(list)
    by_path = defaultdict(list)
    groups = defaultdict(list)
    for rec in flat:
        if rec["view"]:
            by_key[(rec["path"], rec["number"])].append(rec)
            by_content[rec["code"].strip()].append(rec)
            by_path[rec["path"]].append(rec)
            groups[("s", rec["step"])].append(rec)
    current_content = Counter(rec["code"].strip() for rec in flat if rec["view"] and not rec["stale"])
    rank_values = {}
    for path, group in by_path.items():
        live = [x for x in group if not x["stale"]]
        for i, rec in enumerate(sorted(live, key=lambda x: x["lex"])):
            rank_values[("p", id(rec))] = (i + 1) / len(live)
    for group in groups.values():
        for i, rec in enumerate(sorted(group, key=lambda x: x["lex"])):
            rank_values[("s", id(rec))] = (i + 1) / len(group)
    tau = max(1.0, n / 5.0)
    out = []
    for s, step_rows in enumerate(rows):
        view_lex = [rec["lex"] for rec in step_rows if rec["view"]]
        mean, std = (float(np.mean(view_lex)), float(np.std(view_lex))) if view_lex else (0.0, 1.0)
        hits = [i for i, rec in enumerate(step_rows) if rec["lex"] >= 0.12]
        lex = [rec["lex"] for rec in step_rows]
        features = np.zeros((len(step_rows), D), dtype=np.float32)
        for i, rec in enumerate(step_rows):
            path = rec["path"]
            pviews = path_views.get(path, [])
            latest = max(pviews) if pviews else s
            order_ratio = sum(1 for v in pviews if v <= s) / max(1, len(pviews))
            key_rows = by_key.get((path, rec["number"]), [])
            content_rows = by_content.get(rec["code"].strip(), [])
            near = [
                max(lex[max(0, i - radius) : i] + lex[i + 1 : i + radius + 1], default=0.0)
                for radius in (1, 2, 4)
            ]
            neighbors = lex[max(0, i - 4) : i] + lex[i + 1 : i + 5]
            dist = min((abs(j - i) for j in hits), default=99)
            base = posixpath.basename(path).lower()
            stem = base.rsplit(".", 1)[0]
            comps = [x for x in re.split(r"[/._-]", path.lower()) if len(x) >= 2]
            component_hit = sum(q.get(x, 0.0) for x in set(comps)) / qtotal
            path_recall = _match(q, qtotal, prefix, _tokens(path))[0]
            v = [
                1.0, float(rec["substantive"]), float(rec["view"]), float(rec["numbered"]),
                float(rec["inline"]), (s + 1) / n, math.exp(-(n - 1 - s) / tau), float(s == n - 1),
                i / max(1, len(step_rows) - 1),
                math.log1p(len(step_rows)) / 10.0, math.exp(-(latest - s) / tau) if pviews else 0.0,
                float(s == latest and rec["view"]), order_ratio,
                float(base in task_files or (bool(stem) and stem in task_ids)), max(component_hit, path_recall),
                rec["cmd"],
                *rec["match"], rec["symbol"],
                float(any(p in rec["code"].lower() for p in task_paths)), rec["anchor"], float(rec["definition"]),
                near[0], near[1], near[2], min(1.0, float(np.mean(neighbors)) if neighbors else 0.0),
                math.exp(-dist / 4.0), rec["scope"], rec["indent"], math.log1p(len(rec["code"])) / 8.0,
                float(bool(key_rows) and rec is key_rows[-1]), min(1.0, len(key_rows) / 4.0),
                float(current_content[rec["code"].strip()] == 1 and rec["view"] and not rec["stale"]),
                float(rec["stale"]), float(rec["view"] and not rec["stale"]), math.log1p(len(pviews)) / 4.0,
                float(bool(content_rows) and rec is not content_rows[-1]),
                float(bool(key_rows) and rec is not key_rows[-1]), float(len(content_rows) > 1),
                rank_values.get(("s", id(rec)), 0.0), rank_values.get(("p", id(rec)), 0.0),
                min(1.0, max(0.0, (rec["lex"] - mean) / (std + 0.05))), float(rec["comment"]),
            ]
            features[i] = v
        out.append(features)
    return out
