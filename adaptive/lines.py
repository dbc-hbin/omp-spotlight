"""Line window features preceding a future edit (numpy + stdlib only)."""

import math
import re
from typing import Final

import numpy as np

from .clues import clues

numbered: Final = re.compile(r"^ *(\d+)[ \t](.*)$")


def windows(task: str, steps: list[dict]) -> list[np.ndarray]:
    """Return float32 (len(lines), 54) matrices in step order."""
    matrices = clues(task, steps)
    later = set()
    out = []
    for step, x in reversed(list(zip(steps, matrices, strict=True))):
        lines = step["text"].split("\n")
        assert len(x) == len(lines) and np.isfinite(x).all()
        view = step["command"].startswith("view ")
        path = step["command"][5:].split(" [")[0].removeprefix("./")
        extra = []
        for line in lines:
            match = numbered.match(line) if view else None
            body = match[2].strip() if match else ""
            key = (path, match[1], body) if match else None
            duplicate = key in later
            if key:
                later.add(key)
            hascode = bool(re.search("[a-zA-Z_]", body))
            comment = body.startswith(("#", "//", "*", "/*", '"""', "'''"))
            substantial = hascode and len(body) > 6 and not comment
            extra.append(
                [
                    bool(match),
                    duplicate,
                    hascode,
                    comment,
                    substantial,
                    math.log1p(len(body)),
                    bool(re.search(r"[=:()]", body)),
                ]
            )
        out.append(np.column_stack((x, np.asarray(extra, "f"))).astype("f"))
    return out[::-1]
