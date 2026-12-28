# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx==0.33.0", "numpy==2.4.6", "safetensors==0.8.0", "tokenizers==0.23.3", "huggingface-hub==2.8.0"]
# ///
# ─── How to run ───
# uv run --script inference_mlx.py --file pytest.log --query "Why did this test fail?" --effort low
"""MLX port of Alexander Nicholson's Sunbeam 1 Tiny CLI and inference API.

Adapted from https://huggingface.co/alexandernicholson/sunbeam-1-tiny/blob/main/inference.py
CC BY-NC-SA 4.0: https://creativecommons.org/licenses/by-nc-sa/4.0/
"""

import argparse
from pathlib import Path
from typing import Literal, TypedDict

import mlx.core as mx

from model import EFFORTS, SUNBEAM, fetch
from sunbeam_mlx import SunbeamScorer, configure_runtime


class Prediction(TypedDict):
    effort: str
    lines: list[str]
    scores: list[float]
    evidence_probs: list[float]
    dependency_probs: list[float]
    max_evidence_prob: float


def _probabilities(values: mx.array) -> list[float]:
    return [round(p, 4) for p in values.tolist()]


class SunbeamTinyMLX:
    """Load one active exit at a time, with the same question/document API as the reference."""

    def __init__(self, model_id_or_dir: str | Path = SUNBEAM, *, quantize: bool | Literal[4, 8] = False) -> None:
        """Use BF16 by default; True retains the original 8-bit behavior."""
        if quantize is False:
            self.suffix = ""
        elif quantize is True or quantize == 8:
            self.suffix = "-8bit"
        elif quantize == 4:
            self.suffix = "-4bit"
        else:
            raise KeyError(quantize)
        self.folder = Path(model_id_or_dir)
        if str(model_id_or_dir) == SUNBEAM:
            self.folder = fetch()
        elif not self.folder.is_dir():
            raise FileNotFoundError(self.folder)
        self._engine: SunbeamScorer | None = None
        self._choice = ""

    def score(self, query: str, document: str, effort: str = "high") -> Prediction:
        """Score the full document, without the HTTP server's token windows or time budget."""
        choice = f"mlx-sunbeam-{effort}{self.suffix}"
        if effort not in EFFORTS:
            raise KeyError(effort)
        lines = document.splitlines()
        if not lines:
            return Prediction(effort=effort, lines=[], scores=[], evidence_probs=[], dependency_probs=[], max_evidence_prob=0.0)
        if self._engine is None or self._choice != choice:
            self._engine = SunbeamScorer(self.folder, choice)
            self._choice = choice
        engine = self._engine
        ev, dep, scores = engine.rank(engine.encode_lines(lines), engine.encode_query(query))
        mx.eval(ev, dep, scores)
        evidence = _probabilities(ev)
        return Prediction(effort=effort, lines=lines, scores=_probabilities(scores), evidence_probs=evidence,
                          dependency_probs=_probabilities(dep), max_evidence_prob=max(evidence))


def main() -> None:
    """Print numbered matches and folded gaps at the requested probability threshold."""
    parser = argparse.ArgumentParser(description="Sunbeam 1 Tiny MLX inference (CC BY-NC-SA 4.0)")
    parser.add_argument("--model", default=SUNBEAM, help="official model ID or local Sunbeam checkpoint directory")
    parser.add_argument("--query", required=True)
    parser.add_argument("--file", required=True, type=Path)
    parser.add_argument("--effort", choices=EFFORTS, default="high")
    parser.add_argument("--threshold", type=float, default=0.35)
    precision = parser.add_mutually_exclusive_group()
    parser.set_defaults(quantize=False)
    for bits in (4, 8):
        precision.add_argument(f"--{bits}bit", action="store_const", dest="quantize", const=bits,
                               help=f"quantize backbone weights to {bits} bits; keep FP32 readout")
    args = parser.parse_args()
    configure_runtime(four_bit=args.quantize == 4)
    document = args.file.read_text(encoding="utf-8", errors="ignore")
    out = SunbeamTinyMLX(args.model, quantize=args.quantize).score(args.query, document, args.effort)
    matches = [(i, p, line) for i, (p, line) in enumerate(zip(out["scores"], out["lines"], strict=True), 1)
               if p >= args.threshold]
    print(f"Sunbeam 1 Tiny ({args.effort}) | max_ev={out['max_evidence_prob']:.4f} | kept {len(matches)}/{len(out['lines'])} lines")
    previous = None
    for i, score, line in matches:
        if previous is not None and i > previous + 1:
            print(f"  ... ({i - previous - 1} lines folded)")
        print(f"{i:4d} [{score:.2f}] | {line}")
        previous = i


if __name__ == "__main__":
    main()
