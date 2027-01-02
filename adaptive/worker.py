# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx==0.33.0", "numpy==2.4.6", "safetensors==0.8.0"]
# ///
# ─── How to run ───
# Invoked by adaptive/index.ts using the repository's uv environment.
"""One local SDK planning request. Never execute commands from recorded messages."""

import json
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptive.weights import load_weights
from recall.rank import _normal_pressure


def main() -> None:
    """Consume only the caller's in-memory SDK projection, not the session store."""
    import mlx.core as mx

    from adaptive.policy import Adaptive, _view_tools
    from adaptive.source import SourceModel

    model_dir = Path(sys.argv[1])
    split = sys.argv[2:] == ["--split"]
    if sys.argv[2:] and not split:
        raise SystemExit("Usage: worker.py MODEL_DIR [--split]")
    if not _normal_pressure():
        raise SystemExit("Adaptive requires Metal and normal memory pressure")

    weights = load_weights(model_dir / "adaptive" / "weights.json")
    source_design = None
    if split:
        line = sys.stdin.readline()
        if not line:
            return
        prefix = json.loads(line)
        task, steps = prefix["task"], prefix["steps"]
        source_design = SourceModel.prepare(task, steps, full=_view_tools(steps) == {"str_replace_editor"})
        ranked = sys.stdin.readline()
        if not ranked:
            return
        data = json.loads(ranked)
    else:
        data = json.load(sys.stdin)
        task, steps = data["task"], data["steps"]

    if not _normal_pressure() or not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise SystemExit("Adaptive requires Metal and normal memory pressure")
    mx.set_cache_limit(32 << 20)
    result = Adaptive(weights).plan(
        task, steps, data["plan"], data["scores"],
        source_design=source_design,
    )
    json.dump(result, sys.stdout, allow_nan=False, separators=(",", ":"))


if __name__ == "__main__":
    main()