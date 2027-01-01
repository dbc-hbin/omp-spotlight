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

    from adaptive.policy import Adaptive

    if not _normal_pressure() or not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise SystemExit("Adaptive requires Metal and normal memory pressure")
    mx.set_cache_limit(32 << 20)
    weights = load_weights(Path(sys.argv[1]) / "adaptive" / "weights.json")
    data = json.load(sys.stdin)
    result = Adaptive(weights).plan(data["task"], data["steps"], data["plan"], data["scores"])
    json.dump(result, sys.stdout, allow_nan=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
