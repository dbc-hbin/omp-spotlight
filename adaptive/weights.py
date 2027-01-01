"""Load the numeric-only Adaptive checkpoint from the published Medium pack."""

import hashlib
import json
from pathlib import Path
from typing import Final

WEIGHTS_SHA256: Final = "962605954d68fb43f7ae8758efecd6d88cd3479938a49a0dd7ad5fd691ff5b9e"
Parameter = float | list[float] | list[list[float]]


class CheckpointMismatch(ValueError):
    """The checkpoint does not match the feature order in this runtime."""


def load_weights(path: Path) -> dict[str, dict[str, Parameter]]:
    """Check the complete schema, feature order and values by pinned digest."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != WEIGHTS_SHA256:
        raise CheckpointMismatch(f"Expected Adaptive v1 weights at {path}")
    return json.loads(raw)["heads"]
