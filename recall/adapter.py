"""Shared request and checkpoint contract for the MLX and Windows recall workers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

from model import DEFAULT, REVISION

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

Domain = Literal["code", "search"]
MAX_BYTES: Final = 128 << 10
_JOINT: Final = {
    "code": "540d8c9e38d82062ca8be690fba2d830bcc8df86075a4aafafceaec693eca86e",
    "search": "8880087d19019b8403b184aa47d40617969dfa7f6f7127a4b89b5b6caed9933c",
}
_STABLE: Final = "c020a535c9de6e4daf93168d74ce9d94993cd5947aedcf9059a926bf2d359754"


class RecallInputError(ValueError):
    """A recall request is outside the bounded line-ranking contract."""


class AdapterError(ValueError):
    """The installed recall adapter is not the approved Medium checkpoint."""


def parse_request(data: bytes) -> tuple[Domain, str, list[str]]:
    if len(data) > MAX_BYTES:
        raise RecallInputError("Oversized recall request")
    payload = json.loads(data.decode())
    if not isinstance(payload, dict):
        raise RecallInputError("Expected a recall request")
    domain, query, lines = payload.get("domain"), payload.get("query"), payload.get("lines")
    if domain != "code" and domain != "search":
        raise RecallInputError("Unknown recall domain")
    if not isinstance(query, str) or not query.strip() or len(query) > 1000:
        raise RecallInputError("Invalid recall query")
    if not isinstance(lines, list) or not 1 <= len(lines) <= 64:
        raise RecallInputError("Expected 1–64 recall candidates")
    if not all(isinstance(s, str) and s.strip() and len(s) <= 512 for s in lines) or sum(map(len, lines)) > 8192:
        raise RecallInputError("Invalid recall candidates")
    return domain, query, lines


def joint_path(domain: Domain) -> Path:
    if domain not in _JOINT:
        raise AdapterError("Unknown recall adapter")
    path = Path(__file__).with_name(f"{domain}.safetensors")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != _JOINT[domain]:
            raise AdapterError(f"Recall adapter digest mismatch: {domain}")
    return path


def verify_metadata(domain: Domain, metadata: dict[str, str] | None) -> None:
    if metadata != {"domain": domain, "model": DEFAULT, "revision": REVISION, "rank": "8",
                    "schema": "separated-v1", "stable": _STABLE}:
        raise AdapterError(f"Recall adapter identity mismatch: {domain}")


def load_joint(domain: Domain) -> tuple[dict[str, NDArray[np.float32]], NDArray[np.float32]]:
    """Check all sizes before native kernels can access the training tensors."""
    import numpy as np
    from safetensors import safe_open

    shapes = {"readout": (24,)}
    for layer, width in ((9, 512), (12, 256), (14, 512)):
        for projection in ("q", "v") if layer != 14 else ("q",):
            key = f"{layer}.{projection}"
            shapes[f"{key}.a"] = (1536, 8)
            shapes[f"{key}.b"] = (8, width * (8 if projection == "q" else 1))
    with safe_open(joint_path(domain), framework="np") as source:
        verify_metadata(domain, source.metadata())
        if set(source.keys()) != shapes.keys():
            raise AdapterError("Unexpected recall tensor names")
        factors = {name: source.get_tensor(name) for name in shapes}
    for name, value in factors.items():
        if value.shape != shapes[name] or value.dtype != np.float32 or not np.isfinite(value).all():
            raise AdapterError(f"Invalid recall tensor: {name}")
    correction = factors.pop("readout")
    return factors, correction
