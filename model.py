"""Sunbeam checkpoint shared by the local ranking server and standalone CLI."""

from collections.abc import Callable
from pathlib import Path
from typing import Final

SUNBEAM: Final = "alexandernicholson/sunbeam-1-tiny"
REVISION: Final = "a6d6fd088b6dd351fcf74deec42318e86d4e2c72"
EFFORTS: Final = ("low", "medium", "high")
MODELS: Final = tuple(f"mlx-sunbeam-{level}-4bit" for level in EFFORTS)
DEFAULT: Final = "mlx-sunbeam-medium-4bit"
MEDIUM_PACK: Final = Path(__file__).resolve().with_name("medium-g32")
_COMMON: Final = ("sunbeam_config.json", "tokenizer.json", "sunbeam_heads.safetensors")
_FILES: Final = (
    *_COMMON,
    "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
)


def local_medium(choice: str) -> Path | None:
    """Only an absent pack permits falling back to the original Medium checkpoint."""
    if choice != DEFAULT:
        return None
    try:
        MEDIUM_PACK.lstat()
    except FileNotFoundError:
        return None
    for name in (*_COMMON, "model.safetensors", "embed_tokens.weight", "embed_tokens_per_layer.weight"):
        path = MEDIUM_PACK / name
        if not path.is_file():
            raise FileNotFoundError(f"Incomplete Medium pack: missing {path}")
    return MEDIUM_PACK


def fetch(report: Callable[[str], None] | None = None) -> Path:
    """Download only missing files and report progress to the server during startup."""
    from huggingface_hub import hf_hub_download
    from tqdm import tqdm

    class Progress(tqdm):
        def __init__(self, *args, **options):
            options.pop("name", None)
            super().__init__(*args, **options)
            self.done = self.initial

        def update(self, n=1):
            self.done += n or 0
            if report and self.total:
                report(f"downloading model {min(100, int(100 * self.done / self.total))}%")
            return super().update(n)

    for name in _FILES:
        path = hf_hub_download(SUNBEAM, name, revision=REVISION, tqdm_class=Progress)
    if report:
        report("loading")
    return Path(path).parent
