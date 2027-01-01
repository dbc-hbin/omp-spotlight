"""Keep the HTTP listener alive without retaining Metal allocations between bursts."""

import multiprocessing
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from copy import copy
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Final

IDLE_SECONDS: Final = 60
# Leave about 4.4 MB for reply serialization below the 161.7 MB footprint target.
QUEUE_RELEASE_BYTES: Final = 150 * 1024**2


def _queue_reclaimer() -> Callable[[], None]:
    """Drop Metal queues under memory pressure, not the reusable document."""
    import ctypes
    import os

    import mlx.core as mx

    usage = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage
    usage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    usage.restype = ctypes.c_int
    # macOS rusage_info_v0: a 16-byte UUID, then ten uint64s. The eighth
    # counter is ri_phys_footprint, including graphics outside MLX's cache.
    info = (ctypes.c_uint64 * 12)()
    pid = os.getpid()

    def reclaim() -> None:
        if usage(pid, 0, ctypes.byref(info)) == 0 and info[9] > QUEUE_RELEASE_BYTES:
            # Only this single-threaded child owns these streams. MLX 0.33
            # clears both encoders but leaves the default stream IDs stale.
            mx.clear_streams()
            mx.set_default_stream(mx.new_stream(mx.gpu))
            mx.set_default_stream(mx.new_stream(mx.cpu))

    return reclaim


def _adapters(scorer, head_path: Path, filename: str):
    """Load only the query-side projections trained with this exact Medium readout."""
    import hashlib

    import mlx.core as mx

    from model import DEFAULT, REVISION
    from sunbeam_mlx import adapter_shapes

    path = head_path.with_name(filename)
    weights, meta = mx.load(str(path), return_metadata=True)
    if (meta.get("model") != DEFAULT or meta.get("revision") != REVISION
            or meta.get("head_sha256") != hashlib.sha256(head_path.read_bytes()).hexdigest()):
        raise ValueError("Spotlight LoRA does not match the backbone and readout")
    shapes = adapter_shapes(scorer.model)
    if weights.keys() != shapes.keys() or any(
        v.shape != shapes[k] or v.dtype != mx.float32 for k, v in weights.items()
    ):
        raise ValueError("Invalid Spotlight LoRA projections")
    if not mx.all(mx.stack([mx.all(mx.isfinite(v)) for v in weights.values()])).item():
        raise ValueError("Nonfinite Spotlight LoRA weights")
    return weights


def _ranking_score(scorer, choice: str) -> Callable:
    """Share the quantized backbone, tokenizer and document cache across readouts."""
    from model import DEFAULT, REVISION

    if choice != DEFAULT:
        return scorer.score

    import mlx.core as mx

    from ranking import readout_profile
    from sunbeam_readout import ReadoutHead

    path = Path(__file__).with_name("spotlight_medium.safetensors")
    learned, meta = mx.load(str(path), return_metadata=True)
    original = scorer.head.weights
    if meta.get("revision") != REVISION or meta.get("model") != choice:
        raise ValueError("Spotlight readout does not match the backbone")
    if learned.keys() != {k for k in original if not k.startswith("idx_")} or any(
        v.shape != original[k].shape or v.dtype != mx.float32 for k, v in learned.items()
    ):
        raise ValueError("Invalid Spotlight readout parameters")

    profiles = {"base": scorer.score}
    search = _adapters(scorer, path, "spotlight_multifile.safetensors")
    for name, strength in (("text", 1.0), ("search", 0.5), ("quantity", 0.0)):
        # Blend once at startup, never by running two inferences per request.
        branch = copy(scorer)
        if strength:
            params = learned if strength == 1 else {
                k: original[k] + strength * (v - original[k]) for k, v in learned.items()
            }
            branch.head = ReadoutHead({**original, **params})
        if name == "text":
            branch.adapters = _adapters(branch, path, "spotlight_backbone.safetensors")
        else:
            if name == "search":
                profiles["single"] = copy(branch).score
            # One adapter shared by both file-ranking heads. Only scale B;
            # the document prefix and the generic line ranker are unchanged.
            gain = 0.5 if name == "quantity" else 0.25
            branch.adapters = {k: v * gain if k.endswith(".b") else v for k, v in search.items()}
        mx.eval(branch.head.weights, branch.adapters)
        profiles[name] = branch.score

    def score(items, probes, context, deadline):
        rank = profiles[readout_profile(items, probes, context)]
        scores, tokens = rank(items, probes, context or "", deadline)
        if (probes == ["The source file that implements this is `"] and context
                and context.endswith("\nCommand: git ls-files")):
            from sunbeam_files import rerank_files

            task = context.removesuffix("\nCommand: git ls-files").removeprefix("Task: ")
            query = task.removeprefix("Find the source files in this repository that implement the following.\n\n")
            scores[0] = rerank_files(items, query, scores[0])
        return scores, tokens

    return score


def _serve(pipe: Connection, folder: Path, choice: str) -> None:
    """Only the private end of the parent pipe can supply work. EOF also covers parent exit."""
    from concurrent.futures import ThreadPoolExecutor

    from sunbeam_tokenizer import CompactTokenizer

    # Hash the tokenizer and its index while the main thread imports MLX.
    # Join before serving; no background thread owns Metal or survives startup.
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(CompactTokenizer, folder) if choice.endswith("-4bit") else None
        from sunbeam_mlx import SunbeamScorer, configure_runtime

        configure_runtime(four_bit=True)
        scorer = SunbeamScorer(folder, choice, load_bpe=pending.result if pending is not None else None)
    score = _ranking_score(scorer, choice)
    reclaim = _queue_reclaimer()
    with pipe:
        while True:
            try:
                request = pipe.recv()
            except EOFError:
                return
            try:
                result = score(*request)
            except TimeoutError as error:
                result = error
            else:
                reclaim()
            pipe.send(result)
            del request, result


class SunbeamWorker:
    """The server's single scoring slot serializes calls and idle eviction."""

    def __init__(self, folder: Path, choice: str) -> None:
        self.folder = folder
        self.choice = choice
        self.process: subprocess.Popen | None = None
        self.pipe: Connection | None = None
        self.last_finished = time.monotonic()

    def close(self) -> None:
        """Release both the MLX runtime and the weights, not just the allocator cache."""
        if self.pipe is not None:
            self.pipe.close()
            self.pipe = None
        if self.process is not None:
            self.process.wait()
            self.process = None

    def serve_until_idle(self, slot: threading.BoundedSemaphore, idle: Callable[[], bool]) -> None:
        """Reap the model between bursts, never between send and recv on the scoring pipe."""
        while not idle():
            time.sleep(5)
            if self.process is not None and slot.acquire(blocking=False):
                try:
                    if time.monotonic() - self.last_finished >= IDLE_SECONDS:
                        self.close()
                finally:
                    slot.release()
        with slot:
            self.close()

    def _start(self) -> Connection:
        # Boot only the scorer. multiprocessing.spawn also imports the HTTP
        # entry point and starts a resource tracker for an otherwise private pipe.
        parent, child = multiprocessing.Pipe()
        with child:
            fd = child.fileno()
            self.process = subprocess.Popen(
                [sys.executable, "-c", "from sunbeam_worker import _run_child; _run_child()",
                 str(fd), str(self.folder.absolute()), self.choice],
                cwd=Path(__file__).resolve().parent, pass_fds=(fd,),
            )
        return parent

    def score(self, items: list[str], probes: list[str], context: str | None = "", deadline: float | None = None
              ) -> tuple[list[list[float]], int]:
        """The request's original deadline includes reloading after inactivity."""
        if self.pipe is None:
            self.pipe = self._start()
        try:
            self.pipe.send((items, probes, context, deadline))
            result = self.pipe.recv()
        except (EOFError, BrokenPipeError, ConnectionResetError) as error:
            self.close()
            raise ChildProcessError("Sunbeam inference worker exited") from error
        finally:
            self.last_finished = time.monotonic()
        if isinstance(result, TimeoutError):
            raise result
        return result


def _run_child() -> None:
    fd, folder, choice = sys.argv[1:]
    _serve(Connection(int(fd)), Path(folder), choice)
