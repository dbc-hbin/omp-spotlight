"""Keep the HTTP listener alive without retaining Metal allocations between bursts."""

import multiprocessing
import subprocess
import sys
import threading
import time
from collections.abc import Callable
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


def _serve(pipe: Connection, folder: Path, choice: str) -> None:
    """Only the private end of the parent pipe can supply work. EOF also covers parent exit."""
    from sunbeam_mlx import SunbeamScorer, configure_runtime

    configure_runtime(four_bit=True)
    scorer = SunbeamScorer(folder, choice)
    reclaim = _queue_reclaimer()
    with pipe:
        while True:
            try:
                request = pipe.recv()
            except EOFError:
                return
            try:
                result = scorer.score(*request)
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

    def score(self, items: list[str], probes: list[str], context: str = "", deadline: float | None = None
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
