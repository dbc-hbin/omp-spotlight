"""Lifetime of the single Windows GPU worker shared by Spotlight and recall."""

import os
import secrets
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from http.server import ThreadingHTTPServer
from pathlib import Path

import gpu_worker
from backend import BACKEND
from preferred import Preferred

EFFORTS = {'low': 10, 'medium': 15, 'high': 20}


class ConfigurationError(ValueError):
    """The requested model or preferred server is invalid for this backend."""


class Server(ThreadingHTTPServer):
    allow_reuse_address = False
    daemon_threads = True
    pool = None
    parked = False
    last = None
    preferred = None

    def __init__(self, address, handler, *, backend=BACKEND):
        self.backend = backend
        self.depths = {f'{backend}-sunbeam-{level}-4bit': depth for level, depth in EFFORTS.items()}
        self.model = f'{backend}-sunbeam-medium-4bit'
        super().__init__(address, handler)

    def handle_error(self, request, client_address):
        # A short-lived OMP process can reset a keepalive socket on Windows.
        if not isinstance(sys.exception(), ConnectionError):
            super().handle_error(request, client_address)

    def issue_key(self):
        # Per-server bearer, never a cloud credential. Publish only after binding.
        directory = Path(os.environ['LOCALAPPDATA']) / f'omp-spotlight-{self.backend}'
        directory.mkdir(exist_ok=True)
        key = f'local-{self.backend}-' + secrets.token_urlsafe(32)
        self.authorization = 'Bearer ' + key
        path = directory / f'{self.server_port}.key'
        temporary = path.with_suffix(f'.{os.getpid()}.tmp')
        with temporary.open('x', encoding='ascii') as f:
            f.write(key)
        temporary.replace(path)

    def configure(self, model, address):
        if model not in self.depths:
            raise ConfigurationError(f'unsupported {self.backend} model')
        if address and (not address.isascii() or any(ord(c) < 33 or ord(c) == 127 for c in address) or '@' in address):
            raise ConfigurationError('expected a server address without credentials or whitespace')
        preferred = Preferred(address, 8791) if address else None
        if model != self.model:
            # Retire the old GPU context before loading another pack. Publish
            # the new choice only after a successful score, or restore standby.
            self.ready.clear()
            try:
                self.standby(model)
                self.warm()
                self.model = model
            finally:
                if model != self.model:
                    self.standby()
                self.ready.set()
        if address != (self.preferred.text if self.preferred else ''):
            self.preferred = preferred
            self.recent.clear()

    def standby(self, model=None):
        # Called only at startup or while holding the same slot as the HTTP handler.
        if self.pool is not None:
            self.pool.shutdown()
        self.recent = {}
        self.pool = ProcessPoolExecutor(max_workers=1)
        self.prepared = self.pool.submit(gpu_worker.prepare, self.log, self.depths[model or self.model])
        self.last = None
        self.parked = False

    def warm(self):
        self.prepared.result()
        self.pool.submit(gpu_worker.warm).result()
        self.last = time.monotonic()
        self.parked = False

    def load(self, log):
        self.log = log
        self.standby()
        self.warm()
        self.ready.set()

    def prewarm(self):
        # Overlap GPU context recreation with OMP's model turn. Repeated
        # health checks must not prevent genuinely idle workers from expiring.
        if not self.slot.acquire(False):
            return
        try:
            if self.last is None:
                self.warm()
        except BrokenProcessPool:
            self.standby()
            raise
        finally:
            self.slot.release()

    def maintain(self):
        if not self.slot.acquire(False):
            return
        try:
            if self.last is None:
                return
            quiet = time.monotonic() - self.last
            if quiet >= 45:
                # On Windows empty_cache alone can leave over a GiB in WDDM.
                self.standby()
            elif quiet >= 12 and not self.parked:
                self.recent.clear()
                self.pool.submit(gpu_worker.park).result()
                self.parked = True
        except BrokenProcessPool:
            self.standby()
        finally:
            self.slot.release()
