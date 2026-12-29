"""Loopback /v1/spotlight for the OMP Windows client (v0.2.1 protocol)."""
import argparse
import gzip
import hashlib
import io
import json
import os
import secrets
import sys
import threading
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import zstandard

import gpu_worker
from model import SUNBEAM
from ranking import FIELD_CHARS, LINE_PROBE, context_of

MAX_BODY = 32 * 1024**2
MODEL = 'rocm-sunbeam-medium-4bit'


def decode(body, encoding):
    if encoding not in (None, "identity", "gzip", "zstd"):
        raise ValueError("unsupported encoding")
    if encoding == "zstd":
        with zstandard.ZstdDecompressor().stream_reader(body) as reader:
            body = reader.read(MAX_BODY + 1)
    elif encoding == "gzip":
        with gzip.GzipFile(fileobj=io.BytesIO(body)) as reader:
            body = reader.read(MAX_BODY + 1)
    if len(body) > MAX_BODY:
        raise ValueError("body exceeds 32 MiB")
    request = json.loads(body)
    items, questions = request["items"], request["questions"]
    if not isinstance(items, list) or not items or not all(isinstance(item, str) for item in items):
        raise ValueError("items must be a non-empty list of strings")
    if not isinstance(questions, dict) or not 1 <= len(questions) <= 32:
        raise ValueError("expected 1-32 questions")
    state = request.get("state") or {}
    intent = (state.get("intent") or state.get("task") or "")[:FIELD_CHARS]
    probes = {name: question["probe"].replace("{intent}", intent or "the result") for name, question in questions.items()}
    if not all(isinstance(q, str) for q in probes.values()):
        raise ValueError("expected string probes")
    # OMP's generic line probe does not include the user's intent. Never replace a specific question.
    query = intent.strip() if probes == {"line": LINE_PROBE} else ""
    return items, probes, context_of(state, request.get("source")), query


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def reply(self, status, payload, headers=None):
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(status)
        if self.close_connection:
            self.send_header("Connection", "close")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def authorized(self):
        value = self.headers.get('Authorization', '')
        return value.isascii() and secrets.compare_digest(value, self.server.authorization)

    def do_GET(self):
        if self.path != '/v1/spotlight':
            return self.reply(404, {'error': 'not_found'})
        if not self.server.ready.is_set():
            return self.reply(503, {'error': 'loading'}, {'Retry-After': '1', 'X-Model': MODEL})
        if (self.headers.get('X-Local-Spotlight') == 'warm' and self.authorized()
                and self.headers.get('Host') == f'127.0.0.1:{self.server.server_port}'):
            self.server.prewarm()
        self.send_response(204)
        self.send_header('X-Model', MODEL)
        self.end_headers()

    def do_POST(self):
        arrived = time.monotonic()
        self.close_connection = True
        length = self.headers.get('Content-Length', '0')
        if (self.headers.get('Transfer-Encoding') or len(self.headers.get_all('Content-Length', [])) != 1
                or not length.isascii() or not length.isdigit() or len(length) > 12):
            return self.reply(400, {'error': 'bad_request'})
        if self.path != '/v1/spotlight':
            return self.reply(404, {'error': 'not_found'})
        if not self.authorized():
            return self.reply(401, {'error': 'unauthorized'}, {'WWW-Authenticate': 'Bearer'})
        if int(length) > MAX_BODY:
            return self.reply(413, {'error': 'payload_too_large'})
        if not self.server.ready.is_set():
            return self.reply(503, {'error': 'loading'}, {'Retry-After': '1'})
        self.close_connection = self.headers.get('Connection', '').lower() == 'close'
        self.connection.settimeout(10)
        try:
            body = self.rfile.read(int(length))
            encoding = self.headers.get('Content-Encoding')
            # Only authenticated, byte-identical POSTs from this worker generation.
            key = (encoding, hashlib.sha256(body).digest())
            saved = self.server.recent.get(key)
            if saved is not None:
                return self.reply(200, saved)
            args = decode(body, encoding)
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError, OSError, EOFError, zlib.error, zstandard.ZstdError) as e:
            return self.reply(400, {'error': 'bad_request', 'message': str(e)})
        if not self.server.slot.acquire(timeout=max(0, arrived + 4 - time.monotonic())):
            return self.reply(503, {'error': 'busy'})
        try:
            answers, tokens = self.server.pool.submit(gpu_worker.rank, *args, arrived + 5).result()
            data = json.dumps({'model': SUNBEAM, 'answers': answers, 'usage': {'input_tokens': tokens}}, allow_nan=False).encode()
            if len(data) <= 65536:
                if len(self.server.recent) >= 16:
                    del self.server.recent[next(iter(self.server.recent))]
                self.server.recent[key] = data
        except TimeoutError:
            return self.reply(503, {'error': 'too_slow'})
        except (MemoryError, BrokenProcessPool) as error:
            self.server.standby()
            reason = 'gpu_memory' if isinstance(error, MemoryError) else 'worker_failed'
            return self.reply(503, {'error': reason})
        finally:
            self.server.last = time.monotonic()
            self.server.parked = False
            self.server.slot.release()
        self.reply(200, data)

    def log_message(self, *args):
        pass


class Server(ThreadingHTTPServer):
    allow_reuse_address = False
    daemon_threads = True
    pool = None
    parked = False
    last = None

    def handle_error(self, request, client_address):
        # A short-lived OMP process can reset a keepalive socket on Windows.
        if not isinstance(sys.exception(), ConnectionError):
            super().handle_error(request, client_address)

    def issue_key(self):
        # Per-server bearer, never a cloud credential. Publish only after binding.
        directory = Path(os.environ['LOCALAPPDATA']) / 'omp-spotlight-rocm'
        directory.mkdir(exist_ok=True)
        key = 'local-rocm-' + secrets.token_urlsafe(32)
        self.authorization = 'Bearer ' + key
        path = directory / f'{self.server_port}.key'
        temporary = path.with_suffix(f'.{os.getpid()}.tmp')
        with temporary.open('x', encoding='ascii') as f:
            f.write(key)
        temporary.replace(path)

    def standby(self):
        # Called only at startup or while holding the same slot as the HTTP handler.
        if self.pool is not None:
            self.pool.shutdown()
        self.recent = {}
        self.pool = ProcessPoolExecutor(max_workers=1)
        self.prepared = self.pool.submit(gpu_worker.prepare, self.log)
        self.last = None

    def load(self, log):
        self.log = log
        self.standby()
        self.prepared.result()
        self.pool.submit(gpu_worker.warm).result()
        self.last = time.monotonic()
        self.ready.set()

    def prewarm(self):
        # Overlap ROCm context recreation with OMP's model turn. Repeated
        # health checks must not prevent genuinely idle workers from expiring.
        if not self.slot.acquire(False):
            return
        try:
            if self.last is None:
                self.pool.submit(gpu_worker.warm).result()
                self.last = time.monotonic()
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


def main(port, log):
    # Bind before starting HIP so concurrent OMP startups share one GPU worker.
    with Server(('127.0.0.1', port), Handler) as server:
        server.issue_key()
        server.ready = threading.Event()
        server.slot = threading.Lock()
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            server.load(log)
            while thread.is_alive():
                thread.join(2)
                server.maintain()
        finally:
            if server.pool:
                server.pool.shutdown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8791)
    parser.add_argument('--log', action='store_true')
    options = parser.parse_args()
    if options.log:
        sys.stdout = sys.stderr = Path(__file__).with_name('server.log').open('a', encoding='utf-8', buffering=1)
    main(options.port, options.log)
