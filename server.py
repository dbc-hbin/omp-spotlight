"""Local POST /v1/spotlight, compatible with omp's Spotlight client."""

import argparse
import gzip
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import zstandard

from model import DEFAULT, MODELS, SUNBEAM, fetch, local_medium
from preferred import FORWARDED, Preferred
from ranking import FIELD_CHARS, LINE_PROBE, context_of, score_search, search_documents
from sunbeam_worker import SunbeamWorker

PORT = 8791
MAX_BODY = 32 * 1024 * 1024
IDLE_EXIT_SECONDS = 30 * 60
# omp stops waiting after 5 s, so an answer later than that is for nobody and only holds up other sessions.
ANSWER_SECONDS = 5
# Most rankings take under a second, so one that starts by now can still arrive in time.
QUEUE_SECONDS = 4


def decode(body, encoding):
    if encoding == "zstd":
        with zstandard.ZstdDecompressor().stream_reader(body) as reader:
            body = reader.read(MAX_BODY + 1)
    elif encoding == "gzip":
        body = gzip.decompress(body)
    if len(body) > MAX_BODY:
        raise ValueError("body exceeds 32 MiB")
    request = json.loads(body)
    items, questions = request["items"], request["questions"]
    if not items or not all(isinstance(item, str) for item in items):
        raise ValueError("items must be a non-empty list of strings")
    if not 1 <= len(questions) <= 32:
        raise ValueError("expected 1-32 questions")
    state = request.get("state") or {}
    intent = (state.get("intent") or state.get("task") or "")[:FIELD_CHARS]
    probes = {name: question["probe"].replace("{intent}", intent or "the result") for name, question in questions.items()}
    # OMP's generic line probe does not include the user's intent. Never replace a specific question.
    query = intent.strip() if probes == {"line": LINE_PROBE} else ""
    return items, probes, context_of(state, request.get("source")), query


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def reply(self, status, payload, headers=None):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def busy(self):
        self.server.need_model.set()
        self.reply(503, {"error": self.server.progress}, {"Retry-After": "2", "X-Model": self.server.choice})

    def preferred(self):
        """None for a forwarded request, so two servers never pass one back and forth."""
        return None if self.headers.get(FORWARDED) else self.server.preferred

    def may_control(self):
        # The custom header and Host check keep web pages from controlling the server.
        host = self.headers.get("Host", "").split(":")[0]
        return self.client_address[0] == "127.0.0.1" and host in ("127.0.0.1", "localhost") and self.headers.get("X-Local-Spotlight")

    def do_GET(self):
        if self.path != "/v1/spotlight":
            return self.reply(404, {"error": "not_found"})
        preferred = self.preferred()
        via = preferred.host if preferred and preferred.up() else None
        if not via and self.server.scorer is None:
            return self.busy()
        self.send_response(204)
        self.send_header("X-Model", self.server.choice)
        if via:
            self.send_header("X-Served-By", via)
        self.end_headers()

    def do_POST(self):
        arrived = time.monotonic()
        if self.path == "/shutdown" and self.may_control() and not self.server.shared:
            self.reply(200, {})
            self.wfile.flush()
            os._exit(0)
        length = int(self.headers.get("Content-Length", 0))
        if length < 0:
            self.close_connection = True
            return self.reply(400, {"error": "bad_request", "message": "Content-Length must be non-negative"})
        if self.path == "/prefer" and self.may_control() and length <= FIELD_CHARS:
            try:
                self.server.prefer(json.loads(self.rfile.read(length)))
            except ValueError as error:
                return self.reply(400, {"error": "bad_request", "message": str(error)})
            return self.reply(200, {})
        if self.path != "/v1/spotlight" or length > MAX_BODY:
            self.close_connection = True
            return self.reply(*((404, {"error": "not_found"}) if length <= MAX_BODY else (413, {"error": "payload_too_large"})))
        body = self.rfile.read(length)
        try:
            items, probes, context, query = decode(body, self.headers.get("Content-Encoding"))
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError, OSError, zstandard.ZstdError) as error:
            return self.reply(400, {"error": "bad_request", "message": str(error)})
        self.server.last_used = time.monotonic()
        preferred = self.preferred()
        if preferred:
            began = time.perf_counter()
            try:
                answer = preferred.rank(body, self.headers.get("Content-Encoding"))
            except TimeoutError:
                return self.reply(503, {"error": "busy"})
            if answer is not None:
                print(f"{len(items)} items, {len(probes)} questions, forwarded, {(time.perf_counter() - began) * 1000:.0f} ms", flush=True)
                return self.reply(200, answer)
        if self.server.scorer is None:
            return self.busy()
        if not self.server.slots.acquire(timeout=max(0, arrived + QUEUE_SECONDS - time.monotonic())):
            print(f"busy: dropped {len(items)} items", flush=True)
            return self.reply(503, {"error": "busy"}, {"Retry-After": "2"})
        try:
            began = time.perf_counter()
            score = self.server.scorer.score
            deadline = arrived + ANSWER_SECONDS
            documents = search_documents(items) if query else []
            if documents:
                scores, tokens = score_search(score, documents, query, deadline)
            else:
                scores, tokens = score(items, list(probes.values()), context, deadline)
        except TimeoutError as error:
            print(f"too slow: dropped {len(items)} items, {error}, {(time.perf_counter() - began) * 1000:.0f} ms", flush=True)
            return self.reply(503, {"error": "too_slow"})
        except ChildProcessError as error:
            print(f"failed: {error}", flush=True)
            return self.reply(503, {"error": "worker_failed"})
        finally:
            self.server.slots.release()
        answers = {name: {"scores": values} for name, values in zip(probes, scores)}
        print(f"{len(items)} items, {len(probes)} questions, {tokens} tokens, {(time.perf_counter() - began) * 1000:.0f} ms", flush=True)
        self.reply(200, {"model": SUNBEAM, "answers": answers, "usage": {"input_tokens": tokens}})

    def log_message(self, *args):
        pass


class Server(ThreadingHTTPServer):
    # On Windows, address reuse would let two servers share the port.
    allow_reuse_address = os.name != "nt"
    daemon_threads = True
    scorer = None
    choice = None
    progress = "loading"
    preferred = None
    shared = False
    last_used = 0

    def report(self, text):
        self.progress = text

    def prefer(self, text):
        if text != (self.preferred and self.preferred.text):
            self.preferred = Preferred(text, PORT) if text else None

    def idle(self):
        return not self.shared and time.monotonic() - self.last_used > IDLE_EXIT_SECONDS

    def handle_error(self, request, client_address):
        if not isinstance(sys.exception(), ConnectionError):
            super().handle_error(request, client_address)


def main(model: str, host: str = "127.0.0.1", prefer: str | None = None) -> None:
    try:
        server = Server((host, PORT), Handler)
    except OSError:
        sys.exit(f"port {PORT} is taken: already running")
    server.choice = model
    server.slots = threading.BoundedSemaphore(1)
    server.need_model = threading.Event()
    server.shared = host != "127.0.0.1"
    server.last_used = time.monotonic()
    server.prefer(prefer)
    if not prefer:
        server.need_model.set()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    folder = local_medium(model) or fetch(server.report)
    # The preferred machine may do all the work, so GPU memory is taken only when this one has to.
    while not server.need_model.wait(30):
        if server.idle():
            return
    worker = SunbeamWorker(folder, model)
    worker.score(["warm", "up"], ["ready?"])
    server.last_used = time.monotonic()
    server.scorer = worker
    print(f"ready on http://127.0.0.1:{PORT}/v1/spotlight", flush=True)
    worker.serve_until_idle(server.slots, server.idle)


if __name__ == "__main__":
    options = argparse.ArgumentParser()
    options.add_argument("--model", choices=MODELS, default=DEFAULT)
    options.add_argument("--host", default="127.0.0.1", help="0.0.0.0 serves other machines and never exits when idle")
    options.add_argument("--prefer", help="address of a server to use while it answers")
    main(**vars(options.parse_args()))
