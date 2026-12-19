# SPDX-License-Identifier: Apache-2.0
"""One bounded HTTP/1.x request per connection. No proxy, CORS or control API."""
from __future__ import annotations

import json
import re
import socket
import socketserver
import threading
import time
import uuid
from http import HTTPStatus

from .nano_codec import Codec, Fields, InputError, Json, Reply
from .nano_request import MODEL, Generation, parse
from .nano_worker import Gone, Refused, Turn, Worker, WorkerError

LOOPBACK = "127.0.0.1"
CHAT = "/v1/chat/completions"
HEAD_LIMIT = 32 << 10
RequestSocket = socket.socket | tuple[bytes, socket.socket]


def _headers(head: bytes, port: int) -> tuple[str, str, int]:
    first, *lines = head.decode("ascii").split("\r\n")
    start = re.fullmatch(r"([A-Z]+) (/[\x21-\x7e]*) HTTP/1\.[01]", first)
    if not start or len(lines) > 100:
        raise InputError("invalid request")
    method, path = start.groups()
    headers: dict[str, str] = {}
    for line in lines:
        pair = re.fullmatch(r"([A-Za-z0-9-]+):([\t -~]*)", line)
        if not pair:
            raise InputError("invalid header")
        name = pair[1].lower()
        if name in headers:
            raise InputError("duplicate header")
        if (name in ("forwarded", "via", "x-real-ip", "proxy-connection")
                or name.startswith(("x-forwarded-", "x-original-", "cf-"))):
            raise InputError("proxy not allowed", 403)
        headers[name] = pair[2].strip().lower()
    host = headers.get("host")
    if (host not in (f"{LOOPBACK}:{port}", f"localhost:{port}")
            or headers.get("origin", f"http://{host}") != f"http://{host}"
            or headers.get("sec-fetch-site", "none") not in ("same-origin", "none")):
        raise InputError("forbidden origin", 403)
    if headers.keys() & {"transfer-encoding", "content-encoding", "expect", "upgrade", "trailer"}:
        raise InputError("unsupported HTTP framing")
    if method == "POST" and "content-length" not in headers:
        raise InputError("length required", 411)
    length = headers.get("content-length", "0")
    if not re.fullmatch(r"[0-9]{1,10}", length):
        raise InputError("invalid content length")
    if method == "GET" and int(length):
        raise InputError("unexpected body")
    if method == "POST" and not re.fullmatch(
            r'application/json(?:\s*;\s*charset=(?:utf-8|"utf-8"))?', headers.get("content-type", "")):
        raise InputError("expected application/json", 415)
    return method, path, int(length)


def _json(data: Fields) -> bytes:
    return json.dumps(data, allow_nan=False, separators=(",", ":")).encode("ascii")


class Server(socketserver.ThreadingTCPServer):
    def __init__(self, port: int, worker: Worker, codec: Codec):
        self.worker = worker
        self.codec = codec
        self.admission = threading.Lock()
        self.slots = threading.BoundedSemaphore(8)
        super().__init__((LOOPBACK, port), Handler)

    def process_request(self, request: RequestSocket, client_address: tuple[str, int]) -> None:
        if not isinstance(request, socket.socket):
            raise TypeError("TCP socket required")
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        super().process_request(request, client_address)

    def process_request_thread(self, request: RequestSocket, client_address: tuple[str, int]) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()

    def server_close(self) -> None:
        self.worker.stopping.set()
        super().server_close()  # join the handlers before closing the pipes


class Handler(socketserver.BaseRequestHandler):
    request: socket.socket
    streaming = False

    @property
    def app(self) -> Server:
        if not isinstance(self.server, Server):
            raise TypeError("Nano server required")
        return self.server

    def _recv(self, end: float, size: int) -> bytes:
        left = end - time.monotonic()
        if left <= 0:
            raise InputError("request timeout", 408)
        self.request.settimeout(left)
        try:
            data = self.request.recv(min(size, 65536))
        except TimeoutError as exc:
            raise InputError("request timeout", 408) from exc
        if not data:
            raise InputError("incomplete request")
        return data

    def _read(self) -> tuple[str, str, bytes]:
        end = time.monotonic() + 15
        buf = bytearray()
        while b"\r\n\r\n" not in buf:
            if len(buf) >= HEAD_LIMIT:
                raise InputError("headers too large", 431)
            buf.extend(self._recv(end, HEAD_LIMIT - len(buf)))
        head, _, body = buf.partition(b"\r\n\r\n")
        method, path, size = _headers(bytes(head), self.app.server_address[1])
        if size > (12 if self.app.worker.policy.vision else 1) << 20:
            raise InputError("request too large", 413)
        if len(body) > size:
            raise InputError("unexpected extra data")
        while len(body) < size:
            body.extend(self._recv(end, size - len(body)))
        return method, path, bytes(body)

    def _send(self, data: bytes) -> None:
        self.request.settimeout(3)
        self.request.sendall(data)

    def _start(self, code: int, size: int | None) -> None:
        framing = ("Content-Type: text/event-stream; charset=utf-8" if size is None
                   else f"Content-Type: application/json\r\nContent-Length: {size}")
        self._send((
            f"HTTP/1.1 {code} {HTTPStatus(code).phrase}\r\n{framing}\r\n"
            "Connection: close\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n"
            "X-Frame-Options: DENY\r\nContent-Security-Policy: default-src 'none'; frame-ancestors 'none'\r\n\r\n"
        ).encode("ascii"))

    def _respond(self, code: int, data: Fields) -> None:
        payload = _json(data)
        if self.streaming:
            self._send(b"data: " + payload + b"\n\n")
            return
        self._start(code, len(payload))
        self._send(payload)

    def handle(self) -> None:
        try:
            try:
                self._dispatch()
                return
            except InputError as exc:
                code, message = exc.status, str(exc)
            except (ValueError, RecursionError, OverflowError):
                code, message = 400, "invalid input"
            except Refused:
                code, message = 400, "generation refused"
            except WorkerError:
                code, message = 502, "worker failure"
            self._respond(code, {"error": {"message": message, "code": code}})
            if self.streaming:
                self._send(b"data: [DONE]\n\n")
        except (Gone, OSError):
            return  # The connection is already lost.

    def _dispatch(self) -> None:
        method, path, body = self._read()
        worker = self.app.worker
        if not worker.alive():
            raise InputError("worker unavailable", 503)
        if method == "GET" and path == "/health":
            self._respond(200, {"status": "ok", "model": MODEL,
                                "max_context_tokens": worker.policy.context})
            return
        if method == "GET" and path == "/v1/models":
            self._respond(200, {"object": "list", "data": [
                {"object": "model", "id": MODEL, "created": 0, "owned_by": "local"}]})
            return
        if method != "POST" or path != CHAT:
            raise InputError("not found", 404)
        if not self.app.admission.acquire(blocking=False):
            raise InputError("worker busy", 503)
        try:
            if not worker.alive():
                raise InputError("worker unavailable", 503)
            self._chat(parse(body, self.app.codec, worker.policy))
        finally:
            self.app.admission.release()

    def _chat(self, request: Generation) -> None:
        reply = Reply(self.app.codec, request.tools)
        base: Fields = {"id": "chatcmpl-" + uuid.uuid4().hex, "created": int(time.time()),
                        "model": MODEL, "object": "chat.completion.chunk"}

        def chunk(delta: Fields, finish: str | None = None) -> None:
            choices: list[Json] = [{"index": 0, "delta": delta, "finish_reason": finish}]
            self._respond(200, {**base, "choices": choices})

        def emit(token: int | None) -> None:
            for delta in reply.decode(token):
                if request.stream:
                    chunk(delta)

        if request.stream:
            self._start(200, None)
            self.streaming = True
            chunk({"role": "assistant"})
        result = self.app.worker.run(Turn(request, self.request, emit))
        emit(None)
        usage: Fields = {"prompt_tokens": result.prompt, "completion_tokens": result.generated,
                         "total_tokens": result.prompt + result.generated}
        reason = "tool_calls" if reply.calls else result.reason
        if request.stream:
            chunk({}, reason)
            if request.include_usage:
                self._respond(200, {**base, "choices": [], "usage": usage})
            self._send(b"data: [DONE]\n\n")
        else:
            self._respond(200, {**base, "object": "chat.completion", "usage": usage,
                                "choices": [{"index": 0, "message": reply.message(),
                                             "finish_reason": reason}]})
