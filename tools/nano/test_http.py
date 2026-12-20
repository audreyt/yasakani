# SPDX-License-Identifier: Apache-2.0
"""Loopback and child-process tests. No installed tokenizer, model or GPU."""
from __future__ import annotations

import base64
import http.client
import json
import os
import socket
import sys
import threading
import unittest
from dataclasses import dataclass
from pathlib import Path

from tools.nano.nano_codec import Call, Codec, Event, Fields, Json, Spans
from tools.nano.nano_http import CHAT, HEAD_LIMIT, Server
from tools.nano.nano_request import IMAGE_BYTES, MODEL, Policy
from tools.nano.nano_worker import Worker, WorkerError

PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="


@dataclass
class FakeCall:
    name: str
    arguments: Fields
    id: str = "call_1"


@dataclass
class FakeEvent:
    kind: str
    text: str
    call: Call | None = None


class Bytes:
    def __init__(self) -> None:
        self.tokens = [str(i) for i in range(258)]
        self.special_tokens = {"[IMG]": 256, "</s>": 257}

    def encode(self, text: str, *, parse_special: bool, plain: Spans, cuts: list[int]) -> list[int]:
        return [256 if c == "\ufffc" else ord(c) for c in text]

    def token_bytes(self, i: int) -> bytes:
        return bytes([i])

    def template(self, source: str) -> Bytes:
        return self

    def render_spans(self, messages: list[Fields], tools: list[Fields], *,
                     reasoning_effort: str) -> tuple[str, Spans, list[int]]:
        content = messages[-1]["content"]
        if isinstance(content, list):
            content = "".join(str(p.get("text", "\ufffc")) for p in content if isinstance(p, dict))
        return str(content), [], []

    def parser(self, thinking: bool, tools: list[Fields], stream_tools: bool) -> Bytes:
        return self

    def feed(self, delta: str) -> list[Event]:
        if delta == "!":
            return [FakeEvent("reasoning", "r"), FakeEvent("tool_call", "", FakeCall("f", {"a": 1}))]
        return [FakeEvent("content", delta)] if delta else []

    def finish(self) -> list[Event]:
        return []


def chat(content: Json, **kwargs: Json) -> bytes:
    return json.dumps({"messages": [{"role": "user", "content": content}], **kwargs}).encode()


def image(url: str) -> Json:
    return {"type": "image_url", "image_url": {"url": url}}


class Fixture:
    def __init__(self, case: unittest.TestCase, policy: Policy):
        with socket.create_server(("127.0.0.1", 0)) as notice:
            notice.settimeout(3)
            fake = Path(__file__).with_name("fake_worker.py")
            command = [sys.executable, "-B", str(fake), "--notify", str(notice.getsockname()[1])]
            if policy == Policy(1024):
                command.append("--stock")
            worker = Worker(command, policy)
            case.addCleanup(worker.close)
            self.notice, _ = notice.accept()
        case.addCleanup(self.notice.close)
        self.notice.settimeout(3)
        self.app = Server(0, worker, Codec(Bytes(), Bytes()))
        case.addCleanup(self.app.server_close)
        self.addr = (str(self.app.server_address[0]), self.app.server_address[1])
        self.host = f"127.0.0.1:{self.addr[1]}"
        self.thread = threading.Thread(target=self.app.serve_forever, args=(0.02,))
        self.thread.start()
        case.addCleanup(self.thread.join, 3)
        case.addCleanup(self.app.shutdown)


class Local(unittest.TestCase):
    fixture: Fixture | None = None

    def launch(self, policy: Policy | None = None) -> Fixture:
        self.fixture = Fixture(self, policy or Policy(1024))
        return self.fixture

    def request(self, body: bytes = b"", /, path: str = CHAT, **headers: str) -> tuple[int, bytes]:
        assert self.fixture is not None
        conn = http.client.HTTPConnection(*self.fixture.addr, timeout=4)
        try:
            conn.request("POST" if body else "GET", path, body, {"Content-Type": "application/json", **headers})
            with conn.getresponse() as response:
                self.assertEqual(response.getheader("X-Content-Type-Options"), "nosniff")
                self.assertEqual(response.getheader("Connection"), "close")
                self.assertIsNone(response.getheader("Access-Control-Allow-Origin"))
                return response.status, response.read()
        finally:
            conn.close()

    def test_text_sampling_unicode_eos_usage_and_length(self) -> None:
        fixture = self.launch()
        status, body = self.request(chat("hello"), Origin="http://" + fixture.host)
        self.assertEqual(status, 200)
        result = json.loads(body)
        self.assertEqual(result["choices"][0]["message"]["content"], "好")
        self.assertEqual(result["usage"], {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9})
        _, body = self.request(chat("sample", temperature=0.5, top_k=8, top_p=0.9, seed=77))
        self.assertEqual(json.loads(body)["choices"][0]["message"]["content"], "0.5,0.9,8,77")
        _, body = self.request(chat("hi", max_completion_tokens=3))
        self.assertEqual(json.loads(body)["choices"][0]["finish_reason"], "length")

    def test_sse_and_whole_tool_output(self) -> None:
        self.launch()
        tools: list[Json] = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
        _, body = self.request(chat("tool", tools=tools))
        message = json.loads(body)["choices"][0]["message"]
        self.assertEqual(json.loads(message["tool_calls"][0]["function"]["arguments"]), {"a": 1})
        status, body = self.request(chat("tool", tools=tools, stream=True, stream_options={"include_usage": True}))
        self.assertEqual(status, 200)
        self.assertTrue(body.endswith(b"data: [DONE]\n\n"))
        frames = [json.loads(line[6:]) for line in body.splitlines() if line.startswith(b"data: {")]
        self.assertEqual(frames[1]["choices"][0]["delta"]["reasoning_content"], "r")
        self.assertEqual(frames[2]["choices"][0]["delta"]["tool_calls"], [{"index": 0, **message["tool_calls"][0]}])
        self.assertEqual(frames[-2]["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(frames[-1]["usage"]["total_tokens"], 6)

    def test_host_origin_fetch_and_no_control_routes(self) -> None:
        fixture = self.launch()
        self.assertEqual(fixture.addr[0], "127.0.0.1")
        local = f"localhost:{fixture.addr[1]}"
        ipv6 = f"[::1]:{fixture.addr[1]}"
        self.assertEqual(self.request(path="/health", Host=local, Origin="http://" + local)[0], 200)
        self.assertEqual(json.loads(self.request(path="/v1/models")[1])["data"][0]["id"], MODEL)
        for header in ({"Host": "rebinding.invalid"}, {"Host": "localhost:1"}, {"Origin": "null"},
                       {"Host": ipv6, "Origin": "http://" + ipv6}, {"Origin": "http://" + ipv6},
                       {"Origin": "http://" + local}, {"Origin": "https://evil.example"},
                       {"Origin": "http://localhost:9"}, {"Sec-Fetch-Site": "cross-site"},
                       {"Sec-Fetch-Site": "same-site"}, {"X-Forwarded-For": "127.0.0.1"}):
            with self.subTest(header=header):
                self.assertEqual(self.request(path="/health", **header)[0], 403)
                self.assertEqual(self.request(chat("x"), **header)[0], 403)
        self.assertEqual(self.request(b"{}", "/shutdown")[0], 404)
        self.assertEqual(self.request(path="/health")[0], 200)

    def test_framing(self) -> None:
        fixture = self.launch()
        for header, code in [("", 411), ("Content-Length: -1", 400), ("Content-Length: 99999999", 413),
                             ("Content-Length: 1\r\nContent-Length: 1", 400), ("Transfer-Encoding: chunked", 400),
                             ("Host: other", 400), ("Content-Length: 5\r\n\r\n{", 400),
                             ("X-Large: " + "a" * HEAD_LIMIT, 431)]:
            with self.subTest(header=header), socket.create_connection(fixture.addr, 3) as sock:
                sock.sendall((f"POST {CHAT} HTTP/1.1\r\nHost: {fixture.host}\r\n"
                              f"Content-Type: application/json\r\n{header}\r\n\r\n").encode())
                sock.shutdown(socket.SHUT_WR)
                self.assertEqual(int(sock.recv(2048).split()[1]), code)

    def test_input_and_policy_rejections(self) -> None:
        fixture = self.launch()
        for body in [b"{", b"[]", b'{"messages":[],"messages":[]}', chat([image(PNG)]),
                     chat("a", cache_key="a"), chat("a", max_tokens=True), chat("x", top_k=65),
                     chat("ab", max_tokens=1023), chat("x", temperature=float("nan")), chat("x", stream=1),
                     chat("x", cache_mib=1), chat("a", vision=True), chat("x", max_context=8192),
                     chat("x", basalt="/tmp"), chat("x", rid=8), chat("x", tools=[{}])]:
            with self.subTest(body=body):
                self.assertEqual(self.request(body)[0], 400)
        self.assertEqual(fixture.app.worker.rid, 0)

    def test_bounds_long_numbers_before_tokenization(self) -> None:
        self.launch()
        self.assertEqual(self.request(chat("1" * 1025))[0], 413)
        self.assertEqual(self.request(b'{"seed":' + b"1" * 1025 + b"}")[0], 413)

    def test_message_and_content_part_limits(self) -> None:
        self.launch()
        rows = [{"role": "user", "content": "x"}] * 1025
        self.assertEqual(self.request(json.dumps({"messages": rows}).encode())[0], 400)
        parts: list[Json] = [{"type": "text", "text": "x"}]
        self.assertEqual(self.request(chat(parts * 257))[0], 400)

    def test_vision_offsets_expanded_usage_and_opt_in_cache(self) -> None:
        self.launch(Policy(1024, True, 32))
        for kwargs, want in [({}, "off"), ({"prompt_cache_key": "t.0-A_b"}, "t.0-A_b")]:
            _, body = self.request(chat("cache", **kwargs))
            self.assertEqual(json.loads(body)["choices"][0]["message"]["content"], want)
        for key in ("a" * 65, "key\nQUIT", "a=b", "漢"):
            self.assertEqual(self.request(chat("x", cache_key=key))[0], 400)
        parts: list[Json] = [{"type": "text", "text": "[IMG]"}, image(PNG), image(PNG)]
        _, body = self.request(chat(parts, cache_key="safe"))
        self.assertEqual(json.loads(body)["usage"]["prompt_tokens"], 17)
        for url in ("http://example.test/x", "https://example.com/x.png", "file:///etc/passwd",
                    "/tmp/foo", "data:image/jpeg;base64,AAAA",
                    "data:image/png;base64,?"):
            self.assertEqual(self.request(chat([image(url)]))[0], 400)
        self.assertEqual(self.request(chat([image(PNG)] * 5))[0], 400)
        big = "data:image/png;base64," + base64.b64encode(bytes(IMAGE_BYTES)).decode()
        self.assertEqual(self.request(chat([image(PNG), image(big)]))[0], 413)

    def disconnect(self, fixture: Fixture, script: str) -> None:
        with socket.create_connection(fixture.addr, 3) as sock:
            body = chat(script, stream=script == "decode")
            sock.sendall((f"POST {CHAT} HTTP/1.1\r\nHost: {fixture.host}\r\nContent-Type: application/json\r\n"
                          f"Content-Length: {len(body)}\r\n\r\n").encode() + body)
            self.assertEqual(fixture.notice.recv(7, socket.MSG_WAITALL), b"started")
            self.assertEqual(self.request(chat("other"))[0], 503)
            self.assertEqual(self.request(path="/health")[0], 200)

    def test_stock_disconnect_drains_before_reuse(self) -> None:
        fixture = self.launch()
        self.disconnect(fixture, "drain")
        self.assertEqual(self.request(chat("other"))[0], 503)
        fixture.notice.sendall(b"x")
        self.assertTrue(fixture.app.admission.acquire(timeout=2))
        fixture.app.admission.release()
        self.assertEqual(self.request(chat("next"))[0], 200)

    def test_disconnect_during_prefill_and_decode_drains_before_reuse(self) -> None:
        fixture = self.launch(Policy(1024, cancel=True))
        fixture.app.worker.drain_s = 0.5
        for script in ("prefill", "decode", "ignore"):
            self.disconnect(fixture, script)
            self.assertEqual(fixture.notice.recv(9, socket.MSG_WAITALL), b"cancelled")
            self.assertTrue(fixture.app.admission.acquire(timeout=2))
            fixture.app.admission.release()
            status, body = self.request(chat("next"))
            if script == "ignore":
                self.assertEqual(status, 503)
                self.assertIsNotNone(fixture.app.worker.proc.poll())
            else:
                self.assertEqual(json.loads(body)["choices"][0]["message"]["content"], "好")

    def test_mismatched_handshake_reaps_worker(self) -> None:
        with socket.create_server(("127.0.0.1", 0)) as notice:
            notice.settimeout(3)
            fake = Path(__file__).with_name("fake_worker.py")
            with self.assertRaises(WorkerError):
                Worker([sys.executable, "-B", str(fake), "--bad-ready",
                        "--notify", str(notice.getsockname()[1])], Policy(1024, cancel=True))
            conn, _ = notice.accept()
            with conn:
                conn.settimeout(3)
                pid = int.from_bytes(conn.recv(8, socket.MSG_WAITALL), "big")
            self.assertGreater(pid, 0)
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)

    def test_terminal_error_sanitized_and_reusable(self) -> None:
        self.launch()
        code, body = self.request(chat("refuse"))
        self.assertEqual(code, 400)
        self.assertNotIn(b"private", body)
        self.assertEqual(self.request(chat("next"))[0], 200)

    def test_timeout_or_malformed_output_retires_child(self) -> None:
        for script in ("bad", "eof", "oversize", "ignore"):
            with self.subTest(script=script):
                fixture = self.launch(Policy(1024, cancel=True))
                fixture.app.worker.generation_s = 0.25
                self.assertEqual(self.request(chat(script))[0], 502)
                self.assertEqual(self.request(path="/health")[0], 503)
                self.assertIsNotNone(fixture.app.worker.proc.poll())
                self.doCleanups()

    def test_shutdown_joins_and_reaps(self) -> None:
        fixture = self.launch()
        self.doCleanups()
        self.assertEqual(fixture.app.worker.proc.poll(), 0)
        self.assertFalse(fixture.thread.is_alive())
        with self.assertRaises(ConnectionRefusedError):
            socket.create_connection(fixture.addr, 1)
