# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""CPU-only unit tests for Switchboard disconnect/hang handling and Looped-Qwen4 support in harness.py."""
from __future__ import annotations

import http.client
import importlib.util
import json
import os
import select
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
HARNESS_DIR = REPO_ROOT / "harness"
HARNESS_PY = HARNESS_DIR / "harness_files" / "harness.py"
README_TXT = HARNESS_DIR / "HARNESS_README.txt"
REAL_DSH_DIR = Path(r"D:\work_12gb\dsh_v041\harness\dsh")


def _load_harness():
    spec = importlib.util.spec_from_file_location("yasakani_harness_relay_loop_under_test", str(HARNESS_PY))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


H = _load_harness()


class _FakeProc:
    def __init__(self, pid=999999):
        self.pid = pid
        self.rc = None

    def poll(self):
        return self.rc

    def terminate(self):
        self.rc = 0

    def kill(self):
        self.rc = -9

    def wait(self, timeout=None):
        return self.rc


def _start_ephemeral_backend(handler_cls):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    srv.daemon_threads = True
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True)
    t.start()
    return port, srv


def _start_raw_tcp_backend(conn_handler):
    """Start an OS-assigned-port raw TCP mock backend; returns (port, stop_fn)."""
    ls = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    ls.bind(("127.0.0.1", 0))
    ls.listen(16)
    ls.settimeout(0.1)
    port = ls.getsockname()[1]
    stop = threading.Event()
    conns = []
    threads = []

    def accept_loop():
        while not stop.is_set():
            try:
                conn, _ = ls.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            conns.append(conn)
            th = threading.Thread(target=conn_handler, args=(conn, stop), daemon=True)
            th.start()
            threads.append(th)

    acc = threading.Thread(target=accept_loop, daemon=True)
    acc.start()

    def cleanup():
        stop.set()
        try:
            ls.close()
        except OSError:
            pass
        for c in list(conns):
            try:
                c.close()
            except OSError:
                pass
        acc.join(timeout=2.0)
        for th in list(threads):
            th.join(timeout=2.0)

    return port, cleanup


def _read_http_request_raw(conn, timeout=5.0):
    """Read one HTTP/1.1 request (headers + Content-Length body) from a raw TCP socket."""
    conn.settimeout(timeout)
    buf = bytearray()
    while b"\r\n\r\n" not in buf:
        chunk = conn.recv(4096)
        if not chunk:
            return b"", b""
        buf.extend(chunk)
    hdr_end = buf.index(b"\r\n\r\n") + 4
    hdr_bytes = bytes(buf[:hdr_end])
    body = bytearray(buf[hdr_end:])
    cl = 0
    for line in hdr_bytes.decode("iso-8859-1").split("\r\n")[1:]:
        if line.lower().startswith("content-length:"):
            cl = int(line.split(":", 1)[1].strip())
            break
    while len(body) < cl:
        chunk = conn.recv(cl - len(body))
        if not chunk:
            break
        body.extend(chunk)
    return hdr_bytes, bytes(body[:cl])


def _wait_peer_close(conn, max_seconds=6.0):
    """Wait until peer closes or resets `conn`. Returns True if peer closed before max_seconds."""
    deadline = time.monotonic() + max_seconds
    while time.monotonic() < deadline:
        rem = min(0.05, max(0.005, deadline - time.monotonic()))
        try:
            rd, _, xr = select.select([conn], [], [conn], rem)
            if xr:
                return True
            if rd:
                data = conn.recv(1)
                if not data:
                    return True
        except OSError:
            return True
    return False


def _raw_post_bytes(port, payload_obj):
    body = json.dumps(payload_obj).encode("utf-8")
    return (
        b"POST /v1/chat/completions HTTP/1.1\r\n"
        + f"Host: 127.0.0.1:{port}\r\n".encode("ascii")
        + b"Content-Type: application/json\r\n"
        + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
        + body
    )


class RelayDisconnectAndStreamTests(unittest.TestCase):
    def _make_single_model_board(self, back_port):
        proc = _FakeProc()
        board = H.Switchboard(
            H.Ui("en"),
            {"qwen4": "d_q4"},
            lambda _d, _p: (proc, {"status": "ok", "max_context_tokens": 262144, "thinking_budget": 49152}),
            0,
            back_port,
            "srv.log",
        )
        self.assertTrue(board.load("qwen4"))
        board.serve()
        self.addCleanup(board.stop)
        self.assertGreater(board.front, 0)
        return board

    def test_single_model_disconnected_while_waiting_on_lock_not_forwarded(self):
        received_tags = []

        class RecordingBackend(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                obj = json.loads(self.rfile.read(n).decode("utf-8"))
                received_tags.append(obj.get("tag"))
                resp = json.dumps({"ok": True, "tag": obj.get("tag")}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        back_port, backend = _start_ephemeral_backend(RecordingBackend)
        self.addCleanup(backend.server_close)
        self.addCleanup(backend.shutdown)
        board = self._make_single_model_board(back_port)
        self.assertEqual(len(board.dirs), 1)

        # Hold board.lock so an incoming single-model POST queues, then disconnect before release.
        board.lock.acquire()
        try:
            s = socket.create_connection(("127.0.0.1", board.front), timeout=5)
            s.sendall(_raw_post_bytes(board.front, {"model": "qwen4-35b-a3b", "tag": "stale-retry", "messages": []}))
            time.sleep(0.15)
            s.close()
            time.sleep(0.15)
        finally:
            board.lock.release()

        # Live follow-up request ("continue") must immediately succeed and be the ONLY one backend saw.
        st, data = H.post_json(
            board.front,
            "/v1/chat/completions",
            {"model": "qwen4-35b-a3b", "tag": "continue", "messages": []},
            timeout=5,
        )
        self.assertEqual(st, 200)
        self.assertEqual(data, {"ok": True, "tag": "continue"})
        self.assertEqual(received_tags, ["continue"])

    def test_client_disconnect_during_phase1_headers_wait_closes_backend_within_2s(self):
        req_started = threading.Event()
        backend_closed = threading.Event()
        closed_at = {}
        call_count = [0]

        def handle_conn(conn, _stop):
            try:
                _hdr, body = _read_http_request_raw(conn)
                if not body:
                    return
                obj = json.loads(body.decode("utf-8"))
                call_count[0] += 1
                if obj.get("tag") == "hang-headers":
                    req_started.set()
                    if _wait_peer_close(conn, max_seconds=6.0):
                        closed_at["t"] = time.monotonic()
                        backend_closed.set()
                    return
                resp = json.dumps({"ok": True, "tag": obj.get("tag")}).encode("utf-8")
                conn.sendall(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(resp)}\r\nConnection: close\r\n\r\n".encode("ascii")
                    + resp
                )
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

        back_port, stop_backend = _start_raw_tcp_backend(handle_conn)
        self.addCleanup(stop_backend)
        board = self._make_single_model_board(back_port)

        client = socket.create_connection(("127.0.0.1", board.front), timeout=5)
        client.sendall(_raw_post_bytes(board.front, {"model": "qwen4-35b-a3b", "tag": "hang-headers", "messages": []}))
        self.assertTrue(req_started.wait(timeout=3.0), "backend never received Phase-1 request")

        t_disc = time.monotonic()
        client.close()
        self.assertTrue(backend_closed.wait(timeout=2.0), "relay did not close backend within 2s after Phase-1 disconnect")
        self.assertLess(closed_at["t"] - t_disc, 2.0)

        # Follow-up "continue" request must not hang behind board.lock
        st, data = H.post_json(
            board.front,
            "/v1/chat/completions",
            {"model": "qwen4-35b-a3b", "tag": "continue", "messages": []},
            timeout=5,
        )
        self.assertEqual(st, 200)
        self.assertEqual(data, {"ok": True, "tag": "continue"})
        self.assertEqual(call_count[0], 2)

    def test_client_disconnect_during_phase2_sse_stream_closes_backend_within_2s(self):
        backend_closed = threading.Event()
        closed_at = {}

        def handle_conn(conn, _stop):
            try:
                _hdr, body = _read_http_request_raw(conn)
                if not body:
                    return
                obj = json.loads(body.decode("utf-8"))
                if obj.get("tag") == "slow-sse":
                    conn.sendall(
                        b"HTTP/1.1 200 OK\r\n"
                        b"Content-Type: text/event-stream; charset=utf-8\r\n"
                        b"Cache-Control: no-cache\r\n"
                        b"Connection: close\r\n\r\n"
                        b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
                    )
                    if _wait_peer_close(conn, max_seconds=6.0):
                        closed_at["t"] = time.monotonic()
                        backend_closed.set()
                    return
                resp = json.dumps({"ok": True, "tag": obj.get("tag")}).encode("utf-8")
                conn.sendall(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(resp)}\r\nConnection: close\r\n\r\n".encode("ascii")
                    + resp
                )
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

        back_port, stop_backend = _start_raw_tcp_backend(handle_conn)
        self.addCleanup(stop_backend)
        board = self._make_single_model_board(back_port)

        client = socket.create_connection(("127.0.0.1", board.front), timeout=5)
        client.sendall(_raw_post_bytes(board.front, {"model": "qwen4-35b-a3b", "tag": "slow-sse", "stream": True, "messages": []}))
        # Read until the first SSE event arrives on the client side
        got = bytearray()
        client.settimeout(3.0)
        while b'"role":"assistant"' not in got:
            chunk = client.recv(4096)
            self.assertTrue(chunk, "stream ended prematurely before initial SSE chunk")
            got.extend(chunk)

        t_disc = time.monotonic()
        client.close()
        self.assertTrue(backend_closed.wait(timeout=2.0), "relay did not close backend within 2s after Phase-2 SSE disconnect")
        self.assertLess(closed_at["t"] - t_disc, 2.0)

        # Follow-up request must proceed cleanly after lock release
        st, data = H.post_json(
            board.front,
            "/v1/chat/completions",
            {"model": "qwen4-35b-a3b", "tag": "continue-after-sse", "messages": []},
            timeout=5,
        )
        self.assertEqual(st, 200)
        self.assertEqual(data, {"ok": True, "tag": "continue-after-sse"})

    def test_client_rst_abort_during_phase2_closes_backend_within_2s(self):
        backend_closed = threading.Event()
        closed_at = {}

        def handle_conn(conn, _stop):
            try:
                _hdr, body = _read_http_request_raw(conn)
                if not body:
                    return
                conn.sendall(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: text/event-stream; charset=utf-8\r\n"
                    b"Connection: close\r\n\r\n"
                    b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
                )
                if _wait_peer_close(conn, max_seconds=6.0):
                    closed_at["t"] = time.monotonic()
                    backend_closed.set()
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

        back_port, stop_backend = _start_raw_tcp_backend(handle_conn)
        self.addCleanup(stop_backend)
        board = self._make_single_model_board(back_port)

        client = socket.create_connection(("127.0.0.1", board.front), timeout=5)
        client.sendall(_raw_post_bytes(board.front, {"model": "qwen4-35b-a3b", "stream": True, "messages": []}))
        client.settimeout(3.0)
        got = bytearray()
        while b'"role":"assistant"' not in got:
            chunk = client.recv(4096)
            self.assertTrue(chunk)
            got.extend(chunk)

        # Force TCP RST (abrupt client crash/abort): Winsock uses u_short (hh), POSIX uses int (ii).
        client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("hh" if os.name == "nt" else "ii", 1, 0))
        t_disc = time.monotonic()
        client.close()
        self.assertTrue(backend_closed.wait(timeout=2.0), "relay did not close backend within 2s after client TCP RST")
        self.assertLess(closed_at["t"] - t_disc, 2.0)

    def test_wait_backend_readable_posix_poll_branch_detects_disconnect_and_ready(self):
        # Exercise the POSIX select.poll() path even on Windows via a lightweight fake poll object.
        b_srv, b_cli = socket.socketpair()
        c_srv, c_cli = socket.socketpair()
        self.addCleanup(b_srv.close)
        self.addCleanup(b_cli.close)
        self.addCleanup(c_srv.close)
        self.addCleanup(c_cli.close)

        class _FakeSelect:
            POLLIN = 1
            POLLPRI = 2
            POLLERR = 8
            POLLHUP = 16
            POLLNVAL = 32

            def poll(self):
                reg = {}

                class _Poller:
                    def register(self, obj, mask):
                        fd = obj if isinstance(obj, int) else obj.fileno()
                        reg[fd] = (obj, mask)

                    def poll(self, timeout_ms):
                        # Map back to real sockets via fd lookup
                        fd_to_sock = {s.fileno(): s for s in (b_srv, c_srv) if s.fileno() >= 0}
                        socks = [fd_to_sock[fd] for fd in reg if fd in fd_to_sock]
                        rd, _, xr = select.select(socks, [], socks, max(0.0, timeout_ms / 1000.0))
                        out = []
                        for s in rd:
                            out.append((s.fileno(), _FakeSelect.POLLIN))
                        for s in xr:
                            if s not in rd:
                                out.append((s.fileno(), _FakeSelect.POLLERR))
                        return out

                return _Poller()

        fake_sel = _FakeSelect()
        with mock.patch.object(H, "select", fake_sel):
            b_cli.sendall(b"X")
            self.assertEqual(H._wait_backend_readable(b_srv, c_srv, time.monotonic() + 2.0, poll_interval=0.1), "ready")
            self.assertEqual(b_srv.recv(1), b"X")

            c_cli.close()
            self.assertEqual(H._wait_backend_readable(b_srv, c_srv, time.monotonic() + 2.0, poll_interval=0.1), "client_gone")

    def test_sse_stream_with_keepalive_comments_forwarded_without_loss(self):
        expected_events = [
            b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n',
            b": keepalive\n\n",
            b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n',
            b": keepalive\n\n",
            b'data: {"choices":[{"delta":{"content":" world"}}]}\n\n',
            b"data: [DONE]\n\n",
        ]

        def handle_conn(conn, _stop):
            try:
                _hdr, _body = _read_http_request_raw(conn)
                conn.sendall(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: text/event-stream; charset=utf-8\r\n"
                    b"Cache-Control: no-cache\r\n"
                    b"Connection: close\r\n\r\n"
                )
                for idx, ev in enumerate(expected_events):
                    if idx in (1, 2, 4):
                        # Exceed RELAY_POLL_INTERVAL (0.5s) to exercise multiple select timeouts
                        time.sleep(0.65)
                    conn.sendall(ev)
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

        back_port, stop_backend = _start_raw_tcp_backend(handle_conn)
        self.addCleanup(stop_backend)
        board = self._make_single_model_board(back_port)

        c = http.client.HTTPConnection("127.0.0.1", board.front, timeout=10)
        self.addCleanup(c.close)
        c.request(
            "POST",
            "/v1/chat/completions",
            json.dumps({"model": "qwen4-35b-a3b", "stream": True, "messages": []}).encode("utf-8"),
            {"Content-Type": "application/json"},
        )
        r = c.getresponse()
        self.assertEqual(r.status, 200)
        self.assertIn("text/event-stream", r.getheader("Content-Type") or "")
        received = bytearray()
        while True:
            chunk = r.read1(65536)
            if not chunk:
                break
            received.extend(chunk)
        self.assertEqual(bytes(received), b"".join(expected_events))

    def test_content_length_buffered_split_and_zero_responses_intact(self):
        split_body = b'{"part":1,"text":"' + (b"x" * 1024) + b'"}'

        def handle_conn(conn, stop):
            try:
                hdr, body = _read_http_request_raw(conn)
                if not hdr:
                    return
                obj = json.loads(body.decode("utf-8")) if body else {}
                mode = obj.get("mode")
                if mode == "buffered-keepalive":
                    payload = b'{"ok":true,"mode":"buffered-keepalive"}'
                    conn.sendall(
                        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                        + f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii")
                        + payload
                    )
                    # Stay open (keep-alive) to verify relay does not stall waiting for EOF
                    stop.wait(timeout=2.0)
                elif mode == "split":
                    half = len(split_body) // 2
                    conn.sendall(
                        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                        + f"Content-Length: {len(split_body)}\r\n\r\n".encode("ascii")
                        + split_body[:half]
                    )
                    time.sleep(0.65)
                    conn.sendall(split_body[half:])
                    stop.wait(timeout=1.0)
                elif mode == "zero":
                    conn.sendall(b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n\r\n")
                    stop.wait(timeout=2.0)
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

        back_port, stop_backend = _start_raw_tcp_backend(handle_conn)
        self.addCleanup(stop_backend)
        board = self._make_single_model_board(back_port)

        t0 = time.monotonic()
        st, data = H.post_json(board.front, "/v1/chat/completions", {"model": "qwen4-35b-a3b", "mode": "buffered-keepalive"}, timeout=5)
        self.assertEqual(st, 200)
        self.assertEqual(data, {"ok": True, "mode": "buffered-keepalive"})
        self.assertLess(time.monotonic() - t0, 1.0, "buffered Content-Length response waited for backend EOF")

        c = http.client.HTTPConnection("127.0.0.1", board.front, timeout=5)
        self.addCleanup(c.close)
        c.request("POST", "/v1/chat/completions", json.dumps({"model": "qwen4-35b-a3b", "mode": "split"}).encode(), {"Content-Type": "application/json"})
        r = c.getresponse()
        self.assertEqual(r.status, 200)
        self.assertEqual(r.read(), split_body)

        t1 = time.monotonic()
        c.request("POST", "/v1/chat/completions", json.dumps({"model": "qwen4-35b-a3b", "mode": "zero"}).encode(), {"Content-Type": "application/json"})
        r0 = c.getresponse()
        self.assertEqual(r0.status, 204)
        self.assertEqual(r0.read(), b"")
        self.assertLess(time.monotonic() - t1, 1.0, "Content-Length: 0 response waited for backend EOF")

    def test_dsh_patch_stream_idle_timeout_accepted_by_real_dsh_schema(self):
        self.assertEqual(H.HARNESS_VERSION, "0.7.4")
        self.assertIn("streamIdleTimeoutMs: 900000", H.PATCH)
        node = shutil.which("node")
        bin_js = REAL_DSH_DIR / "node_modules" / "@deepseek-ai" / "dsh" / "lib" / "bin.js"
        if not (node and bin_js.is_file()):
            self.skipTest("local DSH installation not available")
        with tempfile.TemporaryDirectory(prefix="yskn_dsh_idle_") as td:
            patch_txt = H.PATCH.format(
                engine_port=28765,
                model_id="qwen4-35b-a3b",
                models=H.MODEL_ENTRY.format(
                    id="qwen4-35b-a3b",
                    name="Qwen4-35B-A3B (YASAKANI)",
                    context=262144,
                    max_output=98304,
                    inputs="              - text\n",
                ),
                reasoning="        reasoning: high\n",
                effort="    reasoningEffort: high\n",
                documents=td.replace("'", "''"),
            )
            patch_path = os.path.join(td, "yasakani.patch.yml")
            Path(patch_path).write_text(patch_txt, encoding="utf-8", newline="\n")
            env = dict(os.environ, DSH_HOME=os.path.join(td, "dsh_home"), DSH_TELEMETRY_DISABLED="1")
            res = subprocess.run(
                [node, str(bin_js), "--profile", "web", "--patch", patch_path, "--dump-config"],
                env=env, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(res.stderr.strip(), "", f"unexpected DSH warnings: {res.stderr}")
            self.assertIn("streamIdleTimeoutMs: 900000", res.stdout)


class LoopedQwen4AndQwen38Tests(unittest.TestCase):
    def test_is_loop_capable_dir_for_qwen38_qwen4_inkling2_gemma4(self):
        with tempfile.TemporaryDirectory(prefix="yskn_loop_cap_") as td:
            q38 = Path(td) / "quality"
            q38.mkdir()
            (q38 / "yasakani.json").write_text(json.dumps({"model_id": "qwen3.8-27b", "max_ctx": 262144}), encoding="utf-8")

            q4_meta = Path(td) / "custom_q4_meta"
            q4_meta.mkdir()
            (q4_meta / "yasakani.json").write_text(json.dumps({"architecture": "qwen4_moe", "max_ctx": 262144}), encoding="utf-8")

            q4_magic = Path(td) / "custom_q4_magic"
            q4_magic.mkdir()
            (q4_magic / "qwen4.yskn").write_bytes(b"YQK4\x00\x00\x00\x00")

            ink = Path(td) / "inkling2"
            ink.mkdir()
            (ink / "yasakani.json").write_text(json.dumps({"architecture": "inkling2", "max_ctx": 32768}), encoding="utf-8")

            g4 = Path(td) / "gemma4"
            g4.mkdir()
            (g4 / "yasakani.json").write_text(json.dumps({"architecture": "gemma4", "max_ctx": 65536}), encoding="utf-8")

            self.assertTrue(H.is_loop_capable_dir(str(q38)))
            self.assertTrue(H.is_loop_capable_dir(str(q4_meta)))
            self.assertTrue(H.is_loop_capable_dir(str(q4_magic)))
            self.assertTrue(H.is_loop_capable_dir(None, hint="qwen4"))
            self.assertFalse(H.is_loop_capable_dir(str(ink)))
            self.assertFalse(H.is_loop_capable_dir(str(g4)))

    def test_find_loop_adapter_qwen4_and_qwen38_resolution_order(self):
        self.assertEqual(H.LOOP_FILE, "ckpt_200.safetensors")
        self.assertEqual(H.LOOP_FILE_QWEN4, "ckpt_best.safetensors")
        self.assertEqual(
            H.LOOP_CACHE_SUBDIRS_QWEN4,
            (("loop_adapters", "qwen4_v2.2"), ("loop_adapters", "qwen4_v1.0"), ("loop_adapters", "qwen4")),
        )
        self.assertIn("YSKN_Q4_LOOP_ADAPTER", H.LOOP_ENV_KEYS)

        with tempfile.TemporaryDirectory(prefix="yskn_loop_find_") as td:
            home = Path(td) / "qs"
            cache = Path(td) / "cache"
            q38_dir = Path(td) / "models" / "quality"
            q4_dir = Path(td) / "models" / "qwen4-35b-a3b-16gb"
            q38_dir.mkdir(parents=True)
            q4_dir.mkdir(parents=True)
            (q38_dir / "yasakani.json").write_text(json.dumps({"model_id": "qwen3.8-27b"}), encoding="utf-8")
            (q4_dir / "yasakani.json").write_text(json.dumps({"architecture": "qwen4_moe"}), encoding="utf-8")

            # Clean env + fake HOME so real user ~/.cache does not interfere
            fake_home = Path(td) / "fake_user_home"
            fake_home.mkdir()
            clean_env = {
                "YASAKANI_CACHE_DIR": str(cache),
                "HOME": str(fake_home),
                "USERPROFILE": str(fake_home),
                "YASAKANI_LOOP_ADAPTER": "",
                "YASAKANI_Q4_LOOP_ADAPTER": "",
                "YSKN_Q4_LOOP_ADAPTER": "",
            }
            with mock.patch.dict(os.environ, clean_env, clear=False):
                # 1. Neither exists yet
                self.assertIsNone(H.find_loop_adapter(None, str(home), str(q38_dir)))
                self.assertIsNone(H.find_loop_adapter(None, str(home), str(q4_dir)))

                # 2. Place Qwen3.8 cache only -> Qwen3.8 finds ckpt_200, Qwen4 MUST still return None
                q38_cache = cache / "loop_adapters" / "v3.1" / "ckpt_200.safetensors"
                q38_cache.parent.mkdir(parents=True)
                q38_cache.write_bytes(b"Q38_CACHE")
                self.assertEqual(Path(H.find_loop_adapter(None, str(home), str(q38_dir))), q38_cache.resolve())
                self.assertIsNone(H.find_loop_adapter(None, str(home), str(q4_dir)))

                # 3. Qwen4 fallback cache `loop_adapters/qwen4/ckpt_best.safetensors`
                q4_cache_short = cache / "loop_adapters" / "qwen4" / "ckpt_best.safetensors"
                q4_cache_short.parent.mkdir(parents=True)
                q4_cache_short.write_bytes(b"Q4_SHORT")
                self.assertEqual(Path(H.find_loop_adapter(None, str(home), str(q4_dir))), q4_cache_short.resolve())
                # Qwen3.8 unaffected
                self.assertEqual(Path(H.find_loop_adapter(None, str(home), str(q38_dir))), q38_cache.resolve())

                # 4. Legacy `loop_adapters/qwen4_v1.0/ckpt_best.safetensors` overrides `qwen4/`
                q4_cache_v10 = cache / "loop_adapters" / "qwen4_v1.0" / "ckpt_best.safetensors"
                q4_cache_v10.parent.mkdir(parents=True)
                q4_cache_v10.write_bytes(b"Q4_V10")
                self.assertEqual(Path(H.find_loop_adapter(None, str(home), str(q4_dir))), q4_cache_v10.resolve())

                # 4b. Canonical `loop_adapters/qwen4_v2.2/ckpt_best.safetensors` overrides `qwen4_v1.0/`
                q4_cache_v22 = cache / "loop_adapters" / "qwen4_v2.2" / "ckpt_best.safetensors"
                q4_cache_v22.parent.mkdir(parents=True)
                q4_cache_v22.write_bytes(b"Q4_V22")
                self.assertEqual(Path(H.find_loop_adapter(None, str(home), str(q4_dir))), q4_cache_v22.resolve())

                # 5. `<home>/models/loop_adapter/ckpt_best.safetensors` overrides cache
                q4_home_adp = home / "models" / "loop_adapter" / "ckpt_best.safetensors"
                q4_home_adp.parent.mkdir(parents=True)
                q4_home_adp.write_bytes(b"Q4_HOME")
                self.assertEqual(Path(H.find_loop_adapter(None, str(home), str(q4_dir))), q4_home_adp.resolve())

                # 6. `<mdir>/ckpt_best.safetensors` overrides `<home>/models/loop_adapter/`
                q4_root_adp = q4_dir / "ckpt_best.safetensors"
                q4_root_adp.write_bytes(b"Q4_ROOT")
                self.assertEqual(Path(H.find_loop_adapter(None, str(home), str(q4_dir))), q4_root_adp.resolve())

                # 7. `<mdir>/loop_adapter/ckpt_best.safetensors` overrides `<mdir>/ckpt_best.safetensors`
                q4_sub_adp = q4_dir / "loop_adapter" / "ckpt_best.safetensors"
                q4_sub_adp.parent.mkdir(parents=True)
                q4_sub_adp.write_bytes(b"Q4_SUB")
                self.assertEqual(Path(H.find_loop_adapter(None, str(home), str(q4_dir))), q4_sub_adp.resolve())

                # 8. `YSKN_Q4_LOOP_ADAPTER` overrides local search for Qwen4 only
                env_q4_file = Path(td) / "env_q4.safetensors"
                env_q4_file.write_bytes(b"Q4_ENV")
                with mock.patch.dict(os.environ, {"YSKN_Q4_LOOP_ADAPTER": str(env_q4_file)}):
                    self.assertEqual(Path(H.find_loop_adapter(None, str(home), str(q4_dir))), env_q4_file.resolve())
                    self.assertEqual(Path(H.find_loop_adapter(None, str(home), str(q38_dir))), q38_cache.resolve())

                # 9. Explicit folder with `loop_adapter_mlx.safetensors` resolves for Qwen4
                exp_dir = Path(td) / "mlx_q4_folder"
                exp_dir.mkdir()
                mlx_file = exp_dir / "loop_adapter_mlx.safetensors"
                mlx_file.write_bytes(b"MLX")
                self.assertEqual(Path(H.find_loop_adapter(str(exp_dir), str(home), str(q4_dir))), mlx_file.resolve())

    def test_start_server_wires_loop_for_qwen4_and_qwen38_and_strips_for_gemma4_inkling2(self):
        with tempfile.TemporaryDirectory(prefix="yskn_srv_loop_") as td:
            q38_adp = Path(td) / "ckpt_200.safetensors"
            q4_adp = Path(td) / "ckpt_best.safetensors"
            q38_adp.write_bytes(b"Q38")
            q4_adp.write_bytes(b"Q4")

            q38 = Path(td) / "q38"
            q4 = Path(td) / "q4"
            g4 = Path(td) / "g4"
            ink = Path(td) / "ink"
            for d, meta in (
                (q38, {"model_id": "qwen3.8-27b"}),
                (q4, {"architecture": "qwen4_moe"}),
                (g4, {"architecture": "gemma4"}),
                (ink, {"architecture": "inkling2"}),
            ):
                d.mkdir()
                (d / "yasakani.json").write_text(json.dumps(meta), encoding="utf-8")

            log_path = os.path.join(td, "srv.txt")
            base_env = {
                "PATH": "",
                "YASAKANI_LOOP": "3",
                "YASAKANI_LOOP_ADAPTER": str(q38_adp),
                "YASAKANI_Q4_LOOP_ADAPTER": str(q4_adp),
                "YSKN_LOOP_ADAPTER": str(q38_adp),
                "YSKN_Q4_LOOP_ADAPTER": str(q4_adp),
                "YSKN_LOOP_PASSES": "3",
            }
            calls = []

            def fake_popen(cmd, **kw):
                calls.append((cmd, kw["env"]))
                p = _FakeProc()
                p.rc = 0
                return p

            with mock.patch.object(H.subprocess, "Popen", side_effect=fake_popen), \
                 mock.patch.object(H, "get_json", return_value=(200, {"status": "ok"})):
                H.start_server("python", base_env, str(q38), "yskn.dll", 29711, log_path, loop_passes=3, loop_adapter=str(q38_adp))
                H.start_server("python", base_env, str(q4), "yskn_qwen4.dll", 29712, log_path, loop_passes=3, loop_adapter=str(q4_adp))
                H.start_server("python", base_env, str(g4), "yskn.dll", 29713, log_path, loop_passes=3, loop_adapter=str(q4_adp))
                H.start_server("python", base_env, str(ink), "yskn.dll", 29714, log_path, loop_passes=3, loop_adapter=str(q4_adp))

            # Qwen3.8 & Qwen4 receive --loop 3 --loop-adapter <their adapter>
            self.assertIn("--loop", calls[0][0])
            self.assertIn(str(q38_adp), calls[0][0])
            self.assertIn("--loop", calls[1][0])
            self.assertIn(str(q4_adp), calls[1][0])

            # Gemma 4 & Inkling-2 receive NO --loop and ALL LOOP_ENV_KEYS (incl. YSKN_Q4_LOOP_ADAPTER) stripped
            for idx in (2, 3):
                cmd, env = calls[idx]
                self.assertNotIn("--loop", cmd)
                self.assertNotIn("--loop-adapter", cmd)
                for key in H.LOOP_ENV_KEYS:
                    self.assertNotIn(key, env)

    def test_messages_and_readme_updated_for_066_and_looped_qwen4(self):
        for lang in ("ja", "en"):
            msg = H.T["loop_unsupported"][lang]
            self.assertIn("Qwen3.8-27B", msg)
            self.assertIn("Qwen4-35B-A3B", msg)

        raw = README_TXT.read_bytes()
        self.assertIn(b"\r\n", raw)
        self.assertNotIn(b"\n", raw.replace(b"\r\n", b""), "HARNESS_README.txt must preserve CRLF")
        txt = raw.decode("utf-8")
        self.assertIn("YASAKANI harness 0.7.4", txt)
        self.assertIn("yasakani-quickstart-0.7.4.zip", txt)
        self.assertIn("ckpt_best.safetensors", txt)
        self.assertIn("qwen4_v2.2/", txt)
        self.assertIn("qwen4_v1.0/", txt)
        self.assertIn("Qwen3.8-27B / Qwen4-35B-A3B", txt)
        self.assertIn("Qwen3.8-27B and Qwen4-35B-A3B", txt)


if __name__ == "__main__":
    unittest.main()
