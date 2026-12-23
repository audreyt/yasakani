# SPDX-License-Identifier: Apache-2.0
"""Exercise the private supervisor channel with real sockets and the serve loop."""

from __future__ import annotations

import errno
import os
import socket
import threading
import unittest
from dataclasses import replace
from typing import NoReturn
from unittest.mock import patch

from yasakani import cli_common, qwen4_native, server
from yasakani._native import YasakaniError
from yasakani.qwen4_kv_control import inherited_socket, service_control


class Engine:
    dynamic_kv: bool = True
    limit: int = 4096
    closed: bool = False

    def setup(
        self, _state: server.ApiState, _cfg: server.ServerConfig, _base: str
    ) -> tuple[Engine, None, None, list[str]]:
        return self, None, None, []

    def kv_control(self, *, limit: int = 0) -> dict[str, int]:
        if limit:
            if limit < 512:
                raise qwen4_native.Qwen4Error("live prefix", status=-7)
            if limit > 4096:
                raise qwen4_native.Qwen4Error("capacity", status=-1)
            self.limit = limit
        return {
            "capacity": 4096,
            "limit": self.limit,
            "position": 512,
            "mapped_bytes": 65536,
        }

    def close(self) -> None:
        self.closed = True


@unittest.skipUnless(os.name == "posix", "requires Unix datagram pairs")
class ControlTests(unittest.TestCase):
    def pair(self) -> tuple[socket.socket, socket.socket]:
        parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.addCleanup(child.close)
        self.addCleanup(parent.close)
        parent.settimeout(2)
        env = patch.dict(os.environ, YSKN_Q4_KV_CONTROL_FD=str(child.fileno()))
        env.start()
        self.addCleanup(env.stop)
        return parent, child

    def test_busy_invalid_and_refused_do_not_trim(self) -> None:
        parent, child = self.pair()
        engine = Engine()
        lock = threading.Lock()

        def exchange(request: bytes) -> bytes:
            _ = parent.send(request)
            self.assertTrue(service_control(child, engine, lock))
            return parent.recv(128)

        with lock:
            self.assertEqual(exchange(b"limit 1024"), b"busy")
        for bad in (
            b"",
            b"limit 0",
            b"limit +512",
            b"limit 512\n",
            b"limit 1024" + b"0" * 128,
        ):
            self.assertEqual(exchange(bad), b"invalid")
        self.assertEqual(exchange(b"limit 511"), b"refused")
        self.assertEqual(exchange(b"limit 4097"), b"refused")
        refusal = qwen4_native.KvReservationError("OOM", status=-11)
        with patch.object(engine, "kv_control", side_effect=refusal):
            self.assertEqual(exchange(b"limit 1024"), b"refused")
        self.assertFalse(engine.closed)
        self.assertEqual(exchange(b"status"), b"ok 4096 4096 512 65536")
        self.assertEqual(exchange(b"limit 512"), b"ok 4096 512 512 65536")
        self.assertEqual(exchange(b"limit 4096"), b"ok 4096 4096 512 65536")

    def test_socket_errors_do_not_stop_the_next_exchange(self) -> None:
        parent, child = self.pair()
        engine = Engine()
        lock = threading.Lock()
        _ = parent.send(b"limit 1024")
        with patch.object(socket.socket, "recv", side_effect=OSError(errno.EIO, "read")):
            self.assertTrue(service_control(child, engine, lock))
        self.assertEqual(engine.limit, 4096)
        with patch.object(socket.socket, "send", side_effect=OSError(errno.ENOBUFS, "full")):
            self.assertTrue(service_control(child, engine, lock))
        _ = parent.send(b"status")
        self.assertTrue(service_control(child, engine, lock))
        self.assertEqual(parent.recv(128), b"ok 4096 1024 512 65536")

    def test_reject_stream(self) -> None:
        reader, writer = socket.socketpair()
        with reader, writer:
            fd = reader.detach()
            with (
                patch.dict(os.environ, YSKN_Q4_KV_CONTROL_FD=str(fd)),
                self.assertRaises(YasakaniError),
            ):
                inherited_socket()
            with self.assertRaises(OSError):
                os.fstat(fd)

    def test_empty_descriptor_allows_normal_serve(self) -> None:
        cfg = server.ServerConfig(port=0)
        engine = Engine()
        engine.dynamic_kv = False
        with (
            patch.dict(os.environ, YSKN_Q4_KV_CONTROL_FD=""),
            patch("yasakani.cli._stop_on_signals"),
            patch("yasakani.cli.time.sleep", side_effect=KeyboardInterrupt),
        ):
            rc = cli_common.run_serve(cfg, cfg, engine.setup)
        self.assertEqual(rc, 0)
        self.assertTrue(engine.closed)

    def test_non_qwen4_and_bind_failure_close_fd_before_loading(self) -> None:
        def unexpected_load(_state: server.ApiState, _cfg: server.ServerConfig, _base: str) -> NoReturn:
            self.fail("loaded weights")

        with server.bind(server.ApiState(server.ServerConfig(port=0))) as listener:
            for qwen4, reason in ((False, "Qwen4"), (True, "cannot listen")):
                with self.subTest(qwen4=qwen4):
                    _, child = self.pair()
                    fd = child.detach()
                    cfg = server.ServerConfig(port=listener.server_port, qwen4=qwen4)
                    with self.assertRaisesRegex(YasakaniError, reason):
                        _ = cli_common.run_serve(cfg, cfg, unexpected_load)
                    with self.assertRaises(OSError) as closed:
                        _ = os.fstat(fd)
                    self.assertEqual(closed.exception.errno, errno.EBADF)

    def test_fatal_unmap_stops_serve_and_closes_engine(self) -> None:
        parent, child = self.pair()
        fd = child.detach()
        engine = Engine()
        cfg = server.ServerConfig(port=0, qwen4=True)
        _ = parent.send(b"limit 1024")
        error = qwen4_native.Qwen4Error("CUDA KV unmap failed; reopen engine", status=-6)
        with (
            patch.object(engine, "kv_control", side_effect=error),
            patch("yasakani.cli._stop_on_signals"),
            patch("yasakani.cli.time.sleep", side_effect=[None, KeyboardInterrupt]),
        ):
            rc = cli_common.run_serve(cfg, cfg, engine.setup)
        self.assertEqual(parent.recv(128), b"fatal")
        self.assertEqual(rc, 1)
        self.assertTrue(engine.closed)
        with self.assertRaises(OSError) as closed:
            _ = os.fstat(fd)
        self.assertEqual(closed.exception.errno, errno.EBADF)

    def test_fixed_engine_fails_closed(self) -> None:
        _, child = self.pair()
        engine = Engine()
        fd = child.detach()
        cfg = server.ServerConfig(port=0, qwen4=True)
        engine.dynamic_kv = False
        hooks = replace(
            cli_common.hooks_from_cli_module(),
            stop_on_signals=lambda: None,
            say=lambda *_: None,
            sleep=lambda _: self.fail("entered serve loop"),
        )
        with self.assertRaisesRegex(YasakaniError, "dynamic Qwen4"):
            cli_common.run_serve(
                cfg, cfg, lambda *_: (engine, object(), None, []), hooks=hooks
            )
        self.assertTrue(engine.closed)
        with self.assertRaises(OSError):
            os.fstat(fd)

    def test_serve_consumes_descriptor_and_releases_engine(self) -> None:
        parent, child = self.pair()
        engine = Engine()
        fd = child.detach()
        cfg = server.ServerConfig(port=0, qwen4=True)
        parent.send(b"limit 1024")
        ticks = 0

        def tick(_: float) -> None:
            nonlocal ticks
            ticks += 1
            if ticks == 2:
                self.assertEqual(parent.recv(128), b"ok 4096 1024 512 65536")
                self.assertNotIn("YSKN_Q4_KV_CONTROL_FD", os.environ)
                self.assertFalse(os.get_inheritable(fd))
                raise KeyboardInterrupt

        hooks = replace(
            cli_common.hooks_from_cli_module(),
            stop_on_signals=lambda: None,
            say=lambda *_: None,
            sleep=tick,
        )
        rc = cli_common.run_serve(
            cfg, cfg, lambda *_: (engine, object(), None, []), hooks=hooks
        )
        self.assertEqual(rc, 0)
        self.assertTrue(engine.closed)
        self.assertEqual(engine.limit, 1024)
        with self.assertRaises(OSError):
            os.fstat(fd)
        with socket.socket() as probe:
            self.assertNotEqual(probe.connect_ex((cfg.host, cfg.port)), 0)
