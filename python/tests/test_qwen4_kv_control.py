# SPDX-License-Identifier: Apache-2.0
"""Exercise the private supervisor channel with real sockets and the serve loop."""

from __future__ import annotations

import os
import socket
import threading
import unittest
from dataclasses import replace
from unittest.mock import patch

from yasakani import cli_common, server
from yasakani._native import YasakaniError
from yasakani.qwen4_kv_control import inherited_socket, service_control


class Engine:
    dynamic_kv = True
    limit = 4096
    closed = False

    def kv_control(self, *, limit: int = 0) -> dict[str, int]:
        if limit:
            if not 512 <= limit <= 4096:
                raise YasakaniError("would discard the live prefix or exceed capacity")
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
            parent.send(request)
            service_control(child, engine, lock)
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
        self.assertEqual(exchange(b"status"), b"ok 4096 4096 512 65536")
        self.assertEqual(exchange(b"limit 512"), b"ok 4096 512 512 65536")
        self.assertEqual(exchange(b"limit 4096"), b"ok 4096 4096 512 65536")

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

    def test_fixed_engine_fails_closed(self) -> None:
        _, child = self.pair()
        engine = Engine()
        fd = child.detach()
        cfg = server.ServerConfig(port=0)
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
        cfg = server.ServerConfig(port=0)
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
