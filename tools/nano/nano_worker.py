# SPDX-License-Identifier: Apache-2.0
"""Single-owner, deadline-bounded pipe protocol for yskn_nano on POSIX."""
from __future__ import annotations

import math
import os
import re
import selectors
import socket
import subprocess
import threading
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass

from .nano_request import Generation, Policy


class WorkerError(Exception):
    """The pipe can no longer be trusted."""


class Refused(Exception):
    """The worker sent a terminal ERR, so the next request is safe."""


class Gone(Exception):
    """The client left before the end of its turn."""


@dataclass(frozen=True, slots=True)
class Result:
    generated: int
    prompt: int
    reason: str


@dataclass(frozen=True, slots=True)
class Turn:
    request: Generation
    client: socket.socket
    token: Callable[[int], None]


class Worker:
    """The server holds the admission lock through parsing, generation and drain."""
    startup_s = 600.0
    generation_s = 600.0
    drain_s = 5.0

    def __init__(self, command: list[str], policy: Policy, stopping: threading.Event | None = None):
        self.policy = policy
        self.rid = 0
        self.stopping = threading.Event()
        self.buffer = bytearray()
        self.cancel: socket.socket | None = None
        args = [*command, "--serve", "--max-context", str(policy.context), "--kv", "int8"]
        if policy.vision:
            args.append("--vision")
        if policy.cache_mib:
            args.extend(["--cache-mib", str(policy.cache_mib)])
        descriptors: tuple[int, ...] = ()
        try:
            with ExitStack() as startup:
                if policy.cancel:
                    self.cancel, peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
                    startup.enter_context(peer)
                    self.cancel.setblocking(False)
                    descriptors = (peer.fileno(),)
                    args.extend(["--cancel-fd", str(peer.fileno())])
                self.proc = subprocess.Popen(
                    args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0, pass_fds=descriptors)
        except OSError:
            if self.cancel:
                self.cancel.close()
            raise
        ready = False
        try:
            if self.proc.stdin is None or self.proc.stdout is None:
                raise WorkerError("no worker pipes")
            self.writer = self.proc.stdin.fileno()
            self.reader = self.proc.stdout.fileno()
            os.set_blocking(self.writer, False)
            os.set_blocking(self.reader, False)
            self._handshake(stopping)
            ready = True
        finally:
            if not ready:
                self.close(force=True)

    def alive(self) -> bool:
        return not self.stopping.is_set() and self.proc.poll() is None

    def close(self, force: bool = False) -> None:
        self.stopping.set()
        try:
            if self.proc.poll() is None:
                try:
                    if force or os.write(self.writer, b"QUIT\n") != 5:
                        self.proc.kill()
                    self.proc.wait(timeout=2)
                except (OSError, subprocess.TimeoutExpired):
                    self.proc.kill()
                    self.proc.wait(timeout=2)
        finally:
            if self.cancel:
                self.cancel.close()
            if self.proc.stdin:
                self.proc.stdin.close()
            if self.proc.stdout:
                self.proc.stdout.close()

    def _receive(self) -> None:
        block = os.read(self.reader, 8192)
        if not block:
            raise WorkerError("worker EOF")
        self.buffer.extend(block)

    def _line(self) -> bytes | None:
        pos = self.buffer.find(b"\n")
        if pos > 16384 or (pos < 0 and len(self.buffer) > 16384):
            raise WorkerError("worker frame too large")
        if pos < 0:
            return None
        line = bytes(self.buffer[:pos])
        del self.buffer[:pos+1]
        return line

    def _handshake(self, stopping: threading.Event | None) -> None:
        end = time.monotonic() + self.startup_s
        with selectors.DefaultSelector() as sel:
            sel.register(self.reader, selectors.EVENT_READ)
            for _ in range(64):
                while (line := self._line()) is None:
                    left = end - time.monotonic()
                    if stopping is not None and stopping.is_set():
                        raise WorkerError("startup interrupted")
                    if left <= 0:
                        raise WorkerError("worker startup timeout")
                    if sel.select(min(0.2, left)):
                        self._receive()
                if line.startswith(b"INFO "):
                    continue
                if line == f"READY {self.policy.context} stop".encode() and not self.buffer:
                    return
                break
        raise WorkerError("unexpected worker handshake")

    def run(self, turn: Turn) -> Result:
        self.rid += 1
        try:
            with selectors.DefaultSelector() as sel:
                sel.register(turn.client, selectors.EVENT_READ)
                sel.register(self.reader, selectors.EVENT_READ)
                for key, _ in sel.select(0):
                    if key.fd == self.reader:
                        raise WorkerError("unsolicited output")
                    raise Gone
                return self._exchange(sel, turn)
        except (WorkerError, OSError, ValueError, IndexError, KeyError, OverflowError, RecursionError) as exc:
            self.close(force=True)
            raise WorkerError("worker unavailable") from exc

    def _exchange(self, sel: selectors.BaseSelector, turn: Turn) -> Result:
        request = turn.request
        pending = memoryview(request.command(self.rid if self.cancel else None))
        deadline = time.monotonic() + self.generation_s
        sel.register(self.writer, selectors.EVENT_WRITE)
        count = 0
        draining = False

        def disconnect() -> None:
            nonlocal draining, deadline
            sel.unregister(turn.client)
            draining = True
            if self.cancel:
                self.cancel.send(str(self.rid).encode("ascii"))
                deadline = time.monotonic() + self.drain_s

        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                if not draining:
                    disconnect()
                raise WorkerError("worker timeout")
            if self.stopping.is_set():
                if not self.cancel:
                    raise WorkerError("shutdown during generation")
                if not draining:
                    disconnect()
            line = self._line()
            for key, _ in sel.select(0 if line is not None else min(0.2, left)):
                if key.fileobj is turn.client:
                    # One request per connection: EOF, reset or pipelined bytes
                    # all end the turn, even before the first prefill output.
                    disconnect()
                elif key.fd == self.writer:
                    pending = pending[os.write(self.writer, pending[:65536]):]
                    if not pending:
                        sel.unregister(self.writer)
                elif line is None:
                    if pending:
                        raise WorkerError("unsolicited worker output")
                    self._receive()
            if line is None:
                continue
            if re.fullmatch(rb"T [0-9]{1,9}", line):
                count += 1
                if count > request.limit:
                    raise WorkerError("too many tokens")
                if not draining:
                    try:
                        turn.token(int(line[2:]))
                    except OSError:
                        disconnect()
                continue
            if self.buffer:
                raise WorkerError("trailing output")
            if line.startswith(b"ERR ") and len(line) > 4:
                if draining:
                    raise Gone
                raise Refused
            result = self._done(line, count, request)
            if draining:
                raise Gone
            return result

    def _done(self, line: bytes, count: int, request: Generation) -> Result:
        parts = line.split()
        if (len(parts) < 6 or parts[0] != b"DONE" or parts[5] not in (b"stop", b"length")
                or not parts[1].isdigit() or not parts[2].isdigit()
                or not all(math.isfinite(float(v)) and float(v) >= 0 for v in parts[3:5])):
            raise WorkerError("bad completion")
        prompt = int(parts[2])
        if (count != int(parts[1]) or prompt < len(request.ids)
                or (not request.images and prompt != len(request.ids))
                or prompt + request.limit > self.policy.context):
            raise WorkerError("inconsistent token count")
        return Result(count, prompt, parts[5].decode("ascii"))
