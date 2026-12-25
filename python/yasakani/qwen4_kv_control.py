# SPDX-License-Identifier: Apache-2.0
"""Optional private supervisor channel for a single dynamic Qwen4 engine."""

from __future__ import annotations

import os
import socket
from collections.abc import Generator
from contextlib import contextmanager, suppress
from typing import Protocol

from ._native import YasakaniError
from .env_config import get_env
from .qwen4_native import (
    STATUS_ERR_CTX_FULL,
    STATUS_ERR_INVALID_ARG,
    STATUS_ERR_KV_RESERVE,
    KvReservationError,
    Qwen4Error,
)


class KvEngine(Protocol):
    def kv_control(self, *, limit: int = 0) -> dict[str, int]: ...
    def close(self) -> None: ...


class GenerationLock(Protocol):
    def acquire(self, blocking: bool = True) -> bool: ...
    def release(self) -> None: ...


@contextmanager
def control_channel(*, qwen4: bool) -> Generator[socket.socket | None, None, None]:
    """Own the descriptor across family validation, HTTP bind, setup and serving."""
    if get_env("YSKN_Q4_KV_CONTROL_FD") is None:
        yield None
        return
    with inherited_socket() as channel:
        if not qwen4:
            raise YasakaniError("KV control requires a single dynamic Qwen4 CUDA engine")
        yield channel


def inherited_socket() -> socket.socket:
    """Take ownership of one end of a supervisor-created Unix datagram pair."""
    raw = os.environ.pop("YSKN_Q4_KV_CONTROL_FD")
    if os.name != "posix" or not raw.isascii() or not raw.isdecimal() or len(raw) > 10:
        raise YasakaniError("KV control requires an inherited Unix socket descriptor")
    fd = int(raw)
    if not 3 <= fd <= 2**31 - 1:
        raise YasakaniError("Invalid KV control descriptor")
    try:
        channel = socket.socket(fileno=fd)
        try:
            if (
                channel.family != socket.AF_UNIX
                or channel.type != socket.SOCK_DGRAM
                or channel.getsockname()
                or channel.getpeername()
            ):
                raise YasakaniError(
                    "KV control requires an anonymous Unix datagram pair"
                )
            channel.set_inheritable(False)
            channel.setblocking(False)
            return channel
        except (OSError, YasakaniError):
            channel.close()
            raise
    except OSError as exc:
        raise YasakaniError("Cannot open KV control socket") from exc


def _reply(request: bytes, engine: KvEngine, generation: GenerationLock) -> bytes:
    limit = 0
    if request != b"status":
        digits = request.removeprefix(b"limit ")
        if (
            digits == request
            or len(digits) > 7
            or not digits.isdigit()
            or digits.startswith(b"0")
        ):
            return b"invalid"
        limit = int(digits)
    if not generation.acquire(blocking=False):
        return b"busy"
    try:
        info = engine.kv_control(limit=limit)
    except ValueError:
        return b"refused"
    except Qwen4Error as error:
        if isinstance(error, KvReservationError) and error.status == STATUS_ERR_KV_RESERVE:
            return b"refused"
        if limit and error.status in (STATUS_ERR_INVALID_ARG, STATUS_ERR_CTX_FULL):
            return b"refused"
        # A failed VMM unmap poisons the page pool. Retire the handle before
        # a queued request can take the generation lock.
        engine.close()
        return b"fatal"
    finally:
        generation.release()
    return (
        f"ok {info['capacity']} {info['limit']} {info['position']} {info['mapped_bytes']}"
    ).encode("ascii")


def service_control(
    channel: socket.socket, engine: KvEngine, generation: GenerationLock
) -> bool:
    """Handle at most one datagram. Return False only if the engine was retired."""
    try:
        # Read more than the longest valid message so truncation cannot create a command.
        request = channel.recv(64)
    except OSError:
        return True
    reply = _reply(request, engine, generation)
    # Dropping a reply (including ENOBUFS) cannot undo a limit or a fatal error.
    with suppress(OSError):
        _ = channel.send(reply)
    return reply != b"fatal"
