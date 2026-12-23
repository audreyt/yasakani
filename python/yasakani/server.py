# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""OpenAI-compatible HTTP server (chat completions, streaming) around one engine.

* Listens on 127.0.0.1 by default.  The ``Host`` header must name the address the server is bound to, and a request that carries an
  ``Origin`` must come from that same address (so a web page open in your browser cannot talk to the server).  To serve other
  machines use ``--host 0.0.0.0 --api-key KEY``.
* One request is generated at a time; the others wait.  With ``--parallel N`` (experimental) up to N requests are generated at once
  (yasakani/sched.py); more wait, and with more than ``--max-queue`` waiting a request is answered 503 with ``Retry-After``.
* A stream carries one chunk per token (several chunks arrive together, about 64 times a second on Windows).
* Tool calling: ``tools`` (functions) with ``tool_choice`` "auto" or "none".  The model's own chat template describes the tools to
  the model; the calls it writes come back as ``tool_calls`` (in a stream: one chunk per finished call, with the whole arguments).
  ``tool_choice`` "required" or a named function is accepted but not enforced for Qwen3.8 models (no constrained decoding): it runs
  as "auto", with only the named function offered when one is named.  Inkling-2 model folders enforce it (yasakani/inkling2.py):
  after the thinking the call header is written for the model (a named function, or "required" with one function), or with
  "required" and several functions the model may write nothing but one of the offered names as the header (constrained decoding
  of the name).  The reply then ends after that call (one call per reply).  The arguments are the model's own (not checked
  against the schema), and a reply cut by max_tokens before the call has none.
* ``thinking_budget`` (a request field; the default comes from the environment variable YASAKANI_THINKING_BUDGET, 0 = no limit):
  when the thinking has taken that many tokens it is closed and the model goes on to the answer.
* Optional still-image input through ``image_url`` (Qwen3.8: configure --mmproj, --llama-dir and --vision-model; Inkling-2 Mini:
  on by itself when the model folder has its image tower, ``--vision off`` turns it off; the Linux
  engine of the published folder encodes on the GPU as well).  ``/v1/models`` says whether the model
  reads images (``"vision"``); image tokens count as prompt tokens in ``usage``.
  Not supported (answered with 400): the old ``functions`` / ``function_call`` fields,
  ``n`` > 1, ``logprobs``.
"""
from __future__ import annotations

import collections
import hashlib
import hmac
import json
import math
import os
import re
import select
import socket
import sys
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Dict, Optional, Sequence

import numpy as np

from . import anthropic, api_common, clairic, grammar, responses, steer, systemone
from ._native import YasakaniError
from .api_common import SamplingAndLimits, SingleToolGate, make_tool_call_id, parse_sampling_and_limits
from .chat import (IMAGE_PART_TYPES, REASONING_EFFORT_ALIASES, ChatParams, ChatRunner, RequestError, Usage, clean_messages,
                   clean_tools, parse_num as _num)
from .env_config import get_env, get_env_bool
from .extensions import ExtensionContext, ExtensionRegistry, default_extension_registry

MAX_BODY = 64 * 1024 * 1024
LOOPBACK = ("127.0.0.1", "localhost", "[::1]")
DEFAULT_PREFIX_CACHE_MB = 512
SSE_KEEPALIVE_INTERVAL_S = 15.0
SSE_CANCEL_POLL_S = 0.5


class PrefixCacheIndex:
    """Bounded host-RAM LRU telemetry index tracking multi-turn conversation token prefixes across interleaved sessions.

    Measures cross-session prompt prefix overlap (hits and matched tokens) for ``GET /metrics``; actual prefill
    skipping is performed by the native engine's live KV/state prefix cache (reported via ``Usage.cached_tokens``).
    """

    _SCAN_LIMIT = 128

    def __init__(self, max_mb: int = DEFAULT_PREFIX_CACHE_MB):
        self.max_bytes = max(0, int(max_mb)) * 1024 * 1024
        self._lock = threading.Lock()
        self._entries: "collections.OrderedDict[bytes, tuple[np.ndarray, int]]" = collections.OrderedDict()
        self._bytes_used = 0
        self._hits_total = 0
        self._matched_tokens_total = 0

    def record(self, prompt_ids: Sequence[int]) -> int:
        """Record ``prompt_ids`` in the LRU telemetry index and return the longest common prefix length matched."""
        if self.max_bytes <= 0:
            return 0
        arr = np.ascontiguousarray(np.asarray(prompt_ids, dtype=np.int32).ravel())
        if arr.size == 0:
            return 0
        raw = arr.tobytes()
        nbytes = len(raw)
        key = hashlib.sha256(raw).digest()
        with self._lock:
            best_lcp = 0
            best_key: Optional[bytes] = None
            best_len = 0
            checked = 0
            for ek, (earr, _) in reversed(self._entries.items()):
                k = min(int(arr.size), int(earr.size))
                if k > best_lcp:
                    diff = np.flatnonzero(arr[:k] != earr[:k])
                    lcp = int(diff[0]) if diff.size else k
                    if lcp > best_lcp:
                        best_lcp = lcp
                        best_key = ek
                        best_len = int(earr.size)
                checked += 1
                if checked >= self._SCAN_LIMIT:
                    break
            if best_lcp > 0:
                self._hits_total += 1
                self._matched_tokens_total += best_lcp
                if best_key is not None and best_key != key and best_lcp == best_len:
                    _, old_b = self._entries.pop(best_key)
                    self._bytes_used -= old_b
                elif best_key is not None and best_key in self._entries:
                    self._entries.move_to_end(best_key)
            if nbytes <= self.max_bytes:
                if key in self._entries:
                    self._entries.move_to_end(key)
                else:
                    self._entries[key] = (arr, nbytes)
                    self._bytes_used += nbytes
                while self._bytes_used > self.max_bytes and self._entries:
                    _, (_, ev_b) = self._entries.popitem(last=False)
                    self._bytes_used -= ev_b
            return best_lcp

    def snapshot(self) -> Dict[str, int]:
        with self._lock:
            return dict(
                prefix_cache_entries=len(self._entries),
                prefix_cache_hits_total=self._hits_total,
                prefix_cache_matched_tokens_total=self._matched_tokens_total,
                prefix_cache_bytes=self._bytes_used,
                prefix_cache_capacity_bytes=self.max_bytes,
            )


class ServerMetrics:
    """Thread-safe server telemetry counters exposed via ``GET /metrics`` and ``GET /health``."""

    def __init__(self):
        self._lock = threading.Lock()
        self.requests_total = 0
        self.requests_error_total = 0
        self.requests_inflight = 0
        self.prompt_tokens_total = 0
        self.cached_tokens_total = 0
        self.completion_tokens_total = 0
        self.reasoning_tokens_total = 0
        self.draft_proposed_total = 0
        self.draft_accepted_total = 0
        self.prefill_seconds_total = 0.0
        self.generation_seconds_total = 0.0

    def on_request_start(self) -> None:
        with self._lock:
            self.requests_total += 1
            self.requests_inflight += 1

    def on_request_end(self, *, errored: bool = False) -> None:
        with self._lock:
            self.requests_inflight = max(0, self.requests_inflight - 1)
            if errored:
                self.requests_error_total += 1

    def record_usage(self, u: Usage) -> None:
        with self._lock:
            self.prompt_tokens_total += max(0, int(u.prompt_tokens))
            self.cached_tokens_total += max(0, int(u.cached_tokens))
            self.completion_tokens_total += max(0, int(u.completion_tokens))
            self.reasoning_tokens_total += max(0, int(u.reasoning_tokens))
            self.draft_proposed_total += max(0, int(u.draft_n))
            self.draft_accepted_total += max(0, int(u.draft_n_accepted))
            self.prefill_seconds_total += max(0.0, float(u.prefill_ms)) / 1000.0
            self.generation_seconds_total += max(0.0, float(u.gen_ms)) / 1000.0

    def snapshot(self) -> Dict[str, object]:
        with self._lock:
            draft_rate = (round(self.draft_accepted_total / self.draft_proposed_total, 4)
                          if self.draft_proposed_total > 0 else 0.0)
            return dict(
                requests_total=self.requests_total,
                requests_error_total=self.requests_error_total,
                requests_inflight=self.requests_inflight,
                prompt_tokens_total=self.prompt_tokens_total,
                cached_tokens_total=self.cached_tokens_total,
                completion_tokens_total=self.completion_tokens_total,
                reasoning_tokens_total=self.reasoning_tokens_total,
                draft_proposed_total=self.draft_proposed_total,
                draft_accepted_total=self.draft_accepted_total,
                prefill_seconds_total=self.prefill_seconds_total,
                generation_seconds_total=self.generation_seconds_total,
                draft_accept_rate=draft_rate,
            )

    def render_prometheus(self, prefix_cache: Optional[PrefixCacheIndex] = None) -> str:
        """Render standard Prometheus 0.0.4 text exposition lines."""
        s = self.snapshot()
        pc = prefix_cache.snapshot() if prefix_cache is not None else dict(
            prefix_cache_entries=0, prefix_cache_hits_total=0, prefix_cache_matched_tokens_total=0,
            prefix_cache_bytes=0, prefix_cache_capacity_bytes=0,
        )
        lines = [
            "# HELP yasakani_requests_total Total chat completion requests received.",
            "# TYPE yasakani_requests_total counter",
            "yasakani_requests_total %d" % s["requests_total"],
            "# HELP yasakani_requests_error_total Total chat completion requests that ended with an error.",
            "# TYPE yasakani_requests_error_total counter",
            "yasakani_requests_error_total %d" % s["requests_error_total"],
            "# HELP yasakani_requests_inflight Chat completion requests currently in flight.",
            "# TYPE yasakani_requests_inflight untyped",
            "yasakani_requests_inflight %d" % s["requests_inflight"],
            "# HELP yasakani_prompt_tokens_total Total prompt tokens processed.",
            "# TYPE yasakani_prompt_tokens_total counter",
            "yasakani_prompt_tokens_total %d" % s["prompt_tokens_total"],
            "# HELP yasakani_cached_tokens_total Total prompt tokens served from prefix cache.",
            "# TYPE yasakani_cached_tokens_total counter",
            "yasakani_cached_tokens_total %d" % s["cached_tokens_total"],
            "# HELP yasakani_completion_tokens_total Total completion tokens generated.",
            "# TYPE yasakani_completion_tokens_total counter",
            "yasakani_completion_tokens_total %d" % s["completion_tokens_total"],
            "# HELP yasakani_reasoning_tokens_total Total reasoning tokens generated.",
            "# TYPE yasakani_reasoning_tokens_total counter",
            "yasakani_reasoning_tokens_total %d" % s["reasoning_tokens_total"],
            "# HELP yasakani_draft_proposed_total Total speculative draft tokens proposed.",
            "# TYPE yasakani_draft_proposed_total counter",
            "yasakani_draft_proposed_total %d" % s["draft_proposed_total"],
            "# HELP yasakani_draft_accepted_total Total speculative draft tokens accepted.",
            "# TYPE yasakani_draft_accepted_total counter",
            "yasakani_draft_accepted_total %d" % s["draft_accepted_total"],
            "# HELP yasakani_prefill_seconds_total Total prompt prefill duration in seconds.",
            "# TYPE yasakani_prefill_seconds_total counter",
            "yasakani_prefill_seconds_total %.6f" % s["prefill_seconds_total"],
            "# HELP yasakani_generation_seconds_total Total token generation duration in seconds.",
            "# TYPE yasakani_generation_seconds_total counter",
            "yasakani_generation_seconds_total %.6f" % s["generation_seconds_total"],
            "# HELP yasakani_prefix_cache_entries Active conversation prefixes tracked in host RAM.",
            "# TYPE yasakani_prefix_cache_entries untyped",
            "yasakani_prefix_cache_entries %d" % pc["prefix_cache_entries"],
            "# HELP yasakani_prefix_cache_hits_total Total host-RAM conversation prefix cache hits.",
            "# TYPE yasakani_prefix_cache_hits_total counter",
            "yasakani_prefix_cache_hits_total %d" % pc["prefix_cache_hits_total"],
            "# HELP yasakani_prefix_cache_matched_tokens_total Total prompt prefix tokens matched in the host-RAM index.",
            "# TYPE yasakani_prefix_cache_matched_tokens_total counter",
            "yasakani_prefix_cache_matched_tokens_total %d" % pc["prefix_cache_matched_tokens_total"],
            "# HELP yasakani_prefix_cache_bytes Current host-RAM bytes used by the conversation prefix index.",
            "# TYPE yasakani_prefix_cache_bytes untyped",
            "yasakani_prefix_cache_bytes %d" % pc["prefix_cache_bytes"],
            "# HELP yasakani_prefix_cache_capacity_bytes Configured host-RAM byte limit for the conversation prefix index.",
            "# TYPE yasakani_prefix_cache_capacity_bytes untyped",
            "yasakani_prefix_cache_capacity_bytes %d" % pc["prefix_cache_capacity_bytes"],
        ]
        return "\n".join(lines) + "\n"


class ServerConfig:
    def __init__(self, host="127.0.0.1", port=8765, api_key=None, model_id="qwen3.8-27b", default_max_tokens=32768,
                 max_tokens_cap=None, default_thinking_budget=None, hf_inkling2=False, prefix_cache_mb=DEFAULT_PREFIX_CACHE_MB,
                 qwen4=False, default_seed: Optional[int] = None, steer_specs: Sequence[str] = ()):
        self.host, self.port, self.api_key, self.model_id = host, int(port), api_key, model_id
        self.default_max_tokens, self.max_tokens_cap = int(default_max_tokens), max_tokens_cap
        self.hf_inkling2 = bool(hf_inkling2)               # the Inkling-2 engine of #28 (a folder without yasakani.json)
        self.qwen4: bool = bool(qwen4)
        self.prefix_cache_mb = max(0, int(prefix_cache_mb))
        self.default_seed = None if default_seed is None else int(default_seed)
        self.steer_specs: Tuple[str, ...] = tuple(str(x) for x in (steer_specs or ()))
        self.decisions_only = False
        if default_thinking_budget is None:               # no command-line option yet: the starter of the harness sets the variable
            try:
                default_thinking_budget = int(get_env("YSKN_THINKING_BUDGET", "YASAKANI_THINKING_BUDGET") or 0)
            except ValueError:
                default_thinking_budget = 0
        self.default_thinking_budget = max(0, int(default_thinking_budget))
        self.sampling_defaults = {}                       # the model's defaults (temperature, top_p, top_k); empty: those of Qwen3.8
        self.effort_aliases = None                        # accepted reasoning_effort values; None: REASONING_EFFORT_ALIASES
        self.keep_tool_ids = False                        # keep tool_call ids / tool_call_id / name of tool messages (Inkling-2)
        self.vision_parts = False                         # image parts are checked by the model's runner (Inkling-2 model folders)
        self.vision_problem = ""                          # why that model reads no images (the message of a refused image)
        self.loop_passes = 1                              # Looped Qwen3.8 passes (1 = off, 2..3 = active)
        self.loop_omega = 0.0                             # LoopCD-Hidden weight
        self.loop_think_only = True                       # LoopCD gated to <think>...</think> only
        if self.qwen4:
            from .qwen4_runner import configure_server_config
            configure_server_config(self)

    @property
    def supports_response_format(self) -> bool:
        """Whether ``response_format`` / ``output_config.format`` constrained decoding is supported."""
        return not self.hf_inkling2


# Where coding agents put their conversation id, first match wins: headers (Pi, OpenCode, Codex, Claude Code), then body fields.
SESSION_HEADERS = ("x-session-id", "session_id", "session-id", "x-session-affinity", "x-claude-code-session-id")
_SAFE_ID = re.compile(r"[A-Za-z0-9._:@-]{1,128}")


def _clean_id(value) -> Optional[str]:
    """A client id as logged: kept as sent when short and plain, else ``h:`` plus 16 hex of its SHA-256; None if empty."""
    if not isinstance(value, str) or not value.strip():
        return None
    value = value.strip()
    if _SAFE_ID.fullmatch(value):
        return value
    return "h:" + hashlib.sha256(value.encode("utf-8", "replace")).hexdigest()[:16]


def session_ident(headers, body) -> tuple:
    """``(session, source, parent_session)`` from what the client sent, whatever the agent: the session-id headers in
    SESSION_HEADERS order, then the body's ``prompt_cache_key``, then the ``_session_<id>`` part of Anthropic
    ``metadata.user_id``.  ``parent_session`` comes from ``x-parent-session-id`` (OpenCode subagents)."""
    sid = src = None
    for name in SESSION_HEADERS:
        sid = _clean_id(headers.get(name))
        if sid is not None:
            src = name
            break
    if sid is None and isinstance(body, dict):
        sid = _clean_id(body.get("prompt_cache_key"))
        if sid is not None:
            src = "prompt_cache_key"
        else:
            meta = body.get("metadata")
            uid = meta.get("user_id") if isinstance(meta, dict) else None
            if isinstance(uid, str) and "_session_" in uid:
                sid = _clean_id(uid.rsplit("_session_", 1)[1])
                src = "metadata.user_id" if sid is not None else None
    return sid, src, _clean_id(headers.get("x-parent-session-id"))


def conversation_hash(messages) -> Optional[str]:
    """16 hex of the SHA-256 of the conversation's start (its messages up to the first user message): the same for every
    turn of one conversation, whatever the client, until the client rewrites that start (a compaction).  None: no messages."""
    if not messages:
        return None
    head = []
    for m in messages:
        head.append(m)
        if isinstance(m, dict) and m.get("role") == "user":
            break
    blob = json.dumps(head, sort_keys=True, ensure_ascii=False, default=lambda o: "<%s>" % type(o).__name__)
    return hashlib.sha256(blob.encode("utf-8", "replace")).hexdigest()[:16]


class RequestLog:
    """Opt-in per-request telemetry: with ``YASAKANI_REQUEST_LOG=1`` every chat request writes one ``yasakani-request {json}``
    line to stderr after its answer (counts and timings including ttft_ms and loop_guard counts, plus the client's session id
    and a hash of the conversation start: never prompt text, other headers, keys or the client address).  Off (unset or 0)
    it writes nothing."""

    CONV_CACHE_KEYS = ("saves", "restores", "exact_hits", "tokens_avoided", "dropped")

    def __init__(self, enabled: bool):
        self.enabled = bool(enabled)
        self._lock = threading.Lock()
        self._n = 0

    @classmethod
    def from_env(cls) -> "RequestLog":
        return cls(get_env_bool("YSKN_REQUEST_LOG", "YASAKANI_REQUEST_LOG", default=False))

    def begin(self, conv_cache_status: Optional[dict]) -> Optional["RequestRecord"]:
        if not self.enabled:
            return None
        with self._lock:
            self._n += 1
            n = self._n
        return RequestRecord(n, conv_cache_status, write_lock=self._lock)


class RequestRecord:
    """One request's telemetry, from its arrival to the end of its answer (see RequestLog)."""

    def __init__(self, rid: int, conv_cache_status: Optional[dict], *, write_lock: Optional[threading.Lock] = None):
        self.id = rid
        self.t = time.time()
        self._t0 = time.monotonic()
        self._locked: Optional[float] = None
        self._usage: Optional[Usage] = None
        self._cc0 = conv_cache_status
        self._write_lock = write_lock
        self.outcome: Optional[str] = None                 # set on the way: "rejected" or "client_gone"
        self.session: Optional[str] = None                 # session_ident(): the client's conversation id and where it came from
        self.session_src: Optional[str] = None
        self.parent_session: Optional[str] = None
        self.conv: Optional[str] = None                    # conversation_hash() of the parsed request

    def locked(self) -> None:
        if self._locked is None:
            self._locked = time.monotonic()

    def usage(self, u: Usage) -> None:
        self._usage = u

    def finish(self, status: str, conv_cache_status: Optional[dict], *, stream: bool) -> dict:
        u = self._usage
        if u is not None and u.queue_ms is not None:     # served by the scheduler (--parallel N): its wait for a stream slot
            wait = round(float(u.queue_ms), 1)
        elif self._locked is not None:                   # one request at a time: its wait for the generation lock
            wait = round((self._locked - self._t0) * 1000.0, 1)
        else:
            wait = None
        cc = None
        if self._cc0 is not None and conv_cache_status is not None:
            cc = {k: conv_cache_status.get(k, 0) - self._cc0.get(k, 0) for k in RequestLog.CONV_CACHE_KEYS}
        num = (lambda v: v) if u is not None else (lambda v: None)
        # No common first-token callback for all paths: use wait plus the first prompt reading, not all-stage prefill_ms.
        ttft = round((wait or 0.0) + float(u.prompt_ms), 1) if u is not None else None
        guard = ({k: u.loop_guard[k] for k in ("period", "run", "at", "tokens_before", "answer_tokens", "extra_tokens")
                  if k in u.loop_guard and type(u.loop_guard[k]) is int} if u is not None and isinstance(u.loop_guard, dict) else None)
        return dict(
            id=self.id, t=round(self.t, 3), wait_ms=wait,
            prompt_tokens=num(u and int(u.prompt_tokens)), cached_tokens=num(u and int(u.cached_tokens)),
            new_tokens=num(u and int(u.prompt_tokens) - int(u.cached_tokens)),
            prefill_ms=num(u and round(float(u.prefill_ms), 1)), gen_ms=num(u and round(float(u.gen_ms), 1)),
            completion_tokens=num(u and int(u.completion_tokens)), reasoning_tokens=num(u and int(u.reasoning_tokens)),
            total_ms=round((time.monotonic() - self._t0) * 1000.0, 1), status=status, finish=num(u and u.finish),
            stream=bool(stream), conv_cache=cc, ttft_ms=ttft, loop_guard=guard,
            session=self.session, session_src=self.session_src, parent_session=self.parent_session, conv=self.conv,
        )

    def emit(self, status: str, conv_cache_status: Optional[dict], *, stream: bool) -> None:
        try:
            line = "yasakani-request " + json.dumps(self.finish(status, conv_cache_status, stream=stream), separators=(",", ":"))
            if self._write_lock is not None:
                with self._write_lock:
                    sys.stderr.write(line + "\n")
                    sys.stderr.flush()
            else:
                sys.stderr.write(line + "\n")
                sys.stderr.flush()
        except Exception:                                    # noqa: BLE001 - telemetry never breaks a request
            pass


def _conv_cache_status(state: "ApiState") -> Optional[dict]:
    """The single engine's conversation-cache counters (as /health shows them), or None."""
    if state.sched is not None:
        return None
    q4cache = getattr(getattr(state.runner, "engine", None), "conv_cache", None)
    if q4cache is None:
        return None
    try:
        st = q4cache.status()
    except Exception:                                        # noqa: BLE001
        return None
    return st if isinstance(st, dict) else None


class ApiState:
    def __init__(self, cfg: ServerConfig, *, extensions: Optional[ExtensionRegistry] = None):
        self.cfg = cfg
        self.runner: Optional[ChatRunner] = None          # None while the model loads
        self.gen_lock = threading.Lock()
        self.version = ""
        self.sched = None                                   # serve --parallel N (N >= 2): the scheduler (yasakani.sched); None: gen_lock
        self.image_lock = threading.Lock()                  # with the scheduler: images are read and encoded one request at a time
        self.metrics = ServerMetrics()
        self.request_log = RequestLog.from_env()            # YASAKANI_REQUEST_LOG=1: one telemetry line per chat request
        self.prefix_cache = PrefixCacheIndex(getattr(cfg, "prefix_cache_mb", DEFAULT_PREFIX_CACHE_MB))
        self.response_store = responses.ResponseStore()
        self.extensions: ExtensionRegistry = extensions if extensions is not None else default_extension_registry()


class SingleServer(ThreadingHTTPServer):
    allow_reuse_address = False                              # Windows: SO_REUSEADDR would let two servers share one port
    daemon_threads = True

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            return                                           # the client went away: nothing to report
        super().handle_error(request, client_address)


def parse_chat_request(body: dict, cfg: ServerConfig, images: bool = False, *,
                       _limits: Optional[SamplingAndLimits] = None) -> ChatParams:
    """``images``: image input is configured.  Without it an image part is refused here, before the request waits for the GPU."""
    if not isinstance(body, dict):
        raise RequestError("the request body must be a JSON object")
    for key in ("functions", "function_call"):
        if body.get(key):
            raise RequestError("%s is not supported; use tools" % key)
    tools = clean_tools(body.get("tools"))
    choice = body.get("tool_choice")
    forced = None
    if isinstance(choice, dict) and choice.get("type") == "function" and isinstance(choice.get("function"), dict):
        forced = choice["function"].get("name")
        if not isinstance(forced, str) or not forced:
            raise RequestError("tool_choice of the type function needs function.name (a non-empty string)")
        tools = [t for t in tools or [] if t["function"]["name"] == forced]
        if not tools:
            raise RequestError("tool_choice names a function that is not in tools: %s" % json.dumps(forced)[:80])
    if choice == "none":
        tools = None
    elif choice == "required" or forced:
        # Qwen3.8: the engine has no constrained decoding, so a call cannot be enforced: the request runs as "auto" (with only
        # the named function offered, when one is named) and the model is left to make the call.  Inkling-2: enforced by its runner.
        if not tools:
            raise RequestError("tool_choice %s needs tools" % json.dumps(choice)[:80])
    elif choice not in (None, "auto"):
        raise RequestError("tool_choice %s is not supported; use \"auto\", \"none\", \"required\" or a function" % json.dumps(choice)[:80])
    if body.get("logprobs"):
        raise RequestError("logprobs is not supported")
    if body.get("n") not in (None, 1):
        raise RequestError("n must be 1 (one answer per request)")
    parallel_tc = body.get("parallel_tool_calls")
    if parallel_tc is not None and not isinstance(parallel_tc, bool):
        raise RequestError("parallel_tool_calls must be a boolean")
    rf_raw = body.get("response_format")
    try:
        response_format = grammar.validate_response_format(rf_raw)
    except ValueError as ex:
        raise RequestError(str(ex)) from ex
    if response_format is not None and not getattr(cfg, "supports_response_format", not getattr(cfg, "hf_inkling2", False)):
        raise RequestError("response_format %r is not supported for Inkling-2" % response_format.get("type"))
    messages = clean_messages(body.get("messages"), images=images, tool_ids=bool(getattr(cfg, "keep_tool_ids", False)),
                              vision_parts=bool(getattr(cfg, "vision_parts", False)), vision_problem=getattr(cfg, "vision_problem", ""))
    limits = _limits if _limits is not None else parse_sampling_and_limits(body, cfg)
    stream_opts = body.get("stream_options")
    if stream_opts is not None and not isinstance(stream_opts, dict):
        raise RequestError("stream_options must be an object")
    stop = body.get("stop") or []
    if isinstance(stop, str):
        stop = [stop]
    if not isinstance(stop, list) or len(stop) > 4 or not all(isinstance(s, str) for s in stop):
        raise RequestError("stop must be a string or a list of at most 4 strings")
    raw_kw = body.get("chat_template_kwargs")
    if raw_kw is not None and not isinstance(raw_kw, dict):
        raise RequestError("chat_template_kwargs must be an object")
    kw = dict(raw_kw) if raw_kw is not None else {}
    kw_thinking = kw.pop("thinking", None)
    if isinstance(kw_thinking, dict) and kw_thinking.get("type") in ("enabled", "disabled"):
        t_bool = kw_thinking["type"] == "enabled"
        if kw.get("enable_thinking") is None:
            kw["enable_thinking"] = t_bool
        elif isinstance(kw.get("enable_thinking"), bool) and kw["enable_thinking"] != t_bool:
            raise RequestError("conflicting enable_thinking and thinking settings")
    elif kw_thinking is not None:
        kw["thinking"] = kw_thinking
    thinking = body.get("thinking")                       # {"type": "enabled" | "disabled"}, as some clients send it
    if isinstance(thinking, dict) and thinking.get("type") in ("enabled", "disabled"):
        if kw.get("enable_thinking") is None:
            kw["enable_thinking"] = thinking["type"] == "enabled"
    if isinstance(body.get("enable_thinking"), bool):
        if kw.get("enable_thinking") is None:
            kw["enable_thinking"] = body["enable_thinking"]
    eff = body.get("reasoning_effort")
    aliases = getattr(cfg, "effort_aliases", None) or REASONING_EFFORT_ALIASES
    if eff is not None:
        if getattr(cfg, "hf_inkling2", False):           # the names of the chat template, or its number in [0, 0.99]
            if isinstance(eff, str):
                if eff.strip() not in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
                    raise RequestError("reasoning_effort must be one of none, minimal, low, medium, high, xhigh, max or a number in [0.0, 0.99]")
                kw.setdefault("reasoning_effort", eff.strip())
            elif isinstance(eff, (int, float)) and not isinstance(eff, bool) and math.isfinite(float(eff)) and 0.0 <= float(eff) <= 0.99:
                kw.setdefault("reasoning_effort", float(eff))
            else:
                raise RequestError("reasoning_effort must be one of none, minimal, low, medium, high, xhigh, max or a number in [0.0, 0.99]")
        else:
            if not isinstance(eff, str) or eff not in aliases:
                raise RequestError("reasoning_effort must be one of " + ("low, medium, high, xhigh" if aliases is REASONING_EFFORT_ALIASES
                                                                         else ", ".join(aliases)))
            kw.setdefault("reasoning_effort", aliases[eff])
    kw_tb = kw.pop("thinking_budget", None)
    tb = body.get("thinking_budget")
    if tb is None:
        tb = kw_tb
    thinking_budget = cfg.default_thinking_budget if tb is None else _num({"thinking_budget": tb}, "thinking_budget", 0, 0, None, int)
    reserve = body.get("min_answer_tokens")
    if reserve is None:
        reserve = 0
    if type(reserve) is not int or reserve < 0:
        raise RequestError("min_answer_tokens must be a non-negative integer")
    if reserve and not getattr(cfg, "supports_answer_reservation", False):
        raise RequestError("min_answer_tokens is only supported for Qwen4")
    if reserve > limits.max_tokens:
        raise RequestError("min_answer_tokens exceeds max_tokens")
    return ChatParams(
        messages=messages, max_tokens=limits.max_tokens, min_answer_tokens=reserve,
        temperature=limits.temperature,
        top_p=limits.top_p,
        top_k=limits.top_k,
        min_p=limits.min_p,
        seed=limits.seed,
        stop=list(stop), ignore_eos=limits.ignore_eos, loop_guard=limits.loop_guard,
        thinking_budget=thinking_budget, template_kwargs=kw, tools=tools,
        tool_choice="required" if tools and (choice == "required" or forced) else None,
        response_format=response_format,
        parallel_tool_calls=True if parallel_tc is None else parallel_tc,
        include_generation_details=body.get("include_generation_details") is True)


def seeded_tool_call_id(seed: int, index: int = 0, *, turn_salt: Optional[int] = None) -> str:
    """Deterministic tool-call ID derived from ``seed`` and call ``index``."""
    return make_tool_call_id("call_", seed, index, turn_salt=turn_salt)


def tool_call_json(call: dict, index: Optional[int] = None, *, seed: Optional[int] = None,
                   call_index: Optional[int] = None, turn_salt: Optional[int] = None) -> dict:
    """{"name", "arguments"} from the chat runner -> an OpenAI tool call (the arguments as a JSON string)."""
    slot = call_index if call_index is not None else (0 if index is None else index)
    call_id = make_tool_call_id("call_", seed, slot, turn_salt=turn_salt)
    d = dict(id=call_id, type="function",
             function=dict(name=call["name"], arguments=json.dumps(call["arguments"], ensure_ascii=False)))
    return d if index is None else dict(index=index, **d)


def usage_json(u: Usage) -> dict:
    d = dict(prompt_tokens=u.prompt_tokens, completion_tokens=u.completion_tokens, total_tokens=u.prompt_tokens + u.completion_tokens,
             prompt_tokens_details=dict(cached_tokens=u.cached_tokens),
             completion_tokens_details=dict(reasoning_tokens=u.reasoning_tokens))
    v = getattr(u, "vision", None)                        # a request with images (Inkling-2): they are prompt tokens already
    if isinstance(v, dict) and v.get("images"):
        d["prompt_tokens_details"].update(image_tokens=int(v.get("image_tokens", 0)), images=int(v["images"]))
    if u.loop_guard:
        d["loop_guard"] = u.loop_guard
    if u.generation_details:
        d["generation_details"] = u.generation_details
    return d


def timings_json(u: Usage) -> dict:
    """The engine's own timing of the request, in the layout of the ``timings`` object of the llama.cpp server (read by benchmark
    tools).  As there, ``prompt_ms`` runs until the first generated token and ``predicted_ms`` from it to the last one; when a request
    runs in two or three stages (thinking budget, loop guard), the later readings of the prompt count as generation time.
    ``draft_n`` / ``draft_n_accepted`` (only when the look-ahead proposed tokens): the tokens it proposed and those the model's own pass
    confirmed.  These times are measured inside the engine, not by the client as for the published speed tables."""
    prompt_n = max(u.prompt_tokens - u.cached_tokens, 0)
    prompt_ms = u.prompt_ms
    predicted_ms = u.gen_ms + max(u.prefill_ms - u.prompt_ms, 0.0)
    per_s = lambda n, ms: n * 1000.0 / ms if ms > 0 else 0.0   # noqa: E731
    per_tok = lambda n, ms: ms / n if n > 0 else 0.0           # noqa: E731
    d = dict(cache_n=u.cached_tokens,
             prompt_n=prompt_n, prompt_ms=prompt_ms, prompt_per_token_ms=per_tok(prompt_n, prompt_ms),
             prompt_per_second=per_s(prompt_n, prompt_ms),
             predicted_n=u.completion_tokens, predicted_ms=predicted_ms, predicted_per_token_ms=per_tok(u.completion_tokens, predicted_ms),
             predicted_per_second=per_s(u.completion_tokens, predicted_ms))
    if u.draft_n > 0:
        d.update(draft_n=u.draft_n, draft_n_accepted=u.draft_n_accepted)
    if u.spec:                                            # Inkling-2 with its drafter: the verification passes and tokens per pass
        d.update(u.spec)
    if u.queue_ms is not None:                            # served by the scheduler (--parallel N): its wait, the streams that shared
        d.update(queue_ms=u.queue_ms, parallel_avg=u.parallel_avg, snap_mode=u.snap_mode)    # its passes, how its prompt was read
    return d


def _is_watchable_socket(sock: object) -> bool:
    """Return True if ``sock`` looks like an open OS socket suitable for non-destructive polling."""
    if sock is None:
        return False
    fileno = getattr(sock, "fileno", None)
    recv = getattr(sock, "recv", None)
    if not callable(fileno) or not callable(recv):
        return False
    try:
        fd = fileno()
    except Exception:                                        # noqa: BLE001
        return False
    return isinstance(fd, int) and not isinstance(fd, bool) and fd >= 0


def client_gone(sock: Optional[socket.socket]) -> bool:
    """The client closed the connection (or it broke): looks at the socket without reading from it.  POSIX uses poll() (select()
    cannot take a socket numbered 1024 or more).  When the socket cannot be looked at, the client is not taken for gone (a stream
    finds out by writing)."""
    if not _is_watchable_socket(sock):
        return False
    try:
        if hasattr(select, "poll"):
            p = select.poll()
            p.register(sock, select.POLLIN | select.POLLPRI)
            ev = p.poll(0)
            if not ev:
                return False
            if ev[0][1] & select.POLLNVAL:
                return False                                   # not an open socket of this process: nothing to say
        else:
            ready, _, _ = select.select([sock], [], [], 0)
            if not ready:
                return False
        return sock.recv(1, socket.MSG_PEEK | getattr(socket, "MSG_DONTWAIT", 0)) == b""
    except (BlockingIOError, InterruptedError, ValueError, TypeError, AttributeError):
        return False
    except OSError:
        return True


class _RequestWatchdog:
    """Reusable client-disconnect (and optional SSE keepalive) watchdog context manager.

    Monitors ``sock`` non-destructively via :func:`client_gone` (``poll`` / ``select`` + ``MSG_PEEK``)
    and invokes ``cancel_fn()`` once if the peer disconnects mid-prefill or mid-generation for both
    streaming and non-streaming requests. Gracefully no-ops on mock or non-socket objects.
    """

    def __init__(
        self,
        sock: Optional[socket.socket],
        cancel_fn: Callable[[], None],
        poll_interval: float = 0.5,
        *,
        on_tick: Optional[Callable[[threading.Event], Optional[float]]] = None,
        stop_event: Optional[threading.Event] = None,
        thread_name: str = "yskn-req-watchdog",
    ):
        self._sock = sock
        self._cancel_fn = cancel_fn
        poll_iv = float(poll_interval)
        self._poll_interval = poll_iv if poll_iv > 0.0 else 0.05
        self._on_tick = on_tick
        self._external_stop = stop_event
        self._thread_name = thread_name
        self._stop = threading.Event()
        self.triggered = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _should_stop(self) -> bool:
        return (
            self._stop.is_set()
            or self.triggered.is_set()
            or (self._external_stop is not None and self._external_stop.is_set())
        )

    def _fire_cancel(self) -> None:
        if self.triggered.is_set():
            return
        self.triggered.set()
        if callable(self._cancel_fn):
            try:
                self._cancel_fn()
            except Exception:                                # noqa: BLE001
                pass

    def _run(self) -> None:
        watch_sock = _is_watchable_socket(self._sock)
        next_poll = time.monotonic() + self._poll_interval
        while not self._should_stop():
            now = time.monotonic()
            wait_s: Optional[float] = max(0.0, next_poll - now) if watch_sock else None
            if self._on_tick is not None:
                try:
                    tick_wait = self._on_tick(self._stop)
                except Exception:                            # noqa: BLE001
                    tick_wait = None
                if self._should_stop():
                    break
                if tick_wait is not None:
                    tick_wait = max(0.0, float(tick_wait))
                    wait_s = tick_wait if wait_s is None else min(wait_s, tick_wait)
            if wait_s is None:
                break
            if wait_s > 0.0 and self._stop.wait(wait_s):
                break
            if self._should_stop():
                break
            now = time.monotonic()
            if watch_sock and now >= next_poll:
                next_poll = now + self._poll_interval
                try:
                    gone = client_gone(self._sock)
                except Exception:                            # noqa: BLE001
                    gone = False
                if gone:
                    self._fire_cancel()
                    break

    def __enter__(self) -> "_RequestWatchdog":
        if not _is_watchable_socket(self._sock) and self._on_tick is None:
            return self
        self._thread = threading.Thread(target=self._run, name=self._thread_name, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._stop.set()
        th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=2.0)
        return False


def has_images(params: ChatParams) -> bool:
    return any(isinstance(m.get("content"), list) and any(isinstance(q, dict) and q.get("type") in IMAGE_PART_TYPES for q in m["content"])
               for m in params.messages)


def _runner_max_ctx(runner: object) -> Optional[int]:
    """Return a positive integer context length from ``runner`` (``engine``/``eng``/self), or ``None``."""
    if runner is None:
        return None
    for obj in (getattr(runner, "engine", None), getattr(runner, "eng", None), runner):
        val = getattr(obj, "max_ctx", None) if obj is not None else None
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return int(val)
    return None


def _transcript_store_diagnostics(runner: object) -> Dict[str, object]:
    """Return redacted transcript-store mode and stats without importing heavy modules."""
    from .qwen4_tokenizer import committed_turns_mode

    out: Dict[str, object] = {"mode": committed_turns_mode()}
    if runner is None:
        return out
    candidates = (
        getattr(runner, "committed_turn_cache", None),
        getattr(getattr(runner, "tok", None), "committed_turn_cache", None),
        getattr(getattr(getattr(runner, "fmt", None), "tok", None), "committed_turn_cache", None),
        getattr(getattr(getattr(runner, "dialect", None), "tok", None), "committed_turn_cache", None),
    )
    for cache in candidates:
        stats_fn = getattr(cache, "stats", None) if cache is not None else None
        if callable(stats_fn):
            try:
                stats = stats_fn()
                if isinstance(stats, dict):
                    out.update(stats)
            except Exception:                                # noqa: BLE001
                pass
            break
    return out


def diagnostics_json(state: "ApiState") -> dict:
    """Redacted runtime diagnostics for ``GET /v1/diagnostics`` (no secrets, no local paths)."""
    runner = state.runner
    payload: Dict[str, object] = {
        "version": state.version,
        "model_id": state.cfg.model_id,
        "max_ctx": _runner_max_ctx(runner),
        "decisions_only": bool(state.cfg.decisions_only),
        "extensions": state.extensions.names(),
        "prefix_cache": state.prefix_cache.snapshot(),
        "transcript_store": _transcript_store_diagnostics(runner),
        "metrics": state.metrics.snapshot(),
    }
    conv_info = None
    if state.sched is not None:
        try:
            st = state.sched.status()
            if isinstance(st, dict) and st.get("conv_cache") is not None:
                conv_info = dict(st["conv_cache"])
        except Exception:                                    # noqa: BLE001
            conv_info = None
    elif runner is not None:
        cc = getattr(getattr(runner, "engine", None), "conv_cache", None)
        status_fn = getattr(cc, "status", None) if cc is not None else None
        if callable(status_fn):
            try:
                conv_info = dict(status_fn())
            except Exception:                                # noqa: BLE001
                conv_info = None
    if conv_info is not None:
        payload["conv_cache"] = conv_info
    return payload


def model_json(state: "ApiState") -> dict:
    """The entry of /v1/models: the model id, vision capability, and loaded context length."""
    runner = state.runner
    obj = dict(id=state.cfg.model_id, object="model", owned_by="local",
               vision=runner is not None and getattr(runner, "vision", None) is not None)
    pointer = getattr(runner, "pointer", None)
    if pointer is not None:
        obj["extraction"] = pointer.capabilities
    max_ctx = _runner_max_ctx(runner)
    if max_ctx is not None:
        obj["context_length"] = max_ctx
    if state.cfg.loop_passes > 1:
        obj["loop_passes"] = state.cfg.loop_passes
        obj["loop_omega"] = state.cfg.loop_omega
        obj["loop_think_only"] = state.cfg.loop_think_only
    if getattr(state.cfg, "steer_specs", ()):
        obj["steer"] = [steer.sanitize_steer_spec(s) for s in state.cfg.steer_specs]
    return obj


def make_handler(state: ApiState):
    cfg = state.cfg

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 300                                        # seconds a connection may sit idle between requests

        def log_message(self, *a):                           # no access log (the server prints its own status lines)
            pass

        def setup(self):
            super().setup()
            try:                                             # a stream is many small pieces (one per token): send each at once
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass

        # ---- plumbing ---------------------------------------------------------------------------------------------------------
        def end_headers(self):
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("X-Content-Type-Options", "nosniff")
            super().end_headers()

        def _json(self, code, obj, close=False, headers=None):
            b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            if close:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(b)

        def _text(self, code, text: str, content_type="text/plain; charset=utf-8"):
            b = text.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _is_anthropic_path(self) -> bool:
            path = self.path.split("?", 1)[0]
            return path == "/v1/messages" or path.startswith("/v1/messages/")

        def _error(self, code, message, kind="invalid_request_error", close=False, err_code=None, headers=None):
            if self._is_anthropic_path():
                self._json(code, anthropic.error_payload(code, message), close, headers)
                return
            self._json(code, dict(error=dict(message=message, type=kind, code=err_code or code)), close, headers)

        def _start_sse(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

        def _client_gone(self) -> bool:
            return client_gone(self.connection)

        def _drain(self) -> bool:
            if self.headers.get("Transfer-Encoding"):
                self.close_connection = True
                return False
            cls = [c.strip() for c in (self.headers.get_all("Content-Length") or ()) if c is not None]
            if not cls:
                return True
            if len(set(cls)) > 1:
                self.close_connection = True
                return False
            try:
                n = int(cls[0] or 0)
            except ValueError:
                self.close_connection = True
                return False
            if n < 0 or n > MAX_BODY:
                self.close_connection = True
                return False
            if n > 0:
                got = self.rfile.read(n)
                if len(got) != n:
                    self.close_connection = True
                    return False
            return True

        def _read_chunked_body(self) -> tuple[Optional[bytes], Optional[int], Optional[str]]:
            chunks = bytearray()
            while True:
                line = self.rfile.readline(65536)
                if not line or not line.endswith(b"\n"):
                    return None, 400, "malformed chunked request body"
                size_part = line.split(b";", 1)[0].strip()
                if not size_part:
                    return None, 400, "malformed chunked request body"
                try:
                    chunk_len = int(size_part, 16)
                except ValueError:
                    return None, 400, "malformed chunked request body"
                if chunk_len < 0:
                    return None, 400, "malformed chunked request body"
                if chunk_len == 0:
                    trailer_bytes = 0
                    while True:
                        tline = self.rfile.readline(65536)
                        if not tline:
                            return None, 400, "malformed chunked request body"
                        if tline in (b"\r\n", b"\n"):
                            break
                        trailer_bytes += len(tline)
                        if trailer_bytes > 65536 or not tline.endswith(b"\n"):
                            return None, 400, "malformed chunked request trailers"
                    break
                if len(chunks) + chunk_len > MAX_BODY:
                    return None, 413, "request body too large"
                data = self.rfile.read(chunk_len)
                if len(data) != chunk_len:
                    return None, 400, "truncated chunked request body"
                chunks.extend(data)
                crlf = self.rfile.readline(8)
                if crlf not in (b"\r\n", b"\n"):
                    return None, 400, "malformed chunked request body"
            return bytes(chunks), None, None

        def _read_post_body(self) -> tuple[Optional[bytes], Optional[int], Optional[str]]:
            te_headers = self.headers.get_all("Transfer-Encoding") or ()
            if te_headers:
                codings = [c.strip().lower() for h in te_headers for c in h.split(",") if c.strip()]
                if codings != ["chunked"]:
                    return None, 400, "unsupported Transfer-Encoding"
                if self.headers.get("Content-Length") is not None:
                    self.close_connection = True             # RFC 9112: avoid framing ambiguity when both headers appear
                return self._read_chunked_body()
            cls = [c.strip() for c in (self.headers.get_all("Content-Length") or ()) if c is not None]
            if len(set(cls)) > 1:
                return None, 400, "conflicting Content-Length headers"
            try:
                n = int(cls[0] or 0) if cls else 0
            except ValueError:
                n = -1
            if n < 0 or n > MAX_BODY:
                return None, 413, "request body too large or length missing"
            raw = self.rfile.read(n) if n > 0 else b""
            if len(raw) != n:
                return None, 400, "incomplete request body"
            return raw, None, None

        def _own_hosts(self):
            port = self.server.server_address[1]
            names = list(LOOPBACK) if cfg.host in ("127.0.0.1", "localhost", "::1") else [cfg.host]
            return tuple("%s:%d" % (h, port) for h in names)

        def _refused(self, post) -> Optional[str]:
            if cfg.host not in ("127.0.0.1", "localhost", "::1") and cfg.api_key:
                return None                                    # remote use is protected by the key
            own = self._own_hosts()
            if (self.headers.get("Host") or "").lower() not in own:
                return "host"
            if post:
                origin = self.headers.get("Origin")
                if origin is not None and origin.lower() not in tuple("http://" + h for h in own):
                    return "origin"
                if (self.headers.get("Sec-Fetch-Site") or "none").lower() not in ("same-origin", "none"):
                    return "cross-site"
            return None

        def _unauthorized(self) -> bool:
            if not cfg.api_key:
                return False
            expected = str(cfg.api_key).encode("utf-8")
            auth = self.headers.get("Authorization") or ""
            ok = auth.startswith("Bearer ") and hmac.compare_digest(auth[7:].encode("utf-8"), expected)
            if not ok and self._is_anthropic_path():
                xkey = self.headers.get("x-api-key") or ""
                ok = bool(xkey) and hmac.compare_digest(xkey.encode("utf-8"), expected)
            if not ok:
                close = not self._drain()
                self._error(401, "invalid or missing API key", "authentication_error", close=close)
            return not ok

        # ---- routes -----------------------------------------------------------------------------------------------------------
        def do_GET(self):
            why = self._refused(False)
            if why:
                return self._error(403, "forbidden: " + why, "forbidden")
            path = self.path.split("?", 1)[0]
            if path == "/health":
                loaded = state.runner is not None
                code = 200 if loaded else 503
                ms = state.metrics.snapshot()
                body = dict(status="ok" if loaded else "loading", loaded=loaded, version=state.version, model=cfg.model_id,
                            requests_total=ms["requests_total"], cached_tokens_total=ms["cached_tokens_total"],
                            draft_accept_rate=ms["draft_accept_rate"])
                if state.runner:
                    max_ctx = _runner_max_ctx(state.runner)
                    if max_ctx is not None:
                        body["max_context_tokens"] = max_ctx
                    body["thinking_budget"] = cfg.default_thinking_budget
                    if cfg.loop_passes > 1:
                        body["loop_passes"] = cfg.loop_passes
                        body["loop_omega"] = cfg.loop_omega
                        body["loop_think_only"] = cfg.loop_think_only
                    eng = getattr(state.runner, "engine", None)
                    if eng is not None and (hasattr(eng, "steer_stats_snapshot") or hasattr(eng, "steer_stats")):
                        query = self.path.split("?", 1)[1] if "?" in self.path else ""
                        qs = urllib.parse.parse_qs(query, keep_blank_values=True) if query else {}
                        if qs.get("reset_cast") == ["1"]:
                            why_mut = self._refused(True)
                            if why_mut:
                                return self._error(403, "forbidden: " + why_mut, "forbidden")
                            if self._unauthorized():
                                return
                            eng.steer_reset_stats()
                        if hasattr(eng, "steer_stats_snapshot"):
                            sc_cnt, cf, ct = eng.steer_stats_snapshot()
                        else:
                            cf, ct = eng.steer_stats()
                            sc_cnt = getattr(eng, "steer_count", lambda: 0)()
                        if sc_cnt > 0 or ct > 0:
                            body["cast_fired"] = cf
                            body["cast_total"] = ct
                    sched = state.sched
                    q4cache = getattr(getattr(state.runner, "engine", None), "conv_cache", None) if sched is None else None
                    if q4cache is not None:                        # Qwen4 --conv-cache-mib (one request at a time)
                        body["conv_cache"] = q4cache.status()
                    if sched is not None:                          # --parallel N: the context above is that of every request
                        st = sched.status()
                        body.update(parallel=st["parallel"], slots_busy=st["slots_busy"], slots_idle=st["slots_idle"], queued=st["queued"])
                        if st.get("conv_cache") is not None:       # --conv-cache-mib: what the cache holds and did
                            body["conv_cache"] = dict(st["conv_cache"], saved=st["saved"], saved_mib=st["saved_mib"])
                        if st["state"] != "ok":
                            code, body["status"] = 503, st["state"]
                            if st["error"]:
                                body["error"] = st["error"]
                return self._json(code, body)
            if self._unauthorized():
                return
            if path == "/metrics":
                return self._text(200, state.metrics.render_prometheus(state.prefix_cache),
                                  content_type="text/plain; version=0.0.4; charset=utf-8")
            if path == "/v1/diagnostics":
                return self._json(200, diagnostics_json(state))
            if path in ("/v1/models", "/v1/models/"):
                return self._json(200, dict(object="list", data=[model_json(state)]))
            if path == "/v1/models/" + cfg.model_id:
                return self._json(200, model_json(state))
            resp_id = responses.parse_response_id(path)
            if resp_id is not None:
                return responses.handle_get(self, state, resp_id)
            return self._error(404, "not found", "not_found")

        def do_DELETE(self):
            why = self._refused(True)
            if why:
                return self._error(403, "forbidden: " + why, "forbidden", close=not self._drain())
            if self._unauthorized():
                return
            path = self.path.split("?", 1)[0]
            resp_id = responses.parse_response_id(path)
            if resp_id is not None:
                return responses.handle_delete(self, state, resp_id, close=not self._drain())
            return self._error(404, "not found", "not_found", close=not self._drain())

        def do_POST(self):
            why = self._refused(True)
            if why:
                return self._error(403, "forbidden: " + why, "forbidden", close=not self._drain())
            if self._unauthorized():
                return
            path = self.path.split("?", 1)[0]
            if cfg.decisions_only and not state.extensions.allows_decisions_only(path, state):
                return self._error(404, "this model serves only /v1/systemone", "not_found", close=not self._drain())
            ext = state.extensions.match(path)
            if ext is None and path not in (
                "/v1/chat/completions",
                "/v1/messages",
                "/v1/messages/count_tokens",
                "/v1/responses",
            ):
                return self._error(404, "not found", "not_found", close=not self._drain())
            runner = state.runner
            if runner is None:
                close = not self._drain()
                if path != "/v1/messages/count_tokens":
                    state.metrics.on_request_start()
                    state.metrics.on_request_end(errored=True)
                return self._error(503, "the model is still loading", "unavailable", close=close)
            raw_body, err_code, err_msg = self._read_post_body()
            if err_code is not None:
                if path != "/v1/messages/count_tokens":
                    state.metrics.on_request_start()
                    state.metrics.on_request_end(errored=True)
                return self._error(err_code, err_msg or "invalid request body", "invalid_request_error", close=True)
            if path == "/v1/messages/count_tokens":
                return self._handle_count_tokens(runner, raw_body)
            if ext is not None:
                ext.handle_post(
                    ExtensionContext(handler=self, state=state, runner=runner, path=path, raw_body=raw_body, cfg=cfg)
                )
                return
            state.metrics.on_request_start()
            self._rl = state.request_log.begin(_conv_cache_status(state)) if state.request_log.enabled else None
            errored = True
            outcome: Optional[str] = "rejected"
            body = None
            try:
                body = self._parse_json_body(runner, raw_body)
                if self._rl is not None:
                    self._rl.session, self._rl.session_src, self._rl.parent_session = session_ident(self.headers, body)
                if body is None:
                    return
                try:
                    images = getattr(runner, "vision", None) is not None
                    resp_ctx = None
                    anthropic_opts = None
                    if path == "/v1/messages":
                        params, anthropic_opts = anthropic.parse_messages_request(body, cfg, images=images)
                    elif path == "/v1/responses":
                        params, resp_ctx = responses.parse_request(body, cfg, state.response_store, images=images)
                    else:
                        params = parse_chat_request(body, cfg, images=images)
                except RequestError as ex:
                    code = getattr(ex, "status_code", 400)
                    kind = "not_found_error" if code == 404 else "invalid_request_error"
                    return self._error(code, str(ex), kind, err_code=getattr(ex, "code", None))
                if self._rl is not None:
                    self._rl.conv = conversation_hash(params.messages)
                outcome = None
                errored = not self._chat(runner, body, params, resp_ctx=resp_ctx, anthropic_opts=anthropic_opts)
            finally:
                state.metrics.on_request_end(errored=errored)
                rec, self._rl = getattr(self, "_rl", None), None
                if rec is not None:
                    status = outcome or rec.outcome or ("error" if errored else "ok")
                    rec.emit(status, _conv_cache_status(state), stream=isinstance(body, dict) and bool(body.get("stream")))

        def _rl_note(self, outcome: str) -> None:
            rec = getattr(self, "_rl", None)
            if rec is not None and rec.outcome is None:
                rec.outcome = outcome

        def _parse_json_body(self, runner: ChatRunner, raw_body: bytes) -> Optional[dict]:
            try:
                body = json.loads(raw_body or b"{}")
            except (json.JSONDecodeError, UnicodeDecodeError):
                self._error(400, "the request body is not valid JSON")
                return None
            if not isinstance(body, dict):
                self._error(400, "the request body must be a JSON object")
                return None
            if not cfg.sampling_defaults and getattr(runner, "sampling_defaults", None):
                cfg.sampling_defaults = dict(runner.sampling_defaults)
            return body

        def _handle_count_tokens(self, runner: ChatRunner, raw_body: bytes) -> None:
            body = self._parse_json_body(runner, raw_body)
            if body is None:
                return
            try:
                params = anthropic.parse_count_tokens_request(body, cfg, images=getattr(runner, "vision", None) is not None)
                if has_images(params):
                    lock = state.image_lock if state.sched is not None else state.gen_lock
                    with lock:
                        tokens = anthropic.count_input_tokens(runner, params)
                else:
                    tokens = anthropic.count_input_tokens(runner, params)
            except RequestError as ex:
                return self._error(400, str(ex), err_code=getattr(ex, "code", None))
            except Exception as ex:                              # noqa: BLE001
                return self._error(500, str(ex)[:500] or type(ex).__name__, "server_error")
            self._json(200, {"input_tokens": tokens})

        def _chat(self, runner: ChatRunner, body: dict, params: ChatParams, resp_ctx=None, anthropic_opts=None) -> bool:
            if state.sched is not None:
                return self._chat_parallel(runner, body, params, resp_ctx=resp_ctx, anthropic_opts=anthropic_opts)
            # One request at a time.  With image input, prepare_checked also reads and encodes the images on the CPU, inside this
            # lock: while an image is encoded (about 15 s at the default limit of 1,024 image tokens on a 16-core CPU) no other
            # request is served and nothing is sent to this client yet.
            with state.gen_lock:
                if getattr(self, "_rl", None) is not None:
                    self._rl.locked()
                if self._client_gone():                          # it left while it waited: the engine (and the conversation it
                    self.close_connection = True                 # holds, which the conversation cache may continue) is not touched
                    self._rl_note("client_gone")
                    return False
                try:
                    prepared = runner.prepare_checked(params)        # before any header: a request that cannot be served gets a plain 400
                except RequestError as ex:
                    self._rl_note("rejected")
                    self._error(400, str(ex), err_code=getattr(ex, "code", None))
                    return False
                except Exception as ex:                          # noqa: BLE001 - e.g. the image encoder failed: answer, do not drop
                    self._error(500, str(ex)[:500] or type(ex).__name__, "server_error")
                    return False
                return self._reply(runner, body, params, prepared, resp_ctx=resp_ctx, anthropic_opts=anthropic_opts)

        def _chat_parallel(self, runner: ChatRunner, body: dict, params: ChatParams, resp_ctx=None, anthropic_opts=None) -> bool:
            """--parallel N: the scheduler generates; the template, the tokens and the length check are made here, outside any lock
            (only the images are read and encoded one request at a time).  A request that waits or runs without a stream is cancelled
            when its client goes away (the socket is looked at once a second)."""
            try:
                if has_images(params):
                    with state.image_lock:
                        prepared = runner.prepare_checked(params)
                else:
                    prepared = runner.prepare_checked(params)
            except RequestError as ex:
                self._rl_note("rejected")
                self._error(400, str(ex), err_code=getattr(ex, "code", None))
                return False
            except Exception as ex:                              # noqa: BLE001
                self._error(500, str(ex)[:500] or type(ex).__name__, "server_error")
                return False
            return self._reply(runner, body, params, prepared, sched=state.sched, resp_ctx=resp_ctx, anthropic_opts=anthropic_opts)

        def _reply(self, runner: ChatRunner, body: dict, params: ChatParams, prepared, sched=None,
                   resp_ctx=None, anthropic_opts=None) -> bool:
            """Generate and answer.  ``sched`` (several requests at once): a stream's headers go out with its first piece of text (or
            at its end), so that a request that cannot be queued still gets a plain error status (503 when the queue is full)."""
            write_lock = threading.RLock()
            last_write = [time.monotonic()]
            disconnected = threading.Event()

            def note_write() -> None:
                last_write[0] = time.monotonic()

            eng = None
            closed = [False]
            cancel_lock = threading.Lock()
            cancel_started = [False]                             # trigger_cancel is calling engine.cancel() (watchdog thread)
            cancel_done = threading.Event()                      # ... and has returned

            def is_client_gone() -> bool:
                if disconnected.is_set():
                    return True
                if self._client_gone():
                    disconnected.set()
                    return True
                return False

            def trigger_cancel() -> None:
                with cancel_lock:
                    if disconnected.is_set():
                        return
                    disconnected.set()
                    cancel_started[0] = True
                target = eng if eng is not None else getattr(runner, "engine", None)
                _ec = getattr(target, "cancel", None)
                if not callable(_ec) and eng is None:
                    _ec = getattr(runner, "cancel", None)
                try:
                    if callable(_ec):
                        try:
                            _ec()
                        except Exception:
                            pass
                finally:
                    cancel_done.set()

            if sched is not None:
                from .sched import ScheduledEngine
                # Keep disconnect detection active both while queued/prefilling and during long silent/buffered phases.
                eng = ScheduledEngine(sched, client_gone=is_client_gone)

            def cancel_active() -> None:
                target = eng if eng is not None else getattr(runner, "engine", None)
                _ec = getattr(target, "cancel", None)
                if callable(_ec):
                    try:
                        _ec()
                    except Exception:
                        pass

            single_tool_gate = SingleToolGate(enabled=not params.parallel_tool_calls, on_limit=cancel_active)
            req_turn_salt = api_common.message_turn_salt(params.messages)

            class _ChatResponder:
                def __init__(self, handler, gate: SingleToolGate):
                    self.handler = handler
                    self._gate = gate
                    self.cid = "chatcmpl-" + uuid.uuid4().hex[:24]
                    self.created = int(time.time())
                    self.stream = bool(body.get("stream"))
                    self.started = False
                    self.n_calls = 0
                    self.parts = {"reasoning": [], "content": [], "tool_call": []}

                def _write_chunk_locked(self, delta=None, finish=None, usage=None, timings=None):
                    o = dict(id=self.cid, object="chat.completion.chunk", created=self.created, model=cfg.model_id,
                             choices=[] if usage else [dict(index=0, delta=delta or {}, finish_reason=finish)])
                    if usage:
                        o["usage"] = usage
                    if timings:
                        o["timings"] = timings
                    self.handler.wfile.write(b"data: " + json.dumps(o, ensure_ascii=False).encode("utf-8") + b"\n\n")
                    self.handler.wfile.flush()
                    note_write()

                def _chunk(self, delta=None, finish=None, usage=None, timings=None):
                    with write_lock:
                        self._write_chunk_locked(delta=delta, finish=finish, usage=usage, timings=timings)

                def start(self):
                    with write_lock:
                        if self.stream and not self.started:
                            self.started = True
                            self.handler._start_sse()
                            self._write_chunk_locked(delta=dict(role="assistant"))

                def on_event(self, kind, item):
                    if not self._gate.allow(kind):
                        return
                    if not self.stream:
                        self.parts[kind].append(item)
                        if kind == "tool_call":
                            self._gate.after_tool_call()
                        return
                    self.start()
                    if kind == "tool_call":
                        self._chunk(delta={"tool_calls": [tool_call_json(item, self.n_calls, seed=params.seed, turn_salt=req_turn_salt)]})
                        self.n_calls += 1
                        self._gate.after_tool_call()
                    else:
                        self._chunk(delta={"reasoning_content" if kind == "reasoning" else "content": item})

                def finish(self, u):
                    has_tools = (self.n_calls > 0) if self.stream else bool(self.parts["tool_call"])
                    finish_reason = "tool_calls" if (self._gate.fired and has_tools) else u.finish
                    if self.stream:
                        self.start()
                        # the timings go with the last chunk, as with the llama.cpp server: the usage chunk when it is asked for,
                        # else the chunk with the finish reason
                        stream_opts = body.get("stream_options")
                        with write_lock:
                            if isinstance(stream_opts, dict) and stream_opts.get("include_usage"):
                                self._write_chunk_locked(delta={}, finish=finish_reason)
                                self._write_chunk_locked(usage=usage_json(u), timings=timings_json(u))
                            else:
                                self._write_chunk_locked(delta={}, finish=finish_reason, timings=timings_json(u))
                            self.handler.wfile.write(b"data: [DONE]\n\n")
                            self.handler.wfile.flush()
                            note_write()
                        self.handler.close_connection = True
                    else:
                        msg = dict(role="assistant", content="".join(self.parts["content"]))
                        if self.parts["reasoning"]:
                            msg["reasoning_content"] = "".join(self.parts["reasoning"])
                        if self.parts["tool_call"]:
                            msg["tool_calls"] = [
                                tool_call_json(c, seed=params.seed, call_index=i, turn_salt=req_turn_salt)
                                for i, c in enumerate(self.parts["tool_call"])
                            ]
                            if not msg["content"]:
                                msg["content"] = None
                        self.handler._json(200, dict(id=self.cid, object="chat.completion", created=self.created, model=cfg.model_id,
                                                     choices=[dict(index=0, message=msg, finish_reason=finish_reason)], usage=usage_json(u),
                                                     timings=timings_json(u)))

                def stream_error(self, code, msg):
                    with write_lock:
                        self.handler.wfile.write(
                            b"data: " + json.dumps(dict(error=dict(message=msg, type="server_error", code=code))).encode() + b"\n\n"
                        )
                        self.handler.wfile.write(b"data: [DONE]\n\n")
                        self.handler.wfile.flush()
                        note_write()
                    self.handler.close_connection = True

            if anthropic_opts is not None:
                responder = anthropic.AnthropicResponder(
                    self,
                    stream=bool(anthropic_opts.get("stream")),
                    model=cfg.model_id,
                    prompt_tokens=len(prepared[0]) if prepared is not None else 0,
                    seed=params.seed,
                    turn_salt=req_turn_salt,
                    omitted_thinking=bool(anthropic_opts.get("omitted_thinking")),
                    single_tool_gate=single_tool_gate,
                    write_lock=write_lock,
                    on_write=note_write,
                )
            elif resp_ctx is not None:
                responder = responses.ResponsesResponder(
                    self, state, resp_ctx, stream=bool(body.get("stream")), timings_fn=timings_json,
                    write_lock=write_lock, on_write=note_write, single_tool_gate=single_tool_gate,
                )
            else:
                responder = _ChatResponder(self, single_tool_gate)

            def generated(u):
                """The request generates nothing more: its view of the scheduler is closed before the end of the answer goes out (the
                client may send its next turn the moment it has the answer).  An answer with tool calls keeps its stream for that turn
                (the client sends the results at once), about as long as reading the conversation again would take: see
                ScheduledEngine.close and Scheduler.turn_keep_s."""
                if eng is not None and not closed[0]:
                    closed[0] = True
                    eng.close(next_turn=not disconnected.is_set() and (u.finish == "tool_calls" or single_tool_gate.fired))

            ran = [False]                                        # the engine was given this request (one request at a time)

            def _reset_single_engine() -> None:
                """One request at a time: after a request that ran and did not end cleanly, the engine is reset.  A request that
                never ran (its client left before) leaves the engine and the conversation it holds as they are."""
                if eng is None and ran[0]:
                    _rst = getattr(getattr(runner, "engine", None), "reset", None)
                    if callable(_rst):
                        try:
                            _rst()
                        except Exception:
                            pass

            def _client_gone_single_engine() -> None:
                """One request at a time, cut by its client once it ran: an engine that can tell its state is whole after the cut
                (``keep_after_disconnect``) keeps the conversation, so that the next request continues it or rolls it back instead
                of reading it all again; any other engine (or a doubt) is reset as before.  The request's watchdog has stopped
                (its ``with`` block is over) and a cancel it started must have returned, so that no late cancel reaches the
                engine after the check; if it has not, the engine is reset."""
                self._rl_note("client_gone")
                if eng is None and ran[0]:
                    _keep = getattr(getattr(runner, "engine", None), "keep_after_disconnect", None)
                    if callable(_keep):
                        with cancel_lock:
                            disconnected.set()                   # from here on trigger_cancel does nothing
                        if not cancel_started[0] or cancel_done.wait(timeout=2.0):
                            try:
                                if _keep():
                                    return
                            except Exception as ex:              # noqa: BLE001
                                sys.stderr.write("note: keeping the conversation after a cut failed (%s): reset\n" % ex)
                _reset_single_engine()

            try:
                if responder.stream:
                    if eng is None and not getattr(responder, "defer_message_start", False):
                        responder.start()

                    def emit(kind, item):
                        try:
                            responder.on_event(kind, item)
                        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                            trigger_cancel()
                            raise

                    if hasattr(responder, "on_prefill"):
                        def _emit_on_prefill(pt: int, ct: int) -> None:
                            try:
                                responder.on_prefill(pt, ct)
                            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                                trigger_cancel()
                                raise

                        emit.on_prefill = _emit_on_prefill  # type: ignore[attr-defined]

                    def _keepalive_tick(stop_ev: threading.Event) -> Optional[float]:
                        ka_iv = float(SSE_KEEPALIVE_INTERVAL_S)
                        if ka_iv <= 0.0:
                            return None
                        write_failed = False
                        with write_lock:
                            if stop_ev.is_set() or disconnected.is_set():
                                return None
                            if not responder.started:
                                return ka_iv
                            rem = (last_write[0] + ka_iv) - time.monotonic()
                            if rem > 0.0:
                                return rem
                            try:
                                self.wfile.write(b": keepalive\n\n")
                                self.wfile.flush()
                                note_write()
                            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                                write_failed = True
                        if write_failed:
                            trigger_cancel()
                            return None
                        return ka_iv

                    on_event = emit
                    keepalive_cb = _keepalive_tick
                    wd_name = "yskn-sse-keepalive"
                else:
                    on_event = responder.on_event
                    keepalive_cb = None
                    wd_name = "yskn-req-watchdog"

                with _RequestWatchdog(
                    self.connection,
                    trigger_cancel,
                    poll_interval=float(SSE_CANCEL_POLL_S),
                    on_tick=keepalive_cb,
                    stop_event=disconnected,
                    thread_name=wd_name,
                ):
                    if eng is None:
                        ran[0] = True
                        if getattr(runner, "supports_cancel_cb", False):
                            u = runner.run(params, on_event, prepared, cancel_cb=is_client_gone)
                        else:
                            u = runner.run(params, on_event, prepared)
                    else:
                        u = runner.run(params, on_event, prepared, eng=eng)
                generated(u)
                if disconnected.is_set():
                    self.close_connection = True
                    _client_gone_single_engine()
                    return False
                if prepared is not None:
                    state.prefix_cache.record(prepared[0])  # updates host-RAM prefix overlap metrics for /metrics
                state.metrics.record_usage(u)
                if getattr(self, "_rl", None) is not None:
                    self._rl.usage(u)
                responder.finish(u)
                return True
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                self.close_connection = True                   # the client went away: keep the conversation if whole, else reset
                _client_gone_single_engine()
                return False
            except Exception as ex:                              # noqa: BLE001
                if isinstance(ex, RequestError):
                    self._rl_note("rejected")
                else:
                    _reset_single_engine()
                if disconnected.is_set():
                    self._rl_note("client_gone")
                    self.close_connection = True
                    return False
                full = getattr(ex, "retry_after", None) is not None          # the scheduler's queue is full (QueueFull)
                code = 400 if isinstance(ex, RequestError) else (503 if full else 500)
                msg = str(ex)[:500] or type(ex).__name__
                try:
                    if responder.stream and responder.started:
                        responder.stream_error(code, msg)
                    elif full:
                        self._error(503, msg, "unavailable", headers={"Retry-After": str(int(ex.retry_after))})
                    else:
                        self._error(code, msg, "server_error" if code == 500 else "invalid_request_error",
                                    err_code=getattr(ex, "code", None))
                except Exception:                                # noqa: BLE001
                    self.close_connection = True
                return False
            finally:
                if eng is not None and not closed[0]:              # an error: nothing kept
                    closed[0] = True
                    eng.close()

    return Handler


def bind(state: ApiState) -> SingleServer:
    """Bind the port first (before loading the model): a second start finds the port taken and stops here."""
    cls = SingleServer
    if ":" in state.cfg.host:                                # an IPv6 address such as ::1
        class cls(SingleServer):                             # noqa: N801
            address_family = socket.AF_INET6
    return cls((state.cfg.host, state.cfg.port), make_handler(state))
