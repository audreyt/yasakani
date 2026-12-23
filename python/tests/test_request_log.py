# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Opt-in per-request telemetry line (YASAKANI_REQUEST_LOG=1), end to end with the C stub engine."""
from __future__ import annotations

import http.client
import io
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from tests import support
from tests.test_anthropic import EOS, _StubFormatter
from yasakani import server as ysrv
from yasakani.chat import ChatRunner, Usage
from yasakani.server import ApiState, ServerConfig, bind

PREFIX = "yasakani-request "
SECRET = "PROMPT-TEXT-MUST-NOT-BE-LOGGED"
KEYS = {"id", "t", "wait_ms", "prompt_tokens", "cached_tokens", "new_tokens", "prefill_ms", "gen_ms",
        "completion_tokens", "reasoning_tokens", "total_ms", "status", "finish", "stream", "conv_cache", "ttft_ms", "loop_guard",
        "session", "session_src", "parent_session", "conv"}
IDS = ["session", "session_src", "parent_session", "conv"]


class RequestLogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stub = support.Stub()
        cls.fmt = _StubFormatter()

    def start(self, env_value):
        self.tmp = tempfile.TemporaryDirectory()
        self.stub.clear_scripts()
        self.stub.delay_us(0)
        self.engine = support.open_engine(Path(self.tmp.name), self.stub, max_ctx=20000)
        env = {k: v for k, v in os.environ.items() if k not in ("YSKN_REQUEST_LOG", "YASAKANI_REQUEST_LOG")}
        if env_value is not None:
            env["YASAKANI_REQUEST_LOG"] = env_value
        with mock.patch.dict(os.environ, env, clear=True):
            self.state = ApiState(ServerConfig(port=0))
        self.state.runner = ChatRunner(self.engine, self.fmt, seed0=1)
        self.httpd = bind(self.state)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.err = io.StringIO()
        patcher = mock.patch("sys.stderr", self.err)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        if getattr(self, "httpd", None):
            self.httpd.shutdown()
            self.httpd.server_close()
            self.engine.close()
            self.tmp.cleanup()
            self.httpd = None

    def post(self, path, body, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        self.addCleanup(conn.close)
        conn.request("POST", path, body=json.dumps(body).encode("utf-8"),
                     headers={"Host": f"127.0.0.1:{self.port}", "Content-Type": "application/json", **(headers or {})})
        resp = conn.getresponse()
        return resp.status, resp.read()

    def lines(self, want, timeout=3.0):
        """The telemetry lines written so far, waiting up to ``timeout`` for ``want`` of them (written after the reply)."""
        end = time.monotonic() + timeout
        while True:
            got = [ln for ln in self.err.getvalue().splitlines() if ln.startswith(PREFIX)]
            if len(got) >= want or time.monotonic() > end:
                return [json.loads(ln[len(PREFIX):]) for ln in got]
            time.sleep(0.02)

    def chat(self, stream=False, path="/v1/messages", headers=None, messages=None, extra=None):
        self.stub.push(self.fmt.encode("Hello there").tolist() + [EOS])
        body = {"model": "m", "max_tokens": 64, "messages": messages or [{"role": "user", "content": SECRET}]}
        body.update(extra or {})
        if stream:
            body["stream"] = True
        return self.post(path, body, headers)

    def test_off_by_default_writes_nothing(self):
        self.start(None)
        status, _ = self.chat()
        self.assertEqual(status, 200)
        time.sleep(0.2)
        self.assertEqual(self.lines(0, timeout=0), [])

    def test_zero_means_off(self):
        self.start("0")
        status, _ = self.chat()
        self.assertEqual(status, 200)
        time.sleep(0.2)
        self.assertEqual(self.lines(0, timeout=0), [])

    def test_one_line_per_request_with_counts_and_timings(self):
        self.start("1")
        status, raw = self.chat()
        self.assertEqual(status, 200)
        usage = json.loads(raw)["usage"]
        recs = self.lines(1)
        self.assertEqual(len(recs), 1)
        rec = recs[0]
        self.assertEqual(set(rec), KEYS)
        self.assertEqual(rec["id"], 1)
        self.assertEqual(rec["status"], "ok")
        self.assertFalse(rec["stream"])
        self.assertEqual(rec["finish"], "stop")
        self.assertEqual(rec["completion_tokens"], usage["output_tokens"])
        self.assertGreater(rec["prompt_tokens"], 0)
        self.assertEqual(rec["new_tokens"], rec["prompt_tokens"] - rec["cached_tokens"])
        self.assertGreaterEqual(rec["wait_ms"], 0)
        self.assertGreaterEqual(rec["ttft_ms"], rec["wait_ms"])
        self.assertIsNone(rec["loop_guard"])
        self.assertEqual(list(rec)[-6:], ["ttft_ms", "loop_guard"] + IDS)
        self.assertIsNone(rec["session"])
        self.assertIsNone(rec["session_src"])
        self.assertIsNone(rec["parent_session"])
        self.assertRegex(rec["conv"], r"^[0-9a-f]{16}$")
        self.assertGreaterEqual(rec["total_ms"], rec["wait_ms"])
        self.assertLessEqual(abs(rec["t"] - time.time()), 30)
        self.assertNotIn(SECRET, self.err.getvalue())

    def test_stream_and_counter(self):
        self.start("1")
        self.assertEqual(self.chat(stream=True)[0], 200)
        self.assertEqual(self.chat(path="/v1/chat/completions")[0], 200)
        recs = self.lines(2)
        self.assertEqual([r["id"] for r in recs], [1, 2])
        self.assertTrue(recs[0]["stream"])
        self.assertEqual([r["status"] for r in recs], ["ok", "ok"])

    def test_session_headers_and_conversation_hash(self):
        self.start("1")
        first = [{"role": "user", "content": SECRET}]
        later = first + [{"role": "assistant", "content": "Hello there"}, {"role": "user", "content": "go on"}]
        other = [{"role": "user", "content": SECRET + " other"}]
        hdr = {"x-session-id": "019b2f3a-77aa-7bcd-9e00-0123456789ab", "x-parent-session-id": "019b2f00-parent"}
        self.assertEqual(self.chat(path="/v1/chat/completions", headers=hdr, messages=first)[0], 200)
        self.assertEqual(self.chat(path="/v1/chat/completions", headers=hdr, messages=later)[0], 200)
        self.assertEqual(self.chat(path="/v1/chat/completions", messages=other,
                                   extra={"prompt_cache_key": "opencode-ses_42"})[0], 200)
        recs = self.lines(3)
        self.assertEqual([r["session"] for r in recs],
                         ["019b2f3a-77aa-7bcd-9e00-0123456789ab"] * 2 + ["opencode-ses_42"])
        self.assertEqual([r["session_src"] for r in recs], ["x-session-id", "x-session-id", "prompt_cache_key"])
        self.assertEqual([r["parent_session"] for r in recs], ["019b2f00-parent", "019b2f00-parent", None])
        self.assertEqual(recs[0]["conv"], recs[1]["conv"])           # same start of the conversation, later turn
        self.assertNotEqual(recs[0]["conv"], recs[2]["conv"])
        self.assertNotIn(SECRET, self.err.getvalue())

    def test_rejected_request_still_logged(self):
        self.start("1")
        status, _ = self.post("/v1/messages", {"model": "m", "max_tokens": 64})   # no messages
        self.assertEqual(status, 400)
        recs = self.lines(1)
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0]["status"], "rejected")
        self.assertIsNone(recs[0]["prompt_tokens"])
        self.assertIsNone(recs[0]["wait_ms"])
        self.assertIsNone(recs[0]["ttft_ms"])
        self.assertIsNone(recs[0]["loop_guard"])
        self.assertIsNone(recs[0]["conv"])


class SessionIdentTests(unittest.TestCase):
    """Client session ids from the headers and fields that coding agents send, whichever agent it is."""

    def ident(self, headers=None, body=None):
        return ysrv.session_ident(headers or {}, body or {})

    def test_each_agent_source(self):
        cases = [
            ({"x-session-id": "s1"}, {}, ("s1", "x-session-id")),                       # Pi (openrouter format), OpenCode
            ({"session_id": "s2"}, {}, ("s2", "session_id")),                           # Codex, Pi (openai format)
            ({"session-id": "s3"}, {}, ("s3", "session-id")),
            ({"x-session-affinity": "s4"}, {}, ("s4", "x-session-affinity")),           # Pi, OpenCode
            ({"x-claude-code-session-id": "s5"}, {}, ("s5", "x-claude-code-session-id")),
            ({}, {"prompt_cache_key": "s6"}, ("s6", "prompt_cache_key")),
            ({}, {"metadata": {"user_id": "user_ab12_account_cd34_session_5f6e-77"}}, ("5f6e-77", "metadata.user_id")),
            ({}, {"metadata": {"user_id": "plain-user"}}, (None, None)),
            ({}, {}, (None, None)),
        ]
        for headers, body, want in cases:
            with self.subTest(headers=headers, body=body):
                self.assertEqual(self.ident(headers, body)[:2], want)

    def test_header_wins_over_body_and_parent(self):
        sid, src, parent = self.ident({"x-session-affinity": "h", "x-parent-session-id": "p"}, {"prompt_cache_key": "b"})
        self.assertEqual((sid, src, parent), ("h", "x-session-affinity", "p"))

    def test_unsafe_or_long_values_are_hashed(self):
        for raw in ("has spaces " + SECRET, "x" * 129, "tab\tvalue"):
            with self.subTest(raw=raw):
                sid, src, _ = self.ident({"x-session-id": raw})
                self.assertRegex(sid, r"^h:[0-9a-f]{16}$")
                self.assertEqual(src, "x-session-id")
                self.assertEqual(sid, self.ident({"x-session-id": raw})[0])     # stable
        self.assertEqual(self.ident({"x-session-id": "x" * 128})[0], "x" * 128)

    def test_empty_values_are_skipped(self):
        self.assertEqual(self.ident({"x-session-id": "  ", "session_id": "s"})[:2], ("s", "session_id"))
        self.assertEqual(self.ident({}, {"prompt_cache_key": 7})[:2], (None, None))

    def test_conversation_hash(self):
        sys_msg = {"role": "system", "content": "rules"}
        a = ysrv.conversation_hash([sys_msg, {"role": "user", "content": "task"}])
        b = ysrv.conversation_hash([sys_msg, {"role": "user", "content": "task"},
                                    {"role": "assistant", "content": "x"}, {"role": "user", "content": "y"}])
        self.assertRegex(a, r"^[0-9a-f]{16}$")
        self.assertEqual(a, b)
        self.assertNotEqual(a, ysrv.conversation_hash([{"role": "system", "content": "other"},
                                                       {"role": "user", "content": "task"}]))
        self.assertIsNone(ysrv.conversation_hash([]))
        self.assertRegex(ysrv.conversation_hash([{"role": "user", "content": [{"type": "image", "data": object()}]}]),
                         r"^[0-9a-f]{16}$")


class RequestRecordUnitTests(unittest.TestCase):
    def test_parallel_wait_comes_from_queue_ms_and_conv_cache_deltas(self):
        log = ysrv.RequestLog(True)
        rec = log.begin({"saves": 3, "restores": 1, "exact_hits": 0, "tokens_avoided": 100, "dropped": 2})
        rec.usage(Usage(prompt_tokens=50, cached_tokens=40, completion_tokens=5, prefill_ms=12.5, gen_ms=80.0,
                        finish="length", queue_ms=7.0))
        d = rec.finish("ok", {"saves": 4, "restores": 2, "exact_hits": 1, "tokens_avoided": 140, "dropped": 2}, stream=False)
        self.assertEqual(d["wait_ms"], 7.0)
        self.assertEqual(d["new_tokens"], 10)
        self.assertEqual(d["finish"], "length")
        self.assertEqual(d["conv_cache"], {"saves": 1, "restores": 1, "exact_hits": 1, "tokens_avoided": 40, "dropped": 0})

    def test_ttft_uses_first_prompt_reading_and_wait(self):
        rec = ysrv.RequestLog(True).begin(None)
        rec.usage(Usage(queue_ms=7.0, prompt_ms=12.3, prefill_ms=99.0))
        self.assertEqual(rec.finish("ok", None, stream=False)["ttft_ms"], 19.3)

    def test_loop_guard_reports_only_counts(self):
        rec = ysrv.RequestLog(True).begin(None)
        rec.usage(Usage(queue_ms=0, loop_guard={"where": "reasoning", "kind": "repeat", "period": 3,
                                                "run": 4, "at": 12, "tokens_before": 15,
                                                "answer_tokens": 5, "extra_tokens": 6, "text": SECRET}))
        d = rec.finish("ok", None, stream=False)
        self.assertEqual(d["loop_guard"], {"period": 3, "run": 4, "at": 12, "tokens_before": 15,
                                          "answer_tokens": 5, "extra_tokens": 6})
        self.assertNotIn(SECRET, json.dumps(d))

    def test_disabled_log_begins_nothing(self):
        self.assertIsNone(ysrv.RequestLog(False).begin(None))

    def test_from_env_canonical_and_false_values(self):
        for off_val in ("", "0", "false", "off", "no", "none"):
            with mock.patch.dict(os.environ, {"YASAKANI_REQUEST_LOG": off_val}, clear=True):
                self.assertFalse(ysrv.RequestLog.from_env().enabled, off_val)
        with mock.patch.dict(os.environ, {"YSKN_REQUEST_LOG": "1"}, clear=True):
            self.assertTrue(ysrv.RequestLog.from_env().enabled)

    def test_emit_swallows_finish_errors(self):
        rec = ysrv.RequestLog(True).begin(None)
        rec.usage(Usage(prompt_ms=None))  # type: ignore[arg-type]
        rec.emit("ok", None, stream=False)  # must never raise into HTTP finally block


if __name__ == "__main__":
    unittest.main()
