# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""CPU only: Qwen4 in an agent does not read the whole conversation again (issue #83).

1. A request cut by its client while it generates keeps the conversation in the engine when it is whole (text, native position
   equal to the tokens read): the next request continues it or rolls it back.  Anything else is reset as before.
2. With the conversation cache, a text conversation that gets an image at its end is saved before the engine reads the prompt
   with the image, and the next text turn of it (the image answered and replaced by text) restores it and reads only the rest.

The mock model's next token depends on every token read (``_next_of``), so a wrong restore, a wrong roll-back or a wrong Python
mirror shows as a token different from reading the same prompt from scratch.
"""
from __future__ import annotations

import sys
import threading
import unittest
from unittest import mock
from pathlib import Path

import numpy as np

PKG_PYTHON = Path(__file__).resolve().parent.parent
if str(PKG_PYTHON) not in sys.path:
    sys.path.insert(0, str(PKG_PYTHON))

from yasakani import qwen4_native as qnat  # noqa: E402
from yasakani import qwen4_tokenizer as qtok  # noqa: E402
from yasakani.chat import Usage  # noqa: E402
from yasakani.qwen4_conv_cache import Qwen4ConvCache  # noqa: E402
from yasakani.server import ApiState, ServerConfig, bind  # noqa: E402

from tests.test_qwen4_conv_cache import GRAIN, StateMockDll, _alone, _engine  # noqa: E402
from tests.test_server_keepalive_and_cancel import (  # noqa: E402
    _FakeEngine, _FakeRunner, _force_abort_socket, _read_all, _send_raw_post,
)

TEXT = list(range(100, 140))                     # a text conversation of 40 tokens
IMG = [qtok.VISION_START_ID, qtok.IMAGE_PAD_ID, qtok.VISION_END_ID]


def _emb(n: int = 1) -> np.ndarray:
    return np.zeros((n, qnat.VISION_OUT_DIM), dtype=np.uint16)


# ---- 1. engine level: keep_after_disconnect ---------------------------------------------------------------------------
class TestKeepAfterDisconnect(unittest.TestCase):
    def test_a_whole_text_conversation_stays_and_the_next_prompt_continues_it(self):
        m = StateMockDll()
        with _engine(m) as eng:
            eng.read_prompt(TEXT)
            for t in (7, 8, 9):                           # three generated tokens fed, then the client leaves
                eng.step(t)
            eng.cancel()
            self.assertTrue(eng.keep_after_disconnect())
            self.assertEqual(eng.position(), len(TEXT) + 3)
            self.assertFalse(eng._cancelled)
            # next prompt = the partial answer kept + a new user turn: only the new part is read
            nxt, cached = eng.read_prompt(TEXT + [7, 8, 9, 50, 51])
            self.assertEqual(cached, len(TEXT) + 3)
            self.assertEqual(nxt, _alone(TEXT + [7, 8, 9, 50, 51]))

    def test_the_next_prompt_without_the_partial_answer_rolls_back(self):
        m = StateMockDll()
        with _engine(m) as eng:
            eng.read_prompt(TEXT)
            for t in (7, 8, 9):
                eng.step(t)
            eng.cancel()
            self.assertTrue(eng.keep_after_disconnect())
            before = m.stats["prefill_tokens"]
            nxt, cached = eng.read_prompt(TEXT + [60, 61])  # the partial answer was dropped by the client
            self.assertEqual(cached, len(TEXT))
            self.assertEqual(m.stats["prefill_tokens"] - before, 2)
            self.assertEqual(nxt, _alone(TEXT + [60, 61]))

    def test_the_same_prompt_again_is_not_answered_with_the_cut_prediction(self):
        m = StateMockDll()
        with _engine(m) as eng:
            eng.read_prompt(TEXT)
            eng.cancel()
            self.assertTrue(eng.keep_after_disconnect())
            self.assertTrue(eng._had_cancel)              # Case 1 (exact match) stays off: the prompt is read again
            nxt, _ = eng.read_prompt(TEXT)
            self.assertEqual(nxt, _alone(TEXT))

    def test_an_image_state_or_a_mismatch_or_no_truncate_is_reset(self):
        m = StateMockDll()
        with _engine(m) as eng:
            eng.prefill_multimodal([1, 2] + IMG, _emb(), image_grids_thw=[(1, 2, 2)])
            self.assertFalse(eng.keep_after_disconnect())     # image state: the caller resets
            eng.reset()
            self.assertFalse(eng.keep_after_disconnect())     # nothing held
            eng.read_prompt(TEXT)
            m._get(eng._handle).pos += 1                      # native position != tokens read (a cut inside a native call)
            self.assertFalse(eng.keep_after_disconnect())
        m2 = StateMockDll(support_truncate=False)
        with _engine(m2) as eng:
            eng.read_prompt(TEXT)
            self.assertFalse(eng.keep_after_disconnect())     # a library that cannot clear the cancel flag in place

    def test_a_failed_native_call_since_the_last_reset_is_reset(self):
        """Same length, different content: a native call that failed part way (here a refused step that the Python mirror
        did not follow) leaves a state that the position check alone cannot tell apart; the engine is not kept."""
        m = StateMockDll()
        with _engine(m) as eng:
            eng.read_prompt(TEXT)
            eng.step(7)
            try:
                eng._check(qnat.STATUS_ERR_CUDA, "yskn_q4_step")
            except qnat.Qwen4Error:
                pass
            self.assertEqual(eng.position(), len(TEXT) + 1)  # the counts still agree
            self.assertFalse(eng.keep_after_disconnect())
            eng.reset()                                       # a reset clears the doubt
            eng.read_prompt(TEXT)
            self.assertTrue(eng.keep_after_disconnect())

    def test_a_step_draft_refused_by_the_cancel_flag_is_not_a_doubt(self):
        m = StateMockDll()
        with _engine(m) as eng:
            nxt, _ = eng.read_prompt(TEXT)
            eng.cancel()
            with self.assertRaises(qnat.Qwen4Error):
                eng.step_draft(nxt, max_draft=4, stop_ids=qtok.EOS_IDS)
            self.assertTrue(eng.keep_after_disconnect())

    def test_the_cut_prediction_is_not_saved_with_the_conversation(self):
        m = StateMockDll(support_vision=True)
        eng = _engine(m)
        cache = Qwen4ConvCache(1 << 20, min_tokens=4, grain=GRAIN)
        eng.attach_conv_cache(cache)
        with eng:
            eng.read_prompt(TEXT)
            eng.step(7)
            eng.cancel()
            self.assertTrue(eng.keep_after_disconnect())
            self.assertIsNone(eng._last_pred)
            eng.read_prompt_multimodal(TEXT + [7] + IMG, _emb(), image_grids_thw=[(1, 2, 2)])
            self.assertEqual(cache.stats["saves"], 1)
            self.assertIsNone(cache._saved[-1].last_pred)
            nxt, cached = eng.read_prompt(TEXT + [7])        # the same text exactly: read, not the cut prediction
            self.assertEqual(nxt, _alone(TEXT + [7]))

    def test_a_failing_cache_save_before_an_image_still_reads_the_image(self):
        m = StateMockDll(support_vision=True)
        eng = _engine(m)
        cache = Qwen4ConvCache(1 << 20, min_tokens=4, grain=GRAIN)
        eng.attach_conv_cache(cache)

        def boom(*a, **k):
            raise RuntimeError("save failed")
        cache.save = boom
        with eng:
            eng.read_prompt(TEXT)
            _, cached = eng.read_prompt_multimodal(TEXT + IMG, _emb(), image_grids_thw=[(1, 2, 2)])
            self.assertEqual(cached, 0)
            self.assertIsNotNone(eng._fed_mm_sig)


# ---- 2. engine level: image turns and the conversation cache ----------------------------------------------------------
class TestImageTurnsKeepTheTextConversation(unittest.TestCase):
    def _eng(self, m: StateMockDll):
        eng = _engine(m)
        cache = Qwen4ConvCache(1 << 20, min_tokens=4, grain=GRAIN)
        self.assertTrue(eng.attach_conv_cache(cache))
        return eng, cache

    def test_text_then_image_then_text_reads_only_the_new_part(self):
        m = StateMockDll(support_vision=True)
        eng, cache = self._eng(m)
        with eng:
            eng.read_prompt(TEXT)
            mm = TEXT + [70] + IMG + [71]
            _, cached = eng.read_prompt_multimodal(mm, _emb(), image_grids_thw=[(1, 2, 2)])
            self.assertEqual(cached, 0)                       # the image is read (with the whole prompt) as before
            self.assertEqual(cache.stats["saves"], 1)         # but the text conversation was saved first
            self.assertIsNotNone(eng._fed_mm_sig)
            before = m.stats["prefill_tokens"]
            nxt_txt = TEXT + [70, 72, 73, 71, 80, 81]         # the image replaced by text, then a new turn
            nxt, cached = eng.read_prompt(nxt_txt)
            self.assertEqual(cached, len(TEXT))
            self.assertEqual(m.stats["prefill_tokens"] - before, len(nxt_txt) - len(TEXT))
            self.assertEqual(nxt, _alone(nxt_txt))
            self.assertIsNone(eng._fed_mm_sig)
            self.assertEqual(cache.stats["restores"], 1)

    def test_a_prompt_that_does_not_extend_the_saved_text_reads_everything(self):
        m = StateMockDll(support_vision=True)
        eng, cache = self._eng(m)
        with eng:
            eng.read_prompt(TEXT)
            eng.read_prompt_multimodal(TEXT + IMG, _emb(), image_grids_thw=[(1, 2, 2)])
            other = [5] + TEXT[1:] + [90]                     # diverges at token 0
            nxt, cached = eng.read_prompt(other)
            self.assertEqual((nxt, cached), (_alone(other), 0))
            self.assertEqual(cache.stats["restores"], 0)

    def test_no_cache_keeps_the_old_behaviour(self):
        m = StateMockDll(support_vision=True)
        with _engine(m) as eng:
            eng.read_prompt(TEXT)
            eng.read_prompt_multimodal(TEXT + IMG, _emb(), image_grids_thw=[(1, 2, 2)])
            nxt, cached = eng.read_prompt(TEXT + [70, 71])
            self.assertEqual((nxt, cached), (_alone(TEXT + [70, 71]), 0))
            self.assertEqual(m.stats["state_save"], 0)

    def test_an_image_state_is_never_saved(self):
        m = StateMockDll(support_vision=True)
        eng, cache = self._eng(m)
        with eng:
            eng.read_prompt_multimodal(TEXT + IMG, _emb(), image_grids_thw=[(1, 2, 2)])
            eng.read_prompt_multimodal([1, 2, 3, 4, 5] + IMG, _emb(), image_grids_thw=[(1, 2, 2)])
            eng.read_prompt(B := [3, 3, 3, 3, 3, 3])
            self.assertEqual(cache.stats["saves"], 0)
            self.assertEqual(cache.stats["save_errors"], 0)
            self.assertEqual(eng.fed_ids, tuple(B))


# ---- 3. server level: a request cut once it runs ------------------------------------------------------------------------
class _KeepEngine(_FakeEngine):
    def __init__(self, keep: bool, raise_: bool = False):
        super().__init__()
        self.keep, self.raise_, self.keep_calls = keep, raise_, 0

    def keep_after_disconnect(self) -> bool:
        self.keep_calls += 1
        if self.raise_:
            raise RuntimeError("boom")
        return self.keep


class TestServerKeepsAWholeConversationAfterACut(unittest.TestCase):
    def _cut(self, engine) -> None:
        started = threading.Event()

        def run(eng_, params, emit, prepared, eng, cancel_cb):
            if params.messages[-1]["content"] == "ping":
                emit("content", "ok")
                return Usage(prompt_tokens=4, completion_tokens=1, finish="stop")
            emit("content", "first")
            started.set()
            eng_.cancel_event.wait(timeout=5.0)
            return Usage(prompt_tokens=4, completion_tokens=1, finish="stop")

        state = ApiState(ServerConfig(host="127.0.0.1", port=0, model_id="test-model"))
        state.runner = _FakeRunner(engine, run)
        httpd = bind(state)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            s = _send_raw_post(port, {"messages": [{"role": "user", "content": "long"}], "stream": True})
            self.assertTrue(started.wait(timeout=3.0))
            _force_abort_socket(s)
            self.assertTrue(engine.cancel_event.wait(timeout=2.0))
            s2 = _send_raw_post(port, {"messages": [{"role": "user", "content": "ping"}], "stream": True})
            try:
                self.assertIn(b"[DONE]", _read_all(s2, timeout=5.0))
            finally:
                s2.close()
        finally:
            httpd.shutdown()
            httpd.server_close()
            th.join(timeout=3.0)

    def test_a_whole_conversation_is_kept(self):
        engine = _KeepEngine(keep=True)
        self._cut(engine)
        self.assertEqual(engine.keep_calls, 1)
        self.assertEqual(engine.reset_calls, 0)

    def test_an_engine_that_cannot_keep_it_is_reset(self):
        engine = _KeepEngine(keep=False)
        self._cut(engine)
        self.assertEqual(engine.keep_calls, 1)
        self.assertGreaterEqual(engine.reset_calls, 1)

    def test_a_failing_check_resets(self):
        engine = _KeepEngine(keep=True, raise_=True)
        self._cut(engine)
        self.assertGreaterEqual(engine.reset_calls, 1)

    def test_a_cancel_still_running_in_the_watchdog_resets(self):
        """A late cancel must not reach the engine after the check: if the cancel the watchdog started has not returned, the
        engine is reset instead of kept."""
        engine = _KeepEngine(keep=True)
        release = threading.Event()
        orig_cancel = engine.cancel

        def slow_cancel():
            orig_cancel()
            release.wait(timeout=6.0)                     # still inside engine.cancel() when the request ends
        engine.cancel = slow_cancel
        try:
            with mock.patch.object(threading.Event, "wait", _short_wait(engine.cancel_event)):
                self._cut(engine)
        finally:
            release.set()
        self.assertEqual(engine.keep_calls, 0)
        self.assertGreaterEqual(engine.reset_calls, 1)


def _short_wait(keep_event):
    """threading.Event.wait with a 0.2 s cap for the server's wait on the cancel, the full timeout for the test's own events."""
    real = threading.Event.wait

    def w(self, timeout=None):
        if self is not keep_event and timeout == 2.0:
            return real(self, 0.2)
        return real(self, timeout)
    return w


if __name__ == "__main__":
    unittest.main()
