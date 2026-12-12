"""Qwen4: saving / restoring the engine state (yskn_q4_state_*) and the conversation cache (--conv-cache-mib).

CPU only: a ctypes mock of the Qwen4 C ABI (``MockQwen4CDll`` of test_qwen4_pkg) extended with the state entries.  The mock's
next token is a function of the whole token record, so a wrong restore (or a wrong Python mirror) shows as a different token.
"""
from __future__ import annotations

import ctypes as C
import struct
import sys
import unittest
import zlib
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

PKG_PYTHON = Path(__file__).resolve().parent.parent
if str(PKG_PYTHON) not in sys.path:
    sys.path.insert(0, str(PKG_PYTHON))

from yasakani import qwen4_native as qnat  # noqa: E402
from yasakani.qwen4_conv_cache import Qwen4ConvCache  # noqa: E402

from tests.test_qwen4_pkg import MockQwen4CDll  # noqa: E402

_MAGIC = b"YQ4S"
_HDR = struct.Struct("<4sIQIi")       # magic, version, instance id, n ids, crc32 of the ids


def _next_of(fed: List[int]) -> int:
    """The mock model: the next token depends on every token read so far."""
    h = zlib.crc32(np.asarray(fed, dtype=np.int32).tobytes())
    return 1000 + (h % 5000)


def _hook(st: Any, logits: np.ndarray) -> int:
    tok = _next_of(st.fed)
    logits[tok] = 12.0
    return tok


class StateMockDll(MockQwen4CDll):
    """MockQwen4CDll + yskn_q4_state_bytes/save/restore and yskn_q4_host_pinned/_free."""

    def __init__(self, *, support_state: bool = True, support_pinned: bool = True, state_version: int = 0, **kw: Any):
        kw.setdefault("logits_hook", _hook)
        self.state_version = state_version     # 0 = no yskn_q4_state_version export (a library before blob v3)
        self.support_state = support_state
        self.support_pinned = support_pinned
        self.fail_save_code = None
        self.fail_restore_code = None          # a CUDA-like failure after the checks: the C side resets the engine
        self.pinned: Dict[int, Any] = {}
        super().__init__(**kw)
        self.stats.update(state_bytes=0, state_save=0, state_restore=0, pinned=0, pinned_free=0)
        self.instance_id = 0x1234ABCD

    def _bind_callbacks(self) -> None:
        super()._bind_callbacks()
        P, I32, U64 = C.c_void_p, C.c_int32, C.c_uint64

        def reg(name: str, restype: Any, argtypes: list, fn: Any) -> None:
            cb = C.CFUNCTYPE(restype, *argtypes)(fn)
            setattr(cb, "_mock_fixed_sig", True)
            self._refs.append(cb)
            setattr(self, name, cb)

        def blob_of(st: Any) -> bytes:
            ids = np.asarray(st.fed, dtype=np.int32).tobytes()
            return _HDR.pack(_MAGIC, 1, self.instance_id, len(st.fed), zlib.crc32(ids) - (1 << 31)) + ids

        def _bytes(h: int, out_n: Any) -> int:
            self.stats["state_bytes"] += 1
            st = self._get(h)
            if st is None or not out_n:
                return qnat.STATUS_ERR_INVALID_ARG
            if st.pos == 0:
                self._set_err(b"nothing to save at position 0")
                return qnat.STATUS_ERR_INVALID_ARG
            out_n[0] = len(blob_of(st))
            return qnat.STATUS_OK

        def _save(h: int, host: int, cap: int, out_n: Any) -> int:
            self.stats["state_save"] += 1
            st = self._get(h)
            if st is None or not host or not out_n:
                return qnat.STATUS_ERR_INVALID_ARG
            if self.fail_save_code is not None:
                self._set_err(b"simulated save failure")
                return int(self.fail_save_code)
            if st.pos == 0:
                return qnat.STATUS_ERR_INVALID_ARG
            b = blob_of(st)
            if len(b) > int(cap):
                self._set_err(b"buffer too small")
                return qnat.STATUS_ERR_INVALID_ARG
            C.memmove(host, b, len(b))
            out_n[0] = len(b)
            return qnat.STATUS_OK

        def _restore(h: int, host: int, n: int) -> int:
            self.stats["state_restore"] += 1
            st = self._get(h)
            if st is None or not host:
                return qnat.STATUS_ERR_INVALID_ARG
            raw = C.string_at(host, int(n))
            if len(raw) < _HDR.size:
                self._set_err(b"short state blob")
                return qnat.STATUS_ERR_FORMAT
            magic, ver, inst, n_ids, crc = _HDR.unpack_from(raw)
            ids = raw[_HDR.size:]
            if (magic != _MAGIC or ver != 1 or inst != self.instance_id or len(ids) != 4 * n_ids
                    or zlib.crc32(ids) - (1 << 31) != crc or n_ids > st.max_ctx):
                self._set_err(b"state blob refused")
                return qnat.STATUS_ERR_FORMAT
            if self.fail_restore_code is not None:
                st.pos, st.fed = 0, []
                self._set_err(b"simulated CUDA failure in restore: engine reset")
                return int(self.fail_restore_code)
            st.fed = np.frombuffer(ids, dtype=np.int32).astype(int).tolist()
            st.pos = len(st.fed)
            st.logits.fill(-20.0)
            st.logits[_next_of(st.fed)] = 12.0
            return qnat.STATUS_OK

        def _pinned(nbytes: int, out_p: Any) -> int:
            self.stats["pinned"] += 1
            buf = C.create_string_buffer(int(nbytes))
            addr = C.addressof(buf)
            self.pinned[addr] = buf
            out_p[0] = addr
            return qnat.STATUS_OK

        def _pinned_free(p: int) -> int:
            self.stats["pinned_free"] += 1
            self.pinned.pop(int(p or 0), None)
            return qnat.STATUS_OK

        if self.support_state:
            reg("yskn_q4_state_bytes", I32, [P, C.POINTER(U64)], _bytes)
            reg("yskn_q4_state_save", I32, [P, P, U64, C.POINTER(U64)], _save)
            reg("yskn_q4_state_restore", I32, [P, P, U64], _restore)
        if self.state_version:
            reg("yskn_q4_state_version", I32, [], lambda: self.state_version)
        if self.support_pinned:
            reg("yskn_q4_host_pinned", I32, [U64, C.POINTER(P)], _pinned)
            reg("yskn_q4_host_pinned_free", I32, [P], _pinned_free)


def _engine(mock: StateMockDll, **kw: Any) -> qnat.Qwen4Engine:
    return qnat.Qwen4Engine("m.yskn", "p.ple8", max_ctx=4096, lib=qnat.Qwen4NativeLib(cdll=mock), **kw)


def _alone(ids: List[int]) -> int:
    """The token the mock model gives after reading ``ids`` from scratch (the reference)."""
    return _next_of(list(ids))


A = [11, 12, 13, 14, 15, 16, 17, 18]
B = [21, 22, 23, 24, 25, 26, 27, 28]
GRAIN = 256


# ---- engine level: yskn_q4_state_* -----------------------------------------------------------------------------------
class TestQwen4EngineState(unittest.TestCase):
    def test_library_reports_the_state_entries(self):
        self.assertTrue(qnat.Qwen4NativeLib(cdll=StateMockDll()).supports_state)
        self.assertFalse(qnat.Qwen4NativeLib(cdll=StateMockDll(support_state=False)).supports_state)

    def test_save_overwrite_restore_continues_as_if_never_left(self):
        mock = StateMockDll()
        with _engine(mock) as eng:
            eng.prefill(A)
            buf = eng.host_buffer(eng.state_bytes())
            n = eng.save_state(buf)
            last = eng._last_pred
            eng.reset()
            eng.prefill(B + B)
            eng.restore_state(buf, n, A, last)
            self.assertEqual(eng.position(), len(A))
            self.assertEqual(eng.fed_ids, tuple(A))
            self.assertEqual(int(np.argmax(eng.get_logits())), _alone(A))
            self.assertEqual(eng.step(99), _alone(A + [99]))
            buf.free()

    def test_a_damaged_blob_is_refused_and_the_live_state_kept(self):
        mock = StateMockDll()
        with _engine(mock) as eng:
            eng.prefill(A)
            buf = eng.host_buffer(eng.state_bytes())
            n = eng.save_state(buf)
            eng.reset()
            eng.prefill(B)
            C.memset(buf.ptr.value + n - 1, 0x55, 1)          # one byte of the payload
            with self.assertRaises(qnat.Qwen4Error):
                eng.restore_state(buf, n, A, None)
            self.assertEqual(eng.fed_ids, tuple(B))
            self.assertEqual(eng.position(), len(B))
            self.assertEqual(eng.step(7), _alone(B + [7]))

    def test_a_restore_that_fails_part_way_leaves_the_engine_empty(self):
        mock = StateMockDll()
        with _engine(mock) as eng:
            eng.prefill(A)
            buf = eng.host_buffer(eng.state_bytes())
            n = eng.save_state(buf)
            mock.fail_restore_code = qnat.STATUS_ERR_CUDA
            with self.assertRaisesRegex(qnat.Qwen4Error, "yskn_q4_state_restore.*simulated CUDA failure"):
                eng.restore_state(buf, n, A, None)
            self.assertEqual(eng.fed_ids, ())
            self.assertEqual(eng.position(), 0)

    def test_host_buffer_is_pinned_when_the_library_can(self):
        mock = StateMockDll()
        with _engine(mock) as eng:
            b = eng.host_buffer(1000)
            self.assertTrue(b.pinned)
            self.assertEqual(mock.stats["pinned"], 1)
            b.free()
            self.assertEqual(mock.stats["pinned_free"], 1)
        mock2 = StateMockDll(support_pinned=False)
        with _engine(mock2) as eng2:
            b2 = eng2.host_buffer(1000)
            self.assertFalse(b2.pinned)
            self.assertGreaterEqual(b2.cap, 1000)
            b2.free()


# ---- the conversation cache in read_prompt ---------------------------------------------------------------------------
class TestQwen4ConvCache(unittest.TestCase):
    def _cached_engine(self, mock: StateMockDll, limit: int = 1 << 20, min_tokens: int = 4):
        eng = _engine(mock)
        cache = Qwen4ConvCache(limit, min_tokens=min_tokens, grain=GRAIN)
        eng.attach_conv_cache(cache)
        return eng, cache

    def test_off_by_default_read_prompt_unchanged(self):
        mock = StateMockDll(support_truncate=False)
        with _engine(mock) as eng:
            eng.read_prompt(A)
            eng.read_prompt(B)
            nxt, cached = eng.read_prompt(A + [1, 2])
            self.assertEqual((nxt, cached), (_alone(A + [1, 2]), 0))
            self.assertEqual(mock.stats["state_save"], 0)
            self.assertEqual(mock.stats["state_restore"], 0)

    def test_truncate_failure_raises_before_prefilling_or_caching_partial_state(self):
        target = 6
        prompt = A[:target] + [99]
        for op in ("truncate", "read_prompt"):
            for code in (qnat.STATUS_ERR_IO, qnat.STATUS_ERR_CUDA):
                with self.subTest(op=op, code=code):
                    mock = StateMockDll()
                    eng, cache = self._cached_engine(mock)
                    with eng:
                        eng.read_prompt(B)
                        eng.read_prompt(A)
                        before = dict(mock.stats)
                        self.assertEqual(cache.saved_tokens(), [tuple(B)])
                        mock.fail_truncate_code = code
                        with self.assertRaisesRegex(
                            qnat.Qwen4Error, rf"yskn_q4_truncate failed \(code {code}\).*checkpoint restore copy failure"
                        ):
                            getattr(eng, op)(target if op == "truncate" else prompt)
                        self.assertEqual(eng.fed_ids, ())
                        self.assertIsNone(eng._last_pred)
                        self.assertEqual(eng.position(), 0)
                        self.assertEqual(mock.stats["truncate"], before["truncate"] + 1)
                        self.assertEqual(mock.stats["reset"], before["reset"] + 1)
                        for call in ("prefill", "state_bytes", "state_save", "state_restore"):
                            self.assertEqual(mock.stats[call], before[call], call)
                        self.assertEqual(cache.saved_tokens(), [tuple(B)])
                        self.assertEqual(eng.read_prompt(prompt), (_alone(prompt), 0))
                        self.assertEqual(eng.step(9), _alone(prompt + [9]))

    def test_unsupported_checkpoint_can_save_the_outgoing_conversation(self):
        mock = StateMockDll(support_truncate=False)
        eng, cache = self._cached_engine(mock)
        with eng:
            eng.read_prompt(A)
            prompt = A[:6] + [99]
            self.assertEqual(eng.read_prompt(prompt), (_alone(prompt), 0))
            self.assertEqual(mock.stats["truncate"], 1)
            self.assertEqual(cache.saved_tokens(), [tuple(A)])
            self.assertEqual(eng.read_prompt(A + [9]), (_alone(A + [9]), len(A)))

    def test_two_conversations_alternate_and_the_one_that_returns_reads_only_its_new_part(self):
        mock = StateMockDll(support_truncate=False)
        eng, cache = self._cached_engine(mock)
        with eng:
            eng.read_prompt(A)
            eng.read_prompt(B)                                 # A loses the engine: saved
            before = mock.stats["prefill_tokens"]
            nxt, cached = eng.read_prompt(A + [1, 2, 3])
            self.assertEqual(nxt, _alone(A + [1, 2, 3]))
            self.assertEqual(cached, len(A))
            self.assertEqual(mock.stats["prefill_tokens"] - before, 3)
            self.assertEqual(cache.stats["saves"], 2)          # A, then B when A came back
            self.assertEqual(cache.stats["restores"], 1)
            self.assertEqual(cache.stats["tokens_avoided"], len(A))
            nxt2, cached2 = eng.read_prompt(B + [5])           # and B comes back too
            self.assertEqual((nxt2, cached2), (_alone(B + [5]), len(B)))

    def test_exact_hit_needs_no_reading(self):
        mock = StateMockDll(support_truncate=False)
        eng, cache = self._cached_engine(mock)
        with eng:
            eng.read_prompt(A)
            eng.read_prompt(B)
            before = mock.stats["prefill"]
            nxt, cached = eng.read_prompt(A)
            self.assertEqual((nxt, cached), (_alone(A), len(A)))
            self.assertEqual(mock.stats["prefill"], before)
            self.assertEqual(int(np.argmax(eng.get_logits())), _alone(A))
            self.assertEqual(cache.stats["exact_hits"], 1)

    def test_the_longest_saved_prefix_is_chosen(self):
        mock = StateMockDll(support_truncate=False)
        eng, cache = self._cached_engine(mock)
        with eng:
            eng.read_prompt(A[:5])
            eng.read_prompt(B)                                 # saves A[:5]
            eng.read_prompt(A[:5] + [40, 41, 42])              # restores A[:5], then B... is it saved? yes
            eng.read_prompt(B + [9, 9])                        # saves A[:5]+[40,41,42]
            nxt, cached = eng.read_prompt(A[:5] + [40, 41, 42, 43])
            self.assertEqual(cached, 8)
            self.assertEqual(nxt, _alone(A[:5] + [40, 41, 42, 43]))

    def test_the_longest_saved_prefix_wins_over_an_older_shorter_one(self):
        mock = StateMockDll(support_truncate=False)
        eng, cache = self._cached_engine(mock)
        P = A[:5]
        X = P + [40, 41, 42]
        with eng:
            eng.read_prompt(P)
            eng.read_prompt(B)                                 # P saved
            eng.read_prompt(X)                                 # P restored and grown to X; B saved
            eng.read_prompt(P + [77])                          # X saved while P (the candidate) is protected (and promoted to MRU)
            self.assertEqual(sorted(len(t) for t in cache.saved_tokens() if tuple(t[:5]) == tuple(P)), [5, 8])
            nxt, cached = eng.read_prompt(X + [1])
            self.assertEqual((nxt, cached), (_alone(X + [1]), 8))

    def test_a_saved_conversation_that_grew_replaces_its_shorter_version(self):
        mock = StateMockDll(support_truncate=False)
        eng, cache = self._cached_engine(mock)
        with eng:
            eng.read_prompt(A)
            eng.read_prompt(B)
            eng.read_prompt(A + [1, 2])                        # A restored and grown, B saved
            eng.read_prompt(B + [3])                           # A+[1,2] saved: A alone is dropped
            saved = sorted(len(t) for t in cache.saved_tokens())
            self.assertNotIn(tuple(A), [tuple(t) for t in cache.saved_tokens()])
            self.assertIn(len(A) + 2, saved)

    def test_short_conversations_are_not_saved(self):
        mock = StateMockDll(support_truncate=False)
        eng, cache = self._cached_engine(mock, min_tokens=100)
        with eng:
            eng.read_prompt(A)
            eng.read_prompt(B)
            self.assertEqual(cache.stats["saves"], 0)
            self.assertEqual(mock.stats["state_save"], 0)

    def test_the_cache_keeps_within_its_memory_and_drops_the_oldest(self):
        mock = StateMockDll(support_truncate=False)
        eng, cache = self._cached_engine(mock, limit=2 * GRAIN)   # room for two blobs of one grain
        with eng:
            convs = [[100 + 10 * k + i for i in range(8)] for k in range(4)]
            for c in convs:
                eng.read_prompt(c)
            eng.read_prompt([7] * 8)                           # convs[3] saved, convs[0] and [1] dropped
            self.assertLessEqual(cache.used_bytes(), 2 * GRAIN)
            kept = [tuple(t) for t in cache.saved_tokens()]
            self.assertEqual(kept, [tuple(convs[2]), tuple(convs[3])])
            self.assertGreaterEqual(cache.stats["dropped"], 2)
            _, cached = eng.read_prompt(convs[0] + [1])
            self.assertEqual(cached, 0)

    def test_a_full_cache_never_gives_away_the_conversation_it_restores(self):
        mock = StateMockDll(support_truncate=False)
        eng, cache = self._cached_engine(mock, limit=GRAIN)       # room for one blob
        with eng:
            eng.read_prompt(A)
            eng.read_prompt(B)                                 # A saved (the only one)
            nxt, cached = eng.read_prompt(A + [1])             # saving B would drop A: B is not saved
            self.assertEqual((nxt, cached), (_alone(A + [1]), len(A)))
            self.assertLessEqual(cache.used_bytes(), GRAIN)

    def test_a_failed_save_reads_the_turn_again(self):
        mock = StateMockDll(support_truncate=False)
        eng, cache = self._cached_engine(mock)
        with eng:
            eng.read_prompt(A)
            mock.fail_save_code = qnat.STATUS_ERR_CUDA
            eng.read_prompt(B)
            mock.fail_save_code = None
            nxt, cached = eng.read_prompt(A + [1])
            self.assertEqual((nxt, cached), (_alone(A + [1]), 0))
            self.assertEqual(cache.stats["save_errors"], 1)

    def test_a_refused_restore_reads_the_turn_again_and_drops_the_blob(self):
        mock = StateMockDll(support_truncate=False)
        eng, cache = self._cached_engine(mock)
        with eng:
            eng.read_prompt(A)
            eng.read_prompt(B)
            mock.instance_id ^= 1                              # as if the blob came from another load
            nxt, cached = eng.read_prompt(A + [1])
            self.assertEqual((nxt, cached), (_alone(A + [1]), 0))
            self.assertEqual(cache.stats["restore_errors"], 1)
            self.assertNotIn(tuple(A), [tuple(t) for t in cache.saved_tokens()])

    def test_a_restore_that_fails_part_way_reads_the_turn_again(self):
        mock = StateMockDll(support_truncate=False)
        eng, cache = self._cached_engine(mock)
        with eng:
            eng.read_prompt(A)
            eng.read_prompt(A[:2] + B[2:])
            self.assertIn(tuple(A), cache.saved_tokens())
            mock.fail_restore_code = qnat.STATUS_ERR_CUDA
            prompt = A + [1]
            self.assertEqual(eng.read_prompt(prompt), (_alone(prompt), 0))
            self.assertEqual(eng.fed_ids, tuple(prompt))
            self.assertEqual(eng.position(), len(prompt))
            self.assertEqual(cache.stats["restore_errors"], 1)

    def test_cache_restore_with_failed_recovery_requires_reset_before_reuse(self):
        mock = StateMockDll()
        eng, cache = self._cached_engine(mock)
        with eng:
            eng.read_prompt(A)
            eng.read_prompt(B)
            mock.fail_restore_code = qnat.STATUS_ERR_CUDA
            mock.fail_reset = True
            before = dict(mock.stats)
            with self.assertRaisesRegex(qnat.Qwen4Error, "simulated CUDA failure.*simulated reset device failure"):
                eng.read_prompt(A + [1])
            self.assertEqual(eng.fed_ids, ())
            self.assertEqual(mock.stats["reset"], before["reset"] + 1)
            self.assertEqual(mock.stats["prefill"], before["prefill"])
            self.assertEqual(cache.saved_tokens(), [tuple(B)])
            saved = cache.find(B)
            for call, args in (
                (eng.save_state, (saved.buf,)),
                (eng.restore_state, (saved.buf, saved.n, B, None)),
                (eng.read_prompt, (B,)),
            ):
                with self.assertRaisesRegex(qnat.Qwen4Error, "Reset or reopen"):
                    call(*args)
            self.assertEqual(mock.stats["state_save"], before["state_save"] + 1)
            self.assertEqual(mock.stats["state_restore"], before["state_restore"] + 1)
            mock.fail_restore_code = None
            mock.fail_reset = False
            eng.reset()
            self.assertEqual(eng.read_prompt(B), (_alone(B), len(B)))

    def test_off_without_the_library_entries(self):
        mock = StateMockDll(support_state=False, support_truncate=False)
        eng = _engine(mock)
        with eng:
            self.assertFalse(eng.attach_conv_cache(Qwen4ConvCache(1 << 20, min_tokens=4, grain=GRAIN)))
            self.assertIsNone(eng.conv_cache)
            eng.read_prompt(A)
            _, cached = eng.read_prompt(B)
            self.assertEqual(cached, 0)

    def test_status_and_close_free_the_buffers(self):
        mock = StateMockDll(support_truncate=False)
        eng, cache = self._cached_engine(mock)
        with eng:
            eng.read_prompt(A)
            eng.read_prompt(B)
            st = cache.status()
            for k in ("limit_mib", "pinned_mib", "saved", "saves", "restores", "exact_hits", "tokens_avoided",
                      "save_s", "restore_s", "dropped", "save_errors", "restore_errors"):
                self.assertIn(k, st)
            self.assertEqual(st["saved"], 1)
        self.assertEqual(cache.used_bytes(), 0)                # closing the engine frees the cache
        self.assertEqual(len(mock.pinned), 0)


# ---- serve --conv-cache-mib for Qwen4 ----------------------------------------------------------------------------------
class TestQwen4ServeConvCache(unittest.TestCase):
    def test_setup_attaches_a_cache_of_the_given_size(self):
        from yasakani import cli as ycli
        mock = StateMockDll()
        with _engine(mock) as eng:
            note = ycli._qwen4_setup_conv_cache(eng, 2048)
            self.assertIsNotNone(eng.conv_cache)
            self.assertEqual(eng.conv_cache.limit, 2048 << 20)
            self.assertEqual(eng.conv_cache.min_tokens, 1024)
            self.assertIn("2048 MiB", note)

    def test_setup_off_with_zero_or_without_the_library_entries(self):
        from yasakani import cli as ycli
        with _engine(StateMockDll()) as eng:
            self.assertIsNone(ycli._qwen4_setup_conv_cache(eng, 0))
            self.assertIsNone(eng.conv_cache)
        with _engine(StateMockDll(support_state=False)) as eng2:
            note = ycli._qwen4_setup_conv_cache(eng2, 512)
            self.assertIsNone(eng2.conv_cache)
            self.assertIn("cannot save", note)

    def test_setup_off_with_looped_qwen4(self):
        # the saved state does not carry the extra-pass slots of --loop T: the cache stays off rather than restore wrong state
        from yasakani import cli as ycli
        with _engine(StateMockDll()) as eng:
            note = ycli._qwen4_setup_conv_cache(eng, 2048, loop_passes=2)
            self.assertIsNone(eng.conv_cache)
            self.assertIn("--loop", note)
        with _engine(StateMockDll()) as eng2:
            self.assertIn("2048 MiB", ycli._qwen4_setup_conv_cache(eng2, 2048, loop_passes=1))
            self.assertIsNotNone(eng2.conv_cache)

    def test_state_version_of_the_library(self):
        # blob v3 (Looped-Qwen4 extra passes) is announced by yskn_q4_state_version; a library with the state calls but
        # without it saves v2 (no loop state), and one without the state calls saves nothing
        with _engine(StateMockDll(state_version=3)) as eng:
            self.assertEqual(eng.state_version, 3)
        with _engine(StateMockDll()) as eng:
            self.assertEqual(eng.state_version, 2)
        with _engine(StateMockDll(support_state=False)) as eng:
            self.assertEqual(eng.state_version, 0)

    def test_setup_on_with_looped_qwen4_when_the_library_saves_the_loop(self):
        # a library whose blob carries the extra passes (v3) keeps the cache on with --loop T
        from yasakani import cli as ycli
        with _engine(StateMockDll(state_version=3)) as eng:
            note = ycli._qwen4_setup_conv_cache(eng, 2048, loop_passes=3)
            self.assertIsNotNone(eng.conv_cache)
            self.assertIn("2048 MiB", note)

    def test_health_reports_the_cache(self):
        import http.client
        import json
        import threading
        import types
        from yasakani.server import ApiState, ServerConfig, bind
        mock = StateMockDll(support_truncate=False)
        with _engine(mock) as eng:
            eng.attach_conv_cache(Qwen4ConvCache(1 << 20, min_tokens=4, grain=GRAIN))
            eng.read_prompt(A)
            eng.read_prompt(B)
            cfg = ServerConfig(port=0, model_id="qwen4-35b-a3b", qwen4=True)
            state = ApiState(cfg)
            state.runner = types.SimpleNamespace(engine=eng)
            httpd = bind(state)
            t = threading.Thread(target=httpd.serve_forever, kwargs=dict(poll_interval=0.05), daemon=True)
            t.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
                conn.request("GET", "/health")
                body = json.loads(conn.getresponse().read())
                conn.close()
            finally:
                httpd.shutdown()
                httpd.server_close()
            self.assertEqual(body["conv_cache"]["saves"], 1)
            self.assertEqual(body["conv_cache"]["saved"], 1)
            self.assertEqual(body["conv_cache"]["limit_mib"], 1)


if __name__ == "__main__":
    unittest.main()
