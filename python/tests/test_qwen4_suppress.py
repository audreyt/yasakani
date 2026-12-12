# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Unit and integration tests for Qwen4-35B-A3B process-wide output token suppression (--suppress-tokens)."""
from __future__ import annotations

import contextlib
import ctypes as C
import hashlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from yasakani import cli as ycli  # noqa: E402
from yasakani import qwen4_native as qnat  # noqa: E402
from yasakani import qwen4_runner as qrun  # noqa: E402
from yasakani import qwen4_tokenizer as qtok  # noqa: E402
from yasakani import runtime as yruntime  # noqa: E402
from yasakani._native import YasakaniError  # noqa: E402

import test_qwen4_pkg as q4pkg  # noqa: E402


def _add_mock_suppress(mock_dll: q4pkg.MockQwen4CDll) -> list[list[int]]:
    recorded: list[list[int]] = []

    def _set_suppress(handle, ptr, n):
        n_i = int(n)
        if n_i < 0 or (n_i > 0 and not ptr):
            return qnat.STATUS_ERR_INVALID_ARG
        ids = [int(ptr[i]) for i in range(n_i)]
        recorded.append(ids)
        return qnat.STATUS_OK

    fn = _set_suppress
    fn.argtypes = [C.c_void_p, C.POINTER(C.c_int32), C.c_int32]
    fn.restype = C.c_int32
    mock_dll.yskn_q4_set_suppress = fn
    return recorded


class Qwen4SuppressLoaderTests(unittest.TestCase):
    def test_abi_header_and_signatures_declared(self):
        abi_txt = (Path(__file__).resolve().parents[2] / "include" / "yskn_qwen4_abi.h").read_text(encoding="utf-8")
        for sym in qnat.SUPPRESS_SIGNATURES:
            self.assertIn(sym, abi_txt)
        non_cache = [s for s in list(qnat.REQUIRED_SIGNATURES) + list(qnat.OPTIONAL_SIGNATURES)
                     if s not in qnat.STATE_SIGNATURES and s not in qnat.PINNED_SIGNATURES
                     and s not in getattr(qnat, "STATE_VERSION_SIGNATURES", {})]
        self.assertEqual(len(non_cache), 26)
        self.assertIn("yskn_q4_clef_features", non_cache)

    def test_load_qwen4_suppress_tokens_formats_and_guards(self):
        class StubTok:
            vocab_size = 248320
            special_tokens = {"<|im_end|>": 248046, "<think>": 248068}

            def token_to_id(self, s: str):
                return {"hello": 100, "world": 200, "</think>": 248069}.get(s)

        tok = StubTok()
        self.assertEqual(yruntime.load_qwen4_suppress_tokens([], vocab_size=248320, tok=tok), ())
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # BOM + target_token_ids + Qwen/Qwen3.8-27B metadata (mask_zh-TW_t1.json layout)
            p_t1 = d / "mask_t1.json"
            p_t1.write_bytes(
                b"\xef\xbb\xbf"
                + json.dumps(
                    {"name": "zh-TW-t1", "model": "Qwen/Qwen3.8-27B", "target_token_ids": [5, 10, 5], "n_target": 3}
                ).encode("utf-8")
            )
            p_arr = d / "arr.json"
            p_arr.write_text(json.dumps([20, 30]), encoding="utf-8")
            p_obj = d / "obj.json"
            p_obj.write_text(json.dumps({"suppress_tokens": [40], "token_ids": [50], "vocab_size": 248320}), encoding="utf-8")
            p_tok = d / "toks.json"
            p_tok.write_text(json.dumps({"tokens": ["hello", "world"]}), encoding="utf-8")

            ids = yruntime.load_qwen4_suppress_tokens([p_t1, p_arr, p_obj, p_tok], vocab_size=248320, tok=tok)
            self.assertEqual(ids, (5, 10, 20, 30, 40, 50, 100, 200))

            # Refuses special / control / EOS tokens unless allow_special=True
            for bad_id in (248044, 248046, 248068, 248069):
                p_sp = d / f"special_{bad_id}.json"
                p_sp.write_text(json.dumps([bad_id]), encoding="utf-8")
                with self.assertRaisesRegex(YasakaniError, "allow-suppress-special"):
                    yruntime.load_qwen4_suppress_tokens([p_sp], vocab_size=248320, tok=tok, allow_special=False)
                self.assertEqual(
                    yruntime.load_qwen4_suppress_tokens([p_sp], vocab_size=248320, tok=tok, allow_special=True),
                    (bad_id,),
                )

            # Refuses vocab_size mismatch / bool / invalid JSON objects / unknown tokens
            for name, payload in (
                ("bad_vs.json", {"vocab_size": 248000, "token_ids": [1]}),
                ("bad_vs_bool.json", {"vocab_size": True, "token_ids": [1]}),
                ("bad_nt.json", {"target_token_ids": [1, 2], "n_target": 5}),
                ("bad_nt_bool.json", {"target_token_ids": [1], "n_target": True}),
                ("bad_bool_id.json", [True]),
                ("bad_oob_id.json", [248320]),
                ("bad_neg_id.json", [-1]),
                ("bad_missing_tok.json", {"tokens": ["missing_single_tok"]}),
                ("bad_empty_obj.json", {"name": "no_ids"}),
            ):
                bp = d / name
                bp.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaises(YasakaniError, msg=name):
                    yruntime.load_qwen4_suppress_tokens([bp], vocab_size=248320, tok=tok)

            # Duplicate IDs beyond 20-token margin are deduplicated correctly before cap check
            at_limit = d / "at_limit.json"
            at_limit.write_text(
                json.dumps(list(range(248300)) + [0, 1, 2]), encoding="utf-8"
            )
            self.assertEqual(
                len(yruntime.load_qwen4_suppress_tokens([at_limit], vocab_size=248320, tok=tok, allow_special=True)),
                248300,
            )

            # Verifies optional tokenizer_sha256 against tiktoken.model / tokenizer.json when present
            tok_file = d / "tiktoken.model"
            tok_bytes = b"dGVzdA== 0\n"
            tok_file.write_bytes(tok_bytes)
            tok_sha = hashlib.sha256(tok_bytes).hexdigest()
            p_sha_ok = d / "sha_ok.json"
            p_sha_ok.write_text(
                json.dumps({"tokenizer_sha256": tok_sha, "token_ids": [15]}), encoding="utf-8"
            )
            self.assertEqual(
                yruntime.load_qwen4_suppress_tokens([p_sha_ok], vocab_size=248320, tok=tok, tok_root=d),
                (15,),
            )
            p_sha_list = d / "sha_list.json"
            p_sha_list.write_text(
                json.dumps({"tokenizer_sha256": ["deadbeef", tok_sha], "token_ids": [16]}), encoding="utf-8"
            )
            self.assertEqual(
                yruntime.load_qwen4_suppress_tokens([p_sha_list], vocab_size=248320, tok=tok, tokenizer_path=tok_file),
                (16,),
            )
            p_sha_bad = d / "sha_bad.json"
            p_sha_bad.write_text(
                json.dumps({"tokenizer_sha256": "0" * 64, "token_ids": [17]}), encoding="utf-8"
            )
            with self.assertRaisesRegex(YasakaniError, "SHA-256"):
                yruntime.load_qwen4_suppress_tokens([p_sha_bad], vocab_size=248320, tok=tok, tok_root=d)
            with self.assertRaisesRegex(YasakaniError, "no active tokenizer file"):
                yruntime.load_qwen4_suppress_tokens([p_sha_ok], vocab_size=248320, tok=tok)

            # Unused tokenizer.json in the same folder MUST NOT satisfy tokenizer_sha256 when tok.vocab_file is active tiktoken.model
            unused_json = d / "tokenizer.json"
            unused_json_bytes = b'{"unused": true}'
            unused_json.write_bytes(unused_json_bytes)
            unused_sha = hashlib.sha256(unused_json_bytes).hexdigest()
            p_sha_unused = d / "sha_unused.json"
            p_sha_unused.write_text(
                json.dumps({"tokenizer_sha256": unused_sha, "token_ids": [18]}), encoding="utf-8"
            )
            tok_with_file = types.SimpleNamespace(
                vocab_size=248320,
                special_tokens=tok.special_tokens,
                token_to_id=tok.token_to_id,
                vocab_file=str(tok_file),
            )
            with self.assertRaisesRegex(YasakaniError, "SHA-256"):
                yruntime.load_qwen4_suppress_tokens(
                    [p_sha_unused], vocab_size=248320, tok=tok_with_file, tok_root=d
                )
            self.assertEqual(
                yruntime.load_qwen4_suppress_tokens(
                    [p_sha_ok], vocab_size=248320, tok=tok_with_file, tok_root=d
                ),
                (15,),
            )

            # Refuses leaving < 20 unmasked tokens
            too_many = d / "too_many.json"
            too_many.write_text(json.dumps(list(range(248301))), encoding="utf-8")
            with self.assertRaisesRegex(YasakaniError, "at least 20"):
                yruntime.load_qwen4_suppress_tokens([too_many], vocab_size=248320, tok=tok, allow_special=True)


class Qwen4SuppressRuntimeAndSamplingTests(unittest.TestCase):
    def test_sample_logits_and_array_suppressed_ids(self):
        logits = np.full(64, -10.0, dtype=np.float32)
        logits[3] = 50.0
        logits[7] = 10.0
        self.assertEqual(qrun.sample_logits(logits, temperature=0.0, suppressed_ids=[3]), 7)
        # Non-empty np.ndarray suppressed_ids must not hit array-truth-value ambiguity
        self.assertEqual(
            qrun.sample_logits(logits, temperature=0.0, suppressed_ids=np.array([3, 8], dtype=np.int32)),
            7,
        )

        rng = np.random.default_rng(42)
        for _ in range(30):
            pick = qrun.sample_logits(
                logits, temperature=0.8, top_p=0.95, top_k=20, suppressed_ids=np.array([3], dtype=np.int32), rng=rng
            )
            self.assertNotEqual(pick, 3)

        # Constrained allowed_ids avoids suppressed token when unmasked options exist
        self.assertEqual(
            qrun.sample_logits(logits, temperature=0.0, allowed_ids=[3, 7], suppressed_ids=[3]),
            7,
        )
        # If every grammar-allowed token is suppressed, raise a constraint conflict instead of bypassing suppression
        with self.assertRaisesRegex(ValueError, "constraint conflict"):
            qrun.sample_logits(logits, temperature=0.0, allowed_ids=[3], suppressed_ids=[3])
        with self.assertRaisesRegex(ValueError, "constraint conflict"):
            qrun.sample_logits(logits, temperature=0.8, allowed_ids=[3], suppressed_ids=[3], rng=rng)

        # Extreme NaN logits with suppressed tokens still avoid suppressed ID 0
        nan_logits = np.full(64, np.nan, dtype=np.float32)
        self.assertEqual(qrun.sample_logits(nan_logits, temperature=0.0, suppressed_ids=[0, 1]), 2)
        self.assertNotIn(qrun.sample_logits(nan_logits, temperature=0.8, suppressed_ids=[0, 1], rng=rng), (0, 1))

    def test_runner_pick_next_token_honors_suppressed_ids(self):
        class StubEng:
            def __init__(self, logits_vec):
                self._logits = logits_vec
                self._suppress_set = frozenset({3})

            def suppressed_ids(self):
                return (3,)

            def get_logits(self, copy=False):
                out = self._logits.copy()
                out[3] = -np.inf
                return out

        logits = np.full(64, -5.0, dtype=np.float32)
        logits[3] = 100.0
        logits[9] = 12.0
        eng = StubEng(logits)
        runner = object.__new__(qrun.Qwen4Runner)
        rng = np.random.default_rng(1)
        # Greedy fast path checks cached _suppress_set without calling suppressed_ids() when greedy_tok is unmasked
        with mock.patch.object(eng, "suppressed_ids", side_effect=AssertionError("must not copy IDs on fast path")):
            self.assertEqual(
                runner._pick_next_token(eng, 9, temperature=0.0, top_p=0.95, top_k=20, min_p=0.0, rng=rng),
                9,
            )

        # Even if greedy_tok were suppressed, _pick_next_token falls back via get_logits
        self.assertEqual(
            runner._pick_next_token(eng, 3, temperature=0.0, top_p=0.95, top_k=20, min_p=0.0, rng=rng),
            9,
        )

    def test_qwen4_engine_set_suppress_clear_none_and_read_prompt_invalidation(self):
        mock_dll = q4pkg.MockQwen4CDll(script=[3, 7, 248046])
        recorded = _add_mock_suppress(mock_dll)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            yq4 = root / "m.yq4"
            ple = root / "m.ple8"
            yq4.write_bytes(b"YQ4_STUB")
            ple.write_bytes(b"PLE8")
            lib = qnat.Qwen4NativeLib(cdll=mock_dll)
            self.assertTrue(lib.supports_suppress)
            eng = qnat.Qwen4Engine(yq4, ple, max_ctx=1024, lib=lib)
            try:
                nxt0, cached0 = eng.read_prompt([10, 20, 30])
                self.assertEqual(cached0, 0)
                self.assertEqual(eng._last_pred, nxt0)

                # Setting suppression dedupes, sorts, clears _last_pred cache, and masks get_logits()
                self.assertEqual(eng.set_suppress([10, 3, 10]), 2)
                self.assertIsNone(eng._last_pred)
                self.assertEqual(eng.suppressed_ids(), (3, 10))
                self.assertEqual(eng.suppressed_count(), 2)
                self.assertEqual(recorded[-1], [3, 10])
                lg = eng.get_logits()
                self.assertEqual(lg[3], -np.inf)
                self.assertEqual(lg[10], -np.inf)

                # Guard invalid args before C ABI call
                with self.assertRaises(qnat.Qwen4Error):
                    eng.set_suppress([-1])
                with self.assertRaises(qnat.Qwen4Error):
                    eng.set_suppress([eng.vocab_size])
                with self.assertRaisesRegex(qnat.Qwen4Error, "at least 20"):
                    eng.set_suppress(list(range(eng.vocab_size - 19)))

                # Clear with [] and with None (both return 0 and clear C ABI state)
                self.assertEqual(eng.set_suppress([]), 0)
                self.assertEqual(eng.suppressed_count(), 0)
                self.assertEqual(recorded[-1], [])
                self.assertEqual(eng.set_suppress([5]), 1)
                self.assertEqual(eng.set_suppress(None), 0)
                self.assertEqual(eng.suppressed_count(), 0)
                self.assertEqual(recorded[-1], [])
            finally:
                eng.close()

        legacy_dll = q4pkg.MockQwen4CDll(script=[7, 248046])
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            yq4 = root / "m.yq4"
            ple = root / "m.ple8"
            yq4.write_bytes(b"YQ4_STUB")
            ple.write_bytes(b"PLE8")
            lib_old = qnat.Qwen4NativeLib(cdll=legacy_dll)
            self.assertFalse(lib_old.supports_suppress)
            eng_old = qnat.Qwen4Engine(yq4, ple, max_ctx=1024, lib=lib_old)
            try:
                self.assertEqual(eng_old.set_suppress([]), 0)
                self.assertEqual(eng_old.set_suppress(None), 0)
                with self.assertRaisesRegex(qnat.Qwen4Error, "yskn_q4_set_suppress"):
                    eng_old.set_suppress([3])
            finally:
                eng_old.close()

    def test_cli_open_stack_refuses_selfcheck_bench_guards_dll_and_wires_serve(self):
        mock_dll = q4pkg.MockQwen4CDll(script=[100, 248046])
        recorded = _add_mock_suppress(mock_dll)
        mock_lib = qnat.Qwen4NativeLib(cdll=mock_dll)

        legacy_dll = q4pkg.MockQwen4CDll(script=[100, 248046])
        legacy_lib = qnat.Qwen4NativeLib(cdll=legacy_dll)

        fake_det = mock.MagicMock()
        fake_det.worst.return_value = types.SimpleNamespace(total_mib=32607, free_mib=30500)
        fake_det.gpu = None
        fake_det.gpus = []
        fake_fmt = mock.MagicMock(spec=qtok.Qwen4ChatFormatter)
        fake_tok = types.SimpleNamespace(vocab_size=248320, special_tokens={"<|im_end|>": 248046})
        fake_fmt.tok = fake_tok
        fake_fmt.prompt.return_value = ([1, 2, 3], True)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "m.yq4").write_bytes(b"YQ4_STUB")
            (root / "m.ple8").write_bytes(b"PLE8")
            (root / "yasakani.json").write_text(
                json.dumps({"architecture": "qwen4_moe", "model_id": "qwen4-test"}), encoding="utf-8"
            )
            mask_p = root / "mask.json"
            mask_p.write_text(json.dumps({"target_token_ids": [12, 34], "n_target": 2}), encoding="utf-8")

            # selfcheck and bench refuse --suppress-tokens on Qwen4 before opening model
            for cmd_name in ("selfcheck", "bench"):
                args_ref = ycli.build_parser().parse_args([cmd_name, "--model-dir", str(root)])
                args_ref.suppress_tokens = [mask_p]
                fn_ref = ycli._qwen4_command(args_ref)
                with self.assertRaisesRegex(YasakaniError, "does not support --suppress-tokens"):
                    fn_ref(args_ref)

            # Older Qwen4 DLL lacking yskn_q4_set_suppress fails BEFORE Qwen4Engine is constructed
            args_old = ycli.build_parser().parse_args(
                ["serve", "--model-dir", str(root), "--suppress-tokens", str(mask_p), "--no-warmup"]
            )
            ycli._qwen4_command(args_old)
            with (
                mock.patch("yasakani.qwen4_native.Qwen4NativeLib", return_value=legacy_lib),
                mock.patch("yasakani.qwen4_native.Qwen4Engine") as mock_eng_cls,
                mock.patch("yasakani.qwen4_tokenizer.Qwen4ChatFormatter", return_value=fake_fmt),
                mock.patch("yasakani.cli.gpus.detect", return_value=fake_det),
                mock.patch("yasakani.cli._visible_gpu", side_effect=lambda det, dev: dev),
                mock.patch("yasakani.cli._say", lambda *a: None),
            ):
                with self.assertRaisesRegex(YasakaniError, "yskn_q4_set_suppress"):
                    ycli._qwen4_open_stack(args_old, warm=False)
                mock_eng_cls.assert_not_called()

            # serve wires suppress IDs onto engine cleanly via YASAKANI_SUPPRESS_TOKENS env too
            args_env = ycli.build_parser().parse_args(
                ["serve", "--model-dir", str(root), "--max-ctx", "2048", "--no-warmup"]
            )
            ycli._qwen4_command(args_env)
            err = io.StringIO()
            with (
                mock.patch.dict(os.environ, {"YASAKANI_SUPPRESS_TOKENS": str(mask_p)}, clear=False),
                mock.patch("yasakani.qwen4_native.Qwen4NativeLib", return_value=mock_lib),
                mock.patch("yasakani.qwen4_tokenizer.Qwen4ChatFormatter", return_value=fake_fmt),
                mock.patch("yasakani.cli.gpus.detect", return_value=fake_det),
                mock.patch("yasakani.cli._visible_gpu", side_effect=lambda det, dev: dev),
                contextlib.redirect_stderr(err),
            ):
                _info, eng, _fmt, _runner, _plan = ycli._qwen4_open_stack(args_env, warm=False)
                eng.close()
            self.assertEqual(recorded, [[12, 34]])
            self.assertEqual(args_env.suppress_hash, yruntime.suppress_fingerprint((12, 34)))
            self.assertIn("suppressing 2 output token(s)", err.getvalue())


if __name__ == "__main__":
    unittest.main()
