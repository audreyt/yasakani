# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""CPU coverage for Qwen4 differential qualification and its report."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from tests.test_selfcheck_v2_all_models import _MockQwen4VerifyDll
from yasakani import qwen4_qualify as qualify
from yasakani.qwen4_native import DRAFT_DFLASH2, KV_ROTG4, Qwen4Engine, Qwen4Error, Qwen4NativeLib


TOKENS = [i % 11 for i in range(2081)]


class ToyEngine:
    vocab_size = 12
    max_ctx = 4096
    kv_mode = KV_ROTG4
    draft_mode = DRAFT_DFLASH2
    supports_verify_batch_logits = True

    def __init__(self, *, accepted=2, corrupt_commit=False):
        self.lib = mock.Mock()
        self.lib.build_info.return_value = "abi=1;arch=qwen4;cuda=13000;sm=120a"
        self.events = []
        self.accepted = accepted
        self.corrupt_commit = corrupt_commit

    def __enter__(self):
        self.events.append(("open",))
        return self

    def __exit__(self, *exc):
        self.events.append(("close",))

    def reset(self):
        self.pos = 0
        self.history = 0

    def position(self):
        return self.pos

    def suppressed_count(self):
        return 0

    def get_logits(self):
        return self.logits.copy()

    def _consume(self, token):
        self.history = (self.history * 31 + token + 1) & 0xFFFF
        self.pos += 1
        self.logits = np.arange(self.vocab_size, dtype=np.float32) / 16
        predicted = self.history % self.vocab_size
        self.logits[predicted] = 1 + self.history / 65536
        return predicted

    def prefill(self, tokens):
        self.events.append(("prefill", self.pos, self.pos + len(tokens)))
        for token in tokens:
            predicted = self._consume(token)
        return predicted

    def step(self, token, *, use_graph):
        self.events.append(("step", self.pos, use_graph))
        return self._consume(token)

    def verify_batch_logits(self, tokens, *, return_logits, return_top1_val, allow_fallback):
        self.events.append(("verify", self.pos, len(tokens), return_logits, return_top1_val, allow_fallback))
        predictions, logits = [], []
        for token in tokens:
            predictions.append(self._consume(token))
            if return_logits:
                logits.append(self.get_logits())
        return {"logits": np.stack(logits) if return_logits else None, "argmax": predictions,
                "top1_val": None, "used_fallback": False}

    def step_draft(self, frontier, *, max_draft):
        self.events.append(("draft", self.pos, max_draft))
        emitted = []
        for _ in range(self.accepted + 1):
            frontier = self._consume(frontier)
            emitted.append(frontier)
        if self.corrupt_commit:
            self.history ^= 1
        return emitted, max_draft, self.accepted, False

    def selfcheck(self, tokens, *, n_steps, max_chks):
        self.reset()
        prediction = self.prefill(tokens)
        return [prediction], [{"layer": 0, "rms": 1.0, "sum": 2.0, "head4": [1.0, 0.0, 1.0, 0.0]}]


class NumericTests(unittest.TestCase):
    def test_float32_distances_and_signed_zero(self):
        left = np.array([3, -1, 0, -0.0, 2], dtype=np.float32)
        right = left.copy()
        right[1] = np.nextafter(left[1], np.float32(-2))
        right[3] = 0
        out = qualify.compare_logits(left, right, 2)
        self.assertTrue(out["top1_agreement"])
        self.assertTrue(out["top_k_set_agreement"])
        self.assertEqual(out["top_k_overlap"], 2)
        self.assertEqual(out["max_ulp_diff"], 1)
        self.assertEqual(out["different_values"], 2)
        self.assertEqual(out["different_bits"], 2)
        self.assertEqual(out["max_rel_diff"], 2**-23)
        self.assertEqual(out["max_abs_diff"], 2**-23)
        self.assertFalse(qualify.Limits(exact=True).accepts(out))
        self.assertFalse(qualify.Limits(max_abs=0).accepts(out))
        self.assertFalse(qualify.Limits(max_rel=0).accepts(out))

    def test_ties_and_nonfinite_values(self):
        left = np.array([3, 3, 3, np.nan, -np.inf], dtype=np.float32)
        right = np.array([3, 2, 4, np.nan, -np.inf], dtype=np.float32)
        out = qualify.compare_logits(left, right, 2)
        self.assertEqual(out["reference_top_k"], [0, 1])
        self.assertEqual(out["candidate_top_k"], [2, 0])
        self.assertFalse(out["top1_agreement"])
        self.assertFalse(out["top_k_set_agreement"])
        self.assertEqual(out["top_k_overlap"], 1)
        self.assertEqual(out["reference_nonfinite"], 2)
        self.assertEqual(out["candidate_nonfinite"], 2)
        self.assertFalse(qualify.Limits().accepts(out))
        row = np.array([np.nan], dtype=np.float32)
        self.assertIsNone(qualify.compare_logits(row, row, 1)["max_ulp_diff"])
        with self.assertRaisesRegex(ValueError, "FP32"):
            qualify.compare_logits(left.astype(np.float64), right, 2)

    def test_ulp_distance_across_zero_and_relative_floor(self):
        a = np.nextafter(np.float32(0), np.float32(1))
        out = qualify.compare_logits(np.array([-a]), np.array([a]), 1)
        self.assertEqual(out["max_ulp_diff"], 2)
        self.assertEqual(out["max_rel_diff"], 2 * float(a) / 1e-6)


class QualificationTests(unittest.TestCase):
    def test_native_ctypes_detects_corruption_only_in_argmax_output(self):
        class WrongDeviceArgmax(_MockQwen4VerifyDll):
            def _reg(self, name, restype, argtypes, fn):
                if name != "yskn_q4_verify_batch_logits":
                    return super()._reg(name, restype, argtypes, fn)

                def verify(handle, tokens, n, logits, argmax, top1):
                    rc = fn(handle, tokens, n, logits, argmax, top1)
                    if not logits and not top1:
                        argmax[0] = (argmax[0] + 1) % self.vocab
                    return rc

                super()._reg(name, restype, argtypes, verify)

        lib = Qwen4NativeLib(cdll=WrongDeviceArgmax())

        def engine():
            return Qwen4Engine("weights", "ple", max_ctx=4096, lib=lib)

        results = qualify.qualify(engine, TOKENS, cases=("verify",), limits=qualify.Limits(exact=True))
        self.assertEqual([result["status"] for result in results], ["failed", "failed"])
        for result in results:
            self.assertTrue(all(row["passed"] for row in result["rows"]))
            argmax = result["argmax_only"]
            self.assertEqual([row["position"] for row in argmax["rows"] if not row["passed"]],
                             [result["prefix"] + 1, result["prefix"] + 9])
            self.assertTrue(argmax["continuation"]["passed"])

    @mock.patch.dict("os.environ", {"YSKN_Q4_CUDA_GRAPH": "1"})
    def test_suite_routes_identical_histories_and_crosses_boundaries(self):
        candidate, reference = ToyEngine(), ToyEngine()
        results = qualify.qualify(lambda: candidate, TOKENS, reference_factory=lambda: reference,
                                  limits=qualify.Limits(exact=True))
        self.assertEqual(len(results), 9)
        self.assertEqual({row["status"] for row in results}, {"passed"})
        expected = []
        for start in (508, 2044):
            expected.extend(("verify", p, 8, logits, False, False)
                            for logits in (True, False) for p in (start, start + 8))
            expected.extend(("verify", start, n, False, False, False) for n in range(1, 8))
        self.assertEqual([event for event in candidate.events if event[0] == "verify"],
                         expected)
        for result in (row for row in results if row["case"] == "verify"):
            self.assertEqual([item["committed"] for item in result["partial_commits"]], list(range(1, 8)))
            for item in result["partial_commits"]:
                self.assertEqual(item["continuation"]["position"], result["prefix"] + item["committed"] + 1)
        self.assertIn(("prefill", 2047, 2080), candidate.events)
        self.assertIn(("prefill", 2051, 2080), candidate.events)
        self.assertIn(("prefill", 0, 2080), reference.events)
        graph = [event for event in candidate.events if event[0] == "step" and event[2]]
        self.assertEqual([event[1] for event in graph], [*range(508, 525), *range(2044, 2061)])
        self.assertFalse(any(event[2] for event in reference.events if event[0] == "step"))
        for result in (row for row in results if row["case"] == "draft"):
            partial = result["rounds"][-1]
            self.assertEqual((partial["drafted"], partial["accepted"]), (7, 2))
            self.assertEqual(len(partial["candidate_emitted"]), 3)
            self.assertGreater(partial["logits"]["position"], result["wrap"])
            self.assertEqual(result["continuation"]["position"], partial["logits"]["position"] + 1)
        self.assertEqual(candidate.events[-1], ("close",))
        self.assertEqual(reference.events[-1], ("close",))

    def test_speculative_replay_detects_corrupt_continuation(self):
        results = qualify.qualify(lambda: ToyEngine(corrupt_commit=True), TOKENS, reference_factory=ToyEngine,
                                  cases=("draft",), draft_rounds=3, limits=qualify.Limits(exact=True))
        self.assertEqual([row["status"] for row in results], ["failed", "failed"])
        self.assertTrue(all(not row["continuation"]["passed"] for row in results))

    def test_full_acceptance_only_is_incomplete(self):
        results = qualify.qualify(lambda: ToyEngine(accepted=7), TOKENS, cases=("draft",), draft_rounds=1)
        self.assertEqual([row["status"] for row in results], ["skipped", "skipped"])
        self.assertTrue(all(row["partial_rounds_after_wrap"] == 0 for row in results))

    @mock.patch.dict("os.environ", {"YSKN_Q4_CUDA_GRAPH": "0"})
    def test_unsupported_cases_do_not_use_a_different_path(self):
        engine = ToyEngine()
        engine.supports_verify_batch_logits = False
        engine.draft_mode = 0
        results = qualify.qualify(lambda: engine, TOKENS, cases=("verify", "graph", "draft"))
        self.assertEqual([row["status"] for row in results], ["skipped"] * 3)
        self.assertEqual(engine.events, [("open",), ("close",)])

    def test_checksums_include_numeric_changes_and_missing_layers(self):
        reference, candidate = ToyEngine(), ToyEngine()
        base = reference.selfcheck([1], n_steps=1, max_chks=256)[1][0]
        reference.selfcheck = mock.Mock(return_value=([7], [base, {**base, "layer": 1}]))
        candidate.selfcheck = mock.Mock(return_value=([7], [{**base, "rms": float("inf")}]))
        [result] = qualify.qualify(lambda: candidate, TOKENS, reference_factory=lambda: reference,
                                  cases=("selfcheck",))
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["layers"][0]["candidate_nonfinite"], 1)
        self.assertIsNone(result["layers"][1]["candidate"])
        json.dumps(result, allow_nan=False)

    def test_suppression_prevents_device_argmax_coverage(self):
        engine = ToyEngine()
        engine.suppressed_count = lambda: 1
        [result] = qualify.qualify(lambda: engine, TOKENS, cases=("verify",))
        self.assertEqual(result["status"], "skipped")
        self.assertIn("suppression", result["reason"])
        self.assertEqual(engine.events, [("open",), ("close",)])

    def test_context_and_tokens_are_validated(self):
        with self.assertRaisesRegex(ValueError, "2081"):
            qualify.qualify(ToyEngine, TOKENS[:-1], cases=("prefill",))
        with self.assertRaisesRegex(ValueError, "nonnegative integer IDs"):
            qualify.qualify(ToyEngine, [True], cases=("prefill",))
        engine = ToyEngine()
        engine.max_ctx = 2059  # One slot short of the second native verify batch.
        with self.assertRaisesRegex(Qwen4Error, "2061"):
            qualify.qualify(lambda: engine, TOKENS, cases=("verify",))

    def test_native_ctypes_batch_compares_every_row(self):
        dll = _MockQwen4VerifyDll(m8_logit_delta=0.25)
        lib = Qwen4NativeLib(cdll=dll)

        def engine():
            return Qwen4Engine("weights", "ple", max_ctx=4096, lib=lib)

        results = qualify.qualify(engine, TOKENS, cases=("verify",), limits=qualify.Limits(max_abs=0.125))
        self.assertEqual(dll.verify_batch_calls, 22)
        for result in results:
            self.assertEqual(result["status"], "failed")
            self.assertEqual([row["max_abs_diff"] for row in result["rows"]], [0.25] * 16 + [0.0])
            self.assertTrue(all(row["top1_agreement"] for row in result["rows"]))
            self.assertEqual(result["argmax_only"]["status"], "passed")

    def test_partial_verify_detects_corrupt_continuation(self):
        class BadPartialCommit(ToyEngine):
            def verify_batch_logits(self, tokens, **kwargs):
                batch = super().verify_batch_logits(tokens, **kwargs)
                if len(tokens) == 4:
                    self.history ^= 1
                return batch

        results = qualify.qualify(BadPartialCommit, TOKENS, reference_factory=ToyEngine, cases=("verify",))
        for result in results:
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["argmax_only"]["status"], "passed")
            [failed] = [item for item in result["partial_commits"] if item["status"] == "failed"]
            self.assertEqual(failed["committed"], 4)
            self.assertTrue(all(row["passed"] for row in failed["rows"]))
            self.assertFalse(failed["continuation"]["passed"])

    def test_cli_writes_parseable_report_and_reports_incomplete_coverage(self):
        engine = ToyEngine()
        engine.supports_verify_batch_logits = False
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            token_file, output, lib = path / "ids.json", path / "report.json", path / "qwen4.so"
            token_file.write_text(json.dumps(TOKENS), encoding="utf-8")
            lib.touch()
            stdout = io.StringIO()
            with mock.patch.object(qualify, "Qwen4Engine", return_value=engine), contextlib.redirect_stdout(stdout):
                status = qualify.main(["--weights", "weights", "--ple", "ple", "--library", str(lib), "--tokens",
                                       str(token_file), "--case", "verify", "--case", "prefill", "--output", str(output)])
            report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(status, 3)
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["cases"][0]["case"], "verify")
        self.assertIn("prefill with chunk ends 500, 1000, 1500, 2000, 2047, 2080 passed", stdout.getvalue())
        self.assertIn("Qwen4 qualification incomplete", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
