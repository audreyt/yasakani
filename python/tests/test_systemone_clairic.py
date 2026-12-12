# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Offline unit & HTTP integration tests for native System One, Clairic, verbatim grammar, and state snapshots."""
from __future__ import annotations

import base64
import ctypes as C
import http.client
import json
import tempfile
import threading
import unittest
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest.mock import Mock

import numpy as np

from yasakani import clairic, grammar, qwen4_native as qn, server, systemone
from yasakani.qwen4_runner import Qwen4PreparedImage, Qwen4Runner


# ---- Deterministic tiny tokenizer + mock engine for offline tests ---------------------------------------------------
class _MiniTok:
    def __init__(self, extra_tokens: Sequence[str] = ()):
        base = [
            "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>",
            "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O",
            "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
            "{", "}", "[", "]", ":", ",", '"', "\\", " ", "\n", ".", "-",
            "true", "false", "null", "u", "n", "t",
            "Alice", "Bob", "$100", "INV-7", "2026-11-02", "2300",
            "amount", "due", "owner", "items", "name", "missing",
            "value", "guess", "p_null", "confidence", "median", "p10", "p90", "p_below", "p_above",
            "兩", "千", "三", "百", "元",
        ]
        # Add printable ASCII single chars so any JSON / substring can be tokenized
        for code in range(0x20, 0x7F):
            ch = chr(code)
            if ch not in base:
                base.append(ch)
        for t in extra_tokens:
            if t not in base:
                base.append(t)
        self.id_to_text = list(base)
        self.text_to_id = {s: i for i, s in enumerate(self.id_to_text)}
        self.vocab_size = len(self.id_to_text)
        self.all_special_ids_set = frozenset({0, 1, 2, 3, 4})

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> List[int]:
        if text in self.text_to_id and (allow_special or self.text_to_id[text] not in self.all_special_ids_set):
            return [self.text_to_id[text]]
        out: List[int] = []
        i = 0
        while i < len(text):
            matched = False
            for length in range(min(12, len(text) - i), 0, -1):
                sub = text[i : i + length]
                tid = self.text_to_id.get(sub)
                if tid is not None and (allow_special or tid not in self.all_special_ids_set):
                    out.append(tid)
                    i += length
                    matched = True
                    break
            if not matched:
                # Encode arbitrary Unicode code point into deterministic char-hashed ASCII token id
                ch = text[i]
                tid = self.text_to_id.get(ch)
                if tid is None:
                    tid = self.vocab_size
                    self.id_to_text.append(ch)
                    self.text_to_id[ch] = tid
                    self.vocab_size += 1
                out.append(tid)
                i += 1
        return out

    def decode(self, token_ids: Sequence[int] | int, **kwargs: Any) -> str:
        if isinstance(token_ids, int):
            return self.id_to_text[token_ids] if 0 <= token_ids < len(self.id_to_text) else ""
        return "".join(self.id_to_text[int(i)] for i in token_ids if 0 <= int(i) < len(self.id_to_text))

    def decode_batch(self, seqs: Sequence[Sequence[int]], **kwargs: Any) -> List[str]:
        return [self.decode(s) for s in seqs]


class _MiniEncoder:
    def __init__(self, tok: _MiniTok):
        self.tok = tok

    def encode(self, messages: Sequence[dict], **kwargs: Any) -> List[SimpleNamespace]:
        segs: List[SimpleNamespace] = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            segs.append(SimpleNamespace(text=f"<|im_start|>{role}\n", allow_special=True, tag="role"))
            if isinstance(content, list):
                for p in content:
                    if isinstance(p, dict) and p.get("type") == "image":
                        segs.append(SimpleNamespace(text="[IMG]", allow_special=True, tag="user/image", image_idx=p.get("_q4_img_idx")))
                    elif isinstance(p, dict) and p.get("type") == "text":
                        segs.append(SimpleNamespace(text=str(p.get("text", "")), allow_special=False, tag="user/text"))
            else:
                segs.append(SimpleNamespace(text=str(content), allow_special=False, tag="text"))
            segs.append(SimpleNamespace(text="<|im_end|>\n", allow_special=True, tag="end"))
        if kwargs.get("add_generation_prompt"):
            segs.append(SimpleNamespace(text="<|im_start|>assistant\n<think></think>", allow_special=True, tag="gen"))
        return segs

    def to_tokens(self, segs: Sequence[SimpleNamespace]) -> List[int]:
        out: List[int] = []
        for s in segs:
            if s.text:
                out.extend(self.tok.tokenize_segment(s.text, allow_special=s.allow_special))
        return out


class _MockSnapEngine:
    """In-memory engine tracking exact prefix/snapshot/restore calls and deterministic prompt-scored logits."""

    supports_state_snapshot = True

    def __init__(self, tok: _MiniTok, scorer_fn):
        self.tok = tok
        self.scorer_fn = scorer_fn
        self.max_ctx = 8192
        self._fed_ids: List[int] = []
        self._suppress_ids: Tuple[int, ...] = ()
        self.save_calls = 0
        self.restore_calls = 0
        self.prefill_calls: List[int] = []
        self._next_snap_id = 1
        self._snaps: Dict[int, List[int]] = {}
        self._last_logits = np.zeros(tok.vocab_size, dtype=np.float32)

    def suppressed_ids(self) -> Tuple[int, ...]:
        return self._suppress_ids

    def reset(self) -> None:
        self._fed_ids.clear()

    def read_prompt(self, ids: Sequence[int] | np.ndarray) -> Tuple[int, int]:
        arr = [int(x) for x in np.asarray(ids).ravel().tolist()]
        if arr == self._fed_ids:
            self._update_logits()
            return int(np.argmax(self._last_logits)), len(arr)
        lcp = 0
        for a, b in zip(self._fed_ids, arr):
            if a != b:
                break
            lcp += 1
        if lcp == len(self._fed_ids) and lcp > 0:
            self.prefill(arr[lcp:])
            return int(np.argmax(self._last_logits)), lcp
        self._fed_ids = list(arr)
        self.prefill_calls.append(len(arr))
        self._update_logits()
        return int(np.argmax(self._last_logits)), 0

    def prefill(self, ids: Sequence[int] | np.ndarray) -> int:
        arr = [int(x) for x in np.asarray(ids).ravel().tolist()]
        self._fed_ids.extend(arr)
        self.prefill_calls.append(len(arr))
        self._update_logits()
        return int(np.argmax(self._last_logits))

    def save_state(self):
        self.save_calls += 1
        sid = self._next_snap_id
        self._next_snap_id += 1
        self._snaps[sid] = list(self._fed_ids)
        parent = self

        class _Snap:
            def __init__(self):
                self.sid = sid
                self.pos = len(parent._fed_ids)
                self.closed = False

            def close(self):
                self.closed = True
                parent._snaps.pop(self.sid, None)

        return _Snap()

    def restore_state(self, snap: Any) -> None:
        self.restore_calls += 1
        if snap.sid not in self._snaps:
            raise RuntimeError("snapshot closed")
        self._fed_ids = list(self._snaps[snap.sid])
        self._update_logits()

    def _update_logits(self) -> None:
        prompt_text = self.tok.decode(self._fed_ids)
        logits = np.full(self.tok.vocab_size, -5.0, dtype=np.float32)
        scores = self.scorer_fn(prompt_text)
        for sym, val in scores.items():
            tid = self.tok.text_to_id.get(sym)
            if tid is not None:
                logits[tid] = float(val)
        self._last_logits = logits

    def get_logits(self, *, copy: bool = True) -> np.ndarray:
        return self._last_logits.copy() if copy else self._last_logits


class _MockRunner:
    def __init__(self, tok: _MiniTok, scorer_fn, json_fn=None, *, vision: Any = None):
        self.tok = tok
        self.fmt = SimpleNamespace(encoder=_MiniEncoder(tok))
        self.engine = _MockSnapEngine(tok, scorer_fn)
        self.vision = vision
        self._json_fn = json_fn

    def _prefill_prompt(self, eng: Any, prompt: np.ndarray, mm_images: Sequence[Any], usage: Any):
        return eng.read_prompt(prompt)

    def prepare_checked(self, params: Any):
        return (np.asarray([1, 2, 3], dtype=np.int32), False)

    def run(self, params: Any, emit, prepared=None, eng=None, cancel_cb=None):
        out_obj = self._json_fn(params)
        payload = json.dumps(out_obj, ensure_ascii=False)
        # Verify the returned JSON strictly conforms to the compiled SchemaGrammar!
        rf = params.response_format
        if rf is not None:
            gram = grammar.response_format_grammar(rf)
            if not gram.accepts(payload):
                raise AssertionError(f"Mock output violated grammar: {payload}")
        emit("content", payload)
        return SimpleNamespace(prompt_tokens=64, completion_tokens=len(payload) // 2)


class TestVerbatimGrammar(unittest.TestCase):
    def test_verbatim_substring_and_null(self):
        state = "💧 Invoice INV-7 due 2026-11-02 for Alice"
        schema = {
            "type": "object",
            "properties": {
                "inv": {"anyOf": [{"type": "string", "x-verbatim-in": state}, {"type": "null"}]},
                "missing": {"anyOf": [{"type": "string", "x-verbatim-in": state}, {"type": "null"}]},
            },
            "required": ["inv", "missing"],
            "additionalProperties": False,
        }
        g = grammar.SchemaGrammar(schema)
        self.assertTrue(g.accepts('{"inv":"INV-7","missing":null}'))
        self.assertTrue(g.accepts('{"inv":"Alice","missing":null}'))
        self.assertFalse(g.accepts('{"inv":"Bob","missing":null}'))
        self.assertFalse(g.accepts('{"inv":"","missing":null}'))

        # TokenMaskCache fast path must allow verbatim continuation tokens and closing quote
        tok = _MiniTok()
        cache = grammar.TokenMaskCache(tok, vocab_size=tok.vocab_size, special_ids=tok.all_special_ids_set)
        st = g.advance(g.initial_state(), '{"inv":"Ali')
        self.assertIsNotNone(st)
        allowed = cache.allowed_token_ids(g, st)
        allowed_txts = {cache.token_text(int(t)) for t in allowed}
        self.assertIn("c", allowed_txts)
        self.assertIn('"', allowed_txts)
        self.assertNotIn("z", allowed_txts)


class TestChineseNumbers(unittest.TestCase):
    def test_chinese_and_formatted_numbers(self):
        self.assertEqual(clairic._normalize_number("兩千三百", {"type": "number"}), 2300)
        self.assertEqual(clairic._normalize_number("兩千三百元", {"type": "number"}), 2300)
        self.assertEqual(clairic._normalize_number("兩千三", {"type": "number"}), 2300)
        self.assertEqual(clairic._normalize_number("一萬五千", {"type": "number"}), 15000)
        self.assertEqual(clairic._normalize_number("2.5萬", {"type": "number"}), 25000)
        self.assertEqual(clairic._normalize_number("三點一四", {"type": "number"}), 3.14)
        self.assertEqual(clairic._normalize_number("$1,250.50", {"type": "number"}), 1250.5)
        self.assertEqual(clairic._normalize_number("NT$990", {"type": "number"}), 990)


class TestSystemOneAndClairic(unittest.TestCase):
    def test_serve_clef_requires_backbone_before_starting_server(self):
        from yasakani import cli

        with tempfile.TemporaryDirectory() as folder:
            args = cli.build_parser().parse_args(["serve-clef", "--checkpoint", folder])
            with self.assertRaisesRegex(cli.YasakaniError, "model.safetensors.index.json"):
                args.func(args)

    def _make_scorer(self):
        def scorer(prompt: str) -> Dict[str, float]:
            # Extract JSON payload after "Task:\n" (empty during shared-prefix-only prefill!)
            idx = prompt.rfind("Task:\n")
            if idx < 0:
                return {}
            task_str = prompt[idx + len("Task:\n") :]
            end_idx = task_str.find("\nReply with ONLY")
            if end_idx < 0:
                return {}
            task = json.loads(task_str[:end_idx])
            if "candidate_option" in task:
                # Independent mode: score purely by candidate option label
                lbl = task["candidate_option"]["label"]
                table = {"alpha": (3.2, 0.4), "beta": (1.1, 1.5), "gamma": (-0.5, 2.0)}
                a, b = table.get(lbl, (0.0, 0.0))
                return {"A": a, "B": b}
            crit = str(task.get("criterion", ""))
            opts = task["options"]
            out: Dict[str, float] = {}
            for pos_i, opt in enumerate(opts):
                sym = opt["slot"]
                lbl = opt["label"]
                desc = str(opt.get("description", ""))
                # Intentional slight positional bias so reverse debias produces nonzero order_delta
                bias = 0.2 if pos_i == 0 else 0.0
                if "pnull_missing" in crit or "'missing'" in crit:
                    out[sym] = (-2.5 if lbl == "true" else 2.5) + bias
                elif "Which highlighted occurrence" in crit and "Bob's amount" in crit:
                    out[sym] = (4.0 if "Bob paid >>>$100<<<" in desc else -1.0) + bias
                elif "Estimate the numeric range" in crit:
                    out[sym] = (3.5 if lbl == "b5" else (1.5 if lbl in ("b4", "b6") else -1.5)) + bias
                elif lbl == "true":
                    out[sym] = 3.0 + bias
                elif lbl == "false":
                    out[sym] = -2.0 + bias
                elif lbl == "alpha":
                    out[sym] = 3.0 + bias
                elif lbl == "2":
                    out[sym] = 2.5 + bias
                else:
                    out[sym] = 0.2 + bias
            return out

        return scorer

    def test_systemone_debias_and_prefix_snapshot(self):
        tok = _MiniTok()
        runner = _MockRunner(tok, self._make_scorer())
        res = systemone.run_systemone(
            runner,
            {
                "state": "Long shared context about Alice and Bob.",
                "debias": "reverse",
                "questions": {
                    "q_noul": {"type": "noul", "instructions": "Is Alice mentioned?"},
                    "q_choice": {
                        "type": "choice",
                        "instructions": "Pick best",
                        "criteria": {"alpha": "First", "beta": "Second", "gamma": "Third"},
                    },
                    "q_score": {
                        "type": "score",
                        "instructions": "Rate quality",
                        "criteria": ["poor", "ok", "great"],
                    },
                },
            },
            model_id="qwen4-35b-a3b-yskn",
        )
        self.assertEqual(res["usage"]["output_tokens"], 0)
        self.assertGreater(res["answers"]["q_noul"]["noul"], 0.9)
        self.assertIn("order_delta", res["answers"]["q_noul"])
        self.assertEqual(res["answers"]["q_choice"]["choice"], "alpha")
        self.assertGreater(res["answers"]["q_choice"]["order_delta"], 0.0)
        self.assertIn("legend", res["answers"]["q_score"])
        self.assertGreater(res["answers"]["q_score"]["order_delta"], 0.0)
        # Saved state ONCE and restored before each of 6 branches + 1 final park restore = 7 restores!
        self.assertEqual(runner.engine.save_calls, 1)
        self.assertEqual(runner.engine.restore_calls, 7)

    def test_systemone_image_scoring_uses_qwen4_adapter(self):
        tok = _MiniTok()
        image_url = "data:image/png;base64,iVBORw0KGgo="
        image = Qwen4PreparedImage(np.zeros((1, 32, 32, 3), dtype=np.uint8), (1, 2, 2), 1, "test-image")
        embeds = np.zeros((1, 1), dtype=np.uint16)
        vision = SimpleNamespace(prepare_images=Mock(return_value=[image]), encode_with_cache=Mock(return_value=embeds))
        engine = _MockSnapEngine(tok, self._make_scorer())
        engine.supports_state_snapshot = False
        engine.supports_vision = True
        engine.read_prompt_multimodal = Mock(side_effect=lambda ids, embeds, **kwargs: engine.read_prompt(ids))
        runner = Qwen4Runner(engine, SimpleNamespace(tok=tok, encoder=_MiniEncoder(tok)), vision=vision)

        res = systemone.run_systemone(
            runner,
            {
                "state": "Look at the image.",
                "images": [image_url],
                "debias": "none",
                "questions": {"visible": {"type": "noul", "instructions": "Is an object visible?"}},
            },
            model_id="qwen4-35b-a3b-yskn",
        )

        vision.prepare_images.assert_called_once_with([image_url])
        vision.encode_with_cache.assert_called_once_with(engine, image)
        engine.read_prompt_multimodal.assert_called_once()
        (prompt_ids, visual_embeds), kwargs = engine.read_prompt_multimodal.call_args
        self.assertIn(systemone.IMAGE_PAD_ID, prompt_ids)
        self.assertIs(visual_embeds, embeds)
        self.assertEqual(kwargs["image_grids_thw"], [image.grid_thw])
        self.assertGreater(res["answers"]["visible"]["noul"], 0.9)
        self.assertEqual(res["usage"], {"input_tokens": len(prompt_ids), "output_tokens": 0})

    def test_systemone_independent_bitwise_invariance(self):
        tok = _MiniTok()
        runner = _MockRunner(tok, self._make_scorer())
        req1 = {
            "state": "Context for permutation invariance.",
            "debias": "independent",
            "questions": {
                "pick": {
                    "type": "choice",
                    "instructions": "Pick one",
                    "criteria": {"alpha": "Desc A", "beta": "Desc B", "gamma": "Desc C"},
                }
            },
        }
        req2 = {
            "state": "Context for permutation invariance.",
            "debias": "independent",
            "questions": {
                "pick": {
                    "type": "choice",
                    "instructions": "Pick one",
                    "criteria": {"gamma": "Desc C", "alpha": "Desc A", "beta": "Desc B"},
                }
            },
        }
        r1 = systemone.run_systemone(runner, req1, model_id="qwen4-35b-a3b-yskn")
        r2 = systemone.run_systemone(runner, req2, model_id="qwen4-35b-a3b-yskn")
        self.assertEqual(r1["answers"]["pick"]["order_delta"], 0.0)
        self.assertEqual(r2["answers"]["pick"]["order_delta"], 0.0)
        for k in ("alpha", "beta", "gamma"):
            dp = abs(r1["answers"]["pick"]["probabilities"][k] - r2["answers"]["pick"]["probabilities"][k])
            self.assertEqual(dp, 0.0)
        self.assertEqual(r1["answers"]["pick"]["confidence"], r2["answers"]["pick"]["confidence"])

    def test_clairic_spans_disambiguation_absent_estimate_and_images(self):
        tok = _MiniTok()
        state = "💧 Alice paid $100 and Bob paid $100 on 2026-11-02 for 兩千三百元."

        def fake_json(params: Any) -> Dict[str, Any]:
            return {
                "bob_amt": "$100",
                "due": "2026-11-02",
                "zh_num": 2300,
                "missing": "Alice",
                "names": ["Alice", "Bob"],
            }

        runner = _MockRunner(tok, self._make_scorer(), json_fn=fake_json)
        res = clairic.run_clairic(
            runner,
            {
                "model": "clairic",
                "state": state,
                "reference_date": "2026-11-01",
                "options": {"return_state_text": True, "include_quantiles": True},
                "fields": {
                    "bob_amt": {"type": "text", "description": "Bob's amount"},
                    "due": {"type": "date", "instructions": "Payment date"},
                    "zh_num": {"type": "number", "instructions": "Chinese amount in TWD", "unit": "TWD"},
                    "missing": {"type": "text", "instructions": "Discount code"},
                    "names": {"type": "list", "items": "text", "instructions": "People"},
                    "est": {"type": "estimate", "min": 0, "max": 120, "instructions": "Estimate score"},
                },
            },
            model_id="qwen4-35b-a3b-yskn",
        )
        ans = res["answers"]
        # Exact Unicode code-point offset after leading emoji 💧, picking Bob's $100 (second occurrence)!
        sp = ans["bob_amt"]["span"]
        self.assertEqual(state[sp[0] : sp[1]], "$100")
        self.assertGreater(sp[0], state.index("Bob"))
        self.assertEqual(ans["due"]["value"], "2026-11-02")
        self.assertEqual(ans["zh_num"]["value"], 2300)
        self.assertEqual(ans["zh_num"]["unit"], "TWD")
        # Absent field gated to null with guess preserved!
        self.assertIsNone(ans["missing"]["value"])
        self.assertGreater(ans["missing"]["p_null"], 0.5)
        self.assertEqual(ans["missing"]["guess"], "Alice")
        # List spans match Unicode code points!
        self.assertEqual(ans["names"]["value"], ["Alice", "Bob"])
        for val, lsp in zip(ans["names"]["value"], ans["names"]["spans"]):
            self.assertEqual(state[lsp[0] : lsp[1]], val)
        # Estimate quantiles
        self.assertLess(ans["est"]["p10"], ans["est"]["median"])
        self.assertLess(ans["est"]["median"], ans["est"]["p90"])
        self.assertEqual(len(ans["est"]["quantiles"]), 99)
        self.assertEqual(res["state_text"], state)

        # Images with vision=None -> 400
        png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")
        with self.assertRaises(systemone.SystemOneAPIError) as cm:
            clairic.run_clairic(
                runner,
                {
                    "state": "",
                    "images": [f"data:image/png;base64,{png_b64}"],
                    "fields": {"due": {"type": "date"}},
                },
                model_id="qwen4-35b-a3b-yskn",
            )
        self.assertEqual(cm.exception.status, 400)

        # Images with vision enabled -> 200 (present field + absent field)
        def fake_mm_json(params: Any) -> Dict[str, Any]:
            return {
                "due": {"present": True, "value": "2026-11-02", "present_probability": 0.98, "guess": "2026-11-02"},
                "phone": {"present": False, "value": None, "present_probability": 0.02, "guess": None},
            }

        mm_runner = _MockRunner(tok, self._make_scorer(), json_fn=fake_mm_json, vision=object())
        mm_res = clairic.run_clairic(
            mm_runner,
            {
                "state": "",
                "images": [f"data:image/png;base64,{png_b64}"],
                "fields": {
                    "due": {"type": "date"},
                    "phone": {"type": "text", "description": "Phone number"},
                },
            },
            model_id="qwen4-35b-a3b-yskn",
        )
        self.assertEqual(mm_res["answers"]["due"]["value"], "2026-11-02")
        self.assertLess(mm_res["answers"]["due"]["p_null"], 0.1)
        self.assertIsNone(mm_res["answers"]["phone"]["value"])
        self.assertGreater(mm_res["answers"]["phone"]["p_null"], 0.9)

    def test_clef_resets_native_state_after_failure(self):
        engine = object.__new__(qn.Qwen4Engine)
        engine._lock = threading.RLock()
        engine.max_ctx = 32
        engine._handle = 1
        engine._need_open = Mock()
        engine._fed_ids = [9]
        resets = []

        def fail(*args):
            self.assertEqual(engine.fed_ids, ())
            engine._fed_ids.append(42)
            raise RuntimeError("prefill failed")

        engine._f = {"yskn_q4_reset": lambda handle: resets.append(handle) or 0,
                     "yskn_q4_clef_features": fail}
        with self.assertRaisesRegex(RuntimeError, "prefill failed"):
            engine.clef_features([1, 2], [2])
        self.assertEqual(engine.fed_ids, ())
        self.assertEqual(resets, [1, 1])
        engine._handle = None

    def test_http_routes_and_error_codes(self):
        tok = _MiniTok()
        runner = _MockRunner(tok, self._make_scorer(), json_fn=lambda p: {"due": "2026-11-02"})
        cfg = server.ServerConfig(host="127.0.0.1", port=0, model_id="qwen4-35b-a3b-yskn")
        st = server.ApiState(cfg)
        st.version = "0.7.1"
        st.runner = runner
        srv = server.bind(st)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            def req(method: str, path: str, payload: Any = None):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                body = json.dumps(payload).encode("utf-8") if payload is not None else None
                headers = {"Host": f"127.0.0.1:{port}"}
                if body is not None:
                    headers["Content-Type"] = "application/json"
                conn.request(method, path, body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                hdrs = dict(resp.getheaders())
                conn.close()
                return resp.status, json.loads(raw.decode("utf-8")), hdrs

            code, data, _ = req("GET", "/health")
            self.assertEqual(code, 200)
            self.assertEqual(data["version"], "0.7.1")

            # Unknown model -> 404 model_not_found
            code, data, hdrs = req(
                "POST",
                "/v1/systemone",
                {
                    "model": "no-such-model",
                    "state": "ok",
                    "questions": {"q": {"type": "noul", "instructions": "yes?"}},
                },
            )
            self.assertEqual(code, 404)
            self.assertEqual(data["error"]["code"], "model_not_found")
            self.assertIn("x-typesafe-request-id", {k.lower() for k in hdrs})

            # Score with dict criteria -> 422 {"detail": [...]}
            code, data, _ = req(
                "POST",
                "/v1/systemone",
                {
                    "state": "ok",
                    "questions": {"q": {"type": "score", "instructions": "rate", "criteria": {"0": "bad", "1": "good"}}},
                },
            )
            self.assertEqual(code, 422)
            self.assertIn("detail", data)

            cfg.clef_adapter = Mock()
            cfg.clef_adapter.score.return_value = ({"q": [0.25, 0.75], "ok": [0.9, 0.1]}, 123)
            record = {"state": {"invoice": 1}, "questions": {
                "q": {"type": "choice", "instructions": "pick", "criteria": {"z": "last", "a": "first"}},
                "ok": {"type": "noul", "instructions": "valid?"},
            }}
            code, data, _ = req("POST", "/v1/systemone", record)
            self.assertEqual(code, 200)
            self.assertEqual(data["answers"]["q"]["choice"], "a")
            self.assertEqual(data["answers"]["ok"]["noul"], 0.9)
            adapter_answers = data["answers"]
            self.assertEqual(data["usage"], {"input_tokens": 123, "output_tokens": 0})
            for override, status in (({"questions": {}}, 422), ({"debias": "reverse"}, 400),
                                     ({"videos": ["unsupported"]}, 400)):
                code, _, _ = req("POST", "/v1/systemone", {**record, **override})
                self.assertEqual(code, status)
            cfg.clef_adapter.score.assert_called_once()

            # Valid /v1/extract still uses the original scorer.
            code, data, _ = req(
                "POST",
                "/v1/extract",
                {
                    "model": "clairic",
                    "state": "Invoice INV-7 due 2026-11-02.",
                    "fields": {"due": {"type": "date"}},
                },
            )
            self.assertEqual(code, 200)
            self.assertEqual(data["answers"]["due"]["value"], "2026-11-02")
            cfg.clef_adapter.score.assert_called_once()

            # The standalone checkpoint is a decision model, not a chat engine.
            cfg.decisions_only = True
            for endpoint in ("chat/completions", "messages", "responses", "clairic", "extract"):
                code, _, _ = req("POST", f"/v1/{endpoint}", record)
                self.assertEqual(code, 404, endpoint)
            code, result, _ = req("POST", "/v1/systemone", record)
            self.assertEqual(code, 200)
            self.assertEqual(result["answers"], adapter_answers)
        finally:
            srv.shutdown()
            srv.server_close()


class TestV071StateAndGuards(unittest.TestCase):
    def test_v071_host_buffer_state_save_restore_reuse(self):
        tok = _MiniTok()

        class _Buf:
            def __init__(self, cap: int):
                self.cap = cap
                self.freed = False
                self.saved_ids: List[int] = []

            def free(self):
                self.freed = True

        class _V2StateEngine(_MockSnapEngine):
            supports_state_snapshot = False
            supports_state = True

            def __init__(self):
                super().__init__(tok, lambda txt: {"A": 2.0, "B": 0.5})
                self.last_buf = None
                self.restore_calls_v2: List[Tuple[int, int, Optional[int]]] = []

            def state_bytes(self) -> int:
                return 64_536_576

            def host_buffer(self, nbytes: int) -> _Buf:
                self.last_buf = _Buf(nbytes)
                return self.last_buf

            def save_state(self, buf: _Buf) -> int:
                self.save_calls += 1
                buf.saved_ids = list(self._fed_ids)
                return self.state_bytes()

            def restore_state(self, buf: _Buf, n: int, tokens: Sequence[int], last_pred: Optional[int]) -> None:
                self.restore_calls += 1
                self.restore_calls_v2.append((n, len(tokens), last_pred))
                self._fed_ids = list(buf.saved_ids)
                self._update_logits()

        runner = _MockRunner(tok, lambda txt: {"A": 2.0, "B": 0.5})
        eng = _V2StateEngine()
        runner.engine = eng
        res = systemone.run_systemone(
            runner,
            {
                "model": "qwen4-35b-a3b-yskn",
                "state": "Prefix policy dossier text for snapshot reuse.",
                "debias": "independent",
                "questions": {
                    "q1": {
                        "type": "choice",
                        "instructions": "Pick one.",
                        "criteria": {"alpha": "First.", "beta": "Second."},
                    }
                },
            },
            model_id="qwen4-35b-a3b-yskn",
        )
        self.assertEqual(res["usage"]["output_tokens"], 0)
        self.assertEqual(eng.save_calls, 1)
        # 2 branches + 1 finally restore leaves engine parked on shared prefix
        self.assertEqual(eng.restore_calls, 3)
        self.assertIsNotNone(eng.last_buf)
        self.assertTrue(eng.last_buf.freed)

    def test_501_guards_non_qwen4_and_parallel(self):
        tok = _MiniTok()
        bare_runner = SimpleNamespace(tok=tok, engine=SimpleNamespace(max_ctx=4096))
        with self.assertRaises(systemone.SystemOneAPIError) as cm:
            systemone.run_systemone(
                bare_runner,
                {"state": "ok", "questions": {"q": {"type": "noul", "instructions": "ok?"}}},
                model_id="gemma4",
            )
        self.assertEqual(cm.exception.status, 501)
        self.assertEqual(cm.exception.code, "unsupported_engine")

        cfg = server.ServerConfig(host="127.0.0.1", port=0, model_id="qwen4-35b-a3b-yskn")
        st = server.ApiState(cfg)
        st.runner = _MockRunner(tok, lambda txt: {"true": 1.0, "false": 0.0})
        st.sched = object()
        srv = server.bind(st)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            body = json.dumps({"state": "ok", "questions": {"q": {"type": "noul", "instructions": "yes?"}}}).encode()
            conn.request("POST", "/v1/systemone", body=body, headers={"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"})
            resp = conn.getresponse()
            data = json.loads(resp.read().decode("utf-8"))
            conn.close()
            self.assertEqual(resp.status, 501)
            self.assertEqual(data["error"]["code"], "parallel_not_supported")
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
