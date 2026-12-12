# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Comprehensive CPU-only regression test suite for YASAKANI v0.7.3.

Covers:
  - Part A.1: Qwen4 assistant turn round-trip BPE symmetry (text + "\\n\\n<tool_call>",
    "</think>\\n<tool_call>", exact "<think>\\n...\\n</think>" framing) and 16-entry
    thread-safe LRU committed-turn token side-table (100% verbatim LCP hit when
    OpenCode omits reasoning_content and reformats JSON tool arguments).
  - Part A.2: Non-self-wiping Qwen4Engine.truncate when yskn_q4_truncate is unsupported
    or absent, and clean prefix slice when yskn_q4_truncate succeeds.
  - Part A.3 & P-12: ConvCache.save capacity safety (skipped_full preserves covered prefix),
    ConvCache.restore MRU promotion, Qwen4Engine._read_prompt_cached argmax fallback when
    last_pred is None, --parallel 1 --conv-cache-mib wiring, and Smart Auto ConvCache.
  - Part A.4: Deferred Anthropic /v1/messages SSE message_start reporting true
    cache_read_input_tokens / input_tokens (including 0-chunk finish), plus S6_CONSTRAINED
    cached_tokens recording.
  - Part B: Generalization bugfixes P-1 through P-17.
  - Part C: v0.7.3 version parity across yasakani, quickstart, and harness.
"""
from __future__ import annotations

import base64
import ctypes as C
import hashlib
import http.client
import importlib.util
import io
import json
import os
import sys
import tempfile
import threading
import types
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest import mock

import numpy as np

PKG_PYTHON = Path(__file__).resolve().parent.parent
REPO_ROOT = PKG_PYTHON.parent
if str(PKG_PYTHON) not in sys.path:
    sys.path.insert(0, str(PKG_PYTHON))

import yasakani
from yasakani import anthropic, api_common, chat, cli, cli_common, conv_cache
from yasakani import inkling2_cli, qwen4_cli, qwen4_gpu_plan, qwen4_native as qnat
from yasakani import qwen4_runner as qrun, qwen4_tokenizer as qtok
from yasakani import resource_plan as rplan, responses, sched, server, textio, vision
from yasakani.core.dialect import PreparedTurn
from yasakani.families.gemma4 import Gemma4Dialect
from yasakani.families.inkling2 import Inkling2Dialect
from yasakani.families.qwen4 import Qwen4Dialect

from tests.test_qwen4_conv_cache import StateMockDll
from tests.test_qwen4_pkg import MockQwen4CDll


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _build_synthetic_qwen4_tokenizer(tmp_dir: Path) -> qtok.Qwen4Tokenizer:
    """Create a real tiktoken-backed Qwen4Tokenizer in-memory with merged BPE tokens (including '.\\n\\n')."""
    vocab_lines: List[str] = []
    seen: set[bytes] = set()
    rank = 0

    def add_tok(b: bytes) -> None:
        nonlocal rank
        if b in seen:
            return
        seen.add(b)
        vocab_lines.append(f"{base64.b64encode(b).decode('ascii')} {rank}")
        rank += 1

    for i in range(256):
        add_tok(bytes([i]))
    for piece in (
        b"\n\n",
        b".\n",
        b".\n\n",
        b":\n\n",
        b"!\n\n",
        b"Let",
        b" me",
        b" check",
        b" read",
        b" file",
        b"ST",
        b"OP",
        b"<function=",
        b"<parameter=",
        b"</parameter>\n",
        b"</function>\n",
        b">\n",
        b'{"',
        b'": ',
        b'", "',
    ):
        add_tok(piece)

    vocab_path = tmp_dir / "tiktoken.model"
    vocab_path.write_text("\n".join(vocab_lines) + "\n", encoding="utf-8")

    special_names = list(qtok.DEFAULT_ADDED_TOKENS.values())
    added = {rank + idx: tok_str for idx, tok_str in enumerate(special_names)}
    with mock.patch.object(qtok, "VOCAB_SIZE", rank + qtok.NUM_RESERVED_SPECIAL_TOKENS):
        return qtok.Qwen4Tokenizer(vocab_path, added_tokens_decoder=added)


class _ScriptedQwen4Engine:
    """Deterministic CPU engine double supporting _fed_ids prefix LCP, truncate, multimodal prefill, and logits."""

    def __init__(
        self,
        turns: List[List[int]],
        *,
        vocab_size: int = 1024,
        max_ctx: int = 32768,
        can_truncate: bool = True,
    ):
        self.turns = list(turns)
        self.turn_idx = 0
        self.vocab_size = int(vocab_size)
        self.padded_vocab_size = int(vocab_size)
        self.max_ctx = max_ctx
        self.can_truncate = can_truncate
        self.supports_draft = False
        self.supports_spec_sampling = False
        self.supports_vision = True
        self.supports_state = False
        self.vision_loaded = True
        self._fed_ids: List[int] = []
        self._cur_script: List[int] = []
        self._pos_in_script = 0
        self._current_pred = 0
        self.last_lcp = 0
        self.truncate_calls: List[int] = []
        self.reset_calls = 0
        self.prefill_visuals: List[Any] = []

    @property
    def pos(self) -> int:
        return len(self._fed_ids)

    @property
    def fed_ids(self) -> Tuple[int, ...]:
        return tuple(self._fed_ids)

    def position(self) -> int:
        return len(self._fed_ids)

    def reset(self) -> None:
        self.reset_calls += 1
        self._fed_ids.clear()

    def truncate(self, target_pos: int) -> bool:
        self.truncate_calls.append(int(target_pos))
        if not self.can_truncate:
            return False
        t = int(target_pos)
        if 0 <= t <= len(self._fed_ids):
            del self._fed_ids[t:]
            return True
        return False

    def set_sampling(self, **kwargs: Any) -> None:
        pass

    def _begin_script(self) -> int:
        self._cur_script = list(self.turns[min(self.turn_idx, len(self.turns) - 1)])
        self.turn_idx += 1
        self._pos_in_script = 1
        self._current_pred = int(self._cur_script[0])
        return self._current_pred

    def read_prompt(self, token_ids: Sequence[int]) -> Tuple[int, int]:
        ids = [int(x) for x in token_ids]
        lcp = 0
        lim = min(len(self._fed_ids), len(ids))
        while lcp < lim and self._fed_ids[lcp] == ids[lcp]:
            lcp += 1
        self.last_lcp = lcp
        self._fed_ids = list(ids)
        return self._begin_script(), lcp

    def read_prompt_multimodal(
        self,
        token_ids: Sequence[int],
        vis_embeds: Any,
        *,
        image_grids_thw: Any = None,
        mm_sig: Any = None,
    ) -> Tuple[int, int]:
        self.prefill_visuals.append((vis_embeds, image_grids_thw, mm_sig))
        return self.read_prompt(token_ids)

    def prefill_multimodal(
        self,
        token_ids: Sequence[int],
        pos_3d: Any,
        images: Sequence[Any],
        **kwargs: Any,
    ) -> Tuple[int, int]:
        self.prefill_visuals.append((pos_3d, list(images)))
        return self.read_prompt(token_ids)

    def read_prompt_mrope(self, token_ids: Sequence[int], pos_3d: Any, images: Sequence[Any]) -> Tuple[int, int]:
        self.prefill_visuals.append((pos_3d, list(images)))
        return self.read_prompt(token_ids)

    def step(self, token_id: int) -> int:
        self._fed_ids.append(int(token_id))
        if self._pos_in_script < len(self._cur_script):
            nxt = int(self._cur_script[self._pos_in_script])
            self._pos_in_script += 1
        else:
            nxt = int(self._cur_script[-1])
        self._current_pred = nxt
        return nxt

    def step_draft(
        self,
        anchor_token: int,
        *,
        max_draft: int = 8,
        stop_ids: Optional[Sequence[int]] = None,
    ) -> Tuple[List[int], int, int, bool]:
        self._fed_ids.append(int(anchor_token))
        rem = self._cur_script[self._pos_in_script:]
        burst = [int(x) for x in rem[: max(1, int(max_draft))]]
        self._pos_in_script += len(burst)
        if len(burst) > 1:
            self._fed_ids.extend(burst[:-1])
        self._current_pred = burst[-1] if burst else int(anchor_token)
        stop_set = set(int(x) for x in (stop_ids or ()))
        stopped = any(t in stop_set for t in burst)
        return burst, max(0, len(burst) - 1), max(0, len(burst) - 1), stopped

    def get_logits(self, *, copy: bool = True) -> np.ndarray:
        arr = np.full(self.vocab_size, -20.0, dtype=np.float32)
        if 0 <= self._current_pred < self.vocab_size:
            arr[self._current_pred] = 20.0
        return arr.copy() if copy else arr


class _FakeSSEHandler:
    """Minimal HTTP handler double capturing SSE headers and written bytes for AnthropicResponder."""

    def __init__(self) -> None:
        self.wfile = io.BytesIO()
        self.sse_started = False

    def _start_sse(self) -> None:
        self.sse_started = True


class PartAOpenCodeCacheHitTests(unittest.TestCase):
    """Part A (1-4): OpenCode ~20% -> 98%+ cache-hit root-cause fixes."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._td = tempfile.TemporaryDirectory(prefix="yskn_v073_tok_")
        cls.tok = _build_synthetic_qwen4_tokenizer(Path(cls._td.name))
        cls.fmt = qtok.Qwen4ChatFormatter(cls.tok)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def _encode_raw_gen(self, pieces: Sequence[Tuple[str, bool]]) -> List[int]:
        ids: List[int] = []
        for text, special in pieces:
            ids.extend(self.tok.tokenize_segment(text, allow_special=special))
        return ids

    def test_a1_assistant_round_trip_bpe_symmetry_2b1_2b2_2b3(self) -> None:
        merged_dot_nn = self.tok.tokenize_segment("Let me check.\n\n", allow_special=False)
        split_dot_nn = (
            self.tok.tokenize_segment("Let me check.", allow_special=False)
            + self.tok.tokenize_segment("\n\n", allow_special=False)
        )
        self.assertNotEqual(merged_dot_nn, split_dot_nn, "BPE must merge '.\\n\\n' differently from '.' + '\\n\\n'")

        read_tools = [
            {
                "type": "function",
                "function": {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}},
            }
        ]

        # Bug 2-B-1: Non-empty text + tool_call round-trips with exact BPE token identity
        gen_cont_2b1 = self._encode_raw_gen([
            ("\nCheck file first.\n", False),
            ("</think>", True),
            ("\nLet me check.\n\n", False),
            ("<tool_call>", True),
            ("\n<function=read>\n<parameter=path>\nmain.py\n</parameter>\n</function>\n", False),
            ("</tool_call>", True),
        ])
        stream = qtok.Qwen4OutputStream(self.tok, in_reasoning=True, tools=read_tools)
        events = stream.feed(gen_cont_2b1, final=True)
        content_2b1 = "".join(v for k, v in events if k == "content")
        reasoning_2b1 = "".join(v for k, v in events if k == "reasoning")
        tcs_2b1 = [v for k, v in events if k == "tool_call"]
        self.assertEqual(content_2b1, "\nLet me check.")
        self.assertEqual(reasoning_2b1, "\nCheck file first.\n")
        self.assertEqual(len(tcs_2b1), 1)

        # Also verify strip_leading_answer_newlines=True strips both leading '\n' and trailing '\n\n' before <tool_call>
        stream_stripped = qtok.Qwen4OutputStream(self.tok, in_reasoning=True, tools=read_tools, strip_leading_answer_newlines=True)
        ev_stripped = stream_stripped.feed(gen_cont_2b1, final=True)
        self.assertEqual("".join(v for k, v in ev_stripped if k == "content"), "Let me check.")

        full_gen_2b1 = self._encode_raw_gen([("<think>", True)]) + gen_cont_2b1
        parsed = qtok.parse_assistant_response_ids(full_gen_2b1, self.tok, tools=read_tools)
        self.assertEqual(parsed["content"].lstrip("\n"), "Let me check.")
        self.assertEqual(parsed["reasoning_content"].strip("\n"), "Check file first.")

        # Re-render historical assistant turn (after last user msg so thinking is preserved)
        msgs = [
            {"role": "user", "content": "Read main.py"},
            {
                "role": "assistant",
                "content": content_2b1,
                "reasoning_content": reasoning_2b1,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": tcs_2b1[0]["name"], "arguments": json.dumps(tcs_2b1[0]["arguments"])},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"},
        ]
        user_prefix = self.fmt.encoder.to_tokens(self.fmt.encoder.encode([msgs[0]], tools=read_tools, add_generation_prompt=True))
        full_turn2 = self.fmt.encoder.to_tokens(self.fmt.encoder.encode(msgs, tools=read_tools, add_generation_prompt=True))
        expected_after_user = gen_cont_2b1 + self._encode_raw_gen([("<|im_end|>", True), ("\n", False)])
        self.assertEqual(
            full_turn2[: len(user_prefix) + len(expected_after_user)],
            user_prefix + expected_after_user,
        )

        # Bug 2-B-2: Empty content + thinking + tool_call preserves exact "\n" between </think> and <tool_call>
        gen_cont_2b2 = self._encode_raw_gen([
            ("\nDirect tool.\n", False),
            ("</think>", True),
            ("\n", False),
            ("<tool_call>", True),
            ("\n<function=read>\n<parameter=path>\na.py\n</parameter>\n</function>\n", False),
            ("</tool_call>", True),
        ])
        stream2 = qtok.Qwen4OutputStream(self.tok, in_reasoning=True, tools=read_tools)
        ev2 = stream2.feed(gen_cont_2b2, final=True)
        self.assertEqual("".join(v for k, v in ev2 if k == "content"), "")
        msgs2 = [
            {"role": "user", "content": "Read a.py"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "".join(v for k, v in ev2 if k == "reasoning"),
                "tool_calls": [
                    {"id": "call_2", "type": "function", "function": {"name": "read", "arguments": '{"path": "a.py"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_2", "content": "ok"},
        ]
        full2 = self.fmt.encoder.to_tokens(self.fmt.encoder.encode(msgs2, tools=read_tools, add_generation_prompt=True))
        u2 = self.fmt.encoder.to_tokens(self.fmt.encoder.encode([msgs2[0]], tools=read_tools, add_generation_prompt=True))
        exp2 = gen_cont_2b2 + self._encode_raw_gen([("<|im_end|>", True), ("\n", False)])
        self.assertEqual(full2[: len(u2) + len(exp2)], u2 + exp2)

        # Bug 2-B-3: Exact <think>\n...\n</think> framing and leading newline preservation in content
        msgs3 = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "\nHello!", "reasoning_content": "\nLine1\n"},
        ]
        rendered3 = self.tok.decode(
            self.fmt.encoder.to_tokens(self.fmt.encoder.encode(msgs3, add_generation_prompt=False, preserve_thinking=True))
        )
        self.assertIn("<think>\nLine1\n</think>\nHello!", rendered3)

    def test_a1_opencode_committed_turn_cache_reuses_exact_tokens(self) -> None:
        # The side-table is opt-in (YASAKANI_Q4_COMMITTED_TURNS=1).
        env = mock.patch.dict(os.environ, {"YASAKANI_Q4_COMMITTED_TURNS": "1"})
        env.start()
        self.addCleanup(env.stop)
        tok = _build_synthetic_qwen4_tokenizer(Path(self._td.name))
        fmt = qtok.Qwen4ChatFormatter(tok)
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "todowrite",
                    "parameters": {"type": "object", "properties": {"todos": {"type": "array"}}},
                },
            }
        ]
        gen_turn1 = (
            tok.tokenize_segment("Plan step 1.\n", allow_special=False)
            + tok.tokenize_segment("</think>", allow_special=True)
            + tok.tokenize_segment("\nUpdating todos.\n\n", allow_special=False)
            + tok.tokenize_segment("<tool_call>", allow_special=True)
            + tok.tokenize_segment(
                '\n<function=todowrite>\n<parameter=todos>\n[ { "id": 1, "done": false } ]\n</parameter>\n</function>\n',
                allow_special=False,
            )
            + tok.tokenize_segment("</tool_call>", allow_special=True)
            + tok.tokenize_segment("<|im_end|>", allow_special=True)
        )
        gen_turn2 = (
            tok.tokenize_segment("All done.\n", allow_special=False)
            + tok.tokenize_segment("</think>", allow_special=True)
            + tok.tokenize_segment("\nDone!", allow_special=False)
            + tok.tokenize_segment("<|im_end|>", allow_special=True)
        )
        eng = _ScriptedQwen4Engine([gen_turn1, gen_turn2], vocab_size=tok.vocab_size)
        runner = qrun.Qwen4Runner(eng, fmt, draft_policy="off")

        t1_events: List[Tuple[str, Any]] = []
        p1 = chat.ChatParams(
            messages=[{"role": "user", "content": "Track todo 1"}],
            tools=tools,
            max_tokens=128,
            temperature=0.0,
            template_kwargs={"enable_thinking": True},
        )
        u1 = runner.run(p1, lambda k, v: t1_events.append((k, v)))
        self.assertEqual(u1.finish, "tool_calls")
        fed_after_turn1 = list(eng._fed_ids)
        self.assertGreater(len(fed_after_turn1), 20)

        # Simulate OpenCode (@ai-sdk/openai-compatible) Turn 2:
        # 1) reasoning_content is DROPPED completely!
        # 2) arguments JSON was parsed and re-dumped compactly ('{"todos":[{"done":false,"id":1}]}')!
        p2 = chat.ChatParams(
            messages=[
                {"role": "user", "content": "Track todo 1"},
                {
                    "role": "assistant",
                    "content": "Updating todos.",
                    # NO reasoning_content!
                    "tool_calls": [
                        {
                            "id": "call_opencode_1",
                            "type": "function",
                            "function": {
                                "name": "todowrite",
                                "arguments": '{"todos":[{"done":false,"id":1}]}',
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_opencode_1", "content": "saved"},
            ],
            tools=tools,
            max_tokens=64,
            temperature=0.0,
            template_kwargs={"enable_thinking": True},
        )
        empty_reasoning = list(p2.messages)
        empty_reasoning[1] = {**empty_reasoning[1], "reasoning_content": ""}
        self.assertEqual(
            runner.prepare(replace(p2, messages=empty_reasoning))[0].tolist(),
            runner.prepare(p2)[0].tolist(),
        )
        u2 = runner.run(p2, lambda k, v: None)
        self.assertEqual(u2.finish, "stop")
        # 100% VERBATIM cache hit across the entire Turn 1 prompt + generated assistant turn!
        self.assertEqual(eng.last_lcp, len(fed_after_turn1))
        self.assertEqual(u2.cached_tokens, len(fed_after_turn1))

        # Turn 3 with a new user message:
        # - With default preserve_thinking=True, ids_with_think keeps full Turn 1 thinking + raw tool JSON!
        # - With preserve_thinking=False, thinking is stripped on older turns while ids_without_think
        #   still preserves exact raw '[ { "id": 1, "done": false } ]' tool call tokens!
        p3_msgs = list(p2.messages) + [
            {"role": "assistant", "content": "Done!"},
            {"role": "user", "content": "Now summarize"},
        ]
        encoded_t3_keep = tok.decode(
            fmt.encoder.to_tokens(fmt.encoder.encode(p3_msgs, tools=tools, add_generation_prompt=True, preserve_thinking=True))
        )
        self.assertIn("Plan step 1.", encoded_t3_keep)
        self.assertIn('[ { "id": 1, "done": false } ]', encoded_t3_keep)
        self.assertIn("All done.", encoded_t3_keep)

        t3_strip_ids = fmt.encoder.render_tokens(
            p3_msgs, tools=tools, add_generation_prompt=True, preserve_thinking=False,
        )
        encoded_t3_strip = tok.decode(t3_strip_ids)
        self.assertNotIn("Plan step 1.", encoded_t3_strip)
        self.assertIn('[ { "id": 1, "done": false } ]', encoded_t3_strip)
        self.assertNotIn("All done.", encoded_t3_strip)  # Turn 2 now has different parent tokens.

        p3 = chat.ChatParams(messages=p3_msgs, tools=tools)
        eng._fed_ids = t3_strip_ids.copy()
        self.assertEqual(runner.prepare(p3)[0].tolist(), t3_strip_ids)

        # A coincidentally matching assistant span in a different live prompt cannot pick a variant.
        eng._fed_ids[0] = fmt.eos_ids[0]
        self.assertEqual(tok.decode(runner.prepare(p3)[0]), encoded_t3_keep)

        # A request to strip old reasoning takes precedence over a live match with reasoning.
        eng._fed_ids = fmt.encoder.render_tokens(p3_msgs, tools=tools, add_generation_prompt=True)
        p3.template_kwargs = {"preserve_thinking": False}
        self.assertEqual(runner.prepare(p3)[0].tolist(), t3_strip_ids)

    @mock.patch.dict(os.environ, {"YASAKANI_Q4_COMMITTED_TURNS": "1"})
    def test_a1_identical_visible_tool_turns_keep_distinct_parents(self) -> None:
        cache = self.tok.committed_turn_cache
        self.addCleanup(cache.clear)
        tools = [{"type": "function", "function": {"name": "read"}}]
        assistant = {
            "role": "assistant",
            "content": "Reading.",
            "tool_calls": [{
                "id": "call_replayed",
                "type": "function",
                "function": {"name": "read", "arguments": '{"path":"notes.txt"}'},
            }],
        }
        tool = {"role": "tool", "tool_call_id": "call_replayed", "content": "ok"}
        parents = [{"role": "user", "content": f"Question {letter}"} for letter in "ABC"]
        reasons = ["Reason for A.\n", "Reason for B.\n"]
        scripts = [self._encode_raw_gen([
            (reason, False),
            (qtok.THINK_C, True),
            ("Reading.\n\n", False),
            (qtok.TOOL_CALL_O, True),
            ("\n<function=read>\n<parameter=path>\nnotes.txt\n</parameter>\n</function>\n", False),
            (qtok.TOOL_CALL_C, True),
            (qtok.IM_END, True),
        ]) for reason in reasons]
        eng = _ScriptedQwen4Engine(scripts, vocab_size=self.tok.vocab_size)
        runner = qrun.Qwen4Runner(eng, self.fmt, draft_policy="off")
        replays = [chat.ChatParams(messages=[parent, assistant, tool], tools=tools) for parent in parents]
        uncached = [runner.prepare(params)[0].tolist() for params in replays]
        fed_by_parent = []

        for i, parent in enumerate(parents[:2]):
            usage = runner.run(chat.ChatParams(messages=[parent], tools=tools, temperature=0.0), lambda *_: None)
            self.assertEqual(usage.finish, "tool_calls")
            fed_by_parent.append(eng.fed_ids)
            self.assertEqual(runner.prepare(replays[i + 1])[0].tolist(), uncached[i + 1])

        self.assertEqual(len(fed_by_parent[0]), len(fed_by_parent[1]))
        self.assertEqual(len(cache), 2)
        for params, fed in zip(replays, fed_by_parent):
            with self.subTest(parent=params.messages[0]["content"]):
                self.assertEqual(tuple(runner.prepare(params)[0][:len(fed)]), fed)

    @mock.patch.dict(os.environ, {"YASAKANI_Q4_COMMITTED_TURNS": "1"})
    def test_a1_conflicting_spans_for_one_parent_use_supplied_message(self) -> None:
        cache = self.tok.committed_turn_cache
        self.addCleanup(cache.clear)
        dialect = Qwen4Dialect(self.fmt)
        user = {"role": "user", "content": "Same question"}
        prep = dialect.prepare_turn(chat.ChatParams(messages=[user]))
        assistant = {"role": "assistant", "content": "Same answer", "reasoning_content": "First thought"}
        replay = chat.ChatParams(messages=[user, assistant, {"role": "user", "content": "Next"}])
        uncached = dialect.prepare_turn(replay).prompt_ids.tolist()
        first = self._encode_raw_gen([
            ("First thought", False), (qtok.THINK_C, True), (" Same answer", False), (qtok.IM_END, True),
        ])
        second = self._encode_raw_gen([
            ("Other thought", False), (qtok.THINK_C, True), (" Same answer", False), (qtok.IM_END, True),
        ])
        for gen in (first, first):
            dialect.record_committed_turn(prep=prep, gen_ids=gen, content="Same answer", tool_calls=[])
            self.assertNotEqual(dialect.prepare_turn(replay).prompt_ids.tolist(), uncached)

        for gen in (second, first):
            dialect.record_committed_turn(prep=prep, gen_ids=gen, content="Same answer", tool_calls=[])
            self.assertEqual(dialect.prepare_turn(replay).prompt_ids.tolist(), uncached)
        assistant.pop("reasoning_content")
        self.assertNotIn("thought", self.tok.decode(dialect.prepare_turn(replay).prompt_ids))

    @mock.patch.dict(os.environ, {"YASAKANI_Q4_COMMITTED_TURNS": "1"})
    def test_a1_committed_turn_requires_a_text_generation_prefix(self) -> None:
        cache = self.tok.committed_turn_cache
        self.addCleanup(cache.clear)
        dialect = Qwen4Dialect(self.fmt)
        user = {"role": "user", "content": "Hello"}
        thinking_off = {"enable_thinking": False}
        prep = dialect.prepare_turn(chat.ChatParams(messages=[user], template_kwargs=thinking_off))
        gen = self._encode_raw_gen([(" Hello back", False), (qtok.IM_END, True)])
        for invalid_prep in (replace(prep, prompt_ids=prep.prompt_ids[:-1]), replace(prep, visual=object())):
            dialect.record_committed_turn(prep=invalid_prep, gen_ids=gen, content="Hello back", tool_calls=[])
            self.assertEqual(len(cache), 0)

        dialect.record_committed_turn(prep=prep, gen_ids=gen, content="Hello back", tool_calls=[])
        replay = chat.ChatParams(
            messages=[user, {"role": "assistant", "content": "Hello back"}, {"role": "user", "content": "Next"}],
            template_kwargs=thinking_off,
        )
        expected = prep.prompt_ids.tolist() + gen
        self.assertEqual(dialect.prepare_turn(replay).prompt_ids[:len(expected)].tolist(), expected)

    def test_a1_committed_turn_cache_evicts_least_recently_used_key(self) -> None:
        cache = qtok.Qwen4CommittedTurnCache(16)
        digest = hashlib.sha256().digest()
        for i in range(16):
            ids = (i,)
            self.assertTrue(cache.record(f"msg-{i}", None, parent_ids=(), ids_with_think=ids, ids_without_think=ids))
        self.assertIsNotNone(cache.lookup("msg-0", None, parent_digest=digest))
        self.assertTrue(cache.record("msg-16", None, parent_ids=(), ids_with_think=(16,), ids_without_think=(16,)))
        self.assertEqual(len(cache), 16)
        self.assertIsNotNone(cache.lookup("msg-0", None, parent_digest=digest))
        self.assertIsNone(cache.lookup("msg-1", None, parent_digest=digest))

    def test_a2_qwen4_engine_truncate_never_self_wipes_on_unsupported(self) -> None:
        # 1) Older DLL without yskn_q4_truncate -> truncate() returns False and keeps _fed_ids intact!
        dll_no_trunc = MockQwen4CDll()
        delattr(dll_no_trunc, "yskn_q4_truncate")
        lib_no_trunc = qnat.Qwen4NativeLib(cdll=dll_no_trunc)
        with qnat.Qwen4Engine("m.yskn", "p.ple8", max_ctx=4096, lib=lib_no_trunc) as eng:
            eng.read_prompt([10, 20, 30, 40, 50])
            self.assertEqual(eng.fed_ids, (10, 20, 30, 40, 50))
            resets_before = dll_no_trunc.stats["reset"]
            self.assertFalse(eng.truncate(3))
            self.assertEqual(dll_no_trunc.stats["reset"], resets_before)
            self.assertEqual(eng.fed_ids, (10, 20, 30, 40, 50))

        # 2) DLL with yskn_q4_truncate returning STATUS_ERR_UNSUPPORTED -> returns False without reset!
        dll_unsup = MockQwen4CDll()
        cb_unsup = C.CFUNCTYPE(C.c_int32, C.c_void_p, C.c_int32)(lambda h, p: qnat.STATUS_ERR_UNSUPPORTED)
        setattr(cb_unsup, "_mock_fixed_sig", True)
        dll_unsup._refs.append(cb_unsup)
        dll_unsup.yskn_q4_truncate = cb_unsup
        lib_unsup = qnat.Qwen4NativeLib(cdll=dll_unsup)
        with qnat.Qwen4Engine("m.yskn", "p.ple8", max_ctx=4096, lib=lib_unsup) as eng2:
            eng2.read_prompt([11, 22, 33, 44])
            r0 = dll_unsup.stats["reset"]
            self.assertFalse(eng2.truncate(2))
            self.assertEqual(dll_unsup.stats["reset"], r0)
            self.assertEqual(eng2.fed_ids, (11, 22, 33, 44))

        # 3) DLL with working yskn_q4_truncate -> slices _fed_ids cleanly and returns True!
        dll_ok = MockQwen4CDll()
        lib_ok = qnat.Qwen4NativeLib(cdll=dll_ok)
        with qnat.Qwen4Engine("m.yskn", "p.ple8", max_ctx=4096, lib=lib_ok) as eng3:
            eng3.read_prompt([100, 200, 300, 400])
            self.assertTrue(eng3.truncate(2))
            self.assertEqual(eng3.fed_ids, (100, 200))

    def test_a3_p12_conv_cache_capacity_mru_argmax_and_smart_auto_serve(self) -> None:
        dll = StateMockDll()
        lib = qnat.Qwen4NativeLib(cdll=dll)
        with qnat.Qwen4Engine("m.yskn", "p.ple8", max_ctx=4096, lib=lib) as eng:
            eng.read_prompt(list(range(10, 20)))
            small_n = eng.state_bytes()
            eng.reset()
            eng.read_prompt(list(range(10, 60)))
            large_n = eng.state_bytes()
            self.assertGreater(large_n, small_n + 8)
            eng.reset()

            # Budget fits small_n (10 tokens) but NOT large_n (50 tokens)
            cc = conv_cache.ConvCache(small_n + 8, grain=small_n + 8, min_tokens=1)
            p_small, _ = eng.read_prompt(list(range(10, 20)))
            self.assertTrue(cc.save(eng, list(range(10, 20)), p_small))
            self.assertEqual(cc.status()["saved"], 1)

            # Saving a 50-token extension exceeds budget -> must return False (skipped_full)
            # AND preserve the valid 10-token prefix checkpoint!
            p_large, _ = eng.read_prompt(list(range(10, 60)))
            self.assertFalse(cc.save(eng, list(range(10, 60)), p_large))
            self.assertEqual(cc.stats["skipped_full"], 1)
            self.assertEqual(cc.status()["saved"], 1)
            m = cc.find(list(range(10, 25)))
            self.assertIsNotNone(m)
            assert m is not None
            self.assertEqual(len(m.tokens), 10)
            cc.close()

            # MRU promotion on restore() + _read_prompt_cached argmax when last_pred is None
            cc2 = conv_cache.ConvCache(small_n * 2, grain=small_n, min_tokens=1)
            eng.attach_conv_cache(cc2)
            conv_a = [101 + i for i in range(10)]
            conv_b = [201 + i for i in range(10)]
            conv_c = [301 + i for i in range(10)]

            pred_a, _ = eng.read_prompt(conv_a)
            cc2.save(eng, conv_a, None)  # Force last_pred=None to test argmax fallback!
            eng.read_prompt(conv_b)
            cc2.save(eng, conv_b, 777)

            # Exact-length hit on conv_a with last_pred=None promotes conv_a to MRU and computes argmax without reset!
            resets_before = dll.stats["reset"]
            prefills_before = dll.stats["prefill"]
            got_a, cached_a = eng.read_prompt(conv_a)
            self.assertEqual(got_a, pred_a)
            self.assertEqual(cached_a, len(conv_a))
            self.assertEqual(dll.stats["reset"], resets_before)
            self.assertEqual(dll.stats["prefill"], prefills_before)

            # Saving conv_c must evict conv_b (LRU), keeping conv_a (MRU)!
            eng.read_prompt(conv_c)
            self.assertTrue(cc2.save(eng, conv_c, 888))
            self.assertIsNotNone(cc2.find(conv_a))
            self.assertIsNone(cc2.find(conv_b))
            eng.attach_conv_cache(None)
            cc2.close()

        # CLI --conv-cache-mib accepted across all 4 families & Smart Auto ConvCache rules
        for fam in cli_common.ALL_FAMILIES:
            p = cli.build_parser()
            a_zero = p.parse_args(["serve", "--model-dir", "m", "--conv-cache-mib", "0"])
            self.assertEqual(cli._resolve_serve_conv_cache_mib(a_zero)[0], 0)
            a_unset = p.parse_args(["serve", "--model-dir", "m"])
            self.assertEqual(cli._conv_cache_mib(a_unset), 0)
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("YASAKANI_CONV_CACHE_MIB", None)
                hi_ram = types.SimpleNamespace(total_mib=32768, available_mib=24 * 1024)
                lo_ram = types.SimpleNamespace(total_mib=16384, available_mib=8 * 1024)
                with mock.patch.object(rplan, "detect_host_ram_os", return_value=hi_ram):
                    self.assertEqual(cli._resolve_serve_conv_cache_mib(a_unset), (1024, False))
                with mock.patch.object(rplan, "detect_host_ram_os", return_value=lo_ram):
                    self.assertEqual(cli._resolve_serve_conv_cache_mib(a_unset)[0], 0)
            with mock.patch.dict(os.environ, {"YASAKANI_CONV_CACHE_MIB": "512"}):
                self.assertEqual(cli._resolve_serve_conv_cache_mib(a_unset)[0], 512)
            _ = fam

    def test_a4_anthropic_deferred_message_start_and_s6_constrained_cached_tokens(self) -> None:
        # 1) AnthropicStreamResponder defers SSE message_start until on_prefill / first chunk / 0-chunk finish
        h1 = _FakeSSEHandler()
        resp = anthropic.AnthropicStreamResponder(
            h1,
            stream=True,
            msg_id="msg_test1",
            model="qwen4-35b-a3b",
        )
        self.assertTrue(resp.defer_message_start)
        self.assertEqual(h1.wfile.getvalue(), b"")
        resp.on_prefill(120, 95)
        raw1 = h1.wfile.getvalue().decode("utf-8")
        self.assertIn("event: message_start", raw1)
        first_data = json.loads(raw1.split("data: ", 1)[1].split("\n\n", 1)[0])
        self.assertEqual(first_data["message"]["usage"]["cache_read_input_tokens"], 95)
        self.assertEqual(first_data["message"]["usage"]["input_tokens"], 25)
        resp.on_event("content", "Hello")
        resp.finish(chat.Usage(prompt_tokens=120, completion_tokens=2, cached_tokens=95, finish="stop"))

        # 0-chunk finish() still emits message_start before message_delta / message_stop
        h_empty = _FakeSSEHandler()
        resp_empty = anthropic.AnthropicStreamResponder(
            h_empty,
            stream=True,
            msg_id="msg_empty",
            model="qwen4-35b-a3b",
        )
        self.assertEqual(h_empty.wfile.getvalue(), b"")
        resp_empty.finish(chat.Usage(prompt_tokens=50, completion_tokens=0, cached_tokens=40, finish="stop"))
        joined = h_empty.wfile.getvalue().decode("utf-8")
        self.assertLess(joined.index("event: message_start"), joined.index("event: message_delta"))
        start_json = json.loads(joined.split("data: ", 1)[1].split("\n\n", 1)[0])
        self.assertEqual(start_json["message"]["usage"]["cache_read_input_tokens"], 40)
        self.assertEqual(start_json["message"]["usage"]["input_tokens"], 10)

        # 2) S6_CONSTRAINED direct entry via Qwen4Runner records cached_tokens and fires emit.on_prefill
        json_script = (
            self.tok.tokenize_segment('{"ok": true}', allow_special=False)
            + self.tok.tokenize_segment("<|im_end|>", allow_special=True)
        )
        eng = _ScriptedQwen4Engine([json_script, json_script], vocab_size=self.tok.vocab_size)
        runner = qrun.Qwen4Runner(eng, self.fmt, draft_policy="off")
        p_warm = chat.ChatParams(
            messages=[{"role": "user", "content": "Return JSON"}],
            response_format={"type": "json_object"},
            max_tokens=32,
            temperature=0.0,
            template_kwargs={"enable_thinking": False},
        )
        runner.run(p_warm, lambda k, v: None)
        p_next = chat.ChatParams(
            messages=[
                {"role": "user", "content": "Return JSON"},
                {"role": "assistant", "content": '{"ok": true}'},
                {"role": "user", "content": "Again"},
            ],
            response_format={"type": "json_object"},
            max_tokens=32,
            temperature=0.0,
            template_kwargs={"enable_thinking": False},
        )
        prefill_seen: List[Tuple[int, int]] = []

        def _emit(kind: str, val: Any) -> None:
            pass

        _emit.on_prefill = lambda pt, ct: prefill_seen.append((pt, ct))  # type: ignore[attr-defined]
        u_next = runner.run(p_next, _emit)
        self.assertGreater(u_next.cached_tokens, 10)
        self.assertEqual(len(prefill_seen), 1)
        self.assertEqual(prefill_seen[0][1], u_next.cached_tokens)


class PartBRuntimeGeneralizationBugfixTests(unittest.TestCase):
    """Part B: Remaining Python generalization bugfixes P-1 through P-17 + Part C version check."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._td = tempfile.TemporaryDirectory(prefix="yskn_v073_partb_")
        cls.tok = _build_synthetic_qwen4_tokenizer(Path(cls._td.name))
        cls.fmt = qtok.Qwen4ChatFormatter(cls.tok)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def test_p1_vision_passed_into_prefill_logits_for_constrained_and_tool_fallback(self) -> None:
        json_script = (
            self.tok.tokenize_segment('{"seen": true}', allow_special=False)
            + self.tok.tokenize_segment("<|im_end|>", allow_special=True)
        )
        no_tool_script = (
            self.tok.tokenize_segment("No tool.", allow_special=False)
            + self.tok.tokenize_segment("<|im_end|>", allow_special=True)
        )
        forced_tool_script = (
            self.tok.tokenize_segment("<tool_call>", allow_special=True)
            + self.tok.tokenize_segment("\n<function=ping>\n</function>\n", allow_special=False)
            + self.tok.tokenize_segment("</tool_call>", allow_special=True)
            + self.tok.tokenize_segment("<|im_end|>", allow_special=True)
        )
        eng = _ScriptedQwen4Engine(
            [json_script, no_tool_script, forced_tool_script],
            vocab_size=self.tok.vocab_size,
        )
        fake_img = types.SimpleNamespace(
            digest="img_sha_0",
            grid_thw=(1, 2, 2),
            n_tokens=1,
            embeds=np.zeros((1, 8), dtype=np.uint16),
        )
        stub_vision = types.SimpleNamespace(
            auto_unload=False,
            prepare_images=lambda srcs: [fake_img for _ in srcs],
            encode_with_cache=lambda e, img: np.zeros((1, 8), dtype=np.uint16),
        )
        runner = qrun.Qwen4Runner(eng, self.fmt, draft_policy="off", vision=stub_vision)

        img_msg = {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe image"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ],
        }

        # 1) S6_CONSTRAINED with Vision payload -> prefill_logits receives visual and calls read_prompt_multimodal!
        p_json = chat.ChatParams(
            messages=[img_msg],
            response_format={"type": "json_object"},
            max_tokens=32,
            temperature=0.0,
            template_kwargs={"enable_thinking": False},
        )
        runner.run(p_json, lambda k, v: None)
        self.assertEqual(len(eng.prefill_visuals), 1)
        self.assertEqual(eng.prefill_visuals[0][1], [(1, 2, 2)])

        # 2) S7_TOOL_FALLBACK with Vision payload -> prefill_logits in S7 also preserves visual!
        p_req = chat.ChatParams(
            messages=[img_msg],
            tools=[{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}],
            tool_choice="required",
            max_tokens=32,
            temperature=0.0,
            template_kwargs={"enable_thinking": False},
        )
        runner.run(p_req, lambda k, v: None)
        # 1 from S6 test + 1 from initial S2 prefill + 1 from S7_TOOL_FALLBACK prefill_logits = 3 multimodal prefills!
        self.assertEqual(len(eng.prefill_visuals), 3)
        self.assertEqual(eng.prefill_visuals[-1][1], [(1, 2, 2)])

    def test_p2_s4_think_bridge_flushes_pending_utf8_before_loop_guard_notice(self) -> None:
        class _BufferingOpenCC:
            def __init__(self) -> None:
                self.buf = ""

            def feed(self, text: str) -> str:
                self.buf += text
                return ""

            def flush(self) -> str:
                if not self.buf:
                    return ""
                out, self.buf = self.buf + "[flushed]", ""
                return out

            def convert(self, text: str) -> str:
                return text + "[conv]"

            def convert_stream(self, text: str) -> str:
                return self.feed(text)

        # CJK reasoning tokens stay buffered in OpenCC until flush_reasoning() is called before loop-guard notice / S6 transition
        q4s = qtok.Qwen4OutputStream(self.tok, in_reasoning=True, opencc=_BufferingOpenCC())
        emitted_during_feed: List[Tuple[str, Any]] = []
        for tid in self.tok.tokenize_segment("简体", allow_special=False):
            emitted_during_feed.extend(q4s.feed_token(tid))
        flushed_q4 = q4s.flush_reasoning()
        combined_q4 = "".join(v for k, v in (emitted_during_feed + flushed_q4) if k == "reasoning")
        self.assertIn("简体", combined_q4)
        self.assertEqual(q4s.flush_reasoning(), [])

        stub_fmt = types.SimpleNamespace(
            is_gemma4=False,
            think_end=999,
            tok=types.SimpleNamespace(decode=lambda ids, skip_special_tokens=False: "简体" * len(ids)),
        )
        os_stream = textio.OutputStream(
            stub_fmt,  # type: ignore[arg-type]
            True,
            opencc=_BufferingOpenCC(),  # type: ignore[arg-type]
        )
        self.assertEqual(os_stream.feed([1]), [])
        self.assertEqual(os_stream.flush_reasoning(), [("reasoning", "简体[conv]")])

    def test_p3_inkling2_opencc_gated_off_for_structured_json_schema(self) -> None:
        fake_occ = types.SimpleNamespace(
            convert=lambda s: s.replace("简体", "繁體"),
            convert_stream=lambda s: s.replace("简体", "繁體"),
            feed=lambda s: s.replace("简体", "繁體"),
            flush=lambda: "",
        )
        fmt = types.SimpleNamespace(
            tok=types.SimpleNamespace(
                decode_bytes=lambda tid: "简体".encode("utf-8"),
                decode=lambda ids, skip_special_tokens=False: "简体" * len(ids),
            ),
            opencc=fake_occ,
            eos_id=2,
            block_end_id=3,
        )
        dialect = Inkling2Dialect(fmt)
        prep = PreparedTurn(prompt_ids=np.asarray([1, 2], dtype=np.int32), in_reasoning=False, start_mode="content")

        # Plain text -> OpenCC active on content
        s_plain = dialect.create_output_stream(
            prep,
            chat.ChatParams(messages=[{"role": "user", "content": "hi"}]),
            eos_ids=(2,),
            force_answer_mode=True,
        )
        self.assertIsNotNone(s_plain._content_occ)

        # Structured json_schema -> OpenCC MUST be disabled on answer so constrained JSON keys/lengths stay valid!
        p_json = chat.ChatParams(
            messages=[{"role": "user", "content": "hi"}],
            response_format={"type": "json_schema", "json_schema": {"name": "s", "schema": {"type": "object"}}},
        )
        s_json = dialect.create_output_stream(prep, p_json, eos_ids=(2,), force_answer_mode=True)
        self.assertIsNone(s_json._content_occ)
        ev = s_json.feed([1], final=True)
        self.assertEqual("".join(v for k, v in ev if k == "content"), "简体")

    def test_p4_gemma4_dialect_prepare_turn_vision_and_normalize_prepared(self) -> None:
        captured: Dict[str, Any] = {}

        class _StubGemmaFmt:
            is_gemma4 = True
            eos_ids = (1, 106)
            think_start = 10
            think_end = 11
            tok = types.SimpleNamespace()

            def encode(self, text: str) -> List[int]:
                return [ord(c) for c in text]

            def prompt(self, messages: Any, **kw: Any) -> Tuple[List[int], bool]:
                captured["kw"] = kw
                return [10, 20, 30], False

        class _StubGemmaVision:
            def prepare(self, prompt_arr: Any, sources: Any, fmt: Any, limit: int, ctx: int) -> Tuple[Any, Any]:
                captured["sources"] = list(sources)
                return prompt_arr, "vis_payload"

        gd = Gemma4Dialect(_StubGemmaFmt())
        prep = gd.prepare_turn(
            chat.ChatParams(
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "describe"},
                            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                        ],
                    }
                ],
                template_kwargs={"enable_thinking": True},
            ),
            vision=_StubGemmaVision(),
            max_ctx=4096,
        )
        self.assertEqual(captured["sources"], ["data:image/png;base64,AAAA"])
        self.assertEqual(prep.visual, "vis_payload")
        self.assertTrue(prep.g4_can_think)

        # normalize_prepared restores g4_can_think from legacy tuple (ids, in_think)
        norm_on = gd.normalize_prepared(
            ([1, 2, 3], False),
            chat.ChatParams(messages=[{"role": "user", "content": "x"}], template_kwargs={"enable_thinking": True}),
        )
        self.assertTrue(norm_on.g4_can_think)
        norm_off = gd.normalize_prepared(
            ([1, 2, 3], False),
            chat.ChatParams(messages=[{"role": "user", "content": "x"}], template_kwargs={"enable_thinking": False}),
        )
        self.assertFalse(norm_off.g4_can_think)

    def test_p5_qwen4_state_mutators_invalidate_conv_cache(self) -> None:
        dll = StateMockDll()
        for fn_name, argtypes, ret in (
            ("yskn_q4_set_suppress", [C.c_void_p, C.POINTER(C.c_int32), C.c_int32], qnat.STATUS_OK),
            ("yskn_q4_clear_steer", [C.c_void_p], qnat.STATUS_OK),
            ("yskn_q4_add_steer", [C.c_void_p, C.c_char_p], qnat.STATUS_OK),
            ("yskn_q4_steer_count", [C.c_void_p], 1),
            ("yskn_q4_set_loop_omega", [C.c_void_p, C.c_float], qnat.STATUS_OK),
        ):
            cb = C.CFUNCTYPE(C.c_int32, *argtypes)(lambda *a, _r=ret: _r)
            setattr(cb, "_mock_fixed_sig", True)
            dll._refs.append(cb)
            setattr(dll, fn_name, cb)

        lib = qnat.Qwen4NativeLib(cdll=dll)
        with qnat.Qwen4Engine("m.yskn", "p.ple8", max_ctx=4096, lib=lib) as eng:
            cc = conv_cache.ConvCache(4 * 1024 * 1024, min_tokens=1, grain=1024)
            eng.attach_conv_cache(cc)

            for mutator in (
                lambda: eng.set_suppress([1500]),
                lambda: eng.set_steer(["vec.bin:1.0"]),
                lambda: eng.clear_steer(),
                lambda: eng.set_loop_omega(0.25),
            ):
                eng.read_prompt([10, 20, 30, 40])
                self.assertTrue(cc.save(eng, [10, 20, 30, 40], 1500))
                self.assertEqual(cc.status()["saved"], 1)
                mutator()
                self.assertEqual(cc.status()["saved"], 0, "Active state mutation must invalidate stale ConvCache entries")
            eng.attach_conv_cache(None)
            cc.close()

    def test_p6_inkling2_cli_honors_no_draft(self) -> None:
        a_no_draft = cli.build_parser().parse_args(["serve", "--model-dir", "m", "--no-draft"])
        mode, depth = inkling2_cli.draft_options(a_no_draft)
        self.assertEqual(mode, "off")
        self.assertIsNone(depth)

        a_conflict = cli.build_parser().parse_args(["serve", "--model-dir", "m", "--no-draft", "--draft", "on"])
        with self.assertRaises(yasakani.YasakaniError):
            inkling2_cli.draft_options(a_conflict)

    def test_p7_ple_mode_vram_cli_and_resource_planner_vram_accounting(self) -> None:
        a_main = cli.build_parser().parse_args(["serve", "--model-dir", "m", "--ple-mode", "vram"])
        self.assertEqual(a_main.ple_mode, "vram")
        self.assertEqual(qwen4_cli.ple_mode(a_main), "vram")

        self.assertEqual(rplan.PLE_VRAM, 4)
        self.assertEqual(qwen4_gpu_plan.PLE_VRAM, 4)
        addon_mmap = rplan.qwen4_addon_vram_mib(ple_mode="mmap", ple_file_suffix=".ple4")
        addon_vram_ple4 = rplan.qwen4_addon_vram_mib(ple_mode="vram", ple_file_suffix=".ple4")
        addon_vram_ple8 = rplan.qwen4_addon_vram_mib(ple_mode="vram", ple_file_suffix=".ple8")
        self.assertEqual(addon_mmap, 0.0)
        self.assertGreater(addon_vram_ple4, 9000.0)
        self.assertGreater(addon_vram_ple8, addon_vram_ple4)

        tier = rplan.solve_ple_tier(requested_mode="vram", available_ple_files=["qwen4.ple4"])
        self.assertEqual(tier.mode_name, "vram")
        self.assertEqual(tier.mode_code, 4)
        self.assertEqual(tier.file_suffix, ".ple4")
        self.assertEqual(tier.host_ram_gib, 0.0)

    def test_p8_and_p9_quickstart_storage_switch_and_linux_qwen4_dll_env(self) -> None:
        QS = _load_module("_qs_v073_test", REPO_ROOT / "quickstart" / "quickstart.py")
        with tempfile.TemporaryDirectory(prefix="yskn_qs_p8_") as td:
            root = Path(td)
            dir_a = root / "storage_a"
            dir_b = root / "storage_b"
            (dir_a / "models" / "quality").mkdir(parents=True)
            (dir_a / "models" / "quality" / "yasakani.json").write_text("{}", encoding="utf-8")
            (dir_b / "models" / "speed").mkdir(parents=True)
            (dir_b / "models" / "speed" / "yasakani.json").write_text("{}", encoding="utf-8")

            gpu = {"name": "RTX 5090", "total": 32607, "used": 1000, "cc": (12, 0), "driver": "616.92"}
            st: Dict[str, Any] = {"storage_dir": str(dir_a), "models_downloaded": {"quality": True}}
            sess = QS.WebSession("light", None, None, installed=("light", "quality"), available=QS.MODEL_ORDER)
            mgr = QS.SetupManager(
                QS.Ui("en"),
                types.SimpleNamespace(skip_checks=True, engine_zip=None),
                str(dir_a),
                st=st,
                save=lambda: None,
                gpu=gpu,
            )

            code, payload = mgr.set_storage(str(dir_b), session=sess)
            self.assertEqual(code, 200)
            self.assertEqual(sess.installed, ("speed",))
            models_by_key = {m["key"]: m for m in payload["state"]["models"]}
            self.assertTrue(models_by_key["speed"]["installed"])
            self.assertFalse(models_by_key["quality"]["installed"])

            port = QS.pick_port(29610)
            ctrl = QS.ControlRequest()
            handler = QS.make_web_handler(b"<html></html>", {"lang": "en", "model": "light"}, None, port, None, ctrl, sess, setup=mgr)
            srv = QS.LocalServer(("127.0.0.1", port), handler)
            threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True).start()
            self.addCleanup(srv.close_connections)
            self.addCleanup(srv.server_close)
            self.addCleanup(srv.shutdown)

            hdrs = {"Origin": f"http://127.0.0.1:{port}", QS.ControlRequest.HEADER: ctrl.token, "Content-Type": "application/json"}
            c1 = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            c1.request("POST", "/webchat/switch_model", json.dumps({"model": "quality"}).encode("utf-8"), hdrs)
            r1 = c1.getresponse()
            _ = r1.read()
            c1.close()
            self.assertEqual(r1.status, 409)

            c2 = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            c2.request("POST", "/webchat/switch_model", json.dumps({"model": "speed"}).encode("utf-8"), hdrs)
            r2 = c2.getresponse()
            _ = r2.read()
            c2.close()
            self.assertEqual(r2.status, 202)

            lin_home = root / "lin_home"
            (lin_home / "engine").mkdir(parents=True)
            q4_so = lin_home / "engine" / "libyskn_qwen4.so"
            q4_so.write_bytes(b"ELF-Q4")
            q4_mdir = lin_home / "models" / "qwen4-35b-a3b-balanced-16gb"
            q4_mdir.mkdir(parents=True)
            (q4_mdir / "yasakani.json").write_text('{"architecture": "qwen4_moe"}', encoding="utf-8")

            got_lin = QS.find_linux_engine_lib(str(lin_home), environ={"YASAKANI_DLL": str(q4_so)})
            self.assertFalse(os.path.basename(got_lin).startswith("libyskn_qwen4"))

            env_sh = lin_home / "yasakani_env.sh"
            with mock.patch.object(QS, "is_linux", lambda plat=None: True):
                QS.write_yasakani_env_file(
                    str(env_sh),
                    str(lin_home / "engine" / "libyskn.so"),
                    str(q4_mdir),
                    str(lin_home / "venv"),
                    "qwen4-35b-a3b-balanced-16gb",
                    {"YASAKANI_QWEN4_DLL": str(q4_so)},
                )
            sh_txt = env_sh.read_text(encoding="utf-8")
            self.assertNotIn("export YASAKANI_DLL=", sh_txt)
            self.assertIn(f'export YASAKANI_QWEN4_DLL="{q4_so}"', sh_txt)

    def test_p10_slot_scheduler_lcp_affinity_reuses_prefix_without_live_drop(self) -> None:
        self.assertIs(sched.SlotScheduler, sched.Scheduler)
        self.assertEqual(sched._lcp_len(tuple(range(30)), tuple(range(20)) + (999, 1000)), 20)

        class _MultiSlotFakeEngine:
            max_ctx = 4096
            pack = None
            supports_visual = False

            def __init__(self) -> None:
                self.live_drops = 0
                self.slot_tokens: Dict[int, List[int]] = {}
                self.carrier: List[int] = []

            def ms_open(self, n_slots: int, **kwargs: Any) -> Any:
                self.slot_tokens = {i: [] for i in range(n_slots)}
                return types.SimpleNamespace(n_slots=n_slots, slot_bytes=0)

            def ms_close(self) -> None:
                pass

            def ms_slot_bytes(self) -> int:
                return 0

            def ms_load(self, idx: int) -> None:
                self.carrier = list(self.slot_tokens.get(idx, []))

            def ms_unload(self, idx: int) -> None:
                self.slot_tokens[idx] = list(self.carrier)

            def ms_drop(self, idx: int) -> None:
                self.slot_tokens[idx] = []

            def live_drop(self) -> None:
                self.live_drops += 1
                self.carrier = []

            def set_sampling(self, s: Any) -> None:
                pass

            def set_seed(self, seed: int) -> None:
                pass

            def ms_step(self, slots: Sequence[int], feeds: Sequence[int]) -> List[int]:
                return [2 for _ in slots]

        fe = _MultiSlotFakeEngine()
        sc = sched.SlotScheduler(fe, n_slots=2, save_mib=0)
        try:
            sc._slots[0].held = sched._Held(list(range(500, 530)), 529, None)
            sc._slots[0].used = 1
            sc._slots[1].held = sched._Held(list(range(100, 140)), 139, None)
            sc._slots[1].used = 2

            # Stage diverges at token 24 (LCP = 24 >= 16 with slot 1, LCP = 0 with slot 0)
            stg = sched.Stage(prompt=list(range(100, 124)) + [999, 1000], max_new=1)
            with sc._cond:
                plan = sc._plan_in(stg, False, sched._View(), False)
            self.assertIsNotNone(plan)
            assert plan is not None
            on_carrier, src, dest = plan
            self.assertFalse(on_carrier)
            self.assertIs(src, sc._slots[1], "Must select slot 1 with 24-token LCP affinity over LRU slot 0")
            self.assertIs(dest, sc._slots[1])
        finally:
            sc.close()

    def test_p11_stop_holdback_and_single_tool_gate_truncate_uncommitted_tail(self) -> None:
        gen_stop = (
            self.tok.tokenize_segment("Hi", allow_special=False)
            + self.tok.tokenize_segment("ST", allow_special=False)
            + self.tok.tokenize_segment("OP", allow_special=False)
        )
        eng1 = _ScriptedQwen4Engine([gen_stop], vocab_size=self.tok.vocab_size)
        runner1 = qrun.Qwen4Runner(eng1, self.fmt, draft_policy="off")
        out1: List[str] = []
        p_stop = chat.ChatParams(
            messages=[{"role": "user", "content": "Say Hi"}],
            stop=["STOP"],
            max_tokens=32,
            temperature=0.0,
            template_kwargs={"enable_thinking": False},
        )
        prep1 = runner1.prepare(p_stop)
        u1 = runner1.run(p_stop, lambda k, v: out1.append(v) if k == "content" else None, prepared=prep1)
        self.assertEqual("".join(out1), "Hi")
        self.assertEqual(u1.finish, "stop")
        hi_ids = self.tok.tokenize_segment("Hi", allow_special=False)
        self.assertTrue(eng1.truncate_calls, "StopFilter holdback must trigger adapter.truncate rollback")
        self.assertEqual(len(eng1._fed_ids), len(prep1[0]) + len(hi_ids))

        # SingleToolGate (parallel_tool_calls=False): model generates 2 tool calls -> rolls back 2nd tool call tokens!
        tc1_pieces = (
            self.tok.tokenize_segment("<tool_call>", allow_special=True)
            + self.tok.tokenize_segment("\n<function=ping>\n<parameter=x>\n1\n</parameter>\n</function>\n", allow_special=False)
            + self.tok.tokenize_segment("</tool_call>", allow_special=True)
        )
        tc2_pieces = (
            self.tok.tokenize_segment("\n", allow_special=False)
            + self.tok.tokenize_segment("<tool_call>", allow_special=True)
            + self.tok.tokenize_segment("\n<function=ping>\n<parameter=x>\n2\n</parameter>\n</function>\n", allow_special=False)
            + self.tok.tokenize_segment("</tool_call>", allow_special=True)
            + self.tok.tokenize_segment("<|im_end|>", allow_special=True)
        )
        eng2 = _ScriptedQwen4Engine([tc1_pieces + tc2_pieces], vocab_size=self.tok.vocab_size)
        eng2.supports_draft = True
        eng2.draft_block_size = 64  # Emit both tool calls in one speculative draft burst!
        runner2 = qrun.Qwen4Runner(eng2, self.fmt, draft_policy="on")
        p_single = chat.ChatParams(
            messages=[{"role": "user", "content": "Ping once"}],
            tools=[{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}],
            parallel_tool_calls=False,
            max_tokens=128,
            temperature=0.0,
            template_kwargs={"enable_thinking": False},
        )
        prep2 = runner2.prepare(p_single)
        emitted_single: List[Tuple[str, Any]] = []
        u2 = runner2.run(p_single, lambda k, v: emitted_single.append((k, v)), prepared=prep2)
        self.assertEqual(len([1 for k, _ in emitted_single if k == "tool_call"]), 1)
        self.assertEqual(u2.finish, "tool_calls")
        self.assertTrue(eng2.truncate_calls, "Draft burst past 1st tool call must trigger adapter.truncate rollback")
        self.assertEqual(len(eng2._fed_ids), len(prep2[0]) + len(tc1_pieces) - 1)

    def test_p13_cached_tokens_clamped_to_prompt_tokens(self) -> None:
        up = anthropic.usage_payload(prompt_tokens=30, output_tokens=10, cached_tokens=75)
        self.assertEqual(up["cache_read_input_tokens"], 30)
        self.assertEqual(up["input_tokens"], 0)
        self.assertEqual(up["output_tokens"], 10)

    def test_p14_seeded_tool_call_id_unique_across_turns_preserving_turn1(self) -> None:
        t1_msgs = [{"role": "user", "content": "Read a.py"}]
        t2_msgs = [
            {"role": "user", "content": "Read a.py"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ]
        self.assertEqual(api_common.message_turn_salt(t1_msgs), 0)
        self.assertEqual(api_common.message_turn_salt(t2_msgs), 3)

        id_legacy = api_common.make_tool_call_id("call_", 42, 0)
        id_t1 = api_common.make_tool_call_id("call_", 42, 0, turn_salt=api_common.message_turn_salt(t1_msgs))
        id_t2 = api_common.make_tool_call_id("call_", 42, 0, turn_salt=api_common.message_turn_salt(t2_msgs))
        self.assertEqual(id_t1, id_legacy)
        self.assertNotEqual(id_t1, id_t2)

    def test_p15_responses_preserves_instructions_and_stores_large_base64_images(self) -> None:
        store = responses.ResponseStore()
        big_b64 = "A" * (6 * 1024 * 1024)  # 6 MiB base64 data URI (previously exceeded 4 MiB entry cap!)
        init_items = [
            {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Inspect image"},
                    {"type": "input_image", "image_url": f"data:image/png;base64,{big_b64}"},
                ],
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Nice pic."}],
            },
        ]
        resp_obj = {
            "id": "resp_turn1",
            "object": "response",
            "status": "completed",
            "instructions": "Always answer in haiku.",
            "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Nice pic."}]}],
        }
        self.assertTrue(store.put(resp_obj, init_items))
        self.assertIsNotNone(store.get("resp_turn1"))

        # Even a 45 MiB base64 image (exceeding 40 MiB max_entry_bytes) compacts cleanly and stays retrievable!
        huge_b64 = "B" * (45 * 1024 * 1024)
        huge_items = [
            {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Huge screenshot"},
                    {"type": "input_image", "image_url": f"data:image/png;base64,{huge_b64}"},
                ],
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Seen."}],
            },
        ]
        resp_huge = {
            "id": "resp_huge",
            "object": "response",
            "status": "completed",
            "instructions": "Keep concise.",
            "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Seen."}]}],
        }
        self.assertTrue(store.put(resp_huge, huge_items))
        self.assertIsNotNone(store.get("resp_huge"))

        # Turn 2 via previous_response_id without repeating instructions -> preserves Turn 1 instructions!
        cfg = server.ServerConfig(port=0)
        params2, ctx2 = responses.parse_request(
            {"previous_response_id": "resp_turn1", "input": "And the color?"},
            cfg,
            store,
            images=True,
        )
        self.assertEqual(ctx2.instructions, "Always answer in haiku.")
        self.assertEqual(params2.messages[0], {"role": "system", "content": "Always answer in haiku."})

    def test_p16_tool_role_image_blocks_allowed_when_vision_enabled(self) -> None:
        raw_msgs = [
            {"role": "user", "content": "Take screenshot"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "call_s", "type": "function", "function": {"name": "shot", "arguments": "{}"}}],
            },
            {
                "role": "tool",
                "tool_call_id": "call_s",
                "content": [
                    {"type": "text", "text": "Captured:"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                ],
            },
        ]
        with self.assertRaises(chat.RequestError):
            chat.clean_messages(raw_msgs, images=False)

        cleaned = chat.clean_messages(raw_msgs, images=True)
        self.assertIsInstance(cleaned[2]["content"], list)
        out_msgs, urls = vision.split_images(cleaned)
        self.assertEqual(urls, ["data:image/png;base64,iVBORw0KGgo="])
        self.assertIn("<|image_pad|>", out_msgs[2]["content"][1]["text"])

    def test_p17_dict_tool_choice_normalized_on_direct_chat_params(self) -> None:
        tools = [
            {"type": "function", "function": {"name": "alpha", "parameters": {"type": "object"}}},
            {
                "type": "function",
                "function": {
                    "name": "beta",
                    "parameters": {"type": "object", "properties": {"k": {"type": "string"}}, "required": ["k"]},
                },
            },
        ]
        dict_tc: Any = {"type": "function", "function": {"name": "beta"}}
        p = chat.ChatParams(messages=[{"role": "user", "content": "Call beta"}], tools=tools, tool_choice=dict_tc)

        q4d = Qwen4Dialect(self.fmt)
        gram, open_ids, close_ids = q4d.required_tool_grammar(tools, dict_tc)
        self.assertEqual([name for name, _, _ in gram._funcs], ["beta"])
        self.assertTrue(open_ids and close_ids)

        from yasakani.core import orchestrator as orch_mod
        norm_p = orch_mod._normalize_tool_choice_params(p)
        self.assertEqual(norm_p.tool_choice, "required")
        assert norm_p.tools is not None
        self.assertEqual([t["function"]["name"] for t in norm_p.tools], ["beta"])

    def test_part_c_version_073_parity(self) -> None:
        self.assertEqual(yasakani.__version__, "0.7.3")
        QS = _load_module("_qs_v073_ver", REPO_ROOT / "quickstart" / "quickstart.py")
        H = _load_module("_h_v073_ver", REPO_ROOT / "harness" / "harness_files" / "harness.py")
        self.assertEqual(QS.QS_VERSION, "0.7.3")
        self.assertEqual(H.HARNESS_VERSION, "0.7.3")


if __name__ == "__main__":
    unittest.main()
