# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Qwen4: an agent session longer than 16 assistant turns does not read the whole prompt again.

The committed-turn side-table (a 16-entry LRU keyed by content + tool calls) rendered historical assistant turns with the
generated token IDs.  Once a session passes 16 such turns the oldest entry is evicted and that turn, already in the live
state thousands of tokens back, goes back to the template; two turns with the same key share one entry.  Either way the
next prompt diverges far from the end and the engine reads it all again.  The table is now opt-in
(``YASAKANI_Q4_COMMITTED_TURNS=1``); by default every turn uses the template, as in 0.7.2.

CPU only: the real ``Qwen4Runner`` and orchestrator on a scripted engine and a small real tiktoken vocabulary (the helpers
of ``test_v073_regressions``).
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, List
from unittest import mock

PKG_PYTHON = Path(__file__).resolve().parent.parent
if str(PKG_PYTHON) not in sys.path:
    sys.path.insert(0, str(PKG_PYTHON))

from yasakani import chat, qwen4_runner as qrun, qwen4_tokenizer as qtok  # noqa: E402


def _helpers() -> Any:
    name = "_ysk_v073_regressions_helpers"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(Path(__file__).resolve().parent / "test_v073_regressions.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


H = _helpers()
ENV = qtok.COMMITTED_TURNS_ENV if hasattr(qtok, "COMMITTED_TURNS_ENV") else "YASAKANI_Q4_COMMITTED_TURNS"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run",
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
        },
    }
]


def _cmd(n: int, repeat: bool) -> str:
    return "git status" if repeat else "echo %d" % n


def _gen(tok: Any, n: int, cmd: str) -> List[int]:
    """One generated tool-call turn: reasoning, </think>, a short text, the call (Qwen4 XML form), <|im_end|>."""
    return (
        tok.tokenize_segment("Plan %d.\n" % n, allow_special=False)
        + tok.tokenize_segment("</think>", allow_special=True)
        + tok.tokenize_segment("\nRunning.\n\n", allow_special=False)
        + tok.tokenize_segment("<tool_call>", allow_special=True)
        + tok.tokenize_segment(
            "\n<function=run>\n<parameter=cmd>\n%s\n</parameter>\n</function>\n" % cmd, allow_special=False
        )
        + tok.tokenize_segment("</tool_call>", allow_special=True)
        + tok.tokenize_segment("<|im_end|>", allow_special=True)
    )


class _Chain:
    """Runs an agent chain of ``turns`` tool-call requests through the real runner and records, for each request, the tokens
    of the previous prompt and the common prefix with the live state."""

    def __init__(self, td: str, turns: int, *, client: str, repeat_call: bool = False, preserve: bool = True):
        self.tok = H._build_synthetic_qwen4_tokenizer(Path(td))
        self.fmt = qtok.Qwen4ChatFormatter(self.tok)
        self.turns = turns
        self.client = client
        self.repeat_call = repeat_call
        self.preserve = preserve
        scripts = [_gen(self.tok, n, _cmd(n, repeat_call)) for n in range(1, turns + 1)]
        self.eng = H._ScriptedQwen4Engine(scripts, vocab_size=self.tok.vocab_size, max_ctx=1 << 20)
        self.runner = qrun.Qwen4Runner(self.eng, self.fmt, draft_policy="off")
        self.rows: List[dict] = []
        self.prompt_lens: List[int] = []
        real_read = self.eng.read_prompt

        def read_prompt(token_ids: Any) -> Any:
            self.prompt_lens.append(len(list(token_ids)))
            return real_read(token_ids)
        self.eng.read_prompt = read_prompt

    def _assistant(self, n: int) -> dict:
        cmd = _cmd(n, self.repeat_call)
        if self.client == "faithful":                                 # sends back reasoning and the arguments as generated
            return {
                "role": "assistant",
                "content": "Running.",
                "reasoning_content": "Plan %d." % n,
                "tool_calls": [{"id": "call_%d" % n, "type": "function",
                                "function": {"name": "run", "arguments": json.dumps({"cmd": cmd})}}],
            }
        return {                                                       # drops reasoning, re-serializes the arguments
            "role": "assistant",
            "content": "Running.",
            "tool_calls": [{"id": "call_%d" % n, "type": "function",
                            "function": {"name": "run", "arguments": json.dumps({"cmd": cmd}, separators=(",", ":"))}}],
        }

    def run(self) -> "_Chain":
        msgs: List[dict] = [
            {"role": "system", "content": "You are a coding agent. " * 20},
            {"role": "user", "content": "Inspect the repository."},
        ]
        for n in range(1, self.turns + 1):
            live_before = len(self.eng._fed_ids)
            p = chat.ChatParams(
                messages=list(msgs), tools=TOOLS, max_tokens=256, temperature=0.0,
                template_kwargs={"enable_thinking": True, "preserve_thinking": self.preserve},
            )
            u = self.runner.run(p, lambda k, v: None)
            self.rows.append({"request": n, "lcp": self.eng.last_lcp, "live": live_before,
                              "prev_prompt": self.prompt_lens[-2] if len(self.prompt_lens) > 1 else 0,
                              "prompt": self.prompt_lens[-1], "finish": u.finish})
            msgs += [self._assistant(n), {"role": "tool", "tool_call_id": "call_%d" % n, "content": "output %d " % n * 40}]
        return self

    def worst_historical_loss(self) -> int:
        """Largest number of tokens of an earlier prompt that a later request did not reuse (0 = every request extends
        everything up to the previous assistant turn; only the last generated turn may differ)."""
        return max([max(0, r["prev_prompt"] - r["lcp"]) for r in self.rows[1:]] or [0])


class CommittedTurnsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="yskn_q4_turns_")
        self.addCleanup(self._td.cleanup)
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(ENV, None)

    def test_the_side_table_is_off_by_default(self) -> None:
        self.assertFalse(qtok.committed_turns_enabled())
        for v in ("1", "on", "true", "yes", " ON "):
            os.environ[ENV] = v
            self.assertTrue(qtok.committed_turns_enabled(), v)
        for v in ("", "0", "off", "no"):
            os.environ[ENV] = v
            self.assertFalse(qtok.committed_turns_enabled(), v)

    def _assert_long_chain_extends(self, client: str, *, repeat_call: bool = False, preserve: bool = True) -> None:
        c = _Chain(self._td.name, 22, client=client, repeat_call=repeat_call, preserve=preserve).run()
        self.assertTrue(all(r["finish"] == "tool_calls" for r in c.rows), c.rows)
        self.assertEqual(c.worst_historical_loss(), 0, c.rows)
        self.assertEqual(len(c.tok.committed_turn_cache), 0)                               # nothing was recorded

    def test_a_long_chain_extends_with_a_client_that_drops_reasoning(self) -> None:
        self._assert_long_chain_extends("opencode-like")

    def test_a_long_chain_extends_with_a_faithful_client(self) -> None:
        self._assert_long_chain_extends("faithful")

    def test_a_long_chain_extends_without_preserve_thinking(self) -> None:
        self._assert_long_chain_extends("opencode-like", preserve=False)

    def test_the_same_tool_call_repeated_does_not_rewrite_history(self) -> None:
        self._assert_long_chain_extends("opencode-like", repeat_call=True)

    def test_off_does_not_read_the_live_state(self) -> None:
        c = _Chain(self._td.name, 1, client="faithful")
        calls: List[int] = []
        c.runner._dialect.set_live_fed_ids_provider(lambda: calls.append(1) or [1, 2, 3, 4])
        c.run()
        self.assertEqual(calls, [])

    def test_on_restores_the_side_table_and_passes_the_live_state(self) -> None:
        """Opt-in: the 0.7.3 behavior (the next turn reuses the generated tokens verbatim), and the encoder now gets the live
        tokens (in 0.7.3 the dialect looked for an attribute the encoder does not have)."""
        os.environ[ENV] = "1"
        c = _Chain(self._td.name, 2, client="opencode-like")
        seen: List[Any] = []
        enc = c.fmt.encoder
        real_encode = enc.encode

        def spy(*a: Any, **k: Any) -> Any:
            seen.append(k.get("live_fed_ids"))
            return real_encode(*a, **k)

        with mock.patch.object(enc, "encode", side_effect=spy):
            c.run()
        self.assertEqual(len(c.tok.committed_turn_cache), 2)            # both generated turns were recorded
        self.assertIsNotNone(seen[-1])
        self.assertGreater(len(seen[-1]), 0)
        self.assertEqual(c.rows[1]["lcp"], c.rows[1]["live"])         # turn 2: the whole live state, verbatim


if __name__ == "__main__":
    unittest.main()
