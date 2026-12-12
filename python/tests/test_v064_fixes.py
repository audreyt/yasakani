# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""CPU-only regression unit tests for YASAKANI v0.6.4 fixes.

Covers:
1. Version bump to 0.6.4 (__init__.py, pyproject.toml dynamic attr, harness.py).
2. Issue #44: _visible_gpu YSKN_DEVICES / CUDA_VISIBLE_DEVICES handling + asymmetric TP=2 per-rank VRAM & shead budget.
3. Issue #40: bench --draft / --no-draft CLI flags & /v1/chat/completions default temperature alignment.
4. Qwen4Error inheritance from YasakaniError & updated qwen4_gpu_plan.py P1 docstring.
5. Qwen4Runner parity & robustness: loop_guard (reasoning & answer), client-disconnect cancel_cb,
   enable_thinking: false normalization across OpenAI request shapes, Qwen4XmlToolGrammar whitespace/empty values,
   and step_draft stop-prefix synchronization.
6. CLI Vision VRAM auto-unload planning (no double-deduction) & relative sidecar paths in yasakani.json.
7. harness.py DeepSeek Harness manager/relay fixes (64 MiB MAX_BODY, Windows direct node+npm-cli.js, <=104K compaction, json.dumps escaping).
"""
from __future__ import annotations

import contextlib
import hashlib
import http.client
import importlib.util
import io
import json
import os
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import yasakani
from yasakani import cli as ycli
from yasakani import gpu as G
from yasakani import loopguard
from yasakani import qwen4_gpu_plan as qplan
from yasakani import qwen4_native as qnat
from yasakani import qwen4_runner as qrun
from yasakani import qwen4_tokenizer as qtok
from yasakani import server as S
from yasakani._native import YasakaniError

REPO_ROOT = Path(__file__).resolve().parents[2]
HARNESS_PY = REPO_ROOT / "harness" / "harness_files" / "harness.py"
PYPROJECT_TOML = Path(__file__).resolve().parents[1] / "pyproject.toml"

# Published Qwen3.8 model sizes (bytes), matching test_gpu.py
QUALITY = (12365242368, 1164968000, 1411383400)
FASTEST = (10311344128, 1164968000, 1411383400)


def _load_harness():
    spec = importlib.util.spec_from_file_location("yasakani_harness_v064_test", str(HARNESS_PY))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _smi_line(idx: int, name: str, cc: str, total: int, used: int, uuid: str = "") -> str:
    u = uuid or f"GPU-{idx:08x}-0000-0000-0000-000000000000"
    return f"{idx}, {u}, {name}, {cc}, {total}, {used}, 621.40"


class _FakeSize:
    def __init__(self, n: int, name: str):
        self._n = n
        self.name = name

    def stat(self):
        return types.SimpleNamespace(st_size=self._n)


class _FakePack:
    def __init__(self, sizes, max_ctx: int = 262144):
        self.weights = _FakeSize(sizes[0], "weights.yskn")
        self.draft = _FakeSize(sizes[1], "bdraft2_k8.yskn")
        self.draft_head = _FakeSize(sizes[2], "bdraft2_k8.shead")
        self.max_ctx = max_ctx
        self.is_hf_inkling2 = False
        self.is_gemma4 = False


# ---- Lightweight CPU-only Fake Qwen4 Tokenizer & Engine (zero GPU, zero external files) -----------------------------
class _MiniQwen4Tokenizer:
    """Deterministic byte/word tokenizer implementing the Qwen4Tokenizer interface used by Qwen4Runner."""

    def __init__(self, extra_tokens=()):
        self.special_tokens = {
            qtok.IM_START: qtok.IM_START_ID,
            qtok.IM_END: qtok.IM_END_ID,
            qtok.THINK_O: qtok.THINK_OPEN_ID,
            qtok.THINK_C: qtok.THINK_CLOSE_ID,
            qtok.TOOL_CALL_O: qtok.TOOL_CALL_OPEN_ID,
            qtok.TOOL_CALL_C: qtok.TOOL_CALL_CLOSE_ID,
        }
        self.all_special_ids_set = frozenset(self.special_tokens.values())
        self._id_to_bytes = {}
        self._bytes_to_id = {}
        # 0..9 -> ASCII digits '0'..'9'
        for d in range(10):
            b = str(d).encode("utf-8")
            self._id_to_bytes[d] = b
            self._bytes_to_id[b] = d
        next_id = 100
        base_pieces = [
            "Hello ", "world", "!", "A", "B", "C", "ST", "OP", "STOP", " LEAK1", " LEAK2",
            " tail", "answer", " ok", "loop", " tok", "\n", " ", "\t", "\r",
            "<function=", ">", "</function>", "<parameter=", "</parameter>", '""', "UTC", "true",
        ] + list(extra_tokens)
        for s in base_pieces:
            b = s.encode("utf-8")
            if b not in self._bytes_to_id:
                self._id_to_bytes[next_id] = b
                self._bytes_to_id[b] = next_id
                next_id += 1
        for k, tid in self.special_tokens.items():
            self._id_to_bytes[tid] = k.encode("utf-8")
        self.vocab_size = 248320
        self.n_words = next_id

    def tok_id(self, s: str) -> int:
        if s in self.special_tokens:
            return self.special_tokens[s]
        b = s.encode("utf-8")
        if b not in self._bytes_to_id:
            tid = max((k for k in self._id_to_bytes if k < 200000), default=100) + 1
            self._id_to_bytes[tid] = b
            self._bytes_to_id[b] = tid
        return self._bytes_to_id[b]

    def tokenize_segment(self, text: str, *, allow_special: bool = False):
        if text in self.special_tokens and allow_special:
            return [self.special_tokens[text]]
        b = text.encode("utf-8")
        if b in self._bytes_to_id:
            return [self._bytes_to_id[b]]
        return [self.tok_id(ch) for ch in text] if text else []

    def decode_single_token_bytes(self, tid: int) -> bytes:
        return self._id_to_bytes.get(int(tid), b"")

    def decode(self, ids, *, skip_special_tokens: bool = False) -> str:
        out = []
        for x in ids:
            ix = int(x)
            if skip_special_tokens and ix in self.all_special_ids_set:
                continue
            out.append(self._id_to_bytes.get(ix, b"").decode("utf-8", errors="replace"))
        return "".join(out)

    def decode_batch(self, seqs, *, skip_special_tokens: bool = False):
        return [self.decode(s, skip_special_tokens=skip_special_tokens) for s in seqs]


class _MiniQwen4Formatter(qtok.Qwen4ChatFormatter):
    def __init__(self, tok: _MiniQwen4Tokenizer):
        self.tok = tok
        self.im_start = qtok.IM_START_ID
        self.im_end = qtok.IM_END_ID
        self.think_start = qtok.THINK_OPEN_ID
        self.think_end = qtok.THINK_CLOSE_ID
        self.tool_call_open = qtok.TOOL_CALL_OPEN_ID
        self.tool_call_close = qtok.TOOL_CALL_CLOSE_ID
        self.eos_ids = qtok.EOS_IDS
        self.digit_ids = np.arange(10, dtype=np.int32)
        self.encoder = self

    def normalize_effort(self, reasoning_effort):
        if reasoning_effort is None:
            return None
        key = str(reasoning_effort).strip().lower()
        if key in qtok.QWEN4_EFFORT_ALIASES:
            return qtok.QWEN4_EFFORT_ALIASES[key]
        raise ValueError(f"unsupported reasoning_effort {reasoning_effort!r}")

    def encode(self, messages, *, tools=None, add_generation_prompt=True,
               enable_thinking=None, reasoning_effort=None, preserve_thinking=True):
        eff = qtok.Qwen4ChatEncoder.normalize_thinking_controls(enable_thinking, reasoning_effort)
        segs = [types.SimpleNamespace(text="Hello ", allow_special=False, tag="user")]
        if eff != "off":
            segs.append(types.SimpleNamespace(text=qtok.THINK_O, allow_special=True, tag="think_open"))
        return segs

    def to_tokens(self, segs):
        out = []
        for s in segs:
            out.extend(self.tok.tokenize_segment(s.text, allow_special=s.allow_special))
        return out


class _ScriptedQwen4Engine:
    """CPU-only mock Qwen4Engine supporting single-step, multi-token step_draft, cancel, and truncate."""

    def __init__(self, script=(), *, draft_batches=None, max_ctx: int = 4096,
                 supports_draft: bool = False, draft_block_size: int = 7,
                 truncate_supported: bool = True, post_think_script=None):
        self.script = list(script)
        self.post_think_script = list(post_think_script) if post_think_script is not None else None
        self.draft_batches = list(draft_batches) if draft_batches is not None else None
        self.max_ctx = max_ctx
        self.supports_draft = supports_draft
        self.draft_block_size = draft_block_size
        self.draft_mode = qnat.DRAFT_DFLASH2 if supports_draft else qnat.DRAFT_NONE
        self.truncate_supported = truncate_supported
        self.kv_bytes_per_tok = qnat.ROTG4_TOTAL_BYTES_PER_TOK
        self.ple_mode_name = "q4_pinned"
        self.supports_vision = False
        self.vision_loaded = False
        self._fed_ids = []
        self._fed_mm_sig = None
        self._last_pred = None
        self._cancelled = False
        self.pos = 0
        self.draft_round_idx = 0
        self.step_calls = 0
        self.draft_calls = 0
        self.truncate_calls = []
        self.reset_calls = 0
        self._switched_to_post_think = False

    @property
    def fed_ids(self):
        return list(self._fed_ids)

    def clear_cancel(self):
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def reset(self):
        self._fed_ids.clear()
        self._last_pred = None
        self._cancelled = False
        self.reset_calls += 1

    def set_sampling(self, **kwargs):
        pass

    def _next_from_script(self):
        if self._switched_to_post_think and self.post_think_script is not None:
            if self.pos < len(self.post_think_script):
                t = self.post_think_script[self.pos]
                self.pos += 1
                return int(t)
            return qtok.IM_END_ID
        if self.pos < len(self.script):
            t = self.script[self.pos]
            self.pos += 1
            return int(t)
        return qtok.IM_END_ID

    def read_prompt(self, prompt_ids):
        ids = [int(x) for x in np.asarray(prompt_ids, dtype=np.int32).ravel().tolist()]
        self._fed_ids = list(ids)
        if qtok.THINK_CLOSE_ID in ids and self.post_think_script is not None and not self._switched_to_post_think:
            self._switched_to_post_think = True
            self.pos = 0
        nxt = self._next_from_script()
        self._last_pred = nxt
        return nxt, 0

    def step(self, tok_id: int, *, use_graph=None):
        self.step_calls += 1
        self._fed_ids.append(int(tok_id))
        if int(tok_id) == qtok.THINK_CLOSE_ID and self.post_think_script is not None:
            self._switched_to_post_think = True
            self.pos = 0
        nxt = self._next_from_script()
        self._last_pred = nxt
        return nxt

    def step_draft(self, frontier_tok: int, *, max_draft: int = 8, stop_ids=()):
        self.draft_calls += 1
        if self.draft_batches is not None:
            if self.draft_round_idx < len(self.draft_batches):
                emitted = list(self.draft_batches[self.draft_round_idx])
                self.draft_round_idx += 1
            else:
                emitted = [qtok.IM_END_ID]
        else:
            take = min(max_draft + 1, max(1, len(self.script) - self.pos))
            emitted = [self._next_from_script() for _ in range(take)]
        emitted = emitted[: max(1, max_draft + 1)]
        if emitted:
            self._fed_ids.append(int(frontier_tok))
            if len(emitted) > 1:
                self._fed_ids.extend(int(x) for x in emitted[:-1])
            self._last_pred = int(emitted[-1])
        stopped = any(int(x) in stop_ids for x in emitted)
        n_d = max(1, len(emitted) - 1)
        n_a = max(0, len(emitted) - 1)
        return emitted, n_d, n_a, stopped

    def truncate(self, pos: int) -> bool:
        target = max(0, int(pos))
        self.truncate_calls.append(target)
        if target >= len(self._fed_ids):
            return True
        if target == 0:
            self.reset()
            return True
        if self.truncate_supported:
            self._fed_ids = self._fed_ids[:target]
            self._last_pred = None
            return True
        self.reset()
        return False


# ---- 1. Version Bump Tests ------------------------------------------------------------------------------------------
class VersionBumpTests(unittest.TestCase):
    def test_package_and_harness_version_064(self):
        self.assertEqual(yasakani.__version__, "0.7.4")
        toml_txt = PYPROJECT_TOML.read_text(encoding="utf-8")
        self.assertIn('version = { attr = "yasakani.__version__" }', toml_txt)
        H = _load_harness()
        self.assertEqual(H.HARNESS_VERSION, "0.7.4")
        self.assertIn("0.7.4 recommended", H.__doc__ or "")


# ---- 2. Issue #44: _visible_gpu & Asymmetric TP=2 VRAM Budget -------------------------------------------------------
class Issue44Tp2AndVisibleGpuTests(unittest.TestCase):
    def _asymmetric_det(self, env):
        r0 = _smi_line(0, "NVIDIA GeForce RTX 5060 Ti", "12.0", 16311, 777, "GPU-5060ti-0000")
        r1 = _smi_line(1, "NVIDIA GeForce RTX 4060", "8.9", 8188, 0, "GPU-4060eg-1111")
        r2 = _smi_line(2, "NVIDIA GeForce RTX 4060", "8.9", 8188, 0, "GPU-4060eg-2222")
        gpus = G.parse("\n".join((r0, r1, r2)))
        return G.detect(0, environ=env, gpus=gpus)

    def test_visible_gpu_yskn_devices_keeps_all_visible_and_returns_rank0(self):
        env01 = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "YSKN_DEVICES": "0,1"}
        det01 = self._asymmetric_det(env01)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            opened = ycli._visible_gpu(det01, 0, environ=env01, cuda_started=False)
        self.assertEqual(opened, 0)
        self.assertNotIn("CUDA_VISIBLE_DEVICES", env01)
        self.assertEqual(err.getvalue(), "")

        env12 = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "YSKN_DEVICES": "1,2"}
        det12 = self._asymmetric_det(env12)
        err2 = io.StringIO()
        with contextlib.redirect_stderr(err2):
            opened12 = ycli._visible_gpu(det12, 0, environ=env12, cuda_started=False)
        self.assertEqual(opened12, 1)
        self.assertNotIn("CUDA_VISIBLE_DEVICES", env12)
        self.assertEqual(err2.getvalue(), "")

        env10 = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "YSKN_DEVICES": "1,0"}
        det10 = self._asymmetric_det(env10)
        self.assertEqual(ycli._visible_gpu(det10, 0, environ=env10, cuda_started=False), 1)

    def test_visible_gpu_cuda_visible_devices_1_2_selects_first_visible(self):
        env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "1,2"}
        det = self._asymmetric_det(env)
        self.assertIsNotNone(det.gpu)
        self.assertEqual(det.gpu.index, 1)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            opened = ycli._visible_gpu(det, 0, environ=env, cuda_started=False)
        self.assertEqual(opened, 0)  # CUDA ordinal 0 maps to physical GPU 1
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "1,2")
        self.assertEqual(err.getvalue(), "")

    def test_asymmetric_tp2_5060ti_plus_4060_keeps_shead_and_fits_65k(self):
        env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "YSKN_DEVICES": "0,1"}
        r0 = _smi_line(0, "NVIDIA GeForce RTX 5060 Ti", "12.0", 16311, 777, "GPU-5060ti-0000")
        r1 = _smi_line(1, "NVIDIA GeForce RTX 4060", "8.9", 8188, 0, "GPU-4060eg-1111")
        det = G.detect(0, environ=env, gpus=G.parse(f"{r0}\n{r1}"))
        pack = _FakePack(FASTEST)

        ranks = G.tp_ranks(det, (0, 1), env)
        self.assertIsNotNone(ranks)
        self.assertEqual((ranks[0].free_mib, ranks[1].free_mib), (15534, 8188))

        plan = G.plan_context(pack, det, os_name="nt", environ=env)
        self.assertEqual(plan.max_ctx, 65536)
        self.assertNotIn("YSKN_BDR_SHEAD", plan.env)
        self.assertNotIn("YSKN_TP_HEAD_SHARD", plan.env)

        for ctx in (32768, 65536):
            pg = G.plan_given_context(pack, det, ctx, os_name="nt", environ=env)
            self.assertNotIn("YSKN_BDR_SHEAD", pg.env)
            self.assertNotIn("YSKN_TP_HEAD_SHARD", pg.env)
            self.assertIsNotNone(pg.room_mib)
            self.assertGreaterEqual(pg.room_mib, 0)

    def test_symmetric_12gb_x2_quality_still_drops_shead_when_rank0_tight(self):
        env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "YSKN_DEVICES": "0,1"}
        r0 = _smi_line(0, "NVIDIA GeForce RTX 3060", "8.6", 12288, 1200)
        r1 = _smi_line(1, "NVIDIA GeForce RTX 3060", "8.6", 12288, 1200)
        det = G.detect(0, environ=env, gpus=G.parse(f"{r0}\n{r1}"))
        pg = G.plan_given_context(_FakePack(QUALITY), det, 32768, os_name="nt", environ=env)
        self.assertEqual(pg.env.get("YSKN_BDR_SHEAD"), "0")
        self.assertEqual(pg.env.get("YSKN_TP_HEAD_SHARD"), "0")


# ---- 3. Issue #40: bench --draft / --no-draft & Server Default Temperature ------------------------------------------
class Issue40BenchDraftAndServerTempTests(unittest.TestCase):
    def test_cli_draft_and_no_draft_flags_across_subcommands(self):
        parser = ycli.build_parser()
        for sub in ("bench", "chat", "serve", "selfcheck"):
            a_off = parser.parse_args([sub, "--no-draft"])
            self.assertEqual(ycli._draft_mode_of(a_off), "off")
            a_on = parser.parse_args([sub, "--draft", "on"])
            self.assertEqual(ycli._draft_mode_of(a_on), "on")
            a_auto = parser.parse_args([sub, "--draft", "auto"])
            self.assertEqual(ycli._draft_mode_of(a_auto), "auto")
            a_conflict = parser.parse_args([sub, "--no-draft", "--draft", "on"])
            with self.assertRaises(YasakaniError):
                ycli._draft_mode_of(a_conflict)

    def test_qwen4_resolve_files_honors_no_draft(self):
        parser = ycli.build_parser()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "qwen4.yskn").write_bytes(b"YQK4" + b"\x00" * 16)
            (root / "qwen4.ple4").write_bytes(b"PLE4" + b"\x00" * 16)
            (root / "q4_dflash2_q8.yskn").write_bytes(b"Q4DF" + b"\x00" * 16)
            meta = {"files": {"weights": "qwen4.yskn", "ple4": "qwen4.ple4", "draft": "q4_dflash2_q8.yskn"}}

            info_default = ycli._qwen4_resolve_files(root, meta, parser.parse_args(["bench"]))
            self.assertIsNotNone(info_default["draft"])

            info_nodraft = ycli._qwen4_resolve_files(root, meta, parser.parse_args(["bench", "--no-draft"]))
            self.assertIsNone(info_nodraft["draft"])

            info_off = ycli._qwen4_resolve_files(root, meta, parser.parse_args(["bench", "--draft", "off"]))
            self.assertIsNone(info_off["draft"])

            with self.assertRaises(YasakaniError):
                ycli._qwen4_resolve_files(
                    root, meta, parser.parse_args(["bench", "--no-draft", "--dflash2", str(root / "q4_dflash2_q8.yskn")])
                )

    def test_server_default_temperature_alignment(self):
        # Qwen3.8 default stays 1.0
        cfg_q38 = S.ServerConfig(model_id="qwen3.8-27b")
        p_q38 = S.parse_chat_request({"messages": [{"role": "user", "content": "hi"}]}, cfg_q38)
        self.assertEqual(p_q38.temperature, 1.0)

        # Qwen4 default is 0.0 (enabling DFlash2 when client omits temperature or passes null)
        cfg_q4 = S.ServerConfig(model_id="qwen4-35b-a3b", qwen4=True)
        p_q4 = S.parse_chat_request({"messages": [{"role": "user", "content": "hi"}]}, cfg_q4)
        self.assertEqual(p_q4.temperature, 0.0)
        p_q4_null = S.parse_chat_request({"messages": [{"role": "user", "content": "hi"}], "temperature": None}, cfg_q4)
        self.assertEqual(p_q4_null.temperature, 0.0)
        p_q4_exp = S.parse_chat_request({"messages": [{"role": "user", "content": "hi"}], "temperature": 0.6}, cfg_q4)
        self.assertAlmostEqual(p_q4_exp.temperature, 0.6)


# ---- 4. Qwen4Error Inheritance & P1 Docstring -----------------------------------------------------------------------
class Qwen4ErrorAndPlanDocstringTests(unittest.TestCase):
    def test_qwen4_error_inherits_from_yasakani_error(self):
        self.assertTrue(issubclass(qnat.Qwen4Error, YasakaniError))
        self.assertTrue(issubclass(qplan.Qwen4PlanError, YasakaniError))
        with self.assertRaises(YasakaniError):
            raise qnat.Qwen4Error("native qwen4 error")

    def test_qwen4_gpu_plan_p1_docstring_matches_actual_profile(self):
        doc = qplan.__doc__ or ""
        self.assertIn("17.92 GiB", doc)
        self.assertIn("LNORD K=8 MoE + Q8_32 Dense/HC/Embed/Head", doc)
        self.assertNotIn("NVFP4 MoE", doc)
        self.assertNotIn("18.55 GiB", doc)


# ---- 5. Qwen4Runner Parity & Robustness -----------------------------------------------------------------------------
class Qwen4RunnerParityTests(unittest.TestCase):
    def _make_runner(self, eng):
        tok = _MiniQwen4Tokenizer()
        fmt = _MiniQwen4Formatter(tok)
        return qrun.Qwen4Runner(eng, fmt), tok

    def test_loop_guard_stops_answer_repetition_and_respects_disable(self):
        tok = _MiniQwen4Tokenizer()
        a_id, b_id = tok.tok_id("A"), tok.tok_id("B")
        # Repeat [A, B] far beyond RUN_ANSWER (1024)
        script = [a_id, b_id] * 700
        eng = _ScriptedQwen4Engine(script=script, max_ctx=4096)
        runner = qrun.Qwen4Runner(eng, _MiniQwen4Formatter(tok))

        out = []
        p_on = qrun.ChatParams(
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=1400,
            temperature=0.0,
            loop_guard=True,
            template_kwargs={"enable_thinking": False},
        )
        u_on = runner.run(p_on, lambda k, v: out.append((k, v)))
        self.assertIsNotNone(u_on.loop_guard)
        self.assertEqual(u_on.loop_guard["where"], "answer")
        self.assertEqual(u_on.loop_guard["kind"], "repeat")
        self.assertEqual(u_on.loop_guard["period"], 2)
        self.assertEqual(u_on.finish, "length")
        self.assertLess(u_on.completion_tokens, 1100)

        # Disabled loop_guard runs all the way to max_tokens
        eng2 = _ScriptedQwen4Engine(script=script, max_ctx=4096)
        runner2 = qrun.Qwen4Runner(eng2, _MiniQwen4Formatter(tok))
        p_off = qrun.ChatParams(
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=1200,
            temperature=0.0,
            loop_guard=False,
            template_kwargs={"enable_thinking": False},
        )
        u_off = runner2.run(p_off, lambda k, v: None)
        self.assertIsNone(u_off.loop_guard)
        self.assertEqual(u_off.completion_tokens, 1200)

    def test_loop_guard_cuts_reasoning_and_continues_answer(self):
        tok = _MiniQwen4Tokenizer()
        loop_id = tok.tok_id("loop")
        ans_id = tok.tok_id("answer")
        # Repeat inside <think> past RUN_REASONING (256), then produce answer after </think>
        for trunc_ok in (True, False):
            eng = _ScriptedQwen4Engine(
                script=[loop_id] * 400,
                post_think_script=[ans_id, qtok.IM_END_ID],
                max_ctx=4096,
                supports_draft=not trunc_ok,
                truncate_supported=trunc_ok,
            )
            runner = qrun.Qwen4Runner(eng, _MiniQwen4Formatter(tok))
            events = []
            p = qrun.ChatParams(
                messages=[{"role": "user", "content": "solve"}],
                max_tokens=600,
                temperature=0.0,
                loop_guard=True,
                template_kwargs={"enable_thinking": True},
            )
            u = runner.run(p, lambda k, v: events.append((k, v)))
            self.assertIsNotNone(u.loop_guard)
            self.assertEqual(u.loop_guard["where"], "reasoning")
            self.assertEqual(u.finish, "stop")
            reasoning = "".join(v for k, v in events if k == "reasoning")
            content = "".join(v for k, v in events if k == "content")
            self.assertIn(loopguard.NOTICE, reasoning)
            self.assertEqual(content, "answer")

    def test_cancel_cb_aborts_generation_promptly(self):
        tok = _MiniQwen4Tokenizer()
        a_id = tok.tok_id("A")
        eng = _ScriptedQwen4Engine(script=[a_id] * 200, max_ctx=1024)
        runner = qrun.Qwen4Runner(eng, _MiniQwen4Formatter(tok))
        self.assertTrue(runner.supports_cancel_cb)

        calls = {"n": 0}

        def gone():
            calls["n"] += 1
            return calls["n"] >= 6

        p = qrun.ChatParams(
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=100,
            temperature=0.0,
            template_kwargs={"enable_thinking": False},
        )
        u = runner.run(p, lambda k, v: None, cancel_cb=gone)
        self.assertEqual(u.finish, "stop")
        self.assertTrue(eng._cancelled)
        self.assertLess(u.completion_tokens, 10)

    def test_enable_thinking_false_normalization_across_request_shapes(self):
        cfg = S.ServerConfig(model_id="qwen4-35b-a3b", qwen4=True)
        eng = _ScriptedQwen4Engine()
        runner, _ = self._make_runner(eng)

        shapes = [
            {"messages": [{"role": "user", "content": "hi"}], "enable_thinking": False},
            {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"enable_thinking": False}},
            {"messages": [{"role": "user", "content": "hi"}], "enable_thinking": False, "chat_template_kwargs": {"enable_thinking": None}},
            {"messages": [{"role": "user", "content": "hi"}], "thinking": {"type": "disabled"}},
            {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"thinking": {"type": "disabled"}}},
        ]
        for body in shapes:
            params = S.parse_chat_request(body, cfg)
            _, in_reasoning = runner.prepare(params)
            self.assertFalse(in_reasoning, f"expected in_reasoning=False for {body!r}")

        # Explicit conflicts still raise RequestError
        with self.assertRaises(S.RequestError):
            p_bad = S.parse_chat_request(
                {"messages": [{"role": "user", "content": "hi"}], "enable_thinking": False, "reasoning_effort": "high"},
                cfg,
            )
            runner.prepare(p_bad)
        with self.assertRaises(S.RequestError):
            S.parse_chat_request(
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "chat_template_kwargs": {"enable_thinking": True, "thinking": {"type": "disabled"}},
                },
                cfg,
            )

    def test_qwen4_xml_tool_grammar_whitespace_and_empty_string_values(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "parameters": {
                        "type": "object",
                        "properties": {"q": {"type": "string"}, "tag": {"type": "string"}},
                        "required": ["q"],
                    },
                },
            }
        ]
        gram = qrun.Qwen4XmlToolGrammar(tools)
        valid_payloads = [
            "\n<function=search>\n<parameter=q>\nhello\n</parameter>\n</function>\n",
            "\n<function=search>\n<parameter=q>\n\n</parameter>\n</function>\n",
            "\n<function=search>\n<parameter=q>\n</parameter>\n</function>\n",
            "\n<function=search>\n<parameter=q>\n\"\"\n</parameter>\n</function>\n",
            " \t\n<function=search>\n\t<parameter=q>\nhello\tworld\n\t</parameter>\n\t</function>\n\t ",
            "<function=search>\n<parameter=q>\n\n</parameter>\n</function>",
        ]
        for payload in valid_payloads:
            st = gram.advance(gram.initial_state(), payload)
            self.assertIsNotNone(st, f"grammar rejected valid payload: {payload!r}")
            self.assertTrue(gram.is_accepting(st), f"grammar not accepting for: {payload!r}")

        # CR ('\r') must still be strictly rejected
        self.assertIsNone(gram.advance(gram.initial_state(), "\r<function=search>\n<parameter=q>\nx\n</parameter>\n</function>\n"))
        self.assertIsNone(gram.advance(gram.initial_state(), "\n<function=search>\n<parameter=q>\na\rb\n</parameter>\n</function>\n"))

        # Relaxed parser decodes whitespace-indented and empty-value payloads cleanly
        c1 = qrun._parse_qwen4_tool_call_relaxed(" \t\n<function=search>\n\t<parameter=q>\n</parameter>\n\t</function>\n", tools)
        self.assertEqual(c1, {"name": "search", "arguments": {"q": ""}})
        c2 = qrun._parse_qwen4_tool_call_relaxed("\n<function=search>\n<parameter=q>\n\n</parameter>\n</function>\n", tools)
        self.assertEqual(c2, {"name": "search", "arguments": {"q": ""}})

    def test_step_draft_stop_prefix_sync_prevents_leak_and_truncates_tail(self):
        tok = _MiniQwen4Tokenizer()
        t_hi = tok.tok_id("Hello ")
        t_st = tok.tok_id("ST")
        t_op = tok.tok_id("OP")
        t_l1 = tok.tok_id(" LEAK1")
        t_l2 = tok.tok_id(" LEAK2")

        # Case 1: Stop string splits across speculative rounds with extra unconsumed tail tokens in round 2
        eng = _ScriptedQwen4Engine(
            script=[t_hi],
            draft_batches=[
                [t_st],
                [t_op, t_l1, t_l2],
            ],
            supports_draft=True,
            draft_block_size=7,
            truncate_supported=True,
        )
        runner = qrun.Qwen4Runner(eng, _MiniQwen4Formatter(tok))
        chunks = []
        p = qrun.ChatParams(
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=32,
            temperature=0.0,
            stop=["STOP"],
            template_kwargs={"enable_thinking": False},
        )
        u = runner.run(p, lambda k, v: chunks.append((k, v)))
        text = "".join(v for k, v in chunks if k == "content")
        self.assertEqual(text, "Hello ")
        self.assertEqual(u.finish, "stop")
        self.assertEqual(u.completion_tokens, 3)  # Hello, ST, OP (never LEAK1 / LEAK2)
        self.assertTrue(eng.truncate_calls, "engine.truncate must sync unconsumed speculative tail tokens")
        self.assertNotIn(t_l1, eng._fed_ids)
        self.assertNotIn(t_l2, eng._fed_ids)

        # Case 2: Partial stop prefix followed by EOS must flush the partial prefix cleanly
        eng2 = _ScriptedQwen4Engine(
            script=[t_hi],
            draft_batches=[[t_st, qtok.IM_END_ID]],
            supports_draft=True,
            draft_block_size=7,
        )
        runner2 = qrun.Qwen4Runner(eng2, _MiniQwen4Formatter(tok))
        chunks2 = []
        u2 = runner2.run(p, lambda k, v: chunks2.append((k, v)))
        self.assertEqual("".join(v for k, v in chunks2 if k == "content"), "Hello ST")
        self.assertEqual(u2.finish, "stop")

        # Case 3: rem_budget == 1 must not invoke step_draft (uses single step cleanly)
        eng3 = _ScriptedQwen4Engine(
            script=[t_hi, t_st, t_l1],
            supports_draft=True,
            draft_block_size=7,
        )
        runner3 = qrun.Qwen4Runner(eng3, _MiniQwen4Formatter(tok))
        p2 = qrun.ChatParams(
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=2,
            temperature=0.0,
            template_kwargs={"enable_thinking": False},
        )
        u3 = runner3.run(p2, lambda k, v: None)
        self.assertEqual(u3.completion_tokens, 2)
        self.assertEqual(eng3.draft_calls, 0)
        self.assertEqual(eng3.step_calls, 1)

    def test_http_server_wires_cancel_cb_and_runner_sampling_defaults(self):
        tok = _MiniQwen4Tokenizer()
        a_id = tok.tok_id("answer")
        eng = _ScriptedQwen4Engine(script=[a_id, qtok.IM_END_ID], max_ctx=1024)
        runner = qrun.Qwen4Runner(eng, _MiniQwen4Formatter(tok))
        seen = {}
        orig_run = runner.run

        def spy_run(p, emit, prepared=None, eng=None, cancel_cb=None):
            seen["temperature"] = p.temperature
            seen["has_cancel_cb"] = callable(cancel_cb)
            return orig_run(p, emit, prepared=prepared, eng=eng, cancel_cb=cancel_cb)

        runner.run = spy_run  # type: ignore[assignment]
        # Notice qwen4=False on ServerConfig: server must still inherit runner.sampling_defaults!
        cfg = S.ServerConfig(host="127.0.0.1", port=0, model_id="qwen4-35b-a3b", qwen4=False)
        state = S.ApiState(cfg)
        state.runner = runner
        httpd = S.bind(state)
        port = httpd.server_address[1]
        cfg.port = port
        t = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            body = json.dumps({
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "enable_thinking": False,
                "max_tokens": 16,
            }).encode("utf-8")
            conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read()
            conn.close()
            self.assertEqual(resp.status, 200, raw)
            obj = json.loads(raw)
            self.assertEqual(obj["choices"][0]["message"]["content"], "answer")
            self.assertEqual(seen.get("temperature"), 0.0)
            self.assertTrue(seen.get("has_cancel_cb"))
        finally:
            httpd.shutdown()
            httpd.server_close()


# ---- 6. CLI Vision Auto-Unload Plan & Relative yasakani.json Paths --------------------------------------------------
class CliVisionVramAndRelativeSidecarTests(unittest.TestCase):
    def test_qwen4_plan_auto_unload_vision_avoids_double_deduction(self):
        # 16 GB card (RTX 5060 Ti, 15.93 GiB free = 16311 MiB) with v2 P3 (14.59 GiB) + DFlash2 Q8 + Vision Q8 on-demand
        p_resident = qplan.plan_qwen4(
            vram_total_mib=16311,
            vram_free_mib=16311,
            ram_total_mib=65536,
            ram_avail_mib=49152,
            profile="P3",
            max_ctx=32768,
            kv_mode="rotg4",
            ple_mode="q4_pinned",
            drafter="dflash2_q8",
            vision="q8",
            vision_auto_unload=False,
            os_name="nt",
        )
        p_autounload = qplan.plan_qwen4(
            vram_total_mib=16311,
            vram_free_mib=16311,
            ram_total_mib=65536,
            ram_avail_mib=49152,
            profile="P3",
            max_ctx=32768,
            kv_mode="rotg4",
            ple_mode="q4_pinned",
            drafter="dflash2_q8",
            vision="q8",
            vision_auto_unload=True,
            os_name="nt",
        )
        self.assertTrue(p_autounload.vision)
        self.assertLess(p_autounload.estimated_vram_gib, p_resident.estimated_vram_gib)
        self.assertAlmostEqual(p_resident.addon_gib - p_autounload.addon_gib, qplan.VISION_Q8_VRAM_GIB, places=2)
        self.assertFalse(any("warning:" in n for n in p_autounload.notes))

        # Verify cli._qwen4_plan uses vision_auto_unload=True while preserving plan.vision == True
        parser = ycli.build_parser()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            w = root / "qwen4-35b-a3b-quality-16gb.yskn"
            pl = root / "qwen4.ple4"
            df = root / "q4_dflash2_q8.yskn"
            vi = root / "qwen4_vision_q8.yskn"
            w.write_bytes(b"YQK4" + b"\x00" * 16)
            pl.write_bytes(b"PLE4" + b"\x00" * 16)
            df.write_bytes(b"Q4DF" + b"\x00" * 16)
            vi.write_bytes(b"YQV4" + b"\x00" * 16)
            meta = {"profile": "P3", "files": {"weights": w.name, "ple4": pl.name, "draft": df.name, "vision": vi.name}}
            info = ycli._qwen4_resolve_files(root, meta, parser.parse_args(["serve"]))
            fake_det = mock.MagicMock()
            fake_det.worst.return_value = types.SimpleNamespace(total_mib=16311, free_mib=16311)
            fake_ram = types.SimpleNamespace(total_mib=65536, available_mib=49152)
            with mock.patch.object(qplan, "detect_host_ram", return_value=fake_ram):
                plan, _, _, _ = ycli._qwen4_plan(info, parser.parse_args(["serve", "--ple-mode", "q4_pinned"]), det=fake_det)
            self.assertTrue(plan.vision)
            self.assertAlmostEqual(plan.addon_gib, qplan.DFLASH2_VRAM_GIB["q8"], places=2)

    def test_qwen4_relative_sidecar_paths_in_yasakani_json(self):
        parser = ycli.build_parser()
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            shared = base / "qwen4_shared"
            model_dir = base / "models" / "qwen4-16gb"
            shared.mkdir(parents=True)
            model_dir.mkdir(parents=True)

            w_data = b"YQK4weights"
            ple_data = b"PLE4table"
            df_data = b"Q4DFdraft"
            vi_data = b"YQV4vision"
            tok_data = b"tiktoken-bytes"

            (model_dir / "qwen4.yskn").write_bytes(w_data)
            (shared / "qwen4.ple4").write_bytes(ple_data)
            (shared / "q4_dflash2_q8.yskn").write_bytes(df_data)
            (shared / "qwen4_vision_q8.yskn").write_bytes(vi_data)
            (shared / "tiktoken.model").write_bytes(tok_data)

            meta = {
                "architecture": "qwen4_moe",
                "model_id": "qwen4-35b-a3b-balanced-16gb",
                "files": {
                    "weights": "qwen4.yskn",
                    "ple4": "../../qwen4_shared/qwen4.ple4",
                    "draft": "../../qwen4_shared/q4_dflash2_q8.yskn",
                    "vision": "../../qwen4_shared/qwen4_vision_q8.yskn",
                    "tokenizer": "../../qwen4_shared/tiktoken.model",
                },
                "sha256": {
                    "qwen4.yskn": hashlib.sha256(w_data).hexdigest(),
                    "../../qwen4_shared/qwen4.ple4": hashlib.sha256(ple_data).hexdigest(),
                    "../../qwen4_shared/q4_dflash2_q8.yskn": hashlib.sha256(df_data).hexdigest(),
                    "../../qwen4_shared/qwen4_vision_q8.yskn": hashlib.sha256(vi_data).hexdigest(),
                },
            }
            (model_dir / "yasakani.json").write_text(json.dumps(meta), encoding="utf-8")

            info = ycli._qwen4_resolve_files(model_dir, meta, parser.parse_args(["serve"]))
            self.assertEqual(info["weights"], (model_dir / "qwen4.yskn").resolve())
            self.assertEqual(info["ple_by_suffix"][".ple4"], (shared / "qwen4.ple4").resolve())
            self.assertEqual(info["draft"], (shared / "q4_dflash2_q8.yskn").resolve())
            self.assertEqual(info["vision"], (shared / "qwen4_vision_q8.yskn").resolve())
            self.assertEqual(info["tokenizer"], (shared / "tiktoken.model").resolve())

            args_v = parser.parse_args(["verify", "--model-dir", str(model_dir)])
            fn_v = ycli._qwen4_command(args_v)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = fn_v(args_v)
            self.assertEqual(rc, 0, buf.getvalue())
            self.assertIn("all files match.", buf.getvalue())


# ---- 7. DeepSeek Harness Fixes --------------------------------------------------------------------------------------
@unittest.skipUnless(HARNESS_PY.is_file(), "harness/harness_files/harness.py not found")
class HarnessFixesTests(unittest.TestCase):
    def test_max_body_compaction_npm_direct_and_yaml_escaping(self):
        H = _load_harness()
        self.assertEqual(H.MAX_BODY, 64 * 1024 * 1024)
        self.assertEqual(H.MAX_RELAY_BODY, 64 * 1024 * 1024)
        self.assertGreaterEqual(H.COMPACT_HEADROOM_CTX_LIMIT, 104_000)
        for ctx in (32768, 65536, 104000):
            hr = H.calc_compact_headroom(ctx, H.calc_max_output(ctx))
            self.assertLess(hr, H.COMPACT_HEADROOM)

        # Windows direct [node_exe, npm-cli.js] invocation + safe fallback
        with tempfile.TemporaryDirectory() as td:
            node_dir = Path(td) / "node dir with spaces"
            cli_js = node_dir / "node_modules" / "npm" / "bin" / "npm-cli.js"
            cli_js.parent.mkdir(parents=True)
            node_exe = node_dir / "node.exe"
            node_exe.write_bytes(b"")
            cli_js.write_text("// npm", encoding="utf-8")
            cmd = H.npm_command(str(node_exe))
            self.assertEqual(cmd, [str(node_exe), str(cli_js)])

            # Fallback when npm-cli.js does not exist anywhere
            cli_js.unlink()
            with mock.patch.object(H.shutil, "which", return_value=r"C:\npm\npm.cmd"):
                with mock.patch.object(H.sys, "platform", "win32"):
                    fb = H.npm_command(str(node_exe))
                    self.assertEqual(fb, ["cmd", "/c", r"C:\npm\npm.cmd"])

        # Safe YAML scalar escaping via json.dumps
        self.assertEqual(H.yaml_safe_scalar("inkling-2-mini-quality"), "inkling-2-mini-quality")
        tricky = 'tool: "bad"\n#inject'
        escaped = H.yaml_safe_scalar(tricky)
        self.assertEqual(escaped, json.dumps(tricky, ensure_ascii=False))
        self.assertEqual(json.loads(escaped), tricky)


if __name__ == "__main__":
    unittest.main()
