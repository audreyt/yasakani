# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Unit tests for optional Looped Qwen3.8-27B adapter resolution, CLI wiring and server metadata."""
from __future__ import annotations

import hashlib
import http.client
import importlib.util
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from yasakani import cli, loop_adapter
from yasakani._native import YasakaniError
from yasakani.runtime import RuntimeProfile, lib_has_loop
from yasakani.server import ApiState, ServerConfig, model_json


class TestLoopAdapterHelpers(unittest.TestCase):
    def test_parse_passes_and_omega_defaults(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("YASAKANI_LOOP", None)
            os.environ.pop("YASAKANI_LOOP_OMEGA", None)
            self.assertEqual(loop_adapter.parse_loop_passes(None), 1)
            self.assertEqual(loop_adapter.parse_loop_passes(2), 2)
            self.assertEqual(loop_adapter.parse_loop_passes(3), 3)
            self.assertEqual(loop_adapter.parse_loop_omega(None, 2), 0.0)
            self.assertAlmostEqual(loop_adapter.parse_loop_omega(None, 3), 0.15)
            self.assertAlmostEqual(loop_adapter.parse_loop_omega(0.25, 2), 0.25)

        with self.assertRaises(YasakaniError):
            loop_adapter.parse_loop_passes(0)
        with self.assertRaises(YasakaniError):
            loop_adapter.parse_loop_passes(9)
        with self.assertRaises(YasakaniError):
            loop_adapter.parse_loop_passes("bad")
        with self.assertRaises(YasakaniError):
            loop_adapter.parse_loop_omega(1.5, 3)
        with self.assertRaises(YasakaniError):
            loop_adapter.parse_loop_omega(float("nan"), 3)

    def test_env_overrides(self):
        self.assertEqual(loop_adapter.loop_env_overrides(1, None, None), {})
        with self.assertRaises(YasakaniError):
            loop_adapter.loop_env_overrides(2, None, None)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ckpt_200.safetensors"
            p.write_bytes(b"stub")
            env = loop_adapter.loop_env_overrides(3, None, p, think_only=True)
            self.assertEqual(env["YSKN_LOOP_ADAPTER"], str(p.resolve()))
            self.assertEqual(env["YSKN_LOOP_PASSES"], "3")
            self.assertEqual(env["YSKN_LOOP_OMEGA"], "0.1500")
            self.assertEqual(env["YSKN_LOOP_THINK_ONLY"], "1")
            env2 = loop_adapter.loop_env_overrides(2, 0.0, p, think_only=False)
            self.assertEqual(env2["YSKN_LOOP_THINK_ONLY"], "0")

    def test_resolve_local_model_dir_and_cache_sha256(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            local = root / "custom.safetensors"
            local.write_bytes(b"data")
            got = loop_adapter.resolve_loop_adapter(str(local))
            self.assertEqual(got, local.resolve())

            with self.assertRaises(YasakaniError):
                loop_adapter.resolve_loop_adapter(str(root / "missing.safetensors"))
            bad_ext = root / "bad.bin"
            bad_ext.write_bytes(b"x")
            with self.assertRaises(YasakaniError):
                loop_adapter.resolve_loop_adapter(str(bad_ext))

            # Model dir lookup
            mdir = root / "model"
            (mdir / "loop_adapter").mkdir(parents=True)
            in_pack = mdir / "loop_adapter" / loop_adapter.DEFAULT_LOOP_FILENAME
            in_pack.write_bytes(b"pack")
            got2 = loop_adapter.resolve_loop_adapter(None, model_dir=mdir, cache_dir=root / "c")
            self.assertEqual(got2, in_pack.resolve())

            # Cache SHA-256 verification (corrupt rejected, valid accepted)
            cdir = root / "cache"
            cdir.mkdir()
            cached = cdir / loop_adapter.DEFAULT_LOOP_FILENAME
            payload = b"valid-cached-adapter"
            good_sha = hashlib.sha256(payload).hexdigest()
            cached.write_bytes(b"corrupted")
            with mock.patch.object(loop_adapter, "DEFAULT_LOOP_SHA256", good_sha):
                with self.assertRaises(YasakaniError):
                    loop_adapter.resolve_loop_adapter(None, cache_dir=cdir)
                cached.write_bytes(payload)
                self.assertEqual(loop_adapter.resolve_loop_adapter(None, cache_dir=cdir), cached.resolve())

            # Missing everywhere raises helpful offline instruction
            with self.assertRaises(YasakaniError) as ctx:
                loop_adapter.resolve_loop_adapter(None, cache_dir=root / "empty")
            self.assertIn("huggingface.co", str(ctx.exception))

    def test_lib_has_loop_and_server_metadata(self):
        self.assertTrue(lib_has_loop(SimpleNamespace(build_info=lambda: "cuda=13020;wide=1;loop=1")))
        self.assertFalse(lib_has_loop(SimpleNamespace(build_info=lambda: "cuda=13020;wide=1")))

        cfg = ServerConfig(model_id="qwen3.8-27b")
        st = ApiState(cfg)
        m1 = model_json(st)
        self.assertNotIn("loop_passes", m1)
        cfg.loop_passes = 3
        cfg.loop_omega = 0.15
        cfg.loop_think_only = True
        m3 = model_json(st)
        self.assertEqual(m3["loop_passes"], 3)
        self.assertAlmostEqual(m3["loop_omega"], 0.15)
        self.assertTrue(m3["loop_think_only"])

    def test_cli_parses_loop_flags(self):
        p = cli.build_parser()
        for sub in ("serve", "chat", "bench"):
            ns = p.parse_args([sub, "--loop", "3", "--loop-omega", "0.15", "--loop-all-tokens"])
            self.assertEqual(ns.loop, 3)
            self.assertAlmostEqual(ns.loop_omega, 0.15)
            self.assertTrue(ns.loop_all_tokens)

    def test_runtime_profile_passes_loop_think_env(self):
        pack = SimpleNamespace(is_hf_inkling2=False, arch="qwen3_5", draft_head=None, kv_profile=None)
        with mock.patch.dict(os.environ, {"YSKN_LOOP_THINK_ONLY": "1", "YSKN_LOOP_PASSES": "3"}, clear=False):
            prof = RuntimeProfile.default(pack)
        self.assertEqual(prof.env.get("YSKN_LOOP_THINK_ONLY"), "1")
        self.assertEqual(prof.env.get("YSKN_LOOP_PASSES"), "3")


def _load_quickstart():
    repo_root = Path(__file__).resolve().parents[2]
    qs_path = repo_root / "quickstart" / "quickstart.py"
    spec = importlib.util.spec_from_file_location("yasakani_quickstart_loop_test", qs_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod, repo_root


class TestQuickstartLoopWeb(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qs, cls.repo_root = _load_quickstart()

    def test_parse_args_loop_and_path(self):
        ns = self.qs.parse_args(["--loop", "3"])
        self.assertEqual(ns.loop, 3)
        self.assertEqual(self.qs.parse_args(["--loop", "2"]).loop, 2)
        self.assertEqual(self.qs.parse_args([]).loop, None)
        with tempfile.TemporaryDirectory() as td:
            self.assertFalse(self.qs.loop_adapter_ready(td))
            p = Path(self.qs.loop_adapter_path(td))
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"stub")
            self.assertTrue(self.qs.loop_adapter_ready(td))

    def test_ensure_loop_adapter_sha256(self):
        qs = self.qs
        ui = qs.Ui("en")
        payload = b"mock-looped-qwen-adapter-bytes"
        good_sha = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as td:
            calls = []

            def fake_fetch_bad(url, dst, *_a, **_kw):
                calls.append(url)
                Path(dst).write_bytes(b"corrupted-bytes" if dst.endswith(".safetensors") else b"{}")

            def fake_fetch_good(url, dst, *_a, **_kw):
                calls.append(url)
                Path(dst).write_bytes(payload if dst.endswith(".safetensors") else b'{"ok":true}')

            with mock.patch.object(qs, "LOOP_SHA256", good_sha):
                path_bad, ok_bad = qs.ensure_loop_adapter(ui, td, fetch=fake_fetch_bad)
                self.assertFalse(ok_bad)
                self.assertIsNone(path_bad)
                self.assertFalse(qs.loop_adapter_ready(td))

                calls.clear()
                got, ok_good = qs.ensure_loop_adapter(ui, td, fetch=fake_fetch_good)
                self.assertTrue(ok_good)
                self.assertTrue(os.path.isfile(got))
                self.assertTrue(qs.loop_adapter_ready(td))
                self.assertEqual(len(calls), 2)  # meta + weights

                # Second call is a no-op (already verified)
                calls.clear()
                got2, ok2 = qs.ensure_loop_adapter(ui, td, fetch=fake_fetch_good)
                self.assertTrue(ok2)
                self.assertEqual(got2, got)
                self.assertEqual(calls, [])

    def test_web_handler_loop_config_status_and_switch(self):
        qs = self.qs
        port = qs.pick_port(18910)
        ctrl = qs.ControlRequest()
        sess = qs.WebSession("quality", installed=("quality", "gemma4"), available=("quality", "gemma4"),
                             loop_passes=1, loop_installed=False)
        handler = qs.make_web_handler(b"<html></html>", {"lang": "ja", "model": "quality"},
                                      engine_port=None, web_port=port, control=ctrl, session=sess)
        srv = qs.LocalServer(("127.0.0.1", port), handler)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            host = f"127.0.0.1:{port}"
            origin = f"http://{host}"
            code, cfg, _ = qs.get_json(port, "/webchat/config", headers={"Host": host})
            self.assertEqual(code, 200)
            self.assertEqual(cfg["loop_passes"], 1)
            self.assertFalse(cfg["loop_installed"])
            self.assertTrue(cfg["loop_supported"])
            tok = cfg["control_token"]
            self.assertTrue(tok)

            code, st, _ = qs.get_json(port, "/webchat/status", headers={"Host": host})
            self.assertEqual(code, 200)
            self.assertNotIn("loop_passes", st)

            def post_switch(payload):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                try:
                    raw = json.dumps(payload).encode("utf-8")
                    conn.request("POST", "/webchat/switch_model", body=raw, headers={
                        "Host": host, "Origin": origin, "Content-Type": "application/json",
                        "Content-Length": str(len(raw)), qs.ControlRequest.HEADER: tok,
                    })
                    r = conn.getresponse()
                    return r.status, json.loads(r.read() or b"{}")
                finally:
                    conn.close()

            # Same model + same loop -> 409 (token stays valid)
            code, _ = post_switch({"model": "quality", "loop": 1})
            self.assertEqual(code, 409)
            # Invalid loop value -> 400
            code, _ = post_switch({"model": "quality", "loop": 9})
            self.assertEqual(code, 400)
            # Unsupported model for loop > 1 -> 400
            code, _ = post_switch({"model": "gemma4", "loop": 3})
            self.assertEqual(code, 400)
            # Valid same-model loop upgrade -> 202
            code, body = post_switch({"model": "quality", "loop": 3})
            self.assertEqual(code, 202)
            self.assertEqual(body["model"], "quality")
            self.assertEqual(body["loop"], 3)
            self.assertTrue(ctrl.event.wait(5), "switch was not handed to the launcher")
            self.assertEqual(ctrl.action, "switch")
            self.assertEqual(ctrl.model, "quality")
            self.assertEqual(ctrl.loop_passes, 3)

            # Session with loop_passes=3 reports it in /webchat/status
            sess.loop_passes = 3
            sess.leaving = None
            code, st3, _ = qs.get_json(port, "/webchat/status", headers={"Host": host})
            self.assertEqual(code, 200)
            self.assertEqual(st3.get("loop_passes"), 3)
        finally:
            srv.shutdown()
            srv.server_close()
            srv.close_connections()
            th.join(timeout=3)

    def test_chat_html_has_loop_controls(self):
        html = (self.repo_root / "quickstart" / "chat.html").read_text(encoding="utf-8")
        for needle in ("wrap_loop", "loop_sel", "row_loop", "loop_btns", "switchLoopMode", "switchLoop",
                       "lp_hint_dl", "lp_hint_ok", "loop_tag"):
            self.assertIn(needle, html)


if __name__ == "__main__":
    unittest.main()
