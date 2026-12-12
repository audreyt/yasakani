# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Regression tests for harness.py, START_HARNESS.cmd, HARNESS_README.txt, and Switchboard (CPU-only)."""
from __future__ import annotations

import http.client
import importlib.util
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
HARNESS_DIR = REPO_ROOT / "harness"
HARNESS_PY = HARNESS_DIR / "harness_files" / "harness.py"
START_CMD = HARNESS_DIR / "START_HARNESS.cmd"
README_TXT = HARNESS_DIR / "HARNESS_README.txt"
REAL_DSH_DIR = Path(r"D:\work_12gb\dsh_v041\harness\dsh")


def _load_harness():
    spec = importlib.util.spec_from_file_location("yasakani_harness_under_test", str(HARNESS_PY))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


H = _load_harness()


class _FakeProc:
    def __init__(self, pid=999999):
        self.pid = pid
        self.rc = None
        self.terminated = False
        self.killed = False

    def poll(self):
        return self.rc

    def terminate(self):
        self.terminated = True
        self.rc = 0

    def kill(self):
        self.killed = True
        self.rc = -9

    def wait(self, timeout=None):
        return self.rc


def _make_mock_backend(handler_cls):
    port = H.pick_port(29600)
    srv = ThreadingHTTPServer(("127.0.0.1", port), handler_cls)
    srv.daemon_threads = True
    t = threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True)
    t.start()
    return port, srv


class PackagingAndMetadataTests(unittest.TestCase):
    def test_version_and_disabled_plugins(self):
        self.assertEqual(H.HARNESS_VERSION, "0.7.4")
        for pid in (
            "session-title-llm",
            "otel",
            "session-telemetry-otel",
            "desktop-product-telemetry",
            "product-analytics",
            "message-feedback",
            "ui-message-feedback",
            "command-feedback",
            "session-log-deepseek",
            "ui-settings-session-log",
            "plugin-package-inventory-deepseek",
            "ui-settings-account",
            "account-controller",
            "deepseek-account",
            "llm-deepseek",
            "llm-deepseek-account",
            "web-search-deepseek",
            "web-deepseek-api",
            "ui-settings-web-search",
            "ui-plugin-manager",
            "plugin-manager",
        ):
            self.assertIn("- id: %s\n  disabled: true" % pid, H.PATCH)

    def test_start_harness_cmd_ascii_crlf_and_flags(self):
        raw = START_CMD.read_bytes()
        txt = raw.decode("ascii")
        self.assertIn(b"\r\n", raw)
        self.assertNotIn(b"\n", raw.replace(b"\r\n", b""), "START_HARNESS.cmd must use CRLF only")
        self.assertNotIn('cd /d "%~dp0"', txt)
        self.assertIn('%PY% -X utf8 "%~dp0harness_files\\harness.py" %*', txt)
        self.assertIn('if not "%RC%"=="0" pause', txt)

    def test_harness_readme_updated_to_063(self):
        txt = README_TXT.read_text(encoding="utf-8")
        self.assertIn("YASAKANI harness 0.7.4", txt)
        self.assertIn("yasakani-quickstart-0.7.4.zip", txt)
        self.assertNotIn("0.5.2", txt)
        self.assertIn("Qwen4-35B-A3B", txt)
        self.assertIn("yskn_qwen4.dll", txt)
        self.assertIn("compaction-basic", txt)
        self.assertIn("yasakani_workspace", txt)
        self.assertIn("web_search", txt)


class NodeAndNpmTests(unittest.TestCase):
    def test_npm_command_prefers_npm_cli_js_with_spaces_in_path(self):
        with tempfile.TemporaryDirectory(prefix="yskn space node ") as td:
            node = os.path.join(td, "node.exe")
            cli = os.path.join(td, "node_modules", "npm", "bin", "npm-cli.js")
            os.makedirs(os.path.dirname(cli), exist_ok=True)
            Path(node).write_bytes(b"")
            Path(cli).write_text("// npm", encoding="utf-8")
            cmd = H.npm_command(node)
            self.assertEqual(cmd, [node, cli])

    def test_npm_command_finds_npm_cli_js_next_to_which_npm(self):
        with tempfile.TemporaryDirectory(prefix="yskn space npm ") as td:
            node_dir = os.path.join(td, "own node")
            npm_dir = os.path.join(td, "sys npm")
            os.makedirs(node_dir, exist_ok=True)
            cli = os.path.join(npm_dir, "node_modules", "npm", "bin", "npm-cli.js")
            os.makedirs(os.path.dirname(cli), exist_ok=True)
            node = os.path.join(node_dir, "node.exe")
            npm_cmd = os.path.join(npm_dir, "npm.cmd")
            Path(node).write_bytes(b"")
            Path(npm_cmd).write_text("@echo off\r\n", encoding="utf-8")
            Path(cli).write_text("// npm", encoding="utf-8")
            with mock.patch.object(H.shutil, "which", return_value=npm_cmd):
                cmd = H.npm_command(node)
            self.assertEqual(cmd, [node, cli])

    def test_install_dsh_prepends_node_dir_to_path(self):
        with tempfile.TemporaryDirectory(prefix="yskn_inst_") as td:
            here = os.path.join(td, "here")
            hdir = os.path.join(td, "harness")
            dsh_dir = os.path.join(hdir, "dsh")
            node_dir = os.path.join(td, "node24")
            os.makedirs(here, exist_ok=True)
            os.makedirs(os.path.join(node_dir, "node_modules", "npm", "bin"), exist_ok=True)
            Path(here, "dsh.package.json").write_text("{}", encoding="utf-8")
            Path(here, "dsh.package-lock.json").write_text("{}", encoding="utf-8")
            node = os.path.join(node_dir, "node.exe")
            Path(node).write_bytes(b"")
            Path(node_dir, "node_modules", "npm", "bin", "npm-cli.js").write_text("", encoding="utf-8")
            log_path = os.path.join(td, "install.txt")
            captured = {}

            def fake_popen(cmd, **kw):
                captured["cmd"] = cmd
                captured["env"] = kw.get("env")
                p = _FakeProc()
                p.rc = 0
                return p

            with mock.patch.object(H.subprocess, "Popen", side_effect=fake_popen):
                ok = H.install_dsh(H.Ui("en"), here, hdir, dsh_dir, node, True, log_path)
            self.assertTrue(ok)
            path_entries = captured["env"]["PATH"].split(os.pathsep)
            self.assertEqual(os.path.normcase(path_entries[0]), os.path.normcase(os.path.abspath(node_dir)))


class CompactionAndWorkspaceTests(unittest.TestCase):
    def test_compaction_headroom_satisfies_dsh_resolve_compact_spec(self):
        for ctx in (8192, 16384, 32768, 65536, 104025, 104026, 131072, 262144, 1048576):
            mo = H.calc_max_output(ctx)
            hr = H.calc_compact_headroom(ctx, mo)
            msg_budget = ctx - mo
            pressure_budget = msg_budget - hr
            threshold = min(int(ctx * 0.8), pressure_budget)
            retain = int(msg_budget * 0.16)
            self.assertGreater(msg_budget, 0, f"ctx={ctx}")
            self.assertGreater(pressure_budget, 0, f"ctx={ctx}")
            self.assertLess(retain, threshold, f"ctx={ctx}, retain={retain}, threshold={threshold}")
            if ctx > 104025:
                self.assertEqual(hr, H.COMPACT_HEADROOM)
            else:
                self.assertLess(hr, H.COMPACT_HEADROOM)

    def test_build_compaction_patch_hits_host_and_presets(self):
        with tempfile.TemporaryDirectory(prefix="yskn_cmp_") as td:
            presets = Path(td) / "node_modules" / "@deepseek-ai" / "dsh-web-app" / "presets"
            presets.mkdir(parents=True)
            for name in ("standard", "ptc", "minimal", "cordis"):
                (presets / f"{name}.patch.yml").write_text(
                    f"- insert:\n"
                    f"    - id: preset-{name}\n"
                    f"      name: '@deepseek-ai/dsh-agent-preset'\n"
                    f"      config:\n"
                    f"        id: {name}\n"
                    f"        plugins:\n"
                    f"          - id: compaction\n"
                    f"            name: cordis:group\n"
                    f"            group: true\n"
                    f"            config:\n"
                    f"              - id: compaction-basic\n"
                    f"                name: '@deepseek-ai/dsh-compaction-basic'\n",
                    encoding="utf-8",
                )
            listed = [
                ("qwen3.8-27b-quality", "Quality", td, 262144, H.calc_max_output(262144)),
                ("inkling-2-mini-quality", "Inkling", td, 32768, H.calc_max_output(32768)),
                ("gemma-4-31b-it-3bit", "Gemma4", td, 65536, H.calc_max_output(65536)),
            ]
            patch = H.build_compaction_patch(listed, dsh_dir=td)
            self.assertIn("- id: compaction-basic\n  config:\n    headroomTokens: 65536", patch)
            self.assertIn("model: inkling-2-mini-quality\n        headroomTokens: 8192", patch)
            self.assertIn("model: gemma-4-31b-it-3bit\n        headroomTokens: 16384", patch)
            for name in ("standard", "ptc", "minimal", "cordis"):
                self.assertIn(f"- id: preset-{name}\n", patch)

            # Large contexts only -> no compaction override needed
            large_only = [("qwen3.8-27b-quality", "Quality", td, 262144, H.calc_max_output(262144))]
            self.assertEqual(H.build_compaction_patch(large_only, dsh_dir=td), "")

    def test_real_dsh_dump_config_accepts_full_patch(self):
        node = shutil.which("node")
        bin_js = REAL_DSH_DIR / "node_modules" / "@deepseek-ai" / "dsh" / "lib" / "bin.js"
        if not (node and bin_js.is_file()):
            self.skipTest("local DSH installation not available for dump-config check")
        with tempfile.TemporaryDirectory(prefix="yskn_dsh_dump_") as td:
            listed = [
                ("inkling-2-mini-quality", "Inkling-2 Mini (YASAKANI)", td, 32768, H.calc_max_output(32768)),
                ("qwen4-35b-a3b-quality-16gb", "Qwen4-35B-A3B (YASAKANI)", td, 262144, H.calc_max_output(262144)),
            ]
            patch_txt = H.PATCH.format(
                engine_port=28765,
                model_id="inkling-2-mini-quality",
                models="".join(
                    H.MODEL_ENTRY.format(id=i, name=nm, context=ctx, max_output=mo, inputs="              - text\n")
                    for i, nm, _f, ctx, mo in listed
                ),
                reasoning="        reasoning: high\n",
                effort="    reasoningEffort: high\n",
                documents=td.replace("'", "''"),
            ) + H.build_compaction_patch(listed, dsh_dir=str(REAL_DSH_DIR))
            patch_path = os.path.join(td, "yasakani.patch.yml")
            Path(patch_path).write_text(patch_txt, encoding="utf-8", newline="\n")
            env = dict(os.environ)
            env["DSH_HOME"] = os.path.join(td, "dsh_home")
            env["DSH_TELEMETRY_DISABLED"] = "1"
            r = subprocess.run(
                [node, str(bin_js), "--profile", "web", "--patch", patch_path, "--dump-config"],
                env=env, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(r.stderr.strip(), "", f"unexpected Cordis patch warnings: {r.stderr}")
            self.assertIn("- id: ui-plugin-manager", r.stdout)
            self.assertIn("- id: plugin-manager", r.stdout)
            # Every active preset received our modelPolicies for inkling2
            self.assertGreaterEqual(r.stdout.count("model: inkling-2-mini-quality"), 5)

    def test_default_workspace_dir_and_migration(self):
        with tempfile.TemporaryDirectory(prefix="yskn_ws_") as td:
            hdir = os.path.join(td, "harness")
            # Explicit --workspace always wins
            self.assertEqual(
                H.default_workspace_dir(hdir, explicit_workspace=os.path.join(td, "custom"), harness_dir_explicit=False),
                os.path.abspath(os.path.join(td, "custom")),
            )
            # Isolated --harness-dir stays inside hdir/workspace
            self.assertEqual(
                H.default_workspace_dir(hdir, explicit_workspace=None, harness_dir_explicit=True),
                os.path.join(hdir, "workspace"),
            )
            # Windows with ASCII home uses ~/yasakani_workspace
            with mock.patch.object(H.sys, "platform", "win32"), mock.patch.object(H.Path, "home", return_value=Path(td)):
                self.assertEqual(
                    H.default_workspace_dir(hdir, explicit_workspace=None, harness_dir_explicit=False),
                    os.path.abspath(os.path.join(td, "yasakani_workspace")),
                )
            # Windows with non-ASCII home falls back to hdir/workspace
            with mock.patch.object(H.sys, "platform", "win32"), mock.patch.object(H.Path, "home", return_value=Path(r"C:\Users\太郎")):
                self.assertEqual(
                    H.default_workspace_dir(hdir, explicit_workspace=None, harness_dir_explicit=False),
                    os.path.join(hdir, "workspace"),
                )

            # Workspace migration
            dsh_home = os.path.join(hdir, "home")
            old_ws = os.path.join(hdir, "workspace")
            new_ws = os.path.join(td, "new_ws")
            os.makedirs(os.path.join(dsh_home, "storages"), exist_ok=True)
            os.makedirs(os.path.join(old_ws, "proj"), exist_ok=True)
            Path(old_ws, "proj", "hello.txt").write_text("hi", encoding="utf-8")
            ws_json = Path(dsh_home, "storages", "workspace.json")
            ws_json.write_text(json.dumps({
                "tables": {
                    "workspaces": {
                        "w1": {"path": os.path.join(old_ws, "proj")},
                        "w2": {"path": r"C:\other\keep"},
                    }
                }
            }), encoding="utf-8")
            self.assertTrue(H.migrate_workspace_storage(dsh_home, old_ws, new_ws))
            migrated = json.loads(ws_json.read_text(encoding="utf-8"))
            self.assertEqual(migrated["tables"]["workspaces"]["w1"]["path"], os.path.join(new_ws, "proj"))
            self.assertEqual(migrated["tables"]["workspaces"]["w2"]["path"], r"C:\other\keep")
            self.assertEqual(Path(new_ws, "proj", "hello.txt").read_text(encoding="utf-8"), "hi")


class Qwen4ContextAndLoopTests(unittest.TestCase):
    def test_qwen4_detection_dll_and_vision(self):
        with tempfile.TemporaryDirectory(prefix="yskn_q4_") as td:
            eng = Path(td) / "engine"
            eng.mkdir()
            (eng / "yskn.dll").write_bytes(b"MAIN")
            (eng / "yskn_qwen4.dll").write_bytes(b"Q4")

            # Folder detected by YQK4 magic without yasakani.json
            q4_magic = Path(td) / "models" / "qwen4_35b_a3b"
            q4_magic.mkdir(parents=True)
            (q4_magic / "qwen4-35b-a3b-quality-16gb.yskn").write_bytes(b"YQK4\x00\x00\x00\x00")
            (q4_magic / "qwen4.ple4").write_bytes(b"PLE4")
            (q4_magic / "qwen4_vision_q8.yskn").write_bytes(b"YQV4")
            self.assertTrue(H.is_qwen4_dir(str(q4_magic)))
            self.assertTrue(H.is_model_dir(str(q4_magic)))
            self.assertIn("- image", H.model_inputs(str(q4_magic)))

            # Folder detected by yasakani.json + weights + ple8
            q4_meta = Path(td) / "models" / "qwen4-35b-a3b-max-quality-32gb"
            q4_meta.mkdir(parents=True)
            (q4_meta / "yasakani.json").write_text(
                json.dumps({"architecture": "qwen4_moe", "model_id": "qwen4-35b-a3b-max-quality-32gb", "max_ctx": 1048576}),
                encoding="utf-8",
            )
            self.assertTrue(H.is_qwen4_dir(str(q4_meta)))
            self.assertNotIn("- image", H.model_inputs(str(q4_meta)))

            # Non-Qwen4 folder (YSKN magic + gemma4 arch)
            g4 = Path(td) / "models" / "gemma4"
            g4.mkdir(parents=True)
            (g4 / "yasakani.json").write_text(json.dumps({"architecture": "gemma4", "max_ctx": 65536}), encoding="utf-8")
            (g4 / "gemma4_31b_k6.yskn").write_bytes(b"YSKN\x00\x00\x00\x00")
            self.assertFalse(H.is_qwen4_dir(str(g4)))

            # Discover finds both Qwen4 folders and gemma4
            dirs = H.discover_model_dirs(td)
            self.assertIn("gemma4", dirs)
            self.assertIn("qwen4_35b_a3b", dirs)
            self.assertIn("qwen4-35b-a3b-max-quality-32gb", dirs)

            # DLL resolution picks yskn_qwen4.dll on Windows (even when explicit yskn.dll passed!) and libyskn_qwen4.so on Linux
            with mock.patch.object(H.sys, "platform", "win32"):
                self.assertEqual(Path(H.find_engine_dll(td, for_qwen4=True)).name, "yskn_qwen4.dll")
                self.assertEqual(Path(H.find_engine_dll(td, explicit_dll=str(eng / "yskn.dll"), for_qwen4=True)).name, "yskn_qwen4.dll")
                self.assertEqual(Path(H.find_engine_dll(td, for_qwen4=False)).name, "yskn.dll")
            with mock.patch.object(H.sys, "platform", "linux"):
                self.assertEqual(Path(H.find_engine_dll(td, for_qwen4=True)).name, "libyskn_qwen4.so")

    def test_multi_model_context_and_thinking_budget_scaling(self):
        with tempfile.TemporaryDirectory(prefix="yskn_ctx_") as td:
            ink = Path(td) / "inkling2"
            qual = Path(td) / "quality"
            g4 = Path(td) / "gemma4"
            for p, data in (
                (ink, {"architecture": "inkling2", "max_ctx": 32768}),
                (qual, {"model_id": "qwen3.8-27b", "max_ctx": 262144}),
                (g4, {"architecture": "gemma4", "max_ctx": 65536}),
            ):
                p.mkdir()
                (p / "yasakani.json").write_text(json.dumps(data), encoding="utf-8")
            # Initial model inkling2 has 32K health; quality MUST still read its own 262144 max_ctx!
            self.assertEqual(H.model_context_window("inkling2", str(ink), loaded_health={"max_context_tokens": 32768}), 32768)
            self.assertEqual(H.model_context_window("quality", str(qual)), 262144)
            self.assertEqual(H.model_context_window("gemma4", str(g4)), 65536)

            # Consistent max_output and thinking_budget scaling
            self.assertEqual(H.calc_max_output(262144), 98304)
            self.assertEqual(H.calc_max_output(65536), 16384)
            self.assertEqual(H.calc_max_output(32768), 8192)
            self.assertEqual(H.calc_thinking_budget(49152, 98304), 49152)
            self.assertEqual(H.calc_thinking_budget(49152, 16384), 8192)
            self.assertEqual(H.calc_thinking_budget(49152, 8192), 4096)
            self.assertEqual(H.calc_thinking_budget(0, 8192), 0)
            self.assertEqual(H.calc_thinking_budget(2048, 8192), 2048)

    def test_loop_never_passed_to_non_qwen38_and_env_cleared(self):
        with tempfile.TemporaryDirectory(prefix="yskn_loop_") as td:
            adp = Path(td) / "ckpt_200.safetensors"
            adp.write_bytes(b"ADP")
            g4 = Path(td) / "custom_gemma_dir"
            g4.mkdir()
            (g4 / "yasakani.json").write_text(json.dumps({"architecture": "gemma4", "max_ctx": 65536}), encoding="utf-8")
            q4 = Path(td) / "custom_qwen4_dir"
            q4.mkdir()
            (q4 / "yasakani.json").write_text(json.dumps({"architecture": "qwen4_moe", "max_ctx": 262144}), encoding="utf-8")
            q38 = Path(td) / "custom_qwen38_dir"
            q38.mkdir()
            (q38 / "yasakani.json").write_text(json.dumps({"model_id": "qwen3.8-27b", "max_ctx": 262144}), encoding="utf-8")

            self.assertFalse(H.is_loop_capable_dir(str(g4)))
            self.assertTrue(H.is_loop_capable_dir(str(q4)))
            self.assertTrue(H.is_loop_capable_dir(str(q38)))

            log_path = os.path.join(td, "srv.txt")
            base_env = {"PATH": "", "YASAKANI_LOOP": "3", "YSKN_LOOP_PASSES": "3", "YASAKANI_LOOP_ADAPTER": str(adp)}
            calls = []

            def fake_popen(cmd, **kw):
                calls.append((cmd, kw["env"]))
                p = _FakeProc()
                p.rc = 0
                return p

            with mock.patch.object(H.subprocess, "Popen", side_effect=fake_popen), \
                 mock.patch.object(H, "get_json", return_value=(200, {"status": "ok"})):
                H.start_server("python", base_env, str(g4), "yskn.dll", 29701, log_path, loop_passes=3, loop_adapter=str(adp))
                H.start_server("python", base_env, str(q4), "yskn_qwen4.dll", 29702, log_path, loop_passes=3, loop_adapter=str(adp))
                H.start_server("python", base_env, str(q38), "yskn.dll", 29703, log_path, loop_passes=3, loop_adapter=str(adp))

            # Gemma 4: no --loop flag AND YASAKANI_LOOP / YSKN_LOOP_PASSES cleared!
            cmd_g4, env_g4 = calls[0]
            self.assertNotIn("--loop", cmd_g4)
            self.assertNotIn("--loop-adapter", cmd_g4)
            self.assertNotIn("YASAKANI_LOOP", env_g4)
            self.assertNotIn("YSKN_LOOP_PASSES", env_g4)
            # Qwen4 and Qwen3.8: both get --loop 3 --loop-adapter <adp>
            for idx in (1, 2):
                self.assertIn("--loop", calls[idx][0])
                self.assertIn("--loop-adapter", calls[idx][0])

    def test_find_loop_adapter_standard_locations(self):
        with tempfile.TemporaryDirectory(prefix="yskn_adp_") as td:
            home = Path(td) / "qs"
            mdir = Path(td) / "my_model"
            cache = Path(td) / "cache"
            (cache / "loop_adapters" / "v3.1").mkdir(parents=True)
            cached = cache / "loop_adapters" / "v3.1" / "ckpt_200.safetensors"
            cached.write_bytes(b"CACHE")
            with mock.patch.dict(os.environ, {"YASAKANI_CACHE_DIR": str(cache)}, clear=False):
                os.environ.pop("YASAKANI_LOOP_ADAPTER", None)
                self.assertEqual(Path(H.find_loop_adapter(None, str(home), str(mdir))), cached.resolve())
                # Model-dir local adapter takes precedence over cache
                (mdir / "loop_adapter").mkdir(parents=True)
                local = mdir / "loop_adapter" / "ckpt_200.safetensors"
                local.write_bytes(b"LOCAL")
                self.assertEqual(Path(H.find_loop_adapter(None, str(home), str(mdir))), local.resolve())


class SwitchboardHttpAndLifecycleTests(unittest.TestCase):
    def test_strip_unregistered_tools_keeps_web_fetch(self):
        body = {
            "tools": [
                {"type": "function", "function": {"name": "web_search", "parameters": {}}},
                {"type": "function", "function": {"name": "web_fetch", "parameters": {}}},
                {"type": "function", "function": {"name": "read_file", "parameters": {}}},
            ]
        }
        self.assertTrue(H.strip_unregistered_tools(body))
        self.assertEqual([t["function"]["name"] for t in body["tools"]], ["web_fetch", "read_file"])

        # Only web_search -> removes tools & tool_choice cleanly
        only = {"tools": [{"type": "function", "function": {"name": "web_search"}}], "tool_choice": "required"}
        self.assertTrue(H.strip_unregistered_tools(only))
        self.assertNotIn("tools", only)
        self.assertNotIn("tool_choice", only)

    def test_read_http_body_chunked_and_errors(self):
        raw_stream = io.BytesIO(b"5;ext=1\r\nhello\r\n6\r\n world\r\n0\r\nX-Trailer: ok\r\n\r\n")
        data = H.read_http_body(raw_stream, {"Transfer-Encoding": "chunked"})
        self.assertEqual(data, b"hello world")
        with self.assertRaises(ValueError):
            H.read_http_body(io.BytesIO(b"ZZ\r\nabc\r\n"), {"Transfer-Encoding": "chunked"})
        with self.assertRaises(OverflowError):
            H.read_http_body(io.BytesIO(b"a\r\n0123456789\r\n0\r\n\r\n"), {"Transfer-Encoding": "chunked"}, max_bytes=5)

    def test_switchboard_chunked_web_search_models_health_headers_and_host(self):
        received = []

        class MockBackend(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path == "/health":
                    body = json.dumps({"status": "ok", "model": "qwen3.8-27b-quality", "max_context_tokens": 262144, "thinking_budget": 49152}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/rate-limit":
                    body = json.dumps({"error": "busy"}).encode()
                    self.send_response(503)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Retry-After", "7")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n)
                obj = json.loads(raw.decode("utf-8"))
                received.append(obj)
                resp = json.dumps({"ok": True, "tools": [t["function"]["name"] for t in obj.get("tools", [])]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        back_port, backend = _make_mock_backend(MockBackend)
        front_port = H.pick_port(back_port + 1)
        dirs = {"quality": "d1", "gemma4": "d2"}
        proc = _FakeProc()

        def fake_start(_d, _p):
            return proc, {"status": "ok", "max_context_tokens": 262144, "thinking_budget": 49152}

        board = H.Switchboard(H.Ui("en"), dirs, fake_start, front_port, back_port, "srv.log")
        self.assertTrue(board.load("quality"))
        board.serve()
        self.addCleanup(board.stop)
        self.addCleanup(backend.server_close)
        self.addCleanup(backend.shutdown)

        # 1. GET /v1/models returns ALL registered models directly
        st, mlist = H.get_json(front_port, "/v1/models")
        self.assertEqual(st, 200)
        self.assertEqual([x["id"] for x in mlist["data"]], ["qwen3.8-27b-quality", "gemma-4-31b-it-3bit"])

        # 2. Host [::1]:<port> allowed; bad Host & Origin rejected with 403 + Connection: close
        c = http.client.HTTPConnection("127.0.0.1", front_port, timeout=5)
        c.request("GET", "/v1/models", headers={"Host": "[::1]:%d" % front_port})
        r = c.getresponse()
        r.read()
        self.assertEqual(r.status, 200)
        self.assertEqual(r.getheader("X-Content-Type-Options"), "nosniff")
        c.close()

        c = http.client.HTTPConnection("127.0.0.1", front_port, timeout=5)
        c.request("GET", "/v1/models", headers={"Host": "evil.example"})
        r = c.getresponse()
        r.read()
        self.assertEqual(r.status, 403)
        self.assertEqual((r.getheader("Connection") or "").lower(), "close")
        c.close()

        # 3. GET /health during switching returns 503 {"status": "switching"}
        with board.state:
            board.switching = True
        try:
            st, h = H.get_json(front_port, "/health")
            self.assertEqual(st, 503)
            self.assertEqual(h["status"], "switching")
        finally:
            with board.state:
                board.switching = False

        # 4. Forward Retry-After + Cache-Control + X-Content-Type-Options
        c = http.client.HTTPConnection("127.0.0.1", front_port, timeout=5)
        c.request("GET", "/rate-limit")
        r = c.getresponse()
        r.read()
        self.assertEqual(r.status, 503)
        self.assertEqual(r.getheader("Retry-After"), "7")
        self.assertEqual(r.getheader("Cache-Control"), "no-store")
        self.assertEqual(r.getheader("X-Content-Type-Options"), "nosniff")
        c.close()

        # 5. Chunked POST strips web_search and preserves web_fetch!
        payload = json.dumps({
            "model": "qwen3.8-27b-quality",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {"type": "function", "function": {"name": "web_search"}},
                {"type": "function", "function": {"name": "web_fetch"}},
            ],
        }).encode("utf-8")
        p1, p2 = payload[:25], payload[25:]
        raw_req = (
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            + f"Host: 127.0.0.1:{front_port}\r\n".encode("ascii")
            + b"Content-Type: application/json\r\n"
            + b"Transfer-Encoding: chunked\r\n"
            + b"Connection: close\r\n\r\n"
            + f"{len(p1):x}\r\n".encode("ascii") + p1 + b"\r\n"
            + f"{len(p2):x}\r\n".encode("ascii") + p2 + b"\r\n"
            + b"0\r\n\r\n"
        )
        with socket.create_connection(("127.0.0.1", front_port), timeout=5) as s:
            s.sendall(raw_req)
            resp = b""
            while True:
                b = s.recv(4096)
                if not b:
                    break
                resp += b
        self.assertIn(b"200 OK", resp)
        body_json = json.loads(resp.split(b"\r\n\r\n", 1)[1].decode("utf-8"))
        self.assertEqual(body_json["tools"], ["web_fetch"])
        self.assertEqual([t["function"]["name"] for t in received[-1]["tools"]], ["web_fetch"])

    def test_backend_connection_refused_returns_502(self):
        dead_back = H.pick_port(29750)
        front_port = H.pick_port(dead_back + 1)
        proc = _FakeProc()
        board = H.Switchboard(
            H.Ui("en"), {"quality": "d1"}, lambda _d, _p: (proc, {"status": "ok"}), front_port, dead_back, "srv.log"
        )
        self.assertTrue(board.load("quality"))
        board.serve()
        self.addCleanup(board.stop)

        st, err = H.post_json(front_port, "/v1/chat/completions", {"model": "qwen3.8-27b-quality", "messages": []})
        self.assertEqual(st, 502)
        self.assertEqual(err["error"]["type"], "unavailable")

    def test_is_server_busy_treats_503_loading_as_busy(self):
        class LoadingHealth(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                body = json.dumps({"status": "loading"}).encode()
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        port, srv = _make_mock_backend(LoadingHealth)
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        self.assertTrue(H.is_server_busy(port))

    def test_stop_during_load_kills_spawned_process_no_orphan(self):
        started = threading.Event()
        release = threading.Event()
        spawned = _FakeProc()

        def slow_start(_d, _p):
            started.set()
            release.wait(timeout=5)
            return spawned, {"status": "ok"}

        front_port = H.pick_port(29800)
        back_port = H.pick_port(front_port + 1)
        board = H.Switchboard(H.Ui("en"), {"quality": "d1", "speed": "d2"}, slow_start, front_port, back_port, "srv.log")
        res = []
        t = threading.Thread(target=lambda: res.append(board.load("quality")))
        t.start()
        self.assertTrue(started.wait(timeout=5))
        with mock.patch.object(H, "stop_tree", side_effect=lambda p, **kw: p.kill() if p else None):
            board.stop()
            release.set()
            t.join(timeout=5)
        self.assertEqual(res, [False])
        self.assertTrue(spawned.killed)

    def test_client_disconnect_skips_queued_model_switch(self):
        back_port = H.pick_port(29850)
        front_port = H.pick_port(back_port + 1)
        proc = _FakeProc()
        ensure_calls = []

        board = H.Switchboard(
            H.Ui("en"), {"quality": "d1", "speed": "d2"},
            lambda _d, _p: (proc, {"status": "ok"}),
            front_port, back_port, "srv.log",
        )
        self.assertTrue(board.load("quality"))
        orig_ensure = board.ensure
        board.ensure = lambda m: (ensure_calls.append(m), orig_ensure(m))[1]
        board.serve()
        self.addCleanup(board.stop)

        # Hold board.lock so the incoming POST queues, then close client socket before releasing lock!
        board.lock.acquire()
        try:
            body = json.dumps({"model": "qwen3.8-27b-speed", "messages": []}).encode()
            req = (
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                + f"Host: 127.0.0.1:{front_port}\r\n".encode("ascii")
                + b"Content-Type: application/json\r\n"
                + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
                + body
            )
            s = socket.create_connection(("127.0.0.1", front_port), timeout=5)
            s.sendall(req)
            time.sleep(0.15)
            s.close()
            time.sleep(0.15)
        finally:
            board.lock.release()
        time.sleep(0.2)
        self.assertEqual(ensure_calls, [], "Disconnected queued client must not trigger model switch")

    def test_ensure_waits_for_port_free_before_respawn(self):
        back_port = H.pick_port(29880)
        front_port = H.pick_port(back_port + 1)
        holder = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        holder.bind(("127.0.0.1", back_port))
        holder.listen(1)

        def release_soon():
            time.sleep(0.25)
            holder.close()

        port_free_at_spawn = []

        def fake_start(_d, port):
            port_free_at_spawn.append(H.port_is_free(port))
            return _FakeProc(), {"status": "ok"}

        board = H.Switchboard(H.Ui("en"), {"quality": "d1", "speed": "d2"}, fake_start, front_port, back_port, "srv.log")
        board.model = "quality"
        board.proc = _FakeProc()
        threading.Thread(target=release_soon, daemon=True).start()
        with mock.patch.object(H, "stop_tree"):
            ok = board.ensure("speed")
        self.assertTrue(ok)
        self.assertEqual(port_free_at_spawn, [True])

    def test_stop_tree_graceful_terminates_first(self):
        p = _FakeProc()
        with mock.patch.object(H.subprocess, "call") as mcall:
            H.stop_tree(p, graceful=True, graceful_timeout=1.0)
        self.assertTrue(p.terminated)
        mcall.assert_not_called()


class MainEndToEndAndLauncherSyncTests(unittest.TestCase):
    def _setup_fake_qs(self, td):
        qs = Path(td) / "qs"
        eng = qs / "engine"
        eng.mkdir(parents=True)
        (eng / "yskn.dll").write_bytes(b"MAIN")
        (eng / "yskn_qwen4.dll").write_bytes(b"Q4")
        (eng / "libyskn.so").write_bytes(b"MAIN")
        (eng / "libyskn_qwen4.so").write_bytes(b"Q4")
        vpy = qs / "venv" / "Scripts" / "python.exe"
        vpy.parent.mkdir(parents=True)
        vpy.write_bytes(b"")
        (qs / "quickstart_state.json").write_text(json.dumps({"model": "inkling2"}), encoding="utf-8")

        dsh_dir = Path(td) / "fake_dsh"
        pkg = dsh_dir / "node_modules" / "@deepseek-ai" / "dsh"
        (pkg / "lib").mkdir(parents=True)
        (pkg / "lib" / "bin.js").write_text("// fake", encoding="utf-8")
        (pkg / "package.json").write_text(json.dumps({"version": H.DSH_VERSION}), encoding="utf-8")

        node_dir = Path(td) / "fake_node"
        node_dir.mkdir(parents=True)
        node_exe = node_dir / "node.exe"
        node_exe.write_bytes(b"")
        return qs, dsh_dir, node_exe

    def test_main_multi_model_qwen4_and_inkling2_patch_and_dsh_path(self):
        with tempfile.TemporaryDirectory(prefix="yskn_e2e_") as td:
            qs, dsh_dir, node_exe = self._setup_fake_qs(td)
            ink = qs / "models" / "inkling2"
            ink.mkdir(parents=True)
            (ink / "yasakani.json").write_text(json.dumps({"architecture": "inkling2", "max_ctx": 32768}), encoding="utf-8")
            q4 = qs / "models" / "qwen4-35b-a3b-quality-16gb"
            q4.mkdir(parents=True)
            (q4 / "yasakani.json").write_text(
                json.dumps({"architecture": "qwen4_moe", "model_id": "qwen4-35b-a3b-quality-16gb", "max_ctx": 262144}),
                encoding="utf-8",
            )
            (q4 / "qwen4_vision_q8.yskn").write_bytes(b"YQV4")

            hdir = Path(td) / "hdir"
            stop_file = Path(td) / "stop.flag"
            stop_file.write_text("stop", encoding="utf-8")
            captured = {}

            class FakeDshProc(_FakeProc):
                def __init__(self, port):
                    super().__init__()
                    self.stdout = io.BytesIO(f"dsh web: http://127.0.0.1:{port}/?token=abc\n".encode("ascii"))

            def fake_start_server(vpy, env, mdir, dll, port, log_path, **kw):
                captured["server_env"] = env
                captured["server_dll"] = dll
                captured["server_kw"] = kw
                return _FakeProc(), {
                    "status": "ok",
                    "model": "inkling-2-mini-quality",
                    "max_context_tokens": 32768,
                    "thinking_budget": int(env.get("YASAKANI_THINKING_BUDGET") or 0),
                }

            def fake_popen(cmd, **kw):
                captured["dsh_cmd"] = cmd
                captured["dsh_env"] = kw.get("env")
                captured["dsh_cwd"] = kw.get("cwd")
                pidx = cmd.index("--port")
                return FakeDshProc(cmd[pidx + 1])

            out_buf = io.StringIO()
            with mock.patch.object(H, "node_version", return_value=(24, "v24.16.0")), \
                 mock.patch.object(H.subprocess, "run", return_value=mock.Mock(stdout="0.6.3 True\n")), \
                 mock.patch.object(H, "start_server", side_effect=fake_start_server), \
                 mock.patch.object(H.subprocess, "Popen", side_effect=fake_popen), \
                 mock.patch.object(H, "stop_tree"), \
                 mock.patch.object(sys, "stdout", out_buf):
                rc = H.main([
                    "--home", str(qs),
                    "--harness-dir", str(hdir),
                    "--dsh-dir", str(dsh_dir),
                    "--node", str(node_exe),
                    "--engine-port", str(H.pick_port(29900)),
                    "--web-port", str(H.pick_port(29940)),
                    "--stop-file", str(stop_file),
                    "--no-browser",
                    "--lang", "en",
                    "--any-os",
                ])

            self.assertEqual(rc, 0)
            stdout_txt = out_buf.getvalue()
            # Console limit (8,192) matches YAML maxTokens for 32K inkling2!
            self.assertIn("8,192 tokens", stdout_txt)
            # Thinking budget was scaled down from 49152 -> 4096 for 32K inkling2!
            self.assertEqual(captured["server_env"]["YASAKANI_THINKING_BUDGET"], "4096")
            self.assertIn("4,096 tokens", stdout_txt)
            # denv["PATH"] starts with dirname(node)!
            dsh_path_first = captured["dsh_env"]["PATH"].split(os.pathsep)[0]
            self.assertEqual(os.path.normcase(dsh_path_first), os.path.normcase(str(node_exe.parent)))
            # Patch YAML checks: Qwen4 keeps 262144 (NOT 32768!), has image input, and compaction-basic overrides inkling2
            patch_txt = (hdir / "yasakani.patch.yml").read_text(encoding="utf-8")
            self.assertIn("id: inkling-2-mini-quality", patch_txt)
            self.assertIn("contextWindow: 32768\n            maxTokens: 8192", patch_txt)
            self.assertIn("id: qwen4-35b-a3b-quality-16gb", patch_txt)
            self.assertIn("contextWindow: 262144\n            maxTokens: 98304", patch_txt)
            self.assertIn("- image", patch_txt)
            self.assertIn("- id: ui-plugin-manager\n  disabled: true", patch_txt)
            self.assertIn("- id: plugin-manager\n  disabled: true", patch_txt)
            self.assertIn("- id: compaction-basic", patch_txt)
            self.assertIn("headroomTokens: 8192", patch_txt)

    def test_main_single_model_gemma4_model_dir_ignores_loop_and_warns(self):
        with tempfile.TemporaryDirectory(prefix="yskn_e2e_g4_") as td:
            qs, dsh_dir, node_exe = self._setup_fake_qs(td)
            g4 = Path(td) / "standalone_gemma4"
            g4.mkdir()
            (g4 / "yasakani.json").write_text(json.dumps({"architecture": "gemma4", "max_ctx": 65536}), encoding="utf-8")
            hdir = Path(td) / "hdir"
            stop_file = Path(td) / "stop.flag"
            stop_file.write_text("stop", encoding="utf-8")
            seen = {}

            class FakeDshProc(_FakeProc):
                def __init__(self, port):
                    super().__init__()
                    self.stdout = io.BytesIO(f"dsh web: http://127.0.0.1:{port}/?token=ok\n".encode("ascii"))

            def fake_start_server(vpy, env, mdir, dll, port, log_path, **kw):
                seen["loop_passes"] = kw.get("loop_passes")
                seen["port"] = port
                return _FakeProc(), {"status": "ok", "model": "gemma-4-31b-it-3bit", "max_context_tokens": 65536, "thinking_budget": 8192}

            out_buf = io.StringIO()
            eng_port = H.pick_port(29960)
            with mock.patch.object(H, "node_version", return_value=(24, "v24.16.0")), \
                 mock.patch.object(H.subprocess, "run", return_value=mock.Mock(stdout="0.6.3 True\n")), \
                 mock.patch.object(H, "start_server", side_effect=fake_start_server), \
                 mock.patch.object(H.subprocess, "Popen", side_effect=lambda cmd, **kw: FakeDshProc(cmd[cmd.index("--port") + 1])), \
                 mock.patch.object(H, "stop_tree"), \
                 mock.patch.object(sys, "stdout", out_buf):
                rc = H.main([
                    "--home", str(qs),
                    "--model-dir", str(g4),
                    "--harness-dir", str(hdir),
                    "--dsh-dir", str(dsh_dir),
                    "--node", str(node_exe),
                    "--engine-port", str(eng_port),
                    "--web-port", str(H.pick_port(29980)),
                    "--loop", "2",
                    "--stop-file", str(stop_file),
                    "--no-browser",
                    "--lang", "en",
                    "--any-os",
                ])

            self.assertEqual(rc, 0)
            self.assertEqual(seen["loop_passes"], 1)
            # Single-model mode STILL routes through Switchboard (backend listens on back_port != eng_port)!
            self.assertNotEqual(seen["port"], eng_port)
            self.assertIn("Qwen3.8-27B / Qwen4-35B-A3B only", out_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
