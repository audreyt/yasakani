# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for YASAKANI v0.5.2 Zero-Terminal Browser GUI, Setup Wizard,
Diagnostics, /metrics proxy, LOOPthinking T=1..3, and Linux Quickstart support.

Never loads CUDA or engine DLL/SO. Uses loopback 127.0.0.1 HTTP test servers only.
"""
import contextlib
import http.client
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
QS_DIR = REPO_ROOT / "quickstart"
QS_PATH = QS_DIR / "quickstart.py"
PAGE_PATH = QS_DIR / "chat.html"
START_CMD_PATH = QS_DIR / "START.cmd"
README_PATH = QS_DIR / "README.txt"
START_SH_PATH = REPO_ROOT / "START.sh"


def _load_qs():
    spec = importlib.util.spec_from_file_location("yasakani_quickstart_gui_test", str(QS_PATH))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


QS = _load_qs()


def _http_req(port, method, path, headers=None, body=None, timeout=10):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        h = {"Host": "127.0.0.1:%d" % port}
        if headers:
            h.update(headers)
        if method == "POST" and body is None:
            body = b""
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode("utf-8")
            h.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=body, headers=h)
        r = conn.getresponse()
        return r.status, r.read(), r
    finally:
        conn.close()


class _FakeMetricsEngine(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path == "/health":
                    data = json.dumps({"status": "ok", "version": "0.5.2-stub", "max_context_tokens": 131072}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                elif self.path == "/metrics":
                    data = b"# HELP yasakani_tokens_total Total tokens\nyasakani_tokens_total 420\nyasakani_draft_accept_ratio 0.84\n"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()

        super().__init__(("127.0.0.1", 0), H)
        self.port = self.server_address[1]
        self._th = threading.Thread(target=self.serve_forever, args=(0.05,), daemon=True)
        self._th.start()

    def stop(self):
        self.shutdown()
        self.server_close()


class PackagingAndSafetyTests(unittest.TestCase):
    def test_start_files_backward_compat_and_dir_contents(self):
        expected_tuple = ("LICENSE", "README.txt", "START.cmd", "chat.html", "lookahead_check.py", "quickstart.py")
        self.assertEqual(QS.START_FILES, expected_tuple)
        actual_files = sorted(p.name for p in QS_DIR.iterdir() if p.is_file() and not p.name.startswith("."))
        self.assertEqual(actual_files, sorted(f for f in expected_tuple if f != "LICENSE"))
        self.assertFalse((QS_DIR / "START.sh").exists(), "START.sh must live at repo root, not inside quickstart/")
        for p in QS_DIR.iterdir():
            if p.is_file():
                self.assertLess(p.stat().st_size, QS.MAX_START_FILE, p.name)

    def test_version_constants(self):
        self.assertEqual(QS.QS_VERSION, "0.7.4")
        self.assertEqual(QS.ENGINE_ZIP, "yasakani-0.7.4-win-x64.zip")
        self.assertEqual(QS.ENGINE_URL, "https://github.com/yasakani-dev/yasakani/releases/download/v0.7.4/" + QS.ENGINE_ZIP)
        self.assertEqual(QS.HARNESS_VERSION, "0.7.4")
        self.assertEqual(QS.HARNESS_URL, "https://github.com/yasakani-dev/yasakani/releases/download/v0.7.4/yasakani-harness-0.7.4.zip")
        self.assertRegex(QS.ENGINE_SHA256, r"^[0-9a-f]{64}$")
        self.assertEqual(QS.LOOP_MAX, 3)
        readme = README_PATH.read_text(encoding="utf-8")
        self.assertIn("YASAKANI quickstart 0.7.4", readme)
        self.assertIn("Qwen4-35B-A3B", readme)

    def test_csp_and_zero_external_assets(self):
        self.assertIn("default-src 'none'", QS.PAGE_CSP)
        page = PAGE_PATH.read_bytes()
        outside = re.compile(rb"^(?:[a-z][a-z0-9+.\-]*:)?//", re.I)
        self.assertIsNone(re.search(rb"<link\b", page, re.I))
        self.assertIsNone(re.search(rb"<script[^>]*\ssrc\s*=", page, re.I))
        self.assertIsNone(re.search(rb"@import", page, re.I))
        for m in re.finditer(rb"\b(?:src|href)\s*=\s*[\"']?\s*([^\s\"'>;]*)", page, re.I):
            self.assertIsNone(outside.match(m.group(1)), m.group(0))
        for m in re.finditer(rb"url\(\s*[\"']?\s*([^)\"'\s]*)", page, re.I):
            self.assertIsNone(outside.match(m.group(1)), m.group(0))
        for bad in (rb"innerHTML", rb"outerHTML", rb"insertAdjacentHTML", rb"document\.write", rb"\beval\s*\(",
                    rb"new\s+Function", rb"<img"):
            self.assertIsNone(re.search(bad, page), bad)
        self.assertIsNone(re.search(r"<[^>]+\son[a-z]+\s*=", page.decode("utf-8")), "inline event handler")

    def test_no_restricted_terms_in_deliverables(self):
        # Assemble tokens programmatically so this test file itself stays clean.
        banned = [
            "ka" + "sane", "ks" + "n6", "ten" + "bin", "shi" + "ori", "ju" + "roku",
            "co-authored-" + "by", "#" + "6", "pull/" + "6", "bf" + "cl",
            "gau" + "ge", "fix" + "105", "lane_" + "fix", "strong" + "est",
            "yskn-" + "kv1", "loop_" + "kv",
        ]
        for path in (QS_PATH, PAGE_PATH, START_CMD_PATH, README_PATH, START_SH_PATH, Path(__file__)):
            text = path.read_text(encoding="utf-8").lower()
            for term in banned:
                self.assertNotIn(term, text, "%s contains restricted term %r" % (path.name, term))
        for path in (START_CMD_PATH, README_PATH, START_SH_PATH):
            text = path.read_text(encoding="utf-8").lower()
            self.assertIsNone(re.search(r"\b" + "d" + "sh\b", text), path.name)


class ChatHtmlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = PAGE_PATH.read_text(encoding="utf-8")

    def test_single_script_and_balanced_tags(self):
        scripts = re.findall(r"<script>(.*?)</script>", self.html, re.S)
        self.assertEqual(len(scripts), 1)
        for tag in ("section", "aside", "header", "nav", "style", "script"):
            opens = len(re.findall(r"<%s\b" % tag, self.html))
            closes = len(re.findall(r"</%s>" % tag, self.html))
            self.assertEqual(opens, closes, "unbalanced <%s>: %d opens vs %d closes" % (tag, opens, closes))

    def test_required_pro_gui_features_present(self):
        for needle in (
            'id="p_setup"', 'id="p_chat"', 'id="p_diag"', 'id="p_agent"',
            'id="settings_drawer"', 'id="model_drawer"',
            'id="lp_quick"', 'LOOPthinking', 'highlightLineInto',
            'indexedDB', 'branch-nav', 'regenerateForUserNode',
            'response_format', 'json_schema', 'acc_ring_fg', 'vram_spark',
            'BUILTIN_TOOLS', 'safeCalc', '/webchat/setup/state', '/webchat/setup/start',
            '/webchat/setup/cancel', '/webchat/diag/run', '/metrics',
            'data-theme="light"', 'data-theme="hc"',
        ):
            self.assertIn(needle, self.html, "missing feature marker: " + needle)

    def test_js_syntax_and_runtime_helpers_via_node(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not on PATH")
        script = re.search(r"<script>(.*)</script>", self.html, re.S).group(1)
        with tempfile.TemporaryDirectory(prefix="yskn_gui_js_") as td:
            js_file = Path(td) / "page.js"
            js_file.write_text(script, encoding="utf-8")
            r = subprocess.run([node, "--check", str(js_file)], capture_output=True, text=True, timeout=30)
            self.assertEqual(r.returncode, 0, r.stderr)

            # Extract pure helper functions & TEXT object and verify runtime behavior
            calc_fn = re.search(r"function safeCalc\(expr\) \{.*?\n\}", script, re.S).group(0)
            layer_fn = re.search(r"function loopLayers\(T\) \{[^\n]+\}", script).group(0)
            text_obj = re.search(r"const CSV = [^\n]+\nconst TEXT = \{.*?\n\};", script, re.S).group(0)
            harness = "\n".join([
                text_obj, calc_fn, layer_fn,
                "const jaKeys = Object.keys(TEXT.ja).sort();",
                "const enKeys = Object.keys(TEXT.en).sort();",
                "const diffJa = jaKeys.filter(k => !enKeys.includes(k));",
                "const diffEn = enKeys.filter(k => !jaKeys.includes(k));",
                "console.log(JSON.stringify({",
                "  c1: safeCalc('(128 * 42) + 999'),",
                "  c2: safeCalc('2^10 - 24'),",
                "  c3: safeCalc('-(3 + 4) * 2'),",
                "  l1: loopLayers(1), l2: loopLayers(2), l3: loopLayers(3),",
                "  diffJa, diffEn,",
                "}));",
            ])
            test_js = Path(td) / "helpers.js"
            test_js.write_text(harness, encoding="utf-8")
            r2 = subprocess.run([node, str(test_js)], capture_output=True, text=True, timeout=30)
            self.assertEqual(r2.returncode, 0, r2.stderr)
            out = json.loads(r2.stdout)
            self.assertEqual(out["c1"], 6375)
            self.assertEqual(out["c2"], 1000)
            self.assertEqual(out["c3"], -14)
            self.assertEqual((out["l1"], out["l2"], out["l3"]), (64, 80, 96))
            self.assertEqual(out["diffJa"], [], "keys in ja missing from en")
            self.assertEqual(out["diffEn"], [], "keys in en missing from ja")


class SetupAndDiagnosticsHandlerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="yskn_gui_srv_"))
        self.addCleanup(shutil.rmtree, str(self.tmp), True)
        self.engine = _FakeMetricsEngine()
        self.addCleanup(self.engine.stop)
        self.gpu_dict = {"index": 0, "uuid": "GPU-1", "name": "NVIDIA GeForce RTX 5090", "cc": (12, 0),
                         "total": 32607, "used": 1400, "driver": "616.92"}
        self.gpu_watch = QS.GpuWatch(self.gpu_dict, query=lambda: [dict(self.gpu_dict)])
        self.control = QS.ControlRequest()
        self.session = QS.WebSession("quality", None, self.engine.port,
                                     installed=("quality", "speed"), available=QS.MODEL_ORDER,
                                     loop_passes=1, loop_installed=True)
        self.session.max_context = 131072
        self.worker_started = threading.Event()
        self.worker_release = threading.Event()

        def fake_worker(mgr, model, install_loop):
            mgr._update(phase="model_download", percent=45.0, bytes_done=5_000_000_000, bytes_total=12_400_000_000,
                        speed_mbps=120.5, eta_s=61.0, message="Downloading " + model)
            self.worker_started.set()
            self.worker_release.wait(5)
            mgr._check_cancel()
            mgr._set_check("info", "pass")
            mgr._set_check("verify", "pass")
            mgr._set_check("selfcheck", "pass")
            mgr.selected_model = model
            mgr.selected_loop = 2 if install_loop else 1
            mgr._update(phase="ready", percent=100.0, message="Done")
            mgr.done_event.set()

        self.setup_mgr = QS.SetupManager(
            QS.Ui("en"), SimpleNamespace(skip_checks=False, engine_zip=None), str(self.tmp),
            st={}, save=lambda: None, gpu=self.gpu_dict, gpu_watch=self.gpu_watch,
            verdict="tested", cuda=13040, pin=None, worker=fake_worker,
        )
        self.port = QS.pick_port(29110)
        conf = {"lang": "en", "model": "quality", "version": QS.QS_VERSION, "repo": QS.REPO_URL, "support": QS.SUPPORT_URL}
        handler = QS.make_web_handler(PAGE_PATH.read_bytes(), conf, self.engine.port, self.port,
                                      None, self.control, self.session, self.gpu_watch, None, setup=self.setup_mgr)
        self.httpd = QS.LocalServer(("127.0.0.1", self.port), handler)
        threading.Thread(target=self.httpd.serve_forever, args=(0.05,), daemon=True).start()
        self.addCleanup(self.httpd.close_connections)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.origin = "http://127.0.0.1:%d" % self.port
        self.H = QS.ControlRequest.HEADER

    def test_setup_state_and_security(self):
        self.assertEqual(_http_req(self.port, "GET", "/webchat/setup/state", {"Host": "evil.example"})[0], 403)
        self.assertEqual(_http_req(self.port, "GET", "/webchat/setup/state", {"Origin": "http://evil.example"})[0], 403)
        self.assertEqual(_http_req(self.port, "GET", "/webchat/setup/state", {"Sec-Fetch-Site": "cross-site"})[0], 403)
        code, body, _ = _http_req(self.port, "GET", "/webchat/setup/state")
        self.assertEqual(code, 200)
        st = json.loads(body)
        self.assertTrue(st["needs_setup"])
        self.assertEqual(st["hardware"]["driver_verdict"], "ok")
        self.assertEqual(st["hardware"]["gpu"]["name"], "NVIDIA GeForce RTX 5090")
        self.assertEqual([m["key"] for m in st["models"]], list(QS.MODEL_ORDER))
        rec = [m["key"] for m in st["models"] if m["recommended"]]
        self.assertEqual(rec, ["quality"])
        self.assertEqual(st["task"]["phase"], "idle")

    def test_setup_start_and_cancel_enforcement(self):
        tok = self.control.token
        # Missing origin / bad token -> 403
        self.assertEqual(_http_req(self.port, "POST", "/webchat/setup/start", {self.H: tok}, {"model": "quality"})[0], 403)
        self.assertEqual(_http_req(self.port, "POST", "/webchat/setup/start", {"Origin": self.origin}, {"model": "quality"})[0], 403)
        self.assertEqual(_http_req(self.port, "POST", "/webchat/setup/start", {"Origin": self.origin, self.H: "0" * 64}, {"model": "quality"})[0], 403)
        # Invalid model -> 400
        h = {"Origin": self.origin, self.H: tok}
        self.assertEqual(_http_req(self.port, "POST", "/webchat/setup/start", h, {"model": "unknown"})[0], 400)
        # Valid start -> 202
        code, raw, _ = _http_req(self.port, "POST", "/webchat/setup/start", h, {"model": "speed", "install_loop": True})
        self.assertEqual(code, 202)
        self.assertEqual(json.loads(raw)["model"], "speed")
        self.assertTrue(self.worker_started.wait(5))
        # Concurrent start -> 409
        self.assertEqual(_http_req(self.port, "POST", "/webchat/setup/start", h, {"model": "light"})[0], 409)
        # Progress reported via state
        s1 = json.loads(_http_req(self.port, "GET", "/webchat/setup/state")[1])
        self.assertEqual(s1["task"]["phase"], "model_download")
        self.assertEqual(s1["task"]["speed_mbps"], 120.5)
        # Cancel test
        self.assertEqual(_http_req(self.port, "POST", "/webchat/setup/cancel", {"Origin": self.origin})[0], 403)
        c_code, c_raw, _ = _http_req(self.port, "POST", "/webchat/setup/cancel", h)
        self.assertEqual(c_code, 200)
        self.assertTrue(json.loads(c_raw)["task"]["cancel_requested"])
        self.worker_release.set()
        time.sleep(0.15)
        s2 = json.loads(_http_req(self.port, "GET", "/webchat/setup/state")[1])
        self.assertEqual(s2["task"]["phase"], "cancelled")

    def test_diag_run_returns_badges_and_keeps_token(self):
        tok = self.control.token
        self.assertEqual(_http_req(self.port, "POST", "/webchat/diag/run", {"Origin": self.origin})[0], 403)
        self.assertEqual(_http_req(self.port, "POST", "/webchat/diag/run", {self.H: tok})[0], 403)
        h = {"Origin": self.origin, self.H: tok}
        code, raw, _ = _http_req(self.port, "POST", "/webchat/diag/run", h)
        self.assertEqual(code, 200)
        res = json.loads(raw)
        self.assertEqual(res["overall"], "green")
        ids = {c["id"]: c["status"] for c in res["checks"]}
        self.assertEqual(ids["engine_health"], "green")
        self.assertEqual(ids["gpu_driver"], "green")
        self.assertEqual(ids["context_capacity"], "green")
        self.assertEqual(ids["loopback_security"], "green")
        self.assertEqual(ids["metrics_endpoint"], "green")
        self.assertIn("## YASAKANI Diagnostic Report", res["summary"])
        # Control token is NOT consumed by diagnostics
        self.assertEqual(self.control.token, tok)

    def test_metrics_proxy_and_503_without_engine(self):
        self.assertEqual(_http_req(self.port, "GET", "/metrics", {"Host": "evil.example"})[0], 403)
        code, body, r = _http_req(self.port, "GET", "/metrics")
        self.assertEqual(code, 200)
        self.assertIn("text/plain", r.getheader("Content-Type") or "")
        self.assertIn(b"yasakani_tokens_total 420", body)

        # Handler with engine_port=None returns 503
        p2 = QS.pick_port(29220)
        h2 = QS.make_web_handler(b"<html></html>", {"lang": "en", "model": "quality"}, None, p2)
        srv2 = QS.LocalServer(("127.0.0.1", p2), h2)
        threading.Thread(target=srv2.serve_forever, args=(0.05,), daemon=True).start()
        self.addCleanup(srv2.close_connections)
        self.addCleanup(srv2.server_close)
        self.addCleanup(srv2.shutdown)
        self.assertEqual(_http_req(p2, "GET", "/metrics")[0], 503)


class LoopDepthRangeTests(unittest.TestCase):
    def _make_server(self, model="quality", loop_passes=1):
        port = QS.pick_port(29310)
        ctrl = QS.ControlRequest()
        sess = QS.WebSession(model, None, None, installed=("quality", "speed", "gemma4", "inkling2"),
                             available=QS.MODEL_ORDER, loop_passes=loop_passes, loop_installed=True)
        handler = QS.make_web_handler(b"<html></html>", {"lang": "en", "model": model}, None, port, None, ctrl, sess)
        srv = QS.LocalServer(("127.0.0.1", port), handler)
        threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True).start()
        self.addCleanup(srv.close_connections)
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return port, ctrl

    def test_config_exposes_loop_max(self):
        port, _ = self._make_server()
        code, body, _ = _http_req(port, "GET", "/webchat/config")
        self.assertEqual(code, 200)
        cfg = json.loads(body)
        self.assertEqual(cfg["loop_max"], 3)

    def test_switch_model_accepts_loop_1_to_3_and_rejects_invalid(self):
        for valid_t in (2, 3):
            with self.subTest(valid_t=valid_t):
                port, ctrl = self._make_server(model="quality", loop_passes=1)
                h = {"Origin": "http://127.0.0.1:%d" % port, QS.ControlRequest.HEADER: ctrl.token}
                code, raw, _ = _http_req(port, "POST", "/webchat/switch_model", h, {"model": "quality", "loop": valid_t})
                self.assertEqual(code, 202)
                self.assertEqual(json.loads(raw)["loop"], valid_t)
                self.assertEqual(ctrl.loop_passes, valid_t)

        port, ctrl = self._make_server(model="quality", loop_passes=1)
        h = {"Origin": "http://127.0.0.1:%d" % port, QS.ControlRequest.HEADER: ctrl.token}
        for bad in (0, -1, 4, 20, 99, True, False, "3", 2.5):
            with self.subTest(bad=bad):
                code, _, _ = _http_req(port, "POST", "/webchat/switch_model", h, {"model": "quality", "loop": bad})
                self.assertEqual(code, 400)
        # Non-Qwen models still rejected for loop > 1
        for non_qwen in ("gemma4", "inkling2"):
            self.assertEqual(_http_req(port, "POST", "/webchat/switch_model", h, {"model": non_qwen, "loop": 2})[0], 400)
        # Token still valid after refused attempts
        self.assertIsNotNone(ctrl.token)

    def test_cli_loop_arg_range(self):
        self.assertEqual(QS.parse_args(["--loop", "1"]).loop, 1)
        self.assertEqual(QS.parse_args(["--loop", "2"]).loop, 2)
        self.assertEqual(QS.parse_args(["--loop", "3"]).loop, 3)
        for bad in ("0", "4", "20"):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                QS.parse_args(["--loop", bad])


class LinuxCrossPlatformTests(unittest.TestCase):
    def test_platform_helpers(self):
        self.assertTrue(QS.platform_supported("win32"))
        self.assertTrue(QS.platform_supported("linux"))
        self.assertTrue(QS.platform_supported("linux2"))
        self.assertFalse(QS.platform_supported("darwin"))
        self.assertEqual(QS.engine_lib_name("win32"), "yskn.dll")
        self.assertEqual(QS.engine_lib_name("linux"), "libyskn.so")
        self.assertTrue(QS.venv_python("/tmp/venv", "linux").replace("\\", "/").endswith("/tmp/venv/bin/python"))
        self.assertTrue(QS.venv_python("C:/tmp/venv", "win32").replace("\\", "/").endswith("venv/Scripts/python.exe"))

    def test_find_linux_engine_lib_and_start_sh_helper(self):
        with tempfile.TemporaryDirectory(prefix="yskn_lin_") as td:
            home = Path(td) / "home"
            (home / "engine").mkdir(parents=True)
            so = home / "engine" / "libyskn.so"
            so.write_bytes(b"ELF-stub")
            self.assertEqual(Path(QS.find_linux_engine_lib(str(home), environ={})).resolve(), so.resolve())

            env_so = Path(td) / "custom_libyskn.so"
            env_so.write_bytes(b"ELF-env")
            self.assertEqual(
                Path(QS.find_linux_engine_lib(str(home), environ={"YASAKANI_DLL": str(env_so)})).resolve(),
                env_so.resolve(),
            )

            standalone = Path(td) / "standalone"
            standalone.mkdir()
            created = QS.ensure_linux_start_sh(str(standalone))
            self.assertIsNotNone(created)
            sh_bytes = Path(created).read_bytes()
            self.assertTrue(sh_bytes.startswith(b"#!/usr/bin/env bash\n"))
            self.assertNotIn(b"\r", sh_bytes)

    def test_open_browser_on_linux_uses_xdg_open(self):
        calls = []
        with mock.patch.object(QS.webbrowser, "open", return_value=False), \
                mock.patch.object(QS.shutil, "which", lambda cmd: "/usr/bin/xdg-open" if cmd == "xdg-open" else None), \
                mock.patch.object(QS.subprocess, "Popen", lambda args, **kw: calls.append(args)):
            ok = QS.open_browser("http://127.0.0.1:8766/", plat="linux", environ={"DISPLAY": ":0"})
        self.assertTrue(ok)
        self.assertEqual(calls, [["xdg-open", "http://127.0.0.1:8766/"]])

    def test_root_start_sh_exists_lf_and_bash_syntax(self):
        self.assertTrue(START_SH_PATH.is_file(), "START.sh must exist at repo root")
        raw = START_SH_PATH.read_bytes()
        self.assertTrue(raw.startswith(b"#!/usr/bin/env bash\n"))
        self.assertNotIn(b"\r", raw, "START.sh must use LF line endings only")
        bash = shutil.which("bash")
        git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
        exe = str(git_bash) if git_bash.is_file() else bash
        if not exe:
            self.skipTest("bash not found on PATH")
        r = subprocess.run([exe, "-n", str(START_SH_PATH)], capture_output=True, text=True, timeout=15)
        self.assertEqual(r.returncode, 0, r.stderr)


class IntegratedDshZeroTelemetryTests(unittest.TestCase):
    def test_build_dsh_patch_disables_all_telemetry_and_deepseek_cloud(self):
        patch = QS.build_dsh_patch(
            8765, "qwen3.8-27b", "Qwen3.8-27B (YASAKANI, Loop T=3)", 262144,
            "C:/yskn/harness/workspace", thinking="high", has_vision=False, has_ja=True,
        )
        self.assertIn("baseURL: http://127.0.0.1:8765/v1", patch)
        self.assertIn("yasakani-dsh-ja", patch)
        self.assertEqual(len(QS.DSH_DISABLED_PLUGINS), 20)
        self.assertIn("ui-plugin-manager", QS.DSH_DISABLED_PLUGINS)
        self.assertIn("plugin-manager", QS.DSH_DISABLED_PLUGINS)
        for pid in QS.DSH_DISABLED_PLUGINS:
            self.assertIn("- id: %s\n  disabled: true\n" % pid, patch)
        self.assertIn("- id: session-title-llm\n  disabled: true\n", patch)

    def test_standalone_harness_py_hardened_and_loop_enabled(self):
        hpy = Path(QS.__file__).resolve().parent.parent / "harness" / "harness_files" / "harness.py"
        if not hpy.is_file():
            self.skipTest("harness.py not next to quickstart in isolated packaging tree")
        txt = hpy.read_text(encoding="utf-8")
        self.assertIn('HARNESS_VERSION = "0.7.4"', txt)
        self.assertIn('denv["DSH_TELEMETRY_DISABLED"] = "1"', txt)
        self.assertIn('"--loop"', txt)
        for pid in QS.DSH_DISABLED_PLUGINS:
            self.assertIn("- id: %s\n  disabled: true" % pid, txt)

    def test_chat_html_has_dsh_zero_telemetry_launcher(self):
        html = (Path(QS.__file__).resolve().parent / "chat.html").read_text(encoding="utf-8")
        for marker in ('id="dsh_card"', 'id="dsh_priv_badge"', 'id="dsh_start_btn"', 'id="dsh_stop_btn"',
                       'id="dsh_open_link"', '/webchat/dsh/state', '/webchat/dsh/start', '/webchat/dsh/stop',
                       'Telemetry disabled', 'LOOPthinking'):
            self.assertIn(marker, html)

    def test_dsh_endpoints_security_and_control_flow(self):
        with tempfile.TemporaryDirectory(prefix="yskn_dsh_api_") as td:
            port = QS.pick_port(29410)
            ctrl = QS.ControlRequest()
            sess = QS.WebSession("quality", None, None, installed=("quality",), loop_passes=3, loop_installed=True)
            mgr = QS.DshManager(td, td, engine_port=28765, model_name="quality", mdir=td, session=sess)
            handler = QS.make_web_handler(b"<html></html>", {"lang": "ja", "model": "quality"}, 28765, port, None, ctrl, sess, dsh=mgr)
            srv = QS.LocalServer(("127.0.0.1", port), handler)
            threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True).start()
            self.addCleanup(srv.close_connections)
            self.addCleanup(srv.server_close)
            self.addCleanup(srv.shutdown)

            code, raw, _ = _http_req(port, "GET", "/webchat/config")
            self.assertEqual(code, 200)
            self.assertTrue(json.loads(raw)["dsh_available"])

            code, raw, _ = _http_req(port, "GET", "/webchat/dsh/state")
            self.assertEqual(code, 200)
            st = json.loads(raw)
            self.assertEqual(st["status"], "idle")
            self.assertTrue(st["telemetry_disabled"])
            self.assertEqual(st["disabled_count"], 20)
            self.assertEqual(st["loop_passes"], 3)

            # Security checks: bad host, missing origin, wrong token
            self.assertEqual(_http_req(port, "GET", "/webchat/dsh/state", {"Host": "evil.example"})[0], 403)
            self.assertEqual(_http_req(port, "POST", "/webchat/dsh/start", {}, {"thinking": "high"})[0], 403)
            good_hdr = {"Origin": "http://127.0.0.1:%d" % port, QS.ControlRequest.HEADER: ctrl.token}
            bad_tok = {"Origin": "http://127.0.0.1:%d" % port, QS.ControlRequest.HEADER: "wrong"}
            self.assertEqual(_http_req(port, "POST", "/webchat/dsh/start", bad_tok, {"thinking": "high"})[0], 403)
            self.assertEqual(_http_req(port, "POST", "/webchat/dsh/stop", bad_tok, {})[0], 403)
            # Invalid thinking level rejected with 400 and recorded in state.error
            self.assertEqual(_http_req(port, "POST", "/webchat/dsh/start", good_hdr, {"thinking": "turbo"})[0], 400)
            st_err = json.loads(_http_req(port, "GET", "/webchat/dsh/state")[1])
            self.assertIn("thinking must be", st_err["error"])
            # Valid stop returns 200, clears error, and preserves token
            code, raw, _ = _http_req(port, "POST", "/webchat/dsh/stop", good_hdr, {})
            self.assertEqual(code, 200)
            stopped = json.loads(raw)
            self.assertEqual(stopped["status"], "idle")
            self.assertEqual(stopped["error"], "")
            self.assertIsNotNone(ctrl.token)


class V063RegressionTests(unittest.TestCase):
    """Regression tests for v0.6.3 Linux, Qwen4, integrated Harness, SetupManager, and chat.html fixes."""

    def _make_qwen4_dir(self, root: Path, model_id="qwen4-35b-a3b-p3", with_vision=False):
        root.mkdir(parents=True, exist_ok=True)
        (root / "yasakani.json").write_text(
            json.dumps({"architecture": "qwen4_moe", "model_id": model_id, "profile": "p3_lnord3"}),
            encoding="utf-8",
        )
        (root / "qwen4-35b-a3b-quality-16gb.yskn").write_bytes(b"YQK4" + b"\x00" * 32)
        (root / "qwen4.ple4").write_bytes(b"\x00" * 16)
        if with_vision:
            (root / "qwen4_vision_q8.yskn").write_bytes(b"YQV4" + b"\x00" * 16)
        return root

    def test_c8_linux_build_bin_and_qwen4_library_lookup(self):
        with tempfile.TemporaryDirectory(prefix="yskn_c8_") as td:
            repo = Path(td)
            qs_dir = repo / "quickstart"
            qs_dir.mkdir()
            home = repo / "home"
            home.mkdir()
            for rel in (Path("build") / "bin" / "libyskn.so", Path("build_hip") / "bin" / "libyskn.so"):
                so = repo / rel
                so.parent.mkdir(parents=True, exist_ok=True)
                so.write_bytes(b"ELF")
                got = QS.find_linux_engine_lib(str(home), qs_dir=str(qs_dir), environ={})
                self.assertEqual(Path(got).resolve(), so.resolve())
                so.unlink()

            q4_so = repo / "build" / "bin" / "libyskn_qwen4.so"
            q4_so.parent.mkdir(parents=True, exist_ok=True)
            q4_so.write_bytes(b"ELF-Q4")
            got_q4 = QS.find_qwen4_engine_lib(str(home), qs_dir=str(qs_dir), environ={}, plat="linux")
            self.assertEqual(Path(got_q4).resolve(), q4_so.resolve())

            env_q4 = repo / "custom_q4.so"
            env_q4.write_bytes(b"ELF-ENV")
            got_env = QS.find_qwen4_engine_lib(
                str(home), qs_dir=str(qs_dir), environ={"YASAKANI_QWEN4_DLL": str(env_q4)}, plat="linux"
            )
            self.assertEqual(Path(got_env).resolve(), env_q4.resolve())

    def test_c9_resolve_command_dll_and_config_model_id_preservation(self):
        with tempfile.TemporaryDirectory(prefix="yskn_c9_") as td:
            root = Path(td)
            q4_dir = self._make_qwen4_dir(root / "q4_model", model_id="qwen4-35b-a3b-custom")
            reg_dir = root / "q3_model"
            reg_dir.mkdir()
            (reg_dir / "yasakani.json").write_text("{}", encoding="utf-8")
            eng = root / "engine"
            eng.mkdir()
            main_dll = eng / "yskn.dll"
            main_dll.write_bytes(b"MZ")

            # Non-Qwen4 keeps --dll engine/yskn.dll
            self.assertEqual(QS.resolve_command_dll(str(reg_dir), str(main_dll), home=str(root), qs_dir=str(root), environ={}, plat="win32"), str(main_dll))
            # Qwen4 without sibling yskn_qwen4.dll omits --dll instead of forcing engine/yskn.dll
            self.assertIsNone(QS.resolve_command_dll(str(q4_dir), str(main_dll), home=str(root), qs_dir=str(root), environ={}, plat="win32"))
            # Qwen4 with sibling yskn_qwen4.dll passes sibling yskn_qwen4.dll
            q4_dll = eng / "yskn_qwen4.dll"
            q4_dll.write_bytes(b"MZ-Q4")
            self.assertEqual(
                Path(QS.resolve_command_dll(str(q4_dir), str(main_dll), home=str(root), qs_dir=str(root), environ={}, plat="win32")).resolve(),
                q4_dll.resolve(),
            )
            # Qwen4 with YASAKANI_QWEN4_DLL set omits --dll so package reads env var directly
            self.assertIsNone(
                QS.resolve_command_dll(str(q4_dir), str(main_dll), home=str(root), qs_dir=str(root),
                                       environ={"YASAKANI_QWEN4_DLL": str(q4_dll)}, plat="win32")
            )

            # config_bytes() preserves Qwen4 conf["model_id"] instead of clobbering to qwen3.8-27b
            port = QS.pick_port(29460)
            conf = {"lang": "en", "model": "custom", "model_id": "qwen4-35b-a3b-custom", "version": QS.QS_VERSION}
            sess = QS.WebSession("custom", None, None, model_id="qwen4-35b-a3b-custom")
            srv = QS.LocalServer(("127.0.0.1", port), QS.make_web_handler(b"<html></html>", conf, None, port, session=sess))
            threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True).start()
            self.addCleanup(srv.close_connections)
            self.addCleanup(srv.server_close)
            self.addCleanup(srv.shutdown)
            got_cfg = json.loads(_http_req(port, "GET", "/webchat/config")[1])
            self.assertEqual(got_cfg["model_id"], "qwen4-35b-a3b-custom")

            # Even with a default WebSession("custom"), conf["model_id"] is preserved before engine ready
            port2 = QS.pick_port(29470)
            sess2 = QS.WebSession("custom", None, None)
            srv2 = QS.LocalServer(("127.0.0.1", port2), QS.make_web_handler(b"<html></html>", conf, None, port2, session=sess2))
            threading.Thread(target=srv2.serve_forever, args=(0.05,), daemon=True).start()
            self.addCleanup(srv2.close_connections)
            self.addCleanup(srv2.server_close)
            self.addCleanup(srv2.shutdown)
            got_cfg2 = json.loads(_http_req(port2, "GET", "/webchat/config")[1])
            self.assertEqual(got_cfg2["model_id"], "qwen4-35b-a3b-custom")

    def test_c9_main_qwen4_checks_rc2_state_and_compare_guard(self):
        with tempfile.TemporaryDirectory(prefix="yskn_c9_main_") as td:
            root = Path(td)
            home = root / "home"
            (home / "engine").mkdir(parents=True)
            (home / "engine" / "yskn.dll").write_bytes(b"MZ")
            (home / "engine" / "pyproject.toml").write_text("[project]\nname='yasakani'\n", encoding="utf-8")
            (home / "venv" / "Scripts").mkdir(parents=True)
            (home / "venv" / "Scripts" / "python.exe").write_bytes(b"")
            (home / "quickstart_state.json").write_text(
                json.dumps({"engine_sha": QS.ENGINE_SHA256, "venv_ok": True, "update_check": False}),
                encoding="utf-8",
            )
            q4_dir = self._make_qwen4_dir(root / "q4_folder", model_id="qwen4-35b-a3b-p3")
            calls = []

            def fake_call(cmd, env=None):
                calls.append((list(cmd), dict(env or {})))
                if len(cmd) >= 4 and cmd[1:3] == ["-m", "yasakani"]:
                    sub = cmd[3]
                    if sub == "info":
                        return 0
                    if sub in ("verify", "selfcheck"):
                        return 2  # no sha256 / no selfcheck.json
                return 0

            card = dict(index=0, uuid="GPU-a", name="NVIDIA GeForce RTX 4090", cc=(8, 9), total=24564, used=800, driver="616.92")
            out = io.StringIO()
            with mock.patch.object(QS, "is_windows", lambda plat=None: True), \
                    mock.patch.object(QS, "is_linux", lambda plat=None: False), \
                    mock.patch.object(QS, "query_gpus", lambda run=None: [dict(card)]), \
                    mock.patch.object(QS, "cuda_driver_version", lambda load=None: 13040), \
                    mock.patch.object(QS.subprocess, "call", fake_call), \
                    mock.patch.dict(os.environ, {"YASAKANI_NO_UPDATE_CHECK": "1"}), \
                    contextlib.redirect_stdout(out):
                rc = QS.main(["--home", str(home), "--model-dir", str(q4_dir), "--action", "compare", "--lang", "en"])
            self.assertEqual(rc, 0, out.getvalue())
            # verify/selfcheck rc=2 skipped gracefully without failing with rc=6
            self.assertIn("skipping this check", out.getvalue())
            # Never forced --dll engine/yskn.dll for Qwen4
            for cmd, _ in calls:
                if "--dll" in cmd:
                    self.assertNotIn("yskn.dll", os.path.basename(cmd[cmd.index("--dll") + 1]))
            # compare did NOT launch lookahead_check.py
            self.assertFalse(any("lookahead_check.py" in " ".join(c) for c, _ in calls))
            self.assertIn("look-ahead comparison works with the Qwen3.8 models only", out.getvalue())
            # Fresh state must NOT be polluted with st["model"] = "quality"
            st_after = json.loads((home / "quickstart_state.json").read_text(encoding="utf-8"))
            self.assertNotIn("model", st_after)

    def test_dsh_compaction_headroom_dynamic_for_small_ctx(self):
        for ctx, want_hr in ((8192, 2048), (16384, 4096), (32768, 8192), (65536, 16384), (104025, 26006)):
            patch = QS.build_dsh_patch(8765, "m", "M", ctx, "C:/ws")
            self.assertIn("- id: compaction-basic\n  config:\n    headroomTokens: %d\n" % want_hr, patch, ctx)
            m_out = int(re.search(r"maxTokens:\s*(\d+)", patch).group(1))
            msg_budget = ctx - m_out
            pressure = msg_budget - want_hr
            retain = int(msg_budget * 0.16)
            self.assertGreater(pressure, retain, (ctx, m_out, want_hr, pressure, retain))
        patch_256k = QS.build_dsh_patch(8765, "m", "M", 262144, "C:/ws")
        self.assertNotIn("- id: compaction-basic", patch_256k)

    def test_dsh_vision_detection_ink2_qwen4_and_models_endpoint(self):
        with tempfile.TemporaryDirectory(prefix="yskn_dsh_vis_") as td:
            root = Path(td)
            empty = root / "empty"
            empty.mkdir()
            self.assertFalse(QS.detect_dsh_vision(str(empty)))

            ink = root / "ink"
            ink.mkdir()
            (ink / "inkling_2_mini_vision.yskn").write_bytes(b"v")
            self.assertTrue(QS.detect_dsh_vision(str(ink)))

            q4 = self._make_qwen4_dir(root / "q4", with_vision=True)
            self.assertTrue(QS.detect_dsh_vision(str(q4)))

            # Live /v1/models vision: true works even if mdir has no vision file
            class VisH(BaseHTTPRequestHandler):
                def log_message(self, *a):
                    pass

                def do_GET(self):
                    body = json.dumps({"object": "list", "data": [{"id": "qwen4", "vision": True}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            srv = ThreadingHTTPServer(("127.0.0.1", 0), VisH)
            threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True).start()
            self.addCleanup(srv.server_close)
            self.addCleanup(srv.shutdown)
            self.assertTrue(QS.detect_dsh_vision(str(empty), engine_port=srv.server_address[1]))

    def test_dsh_web_search_strip_and_relay(self):
        payload = {
            "model": "qwen3.8-27b",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {"type": "function", "function": {"name": "web_search", "parameters": {}}},
                {"type": "function", "function": {"name": "web_fetch", "parameters": {}}},
                {"type": "function", "function": {"name": "read_file", "parameters": {}}},
            ],
            "tool_choice": {"type": "function", "function": {"name": "web_search"}},
        }
        out = json.loads(QS.strip_dsh_web_search_tools(json.dumps(payload).encode("utf-8")).decode("utf-8"))
        self.assertEqual([t["function"]["name"] for t in out["tools"]], ["web_fetch", "read_file"])
        self.assertEqual(out["tool_choice"], "auto")

        # Only web_search tool -> removes tools and tool_choice cleanly
        only_ws = {"messages": [], "tools": [{"type": "function", "function": {"name": "web_search"}}], "tool_choice": "required"}
        out2 = json.loads(QS.strip_dsh_web_search_tools(json.dumps(only_ws).encode("utf-8")).decode("utf-8"))
        self.assertNotIn("tools", out2)
        self.assertNotIn("tool_choice", out2)

        # End-to-end loopback relay test
        seen = {}

        class EchoEngine(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                seen["body"] = json.loads(self.rfile.read(n).decode("utf-8"))
                resp = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        eng = ThreadingHTTPServer(("127.0.0.1", 0), EchoEngine)
        threading.Thread(target=eng.serve_forever, args=(0.05,), daemon=True).start()
        self.addCleanup(eng.server_close)
        self.addCleanup(eng.shutdown)

        relay, rport = QS.open_dsh_relay(eng.server_address[1], preferred_port=QS.pick_port(29480))
        self.addCleanup(QS.close_page_server, relay)
        code, raw, _ = _http_req(rport, "POST", "/v1/chat/completions", {}, payload)
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw), {"ok": True})
        self.assertEqual([t["function"]["name"] for t in seen["body"]["tools"]], ["web_fetch", "read_file"])

    def test_dsh_windows_workspace_default_and_migration(self):
        # Home outside user profile -> user_home/yasakani_workspace (when ASCII)
        ws = QS.default_dsh_workspace(r"D:\work\yskn", plat="win32", user_home=r"C:\Users\alice")
        self.assertEqual(ws.replace("\\", "/"), "C:/Users/alice/yasakani_workspace")
        # Non-ASCII user profile -> safely falls back to home/harness/workspace
        ws_ja = QS.default_dsh_workspace(r"D:\work\yskn", plat="win32", user_home="C:\\Users\\太郎")
        self.assertTrue(ws_ja.replace("\\", "/").endswith("/harness/workspace"))
        # Home inside user profile -> stays in home/harness/workspace
        ws_in = QS.default_dsh_workspace(r"C:\Users\alice\yskn", plat="win32", user_home=r"C:\Users\alice")
        self.assertTrue(ws_in.replace("\\", "/").endswith("/alice/yskn/harness/workspace"))
        # Linux -> always home/harness/workspace
        ws_lin = QS.default_dsh_workspace("/opt/yskn", plat="linux", user_home="/home/alice")
        self.assertTrue(ws_lin.replace("\\", "/").endswith("/opt/yskn/harness/workspace"))

        # Stale & pre-migration storages/workspace.json migration
        with tempfile.TemporaryDirectory(prefix="yskn_ws_mig_") as td:
            root = Path(td)
            dsh_home = root / "dsh_home"
            old_ws = root / "harness" / "workspace"
            new_ws = root / "user_ws"
            old_ws.mkdir(parents=True)
            new_ws.mkdir(parents=True)
            (dsh_home / "storages").mkdir(parents=True)
            ws_json = dsh_home / "storages" / "workspace.json"
            ws_json.write_text(json.dumps({
                "tables": {
                    "workspaces": {
                        "w1": {"path": str(old_ws)},
                        "w2": {"path": str(root / "deleted_missing_dir")},
                        "w3": {"path": str(new_ws)},
                    }
                }
            }), encoding="utf-8")
            self.assertTrue(QS.migrate_dsh_workspace_json(str(dsh_home), str(new_ws), old_workspace=str(old_ws)))
            after = json.loads(ws_json.read_text(encoding="utf-8"))
            for k in ("w1", "w2", "w3"):
                self.assertEqual(Path(after["tables"]["workspaces"][k]["path"]).resolve(), new_ws.resolve())
            self.assertFalse(QS.migrate_dsh_workspace_json(str(dsh_home), str(new_ws), old_workspace=str(old_ws)))

    def test_dsh_local_zip_sha256_safe_extract_and_cancel_npm(self):
        import zipfile
        with tempfile.TemporaryDirectory(prefix="yskn_dsh_sec_") as td:
            root = Path(td)
            # Local <home>/yasakani-harness-0.6.3.zip with wrong SHA-256 must be rejected
            bad_zip = root / QS.HARNESS_ZIP
            with zipfile.ZipFile(str(bad_zip), "w") as zf:
                zf.writestr("harness_files/dsh.package-lock.json", "{}")
            mgr = QS.DshManager(str(root), str(root), engine_port=28765, model_name="quality", mdir=str(root))
            with self.assertRaises(RuntimeError) as cm:
                mgr._ensure_harness_files(str(root / "harness"))
            self.assertIn("SHA-256 mismatch", str(cm.exception))

            # Explicit --harness-zip bypasses SHA-256 check (for offline/E2E)
            mgr2 = QS.DshManager(str(root), str(root), engine_port=28765, model_name="quality", mdir=str(root), harness_zip=str(bad_zip))
            out_hf = mgr2._ensure_harness_files(str(root / "harness2"))
            self.assertTrue(Path(out_hf, "dsh.package-lock.json").is_file())

            # _ensure_node uses safe_extract (rejects zip traversal)
            evil_node = root / "harness3" / QS.DSH_NODE_ZIP
            evil_node.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(str(evil_node), "w") as zf:
                zf.writestr("../escape.txt", "evil")
            mgr3 = QS.DshManager(str(root), str(root), engine_port=28765, model_name="quality", mdir=str(root))
            with mock.patch.object(mgr3, "_find_node", lambda: (None, None)), \
                    mock.patch.object(mgr3, "_fetch_verified", lambda *a, **k: None), \
                    mock.patch.object(QS.sys, "platform", "win32"):
                with self.assertRaises(RuntimeError) as cm2:
                    mgr3._ensure_node(str(root / "harness3"))
            self.assertIn("unsafe path", str(cm2.exception))

            # stop() cancels npm ci tracked in self._proc and prevents _run() from writing status="error"
            mgr4 = QS.DshManager(str(root), str(root), engine_port=28765, model_name="quality", mdir=str(root), harness_zip=str(bad_zip))
            started_npm = threading.Event()

            class FakeNpmProc:
                def __init__(self, cmd, **kw):
                    self.cmd = cmd
                    self.rc = None
                    self.pid = 99999
                    started_npm.set()

                def poll(self):
                    return self.rc

                def terminate(self):
                    self.rc = -15

                def wait(self, timeout=None):
                    return self.rc

            hf_dir = root / "harness4" / "harness_files"
            hf_dir.mkdir(parents=True)
            (hf_dir / "dsh.package.json").write_text("{}", encoding="utf-8")
            (hf_dir / "dsh.package-lock.json").write_text("{}", encoding="utf-8")
            fake_node = root / "node.exe"
            fake_node.write_bytes(b"")
            seen_cmds = []

            def fake_popen(cmd, **kw):
                seen_cmds.append(cmd)
                return FakeNpmProc(cmd, **kw)

            with mock.patch.object(mgr4, "_find_node", lambda: (str(fake_node), "v24.16.0")), \
                    mock.patch.object(mgr4, "_find_dsh", lambda: (None, None, None)), \
                    mock.patch.object(mgr4, "_find_harness_files", lambda: str(hf_dir)), \
                    mock.patch.object(QS.subprocess, "Popen", fake_popen):
                code, _ = mgr4.start(thinking="high", workspace=str(root / "ws"))
                self.assertEqual(code, 202)
                self.assertTrue(started_npm.wait(5))
                st_stop = mgr4.stop()
                if mgr4._thread is not None:
                    mgr4._thread.join(5)
            self.assertEqual(st_stop["status"], "idle")
            self.assertEqual(mgr4.state()["status"], "idle")
            self.assertEqual(mgr4.state()["error"], "")
            self.assertTrue(any("--cache" in c for c in seen_cmds), seen_cmds)

    def test_linux_venv_auto_update_detection(self):
        with tempfile.TemporaryDirectory(prefix="yskn_lvenv_") as td:
            root = Path(td)
            pkg = root / "python"
            (pkg / "yasakani").mkdir(parents=True)
            (pkg / "pyproject.toml").write_text('dependencies = ["tiktoken>=0.7"]\n', encoding="utf-8")
            (pkg / "yasakani" / "__init__.py").write_text('__version__ = "0.6.3"\n', encoding="utf-8")
            vpy = root / "venv" / "bin" / "python"
            vpy.parent.mkdir(parents=True)
            vpy.write_bytes(b"")

            # Missing tiktoken / old version triggers update
            need, fp = QS.linux_venv_needs_update(
                str(vpy), str(pkg), {"venv_ok": True},
                run=lambda *a, **k: SimpleNamespace(returncode=1, stdout=""),
            )
            self.assertTrue(need)
            self.assertTrue(fp)

            need2, _ = QS.linux_venv_needs_update(
                str(vpy), str(pkg), {"venv_ok": True},
                run=lambda *a, **k: SimpleNamespace(returncode=0, stdout="0.6.2\n"),
            )
            self.assertTrue(need2)

            # Matching stored fingerprint skips check cleanly
            need3, _ = QS.linux_venv_needs_update(
                str(vpy), str(pkg), {"venv_ok": True, "linux_pkg_fp": fp},
                run=lambda *a, **k: self.fail("should not spawn python when fingerprint matches"),
            )
            self.assertFalse(need3)

            # Changed pyproject.toml invalidates stored fingerprint
            (pkg / "pyproject.toml").write_text('dependencies = ["tiktoken>=0.8"]\n', encoding="utf-8")
            need4, fp2 = QS.linux_venv_needs_update(
                str(vpy), str(pkg), {"venv_ok": True, "linux_pkg_fp": fp},
                run=lambda *a, **k: SimpleNamespace(returncode=0, stdout="0.6.3\n"),
            )
            self.assertTrue(need4)
            self.assertNotEqual(fp, fp2)

    def test_setup_manager_run_proc_cancel_and_disk_check(self):
        with tempfile.TemporaryDirectory(prefix="yskn_sm_") as td:
            root = Path(td)
            mgr = QS.SetupManager(
                QS.Ui("en"), SimpleNamespace(skip_checks=False, engine_zip=None), str(root),
                st={"engine_sha": QS.ENGINE_SHA256, "venv_ok": True}, save=lambda: None,
                gpu={"name": "RTX 5090", "total": 32607, "used": 1000, "cc": (12, 0), "driver": "616.92"},
            )
            # _run_proc tracks self._proc and terminates on cancel()
            terminated = []

            class StubProc:
                def __init__(self, *a, **k):
                    self.rc = None

                def poll(self):
                    return self.rc

                def terminate(self):
                    terminated.append(1)
                    self.rc = -15

                def wait(self, timeout=None):
                    return self.rc

            with mock.patch.object(QS.subprocess, "Popen", StubProc):
                threading.Timer(0.15, mgr.cancel).start()
                with self.assertRaises(QS.SetupCancelled):
                    mgr._run_proc(["dummy"])
            self.assertTrue(terminated)
            self.assertIsNone(mgr._proc)

            # Disk space check before downloading model fails cleanly when free < need_gb
            (root / "engine").mkdir()
            (root / "engine" / "yskn.dll").write_bytes(b"MZ")
            (root / "engine" / "pyproject.toml").write_text("", encoding="utf-8")
            (root / "venv" / "Scripts").mkdir(parents=True)
            (root / "venv" / "Scripts" / "python.exe").write_bytes(b"")
            (root / "venv" / "bin").mkdir(parents=True)
            (root / "venv" / "bin" / "python").write_bytes(b"")
            mgr2 = QS.SetupManager(
                QS.Ui("en"), SimpleNamespace(skip_checks=True, engine_zip=None), str(root),
                st={"engine_sha": QS.ENGINE_SHA256, "venv_ok": True}, save=lambda: None,
                gpu={"name": "RTX 5090", "total": 32607, "used": 1000, "cc": (12, 0), "driver": "616.92"},
            )
            with mock.patch.object(QS, "is_linux", lambda plat=None: False), \
                    mock.patch.object(QS, "is_windows", lambda plat=None: True), \
                    mock.patch.object(QS.shutil, "disk_usage", lambda p: SimpleNamespace(total=100 << 30, used=99 << 30, free=2 << 30)):
                with self.assertRaises(RuntimeError) as cm:
                    mgr2._run_real("quality", False)
            self.assertIn("Not enough free disk space", str(cm.exception))

    def test_flush_keys_linux_stop_process_siblings_and_help(self):
        # Linux flush_keys uses termios.tcflush + select non-blocking drain
        flushed, selects = [], []
        fake_termios = SimpleNamespace(TCIFLUSH=0, tcflush=lambda fd, q: flushed.append((fd, q)))
        fake_select = SimpleNamespace(select=lambda r, w, x, t: (selects.append(t) or ([], [], [])))
        orig_import = __import__

        def fake_import(name, *a, **k):
            if name == "msvcrt":
                raise ImportError("no msvcrt on linux")
            return orig_import(name, *a, **k)

        with mock.patch("builtins.__import__", fake_import), \
                mock.patch.dict(QS.sys.modules, {"termios": fake_termios, "select": fake_select}), \
                mock.patch.object(QS.sys, "stdin", SimpleNamespace(isatty=lambda: True, fileno=lambda: 0)):
            QS.flush_keys()
        self.assertEqual(flushed, [(0, 0)])
        self.assertEqual(selects, [0])

        # stop_process checks sibling Inkling-2 and Qwen4 DLLs too
        with tempfile.TemporaryDirectory(prefix="yskn_sib_") as td:
            eng = Path(td) / "engine"
            eng.mkdir()
            for fn in ("yskn.dll", "yskn_inkling2.dll", "yskn_qwen4.dll"):
                (eng / fn).write_bytes(b"MZ")
            waited = []
            done_proc = SimpleNamespace(poll=lambda: 0)
            with mock.patch.object(QS, "is_windows", lambda plat=None: True), \
                    mock.patch.object(QS, "wait_released", lambda p: waited.append(os.path.basename(p)) or True):
                QS.stop_process(done_proc, lib=str(eng / "yskn.dll"))
            self.assertEqual(set(waited), {"yskn.dll", "yskn_inkling2.dll", "yskn_qwen4.dll"})

        # --model help includes gemma4, and ctx_gemma4 reports 65,536
        self.assertIn("65,536", QS.Ui("en").t("ctx_gemma4", n="32,768"))
        self.assertIn("65,536", QS.Ui("ja").t("ctx_gemma4", n="32,768"))
        help_buf = io.StringIO()
        with contextlib.redirect_stdout(help_buf), self.assertRaises(SystemExit):
            QS.parse_args(["--help"])
        self.assertIn("gemma4", help_buf.getvalue())

    def test_chat_html_dom_ids_and_v063_ui_invariants(self):
        html = PAGE_PATH.read_text(encoding="utf-8")
        script = re.search(r"<script>(.*)</script>", html, re.S).group(1)
        # Every static $('id') call must have a matching id="id" in HTML
        defined_ids = set(re.findall(r'\bid="([^"]+)"', html))
        used_ids = set(re.findall(r"\$\('([A-Za-z0-9_]+)'\)", script))
        self.assertEqual(sorted(used_ids - defined_ids), [], "DOM IDs referenced in JS but missing from HTML")

        # Specific v0.6.3 UI invariants
        self.assertIn("copyText($('dsh_copy_btn'), dshState.url)", script)
        self.assertNotIn("copyText(dshState.url, $('dsh_copy_btn'))", script)
        self.assertIn("wasSetupFlow", script)
        self.assertIn("if (!line) return;", script)
        self.assertIn("const choiceVal = appendUserPrompt ? $('ag_choice').value : 'auto';", script)
        self.assertIn("if (!item.enabled) continue;", script)
        self.assertIn("timings.prompt_ms", script)
        self.assertIn("timings.predicted_per_second", script)
        self.assertIn("timings.tokens_per_pass", script)
        self.assertIn("mcard info-only", script)
        self.assertIn("try { savedLang = localStorage.getItem('yasakani_lang'); }", script)
        # BODY_MAX check happens before clearing box.value in send()
        send_fn = re.search(r"async function send\(\) \{.*?\n\}", script, re.S).group(0)
        self.assertLess(send_fn.index("BODY_MAX"), send_fn.index("box.value = ''"))
        # Only one document-level Escape keydown listener
        self.assertEqual(len(re.findall(r"document\.addEventListener\('keydown'", script)), 1)
        # #drawer_bg click handles input_modal
        self.assertIn("if (!$('input_modal').hidden) { closeInputModal(null); return; }", script)
        # No duplicate pushVramSample inside scheduleDiagPoll or showTab
        diag_poll = re.search(r"function scheduleDiagPoll\(\) \{.*?\n\}", script, re.S).group(0)
        self.assertNotIn("pushVramSample", diag_poll)
        show_tab = re.search(r"function showTab\(name, fromAddress\) \{.*?\n\}", script, re.S).group(0)
        self.assertNotIn("pushVramSample", show_tab)


if __name__ == "__main__":
    unittest.main()
