# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""CPU-only unit tests for 1-click Qwen4-35B-A3B LOOPthinking mode in Quickstart & chat.html.

Covers:
1. All 4 Qwen4 tiers (v2_12gb/16gb/24gb/32gb + legacy v1 folders) report ``loop_supported=True``
   with ``layer_labels`` 40L/56L/72L and default ``omega=0.0``, while Qwen3.8 keeps 64L/80L/96L
   and ``omega=0.15`` and Inkling-2 / Gemma 4 stay ``loop_supported=False``.
2. Local discovery order (``<model_dir>/loop_adapter/ckpt_best.safetensors`` then
   ``~/.cache/yasakani/loop_adapters/qwen4_v2.2/ckpt_best.safetensors``), mocked auto-download with
   progress reporting, strict SHA-256 verification (accept valid / reject & clean up corrupt temp files).
3. Safe context recalculation via ``plan_qwen4(..., loop_passes=T)`` when supported plus standalone
   fallback VRAM math across 12/16/24/32 GB tiers.
4. Server restart environment contract (``YSKN_LOOP_ADAPTER``, ``YSKN_LOOP_PASSES=3``,
   ``YSKN_LOOP_OMEGA="0.0"``) and clean ``T=1`` standard-40L reset clearing ``YSKN_LOOP_*``.
5. HTTP endpoints (``/webchat/config``, ``/webchat/setup/state``, ``/webchat/loop``,
   ``/webchat/switch_model``, ``/webchat/setup/start``) including legacy custom v1 Qwen4 folders
   and non-destructive preservation of the v1->v2 one-click upgrade flow.
6. ``quickstart/chat.html`` CSP compliance, symmetric JA/EN ``TEXT`` keys, Qwen4 (40L/56L/72L) vs
   Qwen3.8 (64L/80L/96L) label rendering, ``+48.9 MB (MIT: sliderforthewin/Looped-Qwen4-35B-A3B)``
   guidance, and ``node --check`` zero-error syntax check.

Strictly CPU-only: never initializes CUDA/HIP and never accesses the network.
"""
from __future__ import annotations

import hashlib
import http.client
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import types
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
QS_PATH = REPO_ROOT / "quickstart" / "quickstart.py"
CHAT_HTML = REPO_ROOT / "quickstart" / "chat.html"

QS = None
if QS_PATH.is_file():
    _spec = importlib.util.spec_from_file_location("yasakani_quickstart_qwen4_loop_lane3", QS_PATH)
    assert _spec is not None and _spec.loader is not None
    QS = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(QS)


def _http_req(port: int, method: str, path: str, headers: dict | None = None, body: bytes | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        hdrs = dict(headers or {})
        if body is not None and "Content-Type" not in hdrs:
            hdrs["Content-Type"] = "application/json"
        conn.request(method, path, body=body, headers=hdrs)
        r = conn.getresponse()
        return r.status, r.read(), r
    finally:
        conn.close()


class _NullUI:
    lang = "en"

    def __init__(self):
        self.events = []

    def t(self, key, **kw):
        return key

    def say(self, key, **kw):
        self.events.append((key, kw))

    def step(self, i, n, key):
        self.events.append(("step", i, n, key))


def _make_legacy_v1_qwen4_folder(root: Path, model_key: str = "qwen4-35b-a3b-balanced-16gb") -> Path:
    assert QS is not None
    info = QS.MODELS[model_key]
    v1_file = info["legacy_weights_file"]
    root.mkdir(parents=True, exist_ok=True)
    (root / v1_file).write_bytes(b"YQK4" + b"V" * 64)
    (root / "qwen4.ple4").write_bytes(b"PLE4" + b"P" * 64)
    (root / "q4_dflash2_q8.yskn").write_bytes(b"YQD2" + b"D" * 32)
    (root / "qwen4_vision_q8.yskn").write_bytes(b"YQV4" + b"I" * 32)
    (root / "tiktoken.model").write_bytes(b"tok\n")
    manifest = {
        "format_version": 1,
        "architecture": "qwen4_moe",
        "arch": "qwen4_moe",
        "model_id": model_key,
        "profile": info["profile"],
        "weights": v1_file,
        "ple": "qwen4.ple4",
        "dflash2": "q4_dflash2_q8.yskn",
        "vision": "qwen4_vision_q8.yskn",
        "files": {
            "weights": v1_file,
            "ple": "qwen4.ple4",
            "ple4": "qwen4.ple4",
            "draft": "q4_dflash2_q8.yskn",
            "vision": "qwen4_vision_q8.yskn",
            "tokenizer": "tiktoken.model",
        },
    }
    (root / "yasakani.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return root


@unittest.skipIf(QS is None, "quickstart/quickstart.py not found")
class TestQwen4LoopMetadataAndModels(unittest.TestCase):
    def test_contract_constants_match_design_and_lane2_interface(self):
        self.assertEqual(QS.QWEN4_LOOP_REPO_ID, "sliderforthewin/Looped-Qwen4-35B-A3B")
        self.assertEqual(QS.QWEN4_LOOP_VERSION, "qwen4_v2.2")
        self.assertEqual(QS.QWEN4_LOOP_FILENAME, "ckpt_best.safetensors")
        self.assertEqual(QS.QWEN4_LOOP_META_FILENAME, "ckpt_best.json")
        self.assertEqual(QS.QWEN4_LOOP_BYTES, 51253824)
        self.assertAlmostEqual(QS.QWEN4_LOOP_SIZE_MB, 48.9, places=1)
        self.assertEqual(
            QS.QWEN4_LOOP_SHA256,
            "c1c81ce74de1d82389cdc172cbd4ff01404f2877853b45532389dcbdbb0f54cc",
        )
        self.assertEqual(QS.QWEN4_LOOP_LICENSE, "MIT")
        self.assertEqual(QS.QWEN4_LOOP_DEFAULT_OMEGA, 0.0)
        self.assertEqual(
            QS.QWEN4_LOOP_URL,
            "https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/resolve/bdabe89eb9e7092e92821529d646ede5bf5c368d/ckpt_best.safetensors",
        )
        self.assertEqual(
            QS.QWEN4_LOOP_META_URL,
            "https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/resolve/bdabe89eb9e7092e92821529d646ede5bf5c368d/ckpt_best.json",
        )
        self.assertEqual(
            QS.LOOP_URL,
            "https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B/resolve/689aa0f7a9ed2e07dae9e56843da45991111a3fa/v3.1/ckpt_200.safetensors",
        )
        self.assertEqual(
            QS.LOOP_META_URL,
            "https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B/resolve/689aa0f7a9ed2e07dae9e56843da45991111a3fa/v3.1/ckpt_200.json",
        )

    def test_all_four_qwen4_tiers_and_v1_folders_enable_loop_with_40_56_72_labels(self):
        gpu32 = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "cc": (12, 0), "total": 32607, "used": 800, "driver": "616.92"}
        ram64 = {"total_mib": 65536, "available_mib": 48000}
        with tempfile.TemporaryDirectory(prefix="yskn_q4_loop_models_") as td:
            home = Path(td)
            # Populate a legacy v1 folder for balanced-16gb to prove v1 folders stay both loop-enabled & v2-upgradeable
            _make_legacy_v1_qwen4_folder(home / "models" / "qwen4-35b-a3b-balanced-16gb", "qwen4-35b-a3b-balanced-16gb")
            with mock.patch.dict(os.environ, {"YASAKANI_CACHE_DIR": str(home / "cache")}, clear=False):
                rows = {m["key"]: m for m in QS.build_setup_models(str(home), gpu32, st={}, ram=ram64)}
                profs = {p["key"]: p for p in QS.build_qwen4_profiles(str(home), gpu32, ram=ram64)}

            # All 4 Qwen4 tiers (12/16/24/32 GB)
            for mkey in QS.QWEN4_MODEL_ORDER:
                row = rows[mkey]
                self.assertTrue(row["loop_supported"], mkey)
                self.assertEqual(row["loop_arch"], "qwen4", mkey)
                self.assertEqual(row["loop_layer_labels"], {"1": "40L", "2": "56L", "3": "72L"}, mkey)
                self.assertAlmostEqual(row["loop_size_mb"], 48.9, places=1, msg=mkey)
                self.assertEqual(row["loop_repo"], "sliderforthewin/Looped-Qwen4-35B-A3B", mkey)
                self.assertEqual(row["loop_license"], "MIT", mkey)
                self.assertEqual(row["loop_default_omega"], 0.0, mkey)
                self.assertFalse(row["loop_installed"], mkey)

            # Legacy v1 folder still preserves v2_upgrade_available alongside loop_supported=True
            v1_row = rows["qwen4-35b-a3b-balanced-16gb"]
            self.assertEqual(v1_row["weights_generation"], "v1")
            self.assertTrue(v1_row["v2_upgrade_available"])
            self.assertAlmostEqual(v1_row["v2_upgrade_gib"], 14.59, places=2)
            self.assertTrue(v1_row["loop_supported"])

            # All 4 Qwen4 profiles expose loop metadata
            for pkey in QS.QWEN4_PROFILE_ORDER:
                self.assertTrue(profs[pkey]["loop_supported"], pkey)
                self.assertEqual(profs[pkey]["loop_layer_labels"], {"1": "40L", "2": "56L", "3": "72L"}, pkey)

            # Qwen3.8 models preserve existing 64L/80L/96L and default omega 0.15
            for mkey in ("quality", "speed", "max", "light"):
                row = rows[mkey]
                self.assertTrue(row["loop_supported"], mkey)
                self.assertEqual(row["loop_arch"], "qwen3.8", mkey)
                self.assertEqual(row["loop_layer_labels"], {"1": "64L", "2": "80L", "3": "96L"}, mkey)
                self.assertAlmostEqual(row["loop_size_mb"], 251.0, places=1, msg=mkey)
                self.assertAlmostEqual(row["loop_default_omega"], 0.15, places=2, msg=mkey)

            # Inkling-2 and Gemma 4 remain unsupported
            for mkey in ("inkling2", "gemma4"):
                self.assertFalse(rows[mkey]["loop_supported"], mkey)
                self.assertIsNone(rows[mkey]["loop_layer_labels"], mkey)


@unittest.skipIf(QS is None, "quickstart/quickstart.py not found")
class TestQwen4LoopDownloadAndSha256(unittest.TestCase):
    def test_discovery_prefers_model_dir_then_cache_dir(self):
        with tempfile.TemporaryDirectory(prefix="yskn_q4_loop_find_") as td:
            root = Path(td)
            mdir = _make_legacy_v1_qwen4_folder(root / "model_v1")
            cache_base = root / "cache_root"
            cache_dir = cache_base / "loop_adapters" / QS.QWEN4_LOOP_VERSION
            with mock.patch.dict(os.environ, {"YASAKANI_CACHE_DIR": str(cache_base)}, clear=False):
                self.assertIsNone(QS.find_qwen4_loop_adapter(model_dir=str(mdir), home=str(root / "home")))
                self.assertEqual(Path(QS.qwen4_loop_cache_dir()).resolve(), cache_dir.resolve())

                # Cache file discovered when present
                cache_dir.mkdir(parents=True, exist_ok=True)
                cached_file = cache_dir / QS.QWEN4_LOOP_FILENAME
                cached_file.write_bytes(b"cached-q4-adapter")
                self.assertEqual(
                    Path(QS.find_qwen4_loop_adapter(model_dir=str(mdir), home=str(root / "home"))).resolve(),
                    cached_file.resolve(),
                )

                # <model_dir>/loop_adapter/ckpt_best.safetensors takes precedence over cache
                in_model = mdir / "loop_adapter" / QS.QWEN4_LOOP_FILENAME
                in_model.parent.mkdir(parents=True, exist_ok=True)
                in_model.write_bytes(b"model-dir-q4-adapter")
                self.assertEqual(
                    Path(QS.find_qwen4_loop_adapter(model_dir=str(mdir), home=str(root / "home"))).resolve(),
                    in_model.resolve(),
                )

    def test_mock_download_progress_sha256_pass_and_corrupt_rejection_cleanup(self):
        ui = _NullUI()
        payload = b"valid-qwen4-loop-safetensors-payload" * 64
        meta_bytes = b'{"format":"looped-qwen4-exp-v1","max_passes":8}\n'
        good_sha = hashlib.sha256(payload).hexdigest()

        with tempfile.TemporaryDirectory(prefix="yskn_q4_loop_dl_") as td:
            root = Path(td)
            cache_base = root / "cache"
            cache_dir = cache_base / "loop_adapters" / QS.QWEN4_LOOP_VERSION
            fetched_urls = []
            prog_events = []

            def fake_fetch_corrupt(url, dst, progress=None, cancel_event=None):
                fetched_urls.append(url)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                data = b"CORRUPTED-ADAPTER" if "safetensors" in url else meta_bytes
                Path(dst).write_bytes(data)
                if progress is not None:
                    progress(len(data), len(data), 42.0, 0.0)

            def fake_fetch_valid(url, dst, progress=None, cancel_event=None):
                fetched_urls.append(url)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                data = payload if "safetensors" in url else meta_bytes
                Path(dst).write_bytes(data)
                if progress is not None:
                    progress(len(data) // 2, len(data), 85.0, 0.5)
                    progress(len(data), len(data), 90.0, 0.0)

            with mock.patch.dict(os.environ, {"YASAKANI_CACHE_DIR": str(cache_base)}, clear=False), \
                 mock.patch.object(QS, "QWEN4_LOOP_SHA256", good_sha):
                # 1. Corrupt download is rejected, temp files deleted, and final file is NOT created
                p_bad, ok_bad, err_bad = QS.ensure_qwen4_loop_adapter(
                    ui, home=str(root / "home"), fetch=fake_fetch_corrupt,
                    progress_cb=lambda **kw: prog_events.append(kw),
                )
                self.assertFalse(ok_bad)
                self.assertIsNone(p_bad)
                self.assertIsNotNone(err_bad)
                self.assertIn("SHA-256 mismatch", err_bad)
                self.assertFalse((cache_dir / QS.QWEN4_LOOP_FILENAME).exists())
                self.assertFalse((cache_dir / (QS.QWEN4_LOOP_FILENAME + ".tmp")).exists())
                self.assertFalse((cache_dir / (QS.QWEN4_LOOP_META_FILENAME + ".tmp")).exists())

                # 2. Valid download succeeds with progress events, SHA-256 verification, and meta file saved
                fetched_urls.clear()
                prog_events.clear()
                p_ok, ok_ok, err_ok = QS.ensure_qwen4_loop_adapter(
                    ui, home=str(root / "home"), fetch=fake_fetch_valid,
                    progress_cb=lambda **kw: prog_events.append(kw),
                )
                self.assertTrue(ok_ok, err_ok)
                self.assertIsNone(err_ok)
                self.assertEqual(Path(p_ok).resolve(), (cache_dir / QS.QWEN4_LOOP_FILENAME).resolve())
                self.assertEqual(Path(p_ok).read_bytes(), payload)
                self.assertEqual((cache_dir / QS.QWEN4_LOOP_META_FILENAME).read_bytes(), meta_bytes)
                self.assertEqual(fetched_urls, [QS.QWEN4_LOOP_META_URL, QS.QWEN4_LOOP_URL])
                phases = [e.get("phase") for e in prog_events]
                self.assertIn("loop_download", phases)
                self.assertIn("verifying", phases)
                self.assertTrue(any(e.get("verify_pct") == 100.0 for e in prog_events))

                # 3. Second call hits verified cache with 0 network downloads
                fetched_urls.clear()
                p_hit, ok_hit = QS.ensure_loop_adapter(
                    ui, str(root / "home"), fetch=fake_fetch_valid,
                    model="qwen4-35b-a3b-max-quality-32gb",
                )
                self.assertTrue(ok_hit)
                self.assertEqual(Path(p_hit).resolve(), Path(p_ok).resolve())
                self.assertEqual(fetched_urls, [])

                # 4. Pre-existing corrupted cache file is auto-cleaned and re-downloaded cleanly
                Path(p_ok).write_bytes(b"bit-rot")
                fetched_urls.clear()
                p_fixed, ok_fixed, err_fixed = QS.ensure_qwen4_loop_adapter(
                    ui, home=str(root / "home"), fetch=fake_fetch_valid,
                )
                self.assertTrue(ok_fixed, err_fixed)
                self.assertEqual(Path(p_fixed).read_bytes(), payload)
                self.assertEqual(len(fetched_urls), 2)


@unittest.skipIf(QS is None, "quickstart/quickstart.py not found")
class TestQwen4LoopContextAndRestartEnv(unittest.TestCase):
    def test_safe_context_fallback_and_lane2_planner_integration(self):
        # 1. Standalone fallback across 32/24/16/12 GB cards (design_looped_qwen4_ja.md Sec 6.3)
        gpu32 = {"total": 32607, "used": 800}
        gpu24 = {"total": 24564, "used": 800}
        gpu16 = {"total": 16384, "used": 400}
        gpu12 = {"total": 12288, "used": 300}

        p32_t3 = QS.plan_qwen4_safe_context("qwen4-35b-a3b-max-quality-32gb", gpu=gpu32, loop_passes=3, dflash2=True, planner=False)
        self.assertEqual(p32_t3["max_ctx"], 1_048_576)
        self.assertEqual(p32_t3["kv_bytes_per_tok"], 5760 + 2 * 2308)
        self.assertAlmostEqual(p32_t3["loop_vram_overhead_mib"], 125.9, places=1)
        self.assertFalse(p32_t3["used_planner"])

        p24_t1 = QS.plan_qwen4_safe_context("qwen4-35b-a3b-quality-24gb", gpu=gpu24, loop_passes=1, dflash2=True, planner=False)
        p24_t2 = QS.plan_qwen4_safe_context("qwen4-35b-a3b-quality-24gb", gpu=gpu24, loop_passes=2, dflash2=True, planner=False)
        p24_t3 = QS.plan_qwen4_safe_context("qwen4-35b-a3b-quality-24gb", gpu=gpu24, loop_passes=3, dflash2=True, planner=False)
        self.assertGreaterEqual(p24_t1["max_ctx"], p24_t2["max_ctx"])
        self.assertGreaterEqual(p24_t2["max_ctx"], p24_t3["max_ctx"])
        self.assertGreaterEqual(p24_t3["max_ctx"], 262_144)

        p16_t3 = QS.plan_qwen4_safe_context("qwen4-35b-a3b-balanced-16gb", gpu=gpu16, loop_passes=3, dflash2=False, planner=False)
        self.assertGreaterEqual(p16_t3["max_ctx"], 16_384)
        self.assertLessEqual(p16_t3["max_ctx"], 65_536)

        p12_t1 = QS.plan_qwen4_safe_context("qwen4-35b-a3b-compact-12gb", gpu=gpu12, loop_passes=1, dflash2=False, planner=False)
        p12_t3 = QS.plan_qwen4_safe_context("qwen4-35b-a3b-compact-12gb", gpu=gpu12, loop_passes=3, dflash2=False, planner=False)
        self.assertGreaterEqual(p12_t1["max_ctx"], p12_t3["max_ctx"])
        self.assertGreaterEqual(p12_t3["max_ctx"], 16_384)

        # 2. Legacy plan_qwen4 (without loop_passes arg) cleanly falls back instead of raising TypeError
        def legacy_planner(vram_total_mib=None, vram_free_mib=None, profile=None, **_unused_not_allowed):
            raise AssertionError("should not be called when signature lacks loop_passes")

        def legacy_planner_exact(vram_total_mib=None, vram_free_mib=None, profile=None):
            raise AssertionError("should not be called when signature lacks loop_passes")

        p_fb = QS.plan_qwen4_safe_context(
            "qwen4-35b-a3b-max-quality-32gb", gpu=gpu32, loop_passes=3, planner=legacy_planner_exact,
        )
        self.assertFalse(p_fb["used_planner"])
        self.assertEqual(p_fb["max_ctx"], 1_048_576)

        # 3. Lane 2 plan_qwen4(..., loop_passes=T) is invoked directly when signature supports it
        seen = {}

        def lane2_planner(vram_total_mib=None, vram_free_mib=None, profile=None, weights_bytes=None,
                          kv_mode="rotg4", drafter="off", vision="off", ram_total_mib=None,
                          ram_avail_mib=None, loop_passes=1):
            seen["profile"] = profile
            seen["loop_passes"] = loop_passes
            return types.SimpleNamespace(max_ctx=524_288, kv_bytes_per_tok=10_376)

        p_l2 = QS.plan_qwen4_safe_context(
            "qwen4-35b-a3b-quality-24gb", gpu=gpu24, loop_passes=3, planner=lane2_planner,
        )
        self.assertTrue(p_l2["used_planner"])
        self.assertEqual(seen, {"profile": "p2_lnord4", "loop_passes": 3})
        self.assertEqual(p_l2["max_ctx"], 524_288)
        self.assertEqual(p_l2["kv_bytes_per_tok"], 10_376)

    def test_restart_env_and_command_for_qwen4_t3_and_clean_t1_reset(self):
        gpu24 = {"total": 24564, "used": 800}
        with tempfile.TemporaryDirectory(prefix="yskn_q4_loop_env_") as td:
            root = Path(td)
            mdir = _make_legacy_v1_qwen4_folder(root / "q4_v1", "qwen4-35b-a3b-quality-24gb")
            adapter = root / "ckpt_best.safetensors"
            adapter.write_bytes(b"stub-adapter")
            base_env = {"PATH": os.environ.get("PATH", ""), "YASAKANI_QWEN4_DLL": "/fake/libyskn_qwen4.so"}

            # T=3: sets YSKN_LOOP_ADAPTER, YSKN_LOOP_PASSES=3, YSKN_LOOP_OMEGA=0.0, safe max_ctx
            cmd3, env3, eff3, q4_info, is_q4, ctx_plan = QS.build_serve_command_and_env(
                "python", base_env, str(mdir), "/fake/yskn.dll", "qwen4-35b-a3b-quality-24gb",
                8765, home=str(root), loop_passes=3, loop_adapter=str(adapter), gpu=gpu24,
            )
            self.assertEqual(eff3, 3)
            self.assertTrue(is_q4)
            self.assertIsNotNone(q4_info)
            self.assertIsNotNone(ctx_plan)
            self.assertEqual(env3["YSKN_LOOP_ADAPTER"], os.path.abspath(str(adapter)))
            self.assertEqual(env3["YSKN_LOOP_PASSES"], "3")
            self.assertEqual(env3["YSKN_LOOP_OMEGA"], "0.0")
            self.assertEqual(env3["YSKN_Q4_MAX_CTX"], str(ctx_plan["max_ctx"]))
            self.assertIn("--loop", cmd3)
            self.assertIn("3", cmd3)
            self.assertIn("--loop-adapter", cmd3)
            self.assertIn("--loop-omega", cmd3)
            self.assertIn("0.0", cmd3)
            self.assertIn("--max-ctx", cmd3)

            # T=1 reset: clears YSKN_LOOP_ADAPTER / YSKN_LOOP_PASSES / YSKN_LOOP_OMEGA / YSKN_Q4_MAX_CTX
            cmd1, env1, eff1, _, is_q4_1, ctx1 = QS.build_serve_command_and_env(
                "python", env3, str(mdir), "/fake/yskn.dll", "qwen4-35b-a3b-quality-24gb",
                8765, home=str(root), loop_passes=1, loop_adapter=str(adapter), gpu=gpu24,
            )
            self.assertEqual(eff1, 1)
            self.assertTrue(is_q4_1)
            self.assertIsNone(ctx1)
            for key in (
                "YSKN_LOOP_ADAPTER", "YSKN_Q4_LOOP_ADAPTER", "YSKN_LOOP_PASSES", "YSKN_LOOP_OMEGA",
                "YASAKANI_LOOP", "YASAKANI_LOOP_ADAPTER", "YASAKANI_LOOP_OMEGA", "YSKN_Q4_MAX_CTX",
            ):
                self.assertNotIn(key, env1, key)
            self.assertNotIn("--loop", cmd1)
            self.assertNotIn("--loop-adapter", cmd1)
            self.assertNotIn("--max-ctx", cmd1)

            # Qwen3.8 T=3 retains omega=0.15 and YSKN_LOOP_THINK_ONLY=1
            q38_dir = root / "q38"
            q38_dir.mkdir()
            (q38_dir / "yasakani.json").write_text('{"architecture":"qwen3_5"}', encoding="utf-8")
            cmd_q38, env_q38, eff_q38, _, is_q4_38, _ = QS.build_serve_command_and_env(
                "python", base_env, str(q38_dir), "/fake/yskn.dll", "quality",
                8765, home=str(root), loop_passes=3, loop_adapter=str(adapter), gpu=gpu24,
            )
            self.assertFalse(is_q4_38)
            self.assertEqual(eff_q38, 3)
            self.assertEqual(env_q38["YSKN_LOOP_PASSES"], "3")
            self.assertEqual(env_q38["YSKN_LOOP_OMEGA"], "0.15")
            self.assertEqual(env_q38["YSKN_LOOP_THINK_ONLY"], "1")
            self.assertNotIn("--loop-omega", cmd_q38)


@unittest.skipIf(QS is None, "quickstart/quickstart.py not found")
class TestQwen4LoopHttpEndpoints(unittest.TestCase):
    def test_webchat_config_loop_endpoint_and_v1_custom_folder_switch(self):
        mkey = "qwen4-35b-a3b-balanced-16gb"
        gpu16 = {"index": 0, "uuid": "GPU-q4-0", "name": "NVIDIA GeForce RTX 4080", "cc": (8, 9),
                 "total": 16384, "used": 400, "driver": "580.88"}
        with tempfile.TemporaryDirectory(prefix="yskn_q4_http_loop_") as td:
            home = Path(td)
            _make_legacy_v1_qwen4_folder(home / "models" / mkey, mkey)
            watch = QS.GpuWatch(gpu16, query=lambda: [dict(gpu16)])
            args = QS.parse_args(["--skip-checks"])
            mgr = QS.SetupManager(
                _NullUI(), args, str(home), str(home / "state.json"),
                {"model": mkey, "models_downloaded": {mkey: True}, "models_ok": {mkey: True}},
                lambda: None, gpu16, watch, "other", 13000, None, str(home),
            )
            ctrl = QS.ControlRequest()
            sess = QS.WebSession(
                mkey, engine_port=18765, installed=(mkey, "quality", "gemma4"),
                available=QS.MODEL_ORDER, loop_passes=1, loop_installed=False, is_qwen4=True,
            )
            port = QS.pick_port(29710)
            handler = QS.make_web_handler(
                b"<html></html>",
                {"lang": "ja", "model": mkey, "version": QS.QS_VERSION, "storage_dir": str(home), "is_qwen4": True},
                None, port, None, ctrl, sess, gpu=watch, setup=mgr,
            )
            srv = QS.LocalServer(("127.0.0.1", port), handler)
            threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True).start()
            try:
                own = {"Host": f"127.0.0.1:{port}", "Origin": f"http://127.0.0.1:{port}"}
                with mock.patch.dict(os.environ, {"YASAKANI_CACHE_DIR": str(home / "cache")}, clear=False):
                    # 1. GET /webchat/config reports Qwen4 40L/56L/72L metadata & omega 0.0
                    code, raw, _ = _http_req(port, "GET", "/webchat/config", own)
                    self.assertEqual(code, 200)
                    cfg = json.loads(raw)
                    self.assertTrue(cfg["is_qwen4"])
                    self.assertTrue(cfg["loop_supported"])
                    self.assertEqual(cfg["loop_arch"], "qwen4")
                    self.assertEqual(cfg["loop_layer_labels"], {"1": "40L", "2": "56L", "3": "72L"})
                    self.assertAlmostEqual(cfg["loop_size_mb"], 48.9, places=1)
                    self.assertEqual(cfg["loop_repo"], "sliderforthewin/Looped-Qwen4-35B-A3B")
                    self.assertEqual(cfg["loop_license"], "MIT")
                    self.assertEqual(cfg["loop_default_omega"], 0.0)
                    tok = cfg["control_token"]
                    self.assertTrue(tok)
                    auth = dict(own, **{QS.ControlRequest.HEADER: tok})

                    # 2. GET /webchat/setup/state reports Qwen4 loop_specs and v2 upgrade untouched
                    code, raw, _ = _http_req(port, "GET", "/webchat/setup/state", own)
                    self.assertEqual(code, 200)
                    st = json.loads(raw)
                    self.assertEqual(st["loop_specs"]["qwen4"]["layer_labels"], {"1": "40L", "2": "56L", "3": "72L"})
                    self.assertEqual(st["loop_specs"]["qwen3.8"]["layer_labels"], {"1": "64L", "2": "80L", "3": "96L"})
                    row_q4 = {m["key"]: m for m in st["models"]}[mkey]
                    self.assertTrue(row_q4["loop_supported"])
                    self.assertTrue(row_q4["v2_upgrade_available"])

                    # 3. Validation errors on POST /webchat/loop leave token valid
                    code, _, _ = _http_req(port, "POST", "/webchat/loop", auth, json.dumps({"loop": 1}).encode())
                    self.assertEqual(code, 409)
                    code, _, _ = _http_req(port, "POST", "/webchat/loop", auth, json.dumps({"loop": 9}).encode())
                    self.assertEqual(code, 400)
                    code, _, _ = _http_req(port, "POST", "/webchat/loop", auth, json.dumps({"model": "gemma4", "loop": 2}).encode())
                    self.assertEqual(code, 400)

                    # 4. Valid POST /webchat/loop {"loop": 3} returns 202 with 72L & omega=0.0
                    code, raw, _ = _http_req(port, "POST", "/webchat/loop", auth, json.dumps({"loop": 3}).encode())
                    self.assertEqual(code, 202, raw)
                    ans = json.loads(raw)
                    self.assertEqual(ans["model"], mkey)
                    self.assertEqual(ans["loop"], 3)
                    self.assertEqual(ans["arch"], "qwen4")
                    self.assertEqual(ans["layer_label"], "72L")
                    self.assertEqual(ans["default_omega"], 0.0)
                    self.assertTrue(ctrl.event.wait(5), "switch was not handed to the launcher")
                    self.assertEqual(ctrl.action, "switch")
                    self.assertEqual(ctrl.loop_passes, 3)
            finally:
                QS.close_page_server(srv)

    def test_custom_v1_qwen4_folder_session_accepts_loop_switch(self):
        ctrl = QS.ControlRequest()
        sess = QS.WebSession("custom", engine_port=18765, loop_passes=1, loop_installed=True, is_qwen4=True)
        port = QS.pick_port(29730)
        handler = QS.make_web_handler(
            b"<html></html>",
            {"lang": "en", "model": "custom", "version": QS.QS_VERSION, "is_qwen4": True},
            None, port, None, ctrl, sess,
        )
        srv = QS.LocalServer(("127.0.0.1", port), handler)
        threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True).start()
        try:
            own = {"Host": f"127.0.0.1:{port}", "Origin": f"http://127.0.0.1:{port}"}
            code, raw, _ = _http_req(port, "GET", "/webchat/config", own)
            self.assertEqual(code, 200)
            cfg = json.loads(raw)
            self.assertTrue(cfg["loop_supported"])
            self.assertEqual(cfg["loop_layer_labels"], {"1": "40L", "2": "56L", "3": "72L"})
            auth = dict(own, **{QS.ControlRequest.HEADER: cfg["control_token"]})
            code, raw, _ = _http_req(
                port, "POST", "/webchat/switch_model", auth,
                json.dumps({"model": "custom", "loop": 2}).encode(),
            )
            self.assertEqual(code, 202, raw)
            self.assertEqual(ctrl.model, "custom")
            self.assertEqual(ctrl.loop_passes, 2)
        finally:
            QS.close_page_server(srv)

    def test_setup_manager_install_loop_downloads_qwen4_adapter_and_sets_selected_loop(self):
        mkey = "qwen4-35b-a3b-balanced-16gb"
        gpu16 = {"index": 0, "uuid": "GPU-q4-1", "name": "Tesla V100-SXM2-16GB", "cc": (7, 0),
                 "total": 16384, "used": 250, "driver": "580.88"}
        payload = b"qwen4-setup-manager-loop-adapter" * 32
        good_sha = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory(prefix="yskn_q4_setup_loop_") as td:
            home = Path(td)
            _make_legacy_v1_qwen4_folder(home / "models" / mkey, mkey)
            edir = home / "engine"
            edir.mkdir(parents=True)
            for fn, b in (("yskn.dll", b"MZ"), ("yskn_qwen4.dll", b"MZ"), ("libyskn.so", b"\x7fELF"), ("libyskn_qwen4.so", b"\x7fELF")):
                (edir / fn).write_bytes(b)
            (edir / "pyproject.toml").write_text("[project]\nname='yasakani'\n", encoding="utf-8")
            vpy = Path(QS.venv_python(str(home / "venv")))
            vpy.parent.mkdir(parents=True, exist_ok=True)
            vpy.write_bytes(b"")

            st = {
                "engine_sha": QS.ENGINE_SHA256,
                "venv_ok": True,
                "model": mkey,
                "models_downloaded": {mkey: True},
                "models_ok": {mkey: True},
            }
            watch = QS.GpuWatch(gpu16, query=lambda: [dict(gpu16)])
            args = QS.parse_args(["--skip-checks"])
            mgr = QS.SetupManager(
                _NullUI(), args, str(home), str(home / "state.json"), st, lambda: None,
                gpu16, watch, "other", 13000, None, str(home),
            )
            fetched = []

            def fake_dl(url, dst, progress=None, cancel_event=None):
                fetched.append(url)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                data = payload if "safetensors" in url else b'{"format":"looped-qwen4-exp-v1"}'
                Path(dst).write_bytes(data)
                if progress is not None:
                    progress(len(data), len(data), 100.0, 0.0)

            cache_base = home / "cache"
            try:
                with mock.patch.dict(os.environ, {"YASAKANI_CACHE_DIR": str(cache_base)}, clear=False), \
                     mock.patch.object(QS, "QWEN4_LOOP_SHA256", good_sha), \
                     mock.patch.object(QS, "download", fake_dl), \
                     mock.patch.object(QS, "pillow_ok", return_value=True), \
                     mock.patch.object(QS, "linux_venv_needs_update", return_value=(False, "fp")):
                    code, resp = mgr.start(mkey, install_loop=True)
                    self.assertEqual(code, 202, resp)
                    self.assertTrue(resp["install_loop"])
                    self.assertTrue(mgr.done_event.wait(10), mgr.state())
                    self.assertEqual(mgr.selected_loop, 2)
                    self.assertEqual(st["loop_passes"], 2)
                    self.assertEqual(fetched, [QS.QWEN4_LOOP_META_URL, QS.QWEN4_LOOP_URL])
                    cur_state = mgr.state()
                    self.assertTrue(cur_state["loop_installed_qwen4"])
                    self.assertFalse(cur_state["loop_installed_qwen38"])
            finally:
                mgr.cancel()
                if mgr._thread is not None:
                    mgr._thread.join(timeout=3)


@unittest.skipIf(QS is None, "quickstart/quickstart.py not found")
class TestChatHtmlQwen4LoopUI(unittest.TestCase):
    def test_chat_html_node_check_i18n_symmetry_csp_and_layer_labels(self):
        html = CHAT_HTML.read_text(encoding="utf-8")

        # 1. CSP compliance: no inline event handler attributes in HTML markup outside <script>
        markup = re.sub(r"<script>.*</script>", "", html, flags=re.S)
        self.assertIsNone(re.search(r"\son[a-z]+\s*=", markup, flags=re.I), "inline event handler violates PAGE_CSP")

        # 2. Required Qwen4 LOOPthinking UI & preserved v2-upgrade / ROCm markers
        for marker in (
            "+48.9 MB (MIT: sliderforthewin/Looped-Qwen4-35B-A3B)",
            "lp_pop_title_q4",
            "lp_hint_dl_q4",
            "lp_hint_ok_q4",
            "wiz_loop_lbl_q4",
            "loopModeLabel",
            "isLoopQwen4",
            # Non-destructive checks: Lane F v1->v2 upgrade & ROCm + Qwen3.8 LOOP markers preserved
            "v2_upgrade_available",
            "startV2Upgrade",
            "v2-upg-btn",
            "wiz_drv_rocm",
            "lp_hint_dl",
            "lp_hint_ok",
            "T=1（標準 64L）/ T=2（80L）/ T=3（96L）",
            "T=1（標準 40L）/ T=2（56L）/ T=3（72L）",
        ):
            self.assertIn(marker, html, marker)

        node = shutil.which("node")
        if not node:
            self.skipTest("node is not on PATH")

        script = re.search(r"<script>(.*)</script>", html, re.S).group(1)
        with tempfile.TemporaryDirectory(prefix="yskn_q4_loop_js_") as td:
            js_file = Path(td) / "chat.js"
            js_file.write_text(script, encoding="utf-8")
            r = subprocess.run([node, "--check", str(js_file)], capture_output=True, text=True, timeout=30)
            self.assertEqual(r.returncode, 0, r.stderr)

            # Evaluate TEXT symmetry + loopLayers + loopLayersFor + loopModeLabel for both Qwen4 and Qwen3.8 in JA and EN
            text_obj = re.search(r"const CSV = [^\n]+\nconst TEXT = \{.*?\n\};", script, re.S).group(0)
            loop_fns = re.search(
                r"function isLoopQwen4\(\) \{[^\n]+\}\n"
                r"function loopLayers\(T\) \{[^\n]+\}\n"
                r"function loopLayersFor\(T, forQwen4\) \{[^\n]+\}\n"
                r"function loopModeLabel\(T, forQwen4\) \{[^\n]+\}",
                script,
            )
            self.assertIsNotNone(loop_fns, "loop helper functions not found in chat.html")
            harness = "\n".join([
                text_obj,
                "const jaKeys = Object.keys(TEXT.ja).sort();",
                "const enKeys = Object.keys(TEXT.en).sort();",
                "const onlyJa = jaKeys.filter(k => !(k in TEXT.en));",
                "const onlyEn = enKeys.filter(k => !(k in TEXT.ja));",
                "let cfg = { loop_arch: 'qwen4', is_qwen4: true, model: 'qwen4-35b-a3b-max-quality-32gb' };",
                "const qwen4 = () => cfg.is_qwen4 === true;",
                "let L = TEXT.ja;",
                "const t = (k, v) => String(L[k] !== undefined ? L[k] : k).replace(/\\{(\\w+)\\}/g, (m, a) => (v && a in v ? v[a] : m));",
                loop_fns.group(0),
                "const q4Ja = [1, 2, 3].map(n => loopModeLabel(n));",
                "const q4Layers = [1, 2, 3].map(n => loopLayers(n));",
                "L = TEXT.en;",
                "const q4En = [1, 2, 3].map(n => loopModeLabel(n));",
                "cfg = { loop_arch: 'qwen3.8', is_qwen4: false, model: 'quality' };",
                "const q38En = [1, 2, 3].map(n => loopModeLabel(n));",
                "const q38Layers = [1, 2, 3].map(n => loopLayers(n));",
                "L = TEXT.ja;",
                "const q38Ja = [1, 2, 3].map(n => loopModeLabel(n));",
                "console.log(JSON.stringify({ onlyJa, onlyEn, q4Ja, q4En, q4Layers, q38Ja, q38En, q38Layers }));",
            ])
            h_file = Path(td) / "loop_labels.js"
            h_file.write_text(harness, encoding="utf-8")
            r2 = subprocess.run([node, str(h_file)], capture_output=True, text=True, timeout=30)
            self.assertEqual(r2.returncode, 0, r2.stderr)
            out = json.loads(r2.stdout)
            self.assertEqual(out["onlyJa"], [], "JA-only TEXT keys: %r" % (out["onlyJa"],))
            self.assertEqual(out["onlyEn"], [], "EN-only TEXT keys: %r" % (out["onlyEn"],))
            self.assertEqual(out["q4Layers"], [40, 56, 72])
            self.assertEqual(out["q38Layers"], [64, 80, 96])
            self.assertEqual(out["q4Ja"], ["標準 (T=1 / 40L)", "LOOPthinking (T=2 / 56L)", "LOOPthinking+ (T=3 / 72L)"])
            self.assertEqual(out["q4En"], ["Standard (T=1 / 40L)", "LOOPthinking (T=2 / 56L)", "LOOPthinking+ (T=3 / 72L)"])
            self.assertEqual(out["q38Ja"], ["標準 (T=1 / 64L)", "LOOPthinking (T=2 / 80L)", "LOOPthinking+ (T=3 / 96L)"])
            self.assertEqual(out["q38En"], ["Standard (T=1 / 64L)", "LOOPthinking (T=2 / 80L)", "LOOPthinking+ (T=3 / 96L)"])


if __name__ == "__main__":
    unittest.main()
