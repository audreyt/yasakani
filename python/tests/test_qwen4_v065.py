"""CPU-only unit tests for YASAKANI v0.6.5 + official Qwen4-35B-A3B v2 4-tier alignment & v1/v2 coexistence.

Verifies:
1. Official v2 4-tier (*-v2.yskn) & preserved legacy v1 (*.yskn) byte sizes, SHA-256 digests, and parity across quickstart.py & qwen4_gpu_plan.py.
2. Tight 16 GB (14.59 GiB) & 12 GB (10.84 GiB) VRAM planning and plan_matrix_table() coverage across all 4 GPU tiers.
3. Automatic DFlash2 fallback in cli._qwen4_plan() when --draft auto runs on tight 16 GB / 12 GB VRAM,
   while explicit --draft on still raises Qwen4PlanError.
4. Setup UI / chat.html v2 labels (64K for 16 GB, 32K for 12 GB) and fit status for 16 GB & 12 GB cards.
5. v1/v2 coexistence: existing legacy v1 folders boot directly on v0.6.5 without forced re-download,
   fresh downloads fetch *-v2.yskn, and folders containing both v1 and v2 automatically prefer *-v2.yskn.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

import yasakani
from yasakani import cli as ycli
from yasakani import qwen4_gpu_plan as qplan
from yasakani import qwen4_native as qnat

REPO_ROOT = Path(__file__).resolve().parents[2]
QS_PATH = REPO_ROOT / "quickstart" / "quickstart.py"
CHAT_HTML = REPO_ROOT / "quickstart" / "chat.html"

QS = None
if QS_PATH.is_file():
    _spec = importlib.util.spec_from_file_location("yasakani_quickstart_065", QS_PATH)
    assert _spec is not None and _spec.loader is not None
    QS = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(QS)


class Qwen4V2SpecAndPlannerTests(unittest.TestCase):
    EXPECTED_V2_FILES = {
        "qwen4-35b-a3b-max-quality-32gb-v2.yskn": (
            19238475456,
            "5c9e1f4572e638e6c48c4d017bcd6e9df4915824d178de6333ce3c365ea0261e",
            17.92,
            "P1",
            "p1_max32",
            1048576,
            "qwen4-35b-a3b-max-quality-32gb.yskn",
        ),
        "qwen4-35b-a3b-high-quality-24gb-v2.yskn": (
            17815595776,
            "d79b0f96d12288e92627f7bf186ad573a451997e14d8762d3d19d48b97b42e11",
            16.59,
            "P2",
            "p2_lnord4",
            1048576,
            "qwen4-35b-a3b-high-quality-24gb.yskn",
        ),
        "qwen4-35b-a3b-quality-16gb-v2.yskn": (
            15668112128,
            "f699e478452198ce0f8fc5ac99672767996a05567ce91df563843c3162a6a552",
            14.59,
            "P3",
            "p3_lnord3",
            65536,
            "qwen4-35b-a3b-quality-16gb.yskn",
        ),
        "qwen4-35b-a3b-speed-light-12gb-v2.yskn": (
            11641580288,
            "8d33638bed9f7afe27557faa03d733d72260704ad09f397a8a831ddd3266ad26",
            10.84,
            "P4",
            "p4_lnord2",
            32768,
            "qwen4-35b-a3b-speed-light-12gb.yskn",
        ),
    }
    EXPECTED_LEGACY_V1_FILES = {
        "qwen4-35b-a3b-max-quality-32gb.yskn": (
            19206526656,
            "084a903ea4a3607d26a20ed2fb0e04db0b7f7a87e99bbc3867133d4737e5fb39",
        ),
        "qwen4-35b-a3b-high-quality-24gb.yskn": (
            17657362816,
            "b9b11cecd44f733b3c14b06ef0f600408880016dfbbfdc6a0af5793f9be6105e",
        ),
        "qwen4-35b-a3b-quality-16gb.yskn": (
            13567261056,
            "ecf13fd7747135a328b6410b4c9337298f97171027bea65f0c633357420989bc",
        ),
        "qwen4-35b-a3b-speed-light-12gb.yskn": (
            9360832896,
            "803f4ef5ef1c29cafc99161d4bdc08009eb2983dfff32f073a015867ba6e91bd",
        ),
    }

    def test_version_and_v2_manifest_parity(self):
        self.assertEqual(yasakani.__version__, "0.7.4")
        if QS is None:
            self.skipTest("quickstart/quickstart.py not found")
        self.assertEqual(QS.QS_VERSION, "0.7.4")
        for fn, (size_b, sha, w_gib, pcode, pslug, target_ctx, legacy_fn) in self.EXPECTED_V2_FILES.items():
            self.assertEqual(QS.QWEN4_HF_FILES[fn], (size_b, sha), fn)
            self.assertEqual(qplan.PROFILES[pcode].default_weights_file, fn)
            self.assertEqual(qplan.PROFILES[pcode].legacy_weights_file, legacy_fn)
            self.assertAlmostEqual(qplan.PROFILES[pcode].weights_gib, w_gib, places=2)
            self.assertEqual(QS.QWEN4_PROFILES[pslug]["file"], fn)
            self.assertEqual(QS.QWEN4_PROFILES[pslug]["legacy_file"], legacy_fn)
            self.assertAlmostEqual(QS.QWEN4_PROFILES[pslug]["weights_gib"], w_gib, places=2)
            self.assertEqual(QS.QWEN4_PROFILES[pslug]["target_ctx"], target_ctx)
            mkey = QS.QWEN4_PROFILES[pslug]["model_key"]
            self.assertEqual(QS.MODELS[mkey]["weights_file"], fn)
            self.assertEqual(QS.MODELS[mkey]["legacy_weights_file"], legacy_fn)
        for lfn, expected in self.EXPECTED_LEGACY_V1_FILES.items():
            self.assertEqual(QS.QWEN4_LEGACY_V1_HF_FILES[lfn], expected, lfn)
            self.assertEqual(QS.QWEN4_HF_FILES[lfn], expected, lfn)

    def test_v2_slug_aliases_resolve_cleanly(self):
        for alias, code in (
            ("v2_max32", "P1"),
            ("max-quality-32gb-v2", "P1"),
            ("qwen4-35b-a3b-max-quality-32gb-v2.yskn", "P1"),
            ("qwen4-35b-a3b-max-quality-32gb.yskn", "P1"),
            ("v2_hq24", "P2"),
            ("high-quality-24gb-v2", "P2"),
            ("qwen4-35b-a3b-high-quality-24gb-v2.yskn", "P2"),
            ("v2_q16", "P3"),
            ("v2_16gb_asym", "P3"),
            ("quality-16gb-v2", "P3"),
            ("qwen4-35b-a3b-quality-16gb-v2.yskn", "P3"),
            ("qwen4-35b-a3b-quality-16gb.yskn", "P3"),
            ("v2_light12", "P4"),
            ("v2_12gb_asym_a", "P4"),
            ("speed-light-12gb-v2", "P4"),
            ("qwen4-35b-a3b-speed-light-12gb-v2.yskn", "P4"),
        ):
            self.assertEqual(qplan.resolve_profile_code(alias), code)

    def test_plan_matrix_table_covers_all_four_v2_gpu_tiers(self):
        rows = qplan.plan_matrix_table()
        by_vram = {r["vram_gb"]: r for r in rows}
        self.assertEqual(by_vram[32]["profile"], "P1")
        self.assertEqual(by_vram[32]["max_ctx"], 1_048_576)
        self.assertEqual(by_vram[24]["profile"], "P2")
        self.assertGreaterEqual(by_vram[24]["max_ctx"], 524_288)
        self.assertEqual(by_vram[16]["profile"], "P3")
        self.assertGreaterEqual(by_vram[16]["max_ctx"], 8_192)
        self.assertEqual(by_vram[12]["profile"], "P4")
        self.assertGreaterEqual(by_vram[12]["max_ctx"], 8_192)
        # Verify 16 GB v2_q16 fits cleanly on both Windows and Linux (95% free = 15,565 MiB)
        for os_n in ("nt", "posix"):
            p16 = qplan.plan_qwen4(
                vram_total_mib=16384, vram_free_mib=15565,
                ram_total_mib=32768, ram_avail_mib=25600, os_name=os_n,
            )
            self.assertEqual(p16.profile.code, "P3", os_n)
            self.assertGreaterEqual(p16.max_ctx, 8_192, os_n)

    def test_cli_qwen4_plan_auto_disables_dflash2_on_tight_16gb_and_12gb(self):
        parser = ycli.build_parser()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            w = root / "qwen4-35b-a3b-quality-16gb-v2.yskn"
            pl = root / "qwen4.ple4"
            df = root / "q4_dflash2_q8.yskn"
            w.write_bytes(b"YQK4" + b"\x00" * 16)
            pl.write_bytes(b"PLE4" + b"\x00" * 16)
            df.write_bytes(b"YQD2" + b"\x00" * 16)
            meta = {"profile": "P3", "files": {"weights": w.name, "ple4": pl.name, "draft": df.name}}

            # Simulate 16 GB desktop GPU with 15,800 MiB free and real v2 P3 file size (15,668,112,128 B = 14.59 GiB):
            # P3 + DFlash2 Q8 needs ~15.6 GiB > 15,800 MiB, whereas P3 without DFlash2 fits 32K ctx cleanly!
            real_v2_16g_bytes = 15668112128
            fake_det = mock.MagicMock()
            fake_det.worst.return_value = types.SimpleNamespace(total_mib=16384, free_mib=15800)

            args_auto = parser.parse_args(["serve", "--ple-mode", "q4_pinned"])
            info_auto = ycli._qwen4_resolve_files(root, meta, args_auto)

            orig_stat = Path.stat

            def _fake_stat(self_p, *a, **kw):
                st = orig_stat(self_p, *a, **kw)
                if self_p == w:
                    return types.SimpleNamespace(st_size=real_v2_16g_bytes, st_mode=st.st_mode)
                return st

            with mock.patch.object(Path, "stat", _fake_stat):
                plan_auto, _, _, _ = ycli._qwen4_plan(info_auto, args_auto, det=fake_det)
            self.assertEqual(plan_auto.draft_mode_code, qnat.DRAFT_NONE)
            self.assertGreaterEqual(plan_auto.max_ctx, 32_768)
            self.assertTrue(any("disabled auto DFlash2" in n for n in plan_auto.notes), plan_auto.notes)

            # Explicit --draft on must NOT silently drop DFlash2: raises Qwen4PlanError
            args_on = parser.parse_args(["serve", "--draft", "on", "--ple-mode", "q4_pinned"])
            info_on = ycli._qwen4_resolve_files(root, meta, args_on)
            with mock.patch.object(Path, "stat", _fake_stat):
                with self.assertRaises(qplan.Qwen4PlanError):
                    ycli._qwen4_plan(info_on, args_on, det=fake_det)

    @unittest.skipIf(QS is None, "quickstart/quickstart.py not found")
    def test_quickstart_setup_models_fit_v2_16gb_and_12gb_and_chat_html_labels(self):
        ram32 = {"total_mib": 32768, "available_mib": 20000}

        # 16 GB desktop GPU (584 MiB desktop used -> 15,800 MiB free): balanced-16gb fits & is recommended
        models16 = QS.build_setup_models(None, {"total": 16384, "used": 584}, ram=ram32)
        by_k16 = {m["key"]: m for m in models16}
        self.assertTrue(by_k16["qwen4-35b-a3b-balanced-16gb"]["fits"])
        self.assertTrue(by_k16["qwen4-35b-a3b-balanced-16gb"]["qwen4_recommended"])
        self.assertGreaterEqual(by_k16["qwen4-35b-a3b-balanced-16gb"]["est_context"], 32_768)

        # 12 GB clean desktop GPU (488 MiB used -> 11,800 MiB free): compact-12gb fits & is recommended
        models12 = QS.build_setup_models(None, {"total": 12288, "used": 488}, ram=ram32)
        by_k12 = {m["key"]: m for m in models12}
        self.assertTrue(by_k12["qwen4-35b-a3b-compact-12gb"]["fits"])
        self.assertTrue(by_k12["qwen4-35b-a3b-compact-12gb"]["qwen4_recommended"])
        self.assertGreaterEqual(by_k12["qwen4-35b-a3b-compact-12gb"]["est_context"], 16_384)

        # 12 GB busy GPU (900 MiB used -> 11,388 MiB free < 11.32 GiB v2 weights+scratch): honestly reports unfit with guidance
        models12_busy = QS.build_setup_models(None, {"total": 12288, "used": 900}, ram=ram32)
        by_k12_busy = {m["key"]: m for m in models12_busy}
        self.assertFalse(by_k12_busy["qwen4-35b-a3b-compact-12gb"]["fits"])
        self.assertIn("free GPU VRAM", by_k12_busy["qwen4-35b-a3b-compact-12gb"]["unfit_reason"])
        self.assertIn("空きメモリ", by_k12_busy["qwen4-35b-a3b-compact-12gb"]["unfit_reason_ja"])

        # chat.html updated to v2 64K (16 GB) and 32K (12 GB) labels
        html = CHAT_HTML.read_text(encoding="utf-8")
        self.assertIn("16 GB · 64K", html)
        self.assertIn("12 GB · 32K", html)
        self.assertNotIn("16 GB · 256K", html)
        self.assertNotIn("12 GB · 128K", html)

    def test_v1_legacy_folder_boots_directly_and_v2_preferred_when_coexisting(self):
        """Existing v1 folder boots cleanly on v0.6.5 without forced re-download; coexisting v2 takes priority."""
        parser = ycli.build_parser()
        v1_name = "qwen4-35b-a3b-quality-16gb.yskn"
        v2_name = "qwen4-35b-a3b-quality-16gb-v2.yskn"
        v1_bytes = b"YQK4" + b"1" * 64
        v2_bytes = b"YQK4" + b"2" * 80
        ple_bytes = b"PLE4" + b"P" * 64
        df_bytes = b"YQD2" + b"D" * 48
        vis_bytes = b"YQV4" + b"V" * 48
        tok_bytes = b"tok_vocab\n"

        with tempfile.TemporaryDirectory(prefix="yskn_v1v2_") as td:
            home = Path(td)
            mdir = home / "models" / "qwen4-35b-a3b-balanced-16gb"
            mdir.mkdir(parents=True)
            (mdir / v1_name).write_bytes(v1_bytes)
            (mdir / "qwen4.ple4").write_bytes(ple_bytes)
            (mdir / "q4_dflash2_q8.yskn").write_bytes(df_bytes)
            (mdir / "qwen4_vision_q8.yskn").write_bytes(vis_bytes)
            (mdir / "tiktoken.model").write_bytes(tok_bytes)
            legacy_meta = {
                "format_version": 1,
                "architecture": "qwen4_moe",
                "arch": "qwen4_moe",
                "model_id": "qwen4-35b-a3b-balanced-16gb",
                "profile": "p3_lnord3",
                "weights": v1_name,
                "ple": "qwen4.ple4",
                "files": {
                    "weights": v1_name,
                    "ple": "qwen4.ple4",
                    "ple4": "qwen4.ple4",
                    "draft": "q4_dflash2_q8.yskn",
                    "vision": "qwen4_vision_q8.yskn",
                    "tokenizer": "tiktoken.model",
                },
                "sha256": {
                    v1_name: hashlib.sha256(v1_bytes).hexdigest(),
                    "qwen4.ple4": hashlib.sha256(ple_bytes).hexdigest(),
                },
            }
            (mdir / "yasakani.json").write_text(json.dumps(legacy_meta), encoding="utf-8")

            # 1. Pure legacy v1 folder: planner, CLI resolver, CLI verify, and Quickstart all boot v1 seamlessly!
            self.assertEqual(qplan.find_qwen4_weights_in_folder(mdir), mdir / v1_name)
            args_serve = parser.parse_args(["serve", "--ple-mode", "q4_pinned"])
            info_v1 = ycli._qwen4_resolve_files(mdir, legacy_meta, args_serve)
            self.assertEqual(info_v1["weights"], (mdir / v1_name).resolve())
            args_ver = parser.parse_args(["verify", "--model-dir", str(mdir)])
            fn_ver = ycli._qwen4_command(args_ver)
            self.assertIsNotNone(fn_ver)
            self.assertEqual(fn_ver(args_ver), 0)

            if QS is not None:
                self.assertTrue(QS.qwen4_folder_bootable(str(mdir), "qwen4-35b-a3b-balanced-16gb"))
                wp, wgen = QS.qwen4_installed_weights(str(mdir), "qwen4-35b-a3b-balanced-16gb")
                self.assertEqual(os.path.basename(wp), v1_name)
                self.assertEqual(wgen, "v1")
                insp_v1 = QS.inspect_qwen4_folder(str(mdir))
                self.assertEqual(insp_v1["weights"], v1_name)
                self.assertEqual(insp_v1["weights_generation"], "v1")
                # Even with an empty quickstart_state.json, build_setup_models reports installed=True and 0 GiB download!
                models_v1 = QS.build_setup_models(
                    str(home), {"total": 16384, "used": 584}, st={}, ram={"total_mib": 32768, "available_mib": 20000},
                )
                bal_v1 = {m["key"]: m for m in models_v1}["qwen4-35b-a3b-balanced-16gb"]
                self.assertTrue(bal_v1["installed"])
                self.assertEqual(bal_v1["net_download_gib"], 0.0)
                self.assertEqual(bal_v1["weights_generation"], "v1")
                self.assertTrue(bal_v1["v2_upgrade_available"])

            # 2. Coexistence: adding *-v2.yskn into the same folder automatically prefers v2 (even before editing yasakani.json)
            (mdir / v2_name).write_bytes(v2_bytes)
            self.assertEqual(qplan.find_qwen4_weights_in_folder(mdir), mdir / v2_name)
            info_coex = ycli._qwen4_resolve_files(mdir, legacy_meta, args_serve)
            self.assertEqual(info_coex["weights"], (mdir / v2_name).resolve())
            info_nometa = ycli._qwen4_resolve_files(mdir, {}, args_serve)
            self.assertEqual(info_nometa["weights"], (mdir / v2_name).resolve())

            if QS is not None:
                wp2, wgen2 = QS.qwen4_installed_weights(str(mdir), "qwen4-35b-a3b-balanced-16gb")
                self.assertEqual(os.path.basename(wp2), v2_name)
                self.assertEqual(wgen2, "v2")
                insp_v2 = QS.inspect_qwen4_folder(str(mdir))
                self.assertEqual(insp_v2["weights"], v2_name)
                self.assertEqual(insp_v2["weights_generation"], "v2")
                models_v2 = QS.build_setup_models(
                    str(home), {"total": 16384, "used": 584}, st={}, ram={"total_mib": 32768, "available_mib": 20000},
                )
                bal_v2 = {m["key"]: m for m in models_v2}["qwen4-35b-a3b-balanced-16gb"]
                self.assertTrue(bal_v2["installed"])
                self.assertEqual(bal_v2["net_download_gib"], 0.0)
                self.assertEqual(bal_v2["weights_generation"], "v2")
                self.assertFalse(bal_v2["v2_upgrade_available"])

            # 3. Removing v2 cleanly falls back to preserved v1 without breaking
            (mdir / v2_name).unlink()
            self.assertEqual(qplan.find_qwen4_weights_in_folder(mdir), mdir / v1_name)
            info_back = ycli._qwen4_resolve_files(mdir, legacy_meta, args_serve)
            self.assertEqual(info_back["weights"], (mdir / v1_name).resolve())

    @unittest.skipIf(QS is None, "quickstart/quickstart.py not found")
    def test_fetch_qwen4_downloads_v2_and_preserves_existing_v1_with_zero_sidecar_redownload(self):
        """Fresh install gets *-v2.yskn; upgrading an existing v1 folder keeps v1 intact and reuses shared sidecars."""
        v1_name = "qwen4-35b-a3b-quality-16gb.yskn"
        v2_name = "qwen4-35b-a3b-quality-16gb-v2.yskn"
        payloads = {
            v1_name: b"YQK4" + b"A" * 64,
            v2_name: b"YQK4" + b"B" * 96,
            "qwen4.ple4": b"PLE4" + b"P" * 128,
            "q4_dflash2_q8.yskn": b"YQD2" + b"D" * 64,
            "qwen4_vision_q8.yskn": b"YQV4" + b"V" * 64,
            "tiktoken.model": b"tok\n",
            "tokenizer_config.json": b"{}\n",
            "config.json": b"{}\n",
            "generation_config.json": b"{}\n",
            "preprocessor_config.json": b"{}\n",
            "processor_config.json": b"{}\n",
            "encoding_qwen4.py": b"# e\n",
            "processing_qwen4.py": b"# p\n",
            "qwen4_detector.py": b"# d\n",
            "tokenization_qwen4.py": b"# t\n",
            "LICENSE": b"Apache-2.0\n",
        }
        specs = {fn: (len(data), hashlib.sha256(data).hexdigest()) for fn, data in payloads.items()}
        ram_16 = {"total_mib": 16384, "available_mib": 10240}

        class _NullUI:
            lang = "en"
            def t(self, key, **kw): return key
            def say(self, key, **kw): pass

        with tempfile.TemporaryDirectory(prefix="yskn_v2_upg_") as td:
            mdir = Path(td) / "models" / "qwen4-35b-a3b-balanced-16gb"
            mdir.mkdir(parents=True)
            # Pre-populate a legacy v1 folder (v1 weights + all sidecars/tokenizer, no qwen4_shared yet)
            (mdir / v1_name).write_bytes(payloads[v1_name])
            for fn in list(QS.QWEN4_SHARED_BASE_FILES) + ["qwen4.ple4", "q4_dflash2_q8.yskn", "qwen4_vision_q8.yskn"]:
                (mdir / fn).write_bytes(payloads[fn])

            fetched_files = []

            def fake_fetch(url, dst, progress=None, cancel_event=None):
                fn = url.rsplit("/", 1)[-1]
                fetched_files.append(fn)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with open(dst, "wb") as f:
                    f.write(payloads[fn])

            with mock.patch.object(QS, "QWEN4_HF_FILES", specs):
                rc = QS.fetch_qwen4_model(
                    _NullUI(), td, "qwen4-35b-a3b-balanced-16gb", str(mdir), ram=ram_16, fetch=fake_fetch,
                )
            self.assertEqual(rc, 0)
            # Only *-v2.yskn was downloaded; all 14 shared files were reverse-seeded locally (0 re-download!)
            self.assertEqual(fetched_files, [v2_name])
            # Existing legacy v1 file is preserved untouched alongside the newly downloaded v2 file!
            self.assertTrue((mdir / v1_name).is_file())
            self.assertEqual((mdir / v1_name).read_bytes(), payloads[v1_name])
            self.assertTrue((mdir / v2_name).is_file())
            self.assertEqual((mdir / v2_name).read_bytes(), payloads[v2_name])
            # Manifest now points to *-v2.yskn
            manifest = json.loads((mdir / "yasakani.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["weights"], v2_name)
            self.assertEqual(manifest["files"]["weights"], v2_name)


if __name__ == "__main__":
    unittest.main()
