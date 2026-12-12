"""CPU-only contract tests for --host-expert-layers (stdlib unittest)."""
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

from yasakani import qwen4_gpu_plan as qplan
from yasakani import qwen4_pack

ENV_KEY = "YSKN_Q4_HOST_EXPERT_LAYERS"


def write_weights(path, *, lnord=True):
    tensors = []
    for layer in range(40):
        for kind, mib in (("w13", 128), ("w2", 64 if layer < 16 else 96)):
            suffix = "lno" if lnord else "weight"
            tensors.append({"name": f"L{layer}.moe.{kind}.{suffix}", "bytes": mib * qplan.MIB})
    header = {"model": {}, "tensors": tensors}
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<4sIQQQ", b"YQK4", 1, len(raw), 32 + len(raw), 0) + raw)
    return header


class HostExpertPlanTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.weights = Path(tmp.name) / "p4.yskn"
        self.header = write_weights(self.weights)

    def make_plan(self, **kwargs):
        options = dict(
            vram_total_mib=12288, vram_free_mib=11612,
            ram_total_mib=65536, ram_avail_mib=48000,
            profile="P4", max_ctx=8192, environ={},
            weights_path=self.weights, host_expert_layers="auto",
        )
        options.update(kwargs)
        return qplan.plan_qwen4(**options)

    def test_header_reader(self):
        self.assertEqual(qwen4_pack.read_qwen4_header(self.weights), self.header)

    def test_auto_8k_corrected_formula(self):
        with mock.patch.object(qplan, "estimate_total_vram_mib", return_value=(11630, 11674)):
            plan = self.make_plan()
        self.assertEqual(plan.host_expert_layers, 4)
        self.assertEqual(plan.host_expert_mib, 896.0)
        self.assertEqual(plan.max_ctx, 8192)
        self.assertEqual(plan.to_env()[ENV_KEY], "4")
        self.assertIn("host expert layers: 4", plan.summary())
        self.assertIn("896", plan.summary())
        self.assertFalse(any("trying anyway" in note for note in plan.notes))

    def test_auto_32k_corrected_formula(self):
        with mock.patch.object(qplan, "estimate_total_vram_mib", return_value=(11763, 11807)):
            plan = self.make_plan(max_ctx=32768, vram_free_mib=11592)
        self.assertEqual(plan.host_expert_layers, 4)
        self.assertEqual(plan.host_expert_mib, 896.0)

    def test_auto_impossible_deficit(self):
        with mock.patch.object(qplan, "estimate_total_vram_mib", return_value=(30000, 30044)):
            with self.assertRaisesRegex(qplan.Qwen4PlanError, "deficit.*context 8192.*40 layers"):
                self.make_plan()

    def test_auto_zero_and_exact_boundaries(self):
        for deficit, n in ((-1, 0), (0, 0), (224, 1), (224.5, 2), (672, 3), (672.5, 4)):
            with self.subTest(deficit=deficit):
                required = 11612 - 400 - 256 + deficit
                with mock.patch.object(qplan, "estimate_total_vram_mib", return_value=(required - 44, required)):
                    plan = self.make_plan()
                self.assertEqual(plan.host_expert_layers, n)
                self.assertEqual(ENV_KEY in plan.to_env(), n > 0)

    def test_non_lnord_rejected_even_for_explicit_zero(self):
        write_weights(self.weights, lnord=False)
        for request in ("auto", 4, 0):
            with self.subTest(request=request), self.assertRaisesRegex(qplan.Qwen4PlanError, "LNORD"):
                self.make_plan(host_expert_layers=request)
        self.assertEqual(self.make_plan(host_expert_layers="off").host_expert_layers, 0)

    def test_malformed_header_rejected(self):
        for raw in (b"", b"YQK4" + b"\x00" * 28, struct.pack("<4sIQQQ", b"YQK4", 1, 9999999, 0, 0)):
            with self.subTest(raw=raw):
                self.weights.write_bytes(raw)
                with self.assertRaisesRegex(qplan.Qwen4PlanError, "LNORD"):
                    self.make_plan()

    def test_sizes_come_from_header(self):
        header = self.header
        for entry in header["tensors"]:
            if entry["name"].startswith("L39."):
                entry["bytes"] *= 10
        raw = json.dumps(header).encode()
        self.weights.write_bytes(struct.pack("<4sIQQQ", b"YQK4", 1, len(raw), 32 + len(raw), 0) + raw)
        plan = self.make_plan()
        self.assertEqual(plan.host_expert_layers, 1)
        self.assertEqual(plan.host_expert_mib, 2240.0)

    def test_off_and_explicit_zero_keep_trying_anyway(self):
        for request in ("off", 0):
            with self.subTest(request=request):
                plan = self.make_plan(host_expert_layers=request)
                self.assertTrue(any("trying anyway" in note for note in plan.notes))

    def test_original_context_selection_stays_first(self):
        baseline = self.make_plan(host_expert_layers="off", max_ctx=None, vram_free_mib=12000)
        offloaded = self.make_plan(max_ctx=None, vram_free_mib=12000)
        self.assertEqual(offloaded.max_ctx, baseline.max_ctx)
        with self.assertRaises(qplan.Qwen4PlanError):
            self.make_plan(max_ctx=None, vram_free_mib=11612)

    def test_environment_wins_without_reading_or_validation(self):
        for value in ("4", "004", "0", "invalid-engine-value"):
            with self.subTest(value=value), mock.patch.object(qplan, "_host_expert_layer_bytes", side_effect=AssertionError("must not read")):
                plan = self.make_plan(
                    environ={ENV_KEY: value}, host_expert_layers="not-an-option", weights_path=None,
                    ram_avail_mib=1,
                )
                self.assertIn(f"host expert layers: {value} (from environment)", plan.notes)
                self.assertEqual(plan.host_expert_layers, int(value) if value.isdecimal() else 0)
                self.assertEqual(plan.host_expert_mib, 0.0)
                if plan.host_expert_layers > 0:
                    self.assertEqual(plan.to_env()[ENV_KEY], value)
                else:
                    self.assertNotIn(ENV_KEY, plan.to_env())

    def test_explicit_n_is_exact_and_uses_tail_bytes(self):
        for value, mib in ((0, 0.0), (3, 672.0), (25, 5568.0), (40, 8448.0)):
            with self.subTest(value=value):
                plan = self.make_plan(host_expert_layers=str(value))
                self.assertEqual(plan.host_expert_layers, value)
                self.assertEqual(plan.host_expert_mib, mib)
                self.assertEqual(ENV_KEY in plan.to_env(), value > 0)

    def test_invalid_n(self):
        for value in ("41", "-1", "1.5", "bogus", True, 1.5):
            with self.subTest(value=value), self.assertRaisesRegex(qplan.Qwen4PlanError, "0.*40"):
                self.make_plan(host_expert_layers=value)

    def test_pinned_ram_insufficient(self):
        with self.assertRaisesRegex(qplan.Qwen4PlanError, "needs 896.*MiB of pinned host RAM, 2943.*available"):
            self.make_plan(host_expert_layers=4, ple_mode="mmap", ram_avail_mib=2943)
        plan = self.make_plan(host_expert_layers=4, ple_mode="mmap", ram_avail_mib=2944)
        self.assertEqual(plan.host_expert_layers, 4)

    def test_pinned_ram_includes_existing_ple(self):
        with self.assertRaisesRegex(qplan.Qwen4PlanError, "pinned host RAM"):
            self.make_plan(host_expert_layers=4, ple_mode="fp8_pinned", ram_avail_mib=21000)

    def test_cli_option_all_engine_commands(self):
        from yasakani import cli
        parser = cli.build_parser()
        for command in ("serve", "chat", "bench", "selfcheck"):
            with self.subTest(command=command):
                self.assertEqual(parser.parse_args([command]).host_expert_layers, "off")
                for value in ("auto", "off", "4"):
                    args = parser.parse_args([command, "--host-expert-layers", value])
                    self.assertEqual(args.host_expert_layers, value)
        from yasakani import cli_common
        with self.assertRaisesRegex(Exception, "--host-expert-layers"):
            cli_common.validate_family_options("gemma4", "serve", parser.parse_args(["serve", "--host-expert-layers", "4"]))

    def test_auto_draft_wrapper_forwards_host_request(self):
        plan = qplan.plan_qwen4_auto_draft(
            cli_draft="off", profile="P4", max_ctx=8192,
            vram_total_mib=12288, vram_free_mib=11612,
            ram_total_mib=65536, ram_avail_mib=48000,
            weights_path=self.weights, host_expert_layers=3, environ={},
        )
        self.assertEqual(plan.host_expert_layers, 3)
        self.assertEqual(plan.host_expert_mib, 672.0)

    def test_open_stack_scopes_host_env_on_success_and_failure(self):
        from types import SimpleNamespace
        from yasakani import cli, qwen4_cli
        from yasakani import qwen4_native, qwen4_runner, qwen4_tokenizer
        ple_path = self.weights.with_suffix(".ple8")
        ple_path.write_bytes(b"stub")
        info = dict(weights=self.weights, ple_by_suffix={".ple8": ple_path}, draft=None,
                    vision=None, tokenizer=None, model_id="test")
        det = SimpleNamespace(gpus=[SimpleNamespace(is_rocm=False)], gpu=SimpleNamespace(index=0))
        plan = self.make_plan(host_expert_layers=4)
        for inherited in (None, "004"):
            for fail in (False, True):
                with self.subTest(inherited=inherited, fail=fail):
                    env = {} if inherited is None else {ENV_KEY: inherited}
                    args = cli.build_parser().parse_args(["selfcheck"])
                    args.qwen4_model_dir = self.weights.parent
                    def engine(*a, **kw):
                        self.assertEqual(os.environ.get(ENV_KEY), inherited or "4")
                        if fail:
                            raise RuntimeError("create failed")
                        return mock.MagicMock()
                    with (
                        mock.patch.dict(os.environ, env, clear=True),
                        mock.patch.object(qwen4_cli, "folder_meta", return_value={}),
                        mock.patch.object(qwen4_cli, "resolve_files", return_value=info),
                        mock.patch.object(qwen4_cli, "plan", return_value=(plan, "auto", "rotg4", det)),
                        mock.patch.object(cli.gpus, "untested_note", return_value=None),
                        mock.patch.object(cli, "_visible_gpu", return_value=0),
                        mock.patch.object(cli, "_gpu_memory_warning", return_value=None),
                        mock.patch.object(qwen4_tokenizer, "Qwen4ChatFormatter"),
                        mock.patch.object(qwen4_native, "Qwen4Engine", side_effect=engine),
                        mock.patch.object(qwen4_runner, "Qwen4Runner"),
                        mock.patch.object(cli, "_say", side_effect=lambda *a: None),
                    ):
                        if fail:
                            with self.assertRaisesRegex(RuntimeError, "create failed"):
                                qwen4_cli.open_stack(args, warm=False)
                        else:
                            qwen4_cli.open_stack(args, warm=False)
                        self.assertEqual(os.environ.get(ENV_KEY), inherited)

    def test_cli_plan_forwards_option_and_weights(self):
        from types import SimpleNamespace
        from yasakani import cli, qwen4_cli
        args = cli.build_parser().parse_args(["bench", "--host-expert-layers", "3", "--max-ctx", "8192"])
        info = dict(weights=self.weights, ple_by_suffix={}, draft=None, vision=None, profile="P4", max_ctx=1048576)
        det = SimpleNamespace(worst=lambda: SimpleNamespace(total_mib=12288, free_mib=11612))
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(qplan, "detect_host_ram", return_value=qplan.HostRamInfo(65536, 48000)):
            plan, _, _, _ = qwen4_cli.plan(info, args, det=det)
        self.assertEqual(plan.host_expert_layers, 3)
        self.assertEqual(plan.host_expert_mib, 672.0)

    def test_auto_uses_unrounded_existing_estimator(self):
        for ctx, free, required in ((8192, 11612, 11674), (32768, 11592, 11807)):
            with self.subTest(ctx=ctx):
                # Choose the synthetic weight byte count so the real estimator
                # (not a stubbed estimator) produces the specified needs value.
                _, overhead_and_margin = qplan.estimate_total_vram_mib(0, ctx, total_vram_mib=12288)
                weight_bytes = round((required - overhead_and_margin) * qplan.MIB)
                plan = self.make_plan(max_ctx=ctx, vram_free_mib=free, weights_bytes=weight_bytes)
                self.assertEqual(plan.host_expert_layers, 4)
                self.assertEqual(plan.host_expert_mib, 896.0)

    def test_auto_draft_uses_real_free_vram_after_policy_selection(self):
        options = dict(
            cli_draft="auto", profile="P4", max_ctx=8192,
            vram_total_mib=12288, vram_free_mib=12000,
            ram_total_mib=65536, ram_avail_mib=48000,
            weights_path=self.weights, host_expert_layers="auto", environ={},
            drafter="dflash2_q8",
        )
        # The original policy's 512 MiB cushion selects the drafter/context only;
        # The host-expert formula uses the actual free MiB, not that reduced budget.
        with mock.patch.object(qplan, "estimate_total_vram_mib", return_value=(11240, 11284)):
            plan = qplan.plan_qwen4_auto_draft(**options)
        self.assertEqual(plan.drafter, "dflash2_q8")
        self.assertEqual(plan.host_expert_layers, 0)

    def test_environment_defaults_to_process_and_empty_mapping_is_isolated(self):
        with mock.patch.dict(os.environ, {ENV_KEY: "003"}):
            inherited = self.make_plan(environ=None, host_expert_layers="off")
            isolated = self.make_plan(environ={}, host_expert_layers="off")
        self.assertEqual(inherited.host_expert_layers, 3)
        self.assertEqual(inherited.to_env()[ENV_KEY], "003")
        self.assertEqual(isolated.host_expert_layers, 0)

    def test_missing_weights_and_unknown_vram_are_clear_errors(self):
        with self.assertRaisesRegex(qplan.Qwen4PlanError, "LNORD"):
            self.make_plan(weights_path=None)
        with mock.patch.object(qplan, "max_context_for_vram", return_value=8192):
            with self.assertRaisesRegex(qplan.Qwen4PlanError, "known free GPU VRAM"):
                self.make_plan(vram_free_mib=None, vram_total_mib=None, gpu=mock.Mock(total_mib=None, free_mib=None))

    def test_catalog_margins(self):
        from yasakani.models_catalog import build_gpu_projection
        constants = build_gpu_projection()["QWEN4"]
        self.assertEqual(constants["HOST_EXPERT_CUDA_GAP_MIB"], 400)
        self.assertEqual(constants["HOST_EXPERT_SAFETY_MIB"], 256)
        self.assertEqual((qplan.GAP_MIB, qplan.SAFETY_MIB), (400, 256))

    def test_cli_manifest_cap_is_used_for_minimum_host_layers(self):
        from types import SimpleNamespace
        from yasakani import cli, qwen4_cli
        args = cli.build_parser().parse_args(["bench", "--host-expert-layers", "auto"])
        info = dict(weights=self.weights, ple_by_suffix={}, draft=None, vision=None, profile="P4", max_ctx=8192)
        det = SimpleNamespace(worst=lambda: SimpleNamespace(total_mib=12288, free_mib=11612))
        def estimate(weights, ctx, **kwargs):
            required = 11600 if ctx == 8192 else 11807
            return required - 44, required
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(qplan, "detect_host_ram", return_value=qplan.HostRamInfo(65536, 48000)),
            mock.patch.object(qplan, "max_context_for_vram", return_value=32768),
            mock.patch.object(qplan, "estimate_total_vram_mib", side_effect=estimate),
        ):
            plan, _, _, _ = qwen4_cli.plan(info, args, det=det)
        self.assertEqual(plan.max_ctx, 8192)
        self.assertEqual(plan.host_expert_layers, 3)

    def test_measured_cuda_gap_replaces_default(self):
        # Same need/free as the 8K case (default gap 400 -> N=4); a measured 613 MiB gap needs one more 224 MiB layer.
        with mock.patch.object(qplan, "estimate_total_vram_mib", return_value=(11630, 11674)):
            default = self.make_plan()
            measured = self.make_plan(host_expert_cuda_gap_mib=613)
            smaller = self.make_plan(host_expert_cuda_gap_mib=0)
        self.assertEqual(default.host_expert_layers, 4)
        self.assertEqual(measured.host_expert_layers, 5)
        self.assertEqual(smaller.host_expert_layers, 2)  # deficit 11674 - 11612 + 256 = 318 MiB -> 2 x 224 MiB
        self.assertTrue(any("613 MiB less free VRAM" in note for note in measured.notes))
        self.assertFalse(any("less free VRAM than nvidia-smi" in note for note in default.notes))

    def test_measured_gap_is_ignored_unless_auto(self):
        with mock.patch.object(qplan, "estimate_total_vram_mib", return_value=(11630, 11674)):
            explicit = self.make_plan(host_expert_layers="3", host_expert_cuda_gap_mib=2000)
            with mock.patch.dict(os.environ, {ENV_KEY: "6"}):
                env = self.make_plan(environ=None, host_expert_cuda_gap_mib=2000)
        self.assertEqual(explicit.host_expert_layers, 3)
        self.assertEqual(env.host_expert_layers, 6)

    def test_auto_draft_wrapper_forwards_measured_gap(self):
        with mock.patch.object(qplan, "plan_qwen4", return_value="plan") as inner:
            qplan.plan_qwen4_auto_draft(cli_draft="off", vram_total_mib=12288, vram_free_mib=11612, environ={},
                                        weights_path=self.weights, host_expert_layers="auto", host_expert_cuda_gap_mib=613)
        self.assertEqual(inner.call_args.kwargs["host_expert_cuda_gap_mib"], 613)

    def test_cli_plan_measures_gap_only_for_auto(self):
        from types import SimpleNamespace
        from yasakani import cli, qwen4_cli
        info = dict(weights=self.weights, ple_by_suffix={}, draft=None, vision=None, profile="P4", max_ctx=1048576)
        gpu = SimpleNamespace(total_mib=12288, free_mib=11612, uuid="GPU-1234")
        det = SimpleNamespace(worst=lambda: gpu)
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(qplan, "detect_host_ram", return_value=qplan.HostRamInfo(65536, 48000)),
            mock.patch.object(qplan, "cuda_free_mib", return_value=10999) as probe,
            mock.patch.object(qplan, "plan_qwen4_auto_draft", return_value=SimpleNamespace(max_ctx=8192)) as planner,
        ):
            qwen4_cli.plan(info, cli.build_parser().parse_args(["bench", "--host-expert-layers", "auto", "--max-ctx", "8192"]), det=det)
            self.assertEqual(planner.call_args.kwargs["host_expert_cuda_gap_mib"], 613)
            qwen4_cli.plan(info, cli.build_parser().parse_args(["bench", "--host-expert-layers", "4", "--max-ctx", "8192"]), det=det)
            self.assertIsNone(planner.call_args.kwargs["host_expert_cuda_gap_mib"])
            os.environ[ENV_KEY] = "5"
            qwen4_cli.plan(info, cli.build_parser().parse_args(["bench", "--host-expert-layers", "auto", "--max-ctx", "8192"]), det=det)
            self.assertIsNone(planner.call_args.kwargs["host_expert_cuda_gap_mib"])
        self.assertEqual(probe.call_count, 1)

    def test_cli_plan_falls_back_to_default_gap_when_probe_fails(self):
        from types import SimpleNamespace
        from yasakani import cli, qwen4_cli
        info = dict(weights=self.weights, ple_by_suffix={}, draft=None, vision=None, profile="P4", max_ctx=1048576)
        det = SimpleNamespace(worst=lambda: SimpleNamespace(total_mib=12288, free_mib=11612, uuid="GPU-1234"))
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(qplan, "detect_host_ram", return_value=qplan.HostRamInfo(65536, 48000)),
            mock.patch.object(qplan, "cuda_free_mib", return_value=None),
            mock.patch.object(qplan, "plan_qwen4_auto_draft", return_value=SimpleNamespace(max_ctx=8192)) as planner,
        ):
            qwen4_cli.plan(info, cli.build_parser().parse_args(["bench", "--host-expert-layers", "auto", "--max-ctx", "8192"]), det=det)
        self.assertIsNone(planner.call_args.kwargs["host_expert_cuda_gap_mib"])

    def test_cuda_free_probe_needs_a_whole_nvidia_gpu(self):
        from types import SimpleNamespace
        with mock.patch("subprocess.run") as run:
            self.assertIsNone(qplan.cuda_free_mib(SimpleNamespace(uuid=None)))
            self.assertIsNone(qplan.cuda_free_mib(SimpleNamespace(uuid="MIG-1")))
            self.assertIsNone(qplan.cuda_free_mib(SimpleNamespace(uuid="GPU-1", is_rocm=True)))
            with mock.patch("sys.frozen", True, create=True):
                self.assertIsNone(qplan.cuda_free_mib(SimpleNamespace(uuid="GPU-1")))
            run.assert_not_called()

    def test_cuda_free_probe_parses_and_validates(self):
        from types import SimpleNamespace
        gpu = SimpleNamespace(uuid="GPU-1", total_mib=12288, free_mib=10898)
        for total in (b"12288", b"11927"):  # CUDA's total may leave out the driver's reserve
            ok = SimpleNamespace(returncode=0, stdout=b"10285 " + total + b"\n")
            with mock.patch("subprocess.run", return_value=ok):
                self.assertEqual(qplan.cuda_free_mib(gpu), 10285)
        for out in (b"", b"10285\n", b"x 12288\n", b"10285 12288\n1 2\n", b"\xff\xfe 12288\n"):
            with self.subTest(out=out), mock.patch("subprocess.run", return_value=SimpleNamespace(returncode=0, stdout=out)):
                self.assertIsNone(qplan.cuda_free_mib(gpu))
        with mock.patch("subprocess.run", return_value=SimpleNamespace(returncode=2, stdout=b"")):
            self.assertIsNone(qplan.cuda_free_mib(gpu))
        with mock.patch("subprocess.run", side_effect=OSError("no python")):
            self.assertIsNone(qplan.cuda_free_mib(gpu))
        # Another device's total: not comparable.
        for other in (b"24576", b"6144"):
            with mock.patch("subprocess.run", return_value=SimpleNamespace(returncode=0, stdout=b"10285 " + other + b"\n")):
                self.assertIsNone(qplan.cuda_free_mib(gpu))

    def test_cuda_free_probe_rereads_a_large_gap(self):
        from types import SimpleNamespace
        gpu = SimpleNamespace(uuid="GPU-1", total_mib=12288, free_mib=10898)
        r = lambda f: SimpleNamespace(returncode=0, stdout=b"%d 12288\n" % f)
        with mock.patch("subprocess.run", side_effect=[r(8000), r(8020)]) as run:
            self.assertEqual(qplan.cuda_free_mib(gpu), 8020)
        self.assertEqual(run.call_count, 2)
        with mock.patch("subprocess.run", side_effect=[r(8000), r(9500)]):
            self.assertIsNone(qplan.cuda_free_mib(gpu))

    def test_off_is_default(self):
        plan = qplan.plan_qwen4(
            vram_total_mib=12288, vram_free_mib=11612,
            ram_total_mib=65536, ram_avail_mib=48000,
            profile="P4", max_ctx=8192, environ={},
        )
        self.assertEqual(plan.host_expert_layers, 0)
        self.assertEqual(plan.host_expert_mib, 0.0)
        self.assertNotIn("YSKN_Q4_HOST_EXPERT_LAYERS", plan.to_env())


if __name__ == "__main__":
    unittest.main()
