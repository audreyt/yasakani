"""CPU-only contracts for the Qwen4 planning VRAM ceiling."""
from contextlib import redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from yasakani import cli, cli_common, qwen4_cli, qwen4_gpu_plan as qplan
from yasakani import qwen4_native, qwen4_runner, qwen4_tokenizer
from tests.test_qwen4_expert_cache import NEED_8K
from tests.test_qwen4_host_experts import write_weights


class VramBudgetOptionTests(unittest.TestCase):
    def test_cli_parsing_range_and_family_support(self):
        parser = cli.build_parser()
        for cmd in ("serve", "chat", "bench", "selfcheck", "info"):
            with self.subTest(cmd=cmd):
                self.assertIsNone(parser.parse_args([cmd]).vram_budget_mib)
                for value in (0, 2048, 10240, 1048576):
                    args = parser.parse_args([cmd, "--vram-budget-mib", str(value)])
                    self.assertEqual(args.vram_budget_mib, value)
                    cli_common.validate_family_options("qwen4", cmd, args)
                with self.assertRaisesRegex(Exception, "--vram-budget-mib"):
                    cli_common.validate_family_options("gemma4", cmd, args)
                cli_common.validate_family_options("gemma4", cmd, parser.parse_args([cmd]))
        for value in ("-1", "1", "2047", "1048577", "1.5", "abc", "١٠٢٤٠"):
            with self.subTest(value=value), redirect_stderr(io.StringIO()) as err:
                with self.assertRaises(SystemExit):
                    parser.parse_args(["serve", "--vram-budget-mib", value])
                self.assertIn("0 or 2048..1048576", err.getvalue())


class VramBudgetPlanTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.weights = Path(tmp.name) / "p4.yskn"
        write_weights(self.weights)
        self.info = dict(weights=self.weights, ple_by_suffix={}, draft=None, vision=None,
                         profile="P4", max_ctx=1048576)

    def make_plan(self, free=11000, budget=None, env=None, cmd="bench", gap=470):
        argv = [cmd]
        if cmd != "info":
            argv += ["--host-expert-layers", "auto", "--max-ctx", "8192"]
        if budget is not None:
            argv += ["--vram-budget-mib", str(budget)]
        args = cli.build_parser().parse_args(argv)
        gpu = SimpleNamespace(total_mib=12288, free_mib=free, uuid="GPU-1")
        det = SimpleNamespace(worst=lambda: gpu)
        with (
            mock.patch.dict(os.environ, env or {}, clear=True),
            mock.patch.object(qplan, "detect_host_ram", return_value=qplan.HostRamInfo(65536, 48000)),
            mock.patch.object(qplan, "estimate_total_vram_mib", return_value=NEED_8K),
            mock.patch.object(qplan, "cuda_free_mib", return_value=free - gap) as cuda,
            mock.patch.object(qplan, "plan_qwen4_auto_draft", wraps=qplan.plan_qwen4_auto_draft) as planner,
        ):
            result = qwen4_cli.plan(self.info, args, det=det)[0]
        return result, planner.call_args.kwargs, cuda

    def test_budget_caps_real_free_with_constant_gap(self):
        base, _, _ = self.make_plan()
        plan, kwargs, cuda = self.make_plan(budget=10240)
        self.assertEqual(kwargs["vram_free_mib"], 10240)
        # The conservative constant stays INSIDE the cap: host_free = budget - 512.
        self.assertEqual(kwargs["host_expert_cuda_gap_mib"], 512)
        self.assertEqual(plan.host_expert_layers, 10)
        self.assertGreater(plan.host_expert_layers, base.host_expert_layers)
        self.assertEqual(plan.vram_free_gib, 10.0)
        cuda.assert_not_called()
        self.assertIn("VRAM budget: 10240 MiB (measured free 11000 MiB, capped=yes, gap 512 MiB constant)", plan.notes)

    def test_capped_layer_count_does_not_depend_on_free_or_cuda_gap_jitter(self):
        for free, gap in ((10241, 420), (11000, 470), (12000, 520)):
            with self.subTest(free=free, gap=gap):
                plan, kwargs, cuda = self.make_plan(free=free, budget=10240, gap=gap)
                self.assertEqual(plan.host_expert_layers, 10)
                self.assertEqual(kwargs["host_expert_cuda_gap_mib"], 512)
                self.assertEqual(kwargs["vram_free_mib"], 10240)
                cuda.assert_not_called()

    def test_constant_gap_override_range_and_non_capped_measurement(self):
        key = "YASAKANI_VRAM_BUDGET_GAP_MIB"
        for gap in (0, 512, 1024, 4096):
            with self.subTest(gap=gap):
                plan, kwargs, cuda = self.make_plan(budget=10240, env={key: str(gap)})
                self.assertEqual(kwargs["host_expert_cuda_gap_mib"], gap)
                self.assertTrue(any(f"gap {gap} MiB constant" in n for n in plan.notes))
                cuda.assert_not_called()
        for value in ("-1", "4097", "", "x", "1.5"):
            with self.subTest(value=value), self.assertRaisesRegex(qplan.Qwen4PlanError, key + ".*0..4096"):
                self.make_plan(budget=10240, env={key: value})
        for free in (9000, 10240):
            with self.subTest(free=free):
                plan, kwargs, cuda = self.make_plan(free=free, budget=10240, env={key: "1024"})
                self.assertEqual(kwargs["host_expert_cuda_gap_mib"], 470)
                cuda.assert_called_once()
                self.assertTrue(any("capped=no, gap 470 MiB measured" in n for n in plan.notes))

    def test_strict_requires_actual_capping_and_is_disabled_without_budget(self):
        env = {"YASAKANI_VRAM_BUDGET_STRICT": "1"}
        for free in (9000, 10240):
            with self.subTest(free=free), self.assertRaisesRegex(qplan.Qwen4PlanError, "VRAM budget strict.*capped=no"):
                self.make_plan(free=free, budget=10240, env=env)
        plan, kwargs, _ = self.make_plan(budget=10240, env=env)
        self.assertEqual(kwargs["vram_free_mib"], 10240)
        self.assertEqual(plan.host_expert_layers, 10)
        _, kwargs, _ = self.make_plan(budget=0, env=env)
        self.assertEqual(kwargs["vram_free_mib"], 11000)

    def test_lower_measured_free_is_not_increased(self):
        base, _, _ = self.make_plan(free=9000)
        plan, kwargs, _ = self.make_plan(free=9000, budget=10240)
        self.assertEqual(kwargs["vram_free_mib"], 9000)
        self.assertEqual(plan.host_expert_layers, base.host_expert_layers)
        self.assertIn("VRAM budget: 10240 MiB (measured free 9000 MiB, capped=no, gap 470 MiB measured)", plan.notes)

    def test_environment_and_cli_precedence_including_explicit_zero(self):
        key = "YASAKANI_VRAM_BUDGET_MIB"
        for budget, env, expected in (
            (None, {key: "10240"}, 10240),
            (10240, {key: "9000"}, 10240),
            (0, {key: "9000"}, 11000),
            (10240, {key: "invalid"}, 10240),
            (None, {key: "0"}, 11000),
            (None, {}, 11000),
        ):
            with self.subTest(budget=budget, env=env):
                plan, kwargs, _ = self.make_plan(budget=budget, env=env)
                self.assertEqual(kwargs["vram_free_mib"], expected)
                self.assertEqual(any(n.startswith("VRAM budget:") for n in plan.notes), expected == 10240)

    def test_environment_and_programmatic_values_are_validated(self):
        for value in ("", "-1", "2047", "1048577", "1.5", "abc", "١٠٢٤٠"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(qwen4_cli.YasakaniError, "YASAKANI_VRAM_BUDGET_MIB.*0 or 2048..1048576"):
                    self.make_plan(env={"YASAKANI_VRAM_BUDGET_MIB": value})
        for value in (True, 10240.5, -1):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "0 or 2048..1048576"):
                cli_common.parse_vram_budget_mib(value)

    def test_info_plan_uses_the_same_ceiling(self):
        plan, kwargs, cuda = self.make_plan(budget=10240, cmd="info")
        self.assertEqual(kwargs["vram_free_mib"], 10240)
        self.assertEqual(plan.vram_free_gib, 10.0)
        self.assertTrue(any(n.startswith("VRAM budget:") for n in plan.notes))
        cuda.assert_not_called()  # info has no host-expert auto request

    def test_budget_is_preserved_through_two_load_oom_retries(self):
        self.check_load_retries()

    def test_strict_budget_fails_on_oom_without_changing_layers(self):
        self.check_load_retries(strict=True)

    def check_load_retries(self, strict=False):
        args = cli.build_parser().parse_args([
            "selfcheck", "--host-expert-layers", "auto", "--max-ctx", "8192", "--vram-budget-mib", "10240"])
        args.qwen4_model_dir = self.weights.parent
        ple = self.weights.parent / "p4.ple4"
        ple.write_bytes(b"stub")
        info = dict(self.info, ple_by_suffix={".ple4": ple}, tokenizer=None, model_id="test")
        gpu = SimpleNamespace(total_mib=12288, free_mib=11000, uuid="GPU-1", index=0, is_rocm=False)
        det = SimpleNamespace(worst=lambda: gpu, gpu=gpu, gpus=[gpu])
        seen = []

        def create(*a, **kw):
            seen.append(int(os.environ["YSKN_Q4_HOST_EXPERT_LAYERS"]))
            if len(seen) <= 2:
                raise qwen4_native.Qwen4Error("CUDA error in cudaMalloc: out of memory")
            return mock.MagicMock()

        env = {"YASAKANI_VRAM_BUDGET_STRICT": "1"} if strict else {}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(qwen4_cli, "folder_meta", return_value={}),
            mock.patch.object(qwen4_cli, "resolve_files", return_value=info),
            mock.patch.object(cli.gpus, "detect", return_value=det),
            mock.patch.object(cli.gpus, "tp_multi_gpu", return_value=None),
            mock.patch.object(cli.gpus, "untested_note", return_value=None),
            mock.patch.object(cli, "_visible_gpu", return_value=0),
            mock.patch.object(cli, "_gpu_memory_warning", return_value=None),
            mock.patch.object(qwen4_tokenizer, "Qwen4ChatFormatter"),
            mock.patch.object(qwen4_native, "Qwen4Engine", side_effect=create),
            mock.patch.object(qwen4_runner, "Qwen4Runner"),
            mock.patch.object(qplan, "detect_host_ram", return_value=qplan.HostRamInfo(65536, 48000)),
            mock.patch.object(qplan, "estimate_total_vram_mib", return_value=NEED_8K),
            mock.patch.object(qplan, "cuda_free_mib", return_value=10530),
            mock.patch.object(qplan, "plan_qwen4_auto_draft", wraps=qplan.plan_qwen4_auto_draft) as planner,
            mock.patch.object(cli, "_say") as say,
        ):
            if strict:
                with self.assertRaisesRegex(qwen4_native.Qwen4Error, "VRAM budget strict.*OOM"):
                    qwen4_cli.open_stack(args, warm=False)
                self.assertEqual(seen, [10])
                self.assertEqual(dict(os.environ), env)
                self.assertFalse(any("retrying with" in c.args[0] for c in say.call_args_list))
                return
            result = qwen4_cli.open_stack(args, warm=False)
            self.assertEqual(dict(os.environ), env)
        plan = result[-1]
        # Retries do not replan or reread nominal free VRAM: they only move MORE layers to RAM.
        planner.assert_called_once()
        self.assertEqual(planner.call_args.kwargs["vram_free_mib"], 10240)
        self.assertEqual(seen, [10, 13, 16])
        self.assertEqual(plan.host_expert_layers, 16)
        self.assertEqual(plan.vram_free_gib, 10.0)
        say.assert_any_call("VRAM budget: 10240 MiB (measured free 11000 MiB, capped=yes, gap 512 MiB constant)")
        self.assertTrue(any(n.startswith("VRAM budget:") for n in plan.notes))

    def test_info_idle_fallback_keeps_the_budget(self):
        self.check_info_fallback()

    def test_strict_info_does_not_hide_errors_with_an_idle_plan(self):
        self.check_info_fallback(strict=True)

    def check_info_fallback(self, strict=False):
        args = cli.build_parser().parse_args(["info", "--vram-budget-mib", "10240"])
        args.qwen4_model_dir = self.weights.parent
        info = dict(self.info, model_id="test", sha256={}, tokenizer=None)
        found = [SimpleNamespace(total_mib=12288)]
        hooks = SimpleNamespace(human=str)

        def run_info(**kwargs):
            self.assertEqual(kwargs["model_fn"](found), not strict)
            return int(strict)

        env = {"YASAKANI_VRAM_BUDGET_STRICT": "1"} if strict else {}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(qwen4_cli, "_hooks", return_value=hooks),
            mock.patch.object(qwen4_cli, "folder_meta", return_value={}),
            mock.patch.object(qwen4_cli, "resolve_files", return_value=info),
            mock.patch.object(qwen4_cli, "plan", side_effect=qplan.Qwen4PlanError("busy GPU")),
            mock.patch.object(qwen4_cli, "draft_policy", return_value="off"),
            mock.patch.object(cli_common, "run_info", side_effect=run_info),
            mock.patch("yasakani.qwen4_tokenizer.Qwen4ChatFormatter") as fmt,
            mock.patch.object(qplan, "plan_qwen4_auto_draft", return_value=SimpleNamespace(
                summary=lambda: "idle plan", notes=[])) as planner,
            redirect_stdout(io.StringIO()),
        ):
            info["ple_by_suffix"] = {".ple4": self.weights}
            fmt.return_value.prompt.return_value = ([], None)
            self.assertEqual(qwen4_cli.cmd_info(args), int(strict))
        if strict:
            planner.assert_not_called()
            return
        self.assertEqual(planner.call_args.kwargs["vram_free_mib"], 10240)
        self.assertEqual(planner.call_args.kwargs["host_expert_cuda_gap_mib"], 512)


if __name__ == "__main__":
    unittest.main()
