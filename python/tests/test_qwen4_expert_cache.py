"""CPU-only contract tests for --expert-cache (experimental VRAM cache of host-resident experts, stdlib unittest)."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from yasakani import cli, qwen4_cli, qwen4_gpu_plan as qplan
from yasakani import qwen4_native, qwen4_runner, qwen4_tokenizer
from tests.test_qwen4_host_experts import ENV_KEY, write_weights

CACHE_KEY = "YSKN_Q4_EXPERT_CACHE_SLOTS"
# write_weights: layers 16..39 hold 224 MiB of expert codes (0.875 MiB per expert); the 8K estimate below needs N=4.
NEED_8K = (11630, 11674)


class ExpertCachePlanTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.weights = Path(tmp.name) / "p4.yskn"
        write_weights(self.weights)

    def make_plan(self, **kwargs):
        options = dict(
            vram_total_mib=12288, vram_free_mib=11612,
            ram_total_mib=65536, ram_avail_mib=48000,
            profile="P4", max_ctx=8192, environ={},
            weights_path=self.weights, host_expert_layers="auto",
        )
        options.update(kwargs)
        with mock.patch.object(qplan, "estimate_total_vram_mib", return_value=NEED_8K):
            return qplan.plan_qwen4(**options)

    def test_off_is_default_and_changes_nothing(self):
        base = self.make_plan()
        off = self.make_plan(expert_cache="off")
        self.assertEqual((base.host_expert_layers, base.expert_cache_slots), (4, 0))
        self.assertEqual(off.to_env(), base.to_env())
        self.assertNotIn(CACHE_KEY, base.to_env())
        self.assertNotIn("expert cache", base.summary())

    def test_auto_moves_two_more_layers_and_turns_their_vram_into_slots(self):
        plan = self.make_plan(expert_cache="auto")
        self.assertEqual(plan.host_expert_layers, 6)
        self.assertEqual(plan.host_expert_mib, 6 * 224.0)
        self.assertEqual(plan.expert_cache_slots, 512)  # 2 x 224 MiB / 0.875 MiB
        self.assertEqual(plan.expert_cache_mib, 448.0)
        self.assertEqual(plan.to_env()[ENV_KEY], "6")
        self.assertEqual(plan.to_env()[CACHE_KEY], "512")
        self.assertIn("expert cache: 512 slots (448.0 MiB VRAM, decode)", plan.summary())
        self.assertTrue(any("2 more expert layers" in n for n in plan.notes))

    def test_auto_with_explicit_layers_adds_two(self):
        plan = self.make_plan(host_expert_layers="3", expert_cache="auto")
        self.assertEqual((plan.host_expert_layers, plan.expert_cache_slots), (5, 512))

    def test_auto_near_forty_layers_uses_what_is_left(self):
        plan = self.make_plan(host_expert_layers="39", expert_cache="auto")
        self.assertEqual(plan.host_expert_layers, 40)
        # layer 0 holds 192 MiB of codes; slots are sized for the largest cached expert (0.875 MiB)
        self.assertEqual(plan.expert_cache_slots, int(192 // 0.875))
        full = self.make_plan(host_expert_layers="40", expert_cache="auto")
        self.assertEqual((full.host_expert_layers, full.expert_cache_slots), (40, 0))

    def test_auto_without_a_deficit_keeps_everything_in_vram(self):
        plan = self.make_plan(vram_free_mib=20000, expert_cache="auto")
        self.assertEqual((plan.host_expert_layers, plan.expert_cache_slots), (0, 0))
        self.assertNotIn(CACHE_KEY, plan.to_env())
        self.assertTrue(any("expert cache: off (no expert layers" in n for n in plan.notes))

    def test_explicit_slots_are_covered_by_more_host_layers(self):
        plan = self.make_plan(expert_cache="256")  # 256 x 0.875 = 224 MiB more deficit -> one more layer
        self.assertEqual((plan.host_expert_layers, plan.expert_cache_slots), (5, 256))
        self.assertEqual(plan.expert_cache_mib, 224.0)
        self.assertEqual(plan.to_env()[CACHE_KEY], "256")
        fixed = self.make_plan(host_expert_layers="8", expert_cache=1024)
        self.assertEqual((fixed.host_expert_layers, fixed.expert_cache_slots), (8, 1024))

    def test_explicit_slots_never_exceed_the_cached_experts(self):
        # 2 host layers hold 512 experts: asking for 4096 slots with the layers fixed keeps 512 and says so
        plan = self.make_plan(host_expert_layers="2", expert_cache=4096)
        self.assertEqual((plan.host_expert_layers, plan.expert_cache_slots), (2, 512))
        self.assertEqual(plan.expert_cache_mib, 448.0)
        self.assertTrue(any("512 slots, all the experts of the 2 host layers (4096 asked)" in n for n in plan.notes))
        env_fixed = self.make_plan(environ={ENV_KEY: "2"}, host_expert_layers="off", expert_cache=4096)
        self.assertEqual(env_fixed.to_env()[CACHE_KEY], "512")

    def test_needs_host_expert_layers(self):
        for value in ("auto", "64"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(qplan.Qwen4PlanError, "needs --host-expert-layers"):
                    self.make_plan(host_expert_layers="off", expert_cache=value)

    def test_invalid_values(self):
        for value in ("15", "65537", "-1", "x", "1e3", " 64", True, 64.0, "١٦"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(qplan.Qwen4PlanError, "--expert-cache must be"):
                    self.make_plan(expert_cache=value)

    def test_environment_takes_precedence_raw(self):
        plan = self.make_plan(environ={CACHE_KEY: "1024"}, expert_cache="auto")
        self.assertEqual(plan.host_expert_layers, 4)  # no extra layers: the environment decides
        self.assertEqual(plan.to_env()[CACHE_KEY], "1024")
        self.assertTrue(any("1024 slots (from environment)" in n for n in plan.notes))
        raw = self.make_plan(environ={CACHE_KEY: "0"}, expert_cache="off")
        self.assertEqual(raw.to_env()[CACHE_KEY], "0")

    def test_env_fixed_layers(self):
        auto = self.make_plan(environ={ENV_KEY: "8"}, host_expert_layers="off", expert_cache="auto")
        self.assertNotIn(CACHE_KEY, auto.to_env())
        self.assertTrue(any("auto is off when YSKN_Q4_HOST_EXPERT_LAYERS" in n for n in auto.notes))
        slots = self.make_plan(environ={ENV_KEY: "8"}, host_expert_layers="off", expert_cache="512")
        self.assertEqual(slots.to_env()[CACHE_KEY], "512")

    def test_pinned_ram_budget_counts_the_extra_layers(self):
        # 6 layers = 1344 MiB + 2048 headroom
        ok = self.make_plan(expert_cache="auto", ram_avail_mib=1344 + 2048)
        self.assertEqual(ok.host_expert_layers, 6)
        with self.assertRaisesRegex(qplan.Qwen4PlanError, "pinned host RAM"):
            self.make_plan(expert_cache="auto", ram_avail_mib=1344 + 2047)

    def test_auto_draft_wrapper_forwards(self):
        with mock.patch.object(qplan, "plan_qwen4", return_value="plan") as inner:
            qplan.plan_qwen4_auto_draft(cli_draft="off", vram_total_mib=12288, vram_free_mib=11612, environ={},
                                        weights_path=self.weights, host_expert_layers="auto", expert_cache="auto")
        self.assertEqual(inner.call_args.kwargs["expert_cache"], "auto")

    def test_cli_option(self):
        a = cli.build_parser().parse_args(["serve", "--host-expert-layers", "auto", "--expert-cache", "auto"])
        self.assertEqual(a.expert_cache, "auto")
        self.assertEqual(cli.build_parser().parse_args(["serve"]).expert_cache, "off")

    def test_other_families_refuse_the_option(self):
        from yasakani import cli_common
        parser = cli.build_parser()
        cli_common.validate_family_options("qwen4", "serve", parser.parse_args(
            ["serve", "--host-expert-layers", "auto", "--expert-cache", "auto"]))
        cli_common.validate_family_options("gemma4", "serve", parser.parse_args(["serve"]))
        with self.assertRaisesRegex(Exception, "--expert-cache"):
            cli_common.validate_family_options("gemma4", "serve", parser.parse_args(["serve", "--expert-cache", "auto"]))

    def test_cli_plan_forwards_option(self):
        info = dict(weights=self.weights, ple_by_suffix={}, draft=None, vision=None, profile="P4", max_ctx=1048576)
        det = SimpleNamespace(worst=lambda: SimpleNamespace(total_mib=12288, free_mib=11612, uuid="GPU-1"))
        args = cli.build_parser().parse_args(["bench", "--host-expert-layers", "auto", "--expert-cache", "auto",
                                              "--max-ctx", "8192"])
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(qplan, "detect_host_ram", return_value=qplan.HostRamInfo(65536, 48000)),
            mock.patch.object(qplan, "cuda_free_mib", return_value=None),
            mock.patch.object(qplan, "plan_qwen4_auto_draft", return_value=SimpleNamespace(max_ctx=8192)) as planner,
        ):
            qwen4_cli.plan(info, args, det=det)
        self.assertEqual(planner.call_args.kwargs["expert_cache"], "auto")


class ExpertCacheStackTests(unittest.TestCase):
    """The engine is created with the planned YSKN_Q4_EXPERT_CACHE_SLOTS, and the process environment is restored."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.weights = self.root / "p4.yskn"
        write_weights(self.weights)

    def open_with(self, plan, env=None, errors=()):
        args = cli.build_parser().parse_args(["selfcheck", "--host-expert-layers", "auto", "--expert-cache", "auto"])
        args.qwen4_model_dir = self.root
        ple_path = self.root / ("p4" + plan.ple.file_suffix)
        ple_path.write_bytes(b"stub")
        info = dict(weights=self.weights, ple_by_suffix={plan.ple.file_suffix: ple_path},
                    draft=None, vision=None, tokenizer=None, model_id="test")
        det = SimpleNamespace(gpus=[SimpleNamespace(is_rocm=False)], gpu=SimpleNamespace(index=0))
        env = dict(env or {}, UNCHANGED_TEST_VALUE="keep")
        seen = []
        errors = list(errors)

        def create(*a, **kw):
            seen.append((os.environ.get(ENV_KEY), os.environ.get(CACHE_KEY)))
            if len(seen) <= len(errors):
                raise errors[len(seen) - 1]
            return mock.MagicMock()

        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(qwen4_cli, "folder_meta", return_value={}),
            mock.patch.object(qwen4_cli, "resolve_files", return_value=info),
            mock.patch.object(qwen4_cli, "plan", return_value=(plan, "mmap", "rotg4", det)),
            mock.patch.object(cli.gpus, "untested_note", return_value=None),
            mock.patch.object(cli, "_visible_gpu", return_value=0),
            mock.patch.object(cli, "_gpu_memory_warning", return_value=None),
            mock.patch.object(qwen4_tokenizer, "Qwen4ChatFormatter"),
            mock.patch.object(qwen4_native, "Qwen4Engine", side_effect=create),
            mock.patch.object(qwen4_runner, "Qwen4Runner"),
            mock.patch.object(qplan, "detect_host_ram", return_value=qplan.HostRamInfo(65536, 48000)),
            mock.patch.object(cli, "_say"),
        ):
            qwen4_cli.open_stack(args, warm=False)
            self.assertEqual(dict(os.environ), env)
        return seen

    def plan(self, **kw):
        options = dict(profile="P4", max_ctx=8192, vram_total_mib=12288, vram_free_mib=11612, ram_total_mib=65536,
                       ram_avail_mib=48000, environ={}, weights_path=self.weights, host_expert_layers=4, ple_mode="mmap")
        options.update(kw)
        return qplan.plan_qwen4(**options)

    def test_engine_sees_planned_slots(self):
        self.assertEqual(self.open_with(self.plan(expert_cache="auto")), [("6", "512")])

    def test_no_cache_key_when_off(self):
        self.assertEqual(self.open_with(self.plan()), [("4", None)])

    def test_inherited_environment_is_kept(self):
        seen = self.open_with(self.plan(expert_cache="auto"), env={CACHE_KEY: "64"})
        self.assertEqual(seen, [("6", "64")])

    def test_retry_keeps_the_slots(self):
        oom = qwen4_native.Qwen4Error("failed to initialize Qwen4 engine: CUDA error in cudaMalloc: out of memory")
        seen = self.open_with(self.plan(expert_cache="auto"), errors=[oom])
        self.assertEqual(seen[0], ("6", "512"))
        self.assertEqual(seen[1][1], "512")
        self.assertGreater(int(seen[1][0]), 6)


if __name__ == "__main__":
    unittest.main()
