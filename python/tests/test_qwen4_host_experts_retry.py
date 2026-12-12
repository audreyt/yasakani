"""CPU-only load retry contract for --host-expert-layers auto."""
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from yasakani import cli, qwen4_cli, qwen4_gpu_plan as qplan
from yasakani import qwen4_native, qwen4_runner, qwen4_tokenizer
from tests.test_qwen4_host_experts import ENV_KEY, write_weights

OOM = "failed to initialize Qwen4 engine: CUDA error in cudaMalloc: out of memory"


class HostExpertRetryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.weights = self.root / "p4.yskn"
        write_weights(self.weights)

    @contextmanager
    def stack(self, errors=(), *, request="auto", inherited=None, initial_n=4,
              ple_mode="mmap", ram=None, drafter="off"):
        """Run the real stack opener, replacing only hardware/tokenizer edges."""
        plan = qplan.plan_qwen4(
            profile="P4", max_ctx=8192, vram_total_mib=12288, vram_free_mib=11612,
            ram_total_mib=65536, ram_avail_mib=48000, environ={},
            weights_path=self.weights, host_expert_layers=initial_n,
            ple_mode=ple_mode, drafter=drafter,
        )
        args = cli.build_parser().parse_args(["selfcheck", "--host-expert-layers", str(request)])
        args.qwen4_model_dir = self.root
        draft_path = None
        if drafter != "off":
            draft_path = self.root / "draft.yskn"
            draft_path.write_bytes(b"stub")
        ple_path = self.root / ("p4" + plan.ple.file_suffix)
        ple_path.write_bytes(b"stub")
        info = dict(weights=self.weights, ple_by_suffix={plan.ple.file_suffix: ple_path},
                    draft=draft_path, vision=None, tokenizer=None, model_id="test")
        det = SimpleNamespace(gpus=[SimpleNamespace(is_rocm=False)], gpu=SimpleNamespace(index=0))
        env = {"UNCHANGED_TEST_VALUE": "keep"}
        if inherited is not None:
            env[ENV_KEY] = inherited
        calls = []
        engine = mock.MagicMock()
        errors = list(errors)

        def create(*a, **kw):
            calls.append((os.environ.get(ENV_KEY), a, kw))
            if len(calls) <= len(errors):
                raise errors[len(calls) - 1]
            return engine

        if ram is None:
            ram = qplan.HostRamInfo(65536, 48000)
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(qwen4_cli, "folder_meta", return_value={}),
            mock.patch.object(qwen4_cli, "resolve_files", return_value=info),
            mock.patch.object(qwen4_cli, "plan", return_value=(plan, ple_mode, "rotg4", det)),
            mock.patch.object(cli.gpus, "untested_note", return_value=None),
            mock.patch.object(cli, "_visible_gpu", return_value=0),
            mock.patch.object(cli, "_gpu_memory_warning", return_value=None),
            mock.patch.object(qwen4_tokenizer, "Qwen4ChatFormatter"),
            mock.patch.object(qwen4_native, "Qwen4Engine", side_effect=create),
            mock.patch.object(qwen4_runner, "Qwen4Runner") as runner,
            mock.patch.object(qplan, "detect_host_ram", return_value=ram) as detect_ram,
            mock.patch.object(cli, "_say") as say,
        ):
            state = SimpleNamespace(args=args, plan=plan, calls=calls, engine=engine,
                                    say=say, detect_ram=detect_ram, runner=runner)
            try:
                yield state
            finally:
                # Check every exit, including failures and assertion failures.
                self.assertEqual(dict(os.environ), env)

    def test_auto_oom_once_retries_tail_bytes_and_updates_effective_plan(self):
        with self.stack([qwen4_native.Qwen4Error(OOM)], drafter="dflash2_q8") as s:
            result = qwen4_cli.open_stack(s.args, warm=False)
            self.assertEqual([call[0] for call in s.calls], ["4", "7"])
            self.assertEqual(s.calls[0][1:], s.calls[1][1:])
            self.assertEqual((s.plan.host_expert_layers, s.plan.host_expert_mib), (7, 1568.0))
            self.assertIs(result[-1], s.plan)
            self.assertIs(result[1], s.engine)
            self.assertIs(s.engine.plan, s.plan)
            self.assertEqual(s.plan.to_env()[ENV_KEY], "7")
            s.detect_ram.assert_called_once_with()
            s.say.assert_any_call(
                "note: load ran out of VRAM with 4 host expert layers; retrying with 7 "
                "(1568.0 MiB of expert codes in host RAM)"
            )
            s.runner.assert_called_once()

    def test_three_ooms_raise_last_error_with_attempted_layers(self):
        errors = [qwen4_native.Qwen4Error(f"{OOM} (attempt {i})") for i in range(3)]
        with self.stack(errors) as s:
            with self.assertRaises(qwen4_native.Qwen4Error) as caught:
                qwen4_cli.open_stack(s.args, warm=False)
            self.assertIs(caught.exception, errors[-1])
            self.assertEqual(str(caught.exception),
                             f"{OOM} (attempt 2) (tried host expert layers: 4, 7, 10)")
            self.assertEqual([call[0] for call in s.calls], ["4", "7", "10"])
            self.assertEqual(s.detect_ram.call_count, 2)
            self.assertEqual((s.plan.host_expert_layers, s.plan.host_expert_mib), (4, 896.0))
            s.runner.assert_not_called()

    def test_two_ooms_then_success_uses_three_attempts(self):
        with self.stack([qwen4_native.Qwen4Error(OOM) for _ in range(2)]) as s:
            qwen4_cli.open_stack(s.args, warm=False)
            self.assertEqual([call[0] for call in s.calls], ["4", "7", "10"])
            self.assertEqual((s.plan.host_expert_layers, s.plan.host_expert_mib), (10, 2240.0))
            self.assertEqual(s.detect_ram.call_count, 2)
            retry_notes = [call.args[0] for call in s.say.call_args_list
                           if "retrying with" in call.args[0]]
            self.assertEqual(len(retry_notes), 2)
            for call in s.calls[1:]:
                self.assertEqual(call[1:], s.calls[0][1:])

    def test_non_oom_qwen4_error_is_not_retried_and_keeps_identity(self):
        error = qwen4_native.Qwen4Error("invalid model")
        with self.stack([error]) as s:
            with self.assertRaises(qwen4_native.Qwen4Error) as caught:
                qwen4_cli.open_stack(s.args, warm=False)
            self.assertIs(caught.exception, error)
            self.assertEqual(str(error), "invalid model (tried host expert layers: 4)")
            self.assertEqual([call[0] for call in s.calls], ["4"])
            s.detect_ram.assert_not_called()

    def test_pinned_host_alloc_oom_is_not_retried(self):
        error = qwen4_native.Qwen4Error(
            "failed to initialize Qwen4 engine: YSKN_Q4_HOST_EXPERT_LAYERS: cudaHostAlloc(134217728 B) for L39.moe.w13.lno "
            "failed (out of memory); 768 MiB were already pinned.")
        with self.stack([error]) as s:
            with self.assertRaises(qwen4_native.Qwen4Error) as caught:
                qwen4_cli.open_stack(s.args, warm=False)
            self.assertIs(caught.exception, error)
            self.assertTrue(str(error).endswith("(tried host expert layers: 4)"))
            self.assertEqual([call[0] for call in s.calls], ["4"])
            s.detect_ram.assert_not_called()

    def test_non_oom_after_retry_raises_last_error(self):
        error = qwen4_native.Qwen4Error("invalid draft")
        with self.stack([qwen4_native.Qwen4Error(OOM), error]) as s:
            with self.assertRaises(qwen4_native.Qwen4Error) as caught:
                qwen4_cli.open_stack(s.args, warm=False)
            self.assertIs(caught.exception, error)
            self.assertEqual(str(error), "invalid draft (tried host expert layers: 4, 7)")
            self.assertEqual([call[0] for call in s.calls], ["4", "7"])
            s.detect_ram.assert_called_once_with()

    def test_non_qwen4_error_is_not_retried_or_modified(self):
        error = RuntimeError(OOM)
        with self.stack([error]) as s:
            with self.assertRaises(RuntimeError) as caught:
                qwen4_cli.open_stack(s.args, warm=False)
            self.assertIs(caught.exception, error)
            self.assertEqual(str(error), OOM)
            self.assertEqual([call[0] for call in s.calls], ["4"])
            s.detect_ram.assert_not_called()

    def test_off_and_explicit_layers_keep_original_oom(self):
        for request, initial_n, observed in (("off", 0, None), (0, 0, None), (4, 4, "4")):
            with self.subTest(request=request):
                error = qwen4_native.Qwen4Error(OOM)
                with self.stack([error], request=request, initial_n=initial_n) as s:
                    with self.assertRaises(qwen4_native.Qwen4Error) as caught:
                        qwen4_cli.open_stack(s.args, warm=False)
                    self.assertIs(caught.exception, error)
                    self.assertEqual(str(error), OOM)
                    self.assertEqual([call[0] for call in s.calls], [observed])
                    s.detect_ram.assert_not_called()

    def test_environment_presence_disables_retry_and_preserves_raw_value(self):
        for inherited in ("004", "0", "", "invalid-engine-value"):
            for fail in (False, True):
                with self.subTest(inherited=inherited, fail=fail):
                    error = qwen4_native.Qwen4Error(OOM)
                    with self.stack([error] if fail else [], inherited=inherited) as s:
                        if fail:
                            with self.assertRaises(qwen4_native.Qwen4Error) as caught:
                                qwen4_cli.open_stack(s.args, warm=False)
                            self.assertIs(caught.exception, error)
                            self.assertEqual(str(error), OOM)
                        else:
                            qwen4_cli.open_stack(s.args, warm=False)
                        self.assertEqual([call[0] for call in s.calls], [inherited])
                        s.detect_ram.assert_not_called()

    def test_forty_layers_does_not_retry(self):
        error = qwen4_native.Qwen4Error(OOM)
        with self.stack([error], initial_n=40) as s:
            with self.assertRaises(qwen4_native.Qwen4Error) as caught:
                qwen4_cli.open_stack(s.args, warm=False)
            self.assertIs(caught.exception, error)
            self.assertEqual(str(error), f"{OOM} (tried host expert layers: 40)")
            self.assertEqual([call[0] for call in s.calls], ["40"])
            s.detect_ram.assert_not_called()

    def test_retry_clamps_to_forty_when_remaining_bytes_are_below_step(self):
        for failures in (1, 2):
            with self.subTest(failures=failures):
                errors = [qwen4_native.Qwen4Error(OOM) for _ in range(failures)]
                with self.stack(errors, initial_n=39) as s:
                    if failures == 1:
                        qwen4_cli.open_stack(s.args, warm=False)
                        self.assertEqual((s.plan.host_expert_layers, s.plan.host_expert_mib), (40, 8448.0))
                    else:
                        with self.assertRaises(qwen4_native.Qwen4Error) as caught:
                            qwen4_cli.open_stack(s.args, warm=False)
                        self.assertIs(caught.exception, errors[-1])
                        self.assertIn("(tried host expert layers: 39, 40)", str(caught.exception))
                    self.assertEqual([call[0] for call in s.calls], ["39", "40"])
                    s.detect_ram.assert_called_once_with()

    def test_case_insensitive_oom_and_zero_initial_host_layers(self):
        with self.stack([qwen4_native.Qwen4Error(OOM.upper())], initial_n=0) as s:
            qwen4_cli.open_stack(s.args, warm=False)
            self.assertEqual([call[0] for call in s.calls], [None, "3"])
            self.assertEqual((s.plan.host_expert_layers, s.plan.host_expert_mib), (3, 672.0))

    def test_minimal_step_uses_physical_tail_bytes_without_rounding(self):
        # At N=24, L15 is the next physical layer. Exact 512 MiB is enough;
        # one byte less requires L14 too, and L39 must not be counted again.
        for size, expected_n in ((512 * qplan.MIB, 25), (512 * qplan.MIB - 1, 26)):
            with self.subTest(size=size):
                sizes = [192 * qplan.MIB] * 16 + [224 * qplan.MIB] * 24
                sizes[15] = size
                sizes[39] = 1024 * qplan.MIB
                with self.stack([qwen4_native.Qwen4Error(OOM)], initial_n=24) as s:
                    s.plan.host_expert_mib = sum(sizes[16:]) / qplan.MIB
                    with mock.patch.object(qplan, "_host_expert_layer_bytes", return_value=sizes) as read:
                        qwen4_cli.open_stack(s.args, warm=False)
                    read.assert_called_once_with(self.weights)
                    self.assertEqual([call[0] for call in s.calls], ["24", str(expected_n)])
                    self.assertEqual(s.plan.host_expert_layers, expected_n)
                    self.assertEqual(s.plan.host_expert_mib, sum(sizes[40 - expected_n:]) / qplan.MIB)

    def test_insufficient_ram_reports_shortfall_before_retry(self):
        error = qwen4_native.Qwen4Error(OOM)
        with self.stack([error], ram=qplan.HostRamInfo(65536, 3615)) as s:
            with self.assertRaisesRegex(qwen4_cli.YasakaniError, "short by 1.0 MiB") as caught:
                qwen4_cli.open_stack(s.args, warm=False)
            self.assertIs(caught.exception.__cause__, error)
            self.assertEqual([call[0] for call in s.calls], ["4"])
            self.assertEqual((s.plan.host_expert_layers, s.plan.host_expert_mib), (4, 896.0))
            self.assertFalse(any("retrying with" in c.args[0] for c in s.say.call_args_list))

    def test_exact_ram_boundary_allows_retry(self):
        with self.stack([qwen4_native.Qwen4Error(OOM)], ram=qplan.HostRamInfo(65536, 3616)) as s:
            qwen4_cli.open_stack(s.args, warm=False)
            self.assertEqual([call[0] for call in s.calls], ["4", "7"])

    def test_pinned_ple_counts_toward_retry_ram_budget(self):
        for ple_mode in ("fp8_pinned", "q4_pinned"):
            with self.subTest(ple_mode=ple_mode):
                with self.stack([qwen4_native.Qwen4Error(OOM)], ple_mode=ple_mode) as s:
                    required = 1568 + s.plan.ple.ple_host_gib * 1024 + 2048
                    s.detect_ram.return_value = qplan.HostRamInfo(65536, required - 1)
                    with self.assertRaisesRegex(qwen4_cli.YasakaniError, "short by 1.0 MiB"):
                        qwen4_cli.open_stack(s.args, warm=False)
                    self.assertEqual([call[0] for call in s.calls], ["4"])

    def test_current_ram_is_rechecked_before_each_retry_outside_env_scope(self):
        with self.stack([qwen4_native.Qwen4Error(OOM) for _ in range(2)]) as s:
            ram = iter([qplan.HostRamInfo(65536, 48000), qplan.HostRamInfo(65536, 4287)])

            def detect():
                self.assertNotIn(ENV_KEY, os.environ)
                return next(ram)

            s.detect_ram.side_effect = detect
            with self.assertRaisesRegex(qwen4_cli.YasakaniError, "short by 1.0 MiB"):
                qwen4_cli.open_stack(s.args, warm=False)
            self.assertEqual([call[0] for call in s.calls], ["4", "7"])
            self.assertEqual(s.detect_ram.call_count, 2)

    def test_unknown_ram_fails_closed_without_retry(self):
        with self.stack([qwen4_native.Qwen4Error(OOM)]) as s:
            s.detect_ram.return_value = None
            with self.assertRaisesRegex(qwen4_cli.YasakaniError, "available RAM and shortfall unknown"):
                qwen4_cli.open_stack(s.args, warm=False)
            self.assertEqual([call[0] for call in s.calls], ["4"])

    def test_success_without_oom_does_not_read_retry_inputs(self):
        with self.stack() as s, mock.patch.object(qplan, "_host_expert_layer_bytes") as read:
            qwen4_cli.open_stack(s.args, warm=False)
            read.assert_not_called()
            s.detect_ram.assert_not_called()
            self.assertEqual([call[0] for call in s.calls], ["4"])
            self.assertEqual((s.plan.host_expert_layers, s.plan.host_expert_mib), (4, 896.0))

    def test_readonly_error_args_keeps_original_error_type_and_instance(self):
        class ReadonlyError(qwen4_native.Qwen4Error):
            @property
            def args(self):
                return super().args

            @args.setter
            def args(self, value):
                raise AttributeError("message is read-only")

        error = ReadonlyError("invalid model")
        with self.stack([error]) as s:
            with self.assertRaises(ReadonlyError) as caught:
                qwen4_cli.open_stack(s.args, warm=False)
            self.assertIs(caught.exception, error)
            self.assertEqual(str(error), "invalid model")

    def test_retry_constants_come_from_catalog(self):
        from yasakani.models_catalog import build_gpu_projection
        constants = build_gpu_projection()["QWEN4"]
        self.assertEqual(constants["HOST_EXPERT_RETRY_STEP_MIB"], 512)
        self.assertEqual(constants["HOST_EXPERT_RETRIES"], 2)
        self.assertEqual(qplan.RETRY_STEP_MIB, 512)
        self.assertEqual(qplan.HOST_EXPERT_RETRIES, 2)


if __name__ == "__main__":
    unittest.main()
