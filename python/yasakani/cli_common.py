# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Shared CLI infrastructure: declarative option validation, runtime hooks, and unified command runners.

Centralizes cross-family option compatibility (``SUPPORTED_OPTIONS`` / ``validate_family_options``),
lazy ``yasakani.cli`` hook resolution (``RuntimeHooks`` / ``hooks_from_cli_module``), and the six
shared command drivers (``run_serve``, ``run_chat``, ``run_bench``, ``run_verify``, ``run_info``,
``run_selfcheck_compare``) across Qwen3.8, Gemma 4, converted Inkling-2, HF Inkling-2, and Qwen4.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import platform
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, ContextManager, Dict, FrozenSet, List, Literal, Mapping, Optional, Protocol, Sequence, Tuple

from . import runtime as _runtime
from ._native import YasakaniError
from .env_config import ENV_CATALOG, dump_resolved_env, get_env

FamilyId = Literal["qwen35", "gemma4", "inkling2", "inkling2_hf", "qwen4"]

ALL_FAMILIES: FrozenSet[str] = frozenset({"qwen35", "gemma4", "inkling2", "inkling2_hf", "qwen4"})
ALL_COMMANDS: FrozenSet[str] = frozenset({"serve", "chat", "bench", "selfcheck", "info", "verify", "report"})
ENGINE_COMMANDS: FrozenSet[str] = frozenset({"serve", "chat", "bench", "selfcheck"})

FAMILY_LABELS: Dict[str, str] = {
    "qwen35": "Qwen3.8",
    "gemma4": "Gemma 4",
    "inkling2": "Inkling-2",
    "inkling2_hf": "Inkling-2",
    "qwen4": "Qwen4-35B-A3B",
}

_QWEN_VISION_INK2_MSG = (
    "--mmproj, --llama-dir and --vision-model are for Qwen3.8 model folders; "
    "Inkling-2 Mini reads images with the image tower of its own folder (--vision auto|on|off)"
)
_VISION_QWEN_MSG = (
    "--vision is for Inkling-2 Mini model folders; Qwen3.8 image input uses --mmproj, --llama-dir and --vision-model"
)
_MISSING = object()


@dataclass(frozen=True)
class OptionSpec:
    """Declarative CLI option compatibility specification across model families and commands."""

    flag: str
    attr: str
    families: FrozenSet[str]
    commands: FrozenSet[str]
    env_var: Optional[str] = None
    default: Any = None
    reason: str = ""
    neutral_values: Tuple[Any, ...] = ()
    cmd_defaults: Mapping[str, Tuple[Any, ...]] = field(default_factory=dict)
    unsupported_pairs: FrozenSet[Tuple[str, str]] = frozenset()
    note_attr: Optional[str] = None
    env_ignore_note: str = ""
    family_errors: Mapping[str, str] = field(default_factory=dict)
    cmd_errors: Mapping[str, str] = field(default_factory=dict)


def parse_vram_budget_mib(value: Any) -> int:
    """Parse the Qwen4 CLI/environment ceiling without truncating non-integers."""
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if (isinstance(value, bool) or not isinstance(value, int)
            or not (value == 0 or 2048 <= value <= 1048576)):
        raise ValueError("--vram-budget-mib (or YASAKANI_VRAM_BUDGET_MIB) must be an integer 0 or 2048..1048576")
    return value


def _common_spec(flag: str, attr: str, default: Any = None) -> OptionSpec:
    return OptionSpec(flag=flag, attr=attr, families=ALL_FAMILIES, commands=ALL_COMMANDS, default=default)


def _opt(
    flag: str,
    attr: str,
    families: Sequence[str],
    commands: Sequence[str],
    reason: str = "",
    **kw: Any,
) -> OptionSpec:
    return OptionSpec(
        flag=flag,
        attr=attr,
        families=frozenset(families),
        commands=frozenset(commands),
        reason=reason,
        **kw,
    )


_F_Q35 = ("qwen35",)
_F_Q35_G4 = ("qwen35", "gemma4")
_F_LOOP = ("qwen35", "qwen4")
_F_Q4 = ("qwen4",)
_F_DRAFT = ("inkling2", "inkling2_hf", "qwen4")
_F_INK2 = ("inkling2",)
_F_INK2_BOTH = ("inkling2", "inkling2_hf")
_F_INK2_HF = ("inkling2_hf",)
_F_SUPPRESS = ("qwen35", "gemma4", "inkling2_hf", "qwen4")
_F_VISION_ALL = ("qwen35", "inkling2", "inkling2_hf", "qwen4")

_C_SCB = ("serve", "chat", "bench")
_C_SERVE = ("serve",)
_C_SC = ("serve", "chat")
_C_PAR = ("serve", "selfcheck", "bench")
_C_Q4 = tuple(ENGINE_COMMANDS | frozenset({"info"}))

_COMMON_OPT_ROWS: Tuple[Tuple[str, str, Any], ...] = (
    ("--model-dir", "model_dir", None), ("--dll", "dll", None), ("--max-ctx", "max_ctx", None),
    ("--device", "device", 0), ("--seed0", "seed0", 1), ("--host", "host", "127.0.0.1"),
    ("--port", "port", 8765), ("--api-key", "api_key", None), ("--default-max-tokens", "default_max_tokens", 32768),
    ("--max-tokens-cap", "max_tokens_cap", None), ("--seed", "seed", None), ("--no-warmup", "no_warmup", False),
    ("--prefix-cache-mb", "prefix_cache_mb", 512), ("--max-queue", "max_queue", 64), ("--system", "system", None),
    ("--max-tokens", "max_tokens", 32768), ("--temperature", "temperature", None), ("--top-p", "top_p", None),
    ("--top-k", "top_k", None), ("--no-think", "no_think", False), ("--effort", "effort", None),
    ("--hide-thinking", "hide_thinking", False), ("--no-loop-guard", "no_loop_guard", False),
    ("--dump-config", "dump_config", False),
)

_DFLASH_DIR_ERRORS = {f: "--dflash-dir is for HF Inkling-2 Mini model folders only" for f in ("qwen35", "gemma4", "inkling2", "qwen4")}
_STEER_ERRORS = {
    "qwen35": "--steer is for Qwen4-35B-A3B model folders only (not for Qwen3.8)",
    "gemma4": "--steer is for Qwen4-35B-A3B model folders only (not for Gemma 4)",
    "inkling2": "--steer is for Qwen4-35B-A3B model folders only (not for Inkling-2)",
    "inkling2_hf": "--steer is for Qwen4-35B-A3B model folders only (not for Inkling-2)",
}
_LOOP_ERRORS = {
    "inkling2": "--loop is for Qwen3.8-27B and Qwen4-35B-A3B model folders only (not for Inkling-2)",
    "inkling2_hf": "--loop is for Qwen3.8-27B and Qwen4-35B-A3B model folders only (not for Inkling-2)",
    "gemma4": "--loop is for Qwen3.8-27B and Qwen4-35B-A3B model folders only (not for Gemma 4)",
}
_Q35_VIS_NOTE = "note: ignoring %s: the Qwen3.8 image encoder is not used for {label} models"

SUPPORTED_OPTIONS: Dict[str, OptionSpec] = {
    **{attr: _common_spec(flag, attr, default) for flag, attr, default in _COMMON_OPT_ROWS},
    # Qwen3.8 / Gemma 4 engine options
    "prefill": _opt("--prefill", "prefill", _F_Q35, ENGINE_COMMANDS, "Qwen3.8 prompt reading option only"),
    "edit_copy": _opt("--edit-copy", "edit_copy", _F_Q35_G4, ENGINE_COMMANDS, "Qwen3.8 / Gemma 4 edit-copy pass option only"),
    "wide": _opt("--wide", "wide", _F_Q35_G4, ENGINE_COMMANDS | {"report"}, "Qwen3.8 / Gemma 4 wide copy pass option only", cmd_defaults={"report": ("on", None)}),
    "wide_recheck": _opt("--wide-recheck", "wide_recheck", _F_Q35_G4, ENGINE_COMMANDS | {"report"}, "Qwen3.8 / Gemma 4 wide copy pass option only", default=False, cmd_defaults={"report": (True, False)}),
    # YaRN 2x rotary scaling
    "yarn2": _opt(
        "--yarn2", "yarn2", _F_Q35, _C_SCB, "2x YaRN rotary scaling is for Qwen3.8 models only", default=False,
        family_errors={
            "inkling2": "--yarn2 is not supported for Inkling-2 models (it scales the rotary table of Qwen3.8 models)",
            "inkling2_hf": "--yarn2 is for Qwen3.8 model folders only (not for Inkling-2)",
            "gemma4": "--yarn2 is for Qwen3.8 model folders only (not for Gemma 4)",
        },
        cmd_errors={"selfcheck": "selfcheck does not support --yarn2: the reference files were made with the native rotary table"},
    ),
    # Multi-stream parallel serving (currently Qwen3.8 only)
    "parallel": _opt(
        "--parallel", "parallel", _F_Q35, ("serve", "selfcheck"),
        "multi-stream parallel serving is not supported for this architecture yet", neutral_values=(None, 1),
        family_errors={"inkling2": "--parallel (several requests at once) is not supported for Inkling-2 models yet"},
    ),
    "keep_turn": _opt("--keep-turn", "keep_turn", _F_Q35, _C_SERVE, "requires --parallel multi-stream scheduling"),
    "max_wait": _opt("--max-wait", "max_wait", _F_Q35, _C_SERVE, "requires --parallel multi-stream scheduling"),
    "conv_cache_mib": _opt("--conv-cache-mib", "conv_cache_mib", ALL_FAMILIES, _C_SERVE, "the engine cannot save and restore a conversation"),
    "parallel_rows": _opt("--parallel-rows", "parallel_rows", _F_Q35, _C_PAR, "requires --parallel multi-stream scheduling", default=16, neutral_values=(None, 16)),
    "no_slot_reuse": _opt("--no-slot-reuse", "no_slot_reuse", _F_Q35, _C_PAR, "requires --parallel multi-stream scheduling", default=False),
    "parallel_check": _opt("--parallel-check", "parallel_check", _F_Q35, _C_PAR, "requires --parallel multi-stream scheduling", default="auto", neutral_values=(None, "auto")),
    # LOOPthinking (Qwen3.8 and Qwen4)
    "loop": _opt(
        "--loop", "loop", _F_LOOP, _C_SCB, "LOOPthinking is for Qwen3.8-27B and Qwen4-35B-A3B models only",
        neutral_values=(None, 1), family_errors=_LOOP_ERRORS,
        cmd_errors={"selfcheck": "selfcheck does not support --loop: the reference files were made with T=1"},
    ),
    "loop_omega": _opt("--loop-omega", "loop_omega", _F_LOOP, _C_SCB, "LOOPthinking is for Qwen3.8-27B and Qwen4-35B-A3B models only"),
    "loop_adapter": _opt("--loop-adapter", "loop_adapter", _F_LOOP, _C_SCB, "LOOPthinking is for Qwen3.8-27B and Qwen4-35B-A3B models only"),
    "loop_all_tokens": _opt("--loop-all-tokens", "loop_all_tokens", _F_LOOP, _C_SCB, "LOOPthinking is for Qwen3.8-27B and Qwen4-35B-A3B models only", default=False),
    # Directional steering (Qwen4 only)
    "steer": _opt(
        "--steer", "steer", _F_Q4, _C_SCB, "directional steering is for Qwen4-35B-A3B models only",
        family_errors=_STEER_ERRORS,
        cmd_errors={"selfcheck": "selfcheck does not support --steer: the reference files were made without steering"},
    ),
    # Output token suppression
    "suppress_tokens": _opt(
        "--suppress-tokens", "suppress_tokens", _F_SUPPRESS, _C_SC, "output token suppression is not supported here",
        family_errors={"inkling2": "--suppress-tokens is not supported for Inkling-2 models yet (it masks Qwen3.8 token IDs)"},
        cmd_errors={"selfcheck": "selfcheck does not support --suppress-tokens", "bench": "bench does not support --suppress-tokens"},
    ),
    "allow_suppress_special": _opt("--allow-suppress-special", "allow_suppress_special", _F_SUPPRESS, _C_SC, "output token suppression is not supported here", default=False),
    # Streaming OpenCC output conversion
    "opencc": _opt(
        "--opencc", "opencc", ALL_FAMILIES, _C_SC, "streaming OpenCC conversion is only supported for serve and chat",
        env_var="YASAKANI_OPENCC",
        neutral_values=(None, "", "none", "off", "0", "false"),
        cmd_errors={
            "selfcheck": "selfcheck does not support --opencc",
            "bench": "bench does not support --opencc",
        },
    ),
    # Speculative drafter & Inkling-2 options
    "draft": _opt("--draft", "draft", _F_DRAFT, ENGINE_COMMANDS, "drafter policy control is for Inkling-2 and Qwen4 models only"),
    "no_draft": _opt("--no-draft", "no_draft", _F_DRAFT, ENGINE_COMMANDS, "drafter policy control is for Inkling-2 and Qwen4 models only", default=False),
    "fast": _opt("--fast", "fast", _F_INK2, ENGINE_COMMANDS, "converted Inkling-2 fast path option only"),
    "draft_depth": _opt("--draft-depth", "draft_depth", _F_INK2_BOTH, ENGINE_COMMANDS, "Inkling-2 drafter depth option only"),
    "copy": _opt("--copy", "copy", _F_INK2, ENGINE_COMMANDS, "converted Inkling-2 copy decoding option only"),
    "copy_min": _opt("--copy-min", "copy_min", _F_INK2, ENGINE_COMMANDS, "converted Inkling-2 copy decoding option only"),
    "dflash_dir": _opt("--dflash-dir", "dflash_dir", _F_INK2_HF, ENGINE_COMMANDS, "HF Inkling-2 Mini external DFlash2 option only", family_errors=_DFLASH_DIR_ERRORS),
    # Qwen4 specific options
    "host_expert_layers": _opt("--host-expert-layers", "host_expert_layers", _F_Q4, ENGINE_COMMANDS,
                               "Qwen4 LNORD expert host RAM option only", default="off", neutral_values=(None, "off")),
    "expert_cache": _opt("--expert-cache", "expert_cache", _F_Q4, ENGINE_COMMANDS,
                         "Qwen4 LNORD expert VRAM cache option only", default="off", neutral_values=(None, "off")),
    "vram_budget_mib": _opt("--vram-budget-mib", "vram_budget_mib", _F_Q4, _C_Q4,
                            "Qwen4 VRAM planning budget only", default=None, neutral_values=(None, 0)),
    "ple_mode": _opt("--ple-mode", "ple_mode", _F_Q4, _C_Q4, "Qwen4 Layer-1 PLE host RAM tier option only"),
    "kv_mode": _opt("--kv-mode", "kv_mode", _F_Q4, _C_Q4, "Qwen4 QSA KV cache representation option only"),
    "dflash2": _opt("--dflash2", "dflash2", _F_Q4, _C_Q4, "Qwen4 DFlash2 sidecar option only"),
    "vision_file": _opt("--vision-file", "vision_file", _F_Q4, _C_Q4, "Qwen4 YQV4 vision sidecar option only"),
    "vision_backend": _opt(
        "--vision-backend", "vision_backend", _F_Q4, _C_Q4,
        "Qwen4 Vulkan/CUDA vision backend option only",
        env_var="YSKN_Q4_VISION_BACKEND",
        neutral_values=(None, "", "cuda"),
    ),
    "vision_vk_device": _opt(
        "--vision-vk-device", "vision_vk_device", _F_Q4, _C_Q4,
        "Qwen4 Vulkan vision device option only",
        env_var="YSKN_VISION_VK_DEVICE",
        neutral_values=(None, "", "auto"),
    ),
    "vision_vk_llama_dir": _opt(
        "--vision-vk-llama-dir", "vision_vk_llama_dir", _F_Q4, _C_Q4,
        "Qwen4 Vulkan llama.cpp folder option only",
        env_var="YSKN_VISION_VK_LLAMA_DIR",
        neutral_values=(None, ""),
    ),
    # Qwen4 CUDA primary / Vulkan iGPU fallback vision routing
    "vision_fallback_file": _opt(
        "--vision-fallback-file", "vision_fallback_file", _F_Q4, _C_Q4,
        "Qwen4 Vulkan vision fallback option only",
        env_var="YSKN_Q4_VISION_FALLBACK_FILE",
        neutral_values=(None, ""),
    ),
    "vision_cuda_min_free_mib": _opt(
        "--vision-cuda-min-free-mib", "vision_cuda_min_free_mib", _F_Q4, _C_Q4,
        "Qwen4 Vulkan vision fallback option only",
        env_var="YSKN_VISION_CUDA_MIN_FREE_MIB",
        neutral_values=(None, ""),
    ),
    # Qwen3.8 CPU/mtmd vision options
    "mmproj": _opt("--mmproj", "mmproj", _F_Q35, _C_SERVE, "Qwen3.8 CPU vision projector option only", env_var="YASAKANI_MMPROJ", neutral_values=(None, ""), note_attr="qwen_vision_env_noted", env_ignore_note=_Q35_VIS_NOTE % "YASAKANI_MMPROJ", family_errors={"inkling2": _QWEN_VISION_INK2_MSG}),
    "llama_dir": _opt("--llama-dir", "llama_dir", _F_Q35, _C_SERVE, "Qwen3.8 CPU vision encoder option only", env_var="YASAKANI_LLAMA_DIR", neutral_values=(None, ""), note_attr="qwen_vision_env_noted", env_ignore_note=_Q35_VIS_NOTE % "YASAKANI_LLAMA_DIR", family_errors={"inkling2": _QWEN_VISION_INK2_MSG}),
    "vision_model": _opt("--vision-model", "vision_model", _F_Q35, _C_SERVE, "Qwen3.8 CPU vision encoder option only", env_var="YASAKANI_VISION_MODEL", neutral_values=(None, ""), note_attr="qwen_vision_env_noted", env_ignore_note=_Q35_VIS_NOTE % "YASAKANI_VISION_MODEL", family_errors={"inkling2": _QWEN_VISION_INK2_MSG}),
    "vision_threads": _opt("--vision-threads", "vision_threads", _F_Q35, _C_SERVE, "Qwen3.8 CPU vision encoder option only", family_errors={"inkling2": "--vision-threads is for the CPU image encoder of Qwen3.8 model folders; Inkling-2 Mini encodes images on the GPU"}),
    # Native / shared vision options
    "vision": _opt("--vision", "vision", _F_DRAFT, ENGINE_COMMANDS, "native image tower control is for Inkling-2 and Qwen4 models only", family_errors={"qwen35": _VISION_QWEN_MSG, "gemma4": _VISION_QWEN_MSG}),
    "vision_cache": _opt("--vision-cache", "vision_cache", ("qwen35", "inkling2_hf", "qwen4"), _C_SC, "image feature cache directory is not supported for this model", unsupported_pairs=frozenset({("qwen35", "chat")}), family_errors={"inkling2": "--vision-cache (a folder of image features) is for Qwen3.8 model folders; Inkling-2 Mini keeps the image vectors of recent images in memory"}),
    "vision_max_image_tokens": _opt("--vision-max-image-tokens", "vision_max_image_tokens", _F_VISION_ALL, _C_SC, "vision input is not supported for this model", cmd_defaults={"serve": (None, 1024)}, unsupported_pairs=frozenset({("qwen35", "chat")})),
    "vision_max_request_image_tokens": _opt("--vision-max-request-image-tokens", "vision_max_request_image_tokens", _F_VISION_ALL, _C_SC, "vision input is not supported for this model", unsupported_pairs=frozenset({("qwen35", "chat")})),
    "vision_allow_local_files": _opt("--vision-allow-local-files", "vision_allow_local_files", _F_VISION_ALL, _C_SERVE, "vision input is not supported for this model"),
    "image": _opt("--image", "image", _F_DRAFT, ("chat",), "chat image attachment is for Inkling-2 and Qwen4 chat only", cmd_errors={"*": "--image is taken by yasakani chat only (serve reads the images inside the requests)"}),
    # Bench / selfcheck / chat-specific options
    "edit": _opt("--edit", "edit", ALL_FAMILIES, ("bench",), "edit benchmark tasks apply to bench only", default=False),
    "concurrency": _opt("--concurrency", "concurrency", _F_Q35, ("bench",), "concurrent benchmarking requires multi-stream scheduling", neutral_values=(None, 1), family_errors={"inkling2": "--concurrency is not supported for Inkling-2 models yet", "qwen4": "--concurrency is not supported for Qwen4-35B-A3B yet"}),
    "write": _opt("--write", "write", ALL_FAMILIES, ("selfcheck",), "selfcheck --write applies to selfcheck only"),
    "ask": _opt("--ask", "ask", ("inkling2", "qwen4"), ("chat",), "one-shot --ask is available for Inkling-2 and Qwen4 models"),
}


def _is_option_active(spec: OptionSpec, cmd: Optional[str], args: Any) -> Tuple[bool, Any]:
    val = getattr(args, spec.attr, _MISSING)
    if val is _MISSING:
        return False, None
    if cmd and cmd in spec.cmd_defaults and val in spec.cmd_defaults[cmd]:
        return False, val
    if spec.neutral_values:
        return val not in spec.neutral_values, val
    if isinstance(spec.default, bool):
        return bool(val) is not spec.default, val
    if spec.default is None:
        if isinstance(val, (list, tuple, set, dict)):
            return bool(val), val
        return val is not None, val
    return val != spec.default, val


def _mark_noted(args: Any, attr: str) -> bool:
    """Return True if ``attr`` was not yet marked on ``args`` (and mark it)."""
    if getattr(args, attr, False):
        return False
    try:
        setattr(args, attr, True)
    except AttributeError:
        pass
    return True


def _format_unsupported_error(spec: OptionSpec, family: str, cmd: Optional[str], *, family_mismatch: bool) -> str:
    if not family_mismatch:
        if cmd and cmd in spec.cmd_errors:
            return spec.cmd_errors[cmd]
        if "*" in spec.cmd_errors:
            return spec.cmd_errors["*"]
    if family_mismatch and family in spec.family_errors:
        return spec.family_errors[family]
    if not family_mismatch and cmd:
        return f"{cmd} does not support {spec.flag}" + (f" ({spec.reason})" if spec.reason else "")
    label = FAMILY_LABELS.get(family, family)
    suffix = f" ({spec.reason})" if spec.reason else ""
    return f"{spec.flag} is not supported for {label} models{suffix}"


def validate_family_options(
    family: str,
    cmd: Optional[str],
    args: Any,
    *,
    say: Optional[Callable[..., None]] = None,
    allow_image: Optional[bool] = None,
) -> None:
    """Validate CLI options in ``args`` against ``SUPPORTED_OPTIONS`` for ``(family, cmd)``.

    Raises :class:`YasakaniError` naming the offending flag whenever an unsupported option is set.
    Options populated solely from an inherited environment variable (``YASAKANI_MMPROJ``,
    ``YASAKANI_LLAMA_DIR``, ``YASAKANI_VISION_MODEL``, ``YASAKANI_SUPPRESS_TOKENS``, ``YASAKANI_STEER``)
    emit a one-time notice instead of aborting.
    """
    eff_cmd = cmd if cmd is not None else getattr(args, "cmd", None)
    say_fn = say or (lambda *a: print(*a, file=sys.stderr, flush=True))
    label = FAMILY_LABELS.get(family, family)

    for spec in SUPPORTED_OPTIONS.values():
        active, val = _is_option_active(spec, eff_cmd, args)
        if not active:
            continue

        # Special-case allow_image override for inkling2_cli.refuse_unsupported(args, images=...)
        if spec.attr == "image" and allow_image is not None:
            if allow_image and family in spec.families:
                continue
            if not allow_image:
                raise YasakaniError(_format_unsupported_error(spec, family, eff_cmd, family_mismatch=(family not in spec.families)))

        family_ok = family in spec.families
        cmd_ok = True if eff_cmd is None else (eff_cmd in spec.commands)
        pair_ok = True if eff_cmd is None else ((family, eff_cmd) not in spec.unsupported_pairs)
        if family_ok and cmd_ok and pair_ok:
            continue

        # Environment-inherited vision vars are noted rather than fatal on non-matching families.
        if spec.env_var:
            spec_env = ENV_CATALOG.get(spec.env_var)
            env_matches = val == os.environ.get(spec.env_var) or (
                spec_env is not None and any(val == os.environ.get(alias) for alias in spec_env.legacy)
            )
            if env_matches:
                if spec.env_ignore_note and (not spec.note_attr or _mark_noted(args, spec.note_attr)):
                    say_fn(spec.env_ignore_note.format(label=label))
                continue

        raise YasakaniError(_format_unsupported_error(spec, family, eff_cmd, family_mismatch=not family_ok))

    # Env-only ignore notices (vars read outside argparse defaults)
    if (family == "inkling2" or eff_cmd in ("selfcheck", "bench")) and (os.environ.get("YASAKANI_SUPPRESS_TOKENS") or "").strip():
        if _mark_noted(args, "suppress_env_noted"):
            if family == "inkling2":
                say_fn("note: ignoring YASAKANI_SUPPRESS_TOKENS: output token suppression is not supported for Inkling-2 models yet")
            else:
                say_fn("note: ignoring YASAKANI_SUPPRESS_TOKENS for %s (unmasked output is required)" % (eff_cmd or "this command"))

    if eff_cmd in ("selfcheck", "bench"):
        occ_env = (get_env("YSKN_EXT_OPENCC", "YSKN_OPENCC", "YASAKANI_OPENCC") or "").strip()
        if occ_env and occ_env.lower() not in ("none", "off", "0", "false") and _mark_noted(args, "opencc_env_noted"):
            say_fn("note: ignoring YASAKANI_OPENCC for %s" % eff_cmd)

    if (family != "qwen4" or eff_cmd == "selfcheck") and (get_env("YSKN_STEER", "YASAKANI_STEER") or "").strip():
        if _mark_noted(args, "steer_env_noted"):
            if eff_cmd == "selfcheck":
                say_fn("note: ignoring YASAKANI_STEER for selfcheck (unsteered output is required)")
            else:
                say_fn("note: ignoring YASAKANI_STEER (directional steering is for Qwen4-35B-A3B model folders only)")


def build_dump_config(
    args: Any,
    *,
    family: Optional[str] = None,
    model_id: Optional[str] = None,
    model_dir: Optional[str | Path] = None,
    server_cfg: Any = None,
    plan: Any = None,
    resolved_extra: Optional[Mapping[str, Any]] = None,
    version: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Build a redacted JSON-serializable configuration snapshot for ``--dump-config``."""
    from .extensions import default_extension_registry
    from .qwen4_tokenizer import committed_turns_mode

    if version is None:
        from . import __version__ as version

    src_env = os.environ if env is None else env
    raw_dir = model_dir if model_dir is not None else (getattr(args, "model_dir", None) or getattr(args, "model_dir_pos", None))
    dir_name = Path(str(raw_dir)).name if raw_dir else None
    api_key_val = getattr(server_cfg, "api_key", None) if server_cfg is not None else getattr(args, "api_key", None)
    if not api_key_val:
        api_key_val = get_env("YSKN_API_KEY", "YASAKANI_API_KEY", env=src_env)
    api_key_configured = bool(api_key_val)

    cfg_map: Dict[str, Any] = {
        "host": getattr(server_cfg, "host", getattr(args, "host", "127.0.0.1")),
        "port": getattr(server_cfg, "port", getattr(args, "port", 8765)),
        "device": getattr(args, "device", 0),
        "max_ctx": getattr(args, "max_ctx", None),
        "default_max_tokens": getattr(server_cfg, "default_max_tokens", getattr(args, "default_max_tokens", None)),
        "max_tokens_cap": getattr(server_cfg, "max_tokens_cap", getattr(args, "max_tokens_cap", None)),
        "prefix_cache_mb": getattr(server_cfg, "prefix_cache_mb", getattr(args, "prefix_cache_mb", None)),
        "default_thinking_budget": getattr(server_cfg, "default_thinking_budget", None),
        "api_key_configured": api_key_configured,
    }
    if resolved_extra:
        for k, v in resolved_extra.items():
            if "key" in str(k).lower() or "secret" in str(k).lower() or "token" in str(k).lower() and str(k) not in ("default_max_tokens", "max_tokens_cap", "default_thinking_budget"):
                continue
            cfg_map[k] = v

    mem_plan: Any = None
    if plan is not None:
        summary_fn = getattr(plan, "summary", None)
        if callable(summary_fn):
            mem_plan = summary_fn()
        elif isinstance(plan, Mapping):
            mem_plan = dict(plan)
        else:
            mem_plan = str(plan)

    return {
        "version": str(version),
        "command": getattr(args, "cmd", None),
        "family": family,
        "model_id": model_id or getattr(server_cfg, "model_id", None) or dir_name,
        "model_dir": dir_name,
        "api_key_configured": api_key_configured,
        "config": cfg_map,
        "env": dump_resolved_env(src_env),
        "memory_plan": mem_plan,
        "extensions": default_extension_registry().names(),
        "transcript_store": {"mode": committed_turns_mode(src_env)},
    }


def emit_dump_config(payload: Mapping[str, Any], *, env: Optional[Mapping[str, str]] = None) -> None:
    """Print redacted config JSON to stdout and optionally persist to ``YSKN_DUMP_DIAGNOSTICS_PATH``."""
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    print(text)
    out_path = get_env("YSKN_DUMP_DIAGNOSTICS_PATH", env=env)
    if out_path:
        try:
            dest = Path(out_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text + "\n", encoding="utf-8")
        except OSError as ex:
            raise YasakaniError(f"cannot write --dump-config output to {out_path}: {ex}") from ex


# ---- runtime hooks & lazy cli override resolution ---------------------------------------------------------------------------------
@dataclass(frozen=True)
class RuntimeHooks:
    """Live runtime callbacks resolved from ``yasakani.cli`` so test monkeypatches always intercept."""

    cli_mod: Any
    say: Callable[..., None]
    human: Callable[[float], str]
    visible_gpu: Callable[..., int]
    gpu_memory_warning: Callable[..., Optional[str]]
    gpu_lines: Callable[[], List[str]]
    stop_on_signals: Callable[[], None]
    use_color: Callable[[], bool]
    sleep: Callable[[float], None]
    now: Callable[[], float]
    gpus_mod: Any
    version: str = ""
    build_note: str = ""


def _get_cli_module(cli_mod: Any = None) -> Any:
    if cli_mod is not None:
        return cli_mod
    mod = sys.modules.get("yasakani.cli")
    if mod is None:
        from . import cli as mod
    return mod


def hooks_from_cli_module(cli_mod: Any = None) -> RuntimeHooks:
    """Capture live hook functions from ``yasakani.cli`` (respecting active ``mock.patch`` overrides)."""
    c = _get_cli_module(cli_mod)
    return RuntimeHooks(
        cli_mod=c,
        say=c._say,
        human=c._human,
        visible_gpu=c._visible_gpu,
        gpu_memory_warning=c._gpu_memory_warning,
        gpu_lines=c._gpu_lines,
        stop_on_signals=c._stop_on_signals,
        use_color=c._use_color,
        sleep=c.time.sleep,
        now=c.time.time,
        gpus_mod=c.gpus,
        version=getattr(c, "__version__", ""),
        build_note=getattr(c, "BUILD_NOTE", ""),
    )


def resolve_cli_override(cli_name: str, local_val: Any, cli_mod: Any = None) -> Any:
    """Return a patch installed directly in ``yasakani.cli.__dict__[cli_name]`` if present, else ``local_val``."""
    mod = cli_mod if cli_mod is not None else sys.modules.get("yasakani.cli")
    if mod is not None and cli_name in mod.__dict__:
        return mod.__dict__[cli_name]
    return local_val


# ---- shared family adapter types & chat effort normalization ----------------------------------------------------------------------
@dataclass
class StackHandle:
    """Opened model stack returned by a family adapter."""

    engine: Any
    runner: Any
    vision: Any = None
    server_cfg: Any = None
    plan: Any = None
    default_sampling: Mapping[str, Any] = field(default_factory=dict)
    supports_chat_images: bool = False
    normalize_effort: Optional[Callable[[str], Optional[Tuple[Optional[str], Optional[bool]]]]] = None


class CliFamilyAdapter(Protocol):
    """Protocol implemented by model-family CLI adapters."""

    family: FamilyId
    display_name: str

    def validate_options(self, cmd: str, args: argparse.Namespace) -> None: ...
    def open_stack(self, args: argparse.Namespace, *, say: Callable[..., None]) -> ContextManager[StackHandle]: ...


_INK2_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
_QWEN4_EFFORTS = ("off", "none", "minimal", "low", "medium", "high", "xhigh", "max")
_QWEN35_EFFORTS = ("off", "low", "medium", "high", "xhigh")


def normalize_chat_effort(family: str, value: str) -> Optional[Tuple[Optional[str], Optional[bool], str]]:
    """Normalize ``/effort <value>`` for ``family``.

    Returns ``(reasoning_effort_or_none, enable_thinking_override_or_none, display_label)`` or ``None`` if invalid.
    """
    v = (value or "").strip().lower()
    if not v:
        return None
    if family in ("inkling2", "inkling2_hf"):
        if v == "off":
            return ("none", None, "none")
        if v in _INK2_EFFORTS:
            return (v, None, v)
        return None
    if family == "qwen4":
        if v in _QWEN4_EFFORTS:
            return (v, None, v)
        return None
    # qwen35 / gemma4
    if v == "off":
        return (None, False, "off")
    if v in _QWEN35_EFFORTS:
        mapped = "xhigh" if v == "high" else v
        return (mapped, None, mapped)
    return None


# ---- shared command runners -------------------------------------------------------------------------------------------------------
def validate_serve_args(args: Any) -> Tuple[str, int]:
    """Validate common ``serve`` network/cache flags before binding the listening socket."""
    local = args.host in ("127.0.0.1", "localhost", "::1")
    if not local and not args.api_key:
        raise YasakaniError(
            "refusing to listen on %s without --api-key: anyone who can reach this computer could use the GPU" % args.host
        )
    prefix_cache_mb = int(getattr(args, "prefix_cache_mb", 512))
    if prefix_cache_mb < 0:
        raise YasakaniError("--prefix-cache-mb must be 0 or more")
    return args.host, prefix_cache_mb


def run_serve(
    args: Any,
    cfg: Any,
    setup_fn: Callable[[Any, Any, str], Tuple[Any, Any, Any, Sequence[str]]],
    *,
    hooks: Optional[RuntimeHooks] = None,
    thread_name: str = "yasakani-http",
) -> int:
    """Unified HTTP server lifecycle shared by Qwen3.8 / Gemma 4 / HF Inkling-2, Inkling-2, and Qwen4.

    Guarantees ``runner_.close()`` AND ``eng.close()`` under ``state.gen_lock`` during shutdown.
    """
    from . import qwen4_kv_control
    from .server import ApiState, bind

    h = hooks or hooks_from_cli_module()
    state = ApiState(cfg)
    state.version = h.version
    with qwen4_kv_control.control_channel(qwen4=state.cfg.qwen4) as kv_channel:
        try:
            httpd = bind(state)
        except OSError as ex:
            raise YasakaniError(
                "cannot listen on %s:%d (%s).  Is another server already using this port?  Use --port to pick another."
                % (args.host, args.port, ex.strerror or type(ex).__name__)
            )
        cfg.port = httpd.server_address[1]
        h.stop_on_signals()
        threading.Thread(target=httpd.serve_forever, kwargs=dict(poll_interval=0.2), name=thread_name, daemon=True).start()
        base = "http://%s:%d" % ("[%s]" % args.host if ":" in args.host else args.host, cfg.port)
        h.say("listening on %s  (answers /health while the model loads)" % base)
        eng = sched = runner_ = None
        try:
            eng, runner_, sched, ready_lines = setup_fn(state, cfg, base)
            if kv_channel is not None and (
                sched is not None or getattr(eng, "dynamic_kv", False) is not True
                or not callable(getattr(eng, "kv_control", None))
            ):
                raise YasakaniError("KV control requires a single dynamic Qwen4 CUDA engine")
            state.runner = runner_
            for line in ready_lines:
                h.say(line)
            h.say("stop with Ctrl+C")
            while True:
                h.sleep(0.1 if kv_channel is not None else 0.5)
                if kv_channel is not None and not qwen4_kv_control.service_control(kv_channel, eng, state.gen_lock):
                    eng = None  # Already closed under gen_lock.
                    h.say("error: fatal KV control failure; restart the server")
                    return 1
                if sched is not None and sched.error is not None:
                    h.sleep(1.0)
                    h.say("error: the engine failed (%s); the server stops" % sched.error)
                    return 1
        except KeyboardInterrupt:
            h.say("stopping ...")
            return 0
        finally:
            state.runner = None
            httpd.shutdown()
            if sched is not None:
                sched.close()
            if eng is not None:
                cancel_fn = getattr(eng, "cancel", None)
                if callable(cancel_fn):
                    cancel_fn()
                with state.gen_lock:
                    if runner_ is not None and callable(getattr(runner_, "close", None)):
                        runner_.close()
                    eng.close()
            elif runner_ is not None and callable(getattr(runner_, "close", None)):
                with state.gen_lock:
                    runner_.close()
            httpd.server_close()


def _default_user_message(text: str, pending_images: List[Any]) -> dict:
    if not pending_images:
        return {"role": "user", "content": text}
    return {
        "role": "user",
        "content": [{"type": "image_url", "image_url": {"url": p}} for p in pending_images] + [{"type": "text", "text": text}],
    }


def _default_attach_image(raw_path: str) -> str:
    p = Path(raw_path.strip().strip('"'))
    if not p.is_file():
        raise YasakaniError("image file not found: %s" % p)
    return str(p.resolve())


def run_chat(
    args: Any,
    *,
    family: str,
    eng: Any,
    runner: Any,
    sampling: Mapping[str, Any],
    chat_help: str,
    banner: str,
    initial_kw: Optional[Dict[str, Any]] = None,
    initial_images: Optional[List[Any]] = None,
    supports_images: bool = False,
    no_image_reason: str = "image input is not enabled for this model",
    attach_image: Optional[Callable[[str], Any]] = None,
    build_user_message: Optional[Callable[[str, List[Any]], dict]] = None,
    format_stats: Optional[Callable[[Any, dict, Any], str]] = None,
    on_thinking_truncated: Optional[Callable[[Any, dict], Optional[str]]] = None,
    one_shot: Optional[str] = None,
    strip_assistant: bool = True,
    drop_images_on_request_error: bool = False,
    hooks: Optional[RuntimeHooks] = None,
) -> int:
    """Unified interactive & one-shot chat loop across all model families.

    Fixes:
      - ``KeyboardInterrupt`` calls ``eng.cancel()``, ``eng.reset()``, pops the interrupted user turn,
        and restores ``pending_images`` so attached images are never lost.
      - ``/reset`` clears conversation history, ``pending_images``, and calls ``eng.reset()``.
      - ``/effort <lvl>`` uses family-aware :func:`normalize_chat_effort`.
      - ``/image PATH`` and ``/image clear`` work across all vision-capable families.
    """
    from .chat import ChatParams, RequestError

    h = hooks or hooks_from_cli_module()
    color = h.use_color()
    dim = (lambda s: "\x1b[2m%s\x1b[0m" % s) if color else (lambda s: s)
    kw: Dict[str, Any] = dict(initial_kw or {})
    base: List[dict] = [{"role": "system", "content": args.system}] if getattr(args, "system", None) else []
    messages: List[dict] = list(base)
    pending_images: List[Any] = list(initial_images or [])
    user_msg_fn = build_user_message or _default_user_message
    attach_fn = attach_image or _default_attach_image

    if not one_shot:
        print(banner)
    try:
        while True:
            if one_shot is not None:
                line = one_shot
            else:
                try:
                    line = input("\n> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    return 0
                if not line:
                    continue
                if line.startswith("/"):
                    cmd, _, raw_rest = line[1:].partition(" ")
                    rest = raw_rest.strip().lower()
                    if cmd in ("exit", "quit", "q"):
                        return 0
                    if cmd == "reset":
                        messages = list(base)
                        pending_images.clear()
                        reset_fn = getattr(eng, "reset", None)
                        if callable(reset_fn):
                            reset_fn()
                        print("(conversation cleared)")
                    elif cmd == "think" and rest in ("on", "off"):
                        kw["enable_thinking"] = rest == "on"
                        if rest == "off":
                            kw.pop("reasoning_effort", None)
                        elif kw.get("reasoning_effort") in ("off", "none"):
                            kw.pop("reasoning_effort", None)
                        print("(thinking %s)" % rest)
                    elif cmd == "effort":
                        norm = normalize_chat_effort(family, rest)
                        if norm is not None:
                            eff_val, think_val, disp = norm
                            if think_val is not None:
                                kw["enable_thinking"] = think_val
                                kw.pop("reasoning_effort", None)
                            else:
                                kw.pop("enable_thinking", None)
                                if eff_val is not None:
                                    kw["reasoning_effort"] = eff_val
                            print("(reasoning effort %s)" % disp)
                        else:
                            print(chat_help)
                    elif cmd == "image":
                        raw_arg = raw_rest.strip()
                        if raw_arg.lower() == "clear":
                            pending_images.clear()
                            print("(pending images cleared)")
                        elif raw_arg:
                            if not supports_images or getattr(runner, "vision", None) is None:
                                print("cannot do that: %s" % no_image_reason)
                            else:
                                try:
                                    pending_images.append(attach_fn(raw_arg))
                                    print("(%d image%s for the next message)" % (len(pending_images), "" if len(pending_images) == 1 else "s"))
                                except YasakaniError as ex:
                                    print("cannot do that: %s" % ex)
                        else:
                            print(chat_help)
                    else:
                        print(chat_help)
                    continue

            sent_images = list(pending_images)
            messages.append(user_msg_fn(line, pending_images))
            pending_images = []

            params = ChatParams(
                messages=[dict(m) for m in messages],
                max_tokens=args.max_tokens,
                temperature=sampling["temperature"],
                top_p=sampling["top_p"],
                top_k=sampling["top_k"],
                seed=getattr(args, "seed", None),
                loop_guard=not bool(getattr(args, "no_loop_guard", False)),
                template_kwargs=dict(kw),
            )
            parts: Dict[str, List[str]] = {"reasoning": [], "content": []}
            last: List[Optional[str]] = [None]

            def emit(kind: str, text: str) -> None:
                if kind not in parts:
                    return
                parts[kind].append(text)
                if kind == "reasoning" and getattr(args, "hide_thinking", False):
                    return
                if last[0] != kind:
                    if kind == "reasoning":
                        print(dim("[thinking]"), flush=True)
                    elif last[0] == "reasoning":
                        print(dim("\n[/thinking]\n"), flush=True)
                    last[0] = kind
                print(dim(text) if kind == "reasoning" else text, end="", flush=True)

            try:
                u = runner.run(params, emit)
            except KeyboardInterrupt:
                print("\n[stopped]")
                cancel_fn = getattr(eng, "cancel", None)
                if callable(cancel_fn):
                    try:
                        cancel_fn()
                    except Exception:
                        pass
                reset_fn = getattr(eng, "reset", None)
                if callable(reset_fn):
                    try:
                        reset_fn()
                    except Exception:
                        pass
                messages.pop()
                pending_images = sent_images + pending_images
                if one_shot is not None:
                    return 130
                continue
            except RequestError as ex:
                print("cannot do that: %s" % ex)
                messages.pop()
                if drop_images_on_request_error and sent_images:
                    print("(the image of that message was dropped)" if len(sent_images) == 1 else "(the images of that message were dropped)")
                if one_shot is not None:
                    return 1
                continue
            except YasakaniError as ex:
                print("\nengine error: %s" % ex)
                messages.pop()
                reset_fn = getattr(eng, "reset", None)
                if callable(reset_fn):
                    try:
                        reset_fn()
                    except YasakaniError:
                        return 1
                if one_shot is not None:
                    return 1
                continue

            if on_thinking_truncated is not None and parts["reasoning"] and not parts["content"] and u.finish != "stop":
                trunc_msg = on_thinking_truncated(u, parts)
                if trunc_msg:
                    print(dim(trunc_msg))
            if format_stats is not None:
                print(dim(format_stats(u, parts, args)))
            else:
                tps = (u.completion_tokens / (u.gen_ms / 1000.0)) if u.gen_ms > 0 else 0.0
                print(dim("\n\n[%d tokens, %.1f tokens/s, %s]" % (
                    u.completion_tokens, tps, "complete" if u.finish == "stop" else "hit the length limit")))
            if one_shot is not None:
                return 0
            body_text = "".join(parts["content"])
            msg: Dict[str, Any] = {"role": "assistant", "content": body_text.strip() if strip_assistant else body_text}
            if parts["reasoning"]:
                reason_text = "".join(parts["reasoning"])
                msg["reasoning_content"] = reason_text.strip() if strip_assistant else reason_text
            messages.append(msg)
    finally:
        eng.close()


def run_bench(
    args: Any,
    *,
    eng: Any,
    runner: Any,
    prompts: Sequence[Tuple[str, str]],
    n_tokens: int,
    row_builder: Callable[[str, int, Any], dict],
    row_printer: Callable[[dict], str],
    json_payload_fn: Callable[[List[dict], float], dict],
    summary_fn: Callable[[List[dict], float], str],
    hooks: Optional[RuntimeHooks] = None,
) -> int:
    """Unified greedy benchmark loop shared across model families."""
    from .chat import ChatParams

    h = hooks or hooks_from_cli_module()
    rows: List[dict] = []
    try:
        h.say("GPU: " + "; ".join(h.gpu_lines()))
        kw = {} if getattr(args, "think", False) else {"enable_thinking": False}
        for name, text in prompts:
            for run in range(args.runs):
                eng.reset()
                p = ChatParams(
                    messages=[{"role": "user", "content": text}],
                    max_tokens=n_tokens,
                    temperature=0.0,
                    ignore_eos=True,
                    loop_guard=False,
                    template_kwargs=dict(kw),
                )
                u = runner.run(p, lambda kind, t: None)
                row = row_builder(name, run + 1, u)
                rows.append(row)
                if not getattr(args, "json", False):
                    print(row_printer(row), flush=True)
    finally:
        eng.close()
    mean = sum(r["tokens_per_s"] for r in rows) / len(rows)
    if getattr(args, "json", False):
        print(json.dumps(json_payload_fn(rows, mean), indent=1))
    else:
        print(summary_fn(rows, mean))
    return 0


def run_verify(
    files: Mapping[str, Tuple[Path, str]],
    *,
    say: Callable[[str], None] = print,
    human: Optional[Callable[[float], str]] = None,
    name_width: int = 34,
    footer_bad: str = "%d file(s) differ or missing: %s",
) -> int:
    """Hash every ``name -> (path, expected_sha256)`` entry and drop Linux/Arm64 page cache per file."""
    drop_fn = getattr(_runtime, "drop_page_cache", lambda _p: None)
    human_fn = human or hooks_from_cli_module().human
    total = sum(p.stat().st_size for p, _ in files.values() if p.is_file())
    say("checking %d files (reads about %s) ..." % (len(files), human_fn(total)))
    bad: List[str] = []
    for name, (p, want) in sorted(files.items()):
        if not p.is_file():
            say(("  %%-%ds MISSING" % name_width) % name)
            bad.append(name)
            continue
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        drop_fn(p)
        match = h.hexdigest().lower() == str(want).lower()
        say(("  %%-%ds %%s" % name_width) % (name, "OK" if match else "DIFFERENT"))
        if not match:
            bad.append(name)
    say("all files match." if not bad else footer_bad % (len(bad), ", ".join(bad)))
    return 0 if not bad else 1


def run_info(
    *,
    modules: Sequence[str],
    engine_fn: Callable[[List[Any]], bool],
    model_fn: Callable[[List[Any]], bool],
    hooks: Optional[RuntimeHooks] = None,
    import_module: Callable[[str], Any] = importlib.import_module,
    show_build_note: bool = True,
    show_gpu_details: bool = True,
    after_gpu_fn: Optional[Callable[[List[Any]], None]] = None,
) -> int:
    """Unified ``yasakani info`` driver (environment header, packages, engine, GPUs, model folder)."""
    h = hooks or hooks_from_cli_module()
    ok = True
    if show_build_note and h.build_note:
        print("yasakani", h.version, "(%s)" % h.build_note)
    elif show_build_note:
        print("yasakani", h.version, "")
    else:
        print("yasakani", h.version)
    print("python  ", platform.python_version(), platform.system(), platform.machine())
    for mod in modules:
        try:
            m = import_module(mod)
            print("%-8s %s" % (mod, getattr(m, "__version__", "?")))
        except ImportError:
            print("%-8s MISSING  (pip install %s)" % (mod, mod))
            ok = False
    found = h.gpus_mod.query() or [] if show_gpu_details else []
    if not engine_fn(found):
        ok = False
    for ln in h.gpu_lines():
        print("gpu      " + ln)
    if show_gpu_details:
        for g in found:
            print("         GPU %d: %s - %s" % (g.index, g.arch_label, h.gpus_mod.describe(g)))
        if after_gpu_fn is not None:
            after_gpu_fn(found)
    if not model_fn(found):
        ok = False
    return 0 if ok else 1


def _ids_sha256(ids: Sequence[int]) -> str:
    return hashlib.sha256(",".join(str(int(x)) for x in ids).encode("utf-8")).hexdigest()


def run_selfcheck_compare(
    cases: Sequence[dict],
    generate_fn: Callable[[dict], Tuple[List[int], dict]],
    *,
    write_path: Optional[Path] = None,
    ref_path: Optional[Path] = None,
    expected_format: Optional[str] = None,
    write_record_fn: Optional[Callable[[List[dict]], dict]] = None,
    write_message: Optional[str] = None,
    no_ref_message: Optional[str] = None,
    pass_message: str = "self-check passed.",
    format_pass: Optional[Callable[[dict], str]] = None,
    ids_sha_fn: Optional[Callable[[Sequence[int]], str]] = None,
    say: Callable[[str], None] = print,
) -> int:
    """Run deterministic self-check cases, write reference JSON, or compare token-for-token."""
    sha_fn = ids_sha_fn or _ids_sha256
    got: List[dict] = []
    for case in cases:
        gen_ids, meta = generate_fn(case)
        entry: Dict[str, Any] = {
            "name": case["name"],
            "tokens": int(len(gen_ids)),
            "sha256": sha_fn(gen_ids),
            "head": [int(x) for x in gen_ids[:16]],
        }
        entry.update(meta or {})
        got.append(entry)

    if write_path is not None:
        rec = write_record_fn(got) if write_record_fn is not None else {
            "format": expected_format or "yasakani-selfcheck-v1",
            "cases": got,
        }
        Path(write_path).write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        say(write_message or ("wrote %d self-check reference record(s) to %s" % (len(got), write_path)))
        return 0

    want: Dict[str, dict]
    if ref_path is not None:
        rp = Path(ref_path)
        if not rp.is_file():
            say(no_ref_message or ("no reference file (%s).  Pass --reference FILE or generate one with --write FILE." % rp))
            return 2
        ref = json.loads(rp.read_text(encoding="utf-8"))
        if expected_format and ref.get("format") != expected_format:
            say("the reference file has an unknown format (%r)" % ref.get("format"))
            return 2
        want = {item["name"]: item for item in ref.get("cases", [])}
    else:
        want = {}
        for case in cases:
            if "expected_ids" in case:
                exp_ids = [int(x) for x in case["expected_ids"]]
                want[case["name"]] = {
                    "name": case["name"],
                    "tokens": len(exp_ids),
                    "sha256": sha_fn(exp_ids),
                    "head": exp_ids[:16],
                }
            elif "sha256" in case:
                want[case["name"]] = case

    bad = 0
    for g in got:
        w = want.get(g["name"])
        if w is None:
            say("  %-14s FAIL  not in the reference file" % g["name"])
            bad += 1
        elif "prompt_sha256" in w and "prompt_sha256" in g and w["prompt_sha256"] != g["prompt_sha256"]:
            say("  %-14s FAIL  the prompt ids differ" % g["name"])
            bad += 1
        elif w["sha256"] != g["sha256"] or w["tokens"] != g["tokens"]:
            n = next((i for i, (a, b) in enumerate(zip(w.get("head", []), g["head"])) if a != b), None)
            say("  %-14s FAIL  the output differs%s" % (
                g["name"], "" if n is None else " (first different token: #%d)" % (n + 1)))
            bad += 1
        else:
            if format_pass is not None:
                say(format_pass(g))
            else:
                say("  %-14s PASS  (%d tokens)" % (g["name"], g["tokens"]))
    if bad:
        say("self-check FAILED for %d case(s)." % bad)
        return 1
    say(pass_message)
    return 0
