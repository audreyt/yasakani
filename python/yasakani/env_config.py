# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Unified ``YSKN_*`` environment configuration with legacy ``YASAKANI_*`` fallback.

Pure standard-library module so any layer (CLI, tokenizer, server, native loaders)
can resolve environment variables consistently without heavy imports or circular
dependencies.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Tuple

_TRUE_VALUES = frozenset({"1", "on", "true", "yes", "dag"})
_FALSE_VALUES = frozenset({"0", "off", "false", "no", "none"})
_SECRET_FRAGMENTS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "AUTH", "CREDENTIAL", "COOKIE")


@dataclass(frozen=True)
class EnvSpec:
    """Declarative metadata for one canonical ``YSKN_*`` environment variable."""

    canonical: str
    legacy: Tuple[str, ...] = ()
    description: str = ""
    secret: bool = False
    default: Optional[str] = None


ENV_CATALOG: Dict[str, EnvSpec] = {
    "YSKN_API_KEY": EnvSpec(
        canonical="YSKN_API_KEY",
        legacy=("YASAKANI_API_KEY",),
        description="Bearer API key required for HTTP server authentication",
        secret=True,
    ),
    "YSKN_EXT_OPENCC": EnvSpec(
        canonical="YSKN_EXT_OPENCC",
        legacy=("YSKN_OPENCC", "YASAKANI_OPENCC"),
        description="Streaming OpenCC output conversion preset or .json path",
    ),
    "YSKN_OPENCC": EnvSpec(
        canonical="YSKN_OPENCC",
        legacy=("YASAKANI_OPENCC",),
        description="Alias for YSKN_EXT_OPENCC",
    ),
    "YSKN_STEER": EnvSpec(
        canonical="YSKN_STEER",
        legacy=("YASAKANI_STEER",),
        description="Directional steering specs separated by ';'",
    ),
    "YSKN_THINKING_BUDGET": EnvSpec(
        canonical="YSKN_THINKING_BUDGET",
        legacy=("YASAKANI_THINKING_BUDGET",),
        description="Default thinking token budget (0 = unlimited)",
        default="0",
    ),
    "YSKN_DUMP_DIAGNOSTICS_PATH": EnvSpec(
        canonical="YSKN_DUMP_DIAGNOSTICS_PATH",
        legacy=(),
        description="Optional file path where --dump-config writes redacted JSON",
    ),
    "YSKN_COMMITTED_TURNS_MODE": EnvSpec(
        canonical="YSKN_COMMITTED_TURNS_MODE",
        legacy=(),
        description="Canonical transcript store mode: off (default) or dag",
        default="off",
    ),
    "YSKN_Q4_COMMITTED_TURNS": EnvSpec(
        canonical="YSKN_Q4_COMMITTED_TURNS",
        legacy=("YASAKANI_Q4_COMMITTED_TURNS",),
        description="Enable Qwen4 committed-turn transcript cache (1/on/true/yes/dag)",
        default="off",
    ),
    "YSKN_Q4_PLE_MODE": EnvSpec(
        canonical="YSKN_Q4_PLE_MODE",
        legacy=("YASAKANI_Q4_PLE_MODE",),
        description="Qwen4 Layer-1 PLE RAM/VRAM tier (auto, fp8_pinned, q4_pinned, mmap, vram)",
        default="auto",
    ),
    "YSKN_Q4_KV_MODE": EnvSpec(
        canonical="YSKN_Q4_KV_MODE",
        legacy=("YASAKANI_Q4_KV_MODE",),
        description="Qwen4 QSA KV cache representation (rotg4 or bf16)",
        default="rotg4",
    ),
    "YSKN_Q4_KV_CONTROL_FD": EnvSpec(
        canonical="YSKN_Q4_KV_CONTROL_FD",
        description="Inherited private Unix datagram descriptor for Qwen4 dynamic KV limits",
        secret=True,
    ),
    "YSKN_DRAFT": EnvSpec(
        canonical="YSKN_DRAFT",
        legacy=("YASAKANI_DRAFT",),
        description="Speculative drafter policy (auto, on, off)",
        default="auto",
    ),
    "YSKN_VRAM_BUDGET_MIB": EnvSpec(
        canonical="YSKN_VRAM_BUDGET_MIB",
        legacy=("YASAKANI_VRAM_BUDGET_MIB",),
        description="Qwen4 VRAM planning ceiling in MiB (0 disables)",
        default="0",
    ),
    "YSKN_VRAM_BUDGET_GAP_MIB": EnvSpec(
        canonical="YSKN_VRAM_BUDGET_GAP_MIB",
        legacy=("YASAKANI_VRAM_BUDGET_GAP_MIB",),
        description="Qwen4 fixed nvidia-smi/CUDA gap under VRAM budget (0..4096)",
        default="512",
    ),
    "YSKN_VRAM_BUDGET_STRICT": EnvSpec(
        canonical="YSKN_VRAM_BUDGET_STRICT",
        legacy=("YASAKANI_VRAM_BUDGET_STRICT",),
        description="Strict VRAM budget mode (1 forbids host-layer retries and idle replanning)",
        default="0",
    ),
    "YSKN_Q4_DFLASH2": EnvSpec(
        canonical="YSKN_Q4_DFLASH2",
        legacy=("YASAKANI_Q4_DFLASH2",),
        description="Path to Qwen4 DFlash2 speculative drafter weights",
    ),
    "YSKN_Q4_VISION_FILE": EnvSpec(
        canonical="YSKN_Q4_VISION_FILE",
        legacy=("YASAKANI_Q4_VISION_FILE",),
        description="Path to Qwen4 vision sidecar (.yskn) or mmproj GGUF",
    ),
    "YSKN_Q4_VISION_BACKEND": EnvSpec(
        canonical="YSKN_Q4_VISION_BACKEND",
        legacy=("YASAKANI_Q4_VISION_BACKEND",),
        description="Qwen4 vision backend (cuda or vk-mtmd)",
        default="cuda",
    ),
    "YSKN_VISION_VK_DEVICE": EnvSpec(
        canonical="YSKN_VISION_VK_DEVICE",
        legacy=("YASAKANI_VISION_VK_DEVICE",),
        description="Vulkan device selection for --vision-backend vk-mtmd",
        default="auto",
    ),
    "YSKN_VISION_VK_LLAMA_DIR": EnvSpec(
        canonical="YSKN_VISION_VK_LLAMA_DIR",
        legacy=("YASAKANI_VISION_VK_LLAMA_DIR",),
        description="Folder holding Vulkan llama.cpp shared libraries for vk-mtmd",
    ),
    "YSKN_Q4_VISION_FALLBACK_FILE": EnvSpec(
        canonical="YSKN_Q4_VISION_FALLBACK_FILE",
        legacy=("YASAKANI_Q4_VISION_FALLBACK_FILE",),
        description="Optional Vulkan mmproj GGUF fallback path when CUDA VRAM is tight",
    ),
    "YSKN_VISION_CUDA_MIN_FREE_MIB": EnvSpec(
        canonical="YSKN_VISION_CUDA_MIN_FREE_MIB",
        legacy=("YASAKANI_VISION_CUDA_MIN_FREE_MIB",),
        description="Minimum free GPU0 MiB required before routing Qwen4 Vision to CUDA",
        default="1280",
    ),
    "YSKN_REQUEST_LOG": EnvSpec(
        canonical="YSKN_REQUEST_LOG",
        legacy=("YASAKANI_REQUEST_LOG",),
        description="Opt-in per-request stderr JSON telemetry line (1/on/true/yes)",
        default="0",
    ),
    "YSKN_WIDE": EnvSpec(
        canonical="YSKN_WIDE",
        legacy=("YASAKANI_WIDE",),
        description="Wide copy pass mode (auto, on, off, force)",
        default="auto",
    ),
    "YSKN_CACHE_DIR": EnvSpec(
        canonical="YSKN_CACHE_DIR",
        legacy=("YASAKANI_CACHE_DIR",),
        description="Directory for local caches (wide check results, loop adapters)",
    ),
    "YSKN_Q4_LOOP_ADAPTER": EnvSpec(
        canonical="YSKN_Q4_LOOP_ADAPTER",
        legacy=("YASAKANI_Q4_LOOP_ADAPTER",),
        description="Path to Looped-Qwen4 adapter .safetensors",
    ),
    "YSKN_LOOP_ADAPTER": EnvSpec(
        canonical="YSKN_LOOP_ADAPTER",
        legacy=("YASAKANI_LOOP_ADAPTER",),
        description="Path to loop adapter .safetensors",
    ),
    "YSKN_LOOP": EnvSpec(
        canonical="YSKN_LOOP",
        legacy=("YASAKANI_LOOP",),
        description="LOOPthinking pass count (1..8)",
        default="1",
    ),
    "YSKN_LOOP_OMEGA": EnvSpec(
        canonical="YSKN_LOOP_OMEGA",
        legacy=("YASAKANI_LOOP_OMEGA",),
        description="LoopCD-Hidden extrapolation weight",
    ),
    "YSKN_QWEN4_DLL": EnvSpec(
        canonical="YSKN_QWEN4_DLL",
        legacy=("YASAKANI_QWEN4_DLL",),
        description="Path to Qwen4 native shared library",
    ),
    "YSKN_DLL": EnvSpec(
        canonical="YSKN_DLL",
        legacy=("YASAKANI_DLL",),
        description="Path to main YASAKANI native shared library",
    ),
    "YSKN_WSL_PRELOAD_PTXJIT": EnvSpec(
        canonical="YSKN_WSL_PRELOAD_PTXJIT",
        legacy=("YASAKANI_WSL_PRELOAD_PTXJIT",),
        description="Preload WSL libnvidia-ptxjitcompiler.so.1 (0 disables)",
    ),
    "YSKN_ROCM_SMI": EnvSpec(
        canonical="YSKN_ROCM_SMI",
        legacy=("YASAKANI_ROCM_SMI",),
        description="Path to rocm-smi executable (or 'none')",
    ),
    "YSKN_AMD_SMI": EnvSpec(
        canonical="YSKN_AMD_SMI",
        legacy=("YASAKANI_AMD_SMI",),
        description="Path to amd-smi executable (or 'none')",
    ),
}


def _is_secret_name(name: str) -> bool:
    spec = ENV_CATALOG.get(name)
    if spec is not None and spec.secret:
        return True
    upper = name.upper()
    return any(frag in upper for frag in _SECRET_FRAGMENTS)


def get_env_with_source(
    canonical: str,
    *legacy: str,
    env: Optional[Mapping[str, str]] = None,
    default: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Return ``(value, source_var_name)`` preferring ``canonical`` over ``legacy`` aliases.

    Empty or whitespace-only values are treated as unset so explicit non-empty
    values in lower-priority aliases can still apply.
    """
    src = os.environ if env is None else env
    aliases = legacy if legacy else (ENV_CATALOG[canonical].legacy if canonical in ENV_CATALOG else ())
    for name in (canonical, *aliases):
        raw = src.get(name)
        if raw is not None and str(raw).strip() != "":
            return str(raw), name
    return default, None


def get_env(
    canonical: str,
    *legacy: str,
    env: Optional[Mapping[str, str]] = None,
    default: Optional[str] = None,
) -> Optional[str]:
    """Resolve ``canonical`` with fallback to ``legacy`` aliases (or catalog aliases when omitted)."""
    val, _ = get_env_with_source(canonical, *legacy, env=env, default=default)
    return val


def get_env_bool(
    canonical: str,
    *legacy: str,
    env: Optional[Mapping[str, str]] = None,
    default: bool = False,
) -> bool:
    """Resolve a boolean environment variable preferring ``canonical`` over ``legacy`` aliases."""
    val = get_env(canonical, *legacy, env=env, default=None)
    if val is None:
        return bool(default)
    low = val.strip().lower()
    if low in _TRUE_VALUES:
        return True
    if low in _FALSE_VALUES:
        return False
    return bool(default)


def dump_resolved_env(env: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """Return a redacted snapshot of set canonical ``YSKN_*`` environment variables.

    Secret keys (including ``YSKN_API_KEY`` / ``YASAKANI_API_KEY`` and any name
    matching secret fragments) are always replaced with ``"<redacted>"``.
    """
    out: Dict[str, str] = {}
    src = os.environ if env is None else env
    for canonical, spec in ENV_CATALOG.items():
        val, source_name = get_env_with_source(canonical, *spec.legacy, env=src, default=None)
        if source_name is None or val is None:
            continue
        if spec.secret or _is_secret_name(canonical) or _is_secret_name(source_name):
            out[canonical] = "<redacted>"
        else:
            out[canonical] = val
    return out


__all__ = [
    "EnvSpec",
    "ENV_CATALOG",
    "get_env",
    "get_env_with_source",
    "get_env_bool",
    "dump_resolved_env",
]
