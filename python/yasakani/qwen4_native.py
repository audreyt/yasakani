# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""ctypes binding and high-level wrapper for ``yskn_qwen4.dll`` (or ``yskn.dll`` Qwen4 extension).

Matches ``qwen4_capi.h`` byte-for-byte. Supports both real shared libraries
(``ctypes.CDLL``) and injected ctypes/mock libraries for offline testing.
"""
from __future__ import annotations

import ctypes as C
import math
import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from ._native import (
        YasakaniError as _BaseError,
        _ensure_wsl_ptxjit_preloaded as _nat_ensure_wsl_ptxjit,
        preload_wsl_ptxjit,
    )
except ImportError:
    try:
        from yasakani._native import (  # type: ignore[import-not-found]
            YasakaniError as _BaseError,
            _ensure_wsl_ptxjit_preloaded as _nat_ensure_wsl_ptxjit,
            preload_wsl_ptxjit,
        )
    except Exception:
        _BaseError = RuntimeError  # type: ignore[assignment,misc]
        _WSL_Q4_PTXJIT_DONE = False

        def preload_wsl_ptxjit(
            *,
            drivers_dir: str | os.PathLike[str] = "/usr/lib/wsl/drivers",
            plat: Optional[str] = None,
            environ: Optional[Dict[str, str]] = None,
            loader: Any = None,
        ) -> Optional[str]:
            p_sys = sys.platform if plat is None else plat
            if not p_sys.startswith("linux"):
                return None
            env = os.environ if environ is None else environ
            if (env.get("YASAKANI_WSL_PRELOAD_PTXJIT") or "").strip().lower() in ("0", "false", "no", "off"):
                return None
            try:
                root = Path(drivers_dir)
                if not root.is_dir():
                    return None
                cands = [p for p in root.glob("nv_dispi.inf_*/libnvidia-ptxjitcompiler.so.1") if p.is_file()]
                if not cands:
                    return None
                cands.sort(key=lambda p: (p.stat().st_mtime_ns, str(p)), reverse=True)
            except Exception:
                return None
            cdll_fn = C.CDLL if loader is None else loader
            mode = getattr(C, "RTLD_GLOBAL", 0)
            for cand in cands:
                try:
                    cdll_fn(str(cand), mode=mode)
                    return str(cand)
                except Exception:
                    continue
            return None

        def _nat_ensure_wsl_ptxjit() -> None:
            global _WSL_Q4_PTXJIT_DONE
            if _WSL_Q4_PTXJIT_DONE:
                return
            _WSL_Q4_PTXJIT_DONE = True
            preload_wsl_ptxjit()


class Qwen4Error(_BaseError):
    """Engine or C ABI error raised by the Qwen4 native runtime."""


# ---- Constants matching qwen4_capi.h --------------------------------------------------------------------------------
ABI_VERSION = 1
VOCAB_SIZE = 248320
HIDDEN_SIZE = 2048
NUM_LAYERS = 40
MAX_NATIVE_CTX = 1048576

ROTG4_KV_BYTES_PER_TOK = 5440
FP8_IDX_BYTES_PER_TOK = 320
ROTG4_TOTAL_BYTES_PER_TOK = 5760
BF16_KV_BYTES_PER_TOK = 20480
BF16_IDX_BYTES_PER_TOK = 640
BF16_TOTAL_BYTES_PER_TOK = 21120
FIXED_STATE_BYTES = 64_536_576  # 61.55 MiB (30L GDN FP32 S + 30L GDN conv + 1L PLE conv)

# Native Vision Tower & 3D MRoPE geometry matching q4_vision.hpp / yskn_qwen4_abi.h
VISION_PATCH_SIZE = 16
VISION_SPATIAL_MERGE = 2
VISION_STRIDE_PX = VISION_PATCH_SIZE * VISION_SPATIAL_MERGE  # 32 px
VISION_PATCH_DIM = 1536  # 3 * 2 * 16 * 16
VISION_OUT_DIM = HIDDEN_SIZE  # 2048
VISION_IMAGE_PAD_ID = 248056
VISION_VIDEO_PAD_ID = 248057

# Container 4-byte binary magic headers:
#   - Main Qwen4 weights (`.yskn` or legacy `.yq4`): `YQK4` (q4_format.hpp) / `YQ4\0`
#   - Legacy non-Qwen4 YASAKANI weights (Qwen3.8 / Gemma 4 / Inkling-2): `YSKN` (never matched as Qwen4!)
#   - Qwen4 sidecars: `YQD2` (DFlash2 drafter), `YQV4` (Vision Tower), `PLE8` / `PLE4` (Layer-1 PLE)
QWEN4_CONTAINER_MAGICS: Tuple[bytes, ...] = (b"YQK4", b"YQ4\x00")
QWEN4_DFLASH2_MAGIC = b"YQD2"
QWEN4_VISION_MAGIC = b"YQV4"
QWEN4_PLE_MAGICS: Tuple[bytes, ...] = (b"PLE8", b"PLE4")
LEGACY_YSKN_MAGIC = b"YSKN"
_NON_WEIGHTS_MAGICS: Tuple[bytes, ...] = (
    LEGACY_YSKN_MAGIC,
    QWEN4_DFLASH2_MAGIC,
    QWEN4_VISION_MAGIC,
    *QWEN4_PLE_MAGICS,
)


def read_file_magic(path: str | os.PathLike[str], n: int = 4) -> bytes:
    """Read the leading ``n`` magic bytes of a file (returns ``b""`` on error)."""
    try:
        with open(path, "rb") as fh:
            return fh.read(n)
    except OSError:
        return b""


def is_qwen4_weights_file(path: str | os.PathLike[str], *, allow_yq4_ext: bool = True) -> bool:
    """True when ``path`` is a Qwen4 main weights container (``.yskn`` or ``.yq4`` with ``YQK4``/``YQ4\\0`` magic).

    Existing YASAKANI ``.yskn`` models (magic ``YSKN``) and Qwen4 sidecars (``YQD2``/``YQV4``/``PLE8``/``PLE4``)
    always return ``False``.
    """
    p = Path(path)
    if not p.is_file():
        return False
    magic = read_file_magic(p, 4)
    if magic in QWEN4_CONTAINER_MAGICS:
        return True
    if magic in _NON_WEIGHTS_MAGICS:
        return False
    if allow_yq4_ext and p.suffix.lower() == ".yq4":
        low = p.name.lower()
        return not any(k in low for k in ("dflash", "draft", "mtp", "vision"))
    return False


def is_qwen4_dflash2_file(path: str | os.PathLike[str]) -> bool:
    """True when ``path`` is a Qwen4 DFlash2 drafter container (magic ``YQD2``)."""
    p = Path(path)
    return p.is_file() and read_file_magic(p, 4) == QWEN4_DFLASH2_MAGIC


def is_qwen4_vision_file(path: str | os.PathLike[str]) -> bool:
    """True when ``path`` is a Qwen4 Vision Tower sidecar container (magic ``YQV4``)."""
    p = Path(path)
    return p.is_file() and read_file_magic(p, 4) == QWEN4_VISION_MAGIC

# Status codes
STATUS_OK = 0
STATUS_ERR_INVALID_ARG = -1
STATUS_ERR_IO = -2
STATUS_ERR_FORMAT = -3
STATUS_ERR_OOM_VRAM = -4
STATUS_ERR_OOM_HOST = -5
STATUS_ERR_CUDA = -6
STATUS_ERR_CTX_FULL = -7
STATUS_ERR_CANCELLED = -8
STATUS_ERR_UNSUPPORTED = -9
STATUS_ERR_INTERNAL = -10

# KV cache modes
KV_ROTG4 = 0
KV_BF16 = 1
KV_MODE_NAMES: Dict[int, str] = {KV_ROTG4: "rotg4", KV_BF16: "bf16"}

# PLE Host RAM modes
PLE_AUTO = 0
PLE_FP8_PINNED = 1
PLE_Q4_PINNED = 2
PLE_MMAP = 3
PLE_VRAM = 4
PLE_MODE_NAMES: Dict[int, str] = {
    PLE_AUTO: "auto",
    PLE_FP8_PINNED: "fp8_pinned",
    PLE_Q4_PINNED: "q4_pinned",
    PLE_MMAP: "mmap",
    PLE_VRAM: "vram",
}
PLE_MODE_BY_NAME: Dict[str, int] = {v: k for k, v in PLE_MODE_NAMES.items()}

# Drafter modes
DRAFT_NONE = 0
DRAFT_DFLASH2 = 1
DRAFT_MTP = 2
DRAFT_MODE_NAMES: Dict[int, str] = {
    DRAFT_NONE: "none",
    DRAFT_DFLASH2: "dflash2",
    DRAFT_MTP: "mtp",
}
DRAFT_MODE_BY_NAME: Dict[str, int] = {v: k for k, v in DRAFT_MODE_NAMES.items()}


# ---- ctypes Structures matching qwen4_capi.h ------------------------------------------------------------------------
class Qwen4CreateParams(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("flags", C.c_int32),
        ("yq4_path", C.c_char_p),
        ("ple_path", C.c_char_p),
        ("draft_path", C.c_char_p),
        ("max_ctx", C.c_int32),
        ("device", C.c_int32),
        ("kv_mode", C.c_int32),
        ("ple_mode", C.c_int32),
        ("draft_mode", C.c_int32),
        ("use_graph", C.c_int32),
    ]


class Qwen4LayerChecksum(C.Structure):
    _fields_ = [
        ("layer", C.c_int32),
        ("rms", C.c_float),
        ("sum", C.c_float),
        ("head4", C.c_float * 4),
    ]


class Qwen4DraftOut(C.Structure):
    _fields_ = [
        ("n_tokens", C.c_int32),
        ("n_drafted", C.c_int32),
        ("n_accepted", C.c_int32),
        ("stopped", C.c_int32),
    ]


class Qwen4Info(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("abi_version", C.c_int32),
        ("vocab_size", C.c_int32),
        ("hidden_size", C.c_int32),
        ("num_layers", C.c_int32),
        ("max_ctx", C.c_int32),
        ("kv_mode", C.c_int32),
        ("ple_mode", C.c_int32),
        ("draft_mode", C.c_int32),
        ("draft_block_size", C.c_int32),
        ("vram_bytes", C.c_uint64),
        ("host_ple_bytes", C.c_uint64),
        ("fixed_state_bytes", C.c_uint64),
    ]


# ---- Function signatures --------------------------------------------------------------------------------------------
P = C.c_void_p
U8 = C.c_uint8
U16 = C.c_uint16
I32 = C.c_int32
I64 = C.c_int64
U64 = C.c_uint64
F32 = C.c_float

REQUIRED_SIGNATURES: Dict[str, Tuple[list, Any]] = {
    "yskn_q4_create": ([C.POINTER(Qwen4CreateParams)], P),
    "yskn_q4_free": ([P], None),
    "yskn_q4_reset": ([P], I32),
    "yskn_q4_prefill": ([P, C.POINTER(I32), I32, C.POINTER(I32)], I32),
    "yskn_q4_step": ([P, I32, I32, C.POINTER(I32)], I32),
    "yskn_q4_step_draft": (
        [P, I32, I32, C.POINTER(I32), I32, C.POINTER(I32), I32, C.POINTER(Qwen4DraftOut)],
        I32,
    ),
    "yskn_q4_get_logits": ([P, C.POINTER(F32), I32], I32),
    "yskn_q4_selfcheck": (
        [
            P,
            C.POINTER(I32),
            I32,
            I32,
            C.POINTER(I32),
            C.POINTER(Qwen4LayerChecksum),
            I32,
            C.POINTER(I32),
        ],
        I32,
    ),
    "yskn_q4_kv_bytes_per_tok": ([P], I64),
    "yskn_q4_ple_mode": ([P], I32),
}

VISION_SIGNATURES: Dict[str, Tuple[list, Any]] = {
    "yskn_q4_load_vision": ([P, C.c_char_p], I32),
    "yskn_q4_unload_vision": ([P], I32),
    "yskn_q4_vision_loaded": ([P], I32),
    "yskn_q4_vision_vram_bytes": ([P], U64),
    "yskn_q4_encode_image_patches": (
        [P, C.POINTER(F32), I32, I32, I32, C.POINTER(U16), I32, C.POINTER(I32)],
        I32,
    ),
    "yskn_q4_encode_rgb_u8": (
        [P, C.POINTER(U8), I32, I32, I32, C.POINTER(U16), I32, C.POINTER(I32)],
        I32,
    ),
    "yskn_q4_prefill_multimodal": (
        [
            P,
            C.POINTER(I32),
            I32,
            C.POINTER(U16),
            I32,
            C.POINTER(I32),
            I32,
            C.POINTER(I32),
            I32,
            C.POINTER(I32),
        ],
        I32,
    ),
}

OPTIONAL_SIGNATURES: Dict[str, Tuple[list, Any]] = {
    "yskn_q4_clef_features": (
        [P, C.POINTER(I32), I32, C.POINTER(I32), I32, C.POINTER(F32), C.POINTER(F32)], I32
    ),
    "yskn_q4_position": ([P], I32),
    "yskn_q4_vocab_size": ([P], I32),
    "yskn_q4_info_get": ([P, C.POINTER(Qwen4Info)], I32),
    "yskn_q4_cancel": ([P], I32),
    "yskn_q4_truncate": ([P, I32], I32),
    "yskn_q4_set_sampling": ([P, F32, F32, I32, F32, U64], I32),
    "yskn_q4_last_error": ([], C.c_char_p),
    "yskn_q4_build_info": ([], C.c_char_p),
    **VISION_SIGNATURES,
}

# Additive Looped-Qwen4 C ABI extensions (bound optionally so older DLLs keep supports_loop=False
# and legacy ABI v1 25-symbol tables remain 100% unchanged).
LOOP_SIGNATURES: Dict[str, Tuple[list, Any]] = {
    "yskn_q4_loop_info": ([P, C.POINTER(I32), C.POINTER(F32)], I32),
    "yskn_q4_set_loop_omega": ([P, F32], I32),
}

STEER_SIGNATURES: Dict[str, Tuple[list, Any]] = {
    "yskn_q4_add_steer": ([P, C.c_char_p], I32),
    "yskn_q4_clear_steer": ([P], I32),
    "yskn_q4_steer_count": ([P], I32),
}

STEER_STATS_SIGNATURES: Dict[str, Tuple[list, Any]] = {
    "yskn_q4_steer_stats": ([P, C.POINTER(U64), C.POINTER(U64)], I32),
    "yskn_q4_steer_reset_stats": ([P], I32),
}

STEER_TEST_SIGNATURES: Dict[str, Tuple[list, Any]] = {
    "yskn_q4_steer_test_apply": (
        [
            C.POINTER(C.c_char_p),
            I32,
            I32,
            I32,
            I32,
            I32,
            I32,
            C.POINTER(F32),
            C.POINTER(U64),
            C.POINTER(U64),
        ],
        I32,
    ),
}

# Additive process-wide token suppression C ABI extension (bound optionally so legacy DLLs keep supports_suppress=False).
SUPPRESS_SIGNATURES: Dict[str, Tuple[list, Any]] = {
    "yskn_q4_set_suppress": ([P, C.POINTER(I32), I32], I32),
}

# Additive selfcheck v2 verification C ABI extensions (bound optionally so legacy 31-export DLLs
# keep supports_verify_nll=False / supports_verify_batch_logits=False and trigger Python fallbacks).
VERIFY_SIGNATURES: Dict[str, Tuple[list, Any]] = {
    "yskn_q4_verify_nll": (
        [
            P,
            C.POINTER(I32),
            I32,
            I32,
            C.POINTER(F32),
            C.POINTER(I32),
            C.POINTER(F32),
            C.POINTER(I32),
        ],
        I32,
    ),
    "yskn_q4_verify_batch_logits": (
        [
            P,
            C.POINTER(I32),
            I32,
            C.POINTER(F32),
            C.POINTER(I32),
            C.POINTER(F32),
        ],
        I32,
    ),
}

# Saving the whole conversation state to host memory and putting it back (the conversation cache, --conv-cache-mib).
STATE_SIGNATURES: Dict[str, Tuple[list, Any]] = {
    "yskn_q4_state_bytes": ([P, C.POINTER(U64)], I32),
    "yskn_q4_state_save": ([P, P, U64, C.POINTER(U64)], I32),
    "yskn_q4_state_restore": ([P, P, U64], I32),
}
# The version of the saved state blob (3 = it carries the extra passes of Looped-Qwen4); absent before v3.
STATE_VERSION_SIGNATURES: Dict[str, Tuple[list, Any]] = {
    "yskn_q4_state_version": ([], I32),
}
PINNED_SIGNATURES: Dict[str, Tuple[list, Any]] = {
    "yskn_q4_host_pinned": ([U64, C.POINTER(P)], I32),
    "yskn_q4_host_pinned_free": ([P], I32),
}
OPTIONAL_SIGNATURES.update(STATE_SIGNATURES)
OPTIONAL_SIGNATURES.update(PINNED_SIGNATURES)
OPTIONAL_SIGNATURES.update(STATE_VERSION_SIGNATURES)



MAIN_LIBRARY_NAMES = ("yskn.dll", "libyskn.so", "libyskn_hip.so", "libyskn.dylib")
QWEN4_LIBRARY_NAME = (
    "yskn_qwen4.dll"
    if sys.platform == "win32"
    else ("libyskn_qwen4.dylib" if sys.platform == "darwin" else "libyskn_qwen4.so")
)
MAIN_LIBRARY_NAME = (
    "yskn.dll"
    if sys.platform == "win32"
    else ("libyskn.dylib" if sys.platform == "darwin" else "libyskn.so")
)
QWEN4_HIP_LIBRARY_NAME = "libyskn_qwen4_hip.so"


def _is_rocm_environment(environ: Optional[Dict[str, str]] = None, plat: Optional[str] = None) -> bool:
    """Best-effort detection of an AMD ROCm/HIP Linux environment without initializing HIP/CUDA."""
    p = sys.platform if plat is None else plat
    if p in ("win32", "darwin"):
        return False
    env = os.environ if environ is None else environ
    for var in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        if var in env and (env.get(var) or "").strip():
            return True
    for var in ("YASAKANI_ROCM_SMI", "YASAKANI_AMD_SMI"):
        v = (env.get(var) or "").strip()
        if v and v.lower() != "none":
            return True
    import shutil as _shutil
    if not _shutil.which("nvidia-smi"):
        if _shutil.which("rocm-smi") or _shutil.which("amd-smi") or os.path.isdir("/opt/rocm"):
            return True
    return False


def _candidate_paths(
    explicit: Optional[str],
    *,
    plat: Optional[str] = None,
    prefer_hip: Optional[bool] = None,
    environ: Optional[Dict[str, str]] = None,
) -> List[Path]:
    out: List[Path] = []
    seen: set[str] = set()
    p_sys = sys.platform if plat is None else plat
    is_win = (p_sys == "win32")
    is_darwin = (p_sys == "darwin")
    env = os.environ if environ is None else environ
    hip_first = _is_rocm_environment(env, plat=p_sys) if prefer_hip is None else bool(prefer_hip)
    q4_names = (
        ("yskn_qwen4.dll",)
        if is_win
        else (
            ("libyskn_qwen4.dylib", "libyskn_qwen4.so")
            if is_darwin
            else ((QWEN4_HIP_LIBRARY_NAME, "libyskn_qwen4.so") if hip_first else ("libyskn_qwen4.so", QWEN4_HIP_LIBRARY_NAME))
        )
    )
    main_names = (
        ("yskn.dll",)
        if is_win
        else (
            ("libyskn.dylib", "libyskn.so")
            if is_darwin
            else (("libyskn_hip.so", "libyskn.so") if hip_first else ("libyskn.so", "libyskn_hip.so"))
        )
    )

    def _add(p: Path) -> None:
        key = os.path.normcase(os.path.abspath(str(p)))
        if key not in seen:
            seen.add(key)
            out.append(p)

    def _add_hint(raw: str) -> None:
        p = Path(raw)
        if p.is_dir():
            for n in q4_names:
                _add(p / n)
            for n in main_names:
                _add(p / n)
        elif p.name.lower() in MAIN_LIBRARY_NAMES:
            # Launcher/CLI often passes --dll engine/yskn.dll or libyskn.so; prefer sibling yskn_qwen4 first!
            for n in q4_names:
                _add(p.parent / n)
            _add(p)
        else:
            _add(p)

    if explicit:
        _add_hint(explicit)
        return out

    q4_env = (env.get("YASAKANI_QWEN4_DLL") or "").strip()
    if q4_env:
        _add_hint(q4_env)
    main_env = (env.get("YASAKANI_DLL") or "").strip()
    if main_env:
        _add_hint(main_env)

    here = Path(__file__).resolve().parent
    search_dirs: List[Path] = [
        here,
        here / "bin",
        here / "engine",
        here.parent,
        here.parent / "bin",
        here.parent / "engine",
    ]
    if len(here.parents) >= 2:
        root = here.parents[1]
        hip_dirs = [
            root / "build_qwen4_hip" / "bin",
            root / "build_qwen4_hip",
            root / "build_hip" / "bin",
            root / "build_hip" / "Release",
            root / "build_hip",
            root / "build_rocm" / "bin",
            root / "build_rocm",
        ]
        std_dirs = [
            root / "engine",
            root / "bin",
            root / "build" / "bin",
            root / "build" / "bin" / "Release",
            root / "build" / "Release",
            root / "build_qwen4" / "bin",
            root / "build_qwen4" / "Release",
            root / "build_qwen4_vk" / "bin",
            root / "build_qwen4_vk",
        ]
        if hip_first and not is_win:
            search_dirs.extend(hip_dirs)
            search_dirs.extend(std_dirs)
        else:
            search_dirs.extend(std_dirs)
            if not is_win:
                search_dirs.extend(hip_dirs)
    # Also walk up ancestor folders (e.g. quickstart <home>/venv/Lib/site-packages/yasakani -> <home>/engine/)
    for anc in list(here.parents)[:5]:
        search_dirs.append(anc / "engine")
    search_dirs.extend(
        [
            here.parent / "work" / "engine" / "build" / "Release",
            here.parent / "work" / "engine" / "build",
            Path.cwd() / "build_qwen4_vk" / "bin",
            Path.cwd() / "engine",
            Path.cwd() / "bin",
        ]
    )
    if is_darwin:
        search_dirs.extend([Path("/opt/homebrew/lib"), Path("/usr/local/lib"), Path("/usr/lib")])
    elif not is_win:
        search_dirs.extend([Path("/usr/local/lib"), Path("/usr/lib")])

    # Prefer dedicated yskn_qwen4.{dll,so} (and HIP builds on ROCm) across all search dirs before falling back to yskn.{dll,so}.
    for d in search_dirs:
        for n in q4_names:
            _add(d / n)
    for d in search_dirs:
        for n in main_names:
            _add(d / n)
    return out


def find_qwen4_library(
    explicit: Optional[str] = None,
    *,
    plat: Optional[str] = None,
    prefer_hip: Optional[bool] = None,
    environ: Optional[Dict[str, str]] = None,
) -> Path:
    """Locate ``yskn_qwen4.dll`` / ``libyskn_qwen4.so`` / ``libyskn_qwen4.dylib``."""
    tried: List[str] = []
    for p in _candidate_paths(explicit, plat=plat, prefer_hip=prefer_hip, environ=environ):
        tried.append(str(p))
        if p.is_file():
            return p.resolve()
    raise Qwen4Error(
        "Qwen4 engine library (yskn_qwen4.dll / libyskn_qwen4.so / libyskn_qwen4.dylib) not found; "
        "set YASAKANI_QWEN4_DLL or pass dll=. Looked in: " + "; ".join(tried)
    )


class Qwen4NativeLib:
    """Loaded Qwen4 native C ABI library with typed ctypes bindings.

    Can either load a shared library from ``path`` via ``ctypes.CDLL``, or wrap
    an already-loaded ``cdll`` / ctypes-compatible mock library object (used by
    offline unit tests).
    """

    def __init__(self, path: Optional[str | os.PathLike[str]] = None, *, cdll: Any = None):
        if cdll is not None:
            self.path = Path(str(path)) if path is not None else Path("<in-memory-mock>")
            self.dll = cdll
        else:
            self.path = find_qwen4_library(str(path) if path is not None else None)
            os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
            _nat_ensure_wsl_ptxjit()
            try:
                self.dll = C.CDLL(str(self.path))
            except OSError as ex:
                raise Qwen4Error(f"failed to load Qwen4 library {self.path}: {ex}") from ex
            try:
                from . import _native as _nat_mod
                _nat_mod._LOADED.append(str(self.path))
            except Exception:
                try:
                    import yasakani._native as _nat_mod  # type: ignore[import-not-found]
                    _nat_mod._LOADED.append(str(self.path))
                except Exception:
                    pass

        self.fn: Dict[str, Any] = {}
        missing: List[str] = []
        for name, (argtypes, restype) in REQUIRED_SIGNATURES.items():
            f = getattr(self.dll, name, None)
            if f is None:
                missing.append(name)
                continue
            if hasattr(f, "argtypes") and not isinstance(f, C._CFuncPtr):
                f.argtypes = argtypes
                f.restype = restype
            elif isinstance(f, C._CFuncPtr) and not getattr(f, "_mock_fixed_sig", False):
                try:
                    f.argtypes = argtypes
                    f.restype = restype
                except (AttributeError, TypeError):
                    pass
            self.fn[name] = f
        if missing:
            raise Qwen4Error("Qwen4 library is missing required C ABI exports: " + ", ".join(missing))

        for sig_map in (
            OPTIONAL_SIGNATURES,
            LOOP_SIGNATURES,
            STEER_SIGNATURES,
            STEER_STATS_SIGNATURES,
            STEER_TEST_SIGNATURES,
            SUPPRESS_SIGNATURES,
            VERIFY_SIGNATURES,
        ):
            for name, (argtypes, restype) in sig_map.items():
                f = getattr(self.dll, name, None)
                if f is None:
                    continue
                if hasattr(f, "argtypes") and not isinstance(f, C._CFuncPtr):
                    f.argtypes = argtypes
                    f.restype = restype
                elif isinstance(f, C._CFuncPtr) and not getattr(f, "_mock_fixed_sig", False):
                    try:
                        f.argtypes = argtypes
                        f.restype = restype
                    except (AttributeError, TypeError):
                        pass
                self.fn[name] = f

    @property
    def supports_truncate(self) -> bool:
        return "yskn_q4_truncate" in self.fn

    @property
    def supports_cancel(self) -> bool:
        return "yskn_q4_cancel" in self.fn

    @property
    def supports_set_sampling(self) -> bool:
        return "yskn_q4_set_sampling" in self.fn

    @property
    def supports_spec_sampling(self) -> bool:
        if not self.supports_set_sampling:
            return False
        info = self.build_info()
        return "spec_sample=1" in {tok.strip() for tok in info.split(";") if tok.strip()}

    @property
    def is_vulkan(self) -> bool:
        info = self.build_info()
        return "backend=vulkan" in {tok.strip() for tok in info.split(";") if tok.strip()}

    @property
    def supports_vision(self) -> bool:
        if not all(name in self.fn for name in VISION_SIGNATURES):
            return False
        info = self.build_info()
        if info:
            tokens = {tok.strip() for tok in info.split(";") if tok.strip()}
            if "vision=0" in tokens:
                return False
        return True

    @property
    def supports_loop(self) -> bool:
        return all(name in self.fn for name in LOOP_SIGNATURES)

    @property
    def supports_steer(self) -> bool:
        return all(name in self.fn for name in STEER_SIGNATURES)

    @property
    def supports_suppress(self) -> bool:
        return all(name in self.fn for name in SUPPRESS_SIGNATURES)

    @property
    def supports_verify_nll(self) -> bool:
        return "yskn_q4_verify_nll" in self.fn

    @property
    def supports_verify_batch_logits(self) -> bool:
        return "yskn_q4_verify_batch_logits" in self.fn

    @property
    def supports_state(self) -> bool:
        """The library can save the conversation state to host memory and restore it (yskn_q4_state_*)."""
        return all(name in self.fn for name in STATE_SIGNATURES)

    @property
    def state_version(self) -> int:
        """Version of the saved state blob: 0 = cannot save, 2 = no Looped-Qwen4 state, 3 = carries the extra passes."""
        if not self.supports_state:
            return 0
        f = self.fn.get("yskn_q4_state_version")
        return int(f()) if f is not None else 2

    @property
    def supports_pinned(self) -> bool:
        return all(name in self.fn for name in PINNED_SIGNATURES)

    def last_error(self) -> str:
        f = self.fn.get("yskn_q4_last_error")
        if f is None:
            return ""
        raw = f()
        if not raw:
            return ""
        if isinstance(raw, int):
            raw = C.string_at(raw)
        return raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw)

    def build_info(self) -> str:
        f = self.fn.get("yskn_q4_build_info")
        if f is None:
            return ""
        raw = f()
        if not raw:
            return ""
        if isinstance(raw, int):
            raw = C.string_at(raw)
        return raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw)


def _i32_ptr(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(C.POINTER(C.c_int32))


def _f32_ptr(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(C.POINTER(C.c_float))


def _u8_ptr(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(C.POINTER(C.c_uint8))


def _u16_ptr(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(C.POINTER(C.c_uint16))


class Qwen4HostBuffer:
    """Host memory for a saved conversation state: pinned (yskn_q4_host_pinned, copies run as DMA) when the library has it,
    else ordinary memory.  Freed by :meth:`free` (or when collected)."""

    def __init__(self, lib: "Qwen4NativeLib", nbytes: int):
        if nbytes < 1:
            raise ValueError("a host buffer needs at least one byte")
        self._lib, self.cap, self._keep = lib, int(nbytes), None
        if lib.supports_pinned:
            p = C.c_void_p()
            rc = int(lib.fn["yskn_q4_host_pinned"](C.c_uint64(self.cap), C.byref(p)))
            if rc != STATUS_OK or not p.value:
                raise Qwen4Error(lib.last_error() or "pinned host memory of %d bytes could not be had" % self.cap)
            self.ptr, self.pinned = p, True
        else:
            self._keep = C.create_string_buffer(self.cap)
            self.ptr, self.pinned = C.c_void_p(C.addressof(self._keep)), False

    def free(self) -> None:
        if self.ptr is not None:
            if self.pinned:
                self._lib.fn["yskn_q4_host_pinned_free"](self.ptr)
            self.ptr, self.cap, self._keep = None, 0, None

    def __del__(self) -> None:
        try:
            self.free()
        except Exception:  # noqa: BLE001  at interpreter exit
            pass


class Qwen4Engine:
    """High-level thread-safe Python wrapper over ``yskn_q4_*`` C ABI.

    Maintains an exact mirror (``_fed_ids``) of the token sequence currently
    committed inside the engine's GDN + PLE + QSA caches so multi-turn prompts
    automatically reuse live prefix state without redundant prefill.
    """

    supports_logits: bool = True

    def __init__(
        self,
        yq4_path: str | os.PathLike[str],
        ple_path: str | os.PathLike[str],
        *,
        max_ctx: int = 32768,
        device: int = 0,
        kv_mode: int | str = KV_ROTG4,
        ple_mode: int | str = PLE_AUTO,
        draft_path: Optional[str | os.PathLike[str]] = None,
        draft_mode: int | str = DRAFT_NONE,
        use_graph: bool = True,
        flags: int = 0,
        dll: Optional[str | os.PathLike[str]] = None,
        lib: Optional[Qwen4NativeLib] = None,
    ):
        self.lib = lib if lib is not None else Qwen4NativeLib(dll)
        self._f = self.lib.fn
        self._lock = threading.RLock()
        self._cancelled = False
        self._had_cancel = False
        self._doubtful = False                     # set by any failed native call until the next reset / restore
        self._reset_error: Optional[str] = None
        self._handle: Any = None
        self._fed_ids: List[int] = []
        self._fed_mm_sig: Optional[Tuple[Any, ...]] = None
        self._last_pred: Optional[int] = None
        self._vision_path: Optional[str] = None
        self._suppress_ids: Tuple[int, ...] = ()
        self._suppress_set: frozenset[int] = frozenset()
        self._suppress_arr: Optional[np.ndarray] = None
        self._cached_steer_count: int = 0
        self._cached_cast_stats: Tuple[int, int] = (0, 0)

        kv_code = KV_ROTG4 if kv_mode in (KV_ROTG4, "rotg4") else (KV_BF16 if kv_mode in (KV_BF16, "bf16") else int(kv_mode))
        ple_code = PLE_MODE_BY_NAME[ple_mode] if isinstance(ple_mode, str) else int(ple_mode)
        draft_code = DRAFT_MODE_BY_NAME[draft_mode] if isinstance(draft_mode, str) else int(draft_mode)
        if draft_path is not None and draft_code == DRAFT_NONE:
            draft_code = DRAFT_DFLASH2

        self._yq4_bytes = str(yq4_path).encode("utf-8")
        self._ple_bytes = str(ple_path).encode("utf-8")
        self._draft_bytes = str(draft_path).encode("utf-8") if draft_path is not None else None

        params = Qwen4CreateParams(
            struct_size=C.sizeof(Qwen4CreateParams),
            flags=int(flags),
            yq4_path=self._yq4_bytes,
            ple_path=self._ple_bytes,
            draft_path=self._draft_bytes,
            max_ctx=int(max_ctx),
            device=int(device),
            kv_mode=int(kv_code),
            ple_mode=int(ple_code),
            draft_mode=int(draft_code),
            use_graph=1 if use_graph else 0,
        )
        handle = self._f["yskn_q4_create"](C.byref(params))
        if not handle:
            msg = self.lib.last_error() or "yskn_q4_create returned NULL"
            raise Qwen4Error(f"failed to initialize Qwen4 engine: {msg}")
        self._handle = handle

        try:
            self.max_ctx = int(max_ctx)
            self.kv_mode = kv_code
            self.use_graph = bool(use_graph)
            self.draft_mode = draft_code
            self.draft_block_size = 8 if draft_code == DRAFT_DFLASH2 else (2 if draft_code == DRAFT_MTP else 0)
            self.vram_bytes = 0
            self.host_ple_bytes = 0
            self.fixed_state_bytes = FIXED_STATE_BYTES
            self.vocab_size = VOCAB_SIZE

            if "yskn_q4_vocab_size" in self._f:
                v = int(self._f["yskn_q4_vocab_size"](self._handle))
                if v > 0:
                    self.vocab_size = v
            if "yskn_q4_info_get" in self._f:
                info = Qwen4Info(struct_size=C.sizeof(Qwen4Info))
                rc = int(self._f["yskn_q4_info_get"](self._handle, C.byref(info)))
                if rc == STATUS_OK:
                    if info.vocab_size > 0:
                        self.vocab_size = int(info.vocab_size)
                    if info.max_ctx > 0:
                        self.max_ctx = int(info.max_ctx)
                    self.kv_mode = int(info.kv_mode)
                    self.draft_mode = int(info.draft_mode)
                    self.draft_block_size = int(info.draft_block_size)
                    self.vram_bytes = int(info.vram_bytes)
                    self.host_ple_bytes = int(info.host_ple_bytes)
                    if info.fixed_state_bytes > 0:
                        self.fixed_state_bytes = int(info.fixed_state_bytes)

            self._logits_buf = np.empty(self.vocab_size, dtype=np.float32)
        except Exception:
            self.close()
            raise

    def _need_open(self, *, for_reset: bool = False) -> None:
        if not self._handle:
            raise Qwen4Error("Qwen4Engine is closed")
        if self._reset_error is not None and not for_reset:
            raise Qwen4Error(f"{self._reset_error}. Reset or reopen the Qwen4 engine before reuse.")

    def _check(self, rc: int, op: str, *, recover: bool = False) -> None:
        if rc != STATUS_OK:
            # A failed native call leaves a state that keep_after_disconnect will not keep.  The exception: step_draft refused
            # because the cancel flag was already set (qwen4_capi.cpp checks it before the round and changes nothing).
            if not (rc == STATUS_ERR_CANCELLED and op == "yskn_q4_step_draft"):
                self._doubtful = True
            detail = self.lib.last_error()
            msg = f"{op} failed (code {rc})" + (f": {detail}" if detail else "")
            error = Qwen4Error(msg)
            if recover:
                self._reset_after_error(error)
            raise error

    def _reset_after_error(self, error: Exception) -> None:
        """Recover from a potentially partial native update while retaining its diagnostic."""
        try:
            self._reset_locked()
        except Exception as reset_error:
            self._reset_error = f"{error}. Reset recovery failed: {reset_error}"
            raise Qwen4Error(self._reset_error) from reset_error

    @property
    def kv_bytes_per_tok(self) -> int:
        with self._lock:
            self._need_open()
            return int(self._f["yskn_q4_kv_bytes_per_tok"](self._handle))

    @property
    def ple_mode(self) -> int:
        with self._lock:
            self._need_open()
            return int(self._f["yskn_q4_ple_mode"](self._handle))

    @property
    def ple_mode_name(self) -> str:
        return PLE_MODE_NAMES.get(self.ple_mode, f"unknown({self.ple_mode})")

    @property
    def supports_draft(self) -> bool:
        return self.draft_mode != DRAFT_NONE and self.draft_block_size > 0

    @property
    def supports_spec_sampling(self) -> bool:
        return self.lib.supports_spec_sampling

    @property
    def supports_vision(self) -> bool:
        return self.lib.supports_vision

    @property
    def supports_loop(self) -> bool:
        return self.lib.supports_loop

    @property
    def supports_steer(self) -> bool:
        return self.lib.supports_steer

    @property
    def supports_suppress(self) -> bool:
        return self.lib.supports_suppress

    @property
    def supports_verify_nll(self) -> bool:
        return self.lib.supports_verify_nll

    @property
    def supports_verify_batch_logits(self) -> bool:
        return self.lib.supports_verify_batch_logits

    def suppressed_count(self) -> int:
        return len(self._suppress_ids)

    def suppressed_ids(self) -> Tuple[int, ...]:
        return self._suppress_ids

    def set_suppress(self, ids: Optional[Sequence[int]]) -> int:
        """Set process-wide output token IDs to suppress (``None`` or empty sequence clears)."""
        uniq = sorted({int(x) for x in (() if ids is None else ids)})
        for x in uniq:
            if x < 0 or x >= int(self.vocab_size):
                raise Qwen4Error(f"suppress token ID {x} out of range [0, {self.vocab_size})")
        if int(self.vocab_size) - len(uniq) < 20:
            raise Qwen4Error(
                f"suppression mask must leave at least 20 unmasked token IDs (got {int(self.vocab_size) - len(uniq)})"
            )
        with self._lock:
            self._need_open()
            prev_ids = self._suppress_ids
            if not uniq:
                if self.supports_suppress and self._suppress_ids:
                    rc = int(self._f["yskn_q4_set_suppress"](self._handle, C.POINTER(C.c_int32)(), 0))
                    self._check(rc, "yskn_q4_set_suppress")
                self._suppress_ids = ()
                self._suppress_set = frozenset()
                self._suppress_arr = None
                self._last_pred = None
                if prev_ids:
                    self._invalidate_conv_cache_locked()
                return 0
            if not self.supports_suppress:
                raise Qwen4Error(
                    "loaded yskn_qwen4 library does not export token suppression API (yskn_q4_set_suppress)"
                )
            arr = np.ascontiguousarray(np.asarray(uniq, dtype=np.int32))
            rc = int(self._f["yskn_q4_set_suppress"](self._handle, _i32_ptr(arr), int(arr.size)))
            self._check(rc, "yskn_q4_set_suppress")
            self._suppress_ids = tuple(uniq)
            self._suppress_set = frozenset(uniq)
            self._suppress_arr = arr.astype(np.intp, copy=False)
            self._last_pred = None
            if self._suppress_ids != prev_ids:
                self._invalidate_conv_cache_locked()
            return len(self._suppress_ids)

    def loop_info(self) -> Tuple[int, float]:
        """Return active Looped-Qwen4 ``(passes, omega)``; gracefully returns ``(1, 0.0)`` on older DLLs."""
        with self._lock:
            self._need_open()
            if "yskn_q4_loop_info" not in self._f:
                return (1, 0.0)
            passes = C.c_int32(1)
            omega = C.c_float(0.0)
            rc = int(self._f["yskn_q4_loop_info"](self._handle, C.byref(passes), C.byref(omega)))
            if rc == STATUS_ERR_UNSUPPORTED:
                return (1, 0.0)
            self._check(rc, "yskn_q4_loop_info")
            return (int(passes.value), float(omega.value))

    def _invalidate_conv_cache_locked(self) -> None:
        cache = getattr(self, "_conv_cache", None)
        if cache is not None:
            inv = getattr(cache, "invalidate", None)
            if callable(inv):
                inv()
            elif hasattr(cache, "close"):
                cache.close()

    def set_loop_omega(self, omega: float) -> None:
        """Dynamically update LoopCD-Hidden extrapolation weight ``omega`` in ``[-1.0, 1.0]``."""
        om = float(omega)
        if not math.isfinite(om) or om < -1.0 or om > 1.0:
            raise ValueError(f"loop omega must be finite and in [-1.0, 1.0], got {omega!r}")
        with self._lock:
            self._need_open()
            if "yskn_q4_set_loop_omega" not in self._f:
                raise Qwen4Error("loaded yskn_qwen4 library does not export yskn_q4_set_loop_omega")
            rc = int(self._f["yskn_q4_set_loop_omega"](self._handle, C.c_float(om)))
            self._check(rc, "yskn_q4_set_loop_omega")
            self._reset_locked()
            self._invalidate_conv_cache_locked()

    @property
    def vision_path(self) -> Optional[str]:
        return self._vision_path

    @property
    def vision_file(self) -> Any:
        vf = getattr(self, "_vision_file", None)
        return vf if vf is not None else self._vision_path

    @vision_file.setter
    def vision_file(self, value: Any) -> None:
        self._vision_file = value

    @property
    def vision_loaded(self) -> bool:
        with self._lock:
            if not self._handle or "yskn_q4_vision_loaded" not in self._f:
                return False
            return bool(int(self._f["yskn_q4_vision_loaded"](self._handle)))

    @property
    def has_vision(self) -> bool:
        return self.vision_loaded

    @property
    def vision_vram_bytes(self) -> int:
        with self._lock:
            if not self._handle or "yskn_q4_vision_vram_bytes" not in self._f:
                return 0
            return int(self._f["yskn_q4_vision_vram_bytes"](self._handle))

    def load_vision(self, vision_yskn_path: str | os.PathLike[str]) -> None:
        """Load the Qwen4 Vision Tower YQV4 sidecar on demand into GPU VRAM."""
        path_str = os.fspath(vision_yskn_path)
        if not path_str:
            raise ValueError("load_vision requires a non-empty YQV4 sidecar path")
        with self._lock:
            self._need_open()
            if "yskn_q4_load_vision" not in self._f:
                raise Qwen4Error("loaded yskn_qwen4 library does not export Vision Tower APIs (yskn_q4_load_vision)")
            raw_path = str(path_str).encode("utf-8")
            rc = int(self._f["yskn_q4_load_vision"](self._handle, raw_path))
            self._check(rc, "yskn_q4_load_vision")
            self._vision_path = str(path_str)

    def unload_vision(self) -> None:
        """Release all Vision Tower GPU VRAM immediately."""
        with self._lock:
            self._need_open()
            if "yskn_q4_unload_vision" not in self._f:
                return
            rc = int(self._f["yskn_q4_unload_vision"](self._handle))
            self._check(rc, "yskn_q4_unload_vision")
            self._vision_path = None

    def encode_image_patches(
        self,
        patches_f32: np.ndarray,
        grid_t: int,
        grid_h: int,
        grid_w: int,
    ) -> np.ndarray:
        """Encode pre-patchified float32 patches ``[S, 1536]`` -> host BF16 ``[S//4, 2048]`` (``uint16``)."""
        gt, gh, gw = int(grid_t), int(grid_h), int(grid_w)
        if gt <= 0 or gh <= 0 or gw <= 0 or (gh % VISION_SPATIAL_MERGE) != 0 or (gw % VISION_SPATIAL_MERGE) != 0:
            raise ValueError(f"invalid vision grid_thw=({gt}, {gh}, {gw}): grid_h and grid_w must be positive even ints")
        n_patches = gt * gh * gw
        expected_toks = n_patches // (VISION_SPATIAL_MERGE * VISION_SPATIAL_MERGE)
        arr = np.ascontiguousarray(np.asarray(patches_f32, dtype=np.float32))
        if arr.size != n_patches * VISION_PATCH_DIM:
            raise ValueError(
                f"patches_f32 size {arr.size} does not match grid ({gt},{gh},{gw}) * {VISION_PATCH_DIM}"
            )
        out = np.empty((expected_toks, VISION_OUT_DIM), dtype=np.uint16)
        n_toks = C.c_int32(0)
        with self._lock:
            self._need_open()
            if "yskn_q4_encode_image_patches" not in self._f:
                raise Qwen4Error("loaded yskn_qwen4 library does not export yskn_q4_encode_image_patches")
            rc = int(
                self._f["yskn_q4_encode_image_patches"](
                    self._handle,
                    _f32_ptr(arr),
                    gt,
                    gh,
                    gw,
                    _u16_ptr(out),
                    expected_toks,
                    C.byref(n_toks),
                )
            )
            self._check(rc, "yskn_q4_encode_image_patches")
            got = int(n_toks.value) if n_toks.value > 0 else expected_toks
            return out[:got]

    def encode_rgb_u8(self, rgb_u8: np.ndarray, *, auto_resize: bool = False) -> np.ndarray:
        """Encode raw ``uint8`` RGB image ``[H, W, 3]`` or frames ``[n_frames, H, W, 3]`` -> BF16 ``[n_toks, 2048]``.

        When ``auto_resize=True``, images whose dimensions are not multiples of 32 are resized via
        :func:`yasakani.qwen4_runner.qwen4_smart_resize` (using Pillow) before encoding.
        """
        arr = np.ascontiguousarray(np.asarray(rgb_u8, dtype=np.uint8))
        if arr.ndim == 3:
            arr = arr[None, ...]
        if arr.ndim != 4 or arr.shape[3] != 3:
            raise ValueError(f"encode_rgb_u8 expects [H, W, 3] or [n_frames, H, W, 3] uint8, got {arr.shape}")
        n_frames, h_px, w_px, _ = (int(x) for x in arr.shape)
        if n_frames <= 0 or h_px <= 0 or w_px <= 0:
            raise ValueError(
                f"encode_rgb_u8 requires positive n_frames and H, W multiples of {VISION_STRIDE_PX}, "
                f"got ({n_frames}, {h_px}, {w_px})"
            )
        if (h_px % VISION_STRIDE_PX) != 0 or (w_px % VISION_STRIDE_PX) != 0:
            if not auto_resize:
                raise ValueError(
                    f"encode_rgb_u8 requires positive n_frames and H, W multiples of {VISION_STRIDE_PX}, "
                    f"got ({n_frames}, {h_px}, {w_px}) (pass auto_resize=True or preprocess with qwen4_smart_resize)"
                )
            from PIL import Image
            from .qwen4_runner import qwen4_smart_resize

            nh, nw = qwen4_smart_resize(h_px, w_px)
            resampling = getattr(getattr(Image, "Resampling", Image), "BICUBIC", Image.BICUBIC)
            resized = [
                np.asarray(Image.fromarray(arr[i], mode="RGB").resize((nw, nh), resampling), dtype=np.uint8)
                for i in range(n_frames)
            ]
            arr = np.ascontiguousarray(np.stack(resized, axis=0))
            h_px, w_px = nh, nw
        grid_t = (n_frames + 1) // 2
        grid_h = h_px // VISION_PATCH_SIZE
        grid_w = w_px // VISION_PATCH_SIZE
        expected_toks = (grid_t * grid_h * grid_w) // (VISION_SPATIAL_MERGE * VISION_SPATIAL_MERGE)
        out = np.empty((expected_toks, VISION_OUT_DIM), dtype=np.uint16)
        n_toks = C.c_int32(0)
        with self._lock:
            self._need_open()
            if "yskn_q4_encode_rgb_u8" not in self._f:
                raise Qwen4Error("loaded yskn_qwen4 library does not export yskn_q4_encode_rgb_u8")
            rc = int(
                self._f["yskn_q4_encode_rgb_u8"](
                    self._handle,
                    _u8_ptr(arr),
                    n_frames,
                    h_px,
                    w_px,
                    _u16_ptr(out),
                    expected_toks,
                    C.byref(n_toks),
                )
            )
            self._check(rc, "yskn_q4_encode_rgb_u8")
            got = int(n_toks.value) if n_toks.value > 0 else expected_toks
            return out[:got]

    def prefill_multimodal(
        self,
        ids: Sequence[int] | np.ndarray,
        vis_embeds_bf16: Optional[np.ndarray],
        image_grids_thw: Sequence[Tuple[int, int, int]] = (),
        video_grids_thw: Sequence[Tuple[int, int, int]] = (),
    ) -> int:
        """Prefill interleaved text + vision embeddings using exact Qwen4 3D Interleaved MRoPE."""
        img_list = [tuple(int(v) for v in g) for g in image_grids_thw]
        vid_list = [tuple(int(v) for v in g) for g in video_grids_thw]
        if vis_embeds_bf16 is None and not img_list and not vid_list:
            return self.prefill(ids)

        id_arr = np.ascontiguousarray(np.asarray(ids, dtype=np.int32).ravel())
        if id_arr.size == 0:
            raise ValueError("prefill_multimodal requires at least one token ID")

        if vis_embeds_bf16 is not None:
            vis_arr = np.ascontiguousarray(np.asarray(vis_embeds_bf16, dtype=np.uint16))
            if vis_arr.ndim == 1:
                if vis_arr.size % VISION_OUT_DIM != 0:
                    raise ValueError(f"vis_embeds_bf16 size {vis_arr.size} is not divisible by {VISION_OUT_DIM}")
                vis_arr = vis_arr.reshape(-1, VISION_OUT_DIM)
            elif vis_arr.ndim != 2 or vis_arr.shape[1] != VISION_OUT_DIM:
                raise ValueError(f"vis_embeds_bf16 must have shape [n_vis_toks, {VISION_OUT_DIM}], got {vis_arr.shape}")
            n_vis_toks = int(vis_arr.shape[0])
            vis_ptr = _u16_ptr(vis_arr) if n_vis_toks > 0 else C.POINTER(C.c_uint16)()
        else:
            n_vis_toks = 0
            vis_ptr = C.POINTER(C.c_uint16)()

        if img_list:
            img_arr = np.ascontiguousarray(np.asarray(img_list, dtype=np.int32).reshape(-1, 3))
            img_ptr = _i32_ptr(img_arr)
        else:
            img_arr = None
            img_ptr = C.POINTER(C.c_int32)()

        if vid_list:
            vid_arr = np.ascontiguousarray(np.asarray(vid_list, dtype=np.int32).reshape(-1, 3))
            vid_ptr = _i32_ptr(vid_arr)
        else:
            vid_arr = None
            vid_ptr = C.POINTER(C.c_int32)()

        with self._lock:
            self._need_open()
            if "yskn_q4_prefill_multimodal" not in self._f:
                raise Qwen4Error("loaded yskn_qwen4 library does not export yskn_q4_prefill_multimodal")
            if len(self._fed_ids) + int(id_arr.size) > self.max_ctx:
                raise Qwen4Error(
                    f"prefill_multimodal overflow: pos={len(self._fed_ids)} + {id_arr.size} > max_ctx={self.max_ctx}"
                )
            nxt = C.c_int32(0)
            try:
                rc = int(
                    self._f["yskn_q4_prefill_multimodal"](
                        self._handle,
                        _i32_ptr(id_arr),
                        int(id_arr.size),
                        vis_ptr,
                        n_vis_toks,
                        img_ptr,
                        len(img_list),
                        vid_ptr,
                        len(vid_list),
                        C.byref(nxt),
                    )
                )
                self._check(rc, "yskn_q4_prefill_multimodal")
            except Exception as error:
                self._reset_after_error(error)
                raise
            self._fed_ids.extend(int(x) for x in id_arr.tolist())
            self._fed_mm_sig = ("mm_direct", len(self._fed_ids), tuple(img_list), tuple(vid_list))
            self._last_pred = int(nxt.value)
            self._had_cancel = False
            return self._last_pred

    @property
    def fed_ids(self) -> Tuple[int, ...]:
        return tuple(self._fed_ids)

    def position(self) -> int:
        with self._lock:
            self._need_open()
            if "yskn_q4_position" in self._f:
                return int(self._f["yskn_q4_position"](self._handle))
            return len(self._fed_ids)

    def _reset_locked(self) -> None:
        self._fed_ids.clear()
        self._fed_mm_sig = None
        self._last_pred = None
        try:
            self._check(int(self._f["yskn_q4_reset"](self._handle)), "yskn_q4_reset")
        except Exception as error:
            self._reset_error = str(error)
            raise
        self._reset_error = None
        self._cancelled = False
        self._had_cancel = False
        self._doubtful = False

    def reset(self) -> None:
        with self._lock:
            self._need_open(for_reset=True)
            self._reset_locked()

    def cancel(self) -> None:
        self._cancelled = True
        self._had_cancel = True
        h = self._handle
        if h and "yskn_q4_cancel" in self._f:
            self._f["yskn_q4_cancel"](h)

    def clear_cancel(self) -> None:
        self._cancelled = False

    def set_sampling(
        self,
        *,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        min_p: float = 0.0,
        seed: int = 0,
    ) -> None:
        with self._lock:
            self._need_open()
            if "yskn_q4_set_sampling" in self._f:
                rc = int(
                    self._f["yskn_q4_set_sampling"](
                        self._handle,
                        C.c_float(float(temperature)),
                        C.c_float(float(top_p)),
                        C.c_int32(int(top_k)),
                        C.c_float(float(min_p)),
                        C.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
                    )
                )
                if rc not in (STATUS_OK, STATUS_ERR_UNSUPPORTED):
                    self._check(rc, "yskn_q4_set_sampling")

    def steer_count(self) -> int:
        with self._lock:
            if not self._handle or "yskn_q4_steer_count" not in self._f:
                return 0
            cnt = max(0, int(self._f["yskn_q4_steer_count"](self._handle)))
            self._cached_steer_count = cnt
            return cnt

    def steer_stats(self) -> Tuple[int, int]:
        with self._lock:
            if not self._handle or "yskn_q4_steer_stats" not in self._f:
                return (0, 0)
            fired = U64(0)
            total = U64(0)
            rc = int(self._f["yskn_q4_steer_stats"](self._handle, C.byref(fired), C.byref(total)))
            self._check(rc, "yskn_q4_steer_stats")
            stats = (int(fired.value), int(total.value))
            self._cached_cast_stats = stats
            return stats

    def steer_stats_snapshot(self) -> Tuple[int, int, int]:
        """Return ``(steer_count, cast_fired, cast_total)`` without blocking on active inference."""
        if not self._lock.acquire(blocking=False):
            return (self._cached_steer_count, self._cached_cast_stats[0], self._cached_cast_stats[1])
        try:
            cnt = self.steer_count()
            fired, total = self.steer_stats() if cnt > 0 else self._cached_cast_stats
            return (cnt, fired, total)
        finally:
            self._lock.release()

    def steer_reset_stats(self) -> None:
        with self._lock:
            if not self._handle or "yskn_q4_steer_reset_stats" not in self._f:
                return
            rc = int(self._f["yskn_q4_steer_reset_stats"](self._handle))
            self._check(rc, "yskn_q4_steer_reset_stats")
            self._cached_cast_stats = (0, 0)

    def clear_steer(self) -> None:
        with self._lock:
            self._need_open()
            if not self.supports_steer:
                raise Qwen4Error("loaded yskn_qwen4 library does not export steering APIs (yskn_q4_clear_steer)")
            rc = int(self._f["yskn_q4_clear_steer"](self._handle))
            self._check(rc, "yskn_q4_clear_steer")
            self._cached_steer_count = 0
            self._cached_cast_stats = (0, 0)
            self._reset_locked()
            self._invalidate_conv_cache_locked()

    def add_steer(self, spec: str) -> int:
        if not spec:
            raise ValueError("add_steer requires a non-empty steering spec")
        with self._lock:
            self._need_open()
            if not self.supports_steer:
                raise Qwen4Error("loaded yskn_qwen4 library does not export steering APIs (yskn_q4_add_steer)")
            rc = int(self._f["yskn_q4_add_steer"](self._handle, str(spec).encode("utf-8")))
            self._check(rc, "yskn_q4_add_steer")
            self._reset_locked()
            self._invalidate_conv_cache_locked()
            cnt = max(0, int(self._f["yskn_q4_steer_count"](self._handle)))
            self._cached_steer_count = cnt
            return cnt

    def set_steer(self, specs: Sequence[str]) -> int:
        with self._lock:
            self._need_open()
            if not specs:
                if self.supports_steer and self.steer_count() > 0:
                    self.clear_steer()
                self._cached_steer_count = 0
                return 0
            if not self.supports_steer:
                raise Qwen4Error("loaded yskn_qwen4 library does not export steering APIs (yskn_q4_add_steer)")
            self.clear_steer()
            try:
                for spec in specs:
                    self.add_steer(spec)
            except Exception:
                self.clear_steer()
                raise
            cnt = max(0, int(self._f["yskn_q4_steer_count"](self._handle)))
            self._cached_steer_count = cnt
            return cnt

    @property
    def supports_clef(self) -> bool:
        return "yskn_q4_clef_features" in self._f

    def clef_features(self, ids: Sequence[int], option_ids: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
        """Run an independent decision prefill; never reuse its state for chat."""
        tokens = np.ascontiguousarray(ids, dtype=np.int32)
        options = np.ascontiguousarray(option_ids, dtype=np.int32)
        if tokens.ndim != 1 or options.ndim != 1 or not 0 < options.size <= tokens.size <= self.max_ctx:
            raise ValueError("invalid Clef token counts")
        with self._lock:
            self._need_open()
            if not self.supports_clef:
                raise Qwen4Error("engine lacks yskn_q4_clef_features")
            hidden = np.empty((tokens.size, 2048), dtype=np.float32)
            lexical = np.empty((options.size, 2048), dtype=np.float32)
            self._reset_locked()
            try:
                rc = self._f["yskn_q4_clef_features"](
                    self._handle, _i32_ptr(tokens), tokens.size, _i32_ptr(options), options.size,
                    _f32_ptr(hidden), _f32_ptr(lexical),
                )
                self._check(int(rc), "yskn_q4_clef_features")
            finally:
                self._reset_locked()
            return hidden, lexical

    def prefill(self, ids: Sequence[int] | np.ndarray) -> int:
        """Feed ``ids`` into the engine starting from the current position; return greedy next token."""
        arr = np.ascontiguousarray(np.asarray(ids, dtype=np.int32).ravel())
        if arr.size == 0:
            raise ValueError("prefill requires at least one token ID")
        with self._lock:
            self._need_open()
            if len(self._fed_ids) + int(arr.size) > self.max_ctx:
                raise Qwen4Error(
                    f"prefill overflow: pos={len(self._fed_ids)} + {arr.size} > max_ctx={self.max_ctx}"
                )
            nxt = C.c_int32(0)
            try:
                rc = int(self._f["yskn_q4_prefill"](self._handle, _i32_ptr(arr), int(arr.size), C.byref(nxt)))
                self._check(rc, "yskn_q4_prefill")
            except Exception as error:
                self._reset_after_error(error)
                raise
            self._fed_ids.extend(int(x) for x in arr.tolist())
            self._last_pred = int(nxt.value)
            self._had_cancel = False
            return self._last_pred

    def step(self, tok_id: int, *, use_graph: Optional[bool] = None) -> int:
        """Feed a single token ``tok_id`` and return the next greedy token."""
        ug = self.use_graph if use_graph is None else bool(use_graph)
        with self._lock:
            self._need_open()
            if len(self._fed_ids) >= self.max_ctx:
                raise Qwen4Error(f"context full at max_ctx={self.max_ctx}")
            nxt = C.c_int32(0)
            rc = int(self._f["yskn_q4_step"](self._handle, int(tok_id), 1 if ug else 0, C.byref(nxt)))
            self._check(rc, "yskn_q4_step", recover=True)
            self._fed_ids.append(int(tok_id))
            self._last_pred = int(nxt.value)
            return self._last_pred

    def step_draft(
        self,
        frontier_tok: int,
        *,
        max_draft: int = 8,
        stop_ids: Sequence[int] = (),
    ) -> Tuple[List[int], int, int, bool]:
        """Run one speculative round from ``frontier_tok`` -> ``(emitted_tokens, n_drafted, n_accepted, stopped)``.

        Invariant matching ``qwen4_capi.h``: ``frontier_tok`` and all accepted drafts
        except the final returned token are committed into the engine state (the final
        emitted token becomes the next round's frontier, or terminates if stopped).
        """
        max_out = max(2, int(max_draft) + 1)
        out_arr = np.zeros(max_out, dtype=np.int32)
        stop_arr = np.ascontiguousarray(np.asarray(list(stop_ids), dtype=np.int32).ravel())
        stop_ptr = _i32_ptr(stop_arr) if stop_arr.size > 0 else C.POINTER(C.c_int32)()
        info = Qwen4DraftOut()
        with self._lock:
            self._need_open()
            rc = int(
                self._f["yskn_q4_step_draft"](
                    self._handle,
                    int(frontier_tok),
                    int(max_draft),
                    stop_ptr,
                    int(stop_arr.size),
                    _i32_ptr(out_arr),
                    int(max_out),
                    C.byref(info),
                )
            )
            # The ABI's cancellation result comes from the check before speculative decode.
            self._check(rc, "yskn_q4_step_draft", recover=rc != STATUS_ERR_CANCELLED)
            n_tok = int(info.n_tokens)
            emitted = [int(out_arr[i]) for i in range(max(0, min(n_tok, max_out)))]
            # Engine committed frontier_tok plus any accepted drafts preceding the final emitted token.
            # When n_tokens == 0, nothing was committed; do NOT advance _fed_ids.
            if emitted:
                self._fed_ids.append(int(frontier_tok))
                if len(emitted) > 1:
                    self._fed_ids.extend(emitted[:-1])
                self._last_pred = emitted[-1]
            else:
                self._last_pred = None
            return emitted, int(info.n_drafted), int(info.n_accepted), bool(info.stopped)

    # ---- saved conversations (the conversation cache, --conv-cache-mib) -------------------------------------------------
    @property
    def supports_state(self) -> bool:
        return self.lib.supports_state

    @property
    def state_version(self) -> int:
        return self.lib.state_version

    @property
    def conv_cache(self) -> Any:
        return getattr(self, "_conv_cache", None)

    def attach_conv_cache(self, cache: Any) -> bool:
        """Use ``cache`` (a :class:`~yasakani.conv_cache.ConvCache`) in :meth:`read_prompt`.  False (and no cache)
        when the library cannot save the state."""
        with self._lock:
            if not self.supports_state:
                self._conv_cache = None
                return False
            self._conv_cache = cache
            return True

    def host_buffer(self, nbytes: int) -> Qwen4HostBuffer:
        """Host memory (pinned when the library has it) of ``nbytes`` for :meth:`save_state`."""
        return Qwen4HostBuffer(self.lib, int(nbytes))

    def state_bytes(self) -> int:
        """Bytes :meth:`save_state` writes for the conversation held now (they follow its position, not the context)."""
        n = C.c_uint64(0)
        with self._lock:
            self._need_open()
            self._check(int(self._f["yskn_q4_state_bytes"](self._handle, C.byref(n))), "yskn_q4_state_bytes")
        return int(n.value)

    def save_state(self, buf: Qwen4HostBuffer) -> int:
        """Copy the conversation held now into ``buf``; the engine keeps it.  Returns the bytes written."""
        n = C.c_uint64(0)
        with self._lock:
            self._need_open()
            if self._fed_mm_sig is not None:
                raise Qwen4Error("a conversation with images or video is not saved")
            self._check(int(self._f["yskn_q4_state_save"](self._handle, buf.ptr, C.c_uint64(buf.cap), C.byref(n))),
                        "yskn_q4_state_save")
        return int(n.value)

    def restore_state(self, buf: Qwen4HostBuffer, n: int, tokens: Sequence[int], last_pred: Optional[int]) -> None:
        """Put back a conversation saved by :meth:`save_state` (``n`` bytes of ``buf``; ``tokens``: its tokens), as if it had
        never left.  A blob the engine refuses (another load, damaged, other settings) leaves the conversation held now as it
        was. After a partial restore failure the wrapper attempts a reset. Both failures raise :class:`Qwen4Error`."""
        with self._lock:
            self._need_open()
            rc = int(self._f["yskn_q4_state_restore"](self._handle, buf.ptr, C.c_uint64(int(n))))
            self._check(rc, "yskn_q4_state_restore", recover=rc not in (STATUS_ERR_FORMAT, STATUS_ERR_INVALID_ARG))
            self._fed_ids = [int(t) for t in tokens]
            self._fed_mm_sig = None
            self._last_pred = None if last_pred is None else int(last_pred)
            self._had_cancel = False
            self._doubtful = False

    def _read_prompt_cached(self, ids: List[int]) -> Optional[Tuple[int, int]]:
        """Case 4 of :meth:`read_prompt` with the conversation cache: save the conversation held now, then continue a saved
        one that is a prefix of ``ids``.  None when no saved one serves (the caller reads the prompt from scratch)."""
        cache = self.conv_cache
        held = self._fed_ids if self._fed_mm_sig is None else None
        cand = cache.switch(self, held, self._last_pred, ids)
        # A cache miss after a failed restore is usable only if the engine recovered.
        self._need_open()
        if cand is None:
            return None
        k = len(cand.tokens)
        if k == len(ids):
            if self._last_pred is None or (self._suppress_set and int(self._last_pred) in self._suppress_set):
                lg = self.get_logits(copy=False)
                self._last_pred = int(np.argmax(lg))
            cache.stats["exact_hits"] += 1
            return int(self._last_pred), k
        return self.prefill(ids[k:]), k

    def keep_after_disconnect(self) -> bool:
        """After a request whose client went away: True when the conversation held now can stay in the engine for the next
        request (which then continues it, rolls it back or saves it like any other), False when the caller must reset.

        It stays only when it is text, no native call failed since the last reset or restore (``_doubtful``), the native
        position equals the tokens read (``_fed_ids``) and ``yskn_q4_truncate`` to the current position succeeds: that call
        clears the native cancel flag without changing the state, and the position is read again after it.  Every native call
        that changes the state either completes (and ``_fed_ids`` follows it) or fails (``_doubtful``, and usually
        ``_reset_after_error``); a cut during a prefill has already reset the engine.  The prediction of the cut request is
        dropped (``_last_pred``) and ``_had_cancel`` stays set, so the next request reads its prompt instead of taking the
        exact-match shortcut, and a cache save of this conversation does not carry that prediction.  The caller must make sure
        nothing can cancel the engine for the cut request any more (the server stops its watchdog first)."""
        with self._lock:
            if not getattr(self, "_handle", None) or self._fed_mm_sig is not None or not self._fed_ids or self._doubtful:
                return False
            if "yskn_q4_position" not in self._f or "yskn_q4_truncate" not in self._f:
                return False
            n = len(self._fed_ids)
            if int(self._f["yskn_q4_position"](self._handle)) != n:
                return False
            if int(self._f["yskn_q4_truncate"](self._handle, int(n))) != STATUS_OK:
                return False
            if int(self._f["yskn_q4_position"](self._handle)) != n:
                return False
            self._cancelled = False
            self._had_cancel = True
            self._last_pred = None
            return True

    def truncate(self, pos: int) -> bool:
        """Roll engine KV/GDN state back to ``pos`` tokens when supported by ``yskn_q4_truncate``.

        Returns True when the prefix up to ``pos`` was preserved. An unavailable export or checkpoint
        leaves the live prefix intact and returns False. Other native failures raise
        :class:`Qwen4Error` after a reset attempt.
        """
        target = max(0, int(pos))
        with self._lock:
            self._need_open()
            if target >= len(self._fed_ids):
                return True
            if target == 0:
                self.reset()
                return True
            if "yskn_q4_truncate" not in self._f:
                return False
            rc = int(self._f["yskn_q4_truncate"](self._handle, target))
            if rc == STATUS_ERR_UNSUPPORTED:
                return False
            self._check(rc, "yskn_q4_truncate", recover=True)
            del self._fed_ids[target:]
            self._last_pred = None
            return True

    def get_logits(self, *, copy: bool = True) -> np.ndarray:
        """Retrieve FP32 logits ``[vocab_size]`` for the most recent prefill/step."""
        with self._lock:
            self._need_open()
            rc = int(self._f["yskn_q4_get_logits"](self._handle, _f32_ptr(self._logits_buf), int(self.vocab_size)))
            self._check(rc, "yskn_q4_get_logits")
            if self._suppress_arr is not None:
                self._logits_buf[self._suppress_arr] = -np.inf
            return self._logits_buf.copy() if copy else self._logits_buf

    def read_prompt(self, prompt_ids: Sequence[int] | np.ndarray) -> Tuple[int, int]:
        """Load ``prompt_ids`` into the engine, reusing live prefix state whenever possible.

        Returns ``(first_next_tok, cached_tokens)``.
        """
        ids = [int(x) for x in np.asarray(prompt_ids, dtype=np.int32).ravel().tolist()]
        if not ids:
            raise ValueError("read_prompt requires at least one token ID")
        with self._lock:
            self._need_open()
            if self._fed_mm_sig is not None:
                # Never alias a pure-text prompt onto a live multimodal state with non-zero MRoPE delta / injected embeds.
                # With the conversation cache, a saved text conversation that is a prefix of the prompt (the one held before
                # the image came, see read_prompt_multimodal) is restored instead: restore_state puts back a text state
                # (rope delta 0, its own checkpoints and drafter position), and only the rest of the prompt is read.
                self.reset()
                if self.conv_cache is not None:
                    got = self._read_prompt_cached(ids)
                    if got is not None:
                        return got
                nxt = self.prefill(ids)
                return nxt, 0
            fed = self._fed_ids
            lcp = 0
            lim = min(len(fed), len(ids))
            while lcp < lim and fed[lcp] == ids[lcp]:
                lcp += 1

            # Case 1: Exact match with live state — reuse cached prediction directly (0 prefill work!),
            # UNLESS cancel() was called since the last reset/prefill (which leaves C++ cancel_flag_ armed).
            if not self._had_cancel and lcp == len(fed) == len(ids) and self._last_pred is not None:
                return int(self._last_pred), len(ids)

            # Case 2: Prompt strictly extends live state — prefill only the suffix!
            if lcp == len(fed) and len(ids) > len(fed) and lcp > 0:
                nxt = self.prefill(ids[lcp:])
                return nxt, lcp

            target_pos = (lcp if lcp < len(ids) else lcp - 1) if lcp > 0 else 0
            cache = self.conv_cache
            cache_saved_current = False
            if cache is not None:
                cand = cache.find(ids)
                if cand is not None and len(cand.tokens) > target_pos:
                    got = self._read_prompt_cached(ids)
                    if got is not None:
                        return got
                    # A failed restore may have reset the live context.
                    target_pos = min(target_pos, len(self._fed_ids))
                    cache_saved_current = True
                elif fed and (len(fed) - target_pos) >= cache.min_tokens:
                    # Save the outgoing conversation BEFORE `yskn_q4_truncate` overwrites its suffix!
                    cache.save(self, fed, self._last_pred, protect=cand)
                    cache_saved_current = True

            # Case 3: Shorter common prefix — try optional native snapshot rollback (`yskn_q4_truncate`)
            if target_pos > 0 and self.truncate(target_pos):
                nxt = self.prefill(ids[target_pos:])
                return nxt, target_pos

            # Case 4: Full reset + fresh prefill (with the conversation cache: save the conversation held now and continue a
            # saved one when there is one for this prompt)
            if cache is not None and not cache_saved_current:
                got = self._read_prompt_cached(ids)
                if got is not None:
                    return got
            self.reset()
            nxt = self.prefill(ids)
            return nxt, 0

    def read_prompt_multimodal(
        self,
        prompt_ids: Sequence[int] | np.ndarray,
        vis_embeds_bf16: Optional[np.ndarray],
        image_grids_thw: Sequence[Tuple[int, int, int]] = (),
        video_grids_thw: Sequence[Tuple[int, int, int]] = (),
        *,
        mm_sig: Optional[Tuple[Any, ...]] = None,
    ) -> Tuple[int, int]:
        """Load a multimodal prompt into the engine, reusing live KV/GDN prefix when images match."""
        ids = [int(x) for x in np.asarray(prompt_ids, dtype=np.int32).ravel().tolist()]
        if not ids:
            raise ValueError("read_prompt_multimodal requires at least one token ID")
        if vis_embeds_bf16 is None and not image_grids_thw and not video_grids_thw:
            return self.read_prompt(ids)
        with self._lock:
            self._need_open()
            if mm_sig is not None and self._fed_mm_sig == mm_sig:
                fed = self._fed_ids
                lcp = 0
                lim = min(len(fed), len(ids))
                while lcp < lim and fed[lcp] == ids[lcp]:
                    lcp += 1
                if not self._had_cancel and lcp == len(fed) == len(ids) and self._last_pred is not None:
                    return int(self._last_pred), len(ids)
                if (
                    lcp == len(fed)
                    and len(ids) > len(fed)
                    and lcp > 0
                    and all(t not in (VISION_IMAGE_PAD_ID, VISION_VIDEO_PAD_ID) for t in ids[lcp:])
                ):
                    nxt = self.prefill(ids[lcp:])
                    return nxt, lcp
            cache = self.conv_cache
            if cache is not None and self._fed_mm_sig is None and self._fed_ids and not self._doubtful:
                # The text conversation held now is about to be dropped for a prompt with images: save it (as read_prompt does
                # for a conversation that loses the engine), so that the next text turn of it continues from here.  A failed
                # save only costs that turn a full read.
                try:
                    cache.save(self, self._fed_ids, None if self._had_cancel else self._last_pred)
                except Exception:                  # noqa: BLE001
                    pass
            self.reset()
            nxt = self.prefill_multimodal(
                ids,
                vis_embeds_bf16,
                image_grids_thw=image_grids_thw,
                video_grids_thw=video_grids_thw,
            )
            self._fed_mm_sig = mm_sig if mm_sig is not None else ("mm", len(ids), tuple(image_grids_thw), tuple(video_grids_thw))
            return nxt, 0

    def prefill_logits(self, ids: Sequence[int] | np.ndarray, *, reset: bool = True) -> np.ndarray:
        """Prefill ``ids`` and return FP32 logits ``[vocab_size]`` (compatible with YASAKANI constrained runner)."""
        with self._lock:
            if reset:
                self.read_prompt(ids)
            else:
                self.prefill(ids)
            return self.get_logits(copy=True)

    def step_logits(self, tok_id: int, *, use_graph: Optional[bool] = None) -> np.ndarray:
        """Advance 1 token and return FP32 logits ``[vocab_size]``."""
        with self._lock:
            self.step(tok_id, use_graph=use_graph)
            return self.get_logits(copy=True)

    def verify_nll(
        self,
        tokens: Sequence[int] | np.ndarray,
        eval_start: int = 0,
        *,
        return_margins: bool = True,
        reset: bool = False,
    ) -> Dict[str, Any]:
        """Teacher-forcing NLL evaluation over ``tokens`` starting from current KV pos (or pos=0 if ``reset=True``).

        Evaluates transitions ``tokens[p] -> tokens[p + 1]`` for ``p in range(eval_start, len(tokens) - 1)``.
        Automatically falls back to ``prefill_logits`` + sequential ``step_logits`` on legacy 31-export DLLs
        that do not export ``yskn_q4_verify_nll``.
        """
        arr = np.ascontiguousarray(np.asarray(tokens, dtype=np.int32).ravel())
        n_tokens = int(arr.size)
        ev_start = int(eval_start)
        if n_tokens < 2:
            raise ValueError(f"verify_nll requires at least 2 tokens, got {n_tokens}")
        if ev_start < 0 or ev_start >= n_tokens - 1:
            raise ValueError(f"verify_nll eval_start={ev_start} out of range [0, {n_tokens - 2}]")
        if np.any((arr < 0) | (arr >= int(self.vocab_size))):
            raise ValueError(f"verify_nll token ID out of range [0, {self.vocab_size})")
        n_eval = n_tokens - ev_start - 1

        with self._lock:
            self._need_open()
            if reset:
                self._reset_locked()
            if len(self._fed_ids) + (n_tokens - 1) > self.max_ctx:
                raise Qwen4Error(
                    f"verify_nll overflow: pos={len(self._fed_ids)} + {n_tokens - 1} > max_ctx={self.max_ctx}"
                )

            nll_arr = np.empty(n_eval, dtype=np.float32)
            argmax_arr = np.empty(n_eval, dtype=np.int32)
            margin_arr = np.empty(n_eval, dtype=np.float32) if return_margins else None

            if "yskn_q4_verify_nll" in self._f:
                nonfinite = C.c_int32(0)
                margin_ptr = _f32_ptr(margin_arr) if margin_arr is not None else C.POINTER(C.c_float)()
                try:
                    rc = int(
                        self._f["yskn_q4_verify_nll"](
                            self._handle,
                            _i32_ptr(arr),
                            n_tokens,
                            ev_start,
                            _f32_ptr(nll_arr),
                            _i32_ptr(argmax_arr),
                            margin_ptr,
                            C.byref(nonfinite),
                        )
                    )
                    self._check(rc, "yskn_q4_verify_nll")
                except Exception as error:
                    self._reset_after_error(error)
                    raise
                self._fed_ids.extend(int(x) for x in arr[:-1].tolist())
                self._last_pred = int(argmax_arr[-1])
                self._had_cancel = False
                return {
                    "nll": nll_arr,
                    "argmax": argmax_arr,
                    "margin": margin_arr,
                    "nonfinite": int(nonfinite.value),
                    "used_fallback": False,
                }

            # Legacy 31-export DLL fallback via prefill_logits + sequential step_logits.
            total_nf = 0
            try:
                for i in range(n_eval):
                    p = ev_start + i
                    if i == 0:
                        logits = self.prefill_logits(arr[: ev_start + 1], reset=False)
                    else:
                        logits = self.step_logits(int(arr[p]), use_graph=False)
                    target = int(arr[p + 1])
                    fin = np.isfinite(logits)
                    row_nf = int(logits.size - int(np.count_nonzero(fin)))
                    if row_nf > 0:
                        total_nf = min(0x7FFFFFFF, total_nf + row_nf)
                        nll_arr[i] = np.nan
                        if np.any(fin):
                            masked = np.where(fin, logits, -np.inf)
                            argmax_arr[i] = int(np.argmax(masked))
                        else:
                            argmax_arr[i] = 0
                        if margin_arr is not None:
                            margin_arr[i] = np.nan
                        continue
                    z = logits.astype(np.float64, copy=False)
                    top1_id = int(np.argmax(z))
                    top1_val = float(z[top1_id])
                    lse = top1_val + float(np.log(np.sum(np.exp(z - top1_val))))
                    nll_val = lse - float(z[target])
                    if -1e-6 < nll_val < 0.0:
                        nll_val = 0.0
                    nll_arr[i] = np.float32(nll_val)
                    argmax_arr[i] = top1_id
                    if margin_arr is not None:
                        if z.size >= 2:
                            top2 = np.partition(z, -2)[-2:]
                            margin_arr[i] = np.float32(float(top2.max() - top2.min()))
                        else:
                            margin_arr[i] = np.float32(0.0)
            except Exception as error:
                if self._fed_ids:
                    self._reset_after_error(error)
                raise
            return {
                "nll": nll_arr,
                "argmax": argmax_arr,
                "margin": margin_arr,
                "nonfinite": int(total_nf),
                "used_fallback": True,
            }

    def verify_batch_logits(
        self,
        tokens: Sequence[int] | np.ndarray,
        *,
        return_logits: bool = True,
        return_top1_val: bool = True,
        allow_fallback: bool = True,
    ) -> Dict[str, Any]:
        """Evaluate ``1 <= n <= 8`` tokens in a single verify_m8 batch from current KV pos.

        Returns a dict with ``logits`` (``[n, vocab_size]`` or ``None``), ``argmax`` (``[n]``),
        ``top1_val`` (``[n]`` or ``None``), and ``used_fallback`` (``True`` on legacy 31-export DLLs
        when ``allow_fallback=True``).
        """
        arr = np.ascontiguousarray(np.asarray(tokens, dtype=np.int32).ravel())
        n = int(arr.size)
        if n < 1 or n > 8:
            raise ValueError(f"verify_batch_logits requires 1 <= len(tokens) <= 8, got {n}")
        if np.any((arr < 0) | (arr >= int(self.vocab_size))):
            raise ValueError(f"verify_batch_logits token ID out of range [0, {self.vocab_size})")

        with self._lock:
            self._need_open()
            if len(self._fed_ids) + n > self.max_ctx:
                raise Qwen4Error(
                    f"verify_batch_logits overflow: pos={len(self._fed_ids)} + {n} > max_ctx={self.max_ctx}"
                )

            logits_arr = np.empty((n, int(self.vocab_size)), dtype=np.float32) if return_logits else None
            argmax_arr = np.empty(n, dtype=np.int32)
            top1_arr = np.empty(n, dtype=np.float32) if return_top1_val else None

            if "yskn_q4_verify_batch_logits" in self._f:
                logits_ptr = _f32_ptr(logits_arr) if logits_arr is not None else C.POINTER(C.c_float)()
                top1_ptr = _f32_ptr(top1_arr) if top1_arr is not None else C.POINTER(C.c_float)()
                try:
                    rc = int(
                        self._f["yskn_q4_verify_batch_logits"](
                            self._handle,
                            _i32_ptr(arr),
                            n,
                            logits_ptr,
                            _i32_ptr(argmax_arr),
                            top1_ptr,
                        )
                    )
                    self._check(rc, "yskn_q4_verify_batch_logits")
                except Exception as error:
                    self._reset_after_error(error)
                    raise
                self._fed_ids.extend(int(x) for x in arr.tolist())
                self._last_pred = int(argmax_arr[-1])
                self._had_cancel = False
                return {
                    "logits": logits_arr,
                    "argmax": argmax_arr,
                    "top1_val": top1_arr,
                    "used_fallback": False,
                }

            if not allow_fallback:
                raise Qwen4Error("loaded yskn_qwen4 library does not export yskn_q4_verify_batch_logits")

            try:
                for k in range(n):
                    if return_logits or return_top1_val:
                        row = self.step_logits(int(arr[k]), use_graph=False)
                        if logits_arr is not None:
                            logits_arr[k] = row
                        fin = np.isfinite(row)
                        if np.any(fin):
                            masked = np.where(fin, row, -np.inf)
                            best_id = int(np.argmax(masked))
                            best_val = float(row[best_id])
                        else:
                            best_id = 0
                            best_val = float(row[0]) if row.size > 0 else float("nan")
                        argmax_arr[k] = best_id
                        if top1_arr is not None:
                            top1_arr[k] = np.float32(best_val)
                    else:
                        argmax_arr[k] = int(self.step(int(arr[k]), use_graph=False))
            except Exception as error:
                if self._fed_ids:
                    self._reset_after_error(error)
                raise
            return {
                "logits": logits_arr,
                "argmax": argmax_arr,
                "top1_val": top1_arr,
                "used_fallback": True,
            }

    def selfcheck(
        self,
        prompt_ids: Sequence[int] | np.ndarray,
        *,
        n_steps: int = 32,
        max_chks: int = 16,
    ) -> Tuple[List[int], List[Dict[str, Any]]]:
        """Run C ABI parity self-check -> ``(generated_ids, layer_checksums)``."""
        p_arr = np.ascontiguousarray(np.asarray(prompt_ids, dtype=np.int32).ravel())
        if p_arr.size == 0 or n_steps <= 0:
            raise ValueError("selfcheck requires non-empty prompt_ids and n_steps > 0")
        gen_arr = np.zeros(int(n_steps), dtype=np.int32)
        chk_arr = (Qwen4LayerChecksum * int(max_chks))()
        n_chks = C.c_int32(0)
        with self._lock:
            self._need_open()
            try:
                rc = int(
                    self._f["yskn_q4_selfcheck"](
                        self._handle,
                        _i32_ptr(p_arr),
                        int(p_arr.size),
                        int(n_steps),
                        _i32_ptr(gen_arr),
                        chk_arr,
                        int(max_chks),
                        C.byref(n_chks),
                    )
                )
                self._check(rc, "yskn_q4_selfcheck")
            except Exception as error:
                self._reset_after_error(error)
                raise
            self._reset_locked()
            chks = [
                {
                    "layer": int(chk_arr[i].layer),
                    "rms": float(chk_arr[i].rms),
                    "sum": float(chk_arr[i].sum),
                    "head4": [float(chk_arr[i].head4[k]) for k in range(4)],
                }
                for i in range(max(0, min(int(n_chks.value), int(max_chks))))
            ]
            return [int(x) for x in gen_arr.tolist()], chks

    def close(self) -> None:
        lock = getattr(self, "_lock", None)
        if lock is None:
            h = getattr(self, "_handle", None)
            if h:
                self._handle = None
                self._f["yskn_q4_free"](h)
            return
        with lock:
            cache = getattr(self, "_conv_cache", None)
            if cache is not None:
                self._conv_cache = None
                cache.close()
            if getattr(self, "_handle", None):
                h = self._handle
                self._handle = None
                self._f["yskn_q4_free"](h)
                self._fed_ids.clear()
                self._fed_mm_sig = None
                self._last_pred = None
                self._had_cancel = False

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "Qwen4Engine":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
