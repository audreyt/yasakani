# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Command line:  ``python -m yasakani  info | serve | chat | bench | selfcheck | verify | report``  (``yasakani`` when installed with
pip)."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import re
import shutil                                    # noqa: F401  (gpu.smi_path looks nvidia-smi up through it; tests patch cli.shutil.which)
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional, Sequence

from . import __version__, BUILD_NOTE
from . import cli_common
from . import gpu as gpus
from . import loop_adapter
from . import widecheck
from ._native import NativeLib, YasakaniError, find_library, library_loaded, pci_bus_order
from .runtime import ModelPack, RuntimeProfile, hf_inkling2_error, is_qwen4_folder, lib_has_hf_inkling2, lib_has_loop, load_qwen4_suppress_tokens, suppress_fingerprint  # noqa: F401
from .steer import parse_steer_spec, steer_specs_from_args, validate_steer_specs  # noqa: F401
from .selfcheck import FORMAT as SELFCHECK_FORMAT
from .selfcheck import cases as _selfcheck_cases, ids_sha as _ids_sha, run as _selfcheck_run    # noqa: F401  (names of 0.1.3: bench scripts use them)

DEFAULT_PORT = 8765
DEFAULT_MAX_QUEUE = 64                           # serve --parallel N: requests that may wait for a stream
CHECK_FILE = "parallel_check.json"               # results of the start-up check of --parallel (once per library, GPU and driver)


# ---- small helpers ----------------------------------------------------------------------------------------------------------------
def _say(*a) -> None:
    print(*a, file=sys.stderr, flush=True)


def _human(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return ("%d %s" % (n, unit)) if unit == "B" else ("%.1f %s" % (n, unit))
        n /= 1024.0
    return "%.1f GiB" % n


def _use_color() -> bool:
    return sys.stdout.isatty() and not os.environ.get("NO_COLOR") and (os.name != "nt" or bool(os.environ.get("WT_SESSION") or os.environ.get("TERM")))


def _fix_console() -> None:
    """Never fail on a character the console cannot show (older Windows consoles)."""
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass


def _effective_model_dir(args) -> Optional[str]:
    pos = getattr(args, "model_dir_pos", None)
    opt = getattr(args, "model_dir", None)
    if pos and opt:
        if Path(pos).resolve() != Path(opt).resolve():
            raise YasakaniError("model folder given twice with different paths: %s and --model-dir %s" % (pos, opt))
        return opt
    return opt or pos or os.environ.get("YASAKANI_MODEL_DIR")


def _model_dir(args) -> Path:
    d = _effective_model_dir(args)
    if not d:
        raise YasakaniError("give the model folder with --model-dir (or positional MODEL_DIR, or set YASAKANI_MODEL_DIR)")
    return Path(d)


def _fmt_gpu_line(g) -> str:
    mem_t = "%d MiB" % g.total_mib if g.total_mib is not None else "? MiB"
    mem_u = "%d MiB" % g.used_mib if g.used_mib is not None else "? MiB"
    drv = g.driver or "?"
    return "%s, %s, %s, %s" % (g.name, mem_t, mem_u, drv)


def _gpu_lines() -> List[str]:
    exe = gpus.smi_path()                       # nvidia-smi, or the one YASAKANI_NVIDIA_SMI names
    if exe:
        try:
            r = subprocess.run([exe, "--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=15)
            lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
            if lines:
                return lines
        except (OSError, subprocess.SubprocessError) as ex:
            found = gpus.query() or []
            if found:
                return [_fmt_gpu_line(g) for g in found]
            return ["nvidia-smi failed: " + type(ex).__name__]
    found = gpus.query() or []
    if found:
        return [_fmt_gpu_line(g) for g in found]
    if not exe:
        return ["nvidia-smi not found (is the NVIDIA, AMD ROCm, or Vulkan driver installed?)"]
    return ["nvidia-smi reported no GPU"]


def _gpu_memory_warning(device: Optional[int] = 0, os_name: Optional[str] = None) -> Optional[str]:
    """After loading: is the GPU's memory (almost) full?  When the model does not fit, Windows keeps part of it in ordinary memory
    and generation becomes several times slower, without any error; on Linux, allocations or CUDA/HIP graph setup may fail.  None when all
    is well or when it cannot be told.  ``device`` is nvidia-smi's row of the GPU (None: not known which)."""
    if device is None:
        return None
    total = used = 0.0
    is_rocm = False
    exe = gpus.smi_path()                       # nvidia-smi, or the one YASAKANI_NVIDIA_SMI names
    if exe:
        try:
            r = subprocess.run([exe, "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=15)
            rows = [[float(x) for x in ln.split(",")] for ln in r.stdout.splitlines() if ln.strip()]
            total, used = rows[0] if len(rows) == 1 else rows[device]
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            return None
    else:
        found = gpus.query() or []
        if not found:
            return None
        g = found[0] if len(found) == 1 else next((x for x in found if x.index == device), None)
        if g is None or g.total_mib is None or g.used_mib is None:
            return None
        total, used = float(g.total_mib), float(g.used_mib)
        is_rocm = bool(getattr(g, "is_rocm", False))
    if total > 0 and used >= 0.95 * total:
        graph_kind = "HIP graph" if is_rocm else "CUDA graph"
        detail = ("When the model does not fit, Windows keeps part of it in ordinary memory and generation becomes several times "
                  "slower, without an error." if (os.name if os_name is None else os_name) == "nt"
                  else "When the model does not fit, allocations or %s setup may fail, or paging may slow generation down." % graph_kind)
        return ("warning: the GPU memory is almost full (%d of %d MiB in use).  %s  Close other programs that use "
                "the GPU, or lower --max-ctx." % (used, total, detail))
    return None


def _visible_gpu(det, device: int, environ=None, cuda_started: Optional[bool] = None) -> int:
    """0.1.6 (issue #20) + 0.6.4 (issue #44): on a PC with several GPUs, make the GPU of ``--device`` the only one the engine sees
    (``CUDA_VISIBLE_DEVICES`` = its UUID, :func:`yasakani.gpu.visible_only`) and say so in one line.  Returns the device number to open
    the engine with: 0 then, else ``device`` unchanged (one GPU, ``CUDA_VISIBLE_DEVICES`` set by the user, GPU not known).  When
    ``YSKN_DEVICES`` / ``YSKN_TP=2`` requests 2-GPU TP across distinct GPUs, keeps both GPUs visible and returns rank 0 from
    ``YSKN_DEVICES`` instead of isolating a single GPU or assuming device 0.  When nvidia-smi gave no UUID for that GPU, nothing is
    changed and the line says that the engine also sees the other GPUs.  CUDA reads the variable once, when it starts, so nothing is
    changed once an engine library has been loaded in this process."""
    env = os.environ if environ is None else environ
    tp_pair = gpus.tp_multi_gpu(env)
    if tp_pair is not None:
        return tp_pair[0]
    g = gpus.visible_only(det, env)
    if g is None:
        k = det.gpu
        if (k is not None and not getattr(k, "is_rocm", False) and not getattr(k, "is_vulkan", False)
                and len(det.gpus) > 1 and det.numbered
                and "CUDA_VISIBLE_DEVICES" not in env and not gpus.has_uuid(k)):
            _say("gpu: GPU %d of nvidia-smi (%s); nvidia-smi gave no UUID for it, so the engine also sees the other GPUs" % (k.index, k.name))
        return device
    if (library_loaded() if cuda_started is None else cuda_started):
        return device
    env["CUDA_VISIBLE_DEVICES"] = g.uuid
    _say("gpu: GPU %d of nvidia-smi (%s); the engine sees only this GPU (CUDA_VISIBLE_DEVICES is set to its UUID)" % (g.index, g.name))
    return 0


def _draft_mode_of(args) -> Optional[str]:
    """Resolve ``--draft auto|on|off`` and ``--no-draft`` cleanly across bench/chat/serve/selfcheck."""
    cli_draft = getattr(args, "draft", None)
    no_draft = bool(getattr(args, "no_draft", False))
    if no_draft:
        if cli_draft in ("auto", "on"):
            raise YasakaniError("cannot combine --no-draft with --draft %s" % cli_draft)
        return "off"
    return cli_draft


def _add_model_dir_args(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("model_dir_pos", nargs="?", metavar="MODEL_DIR",
                    help="folder with the model files (optional positional alternative to --model-dir)")
    sp.add_argument("--model-dir", help="folder with the model files (default: $YASAKANI_MODEL_DIR)")


def _add_engine_args(sp: argparse.ArgumentParser) -> None:
    _add_model_dir_args(sp)
    sp.add_argument("--dll", help="path of yskn.dll (default: $YASAKANI_DLL, or the bin folder next to the package)")
    sp.add_argument("--max-ctx", type=int, default=None,
                    help="context length in tokens: input + thinking + answer (default: the model's 262144; on a GPU with less than "
                         "30,000 MiB, the longest that fits the free GPU memory)")
    sp.add_argument("--device", type=int, default=0, help="the GPU to use, numbered as in `yasakani info` and nvidia-smi (default 0)")
    sp.add_argument("--seed0", type=int, default=1, help="seed of the first request; every request without its own seed uses the next one")
    sp.add_argument("--prefill", choices=gpus.PREFILL_MODES, default=None,
                    help="prompt reading: auto (default; the new, faster reading on a card with 30,000 MiB or more, and on one with "
                         "22,000 MiB or more when --max-ctx leaves 1,800 MiB free beside the context; else as in 0.1.7), "
                         "new (the new reading on any card; under 30,000 MiB with the prompt sizes of 0.1.7) or old (prompt reading and "
                         "passes of 64 tokens as in 0.1.7).  Default: $YASAKANI_PREFILL or auto")
    sp.add_argument("--edit-copy", choices=gpus.EDIT_COPY_MODES, default=None,
                    help="edit copy: on or off.  Default: $YASAKANI_EDIT_COPY or %s" % gpus.EDIT_COPY_DEFAULT)
    _add_wide_args(sp)
    g = sp.add_argument_group("Inkling-2 Mini (model folders of Inkling-2 Mini; other models do not use these)")
    g.add_argument("--fast", choices=("auto", "on", "off"), default=None,
                   help="the fast path of the engine: an 8-bit key/value cache, faster prompt reading and faster kernels; the output "
                        "can differ from off after some tokens.  auto (default): on for RTX 30, 40 and 50 cards (compute "
                        "capability 8.6, 8.9, 12.0; the RTX 50 series also reads prompts on its NVFP4 tensor cores), off for other "
                        "GPUs; on: on any GPU (without the NVFP4 part where there is none); off: the engine as in 0.3.2.  "
                        "Default: $YASAKANI_INK2_FAST or auto (selfcheck: off unless --fast is given, because its reference is of "
                        "the standard path)")
    g.add_argument("--draft", choices=("auto", "on", "off"), default=None,
                   help="the model's drafter proposes a few tokens that the model checks in one pass; the output does not change.  "
                        "auto (default): used only while it makes generation faster; on: always; off: not loaded.  "
                        "Default: $YASAKANI_DRAFT or auto")
    g.add_argument("--no-draft", action="store_true", default=False,
                   help="disable the speculative drafter (equivalent to --draft off)")
    g.add_argument("--dflash-dir", default=None, metavar="DIR",
                   help="folder with an external DFlash2 draft model (config.json + model.safetensors) for HF Inkling-2 Mini "
                        "(default: $YASAKANI_DFLASH_DIR or $YSKN_INK2_DFLASH_DIR)")
    g.add_argument("--draft-depth", type=int, default=None, metavar="N",
                   help="tokens the drafter proposes per pass, 1 to 7 (default: $YASAKANI_DRAFT_DEPTH or the engine's)")
    g.add_argument("--copy", choices=("auto", "off"), default=None,
                   help="copy decoding for edits: ids that repeat the context are proposed and checked in one pass; the output does "
                        "not change.  auto: used when a long match exists and it pays; off.  Default: $YASAKANI_INK2_COPY or off")
    g.add_argument("--copy-min", type=int, default=None, metavar="N",
                   help="shortest match (ids) that copy decoding uses, 4 to 64 (default: $YASAKANI_INK2_COPY_MIN or 8)")
    _add_qwen4_args(sp, host_experts=True)


def _vram_budget_mib_arg(value: str) -> int:
    try:
        return cli_common.parse_vram_budget_mib(value)
    except ValueError as ex:
        raise argparse.ArgumentTypeError(str(ex)) from ex


def _add_qwen4_args(sp: argparse.ArgumentParser, *, host_experts: bool = False) -> None:
    g = sp.add_argument_group("Qwen4-35B-A3B (model folders with architecture qwen4_moe; other models do not use these)")
    if host_experts:
        g.add_argument("--host-expert-layers", default="off", metavar="{auto,off,N}",
                       help="place the last N LNORD expert-code layers in pinned host RAM (0..40); "
                            "auto: cover the planned VRAM deficit, off: disabled (default). "
                            "YSKN_Q4_HOST_EXPERT_LAYERS takes precedence")
        g.add_argument("--expert-cache", default="off", metavar="{auto,off,S}",
                       help="experimental: VRAM cache of host-resident experts for decode (needs --host-expert-layers). "
                            "auto: 2 more layers in host RAM, their VRAM holds the cache (same VRAM); S: slots (16..65536, "
                            "covered by more host layers under --host-expert-layers auto); off (default). "
                            "YSKN_Q4_EXPERT_CACHE_SLOTS takes precedence")
    g.add_argument("--vram-budget-mib", type=_vram_budget_mib_arg, default=None, metavar="M",
                   help="plan Qwen4 with at most M MiB free VRAM (0 disables; 2048..1048576). "
                        "Default: $YASAKANI_VRAM_BUDGET_MIB or 0; the CLI option takes precedence")
    g.add_argument("--ple-mode", choices=("auto", "fp8_pinned", "q4_pinned", "mmap", "vram"), default=None,
                   help="Layer-1 20.5B PLE N-gram table Host RAM / VRAM tier: auto (default: fp8_pinned on >=32 GB RAM, "
                        "q4_pinned on 16-32 GB, else mmap), fp8_pinned (19.07 GiB), q4_pinned (9.83 GiB), mmap, or vram.  "
                        "Default: $YASAKANI_Q4_PLE_MODE or auto")
    g.add_argument("--kv-mode", choices=("rotg4", "bf16"), default=None,
                   help="QSA full-attention KV cache representation: rotg4 (default, 5,760 B/tok with FP8 Indexer) "
                        "or bf16 (21,120 B/tok).  Default: $YASAKANI_Q4_KV_MODE or rotg4")
    g.add_argument("--dflash2", default=None, metavar="PATH",
                   help="path to a Qwen4 DFlash2 speculative drafter weights file (.yq4 / .yskn; default: "
                        "$YASAKANI_Q4_DFLASH2 or files.draft in yasakani.json)")
    g.add_argument("--vision-file", default=None, metavar="PATH",
                   help="path to a Qwen4 Vision Tower YQV4 sidecar (.yskn; default: $YASAKANI_Q4_VISION_FILE "
                        "or files.vision in yasakani.json)")


def _add_suppress_args(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--suppress-tokens", action="append", type=Path, default=None, metavar="PATH",
                    help="JSON file of output tokens to suppress for the whole process, not per request (repeatable; or "
                         "$YASAKANI_SUPPRESS_TOKENS).  Accepts an ID array, 'target_token_ids'/'suppress_tokens'/'token_ids', "
                         "or exact vocab 'tokens'")
    sp.add_argument("--allow-suppress-special", action="store_true",
                    help="allow --suppress-tokens to include special, control (<think>, <tool_call>, <tool_response>) or EOS tokens")


def _add_opencc_args(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--opencc", default=None, metavar="CONFIG",
                    help="streaming OpenCC output filter for prose and reasoning (for example s2tw or s2twp, or a .json path; "
                         "none/off disables; default: $YASAKANI_OPENCC, else none); leaves tool-call payloads verbatim")


def _suppress_paths(args) -> List[Path]:
    given = getattr(args, "suppress_tokens", None)
    if given:
        return [Path(p) for p in given]
    env_val = (os.environ.get("YASAKANI_SUPPRESS_TOKENS") or "").strip()
    if not env_val:
        return []
    return [Path(part) for part in env_val.split(os.pathsep) if part.strip()]


def _add_yarn2_args(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--yarn2", action="store_true",
                    help="experimental: 2x YaRN rotary scaling, planning context up to %d tokens (or --max-ctx up to %d).  "
                         "Outputs differ from the native rotary table at every length; quality beyond 262144 tokens and with the "
                         "5-bit KV cache has not been measured" % (gpus.YARN2_MAX_CTX, gpus.YARN2_MAX_CTX))


def _add_loop_args(sp: argparse.ArgumentParser) -> None:
    g = sp.add_argument_group("LOOPthinking mode (optional Qwen3.8-27B / Qwen4-35B-A3B add-on)")
    g.add_argument("--loop", type=int, default=None, metavar="T",
                   help="repeat the middle 16 core layers T times (1..8) with the optional Looped adapter "
                        "(1 = off, 2 = balanced, 3 = accurate; default: $YASAKANI_LOOP or 1)")
    g.add_argument("--loop-omega", type=float, default=None, metavar="W",
                   help="LoopCD-Hidden extrapolation weight in [-1, 1] applied inside <think>...</think> "
                        "(default: 0.0 for Qwen4, 0.15 for Qwen3.8 T>=3 / 0.0 for T=2, or $YASAKANI_LOOP_OMEGA)")
    g.add_argument("--loop-adapter", default=None, metavar="PATH",
                   help="local path (or folder) to the loop adapter .safetensors "
                        "(offline only: place in <model_dir>/loop_adapter/ or ~/.cache/yasakani/loop_adapters/, "
                        "pass --loop-adapter PATH, or use Quickstart for 1-click download)")
    g.add_argument("--loop-all-tokens", action="store_true",
                   help="apply LoopCD-Hidden on all tokens instead of gating to <think>...</think> only")


def _add_steer_args(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--steer", action="append", default=None, metavar="SPEC",
                    help="directional steering file and optional overrides FILE[:scale=S,attn=A,ffn=F,norm=0|1] "
                         "(repeatable, stacked in order; or $YASAKANI_STEER separated by ';').  Supports steer_v1 "
                         ".safetensors and raw .f32 [num_layers, hidden_size] on Qwen4-35B-A3B")


def _add_wide_args(sp: argparse.ArgumentParser) -> None:
    g = sp.add_argument_group("wide copy passes")
    g.add_argument("--wide", choices=widecheck.MODES, default=None,
                   help="copy passes of up to 64 tokens: auto (default; RTX 30 / 40: only the widths a check on this GPU finds correct "
                        "and faster; RTX 50 on, a width this GPU finds slower left out), on (the same as auto since 0.1.7), off, "
                        "force (every width without the check).  Default: $YASAKANI_WIDE or auto")
    g.add_argument("--wide-recheck", action="store_true", help="check the wide copy passes again even when a kept result fits")


def _add_vision_args(sp: argparse.ArgumentParser) -> None:
    g = sp.add_argument_group("image input (optional)")
    g.add_argument("--vision", choices=("auto", "on", "off"), default=None,
                   help="Inkling-2 Mini: image input with the image tower of the model folder.  auto (default): on when the folder "
                        "has the tower and the engine library reads images, else text only; on: stop with the reason when it "
                        "cannot be on; off: the tower is not loaded (its GPU memory stays free).  Default: $YASAKANI_INK2_VISION "
                        "or auto.  Qwen3.8 folders use --mmproj, --llama-dir and --vision-model instead")
    g.add_argument("--mmproj", default=os.environ.get("YASAKANI_MMPROJ"),
                   help="projector of Qwen3.8-27B (mmproj-Qwen3.8-27B-BF16.gguf); with --llama-dir and --vision-model it turns on image input")
    g.add_argument("--llama-dir", default=os.environ.get("YASAKANI_LLAMA_DIR"),
                   help="folder with the unpacked llama-b10488-bin-win-cpu-x64.zip (llama.cpp b10488, CPU build for Windows); "
                        "on Linux, with the shared libraries of llama.cpp b10488 built from source (see BUILDING.md)")
    g.add_argument("--vision-model", default=os.environ.get("YASAKANI_VISION_MODEL"),
                   help="a Qwen3.8-27B GGUF (tested: Qwen3.8-27B-Q4_K_M.gguf of bartowski/Qwen3.8-27B-GGUF); only its settings and "
                        "vocabulary are read, never its weights")
    g.add_argument("--vision-cache", default=None, help="folder to keep image features in (default: none)")
    # the defaults are those of yasakani/vision.py (DEFAULT_IMAGE_TOKENS, IMAGE_TOKENS_RANGE, REQUEST_IMAGE_TOKENS_FACTOR); the
    # numbers are written out here so that the help needs no import of numpy (tests/test_vision.py compares them)
    g.add_argument("--vision-threads", type=int, default=None,
                   help="CPU threads for encoding an image (default: one per physical CPU core)")
    g.add_argument("--vision-max-image-tokens", type=int, default=1024, metavar="N",
                   help="downsize every image to at most N image tokens, 64 to 4096 (default 1024; the encode time grows with the "
                        "square of N: about 15 s for 1024 on a 16-core CPU for Qwen3.8; Inkling-2 Mini encodes on the GPU, and "
                        "an image within N tokens is not resized)")
    g.add_argument("--vision-max-request-image-tokens", type=int, default=None, metavar="N",
                   help="at most N image tokens in one request, the images of earlier turns included (default: 8 x the per-image limit)")
    g.add_argument("--vision-allow-local-files", metavar="DIR", default=None,
                   help="also accept local file paths in image_url, for files inside DIR only (default: only data:image URIs)")


def _add_ink2_vision_args(sp: argparse.ArgumentParser) -> None:
    """The image options of yasakani chat: Inkling-2 Mini only (a Qwen3.8 chat refuses them; serve has the full set)."""
    g = sp.add_argument_group("image input (Inkling-2 Mini model folders)")
    g.add_argument("--vision", choices=("auto", "on", "off"), default=None,
                   help="image input with the image tower of the model folder.  auto (default): on when the folder has the tower "
                        "and the engine library reads images, else text only; on: stop with the reason when it cannot be on; off: "
                        "the tower is not loaded (its GPU memory stays free).  Default: $YASAKANI_INK2_VISION or auto")
    g.add_argument("--vision-max-image-tokens", type=int, default=None, metavar="N",
                   help="shrink an image with more than N image tokens to N, 64 to 4096 (default 1024; an image within N tokens "
                        "is not resized)")
    g.add_argument("--vision-max-request-image-tokens", type=int, default=None, metavar="N",
                   help="at most N image tokens in the conversation, the images of earlier turns included (default: 8 x the "
                        "per-image limit)")


def _vision(args):
    """VisionProcessor when all three of --mmproj, --llama-dir and --vision-model are given, else None (text only, as before).
    The options are checked here, before the model loads."""
    given = [getattr(args, k, None) for k in ("mmproj", "llama_dir", "vision_model")]
    if not any(given):
        return None
    if not all(given):
        raise YasakaniError("image input needs all three of --mmproj, --llama-dir and --vision-model")
    from .vision import DEFAULT_IMAGE_TOKENS, VisionProcessor, error_text
    try:                                         # the paths become absolute here, before anything changes the working folder
        vision = VisionProcessor(mmproj=args.mmproj, llama_dir=args.llama_dir, model=args.vision_model, cache=args.vision_cache,
                                 threads=args.vision_threads, allow_local_files=args.vision_allow_local_files or False,
                                 max_image_tokens=getattr(args, "vision_max_image_tokens", DEFAULT_IMAGE_TOKENS),
                                 max_request_image_tokens=getattr(args, "vision_max_request_image_tokens", None))
        vision.check()
    except (ValueError, OSError, RuntimeError, ImportError) as ex:
        raise YasakaniError("image input: %s" % error_text(ex)) from ex
    return vision


def _validate_ink2_vision_args(args) -> None:
    if any(getattr(args, k, None) for k in ("mmproj", "llama_dir", "vision_model")):
        raise YasakaniError("Inkling-2 uses its built-in native vision encoder and does not take --mmproj, --llama-dir or --vision-model")
    from . import inkling2 as ink
    from .vision import LOCAL_FILES_HINT
    args.ink2_vision_mode = ink.vision_mode_of(getattr(args, "vision", None))
    args.ink2_vision_limits = ink.vision_limits(getattr(args, "vision_max_image_tokens", None),
                                                getattr(args, "vision_max_request_image_tokens", None))
    if getattr(args, "image", None) and args.ink2_vision_mode == "off":
        raise YasakaniError("--image needs image input, which is off (--vision off or $YASAKANI_INK2_VISION=off)")
    allow = getattr(args, "vision_allow_local_files", None)
    if allow and not Path(os.path.abspath(os.fspath(allow))).is_dir():
        raise YasakaniError("image input: %s: no such folder: %s" % (LOCAL_FILES_HINT, allow))
    for img_path in (getattr(args, "image", None) or []):
        p = Path(img_path)
        if not p.is_file():
            raise YasakaniError("image input: cannot read image file: %s" % img_path)


def _ink2_tower_problem(pack) -> str:
    """Why the image tower of a published Inkling-2 folder cannot be used ("" when it can): the vision_config of config.json and
    the dtype, shape and bytes of every model.visual.* tensor are checked against Inkling-2 Mini (header only, nothing loaded)."""
    import json
    from . import inkling2_vision as V
    try:
        V.check_vision_config(json.loads((pack.root / "config.json").read_text(encoding="utf-8")))
        seen = set()
        for f in sorted(pack.root.glob("*.safetensors")):         # the files the engine reads model.visual.* from
            header, _, _ = V.read_safetensors_header(f)
            for name, e in header.items():
                if name.startswith(V.PREFIX) and isinstance(e, dict):
                    shape, off = e.get("shape"), e.get("data_offsets")   # the header is not trusted: check the types first
                    if not isinstance(shape, list) or not all(V._int_value(s) and s >= 0 for s in shape):
                        return "%s: the shape of %s is not a list of sizes: %r" % (f.name, name, shape)
                    if not isinstance(off, list) or len(off) != 2 or not all(V._int_value(x) for x in off):
                        return "%s: the data_offsets of %s are not two integers: %r" % (f.name, name, off)
                    V.check_tensor(name, str(e.get("dtype")), shape, off[1] - off[0])
                    seen.add(name)
        missing = [n for n in V.VISION_TENSORS if n not in seen]
        if missing:
            return "%d image-tower tensors are missing, first: %s" % (len(missing), missing[0])
    except (OSError, ValueError) as ex:
        return str(ex)
    return ""


def _inkling2_vision(args, pack, eng):
    from .inkling2 import VISION_OFF
    mode = getattr(args, "ink2_vision_mode", "auto")
    args.ink2_vision_problem = VISION_OFF        # why images are refused (serve's message), until the encoder is ready
    if mode == "off":
        return None
    if not pack.has_vision:
        problem = "config.json of this folder has no vision_config"
    elif not eng.supports_ink2_vision:
        problem = "this engine library has no image encoder (yskn_ink2_encode_rgb)"
    else:
        problem = _ink2_tower_problem(pack)
    if problem:
        if mode == "on" or getattr(args, "image", None):
            raise YasakaniError("image input cannot be on: %s" % problem)
        _say("note: image input is off: %s" % problem)
        args.ink2_vision_problem = problem
        return None
    from .vision import Ink2NativeVision, error_text
    cap, req = getattr(args, "ink2_vision_limits", (None, None))
    allow_local = getattr(args, "vision_allow_local_files", None) or False
    if getattr(args, "image", None):
        allow_local = True
    try:
        vision = Ink2NativeVision(
            eng,
            cache=getattr(args, "vision_cache", None),
            allow_local_files=allow_local,
            max_image_tokens=cap if cap is not None else 1024,
            max_request_image_tokens=req,
        )
        vision.check()
    except (ValueError, OSError, RuntimeError, ImportError) as ex:
        raise YasakaniError("image input: %s" % error_text(ex)) from ex
    args.ink2_vision_problem = ""
    return vision


def _open_stack(args, *, warm: bool = True, parallel: int = 1, allow_suppress: bool = True, allow_yarn2: bool = True):
    """Model folder -> (pack, engine, formatter, runner).  The tokenizer is loaded first so a broken folder fails before the long load.
    ``parallel`` N >= 2 (serve --parallel N): the context is chosen for N requests at once (``gpu.plan_parallel``); afterwards
    ``args.parallel_planned`` is the N the engine was opened for (1 when the engine library has no multi-stream entries or the free GPU
    memory is not known) and ``args.context_plan`` the plan."""
    from .chat import ChatRunner
    from .engine import Engine
    from .textio import ChatFormatter
    prefill = gpus.prefill_mode_of(getattr(args, "prefill", None))       # a wrong YASAKANI_PREFILL or YASAKANI_EDIT_COPY fails first
    edit_copy = gpus.edit_copy_of(getattr(args, "edit_copy", None))
    cmd = getattr(args, "cmd", None)
    use_suppress = allow_suppress and cmd not in ("selfcheck", "bench")
    if not use_suppress:
        if getattr(args, "suppress_tokens", None):
            raise YasakaniError("%s does not support --suppress-tokens" % (cmd or "this command"))
        if (os.environ.get("YASAKANI_SUPPRESS_TOKENS") or "").strip():
            args.suppress_env_noted = True
            _say("note: ignoring YASAKANI_SUPPRESS_TOKENS for %s (unmasked output is required)" % (cmd or "this command"))
        suppress_paths: List[Path] = []
    else:
        suppress_paths = _suppress_paths(args)
    if cmd == "selfcheck" and getattr(args, "steer", None):
        raise YasakaniError("selfcheck does not support --steer: the reference files were made without steering")
    yarn2 = bool(getattr(args, "yarn2", False))
    if yarn2 and (not allow_yarn2 or cmd == "selfcheck"):
        raise YasakaniError("selfcheck does not support --yarn2: the reference files were made with the native rotary table")
    if yarn2 and args.max_ctx is not None and args.max_ctx > gpus.YARN2_MAX_CTX:
        raise YasakaniError("--yarn2 supports at most %d context tokens (got %d)" % (gpus.YARN2_MAX_CTX, args.max_ctx))
    loop_passes = loop_adapter.parse_loop_passes(getattr(args, "loop", None), env=True)
    loop_omega = loop_adapter.parse_loop_omega(getattr(args, "loop_omega", None), loop_passes, env=True)
    loop_think_only = not bool(getattr(args, "loop_all_tokens", False))
    if loop_passes <= 1 and getattr(args, "loop_adapter", None) is not None:
        raise YasakaniError("--loop-adapter requires --loop T (e.g. --loop 3)")
    if loop_passes > 1 and cmd == "selfcheck":
        raise YasakaniError("selfcheck does not support --loop: the reference files were made with T=1")
    pack = ModelPack.load(_model_dir(args), hf_inkling2=True)    # a folder of the #28 engine: the library is checked below
    family = "inkling2_hf" if pack.is_hf_inkling2 else ("gemma4" if getattr(pack, "is_gemma4", False) else "qwen35")
    cli_common.validate_family_options(family, cmd, args, say=_say)
    if loop_passes > 1 and family not in ("qwen35", "qwen4"):
        raise YasakaniError("--loop is for Qwen3.8-27B and Qwen4-35B-A3B model folders only (not for %s)"
                            % cli_common.FAMILY_LABELS.get(family, family))
    fmt = ChatFormatter(pack.root)
    from .opencc_filter import attach_close_cleanup, open_converter, resolve_opencc_config
    opencc_cfg = resolve_opencc_config(args) if cmd in ("serve", "chat") else None
    opencc_conv = open_converter(opencc_cfg) if opencc_cfg else None
    if opencc_conv is not None:
        fmt.opencc = opencc_conv
    if pack.is_hf_inkling2:
        _validate_ink2_vision_args(args)
        vision = None
    else:
        vision = _vision(args)                   # wrong image input options fail here, before the long load
    try:
        suppress_ids = pack.load_suppress_tokens(
            suppress_paths,
            allow_special=bool(getattr(args, "allow_suppress_special", False)),
        ) if suppress_paths else ()
    except BaseException:
        if opencc_conv is not None:
            opencc_conv.close()
        raise
    args.suppress_hash = suppress_fingerprint(suppress_ids)
    tp_pair = gpus.tp_multi_gpu()
    det_device = tp_pair[0] if (tp_pair is not None and args.device == 0) else args.device
    det = gpus.detect(det_device)                # nvidia-smi only; CUDA is not started here
    args.gpu_detected = det
    note = gpus.untested_note(det)
    if note:
        _say(note)
    # several GPUs: the engine sees only the chosen one, as its device 0.  Before any engine library is loaded (--parallel /
    # --suppress-tokens load it below to check optional entries): CUDA reads CUDA_VISIBLE_DEVICES only once.
    device = _visible_gpu(det, args.device)
    n, lib, plan = int(parallel or 1), None, None
    if pack.is_hf_inkling2:                      # only a library built with YSKN_WITH_INK2 has the engine of #28
        lib = NativeLib(args.dll)
        if not lib_has_hf_inkling2(lib):
            raise hf_inkling2_error(pack.root)
        _say("note: Inkling-2 folder without yasakani.json: the engine contributed in #28 (built with YSKN_WITH_INK2) runs it")
    reserve = gpus.prefill_reserve_mib(prefill, det)     # --prefill new on a card under 30,000 MiB: room for its extra memory
    if (pack.is_hf_inkling2 or getattr(pack, "is_gemma4", False)) and n >= 2:
        _say("note: --parallel %d is not supported for %s yet: serving one request at a time"
             % (n, "Gemma 4" if getattr(pack, "is_gemma4", False) else "Inkling-2"))
        n = 1
    if loop_passes > 1 and n >= 2:
        _say("note: --parallel %d is not supported with --loop %d: serving one request at a time" % (n, loop_passes))
        n = 1
    if loop_passes > 1:
        if lib is None:
            lib = NativeLib(args.dll)
        if not lib_has_loop(lib):
            raise YasakaniError("this engine library does not support --loop (update yskn.dll / libyskn.so)")
    loop_adapter_path = None
    if loop_passes > 1:
        loop_adapter_path = loop_adapter.resolve_loop_adapter(
            getattr(args, "loop_adapter", None), pack.root
        )
    if n >= 2:                                   # several requests at once, if the engine library has the entries
        lib = NativeLib(args.dll)
        if not lib.supports_parallel:
            _say("note: this engine library has no multi-stream entries (yskn_ms_*), so --parallel %d is off: serving one request at "
                 "a time" % n)
            n = 1
    if suppress_ids:                             # fail on an older engine library before the long model load
        if lib is None:
            lib = NativeLib(args.dll)
        if not lib.supports_suppress:
            raise YasakaniError("this engine library does not support output token suppression (yskn_set_suppress)")
    ctx_limit = gpus.YARN2_MAX_CTX if yarn2 else None
    if n >= 2:
        plan = (gpus.plan_parallel(pack, det, n, reserve, max_ctx_limit=ctx_limit) if args.max_ctx is None
                else gpus.plan_given_parallel(pack, det, args.max_ctx, n, reserve))
        if plan.parallel < 2:                    # the free memory is not known
            for line in plan.notes:
                _say(line)
            n, plan = 1, None
    if plan is None and args.max_ctx is None:    # 0.1.3: a context that fits the free GPU memory (unchanged on the RTX 5090)
        plan = (gpus.plan_context(pack, det, reserve, max_ctx_limit=ctx_limit, loop_passes=loop_passes)
                if loop_passes > 1 else gpus.plan_context(pack, det, reserve, max_ctx_limit=ctx_limit))
    elif plan is None:                           # a given context is used as it is; the draft model's output head only where it fits
        plan = (gpus.plan_given_context(pack, det, args.max_ctx, reserve, loop_passes=loop_passes)
                if loop_passes > 1 else gpus.plan_given_context(pack, det, args.max_ctx, reserve))
    gpus.use_prefill(plan, prefill, det)
    gpus.use_edit_copy(plan, edit_copy)
    args.parallel_planned, args.context_plan = n, plan
    for line in plan.notes:
        _say(line)
    if yarn2:
        _say("note: --yarn2 (experimental): 2x YaRN rotary scaling is on; outputs differ from the native rotary table at every length, "
             "and quality beyond %d tokens has not been measured" % pack.max_ctx)
        if args.max_ctx is not None and args.max_ctx <= pack.max_ctx:
            _say("note: --yarn2 with --max-ctx %d does not exceed the model's native %d-token context (outputs still differ from the "
                 "native rotary table)" % (args.max_ctx, pack.max_ctx))
    _say(plan.prefill_line)
    if plan.edit_copy == "on":
        _say("edit copy: on")
    max_ctx = plan.max_ctx
    extra_env = dict(plan.env) if plan.env else {}
    dflash_arg = getattr(args, "dflash_dir", None)
    dflash_env = (os.environ.get("YASAKANI_DFLASH_DIR") or os.environ.get("YSKN_INK2_DFLASH_DIR") or "").strip()
    dflash_dir = dflash_arg if dflash_arg is not None else (dflash_env or None)
    cli_draft = _draft_mode_of(args)
    if cli_draft == "off" and dflash_arg is not None:
        raise YasakaniError("cannot combine --draft off / --no-draft with --dflash-dir")
    draft_arg = cli_draft or ((os.environ.get("YASAKANI_DRAFT") or "").strip().lower() or None)
    if dflash_arg is not None and not pack.is_hf_inkling2:
        raise YasakaniError("--dflash-dir is for HF Inkling-2 Mini model folders only")
    if pack.is_hf_inkling2:
        if draft_arg == "off":
            extra_env["YSKN_INK2_MTP"] = "0"
            extra_env["YSKN_INK2_DFLASH"] = "0"
        elif dflash_dir:
            dp = Path(dflash_dir).expanduser().resolve()
            if not dp.is_dir() or not (dp / "config.json").is_file() or not (dp / "model.safetensors").is_file():
                raise YasakaniError("--dflash-dir must be a folder containing config.json and model.safetensors: %s" % dflash_dir)
            extra_env["YSKN_INK2_DFLASH_DIR"] = str(dp)
            extra_env["YSKN_INK2_DFLASH"] = "1"
            from .inkling2 import draft_depth_of
            depth = draft_depth_of(getattr(args, "draft_depth", None))
            if depth is not None:
                extra_env["YSKN_INK2_DFLASH_K"] = str(depth)
    if yarn2:
        if max_ctx is not None and max_ctx > gpus.YARN2_MAX_CTX:
            raise YasakaniError("--yarn2 supports at most %d context tokens (got %d)" % (gpus.YARN2_MAX_CTX, max_ctx))
        extra_env["YSKN_Q35_YARN2"] = "1"
    args.loop_info = dict(passes=loop_passes, omega=loop_omega, think_only=loop_think_only,
                          adapter=str(loop_adapter_path) if loop_adapter_path else "")
    if loop_passes > 1:
        extra_env.update(loop_adapter.loop_env_overrides(
            loop_passes, loop_omega, loop_adapter_path, think_only=loop_think_only
        ))
        _say("LOOPthinking mode: T=%d, omega=%.2f (%s), adapter %s"
             % (loop_passes, loop_omega, "<think> only" if loop_think_only else "all tokens", loop_adapter_path.name))
    profile = RuntimeProfile.default(pack, extra_env) if (extra_env or pack.is_hf_inkling2) else None
    replaced = [k for k in extra_env if k in os.environ]     # set in the shell, but the plan's value is used: named with the removed ones
    wide = "off" if pack.is_hf_inkling2 else widecheck.mode_of(getattr(args, "wide", None))         # 0.1.7: a wrong YASAKANI_WIDE fails here, before the long load
    _say("loading the model (%s of weights) ..." % _human(pack.weights.stat().st_size))
    t0 = time.time()
    try:
        eng = Engine(pack, max_ctx=max_ctx, device=device, dll=args.dll, profile=profile, wide=wide, **({"lib": lib} if lib is not None else {}))
    except BaseException:
        if opencc_conv is not None:
            opencc_conv.close()
        raise
    attach_close_cleanup(eng, opencc_conv)
    try:
        if suppress_ids:
            eng.set_suppress(suppress_ids)
            _say("suppressing %d output token(s) for this process from %s" % (len(suppress_ids), ", ".join(p.name for p in suppress_paths)))
        if opencc_conv is not None:
            _say("output OpenCC: %s" % opencc_cfg)
        ignored = sorted(set(eng.removed_env) | set(replaced))
        if ignored:
            _say("note: ignored %d YSKN_* setting(s) from the environment: %s" % (len(ignored), ", ".join(ignored)))
        kept = sorted(k for k in os.environ if k.startswith("YSKN_TEST_"))
        if kept:
            _say("note: kept %s from the environment (read only by an engine library built with the test exports)" % ", ".join(kept))
        eng.wide_recheck = bool(getattr(args, "wide_recheck", False))
        if pack.is_hf_inkling2 and vision is None:
            vision = _inkling2_vision(args, pack, eng)
        runner = ChatRunner(eng, fmt, seed0=args.seed0, vision=vision)
        if warm:
            runner.warmup(say=_say)
        elif not pack.is_hf_inkling2:                              # --no-warmup: a kept result of the wide check, nothing measured
            res = widecheck.setup(eng, None, check=False)
            eng.wide_result = res
            if res is not None and res.line:
                _say(res.line)
    except BaseException:
        eng.close()
        raise
    _say("model ready in %.0f s (context %d tokens)" % (time.time() - t0, eng.max_ctx))
    note = _gpu_memory_warning(det.gpu.index if det.gpu else (det.gpus[0].index if len(det.gpus) == 1 else None))    # nvidia-smi's row, when it is known
    if note:
        _say(note)
    return pack, eng, fmt, runner


# ---- several requests at once (serve --parallel N; experimental) ------------------------------------------------------------------
def _parallel_count(value, env: bool = False) -> int:
    """--parallel N (serve: else $YASAKANI_PARALLEL), else 1."""
    if value is None and env:
        v = (os.environ.get("YASAKANI_PARALLEL") or "").strip()
        if v:
            try:
                value = int(v)
            except ValueError:
                raise YasakaniError("YASAKANI_PARALLEL must be a whole number, not %r" % v)
    n = 1 if value is None else int(value)
    if not 1 <= n <= gpus.PARALLEL_MAX:
        raise YasakaniError("--parallel must be between 1 and %d" % gpus.PARALLEL_MAX)
    return n


def _seconds_option(value, env: str, option: str, *, off: bool = False) -> Optional[float]:
    """An option given as "auto" (None), "off" (0; only where ``off``) or seconds; when it is not given, the environment variable
    ``env``; else "auto"."""
    from .sched import KEEP_TURN_LIMIT_S
    raw = value if value is not None else ((os.environ.get(env) or "").strip() or "auto")
    v = str(raw).strip().lower()
    if v == "auto":
        return None
    if off and v == "off":
        return 0.0
    try:
        x = float(v)
    except ValueError:
        x = float("nan")
    if not 0.0 <= x <= KEEP_TURN_LIMIT_S:                     # also NaN
        raise YasakaniError("%s (or %s) must be auto%s or seconds from 0 to %g, not %r"
                            % (option, env, ", off" if off else "", KEEP_TURN_LIMIT_S, raw))
    return x


def _serve_default_seed(args) -> Optional[int]:
    """Fixed default seed for ``serve`` (--seed or $YASAKANI_SEED), else None (--seed0 auto-increment)."""
    raw = getattr(args, "seed", None)
    if raw is not None:
        return int(raw)
    env_val = (os.environ.get("YASAKANI_SEED") or "").strip()
    if not env_val:
        return None
    try:
        return int(env_val)
    except ValueError as ex:
        raise YasakaniError("YASAKANI_SEED must be an integer, not %r" % env_val) from ex


def _setup_conv_cache(eng, mib: int) -> Optional[str]:
    """serve --conv-cache-mib for an engine that holds one conversation at a time and keeps the contract of
    :mod:`yasakani.conv_cache` (``ENGINE_CONTRACT``): attach a cache of ``mib`` MiB.  Returns a line to print, or None when the
    option is off (0).  A future engine gets the option by keeping that contract; nothing here names an engine."""
    if mib <= 0:
        return None
    from .conv_cache import DEFAULT_MIN_TOKENS, ConvCache, contract_missing
    missing = contract_missing(eng)
    if missing:
        return "note: this engine cannot keep conversations (it lacks %s): --conv-cache-mib %d is off" % (", ".join(missing), mib)
    if not eng.supports_state:
        return "note: this engine library cannot save conversations: --conv-cache-mib %d is off" % mib
    if not eng.attach_conv_cache(ConvCache(int(mib) << 20)):
        return "note: this engine library cannot save conversations: --conv-cache-mib %d is off" % mib
    return ("conversation cache: up to %d MiB of pinned host memory (conversations of %d tokens or more)"
            % (mib, DEFAULT_MIN_TOKENS))


def _conv_cache_unused_note(mib: int) -> Optional[str]:
    """A line when --conv-cache-mib is set but the engine serves one request at a time without a cache of its own (the
    Qwen3.8 engine keeps conversations only for --parallel slots), else None."""
    if mib <= 0:
        return None
    return ("note: --conv-cache-mib %d does nothing with this model served one request at a time: it keeps conversations that "
            "lose their place with --parallel 2 or more" % mib)


def _turn_settings(args) -> dict:
    """--keep-turn and --max-wait (or $YASAKANI_KEEP_TURN, $YASAKANI_MAX_WAIT): the arguments of the scheduler for the next turn after
    tool calls."""
    return dict(keep_turn=_seconds_option(getattr(args, "keep_turn", None), "YASAKANI_KEEP_TURN", "--keep-turn", off=True),
                max_wait=_seconds_option(getattr(args, "max_wait", None), "YASAKANI_MAX_WAIT", "--max-wait"))


AUTO_CONV_CACHE_MIN_AVAIL_RAM_MIB: int = 12 * 1024
AUTO_CONV_CACHE_DEFAULT_MIB: int = 1024


def _auto_conv_cache_mib(host_ram=None) -> int:
    """Default automatic conversation cache size (1024 MiB when >= 12 GiB Host RAM is available, else 0)."""
    if host_ram is None:
        from .resource_plan import detect_host_ram_os
        host_ram = detect_host_ram_os()
    if host_ram is not None and int(getattr(host_ram, "available_mib", 0)) >= AUTO_CONV_CACHE_MIN_AVAIL_RAM_MIB:
        return AUTO_CONV_CACHE_DEFAULT_MIB
    return 0


def _conv_cache_mib(args) -> int:
    """--conv-cache-mib (or $YASAKANI_CONV_CACHE_MIB): the pinned host memory of the conversation cache of the scheduler (0: off)."""
    raw = getattr(args, "conv_cache_mib", None)
    if raw is None:
        raw = (os.environ.get("YASAKANI_CONV_CACHE_MIB") or "").strip() or "0"
    if isinstance(raw, str) and raw.strip().lower() == "auto":
        return _auto_conv_cache_mib()
    try:
        mib = int(raw)
    except (TypeError, ValueError):
        mib = -1
    if mib < 0:
        raise YasakaniError("--conv-cache-mib (or YASAKANI_CONV_CACHE_MIB) must be 0 (off) or MiB of host memory, not %r" % raw)
    return mib


def _resolve_serve_conv_cache_mib(args, *, host_ram=None) -> Tuple[int, bool]:
    """Resolve ``(conv_cache_mib, explicit)`` for ``yasakani serve``.

    Explicit ``--conv-cache-mib 0`` / ``YASAKANI_CONV_CACHE_MIB=0`` keeps ``ConvCache`` disabled ``(0, True)``.
    When unset (or ``auto``), auto-enables ``1024`` MiB ``(1024, False)`` on hosts with >= 12 GiB available RAM.
    """
    raw = getattr(args, "conv_cache_mib", None)
    if raw is None:
        env_raw = (os.environ.get("YASAKANI_CONV_CACHE_MIB") or "").strip()
        if not env_raw or env_raw.lower() == "auto":
            return _auto_conv_cache_mib(host_ram=host_ram), False
        return _conv_cache_mib(args), True
    if isinstance(raw, str) and raw.strip().lower() == "auto":
        return _auto_conv_cache_mib(host_ram=host_ram), False
    return _conv_cache_mib(args), True


def _turn_line(sched) -> str:
    """What the server says at start about the stream kept for the next turn after tool calls."""
    from .sched import KEEP_TURN_MAX_S, KEEP_TURN_MIN_S, WAIT_FLOOR_S
    if sched.keep_turn == 0.0:
        return "after tool calls nothing is kept for the next turn"
    if sched.keep_turn is None:
        keep = "about as long as reading the conversation again takes (%g to %g s)" % (KEEP_TURN_MIN_S, KEEP_TURN_MAX_S)
    else:
        keep = "%g s" % sched.keep_turn
    if sched.max_wait is None:
        wait = "as long as reading that conversation again takes, and %g s" % WAIT_FLOOR_S
    else:
        wait = "%g s" % sched.max_wait
    return ("after tool calls a request's place is kept for its next turn %s; a new request waits for next turns at most %s"
            % (keep, wait)) + (_cache_line(sched) if getattr(sched, "save_bytes", 0) else "")


def _cache_line(sched) -> str:
    return ("; up to %d MiB of host memory keep the conversations that lose their place (%d tokens or more), for their next turns"
            % (sched.save_bytes >> 20, sched.save_min_tokens))


def _cache_dir() -> Path:
    """Where the package keeps results between runs: $YASAKANI_CACHE_DIR, else the user's cache folder."""
    d = os.environ.get("YASAKANI_CACHE_DIR")
    if d:
        return Path(d)
    if os.name == "nt":
        return Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local")) / "yasakani"
    return Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")) / "yasakani"


def _check_key(args, pack, eng, sched) -> Optional[str]:
    """What the start-up check of --parallel depends on: the engine library (its SHA-256), the GPU and its driver, the model, the
    package and the slots.  None when the GPU is not known (the check then runs at every start)."""
    det = getattr(args, "gpu_detected", None)
    g = det.gpu if det is not None else None
    if g is None:
        return None
    try:
        lib = hashlib.sha256(Path(eng.lib.path).read_bytes()).hexdigest()
    except (OSError, AttributeError):
        return None
    parts: dict[str, object] = dict(library=lib, gpu=g.name, uuid=g.uuid, compute_capability=g.cc_text, driver=g.driver, model=pack.model_id,
                 weights=pack.weights.stat().st_size, version=__version__, slots=sched.n_slots, rows=sched.rows, drafter=sched.drafter)
    if getattr(args, "suppress_hash", None):
        parts["suppress"] = args.suppress_hash
    if getattr(args, "yarn2", False):
        parts["yarn2"] = True
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()[:32]


def _check_cache(path: Path) -> dict:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _check_remember(path: Path, key: str, record: dict) -> None:
    """Keep one result in the cache file (a file that cannot be written only costs the check at the next start)."""
    try:
        d = _check_cache(path)
        d[key] = record
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(d, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(str(tmp), str(path))
    except OSError:
        pass


def _parallel_check(args, pack, eng, fmt, sched, *, use_cache: bool = True) -> Optional[bool]:
    """The start-up check of --parallel: N short requests at once in the stream slots must give the ids each gives alone (the
    single path).  The result is kept per engine library, GPU and driver.  True passed, False differs, None could not be run."""
    from . import sched as S
    path = _cache_dir() / CHECK_FILE
    key = _check_key(args, pack, eng, sched)
    if use_cache and key is not None:
        rec = _check_cache(path).get(key)
        if isinstance(rec, dict) and "ok" in rec:
            if rec["ok"]:
                _say("parallel check: passed before with this engine library, GPU and driver")
                return True
            _say("parallel check: failed before with this engine library, GPU and driver (%s).  Delete %s to check again."
                 % (rec.get("detail"), path))
            return False
    _say("checking that %d requests at once give the same output as one at a time (once per engine library, GPU and driver) ..."
         % sched.n_slots)
    try:
        res = S.consistency_check(sched, S.check_prompts(fmt, sched.n_slots))
    except YasakaniError as ex:
        _say("parallel check could not run: %s" % ex)
        return None
    if res.compared == 0:
        _say("parallel check could not compare: %s" % res.line())
        return None
    if key is not None:
        _check_remember(path, key, dict(ok=res.ok, detail=res.line(), version=__version__,
                                        checked=time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())))
    _say("parallel check %s: %s" % ("passed" if res.ok else "FAILED", res.line()))
    return res.ok


def _start_parallel(args, pack, eng, fmt, *, check: bool = True):
    """After the model is open (and warmed up): the scheduler for ``args.parallel_planned`` requests at once, or None (one request
    at a time; the reason is printed).  ``check`` (--parallel-check): "auto" the start-up check once per engine library, GPU and
    driver, "always" at every start, "off" none; True is "auto", False none."""
    from .sched import Scheduler
    n = int(getattr(args, "parallel_planned", 1) or 1)
    if n < 2:
        return None
    try:
        info = eng.ms_info()
    except YasakaniError as ex:
        _say("note: --parallel %d is off (%s); serving one request at a time" % (n, ex))
        return None
    m, note = gpus.check_parallel(pack, getattr(args, "context_plan", None), info, n)
    if note:
        _say(note)
    if m < 2:
        args.parallel_planned = 1
        return None
    turn = _turn_settings(args)
    if getattr(args, "cmd", None) == "serve":
        turn["save_mib"], _ = _resolve_serve_conv_cache_mib(args)
    else:
        turn["save_mib"] = _conv_cache_mib(args)
    try:
        sched = Scheduler(eng, m, rows=getattr(args, "parallel_rows", 16), max_queue=getattr(args, "max_queue", DEFAULT_MAX_QUEUE),
                          reuse=not getattr(args, "no_slot_reuse", False), **turn)
    except (YasakaniError, ValueError) as ex:
        _say("note: --parallel %d is off: the stream slots could not be made (%s); serving one request at a time" % (m, ex))
        args.parallel_planned = 1
        return None
    args.parallel_planned = m
    mode = getattr(args, "parallel_check", "auto") if check is True else ("off" if check is False else check)
    if mode != "off":
        ok = _parallel_check(args, pack, eng, fmt, sched, use_cache=mode != "always")
        if not ok:
            why = ("%d requests at once gave other output than one at a time on this GPU (please report it on GitHub Issues with the "
                   "output of yasakani info)" % m) if ok is False else "the start-up check did not run"
            _say("note: --parallel %d is off: %s; serving one request at a time" % (m, why))
            sched.close()
            eng.reset()                          # nothing of the check stays on the engine
            args.parallel_planned = 1
            return None
    return sched


# ---- info -------------------------------------------------------------------------------------------------------------------------
def cmd_info(args) -> int:
    hooks = cli_common.hooks_from_cli_module(sys.modules[__name__])

    def _engine_section(_found) -> bool:
        try:
            dll = find_library(args.dll)
            h = hashlib.sha256(dll.read_bytes()).hexdigest()
            print("engine   %s  %s  sha256 %s" % (dll.name, _human(dll.stat().st_size), h[:16]))
            return True
        except YasakaniError as ex:
            print("engine   NOT FOUND:", ex)
            return False

    def _after_gpu(found) -> None:
        if len(found) > 1:
            print("         " + gpus.numbering(gpus=found))
        for line in _wide_info_lines(found):
            print(line)
        for line in _prefill_info_lines(found):
            print(line)

    def _model_section(_found) -> bool:
        d = _effective_model_dir(args)
        if not d:
            print("model    (give --model-dir to check the model folder)")
            return True
        try:
            pack = ModelPack.load(d, hf_inkling2=True)
            print("model    %s  (id %s, context up to %d tokens)" % (pack.root.name, pack.model_id, pack.max_ctx))
            for label, p in (("weights", pack.weights), ("draft", pack.draft), ("draft head", pack.draft_head), ("kv profile", pack.kv_profile)):
                if p is not None and p.is_file():
                    print("  %-10s %-26s %s" % (label, p.name, _human(p.stat().st_size)))
            print("  checksums  %s" % ("%d files listed in yasakani.json" % len(pack.sha256) if pack.sha256 else "none listed (yasakani.json missing)"))
            from .textio import ChatFormatter
            ChatFormatter(pack.root)
            print("  tokenizer  ok (chat template found)")
            return True
        except (YasakaniError, ImportError, OSError, ValueError) as ex:
            print("model    PROBLEM:", ex)
            return False

    return cli_common.run_info(
        modules=("numpy", "tokenizers", "jinja2"),
        engine_fn=_engine_section,
        model_fn=_model_section,
        hooks=hooks,
        import_module=importlib.import_module,
        show_build_note=True,
        show_gpu_details=True,
        after_gpu_fn=_after_gpu,
    )


def _wide_info_lines(found) -> List[str]:
    """0.1.7: the setting of the wide copy passes and, per GPU, the latest kept result of the check (no paths)."""
    try:
        mode = widecheck.mode_of(None)
    except YasakaniError as ex:
        return ["wide     " + str(ex)]
    out = ["wide     copy passes of up to 64 tokens: setting %s (YASAKANI_WIDE / --wide)" % mode]
    entries = widecheck.Cache().load()
    for g in found:
        if not g.uuid:
            continue
        h = hashlib.sha256(g.uuid.lower().encode()).hexdigest()[:16]
        e = next((e for e in entries if (e.get("fields") or {}).get("uuid_sha") == h), None)
        if e is None:
            continue
        r = e["result"]
        when = time.strftime("%Y-%m-%d", time.localtime(float(e.get("time", 0))))
        out.append("         GPU %d: checked %s (driver %s, package %s): %s%s" % (
            g.index, when, (e.get("fields") or {}).get("driver"), (e.get("fields") or {}).get("package"),
            widecheck.widths_text(int(r.get("mask", 0))), " (%s)" % r.get("status") if r.get("status") != "measured" else ""))
    return out


def _prefill_info_lines(found) -> List[str]:
    """The setting of the prompt reading and, per GPU, what it chooses there (the line printed at start); the setting of the edit copy."""
    try:
        mode = gpus.prefill_mode_of(None)
        out = ["prefill  prompt reading: setting %s (YASAKANI_PREFILL / --prefill)" % mode]
        out += ["         GPU %d: %s" % (g.index, gpus.prefill_choice(mode, g)[2]) for g in found]
    except YasakaniError as ex:
        out = ["prefill  " + str(ex)]
    try:
        out.append("edit     edit copy: setting %s (YASAKANI_EDIT_COPY / --edit-copy)" % gpus.edit_copy_of(None))
    except YasakaniError as ex:
        out.append("edit     " + str(ex))
    return out


# ---- verify -----------------------------------------------------------------------------------------------------------------------
def cmd_verify(args) -> int:
    pack = ModelPack.load(_model_dir(args), hf_inkling2=True)
    if not pack.sha256:
        print("no checksums are listed for this folder (yasakani.json missing or without \"sha256\").")
        return 2
    print("checking %d files (reads about %s, one to two minutes) ..." % (len(pack.sha256), _human(sum((pack.root / n).stat().st_size for n in pack.sha256 if (pack.root / n).is_file()))))

    def _show(n, ok):
        status = "OK" if ok else ("MISSING" if not (pack.root / n).is_file() else "DIFFERENT")
        print("  %-30s %s" % (n, status), flush=True)

    res = pack.verify(progress=_show)
    bad = [n for n, ok in res.items() if not ok]
    print("all files match." if not bad else "%d file(s) differ or missing: %s  (download them again)" % (len(bad), ", ".join(bad)))
    return 0 if not bad else 1


# ---- serve ------------------------------------------------------------------------------------------------------------------------
def _stop_on_signals() -> None:
    """Ctrl+C, Ctrl+Break and a termination request all end the server the same orderly way."""
    def raise_interrupt(signum, frame):
        raise KeyboardInterrupt
    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is not None:
            try:
                signal.signal(sig, raise_interrupt)
            except (ValueError, OSError):
                pass


def cmd_serve(args) -> int:
    from .server import ServerConfig
    _, prefix_cache_mb = cli_common.validate_serve_args(args)
    n = _parallel_count(getattr(args, "parallel", None), env=True)
    if getattr(args, "max_queue", DEFAULT_MAX_QUEUE) < 1:
        raise YasakaniError("--max-queue must be 1 or more")
    default_seed = _serve_default_seed(args)
    _turn_settings(args)                         # a wrong value stops here, before the model loads
    conv_mib, conv_explicit = _resolve_serve_conv_cache_mib(args)  # likewise
    cfg = ServerConfig(host=args.host, port=args.port, api_key=args.api_key, default_max_tokens=args.default_max_tokens,
                       max_tokens_cap=args.max_tokens_cap, prefix_cache_mb=prefix_cache_mb, default_seed=default_seed)

    def _setup(state, cur_cfg, base: str):
        sched = None
        if n >= 2:
            pack, eng, fmt, runner = _open_stack(args, warm=not args.no_warmup, parallel=n)
            sched = _start_parallel(args, pack, eng, fmt)
            state.sched = sched
        else:
            pack, eng, fmt, runner = _open_stack(args, warm=not args.no_warmup)
        if sched is None and conv_mib > 0:
            from .conv_cache import contract_missing
            if not contract_missing(eng) and bool(getattr(eng, "supports_state", False)):
                note = _setup_conv_cache(eng, conv_mib)
                if note:
                    _say(note)
            elif conv_explicit:
                note = _setup_conv_cache(eng, conv_mib) if not contract_missing(eng) else _conv_cache_unused_note(conv_mib)
                if note:
                    _say(note)
        cur_cfg.model_id = pack.model_id
        li = getattr(args, "loop_info", None) or {}
        cur_cfg.loop_passes = int(li.get("passes", 1))
        cur_cfg.loop_omega = float(li.get("omega", 0.0))
        cur_cfg.loop_think_only = bool(li.get("think_only", True))
        if pack.is_hf_inkling2:                  # as the 0.3.0 Inkling-2 path: the model's sampling, the tool ids its template reads
            cur_cfg.hf_inkling2 = True
            cur_cfg.keep_tool_ids = True
            cur_cfg.sampling_defaults = dict(pack.sampling_defaults)
            cur_cfg.vision_parts = True          # the image parts and messages of a converted folder (image_url, input_image, image)
            cur_cfg.vision_problem = getattr(args, "ink2_vision_problem", "") or ""
        elif getattr(pack, "is_gemma4", False):
            cur_cfg.keep_tool_ids = True         # Gemma 4 chat_template.jinja maps tool responses via tool_call_id -> function name
        ready = [
            "ready: OpenAI-compatible API at %s/v1   (model id %r%s%s%s%s)" % (
                base, cur_cfg.model_id,
                ", API key required" if cur_cfg.api_key else "",
                ", fixed seed %d" % cur_cfg.default_seed if cur_cfg.default_seed is not None else "",
                ", image input on" if runner.vision is not None else "",
                ", loop T=%d" % cur_cfg.loop_passes if cur_cfg.loop_passes > 1 else "",
            )
        ]
        if sched is not None:
            ready.append("serving up to %d requests at once (experimental), each with a context of %d tokens; up to %d more wait"
                         % (sched.n_slots, eng.max_ctx, sched.max_queue))
            ready.append(_turn_line(sched))
        if runner.vision is not None:
            ready.append(runner.vision.summary())
        return eng, runner, sched, ready

    return cli_common.run_serve(args, cfg, _setup, hooks=cli_common.hooks_from_cli_module(sys.modules[__name__]))


# ---- chat -------------------------------------------------------------------------------------------------------------------------
CHAT_HELP = """commands:  /exit  quit      /reset  forget the conversation      /think on|off  thinking on or off (default on)
           /effort off|low|medium|high|xhigh  how long the model thinks      /image PATH|clear  attach or clear images
           /help  this text      Ctrl+C while it writes: stop the answer"""


def _published_inkling2(args) -> bool:
    """The model folder is a published Inkling-2 Mini folder (the Linux engine), read from its config.json only."""
    from .runtime import is_hf_inkling2_folder
    d = _effective_model_dir(args)
    return bool(d) and is_hf_inkling2_folder(d)


def _refuse_chat_images(args) -> None:
    """chat --image and the image options are for Inkling-2 Mini folders; a Qwen3.8 chat reads text only."""
    given = [o for o, k in (("--image", "image"), ("--vision", "vision"), ("--vision-max-image-tokens", "vision_max_image_tokens"),
                            ("--vision-max-request-image-tokens", "vision_max_request_image_tokens"),
                            ("--vision-cache", "vision_cache"))
             if getattr(args, k, None) is not None]
    if given:
        raise YasakaniError("%s: image input in yasakani chat is for Inkling-2 Mini model folders; for Qwen3.8 use yasakani serve "
                            "with --mmproj, --llama-dir and --vision-model" % ", ".join(given))


def cmd_chat(args) -> int:
    if args.ask is not None:
        raise YasakaniError("--ask is available for Inkling-2 model folders only; pipe the question into the chat instead")
    unset = [k for k in ("temperature", "top_p", "top_k") if getattr(args, k, None) is None]
    for k, v in (("temperature", 1.0), ("top_p", 0.95), ("top_k", 20)):     # the defaults of Qwen3.8 (generation_config.json)
        if getattr(args, k, None) is None:
            setattr(args, k, v)
    if not _published_inkling2(args):           # a Qwen3.8 chat reads text only: its image options are refused before the long load
        _refuse_chat_images(args)
        if args.effort and args.effort not in ("low", "medium", "high", "xhigh"):
            raise YasakaniError("--effort for this model must be one of low, medium, high, xhigh (use --no-think to turn thinking off)")
    elif args.effort and args.effort not in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
        raise YasakaniError("--effort for Inkling-2 must be one of none, minimal, low, medium, high, xhigh, max")
    pack, eng, _fmt, runner = _open_stack(args, warm=True)
    if pack.is_hf_inkling2:                      # an Inkling-2 folder of #28: the model's own defaults (top_k off)
        for k in unset:
            setattr(args, k, pack.sampling_defaults.get(k, getattr(args, k)))
    kw = {}
    if args.no_think:
        kw["enable_thinking"] = False
    if args.effort:
        kw["reasoning_effort"] = ("xhigh" if (not pack.is_hf_inkling2 and args.effort == "high") else args.effort)
    pending_images = [str(Path(p).resolve()) for p in (getattr(args, "image", None) or [])]
    if pending_images and runner.vision is None:
        eng.close()
        raise YasakaniError("image input is not enabled for this model")
    family = "inkling2_hf" if pack.is_hf_inkling2 else ("gemma4" if getattr(pack, "is_gemma4", False) else "qwen35")
    sampling = {"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k}

    def _format_stats(u, _parts, _args) -> str:
        tps = (u.completion_tokens / (u.gen_ms / 1000.0)) if u.gen_ms > 0 else 0.0
        extra = ", loop guard cut the thinking" if u.loop_guard else ""
        return "\n\n[%d tokens, %.0f tokens/s, %s%s]" % (
            u.completion_tokens, tps, "complete" if u.finish == "stop" else "hit the length limit", extra)

    def _on_trunc(_u, _parts) -> str:
        return ("\n(the limit of %d tokens was reached while the model was still thinking, so no answer was written.  "
                "/effort medium or /effort low shortens the thinking, /think off skips it, --max-tokens raises the limit)"
                % args.max_tokens)

    return cli_common.run_chat(
        args,
        family=family,
        eng=eng,
        runner=runner,
        sampling=sampling,
        chat_help=CHAT_HELP,
        banner="YASAKANI chat - type /help for commands, /exit to quit.",
        initial_kw=kw,
        initial_images=pending_images,
        supports_images=bool(pack.is_hf_inkling2),
        no_image_reason="image input in yasakani chat is for Inkling-2 Mini model folders",
        format_stats=_format_stats,
        on_thinking_truncated=_on_trunc,
        one_shot=None,
        strip_assistant=True,
        hooks=cli_common.hooks_from_cli_module(sys.modules[__name__]),
    )


# ---- bench ------------------------------------------------------------------------------------------------------------------------
BUILTIN_PROMPTS = [
    ("explain", "Explain how a hash table works, including collisions and resizing, with a short example."),
    ("code", "Write a Python function that merges overlapping intervals and add a few tests for it."),
    ("story", "Write a short story about a lighthouse keeper who finds a message in a bottle."),
    ("proof", "Prove that the square root of 2 is irrational."),
]


def _load_prompts(path: Optional[str]):
    if not path:
        return list(BUILTIN_PROMPTS)
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = [ln for ln in text.splitlines() if ln.strip()]
    out = []
    for i, item in enumerate(data):
        if isinstance(item, str):
            out.append(("test%d" % (i + 1), item))
        elif isinstance(item, dict) and isinstance(item.get("prompt"), str):
            out.append((str(item.get("name") or "test%d" % (i + 1)), item["prompt"]))
        else:
            raise YasakaniError("%s: entry %d is neither a string nor {\"name\":..., \"prompt\":...}" % (path, i + 1))
    if not out:
        raise YasakaniError("%s contains no prompts" % path)
    return out


def _bench_params(args, text):
    from .chat import ChatParams
    kw = {} if args.think else {"enable_thinking": False}
    return ChatParams(messages=[{"role": "user", "content": text}], max_tokens=args.n, temperature=0.0, ignore_eos=True,
                      loop_guard=False, template_kwargs=dict(kw))


def _bench_concurrent(args, n: int) -> int:
    """bench --concurrency N: the prompts x --runs as requests, N at a time on the scheduler of serve --parallel N."""
    from .sched import ScheduledEngine
    prompts = _load_prompts(args.prompts_file)
    pack, eng, fmt, runner = _open_stack(args, warm=True, parallel=n, allow_suppress=False)
    sched = None
    jobs = [(name, text, run) for name, text in prompts for run in range(args.runs)]
    rows: List[Optional[dict]] = [None] * len(jobs)
    errors: List[BaseException] = []
    lock = threading.Lock()
    todo = list(range(len(jobs)))
    try:
        sched = _start_parallel(args, pack, eng, fmt)
        if sched is None:
            raise YasakaniError("--concurrency %d cannot run here (see the note above)" % n)
        _say("GPU: " + "; ".join(_gpu_lines()))

        def worker():
            while True:
                with lock:
                    if not todo or errors:
                        return
                    i = todo.pop(0)
                name, text, run = jobs[i]
                t0 = time.perf_counter()
                try:
                    with ScheduledEngine(sched) as se:
                        u = runner.run(_bench_params(args, text), lambda kind, t: None, eng=se)
                except BaseException as ex:          # noqa: BLE001  (reported on the main thread)
                    with lock:
                        errors.append(ex)
                    return
                sec = time.perf_counter() - t0
                rows[i] = dict(test=name, run=run + 1, prompt_tokens=u.prompt_tokens, tokens=u.completion_tokens, seconds=round(sec, 3),
                               tokens_per_s=round(u.completion_tokens / sec, 1) if sec > 0 else 0.0,
                               waited_s=round((u.queue_ms or 0.0) / 1000.0, 3), streams_per_pass=round(u.parallel_avg or 1.0, 2))
                if not args.json:
                    r = rows[i]
                    print("%-12s run %d  prompt %5d  generated %5d  %7.1f tokens/s  (%.1f s, waited %.1f s, %.1f streams per pass)" %
                          (name, r["run"], r["prompt_tokens"], r["tokens"], r["tokens_per_s"], r["seconds"], r["waited_s"],
                           r["streams_per_pass"]), flush=True)
        t0 = time.perf_counter()
        threads = [threading.Thread(target=worker, name="yasakani-bench-%d" % k, daemon=True) for k in range(min(n, len(jobs)))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.perf_counter() - t0
        if errors:
            raise errors[0]
    finally:
        if sched is not None:
            sched.close()
        eng.close()
    total = sum(r["tokens"] for r in rows)
    each = sum(r["tokens_per_s"] for r in rows) / len(rows)
    if args.json:
        print(json.dumps(dict(version=__version__, model=pack.model_id, gpu=_gpu_lines(), concurrency=sched.n_slots, tokens_per_test=args.n,
                              runs=rows, seconds=round(wall, 3), total_tokens=total, total_tokens_per_s=round(total / wall, 1),
                              mean_tokens_per_s=round(each, 1)), indent=1))
    else:
        print("%d requests, %d at a time: %d tokens in %.1f s = %.1f tokens/s in total, %.1f tokens/s per request on average   "
              "(greedy, thinking %s, %d tokens each; the times are measured here, from sending a request to its last token)"
              % (len(rows), sched.n_slots, total, wall, total / wall, each, "on" if args.think else "off", args.n))
    return 0


def _validate_bench_args(args) -> None:
    runs = getattr(args, "runs", 1)
    if runs is None or runs < 1:
        raise YasakaniError("--runs must be 1 or more (got %r)" % (runs,))
    if not getattr(args, "edit", False):
        n = getattr(args, "n", None)
        if n is not None and n < 1:
            raise YasakaniError("--n must be 1 or more (got %r)" % (n,))


def cmd_bench(args) -> int:
    _validate_bench_args(args)
    if getattr(args, "edit", False):
        if _parallel_count(getattr(args, "concurrency", None)) >= 2:
            raise YasakaniError("--edit runs one request at a time; leave out --concurrency")
        return _bench_edit(args)
    n_tokens = 512 if args.n is None else args.n
    n = _parallel_count(getattr(args, "concurrency", None))
    if n >= 2:
        args.n = n_tokens
        return _bench_concurrent(args, n)
    prompts = _load_prompts(args.prompts_file)
    pack, eng, _fmt, runner = _open_stack(args, warm=True, allow_suppress=False)
    hooks = cli_common.hooks_from_cli_module(sys.modules[__name__])

    def _row_builder(name: str, run_no: int, u) -> dict:
        tps = u.completion_tokens / (u.gen_ms / 1000.0) if u.gen_ms > 0 else 0.0
        return dict(test=name, run=run_no, prompt_tokens=u.prompt_tokens, tokens=u.completion_tokens,
                    seconds=round(u.gen_ms / 1000.0, 3), tokens_per_s=round(tps, 1),
                    tokens_per_pass=round(u.completion_tokens / max(1, u.passes), 2))

    def _row_printer(r: dict) -> str:
        return "%-12s run %d  prompt %5d  generated %5d  %7.1f tokens/s  %.2f tokens/pass" % (
            r["test"], r["run"], r["prompt_tokens"], r["tokens"], r["tokens_per_s"], r["tokens_per_pass"])

    return cli_common.run_bench(
        args,
        eng=eng,
        runner=runner,
        prompts=prompts,
        n_tokens=n_tokens,
        row_builder=_row_builder,
        row_printer=_row_printer,
        json_payload_fn=lambda rows, mean: dict(
            version=__version__, model=pack.model_id, gpu=_gpu_lines(), tokens_per_test=n_tokens,
            runs=rows, mean_tokens_per_s=round(mean, 1),
        ),
        summary_fn=lambda rows, mean: "mean over %d run(s): %.1f tokens/s   (greedy, thinking %s, %d tokens each)" % (
            len(rows), mean, "on" if args.think else "off", n_tokens),
        hooks=hooks,
    )


def _bench_edit(args) -> int:
    """0.1.6: ``bench --edit`` runs the three edit tasks of the speed tables (yasakani/editbench.py).  Exit code 1 when a task did not
    fit the context and was skipped."""
    from . import editbench
    if args.prompts_file or args.n is not None:
        raise YasakaniError("--prompts-file and --n do not apply to --edit: each edit task has its own prompt and output limit")
    tasks = editbench.load_tasks()                     # before the long load
    pack, eng, _fmt, runner = _open_stack(args, warm=True, allow_suppress=False)
    det = getattr(args, "gpu_detected", None)
    return editbench.run_cli(
        args,
        version=__version__,
        pack=pack,
        eng=eng,
        runner=runner,
        tasks=tasks,
        gpu=det.gpu if det is not None else None,
        gpu_lines=_gpu_lines(),
    )


# ---- selfcheck --------------------------------------------------------------------------------------------------------------------
SELFCHECK_OTHER_GPU = ("the output differs from the reference for %d case(s).  The reference was made on an RTX 5090, and this GPU is not one: "
                       "on other GPUs tiny differences in the computation can make the output take another word part-way through.  So this "
                       "GPU now reads the reference output (nothing is generated), and its predictions are compared with the RTX 5090's at "
                       "the same positions:")
SELFCHECK_OTHER_SAME = ("this GPU is not an RTX 5090, on which the reference was made.  So its predictions are also compared with the RTX "
                        "5090's: it reads the reference output (nothing is generated) and they are compared at the same positions:")
SELFCHECK_PASSED = "self-check passed: this installation reproduces the reference output."
SELFCHECK_CLOSE_PASS = ("self-check passed within the tolerances: this GPU makes the same predictions as the RTX 5090, up to small "
                        "differences in the computation.  Exit code 3: only the generated output differs.")
SELFCHECK_CLOSE_FAIL = ("This is more than small differences in the computation explain.  Check the model files with yasakani verify.  When "
                        "they are fine, the engine probably does not compute correctly on this GPU: please report it on GitHub Issues with "
                        "the output of yasakani info and of this self-check.")
SELFCHECK_CONSISTENCY = ("self-consistency (every GPU, no reference): the answer of a prompt that copies its input is generated and then read "
                         "again by this GPU; generated and predicted ids must be the same, and passes of 64 positions must give the same "
                         "predictions as passes of 16, bit for bit:")
SELFCHECK_CONSISTENCY_FAIL = ("The engine computes these passes with the same sums in the same order, so they must agree exactly on any card.  "
                              "Check the model files with yasakani verify.  When they are fine, the engine probably does not compute "
                              "correctly on this GPU: please report it on GitHub Issues with the output of yasakani info and of this "
                              "self-check.")
SELFCHECK_WRITE_OTHER = ("note: this GPU is not known to be an RTX 5090.  The file will hold this GPU's output and predictions, and the "
                         "self-check on other GPUs will compare theirs with them as if they were the RTX 5090's.")


def _selfcheck_consistency(eng, fmt, rc: int) -> int:
    """0.1.4: the self-consistency check of every GPU (yasakani/selfcheck.py), after the comparison with the reference passed with
    exit code ``rc`` (0 or 3)."""
    from . import selfcheck as sc
    if not eng.supports_forced:
        print("note: the engine library cannot read a given text (no yskn_verify_nll export), so the self-consistency check is skipped.")
        return rc
    print(SELFCHECK_CONSISTENCY)
    res = sc.consistency(eng, fmt)
    for line in sc.consistency_lines(res):
        print(line)
    fails = res.failures()
    if fails:
        print("self-check FAILED: %s." % "; ".join(fails))
        print(SELFCHECK_CONSISTENCY_FAIL)
        return 1
    print("self-consistency passed.")
    return rc


SELFCHECK_PARALLEL = ("several requests at once (--parallel %d): short requests in the stream slots must give the ids each gives alone, "
                      "exactly:")


def _selfcheck_parallel(args, pack, eng, fmt, rc: int) -> int:
    """selfcheck --parallel N, after the checks of one request passed with exit code ``rc``: the start-up check of serve --parallel N,
    run now (its result is kept for serve).  Exit code 1 when the output differs, 2 when it cannot run here."""
    print(SELFCHECK_PARALLEL % getattr(args, "parallel", 0))
    sched = _start_parallel(args, pack, eng, fmt, check=False)
    if sched is None:
        print("  NOT RUN: the engine cannot serve several requests at once here (see the note above).")
        return 2
    try:
        ok = _parallel_check(args, pack, eng, fmt, sched, use_cache=False)
    finally:
        sched.close()
    if ok is None:
        print("  NOT RUN: the check could not run (see the note above).")
        return 2
    if not ok:
        print("self-check FAILED: %d requests at once gave other output than one at a time.  Please report it on GitHub Issues with the "
              "output of yasakani info and of this self-check." % sched.n_slots)
        return 1
    print("  PASS  (%d requests at once)" % sched.n_slots)
    return rc


def cmd_selfcheck(args) -> int:
    n = _parallel_count(getattr(args, "parallel", None))
    if n >= 2:
        pack, eng, fmt, runner = _open_stack(args, warm=True, parallel=n, allow_suppress=False, allow_yarn2=False)
    else:
        pack, eng, fmt, runner = _open_stack(args, warm=True, allow_suppress=False, allow_yarn2=False)
    try:
        rc = _selfcheck_one(args, pack, eng, fmt)
        if n >= 2 and not args.write and rc in (0, 3):
            rc = _selfcheck_parallel(args, pack, eng, fmt, rc)
        return rc
    finally:
        eng.close()


def _selfcheck_one(args, pack, eng, fmt) -> int:
    """The checks of one request (as up to 0.1.6)."""
    from . import selfcheck as sc
    got = sc.run(eng, fmt)
    if args.write:
        det = getattr(args, "gpu_detected", None)
        if det is None or not det.tested:
            print(SELFCHECK_WRITE_OTHER)
        arch = "gemma4" if getattr(pack, "is_gemma4", False) else ("inkling2" if getattr(pack, "is_hf_inkling2", False) else "qwen35")
        rec = sc.reference_record(eng, got, pack.model_id, __version__, gpu=det.gpu.name if det is not None and det.gpu else None,
                                  architecture=arch)
        Path(args.write).write_text(sc.dumps(rec) + "\n", encoding="utf-8")
        print("wrote %d reference record(s) to %s" % (len(got), args.write))
        return 0
    ref_path = Path(args.reference) if args.reference else pack.root / "selfcheck.json"
    if not ref_path.is_file():
        print("no reference file (%s).  Download selfcheck.json next to the model files, or pass --reference FILE." % ref_path)
        return 2
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    if ref.get("format") not in sc.SUPPORTED_FORMATS:
        print("the reference file has an unknown format (%r)" % ref.get("format"))
        return 2
    det = getattr(args, "gpu_detected", None)
    other = det is not None and det.untested           # a GPU that is known and is not the RTX 5090
    ref_nums = re.findall(r"\d+", str(ref.get("yasakani") or ""))
    pre050 = bool(ref_nums) and tuple(int(x) for x in ref_nums[:3]) < (0, 5, 0)
    tol_ok = other or (pre050 and len(sc.full_data(ref)) >= len(got) and eng.supports_forced)
    want = {c["name"]: c for c in ref.get("cases", [])}
    bad = differs = 0
    for g in got:
        w = want.get(g["name"])
        if w is None:
            print("  %-14s not in the reference file" % g["name"])
            bad += 1
        elif w["prompt_sha256"] != g["prompt_sha256"]:
            print("  %-14s FAIL  the prompt ids differ (tokenizer or chat template files are not the reference ones)" % g["name"])
            bad += 1
        elif w["sha256"] != g["sha256"] or w["tokens"] != g["tokens"]:
            n = next((i for i, (a, b) in enumerate(zip(w["head"], g["head"])) if a != b), None)
            print("  %-14s %s  the output differs%s" % (g["name"], "DIFF" if tol_ok else "FAIL",
                                                        "" if n is None else " (first different token: #%d)" % (n + 1)))
            differs += 1
        else:
            print("  %-14s PASS  (%d tokens)" % (g["name"], g["tokens"]))
    if bad or (differs and not tol_ok):
        print("self-check FAILED for %d case(s)." % (bad + differs))
        return 1
    if (not other and not (differs and pre050)) or (not differs and (len(sc.full_data(ref)) < len(got) or not eng.supports_forced)):
        print(SELFCHECK_PASSED)                         # the RTX 5090 (or an unknown GPU): the same output; as before 0.1.4
        return _selfcheck_consistency(eng, fmt, 0)
    # 0.1.4: on a GPU other than the RTX 5090 (or pre-0.5.0 reference under 0.5.0 RotG4 KV) teacher forcing decides
    if other:
        print(SELFCHECK_OTHER_GPU % differs if differs else SELFCHECK_OTHER_SAME)
    else:
        print("note: %d case(s) differed from this pre-0.5.0 reference; checking teacher-forced predictions under the 0.5.0 RotG4 KV cache." % differs)
    res = sc.close_check(eng, got, ref)
    for line in sc.close_lines(res):
        print(line)
    fails = res.failures(sc.thresholds_to_tolerance(ref.get("thresholds")) if isinstance(ref.get("thresholds"), dict) else None)
    if not fails:
        print(SELFCHECK_CLOSE_PASS if differs else SELFCHECK_PASSED)
        return _selfcheck_consistency(eng, fmt, 3 if differs else 0)
    print("self-check FAILED: %s." % "; ".join(fails))
    print(SELFCHECK_CLOSE_FAIL)
    return 1


# ---- Qwen4-35B-A3B dispatch (lazy PEP 562 compatibility exports to yasakani/qwen4_cli.py) -----------------------------------------
_LEGACY_QWEN4_EXPORTS = {
    "QWEN4_SELFCHECK_FORMAT": "SELFCHECK_FORMAT",
    "QWEN4_SELFCHECK_CASES": "SELFCHECK_CASES",
    "QWEN4_CHAT_HELP": "CHAT_HELP",
    "_QWEN4_COMMANDS": "COMMANDS",
    "_qwen4_ple_mode": "ple_mode",
    "_qwen4_kv_mode": "kv_mode",
    "_qwen4_draft_policy": "draft_policy",
    "_qwen4_folder_meta": "folder_meta",
    "_resolve_q4_file": "resolve_q4_file",
    "_qwen4_resolve_files": "resolve_files",
    "_qwen4_drafter_key": "drafter_key",
    "_qwen4_vision_key": "vision_key",
    "_qwen4_loop_options": "loop_options",
    "_qwen4_plan": "plan",
    "_qwen4_open_stack": "open_stack",
    "_parse_sha256sums": "parse_sha256sums",
    "_qwen4_cmd_info": "cmd_info",
    "_qwen4_cmd_verify": "cmd_verify",
    "_qwen4_cmd_serve": "cmd_serve",
    "_qwen4_setup_conv_cache": "setup_conv_cache",
    "_qwen4_cmd_chat": "cmd_chat",
    "_qwen4_cmd_bench": "cmd_bench",
    "_qwen4_cmd_selfcheck": "cmd_selfcheck",
    "_qwen4_cmd_report": "cmd_report",
}


def __getattr__(name: str):
    target = _LEGACY_QWEN4_EXPORTS.get(name)
    if target is not None:
        from . import qwen4_cli
        return getattr(qwen4_cli, target)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _qwen4_command(args):
    """The Qwen4-35B-A3B command when the model folder is a Qwen4 folder (``is_qwen4_folder``), else None."""
    names = {cmd_info: "info", cmd_verify: "verify", cmd_selfcheck: "selfcheck", cmd_chat: "chat", cmd_serve: "serve", cmd_bench: "bench",
             cmd_report: "report"}
    name = names.get(getattr(args, "func", None))
    if name is None:
        return None
    from . import qwen4_cli
    return qwen4_cli.dispatch(name, args)


# ---- entry point ------------------------------------------------------------------------------------------------------------------
def _inkling2_command(args):
    """The command of yasakani/inkling2_cli.py when the model folder is an Inkling-2 folder ("architecture": "inkling2" in its
    yasakani.json), else None (the Qwen3.8 commands above, unchanged)."""
    names = {cmd_info: "info", cmd_verify: "verify", cmd_selfcheck: "selfcheck", cmd_chat: "chat", cmd_serve: "serve", cmd_bench: "bench",
             cmd_report: "report"}
    name = names.get(getattr(args, "func", None))
    if name is None:
        return None
    from .inkling2_cli import dispatch
    return dispatch(name, args)


def cmd_serve_clef(args) -> int:
    from types import SimpleNamespace
    from .server import ServerConfig

    cli_common.validate_serve_args(args)
    path = Path(args.checkpoint)
    if not (path / "model.safetensors.index.json").is_file():
        raise YasakaniError("serve-clef requires the full Clef-2 checkpoint, including model.safetensors.index.json")
    try:
        from safetensors import SafetensorError
        from .clef import ClefAdapter
        from .clef_checkpoint import ClefCheckpoint
        from .qwen4_tokenizer import Qwen4Tokenizer
    except ImportError as ex:
        raise YasakaniError(f"serve-clef requires yasakani[clef-full]: {ex}") from ex
    cfg = ServerConfig(host=args.host, port=args.port, api_key=args.api_key, model_id="Cloudflare/clef-2")
    cfg.decisions_only = True

    def setup(_state, cfg, base):
        try:
            tokenizer = Qwen4Tokenizer(path / "tiktoken.model")
            cfg.clef_adapter = ClefAdapter(path)
            engine = ClefCheckpoint(path, args.device)
        except (OSError, ValueError, KeyError, RuntimeError, SafetensorError) as ex:
            raise YasakaniError(f"cannot load Clef-2 checkpoint: {ex}") from ex
        runner = SimpleNamespace(engine=engine, tok=tokenizer)
        return None, runner, None, [f"ready: Clef-2 BF16 decisions at {base}/v1/systemone"]

    return cli_common.run_serve(args, cfg, setup, hooks=cli_common.hooks_from_cli_module(sys.modules[__name__]))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="yasakani", description="Run Qwen3.8-27B locally on one NVIDIA RTX GPU with the YASAKANI engine "
                                                           "(tested on the RTX 5090 under Windows).")
    ap.add_argument("--version", action="version", version="yasakani " + __version__ + (" (%s)" % BUILD_NOTE if BUILD_NOTE else ""))
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="{info,serve,chat,bench,selfcheck,verify,update,report}")

    sp = sub.add_parser("info", help="check this computer, the engine library and (with --model-dir) a model folder")
    _add_model_dir_args(sp)
    sp.add_argument("--dll")
    _add_qwen4_args(sp)
    sp.set_defaults(func=cmd_info)

    sp = sub.add_parser("verify", help="check the model files against the checksums listed in yasakani.json")
    _add_model_dir_args(sp)
    sp.set_defaults(func=cmd_verify)

    sp = sub.add_parser("serve-clef", help="serve text decisions from a full local Cloudflare/clef-2 checkpoint")
    sp.add_argument("--checkpoint", required=True, metavar="DIR", help="original BF16 checkpoint and joint head")
    sp.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="text backbone device (default: cpu)")
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=DEFAULT_PORT)
    sp.add_argument("--api-key", default=os.environ.get("YASAKANI_API_KEY"))
    sp.set_defaults(func=cmd_serve_clef)

    sp = sub.add_parser("serve", help="start the OpenAI-compatible server")
    _add_engine_args(sp)
    _add_suppress_args(sp)
    _add_opencc_args(sp)
    _add_yarn2_args(sp)
    _add_loop_args(sp)
    _add_steer_args(sp)
    sp.add_argument("--host", default="127.0.0.1", help="address to listen on (default 127.0.0.1: this computer only)")
    sp.add_argument("--port", type=int, default=DEFAULT_PORT)
    sp.add_argument("--api-key", default=os.environ.get("YASAKANI_API_KEY"), help="require this key (or set YASAKANI_API_KEY); needed for any non-local --host")
    sp.add_argument("--default-max-tokens", type=int, default=32768, help="answer limit when a request does not give one")
    sp.add_argument("--max-tokens-cap", type=int, default=None, help="upper limit for any request")
    sp.add_argument("--seed", type=int, default=None,
                    help="fixed default seed when a request omits 'seed' (overrides --seed0 auto-increment; default: $YASAKANI_SEED)")
    sp.add_argument("--no-warmup", action="store_true", help="skip the short warm-up run at start")
    sp.add_argument("--prefix-cache-mb", type=int, default=512, metavar="MB",
                    help="host-RAM limit (MiB) for the LRU conversation prefix metadata index (default 512; 0 disables)")
    sp.add_argument("--parallel", type=int, default=None, metavar="N",
                    help="experimental: generate up to N requests at once (default 1, or $YASAKANI_PARALLEL).  Every request has a "
                         "context of its own, all of the same length, chosen from the free GPU memory unless --max-ctx gives it; at "
                         "the first start with an engine library, GPU and driver, a short check compares N requests at once with one "
                         "at a time")
    sp.add_argument("--max-queue", type=int, default=DEFAULT_MAX_QUEUE, metavar="Q",
                    help="with --parallel: requests that may wait for a free stream (default %d); more are answered 503 with "
                         "Retry-After" % DEFAULT_MAX_QUEUE)
    sp.add_argument("--keep-turn", default=None, metavar="auto|off|SECONDS",
                    help="with --parallel: after an answer with tool calls, how long the request's place (its stream) is kept for "
                         "the next turn with the tool results, which then continues it instead of reading the conversation again. "
                         "auto (the default, or $YASAKANI_KEEP_TURN): about as long as reading the conversation again takes, "
                         "from 1 to 30 seconds; off: not kept")
    sp.add_argument("--max-wait", default=None, metavar="auto|SECONDS",
                    help="with --parallel: the longest a new request waits for next turns (places kept that way, and next turns "
                         "that came after it and are read first); then it takes the next kept place, and that conversation's next turn "
                         "reads it again.  auto (the default, or $YASAKANI_MAX_WAIT): as long as reading the kept conversation again "
                         "takes, and 0.25 seconds.  Only the time in which next turns alone stood in its way counts")
    sp.add_argument("--clef-adapter", metavar="DIR",
                    help="Qwen4: use a local Clef-2 joint head for text /v1/systemone requests (requires yasakani[clef])")
    sp.add_argument("--conv-cache-mib", type=int, default=None, metavar="MIB",
                    help="host memory (pinned) that keeps conversations of 1024 tokens or more when another request takes the "
                         "engine, so that their next turn continues them (restored bit for bit) instead of reading them again; "
                         "the conversation kept longest ago is dropped first.  One option for every engine: Qwen3.8 with "
                         "--parallel 2 or more (experimental) keeps the conversations that lose their place (32K tokens: about "
                         "0.8 GiB); Qwen4-35B-A3B, one request at a time, keeps the conversation in the engine when a request "
                         "for another one comes (32K tokens: about 0.25 GiB).  An engine gets it by keeping the contract of "
                         "yasakani.conv_cache.  0 (the default, or $YASAKANI_CONV_CACHE_MIB): off")
    _add_parallel_hidden(sp)
    _add_vision_args(sp)
    sp.set_defaults(func=cmd_serve)

    sp = sub.add_parser("chat", help="talk to the model in the terminal")
    _add_engine_args(sp)
    _add_suppress_args(sp)
    _add_opencc_args(sp)
    _add_yarn2_args(sp)
    _add_loop_args(sp)
    _add_steer_args(sp)
    sp.add_argument("--system", help="system prompt")
    sp.add_argument("--max-tokens", type=int, default=32768)
    sp.add_argument("--temperature", type=float, default=None, help="default: the model's (1.0 for Qwen3.8 and Inkling-2, 0.0 for Qwen4)")
    sp.add_argument("--top-p", type=float, default=None, help="default: the model's (0.95 for Qwen3.8, 1.0 for Inkling-2)")
    sp.add_argument("--top-k", type=int, default=None, help="default: the model's (20 for Qwen3.8, off for Inkling-2)")
    sp.add_argument("--ask", default=None, metavar="QUESTION",
                    help="Inkling-2 models: ask this one question, print the answer and end")
    sp.add_argument("--seed", type=int, default=None, help="fixed seed (same seed and prompt give the same answer)")
    sp.add_argument("--no-think", action="store_true", help="answer without a thinking phase")
    sp.add_argument("--effort", choices=("off", "none", "minimal", "low", "medium", "high", "xhigh", "max"),
                    help="how long the model thinks (Qwen3.8: low/medium/high/xhigh; Inkling-2: none..max; Qwen4: off..max)")
    sp.add_argument("--hide-thinking", action="store_true", help="do not print the thinking")
    sp.add_argument("--no-loop-guard", action="store_true")
    sp.add_argument("--image", action="append", default=None, metavar="PATH",
                    help="an image file for the first message (repeatable: the images go first, in the order given, then the "
                         "text); /image PATH in the chat adds one to the next message.  Converted Inkling-2 Mini folders only")
    _add_ink2_vision_args(sp)
    sp.add_argument("--vision-cache", default=None, help="folder to keep image features in (default: none)")
    sp.set_defaults(func=cmd_chat)

    sp = sub.add_parser("selfcheck", help="run a few fixed greedy prompts and compare the output with the reference file "
                                          "(exit code 0 same, 1 different, 2 no reference, 3 on a GPU other than the RTX 5090: the output "
                                          "differs, but the GPU's predictions on the reference output are within the tolerances; on "
                                          "such a GPU these predictions are checked also when the output is the same).  Every GPU then "
                                          "also checks that its own predictions agree with what it generated (exit code 1 if not)")
    _add_engine_args(sp)
    sp.add_argument("--reference", help="reference file (default: selfcheck.json in the model folder)")
    sp.add_argument("--write", metavar="FILE", help="write a new reference file instead of checking (for people who publish a model folder)")
    sp.add_argument("--parallel", type=int, default=None, metavar="N",
                    help="experimental: then also check that N requests at once (serve --parallel N) give the same output as one at "
                         "a time (exit code 1 if not, 2 if this engine cannot serve several requests at once)")
    _add_parallel_hidden(sp)
    sp.set_defaults(func=cmd_selfcheck)

    sp = sub.add_parser("bench", help="measure generation speed (greedy; fixed length, or with --edit the edit tasks of the speed tables; "
                                      "--edit --think samples)")
    _add_engine_args(sp)
    _add_yarn2_args(sp)
    _add_loop_args(sp)
    _add_steer_args(sp)
    sp.add_argument("--edit", action="store_true",
                    help="run the 3 edit tasks of the speed tables in the README (code edit, JSONL edit, long JSONL edit) until the model "
                         "ends its answer; prints tokens, seconds, tok/s, tokens per pass, wide copy passes and whether each answer is "
                         "the expected one")
    sp.add_argument("--prompts-file", help="JSON list of prompts (strings or {\"name\", \"prompt\"}) or a text file with one prompt per line")
    sp.add_argument("--n", type=int, default=None, help="tokens to generate per test (default 512; not with --edit)")
    sp.add_argument("--runs", type=int, default=1, help="repeats per test")
    sp.add_argument("--think", action="store_true",
                    help="let the model think first (default: answer directly).  With --edit: temperature 1.0 (seeds from --seed0) and "
                         "an output limit of 32768 tokens for every task, so tok/s varies from run to run")
    sp.add_argument("--json", action="store_true", help="print the result as JSON")
    sp.add_argument("--concurrency", type=int, default=None, metavar="N",
                    help="experimental: send the requests (the prompts x --runs) N at a time, as to serve --parallel N, and report "
                         "the tokens per second of all of them together")
    _add_parallel_hidden(sp)
    sp.set_defaults(func=cmd_bench)

    sp = sub.add_parser("update", help="look for a newer release on GitHub (the only command that contacts the network).  In a folder "
                                       "set up by the quickstart its launcher does the update; otherwise the steps are printed")
    sp.add_argument("--check", action="store_true", help="only print the installed and the latest version")
    sp.add_argument("--yes", action="store_true", help="in a quickstart folder: update without asking")
    sp.set_defaults(func=cmd_update)
    sp = sub.add_parser("report", help="check the wide copy passes on this GPU and print a report to paste on GitHub "
                                       "(GPU, driver, versions, the check, the edit tasks with wide passes off / checked / all, the "
                                       "self-check); about 1.5 minutes on the RTX 5090, longer on other cards")
    _add_model_dir_args(sp)
    sp.add_argument("--dll", help="path of yskn.dll (default: $YASAKANI_DLL, or the bin folder next to the package)")
    sp.add_argument("--max-ctx", type=int, default=None, help="context length in tokens (default: as for serve)")
    sp.add_argument("--device", type=int, default=0, help="the GPU to use, numbered as in `yasakani info` and nvidia-smi (default 0)")
    sp.add_argument("--rounds", type=int, default=1, help="times each column of the edit table is run, in the order off, checked, all, "
                                                         "all, checked, off (default 1: two runs per column)")
    sp.add_argument("--no-bench", action="store_true", help="leave out the edit tasks (the check and the self-check only)")
    sp.add_argument("--no-selfcheck", action="store_true", help="leave out the self-check")
    sp.add_argument("--json", action="store_true", help="print the result as JSON instead of Markdown")
    sp.add_argument("--out", metavar="FILE", help="also write the report to FILE")
    sp.set_defaults(func=cmd_report, seed0=1, wide="on", wide_recheck=True)
    return ap


def cmd_update(args) -> int:
    from .update import cmd_update as run
    return run(args)


def cmd_report(args) -> int:
    from .report import run_report
    return run_report(args)


def _add_parallel_hidden(sp: argparse.ArgumentParser) -> None:
    """Options for tests of several requests at once (not in the help)."""
    sp.add_argument("--parallel-rows", type=int, default=16, help=argparse.SUPPRESS)        # rows of one pass at most (1..16)
    sp.add_argument("--no-slot-reuse", action="store_true", help=argparse.SUPPRESS)         # finished conversations do not keep their KV
    sp.add_argument("--parallel-check", choices=("auto", "always", "off"), default="auto", help=argparse.SUPPRESS)


def main(argv: Optional[Sequence[str]] = None) -> int:
    _fix_console()
    pci_bus_order()                              # 0.1.5: --device N is nvidia-smi's GPU N; set before anything can start CUDA
    args = build_parser().parse_args(argv)
    try:
        if getattr(args, "model_dir_pos", None) is not None or getattr(args, "model_dir", None) is not None:
            d = _effective_model_dir(args)
            if d:
                args.model_dir = d
        func = _inkling2_command(args) or _qwen4_command(args) or args.func
        return int(func(args) or 0)
    except YasakaniError as ex:
        _say("error: %s" % ex)
        return 1
    except KeyboardInterrupt:
        return 130
