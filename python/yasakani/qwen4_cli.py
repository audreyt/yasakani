# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""The commands info, verify, selfcheck, chat, serve and bench for a Qwen4-35B-A3B model folder (``qwen4_moe``).

``yasakani/cli.py`` sends commands here when :func:`yasakani.runtime.is_qwen4_folder` recognizes the model folder, and
re-exports the historical ``_qwen4_*`` / ``QWEN4_*`` / ``_parse_sha256sums`` / ``_resolve_q4_file`` helpers so existing
callers and unit tests stay 100% backward compatible.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
from pathlib import Path
from typing import List, Optional

from . import cli_common
from ._native import YasakaniError

SELFCHECK_FORMAT = "yasakani-qwen4-selfcheck-v1"
SELFCHECK_CASES = (
    ("short-answer", [{"role": "user", "content": "What is 2 + 2? Answer in one short sentence."}], {"enable_thinking": False}, 32),
    ("thinking", [{"role": "user", "content": "Compute 17 * 23 step by step."}], {"reasoning_effort": "low"}, 32),
    ("plain-text", [{"role": "user", "content": "List the first five prime numbers."}], {"enable_thinking": False}, 32),
)
CHAT_HELP = """commands:  /exit  quit      /reset  forget the conversation      /think on|off  thinking on or off (default on)
           /effort off|low|medium|high|xhigh  how long the model thinks      /image PATH|clear  attach or clear images
           /help  this text      Ctrl+C while it writes: stop"""

QWEN4_SELFCHECK_FORMAT = SELFCHECK_FORMAT
QWEN4_SELFCHECK_CASES = SELFCHECK_CASES
QWEN4_CHAT_HELP = CHAT_HELP


def _hooks() -> cli_common.RuntimeHooks:
    """Resolve live ``yasakani.cli`` hooks lazily without circular imports."""
    return cli_common.hooks_from_cli_module()


def _resolve(cli_name: str, local_val):
    return cli_common.resolve_cli_override(cli_name, local_val)


# ---- option & file resolution ----------------------------------------------------------------------------------------------------
def ple_mode(args) -> str:
    raw = getattr(args, "ple_mode", None)
    if raw is None:
        raw = (os.environ.get("YASAKANI_Q4_PLE_MODE") or "").strip() or "auto"
    val = str(raw).strip().lower()
    if val not in ("auto", "fp8_pinned", "q4_pinned", "mmap", "vram"):
        raise YasakaniError("--ple-mode (or YASAKANI_Q4_PLE_MODE) must be one of auto, fp8_pinned, q4_pinned, mmap, vram (got %r)" % raw)
    return val


def kv_mode(args) -> str:
    raw = getattr(args, "kv_mode", None)
    if raw is None:
        raw = (os.environ.get("YASAKANI_Q4_KV_MODE") or "").strip() or "rotg4"
    val = str(raw).strip().lower()
    if val not in ("rotg4", "bf16"):
        raise YasakaniError("--kv-mode (or YASAKANI_Q4_KV_MODE) must be one of rotg4, bf16 (got %r)" % raw)
    return val


def draft_policy(args) -> str:
    cli_draft = _hooks().cli_mod._draft_mode_of(args)
    if cli_draft is not None:
        return cli_draft
    raw = (os.environ.get("YASAKANI_DRAFT") or "").strip().lower()
    if not raw:
        return "auto"
    if raw not in ("auto", "on", "off"):
        raise YasakaniError("--draft (or YASAKANI_DRAFT) must be auto, on, or off (got %r)" % raw)
    return raw


def vram_budget_mib(args) -> int:
    raw = getattr(args, "vram_budget_mib", None)
    if raw is None:
        raw = os.environ.get("YASAKANI_VRAM_BUDGET_MIB", "0")
    try:
        return cli_common.parse_vram_budget_mib(raw)
    except ValueError as ex:
        raise YasakaniError(str(ex)) from ex


def _vram_budget_gap_mib() -> int:
    from .qwen4_gpu_plan import Qwen4PlanError

    raw = os.environ.get("YASAKANI_VRAM_BUDGET_GAP_MIB", "512")
    if not (raw.isascii() and raw.isdecimal() and len(raw) <= 10 and 0 <= int(raw) <= 4096):
        raise Qwen4PlanError("YASAKANI_VRAM_BUDGET_GAP_MIB must be an integer 0..4096")
    return int(raw)


def folder_meta(root: Path) -> dict:
    mf = root / "yasakani.json"
    if not mf.is_file():
        return {}
    try:
        data = json.loads(mf.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, UnicodeDecodeError, ValueError) as ex:
        raise YasakaniError("cannot read %s: %s" % (mf, ex)) from ex


def resolve_q4_file(root: Path, raw: object) -> Optional[Path]:
    """Resolve a Qwen4 sidecar path from ``yasakani.json`` (including relative paths like ``../../qwen4_shared/...``)."""
    if not raw:
        return None
    s = str(raw).strip()
    if not s:
        return None
    p = Path(s)
    cand = p if p.is_absolute() else (root / p)
    try:
        cand = cand.resolve()
    except OSError:
        pass
    return cand if cand.is_file() else None


def resolve_files(root: Path, meta: dict, args) -> dict:
    from .qwen4_gpu_plan import is_v2_qwen4_weights_name
    from .qwen4_native import (
        QWEN4_CONTAINER_MAGICS,
        is_qwen4_dflash2_file,
        is_qwen4_vision_file,
        is_qwen4_weights_file,
        read_file_magic,
    )

    h = _hooks()
    c = h.cli_mod
    _resolve_file = _resolve("_resolve_q4_file", resolve_q4_file)
    _draft_pol = _resolve("_qwen4_draft_policy", draft_policy)

    def _w_sort_key(p: Path):
        return (
            0 if is_v2_qwen4_weights_name(p.name) else 1,
            0 if p.suffix.lower() == ".yskn" else 1,
            p.name.lower(),
        )

    files = meta.get("files") if isinstance(meta.get("files"), dict) else {}
    containers = sorted(
        (p for p in root.iterdir() if p.is_file() and p.suffix.lower() in (".yskn", ".yq4")),
        key=_w_sort_key,
    ) if root.is_dir() else []

    explicit_weights = getattr(args, "weights", None)
    weights = _resolve_file(root, explicit_weights) if explicit_weights else None
    if weights is None:
        weights = _resolve_file(root, files.get("weights"))
        if weights is not None and not is_v2_qwen4_weights_name(weights.name):
            # When a v2 container (*-v2.yskn) coexists alongside a legacy v1 file in the same folder,
            # automatically prefer v2 without breaking legacy v1-only folders.
            v2_sib = weights.with_name(f"{weights.stem}-v2{weights.suffix}")
            if v2_sib.is_file() and read_file_magic(v2_sib, 4) in QWEN4_CONTAINER_MAGICS:
                weights = v2_sib
    weight_cands: List[Path] = []
    if weights is None:
        # Pass 1: binary magic header match (`YQK4` / `YQ4\0`) across both `.yskn` and `.yq4` (v2 preferred over v1).
        weight_cands = [p for p in containers if read_file_magic(p, 4) in QWEN4_CONTAINER_MAGICS]
        if weight_cands:
            weights = weight_cands[0]
    if weights is None:
        # Pass 2: backward-compatible `.yq4` filename scan (for dummy/mock `.yq4` files without binary headers).
        weight_cands = [
            p for p in containers
            if p.suffix.lower() == ".yq4" and is_qwen4_weights_file(p, allow_yq4_ext=True)
        ]
        if weight_cands:
            weights = weight_cands[0]
    if len(weight_cands) > 1:
        h.say("note: multiple Qwen4 weight files found in %s (%s); using %s "
              "(set \"files\": {\"weights\": \"...\"} in yasakani.json or keep one weight file to choose another)"
              % (root, ", ".join(p.name for p in weight_cands), weights.name))

    shared_dirs: List[Path] = []
    try:
        abs_root = root.resolve()
    except OSError:
        abs_root = root
    for cand_sd in (abs_root.parent / "qwen4_shared", abs_root.parent.parent / "qwen4_shared"):
        if cand_sd.is_dir() and cand_sd not in shared_dirs:
            shared_dirs.append(cand_sd)
    shared_containers: List[Path] = []
    for sd in shared_dirs:
        shared_containers.extend(
            sorted(p for p in sd.iterdir() if p.is_file() and p.suffix.lower() in (".yskn", ".yq4"))
        )

    ple_by_suffix: dict = {}
    for key, suf in (("ple8", ".ple8"), ("ple4", ".ple4")):
        cand = _resolve_file(root, files.get(key))
        if cand is not None:
            ple_by_suffix[suf] = cand
    cand_ple = _resolve_file(root, files.get("ple"))
    if cand_ple is not None:
        ple_by_suffix.setdefault(cand_ple.suffix.lower() or ".ple8", cand_ple)
    for suf in (".ple8", ".ple4"):
        if suf not in ple_by_suffix:
            found = sorted(root.glob("*" + suf))
            if found:
                ple_by_suffix[suf] = found[0]
            else:
                for sd in shared_dirs:
                    s_found = sorted(sd.glob("*" + suf))
                    if s_found:
                        ple_by_suffix[suf] = s_found[0]
                        break

    cli_draft = c._draft_mode_of(args)
    cli_dflash2 = getattr(args, "dflash2", None)
    if cli_draft == "off" and cli_dflash2:
        raise YasakaniError("cannot combine --draft off / --no-draft with --dflash2")
    pol = _draft_pol(args)
    draft_path: Optional[Path] = None
    if pol != "off":
        explicit_draft = cli_dflash2 or (os.environ.get("YASAKANI_Q4_DFLASH2") or "").strip() or None
        if explicit_draft:
            draft_path = Path(explicit_draft)
            if not draft_path.is_file():
                raise YasakaniError("DFlash2 drafter file not found: %s" % draft_path)
        else:
            cand_draft = _resolve_file(root, files.get("draft"))
            if cand_draft is not None:
                draft_path = cand_draft
            if draft_path is None:
                for p in list(containers) + shared_containers:
                    if is_qwen4_dflash2_file(p):
                        draft_path = p
                        break
        if pol == "on" and draft_path is None:
            raise YasakaniError("Qwen4 --draft on requires a DFlash2 drafter file (--dflash2 or in the model folder)")

    cli_vision = getattr(args, "vision", None)
    cli_vision_file = getattr(args, "vision_file", None)
    if cli_vision == "off" and cli_vision_file:
        raise YasakaniError("cannot combine --vision off with --vision-file")
    vision_path: Optional[Path] = None
    if cli_vision != "off":
        explicit_vision = cli_vision_file or (os.environ.get("YASAKANI_Q4_VISION_FILE") or "").strip() or None
        if explicit_vision:
            vision_path = Path(explicit_vision)
            if not vision_path.is_file():
                raise YasakaniError("Qwen4 vision sidecar not found: %s" % vision_path)
        else:
            cand_vision = _resolve_file(root, files.get("vision"))
            if cand_vision is not None:
                vision_path = cand_vision
            if vision_path is None:
                for p in list(containers) + shared_containers:
                    if is_qwen4_vision_file(p):
                        vision_path = p
                        break

    tok_path = _resolve_file(root, files.get("tokenizer"))
    if tok_path is None and not (root / "tiktoken.model").is_file():
        for sd in shared_dirs:
            cand_tok = sd / "tiktoken.model"
            if cand_tok.is_file():
                tok_path = cand_tok
                break

    return {
        "root": root,
        "meta": meta,
        "model_id": str(meta.get("model_id") or root.name or "qwen4-35b-a3b"),
        "profile": meta.get("profile"),
        "max_ctx": int(meta.get("max_ctx") or 1048576),
        "sha256": dict(meta.get("sha256") or {}),
        "weights": weights,
        "ple_by_suffix": ple_by_suffix,
        "draft": draft_path,
        "vision": vision_path,
        "tokenizer": tok_path,
    }


def drafter_key(draft_path: Optional[Path]) -> str:
    if draft_path is None or not draft_path.is_file():
        return "off"
    low = draft_path.name.lower()
    if "q8" in low:
        return "dflash2_q8"
    if "mxfp8" in low:
        return "dflash2_mxfp8"
    if "k8" in low:
        return "dflash2_k8"
    sz_mib = draft_path.stat().st_size / (1024.0 * 1024.0)
    if sz_mib <= 280.0:
        return "dflash2_k8"
    if sz_mib <= 520.0:
        return "dflash2_q8"
    return "dflash2"


def vision_key(vision_path: Optional[Path]) -> str:
    if vision_path is None or not vision_path.is_file():
        return "off"
    low = vision_path.name.lower()
    if "mxfp8" in low:
        return "mxfp8"
    if "q8" in low:
        return "q8"
    sz_mib = vision_path.stat().st_size / (1024.0 * 1024.0)
    if sz_mib >= 650.0:
        return "bf16"
    return "q8"


def loop_options(args, *, allow_env: bool = True):
    """Resolve Qwen4 ``--loop`` / ``--loop-omega`` / ``--loop-adapter`` (default omega = 0.0 for Qwen4)."""
    la = _hooks().cli_mod.loop_adapter
    passes = la.parse_loop_passes(getattr(args, "loop", None), env=allow_env)
    omega = la.parse_loop_omega(getattr(args, "loop_omega", None), passes, env=allow_env, arch="qwen4")
    think_only = not bool(getattr(args, "loop_all_tokens", False))
    adapter_arg = getattr(args, "loop_adapter", None)
    return passes, omega, think_only, adapter_arg


# ---- planning & stack open -------------------------------------------------------------------------------------------------------
def plan(info: dict, args, det=None):
    from . import qwen4_gpu_plan as qplan

    h = _hooks()
    budget = vram_budget_mib(args)
    cur_ple_mode = _resolve("_qwen4_ple_mode", ple_mode)(args)
    cur_kv_mode = _resolve("_qwen4_kv_mode", kv_mode)(args)
    loop_passes, _, _, _ = _resolve("_qwen4_loop_options", loop_options)(args, allow_env=(getattr(args, "cmd", None) != "info"))
    if det is None:
        req_dev = getattr(args, "device", 0) or 0
        tp_pair = h.gpus_mod.tp_multi_gpu()
        det_dev = tp_pair[0] if (tp_pair is not None and req_dev == 0) else req_dev
        det = h.gpus_mod.detect(det_dev)
    g = det.worst()
    vram_total = g.total_mib if g is not None else None
    vram_free = g.free_mib if g is not None else None
    weights: Optional[Path] = info["weights"]
    weights_bytes = weights.stat().st_size if (weights is not None and weights.is_file()) else None
    avail_ple = [p.name for p in info["ple_by_suffix"].values()] or None
    req_ctx = getattr(args, "max_ctx", None)
    df_key = _resolve("_qwen4_drafter_key", drafter_key)(info["draft"])
    cur_draft_policy = _resolve("_qwen4_draft_policy", draft_policy)(args)
    df_name = info["draft"].name if info.get("draft") is not None else df_key
    host_request = getattr(args, "host_expert_layers", "off")
    measured_free = vram_free
    capped = bool(budget and measured_free is not None and budget < measured_free)
    if budget and os.environ.get("YASAKANI_VRAM_BUDGET_STRICT") == "1" and not capped:
        raise qplan.Qwen4PlanError(
            f"VRAM budget strict: capped=no (budget {budget} MiB, measured free {measured_free} MiB); "
            "comparable runs require measured free VRAM above the budget")
    cuda_gap = None
    if capped:
        # A fixed adjustment INSIDE the cap makes runs independent of real CUDA gap jitter.
        cuda_gap = _vram_budget_gap_mib()
    elif host_request == "auto" and "YSKN_Q4_HOST_EXPERT_LAYERS" not in os.environ and g is not None and vram_free is not None:
        # Without an actual cap, retain the real nvidia-smi/CUDA difference.
        cuda_free = qplan.cuda_free_mib(g)
        if cuda_free is not None:
            cuda_gap = max(0, int(vram_free) - int(cuda_free))
    if budget and vram_free is not None:
        vram_free = min(vram_free, budget)
    cur_plan = qplan.plan_qwen4_auto_draft(
        cli_draft=cur_draft_policy,
        draft_name=df_name,
        vram_total_mib=vram_total,
        vram_free_mib=vram_free,
        profile=info["profile"],
        weights_bytes=weights_bytes,
        max_ctx=req_ctx,
        kv_mode=cur_kv_mode,
        ple_mode=cur_ple_mode,
        drafter=df_key,
        vision=_resolve("_qwen4_vision_key", vision_key)(info["vision"]),
        vision_auto_unload=True,
        available_ple_files=avail_ple,
        gpu=g,
        loop_passes=loop_passes,
        weights_path=weights,
        host_expert_layers=host_request,
        _host_expert_ctx_cap=info["max_ctx"],
        host_expert_cuda_gap_mib=cuda_gap,
        expert_cache=getattr(args, "expert_cache", "off"),
    )
    if budget and measured_free is not None:
        gap_source = "constant" if capped else ("measured" if cuda_gap is not None else "default")
        gap = cuda_gap if cuda_gap is not None else qplan.GAP_MIB
        if capped:
            cur_plan.notes[:] = [f"host expert layers: using {gap} MiB nvidia-smi/CUDA gap (VRAM budget constant)"
                                 if n.startswith("host expert layers: CUDA reports") else n for n in cur_plan.notes]
        cur_plan.notes.append(
            f"VRAM budget: {budget} MiB (measured free {measured_free} MiB, "
            f"capped={'yes' if capped else 'no'}, gap {gap} MiB {gap_source})")
    if req_ctx is None and info["max_ctx"] > 0 and cur_plan.max_ctx > info["max_ctx"]:
        old_c_mib = qplan.cache_vram_mib(cur_plan.max_ctx, kv_mode=cur_plan.kv_mode, loop_passes=cur_plan.loop_passes)
        new_c_mib = qplan.cache_vram_mib(info["max_ctx"], kv_mode=cur_plan.kv_mode, loop_passes=cur_plan.loop_passes)
        cur_plan.max_ctx = info["max_ctx"]
        cur_plan.cache_gib = round(new_c_mib / 1024.0, 3)
        cur_plan.estimated_vram_gib = round(max(0.0, cur_plan.estimated_vram_gib - (old_c_mib - new_c_mib) / 1024.0), 2)
        if cur_plan.loop_passes > 1:
            cur_plan.loop_extra_vram_mib = int(
                round(qplan.loop_extra_vram_mib(cur_plan.max_ctx, kv_mode=cur_plan.kv_mode, loop_passes=cur_plan.loop_passes))
            )
    return cur_plan, cur_ple_mode, cur_kv_mode, det


def _is_vram_load_oom(ex: Exception) -> bool:
    """True for a device-memory shortage while the engine loads; a failed pinned host allocation
    (``cudaHostAlloc``) also says "out of memory", and more expert layers in host RAM would make that worse."""
    msg = str(ex).lower()
    return "out of memory" in msg and "cudahostalloc" not in msg


def open_stack(args, *, warm: bool = True):
    from . import qwen4_gpu_plan as qplan
    from .qwen4_native import DRAFT_NONE, Qwen4Engine, Qwen4Error, Qwen4NativeLib
    from .qwen4_runner import Qwen4Runner, qwen4_loop_env_scope
    from .qwen4_tokenizer import Qwen4ChatFormatter

    h = _hooks()
    c = h.cli_mod
    cmd = getattr(args, "cmd", None)
    cli_common.validate_family_options("qwen4", cmd, args, say=h.say)
    use_suppress = cmd not in ("selfcheck", "bench")
    suppress_paths: List[Path] = c._suppress_paths(args) if use_suppress else []
    loop_passes, loop_omega, loop_think_only, loop_adapter_arg = _resolve("_qwen4_loop_options", loop_options)(args, allow_env=True)
    if getattr(args, "clef_adapter", None) and loop_passes > 1:
        raise YasakaniError("--clef-adapter cannot be combined with --loop")
    if loop_passes <= 1 and loop_adapter_arg is not None:
        raise YasakaniError("--loop-adapter requires --loop T (e.g. --loop 3)")
    if loop_passes > 1 and cmd == "selfcheck":
        raise YasakaniError("selfcheck does not support --loop: the reference files were made with T=1")

    root = Path(args.qwen4_model_dir)
    meta = _resolve("_qwen4_folder_meta", folder_meta)(root)
    info = _resolve("_qwen4_resolve_files", resolve_files)(root, meta, args)
    if info["weights"] is None:
        raise YasakaniError(
            "Qwen4 model folder %s has no Qwen4 weights file (.yskn with YQK4/YQ4 magic or .yq4; "
            "convert with tools/convert/qwen4_lnord_convert.py)" % root
        )
    if not info["ple_by_suffix"]:
        raise YasakaniError("Qwen4 model folder %s is missing a PLE sidecar (.ple8 or .ple4)" % root)

    cur_plan, cur_ple_mode, _, det = _resolve("_qwen4_plan", plan)(info, args)
    args.gpu_detected = det
    cur_draft_policy = _resolve("_qwen4_draft_policy", draft_policy)(args)
    ple_path = info["ple_by_suffix"].get(cur_plan.ple.file_suffix)
    if ple_path is None:
        if cur_ple_mode in ("fp8_pinned", "q4_pinned"):
            raise YasakaniError("Qwen4 --ple-mode %s requires a %s file in %s" % (cur_ple_mode, cur_plan.ple.file_suffix, root))
        ple_path = next(iter(info["ple_by_suffix"].values()))

    loop_adapter_path: Optional[Path] = None
    loop_env: dict = {}
    if loop_passes > 1:
        loop_adapter_path = c.loop_adapter.resolve_qwen4_loop_adapter(
            loop_adapter_arg, model_dir=root, download=False
        )
        loop_env = c.loop_adapter.loop_env_overrides(
            loop_passes, loop_omega, loop_adapter_path, think_only=loop_think_only, arch="qwen4"
        )
    args.loop_info = dict(
        passes=loop_passes,
        omega=loop_omega,
        think_only=loop_think_only,
        adapter=str(loop_adapter_path) if loop_adapter_path else "",
    )

    if cmd == "selfcheck":
        steer_specs = ()
    else:
        steer_specs = c.steer_specs_from_args(args)
        if steer_specs:
            c.validate_steer_specs(steer_specs)
            if not Qwen4NativeLib(getattr(args, "dll", None)).supports_steer:
                raise YasakaniError("this Qwen4 engine library does not support directional steering (yskn_q4_add_steer)")
    args.steer_specs = steer_specs

    tok_root = root
    if not (root / "tiktoken.model").is_file() and info.get("tokenizer") is not None:
        tok_root = info["tokenizer"].parent
    fmt = Qwen4ChatFormatter(tok_root)
    from .opencc_filter import attach_close_cleanup, open_converter, resolve_opencc_config
    opencc_cfg = resolve_opencc_config(args) if cmd in ("serve", "chat") else None
    opencc_conv = open_converter(opencc_cfg) if opencc_cfg else None
    if opencc_conv is not None:
        fmt.opencc = opencc_conv
    try:
        if suppress_paths:
            q4_tok = getattr(fmt, "tok", None)
            tok_vs = getattr(q4_tok, "vocab_size", None)
            q4_vocab = tok_vs if isinstance(tok_vs, int) and not isinstance(tok_vs, bool) and tok_vs > 0 else 248320
            suppress_ids = c.load_qwen4_suppress_tokens(
                suppress_paths,
                vocab_size=q4_vocab,
                tok=q4_tok,
                tok_root=tok_root,
                tokenizer_path=info.get("tokenizer"),
                allow_special=bool(getattr(args, "allow_suppress_special", False)),
            )
        else:
            suppress_ids = ()
    except BaseException:
        if opencc_conv is not None:
            opencc_conv.close()
        raise
    args.suppress_hash = c.suppress_fingerprint(suppress_ids)
    note = h.gpus_mod.untested_note(det)
    if note:
        h.say(note)
    device = h.visible_gpu(det, getattr(args, "device", 0) or 0)
    h.say(cur_plan.summary())
    for line in cur_plan.notes:
        h.say(line)
    active_draft = info["draft"] if cur_plan.draft_mode_code != DRAFT_NONE else None
    if active_draft is not None:
        h.say("drafter: DFlash2 (%s, %s)" % (active_draft.name, h.human(active_draft.stat().st_size)))
    if info["vision"] is not None:
        h.say("vision:  YQV4 sidecar %s (%s)" % (info["vision"].name, h.human(info["vision"].stat().st_size)))
    if loop_passes > 1 and loop_adapter_path is not None:
        h.say("LOOPthinking mode (Qwen4): T=%d, omega=%.2f (%s), adapter %s" % (
            loop_passes, loop_omega, "<think> only" if loop_think_only else "all tokens", loop_adapter_path.name))

    h.say("loading Qwen4-35B-A3B (%s weights, %s PLE) ..." % (
        h.human(info["weights"].stat().st_size), h.human(ple_path.stat().st_size)))
    t0 = h.now()
    q4_dll = getattr(args, "dll", None)
    if not q4_dll and det.gpus and all(getattr(x, "is_rocm", False) for x in det.gpus):
        from .qwen4_native import find_qwen4_library
        try:
            q4_dll = str(find_qwen4_library(None, prefer_hip=True))
        except YasakaniError:
            q4_dll = None
    if suppress_ids and not Qwen4NativeLib(q4_dll).supports_suppress:
        if opencc_conv is not None:
            opencc_conv.close()
        raise YasakaniError("this Qwen4 engine library does not support --suppress-tokens (yskn_q4_set_suppress)")
    engine_env = dict(loop_env)
    host_key = "YSKN_Q4_HOST_EXPERT_LAYERS"
    retry_host = getattr(args, "host_expert_layers", "off") == "auto" and host_key not in os.environ
    strict_budget = bool(vram_budget_mib(args) and os.environ.get("YASAKANI_VRAM_BUDGET_STRICT") == "1")
    if host_key not in os.environ:
        host_value = cur_plan.to_env().get(host_key)
        if host_value is not None:
            engine_env[host_key] = host_value
    cache_key = "YSKN_Q4_EXPERT_CACHE_SLOTS"
    if cache_key not in os.environ:
        cache_value = cur_plan.to_env().get(cache_key)
        if cache_value is not None:
            engine_env[cache_key] = cache_value
    host_n = cur_plan.host_expert_layers
    host_mib = cur_plan.host_expert_mib
    tried_host_layers = []
    layer_bytes = None
    try:
        while True:
            tried_host_layers.append(host_n)
            try:
                with qwen4_loop_env_scope(engine_env, clear_when_off=(loop_passes <= 1)):
                    eng = Qwen4Engine(
                        info["weights"],
                        ple_path,
                        max_ctx=cur_plan.max_ctx,
                        device=device,
                        kv_mode=cur_plan.kv_mode,
                        ple_mode=cur_plan.ple_mode,
                        draft_path=active_draft,
                        draft_mode=cur_plan.draft_mode_code,
                        use_graph=True,
                        dll=q4_dll,
                    )
                break
            except Qwen4Error as ex:
                if strict_budget and _is_vram_load_oom(ex):
                    raise Qwen4Error(f"{ex} (VRAM budget strict: OOM; retries disabled to keep the planned layers)") from ex
                if (not retry_host or not _is_vram_load_oom(ex)
                        or len(tried_host_layers) > qplan.HOST_EXPERT_RETRIES or host_n >= 40):
                    if retry_host:
                        tried = ", ".join(str(n) for n in tried_host_layers)
                        try:
                            ex.args = (f"{ex} (tried host expert layers: {tried})",) + ex.args[1:]
                        except (AttributeError, TypeError):
                            pass  # Preserve the last error even if its message is read-only.
                    raise
                if layer_bytes is None:
                    layer_bytes = qplan._host_expert_layer_bytes(info["weights"])
                # Keep the original (possibly budget-capped) plan: retries only offload more bytes,
                # never replace its effective free VRAM with a fresh, uncapped nominal estimate.
                next_n = host_n
                extra_bytes = 0
                while next_n < 40 and extra_bytes < qplan.RETRY_STEP_MIB * qplan.MIB:
                    next_n += 1
                    extra_bytes += layer_bytes[40 - next_n]
                next_mib = sum(layer_bytes[40 - next_n:]) / qplan.MIB
                pinned_mib = next_mib + (cur_plan.ple.ple_host_gib * 1024 if cur_plan.ple.pinned else 0.0)
                ram = qplan.detect_host_ram()
                available_mib = ram.available_mib if ram is not None else None
                required_mib = pinned_mib + 2048
                if available_mib is None:
                    raise YasakaniError(
                        f"cannot retry host expert layers: needs {required_mib:.1f} MiB of host RAM "
                        "including 2048 MiB headroom; available RAM and shortfall unknown"
                    ) from ex
                if required_mib > available_mib:
                    raise YasakaniError(
                        f"cannot retry host expert layers: needs {required_mib:.1f} MiB of host RAM "
                        f"including 2048 MiB headroom, {available_mib:.1f} available; "
                        f"short by {required_mib - available_mib:.1f} MiB"
                    ) from ex
                h.say(
                    f"note: load ran out of VRAM with {host_n} host expert layers; retrying with {next_n} "
                    f"({next_mib:.1f} MiB of expert codes in host RAM)"
                )
                host_n, host_mib = next_n, next_mib
                engine_env[host_key] = str(host_n)
    except BaseException:
        if opencc_conv is not None:
            opencc_conv.close()
        raise
    attach_close_cleanup(eng, opencc_conv)
    if len(tried_host_layers) > 1:
        cur_plan.host_expert_layers = host_n
        cur_plan.host_expert_mib = host_mib
    if loop_passes > 1 and not getattr(eng, "supports_loop", False):
        try:
            eng.close()
        except Exception:
            pass
        raise YasakaniError(
            "this Qwen4 engine library does not support --loop (update yskn_qwen4.dll / libyskn_qwen4.so)"
        )
    vision_path = info["vision"]
    if vision_path is not None and not getattr(eng, "supports_vision", False):
        h.say("warning: this Qwen4 engine library does not support vision; disabling vision sidecar %s" % vision_path.name)
        vision_path = None
    eng.vision_file = vision_path
    eng.plan = cur_plan
    eng.loop_env = dict(loop_env)
    eng.loop_passes = loop_passes
    eng.loop_omega = loop_omega
    eng.loop_adapter_path = loop_adapter_path
    allow_local = getattr(args, "vision_allow_local_files", None) or (True if getattr(args, "cmd", None) == "chat" else False)
    try:
        if getattr(args, "clef_adapter", None) and not eng.supports_clef:
            raise YasakaniError("--clef-adapter requires a Qwen4 library with yskn_q4_clef_features")
        if steer_specs:
            n_st = eng.set_steer(steer_specs)
            names = ", ".join(Path(c.parse_steer_spec(sp_s).path).name for sp_s in steer_specs)
            h.say("steer:   %d active layer stack(s) from %s" % (n_st, names))
        if suppress_ids:
            n_sup = eng.set_suppress(suppress_ids)
            h.say("suppressing %d output token(s) for this process from %s" % (
                n_sup, ", ".join(sp.name for sp in suppress_paths)))
        if opencc_conv is not None:
            h.say("output OpenCC: %s" % opencc_cfg)
        keep_vision_resident = bool(
            vision_path is not None
            and (
                str(getattr(args, "vision", None) or "").strip().lower() == "on"
                or (
                    not bool(getattr(cur_plan, "tight_12gb", False))
                    and cur_plan.vram_free_gib is not None
                    and (float(cur_plan.estimated_vram_gib) + 0.65) <= float(cur_plan.vram_free_gib)
                )
            )
        )
        runner = Qwen4Runner(
            eng,
            fmt,
            seed0=getattr(args, "seed0", 1),
            vision_path=vision_path,
            vision_allow_local_files=allow_local,
            vision_max_image_tokens=getattr(args, "vision_max_image_tokens", None),
            vision_max_request_image_tokens=getattr(args, "vision_max_request_image_tokens", None),
            vision_auto_unload=not keep_vision_resident,
            model_id=info["model_id"],
            loop_passes=loop_passes,
            loop_adapter=loop_adapter_path,
            loop_omega=loop_omega,
            loop_think_only=loop_think_only,
            draft_policy=cur_draft_policy,
        )
        if warm:
            runner.warmup(say=h.say)
    except BaseException:
        eng.close()
        raise
    h.say("model ready in %.1f s (context %d tokens, KV=%s %d B/tok, PLE=%s%s)" % (
        h.now() - t0, eng.max_ctx, cur_plan.kv_mode_name, eng.kv_bytes_per_tok, eng.ple_mode_name,
        ", loop=T%d" % loop_passes if loop_passes > 1 else ""))
    note = h.gpu_memory_warning(det.gpu.index if det.gpu else (det.gpus[0].index if len(det.gpus) == 1 else None))
    if note:
        h.say(note)
    return info, eng, fmt, runner, cur_plan


# ---- info / verify ---------------------------------------------------------------------------------------------------------------
def cmd_info(args) -> int:
    from .qwen4_native import Qwen4NativeLib, find_qwen4_library
    from .qwen4_tokenizer import Qwen4ChatFormatter

    h = _hooks()

    def _engine_section(found) -> bool:
        prefer_hip = bool(found and all(g.is_rocm for g in found))
        try:
            dll = find_qwen4_library(getattr(args, "dll", None), prefer_hip=prefer_hip or None)
            hv = hashlib.sha256(dll.read_bytes()).hexdigest()
            binfo = ""
            try:
                binfo = Qwen4NativeLib(dll).build_info()
            except Exception:
                binfo = ""
            print("engine   %s  %s  sha256 %s%s" % (
                dll.name, h.human(dll.stat().st_size), hv[:16], "  (%s)" % binfo if binfo else ""))
            return True
        except YasakaniError as ex:
            print("engine   NOT FOUND:", ex)
            return False

    def _model_section(_found) -> bool:
        ok = True
        try:
            root = Path(args.qwen4_model_dir)
            meta = _resolve("_qwen4_folder_meta", folder_meta)(root)
            info = _resolve("_qwen4_resolve_files", resolve_files)(root, meta, args)
            print("model    %s  (id %s, architecture qwen4_moe, context up to %d tokens)" % (
                root.name, info["model_id"], info["max_ctx"]))
            if info["weights"] is not None:
                print("  %-10s %-30s %s" % ("weights", info["weights"].name, h.human(info["weights"].stat().st_size)))
            else:
                print("  %-10s MISSING (.yq4 weights file)" % "weights")
                ok = False
            if info["ple_by_suffix"]:
                for suf, p in sorted(info["ple_by_suffix"].items()):
                    print("  %-10s %-30s %s" % ("ple" + suf.lstrip("."), p.name, h.human(p.stat().st_size)))
            else:
                print("  %-10s MISSING (.ple8 or .ple4 sidecar)" % "ple")
                ok = False
            if info["draft"] is not None:
                print("  %-10s %-30s %s" % ("dflash2", info["draft"].name, h.human(info["draft"].stat().st_size)))
            if info["vision"] is not None:
                print("  %-10s %-30s %s" % ("vision", info["vision"].name, h.human(info["vision"].stat().st_size)))
            print("  checksums  %s" % ("%d files listed in yasakani.json" % len(info["sha256"]) if info["sha256"] else "none listed"))
            tok_root = root
            if not (root / "tiktoken.model").is_file() and info.get("tokenizer") is not None:
                tok_root = info["tokenizer"].parent
            fmt = Qwen4ChatFormatter(tok_root)
            ids, _ = fmt.prompt([{"role": "user", "content": "hello"}])
            print("  tokenizer  ok (tiktoken vocab %d, sample prompt %d ids)" % (fmt.vocab_size, len(ids)))
            from . import qwen4_gpu_plan as qplan
            try:
                cur_plan, _, _, _ = _resolve("_qwen4_plan", plan)(info, args)
                print("  plan       %s" % cur_plan.summary())
                for line in cur_plan.notes:
                    print("  note       %s" % line)
            except qplan.Qwen4PlanError as ex:
                print("  plan       NOTE: %s" % ex)
                if vram_budget_mib(args) and os.environ.get("YASAKANI_VRAM_BUDGET_STRICT") == "1":
                    print("  plan       PROBLEM: VRAM budget strict: no idle replanning after a planning error")
                    return False
                if _found:
                    totals = [getattr(g, "total_mib", None) for g in _found if getattr(g, "total_mib", None)]
                    if totals:
                        tot_mib = min(totals)
                        try:
                            nom_free = int(round(tot_mib * 0.94))
                            budget = vram_budget_mib(args)
                            nom_gap = _vram_budget_gap_mib() if budget and budget < nom_free else None
                            if budget:
                                nom_free = min(nom_free, budget)
                            w_path = info.get("weights")
                            w_bytes = w_path.stat().st_size if (w_path is not None and w_path.is_file()) else None
                            avail_ple = [p.name for p in info["ple_by_suffix"].values()] or None
                            nom_plan = qplan.plan_qwen4_auto_draft(
                                cli_draft=_resolve("_qwen4_draft_policy", draft_policy)(args),
                                draft_name=info["draft"].name if info.get("draft") is not None else "off",
                                vram_total_mib=tot_mib,
                                vram_free_mib=nom_free,
                                host_expert_cuda_gap_mib=nom_gap,
                                profile=info["profile"],
                                weights_bytes=w_bytes,
                                max_ctx=getattr(args, "max_ctx", None),
                                kv_mode=_resolve("_qwen4_kv_mode", kv_mode)(args),
                                ple_mode=_resolve("_qwen4_ple_mode", ple_mode)(args),
                                drafter=_resolve("_qwen4_drafter_key", drafter_key)(info["draft"]),
                                vision=_resolve("_qwen4_vision_key", vision_key)(info["vision"]),
                                vision_auto_unload=True,
                                available_ple_files=avail_ple,
                            )
                            print("  plan(idle) %s" % nom_plan.summary())
                        except Exception:
                            pass
            except Exception as ex:
                print("  plan       PROBLEM:", ex)
                ok = False
        except (YasakaniError, ImportError, OSError, ValueError) as ex:
            print("model    PROBLEM:", ex)
            ok = False
        return ok

    return cli_common.run_info(
        modules=("numpy", "tokenizers", "jinja2", "tiktoken"),
        engine_fn=_engine_section,
        model_fn=_model_section,
        hooks=h,
        import_module=importlib.import_module,
        show_build_note=True,
        show_gpu_details=True,
    )


def parse_sha256sums(path: Path) -> dict:
    """Parse standard ``SHA256SUMS.txt`` (``<64-hex>  <filename>`` or ``<64-hex> *<filename>``)."""
    out = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+?)\s*$", line)
        if m:
            name = m.group(2).strip()
            if name.startswith("./"):
                name = name[2:]
            out[name] = m.group(1).lower()
    return out


def cmd_verify(args) -> int:
    h = _hooks()
    _resolve_file = _resolve("_resolve_q4_file", resolve_q4_file)
    _parse_sums = _resolve("_parse_sha256sums", parse_sha256sums)

    root = Path(args.qwen4_model_dir)
    meta = _resolve("_qwen4_folder_meta", folder_meta)(root)
    files_map = meta.get("files") if isinstance(meta.get("files"), dict) else {}
    by_basename: dict = {}
    for raw_rel in files_map.values():
        resolved = _resolve_file(root, raw_rel)
        if resolved is not None:
            by_basename.setdefault(resolved.name, resolved)

    def _locate(name: str) -> Path:
        p = _resolve_file(root, name)
        if p is not None:
            return p
        if name in by_basename:
            return by_basename[name]
        return root / name

    sums = dict(meta.get("sha256") or {})
    if not sums:
        sums_path = root / "SHA256SUMS.txt"
        if sums_path.is_file():
            all_sums = _parse_sums(sums_path)
            if not all_sums:
                print("SHA256SUMS.txt in %s contains no valid SHA-256 entries." % root)
                return 2
            sums = {n: hv for n, hv in all_sums.items() if _locate(n).is_file()}
            if not sums:
                print("none of the %d file(s) listed in SHA256SUMS.txt exist in %s." % (len(all_sums), root))
                return 1
            skipped = len(all_sums) - len(sums)
            if skipped:
                print("using SHA256SUMS.txt (%d local file(s); %d optional entry/entries not present)" % (len(sums), skipped))
        else:
            print("no checksums are listed for this folder (yasakani.json without \"sha256\" and no SHA256SUMS.txt found).")
            return 2

    file_entries = {name: (_locate(name), str(want)) for name, want in sums.items()}
    return cli_common.run_verify(file_entries, human=h.human, name_width=34)


# ---- serve -----------------------------------------------------------------------------------------------------------------------
def setup_conv_cache(eng, mib: int, loop_passes: int = 1) -> Optional[str]:
    """serve --conv-cache-mib for Qwen4 (one conversation in the engine at a time): when a request for another conversation
    comes, the one in the engine is saved to pinned host memory and continued when it comes back.  Returns a line to print, or
    None when the cache is off (0).  With --loop T > 1 only when the library saves the extra-pass state of the loop (blob v3)."""
    if mib <= 0:
        return None
    if int(loop_passes) > 1 and eng.supports_state and int(getattr(eng, "state_version", 2)) < 3:
        return ("note: this Qwen4 engine library does not save the --loop state: --conv-cache-mib %d is off with --loop %d"
                % (mib, int(loop_passes)))
    if not eng.supports_state:
        return "note: this Qwen4 engine library cannot save conversations (no yskn_q4_state_*): --conv-cache-mib %d is off" % mib
    return _hooks().cli_mod._setup_conv_cache(eng, mib)


def cmd_serve(args) -> int:
    from . import qwen4_runner as qrun
    from .server import ServerConfig

    h = _hooks()
    c = h.cli_mod
    cli_common.validate_family_options("qwen4", "serve", args, say=h.say)
    _, prefix_cache_mb = cli_common.validate_serve_args(args)
    conv_cache_mib, conv_explicit = c._resolve_serve_conv_cache_mib(args)
    if c._parallel_count(None, env=True) >= 2:
        h.say("note: --parallel is not supported for Qwen4-35B-A3B yet: serving one request at a time")

    default_seed = c._serve_default_seed(args)
    cfg = ServerConfig(
        host=args.host,
        port=args.port,
        api_key=args.api_key,
        model_id="qwen4-35b-a3b",
        default_max_tokens=args.default_max_tokens,
        max_tokens_cap=args.max_tokens_cap,
        prefix_cache_mb=prefix_cache_mb,
        qwen4=True,
        default_seed=default_seed,
    )
    qrun.configure_server_config(cfg)
    if getattr(args, "clef_adapter", None):
        try:
            from .clef import ClefAdapter
            from safetensors import SafetensorError
        except ImportError as ex:
            raise YasakaniError("--clef-adapter requires yasakani[clef] (torch and safetensors)") from ex
        try:
            cfg.clef_adapter = ClefAdapter(args.clef_adapter)
        except (OSError, ValueError, RuntimeError, SafetensorError) as ex:
            raise YasakaniError(f"cannot load --clef-adapter: {ex}") from ex
        h.say("Clef-2: joint text scoring on /v1/systemone (shared Qwen4 backbone)")

    def _setup(_state, cur_cfg, base: str):
        info, eng, _fmt, runner, cur_plan = _resolve("_qwen4_open_stack", open_stack)(args, warm=not args.no_warmup)
        cur_cfg.model_id = info["model_id"]
        cur_cfg.steer_specs = tuple(getattr(args, "steer_specs", ()) or ())
        li = getattr(args, "loop_info", None) or {}
        note = setup_conv_cache(eng, conv_cache_mib, loop_passes=int(li.get("passes", 1)))
        if note and (conv_explicit or getattr(eng, "conv_cache", None) is not None):
            h.say(note)
        qrun.configure_server_config(
            cur_cfg,
            loop_passes=int(li.get("passes", 1)),
            loop_omega=float(li.get("omega", 0.0)),
            loop_think_only=bool(li.get("think_only", True)),
        )
        ready = [
            "ready: OpenAI-compatible API at %s/v1   (model id %r%s%s, KV=%s, PLE=%s%s%s)" % (
                base, cur_cfg.model_id,
                ", API key required" if cur_cfg.api_key else "",
                ", fixed seed %d" % cur_cfg.default_seed if cur_cfg.default_seed is not None else "",
                cur_plan.kv_mode_name, eng.ple_mode_name,
                ", loop T=%d" % cur_cfg.loop_passes if cur_cfg.loop_passes > 1 else "",
                ", image input on" if getattr(runner, "vision", None) is not None else "",
            )
        ]
        return eng, runner, None, ready

    return cli_common.run_serve(args, cfg, _setup, hooks=h, thread_name="yasakani-http")


# ---- chat ------------------------------------------------------------------------------------------------------------------------
def cmd_chat(args) -> int:
    from .qwen4_runner import QWEN4_DEFAULT_TEMPERATURE, QWEN4_DEFAULT_TOP_K, QWEN4_DEFAULT_TOP_P

    h = _hooks()
    cli_common.validate_family_options("qwen4", "chat", args, say=h.say)
    pending_images: List[str] = []
    for img_path in (getattr(args, "image", None) or []):
        p = Path(str(img_path).strip().strip('"'))
        if not p.is_file():
            raise YasakaniError("image file not found: %s" % p)
        pending_images.append(str(p.resolve()))
    sampling = {
        "temperature": QWEN4_DEFAULT_TEMPERATURE if args.temperature is None else args.temperature,
        "top_p": QWEN4_DEFAULT_TOP_P if args.top_p is None else args.top_p,
        "top_k": QWEN4_DEFAULT_TOP_K if args.top_k is None else args.top_k,
    }
    info, eng, _fmt, runner, _ = _resolve("_qwen4_open_stack", open_stack)(args, warm=True)
    if pending_images and getattr(runner, "vision", None) is None:
        eng.close()
        raise YasakaniError("--image needs a Qwen4 vision sidecar (.yskn) and vision-enabled engine library")
    kw: dict = {}
    if args.no_think:
        kw["enable_thinking"] = False
    if args.effort:
        kw["reasoning_effort"] = args.effort

    def _format_stats(u, _parts, _args) -> str:
        tps = (u.completion_tokens / (u.gen_ms / 1000.0)) if u.gen_ms > 0 else 0.0
        return "\n\n[%d tokens, %.1f tokens/s, prompt %d (%d cached), %s]" % (
            u.completion_tokens, tps, u.prompt_tokens, u.cached_tokens,
            "complete" if u.finish == "stop" else "hit the length limit")

    return cli_common.run_chat(
        args,
        family="qwen4",
        eng=eng,
        runner=runner,
        sampling=sampling,
        chat_help=CHAT_HELP,
        banner="YASAKANI chat (%s) - type /help for commands, /exit to quit." % info["model_id"],
        initial_kw=kw,
        initial_images=pending_images,
        supports_images=True,
        no_image_reason="image input is not enabled (no Qwen4 vision sidecar)",
        format_stats=_format_stats,
        one_shot=getattr(args, "ask", None),
        strip_assistant=True,
        hooks=h,
    )


# ---- bench -----------------------------------------------------------------------------------------------------------------------
def _bench_edit(args) -> int:
    from . import editbench
    h = _hooks()
    c = h.cli_mod
    if getattr(args, "prompts_file", None) or getattr(args, "n", None) is not None:
        raise YasakaniError("--prompts-file and --n do not apply to --edit: each edit task has its own prompt and output limit")
    if c._parallel_count(getattr(args, "concurrency", None)) >= 2:
        raise YasakaniError("--edit runs one request at a time; leave out --concurrency")
    tasks = editbench.load_tasks()
    info, eng, _fmt, runner, _plan = _resolve("_qwen4_open_stack", open_stack)(args, warm=True)
    det = getattr(args, "gpu_detected", None)
    return editbench.run_cli(
        args,
        version=h.version,
        pack=info,
        eng=eng,
        runner=runner,
        tasks=tasks,
        gpu=det.gpu if det is not None else None,
        gpu_lines=h.gpu_lines(),
        architecture="qwen4_moe",
    )


def cmd_bench(args) -> int:
    h = _hooks()
    c = h.cli_mod
    cli_common.validate_family_options("qwen4", "bench", args, say=h.say)
    c._validate_bench_args(args)
    if getattr(args, "edit", False):
        return _bench_edit(args)
    n_tokens = 512 if args.n is None else args.n
    prompts = c._load_prompts(args.prompts_file)
    info, eng, _fmt, runner, cur_plan = _resolve("_qwen4_open_stack", open_stack)(args, warm=True)

    def _row_builder(name: str, run_no: int, u) -> dict:
        tps = u.completion_tokens / (u.gen_ms / 1000.0) if u.gen_ms > 0 else 0.0
        row = dict(
            test=name,
            run=run_no,
            prompt_tokens=u.prompt_tokens,
            tokens=u.completion_tokens,
            seconds=round(u.gen_ms / 1000.0, 3),
            prompt_seconds=round(u.prompt_ms / 1000.0, 3),
            tokens_per_s=round(tps, 1),
            tokens_per_pass=round(u.completion_tokens / max(1, u.passes), 2),
        )
        if u.draft_n > 0:
            row.update(draft_n=u.draft_n, draft_n_accepted=u.draft_n_accepted)
        return row

    def _row_printer(row: dict) -> str:
        return "%-12s run %d  prompt %5d (%.2f s)  generated %5d  %7.1f tokens/s  %.2f tokens/pass" % (
            row["test"], row["run"], row["prompt_tokens"], row["prompt_seconds"], row["tokens"],
            row["tokens_per_s"], row["tokens_per_pass"])

    def _json_payload(rows: List[dict], mean: float) -> dict:
        payload = dict(
            version=h.version,
            model=info["model_id"],
            architecture="qwen4_moe",
            profile=cur_plan.profile.code,
            kv_mode=cur_plan.kv_mode_name,
            ple_mode=cur_plan.ple_mode_name,
            draft=cur_plan.drafter,
            gpu=h.gpu_lines(),
            tokens_per_test=n_tokens,
            runs=rows,
            mean_tokens_per_s=round(mean, 1),
        )
        if cur_plan.loop_passes > 1:
            payload["loop_passes"] = cur_plan.loop_passes
        return payload

    return cli_common.run_bench(
        args,
        eng=eng,
        runner=runner,
        prompts=prompts,
        n_tokens=n_tokens,
        row_builder=_row_builder,
        row_printer=_row_printer,
        json_payload_fn=_json_payload,
        summary_fn=lambda rows, mean: "mean over %d run(s): %.1f tokens/s   (Qwen4-35B-A3B %s, greedy, thinking %s, %d tokens each)" % (
            len(rows), mean, cur_plan.profile.code, "on" if args.think else "off", n_tokens),
        hooks=h,
    )


# ---- selfcheck -------------------------------------------------------------------------------------------------------------------
def cmd_selfcheck(args) -> int:
    from . import selfcheck as sc
    h = _hooks()
    c = h.cli_mod
    cli_common.validate_family_options("qwen4", "selfcheck", args, say=h.say)
    info, eng, fmt, _, cur_plan = _resolve("_qwen4_open_stack", open_stack)(args, warm=False)
    det = getattr(args, "gpu_detected", None)

    try:
        got: List[dict] = []
        for name, messages, kw, n_steps in SELFCHECK_CASES:
            p_ids, _ = fmt.prompt(messages, **kw)
            p_list = [int(x) for x in p_ids]
            gen_ids, chks = eng.selfcheck(p_list, n_steps=n_steps)
            ids_list = [int(x) for x in gen_ids]
            got.append({
                "name": name,
                "messages": messages,
                "template_kwargs": dict(kw),
                "prompt_tokens": len(p_list),
                "prompt_sha256": c._ids_sha(p_list),
                "tokens": len(ids_list),
                "sha256": c._ids_sha(ids_list),
                "head": ids_list[:16],
                "checksums": chks,
                "_prompt": p_list,
                "_ids": ids_list,
            })

        if getattr(args, "write", None):
            gpu_name = det.gpu.name if (det is not None and getattr(det, "gpu", None) is not None) else None
            rec = sc.qwen4_reference_record(
                eng,
                got,
                model_id=info["model_id"],
                version=h.version,
                kv_mode=cur_plan.kv_mode_name,
                gpu=gpu_name,
            )
            Path(args.write).write_text(sc.dumps(rec) + "\n", encoding="utf-8")
            print("wrote %d Qwen4 self-check reference record(s) to %s" % (len(got), args.write))
            return sc.RC_EXACT_PASS

        ref_path = Path(args.reference) if getattr(args, "reference", None) else Path(info["root"]) / "selfcheck.json"
        if not ref_path.is_file():
            print("no reference file (%s).  Pass --reference FILE or generate one with --write FILE." % ref_path)
            return sc.RC_INVALID
        try:
            ref_obj = sc.load_reference(ref_path)
        except (OSError, ValueError) as ex:
            print(str(ex))
            return sc.RC_INVALID

        want = ref_obj.case_map()
        has_forced = bool(got) and all(
            (g["name"] in want and sc.forced_data_of(want[g["name"]]) is not None)
            for g in got
        )
        can_close = has_forced and callable(getattr(eng, "verify_nll", None))
        other = det is not None and bool(getattr(det, "untested", False))

        bad = differs = 0
        for g in got:
            w = want.get(g["name"])
            if w is None:
                print("  %-14s FAIL  not in the reference file" % g["name"])
                bad += 1
            elif w.prompt_sha256 and w.prompt_sha256 != g["prompt_sha256"]:
                print("  %-14s FAIL  the prompt ids differ" % g["name"])
                bad += 1
            elif w.sha256 != g["sha256"] or w.token_count != g["tokens"]:
                n = next((i for i, (a, b) in enumerate(zip(w.head, g["head"])) if a != b), None)
                print("  %-14s %s  the output differs%s" % (
                    g["name"],
                    "DIFF" if can_close else "FAIL",
                    "" if n is None else " (first different token: #%d)" % (n + 1),
                ))
                differs += 1
            else:
                print("  %-14s PASS  (%d tokens, %d layer checksums)" % (
                    g["name"], g["tokens"], len(g.get("checksums", ()))))

        if bad or (differs and not can_close):
            print("self-check FAILED for %d case(s)." % (bad + differs))
            return sc.RC_FAIL

        rc = sc.RC_EXACT_PASS
        if (differs or other) and can_close:
            cr = sc.qwen4_close_check(eng, got, ref_obj)
            for line in sc.close_lines(cr):
                print(line)
            tol = sc.thresholds_to_tolerance(ref_obj.thresholds)
            fails = cr.failures(tol)
            if fails:
                print("self-check FAILED: %s." % "; ".join(fails))
                return sc.RC_FAIL
            rc = sc.RC_CLOSE_PASS if differs else sc.RC_EXACT_PASS

        if callable(getattr(eng, "verify_batch_logits", None)):
            cons_spec = ref_obj.consistency if isinstance(ref_obj.consistency, dict) else None
            probe_prompt = (cons_spec.get("prompt_ids") if cons_spec else None) or (got[0]["_prompt"] if got else [])
            probe_tokens = (cons_spec.get("probe_tokens") if cons_spec else None) or (got[0]["_ids"][:sc.M8_ROWS] if got else [])
            bc = sc.qwen4_m1_vs_m8_consistency(eng, probe_prompt, probe_tokens)
            for line in sc.batch_consistency_lines(bc):
                print(line)
            bc_fails = bc.failures(ref_obj.thresholds)
            if bc_fails:
                print("self-check FAILED: %s." % "; ".join(bc_fails))
                return sc.RC_FAIL

        if rc == sc.RC_CLOSE_PASS:
            print("self-check passed within the tolerances (exit code 3): Qwen4-35B-A3B predictions match the reference.")
        else:
            print("self-check passed: Qwen4-35B-A3B reproduces the reference output.")
        return rc
    finally:
        eng.close()


# ---- report ----------------------------------------------------------------------------------------------------------------------
def cmd_report(args) -> int:
    from . import report
    return report.run_report(args)


# ---- dispatch --------------------------------------------------------------------------------------------------------------------
COMMANDS = {
    "info": cmd_info,
    "verify": cmd_verify,
    "selfcheck": cmd_selfcheck,
    "chat": cmd_chat,
    "serve": cmd_serve,
    "bench": cmd_bench,
    "report": cmd_report,
}


def dispatch(name: str, args):
    """The Qwen4-35B-A3B command for ``name`` when the model folder of ``args`` is a Qwen4 folder, else None."""
    c = _hooks().cli_mod
    cmds = _resolve("_QWEN4_COMMANDS", COMMANDS)
    if name not in cmds:
        return None
    d = c._effective_model_dir(args)
    if not d or not c.is_qwen4_folder(d):
        return None
    args.qwen4_model_dir = Path(d)
    return cmds[name]
