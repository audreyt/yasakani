# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Single source of truth loader and projection builders for ``models_catalog.json``.

Pure Python standard library (zero third-party or network dependencies).  Runtime
modules (``gpu.py``, ``qwen4_gpu_plan.py``, ``loop_adapter.py``, ``resource_plan.py``)
and packaging tools project their family specs, model tables, VRAM budgets, loop
adapter metadata, and localized UI strings directly from this catalog.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Tuple

CATALOG_PATH: Path = Path(__file__).resolve().with_name("models_catalog.json")


def _freeze_mapping(data: Mapping[str, Any]) -> Mapping[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in data.items():
        if isinstance(v, Mapping):
            out[k] = _freeze_mapping(v)
        elif isinstance(v, list):
            out[k] = tuple(
                _freeze_mapping(x) if isinstance(x, Mapping) else (tuple(x) if isinstance(x, list) else x)
                for x in v
            )
        else:
            out[k] = v
    return MappingProxyType(out)


@dataclass(frozen=True)
class FamilySpec:
    """Declarative specification for one YASAKANI model family."""

    arch_id: str
    container_magic: str
    dll_kind: str                  # "yskn" | "ink2" | "qwen4"
    default_context: int
    max_context: int
    context_min: int
    context_step: int
    kv_bytes_per_tok: int
    overhead_mib: int
    supports_vision: bool
    supports_wide: bool
    supports_editbench: bool
    supports_loop: bool
    loop_adapter_key: Optional[str]
    sampling_defaults: Mapping[str, float]
    vision_sidecar_filename: Optional[str] = None
    vision_vram_mib: int = 0


@dataclass(frozen=True)
class ModelEntry:
    """Declarative catalog entry for one published YASAKANI model tier."""

    key: str
    family: str
    public_id: str
    hf_repo: str
    file_gb: float
    size_bytes: int
    need_gb: int
    min_vram_mib: int
    rec_vram_mib: int
    profile_slug: Optional[str]
    ple_mode_default: Optional[str]
    hf_files: Mapping[str, Any]
    i18n: Mapping[str, Mapping[str, str]]
    harness_visible: bool = True
    hf_revision: Optional[str] = None
    file_bytes: Tuple[int, ...] = ()
    overhead_mib: Optional[int] = None
    get_gb: str = ""
    target_vram_gb: Optional[int] = None
    profile_code: Optional[str] = None


@lru_cache(maxsize=1)
def _load_raw_catalog() -> Dict[str, Any]:
    raw = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        raise ValueError(f"unsupported models_catalog.json schema at {CATALOG_PATH}")
    return raw


def load_catalog() -> Dict[str, Any]:
    """Load and return a mutable copy of ``models_catalog.json``."""
    return copy.deepcopy(_load_raw_catalog())


def _normalize_family_key(family_key: str) -> str:
    raw = _load_raw_catalog()
    families = raw["families"]
    key = str(family_key or "").strip().lower()
    if key in families:
        return key
    for canonical, fdata in families.items():
        aliases = [str(a).lower() for a in fdata.get("arch_aliases", ())]
        if key == str(fdata.get("arch_id", "")).lower() or key in aliases:
            return canonical
    raise KeyError(f"unknown model family {family_key!r}")


@lru_cache(maxsize=16)
def _cached_family(canonical_key: str) -> FamilySpec:
    fdata = _load_raw_catalog()["families"][canonical_key]
    return FamilySpec(
        arch_id=str(fdata["arch_id"]),
        container_magic=str(fdata["container_magic"]),
        dll_kind=str(fdata["dll_kind"]),
        default_context=int(fdata["default_context"]),
        max_context=int(fdata["max_context"]),
        context_min=int(fdata["context_min"]),
        context_step=int(fdata["context_step"]),
        kv_bytes_per_tok=int(fdata["kv_bytes_per_tok"]),
        overhead_mib=int(fdata["overhead_mib"]),
        supports_vision=bool(fdata["supports_vision"]),
        supports_wide=bool(fdata["supports_wide"]),
        supports_editbench=bool(fdata["supports_editbench"]),
        supports_loop=bool(fdata["supports_loop"]),
        loop_adapter_key=fdata.get("loop_adapter_key"),
        sampling_defaults=_freeze_mapping({k: float(v) for k, v in fdata["sampling_defaults"].items()}),
        vision_sidecar_filename=fdata.get("vision_sidecar_filename"),
        vision_vram_mib=int(fdata.get("vision_vram_mib", 0)),
    )


def get_family(family_key: str) -> FamilySpec:
    """Return the immutable :class:`FamilySpec` for ``family_key`` (or any alias)."""
    return _cached_family(_normalize_family_key(family_key))


@lru_cache(maxsize=32)
def _cached_model(model_key: str) -> ModelEntry:
    models = _load_raw_catalog()["models"]
    if model_key not in models:
        raise KeyError(f"unknown model key {model_key!r}")
    m = models[model_key]
    return ModelEntry(
        key=str(m["key"]),
        family=str(m["family"]),
        public_id=str(m["public_id"]),
        hf_repo=str(m["hf_repo"]),
        file_gb=float(m["file_gb"]),
        size_bytes=int(m["size_bytes"]),
        need_gb=int(m["need_gb"]),
        min_vram_mib=int(m["min_vram_mib"]),
        rec_vram_mib=int(m["rec_vram_mib"]),
        profile_slug=m.get("profile_slug"),
        ple_mode_default=m.get("ple_mode_default"),
        hf_files=_freeze_mapping(m.get("hf_files") or {}),
        i18n=_freeze_mapping(m.get("i18n") or {}),
        harness_visible=bool(m.get("harness_visible", True)),
        hf_revision=m.get("hf_revision"),
        file_bytes=tuple(int(x) for x in m.get("file_bytes", ())),
        overhead_mib=int(m["overhead_mib"]) if m.get("overhead_mib") is not None else None,
        get_gb=str(m.get("get_gb", "")),
        target_vram_gb=int(m["target_vram_gb"]) if m.get("target_vram_gb") is not None else None,
        profile_code=m.get("profile_code"),
    )


def get_model(model_key: str) -> ModelEntry:
    """Return the immutable :class:`ModelEntry` for ``model_key``."""
    return _cached_model(str(model_key))


def list_models(family: Optional[str] = None) -> Tuple[ModelEntry, ...]:
    """List catalog models in canonical ``model_order``, optionally filtered by ``family``."""
    raw = _load_raw_catalog()
    target_family = _normalize_family_key(family) if family is not None else None
    out = []
    for key in raw["model_order"]:
        entry = _cached_model(key)
        if target_family is None or entry.family == target_family:
            out.append(entry)
    return tuple(out)


def _read_magic4(path: Path) -> bytes:
    try:
        with path.open("rb") as fh:
            return fh.read(4)
    except OSError:
        return b""


def _read_json_dict(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except (OSError, UnicodeDecodeError, ValueError):
        return {}


def detect_family_from_dir(model_dir: Path | str) -> str:
    """Detect canonical catalog family key (``qwen35`` | ``gemma4`` | ``inkling2`` | ``qwen4``) for ``model_dir``."""
    root = Path(model_dir)
    raw = _load_raw_catalog()
    q4_fam = raw["families"]["qwen4"]
    q4_magics = {str(q4_fam["container_magic"]).encode("latin-1")} | {
        str(m).encode("latin-1") for m in q4_fam.get("legacy_container_magics", ())
    }

    # 1. Explicit manifest yasakani.json
    meta = _read_json_dict(root / "yasakani.json")
    arch = str(meta.get("architecture") or meta.get("arch") or "").strip().lower()
    if arch:
        if arch in ("qwen4", "qwen4_moe", "qwen4_moe_text") or arch.startswith("qwen4"):
            return "qwen4"
        if arch == "gemma4" or "gemma-4" in arch or "gemma4" in arch:
            return "gemma4"
        if arch == "inkling2" or "inkling" in arch:
            return "inkling2"
        if arch in ("qwen35", "qwen3_5", "qwen38", "qwen3.8"):
            return "qwen35"

    files = meta.get("files") if isinstance(meta.get("files"), dict) else {}
    if any(k in files for k in ("ple4", "ple8")):
        return "qwen4"

    mid = str(meta.get("model_id") or "").strip().lower()
    if "qwen4" in mid:
        return "qwen4"
    if "gemma-4" in mid or "gemma4" in mid:
        return "gemma4"
    if "inkling" in mid:
        return "inkling2"

    # 2. Container binary magic & filename prefixes
    if root.is_dir():
        try:
            entries = sorted(root.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            entries = []
        for entry in entries:
            if not entry.is_file():
                continue
            low = entry.name.lower()
            if low.endswith((".yskn", ".yq4")):
                if _read_magic4(entry) in q4_magics:
                    return "qwen4"
            if low.endswith((".ple4", ".ple8")):
                return "qwen4"
        for entry in entries:
            if not entry.is_file():
                continue
            low = entry.name.lower()
            if low.startswith("gemma4_") and low.endswith(".yskn"):
                return "gemma4"
            if low.startswith("inkling_2_") and low.endswith(".yskn"):
                return "inkling2"

    # 3. Hugging Face config.json model_type / text_config.model_type
    cfg = _read_json_dict(root / "config.json")
    if cfg:
        mt = str(cfg.get("model_type") or "").strip().lower()
        tcfg = cfg.get("text_config")
        tmt = str(tcfg.get("model_type") or "").strip().lower() if isinstance(tcfg, dict) else ""
        for cand in (mt, tmt):
            if "qwen4" in cand:
                return "qwen4"
            if "gemma4" in cand or "gemma_4" in cand:
                return "gemma4"
            if "inkling" in cand:
                return "inkling2"

    # 4. Folder basename heuristic fallback
    base = root.name.lower()
    if "qwen4" in base:
        return "qwen4"
    if "gemma4" in base or "gemma-4" in base:
        return "gemma4"
    if "inkling" in base:
        return "inkling2"
    return "qwen35"


def _ink2_download_bytes(ink2_assets: Mapping[str, Any], include_image: bool = True) -> int:
    sizes = dict(ink2_assets["folder_sizes"])
    if include_image:
        for name, pair in (ink2_assets.get("image") or {}).get("files", {}).items():
            sizes[name] = int(pair[0])
    return sum(int(v) for v in sizes.values())


def build_loop_adapter_projection() -> Dict[str, Any]:
    """Build exact constants and ``LOOP_ADAPTER_SPECS`` consumed by ``yasakani.loop_adapter``."""
    raw = _load_raw_catalog()
    la = raw["loop_adapters"]
    q35 = la["qwen35"]
    q4 = la["qwen4"]

    q35_url = str(q35["url"])
    q35_meta_url = str(q35["meta_url"])
    q4_url = str(q4["url"])
    q4_meta_url = str(q4["meta_url"])

    specs: Dict[str, Dict[str, Any]] = {
        "qwen35": {
            "arch": "qwen35",
            "repo_id": str(q35["repo_id"]),
            "repo": str(q35["repo_id"]),
            "version": str(q35["version"]),
            "filename": str(q35["filename"]),
            "meta_filename": str(q35["meta_filename"]),
            "sha256": str(q35["sha256"]),
            "url": q35_url,
            "meta_url": q35_meta_url,
            "license": str(q35["license"]),
            "default_passes": int(q35["default_passes"]),
        },
        "qwen4": {
            "arch": "qwen4",
            "repo_id": str(q4["repo_id"]),
            "repo": str(q4["repo_id"]),
            "version": str(q4["version"]),
            "filename": str(q4["filename"]),
            "meta_filename": str(q4["meta_filename"]),
            "size_bytes": int(q4["size_bytes"]),
            "sha256": str(q4["sha256"]),
            "url": q4_url,
            "meta_url": q4_meta_url,
            "license": str(q4["license"]),
            "default_passes": int(q4["default_passes"]),
            "default_omega": float(q4["default_omega"]),
            "base_layers": int(q4["base_layers"]),
            "core_layers": tuple(int(x) for x in q4["core_layers"]),
        },
    }

    return {
        "DEFAULT_LOOP_REPO": str(q35["repo_id"]),
        "DEFAULT_LOOP_VERSION": str(q35["version"]),
        "DEFAULT_LOOP_FILENAME": str(q35["filename"]),
        "DEFAULT_LOOP_META_FILENAME": str(q35["meta_filename"]),
        "DEFAULT_LOOP_SIZE_BYTES": int(q35["size_bytes"]),
        "DEFAULT_LOOP_SHA256": str(q35["sha256"]),
        "DEFAULT_LOOP_URL": q35_url,
        "DEFAULT_LOOP_META_URL": q35_meta_url,
        "DEFAULT_LOOP_OMEGA_GE3": float(q35["default_omega_ge3"]),
        "DEFAULT_LOOP_OMEGA_LT3": float(q35["default_omega_lt3"]),
        "QWEN4_LOOP_REPO_ID": str(q4["repo_id"]),
        "QWEN4_LOOP_REPO": str(q4["repo_id"]),
        "QWEN4_LOOP_VERSION": str(q4["version"]),
        "QWEN4_LOOP_FILENAME": str(q4["filename"]),
        "QWEN4_LOOP_META_FILENAME": str(q4["meta_filename"]),
        "QWEN4_LOOP_SIZE_BYTES": int(q4["size_bytes"]),
        "QWEN4_LOOP_SHA256": str(q4["sha256"]),
        "QWEN4_LOOP_LICENSE": str(q4["license"]),
        "QWEN4_LOOP_DEFAULT_OMEGA": float(q4["default_omega"]),
        "QWEN4_LOOP_URL": q4_url,
        "QWEN4_LOOP_META_URL": q4_meta_url,
        "QWEN4_DIR_CANDIDATES": tuple(str(x) for x in q4["dir_candidates"]),
        "LOOP_PASSES_MIN": int(q35["passes_min"]),
        "LOOP_PASSES_MAX": int(q35["passes_max"]),
        "LOOP_OMEGA_MIN": float(q35["omega_min"]),
        "LOOP_OMEGA_MAX": float(q35["omega_max"]),
        "LOOP_ADAPTER_SPECS": specs,
    }


def build_gpu_projection() -> Dict[str, Any]:
    """Build exact constants consumed by ``gpu.py``, ``qwen4_gpu_plan.py``, and ``resource_plan.py``."""
    raw = _load_raw_catalog()
    rules = raw["gpu_rules"]
    f35 = raw["families"]["qwen35"]
    fg4 = raw["families"]["gemma4"]
    fi2 = raw["families"]["inkling2"]
    fq4 = raw["families"]["qwen4"]
    q4a = raw["qwen4_assets"]

    return {
        # Qwen3.8 / shared gpu.py constants
        "KV_BYTES_PER_TOKEN": int(f35["kv_bytes_per_tok"]),
        "KV5_BYTES_PER_TOKEN": int(f35["kv5_bytes_per_tok"]),
        "CONTEXT_STEP": int(f35["context_step"]),
        "MIN_CONTEXT": int(f35["context_min"]),
        "HEAD_OFF_BELOW": int(rules["head_off_below"]),
        "MARGIN_MIB": int(rules["margin_mib"]),
        "OVERHEAD_MIB": {k: int(v) for k, v in f35["overhead_by_tier"].items()},
        "QUALITY_WEIGHTS_MIB": int(f35["quality_weights_mib"]),
        "FULL_CONTEXT_MIN_TOTAL_MIB": int(rules["full_context_min_total_mib"]),
        "YARN2_MAX_CTX": int(rules["yarn2_max_ctx"]),
        "BIG_CARD_LOAD_EXTRA_MIB": int(rules["big_card_load_extra_mib"]),
        "COMPACT_WEIGHTS_MIB": int(f35["compact_weights_mib"]),
        "COMPACT_MIN_TOTAL_MIB": int(rules["compact_min_total_mib"]),
        "TIGHT_OVERHEAD_MIB": int(f35["tight_overhead_mib"]),
        "NEW_PREFILL_AREA_MIB": int(rules["new_prefill_area_mib"]),
        "NEW_PREFILL_SPARE_MIB": int(rules["new_prefill_spare_mib"]),
        "NEW_PREFILL_CUDA_GAP_MIB": int(rules["new_prefill_cuda_gap_mib"]),
        "NEW_PREFILL_RESERVE_MIB": int(rules["new_prefill_reserve_mib"]),
        "AUTO_NEW_MIN_TOTAL_MIB": int(rules["auto_new_min_total_mib"]),
        "MIN_TOTAL_MIB": int(rules["min_total_mib"]),
        "QUALITY_MIN_TOTAL_MIB": int(rules["quality_min_total_mib"]),
        "LINUX_EXTRA_MARGIN_MIB": int(rules["linux_extra_margin_mib"]),
        "POSITION_TABLE_BYTES": int(rules["position_table_bytes"]),
        "SLOT_ALLOC_MIB": int(rules["slot_alloc_mib"]),
        "SLOT_MIB": int(rules["slot_mib"]),
        "PARALLEL_MAX": int(rules["parallel_max"]),
        "LOOP_ADAPTER_MIB": int(f35["loop_adapter_mib"]),
        # Gemma 4
        "GEMMA4_KV_BYTES_PER_TOKEN": int(fg4["kv_bytes_per_tok"]),
        "GEMMA4_OVERHEAD_MIB": int(fg4["overhead_mib"]),
        "GEMMA4_DEFAULT_CONTEXT": int(fg4["default_context"]),
        # Inkling-2
        "INK2_EXTRA_BYTES_PER_POSITION": int(fi2["extra_bytes_per_position"]),
        "INK2_DRAFT_BYTES_PER_POSITION": int(fi2["draft_bytes_per_position"]),
        "INK2_ENGINE_ROLLBACK": int(fi2["engine_rollback"]),
        "INK2_ROLLBACK_MIB_PER_POSITION": float(fi2["rollback_mib_per_position"]),
        "INK2_OVERHEAD_MIB": int(fi2["overhead_mib"]),
        "INK2_FAST_OVERHEAD_MIB": int(fi2["fast_overhead_mib"]),
        "INK2_CONTEXT_STEP": int(fi2["context_step"]),
        "INK2_MIN_CONTEXT": int(fi2["context_min"]),
        "INK2_VISION_WEIGHTS_BYTES": int(fi2["vision_weights_bytes"]),
        "INK2_VISION_SCRATCH_BYTES": int(fi2["vision_scratch_bytes"]),
        "INK2_VISION_SCRATCH_BYTES_PER_TOKEN": int(fi2["vision_scratch_bytes_per_token"]),
        "INK2_VISION_FEATURE_BYTES_PER_ROW": int(fi2["vision_feature_bytes_per_row"]),
        # Shared resource_plan rules
        "FAST_AUTO_CAPS": tuple((int(pair[0]), int(pair[1])) for pair in rules["fast_auto_caps"]),
        "FAST_AUTO_ROCM_PREFIXES": tuple(str(p) for p in rules["fast_auto_rocm_prefixes"]),
        "DEFAULT_RAM_AVAIL_RATIO": float(rules["default_ram_avail_ratio"]),
        "AUTO_DRAFT_TIGHT_MAX_TOTAL_MIB": int(rules["auto_draft_tight_max_total_mib"]),
        "AUTO_DRAFT_16GB_CUSHION_MIB": int(rules["auto_draft_16gb_cushion_mib"]),
        # Qwen4 constants & profiles
        "QWEN4": {
            "ROTG4_SIDECAR_MIB": float(fq4["rotg4_sidecar_mib"]),
            "LOOP_ROTG4_EXTRA_BYTES_PER_TOK": int(fq4["loop_rotg4_extra_bytes_per_tok"]),
            "LOOP_BF16_EXTRA_BYTES_PER_TOK": int(fq4["loop_bf16_extra_bytes_per_tok"]),
            "LOOP_ADAPTER_MIB": float(fq4["loop_adapter_mib"]),
            "LOOP_SCRATCH_MIB": float(fq4["loop_scratch_mib"]),
            "LOOP_FIXED_STATE_PER_EXTRA_MIB": float(fq4["loop_fixed_state_per_extra_mib"]),
            "LOOP_VERIFY_PER_EXTRA_MIB": float(fq4["loop_verify_per_extra_mib"]),
            "RUNTIME_OVERHEAD_MIB": int(fq4["overhead_mib"]),
            "TIGHT_16GB_OVERHEAD_MIB": int(fq4["tight_16gb_overhead_mib"]),
            "TIGHT_12GB_OVERHEAD_MIB": int(fq4["tight_12gb_overhead_mib"]),
            "VRAM_MARGIN_MIB": int(fq4["vram_margin_mib"]),
            "TIGHT_16GB_MARGIN_MIB": int(fq4["tight_16gb_margin_mib"]),
            "TIGHT_12GB_MARGIN_MIB": int(fq4["tight_12gb_margin_mib"]),
            "HOST_EXPERT_CUDA_GAP_MIB": int(fq4["host_expert_cuda_gap_mib"]),
            "HOST_EXPERT_SAFETY_MIB": int(fq4["host_expert_safety_mib"]),
            "HOST_EXPERT_RETRY_STEP_MIB": int(fq4["host_expert_retry_step_mib"]),
            "HOST_EXPERT_RETRIES": int(fq4["host_expert_retries"]),
            "LINUX_16GB_EXTRA_MARGIN_MIB": int(fq4["linux_16gb_extra_margin_mib"]),
            "AUTO_DRAFT_TIGHT_MAX_TOTAL_MIB": int(rules["auto_draft_tight_max_total_mib"]),
            "AUTO_DRAFT_16GB_CUSHION_MIB": int(rules["auto_draft_16gb_cushion_mib"]),
            "DFLASH2_VRAM_GIB": {k: float(v) for k, v in fq4["dflash2_vram_gib"].items()},
            "NATIVE_MTP_VRAM_GIB": float(fq4["native_mtp_vram_gib"]),
            "VISION_Q8_DISK_GIB": float(fq4["vision_q8_disk_gib"]),
            "VISION_Q8_VRAM_GIB": float(fq4["vision_vram_gib"]["q8"]),
            "VISION_MXFP8_VRAM_GIB": float(fq4["vision_vram_gib"]["mxfp8"]),
            "VISION_BF16_VRAM_GIB": float(fq4["vision_vram_gib"]["bf16"]),
            "VISION_VRAM_GIB": {k: float(v) for k, v in fq4["vision_vram_gib"].items()},
            "PLE_TOTAL_ROWS": int(fq4["ple_total_rows"]),
            "PLE_DIM": int(fq4["ple_dim"]),
            "PLE_FP8_GIB": float(fq4["ple_fp8_gib"]),
            "PLE_Q4_GIB": float(fq4["ple_q4_gib"]),
            "PLE_MMAP_RESIDENT_GIB": float(fq4["ple_mmap_resident_gib"]),
            "PLE_FP8_MIN_AVAIL_GIB": float(fq4["ple_fp8_min_avail_gib"]),
            "PLE_Q4_MIN_AVAIL_GIB": float(fq4["ple_q4_min_avail_gib"]),
            "CONTEXT_TIERS": tuple(int(x) for x in fq4["context_tiers"]),
            "MIN_CONTEXT": int(fq4["context_min"]),
            "CONTEXT_STEP": int(fq4["context_step"]),
            "PROFILE_ORDER": tuple(str(c) for c in q4a["profile_order"]),
            "PROFILES": copy.deepcopy(q4a["profiles"]),
            "PROFILE_BY_SLUG": dict(q4a["profile_by_slug"]),
        },
    }


def build_quickstart_projection() -> Dict[str, Any]:
    """Build exact top-level constant projections for ``quickstart/quickstart.py``."""
    raw = _load_raw_catalog()
    limits = raw["limits"]
    rules = raw["gpu_rules"]
    f35 = raw["families"]["qwen35"]
    fg4 = raw["families"]["gemma4"]
    fi2 = raw["families"]["inkling2"]
    fq4 = raw["families"]["qwen4"]
    i2a = raw["inkling2_assets"]
    g4a = raw["gemma4_assets"]
    q4a = raw["qwen4_assets"]
    loop_proj = build_loop_adapter_projection()

    ink2_folder_sizes = {k: int(v) for k, v in i2a["folder_sizes"].items()}
    ink2_image = {
        "revision": str(i2a["image"]["revision"]),
        "files": {k: (int(v[0]), str(v[1])) for k, v in i2a["image"]["files"].items()},
    }
    ink2_get_gb = "%.1f" % (_ink2_download_bytes(i2a, include_image=True) / 1e9)

    q4_legacy_hf = {k: (int(v[0]), str(v[1])) for k, v in q4a["legacy_v1_hf_files"].items()}
    q4_hf = {k: (int(v[0]), str(v[1])) for k, v in q4a["hf_files"].items()}
    q4_hf.update(q4_legacy_hf)

    q4_addon = dict(q4a["addon_files"])
    q4_shared_base = tuple(q4a["shared_base_files"])
    q4_large_shared = (q4_addon["ple4"], q4_addon["ple8"], q4_addon["dflash2"], q4_addon["vision"])
    q4_shared_all = q4_shared_base + q4_large_shared

    model_order = tuple(raw["model_order"])
    q38_keys = tuple(k for k in model_order if raw["models"][k]["family"] == "qwen35")
    q4_keys = tuple(k for k in model_order if raw["models"][k]["family"] == "qwen4")

    q4_model_to_profile = {k: str(raw["models"][k]["profile_slug"]) for k in q4_keys}
    q4_profile_to_model = {v: k for k, v in q4_model_to_profile.items()}

    models_dict: Dict[str, Dict[str, Any]] = {}
    model_file_gb: Dict[str, str] = {}
    model_bytes: Dict[str, Tuple[int, int, int]] = {}
    overhead_mib: Dict[str, int] = {}
    t_models: Dict[str, Dict[str, str]] = {}

    for k in model_order:
        m = raw["models"][k]
        fam = m["family"]
        t_models["m_" + k] = {
            "ja": str(m["i18n"]["ja"]["name"]),
            "en": str(m["i18n"]["en"]["name"]),
        }
        if fam == "qwen35":
            models_dict[k] = {"repo": str(m["hf_repo"]), "need_gb": int(m["need_gb"])}
            model_file_gb[k] = str(m["get_gb"])
            fb = tuple(int(x) for x in m["file_bytes"])
            model_bytes[k] = (fb[0], fb[1], fb[2])
            overhead_mib[k] = int(m["overhead_mib"])
        elif fam == "inkling2":
            models_dict[k] = {
                "repo": str(m["hf_repo"]),
                "revision": str(m.get("hf_revision") or i2a["base_revision"]),
                "need_gb": int(m["need_gb"]),
                "get_gb": ink2_get_gb,
                "model_id": str(m["public_id"]),
            }
            model_file_gb[k] = ink2_get_gb
        elif fam == "gemma4":
            models_dict[k] = {
                "repo": str(m["hf_repo"]),
                "need_gb": int(m["need_gb"]),
                "model_id": str(m["public_id"]),
            }
            model_file_gb[k] = str(m["get_gb"])
        elif fam == "qwen4":
            w_file = str(m["hf_files"]["weights"])
            models_dict[k] = {
                "repo": str(m["hf_repo"]),
                "arch": str(fq4["arch_id"]),
                "profile": str(m["profile_slug"]),
                "weights_file": w_file,
                "legacy_weights_file": str(m["hf_files"]["legacy_weights"]),
                "weights_bytes": q4_hf[w_file][0],
                "weights_sha256": q4_hf[w_file][1],
                "min_vram_mib": int(m["min_vram_mib"]),
                "target_vram_gb": int(m["target_vram_gb"]),
                "need_gb": int(m["need_gb"]),
                "get_gb": str(m["get_gb"]),
                "model_id": str(m["public_id"]),
            }
            model_file_gb[k] = str(m["get_gb"])

    q4_profiles: Dict[str, Dict[str, Any]] = {}
    q4_profile_order = []
    for code in q4a["profile_order"]:
        p = q4a["profiles"][code]
        slug = str(p["slug"])
        q4_profile_order.append(slug)
        q4_profiles[slug] = {
            "code": str(p["code"]),
            "repo": str(q4a["hf_repo"]),
            "file": str(p["default_weights_file"]),
            "legacy_file": str(p["legacy_weights_file"]),
            "model_key": str(p["model_key"]),
            "weights_gib": float(p["weights_gib"]),
            "base_vram_gib": float(p["base_vram_gib"]),
            "vram_1m_df_gib": p["vram_1m_df_gib"],
            "target_vram_gb": int(p["target_vram_gb"]),
            "min_vram_mib": int(p["min_vram_mib"]),
            "target_ctx": int(p["target_ctx"]),
            "moe": str(p["moe_short"]),
            "core": str(p["core_short"]),
        }

    return {
        "MAX_BODY": int(limits["http_max_body_bytes"]),
        "MAX_START_FILE": int(limits["start_file_max_bytes"]),
        "MAX_START_ZIP": int(limits["start_zip_max_bytes"]),
        "CONTROL_MAX_BODY": int(limits["control_max_body_bytes"]),
        "QWEN38_LOOP_MODELS": q38_keys,
        "QWEN4_LOOP_MODELS": q4_keys,
        "LOOP_MODELS": q38_keys + q4_keys,
        "LOOP_REPO": loop_proj["DEFAULT_LOOP_REPO"],
        "LOOP_VERSION": loop_proj["DEFAULT_LOOP_VERSION"],
        "LOOP_FILE": loop_proj["DEFAULT_LOOP_FILENAME"],
        "LOOP_META": loop_proj["DEFAULT_LOOP_META_FILENAME"],
        "LOOP_SHA256": loop_proj["DEFAULT_LOOP_SHA256"],
        "LOOP_URL": loop_proj["DEFAULT_LOOP_URL"],
        "LOOP_META_URL": loop_proj["DEFAULT_LOOP_META_URL"],
        "QWEN4_LOOP_REPO_ID": loop_proj["QWEN4_LOOP_REPO_ID"],
        "QWEN4_LOOP_VERSION": loop_proj["QWEN4_LOOP_VERSION"],
        "QWEN4_LOOP_FILENAME": loop_proj["QWEN4_LOOP_FILENAME"],
        "QWEN4_LOOP_META_FILENAME": loop_proj["QWEN4_LOOP_META_FILENAME"],
        "QWEN4_LOOP_BYTES": loop_proj["QWEN4_LOOP_SIZE_BYTES"],
        "QWEN4_LOOP_SHA256": loop_proj["QWEN4_LOOP_SHA256"],
        "QWEN4_LOOP_LICENSE": loop_proj["QWEN4_LOOP_LICENSE"],
        "QWEN4_LOOP_DEFAULT_OMEGA": loop_proj["QWEN4_LOOP_DEFAULT_OMEGA"],
        "QWEN4_LOOP_URL": loop_proj["QWEN4_LOOP_URL"],
        "QWEN4_LOOP_META_URL": loop_proj["QWEN4_LOOP_META_URL"],
        "INK2_FOLDER_SIZES": ink2_folder_sizes,
        "INK2_IMAGE": ink2_image,
        "INK2_IMAGE_FILE": str(i2a["image_file"]),
        "INK2_FILES_BYTES": (
            ink2_folder_sizes["inkling_2_mini_quality.yskn"],
            ink2_folder_sizes["mtp_d4.yskn"],
        ),
        "INK2_BYTES_PER_POSITION": int(fi2["kv_bytes_per_tok"]),
        "INK2_ROLLBACK_MIB": (int(fi2["default_rollback"]) - int(fi2["engine_rollback"])) * float(fi2["rollback_mib_per_position"]),
        "INK2_OVERHEAD_MIB": int(fi2["overhead_mib"]),
        "INK2_FAST_BYTES_PER_POSITION": int(fi2["fast_bytes_per_position"]),
        "INK2_FAST_OVERHEAD_MIB": int(fi2["fast_overhead_mib"]),
        "INK2_DEFAULT_CONTEXT": int(fi2["default_context"]),
        "INK2_CONTEXT_STEP": int(fi2["context_step"]),
        "INK2_MIN_CONTEXT": int(fi2["context_min"]),
        "INK2_VISION_WEIGHTS_BYTES": int(fi2["vision_weights_bytes"]),
        "INK2_VISION_SCRATCH_BYTES": int(fi2["vision_scratch_bytes"]),
        "INK2_VISION_SCRATCH_BYTES_PER_TOKEN": int(fi2["vision_scratch_bytes_per_token"]),
        "INK2_VISION_FEATURE_BYTES_PER_ROW": int(fi2["vision_feature_bytes_per_row"]),
        "INK2_VISION_IMAGE_TOKENS": int(fi2["vision_image_tokens"]),
        "INK2_VISION_REQUEST_FACTOR": int(fi2["vision_request_factor"]),
        "INK2_FAST_AUTO_CAPS": tuple((int(pair[0]), int(pair[1])) for pair in rules["fast_auto_caps"]),
        "GEMMA4_FILES_BYTES": tuple(int(x) for x in g4a["files_bytes"]),
        "GEMMA4_KV_BYTES_PER_TOKEN": int(fg4["kv_bytes_per_tok"]),
        "GEMMA4_OVERHEAD_MIB": int(fg4["overhead_mib"]),
        "GEMMA4_DEFAULT_CONTEXT": int(fg4["default_context"]),
        "QWEN4_ARCH": str(fq4["arch_id"]),
        "QWEN4_HF_REPO": str(q4a["hf_repo"]),
        "QWEN4_ADDON_FILES": q4_addon,
        "QWEN4_LEGACY_V1_HF_FILES": q4_legacy_hf,
        "QWEN4_HF_FILES": q4_hf,
        "QWEN4_SHARED_BASE_FILES": q4_shared_base,
        "QWEN4_LARGE_SHARED_FILES": q4_large_shared,
        "QWEN4_SHARED_ALL_FILES": q4_shared_all,
        "QWEN4_MODEL_ORDER": q4_keys,
        "QWEN4_MODEL_TO_PROFILE": q4_model_to_profile,
        "QWEN4_PROFILE_TO_MODEL": q4_profile_to_model,
        "QWEN4_PROFILES": q4_profiles,
        "QWEN4_PROFILE_ORDER": tuple(q4_profile_order),
        "QWEN4_ROTG4_BYTES_PER_TOKEN": int(fq4["kv_bytes_per_tok"]),
        "QWEN4_BF16_BYTES_PER_TOKEN": int(fq4["bf16_kv_bytes_per_tok"]),
        "QWEN4_FIXED_STATE_MIB": float(fq4["fixed_state_mib_display"]),
        "QWEN4_ROTG4_SIDECAR_MIB": float(fq4["rotg4_sidecar_mib"]),
        "QWEN4_OVERHEAD_MIB": int(fq4["overhead_mib"]),
        "QWEN4_TIGHT_16GB_OVERHEAD_MIB": int(fq4["tight_16gb_overhead_mib"]),
        "QWEN4_TIGHT_16GB_MARGIN_MIB": int(fq4["tight_16gb_margin_mib"]),
        "QWEN4_TIGHT_12GB_OVERHEAD_MIB": int(fq4["tight_12gb_overhead_mib"]),
        "QWEN4_TIGHT_12GB_MARGIN_MIB": int(fq4["tight_12gb_margin_mib"]),
        "QWEN4_AUTO_DRAFT_TIGHT_MAX_TOTAL_MIB": int(rules["auto_draft_tight_max_total_mib"]),
        "QWEN4_AUTO_DRAFT_16GB_CUSHION_MIB": int(rules["auto_draft_16gb_cushion_mib"]),
        "QWEN4_MIN_CONTEXT": int(fq4["context_min"]),
        "QWEN4_CONTEXT_STEP": int(fq4["context_step"]),
        "QWEN4_PLE_FP8_GIB": float(fq4["ple_fp8_gib"]),
        "QWEN4_PLE_Q4_GIB": float(fq4["ple_q4_gib"]),
        "QWEN4_PLE_MMAP_GIB": float(fq4["ple_mmap_resident_gib"]),
        "QWEN4_PLE_FP8_MIN_AVAIL_GIB": float(fq4["ple_fp8_min_avail_gib"]),
        "QWEN4_PLE_Q4_MIN_AVAIL_GIB": float(fq4["ple_q4_min_avail_gib"]),
        "QWEN4_DFLASH2_GIB": float(fq4["dflash2_vram_gib"]["q8"]),
        "QWEN4_VISION_Q8_DISK_GIB": float(fq4["vision_q8_disk_gib"]),
        "QWEN4_VISION_Q8_GIB": float(fq4["vision_vram_gib"]["q8"]),
        "QWEN4_CONTEXT_TIERS": tuple(int(x) for x in fq4["context_tiers"]),
        "MODELS": models_dict,
        "MODEL_ORDER": model_order,
        "MODEL_KEYS": {str(i + 1): name for i, name in enumerate(model_order)},
        "MODEL_FILE_GB": model_file_gb,
        "MODEL_BYTES": model_bytes,
        "OVERHEAD_MIB": overhead_mib,
        "TIGHT_OVERHEAD_MIB": int(f35["tight_overhead_mib"]),
        "COMPACT_MIN_TOTAL_MIB": int(rules["compact_min_total_mib"]),
        "MIN_TOTAL_MIB": int(rules["min_total_mib"]),
        "QUALITY_MIN_TOTAL_MIB": int(rules["quality_min_total_mib"]),
        "FULL_CONTEXT_MIN_TOTAL_MIB": int(rules["full_context_min_total_mib"]),
        "KV_BYTES_PER_TOKEN": int(f35["kv_bytes_per_tok"]),
        "KV5_BYTES_PER_TOKEN": int(f35["kv5_bytes_per_tok"]),
        "CONTEXT_STEP": int(f35["context_step"]),
        "MIN_CONTEXT": int(f35["context_min"]),
        "HEAD_OFF_BELOW": int(rules["head_off_below"]),
        "MARGIN_MIB": int(rules["margin_mib"]),
        "FULL_CONTEXT": int(f35["max_context"]),
        "MIN_DRIVER": int(rules["min_driver"]),
        "MIN_CUDA_DRIVER_API": int(rules["min_cuda_driver_api"]),
        "T_MODELS": t_models,
    }


def build_chat_html_projection() -> Dict[str, Any]:
    """Build catalog data projection for ``quickstart/chat.html``."""
    raw = _load_raw_catalog()
    known: Dict[str, int] = {}
    qwen4_i18n: Dict[str, Tuple[str, str]] = {}
    text_ja: Dict[str, str] = {}
    text_en: Dict[str, str] = {}

    for key in raw["model_order"]:
        m = raw["models"][key]
        known[key] = 1
        ja = m["i18n"]["ja"]
        en = m["i18n"]["en"]
        if m["family"] == "qwen4":
            name_key, desc_key = m["chat_i18n_keys"]
            qwen4_i18n[key] = (str(name_key), str(desc_key))
            text_ja[str(name_key)] = str(ja.get("chat_name", ja["name"]))
            text_en[str(name_key)] = str(en.get("chat_name", en["name"]))
            text_ja[str(desc_key)] = str(ja["desc"])
            text_en[str(desc_key)] = str(en["desc"])
        else:
            desc_key = str(m.get("chat_desc_key") or ("m_desc_" + key))
            text_ja["m_" + key] = str(ja["name"])
            text_en["m_" + key] = str(en["name"])
            text_ja[desc_key] = str(ja["desc"])
            text_en[desc_key] = str(en["desc"])

    return {
        "BODY_MAX": int(raw["limits"]["http_max_body_bytes"]),
        "KNOWN": known,
        "QWEN4_I18N": qwen4_i18n,
        "TEXT_MODELS": {"ja": text_ja, "en": text_en},
    }


def build_harness_projection() -> Dict[str, Any]:
    """Build catalog projection for ``harness/harness_files/harness.py``."""
    raw = _load_raw_catalog()
    loop_proj = build_loop_adapter_projection()
    fq4 = raw["families"]["qwen4"]

    q38_keys = tuple(k for k in raw["model_order"] if raw["models"][k]["family"] == "qwen35")
    model_order = q38_keys + ("inkling2", "gemma4", "qwen4")
    model_ids: Dict[str, str] = {}
    t_models: Dict[str, Dict[str, str]] = {}
    for k in q38_keys + ("inkling2", "gemma4"):
        m = raw["models"][k]
        model_ids[k] = str(m["public_id"])
        t_models["m_" + k] = {
            "ja": str(m["i18n"]["ja"]["name"]),
            "en": str(m["i18n"]["en"].get("harness_name", m["i18n"]["en"]["name"])),
        }
    model_ids["qwen4"] = "qwen4-35b-a3b"
    t_models["m_qwen4"] = {"ja": "Qwen4-35B-A3B", "en": "Qwen4-35B-A3B"}

    return {
        "MODEL_ORDER": model_order,
        "MODEL_IDS": model_ids,
        "LOOP_MODELS": q38_keys,
        "LOOP_FILE": loop_proj["DEFAULT_LOOP_FILENAME"],
        "LOOP_FILE_QWEN4": loop_proj["QWEN4_LOOP_FILENAME"],
        "LOOP_QWEN4_DIR_CANDIDATES": loop_proj["QWEN4_DIR_CANDIDATES"],
        "QWEN4_ARCH": str(fq4["arch_id"]),
        "MAX_BODY": int(raw["limits"]["http_max_body_bytes"]),
        "T_MODELS": t_models,
        "DEFAULT_CONTEXT_BY_FAMILY": {
            fam: int(fdata["default_context"]) for fam, fdata in raw["families"].items()
        },
    }


__all__ = [
    "CATALOG_PATH",
    "FamilySpec",
    "ModelEntry",
    "load_catalog",
    "get_family",
    "get_model",
    "list_models",
    "detect_family_from_dir",
    "build_loop_adapter_projection",
    "build_gpu_projection",
    "build_quickstart_projection",
    "build_chat_html_projection",
    "build_harness_projection",
]
