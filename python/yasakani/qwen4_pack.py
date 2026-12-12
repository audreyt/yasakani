# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Pure-stdlib Qwen4-35B-A3B model pack planning, shared-sidecar linking, and inspection.

Single source of truth shared by ``quickstart/quickstart.py`` (and embedded directly as
a pre-venv fallback by ``tools/build_quickstart.py``) and runtime helpers.

Capabilities:
- Download planning with zero-duplicate ``qwen4_shared/`` sidecar reuse and v1->v2 upgrade
- Reverse-seeding existing sidecars from ``<storage>/models/*`` into ``<storage>/qwen4_shared/``
  with optional SHA-256 verification
- Hardlink-first sidecar linking with exFAT / cross-device fallback (copy small tokenizer/config
  files locally; emit relative ``../../qwen4_shared/<file>`` paths for multi-GB sidecars)
- Atomic ``yasakani.json`` manifest creation (``.tmp`` + ``os.replace``)
- Folder inspection, v2-over-v1 weight selection, bootability checks, and folder discovery
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

PathLike = Union[str, os.PathLike]

QWEN4_ARCH: str = "qwen4_moe"
QWEN4_CONTAINER_MAGICS: Tuple[bytes, ...] = (b"YQK4", b"YQ4\x00")
QWEN4_DFLASH2_MAGIC: bytes = b"YQD2"
QWEN4_VISION_MAGIC: bytes = b"YQV4"

_PROFILE_ALIASES: Dict[str, str] = {
    "p1": "p1_max32", "p1_max32": "p1_max32", "v2_max32": "p1_max32", "max32": "p1_max32",
    "max-quality": "p1_max32", "max-quality-32gb": "p1_max32", "max-quality-32gb-v2": "p1_max32", "32gb": "p1_max32",
    "p2": "p2_lnord4", "p2_lnord4": "p2_lnord4", "v2_hq24": "p2_lnord4", "lnord4": "p2_lnord4",
    "high-quality": "p2_lnord4", "high-quality-24gb": "p2_lnord4", "high-quality-24gb-v2": "p2_lnord4", "24gb": "p2_lnord4",
    "p3": "p3_lnord3", "p3_lnord3": "p3_lnord3", "v2_q16": "p3_lnord3", "v2_16gb_asym": "p3_lnord3", "lnord3": "p3_lnord3",
    "quality": "p3_lnord3", "quality-16gb": "p3_lnord3", "quality-16gb-v2": "p3_lnord3", "16gb": "p3_lnord3",
    "p4": "p4_lnord2", "p4_lnord2": "p4_lnord2", "v2_light12": "p4_lnord2", "v2_12gb_asym_a": "p4_lnord2",
    "v2_12gb_asym_b": "p4_lnord2", "lnord2": "p4_lnord2",
    "speed-light": "p4_lnord2", "speed-light-12gb": "p4_lnord2", "speed-light-12gb-v2": "p4_lnord2", "12gb": "p4_lnord2",
}


class Qwen4PackCancelled(RuntimeError):
    """Raised when a Qwen4 pack operation is cancelled via ``cancel_event``."""


@dataclass(frozen=True)
class Qwen4DownloadPlan:
    """Structured download/reuse plan for a Qwen4-35B-A3B tier."""

    model_key: str
    profile_slug: str
    target_dir: Path
    shared_dir: Path
    missing_files: Tuple[str, ...]
    linkable_files: Tuple[Tuple[str, Path], ...]
    reverse_seed_files: Tuple[Tuple[str, Path], ...]
    download_bytes: int
    required_free_bytes: int
    ple_file: str
    dflash2_file: Optional[str]
    vision_file: Optional[str]
    shared_files: Tuple[str, ...]
    details: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.details)

    def __getitem__(self, key: str) -> Any:
        return self.details[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.details.get(key, default)


def _default_catalog() -> Dict[str, Any]:
    try:
        from yasakani.models_catalog import build_quickstart_projection  # type: ignore[import-not-found]
        return build_quickstart_projection()
    except ImportError:
        return {}


def _resolve_pack_tables(
    *,
    catalog: Optional[Mapping[str, Any]] = None,
    models: Optional[Mapping[str, Any]] = None,
    hf_files: Optional[Mapping[str, Tuple[int, str]]] = None,
    profiles: Optional[Mapping[str, Any]] = None,
    profile_order: Optional[Sequence[str]] = None,
    profile_to_model: Optional[Mapping[str, str]] = None,
    addon_files: Optional[Mapping[str, str]] = None,
    shared_base_files: Optional[Sequence[str]] = None,
    large_shared_files: Optional[Sequence[str]] = None,
    shared_all_files: Optional[Sequence[str]] = None,
    arch: Optional[str] = None,
) -> Dict[str, Any]:
    cat = dict(catalog) if catalog is not None else _default_catalog()
    eff_addon = dict(addon_files) if addon_files is not None else dict(
        cat.get("QWEN4_ADDON_FILES") or {
            "ple8": "qwen4.ple8",
            "ple4": "qwen4.ple4",
            "dflash2": "q4_dflash2_q8.yskn",
            "vision": "qwen4_vision_q8.yskn",
        }
    )
    eff_shared_base = tuple(shared_base_files) if shared_base_files is not None else tuple(
        cat.get("QWEN4_SHARED_BASE_FILES") or (
            "config.json",
            "encoding_qwen4.py",
            "tiktoken.model",
            "tokenizer_config.json",
        )
    )
    eff_large_shared = tuple(large_shared_files) if large_shared_files is not None else tuple(
        cat.get("QWEN4_LARGE_SHARED_FILES") or (
            eff_addon["ple8"],
            eff_addon["ple4"],
            eff_addon["dflash2"],
            eff_addon["vision"],
        )
    )
    eff_shared_all = tuple(shared_all_files) if shared_all_files is not None else tuple(
        cat.get("QWEN4_SHARED_ALL_FILES") or (eff_shared_base + eff_large_shared)
    )
    eff_profiles = dict(profiles) if profiles is not None else dict(cat.get("QWEN4_PROFILES") or {})
    eff_profile_order = tuple(profile_order) if profile_order is not None else tuple(
        cat.get("QWEN4_PROFILE_ORDER") or ("p1_max32", "p2_lnord4", "p3_lnord3", "p4_lnord2")
    )
    eff_p2m = dict(profile_to_model) if profile_to_model is not None else dict(
        cat.get("QWEN4_PROFILE_TO_MODEL") or {
            "p1_max32": "qwen4_32gb",
            "p2_lnord4": "qwen4_24gb",
            "p3_lnord3": "qwen4_16gb",
            "p4_lnord2": "qwen4_12gb",
        }
    )
    eff_models = dict(models) if models is not None else dict(cat.get("MODELS") or {})
    eff_hf_files = dict(hf_files) if hf_files is not None else dict(cat.get("QWEN4_HF_FILES") or {})
    eff_arch = str(arch or cat.get("QWEN4_ARCH") or QWEN4_ARCH)
    return {
        "MODELS": eff_models,
        "QWEN4_HF_FILES": eff_hf_files,
        "QWEN4_PROFILES": eff_profiles,
        "QWEN4_PROFILE_ORDER": eff_profile_order,
        "QWEN4_PROFILE_TO_MODEL": eff_p2m,
        "QWEN4_ADDON_FILES": eff_addon,
        "QWEN4_SHARED_BASE_FILES": eff_shared_base,
        "QWEN4_LARGE_SHARED_FILES": eff_large_shared,
        "QWEN4_SHARED_ALL_FILES": eff_shared_all,
        "QWEN4_ARCH": eff_arch,
        "QWEN4_PLE_FP8_GIB": float(cat.get("QWEN4_PLE_FP8_GIB", 19.07)),
        "QWEN4_PLE_Q4_GIB": float(cat.get("QWEN4_PLE_Q4_GIB", 9.84)),
        "QWEN4_PLE_MMAP_GIB": float(cat.get("QWEN4_PLE_MMAP_GIB", 1.5)),
        "QWEN4_PLE_FP8_MIN_AVAIL_GIB": float(cat.get("QWEN4_PLE_FP8_MIN_AVAIL_GIB", 22.0)),
        "QWEN4_PLE_Q4_MIN_AVAIL_GIB": float(cat.get("QWEN4_PLE_Q4_MIN_AVAIL_GIB", 12.0)),
    }


def _resolve_model_key(model_or_profile: str, tables: Mapping[str, Any]) -> str:
    models = tables["MODELS"]
    if model_or_profile in models:
        return model_or_profile
    slug = _PROFILE_ALIASES.get(str(model_or_profile or "").strip().lower())
    if slug:
        mk = tables["QWEN4_PROFILE_TO_MODEL"].get(slug)
        if mk and mk in models:
            return mk
    raise KeyError(f"Unknown Qwen4 model key or profile: {model_or_profile!r}")


def read_magic4(path: PathLike) -> bytes:
    """Read the first 4 bytes of ``path`` (or ``b""`` on OSError)."""
    try:
        with open(path, "rb") as fh:
            return fh.read(4)
    except OSError:
        return b""


def read_qwen4_header(path: PathLike) -> Dict[str, Any]:
    """Read only the Qwen4 container's JSON index (q4_format.hpp, 32-byte prefix)."""
    with open(path, "rb") as fh:
        prefix = fh.read(32)
        if len(prefix) != 32 or prefix[:4] not in QWEN4_CONTAINER_MAGICS:
            raise ValueError("not a Qwen4 weights container")
        version, json_len = struct.unpack_from("<IQ", prefix, 4)
        if version != 1 or json_len > os.fstat(fh.fileno()).st_size - 32:
            raise ValueError("unsupported or truncated Qwen4 header")
        header = json.loads(fh.read(json_len).decode("utf-8"))
    if not isinstance(header, dict) or not isinstance(header.get("tensors"), list):
        raise ValueError("Qwen4 header must contain a tensors list")
    return header


def sha256_file_progress(
    path: PathLike,
    *,
    progress: Optional[Callable[[int, int, float, str], None]] = None,
    cancel_event: Any = None,
    filename: Optional[str] = None,
    cancel_exc: type = Qwen4PackCancelled,
    chunk_bytes: int = 4 << 20,
) -> str:
    """Compute hex SHA-256 of ``path`` with optional streaming progress & cancel checks."""
    p = os.fspath(path)
    total = os.path.getsize(p)
    done = 0
    h = hashlib.sha256()
    label = filename or os.path.basename(p)
    with open(p, "rb") as fh:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise cancel_exc("cancelled during SHA-256 verification")
            chunk = fh.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
            done += len(chunk)
            if progress is not None:
                pct = (done * 100.0 / total) if total > 0 else 100.0
                progress(done, total, pct, label)
    return h.hexdigest()


def qwen4_shared_dir(storage_dir: PathLike) -> str:
    """Shared Qwen4 sidecars directory strictly outside ``<storage_dir>/models/``."""
    return os.path.join(os.path.abspath(os.fspath(storage_dir)), "qwen4_shared")


def is_v2_qwen4_weights_name(name: Optional[str]) -> bool:
    """True when filename matches a v2 Qwen4 weights container (``*-v2.yskn`` / ``*_v2.yskn`` / ``*-v2.yq4``)."""
    low = os.path.basename(str(name or "")).lower()
    return low.endswith(("-v2.yskn", "_v2.yskn", "-v2.yq4", "_v2.yq4"))


def qwen4_weights_sort_key(fn: Optional[str]) -> Tuple[int, int, str]:
    """Sort key preferring v2 over v1 and ``.yskn`` over ``.yq4``."""
    low = str(fn or "").lower()
    return (0 if is_v2_qwen4_weights_name(low) else 1, 0 if low.endswith(".yskn") else 1, low)


def _default_ple_plan(
    ram: Optional[Mapping[str, Any]],
    available_ple_files: Optional[Sequence[str]],
    tables: Mapping[str, Any],
) -> Dict[str, Any]:
    fp8_gib = tables["QWEN4_PLE_FP8_GIB"]
    q4_gib = tables["QWEN4_PLE_Q4_GIB"]
    mmap_gib = tables["QWEN4_PLE_MMAP_GIB"]
    fp8_min = tables["QWEN4_PLE_FP8_MIN_AVAIL_GIB"]
    q4_min = tables["QWEN4_PLE_Q4_MIN_AVAIL_GIB"]

    tot_gib = (ram["total_mib"] / 1024.0) if (isinstance(ram, Mapping) and ram.get("total_mib") is not None) else None
    avail_gib = (ram["available_mib"] / 1024.0) if (isinstance(ram, Mapping) and ram.get("available_mib") is not None) else None
    if avail_gib is None and tot_gib is not None:
        avail_gib = tot_gib * 0.72
    has_ple8 = available_ple_files is None or any(str(f).endswith(".ple8") for f in available_ple_files)
    has_ple4 = available_ple_files is None or any(str(f).endswith(".ple4") for f in available_ple_files)
    if avail_gib is None:
        return {
            "mode": "q4_pinned" if has_ple4 else "mmap",
            "file": ".ple4" if has_ple4 else ".ple8",
            "host_gib": q4_gib if has_ple4 else mmap_gib,
            "pinned": bool(has_ple4),
        }
    if tot_gib is not None and tot_gib < fp8_min:
        return {"mode": "mmap", "file": ".ple4" if has_ple4 else ".ple8", "host_gib": mmap_gib, "pinned": False}
    if has_ple8 and avail_gib >= fp8_min and (tot_gib is None or tot_gib >= 30.0):
        return {"mode": "fp8_pinned", "file": ".ple8", "host_gib": fp8_gib, "pinned": True}
    if has_ple4 and avail_gib >= q4_min:
        return {"mode": "q4_pinned", "file": ".ple4", "host_gib": q4_gib, "pinned": True}
    return {"mode": "mmap", "file": ".ple4" if has_ple4 else ".ple8", "host_gib": mmap_gib, "pinned": False}


def infer_qwen4_profile_key(
    meta: Optional[Mapping[str, Any]],
    weights_path: Optional[PathLike],
    *,
    profiles: Optional[Mapping[str, Any]] = None,
    profile_order: Optional[Sequence[str]] = None,
    catalog: Optional[Mapping[str, Any]] = None,
) -> Optional[str]:
    """Infer canonical Qwen4 profile key (``p1_max32`` .. ``p4_lnord2``) from metadata or weights file."""
    tables = _resolve_pack_tables(catalog=catalog, profiles=profiles, profile_order=profile_order)
    eff_order = tables["QWEN4_PROFILE_ORDER"]
    eff_profiles = tables["QWEN4_PROFILES"]

    raw = str((meta or {}).get("profile") or "").strip().lower()
    if raw in _PROFILE_ALIASES:
        return _PROFILE_ALIASES[raw]
    wp = os.fspath(weights_path) if weights_path is not None else None
    if wp and os.path.isfile(wp):
        name = os.path.basename(wp).lower()
        for k in eff_order:
            if k in name:
                return k
        for hint, k in (
            ("max-quality", "p1_max32"), ("max32", "p1_max32"), ("32gb", "p1_max32"),
            ("high-quality", "p2_lnord4"), ("24gb", "p2_lnord4"),
            ("quality", "p3_lnord3"), ("16gb", "p3_lnord3"),
            ("speed-light", "p4_lnord2"), ("12gb", "p4_lnord2"),
        ):
            if hint in name:
                return k
        if eff_profiles:
            try:
                gib = os.path.getsize(wp) / float(1 << 30)
                return min(eff_order, key=lambda k: abs(eff_profiles[k]["weights_gib"] - gib))
            except (OSError, KeyError):
                pass
    return None


def qwen4_file_size_ok(
    path: PathLike,
    filename: str,
    *,
    hf_files: Optional[Mapping[str, Tuple[int, str]]] = None,
    catalog: Optional[Mapping[str, Any]] = None,
) -> bool:
    """True when ``path`` exists and matches the expected exact byte size in ``QWEN4_HF_FILES``."""
    p = os.fspath(path)
    if not os.path.isfile(p):
        return False
    tables = _resolve_pack_tables(catalog=catalog, hf_files=hf_files)
    spec = tables["QWEN4_HF_FILES"].get(filename)
    try:
        sz = os.path.getsize(p)
    except OSError:
        return False
    if spec is None:
        return sz > 0
    return sz == spec[0]


def is_qwen4_model_dir(path: PathLike, *, arch: str = QWEN4_ARCH) -> bool:
    """True when ``path`` is a Qwen4-35B-A3B model folder (``yasakani.json``, ``config.json``, or ``YQK4``/``YQ4\\0``)."""
    p = os.fspath(path) if path else ""
    if not p or not os.path.isdir(p):
        return False
    mf = os.path.join(p, "yasakani.json")
    if os.path.isfile(mf):
        try:
            with open(mf, encoding="utf-8") as fh:
                meta = json.load(fh)
            if isinstance(meta, dict):
                m_arch = str(meta.get("architecture") or meta.get("arch") or "").lower()
                if m_arch == arch:
                    return True
                if m_arch:
                    return False
        except (OSError, ValueError):
            pass
    cf = os.path.join(p, "config.json")
    if os.path.isfile(cf):
        try:
            with open(cf, encoding="utf-8") as fh:
                cfg = json.load(fh)
            if isinstance(cfg, dict):
                mt = str(cfg.get("model_type") or "").lower()
                tcfg = cfg.get("text_config")
                tmt = str(tcfg.get("model_type") or "").lower() if isinstance(tcfg, dict) else ""
                if mt in (arch, "qwen4_moe_text") or tmt in (arch, "qwen4_moe_text"):
                    return True
        except (OSError, ValueError):
            pass
    try:
        for fn in sorted(os.listdir(p)):
            low = fn.lower()
            if low.endswith(".yskn") or low.endswith(".yq4"):
                full = os.path.join(p, fn)
                if os.path.isfile(full) and read_magic4(full) in QWEN4_CONTAINER_MAGICS:
                    return True
    except OSError:
        pass
    return False


def find_reverse_seed_candidate(
    storage_dir: PathLike,
    filename: str,
    *,
    hf_files: Optional[Mapping[str, Tuple[int, str]]] = None,
    catalog: Optional[Mapping[str, Any]] = None,
) -> Optional[str]:
    """Return an existing file under ``<storage_dir>/models/*`` matching ``filename`` and byte size, or None."""
    models_root = os.path.join(os.path.abspath(os.fspath(storage_dir)), "models")
    if not os.path.isdir(models_root):
        return None
    try:
        for d in sorted(os.listdir(models_root)):
            sd = os.path.join(models_root, d)
            if not os.path.isdir(sd):
                continue
            cand = os.path.join(sd, filename)
            if qwen4_file_size_ok(cand, filename, hf_files=hf_files, catalog=catalog):
                return cand
    except OSError:
        pass
    return None


def _existing_sidecar_present(
    storage_dir: PathLike,
    mdir: Optional[PathLike],
    filename: str,
    *,
    hf_files: Optional[Mapping[str, Tuple[int, str]]] = None,
    catalog: Optional[Mapping[str, Any]] = None,
) -> bool:
    shared = qwen4_shared_dir(storage_dir)
    if qwen4_file_size_ok(os.path.join(shared, filename), filename, hf_files=hf_files, catalog=catalog):
        return True
    if mdir and qwen4_file_size_ok(os.path.join(os.fspath(mdir), filename), filename, hf_files=hf_files, catalog=catalog):
        return True
    return find_reverse_seed_candidate(storage_dir, filename, hf_files=hf_files, catalog=catalog) is not None


def reverse_seed_qwen4_shared(
    storage_dir: PathLike,
    source_dir: Optional[Union[PathLike, Sequence[str]]] = None,
    *,
    target_files: Optional[Sequence[str]] = None,
    verify_sha: bool = True,
    progress: Optional[Callable[[int, int, float, str], None]] = None,
    cancel_event: Any = None,
    link_fn: Callable[[str, str], None] = os.link,
    cancel_exc: type = Qwen4PackCancelled,
    hf_files: Optional[Mapping[str, Tuple[int, str]]] = None,
    shared_all_files: Optional[Sequence[str]] = None,
    catalog: Optional[Mapping[str, Any]] = None,
) -> List[str]:
    """Seed matching Qwen4 sidecars from ``source_dir`` or ``<storage_dir>/models/*`` into ``qwen4_shared/``.

    Returns the list of seeded filenames.
    """
    tables = _resolve_pack_tables(
        catalog=catalog, hf_files=hf_files, shared_all_files=shared_all_files
    )
    eff_hf = tables["QWEN4_HF_FILES"]
    shared = qwen4_shared_dir(storage_dir)

    explicit_source: Optional[str] = None
    if source_dir is not None:
        if isinstance(source_dir, (str, os.PathLike)):
            explicit_source = os.path.abspath(os.fspath(source_dir))
        elif target_files is None:
            target_files = source_dir

    if explicit_source is not None:
        if not os.path.isdir(explicit_source):
            return []
        subdirs = [explicit_source]
    else:
        models_root = os.path.join(os.path.abspath(os.fspath(storage_dir)), "models")
        if not os.path.isdir(models_root):
            return []
        try:
            subdirs = [
                os.path.join(models_root, d)
                for d in sorted(os.listdir(models_root))
                if os.path.isdir(os.path.join(models_root, d))
            ]
        except OSError:
            return []

    want = tuple(target_files) if target_files is not None else tables["QWEN4_SHARED_ALL_FILES"]
    seeded: List[str] = []
    for fn in want:
        if cancel_event is not None and cancel_event.is_set():
            raise cancel_exc("cancelled during reverse-seeding")
        dst = os.path.join(shared, fn)
        if qwen4_file_size_ok(dst, fn, hf_files=eff_hf, catalog=catalog):
            continue
        spec = eff_hf.get(fn)
        expected_sha = spec[1] if spec else None
        for sd in subdirs:
            cand = os.path.join(sd, fn)
            if not qwen4_file_size_ok(cand, fn, hf_files=eff_hf, catalog=catalog):
                continue
            if verify_sha and expected_sha:
                got = sha256_file_progress(
                    cand,
                    progress=progress,
                    cancel_event=cancel_event,
                    filename=fn,
                    cancel_exc=cancel_exc,
                )
                if got.lower() != expected_sha.lower():
                    continue
            os.makedirs(shared, exist_ok=True)
            if os.path.lexists(dst):
                try:
                    os.remove(dst)
                except OSError:
                    pass
            try:
                link_fn(cand, dst)
            except OSError:
                tmp = dst + ".seed.tmp"
                shutil.copy2(cand, tmp)
                os.replace(tmp, dst)
            seeded.append(fn)
            break
    return seeded


def plan_qwen4_download(
    storage_dir: PathLike,
    model_key: str,
    *,
    ram: Optional[Mapping[str, Any]] = None,
    ple_file: Optional[str] = None,
    ple_selector: Optional[Callable[[Optional[Mapping[str, Any]]], str]] = None,
    include_dflash2: bool = True,
    include_vision: bool = True,
    upgrade_v2: bool = False,
    catalog: Optional[Mapping[str, Any]] = None,
    models: Optional[Mapping[str, Any]] = None,
    hf_files: Optional[Mapping[str, Tuple[int, str]]] = None,
    addon_files: Optional[Mapping[str, str]] = None,
    shared_base_files: Optional[Sequence[str]] = None,
) -> Qwen4DownloadPlan:
    """Compute exact files to download, reverse-seed, or reuse from ``qwen4_shared/`` for a Qwen4 tier.

    When ``upgrade_v2=True``, existing PLE / DFlash2 / Vision sidecars in ``mdir`` or ``qwen4_shared/``
    are preserved and reused with 0 B re-download so only the new ``*-v2.yskn`` weights file is fetched.
    """
    tables = _resolve_pack_tables(
        catalog=catalog,
        models=models,
        hf_files=hf_files,
        addon_files=addon_files,
        shared_base_files=shared_base_files,
    )
    resolved_key = _resolve_model_key(model_key, tables)
    m = tables["MODELS"][resolved_key]
    eff_hf = tables["QWEN4_HF_FILES"]
    eff_addon = tables["QWEN4_ADDON_FILES"]
    eff_shared_base = tables["QWEN4_SHARED_BASE_FILES"]

    profile_key = m["profile"]
    weights_file = m["weights_file"]
    if ple_file is not None:
        chosen_ple = ple_file
    elif ple_selector is not None:
        chosen_ple = ple_selector(ram)
    else:
        ple_plan = _default_ple_plan(ram, None, tables)
        chosen_ple = eff_addon["ple8"] if ple_plan.get("file") == ".ple8" else eff_addon["ple4"]

    shared = qwen4_shared_dir(storage_dir)
    mdir = os.path.join(os.path.abspath(os.fspath(storage_dir)), "models", resolved_key)

    if upgrade_v2:
        if not _existing_sidecar_present(storage_dir, mdir, chosen_ple, hf_files=eff_hf, catalog=catalog):
            alt_ple = eff_addon["ple4"] if chosen_ple == eff_addon["ple8"] else eff_addon["ple8"]
            if _existing_sidecar_present(storage_dir, mdir, alt_ple, hf_files=eff_hf, catalog=catalog):
                chosen_ple = alt_ple
        if include_dflash2 and not _existing_sidecar_present(
            storage_dir, mdir, eff_addon["dflash2"], hf_files=eff_hf, catalog=catalog
        ):
            include_dflash2 = False
        if include_vision and not _existing_sidecar_present(
            storage_dir, mdir, eff_addon["vision"], hf_files=eff_hf, catalog=catalog
        ):
            include_vision = False

    shared_needed = list(eff_shared_base) + [chosen_ple]
    if include_dflash2:
        shared_needed.append(eff_addon["dflash2"])
    if include_vision:
        shared_needed.append(eff_addon["vision"])

    files_to_download: List[Dict[str, Any]] = []
    files_to_seed: List[Dict[str, Any]] = []
    files_already_cached: List[str] = []
    linkable_pairs: List[Tuple[str, Path]] = []
    seed_pairs: List[Tuple[str, Path]] = []
    total_bytes = 0
    cached_bytes = 0
    shared_total_bytes = 0
    shared_cached_bytes = 0

    w_size, w_sha = eff_hf[weights_file]
    total_bytes += w_size
    w_dst = os.path.join(mdir, weights_file)
    w_ready = qwen4_file_size_ok(w_dst, weights_file, hf_files=eff_hf, catalog=catalog)
    if w_ready:
        files_already_cached.append(weights_file)
        cached_bytes += w_size
    else:
        files_to_download.append({
            "filename": weights_file,
            "dest": w_dst,
            "size_bytes": w_size,
            "sha256": w_sha,
            "shared": False,
        })

    for fn in shared_needed:
        sz, sha = eff_hf[fn]
        total_bytes += sz
        shared_total_bytes += sz
        s_dst = os.path.join(shared, fn)
        if qwen4_file_size_ok(s_dst, fn, hf_files=eff_hf, catalog=catalog):
            files_already_cached.append(fn)
            linkable_pairs.append((fn, Path(s_dst)))
            cached_bytes += sz
            shared_cached_bytes += sz
        else:
            cand = find_reverse_seed_candidate(storage_dir, fn, hf_files=eff_hf, catalog=catalog)
            if cand is not None:
                files_to_seed.append({
                    "filename": fn,
                    "src": cand,
                    "dst": s_dst,
                    "size_bytes": sz,
                    "sha256": sha,
                })
                seed_pairs.append((fn, Path(cand)))
                cached_bytes += sz
                shared_cached_bytes += sz
            else:
                files_to_download.append({
                    "filename": fn,
                    "dest": s_dst,
                    "size_bytes": sz,
                    "sha256": sha,
                    "shared": True,
                })

    net_bytes = sum(item["size_bytes"] for item in files_to_download)
    net_gib = round(net_bytes / float(1 << 30), 2)
    w_gib = round(w_size / float(1 << 30), 2)
    shared_total_gib = round(shared_total_bytes / float(1 << 30), 2)
    shared_rem_bytes = max(0, shared_total_bytes - shared_cached_bytes)
    ple_short = "FP8 .ple8" if chosen_ple.endswith(".ple8") else "Q4 .ple4"
    if shared_rem_bytes == 0 and shared_total_bytes > 0:
        shared_note = (
            "Shared sidecars (%.1f GiB, %s + DFlash2 + Vision) already cached in qwen4_shared/ — "
            "only %.2f GiB weights needed." % (shared_total_gib, ple_short, 0.0 if w_ready else w_gib)
        )
        shared_note_ja = (
            "共通ファイル（約 %.1f GiB・%s・DFlash2・Vision）は qwen4_shared/ に保存済みのため、"
            "重み（%.2f GiB）のみ追加取得します。" % (shared_total_gib, ple_short, 0.0 if w_ready else w_gib)
        )
    else:
        shared_note = (
            "Includes %.1f GiB shared sidecars (%s + DFlash2 + Vision) stored once in qwen4_shared/ "
            "and reused with zero duplication across all Qwen4 tiers." % (shared_total_gib, ple_short)
        )
        shared_note_ja = (
            "共通ファイル約 %.1f GiB（%s・DFlash2・Vision）は qwen4_shared/ に 1 回だけ保存され、"
            "他の Qwen4 ティアでも重複なしで再利用されます。" % (shared_total_gib, ple_short)
        )
    req_free = net_bytes + (1 << 30) if net_bytes > 0 else (256 << 20)
    dflash2_file = eff_addon["dflash2"] if include_dflash2 else None
    vision_file = eff_addon["vision"] if include_vision else None

    details = {
        "model_key": resolved_key,
        "profile": profile_key,
        "repo": m["repo"],
        "mdir": mdir,
        "shared_dir": shared,
        "weights_file": weights_file,
        "ple_file": chosen_ple,
        "dflash2_file": dflash2_file,
        "vision_file": vision_file,
        "shared_files": shared_needed,
        "files_to_download": files_to_download,
        "files_to_seed": files_to_seed,
        "files_already_cached": files_already_cached,
        "total_bytes": total_bytes,
        "cached_bytes": cached_bytes,
        "net_download_bytes": net_bytes,
        "net_download_gib": net_gib,
        "required_free_bytes": req_free,
        "required_free_gib": round(req_free / float(1 << 30), 2),
        "shared_note": shared_note,
        "shared_note_ja": shared_note_ja,
    }
    return Qwen4DownloadPlan(
        model_key=resolved_key,
        profile_slug=profile_key,
        target_dir=Path(mdir),
        shared_dir=Path(shared),
        missing_files=tuple(item["filename"] for item in files_to_download),
        linkable_files=tuple(linkable_pairs),
        reverse_seed_files=tuple(seed_pairs),
        download_bytes=net_bytes,
        required_free_bytes=req_free,
        ple_file=chosen_ple,
        dflash2_file=dflash2_file,
        vision_file=vision_file,
        shared_files=tuple(shared_needed),
        details=details,
    )


def link_qwen4_sidecars(
    storage_or_src_dir: PathLike,
    dst_dir: PathLike,
    filenames: Sequence[str],
    *,
    link_fn: Callable[[str, str], None] = os.link,
    large_shared_files: Optional[Sequence[str]] = None,
    catalog: Optional[Mapping[str, Any]] = None,
) -> Dict[str, str]:
    """Hardlink shared Qwen4 files from ``qwen4_shared/`` (or direct ``src_dir``) into ``dst_dir``.

    When ``os.link`` fails (e.g. exFAT or cross-device), copies small metadata/tokenizer files
    directly into ``dst_dir`` and returns relative paths (e.g. ``../../qwen4_shared/<file>``)
    for large multi-GB sidecars so zero gigabytes are duplicated.
    """
    tables = _resolve_pack_tables(catalog=catalog, large_shared_files=large_shared_files)
    raw_src = os.path.abspath(os.fspath(storage_or_src_dir))
    nested_shared = os.path.join(raw_src, "qwen4_shared")
    if os.path.isdir(nested_shared):
        shared = nested_shared
    elif os.path.isdir(raw_src) and any(os.path.isfile(os.path.join(raw_src, fn)) for fn in filenames):
        shared = raw_src
    else:
        shared = nested_shared

    mdir = os.fspath(dst_dir)
    os.makedirs(mdir, exist_ok=True)
    rel_paths: Dict[str, str] = {}
    large_set = set(tables["QWEN4_LARGE_SHARED_FILES"])
    for fn in filenames:
        src = os.path.join(shared, fn)
        if not os.path.isfile(src):
            continue
        dst = os.path.join(mdir, fn)
        if os.path.isfile(dst):
            try:
                if os.path.samefile(src, dst) or os.path.getsize(dst) == os.path.getsize(src):
                    rel_paths[fn] = fn
                    continue
            except OSError:
                pass
            try:
                os.remove(dst)
            except OSError:
                pass
        try:
            link_fn(src, dst)
            rel_paths[fn] = fn
        except OSError:
            if fn in large_set:
                rel = os.path.relpath(src, mdir).replace("\\", "/")
                rel_paths[fn] = rel
            else:
                shutil.copy2(src, dst)
                rel_paths[fn] = fn
    return rel_paths


def write_qwen4_manifest(
    model_dir: PathLike,
    model_key: str,
    *,
    rel_paths: Optional[Mapping[str, str]] = None,
    sha256_map: Optional[Mapping[str, str]] = None,
    ple_file: Optional[str] = None,
    dflash2_file: Optional[str] = None,
    vision_file: Optional[str] = None,
    selfcheck_src: Optional[PathLike] = None,
    storage_dir: Optional[PathLike] = None,
    catalog: Optional[Mapping[str, Any]] = None,
    models: Optional[Mapping[str, Any]] = None,
    hf_files: Optional[Mapping[str, Tuple[int, str]]] = None,
    addon_files: Optional[Mapping[str, str]] = None,
    shared_all_files: Optional[Sequence[str]] = None,
    arch: Optional[str] = None,
) -> Dict[str, Any]:
    """Write a complete ``yasakani.json`` manifest atomically (``.tmp`` + ``os.replace``)."""
    tables = _resolve_pack_tables(
        catalog=catalog,
        models=models,
        hf_files=hf_files,
        addon_files=addon_files,
        shared_all_files=shared_all_files,
        arch=arch,
    )
    resolved_key = _resolve_model_key(model_key, tables)
    m = tables["MODELS"][resolved_key]
    eff_hf = tables["QWEN4_HF_FILES"]
    eff_addon = tables["QWEN4_ADDON_FILES"]
    eff_shared_all = tables["QWEN4_SHARED_ALL_FILES"]
    eff_arch = tables["QWEN4_ARCH"]

    mdir = os.fspath(model_dir)
    weights_file = m["weights_file"]
    legacy_wf = m.get("legacy_weights_file")
    if (
        legacy_wf
        and not os.path.isfile(os.path.join(mdir, weights_file))
        and os.path.isfile(os.path.join(mdir, legacy_wf))
    ):
        weights_file = legacy_wf
    rels = dict(rel_paths or {})
    files_obj: Dict[str, str] = {"weights": weights_file}

    def _resolve_rel(fn: Optional[str]) -> Optional[str]:
        if not fn:
            return None
        if fn in rels:
            return rels[fn]
        if os.path.isfile(os.path.join(mdir, fn)):
            return fn
        return None

    ple_rel = _resolve_rel(ple_file)
    if ple_rel is None:
        for cand_ple in (eff_addon["ple4"], eff_addon["ple8"]):
            ple_rel = _resolve_rel(cand_ple)
            if ple_rel is not None:
                ple_file = cand_ple
                break
    if ple_rel:
        files_obj["ple"] = ple_rel
        if ple_file and ple_file.endswith(".ple8"):
            files_obj["ple8"] = ple_rel
        elif ple_file and ple_file.endswith(".ple4"):
            files_obj["ple4"] = ple_rel

    df_rel = _resolve_rel(dflash2_file or eff_addon["dflash2"])
    if df_rel:
        files_obj["draft"] = df_rel
        files_obj["dflash2"] = df_rel

    vis_rel = _resolve_rel(vision_file or eff_addon["vision"])
    if vis_rel:
        files_obj["vision"] = vis_rel

    for k, fn in (
        ("tokenizer", "tiktoken.model"),
        ("tokenizer_config", "tokenizer_config.json"),
        ("config", "config.json"),
        ("chat_template", "encoding_qwen4.py"),
    ):
        r = _resolve_rel(fn)
        if r:
            files_obj[k] = r

    sha_out: Dict[str, str] = {}
    known_sha = dict(sha256_map or {})
    all_tracked = [weights_file] + [fn for fn in eff_shared_all if _resolve_rel(fn) is not None]
    for fn in all_tracked:
        rel = weights_file if fn == weights_file else _resolve_rel(fn)
        if not rel:
            continue
        full = os.path.normpath(os.path.join(mdir, rel))
        if not os.path.isfile(full):
            continue
        digest = known_sha.get(fn) or known_sha.get(rel)
        if not digest and fn in eff_hf:
            digest = eff_hf[fn][1]
        if digest:
            sha_out[rel] = digest.lower()

    manifest: Dict[str, Any] = {
        "format_version": 1,
        "architecture": eff_arch,
        "arch": eff_arch,
        "model_id": m.get("model_id") or resolved_key,
        "profile": m["profile"],
        "max_ctx": 1048576,
        "weights": weights_file,
        "ple": ple_rel,
        "dflash2": df_rel,
        "vision": vis_rel,
        "chat_template": files_obj.get("chat_template") or "encoding_qwen4.py",
        "files": files_obj,
        "sha256": sha_out,
    }
    os.makedirs(mdir, exist_ok=True)
    dst = os.path.join(mdir, "yasakani.json")
    tmp = dst + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=False)
        fh.write("\n")
    os.replace(tmp, dst)

    sc_cands: List[str] = []
    if selfcheck_src:
        sc_cands.append(os.fspath(selfcheck_src))
    if storage_dir:
        sdir = qwen4_shared_dir(storage_dir)
        sc_cands.append(os.path.join(sdir, "selfcheck_%s.json" % m["profile"]))
        sc_cands.append(os.path.join(sdir, "selfcheck.json"))
    for sc in sc_cands:
        if sc and os.path.isfile(sc):
            sc_dst = os.path.join(mdir, "selfcheck.json")
            if os.path.abspath(sc) != os.path.abspath(sc_dst):
                shutil.copy2(sc, sc_dst)
            break
    return manifest


def inspect_qwen4_folder(
    model_dir: PathLike,
    *,
    ram: Optional[Mapping[str, Any]] = None,
    ple_planner: Optional[Callable[..., Dict[str, Any]]] = None,
    profiles: Optional[Mapping[str, Any]] = None,
    profile_order: Optional[Sequence[str]] = None,
    arch: str = QWEN4_ARCH,
    catalog: Optional[Mapping[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Inspect a local Qwen4-35B-A3B model folder (weights profile, .ple8/.ple4, DFlash2, Vision YQV4, tokenizer)."""
    path = os.fspath(model_dir) if model_dir else ""
    if not is_qwen4_model_dir(path, arch=arch):
        return None
    tables = _resolve_pack_tables(catalog=catalog, profiles=profiles, profile_order=profile_order, arch=arch)
    meta: Dict[str, Any] = {}
    mf = os.path.join(path, "yasakani.json")
    if os.path.isfile(mf):
        try:
            with open(mf, encoding="utf-8") as fh:
                d = json.load(fh)
            if isinstance(d, dict):
                meta = d
        except (OSError, ValueError):
            pass
    files = meta.get("files") if isinstance(meta.get("files"), dict) else {}

    abs_path = os.path.abspath(path)
    _shared_dirs: List[str] = []
    for _cand_sd in (
        os.path.join(os.path.dirname(abs_path), "qwen4_shared"),
        os.path.join(os.path.dirname(os.path.dirname(abs_path)), "qwen4_shared"),
    ):
        if os.path.isdir(_cand_sd) and _cand_sd not in _shared_dirs:
            _shared_dirs.append(_cand_sd)

    def _find_file(key: str, suffix: str, exclude: Tuple[str, ...] = (), *, search_shared: bool = False) -> Optional[str]:
        if files.get(key):
            cand = os.path.join(path, str(files[key]))
            if os.path.isfile(cand):
                return cand
        dirs = [path] + (_shared_dirs if search_shared else [])
        for cur_dir in dirs:
            try:
                for fn in sorted(os.listdir(cur_dir)):
                    low = fn.lower()
                    if low.endswith(suffix) and not any(ex in low for ex in exclude):
                        full = os.path.join(cur_dir, fn)
                        if os.path.isfile(full):
                            return full
            except OSError:
                pass
        return None

    weights: Optional[str] = None
    if files.get("weights"):
        cand = os.path.join(path, str(files["weights"]))
        if os.path.isfile(cand):
            weights = cand
            if not is_v2_qwen4_weights_name(cand):
                base, ext = os.path.splitext(cand)
                v2_sib = base + "-v2" + ext
                if os.path.isfile(v2_sib) and read_magic4(v2_sib) in QWEN4_CONTAINER_MAGICS:
                    weights = v2_sib
    if weights is None:
        try:
            for fn in sorted(os.listdir(path), key=qwen4_weights_sort_key):
                low = fn.lower()
                if low.endswith(".yskn") or low.endswith(".yq4"):
                    full = os.path.join(path, fn)
                    if os.path.isfile(full) and read_magic4(full) in QWEN4_CONTAINER_MAGICS:
                        weights = full
                        break
        except OSError:
            pass
    if weights is None:
        weights = _find_file("weights", ".yq4", exclude=("dflash", "draft", "mtp", "vision"))
    ple8 = _find_file("ple8", ".ple8", search_shared=True)
    ple4 = _find_file("ple4", ".ple4", search_shared=True)
    draft: Optional[str] = None
    if files.get("draft"):
        cand = os.path.join(path, str(files["draft"]))
        if os.path.isfile(cand):
            draft = cand
    if draft is None:
        for cur_dir in [path] + _shared_dirs:
            try:
                for fn in sorted(os.listdir(cur_dir)):
                    low = fn.lower()
                    if low.endswith(".yq4") or low.endswith(".yskn"):
                        full = os.path.join(cur_dir, fn)
                        if os.path.isfile(full) and read_magic4(full) == QWEN4_DFLASH2_MAGIC:
                            draft = full
                            break
                if draft is None:
                    for fn in sorted(os.listdir(cur_dir)):
                        low = fn.lower()
                        if ("dflash" in low or "draft" in low) and (low.endswith(".yq4") or low.endswith(".yskn")):
                            full = os.path.join(cur_dir, fn)
                            if os.path.isfile(full):
                                draft = full
                                break
            except OSError:
                pass
            if draft is not None:
                break
    vision: Optional[str] = None
    if files.get("vision"):
        cand = os.path.join(path, str(files["vision"]))
        if os.path.isfile(cand):
            vision = cand
    if vision is None:
        for cur_dir in [path] + _shared_dirs:
            try:
                for fn in sorted(os.listdir(cur_dir)):
                    low = fn.lower()
                    if low.endswith(".yskn"):
                        full = os.path.join(cur_dir, fn)
                        if os.path.isfile(full) and read_magic4(full) == QWEN4_VISION_MAGIC:
                            vision = full
                            break
                if vision is None:
                    for fn in sorted(os.listdir(cur_dir)):
                        low = fn.lower()
                        if "vision" in low and low.endswith(".yskn"):
                            full = os.path.join(cur_dir, fn)
                            if os.path.isfile(full):
                                vision = full
                                break
            except OSError:
                pass
            if vision is not None:
                break

    prof_key = infer_qwen4_profile_key(
        meta, weights, profiles=tables["QWEN4_PROFILES"], profile_order=tables["QWEN4_PROFILE_ORDER"], catalog=catalog
    )
    w_gib = round(os.path.getsize(weights) / float(1 << 30), 2) if (weights and os.path.isfile(weights)) else None
    avail_ple = [os.path.basename(p) for p in (ple8, ple4) if p]
    if ple_planner is not None:
        ple_plan = ple_planner(available_ple_files=avail_ple or None)
    else:
        ple_plan = _default_ple_plan(ram, avail_ple or None, tables)
    has_tok = os.path.isfile(os.path.join(path, "tiktoken.model"))
    if not has_tok and files.get("tokenizer"):
        has_tok = os.path.isfile(os.path.join(path, str(files["tokenizer"])))
    if not has_tok:
        has_tok = any(os.path.isfile(os.path.join(sd, "tiktoken.model")) for sd in _shared_dirs)
    return {
        "path": abs_path,
        "name": os.path.basename(abs_path),
        "model_id": str(meta.get("model_id") or os.path.basename(abs_path) or "qwen4-35b-a3b"),
        "profile": prof_key,
        "weights": os.path.basename(weights) if weights else None,
        "weights_generation": ("v2" if is_v2_qwen4_weights_name(weights) else "v1") if weights else None,
        "weights_gib": w_gib,
        "ple8": os.path.basename(ple8) if ple8 else None,
        "ple4": os.path.basename(ple4) if ple4 else None,
        "ple_plan": ple_plan,
        "draft": os.path.basename(draft) if draft else None,
        "vision": os.path.basename(vision) if vision else None,
        "has_tokenizer": has_tok,
    }


def qwen4_installed_weights(
    model_dir: PathLike,
    model_key: Optional[str] = None,
    *,
    models: Optional[Mapping[str, Any]] = None,
    ple_planner: Optional[Callable[..., Dict[str, Any]]] = None,
    profiles: Optional[Mapping[str, Any]] = None,
    profile_order: Optional[Sequence[str]] = None,
    arch: str = QWEN4_ARCH,
    catalog: Optional[Mapping[str, Any]] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Return ``(weights_path, generation)`` for an installed Qwen4 folder (preferring v2 over legacy v1)."""
    mdir = os.fspath(model_dir) if model_dir else ""
    if not mdir or not os.path.isdir(mdir):
        return None, None
    tables = _resolve_pack_tables(
        catalog=catalog, models=models, profiles=profiles, profile_order=profile_order, arch=arch
    )
    eff_models = tables["MODELS"]
    m = eff_models.get(model_key) if model_key else None
    if m and m.get("arch") == tables["QWEN4_ARCH"]:
        v2_fn = m.get("weights_file")
        if v2_fn:
            p2 = os.path.join(mdir, v2_fn)
            if os.path.isfile(p2):
                return p2, "v2"
        v1_fn = m.get("legacy_weights_file")
        if v1_fn:
            p1 = os.path.join(mdir, v1_fn)
            if os.path.isfile(p1):
                return p1, "v1"
    info = inspect_qwen4_folder(
        mdir,
        ple_planner=ple_planner,
        profiles=tables["QWEN4_PROFILES"],
        profile_order=tables["QWEN4_PROFILE_ORDER"],
        arch=tables["QWEN4_ARCH"],
        catalog=catalog,
    )
    if info and info.get("weights"):
        wp = os.path.join(mdir, info["weights"])
        if os.path.isfile(wp):
            return wp, info.get("weights_generation") or ("v2" if is_v2_qwen4_weights_name(wp) else "v1")
    return None, None


def qwen4_folder_bootable(
    model_dir: PathLike,
    model_key: Optional[str] = None,
    *,
    models: Optional[Mapping[str, Any]] = None,
    ple_planner: Optional[Callable[..., Dict[str, Any]]] = None,
    profiles: Optional[Mapping[str, Any]] = None,
    profile_order: Optional[Sequence[str]] = None,
    arch: str = QWEN4_ARCH,
    catalog: Optional[Mapping[str, Any]] = None,
) -> bool:
    """True when ``model_dir`` has a runnable Qwen4 install (v2 or preserved legacy v1) with ``yasakani.json``."""
    mdir = os.fspath(model_dir) if model_dir else ""
    if not mdir or not os.path.isfile(os.path.join(mdir, "yasakani.json")):
        return False
    wp, _gen = qwen4_installed_weights(
        mdir,
        model_key,
        models=models,
        ple_planner=ple_planner,
        profiles=profiles,
        profile_order=profile_order,
        arch=arch,
        catalog=catalog,
    )
    return wp is not None


def discover_qwen4_folders(
    storage_dir: PathLike,
    *,
    ple_planner: Optional[Callable[..., Dict[str, Any]]] = None,
    profiles: Optional[Mapping[str, Any]] = None,
    profile_order: Optional[Sequence[str]] = None,
    arch: str = QWEN4_ARCH,
    catalog: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Scan ``<storage_dir>/models/*`` for locally present Qwen4-35B-A3B model folders."""
    out: List[Dict[str, Any]] = []
    home = os.fspath(storage_dir) if storage_dir else ""
    if not home:
        return out
    models_dir = os.path.join(home, "models")
    if not os.path.isdir(models_dir):
        return out
    try:
        for fn in sorted(os.listdir(models_dir)):
            full = os.path.join(models_dir, fn)
            info = inspect_qwen4_folder(
                full,
                ple_planner=ple_planner,
                profiles=profiles,
                profile_order=profile_order,
                arch=arch,
                catalog=catalog,
            )
            if info is not None:
                out.append(info)
    except OSError:
        pass
    return out


__all__ = [
    "QWEN4_ARCH",
    "QWEN4_CONTAINER_MAGICS",
    "QWEN4_DFLASH2_MAGIC",
    "QWEN4_VISION_MAGIC",
    "Qwen4PackCancelled",
    "Qwen4DownloadPlan",
    "read_magic4",
    "read_qwen4_header",
    "sha256_file_progress",
    "qwen4_shared_dir",
    "is_v2_qwen4_weights_name",
    "qwen4_weights_sort_key",
    "infer_qwen4_profile_key",
    "qwen4_file_size_ok",
    "is_qwen4_model_dir",
    "find_reverse_seed_candidate",
    "reverse_seed_qwen4_shared",
    "plan_qwen4_download",
    "link_qwen4_sidecars",
    "write_qwen4_manifest",
    "inspect_qwen4_folder",
    "qwen4_installed_weights",
    "qwen4_folder_bootable",
    "discover_qwen4_folders",
]
