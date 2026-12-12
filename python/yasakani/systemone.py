# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Native System One typed judgment scoring (`POST /v1/systemone`) over YASAKANI.

Implements SubQ Snap / TypeSafe System One (`noul`, `choice`, `score`) with
zero generated output tokens (`output_tokens: 0`), single-pass shared prefix
state snapshot/restore (`yskn_q4_state_save` / `yskn_q4_state_restore`), and
full debiasing (`none`, `reverse`, `independent` with bitwise permutation
invariance `|dp| == 0.0`).
"""
from __future__ import annotations

import json
import math
import threading
import uuid
import weakref
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    from .qwen4_tokenizer import IMAGE_PAD_ID, VIDEO_PAD_ID, VISION_END_ID, VISION_START_ID
except ImportError:
    IMAGE_PAD_ID = 248056
    VIDEO_PAD_ID = 248057
    VISION_START_ID = 248053
    VISION_END_ID = 248054

REQUEST_ID_HEADER = "x-typesafe-request-id"
_DEBIAS_MODES = ("none", "reverse", "independent")
_QUESTION_TYPES = ("noul", "choice", "score")
_MAX_IMAGES = 4
_MAX_SLOT_LABELS = 255
_MISSING = object()

SYSTEMONE_SYSTEM = (
    "You are a precise System One judgment engine. Read the Evidence and the "
    "Question with its labeled Options, then reply with ONLY the single slot "
    "label of the single best option. Do not write any explanation, "
    "whitespace, or punctuation."
)


class SystemOneAPIError(Exception):
    """HTTP error raised by System One / Clairic routes (400 / 404)."""

    def __init__(
        self,
        status: int,
        message: str,
        error_type: str = "invalid_request_error",
        code: Optional[str] = None,
    ):
        super().__init__(message)
        self.status = int(status)
        self.message = str(message)
        self.error_type = str(error_type)
        self.code = code


class SystemOneValidationError(Exception):
    """Schema validation error (HTTP 422 with `{"detail": [...]}`)."""

    def __init__(self, details: List[Dict[str, Any]]):
        super().__init__(details[0]["msg"] if details else "validation error")
        self.details = list(details)


def field_error(loc: Sequence[Any], msg: str, err_type: str = "value_error") -> Dict[str, Any]:
    return {"loc": ["body", *loc], "msg": str(msg), "type": str(err_type)}


@dataclass(frozen=True)
class SystemOneQuestion:
    kind: str  # "noul" | "choice" | "score"
    instructions: Any
    labels: Tuple[str, ...]
    descriptions: Tuple[Any, ...]
    legend: Optional[Dict[str, Any]] = None
    deterministic: bool = False


def _normalize_image_item(item: Any) -> Optional[str]:
    """Normalize either a data URL string or `{mediaType, base64}` dict to a data URL string."""
    if isinstance(item, str):
        s = item.strip()
        return s if s else None
    if isinstance(item, dict):
        url = item.get("url")
        if isinstance(url, str) and url.strip():
            return url.strip()
        media_type = item.get("mediaType") or item.get("media_type")
        b64 = item.get("base64") or item.get("data")
        if isinstance(media_type, str) and media_type.strip() and isinstance(b64, str) and b64.strip():
            return f"data:{media_type.strip()};base64,{b64.strip()}"
    return None


def _validate_question(qid: Any, raw: Any) -> Tuple[Optional[SystemOneQuestion], List[Dict[str, Any]]]:
    details: List[Dict[str, Any]] = []
    loc = ["questions", str(qid)]
    if not isinstance(qid, str) or not qid or len(qid) > 100:
        details.append(field_error(loc, "question id must be a non-empty string of at most 100 characters"))
        return None, details
    if not isinstance(raw, dict):
        details.append(field_error(loc, "question must be an object"))
        return None, details

    qtype = raw.get("type")
    if not isinstance(qtype, str) or qtype not in _QUESTION_TYPES:
        details.append(field_error([*loc, "type"], "type must be one of noul, choice, score"))
        return None, details

    instructions = raw.get("instructions", _MISSING)
    if instructions is _MISSING:
        details.append(field_error([*loc, "instructions"], "field required", "missing"))
    elif isinstance(instructions, str):
        if not instructions.strip():
            details.append(field_error([*loc, "instructions"], "instructions must be non-empty"))
    elif not isinstance(instructions, dict):
        details.append(field_error([*loc, "instructions"], "instructions must be a string or object"))

    criteria = raw.get("criteria", _MISSING)
    if qtype == "noul":
        t_desc: Any = "Yes / true."
        f_desc: Any = "No / false."
        if criteria is not _MISSING and criteria is not None:
            if not isinstance(criteria, dict):
                details.append(field_error([*loc, "criteria"], "noul criteria must be an object"))
            else:
                bad_keys = [k for k in criteria.keys() if k not in ("true", "false")]
                if bad_keys:
                    details.append(
                        field_error(
                            [*loc, "criteria"],
                            f"noul criteria may only contain 'true' and 'false', got {bad_keys}",
                        )
                    )
                if "true" in criteria and criteria["true"] is not None:
                    t_desc = criteria["true"]
                if "false" in criteria and criteria["false"] is not None:
                    f_desc = criteria["false"]
        if details:
            return None, details
        return (
            SystemOneQuestion(
                kind="noul",
                instructions=instructions,
                labels=("true", "false"),
                descriptions=(t_desc, f_desc),
                legend=None,
                deterministic=False,
            ),
            [],
        )

    if qtype == "choice":
        if criteria is _MISSING or not isinstance(criteria, dict) or not criteria:
            details.append(field_error([*loc, "criteria"], "choice criteria must be a nonempty object"))
            return None, details
        if len(criteria) > _MAX_SLOT_LABELS:
            details.append(
                field_error([*loc, "criteria"], f"choice supports at most {_MAX_SLOT_LABELS} options")
            )
            return None, details
        labels: List[str] = []
        descs: List[Any] = []
        for k, v in criteria.items():
            if not isinstance(k, str) or not k:
                details.append(field_error([*loc, "criteria", str(k)], "option name must be a non-empty string"))
                continue
            labels.append(k)
            descs.append(v)
        if details:
            return None, details
        return (
            SystemOneQuestion(
                kind="choice",
                instructions=instructions,
                labels=tuple(labels),
                descriptions=tuple(descs),
                legend=None,
                deterministic=(len(labels) == 1),
            ),
            [],
        )

    # qtype == "score"
    if criteria is _MISSING or not isinstance(criteria, list):
        details.append(
            field_error([*loc, "criteria"], "score criteria must be an array of 2 to 10 level descriptions")
        )
        return None, details
    if len(criteria) < 2 or len(criteria) > 10:
        details.append(
            field_error([*loc, "criteria"], "score criteria must contain between 2 and 10 levels")
        )
        return None, details
    if details:
        return None, details
    labels_t = tuple(str(i) for i in range(len(criteria)))
    descs_t = tuple(criteria)
    legend = {str(i): desc for i, desc in enumerate(criteria)}
    return (
        SystemOneQuestion(
            kind="score",
            instructions=instructions,
            labels=labels_t,
            descriptions=descs_t,
            legend=legend,
            deterministic=False,
        ),
        [],
    )


def validate_systemone(
    body: Mapping[str, Any],
    *,
    model_id: str,
    vision_enabled: bool,
) -> Tuple[Any, List[Tuple[str, SystemOneQuestion]], str, List[str]]:
    """Validate `/v1/systemone` payload; raises 404 on unknown model or 422 on schema violations."""
    details: List[Dict[str, Any]] = []

    model = body.get("model")
    if model is not None and not isinstance(model, str):
        details.append(field_error(["model"], "model must be a string"))
    elif isinstance(model, str) and model and model != model_id:
        raise SystemOneAPIError(404, f"model {model} not found", "not_found_error", "model_not_found")

    debias = body.get("debias")
    if debias is None:
        debias = "none"
    elif not isinstance(debias, str) or debias not in _DEBIAS_MODES:
        details.append(field_error(["debias"], "debias must be none, reverse, or independent"))

    state = body.get("state", _MISSING)
    if state is _MISSING:
        details.append(field_error(["state"], "field required", "missing"))

    images_out: List[str] = []
    raw_images = body.get("images")
    if raw_images is not None:
        if not isinstance(raw_images, list):
            details.append(field_error(["images"], "images must be a list"))
        elif len(raw_images) > _MAX_IMAGES:
            details.append(field_error(["images"], f"at most {_MAX_IMAGES} images are allowed"))
        else:
            for idx, item in enumerate(raw_images):
                norm = _normalize_image_item(item)
                if norm is None:
                    details.append(
                        field_error(
                            ["images", idx],
                            "image must be a non-empty data URL or {mediaType, base64} object",
                        )
                    )
                else:
                    images_out.append(norm)

    questions = body.get("questions", _MISSING)
    specs: List[Tuple[str, SystemOneQuestion]] = []
    if questions is _MISSING:
        details.append(field_error(["questions"], "field required", "missing"))
    elif not isinstance(questions, dict) or not questions:
        details.append(field_error(["questions"], "questions must be a nonempty object"))
    else:
        for qid, raw_q in questions.items():
            spec, q_errs = _validate_question(qid, raw_q)
            if q_errs:
                details.extend(q_errs)
            elif spec is not None:
                specs.append((qid, spec))

    if details:
        raise SystemOneValidationError(details)
    if images_out and not vision_enabled:
        raise SystemOneAPIError(400, "images are not supported by this model")
    return state, specs, str(debias), images_out


# ---- Math helpers ---------------------------------------------------------------------------------------------------
def softmax(logits: Sequence[float]) -> List[float]:
    if not logits:
        return []
    if len(logits) == 1:
        return [1.0]
    vals = [float(x) if math.isfinite(float(x)) else -1e9 for x in logits]
    m = max(vals)
    ws = [math.exp(x - m) for x in vals]
    tot = math.fsum(ws)
    if not math.isfinite(tot) or tot <= 0.0:
        n = len(vals)
        return [1.0 / n] * n
    return [w / tot for w in ws]


def order_invariant_softmax(labeled_scores: Sequence[Tuple[str, float]]) -> List[float]:
    """Softmax normalized after sorting weights by option label so floating-point
    summation stays strictly permutation-invariant (`|dp| == 0.0` bitwise)."""
    if len(labeled_scores) < 2 or any(not math.isfinite(score) for _, score in labeled_scores):
        raise ValueError("Need at least two finite scores")
    maximum = max(score for _, score in labeled_scores)
    sorted_weights = [
        math.exp(score - maximum)
        for _, score in sorted(labeled_scores, key=lambda item: item[0])
    ]
    total = math.fsum(sorted_weights)
    return [math.exp(score - maximum) / total for _, score in labeled_scores]


def concentration(probabilities: Sequence[float]) -> float:
    """Normalized negentropy `1 - H(p)/log(k)` in `[0, 1]`, summed in sorted order for invariance."""
    k = len(probabilities)
    if k <= 1:
        return 1.0
    terms = [-p * math.log(p) for p in sorted(probabilities) if p > 0.0]
    h = math.fsum(terms)
    val = 1.0 - h / math.log(k)
    if val < 0.0:
        return 0.0
    if val > 1.0:
        return 1.0
    return val


def systemone_answer(
    spec: SystemOneQuestion,
    probabilities: Sequence[float],
    *,
    order_delta: Optional[float] = None,
) -> Dict[str, Any]:
    probs = [float(p) for p in probabilities]
    if spec.kind == "noul":
        out: Dict[str, Any] = {"type": "noul", "noul": probs[0]}
        if order_delta is not None:
            out["order_delta"] = float(order_delta)
        return out
    if spec.kind == "choice":
        best = max(range(len(probs)), key=lambda i: (probs[i], spec.labels[i]))
        out = {
            "type": "choice",
            "choice": spec.labels[best],
            "probabilities": dict(zip(spec.labels, probs)),
            "confidence": concentration(probs),
        }
        if order_delta is not None:
            out["order_delta"] = float(order_delta)
        return out
    # spec.kind == "score"
    out = {
        "type": "score",
        "score": math.fsum(index * p for index, p in enumerate(probs)),
        "probabilities": dict(zip(spec.labels, probs)),
        "legend": dict(spec.legend or {}),
        "confidence": concentration(probs),
    }
    if order_delta is not None:
        out["order_delta"] = float(order_delta)
    return out


def deterministic_answer(spec: SystemOneQuestion, *, order_delta: Optional[float] = None) -> Dict[str, Any]:
    return systemone_answer(spec, [1.0], order_delta=order_delta)


# ---- Single-token slot label resolver -------------------------------------------------------------------------------
_SLOT_CACHE_LOCK = threading.Lock()
_SLOT_CACHE: "weakref.WeakKeyDictionary[object, Dict[int, Tuple[Tuple[str, ...], Tuple[int, ...]]]]" = (
    weakref.WeakKeyDictionary()
)
_SLOT_CACHE_FALLBACK: Dict[Tuple[int, int], Tuple[Tuple[str, ...], Tuple[int, ...]]] = {}


def _encode_single_token(tokenizer: Any, text: str) -> Optional[int]:
    if hasattr(tokenizer, "tokenize_segment"):
        ids = tokenizer.tokenize_segment(text, allow_special=False)
    elif hasattr(tokenizer, "encode"):
        try:
            ids = tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            ids = tokenizer.encode(text)
    else:
        return None
    if not isinstance(ids, (list, tuple)) or len(ids) != 1:
        return None
    return int(ids[0])


def slot_labels(
    tokenizer: Any,
    suppressed_ids: Sequence[int] = (),
    *,
    limit: int = _MAX_SLOT_LABELS,
) -> Tuple[Tuple[str, ...], Tuple[int, ...]]:
    """Return `(labels, token_ids)` of up to `limit` unique single-token ASCII slot labels
    guaranteed not to intersect `suppressed_ids` or special tokens."""
    sup = frozenset(int(x) for x in suppressed_ids)
    sup_key = hash((len(sup), min(sup) if sup else -1, max(sup) if sup else -1))
    with _SLOT_CACHE_LOCK:
        try:
            bucket = _SLOT_CACHE.get(tokenizer)
            if bucket is not None and sup_key in bucket:
                return bucket[sup_key]
        except TypeError:
            cached = _SLOT_CACHE_FALLBACK.get((id(tokenizer), sup_key))
            if cached is not None:
                return cached

    special = frozenset(getattr(tokenizer, "all_special_ids_set", ()) or ())
    labels: List[str] = []
    tids: List[int] = []
    seen_tids: set[int] = set()
    seen_labels: set[str] = set()

    def _try_add(cand: str) -> bool:
        if not cand or cand in seen_labels:
            return False
        tid = _encode_single_token(tokenizer, cand)
        if tid is None or tid in seen_tids or tid in sup or tid in special:
            return False
        seen_tids.add(tid)
        seen_labels.add(cand)
        labels.append(cand)
        tids.append(tid)
        return True

    # Preferred crisp single-character slots: A..Z, 0..9, a..z (62 slots)
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghijklmnopqrstuvwxyz":
        _try_add(ch)
        if len(labels) >= limit:
            break

    # Extend up to 255 slots with clean short single-token ASCII codes if needed.
    if len(labels) < limit:
        vocab_size = int(getattr(tokenizer, "vocab_size", 0) or 0)
        if vocab_size > 0 and hasattr(tokenizer, "decode"):
            for tid in range(min(vocab_size, 50000)):
                if tid in seen_tids or tid in sup or tid in special:
                    continue
                try:
                    txt = tokenizer.decode([tid], skip_special_tokens=False)
                except TypeError:
                    txt = tokenizer.decode([tid])
                if (
                    isinstance(txt, str)
                    and 1 <= len(txt) <= 4
                    and txt.isascii()
                    and txt.isalnum()
                    and txt not in seen_labels
                ):
                    if _encode_single_token(tokenizer, txt) == tid:
                        seen_tids.add(tid)
                        seen_labels.add(txt)
                        labels.append(txt)
                        tids.append(tid)
                        if len(labels) >= limit:
                            break

    result = (tuple(labels), tuple(tids))
    with _SLOT_CACHE_LOCK:
        try:
            bucket = _SLOT_CACHE.setdefault(tokenizer, {})
            bucket[sup_key] = result
        except TypeError:
            _SLOT_CACHE_FALLBACK[(id(tokenizer), sup_key)] = result
    return result


# ---- Prompt rendering & prefix-sharing tokenization -----------------------------------------------------------------
def _serialize_state(state: Any) -> str:
    if isinstance(state, str):
        return state
    return json.dumps(state, ensure_ascii=False)


def _render_question_suffix(spec: SystemOneQuestion, slot_syms: Sequence[str]) -> str:
    options = [
        {"slot": sym, "label": label, "description": desc}
        for sym, label, desc in zip(slot_syms, spec.labels, spec.descriptions)
    ]
    payload: Dict[str, Any] = {}
    if spec.instructions is not None:
        payload["criterion"] = spec.instructions
    payload["options"] = options
    return (
        "Task:\n"
        + json.dumps(payload, ensure_ascii=False)
        + "\nReply with ONLY the single slot label."
    )


def _render_independent_suffix(
    spec: SystemOneQuestion,
    label: str,
    description: Any,
    binary_slots: Sequence[str],
) -> str:
    payload: Dict[str, Any] = {}
    if spec.instructions is not None:
        payload["criterion"] = spec.instructions
    payload["candidate_option"] = {"label": label, "description": description}
    payload["options"] = [
        {
            "slot": binary_slots[0],
            "label": "true",
            "description": "Match: this candidate option best satisfies the criterion.",
        },
        {
            "slot": binary_slots[1],
            "label": "false",
            "description": "No match: this candidate option does not best satisfy the criterion.",
        },
    ]
    return (
        "Task:\n"
        + json.dumps(payload, ensure_ascii=False)
        + "\nReply with ONLY the single slot label."
    )


def _build_messages(state_text: str, suffix_text: str, image_urls: Sequence[str]) -> List[Dict[str, Any]]:
    body_text = f"Evidence:\n{state_text}\n\n{suffix_text}"
    if not image_urls:
        return [
            {"role": "system", "content": SYSTEMONE_SYSTEM},
            {"role": "user", "content": body_text},
        ]
    parts: List[Dict[str, Any]] = [{"type": "image_url", "image_url": {"url": u}} for u in image_urls]
    parts.append({"type": "text", "text": body_text})
    return [
        {"role": "system", "content": SYSTEMONE_SYSTEM},
        {"role": "user", "content": parts},
    ]


def _encode_prompt(
    runner: Any,
    messages: List[Dict[str, Any]],
    prepared_images: Sequence[Any],
) -> List[int]:
    fmt = getattr(runner, "fmt", None)
    encoder = getattr(fmt, "encoder", None)
    tok = getattr(runner, "tok", None)
    if encoder is not None and tok is not None:
        if prepared_images:
            # Replace image_url parts with Qwen4ChatEncoder's internal {"type": "image", "_q4_img_idx": i}
            norm_msgs: List[Dict[str, Any]] = []
            img_idx = 0
            for m in messages:
                content = m.get("content")
                if isinstance(content, list):
                    parts = []
                    for p in content:
                        if isinstance(p, dict) and p.get("type") == "image_url":
                            parts.append({"type": "image", "_q4_img_idx": img_idx})
                            img_idx += 1
                        else:
                            parts.append(p)
                    norm_msgs.append(dict(m, content=parts))
                else:
                    norm_msgs.append(m)
            segs = encoder.encode(
                norm_msgs,
                add_generation_prompt=True,
                reasoning_effort="off",
            )
            ids_list: List[int] = []
            seq_idx = 0
            for s in segs:
                if not s.text:
                    continue
                if s.allow_special and s.tag.endswith("/image"):
                    pick = getattr(s, "image_idx", None)
                    if pick is None:
                        pick = seq_idx
                    img = prepared_images[pick]
                    seq_idx += 1
                    ids_list.append(VISION_START_ID)
                    ids_list.extend([IMAGE_PAD_ID] * img.n_tokens)
                    ids_list.append(VISION_END_ID)
                else:
                    ids_list.extend(tok.tokenize_segment(s.text, allow_special=s.allow_special))
            return ids_list
        segs = encoder.encode(
            messages,
            add_generation_prompt=True,
            reasoning_effort="off",
        )
        return list(encoder.to_tokens(segs))

    # Generic fallback for non-Qwen4 runners/mocks
    if fmt is not None and hasattr(fmt, "prompt"):
        ids, _ = fmt.prompt(messages, enable_thinking=False)
        return [int(x) for x in np.asarray(ids).ravel().tolist()]
    raise SystemOneAPIError(500, "runner does not expose a compatible chat formatter", "server_error")


def _longest_common_prefix(seqs: Sequence[Sequence[int]]) -> int:
    if not seqs:
        return 0
    lim = min(len(s) for s in seqs)
    first = seqs[0]
    for i in range(lim):
        v = first[i]
        for s in seqs[1:]:
            if s[i] != v:
                return i
    return lim


# ---- Main System One executor ---------------------------------------------------------------------------------------
def run_systemone(
    runner: Any,
    body: Mapping[str, Any],
    *,
    model_id: str,
    clef_adapter: Any = None,
) -> Dict[str, Any]:
    """Execute one `/v1/systemone` request synchronously (caller holds `gen_lock`)."""
    vision_cfg = getattr(runner, "vision", None)
    state, specs, debias, image_urls = validate_systemone(
        body,
        model_id=model_id,
        vision_enabled=(vision_cfg is not None),
    )

    if clef_adapter is not None:
        if image_urls or body.get("videos") or debias != "none":
            raise SystemOneAPIError(400, "Clef supports text/JSON records with debias=none only")
        probabilities, count = clef_adapter.score(runner.engine, runner.tok, body, specs)
        return {
            "model": model_id,
            "answers": {qid: systemone_answer(spec, probabilities[qid]) for qid, spec in specs},
            "usage": {"input_tokens": count, "output_tokens": 0},
        }

    engine = getattr(runner, "engine", None)
    if engine is None or not hasattr(engine, "read_prompt") or not hasattr(engine, "get_logits"):
        raise SystemOneAPIError(
            501,
            "System One / Clairic endpoints require a Qwen4 engine with read_prompt and get_logits",
            "not_implemented_error",
            "unsupported_engine",
        )
    tok = runner.tok
    sup_ids = engine.suppressed_ids() if hasattr(engine, "suppressed_ids") else ()
    all_slot_syms, all_slot_tids = slot_labels(tok, sup_ids)

    prepared_images: List[Any] = []
    if image_urls:
        try:
            prepared_images = list(vision_cfg.prepare_images(image_urls))
        except Exception as ex:
            raise SystemOneAPIError(400, str(ex), "invalid_request_error") from ex

    state_text = _serialize_state(state)

    # Plan all scoring branches for every question before touching the GPU.
    # Each branch is `(prompt_ids, slot_tids_for_branch)`.
    branches: List[Tuple[List[int], Tuple[int, ...]]] = []
    question_plans: List[Tuple[str, SystemOneQuestion, Any]] = []

    max_ctx = int(getattr(engine, "max_ctx", 131072))

    def _add_branch(suffix_text: str, n_slots: int) -> int:
        if n_slots > len(all_slot_syms):
            raise SystemOneValidationError(
                [
                    field_error(
                        ["questions"],
                        f"the served tokenizer supports {len(all_slot_syms)} answer slots; {n_slots} were requested",
                    )
                ]
            )
        msgs = _build_messages(state_text, suffix_text, image_urls)
        ids = _encode_prompt(runner, msgs, prepared_images)
        if len(ids) >= max_ctx:
            raise SystemOneAPIError(
                400,
                f"prompt length {len(ids)} exceeds max_ctx {max_ctx}",
                "invalid_request_error",
                "context_length_exceeded",
            )
        bidx = len(branches)
        branches.append((ids, all_slot_tids[:n_slots]))
        return bidx

    for qid, spec in specs:
        if spec.deterministic:
            question_plans.append((qid, spec, ("deterministic",)))
            continue
        n_opts = len(spec.labels)
        if n_opts > len(all_slot_syms):
            raise SystemOneValidationError(
                [
                    field_error(
                        ["questions", qid, "criteria"],
                        f"the served tokenizer supports {len(all_slot_syms)} answer slots; {n_opts} were requested",
                    )
                ]
            )

        if debias == "independent" and spec.kind == "choice" and n_opts >= 2:
            # Canonical (label, json(desc, sort_keys=True)) execution order guarantees
            # bitwise identical prompt order, prefix state, and reductions -> |dp| == 0.0!
            bin_syms = all_slot_syms[:2]
            sub_indices: List[Tuple[str, int]] = []
            for label, desc in sorted(
                zip(spec.labels, spec.descriptions),
                key=lambda item: (item[0], json.dumps(item[1], sort_keys=True, ensure_ascii=False)),
            ):
                suf = _render_independent_suffix(spec, label, desc, bin_syms)
                bidx = _add_branch(suf, 2)
                sub_indices.append((label, bidx))
            question_plans.append((qid, spec, ("independent", tuple(sub_indices))))
            continue

        syms = all_slot_syms[:n_opts]
        fwd_idx = _add_branch(_render_question_suffix(spec, syms), n_opts)
        if debias in ("reverse", "independent") and n_opts >= 2:
            rev_spec = SystemOneQuestion(
                kind=spec.kind,
                instructions=spec.instructions,
                labels=tuple(reversed(spec.labels)),
                descriptions=tuple(reversed(spec.descriptions)),
                legend=spec.legend,
                deterministic=False,
            )
            rev_idx = _add_branch(_render_question_suffix(rev_spec, syms), n_opts)
            question_plans.append((qid, spec, ("reverse", fwd_idx, rev_idx)))
        else:
            question_plans.append((qid, spec, ("single", fwd_idx)))

    # Execute all branches, prefilling the shared `state` prefix ONCE via native snapshot/restore!
    branch_logits: List[List[float]] = []
    input_tokens = 0
    if branches:
        probe_ids = _encode_prompt(runner, _build_messages(state_text, "__sys1_probe__", image_urls), prepared_images)
        lcp = _longest_common_prefix([probe_ids, *(ids for ids, _ in branches)])
        # Ensure multimodal placeholder tokens stay strictly inside the shared prefix
        if prepared_images:
            for ids, _ in branches:
                if any(t in (IMAGE_PAD_ID, VIDEO_PAD_ID) for t in ids[lcp:]):
                    lcp = 0
                    break

        def _prefill_branch(arr: np.ndarray) -> Tuple[int, int]:
            if prepared_images:
                adapter = getattr(runner, "_adapter", None)
                if adapter is not None and hasattr(adapter, "prefill"):
                    res = adapter.prefill(arr, visual=prepared_images, want_logits=False)
                    return int(res.first_token), int(res.cached_tokens)
                if hasattr(runner, "_prefill_prompt"):
                    class _DummyUsage:
                        vision = None

                    return runner._prefill_prompt(engine, arr, prepared_images, _DummyUsage())
                if vision_cfg is not None and hasattr(engine, "read_prompt_multimodal"):
                    embeds_list = [vision_cfg.encode_with_cache(engine, img) for img in prepared_images]
                    vis_embeds = (
                        embeds_list[0]
                        if len(embeds_list) == 1
                        else np.ascontiguousarray(np.concatenate(embeds_list, axis=0))
                    )
                    grids = [img.grid_thw for img in prepared_images]
                    mm_sig = tuple((img.digest, img.grid_thw) for img in prepared_images)
                    return engine.read_prompt_multimodal(
                        arr, vis_embeds, image_grids_thw=grids, mm_sig=mm_sig
                    )
            return engine.read_prompt(arr)

        can_v2_state = (
            lcp > 0
            and not prepared_images
            and bool(getattr(engine, "supports_state", False))
            and hasattr(engine, "host_buffer")
            and hasattr(engine, "state_bytes")
            and hasattr(engine, "save_state")
            and hasattr(engine, "restore_state")
        )
        can_legacy_snap = (
            not can_v2_state
            and lcp > 0
            and bool(getattr(engine, "supports_state_snapshot", False))
            and hasattr(engine, "save_state")
            and hasattr(engine, "restore_state")
        )

        if can_v2_state:
            prefix_ids = list(branches[0][0][:lcp])
            prefix_arr = np.asarray(prefix_ids, dtype=np.int32)
            last_pred, _ = engine.read_prompt(prefix_arr)
            state_sz = int(engine.state_bytes())
            buf = engine.host_buffer(state_sz)
            saved_n = 0
            try:
                saved_n = int(engine.save_state(buf))
                for ids, slot_tids in branches:
                    engine.restore_state(buf, saved_n, prefix_ids, last_pred)
                    suffix = ids[lcp:]
                    if suffix:
                        engine.prefill(np.asarray(suffix, dtype=np.int32))
                    logits = engine.get_logits(copy=False)
                    branch_logits.append([float(logits[tid]) for tid in slot_tids])
                    input_tokens += len(ids)
            finally:
                if saved_n > 0:
                    # Leave engine cleanly parked at `state` prefix for instant reuse by follow-up passes.
                    try:
                        engine.restore_state(buf, saved_n, prefix_ids, last_pred)
                    except Exception:
                        pass
                try:
                    buf.free()
                except Exception:
                    pass
        elif can_legacy_snap:
            prefix_ids = branches[0][0][:lcp]
            prefix_arr = np.asarray(prefix_ids, dtype=np.int32)
            snap = None
            try:
                _prefill_branch(prefix_arr)
                snap = engine.save_state()

                for ids, slot_tids in branches:
                    engine.restore_state(snap)
                    suffix = ids[lcp:]
                    if suffix:
                        engine.prefill(np.asarray(suffix, dtype=np.int32))
                    logits = engine.get_logits(copy=False)
                    branch_logits.append([float(logits[tid]) for tid in slot_tids])
                    input_tokens += len(ids)
            finally:
                if snap is not None:
                    try:
                        engine.restore_state(snap)
                    except Exception:
                        pass
                    snap.close()
        else:
            for ids, slot_tids in branches:
                arr = np.asarray(ids, dtype=np.int32)
                _prefill_branch(arr)
                logits = engine.get_logits(copy=False)
                branch_logits.append([float(logits[tid]) for tid in slot_tids])
                input_tokens += len(ids)

    answers: Dict[str, Any] = {}
    for qid, spec, plan in question_plans:
        mode = plan[0]
        if mode == "deterministic":
            answers[qid] = deterministic_answer(spec, order_delta=(0.0 if debias != "none" else None))
            continue
        if mode == "single":
            probs = softmax(branch_logits[plan[1]])
            answers[qid] = systemone_answer(spec, probs)
            continue
        if mode == "reverse":
            p_fwd = softmax(branch_logits[plan[1]])
            p_rev = list(reversed(softmax(branch_logits[plan[2]])))
            probs = [0.5 * (a + b) for a, b in zip(p_fwd, p_rev)]
            order_delta = max(abs(a - b) for a, b in zip(p_fwd, p_rev))
            answers[qid] = systemone_answer(spec, probs, order_delta=order_delta)
            continue
        # mode == "independent"
        score_by_label: Dict[str, float] = {}
        for label, bidx in plan[1]:
            pair = branch_logits[bidx]
            score_by_label[label] = float(pair[0]) - float(pair[1])
        labeled_scores = [(label, score_by_label[label]) for label in spec.labels]
        probs = order_invariant_softmax(labeled_scores)
        answers[qid] = systemone_answer(spec, probs, order_delta=0.0)

    return {
        "model": model_id,
        "answers": answers,
        "usage": {"input_tokens": input_tokens, "output_tokens": 0},
    }


def make_request_id() -> str:
    return uuid.uuid4().hex
