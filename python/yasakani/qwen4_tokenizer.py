# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Standalone Qwen4 tokenizer, chat encoder, and streaming response/tool parser.

Conforms 100% to the official Qwen4 chat encoding protocol (``encoding_qwen4.py``,
``tokenization_qwen4.py``, ``qwen4_detector.py``) with **no dependency on
``transformers`` or ``torch``** — only ``tiktoken`` and ``numpy`` (optional for
``return_tensors='np'`` and ``ChatFormatter`` numpy arrays).

Key guarantees:
1. **Strict control-token isolation (anti-injection)**: protocol delimiters
   (``<|im_start|>``, ``<|im_end|>``, ``<think>``, ``</think>``, ``<tool_call>``,
   ``</tool_call>``, media tags) are tokenized with ``allow_special=True``; all
   user/system/tool/assistant text payloads are tokenized with
   ``allow_special=False`` so literal markers inside user text never become
   control token IDs.
2. **Exact Qwen4 BPE vocabulary**: 248,044 base tokens from ``tiktoken.model``
   plus 276 special/reserved slots (total ``248,320``).
3. **Token-ID-level streaming separation**: ``Qwen4OutputStream`` splits
   ``<think>...</think>`` reasoning, plain content, and ``<tool_call>...</tool_call>``
   calls by exact control token IDs (not fragile text regexes on control markers),
   with incremental UTF-8 byte decoding so split multibyte characters (Japanese,
   emoji) never emit replacement characters prematurely.
"""
from __future__ import annotations

import codecs
import copy
import hashlib
import json
import os
import re
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any, ClassVar, Dict, List, Literal, Optional, Protocol, Tuple, TypeAlias, runtime_checkable

import numpy as np

__all__ = [
    "IGNORE_INDEX",
    "VOCAB_SIZE",
    "NUM_BASE_TOKENS",
    "NUM_RESERVED_SPECIAL_TOKENS",
    "IM_START",
    "IM_END",
    "ENDOFTEXT",
    "TOOL_CALL_O",
    "TOOL_CALL_C",
    "TOOL_RESP_O",
    "TOOL_RESP_C",
    "THINK_O",
    "THINK_C",
    "VISION_START",
    "VISION_END",
    "IMAGE_PAD",
    "VIDEO_PAD",
    "AUDIO_START",
    "AUDIO_END",
    "AUDIO_PAD",
    "EOS_TEXT_ID",
    "IM_START_ID",
    "IM_END_ID",
    "VISION_START_ID",
    "VISION_END_ID",
    "IMAGE_PAD_ID",
    "VIDEO_PAD_ID",
    "TOOL_CALL_OPEN_ID",
    "TOOL_CALL_CLOSE_ID",
    "THINK_OPEN_ID",
    "THINK_CLOSE_ID",
    "MASK_TOKEN_ID",
    "EOS_IDS",
    "QWEN4_EFFORT_ALIASES",
    "EncodeSegment",
    "CommittedAssistantTurn",
    "Qwen4CommittedTurnCache",
    "make_committed_turn_key",
    "TokenizerProtocol",
    "Qwen4Tokenizer",
    "Qwen4ChatEncoder",
    "Qwen4ChatFormatter",
    "Qwen4StreamDecoder",
    "Qwen4OutputStream",
    "parse_assistant_response_ids",
    "parse_qwen4_tool_call",
]

# ---- Canonical Qwen4 vocabulary & control-token constants -----------------------------------------------------------
NUM_BASE_TOKENS = 248044
NUM_RESERVED_SPECIAL_TOKENS = 276
VOCAB_SIZE = NUM_BASE_TOKENS + NUM_RESERVED_SPECIAL_TOKENS  # 248320

ENDOFTEXT = "<|endoftext|>"
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
TOOL_CALL_O, TOOL_CALL_C = "<tool_call>", "</tool_call>"
TOOL_RESP_O, TOOL_RESP_C = "<tool_response>", "</tool_response>"
THINK_O, THINK_C = "<think>", "</think>"
VISION_START, VISION_END, IMAGE_PAD, VIDEO_PAD = (
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
)
AUDIO_START, AUDIO_END, AUDIO_PAD = "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>"
IGNORE_INDEX = -100

# Canonical IDs (verified against official tokenizer_config.json / config.json)
EOS_TEXT_ID = 248044
IM_START_ID = 248045
IM_END_ID = 248046
VISION_START_ID = 248053
VISION_END_ID = 248054
IMAGE_PAD_ID = 248056
VIDEO_PAD_ID = 248057
TOOL_CALL_OPEN_ID = 248058
TOOL_CALL_CLOSE_ID = 248059
TOOL_RESP_OPEN_ID = 248066
TOOL_RESP_CLOSE_ID = 248067
THINK_OPEN_ID = 248068
THINK_CLOSE_ID = 248069
AUDIO_START_ID = 248070
AUDIO_END_ID = 248071
AUDIO_PAD_ID = 248076
MASK_TOKEN_ID = 248077  # DFlash2 mask_token_id (<|reserved_token_248077|>)

EOS_IDS: Tuple[int, int] = (IM_END_ID, EOS_TEXT_ID)

# Built-in fallback special token table matching official tokenizer_config.json
DEFAULT_ADDED_TOKENS: Dict[int, str] = {
    248044: "<|endoftext|>",
    248045: "<|im_start|>",
    248046: "<|im_end|>",
    248047: "<|object_ref_start|>",
    248048: "<|object_ref_end|>",
    248049: "<|box_start|>",
    248050: "<|box_end|>",
    248051: "<|quad_start|>",
    248052: "<|quad_end|>",
    248053: "<|vision_start|>",
    248054: "<|vision_end|>",
    248055: "<|vision_pad|>",
    248056: "<|image_pad|>",
    248057: "<|video_pad|>",
    248058: "<tool_call>",
    248059: "</tool_call>",
    248060: "<|fim_prefix|>",
    248061: "<|fim_middle|>",
    248062: "<|fim_suffix|>",
    248063: "<|fim_pad|>",
    248064: "<|repo_name|>",
    248065: "<|file_sep|>",
    248066: "<tool_response>",
    248067: "</tool_response>",
    248068: "<think>",
    248069: "</think>",
    248070: "<|audio_start|>",
    248071: "<|audio_end|>",
    248072: "<tts_pad>",
    248073: "<tts_text_bos>",
    248074: "<tts_text_eod>",
    248075: "<tts_text_bos_single>",
    248076: "<|audio_pad|>",
}

# OpenAI-facing reasoning_effort aliases -> Qwen4 native reasoning_effort values
QWEN4_EFFORT_ALIASES: Dict[str, str] = {
    "none": "off",
    "off": "off",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
}

PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

ReasoningEffortType: TypeAlias = Literal["xhigh", "high", "low", "off"] | None


@runtime_checkable
class TokenizerProtocol(Protocol):
    """Contract ``Qwen4ChatEncoder`` needs from a tokenizer."""

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]: ...

    def decode(self, token_ids: int | Sequence[int], **kwargs: Any) -> str: ...


@dataclass
class EncodeSegment:
    """One contiguous chunk of a rendered Qwen4 conversation."""

    text: str
    allow_special: bool
    trainable: bool = False
    tag: str = ""
    image_idx: Optional[int] = None
    token_ids: Optional[Tuple[int, ...]] = None

    def __repr__(self) -> str:
        flag = "S" if self.allow_special else "."
        tr = "T" if self.trainable else "."
        return f"Seg[{flag}{tr} {self.tag}]{self.text!r}"


@dataclass(frozen=True)
class CommittedAssistantTurn:
    """Exact committed token IDs for a recently generated Qwen4 assistant turn."""

    ids_with_think: Tuple[int, ...]
    ids_without_think: Tuple[int, ...]
    raw_reasoning_text: str = ""


def _canonical_tool_args_json(arguments: Any) -> str:
    if arguments is None:
        return "{}"
    if isinstance(arguments, str):
        s = arguments.strip()
        if not s:
            return "{}"
        try:
            parsed = json.loads(s)
        except (json.JSONDecodeError, TypeError, ValueError):
            return s
        return json.dumps(parsed, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    try:
        return json.dumps(arguments, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):
        return str(arguments)


_CommittedTurnKey: TypeAlias = Tuple[bytes, str, Tuple[Tuple[str, str], ...]]


def make_committed_turn_key(
    content: Any,
    tool_calls: Any,
    *,
    parent_digest: bytes,
) -> Optional[_CommittedTurnKey]:
    """Key one assistant turn by its preceding tokens and canonical visible message."""
    if content is None:
        norm_text = ""
    elif isinstance(content, str):
        norm_text = content.strip()
    elif isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                ptype = part.get("type")
                if ptype in ("image", "image_url", "video", "video_url", "audio", "audio_url"):
                    return None
                if ptype in (None, "text"):
                    parts.append(str(part.get("text", "")))
                else:
                    return None
            else:
                return None
        norm_text = "".join(parts).strip()
    else:
        return None

    canon_calls: List[Tuple[str, str]] = []
    if tool_calls:
        if not isinstance(tool_calls, (list, tuple)):
            return None
        for tc in tool_calls:
            if not isinstance(tc, dict):
                return None
            fn = tc.get("function")
            if isinstance(fn, dict):
                name = str(fn.get("name", "") or "")
                raw_args = fn.get("arguments")
            else:
                name = str(tc.get("name", "") or "")
                raw_args = tc.get("arguments")
            canon_calls.append((name, _canonical_tool_args_json(raw_args)))

    if not norm_text and not canon_calls:
        return None
    return (parent_digest, norm_text, tuple(canon_calls))


COMMITTED_TURNS_ENV = "YASAKANI_Q4_COMMITTED_TURNS"


def committed_turns_enabled() -> bool:
    """Whether historical assistant turns are rendered from the committed-token side-table (opt-in, off by default).

    The original table was keyed only by content and tool calls: repeated visible turns could share one entry. When enabled,
    parent-token binding distinguishes those turns, but the 16-entry LRU still evicts old turns. An evicted turn falls back to
    the template even if its generated tokens remain in the live state, so a later prompt may diverge far from its end and
    require a full read. Off, every turn uses the template (as in 0.7.2) and a difference in the last generated turn is left to
    the exact native rollback. ``YASAKANI_Q4_COMMITTED_TURNS=1`` turns the table back on."""
    return (os.environ.get(COMMITTED_TURNS_ENV) or "").strip().lower() in ("1", "on", "true", "yes")


class Qwen4CommittedTurnCache:
    """Thread-safe 16-entry LRU side-table of recently generated Qwen4 assistant turns.

    Reuses generated tokens for best-effort continuation keyed by parent tokens
    and normalized visible content and tool calls. Conflicts disable reuse until
    eviction or clearing, after which a newer generation can match an older
    transcript. Exact replay requires the original generated tokens.
    """

    def __init__(self, maxsize: int = 16):
        self.maxsize = max(1, int(maxsize))
        self._lock = threading.RLock()
        self._entries: OrderedDict[_CommittedTurnKey, Optional[CommittedAssistantTurn]] = OrderedDict()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def record(
        self,
        content: Any,
        tool_calls: Any,
        *,
        parent_ids: Sequence[int] | np.ndarray,
        ids_with_think: Sequence[int],
        ids_without_think: Sequence[int],
        raw_reasoning_text: str = "",
    ) -> bool:
        parent_digest = hashlib.sha256(np.asarray(parent_ids, dtype="<i4").tobytes()).digest()
        key = make_committed_turn_key(content, tool_calls, parent_digest=parent_digest)
        if key is None:
            return False
        w_tup = tuple(int(x) for x in ids_with_think)
        wo_tup = tuple(int(x) for x in ids_without_think)
        if not w_tup or not wo_tup:
            return False
        entry = CommittedAssistantTurn(
            ids_with_think=w_tup,
            ids_without_think=wo_tup,
            raw_reasoning_text=str(raw_reasoning_text or ""),
        )
        with self._lock:
            # Keep conflicting records ineligible until the key is evicted or cleared.
            self._entries[key] = entry if self._entries.get(key, entry) == entry else None
            self._entries.move_to_end(key)
            while len(self._entries) > self.maxsize:
                self._entries.popitem(last=False)
        return True

    def lookup(self, content: Any, tool_calls: Any, *, parent_digest: bytes) -> Optional[CommittedAssistantTurn]:
        key = make_committed_turn_key(content, tool_calls, parent_digest=parent_digest)
        if key is None:
            return None
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
            return entry


def _matches_live_prefix(live: Sequence[int], offset: int, cand: Tuple[int, ...]) -> bool:
    if offset < 0 or offset >= len(live) or not cand:
        return False
    overlap = min(len(live) - offset, len(cand))
    if overlap < 4:
        return False
    for k in range(overlap):
        if int(live[offset + k]) != int(cand[k]):
            return False
    return True


# ---- Official-parity Qwen4ChatEncoder -------------------------------------------------------------------------------
class Qwen4ChatEncoder:
    """Exact Qwen4 chat protocol encoder (segment-based, anti-injection).

    Mirrors ``encoding_qwen4.Qwen4ChatEncoder`` behavior bit-for-bit.
    """

    DEFAULT_TOOL_SYSTEM = ""
    SUPPORTED_ROLES = ("system", "user", "assistant", "tool")
    SUPPORTED_REASONING_EFFORTS = ("xhigh", "high", "low", "off")
    REASONING_INSTRUCTIONS: ClassVar[dict[ReasoningEffortType, str]] = {
        effort_level: f"Reasoning effort is set to {effort_level}."
        for effort_level in SUPPORTED_REASONING_EFFORTS
    }
    THINKING_MAPPING: ClassVar[
        dict[tuple[bool | None, ReasoningEffortType], ReasoningEffortType | None]
    ] = {
        (None, None): "high",
        (None, "off"): "off",
        (None, "low"): "low",
        (None, "high"): "high",
        (None, "xhigh"): "xhigh",
        (False, None): "off",
        (False, "off"): "off",
        (False, "low"): None,
        (False, "high"): None,
        (False, "xhigh"): None,
        (True, None): "high",
        (True, "off"): None,
        (True, "low"): "low",
        (True, "high"): "high",
        (True, "xhigh"): "xhigh",
    }

    def __init__(self, tokenizer: TokenizerProtocol):
        self.tok = tokenizer
        self.strict_arguments = True
        self.reorder_tool_results = True

    @classmethod
    def normalize_thinking_controls(
        cls,
        enable_thinking: bool | None = None,
        reasoning_effort: ReasoningEffortType = "high",
    ) -> ReasoningEffortType:
        if enable_thinking is not None and not isinstance(enable_thinking, bool):
            raise ValueError(
                f"unsupported enable_thinking value: {enable_thinking!r}, expected True, False, or None"
            )
        if reasoning_effort is not None and reasoning_effort not in cls.SUPPORTED_REASONING_EFFORTS:
            raise ValueError(
                f"unsupported reasoning_effort value: {reasoning_effort!r}, expected one of {cls.SUPPORTED_REASONING_EFFORTS}"
            )
        effective = cls.THINKING_MAPPING.get((enable_thinking, reasoning_effort), None)
        if effective is None:
            raise ValueError(
                f"conflict thinking settings: {enable_thinking=} {reasoning_effort=} "
            )
        return effective

    def normalize_messages(
        self,
        messages: Sequence[dict],
        *,
        preserve_thinking: bool | None = True,
    ) -> list[dict]:
        if preserve_thinking is not None and not isinstance(preserve_thinking, bool):
            raise ValueError(
                f"unsupported preserve_thinking value: {preserve_thinking!r}, expected True, False, or None"
            )
        if preserve_thinking is None:
            preserve_thinking = True

        msgs = copy.deepcopy(list(messages))
        for m in msgs:
            if m.get("role") == "developer":
                m["role"] = "system"
            if m.get("role") not in self.SUPPORTED_ROLES:
                raise ValueError(
                    f"unsupported message role: {m.get('role')!r}, expected {self.SUPPORTED_ROLES}"
                )
            if "reasoning_content" not in m and "reasoning" in m:
                m["reasoning_content"] = m["reasoning"]
                del m["reasoning"]

        if not preserve_thinking:
            last_user = next(
                (i for i in range(len(msgs) - 1, -1, -1) if msgs[i].get("role") == "user"),
                -1,
            )
            for i, m in enumerate(msgs):
                if i < last_user and m.get("role") == "assistant":
                    m["reasoning_content"] = []

        if self.reorder_tool_results:
            msgs = self._reorder_tool_results(msgs)
        return msgs

    def encode(
        self,
        messages: Sequence[dict],
        tools: Sequence[dict] | None = None,
        *,
        add_generation_prompt: bool = False,
        enable_thinking: bool | None = None,
        reasoning_effort: ReasoningEffortType = None,
        preserve_thinking: bool | None = True,
        live_fed_ids: Sequence[int] | None = None,
    ) -> list[EncodeSegment]:
        eff = self.normalize_thinking_controls(enable_thinking, reasoning_effort)
        raw_list = list(messages)
        orig_asst_meta: list[tuple[bool, str]] = [
            (
                idx < len(raw_list) - 1,
                self._reasoning_to_text(m.get("reasoning_content", m.get("reasoning"))),
            )
            for idx, m in enumerate(raw_list)
            if isinstance(m, dict) and m.get("role") == "assistant"
        ]
        msgs = self.normalize_messages(raw_list, preserve_thinking=preserve_thinking)
        eff_preserve = True if preserve_thinking is None else bool(preserve_thinking)

        segs: list[EncodeSegment] = []
        tools_norm = self._normalize_tools(tools)

        effort_instructions = self.REASONING_INSTRUCTIONS.get(eff)
        if effort_instructions is not None:
            msgs.insert(0, {"role": "system", "content": effort_instructions})

        tools_target = None
        if tools_norm:
            if msgs and msgs[0].get("role") == "system":
                tools_target = 0
            else:
                msgs.insert(0, {"role": "system", "content": self.DEFAULT_TOOL_SYSTEM})
                tools_target = 0

        last_user = next(
            (idx for idx in range(len(msgs) - 1, -1, -1) if msgs[idx].get("role") == "user"),
            -1,
        )
        turn_cache: Optional[Qwen4CommittedTurnCache] = (
            getattr(self.tok, "committed_turn_cache", None) if committed_turns_enabled() else None
        )
        parent_hash = hashlib.sha256()
        hashed_segments = parent_len = 0
        matching_live = live_fed_ids
        asst_seen = 0

        for i, m in enumerate(msgs):
            role = m.get("role")
            if role == "system":
                self._render_system(segs, m, tools_norm if i == tools_target else None)
            elif role == "user":
                self._render_user(segs, m)
            elif role == "assistant":
                is_hist, orig_reason = (
                    orig_asst_meta[asst_seen] if asst_seen < len(orig_asst_meta) else (i < len(msgs) - 1, "")
                )
                asst_seen += 1
                if is_hist and turn_cache is not None and len(turn_cache) > 0:
                    new_segments = segs[hashed_segments:]
                    if any(s.tag.endswith("/image") for s in new_segments):
                        # The image's actual context also depends on its visual embeddings.
                        turn_cache = None
                    else:
                        new_ids = np.asarray(self.to_tokens(new_segments), dtype="<i4")
                        parent_hash.update(new_ids)
                        end = parent_len + len(new_ids)
                        if matching_live is not None and not np.array_equal(
                            matching_live[parent_len:end], new_ids,
                        ):
                            matching_live = None
                        hashed_segments, parent_len = len(segs), end
                        entry = turn_cache.lookup(
                            m.get("content"), m.get("tool_calls"), parent_digest=parent_hash.digest()
                        )
                        # Clients may echo dropped reasoning as an empty string.
                        # Both forms allow reuse; preserve_thinking controls stripping.
                        orig_r_strip = orig_reason.strip()
                        if entry is not None and (
                            not orig_r_strip or orig_r_strip == entry.raw_reasoning_text.strip()
                        ):
                            keeps_think = eff_preserve or i > last_user
                            chosen_ids = entry.ids_with_think if keeps_think else entry.ids_without_think
                            if (
                                keeps_think and not orig_r_strip and matching_live is not None
                                and not _matches_live_prefix(matching_live, parent_len, entry.ids_with_think)
                                and _matches_live_prefix(matching_live, parent_len, entry.ids_without_think)
                            ):
                                chosen_ids = entry.ids_without_think
                            segs.append(
                                EncodeSegment(
                                    text=self.tok.decode(chosen_ids),
                                    allow_special=True,
                                    trainable=True,
                                    tag="asst/committed",
                                    token_ids=chosen_ids,
                                )
                            )
                            continue
                self._render_assistant(segs, m)
            elif role == "tool":
                self._render_tool(segs, m)
            else:
                raise ValueError(
                    f"unsupported message role: {role!r}, expected {self.SUPPORTED_ROLES}"
                )

        if add_generation_prompt:
            self._sp(segs, f"{IM_START}assistant\n", "gen", trainable=False)
            self._sp(segs, THINK_O, "gen", trainable=False)
            if eff == "off":
                self._sp(segs, THINK_C, "gen", trainable=False)
        return segs

    def render_string(self, messages: Sequence[dict], tools: Sequence[dict] | None = None, **kw: Any) -> str:
        return "".join(s.text for s in self.encode(messages, tools, **kw))

    def to_tokens(self, segments: Sequence[EncodeSegment]) -> list[int]:
        ids: list[int] = []
        for s in segments:
            if s.token_ids is not None:
                ids.extend(s.token_ids)
            elif s.text:
                ids.extend(self.tok.tokenize_segment(s.text, allow_special=s.allow_special))
        return ids

    def to_tokens_and_labels(self, segments: Sequence[EncodeSegment]) -> tuple[list[int], list[int]]:
        ids: list[int] = []
        labels: list[int] = []
        for s in segments:
            if s.token_ids is not None:
                toks = list(s.token_ids)
            elif s.text:
                toks = self.tok.tokenize_segment(s.text, allow_special=s.allow_special)
            else:
                continue
            ids.extend(toks)
            labels.extend(toks if s.trainable else [IGNORE_INDEX] * len(toks))
        return ids, labels

    def render_tokens(self, messages: Sequence[dict], tools: Sequence[dict] | None = None, **kw: Any) -> list[int]:
        return self.to_tokens(self.encode(messages, tools, **kw))

    def render_tokens_and_labels(
        self, messages: Sequence[dict], tools: Sequence[dict] | None = None, **kw: Any
    ) -> tuple[list[int], list[int]]:
        return self.to_tokens_and_labels(self.encode(messages, tools, **kw))

    def _sp(self, segs: list[EncodeSegment], text: str, tag: str, trainable: bool = False) -> None:
        if not text:
            return
        segs.append(EncodeSegment(text, allow_special=True, trainable=trainable, tag=tag))

    def _dt(self, segs: list[EncodeSegment], text: str, tag: str, trainable: bool = False) -> None:
        if not text:
            return
        segs.append(EncodeSegment(text, allow_special=False, trainable=trainable, tag=tag))

    def _render_system(self, segs: list[EncodeSegment], m: dict, tools_norm: list[dict] | None) -> None:
        self._sp(segs, f"{IM_START}system\n", "sys/role")
        content_segs: list[EncodeSegment] = []
        self._render_content(content_segs, m.get("content"), "sys/content", trainable=False)
        segs.extend(content_segs)
        if tools_norm:
            if any(s.text for s in content_segs):
                self._sp(segs, "\n\n", "sys/sep")
            self._render_tools_block(segs, tools_norm)
        self._sp(segs, f"{IM_END}\n", "sys/role")

    def _render_user(self, segs: list[EncodeSegment], m: dict) -> None:
        self._sp(segs, f"{IM_START}user\n", "user/role")
        self._render_content(segs, m.get("content"), "user/content", trainable=False)
        self._sp(segs, f"{IM_END}\n", "user/role")

    def _render_tool(self, segs: list[EncodeSegment], m: dict) -> None:
        self._sp(segs, f"{IM_START}tool\n", "tool/role")
        self._render_content(segs, m.get("content"), "tool/content", trainable=False)
        self._sp(segs, f"\n{IM_END}\n", "tool/role")

    def _render_assistant(self, segs: list[EncodeSegment], m: dict) -> None:
        self._sp(segs, f"{IM_START}assistant\n", "asst/role", trainable=False)
        content = m.get("content")
        reasoning = m.get("reasoning_content")
        tool_calls = m.get("tool_calls") or []

        content_block: list[EncodeSegment] = []
        self._render_content(content_block, content, "asst/content", trainable=True)

        has_non_ws_content = any(
            s.allow_special or (s.text and s.text.strip()) for s in content_block
        )
        if not has_non_ws_content:
            content_block.clear()
        else:
            for segment in content_block:
                if not segment.text:
                    continue
                if segment.allow_special:
                    break
                # Preserve leading '\n' emitted right after </think> while stripping leading spaces/tabs.
                segment.text = segment.text.lstrip(" \t")
                if segment.text:
                    break
            for segment in reversed(content_block):
                if not segment.text:
                    continue
                if segment.allow_special:
                    break
                segment.text = segment.text.rstrip()
                if segment.text:
                    if tool_calls:
                        # Append "\n\n" onto the final text segment so BPE PAT_STR merges trailing punctuation + "\n\n"
                        # (e.g. ".\n\n" -> token 382) identically to model generation.
                        segment.text = segment.text + "\n\n"
                    break
            if tool_calls and content_block and content_block[-1].allow_special:
                content_block.append(EncodeSegment("\n\n", False, True, "asst/sep"))

        self._sp(segs, THINK_O, "asst/think", trainable=True)
        r_text = self._reasoning_to_text(reasoning)
        if r_text and r_text.strip():
            self._dt(segs, r_text, "asst/think", trainable=True)
        self._sp(segs, THINK_C, "asst/think", trainable=True)

        if content_block:
            segs.extend(content_block)
        elif tool_calls:
            self._dt(segs, "\n", "asst/sep", trainable=True)
        for tc in tool_calls:
            segs.extend(self._tool_call_segments(tc, trainable=True))

        self._sp(segs, IM_END, "asst/role", trainable=True)
        self._sp(segs, "\n", "asst/role", trainable=False)

    def _tool_call_segments(self, tc: dict, *, trainable: bool) -> list[EncodeSegment]:
        name, arguments = self._tc_fields(tc)
        pairs = self._normalize_arguments(arguments)
        body = ["<function=", name, ">\n"]
        for k, v in pairs:
            body.extend(
                (
                    "<parameter=",
                    self._as_text(k),
                    ">\n",
                    self._as_text(v),
                    "\n</parameter>\n",
                )
            )
        body.append("</function>\n")
        return [
            EncodeSegment(f"{TOOL_CALL_O}\n", True, trainable, "tc/open"),
            EncodeSegment("".join(body), False, trainable, "tc/body"),
            EncodeSegment(TOOL_CALL_C, True, trainable, "tc/close"),
        ]

    @staticmethod
    def _tool_call_id_index(tool_calls: Any) -> dict[str, tuple[int, Any]]:
        index: dict[str, tuple[int, Any]] = {}
        if not isinstance(tool_calls, list):
            return index
        for position, tool_call in enumerate(tool_calls, start=1):
            if not isinstance(tool_call, dict):
                continue
            call_id = tool_call.get("id")
            if call_id is None:
                continue
            key = str(call_id)
            if key in index:
                continue
            function = tool_call.get("function")
            name = (
                function.get("name")
                if isinstance(function, dict)
                else tool_call.get("name")
            )
            index[key] = (position, name)
        return index

    def _reorder_tool_results(self, messages: list[dict]) -> list[dict]:
        out: list[dict] = []
        id_index: dict[str, tuple[int, Any]] = {}
        i, n = 0, len(messages)
        while i < n:
            m = messages[i]
            role = m.get("role")
            if role == "assistant":
                id_index = self._tool_call_id_index(m.get("tool_calls"))
                out.append(m)
                i += 1
                continue
            if role != "tool":
                out.append(m)
                i += 1
                continue
            run, off, unresolved = [], 0, False
            while i < n and messages[i].get("role") == "tool":
                tm = messages[i]
                cid = tm.get("tool_call_id", tm.get("id"))
                matched = id_index.get(str(cid)) if cid is not None else None
                if matched is None:
                    unresolved = True
                    run.append((None, off, tm, None))
                else:
                    pos, name = matched
                    run.append((pos, off, tm, name))
                off += 1
                i += 1
            if unresolved:
                out.extend(t[2] for t in run)
            else:
                run.sort(key=lambda t: (t[0], t[1]))
                for _, _, tool_message, name in run:
                    resolved = dict(tool_message)
                    if name is not None:
                        resolved["tool"] = name
                        if "name" in resolved:
                            resolved["name"] = name
                    out.append(resolved)
        return out

    @staticmethod
    def _tc_fields(tc: dict) -> tuple[str, Any]:
        if "function" in tc and isinstance(tc["function"], dict):
            fn = tc["function"]
            return fn.get("name", ""), fn.get("arguments")
        return tc.get("name", ""), tc.get("arguments")

    def _normalize_arguments(self, arguments: Any) -> list[tuple[str, Any]]:
        if arguments is None:
            return []
        if isinstance(arguments, str):
            s = arguments.strip()
            if s == "":
                return []
            try:
                arguments = json.loads(s)
            except json.JSONDecodeError:
                if self.strict_arguments:
                    raise ValueError(f"tool arguments not valid JSON: {arguments!r}")
                return [("", arguments)]
        if isinstance(arguments, dict):
            return list(arguments.items())
        if isinstance(arguments, list):
            pairs: list[tuple[str, Any]] = []
            for item in arguments:
                if isinstance(item, dict):
                    pairs.extend(item.items())
                elif self.strict_arguments:
                    raise ValueError(f"list argument element must be dict, got {item!r}")
            return pairs
        if self.strict_arguments:
            raise ValueError(f"unsupported arguments type: {type(arguments)}")
        return [("", arguments)]

    @staticmethod
    def _as_text(v: Any) -> str:
        if isinstance(v, str):
            return v
        return json.dumps(v, ensure_ascii=False)

    @classmethod
    def _reasoning_to_text(cls, reasoning: Any) -> str:
        if reasoning is None:
            return ""
        if isinstance(reasoning, str):
            return reasoning
        if isinstance(reasoning, list):
            out: list[str] = []
            for part in reasoning:
                if isinstance(part, str):
                    out.append(part)
                elif isinstance(part, dict) and part.get("type") in (None, "text"):
                    out.append(part.get("text", ""))
                else:
                    out.append(cls._as_text(part))
            return "".join(out)
        return cls._as_text(reasoning)

    def _render_tools_block(self, segs: list[EncodeSegment], tools_norm: list[dict]) -> None:
        self._sp(
            segs,
            "# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            "<tools>\n",
            "tools/prose",
        )
        for t in tools_norm:
            self._dt(segs, json.dumps(t, ensure_ascii=False), "tools/schema")
            self._sp(segs, "\n", "tools/sep")
        self._sp(
            segs,
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
            "tools/prose2",
        )
        self._sp(segs, f"{TOOL_CALL_O}\n", "tools/ex")
        self._dt(
            segs,
            "<function={function-name}>\n"
            "<parameter={parameter-name}>\n"
            "{parameter-value}\n"
            "</parameter>\n"
            "</function>\n",
            "tools/ex",
        )
        self._sp(segs, TOOL_CALL_C, "tools/ex")

    @staticmethod
    def _normalize_tools(tools: Sequence[dict] | None) -> list[dict]:
        if not tools:
            return []
        out = []
        for t in tools:
            if isinstance(t, dict) and t.get("type") == "function" and "function" in t:
                out.append(t)
            elif isinstance(t, dict) and "function" in t:
                out.append({"type": "function", "function": t["function"]})
            elif isinstance(t, dict):
                out.append({"type": "function", "function": t})
            else:
                raise ValueError(f"unsupported tool spec: {t!r}")
        return out

    def _render_content(self, segs: list[EncodeSegment], content: Any, tag: str, *, trainable: bool) -> None:
        if content is None:
            return
        if isinstance(content, str):
            self._dt(segs, content, tag, trainable=trainable)
            return
        if isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    self._dt(segs, part, tag, trainable=trainable)
                    continue
                ptype = part.get("type")
                if ptype == "text":
                    self._dt(segs, part.get("text", ""), tag, trainable=trainable)
                elif ptype in ("image", "image_url"):
                    raw_idx = part.get("_q4_img_idx")
                    img_idx = int(raw_idx) if isinstance(raw_idx, int) and not isinstance(raw_idx, bool) else None
                    segs.append(
                        EncodeSegment(
                            f"{VISION_START}{IMAGE_PAD}{VISION_END}",
                            allow_special=True,
                            trainable=False,
                            tag=f"{tag}/image",
                            image_idx=img_idx,
                        )
                    )
                elif ptype in ("video", "video_url"):
                    self._sp(segs, f"{VISION_START}{VIDEO_PAD}{VISION_END}", f"{tag}/video")
                elif ptype in ("audio", "audio_url"):
                    self._sp(segs, f"{AUDIO_START}{AUDIO_PAD}{AUDIO_END}", f"{tag}/audio")
                else:
                    raise ValueError(f"unsupported content part type: {ptype!r}")
            return
        self._dt(segs, self._as_text(content), tag, trainable=trainable)


# ---- Standalone Qwen4Tokenizer (tiktoken only, no transformers) -----------------------------------------------------
class Qwen4Tokenizer:
    """Dependency-free Qwen4 BPE tokenizer backed directly by ``tiktoken``.

    API-compatible with official ``tokenization_qwen4.Qwen4Tokenizer`` (including
    ``tokenize_segment``, ``encode``, ``decode``, ``apply_chat_template``,
    ``special_tokens``, ``eos_token_id``, ``pad_token_id``) and with YASAKANI's
    ``TokenMaskCache`` (``vocab_size``, ``decode_batch``).
    """

    num_reserved_special_tokens = NUM_RESERVED_SPECIAL_TOKENS
    pat_str = PAT_STR

    def __init__(
        self,
        vocab_file: str | os.PathLike[str],
        *,
        bos_token: str | None = None,
        eos_token: str | None = IM_END,
        unk_token: str | None = None,
        pad_token: str | None = ENDOFTEXT,
        added_tokens_decoder: dict[str | int, Any] | None = None,
    ):
        vocab_path = Path(vocab_file)
        if not vocab_path.is_file():
            raise ValueError(f"missing vocabulary file: {vocab_file}")

        known_specials: dict[int, str] = dict(DEFAULT_ADDED_TOKENS)
        if added_tokens_decoder is not None:
            known_specials = {}
            for token_id, token in added_tokens_decoder.items():
                if isinstance(token, dict):
                    content = str(token.get("content", ""))
                elif hasattr(token, "content"):
                    content = str(token.content)
                else:
                    content = str(token)
                known_specials[int(token_id)] = content

        try:
            import tiktoken
            from tiktoken.load import load_tiktoken_bpe
        except ImportError as ex:
            raise ImportError(
                "Qwen4Tokenizer needs tiktoken: pip install tiktoken>=0.7"
            ) from ex

        self.vocab_file = str(vocab_path)
        mergeable_ranks = load_tiktoken_bpe(self.vocab_file)
        self.num_base_tokens = len(mergeable_ranks)
        first_special = self.num_base_tokens
        final_vocab_size = first_special + self.num_reserved_special_tokens

        self.special_tokens: dict[str, int] = {
            known_specials.get(token_id, f"<|reserved_token_{token_id}|>"): token_id
            for token_id in range(first_special, final_vocab_size)
        }
        self._id_to_special: dict[int, str] = {v: k for k, v in self.special_tokens.items()}

        self.model = tiktoken.Encoding(
            name=vocab_path.name,
            pat_str=self.pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        self.n_words = self.model.n_vocab
        if self.n_words != VOCAB_SIZE:
            raise ValueError(f"unexpected Qwen4 vocabulary size: {self.n_words} (expected {VOCAB_SIZE})")

        self.bos_token = bos_token
        self.eos_token = eos_token
        self.pad_token = pad_token
        self.unk_token = unk_token

        self.bos_id = self.special_tokens.get(bos_token) if bos_token is not None else None
        self.eos_id = self.special_tokens.get(eos_token) if eos_token is not None else None
        self.pad_id = self.special_tokens.get(pad_token) if pad_token is not None else None
        self.unk_id = self.special_tokens.get(unk_token) if unk_token is not None else None

        self.all_special_ids_set: set[int] = set(self.special_tokens.values())
        self._single_token_texts: list[str] | None = None
        self.opencc: Any = None
        self.committed_turn_cache = Qwen4CommittedTurnCache(maxsize=16)

    @classmethod
    def from_dir(cls, folder: str | os.PathLike[str]) -> "Qwen4Tokenizer":
        """Load directly from a model folder containing ``tiktoken.model`` (+ optional ``tokenizer_config.json``)."""
        root = Path(folder)
        vocab_file = root / "tiktoken.model"
        if not vocab_file.is_file():
            raise FileNotFoundError(f"Qwen4 tiktoken.model not found in {root}")
        cfg_file = root / "tokenizer_config.json"
        if cfg_file.is_file():
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            return cls(
                vocab_file=vocab_file,
                bos_token=cfg.get("bos_token"),
                eos_token=cfg.get("eos_token", IM_END),
                unk_token=cfg.get("unk_token"),
                pad_token=cfg.get("pad_token", ENDOFTEXT),
                added_tokens_decoder=cfg.get("added_tokens_decoder"),
            )
        return cls(vocab_file=vocab_file)

    @property
    def vocab_size(self) -> int:
        return self.n_words

    def get_vocab_size(self, with_added_tokens: bool = True) -> int:
        return self.n_words if with_added_tokens else self.num_base_tokens

    @property
    def bos_token_id(self) -> int | None:
        return self.bos_id

    @property
    def eos_token_id(self) -> int | None:
        return self.eos_id

    @property
    def pad_token_id(self) -> int | None:
        return self.pad_id

    @property
    def unk_token_id(self) -> int | None:
        return self.unk_id

    def token_to_id(self, token: str) -> int | None:
        if token in self.special_tokens:
            return self.special_tokens[token]
        raw = token.encode("utf-8")
        return self.model._mergeable_ranks.get(raw)

    def _encode_text_piece(self, text: str, *, allow_special: bool) -> list[int]:
        if allow_special:
            return self.model.encode(text, allowed_special="all")
        return self.model.encode(text, disallowed_special=())

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        return self._encode_text_piece(text, allow_special=allow_special)

    def encode(
        self,
        text: str,
        text_pair: str | None = None,
        *,
        allow_special_tokens: bool = True,
        add_special_tokens: bool = True,
        padding: bool | str = False,
        truncation: bool | str | None = None,
        max_length: int | None = None,
        return_tensors: str | None = None,
    ) -> list[int] | np.ndarray:
        """Encode ``text`` (and optional ``text_pair``) matching ``tokenization_qwen4.Qwen4Tokenizer.encode``.

        Note: ``add_special_tokens`` is accepted for HF API parity (Qwen4 has
        ``add_bos_token=False`` and no implicit EOS insertion on ``encode``).
        """
        _ = add_special_tokens
        ids = self._encode_text_piece(text, allow_special=allow_special_tokens)
        if text_pair is not None:
            ids = ids + self._encode_text_piece(text_pair, allow_special=allow_special_tokens)

        # Match HF prepare_for_model behavior: max_length without truncation=False truncates.
        do_trunc = (truncation is True) or (isinstance(truncation, str) and truncation != "do_not_truncate") or (
            truncation is None and max_length is not None and not padding
        )
        if do_trunc and max_length is not None:
            ids = ids[: int(max_length)]
        elif max_length is not None and padding in ("max_length", True) and truncation is not False:
            ids = ids[: int(max_length)]

        if padding in ("max_length", True) and max_length is not None:
            pad_id = self.pad_id if self.pad_id is not None else EOS_TEXT_ID
            if len(ids) < int(max_length):
                ids = ids + [int(pad_id)] * (int(max_length) - len(ids))

        if return_tensors == "np":
            return np.asarray([ids], dtype=np.int64)
        if return_tensors is not None:
            raise ValueError(f"unsupported return_tensors={return_tensors!r} (standalone supports None or 'np')")
        return ids

    def decode_single_token_bytes(self, token_id: int) -> bytes:
        return self.model.decode_single_token_bytes(int(token_id))

    def decode(self, token_ids: int | Sequence[int] | np.ndarray, *, skip_special_tokens: bool = False) -> str:
        if isinstance(token_ids, (int, np.integer)):
            values = [int(token_ids)]
        else:
            values = [int(x) for x in token_ids]
        if skip_special_tokens:
            values = [tid for tid in values if tid not in self.all_special_ids_set]
        if not values:
            return ""
        return self.model.decode(values)

    def decode_batch(
        self,
        sequences: Sequence[Sequence[int]],
        *,
        skip_special_tokens: bool = False,
    ) -> list[str]:
        """Fast batch decode (used by YASAKANI ``grammar.TokenMaskCache``)."""
        if not skip_special_tokens and len(sequences) == self.n_words and all(
            len(seq) == 1 and int(seq[0]) == i for i, seq in enumerate(sequences)
        ):
            if self._single_token_texts is None:
                dec = self.model.decode_single_token_bytes
                self._single_token_texts = [
                    dec(i).decode("utf-8", errors="replace") for i in range(self.n_words)
                ]
            return list(self._single_token_texts)
        return [self.decode(seq, skip_special_tokens=skip_special_tokens) for seq in sequences]

    @staticmethod
    def _is_batched_conversation(conversation: Any) -> bool:
        return bool(
            isinstance(conversation, (list, tuple))
            and conversation
            and isinstance(conversation[0], (list, tuple))
        )

    def apply_chat_template(
        self,
        conversation: Sequence[dict] | Sequence[Sequence[dict]],
        tools: Sequence[dict] | None = None,
        add_generation_prompt: bool = True,
        tokenize: bool = False,
        padding: bool | str = False,
        truncation: bool = False,
        max_length: int | None = None,
        return_tensors: str | None = None,
        return_dict: bool = False,
        enable_thinking: bool | None = None,
        reasoning_effort: ReasoningEffortType = None,
        preserve_thinking: bool | None = True,
        **kwargs: Any,
    ) -> Any:
        if kwargs:
            unknown = ", ".join(sorted(kwargs))
            raise TypeError(f"unsupported apply_chat_template arguments: {unknown}")

        is_batched = self._is_batched_conversation(conversation)
        conversations = list(conversation) if is_batched else [conversation]
        encoder = Qwen4ChatEncoder(self)
        segment_batches = [
            encoder.encode(
                list(messages),  # type: ignore[arg-type]
                tools=tools,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                preserve_thinking=preserve_thinking,
            )
            for messages in conversations
        ]
        if not tokenize:
            rendered = ["".join(seg.text for seg in segs) for segs in segment_batches]
            return rendered if is_batched else rendered[0]

        encoded_inputs = [encoder.to_tokens(segs) for segs in segment_batches]
        if truncation and max_length is not None:
            encoded_inputs = [ids[: int(max_length)] for ids in encoded_inputs]

        needs_batch = is_batched or bool(padding) or return_tensors is not None or return_dict
        if not needs_batch:
            return encoded_inputs[0]

        pad_id = self.pad_id if self.pad_id is not None else EOS_TEXT_ID
        target_len = (
            int(max_length)
            if (padding == "max_length" and max_length is not None)
            else max((len(x) for x in encoded_inputs), default=0)
        )
        padded_ids: list[list[int]] = []
        attn_masks: list[list[int]] = []
        for ids in encoded_inputs:
            if padding:
                pad_n = max(0, target_len - len(ids))
                padded_ids.append(ids + [int(pad_id)] * pad_n)
                attn_masks.append([1] * len(ids) + [0] * pad_n)
            else:
                padded_ids.append(ids)
                attn_masks.append([1] * len(ids))

        if return_tensors == "np":
            id_out: Any = np.asarray(padded_ids, dtype=np.int64)
            mask_out: Any = np.asarray(attn_masks, dtype=np.int64)
        elif return_tensors is None:
            id_out = padded_ids
            mask_out = attn_masks
        else:
            raise ValueError(f"unsupported return_tensors={return_tensors!r}")

        if return_dict:
            return {"input_ids": id_out, "attention_mask": mask_out}
        if is_batched or return_tensors is not None:
            return id_out
        return id_out[0]


# ---- Assistant Response & Tool Call Parsers -------------------------------------------------------------------------
_TOOLCALL_RE = re.compile(
    rf"{re.escape(TOOL_CALL_O)}\r?\n<function=(?P<name>.*?)>\r?\n"
    rf"(?P<body>.*?)</function>\r?\n{re.escape(TOOL_CALL_C)}",
    re.DOTALL,
)
_INNER_FUNC_RE = re.compile(
    r"^\r?\n?<function=(?P<name>[^>\r\n]+)>\r?\n(?P<body>.*?)</function>\r?\n?$",
    re.DOTALL,
)
_PARAMETER_RE = re.compile(
    r"(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n"
    r"(?P<value>.*?)\r?\n</parameter>",
    re.DOTALL,
)


def _schema_type(schema: Any) -> str | None:
    """JSON-Schema type inference matching official ``qwen4_detector.py``."""
    if not isinstance(schema, dict):
        return None
    direct = schema.get("type")
    if isinstance(direct, str):
        return direct.lower()
    if isinstance(direct, list):
        return next((str(item).lower() for item in direct if item != "null"), "null")
    for union_key in ("anyOf", "oneOf"):
        choices = schema.get(union_key)
        if isinstance(choices, list):
            types = [_schema_type(choice) for choice in choices]
            return next((item for item in types if item and item != "null"), None)
    if "properties" in schema:
        return "object"
    if "items" in schema:
        return "array"
    if isinstance(schema.get("enum"), list):
        values = [item for item in schema["enum"] if item is not None]
        if not values:
            return "null"
        if all(isinstance(item, str) for item in values):
            return "string"
        if all(isinstance(item, bool) for item in values):
            return "boolean"
        if all(isinstance(item, int) and not isinstance(item, bool) for item in values):
            return "integer"
        if all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in values):
            return "number"
    return None


def _decode_param_value(raw: str, schema: Any = None) -> Any:
    """Schema-aware parameter decoding matching ``qwen4_detector.py`` + ``encoding_qwen4.py``."""
    kind = _schema_type(schema)
    if kind == "string":
        return raw
    try:
        value = json.loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        # Handle occasional Python literals when schema explicitly expects bool/null
        if kind == "boolean" and raw.strip() in ("True", "False"):
            return raw.strip() == "True"
        if kind == "null" and raw.strip() == "None":
            return None
        return raw
    if kind == "integer":
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return raw
    if kind == "number":
        return value if isinstance(value, (int, float)) and not isinstance(value, bool) else raw
    if kind == "boolean":
        return value if isinstance(value, bool) else raw
    if kind == "object":
        return value if isinstance(value, dict) else raw
    if kind == "array":
        return value if isinstance(value, list) else raw
    if kind == "null":
        return None if value is None else raw
    return value


def _tool_properties(tools: Sequence[dict] | None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for t in tools or ():
        fn = t.get("function") if isinstance(t, dict) and isinstance(t.get("function"), dict) else t
        if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"]:
            params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
            props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
            out[fn["name"]] = props
    return out


def _parse_parameters(body: str, props: dict[str, Any] | None = None) -> dict[str, Any]:
    body_norm = body.replace("\r\n", "\n")
    args: dict[str, Any] = {}
    for m in _PARAMETER_RE.finditer(body_norm):
        key, val = m.group("key"), m.group("value")
        schema = props.get(key) if props else None
        args[key] = _decode_param_value(val, schema)
    return args


def parse_qwen4_tool_call(
    inner_block: str,
    tools: Sequence[dict] | None = None,
    *,
    allow_json_fallback: bool = True,
) -> dict[str, Any] | None:
    """Parse the text strictly inside ``<tool_call>...</tool_call>`` into ``{"name", "arguments"}``.

    Supports Qwen4's native XML-ish format (``<function=NAME>\\n<parameter=K>\\nV\\n</parameter>\\n</function>``)
    and optionally falls back to JSON ``{"name": ..., "arguments": {...}}``.
    """
    props_by_name = _tool_properties(tools)
    m = _INNER_FUNC_RE.match(inner_block)
    if m is not None:
        name = m.group("name").strip()
        if not name:
            return None
        args = _parse_parameters(m.group("body"), props_by_name.get(name))
        return {"name": name, "arguments": args}

    if allow_json_fallback:
        stripped = inner_block.strip()
        if stripped.startswith("{"):
            try:
                obj = json.loads(stripped)
            except ValueError:
                return None
            if isinstance(obj, dict) and isinstance(obj.get("name"), str) and obj["name"]:
                raw_args = obj.get("arguments", obj.get("parameters", {}))
                if isinstance(raw_args, str):
                    try:
                        raw_args = json.loads(raw_args) if raw_args.strip() else {}
                    except ValueError:
                        return None
                if raw_args is None:
                    raw_args = {}
                if isinstance(raw_args, dict):
                    return {"name": obj["name"], "arguments": raw_args}
    return None


def parse_assistant_response_ids(
    token_ids: Iterable[int],
    tokenizer: TokenizerProtocol,
    *,
    tools: Sequence[dict] | None = None,
) -> dict[str, Any]:
    """Parse generated assistant token IDs (matching official ``encoding_qwen4.parse_assistant_response_ids``).

    Boundaries are control token IDs; incomplete think/tool blocks raise ``ValueError``.
    Terminal ``<|im_end|>`` is optional.
    """
    controls: dict[str, int] = {}
    for tag in (THINK_O, THINK_C, TOOL_CALL_O, TOOL_CALL_C, IM_END):
        encoded = tokenizer.tokenize_segment(tag, allow_special=True)
        if len(encoded) != 1:
            raise ValueError(f"{tag!r} must encode to one control token ID")
        controls[tag] = encoded[0]
    if len(set(controls.values())) != len(controls):
        raise ValueError("protocol control token IDs must be distinct")

    ids = [int(x) for x in token_ids]
    if controls[IM_END] in ids:
        ids = ids[: ids.index(controls[IM_END])]

    def decode(start: int, end: int) -> str:
        return tokenizer.decode(ids[start:end])

    def close_after(tag: str, start: int) -> int:
        try:
            return ids.index(controls[tag], start)
        except ValueError:
            raise ValueError(f"incomplete assistant block: missing {tag} control ID") from None

    reasoning: str | None = None
    start = 0
    if ids and ids[0] == controls[THINK_O]:
        close = close_after(THINK_C, 1)
        reasoning = decode(1, close)
        start = close + 1

    first = next((i for i in range(start, len(ids)) if ids[i] == controls[TOOL_CALL_O]), len(ids))
    prefix = decode(start, first)
    if first < len(ids):
        prefix = prefix.rstrip("\r\n")
    result: dict[str, Any] = {
        "reasoning_content": reasoning,
        "content": prefix or None,
        "tool_calls": [],
    }
    if first == len(ids):
        return result

    props_by_name = _tool_properties(tools)
    pos = first
    while pos < len(ids):
        close = close_after(TOOL_CALL_C, pos + 1)
        match = _TOOLCALL_RE.fullmatch(TOOL_CALL_O + decode(pos + 1, close) + TOOL_CALL_C)
        if match is None:
            raise ValueError("invalid tool-call function/parameter markup")
        name = match.group("name")
        result["tool_calls"].append(
            {
                "name": name,
                "arguments": _parse_parameters(match.group("body"), props_by_name.get(name)),
            }
        )
        pos = next(
            (i for i in range(close + 1, len(ids)) if ids[i] == controls[TOOL_CALL_O]),
            len(ids),
        )
    return result


# ---- Incremental UTF-8 Stream Decoder & Token-ID OutputStream -------------------------------------------------------
class Qwen4StreamDecoder:
    """O(1)-per-token incremental UTF-8 decoder over ``Qwen4Tokenizer`` single-token bytes.

    Holds incomplete UTF-8 byte sequences (e.g. 3-byte Japanese or 4-byte emoji
    characters split across BPE tokens) until all continuation bytes arrive.
    """

    def __init__(self, tok: Qwen4Tokenizer):
        self.tok = tok
        self._dec = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def push_id(self, token_id: int) -> str:
        raw = self.tok.decode_single_token_bytes(int(token_id))
        return self._dec.decode(raw, final=False)

    def push(self, token_ids: Iterable[int]) -> str:
        chunks = [self.tok.decode_single_token_bytes(int(t)) for t in token_ids]
        if not chunks:
            return ""
        return self._dec.decode(b"".join(chunks), final=False)

    def flush(self) -> str:
        out = self._dec.decode(b"", final=True)
        self._dec.reset()
        return out


class Qwen4OutputStream:
    """Token-ID-level incremental parser for Qwen4 assistant replies.

    Emits ``("reasoning", str)``, ``("content", str)``, and
    ``("tool_call", {"name": str, "arguments": dict})`` events cleanly for both
    SSE streaming and non-streaming collection.

    Because boundaries are driven by exact control token IDs (``248068/248069``
    for ``<think>/< /think>``, ``248058/248059`` for ``<tool_call>/</tool_call>``),
    literal tag strings written inside code blocks or prose never cause false
    state transitions.
    """

    def __init__(
        self,
        tok: Qwen4Tokenizer,
        in_reasoning: bool,
        *,
        tools: Sequence[dict] | None = None,
        hidden_ids: Sequence[int] = EOS_IDS,
        strip_leading_answer_newlines: bool = False,
        opencc: Any = None,
        convert_answer: bool = True,
    ):
        self.tok = tok
        self.in_reasoning = bool(in_reasoning)
        self.tools = list(tools) if tools else None
        self.parse_tools = bool(self.tools)
        self.hidden = frozenset(int(x) for x in hidden_ids)
        self.strip_leading_answer_newlines = bool(strip_leading_answer_newlines)

        self.think_open = tok.special_tokens.get(THINK_O, THINK_OPEN_ID)
        self.think_close = tok.special_tokens.get(THINK_C, THINK_CLOSE_ID)
        self.tool_open = tok.special_tokens.get(TOOL_CALL_O, TOOL_CALL_OPEN_ID)
        self.tool_close = tok.special_tokens.get(TOOL_CALL_C, TOOL_CALL_CLOSE_ID)

        self._reason_dec = Qwen4StreamDecoder(tok)
        self._answer_dec = Qwen4StreamDecoder(tok)
        self._tool_dec = Qwen4StreamDecoder(tok)

        conv = None if opencc is False else (opencc if opencc is not None else getattr(tok, "opencc", None))
        if conv is not None:
            from .opencc_filter import OpenCCStreamFilter

            self._reason_occ = OpenCCStreamFilter(conv)
            self._answer_occ = OpenCCStreamFilter(conv) if convert_answer else None
        else:
            self._reason_occ = None
            self._answer_occ = None

        self._in_tool = False
        self._in_raw_tool = False
        self._tool_buf: list[str] = []
        self._pending_ws = ""
        self._lead_answer = self.strip_leading_answer_newlines

        self.seen = 0
        self.reasoning_tokens = 0
        self.think_end_at: int | None = None
        self.tool_calls = 0

    def _emit_reason_text(self, text: str, events: list[tuple[str, Any]], *, final: bool = False) -> None:
        if self._reason_occ is not None:
            out = self._reason_occ.feed(text) if text else ""
            if final:
                out += self._reason_occ.flush()
            text = out
        if text:
            events.append(("reasoning", text))

    def _emit_converted_answer(self, text: str, events: list[tuple[str, Any]]) -> None:
        if not text:
            return
        if self.parse_tools:
            if not text.strip():
                self._pending_ws += text
                return
            combined = self._pending_ws + text
            self._pending_ws = ""
            core = combined.rstrip("\r\n")
            tail_nl = combined[len(core):]
            if core:
                events.append(("content", core))
            if tail_nl:
                self._pending_ws = tail_nl
        else:
            events.append(("content", text))

    def _emit_answer_text(self, text: str, events: list[tuple[str, Any]], *, final: bool = False) -> None:
        if text and self._lead_answer:
            text = text.lstrip("\n")
            if text:
                self._lead_answer = False
            elif not final:
                return
        if self._answer_occ is not None:
            out = self._answer_occ.feed(text) if text else ""
            if final:
                out += self._answer_occ.flush()
            text = out
        self._emit_converted_answer(text, events)

    def _finish_tool_block(self, events: list[tuple[str, Any]], *, closed: bool) -> None:
        tail = self._tool_dec.flush()
        if tail:
            self._tool_buf.append(tail)
        inner = "".join(self._tool_buf)
        self._tool_buf.clear()
        self._in_tool = False
        if closed:
            call = parse_qwen4_tool_call(inner, self.tools)
            if call is not None:
                self._pending_ws = ""
                self.tool_calls += 1
                events.append(("tool_call", call))
                return
            # Malformed call block: degrade safely back to text so nothing is lost
            events.append(("content", self._pending_ws + TOOL_CALL_O + inner + TOOL_CALL_C))
            self._pending_ws = ""
        else:
            events.append(("content", self._pending_ws + TOOL_CALL_O + inner))
            self._pending_ws = ""

    def feed_token(self, token_id: int) -> list[tuple[str, Any]]:
        """Process one newly generated token ID and return emitted events."""
        events: list[tuple[str, Any]] = []
        t = int(token_id)
        idx = self.seen
        self.seen += 1

        if t in self.hidden:
            return events

        if self.in_reasoning:
            if t == self.think_close:
                tail = self._reason_dec.flush()
                self._emit_reason_text(tail, events, final=True)
                self.in_reasoning = False
                self.think_end_at = idx
                return events
            self.reasoning_tokens += 1
            piece = self._reason_dec.push_id(t)
            if piece:
                self._emit_reason_text(piece, events)
            return events

        if self.parse_tools:
            if self._in_tool:
                if t == self.tool_close:
                    self._finish_tool_block(events, closed=True)
                    return events
                piece = self._tool_dec.push_id(t)
                if piece:
                    self._tool_buf.append(piece)
                return events
            if t == self.tool_open:
                ans_tail = self._answer_dec.flush()
                self._emit_answer_text(ans_tail, events, final=True)
                self._in_tool = True
                self._tool_buf.clear()
                self._tool_dec = Qwen4StreamDecoder(self.tok)
                return events
        else:
            if self._in_raw_tool:
                if t == self.tool_close:
                    raw_tail = self._tool_dec.flush() + TOOL_CALL_C
                    events.append(("content", raw_tail))
                    self._in_raw_tool = False
                    return events
                piece = self._tool_dec.push_id(t)
                if piece:
                    events.append(("content", piece))
                return events
            if t == self.tool_open:
                ans_tail = self._answer_dec.flush()
                self._emit_answer_text(ans_tail, events, final=True)
                self._in_raw_tool = True
                self._tool_dec = Qwen4StreamDecoder(self.tok)
                events.append(("content", TOOL_CALL_O))
                return events

        piece = self._answer_dec.push_id(t)
        if piece:
            self._emit_answer_text(piece, events)
        return events

    def feed(self, ids: Sequence[int] | np.ndarray, *, final: bool = False) -> list[tuple[str, Any]]:
        """Process a growing ID array (compatible with ``yasakani.textio.OutputStream.feed``)."""
        events: list[tuple[str, Any]] = []
        n = len(ids)
        for i in range(self.seen, n):
            events.extend(self.feed_token(int(ids[i])))
        if final:
            events.extend(self.flush())
        return events

    def flush_reasoning(self) -> list[tuple[str, Any]]:
        """Flush pending UTF-8 / OpenCC reasoning bytes before emitting bridge notices or stage transitions."""
        events: list[tuple[str, Any]] = []
        if self.in_reasoning:
            tail = self._reason_dec.flush()
            self._emit_reason_text(tail, events, final=True)
        return events

    def flush(self) -> list[tuple[str, Any]]:
        events: list[tuple[str, Any]] = []
        if self.in_reasoning:
            tail = self._reason_dec.flush()
            self._emit_reason_text(tail, events, final=True)
        elif self._in_tool:
            self._finish_tool_block(events, closed=False)
        elif self._in_raw_tool:
            raw_tail = self._tool_dec.flush()
            if raw_tail:
                events.append(("content", raw_tail))
            self._in_raw_tool = False
        else:
            tail = self._answer_dec.flush()
            self._emit_answer_text(tail, events, final=True)
            if self._pending_ws and not self.tool_calls:
                events.append(("content", self._pending_ws))
            self._pending_ws = ""
        return events


# ---- YASAKANI ChatFormatter-compatible adapter ----------------------------------------------------------------------
class Qwen4ChatFormatter:
    """Adapter exposing YASAKANI's ``ChatFormatter`` surface over ``Qwen4Tokenizer`` + ``Qwen4ChatEncoder``."""

    def __init__(self, folder: str | os.PathLike[str] | Qwen4Tokenizer):
        self.tok = folder if isinstance(folder, Qwen4Tokenizer) else Qwen4Tokenizer.from_dir(folder)
        self.encoder = Qwen4ChatEncoder(self.tok)
        self.arch = "qwen4_moe"
        self.hf_inkling2 = False
        self.is_gemma4 = False
        self.is_qwen4 = True

        self.im_start = self.tok.special_tokens.get(IM_START, IM_START_ID)
        self.im_end = self.tok.special_tokens.get(IM_END, IM_END_ID)
        self.think_start = self.tok.special_tokens.get(THINK_O, THINK_OPEN_ID)
        self.think_end = self.tok.special_tokens.get(THINK_C, THINK_CLOSE_ID)
        self.tool_call_open = self.tok.special_tokens.get(TOOL_CALL_O, TOOL_CALL_OPEN_ID)
        self.tool_call_close = self.tok.special_tokens.get(TOOL_CALL_C, TOOL_CALL_CLOSE_ID)
        eot = self.tok.special_tokens.get(ENDOFTEXT, EOS_IDS[-1])
        self.eos_ids = (self.im_end, eot) if self.im_end != eot else (self.im_end,)
        self.digit_ids = np.array(
            [self.tok.tokenize_segment(str(i), allow_special=False)[0] for i in range(10)],
            dtype=np.int32,
        )

    @property
    def opencc(self) -> Any:
        return getattr(self.tok, "opencc", None)

    @opencc.setter
    def opencc(self, value: Any) -> None:
        self.tok.opencc = value

    @property
    def committed_turn_cache(self) -> Qwen4CommittedTurnCache:
        return self.tok.committed_turn_cache

    @property
    def vocab_size(self) -> int:
        return self.tok.vocab_size

    def token_id(self, token: str) -> int:
        tid = self.tok.token_to_id(token)
        if tid is None:
            raise ValueError(f"Qwen4 tokenizer has no single token {token!r}")
        return int(tid)

    def encode(self, text: str, *, allow_special: bool = False) -> np.ndarray:
        return np.asarray(self.tok.tokenize_segment(text, allow_special=allow_special), dtype=np.int32)

    def decode(self, ids: Sequence[int] | np.ndarray, *, skip_special_tokens: bool = False) -> str:
        return self.tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def normalize_effort(self, reasoning_effort: Any) -> ReasoningEffortType:
        if reasoning_effort is None:
            return None
        key = str(reasoning_effort).strip().lower()
        if key in QWEN4_EFFORT_ALIASES:
            return QWEN4_EFFORT_ALIASES[key]  # type: ignore[return-value]
        raise ValueError(
            f"unsupported reasoning_effort {reasoning_effort!r}; expected one of off, low, high, xhigh"
        )

    def prompt(
        self,
        messages: Sequence[dict],
        *,
        tools: Sequence[dict] | None = None,
        enable_thinking: bool | None = None,
        reasoning_effort: Any = None,
        preserve_thinking: bool | None = True,
        **extra: Any,
    ) -> tuple[np.ndarray, bool]:
        """Build ``(prompt_ids_int32, in_reasoning)`` using segment-level anti-injection encoding."""
        if extra:
            unknown = ", ".join(sorted(extra))
            raise ValueError(f"unsupported Qwen4 template option(s): {unknown}")
        eff_in = self.normalize_effort(reasoning_effort)
        eff = Qwen4ChatEncoder.normalize_thinking_controls(enable_thinking, eff_in)
        segs = self.encoder.encode(
            messages,
            tools=tools,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            reasoning_effort=eff_in,
            preserve_thinking=preserve_thinking,
        )
        ids = np.asarray(self.encoder.to_tokens(segs), dtype=np.int32)
        in_reasoning = eff != "off"
        return ids, in_reasoning
