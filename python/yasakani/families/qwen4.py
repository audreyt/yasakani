# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Declarative Qwen4-35B-A3B MoE model family: Qwen4Dialect, Qwen4EngineAdapter, and QWEN4_SPEC."""
from __future__ import annotations

import contextlib
import threading
from typing import Any, Callable, Dict, FrozenSet, List, Literal, Optional, Sequence, Tuple

import numpy as np

from .. import grammar, loopguard
from ..core.adapter import BatchGenResult, DraftBurst, EngineCaps, PrefillResult
from ..core.dialect import PreparedTurn, TokenConstraint
from ..core.draft_policy import AdaptiveCostDraftPolicy
from ..core.registry import MemoryProfileHooks, ModelCaps, ModelSpec
from ..core.sampler import SamplingConfig
from ..core.types import ChatParams, RequestError, StopFilter
from ..qwen4_native import DRAFT_MODE_NAMES, VISION_OUT_DIM
from ..qwen4_runner import (
    CONTEXT_MARGIN,
    QWEN4_SAMPLING_DEFAULTS,
    PreparedQwen4,
    Qwen4PreparedImage,
    Qwen4XmlToolGrammar,
    _StandaloneTokenMaskCache,
    _parse_qwen4_tool_call_relaxed,
    configure_server_config,
    extract_qwen4_images,
)
from ..qwen4_tokenizer import (
    EOS_IDS,
    IMAGE_PAD_ID,
    QWEN4_EFFORT_ALIASES,
    THINK_CLOSE_ID,
    THINK_OPEN_ID,
    TOOL_CALL_CLOSE_ID,
    TOOL_CALL_OPEN_ID,
    VIDEO_PAD_ID,
    VISION_END_ID,
    VISION_START_ID,
    Qwen4ChatEncoder,
    Qwen4ChatFormatter,
    Qwen4OutputStream,
    Qwen4Tokenizer,
    committed_turns_enabled,
)
from ..runtime import QWEN4_ARCH, QWEN4_CONTAINER_MAGICS, QWEN4_HIDDEN, QWEN4_VOCAB_SIZE


class _Qwen4OutputStreamAdapter(Qwen4OutputStream):
    """Extends :class:`Qwen4OutputStream` with ``think_start_at`` and ``reasoning_budget_reached``."""

    def __init__(
        self,
        tok: Qwen4Tokenizer,
        in_reasoning: bool,
        *,
        tools: Optional[Sequence[dict]] = None,
        hidden_ids: Sequence[int] = EOS_IDS,
        strip_leading_answer_newlines: bool = False,
        convert_answer: bool = True,
    ) -> None:
        super().__init__(
            tok,
            in_reasoning,
            tools=tools,
            hidden_ids=hidden_ids,
            strip_leading_answer_newlines=strip_leading_answer_newlines,
            convert_answer=convert_answer,
        )
        self.think_start_at: Optional[int] = None

    def reasoning_budget_reached(self, budget: int) -> bool:
        return budget > 0 and self.in_reasoning and self.reasoning_tokens >= budget


class Qwen4EngineAdapter:
    """``EngineAdapter`` wrapping :class:`yasakani.qwen4_native.Qwen4Engine` (token-step mode)."""

    def __init__(self, engine: Any, *, vision: Any = None) -> None:
        self._engine = engine
        self._vision = vision
        self._sup_cache_ref: Any = None
        self._sup_set_cache: FrozenSet[int] = frozenset()
        self._sup_arr_cache: Optional[np.ndarray] = None
        self._active_visual: Any = None
        self._last_prefill_res: Optional[PrefillResult] = None

    @property
    def raw_engine(self) -> Any:
        return self._engine

    @property
    def max_ctx(self) -> int:
        return int(self._engine.max_ctx)

    @property
    def caps(self) -> EngineCaps:
        eng = self._engine
        vocab = int(getattr(eng, "vocab_size", QWEN4_VOCAB_SIZE) or QWEN4_VOCAB_SIZE)
        return EngineCaps(
            execution_mode="token_step",
            supports_logits=True,
            supports_draft=bool(getattr(eng, "supports_draft", False)),
            supports_spec_sampling=bool(getattr(eng, "supports_spec_sampling", False)),
            supports_device_greedy=False,
            supports_truncate=callable(getattr(eng, "truncate", None)),
            rollback_limit=0,
            draft_block_size=int(getattr(eng, "draft_block_size", 0) or 0),
            supports_visual=bool(getattr(eng, "supports_vision", False)),
            supports_suppress=True,
            supports_cancel_cb=True,
            supports_parallel=False,
            supports_wide_check=False,
            vocab_size=vocab,
            padded_vocab_size=vocab,
        )

    @property
    def eos_ids(self) -> Tuple[int, ...]:
        raw = getattr(self._engine, "eos_ids", None)
        return tuple(int(x) for x in raw) if raw else EOS_IDS

    def _sync_suppressed(self) -> None:
        eng = self._engine
        sset = getattr(eng, "_suppress_set", None)
        sarr = getattr(eng, "_suppress_arr", None)
        if isinstance(sset, frozenset):
            self._sup_set_cache = sset
            self._sup_arr_cache = sarr if (isinstance(sarr, np.ndarray) and sarr.size > 0) else None
            return
        if isinstance(sset, set):
            self._sup_set_cache = frozenset(sset)
            self._sup_arr_cache = sarr if (isinstance(sarr, np.ndarray) and sarr.size > 0) else None
            return
        raw_attr = getattr(eng, "suppressed_ids", ())
        raw = raw_attr() if callable(raw_attr) else raw_attr
        if raw is self._sup_cache_ref:
            return
        self._sup_cache_ref = raw
        if not raw:
            self._sup_set_cache = frozenset()
            self._sup_arr_cache = None
        else:
            s = frozenset(int(x) for x in raw)
            self._sup_set_cache = s
            self._sup_arr_cache = np.asarray(sorted(s), dtype=np.int32)

    @property
    def suppressed_set(self) -> FrozenSet[int]:
        self._sync_suppressed()
        return self._sup_set_cache

    @property
    def suppressed_array(self) -> Optional[np.ndarray]:
        self._sync_suppressed()
        return self._sup_arr_cache

    @property
    def fed_len(self) -> int:
        fed = getattr(self._engine, "fed_ids", None)
        if fed is None:
            fed = getattr(self._engine, "_fed_ids", ())
        return len(fed)

    def clear_cancel(self) -> None:
        fn = getattr(self._engine, "clear_cancel", None)
        if callable(fn):
            fn()
        elif hasattr(self._engine, "_cancelled"):
            self._engine._cancelled = False

    def cancel(self) -> None:
        self._engine.cancel()

    def is_cancelled(self) -> bool:
        return bool(getattr(self._engine, "_cancelled", False))

    def reset(self) -> None:
        self._engine.reset()

    def set_sampling(self, smp: SamplingConfig) -> None:
        fn = getattr(self._engine, "set_sampling", None)
        if callable(fn):
            fn(
                temperature=float(smp.temperature),
                top_p=float(smp.top_p),
                top_k=int(smp.top_k or 0),
                min_p=float(smp.min_p or 0.0),
                seed=int(smp.seed),
            )

    def visual_context(self, visual: Any) -> contextlib.AbstractContextManager[None]:
        return contextlib.nullcontext()

    def prefill(
        self,
        prompt_ids: np.ndarray,
        *,
        visual: Any = None,
        want_logits: bool = False,
    ) -> PrefillResult:
        eng = self._engine
        mm_images: Tuple[Qwen4PreparedImage, ...] = (
            tuple(visual) if isinstance(visual, (list, tuple)) and visual else ()
        )
        vision_stats: Optional[Dict[str, Any]] = None
        if not mm_images:
            greedy_first, cached = eng.read_prompt(prompt_ids)
        else:
            if self._vision is None:
                raise RequestError("multimodal prompt requires Vision Tower configuration")
            if not getattr(eng, "supports_vision", False):
                raise RequestError("loaded yskn_qwen4 library does not support Vision Tower APIs")
            grids = [img.grid_thw for img in mm_images]
            mm_sig = tuple((img.digest, img.grid_thw) for img in mm_images)
            total_vis_toks = sum(img.n_tokens for img in mm_images)
            reused = False
            if getattr(eng, "_fed_mm_sig", None) == mm_sig:
                ids_list = [int(x) for x in np.asarray(prompt_ids, dtype=np.int32).ravel().tolist()]
                fed = getattr(eng, "_fed_ids", ())
                lcp = 0
                lim = min(len(fed), len(ids_list))
                while lcp < lim and fed[lcp] == ids_list[lcp]:
                    lcp += 1
                if (
                    not getattr(eng, "_had_cancel", False)
                    and lcp == len(fed) == len(ids_list)
                    and getattr(eng, "_last_pred", None) is not None
                ) or (
                    lcp == len(fed)
                    and len(ids_list) > len(fed)
                    and lcp > 0
                    and all(t not in (IMAGE_PAD_ID, VIDEO_PAD_ID) for t in ids_list[lcp:])
                ):
                    reused = True
                    embeds_dummy = np.empty((0, VISION_OUT_DIM), dtype=np.uint16)
                    vision_stats = {"images": len(mm_images), "image_tokens": int(total_vis_toks)}
                    greedy_first, cached = eng.read_prompt_multimodal(
                        prompt_ids, embeds_dummy, image_grids_thw=grids, mm_sig=mm_sig
                    )
            if not reused:
                try:
                    embeds_list = [self._vision.encode_with_cache(eng, img) for img in mm_images]
                    vis_embeds = (
                        embeds_list[0]
                        if len(embeds_list) == 1
                        else np.ascontiguousarray(np.concatenate(embeds_list, axis=0))
                    )
                finally:
                    if getattr(self._vision, "auto_unload", False) and getattr(eng, "vision_loaded", False):
                        try:
                            eng.unload_vision()
                        except Exception:
                            pass
                vision_stats = {"images": len(mm_images), "image_tokens": int(vis_embeds.shape[0])}
                greedy_first, cached = eng.read_prompt_multimodal(
                    prompt_ids, vis_embeds, image_grids_thw=grids, mm_sig=mm_sig
                )
        lg = eng.get_logits(copy=True) if want_logits else None
        res = PrefillResult(
            first_token=int(greedy_first),
            first_logits=lg,
            cached_tokens=int(cached),
            snap_mode=1 if int(cached) > 0 else 0,
            vision_stats=vision_stats,
        )
        self._last_prefill_res = res
        return res

    def step_token(
        self,
        token_id: int,
        *,
        want_logits: bool = False,
        device_greedy: bool = False,
    ) -> Tuple[Optional[int], Optional[np.ndarray]]:
        nxt = int(self._engine.step(int(token_id)))
        lg = self._engine.get_logits(copy=False) if want_logits else None
        return nxt, lg

    def step_draft(
        self,
        anchor_token: int,
        *,
        max_draft: int,
        stop_ids: Tuple[int, ...],
        pick_fn: Optional[Callable[[np.ndarray], int]] = None,
        want_logits: bool = False,
    ) -> DraftBurst:
        emitted, n_d, n_a, stopped = self._engine.step_draft(
            int(anchor_token), max_draft=int(max_draft), stop_ids=stop_ids
        )
        return DraftBurst(
            emitted=[int(x) for x in emitted],
            draft_proposed=int(n_d),
            draft_accepted=int(n_a),
            stopped_eos=bool(stopped),
        )

    def get_logits(self, *, copy: bool = False) -> np.ndarray:
        return self._engine.get_logits(copy=copy)

    def truncate(self, pos: int) -> bool:
        fn = getattr(self._engine, "truncate", None)
        if callable(fn):
            return bool(fn(int(pos)))
        return False

    def generate_batch(
        self,
        prompt_ids: np.ndarray,
        max_new: int,
        *,
        stop_ids: Optional[Sequence[int]],
        on_tokens: Optional[Callable[[np.ndarray], None]] = None,
    ) -> BatchGenResult:
        raise NotImplementedError("Qwen4EngineAdapter runs in token_step execution mode")

    def prefill_logits(self, prompt_ids: np.ndarray, *, reset: bool = True, visual: Any = None) -> np.ndarray:
        eff_vis = visual if visual is not None else self._active_visual
        if eff_vis is not None or not callable(getattr(self._engine, "prefill_logits", None)):
            res = self.prefill(prompt_ids, visual=eff_vis, want_logits=True)
            assert res.first_logits is not None
            return res.first_logits
        return self._engine.prefill_logits(prompt_ids, reset=reset)

    def step_logits(self, token_id: int) -> np.ndarray:
        return self._engine.step_logits(int(token_id))

    def end_logits(self) -> None:
        fn = getattr(self._engine, "end_logits", None)
        if callable(fn):
            fn()

    def draft_stats_snapshot(self) -> Dict[str, Any]:
        return {"draft_mode": DRAFT_MODE_NAMES.get(getattr(self._engine, "draft_mode", 0), "DFlash2")}


class Qwen4Dialect:
    """Declarative :class:`ModelDialect` for Qwen4-35B-A3B MoE.

    Uses anti-injection :class:`Qwen4ChatEncoder`, token-ID-driven ``<think>``/``<tool_call>``
    streaming (:class:`Qwen4OutputStream`), :class:`Qwen4XmlToolGrammar`, and live inline
    ``</think>`` bridge/rewind.
    """

    arch: str = QWEN4_ARCH
    tool_parse_layer: Literal["text", "token_id"] = "token_id"
    bridge_strategy: Literal["reprefill", "inline_inject", "none"] = "inline_inject"
    required_tool_strategy: Literal["post_fallback", "inline_trie", "none"] = "post_fallback"

    def __init__(self, formatter: Qwen4ChatFormatter | Qwen4Tokenizer | Any) -> None:
        if isinstance(formatter, Qwen4ChatFormatter) or (
            hasattr(formatter, "tok") and hasattr(formatter, "encoder")
        ):
            self.fmt: Any = formatter
        else:
            self.fmt = Qwen4ChatFormatter(formatter)
        self.tok: Qwen4Tokenizer = self.fmt.tok
        self.eos_ids: Tuple[int, ...] = tuple(int(x) for x in getattr(self.fmt, "eos_ids", EOS_IDS))
        self.think_start_id: int = int(getattr(self.fmt, "think_start", THINK_OPEN_ID))
        self.think_end_id: int = int(getattr(self.fmt, "think_end", THINK_CLOSE_ID))
        self.tool_call_open_id: int = int(getattr(self.fmt, "tool_call_open", TOOL_CALL_OPEN_ID))
        self.tool_call_close_id: int = int(getattr(self.fmt, "tool_call_close", TOOL_CALL_CLOSE_ID))
        self.digit_ids: np.ndarray = np.asarray(self.fmt.digit_ids, dtype=np.int32)
        self._mask_cache: Any = None
        self._mask_cache_lock = threading.Lock()
        self._live_fed_ids_fn: Optional[Callable[[], Sequence[int]]] = None

    @property
    def committed_turn_cache(self) -> Any:
        return getattr(self.tok, "committed_turn_cache", None)

    def set_live_fed_ids_provider(self, fn: Optional[Callable[[], Sequence[int]]]) -> None:
        self._live_fed_ids_fn = fn

    def _get_live_fed_ids(self) -> Optional[Sequence[int]]:
        fn = self._live_fed_ids_fn
        if callable(fn):
            try:
                fed = fn()
                return fed if len(fed) else None
            except Exception:
                return None
        return None

    def prepare_turn(self, params: ChatParams, *, vision: Any = None, max_ctx: int = 0) -> PreparedTurn:
        kw = dict(getattr(params, "template_kwargs", None) or {})
        enable_thinking = kw.pop("enable_thinking", None)
        raw_thinking = kw.pop("thinking", None)
        if raw_thinking is not None:
            if isinstance(raw_thinking, dict) and raw_thinking.get("type") in ("enabled", "disabled"):
                t_bool = raw_thinking["type"] == "enabled"
                if enable_thinking is None:
                    enable_thinking = t_bool
                elif isinstance(enable_thinking, bool) and enable_thinking != t_bool:
                    raise RequestError("conflicting enable_thinking and thinking settings")
            else:
                raise RequestError("thinking must be {'type': 'enabled' | 'disabled'}")
        if enable_thinking is None:
            p_et = getattr(params, "enable_thinking", None)
            if isinstance(p_et, bool):
                enable_thinking = p_et
        raw_effort = kw.pop("reasoning_effort", None)
        preserve_thinking = kw.pop("preserve_thinking", True)
        if kw:
            unknown = ", ".join(sorted(kw))
            raise RequestError(f"unsupported Qwen4 chat_template_kwargs: {unknown}")

        norm_messages, image_sources = extract_qwen4_images(params.messages)
        prepared_images: List[Qwen4PreparedImage] = []
        if image_sources:
            if vision is None:
                raise RequestError(
                    "image input is not available: pass --vision-file <path-to-q4_vision.yskn> "
                    "or place a YQV4 vision sidecar in the model folder"
                )
            prepared_images = vision.prepare_images(image_sources)

        try:
            eff_norm = self.fmt.normalize_effort(raw_effort)
            eff = Qwen4ChatEncoder.normalize_thinking_controls(enable_thinking, eff_norm)
            enc_kw: Dict[str, Any] = {}
            # The live tokens only matter to the committed-turn side-table (to pick the variant already in the live state);
            # with the table off (the default) they are not read at all.
            if committed_turns_enabled() and self.committed_turn_cache:
                enc_kw["live_fed_ids"] = self._get_live_fed_ids()
            segs = self.fmt.encoder.encode(
                norm_messages,
                tools=params.tools,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
                reasoning_effort=eff_norm,
                preserve_thinking=preserve_thinking,
                **enc_kw,
            )
            ordered_images: List[Qwen4PreparedImage] = []
            if not prepared_images:
                prompt_ids = np.asarray(self.fmt.encoder.to_tokens(segs), dtype=np.int32)
            else:
                ids_list: List[int] = []
                seq_idx = 0
                for s in segs:
                    if s.token_ids is not None:
                        ids_list.extend(s.token_ids)
                        continue
                    if not s.text:
                        continue
                    if s.allow_special and s.tag.endswith("/image"):
                        pick = getattr(s, "image_idx", None)
                        if pick is None:
                            pick = seq_idx
                        if pick < 0 or pick >= len(prepared_images):
                            raise ValueError("more image segments than prepared images")
                        img = prepared_images[pick]
                        seq_idx += 1
                        ordered_images.append(img)
                        ids_list.append(VISION_START_ID)
                        ids_list.extend([IMAGE_PAD_ID] * img.n_tokens)
                        ids_list.append(VISION_END_ID)
                    else:
                        ids_list.extend(self.tok.tokenize_segment(s.text, allow_special=s.allow_special))
                if len(ordered_images) != len(prepared_images):
                    raise ValueError(
                        f"prepared image count ({len(prepared_images)}) does not match encoded image segments ({len(ordered_images)})"
                    )
                prompt_ids = np.asarray(ids_list, dtype=np.int32)
        except ValueError as ex:
            raise RequestError(str(ex)) from ex

        in_reasoning = eff != "off"
        legacy = PreparedQwen4(
            prompt_ids,
            in_reasoning,
            reasoning_effort=eff,
            tools=list(params.tools) if params.tools else None,
            tool_choice=params.tool_choice,
            response_format=params.response_format,
            segments=segs,
            images=ordered_images,
        )
        return PreparedTurn(
            prompt_ids=legacy[0],
            in_reasoning=in_reasoning,
            visual=tuple(ordered_images) if ordered_images else None,
            tool_plan={"tools": params.tools, "tool_choice": params.tool_choice} if params.tools else None,
            reasoning_effort=eff,
            legacy_tuple=legacy,
        )

    def create_output_stream(
        self,
        prepared: PreparedTurn,
        params: ChatParams,
        *,
        eos_ids: Tuple[int, ...],
        force_answer_mode: bool = False,
        strip_g4_header: Optional[bool] = None,
    ) -> _Qwen4OutputStreamAdapter:
        from ..opencc_filter import should_convert_answer

        in_r = False if force_answer_mode else bool(prepared.in_reasoning)
        return _Qwen4OutputStreamAdapter(
            self.tok,
            in_r,
            tools=params.tools,
            hidden_ids=eos_ids,
            convert_answer=should_convert_answer(params),
        )

    def create_tool_filter(self, params: ChatParams) -> Optional[Any]:
        return None  # token_id layer parses <tool_call>...</tool_call> directly in Qwen4OutputStream

    def create_loop_watch(
        self,
        prepared: PreparedTurn,
        params: ChatParams,
        *,
        base: int = 0,
        in_reasoning: Optional[bool] = None,
    ) -> Optional[loopguard.LoopWatch]:
        if not bool(params.loop_guard) or bool(params.ignore_eos):
            return None
        in_r = prepared.in_reasoning if in_reasoning is None else bool(in_reasoning)
        return loopguard.LoopWatch(
            self.think_end_id,
            self.digit_ids,
            in_r,
            base=int(base),
            budget=0,
            loops=True,
        )

    def loop_bridge_ids(self, *, plan: Optional[Dict[str, Any]] = None) -> np.ndarray:
        return np.asarray([self.think_end_id], dtype=np.int32)

    def think_close_ids(self, *, plan: Optional[Dict[str, Any]] = None) -> Tuple[int, ...]:
        return (self.think_end_id,)

    def loop_notice(self, kind: str) -> Optional[str]:
        return None if kind == "budget" else loopguard.NOTICE

    def required_tool_grammar(
        self,
        tools: Sequence[dict],
        tool_choice: Any,
    ) -> Tuple[Any, Tuple[int, ...], Tuple[int, ...]]:
        forced_name: Optional[str] = None
        if isinstance(tool_choice, dict):
            if tool_choice.get("type") == "function" and isinstance(tool_choice.get("function"), dict):
                nm = tool_choice["function"].get("name")
                if isinstance(nm, str) and nm:
                    forced_name = nm
            elif tool_choice.get("type") in ("tool", "function") and isinstance(tool_choice.get("name"), str) and tool_choice["name"]:
                forced_name = tool_choice["name"]
        eff_tools: Sequence[dict] = tools
        if forced_name is not None:
            matched = [t for t in tools if ((t.get("function") or t).get("name") == forced_name)]
            if not matched:
                raise RequestError(f"tool_choice names a function that is not in tools: {forced_name!r}")
            eff_tools = matched
        gram = Qwen4XmlToolGrammar(eff_tools, gmod=grammar)
        return gram, (self.tool_call_open_id,), (self.tool_call_close_id,)

    def parse_relaxed_tool_call(self, inner_text: str, tools: Sequence[dict]) -> Optional[Dict[str, Any]]:
        return _parse_qwen4_tool_call_relaxed(inner_text, tools)

    def initial_constraint(self, prepared: PreparedTurn, params: ChatParams) -> Optional[TokenConstraint]:
        return None

    def on_token_constraint(
        self,
        tid: int,
        prev_mode: str,
        stream: Any,
        state: Dict[str, Any],
    ) -> Tuple[Optional[str], Optional[TokenConstraint]]:
        return None, None

    def special_ids_for_mask(self, eos_ids: Tuple[int, ...], suppressed_ids: FrozenSet[int]) -> FrozenSet[int]:
        base = frozenset(getattr(self.tok, "all_special_ids_set", ()))
        return base | frozenset(int(x) for x in eos_ids) | frozenset(int(x) for x in suppressed_ids)

    def get_mask_cache(
        self,
        *,
        eos_ids: Tuple[int, ...],
        suppressed_ids: FrozenSet[int],
        vocab_size: Optional[int] = None,
    ) -> Any:
        special = self.special_ids_for_mask(eos_ids, suppressed_ids)
        vsize = int(vocab_size) if vocab_size else self.tok.vocab_size
        with self._mask_cache_lock:
            if self._mask_cache is None or getattr(self._mask_cache, "_q4_sp_key", None) != (vsize, special):
                try:
                    cache = grammar.get_token_mask_cache(self.tok, vocab_size=vsize, special_ids=special)
                except Exception:
                    cache = _StandaloneTokenMaskCache(self.tok, special_ids=special)
                try:
                    setattr(cache, "_q4_sp_key", (vsize, special))
                except Exception:
                    pass
                self._mask_cache = cache
            return self._mask_cache

    def stop_prefix_tokens(
        self,
        ids: np.ndarray,
        in_reasoning: bool,
        eos_ids: Tuple[int, ...],
        stops: Sequence[str],
    ) -> int:
        arr = np.asarray(ids, dtype=np.int32).ravel()
        if not stops or arr.size == 0:
            return int(arr.size)
        sf = StopFilter(stops)
        st = Qwen4OutputStream(self.tok, in_reasoning, tools=None, hidden_ids=eos_ids)
        for i in range(int(arr.size)):
            for kind, text in st.feed_token(int(arr[i])):
                if kind == "content":
                    sf.push(text)
                    if sf.hit:
                        return i + 1
        return int(arr.size)

    def committed_prefix_tokens(
        self,
        ids: np.ndarray,
        in_reasoning: bool,
        eos_ids: Tuple[int, ...],
        *,
        stops: Sequence[str] = (),
        tools: Optional[Sequence[dict]] = None,
        single_tool_only: bool = False,
        kept_content_len: Optional[int] = None,
    ) -> int:
        """Compute exact generated prefix length matching the final returned assistant response."""
        arr = np.asarray(ids, dtype=np.int32).ravel()
        n = int(arr.size)
        if n == 0:
            return 0
        limit = n
        if single_tool_only and tools:
            st_tc = Qwen4OutputStream(self.tok, in_reasoning, tools=tools, hidden_ids=eos_ids)
            for i in range(n):
                st_tc.feed_token(int(arr[i]))
                if st_tc.tool_calls >= 1:
                    limit = min(limit, i + 1)
                    break
        if stops and kept_content_len is not None:
            st_c = Qwen4OutputStream(self.tok, in_reasoning, tools=tools, hidden_ids=eos_ids)
            cum_len = 0
            for i in range(limit):
                for kind, payload in st_c.feed_token(int(arr[i])):
                    if kind == "content" and isinstance(payload, str):
                        cum_len += len(payload)
                if cum_len > kept_content_len:
                    limit = min(limit, i)
                    break
        return limit

    def record_committed_turn(
        self,
        *,
        prep: PreparedTurn,
        gen_ids: Sequence[int] | np.ndarray,
        content: str,
        tool_calls: Sequence[dict],
    ) -> None:
        cache = self.committed_turn_cache
        if cache is None or not committed_turns_enabled() or prep.visual is not None:
            return
        asst_open = self.tok.tokenize_segment("<|im_start|>assistant\n", allow_special=True)
        generation_open = [*asst_open, self.think_start_id]
        if not prep.in_reasoning:
            generation_open.append(self.think_end_id)
        # Strip the generation framing to match the encoder's prefix before the assistant message.
        if not np.array_equal(prep.prompt_ids[-len(generation_open):], generation_open):
            return

        raw_ids = [int(x) for x in np.asarray(gen_ids, dtype=np.int32).ravel().tolist()]
        eos_set = set(int(x) for x in self.eos_ids)
        while raw_ids and raw_ids[-1] in eos_set:
            raw_ids.pop()
        asst_close = self.tok.tokenize_segment("<|im_end|>\n", allow_special=True)
        if prep.in_reasoning:
            if self.think_end_id not in raw_ids:
                return
            close_idx = raw_ids.index(self.think_end_id)
            reason_ids = raw_ids[:close_idx]
            post_ids = raw_ids[close_idx + 1 :]
            raw_reason = self.tok.decode(reason_ids) if reason_ids else ""
            ids_with = [*asst_open, self.think_start_id, *raw_ids, *asst_close]
            ids_without = [*asst_open, self.think_start_id, self.think_end_id, *post_ids, *asst_close]
        else:
            raw_reason = ""
            ids_with = [*asst_open, self.think_start_id, self.think_end_id, *raw_ids, *asst_close]
            ids_without = list(ids_with)
        cache.record(
            content,
            tool_calls,
            parent_ids=prep.prompt_ids[:-len(generation_open)],
            ids_with_think=ids_with,
            ids_without_think=ids_without,
            raw_reasoning_text=raw_reason,
        )


# ---- Declarative ModelSpec hooks ------------------------------------------------------------------------------------
def _load_qwen4_pack(root: Any, **kw: Any) -> Dict[str, Any]:
    from pathlib import Path

    p = Path(root)
    return {"root": p, "arch": QWEN4_ARCH}


def _build_qwen4_dialect(formatter: Any, **kw: Any) -> Qwen4Dialect:
    return Qwen4Dialect(formatter)


def _build_qwen4_adapter(engine: Any, **kw: Any) -> Qwen4EngineAdapter:
    return Qwen4EngineAdapter(engine, vision=kw.get("vision"))


def _build_qwen4_draft_policy(mode: str = "auto", **kw: Any) -> AdaptiveCostDraftPolicy:
    return AdaptiveCostDraftPolicy(
        mode=mode,  # type: ignore[arg-type]
        draft_mode_name=str(kw.get("draft_mode_name", "DFlash2")),
        draft_block_size=int(kw.get("draft_block_size", 0) or 0),
        supports_spec_sampling=bool(kw.get("supports_spec_sampling", False)),
        say=kw.get("say"),
        clock=kw.get("clock") or __import__("time").perf_counter,
    )


def _qwen4_plan_context(pack_or_info: Any, args: Any, det: Any) -> Any:
    from .. import qwen4_gpu_plan
    return qwen4_gpu_plan.plan_qwen4(gpu=det)


def _qwen4_kv_bytes_per_token(_cfg: Any = None, **opts: Any) -> int:
    # RotG4 default on Qwen4-35B-A3B (10 full-attn layers, 2 KV heads, dim 256)
    return int(opts.get("kv_bytes_per_token", 5760))


def _qwen4_configure_server(cfg: Any, pack_or_opts: Any = None) -> Any:
    opts = pack_or_opts if isinstance(pack_or_opts, dict) else {}
    return configure_server_config(
        cfg,
        loop_passes=opts.get("loop_passes"),
        loop_omega=opts.get("loop_omega"),
        loop_think_only=opts.get("loop_think_only"),
    )


QWEN4_SPEC = ModelSpec(
    name="qwen4",
    priority=20,
    arch_aliases=(QWEN4_ARCH,),
    hf_model_types=(QWEN4_ARCH, "qwen4_moe_text"),
    container_magics=QWEN4_CONTAINER_MAGICS,
    caps=ModelCaps(
        supports_thinking=True,
        supports_thinking_budget=True,
        supports_tools=True,
        supports_tool_choice_required=True,
        supports_response_format=True,
        supports_vision=True,
        supports_parallel=False,
        supports_suppress=True,
        supports_steer=True,
        supports_loop_adapter=True,
        supports_yarn2=False,
        supports_wide_check=False,
        supports_copy_edit=False,
        keep_tool_ids=True,
        vision_parts_in_tool_role=True,
        full_vocab_sampling=True,
        default_loop_omega=0.0,
    ),
    sampling_defaults=dict(QWEN4_SAMPLING_DEFAULTS),
    effort_aliases=dict(QWEN4_EFFORT_ALIASES),
    eos_ids_default=EOS_IDS,
    vocab_size_default=QWEN4_VOCAB_SIZE,
    hidden_size_default=QWEN4_HIDDEN,
    context_margin=CONTEXT_MARGIN,
    min_output_room=0,
    min_tool_output_room=0,
    load_pack=_load_qwen4_pack,
    build_dialect=_build_qwen4_dialect,
    build_adapter=_build_qwen4_adapter,
    build_draft_policy=_build_qwen4_draft_policy,
    memory_hooks=MemoryProfileHooks(
        plan_context=_qwen4_plan_context,
        kv_bytes_per_token=_qwen4_kv_bytes_per_token,
    ),
    configure_server=_qwen4_configure_server,
)


__all__ = [
    "Qwen4EngineAdapter",
    "Qwen4Dialect",
    "QWEN4_SPEC",
]
