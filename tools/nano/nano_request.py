# SPDX-License-Identifier: Apache-2.0
"""Parse the supported Chat Completions subset into a single native request."""
from __future__ import annotations

import base64
import json
import math
import re
from dataclasses import dataclass

from .nano_codec import Codec, Fields, InputError, Json

MODEL = "Mistral-5-Nano"
IMAGE_BYTES = 8 << 20
KEYS = frozenset({
    "model", "messages", "tools", "tool_choice", "reasoning_effort", "stream", "stream_options",
    "max_tokens", "max_completion_tokens", "temperature", "top_p", "top_k", "seed",
    "prompt_cache_key", "cache_key",
})


@dataclass(frozen=True, slots=True)
class Policy:
    context: int
    vision: bool = False
    cache_mib: int = 0
    cancel: bool = False


@dataclass(frozen=True, slots=True)
class Generation:
    limit: int
    ids: list[int]
    options: list[str]
    images: list[tuple[int, bytes]]
    tools: list[Fields]
    stream: bool
    include_usage: bool

    def command(self, rid: int | None) -> bytes:
        words = ["GEN", str(self.limit), *self.options]
        if rid is not None:
            words.append(f"rid={rid}")
        words.extend(f"img={offset}:{image.hex()}" for offset, image in self.images)
        words.append(",".join(map(str, self.ids)))
        return (" ".join(words) + "\n").encode("ascii")


def _unique(pairs: list[tuple[str, Json]]) -> Fields:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise InputError("duplicate JSON key")
    return result


def _finite(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise InputError("non-finite number")
    return number


def _parse_int(value: str) -> int:
    if len(value) > 1024:
        raise InputError("JSON integer too long", 413)
    return int(value)


def _object(text: str) -> Fields:
    data = json.loads(text, object_pairs_hook=_unique, parse_constant=_finite, parse_float=_finite,
                      parse_int=_parse_int)
    if not isinstance(data, dict):
        raise InputError("expected JSON object")
    return data


def _rows(value: Json, limit: int) -> list[Fields]:
    if not isinstance(value, list) or len(value) > limit:
        raise InputError("expected bounded array")
    items: list[Fields] = []
    for row in value:
        if not isinstance(row, dict):
            raise InputError("expected array of objects")
        items.append(row)
    return items


def _function(item: Fields) -> Fields:
    fn = item.get("function")
    if item.get("type") != "function" or not isinstance(fn, dict):
        raise InputError("expected function")
    name = fn.get("name")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
        raise InputError("invalid function name")
    if not isinstance(fn.get("parameters", {}), dict) or not isinstance(fn.get("description", ""), str):
        raise InputError("invalid function schema")
    return fn


def _image(source: Json, remaining: int) -> bytes:
    url = source.get("url") if isinstance(source, dict) else source
    if not isinstance(url, str):
        raise InputError("expected inline image_url")
    prefix, _, payload = url.partition(",")
    if prefix not in ("data:image/jpeg;base64", "data:image/png;base64"):
        raise InputError("only inline JPEG or PNG allowed")
    if len(payload) > 4 * ((remaining + 2) // 3):
        raise InputError("image budget exceeded", 413)
    raw = base64.b64decode(payload, validate=True)
    if len(raw) > remaining:
        raise InputError("image budget exceeded", 413)
    # Reject mismatched containers before IPC. The native decoder validates pixels.
    if prefix == "data:image/png;base64":
        if not raw.startswith(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR") or not raw.endswith(b"IEND\xaeB`\x82"):
            raise InputError("invalid PNG")
    elif not raw.startswith(b"\xff\xd8\xff") or not raw.endswith(b"\xff\xd9"):
        raise InputError("invalid JPEG")
    return raw


def _messages(data: Json, vision: bool) -> tuple[list[Fields], list[bytes]]:
    messages = _rows(data, 1024)
    images: list[bytes] = []
    for msg in messages:
        role = msg.get("role")
        if role not in ("system", "assistant", "user", "tool"):
            raise InputError("invalid role")
        if not isinstance(msg.get("reasoning_content", ""), str):
            raise InputError("invalid reasoning_content")
        calls = _rows(msg.get("tool_calls", []), 128)
        if calls and role != "assistant":
            raise InputError("unexpected tool calls")
        for call in calls:
            fn = _function(call)
            args = fn.get("arguments", {})
            if isinstance(args, str):
                args = _object(args)
            if not isinstance(args, dict):
                raise InputError("invalid tool arguments")
            fn["arguments"] = args
        content = msg.get("content")
        if isinstance(content, str) or (calls and content is None):
            continue
        parts = _rows(content, 256)
        if not parts:
            raise InputError("missing content")
        for part in parts:
            if part.get("type") == "text" and isinstance(part.get("text"), str):
                continue
            if part.get("type") != "image_url" or not vision or role not in ("user", "tool"):
                raise InputError("unsupported content part")
            if len(images) == 4:
                raise InputError("too many images")
            images.append(_image(part.get("image_url"), IMAGE_BYTES - sum(map(len, images))))
            part.clear()
            part["type"] = "image"
    if not any(m["role"] == "user" for m in messages):
        raise InputError("user message required")
    return messages, images


def _integer(value: Json, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise InputError("integer out of range")
    return value


def _options(data: Fields, policy: Policy, with_images: bool) -> list[str]:
    temp, top_p = data.get("temperature", 0), data.get("top_p", 1)
    if isinstance(temp, bool) or not isinstance(temp, (int, float)) or not 0 <= temp <= 2 or 0 < temp < 1e-6:
        raise InputError("invalid temperature")
    if isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not 1e-6 <= top_p <= 1:
        raise InputError("invalid top_p")
    top_k = _integer(data.get("top_k", 20), 1, 64)
    seed = _integer(data.get("seed", 1), 0, 2**64 - 1)
    result = [f"temperature={temp}", f"top_p={top_p}", f"top_k={top_k}", f"seed={seed}"]
    if "cache_key" in data or "prompt_cache_key" in data:
        key = data.get("prompt_cache_key", data.get("cache_key"))
        if (not policy.cache_mib or ("cache_key" in data and "prompt_cache_key" in data)
                or not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", key)):
            raise InputError("cache disabled or invalid cache key")
        if not with_images:
            result.append("cache=" + key)
    return result


def parse(raw: bytes, codec: Codec, policy: Policy) -> Generation:
    # Limit object proliferation before parsing even an image-sized body.
    if raw.count(b"{") + raw.count(b"[") + raw.count(b",") > 100_000:
        raise InputError("JSON too complex", 413)
    data = _object(raw.decode("utf-8"))
    if data.keys() - KEYS or data.get("model", MODEL) != MODEL:
        raise InputError("unsupported option or model")
    if "max_tokens" in data and "max_completion_tokens" in data:
        raise InputError("use one output limit")
    limit = _integer(data.get("max_tokens", data.get("max_completion_tokens", 512)), 1, policy.context)
    stream = data.get("stream", False)
    opts = data.get("stream_options", {})
    if not isinstance(stream, bool) or not isinstance(opts, dict) or opts.keys() - {"include_usage"}:
        raise InputError("invalid stream settings")
    include_usage = opts.get("include_usage", False)
    if not isinstance(include_usage, bool):
        raise InputError("invalid include_usage")
    tools = [_function(t) for t in _rows(data.get("tools", []), 128)]
    if data.get("tool_choice") == "none":
        tools = []
    elif data.get("tool_choice", "auto") != "auto":
        raise InputError("only auto and none are supported")
    effort = data.get("reasoning_effort", "high")
    if not isinstance(effort, str) or effort not in ("low", "high", "max"):
        raise InputError("invalid reasoning effort")
    messages, images = _messages(data.get("messages"), policy.vision)
    options = _options(data, policy, bool(images))
    ids = codec.prompt(messages, tools, effort)
    if not ids or len(ids) + limit > policy.context:
        raise InputError("prompt and completion must fit context")
    marker = codec.tok.special_tokens["[IMG]"]
    offsets = [i for i, token in enumerate(ids) if token == marker]
    if len(offsets) != len(images):
        raise InputError("ambiguous image position")
    return Generation(limit, ids, options, list(zip(offsets, images)), tools, stream, include_usage)
