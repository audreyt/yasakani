# SPDX-License-Identifier: Apache-2.0
"""Read just the Nano tokenizer and use Basalt's v15 text dialect, never its server."""
from __future__ import annotations

import codecs
import hashlib
import importlib
import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Protocol, TypeAlias

Json: TypeAlias = "None | bool | int | float | str | list[Json] | dict[str, Json]"
Fields: TypeAlias = dict[str, Json]
Spans: TypeAlias = list[tuple[int, int]]

# All Basalt Python sources imported below, in digest order, at v0.9.0
# e013a79b3a598630784c716f058a0db1185e9f2e. This detects drift, not an untrusted tree.
SOURCES = (
    "tools/model_file", "tools/tokenizer", "serve/__init__", "serve/frontend",
    "serve/api/__init__", "serve/api/documents", "serve/engine/__init__",
    "serve/engine/image_source", "serve/security", "serve/output_parser",
    "serve/tool_calls", "serve/models/__init__", "serve/models/mistral5",
)
PIN = "e4feb4c18ae9888e0ef5152aae317219d4101e192474dc79c35c94bb53b146d7"


def _source(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _dialect(root: Path) -> ModuleType:
    # Basalt uses absolute 'serve.*' imports. Bind the exact package, not the
    # similarly named entry script or a package on PYTHONPATH. Startup only.
    if any(n == "serve" or n.startswith("serve.") for n in sys.modules):
        raise ImportError("run tools/nano/serve.py as a standalone script")
    sys.modules["serve"] = _source("serve", root / "serve/__init__.py")
    try:
        return importlib.import_module("serve.models.mistral5")
    finally:
        for name in tuple(sys.modules):
            if name == "serve" or name.startswith("serve."):
                del sys.modules[name]


class Tokenizer(Protocol):
    tokens: list[str]
    special_tokens: dict[str, int]

    def encode(self, text: str, *, parse_special: bool, plain: Spans, cuts: list[int]) -> list[int]: ...
    def token_bytes(self, i: int) -> bytes: ...


class Template(Protocol):
    def render_spans(self, messages: list[Fields], tools: list[Fields], *,
                     reasoning_effort: str) -> tuple[str, Spans, list[int]]: ...


class Call(Protocol):
    name: str
    id: str
    arguments: Fields


class Event(Protocol):
    kind: str
    text: str
    call: Call | None


class Parser(Protocol):
    def feed(self, delta: str) -> list[Event]: ...
    def finish(self) -> list[Event]: ...


class Dialect(Protocol):
    def template(self, source: str) -> Template: ...
    def parser(self, thinking: bool, tools: list[Fields], stream_tools: bool) -> Parser: ...


@dataclass(frozen=True, slots=True)
class Codec:
    tok: Tokenizer
    dialect: Dialect

    @classmethod
    def load(cls, root: Path, pack: Path) -> Codec:
        paths = [(root / (name + ".py")).resolve(strict=True) for name in SOURCES]
        if not all(path.is_relative_to(root) for path in paths):
            raise ImportError("Basalt source outside --basalt")
        if hashlib.sha256(b"\0".join(p.read_bytes() for p in paths)).hexdigest() != PIN:
            raise ImportError("expected the pinned Basalt v0.9.0 Python sources")
        model = _source("nano_model_file", paths[0]).ModelFile(str(pack))
        tokenizer = _source("nano_tokenizer", paths[1]).Tokenizer

        def section(name: str) -> bytes:
            key = "tokenizer/" + name
            if model.section(key)[1] > 64 << 20 or not model.verify(key):
                raise ImportError("bad tokenizer section: " + name)
            return model.read(key)

        if json.loads(section("tokenizer.json"))["pre"] != "mistral5":
            raise ImportError("expected Mistral 5 tokenizer")
        vocab = json.loads(section("vocab.json"))
        if sorted(vocab.values()) != list(range(len(vocab))):
            raise ImportError("invalid vocabulary IDs")
        tokens = sorted(vocab, key=vocab.__getitem__)
        merges = section("merges.txt").decode().replace("\r\n", "\n").split("\n")
        tok = tokenizer(tokens, merges, json.loads(section("token_type.json")), pre="mistral5")
        tok.PIECE_CACHE_MAX = 0  # don't retain user text in the tokenizer's per-piece memo
        if not {"<s>", "</s>", "[INST]", "[/INST]", "[IMG]"} <= tok.special_tokens.keys():
            raise ImportError("missing v15 controls")
        return cls(tok, _dialect(root).Mistral5())

    def prompt(self, messages: list[Fields], tools: list[Fields], effort: str) -> list[int]:
        text, plain, cuts = self.dialect.template("").render_spans(
            messages, tools, reasoning_effort=effort)
        if len(text.encode()) > 1 << 20:
            raise InputError("prompt too large", 413)
        # Tekken's right-aligned number split looks ahead to the end of the
        # number at each group. Don't allow a single megabyte-long number.
        run = 0
        for char in text:
            run = run + 1 if char.isnumeric() else 0
            if run > 1024:
                raise InputError("numeric run too long", 413)
        return self.tok.encode(text, parse_special=True, plain=plain, cuts=cuts)


class InputError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


class Reply:
    """Accumulate a message and expose identical deltas for streaming clients."""

    def __init__(self, codec: Codec, tools: list[Fields]):
        self.tok = codec.tok
        self.parser = codec.dialect.parser(True, tools, stream_tools=False)
        self.allowed = {str(tool["name"]) for tool in tools}
        self.utf8 = codecs.getincrementaldecoder("utf-8")("replace")
        self.text: dict[str, list[str]] = {"content": [], "reasoning_content": []}
        self.calls: list[Json] = []
        self.size = 0

    def decode(self, token: int | None) -> list[Fields]:
        if token == self.tok.special_tokens["</s>"]:
            return []
        raw = b"" if token is None else self.tok.token_bytes(token)
        self.size += len(raw)
        if self.size > 4 << 20:
            raise OverflowError("response too large")
        events = self.parser.feed(self.utf8.decode(raw, final=token is None))
        if token is None:
            events += self.parser.finish()
        deltas: list[Fields] = []
        for event in events:
            call = event.call
            if event.kind == "tool_call" and call:
                args = json.dumps(call.arguments, allow_nan=False)
                if call.name in self.allowed:
                    item: Fields = {"id": call.id, "type": "function",
                                    "function": {"name": call.name, "arguments": args}}
                    deltas.append({"tool_calls": [{"index": len(self.calls), **item}]})
                    self.calls.append(item)
                    continue
                text = f"[TOOL_CALLS]{call.name}[ARGS]{args}"
            else:
                text = event.text
            field = "reasoning_content" if event.kind == "reasoning" else "content"
            self.text[field].append(text)
            deltas.append({field: text})
        return deltas

    def message(self) -> Fields:
        msg: Fields = {"role": "assistant", "content": "".join(self.text["content"])}
        if self.text["reasoning_content"]:
            msg["reasoning_content"] = "".join(self.text["reasoning_content"])
        if self.calls:
            msg["tool_calls"] = self.calls
            msg["content"] = msg["content"] or None
        return msg
