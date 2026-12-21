# SPDX-License-Identifier: Apache-2.0
"""Compare Qwen4 state after serial replay, verification and prefill of the same tokens.

Only inspect v3 checkpoints saved by the current engine. Pool indices in the report
are zero-based within each component, not transformer layer numbers. A byte
difference alone does not establish a change in the model's next prediction.
"""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from .qwen4_native import Qwen4Engine, Qwen4Error


def _segments(blob):
    # src/qwen4/q4_state_blob.hpp (packed Q4StateHeader) and
    # EngineQwen4::state_segments define this layout. Reject unknown versions.
    if len(blob) < 136 or struct.unpack_from("<4sII", blob) != (b"YQ4S", 3, 136):
        raise ValueError("expected a Qwen4 v3 checkpoint")
    total, = struct.unpack_from("<Q", blob, 16)
    gdn, qsa, _, vocab, capacity, rot, ple, conv, draft, _, pos = struct.unpack_from("<11i", blob, 32)
    hybrid, host, passes = struct.unpack_from("<3i", blob, 104)
    if (total != len(blob) or not 0 < pos <= capacity or min(gdn, qsa) < 0 or vocab <= 0
            or ple not in (1, 2, 3) or any(x not in (0, 1) for x in (rot, conv, draft, hybrid))
            or host != 744 + hybrid * pos * 4):
        raise ValueError("invalid checkpoint layout")
    yield "header", 12
    yield "header_crc", 4
    yield "configuration", 64
    yield "draft_position", 4
    yield "ple_host", 8
    yield "payload_crc", 4
    yield "configuration", 36
    yield "logits_unavailable", 4
    for name, size in (("gdn_state", 32 * 128 * 128 * 4), ("gdn_conv", 8192 * 3 * 4)):
        for layer in range(gdn):
            yield f"{name}.{layer}", size
    if conv:
        yield "ple_conv", 8192 * 9 * 4
    yield "ple_device_mmap" if ple == 3 else "ple_device", 8
    for layer in range(qsa):
        if rot:
            yield f"kv_codes.{layer}", 4 * pos * 128
            yield f"kv_scales.{layer}", 4 * pos * 8
            yield f"kv_sinks.{layer}", 4 * 16 * 256 * 2
            yield f"kv_ring.{layer}", 4 * 512 * 256 * 2
            yield f"kv_tags.{layer}", 512 * 4
        else:
            yield f"kv_bf16.{layer}", 4 * pos * 256 * 2
        yield f"index.{layer}", (pos // 4) * 132
        yield f"index_tail.{layer}", 128 * 4 + 8
    if draft:
        yield "draft_ring", 5 * 2 * 2 * 2048 * 128 * 2
    if passes > 1:
        yield "loop", 4
    yield "logits", vocab * 4
    yield "host", host


def differences(left, right):
    """Count differing bytes by pool slot. Keep checksums and mmap device context visible."""
    if len(left) != len(right):
        raise ValueError("different checkpoint lengths")
    result = {}
    offset = 0
    for name, size in _segments(left):
        end = offset + size
        if end > len(left):
            raise ValueError("truncated checkpoint")
        a = np.frombuffer(left, np.uint8, size, offset)
        b = np.frombuffer(right, np.uint8, size, offset)
        count = int(np.count_nonzero(a != b))
        if count:
            if name in ("header", "configuration"):
                raise ValueError("different engine, configuration or position")
            result[name] = count
        offset = end
    if offset != len(left):
        raise ValueError("unexpected checkpoint size")
    return result


def snapshot(engine):
    buf = engine.host_buffer(engine.state_bytes())
    try:
        size = engine.save_state(buf)
        return ctypes.string_at(buf.ptr, size)
    finally:
        buf.free()


def compare(engine, tokens, start, width):
    """Compare committed state and a forced next step against eager serial decode."""
    if start < 1 or width < 1 or start + width >= len(tokens):
        raise ValueError("need a prefix, valid commit width and a continuation token")
    engine.reset()
    prefix = tokens[:start]
    prediction = engine.prefill(prefix)
    saved = engine.host_buffer(engine.state_bytes())
    try:
        size = engine.save_state(saved)
        suffix = tokens[start:start + width]
        results = {}
        modes = ["serial", "replay", "verify", "prefill"]
        if width > 8:
            modes.append("prefill_by_8")
        for mode in modes:
            if mode != "serial":
                engine.restore_state(saved, size, prefix, prediction)
            if mode in ("serial", "replay"):
                for token in suffix:
                    engine.step(token, use_graph=False)
            elif mode == "prefill":
                engine.prefill(suffix)
            else:
                for offset in range(0, width, 8):
                    chunk = suffix[offset:offset + 8]
                    if mode == "verify":
                        engine.verify_batch_logits(chunk, return_logits=True, return_top1_val=False, allow_fallback=False)
                    else:
                        engine.prefill(chunk)
            if not np.isfinite(engine.get_logits()).all():
                raise ValueError("nonfinite frontier logits")
            state = snapshot(engine)
            engine.step(tokens[start + width], use_graph=False)
            follow = engine.get_logits().copy()
            if not np.isfinite(follow).all():
                raise ValueError("nonfinite continuation logits")
            if mode == "serial":
                reference, logits = state, follow
            else:
                results[mode] = {
                    "bytes_changed": differences(reference, state),
                    "continuation_exact": logits.tobytes() == follow.tobytes(),
                    "top1_match": int(logits.argmax()) == int(follow.argmax()),
                    "max_abs": float(np.max(np.abs(logits.astype(np.float64) - follow))),
                }
            del state
        return results
    finally:
        saved.free()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare Qwen4 v3 checkpoints and one forced continuation against eager serial decode.",
        epilog="Differences are observations. Exit 0 means the report was written, not that every path matched.",
    )
    parser.add_argument("--weights", type=Path, required=True, help="Qwen4 weights container")
    parser.add_argument("--ple", type=Path, required=True, help="PLE8 sidecar for mmap")
    parser.add_argument("--library", type=Path, required=True, help="Qwen4 native library")
    parser.add_argument("--tokens", type=Path, required=True, help="JSON array with prefix, suffix and one more token")
    parser.add_argument("--output", type=Path, required=True, help="JSON report, no checkpoint contents")
    parser.add_argument("--prefix", type=int, nargs="+", default=[60, 252, 508, 2044],
                        help="prefix lengths in tokens (default: 60 252 508 2044)")
    parser.add_argument("--width", type=int, default=8,
                        help="suffix length (default: 8). Above 8, also test prefill in chunks of 8")
    args = parser.parse_args(argv)
    if min(args.prefix) < 1 or args.width < 1:
        parser.error("prefixes and width must be positive")
    required = max(args.prefix) + args.width + 1
    try:
        for path in (args.weights, args.ple, args.library, args.tokens):
            if not path.is_file():
                raise ValueError(f"input is not a file: {path}")
            if args.output.exists() and args.output.samefile(path):
                raise ValueError("output must be separate from input files")
        raw = args.tokens.read_bytes()
        tokens = json.loads(raw)
        if not isinstance(tokens, list) or any(type(t) is not int or not 0 <= t < 2**31 for t in tokens):
            raise ValueError("expected a JSON array of nonnegative int32 token IDs")
        if len(tokens) < required:
            raise ValueError(f"need at least {required} tokens including the forced continuation, got {len(tokens)}")
        cases = []
        max_ctx = max(4096, required)
        with Qwen4Engine(args.weights, args.ple, dll=args.library.resolve(), ple_mode="mmap",
                         max_ctx=max_ctx, use_graph=False) as engine:
            if max(tokens[:required]) >= engine.vocab_size:
                raise ValueError("token ID outside the model vocabulary")
            for start in args.prefix:
                results = compare(engine, tokens, start, args.width)
                cases.append({"prefix": start, "width": args.width, "results": results})
        report = {
            "library": str(args.library.resolve()), "weights": str(args.weights), "ple": str(args.ple),
            "tokens_sha256": hashlib.sha256(raw).hexdigest(), "max_ctx": max_ctx, "ple_mode": "mmap",
            "cases": cases,
        }
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError, Qwen4Error) as exc:
        parser.error(str(exc))
    for case in cases:
        print(f"Prefix {case['prefix']} tokens, suffix {args.width} tokens")
        for mode, result in case["results"].items():
            changed = sorted({key.split(".")[0] for key in result["bytes_changed"]})
            state = "changed " + ", ".join(changed) if changed else "byte-identical"
            follow = "bitwise match" if result["continuation_exact"] else (
                f"max abs {result['max_abs']:.6g}, top-1 {'same' if result['top1_match'] else 'different'}")
            print(f"  {mode}  |  state {state}  |  next logits {follow}")
    print(f"JSON report written to {args.output}")


if __name__ == "__main__":
    main()
