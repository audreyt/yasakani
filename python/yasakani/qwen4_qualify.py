# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Differential numerical qualification through the Qwen4 inference ABI."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .qwen4_native import DRAFT_DFLASH2, KV_ROTG4, PLE_MODE_BY_NAME, Qwen4Engine, Qwen4Error


VERIFY_WIDTH = 8
DECODE_ROWS = 2 * VERIFY_WIDTH
WRAP_POSITIONS = (512, 2048)
SPARSE_AFTER = 2051
PREFILL_END = 2080
PREFILL_SPLITS = (
    (500, 1000, 1500, 2000, SPARSE_AFTER - 4, PREFILL_END),
    (500, 1000, 1500, 2000, SPARSE_AFTER, PREFILL_END),
)
CASES = ("verify", "prefill", "graph", "draft", "selfcheck")
RELATIVE_FLOOR = 1e-6
BIT_COUNTS = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1)


@dataclass(frozen=True)
class Limits:
    exact: bool = False
    max_abs: float | None = None
    max_rel: float | None = None

    def __post_init__(self):
        for value in (self.max_abs, self.max_rel):
            if value is not None and (not np.isfinite(value) or value < 0):
                raise ValueError("logit limits must be finite and nonnegative")

    def accepts(self, metrics: dict) -> bool:
        return (
            metrics["reference_nonfinite"] == metrics["candidate_nonfinite"] == 0
            and (not self.exact or metrics["different_values"] == 0)
            and (self.max_abs is None or metrics["max_abs_diff"] <= self.max_abs)
            and (self.max_rel is None or metrics["max_rel_diff"] <= self.max_rel)
        )


def _numeric_diff(reference: np.ndarray, candidate: np.ndarray) -> dict:
    if reference.shape != candidate.shape or reference.ndim != 1 or not reference.size:
        raise ValueError("expected nonempty FP32 vectors of the same shape")
    if reference.dtype != np.float32 or candidate.dtype != np.float32:
        raise ValueError("expected FP32 vectors for bit comparison")
    ref_bits = reference.view(np.uint32)
    got_bits = candidate.view(np.uint32)
    xor = ref_bits ^ got_bits
    ref_finite = np.isfinite(reference)
    got_finite = np.isfinite(candidate)
    finite = ref_finite & got_finite
    ref = reference[finite].astype(np.float64)
    got = candidate[finite].astype(np.float64)
    abs_diff = np.abs(ref - got)

    def ulp_order(bits):
        magnitude = (bits & 0x7fffffff).astype(np.int64)
        return np.where(bits & 0x80000000, -magnitude, magnitude)

    return {
        "values": reference.size,
        "reference_nonfinite": int(np.count_nonzero(~ref_finite)),
        "candidate_nonfinite": int(np.count_nonzero(~got_finite)),
        "max_abs_diff": float(abs_diff.max()) if ref.size else None,
        "max_rel_diff": float((abs_diff / np.maximum(np.abs(ref), RELATIVE_FLOOR)).max()) if ref.size else None,
        "max_ulp_diff": int(np.abs(ulp_order(ref_bits[finite]) - ulp_order(got_bits[finite])).max()) if ref.size else None,
        "different_values": int(np.count_nonzero(xor)),
        "different_bits": int(BIT_COUNTS[xor.view(np.uint8)].sum()),
    }


def compare_logits(reference: np.ndarray, candidate: np.ndarray, top_k: int = 5) -> dict:
    """Compare FP32 rows, ranking finite logits with lower token IDs breaking ties."""
    metrics = _numeric_diff(reference, candidate)
    if not 1 <= top_k <= reference.size:
        raise ValueError("top_k must be in [1, vocab_size]")

    def top_ids(row):
        ids = np.flatnonzero(np.isfinite(row))
        return ids[np.argsort(-row[ids], kind="stable")[:top_k]].tolist()

    ref, got = top_ids(reference), top_ids(candidate)
    return {
        **metrics,
        "reference_top_k": ref,
        "candidate_top_k": got,
        "top1_agreement": bool(ref and got and ref[0] == got[0]),
        "top_k_set_agreement": len(ref) == len(got) == top_k and set(ref) == set(got),
        "top_k_overlap": len(set(ref).intersection(got)),
    }


@dataclass(frozen=True)
class Row:
    position: int  # Number of tokens consumed before predicting the next token.
    prediction: int
    logits: np.ndarray


def _row(engine, prediction: int, position: int) -> Row:
    actual = engine.position()
    if actual != position:
        raise Qwen4Error(f"expected engine position {position}, got {actual}")
    return Row(position, prediction, engine.get_logits())


def _compare_row(reference: Row, candidate: Row, top_k: int, limits: Limits) -> dict:
    if reference.position != candidate.position:
        raise ValueError("cannot compare predictions at different positions")
    metrics = compare_logits(reference.logits, candidate.logits, top_k)
    native_match = reference.prediction == candidate.prediction
    return {
        "position": reference.position,
        "reference_prediction": reference.prediction,
        "candidate_prediction": candidate.prediction,
        **metrics,
        "passed": native_match and metrics["top1_agreement"] and limits.accepts(metrics),
    }


def _prefill(engine, tokens, ends):
    engine.reset()
    begin = 0
    for end in ends:
        prediction = engine.prefill(tokens[begin:end])
        begin = end
    return prediction


def _decode(engine, tokens, start, *, graph=False):
    _prefill(engine, tokens, (start,))
    for pos in range(start, start + DECODE_ROWS + 1):
        yield _row(engine, engine.step(tokens[pos], use_graph=graph), pos + 1)


def _verify_batch(engine, tokens, start, end, *, return_logits):
    batch = engine.verify_batch_logits(tokens[start:end], return_logits=return_logits,
                                       return_top1_val=False, allow_fallback=False)
    if batch["used_fallback"] or engine.position() != end or len(batch["argmax"]) != end - start:
        raise Qwen4Error(f"expected a native {end - start}-row verification ending at {end}")
    if not return_logits and (batch["logits"] is not None or batch["top1_val"] is not None):
        raise Qwen4Error("argmax-only verification returned host-scored outputs")
    return [int(prediction) for prediction in batch["argmax"]], batch["logits"]


def _verify(engine, tokens, start, *, return_logits):
    _prefill(engine, tokens, (start,))
    predictions = []
    rows = []
    for pos in range(start, start + DECODE_ROWS, VERIFY_WIDTH):
        end = pos + VERIFY_WIDTH
        ids, logits = _verify_batch(engine, tokens, pos, end, return_logits=return_logits)
        predictions.extend(ids)
        if return_logits:
            for i, (prediction, logit_row) in enumerate(zip(ids, logits, strict=True), pos + 1):
                rows.append(Row(i, prediction, logit_row))
    pos = start + DECODE_ROWS
    continuation = _row(engine, engine.step(tokens[pos], use_graph=False), pos + 1)
    return predictions, rows, continuation


def _verify_partial_commits(engine, tokens, start):
    for end in range(start + 1, start + VERIFY_WIDTH):
        _prefill(engine, tokens, (start,))
        predictions, _ = _verify_batch(engine, tokens, start, end, return_logits=False)
        yield predictions, _row(engine, engine.step(tokens[end], use_graph=False), end + 1)


def _compare_argmax(reference, predictions, continuation, top_k, limits):
    rows = [
        {"position": ref.position, "reference_prediction": ref.prediction,
         "candidate_prediction": got, "passed": ref.prediction == got}
        for ref, got in zip(reference[:-1], predictions, strict=True)
    ]
    followup = _compare_row(reference[-1], continuation, top_k, limits)
    passed = followup["passed"] and all(row["passed"] for row in rows)
    return {"rows": rows, "continuation": followup, "status": "passed" if passed else "failed"}


def _prefill_rows(engine, tokens, ends):
    yield _row(engine, _prefill(engine, tokens, ends), PREFILL_END)
    yield _row(engine, engine.step(tokens[PREFILL_END], use_graph=False), PREFILL_END + 1)


@dataclass(frozen=True)
class DraftRound:
    frontier: int
    emitted: list[int]
    drafted: int
    accepted: int
    row: Row


def _draft(engine, tokens, start, wrap, rounds):
    frontier = _prefill(engine, tokens, (start,))
    pos = start
    observations = []
    for _ in range(rounds):
        emitted, drafted, accepted, stopped = engine.step_draft(frontier, max_draft=VERIFY_WIDTH - 1)
        if stopped or not 0 <= accepted <= drafted < VERIFY_WIDTH or len(emitted) != accepted + 1:
            raise Qwen4Error(f"invalid speculative result at position {pos}")
        pos += len(emitted)
        observations.append(DraftRound(frontier, emitted, drafted, accepted, _row(engine, emitted[-1], pos)))
        frontier = emitted[-1]
        if pos > wrap and 0 < accepted < drafted:
            break
    continuation = _row(engine, engine.step(frontier, use_graph=False), pos + 1)
    return observations, continuation


def _compare_draft(engine, tokens, start, wrap, candidate, top_k, limits):
    observations, continuation = candidate
    reference_frontier = _prefill(engine, tokens, (start,))
    frontier_match = reference_frontier == observations[0].frontier
    rounds = []
    pos = start
    for item in observations:
        # Feed the exact committed inputs even if the greedy predictions diverge.
        expected = [engine.step(token, use_graph=False) for token in [item.frontier, *item.emitted[:-1]]]
        pos += len(expected)
        row = _compare_row(_row(engine, expected[-1], pos), item.row, top_k, limits)
        rounds.append({
            "drafted": item.drafted,
            "accepted": item.accepted,
            "reference_emitted": expected,
            "candidate_emitted": item.emitted,
            "logits": row,
        })
    token = observations[-1].emitted[-1]
    followup = _compare_row(_row(engine, engine.step(token, use_graph=False), pos + 1), continuation, top_k, limits)
    partial_after_wrap = sum(
        item.row.position > wrap and 0 < item.accepted < item.drafted for item in observations
    )
    passed = frontier_match and followup["passed"] and all(
        item["reference_emitted"] == item["candidate_emitted"] and item["logits"]["passed"] for item in rounds
    )
    result = {
        "case": "draft", "prefix": start, "wrap": wrap, "frontier_agreement": frontier_match,
        "reference_frontier": reference_frontier, "candidate_frontier": observations[0].frontier,
        "partial_rounds_after_wrap": partial_after_wrap, "rounds": rounds, "continuation": followup,
        "status": "passed" if passed else "failed",
    }
    if not partial_after_wrap:
        result["coverage_gap"] = "no partially accepted round committed beyond the wrap position"
        if passed:
            result["status"] = "skipped"
    return result


def _compare_selfcheck(reference, candidate, limits):
    ref_tokens, ref_checksums = reference
    got_tokens, got_checksums = candidate
    ref = {row["layer"]: row for row in ref_checksums}
    got = {row["layer"]: row for row in got_checksums}
    if len(ref) != len(ref_checksums) or len(got) != len(got_checksums):
        raise Qwen4Error("native self-check returned duplicate layer checksums")

    def json_checksum(row):
        if row is None:
            return None

        def finite(value):
            return float(value) if np.isfinite(value) else str(value)

        return {"rms": finite(row["rms"]), "sum": finite(row["sum"]),
                "head4": [finite(value) for value in row["head4"]]}

    layers = []
    for layer in sorted(ref.keys() | got.keys()):
        left, right = ref.get(layer), got.get(layer)
        details = {"layer": layer, "reference": json_checksum(left), "candidate": json_checksum(right)}
        if left is None or right is None:
            layers.append({**details, "passed": False})
            continue
        values = [np.array([row["rms"], row["sum"], *row["head4"]], dtype=np.float32) for row in (left, right)]
        metrics = _numeric_diff(*values)
        # The logit bounds apply to logits only. Checksum magnitudes use different units.
        passed = Limits(exact=limits.exact).accepts(metrics)
        layers.append({**details, **metrics, "passed": passed})
    passed = ref_tokens == got_tokens and all(row["passed"] for row in layers)
    result = {
        "case": "selfcheck", "prefix": PREFILL_END, "layers": layers,
        "reference_prediction": ref_tokens[0], "candidate_prediction": got_tokens[0],
        "status": "passed" if passed else "failed",
    }
    if not layers and passed:
        result.update(status="skipped", reason="native self-check returned no layer checksums")
    return result


def _graph_unavailable(engine) -> str:
    build = dict(field.split("=", 1) for field in engine.lib.build_info().split(";") if "=" in field)
    if "cuda" not in build and build.get("backend") != "cuda":
        return "native library does not identify a CUDA backend"
    setting = os.environ.get("YSKN_Q4_CUDA_GRAPH", os.environ.get("YSKN_Q4_GRAPH"))
    if setting is not None:
        try:
            enabled = int(setting) != 0
        except ValueError:
            enabled = False
        if not enabled:
            return "CUDA graphs are disabled by the environment"
    if setting is None and build.get("sim", "").startswith("amd"):
        return "CUDA graphs are disabled by the selected backend mode"
    return ""


def qualify(
    candidate_factory: Callable[[], Qwen4Engine],
    tokens: Sequence[int],
    *,
    reference_factory: Callable[[], Qwen4Engine] | None = None,
    cases: Sequence[str] = CASES,
    top_k: int = 5,
    limits: Limits = Limits(),
    draft_rounds: int = 24,
) -> list[dict]:
    """Run each selected comparison. Engine factories are opened sequentially."""
    if not cases or set(cases).difference(CASES):
        raise ValueError("select at least one known case")
    if top_k < 1 or draft_rounds < 1:
        raise ValueError("top_k and draft_rounds must be positive")
    if any(type(token) is not int or token < 0 for token in tokens):
        raise ValueError("tokens must be nonnegative integer IDs")
    needed = max(PREFILL_END + 1 if "prefill" in cases else 0,
                 PREFILL_END if "selfcheck" in cases else 0,
                 WRAP_POSITIONS[-1] - 4 + DECODE_ROWS + 1 if {"verify", "graph"}.intersection(cases) else 0,
                 WRAP_POSITIONS[-1] - 4 if "draft" in cases else 0)
    if len(tokens) < needed:
        raise ValueError(f"selected cases require at least {needed} token IDs")
    capacity = max(needed, WRAP_POSITIONS[-1] - 4 + VERIFY_WIDTH * draft_rounds + 1 if "draft" in cases else 0)
    tokens = tokens[:needed]
    captured = []
    results = []

    def validate_engine(engine):
        if engine.kv_mode != KV_ROTG4:
            raise Qwen4Error("qualification requires active RotG4 KV storage")
        if engine.max_ctx < capacity:
            raise Qwen4Error(f"selected cases require context capacity of at least {capacity}")
        if top_k > engine.vocab_size or max(tokens) >= engine.vocab_size:
            raise ValueError(f"top_k or token ID exceeds vocabulary size {engine.vocab_size}")

    def skip(case, reason):
        results.append({"case": case, "status": "skipped", "reason": reason})

    with candidate_factory() as engine:
        validate_engine(engine)
        vocab_size = engine.vocab_size
        for case in dict.fromkeys(cases):
            if case == "verify" and not engine.supports_verify_batch_logits:
                skip(case, "yskn_q4_verify_batch_logits is unavailable")
            elif case == "verify" and engine.suppressed_count():
                skip(case, "token suppression prevents device argmax verification")
            elif case == "graph" and (reason := _graph_unavailable(engine)):
                skip(case, reason)
            elif case == "draft" and engine.draft_mode != DRAFT_DFLASH2:
                skip(case, "an active DFlash2 drafter is required")
            elif case in ("verify", "graph", "draft"):
                for wrap in WRAP_POSITIONS:
                    start = wrap - 4
                    if case == "draft":
                        rows = _draft(engine, tokens, start, wrap, draft_rounds)
                    elif case == "verify":
                        _, logits, continuation = _verify(engine, tokens, start, return_logits=True)
                        # The first run committed its input. Replay from the same prefix with neither host output.
                        predictions, _, argmax_continuation = _verify(engine, tokens, start, return_logits=False)
                        partial = list(_verify_partial_commits(engine, tokens, start))
                        rows = ([*logits, continuation], predictions, argmax_continuation, partial)
                    else:
                        rows = list(_decode(engine, tokens, start, graph=True))
                    captured.append((case, start, {"prefix": start, "wrap": wrap}, rows))
            elif case == "prefill":
                for ends in PREFILL_SPLITS:
                    rows = list(_prefill_rows(engine, tokens, ends))
                    captured.append((case, PREFILL_END, {"chunk_ends": ends}, rows))
            elif case == "selfcheck":
                rows = engine.selfcheck(tokens[:PREFILL_END], n_steps=1, max_chks=256)
                captured.append((case, PREFILL_END, {}, rows))

    if not captured:
        return results
    with (reference_factory or candidate_factory)() as engine:
        validate_engine(engine)
        if engine.vocab_size != vocab_size:
            raise ValueError("reference and candidate vocabulary sizes differ")
        for case, start, details, candidate in captured:
            if case == "selfcheck":
                reference = engine.selfcheck(tokens[:start], n_steps=1, max_chks=256)
                results.append(_compare_selfcheck(reference, candidate, limits))
                continue
            if case == "draft":
                results.append(_compare_draft(engine, tokens, start, details["wrap"], candidate, top_k, limits))
                continue
            reference = (_prefill_rows(engine, tokens, (start,)) if case == "prefill"
                         else _decode(engine, tokens, start))
            argmax_passed = True
            if case == "verify":
                reference = list(reference)
                candidate, predictions, continuation, partial = candidate
                details["argmax_only"] = _compare_argmax(reference, predictions, continuation, top_k, limits)
                details["partial_commits"] = [
                    {"committed": len(ids), **_compare_argmax(reference[:len(ids) + 1], ids, followup, top_k, limits)}
                    for ids, followup in partial
                ]
                argmax_passed = details["argmax_only"]["status"] == "passed" and all(
                    item["status"] == "passed" for item in details["partial_commits"]
                )
            rows = [_compare_row(ref, got, top_k, limits) for ref, got in zip(reference, candidate, strict=True)]
            results.append({"case": case, **details, "rows": rows,
                            "status": "passed" if argmax_passed and all(row["passed"] for row in rows) else "failed"})
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare Qwen4 inference paths on identical token IDs and write a JSON report.",
        epilog="Exit codes: 0 passed, 1 mismatch or nonfinite value, 2 usage or engine error, 3 incomplete coverage. "
               "Top-1 must agree. Top-k overlap and FP32 differences are reported. "
               "Verify compares materialized logits, device argmax, and partial commits of 1–7 tokens. "
               "Self-check compares layer checksums from a separate cold prefill.",
    )
    parser.add_argument("--weights", type=Path, required=True, help="Qwen4 weights container")
    parser.add_argument("--ple", type=Path, required=True, help="PLE sidecar")
    parser.add_argument("--tokens", type=Path, required=True, help="JSON array of token IDs (2081 or more for all cases)")
    parser.add_argument("--output", type=Path, required=True, help="file for the JSON report")
    parser.add_argument("--library", type=Path, required=True, help="candidate Qwen4 native library")
    parser.add_argument("--reference-library", type=Path, help="reference Qwen4 library (default: candidate library)")
    parser.add_argument("--draft", type=Path, help="DFlash2 weights, required for draft coverage")
    parser.add_argument("--case", action="append", choices=CASES, help="case to run, repeatable (default: all)")
    parser.add_argument("--device", type=int, default=0, help="device ordinal (default: 0)")
    parser.add_argument("--max-ctx", type=int, default=4096, help="allocated context (default: 4096)")
    parser.add_argument("--ple-mode", choices=PLE_MODE_BY_NAME, default="auto", help="PLE storage (default: auto)")
    parser.add_argument("--top-k", type=int, default=5, help="top-k set overlap size (default: 5)")
    parser.add_argument("--draft-rounds", type=int, default=24, help="maximum speculative rounds per wrap (default: 24)")
    parser.add_argument("--exact", action="store_true", help="require identical FP32 bits for logits and checksums")
    parser.add_argument("--max-abs", type=float, help="maximum allowed absolute logit difference")
    parser.add_argument("--max-rel", type=float,
                        help=f"maximum allowed relative logit difference (reference magnitude floor: {RELATIVE_FLOOR:g})")
    args = parser.parse_args(argv)

    def factory(library):
        return Qwen4Engine(args.weights, args.ple, dll=library.resolve(), max_ctx=args.max_ctx,
                           device=args.device, ple_mode=args.ple_mode, draft_path=args.draft,
                           use_graph=False)

    reference = args.reference_library or args.library
    try:
        if args.device < 0 or args.max_ctx < 1:
            raise ValueError("device must be nonnegative and max_ctx must be positive")
        for library in (args.library, reference):
            if not library.is_file():
                raise ValueError(f"Qwen4 library is not a file: {library}")
        inputs = (args.weights, args.ple, args.tokens, args.library, reference, args.draft)
        if any(path is not None and path.resolve() == args.output.resolve() for path in inputs):
            raise ValueError("output must be separate from input files")
        token_bytes = args.tokens.read_bytes()
        tokens = json.loads(token_bytes)
        if not isinstance(tokens, list):
            raise ValueError("token file must be a JSON array")
        results = qualify(lambda: factory(args.library), tokens, reference_factory=lambda: factory(reference),
                          cases=args.case or CASES, top_k=args.top_k, limits=Limits(args.exact, args.max_abs, args.max_rel),
                          draft_rounds=args.draft_rounds)
    except (OSError, ValueError, Qwen4Error) as exc:
        parser.error(str(exc))
    statuses = {result["status"] for result in results}
    status = "failed" if "failed" in statuses else "incomplete" if "skipped" in statuses else "passed"
    report = {
        "status": status,
        "reference_library": str(reference.resolve()), "candidate_library": str(args.library.resolve()),
        "weights": str(args.weights), "ple": str(args.ple), "draft": str(args.draft) if args.draft else None,
        "tokens_sha256": hashlib.sha256(token_bytes).hexdigest(),
        "device": args.device, "max_ctx": args.max_ctx, "ple_mode": args.ple_mode,
        "top_k": args.top_k, "relative_floor": RELATIVE_FLOOR, "draft_rounds": args.draft_rounds,
        "limits": {"exact": args.exact, "max_abs": args.max_abs, "max_rel": args.max_rel},
        "cases": results,
    }
    try:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except OSError as exc:
        parser.error(str(exc))
    for result in results:
        position = f" at prefix {result['prefix']}" if "prefix" in result else ""
        if "chunk_ends" in result:
            position = f" with chunk ends {', '.join(map(str, result['chunk_ends']))}"
        detail = result.get("reason", result.get("coverage_gap"))
        if "argmax_only" in result:
            materialized = "passed" if all(row["passed"] for row in result["rows"]) else "failed"
            short = "passed" if all(item["status"] == "passed" for item in result["partial_commits"]) else "failed"
            detail = (f"materialized logits {materialized}, device argmax {result['argmax_only']['status']}, "
                      f"partial commits {short}")
        print(f"{result['case']}{position} {result['status']}" + (f" ({detail})" if detail else ""))
    print(f"Qwen4 qualification {status}. JSON report written to {args.output}")
    return {"passed": 0, "failed": 1, "incomplete": 3}[status]


if __name__ == "__main__":
    raise SystemExit(main())
