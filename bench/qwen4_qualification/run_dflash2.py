import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

from yasakani.qwen4_native import DRAFT_DFLASH2, Qwen4Engine, Qwen4NativeLib
from yasakani.qwen4_qualify import qualify


parser = argparse.ArgumentParser()
parser.add_argument("label")
parser.add_argument("library", type=Path)
parser.add_argument("fixture", type=Path)
parser.add_argument("tokens", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--draft", type=Path)
parser.add_argument("--graph", action="store_true")
parser.add_argument("--qualify", action="store_true")
args = parser.parse_args()
fixture = json.loads(args.fixture.read_text())
token_bytes = args.tokens.read_bytes()
tokens = json.loads(token_bytes)


def engine():
    return Qwen4Engine(fixture["weights"], fixture["ple"], dll=args.library.resolve(),
                      draft_path=args.draft, ple_mode="mmap", max_ctx=4096, use_graph=args.graph)


result = {
    "label": args.label,
    "library_sha256": hashlib.sha256(args.library.read_bytes()).hexdigest(),
    "tokens_sha256": hashlib.sha256(token_bytes).hexdigest(),
    "draft_sha256": fixture.get("draft_sha256") if args.draft else None,
    "weights_sha256": fixture.get("weights_sha256"),
    "ple_sha256": fixture.get("ple_sha256"),
    "build_info": Qwen4NativeLib(args.library.resolve()).build_info(),
    "graph_requested": args.graph,
    "config": {key: os.environ.get(key) for key in
               ("YSKN_Q4_CUDA_GRAPH", "Q4_NO_PDL", "Q4_PDL_MASK", "YSKN_Q4_HYBRID_LOOKUP")},
}
if args.qualify:
    cases = ("draft",) if args.draft else ("verify", "prefill", "graph", "selfcheck")
    result["cases"] = qualify(engine, tokens, cases=cases)
else:
    result["observations"] = []
    with engine() as model:
        result["vocab_size"] = model.vocab_size
        if args.draft and model.draft_mode != DRAFT_DFLASH2:
            raise RuntimeError("DFlash2 did not activate")
        for prefix in (508, 2044):
            samples = []
            for repetition in range(4):
                model.reset()
                frontier = model.prefill(tokens[:prefix])
                emitted, accepted, drafted, partial = [], 0, 0, 0
                start = time.perf_counter()
                if args.draft:
                    for _ in range(24):
                        out, offered, taken, stopped = model.step_draft(frontier, max_draft=7)
                        if stopped or not 0 <= taken <= offered <= 7 or len(out) != taken + 1:
                            raise RuntimeError("invalid speculative round")
                        frontier = out[-1]
                        emitted.extend(out)
                        drafted += offered
                        accepted += taken
                        partial += 0 < taken < offered
                else:
                    for pos in range(prefix, prefix + 32, 8):
                        batch = model.verify_batch_logits(tokens[pos:pos + 8], return_logits=False,
                                                          return_top1_val=False, allow_fallback=False)
                        if batch["used_fallback"]:
                            raise RuntimeError("verification unexpectedly fell back")
                        emitted.extend(map(int, batch["argmax"]))
                elapsed = time.perf_counter() - start
                if model.position() != prefix + len(emitted):
                    raise RuntimeError("native commit length differs from emitted length")
                if repetition:
                    samples.append({
                        "seconds": elapsed, "generated": len(emitted), "accepted_drafts": accepted,
                        "drafted": drafted, "partial_rounds": partial,
                        "emitted_sha256": hashlib.sha256(json.dumps(emitted).encode()).hexdigest(),
                    })
            result["observations"].append({
                "prefix": prefix, "samples": samples,
                "median_tokens_per_s": statistics.median(s["generated"] / s["seconds"] for s in samples),
                "median_accepted_drafts_per_s": statistics.median(s["accepted_drafts"] / s["seconds"] for s in samples),
            })
args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
