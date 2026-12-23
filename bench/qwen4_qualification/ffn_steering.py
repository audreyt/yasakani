"""Check CUDA LNORD FFN steering against the same execution with no steering."""

import argparse
import json
import struct
import tempfile
from pathlib import Path

import numpy as np

from yasakani.qwen4_native import Qwen4Engine


def write_gate(path):
    # One live layer. A cosine cannot exceed 2. Shift tau to -2 for the positive control.
    direction = np.zeros((40, 2048), dtype="<f4")
    direction[3, 0] = 1
    header = {"__metadata__": dict(format="steer_v2", hidden_size="2048", num_layers="40",
                                   preserve_norm="0", site="subblock")}
    data = bytearray()
    for key, value in (("ffn_gate", direction), ("ffn_add", direction),
                       ("ffn_tau", np.full(40, 2, dtype="<f4"))):
        header[key] = dict(dtype="F32", shape=list(value.shape),
                           data_offsets=[len(data), len(data) + value.nbytes])
        data.extend(value.tobytes())
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + data)


def run(engine, tokens, n, graph, width):
    engine.reset()
    engine.steer_reset_stats()
    engine.prefill(tokens[:n])
    rows = [engine.get_logits().copy()]
    if width:
        result = engine.verify_batch_logits(tokens[n:n + width], allow_fallback=False)
        rows.extend(result["logits"])
    else:
        for token in tokens[n:n + 8]:
            engine.step(token, use_graph=graph)
            rows.append(engine.get_logits().copy())
    logits = np.stack(rows)
    if not np.isfinite(logits).all():
        raise ValueError("nonfinite logits")
    return logits, engine.steer_stats()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("weights")
    parser.add_argument("ple")
    args = parser.parse_args()
    tokens = json.loads(Path(__file__).with_name("tokens.json").read_bytes())
    cases = [(n, graph, 0) for graph in (False, True) for n in (60, 252, 508, 2044)]
    cases += [(16, False, width) for width in range(1, 9)]
    failed = False
    with tempfile.TemporaryDirectory() as tmp, Qwen4Engine(
        args.weights, args.ple, dll=args.library.resolve(), ple_mode="mmap", max_ctx=4096,
    ) as engine:
        path = Path(tmp) / "gate.safetensors"
        write_gate(path)
        closed = str(path)
        active = closed + ":tau_shift=-4"
        reference = {}
        for mode, specs in (("base", ()), ("closed", (closed,)), ("active", (active,)),
                            ("stack", (closed, active)), ("clear", ())):
            engine.clear_steer()
            for spec in specs:
                engine.add_steer(spec)
            for case in cases:
                if mode in ("active", "stack", "clear") and case not in ((60, True, 0), (16, False, 8)):
                    continue
                logits, (fired, total) = run(engine, tokens, *case)
                if mode == "base":
                    reference[case] = logits
                    continue
                changed = np.any(reference[case] != logits, axis=1)
                edits = mode in ("active", "stack")
                ok = bool(changed.any()) == edits
                if mode == "active":
                    reference["active", case] = logits
                if mode == "stack":
                    ok &= np.array_equal(reference["active", case], logits)
                # Verification pads every requested width to eight physical rows.
                count = case[0] + 8
                ok &= (fired, total) == (count if edits else 0, count * len(specs))
                print(mode, "prefix/graph/verify", case, "fired/total", fired, total,
                      "changed rows", int(changed.sum()), "PASS" if ok else "FAIL", flush=True)
                failed |= not ok
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
