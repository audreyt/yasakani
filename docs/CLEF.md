# Clef-2 text decisions

## Original Cloudflare checkpoint

Use `serve-clef` for the original BF16 text backbone and its matching joint
head. This is a decision-only Transformers backend. It needs no `.yskn`
conversion, Swift weights or native library. It loads local safetensors,
not Python code from the checkpoint.

```sh
python -m pip install './python[clef-full]'
hf download Cloudflare/clef-2 --local-dir clef-2
yasakani serve-clef --checkpoint clef-2 --port 8765
```

Allow about 107 GiB of disk space for the release. CPU mode maps the shards
and gathers n-gram rows on demand. On a machine with limited RAM, paging
through the experts can make requests slow. `--device cuda` places the text
layers on the GPU while keeping n-gram and output lookups on CPU.
The head computes in FP32. The model ID is `Cloudflare/clef-2`.
Use `POST /v1/systemone` with the example below. Generation and extraction
routes return 404 in this mode. Neither vision nor MTP is needed for text.

## Shared Swift or Qwen4 model

`serve --clef-adapter DIR` selects Cloudflare's Clef-2 decision head for
`POST /v1/systemone`. Chat continues to use the same Qwen4 weights and its
usual generation settings. Without this flag the existing scorer is unchanged.

Build the Qwen4 library from this checkout. Install the optional dependencies
and download only the two head files, not the full BF16 checkpoint:

```sh
python -m pip install './python[clef]'
hf download Cloudflare/clef-2 joint_head_config.json joint_head.safetensors --local-dir clef-head
yasakani serve --model-dir "$SWIFT_DIR" --dll "$QWEN4_LIB" --clef-adapter clef-head
```

## Request for either mode

Send a JSON body such as:

```json
{
  "state": "Paris is in France.",
  "questions": {
    "fact": {"type": "noul", "instructions": "Is Paris in France?"},
    "country": {"type": "choice", "instructions": "Which country contains Paris?",
                "criteria": {"fr": "France", "de": "Germany"}}
  }
}
```

One prefill supplies final states for all tokens and output embedding rows for
the options. The head runs in FP32 on CPU. Its on-disk weights are 208 MiB;
allow additional RAM for FP32 weights and activations. It generates no tokens.
Responses use YASAKANI's existing `noul`, `choice` and `score` conventions,
including concentration for confidence. In shared mode the decision clears the active
prefill state, so a subsequent chat may have to prefill again. Steering and
draft decoding are bypassed for the decision.

For shared mode use a Q8_32 or BF16 output matrix and no loop adapter. Both modes accept
text/JSON with `debias: "none"` (default). They reject media and records over
16,384 tokens or the engine context limit, whichever is smaller. In shared mode Clairic and
extract continue to use their original scoring paths.

Sharing the head with Swift is experimental. Swift and other converted backbones
can give different probabilities from the complete Cloudflare checkpoint.
Measure accuracy and calibration on your own records before using thresholds.
The encoder and head adapt [Cloudflare's Apache-2.0 reference](https://huggingface.co/Cloudflare/clef-2/blob/main/joint_schema_model.py).

## What was verified

`serve-clef` ran the text weights and head from `Cloudflare/clef-2` revision
`0fe0dd34811ce7402715d7f37ea48ae3147394df` on Linux arm64 (Python 3.12.15,
PyTorch 2.15.0+cpu, Transformers 5.27.1, safetensors 0.8.0, four CPU threads).
The Paris example and its Berlin counterpart each used 209 input tokens
and zero output tokens. In the second record the state was "Berlin is in
Germany." and both questions replaced Paris with Berlin.

| Record | P(city is in France) | Top country | HTTP time |
| --- | ---: | --- | ---: |
| Paris | 0.99688 | France (0.99900) | 44.63 s |
| Berlin | 0.00107 | Germany (0.99814) | 45.50 s |

The full-checkpoint CUDA option was not tested.

With the released head (SHA-256 `c84e7552d1946746ccaa8ecffcaf481225f2708618fc4412b521d13319059b55`)
and identical synthetic FP32 states and lexical rows, a mixed 286-token
record matched the reference question and option spans. The largest absolute
logit difference was `1.2e-7`. This comparison isolates the head.

On an RTX 5090 with the Swift Q8 output matrix, 40 host expert layers and
2,048 tokens of context, the example above selected France (0.595) and
reported 0.599 for the proposition. Replacing Paris with Berlin and the
state with "Berlin is in Germany." selected Germany (0.519), but still
gave 0.556 to the false proposition "Is Berlin in France?". Chat then
remained available on the same server. These are smoke tests, not a
calibration benchmark.
