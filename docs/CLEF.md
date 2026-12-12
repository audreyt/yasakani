# Joint decisions on a resident Qwen4 model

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
including concentration for confidence. The decision clears the active
prefill state, so a subsequent chat may have to prefill again. Steering and
draft decoding are bypassed for the decision.

Use a Q8_32 or BF16 output matrix and no loop adapter. This path accepts
text/JSON with `debias: "none"` (default). It rejects media and records over
16,384 tokens or the engine context limit, whichever is smaller. Clairic and
extract continue to use their original scoring paths.

This is an experimental head transplant. Swift and other converted backbones
can give different probabilities from the complete Cloudflare checkpoint.
Measure accuracy and calibration on your own records before using thresholds.
The encoder and head adapt [Cloudflare's Apache-2.0 reference](https://huggingface.co/Cloudflare/clef-2/blob/main/joint_schema_model.py).

## What was verified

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
