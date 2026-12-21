# Mistral 5 Nano vision (`yskn_nano --vision`)

`yskn_nano` can expose the pack's native Mistral 5 image encoder from Basalt v0.9.0 (`LoadRequest::vision`, `ModelSession::encode_image`, `ModelSession::prefill_embeddings`). Vision is opt-in and off by default: text-only sessions stage zero vision weights and keep the exact existing text prefill/decode path.

## Single-turn CLI

Pass `--vision` and up to four `--image FILE` PNG/JPEG files with `--prompt`:

```sh
build-nano/bin/yskn_nano --model "$PACK" --vision \
  --image photo.png \
  --prompt 'Read the text and describe the main shape in this image.'
```

Each `--image` inserts one `[IMG]` special token inside `<s>[INST]...[\/INST]` while keeping user prompt text inside plain spans so literal `[IMG]` text is never treated as a placeholder.

## Pipe protocol (`--serve --vision`)

Start the worker with `--serve --vision`. Startup prints `INFO ... vision=1 ...` and keeps the unchanged `READY <context> stop` line.

Each multimodal `GEN` command sends one `img=<offset>:<hex>` word per picture before the comma-separated unexpanded token IDs (matching `tools/nano/serve.py --vision` from PR #140):

```text
GEN <max_tokens> [temperature=...] [top_p=...] [top_k=...] [seed=...] img=<offset>:<hex> [...] <id0>,<id1>,...
```

Rules enforced before touching KV or lending GPU VRAM:
- `--vision` must be enabled at startup; otherwise any `img=` key returns `ERR`.
- At most 4 images per request and at most 8 MiB combined compressed bytes.
- Only PNG and JPEG containers are accepted; header dimensions (`IHDR` / `SOF`) must be positive and within 64 megapixels (`basalt::vision::kMaxImagePixels`).
- Offsets must be strictly increasing indices in `[0, prompt.size() - 1)`, selecting `[IMG]` special tokens. The prompt must end with text, and every `[IMG]` special token in the prompt must have a matching `img=` payload.
- After native encoding, the expanded prompt length (`prompt.size() + sum(n_rows - 1)`) plus `max_tokens` must fit `--max-context`. `DONE` reports the expanded prompt token count.
- Validation, expanded-context overflow, and recoverable image-decode errors return `ERR <reason>` without terminating the worker.

## Host tests (no GPU required)

```sh
cmake --build build-nano --target test_nano_window test_nano_vision -j
build-nano/src/mistral5/test_nano_window
build-nano/src/mistral5/test_nano_vision
```
