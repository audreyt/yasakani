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
- Validation, expanded-context overflow, and recoverable image-decode errors return a sanitized single-line `ERR <reason>` without terminating the worker.

## Host tests (no GPU required)

```sh
cmake --build build-nano --target test_nano_window test_nano_vision -j
build-nano/src/mistral5/test_nano_window
build-nano/src/mistral5/test_nano_vision
```

## Verified on Blackwell (2026-12-21)

Linux x86-64, Core Ultra 9 285K, 125 GiB RAM, one RTX 5090 (driver 620.73.04), CUDA 13.5.37, GCC 15.3.0, Basalt v0.9.0 `e013a79b`, pack `Mistral-5-Nano-Preview-MXFP4.basalt` (`1,048,576` context, INT8 KV).

- **Build & host checks:** `yskn_nano`, `test_nano_window`, and `test_nano_vision` built cleanly for `sm_120` with zero warnings in `src/mistral5/`. Both host tests passed in Release and standalone `-std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror -fsanitize=address,undefined` builds. `--gpu-plan` identified `mistral5` / `Mistral-5-Nano` / `MXFP4`, and `--tokenize --vision --image ... --prompt 'Literal [IMG] check'` kept literal `[IMG]` text in plain spans (`1,3,10,52737,1638,58314,1093,4351,4`).
- **Memory (`--serve --vision`, `1,048,576` context, INT8 KV):** Startup staged `3.11 GiB` of vision weights in page-locked host RAM (KV pool `6,749 MiB`, VRAM expert tier `17.24 GiB`, 191 of 512 experts per layer). Idle GPU memory before vision was `24,920 MiB` used / `7,218 MiB` free (`yskn_nano` `23,312 MiB`); peak during PNG/JPEG vision turns (29 samples at 50 ms) was `25,310 MiB` used / `6,828 MiB` min free (`yskn_nano` peak `23,702 MiB`, `+390 MiB` transient encode workspace); idle immediately after returned to `24,920 MiB` used / `7,218 MiB` free (`yskn_nano` `23,312 MiB`, `0 MiB` leaked).
- **Multimodal turns:** Synthetic PNG (`336×224`, red circle + `7W7EG`) succeeded non-streaming (`139` prompt / `53` completion tokens, `1.1275 s`) and SSE streaming (`132` prompt / `60` completion tokens, `0.5507 s`, TTFT `0.3350 s`, `273.587 tok/s`). Synthetic JPEG (`392×280`, blue square + `A3BL8`) succeeded non-streaming (`185` prompt / `55` completion tokens, `0.7787 s`) and SSE streaming (`178` prompt / `56` completion tokens, `0.5388 s`, TTFT `0.3459 s`, `297.594 tok/s`). A two-turn image-to-tool exchange (`133`/`89` tokens then `383`/`46` tokens) emitted `record_badge({"shape": "circle", "color": "red", "code": "7W7EG"})`.
- **Text isolation & error recovery:** A text-only turn (`37 × 19`) immediately after vision returned `703` (`30` prompt / `62` completion tokens, `0.4402 s`). Malformed PNG, 20,000×20,000 (400 MP) header, and a valid-header PNG with a corrupt zlib `IDAT` stream (triggering live C++ `stb_image` `ERR`) all returned HTTP 400 while the worker stayed alive and answered a follow-up text turn (`144 / 12` → `12`, `0.1981 s`).
- **Text decode throughput:** On the fixed greedy text benchmark (`temperature=0`, `reasoning_effort=low`, 1 warmup + 3 runs), median decode speed was `257.815 tok/s` (`252.459` / `257.815` / `259.366 tok/s`, vs `190.913 tok/s` pre-vision baseline; no regression).
