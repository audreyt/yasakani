<!-- SPDX-License-Identifier: Apache-2.0 -->
# Mistral 5 Nano: optional local HTTP adapter

This is a single-user, single-stream adapter for `yskn_nano`, separate from
`yasakani serve`. It only binds IPv4 loopback. It does not run Basalt's engine,
server, vision sidecar or templates supplied by a client.

## Start

Use the trusted Nano pack, build layout and Basalt **v0.9.0** checkout from
[MISTRAL5_NANO.md](MISTRAL5_NANO.md). Stock **v0.7.8** works for text,
including SSE. The adapter only needs `--serve`, the ordinary sampling keys
and token IDs; no native HTTP listener, KV controls or cancellation channel.
The HTTP adapter needs POSIX Python
3.10+ with `regex` and `jinja2` in its environment. Use a private, trusted Python
environment and checkout; never run a tree, executable or pack supplied by
an HTTP client. Keep `PYTHONPATH` free of untrusted directories.

```sh
python3 -B tools/nano/serve.py \
  --engine "$PWD/build-nano/bin/yskn_nano" --model "$PACK" \
  --basalt "$CORE" --port 0 --max-context 32768
```

`--basalt` names the source root, not its `serve/` directory. The adapter checks
the imported Python source set against commit `e013a79b3a598630784c716f058a0db1185e9f2e`
(unmodified LF checkout). This catches version drift; it is not a sandbox.
It reads the tokenizer sections in memory and uses the v15 renderer, span
boundaries and incremental output parser. Inference runs only in the `--engine`
child, with `--kv int8`. No download, model discovery or engine fallback.

Leave these independent extensions off unless your engine implements them:

| Adapter option | Required worker extension |
| --- | --- |
| `--cache-mib N` (1–65536) | KV checkpoint: `--cache-mib` and `cache=` |
| `--cancel` | Request cancellation: `--cancel-fd` and `rid=`; adaptive drafting is not required |
| `--vision` | Separate native inline-image work (`9dc04ee`): `--vision`, `img=` and a pack encoder; neither KV nor cancellation adds vision |

Unsupported startup flags fail before binding. Omit them rather than retrying
an ambiguous request. Without the corresponding option, image parts or cache
keys return 400, not a silently altered prompt. No HTTP field enables extensions.

`--port 0` asks the OS for a free port. Use the printed `Listening on` address
as `BASE` after the worker is ready. The default context is 32,768 (allowed:
1,024–1,048,576; the model and available memory may impose lower limits).
Stop the adapter with SIGINT or SIGTERM. Do not put it behind a proxy, forward
the port, or use it on an untrusted shared host. **No authentication or TLS**:
any local process with access to the listener can use the GPU.

## Requests

```sh
curl --noproxy '*' "$BASE/health"
curl --noproxy '*' "$BASE/v1/models"
curl --noproxy '*' "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"Mistral-5-Nano","messages":[{"role":"user","content":"What is 37 times 19?"}],"max_tokens":512}'
curl --noproxy '*' -N "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}],"stream":true,"stream_options":{"include_usage":true}}'
```

* `GET /health` and `GET /v1/models` are read-only. `POST /v1/chat/completions`
  accepts a subset of OpenAI Chat Completions. Omit `model` or use `Mistral-5-Nano`.
  Include a user message. Roles: `system`, `user`, `assistant`, `tool`. Content
  can be a string or an array of `{"type":"text","text":"..."}` and supported
  pictures. Reasoning is separate in `reasoning_content`. `reasoning_effort`:
  `low`, `high` (default), `max`.
* Set either `max_tokens` or `max_completion_tokens` (positive, default 512).
  The tokenized prompt plus that reservation must fit; no truncation. Sampling:
  `temperature` 0 (greedy) or 0.000001–2, `top_p` 0.000001–1 (default 1),
  `top_k` 1–64 (default 20), unsigned 64-bit `seed` (default 1).
* Optional `tools`: e.g. `[{"type":"function","function":{"name":"clock","parameters":{"type":"object"}}}]`.
  `tool_choice` is `auto` or `none`. Only offered names become `tool_calls`.
  Calls are returned whole, including in SSE deltas; arguments are JSON strings.
  Replay the assistant message, then `tool` messages in call order. No forced
  calls, schema enforcement or tool execution. Treat all model output as untrusted.
* `stream:true` sends SSE `data:` chunks and `[DONE]`. Set
  `stream_options.include_usage:true` for a final usage chunk. Counts come from
  native `DONE`, including expanded image rows and any generated EOS (not printed).
  After headers are sent, errors are SSE error objects followed by `[DONE]`.
* Only `--vision` permits `image_url` parts in `user` or `tool` messages, e.g.
  `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}`.
  JPEG uses `data:image/jpeg;base64,`. No paths, URLs to fetch or other formats.
  Up to four images and 8 MiB combined **after Base64 decoding**, still compressed.
  HTTP checks the container markers; native code decodes the bytes and must
  enforce its pixel limits and the expanded prompt budget. Each `img=` offset
  selects a special `[IMG]` ID in the unexpanded prompt, not literal user text.
* Cache is off by default. For text, start with `--cache-mib N` (positive)
  **and** supply `prompt_cache_key` (alias `cache_key`, only one) matching
  `[A-Za-z0-9._-]{1,64}`. No key means no cache. Requests containing images
  omit the key on the wire. Keys are not secrets or user isolation. There is
  no HTTP control of the memory limit, model, executable, cache policy or listener.

## Boundaries and recovery

There is no `--host` option. Use HTTP/1.0 or 1.1 with exactly one `Host`
(`127.0.0.1:PORT` or `localhost:PORT`); IPv6 `[::1]` is not this IPv4 listener.
An `Origin`, if present, must be `http://` plus that same authority.
`Sec-Fetch-Site` must be absent, `same-origin` or `none`. No CORS. Use
`application/json`, UTF-8 and one decimal `Content-Length` on POST. No duplicate
headers, compression, `Expect`, chunked requests, pipelining or keep-alive.
The server closes each connection after one response; keep both directions
open until the response finishes. Limits: eight connections, 32 KiB head,
100 header fields, 15 seconds to receive the request, 1 MiB body (12 MiB with
vision), 1,024 messages, 256 content parts per message, 1 MiB
rendered prompt and 4 MiB of generated token bytes. Numeric runs in the prompt
and JSON integer literals are limited to 1,024 characters.

Concurrent chat returns 503 instead of queuing. Request errors return 4xx;
native error text is not forwarded. On disconnect, stock workers keep running:
the adapter discards output through `ERR` or `DONE` under the original deadline
before admitting another turn. With `--cancel` it also sends the decimal request
ID without a newline on an inherited Unix datagram socket, even during prefill,
and allows 5 seconds to drain. A failed drain, protocol error, EOF or generation
timeout (600 seconds) retires the worker. Restart the adapter after a worker
failure; it never retries an ambiguous request. Startup also has a 600-second
deadline. The adapter does not log prompts, answers or request headers.

From the repository root, run the local tests without Basalt, a pack or GPU:

```sh
python3 -B -m unittest discover -s tools/nano -p 'test*.py' -v
```
