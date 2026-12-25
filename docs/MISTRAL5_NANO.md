# Mistral 5 Nano: single-stream CUDA experiment

`yskn_nano` is an optional YASAKANI executable, not a new model in the Python server. It runs text on one
Blackwell GPU. The numerical backend is the [Basalt 0.9.0](https://github.com/jesdga95/basalt/tree/v0.9.0)
model library, including the pack loader, Tekken tokenizer, CUDA kernels, CPU expert pool, placement and MTP.
It is linked at build time. The binary does not launch `basalt`, use its server or call another model.

YASAKANI owns the request loop, candidate selection, verification, advancement and output. The model can verify
16 rows together but its neural drafter proposes at most three tokens. YASAKANI uses the existing Qwen4
`PromptNgramLookup` on the current request to continue an exact suffix. In periodic records, the next stable
columns are often predictable even if an intervening value changed. The scheduler tests local alignment over
the last few records and ends its guess before a repeatedly changing field. Neither lookup has access to earlier
requests. For ordinary text the driver asks MTP for candidates and checks their joint confidence.

The target draws **every** token, including on lookup. Only the matched prefix and the first correction or bonus
are emitted. EOS cuts the prefix short. The next position tells the backend how much recurrent state to commit.
Sampling advances by the number emitted, never by the proposed length.

## Build and run

From the YASAKANI root, on Linux with CMake, Ninja and a CUDA toolkit suitable for Basalt 0.9.0:

```sh
git clone --branch v0.9.0 --depth 1 https://github.com/jesdga95/basalt ../basalt-090
CORE=$(cd ../basalt-090 && pwd)
test "$(git -C "$CORE" rev-parse HEAD)" = e013a79b3a598630784c716f058a0db1185e9f2e
export CC=gcc-15 CXX=g++-15 CUDAHOSTCXX=g++-15 CUDACXX=$(command -v nvcc)
cmake -S . -B build-nano -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DYSKN_MISTRAL5_CORE="$CORE"
cmake --build build-nano --target yskn_nano test_nano_window -j 10
build-nano/src/mistral5/test_nano_window
```

Keep `bin/`, `data/`, `LICENSE.basalt` and `NOTICES.basalt` together under the build or installation root.
The [MXFP4 weights](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) are separate, subject to the
[Mistral release terms](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md).
Use trusted packs. This one needs about 55 GiB of disk and enough host RAM to keep its experts resident.

```sh
hf download jesdga/Mistral-5-Nano-Basalt Mistral-5-Nano-Preview-MXFP4.basalt \
  --revision dfade8767dcf25d6c7114fe32c19e442d7b7beac --local-dir models
PACK="$PWD/models/Mistral-5-Nano-Preview-MXFP4.basalt"
echo "a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200  $PACK" | sha256sum -c -
build-nano/bin/yskn_nano --model "$PACK" --prompt 'What is 37 times 19? Reply with the decimal answer only.'
```

The single-turn CLI uses `<s>[INST]...[/INST]`, greedy decoding and a 512-token default limit. `--tokenize`
prints its IDs without starting the model. `--serve` is a local standard-input protocol, not an HTTP listener.
Wait for `READY`, then send `GEN 32 temperature=0 top_p=0.95 top_k=20 seed=1 1,3,14603,1460,1032,2984,9314,1032,2130,1063,4`
followed by a newline. Read `T` lines through `DONE` or `ERR`. Send `QUIT` to exit. Nonzero temperatures require
a seed and `top_k` from 1 to 64. See [vision input](MISTRAL5_VISION.md) for opt-in `--vision`, `--image`
and `img=<offset>:<hex>` multimodal requests. No tool or multi-slot interface is implemented here.

## Read only what is new

`--serve --prefix-cache MIB` keeps what it has read. It is off by default. A `GEN` whose prompt begins like an earlier
one goes on from the last saved state inside the common beginning, so an edited or compacted conversation reuses the
part before the change. There is no key to send. `MIB` bounds the RAM for conversations that wait while another
uses the card. The saved states of the one on the card (about 30 MiB each, at most six) come on top.

- Tokens are compared one by one, pictures byte by byte. No hash decides a hit.
- States are saved on Basalt's 16,384-token prompt grid, so a resumed read has the same chunks as a full one. Up to
  one chunk before the new text is read again.
- A conversation that does not fit the budget is not kept, and is read from the start.
- Any client of the process can find out by timing whether a beginning was read before. Do not share it between
  untrusted clients.

`prompt N, K kept` on standard error tells how many positions were reused. `test_nano_prefix` needs no GPU: it compares
resumed and full reads over random conversations in turn, with edits, cuts and pictures.

Measured 2026-12-25 on the machine below, 1,048,576 context, INT8 KV, one run each. The second prompt adds about 500
tokens to the first. Seconds are prefill:

| Prompt tokens | Full read | Resumed | Kept |
|---:|---:|---:|---:|
| 120,525 | 9.13 | 0.85 | 114,688 |
| 205,525 | 18.46 | 1.23 | 196,608 |
| 380,525 | 47.20 | 0.99 | 376,832 |

For 22 prompts the recurrent state and the KV cells after the prompt were compared with those of a full read. 18 were
bit-identical. The other four ended in at most 320 rows or held a picture. Such rows run in windows, where a CPU expert
and a GPU expert can round differently; full reads of the same four in another order differed from each other as well.
With 2,048 MiB the process grew by about 2.5 GiB over these prompts.

## Compare

Compile the unmodified reference separately. Start a fresh process for each engine and run.
The official benchmark uses the generated count and decode time each engine reports. For a separate
cross-check, count the returned token IDs and time the stream from the first token to the end.

```sh
cmake -S "$CORE" -B build-reference -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS=mistral5 -DBUILD_TESTING=ON
cmake --build build-reference --target basalt-bench mistral5_kernels_parity -j 10
build-reference/mistral5_kernels_parity
measure() {
  "$CORE/bin/basalt-bench" --model "$PACK" --engine "$2" -t conv,struct,prose \
    --seed 1 -o json --logs "$1" -- --gpu 0 --kv int8 --max-context 59375 > "$1.json"
}
A="$CORE/bin/basalt"
B="$PWD/build-nano/bin/yskn_nano"
measure a1 "$A" && measure b1 "$B" && measure b2 "$B" && measure a2 "$A" &&
  measure a3 "$A" && measure b3 "$B"
```

Use fresh log paths. For each JSON, sum `results[].tokens` and divide by the sum of `results[].decode_ms` in
seconds. This is generated-token throughput, including reasoning, not prefill, startup or time to first token.
The reporter stamps **its own** version and commit even for another engine. Read `engine_info.engine` to
distinguish the two. The reference runs one continuous slot; the candidate runs a single stream and includes
its first draw in decode time. This is a comparison of single-request engines, not of multi-user throughput.

For an exact numerical check use `--diag-tier-frozen` on **both** with equal expert counts and profiles.
Do not use that diagnostic for the default speed comparison. The [precision notes](https://github.com/jesdga95/basalt/blob/v0.9.0/docs/precision/mistral5.md)
explain why: a CPU expert and a GPU expert can round differently. The default placement adapts to the route
history. A seed fixes sampling counters, not which device computes each expert.

## Measured 2026-12-19

Linux x86-64, Core Ultra 9 285K, 125 GiB RAM, one RTX 5090 (575 W limit, driver 620.73.04), CUDA 13.5.37,
GCC 15.3.0. Six fresh processes in the order shown above, no other model on the GPU. Both engines used the
same pack, 59,375 context, INT8 KV, the shipped expert profile and draft vocabulary, 15 active CPU workers
and no disk spill. Auto placement chose 7,395 slots except B2 (7,366 with 40 MiB less free). No runs discarded.

| Run | Conversation tok/s | Structured tok/s | Prose tok/s | Tokens per fixture | Total decode ms | Weighted tok/s |
|---|---:|---:|---:|---|---:|---:|
| A1 | 256.51 | 461.95 | 245.75 | 1200 / 7447 / 1200 | 25682.00 | 383.42 |
| B1 | 254.51 | 592.76 | 255.89 | 1200 / 7450 / 1200 | 21972.87 | 448.28 |
| B2 | 254.32 | 589.66 | 249.26 | 1200 / 7450 / 1154 | 21982.43 | 445.99 |
| A2 | 268.32 | 442.46 | 250.39 | 1200 / 7450 / 1200 | 26102.40 | 377.36 |
| A3 | 261.41 | 465.91 | 258.58 | 1200 / 7450 / 1200 | 25221.30 | 390.54 |
| B3 | 253.73 | 592.70 | 256.08 | 1200 / 7450 / 1200 | 21984.95 | 448.03 |

The median of the three weighted rates was 383.42 for stock and 448.03 for YASAKANI (+16.85%).
The per-fixture medians changed by −2.7% for conversation, +28.3% for structured output and +2.2% for prose.
The structured fixture dominates the weighted result. No general chat speedup is established. Even A3 and
B3, with identical counts and cache capacity, differed by 14.72% in aggregate. No prefill gain is claimed.

The first dynamic output comparison differed on five of six requests. So did two stock runs against each other.
With identical fixed placement (7,395 slots, zero promotions), a separate stream reader compared all generated
IDs including EOS. All 11,347 matched: conversation 1,200, structured 7,447, prose 1,111, a multiplication
question 143, an independent repeated-record task 1,443 and a three-token limit 3. Those timings are not in
the table. This is a differential check, not a general accuracy evaluation.

The upstream `mistral5_kernels_parity` and YASAKANI host window and hybrid-state tests passed. The new host
window test also passed with ASan and UBSan. CPU CI (`--full --require-v2-abi`) passed 1,612 tests with
325 skipped. Separately, `test_q4_lnord_differential` on the unmodified base `f599f2b` reported five
M=1 versus M=8 router and shared-path differences on this GPU. No Qwen4 code or tolerance is changed here.
