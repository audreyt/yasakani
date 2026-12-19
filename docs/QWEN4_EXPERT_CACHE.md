# Qwen4 LNORD: admission under cache pressure

The question is when a miss is worth a VRAM slot, not which experts the router selects. The existing LRU admits every
miss. A one-time scan can therefore evict every expert needed on the next step.

This experiment uses the repeat-miss idea from [Basalt v0.9.0](https://github.com/jesdga95/basalt/blob/v0.9.0/include/basalt/core/tier_policy.hpp).
It is an independent implementation for YASAKANI's device-side resolver. It does not use Basalt's pack, CPU expert
workers or stream scheduler. It does not implement Mistral 5 Nano.

## Use

Build `yskn_qwen4` from this tree. On a machine where `--host-expert-layers` and `--expert-cache` already make sense,
compare the same requests and slot count with `YSKN_Q4_EXPERT_CACHE_WINDOW=0` and `YSKN_Q4_EXPERT_CACHE_WINDOW=8`.
Set the environment before opening the engine. Do not move an otherwise resident model to RAM for this.

* Unset, empty or zero: ordinary LRU. A positive window (1 to 65535) enables admission history. The option is read
  only when the native cache has slots and there are host layers. One visit is a single-token resolve for that layer,
  not a generated token, a prompt row or a visit to another layer. Loop passes can visit a layer more than once.
* A free slot always wins. Once full, a first miss normally uses the existing mapped host pointers. A second miss
  within the window, inclusive, earns a slot. Eviction clears the previous residency's miss record. Victims are
  still chosen by global LRU, excluding all slots used by this call. Repeated IDs in one call count once.
* When a full batch of eight distinct misses is immediately followed by reuse of at least five of them,
  the layer admits eagerly for one window. A later one-off batch cancels this early. The observation that resolves
  a batch cannot itself train another batch: it may be the working set coming back after an eviction.
* History uses about 2 KiB per host layer. No CPU readback, extra kernel or stream synchronization was added to
  decode. Prefill and multi-row verification never update this history. The close log counts both fills and direct
  reads as misses. With the filter on, `fills` and `bypasses` break those misses down. A bypass still reads over PCIe.

## Reproduce without a checkpoint

On the Linux CUDA build, with a supported GPU and an appropriate architecture selection:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DYSKN_WITH_QWEN4=ON -DYSKN_Q4_CUDA_ARCHITECTURES=120a
cmake --build build --target yskn_qwen4 test_q4_expert_cache
build/test_q4_expert_cache
build/test_q4_expert_cache --bench
```

The test uses the engine's cache allocator interface, resolver, fill and fused LNORD kernels with synthetic weights in
mapped host RAM. It compares finite nonzero output byte for byte against direct reads, checks the device invariants,
and tests partial capacity, expiration, duplicate IDs, mixed pointers, read-only two-row access and a clock crossing
2^32. The optional replay uses a captured graph, not a timing assertion in the correctness test.

### RTX 5090, Linux, CUDA 13.5, GCC 15.3, 2026-12-19

Two layers, 16 global slots, 256 experts per layer, top 8. K4/K4 and K4/K6 expert codes. Each replay has 128 visits
per layer and 2,048 distinct lookups across calls. The graph is warmed once. Times are medians of eight replays per
policy in alternating order. They cover the cache and the routed expert computation from fixed IDs to combined output.
They exclude the router, attention, token sampling and request overhead.

| Synthetic trace | LRU µs/layer | Window 8 µs/layer | Hits, LRU → filtered | Fills, LRU → filtered |
|---|---:|---:|---:|---:|
| Same eight per layer | 16.02 | 16.39 | 2048 → 2048 | 0 → 0 |
| A different group every fourth visit, otherwise hot | 90.05 | 52.97 | 1024 → 1504 | 1024 → 32 |
| Replace the group every eight visits | 35.00 | 34.29 | 1792 → 1792 | 256 → 256 |
| Seeded random groups of eight | 159.02 | 149.29 | 72 → 80 | 1976 → 352 |

On the scan, 512 of the 544 misses bypassed the cache on each measured replay. All-hot reads paid about 2.3% extra
in this run. Treat small differences as noise until repeated
on real routes. No whole-model throughput gain is established. The policy is off by default.

The new CUDA tests, memcheck and synccheck passed. The CPU-only `tools/ci/run_ci.py --full --require-v2-abi` suite
passed with 1,612 tests passing and 325 skipped. The separate `test_q4_lnord_differential` was **not** green:
the clean `f599f2b` and candidate gave identical diagnostics on the same machine. All 19 frozen-expert cases passed;
the five differences were between M=1 and M=8 router logits, route weights, shared GU, shared SwiGLU scales and shared
down outputs. No tolerance was changed. A full Qwen4 model run, HIP and Windows are unverified.
