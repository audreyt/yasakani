# YASAKANI Architecture Map

A concise guide to the repository layout, unified Python inference core, control-plane `IEngine` and C99 binary interfaces, zero-cost native shared core, modular Quickstart bundler, GPU portability, and where common contributions belong. For build instructions see [BUILDING.md](../BUILDING.md); for contribution guidelines see [CONTRIBUTING.md](../CONTRIBUTING.md).

## 1. Repository Layout

| Path | Role |
|---|---|
| [`python/yasakani/`](../python/yasakani/) | Python CLI, local HTTP API server, data-driven model catalog, universal VRAM/RAM planner, shared controls, `TranscriptStore` DAG, `env_config.py`, optional extensions, and `ctypes` C99 ABI bindings |
| [`python/yasakani/core/`](../python/yasakani/core/) | Unified model-agnostic inference core (`types`, `registry`, `dialect`, `adapter`, `sampler`, `image_cache`, `draft_policy`, `pipeline`, and 12-stage `TurnOrchestrator` FSM) |
| [`python/yasakani/families/`](../python/yasakani/families/) | Declarative model-family dialects and engine adapters ([`qwen38.py`](../python/yasakani/families/qwen38.py), [`gemma4.py`](../python/yasakani/families/gemma4.py), [`qwen4.py`](../python/yasakani/families/qwen4.py), [`inkling2.py`](../python/yasakani/families/inkling2.py)) |
| `python/yasakani/extensions/` | Optional feature registry (`ExtensionRegistry`, `systemone_ext.py`, `opencc_ext.py`) preserving core/extension separation |
| [`quickstart_src/`](../quickstart_src/) | Modular author-time sources (`manifest.json`, `py/`, `web/`) compiled deterministically by [`tools/build_quickstart.py`](../tools/build_quickstart.py) |
| [`quickstart/`](../quickstart/) | Standalone zero-CDN browser setup & chat workspace (`quickstart.py`, `chat.html`, `START.cmd`, `README.txt`, `lookahead_check.py`; paired with [`START.sh`](../START.sh) on Linux) |
| [`harness/`](../harness/) | Optional coding-harness relay ([`harness/harness_files/harness.py`](../harness/harness_files/harness.py)) backed by pure-stdlib [`harness_runtime.py`](../python/yasakani/harness_runtime.py) |
| [`include/`](../include/) | Public C99 ABI headers: unified [`yskn_v2_abi.h`](../include/yskn_v2_abi.h) (`YSKN_V2_ABI_VERSION=20000`, 40 exports) plus legacy [`yskn_abi.h`](../include/yskn_abi.h) and [`yskn_qwen4_abi.h`](../include/yskn_qwen4_abi.h) |
| [`src/core/`](../src/core/), [`src/prim/`](../src/prim/), [`src/kv/`](../src/kv/), [`src/tp/`](../src/tp/) | Zero-cost native shared core: `IEngine` control plane, mmap/H2D staging, GPU caps, CUDA Graph cache, cancel tokens, steering hooks, device math/FWHT/FP4/FP8/barrier primitives, unified RotG4 4-bit KV codec, and `TP=2` communicator |
| [`src/v2/`](../src/v2/) | Unified control-plane v2 C99 ABI implementation ([`v2_capi.cpp`](../src/v2/v2_capi.cpp)) |
| [`src/`](../src/) | Native C++17 / CUDA / HIP engines for Qwen3.8-27B (`engine35.cpp`, `q35_*.cu`), Gemma 4 31B (`engine_gemma4.cpp`, `gemma4_*.cu`), and optional Linux Inkling-2 (`-DYSKN_WITH_INK2=ON`) |
| [`src/qwen4/`](../src/qwen4/) | Standalone Qwen4-35B-A3B MoE + on-demand Vision Tower + Loop + Steering engine (`-DYSKN_WITH_QWEN4=ON` → `yskn_qwen4.dll` / `libyskn_qwen4.so`) |
| [`src/inkling2/`](../src/inkling2/) | Standalone Inkling-2 Mini engine (`yskn_inkling2.dll` / `libyskn_inkling2.so`; includes CPU emulator `ink2_emu.cpp` for tests) |
| `src/mistral5/` | Optional single-stream Linux CUDA Mistral 5 Nano target (`yskn_nano`, `-DYSKN_MISTRAL5_CORE=<Basalt v0.9.0>`, off by default; verified history proposer `window.hpp` + `tests/test_window.cpp`) |
| `src/tests/` | Host-side ASan/LSan fault-injection lifecycle suite (`mock_cuda_runtime.hpp`, [`test_engine35_lifetimes.cpp`](../src/tests/test_engine35_lifetimes.cpp), `test_gemma4_lifetimes`, `test_qwen4_lifetimes`, `test_ink2_lifetimes`) |
| [`src/hip/`](../src/hip/) | AMD ROCm HIP compatibility headers (`compat/`), RDNA 4 (`gfx12`) WMMA kernels (`rdna4/`, `qwen4/q4_hip.h`), and HIP build support (`-DYSKN_HIP=ON`) |
| [`tools/`](../tools/) | Quickstart deterministic bundler ([`build_quickstart.py`](../tools/build_quickstart.py)), independent `.yskn` decoder ([`yskn_decode.py`](../tools/yskn_decode.py)), unified weight converters ([`tools/convert/`](../tools/convert/)), Spark builder ([`tools/spark/`](../tools/spark/)), and CPU-only CI verifier ([`tools/ci/run_ci.py`](../tools/ci/run_ci.py)) |
| [`python/tests/`](../python/tests/) | CPU-only `unittest` suite using mock / stub libraries (requires no GPU) |
| [`docs/`](.) | Format specification ([`FORMAT.md`](FORMAT.md)), technical notes ([`TECHNOLOGY.md`](TECHNOLOGY.md)), measurements ([`MEASUREMENTS.md`](MEASUREMENTS.md)), RTX Spark notes ([`RTX_SPARK.md`](RTX_SPARK.md)), FAQ ([`FAQ.md`](FAQ.md)), and CI workflow blueprint ([`ci/github_actions_ci.yml`](ci/github_actions_ci.yml)) |

## 2. Python Layer (`python/yasakani/`)

### 2.1 Unified Inference Core & Model Families

All four supported model families run through a single model-agnostic inference stack under [`python/yasakani/core/`](../python/yasakani/core/) and declarative family modules under [`python/yasakani/families/`](../python/yasakani/families/):

- **Core primitives (`python/yasakani/core/`)**:
  - [`types.py`](../python/yasakani/core/types.py): Canonical `ChatParams`, `Usage`, `StopFilter`, `RequestError`, and `ContextLengthError`.
  - [`registry.py`](../python/yasakani/core/registry.py): `ModelCaps`, `MemoryProfileHooks`, `ModelDetection`, `ModelSpec`, and priority-ordered `ModelRegistry`.
  - [`dialect.py`](../python/yasakani/core/dialect.py): `ModelDialect`, `PreparedTurn`, `OutputStreamProto`, and `TokenConstraint` protocols for prompt formatting, streaming parsers, tool constraints, and reasoning bridges.
  - [`adapter.py`](../python/yasakani/core/adapter.py): `EngineAdapter`, `EngineCaps`, `PrefillResult`, `DraftBurst`, and `BatchGenResult` abstracting `batch_poll` and `token_step` native engines.
  - [`sampler.py`](../python/yasakani/core/sampler.py): `UnifiedSampler`, `SamplingConfig`, and `AllowSet` (deterministic PCG64 seek, allow/ban/suppress masks, NaN-safe fallbacks).
  - [`image_cache.py`](../python/yasakani/core/image_cache.py): `UnifiedImageCache` (byte-budget LRU + atomic disk cache for encoded visual feature arrays).
  - [`draft_policy.py`](../python/yasakani/core/draft_policy.py): `DraftPolicy`, `NullDraftPolicy`, `NativeBatchDraftPolicy`, and `AdaptiveCostDraftPolicy` (deterministic step-level correctness guards and telemetry; both `auto` and `on` keep loaded DFlash2 enabled throughout the session with no runtime latency-based auto-disable).
  - [`pipeline.py`](../python/yasakani/core/pipeline.py): `TokenPipeline` (canonical 7-stage token consumption pipeline shared across all execution modes).
  - [`orchestrator.py`](../python/yasakani/core/orchestrator.py): `TurnOrchestrator` implementing the unified 12-transition-stage finite state machine (`TurnState`: `S0_INIT` → `S1_PREPARE` → `S2_PREFILL` → `S3_THINK_FREE` → `S4_THINK_BRIDGE` → `S5_ANSWER_FREE` → `S6_CONSTRAINED` → `S7_TOOL_FALLBACK` → `S8_TOOL_INLINE_CONSTRAINED` → `S9_ROLLBACK_SYNC` → `S10_FLUSH` → `S11_FINALIZE` → `S12_DONE`).
- **Declarative model families (`python/yasakani/families/`)**:
  - [`qwen38.py`](../python/yasakani/families/qwen38.py): `Qwen38Dialect`, `LibYsknEngineAdapter`, `QWEN38_SPEC`.
  - [`gemma4.py`](../python/yasakani/families/gemma4.py): `Gemma4Dialect`, `GEMMA4_SPEC`.
  - [`qwen4.py`](../python/yasakani/families/qwen4.py): `Qwen4Dialect`, `Qwen4EngineAdapter`, `QWEN4_SPEC`.
  - [`inkling2.py`](../python/yasakani/families/inkling2.py): `Inkling2Dialect`, `Ink2WinEngineAdapter`, `Ink2GovernorDraftPolicy`, `Inkling2BlockStream` (shared across Windows converted packs and Linux HF routes).
  - Backwards-compatible runner facades ([`chat.py`](../python/yasakani/chat.py), [`qwen4_runner.py`](../python/yasakani/qwen4_runner.py), [`inkling2.py`](../python/yasakani/inkling2.py)) delegate directly to `TurnOrchestrator`.

### 2.2 Data-Driven Catalog & Universal Resource Planning

- **Single source of truth**: [`models_catalog.json`](../python/yasakani/models_catalog.json) and [`models_catalog.py`](../python/yasakani/models_catalog.py) store canonical model definitions, Hugging Face asset revisions/hashes, memory constants, and projection builders shared across runtime planning, Quickstart, and `chat.html`.
- **Universal VRAM / Host-RAM planner**: [`resource_plan.py`](../python/yasakani/resource_plan.py) consolidates all five context-budgeting paths (Qwen3.8 single-stream, Qwen3.8 `--parallel N`, Gemma 4 31B, Inkling-2 converted/HF, and Qwen4-35B-A3B MoE with Host-RAM PLE tiers and startup 16 GB WDDM Auto-Draft VRAM protection) onto `vram_budget_fit` and `solve_ple_tier`, with generalized `TP=N` asymmetric-rank support and NVIDIA RTX Spark / DGX Spark (`sm_121`) unified-memory awareness. [`gpu.py`](../python/yasakani/gpu.py) and [`qwen4_gpu_plan.py`](../python/yasakani/qwen4_gpu_plan.py) expose compatible facades over this planner.

### 2.3 Unified CLI, HTTP API Dialects & Generalized Multi-Stream Scheduler

- **Declarative CLI infrastructure**: [`cli_common.py`](../python/yasakani/cli_common.py) centralizes cross-family option compatibility (`SUPPORTED_OPTIONS`, `OptionSpec`, `validate_family_options`), lazy `RuntimeHooks`, and shared command drivers (`run_serve`, `run_chat`, `run_bench`, `run_verify`, `run_info`, `run_selfcheck_compare`) used by [`cli.py`](../python/yasakani/cli.py), [`qwen4_cli.py`](../python/yasakani/qwen4_cli.py), and [`inkling2_cli.py`](../python/yasakani/inkling2_cli.py). Folder detection reads `yasakani.json` and 4-byte binary container headers via [`runtime.py`](../python/yasakani/runtime.py).
- **Shared HTTP API infrastructure**: [`api_common.py`](../python/yasakani/api_common.py) provides unified sampling/limit validation (`parse_sampling_and_limits`, `SamplingAndLimits`), deterministic tool-call IDs (`make_tool_call_id`), and `SingleToolGate` (`parallel_tool_calls=False` gating) shared across all three HTTP dialects:
  - [`server.py`](../python/yasakani/server.py): `ThreadingHTTPServer` bound to `127.0.0.1` by default, loopback `Host` / same-origin `Origin` guards, optional Bearer / `x-api-key` auth, 15 s SSE keepalive comments, host-RAM `PrefixCacheIndex`, `/metrics`, `/health`, `/v1/models`, and `POST /v1/chat/completions`. Opt-in per-request telemetry: with `YSKN_REQUEST_LOG=1` (legacy alias `YASAKANI_REQUEST_LOG=1`) every chat request writes one `yasakani-request {json}` line to stderr after its answer (`id`, arrival `t`, `wait_ms` for the generation lock or the scheduler slot, prompt/cached/new tokens, `prefill_ms`, `gen_ms`, completion/reasoning tokens, `total_ms`, `status` ok/error/rejected/client_gone, `finish`, `stream`, conversation-cache counter deltas, `ttft_ms` estimated from wait plus first prompt reading, `loop_guard` counts, the client's conversation id as `session` with its `session_src` (headers `x-session-id`, `session_id`, `session-id`, `x-session-affinity`, `x-claude-code-session-id`, then body `prompt_cache_key` or the `_session_` part of Anthropic `metadata.user_id`; ids that are not short and plain are logged as `h:` plus 16 hex of their SHA-256), `parent_session` from `x-parent-session-id`, and `conv`, 16 hex of the SHA-256 of the messages up to the first user message, the same for every turn of one conversation until the client rewrites its start); counts, timings and ids only, never prompt text, other headers, keys or the client address.
  - [`anthropic.py`](../python/yasakani/anthropic.py): Anthropic Messages API dialect (`POST /v1/messages`, `POST /v1/messages/count_tokens`, `AnthropicResponder`).
  - [`responses.py`](../python/yasakani/responses.py): OpenAI Responses API dialect (`POST / GET / DELETE /v1/responses`, `ResponsesResponder`, thread-safe bounded LRU `ResponseStore` for `previous_response_id` chains).
- **Generalized `SlotScheduler` & Re-Entrant Exclusive Carrier Logits**: [`sched.py`](../python/yasakani/sched.py) defines structural `SlotEngineProtocol` and `SlotScheduler` (`Scheduler` / `ScheduledEngine`) for `serve --parallel N` and `--conv-cache-mib`. Re-entrant exclusive carrier logits (`prefill_logits`, `step_logits`, `end_logits`) serialize constrained logits steps safely without breaking active `visual_input` ownership, unlocking `--parallel >= 2` for structured outputs (`response_format` JSON / JSON Schema) and `tool_choice="required"`.
- **Shared controls, Architecture v2 control plane & pure-stdlib runtime utilities**:
  - `python/yasakani/transcript_store.py`: Content-addressed `TranscriptStore` DAG with ancestor-protected eviction backing `Qwen4CommittedTurnCache` across multi-turn coding sessions.
  - `python/yasakani/extensions/`: Optional extension layer (`ExtensionRegistry`, `systemone_ext.py`, `opencc_ext.py`) keeping SystemOne/extraction and OpenCC conversion decoupled from the core inference loop.
  - `python/yasakani/env_config.py`: Canonical `YSKN_*` environment configuration schema (preserving legacy `YASAKANI_*` aliases), powering `--dump-config` and authenticated `GET /v1/diagnostics` in `server.py`.
  - [`qwen4_vision_vk.py`](../python/yasakani/qwen4_vision_vk.py) (PR [#120](https://github.com/yasakani-dev/yasakani/pull/120), [#127](https://github.com/yasakani-dev/yasakani/pull/127)): Optional opt-in `--vision-backend vk-mtmd` and VRAM-aware `--vision-fallback-file` / `YSKN_Q4_VISION_FALLBACK_FILE` auto-routing (hysteresis + NVML/SMI free-VRAM check under default `--vision-backend cuda`) running Qwen4's `mmproj` projector on a Vulkan device via user-supplied `llama.cpp` (`mtmd` + `ggml-vulkan`), feeding BF16 features to the CUDA engine with `0 MB` vision VRAM on the main GPU (default remains `cuda`).
  - [`grammar.py`](../python/yasakani/grammar.py) (JSON / JSON Schema / tool-choice constrained decoding), [`loopguard.py`](../python/yasakani/loopguard.py), [`loop_adapter.py`](../python/yasakani/loop_adapter.py), [`steer.py`](../python/yasakani/steer.py), [`vision.py`](../python/yasakani/vision.py), [`inkling2_vision.py`](../python/yasakani/inkling2_vision.py), and [`qwen4_tokenizer.py`](../python/yasakani/qwen4_tokenizer.py).
  - Pure-stdlib [`harness_runtime.py`](../python/yasakani/harness_runtime.py) (`DshRelay`, `NoDelayHTTPConnection`) and [`qwen4_pack.py`](../python/yasakani/qwen4_pack.py) (`Qwen4DownloadPlan`, shared-sidecar planning/linking), imported directly by the package and embedded verbatim into standalone `quickstart/quickstart.py`.

## 3. Request & Inference Data Flow

All three HTTP API dialects validate shared limits via `api_common.py` and normalize into the same `ChatParams` contract before entering the unified `TurnOrchestrator`:

```text
  Browser UI (quickstart/chat.html) · OpenAI SDK · Anthropic SDK · CLI (cli_common.py)
                                         │
                                         ▼
                HTTP Server (server.py) + Shared Helpers (api_common.py)
            ┌────────────────────────────┼────────────────────────────┐
            ▼                            ▼                            ▼
  POST /v1/chat/completions     POST /v1/messages            POST /v1/responses
  (server.py)                   (anthropic.py:               (responses.py:
                                 AnthropicResponder)          ResponsesResponder + LRU)
            └────────────────────────────┼────────────────────────────┘
                                         ▼
           Normalized ChatParams + SingleToolGate + PrefixCacheIndex
          (optional SlotScheduler: sched.py + Exclusive Carrier Logits)
                                         │
                                         ▼
         TurnOrchestrator (core/orchestrator.py, 12-stage FSM S0..S12)
           + TokenPipeline · UnifiedSampler · DraftPolicy · ImageCache
            ┌────────────────────┬───────┴────────┬───────────────────┐
            ▼                    ▼                ▼                   ▼
     families/qwen38.py   families/gemma4.py  families/qwen4.py   families/inkling2.py
            │                    │                │                   │
            ▼                    ▼                ▼                   ▼
     _v2_native.py / _native.py (ctypes)    qwen4_native.py      _ink2_native.py
     include/yskn_v2_abi.h & yskn_abi.h     include/yskn_qwen4_abi.h  ink2_api.h
            │                                     │                   │
            ▼                                     ▼                   ▼
     src/v2/v2_capi.cpp & src/c_api.cpp     src/qwen4/qwen4_capi.cpp  src/inkling2/ink2_engine.cpp
     yskn::IEngine / Engine35 / Gemma4      EngineQwen4               Ink2Engine (CUDA/HIP/CPU)
```

## 4. Control-Plane `IEngine`, C99 ABI Contracts & Containers

### 4.1 Control-Plane `yskn::IEngine` & Unified `v2` C99 ABI

- **Control-plane interface ([`src/core/iengine.hpp`](../src/core/iengine.hpp))**: Defines `yskn::IEngine` together with O(1) optional capability mixins (`ISpeculativeEngine`, `IMultiStreamEngine`, `IVisionEngine`). Virtual dispatch is strictly confined to the C ABI request/step/configuration control plane. **GPU hot loops, fused CUDA/HIP Graphs, and contiguous RotG4 KV caches remain engine-native** (no generic HAL dispatch layer or Paged KV virtualization is placed on hot paths).
- **Unified `v2` C99 ABI ([`include/yskn_v2_abi.h`](../include/yskn_v2_abi.h) → [`src/v2/v2_capi.cpp`](../src/v2/v2_capi.cpp) ↔ [`python/yasakani/_v2_native.py`](../python/yasakani/_v2_native.py))**:
  - `YSKN_V2_ABI_VERSION = 20000`, 40 C99 `YSKN_V2_API` exports, structured `yskn_v2_status` error codes, versioned `struct_size` structs (`yskn_v2_open_params`, `yskn_v2_info`), and a 64-bit `YSKN_CAP_*` capability bitmask (`ROTG4_KV`, `VERIFY_COMMIT`, `TRUNCATE`, `SUPPRESS`, `STEER`, `MID_PREFILL_CANCEL`, `SPEC_*`, `PREFIX_CACHE`, `MULTISTREAM`, `VISION`, `TP2`, `LOOP_WEIGHTS`, `HIP_BACKEND`, etc.).
  - Exported directly by **all three engine libraries** (`yskn.dll`, `yskn_qwen4.dll`, and `yskn_inkling2.dll` / `yskn_inkling2_host.dll`), paired with multi-DLL `find_v2_library()` resolution in [`_v2_native.py`](../python/yasakani/_v2_native.py).
  - Lock-free `NO_CUDA` queries (`yskn_v2_abi_version`, `yskn_v2_build_info`, `yskn_v2_last_error`, `yskn_v2_caps`, `yskn_v2_position`, `yskn_v2_cancel`) guarantee safe concurrent host inspection and cancellation.
  - Checked 3-way (header ↔ C++ ↔ Python `ctypes`) by `tools/ci/run_ci.py --require-v2-abi` (`v2=40/40/40 issues=0`).

### 4.2 Legacy C99 ABIs (100% Backwards-Compatible)

Existing binary interfaces remain fully supported alongside `v2`:

- **`yskn` ([`include/yskn_abi.h`](../include/yskn_abi.h) + [`src/yskn_ms.h`](../src/yskn_ms.h) → [`src/c_api.cpp`](../src/c_api.cpp) ↔ [`_native.py`](../python/yasakani/_native.py))**: Lifecycle (`yskn_open`, `yskn_open_tp`, `yskn_close`, `yskn_reset`), prefill/generation (`yskn_spec_generate`, `yskn_decode`, `yskn_verify`, `yskn_commit`), runtime controls (`yskn_set_opt`, `yskn_set_suppress`, `yskn_cancel`, `yskn_prepare_cancel`), and multi-stream slots (`yskn_ms_*`).
- **`yskn_qwen4` ([`include/yskn_qwen4_abi.h`](../include/yskn_qwen4_abi.h) → [`src/qwen4/qwen4_capi.cpp`](../src/qwen4/qwen4_capi.cpp) ↔ [`qwen4_native.py`](../python/yasakani/qwen4_native.py))**: Additive C99 ABI v1 with **47 exports** (including `yskn_q4_kv_control` from PR [#122](https://github.com/yasakani-dev/yasakani/pull/122), `yskn_q4_get_selected_logits` and `yskn_q4_get_topk_logits` from PR [#137](https://github.com/yasakani-dev/yasakani/pull/137), plus `yskn_q4_verify_nll`, `yskn_q4_verify_batch_logits`, `yskn_q4_prefill_hidden`, and `yskn_qwen4_prefill_pointer` from PRs [#108](https://github.com/yasakani-dev/yasakani/pull/108) / [#109](https://github.com/yasakani-dev/yasakani/pull/109)), versioned `struct_size` structs, and feature groups checked bidirectionally by `tools/ci/run_ci.py` (`qwen4=47/47/47`).
- **`yskn_inkling2` ([`src/inkling2/ink2_api.h`](../src/inkling2/ink2_api.h), [`ink2_vision_api.h`](../src/inkling2/ink2_vision_api.h), [`ink2_drafter_api.h`](../src/inkling2/ink2_drafter_api.h) ↔ [`_ink2_native.py`](../python/yasakani/_ink2_native.py) / [`_ink2_drafter_native.py`](../python/yasakani/_ink2_drafter_native.py))**: Self-contained legacy ABI (**90 `ink2_*` C99 exports** including vision/ext; **130 C99 exports** including 40 `yskn_v2_*`; 49 main + 16 drafter verified 3-way by `tools/ci/run_ci.py`).

### 4.3 Container Magic Headers

Model containers are distinguished by their 4-byte binary magic header (see [`docs/FORMAT.md`](FORMAT.md)):

| Magic | Meaning |
|---|---|
| `YSKN` | Qwen3.8-27B, Gemma 4 31B, or converted Inkling-2 weights |
| `YQK4` / `YQ4\0` | Qwen4-35B-A3B main weights container (`.yskn` or legacy `.yq4`) |
| `YQD2` / `YQV4` | Qwen4 DFlash2 drafter (`YQD2`) and on-demand Vision Tower (`YQV4`) sidecars |
| `PLE8` / `PLE4` | Qwen4 Layer-1 host-RAM PLE N-gram tables (FP8-E4M3 or Q4_0) |

## 5. Native Shared Core, Engines & GPU Portability

### 5.1 Zero-Cost Native Shared Core

Cross-engine native infrastructure lives in header-only templates and shared translation units with zero runtime overhead on hot GPU paths:

- **`src/core/`**:
  - [`mapped_file.hpp`](../src/core/mapped_file.hpp): Cross-platform memory-mapped file loader with native UTF-8 Windows path handling.
  - [`h2d_stage.hpp`](../src/core/h2d_stage.hpp): Bounded host-to-device staging for file-backed mmaps on integrated unified-memory GPUs.
  - [`gpu_caps.hpp`](../src/core/gpu_caps.hpp) / [`gpu_caps.cu`](../src/core/gpu_caps.cu): Runtime SM / architecture discovery and Volta-path dispatch.
  - [`graph_cache.hpp`](../src/core/graph_cache.hpp): Reusable CUDA Graph capture cache.
  - [`cancel_token.hpp`](../src/core/cancel_token.hpp): Lock-free chunk-boundary mid-prefill cancellation token (zero CUDA calls).
  - [`steer_hook.cuh`](../src/core/steer_hook.cuh) / [`steer_hook.cu`](../src/core/steer_hook.cu): Universal stackable directional steering for FP32 and BF16 activations (`steer_v1` safetensors & `.f32`).
  - [`iengine.hpp`](../src/core/iengine.hpp): Control-plane `yskn::IEngine` and capability mixins.
- **`src/prim/`**:
  - [`bf16_math.cuh`](../src/prim/bf16_math.cuh): Portable BF16/FP32 device math helpers.
  - [`fwht.cuh`](../src/prim/fwht.cuh): Fast Walsh-Hadamard Transform warp/register butterflies.
  - [`quant_fp4_fp8.cuh`](../src/prim/quant_fp4_fp8.cuh): NVFP4 / FP8 device quantization primitives.
  - [`gpu_barrier.cuh`](../src/prim/gpu_barrier.cuh): Device-wide grid/block synchronization helpers.
- **`src/kv/rotg4_codec.cuh`**: Unified zero-cost, 0-ULP 4-bit RotG4 KV cache codec parameterized across all four native engines.
- **`src/tp/tp2_comm.cuh` / [`tp2_comm.cu`](../src/tp/tp2_comm.cu)**: Unified 2-GPU Tensor Parallelism AllReduce and sharded-vocab merge communicator for both CUDA and HIP.

### 5.2 Build Targets & Backends (`CMakeLists.txt`)

[`CMakeLists.txt`](../CMakeLists.txt) builds all native libraries from a single tree (all GPU paths standardize on 4-bit RotG4 KV caches):

| Target / CMake Option | Shared Library | Primary Sources | Backends & Architectures |
|---|---|---|---|
| Default (`yskn`) | `yskn.dll` / `libyskn.so` | `src/c_api.cpp`, `src/v2/v2_capi.cpp`, `src/core/*`, `src/engine35.cpp`, `src/engine_gemma4.cpp`, `src/q35_*.cu`, `src/gemma4_*.cu` | NVIDIA CUDA (`sm_70`, `sm_86`, `sm_89`, `sm_120`, `sm_121`) and AMD ROCm HIP (`-DYSKN_HIP=ON`, `gfx1100..gfx1201`) |
| `-DYSKN_WITH_QWEN4=ON` | `yskn_qwen4.dll` / `libyskn_qwen4.so` | `src/qwen4/qwen4_capi.cpp`, `src/qwen4/engine_qwen4.cpp`, `src/qwen4/q4_*.cu` | NVIDIA CUDA (`70;86;89;120a`, optional `compute_89` PTX) and AMD ROCm HIP (`YSKN_HIP_RDNA4` for `gfx12`) |
| `-DYSKN_WITH_INK2=ON` (Linux CUDA) | Compiled into `libyskn.so` | `src/engine_ink2.cpp`, `src/ink2_*.cu` | Linux NVIDIA CUDA (requires cuBLAS; reads raw safetensors folder) |
| Standalone Inkling-2 | `yskn_inkling2.dll` / `libyskn_inkling2.so` | `src/inkling2/` (`build.cmd`, `build_linux.sh`, or `-DYSKN_HIP=ON -DYSKN_HIP_INK2=ON`) | Windows / Linux NVIDIA CUDA, AMD ROCm HIP, and CPU host emulator (`ink2_emu.cpp`) |
| `-DYSKN_MISTRAL5_CORE=<path>` | `yskn_nano` (opt-in Linux executable) | `src/mistral5/` (`main.cpp`, `decode.cpp`, `window.hpp`, `protocol.hpp`) + external Basalt v0.9.0 | Linux NVIDIA CUDA (Blackwell `sm_120`; off by default, not linked into Windows DLLs or Python server) |

**Portability & virtual-silicon guards**:
- **Volta (`sm_70`) & multi-arch CUDA**: Runtime architecture selection lives in [`src/core/gpu_caps.cu`](../src/core/gpu_caps.cu) and [`src/gpu_caps.cu`](../src/gpu_caps.cu), with Volta-safe kernels in `src/volta_compat.cuh`, `src/lnord_volta.cuh`, `src/q35_g6_volta.cuh`, and `src/q35_atx_rotg4_volta.cuh`. Portable execution paths can be exercised without physical V100 / Radeon hardware via `YSKN_VOLTA_PATH=1` (`yskn`) or `-DYSKN_Q4_FORCE_SM70_SIM=ON` / `-DYSKN_Q4_FORCE_AMD_SIM=ON` (`yskn_qwen4`).
- **AMD ROCm HIP (`-DYSKN_HIP=ON`)**: `src/hip/compat/` translates CUDA runtime/WMMA primitives to HIP Wave32, while `src/hip/rdna4/` and `src/hip/qwen4/q4_hip.h` enable RDNA 4 (`gfx12`) WMMA fast paths when `YSKN_HIP_ARCHITECTURES` targets `gfx1200`/`gfx1201`.
- **2-GPU Tensor Parallelism (`TP=2`)**: Controlled via `YSKN_DEVICES=0,1` (`yskn_open_tp` + `src/tp/tp2_comm.{cuh,cu}` + `src/q35_tp.cu` for Qwen3.8; `src/inkling2/` for Inkling-2), splitting weights and KV caches 50% / 50% with P2P and mapped-host DMA fallback.

### 5.3 Native Module Map

- **Qwen4-35B-A3B (`src/qwen4/`)**:
  - `engine_qwen4.cpp` / `engine_qwen4.hpp`: Host orchestration, shared `src/core/` integration (`MappedFile`, `StagedH2D`, `CancelToken`, `SteerHook`), CUDA Graph capture, opt-in CUDA VMM dynamic KV (`q4_kv_pages.hpp`, `q4_kv_vmm.hpp`), opt-in prefill tail alignment (`q4_prefill_chunk.hpp`), GPU selected/top-k logit readout (`q4_logit_readout.cu`), and KV/PLE allocation (`q4_format.hpp`, `q4_h2d_stage.hpp`).
  - `q4_gdn.cu` / `q4_gdn_chunk64.cuh`: 30 Gated DeltaNet recurrent layers and Chunk-64 WY prompt reading.
  - `q4_qsa_rotg4.cu`: 10 QSA full-attention layers with 4-bit RotG4 KV cache + FP8 Indexer.
  - `q4_linear_moe.cu`, `q4_moe_turbo.cu`, `q4_moe_lnord.cu`: Sparse MoE routing, Q8/LNORD experts, and asymmetric MoE projections.
  - `q4_dense_turbo.cu`, `q4_lnord_dense.cu`, `q4_hc_ple.cu`: Dense trunks, Hyper-Connections, and Layer-1 host-RAM PLE N-gram fusion.
  - `q4_dflash2.cu`, `q4_vision.cu`, `q4_loop.cu`, `q4_steer.cu`: DFlash2 block drafter, on-demand Vision Tower with 3D MRoPE, Open-Channel Loop adapter, and stackable directional steering.
- **Qwen3.8-27B & Gemma 4 31B (`src/`)**:
  - `engine35.cpp` + `q35_g6.cu` / `q35_atx_kvx.cu` / `q35_atx_rotg4*.cuh` / `q35_atx_rotg4_ms.cu` / `q35_sample_ms.cu` / `q35_bdraft.cu` / `q35_loop.cu` / `q35_tp.cu`: Qwen3.8-27B execution, RotG4 attention, multi-stream slots, looped layers, and `TP=2`.
  - `engine_gemma4.cpp` + `gemma4_kernels.cu` + `gemma4_bdraft.cu`: Gemma 4 31B Dense inference and drafter.
  - `specx.cpp` + `edit_copy.hpp` + `copy_index.hpp`: Look-ahead tree verification and wide edit-copy loops.

## 6. Modular Quickstart Bundler & Unified Converters

- **Deterministic Quickstart Bundler (`quickstart_src/` → [`tools/build_quickstart.py`](../tools/build_quickstart.py))**:
  - Author-time sources live under [`quickstart_src/`](../quickstart_src/): `manifest.json`, modular Python segments (`py/00_header.py`..`70_cli_main.py`), and modular WebChat assets (`web/template.html`, `web/css/*`, `web/js/*`).
  - Running `python -B -X utf8 tools/build_quickstart.py --write` deterministically renders `models_catalog.json` projections plus embedded pure-stdlib `harness_runtime.py` and `qwen4_pack.py` into the standalone zero-CDN distribution files [`quickstart/quickstart.py`](../quickstart/quickstart.py) and [`quickstart/chat.html`](../quickstart/chat.html).
  - Running `python -B -X utf8 tools/build_quickstart.py --check` verifies all 7 packaging/security invariants: the 6-file `START_FILES` contract, per-file / ZIP size caps, 2-pass SHA-256 determinism, zero-CDN & strict CSP (`node --check` + `TEXT.ja`/`TEXT.en` key parity), version/rollback markers, cleanroom terms, and zero on-disk drift. Always edit `quickstart_src/` (or `models_catalog.json` / `harness_runtime.py` / `qwen4_pack.py`) and regenerate rather than hand-editing `quickstart/quickstart.py` or `quickstart/chat.html`.
- **Unified Weight Converter Core (`tools/convert/`)**:
  - [`lnord_common.py`](../tools/convert/lnord_common.py): Shared LNORD, FWHT, LDLQ, bit-packing, and block quantizer core.
  - [`vision_common.py`](../tools/convert/vision_common.py): Pure NumPy/stdlib I/O, hashing, alignment, BF16 conversion, and `SafetensorsShardIndex`.
  - Family converters (`yskn_convert.py`, `qwen4_lnord_convert.py`, `q4_vision_convert.py`, `gemma4_convert.py`, `inkling2_convert.py`, `inkling2_vision_convert.py`) and CUDA search helper (`tools/convert/native/`) build on these shared cores.
- **Standalone tools**: [`tools/yskn_decode.py`](../tools/yskn_decode.py) (independent Python/NumPy container inspector) and [`tools/spark/build_spark.sh`](../tools/spark/build_spark.sh) (Arm64 RTX Spark / DGX Spark `sm_121` source builder).

## 7. Where to Make Common Changes

| Contribution | Primary Files | Verification |
|---|---|---|
| Inference turn flow, sampling, or tool/grammar control | [`python/yasakani/core/`](../python/yasakani/core/) (`orchestrator.py`, `pipeline.py`, `sampler.py`), [`grammar.py`](../python/yasakani/grammar.py) | `python/tests/test_turn_orchestrator.py`, `test_core_registry_and_sampler.py`, `test_chat.py`, `test_grammar.py` |
| Model-family dialect or adapter behavior | [`python/yasakani/families/`](../python/yasakani/families/) (`qwen38.py`, `gemma4.py`, `qwen4.py`, `inkling2.py`) | `python/tests/test_turn_orchestrator.py`, `test_gemma4.py`, `test_qwen4_*.py`, `test_inkling2*.py` |
| HTTP route, API dialect, or `--parallel` scheduler | [`api_common.py`](../python/yasakani/api_common.py), [`server.py`](../python/yasakani/server.py), [`anthropic.py`](../python/yasakani/anthropic.py), [`responses.py`](../python/yasakani/responses.py), [`sched.py`](../python/yasakani/sched.py) | `python/tests/test_server.py`, `test_anthropic.py`, `test_responses.py`, `test_sched.py`, `test_server_parallel.py` |
| CLI flag, model catalog entry, or VRAM/RAM plan | [`cli_common.py`](../python/yasakani/cli_common.py), [`models_catalog.json`](../python/yasakani/models_catalog.json), [`resource_plan.py`](../python/yasakani/resource_plan.py) | `python/tests/test_cli*.py`, `test_models_catalog.py`, `test_resource_plan.py` |
| New C99 ABI export (`v2`, `yskn`, `yskn_qwen4`, or `yskn_inkling2`) | [`include/yskn_v2_abi.h`](../include/yskn_v2_abi.h) + [`src/v2/v2_capi.cpp`](../src/v2/v2_capi.cpp) + [`_v2_native.py`](../python/yasakani/_v2_native.py) (or legacy header/C++/Python triad) | `python -B -X utf8 tools/ci/run_ci.py --abi-only --require-v2-abi` + `python/tests/test_v2_abi.py` |
| Shared native core or CUDA/HIP kernel change | `src/core/`, `src/prim/`, `src/kv/rotg4_codec.cuh`, `src/tp/`, `src/qwen4/q4_*.cu`, `src/hip/`, [`CMakeLists.txt`](../CMakeLists.txt) | `yasakani selfcheck` + `run_ci.py --full --require-v2-abi` (+ optional `SM70_SIM` / `AMD_SIM`) |
| Browser launcher / WebChat UX / Harness | [`quickstart_src/`](../quickstart_src/), [`harness_runtime.py`](../python/yasakani/harness_runtime.py), [`qwen4_pack.py`](../python/yasakani/qwen4_pack.py) → regenerate via `tools/build_quickstart.py --write` | `python -B -X utf8 tools/build_quickstart.py --check` + `python/tests/test_build_quickstart.py`, `test_quickstart_*.py` |
| Native engine lifecycle / cleanup | `src/tests/mock_cuda_runtime.hpp`, [`src/tests/test_engine35_lifetimes.cpp`](../src/tests/test_engine35_lifetimes.cpp), `test_gemma4_lifetimes`, `test_qwen4_lifetimes`, `test_ink2_lifetimes` | ASan/LSan host fault-injection builds (Linux / WSL) |
| Weight converter change | [`tools/convert/lnord_common.py`](../tools/convert/lnord_common.py), [`tools/convert/vision_common.py`](../tools/convert/vision_common.py), family converters | `python/tests/test_lnord_common.py`, `test_ci_tools.py` |

## 8. Local CI & CPU-Only Verification

All Python tests under [`python/tests/`](../python/tests/) run with zero GPU hardware by replacing native shared libraries with mocks or the C stub (`python/tests/stub/yskn_stub.c`). Run the pure-stdlib verifier [`tools/ci/run_ci.py`](../tools/ci/run_ci.py) before opening a pull request (works on both Windows and Linux with `CUDA_VISIBLE_DEVICES=""`):

```sh
# Fast check: syntax + 3-way ABI parity (yskn, qwen4, ink2, v2) + cleanroom + version + quickstart bundle + quick unit subset
python -B -X utf8 tools/ci/run_ci.py --fast --require-v2-abi

# Full check: all static/ABI/cleanroom/version/quickstart-bundle gates + entire CPU unittest suite
python -B -X utf8 tools/ci/run_ci.py --full --require-v2-abi

# ABI parity only (zero third-party dependencies; supports --json)
python -B -X utf8 tools/ci/run_ci.py --abi-only --require-v2-abi
```

The verifier enforces `[syntax]`, `[abi]`, `[ink2-abi]`, `[v2-abi]`, `[cleanrm]`, `[version]`, `[qs-bundle]` (`tools/build_quickstart.py --check`), and `[unittest]`. Native resource-lifetime regressions across all four engines (`Engine35`, `EngineGemma4`, `EngineQwen4`, `Ink2Engine`) are audited separately with ASan/LSan host fault-injection binaries using `src/tests/mock_cuda_runtime.hpp` (`test_engine35_lifetimes`, `test_gemma4_lifetimes`, `test_qwen4_lifetimes`, `test_ink2_lifetimes`). The ready-to-activate GitHub Actions workflow blueprint lives at [`docs/ci/github_actions_ci.yml`](ci/github_actions_ci.yml).
