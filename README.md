# YASAKANI

English · [日本語](README.ja.md)

<a name="what-it-is"></a>

YASAKANI is a fast local inference engine that runs **Qwen3.8-27B** and **Qwen4-35B-A3B** (plus experimentally **Inkling-2 Mini** and **Gemma 4 31B**) on a Windows or Linux PC with a single NVIDIA RTX GPU (tested by the developer on the RTX 5090 only). After a zero-terminal browser setup, you can chat, branch conversations, run diagnostics, attach files, and edit code completely offline in your browser, or connect tools like Cursor, Cline, Roo Code, Claude Code, and Continue through its OpenAI-compatible API (`http://127.0.0.1:8765/v1`).

* **New in v0.7.4**:
  * **Qwen4-35B-A3B 12 GB Opt-In Host-RAM Expert Offload, VRAM Cache & >131K Prefill Restoration ([#75](https://github.com/yasakani-dev/yasakani/pull/75), [#77](https://github.com/yasakani-dev/yasakani/pull/77), [#78](https://github.com/yasakani-dev/yasakani/pull/78), [#79](https://github.com/yasakani-dev/yasakani/pull/79), [#82](https://github.com/yasakani-dev/yasakani/pull/82), [#94](https://github.com/yasakani-dev/yasakani/pull/94), `@Albrod`)**: Adds opt-in `--host-expert-layers {auto,off,N}`, `--expert-cache {off,auto,S}` (decode + prefill read-only cache), `--vram-budget-mib M`, `YSKN_Q4_PF_TILE64={host,1}` (`sm_80+` 64-pair prefill MoE slices), and `YSKN_Q4_PLE_PIPELINE=1` (plus unused CUDA GDN Z copy removal), all default OFF with bit-exact logits SHA-256 parity (`max_abs = 0.0`) against the standard all-VRAM path; also restores 512-token prefill chunks above 131K context (`--max-ctx > 131072`) while keeping the compact 64-row indexer score workspace.
  * **Multi-Turn Agent Cache, Parallel Prefill Cancel & Native Numerical / Sync Fixes ([#81](https://github.com/yasakani-dev/yasakani/pull/81), [#84](https://github.com/yasakani-dev/yasakani/pull/84), [#85](https://github.com/yasakani-dev/yasakani/pull/85), [#86](https://github.com/yasakani-dev/yasakani/pull/86), [#87](https://github.com/yasakani-dev/yasakani/pull/87), [#88](https://github.com/yasakani-dev/yasakani/pull/88), [#89](https://github.com/yasakani-dev/yasakani/pull/89), [#90](https://github.com/yasakani-dev/yasakani/pull/90), `@Albrod`, `@eliask`, `@takebee-eng`, refs [#80](https://github.com/yasakani-dev/yasakani/issues/80), [#83](https://github.com/yasakani-dev/yasakani/issues/83))**: Keeps Qwen4 text state across client disconnects and image turns (`#84`), makes the 16-entry committed-turn side-table opt-in (`YASAKANI_Q4_COMMITTED_TURNS=1` with parent-token SHA-256 binding) to stop full prompt re-reads past 16 turns (`#85`), waits for the first token before arming `engine.cancel()` during a solo request's prefill under `--parallel >= 2` (`#81`, fixing `#80`), fixes SystemOne multimodal prefill kwargs (`#87`) and flaky Quickstart notification tests (`#86`), fixes PLE shared-memory reuse barriers in CUDA/Vulkan (`#88`) and FP32-ordered GPU argmax (`#89`), and adds opt-in `yasakani.qwen4_qualify` differential numerical diagnostics (`#90`). Rebuilds 3-arch `yskn_qwen4.dll` (`38,811,136` bytes, 42 exports, zero `CUDA::cublas`, zero `VCOMP140.DLL`) and `yasakani-harness-0.7.4.zip` (`158,658` bytes); `yskn.dll` and `yskn_inkling2.dll` are unchanged from `0.7.3`, and existing model folders require no re-download.
* **New in v0.7.3**:
  * **Multi-Turn Coding-Agent Prefix-Cache Reuse Fix (`~20% → 95%+` in OpenCode / Claude Code / Roo Code)**: Eliminates six interacting causes of unexpected full prompt re-reads during continuous multi-turn coding sessions: (1) implements a 4-slot host-pinned non-KV recurrent checkpoint ring (`0` B extra GPU VRAM, capturing prompt-boundary state at natural chunk boundaries without altering prompt-reading chunks) backing exact `yskn_q4_truncate` rollback across all 40 GDN + 10 sparse QSA layers + DFlash2 KV in `yskn_qwen4.dll`; (2) fixes Qwen4 assistant chat-template BPE symmetry (commentary + `<tool_call>` punctuation/newline merges and `<think></think>` boundaries) and adds a 16-entry LRU committed-token side-table preserving exact generated token spans across turns when clients omit `reasoning_content` or re-serialize JSON tool arguments; and (3) adds single-tool `</tool_call>` rollback sync, auto-enables `ConvCache` on `--parallel 1` (`1024` MiB when host RAM `>= 12 GiB`) so background subagent (`@explore`) requests no longer evict the active coding session, selects `SlotScheduler` slots by longest-common-prefix affinity, and defers `/v1/messages` `message_start` until exact `cache_read_input_tokens` is computed.
  * **All-Family Native & Python Runtime Stability Fixes**: Rebuilds all three 3-arch Windows engine DLLs with zero `CUDA::cublas` and zero `VCOMP140.DLL` — `yskn_qwen4.dll` (`38,023,680` bytes, 42 exports: vision DFlash2 RoPE offset, RDNA 4 FP8 `M > 1` cache sync, `--loop` > 1 prompt-buffer preservation, Win32 UTF-8 paths, and `src/qwen4_vk/` parity), `yskn.dll` (`55,880,192` bytes, 107 exports: `EngineGemma4` 4-slot host-pinned snapshot ring & `commit` row-0 logits, `Engine35` 4-slot snapshots & `--steer`/`--loop` cache invalidation, `steer_v2` CAST in `steer_hook.cu`, `yskn_v2_*` vision/suppression/loop fixes, and Win32 UTF-8 paths), and `yskn_inkling2.dll` (`29,408,768` bytes, 91 exports: prefix-rewind DFlash2 & turn-checkpoint sync, TP=2 DFlash2 guards, multi-row capture, and `steer_v2` CAST) — plus `yasakani-harness-0.7.3.zip` (`158,657` bytes) and 17 Python runtime / multimodal / SSE / Quickstart fixes. Existing model folders require no re-download.
* **New in v0.7.2**:
  * **AMD RDNA 4 (`gfx12`) Qwen4 2× Prompt-Reading & Decode Speedup ([#72](https://github.com/yasakani-dev/yasakani/pull/72), `@avocadori`)**: Adds RDNA 4 (`YSKN_HIP_RDNA4`) FP8 E4M3 WMMA prompt reading (dense GEMMs, HC down/up, sparse QSA attention, with `YSKN_Q4_RDNA4_FP8=0` opt-out and full `EngineQwen4` destructor VRAM cleanup), 2-bit screened LM head with exact Q8 rescoring, one-launch `M=1` GDN, `gfx12` DPP/permlane shuffles, 16-row verify windows, and re-enabled HIP graphs / chunk-64 WY (with post-merge fixes for NVIDIA CUDA `sm_80+` builds, RDNA 4 `T=9..16` MoE routing, `-ffast-math` NaN ordering, and dedicated barrier slots). Contributor-reported on Radeon AI PRO R9700 (`gfx1201`, ROCm 7.14, 300 W, `qwen4-35b-a3b-max-quality-32gb`): 8K / 128K prompt reading rises `4,319 / 4,009 → 8,803 / 7,873 tok/s` (**2.0×**), DFlash2 general decode rises `186.7 → 228.1 tok/s` (`298.2` code / `547.2 tok/s` file edit), and plain `M=1` decode rises `130.9 → 156.6 tok/s` (Linux ROCm 6.4.1 `gfx1201`/`gfx1100` cross-builds & Wave32/LDS audited by developer; physical Radeon hardware is not tested by the developer).
  * **Community PRs Merged (`#68`, `#69`, `#70`, `#71`, `@audreyt`)**:
    * **`/v1/systemone`, `/v1/clairic` & `/v1/extract`, and `x-verbatim-in` Grammar ([#68](https://github.com/yasakani-dev/yasakani/pull/68))**: Adds `POST /v1/systemone` (position-order debiasing via `debias="independent"` and rubric scoring), `POST /v1/clairic` & `POST /v1/extract` (structured evidence extraction), and `x-verbatim-in` JSON Schema grammar enforcement (`grammar.py`).
      [Run the full Clef-2 text checkpoint or share its decision head with Qwen4 chat](docs/CLEF.md).
    * **`steer_v2` Conditional Activation Steering (CAST) ([#69](https://github.com/yasakani-dev/yasakani/pull/69))**: Extends Qwen4 `--steer` with conditional activation steering (`src/qwen4/q4_steer.cu`, adding `yskn_q4_steer_stats`, `yskn_q4_steer_reset_stats`, and `yskn_q4_steer_test_apply`; `yskn_qwen4.dll` now exports 42 C99 ABI symbols) plus a non-blocking `/health` reset guard.
    * **Streaming OpenCC Output Filter ([#70](https://github.com/yasakani-dev/yasakani/pull/70)) & Opt-In Vulkan 1.3 Qwen4 Source Backend ([#71](https://github.com/yasakani-dev/yasakani/pull/71))**: Adds `--opencc` / `YASAKANI_OPENCC` streaming script conversion across all four families (bypassing structured JSON and raw tool-call blocks; optional dependency) and a standalone opt-in native Vulkan 1.3 Qwen4 backend (`src/qwen4_vk/`, GLSL compute shaders, `steer_v2` CAST, macOS `.dylib` discovery, ignoring CPU rasterizers like `llvmpipe`; source-only contribution, not physically tested by the developer).
  * **Qwen4 DFlash2 Stability Fix & Looped-Qwen4 v2.2 Adapter Upgrade ([#73](https://github.com/yasakani-dev/yasakani/issues/73))**: Removes runtime speed-based auto-disable of Qwen4 DFlash2 (`python/yasakani/core/draft_policy.py`) so mid-session CUDA graph re-captures, long contexts, `temperature > 0` sampling, or cold `PLE_MMAP` no longer permanently disable DFlash2 (startup VRAM planning and step correctness guards remain intact). Fixes [#73](https://github.com/yasakani-dev/yasakani/issues/73) by upgrading `sliderforthewin/Looped-Qwen4-35B-A3B` to commit-pinned `v2.2` (`bdabe89eb9e7092e92821529d646ede5bf5c368d`, `48.9 MiB`, SHA-256 `c1c81ce74de1d82389cdc172cbd4ff01404f2877853b45532389dcbdbb0f54cc`, keeping local `v1.0` cache compatibility). Rebuilds 3-arch `yskn_qwen4.dll` (`38,002,176` bytes, 42 exports) and `yasakani-harness-0.7.2.zip` (`158,657` bytes); `yskn.dll` (from `0.7.0`) and `yskn_inkling2.dll` (from `0.7.1`) are unchanged, and existing model folders require no re-download.
* **New in v0.7.1**:
  * **Qwen4-35B-A3B & Looped-Qwen4 Host-RAM Conversation Cache (`serve --conv-cache-mib`, [#65](https://github.com/yasakani-dev/yasakani/pull/65), [#66](https://github.com/yasakani-dev/yasakani/pull/66), `@Albrod`)**: Generalizes `--conv-cache-mib` behind a reusable `yasakani.conv_cache` engine contract and adds saved-state v3 (`yskn_q4_state_version`, `yskn_q4_state_bytes/save/restore`, `yskn_q4_host_pinned/_free` — `yskn_qwen4.dll` now exports 39 C99 ABI symbols) to save and bit-exact restore Qwen4-35B-A3B and Looped-Qwen4 (`--loop T`) conversations in pinned host RAM (including GDN, QSA RotG4/BF16, PLE, DFlash2 rings, hybrid n-gram lookup state, extra-pass slots, and committed `<think>` flag, protected by per-load ID and CRC32C). Also prevents queued requests whose client disconnected before dispatch from resetting the engine. Contributor-reported on RTX 3090 (24 GB, Linux, P2 + drafter, 3 queued conversations of ~7.4K / 51K / 8.6K tokens × 4 turns): returning turns drop from `2.03 s` median / `14.7 s` max to **`112.3 ms` median / `176.7 ms` max** with `12/12` exact text parity (`157.1 ms` median with `--loop 2`; physical RTX 30 / 40 cards are not tested by the developer).
  * **Windows ROCm RDNA 4 Qwen4 Build Fix ([#64](https://github.com/yasakani-dev/yasakani/pull/64), `@Parumezatizu`) & `selfcheck` M=1/M=8 Family Limit Fix ([#67](https://github.com/yasakani-dev/yasakani/pull/67), `@Albrod`)**: Auto-passes `--rocm-device-lib-path=<ROCM_ROOT>/lib/llvm/amdgcn/bitcode` when present for Windows ROCm SDK builds and uses `__builtin_memcpy` under HIP/Clang (guarded for Windows NVCC + MSVC portability in `src/qwen4/q4_loop.cu`; contributor-verified on Windows 11 + ROCm 7.14 RX 9060 XT `gfx1200`, Linux ROCm 6.4.1 `gfx1201`/`gfx1100` cross-build verified by developer). Fixes `selfcheck.py` / `report.py` so Qwen4 and Inkling-2 reference files record and apply their `3.0` family M=1 vs M=8 limit (including `0.7.0` and key-less references) while honoring explicit custom limits.
  * **Clean-`venv` Packaging, Quickstart Setup Diagnostics, Multimodal Vision & OpenMP-Free `yskn_inkling2.dll` Fixes**: Fixes `python/pyproject.toml` missing `yasakani.core`, `yasakani.families`, and `models_catalog.json` (which caused `yasakani info failed (exit code 1)` during clean-`venv` Quickstart setups in `0.7.0`), adds a `[pkg]` packaging gate to `tools/ci/run_ci.py`, passes `--ple-mode` to `yasakani info`/`selfcheck`, clears stale download byte counters during verification, highlights the actual failing setup step with captured stderr/stdout diagnostics, and installs Pillow for Inkling-2 image packs. Adds `../qwen4_shared` sidecar auto-discovery (`qwen4_vision_q8.yskn`, `q4_dflash2_q8.yskn`, `.ple4`/`.ple8`), keeps the Qwen4 Vision Tower resident on 24 GB+ GPUs with VRAM headroom, fixes Inkling-2 `pack`-mode multimodal turns, Qwen3.8 `YASAKANI_MMPROJ` readiness, Gemma 4 direct-dialect image rejection, and Harness Vision auto-detection (`yasakani-harness-0.7.1.zip`), and rebuilds `yskn_inkling2.dll` (`29,253,120` bytes) without the `VCOMP140.DLL` OpenMP runtime dependency alongside `yskn_qwen4.dll` (`37,909,504` bytes); `yskn.dll` is unchanged from `0.7.0`, and existing model folders require no re-download.
* **New in v0.7.0**:
  * **Unified Python Inference Core, Data-Driven Catalog, CLI/API Unification & Generalized `--parallel` (`python/yasakani/`)**: Consolidates all four model families onto a single model-agnostic inference core (`core/`, 12-state `TurnOrchestrator` FSM, `ModelRegistry`, `families/*`), retiring all 4 Inkling-2 monkey-patch layers (`-1,934` LOC in runners). Adds data-driven `models_catalog.json` + universal `ResourcePlanner` (`TP=N`, DGX Spark `sm_121`, 16 GB auto-draft cushion, Arm64 page-cache eviction), declarative `cli_common` (`SUPPORTED_OPTIONS` catching unsupported flags across all 4 families), shared `api_common` (`AnthropicResponder` unification and `SingleToolGate` fixing `/v1/responses` `parallel_tool_calls=False` cancellation), and generalized `SlotScheduler` + Re-Entrant Exclusive Carrier Logits unlocking `--parallel >= 2` for `response_format` (`json_schema`) and `tool_choice="required"`.
  * **Zero-Cost Native Shared Core, cuBLAS-Free Inkling-2 & Unified v2 C99 ABI (`src/`, `include/`)**: Extracts a shared zero-cost native core (`src/core/`, `src/prim/`, `src/kv/rotg4_codec.cuh`, `src/tp/tp2_comm`), fixes Qwen4 Windows non-ASCII path loading (`CreateFileW`), expands lock-free mid-prefill cancel and zero-cost `--steer` across engines, and retires 49 legacy/duplicate C++/CUDA files (`-32K+` native LOC, shrinking `yskn.dll` dramatically). Completes the unified cuBLAS-free Inkling-2 engine (`src/inkling2/` 6-step port: `set_suppress`, RotG4-128 `Ink2PrefixCache`, cuBLAS-free TreeDraft/Select/Commit, DFlash2, deterministic rejection sampling, UTF-8 loader), drops `CUDA::cublas` completely from CMake (`-DYSKN_BUILD_INK2=ON`), and introduces control-plane `yskn::IEngine` + `include/yskn_v2_abi.h` (ABI `20000`, 40 exports) alongside 100%-compatible legacy ABIs + 2 additive Qwen4 verify exports (`31 → 33`).
  * **Unified Cross-Family Tooling, Modular Quickstart, DeepSeek Harness `0.7.0` & 8-Gate Local CI**: Unifies `selfcheck v2` across all 4 model families (exit codes `0`/`3`/`1`/`2`) and unlocks `bench --edit` and `yasakani report` for all 4 families. Modularizes Quickstart under `quickstart_src/` with deterministic `tools/build_quickstart.py --check` (`START_FILES` 6-file contract), ships `yasakani-harness-0.7.0.zip` with unified 64 MiB body cap & `_read_buf` SSE fix (`harness_runtime.py`), unifies converter shared modules (`lnord_common.py`, `vision_common.py`), and adds an 8-gate local CI verifier (`tools/ci/run_ci.py`) plus [Architecture map](docs/ARCHITECTURE.md). Major architecture unification with zero quality/speed regression; existing model folders require no re-download. Physical testing by the developer was performed on one RTX 5090 only; RTX 30 / 40, V100, AMD Radeon, Spark, and native Linux hardware are not physically tested by the developer.
* **New in v0.6.7**:
  * **Anthropic `/v1/messages`, OpenAI `/v1/responses`, `--seed`, `--steer` & `--suppress-tokens` ([#54](https://github.com/yasakani-dev/yasakani/pull/54), [#55](https://github.com/yasakani-dev/yasakani/pull/55), [#57](https://github.com/yasakani-dev/yasakani/pull/57), [#61](https://github.com/yasakani-dev/yasakani/pull/61), `@audreyt`)**: Adds native Anthropic Messages API (`POST /v1/messages`, `POST /v1/messages/count_tokens`, `/v1/messages*`-scoped `x-api-key`), OpenAI Responses API (`POST / GET / DELETE /v1/responses`, bounded `previous_response_id` multi-turn chaining, `parallel_tool_calls`), server-wide `--seed` deterministic replay + seeded tool-call IDs across all three APIs, stackable directional steering (`--steer PATH[:scale=S,attn=A,ffn=F,norm=0|1]` / `YASAKANI_STEER`, `steer_v1` `.safetensors` & raw `.f32` across standard and `--loop` Qwen4 passes), and process-wide output token suppression (`--suppress-tokens` / `YASAKANI_SUPPRESS_TOKENS` across both `yskn` and `yskn_qwen4`, 31 C ABI symbols). Measured on one RTX 5090 (`v2 16 GB`): standard unsteered outputs match `v0.6.6` bit-for-bit (`0.000e+00`).
  * **AMD RDNA 4 (`gfx12`) WMMA Qwen4 Fast Path ([#58](https://github.com/yasakani-dev/yasakani/pull/58), `@avocadori`)**: When `YSKN_HIP_ARCHITECTURES` targets only `gfx1200`/`gfx1201` (`YSKN_HIP_RDNA4=1` auto-enabled), `yskn_qwen4` runs `gfx12` Wave32 WMMA kernels (`src/hip/qwen4/q4_hip.h`), fused `M=1` decode, lazy RotG4 pre-decode scratch, and 1,024-token prompt chunks. Contributor-reported on Radeon AI PRO R9700 (`@avocadori`, 32 GB `gfx1201`, ROCm 7.14, `qwen4-35b-a3b-max-quality-32gb`): 8K / 128K prompt reading rises `867.4` / `725.5 → 4,317.3` / `4,007.8 tok/s` and DFlash2 decode rises `119.7 → 169.4 tok/s` (`111.7 → 131.1 tok/s` no draft, decode/prompt KL `0.0175` / `0.0143`, `99.7%` / `100%` top-1; physical Radeon hardware is not tested by the developer).
  * **V100 (`sm_70`) / RDNA 3 Upgrades, `sm_121` Staged H2D ([#60](https://github.com/yasakani-dev/yasakani/pull/60)), Paragraph LoopGuard ([#63](https://github.com/yasakani-dev/yasakani/pull/63)), and 16 GB Auto-Draft Fallback & WSL2 PTX Safeguards ([#48](https://github.com/yasakani-dev/yasakani/issues/48))**: Fixes AMD `__syncwarp()` workgroup LDS fencing, `k_dfl_sel_walk` vocabulary bounds, `EngineGemma4` RDNA occupancy deadlock guards, `compat/mma.h` `gfx12` 128-bit WMMA layout, and `q4_moe_lnord.cu` `s_al[]` WAR sync; adds `< 44 KiB` FP16 WMMA GDN Chunk-64 WY + FP16 WMMA MoE/Dense/QSA prompt reading + deferred-reduction `dp4a`/`sudot4` DFlash2 for V100 and RDNA 3 / multi-arch HIP (verified via RTX 5090 `SM70_SIM` & `AMD_SIM`; physical V100 / Radeon / Spark / RTX 30 / 40 cards not tested by the developer); adds `-DYSKN_HIP_INK2=ON`, ROCm 7 `rocm-sdk` auto-detection, and Linux `/sys/class/drm` sysfs fallback; merges PR [#60](https://github.com/yasakani-dev/yasakani/pull/60) (`@audreyt`, staged `mmap` H2D copies on integrated unified-memory GPUs such as DGX Spark `sm_121`) and PR [#63](https://github.com/yasakani-dev/yasakani/pull/63) (`@Makura0328`, `17..512`-token sentence/paragraph loop detection with structured-data false-positive guards); and adds 16 GB `--draft auto` WDDM shared-memory spill protection + online speed fallback alongside WSL2 `libnvidia-ptxjitcompiler.so.1` `RTLD_GLOBAL` preload + `-DYSKN_Q4_EMBED_PTX=OFF` ([#48](https://github.com/yasakani-dev/yasakani/issues/48)).
* **New in v0.6.6**:
  * **Qwen4-35B-A3B Load-Race & Determinism Fixes ([#51](https://github.com/yasakani-dev/yasakani/pull/51), [#52](https://github.com/yasakani-dev/yasakani/pull/52), [#48](https://github.com/yasakani-dev/yasakani/issues/48), [#49](https://github.com/yasakani-dev/yasakani/issues/49), [#40](https://github.com/yasakani-dev/yasakani/issues/40))**: Merges PR [#51](https://github.com/yasakani-dev/yasakani/pull/51) (`@Albrod`, `upload_f16_as_tau` stream-ordering fix — resolving the Windows WDDM Layer-0 Routed-MoE zero-scale collapse reported in [#48](https://github.com/yasakani-dev/yasakani/issues/48) and [#40](https://github.com/yasakani-dev/yasakani/issues/40)) and PR [#52](https://github.com/yasakani-dev/yasakani/pull/52) (`@Albrod`, deterministic split-K reduction for `M=2..8` HC pre-mix, made portable across CUDA / V100 / AMD HIP), closes remaining legacy stream-0 sync gaps (`d_qsa_metas_`, `EngineQwen4` ctor, `Q4DFlash2`, `q4_loop`, `Q4DenseTurboWorkspace`), scales `M=8` LM Head grid by SM count (`min(1024, SMs * 6)`), and adds POSIX `fstat` guards. Measured on one RTX 5090 (`v2 16 GB`): `M=1` logits match `v0.6.5` bit-for-bit (`0.000e+00`), while `M=5` repeat maxdiff drops from `7.84e-01` to **`0.000e+00`**.
  * **Lossless `temperature > 0` DFlash2 Speculative Sampling**: Enables exact rejection sampling (Leviathan et al. Theorem 1, `spec_sample=1`, zero extra VRAM) for Qwen4-35B-A3B DFlash2 and Hybrid Lookup at `temperature > 0` while leaving `temperature = 0` untouched. Measured on one RTX 5090 (`v2 16 GB`, `temperature=0.6`, `top_p=0.95`, `top_k=20`, `min_p=0.05`): Python code rises from `216.3` to **`439.9 tok/s` (`2.03×`)** and Japanese explanation from `210.9` to **`251.0 tok/s` (`1.19×`)** with exact seed repeatability.
  * **Looped-Qwen4-35B-A3B (`T=1..3`), 1-Click v1→v2 Upgrade, V100 & AMD ROCm Qwen4 Source Builds, and DeepSeek Harness 0.6.6 Hang Fix**: Integrates [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (MIT, `--loop 2|3` & `--loop-adapter`, addressing [#53](https://github.com/yasakani-dev/yasakani/issues/53)) across engine, CLI, browser UI, and DeepSeek Harness; adds 1-click v1→v2 upgrade in the browser UI; ports Qwen4 (`yskn_qwen4`) and Gemma 4 / Inkling-2 fixes to native NVIDIA V100 (`sm_70`, CUDA 12.x source build) and AMD Radeon RDNA 3 / 4 (`-DYSKN_HIP=ON`, ROCm 6.4.1 verified on `gfx1100` & `gfx1201`; physical V100 / Radeon / RTX 30 / 40 cards not tested by the developer); and fixes the DeepSeek Harness `"continue"` / `Failure reason: terminated` hang via 15 s SSE keepalive comments, prefill chunk cancellation (`0.07 s` recovery after mid-prefill abort on RTX 5090), client-disconnect relay guards in both `harness.py` and `quickstart.py`, and `streamIdleTimeoutMs: 900000` (`yasakani-harness-0.6.6.zip`).
* **New in v0.6.5**:
  * **Qwen4-35B-A3B v2 Asymmetric-MoE Engine (`yskn_qwen4.dll`) & Coexisting `*-v2.yskn` 4-Tier Pack**: Adds native per-layer asymmetric LNORD MoE (`K_w13 != K_w2`, protecting down-projection `W2 >= W13`) and unquantized Apache-2.0 `BF16` linear verification for all 10 QSA Indexer layers (`qsa.idx_qk`) and Layer-1 PLE projections (`L1.ple.{key,val}_proj`), paired with full `Q8_32` Dense / Hyper-Connections / LM Head trunks across four new **`*-v2.yskn`** files on [yasakani-dev/Qwen4-35B-A3B-YASAKANI](https://huggingface.co/yasakani-dev/Qwen4-35B-A3B-YASAKANI) (`qwen4-35b-a3b-max-quality-32gb-v2.yskn` `17.92 GiB`, `high-quality-24gb-v2.yskn` `16.59 GiB`, `quality-16gb-v2.yskn` `14.59 GiB`, `speed-light-12gb-v2.yskn` `10.84 GiB`; shared `.ple4`/`.ple8`, DFlash2 Q8, and Vision Q8 sidecars unchanged). **v1 Preservation & Compatibility:** all four original v1 `*.yskn` files stay untouched on Hugging Face so `v0.6.2–v0.6.4` users never break. Existing local v1 folders boot directly on `v0.6.5` with zero forced re-download, fresh `v0.6.5` installs fetch `*-v2.yskn`, and folders holding both v1 and `*-v2.yskn` automatically prefer `*-v2.yskn` (the v2 asymmetric-MoE tiers `24 GB / 16 GB / 12 GB` require **YASAKANI v0.6.5+**).
  * **Qwen4 Kernel Turbo, Determinism & Lossless Hybrid Lookup**: Adds 1-kernel fused `Q8` HC_pre Tensor Core, 100%-coalesced `Q8` GEMV/LMHead, INT8 TC `M=8` with early PDL, `sm_90+` `L2::evict_first` cache hints, bit-deterministic 1-pass ascending QSA Top-K compaction (`16K+`), single-stream zero-fork commit graph, and a lossless hybrid N-gram + DFlash2 look-ahead lookup controller (`YSKN_Q4_HYBRID_LOOKUP=1` by default). Measured on one RTX 5090 across all four official v2 tiers (`.ple4` + DFlash2 Q8, `24K` ctx, greedy, `64/64` exact parity on all 4): **32 GB** (`18.96 GiB` VRAM, M=1 `275.4` / DF2 avg `562.5` / peak `740.5` / hybrid edit `1,004.1 tok/s`, 20-win PPL `4.8089`, KL `0.0216`), **24 GB** (`17.63 GiB`, `278.0` / `628.8` / `862.4` / `997.9 tok/s`, PPL `4.8235`, KL `0.0550` — lower KL than 33.75 GiB Unsloth `UD-Q4_K_XL` `0.0822` on the same `p1_max32` reference), **16 GB** (`15.63 GiB`, `281.1` / `594.8` / `842.0` / `992.0 tok/s`, PPL `4.8489`, KL `0.1148`), and **12 GB** (`11.88 GiB`, `287.2` / `608.8` / `837.7` / `1,018.9 tok/s`, PPL `5.0089`, KL `0.2618`). On the 3D Pagoda Voxel Garden WebGL one-shot test (Think ON, 0 JS errors, `426.7–458.9 tok/s` vs `214.3 tok/s` for 33.75 GiB Unsloth `UD-Q4_K_XL` on `llama.cpp`), v2 `24 GB / 16 GB / 12 GB` render coherent multi-tier pagodas in one shot while v2 `32 GB` completes cleanly at `431.1 tok/s` (in that single greedy run its script invoked `buildMesh(voxels)` right after terrain before appending the remaining voxels).
  * **v2 VRAM / Context Calibration, v1/v2 Coexistence & Tight-GPU Auto DFlash2 Fallback (`qwen4_gpu_plan.py`, `cli.py`, `quickstart.py`, `chat.html`)**: Points fresh downloads to `*-v2.yskn` with calibrated context targets (`32 GB` `1M`, `24 GB` `1M`, `16 GB` `64K`, `12 GB` `32K`), keeps existing v1 installs immediately bootable (preferring `*-v2.yskn` when both coexist), and automatically disables `--draft auto` DFlash2 (`+0.43 GiB`) on tight 12 GB / 16 GB GPUs when needed so the model boots cleanly instead of failing with OOM (`--draft on` forces DFlash2). `yskn.dll` (from 0.6.4), `yskn_inkling2.dll` (from 0.6.1), and `yasakani-harness-0.6.4.zip` are unchanged.
* **New in v0.6.4**:
  * **1-Click Qwen4-35B-A3B Browser Download, Launch & Model Switching (`quickstart/quickstart.py` & `quickstart/chat.html`)**: Replaces the grayed-out Qwen4 placeholder with all four Qwen4-35B-A3B tiers (`32 GB Max-Quality`, `24 GB Quality`, `16 GB Balanced`, `12 GB Compact`) directly inside the browser setup wizard and model drawer. Stores shared tokenizer/PLE/DFlash2/Vision sidecars once in `<storage>/qwen4_shared/` with reverse-seeding and hardlinks (falling back to relative paths in auto-generated `yasakani.json` on exFAT, fixing [#47](https://github.com/yasakani-dev/yasakani/issues/47)), automatically selects `.ple4` + `--ple-mode mmap` on `<22 GiB` Host RAM PCs, fixes self-VRAM starvation when switching models, and adds 1-click Hardware Re-scan, Storage Folder picker, moving-average MB/s + SHA-256 verification progress, and model switch cancellation.
  * **Major Browser UX, Vision & Security Overhaul**: Fixes Vision image CSP (`img-src 'self' data: blob:`), image paste/drop switch-to-Vision guidance, IndexedDB thumbnail persistence, and `.webp` conversion fallback; adds 1-click **Continue** on `finish_reason="length"` replies, live Context meter, `nearBottom` scroll-yank guard, arithmetic & code-pipe Markdown fixes, sandboxed HTML/SVG preview, delete confirmation, localized Diagnostics badges, PowerShell + bash API snippets, transparent `403` token refresh, Agent Playground Stop, and loopback `Host` + same-origin `Origin`/`Sec-Fetch-Site` enforcement on the harness relay.
  * **Community PRs Merged & Engine/Server/CLI Fixes**: Merges PR [#35](https://github.com/yasakani-dev/yasakani/pull/35) (`@audreyt`, opt-in Linux Inkling-2 DFlash2 drafting), PR [#42](https://github.com/yasakani-dev/yasakani/pull/42) (`@yuuna`, NVIDIA RTX Spark / DGX Spark `sm_121` Arm64 Linux & WSL2), PR [#43](https://github.com/yasakani-dev/yasakani/pull/43) (`@avocadori`, ROCm 7 HIP & RDNA 4), and PR [#46](https://github.com/yasakani-dev/yasakani/pull/46) (`@Albrod`, `serve --parallel --conv-cache-mib`, closing [#39](https://github.com/yasakani-dev/yasakani/issues/39)). Fixes [#48](https://github.com/yasakani-dev/yasakani/issues/48) (missing `__syncthreads()` SMEM race in `k_moe_route_256_shgate_pdl`, `sm_90+` PTX guards, spin-barrier SM headroom fallback, `compute_89` PTX, Linux GCC `yskn_q4_ple_mode_t` typedef fix, universal `PLE_MMAP` fallback), [#45](https://github.com/yasakani-dev/yasakani/issues/45) (`prepare_wide` & `state_hash` loop-layer parity), [#44](https://github.com/yasakani-dev/yasakani/issues/44) (asymmetric `TP=2` per-rank VRAM & `YSKN_DEVICES`), [#40](https://github.com/yasakani-dev/yasakani/issues/40) (`bench --draft`/`--no-draft` & Qwen4 default `temperature=0.0`), `Qwen4Runner` `loop_guard` / disconnect-cancel / XML tool whitespace / `step_draft` rollback, and **DeepSeek Harness 0.6.4** (`64 MiB` relay cap, direct `node` + `npm-cli.js` launch, YAML scalar escaping).
* **New in v0.6.3**:
  * **Qwen4-35B-A3B Turbo Kernels (`yskn_qwen4.dll`, +17–47% Decode & ~3× Prefill)**: Five rounds of CUDA kernel optimization on RTX 5090 (`sm_86 / sm_89 / sm_120a`, 100% binary-compatible with existing `0.6.2` `.yskn` packs, zero quality regression, 64/64 exact greedy parity). DFlash2 Q8 averages jump to **833.5 tok/s** (peak **1,208.5 tok/s**, 12 GB), **779.7 tok/s** (peak **1,044.6 tok/s**, 16 GB), **700.4 tok/s** (peak **887.5 tok/s**, 24 GB), and **611.7 tok/s** (peak **826.3 tok/s**, +38.6% avg / +46.6% peak, 32 GB), while 4K/16K prefill speeds up **2.9–3.0×** (`10.3K–12.3K tok/s`).
  * **Comprehensive Engine, Server, CLI, Quickstart & DeepSeek Harness 0.6.3 Fixes**: Real `--ple-mode mmap` C ABI support (preventing 19 GiB pinned-RAM OOM on 16 GB RAM PCs), Qwen4 DFlash2 enabled by default in `serve`/`bench`/thinking, calibrated 16 GB VRAM & 64K tier planning, automatic Vision unload, `WeakKeyDictionary` `TokenMaskCache` collision fix, Gemma 4 real `<|tool_call>`/`<tool_call|>` & thinking/EOS fixes, scheduler visual-cancel deadlock fix, Windows non-ASCII `--loop` path & 32 GB VRAM planning fixes, HTTP/1.1 `chunked` & 64 MiB body support, CLI positional `model_dir` & `SHA256SUMS.txt` verify, Linux `build/bin/libyskn.so` discovery, and **DeepSeek Harness 0.6.3** (Qwen4 support, `npm ci` `PATH`/space-path fixes, zero-telemetry plugin-manager disable & `web_search` strip, Windows sandbox workspace, proportional auto-compaction, and auto-expanding live thinking UI).
* **New in v0.6.2**:
  * **Qwen4-35B-A3B Day-0 Support (`yskn_qwen4.dll`, RTX 30 / 40 / 50 multi-arch)**: Adds a dedicated CUDA engine (`sm_86 / sm_89 / sm_120a`), unified `.yskn` container detection (`YQK4` magic; `.yq4` kept backward compatible), and four tiers ([yasakani-dev/Qwen4-35B-A3B-YASAKANI](https://huggingface.co/yasakani-dev/Qwen4-35B-A3B-YASAKANI)): Max-Quality 32 GB (`17.89 GiB`, 1M ctx + DFlash2 Q8 `24.49 GiB`), High-Quality 24 GB (`16.44 GiB`, 1M ctx + DFlash2 Q8 `23.05 GiB`), Quality 16 GB (`12.64 GiB`, 256K ctx), and Speed-Light 12 GB (`8.72 GiB`, 128K ctx). Offloads the Layer-1 PLE N-gram table to Host RAM (`qwen4.ple4` `9.84 GiB` / `qwen4.ple8` `19.07 GiB` / NVMe mmap, 0 GiB VRAM), uses 4-bit RotG4 KV (`5,760 B/tok`), and loads the Vision Tower (`qwen4_vision_q8.yskn`, `0.45 GiB` disk / `0.59 GiB` VRAM) only when images arrive (**0 GB VRAM when idle**). Measured on one RTX 5090: up to **952 tok/s** with `q4_dflash2_q8.yskn` (`0.43 GiB`) and 20-window quality verification (physical RTX 30 / 40 cards are not tested by the developer).
  * **Monochrome Black-and-White Browser UI Refresh (`quickstart/chat.html`)**: Clean monochrome workspace with Qwen4 4-profile & Host RAM PLE auto-planning while keeping all six existing models unchanged.
* **New in v0.6.1**:
  * **Full AMD Radeon RDNA 3 / RDNA 4 Engine Build (`-DYSKN_HIP=ON`)**: Promotes AMD support from standalone kernels to a complete runnable **`libyskn.so`** built directly via ROCm Clang/HIP (no NVIDIA CUDA Toolkit needed), targeting **RX 7900 XTX (`gfx1100`) / RX 9070 XT & Radeon AI PRO R9700 32 GB (`gfx1201`)** with verified Wave32 `v_wmma_f32_16x16x16_f16` & `v_dot4_i32_iu8`, automatic `rocm-smi` VRAM planning, and automatic `build_hip/bin/libyskn.so` discovery (ROCm 6.4.1 build & ISA audited; physical Radeon feedback welcome).
  * **Physical 2× V100 / 2-GPU TP=2 Fixes & `M >= 65` Sync Fix ([#41](https://github.com/yasakani-dev/yasakani/pull/41))**: Merges PR [#41](https://github.com/yasakani-dev/yasakani/pull/41) by `@kinoyu-ai` (physical 2× Tesla V100-SXM2-16GB cross-device CUDA events, Volta RotG4 `M=1..64` bit-exact width invariance, 2-GPU `visible_only()` & VRAM planning, `widecheck` status fix) and adds the missing `__syncthreads()` barrier in `src/q35_g6_volta.cuh` that caused non-determinism at `M >= 65` on AMD Wave32 / Volta.
  * **TP=2 Non-P2P Host-Fallback Turbo (Zero CPU Add / Zero CPU Sync)**: Eliminates single-threaded CPU reduction loops and ~390/step CPU stream syncs on heterogeneous/non-P2P 2-GPU rigs in both **Qwen3.8-27B** and **Inkling-2 Mini**—using zero-copy mapped host memory for decode/amax and 8-slice full-duplex pipelined DMA + GPU-side FP32 addition for prefill (`0`-ULP bit-exact; RTX 5090 forced-host A/B: 32K prefill `2,265 → 2,723 tok/s` exact FP32, or **`3,603 tok/s` (`+59%`)** with opt-in `YSKN_TP_HOST_BF16=1`, `selfcheck` PASS).
  * **Inkling-2 Mini OpenAI `tools` HTTP 500 Fix & Community Tidy-Up**: Fixes `ValueError: too many values to unpack` in `server.py` when recording prefix cache metadata on 3-tuple `Ink2Runner.prepare()` tool requests (both streaming and non-streaming), adds `--loop 2|3` VRAM accounting to `gpu.py`, adds GPU/Bug issue templates, updates `CONTRIBUTING.md`, and adds [GitHub Discussions](https://github.com/yasakani-dev/yasakani/discussions) links.
* **New in v0.6.0**:
  * **Faster Prompt Reading (Prefill Turbo) across RTX 30 / 40 / 50**: Up to **1.43×** faster end-to-end prompt reading on **Qwen3.8-27B** (`64K: 18.6 s → 13.0 s`, `8K: 5,311 → 6,965 tok/s` pure prefill on RTX 5090, `32/32` greedy match, zero decode slowdown) via 16-warp zero-reload GEMM, WY Chunkwise-64 TF32 GDN, and BF16 / ephemeral-FP8 FlashAttention-2 over the 4-bit RotG4 KV cache; **2.0–2.39×** faster on **Inkling-2 Mini** (`3,526 tok/s` at 2K, up to `4,930 tok/s` / `3.32×` in 2-plane mode) ([details](#what-060-changed) · [Prefill table](docs/MEASUREMENTS.md#prefill-speed-and-time-to-first-token-ttft)).
  * **2-GPU Tensor Parallelism (`TP=2`)**: Run **Qwen3.8-27B** or **Inkling-2 Mini** across 2 GPUs (`YSKN_DEVICES=0,1`), splitting weights and KV cache **50% / 50%** across both cards with bit-exact `int64` AllReduce on Qwen3.8 (`0.00e+00` logit diff for `M <= 64`, `selfcheck` PASS) and 100% token-exact execution on Inkling-2 Mini (verified on RTX 5090 via same-GPU, P2P, and Host fallback; physical 2-card hardware feedback welcome).
  * **NVIDIA V100 (`sm_70`, Volta) Native Support & AMD Radeon RDNA 3 / 4 Experimental HIP Kernels**: Adds native `sm_70` Tensor Core (`HMMA.884`) + `IDP.4A` paths for both Qwen3.8-27B and Inkling-2 Mini (source build with CUDA 12.x; real `sm_70` SASS verified at 0 B spills, virtual 1×V100 & 2×V100 `262K` `selfcheck` PASS on RTX 5090 via `YSKN_VOLTA_PATH=1`), plus an experimental **AMD RDNA 3 (`gfx1100`, RX 7900 XTX) & RDNA 4 (`gfx1201`, RX 9070 XT) HIP core kernel library** (`src/gpu_compat.hpp`, `src/hip/`, ROCm 6.4.1 `hipcc` verified 40/40 Wave32 kernels at 0 B spills; full host-runtime HIP integration is next).
* **New in v0.5.2**:
  * **Complete Zero-Terminal Browser GUI & Zero-Telemetry DeepSeek Harness (`START.cmd` / `./START.sh`)**, constrained structured outputs (`response_format: json_object | json_schema`, `tool_choice: "required"`), exact stop pruning, Linux `./START.sh`, 16 GB safety margin ([#37](https://github.com/yasakani-dev/yasakani/issues/37)), and Prometheus `/metrics` ([details](#what-052-changed)).
* **New in v0.5.0**: Unifies all three model families (**Qwen3.8-27B**, **Gemma 4 31B**, **Inkling-2 Mini**, including `--loop`, `--parallel N`, and Linux `-DYSKN_WITH_INK2=ON`) onto a zero-calibration 4-bit **RotG4** (Rotated Gaussian 4-Bit) KV cache—retiring KV8, KV5, Inkling-2 MXFP8, and Linux global BF16 KV ([details](#what-050-changed)).
* **New in v0.4.4**: Integrates **Looped Qwen3.8-27B (`LOOPthinking mode T=2 / T=3`)** into `yskn.dll` and the browser UI ([details](#what-044-changed)).
* **New in v0.4.0–v0.4.3**: Experimental **Gemma 4 31B Dense** ([0.4.3](#what-043-changed)), 16 GB / 24 GB auto-context & browser UI upgrade ([0.4.2](#what-042-changed)), 8.42 GB lightweight model for 12 GB cards ([0.4.1](#what-041-changed)), and multi-branch look-ahead tree, 2-to-64-row bit-exact width invariance, and pattern edit copy ([0.4.0](#what-040-changed)).

**[Download for Windows (v0.7.2)](https://github.com/yasakani-dev/yasakani/releases/download/v0.7.2/yasakani-quickstart-0.7.2.zip)** · [Release files & SHA-256](https://github.com/yasakani-dev/yasakani/releases/tag/v0.7.2) · [Discussions (Q&A & GPU chat)](https://github.com/yasakani-dev/yasakani/discussions) · [Compare eight engines](docs/MEASUREMENTS.md#thinking-off-the-table-of-the-readme-average-without-repetition-loops-etc-toks) · [Quantization & converters (Apache-2.0)](tools/convert/README.md) · [Watch an uncut code edit](https://github.com/yasakani-dev/yasakani/releases/download/v0.7.2/fast_live_uncut.mp4)

<a name="two-models"></a>
<a name="what-you-need"></a>
<a name="limits"></a>

## Models and hardware

![One RTX 5090, one request at a time, thinking off, --max-ctx 32768, median of 3 runs (v0.4.0–0.4.2 engine, prompt reading excluded). Max-quality (15.72 GB): 399 / 2,036 tok/s. Quality [recommended] (12.37 GB): 432 / 2,074 tok/s. Fastest (10.31 GB): 494 / 2,096 tok/s. Lightweight (8.42 GB): 521 / 2,116 tok/s.](docs/assets/hero-en.svg)

All speed figures above were measured on one RTX 5090, one request at a time, thinking off, `--max-ctx 32768`, median of 3 runs (generation tok/s, prompt reading excluded). JSONL edit changes one record out of 60 JSONL lines and returns the full file, where wide copy passes verify up to 64 copied tokens in a single model pass. Other GPUs are slower, and their speed or compatibility is not guaranteed.

### Six models to choose from

| # | Model | Main file | Target VRAM | Summary & Hugging Face |
|---:|---|---:|---|---|
| **1** | **Quality [Recommended]** | 12.37 GB | 24 GB+ | Best everyday balance of accuracy and speed ([Hugging Face](https://huggingface.co/yasakani-dev/Qwen3.8-27B-YASAKANI-quality)) |
| **2** | **Fastest** | 10.31 GB | 16 GB+ | Smaller file and higher speed for 16 GB+ RTX cards ([Hugging Face](https://huggingface.co/yasakani-dev/Qwen3.8-27B-YASAKANI-speed)) |
| **3** | **Max-quality** | 15.72 GB | 24 GB+ | 1 bit/weight higher than Quality throughout; closest to BF16 ([details](#max-quality-model) · [Hugging Face](https://huggingface.co/yasakani-dev/Qwen3.8-27B-YASAKANI-max-quality)) |
| **4** | **Lightweight** | 8.42 GB | 12 GB+ | Mixed 2/3/4-bit quantization built for 12 GB+ RTX cards ([details](#what-041-changed) · [Hugging Face](https://huggingface.co/yasakani-dev/Qwen3.8-27B-YASAKANI-light)) |
| **5** | **Inkling-2 Mini (exp.)** | 15.05 GB | 24 GB+ | Thinking Machines Lab MoE model; text + still images, one request at a time ([details](#inkling-2-mini) · [Hugging Face](https://huggingface.co/yasakani-dev/Inkling-2-Mini-YASAKANI-quality)) |
| **6** | **Gemma 4 31B (exp.)** | 12.64 GB | 24 GB+ | Google 31B Dense model (3-bit + 1.65 GB draft model, Apache-2.0); text only, one request at a time ([details](#gemma-4-31b) · [Hugging Face](https://huggingface.co/yasakani-dev/Gemma-4-31B-YASAKANI-3bit)) |

### GPU guide

| Your GPU | Supported models | Windows testing |
|---|---|---|
| RTX 5090 (32 GB) | All 6 models (quality, fastest, max-quality, lightweight, Inkling-2 Mini, Gemma 4 31B) | Tested by the developer |
| RTX 3090, 3090 Ti, or 4090 (24 GB) | All 6 models (since 0.5.0 RotG4: full `262K` Qwen3.8 quality & full `65K` Gemma 4; up to `212K` max-quality; user reports in [#24](https://github.com/yasakani-dev/yasakani/issues/24), [#29](https://github.com/yasakani-dev/yasakani/issues/29)) | Built for these cards; not tested or tuned by the developer |
| Listed RTX 40 and 50 series (16 GB) | Fastest or lightweight (since 0.5.0 RotG4: auto-context up to `65K` with draft head or `98K` without) | Built for these cards; not tested or tuned by the developer |
| Listed RTX 30, 40 and 50 series (12 GB) | Lightweight (8.42 GB; since 0.5.0 RotG4: up to `49K` auto-context on ~11.7 GiB free) | Built for these cards; simulated on RTX 5090 only |
| NVIDIA V100 16 GB / 32 GB (`sm_70`, Volta; 1× or 2× `TP=2`) | Qwen3.8-27B & Inkling-2 Mini (build from source with CUDA 12.x; `YSKN_DEVICES=0,1` splits VRAM 50/50 on 2×16 GB or 2×32 GB) | Physical 2× V100-SXM2-16GB verified by contributor (`@kinoyu-ai`, PR [#41](https://github.com/yasakani-dev/yasakani/pull/41)); developer verified CUDA 12.8 `sm_70` SASS + virtual `YSKN_VOLTA_PATH=1` on RTX 5090 |
| AMD Radeon RDNA 3 / 4 (`gfx1100` RX 7900 XTX, `gfx1201` RX 9070 XT / Radeon AI PRO R9700 32 GB) | Full engine runtime `libyskn.so` (`-DYSKN_HIP=ON`, Linux ROCm source build + `rocm-smi` VRAM planning) | ROCm 6.4.1 full `libyskn.so` build, 95 C ABI symbols, `v_wmma`/`v_dot4` ISA & 0 B spills verified; physical Radeon not tested by developer |

* **Per-GPU wide copy check (0.1.7+)**: On RTX 30, 40 and 50 cards, the first start verifies bit-exact agreement with 16-token passes and enables only the widths that speed up your card (user reports: 1.85–1.99× edit speedup on RTX 4090, 1.52–1.61× on RTX 3090 / 3090 Ti, 64-token width enabled on RTX 5060 Ti; [#24](https://github.com/yasakani-dev/yasakani/issues/24) · [how it works](docs/FAQ.md#wide-copy-passes-per-gpu)).
* **Fast prompt reading (0.2.0 / 0.3.4 / 0.6.0+)**: On by default on cards with 30,000 MiB+ VRAM, and also enabled on 22,000–30,000 MiB cards when `--max-ctx` leaves at least 1,800 MiB free ([#24](https://github.com/yasakani-dev/yasakani/issues/24), [#34](https://github.com/yasakani-dev/yasakani/pull/34) · [smaller cards](docs/FAQ.md#prompt-reading-smaller-cards)). 0.6.0 adds faster prefill kernels across RTX 30, 40 and 50 (plus ephemeral FP8 attention scratch on RTX 40/50 and NVFP4 MoE prefill on RTX 50).
* **Multi-GPU (`TP=2`), V100 & Linux**: Select one GPU with `--device N` ([#20](https://github.com/yasakani-dev/yasakani/issues/20)), or split **Qwen3.8-27B** / **Inkling-2 Mini** across 2 GPUs with `YSKN_DEVICES=0,1` (50/50 weight and KV split, P2P with automatic host fallback). Build for Linux or V100 (`sm_70`, CUDA 12.x) from source; experimental AMD RDNA 3/4 HIP core kernels live in `src/hip/`; Intel GPUs and macOS are not supported. [GPU list & requirements](docs/FAQ.md#which-gpus-which-systems) · [Build from source (Linux / V100 / HIP)](BUILDING.md#linux-building-from-source)

<a name="quick-start"></a>

## Quick start

You need 64-bit Windows 11, Python 3.10+, NVIDIA driver 580+, the Visual C++ 2015–2022 x64 runtime, and about 20 GB of free disk space.

1. Extract `yasakani-quickstart-0.7.2.zip` to a plain ASCII path such as `C:\yasakani` (or clone on Linux and run `./START.sh`).
2. Double-click **`START.cmd`** (or run `./START.sh` on Linux). The browser setup wizard opens immediately—review your GPU card, pick a model visually, and watch live resumable download progress & self-check badges without using terminal menus (`START.cmd --menu` keeps the classic terminal menu).
3. From the second run on, double-clicking `START.cmd` opens the browser workspace directly (`127.0.0.1` only).

### Inside the browser UI (upgraded in 0.5.2 with Zero-Terminal Setup & DeepSeek Harness)

* **Chat (`#chat`)**: Collapsible sidebar (search, pins, rename, folders/tags, JSON/JSONL/Markdown import & export), **conversation branching (`< 1/2 >`)**, zero-CDN offline syntax highlighting, Dark/Light/High-Contrast themes, structured JSON Schema UI, plus code/text/image attachments. On Qwen3.8 models, switch **LOOPthinking mode (`T=1` Standard 64L / `T=2` 80L / `T=3` 96L)** in one click (downloads and verifies the ~251 MB MIT adapter automatically on first use).
* **Diagnostics (`#diag`)**: Live VRAM meter & timeline sparkline, speculative acceptance ring, average `τ`, prompt cache hit ratio, 1-click diagnostics runner, prose & edit-copy speed benchmarks, and live `/metrics` viewer.
* **Agent & API (`#agent`)**: **1-click Zero-Telemetry DeepSeek Harness launcher** reusing the running local server (zero extra VRAM, 18 outbound telemetry/feedback/log-upload/account/cloud plugins disabled at boot), interactive Tool-Use Playground, and ready-to-copy snippets for Cursor / Cline / Roo Code, VS Code Continue, Claude Code, Python, and `curl`.
* **Setup (`#setup`) & Model drawer**: Hardware check cards, switch between installed models, click **Download & switch** to fetch and verify any compatible model, and check for updates without leaving the browser.

In terminal chat, type `/effort medium` for shorter thinking or `/think off` to disable thinking. [Manual installation](python/README.md#install) · [API guide](python/README.md#the-server)

**Automatic updates (0.1.7+)**: At startup (at most once an hour), `START.cmd` checks GitHub for a new release and shows an **Update** button when one is available—nothing changes until you confirm (**Check for updates** on the Model tab or `START.cmd --action update` checks immediately; `START.cmd --action rollback` restores the previous version; `--no-update-check` disables automatic checks). Downloaded models are kept as-is. [How updates work](docs/FAQ.md#how-does-the-update-work)

<a name="speed"></a>

## Speed and quality

<a name="what-060-changed"></a>

**What 0.6.0 changed** (Prefill Turbo across RTX 30/40/50, 2-GPU `TP=2`, NVIDIA V100 `sm_70` native support & AMD RDNA 3/4 experimental HIP kernels)

* **Prefill Turbo (faster cold prompt reading, zero decode regression, no model re-download)**:
  * **Qwen3.8-27B (`yskn.dll`)**: Adds 16-warp zero-reload GEMM (`src/q35_g6_fast.cuh`), WY Chunkwise-64 TF32 GDN (`src/q35_gdn_chunk.cuh`), and tiled FlashAttention-2 over the 4-bit RotG4 KV cache (`src/q35_atx_rotg4_fa2.cuh`, BF16 on RTX 30+ and ephemeral FP8 scratch on RTX 40/50 while keeping KV stored at 4-bit RotG4). Measured on one RTX 5090 (27B quality model): pure prefill rises from `4,722 → 5,841 tok/s` (`2K`, `1.24×`), `5,311 → 6,965 tok/s` (`8K`, `1.31×`), `4,531 → 6,153 tok/s` (`32K`, `1.36×`), and `3,787 → 5,251 tok/s` (`64K`, `1.39×`); end-to-end `specx` prompt reading reaches **1.31×–1.43×** (`64K: 18.58 s → 12.99 s`, `32/32` greedy match).
  * **Inkling-2 Mini (`yskn_inkling2.dll`)**: Adds wide auto-batching (`max_rows` up to `1024`), BF16 Tensor Core packed prefill GEMM and FlashAttention (`src/inkling2/ink2_packed_prefill.cuh`, `ink2_flash_tc.cuh`, RTX 30/40/50), and RTX 50 NVFP4 MoE prefill (`ink2_nvfp4.cu`). Measured on one RTX 5090: **2.04×–2.39×** faster by default (`2K: 1,509 → 3,526 tok/s`, `32K: 22.1 s → 10.8 s`, `32/32` greedy match at 2K/8K/32K), and up to **3.32×** (`4,930 tok/s`) with `YASAKANI_INK2_NVFP4_PLANES=2`.
* **2-GPU Tensor Parallelism (`TP=2`, `YSKN_DEVICES=0,1`)**:
  * **Qwen3.8-27B (`src/q35_tp.hpp`, `src/q35_tp.cu`, `yskn_open_tp`)**: Splits column/row projections and 4-bit RotG4 KV cache **50.0% / 50.0%** across two GPUs (`LNORD 7.87 GB → 3.93 + 3.93 GB`, `RotG4 KV 208 → 104 + 104 MiB`) using exact-sum `int64` AllReduce + `tp2_sync_amax` (P2P with automatic host fallback). Verified on RTX 5090 (`YSKN_DEVICES=0,0`, P2P & Host): `0.00e+00` bit-exact logit difference vs `TP=1` for `M <= 64`, `spec_generate64` `49/49` exact, and full `yasakani selfcheck` PASS.
  * **Inkling-2 Mini (`src/inkling2/ink2_engine.cpp`, `ink2_tp_info`)**: Splits weights and KV cache **50.0% / 50.0%** across two GPUs (`18.90 GB → 10.36 + 10.36 GB`, KV `751.3 → 375.7 MiB` per GPU). Verified 100% token-exact across all 5 test modes on RTX 5090 (`tp1`, `volta_tp1`, `tp2_samegpu`, `tp2_hostfallback`, `volta_tp2`).
* **NVIDIA V100 (`sm_70`, Volta) Native Support (Source Build with CUDA 12.x)**:
  * Adds native `sm_70` FP16 WMMA (`HMMA.884`), `IDP.4A` DP4A, and `volta_compat.cuh` kernels for both **Qwen3.8-27B** (`src/lnord_volta.cuh`, `src/q35_g6_volta.cuh`, `src/q35_atx_rotg4_volta.cuh`) and **Inkling-2 Mini** (`src/inkling2/ink2_volta.cuh`), plus `YSKN_VOLTA_PATH=1` for virtual testing on newer GPUs. Because CUDA 13 dropped `sm_70`, prebuilt Windows binaries ship for `sm_86 / sm_89 / sm_120`, while V100 builds cleanly from source with CUDA 12.x ([BUILDING.md](BUILDING.md#gpus)).
  * Verified with real CUDA 12.8 `sm_70` builds (Qwen3.8: 73/73 Volta & TP=2 kernels at **0 B spills**, `15,808 HMMA.884`, `5,120 IDP.4A`; Inkling-2: 17/17 kernels at **0 B spills**, `1,792 HMMA.884`) and live virtual 1×V100 & 2×V100 `selfcheck` PASS at `262,144` ctx on RTX 5090. Not yet tested on physical V100 hardware.
* **AMD Radeon RDNA 3 (`gfx1100`) & RDNA 4 (`gfx1201`) Experimental HIP Kernel Foundation (`src/gpu_compat.hpp`, `src/hip/`)**:
  * Publishes the portable GPU abstraction header and core Wave32 HIP kernels (`LNORD` WMMA/DP4A, `G6` fused GEMM, `RotG4` decode & FA2, exact `int64` `TP=2` AllReduce, Inkling-2 DP4A) built via `src/hip/build_hip.sh`. Verified with real ROCm 6.4.1 `hipcc` (40/40 Wave32 kernels at **0 B scratch spills**, LDS ≤ 53.5 KB on both `gfx1100` RX 7900 XTX and `gfx1201` RX 9070 XT, emitting `v_wmma_f32_16x16x16_f16` & `v_dot4_i32_iu8`) plus shared-source live math verification on RTX 5090. Full `engine35` host-runtime HIP wiring is planned for a follow-up release; physical Radeon hardware has not been tested yet.

<a name="what-052-changed"></a>

**What 0.5.2 changed** (Zero-Terminal Browser GUI, Zero-Telemetry DeepSeek Harness, structured outputs & Linux launcher)

* **Zero-Terminal Browser GUI & Zero-Telemetry DeepSeek Harness (`quickstart/chat.html` & `quickstart/quickstart.py`)**: Replaces console-only first-run prompting with an interactive browser setup wizard (`#setup`) showing GPU/driver/disk checks, visual 6-model cards with VRAM fit indicators, live resumable download progress (bytes, MB/s, ETA, cancel/resume), and check badges. Upgrades the workspace with collapsible conversation sidebar (search, pin, rename, folders/tags, JSON/JSONL/Markdown import & export), **branching conversation trees** (`< 1/2 >` on edited/regenerated turns), zero-CDN offline syntax highlighting, manual Dark/Light/High-Contrast themes, prompt presets, a **Diagnostics & Telemetry (`#diag`)** tab, and an **Agent & API (`#agent`)** tab featuring a **1-click Zero-Telemetry DeepSeek Harness launcher** (reuses the running server with zero extra VRAM, disables all 18 telemetry / analytics / feedback / session-log-upload / DeepSeek-account / cloud-search plugins plus environment-level telemetry opt-out, and stops automatically on exit). Unifies Qwen3.8 recurrent reasoning under **LOOPthinking mode (`T=1..3`)**. Backward-compatible `START_FILES` keeps 1-click browser self-update working from v0.5.0.
* **Constrained Structured Outputs & Tool Enforcement**: Implements `response_format` (`{"type": "json_object"}` and `{"type": "json_schema", ...}`) and strict `tool_choice: "required"` / named-function enforcement for both **Qwen3.8-27B** and **Gemma 4 31B** (zero overhead when off), plus exact stop-string early pruning (`completion_tokens` matches the truncated stop boundary).
* **Linux First-Class Quickstart, 16 GB Safety Margin, Prometheus `/metrics` & CI**: Adds root `./START.sh` + Linux support in `quickstart.py`, adds a POSIX 16 GB VRAM safety margin (`LINUX_EXTRA_MARGIN_MIB = 512`) for [#37](https://github.com/yasakani-dev/yasakani/issues/37), exposes `GET /metrics` (Prometheus text format) and conversation prefix cache stats, adds GitHub Actions CI (`tools/ci/github-actions-ci.yml`), and documents honest [Prefill / TTFT measurements](docs/MEASUREMENTS.md#prefill-speed-and-time-to-first-token-ttft). Engine binary `yskn.dll` is unchanged from v0.5.0.

<a name="what-050-changed"></a>

**What 0.5.0 changed** (unified 4-bit **RotG4** KV cache across all 3 model families—no model re-download)

* **One 4-bit KV cache (`RotG4`) everywhere**: Replaces Qwen3.8 KV8 / KV5, Gemma 4 global BF16 KV, Windows Inkling-2 MXFP8 KV, and Linux Inkling-2 global BF16 KV with **RotG4** (Rotated Gaussian 4-Bit: orthogonal Walsh-Hadamard rotation + zero-calibration 4-bit Lloyd-Max table + FP16 per-head scales, keeping the first sink tokens and recent local window in full precision). All existing downloaded `.yskn` model folders work unchanged (`kvq_u5.bin` is no longer needed and is safely ignored).
* **Major VRAM savings & auto-context expansion across every GPU tier**:
  * **Qwen3.8-27B (`17,408 B/tok` engine / `18,000 B/tok` auto-budget vs `36,000 B/tok` KV8)**: Full 262,144-token KV cache drops from **`8,320 MiB` → `4,430 MiB`** (`-46.8%`). On 24 GB cards (1 GB desktop), auto-context rises from `180K → full 262,144` (quality) and `98K → 212,992` (max-quality); on 16 GB cards, fastest rises to `65,536` with draft head or `98,304` without; on 12 GB cards, lightweight reaches up to `49,152`; on 32 GB cards, `--yarn2` fits the full **`524,288`** tokens for quality & max-quality, and `--parallel 4` auto-context reaches `131K–147K` (`--parallel 2`: full `262,144`). Verified on one RTX 5090 (Windows 11): `quality` & `light` `selfcheck` PASS (`3/3` + `2,206` positions bit-exact 64-vs-16), `--parallel 4` `selfcheck` PASS, `--loop 3` 7-point parity & SSE streaming PASS (`316.0 tok/s`), and `16K / 64K / 128K` quality VRAM `19,824 / 20,672 / 21,779 MiB` (`440.1 / 440.9 / 439.7 tok/s` long-prompt spec, `plain == spec` 100%).
  * **Gemma 4 31B (`22,016 B/tok` vs `81,920 B/tok` global BF16)**: Full 65,536-token KV cache drops to **`3.20 GB`**, unlocking full **`65,536`** auto-context on 24 GB cards as well as 32 GB cards. Verified on one RTX 5090: `selfcheck` PASS (`3/3` + `2,207` positions bit-exact), long >1.4K `RotG4` `f16 == f64` bit-exact (`100.0%` Top-1, `0.00085` mean `|dNLL|` vs BF16), `16K / 64K` VRAM `19,642 / 20,666 MiB` (`+1,024 MiB` for `+48K` ctx; `415.2 / 424.9 tok/s`).
  * **Inkling-2 Mini (`RotG4-128`, `9,216 B/pos` KV / `19,456 B/pos` with draft)**: Replaces 8-bit MXFP8 on Windows (`yskn_inkling2.dll`) and global BF16 on Linux (`libyskn.so` `-DYSKN_WITH_INK2=ON`). Verified on one RTX 5090: `ink2_selftest` 0/42 failures, `--fast off` exact `selfcheck` 3/3 PASS, `16K / 32K` VRAM `20,144 / 20,440 MiB` (`+296 MiB` for `+16K` ctx; `328.5 / 324.5 tok/s` spec, `1,511.9 tok/s` prefill), and Vision intact.

<a name="what-044-changed"></a>

**What 0.4.4 changed** (one-click Looped Qwen3.8-27B reasoning & clearer quantization/converter documentation)

* **Looped Qwen3.8-27B (`T=2 / T=3`) native in `yskn.dll` and the browser UI**: Integrates recurrent middle-layer passes from [jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen) (MIT license, ~251 MB adapter) with `</think>`-gated LoopCD-Hidden (default `ω=0.15` at `T=3`, active inside `<think>...</think>` only, CUDA-Graph safe) across all four Qwen3.8 models (`quality`, `fastest`, `max-quality`, `lightweight`). Switch in **one click** in the browser UI (auto-download + SHA-256 verification + saved setting), or via `START.cmd --loop 2|3` and `yasakani serve --loop 3` (default `T=1` output is bit-for-bit unchanged; `--parallel 2+` is incompatible with `--loop`).
* **Full 30-problem AIME 2025 benchmark (one RTX 5090, `temperature=1.0, top_p=0.95, top_k=20, max_new=16384`, one matched run per problem, helper draft model on)**:
  * **Quality model (`12.37 GB`)**: rose from **20/30 (`66.7%`, `702.8 s`)** at `T=1` to **21/30 (`70.0%`, `651.9 s`, `-19.1%` thinking tokens)** at `T=2` and **23/30 (`76.7%`, `+10.0 pt`, `23/23` completed answers correct)** at `T=3` (`ω=0.15`), beating the standard `T=1` max-quality model (`21/30`). Across the 19 common solved problems, thinking tokens fell by `-33.3%`, look-ahead acceptance rose from `4.96` to `6.13 tok/pass`, and wall time matched `T=1` (`1.01×`).
  * **Max-quality model (`15.72 GB`)**: rose from **21/30 (`70.0%`)** at `T=1` to **22/30 (`73.3%`)** at both `T=2` (`-13.1%` thinking tokens) and `T=3` (`-11.6%` thinking tokens).
* **Clearer quantization & converter navigation**: Updated `README.md`, `README.ja.md`, `tools/convert/README.md`, and `docs/FAQ*.md` so every Apache-2.0 converter (`yskn_convert.py`, `gemma4_convert.py`, `inkling2_convert.py`) and weight format (2–5 bit trellis quantization for Qwen3.8 & Gemma 4, not FP8) is linked from the top of the repository.

<a name="what-043-changed"></a>

**What 0.4.3 changed** (Gemma 4 31B Dense experimental support & cleanroom Linux Inkling-2 drafter tree)

* **Gemma 4 31B Dense (3-bit + helper draft model)**: Integrates [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) (Apache-2.0) in 3-bit format (`12.64 GB`) paired with a `1.65 GB` quantized helper draft model (reusing the target output head directly, saving `1.62 GB` download/VRAM) inside `yskn.dll`. On one RTX 5090 (`--max-ctx 32768`, greedy), `yasakani bench` averaged **286.2 tok/s** across the 4 built-in tasks (`explain 287.5`, `code 321.8`, `story 197.0`, `proof 338.4 tok/s`), used ~`20.9 GB` VRAM, and passed `yasakani selfcheck` (3 reference cases plus bit-exact 64-vs-16 consistency across 2,207 positions). Available as choice **6** in `START.cmd` (`--model gemma4`), via one-click **Download & switch** in the browser UI, and in `yasakani-harness-0.4.3.zip` (24 GB+ RTX cards; tested on RTX 5090 only).
* **Qwen3.8-27B compatibility preserved**: The rebuilt multi-arch `yskn.dll` (`sm_86 / sm_89 / sm_120`) passes Qwen3.8-27B `selfcheck` (quality & lightweight models, 2,206 positions bit-exact) and matches 0.4.2 greedy token output and throughput.
* **Linux `-DYSKN_WITH_INK2=ON` cleanroom drafter tree**: Replaces the drafter tree of the Linux source-built Inkling-2 engine with a cleanroom implementation, removes the old `__half2` expert kernels and screened output head, and removes the obsolete third-party MIT notice from `THIRD_PARTY_NOTICES.md` ([BUILDING.md](BUILDING.md#linux-inkling-2)).

<a name="what-042-changed"></a>

**What 0.4.2 changed** (16 GB / 24 GB auto-context fix, browser UI upgrade, 5-model browser agent)

* **Auto-context & `--parallel N` fix ([#37](https://github.com/yasakani-dev/yasakani/issues/37))**: Updates single-stream KV sizing in `gpu.py` and `quickstart.py` from `22,400 B/tok` (KV5) to `36,000 B/tok` to match 0.4.0's default row-scaled 8-bit KV cache (`YSKN_TB_CAP=0`). On an RTX 5080 (16 GB) with the fastest model, auto-context now picks `65,536` tokens (and omits `bdraft2_k8.shead` at `49,152`–`65,536` so it fits within VRAM, while keeping `shead` loaded at `--max-ctx 32768`). The 12 GB tight profile and `--parallel 2+` keep `22,400 B/tok` (KV5), `cli.py` automatically sets `YSKN_TB_CAP=1` when `--parallel >= 2`, and `engine.py` fixes an `AssertionError` introduced in 0.4.0 when a `serve --parallel N` stream returns to solo execution (`frontier=True`).
* **Browser UI & launcher upgrade**: Adds code/text file attachment and drag-and-drop, local chat auto-save and Markdown export, per-turn regenerate & edit, one-click **Download & switch** for compatible models, edit-copy speed testing, and Cursor / Cline / Continue snippets.
* **Updated browser agent (`yasakani-harness-0.4.2.zip`)**: Removes the obsolete 0.1.0 duplicate Python folder, runs directly on the quickstart `venv`, and supports all 5 models (`yskn.dll` and `yskn_inkling2.dll` are unchanged from 0.4.0 / 0.4.1).

<a name="what-041-changed"></a>

**What 0.4.1 changed** (new 8.42 GB lightweight model & automatic 12 GB VRAM profile)

Adds the **lightweight model (`8.42 GB`, `2.38 bpw` mixed 2/3/4-bit)** and an **automatic 12 GB VRAM profile** that trims scratch memory, skips `bdraft2_k8.shead`, and packs KV5 (`YSKN_TB_CAP=1`) on 11,500–14,999 MiB cards (verified on RTX 5090 under a simulated 12 GB budget at `16,384` ctx, peak delta `11.31 GiB`; untested on physical 12 GB hardware).

Same-condition RTX 5090 comparison across all four Qwen3.8-27B models and same-size 8.42 GB GGUFs (`yskn.dll` 0.4.0–0.4.2, `--max-ctx 32768`, 512 tokens greedy median of 3 runs, 20-window thinking-text KL over 20,460 positions vs BF16):

| Model / Engine | Weights | Target VRAM | Thinking KL↓ | Top-1↑ | PPL↓ | Thinking OFF (4 tasks) | Thinking ON (4 tasks) | Edits (JSONL / Code / Long JSONL) |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **YASAKANI max-quality** | 15.72 GB | 24GB+ | **0.0040** | **97.31%** | **2.0663** | 398.8 tok/s | 315.2 tok/s | 2,036.1 / 1,899.1 / 1,898.2 |
| **YASAKANI quality [rec.]** | 12.37 GB | 24GB+ | 0.0125 | 95.26% | 2.0685 | 431.7 tok/s | 353.6 tok/s | 2,074.3 / 1,926.2 / 1,928.4 |
| **YASAKANI fastest** | 10.31 GB | 16GB+ | 0.0307 | 93.06% | 2.0759 | 494.3 tok/s | **426.3 tok/s** | 2,095.9 / 1,969.8 / 1,943.4 |
| **YASAKANI lightweight** | **8.42 GB** | 12GB+ | **0.0741** *(KV5: 0.0739)* | **89.88%** | **2.1369** | **521.4 tok/s** | 387.9 tok/s | **2,115.8 / 1,881.5 / 1,874.7** |
| Unsloth `UD-IQ2_S` (`llama.cpp`+DFlash) | 8.42 GB | — | 0.0833 *(Q8: 0.0832)* | 89.12% | 2.1862 | 199.0 tok/s | 179.4 tok/s | 323.0 / 215.1 / 319.9 |
| GSQ-RCO `IQ2_XS` (`llama.cpp`+DFlash) | 8.42 GB | — | 0.1207 *(Q8: 0.1206)* | 87.39% | 2.2288 | 208.6 tok/s | 170.5 tok/s | 328.7 / 219.5 / 325.2 |

<a name="what-040-changed"></a>

**What 0.4.0 changed** (multi-branch look-ahead tree, bit-exact width invariance, pattern edit copy)

* **Multi-branch speculative look-ahead tree (ω mode, on by default)**: Verifies multi-depth branch candidates in parallel with exact Tensor Core MMA ancestor attention, preserving exact greedy output (`yasakani bench --n 256 --runs 3` on RTX 5090 quality model: `355.5 → 382.9 tok/s` [`+7.7%`]; 6-prompt Golden A/B: `299.7 → 310.1 tok/s` [`+3.5%`, 0 mismatches]; `YSKN_OMEGA=0` disables it).
* **Bit-exact width invariance & determinism**: Row-scaled 8-bit KV (`YSKN_TB_CAP=0`) matches 16-row reads with 0 argmax diffs and 0 NLL bit diffs across all 13 widths from 2 to 64 rows, and copy-loop width selection is deterministic (`det=1`).
* **Pattern edit copy (`src/edit_copy.hpp`)**: Learns 1- and 2-slot variable captures, field reordering, and affine integer progressions (±4), verified token-for-token by the model.

<a name="what-020-changed"></a>
<a name="what-014-changed"></a>

<details>
<summary>See 0.2.0 / 0.1.4 highlights and the 7-category comparison against 8 other engines</summary>

* **0.2.0 (faster prompt reading, edit reuse, max-quality model)**: First-read speed on RTX 5090 (quality model) rose from `4,248 → 5,153` (8K) and `3,774 → 4,647 input tok/s` (32K), and mid-prompt edits re-read from the last saved checkpoint 1.51–4.21× faster ([`docs/MEASUREMENTS.md`](docs/MEASUREMENTS.md#measurements-020)).
* **0.1.4 (64-token wide copy passes)**: Sped up code edit, JSONL edit, and long JSONL edit by 1.67–2.04× over 0.1.2 on RTX 5090 (`2,025 / 2,298 / 2,099 tok/s` fastest; `2,008 / 2,243 / 2,056 tok/s` quality). Run `yasakani bench` and `yasakani bench --edit` to measure on your own PC ([FAQ](docs/FAQ.md#how-do-i-measure-the-edit-speed-on-my-pc)).

**Seven-category comparison against eight engines (one stock RTX 5090 at 600 W, one request at a time, generation tok/s excluding prompt reading)**

The fastest model led all eight engines across all seven categories (three of the 12 public prompts where the fastest model hit a repetition loop or unrequested tool call are excluded under the shared rule).

**Thinking off** (mean of 2 runs per task; YASAKANI re-measured Nov 15 with v0.1.4):

| Engine | Code | Story | Translation | Structured | Code edit | JSONL edit | Long JSONL |
|---|---|---|---|---|---|---|---|
| **YASAKANI fastest model** | **512** | **195** | **479** | 882 | **2,025** | **2,298** | **1,214** |
| **YASAKANI quality model** | 468 | 172 | 464 | **892** | 2,008 | 2,243 | 1,115 |
| MegaCapybara 1.39 Tiny | 465 | 164 | 268 | 599 | 441 | 658 | 666 |
| mkyt v0.3.2 | 395 | 181 | 374 | 555 | 423 | 634 | 639 |
| ignis v0.9.6 | 330 | 167 | 298 | 439 | 331 | 510 | 514 |
| NInfer (November 2 build) | 264 | 123 | 257 | 386 | 295 | 443 | 438 |
| vLLM 0.31.0 | 290 | 148 | 261 | 354 | 241 | 426 | 431 |
| SGLang 0.5.22 | 252 | 129 | 246 | 371 | 430 | 466 | 451 |
| llama.cpp b11700 | 242 | 133 | 232 | 337 | 244 | 360 | 362 |
| TensorFold 0.6.6 | 181 | 104 | 172 | 405 | 383 | 408 | 261 |

**Thinking on** (fastest run per task averaged per category; YASAKANI 5 runs on Nov 8, others 2 runs):

| Engine | Code | Story | Translation | Structured | Code edit | JSONL edit | Long JSONL |
|---|---|---|---|---|---|---|---|
| **YASAKANI fastest model** | **337** | **287** | **497** | **536** | 667 | **1,108** | **704** |
| **YASAKANI quality model** | 299 | 242 | 428 | 480 | **743** | 1,053 | 634 |
| MegaCapybara 1.39 Tiny | 290 | 206 | 308 | 429 | 550 | 663 | 516 |
| mkyt v0.3.2 | 244 | 196 | 348 | 384 | 378 | 603 | 454 |
| ignis v0.9.6 | 211 | 130 | 276 | 277 | 278 | 485 | 327 |
| NInfer (November 2 build) | 172 | 140 | 258 | 263 | 263 | 404 | 322 |
| vLLM 0.31.0 | 131 | 112 | 197 | 195 | 187 | 369 | 253 |
| SGLang 0.5.22 | 157 | 124 | 206 | 230 | 257 | 402 | 282 |
| llama.cpp b11700 | 140 | 122 | 184 | 197 | 206 | 349 | 221 |
| TensorFold 0.6.6 | 134 | 79 | 167 | 183 | 439 | 360 | 268 |

[Measurement conditions & all-run averages](docs/MEASUREMENTS.md) · [Records & reproduction scripts](bench/README.md) · [Full release history](docs/RELEASE_NOTES.md)

</details>

<a name="one-edit-start-to-finish"></a>

* **One edit, start to finish**: In the uncut November 8 screen recording, the fastest model edited a Python file and returned the entire file **5.56 seconds** after the request was sent, matching the original behavior across 17,701 test inputs ([recording & verification package](bench/20261108/demo/)).

<a name="quality"></a>

* **Agreement with BF16 on thinking text (20 windows, 20,460 positions)**: As shown in the 0.4.1 table above, top-1 next-token agreement and KL divergence against BF16 are **97.31%** (KL `0.0040`) for max-quality, **95.26%** (KL `0.0125`) for quality, **93.06%** (KL `0.0307`) for fastest, and **89.88%** (KL `0.0741`) for lightweight. This measures closeness to the original model's distribution rather than downstream task accuracy. [13-configuration quality study](docs/MEASUREMENTS.md#quality-on-thinking-text) · [Measure it yourself](tools/quality/)

<a name="max-quality-model"></a>

* **Max-quality model**: Uses 5/4-bit body weights, a 5-bit output head, and 4-bit embeddings (15.72 GB), requiring a 24 GB+ card and YASAKANI 0.2.0+ (does not fit on 16 GB cards). It runs at roughly 0.8–0.9× the generation speed of the quality model. User report on RTX 3090 Ti: [#24](https://github.com/yasakani-dev/yasakani/issues/24) · [Measurements](docs/MEASUREMENTS.md#max-quality-model)

<a name="long-contexts"></a>

* **Long contexts & prefix reuse**: Contexts scale up to 262,144 tokens (524,288 with `--yarn2`), and follow-up questions on the same long document reuse the cached prefix (cutting time-to-first-token after a 229,376-token document from `116 s` to `0.37 s`). Since 0.5.0, all Qwen3.8 runs (single-stream, 12 GB profile, `--loop`, and `--parallel N`) use the unified zero-calibration 4-bit **RotG4** KV cache (`17,408 B/tok` engine / `18,000 B/tok` auto-budget; `4,430 MiB` at full 262,144 tokens). [Long-context measurements](docs/MEASUREMENTS.md#kv5-the-compressed-key-value-cache-with-the-fastest-model)

<a name="several-requests-at-once"></a>

## Several requests at once (experimental)

`yasakani serve --parallel N` serves up to `N` concurrent requests on one GPU (default `--parallel 1`). Since 0.5.0, `--parallel N` shares the same unified 4-bit **RotG4** KV cache (`18,000 B/tok`, `336 MiB`/slot).

```bat
yasakani serve --model-dir D:\models\qwen38-quality --parallel 4
```

* **Limits**: Experimental (tested on RTX 5090 only). Copy-heavy edits run slower under batching (0.42–0.59× single-stream), while the 12 public prompts reached 1.1–6.6× aggregate throughput at 16 concurrent requests (fastest model, thinking off). Prompt reading and image encoding pause other slots, per-slot context shrinks with `N`, and unseeded requests depend on arrival order. [FAQ & measurements](docs/FAQ.md#several-requests-at-once-experimental)

<a name="inkling-2-mini"></a>

## Inkling-2 Mini (experimental, 24 GB+)

YASAKANI runs [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (26.4B-weight MoE, Apache-2.0 with the [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/)) through a second library in the engine archive, `yskn_inkling2.dll`.

* **Quickest setup**: Pick **5** in `START.cmd` (`START.cmd --model inkling2`), or click **Download & switch** on the Model tab of the browser UI. It downloads and verifies our converted folder ([Inkling-2-Mini-YASAKANI-quality](https://huggingface.co/yasakani-dev/Inkling-2-Mini-YASAKANI-quality), ~15.9 GB including `inkling_2_mini_vision.yskn`).
* **Capabilities & limits**: Supports still images since 0.3.5 (PNG, JPEG, WebP, GIF, BMP, TIFF via the browser **Image** button, `chat --image`, or OpenAI `data:` URIs), tool calling in `yasakani serve`, and lossless speculative drafting (`--draft auto`). Runs **one request at a time** on **24 GB+ RTX cards** (no `--parallel` or `bench --edit`).

<a name="inkling-2-mini-033"></a>

* **Fast path (0.3.3 / 0.3.4+, upgraded to 4-bit RotG4-128 in 0.5.0, default `--fast auto`)**: Uses a zero-calibration 4-bit **RotG4-128** full-attention KV cache (`9,216 B/pos`, replacing 8-bit MXFP8) and tiled Flash-GQA / Split-K kernels on RTX 30, 40 and 50 cards (plus 4-bit NVFP4 Tensor Core expert prompt passes on RTX 50). On one RTX 5090 (0.5.0 `--scheme quality`, greedy), `16K / 32K` VRAM was `20,144 / 20,440 MiB` (`+296 MiB` delta, `1,511.9 tok/s` prefill, `324.5 tok/s` spec at 32K); earlier 0.3.3–0.4.4 MXFP8 reference numbers were `1,826 / 1,755 / 1,377 tok/s` (4K / 32K / 128K prefill) and `268 / 351 / 183 / 132 tok/s` (`--fast off` still restores bit-identical 0.3.2 execution; `--copy auto` enables experimental edit copy). User report on RTX 3090 Ti: [#29](https://github.com/yasakani-dev/yasakani/issues/29).

<details>
<summary>Manual download & conversion commands for Inkling-2 Mini</summary>

Run `yasakani_env.cmd` inside a quickstart folder to put `hf`, `python`, and `yasakani` on `PATH`. To download our converted copy manually:

```bat
hf download yasakani-dev/Inkling-2-Mini-YASAKANI-quality --local-dir D:\models\inkling2-mini-quality
yasakani verify --model-dir D:\models\inkling2-mini-quality
START.cmd --model-dir D:\models\inkling2-mini-quality
```

To convert the upstream weights yourself (`--scheme quality` builds the 15.05 GB packed weights; `--vision` writes the vision file):

```bat
cd /d C:\yasakani
yasakani_env.cmd
hf download thinkingmachines/Inkling-2-Mini --revision ed40e7da625f594fc9c4990f5f66be24873c22d7 --local-dir D:\models\Inkling-2-Mini-hf
python C:\src\yasakani\tools\convert\inkling2_convert.py --source D:\models\Inkling-2-Mini-hf --out D:\models\inkling2-mini-quality --scheme quality --vision
yasakani verify --model-dir D:\models\inkling2-mini-quality
yasakani selfcheck --model-dir D:\models\inkling2-mini-quality
START.cmd --model-dir D:\models\inkling2-mini-quality
```

For Linux source builds (both `-DYSKN_WITH_INK2=ON` in [#28](https://github.com/yasakani-dev/yasakani/pull/28), [#30](https://github.com/yasakani-dev/yasakani/pull/30), [#32](https://github.com/yasakani-dev/yasakani/pull/32) and `build_linux.sh` in [#33](https://github.com/yasakani-dev/yasakani/pull/33)), see [BUILDING.md](BUILDING.md#linux-inkling-2). [FAQ](docs/FAQ.md#inkling-2-mini) · [CLI & server options](python/README.md#inkling-2-mini-experimental)

</details>

<a name="gemma-4-31b"></a>

## Gemma 4 31B (experimental, 24 GB+)

YASAKANI runs [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) (31B Dense, Apache-2.0) paired with a quantized helper draft model directly inside `yskn.dll` (and `libyskn.so` on Linux).

* **Quickest setup**: Pick **6** in `START.cmd` (`START.cmd --model gemma4`), or click **Download & switch** on the Model tab of the browser UI. It downloads and verifies our converted folder ([Gemma-4-31B-YASAKANI-3bit](https://huggingface.co/yasakani-dev/Gemma-4-31B-YASAKANI-3bit), ~14.3 GB total).
* **Capabilities & limits**: Supports thinking generation (`reasoning_content` separation), wide copy passes up to 64 rows (`widecheck`), `yasakani selfcheck`, and `yasakani serve` streaming. Text only, **one request at a time** (no `--parallel` or `--yarn2`), targeting **24 GB+ RTX cards** (since 0.5.0 RotG4 global KV: `22,016 B/tok`, `3.20 GB` KV at 65K, auto-context up to full `65,536` on both 24 GB and 32 GB cards; tested on RTX 5090 only).
* **Quantization & self-conversion**: The format, CUDA search kernels, and converter are all open source under Apache-2.0 ([`tools/convert/gemma4_convert.py`](tools/convert/gemma4_convert.py) · [Converter guide](tools/convert/README.md#gemma-4-31b) · [File format](docs/FORMAT.md)). The Gemma 4 engine runs YASAKANI's 2–5 bit trellis format (not FP8 weights); besides the released 3-bit (`--bits 6`), `gemma4_convert.py` accepts `--bits 8` (4-bit) and `--bits 10` (5-bit) (4/5-bit conversion and runtime are untested).

<details>
<summary>Manual download & conversion commands for Gemma 4 31B</summary>

```bat
hf download yasakani-dev/Gemma-4-31B-YASAKANI-3bit --local-dir D:\models\gemma4-31b-3bit
yasakani verify --model-dir D:\models\gemma4-31b-3bit
yasakani selfcheck --model-dir D:\models\gemma4-31b-3bit
START.cmd --model-dir D:\models\gemma4-31b-3bit
```

To convert the upstream weights yourself, use [`tools/convert/gemma4_convert.py`](tools/convert/gemma4_convert.py) (see [tools/convert/README.md](tools/convert/README.md#gemma-4-31b)).

</details>

<a name="convert-yourself"></a>

## Convert & quantize models yourself (Apache-2.0)

Every quantization method, file specification, CUDA trellis search kernel, and conversion script behind our released packs is published in this repository ([Converter guide](tools/convert/README.md) · [Technical notes](docs/TECHNOLOGY.md) · [File format](docs/FORMAT.md)).

| Model family | Converter in this repo | Weight format supported by engine |
|---|---|---|
| **Qwen3.8-27B** | [`tools/convert/yskn_convert.py`](tools/convert/yskn_convert.py) + [`trellis_search.cu`](tools/convert/native/trellis_search.cu) | 2/3/4/5-bit trellis quantization (`K=4/6/8/10`; not FP8) |
| **Gemma 4 31B** | [`tools/convert/gemma4_convert.py`](tools/convert/gemma4_convert.py) + [`trellis_search.cu`](tools/convert/native/trellis_search.cu) | 2/3/4/5-bit trellis quantization (`K=4/6/8/10`; 3-bit released; not FP8) |
| **Inkling-2 Mini** | [`tools/convert/inkling2_convert.py`](tools/convert/inkling2_convert.py) + [`inkling2_quant.py`](tools/convert/inkling2_quant.py) | Upstream published weights or NVFP4 + MXFP8 (`--scheme quality`) |

## Community conversions

Third-party conversions built with [`tools/convert/`](tools/convert/) (**not verified or maintained by this project**; maintained by their respective authors):

* **Arete-27B** (by [@audreyt](https://github.com/audreyt)): [NousResearch/Arete-27B](https://huggingface.co/NousResearch/Arete-27B) converted with the quality model's settings ([audreyt/Arete-27B-YASAKANI-quality](https://huggingface.co/audreyt/Arete-27B-YASAKANI-quality/tree/659effbdf9dc103fcc053e3da7858bcff7f14cc9), rev `659effb`, KL `0.0116` / top-1 `95.64%`).
* **Arete-27B-pi** (by [@audreyt](https://github.com/audreyt)): Arete-27B merged with the harness-hub pi coding adapter ([audreyt/Arete-27B-pi-YASAKANI-quality](https://huggingface.com/audreyt/Arete-27B-pi-YASAKANI-quality/tree/7a0670eaa25753ed82aa1e31f1d943d6ff582be0), rev `7a0670e`, [#23](https://github.com/yasakani-dev/yasakani/pull/23), KL `0.01127` / top-1 `95.57%`).

<a name="how-it-works-briefly"></a>
<a name="documentation-and-contributions"></a>

## Repository layout and documentation

YASAKANI co-designs its weight format and CUDA kernels so that, on edits, the main model verifies whole copied spans (up to 64 tokens per pass) instead of decoding unchanged lines one token at a time.

| Folder | Contents |
|---|---|
| [`quickstart/`](quickstart/) | One-click Windows launcher (`START.cmd`, `quickstart.py`) and offline browser UI (`chat.html`) |
| [`python/`](python/) | CLI (`chat`, `serve`, `bench`, `selfcheck`, `verify`, `info`) and OpenAI-compatible server ([python/README.md](python/README.md)) |
| [`src/`](src/), [`include/`](include/) | C++ / CUDA inference engines (`yskn.dll` and `src/inkling2/` for `yskn_inkling2.dll`; [BUILDING.md](BUILDING.md)) |
| [`harness/`](harness/) | Optional browser coding agent launcher integrating DeepSeek Harness across all 6 models |
| [`tools/`](tools/) | Standalone `.yskn` decoder, converters (`convert/`), and quality/speed reproduction tools ([tools/README.md](tools/README.md)) |
| [`docs/`](docs/) | [Technical notes](docs/TECHNOLOGY.md) · [File format](docs/FORMAT.md) · [Measurements](docs/MEASUREMENTS.md) · [FAQ](docs/FAQ.md) · [Release history](docs/RELEASE_NOTES.md) |
| [`bench/`](bench/) | Raw benchmark logs, verification artifacts, and scripts behind the published tables ([bench/README.md](bench/README.md)) |

<a name="use-it-as-an-agent"></a>

* **Use it as an agent**: Connect Cursor, Cline, Roo Code, or Continue directly using the snippets on the browser UI's **API** tab, or unpack `yasakani-harness-0.4.3.zip` from the release page to launch an offline browser coding agent (supports all 6 models including 12 GB+ lightweight, Inkling-2 Mini, and Gemma 4 31B; [Agent setup](harness/HARNESS_README.txt) · [Contribute](CONTRIBUTING.md)).

<a name="support"></a>

## Support and license

Developed independently in Japan. Backer support funds test hardware (24 GB, 16 GB, and 12 GB RTX cards) and official Linux packaging; backers who opt in are credited in the repository and startup credits. [CAMPFIRE (Japan)](https://camp-fire.jp/projects/992233/view) · [GitHub Sponsors](https://github.com/sponsors/yasakani-dev)

<a name="license"></a>

Released under Apache License 2.0. [License](LICENSE) · [Copyright notices](NOTICE) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Release history and contributors](docs/RELEASE_NOTES.md)
