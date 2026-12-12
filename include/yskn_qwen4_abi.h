// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// YASAKANI Qwen4-35B-A3B C ABI Proposal (`yskn_qwen4.dll` / `yskn.dll` extension).
// Designed to wrap `yskn_q4::EngineQwen4` (`work/engine/engine_qwen4.hpp`) with a
// stable, pure-C99 binary interface consumable from Python `ctypes`, C, C++, or Rust.
#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(YSKN_Q4_BUILD) || defined(YSKN_BUILD)
#    define YSKN_Q4_API __declspec(dllexport)
#  else
#    define YSKN_Q4_API __declspec(dllimport)
#  endif
#else
#  define YSKN_Q4_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define YSKN_Q4_ABI_VERSION          1
#define YSKN_Q4_VOCAB_SIZE           248320
#define YSKN_Q4_HIDDEN_SIZE          2048
#define YSKN_Q4_NUM_LAYERS           40
#define YSKN_Q4_MAX_NATIVE_CTX       1048576

/* Per-token KV + Indexer cache footprint (10 QSA layers, 2 KV heads, head_dim=256). */
#define YSKN_Q4_ROTG4_KV_BYTES_TOK   5440   /* 10L * 2(K,V) * 2H * (128B payload + 8B scale) */
#define YSKN_Q4_FP8_IDX_BYTES_TOK    320    /* 10L * 1H * 128B / 4-tok pool */
#define YSKN_Q4_ROTG4_TOTAL_BYTES    5760   /* 5440 + 320 */
#define YSKN_Q4_BF16_KV_BYTES_TOK    20480  /* 10L * 2(K,V) * 2H * 256 * 2B */
#define YSKN_Q4_BF16_IDX_BYTES_TOK   640    /* 10L * 1H * 128 * 2B / 4-tok pool */
#define YSKN_Q4_BF16_TOTAL_BYTES     21120  /* 20480 + 640 */

/* O(1) context-independent recurrent state: 30L GDN FP32 S (60.00 MiB) + 30L GDN conv (1.41 MiB) + 1L PLE conv (0.14 MiB). */
#define YSKN_Q4_FIXED_STATE_BYTES    64536576ULL  /* 61.55 MiB */

/* Status codes returned by all `int32_t` API functions (0 = success, < 0 = error). */
typedef enum yskn_q4_status {
  YSKN_Q4_OK              =  0,
  YSKN_Q4_ERR_INVALID_ARG = -1,
  YSKN_Q4_ERR_IO          = -2,
  YSKN_Q4_ERR_FORMAT      = -3,
  YSKN_Q4_ERR_OOM_VRAM    = -4,
  YSKN_Q4_ERR_OOM_HOST    = -5,
  YSKN_Q4_ERR_CUDA        = -6,
  YSKN_Q4_ERR_CTX_FULL    = -7,
  YSKN_Q4_ERR_CANCELLED   = -8,
  YSKN_Q4_ERR_UNSUPPORTED = -9,
  YSKN_Q4_ERR_INTERNAL    = -10
} yskn_q4_status;

/* KV cache representation for the 10 QSA full-attention layers. */
typedef enum yskn_q4_kv_mode {
  YSKN_Q4_KV_ROTG4 = 0,  /* 4-bit RotG4 KV (5,440 B/tok) + FP8 Indexer (320 B/tok) = 5,760 B/tok */
  YSKN_Q4_KV_BF16  = 1   /* Exact BF16 KV (20,480 B/tok) + BF16 Indexer (640 B/tok) = 21,120 B/tok */
} yskn_q4_kv_mode;

/* Layer-1 20.5B PLE N-gram table storage tier (0 GiB GPU VRAM in modes 1..3). */
typedef enum yskn_q4_ple_mode {
  YSKN_Q4_PLE_AUTO       = 0,  /* Engine picks best mode from available Host RAM */
  YSKN_Q4_PLE_FP8_PINNED = 1,  /* 19.07 GiB FP8-E4M3 Pinned Mapped Host RAM (default >= 32 GB RAM) */
  YSKN_Q4_PLE_Q4_PINNED  = 2,  /*  9.83 GiB Q4_0 per-128-dim row Pinned Host RAM (16-32 GB RAM) */
  YSKN_Q4_PLE_MMAP       = 3,  /* NVMe sparse file mmap via OS page cache (~1-2 GiB resident RAM) */
  YSKN_Q4_PLE_VRAM       = 4   /* Future: GPU-resident PLE on >= 64 GB VRAM systems */
} yskn_q4_ple_mode_t;

/* Speculative decoding drafter backend. */
typedef enum yskn_q4_draft_mode {
  YSKN_Q4_DRAFT_NONE    = 0,
  YSKN_Q4_DRAFT_DFLASH2 = 1,  /* External 5-layer DFlash2 block drafter (block_size=8) */
  YSKN_Q4_DRAFT_MTP     = 2   /* Native checkpoint 1-layer NextN MTP */
} yskn_q4_draft_mode;

/* Opaque engine handle. Single-request serialized; `yskn_q4_cancel` is thread-safe. */
typedef struct yskn_q4_engine yskn_q4_engine;

/* Engine creation parameters (naturally 8-byte aligned, zero implicit padding, 56 bytes). */
typedef struct yskn_q4_create_params {
  uint32_t    struct_size; /* Must be sizeof(yskn_q4_create_params) */
  int32_t     flags;       /* Reserved bitmask (0) */
  const char* yq4_path;    /* UTF-8 path to `.yq4` weights container */
  const char* ple_path;    /* UTF-8 path to `.ple8` / `.ple4` PLE sidecar */
  const char* draft_path;  /* Optional UTF-8 path to DFlash2 / MTP weights (NULL = none) */
  int32_t     max_ctx;     /* Context capacity in tokens (e.g. 32768..1048576) */
  int32_t     device;      /* CUDA device ordinal (default 0) */
  int32_t     kv_mode;     /* yskn_q4_kv_mode (0 = RotG4, 1 = BF16) */
  int32_t     ple_mode;    /* yskn_q4_ple_mode (0 = auto, 1 = FP8 pinned, 2 = Q4 pinned, 3 = mmap) */
  int32_t     draft_mode;  /* yskn_q4_draft_mode (0 = none, 1 = DFlash2, 2 = MTP) */
  int32_t     use_graph;   /* 1 = enable CUDA Graph for T=1 decode, 0 = eager */
} yskn_q4_create_params;

/* Per-layer hidden checksum matching `yskn_q4::LayerChecksum` (28 bytes). */
typedef struct yskn_q4_layer_checksum {
  int32_t layer;
  float   rms;
  float   sum;
  float   head4[4];
} yskn_q4_layer_checksum;

/* Output counters for one speculative `yskn_q4_step_draft` round (16 bytes). */
typedef struct yskn_q4_draft_out {
  int32_t n_tokens;    /* Total committed/emitted tokens written to out_tokens (>= 1 on success) */
  int32_t n_drafted;   /* Draft tokens proposed during this round */
  int32_t n_accepted;  /* Draft tokens verified & accepted */
  int32_t stopped;     /* 1 if a token in stop_ids was hit, else 0 */
} yskn_q4_draft_out;

/* Runtime telemetry & geometry snapshot (naturally 8-byte aligned, 64 bytes). */
typedef struct yskn_q4_info {
  uint32_t struct_size;       /* Must be sizeof(yskn_q4_info) */
  int32_t  abi_version;       /* YSKN_Q4_ABI_VERSION */
  int32_t  vocab_size;        /* 248320 */
  int32_t  hidden_size;       /* 2048 */
  int32_t  num_layers;        /* 40 */
  int32_t  max_ctx;           /* Allocated context capacity */
  int32_t  kv_mode;           /* Active yskn_q4_kv_mode */
  int32_t  ple_mode;          /* Active yskn_q4_ple_mode (resolved if AUTO was requested) */
  int32_t  draft_mode;        /* Active yskn_q4_draft_mode */
  int32_t  draft_block_size;  /* 8 for DFlash2, 1..4 for MTP, 0 when disabled */
  uint64_t vram_bytes;        /* Allocated GPU VRAM bytes */
  uint64_t host_ple_bytes;    /* Allocated Pinned/Mapped Host RAM bytes for PLE table */
  uint64_t fixed_state_bytes; /* Fixed GDN + PLE conv state bytes (~61.55 MiB) */
} yskn_q4_info;

/* ---- Core lifecycle & inference API ----------------------------------------------------------------------------- */

/* Create and load a Qwen4-35B-A3B engine instance. Returns NULL on error (see `yskn_q4_last_error()`). */
YSKN_Q4_API yskn_q4_engine* yskn_q4_create(const yskn_q4_create_params* params);

/* Destroy an engine instance and release all GPU VRAM and pinned Host RAM. Safe to call with NULL. */
YSKN_Q4_API void            yskn_q4_free(yskn_q4_engine* e);

/* Reset all recurrent states (30L GDN S/conv, Layer-1 PLE conv/ngram_ctx2) and QSA KV/Indexer cursors to pos=0. */
YSKN_Q4_API int32_t         yskn_q4_reset(yskn_q4_engine* e);

/* Prefill `n_ids` tokens from current position (chunked internally up to kTmax=64).
   Writes greedy argmax next token to `*out_next_tok` (if non-NULL) and leaves last-token logits available via
   `yskn_q4_get_logits`. Note: `*out_next_tok` is NOT yet fed into the engine state. */
YSKN_Q4_API int32_t         yskn_q4_prefill(yskn_q4_engine* e,
                                            const int32_t* ids,
                                            int32_t n_ids,
                                            int32_t* out_next_tok);

/* Optional decision prefill. Call reset before and after use. Writes host float32
   [n_ids,2048] final states and [n_options,2048] output rows (0 < n_options <= n_ids).
   Does not produce next-token logits. */
YSKN_Q4_API int32_t yskn_q4_clef_features(yskn_q4_engine* e, const int32_t* ids, int32_t n_ids,
                                          const int32_t* options, int32_t n_options,
                                          float* hidden, float* lexical);

/* Advance the engine by 1 token (`tok_id`), optionally launching CUDA Graph (`use_graph != 0`).
   Writes greedy argmax next token to `*out_next_tok` (if non-NULL) and updates logits buffer. */
YSKN_Q4_API int32_t         yskn_q4_step(yskn_q4_engine* e,
                                         int32_t tok_id,
                                         int32_t use_graph,
                                         int32_t* out_next_tok);

/* Run one speculative decoding round (DFlash2 block verification or Native MTP) starting from `frontier_tok`.
   Feeds `frontier_tok` + up to `max_draft` drafted tokens, commits accepted tokens (never committing a stop token),
   writes emitted tokens into `out_tokens[0..out_info->n_tokens)` (at most `max_out`), and fills `out_info`.
   When no drafter is loaded, cleanly falls back to a 1-token step (`n_drafted=0, n_accepted=0, n_tokens=1`). */
YSKN_Q4_API int32_t         yskn_q4_step_draft(yskn_q4_engine* e,
                                               int32_t frontier_tok,
                                               int32_t max_draft,
                                               const int32_t* stop_ids,
                                               int32_t n_stop_ids,
                                               int32_t* out_tokens,
                                               int32_t max_out,
                                               yskn_q4_draft_out* out_info);

/* Copy the last-computed FP32 vocabulary logits `[vocab_size]` into caller-owned buffer `out_logits`. */
YSKN_Q4_API int32_t         yskn_q4_get_logits(yskn_q4_engine* e,
                                               float* out_logits,
                                               int32_t vocab_size);

/* Offline/startup parity self-check: resets engine, prefills `prompt_ids[0..n_prompt)`, collects up to `max_chks`
   layer checksums into `out_chks` (writing actual count to `*out_n_chks`), then runs greedy decode for `n_steps`
   tokens into `out_gen_ids[0..n_steps)` (where `out_gen_ids[0]` is the prefill prediction). */
YSKN_Q4_API int32_t         yskn_q4_selfcheck(yskn_q4_engine* e,
                                              const int32_t* prompt_ids,
                                              int32_t n_prompt,
                                              int32_t n_steps,
                                              int32_t* out_gen_ids,
                                              yskn_q4_layer_checksum* out_chks,
                                              int32_t max_chks,
                                              int32_t* out_n_chks);

/* Return per-token KV + Indexer cache bytes for this engine (5,760 for RotG4+FP8 Idx; 21,120 for BF16).
   When `e == NULL`, returns the default RotG4 footprint (`YSKN_Q4_ROTG4_TOTAL_BYTES = 5760`). */
YSKN_Q4_API int64_t         yskn_q4_kv_bytes_per_tok(const yskn_q4_engine* e);

/* Return the active PLE storage mode (`yskn_q4_ple_mode`: 1=FP8 pinned, 2=Q4 pinned, 3=mmap, 4=VRAM). */
YSKN_Q4_API int32_t         yskn_q4_ple_mode(const yskn_q4_engine* e);

/* ---- Auxiliary inspection, cancellation & optional rollback/sampling exports ------------------------------------ */

YSKN_Q4_API int32_t         yskn_q4_position(const yskn_q4_engine* e);
YSKN_Q4_API int32_t         yskn_q4_vocab_size(const yskn_q4_engine* e);
YSKN_Q4_API int32_t         yskn_q4_info_get(const yskn_q4_engine* e, yskn_q4_info* out_info);

/* Thread-safe request to abort an in-flight prefill/step_draft at the next chunk boundary. */
YSKN_Q4_API int32_t         yskn_q4_cancel(yskn_q4_engine* e);

/* Optional: roll back QSA KV + recurrent state snapshots to `new_pos <= current_pos`.
   Returns `YSKN_Q4_ERR_UNSUPPORTED` when snapshot rollback is not available for `new_pos`. */
YSKN_Q4_API int32_t         yskn_q4_truncate(yskn_q4_engine* e, int32_t new_pos);

/* Optional: configure native device-side sampling for `yskn_q4_step_draft` (temperature <= 0 selects greedy). */
YSKN_Q4_API int32_t         yskn_q4_set_sampling(yskn_q4_engine* e,
                                                 float temperature,
                                                 float top_p,
                                                 int32_t top_k,
                                                 float min_p,
                                                 uint64_t seed);

/* Optional: save the whole conversation state (recurrent GDN S + conv, PLE context, QSA KV rows [0,pos) + sinks + ring +
   indexer, drafter rings, last logits, and the host state of the hybrid n-gram lookup: token history, table size, stats,
   guards; with Looped-Qwen4 also the GDN / QSA state of the extra passes and the committed <think> flag) to host memory
   and restore it bit for bit (the conversation cache, --conv-cache-mib).
   The blob is versioned ("YQ4S" v3; v1 / v2 blobs are refused), carries the engine settings (loop passes, core, think-only
   and the LoopCD omega included: a blob saved with another omega is refused), a per-load instance id and a CRC32C, and only
   serves the engine instance (load) that wrote it.
   - state_version: the blob version this library writes (3).  Absent in libraries before v3, whose blob does not carry the
     Looped-Qwen4 state (callers keep the cache off with --loop T > 1 then).
   - state_bytes: bytes `state_save` writes at the current position (`YSKN_Q4_ERR_INVALID_ARG` at position 0).
   - state_save: writes them into `host` (pinned memory recommended: see yskn_q4_host_pinned); the engine keeps its state.
     Refused while multimodal (3D MRoPE) state is live.
   - state_restore: validates the whole blob BEFORE writing anything: a refused blob (`YSKN_Q4_ERR_FORMAT`) leaves the live
     state untouched.  A CUDA failure part way resets the engine (position 0) and returns the error.  CUDA graphs stay valid
     (the same device addresses are written). */
YSKN_Q4_API int32_t         yskn_q4_state_version(void);
YSKN_Q4_API int32_t         yskn_q4_state_bytes(const yskn_q4_engine* e, uint64_t* out_n);
YSKN_Q4_API int32_t         yskn_q4_state_save(yskn_q4_engine* e, void* host, uint64_t cap, uint64_t* out_n);
YSKN_Q4_API int32_t         yskn_q4_state_restore(yskn_q4_engine* e, const void* host, uint64_t n);

/* Optional: page-locked host memory for state blobs (DMA copies). */
YSKN_Q4_API int32_t         yskn_q4_host_pinned(uint64_t bytes, void** out);
YSKN_Q4_API int32_t         yskn_q4_host_pinned_free(void* p);

/* Thread-local human-readable description of the most recent error (never NULL; "" if none). */
YSKN_Q4_API const char*     yskn_q4_last_error(void);

/* Static build metadata string, e.g. `"abi=1;arch=qwen4;cuda=13020;rotg4=1;dflash2=1;vision=1"`. */
YSKN_Q4_API const char*     yskn_q4_build_info(void);

/* =========================================================================
 * Optional On-Demand Vision Tower & 3D MRoPE Multimodal Prefill Extensions
 * (Additive — 100% backward compatible with ABI v1 text-only callers;
 *  text-only sessions consume 0 bytes VRAM for Vision.)
 * ========================================================================= */
YSKN_Q4_API int32_t         yskn_q4_load_vision(yskn_q4_engine* e, const char* vision_yskn_path);
YSKN_Q4_API int32_t         yskn_q4_unload_vision(yskn_q4_engine* e);
YSKN_Q4_API int32_t         yskn_q4_vision_loaded(const yskn_q4_engine* e);
YSKN_Q4_API uint64_t        yskn_q4_vision_vram_bytes(const yskn_q4_engine* e);

/* Encode pre-patchified float32 patches [grid_t*grid_h*grid_w, 1536] -> host BF16 [n_toks, 2048]. */
YSKN_Q4_API int32_t         yskn_q4_encode_image_patches(yskn_q4_engine* e,
                                                         const float* patches_f32,
                                                         int32_t grid_t,
                                                         int32_t grid_h,
                                                         int32_t grid_w,
                                                         uint16_t* out_embeds_bf16,
                                                         int32_t max_out_toks,
                                                         int32_t* out_n_toks);

/* Encode raw uint8 RGB frame(s) [n_frames, height_px, width_px, 3] (H,W multiples of 32) -> host BF16 [n_toks, 2048]. */
YSKN_Q4_API int32_t         yskn_q4_encode_rgb_u8(yskn_q4_engine* e,
                                                  const uint8_t* rgb_u8,
                                                  int32_t n_frames,
                                                  int32_t height_px,
                                                  int32_t width_px,
                                                  uint16_t* out_embeds_bf16,
                                                  int32_t max_out_toks,
                                                  int32_t* out_n_toks);

/* Prefill multimodal sequence with interleaved text + `<|image_pad|>` (248056) / `<|video_pad|>` (248057) tokens,
 * injecting `vis_embeds_bf16 [n_vis_toks, 2048]` and applying exact Qwen4 3D Interleaved MRoPE ([11,11,10]).
 * `image_grids_thw` has `3 * n_images` ints (t,h,w); `video_grids_thw` has `3 * n_videos` ints (may be NULL). */
YSKN_Q4_API int32_t         yskn_q4_prefill_multimodal(yskn_q4_engine* e,
                                                       const int32_t* ids,
                                                       int32_t n_ids,
                                                       const uint16_t* vis_embeds_bf16,
                                                       int32_t n_vis_toks,
                                                       const int32_t* image_grids_thw,
                                                       int32_t n_images,
                                                       const int32_t* video_grids_thw,
                                                       int32_t n_videos,
                                                       int32_t* out_next_tok);

/* =========================================================================
 * Optional Open-Channel Pure-Recurrence Loop Adapter (`Looped-Qwen4-35B-A3B`)
 * (Additive — 100% backward compatible with ABI v1; configured at creation via
 *  `YSKN_Q4_LOOP_ADAPTER` / `YSKN_LOOP_ADAPTER` and `YSKN_LOOP_*` env vars.)
 * ========================================================================= */
/* Query active loop pass count (`1` when disabled, `2..8` when active) and LoopCD omega. */
YSKN_Q4_API int32_t         yskn_q4_loop_info(const yskn_q4_engine* e,
                                              int32_t* out_passes,
                                              float* out_omega);

/* Dynamically update LoopCD extrapolation weight `omega` (rebuilds CUDA Graphs if changed). */
YSKN_Q4_API int32_t         yskn_q4_set_loop_omega(yskn_q4_engine* e,
                                                   float omega);

/* ---- Stackable directional steering (subblock attn_out / ffn_out) ---------------------------------------------- */

/* Parse and append one directional steering spec (`FILE[:scale=S,attn=A,ffn=F,norm=0|1,alpha=AL,tau_shift=TS]`).
   Supports `steer_v1` / `steer_v2` `.safetensors` and raw `.f32` `[num_layers, hidden_size]`. */
YSKN_Q4_API int32_t yskn_q4_add_steer(yskn_q4_engine* e, const char* steer_spec);

/* Remove all active steering specs and release any steering GPU VRAM. */
YSKN_Q4_API int32_t yskn_q4_clear_steer(yskn_q4_engine* e);

/* Return number of steering specs currently loaded on the engine (0 when unsteered). */
YSKN_Q4_API int32_t yskn_q4_steer_count(const yskn_q4_engine* e);

/* Query and reset steer_v2 CAST trigger counters (fired evaluations, total token-layer evaluations). */
YSKN_Q4_API int32_t yskn_q4_steer_stats(const yskn_q4_engine* e,
                                        uint64_t* out_cast_fired,
                                        uint64_t* out_cast_total);
YSKN_Q4_API int32_t yskn_q4_steer_reset_stats(yskn_q4_engine* e);

/* Unit-test harness applying stacked steer_v1 / steer_v2 specs to a host [T, D] FP32 tensor. */
YSKN_Q4_API int32_t yskn_q4_steer_test_apply(const char* const* specs,
                                             int32_t n_specs,
                                             int32_t layer,
                                             int32_t site,
                                             int32_t T,
                                             int32_t D,
                                             int32_t L,
                                             float* host_y_inout,
                                             uint64_t* out_fired,
                                             uint64_t* out_total);

/* =========================================================================
 * Optional Process-Wide Output Token Suppression (`--suppress-tokens`)
 * ========================================================================= */
/* Set or clear process-wide output token IDs to suppress during generation (`n == 0` clears). */
YSKN_Q4_API int32_t         yskn_q4_set_suppress(yskn_q4_engine* e,
                                                 const int32_t* ids,
                                                 int32_t n);

/* =========================================================================
 * Self-Check v2 Teacher-Forcing NLL & M=1 vs M=8 Verification Extensions
 * (Additive — 100% backward compatible with ABI v1; optional on legacy DLLs.)
 * ========================================================================= */
/* Teacher-forcing NLL evaluation over `tokens[0..n_tokens-1]` starting from current KV pos.
   Feeds `tokens[0..n_tokens-2]` (prefilling `tokens[0..eval_start-1]` and running verify_m8
   chunks over `tokens[eval_start..n_tokens-2]`) and writes per-position target NLL, argmax,
   optional top1-top2 margin, and total count of NaN/Inf logits detected across evaluated rows. */
YSKN_Q4_API int32_t         yskn_q4_verify_nll(yskn_q4_engine* eng,
                                               const int32_t* tokens,
                                               int32_t n_tokens,
                                               int32_t eval_start,
                                               float* nll_out,
                                               int32_t* argmax_out,
                                               float* margin_out,
                                               int32_t* nonfinite_out);

/* Evaluate `n` tokens (`1 <= n <= 8`) in a single verify_m8 batch from current KV pos,
   committing those `n` tokens into engine state and copying all `n` logit rows
   `[n, vocab_size]` (if non-NULL), greedy `argmax_out[n]`, and `top1_val_out[n]` to host. */
YSKN_Q4_API int32_t         yskn_q4_verify_batch_logits(yskn_q4_engine* eng,
                                                        const int32_t* tokens,
                                                        int32_t n,
                                                        float* logits_out,
                                                        int32_t* argmax_out,
                                                        float* top1_val_out);

#ifdef __cplusplus
}
#endif
