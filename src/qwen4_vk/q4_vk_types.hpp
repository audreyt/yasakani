// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// FROZEN STEP-0 INTERFACE CONTRACT for the native Vulkan Qwen4-35B-A3B backend (`src/qwen4_vk/`).
// All 4 parallel Vulkan modules (`vk-linear-moe`, `vk-attn-gdn-hc`, `vk-dflash-loop-steer`,
// `vk-engine-abi-py`) compile directly against this header with zero CUDA/HIP dependencies.
// Every geometry constant, struct layout, quantization rule, and cross-module signature mirrors
// `src/qwen4/{q4_format.hpp,q4_kernels.cuh,q4_moe_lnord.cuh,q4_dflash2.hpp,q4_steer.hpp,q4_loop.hpp,engine_qwen4.hpp}`
// bit-for-bit.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#ifndef YSKN_Q4_LOOP_HOST_ONLY
#define YSKN_Q4_LOOP_HOST_ONLY 1
#endif

#include "../../include/yskn_qwen4_abi.h"
#include "../qwen4/q4_format.hpp"
#include "../qwen4/q4_loop.hpp"
#include "runtime/buffers.hpp"
#include "runtime/pipelines.hpp"
#include "runtime/transfer.hpp"

namespace yskn_q4_vk {

// ---- Buffer Slice Alias -------------------------------------------------------------------------------------------

using VkBufSlice = yskn_vk::rt::Slice;

// ---- Qwen4-35B-A3B Frozen Model Geometry & Math Constants ---------------------------------------------------------

inline constexpr int kH = 2048;
inline constexpr int kL = 40;
inline constexpr int kV = 248320;
inline constexpr int kHc = 4;
inline constexpr int kHcDim = kHc * kH;        // 8192
inline constexpr int kHcLowRank = 256;

// GDN (30 layers)
inline constexpr int kGdnKHeads = 16;
inline constexpr int kGdnVHeads = 32;
inline constexpr int kGdnHeadDim = 128;
inline constexpr int kGdnConvCh = 8192;        // Q(2048) | K(2048) | V(4096)
inline constexpr int kGdnConvK = 4;
inline constexpr int kGdnConvStateCols = 3;
inline constexpr int kGdnZDim = 4096;
inline constexpr int kGdnQkvzDim = 12288;      // 8192 + 4096
inline constexpr int kGdnAbDim = 64;           // a[32] | b[32]
inline constexpr int kGdnWyChunk = 32;         // <= 24 KiB SMEM on Honeykrisp

// QSA Sparse Attention (10 layers) + FP8 Indexer + RotG4-256
inline constexpr int kQsaQHeads = 16;
inline constexpr int kQsaKvHeads = 2;
inline constexpr int kQsaHeadDim = 256;
inline constexpr int kQsaRopeDim = 64;
inline constexpr int kQsaQkvDim = 9216;        // 16*(256+256) + 2*256 + 2*256
inline constexpr int kQsaIdxQkDim = 640;       // 4*128 + 1*128
inline constexpr int kQsaUnifiedDim = 9856;    // 9216 + 640
inline constexpr int kQsaIdxQHeads = 4;
inline constexpr int kQsaIdxHeadDim = 128;
inline constexpr int kQsaTopGroups = 512;
inline constexpr int kQsaMaxSel = 2051;        // 512 * 4 + 3 tail tokens
inline constexpr int kQsaSplitsDecode = 32;
inline constexpr int kQsaSplitsPrefill = 2;
inline constexpr int kRotG4Sinks = 16;
inline constexpr int kRotG4Ring = 512;
inline constexpr int kRotG4RingMask = 511;

// MoE (40 layers) + Shared Expert
inline constexpr int kMoeE = 256;
inline constexpr int kMoeTopK = 8;
inline constexpr int kMoeI = 512;
inline constexpr int kShI = 512;

// Layer-1 Host-UMA PLE (PLE4 / PLE8)
inline constexpr int kPleTables = 16;
inline constexpr int kPleDim = 128;
inline constexpr int kPleEmbDim = kPleTables * kPleDim;  // 2048
inline constexpr int kPleConvStateCols = 9;
inline constexpr int kPleEosDefault = 248044;
inline constexpr size_t kPle4RowBytes = 66;              // [u16 scale_f16, u8 q[64]]

// DFlash2 Drafter & Speculative Verify
inline constexpr int kDFlashLayers = 5;
inline constexpr int kDFlashH = 2048;
inline constexpr int kDFlashI = 6144;
inline constexpr int kDFlashNH = 16;
inline constexpr int kDFlashNKV = 2;
inline constexpr int kDFlashHD = 128;
inline constexpr int kDFlashWin = 2048;
inline constexpr int kDFlashBlockSize = 8;
inline constexpr int kDFlashNumDraft = 7;
inline constexpr int kDFlashSelRank = 256;
inline constexpr int kDFlashSelTopK = 16;
inline constexpr int kVerifyM = 8;

// Prefill chunk ceiling & suppression bitmask
inline constexpr int kTmax = 64;
inline constexpr int kSuppressWords = (kV + 31) / 32;    // 7760 x u32 = 31,040 B

// Math constants (exact match to CUDA src/qwen4/)
inline constexpr float kLnordK512 = 0.044194173824159216f;    // 1 / sqrt(512)
inline constexpr float kInvSqrt128 = 0.08838834764831845f;    // 1 / sqrt(128)
inline constexpr float kInvSqrt256 = 0.0625f;                 // 1 / sqrt(256)
inline constexpr float kInvSqrt2048 = 0.02209708691207961f;   // 1 / sqrt(2048)
inline constexpr float kDefaultEps = 1e-6f;
inline constexpr float kDefaultRopeTheta = 10000000.0f;

// Native Vulkan build_info() metadata string (matches python/yasakani/qwen4_native.py expectations).
inline constexpr const char* kQ4VkBuildInfo =
    "abi=1;arch=qwen4;backend=vulkan;driver=honeykrisp;pdl=0;rotg4=1;dflash2=1;lnord=1;ple4=1;vision=1;"
    "mrope3d=1;tc_m8=0;commit1g=0;hybrid_lookup=1;dfl_tc_q8=0;spec_sample=1;loop_q4=1;steer=1;cast=1;suppress=1;verify_nll=1;"
    "prefill_hidden=1;prefill_pointer=1";

// ---- Pure-Host Numeric & LNORD Helpers (Exact Match to src/qwen4/) ------------------------------------------------

inline size_t q4_vk_lnord_matrix_bytes(int N, int Kc, int K) noexcept {
  return static_cast<size_t>(N) * static_cast<size_t>(Kc) * static_cast<size_t>(K) / 16u;
}

inline int q4_vk_lnord_k_idx(int k) {
  if (k == 4) return 0;
  if (k == 6) return 1;
  if (k == 8) return 2;
  throw std::runtime_error("Unsupported LNORD K=" + std::to_string(k));
}

// Deterministic H512 sign vector generator matching LNORD_FORMAT_SPEC.md §3.1 (`mulberry32_7919_13`).
inline std::vector<int8_t> q4_vk_mulberry32_signs(int n, int offset = 0, uint32_t seed = 7u) {
  uint32_t s0 = static_cast<uint32_t>(static_cast<uint64_t>(seed) * 7919ull + 13ull);
  if (s0 == 0u) s0 = 0x9E3779B9u;
  std::vector<int8_t> out(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    const uint32_t k = static_cast<uint32_t>(offset + i);
    uint32_t t = s0 + (k + 1u) * 0x6D2B79F5u;
    t = (t ^ (t >> 15)) * (t | 1u);
    t ^= t + (t ^ (t >> 7)) * (t | 61u);
    t ^= t >> 14;
    out[static_cast<size_t>(i)] = (t < 0x80000000u) ? int8_t(-1) : int8_t(+1);
  }
  return out;
}

inline float q4_vk_bf16_to_f32(uint16_t u) noexcept {
  const uint32_t bits = static_cast<uint32_t>(u) << 16;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(float));
  return out;
}

inline uint16_t q4_vk_f32_to_bf16(float f) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(float));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

inline float q4_vk_f16_to_f32(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
  const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
  uint32_t bits = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {
      uint32_t m = mant;
      uint32_t e = 127u - 14u;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      bits = sign | (e << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(float));
  return out;
}

inline uint16_t q4_vk_f32_to_f16(float f) noexcept {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(float));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t exp = (x >> 23) & 0xFFu;
  const uint32_t mant = x & 0x007FFFFFu;
  if (exp == 255u) {
    if (mant == 0u) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
  }
  int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
  if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  if (new_exp <= 0) {
    if (new_exp < -10) return static_cast<uint16_t>(sign);
    const uint32_t m = mant | 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - new_exp);
    const uint32_t half_bit = 1u << (shift - 1u);
    const uint32_t rounded = (m + half_bit - 1u + ((m >> shift) & 1u)) >> shift;
    return static_cast<uint16_t>(sign | rounded);
  }
  const uint32_t round_bias = 0x00000FFFu + ((mant >> 13) & 1u);
  uint32_t m_round = mant + round_bias;
  if (m_round & 0x00800000u) {
    m_round = 0;
    ++new_exp;
    if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | (m_round >> 13));
}

inline float q4_vk_e4m3_to_f32(uint8_t b) noexcept {
  const uint16_t h = static_cast<uint16_t>(((static_cast<uint32_t>(b) & 0x80u) << 8) |
                                           ((static_cast<uint32_t>(b) & 0x7Fu) << 7));
  return q4_vk_f16_to_f32(h) * 256.0f;
}

inline uint8_t q4_vk_f32_to_e4m3(float x) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(float));
  const uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
  const uint32_t abs_u = u & 0x7FFFFFFFu;
  if (abs_u > 0x7F800000u) return static_cast<uint8_t>(sign | 0x7Fu);
  if (abs_u >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu);
  if (abs_u >= 0x3C800000u) {
    const uint32_t e4 = (abs_u >> 23) - 120u;
    const uint32_t mant = abs_u & 0x7FFFFFu;
    const uint32_t val = (e4 << 23) | mant;
    const uint32_t rb = 0x7FFFFu + ((val >> 20) & 1u);
    uint32_t r = (val + rb) >> 20;
    if (r > 0x7Eu) r = 0x7Eu;
    return static_cast<uint8_t>(sign | r);
  }
  if (abs_u < 0x3A800000u) return sign;
  const float scaled = std::fabs(x) * 512.0f;
  const uint32_t m = static_cast<uint32_t>(std::nearbyint(scaled));
  return static_cast<uint8_t>(sign | m);
}

// ---- Frozen Core Data Structures ----------------------------------------------------------------------------------

struct Q4VkConfig {
  int H = kH;
  int L = kL;
  int V = kV;
  int hc = kHc;
  int hc_lr = kHcLowRank;
  int max_ctx = 32768;
  int max_tokens = kTmax;
  int ple_layer_idx = 1;
  int n_gdn_base = 30;
  int n_qsa_base = 10;
  int n_gdn_total = 30;
  int n_qsa_total = 10;
  float eps = kDefaultEps;
  float rope_theta = kDefaultRopeTheta;
  bool use_rotg4 = true;
  bool hc_is_q8 = false;
  bool has_lnord = false;
  bool moe_is_lnord = false;
  bool qsa_has_split = false;
  bool lnord_sh_gu_contig = false;
  uint32_t lnord_sign_seed = 7u;
  int dflash_tap_mode = 4;
  std::vector<int> layer_types;  // [L], 0 = GDN, 1 = QSA
};

// Vulkan mirror of `yskn_q4::Q4Weight`.
struct Q4VkWeight {
  int dtype = yskn_q4::DT_BF16;  // 0=F32, 1=BF16, 2=Q8_32, 3=NVFP4, 6=MXFP8, 7..9=LNORD_K{4,6,8}, 10=LNORD_ROW
  int rows = 0;                  // N (output dim)
  int cols = 0;                  // K (input dim)
  VkBufSlice data{};             // BF16: u16[N,K], Q8_32: i8[N,K], LNORD: uvec4 lno or u32 row
  VkBufSlice scale{};            // Q8_32: f16[N,K/32], LNORD: f32 tau[N] or u16 sc[N]
  VkBufSlice outer{};            // optional NVFP4 f32[1]
  VkBufSlice lut8{};             // LNORD [4096] u16 packed 2x int8 codebook LUT
  VkBufSlice lut_f16{};          // LNORD [4096, 2] u16 FP16 codebook LUT (for DT_LNORD_ROW embed)
  VkBufSlice sg_in{};            // LNORD [cols] i8 H512 input signs
  VkBufSlice sg_out{};           // LNORD [rows] i8 H512 output signs (invalid if no output rotation)
  int lnord_k = 0;               // 4, 6, or 8

  bool valid() const noexcept { return data.valid() && rows > 0 && cols > 0; }
};

// Vulkan mirror of `yskn_q4::Q4MoeLnordWeights`.
struct Q4VkMoeLnordWeights {
  int K = 8;
  int K_w13 = 0;
  int K_w2 = 0;
  int E = kMoeE;
  int H = kH;
  int I = kMoeI;

  int effective_k_w13() const noexcept { return (K_w13 > 0) ? K_w13 : K; }
  int effective_k_w2() const noexcept { return (K_w2 > 0) ? K_w2 : K; }

  // W13 per expert: [E, 2*I, H] where rows [0..I-1]=gate, rows [I..2*I-1]=up
  VkBufSlice w13_lno{};
  VkBufSlice w13_lut8{};
  int w13_lut_stride = 0;        // 0 = shared [4096], 4096 = per-expert [E, 4096]
  VkBufSlice w13_tau{};          // [E, 2*I] FP32

  // W2 per expert: [E, H, I]
  VkBufSlice w2_lno{};
  VkBufSlice w2_lut8{};
  int w2_lut_stride = 0;
  VkBufSlice w2_tau{};           // [E, H] FP32

  // Shared H512 rotation signs (+1/-1 int8)
  VkBufSlice sg_in_w13{};        // [H]
  VkBufSlice sg_out_g{};         // [I] optional
  VkBufSlice sg_out_u{};         // [I] optional
  VkBufSlice sg_in_w2{};         // [I]
  VkBufSlice sg_out_w2{};        // [H] optional
};

// Vulkan mirror of `yskn_q4::Q4RotG4Layer`.
struct Q4VkRotG4Layer {
  bool enabled = false;
  int max_ctx = 0;
  VkBufSlice kp{};               // [2, max_ctx, 128] u8
  VkBufSlice vp{};               // [2, max_ctx, 128] u8
  VkBufSlice ks{};               // [2, max_ctx] u64
  VkBufSlice vs{};               // [2, max_ctx] u64
  VkBufSlice ksink{};            // [2, 16, 256] u16 BF16
  VkBufSlice vsink{};            // [2, 16, 256] u16 BF16
  VkBufSlice kring{};            // [2, 512, 256] u16 BF16
  VkBufSlice vring{};            // [2, 512, 256] u16 BF16
  VkBufSlice rtag{};             // [512] i32 (pos + 1, 0 = empty)

  static constexpr int kSinks = kRotG4Sinks;
  static constexpr int kRing = kRotG4Ring;
  static constexpr int kRingMask = kRotG4RingMask;
};

// Host-UMA Layer-1 PLE metadata (0 B Vulkan GPU VA for the 9.83/19.07 GiB table!).
struct Q4VkPleMeta {
  const uint8_t* host_table = nullptr;  // points past 512B header into host mmap or host RAM
  uint64_t total_rows = 0;
  size_t table_bytes = 0;
  bool is_ple4 = false;
  bool is_mmap = false;
  float weight_scale = 1.0f;
  int32_t eos_id = kPleEosDefault;
  int64_t mult[3] = {};
  int64_t vsizes[16] = {};
  int64_t offsets[16] = {};
  float e4m3_lut[256] = {};
};

// Vulkan mirror of `yskn_q4::Q4LayerWeights`.
struct Q4VkLayerWeights {
  bool is_qsa = false;
  bool has_ple = false;
  int gdn_idx = -1;              // 0..29 for base GDN layers
  int qsa_idx = -1;              // 0..9 for base QSA layers

  VkBufSlice attn_hc_norm{};
  Q4VkWeight attn_hc_down{}, attn_hc_inj{}, attn_hc_up{};
  VkBufSlice mlp_hc_norm{};
  Q4VkWeight mlp_hc_down{}, mlp_hc_inj{}, mlp_hc_up{};

  Q4VkWeight ple_key{}, ple_val{};
  VkBufSlice ple_norm_key{}, ple_norm_query{}, ple_norm_conv{}, ple_conv1d{};

  Q4VkWeight gdn_qkvz{}, gdn_ab{}, gdn_out{};
  VkBufSlice gdn_conv1d{}, gdn_A_log{}, gdn_dt_bias{}, gdn_norm{};

  bool qsa_split_qkv = false;
  Q4VkWeight qsa_qkv_idx{}, qsa_qkv{}, qsa_idx_qk{}, qsa_o{};
  VkBufSlice qsa_q_norm{}, qsa_k_norm{}, qsa_iq_norm{}, qsa_ik_norm{};

  Q4VkWeight moe_router{}, sh_gu{}, sh_down{};
  bool sh_gu_contiguous = false;
  VkBufSlice sh_gate{};

  bool moe_is_lnord = false;
  Q4VkMoeLnordWeights moe_lnord{};

  // Per-layer mutable recurrent & KV states
  VkBufSlice gdn_conv_st{};      // [8192, 3] FP32 (sub-slice of gdn_conv_pool)
  VkBufSlice gdn_S{};            // [32, 128, 128] FP32 (sub-slice of gdn_S_pool)
  VkBufSlice ple_conv_st{};      // [8192, 9] FP32 (only when has_ple)
  VkBufSlice k_bf16{}, v_bf16{}; // [2, max_ctx, 256] u16 (only when !use_rotg4)
  Q4VkRotG4Layer rotg4{};
  VkBufSlice idx_kp_fp8{};       // [max_groups, 128] u8
  VkBufSlice idx_kp_sc{};        // [max_groups] f32
  VkBufSlice idx_tail_k{};       // [128] f32
  VkBufSlice idx_tail_pos0{};    // [1] i32
  VkBufSlice idx_tail_len{};     // [1] i32
};

// State-only view for looped Extra Passes (0 B weight duplication; shares layers_[layer_id] weights).
struct Q4VkLoopSlot {
  int layer_id = -1;
  bool is_qsa = false;
  int gdn_slot_idx = -1;
  int qsa_slot_idx = -1;

  VkBufSlice gdn_conv_st{};
  VkBufSlice gdn_S{};
  VkBufSlice k_bf16{}, v_bf16{};
  Q4VkRotG4Layer rotg4{};
  VkBufSlice idx_kp_fp8{}, idx_kp_sc{};
  VkBufSlice idx_tail_k{}, idx_tail_pos0{}, idx_tail_len{};
};

// Subblock steering op descriptor (`steer_v1` active; optional CAST fields reserved for future `steer_v2`).
struct Q4VkSteerOp {
  VkBufSlice in_vecs{};          // [K, D] FP32
  VkBufSlice out_vecs{};         // [K, D] FP32 (may alias in_vecs when symmetric)
  VkBufSlice scales{};           // [K] FP32 effective scale
  int32_t K = 0;
  int32_t preserve_norm = 0;
  // Reserved for future steer_v2 (CAST conditional steering); unused when cond_K == 0.
  VkBufSlice cond_vecs{};        // optional [cond_K, D] FP32
  int32_t cond_K = 0;
  float cond_thresh = 0.0f;
  float cond_temp = 0.0f;
  int32_t cond_mode = 0;         // 0 = unconditional steer_v1
};

// Loaded DFlash2 weights descriptor (Vulkan mirror of `Q4DFlash2` weight fields).
struct Q4VkDFlash2Weights {
  struct Layer {
    VkBufSlice ln1{}, ln2{}, q_norm{}, k_norm{}, abase{}, mbase{};
    Q4VkWeight akp{}, mkp{}, qkv{}, kv_slice{}, o{}, gate_up{}, down{};
  };
  Q4VkWeight fc{};
  VkBufSlice hidden_norm{}, final_norm{};
  std::array<Layer, kDFlashLayers> layers{};
  VkBufSlice sel_hp{};           // [256, 2048] BF16
  Q4VkWeight sel_pred{};         // [V, 256] BF16 or Q8_32
  Q4VkWeight sel_succ{};         // [V, 256] BF16 or Q8_32
};

// Per-QSA-slot verify snapshot slices for M=8 speculative verification & rollback.
struct Q4VkQsaVerifyBufs {
  VkBufSlice snap_rtag8{};       // [8] i32
  VkBufSlice snap_rk8{};         // [8, 2, 256] u16 BF16
  VkBufSlice snap_rv8{};         // [8, 2, 256] u16 BF16
  VkBufSlice snap_idx_k8{};      // [8, 128] f32
  VkBufSlice snap_idx_m8{};      // [8, 2] i32: (pos0, len)
};

// Complete engine step/prefill/verify scratch slices (allocated by `q4_vk_alloc_scratch` / `q4_vk_alloc_verify_buffers`).
struct Q4VkScratch {
  int max_tokens = kTmax;
  int max_groups = 0;
  bool verify_ready = false;

  // Host-coherent (UMA zero-copy) small I/O slices
  VkBufSlice ids{};              // [max_tokens] i32
  VkBufSlice pos0{};             // [1] i32
  VkBufSlice n_commit{};         // [1] i32
  VkBufSlice tok_out{};          // [8] i32
  VkBufSlice ple_emb{};          // [max_tokens, 2048] f32
  VkBufSlice ple_ctx2{};         // [2] i32
  VkBufSlice mrope_pos3{};       // [3, max_tokens] i32
  VkBufSlice vis_pos_idx{};      // [max_tokens] i32
  VkBufSlice hidden_out{};       // [max_tokens, 2048] f32
  VkBufSlice suppress_bits{};    // [kSuppressWords] u32
  bool suppress_active = false;

  // Device compute scratch slices
  VkBufSlice H{};                // [max_tokens, 8192] f32
  VkBufSlice Hn{};               // [max_tokens, 8192] f32
  VkBufSlice Hn_qx{};            // [max_tokens, 2048] i32 (packed 4xi8 = 8192 i8)
  VkBufSlice Hn_xsc{};           // [max_tokens, 256] f32
  VkBufSlice hc_lo{};            // [max_tokens, 256] f32
  VkBufSlice hc_inj{};           // [max_tokens, 4] f32
  VkBufSlice x{};                // [max_tokens, 2048] f32
  VkBufSlice y{};                // [max_tokens, 2048] f32

  // Layer-1 PLE scratch
  VkBufSlice ple_k{};            // [max_tokens, 8192] f32
  VkBufSlice ple_v{};            // [max_tokens, 2048] f32
  VkBufSlice ple_gv{};           // [max_tokens, 8192] f32
  VkBufSlice ple_gvn{};          // [max_tokens, 8192] f32

  // GDN scratch + Chunk-32 WY workspace
  VkBufSlice qkvz{};             // [max_tokens, 12288] f32
  VkBufSlice ab{};               // [max_tokens, 64] f32
  VkBufSlice gq{};               // [max_tokens, 2048] f32
  VkBufSlice gk{};               // [max_tokens, 2048] f32
  VkBufSlice gv{};               // [max_tokens, 4096] f32
  VkBufSlice gbeta{};            // [max_tokens, 32] f32
  VkBufSlice gg{};               // [max_tokens, 32] f32
  VkBufSlice gcore{};            // [max_tokens, 4096] f32
  VkBufSlice gout{};             // [max_tokens, 4096] f32
  VkBufSlice gdn_wy_w{};         // [32, 32, 128] f32
  VkBufSlice gdn_wy_u{};         // [32, 32, 128] f32
  VkBufSlice gdn_wy_a{};         // [32, 32, 32] f32

  // QSA scratch
  VkBufSlice qsa_in{};           // [max_tokens, 9856] f32
  VkBufSlice qsa_qkv_tmp{};      // [max_tokens, 9216] f32 (when qsa_has_split)
  VkBufSlice qsa_idx_tmp{};      // [max_tokens, 640] f32 (when qsa_has_split)
  VkBufSlice qsa_q{};            // [max_tokens, 4096] f32
  VkBufSlice qsa_gate{};         // [max_tokens, 4096] f32
  VkBufSlice qsa_iq{};           // [max_tokens, 512] f32
  VkBufSlice qsa_out{};          // [max_tokens, 4096] f32
  VkBufSlice qsa_pm{};           // [qsa_sp_slots, 16] f32
  VkBufSlice qsa_pl{};           // [qsa_sp_slots, 16] f32
  VkBufSlice qsa_po{};           // [qsa_sp_slots, 16, 256] f32
  VkBufSlice sel_idx{};          // [max_tokens, 2051] i32
  VkBufSlice idx_scores{};       // [max_tokens, max_groups] f32

  // MoE + Shared Expert scratch
  VkBufSlice rlog{};             // [max_tokens, 256] f32
  VkBufSlice eid{};              // [max_tokens, 8] u32
  VkBufSlice ew{};               // [max_tokens, 8] f32
  VkBufSlice sh_g{};             // [max_tokens] f32
  VkBufSlice sh_gu{};            // [max_tokens, 1024] f32
  VkBufSlice sh_act{};           // [max_tokens, 512] f32
  VkBufSlice sh_out{};           // [max_tokens, 2048] f32

  // LNORD MoE grouping & rotated activation scratch
  VkBufSlice moe_gcount{};       // [1] i32
  VkBufSlice moe_gexp{};         // [256] i32
  VkBufSlice moe_goff{};         // [257] i32
  VkBufSlice moe_gpairs{};       // [max_tokens * 8] i32
  VkBufSlice moe_qx_in{};        // [max_tokens, 2048] i8 (512 u32/tok)
  VkBufSlice moe_alpha_in{};     // [max_tokens, 4] f32
  VkBufSlice moe_gu_rot{};       // [max_tokens * 8, 1024] f32
  VkBufSlice moe_qx_act{};       // [max_tokens * 8, 512] i8 (128 u32/slot)
  VkBufSlice moe_alpha_act{};    // [max_tokens * 8, 1] f32
  VkBufSlice moe_pair_out{};     // [max_tokens * 8, 2048] f32

  // Generic Linear Q8_32 & LNORD dense activation quant scratch
  VkBufSlice q8_qx{};            // [max_tokens, 4096] i32 (16384 i8/tok)
  VkBufSlice q8_xsc{};           // [max_tokens, 512] f32
  VkBufSlice lnord_qx{};         // [max_tokens, 4096] i8 (1024 u32/tok)
  VkBufSlice lnord_al{};         // [max_tokens, 8] f32

  // Logits & Argmax scratch
  VkBufSlice logits{};           // [V] f32 (single-row last logits)
  VkBufSlice logits_8{};         // [8, V] f32 (allocated on verify_ready)
  VkBufSlice arg_val{};          // [8, 1024] f32
  VkBufSlice arg_idx{};          // [8, 1024] i32

  // M=8 Speculative Verify pools (allocated by q4_vk_alloc_verify_buffers)
  VkBufSlice ver_gdn_qkvz8{};    // [n_gdn_total, 8, 8192] f32
  VkBufSlice ver_gdn_q8{};       // [n_gdn_total, 8, 2048] f32
  VkBufSlice ver_gdn_k8{};       // [n_gdn_total, 8, 2048] f32
  VkBufSlice ver_gdn_v8{};       // [n_gdn_total, 8, 4096] f32
  VkBufSlice ver_gdn_b8{};       // [n_gdn_total, 8, 32] f32
  VkBufSlice ver_gdn_g8{};       // [n_gdn_total, 8, 32] f32
  VkBufSlice ver_ple_gvn8{};     // [8, 8192] f32
  VkBufSlice ver_x8{};           // [8, 2048] f32
  std::vector<Q4VkQsaVerifyBufs> ver_qsa;  // [n_qsa_total]
};

// Owning container for loaded YQK4 weights, recurrent/KV states, and Arenas.
struct Q4VkModelWeights {
  Q4VkConfig cfg{};

  std::unique_ptr<yskn_vk::rt::Arena> weight_arena;   // 512 MiB pages (MemKind::Device)
  std::unique_ptr<yskn_vk::rt::Arena> state_arena;    // 256 MiB pages (MemKind::Device)
  std::unique_ptr<yskn_vk::rt::Arena> scratch_arena;  // 256 MiB pages (MemKind::Device)
  std::unique_ptr<yskn_vk::rt::Arena> verify_arena;   // 64 MiB pages (MemKind::Device, lazy)
  std::unique_ptr<yskn_vk::rt::Arena> host_arena;     // 4 MiB pages (MemKind::HostCoherent)

  // Shared LNORD LUTs (idx 0=K4, 1=K6, 2=K8) and cached H512 sign vectors
  VkBufSlice lnord_lut_f16[3]{};
  VkBufSlice lnord_lut8[3]{};
  float lnord_gamma[3] = {1.0f, 1.0f, 1.0f};
  std::map<std::pair<int, int>, VkBufSlice> lnord_signs;

  Q4VkWeight embed{}, lm_head{};
  VkBufSlice final_hc_norm{};
  Q4VkWeight final_hc_down{}, final_hc_up{};

  std::vector<Q4VkLayerWeights> layers;
  VkBufSlice gdn_S_pool{};       // Contiguous [n_gdn_total, 32, 128, 128] FP32
  VkBufSlice gdn_conv_pool{};    // Contiguous [n_gdn_total, 8192, 3] FP32
  std::vector<std::vector<Q4VkLoopSlot>> loop_slots;  // [n_extra][core_len]

  Q4VkScratch scratch{};
};

// ===================================================================================================================
// MODULE 1 (`vk-linear-moe`): Weights Loader, Dense Linear, Embed, LM-Head/Argmax, LNORD & Shared MoE
// ===================================================================================================================

// Load YQK4 container weights and allocate recurrent/KV state slices (and optional Loop extra-pass state slots).
void q4_vk_load_model(
    yskn_vk::rt::Context& ctx, yskn_vk::rt::Transfer& xfer,
    const std::string& yq4_path, int max_ctx, bool use_rotg4,
    int extra_loop_passes, int loop_core_start, int loop_core_end,
    Q4VkModelWeights& out);

// Allocate step/prefill scratch buffers in `m.scratch_arena` and `m.host_arena`.
void q4_vk_alloc_scratch(yskn_vk::rt::Context& ctx, Q4VkModelWeights& m, int max_tokens = kTmax);

// Lazily allocate M=8 speculative verification pools in `m.verify_arena`.
void q4_vk_alloc_verify_buffers(yskn_vk::rt::Context& ctx, Q4VkModelWeights& m);

// Retrieve or upload cached deterministic H512 sign vector [n] int8 with offset.
VkBufSlice q4_vk_get_lnord_sign(Q4VkModelWeights& m, yskn_vk::rt::Transfer& xfer, int n, int offset);

// Zero all recurrent states (gdn_S_pool, gdn_conv_pool, ple_conv_st, rotg4 rtag, idx_tail_len/pos0/k).
void q4_vk_reset_model_states(yskn_vk::rt::CommandBatch& cb, Q4VkModelWeights& m);

// ---- Linear / Embed / Head / Argmax (`q4_vk_linear.{hpp,cpp}`) ----

// Gather token embeddings `ids[T]` -> broadcast across 4 HC streams `H_out[T, 4, 2048]` FP32.
// Supports DT_BF16, DT_Q8_32, DT_LNORD_ROW.
void q4_vk_embed_broadcast(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const Q4VkWeight& emb, const VkBufSlice& ids, const VkBufSlice& H_out, int T);

// Overwrite vision token slots `vis_pos_idx[i]` in `H_inout[T, 4, H_dim]` from `vis_bf16[n_vis_toks, H_dim]`.
void q4_vk_embed_inject_vision(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& H_inout, const VkBufSlice& vis_bf16,
    const VkBufSlice& vis_pos_idx, int n_vis_toks, int H_dim);

// Per-32-element activation quantizer: FP32 `x[T, K]` -> packed 4xi8 `qx[T, K/4]` + FP32 `xsc[T, K/32]`.
void q4_vk_quant_q8(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& x_f32, const VkBufSlice& qx_out, const VkBufSlice& xsc_out,
    int T, int K);

// General linear projection `y[T, N] = (add ? y : 0) + x[T, K] @ W^T`.
// Supports DT_BF16, DT_Q8_32, DT_LNORD_K4/K6/K8 (with H512 input/optional output rotation).
void q4_vk_linear(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const Q4VkWeight& w, const VkBufSlice& x, const VkBufSlice& y,
    int T, Q4VkScratch& sc, bool add = false);

// Q8_32 linear consuming already-quantized `(qx, xsc)` (e.g. HC `Hn_qx`/`Hn_xsc`).
void q4_vk_linear_q8_prepped(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const Q4VkWeight& w, const VkBufSlice& qx, const VkBufSlice& xsc,
    const VkBufSlice& y, int T, bool add = false);

// H512 input rotation + FP16 round + group-512 INT8 quantization (`x[T, K] * sg_in -> qx[T, K], alpha[T, K/512]`).
void q4_vk_h512_quant(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& x, const VkBufSlice& sg_in,
    const VkBufSlice& qx_out, const VkBufSlice& alpha_out, int T, int K);

// In-place H512 output inverse rotation (`y = D_out @ H512 @ y`, N % 512 == 0).
void q4_vk_h512_rot_out_inplace(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& y, const VkBufSlice& sg_out, int T, int N);

// LM head logits `logits_out[T, V] = x[T, H] @ lm_head^T` (supports DT_Q8_32, DT_BF16, DT_LNORD_K*).
void q4_vk_lm_head_logits(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const Q4VkWeight& lm_head, const VkBufSlice& x,
    const VkBufSlice& logits_out, int T, Q4VkScratch& sc);

// Apply suppression bitmask `suppress_bits[kSuppressWords]` in-place on `logits_inout[T, V]` (`-INFINITY`).
void q4_vk_apply_suppress_mask(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& logits_inout, const VkBufSlice& suppress_bits, int T, int V);

// Batched GPU argmax over `logits[T, V]` (honoring `suppress_bits_opt` when `suppress_active`), writing `out_toks[T]`.
void q4_vk_argmax_batch(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& logits, const VkBufSlice& suppress_bits_opt, bool suppress_active,
    const VkBufSlice& tmp_val, const VkBufSlice& tmp_idx, const VkBufSlice& out_toks,
    int T, int V);

// Concatenate split QSA `[T, 9216]` + `[T, 640]` -> unified `[T, 9856]`.
void q4_vk_qsa_concat_qkv_idx(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& qkv_9216, const VkBufSlice& idx_640,
    const VkBufSlice& out_9856, int T);

// ---- MoE (`q4_vk_moe.{hpp,cpp}`) ----

// Router BF16 linear + FP32 softmax + renormalized Top-8 `(eid[T,8], ew[T,8])` + `sh_g[T] = sigmoid(dot(x, sh_gate_w))`.
void q4_vk_moe_router_topk(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const Q4VkWeight& router_bf16, const VkBufSlice& x, const VkBufSlice& sh_gate_w,
    const VkBufSlice& rlog_buf, const VkBufSlice& eid_out, const VkBufSlice& ew_out,
    const VkBufSlice& sh_g_out, int T, int E = kMoeE, int K_top = kMoeTopK, int H = kH);

// Full routed LNORD MoE forward: H512 quant -> W13 -> SwiGLU + H512 quant -> W2 -> weighted sum + optional inv-H512 -> `out[T, H]`.
void q4_vk_moe_lnord_forward(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& x, const VkBufSlice& eid, const VkBufSlice& ew,
    const Q4VkMoeLnordWeights& W, const VkBufSlice& out, int T, int K_top, Q4VkScratch& sc);

// Shared expert forward (`sh.gu` -> SwiGLU -> `sh.down`) + gated residual add `moe_out += sh_g * sh_out`.
void q4_vk_shared_expert_add(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const Q4VkWeight& sh_gu, const Q4VkWeight& sh_down, bool sh_gu_contiguous,
    const VkBufSlice& x, const VkBufSlice& sh_g, const VkBufSlice& moe_out_inout,
    int T, Q4VkScratch& sc);

// ===================================================================================================================
// MODULE 2 (`vk-attn-gdn-hc`): 4-Stream HC, Host-UMA PLE, 30L GDN (Recur + Chunk-32 WY), 10L QSA + RotG4 + Indexer
// ===================================================================================================================

// ---- Host-UMA PLE & 4-Stream HC (`q4_vk_hc_ple.{hpp,cpp}`) ----

// Open PLE4/PLE8 sidecar purely in Host RAM / mmap (0 B Vulkan VA!).
// Sets `meta_out`, keeping data either in `mmap_out` (PLE_MMAP) or `owned_ram_out` (PLE_Q4_PINNED / PLE_FP8_PINNED).
void q4_vk_ple_open_host(
    const std::string& ple_path, int ple_mode_req,
    Q4VkPleMeta& meta_out, yskn_q4::MmapFile& mmap_out, std::vector<uint8_t>& owned_ram_out);

// Execute 16-table N-gram hash gather on CPU directly into mapped host-coherent `dst_ple_emb_mapped[T, 2048]`.
void q4_vk_ple_gather_host(
    const Q4VkPleMeta& meta, const int32_t* ids, int T,
    int32_t ple_ctx2[2], float* dst_ple_emb_mapped, bool update_ctx2 = true);

// 4-stream grouped RMSNorm (`1+w`, eps) -> `Hn[T, 8192]` + optional pre-quantized Q8_32 (`Hn_qx`, `Hn_xsc`).
void q4_vk_hc_norm(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& H, const VkBufSlice& w_norm_1p,
    const VkBufSlice& Hn, const VkBufSlice& Hn_qx_opt, const VkBufSlice& Hn_xsc_opt,
    int T, int H_dim, int hc, float eps);

// HC down (`lo = SiLU(0.25 * down(Hn))`) + optional HC inj (`inj = 2*sigmoid(0.25 * inj(Hn))`).
void q4_vk_hc_down_inj_act(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const Q4VkWeight& down_w, const Q4VkWeight* inj_bf16_opt,
    const VkBufSlice& Hn, const VkBufSlice& Hn_qx_opt, const VkBufSlice& Hn_xsc_opt,
    const VkBufSlice& lo_out, const VkBufSlice& inj_out_opt, int T, Q4VkScratch& sc);

// HC up (`gate = sigmoid(up(lo))`) + 4-stream mix mean (`x[t,c] = 0.25 * sum_s gate[t,s,c] * Hn[t,s,c]`).
void q4_vk_hc_up_mix_mean(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const Q4VkWeight& up_w, const VkBufSlice& Hn, const VkBufSlice& lo256,
    const VkBufSlice& x_out, int T, Q4VkScratch& sc);

// Residual combine (`H[t,s,c] += inj4[t,s] * y[t,c]`) + optional fused next-subblock grouped RMSNorm.
void q4_vk_hc_combine_norm(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& H_inout, const VkBufSlice& y, const VkBufSlice& inj4,
    const VkBufSlice& next_norm_1p_opt, const VkBufSlice& Hn_next_opt,
    const VkBufSlice& Hn_qx_next_opt, const VkBufSlice& Hn_xsc_next_opt,
    int T, int H_dim, int hc, float eps);

// Collapse 4 streams by mean: `out_2048[t, c] = 0.25 * sum_{s=0..3} H[t, s, c]`.
void q4_vk_stream_mean(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& H, const VkBufSlice& out_2048, int T);

// Layer-1 PLE gate + RMSNorm + causal dilated depthwise Conv1d (state [8192, 9]) + residual add to H.
void q4_vk_ple_gate_conv(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& H_inout, const VkBufSlice& ple_key, const VkBufSlice& ple_val,
    const VkBufSlice& norm_key_1p, const VkBufSlice& norm_query_1p, const VkBufSlice& norm_conv_1p,
    const VkBufSlice& conv_w, const VkBufSlice& conv_state,
    const VkBufSlice& gv_buf, const VkBufSlice& gvn_buf,
    int T, float eps, bool write_state = true);

// Commit `n_commit` (1..8) tokens of saved `gvn_8[8, 8192]` into `conv_state[8192, 9]` after verify_m8.
void q4_vk_ple_commit_conv(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& conv_state, const VkBufSlice& gvn_8, int n_commit);

// ---- 30L Gated DeltaNet (`q4_vk_gdn.{hpp,cpp}`) ----

// Depthwise Conv1d(k=4, 8192ch) + SiLU + L2-norm Q/K + beta/g + optional qkvz8 save for verify_m8.
void q4_vk_gdn_conv_l2_ab(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& qkvz, const VkBufSlice& ab, const VkBufSlice& conv_w,
    const VkBufSlice& conv_state, const VkBufSlice& A_log, const VkBufSlice& dt_bias,
    const VkBufSlice& q_out, const VkBufSlice& k_out, const VkBufSlice& v_out,
    const VkBufSlice& beta_out, const VkBufSlice& g_out,
    int T, bool write_state = true, const VkBufSlice& qkvz8_save_opt = {});

// Register-tiled FP32 recurrence for decode & verify (`T=1..8` or tail `< 32`).
void q4_vk_gdn_state_recur(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& q, const VkBufSlice& k, const VkBufSlice& v,
    const VkBufSlice& beta, const VkBufSlice& g,
    const VkBufSlice& S_state, const VkBufSlice& core_out,
    int T, bool write_state = true);

// Chunk-32 WY prefill (<= 24 KiB SMEM on Honeykrisp) with automatic recur fallback for tail < 32.
void q4_vk_gdn_wy_chunk32(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& q, const VkBufSlice& k, const VkBufSlice& v,
    const VkBufSlice& beta, const VkBufSlice& g,
    const VkBufSlice& S_state, const VkBufSlice& core_out,
    const VkBufSlice& wy_w, const VkBufSlice& wy_u, const VkBufSlice& wy_a,
    int T);

// Per-128-dim V-head RAW-weight RMSNorm * SiLU/sigmoid(z) gate -> `out4096[T, 4096]`.
void q4_vk_gdn_norm_gate(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& core, const VkBufSlice& qkvz_12288, const VkBufSlice& raw_norm_w,
    const VkBufSlice& out4096, int T, float eps);

// Commit `n_commit` (1..8) verified tokens into GDN `conv_state` and `S_state` for one layer.
void q4_vk_gdn_commit_layer(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& qkvz8, const VkBufSlice& q8, const VkBufSlice& k8,
    const VkBufSlice& v8, const VkBufSlice& b8, const VkBufSlice& g8,
    const VkBufSlice& conv_state, const VkBufSlice& S_state, int n_commit);

// ---- 10L QSA Sparse Attention + RotG4-256 + FP8 Indexer (`q4_vk_qsa.{hpp,cpp}`) ----

// Q/K/iQ/iK RMSNorm + 3D Interleaved mRoPE + RotG4-256 (or BF16) KV write + 4-tok FP8 Indexer pooling.
void q4_vk_qsa_prep(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& qkv_idx,
    const VkBufSlice& q_norm_1p, const VkBufSlice& k_norm_1p,
    const VkBufSlice& iq_norm_1p, const VkBufSlice& ik_norm_1p,
    int pos0, int T, int max_ctx, float rope_theta, float eps,
    const VkBufSlice& q_out, const VkBufSlice& gate_out, const VkBufSlice& iq_out,
    const VkBufSlice& k_bf16, const VkBufSlice& v_bf16, const Q4VkRotG4Layer& rotg4,
    const VkBufSlice& idx_kp_fp8, const VkBufSlice& idx_kp_sc,
    const VkBufSlice& idx_tail_k, const VkBufSlice& idx_tail_pos0, const VkBufSlice& idx_tail_len,
    const VkBufSlice& idx_tail_k_snap8_opt = {}, const VkBufSlice& idx_tail_meta_snap8_opt = {},
    const VkBufSlice& mrope_pos3_opt = {}, int rope_delta = 0);

// Indexer scoring over `complete_g = (pos+1)>>2` + exact top-512 group selection -> `sel_idx[T, 2051]`.
void q4_vk_qsa_index_select(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& iq, const VkBufSlice& idx_kp_fp8, const VkBufSlice& idx_kp_sc,
    int pos0, int T, int max_groups_cap,
    const VkBufSlice& sel_idx, const VkBufSlice& idx_scores);

// Split-K GQA-8 attention (dense or sparse via `sel_idx_opt`, RotG4-256 or BF16 KV) + inv-FWHT256 + sigmoid(gate) -> `out4096`.
void q4_vk_qsa_attn(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& q, const VkBufSlice& gate,
    const VkBufSlice& k_bf16, const VkBufSlice& v_bf16, const Q4VkRotG4Layer& rotg4,
    const VkBufSlice& sel_idx_opt, bool sparse_now, int pos0, int T, int max_ctx,
    const VkBufSlice& part_m, const VkBufSlice& part_l, const VkBufSlice& part_o,
    const VkBufSlice& out4096);

// Snapshot 8 rolling RotG4 ring slots before M=8 verify.
void q4_vk_qsa_verify_snap(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const Q4VkRotG4Layer& rotg4, const Q4VkQsaVerifyBufs& snap, int pos0);

// Restore rejected slots `[n_commit..7]` in RotG4 ring and restore indexer tail to slot `n_commit - 1`.
void q4_vk_qsa_verify_restore(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const Q4VkRotG4Layer& rotg4,
    const VkBufSlice& idx_tail_k, const VkBufSlice& idx_tail_pos0, const VkBufSlice& idx_tail_len,
    const Q4VkQsaVerifyBufs& snap, int pos0, int n_commit);

// ===================================================================================================================
// MODULE 3 (`vk-dflash-loop-steer`): DFlash2 Q8 Drafter, `steer_v1`, `LoopCD-Hidden`
// ===================================================================================================================

// ---- DFlash2 Q8/BF16 Block Drafter (`q4_vk_dflash2.{hpp,cpp}`) ----

class Q4VkDFlash2 {
 public:
  Q4VkDFlash2(yskn_vk::rt::Context& ctx, yskn_vk::rt::PipelineSet& ps, yskn_vk::rt::Transfer& xfer);
  ~Q4VkDFlash2();
  Q4VkDFlash2(const Q4VkDFlash2&) = delete;
  Q4VkDFlash2& operator=(const Q4VkDFlash2&) = delete;

  void init(const std::string& yskn_path, const Q4VkWeight& embed_tokens, int max_capture_tokens = kTmax);
  void reset(yskn_vk::rt::CommandBatch& cb);

  static constexpr size_t kv_snapshot_bytes() noexcept {
    return static_cast<size_t>(kDFlashLayers) * 2u * static_cast<size_t>(kDFlashNKV) *
           static_cast<size_t>(kDFlashWin) * static_cast<size_t>(kDFlashHD) * sizeof(uint16_t);
  }
  void save_kv_snapshot(void* dst_host) const;
  void restore_kv_snapshot(const void* src_host, int saved_kv_pos);

  int tap_slot(int layer) const noexcept;
  bool is_tap_layer(int layer) const noexcept { return tap_slot(layer) >= 0; }

  void capture_tap(yskn_vk::rt::CommandBatch& cb, int layer, const VkBufSlice& H_4stream,
                   int n_tokens = 1, int row_offset = 0);
  void capture_tap_1stream(yskn_vk::rt::CommandBatch& cb, int layer, const VkBufSlice& h_2048,
                           int n_tokens = 1, int row_offset = 0);

  void commit_kv(yskn_vk::rt::CommandBatch& cb, int n_accept, int pos0 = -1);

  void draft_block(yskn_vk::rt::CommandBatch& cb, int32_t prev_tok, int pos, int32_t out_toks[7],
                   const Q4VkWeight& lm_head,
                   const VkBufSlice& suppress_bits_opt = {}, bool suppress_active = false);

  int kv_pos() const noexcept;
  void set_kv_pos(int new_pos) noexcept;
  size_t vram_bytes() const noexcept;
  const std::array<int, kDFlashLayers>& target_layer_ids() const noexcept;
  int block_size() const noexcept;
  int mask_token_id() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// ---- Stackable Directional Steering (`q4_vk_steer.{hpp,cpp}`) ----

class Q4VkSteerEngine {
 public:
  Q4VkSteerEngine(yskn_vk::rt::Context& ctx, yskn_vk::rt::PipelineSet& ps, yskn_vk::rt::Transfer& xfer);
  ~Q4VkSteerEngine();
  Q4VkSteerEngine(const Q4VkSteerEngine&) = delete;
  Q4VkSteerEngine& operator=(const Q4VkSteerEngine&) = delete;

  void clear() noexcept;
  void add_spec(const std::string& raw_spec, int hidden_size, int num_layers);

  bool has_any() const noexcept;
  bool has_attn(int layer) const noexcept;
  bool has_ffn(int layer) const noexcept;
  int count() const noexcept;
  size_t vram_bytes() const noexcept;
  uint64_t steer_hash() const noexcept;

  void apply_attn(yskn_vk::rt::CommandBatch& cb, int layer, const VkBufSlice& y_inout, int T) const;
  void apply_ffn(yskn_vk::rt::CommandBatch& cb, int layer, const VkBufSlice& y_inout, int T) const;

  void get_cast_stats(uint64_t* out_fired, uint64_t* out_total) const;
  void reset_cast_stats();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// ---- Open-Channel Pure-Recurrence Loop Adapter (`q4_vk_loop.{hpp,cpp}`) ----

class Q4VkLoopEngine {
 public:
  Q4VkLoopEngine(yskn_vk::rt::Context& ctx, yskn_vk::rt::PipelineSet& ps, yskn_vk::rt::Transfer& xfer);
  ~Q4VkLoopEngine();
  Q4VkLoopEngine(const Q4VkLoopEngine&) = delete;
  Q4VkLoopEngine& operator=(const Q4VkLoopEngine&) = delete;

  void load(const yskn_q4::Q4LoopLoadOptions& opt, int max_tokens = kTmax);
  void unload() noexcept;

  bool on() const noexcept;
  const yskn_q4::Q4LoopConfig& config() const noexcept;
  void set_omega(float omega);
  size_t adapter_bytes() const noexcept;
  size_t scratch_bytes() const noexcept;
  bool has_mixer(int lid) const noexcept;

  void reset_state(yskn_vk::rt::CommandBatch& cb);
  int32_t get_think_state() const;
  void set_think_state(int32_t state);

  void save_anchor(yskn_vk::rt::CommandBatch& cb, const VkBufSlice& H, int M);
  void save_m0(yskn_vk::rt::CommandBatch& cb, const VkBufSlice& H, int M);
  void save_m_prev(yskn_vk::rt::CommandBatch& cb, const VkBufSlice& H, int M);
  void save_m_penult(yskn_vk::rt::CommandBatch& cb, const VkBufSlice& H, int M);

  void workspace_entry(yskn_vk::rt::CommandBatch& cb, int pass_e,
                       const VkBufSlice& s_prev, const VkBufSlice& h_out,
                       const VkBufSlice& ns_buf, const VkBufSlice& na_buf, int M);

  void cross_mixer(yskn_vk::rt::CommandBatch& cb, int lid, int pass_e,
                   const VkBufSlice& h_inout, const VkBufSlice& u_buf, int M);

  void update_think_mask(yskn_vk::rt::CommandBatch& cb, const VkBufSlice& toks, int M, bool commit_now);
  void commit_think_mask(yskn_vk::rt::CommandBatch& cb, int n_commit);

  void apply_cd_hidden(yskn_vk::rt::CommandBatch& cb, const VkBufSlice& h_inout, int M);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace yskn_q4_vk
