// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// ============================================================================
// q4_moe_lnord.cuh — H512 LNORD Trellis MoE Kernels (K=4, K=6, K=8) for Qwen4-35B-A3B
//
// Targets low-VRAM killer profiles:
//   - P4 (12 GB GPU, 8.68 GiB):      LNORD K=4 (2.0 bit/weight, 6.0 MiB/layer active @ M=1)
//   - P3 (16 GB GPU, 12.64 GiB):     LNORD K=6 (3.0 bit/weight, 9.0 MiB/layer active @ M=1)
//   - P2 (24 GB 1M ctx, 16.45 GiB):  LNORD K=8 (4.0 bit/weight, 12.0 MiB/layer active @ M=1)
//
// Key Architectural Optimizations:
//   1. Input H512 Hadamard rotation + INT8 group-512 quantization is executed
//      STRICTLY ONCE per token and shared across all 8 active experts!
//   2. Exact YASAKANI `lnord.cu` trellis code layout (`lno` uint4 tiles) decoded
//      on-the-fly through 8 KiB SMEM `s_lut[4096]` directly into INT8 Tensor Core
//      `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` via `eid` indirection!
//   3. Zero-SMEM in-warp 512-pt FWHT fuses W13 output inv-H512 + SwiGLU + W2 input
//      H512 rotation + INT8 quantization into a single register-only kernel.
//   4. W2 output inv-H512 exploits linearity: weighted sum over 8 experts in rotated
//      space first, then inv-H512 ONCE per token!
//   5. Supports M=1 direct decode, M=2..31 (esp. M=8 DFlash2 verify) single-tile
//      expert-grouped execution (1x weight read!), and M>=32 Prefill grouped TC GEMM.
// ============================================================================
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

// ---- Self-contained V100 (sm_70) + AMD ROCm HIP (gfx1100/gfx1201) portability macros ----
#ifndef Q4_IS_HIP
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(YSKN_HIP)
#define Q4_IS_HIP 1
#else
#define Q4_IS_HIP 0
#endif
#endif

#ifndef Q4_FORCE_SM70
#if defined(YSKN_FORCE_SM70_PATH) && (YSKN_FORCE_SM70_PATH + 0)
#define Q4_FORCE_SM70 1
#else
#define Q4_FORCE_SM70 0
#endif
#endif

#ifndef Q4_FORCE_AMD_SIM
#if defined(YSKN_FORCE_AMD_SIM_PATH) && (YSKN_FORCE_AMD_SIM_PATH + 0)
#define Q4_FORCE_AMD_SIM 1
#else
#define Q4_FORCE_AMD_SIM 0
#endif
#endif

#ifndef Q4_NO_PTX
#if Q4_IS_HIP || Q4_FORCE_AMD_SIM
#define Q4_NO_PTX 1
#else
#define Q4_NO_PTX 0
#endif
#endif

#ifndef Q4_HAS_SM80
#if !Q4_NO_PTX && !Q4_FORCE_SM70 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define Q4_HAS_SM80 1
#else
#define Q4_HAS_SM80 0
#endif
#endif

#ifndef Q4_HAS_SM90
#if !Q4_NO_PTX && !Q4_FORCE_SM70 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define Q4_HAS_SM90 1
#else
#define Q4_HAS_SM90 0
#endif
#endif

#ifndef Q4_HAS_SM120
#if !Q4_NO_PTX && !Q4_FORCE_SM70 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#define Q4_HAS_SM120 1
#else
#define Q4_HAS_SM120 0
#endif
#endif

#ifndef Q4_PORTABLE_BF16
#if !Q4_HAS_SM80
#define Q4_PORTABLE_BF16 1
#else
#define Q4_PORTABLE_BF16 0
#endif
#endif

namespace yskn_q4 {

// Optional LNORD Shared Expert (slot 8) fused directly into MoE W13 / SwiGLU / W2 / Combine!
// Works for BOTH same-K (p2: 8+8) AND mixed-K (p3: 6+8, p4: 4+6) in 1 single 144/170-CTA wave!
struct Q4MoeLnordShared {
  bool enabled = false;
  int K_sh = 0;                        // 6 or 8
  const uint4*    gu_lno    = nullptr; // [1024, 2048] LNORD lno
  const uint16_t* gu_lut8   = nullptr; // [4096]
  const float*    gu_tau    = nullptr; // [1024]
  const uint4*    down_lno  = nullptr; // [2048, 512] LNORD lno
  const uint16_t* down_lut8 = nullptr; // [4096]
  const float*    down_tau  = nullptr; // [2048]
  const float*    sh_g      = nullptr; // [T] precomputed sigmoid(dot(x, sh_gate))
};

// Optional Fused MLP HC Combine + Next Attn HC Norm (eliminates d_y_ round-trip + mlp HC_comb launch!)
struct Q4MoeLnordHcDesc {
  float*       H           = nullptr;  // [T, 4, 2048] updated in-place: H += inj4 * y
  const float* inj4        = nullptr;  // [T, 4]
  const float* next_w1p    = nullptr;  // [4, 2048] (nullptr -> skip next norm)
  float*       Hn_next     = nullptr;  // [T, 4, 2048]
  __half*      Hn_h_next   = nullptr;  // optional
  int32_t*     Hn_qx_next  = nullptr;  // optional
  float*       Hn_xsc_next = nullptr;  // optional
  float        eps         = 1e-6f;
  // Optional unrotated shared-expert residual added AFTER inv-H512 (e.g. p1_max32 Q8_32 shared expert!)
  const float* sh_out_unrot = nullptr; // [T, 2048] (already in unrotated space!)
  const float* sh_g_unrot   = nullptr; // [T] sigmoid gate for sh_out_unrot
  cudaEvent_t  ev_sh_ready  = nullptr; // optional event to wait right before combine_hc_norm (concurrent shared stream!)
#if defined(YSKN_HIP_RDNA4)
  // Optional M=1 Q8_32 shared expert fused into LNORD W13 (sh_gu+swiglu_q8) & W2 (sh_down)
  const int8_t*  sh_gu_wq         = nullptr;
  const __half*  sh_gu_ws         = nullptr;
  const int8_t*  sh_down_wq       = nullptr;
  const __half*  sh_down_ws       = nullptr;
  const int32_t* sh_in_qx         = nullptr;
  const float*   sh_in_xsc        = nullptr;
  int32_t*       sh_act_qx        = nullptr;
  float*         sh_act_xsc       = nullptr;
  float*         sh_out_dst       = nullptr;
  bool           sh_gu_contiguous = false;
  uint32_t*      arrived_hip      = nullptr;  // >= 8 zero-init uint32s: [0..7]=W13 per-slot counters
#endif
};

// Byte size of one LNORD matrix [N, Kc] at trellis width K in {4, 6, 8}
inline size_t q4_lnord_matrix_bytes(int N, int Kc, int K) {
  return static_cast<size_t>(N) * static_cast<size_t>(Kc) * static_cast<size_t>(K) / 16u;
}

struct Q4MoeLnordWeights {
  int K = 6;        // Legacy symmetric default: 4 (2-bit), 6 (3-bit), or 8 (4-bit)
  int K_w13 = 0;    // Optional asymmetric W13 trellis width in {4, 6, 8}; 0 -> falls back to K
  int K_w2 = 0;     // Optional asymmetric W2  trellis width in {4, 6, 8}; 0 -> falls back to K
  int E = 256;
  int H = 2048;     // multiple of 512
  int I = 512;      // multiple of 512

  int effective_k_w13() const noexcept { return (K_w13 > 0) ? K_w13 : K; }
  int effective_k_w2() const noexcept { return (K_w2 > 0) ? K_w2 : K; }

  // W13 per expert: [E, 2*I, H] where rows [0..I-1]=gate, rows [I..2*I-1]=up
  const uint4*    w13_lno  = nullptr; // E * q4_lnord_matrix_bytes(2*I, H, effective_k_w13())
  const uint16_t* w13_lut8 = nullptr; // [4096] shared (w13_lut_stride=0) or [E, 4096] (stride=4096)
  int             w13_lut_stride = 0;
  const float*    w13_tau  = nullptr; // [E, 2*I] = row_scale * lut_gamma(K_w13)

  // W2 per expert: [E, H, I]
  const uint4*    w2_lno   = nullptr; // E * q4_lnord_matrix_bytes(H, I, effective_k_w2())
  const uint16_t* w2_lut8  = nullptr; // [4096] shared (w2_lut_stride=0) or [E, 4096] (stride=4096)
  int             w2_lut_stride = 0;
  const float*    w2_tau   = nullptr; // [E, H] = row_scale * lut_gamma(K_w2)

  // Experimental expert cache: optional per-expert code pointers [E] in device memory. When non-null, the decode (T==1) kernels
  // read expert e's codes at w13_eptr[e] / w2_eptr[e] instead of w13_lno + e*stride (other paths still use the base).
  const uint4* const* w13_eptr = nullptr;
  const uint4* const* w2_eptr  = nullptr;
  // Same tables for the T > 1 kernels (prompt reads, verify blocks). They only read the tables; nothing resolves or fills
  // the cache when T > 1, so they see whatever decode left in the slots. nullptr = base pointer (default).
  const uint4* const* w13_eptr_mt = nullptr;
  const uint4* const* w2_eptr_mt  = nullptr;
  // True when this layer's routed-expert codes live in pinned host RAM (YSKN_Q4_HOST_EXPERT_LAYERS). Lets the prefill pick
  // a slicing that suits PCIe-bound reads (YSKN_Q4_PF_TILE64=host) without changing the result.
  bool experts_in_host = false;

  // Shared H512 rotation signs (+1 / -1 as int8_t)
  const int8_t* sg_in_w13  = nullptr; // [H=2048] REQUIRED (input rotation shared by all 8 experts!)
  const int8_t* sg_out_g   = nullptr; // [I=512]  OPTIONAL (nullptr -> no W13 gate output rotation)
  const int8_t* sg_out_u   = nullptr; // [I=512]  OPTIONAL (nullptr -> no W13 up output rotation)
  const int8_t* sg_in_w2   = nullptr; // [I=512]  REQUIRED (input rotation for W2)
  const int8_t* sg_out_w2  = nullptr; // [H=2048] OPTIONAL (nullptr -> no W2 output rotation; shared!)
};

// Optional admission history. Count visits to this layer, not global router calls:
// loop passes may visit some layers more often than others.
struct Q4XHistory {
  unsigned long long visits;
  unsigned long long missed[256];  // last miss, zero means never
  unsigned long long reused_at;     // last immediately reused cold batch
  bool cold_batch;
};

// Experimental: VRAM cache of routed experts for the layers whose codes live in pinned mapped host RAM.
// Global LRU over S slots (one expert = its w13 + w2 codes). Decode (T==1) only: after the router, a 1-block kernel
// resolves the 8 experts (hit -> slot; admitted miss -> LRU; bypass -> mapped host codes) and points the
// per-expert pointer tables at the slots; a second kernel copies the missing experts from host RAM. Codes in host RAM stay
// complete, so prompt/verify paths (base pointer) are unchanged. Keys are l*256+e with l = layer - L0.
struct Q4XCache {
  int M = 0;                    // cached layers (the last M)
  int S = 0;                    // slots (>= 16)
  int L0 = 0;                   // first cached layer id
  int32_t* map = nullptr;       // [M*256] slot or -1
  int32_t* owner = nullptr;     // [S] key or -1
  unsigned long long* stamp = nullptr;  // [S] last use (0 = never); 64-bit: the clock ticks once per cached-layer call and
                                        // must never wrap (a wrapped clock could make a slot used by this call the LRU victim)
  unsigned long long* clock = nullptr;  // [1]
  int32_t* miss = nullptr;      // [1 + 2*8]: n, then (slot, key)
  unsigned long long* stats = nullptr;  // hits, misses (including bypass), invariant violations, bypasses
  Q4XHistory* history = nullptr;  // [M], allocated only for repeat-miss admission
  int window = 0;                // layer visits, 0 = admit every miss
  int check = 0;                // 1 = verify map/owner/eptr after every resolve (debug, slow)
  const uint4** eptr13 = nullptr;       // [M*256] per-expert w13 pointers (slot or host base)
  const uint4** eptr2 = nullptr;        // [M*256]
  const uint4* const* base13 = nullptr; // [M] device-mapped host codes per layer
  const uint4* const* base2 = nullptr;  // [M]
  const unsigned long long* n13 = nullptr;  // [M] uint4 per expert (w13)
  const unsigned long long* n2 = nullptr;   // [M]
  uint4* pool13 = nullptr;
  uint4* pool2 = nullptr;
  unsigned long long slot13 = 0;  // uint4 per slot (max over layers)
  unsigned long long slot2 = 0;
};

void launch_q4_xcache_resolve_fill(const Q4XCache& c, int l, const uint32_t* d_eid, cudaStream_t s);
// Invariants: every slot v with owner[v] = key >= 0 has map[key] == v and eptr13/2[key] pointing at slot v; every key with
// map[key] == v >= 0 has owner[v] == key; every key with map[key] == -1 has eptr13/2[key] at its host base.

struct Q4MoeLnordWorkspace {
  static constexpr int kE = 256;
  static constexpr int kTopK = 8;

  int max_T = 0;

  // Grouping metadata
  int32_t* d_gcount = nullptr;
  int32_t* d_gexp   = nullptr;
  int32_t* d_goff   = nullptr;
  int32_t* d_gpairs = nullptr;
  int32_t* d_cnt    = nullptr;
  int32_t* d_wpos   = nullptr;

  // Rotated & quantized activations
  int8_t* d_qx_in     = nullptr; // [max_T, H]
  float*  d_alpha_in  = nullptr; // [max_T, H/512]
  float*  d_gu_rot    = nullptr; // [max_T * 8, 2*I]
  int8_t* d_qx_act    = nullptr; // [max_T * 8, I]
  float*  d_alpha_act = nullptr; // [max_T * 8, I/512]
  float*  d_pair_out  = nullptr; // [max_T * 8, H]

  cudaError_t allocate(int max_tokens, int H = 2048, int I = 512);
  void free_all();
};

// Ultra-Fast Fused-9 Single-Wave M=1 & 170-CTA Persistent M=2..32 LNORD MoE + Shared + MLP HC_combine_norm!
//   - If `pre_rotated_in == true`, consumes ws.d_qx_in / ws.d_alpha_in directly (skips rot_in_a8!).
//   - If `sh_opt && sh_opt->enabled && T <= 32`, fuses Shared Expert (slot 8) into W13/SwiGLU/W2/Combine!
//   - If `hc_opt != nullptr`, fuses Combine + inv-H512 + MLP HC_combine + next Attn HC_norm (skips `out`!).
void launch_q4_moe_lnord_fused9(
    const float* x,                // [T, H]
    const uint32_t* d_eid,         // [T, 8]
    const float* d_ew,             // [T, 8]
    const Q4MoeLnordWeights& W,
    const Q4MoeLnordShared* sh_opt,
    const Q4MoeLnordHcDesc* hc_opt,
    float* out_opt,                // [T, H] (required when hc_opt == nullptr)
    int T, int K_top,
    bool pre_rotated_in,
    Q4MoeLnordWorkspace& ws,
    cudaStream_t s,
    bool pre_grouped = false);

}  // namespace yskn_q4
