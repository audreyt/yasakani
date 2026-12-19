// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// ============================================================================
// q4_moe_lnord.cu — H512 LNORD Trellis MoE Kernels (K=4 / K=6 / K=8)
//   - Token-shared input H512 rotation (1x per token, shared across 8 experts!)
//   - Exact YASAKANI LNORD trellis bit-decode + INT8 TC mma.m16n8k32
//   - Direct eid indirection for M=1, expert-grouped TC reuse for M=8 & Prefill
// ============================================================================
#include "q4_moe_lnord.cuh"
#include "q4_quant_dev.cuh"
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace yskn_q4 {

cudaError_t Q4MoeLnordWorkspace::allocate(int max_tokens, int H, int I) {
  free_all();
  max_T = max_tokens;
  const size_t max_pairs = static_cast<size_t>(max_tokens) * kTopK;
  const size_t max_slots = static_cast<size_t>(max_tokens) * (kTopK + 1);  // +1 slot for fused Shared Expert!
  const size_t max_slices = static_cast<size_t>(kE) + (max_pairs + 31) / 32 + 16;
  auto alloc = [](auto** p, size_t bytes) -> cudaError_t {
    return cudaMalloc(reinterpret_cast<void**>(p), std::max<size_t>(bytes, 256));
  };
  cudaError_t e = cudaSuccess;
  if ((e = alloc(&d_gcount,    sizeof(int32_t))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_gexp,      kE * sizeof(int32_t))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_goff,      (kE + 1) * sizeof(int32_t))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_gpairs,    max_pairs * sizeof(int32_t))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_cnt,       (kE + 4 + 3 * max_slices) * sizeof(int32_t))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_wpos,      kE * sizeof(int32_t))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_qx_in,     static_cast<size_t>(max_tokens) * H * sizeof(int8_t))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_alpha_in,  static_cast<size_t>(max_tokens) * (H / 512) * sizeof(float))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_gu_rot,    max_slots * (2 * I) * sizeof(float))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_qx_act,    max_slots * I * sizeof(int8_t))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_alpha_act, max_slots * (I / 512) * sizeof(float))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_pair_out,  max_slots * H * sizeof(float))) != cudaSuccess) goto fail;
  return cudaSuccess;
fail:
  free_all();
  return e;
}

void Q4MoeLnordWorkspace::free_all() {
  auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
  freep(d_gcount); freep(d_gexp); freep(d_goff); freep(d_gpairs);
  freep(d_cnt); freep(d_wpos);
  freep(d_qx_in); freep(d_alpha_in); freep(d_gu_rot);
  freep(d_qx_act); freep(d_alpha_act); freep(d_pair_out);
  max_T = 0;
}

namespace {

constexpr float LNO_K512 = 0.044194173824159216f;  // 1 / sqrt(512)

inline bool lno_evict_m8_enabled() {
  static int cached = -1;
  if (cached < 0) {
    const char* v = std::getenv("YSKN_Q4_MOE_EVICT_M8");
    cached = (v && v[0] == '1') ? 1 : 0;
  }
  return cached != 0;
}

// Tile64 is opt-in and CUDA SM80+ only; keep the legacy dispatch untouched otherwise.
// YSKN_Q4_PF_TILE64 (read once): unset/0 = 32-pair slices (default); 1 = 64-pair slices on every layer; host = only on layers
// whose experts are in host RAM (measured: faster there, slower on VRAM-resident layers of a 24 GB card). Any other value = off.
enum class LnoTile64Mode { Off, All, Host };

inline LnoTile64Mode lno_prefill_tile64_mode_env() {
  static const LnoTile64Mode mode = [] {
    const char* v = std::getenv("YSKN_Q4_PF_TILE64");
    if (v && std::strcmp(v, "1") == 0) return LnoTile64Mode::All;
    if (v && std::strcmp(v, "host") == 0) return LnoTile64Mode::Host;
    return LnoTile64Mode::Off;
  }();
  return mode;
}

#if !Q4_IS_HIP && !Q4_NO_PTX && !Q4_FORCE_SM70 && !defined(YSKN_HIP_RDNA4)
template <int K, bool IsW2>
__global__ void k_q4_moe_lnord_prefill_tile64(
    const uint4* __restrict__, const uint4* const* __restrict__, const uint16_t* __restrict__, int, const float* __restrict__,
    const float* __restrict__, int32_t* __restrict__, const int32_t* __restrict__, const int32_t* __restrict__,
    const int32_t* __restrict__, const int32_t* __restrict__, const int8_t* __restrict__, const float* __restrict__,
    float* __restrict__);
#endif

// Uses tile64 for this layer only if the mode asks for it and the loaded image really runs the SM80 body of the tile64 kernel
// (q4_runtime_has_sm80 also rejects a PTX older than 8.0, where the body is compiled out).
inline bool lno_prefill_use_tile64(bool experts_in_host) {
#if !Q4_IS_HIP && !Q4_NO_PTX && !Q4_FORCE_SM70 && !defined(YSKN_HIP_RDNA4)
  const LnoTile64Mode mode = lno_prefill_tile64_mode_env();
  if (mode == LnoTile64Mode::Off || (mode == LnoTile64Mode::Host && !experts_in_host)) return false;
  return q4_runtime_has_sm80(k_q4_moe_lnord_prefill_tile64<8, false>);
#else
  (void)experts_in_host;
  return false;
#endif
}

// ---- Portable load / PDL / bit-op wrappers (zero PTX on Q4_NO_PTX; zero sm_90+ on Q4_FORCE_SM70) ----
__device__ __forceinline__ float lb_warp_sum(float v) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
#else
  return q4_warp_sum(v);
#endif
}

__device__ __forceinline__ uint4 lb_ld_evict_u4(const uint4* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return __ldg(p);
#else
  return q4_ld_evict_u4(p);
#endif
}

__device__ __forceinline__ uint4 lb_ldl2pf_u4(const uint4* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return __ldg(p);
#else
  return q4_ldl2pf_u4(p);
#endif
}

__device__ __forceinline__ float4 lb_ldro_f4(const float4* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return __ldg(p);
#else
  return q4_ldro_f4(p);
#endif
}

__device__ __forceinline__ int32_t lb_ldro_s8(const int8_t* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return static_cast<int32_t>(__ldg(p));
#else
  return q4_ldro_s8(p);
#endif
}

__device__ __forceinline__ uint32_t lb_load_sign16_mask(const int8_t* __restrict__ sp, int lane) {
  if (!sp) return 0u;
  uint32_t mask = 0u;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int32_t s = lb_ldro_s8(sp + lane + 32 * i);
    mask |= (static_cast<uint32_t>(s) >> 31) << i;
  }
  return mask;
}

__device__ __forceinline__ float lb_apply_sign_bit(float v, uint32_t mask, int i) {
  const uint32_t flip = (mask << (31 - i)) & 0x80000000u;
  return __uint_as_float(__float_as_uint(v) ^ flip);
}

__device__ __forceinline__ uint4 lb_ldca_u4(const uint4* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return *p;
#else
  return q4_ldca_u4(p);
#endif
}

__device__ __forceinline__ float4 lb_ldca_f4(const float4* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return *p;
#else
  return q4_ldca_f4(p);
#endif
}

__device__ __forceinline__ float lb_ldca_f32(const float* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return *p;
#else
  return q4_ldca_f32(p);
#endif
}

__device__ __forceinline__ uint32_t lb_ldca_u32(const uint32_t* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return *p;
#else
  return q4_ldca_u32(p);
#endif
}

__device__ __forceinline__ int32_t lb_ldca_i32(const int32_t* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return *p;
#else
  return q4_ldca_i32(p);
#endif
}

__device__ __forceinline__ float lb_ldcg_f32(const float* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return *p;
#else
  return q4_ldcg_f32(p);
#endif
}

__device__ __forceinline__ uint32_t lb_ldcg_u32(const uint32_t* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return *p;
#else
  return q4_ldcg_u32(p);
#endif
}

__device__ __forceinline__ int32_t lb_ldcg_i32(const int32_t* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return *p;
#else
  return q4_ldcg_i32(p);
#endif
}

__device__ __forceinline__ float4 lb_ldcg_f4(const float4* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return *p;
#else
  return q4_ldcg_f4(p);
#endif
}

__device__ __forceinline__ void lb_pdl_wait() {
#if Q4_HAS_SM90
  q4_pdl_wait();
#endif
}

__device__ __forceinline__ void lb_pdl_trigger() {
#if Q4_HAS_SM90
  q4_pdl_trigger();
#endif
}

inline bool lb_pdl_enabled(int domain_bit) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  (void)domain_bit;
  return false;
#else
  return q4_pdl_enabled(domain_bit);
#endif
}

template <int DomainBit = 0, typename KernelFn, typename... Args>
inline void lb_launch_pdl(dim3 grid, dim3 block, size_t smem, cudaStream_t s, KernelFn fn, Args... args) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  fn<<<grid, block, smem, s>>>(args...);
#else
  q4_launch_pdl<DomainBit>(grid, block, smem, s, fn, args...);
#endif
}

__device__ __forceinline__ unsigned lb_funnelshift_r(unsigned lo, unsigned hi, unsigned shift) {
#if Q4_NO_PTX
  const unsigned s = shift & 31u;
  return s ? ((lo >> s) | (hi << (32u - s))) : lo;
#else
  return __funnelshift_r(lo, hi, shift);
#endif
}

__device__ __forceinline__ unsigned lb_pack_u16x2(unsigned v0, unsigned v1) {
#if Q4_NO_PTX
  return (v0 & 0xFFFFu) | (v1 << 16);
#else
  return __byte_perm(v0, v1, 0x5410u);
#endif
}

__device__ __forceinline__ __half2 lb_floats2half2_rn(float a, float b) {
#if Q4_IS_HIP
  return __halves2half2(__float2half_rn(a), __float2half_rn(b));
#else
  return __floats2half2_rn(a, b);
#endif
}

template <bool EvictFirst = true>
__device__ __forceinline__ uint4 lno_ld_u4(const uint4* p) {
  if constexpr (EvictFirst) return lb_ld_evict_u4(p);
  else return lb_ldl2pf_u4(p);
}

#if defined(YSKN_HIP_RDNA4)
using lno_v4u_hip = uint32_t __attribute__((ext_vector_type(4)));
using lno_v4i_hip = int __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 lno_ldcs_u4(const uint4* p) {
  const lno_v4u_hip v = __builtin_nontemporal_load(reinterpret_cast<const lno_v4u_hip*>(p));
  return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ int4 lno_nt_i4_hip(const int4* p) {
  const lno_v4i_hip v = __builtin_nontemporal_load(reinterpret_cast<const lno_v4i_hip*>(p));
  return make_int4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ int lno_dp4_u4_hip(int4 wv, int4 xv) {
  int d = 0;
  d = yskn_hip::dp4a_ss(static_cast<unsigned>(wv.x), static_cast<unsigned>(xv.x), d);
  d = yskn_hip::dp4a_ss(static_cast<unsigned>(wv.y), static_cast<unsigned>(xv.y), d);
  d = yskn_hip::dp4a_ss(static_cast<unsigned>(wv.z), static_cast<unsigned>(xv.z), d);
  d = yskn_hip::dp4a_ss(static_cast<unsigned>(wv.w), static_cast<unsigned>(xv.w), d);
  d += __shfl_xor_sync(0xffffffffu, d, 1);
  return d;
}
#else
__device__ __forceinline__ uint4 lno_ldcs_u4(const uint4* p) {
  return lb_ldl2pf_u4(p);  // Normal L2::256B for M>=2 / prefill (L2 reuse across tokens/rounds!)
}
#endif

#if defined(YSKN_HIP_RDNA4)
// Bit-field extraction used by the RDNA 4 dp4a tile paths (0.6.5 replaced it with a funnel-shift decode on CUDA).
template <int K>
__device__ __forceinline__ unsigned lno_field(const unsigned* w, int i) {
  if constexpr (K == 4) {
    const unsigned v = w[i >> 1];
    return (i & 1) ? (v >> 16) : (v & 0xFFFFu);
  } else {
    constexpr int FB = 4 * K;
    const int bit = FB * i, wi = bit >> 5, sh = bit & 31;
    unsigned v = w[wi] >> sh;
    if (sh + FB > 32) v |= w[wi + 1] << (32 - sh);
    if constexpr (FB >= 32) return v;
    else return v & ((1u << FB) - 1u);
  }
}
#endif

__device__ __forceinline__ float lno_round_f16(float f) {
  return __half2float(__float2half_rn(f));
}

// Register-only in-warp 512-point Sylvester Walsh-Hadamard Transform (16 elems/lane, 0 SMEM, 0 sync!)
__device__ __forceinline__ void lno_wfwht512(float (&x)[16]) {
  const int lane = threadIdx.x & 31;
  #pragma unroll
  for (int h = 1; h < 32; h <<= 1) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float q = __shfl_xor_sync(0xffffffffu, x[i], h);
      x[i] = (lane & h) ? __fsub_rn(q, x[i]) : __fadd_rn(x[i], q);
    }
  }
  #pragma unroll
  for (int k = 1; k < 16; k <<= 1) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      if (!(i & k)) {
        const float a = x[i], b = x[i | k];
        x[i]     = __fadd_rn(a, b);
        x[i | k] = __fsub_rn(a, b);
      }
    }
  }
}

// Quantize in-warp rotated 512-vec to INT8 [-127, 127] + FP32 scale `alpha` (matching a8_prologue.cuh!)
__device__ __forceinline__ void lno_wa8_tail(float (&x)[16], int8_t* qx, float* alpha) {
  lno_wfwht512(x);
  const int lane = threadIdx.x & 31;
  unsigned mx = 0u;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    x[i] = lno_round_f16(__fmul_rn(x[i], LNO_K512));
    mx = max(mx, __float_as_uint(fabsf(x[i])));
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  }
  const float al = __fdiv_rn(__uint_as_float(mx), 127.0f);
  if (lane == 0) *alpha = al;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float r = (al > 0.0f) ? __fdiv_rn(x[i], al) : 0.0f;
    int q = __float2int_rn(r);
    q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
    qx[lane + 32 * i] = static_cast<int8_t>(q);
  }
}

// Exact zero-dependency byte-offset funnel-shift trellis bit-unpacking for K=4/6/8 (100% bit-exact!).
// Eliminates loop-carried q0/q1 chain, folds <<1 byte-offset into SHF.R (0 IMAD.SHL!), packs LUT via PRMT!
template <int K>
__device__ __forceinline__ void lno_decode_pair_step(
    const unsigned* w, unsigned q0_init, int m,
    const uint16_t* s_lut, unsigned& a_lo, unsigned& a_hi) {
  unsigned b0, b1, b2, b3;
  if constexpr (K == 8) {
    const unsigned wm = w[m];
    b0 = (m == 0) ? (((q0_init << 1) | (wm << 5)) & 0x1FFEu)
                  : (lb_funnelshift_r(w[m - 1], wm, 27) & 0x1FFEu);
    b1 = (wm >> 3) & 0x1FFEu;
    b2 = (wm >> 11) & 0x1FFEu;
    b3 = (wm >> 19) & 0x1FFEu;
  } else if constexpr (K == 6) {
    unsigned V2;
    if (m == 0) {
      V2 = (q0_init << 1) | (w[0] << 7);
    } else if (m == 7) {
      V2 = w[5] >> 1;
    } else {
      const int bit = 24 * m - 7;
      V2 = lb_funnelshift_r(w[bit >> 5], w[(bit >> 5) + 1], static_cast<unsigned>(bit & 31));
    }
    b0 = V2 & 0x1FFEu;
    b1 = (V2 >> 6) & 0x1FFEu;
    b2 = (V2 >> 12) & 0x1FFEu;
    b3 = (V2 >> 18) & 0x1FFEu;
  } else {  // K == 4
    unsigned V2;
    if (m == 0) {
      V2 = (q0_init << 1) | (w[0] << 9);
    } else if ((m & 1) == 1) {
      V2 = w[m >> 1] >> 7;
    } else {
      const int wi = (m >> 1) - 1;
      V2 = lb_funnelshift_r(w[wi], w[wi + 1], 23);
    }
    b0 = V2 & 0x1FFEu;
    b1 = (V2 >> 4) & 0x1FFEu;
    b2 = (V2 >> 8) & 0x1FFEu;
    b3 = (V2 >> 12) & 0x1FFEu;
  }
  const uint8_t* lut_b = reinterpret_cast<const uint8_t*>(s_lut);
  const unsigned v0 = static_cast<unsigned>(*reinterpret_cast<const uint16_t*>(lut_b + b0));
  const unsigned v1 = static_cast<unsigned>(*reinterpret_cast<const uint16_t*>(lut_b + b1));
  const unsigned v2 = static_cast<unsigned>(*reinterpret_cast<const uint16_t*>(lut_b + b2));
  const unsigned v3 = static_cast<unsigned>(*reinterpret_cast<const uint16_t*>(lut_b + b3));
  a_lo = lb_pack_u16x2(v0, v1);
  a_hi = lb_pack_u16x2(v2, v3);
}

template <int K>
__device__ __forceinline__ void lno_decode_a4(
    const unsigned* w, unsigned q0_init, unsigned q1_init, int m,
    const uint16_t* s_lut, unsigned (&A)[4]) {
  lno_decode_pair_step<K>(w,     q0_init, m, s_lut, A[0], A[2]);
  lno_decode_pair_step<K>(w + K, q1_init, m, s_lut, A[1], A[3]);
}

#if !Q4_HAS_SM80
// Delayed-reduction LNORD 512-group dp4a/sudot4 accumulator for V100 (sm_70) & AMD RDNA 3/4:
//   Eliminates per-step MMA emulation shuffles (12 shuffles ONCE per 512-group instead of 192!).
struct LnoAcc8 {
  int a0[8], a2[8];
  __device__ __forceinline__ void reset() {
    #pragma unroll
    for (int n = 0; n < 8; ++n) { a0[n] = 0; a2[n] = 0; }
  }
  __device__ __forceinline__ void step(const unsigned* A, uint2 b, int tig, int ng) {
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
      if (n < ng) {
        const int src_b = (n << 2) | tig;
        const int bx = static_cast<int>(__shfl_sync(0xffffffffu, b.x, src_b));
        const int by = static_cast<int>(__shfl_sync(0xffffffffu, b.y, src_b));
        a0[n] = q4_dp4a_s8(static_cast<int>(A[0]), bx, q4_dp4a_s8(static_cast<int>(A[2]), by, a0[n]));
        a2[n] = q4_dp4a_s8(static_cast<int>(A[1]), bx, q4_dp4a_s8(static_cast<int>(A[3]), by, a2[n]));
      }
    }
  }
  __device__ __forceinline__ void finalize(int* d, int tig) {
    d[0] = q4_reduce_scatter4_i32(a0[0], a0[2], a0[4], a0[6], tig);
    d[1] = q4_reduce_scatter4_i32(a0[1], a0[3], a0[5], a0[7], tig);
    d[2] = q4_reduce_scatter4_i32(a2[0], a2[2], a2[4], a2[6], tig);
    d[3] = q4_reduce_scatter4_i32(a2[1], a2[3], a2[5], a2[7], tig);
  }
};
#endif

__device__ __forceinline__ void lno_mma_s8(int* d, const unsigned* a, uint2 b) {
#if Q4_HAS_SM80
#if defined(YSKN_HIP_RDNA4)
  { int _d[4] = {d[0], d[1], d[2], d[3]}; const unsigned _a[4] = {a[0], a[1], a[2], a[3]}; yskn_hip::mma_s8s8_wmma(_d, _a, b.x, b.y); d[0] = _d[0]; d[1] = _d[1]; d[2] = _d[2]; d[3] = _d[3]; }
#else
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
#endif
#else
  // Bit-exact m16n8k32.s8.s8.s32 fallback using native q4_dp4a_s8 (Volta IDP.4A / RDNA3-4 v_dot4_i32_iu8)
  const int tig = static_cast<int>(threadIdx.x) & 3;
  int r0_e[4], r0_o[4], r1_e[4], r1_o[4];
  #pragma unroll
  for (int g = 0; g < 4; ++g) {
    const int ce = ((2 * g) << 2) | tig;
    const int be0 = static_cast<int>(__shfl_sync(0xffffffffu, b.x, ce));
    const int be1 = static_cast<int>(__shfl_sync(0xffffffffu, b.y, ce));
    r0_e[g] = q4_dp4a_s8(static_cast<int>(a[0]), be0, q4_dp4a_s8(static_cast<int>(a[2]), be1, 0));
    r1_e[g] = q4_dp4a_s8(static_cast<int>(a[1]), be0, q4_dp4a_s8(static_cast<int>(a[3]), be1, 0));
    const int co = ((2 * g + 1) << 2) | tig;
    const int bo0 = static_cast<int>(__shfl_sync(0xffffffffu, b.x, co));
    const int bo1 = static_cast<int>(__shfl_sync(0xffffffffu, b.y, co));
    r0_o[g] = q4_dp4a_s8(static_cast<int>(a[0]), bo0, q4_dp4a_s8(static_cast<int>(a[2]), bo1, 0));
    r1_o[g] = q4_dp4a_s8(static_cast<int>(a[1]), bo0, q4_dp4a_s8(static_cast<int>(a[3]), bo1, 0));
  }
  d[0] += q4_reduce_scatter4_i32(r0_e[0], r0_e[1], r0_e[2], r0_e[3], tig);
  d[1] += q4_reduce_scatter4_i32(r0_o[0], r0_o[1], r0_o[2], r0_o[3], tig);
  d[2] += q4_reduce_scatter4_i32(r1_e[0], r1_e[1], r1_e[2], r1_e[3], tig);
  d[3] += q4_reduce_scatter4_i32(r1_o[0], r1_o[1], r1_o[2], r1_o[3], tig);
#endif
}

// ============================================================================
// Stage 0: Token-Shared Input H512 Rotation + INT8 Group-512 Quantization
//   Executed STRICTLY ONCE per token, shared across all 8 active experts!
//   Grid: (T), Block: 128 (4 warps = 4 blocks of 512 for H=2048!)
//   NOTE: Mutable `x` MUST use q4_ldca_f32 (never __ldg!) for Blackwell PDL safety!
// ============================================================================
template <bool UsePDL>
__global__ void __launch_bounds__(128)
k_q4_lnord_rot_in_a8(
    const float* x,                       // [T, 2048] (mutable!)
    const int8_t* __restrict__ sg_in,     // [2048] (+1/-1)
    int8_t* __restrict__ qx,              // [T, 2048]
    float* __restrict__ alpha) {          // [T, 4]
  const int t    = static_cast<int>(blockIdx.x);
  const int g    = threadIdx.x >> 5;      // 0..3
  const int lane = threadIdx.x & 31;      // 0..31
  const float*  xp = x + static_cast<size_t>(t) * 2048 + g * 512;
  const int8_t* sp = sg_in + g * 512;

  const uint32_t sg_mask = lb_load_sign16_mask(sp, lane);
  if constexpr (UsePDL) lb_pdl_wait();

  float v[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    v[i] = lb_apply_sign_bit(lb_ldca_f32(xp + lane + 32 * i), sg_mask, i);
  }
  if constexpr (UsePDL) lb_pdl_trigger();
  lno_wa8_tail(v, qx + static_cast<size_t>(t) * 2048 + g * 512,
                  alpha + static_cast<size_t>(t) * 4 + g);
}

// ============================================================================
// Expert Groupers (identical lightweight CUDA-Graph-safe design, PDL-coherent!)
// ============================================================================
template <bool UsePDL>
__global__ void __launch_bounds__(256)
k_lno_group_small(
    const uint32_t* eid, int n_pairs,
    int32_t* __restrict__ gcount, int32_t* __restrict__ gexp,
    int32_t* __restrict__ goff, int32_t* __restrict__ gpairs) {
  __shared__ uint16_t s_eid[512];
  __shared__ int32_t  s_poff[8], s_eoff[8];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if constexpr (UsePDL) lb_pdl_wait();
  for (int i = tid; i < n_pairs; i += 256) s_eid[i] = static_cast<uint16_t>(lb_ldca_u32(eid + i));
  __syncthreads();
  int32_t cnt = 0;
  for (int i = 0; i < n_pairs; ++i) cnt += (s_eid[i] == static_cast<uint16_t>(tid)) ? 1 : 0;
  const int32_t act = (cnt > 0) ? 1 : 0;
  int32_t pin = cnt, ein = act;
  #pragma unroll
  for (int off = 1; off <= 16; off <<= 1) {
    const int32_t up = __shfl_up_sync(0xffffffffu, pin, off);
    const int32_t ue = __shfl_up_sync(0xffffffffu, ein, off);
    if (lane >= off) { pin += up; ein += ue; }
  }
  if (lane == 31) { s_poff[warp] = pin; s_eoff[warp] = ein; }
  __syncthreads();
  if constexpr (UsePDL) lb_pdl_trigger();  // Wake W13 early to preload 8 KiB s_lut!
  int32_t pbase = 0, ebase = 0;
  #pragma unroll
  for (int w = 0; w < 8; ++w) if (w < warp) { pbase += s_poff[w]; ebase += s_eoff[w]; }
  const int32_t p0 = pbase + (pin - cnt), e0 = ebase + (ein - act);
  if (act) {
    gexp[e0] = tid; goff[e0] = p0;
    int32_t wp = p0;
    for (int i = 0; i < n_pairs; ++i) if (s_eid[i] == static_cast<uint16_t>(tid)) gpairs[wp++] = i;
  }
  if (tid == 255) { const int32_t u = ebase + ein; goff[u] = pbase + pin; *gcount = u; }
}

__global__ void __launch_bounds__(256)
k_lno_group_hist(const uint32_t* __restrict__ eid, int n_pairs, int32_t* __restrict__ d_cnt) {
  __shared__ int32_t s_cnt[256];
  const int tid = threadIdx.x;
  s_cnt[tid] = 0; __syncthreads();
  const int i = static_cast<int>(blockIdx.x) * 256 + tid;
  if (i < n_pairs) atomicAdd(&s_cnt[eid[i] & 255u], 1);
  __syncthreads();
  if (s_cnt[tid] > 0) atomicAdd(&d_cnt[tid], s_cnt[tid]);
}

__global__ void __launch_bounds__(256)
k_lno_group_scan(const int32_t* __restrict__ d_cnt, int32_t* __restrict__ gcount,
                 int32_t* __restrict__ gexp, int32_t* __restrict__ goff, int32_t* __restrict__ d_wpos,
                 int32_t* __restrict__ slice_meta, int32_t* __restrict__ slice_e,
                 int32_t* __restrict__ slice_g0, int32_t* __restrict__ slice_ng) {
  __shared__ int32_t s_poff[8], s_eoff[8], s_soff[8];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int32_t cnt = d_cnt[tid], act = (cnt > 0) ? 1 : 0;
  const int32_t ns  = (cnt + 31) >> 5;
  int32_t pin = cnt, ein = act, sin = ns;
  #pragma unroll
  for (int off = 1; off <= 16; off <<= 1) {
    const int32_t up = __shfl_up_sync(0xffffffffu, pin, off);
    const int32_t ue = __shfl_up_sync(0xffffffffu, ein, off);
    const int32_t us = __shfl_up_sync(0xffffffffu, sin, off);
    if (lane >= off) { pin += up; ein += ue; sin += us; }
  }
  if (lane == 31) { s_poff[warp] = pin; s_eoff[warp] = ein; s_soff[warp] = sin; }
  __syncthreads();
  int32_t pbase = 0, ebase = 0, sbase = 0;
  #pragma unroll
  for (int w = 0; w < 8; ++w) if (w < warp) { pbase += s_poff[w]; ebase += s_eoff[w]; sbase += s_soff[w]; }
  const int32_t p0 = pbase + (pin - cnt), e0 = ebase + (ein - act), s0 = sbase + (sin - ns);
  d_wpos[tid] = p0;
  if (act) {
    gexp[e0] = tid;
    goff[e0] = p0;
    for (int k = 0; k < ns; ++k) {
      const int off = k * 32;
      slice_e[s0 + k]  = tid;
      slice_g0[s0 + k] = p0 + off;
      slice_ng[s0 + k] = min(32, cnt - off);
    }
  }
  if (tid == 255) {
    const int32_t u = ebase + ein;
    goff[u] = pbase + pin;
    *gcount = u;
    slice_meta[0] = sbase + sin;  // total 32-pair slices
    slice_meta[1] = 0;            // atomic work counter W13
    slice_meta[2] = 0;            // atomic work counter W2
    slice_meta[3] = 0;
  }
}

#if !Q4_IS_HIP && !Q4_NO_PTX && !Q4_FORCE_SM70 && !defined(YSKN_HIP_RDNA4)
// Same prefix sums and metadata layout as the legacy scan, with never more slices.
__global__ void __launch_bounds__(256)
k_lno_group_scan_tile64(const int32_t* __restrict__ d_cnt, int32_t* __restrict__ gcount,
                        int32_t* __restrict__ gexp, int32_t* __restrict__ goff, int32_t* __restrict__ d_wpos,
                        int32_t* __restrict__ slice_meta, int32_t* __restrict__ slice_e,
                        int32_t* __restrict__ slice_g0, int32_t* __restrict__ slice_ng) {
  __shared__ int32_t s_poff[8], s_eoff[8], s_soff[8];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int32_t cnt = d_cnt[tid], act = (cnt > 0) ? 1 : 0;
  const int32_t ns  = (cnt + 63) >> 6;
  int32_t pin = cnt, ein = act, sin = ns;
  #pragma unroll
  for (int off = 1; off <= 16; off <<= 1) {
    const int32_t up = __shfl_up_sync(0xffffffffu, pin, off);
    const int32_t ue = __shfl_up_sync(0xffffffffu, ein, off);
    const int32_t us = __shfl_up_sync(0xffffffffu, sin, off);
    if (lane >= off) { pin += up; ein += ue; sin += us; }
  }
  if (lane == 31) { s_poff[warp] = pin; s_eoff[warp] = ein; s_soff[warp] = sin; }
  __syncthreads();
  int32_t pbase = 0, ebase = 0, sbase = 0;
  #pragma unroll
  for (int w = 0; w < 8; ++w) if (w < warp) { pbase += s_poff[w]; ebase += s_eoff[w]; sbase += s_soff[w]; }
  const int32_t p0 = pbase + (pin - cnt), e0 = ebase + (ein - act), s0 = sbase + (sin - ns);
  d_wpos[tid] = p0;
  if (act) {
    gexp[e0] = tid;
    goff[e0] = p0;
    for (int k = 0; k < ns; ++k) {
      const int off = k * 64;
      slice_e[s0 + k]  = tid;
      slice_g0[s0 + k] = p0 + off;
      slice_ng[s0 + k] = min(64, cnt - off);
    }
  }
  if (tid == 255) {
    const int32_t u = ebase + ein;
    goff[u] = pbase + pin;
    *gcount = u;
    slice_meta[0] = sbase + sin;
    slice_meta[1] = slice_meta[2] = slice_meta[3] = 0;
  }
}
#endif

#if defined(YSKN_HIP_RDNA4)
// Hot-expert-first SLICE=64 / multi-slice (up to 256 pairs/task) grouping scan for RDNA 4 K=8 prefill.
// Cold experts (cnt <= 64) get 1 NT-loaded 64-pair task; hot experts (cnt > 64) run FIRST in 1..N cached tasks.
__global__ void __launch_bounds__(256)
k_lno_group_scan_s64_hip(const int32_t* __restrict__ d_cnt, int32_t* __restrict__ gcount,
                         int32_t* __restrict__ gexp, int32_t* __restrict__ goff, int32_t* __restrict__ d_wpos,
                         int32_t* __restrict__ slice_meta, int32_t* __restrict__ slice_e,
                         int32_t* __restrict__ slice_g0, int32_t* __restrict__ slice_ng) {
  __shared__ int32_t s_poff[8], s_eoff[8], s_hoff[8], s_coff[8];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int32_t cnt     = d_cnt[tid];
  const int32_t act     = (cnt > 0) ? 1 : 0;
  const int32_t ns_hot  = (cnt > 64) ? ((cnt + 255) >> 8) : 0;
  const int32_t ns_cold = (cnt > 0 && cnt <= 64) ? 1 : 0;
  int32_t pin = cnt, ein = act, hin = ns_hot, cin = ns_cold;
  #pragma unroll
  for (int off = 1; off <= 16; off <<= 1) {
    const int32_t up = __shfl_up_sync(0xffffffffu, pin, off);
    const int32_t ue = __shfl_up_sync(0xffffffffu, ein, off);
    const int32_t uh = __shfl_up_sync(0xffffffffu, hin, off);
    const int32_t uc = __shfl_up_sync(0xffffffffu, cin, off);
    if (lane >= off) { pin += up; ein += ue; hin += uh; cin += uc; }
  }
  if (lane == 31) {
    s_poff[warp] = pin; s_eoff[warp] = ein;
    s_hoff[warp] = hin; s_coff[warp] = cin;
  }
  __syncthreads();
  int32_t pbase = 0, ebase = 0, hbase = 0, cbase = 0, total_hot = 0;
  #pragma unroll
  for (int w = 0; w < 8; ++w) {
    total_hot += s_hoff[w];
    if (w < warp) {
      pbase += s_poff[w]; ebase += s_eoff[w];
      hbase += s_hoff[w]; cbase += s_coff[w];
    }
  }
  const int32_t p0 = pbase + (pin - cnt);
  const int32_t e0 = ebase + (ein - act);
  const int32_t h0 = hbase + (hin - ns_hot);
  const int32_t c0 = total_hot + cbase + (cin - ns_cold);
  d_wpos[tid] = p0;
  if (act) {
    gexp[e0] = tid;
    goff[e0] = p0;
    if (ns_hot > 0) {
      for (int k = 0; k < ns_hot; ++k) {
        const int off = k * 256;
        slice_e[h0 + k]  = tid;
        slice_g0[h0 + k] = p0 + off;
        slice_ng[h0 + k] = min(256, cnt - off);
      }
    } else {
      slice_e[c0]  = tid;
      slice_g0[c0] = p0;
      slice_ng[c0] = cnt;
    }
  }
  if (tid == 255) {
    const int32_t u = ebase + ein;
    goff[u] = pbase + pin;
    *gcount = u;
    slice_meta[0] = total_hot + cbase + cin;
    slice_meta[1] = 0;
    slice_meta[2] = 0;
    slice_meta[3] = 0;
  }
}
#endif

__global__ void __launch_bounds__(256)
k_lno_group_scatter(const uint32_t* __restrict__ eid, int n_pairs,
                    int32_t* __restrict__ d_wpos, int32_t* __restrict__ gpairs) {
  const int i = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  if (i < n_pairs) {
    const int pos = atomicAdd(&d_wpos[eid[i] & 255u], 1);
    gpairs[pos] = i;
  }
}

// ============================================================================
// Core LNORD Trellis Decode + INT8 TC `m16n8k32` Device Engine
//   Works for M=1 direct `eid` indirection (NB=1) AND grouped expert reuse (NB=1..4)!
// ============================================================================

// M == 1 Direct `eid` Indirection LNORD Kernel (zero grouping overhead, Blackwell PDL coherent!)
//   - W13 (N=1024): UW = 4 warps (128 thr = 64 rows/CTA) -> Grid = (16, 8) = 128 CTAs (1.00 wave!)
//   - W2  (N=2048): UW = 8 warps (256 thr = 128 rows/CTA) -> Grid = (16, 8) = 128 CTAs (1.00 wave, 4x less LUT copy!)
//   - Pre-loads static LUT into SMEM BEFORE q4_pdl_wait(), reads mutable eid/qx/alpha/ew via q4_ldca_*!
template <int K, int UW, bool IsW2, bool UsePDL>
__global__ void __launch_bounds__(UW * 32, UW >= 8 ? 4 : 8)
k_q4_moe_lnord_m1(
    const uint4* __restrict__ lno_all,
    const uint16_t* __restrict__ lut8_all, int lut_stride,
    const float* __restrict__ tau_all,
    const uint32_t* eid,                 // [8] (mutable!)
    const float* ew,                     // [8] (mutable, used when IsW2)
    const int8_t* qx,                    // W13: [1, 2048] (shared!); W2: [8, 512] (mutable!)
    const float* alpha,                  // W13: [1, 4] (shared!);    W2: [8, 1] (mutable!)
    float* __restrict__ out,             // W13: [8, 1024];           W2: [8, 2048]
    int N, int Kc) {
  constexpr int NU = K / 2;
  constexpr int T_C = 12 - K;
  constexpr int TS  = 3 * K - 12;
  constexpr unsigned PM = (1u << (2 * K)) - 1u;
  constexpr unsigned TM = (1u << T_C) - 1u;

  __shared__ __align__(16) uint16_t s_lut[4096];

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gi   = lane >> 2;
  const int tig  = lane & 3;
  const int slot = static_cast<int>(blockIdx.y);
  const int tile = static_cast<int>(blockIdx.x) * UW + warp;
  const int ntiles = N >> 4;
  const int G      = Kc >> 9;
  const int nblk   = 2 * G;

  // Shared LUT (lut_stride == 0) is static -> load BEFORE PDL wait to overlap with upstream!
  if (lut_stride == 0) {
    for (int i = tid; i < 512; i += UW * 32) {
      reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut8_all) + i);
    }
    __syncthreads();
  }

  // For W2, eid/ew were already written 2+ kernels ago (by route_256), so prefetch W2 weights BEFORE PDL wait!
  // For W13, wait BEFORE reading eid/qx/alpha.
  uint32_t e = 0u;
  const size_t e_lno_stride = static_cast<size_t>(ntiles) * G * 2 * NU * 32;
  const uint4* sp = nullptr;
  uint4 nx[NU];

  if constexpr (IsW2) {
    e = UsePDL ? lb_ldcg_u32(eid + slot) : lb_ldca_u32(eid + slot);
    if (lut_stride != 0) {
      const uint16_t* lut_src = lut8_all + static_cast<size_t>(e) * lut_stride;
      for (int i = tid; i < 512; i += UW * 32) {
        reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut_src) + i);
      }
      __syncthreads();
    }
    sp = lno_all + static_cast<size_t>(e) * e_lno_stride
                 + static_cast<size_t>(tile) * G * 2 * NU * 32 + lane;
    if (tile < ntiles) {
      #pragma unroll
      for (int u = 0; u < NU; ++u) nx[u] = lno_ldcs_u4(sp + 32 * u);
    }
    if constexpr (UsePDL) lb_pdl_wait();
  } else {
    if constexpr (UsePDL) lb_pdl_wait();
    e = lb_ldca_u32(eid + slot);
    if (lut_stride != 0) {
      const uint16_t* lut_src = lut8_all + static_cast<size_t>(e) * lut_stride;
      for (int i = tid; i < 512; i += UW * 32) {
        reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut_src) + i);
      }
      __syncthreads();
    }
    sp = lno_all + static_cast<size_t>(e) * e_lno_stride
                 + static_cast<size_t>(tile) * G * 2 * NU * 32 + lane;
    if (tile < ntiles) {
      #pragma unroll
      for (int u = 0; u < NU; ++u) nx[u] = lno_ldcs_u4(sp + 32 * u);
    }
  }
  if (tile >= ntiles) return;

  const int8_t* qx_row = IsW2 ? (qx + static_cast<size_t>(slot) * Kc) : qx;
  const float*  al_row = IsW2 ? (alpha + static_cast<size_t>(slot) * G) : alpha;
  const int src = (lane & ~3) | ((tig + 3) & 3);

  float pacc0 = 0.0f, pacc2 = 0.0f;
  int d[4] = {0, 0, 0, 0};

  for (int bi = 0; bi < nblk; ++bi) {
    const int g   = bi >> 1;
    const int blk = bi & 1;
    unsigned w[4 * NU];
    #pragma unroll
    for (int u = 0; u < NU; ++u) {
      w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
      w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
    }
    if (bi + 1 < nblk) {
      const uint4* sp_nxt = sp + static_cast<size_t>(bi + 1) * (NU * 32);
      #pragma unroll
      for (int u = 0; u < NU; ++u) nx[u] = lno_ldcs_u4(sp_nxt + 32 * u);
    }

#if Q4_HAS_SM80
    const uint4* xp = (gi == 0) ? reinterpret_cast<const uint4*>(
        qx_row + static_cast<size_t>(g) * 512 + blk * 256 + 64 * tig) : nullptr;
#else
    const uint4* xp = reinterpret_cast<const uint4*>(
        qx_row + static_cast<size_t>(g) * 512 + blk * 256 + 64 * tig);
#endif
    uint4 xb = make_uint4(0u, 0u, 0u, 0u);

    const unsigned carry_e = (w[K - 1] >> (32 - T_C)) | ((w[2 * K - 1] >> (32 - T_C)) << T_C);
    const unsigned nbv = __shfl_sync(0xffffffffu, carry_e, src);
    const unsigned q0 = tig ? (nbv & TM) : 0u;
    const unsigned q1 = tig ? (nbv >> T_C) : 0u;

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      unsigned A[4];
      lno_decode_a4<K>(w, q0, q1, m, s_lut, A);
      if ((m & 1) == 0) xb = xp ? lb_ldca_u4(xp + (m >> 1)) : make_uint4(0u, 0u, 0u, 0u);
#if Q4_HAS_SM80
      lno_mma_s8(d, A, (m & 1) ? make_uint2(xb.z, xb.w) : make_uint2(xb.x, xb.y));
#else
      const int bx = static_cast<int>((m & 1) ? xb.z : xb.x);
      const int by = static_cast<int>((m & 1) ? xb.w : xb.y);
      d[0] = q4_dp4a_s8(static_cast<int>(A[0]), bx, d[0]);
      d[0] = q4_dp4a_s8(static_cast<int>(A[2]), by, d[0]);
      d[2] = q4_dp4a_s8(static_cast<int>(A[1]), bx, d[2]);
      d[2] = q4_dp4a_s8(static_cast<int>(A[3]), by, d[2]);
#endif
    }

    if (blk == 1) {
#if !Q4_HAS_SM80
      d[0] += __shfl_xor_sync(0xffffffffu, d[0], 1);
      d[0] += __shfl_xor_sync(0xffffffffu, d[0], 2);
      d[2] += __shfl_xor_sync(0xffffffffu, d[2], 1);
      d[2] += __shfl_xor_sync(0xffffffffu, d[2], 2);
#endif
      if (tig == 0) {
        const float a0 = lb_ldca_f32(al_row + g);
        pacc0 = __fadd_rn(pacc0, __fmul_rn(a0, static_cast<float>(d[0])));
        pacc2 = __fadd_rn(pacc2, __fmul_rn(a0, static_cast<float>(d[2])));
      }
      d[0] = d[1] = d[2] = d[3] = 0;
    }
  }

  if (tig == 0) {
    const int n0 = tile * 16 + gi;
    const int n1 = n0 + 8;
    const float* tau_e = tau_all + static_cast<size_t>(e) * N;
    float s0 = __ldg(tau_e + n0);
    float s1 = __ldg(tau_e + n1);
    if constexpr (IsW2) {
      const float w_slot = lb_ldca_f32(ew + slot);
      s0 = __fmul_rn(s0, w_slot);
      s1 = __fmul_rn(s1, w_slot);
    }
    float* dst = out + static_cast<size_t>(slot) * N;
    dst[n0] = __fmul_rn(pacc0, s0);
    dst[n1] = __fmul_rn(pacc2, s1);
  }
  if constexpr (UsePDL) lb_pdl_trigger();
}

// Grouped Expert LNORD Kernel (M >= 2: M=8 DFlash2 Verify with MT=8, Prefill with MT=32!)
//   - Reads & decodes each active expert's trellis codes STRICTLY ONCE per MT-pair tile!
//   - At M=8 verify, every active expert has cnt <= 8 -> 1 SINGLE tile -> 1x weight read!
template <int K, int MT, int UW, bool IsW2>
__global__ void __launch_bounds__(UW * 32, MT > 8 ? 3 : 6)
k_q4_moe_lnord_grouped(
    const uint4* __restrict__ lno_all,
    const uint16_t* __restrict__ lut8_all, int lut_stride,
    const float* __restrict__ tau_all,
    const float* ew,                     // [T*8] (mutable, used when IsW2)
    const int32_t* gcount,
    const int32_t* gexp,
    const int32_t* goff,
    const int32_t* gpairs,
    const int8_t* qx,                    // W13: [T, 2048]; W2: [T*8, 512] (mutable!)
    const float* alpha,                  // W13: [T, 4];    W2: [T*8, 1] (mutable!)
    float* __restrict__ out,             // W13: [T*8, 1024]; W2: [T*8, 2048]
    int N, int Kc, int K_top) {
  const int ue = static_cast<int>(blockIdx.y);
  if (ue >= *gcount) return;

  constexpr int NU  = K / 2;
  constexpr int T_C = 12 - K;
  constexpr int TS  = 3 * K - 12;
  constexpr unsigned PM = (1u << (2 * K)) - 1u;
  constexpr unsigned TM = (1u << T_C) - 1u;
  constexpr int NB = MT / 8;

  __shared__ __align__(16) uint16_t s_lut[4096];
  __shared__ int32_t s_pair[MT];
  __shared__ int32_t s_row[MT];
  __shared__ float   s_ew[MT];

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gi   = lane >> 2;
  const int tig  = lane & 3;
  const int tile = static_cast<int>(blockIdx.x) * UW + warp;
  const int ntiles = N >> 4;
  const int G      = Kc >> 9;
  const int nblk   = 2 * G;

  const int e  = gexp[ue];
  const int pb = goff[ue];
  const int pe = goff[ue + 1];

  const uint16_t* lut_src = lut8_all + static_cast<size_t>(e) * lut_stride;
  for (int i = tid; i < 512; i += UW * 32) {
    reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut_src) + i);
  }
  __syncthreads();

  const size_t e_lno_stride = static_cast<size_t>(ntiles) * G * 2 * NU * 32;
  const uint4* sp = lno_all + static_cast<size_t>(e) * e_lno_stride
                            + static_cast<size_t>(tile < ntiles ? tile : 0) * G * 2 * NU * 32 + lane;
  const float* tau_e = tau_all + static_cast<size_t>(e) * N;
  const int src = (lane & ~3) | ((tig + 3) & 3);

  for (int g0 = pb; g0 < pe; g0 += MT) {
    const int ng = min(MT, pe - g0);
    for (int i = tid; i < MT; i += UW * 32) {
      if (i < ng) {
        const int pr = gpairs[g0 + i];
        s_pair[i] = pr;
        s_row[i]  = IsW2 ? pr : (pr >> 3);
        if constexpr (IsW2) s_ew[i] = lb_ldca_f32(ew + pr);
      } else {
        s_pair[i] = 0; s_row[i] = 0; if constexpr (IsW2) s_ew[i] = 0.0f;
      }
    }
    __syncthreads();

    if (tile < ntiles) {
      uint4 nx[NU];
      #pragma unroll
      for (int u = 0; u < NU; ++u) nx[u] = lno_ldcs_u4(sp + 32 * u);

      float pacc[NB][4];
      int   d[NB][4];
      #pragma unroll
      for (int nb = 0; nb < NB; ++nb) {
        pacc[nb][0] = pacc[nb][1] = pacc[nb][2] = pacc[nb][3] = 0.0f;
        d[nb][0] = d[nb][1] = d[nb][2] = d[nb][3] = 0;
      }

      for (int bi = 0; bi < nblk; ++bi) {
        const int grp = bi >> 1;
        const int blk = bi & 1;
        unsigned w[4 * NU];
        #pragma unroll
        for (int u = 0; u < NU; ++u) {
          w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
          w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
        }
        if (bi + 1 < nblk) {
          const uint4* sp_nxt = sp + static_cast<size_t>(bi + 1) * (NU * 32);
          #pragma unroll
          for (int u = 0; u < NU; ++u) nx[u] = lno_ldcs_u4(sp_nxt + 32 * u);
        }

        const uint4* xp[NB];
        uint4 xb[NB];
        #pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
          const int pi = gi + 8 * nb;
          xp[nb] = (pi < ng) ? reinterpret_cast<const uint4*>(
              qx + static_cast<size_t>(s_row[pi]) * Kc + static_cast<size_t>(grp) * 512 + blk * 256 + 64 * tig)
              : nullptr;
        }

        const unsigned carry_e = (w[K - 1] >> (32 - T_C)) | ((w[2 * K - 1] >> (32 - T_C)) << T_C);
        const unsigned nbv = __shfl_sync(0xffffffffu, carry_e, src);
        const unsigned q0 = tig ? (nbv & TM) : 0u;
        const unsigned q1 = tig ? (nbv >> T_C) : 0u;

#if Q4_HAS_SM80
        #pragma unroll
#else
        #pragma unroll 1
#endif
        for (int m = 0; m < 8; ++m) {
          unsigned A[4];
          lno_decode_a4<K>(w, q0, q1, m, s_lut, A);
          #pragma unroll
          for (int nb = 0; nb < NB; ++nb) {
            if ((m & 1) == 0) xb[nb] = xp[nb] ? lb_ldca_u4(xp[nb] + (m >> 1)) : make_uint4(0u, 0u, 0u, 0u);
            const uint4& v = xb[nb];
            lno_mma_s8(d[nb], A, (m & 1) ? make_uint2(v.z, v.w) : make_uint2(v.x, v.y));
          }
        }

        if (blk == 1) {
          #pragma unroll
          for (int nb = 0; nb < NB; ++nb) {
            const int p0 = 8 * nb + 2 * tig;
            const int p1 = p0 + 1;
            if (p0 < ng) {
              const float a0 = lb_ldca_f32(alpha + static_cast<size_t>(s_row[p0]) * G + grp);
              pacc[nb][0] = __fadd_rn(pacc[nb][0], __fmul_rn(a0, static_cast<float>(d[nb][0])));
              pacc[nb][2] = __fadd_rn(pacc[nb][2], __fmul_rn(a0, static_cast<float>(d[nb][2])));
            }
            if (p1 < ng) {
              const float a1 = lb_ldca_f32(alpha + static_cast<size_t>(s_row[p1]) * G + grp);
              pacc[nb][1] = __fadd_rn(pacc[nb][1], __fmul_rn(a1, static_cast<float>(d[nb][1])));
              pacc[nb][3] = __fadd_rn(pacc[nb][3], __fmul_rn(a1, static_cast<float>(d[nb][3])));
            }
            d[nb][0] = d[nb][1] = d[nb][2] = d[nb][3] = 0;
          }
        }
      }

      const int n0 = tile * 16 + gi;
      const int n1 = n0 + 8;
      const float t0 = __ldg(tau_e + n0);
      const float t1 = __ldg(tau_e + n1);
      #pragma unroll
      for (int nb = 0; nb < NB; ++nb) {
        const int p0 = 8 * nb + 2 * tig;
        const int p1 = p0 + 1;
        if (p0 < ng) {
          const float mul = IsW2 ? s_ew[p0] : 1.0f;
          float* dst = out + static_cast<size_t>(s_pair[p0]) * N;
          dst[n0] = __fmul_rn(pacc[nb][0], __fmul_rn(t0, mul));
          dst[n1] = __fmul_rn(pacc[nb][2], __fmul_rn(t1, mul));
        }
        if (p1 < ng) {
          const float mul = IsW2 ? s_ew[p1] : 1.0f;
          float* dst = out + static_cast<size_t>(s_pair[p1]) * N;
          dst[n0] = __fmul_rn(pacc[nb][1], __fmul_rn(t0, mul));
          dst[n1] = __fmul_rn(pacc[nb][3], __fmul_rn(t1, mul));
        }
      }
    }
    __syncthreads();
  }
}

// ============================================================================
// Round 4 Prefill Rockets for LNORD MoE (T > 32):
//   1) Flat 32-pair slice splitting + Dynamic Atomic Work-Stealing across 680 persistent CTAs:
//      - Loads 8 KiB s_lut STRICTLY ONCE per CTA (16-32x fewer s_lut copies!)
//      - Splits hot experts across all 170 SMs in parallel (ZERO straggler tails!)
//   2) ZERO SMEM bloat (only ~8.5 KiB SMEM -> high occupancy!), ZERO __syncthreads() inside bi loop!
//   3) 2-stage software prefetch `nx[NU]` overlapping DRAM weight streaming with INT8 TC MMAs!
//   4) Dynamic CTA-uniform `n_nb = (ng + 7) >> 3` (1..4): skips empty zero-padded MMAs!
// ============================================================================
template <int K>
__global__ void __launch_bounds__(128, 4)
k_q4_moe_lnord_prefill_w13(
    const uint4* __restrict__ lno_all, const uint4* const* __restrict__ eptr,
    const uint16_t* __restrict__ lut8_all, int lut_stride,
    const float* __restrict__ tau_all,
    int32_t* __restrict__ slice_meta,
    const int32_t* __restrict__ slice_e,
    const int32_t* __restrict__ slice_g0,
    const int32_t* __restrict__ slice_ng,
    const int32_t* __restrict__ gpairs,
    const int8_t* __restrict__ qx,       // [T, 2048]
    const float* __restrict__ alpha,     // [T, 4]
    float* __restrict__ out,             // [T*8, 1024]
    int K_top) {
  constexpr int NU  = K / 2;
  constexpr int T_C = 12 - K;
  constexpr unsigned TM = (1u << T_C) - 1u;
  constexpr int N_DIM  = 1024;
  constexpr int NTILES = 64;
  constexpr int GROUPS = 16;  // 64 tiles / 4 warps

  __shared__ __align__(16) uint16_t s_lut[4096];
  __shared__ int32_t s_pair[32];
  __shared__ int32_t s_row[32];
  __shared__ int32_t s_task;
#if !Q4_HAS_SM80
  __shared__ __align__(16) __half s_W[4][16][40];  // 5120 B (LD=40 halfs, 16B-aligned)
  __shared__ __align__(16) __half s_X[32][40];     // 2560 B (shared across all 4 warps)
  __shared__ __align__(16) float  s_ep[4][256];    // 4096 B (4 warps x 16x16 FP32 tile)
  __shared__ float s_al[32];                       //  128 B (total LDS = 20.0 KiB <= 48 KiB)
#endif

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gi   = lane >> 2;
  const int tig  = lane & 3;
  const int c0   = 2 * tig;
  const int src  = (lane & ~3) | ((tig + 3) & 3);

  const int n_slices    = slice_meta[0];
  const int total_tasks = n_slices * GROUPS;
  if (static_cast<int>(blockIdx.x) >= total_tasks) return;

  int loaded_e = -1;
  if (lut_stride == 0) {
    for (int i = tid; i < 512; i += 128) {
      reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut8_all) + i);
    }
    __syncthreads();
  }

  constexpr size_t e_lno_stride = static_cast<size_t>(NTILES) * 4 * 2 * NU * 32;

  while (true) {
    if (tid == 0) s_task = atomicAdd(&slice_meta[1], 1);
    __syncthreads();
    const int task = s_task;
    if (task >= total_tasks) break;

    const int sl   = task >> 4;
    const int tg_x = task & 15;
    const int tile = tg_x * 4 + warp;
    const int e    = slice_e[sl];
    const int g0   = slice_g0[sl];
    const int ng   = slice_ng[sl];
    const int n_nb = (ng + 7) >> 3;  // 1..4 (CTA-uniform!)

    if (lut_stride != 0 && e != loaded_e) {
      const uint16_t* lut_src = lut8_all + static_cast<size_t>(e) * lut_stride;
      for (int i = tid; i < 512; i += 128) {
        reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut_src) + i);
      }
      loaded_e = e;
    }
    if (tid < ng) {
      const int pr = gpairs[g0 + tid];
      s_pair[tid] = pr;
      s_row[tid]  = pr >> 3;
    }
    __syncthreads();

    const uint4* e_base = (eptr != nullptr) ? eptr[e] : (lno_all + static_cast<size_t>(e) * e_lno_stride);
    const uint4* sp = e_base + static_cast<size_t>(tile) * 8 * NU * 32 + lane;
#if defined(YSKN_HIP_RDNA4)
    if constexpr (K == 8) {
      const int r    = lane & 15;
      const int h    = lane >> 4;
      const int r_gi = r & 7;
      const int u_off = (r >> 3) * 64;
      const int pl0  = (r_gi << 2) | (h << 1);
      const int pl1  = pl0 + 1;
      const bool has_hi = (ng > 16);

      const uint4* sp_blk = e_base + static_cast<size_t>(tile) * 8 * 128;
      auto load_blk = [&](const uint4* bp, uint4 (&dst)[4]) {
        dst[0] = lno_ldcs_u4(bp + u_off + 0  + pl0);
        dst[1] = lno_ldcs_u4(bp + u_off + 32 + pl0);
        dst[2] = lno_ldcs_u4(bp + u_off + 0  + pl1);
        dst[3] = lno_ldcs_u4(bp + u_off + 32 + pl1);
      };
      auto pair_a8 = [&](unsigned p, unsigned q) -> unsigned {
        const unsigned lo_idx = q | ((p & 0xFFu) << 4);
        const unsigned hi_idx = p >> 4;
        return static_cast<unsigned>(s_lut[lo_idx]) |
               (static_cast<unsigned>(s_lut[hi_idx]) << 16);
      };

      uint4 nx[4];
      load_blk(sp_blk, nx);

      float pacc0[8], pacc1[8];
      #pragma unroll
      for (int i = 0; i < 8; ++i) { pacc0[i] = 0.0f; pacc1[i] = 0.0f; }
      yskn_hip::wmma_v8i acc0 = yskn_hip::wmma_i8_zero();
      yskn_hip::wmma_v8i acc1 = yskn_hip::wmma_i8_zero();

      const int row0 = (r < ng) ? s_row[r] : -1;
      const int row1 = (has_hi && (16 + r < ng)) ? s_row[16 + r] : -1;
      const int8_t* qx_base0 = (row0 >= 0) ? (qx + static_cast<size_t>(row0) * 2048 + h * 128) : nullptr;
      const int8_t* qx_base1 = (row1 >= 0) ? (qx + static_cast<size_t>(row1) * 2048 + h * 128) : nullptr;
      const float*  al_base0 = (row0 >= 0) ? (alpha + static_cast<size_t>(row0) * 4) : nullptr;
      const float*  al_base1 = (row1 >= 0) ? (alpha + static_cast<size_t>(row1) * 4) : nullptr;

      #pragma unroll 1
      for (int bi = 0; bi < 8; ++bi) {
        const int grp = bi >> 1;
        const int blk = bi & 1;
        unsigned wa[8], wb[8];
        wa[0] = nx[0].x; wa[1] = nx[0].y; wa[2] = nx[0].z; wa[3] = nx[0].w;
        wa[4] = nx[1].x; wa[5] = nx[1].y; wa[6] = nx[1].z; wa[7] = nx[1].w;
        wb[0] = nx[2].x; wb[1] = nx[2].y; wb[2] = nx[2].z; wb[3] = nx[2].w;
        wb[4] = nx[3].x; wb[5] = nx[3].y; wb[6] = nx[3].z; wb[7] = nx[3].w;

        if (bi + 1 < 8) {
          load_blk(sp_blk + static_cast<size_t>(bi + 1) * 128, nx);
        }

        const unsigned carry_t1 = wb[7] >> 28;
        const unsigned prev_t1  = __shfl_xor_sync(0xffffffffu, carry_t1, 16);
        unsigned qa = h ? prev_t1 : 0u;
        unsigned qb = wa[7] >> 28;

        const uint4* xp0_0 = qx_base0 ? reinterpret_cast<const uint4*>(qx_base0 + bi * 256) : nullptr;
        const uint4* xp1_0 = xp0_0 ? (xp0_0 + 4) : nullptr;
        const uint4* xp0_1 = qx_base1 ? reinterpret_cast<const uint4*>(qx_base1 + bi * 256) : nullptr;
        const uint4* xp1_1 = xp0_1 ? (xp0_1 + 4) : nullptr;
        uint4 xb0_0 = make_uint4(0u, 0u, 0u, 0u), xb1_0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 xb0_1 = make_uint4(0u, 0u, 0u, 0u), xb1_1 = make_uint4(0u, 0u, 0u, 0u);

        #pragma unroll
        for (int m = 0; m < 8; ++m) {
          const unsigned fa = wa[m], fb = wb[m];
          const unsigned pa1 = fa & 0xFFFFu, pa2 = fa >> 16;
          const unsigned pb1 = fb & 0xFFFFu, pb2 = fb >> 16;
          yskn_hip::wmma_v2i a_lo, a_hi;
          a_lo.x = static_cast<int>(pair_a8(pa1, qa));
          a_hi.x = static_cast<int>(pair_a8(pa2, pa1 >> 12));
          a_lo.y = static_cast<int>(pair_a8(pb1, qb));
          a_hi.y = static_cast<int>(pair_a8(pb2, pb1 >> 12));
          qa = pa2 >> 12;
          qb = pb2 >> 12;

          if ((m & 1) == 0) {
            const int mh = m >> 1;
            xb0_0 = xp0_0 ? lb_ldca_u4(xp0_0 + mh) : make_uint4(0u, 0u, 0u, 0u);
            xb1_0 = xp1_0 ? lb_ldca_u4(xp1_0 + mh) : make_uint4(0u, 0u, 0u, 0u);
            if (has_hi) {
              xb0_1 = xp0_1 ? lb_ldca_u4(xp0_1 + mh) : make_uint4(0u, 0u, 0u, 0u);
              xb1_1 = xp1_1 ? lb_ldca_u4(xp1_1 + mh) : make_uint4(0u, 0u, 0u, 0u);
            }
          }
          yskn_hip::wmma_v2i b0_lo, b0_hi;
          if ((m & 1) == 0) {
            b0_lo.x = static_cast<int>(xb0_0.x); b0_lo.y = static_cast<int>(xb1_0.x);
            b0_hi.x = static_cast<int>(xb0_0.y); b0_hi.y = static_cast<int>(xb1_0.y);
          } else {
            b0_lo.x = static_cast<int>(xb0_0.z); b0_lo.y = static_cast<int>(xb1_0.z);
            b0_hi.x = static_cast<int>(xb0_0.w); b0_hi.y = static_cast<int>(xb1_0.w);
          }
          yskn_hip::wmma_s8s8(acc0, a_lo, b0_lo);
          yskn_hip::wmma_s8s8(acc0, a_hi, b0_hi);

          if (has_hi) {
            yskn_hip::wmma_v2i b1_lo, b1_hi;
            if ((m & 1) == 0) {
              b1_lo.x = static_cast<int>(xb0_1.x); b1_lo.y = static_cast<int>(xb1_1.x);
              b1_hi.x = static_cast<int>(xb0_1.y); b1_hi.y = static_cast<int>(xb1_1.y);
            } else {
              b1_lo.x = static_cast<int>(xb0_1.z); b1_lo.y = static_cast<int>(xb1_1.z);
              b1_hi.x = static_cast<int>(xb0_1.w); b1_hi.y = static_cast<int>(xb1_1.w);
            }
            yskn_hip::wmma_s8s8(acc1, a_lo, b1_lo);
            yskn_hip::wmma_s8s8(acc1, a_hi, b1_hi);
          }
        }

        if (blk == 1) {
          if (al_base0) {
            const float a0 = lb_ldca_f32(al_base0 + grp);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
              pacc0[i] = __fadd_rn(pacc0[i], __fmul_rn(a0, static_cast<float>(acc0[i])));
            }
          }
          acc0 = yskn_hip::wmma_i8_zero();
          if (has_hi) {
            if (al_base1) {
              const float a1 = lb_ldca_f32(al_base1 + grp);
              #pragma unroll
              for (int i = 0; i < 8; ++i) {
                pacc1[i] = __fadd_rn(pacc1[i], __fmul_rn(a1, static_cast<float>(acc1[i])));
              }
            }
            acc1 = yskn_hip::wmma_i8_zero();
          }
        }
      }

      const int n_base = tile * 16 + 8 * h;
      const float* tau_e = tau_all + static_cast<size_t>(e) * N_DIM + n_base;
      const float4 tau0 = __ldg(reinterpret_cast<const float4*>(tau_e));
      const float4 tau1 = __ldg(reinterpret_cast<const float4*>(tau_e + 4));
      if (r < ng) {
        float4* dst4 = reinterpret_cast<float4*>(out + static_cast<size_t>(s_pair[r]) * N_DIM + n_base);
        dst4[0] = make_float4(__fmul_rn(pacc0[0], tau0.x), __fmul_rn(pacc0[1], tau0.y),
                              __fmul_rn(pacc0[2], tau0.z), __fmul_rn(pacc0[3], tau0.w));
        dst4[1] = make_float4(__fmul_rn(pacc0[4], tau1.x), __fmul_rn(pacc0[5], tau1.y),
                              __fmul_rn(pacc0[6], tau1.z), __fmul_rn(pacc0[7], tau1.w));
      }
      if (has_hi && (16 + r < ng)) {
        float4* dst4 = reinterpret_cast<float4*>(out + static_cast<size_t>(s_pair[16 + r]) * N_DIM + n_base);
        dst4[0] = make_float4(__fmul_rn(pacc1[0], tau0.x), __fmul_rn(pacc1[1], tau0.y),
                              __fmul_rn(pacc1[2], tau0.z), __fmul_rn(pacc1[3], tau0.w));
        dst4[1] = make_float4(__fmul_rn(pacc1[4], tau1.x), __fmul_rn(pacc1[5], tau1.y),
                              __fmul_rn(pacc1[6], tau1.z), __fmul_rn(pacc1[7], tau1.w));
      }
      __syncthreads();
      continue;
    }
#endif
    uint4 nx[NU];
    #pragma unroll
    for (int u = 0; u < NU; ++u) nx[u] = lno_ldcs_u4(sp + 32 * u);

#if !Q4_HAS_SM80
    (void)n_nb;
    if (ng <= 8) {
      // Small-slice fast path (ng = 1..8): delayed-reduction dp4a/sudot4, 0 SMEM staging, 0 inner syncs!
      float pacc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      const int row0 = (gi < ng) ? s_row[gi] : -1;
      LnoAcc8 lacc;
      lacc.reset();

      #pragma unroll 1
      for (int bi = 0; bi < 8; ++bi) {
        const int grp = bi >> 1;
        const int blk = bi & 1;
        unsigned w[4 * NU];
        #pragma unroll
        for (int u = 0; u < NU; ++u) {
          w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
          w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
        }
        if (bi + 1 < 8) {
          const uint4* sp_nxt = sp + static_cast<size_t>(bi + 1) * (NU * 32);
          #pragma unroll
          for (int u = 0; u < NU; ++u) nx[u] = lno_ldcs_u4(sp_nxt + 32 * u);
        }
        const int x_off = bi * 256 + 64 * tig;
        const uint4* xp0 = (row0 >= 0) ? reinterpret_cast<const uint4*>(qx + static_cast<size_t>(row0) * 2048 + x_off) : nullptr;
        const unsigned carry_e = (w[K - 1] >> (32 - T_C)) | ((w[2 * K - 1] >> (32 - T_C)) << T_C);
        const unsigned nbv = __shfl_sync(0xffffffffu, carry_e, src);
        const unsigned q0 = tig ? (nbv & TM) : 0u;
        const unsigned q1 = tig ? (nbv >> T_C) : 0u;
        uint4 xb0 = make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
          unsigned A[4];
          lno_decode_a4<K>(w, q0, q1, m, s_lut, A);
          if ((m & 1) == 0) xb0 = xp0 ? lb_ldca_u4(xp0 + (m >> 1)) : make_uint4(0u, 0u, 0u, 0u);
          lacc.step(A, (m & 1) ? make_uint2(xb0.z, xb0.w) : make_uint2(xb0.x, xb0.y), tig, ng);
        }
        if (blk == 1) {
          int di[4];
          lacc.finalize(di, tig);
          lacc.reset();
          const int p0 = c0, p1 = c0 + 1;
          if (p0 < ng) {
            const float a0 = lb_ldca_f32(alpha + static_cast<size_t>(s_row[p0]) * 4 + grp);
            pacc0[0] = __fadd_rn(pacc0[0], __fmul_rn(a0, static_cast<float>(di[0])));
            pacc0[2] = __fadd_rn(pacc0[2], __fmul_rn(a0, static_cast<float>(di[2])));
          }
          if (p1 < ng) {
            const float a1 = lb_ldca_f32(alpha + static_cast<size_t>(s_row[p1]) * 4 + grp);
            pacc0[1] = __fadd_rn(pacc0[1], __fmul_rn(a1, static_cast<float>(di[1])));
            pacc0[3] = __fadd_rn(pacc0[3], __fmul_rn(a1, static_cast<float>(di[3])));
          }
        }
      }
      const float* tau_e = tau_all + static_cast<size_t>(e) * N_DIM;
      const int n0 = tile * 16 + gi;
      const int n1 = n0 + 8;
      const float t0 = __ldg(tau_e + n0);
      const float t1 = __ldg(tau_e + n1);
      const int p0 = c0, p1 = c0 + 1;
      if (p0 < ng) {
        float* dst = out + static_cast<size_t>(s_pair[p0]) * N_DIM;
        dst[n0] = __fmul_rn(pacc0[0], t0);
        dst[n1] = __fmul_rn(pacc0[2], t1);
      }
      if (p1 < ng) {
        float* dst = out + static_cast<size_t>(s_pair[p1]) * N_DIM;
        dst[n0] = __fmul_rn(pacc0[1], t0);
        dst[n1] = __fmul_rn(pacc0[3], t1);
      }
    } else {
      // Prefill WMMA path (ng = 9..32): bit-exact FP16 16x16x16 HMMA.884 / RDNA v_wmma_f32_16x16x16_f16!
      const bool has_m1 = (ng > 16);
      const int xr = tid >> 2;
      const int xq = tid & 3;
      const int x_row_id = (xr < ng) ? s_row[xr] : -1;

      Q4WmmaAcc16 acc0, acc1;
      q4_wmma_zero(acc0);
      q4_wmma_zero(acc1);
      float pacc0[8], pacc1[8];
      #pragma unroll
      for (int j = 0; j < 8; ++j) { pacc0[j] = 0.0f; pacc1[j] = 0.0f; }

      #pragma unroll 1
      for (int bi = 0; bi < 8; ++bi) {
        const int grp = bi >> 1;
        const int blk = bi & 1;
        unsigned w[4 * NU];
        #pragma unroll
        for (int u = 0; u < NU; ++u) {
          w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
          w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
        }
        if (bi + 1 < 8) {
          const uint4* sp_nxt = sp + static_cast<size_t>(bi + 1) * (NU * 32);
          #pragma unroll
          for (int u = 0; u < NU; ++u) nx[u] = lno_ldcs_u4(sp_nxt + 32 * u);
        }
        if (blk == 0) {
          // WAR guard: warp 0 must not overwrite s_al[] (next 512-group alpha) while warps 1..3 are
          // still reading the previous group's s_al[] in their blk==1 epilogue (V100/AMD prefill race).
          if (bi > 0) __syncthreads();
          if (tid < ng) {
            s_al[tid] = lb_ldca_f32(alpha + static_cast<size_t>(s_row[tid]) * 4 + grp);
          }
        }
        const uint2* x_u2 = (x_row_id >= 0)
            ? reinterpret_cast<const uint2*>(qx + static_cast<size_t>(x_row_id) * 2048 + bi * 256 + 64 * xq)
            : nullptr;
        const unsigned carry_e = (w[K - 1] >> (32 - T_C)) | ((w[2 * K - 1] >> (32 - T_C)) << T_C);
        const unsigned nbv = __shfl_sync(0xffffffffu, carry_e, src);
        const unsigned q0 = tig ? (nbv & TM) : 0u;
        const unsigned q1 = tig ? (nbv >> T_C) : 0u;

        #pragma unroll
        for (int m = 0; m < 8; ++m) {
          unsigned A[4];
          lno_decode_a4<K>(w, q0, q1, m, s_lut, A);
          __half2 h01, h23;
          __half2* sw0 = reinterpret_cast<__half2*>(&s_W[warp][gi][8 * tig]);
          q4_i8x4_to_h2x2(A[0], h01, h23); sw0[0] = h01; sw0[1] = h23;
          q4_i8x4_to_h2x2(A[2], h01, h23); sw0[2] = h01; sw0[3] = h23;
          __half2* sw1 = reinterpret_cast<__half2*>(&s_W[warp][gi + 8][8 * tig]);
          q4_i8x4_to_h2x2(A[1], h01, h23); sw1[0] = h01; sw1[1] = h23;
          q4_i8x4_to_h2x2(A[3], h01, h23); sw1[2] = h01; sw1[3] = h23;

          __half2* sx = reinterpret_cast<__half2*>(&s_X[xr][8 * xq]);
          if (x_u2) {
            const uint2 xv = x_u2[m];
            q4_i8x4_to_h2x2(xv.x, h01, h23); sx[0] = h01; sx[1] = h23;
            q4_i8x4_to_h2x2(xv.y, h01, h23); sx[2] = h01; sx[3] = h23;
          } else {
            const __half2 z = __float2half2_rn(0.0f);
            sx[0] = z; sx[1] = z; sx[2] = z; sx[3] = z;
          }
          __syncthreads();

          #pragma unroll
          for (int kk = 0; kk < 32; kk += 16) {
            Q4WmmaB16Col fb;
            Q4WmmaA16Row fa0;
            q4_wmma_load_b_col(fb, &s_W[warp][0][kk], 40);
            q4_wmma_load_a(fa0, &s_X[0][kk], 40);
            q4_wmma_mma(acc0, fa0, fb);
            if (has_m1) {
              Q4WmmaA16Row fa1;
              q4_wmma_load_a(fa1, &s_X[16][kk], 40);
              q4_wmma_mma(acc1, fa1, fb);
            }
          }
          __syncthreads();
        }

        if (blk == 1) {
          q4_wmma_store_row_sync(s_ep[warp], acc0, 16);
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int idx = lane + 32 * j;
            const int r   = idx >> 4;
            if (r < ng) pacc0[j] = __fadd_rn(pacc0[j], __fmul_rn(s_al[r], s_ep[warp][idx]));
          }
          q4_wmma_zero(acc0);
          if (has_m1) {
            q4_wmma_lds_fence();
            q4_wmma_store_row_sync(s_ep[warp], acc1, 16);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
              const int idx = lane + 32 * j;
              const int r   = 16 + (idx >> 4);
              if (r < ng) pacc1[j] = __fadd_rn(pacc1[j], __fmul_rn(s_al[r], s_ep[warp][idx]));
            }
            q4_wmma_zero(acc1);
          }
        }
      }

      const float* tau_e = tau_all + static_cast<size_t>(e) * N_DIM;
      const int row_out = tile * 16 + (lane & 15);
      const float t_val = __ldg(tau_e + row_out);
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int r = (lane + 32 * j) >> 4;
        if (r < ng) out[static_cast<size_t>(s_pair[r]) * N_DIM + row_out] = __fmul_rn(pacc0[j], t_val);
      }
      if (has_m1) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int r = 16 + ((lane + 32 * j) >> 4);
          if (r < ng) out[static_cast<size_t>(s_pair[r]) * N_DIM + row_out] = __fmul_rn(pacc1[j], t_val);
        }
      }
    }
    __syncthreads();
#else
    float pacc[4][4];
    int   d[4][4];
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      pacc[nb][0] = pacc[nb][1] = pacc[nb][2] = pacc[nb][3] = 0.0f;
      d[nb][0] = d[nb][1] = d[nb][2] = d[nb][3] = 0;
    }

    const int row0 = (gi < ng)      ? s_row[gi]      : -1;
    const int row1 = (8  + gi < ng) ? s_row[8  + gi] : -1;
    const int row2 = (16 + gi < ng) ? s_row[16 + gi] : -1;
    const int row3 = (24 + gi < ng) ? s_row[24 + gi] : -1;

    #pragma unroll 1
    for (int bi = 0; bi < 8; ++bi) {
      const int grp = bi >> 1;
      const int blk = bi & 1;
      unsigned w[4 * NU];
      #pragma unroll
      for (int u = 0; u < NU; ++u) {
        w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
        w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
      }
      if (bi + 1 < 8) {
        const uint4* sp_nxt = sp + static_cast<size_t>(bi + 1) * (NU * 32);
        #pragma unroll
        for (int u = 0; u < NU; ++u) nx[u] = lno_ldcs_u4(sp_nxt + 32 * u);
      }

      const int x_off = bi * 256 + 64 * tig;
      const uint4* xp0 = (row0 >= 0) ? reinterpret_cast<const uint4*>(qx + static_cast<size_t>(row0) * 2048 + x_off) : nullptr;
      const uint4* xp1 = (row1 >= 0) ? reinterpret_cast<const uint4*>(qx + static_cast<size_t>(row1) * 2048 + x_off) : nullptr;
      const uint4* xp2 = (row2 >= 0) ? reinterpret_cast<const uint4*>(qx + static_cast<size_t>(row2) * 2048 + x_off) : nullptr;
      const uint4* xp3 = (row3 >= 0) ? reinterpret_cast<const uint4*>(qx + static_cast<size_t>(row3) * 2048 + x_off) : nullptr;

      const unsigned carry_e = (w[K - 1] >> (32 - T_C)) | ((w[2 * K - 1] >> (32 - T_C)) << T_C);
      const unsigned nbv = __shfl_sync(0xffffffffu, carry_e, src);
      const unsigned q0 = tig ? (nbv & TM) : 0u;
      const unsigned q1 = tig ? (nbv >> T_C) : 0u;

      uint4 xb0 = make_uint4(0u, 0u, 0u, 0u);
      uint4 xb1 = make_uint4(0u, 0u, 0u, 0u);
      uint4 xb2 = make_uint4(0u, 0u, 0u, 0u);
      uint4 xb3 = make_uint4(0u, 0u, 0u, 0u);

#if Q4_HAS_SM80
      #pragma unroll
#else
      #pragma unroll 1
#endif
      for (int m = 0; m < 8; ++m) {
        unsigned A[4];
        lno_decode_a4<K>(w, q0, q1, m, s_lut, A);
        if ((m & 1) == 0) {
          const int mh = m >> 1;
          xb0 = xp0 ? lb_ldca_u4(xp0 + mh) : make_uint4(0u, 0u, 0u, 0u);
          if (n_nb >= 2) xb1 = xp1 ? lb_ldca_u4(xp1 + mh) : make_uint4(0u, 0u, 0u, 0u);
          if (n_nb >= 3) xb2 = xp2 ? lb_ldca_u4(xp2 + mh) : make_uint4(0u, 0u, 0u, 0u);
          if (n_nb >= 4) xb3 = xp3 ? lb_ldca_u4(xp3 + mh) : make_uint4(0u, 0u, 0u, 0u);
        }
        lno_mma_s8(d[0], A, (m & 1) ? make_uint2(xb0.z, xb0.w) : make_uint2(xb0.x, xb0.y));
        if (n_nb >= 2) lno_mma_s8(d[1], A, (m & 1) ? make_uint2(xb1.z, xb1.w) : make_uint2(xb1.x, xb1.y));
        if (n_nb >= 3) lno_mma_s8(d[2], A, (m & 1) ? make_uint2(xb2.z, xb2.w) : make_uint2(xb2.x, xb2.y));
        if (n_nb >= 4) lno_mma_s8(d[3], A, (m & 1) ? make_uint2(xb3.z, xb3.w) : make_uint2(xb3.x, xb3.y));
      }

      if (blk == 1) {
        auto scale_nb = [&](int nb_idx, float* pa, int* di) {
          const int p0 = 8 * nb_idx + c0;
          const int p1 = p0 + 1;
          if (p0 < ng) {
            const float a0 = lb_ldca_f32(alpha + static_cast<size_t>(s_row[p0]) * 4 + grp);
            pa[0] = __fadd_rn(pa[0], __fmul_rn(a0, static_cast<float>(di[0])));
            pa[2] = __fadd_rn(pa[2], __fmul_rn(a0, static_cast<float>(di[2])));
          }
          if (p1 < ng) {
            const float a1 = lb_ldca_f32(alpha + static_cast<size_t>(s_row[p1]) * 4 + grp);
            pa[1] = __fadd_rn(pa[1], __fmul_rn(a1, static_cast<float>(di[1])));
            pa[3] = __fadd_rn(pa[3], __fmul_rn(a1, static_cast<float>(di[3])));
          }
          di[0] = di[1] = di[2] = di[3] = 0;
        };
        scale_nb(0, pacc[0], d[0]);
        if (n_nb >= 2) scale_nb(1, pacc[1], d[1]);
        if (n_nb >= 3) scale_nb(2, pacc[2], d[2]);
        if (n_nb >= 4) scale_nb(3, pacc[3], d[3]);
      }
    }

    const float* tau_e = tau_all + static_cast<size_t>(e) * N_DIM;
    const int n0 = tile * 16 + gi;
    const int n1 = n0 + 8;
    const float t0 = __ldg(tau_e + n0);
    const float t1 = __ldg(tau_e + n1);
    auto store_nb = [&](int nb_idx, const float* pa) {
      const int p0 = 8 * nb_idx + c0;
      const int p1 = p0 + 1;
      if (p0 < ng) {
        float* dst = out + static_cast<size_t>(s_pair[p0]) * N_DIM;
        dst[n0] = __fmul_rn(pa[0], t0);
        dst[n1] = __fmul_rn(pa[2], t1);
      }
      if (p1 < ng) {
        float* dst = out + static_cast<size_t>(s_pair[p1]) * N_DIM;
        dst[n0] = __fmul_rn(pa[1], t0);
        dst[n1] = __fmul_rn(pa[3], t1);
      }
    };
    store_nb(0, pacc[0]);
    if (n_nb >= 2) store_nb(1, pacc[1]);
    if (n_nb >= 3) store_nb(2, pacc[2]);
    if (n_nb >= 4) store_nb(3, pacc[3]);
    __syncthreads();
#endif
  }
}

template <int K>
__global__ void __launch_bounds__(128, Q4_HAS_SM80 ? 4 : 3)
k_q4_moe_lnord_prefill_w2(
    const uint4* __restrict__ lno_all, const uint4* const* __restrict__ eptr,
    const uint16_t* __restrict__ lut8_all, int lut_stride,
    const float* __restrict__ tau_all,
    const float* __restrict__ ew,        // [T*8]
    int32_t* __restrict__ slice_meta,
    const int32_t* __restrict__ slice_e,
    const int32_t* __restrict__ slice_g0,
    const int32_t* __restrict__ slice_ng,
    const int32_t* __restrict__ gpairs,
    const int8_t* __restrict__ qx,       // [T*8, 512]
    const float* __restrict__ alpha,     // [T*8, 1]
    float* __restrict__ out) {           // [T*8, 2048]
  constexpr int NU  = K / 2;
  constexpr int T_C = 12 - K;
  constexpr unsigned TM = (1u << T_C) - 1u;
  constexpr int N_DIM  = 2048;
  constexpr int NTILES = 128;
  constexpr int GROUPS = 32;  // 128 tiles / 4 warps

  __shared__ __align__(16) uint16_t s_lut[4096];
  __shared__ int32_t s_pair[32];
  __shared__ float   s_alpha[32];
  __shared__ float   s_ew[32];
  __shared__ int32_t s_task;
#if !Q4_HAS_SM80
  __shared__ __align__(16) __half s_W[4][16][40];  // 5120 B
  __shared__ __align__(16) __half s_X[32][40];     // 2560 B
  __shared__ __align__(16) float  s_ep[4][256];    // 4096 B (total LDS = 20.0 KiB <= 48 KiB)
#endif

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gi   = lane >> 2;
  const int tig  = lane & 3;
  const int c0   = 2 * tig;
  const int src  = (lane & ~3) | ((tig + 3) & 3);

  const int n_slices    = slice_meta[0];
  const int total_tasks = n_slices * GROUPS;
  if (static_cast<int>(blockIdx.x) >= total_tasks) return;

  int loaded_e = -1;
  if (lut_stride == 0) {
    for (int i = tid; i < 512; i += 128) {
      reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut8_all) + i);
    }
    __syncthreads();
  }

  constexpr size_t e_lno_stride = static_cast<size_t>(NTILES) * 2 * NU * 32;

  while (true) {
    if (tid == 0) s_task = atomicAdd(&slice_meta[2], 1);
    __syncthreads();
    const int task = s_task;
    if (task >= total_tasks) break;

    const int sl   = task >> 5;
    const int tg_x = task & 31;
    const int tile = tg_x * 4 + warp;
    const int e    = slice_e[sl];
    const int g0   = slice_g0[sl];
    const int ng   = slice_ng[sl];
    const int n_nb = (ng + 7) >> 3;  // 1..4 (CTA-uniform!)

    if (lut_stride != 0 && e != loaded_e) {
      const uint16_t* lut_src = lut8_all + static_cast<size_t>(e) * lut_stride;
      for (int i = tid; i < 512; i += 128) {
        reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut_src) + i);
      }
      loaded_e = e;
    }
    if (tid < ng) {
      const int pr = gpairs[g0 + tid];
      s_pair[tid]  = pr;
      s_alpha[tid] = lb_ldca_f32(alpha + pr);
      s_ew[tid]    = lb_ldca_f32(ew + pr);
    }
    __syncthreads();

    const uint4* e_base = (eptr != nullptr) ? eptr[e] : (lno_all + static_cast<size_t>(e) * e_lno_stride);
    const uint4* sp = e_base + static_cast<size_t>(tile) * 2 * NU * 32 + lane;
#if defined(YSKN_HIP_RDNA4)
    if constexpr (K == 8) {
      const int r    = lane & 15;
      const int h    = lane >> 4;
      const int r_gi = r & 7;
      const int u_off = (r >> 3) * 64;
      const int pl0  = (r_gi << 2) | (h << 1);
      const int pl1  = pl0 + 1;
      const bool has_hi = (ng > 16);

      const uint4* sp_blk = e_base + static_cast<size_t>(tile) * 2 * 128;
      auto load_blk = [&](const uint4* bp, uint4 (&dst)[4]) {
        dst[0] = lno_ldcs_u4(bp + u_off + 0  + pl0);
        dst[1] = lno_ldcs_u4(bp + u_off + 32 + pl0);
        dst[2] = lno_ldcs_u4(bp + u_off + 0  + pl1);
        dst[3] = lno_ldcs_u4(bp + u_off + 32 + pl1);
      };
      auto pair_a8 = [&](unsigned p, unsigned q) -> unsigned {
        const unsigned lo_idx = q | ((p & 0xFFu) << 4);
        const unsigned hi_idx = p >> 4;
        return static_cast<unsigned>(s_lut[lo_idx]) |
               (static_cast<unsigned>(s_lut[hi_idx]) << 16);
      };

      uint4 nx[4];
      load_blk(sp_blk, nx);

      yskn_hip::wmma_v8i acc0 = yskn_hip::wmma_i8_zero();
      yskn_hip::wmma_v8i acc1 = yskn_hip::wmma_i8_zero();

      const int pr0 = (r < ng) ? s_pair[r] : -1;
      const int pr1 = (has_hi && (16 + r < ng)) ? s_pair[16 + r] : -1;
      const int8_t* qx_base0 = (pr0 >= 0) ? (qx + static_cast<size_t>(pr0) * 512 + h * 128) : nullptr;
      const int8_t* qx_base1 = (pr1 >= 0) ? (qx + static_cast<size_t>(pr1) * 512 + h * 128) : nullptr;

      #pragma unroll
      for (int bi = 0; bi < 2; ++bi) {
        unsigned wa[8], wb[8];
        wa[0] = nx[0].x; wa[1] = nx[0].y; wa[2] = nx[0].z; wa[3] = nx[0].w;
        wa[4] = nx[1].x; wa[5] = nx[1].y; wa[6] = nx[1].z; wa[7] = nx[1].w;
        wb[0] = nx[2].x; wb[1] = nx[2].y; wb[2] = nx[2].z; wb[3] = nx[2].w;
        wb[4] = nx[3].x; wb[5] = nx[3].y; wb[6] = nx[3].z; wb[7] = nx[3].w;

        if (bi == 0) {
          load_blk(sp_blk + 128, nx);
        }

        const unsigned carry_t1 = wb[7] >> 28;
        const unsigned prev_t1  = __shfl_xor_sync(0xffffffffu, carry_t1, 16);
        unsigned qa = h ? prev_t1 : 0u;
        unsigned qb = wa[7] >> 28;

        const uint4* xp0_0 = qx_base0 ? reinterpret_cast<const uint4*>(qx_base0 + bi * 256) : nullptr;
        const uint4* xp1_0 = xp0_0 ? (xp0_0 + 4) : nullptr;
        const uint4* xp0_1 = qx_base1 ? reinterpret_cast<const uint4*>(qx_base1 + bi * 256) : nullptr;
        const uint4* xp1_1 = xp0_1 ? (xp0_1 + 4) : nullptr;
        uint4 xb0_0 = make_uint4(0u, 0u, 0u, 0u), xb1_0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 xb0_1 = make_uint4(0u, 0u, 0u, 0u), xb1_1 = make_uint4(0u, 0u, 0u, 0u);

        #pragma unroll
        for (int m = 0; m < 8; ++m) {
          const unsigned fa = wa[m], fb = wb[m];
          const unsigned pa1 = fa & 0xFFFFu, pa2 = fa >> 16;
          const unsigned pb1 = fb & 0xFFFFu, pb2 = fb >> 16;
          yskn_hip::wmma_v2i a_lo, a_hi;
          a_lo.x = static_cast<int>(pair_a8(pa1, qa));
          a_hi.x = static_cast<int>(pair_a8(pa2, pa1 >> 12));
          a_lo.y = static_cast<int>(pair_a8(pb1, qb));
          a_hi.y = static_cast<int>(pair_a8(pb2, pb1 >> 12));
          qa = pa2 >> 12;
          qb = pb2 >> 12;

          if ((m & 1) == 0) {
            const int mh = m >> 1;
            xb0_0 = xp0_0 ? lb_ldca_u4(xp0_0 + mh) : make_uint4(0u, 0u, 0u, 0u);
            xb1_0 = xp1_0 ? lb_ldca_u4(xp1_0 + mh) : make_uint4(0u, 0u, 0u, 0u);
            if (has_hi) {
              xb0_1 = xp0_1 ? lb_ldca_u4(xp0_1 + mh) : make_uint4(0u, 0u, 0u, 0u);
              xb1_1 = xp1_1 ? lb_ldca_u4(xp1_1 + mh) : make_uint4(0u, 0u, 0u, 0u);
            }
          }
          yskn_hip::wmma_v2i b0_lo, b0_hi;
          if ((m & 1) == 0) {
            b0_lo.x = static_cast<int>(xb0_0.x); b0_lo.y = static_cast<int>(xb1_0.x);
            b0_hi.x = static_cast<int>(xb0_0.y); b0_hi.y = static_cast<int>(xb1_0.y);
          } else {
            b0_lo.x = static_cast<int>(xb0_0.z); b0_lo.y = static_cast<int>(xb1_0.z);
            b0_hi.x = static_cast<int>(xb0_0.w); b0_hi.y = static_cast<int>(xb1_0.w);
          }
          yskn_hip::wmma_s8s8(acc0, a_lo, b0_lo);
          yskn_hip::wmma_s8s8(acc0, a_hi, b0_hi);

          if (has_hi) {
            yskn_hip::wmma_v2i b1_lo, b1_hi;
            if ((m & 1) == 0) {
              b1_lo.x = static_cast<int>(xb0_1.x); b1_lo.y = static_cast<int>(xb1_1.x);
              b1_hi.x = static_cast<int>(xb0_1.y); b1_hi.y = static_cast<int>(xb1_1.y);
            } else {
              b1_lo.x = static_cast<int>(xb0_1.z); b1_lo.y = static_cast<int>(xb1_1.z);
              b1_hi.x = static_cast<int>(xb0_1.w); b1_hi.y = static_cast<int>(xb1_1.w);
            }
            yskn_hip::wmma_s8s8(acc1, a_lo, b1_lo);
            yskn_hip::wmma_s8s8(acc1, a_hi, b1_hi);
          }
        }
      }

      const int n_base = tile * 16 + 8 * h;
      const float* tau_e = tau_all + static_cast<size_t>(e) * N_DIM + n_base;
      const float4 tau0 = __ldg(reinterpret_cast<const float4*>(tau_e));
      const float4 tau1 = __ldg(reinterpret_cast<const float4*>(tau_e + 4));
      if (pr0 >= 0) {
        const float a0 = s_alpha[r];
        const float m0 = s_ew[r];
        float4* dst4 = reinterpret_cast<float4*>(out + static_cast<size_t>(pr0) * N_DIM + n_base);
        dst4[0] = make_float4(
            __fmul_rn(__fmul_rn(a0, static_cast<float>(acc0[0])), __fmul_rn(tau0.x, m0)),
            __fmul_rn(__fmul_rn(a0, static_cast<float>(acc0[1])), __fmul_rn(tau0.y, m0)),
            __fmul_rn(__fmul_rn(a0, static_cast<float>(acc0[2])), __fmul_rn(tau0.z, m0)),
            __fmul_rn(__fmul_rn(a0, static_cast<float>(acc0[3])), __fmul_rn(tau0.w, m0)));
        dst4[1] = make_float4(
            __fmul_rn(__fmul_rn(a0, static_cast<float>(acc0[4])), __fmul_rn(tau1.x, m0)),
            __fmul_rn(__fmul_rn(a0, static_cast<float>(acc0[5])), __fmul_rn(tau1.y, m0)),
            __fmul_rn(__fmul_rn(a0, static_cast<float>(acc0[6])), __fmul_rn(tau1.z, m0)),
            __fmul_rn(__fmul_rn(a0, static_cast<float>(acc0[7])), __fmul_rn(tau1.w, m0)));
      }
      if (pr1 >= 0) {
        const float a1 = s_alpha[16 + r];
        const float m1 = s_ew[16 + r];
        float4* dst4 = reinterpret_cast<float4*>(out + static_cast<size_t>(pr1) * N_DIM + n_base);
        dst4[0] = make_float4(
            __fmul_rn(__fmul_rn(a1, static_cast<float>(acc1[0])), __fmul_rn(tau0.x, m1)),
            __fmul_rn(__fmul_rn(a1, static_cast<float>(acc1[1])), __fmul_rn(tau0.y, m1)),
            __fmul_rn(__fmul_rn(a1, static_cast<float>(acc1[2])), __fmul_rn(tau0.z, m1)),
            __fmul_rn(__fmul_rn(a1, static_cast<float>(acc1[3])), __fmul_rn(tau0.w, m1)));
        dst4[1] = make_float4(
            __fmul_rn(__fmul_rn(a1, static_cast<float>(acc1[4])), __fmul_rn(tau1.x, m1)),
            __fmul_rn(__fmul_rn(a1, static_cast<float>(acc1[5])), __fmul_rn(tau1.y, m1)),
            __fmul_rn(__fmul_rn(a1, static_cast<float>(acc1[6])), __fmul_rn(tau1.z, m1)),
            __fmul_rn(__fmul_rn(a1, static_cast<float>(acc1[7])), __fmul_rn(tau1.w, m1)));
      }
      __syncthreads();
      continue;
    }
#endif
    uint4 nx[NU];
    #pragma unroll
    for (int u = 0; u < NU; ++u) nx[u] = lno_ldcs_u4(sp + 32 * u);

#if !Q4_HAS_SM80
    (void)n_nb;
    if (ng <= 8) {
      // Small-slice fast path (ng = 1..8): delayed-reduction dp4a/sudot4, 0 SMEM staging, 0 inner syncs!
      const int pr0 = (gi < ng) ? s_pair[gi] : -1;
      LnoAcc8 lacc;
      lacc.reset();

      #pragma unroll 1
      for (int bi = 0; bi < 2; ++bi) {
        unsigned w[4 * NU];
        #pragma unroll
        for (int u = 0; u < NU; ++u) {
          w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
          w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
        }
        if (bi == 0) {
          const uint4* sp_nxt = sp + NU * 32;
          #pragma unroll
          for (int u = 0; u < NU; ++u) nx[u] = lno_ldcs_u4(sp_nxt + 32 * u);
        }
        const int x_off = bi * 256 + 64 * tig;
        const uint4* xp0 = (pr0 >= 0) ? reinterpret_cast<const uint4*>(qx + static_cast<size_t>(pr0) * 512 + x_off) : nullptr;
        const unsigned carry_e = (w[K - 1] >> (32 - T_C)) | ((w[2 * K - 1] >> (32 - T_C)) << T_C);
        const unsigned nbv = __shfl_sync(0xffffffffu, carry_e, src);
        const unsigned q0 = tig ? (nbv & TM) : 0u;
        const unsigned q1 = tig ? (nbv >> T_C) : 0u;
        uint4 xb0 = make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
          unsigned A[4];
          lno_decode_a4<K>(w, q0, q1, m, s_lut, A);
          if ((m & 1) == 0) xb0 = xp0 ? lb_ldca_u4(xp0 + (m >> 1)) : make_uint4(0u, 0u, 0u, 0u);
          lacc.step(A, (m & 1) ? make_uint2(xb0.z, xb0.w) : make_uint2(xb0.x, xb0.y), tig, ng);
        }
      }
      int di[4];
      lacc.finalize(di, tig);
      const float* tau_e = tau_all + static_cast<size_t>(e) * N_DIM;
      const int n0 = tile * 16 + gi;
      const int n1 = n0 + 8;
      const float t0 = __ldg(tau_e + n0);
      const float t1 = __ldg(tau_e + n1);
      const int p0 = c0, p1 = c0 + 1;
      if (p0 < ng) {
        const float a0 = s_alpha[p0], m0 = s_ew[p0];
        float* dst = out + static_cast<size_t>(s_pair[p0]) * N_DIM;
        dst[n0] = __fmul_rn(__fmul_rn(a0, static_cast<float>(di[0])), __fmul_rn(t0, m0));
        dst[n1] = __fmul_rn(__fmul_rn(a0, static_cast<float>(di[2])), __fmul_rn(t1, m0));
      }
      if (p1 < ng) {
        const float a1 = s_alpha[p1], m1 = s_ew[p1];
        float* dst = out + static_cast<size_t>(s_pair[p1]) * N_DIM;
        dst[n0] = __fmul_rn(__fmul_rn(a1, static_cast<float>(di[1])), __fmul_rn(t0, m1));
        dst[n1] = __fmul_rn(__fmul_rn(a1, static_cast<float>(di[3])), __fmul_rn(t1, m1));
      }
    } else {
      // Prefill WMMA path (ng = 9..32): bit-exact FP16 16x16x16 HMMA.884 / RDNA v_wmma_f32_16x16x16_f16!
      const bool has_m1 = (ng > 16);
      const int xr = tid >> 2;
      const int xq = tid & 3;
      const int x_pair_id = (xr < ng) ? s_pair[xr] : -1;

      Q4WmmaAcc16 acc0, acc1;
      q4_wmma_zero(acc0);
      q4_wmma_zero(acc1);

      #pragma unroll 1
      for (int bi = 0; bi < 2; ++bi) {
        unsigned w[4 * NU];
        #pragma unroll
        for (int u = 0; u < NU; ++u) {
          w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
          w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
        }
        if (bi == 0) {
          const uint4* sp_nxt = sp + NU * 32;
          #pragma unroll
          for (int u = 0; u < NU; ++u) nx[u] = lno_ldcs_u4(sp_nxt + 32 * u);
        }
        const uint2* x_u2 = (x_pair_id >= 0)
            ? reinterpret_cast<const uint2*>(qx + static_cast<size_t>(x_pair_id) * 512 + bi * 256 + 64 * xq)
            : nullptr;
        const unsigned carry_e = (w[K - 1] >> (32 - T_C)) | ((w[2 * K - 1] >> (32 - T_C)) << T_C);
        const unsigned nbv = __shfl_sync(0xffffffffu, carry_e, src);
        const unsigned q0 = tig ? (nbv & TM) : 0u;
        const unsigned q1 = tig ? (nbv >> T_C) : 0u;

        #pragma unroll
        for (int m = 0; m < 8; ++m) {
          unsigned A[4];
          lno_decode_a4<K>(w, q0, q1, m, s_lut, A);
          __half2 h01, h23;
          __half2* sw0 = reinterpret_cast<__half2*>(&s_W[warp][gi][8 * tig]);
          q4_i8x4_to_h2x2(A[0], h01, h23); sw0[0] = h01; sw0[1] = h23;
          q4_i8x4_to_h2x2(A[2], h01, h23); sw0[2] = h01; sw0[3] = h23;
          __half2* sw1 = reinterpret_cast<__half2*>(&s_W[warp][gi + 8][8 * tig]);
          q4_i8x4_to_h2x2(A[1], h01, h23); sw1[0] = h01; sw1[1] = h23;
          q4_i8x4_to_h2x2(A[3], h01, h23); sw1[2] = h01; sw1[3] = h23;

          __half2* sx = reinterpret_cast<__half2*>(&s_X[xr][8 * xq]);
          if (x_u2) {
            const uint2 xv = x_u2[m];
            q4_i8x4_to_h2x2(xv.x, h01, h23); sx[0] = h01; sx[1] = h23;
            q4_i8x4_to_h2x2(xv.y, h01, h23); sx[2] = h01; sx[3] = h23;
          } else {
            const __half2 z = __float2half2_rn(0.0f);
            sx[0] = z; sx[1] = z; sx[2] = z; sx[3] = z;
          }
          __syncthreads();

          #pragma unroll
          for (int kk = 0; kk < 32; kk += 16) {
            Q4WmmaB16Col fb;
            Q4WmmaA16Row fa0;
            q4_wmma_load_b_col(fb, &s_W[warp][0][kk], 40);
            q4_wmma_load_a(fa0, &s_X[0][kk], 40);
            q4_wmma_mma(acc0, fa0, fb);
            if (has_m1) {
              Q4WmmaA16Row fa1;
              q4_wmma_load_a(fa1, &s_X[16][kk], 40);
              q4_wmma_mma(acc1, fa1, fb);
            }
          }
          __syncthreads();
        }
      }

      const float* tau_e = tau_all + static_cast<size_t>(e) * N_DIM;
      const int row_out = tile * 16 + (lane & 15);
      const float t_val = __ldg(tau_e + row_out);
      q4_wmma_store_row_sync(s_ep[warp], acc0, 16);
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int idx = lane + 32 * j;
        const int r   = idx >> 4;
        if (r < ng) {
          out[static_cast<size_t>(s_pair[r]) * N_DIM + row_out] =
              __fmul_rn(__fmul_rn(s_alpha[r], s_ep[warp][idx]), __fmul_rn(t_val, s_ew[r]));
        }
      }
      if (has_m1) {
        q4_wmma_lds_fence();
        q4_wmma_store_row_sync(s_ep[warp], acc1, 16);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int idx = lane + 32 * j;
          const int r   = 16 + (idx >> 4);
          if (r < ng) {
            out[static_cast<size_t>(s_pair[r]) * N_DIM + row_out] =
                __fmul_rn(__fmul_rn(s_alpha[r], s_ep[warp][idx]), __fmul_rn(t_val, s_ew[r]));
          }
        }
      }
    }
    __syncthreads();
#else
    int d[4][4];
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) d[nb][0] = d[nb][1] = d[nb][2] = d[nb][3] = 0;

    const int pr0 = (gi < ng)      ? s_pair[gi]      : -1;
    const int pr1 = (8  + gi < ng) ? s_pair[8  + gi] : -1;
    const int pr2 = (16 + gi < ng) ? s_pair[16 + gi] : -1;
    const int pr3 = (24 + gi < ng) ? s_pair[24 + gi] : -1;

    #pragma unroll 1
    for (int bi = 0; bi < 2; ++bi) {
      unsigned w[4 * NU];
      #pragma unroll
      for (int u = 0; u < NU; ++u) {
        w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
        w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
      }
      if (bi == 0) {
        const uint4* sp_nxt = sp + NU * 32;
        #pragma unroll
        for (int u = 0; u < NU; ++u) nx[u] = lno_ldcs_u4(sp_nxt + 32 * u);
      }

      const int x_off = bi * 256 + 64 * tig;
      const uint4* xp0 = (pr0 >= 0) ? reinterpret_cast<const uint4*>(qx + static_cast<size_t>(pr0) * 512 + x_off) : nullptr;
      const uint4* xp1 = (pr1 >= 0) ? reinterpret_cast<const uint4*>(qx + static_cast<size_t>(pr1) * 512 + x_off) : nullptr;
      const uint4* xp2 = (pr2 >= 0) ? reinterpret_cast<const uint4*>(qx + static_cast<size_t>(pr2) * 512 + x_off) : nullptr;
      const uint4* xp3 = (pr3 >= 0) ? reinterpret_cast<const uint4*>(qx + static_cast<size_t>(pr3) * 512 + x_off) : nullptr;

      const unsigned carry_e = (w[K - 1] >> (32 - T_C)) | ((w[2 * K - 1] >> (32 - T_C)) << T_C);
      const unsigned nbv = __shfl_sync(0xffffffffu, carry_e, src);
      const unsigned q0 = tig ? (nbv & TM) : 0u;
      const unsigned q1 = tig ? (nbv >> T_C) : 0u;

      uint4 xb0 = make_uint4(0u, 0u, 0u, 0u);
      uint4 xb1 = make_uint4(0u, 0u, 0u, 0u);
      uint4 xb2 = make_uint4(0u, 0u, 0u, 0u);
      uint4 xb3 = make_uint4(0u, 0u, 0u, 0u);

#if Q4_HAS_SM80
      #pragma unroll
#else
      #pragma unroll 1
#endif
      for (int m = 0; m < 8; ++m) {
        unsigned A[4];
        lno_decode_a4<K>(w, q0, q1, m, s_lut, A);
        if ((m & 1) == 0) {
          const int mh = m >> 1;
          xb0 = xp0 ? lb_ldca_u4(xp0 + mh) : make_uint4(0u, 0u, 0u, 0u);
          if (n_nb >= 2) xb1 = xp1 ? lb_ldca_u4(xp1 + mh) : make_uint4(0u, 0u, 0u, 0u);
          if (n_nb >= 3) xb2 = xp2 ? lb_ldca_u4(xp2 + mh) : make_uint4(0u, 0u, 0u, 0u);
          if (n_nb >= 4) xb3 = xp3 ? lb_ldca_u4(xp3 + mh) : make_uint4(0u, 0u, 0u, 0u);
        }
        lno_mma_s8(d[0], A, (m & 1) ? make_uint2(xb0.z, xb0.w) : make_uint2(xb0.x, xb0.y));
        if (n_nb >= 2) lno_mma_s8(d[1], A, (m & 1) ? make_uint2(xb1.z, xb1.w) : make_uint2(xb1.x, xb1.y));
        if (n_nb >= 3) lno_mma_s8(d[2], A, (m & 1) ? make_uint2(xb2.z, xb2.w) : make_uint2(xb2.x, xb2.y));
        if (n_nb >= 4) lno_mma_s8(d[3], A, (m & 1) ? make_uint2(xb3.z, xb3.w) : make_uint2(xb3.x, xb3.y));
      }
    }

    const float* tau_e = tau_all + static_cast<size_t>(e) * N_DIM;
    const int n0 = tile * 16 + gi;
    const int n1 = n0 + 8;
    const float t0 = __ldg(tau_e + n0);
    const float t1 = __ldg(tau_e + n1);
    auto store_nb = [&](int nb_idx, const int* di) {
      const int p0 = 8 * nb_idx + c0;
      const int p1 = p0 + 1;
      if (p0 < ng) {
        const float a0 = s_alpha[p0];
        const float m0 = s_ew[p0];
        float* dst = out + static_cast<size_t>(s_pair[p0]) * N_DIM;
        dst[n0] = __fmul_rn(__fmul_rn(a0, static_cast<float>(di[0])), __fmul_rn(t0, m0));
        dst[n1] = __fmul_rn(__fmul_rn(a0, static_cast<float>(di[2])), __fmul_rn(t1, m0));
      }
      if (p1 < ng) {
        const float a1 = s_alpha[p1];
        const float m1 = s_ew[p1];
        float* dst = out + static_cast<size_t>(s_pair[p1]) * N_DIM;
        dst[n0] = __fmul_rn(__fmul_rn(a1, static_cast<float>(di[1])), __fmul_rn(t0, m1));
        dst[n1] = __fmul_rn(__fmul_rn(a1, static_cast<float>(di[3])), __fmul_rn(t1, m1));
      }
    };
    store_nb(0, d[0]);
    if (n_nb >= 2) store_nb(1, d[1]);
    if (n_nb >= 3) store_nb(2, d[2]);
    if (n_nb >= 4) store_nb(3, d[3]);
    __syncthreads();
#endif
  }
}

#if !Q4_IS_HIP && !Q4_NO_PTX && !Q4_FORCE_SM70 && !defined(YSKN_HIP_RDNA4)
// Separate opt-in kernel: eight independent MMA blocks, with only one live B fragment.
// Three-CTA launch bounds allow the extra accumulators without constraining the legacy kernels.
template <int K, bool IsW2>
__global__ void __launch_bounds__(128, 3)
k_q4_moe_lnord_prefill_tile64(
    const uint4* __restrict__ lno_all, const uint4* const* __restrict__ eptr,
    const uint16_t* __restrict__ lut8_all, int lut_stride,
    const float* __restrict__ tau_all, const float* __restrict__ ew,
    int32_t* __restrict__ slice_meta,
    const int32_t* __restrict__ slice_e,
    const int32_t* __restrict__ slice_g0,
    const int32_t* __restrict__ slice_ng,
    const int32_t* __restrict__ gpairs,
    const int8_t* __restrict__ qx, const float* __restrict__ alpha,
    float* __restrict__ out) {
#if Q4_HAS_SM80
  constexpr int NU = K / 2;
  constexpr int T_C = 12 - K;
  constexpr unsigned TM = (1u << T_C) - 1u;
  constexpr int N_DIM = IsW2 ? 2048 : 1024;
  constexpr int X_DIM = IsW2 ? 512 : 2048;
  constexpr int NTILES = N_DIM / 16;
  constexpr int GROUPS = NTILES / 4;
  constexpr int NB = 8;
  constexpr int BI = X_DIM / 256;
  constexpr size_t e_lno_stride = static_cast<size_t>(NTILES) * BI * NU * 32;

  __shared__ __align__(16) uint16_t s_lut[4096];
  __shared__ int32_t s_pair[64];
  __shared__ int32_t s_row[IsW2 ? 1 : 64];
  __shared__ float s_alpha[IsW2 ? 64 : 1];
  __shared__ float s_ew[IsW2 ? 64 : 1];
  __shared__ int32_t s_task;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gi = lane >> 2;
  const int tig = lane & 3;
  const int c0 = 2 * tig;
  const int src = (lane & ~3) | ((tig + 3) & 3);
  const int total_tasks = slice_meta[0] * GROUPS;
  if (static_cast<int>(blockIdx.x) >= total_tasks) return;

  int loaded_e = -1;
  if (lut_stride == 0) {
    for (int i = tid; i < 512; i += 128) {
      reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut8_all) + i);
    }
    __syncthreads();
  }
  while (true) {
    if (tid == 0) s_task = atomicAdd(&slice_meta[IsW2 ? 2 : 1], 1);
    __syncthreads();
    const int task = s_task;
    if (task >= total_tasks) break;
    const int sl = task / GROUPS;
    const int tile = (task % GROUPS) * 4 + warp;
    const int e = slice_e[sl];
    const int g0 = slice_g0[sl];
    const int ng = slice_ng[sl];
    const int n_nb = (ng + 7) >> 3;

    if (lut_stride != 0 && e != loaded_e) {
      const uint16_t* lut_src = lut8_all + static_cast<size_t>(e) * lut_stride;
      for (int i = tid; i < 512; i += 128) {
        reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut_src) + i);
      }
      loaded_e = e;
    }
    if (tid < ng) {
      const int pr = gpairs[g0 + tid];
      s_pair[tid] = pr;
      if constexpr (IsW2) {
        s_alpha[tid] = lb_ldca_f32(alpha + pr);
        s_ew[tid] = lb_ldca_f32(ew + pr);
      } else {
        s_row[tid] = pr >> 3;
      }
    }
    __syncthreads();

    const uint4* e_base = eptr ? eptr[e] : lno_all + static_cast<size_t>(e) * e_lno_stride;
    const uint4* sp = e_base + static_cast<size_t>(tile) * BI * NU * 32 + lane;
    uint4 nx[NU];
    #pragma unroll
    for (int u = 0; u < NU; ++u) nx[u] = lno_ldcs_u4(sp + 32 * u);

    int d[NB][4];
    // W2 scales only once, after its full 512-wide integer reduction.
    float pacc[IsW2 ? 1 : NB][4];
    #pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
      d[nb][0] = d[nb][1] = d[nb][2] = d[nb][3] = 0;
      if constexpr (!IsW2) pacc[nb][0] = pacc[nb][1] = pacc[nb][2] = pacc[nb][3] = 0.0f;
    }
    #pragma unroll 1
    for (int bi = 0; bi < BI; ++bi) {
      unsigned w[4 * NU];
      #pragma unroll
      for (int u = 0; u < NU; ++u) {
        w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
        w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
      }
      if (bi + 1 < BI) {
        const uint4* sp_nxt = sp + static_cast<size_t>(bi + 1) * (NU * 32);
        #pragma unroll
        for (int u = 0; u < NU; ++u) nx[u] = lno_ldcs_u4(sp_nxt + 32 * u);
      }
      const unsigned carry_e = (w[K - 1] >> (32 - T_C)) | ((w[2 * K - 1] >> (32 - T_C)) << T_C);
      const unsigned nbv = __shfl_sync(0xffffffffu, carry_e, src);
      const unsigned q0 = tig ? (nbv & TM) : 0u;
      const unsigned q1 = tig ? (nbv >> T_C) : 0u;

      #pragma unroll
      for (int m = 0; m < 8; m += 2) {
        unsigned A[4], A1[4];
        lno_decode_a4<K>(w, q0, q1, m, s_lut, A);
        lno_decode_a4<K>(w, q0, q1, m + 1, s_lut, A1);
        #pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
          if (nb < n_nb) {
            const int p = 8 * nb + gi;
            uint4 xb = make_uint4(0u, 0u, 0u, 0u);
            if (p < ng) {
              int row;
              if constexpr (IsW2) row = s_pair[p];
              else row = s_row[p];
              const uint4* xp = reinterpret_cast<const uint4*>(
                  qx + static_cast<size_t>(row) * X_DIM + bi * 256 + 64 * tig);
              // Retain vector loads while keeping only one block's B fragment live.
              xb = lb_ldca_u4(xp + (m >> 1));
            }
            lno_mma_s8(d[nb], A, make_uint2(xb.x, xb.y));
            lno_mma_s8(d[nb], A1, make_uint2(xb.z, xb.w));
          }
        }
      }
      if constexpr (!IsW2) {
        if ((bi & 1) == 1) {
          const int grp = bi >> 1;
          #pragma unroll
          for (int nb = 0; nb < NB; ++nb) {
            if (nb < n_nb) {
              const int p0 = 8 * nb + c0, p1 = p0 + 1;
              if (p0 < ng) {
                const float a0 = lb_ldca_f32(alpha + static_cast<size_t>(s_row[p0]) * 4 + grp);
                pacc[nb][0] = __fadd_rn(pacc[nb][0], __fmul_rn(a0, static_cast<float>(d[nb][0])));
                pacc[nb][2] = __fadd_rn(pacc[nb][2], __fmul_rn(a0, static_cast<float>(d[nb][2])));
              }
              if (p1 < ng) {
                const float a1 = lb_ldca_f32(alpha + static_cast<size_t>(s_row[p1]) * 4 + grp);
                pacc[nb][1] = __fadd_rn(pacc[nb][1], __fmul_rn(a1, static_cast<float>(d[nb][1])));
                pacc[nb][3] = __fadd_rn(pacc[nb][3], __fmul_rn(a1, static_cast<float>(d[nb][3])));
              }
              d[nb][0] = d[nb][1] = d[nb][2] = d[nb][3] = 0;
            }
          }
        }
      }
    }
    const float* tau_e = tau_all + static_cast<size_t>(e) * N_DIM;
    const int n0 = tile * 16 + gi, n1 = n0 + 8;
    const float t0 = __ldg(tau_e + n0), t1 = __ldg(tau_e + n1);
    #pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
      if (nb < n_nb) {
        const int p0 = 8 * nb + c0, p1 = p0 + 1;
        if (p0 < ng) {
          float* dst = out + static_cast<size_t>(s_pair[p0]) * N_DIM;
          if constexpr (IsW2) {
            const float a0 = s_alpha[p0], m0 = s_ew[p0];
            dst[n0] = __fmul_rn(__fmul_rn(a0, static_cast<float>(d[nb][0])), __fmul_rn(t0, m0));
            dst[n1] = __fmul_rn(__fmul_rn(a0, static_cast<float>(d[nb][2])), __fmul_rn(t1, m0));
          } else {
            dst[n0] = __fmul_rn(pacc[nb][0], t0);
            dst[n1] = __fmul_rn(pacc[nb][2], t1);
          }
        }
        if (p1 < ng) {
          float* dst = out + static_cast<size_t>(s_pair[p1]) * N_DIM;
          if constexpr (IsW2) {
            const float a1 = s_alpha[p1], m1 = s_ew[p1];
            dst[n0] = __fmul_rn(__fmul_rn(a1, static_cast<float>(d[nb][1])), __fmul_rn(t0, m1));
            dst[n1] = __fmul_rn(__fmul_rn(a1, static_cast<float>(d[nb][3])), __fmul_rn(t1, m1));
          } else {
            dst[n0] = __fmul_rn(pacc[nb][1], t0);
            dst[n1] = __fmul_rn(pacc[nb][3], t1);
          }
        }
      }
    }
    __syncthreads();
  }
#endif  // Q4_HAS_SM80; host dispatch never selects this kernel on older GPUs.
}
#endif

#if defined(YSKN_HIP_RDNA4)
// RDNA 4 K=8 256-thr (8 warps = 8 tiles/CTA, GROUPS=8) SLICE=64 + hot-expert cached multi-slice W13 prefill.
// Reuses decoded trellis weights across up to 64 tokens (4x16 tiles) with 8-VGPR xb reuse; cold experts (<=64)
// use NT loads (zero cache pollution), hot experts (>64) use L0/L1/L2 cached loads across sub-slices of 64.
__global__ void __launch_bounds__(256, 4)
k_q4_moe_lnord_prefill_w13_s64_hip(
    const uint4* __restrict__ lno_all,
    const uint16_t* __restrict__ lut8_all, int lut_stride,
    const float* __restrict__ tau_all,
    int32_t* __restrict__ slice_meta,
    const int32_t* __restrict__ slice_e,
    const int32_t* __restrict__ slice_g0,
    const int32_t* __restrict__ slice_ng,
    const int32_t* __restrict__ gpairs,
    const int8_t* __restrict__ qx,       // [T, 2048]
    const float* __restrict__ alpha,     // [T, 4]
    float* __restrict__ out) {           // [T*8, 1024]
  constexpr int N_DIM  = 1024;
  constexpr int NTILES = 64;
  constexpr int GROUPS = 8;  // 64 tiles / 8 warps

  __shared__ __align__(16) uint16_t s_lut[4096];
  __shared__ int32_t s_pair[64];
  __shared__ int32_t s_row[64];
  __shared__ int32_t s_task;

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r    = lane & 15;
  const int h    = lane >> 4;
  const int r_gi = r & 7;
  const int u_off = (r >> 3) * 64;
  const int pl0  = (r_gi << 2) | (h << 1);
  const int pl1  = pl0 + 1;

  const int n_slices    = slice_meta[0];
  const int total_tasks = n_slices * GROUPS;
  if (static_cast<int>(blockIdx.x) >= total_tasks) return;

  int loaded_e = -1;
  if (lut_stride == 0) {
    for (int i = tid; i < 512; i += 256) {
      reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut8_all) + i);
    }
    __syncthreads();
  }

  constexpr size_t e_lno_stride = static_cast<size_t>(NTILES) * 4 * 2 * 4 * 32;

  auto pair_a8 = [&](unsigned p, unsigned q) -> unsigned {
    const unsigned lo_idx = q | ((p & 0xFFu) << 4);
    const unsigned hi_idx = p >> 4;
    return static_cast<unsigned>(s_lut[lo_idx]) |
           (static_cast<unsigned>(s_lut[hi_idx]) << 16);
  };

  while (true) {
    if (tid == 0) s_task = atomicAdd(&slice_meta[1], 1);
    __syncthreads();
    const int task = s_task;
    if (task >= total_tasks) break;

    const int sl     = task >> 3;
    const int tg_x   = task & 7;
    const int tile   = tg_x * 8 + warp;
    const int e      = slice_e[sl];
    const int g0     = slice_g0[sl];
    const int ng_tot = slice_ng[sl];
    const bool use_cache = (ng_tot > 64);

    if (lut_stride != 0 && e != loaded_e) {
      const uint16_t* lut_src = lut8_all + static_cast<size_t>(e) * lut_stride;
      for (int i = tid; i < 512; i += 256) {
        reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut_src) + i);
      }
      loaded_e = e;
    }

    const uint4* sp_blk = lno_all + static_cast<size_t>(e) * e_lno_stride
                                  + static_cast<size_t>(tile) * 8 * 128;
    auto load_blk = [&](const uint4* bp, uint4 (&dst)[4]) {
      if (use_cache) {
        dst[0] = *(bp + u_off + 0  + pl0);
        dst[1] = *(bp + u_off + 32 + pl0);
        dst[2] = *(bp + u_off + 0  + pl1);
        dst[3] = *(bp + u_off + 32 + pl1);
      } else {
        dst[0] = lno_ldcs_u4(bp + u_off + 0  + pl0);
        dst[1] = lno_ldcs_u4(bp + u_off + 32 + pl0);
        dst[2] = lno_ldcs_u4(bp + u_off + 0  + pl1);
        dst[3] = lno_ldcs_u4(bp + u_off + 32 + pl1);
      }
    };

    const int n_base = tile * 16 + 8 * h;

    #pragma unroll 1
    for (int sub = 0; sub < ng_tot; sub += 64) {
      const int ng = min(64, ng_tot - sub);
      if (tid < ng) {
        const int pr = gpairs[g0 + sub + tid];
        s_pair[tid] = pr;
        s_row[tid]  = pr >> 3;
      }
      __syncthreads();

      const bool has_1 = (ng > 16);
      const bool has_2 = (ng > 32);
      const bool has_3 = (ng > 48);

      uint4 nx[4];
      load_blk(sp_blk, nx);

      float pacc0[8], pacc1[8], pacc2[8], pacc3[8];
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        pacc0[i] = 0.0f; pacc1[i] = 0.0f; pacc2[i] = 0.0f; pacc3[i] = 0.0f;
      }
      yskn_hip::wmma_v8i acc0 = yskn_hip::wmma_i8_zero();
      yskn_hip::wmma_v8i acc1 = yskn_hip::wmma_i8_zero();
      yskn_hip::wmma_v8i acc2 = yskn_hip::wmma_i8_zero();
      yskn_hip::wmma_v8i acc3 = yskn_hip::wmma_i8_zero();

      const int row0 = (r < ng) ? s_row[r] : -1;
      const int row1 = (has_1 && (16 + r < ng)) ? s_row[16 + r] : -1;
      const int row2 = (has_2 && (32 + r < ng)) ? s_row[32 + r] : -1;
      const int row3 = (has_3 && (48 + r < ng)) ? s_row[48 + r] : -1;

      #pragma unroll 1
      for (int bi = 0; bi < 8; ++bi) {
        const int grp = bi >> 1;
        const int blk = bi & 1;
        unsigned wa[8], wb[8];
        wa[0] = nx[0].x; wa[1] = nx[0].y; wa[2] = nx[0].z; wa[3] = nx[0].w;
        wa[4] = nx[1].x; wa[5] = nx[1].y; wa[6] = nx[1].z; wa[7] = nx[1].w;
        wb[0] = nx[2].x; wb[1] = nx[2].y; wb[2] = nx[2].z; wb[3] = nx[2].w;
        wb[4] = nx[3].x; wb[5] = nx[3].y; wb[6] = nx[3].z; wb[7] = nx[3].w;

        if (bi + 1 < 8) {
          load_blk(sp_blk + static_cast<size_t>(bi + 1) * 128, nx);
        }

        const unsigned carry_t1 = wb[7] >> 28;
        const unsigned prev_t1  = __shfl_xor_sync(0xffffffffu, carry_t1, 16);
        unsigned qa = h ? prev_t1 : 0u;
        unsigned qb = wa[7] >> 28;

        const int8_t* qx_bi = qx + h * 128 + bi * 256;
        const uint4* xp0 = (row0 >= 0) ? reinterpret_cast<const uint4*>(qx_bi + static_cast<size_t>(row0) * 2048) : nullptr;
        const uint4* xp1 = (row1 >= 0) ? reinterpret_cast<const uint4*>(qx_bi + static_cast<size_t>(row1) * 2048) : nullptr;
        const uint4* xp2 = (row2 >= 0) ? reinterpret_cast<const uint4*>(qx_bi + static_cast<size_t>(row2) * 2048) : nullptr;
        const uint4* xp3 = (row3 >= 0) ? reinterpret_cast<const uint4*>(qx_bi + static_cast<size_t>(row3) * 2048) : nullptr;

        #pragma unroll
        for (int mh = 0; mh < 4; ++mh) {
          yskn_hip::wmma_v2i a0_lo, a0_hi, a1_lo, a1_hi;
          {
            const unsigned fa = wa[2 * mh], fb = wb[2 * mh];
            const unsigned pa1 = fa & 0xFFFFu, pa2 = fa >> 16;
            const unsigned pb1 = fb & 0xFFFFu, pb2 = fb >> 16;
            a0_lo.x = static_cast<int>(pair_a8(pa1, qa));
            a0_hi.x = static_cast<int>(pair_a8(pa2, pa1 >> 12));
            a0_lo.y = static_cast<int>(pair_a8(pb1, qb));
            a0_hi.y = static_cast<int>(pair_a8(pb2, pb1 >> 12));
            qa = pa2 >> 12;
            qb = pb2 >> 12;
          }
          {
            const unsigned fa = wa[2 * mh + 1], fb = wb[2 * mh + 1];
            const unsigned pa1 = fa & 0xFFFFu, pa2 = fa >> 16;
            const unsigned pb1 = fb & 0xFFFFu, pb2 = fb >> 16;
            a1_lo.x = static_cast<int>(pair_a8(pa1, qa));
            a1_hi.x = static_cast<int>(pair_a8(pa2, pa1 >> 12));
            a1_lo.y = static_cast<int>(pair_a8(pb1, qb));
            a1_hi.y = static_cast<int>(pair_a8(pb2, pb1 >> 12));
            qa = pa2 >> 12;
            qb = pb2 >> 12;
          }

          auto step_tile = [&](yskn_hip::wmma_v8i& acc, const uint4* xp) {
            const uint4 xb0 = xp ? lb_ldca_u4(xp + mh)     : make_uint4(0u, 0u, 0u, 0u);
            const uint4 xb1 = xp ? lb_ldca_u4(xp + 4 + mh) : make_uint4(0u, 0u, 0u, 0u);
            yskn_hip::wmma_v2i b0_lo, b0_hi, b1_lo, b1_hi;
            b0_lo.x = static_cast<int>(xb0.x); b0_lo.y = static_cast<int>(xb1.x);
            b0_hi.x = static_cast<int>(xb0.y); b0_hi.y = static_cast<int>(xb1.y);
            b1_lo.x = static_cast<int>(xb0.z); b1_lo.y = static_cast<int>(xb1.z);
            b1_hi.x = static_cast<int>(xb0.w); b1_hi.y = static_cast<int>(xb1.w);
            yskn_hip::wmma_s8s8(acc, a0_lo, b0_lo);
            yskn_hip::wmma_s8s8(acc, a0_hi, b0_hi);
            yskn_hip::wmma_s8s8(acc, a1_lo, b1_lo);
            yskn_hip::wmma_s8s8(acc, a1_hi, b1_hi);
          };

          step_tile(acc0, xp0);
          if (has_1) step_tile(acc1, xp1);
          if (has_2) step_tile(acc2, xp2);
          if (has_3) step_tile(acc3, xp3);
        }

        if (blk == 1) {
          if (row0 >= 0) {
            const float a0 = lb_ldca_f32(alpha + static_cast<size_t>(row0) * 4 + grp);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
              pacc0[i] = __fadd_rn(pacc0[i], __fmul_rn(a0, static_cast<float>(acc0[i])));
            }
          }
          acc0 = yskn_hip::wmma_i8_zero();
          if (has_1) {
            if (row1 >= 0) {
              const float a1 = lb_ldca_f32(alpha + static_cast<size_t>(row1) * 4 + grp);
              #pragma unroll
              for (int i = 0; i < 8; ++i) {
                pacc1[i] = __fadd_rn(pacc1[i], __fmul_rn(a1, static_cast<float>(acc1[i])));
              }
            }
            acc1 = yskn_hip::wmma_i8_zero();
          }
          if (has_2) {
            if (row2 >= 0) {
              const float a2 = lb_ldca_f32(alpha + static_cast<size_t>(row2) * 4 + grp);
              #pragma unroll
              for (int i = 0; i < 8; ++i) {
                pacc2[i] = __fadd_rn(pacc2[i], __fmul_rn(a2, static_cast<float>(acc2[i])));
              }
            }
            acc2 = yskn_hip::wmma_i8_zero();
          }
          if (has_3) {
            if (row3 >= 0) {
              const float a3 = lb_ldca_f32(alpha + static_cast<size_t>(row3) * 4 + grp);
              #pragma unroll
              for (int i = 0; i < 8; ++i) {
                pacc3[i] = __fadd_rn(pacc3[i], __fmul_rn(a3, static_cast<float>(acc3[i])));
              }
            }
            acc3 = yskn_hip::wmma_i8_zero();
          }
        }
      }

      const float* tau_e = tau_all + static_cast<size_t>(e) * N_DIM + n_base;
      const float4 tau0 = __ldg(reinterpret_cast<const float4*>(tau_e));
      const float4 tau1 = __ldg(reinterpret_cast<const float4*>(tau_e + 4));
      if (r < ng) {
        float4* dst4 = reinterpret_cast<float4*>(out + static_cast<size_t>(s_pair[r]) * N_DIM + n_base);
        dst4[0] = make_float4(__fmul_rn(pacc0[0], tau0.x), __fmul_rn(pacc0[1], tau0.y),
                              __fmul_rn(pacc0[2], tau0.z), __fmul_rn(pacc0[3], tau0.w));
        dst4[1] = make_float4(__fmul_rn(pacc0[4], tau1.x), __fmul_rn(pacc0[5], tau1.y),
                              __fmul_rn(pacc0[6], tau1.z), __fmul_rn(pacc0[7], tau1.w));
      }
      if (has_1 && (16 + r < ng)) {
        float4* dst4 = reinterpret_cast<float4*>(out + static_cast<size_t>(s_pair[16 + r]) * N_DIM + n_base);
        dst4[0] = make_float4(__fmul_rn(pacc1[0], tau0.x), __fmul_rn(pacc1[1], tau0.y),
                              __fmul_rn(pacc1[2], tau0.z), __fmul_rn(pacc1[3], tau0.w));
        dst4[1] = make_float4(__fmul_rn(pacc1[4], tau1.x), __fmul_rn(pacc1[5], tau1.y),
                              __fmul_rn(pacc1[6], tau1.z), __fmul_rn(pacc1[7], tau1.w));
      }
      if (has_2 && (32 + r < ng)) {
        float4* dst4 = reinterpret_cast<float4*>(out + static_cast<size_t>(s_pair[32 + r]) * N_DIM + n_base);
        dst4[0] = make_float4(__fmul_rn(pacc2[0], tau0.x), __fmul_rn(pacc2[1], tau0.y),
                              __fmul_rn(pacc2[2], tau0.z), __fmul_rn(pacc2[3], tau0.w));
        dst4[1] = make_float4(__fmul_rn(pacc2[4], tau1.x), __fmul_rn(pacc2[5], tau1.y),
                              __fmul_rn(pacc2[6], tau1.z), __fmul_rn(pacc2[7], tau1.w));
      }
      if (has_3 && (48 + r < ng)) {
        float4* dst4 = reinterpret_cast<float4*>(out + static_cast<size_t>(s_pair[48 + r]) * N_DIM + n_base);
        dst4[0] = make_float4(__fmul_rn(pacc3[0], tau0.x), __fmul_rn(pacc3[1], tau0.y),
                              __fmul_rn(pacc3[2], tau0.z), __fmul_rn(pacc3[3], tau0.w));
        dst4[1] = make_float4(__fmul_rn(pacc3[4], tau1.x), __fmul_rn(pacc3[5], tau1.y),
                              __fmul_rn(pacc3[6], tau1.z), __fmul_rn(pacc3[7], tau1.w));
      }
      __syncthreads();
    }
  }
}

// RDNA 4 K=8 256-thr (8 warps = 8 tiles/CTA, GROUPS=16) SLICE=64 + hot-expert cached multi-slice W2 prefill.
__global__ void __launch_bounds__(256, 5)
k_q4_moe_lnord_prefill_w2_s64_hip(
    const uint4* __restrict__ lno_all,
    const uint16_t* __restrict__ lut8_all, int lut_stride,
    const float* __restrict__ tau_all,
    const float* __restrict__ ew,        // [T*8]
    int32_t* __restrict__ slice_meta,
    const int32_t* __restrict__ slice_e,
    const int32_t* __restrict__ slice_g0,
    const int32_t* __restrict__ slice_ng,
    const int32_t* __restrict__ gpairs,
    const int8_t* __restrict__ qx,       // [T*8, 512]
    const float* __restrict__ alpha,     // [T*8, 1]
    float* __restrict__ out) {           // [T*8, 2048]
  constexpr int N_DIM  = 2048;
  constexpr int NTILES = 128;
  constexpr int GROUPS = 16;  // 128 tiles / 8 warps

  __shared__ __align__(16) uint16_t s_lut[4096];
  __shared__ int32_t s_pair[64];
  __shared__ float   s_alpha[64];
  __shared__ float   s_ew[64];
  __shared__ int32_t s_task;

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r    = lane & 15;
  const int h    = lane >> 4;
  const int r_gi = r & 7;
  const int u_off = (r >> 3) * 64;
  const int pl0  = (r_gi << 2) | (h << 1);
  const int pl1  = pl0 + 1;

  const int n_slices    = slice_meta[0];
  const int total_tasks = n_slices * GROUPS;
  if (static_cast<int>(blockIdx.x) >= total_tasks) return;

  int loaded_e = -1;
  if (lut_stride == 0) {
    for (int i = tid; i < 512; i += 256) {
      reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut8_all) + i);
    }
    __syncthreads();
  }

  constexpr size_t e_lno_stride = static_cast<size_t>(NTILES) * 2 * 4 * 32;

  auto pair_a8 = [&](unsigned p, unsigned q) -> unsigned {
    const unsigned lo_idx = q | ((p & 0xFFu) << 4);
    const unsigned hi_idx = p >> 4;
    return static_cast<unsigned>(s_lut[lo_idx]) |
           (static_cast<unsigned>(s_lut[hi_idx]) << 16);
  };

  while (true) {
    if (tid == 0) s_task = atomicAdd(&slice_meta[2], 1);
    __syncthreads();
    const int task = s_task;
    if (task >= total_tasks) break;

    const int sl     = task >> 4;
    const int tg_x   = task & 15;
    const int tile   = tg_x * 8 + warp;
    const int e      = slice_e[sl];
    const int g0     = slice_g0[sl];
    const int ng_tot = slice_ng[sl];
    const bool use_cache = (ng_tot > 64);

    if (lut_stride != 0 && e != loaded_e) {
      const uint16_t* lut_src = lut8_all + static_cast<size_t>(e) * lut_stride;
      for (int i = tid; i < 512; i += 256) {
        reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut_src) + i);
      }
      loaded_e = e;
    }

    const uint4* sp_blk = lno_all + static_cast<size_t>(e) * e_lno_stride
                                  + static_cast<size_t>(tile) * 2 * 128;
    auto load_blk = [&](const uint4* bp, uint4 (&dst)[4]) {
      if (use_cache) {
        dst[0] = *(bp + u_off + 0  + pl0);
        dst[1] = *(bp + u_off + 32 + pl0);
        dst[2] = *(bp + u_off + 0  + pl1);
        dst[3] = *(bp + u_off + 32 + pl1);
      } else {
        dst[0] = lno_ldcs_u4(bp + u_off + 0  + pl0);
        dst[1] = lno_ldcs_u4(bp + u_off + 32 + pl0);
        dst[2] = lno_ldcs_u4(bp + u_off + 0  + pl1);
        dst[3] = lno_ldcs_u4(bp + u_off + 32 + pl1);
      }
    };

    const int n_base = tile * 16 + 8 * h;

    #pragma unroll 1
    for (int sub = 0; sub < ng_tot; sub += 64) {
      const int ng = min(64, ng_tot - sub);
      if (tid < ng) {
        const int pr = gpairs[g0 + sub + tid];
        s_pair[tid]  = pr;
        s_alpha[tid] = lb_ldca_f32(alpha + pr);
        s_ew[tid]    = lb_ldca_f32(ew + pr);
      }
      __syncthreads();

      const bool has_1 = (ng > 16);
      const bool has_2 = (ng > 32);
      const bool has_3 = (ng > 48);

      uint4 nx[4];
      load_blk(sp_blk, nx);

      yskn_hip::wmma_v8i acc0 = yskn_hip::wmma_i8_zero();
      yskn_hip::wmma_v8i acc1 = yskn_hip::wmma_i8_zero();
      yskn_hip::wmma_v8i acc2 = yskn_hip::wmma_i8_zero();
      yskn_hip::wmma_v8i acc3 = yskn_hip::wmma_i8_zero();

      const int pr0 = (r < ng) ? s_pair[r] : -1;
      const int pr1 = (has_1 && (16 + r < ng)) ? s_pair[16 + r] : -1;
      const int pr2 = (has_2 && (32 + r < ng)) ? s_pair[32 + r] : -1;
      const int pr3 = (has_3 && (48 + r < ng)) ? s_pair[48 + r] : -1;

      #pragma unroll
      for (int bi = 0; bi < 2; ++bi) {
        unsigned wa[8], wb[8];
        wa[0] = nx[0].x; wa[1] = nx[0].y; wa[2] = nx[0].z; wa[3] = nx[0].w;
        wa[4] = nx[1].x; wa[5] = nx[1].y; wa[6] = nx[1].z; wa[7] = nx[1].w;
        wb[0] = nx[2].x; wb[1] = nx[2].y; wb[2] = nx[2].z; wb[3] = nx[2].w;
        wb[4] = nx[3].x; wb[5] = nx[3].y; wb[6] = nx[3].z; wb[7] = nx[3].w;

        if (bi == 0) {
          load_blk(sp_blk + 128, nx);
        }

        const unsigned carry_t1 = wb[7] >> 28;
        const unsigned prev_t1  = __shfl_xor_sync(0xffffffffu, carry_t1, 16);
        unsigned qa = h ? prev_t1 : 0u;
        unsigned qb = wa[7] >> 28;

        const int8_t* qx_bi = qx + h * 128 + bi * 256;
        const uint4* xp0 = (pr0 >= 0) ? reinterpret_cast<const uint4*>(qx_bi + static_cast<size_t>(pr0) * 512) : nullptr;
        const uint4* xp1 = (pr1 >= 0) ? reinterpret_cast<const uint4*>(qx_bi + static_cast<size_t>(pr1) * 512) : nullptr;
        const uint4* xp2 = (pr2 >= 0) ? reinterpret_cast<const uint4*>(qx_bi + static_cast<size_t>(pr2) * 512) : nullptr;
        const uint4* xp3 = (pr3 >= 0) ? reinterpret_cast<const uint4*>(qx_bi + static_cast<size_t>(pr3) * 512) : nullptr;

        #pragma unroll
        for (int mh = 0; mh < 4; ++mh) {
          yskn_hip::wmma_v2i a0_lo, a0_hi, a1_lo, a1_hi;
          {
            const unsigned fa = wa[2 * mh], fb = wb[2 * mh];
            const unsigned pa1 = fa & 0xFFFFu, pa2 = fa >> 16;
            const unsigned pb1 = fb & 0xFFFFu, pb2 = fb >> 16;
            a0_lo.x = static_cast<int>(pair_a8(pa1, qa));
            a0_hi.x = static_cast<int>(pair_a8(pa2, pa1 >> 12));
            a0_lo.y = static_cast<int>(pair_a8(pb1, qb));
            a0_hi.y = static_cast<int>(pair_a8(pb2, pb1 >> 12));
            qa = pa2 >> 12;
            qb = pb2 >> 12;
          }
          {
            const unsigned fa = wa[2 * mh + 1], fb = wb[2 * mh + 1];
            const unsigned pa1 = fa & 0xFFFFu, pa2 = fa >> 16;
            const unsigned pb1 = fb & 0xFFFFu, pb2 = fb >> 16;
            a1_lo.x = static_cast<int>(pair_a8(pa1, qa));
            a1_hi.x = static_cast<int>(pair_a8(pa2, pa1 >> 12));
            a1_lo.y = static_cast<int>(pair_a8(pb1, qb));
            a1_hi.y = static_cast<int>(pair_a8(pb2, pb1 >> 12));
            qa = pa2 >> 12;
            qb = pb2 >> 12;
          }

          auto step_tile = [&](yskn_hip::wmma_v8i& acc, const uint4* xp) {
            const uint4 xb0 = xp ? lb_ldca_u4(xp + mh)     : make_uint4(0u, 0u, 0u, 0u);
            const uint4 xb1 = xp ? lb_ldca_u4(xp + 4 + mh) : make_uint4(0u, 0u, 0u, 0u);
            yskn_hip::wmma_v2i b0_lo, b0_hi, b1_lo, b1_hi;
            b0_lo.x = static_cast<int>(xb0.x); b0_lo.y = static_cast<int>(xb1.x);
            b0_hi.x = static_cast<int>(xb0.y); b0_hi.y = static_cast<int>(xb1.y);
            b1_lo.x = static_cast<int>(xb0.z); b1_lo.y = static_cast<int>(xb1.z);
            b1_hi.x = static_cast<int>(xb0.w); b1_hi.y = static_cast<int>(xb1.w);
            yskn_hip::wmma_s8s8(acc, a0_lo, b0_lo);
            yskn_hip::wmma_s8s8(acc, a0_hi, b0_hi);
            yskn_hip::wmma_s8s8(acc, a1_lo, b1_lo);
            yskn_hip::wmma_s8s8(acc, a1_hi, b1_hi);
          };

          step_tile(acc0, xp0);
          if (has_1) step_tile(acc1, xp1);
          if (has_2) step_tile(acc2, xp2);
          if (has_3) step_tile(acc3, xp3);
        }
      }

      const float* tau_e = tau_all + static_cast<size_t>(e) * N_DIM + n_base;
      const float4 tau0 = __ldg(reinterpret_cast<const float4*>(tau_e));
      const float4 tau1 = __ldg(reinterpret_cast<const float4*>(tau_e + 4));
      if (pr0 >= 0) {
        const float a0 = s_alpha[r];
        const float m0 = s_ew[r];
        float4* dst4 = reinterpret_cast<float4*>(out + static_cast<size_t>(pr0) * N_DIM + n_base);
        dst4[0] = make_float4(
            __fmul_rn(__fmul_rn(a0, static_cast<float>(acc0[0])), __fmul_rn(tau0.x, m0)),
            __fmul_rn(__fmul_rn(a0, static_cast<float>(acc0[1])), __fmul_rn(tau0.y, m0)),
            __fmul_rn(__fmul_rn(a0, static_cast<float>(acc0[2])), __fmul_rn(tau0.z, m0)),
            __fmul_rn(__fmul_rn(a0, static_cast<float>(acc0[3])), __fmul_rn(tau0.w, m0)));
        dst4[1] = make_float4(
            __fmul_rn(__fmul_rn(a0, static_cast<float>(acc0[4])), __fmul_rn(tau1.x, m0)),
            __fmul_rn(__fmul_rn(a0, static_cast<float>(acc0[5])), __fmul_rn(tau1.y, m0)),
            __fmul_rn(__fmul_rn(a0, static_cast<float>(acc0[6])), __fmul_rn(tau1.z, m0)),
            __fmul_rn(__fmul_rn(a0, static_cast<float>(acc0[7])), __fmul_rn(tau1.w, m0)));
      }
      if (has_1 && pr1 >= 0) {
        const float a1 = s_alpha[16 + r];
        const float m1 = s_ew[16 + r];
        float4* dst4 = reinterpret_cast<float4*>(out + static_cast<size_t>(pr1) * N_DIM + n_base);
        dst4[0] = make_float4(
            __fmul_rn(__fmul_rn(a1, static_cast<float>(acc1[0])), __fmul_rn(tau0.x, m1)),
            __fmul_rn(__fmul_rn(a1, static_cast<float>(acc1[1])), __fmul_rn(tau0.y, m1)),
            __fmul_rn(__fmul_rn(a1, static_cast<float>(acc1[2])), __fmul_rn(tau0.z, m1)),
            __fmul_rn(__fmul_rn(a1, static_cast<float>(acc1[3])), __fmul_rn(tau0.w, m1)));
        dst4[1] = make_float4(
            __fmul_rn(__fmul_rn(a1, static_cast<float>(acc1[4])), __fmul_rn(tau1.x, m1)),
            __fmul_rn(__fmul_rn(a1, static_cast<float>(acc1[5])), __fmul_rn(tau1.y, m1)),
            __fmul_rn(__fmul_rn(a1, static_cast<float>(acc1[6])), __fmul_rn(tau1.z, m1)),
            __fmul_rn(__fmul_rn(a1, static_cast<float>(acc1[7])), __fmul_rn(tau1.w, m1)));
      }
      if (has_2 && pr2 >= 0) {
        const float a2 = s_alpha[32 + r];
        const float m2 = s_ew[32 + r];
        float4* dst4 = reinterpret_cast<float4*>(out + static_cast<size_t>(pr2) * N_DIM + n_base);
        dst4[0] = make_float4(
            __fmul_rn(__fmul_rn(a2, static_cast<float>(acc2[0])), __fmul_rn(tau0.x, m2)),
            __fmul_rn(__fmul_rn(a2, static_cast<float>(acc2[1])), __fmul_rn(tau0.y, m2)),
            __fmul_rn(__fmul_rn(a2, static_cast<float>(acc2[2])), __fmul_rn(tau0.z, m2)),
            __fmul_rn(__fmul_rn(a2, static_cast<float>(acc2[3])), __fmul_rn(tau0.w, m2)));
        dst4[1] = make_float4(
            __fmul_rn(__fmul_rn(a2, static_cast<float>(acc2[4])), __fmul_rn(tau1.x, m2)),
            __fmul_rn(__fmul_rn(a2, static_cast<float>(acc2[5])), __fmul_rn(tau1.y, m2)),
            __fmul_rn(__fmul_rn(a2, static_cast<float>(acc2[6])), __fmul_rn(tau1.z, m2)),
            __fmul_rn(__fmul_rn(a2, static_cast<float>(acc2[7])), __fmul_rn(tau1.w, m2)));
      }
      if (has_3 && pr3 >= 0) {
        const float a3 = s_alpha[48 + r];
        const float m3 = s_ew[48 + r];
        float4* dst4 = reinterpret_cast<float4*>(out + static_cast<size_t>(pr3) * N_DIM + n_base);
        dst4[0] = make_float4(
            __fmul_rn(__fmul_rn(a3, static_cast<float>(acc3[0])), __fmul_rn(tau0.x, m3)),
            __fmul_rn(__fmul_rn(a3, static_cast<float>(acc3[1])), __fmul_rn(tau0.y, m3)),
            __fmul_rn(__fmul_rn(a3, static_cast<float>(acc3[2])), __fmul_rn(tau0.z, m3)),
            __fmul_rn(__fmul_rn(a3, static_cast<float>(acc3[3])), __fmul_rn(tau0.w, m3)));
        dst4[1] = make_float4(
            __fmul_rn(__fmul_rn(a3, static_cast<float>(acc3[4])), __fmul_rn(tau1.x, m3)),
            __fmul_rn(__fmul_rn(a3, static_cast<float>(acc3[5])), __fmul_rn(tau1.y, m3)),
            __fmul_rn(__fmul_rn(a3, static_cast<float>(acc3[6])), __fmul_rn(tau1.z, m3)),
            __fmul_rn(__fmul_rn(a3, static_cast<float>(acc3[7])), __fmul_rn(tau1.w, m3)));
      }
      __syncthreads();
    }
  }
}

// Separate T>=512 prefill-only W2 kernel writing FP16 d_pair_out (32 MiB MALL-resident vs 64 MiB FP32, 1x uint4 store).
// Keeps k_q4_moe_lnord_prefill_w2_s64_hip 100% verbatim for small-T (<512) prompts so decode & ja_mix stay bit-identical.
__global__ void __launch_bounds__(256, 5)
k_q4_moe_lnord_prefill_w2_s64_f16_hip(
    const uint4* __restrict__ lno_all,
    const uint16_t* __restrict__ lut8_all, int lut_stride,
    const float* __restrict__ tau_all,
    const float* __restrict__ ew,        // [T*8]
    int32_t* __restrict__ slice_meta,
    const int32_t* __restrict__ slice_e,
    const int32_t* __restrict__ slice_g0,
    const int32_t* __restrict__ slice_ng,
    const int32_t* __restrict__ gpairs,
    const int8_t* __restrict__ qx,       // [T*8, 512]
    const float* __restrict__ alpha,     // [T*8, 1]
    __half* __restrict__ out_h) {        // [T*8, 2048] FP16
  constexpr int N_DIM  = 2048;
  constexpr int NTILES = 128;
  constexpr int GROUPS = 16;  // 128 tiles / 8 warps

  __shared__ __align__(16) uint16_t s_lut[4096];
  __shared__ int32_t s_pair[64];
  __shared__ float   s_alpha[64];
  __shared__ float   s_ew[64];
  __shared__ int32_t s_task;

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r    = lane & 15;
  const int h    = lane >> 4;
  const int r_gi = r & 7;
  const int u_off = (r >> 3) * 64;
  const int pl0  = (r_gi << 2) | (h << 1);
  const int pl1  = pl0 + 1;

  const int n_slices    = slice_meta[0];
  const int total_tasks = n_slices * GROUPS;
  if (static_cast<int>(blockIdx.x) >= total_tasks) return;

  int loaded_e = -1;
  if (lut_stride == 0) {
    for (int i = tid; i < 512; i += 256) {
      reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut8_all) + i);
    }
    __syncthreads();
  }

  constexpr size_t e_lno_stride = static_cast<size_t>(NTILES) * 2 * 4 * 32;

  auto pair_a8 = [&](unsigned p, unsigned q) -> unsigned {
    const unsigned lo_idx = q | ((p & 0xFFu) << 4);
    const unsigned hi_idx = p >> 4;
    return static_cast<unsigned>(s_lut[lo_idx]) |
           (static_cast<unsigned>(s_lut[hi_idx]) << 16);
  };

  auto clamp_f16 = [](float v) -> float {
    return fminf(fmaxf(v, -65504.0f), 65504.0f);
  };

  while (true) {
    if (tid == 0) s_task = atomicAdd(&slice_meta[2], 1);
    __syncthreads();
    const int task = s_task;
    if (task >= total_tasks) break;

    const int sl     = task >> 4;
    const int tg_x   = task & 15;
    const int tile   = tg_x * 8 + warp;
    const int e      = slice_e[sl];
    const int g0     = slice_g0[sl];
    const int ng_tot = slice_ng[sl];
    const bool use_cache = (ng_tot > 64);

    if (lut_stride != 0 && e != loaded_e) {
      const uint16_t* lut_src = lut8_all + static_cast<size_t>(e) * lut_stride;
      for (int i = tid; i < 512; i += 256) {
        reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut_src) + i);
      }
      loaded_e = e;
    }

    const uint4* sp_blk = lno_all + static_cast<size_t>(e) * e_lno_stride
                                  + static_cast<size_t>(tile) * 2 * 128;
    auto load_blk = [&](const uint4* bp, uint4 (&dst)[4]) {
      if (use_cache) {
        dst[0] = *(bp + u_off + 0  + pl0);
        dst[1] = *(bp + u_off + 32 + pl0);
        dst[2] = *(bp + u_off + 0  + pl1);
        dst[3] = *(bp + u_off + 32 + pl1);
      } else {
        dst[0] = lno_ldcs_u4(bp + u_off + 0  + pl0);
        dst[1] = lno_ldcs_u4(bp + u_off + 32 + pl0);
        dst[2] = lno_ldcs_u4(bp + u_off + 0  + pl1);
        dst[3] = lno_ldcs_u4(bp + u_off + 32 + pl1);
      }
    };

    const int n_base = tile * 16 + 8 * h;

    #pragma unroll 1
    for (int sub = 0; sub < ng_tot; sub += 64) {
      const int ng = min(64, ng_tot - sub);
      if (tid < ng) {
        const int pr = gpairs[g0 + sub + tid];
        s_pair[tid]  = pr;
        s_alpha[tid] = lb_ldca_f32(alpha + pr);
        s_ew[tid]    = lb_ldca_f32(ew + pr);
      }
      __syncthreads();

      const bool has_1 = (ng > 16);
      const bool has_2 = (ng > 32);
      const bool has_3 = (ng > 48);

      uint4 nx[4];
      load_blk(sp_blk, nx);

      yskn_hip::wmma_v8i acc0 = yskn_hip::wmma_i8_zero();
      yskn_hip::wmma_v8i acc1 = yskn_hip::wmma_i8_zero();
      yskn_hip::wmma_v8i acc2 = yskn_hip::wmma_i8_zero();
      yskn_hip::wmma_v8i acc3 = yskn_hip::wmma_i8_zero();

      const int pr0 = (r < ng) ? s_pair[r] : -1;
      const int pr1 = (has_1 && (16 + r < ng)) ? s_pair[16 + r] : -1;
      const int pr2 = (has_2 && (32 + r < ng)) ? s_pair[32 + r] : -1;
      const int pr3 = (has_3 && (48 + r < ng)) ? s_pair[48 + r] : -1;

      #pragma unroll
      for (int bi = 0; bi < 2; ++bi) {
        unsigned wa[8], wb[8];
        wa[0] = nx[0].x; wa[1] = nx[0].y; wa[2] = nx[0].z; wa[3] = nx[0].w;
        wa[4] = nx[1].x; wa[5] = nx[1].y; wa[6] = nx[1].z; wa[7] = nx[1].w;
        wb[0] = nx[2].x; wb[1] = nx[2].y; wb[2] = nx[2].z; wb[3] = nx[2].w;
        wb[4] = nx[3].x; wb[5] = nx[3].y; wb[6] = nx[3].z; wb[7] = nx[3].w;

        if (bi == 0) {
          load_blk(sp_blk + 128, nx);
        }

        const unsigned carry_t1 = wb[7] >> 28;
        const unsigned prev_t1  = __shfl_xor_sync(0xffffffffu, carry_t1, 16);
        unsigned qa = h ? prev_t1 : 0u;
        unsigned qb = wa[7] >> 28;

        const int8_t* qx_bi = qx + h * 128 + bi * 256;
        const uint4* xp0 = (pr0 >= 0) ? reinterpret_cast<const uint4*>(qx_bi + static_cast<size_t>(pr0) * 512) : nullptr;
        const uint4* xp1 = (pr1 >= 0) ? reinterpret_cast<const uint4*>(qx_bi + static_cast<size_t>(pr1) * 512) : nullptr;
        const uint4* xp2 = (pr2 >= 0) ? reinterpret_cast<const uint4*>(qx_bi + static_cast<size_t>(pr2) * 512) : nullptr;
        const uint4* xp3 = (pr3 >= 0) ? reinterpret_cast<const uint4*>(qx_bi + static_cast<size_t>(pr3) * 512) : nullptr;

        #pragma unroll
        for (int mh = 0; mh < 4; ++mh) {
          yskn_hip::wmma_v2i a0_lo, a0_hi, a1_lo, a1_hi;
          {
            const unsigned fa = wa[2 * mh], fb = wb[2 * mh];
            const unsigned pa1 = fa & 0xFFFFu, pa2 = fa >> 16;
            const unsigned pb1 = fb & 0xFFFFu, pb2 = fb >> 16;
            a0_lo.x = static_cast<int>(pair_a8(pa1, qa));
            a0_hi.x = static_cast<int>(pair_a8(pa2, pa1 >> 12));
            a0_lo.y = static_cast<int>(pair_a8(pb1, qb));
            a0_hi.y = static_cast<int>(pair_a8(pb2, pb1 >> 12));
            qa = pa2 >> 12;
            qb = pb2 >> 12;
          }
          {
            const unsigned fa = wa[2 * mh + 1], fb = wb[2 * mh + 1];
            const unsigned pa1 = fa & 0xFFFFu, pa2 = fa >> 16;
            const unsigned pb1 = fb & 0xFFFFu, pb2 = fb >> 16;
            a1_lo.x = static_cast<int>(pair_a8(pa1, qa));
            a1_hi.x = static_cast<int>(pair_a8(pa2, pa1 >> 12));
            a1_lo.y = static_cast<int>(pair_a8(pb1, qb));
            a1_hi.y = static_cast<int>(pair_a8(pb2, pb1 >> 12));
            qa = pa2 >> 12;
            qb = pb2 >> 12;
          }

          auto step_tile = [&](yskn_hip::wmma_v8i& acc, const uint4* xp) {
            const uint4 xb0 = xp ? lb_ldca_u4(xp + mh)     : make_uint4(0u, 0u, 0u, 0u);
            const uint4 xb1 = xp ? lb_ldca_u4(xp + 4 + mh) : make_uint4(0u, 0u, 0u, 0u);
            yskn_hip::wmma_v2i b0_lo, b0_hi, b1_lo, b1_hi;
            b0_lo.x = static_cast<int>(xb0.x); b0_lo.y = static_cast<int>(xb1.x);
            b0_hi.x = static_cast<int>(xb0.y); b0_hi.y = static_cast<int>(xb1.y);
            b1_lo.x = static_cast<int>(xb0.z); b1_lo.y = static_cast<int>(xb1.z);
            b1_hi.x = static_cast<int>(xb0.w); b1_hi.y = static_cast<int>(xb1.w);
            yskn_hip::wmma_s8s8(acc, a0_lo, b0_lo);
            yskn_hip::wmma_s8s8(acc, a0_hi, b0_hi);
            yskn_hip::wmma_s8s8(acc, a1_lo, b1_lo);
            yskn_hip::wmma_s8s8(acc, a1_hi, b1_hi);
          };

          step_tile(acc0, xp0);
          if (has_1) step_tile(acc1, xp1);
          if (has_2) step_tile(acc2, xp2);
          if (has_3) step_tile(acc3, xp3);
        }
      }

      const float* tau_e = tau_all + static_cast<size_t>(e) * N_DIM + n_base;
      const float4 tau0 = __ldg(reinterpret_cast<const float4*>(tau_e));
      const float4 tau1 = __ldg(reinterpret_cast<const float4*>(tau_e + 4));
      auto store_h8 = [&](int pr, float al, float m, const yskn_hip::wmma_v8i& acc) {
        const float v0 = clamp_f16(__fmul_rn(__fmul_rn(al, static_cast<float>(acc[0])), __fmul_rn(tau0.x, m)));
        const float v1 = clamp_f16(__fmul_rn(__fmul_rn(al, static_cast<float>(acc[1])), __fmul_rn(tau0.y, m)));
        const float v2 = clamp_f16(__fmul_rn(__fmul_rn(al, static_cast<float>(acc[2])), __fmul_rn(tau0.z, m)));
        const float v3 = clamp_f16(__fmul_rn(__fmul_rn(al, static_cast<float>(acc[3])), __fmul_rn(tau0.w, m)));
        const float v4 = clamp_f16(__fmul_rn(__fmul_rn(al, static_cast<float>(acc[4])), __fmul_rn(tau1.x, m)));
        const float v5 = clamp_f16(__fmul_rn(__fmul_rn(al, static_cast<float>(acc[5])), __fmul_rn(tau1.y, m)));
        const float v6 = clamp_f16(__fmul_rn(__fmul_rn(al, static_cast<float>(acc[6])), __fmul_rn(tau1.z, m)));
        const float v7 = clamp_f16(__fmul_rn(__fmul_rn(al, static_cast<float>(acc[7])), __fmul_rn(tau1.w, m)));
        const __half2 h01 = __float22half2_rn(make_float2(v0, v1));
        const __half2 h23 = __float22half2_rn(make_float2(v2, v3));
        const __half2 h45 = __float22half2_rn(make_float2(v4, v5));
        const __half2 h67 = __float22half2_rn(make_float2(v6, v7));
        uint4 pk;
        memcpy(&pk.x, &h01, 4);
        memcpy(&pk.y, &h23, 4);
        memcpy(&pk.z, &h45, 4);
        memcpy(&pk.w, &h67, 4);
        *reinterpret_cast<uint4*>(out_h + static_cast<size_t>(pr) * N_DIM + n_base) = pk;
      };
      if (pr0 >= 0) store_h8(pr0, s_alpha[r],      s_ew[r],      acc0);
      if (has_1 && pr1 >= 0) store_h8(pr1, s_alpha[16 + r], s_ew[16 + r], acc1);
      if (has_2 && pr2 >= 0) store_h8(pr2, s_alpha[32 + r], s_ew[32 + r], acc2);
      if (has_3 && pr3 >= 0) store_h8(pr3, s_alpha[48 + r], s_ew[48 + r], acc3);
      __syncthreads();
    }
  }
}

// 128-bit coalesced bit-permuted WHT SwiGLU + W2 rot_in_a8 for T>=512 prefill (4x fewer loads, 4x coalesced stores)
__global__ void __launch_bounds__(128, 8)
k_q4_moe_lnord_swiglu_rot_f4_hip(
    const float* __restrict__ gu_rot,     // [n_pairs, 1024] FP32
    const int8_t* __restrict__ sg_out_g,  // [512] or nullptr
    const int8_t* __restrict__ sg_out_u,  // [512] or nullptr
    const int8_t* __restrict__ sg_in_w2,  // [512]
    int8_t* __restrict__ qx_act,          // [n_pairs, 512]
    float* __restrict__ alpha_act,        // [n_pairs, 1]
    int n_pairs) {
  const int pair = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (pair >= n_pairs) return;

  const float4* gp4 = reinterpret_cast<const float4*>(gu_rot + static_cast<size_t>(pair) * 1024);
  const float4* up4 = gp4 + 128;
  float g[16], u[16];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float4 gv = lb_ldca_f4(gp4 + 32 * j + lane);
    const float4 uv = lb_ldca_f4(up4 + 32 * j + lane);
    g[4 * j + 0] = gv.x; g[4 * j + 1] = gv.y; g[4 * j + 2] = gv.z; g[4 * j + 3] = gv.w;
    u[4 * j + 0] = uv.x; u[4 * j + 1] = uv.y; u[4 * j + 2] = uv.z; u[4 * j + 3] = uv.w;
  }

  auto apply_sg4 = [](float& x0, float& x1, float& x2, float& x3, uint32_t pk) {
    x0 = __uint_as_float(__float_as_uint(x0) ^ ((pk << 24) & 0x80000000u));
    x1 = __uint_as_float(__float_as_uint(x1) ^ ((pk << 16) & 0x80000000u));
    x2 = __uint_as_float(__float_as_uint(x2) ^ ((pk <<  8) & 0x80000000u));
    x3 = __uint_as_float(__float_as_uint(x3) ^ ( pk        & 0x80000000u));
  };

  if (sg_out_g) {
    lno_wfwht512(g);
    const uint32_t* sg4 = reinterpret_cast<const uint32_t*>(sg_out_g);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t pk = __ldg(sg4 + 32 * j + lane);
      g[4 * j + 0] = __fmul_rn(g[4 * j + 0], LNO_K512);
      g[4 * j + 1] = __fmul_rn(g[4 * j + 1], LNO_K512);
      g[4 * j + 2] = __fmul_rn(g[4 * j + 2], LNO_K512);
      g[4 * j + 3] = __fmul_rn(g[4 * j + 3], LNO_K512);
      apply_sg4(g[4 * j + 0], g[4 * j + 1], g[4 * j + 2], g[4 * j + 3], pk);
    }
  }
  if (sg_out_u) {
    lno_wfwht512(u);
    const uint32_t* su4 = reinterpret_cast<const uint32_t*>(sg_out_u);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t pk = __ldg(su4 + 32 * j + lane);
      u[4 * j + 0] = __fmul_rn(u[4 * j + 0], LNO_K512);
      u[4 * j + 1] = __fmul_rn(u[4 * j + 1], LNO_K512);
      u[4 * j + 2] = __fmul_rn(u[4 * j + 2], LNO_K512);
      u[4 * j + 3] = __fmul_rn(u[4 * j + 3], LNO_K512);
      apply_sg4(u[4 * j + 0], u[4 * j + 1], u[4 * j + 2], u[4 * j + 3], pk);
    }
  }

  float a[16];
  const uint32_t* si4 = reinterpret_cast<const uint32_t*>(sg_in_w2);
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t pk = __ldg(si4 + 32 * j + lane);
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int idx = 4 * j + q;
      const float sv = __fdiv_rn(g[idx], __fadd_rn(1.0f, expf(-g[idx])));
      a[idx] = __fmul_rn(sv, u[idx]);
    }
    apply_sg4(a[4 * j + 0], a[4 * j + 1], a[4 * j + 2], a[4 * j + 3], pk);
  }

  lno_wfwht512(a);
  unsigned mx = 0u;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    a[i] = lno_round_f16(__fmul_rn(a[i], LNO_K512));
    mx = max(mx, __float_as_uint(fabsf(a[i])));
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  }
  const float al = __fdiv_rn(__uint_as_float(mx), 127.0f);
  if (lane == 0) alpha_act[pair] = al;
  const float inv_al = (al > 0.0f) ? __fdiv_rn(1.0f, al) : 0.0f;

  uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(qx_act + static_cast<size_t>(pair) * 512);
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    auto qbyte = [&](float v) -> uint32_t {
      int q = __float2int_rn(__fmul_rn(v, inv_al));
      q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
      return static_cast<uint32_t>(q) & 0xFFu;
    };
    const uint32_t b0 = qbyte(a[4 * j + 0]);
    const uint32_t b1 = qbyte(a[4 * j + 1]);
    const uint32_t b2 = qbyte(a[4 * j + 2]);
    const uint32_t b3 = qbyte(a[4 * j + 3]);
    dst_u32[32 * j + lane] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  }
}

// 128-bit coalesced FP16 8-slot combine + bit-permuted inv-H512 + float4 store for T>=512 prefill
__global__ void __launch_bounds__(128, 8)
k_q4_moe_lnord_combine_rot_out_f16_hip(
    const __half* __restrict__ pair_out_h,  // [T, 8, 2048] FP16
    const int8_t* __restrict__ sg_out_w2,   // [2048] or nullptr
    float* __restrict__ out) {              // [T, 2048] FP32
  const int t    = static_cast<int>(blockIdx.x);
  const int g    = threadIdx.x >> 5;  // 0..3
  const int lane = threadIdx.x & 31;
  const __half* pbase = pair_out_h + static_cast<size_t>(t) * 8 * 2048 + g * 512;

  float z[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) z[i] = 0.0f;

  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint4* pk_ptr = reinterpret_cast<const uint4*>(pbase + static_cast<size_t>(k) * 2048);
    const uint4 u0 = lb_ldca_u4(pk_ptr + lane);
    const uint4 u1 = lb_ldca_u4(pk_ptr + 32 + lane);
    auto add_h8 = [&](uint4 u, int base) {
      __half2 h0, h1, h2, h3;
      memcpy(&h0, &u.x, 4); memcpy(&h1, &u.y, 4);
      memcpy(&h2, &u.z, 4); memcpy(&h3, &u.w, 4);
      const float2 f0 = __half22float2(h0);
      const float2 f1 = __half22float2(h1);
      const float2 f2 = __half22float2(h2);
      const float2 f3 = __half22float2(h3);
      z[base + 0] = __fadd_rn(z[base + 0], f0.x);
      z[base + 1] = __fadd_rn(z[base + 1], f0.y);
      z[base + 2] = __fadd_rn(z[base + 2], f1.x);
      z[base + 3] = __fadd_rn(z[base + 3], f1.y);
      z[base + 4] = __fadd_rn(z[base + 4], f2.x);
      z[base + 5] = __fadd_rn(z[base + 5], f2.y);
      z[base + 6] = __fadd_rn(z[base + 6], f3.x);
      z[base + 7] = __fadd_rn(z[base + 7], f3.y);
    };
    add_h8(u0, 0);
    add_h8(u1, 8);
  }

  if (sg_out_w2) {
    lno_wfwht512(z);
    const uint2* sp2 = reinterpret_cast<const uint2*>(sg_out_w2 + g * 512);
    const uint2 s0 = __ldg(sp2 + lane);
    const uint2 s1 = __ldg(sp2 + 32 + lane);
    auto apply_sg4 = [](float& x0, float& x1, float& x2, float& x3, uint32_t pk) {
      x0 = __uint_as_float(__float_as_uint(__fmul_rn(x0, LNO_K512)) ^ ((pk << 24) & 0x80000000u));
      x1 = __uint_as_float(__float_as_uint(__fmul_rn(x1, LNO_K512)) ^ ((pk << 16) & 0x80000000u));
      x2 = __uint_as_float(__float_as_uint(__fmul_rn(x2, LNO_K512)) ^ ((pk <<  8) & 0x80000000u));
      x3 = __uint_as_float(__float_as_uint(__fmul_rn(x3, LNO_K512)) ^ ( pk        & 0x80000000u));
    };
    apply_sg4(z[0],  z[1],  z[2],  z[3],  s0.x);
    apply_sg4(z[4],  z[5],  z[6],  z[7],  s0.y);
    apply_sg4(z[8],  z[9],  z[10], z[11], s1.x);
    apply_sg4(z[12], z[13], z[14], z[15], s1.y);
  }

  float4* dst4 = reinterpret_cast<float4*>(out + static_cast<size_t>(t) * 2048 + g * 512);
  dst4[lane * 2 + 0]      = make_float4(z[0],  z[1],  z[2],  z[3]);
  dst4[lane * 2 + 1]      = make_float4(z[4],  z[5],  z[6],  z[7]);
  dst4[64 + lane * 2 + 0] = make_float4(z[8],  z[9],  z[10], z[11]);
  dst4[64 + lane * 2 + 1] = make_float4(z[12], z[13], z[14], z[15]);
}
#endif

// ============================================================================
// Stage 2: Fused In-Warp (Optional Inv-H512) + SwiGLU + W2 Input H512 + INT8 Quant
//   1 warp = 1 routed pair (512 gate + 512 up -> 512 rotated INT8 act), 0 SMEM, 0 sync!
// ============================================================================
template <bool UsePDL>
__global__ void __launch_bounds__(128)
k_q4_moe_lnord_swiglu_rot(
    const float* gu_rot,                  // [n_pairs, 1024] (mutable!)
    const int8_t* __restrict__ sg_out_g,  // [512] or nullptr
    const int8_t* __restrict__ sg_out_u,  // [512] or nullptr
    const int8_t* __restrict__ sg_in_w2,  // [512]
    int8_t* __restrict__ qx_act,          // [n_pairs, 512]
    float* __restrict__ alpha_act,        // [n_pairs, 1]
    int n_pairs) {
  const int pair = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (pair >= n_pairs) return;

  if constexpr (UsePDL) lb_pdl_wait();

  const float* gp = gu_rot + static_cast<size_t>(pair) * 1024;
  const float* up = gp + 512;
  float g[16], u[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int c = lane + 32 * i;
    g[i] = lb_ldca_f32(gp + c);
    u[i] = lb_ldca_f32(up + c);
  }
  if (sg_out_g) {
    lno_wfwht512(g);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int c = lane + 32 * i;
      g[i] = __fmul_rn(__fmul_rn(g[i], LNO_K512), static_cast<float>(__ldg(sg_out_g + c)));
    }
  }
  if (sg_out_u) {
    lno_wfwht512(u);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int c = lane + 32 * i;
      u[i] = __fmul_rn(__fmul_rn(u[i], LNO_K512), static_cast<float>(__ldg(sg_out_u + c)));
    }
  }

  float a[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int c = lane + 32 * i;
    const float sv = __fdiv_rn(g[i], __fadd_rn(1.0f, expf(-g[i])));
    const float act = __fmul_rn(sv, u[i]);
    a[i] = __fmul_rn(act, static_cast<float>(__ldg(sg_in_w2 + c)));
  }
  lno_wa8_tail(a, qx_act + static_cast<size_t>(pair) * 512, alpha_act + pair);
  if constexpr (UsePDL) lb_pdl_trigger();
}

// High-parallelism 2-Warp/Slot (64 thr) SwiGLU + W2 rot_in for T <= 32 (e.g. 72 CTAs x 2 warps = 144 warps on 170 SMs!)
// Warp 0 runs lno_wfwht512(g) + SiLU(g) IN PARALLEL with Warp 1 running lno_wfwht512(u) -> 2x shorter critical path & ~44 regs!
template <bool UsePDL>
__global__ void __launch_bounds__(64, 12)
k_q4_moe_lnord_swiglu_rot_2w(
    const float* gu_rot,                  // [n_slots, 1024] (mutable!)
    const int8_t* __restrict__ sg_out_g,  // [512] or nullptr
    const int8_t* __restrict__ sg_out_u,  // [512] or nullptr
    const int8_t* __restrict__ sg_in_w2,  // [512]
    int8_t* __restrict__ qx_act,          // [n_slots, 512]
    float* __restrict__ alpha_act) {      // [n_slots, 1]
  __shared__ float s_u[512];
  const int pair = static_cast<int>(blockIdx.x);
  const int warp = threadIdx.x >> 5;  // 0 = gate, 1 = up
  const int lane = threadIdx.x & 31;

  // Preload float sign vectors STRICTLY BEFORE PDL wait via asm volatile ld.global.nc.s8!
  // Both LDG.CONSTANT and I2F hide behind ACQBULK -> post-wait path is a single FMUL (0 SHF/LOP3 overhead)!
  const int8_t* sg_out_p = (warp == 0) ? sg_out_g : sg_out_u;
  float sg_o[16], sg_in[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int c = lane + 32 * i;
    sg_o[i]  = sg_out_p ? static_cast<float>(lb_ldro_s8(sg_out_p + c)) : 1.0f;
    sg_in[i] = (warp == 0) ? static_cast<float>(lb_ldro_s8(sg_in_w2 + c)) : 0.0f;
  }
  if constexpr (UsePDL) lb_pdl_wait();

  const float* src = gu_rot + static_cast<size_t>(pair) * 1024 + (warp * 512);
  float v[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = lb_ldca_f32(src + lane + 32 * i);

  if (sg_out_p) {
    lno_wfwht512(v);
    #pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = __fmul_rn(__fmul_rn(v[i], LNO_K512), sg_o[i]);
  }
  if (warp == 1) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) s_u[lane + 32 * i] = v[i];
  } else {
    #pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = __fdiv_rn(v[i], __fadd_rn(1.0f, expf(-v[i])));
  }
  __syncthreads();

  if (warp == 0) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      v[i] = __fmul_rn(__fmul_rn(v[i], s_u[lane + 32 * i]), sg_in[i]);
    }
    if constexpr (UsePDL) lb_pdl_trigger();  // Wake W2 early to load s_lut + prefetch bi=0 cold DRAM weights!
    lno_wa8_tail(v, qx_act + static_cast<size_t>(pair) * 512, alpha_act + pair);
  }
}

// ============================================================================
// Stage 3b: Fused 8-Slot Combine + Shared Output Inv-H512 (ONCE per token!)
//   Exploits linearity: sum_k w_k (D_out H512 z_k) == D_out H512 (sum_k w_k z_k)!
//   Grid: (T), Block: 128 (4 warps = 4 blocks of 512 for H=2048!)
// ============================================================================
template <bool UsePDL>
__global__ void __launch_bounds__(128)
k_q4_moe_lnord_combine_rot_out(
    const float* pair_out,                 // [T, 8, 2048] (mutable!)
    const int8_t* __restrict__ sg_out_w2,  // [2048] or nullptr
    float* __restrict__ out) {             // [T, 2048]
  const int t    = static_cast<int>(blockIdx.x);
  const int g    = threadIdx.x >> 5;       // 0..3
  const int lane = threadIdx.x & 31;
  const float* pbase = pair_out + static_cast<size_t>(t) * 8 * 2048 + g * 512;

  if constexpr (UsePDL) lb_pdl_wait();

  float z[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int c = lane + 32 * i;
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) s = __fadd_rn(s, lb_ldca_f32(pbase + static_cast<size_t>(k) * 2048 + c));
    z[i] = s;
  }

  if (sg_out_w2) {
    lno_wfwht512(z);
    const int8_t* sp = sg_out_w2 + g * 512;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int c = lane + 32 * i;
      z[i] = __fmul_rn(__fmul_rn(z[i], LNO_K512), static_cast<float>(__ldg(sp + c)));
    }
  }

  float* dst = out + static_cast<size_t>(t) * 2048 + g * 512;
  #pragma unroll
  for (int i = 0; i < 16; ++i) dst[lane + 32 * i] = z[i];
  if constexpr (UsePDL) lb_pdl_trigger();
}

template <int KB, bool EvictFirst = true>
__device__ __forceinline__ void lno_tile_m1_body(
    const uint4* sp, const uint4* nx_init,
    const uint16_t* s_lut, const int8_t* qx_row, const float* al_row,
    int G, float& pacc0, float& pacc2, int g_beg = 0) {
  constexpr int NU  = KB / 2;
  constexpr int T_C = 12 - KB;
  constexpr unsigned TM = (1u << T_C) - 1u;

  const int lane = threadIdx.x & 31;
  const int gi   = lane >> 2;
  (void)gi;
  const int tig  = lane & 3;
  const int src  = (lane & ~3) | ((tig + 3) & 3);
  const int nblk = 2 * G;

  uint4 nx[NU];
  #pragma unroll
  for (int u = 0; u < NU; ++u) nx[u] = nx_init[u];

  pacc0 = 0.0f;
  pacc2 = 0.0f;
#if defined(YSKN_HIP_RDNA4)
  constexpr int TS  = 3 * KB - 12;
  constexpr unsigned PM = (1u << (2 * KB)) - 1u;
  int d0 = 0, d2 = 0;

  auto pair_a = [&](unsigned p, unsigned q) -> unsigned {
    const unsigned W = q | (p << T_C);
    return static_cast<unsigned>(s_lut[W & 0xFFFu]) |
           (static_cast<unsigned>(s_lut[(W >> KB) & 0xFFFu]) << 16);
  };

  #pragma unroll 1
  for (int bi = 0; bi < nblk; ++bi) {
    const int g   = g_beg + (bi >> 1);
    const int blk = bi & 1;
    unsigned w[4 * NU];
    #pragma unroll
    for (int u = 0; u < NU; ++u) {
      w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
      w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
    }
    if (bi + 1 < nblk) {
      const uint4* sp_nxt = sp + static_cast<size_t>(bi + 1) * (NU * 32);
      #pragma unroll
      for (int u = 0; u < NU; ++u) nx[u] = lno_ldcs_u4(sp_nxt + 32 * u);
    }

    const uint4* xp = reinterpret_cast<const uint4*>(
        qx_row + static_cast<size_t>(g) * 512 + blk * 256 + 64 * tig);
    uint4 xb = make_uint4(0u, 0u, 0u, 0u);

    const unsigned carry_e = (w[KB - 1] >> (32 - T_C)) | ((w[2 * KB - 1] >> (32 - T_C)) << T_C);
    const unsigned nbv = __shfl_sync(0xffffffffu, carry_e, src);
    unsigned q0 = tig ? (nbv & TM) : 0u;
    unsigned q1 = tig ? (nbv >> T_C) : 0u;

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      const unsigned f0  = lno_field<KB>(w, m);
      const unsigned f1  = lno_field<KB>(w + KB, m);
      const unsigned p10 = f0 & PM, p20 = f0 >> (2 * KB);
      const unsigned p11 = f1 & PM, p21 = f1 >> (2 * KB);
      const unsigned a0 = pair_a(p10, q0);
      const unsigned a2 = pair_a(p20, p10 >> TS);
      const unsigned a1 = pair_a(p11, q1);
      const unsigned a3 = pair_a(p21, p11 >> TS);
      q0 = p20 >> TS;
      q1 = p21 >> TS;

      if ((m & 1) == 0) xb = lb_ldca_u4(xp + (m >> 1));
      const unsigned bx = (m & 1) ? xb.z : xb.x;
      const unsigned by = (m & 1) ? xb.w : xb.y;
      d0 = yskn_hip::dp4a_ss(a0, bx, d0);
      d0 = yskn_hip::dp4a_ss(a2, by, d0);
      d2 = yskn_hip::dp4a_ss(a1, bx, d2);
      d2 = yskn_hip::dp4a_ss(a3, by, d2);
    }

    if (blk == 1) {
      d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
      d0 += __shfl_xor_sync(0xffffffffu, d0, 2);
      d2 += __shfl_xor_sync(0xffffffffu, d2, 1);
      d2 += __shfl_xor_sync(0xffffffffu, d2, 2);
      if (tig == 0) {
        const float a0 = lb_ldca_f32(al_row + g);
        pacc0 = __fadd_rn(pacc0, __fmul_rn(a0, static_cast<float>(d0)));
        pacc2 = __fadd_rn(pacc2, __fmul_rn(a0, static_cast<float>(d2)));
      }
      d0 = 0;
      d2 = 0;
    }
  }
#else
  int d[4] = {0, 0, 0, 0};

  #pragma unroll 1
  for (int bi = 0; bi < nblk; ++bi) {
    const int g   = g_beg + (bi >> 1);
    const int blk = bi & 1;
    unsigned w[4 * NU];
    #pragma unroll
    for (int u = 0; u < NU; ++u) {
      w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
      w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
    }
    if (bi + 1 < nblk) {
      const uint4* sp_nxt = sp + static_cast<size_t>(bi + 1) * (NU * 32);
      #pragma unroll
      for (int u = 0; u < NU; ++u) nx[u] = lno_ld_u4<EvictFirst>(sp_nxt + 32 * u);
    }

#if Q4_HAS_SM80
    const uint4* xp = (gi == 0) ? reinterpret_cast<const uint4*>(
        qx_row + static_cast<size_t>(g) * 512 + blk * 256 + 64 * tig) : nullptr;
#else
    const uint4* xp = reinterpret_cast<const uint4*>(
        qx_row + static_cast<size_t>(g) * 512 + blk * 256 + 64 * tig);
#endif
    uint4 xb = make_uint4(0u, 0u, 0u, 0u);

    const unsigned carry_e = (w[KB - 1] >> (32 - T_C)) | ((w[2 * KB - 1] >> (32 - T_C)) << T_C);
    const unsigned nbv = __shfl_sync(0xffffffffu, carry_e, src);
    const unsigned q0 = tig ? (nbv & TM) : 0u;
    const unsigned q1 = tig ? (nbv >> T_C) : 0u;

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      if ((m & 1) == 0) xb = xp ? lb_ldca_u4(xp + (m >> 1)) : make_uint4(0u, 0u, 0u, 0u);
      unsigned A[4];
      lno_decode_a4<KB>(w, q0, q1, m, s_lut, A);
#if Q4_HAS_SM80
      lno_mma_s8(d, A, (m & 1) ? make_uint2(xb.z, xb.w) : make_uint2(xb.x, xb.y));
#else
      const int bx = static_cast<int>((m & 1) ? xb.z : xb.x);
      const int by = static_cast<int>((m & 1) ? xb.w : xb.y);
      d[0] = q4_dp4a_s8(static_cast<int>(A[0]), bx, d[0]);
      d[0] = q4_dp4a_s8(static_cast<int>(A[2]), by, d[0]);
      d[2] = q4_dp4a_s8(static_cast<int>(A[1]), bx, d[2]);
      d[2] = q4_dp4a_s8(static_cast<int>(A[3]), by, d[2]);
#endif
    }

    if (blk == 1) {
#if !Q4_HAS_SM80
      d[0] += __shfl_xor_sync(0xffffffffu, d[0], 1);
      d[0] += __shfl_xor_sync(0xffffffffu, d[0], 2);
      d[2] += __shfl_xor_sync(0xffffffffu, d[2], 1);
      d[2] += __shfl_xor_sync(0xffffffffu, d[2], 2);
#endif
      if (tig == 0) {
        const float a0 = lb_ldca_f32(al_row + g);
        pacc0 = __fadd_rn(pacc0, __fmul_rn(a0, static_cast<float>(d[0])));
        pacc2 = __fadd_rn(pacc2, __fmul_rn(a0, static_cast<float>(d[2])));
      }
      d[0] = d[1] = d[2] = d[3] = 0;
    }
  }
#endif
}

// ---- Single-Wave Split-K=2 M=1 Fused-9 W13 (128 routed CTAs + 16 shared CTAs = 144 CTAs <= 170 SMs!) ----
//   Block = 256 thr (8 warps = 4 tiles x 2 K-splits): 2x LUT load, 2x warps/SM, 2x shorter serial K loop!
template <int K_MOE, int K_SH, bool UsePDL>
__global__ void __launch_bounds__(256, 3)
k_q4_moe_lnord_w13_m1_1w(
    const uint4* __restrict__ w13_lno, const uint4* const* __restrict__ w13_eptr,
    const uint16_t* __restrict__ w13_lut8, int lut_stride,
    const float* __restrict__ w13_tau,
    const uint4* __restrict__ sh_lno, const uint16_t* __restrict__ sh_lut8,
    const float* __restrict__ sh_tau,
    const uint32_t* eid, const int8_t* qx, const float* alpha,
    float* __restrict__ out_gu) {
  __shared__ __align__(16) uint16_t s_lut[4096];
  __shared__ float s_part[4][16];
  const int bid    = static_cast<int>(blockIdx.x);
  const int tid    = threadIdx.x;
  const int warp   = tid >> 5;
  const int warp_t = warp >> 1;  // 0..3 tile within CTA
  const int ks     = warp & 1;   // 0..1 K-split (g=0..1 vs g=2..3)
  const int lane   = tid & 31;
  const int gi     = lane >> 2;
  const int tig    = lane & 3;
  const int g_beg  = ks * 2;

  if constexpr (K_SH > 0) {
    if (bid >= 128) {
      constexpr int NU_S = K_SH / 2;
      const int tile = (bid - 128) * 4 + warp_t;
      for (int i = tid; i < 512; i += 256) {
        reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(sh_lut8) + i);
      }
      const uint4* sp = sh_lno + (static_cast<size_t>(tile) * 4 + g_beg) * 2 * NU_S * 32 + lane;
      uint4 nx[NU_S];
      #pragma unroll
      for (int u = 0; u < NU_S; ++u) nx[u] = lno_ld_u4<false>(sp + 32 * u);
      __syncthreads();
      if constexpr (UsePDL) lb_pdl_wait();
      if constexpr (UsePDL) lb_pdl_trigger();  // Wake swiglu_rot_m1 early onto one of 26 free SMs!

      float pacc0, pacc2;
      lno_tile_m1_body<K_SH, false>(sp, nx, s_lut, qx, alpha, 2, pacc0, pacc2, g_beg);
      if (ks == 1 && tig == 0) {
        s_part[warp_t][gi]     = pacc0;
        s_part[warp_t][gi + 8] = pacc2;
      }
      __syncthreads();
      if (ks == 0 && tig == 0) {
        const int n0 = tile * 16 + gi;
        const int n1 = n0 + 8;
        float* dst = out_gu + 8ull * 1024;
        dst[n0] = __fmul_rn(__fadd_rn(pacc0, s_part[warp_t][gi]),     __ldg(sh_tau + n0));
        dst[n1] = __fmul_rn(__fadd_rn(pacc2, s_part[warp_t][gi + 8]), __ldg(sh_tau + n1));
      }
      return;
    }
  }

  constexpr int NU = K_MOE / 2;
  const int slot = bid >> 4;
  const int tile = (bid & 15) * 4 + warp_t;
  if (lut_stride == 0) {
    for (int i = tid; i < 512; i += 256) {
      reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(w13_lut8) + i);
    }
    __syncthreads();
  }
  if constexpr (UsePDL) lb_pdl_wait();

  const uint32_t e = lb_ldca_u32(eid + slot);
  if (lut_stride != 0) {
    const uint16_t* lut_src = w13_lut8 + static_cast<size_t>(e) * lut_stride;
    for (int i = tid; i < 512; i += 256) {
      reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut_src) + i);
    }
    __syncthreads();
  }
  const size_t e_stride = 64ull * 4 * 2 * NU * 32;
  const uint4* e_base = (w13_eptr != nullptr) ? w13_eptr[e] : (w13_lno + static_cast<size_t>(e) * e_stride);
  const uint4* sp = e_base + (static_cast<size_t>(tile) * 4 + g_beg) * 2 * NU * 32 + lane;
  uint4 nx[NU];
  #pragma unroll
  for (int u = 0; u < NU; ++u) nx[u] = lno_ld_u4<true>(sp + 32 * u);
  if constexpr (UsePDL) lb_pdl_trigger();  // Wake swiglu_rot_m1 early onto one of 26 free SMs!

  float pacc0, pacc2;
  lno_tile_m1_body<K_MOE, true>(sp, nx, s_lut, qx, alpha, 2, pacc0, pacc2, g_beg);
  if (ks == 1 && tig == 0) {
    s_part[warp_t][gi]     = pacc0;
    s_part[warp_t][gi + 8] = pacc2;
  }
  __syncthreads();
  if (ks == 0 && tig == 0) {
    const int n0 = tile * 16 + gi;
    const int n1 = n0 + 8;
    const float* tau_e = w13_tau + static_cast<size_t>(e) * 1024;
    float* dst = out_gu + static_cast<size_t>(slot) * 1024;
    dst[n0] = __fmul_rn(__fadd_rn(pacc0, s_part[warp_t][gi]),     __ldg(tau_e + n0));
    dst[n1] = __fmul_rn(__fadd_rn(pacc2, s_part[warp_t][gi + 8]), __ldg(tau_e + n1));
  }
}

// ---- Single-CTA M=1 SwiGLU + W2 rot_in for ALL 8 or 9 slots (1 CTA x 256/288 thr, 3-reg sign masks!) ----
template <int N_SLOTS, bool UsePDL>
__global__ void __launch_bounds__(N_SLOTS * 32, 2)
k_q4_moe_lnord_swiglu_rot_m1(
    const float* gu_rot,
    const int8_t* __restrict__ sg_out_g, const int8_t* __restrict__ sg_out_u,
    const int8_t* __restrict__ sg_in_w2,
    int8_t* __restrict__ qx_act, float* __restrict__ alpha_act) {
  const int slot = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const uint32_t sg_g_mask  = lb_load_sign16_mask(sg_out_g, lane);
  const uint32_t sg_u_mask  = lb_load_sign16_mask(sg_out_u, lane);
  const uint32_t sg_in_mask = lb_load_sign16_mask(sg_in_w2, lane);
  if constexpr (UsePDL) lb_pdl_wait();

  const float* gp = gu_rot + static_cast<size_t>(slot) * 1024;
  const float* up = gp + 512;
  float g[16], u[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int c = lane + 32 * i;
    g[i] = lb_ldca_f32(gp + c);
    u[i] = lb_ldca_f32(up + c);
  }
  if (sg_out_g) {
    lno_wfwht512(g);
    #pragma unroll
    for (int i = 0; i < 16; ++i) g[i] = lb_apply_sign_bit(__fmul_rn(g[i], LNO_K512), sg_g_mask, i);
  }
  if (sg_out_u) {
    lno_wfwht512(u);
    #pragma unroll
    for (int i = 0; i < 16; ++i) u[i] = lb_apply_sign_bit(__fmul_rn(u[i], LNO_K512), sg_u_mask, i);
  }
  float a[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float sv = __fdiv_rn(g[i], __fadd_rn(1.0f, expf(-g[i])));
    a[i] = lb_apply_sign_bit(__fmul_rn(sv, u[i]), sg_in_mask, i);
  }
  if constexpr (UsePDL) lb_pdl_trigger();  // Wake W2 early to load s_lut + prefetch cold DRAM weights during FWHT!
  lno_wa8_tail(a, qx_act + static_cast<size_t>(slot) * 512, alpha_act + slot);
}

// ---- Single-Wave M=1 Fused-9 W2 (128 routed CTAs + 16 shared CTAs = 144 CTAs <= 170 SMs!) ----
//   Block = 256 thr (8 warps = 128 rows/CTA -> 16 CTAs/expert). Preloads LUT + eid + W2 BEFORE PDL wait!
template <int K_MOE, int K_SH, bool UsePDL>
__global__ void __launch_bounds__(256, 3)
k_q4_moe_lnord_w2_m1_1w(
    const uint4* __restrict__ w2_lno, const uint4* const* __restrict__ w2_eptr,
    const uint16_t* __restrict__ w2_lut8, int lut_stride,
    const float* __restrict__ w2_tau,
    const uint4* __restrict__ sh_lno, const uint16_t* __restrict__ sh_lut8,
    const float* __restrict__ sh_tau, const float* sh_g,
    const uint32_t* eid, const float* ew,
    const int8_t* qx_act, const float* alpha_act,
    float* __restrict__ out_pair) {
  __shared__ __align__(16) uint16_t s_lut[4096];
  const int bid  = static_cast<int>(blockIdx.x);
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gi   = lane >> 2;
  const int tig  = lane & 3;

  if constexpr (K_SH > 0) {
    if (bid >= 128) {
      constexpr int NU_S = K_SH / 2;
      const int tile = (bid - 128) * 8 + warp;
      for (int i = tid; i < 512; i += 256) {
        reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(sh_lut8) + i);
      }
      const float w_slot = UsePDL ? lb_ldcg_f32(sh_g) : lb_ldca_f32(sh_g);
      const uint4* sp = sh_lno + static_cast<size_t>(tile) * 2 * NU_S * 32 + lane;
      uint4 nx[NU_S];
      #pragma unroll
      for (int u = 0; u < NU_S; ++u) nx[u] = lno_ld_u4<false>(sp + 32 * u);
      __syncthreads();
      if constexpr (UsePDL) lb_pdl_wait();
      if constexpr (UsePDL) lb_pdl_trigger();  // Wake combine_hc_norm early onto free SM to preload 64KB H+next_w1p!

      float pacc0, pacc2;
      lno_tile_m1_body<K_SH, false>(sp, nx, s_lut, qx_act + 8ull * 512, alpha_act + 8, 1, pacc0, pacc2);
      if (tig == 0) {
        const int n0 = tile * 16 + gi;
        const int n1 = n0 + 8;
        float* dst = out_pair + 8ull * 2048;
        dst[n0] = __fmul_rn(pacc0, __fmul_rn(__ldg(sh_tau + n0), w_slot));
        dst[n1] = __fmul_rn(pacc2, __fmul_rn(__ldg(sh_tau + n1), w_slot));
      }
      return;
    }
  }

  constexpr int NU = K_MOE / 2;
  const int slot = bid >> 4;
  const int tile = (bid & 15) * 8 + warp;
  // eid & ew were written 2 kernels ago (by route_256) -> L2-coherent ldcg prefetch BEFORE PDL wait!
  const uint32_t e   = UsePDL ? lb_ldcg_u32(eid + slot) : lb_ldca_u32(eid + slot);
  const float w_slot = UsePDL ? lb_ldcg_f32(ew + slot)  : lb_ldca_f32(ew + slot);
  const uint16_t* lut_src = (lut_stride == 0) ? w2_lut8 : (w2_lut8 + static_cast<size_t>(e) * lut_stride);
  for (int i = tid; i < 512; i += 256) {
    reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut_src) + i);
  }
  const size_t e_stride = 128ull * 2 * NU * 32;
  const uint4* e_base = (w2_eptr != nullptr) ? w2_eptr[e] : (w2_lno + static_cast<size_t>(e) * e_stride);
  const uint4* sp = e_base + static_cast<size_t>(tile) * 2 * NU * 32 + lane;
  uint4 nx[NU];
  #pragma unroll
  for (int u = 0; u < NU; ++u) nx[u] = lno_ld_u4<true>(sp + 32 * u);
  __syncthreads();
  if constexpr (UsePDL) lb_pdl_wait();
  if constexpr (UsePDL) lb_pdl_trigger();  // Wake combine_hc_norm early onto free SM to preload 64KB H+next_w1p!

  float pacc0, pacc2;
  lno_tile_m1_body<K_MOE, true>(sp, nx, s_lut, qx_act + static_cast<size_t>(slot) * 512, alpha_act + slot, 1, pacc0, pacc2);
  if (tig == 0) {
    const int n0 = tile * 16 + gi;
    const int n1 = n0 + 8;
    const float* tau_e = w2_tau + static_cast<size_t>(e) * 2048;
    float* dst = out_pair + static_cast<size_t>(slot) * 2048;
    dst[n0] = __fmul_rn(pacc0, __fmul_rn(__ldg(tau_e + n0), w_slot));
    dst[n1] = __fmul_rn(pacc2, __fmul_rn(__ldg(tau_e + n1), w_slot));
  }
}

#if defined(YSKN_HIP_RDNA4)
// 0-ULP bit-exact RDNA 4 M=1 LNORD K=8 W13 (64 CTAs, 0 split-K, 128-bit NT prologue, funnel-shift decode)
// + Fused Q8_32 Shared Expert sh_gu + shared_swiglu_q8 (16 CTAs, 139 KiB/CTA vs 131 KiB/CTA balanced!).
__global__ void __launch_bounds__(256, 3)
k_q4_moe_lnord_w13_shq8_m1_hip(
    const uint4* __restrict__ w13_lno, const uint16_t* __restrict__ w13_lut8, int lut_stride,
    const float* __restrict__ w13_tau,
    const uint32_t* eid, const int8_t* qx, const float* alpha,
    float* __restrict__ out_gu,
    const int8_t* __restrict__ sh_gu_wq, const __half* __restrict__ sh_gu_ws,
    const int32_t* __restrict__ sh_in_qx, const float* __restrict__ sh_in_xsc,
    int32_t* __restrict__ sh_act_qx, float* __restrict__ sh_act_xsc,
    bool sh_gu_contiguous,
    const int8_t* __restrict__ sg_out_g, const int8_t* __restrict__ sg_out_u,
    const int8_t* __restrict__ sg_in_w2, int8_t* __restrict__ qx_act,
    float* __restrict__ alpha_act, uint32_t* __restrict__ d_slot_arr) {
  union alignas(16) Smem {
    uint16_t lut[4096];
    float sh_act[32];
    float swiglu_u[512];
  };
  __shared__ Smem sm;
  __shared__ int s_is_last;

  const int bid  = static_cast<int>(blockIdx.x);
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Branch A: bid 64..79 -> Fused Q8_32 sh_gu [1024, 2048] + SwiGLU + per-32 Q8 quant (16 CTAs = 16 Q8 blocks!)
  if (bid >= 64) {
    const int blk    = bid - 64;
    const int b_lane = lane >> 1;  // 0..15
    const int h      = lane & 1;   // 0..1

    const int4* X_i4 = reinterpret_cast<const int4*>(sh_in_qx);
    const int4 x0 = X_i4[(0  + b_lane) * 2 + h];
    const int4 x1 = X_i4[(16 + b_lane) * 2 + h];
    const int4 x2 = X_i4[(32 + b_lane) * 2 + h];
    const int4 x3 = X_i4[(48 + b_lane) * 2 + h];
    const float xs0 = sh_in_xsc[0  + b_lane];
    const float xs1 = sh_in_xsc[16 + b_lane];
    const float xs2 = sh_in_xsc[32 + b_lane];
    const float xs3 = sh_in_xsc[48 + b_lane];

    const int4* W_i4 = reinterpret_cast<const int4*>(sh_gu_wq);
    auto eval_row = [&](int r) -> float {
      const int4*   wp = W_i4 + static_cast<size_t>(r) * 128;
      const __half* sp = sh_gu_ws + static_cast<size_t>(r) * 64;
      const int4 w0 = lno_nt_i4_hip(wp + (0  + b_lane) * 2 + h);
      const int4 w1 = lno_nt_i4_hip(wp + (16 + b_lane) * 2 + h);
      const int4 w2 = lno_nt_i4_hip(wp + (32 + b_lane) * 2 + h);
      const int4 w3 = lno_nt_i4_hip(wp + (48 + b_lane) * 2 + h);
      const float s0 = __half2float(__ldg(sp + 0  + b_lane));
      const float s1 = __half2float(__ldg(sp + 16 + b_lane));
      const float s2 = __half2float(__ldg(sp + 32 + b_lane));
      const float s3 = __half2float(__ldg(sp + 48 + b_lane));
      float acc = static_cast<float>(lno_dp4_u4_hip(w0, x0)) * (s0 * xs0);
      acc = fmaf(static_cast<float>(lno_dp4_u4_hip(w1, x1)), s1 * xs1, acc);
      acc = fmaf(static_cast<float>(lno_dp4_u4_hip(w2, x2)), s2 * xs2, acc);
      acc = fmaf(static_cast<float>(lno_dp4_u4_hip(w3, x3)), s3 * xs3, acc);
      acc += __shfl_xor_sync(0xffffffffu, acc, 16);
      acc += __shfl_xor_sync(0xffffffffu, acc, 8);
      acc += __shfl_xor_sync(0xffffffffu, acc, 4);
      acc += __shfl_xor_sync(0xffffffffu, acc, 2);
      return acc;
    };

    #pragma unroll 1
    for (int p = 0; p < 4; ++p) {
      const int j  = blk * 32 + warp * 4 + p;
      const int rg = sh_gu_contiguous ? j : (2 * j);
      const int ru = sh_gu_contiguous ? (512 + j) : (2 * j + 1);
      const float gv = eval_row(rg);
      const float uv = eval_row(ru);
      if (lane == 0) sm.sh_act[warp * 4 + p] = (gv / (1.0f + expf(-gv))) * uv;
    }
    __syncthreads();

    if (warp == 0) {
      const float v   = sm.sh_act[lane];
      const float am  = q4_warp_max(fabsf(v));
      const float sc  = am * (1.0f / 127.0f);
      const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      const int qi    = max(-127, min(127, __float2int_rn(v * inv)));
      const uint32_t q0 = static_cast<uint32_t>(qi) & 0xFFu;
      const uint32_t q1 = __shfl_down_sync(0xffffffffu, q0, 1);
      const uint32_t q2 = __shfl_down_sync(0xffffffffu, q0, 2);
      const uint32_t q3 = __shfl_down_sync(0xffffffffu, q0, 3);
      if ((lane & 3) == 0) {
        sh_act_qx[blk * 8 + (lane >> 2)] =
            static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
      }
      if (lane == 0) sh_act_xsc[blk] = sc;
    }
    return;
  }

  // Branch B: bid 0..63 -> Routed MoE W13 K=8 (8 CTAs/expert, 1 full tile/warp, 0 split-K barrier!)
  const int gi   = lane >> 2;
  const int tig  = lane & 3;
  const int src  = (lane & ~3) | ((tig + 3) & 3);
  const int slot = bid >> 3;
  const int tile = (bid & 7) * 8 + warp;
  const uint32_t e = lb_ldca_u32(eid + slot);

  constexpr size_t e_stride = 64ull * 4 * 2 * 4 * 32;
  const uint4* sp = w13_lno + static_cast<size_t>(e) * e_stride +
                    static_cast<size_t>(tile) * 4 * 2 * 4 * 32 + lane;

  // Issue bi=0 128-bit NT weight prefetch BEFORE s_lut copy + __syncthreads()!
  uint4 nx[4];
  #pragma unroll
  for (int u = 0; u < 4; ++u) nx[u] = lno_ldcs_u4(sp + 32 * u);

  const uint16_t* lut_src = (lut_stride == 0) ? w13_lut8 : (w13_lut8 + static_cast<size_t>(e) * lut_stride);
  for (int i = tid; i < 512; i += 256) {
    reinterpret_cast<uint4*>(sm.lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut_src) + i);
  }
  __syncthreads();

  float p0_lo = 0.0f, p2_lo = 0.0f, p0_hi = 0.0f, p2_hi = 0.0f;
  int d0 = 0, d2 = 0;

  #pragma unroll 1
  for (int bi = 0; bi < 8; ++bi) {
    const int g   = bi >> 1;
    const int blk = bi & 1;
    unsigned w[16];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
      w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
    }
    if (bi < 7) {
      const uint4* sp_nxt = sp + static_cast<size_t>(bi + 1) * 128;
      #pragma unroll
      for (int u = 0; u < 4; ++u) nx[u] = lno_ldcs_u4(sp_nxt + 32 * u);
    }

    const uint4* xp = reinterpret_cast<const uint4*>(qx + static_cast<size_t>(g) * 512 + blk * 256 + 64 * tig);
    uint4 xb = make_uint4(0u, 0u, 0u, 0u);

    const unsigned carry_e = (w[7] >> 28) | ((w[15] >> 28) << 4);
    const unsigned nbv = __shfl_sync(0xffffffffu, carry_e, src);
    const unsigned q0 = tig ? (nbv & 0xFu) : 0u;
    const unsigned q1 = tig ? (nbv >> 4)   : 0u;

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      if ((m & 1) == 0) xb = lb_ldca_u4(xp + (m >> 1));
      unsigned a0, a2, a1, a3;
      lno_decode_pair_step<8>(w,     q0, m, sm.lut, a0, a2);
      lno_decode_pair_step<8>(w + 8, q1, m, sm.lut, a1, a3);
      const unsigned bx = (m & 1) ? xb.z : xb.x;
      const unsigned by = (m & 1) ? xb.w : xb.y;
      d0 = yskn_hip::dp4a_ss(a0, bx, d0);
      d0 = yskn_hip::dp4a_ss(a2, by, d0);
      d2 = yskn_hip::dp4a_ss(a1, bx, d2);
      d2 = yskn_hip::dp4a_ss(a3, by, d2);
    }

    if (blk == 1) {
      d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
      d0 += __shfl_xor_sync(0xffffffffu, d0, 2);
      d2 += __shfl_xor_sync(0xffffffffu, d2, 1);
      d2 += __shfl_xor_sync(0xffffffffu, d2, 2);
      if (tig == 0) {
        const float a0 = lb_ldca_f32(alpha + g);
        const float t0 = __fmul_rn(a0, static_cast<float>(d0));
        const float t2 = __fmul_rn(a0, static_cast<float>(d2));
        if (g < 2) {
          p0_lo = __fadd_rn(p0_lo, t0);
          p2_lo = __fadd_rn(p2_lo, t2);
        } else {
          p0_hi = __fadd_rn(p0_hi, t0);
          p2_hi = __fadd_rn(p2_hi, t2);
        }
      }
      d0 = 0;
      d2 = 0;
    }
  }

  if (tig == 0) {
    const int n0 = tile * 16 + gi;
    const int n1 = n0 + 8;
    const float* tau_e = w13_tau + static_cast<size_t>(e) * 1024;
    float* dst = out_gu + static_cast<size_t>(slot) * 1024;
    const float v0 = __fmul_rn(__fadd_rn(p0_lo, p0_hi), __ldg(tau_e + n0));
    const float v1 = __fmul_rn(__fadd_rn(p2_lo, p2_hi), __ldg(tau_e + n1));
    if (d_slot_arr != nullptr) {
      __hip_atomic_store(dst + n0, v0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      __hip_atomic_store(dst + n1, v1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    } else {
      dst[n0] = v0;
      dst[n1] = v1;
    }
  }
  if (d_slot_arr == nullptr) return;
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const uint32_t prev = __hip_atomic_fetch_add(
        reinterpret_cast<unsigned*>(d_slot_arr + slot), 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    if (prev == 7u) {
      __hip_atomic_store(reinterpret_cast<unsigned*>(d_slot_arr + slot), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      s_is_last = 1;
    } else {
      s_is_last = 0;
    }
  }
  __syncthreads();
  if (!s_is_last) return;

  // Per-slot zero-spin last-CTA 2-warp SwiGLU + W2 rot_in_a8 (0-ULP exact to k_q4_moe_lnord_swiglu_rot_2w!)
  float v[16];
  if (warp < 2) {
    const int8_t* sg_out_p = (warp == 0) ? sg_out_g : sg_out_u;
    const float* src = out_gu + static_cast<size_t>(slot) * 1024 + (warp * 512);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      v[i] = __hip_atomic_load(src + lane + 32 * i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    if (sg_out_p) {
      lno_wfwht512(v);
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float sgo = static_cast<float>(lb_ldro_s8(sg_out_p + lane + 32 * i));
        v[i] = __fmul_rn(__fmul_rn(v[i], LNO_K512), sgo);
      }
    }
    if (warp == 1) {
      #pragma unroll
      for (int i = 0; i < 16; ++i) sm.swiglu_u[lane + 32 * i] = v[i];
    } else {
      #pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = __fdiv_rn(v[i], __fadd_rn(1.0f, expf(-v[i])));
    }
  }
  __syncthreads();
  if (warp == 0) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float sgi = static_cast<float>(lb_ldro_s8(sg_in_w2 + lane + 32 * i));
      v[i] = __fmul_rn(__fmul_rn(v[i], sm.swiglu_u[lane + 32 * i]), sgi);
    }
    lno_wa8_tail(v, qx_act + static_cast<size_t>(slot) * 512, alpha_act + slot);
  }
}

// 0-ULP bit-exact RDNA 4 M=1 LNORD K=8 W2 (64 CTAs, 2 tiles/warp cross-tile prefetch, 128-bit NT prologue)
// + Fused Q8_32 Shared Expert sh_down [2048, 512] (16 CTAs, 69.6 KiB/CTA vs 65.5 KiB/CTA balanced!).
__global__ void __launch_bounds__(256, 3)
k_q4_moe_lnord_w2_shq8_m1_hip(
    const uint4* __restrict__ w2_lno, const uint16_t* __restrict__ w2_lut8, int lut_stride,
    const float* __restrict__ w2_tau,
    const uint32_t* eid, const float* ew,
    const int8_t* qx_act, const float* alpha_act,
    float* __restrict__ out_pair,
    const int8_t* __restrict__ sh_down_wq, const __half* __restrict__ sh_down_ws,
    const int32_t* __restrict__ sh_act_qx, const float* __restrict__ sh_act_xsc,
    float* __restrict__ sh_out_dst) {
  __shared__ __align__(16) uint16_t s_lut[4096];

  const int bid  = static_cast<int>(blockIdx.x);
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Branch A: bid 64..79 -> Fused Q8_32 sh_down [2048, 512] (16 CTAs x 8 warps x 16 rows = 2048 rows!)
  if (bid >= 64) {
    const int blk_r  = bid - 64;
    const int b_lane = lane >> 1;  // 0..15
    const int h      = lane & 1;   // 0..1
    const int r_base = blk_r * 128 + warp * 16;

    const int4  x0  = reinterpret_cast<const int4*>(sh_act_qx)[b_lane * 2 + h];
    const float xs0 = sh_act_xsc[b_lane];
    const int4* W_i4 = reinterpret_cast<const int4*>(sh_down_wq);

    #pragma unroll 1
    for (int rr = 0; rr < 16; rr += 4) {
      const int r0 = r_base + rr;
      const int4*   wp0 = W_i4 + static_cast<size_t>(r0) * 32;
      const __half* sp0 = sh_down_ws + static_cast<size_t>(r0) * 16;
      const int4 w0 = lno_nt_i4_hip(wp0 + 0 * 32 + b_lane * 2 + h);
      const int4 w1 = lno_nt_i4_hip(wp0 + 1 * 32 + b_lane * 2 + h);
      const int4 w2 = lno_nt_i4_hip(wp0 + 2 * 32 + b_lane * 2 + h);
      const int4 w3 = lno_nt_i4_hip(wp0 + 3 * 32 + b_lane * 2 + h);
      float a0 = static_cast<float>(lno_dp4_u4_hip(w0, x0)) * (__half2float(__ldg(sp0 + 0 * 16 + b_lane)) * xs0);
      float a1 = static_cast<float>(lno_dp4_u4_hip(w1, x0)) * (__half2float(__ldg(sp0 + 1 * 16 + b_lane)) * xs0);
      float a2 = static_cast<float>(lno_dp4_u4_hip(w2, x0)) * (__half2float(__ldg(sp0 + 2 * 16 + b_lane)) * xs0);
      float a3 = static_cast<float>(lno_dp4_u4_hip(w3, x0)) * (__half2float(__ldg(sp0 + 3 * 16 + b_lane)) * xs0);
      #pragma unroll
      for (int o = 16; o >= 2; o >>= 1) {
        a0 += __shfl_xor_sync(0xffffffffu, a0, o);
        a1 += __shfl_xor_sync(0xffffffffu, a1, o);
        a2 += __shfl_xor_sync(0xffffffffu, a2, o);
        a3 += __shfl_xor_sync(0xffffffffu, a3, o);
      }
      if (lane == 0) {
        sh_out_dst[r0 + 0] = a0;
        sh_out_dst[r0 + 1] = a1;
        sh_out_dst[r0 + 2] = a2;
        sh_out_dst[r0 + 3] = a3;
      }
    }
    return;
  }

  // Branch B: bid 0..63 -> Routed MoE W2 K=8 (8 CTAs/expert, 2 consecutive tiles/warp = 4 contiguous blocks!)
  const int gi    = lane >> 2;
  const int tig   = lane & 3;
  const int src   = (lane & ~3) | ((tig + 3) & 3);
  const int slot  = bid >> 3;
  const int tile0 = (bid & 7) * 16 + warp * 2;
  const uint32_t e   = lb_ldca_u32(eid + slot);
  const float w_slot = lb_ldca_f32(ew + slot);

  constexpr size_t e_stride = 128ull * 2 * 4 * 32;
  const uint4* sp = w2_lno + static_cast<size_t>(e) * e_stride +
                    static_cast<size_t>(tile0) * 2 * 4 * 32 + lane;

  // Issue bi=0 128-bit NT weight prefetch BEFORE s_lut copy + __syncthreads()!
  uint4 nx[4];
  #pragma unroll
  for (int u = 0; u < 4; ++u) nx[u] = lno_ldcs_u4(sp + 32 * u);

  const uint16_t* lut_src = (lut_stride == 0) ? w2_lut8 : (w2_lut8 + static_cast<size_t>(e) * lut_stride);
  for (int i = tid; i < 512; i += 256) {
    reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut_src) + i);
  }
  __syncthreads();

  const int8_t* qx_slot = qx_act + static_cast<size_t>(slot) * 512;
  const float   al_slot = lb_ldca_f32(alpha_act + slot);
  const float*  tau_e   = w2_tau + static_cast<size_t>(e) * 2048;
  float*        dst     = out_pair + static_cast<size_t>(slot) * 2048;

  int d0 = 0, d2 = 0;
  #pragma unroll 1
  for (int bi = 0; bi < 4; ++bi) {
    const int ti  = bi >> 1;
    const int blk = bi & 1;
    unsigned w[16];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
      w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
    }
    if (bi < 3) {
      const uint4* sp_nxt = sp + static_cast<size_t>(bi + 1) * 128;
      #pragma unroll
      for (int u = 0; u < 4; ++u) nx[u] = lno_ldcs_u4(sp_nxt + 32 * u);
    }

    const uint4* xp = reinterpret_cast<const uint4*>(qx_slot + blk * 256 + 64 * tig);
    uint4 xb = make_uint4(0u, 0u, 0u, 0u);

    const unsigned carry_e = (w[7] >> 28) | ((w[15] >> 28) << 4);
    const unsigned nbv = __shfl_sync(0xffffffffu, carry_e, src);
    const unsigned q0 = tig ? (nbv & 0xFu) : 0u;
    const unsigned q1 = tig ? (nbv >> 4)   : 0u;

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      if ((m & 1) == 0) xb = lb_ldca_u4(xp + (m >> 1));
      unsigned a0, a2, a1, a3;
      lno_decode_pair_step<8>(w,     q0, m, s_lut, a0, a2);
      lno_decode_pair_step<8>(w + 8, q1, m, s_lut, a1, a3);
      const unsigned bx = (m & 1) ? xb.z : xb.x;
      const unsigned by = (m & 1) ? xb.w : xb.y;
      d0 = yskn_hip::dp4a_ss(a0, bx, d0);
      d0 = yskn_hip::dp4a_ss(a2, by, d0);
      d2 = yskn_hip::dp4a_ss(a1, bx, d2);
      d2 = yskn_hip::dp4a_ss(a3, by, d2);
    }

    if (blk == 1) {
      d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
      d0 += __shfl_xor_sync(0xffffffffu, d0, 2);
      d2 += __shfl_xor_sync(0xffffffffu, d2, 1);
      d2 += __shfl_xor_sync(0xffffffffu, d2, 2);
      if (tig == 0) {
        const float p0 = __fadd_rn(0.0f, __fmul_rn(al_slot, static_cast<float>(d0)));
        const float p2 = __fadd_rn(0.0f, __fmul_rn(al_slot, static_cast<float>(d2)));
        const int n0 = (tile0 + ti) * 16 + gi;
        const int n1 = n0 + 8;
        dst[n0] = __fmul_rn(p0, __fmul_rn(__ldg(tau_e + n0), w_slot));
        dst[n1] = __fmul_rn(p2, __fmul_rn(__ldg(tau_e + n1), w_slot));
      }
      d0 = 0;
      d2 = 0;
    }
  }
}
#endif

// ---- Cooperative 16-Warp float4 1-CTA/Token Combine + 1x FWHT + Parallel 4-Stream HC + Next RMSNorm! ----
//   - ALL 16 warps preload H & next_w1p in float4 (4x fewer LDG instructions) BEFORE q4_pdl_wait()!
//   - ALL 16 warps cooperatively load pair_out in float4 (2-3 slots/warp -> 4x parallelism, 12x fewer LDGs!)
//   - ONLY s==0 runs lno_wfwht512 ONCE (4x less FWHT!) & adds optional sh_g*sh_out_unrot!
//   - ALL 16 warps run float4 H update + RMSNorm + 8-lane sub-warp zero-pack-shfl Q8_32 quant IN PARALLEL!
template <int N_SLOTS, bool NeedQ8, bool UsePDL>
__global__ void __launch_bounds__(512, 1)
k_q4_moe_lnord_combine_hc_norm(
    const float* pair_out,                 // [T, N_SLOTS, 2048] (mutable!)
    const int8_t* __restrict__ sg_out_w2,  // [2048] or nullptr
    const float* sh_out_unrot,             // [T, 2048] optional unrotated shared expert output (mutable!)
    const float* sh_g_unrot,               // [T] optional sigmoid gate for sh_out_unrot (mutable!)
    float* H, const float* inj4, const float* __restrict__ next_w1p,
    float* __restrict__ Hn_next, __half* __restrict__ Hn_h_next,
    int32_t* __restrict__ Hn_qx_next, float* __restrict__ Hn_xsc_next, float eps) {
  __shared__ __align__(16) float s_part[4][2048];  // 32 KiB SMEM: cooperative pair_out partial + reused s_y!
  __shared__ float s_ss[4][4];
  const int t    = static_cast<int>(blockIdx.x);
  const int tid  = threadIdx.x;     // 0..511 (16 warps)
  const int warp = tid >> 5;        // 0..15
  const int s    = warp >> 2;       // 0..3 (HC stream)
  const int g    = warp & 3;        // 0..3 (H512 group)
  const int lane = tid & 31;

  // Preload ALL 4 streams' H, next_w1p, and inj4 in float4 IN PARALLEL BEFORE PDL wait!
  const float4* wp4 = next_w1p ? reinterpret_cast<const float4*>(next_w1p + static_cast<size_t>(s) * 2048 + g * 512) : nullptr;
  float4* hs4       = reinterpret_cast<float4*>(H + (static_cast<size_t>(t) * 4 + s) * 2048 + g * 512);
  const float alpha = UsePDL ? lb_ldcg_f32(inj4 + static_cast<size_t>(t) * 4 + s)
                             : lb_ldca_f32(inj4 + static_cast<size_t>(t) * 4 + s);
  const float shg = (s == 0 && sh_out_unrot)
                        ? (sh_g_unrot ? (UsePDL ? lb_ldcg_f32(sh_g_unrot + t) : lb_ldca_f32(sh_g_unrot + t)) : 1.0f)
                        : 0.0f;
  float4 hv4[4], wv4[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = lane + 32 * i;
    hv4[i] = UsePDL ? lb_ldcg_f4(hs4 + idx) : lb_ldca_f4(hs4 + idx);
    wv4[i] = wp4 ? lb_ldro_f4(wp4 + idx) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
  const uint32_t sg_mask = (s == 0 && sg_out_w2) ? lb_load_sign16_mask(sg_out_w2 + g * 512, lane) : 0u;
  if constexpr (UsePDL) lb_pdl_wait();

  // Step 1a: ALL 16 warps cooperatively load & sum pair_out in float4 (2-3 slots/warp -> 4x BW, 12x fewer LDGs!)
  const float4* pbase4 = reinterpret_cast<const float4*>(pair_out + static_cast<size_t>(t) * N_SLOTS * 2048 + g * 512);
  float4* sp_dst4 = reinterpret_cast<float4*>(s_part[s] + g * 512);
  const size_t slot0 = static_cast<size_t>(s * 2) * 512;
  const size_t slot1 = static_cast<size_t>(s * 2 + 1) * 512;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = lane + 32 * i;
    const float4 a = lb_ldca_f4(pbase4 + slot0 + idx);
    const float4 b = lb_ldca_f4(pbase4 + slot1 + idx);
    float4 sm = make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y),
                            __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
    if constexpr (N_SLOTS == 9) {
      if (s == 0) {
        const float4 c = lb_ldca_f4(pbase4 + 8ull * 512 + idx);
        sm.x = __fadd_rn(sm.x, c.x); sm.y = __fadd_rn(sm.y, c.y);
        sm.z = __fadd_rn(sm.z, c.z); sm.w = __fadd_rn(sm.w, c.w);
      }
    }
    sp_dst4[idx] = sm;
  }
  __syncthreads();

  // Step 1b: ONLY s==0 (4 warps) finishes sum + runs inv-H512 ONCE (4x less FWHT!) -> writes s_part[0] as s_y!
  if (s == 0) {
    const int goff = g * 512;
    float z[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int c = goff + lane + 32 * i;
      z[i] = __fadd_rn(__fadd_rn(s_part[0][c], s_part[1][c]),
                       __fadd_rn(s_part[2][c], s_part[3][c]));
    }
    if (sg_out_w2) {
      lno_wfwht512(z);
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        z[i] = lb_apply_sign_bit(__fmul_rn(z[i], LNO_K512), sg_mask, i);
      }
    }
    if (sh_out_unrot) {
      const float* shp = sh_out_unrot + static_cast<size_t>(t) * 2048 + goff;
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        z[i] = fmaf(shg, lb_ldca_f32(shp + lane + 32 * i), z[i]);
      }
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) s_part[0][goff + lane + 32 * i] = z[i];
  }
  __syncthreads();

  // Step 2: ALL 4 streams (16 warps) run float4 H update + RMSNorm + optional zero-shfl-pack Q8_32 quant IN PARALLEL!
  const float4* sy4 = reinterpret_cast<const float4*>(s_part[0] + g * 512);
  float ss = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = lane + 32 * i;
    const float4 y4 = sy4[idx];
    float4 h4;
    h4.x = fmaf(alpha, y4.x, hv4[i].x);
    h4.y = fmaf(alpha, y4.y, hv4[i].y);
    h4.z = fmaf(alpha, y4.z, hv4[i].z);
    h4.w = fmaf(alpha, y4.w, hv4[i].w);
    hs4[idx] = h4;
    hv4[i]   = h4;
    ss = fmaf(h4.x, h4.x, ss);
    ss = fmaf(h4.y, h4.y, ss);
    ss = fmaf(h4.z, h4.z, ss);
    ss = fmaf(h4.w, h4.w, ss);
  }
  if (!Hn_next) {
    if constexpr (UsePDL) lb_pdl_trigger();
    return;
  }

  ss = lb_warp_sum(ss);
  if (lane == 0) s_ss[s][g] = ss;
  __syncthreads();
  const float tot = s_ss[s][0] + s_ss[s][1] + s_ss[s][2] + s_ss[s][3];
  const float r   = rsqrtf(tot * (1.0f / 2048.0f) + eps);
  if constexpr (UsePDL) lb_pdl_trigger();  // Wake next layer's HC_pre on 162+ free SMs during final stores!

  float4* dst4 = reinterpret_cast<float4*>(Hn_next + (static_cast<size_t>(t) * 4 + s) * 2048 + g * 512);
  uint2* dst_h2 = Hn_h_next ? reinterpret_cast<uint2*>(Hn_h_next + (static_cast<size_t>(t) * 4 + s) * 2048 + g * 512) : nullptr;
  if constexpr (NeedQ8) {
    int32_t* dst_qx = Hn_qx_next + (static_cast<size_t>(t) * 4 + s) * 512;
    float* dst_xsc  = Hn_xsc_next + (static_cast<size_t>(t) * 4 + s) * 64;
    const int sub   = lane >> 3;  // 0..3 (4 Q8_32 blocks per 128-elem chunk)
    const int slane = lane & 7;   // 0..7 (8 lanes x 4 floats = 32 elems!)
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = lane + 32 * i;
      float4 hn;
      hn.x = hv4[i].x * r * wv4[i].x;
      hn.y = hv4[i].y * r * wv4[i].y;
      hn.z = hv4[i].z * r * wv4[i].z;
      hn.w = hv4[i].w * r * wv4[i].w;
      dst4[idx] = hn;
      if (dst_h2) {
        const __half2 h01 = lb_floats2half2_rn(hn.x, hn.y);
        const __half2 h23 = lb_floats2half2_rn(hn.z, hn.w);
        uint2 pk;
        memcpy(&pk.x, &h01, 4);
        memcpy(&pk.y, &h23, 4);
        dst_h2[idx] = pk;
      }
      float am = fmaxf(fmaxf(fabsf(hn.x), fabsf(hn.y)), fmaxf(fabsf(hn.z), fabsf(hn.w)));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
      const float sc  = am * (1.0f / 127.0f);
      const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      const uint32_t q0 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(hn.x * inv)))) & 0xFFu;
      const uint32_t q1 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(hn.y * inv)))) & 0xFFu;
      const uint32_t q2 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(hn.z * inv)))) & 0xFFu;
      const uint32_t q3 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(hn.w * inv)))) & 0xFFu;
      const int b_loc = g * 16 + i * 4 + sub;
      dst_qx[b_loc * 8 + slane] = static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
      if (slane == 0) dst_xsc[b_loc] = sc;
    }
  } else {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = lane + 32 * i;
      float4 hn;
      hn.x = hv4[i].x * r * wv4[i].x;
      hn.y = hv4[i].y * r * wv4[i].y;
      hn.z = hv4[i].z * r * wv4[i].z;
      hn.w = hv4[i].w * r * wv4[i].w;
      dst4[idx] = hn;
      if (dst_h2) {
        const __half2 h01 = lb_floats2half2_rn(hn.x, hn.y);
        const __half2 h23 = lb_floats2half2_rn(hn.z, hn.w);
        uint2 pk;
        memcpy(&pk.x, &h01, 4);
        memcpy(&pk.y, &h23, 4);
        dst_h2[idx] = pk;
      }
    }
  }
}

#if defined(YSKN_HIP_RDNA4)
template <int KB>
__device__ __forceinline__ void lno_tile_m1_dp4a_hip(
    const uint4* sp, const uint16_t* s_lut,
    const int8_t* qx, const float* alpha,
    int my_row, int Kc, int G_tot, int G_run, int g_beg,
    float& pacc0, float& pacc2) {
  constexpr int NU  = KB / 2;
  constexpr int T_C = 12 - KB;
  constexpr int TS  = 3 * KB - 12;
  constexpr unsigned PM = (1u << (2 * KB)) - 1u;
  constexpr unsigned TM = (1u << T_C) - 1u;

  const int lane = threadIdx.x & 31;
  const int tig  = lane & 3;
  const int src  = (lane & ~3) | ((tig + 3) & 3);
  const int nblk = 2 * G_run;

  uint4 nx[NU];
  #pragma unroll
  for (int u = 0; u < NU; ++u) nx[u] = lno_ldcs_u4(sp + 32 * u);

  pacc0 = 0.0f;
  pacc2 = 0.0f;
  int d0 = 0, d2 = 0;

  auto pair_a = [&](unsigned p, unsigned q) -> unsigned {
    const unsigned W = q | (p << T_C);
    return static_cast<unsigned>(s_lut[W & 0xFFFu]) |
           (static_cast<unsigned>(s_lut[(W >> KB) & 0xFFFu]) << 16);
  };

  #pragma unroll 1
  for (int bi = 0; bi < nblk; ++bi) {
    const int grp = g_beg + (bi >> 1);
    const int blk = bi & 1;
    unsigned w[4 * NU];
    #pragma unroll
    for (int u = 0; u < NU; ++u) {
      w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
      w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
    }
    if (bi + 1 < nblk) {
      const uint4* sp_nxt = sp + static_cast<size_t>(bi + 1) * (NU * 32);
      #pragma unroll
      for (int u = 0; u < NU; ++u) nx[u] = lno_ldcs_u4(sp_nxt + 32 * u);
    }

    const uint4* xp = reinterpret_cast<const uint4*>(
        qx + static_cast<size_t>(my_row) * Kc + static_cast<size_t>(grp) * 512 + blk * 256 + 64 * tig);
    uint4 xb = make_uint4(0u, 0u, 0u, 0u);

    const unsigned carry_e = (w[KB - 1] >> (32 - T_C)) | ((w[2 * KB - 1] >> (32 - T_C)) << T_C);
    const unsigned nbv = __shfl_sync(0xffffffffu, carry_e, src);
    unsigned q0 = tig ? (nbv & TM) : 0u;
    unsigned q1 = tig ? (nbv >> T_C) : 0u;

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      const unsigned f0  = lno_field<KB>(w, m);
      const unsigned f1  = lno_field<KB>(w + KB, m);
      const unsigned p10 = f0 & PM, p20 = f0 >> (2 * KB);
      const unsigned p11 = f1 & PM, p21 = f1 >> (2 * KB);
      const unsigned a0 = pair_a(p10, q0);
      const unsigned a2 = pair_a(p20, p10 >> TS);
      const unsigned a1 = pair_a(p11, q1);
      const unsigned a3 = pair_a(p21, p11 >> TS);
      q0 = p20 >> TS;
      q1 = p21 >> TS;

      if ((m & 1) == 0) xb = lb_ldca_u4(xp + (m >> 1));
      const unsigned bx = (m & 1) ? xb.z : xb.x;
      const unsigned by = (m & 1) ? xb.w : xb.y;
      d0 = yskn_hip::dp4a_ss(a0, bx, d0);
      d0 = yskn_hip::dp4a_ss(a2, by, d0);
      d2 = yskn_hip::dp4a_ss(a1, bx, d2);
      d2 = yskn_hip::dp4a_ss(a3, by, d2);
    }

    if (blk == 1) {
      d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
      d0 += __shfl_xor_sync(0xffffffffu, d0, 2);
      d2 += __shfl_xor_sync(0xffffffffu, d2, 1);
      d2 += __shfl_xor_sync(0xffffffffu, d2, 2);
      if (tig == 0) {
        const float a0 = lb_ldca_f32(alpha + static_cast<size_t>(my_row) * G_tot + grp);
        if (G_run == 1) {
          pacc0 = __fmul_rn(a0, static_cast<float>(d0));
          pacc2 = __fmul_rn(a0, static_cast<float>(d2));
        } else {
          pacc0 = __fadd_rn(pacc0, __fmul_rn(a0, static_cast<float>(d0)));
          pacc2 = __fadd_rn(pacc2, __fmul_rn(a0, static_cast<float>(d2)));
        }
      }
      d0 = 0;
      d2 = 0;
    }
  }
}

// Zero-shuffle native gfx12 WMMA-lane K==8 LNORD decode for M=2..8 (0 B-shuffles, 0 D-shuffles, 1 carry shfl/256B!)
__device__ __forceinline__ void lno_tile_mt8_wmma8_hip(
    const uint4* sp_blk, const uint16_t* s_lut,
    const int8_t* qx, const float* alpha,
    int my_row_c, int ng, int Kc, int G_tot, int G_run, int g_beg,
    float (&pacc)[8]) {
  const int lane = threadIdx.x & 31;
  const int r    = lane & 15;   // row 0..15 (A) / token col 0..15 (B & D)
  const int h    = lane >> 4;   // 0 or 1
  const int r_gi = r & 7;
  const int u_off = (r >> 3) * 64;
  const int pl0  = (r_gi << 2) | (h << 1);
  const int pl1  = pl0 + 1;
  const int nblk = 2 * G_run;

  auto load_blk = [&](const uint4* bp, uint4 (&dst)[4]) {
    dst[0] = lno_ldcs_u4(bp + u_off + 0  + pl0);
    dst[1] = lno_ldcs_u4(bp + u_off + 32 + pl0);
    dst[2] = lno_ldcs_u4(bp + u_off + 0  + pl1);
    dst[3] = lno_ldcs_u4(bp + u_off + 32 + pl1);
  };

  uint4 nx[4];
  load_blk(sp_blk, nx);

  #pragma unroll
  for (int i = 0; i < 8; ++i) pacc[i] = 0.0f;
  yskn_hip::wmma_v8i acc = yskn_hip::wmma_i8_zero();

  auto pair_a = [&](unsigned p, unsigned q) -> unsigned {
    const unsigned W = q | (p << 4);
    return static_cast<unsigned>(s_lut[W & 0xFFFu]) |
           (static_cast<unsigned>(s_lut[(W >> 8) & 0xFFFu]) << 16);
  };

  #pragma unroll 1
  for (int bi = 0; bi < nblk; ++bi) {
    const int grp = g_beg + (bi >> 1);
    const int blk = bi & 1;
    unsigned wa[8], wb[8];
    wa[0] = nx[0].x; wa[1] = nx[0].y; wa[2] = nx[0].z; wa[3] = nx[0].w;
    wa[4] = nx[1].x; wa[5] = nx[1].y; wa[6] = nx[1].z; wa[7] = nx[1].w;
    wb[0] = nx[2].x; wb[1] = nx[2].y; wb[2] = nx[2].z; wb[3] = nx[2].w;
    wb[4] = nx[3].x; wb[5] = nx[3].y; wb[6] = nx[3].z; wb[7] = nx[3].w;

    if (bi + 1 < nblk) {
      load_blk(sp_blk + static_cast<size_t>(bi + 1) * 128, nx);
    }

    const unsigned carry_t1 = wb[7] >> 28;
    const unsigned prev_t1  = __shfl_xor_sync(0xffffffffu, carry_t1, 16);
    unsigned qa = h ? prev_t1 : 0u;
    unsigned qb = wa[7] >> 28;

    const uint4* xp0 = (r < ng) ? reinterpret_cast<const uint4*>(
        qx + static_cast<size_t>(my_row_c) * Kc + static_cast<size_t>(grp) * 512 + blk * 256 + (h * 128)) : nullptr;
    const uint4* xp1 = xp0 ? (xp0 + 4) : nullptr;
    uint4 xb0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 xb1 = make_uint4(0u, 0u, 0u, 0u);

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      const unsigned fa = wa[m], fb = wb[m];
      const unsigned pa1 = fa & 0xFFFFu, pa2 = fa >> 16;
      const unsigned pb1 = fb & 0xFFFFu, pb2 = fb >> 16;
      yskn_hip::wmma_v2i a_lo, a_hi, b_lo, b_hi;
      a_lo.x = static_cast<int>(pair_a(pa1, qa));
      a_hi.x = static_cast<int>(pair_a(pa2, pa1 >> 12));
      a_lo.y = static_cast<int>(pair_a(pb1, qb));
      a_hi.y = static_cast<int>(pair_a(pb2, pb1 >> 12));
      qa = pa2 >> 12;
      qb = pb2 >> 12;

      if ((m & 1) == 0) {
        const int mh = m >> 1;
        xb0 = xp0 ? lb_ldca_u4(xp0 + mh) : make_uint4(0u, 0u, 0u, 0u);
        xb1 = xp1 ? lb_ldca_u4(xp1 + mh) : make_uint4(0u, 0u, 0u, 0u);
      }
      if ((m & 1) == 0) {
        b_lo.x = static_cast<int>(xb0.x); b_lo.y = static_cast<int>(xb1.x);
        b_hi.x = static_cast<int>(xb0.y); b_hi.y = static_cast<int>(xb1.y);
      } else {
        b_lo.x = static_cast<int>(xb0.z); b_lo.y = static_cast<int>(xb1.z);
        b_hi.x = static_cast<int>(xb0.w); b_hi.y = static_cast<int>(xb1.w);
      }
      yskn_hip::wmma_s8s8(acc, a_lo, b_lo);
      yskn_hip::wmma_s8s8(acc, a_hi, b_hi);
    }

    if (blk == 1) {
      if (r < ng) {
        const float al = lb_ldca_f32(alpha + static_cast<size_t>(my_row_c) * G_tot + grp);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          if (G_run == 1) pacc[i] = __fmul_rn(al, static_cast<float>(acc[i]));
          else            pacc[i] = __fadd_rn(pacc[i], __fmul_rn(al, static_cast<float>(acc[i])));
        }
      }
      acc = yskn_hip::wmma_i8_zero();
    }
  }
}
#endif

// ---- Lean 2-Group (4-Block) Split-K=2 W13 Tile Engine (Funnel-Shift Decode, L2 Evict-First, Low Regs!) ----
template <int KB, bool EvictFirst = true>
__device__ __forceinline__ void lno_tile_mt8_w13_2g(
    const uint4* sp, uint4 (&nx)[KB / 2],
    const uint16_t* s_lut, const int8_t* qx, const float* alpha,
    int my_row_x, int my_row_p0, int my_row_p1, int ng, int g_beg,
    float (&pacc)[4]) {
  constexpr int NU  = KB / 2;
  constexpr int T_C = 12 - KB;
  constexpr unsigned TM = (1u << T_C) - 1u;

  const int lane = threadIdx.x & 31;
  const int gi   = lane >> 2;
  (void)gi;
  const int tig  = lane & 3;
  const int src  = (lane & ~3) | ((tig + 3) & 3);

  pacc[0] = pacc[1] = pacc[2] = pacc[3] = 0.0f;
  int d[4] = {0, 0, 0, 0};
#if !Q4_HAS_SM80
  const int row0_x = (ng == 1) ? __shfl_sync(0xffffffffu, my_row_x, 0) : 0;
  LnoAcc8 lacc;
  if (ng > 1) lacc.reset();
#endif

  #pragma unroll 1
  for (int bi = 0; bi < 4; ++bi) {
    const int grp = g_beg + (bi >> 1);
    const int blk = bi & 1;
    unsigned w[4 * NU];
    #pragma unroll
    for (int u = 0; u < NU; ++u) {
      w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
      w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
    }
    // Full upfront prefetch of ALL NU chunks BEFORE m=0 (hides full ~350-cycle DRAM latency across all 8 IMMA steps!)
    if (bi < 3) {
      const uint4* sp_nxt = sp + static_cast<size_t>(bi + 1) * (NU * 32);
      #pragma unroll
      for (int u = 0; u < NU; ++u) nx[u] = lno_ld_u4<EvictFirst>(sp_nxt + 32 * u);
    }

    const unsigned carry_e = (w[KB - 1] >> (32 - T_C)) | ((w[2 * KB - 1] >> (32 - T_C)) << T_C);
    const unsigned nbv = __shfl_sync(0xffffffffu, carry_e, src);
    const unsigned q0 = tig ? (nbv & TM) : 0u;
    const unsigned q1 = tig ? (nbv >> T_C) : 0u;

#if !Q4_HAS_SM80
    if (ng == 1) {
      const uint4* xp = reinterpret_cast<const uint4*>(
          qx + static_cast<size_t>(row0_x) * 2048 + static_cast<size_t>(grp) * 512 + blk * 256 + 64 * tig);
      uint4 xb = make_uint4(0u, 0u, 0u, 0u);
      #pragma unroll
      for (int m = 0; m < 8; ++m) {
        if ((m & 1) == 0) xb = lb_ldca_u4(xp + (m >> 1));
        unsigned A[4];
        lno_decode_a4<KB>(w, q0, q1, m, s_lut, A);
        const int bx = static_cast<int>((m & 1) ? xb.z : xb.x);
        const int by = static_cast<int>((m & 1) ? xb.w : xb.y);
        d[0] = q4_dp4a_s8(static_cast<int>(A[0]), bx, d[0]);
        d[0] = q4_dp4a_s8(static_cast<int>(A[2]), by, d[0]);
        d[2] = q4_dp4a_s8(static_cast<int>(A[1]), bx, d[2]);
        d[2] = q4_dp4a_s8(static_cast<int>(A[3]), by, d[2]);
      }
      if (blk == 1) {
        d[0] += __shfl_xor_sync(0xffffffffu, d[0], 1);
        d[0] += __shfl_xor_sync(0xffffffffu, d[0], 2);
        d[2] += __shfl_xor_sync(0xffffffffu, d[2], 1);
        d[2] += __shfl_xor_sync(0xffffffffu, d[2], 2);
        if (tig == 0) {
          const float a0 = lb_ldca_f32(alpha + static_cast<size_t>(my_row_p0) * 4 + grp);
          pacc[0] = __fadd_rn(pacc[0], __fmul_rn(a0, static_cast<float>(d[0])));
          pacc[2] = __fadd_rn(pacc[2], __fmul_rn(a0, static_cast<float>(d[2])));
        }
        d[0] = d[1] = d[2] = d[3] = 0;
      }
      continue;
    }
    {
      const uint4* xp = (gi < ng) ? reinterpret_cast<const uint4*>(
          qx + static_cast<size_t>(my_row_x) * 2048 + static_cast<size_t>(grp) * 512 + blk * 256 + 64 * tig) : nullptr;
      uint4 xb = make_uint4(0u, 0u, 0u, 0u);
      #pragma unroll
      for (int m = 0; m < 8; ++m) {
        if ((m & 1) == 0) xb = xp ? lb_ldca_u4(xp + (m >> 1)) : make_uint4(0u, 0u, 0u, 0u);
        unsigned A[4];
        lno_decode_a4<KB>(w, q0, q1, m, s_lut, A);
        lacc.step(A, (m & 1) ? make_uint2(xb.z, xb.w) : make_uint2(xb.x, xb.y), tig, ng);
      }
      if (blk == 1) {
        lacc.finalize(d, tig);
        lacc.reset();
        const int p0 = 2 * tig;
        const int p1 = p0 + 1;
        if (p0 < ng) {
          const float a0 = lb_ldca_f32(alpha + static_cast<size_t>(my_row_p0) * 4 + grp);
          pacc[0] = __fadd_rn(pacc[0], __fmul_rn(a0, static_cast<float>(d[0])));
          pacc[2] = __fadd_rn(pacc[2], __fmul_rn(a0, static_cast<float>(d[2])));
        }
        if (p1 < ng) {
          const float a1 = lb_ldca_f32(alpha + static_cast<size_t>(my_row_p1) * 4 + grp);
          pacc[1] = __fadd_rn(pacc[1], __fmul_rn(a1, static_cast<float>(d[1])));
          pacc[3] = __fadd_rn(pacc[3], __fmul_rn(a1, static_cast<float>(d[3])));
        }
      }
      continue;
    }
#else
    const uint4* xp = (gi < ng) ? reinterpret_cast<const uint4*>(
        qx + static_cast<size_t>(my_row_x) * 2048 + static_cast<size_t>(grp) * 512 + blk * 256 + 64 * tig) : nullptr;
    uint4 xb = make_uint4(0u, 0u, 0u, 0u);

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      // Issue L1 activation load BEFORE LUT decode so LDG.128 latency hides completely behind 8x LDS.U16 + PRMT!
      if ((m & 1) == 0) xb = xp ? lb_ldca_u4(xp + (m >> 1)) : make_uint4(0u, 0u, 0u, 0u);
      unsigned A[4];
      lno_decode_a4<KB>(w, q0, q1, m, s_lut, A);
      lno_mma_s8(d, A, (m & 1) ? make_uint2(xb.z, xb.w) : make_uint2(xb.x, xb.y));
    }

    if (blk == 1) {
      const int p0 = 2 * tig;
      const int p1 = p0 + 1;
      if (p0 < ng) {
        const float a0 = lb_ldca_f32(alpha + static_cast<size_t>(my_row_p0) * 4 + grp);
        pacc[0] = __fadd_rn(pacc[0], __fmul_rn(a0, static_cast<float>(d[0])));
        pacc[2] = __fadd_rn(pacc[2], __fmul_rn(a0, static_cast<float>(d[2])));
      }
      if (p1 < ng) {
        const float a1 = lb_ldca_f32(alpha + static_cast<size_t>(my_row_p1) * 4 + grp);
        pacc[1] = __fadd_rn(pacc[1], __fmul_rn(a1, static_cast<float>(d[1])));
        pacc[3] = __fadd_rn(pacc[3], __fmul_rn(a1, static_cast<float>(d[3])));
      }
      d[0] = d[1] = d[2] = d[3] = 0;
    }
#endif
  }
}

// ---- Direct Zero-Tail Split-K=2 W13 for M=2..32 (6 CTAs/SM -> Full Upfront Prefetch, Zero-IMAD Funnel Decode, Tail PDL!) ----
template <int K_MOE, int K_SH, int UW, bool UsePDL, bool EvictM8 = false>
#if defined(YSKN_HIP_RDNA4)
__global__ void __launch_bounds__(UW * 64, 2)
#else
__global__ void __launch_bounds__(UW * 64, Q4_HAS_SM80 ? ((UW == 2) ? 6 : 3) : ((UW == 2) ? 4 : 2))
#endif
k_q4_moe_lnord_w13_direct_ks2(
    const uint4* __restrict__ lno_all, const uint4* const* __restrict__ eptr,
    const uint16_t* __restrict__ lut8_all, int lut_stride,
    const float* __restrict__ tau_all,
    const uint4* __restrict__ sh_lno, const uint16_t* __restrict__ sh_lut8,
    const float* __restrict__ sh_tau,
    const int32_t* gcount, const int32_t* gexp, const int32_t* goff, const int32_t* gpairs,
    const int8_t* qx, const float* alpha,
    float* __restrict__ out, int T, int K_top) {
  constexpr int THRS     = UW * 64;
  constexpr int WPE      = 64 / UW;
  constexpr int SH_WORKS = (K_SH > 0) ? WPE : 0;
  (void)K_top;

  __shared__ __align__(16) uint16_t s_lut[4096];
#if defined(YSKN_HIP_RDNA4)
  __shared__ __align__(16) float s_part[UW][256];
#else
  __shared__ float s_part[UW][128];
#endif

  const int bid    = static_cast<int>(blockIdx.x);
  const int tid    = threadIdx.x;
  const int warp   = tid >> 5;
  const int warp_t = warp >> 1;  // 0..UW-1
  const int ks     = warp & 1;   // 0..1
  const int g_beg  = ks * 2;
  const int lane   = tid & 31;
  const int gi     = lane >> 2;
  const int tig    = lane & 3;

  // 1) Dedicated Split-K=2 Shared Expert CTAs at bid = 0 .. SH_WORKS-1 (L2-retained, early PDL!)
  if constexpr (K_SH > 0) {
    if (bid < SH_WORKS) {
      constexpr int NU_S = K_SH / 2;
      for (int i = tid; i < 512; i += THRS) {
        reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(sh_lut8) + i);
      }
      const int sh_tile = bid * UW + warp_t;
      const uint4* sp_sh = sh_lno + (static_cast<size_t>(sh_tile) * 4 + g_beg) * 2 * NU_S * 32 + lane;
      uint4 nx_sh[NU_S];
      #pragma unroll
      for (int u = 0; u < NU_S; ++u) nx_sh[u] = lno_ld_u4<false>(sp_sh + 32 * u);
      __syncthreads();
      if constexpr (UsePDL) lb_pdl_wait();

      const int n0 = sh_tile * 16 + gi;
      const int n1 = n0 + 8;
      const float t0 = (ks == 0) ? __ldg(sh_tau + n0) : 0.0f;
      const float t1 = (ks == 0) ? __ldg(sh_tau + n1) : 0.0f;
      for (int t0_i = 0; t0_i < T; t0_i += 8) {
        const int mt = min(8, T - t0_i);
        const int p0 = 2 * tig, p1 = p0 + 1;
        const int my_row_x  = (gi < mt) ? (t0_i + gi) : 0;
        const int my_row_p0 = (p0 < mt) ? (t0_i + p0) : 0;
        const int my_row_p1 = (p1 < mt) ? (t0_i + p1) : 0;
        float pacc[4];
        lno_tile_mt8_w13_2g<K_SH, false>(sp_sh, nx_sh, s_lut, qx, alpha, my_row_x, my_row_p0, my_row_p1, mt, g_beg, pacc);
        if (ks == 1) {
          s_part[warp_t][0 * 32 + lane] = pacc[0];
          s_part[warp_t][1 * 32 + lane] = pacc[1];
          s_part[warp_t][2 * 32 + lane] = pacc[2];
          s_part[warp_t][3 * 32 + lane] = pacc[3];
        }
        __syncthreads();
        if (ks == 0) {
          pacc[0] = __fadd_rn(pacc[0], s_part[warp_t][0 * 32 + lane]);
          pacc[1] = __fadd_rn(pacc[1], s_part[warp_t][1 * 32 + lane]);
          pacc[2] = __fadd_rn(pacc[2], s_part[warp_t][2 * 32 + lane]);
          pacc[3] = __fadd_rn(pacc[3], s_part[warp_t][3 * 32 + lane]);
          if (p0 < mt) {
            float* dst = out + static_cast<size_t>((t0_i + p0) * 9 + 8) * 1024;
            dst[n0] = __fmul_rn(pacc[0], t0);
            dst[n1] = __fmul_rn(pacc[2], t1);
          }
          if (p1 < mt) {
            float* dst = out + static_cast<size_t>((t0_i + p1) * 9 + 8) * 1024;
            dst[n0] = __fmul_rn(pacc[1], t0);
            dst[n1] = __fmul_rn(pacc[3], t1);
          }
        }
        if (t0_i + 8 < T) {
          #pragma unroll
          for (int u = 0; u < NU_S; ++u) nx_sh[u] = lno_ld_u4<false>(sp_sh + 32 * u);
          __syncthreads();
        }
      }
      return;
    }
  }

  // 2) Direct Split-K=2 Routed Expert (L2-retaining default for M=8 reuse, Wave-1 pre_lut, Tail PDL!)
  const int rw = bid - SH_WORKS;
#if defined(YSKN_HIP_RDNA4)
  const int n_u = lb_ldca_i32(gcount);
  const int routed_work = n_u * WPE;
  if (rw >= routed_work) return;

  constexpr int NU = K_MOE / 2;
  const size_t e_stride = 64ull * 4 * 2 * NU * 32;
  const int ue   = rw / WPE;
  const int tile = (rw & (WPE - 1)) * UW + warp_t;
  const int e    = lb_ldca_i32(gexp + ue);
  const uint16_t* lut_src = (lut_stride == 0) ? lut8_all : (lut8_all + static_cast<size_t>(e) * lut_stride);
  for (int i = tid; i < 512; i += THRS) {
    reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut_src) + i);
  }
  __syncthreads();

  const int pb = lb_ldca_i32(goff + ue);
  const int pe = lb_ldca_i32(goff + ue + 1);
  const float* tau_e = tau_all + static_cast<size_t>(e) * 1024;
  const uint4* sp_blk = ((eptr != nullptr) ? eptr[e] : (lno_all + static_cast<size_t>(e) * e_stride)) + (static_cast<size_t>(tile) * 4 + g_beg) * 2 * NU * 32;

  constexpr int G_STEP = (K_MOE == 8) ? 16 : 8;
  for (int g0 = pb; g0 < pe; g0 += G_STEP) {
    const int ng = min(G_STEP, pe - g0);
    if (ng == 1) {
      const int pr  = lb_ldca_i32(gpairs + g0);
      const int tok = pr / K_top;
      const int sl  = (K_SH > 0) ? (tok * 9 + (pr - tok * K_top)) : pr;
      float pacc0, pacc2;
      lno_tile_m1_dp4a_hip<K_MOE>(sp_blk + lane, s_lut, qx, alpha, tok, 2048, 4, 2, g_beg, pacc0, pacc2);
      if (ks == 1 && tig == 0) {
        s_part[warp_t][gi]     = pacc0;
        s_part[warp_t][gi + 8] = pacc2;
      }
      __syncthreads();
      if (ks == 0 && tig == 0) {
        const int n0 = tile * 16 + gi;
        const int n1 = n0 + 8;
        float* dst = out + static_cast<size_t>(sl) * 1024;
        dst[n0] = __fmul_rn(__fadd_rn(pacc0, s_part[warp_t][gi]),     __ldg(tau_e + n0));
        dst[n1] = __fmul_rn(__fadd_rn(pacc2, s_part[warp_t][gi + 8]), __ldg(tau_e + n1));
      }
    } else if constexpr (K_MOE == 8) {
      int l_tok = 0, l_sl = 0;
      if (lane < ng) {
        const int pr = lb_ldca_i32(gpairs + g0 + lane);
        l_tok = pr / K_top;
        l_sl  = (K_SH > 0) ? (l_tok * 9 + (pr - l_tok * K_top)) : pr;
      }
      const int c = lane & 15;
      const int h = lane >> 4;
      const int my_tok_c = __shfl_sync(0xffffffffu, l_tok, c);
      const int my_sl_c  = __shfl_sync(0xffffffffu, l_sl,  c);
      float pacc8[8];
      lno_tile_mt8_wmma8_hip(sp_blk, s_lut, qx, alpha, my_tok_c, ng, 2048, 4, 2, g_beg, pacc8);
      if (ks == 1 && c < ng) {
        float4* sp4 = reinterpret_cast<float4*>(&s_part[warp_t][c * 16 + 8 * h]);
        sp4[0] = make_float4(pacc8[0], pacc8[1], pacc8[2], pacc8[3]);
        sp4[1] = make_float4(pacc8[4], pacc8[5], pacc8[6], pacc8[7]);
      }
      __syncthreads();
      if (ks == 0 && c < ng) {
        const float4* sp4 = reinterpret_cast<const float4*>(&s_part[warp_t][c * 16 + 8 * h]);
        const float4 s0 = sp4[0], s1 = sp4[1];
        const float4* tp4 = reinterpret_cast<const float4*>(tau_e + tile * 16 + 8 * h);
        const float4 t0 = __ldg(tp4 + 0), t1 = __ldg(tp4 + 1);
        float4* dst4 = reinterpret_cast<float4*>(out + static_cast<size_t>(my_sl_c) * 1024 + tile * 16 + 8 * h);
        dst4[0] = make_float4(__fmul_rn(__fadd_rn(pacc8[0], s0.x), t0.x),
                              __fmul_rn(__fadd_rn(pacc8[1], s0.y), t0.y),
                              __fmul_rn(__fadd_rn(pacc8[2], s0.z), t0.z),
                              __fmul_rn(__fadd_rn(pacc8[3], s0.w), t0.w));
        dst4[1] = make_float4(__fmul_rn(__fadd_rn(pacc8[4], s1.x), t1.x),
                              __fmul_rn(__fadd_rn(pacc8[5], s1.y), t1.y),
                              __fmul_rn(__fadd_rn(pacc8[6], s1.z), t1.z),
                              __fmul_rn(__fadd_rn(pacc8[7], s1.w), t1.w));
      }
    } else {
      const uint4* sp = sp_blk + lane;
      uint4 nx[NU];
      #pragma unroll
      for (int u = 0; u < NU; ++u) nx[u] = lno_ldcs_u4(sp + 32 * u);
      const int p0 = 2 * tig, p1 = p0 + 1;
      int l_tok = 0, l_sl = 0;
      if (lane < ng) {
        const int pr = lb_ldca_i32(gpairs + g0 + lane);
        l_tok = pr / K_top;
        l_sl  = (K_SH > 0) ? (l_tok * 9 + (pr - l_tok * K_top)) : pr;
      }
      const int my_row_x  = __shfl_sync(0xffffffffu, l_tok, gi);
      const int my_row_p0 = __shfl_sync(0xffffffffu, l_tok, p0);
      const int my_row_p1 = __shfl_sync(0xffffffffu, l_tok, p1);
      const int my_sl_p0  = __shfl_sync(0xffffffffu, l_sl,  p0);
      const int my_sl_p1  = __shfl_sync(0xffffffffu, l_sl,  p1);
      float pacc[4];
      lno_tile_mt8_w13_2g<K_MOE>(sp, nx, s_lut, qx, alpha, my_row_x, my_row_p0, my_row_p1, ng, g_beg, pacc);
      if (ks == 1) {
        s_part[warp_t][0 * 32 + lane] = pacc[0];
        s_part[warp_t][1 * 32 + lane] = pacc[1];
        s_part[warp_t][2 * 32 + lane] = pacc[2];
        s_part[warp_t][3 * 32 + lane] = pacc[3];
      }
      __syncthreads();
      if (ks == 0) {
        const int n0 = tile * 16 + gi;
        const int n1 = n0 + 8;
        const float t0 = __ldg(tau_e + n0);
        const float t1 = __ldg(tau_e + n1);
        pacc[0] = __fadd_rn(pacc[0], s_part[warp_t][0 * 32 + lane]);
        pacc[1] = __fadd_rn(pacc[1], s_part[warp_t][1 * 32 + lane]);
        pacc[2] = __fadd_rn(pacc[2], s_part[warp_t][2 * 32 + lane]);
        pacc[3] = __fadd_rn(pacc[3], s_part[warp_t][3 * 32 + lane]);
        if (p0 < ng) {
          float* dst = out + static_cast<size_t>(my_sl_p0) * 1024;
          dst[n0] = __fmul_rn(pacc[0], t0);
          dst[n1] = __fmul_rn(pacc[2], t1);
        }
        if (p1 < ng) {
          float* dst = out + static_cast<size_t>(my_sl_p1) * 1024;
          dst[n0] = __fmul_rn(pacc[1], t0);
          dst[n1] = __fmul_rn(pacc[3], t1);
        }
      }
    }
    if (g0 + G_STEP < pe) __syncthreads();
  }
#else
  const int pre_lut_cap = min(T * 8, 34) * WPE;
  const bool pre_lut = (lut_stride == 0) && (rw < pre_lut_cap);
  if (pre_lut) {
    for (int i = tid; i < 512; i += THRS) {
      reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut8_all) + i);
    }
    __syncthreads();
  }
  if constexpr (UsePDL) lb_pdl_wait();

  const int n_u = lb_ldca_i32(gcount);
  const int routed_work = n_u * WPE;
  if (rw >= routed_work) return;

  constexpr int NU = K_MOE / 2;
  const size_t e_stride = 64ull * 4 * 2 * NU * 32;
  const int ue   = rw / WPE;
  const int tile = (rw & (WPE - 1)) * UW + warp_t;
  const int e    = lb_ldca_i32(gexp + ue);
  if (lut_stride != 0) {
    const uint16_t* lut_src = lut8_all + static_cast<size_t>(e) * lut_stride;
    for (int i = tid; i < 512; i += THRS) {
      reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut_src) + i);
    }
    __syncthreads();
  } else if (!pre_lut) {
    for (int i = tid; i < 512; i += THRS) {
      reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut8_all) + i);
    }
    __syncthreads();
  }

  const uint4* sp = ((eptr != nullptr) ? eptr[e] : (lno_all + static_cast<size_t>(e) * e_stride)) + (static_cast<size_t>(tile) * 4 + g_beg) * 2 * NU * 32 + lane;
  uint4 nx[NU];
  #pragma unroll
  for (int u = 0; u < NU; ++u) nx[u] = lno_ld_u4<EvictM8>(sp + 32 * u);

  const int pb = lb_ldca_i32(goff + ue);
  const int pe = lb_ldca_i32(goff + ue + 1);
  const int n0 = tile * 16 + gi;
  const int n1 = n0 + 8;
  const float* tau_e = tau_all + static_cast<size_t>(e) * 1024;
  const float t0 = (ks == 0) ? __ldg(tau_e + n0) : 0.0f;
  const float t1 = (ks == 0) ? __ldg(tau_e + n1) : 0.0f;

  for (int g0 = pb; g0 < pe; g0 += 8) {
    const int ng = min(8, pe - g0);
    const int p0 = 2 * tig, p1 = p0 + 1;
    int my_row_x, my_row_p0, my_row_p1, my_sl_p0, my_sl_p1;
    if (ng == 1) {
      const int pr  = lb_ldca_i32(gpairs + g0);
      const int tok = pr >> 3;
      const int sl  = (K_SH > 0) ? (tok * 9 + (pr & 7)) : pr;
      my_row_x = my_row_p0 = my_row_p1 = tok;
      my_sl_p0 = my_sl_p1 = sl;
    } else {
      int l_tok = 0, l_sl = 0;
      if (lane < ng) {
        const int pr = lb_ldca_i32(gpairs + g0 + lane);
        l_tok = pr >> 3;
        l_sl  = (K_SH > 0) ? (l_tok * 9 + (pr & 7)) : pr;
      }
      my_row_x  = __shfl_sync(0xffffffffu, l_tok, gi);
      my_row_p0 = __shfl_sync(0xffffffffu, l_tok, p0);
      my_row_p1 = __shfl_sync(0xffffffffu, l_tok, p1);
      my_sl_p0  = __shfl_sync(0xffffffffu, l_sl,  p0);
      my_sl_p1  = __shfl_sync(0xffffffffu, l_sl,  p1);
    }

    float pacc[4];
    lno_tile_mt8_w13_2g<K_MOE, EvictM8>(sp, nx, s_lut, qx, alpha, my_row_x, my_row_p0, my_row_p1, ng, g_beg, pacc);

    if constexpr (UsePDL) {
      if (rw == routed_work - 1 && g0 + 8 >= pe) lb_pdl_trigger();
    }

    if (ng == 1) {
      if (ks == 1 && tig == 0) {
        s_part[warp_t][gi]     = pacc[0];
        s_part[warp_t][gi + 8] = pacc[2];
      }
      __syncthreads();
      if (ks == 0 && tig == 0) {
        float* dst = out + static_cast<size_t>(my_sl_p0) * 1024;
        dst[n0] = __fmul_rn(__fadd_rn(pacc[0], s_part[warp_t][gi]),     t0);
        dst[n1] = __fmul_rn(__fadd_rn(pacc[2], s_part[warp_t][gi + 8]), t1);
      }
    } else {
      if (ks == 1) {
        s_part[warp_t][0 * 32 + lane] = pacc[0];
        s_part[warp_t][1 * 32 + lane] = pacc[1];
        s_part[warp_t][2 * 32 + lane] = pacc[2];
        s_part[warp_t][3 * 32 + lane] = pacc[3];
      }
      __syncthreads();
      if (ks == 0) {
        pacc[0] = __fadd_rn(pacc[0], s_part[warp_t][0 * 32 + lane]);
        pacc[1] = __fadd_rn(pacc[1], s_part[warp_t][1 * 32 + lane]);
        pacc[2] = __fadd_rn(pacc[2], s_part[warp_t][2 * 32 + lane]);
        pacc[3] = __fadd_rn(pacc[3], s_part[warp_t][3 * 32 + lane]);
        if (p0 < ng) {
          float* dst = out + static_cast<size_t>(my_sl_p0) * 1024;
          dst[n0] = __fmul_rn(pacc[0], t0);
          dst[n1] = __fmul_rn(pacc[2], t1);
        }
        if (p1 < ng) {
          float* dst = out + static_cast<size_t>(my_sl_p1) * 1024;
          dst[n0] = __fmul_rn(pacc[1], t0);
          dst[n1] = __fmul_rn(pacc[3], t1);
        }
      }
    }
    if (g0 + 8 < pe) {
      #pragma unroll
      for (int u = 0; u < NU; ++u) nx[u] = lno_ld_u4<EvictM8>(sp + 32 * u);
      __syncthreads();
    }
  }
#endif
}

// ---- Unrolled 2-Block (G=1, Kc=512) W2 Tile Engine (Full Upfront Prefetch, Zero-IMAD Funnel Decode, Hidden L1 xb!) ----
template <int KB, bool EvictFirst = false>
__device__ __forceinline__ void lno_tile_mt8_w2_1g(
    const uint4* sp, uint4 (&nx)[KB / 2],
    const uint16_t* s_lut, const int8_t* qx, const float* alpha,
    int my_row_x, int my_row_p0, int my_row_p1, int ng,
    float (&pacc)[4]) {
  constexpr int NU  = KB / 2;
  constexpr int T_C = 12 - KB;
  constexpr unsigned TM = (1u << T_C) - 1u;

  const int lane = threadIdx.x & 31;
  const int gi   = lane >> 2;
  (void)gi;
  const int tig  = lane & 3;
  const int src  = (lane & ~3) | ((tig + 3) & 3);

  int d[4] = {0, 0, 0, 0};
#if !Q4_HAS_SM80
  const int row0_x = (ng == 1) ? __shfl_sync(0xffffffffu, my_row_x, 0) : 0;
  LnoAcc8 lacc;
  if (ng > 1) lacc.reset();
#endif

  #pragma unroll
  for (int bi = 0; bi < 2; ++bi) {
    unsigned w[4 * NU];
    #pragma unroll
    for (int u = 0; u < NU; ++u) {
      w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
      w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
    }
    if (bi == 0) {
      const uint4* sp_nxt = sp + static_cast<size_t>(NU * 32);
      #pragma unroll
      for (int u = 0; u < NU; ++u) nx[u] = lno_ld_u4<EvictFirst>(sp_nxt + 32 * u);
    }

    const unsigned carry_e = (w[KB - 1] >> (32 - T_C)) | ((w[2 * KB - 1] >> (32 - T_C)) << T_C);
    const unsigned nbv = __shfl_sync(0xffffffffu, carry_e, src);
    const unsigned q0 = tig ? (nbv & TM) : 0u;
    const unsigned q1 = tig ? (nbv >> T_C) : 0u;

#if !Q4_HAS_SM80
    if (ng == 1) {
      const uint4* xp = reinterpret_cast<const uint4*>(
          qx + static_cast<size_t>(row0_x) * 512 + bi * 256 + 64 * tig);
      uint4 xb = make_uint4(0u, 0u, 0u, 0u);
      #pragma unroll
      for (int m = 0; m < 8; ++m) {
        if ((m & 1) == 0) xb = lb_ldca_u4(xp + (m >> 1));
        unsigned A[4];
        lno_decode_a4<KB>(w, q0, q1, m, s_lut, A);
        const int bx = static_cast<int>((m & 1) ? xb.z : xb.x);
        const int by = static_cast<int>((m & 1) ? xb.w : xb.y);
        d[0] = q4_dp4a_s8(static_cast<int>(A[0]), bx, d[0]);
        d[0] = q4_dp4a_s8(static_cast<int>(A[2]), by, d[0]);
        d[2] = q4_dp4a_s8(static_cast<int>(A[1]), bx, d[2]);
        d[2] = q4_dp4a_s8(static_cast<int>(A[3]), by, d[2]);
      }
      continue;
    }
    {
      const uint4* xp = (gi < ng) ? reinterpret_cast<const uint4*>(
          qx + static_cast<size_t>(my_row_x) * 512 + bi * 256 + 64 * tig) : nullptr;
      uint4 xb = make_uint4(0u, 0u, 0u, 0u);
      #pragma unroll
      for (int m = 0; m < 8; ++m) {
        if ((m & 1) == 0) xb = xp ? lb_ldca_u4(xp + (m >> 1)) : make_uint4(0u, 0u, 0u, 0u);
        unsigned A[4];
        lno_decode_a4<KB>(w, q0, q1, m, s_lut, A);
        lacc.step(A, (m & 1) ? make_uint2(xb.z, xb.w) : make_uint2(xb.x, xb.y), tig, ng);
      }
      continue;
    }
#else
    const uint4* xp = (gi < ng) ? reinterpret_cast<const uint4*>(
        qx + static_cast<size_t>(my_row_x) * 512 + bi * 256 + 64 * tig) : nullptr;
    uint4 xb = make_uint4(0u, 0u, 0u, 0u);

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      if ((m & 1) == 0) xb = xp ? lb_ldca_u4(xp + (m >> 1)) : make_uint4(0u, 0u, 0u, 0u);
      unsigned A[4];
      lno_decode_a4<KB>(w, q0, q1, m, s_lut, A);
      lno_mma_s8(d, A, (m & 1) ? make_uint2(xb.z, xb.w) : make_uint2(xb.x, xb.y));
    }
#endif
  }

#if !Q4_HAS_SM80
  if (ng == 1) {
    d[0] += __shfl_xor_sync(0xffffffffu, d[0], 1);
    d[0] += __shfl_xor_sync(0xffffffffu, d[0], 2);
    d[2] += __shfl_xor_sync(0xffffffffu, d[2], 1);
    d[2] += __shfl_xor_sync(0xffffffffu, d[2], 2);
  } else {
    lacc.finalize(d, tig);
  }
#endif

  const int p0 = 2 * tig;
  const int p1 = p0 + 1;
  pacc[0] = pacc[1] = pacc[2] = pacc[3] = 0.0f;
  if (p0 < ng) {
    const float a0 = lb_ldca_f32(alpha + my_row_p0);
    pacc[0] = __fmul_rn(a0, static_cast<float>(d[0]));
    pacc[2] = __fmul_rn(a0, static_cast<float>(d[2]));
  }
  if (p1 < ng) {
    const float a1 = lb_ldca_f32(alpha + my_row_p1);
    pacc[1] = __fmul_rn(a1, static_cast<float>(d[1]));
    pacc[3] = __fmul_rn(a1, static_cast<float>(d[3]));
  }
}

// ---- Direct Zero-Tail W2 for M=2..32 (6 CTAs/SM -> Full Upfront Prefetch, Zero-IMAD Funnel Decode, Tail PDL!) ----
template <int K_MOE, int K_SH, int UW, bool UsePDL, bool EvictM8 = false>
#if defined(YSKN_HIP_RDNA4)
__global__ void __launch_bounds__(UW * 32, 2)
#else
__global__ void __launch_bounds__(UW * 32, Q4_HAS_SM80 ? ((UW == 8) ? 3 : ((UW == 2) ? 10 : 6)) : ((UW == 8) ? 2 : ((UW == 2) ? 8 : 4)))
#endif
k_q4_moe_lnord_w2_direct(
    const uint4* __restrict__ lno_all, const uint4* const* __restrict__ eptr,
    const uint16_t* __restrict__ lut8_all, int lut_stride,
    const float* __restrict__ tau_all,
    const uint4* __restrict__ sh_lno, const uint16_t* __restrict__ sh_lut8,
    const float* __restrict__ sh_tau, const float* sh_g,
    const float* ew,
    const int32_t* gcount, const int32_t* gexp, const int32_t* goff, const int32_t* gpairs,
    const int8_t* qx, const float* alpha,
    float* __restrict__ out, int T, int K_top) {
  constexpr int THRS     = UW * 32;
  constexpr int WPE      = 128 / UW;
  constexpr int SH_WORKS = (K_SH > 0) ? WPE : 0;
  (void)K_top;

  __shared__ __align__(16) uint16_t s_lut[4096];

  const int bid  = static_cast<int>(blockIdx.x);
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gi   = lane >> 2;
  const int tig  = lane & 3;

  // 1) Dedicated Shared Expert CTAs at bid = 0 .. SH_WORKS-1 (L2-retained, early PDL!)
  if constexpr (K_SH > 0) {
    if (bid < SH_WORKS) {
      constexpr int NU_S = K_SH / 2;
      for (int i = tid; i < 512; i += THRS) {
        reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(sh_lut8) + i);
      }
      const int sh_tile = bid * UW + warp;
      const uint4* sp_sh = sh_lno + static_cast<size_t>(sh_tile) * 2 * NU_S * 32 + lane;
      uint4 nx_sh[NU_S];
      #pragma unroll
      for (int u = 0; u < NU_S; ++u) nx_sh[u] = lno_ld_u4<false>(sp_sh + 32 * u);
      __syncthreads();
      if constexpr (UsePDL) lb_pdl_wait();

      const int n0 = sh_tile * 16 + gi;
      const int n1 = n0 + 8;
      const float t0 = __ldg(sh_tau + n0);
      const float t1 = __ldg(sh_tau + n1);
      for (int t0_i = 0; t0_i < T; t0_i += 8) {
        const int mt = min(8, T - t0_i);
        const float l_ew = (lane < mt) ? lb_ldca_f32(sh_g + t0_i + lane) : 0.0f;
        const int p0 = 2 * tig, p1 = p0 + 1;
        const int my_row_x  = (gi < mt) ? ((t0_i + gi) * 9 + 8) : 0;
        const int my_row_p0 = (p0 < mt) ? ((t0_i + p0) * 9 + 8) : 0;
        const int my_row_p1 = (p1 < mt) ? ((t0_i + p1) * 9 + 8) : 0;
        const float m0 = __shfl_sync(0xffffffffu, l_ew, p0);
        const float m1 = __shfl_sync(0xffffffffu, l_ew, p1);
        float pacc[4];
        lno_tile_mt8_w2_1g<K_SH, false>(sp_sh, nx_sh, s_lut, qx, alpha, my_row_x, my_row_p0, my_row_p1, mt, pacc);
        if (p0 < mt) {
          float* dst = out + static_cast<size_t>(my_row_p0) * 2048;
          dst[n0] = __fmul_rn(pacc[0], __fmul_rn(t0, m0));
          dst[n1] = __fmul_rn(pacc[2], __fmul_rn(t1, m0));
        }
        if (p1 < mt) {
          float* dst = out + static_cast<size_t>(my_row_p1) * 2048;
          dst[n0] = __fmul_rn(pacc[1], __fmul_rn(t0, m1));
          dst[n1] = __fmul_rn(pacc[3], __fmul_rn(t1, m1));
        }
        if (t0_i + 8 < T) {
          #pragma unroll
          for (int u = 0; u < NU_S; ++u) nx_sh[u] = lno_ld_u4<false>(sp_sh + 32 * u);
        }
      }
      return;
    }
  }

  // 2) Pre-wait early exit (gcount/gexp written 2 kernels ago -> L2-coherent ldcg!) + 100% pre-wait s_lut & bi=0 prefetch!
  const int rw = bid - SH_WORKS;
  const int n_u = UsePDL ? lb_ldcg_i32(gcount) : lb_ldca_i32(gcount);
  const int routed_work = n_u * WPE;
  if (rw >= routed_work) return;

  constexpr int NU = K_MOE / 2;
  const size_t e_stride = 128ull * 2 * NU * 32;
  const int ue   = rw / WPE;
  const int tile = (rw & (WPE - 1)) * UW + warp;
  const int e    = UsePDL ? lb_ldcg_i32(gexp + ue) : lb_ldca_i32(gexp + ue);
  const uint16_t* lut_src = (lut_stride == 0) ? lut8_all : (lut8_all + static_cast<size_t>(e) * lut_stride);
  for (int i = tid; i < 512; i += THRS) {
    reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut_src) + i);
  }
#if defined(YSKN_HIP_RDNA4)
  __syncthreads();
  const int pb = lb_ldca_i32(goff + ue);
  const int pe = lb_ldca_i32(goff + ue + 1);
  const float* tau_e = tau_all + static_cast<size_t>(e) * 2048;
  const uint4* sp_blk = ((eptr != nullptr) ? eptr[e] : (lno_all + static_cast<size_t>(e) * e_stride)) + static_cast<size_t>(tile) * 2 * NU * 32;

  constexpr int G_STEP = (K_MOE == 8) ? 16 : 8;
  for (int g0 = pb; g0 < pe; g0 += G_STEP) {
    const int ng = min(G_STEP, pe - g0);
    if (ng == 1) {
      const int pr  = lb_ldca_i32(gpairs + g0);
      const int tok = pr / K_top;
      const int sl  = (K_SH > 0) ? (tok * 9 + (pr - tok * K_top)) : pr;
      const float m0 = lb_ldca_f32(ew + pr);
      float pacc0, pacc2;
      lno_tile_m1_dp4a_hip<K_MOE>(sp_blk + lane, s_lut, qx, alpha, sl, 512, 1, 1, 0, pacc0, pacc2);
      if (tig == 0) {
        const int n0 = tile * 16 + gi;
        const int n1 = n0 + 8;
        float* dst = out + static_cast<size_t>(sl) * 2048;
        dst[n0] = __fmul_rn(pacc0, __fmul_rn(__ldg(tau_e + n0), m0));
        dst[n1] = __fmul_rn(pacc2, __fmul_rn(__ldg(tau_e + n1), m0));
      }
    } else if constexpr (K_MOE == 8) {
      int l_sl = 0;
      float l_ew = 0.0f;
      if (lane < ng) {
        const int pr  = lb_ldca_i32(gpairs + g0 + lane);
        const int tok = pr / K_top;
        l_sl = (K_SH > 0) ? (tok * 9 + (pr - tok * K_top)) : pr;
        l_ew = lb_ldca_f32(ew + pr);
      }
      const int c = lane & 15;
      const int h = lane >> 4;
      const int   my_sl_c = __shfl_sync(0xffffffffu, l_sl, c);
      const float my_ew_c = __shfl_sync(0xffffffffu, l_ew, c);
      float pacc8[8];
      lno_tile_mt8_wmma8_hip(sp_blk, s_lut, qx, alpha, my_sl_c, ng, 512, 1, 1, 0, pacc8);
      if (c < ng) {
        const float4* tp4 = reinterpret_cast<const float4*>(tau_e + tile * 16 + 8 * h);
        const float4 t0 = __ldg(tp4 + 0), t1 = __ldg(tp4 + 1);
        float4* dst4 = reinterpret_cast<float4*>(out + static_cast<size_t>(my_sl_c) * 2048 + tile * 16 + 8 * h);
        dst4[0] = make_float4(__fmul_rn(pacc8[0], __fmul_rn(t0.x, my_ew_c)),
                              __fmul_rn(pacc8[1], __fmul_rn(t0.y, my_ew_c)),
                              __fmul_rn(pacc8[2], __fmul_rn(t0.z, my_ew_c)),
                              __fmul_rn(pacc8[3], __fmul_rn(t0.w, my_ew_c)));
        dst4[1] = make_float4(__fmul_rn(pacc8[4], __fmul_rn(t1.x, my_ew_c)),
                              __fmul_rn(pacc8[5], __fmul_rn(t1.y, my_ew_c)),
                              __fmul_rn(pacc8[6], __fmul_rn(t1.z, my_ew_c)),
                              __fmul_rn(pacc8[7], __fmul_rn(t1.w, my_ew_c)));
      }
    } else {
      const uint4* sp = sp_blk + lane;
      uint4 nx[NU];
      #pragma unroll
      for (int u = 0; u < NU; ++u) nx[u] = lno_ldcs_u4(sp + 32 * u);
      const int p0 = 2 * tig, p1 = p0 + 1;
      int l_sl = 0;
      float l_ew = 0.0f;
      if (lane < ng) {
        const int pr  = lb_ldca_i32(gpairs + g0 + lane);
        const int tok = pr / K_top;
        l_sl = (K_SH > 0) ? (tok * 9 + (pr - tok * K_top)) : pr;
        l_ew = lb_ldca_f32(ew + pr);
      }
      const int my_row_x  = __shfl_sync(0xffffffffu, l_sl, gi);
      const int my_row_p0 = __shfl_sync(0xffffffffu, l_sl, p0);
      const int my_row_p1 = __shfl_sync(0xffffffffu, l_sl, p1);
      const float m0      = __shfl_sync(0xffffffffu, l_ew, p0);
      const float m1      = __shfl_sync(0xffffffffu, l_ew, p1);
      float pacc[4];
      lno_tile_mt8_w2_1g<K_MOE>(sp, nx, s_lut, qx, alpha, my_row_x, my_row_p0, my_row_p1, ng, pacc);
      const int n0 = tile * 16 + gi;
      const int n1 = n0 + 8;
      const float t0 = __ldg(tau_e + n0);
      const float t1 = __ldg(tau_e + n1);
      if (p0 < ng) {
        float* dst = out + static_cast<size_t>(my_row_p0) * 2048;
        dst[n0] = __fmul_rn(pacc[0], __fmul_rn(t0, m0));
        dst[n1] = __fmul_rn(pacc[2], __fmul_rn(t1, m0));
      }
      if (p1 < ng) {
        float* dst = out + static_cast<size_t>(my_row_p1) * 2048;
        dst[n0] = __fmul_rn(pacc[1], __fmul_rn(t0, m1));
        dst[n1] = __fmul_rn(pacc[3], __fmul_rn(t1, m1));
      }
    }
  }
#else
  const uint4* sp = ((eptr != nullptr) ? eptr[e] : (lno_all + static_cast<size_t>(e) * e_stride)) + static_cast<size_t>(tile) * 2 * NU * 32 + lane;
  uint4 nx[NU];
  #pragma unroll
  for (int u = 0; u < NU; ++u) nx[u] = lno_ld_u4<EvictM8>(sp + 32 * u);
  __syncthreads();
  if constexpr (UsePDL) lb_pdl_wait();

  const int pb = lb_ldca_i32(goff + ue);
  const int pe = lb_ldca_i32(goff + ue + 1);
  const int n0 = tile * 16 + gi;
  const int n1 = n0 + 8;
  const float* tau_e = tau_all + static_cast<size_t>(e) * 2048;
  const float t0 = __ldg(tau_e + n0);
  const float t1 = __ldg(tau_e + n1);

  for (int g0 = pb; g0 < pe; g0 += 8) {
    const int ng = min(8, pe - g0);
    const int p0 = 2 * tig, p1 = p0 + 1;
    int my_row_x, my_row_p0, my_row_p1;
    float m0, m1;
    if (ng == 1) {
      const int pr  = lb_ldca_i32(gpairs + g0);
      const int tok = pr >> 3;
      const int sl  = (K_SH > 0) ? (tok * 9 + (pr & 7)) : pr;
      my_row_x = my_row_p0 = my_row_p1 = sl;
      m0 = m1 = lb_ldca_f32(ew + pr);
    } else {
      int l_sl = 0;
      float l_ew = 0.0f;
      if (lane < ng) {
        const int pr  = lb_ldca_i32(gpairs + g0 + lane);
        const int tok = pr >> 3;
        l_sl = (K_SH > 0) ? (tok * 9 + (pr & 7)) : pr;
        l_ew = lb_ldca_f32(ew + pr);
      }
      my_row_x  = __shfl_sync(0xffffffffu, l_sl, gi);
      my_row_p0 = __shfl_sync(0xffffffffu, l_sl, p0);
      my_row_p1 = __shfl_sync(0xffffffffu, l_sl, p1);
      m0        = __shfl_sync(0xffffffffu, l_ew, p0);
      m1        = __shfl_sync(0xffffffffu, l_ew, p1);
    }

    float pacc[4];
    lno_tile_mt8_w2_1g<K_MOE, EvictM8>(sp, nx, s_lut, qx, alpha, my_row_x, my_row_p0, my_row_p1, ng, pacc);

    if constexpr (UsePDL) {
      if (rw == routed_work - 1 && g0 + 8 >= pe) lb_pdl_trigger();
    }

    if (p0 < ng) {
      float* dst = out + static_cast<size_t>(my_row_p0) * 2048;
      dst[n0] = __fmul_rn(pacc[0], __fmul_rn(t0, m0));
      dst[n1] = __fmul_rn(pacc[2], __fmul_rn(t1, m0));
    }
    if (p1 < ng) {
      float* dst = out + static_cast<size_t>(my_row_p1) * 2048;
      dst[n0] = __fmul_rn(pacc[1], __fmul_rn(t0, m1));
      dst[n1] = __fmul_rn(pacc[3], __fmul_rn(t1, m1));
    }
    if (g0 + 8 < pe) {
      #pragma unroll
      for (int u = 0; u < NU; ++u) nx[u] = lno_ld_u4<EvictM8>(sp + 32 * u);
    }
  }
#endif
}

#if Q4_IS_HIP
#define LNO_SET_MAX_SMEM(fn) do { (void)(fn); } while (0)
#else
#define LNO_SET_MAX_SMEM(fn) do { \
  static bool lno_smem_done_ = false; \
  if (!lno_smem_done_) { \
    cudaFuncSetAttribute(reinterpret_cast<const void*>(fn), \
                         cudaFuncAttributePreferredSharedMemoryCarveout, \
                         cudaSharedmemCarveoutMaxShared); \
    lno_smem_done_ = true; \
  } \
} while (0)
#endif

template <int N_SLOTS, bool UsePDL>
inline void launch_combine_hc_norm_dispatch(
    const float* d_pair_out, const int8_t* sg_out_w2, const Q4MoeLnordHcDesc* hc, int T, cudaStream_t s) {
  if (hc->ev_sh_ready != nullptr) {
    cudaStreamWaitEvent(s, hc->ev_sh_ready, 0);
  }
  const bool need_q8 = (hc->Hn_qx_next != nullptr && hc->Hn_xsc_next != nullptr);
  if constexpr (UsePDL) {
    if (need_q8) {
      LNO_SET_MAX_SMEM((k_q4_moe_lnord_combine_hc_norm<N_SLOTS, true, true>));
      lb_launch_pdl<16>(dim3(T), dim3(512), 0, s,
                        k_q4_moe_lnord_combine_hc_norm<N_SLOTS, true, true>,
                        d_pair_out, sg_out_w2, hc->sh_out_unrot, hc->sh_g_unrot,
                        hc->H, hc->inj4, hc->next_w1p,
                        hc->Hn_next, hc->Hn_h_next, hc->Hn_qx_next, hc->Hn_xsc_next, hc->eps);
    } else {
      LNO_SET_MAX_SMEM((k_q4_moe_lnord_combine_hc_norm<N_SLOTS, false, true>));
      lb_launch_pdl<16>(dim3(T), dim3(512), 0, s,
                        k_q4_moe_lnord_combine_hc_norm<N_SLOTS, false, true>,
                        d_pair_out, sg_out_w2, hc->sh_out_unrot, hc->sh_g_unrot,
                        hc->H, hc->inj4, hc->next_w1p,
                        hc->Hn_next, hc->Hn_h_next, hc->Hn_qx_next, hc->Hn_xsc_next, hc->eps);
    }
  } else {
    if (need_q8) {
      LNO_SET_MAX_SMEM((k_q4_moe_lnord_combine_hc_norm<N_SLOTS, true, false>));
      k_q4_moe_lnord_combine_hc_norm<N_SLOTS, true, false><<<T, 512, 0, s>>>(
          d_pair_out, sg_out_w2, hc->sh_out_unrot, hc->sh_g_unrot,
          hc->H, hc->inj4, hc->next_w1p,
          hc->Hn_next, hc->Hn_h_next, hc->Hn_qx_next, hc->Hn_xsc_next, hc->eps);
    } else {
      LNO_SET_MAX_SMEM((k_q4_moe_lnord_combine_hc_norm<N_SLOTS, false, false>));
      k_q4_moe_lnord_combine_hc_norm<N_SLOTS, false, false><<<T, 512, 0, s>>>(
          d_pair_out, sg_out_w2, hc->sh_out_unrot, hc->sh_g_unrot,
          hc->H, hc->inj4, hc->next_w1p,
          hc->Hn_next, hc->Hn_h_next, hc->Hn_qx_next, hc->Hn_xsc_next, hc->eps);
    }
  }
}

template <int K_W13, int K_SH, bool UsePDL>
inline void launch_lnord_w13_m1_impl(
    const Q4MoeLnordWeights& W,
    const uint4* sh_gu_lno, const uint16_t* sh_gu_lut, const float* sh_gu_tau,
    const uint32_t* d_eid, Q4MoeLnordWorkspace& ws, int ctas_1w, cudaStream_t s) {
  if constexpr (UsePDL) {
    LNO_SET_MAX_SMEM((k_q4_moe_lnord_w13_m1_1w<K_W13, K_SH, true>));
    lb_launch_pdl<16>(dim3(ctas_1w), dim3(256), 0, s,
                      k_q4_moe_lnord_w13_m1_1w<K_W13, K_SH, true>,
                      W.w13_lno, W.w13_eptr, W.w13_lut8, W.w13_lut_stride, W.w13_tau,
                      sh_gu_lno, sh_gu_lut, sh_gu_tau, d_eid, ws.d_qx_in, ws.d_alpha_in, ws.d_gu_rot);
  } else {
    k_q4_moe_lnord_w13_m1_1w<K_W13, K_SH, false><<<ctas_1w, 256, 0, s>>>(
        W.w13_lno, W.w13_eptr, W.w13_lut8, W.w13_lut_stride, W.w13_tau,
        sh_gu_lno, sh_gu_lut, sh_gu_tau, d_eid, ws.d_qx_in, ws.d_alpha_in, ws.d_gu_rot);
  }
}

template <int K_SH, bool UsePDL>
inline void launch_lnord_w13_m1(
    int k_w13, const Q4MoeLnordWeights& W,
    const uint4* sh_gu_lno, const uint16_t* sh_gu_lut, const float* sh_gu_tau,
    const uint32_t* d_eid, Q4MoeLnordWorkspace& ws, int ctas_1w, cudaStream_t s) {
  switch (k_w13) {
    case 8: launch_lnord_w13_m1_impl<8, K_SH, UsePDL>(W, sh_gu_lno, sh_gu_lut, sh_gu_tau, d_eid, ws, ctas_1w, s); break;
    case 6: launch_lnord_w13_m1_impl<6, K_SH, UsePDL>(W, sh_gu_lno, sh_gu_lut, sh_gu_tau, d_eid, ws, ctas_1w, s); break;
    case 4: launch_lnord_w13_m1_impl<4, K_SH, UsePDL>(W, sh_gu_lno, sh_gu_lut, sh_gu_tau, d_eid, ws, ctas_1w, s); break;
    default: throw std::runtime_error("launch_lnord_w13_m1: K_w13 must be 4, 6, or 8");
  }
}

template <int K_W2, int K_SH, bool UsePDL>
inline void launch_lnord_w2_m1_impl(
    const Q4MoeLnordWeights& W,
    const uint4* sh_dn_lno, const uint16_t* sh_dn_lut, const float* sh_dn_tau, const float* sh_g,
    const uint32_t* d_eid, const float* d_ew, Q4MoeLnordWorkspace& ws, int ctas_1w, cudaStream_t s) {
  if constexpr (UsePDL) {
    LNO_SET_MAX_SMEM((k_q4_moe_lnord_w2_m1_1w<K_W2, K_SH, true>));
    lb_launch_pdl<16>(dim3(ctas_1w), dim3(256), 0, s,
                      k_q4_moe_lnord_w2_m1_1w<K_W2, K_SH, true>,
                      W.w2_lno, W.w2_eptr, W.w2_lut8, W.w2_lut_stride, W.w2_tau,
                      sh_dn_lno, sh_dn_lut, sh_dn_tau, sh_g, d_eid, d_ew, ws.d_qx_act, ws.d_alpha_act, ws.d_pair_out);
  } else {
    k_q4_moe_lnord_w2_m1_1w<K_W2, K_SH, false><<<ctas_1w, 256, 0, s>>>(
        W.w2_lno, W.w2_eptr, W.w2_lut8, W.w2_lut_stride, W.w2_tau,
        sh_dn_lno, sh_dn_lut, sh_dn_tau, sh_g, d_eid, d_ew, ws.d_qx_act, ws.d_alpha_act, ws.d_pair_out);
  }
}

template <int K_SH, bool UsePDL>
inline void launch_lnord_w2_m1(
    int k_w2, const Q4MoeLnordWeights& W,
    const uint4* sh_dn_lno, const uint16_t* sh_dn_lut, const float* sh_dn_tau, const float* sh_g,
    const uint32_t* d_eid, const float* d_ew, Q4MoeLnordWorkspace& ws, int ctas_1w, cudaStream_t s) {
  switch (k_w2) {
    case 8: launch_lnord_w2_m1_impl<8, K_SH, UsePDL>(W, sh_dn_lno, sh_dn_lut, sh_dn_tau, sh_g, d_eid, d_ew, ws, ctas_1w, s); break;
    case 6: launch_lnord_w2_m1_impl<6, K_SH, UsePDL>(W, sh_dn_lno, sh_dn_lut, sh_dn_tau, sh_g, d_eid, d_ew, ws, ctas_1w, s); break;
    case 4: launch_lnord_w2_m1_impl<4, K_SH, UsePDL>(W, sh_dn_lno, sh_dn_lut, sh_dn_tau, sh_g, d_eid, d_ew, ws, ctas_1w, s); break;
    default: throw std::runtime_error("launch_lnord_w2_m1: K_w2 must be 4, 6, or 8");
  }
}

template <int K_W13, int K_SH, bool UsePDL, bool EvictM8>
inline void launch_lnord_w13_direct_impl(
    const Q4MoeLnordWeights& W,
    const uint4* sh_gu_lno, const uint16_t* sh_gu_lut, const float* sh_gu_tau,
    Q4MoeLnordWorkspace& ws, int g_dir, int T, int K_top, cudaStream_t s) {
  LNO_SET_MAX_SMEM((k_q4_moe_lnord_w13_direct_ks2<K_W13, K_SH, 2, UsePDL, EvictM8>));
  if constexpr (UsePDL) {
    lb_launch_pdl<16>(dim3(g_dir), dim3(128), 0, s,
                      k_q4_moe_lnord_w13_direct_ks2<K_W13, K_SH, 2, true, EvictM8>,
                      W.w13_lno, W.w13_eptr_mt, W.w13_lut8, W.w13_lut_stride, W.w13_tau,
                      sh_gu_lno, sh_gu_lut, sh_gu_tau,
                      ws.d_gcount, ws.d_gexp, ws.d_goff, ws.d_gpairs,
                      ws.d_qx_in, ws.d_alpha_in, ws.d_gu_rot, T, K_top);
  } else {
#if defined(YSKN_HIP_RDNA4)
    // RDNA 4: 4 tiles x 2 K-splits per 256-thread CTA (half the CTAs of the UW=2 grid).
    k_q4_moe_lnord_w13_direct_ks2<K_W13, K_SH, 4, false, EvictM8><<<g_dir / 2, 256, 0, s>>>(
        W.w13_lno, W.w13_eptr_mt, W.w13_lut8, W.w13_lut_stride, W.w13_tau,
        sh_gu_lno, sh_gu_lut, sh_gu_tau,
        ws.d_gcount, ws.d_gexp, ws.d_goff, ws.d_gpairs,
        ws.d_qx_in, ws.d_alpha_in, ws.d_gu_rot, T, K_top);
    return;
#endif
    k_q4_moe_lnord_w13_direct_ks2<K_W13, K_SH, 2, false, EvictM8><<<g_dir, 128, 0, s>>>(
        W.w13_lno, W.w13_eptr_mt, W.w13_lut8, W.w13_lut_stride, W.w13_tau,
        sh_gu_lno, sh_gu_lut, sh_gu_tau,
        ws.d_gcount, ws.d_gexp, ws.d_goff, ws.d_gpairs,
        ws.d_qx_in, ws.d_alpha_in, ws.d_gu_rot, T, K_top);
  }
}

template <int K_SH, bool UsePDL>
inline void launch_lnord_w13_direct(
    int k_w13, bool evict_m8, const Q4MoeLnordWeights& W,
    const uint4* sh_gu_lno, const uint16_t* sh_gu_lut, const float* sh_gu_tau,
    Q4MoeLnordWorkspace& ws, int g_dir, int T, int K_top, cudaStream_t s) {
  if constexpr (UsePDL) {
    if (evict_m8) {
      switch (k_w13) {
        case 8: launch_lnord_w13_direct_impl<8, K_SH, true, true>(W, sh_gu_lno, sh_gu_lut, sh_gu_tau, ws, g_dir, T, K_top, s); return;
        case 6: launch_lnord_w13_direct_impl<6, K_SH, true, true>(W, sh_gu_lno, sh_gu_lut, sh_gu_tau, ws, g_dir, T, K_top, s); return;
        case 4: launch_lnord_w13_direct_impl<4, K_SH, true, true>(W, sh_gu_lno, sh_gu_lut, sh_gu_tau, ws, g_dir, T, K_top, s); return;
        default: throw std::runtime_error("launch_lnord_w13_direct: K_w13 must be 4, 6, or 8");
      }
    }
  }
  switch (k_w13) {
    case 8: launch_lnord_w13_direct_impl<8, K_SH, UsePDL, false>(W, sh_gu_lno, sh_gu_lut, sh_gu_tau, ws, g_dir, T, K_top, s); break;
    case 6: launch_lnord_w13_direct_impl<6, K_SH, UsePDL, false>(W, sh_gu_lno, sh_gu_lut, sh_gu_tau, ws, g_dir, T, K_top, s); break;
    case 4: launch_lnord_w13_direct_impl<4, K_SH, UsePDL, false>(W, sh_gu_lno, sh_gu_lut, sh_gu_tau, ws, g_dir, T, K_top, s); break;
    default: throw std::runtime_error("launch_lnord_w13_direct: K_w13 must be 4, 6, or 8");
  }
}

template <int K_W2, int K_SH, bool UsePDL, bool EvictM8>
inline void launch_lnord_w2_direct_impl(
    const Q4MoeLnordWeights& W,
    const uint4* sh_dn_lno, const uint16_t* sh_dn_lut, const float* sh_dn_tau, const float* sh_g,
    const float* d_ew, Q4MoeLnordWorkspace& ws, int g_dir, int T, int K_top, cudaStream_t s) {
  LNO_SET_MAX_SMEM((k_q4_moe_lnord_w2_direct<K_W2, K_SH, 4, UsePDL, EvictM8>));
  if constexpr (UsePDL) {
    lb_launch_pdl<16>(dim3(g_dir), dim3(128), 0, s,
                      k_q4_moe_lnord_w2_direct<K_W2, K_SH, 4, true, EvictM8>,
                      W.w2_lno, W.w2_eptr_mt, W.w2_lut8, W.w2_lut_stride, W.w2_tau,
                      sh_dn_lno, sh_dn_lut, sh_dn_tau, sh_g, d_ew,
                      ws.d_gcount, ws.d_gexp, ws.d_goff, ws.d_gpairs,
                      ws.d_qx_act, ws.d_alpha_act, ws.d_pair_out, T, K_top);
  } else {
#if defined(YSKN_HIP_RDNA4)
    // RDNA 4: 8 tiles per 256-thread CTA (half the CTAs of the UW=4 grid).
    k_q4_moe_lnord_w2_direct<K_W2, K_SH, 8, false, EvictM8><<<g_dir / 2, 256, 0, s>>>(
        W.w2_lno, W.w2_eptr_mt, W.w2_lut8, W.w2_lut_stride, W.w2_tau,
        sh_dn_lno, sh_dn_lut, sh_dn_tau, sh_g, d_ew,
        ws.d_gcount, ws.d_gexp, ws.d_goff, ws.d_gpairs,
        ws.d_qx_act, ws.d_alpha_act, ws.d_pair_out, T, K_top);
    return;
#endif
    k_q4_moe_lnord_w2_direct<K_W2, K_SH, 4, false, EvictM8><<<g_dir, 128, 0, s>>>(
        W.w2_lno, W.w2_eptr_mt, W.w2_lut8, W.w2_lut_stride, W.w2_tau,
        sh_dn_lno, sh_dn_lut, sh_dn_tau, sh_g, d_ew,
        ws.d_gcount, ws.d_gexp, ws.d_goff, ws.d_gpairs,
        ws.d_qx_act, ws.d_alpha_act, ws.d_pair_out, T, K_top);
  }
}

template <int K_SH, bool UsePDL>
inline void launch_lnord_w2_direct(
    int k_w2, bool evict_m8, const Q4MoeLnordWeights& W,
    const uint4* sh_dn_lno, const uint16_t* sh_dn_lut, const float* sh_dn_tau, const float* sh_g,
    const float* d_ew, Q4MoeLnordWorkspace& ws, int g_dir, int T, int K_top, cudaStream_t s) {
  if constexpr (UsePDL) {
    if (evict_m8) {
      switch (k_w2) {
        case 8: launch_lnord_w2_direct_impl<8, K_SH, true, true>(W, sh_dn_lno, sh_dn_lut, sh_dn_tau, sh_g, d_ew, ws, g_dir, T, K_top, s); return;
        case 6: launch_lnord_w2_direct_impl<6, K_SH, true, true>(W, sh_dn_lno, sh_dn_lut, sh_dn_tau, sh_g, d_ew, ws, g_dir, T, K_top, s); return;
        case 4: launch_lnord_w2_direct_impl<4, K_SH, true, true>(W, sh_dn_lno, sh_dn_lut, sh_dn_tau, sh_g, d_ew, ws, g_dir, T, K_top, s); return;
        default: throw std::runtime_error("launch_lnord_w2_direct: K_w2 must be 4, 6, or 8");
      }
    }
  }
  switch (k_w2) {
    case 8: launch_lnord_w2_direct_impl<8, K_SH, UsePDL, false>(W, sh_dn_lno, sh_dn_lut, sh_dn_tau, sh_g, d_ew, ws, g_dir, T, K_top, s); break;
    case 6: launch_lnord_w2_direct_impl<6, K_SH, UsePDL, false>(W, sh_dn_lno, sh_dn_lut, sh_dn_tau, sh_g, d_ew, ws, g_dir, T, K_top, s); break;
    case 4: launch_lnord_w2_direct_impl<4, K_SH, UsePDL, false>(W, sh_dn_lno, sh_dn_lut, sh_dn_tau, sh_g, d_ew, ws, g_dir, T, K_top, s); break;
    default: throw std::runtime_error("launch_lnord_w2_direct: K_w2 must be 4, 6, or 8");
  }
}

#if !Q4_IS_HIP && !Q4_NO_PTX && !Q4_FORCE_SM70 && !defined(YSKN_HIP_RDNA4)
template <bool IsW2>
inline void launch_lnord_prefill_tile64(
    int k, const Q4MoeLnordWeights& W, const float* d_ew,
    int32_t* slice_meta, const int32_t* slice_e, const int32_t* slice_g0, const int32_t* slice_ng,
    Q4MoeLnordWorkspace& ws, cudaStream_t s) {
  const uint4* lno = IsW2 ? W.w2_lno : W.w13_lno;
  const uint4* const* eptr = IsW2 ? W.w2_eptr_mt : W.w13_eptr_mt;
  const uint16_t* lut = IsW2 ? W.w2_lut8 : W.w13_lut8;
  const int lut_stride = IsW2 ? W.w2_lut_stride : W.w13_lut_stride;
  const float* tau = IsW2 ? W.w2_tau : W.w13_tau;
  const int8_t* qx = IsW2 ? ws.d_qx_act : ws.d_qx_in;
  const float* alpha = IsW2 ? ws.d_alpha_act : ws.d_alpha_in;
  float* out = IsW2 ? ws.d_pair_out : ws.d_gu_rot;
  switch (k) {
    case 8:
      k_q4_moe_lnord_prefill_tile64<8, IsW2><<<680, 128, 0, s>>>(
          lno, eptr, lut, lut_stride, tau, d_ew, slice_meta, slice_e, slice_g0, slice_ng,
          ws.d_gpairs, qx, alpha, out);
      break;
    case 6:
      k_q4_moe_lnord_prefill_tile64<6, IsW2><<<680, 128, 0, s>>>(
          lno, eptr, lut, lut_stride, tau, d_ew, slice_meta, slice_e, slice_g0, slice_ng,
          ws.d_gpairs, qx, alpha, out);
      break;
    case 4:
      k_q4_moe_lnord_prefill_tile64<4, IsW2><<<680, 128, 0, s>>>(
          lno, eptr, lut, lut_stride, tau, d_ew, slice_meta, slice_e, slice_g0, slice_ng,
          ws.d_gpairs, qx, alpha, out);
      break;
    default:
      throw std::runtime_error("launch_lnord_prefill_tile64: K must be 4, 6, or 8");
  }
}
#endif

inline void launch_lnord_prefill_w13(
    int k_w13, const Q4MoeLnordWeights& W,
    int32_t* slice_meta, const int32_t* slice_e, const int32_t* slice_g0, const int32_t* slice_ng,
    Q4MoeLnordWorkspace& ws, int g_persist, int K_top, cudaStream_t s) {
  switch (k_w13) {
    case 8:
      k_q4_moe_lnord_prefill_w13<8><<<g_persist, 128, 0, s>>>(
          W.w13_lno, W.w13_eptr_mt, W.w13_lut8, W.w13_lut_stride, W.w13_tau,
          slice_meta, slice_e, slice_g0, slice_ng, ws.d_gpairs,
          ws.d_qx_in, ws.d_alpha_in, ws.d_gu_rot, K_top);
      break;
    case 6:
      k_q4_moe_lnord_prefill_w13<6><<<g_persist, 128, 0, s>>>(
          W.w13_lno, W.w13_eptr_mt, W.w13_lut8, W.w13_lut_stride, W.w13_tau,
          slice_meta, slice_e, slice_g0, slice_ng, ws.d_gpairs,
          ws.d_qx_in, ws.d_alpha_in, ws.d_gu_rot, K_top);
      break;
    case 4:
      k_q4_moe_lnord_prefill_w13<4><<<g_persist, 128, 0, s>>>(
          W.w13_lno, W.w13_eptr_mt, W.w13_lut8, W.w13_lut_stride, W.w13_tau,
          slice_meta, slice_e, slice_g0, slice_ng, ws.d_gpairs,
          ws.d_qx_in, ws.d_alpha_in, ws.d_gu_rot, K_top);
      break;
    default:
      throw std::runtime_error("launch_lnord_prefill_w13: K_w13 must be 4, 6, or 8");
  }
}

inline void launch_lnord_prefill_w2(
    int k_w2, const Q4MoeLnordWeights& W, const float* d_ew,
    int32_t* slice_meta, const int32_t* slice_e, const int32_t* slice_g0, const int32_t* slice_ng,
    Q4MoeLnordWorkspace& ws, int g_persist, cudaStream_t s) {
  switch (k_w2) {
    case 8:
      k_q4_moe_lnord_prefill_w2<8><<<g_persist, 128, 0, s>>>(
          W.w2_lno, W.w2_eptr_mt, W.w2_lut8, W.w2_lut_stride, W.w2_tau, d_ew,
          slice_meta, slice_e, slice_g0, slice_ng, ws.d_gpairs,
          ws.d_qx_act, ws.d_alpha_act, ws.d_pair_out);
      break;
    case 6:
      k_q4_moe_lnord_prefill_w2<6><<<g_persist, 128, 0, s>>>(
          W.w2_lno, W.w2_eptr_mt, W.w2_lut8, W.w2_lut_stride, W.w2_tau, d_ew,
          slice_meta, slice_e, slice_g0, slice_ng, ws.d_gpairs,
          ws.d_qx_act, ws.d_alpha_act, ws.d_pair_out);
      break;
    case 4:
      k_q4_moe_lnord_prefill_w2<4><<<g_persist, 128, 0, s>>>(
          W.w2_lno, W.w2_eptr_mt, W.w2_lut8, W.w2_lut_stride, W.w2_tau, d_ew,
          slice_meta, slice_e, slice_g0, slice_ng, ws.d_gpairs,
          ws.d_qx_act, ws.d_alpha_act, ws.d_pair_out);
      break;
    default:
      throw std::runtime_error("launch_lnord_prefill_w2: K_w2 must be 4, 6, or 8");
  }
}

template <int K_SH>
void dispatch_lnord_fused_sh(
    const float* x, const uint32_t* d_eid, const float* d_ew,
    const Q4MoeLnordWeights& W, int k_w13, int k_w2,
    const Q4MoeLnordShared* sh, const Q4MoeLnordHcDesc* hc,
    float* out_opt, int T, int K_top, bool pre_rotated_in,
    Q4MoeLnordWorkspace& ws, cudaStream_t s, bool pre_grouped) {
  constexpr bool HAS_SH = (K_SH > 0);
  constexpr int N_SLOTS = HAS_SH ? 9 : 8;
  const uint4* sh_gu_lno    = HAS_SH ? sh->gu_lno    : nullptr;
  const uint16_t* sh_gu_lut = HAS_SH ? sh->gu_lut8   : nullptr;
  const float* sh_gu_tau    = HAS_SH ? sh->gu_tau    : nullptr;
  const uint4* sh_dn_lno    = HAS_SH ? sh->down_lno  : nullptr;
  const uint16_t* sh_dn_lut = HAS_SH ? sh->down_lut8 : nullptr;
  const float* sh_dn_tau    = HAS_SH ? sh->down_tau  : nullptr;
  const float* sh_g         = HAS_SH ? sh->sh_g      : nullptr;

  if (T == 1) {
    const int ctas_1w = HAS_SH ? 144 : 128;
    const bool pdl16 = lb_pdl_enabled(16);
    if (pdl16) {
      if (!pre_rotated_in) {
        lb_launch_pdl<16>(dim3(1), dim3(128), 0, s, k_q4_lnord_rot_in_a8<true>,
                          x, W.sg_in_w13, ws.d_qx_in, ws.d_alpha_in);
      }
      launch_lnord_w13_m1<K_SH, true>(k_w13, W, sh_gu_lno, sh_gu_lut, sh_gu_tau, d_eid, ws, ctas_1w, s);
      lb_launch_pdl<16>(dim3(1), dim3(N_SLOTS * 32), 0, s,
                        k_q4_moe_lnord_swiglu_rot_m1<N_SLOTS, true>,
                        ws.d_gu_rot, W.sg_out_g, W.sg_out_u, W.sg_in_w2, ws.d_qx_act, ws.d_alpha_act);
      launch_lnord_w2_m1<K_SH, true>(k_w2, W, sh_dn_lno, sh_dn_lut, sh_dn_tau, sh_g, d_eid, d_ew, ws, ctas_1w, s);
      if (hc != nullptr) {
        launch_combine_hc_norm_dispatch<N_SLOTS, true>(ws.d_pair_out, W.sg_out_w2, hc, 1, s);
      } else {
        lb_launch_pdl<16>(dim3(1), dim3(128), 0, s,
                          k_q4_moe_lnord_combine_rot_out<true>,
                          ws.d_pair_out, W.sg_out_w2, out_opt);
      }
    } else {
      if (!pre_rotated_in) {
        k_q4_lnord_rot_in_a8<false><<<1, 128, 0, s>>>(x, W.sg_in_w13, ws.d_qx_in, ws.d_alpha_in);
      }
#if defined(YSKN_HIP_RDNA4)
      if constexpr (K_SH == 0) {
        if (k_w13 == 8 && k_w2 == 8) {
          const bool fuse_sh_q8 = (hc != nullptr && hc->sh_gu_wq != nullptr && hc->sh_down_wq != nullptr);
          const bool fuse_swiglu = (hc != nullptr && hc->arrived_hip != nullptr);
          const int g_m1 = fuse_sh_q8 ? 80 : 64;
          k_q4_moe_lnord_w13_shq8_m1_hip<<<g_m1, 256, 0, s>>>(
              W.w13_lno, W.w13_lut8, W.w13_lut_stride, W.w13_tau,
              d_eid, ws.d_qx_in, ws.d_alpha_in, ws.d_gu_rot,
              fuse_sh_q8 ? hc->sh_gu_wq : nullptr,
              fuse_sh_q8 ? hc->sh_gu_ws : nullptr,
              fuse_sh_q8 ? hc->sh_in_qx : nullptr,
              fuse_sh_q8 ? hc->sh_in_xsc : nullptr,
              fuse_sh_q8 ? hc->sh_act_qx : nullptr,
              fuse_sh_q8 ? hc->sh_act_xsc : nullptr,
              fuse_sh_q8 ? hc->sh_gu_contiguous : false,
              W.sg_out_g, W.sg_out_u, W.sg_in_w2, ws.d_qx_act, ws.d_alpha_act,
              fuse_swiglu ? hc->arrived_hip : nullptr);
          if (!fuse_swiglu) {
            k_q4_moe_lnord_swiglu_rot_2w<false><<<N_SLOTS, 64, 0, s>>>(
                ws.d_gu_rot, W.sg_out_g, W.sg_out_u, W.sg_in_w2, ws.d_qx_act, ws.d_alpha_act);
          }
          k_q4_moe_lnord_w2_shq8_m1_hip<<<g_m1, 256, 0, s>>>(
              W.w2_lno, W.w2_lut8, W.w2_lut_stride, W.w2_tau,
              d_eid, d_ew, ws.d_qx_act, ws.d_alpha_act, ws.d_pair_out,
              fuse_sh_q8 ? hc->sh_down_wq : nullptr,
              fuse_sh_q8 ? hc->sh_down_ws : nullptr,
              fuse_sh_q8 ? hc->sh_act_qx : nullptr,
              fuse_sh_q8 ? hc->sh_act_xsc : nullptr,
              fuse_sh_q8 ? hc->sh_out_dst : nullptr);
          if (hc != nullptr) {
            launch_combine_hc_norm_dispatch<N_SLOTS, false>(ws.d_pair_out, W.sg_out_w2, hc, 1, s);
          } else {
            k_q4_moe_lnord_combine_rot_out<false><<<1, 128, 0, s>>>(ws.d_pair_out, W.sg_out_w2, out_opt);
          }
          return;
        }
      }
#endif
      launch_lnord_w13_m1<K_SH, false>(k_w13, W, sh_gu_lno, sh_gu_lut, sh_gu_tau, d_eid, ws, ctas_1w, s);
#if defined(YSKN_HIP_RDNA4)
      k_q4_moe_lnord_swiglu_rot_2w<false><<<N_SLOTS, 64, 0, s>>>(
          ws.d_gu_rot, W.sg_out_g, W.sg_out_u, W.sg_in_w2, ws.d_qx_act, ws.d_alpha_act);
#else
      k_q4_moe_lnord_swiglu_rot_m1<N_SLOTS, false><<<1, N_SLOTS * 32, 0, s>>>(
          ws.d_gu_rot, W.sg_out_g, W.sg_out_u, W.sg_in_w2, ws.d_qx_act, ws.d_alpha_act);
#endif
      launch_lnord_w2_m1<K_SH, false>(k_w2, W, sh_dn_lno, sh_dn_lut, sh_dn_tau, sh_g, d_eid, d_ew, ws, ctas_1w, s);
      if (hc != nullptr) {
        launch_combine_hc_norm_dispatch<N_SLOTS, false>(ws.d_pair_out, W.sg_out_w2, hc, 1, s);
      } else {
        k_q4_moe_lnord_combine_rot_out<false><<<1, 128, 0, s>>>(ws.d_pair_out, W.sg_out_w2, out_opt);
      }
    }
    return;
  }

  const int n_pairs = T * K_top;
  const bool pdl16 = lb_pdl_enabled(16);
  const int n_slots_tot = T * N_SLOTS;
  const int max_u_m8 = std::min(W.E, n_pairs);
  const int g_dir = (HAS_SH ? 32 : 0) + max_u_m8 * 32;

  if (pdl16) {
    if (!pre_rotated_in) {
      lb_launch_pdl<16>(dim3(T), dim3(128), 0, s, k_q4_lnord_rot_in_a8<true>,
                        x, W.sg_in_w13, ws.d_qx_in, ws.d_alpha_in);
    }
    if (!pre_grouped) {
      lb_launch_pdl<16>(dim3(1), dim3(256), 0, s, k_lno_group_small<true>,
                        d_eid, n_pairs, ws.d_gcount, ws.d_gexp, ws.d_goff, ws.d_gpairs);
    }
    const bool evict_m8 = lno_evict_m8_enabled();
    launch_lnord_w13_direct<K_SH, true>(k_w13, evict_m8, W, sh_gu_lno, sh_gu_lut, sh_gu_tau, ws, g_dir, T, K_top, s);
    lb_launch_pdl<16>(dim3(n_slots_tot), dim3(64), 0, s,
                      k_q4_moe_lnord_swiglu_rot_2w<true>,
                      ws.d_gu_rot, W.sg_out_g, W.sg_out_u, W.sg_in_w2, ws.d_qx_act, ws.d_alpha_act);
    launch_lnord_w2_direct<K_SH, true>(k_w2, evict_m8, W, sh_dn_lno, sh_dn_lut, sh_dn_tau, sh_g, d_ew, ws, g_dir, T, K_top, s);
    if (hc != nullptr) {
      launch_combine_hc_norm_dispatch<N_SLOTS, true>(ws.d_pair_out, W.sg_out_w2, hc, T, s);
    } else {
      lb_launch_pdl<16>(dim3(T), dim3(128), 0, s,
                        k_q4_moe_lnord_combine_rot_out<true>,
                        ws.d_pair_out, W.sg_out_w2, out_opt);
    }
  } else {
    if (!pre_rotated_in) {
      k_q4_lnord_rot_in_a8<false><<<T, 128, 0, s>>>(x, W.sg_in_w13, ws.d_qx_in, ws.d_alpha_in);
    }
    if (!pre_grouped) {
      k_lno_group_small<false><<<1, 256, 0, s>>>(d_eid, n_pairs, ws.d_gcount, ws.d_gexp, ws.d_goff, ws.d_gpairs);
    }
    launch_lnord_w13_direct<K_SH, false>(k_w13, false, W, sh_gu_lno, sh_gu_lut, sh_gu_tau, ws, g_dir, T, K_top, s);
    k_q4_moe_lnord_swiglu_rot_2w<false><<<n_slots_tot, 64, 0, s>>>(
        ws.d_gu_rot, W.sg_out_g, W.sg_out_u, W.sg_in_w2, ws.d_qx_act, ws.d_alpha_act);
    launch_lnord_w2_direct<K_SH, false>(k_w2, false, W, sh_dn_lno, sh_dn_lut, sh_dn_tau, sh_g, d_ew, ws, g_dir, T, K_top, s);
    if (hc != nullptr) {
      launch_combine_hc_norm_dispatch<N_SLOTS, false>(ws.d_pair_out, W.sg_out_w2, hc, T, s);
    } else {
      k_q4_moe_lnord_combine_rot_out<false><<<T, 128, 0, s>>>(ws.d_pair_out, W.sg_out_w2, out_opt);
    }
  }
}

void dispatch_lnord_prefill(
    const float* x, const uint32_t* d_eid, const float* d_ew,
    const Q4MoeLnordWeights& W, int k_w13, int k_w2,
    float* out_opt, int T, int K_top, bool pre_rotated_in,
    Q4MoeLnordWorkspace& ws, cudaStream_t s) {
  const int n_pairs = T * K_top;
  if (!pre_rotated_in) {
    k_q4_lnord_rot_in_a8<false><<<T, 128, 0, s>>>(x, W.sg_in_w13, ws.d_qx_in, ws.d_alpha_in);
  }
  const size_t max_slices = static_cast<size_t>(Q4MoeLnordWorkspace::kE) +
                            (static_cast<size_t>(ws.max_T) * Q4MoeLnordWorkspace::kTopK + 31) / 32 + 16;
  int32_t* slice_meta = ws.d_cnt + Q4MoeLnordWorkspace::kE;
  int32_t* slice_e    = slice_meta + 4;
  int32_t* slice_g0   = slice_e + max_slices;
  int32_t* slice_ng   = slice_g0 + max_slices;

  cudaMemsetAsync(ws.d_cnt, 0, 256 * sizeof(int32_t), s);
  k_lno_group_hist<<<(n_pairs + 255) / 256, 256, 0, s>>>(d_eid, n_pairs, ws.d_cnt);
#if defined(YSKN_HIP_RDNA4)
  if (k_w13 == 8 && k_w2 == 8) {
    k_lno_group_scan_s64_hip<<<1, 256, 0, s>>>(ws.d_cnt, ws.d_gcount, ws.d_gexp, ws.d_goff, ws.d_wpos,
                                               slice_meta, slice_e, slice_g0, slice_ng);
    k_lno_group_scatter<<<(n_pairs + 255) / 256, 256, 0, s>>>(d_eid, n_pairs, ws.d_wpos, ws.d_gpairs);
    k_q4_moe_lnord_prefill_w13_s64_hip<<<160, 256, 0, s>>>(
        W.w13_lno, W.w13_lut8, W.w13_lut_stride, W.w13_tau,
        slice_meta, slice_e, slice_g0, slice_ng, ws.d_gpairs,
        ws.d_qx_in, ws.d_alpha_in, ws.d_gu_rot);
    if (T >= 512) {
      k_q4_moe_lnord_swiglu_rot_f4_hip<<<(n_pairs + 3) / 4, 128, 0, s>>>(
          ws.d_gu_rot, W.sg_out_g, W.sg_out_u, W.sg_in_w2, ws.d_qx_act, ws.d_alpha_act, n_pairs);
      __half* d_pair_out_h = reinterpret_cast<__half*>(ws.d_pair_out);
      k_q4_moe_lnord_prefill_w2_s64_f16_hip<<<192, 256, 0, s>>>(
          W.w2_lno, W.w2_lut8, W.w2_lut_stride, W.w2_tau, d_ew,
          slice_meta, slice_e, slice_g0, slice_ng, ws.d_gpairs,
          ws.d_qx_act, ws.d_alpha_act, d_pair_out_h);
      k_q4_moe_lnord_combine_rot_out_f16_hip<<<T, 128, 0, s>>>(d_pair_out_h, W.sg_out_w2, out_opt);
    } else {
      k_q4_moe_lnord_swiglu_rot<false><<<(n_pairs + 3) / 4, 128, 0, s>>>(
          ws.d_gu_rot, W.sg_out_g, W.sg_out_u, W.sg_in_w2, ws.d_qx_act, ws.d_alpha_act, n_pairs);
      k_q4_moe_lnord_prefill_w2_s64_hip<<<192, 256, 0, s>>>(
          W.w2_lno, W.w2_lut8, W.w2_lut_stride, W.w2_tau, d_ew,
          slice_meta, slice_e, slice_g0, slice_ng, ws.d_gpairs,
          ws.d_qx_act, ws.d_alpha_act, ws.d_pair_out);
      k_q4_moe_lnord_combine_rot_out<false><<<T, 128, 0, s>>>(ws.d_pair_out, W.sg_out_w2, out_opt);
    }
    return;
  }
#endif
#if !Q4_IS_HIP && !Q4_NO_PTX && !Q4_FORCE_SM70 && !defined(YSKN_HIP_RDNA4)
  if (lno_prefill_use_tile64(W.experts_in_host)) {
    // ceil(cnt/64) <= ceil(cnt/32): the existing three max_slices arrays remain sufficient.
    k_lno_group_scan_tile64<<<1, 256, 0, s>>>(ws.d_cnt, ws.d_gcount, ws.d_gexp, ws.d_goff, ws.d_wpos,
                                            slice_meta, slice_e, slice_g0, slice_ng);
    k_lno_group_scatter<<<(n_pairs + 255) / 256, 256, 0, s>>>(d_eid, n_pairs, ws.d_wpos, ws.d_gpairs);
    launch_lnord_prefill_tile64<false>(k_w13, W, nullptr, slice_meta, slice_e, slice_g0, slice_ng, ws, s);
    k_q4_moe_lnord_swiglu_rot<false><<<(n_pairs + 3) / 4, 128, 0, s>>>(
        ws.d_gu_rot, W.sg_out_g, W.sg_out_u, W.sg_in_w2, ws.d_qx_act, ws.d_alpha_act, n_pairs);
    launch_lnord_prefill_tile64<true>(k_w2, W, d_ew, slice_meta, slice_e, slice_g0, slice_ng, ws, s);
    k_q4_moe_lnord_combine_rot_out<false><<<T, 128, 0, s>>>(ws.d_pair_out, W.sg_out_w2, out_opt);
    return;
  }
#endif
  k_lno_group_scan<<<1, 256, 0, s>>>(ws.d_cnt, ws.d_gcount, ws.d_gexp, ws.d_goff, ws.d_wpos,
                                     slice_meta, slice_e, slice_g0, slice_ng);
  k_lno_group_scatter<<<(n_pairs + 255) / 256, 256, 0, s>>>(d_eid, n_pairs, ws.d_wpos, ws.d_gpairs);

  // T > 32 (Long Prefill): Persistent-LUT + Atomic Work-Stealing + Flat 32-Pair Slices + 2-Stage Prefetch!
#if defined(YSKN_HIP_RDNA4)
  const int g_persist = 256;
#else
  const int g_persist = 680;
#endif
  launch_lnord_prefill_w13(k_w13, W, slice_meta, slice_e, slice_g0, slice_ng, ws, g_persist, K_top, s);
  k_q4_moe_lnord_swiglu_rot<false><<<(n_pairs + 3) / 4, 128, 0, s>>>(
      ws.d_gu_rot, W.sg_out_g, W.sg_out_u, W.sg_in_w2, ws.d_qx_act, ws.d_alpha_act, n_pairs);
  launch_lnord_prefill_w2(k_w2, W, d_ew, slice_meta, slice_e, slice_g0, slice_ng, ws, g_persist, s);
  k_q4_moe_lnord_combine_rot_out<false><<<T, 128, 0, s>>>(ws.d_pair_out, W.sg_out_w2, out_opt);
}

}  // namespace

void launch_q4_moe_lnord_fused9(
    const float* x, const uint32_t* d_eid, const float* d_ew,
    const Q4MoeLnordWeights& W, const Q4MoeLnordShared* sh_opt, const Q4MoeLnordHcDesc* hc_opt,
    float* out_opt, int T, int K_top, bool pre_rotated_in,
    Q4MoeLnordWorkspace& ws, cudaStream_t s, bool pre_grouped) {
  if (W.H != 2048 || W.I != 512 || K_top != 8) {
    throw std::runtime_error("q4_moe_lnord requires Qwen4-35B-A3B shape H=2048, I=512, K_top=8");
  }
  if (T <= 0) return;
  const int k_w13 = W.effective_k_w13();
  const int k_w2  = W.effective_k_w2();
  const auto valid_k = [](int k) { return k == 4 || k == 6 || k == 8; };
  if (!valid_k(k_w13) || !valid_k(k_w2)) {
    throw std::runtime_error("launch_q4_moe_lnord_fused9: K_w13 and K_w2 must be 4, 6, or 8");
  }
  if (T > 32) {
    dispatch_lnord_prefill(x, d_eid, d_ew, W, k_w13, k_w2, out_opt, T, K_top, pre_rotated_in, ws, s);
    return;
  }
  const int k_sh = (sh_opt && sh_opt->enabled) ? sh_opt->K_sh : 0;
  const Q4MoeLnordShared* sh_use = (k_sh > 0) ? sh_opt : nullptr;
  const Q4MoeLnordHcDesc* hc_use = hc_opt;

  if (k_sh == 8) {
    dispatch_lnord_fused_sh<8>(x, d_eid, d_ew, W, k_w13, k_w2, sh_use, hc_use, out_opt, T, K_top, pre_rotated_in, ws, s, pre_grouped);
  } else if (k_sh == 6) {
    dispatch_lnord_fused_sh<6>(x, d_eid, d_ew, W, k_w13, k_w2, sh_use, hc_use, out_opt, T, K_top, pre_rotated_in, ws, s, pre_grouped);
  } else {
    dispatch_lnord_fused_sh<0>(x, d_eid, d_ew, W, k_w13, k_w2, nullptr, hc_use, out_opt, T, K_top, pre_rotated_in, ws, s, pre_grouped);
  }
}

// ============================================================================================================
// Experimental: VRAM expert cache for host-resident layers (see Q4XCache in q4_moe_lnord.cuh).
// ============================================================================================================
template<bool Filter>
__global__ void __launch_bounds__(256) k_q4_xcache_resolve(Q4XCache c, int l, const uint32_t* __restrict__ eid) {
  // One block. Router ids are distinct within a token (top-8 of 256 distinct indices); duplicates are still handled: a
  // repeated key reuses the slot resolved for its first occurrence, so a key is published and filled at most once.
  __shared__ int s_slot[8];
  __shared__ int s_key[8];
  __shared__ int s_first[8];
  __shared__ unsigned long long s_now;
  __shared__ int s_nmiss;
  __shared__ int s_empty, s_reuse[8], s_immediate[8];
  __shared__ bool s_eager;
  __shared__ unsigned long long s_visit;
  __shared__ unsigned long long s_rs[256];
  __shared__ int s_rj[256];
  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    s_now = ++c.clock[0];
    s_nmiss = 0;
    if constexpr (Filter) {
      s_visit = ++c.history[l].visits;
      const auto reused_at = c.history[l].reused_at;
      s_eager = reused_at && s_visit - reused_at <= static_cast<unsigned>(c.window);
      // No slots are invalidated outside replacement. First fills always take empty slots.
      const auto fills = c.stats[1] - c.stats[3];
      s_empty = fills < static_cast<unsigned>(c.S) ? c.S - static_cast<int>(fills) : 0;
    }
  }
  __syncthreads();
  if (tid < 8) {
    const int key = l * 256 + static_cast<int>(eid[tid] & 255u);
    s_key[tid] = key;
  }
  __syncthreads();
  if (tid < 8) {
    int first = tid;
    for (int k = 0; k < tid; ++k)
      if (s_key[k] == s_key[tid]) { first = k; break; }
    s_first[tid] = first;
    const int sl = c.map[s_key[tid]];
    if (sl >= 0 && first == tid) c.stamp[sl] = s_now;
    if constexpr (Filter) {
      if (first == tid) {
        auto& last = c.history[l].missed[s_key[tid] & 255];
        s_immediate[tid] = last != 0 && s_visit - last == 1;
        s_reuse[tid] = last != 0 && s_visit - last <= static_cast<unsigned>(c.window);
        if (sl < 0) last = s_visit;
      }
    }
    s_slot[tid] = sl;
  }
  __syncthreads();
  for (int i = 0; i < 8; ++i) {
    // Uniform (shared). s_slot[i] is only written for i itself, after the reduction barriers, so every thread reads it here
    // before any write. A duplicate key keeps -1 in the loop and takes its first occurrence's slot after the loop.
    if (s_slot[i] >= 0 || s_first[i] != i) continue;
    if constexpr (Filter) {
      // A one-off miss still has a valid mapped pointer. Don't disturb the working set.
      if (!s_eager && s_nmiss >= s_empty && !s_reuse[i]) continue;
    }
    // Victim = least recently used slot, ties by index; slots touched by this call (stamp == now) are never candidates.
    unsigned long long bs = ~0ull;
    int bj = 0x7fffffff;
    for (int j = tid; j < c.S; j += 256) {
      const unsigned long long st = c.stamp[j];
      if (st != s_now && (st < bs || (st == bs && j < bj))) { bs = st; bj = j; }
    }
    s_rs[tid] = bs;
    s_rj[tid] = bj;
    __syncthreads();
    for (int w = 128; w > 0; w >>= 1) {
      if (tid < w) {
        const unsigned long long os = s_rs[tid + w];
        const int oj = s_rj[tid + w];
        if (os < s_rs[tid] || (os == s_rs[tid] && oj < s_rj[tid])) { s_rs[tid] = os; s_rj[tid] = oj; }
      }
      __syncthreads();
    }
    if (tid == 0) {
      const int v = s_rj[0];  // S >= 16 > 8 slots of this call, so a candidate always exists
      const int old = c.owner[v];
      if (old >= 0) {
        c.map[old] = -1;
        const int ol = old >> 8, oe = old & 255;
        // A miss before the previous residency is not evidence of reuse after eviction.
        if constexpr (Filter) c.history[ol].missed[oe] = 0;
        c.eptr13[old] = c.base13[ol] + static_cast<size_t>(oe) * c.n13[ol];
        c.eptr2[old] = c.base2[ol] + static_cast<size_t>(oe) * c.n2[ol];
      }
      const int key = s_key[i];
      c.owner[v] = key;
      c.map[key] = v;
      c.stamp[v] = s_now;
      s_slot[i] = v;
      c.miss[1 + 2 * s_nmiss] = v;
      c.miss[2 + 2 * s_nmiss] = key;
      ++s_nmiss;
    }
    __syncthreads();
  }
  if (tid < 8 && s_first[tid] == tid && s_slot[tid] >= 0) {
    c.eptr13[s_key[tid]] = c.pool13 + static_cast<size_t>(s_slot[tid]) * c.slot13;
    c.eptr2[s_key[tid]] = c.pool2 + static_cast<size_t>(s_slot[tid]) * c.slot2;
  }
  if (tid == 0) {
    int uniq = 0, bypass = 0, repeated = 0;
    for (int k = 0; k < 8; ++k) {
      if (s_first[k] != k) continue;
      ++uniq;
      if constexpr (Filter) {
        bypass += (s_slot[k] < 0);
        repeated += s_immediate[k];
      }
    }
    c.miss[0] = s_nmiss;
    c.stats[0] += static_cast<unsigned long long>(uniq - s_nmiss - bypass);
    c.stats[1] += static_cast<unsigned long long>(s_nmiss + bypass);
    if constexpr (Filter) {
      c.stats[3] += static_cast<unsigned long long>(bypass);
      // Learn only from a full cold batch. If most of it recurs immediately,
      // admit eagerly for one window. An isolated scan cancels the lease.
      auto& h = c.history[l];
      if (h.cold_batch) {
        h.reused_at = repeated > 4 ? s_visit : 0;
        // Do not train on this observation too: it can be the working set
        // refilling after the preceding scan instead of a new burst.
        h.cold_batch = false;
      } else {
        h.cold_batch = s_empty == 0 && s_nmiss + bypass == 8 && repeated <= 4;
      }
    }
  }
}

// Debug (YSKN_Q4_EXPERT_CACHE_CHECK=1): count invariant violations into stats[2]; runs after resolve (fill only writes pools).
__global__ void __launch_bounds__(256) k_q4_xcache_check(Q4XCache c) {
  unsigned long long bad = 0;
  const int nkeys = c.M * 256;
  for (int v = static_cast<int>(threadIdx.x); v < c.S; v += 256) {
    const int key = c.owner[v];
    if (key < -1 || key >= nkeys) { ++bad; continue; }
    if (key >= 0) {
      if (c.map[key] != v) ++bad;
      if (c.eptr13[key] != c.pool13 + static_cast<size_t>(v) * c.slot13) ++bad;
      if (c.eptr2[key] != c.pool2 + static_cast<size_t>(v) * c.slot2) ++bad;
    }
  }
  for (int key = static_cast<int>(threadIdx.x); key < nkeys; key += 256) {
    const int v = c.map[key];
    const int kl = key >> 8, ke = key & 255;
    if (v < -1 || v >= c.S) { ++bad; continue; }
    if (v >= 0) {
      if (c.owner[v] != key) ++bad;
    } else {
      if (c.eptr13[key] != c.base13[kl] + static_cast<size_t>(ke) * c.n13[kl]) ++bad;
      if (c.eptr2[key] != c.base2[kl] + static_cast<size_t>(ke) * c.n2[kl]) ++bad;
    }
  }
  if (bad) atomicAdd(&c.stats[2], bad);
}

__global__ void __launch_bounds__(256) k_q4_xcache_fill(Q4XCache c, int l) {
  const int n = c.miss[0];
  if (n == 0) return;
  const size_t a = c.n13[l], b = c.n2[l], per = a + b, total = per * static_cast<size_t>(n);
  const uint4* __restrict__ src13 = c.base13[l];
  const uint4* __restrict__ src2 = c.base2[l];
  for (size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; i < total; i += static_cast<size_t>(gridDim.x) * 256) {
    const int m = static_cast<int>(i / per);
    const size_t r = i - static_cast<size_t>(m) * per;
    const int v = c.miss[1 + 2 * m];
    const int e = c.miss[2 + 2 * m] & 255;
    if (r < a) {
      c.pool13[static_cast<size_t>(v) * c.slot13 + r] = src13[static_cast<size_t>(e) * a + r];
    } else {
      c.pool2[static_cast<size_t>(v) * c.slot2 + (r - a)] = src2[static_cast<size_t>(e) * b + (r - a)];
    }
  }
}

// Plain launches on purpose, with no early completion trigger, so the kernel launched next (the T=1 w13 kernel, possibly as a
// programmatic dependent launch) cannot start before the fill has finished. The T=1 w2 kernel reads its pointer table and
// starts loading codes from the slot before its own dependency wait; it is launched after w13 and the kernel between them,
// so it relies on this too. Do not add an early trigger to the fill.
void launch_q4_xcache_resolve_fill(const Q4XCache& c, int l, const uint32_t* d_eid, cudaStream_t s) {
  if (c.history)
    k_q4_xcache_resolve<true><<<1, 256, 0, s>>>(c, l, d_eid);
  else
    k_q4_xcache_resolve<false><<<1, 256, 0, s>>>(c, l, d_eid);
  if (c.check) k_q4_xcache_check<<<1, 256, 0, s>>>(c);
  k_q4_xcache_fill<<<112, 256, 0, s>>>(c, l);
}

}  // namespace yskn_q4
