// SPDX-License-Identifier: Apache-2.0
// YASAKANI Qwen4-35B-A3B v5-PDL High-Occupancy Linear (Blackwell FP4 / __dp4a Q8 / BF16) + 1.3 TB/s PDL MoE9
#include "q4_kernels.cuh"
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

#include "q4_quant_dev.cuh"
#if !Q4_IS_HIP
#include <cuda_fp4.h>
#endif
#include "q4_lnord_dense.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace yskn_q4 {
int g_q4_pdl_mask = -1;
void q4_set_pdl_mask(int mask) { g_q4_pdl_mask = mask; }
int q4_get_pdl_mask() {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return 0;
#else
  return q4_pdl_mask();
#endif
}
namespace {

// ---- Portable warp / load / quant / PDL / MMA primitives (zero PTX on Q4_NO_PTX) ----
__device__ __forceinline__ float lb_warp_sum(float v) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
#else
  return q4_warp_sum(v);
#endif
}

__device__ __forceinline__ float lb_warp_max(float v) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
#else
  return q4_warp_max(v);
#endif
}

__device__ __forceinline__ float lb_halfwarp_sum(float v) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  #pragma unroll
  for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
#else
  return q4_halfwarp_sum(v);
#endif
}

__device__ __forceinline__ uint4 lb_ldl2pf_u4(const uint4* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return __ldg(p);
#else
  return q4_ldl2pf_u4(p);
#endif
}

__device__ __forceinline__ int4 lb_ldl2pf_i4(const int4* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return __ldg(p);
#else
  return q4_ldl2pf_i4(p);
#endif
}

__device__ __forceinline__ uint4 lb_ld_evict_u4(const uint4* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return __ldg(p);
#else
  return q4_ld_evict_u4(p);
#endif
}

__device__ __forceinline__ uint32_t lb_ld_evict_u32(const uint32_t* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return __ldg(p);
#else
  return q4_ld_evict_u32(p);
#endif
}

__device__ __forceinline__ uint2 lb_ldcs_u2(const uint2* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return __ldg(p);
#else
  return q4_ldcs_u2(p);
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

__device__ __forceinline__ uint4 lb_transpose4x4_u4(uint4 v, int tig) {
  const bool p = (tig & 1) != 0;
  const uint32_t e0 = __shfl_xor_sync(0xffffffffu, p ? v.x : v.y, 1);
  const uint32_t e1 = __shfl_xor_sync(0xffffffffu, p ? v.z : v.w, 1);
  const uint32_t a = p ? e0 : v.x;
  const uint32_t b = p ? v.y : e0;
  const uint32_t c = p ? e1 : v.z;
  const uint32_t d = p ? v.w : e1;
  const bool q = (tig & 2) != 0;
  const uint32_t f0 = __shfl_xor_sync(0xffffffffu, q ? a : c, 2);
  const uint32_t f1 = __shfl_xor_sync(0xffffffffu, q ? b : d, 2);
  return make_uint4(q ? f0 : a, q ? f1 : b, q ? c : f0, q ? d : f1);
}

__device__ __forceinline__ uint4 lb_ldca_u4(const uint4* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return *p;
#else
  return q4_ldca_u4(p);
#endif
}

__device__ __forceinline__ int4 lb_ldca_i4(const int4* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return *p;
#else
  const uint4 u = q4_ldca_u4(reinterpret_cast<const uint4*>(p));
  return make_int4(static_cast<int>(u.x), static_cast<int>(u.y), static_cast<int>(u.z), static_cast<int>(u.w));
#endif
}

__device__ __forceinline__ float4 lb_ldca_f4(const float4* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return *p;
#else
  return q4_ldca_f4(p);
#endif
}

__device__ __forceinline__ float2 lb_ldca_f2(const float2* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return *p;
#else
  return q4_ldca_f2(p);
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

__device__ __forceinline__ __half2 lb_u32_as_h2(uint32_t u) {
  __half2 h;
  memcpy(&h, &u, 4);
  return h;
}

__device__ __forceinline__ float lb_e4m3_f32(uint8_t b) {
  const uint16_t h = static_cast<uint16_t>(((uint32_t(b) & 0x80u) << 8) | ((uint32_t(b) & 0x7Fu) << 7));
  return __half2float(__ushort_as_half(h)) * 256.0f;
}

__device__ __forceinline__ float2 lb_e4m3x2_f2(uint16_t s16) {
#if Q4_HAS_SM120
  return q4_e4m3x2_f2(s16);
#else
  return make_float2(lb_e4m3_f32(static_cast<uint8_t>(s16 & 0xFFu)),
                     lb_e4m3_f32(static_cast<uint8_t>(s16 >> 8)));
#endif
}

#if !Q4_HAS_SM80
__device__ __forceinline__ uint32_t lb_e2m1_nib_to_f16bits(uint32_t nib) {
  const uint32_t n = nib & 7u;
  const uint32_t mag = (n < 2u) ? (n ? 0x3800u : 0u) : ((n << 9) + 0x3800u);
  return mag | ((nib & 8u) << 12);
}
#endif

__device__ __forceinline__ uint32_t lb_e2m1x2_f16x2_u32(uint32_t byte) {
#if Q4_HAS_SM80
  const __half2 h2 = __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(byte), __NV_E2M1));
  uint32_t u;
  memcpy(&u, &h2, 4);
  return u;
#else
  return lb_e2m1_nib_to_f16bits(byte) | (lb_e2m1_nib_to_f16bits(byte >> 4) << 16);
#endif
}

__device__ __forceinline__ __half2 lb_e2m1x2_to_h2(uint32_t byte) {
#if Q4_HAS_SM80
  return __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(byte), __NV_E2M1));
#else
  return lb_u32_as_h2(lb_e2m1x2_f16x2_u32(byte));
#endif
}

#if !Q4_HAS_SM120
__device__ __forceinline__ float lb_e2m1_sw(uint32_t nib) {
  const uint32_t n = nib & 7u;
  const uint32_t bits = (n < 2u) ? (n ? 0x3f000000u : 0u) : ((n << 22) + 0x3f000000u);
  return __uint_as_float(bits | ((nib & 8u) << 28));
}
#endif

__device__ __forceinline__ float lb_fp4_dot16_h2(uint2 w64, const __half2* x8) {
#if Q4_HAS_SM120
  return q4_fp4_dot16_h2(w64, x8);
#else
  __half2 a0 = __hmul2(lb_e2m1x2_to_h2(w64.x),       x8[0]);
  __half2 a1 = __hmul2(lb_e2m1x2_to_h2(w64.x >> 8),  x8[1]);
  a0 = __hfma2(lb_e2m1x2_to_h2(w64.x >> 16), x8[2], a0);
  a1 = __hfma2(lb_e2m1x2_to_h2(w64.x >> 24), x8[3], a1);
  a0 = __hfma2(lb_e2m1x2_to_h2(w64.y),       x8[4], a0);
  a1 = __hfma2(lb_e2m1x2_to_h2(w64.y >> 8),  x8[5], a1);
  a0 = __hfma2(lb_e2m1x2_to_h2(w64.y >> 16), x8[6], a0);
  a1 = __hfma2(lb_e2m1x2_to_h2(w64.y >> 24), x8[7], a1);
  const __half2 s = __hadd2(a0, a1);
  return __half2float(s.x) + __half2float(s.y);
#endif
}

__device__ __forceinline__ float lb_fp4_dot16_h2_u4(uint32_t w0_u, uint32_t w1_u, uint4 xa, uint4 xb) {
#if Q4_HAS_SM120
  return q4_fp4_dot16_h2_u4(w0_u, w1_u, xa, xb);
#else
  __half2 xr[8];
  memcpy(&xr[0], &xa, 16);
  memcpy(&xr[4], &xb, 16);
  return lb_fp4_dot16_h2(make_uint2(w0_u, w1_u), xr);
#endif
}

__device__ __forceinline__ float lb_fp4_dot32_h2(uint4 w128, uint16_t s16, const __half2* x16) {
  const float2 sc = lb_e4m3x2_f2(s16);
  const float d0 = lb_fp4_dot16_h2(make_uint2(w128.x, w128.y), x16);
  const float d1 = lb_fp4_dot16_h2(make_uint2(w128.z, w128.w), x16 + 8);
  return fmaf(d0, sc.x, d1 * sc.y);
}

__device__ __forceinline__ float lb_fp4_dot32_h2_ldg(uint4 w128, uint16_t s16, const __half2* __restrict__ x16_g) {
  const uint4* x4 = reinterpret_cast<const uint4*>(x16_g);
  const uint4 v0 = lb_ldca_u4(x4 + 0);
  const uint4 v1 = lb_ldca_u4(x4 + 1);
  const uint4 v2 = lb_ldca_u4(x4 + 2);
  const uint4 v3 = lb_ldca_u4(x4 + 3);
  const float2 sc = lb_e4m3x2_f2(s16);
  return fmaf(lb_fp4_dot16_h2_u4(w128.x, w128.y, v0, v1), sc.x,
              lb_fp4_dot16_h2_u4(w128.z, w128.w, v2, v3) * sc.y);
}

__device__ __forceinline__ void lb_load_x_h2_smem(const float* __restrict__ X, __half2* __restrict__ s_xh, int K) {
  const float4* x4 = reinterpret_cast<const float4*>(X);
  uint2* d2 = reinterpret_cast<uint2*>(s_xh);
  const int n4 = K >> 2;
  for (int i = threadIdx.x; i < n4; i += blockDim.x) {
    const float4 v = x4[i];
    const __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
    const __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
    uint2 out;
    memcpy(&out.x, &h0, 4);
    memcpy(&out.y, &h1, 4);
    d2[i] = out;
  }
}

__device__ __forceinline__ void lb_quant_x_q8_smem(
    const float* X, int32_t* __restrict__ s_qx, float* __restrict__ s_xsc, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nwarps = blockDim.x >> 5;
  const int blks = K >> 5;
  for (int b = warp; b < blks; b += nwarps) {
    const float v = lb_ldca_f32(X + b * 32 + lane);
    const float am = lb_warp_max(fabsf(v));
    const float sc = am * (1.0f / 127.0f);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const int qi = max(-127, min(127, __float2int_rn(v * inv)));
    const uint32_t q0 = uint32_t(qi) & 0xFFu;
    const uint32_t q1 = __shfl_down_sync(0xffffffffu, q0, 1);
    const uint32_t q2 = __shfl_down_sync(0xffffffffu, q0, 2);
    const uint32_t q3 = __shfl_down_sync(0xffffffffu, q0, 3);
    if ((lane & 3) == 0) {
      s_qx[b * 8 + (lane >> 2)] = int32_t(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    }
    if (lane == 0) s_xsc[b] = sc;
  }
}

__device__ __forceinline__ int lb_dp4a_32(int4 w0, int4 w1, int4 x0, int4 x1) {
#if Q4_HAS_SM80
  int d = 0;
  d = __dp4a(w0.x, x0.x, d);
  d = __dp4a(w0.y, x0.y, d);
  d = __dp4a(w0.z, x0.z, d);
  d = __dp4a(w0.w, x0.w, d);
  d = __dp4a(w1.x, x1.x, d);
  d = __dp4a(w1.y, x1.y, d);
  d = __dp4a(w1.z, x1.z, d);
  d = __dp4a(w1.w, x1.w, d);
  return d;
#else
  return q4_dp4a_32(w0, w1, x0, x1);
#endif
}

#if Q4_PORTABLE_BF16
__device__ __forceinline__ uint16_t lb_f32_to_bf16_rne(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
#endif

__device__ __forceinline__ uint32_t lb_pack_bf16x2(float a, float b) {
#if !Q4_PORTABLE_BF16
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  uint32_t u;
  memcpy(&u, &v, 4);
  return u;
#else
  return static_cast<uint32_t>(lb_f32_to_bf16_rne(a)) |
         (static_cast<uint32_t>(lb_f32_to_bf16_rne(b)) << 16);
#endif
}

#if !Q4_HAS_SM80
__device__ __forceinline__ int lb_reduce_scatter4_i32(int v0, int v1, int v2, int v3, int tig) {
  const bool p = (tig & 1) != 0;
  const int s0 = __shfl_xor_sync(0xffffffffu, p ? v0 : v1, 1);
  const int a0 = (p ? v1 : v0) + s0;
  const int s2 = __shfl_xor_sync(0xffffffffu, p ? v2 : v3, 1);
  const int a2 = (p ? v3 : v2) + s2;
  const bool q = (tig & 2) != 0;
  const int su = __shfl_xor_sync(0xffffffffu, q ? a0 : a2, 2);
  return (q ? a2 : a0) + su;
}

__device__ __forceinline__ float lb_reduce_scatter4_f32(float v0, float v1, float v2, float v3, int tig) {
  const bool p = (tig & 1) != 0;
  const float s0 = __shfl_xor_sync(0xffffffffu, p ? v0 : v1, 1);
  const float a0 = (p ? v1 : v0) + s0;
  const float s2 = __shfl_xor_sync(0xffffffffu, p ? v2 : v3, 1);
  const float a2 = (p ? v3 : v2) + s2;
  const bool q = (tig & 2) != 0;
  const float su = __shfl_xor_sync(0xffffffffu, q ? a0 : a2, 2);
  return (q ? a2 : a0) + su;
}
#endif

// ---- Embed lookup + 4-stream broadcast ([T, 8192]) ----
template <bool UsePDL>
__global__ void k_embed_bf16(const uint16_t* __restrict__ emb, const int32_t* ids,
                             float* __restrict__ H, int T, int H_dim, int V) {
  const int t = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= H_dim) return;
  int id = lb_ldca_i32(ids + t);
  if (uint32_t(id) >= uint32_t(V)) id = 0;
  const float v = __uint_as_float(uint32_t(__ldg(emb + size_t(id) * H_dim + c)) << 16);
  float* dst = H + size_t(t) * size_t(4 * H_dim);
  dst[0 * H_dim + c] = v;
  dst[1 * H_dim + c] = v;
  dst[2 * H_dim + c] = v;
  dst[3 * H_dim + c] = v;
  if constexpr (UsePDL) lb_pdl_trigger();
}

template <bool UsePDL>
__global__ void k_embed_q8(const int8_t* __restrict__ q, const __half* __restrict__ sc,
                           const int32_t* ids, float* __restrict__ H, int T, int H_dim, int V) {
  const int t = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= H_dim) return;
  int id = lb_ldca_i32(ids + t);
  if (uint32_t(id) >= uint32_t(V)) id = 0;
  const float s = __half2float(__ldg(sc + size_t(id) * (H_dim / 32) + (c >> 5)));
  const float v = float(__ldg(q + size_t(id) * H_dim + c)) * s;
  float* dst = H + size_t(t) * size_t(4 * H_dim);
  dst[0 * H_dim + c] = v;
  dst[1 * H_dim + c] = v;
  dst[2 * H_dim + c] = v;
  dst[3 * H_dim + c] = v;
  if constexpr (UsePDL) lb_pdl_trigger();
}

__global__ void k_embed_inject_vision(
    float* __restrict__ H, const uint16_t* __restrict__ vis_bf16,
    const int32_t* __restrict__ vis_pos_indices, int n_vis_toks, int H_dim) {
  const int k = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n_vis_toks || c >= H_dim) return;
  const int tok_pos = vis_pos_indices[k];
  const float v = __uint_as_float(uint32_t(vis_bf16[size_t(k) * H_dim + c]) << 16);
  float* dst = H + size_t(tok_pos) * size_t(4 * H_dim);
  dst[0 * H_dim + c] = v;
  dst[1 * H_dim + c] = v;
  dst[2 * H_dim + c] = v;
  dst[3 * H_dim + c] = v;
}

// ---- BF16 Linear GEMV (128 thr = 4 warps; WPR=4 K=2048 -> MoE Router prefetches ENTIRE 1.05 MB before wait!) ----
template <int WPR, bool UsePDL>
__global__ void __launch_bounds__(128, 8) k_linear_bf16_pdl(
    const uint16_t* __restrict__ W, const float* X,
    float* __restrict__ Y, int N, int K, bool add) {
  __shared__ float s_red[4 / WPR][WPR];
  (void)s_red;
  constexpr int RPC = 4 / WPR;
  const int warp = threadIdx.x >> 5;
  const int r_loc = warp / WPR;
  const int w_loc = warp % WPR;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * RPC + r_loc;
  const int t = blockIdx.y;
  if (row >= N) return;

  const uint4* wp = reinterpret_cast<const uint4*>(W + size_t(row) * K);
  const float4* xp = reinterpret_cast<const float4*>(X + size_t(t) * K);
  const int k8 = K >> 3;
  const int stride = 32 * WPR;
  const int i0 = w_loc * 32 + lane;

  auto dot8 = [](uint4 wv, float4 x0, float4 x1) {
    return __uint_as_float(wv.x << 16) * x0.x + __uint_as_float(wv.x & 0xFFFF0000u) * x0.y +
           __uint_as_float(wv.y << 16) * x0.z + __uint_as_float(wv.y & 0xFFFF0000u) * x0.w +
           __uint_as_float(wv.z << 16) * x1.x + __uint_as_float(wv.z & 0xFFFF0000u) * x1.y +
           __uint_as_float(wv.w << 16) * x1.z + __uint_as_float(wv.w & 0xFFFF0000u) * x1.w;
  };

  float acc = 0.0f;
  if constexpr (WPR == 4) {
    if (k8 == 256) {
      // Exact K=2048 MoE router / gdn.ab fast path: preload BOTH chunks BEFORE PDL wait!
      const uint4 w0 = lb_ldl2pf_u4(wp + i0);
      const uint4 w1 = lb_ldl2pf_u4(wp + i0 + 128);
      if constexpr (UsePDL) lb_pdl_wait();
      acc = dot8(w0, lb_ldca_f4(xp + 2 * i0), lb_ldca_f4(xp + 2 * i0 + 1)) +
            dot8(w1, lb_ldca_f4(xp + 2 * (i0 + 128)), lb_ldca_f4(xp + 2 * (i0 + 128) + 1));
    } else {
      const uint4 w0 = (i0 < k8) ? lb_ldl2pf_u4(wp + i0) : make_uint4(0, 0, 0, 0);
      if constexpr (UsePDL) lb_pdl_wait();
      if (i0 < k8) acc += dot8(w0, lb_ldca_f4(xp + 2 * i0), lb_ldca_f4(xp + 2 * i0 + 1));
      for (int i = i0 + stride; i < k8; i += stride) {
        acc += dot8(lb_ldl2pf_u4(wp + i), lb_ldca_f4(xp + 2 * i), lb_ldca_f4(xp + 2 * i + 1));
      }
    }
  } else {
    const uint4 w0 = (i0 < k8) ? lb_ldl2pf_u4(wp + i0) : make_uint4(0, 0, 0, 0);
    if constexpr (UsePDL) lb_pdl_wait();
    if (i0 < k8) acc += dot8(w0, lb_ldca_f4(xp + 2 * i0), lb_ldca_f4(xp + 2 * i0 + 1));
    for (int i = i0 + stride; i < k8; i += stride) {
      acc += dot8(lb_ldl2pf_u4(wp + i), lb_ldca_f4(xp + 2 * i), lb_ldca_f4(xp + 2 * i + 1));
    }
  }

  acc = lb_warp_sum(acc);
  if constexpr (WPR == 1) {
    if (lane == 0) {
      const size_t idx = size_t(t) * N + row;
      Y[idx] = add ? (Y[idx] + acc) : acc;
    }
  } else {
    if (lane == 0) s_red[r_loc][w_loc] = acc;
    __syncthreads();
    if (w_loc == 0 && lane == 0) {
      float tot = 0.0f;
      #pragma unroll
      for (int k = 0; k < WPR; ++k) tot += s_red[r_loc][k];
      const size_t idx = size_t(t) * N + row;
      Y[idx] = add ? (Y[idx] + tot) : tot;
    }
  }
  if constexpr (UsePDL) lb_pdl_trigger();
}

#if defined(YSKN_HIP_RDNA4)
using q4_lm_v4u_hip = unsigned int __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 q4_lm_nt_u4_hip(const uint4* p) {
  const q4_lm_v4u_hip v = __builtin_nontemporal_load(reinterpret_cast<const q4_lm_v4u_hip*>(p));
  return make_uint4(v[0], v[1], v[2], v[3]);
}

// Single-read M=2..16 BF16 linear (eliminates weight reread on gdn_ab [64, 2048])
template <int MAX_T>
__global__ void __launch_bounds__(128, 6) k_linear_bf16_m8_hip(
    const uint16_t* __restrict__ W, const float* __restrict__ X,
    float* __restrict__ Y, int N, int K, int T, bool add) {
  __shared__ float s_red[4][MAX_T];
  const int row  = static_cast<int>(blockIdx.x);
  if (row >= N) return;
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int k8   = K >> 3;
  const int i0   = warp * 32 + lane;
  const uint4* wp = reinterpret_cast<const uint4*>(W + size_t(row) * K);

  auto dot8 = [](uint4 wv, float4 x0, float4 x1) -> float {
    float a = __uint_as_float(wv.x << 16) * x0.x;
    a = fmaf(__uint_as_float(wv.x & 0xFFFF0000u), x0.y, a);
    a = fmaf(__uint_as_float(wv.y << 16), x0.z, a);
    a = fmaf(__uint_as_float(wv.y & 0xFFFF0000u), x0.w, a);
    a = fmaf(__uint_as_float(wv.z << 16), x1.x, a);
    a = fmaf(__uint_as_float(wv.z & 0xFFFF0000u), x1.y, a);
    a = fmaf(__uint_as_float(wv.w << 16), x1.z, a);
    a = fmaf(__uint_as_float(wv.w & 0xFFFF0000u), x1.w, a);
    return a;
  };

  float acc[MAX_T];
  #pragma unroll
  for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
  if (k8 == 256) {
    const uint4 w0 = q4_lm_nt_u4_hip(wp + i0);
    const uint4 w1 = q4_lm_nt_u4_hip(wp + i0 + 128);
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
      if (t < T) {
        const float4* xp = reinterpret_cast<const float4*>(X + size_t(t) * K);
        acc[t] = dot8(w0, xp[2 * i0], xp[2 * i0 + 1]) +
                 dot8(w1, xp[2 * (i0 + 128)], xp[2 * (i0 + 128) + 1]);
      }
    }
  } else {
    for (int i = i0; i < k8; i += 128) {
      const uint4 wv = q4_lm_nt_u4_hip(wp + i);
      #pragma unroll
      for (int t = 0; t < MAX_T; ++t) {
        if (t < T) {
          const float4* xp = reinterpret_cast<const float4*>(X + size_t(t) * K);
          acc[t] += dot8(wv, xp[2 * i], xp[2 * i + 1]);
        }
      }
    }
  }

  #pragma unroll
  for (int t = 0; t < MAX_T; ++t) {
    if (t < T) {
      const float s = lb_warp_sum(acc[t]);
      if (lane == 0) s_red[warp][t] = s;
    }
  }
  __syncthreads();
  if (tid < T) {
    const float tot = (s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]);
    const size_t idx = size_t(tid) * N + row;
    Y[idx] = add ? (Y[idx] + tot) : tot;
  }
}
#endif

// ---- Q8_32 Linear GEMV with On-the-Fly SMEM Q8 Quant + L1::no_allocate.L2::256B + PDL ----
template <int WPR, int RPW, bool UsePDL>
__global__ void __launch_bounds__(256, 3) k_linear_q8_32_dp4a_pdl(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const float* X, float* __restrict__ Y, int N, int K, bool add) {
  extern __shared__ int32_t smem_raw[];
  int32_t* s_qx = smem_raw;
  float* s_xsc = reinterpret_cast<float*>(s_qx + (K >> 2));
  __shared__ float s_red[8 / WPR][WPR];
  (void)s_red;

  constexpr int RPC = (8 / WPR) * RPW;
  const int t = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int r_grp = warp / WPR;
  const int lane = threadIdx.x & 31;
  const int blks = K >> 5;

  if constexpr (WPR == 1 && RPW == 2) {
    const int row0 = blockIdx.x * RPC + r_grp * 2;
    const int row1 = row0 + 1;
    const bool v0 = (row0 < N);
    const bool v1 = (row1 < N);
    const int4* wp0 = v0 ? reinterpret_cast<const int4*>(Wq + size_t(row0) * K) : nullptr;
    const __half* sp0 = v0 ? (Ws + size_t(row0) * blks) : nullptr;
    const int4* wp1 = v1 ? reinterpret_cast<const int4*>(Wq + size_t(row1) * K) : wp0;
    const __half* sp1 = v1 ? (Ws + size_t(row1) * blks) : sp0;

    // Prefetch first block BEFORE PDL wait!
    int4 w0a{}, w0b{}, w1a{}, w1b{};
    __half s0{}, s1{};
    if (v0 && lane < blks) {
      w0a = lb_ldl2pf_i4(wp0 + lane * 2 + 0);
      w0b = lb_ldl2pf_i4(wp0 + lane * 2 + 1);
      s0 = __ldg(sp0 + lane);
      if (v1) {
        w1a = lb_ldl2pf_i4(wp1 + lane * 2 + 0);
        w1b = lb_ldl2pf_i4(wp1 + lane * 2 + 1);
        s1 = __ldg(sp1 + lane);
      }
    }
    if constexpr (UsePDL) lb_pdl_wait();
    lb_quant_x_q8_smem(X + size_t(t) * K, s_qx, s_xsc, K);
    __syncthreads();
    if (!v0) return;

    const int4* x4 = reinterpret_cast<const int4*>(s_qx);
    float acc0 = 0.0f, acc1 = 0.0f;
    if (lane < blks) {
      const int4 xv0 = x4[lane * 2 + 0], xv1 = x4[lane * 2 + 1];
      const float xs = s_xsc[lane];
      acc0 += float(lb_dp4a_32(w0a, w0b, xv0, xv1)) * (__half2float(s0) * xs);
      if (v1) acc1 += float(lb_dp4a_32(w1a, w1b, xv0, xv1)) * (__half2float(s1) * xs);
    }
    for (int b = lane + 32; b < blks; b += 32) {
      if constexpr (UsePDL) {
        if (b + 32 >= blks) lb_pdl_trigger();
      }
      const int4 xv0 = x4[b * 2 + 0], xv1 = x4[b * 2 + 1];
      const float xs = s_xsc[b];
      const int4 qa = lb_ldl2pf_i4(wp0 + b * 2 + 0), qb = lb_ldl2pf_i4(wp0 + b * 2 + 1);
      acc0 += float(lb_dp4a_32(qa, qb, xv0, xv1)) * (__half2float(__ldg(sp0 + b)) * xs);
      if (v1) {
        const int4 ra = lb_ldl2pf_i4(wp1 + b * 2 + 0), rb = lb_ldl2pf_i4(wp1 + b * 2 + 1);
        acc1 += float(lb_dp4a_32(ra, rb, xv0, xv1)) * (__half2float(__ldg(sp1 + b)) * xs);
      }
    }
    if constexpr (UsePDL) {
      if (blks <= 32) lb_pdl_trigger();
    }
    acc0 = lb_warp_sum(acc0);
    if (v1) acc1 = lb_warp_sum(acc1);
    if (lane == 0) {
      const size_t i0 = size_t(t) * N + row0;
      Y[i0] = add ? (Y[i0] + acc0) : acc0;
      if (v1) {
        const size_t i1 = size_t(t) * N + row1;
        Y[i1] = add ? (Y[i1] + acc1) : acc1;
      }
    }
  } else {
    const int w_loc = warp % WPR;
    const int stride = 32 * WPR;
    const int row = blockIdx.x * RPC + r_grp;
    const bool valid = (row < N);
    const int4* wp = valid ? reinterpret_cast<const int4*>(Wq + size_t(row) * K) : nullptr;
    const __half* sp = valid ? (Ws + size_t(row) * blks) : nullptr;
    const int b0 = w_loc * 32 + lane;
    int4 w0a{}, w0b{};
    __half s0{};
    if (valid && b0 < blks) {
      w0a = lb_ldl2pf_i4(wp + b0 * 2 + 0);
      w0b = lb_ldl2pf_i4(wp + b0 * 2 + 1);
      s0 = __ldg(sp + b0);
    }
    if constexpr (UsePDL) lb_pdl_wait();
    lb_quant_x_q8_smem(X + size_t(t) * K, s_qx, s_xsc, K);
    __syncthreads();
    if (!valid) return;

    const int4* x4 = reinterpret_cast<const int4*>(s_qx);
    float acc = 0.0f;
    if (b0 < blks) {
      acc += float(lb_dp4a_32(w0a, w0b, x4[b0 * 2 + 0], x4[b0 * 2 + 1])) * (__half2float(s0) * s_xsc[b0]);
    }
    for (int b = b0 + stride; b < blks; b += stride) {
      const int4 qa = lb_ldl2pf_i4(wp + b * 2 + 0), qb = lb_ldl2pf_i4(wp + b * 2 + 1);
      acc += float(lb_dp4a_32(qa, qb, x4[b * 2 + 0], x4[b * 2 + 1])) * (__half2float(__ldg(sp + b)) * s_xsc[b]);
    }
    if constexpr (UsePDL) lb_pdl_trigger();
    acc = lb_warp_sum(acc);
    if constexpr (WPR == 1) {
      if (lane == 0) {
        const size_t idx = size_t(t) * N + row;
        Y[idx] = add ? (Y[idx] + acc) : acc;
      }
    } else {
      if (lane == 0) s_red[r_grp][w_loc] = acc;
      __syncthreads();
      if (w_loc == 0 && lane == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int k = 0; k < WPR; ++k) tot += s_red[r_grp][k];
        const size_t idx = size_t(t) * N + row;
        Y[idx] = add ? (Y[idx] + tot) : tot;
      }
    }
  }
}

// ---- ZERO-SMEM ZERO-SYNC Blackwell Native NVFP4 Linear GEMV with L1::no_allocate.L2::256B + PDL ----
// RPW=2 (8 rows/CTA): qsa.qkv_idx [9856,2048], lm_head [248320,2048], ple.key [8192,2048]
// RPW=1 (4 rows/CTA): gdn.out [2048,4096], qsa.o [2048,4096], ple.val [2048,2048]
template <int RPW, bool UsePDL>
__global__ void __launch_bounds__(128, 6) k_linear_nvfp4_direct_pdl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, const float* __restrict__ Wout,
    const __half2* __restrict__ Xh2, float* __restrict__ Y, int N, int K, bool add) {
  constexpr int RPC = 4 * RPW;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int t = blockIdx.y;
  const int b32 = K >> 5;
  const float outer = __ldg(Wout);
  const __half2* x_row = Xh2 + size_t(t) * (K >> 1);

  if constexpr (RPW == 2) {
    const int row0 = blockIdx.x * RPC + warp * 2;
    const int row1 = row0 + 1;
    if (row0 >= N) return;
    const bool v1 = (row1 < N);
    const uint4* wp0 = reinterpret_cast<const uint4*>(W + size_t(row0) * (K >> 1));
    const uint16_t* sp0 = reinterpret_cast<const uint16_t*>(Ws + size_t(row0) * (K >> 4));
    const uint4* wp1 = v1 ? reinterpret_cast<const uint4*>(W + size_t(row1) * (K >> 1)) : wp0;
    const uint16_t* sp1 = v1 ? reinterpret_cast<const uint16_t*>(Ws + size_t(row1) * (K >> 4)) : sp0;

    // Prefetch chunk 0 (b = lane) BEFORE PDL wait!
    uint4 w0 = (lane < b32) ? lb_ldl2pf_u4(wp0 + lane) : make_uint4(0, 0, 0, 0);
    uint16_t s0 = (lane < b32) ? __ldg(sp0 + lane) : 0;
    uint4 w1 = (v1 && lane < b32) ? lb_ldl2pf_u4(wp1 + lane) : w0;
    uint16_t s1 = (v1 && lane < b32) ? __ldg(sp1 + lane) : s0;

    if constexpr (UsePDL) lb_pdl_wait();

    float acc0 = 0.0f, acc1 = 0.0f;
    if (b32 == 64) {
      // Hot path K=2048 (lm_head, qsa.qkv_idx, ple.key): software-pipelined 2-chunk unroll!
      const uint4 w0b = lb_ldl2pf_u4(wp0 + lane + 32);
      const uint16_t s0b = __ldg(sp0 + lane + 32);
      const uint4 w1b = v1 ? lb_ldl2pf_u4(wp1 + lane + 32) : w0b;
      const uint16_t s1b = v1 ? __ldg(sp1 + lane + 32) : s0b;

      const uint4* xa4 = reinterpret_cast<const uint4*>(x_row + lane * 16);
      const uint4 a0 = lb_ldca_u4(xa4 + 0), a1 = lb_ldca_u4(xa4 + 1), a2 = lb_ldca_u4(xa4 + 2), a3 = lb_ldca_u4(xa4 + 3);
      const float2 sc0 = lb_e4m3x2_f2(s0);
      acc0 = fmaf(lb_fp4_dot16_h2_u4(w0.x, w0.y, a0, a1), sc0.x,
                  lb_fp4_dot16_h2_u4(w0.z, w0.w, a2, a3) * sc0.y);
      if (v1) {
        const float2 sc1 = lb_e4m3x2_f2(s1);
        acc1 = fmaf(lb_fp4_dot16_h2_u4(w1.x, w1.y, a0, a1), sc1.x,
                    lb_fp4_dot16_h2_u4(w1.z, w1.w, a2, a3) * sc1.y);
      }

      if constexpr (UsePDL) lb_pdl_trigger();

      const uint4* xb4 = reinterpret_cast<const uint4*>(x_row + (lane + 32) * 16);
      const uint4 b0 = lb_ldca_u4(xb4 + 0), b1 = lb_ldca_u4(xb4 + 1), b2 = lb_ldca_u4(xb4 + 2), b3 = lb_ldca_u4(xb4 + 3);
      const float2 sc0b = lb_e4m3x2_f2(s0b);
      acc0 = fmaf(lb_fp4_dot16_h2_u4(w0b.x, w0b.y, b0, b1), sc0b.x, acc0);
      acc0 = fmaf(lb_fp4_dot16_h2_u4(w0b.z, w0b.w, b2, b3), sc0b.y, acc0);
      if (v1) {
        const float2 sc1b = lb_e4m3x2_f2(s1b);
        acc1 = fmaf(lb_fp4_dot16_h2_u4(w1b.x, w1b.y, b0, b1), sc1b.x, acc1);
        acc1 = fmaf(lb_fp4_dot16_h2_u4(w1b.z, w1b.w, b2, b3), sc1b.y, acc1);
      }
    } else {
      for (int b = lane; b < b32; b += 32) {
        uint4 w0n{}, w1n{};
        uint16_t s0n = 0, s1n = 0;
        const bool has_next = (b + 32 < b32);
        if (has_next) {
          w0n = lb_ldl2pf_u4(wp0 + b + 32);
          s0n = __ldg(sp0 + b + 32);
          if (v1) { w1n = lb_ldl2pf_u4(wp1 + b + 32); s1n = __ldg(sp1 + b + 32); }
        } else {
          if constexpr (UsePDL) lb_pdl_trigger();
        }
        const uint4* x4 = reinterpret_cast<const uint4*>(x_row + b * 16);
        const uint4 xv0 = lb_ldca_u4(x4 + 0), xv1 = lb_ldca_u4(x4 + 1), xv2 = lb_ldca_u4(x4 + 2), xv3 = lb_ldca_u4(x4 + 3);
        const float2 sc0 = lb_e4m3x2_f2(s0);
        acc0 = fmaf(lb_fp4_dot16_h2_u4(w0.x, w0.y, xv0, xv1), sc0.x, acc0);
        acc0 = fmaf(lb_fp4_dot16_h2_u4(w0.z, w0.w, xv2, xv3), sc0.y, acc0);
        if (v1) {
          const float2 sc1 = lb_e4m3x2_f2(s1);
          acc1 = fmaf(lb_fp4_dot16_h2_u4(w1.x, w1.y, xv0, xv1), sc1.x, acc1);
          acc1 = fmaf(lb_fp4_dot16_h2_u4(w1.z, w1.w, xv2, xv3), sc1.y, acc1);
        }
        if (has_next) { w0 = w0n; s0 = s0n; w1 = w1n; s1 = s1n; }
      }
    }
    acc0 = lb_warp_sum(acc0) * outer;
    if (v1) acc1 = lb_warp_sum(acc1) * outer;
    if (lane == 0) {
      const size_t i0 = size_t(t) * N + row0;
      Y[i0] = add ? (Y[i0] + acc0) : acc0;
      if (v1) {
        const size_t i1 = size_t(t) * N + row1;
        Y[i1] = add ? (Y[i1] + acc1) : acc1;
      }
    }
  } else {
    const int row = blockIdx.x * RPC + warp;
    if (row >= N) return;
    const uint4* wp = reinterpret_cast<const uint4*>(W + size_t(row) * (K >> 1));
    const uint16_t* sp = reinterpret_cast<const uint16_t*>(Ws + size_t(row) * (K >> 4));

    if (b32 == 128) {
      // Hot path K=4096 (gdn.out, qsa.o): preload 0 & 1 BEFORE PDL wait, pipeline 2 & 3, fire PDL!
      const uint4 w0 = lb_ldl2pf_u4(wp + lane);
      const uint16_t s0 = __ldg(sp + lane);
      const uint4 w1 = lb_ldl2pf_u4(wp + lane + 32);
      const uint16_t s1 = __ldg(sp + lane + 32);
      if constexpr (UsePDL) lb_pdl_wait();

      const uint4 w2 = lb_ldl2pf_u4(wp + lane + 64);
      const uint16_t s2 = __ldg(sp + lane + 64);
      const uint4 w3 = lb_ldl2pf_u4(wp + lane + 96);
      const uint16_t s3 = __ldg(sp + lane + 96);

      float acc = lb_fp4_dot32_h2_ldg(w0, s0, x_row + lane * 16) +
                  lb_fp4_dot32_h2_ldg(w1, s1, x_row + (lane + 32) * 16);
      if constexpr (UsePDL) lb_pdl_trigger();
      acc += lb_fp4_dot32_h2_ldg(w2, s2, x_row + (lane + 64) * 16) +
             lb_fp4_dot32_h2_ldg(w3, s3, x_row + (lane + 96) * 16);
      acc = lb_warp_sum(acc) * outer;
      if (lane == 0) {
        const size_t idx = size_t(t) * N + row;
        Y[idx] = add ? (Y[idx] + acc) : acc;
      }
    } else {
      uint4 w_cur = (lane < b32) ? lb_ldl2pf_u4(wp + lane) : make_uint4(0, 0, 0, 0);
      uint16_t s_cur = (lane < b32) ? __ldg(sp + lane) : 0;
      if constexpr (UsePDL) lb_pdl_wait();
      float acc = 0.0f;
      for (int b = lane; b < b32; b += 32) {
        uint4 w_nxt{};
        uint16_t s_nxt = 0;
        const bool has_next = (b + 32 < b32);
        if (has_next) { w_nxt = lb_ldl2pf_u4(wp + b + 32); s_nxt = __ldg(sp + b + 32); }
        else { if constexpr (UsePDL) lb_pdl_trigger(); }
        acc += lb_fp4_dot32_h2_ldg(w_cur, s_cur, x_row + b * 16);
        if (has_next) { w_cur = w_nxt; s_cur = s_nxt; }
      }
      acc = lb_warp_sum(acc) * outer;
      if (lane == 0) {
        const size_t idx = size_t(t) * N + row;
        Y[idx] = add ? (Y[idx] + acc) : acc;
      }
    }
  }
}

// ---- Dedicated 24-Warp/SM K=4096 NVFP4 GEMV (gdn.out & qsa.o: 1,024 CTAs x 128 thr, WPR=2, 2 rows/CTA!) ----
// 1,024 CTAs / 170 SMs = 6.02 exact waves x 4 warps = 24 warps/SM! Each warp handles half of K=4096 (2 chunks/lane, exact LM-Head pipeline)!
template <bool UsePDL>
__global__ void __launch_bounds__(128, 6) k_linear_nvfp4_k4096_p2_pdl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, const float* __restrict__ Wout,
    const __half2* __restrict__ Xh2, float* __restrict__ Y, int N, bool add) {
  __shared__ float s_red[2][2];
  const int warp = threadIdx.x >> 5;  // 0..3
  const int r_loc = warp >> 1;        // 0..1 (2 rows per CTA)
  const int w_loc = warp & 1;         // 0..1 (2 warps per row: K[0..2047] and K[2048..4095])
  const int lane = threadIdx.x & 31;  // 0..31
  const int t = blockIdx.y;
  const int row = blockIdx.x * 2 + r_loc;
  if (row >= N) return;
  const float outer = __ldg(Wout);
  const __half2* x_row = Xh2 + size_t(t) * 2048;
  const uint4* wp = reinterpret_cast<const uint4*>(W + size_t(row) * 2048);
  const uint16_t* sp = reinterpret_cast<const uint16_t*>(Ws + size_t(row) * 256);
  const int b0 = w_loc * 64 + lane;
  const int b1 = b0 + 32;

  // Prefetch BOTH chunks (100% of this warp's weights!) BEFORE PDL wait!
  const uint4 w0 = lb_ldl2pf_u4(wp + b0);
  const uint16_t s0 = __ldg(sp + b0);
  const uint4 w1 = lb_ldl2pf_u4(wp + b1);
  const uint16_t s1 = __ldg(sp + b1);
  if constexpr (UsePDL) lb_pdl_wait();

  const uint4* x0p = reinterpret_cast<const uint4*>(x_row + b0 * 16);
  const uint4 a0 = lb_ldca_u4(x0p + 0), a1 = lb_ldca_u4(x0p + 1), a2 = lb_ldca_u4(x0p + 2), a3 = lb_ldca_u4(x0p + 3);
  const float2 sc0 = lb_e4m3x2_f2(s0);
  float acc = fmaf(lb_fp4_dot16_h2_u4(w0.x, w0.y, a0, a1), sc0.x,
                   lb_fp4_dot16_h2_u4(w0.z, w0.w, a2, a3) * sc0.y);
  if constexpr (UsePDL) lb_pdl_trigger();

  const uint4* x1p = reinterpret_cast<const uint4*>(x_row + b1 * 16);
  const uint4 c0 = lb_ldca_u4(x1p + 0), c1 = lb_ldca_u4(x1p + 1), c2 = lb_ldca_u4(x1p + 2), c3 = lb_ldca_u4(x1p + 3);
  const float2 sc1 = lb_e4m3x2_f2(s1);
  acc = fmaf(lb_fp4_dot16_h2_u4(w1.x, w1.y, c0, c1), sc1.x, acc);
  acc = fmaf(lb_fp4_dot16_h2_u4(w1.z, w1.w, c2, c3), sc1.y, acc);

  acc = lb_warp_sum(acc);
  if (lane == 0) s_red[r_loc][w_loc] = acc;
  __syncthreads();
  if (w_loc == 0 && lane == 0) {
    const float val = (s_red[r_loc][0] + s_red[r_loc][1]) * outer;
    const size_t idx = size_t(t) * N + row;
    Y[idx] = add ? (Y[idx] + val) : val;
  }
}

// ---- Fused 257/258-CTA BF16 Router [256, 2048] + Shared Gate [2048] + Optional LNORD rot_in_a8 (0.000 ms FREE!) ----
template <bool UsePDL>
__global__ void __launch_bounds__(128, 6) k_moe_router_shgate_pdl(
    const uint16_t* __restrict__ W_router, const float* x, const float* __restrict__ sh_gate_w,
    float* __restrict__ rlog, float* __restrict__ sh_g_out,
    const int8_t* __restrict__ sg_in_opt, int8_t* __restrict__ qx_out, float* __restrict__ al_out) {
  __shared__ float s_red[4];
  const int tid = threadIdx.x;  // 0..127 (4 warps)
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int t = blockIdx.y;
  const float4* xp = reinterpret_cast<const float4*>(x + size_t(t) * 2048);

  if (blockIdx.x == 257) {
    // CTA 257 computes LNORD H512 rot_in_a8(x) in parallel with Router GEMV (0.000 ms overhead!)
    const uint32_t sg_mask = lb_load_sign16_mask(sg_in_opt + warp * 512, lane);
    if constexpr (UsePDL) lb_pdl_wait();
    const float* x_blk = x + size_t(t) * 2048 + warp * 512;
    float v[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int c = lane + 32 * i;
      v[i] = lb_apply_sign_bit(lb_ldca_f32(x_blk + c), sg_mask, i);
    }
    #pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float q = __shfl_xor_sync(0xffffffffu, v[i], h);
        v[i] = (lane & h) ? __fsub_rn(q, v[i]) : __fadd_rn(v[i], q);
      }
    }
    #pragma unroll
    for (int k = 1; k < 16; k <<= 1) {
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        if (!(i & k)) {
          const float a = v[i], b = v[i | k];
          v[i]     = __fadd_rn(a, b);
          v[i | k] = __fsub_rn(a, b);
        }
      }
    }
    unsigned mx = 0u;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      v[i] = __half2float(__float2half_rn(__fmul_rn(v[i], 0.044194173824159216f)));
      mx = max(mx, __float_as_uint(fabsf(v[i])));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const float al = __fdiv_rn(__uint_as_float(mx), 127.0f);
    if constexpr (UsePDL) lb_pdl_trigger();
    if (lane == 0) al_out[size_t(t) * 4 + warp] = al;
    int8_t* dst = qx_out + size_t(t) * 2048 + warp * 512;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float r = (al > 0.0f) ? __fdiv_rn(v[i], al) : 0.0f;
      int q = __float2int_rn(r);
      q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
      dst[lane + 32 * i] = static_cast<int8_t>(q);
    }
    return;
  }

  if (blockIdx.x == 256) {
    // CTA 256 computes shared expert sigmoid gate in parallel with wave 2 of router!
    const float4* w4 = reinterpret_cast<const float4*>(sh_gate_w);
    const float4 w0 = lb_ldro_f4(w4 + tid + 0);
    const float4 w1 = lb_ldro_f4(w4 + tid + 128);
    const float4 w2 = lb_ldro_f4(w4 + tid + 256);
    const float4 w3 = lb_ldro_f4(w4 + tid + 384);
    if constexpr (UsePDL) lb_pdl_wait();
    const float4 x0 = lb_ldca_f4(xp + tid + 0), x1 = lb_ldca_f4(xp + tid + 128);
    const float4 x2 = lb_ldca_f4(xp + tid + 256), x3 = lb_ldca_f4(xp + tid + 384);
    float acc = x0.x * w0.x + x0.y * w0.y + x0.z * w0.z + x0.w * w0.w +
                x1.x * w1.x + x1.y * w1.y + x1.z * w1.z + x1.w * w1.w +
                x2.x * w2.x + x2.y * w2.y + x2.z * w2.z + x2.w * w2.w +
                x3.x * w3.x + x3.y * w3.y + x3.z * w3.z + x3.w * w3.w;
    if constexpr (UsePDL) lb_pdl_trigger();
    acc = lb_warp_sum(acc);
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();
    if (tid == 0) {
      const float gt = s_red[0] + s_red[1] + s_red[2] + s_red[3];
      sh_g_out[t] = 1.0f / (1.0f + expf(-gt));
    }
    return;
  }

  const int row = blockIdx.x;
  const uint4* wp = reinterpret_cast<const uint4*>(W_router + size_t(row) * 2048);
  const uint4 w0 = lb_ldl2pf_u4(wp + tid);
  const uint4 w1 = lb_ldl2pf_u4(wp + tid + 128);
  if constexpr (UsePDL) lb_pdl_wait();

  auto dot8 = [](uint4 wv, float4 x0, float4 x1) {
    return __uint_as_float(wv.x << 16) * x0.x + __uint_as_float(wv.x & 0xFFFF0000u) * x0.y +
           __uint_as_float(wv.y << 16) * x0.z + __uint_as_float(wv.y & 0xFFFF0000u) * x0.w +
           __uint_as_float(wv.z << 16) * x1.x + __uint_as_float(wv.z & 0xFFFF0000u) * x1.y +
           __uint_as_float(wv.w << 16) * x1.z + __uint_as_float(wv.w & 0xFFFF0000u) * x1.w;
  };
  float acc = dot8(w0, lb_ldca_f4(xp + 2 * tid), lb_ldca_f4(xp + 2 * tid + 1)) +
              dot8(w1, lb_ldca_f4(xp + 2 * (tid + 128)), lb_ldca_f4(xp + 2 * (tid + 128) + 1));
  if constexpr (UsePDL) lb_pdl_trigger();
  acc = lb_warp_sum(acc);
  if (lane == 0) s_red[warp] = acc;
  __syncthreads();
  if (tid == 0) {
    rlog[size_t(t) * 256 + row] = s_red[0] + s_red[1] + s_red[2] + s_red[3];
  }
}

// ---- Zero-Spill Hardware REDUX.SYNC.MAX.U32 + VOTE.BALLOT Warp Top-8 Helper (E=256, 8 elems/lane) ----
// 100% bit-exact tie-breaking (smallest index wins): p[0..7] >= +0.0f -> u = float_as_uint(p) + 1u (0u = eliminated).
// Cuts 80 SHFL.BFLY + 40 compound compares down to 8 REDUX.MAX + 8 BALLOT + 8 SHFL.IDX with ZERO local spills!
template <bool FirePdlAt4>
__device__ __forceinline__ void q4_warp_top8_e256(
    float (&p)[8], int lane, float& my_v, uint32_t& my_i, float& wsum) {
  wsum = 0.0f;
  my_v = 0.0f;
  my_i = 0u;
  const int base_i = lane * 8;
#if Q4_HAS_SM80
  uint32_t u[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) u[i] = __float_as_uint(p[i]) + 1u;

  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    if constexpr (FirePdlAt4) {
      if (k == 4) lb_pdl_trigger();
    }
    uint32_t bv = u[0];
    int bi = base_i;
    #pragma unroll
    for (int i = 1; i < 8; ++i) {
      if (u[i] > bv) { bv = u[i]; bi = base_i + i; }
    }
    const uint32_t wmax = __reduce_max_sync(0xffffffffu, bv);
    const uint32_t mask = __ballot_sync(0xffffffffu, bv == wmax);
    const int win_lane  = __ffs(mask) - 1;
    const int win_bi    = __shfl_sync(0xffffffffu, bi, win_lane);
    if (lane == win_lane) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (win_bi == base_i + i) u[i] = 0u;
      }
    }
    const float fval = __uint_as_float(wmax - 1u);
    wsum += fval;
    if (lane == k) { my_v = fval; my_i = uint32_t(win_bi); }
  }
#else
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    if constexpr (FirePdlAt4) {
      if (k == 4) lb_pdl_trigger();
    }
    float bv = p[0];
    int bi = base_i;
    #pragma unroll
    for (int i = 1; i < 8; ++i) {
      if (p[i] > bv) { bv = p[i]; bi = base_i + i; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((bi >> 3) == lane) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (bi == base_i + i) p[i] = -2.0f;
      }
    }
    wsum += bv;
    if (lane == k) { my_v = bv; my_i = uint32_t(bi); }
  }
#endif
}

// ---- 1-WARP (32 threads) ZERO-SMEM ZERO-SYNC ZERO-SPILL Softmax + Top-8 Route for E=256 (< 1.0 us!) ----
template <bool UsePDL>
__global__ void __launch_bounds__(32, 1) k_moe_route_256_warp_pdl(
    const float* logits, uint32_t* __restrict__ eid, float* __restrict__ ew8) {
  const int t = blockIdx.x;
  const int lane = threadIdx.x;  // 0..31 -> 8 experts/lane = 256 experts!
  if constexpr (UsePDL) lb_pdl_wait();

  const float4* lp = reinterpret_cast<const float4*>(logits + size_t(t) * 256);
  const float4 v0 = lb_ldca_f4(lp + lane * 2 + 0);
  const float4 v1 = lb_ldca_f4(lp + lane * 2 + 1);
  float p[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};

  float mx = fmaxf(fmaxf(fmaxf(p[0], p[1]), fmaxf(p[2], p[3])),
                   fmaxf(fmaxf(p[4], p[5]), fmaxf(p[6], p[7])));
  mx = lb_warp_max(mx);

  float sm = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    p[i] = expf(p[i] - mx);
    sm += p[i];
  }
  const float inv_sm = 1.0f / lb_warp_sum(sm);
  #pragma unroll
  for (int i = 0; i < 8; ++i) p[i] *= inv_sm;

  float wsum, my_v;
  uint32_t my_i;
  q4_warp_top8_e256<UsePDL>(p, lane, my_v, my_i, wsum);
  if (lane < 8) {
    eid[size_t(t) * 8 + lane] = my_i;
    ew8[size_t(t) * 8 + lane] = my_v / fmaxf(wsum, 1e-20f);
  }
}

#if defined(YSKN_HIP_RDNA4)
// ---- 1-Kernel 64/65-CTA Zero-Spin Last-CTA M=1 Router + sh_gate + rot_in_a8 + Top-8 Route (0-ULP exact!) ----
// CTAs 0..63: 256 thr (2 groups x 4 warps) each compute 4 BF16 router rows reusing x[2048] across 2 rows;
//   last arriving CTA (atomicAdd==63) immediately runs 32-thr softmax + ballot top-8 in warp 0 (zero spin!).
// CTA 64 (when has_sh || do_rot): warps 0..3 compute sh_gate, warps 4..7 compute LNORD H512 rot_in_a8 in parallel!
__global__ void __launch_bounds__(256, 3) k_moe_router_route_m1_hip(
    const uint16_t* __restrict__ W_router, const float* __restrict__ x,
    const float* __restrict__ sh_gate_w, float* __restrict__ rlog,
    uint32_t* __restrict__ eid, float* __restrict__ ew8, float* __restrict__ sh_g_out,
    const int8_t* __restrict__ sg_in_opt, int8_t* __restrict__ qx_out, float* __restrict__ al_out,
    uint32_t* __restrict__ d_arrived) {
  __shared__ float s_red[4][4];
  __shared__ int s_is_last;

  const int bid  = static_cast<int>(blockIdx.x);
  const int tid  = threadIdx.x;  // 0..255
  const int warp = tid >> 5;     // 0..7
  const int lane = tid & 31;     // 0..31
  const float4* xp = reinterpret_cast<const float4*>(x);

  if (bid == 64) {
    if (tid < 128) {
      if (sh_gate_w != nullptr && sh_g_out != nullptr) {
        const float4* w4 = reinterpret_cast<const float4*>(sh_gate_w);
        const float4 w0 = lb_ldro_f4(w4 + tid + 0);
        const float4 w1 = lb_ldro_f4(w4 + tid + 128);
        const float4 w2 = lb_ldro_f4(w4 + tid + 256);
        const float4 w3 = lb_ldro_f4(w4 + tid + 384);
        const float4 x0 = lb_ldca_f4(xp + tid + 0),   x1 = lb_ldca_f4(xp + tid + 128);
        const float4 x2 = lb_ldca_f4(xp + tid + 256), x3 = lb_ldca_f4(xp + tid + 384);
        float acc = x0.x * w0.x + x0.y * w0.y + x0.z * w0.z + x0.w * w0.w +
                    x1.x * w1.x + x1.y * w1.y + x1.z * w1.z + x1.w * w1.w +
                    x2.x * w2.x + x2.y * w2.y + x2.z * w2.z + x2.w * w2.w +
                    x3.x * w3.x + x3.y * w3.y + x3.z * w3.z + x3.w * w3.w;
        acc = lb_warp_sum(acc);
        if (lane == 0) s_red[0][warp] = acc;
      }
    } else if (sg_in_opt != nullptr && qx_out != nullptr && al_out != nullptr) {
      const int rwarp = warp - 4;  // 0..3
      const uint32_t sg_mask = lb_load_sign16_mask(sg_in_opt + rwarp * 512, lane);
      const float* x_blk = x + rwarp * 512;
      float v[16];
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int c = lane + 32 * i;
        v[i] = lb_apply_sign_bit(lb_ldca_f32(x_blk + c), sg_mask, i);
      }
      #pragma unroll
      for (int h = 1; h < 32; h <<= 1) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
          const float q = __shfl_xor_sync(0xffffffffu, v[i], h);
          v[i] = (lane & h) ? __fsub_rn(q, v[i]) : __fadd_rn(v[i], q);
        }
      }
      #pragma unroll
      for (int k = 1; k < 16; k <<= 1) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
          if (!(i & k)) {
            const float a = v[i], b = v[i | k];
            v[i]     = __fadd_rn(a, b);
            v[i | k] = __fsub_rn(a, b);
          }
        }
      }
      unsigned mx = 0u;
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        v[i] = __half2float(__float2half_rn(__fmul_rn(v[i], 0.044194173824159216f)));
        mx = max(mx, __float_as_uint(fabsf(v[i])));
      }
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      const float al = __fdiv_rn(__uint_as_float(mx), 127.0f);
      if (lane == 0) al_out[rwarp] = al;
      int8_t* dst = qx_out + rwarp * 512;
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float r = (al > 0.0f) ? __fdiv_rn(v[i], al) : 0.0f;
        int q = __float2int_rn(r);
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        dst[lane + 32 * i] = static_cast<int8_t>(q);
      }
    }
    __syncthreads();
    if (tid == 0 && sh_gate_w != nullptr && sh_g_out != nullptr) {
      const float gt = s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3];
      sh_g_out[0] = 1.0f / (1.0f + expf(-gt));
    }
    return;
  }

  const int grp   = tid >> 7;   // 0..1
  const int ltid  = tid & 127;  // 0..127
  const int lwarp = ltid >> 5;  // 0..3
  const int row0  = bid * 4 + grp;
  const int row1  = bid * 4 + 2 + grp;

  // Load cached x first (avoid FIFO vmcnt stall behind GDDR6 NT weight loads!), then issue both rows' NT weights.
  const float4 x0 = lb_ldca_f4(xp + 2 * ltid);
  const float4 x1 = lb_ldca_f4(xp + 2 * ltid + 1);
  const float4 x2 = lb_ldca_f4(xp + 2 * (ltid + 128));
  const float4 x3 = lb_ldca_f4(xp + 2 * (ltid + 128) + 1);

  const uint4* wp0 = reinterpret_cast<const uint4*>(W_router + size_t(row0) * 2048);
  const uint4* wp1 = reinterpret_cast<const uint4*>(W_router + size_t(row1) * 2048);
  const uint4 w0a = q4_lm_nt_u4_hip(wp0 + ltid);
  const uint4 w0b = q4_lm_nt_u4_hip(wp0 + ltid + 128);
  const uint4 w1a = q4_lm_nt_u4_hip(wp1 + ltid);
  const uint4 w1b = q4_lm_nt_u4_hip(wp1 + ltid + 128);

  auto dot8 = [](uint4 wv, float4 a0, float4 a1) {
    return __uint_as_float(wv.x << 16) * a0.x + __uint_as_float(wv.x & 0xFFFF0000u) * a0.y +
           __uint_as_float(wv.y << 16) * a0.z + __uint_as_float(wv.y & 0xFFFF0000u) * a0.w +
           __uint_as_float(wv.z << 16) * a1.x + __uint_as_float(wv.z & 0xFFFF0000u) * a1.y +
           __uint_as_float(wv.w << 16) * a1.z + __uint_as_float(wv.w & 0xFFFF0000u) * a1.w;
  };

  const float acc0 = lb_warp_sum(dot8(w0a, x0, x1) + dot8(w0b, x2, x3));
  const float acc1 = lb_warp_sum(dot8(w1a, x0, x1) + dot8(w1b, x2, x3));
  if (lane == 0) {
    s_red[grp][lwarp]     = acc0;
    s_red[2 + grp][lwarp] = acc1;
  }
  __syncthreads();

  if (tid == 0) {
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const float val = s_red[r][0] + s_red[r][1] + s_red[r][2] + s_red[r][3];
      __hip_atomic_store(rlog + bid * 4 + r, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __threadfence();
    const uint32_t prev = __hip_atomic_fetch_add(
        reinterpret_cast<unsigned*>(d_arrived), 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    if (prev == 63u) {
      __hip_atomic_store(reinterpret_cast<unsigned*>(d_arrived), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      s_is_last = 1;
    } else {
      s_is_last = 0;
    }
  }
  __syncthreads();

  if (s_is_last && tid < 32) {
    float p[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      p[i] = __hip_atomic_load(rlog + lane * 8 + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    float mx = fmaxf(fmaxf(fmaxf(p[0], p[1]), fmaxf(p[2], p[3])),
                     fmaxf(fmaxf(p[4], p[5]), fmaxf(p[6], p[7])));
    mx = lb_warp_max(mx);

    float sm = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      p[i] = expf(p[i] - mx);
      sm += p[i];
    }
    const float inv_sm = 1.0f / lb_warp_sum(sm);
    #pragma unroll
    for (int i = 0; i < 8; ++i) p[i] *= inv_sm;

    uint32_t u[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) u[i] = __float_as_uint(p[i]) + 1u;
    float wsum = 0.0f, my_v = 0.0f;
    uint32_t my_i = 0u;
    const int base_i = lane * 8;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      uint32_t bv = u[0];
      int bi = base_i;
      #pragma unroll
      for (int i = 1; i < 8; ++i) {
        if (u[i] > bv) { bv = u[i]; bi = base_i + i; }
      }
      uint32_t wmax = bv;
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) wmax = max(wmax, __shfl_xor_sync(0xffffffffu, wmax, o));
      const uint32_t mask = __ballot_sync(0xffffffffu, bv == wmax);
      const int win_lane  = __ffs(static_cast<int>(mask)) - 1;
      const int win_bi    = __shfl_sync(0xffffffffu, bi, win_lane);
      if (lane == win_lane) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          if (win_bi == base_i + i) u[i] = 0u;
        }
      }
      const float fval = __uint_as_float(wmax - 1u);
      wsum += fval;
      if (lane == k) { my_v = fval; my_i = uint32_t(win_bi); }
    }
    if (lane < 8) {
      eid[lane] = my_i;
      ew8[lane] = my_v / fmaxf(wsum, 1e-20f);
    }
  }
}
#endif

// ---- Single-Read BF16 Tensor Core Router (T = 2..8, 8x Less Weight BW: 336 MB -> 42 MB/rnd!) ----
// Uses hi+lo BF16 residual MMA on x_f32 (0 extra weight reads, ~15-bit mantissa -> 100% exact v0.6.4 parity!)
// SK_CTA=4 (exact v0.6.4 FP32 reduction order!) + 4-SHFL butterfly W-transpose + 0 x-SHFL direct f2 loads!
__device__ __forceinline__ void q4_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if Q4_HAS_SM80
#if defined(YSKN_HIP_RDNA4)
  { float _c[4] = {d0, d1, d2, d3}; const unsigned _a[4] = {a0, a1, a2, a3}; yskn_hip::mma_bf16(_c, _a, b0, b1); d0 = _c[0]; d1 = _c[1]; d2 = _c[2]; d3 = _c[3]; }
#else
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
#else
  // Exact FP32 FMA fallback preserving full BF16 dynamic range (V100 sm_70 & AMD RDNA3/4)
  const int tig = static_cast<int>(threadIdx.x) & 3;
  const float a0x = __uint_as_float(a0 << 16), a0y = __uint_as_float(a0 & 0xFFFF0000u);
  const float a2x = __uint_as_float(a2 << 16), a2y = __uint_as_float(a2 & 0xFFFF0000u);
  const float a1x = __uint_as_float(a1 << 16), a1y = __uint_as_float(a1 & 0xFFFF0000u);
  const float a3x = __uint_as_float(a3 << 16), a3y = __uint_as_float(a3 & 0xFFFF0000u);
  float r0_e[4], r0_o[4], r1_e[4], r1_o[4];
  #pragma unroll
  for (int g = 0; g < 4; ++g) {
    const int ce = ((2 * g) << 2) | tig;
    const uint32_t be0 = __shfl_sync(0xffffffffu, b0, ce);
    const uint32_t be1 = __shfl_sync(0xffffffffu, b1, ce);
    const float be0x = __uint_as_float(be0 << 16), be0y = __uint_as_float(be0 & 0xFFFF0000u);
    const float be1x = __uint_as_float(be1 << 16), be1y = __uint_as_float(be1 & 0xFFFF0000u);
    r0_e[g] = fmaf(a2y, be1y, fmaf(a2x, be1x, fmaf(a0y, be0y, a0x * be0x)));
    r1_e[g] = fmaf(a3y, be1y, fmaf(a3x, be1x, fmaf(a1y, be0y, a1x * be0x)));

    const int co = ((2 * g + 1) << 2) | tig;
    const uint32_t bo0 = __shfl_sync(0xffffffffu, b0, co);
    const uint32_t bo1 = __shfl_sync(0xffffffffu, b1, co);
    const float bo0x = __uint_as_float(bo0 << 16), bo0y = __uint_as_float(bo0 & 0xFFFF0000u);
    const float bo1x = __uint_as_float(bo1 << 16), bo1y = __uint_as_float(bo1 & 0xFFFF0000u);
    r0_o[g] = fmaf(a2y, bo1y, fmaf(a2x, bo1x, fmaf(a0y, bo0y, a0x * bo0x)));
    r1_o[g] = fmaf(a3y, bo1y, fmaf(a3x, bo1x, fmaf(a1y, bo0y, a1x * bo0x)));
  }
  d0 += lb_reduce_scatter4_f32(r0_e[0], r0_e[1], r0_e[2], r0_e[3], tig);
  d1 += lb_reduce_scatter4_f32(r0_o[0], r0_o[1], r0_o[2], r0_o[3], tig);
  d2 += lb_reduce_scatter4_f32(r1_e[0], r1_e[1], r1_e[2], r1_e[3], tig);
  d3 += lb_reduce_scatter4_f32(r1_o[0], r1_o[1], r1_o[2], r1_o[3], tig);
#endif
}

__device__ __forceinline__ void q4_f32x2_to_bf16x2_hilo(
    float a, float b, uint32_t& hi_u32, uint32_t& lo_u32) {
#if !Q4_PORTABLE_BF16
  const __nv_bfloat162 hi = __floats2bfloat162_rn(a, b);
  const float2 fh = __bfloat1622float2(hi);
  const __nv_bfloat162 lo = __floats2bfloat162_rn(a - fh.x, b - fh.y);
  memcpy(&hi_u32, &hi, 4);
  memcpy(&lo_u32, &lo, 4);
#else
  const uint16_t ha = lb_f32_to_bf16_rne(a);
  const uint16_t hb = lb_f32_to_bf16_rne(b);
  hi_u32 = static_cast<uint32_t>(ha) | (static_cast<uint32_t>(hb) << 16);
  const float fa = __uint_as_float(static_cast<uint32_t>(ha) << 16);
  const float fb = __uint_as_float(static_cast<uint32_t>(hb) << 16);
  lo_u32 = lb_pack_bf16x2(a - fa, b - fb);
#endif
}

template <int SK_CTA, bool UsePDL, int R_MAX = 8>
__global__ void __launch_bounds__(128, 4) k_moe_router_bf16_tc_m8_pdl(
    const uint16_t* __restrict__ W_router, const float* x, const float* __restrict__ sh_gate_w,
    float* __restrict__ rlog_part, float* __restrict__ sh_g_out,
    const int8_t* __restrict__ sg_in_opt, int8_t* __restrict__ qx_out, float* __restrict__ al_out,
    int T, int n_sh_ctas) {
  constexpr int ROUTER_CTAS = 16 * SK_CTA;
#if Q4_HAS_SM80
  constexpr int K_PER_WARP  = 2048 / (SK_CTA * 4);
  constexpr int CHUNKS32    = K_PER_WARP / 32;
#endif

  __shared__ float s_red[4][128];

  const int bid  = static_cast<int>(blockIdx.x);
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // 1) Fused LNORD H512 rot_in_a8 CTAs (1 CTA per token, 1-reg sign mask, 0.000 ms overhead!)
  if (bid >= ROUTER_CTAS + n_sh_ctas) {
    const int t = bid - (ROUTER_CTAS + n_sh_ctas);
    const uint32_t sg_mask = lb_load_sign16_mask(sg_in_opt + warp * 512, lane);
    if constexpr (UsePDL) lb_pdl_wait();

    const float* x_blk = x + size_t(t) * 2048 + warp * 512;
    float v[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      v[i] = lb_apply_sign_bit(lb_ldca_f32(x_blk + lane + 32 * i), sg_mask, i);
    }
    #pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float q = __shfl_xor_sync(0xffffffffu, v[i], h);
        v[i] = (lane & h) ? __fsub_rn(q, v[i]) : __fadd_rn(v[i], q);
      }
    }
    #pragma unroll
    for (int k = 1; k < 16; k <<= 1) {
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        if (!(i & k)) {
          const float a = v[i], b = v[i | k];
          v[i]     = __fadd_rn(a, b);
          v[i | k] = __fsub_rn(a, b);
        }
      }
    }
    unsigned mx = 0u;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      v[i] = __half2float(__float2half_rn(__fmul_rn(v[i], 0.044194173824159216f)));
      mx = max(mx, __float_as_uint(fabsf(v[i])));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const float al = __fdiv_rn(__uint_as_float(mx), 127.0f);
    if constexpr (UsePDL) lb_pdl_trigger();
    if (lane == 0) al_out[size_t(t) * 4 + warp] = al;
    int8_t* dst = qx_out + size_t(t) * 2048 + warp * 512;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float r = (al > 0.0f) ? __fdiv_rn(v[i], al) : 0.0f;
      int q = __float2int_rn(r);
      q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
      dst[lane + 32 * i] = static_cast<int8_t>(q);
    }
    return;
  }

  // 2) Parallel T-CTA Shared Expert sigmoid gate (1 CTA per token, pre-PDL volatile prefetch!)
  if (bid >= ROUTER_CTAS) {
    const int t = bid - ROUTER_CTAS;
    const float4* w4 = reinterpret_cast<const float4*>(sh_gate_w);
    const float4 w0 = lb_ldro_f4(w4 + tid + 0);
    const float4 w1 = lb_ldro_f4(w4 + tid + 128);
    const float4 w2 = lb_ldro_f4(w4 + tid + 256);
    const float4 w3 = lb_ldro_f4(w4 + tid + 384);
    if constexpr (UsePDL) lb_pdl_wait();

    const float4* xp = reinterpret_cast<const float4*>(x + size_t(t) * 2048);
    const float4 x0 = lb_ldca_f4(xp + tid + 0),   x1 = lb_ldca_f4(xp + tid + 128);
    const float4 x2 = lb_ldca_f4(xp + tid + 256), x3 = lb_ldca_f4(xp + tid + 384);
    float acc = x0.x * w0.x + x0.y * w0.y + x0.z * w0.z + x0.w * w0.w +
                x1.x * w1.x + x1.y * w1.y + x1.z * w1.z + x1.w * w1.w +
                x2.x * w2.x + x2.y * w2.y + x2.z * w2.z + x2.w * w2.w +
                x3.x * w3.x + x3.y * w3.y + x3.z * w3.z + x3.w * w3.w;
    if constexpr (UsePDL) lb_pdl_trigger();
    acc = lb_warp_sum(acc);
    if (lane == 0) s_red[warp][0] = acc;
    __syncthreads();
    if (tid == 0) {
      const float gt = s_red[0][0] + s_red[1][0] + s_red[2][0] + s_red[3][0];
      sh_g_out[t] = 1.0f / (1.0f + expf(-gt));
    }
    return;
  }

  // 3) Single-Read BF16 Tensor Core Router (reads 1.05 MB W_router ONCE for all T <= 8 tokens!)
  const int r_base = (bid & 15) * 16;
  const int ks     = bid >> 4;
#if !Q4_HAS_SM80
  // V100/AMD direct FP32 FMA path: each warp owns 4 rows over ks K-slice (0 MMA shuffles, 0 s_red, full FP32!)
  constexpr int K_SLICE = 2048 / SK_CTA;  // 512 for SK_CTA=4
  constexpr int U4_SLICE = K_SLICE >> 3;  // 64 uint4s (8 bf16 each)
  const int k_base = ks * K_SLICE;
  const uint4* W_u4 = reinterpret_cast<const uint4*>(W_router);
  const float4* X_f4 = reinterpret_cast<const float4*>(x);
  auto dot8_bf16 = [](uint4 wv, float4 x0, float4 x1) {
    float a = __uint_as_float(wv.x << 16) * x0.x;
    a = fmaf(__uint_as_float(wv.x & 0xFFFF0000u), x0.y, a);
    a = fmaf(__uint_as_float(wv.y << 16), x0.z, a);
    a = fmaf(__uint_as_float(wv.y & 0xFFFF0000u), x0.w, a);
    a = fmaf(__uint_as_float(wv.z << 16), x1.x, a);
    a = fmaf(__uint_as_float(wv.z & 0xFFFF0000u), x1.y, a);
    a = fmaf(__uint_as_float(wv.w << 16), x1.z, a);
    a = fmaf(__uint_as_float(wv.w & 0xFFFF0000u), x1.w, a);
    return a;
  };
  #pragma unroll 1
  for (int rl = 0; rl < 4; ++rl) {
    const int row = r_base + warp * 4 + rl;
    const uint4* wp = W_u4 + size_t(row) * 256 + (k_base >> 3);
    float acc[R_MAX];
    #pragma unroll
    for (int t = 0; t < R_MAX; ++t) acc[t] = 0.0f;
    #pragma unroll 1
    for (int c = lane; c < U4_SLICE; c += 32) {
      const uint4 wv = lb_ldl2pf_u4(wp + c);
      const int f4_off = (k_base >> 2) + c * 2;
      #pragma unroll
      for (int t = 0; t < R_MAX; ++t) {
        if (t < T) {
          const float4* xp = X_f4 + size_t(t) * 512 + f4_off;
          acc[t] += dot8_bf16(wv, lb_ldca_f4(xp), lb_ldca_f4(xp + 1));
        }
      }
    }
    #pragma unroll
    for (int t = 0; t < R_MAX; ++t) {
      if (t < T) {
        const float s = lb_warp_sum(acc[t]);
        if (lane == 0) rlog_part[(size_t(ks) * T + t) * 256 + row] = s;
      }
    }
  }
#else
  const int gi     = lane >> 2;  // 0..7
  const int tig    = lane & 3;   // 0..3
  const int r0     = r_base + gi;
  const int r1     = r0 + 8;
  const int k_warp = (ks * 4 + warp) * K_PER_WARP;

  const uint4* wp0 = reinterpret_cast<const uint4*>(W_router + size_t(r0) * 2048 + k_warp);
  const uint4* wp1 = reinterpret_cast<const uint4*>(W_router + size_t(r1) * 2048 + k_warp);

  // Preload 100% of W_router slice BEFORE PDL wait!
  uint4 w0[CHUNKS32], w1[CHUNKS32];
  #pragma unroll
  for (int c = 0; c < CHUNKS32; ++c) {
    w0[c] = lb_ldl2pf_u4(wp0 + c * 4 + tig);
    w1[c] = lb_ldl2pf_u4(wp1 + c * 4 + tig);
  }
  if constexpr (UsePDL) lb_pdl_wait();

  #pragma unroll
  for (int t0 = 0; t0 < R_MAX; t0 += 8) {
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int t_gi = t0 + gi;
    const float* x_tok = (t_gi < T) ? (x + size_t(t_gi) * 2048 + k_warp) : nullptr;

    #pragma unroll
    for (int c = 0; c < CHUNKS32; ++c) {
      // 4-SHFL butterfly 4x4 transpose (4x fewer SHFLs than pick4!)
      const uint4 tw0 = lb_transpose4x4_u4(w0[c], tig);
      const uint4 tw1 = lb_transpose4x4_u4(w1[c], tig);
      const float2* x_c2 = x_tok ? reinterpret_cast<const float2*>(x_tok + c * 32) : nullptr;

      // Sub-step s = 0 (cols 0..15) — direct float2 B-fragment loads: ZERO x-SHFLs!
      {
        const float2 xv0 = x_c2 ? lb_ldca_f2(x_c2 + tig)     : make_float2(0.0f, 0.0f);
        const float2 xv1 = x_c2 ? lb_ldca_f2(x_c2 + 4 + tig) : make_float2(0.0f, 0.0f);
        uint32_t b0_hi, b0_lo, b1_hi, b1_lo;
        q4_f32x2_to_bf16x2_hilo(xv0.x, xv0.y, b0_hi, b0_lo);
        q4_f32x2_to_bf16x2_hilo(xv1.x, xv1.y, b1_hi, b1_lo);
        q4_mma_m16n8k16_bf16(d0, d1, d2, d3, tw0.x, tw1.x, tw0.y, tw1.y, b0_hi, b1_hi);
        q4_mma_m16n8k16_bf16(d0, d1, d2, d3, tw0.x, tw1.x, tw0.y, tw1.y, b0_lo, b1_lo);
      }
      // Sub-step s = 1 (cols 16..31)
      {
        const float2 xv0 = x_c2 ? lb_ldca_f2(x_c2 + 8 + tig)  : make_float2(0.0f, 0.0f);
        const float2 xv1 = x_c2 ? lb_ldca_f2(x_c2 + 12 + tig) : make_float2(0.0f, 0.0f);
        uint32_t b0_hi, b0_lo, b1_hi, b1_lo;
        q4_f32x2_to_bf16x2_hilo(xv0.x, xv0.y, b0_hi, b0_lo);
        q4_f32x2_to_bf16x2_hilo(xv1.x, xv1.y, b1_hi, b1_lo);
        q4_mma_m16n8k16_bf16(d0, d1, d2, d3, tw0.z, tw1.z, tw0.w, tw1.w, b0_hi, b1_hi);
        q4_mma_m16n8k16_bf16(d0, d1, d2, d3, tw0.z, tw1.z, tw0.w, tw1.w, b0_lo, b1_lo);
      }
    }

    // Wake Stage 2 route+group early onto one of the 26 free SMs to zero s_mask[256] during final epilogue!
    if constexpr (UsePDL) {
      if (t0 + 8 >= R_MAX) lb_pdl_trigger();
    }

    const int c0 = 2 * tig, c1 = c0 + 1;
    s_red[warp][c0 * 16 + gi]     = d0;
    s_red[warp][c1 * 16 + gi]     = d1;
    s_red[warp][c0 * 16 + gi + 8] = d2;
    s_red[warp][c1 * 16 + gi + 8] = d3;
    __syncthreads();

    const int tok   = tid >> 4;  // 0..7
    const int rloc  = tid & 15;  // 0..15
    const int t_out = t0 + tok;
    if (t_out < T) {
      rlog_part[(size_t(ks) * T + t_out) * 256 + r_base + rloc] =
          s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
    }
    if (t0 + 8 < R_MAX) __syncthreads();
  }
#endif
}

// ---- Fused 1-CTA (256 thr) Split-K Reduce + 8-Token Parallel Warp Softmax/Top-8 + Zero-Loop Bitmask Grouping (PDL!) ----
// Templated on DoGroup to eliminate I-cache code duplication, zero stack spills on all archs, hardware REDUX.MAX Top-8!
template <int SK_CTA, bool DoGroup, bool UsePDL>
__global__ void __launch_bounds__(256, 2) k_moe_route_and_group_m8_pdl(
    const float* rlog_part, uint32_t* __restrict__ eid, float* __restrict__ ew8, int T,
    int32_t* __restrict__ gcount, int32_t* __restrict__ gexp,
    int32_t* __restrict__ goff, int32_t* __restrict__ gpairs) {
#if defined(YSKN_HIP_RDNA4)
  __shared__ unsigned long long s_mask[DoGroup ? 256 : 1][2];
#else
  __shared__ unsigned long long s_mask[DoGroup ? 256 : 1];
#endif
  __shared__ int32_t s_poff[8], s_eoff[8];
  (void)s_mask; (void)s_poff; (void)s_eoff;

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
#if defined(YSKN_HIP_RDNA4)
  if constexpr (DoGroup) { s_mask[tid][0] = 0ull; s_mask[tid][1] = 0ull; }
#else
  if constexpr (DoGroup) s_mask[tid] = 0ull;
#endif
  if constexpr (UsePDL) lb_pdl_wait();
  if constexpr (DoGroup) __syncthreads();

  // Phase 1: 8 warps compute Top-8 softmax for up to 16 (RDNA4) / 8 (CUDA) tokens
#if defined(YSKN_HIP_RDNA4)
  for (int tok = warp; tok < T; tok += 8) {
#else
  if (warp < T) {
    const int tok = warp;
#endif
    float p[8];
    if constexpr (SK_CTA == 8) {
      // Pairwise accumulation matches SK=4 partial boundaries for ultra-tight FP32 accuracy!
      const float4* lp0 = reinterpret_cast<const float4*>(rlog_part + (size_t(0) * T + tok) * 256);
      const float4* lp1 = reinterpret_cast<const float4*>(rlog_part + (size_t(1) * T + tok) * 256);
      const float4 a0 = lb_ldca_f4(lp0 + lane * 2 + 0), a1 = lb_ldca_f4(lp0 + lane * 2 + 1);
      const float4 b0 = lb_ldca_f4(lp1 + lane * 2 + 0), b1 = lb_ldca_f4(lp1 + lane * 2 + 1);
      p[0] = a0.x + b0.x; p[1] = a0.y + b0.y; p[2] = a0.z + b0.z; p[3] = a0.w + b0.w;
      p[4] = a1.x + b1.x; p[5] = a1.y + b1.y; p[6] = a1.z + b1.z; p[7] = a1.w + b1.w;
      #pragma unroll
      for (int ks = 2; ks < 8; ks += 2) {
        const float4* pa = reinterpret_cast<const float4*>(rlog_part + (size_t(ks) * T + tok) * 256);
        const float4* pb = reinterpret_cast<const float4*>(rlog_part + (size_t(ks + 1) * T + tok) * 256);
        const float4 va0 = lb_ldca_f4(pa + lane * 2 + 0), va1 = lb_ldca_f4(pa + lane * 2 + 1);
        const float4 vb0 = lb_ldca_f4(pb + lane * 2 + 0), vb1 = lb_ldca_f4(pb + lane * 2 + 1);
        p[0] += (va0.x + vb0.x); p[1] += (va0.y + vb0.y); p[2] += (va0.z + vb0.z); p[3] += (va0.w + vb0.w);
        p[4] += (va1.x + vb1.x); p[5] += (va1.y + vb1.y); p[6] += (va1.z + vb1.z); p[7] += (va1.w + vb1.w);
      }
    } else {
      const float4* lp0 = reinterpret_cast<const float4*>(rlog_part + size_t(tok) * 256);
      const float4 f0 = lb_ldca_f4(lp0 + lane * 2 + 0);
      const float4 f1 = lb_ldca_f4(lp0 + lane * 2 + 1);
      p[0] = f0.x; p[1] = f0.y; p[2] = f0.z; p[3] = f0.w;
      p[4] = f1.x; p[5] = f1.y; p[6] = f1.z; p[7] = f1.w;
      #pragma unroll
      for (int ks = 1; ks < SK_CTA; ++ks) {
        const float4* lp = reinterpret_cast<const float4*>(rlog_part + (size_t(ks) * T + tok) * 256);
        const float4 v0 = lb_ldca_f4(lp + lane * 2 + 0);
        const float4 v1 = lb_ldca_f4(lp + lane * 2 + 1);
        p[0] += v0.x; p[1] += v0.y; p[2] += v0.z; p[3] += v0.w;
        p[4] += v1.x; p[5] += v1.y; p[6] += v1.z; p[7] += v1.w;
      }
    }

    float mx = fmaxf(fmaxf(fmaxf(p[0], p[1]), fmaxf(p[2], p[3])),
                     fmaxf(fmaxf(p[4], p[5]), fmaxf(p[6], p[7])));
    mx = lb_warp_max(mx);

    float sm = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      p[i] = expf(p[i] - mx);
      sm += p[i];
    }
    const float inv_sm = 1.0f / lb_warp_sum(sm);
    #pragma unroll
    for (int i = 0; i < 8; ++i) p[i] *= inv_sm;

    float wsum, my_v;
    uint32_t my_i;
    q4_warp_top8_e256<UsePDL && !DoGroup>(p, lane, my_v, my_i, wsum);
    if (lane < 8) {
      eid[size_t(tok) * 8 + lane] = my_i;
      ew8[size_t(tok) * 8 + lane] = my_v / fmaxf(wsum, 1e-20f);
#if defined(YSKN_HIP_RDNA4)
      if constexpr (DoGroup) atomicOr(&s_mask[my_i][tok >> 3], 1ull << ((tok & 7) * 8 + lane));
#else
      if constexpr (DoGroup) atomicOr(&s_mask[my_i], 1ull << (tok * 8 + lane));
#endif
    }
  }

  // Phase 2: Zero-loop 64-bit bitmask expert grouping in SMEM (__popcll + __ffsll -> ~15 cycles!)
  if constexpr (DoGroup) {
    __syncthreads();
    if constexpr (UsePDL) lb_pdl_trigger();  // Wake W13 CTAs early to preload 8 KiB s_lut!
#if defined(YSKN_HIP_RDNA4)
    unsigned long long m0 = s_mask[tid][0];
    unsigned long long m1 = s_mask[tid][1];
    const int32_t cnt = __popcll(m0) + __popcll(m1);
    const int32_t act = ((m0 | m1) != 0ull) ? 1 : 0;
#else
    unsigned long long m = s_mask[tid];
    const int32_t cnt = __popcll(m);
    const int32_t act = (m != 0ull) ? 1 : 0;
#endif
    int32_t pin = cnt, ein = act;
    #pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
      const int32_t up = __shfl_up_sync(0xffffffffu, pin, off);
      const int32_t ue = __shfl_up_sync(0xffffffffu, ein, off);
      if (lane >= off) { pin += up; ein += ue; }
    }
    if (lane == 31) { s_poff[warp] = pin; s_eoff[warp] = ein; }
    __syncthreads();
    int32_t pbase = 0, ebase = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) if (w < warp) { pbase += s_poff[w]; ebase += s_eoff[w]; }
    const int32_t p0 = pbase + (pin - cnt), e0 = ebase + (ein - act);
#if defined(YSKN_HIP_RDNA4)
    if ((m0 | m1) != 0ull) {
      gexp[e0] = tid;
      goff[e0] = p0;
      int32_t wp = p0;
      while (m0) {
        gpairs[wp++] = __ffsll(static_cast<long long>(m0)) - 1;
        m0 &= (m0 - 1ull);
      }
      while (m1) {
        gpairs[wp++] = 64 + __ffsll(static_cast<long long>(m1)) - 1;
        m1 &= (m1 - 1ull);
      }
    }
#else
    if (m != 0ull) {
      gexp[e0] = tid;
      goff[e0] = p0;
      int32_t wp = p0;
      while (m) {
        gpairs[wp++] = __ffsll(static_cast<long long>(m)) - 1;
        m &= (m - 1ull);
      }
    }
#endif
    if (tid == 255) {
      const int32_t u = ebase + ein;
      goff[u] = pbase + pin;
      *gcount = u;
    }
  }
}

// ---- Weight-Reuse Batched Linear (T >= 2, tile up to 8 tokens/CTA -> single-unpack 8x reuse!) ----
__device__ __forceinline__ void q4_fp4_unpack8_h2(uint32_t w0, __half2 (&d)[4]) {
  d[0] = lb_e2m1x2_to_h2(w0);
  d[1] = lb_e2m1x2_to_h2(w0 >> 8);
  d[2] = lb_e2m1x2_to_h2(w0 >> 16);
  d[3] = lb_e2m1x2_to_h2(w0 >> 24);
}
__device__ __forceinline__ float q4_dot8_unpacked_u4(const __half2 (&d)[4], uint4 xa) {
  __half2 a0 = __hmul2(d[0], lb_u32_as_h2(xa.x));
  __half2 a1 = __hmul2(d[1], lb_u32_as_h2(xa.y));
  a0 = __hfma2(d[2], lb_u32_as_h2(xa.z), a0);
  a1 = __hfma2(d[3], lb_u32_as_h2(xa.w), a1);
  const __half2 s = __hadd2(a0, a1);
  return __half2float(s.x) + __half2float(s.y);
}

__global__ void __launch_bounds__(128) k_linear_nvfp4_batch8(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, const float* __restrict__ Wout,
    const __half2* __restrict__ Xh2, float* __restrict__ Y, int N, int K, int T, bool add) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp;
  const int t0 = blockIdx.y * 8;
  if (row >= N || t0 >= T) return;
  const int mt = min(8, T - t0);
  const int half_k = K >> 1;
  const int b32 = K >> 5;
  const float outer = __ldg(Wout);
  const uint4* wp = reinterpret_cast<const uint4*>(W + size_t(row) * half_k);
  const uint16_t* sp = reinterpret_cast<const uint16_t*>(Ws + size_t(row) * (K >> 4));
  const uint4* x_u4 = reinterpret_cast<const uint4*>(Xh2);
  const int x_stride_u4 = K >> 3;

  float acc[8] = {};
  for (int b = lane; b < b32; b += 32) {
    const uint4 wv = lb_ldl2pf_u4(wp + b);
    const float2 sc = lb_e4m3x2_f2(__ldg(sp + b));
    __half2 d[4];
    q4_fp4_unpack8_h2(wv.x, d);
    #pragma unroll
    for (int m = 0; m < 8; ++m) if (m < mt) acc[m] = fmaf(q4_dot8_unpacked_u4(d, lb_ldca_u4(x_u4 + size_t(t0 + m) * x_stride_u4 + 4 * b + 0)), sc.x, acc[m]);
    q4_fp4_unpack8_h2(wv.y, d);
    #pragma unroll
    for (int m = 0; m < 8; ++m) if (m < mt) acc[m] = fmaf(q4_dot8_unpacked_u4(d, lb_ldca_u4(x_u4 + size_t(t0 + m) * x_stride_u4 + 4 * b + 1)), sc.x, acc[m]);
    q4_fp4_unpack8_h2(wv.z, d);
    #pragma unroll
    for (int m = 0; m < 8; ++m) if (m < mt) acc[m] = fmaf(q4_dot8_unpacked_u4(d, lb_ldca_u4(x_u4 + size_t(t0 + m) * x_stride_u4 + 4 * b + 2)), sc.y, acc[m]);
    q4_fp4_unpack8_h2(wv.w, d);
    #pragma unroll
    for (int m = 0; m < 8; ++m) if (m < mt) acc[m] = fmaf(q4_dot8_unpacked_u4(d, lb_ldca_u4(x_u4 + size_t(t0 + m) * x_stride_u4 + 4 * b + 3)), sc.y, acc[m]);
  }
  #pragma unroll
  for (int m = 0; m < 8; ++m) {
    if (m < mt) {
      const float s = lb_warp_sum(acc[m]) * outer;
      if (lane == 0) {
        const size_t idx = size_t(t0 + m) * N + row;
        Y[idx] = add ? (Y[idx] + s) : s;
      }
    }
  }
}

// ---- Ultra-Fast Prefill BF16 Tensor Core GEMM (T >= 16, BM=64 rows x BN=32 tokens x BK=32) ----
// FMT: 0=NVFP4, 1=Q8_32, 2=BF16, 3=MXFP8. Zero overflow (BF16 dynamic range!), 32x weight reuse, 209 TFLOPS TC!
__device__ __forceinline__ uint32_t q4_pack_bf16x2(float a, float b) {
  return lb_pack_bf16x2(a, b);
}

__device__ __forceinline__ uint32_t q4_fp4_byte_to_bf16x2(uint8_t byte, float sc) {
  const __half2 h2 = lb_e2m1x2_to_h2(byte);
  const float2 f2 = __half22float2(h2);
  return lb_pack_bf16x2(f2.x * sc, f2.y * sc);
}

__device__ __forceinline__ uint32_t q4_mxfp8_pair_to_bf16x2(uint16_t raw2, float sc) {
  const float2 f2 = lb_e4m3x2_f2(raw2);
  return lb_pack_bf16x2(f2.x * sc, f2.y * sc);
}

__device__ __forceinline__ float q4_ue8m0_scale(uint8_t e) {
  return __uint_as_float((e == 0u) ? 0x00400000u : (uint32_t(e) << 23));
}

template <int FMT>
__global__ void __launch_bounds__(128, 4) k_linear_tc_gemm(
    const void* __restrict__ W_v, const void* __restrict__ Ws_v, const float* __restrict__ Wout,
    const float* __restrict__ X, float* __restrict__ Y, int N, int K, int T, bool add) {
#if !Q4_HAS_SM80
  // V100 (sm_70) HMMA.884 & AMD RDNA 3/4 v_wmma_f32_16x16x16_f16 (BM=64, BN=32, BK=32, LDS = 7.5 KiB!)
  union SmemWmmaGemm {
    struct {
      __half w[64][40];  // 5120 B (LD=40 halfs, 16B-aligned)
      __half x[32][40];  // 2560 B
    } stage;
    float ep[4][256];    // 4096 B
  };
  __shared__ __align__(16) SmemWmmaGemm sm;

  const int tid    = threadIdx.x;
  const int warp   = tid >> 5;
  const int lane   = tid & 31;
  const int r_cta  = static_cast<int>(blockIdx.x) * 64;
  const int t0     = static_cast<int>(blockIdx.y) * 32;
  if (t0 >= T) return;

  const bool has_t1 = (t0 + 16 < T);
  [[maybe_unused]] const float outer = (FMT == 0 && Wout) ? __ldg(Wout) : 1.0f;

  Q4WmmaAcc16 acc0, acc1;
  q4_wmma_zero(acc0);
  q4_wmma_zero(acc1);

  const int lx_t = tid >> 2;  // 0..31
  const int lx_q = tid & 3;   // 0..3
  const int t_abs = t0 + lx_t;
  const bool tx_ok = (t_abs < T);

  for (int k = 0; k < K; k += 32) {
    // 1. Cooperatively load & convert X[t0..t0+31, k..k+31] -> FP16 sm.stage.x[32][40]
    __half2* xd = reinterpret_cast<__half2*>(&sm.stage.x[lx_t][lx_q * 8]);
    if (tx_ok) {
      const float4* xp = reinterpret_cast<const float4*>(X + size_t(t_abs) * K + k + lx_q * 8);
      const float4 v0 = xp[0];
      const float4 v1 = xp[1];
      xd[0] = q4_f32x2_to_h2(v0.x, v0.y);
      xd[1] = q4_f32x2_to_h2(v0.z, v0.w);
      xd[2] = q4_f32x2_to_h2(v1.x, v1.y);
      xd[3] = q4_f32x2_to_h2(v1.z, v1.w);
    } else {
      const __half2 z = __float2half2_rn(0.0f);
      xd[0] = z; xd[1] = z; xd[2] = z; xd[3] = z;
    }

    // 2. Cooperatively dequantize W[r_cta..r_cta+63, k..k+31] -> FP16 sm.stage.w[64][40]
    const int bk32 = k >> 5;
    if constexpr (FMT == 0) {
      // NVFP4: 64 rows x 4 uint32_t (8 halfs each) = 256 -> 2 iters/thread
      const uint32_t* W_u32 = reinterpret_cast<const uint32_t*>(W_v);
      const uint16_t* Ws    = reinterpret_cast<const uint16_t*>(Ws_v);
      const int row_u32 = K >> 3;
      const int row_sc  = K >> 5;
      #pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx   = tid + it * 128;
        const int row_l = idx >> 2;  // 0..63
        const int q     = idx & 3;   // 0..3 (8 elems each)
        const int gr    = r_cta + row_l;
        __half2* wd = reinterpret_cast<__half2*>(&sm.stage.w[row_l][q * 8]);
        if (gr < N) {
          const uint32_t pk = __ldg(W_u32 + size_t(gr) * row_u32 + bk32 * 4 + q);
          const float2 sc = lb_e4m3x2_f2(__ldg(Ws + size_t(gr) * row_sc + bk32));
          const float s = (q < 2) ? sc.x : sc.y;
          #pragma unroll
          for (int b = 0; b < 4; ++b) {
            const float2 f2 = __half22float2(lb_e2m1x2_to_h2(pk >> (b * 8)));
            wd[b] = q4_f32x2_to_h2(f2.x * s, f2.y * s);
          }
        } else {
          const __half2 z = __float2half2_rn(0.0f);
          wd[0] = z; wd[1] = z; wd[2] = z; wd[3] = z;
        }
      }
    } else if constexpr (FMT == 1) {
      // Q8_32: 64 rows x 8 uint32_t (4 int8 each) = 512 -> 4 iters/thread
      const uint32_t* W_u32 = reinterpret_cast<const uint32_t*>(W_v);
      const __half*   Ws    = static_cast<const __half*>(Ws_v);
      const int blks = K >> 5;
      const int row_u32 = blks * 8;
      #pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx   = tid + it * 128;
        const int row_l = idx >> 3;  // 0..63
        const int k4    = idx & 7;   // 0..7
        const int gr    = r_cta + row_l;
        __half2 h01 = __float2half2_rn(0.0f), h23 = __float2half2_rn(0.0f);
        if (gr < N) {
          const uint32_t pk = __ldg(W_u32 + size_t(gr) * row_u32 + bk32 * 8 + k4);
          const __half   ws = __ldg(Ws + size_t(gr) * blks + bk32);
          q4_i8x4_hscaled_to_h2x2(pk, ws, h01, h23);
        }
        __half2* wd = reinterpret_cast<__half2*>(&sm.stage.w[row_l][k4 * 4]);
        wd[0] = h01; wd[1] = h23;
      }
    } else if constexpr (FMT == 2) {
      // BF16: 64 rows x 16 uint32_t (2 bf16 each) -> load uint2 (4 bf16) x 4 iters/thread!
      const uint2* W_u2 = reinterpret_cast<const uint2*>(W_v);
      const int row_u2 = K >> 2;
      #pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx   = tid + it * 128;
        const int row_l = idx >> 3;  // 0..63
        const int k4    = idx & 7;   // 0..7 (4 bf16 each)
        const int gr    = r_cta + row_l;
        __half2* wd = reinterpret_cast<__half2*>(&sm.stage.w[row_l][k4 * 4]);
        if (gr < N) {
          const uint2 pk = __ldg(W_u2 + size_t(gr) * row_u2 + bk32 * 8 + k4);
          wd[0] = q4_bf16x2_to_h2(pk.x);
          wd[1] = q4_bf16x2_to_h2(pk.y);
        } else {
          const __half2 z = __float2half2_rn(0.0f);
          wd[0] = z; wd[1] = z;
        }
      }
    } else {
      // MXFP8: 64 rows x 8 uint32_t (4 e4m3 each) = 512 -> 4 iters/thread
      const uint32_t* W_u32 = reinterpret_cast<const uint32_t*>(W_v);
      const uint8_t*  Ws    = static_cast<const uint8_t*>(Ws_v);
      const int blks = K >> 5;
      const int row_u32 = blks * 8;
      #pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx   = tid + it * 128;
        const int row_l = idx >> 3;  // 0..63
        const int k4    = idx & 7;   // 0..7
        const int gr    = r_cta + row_l;
        __half2* wd = reinterpret_cast<__half2*>(&sm.stage.w[row_l][k4 * 4]);
        if (gr < N) {
          const uint32_t pk = __ldg(W_u32 + size_t(gr) * row_u32 + bk32 * 8 + k4);
          const float sc = q4_ue8m0_scale(__ldg(Ws + size_t(gr) * blks + bk32));
          const float2 f01 = lb_e4m3x2_f2(static_cast<uint16_t>(pk & 0xFFFFu));
          const float2 f23 = lb_e4m3x2_f2(static_cast<uint16_t>(pk >> 16));
          wd[0] = q4_f32x2_to_h2(f01.x * sc, f01.y * sc);
          wd[1] = q4_f32x2_to_h2(f23.x * sc, f23.y * sc);
        } else {
          const __half2 z = __float2half2_rn(0.0f);
          wd[0] = z; wd[1] = z;
        }
      }
    }
    __syncthreads();

    #pragma unroll
    for (int kk = 0; kk < 32; kk += 16) {
      Q4WmmaA16Row fa;
      Q4WmmaB16Col fb0;
      q4_wmma_load_a(fa, &sm.stage.w[warp * 16][kk], 40);
      q4_wmma_load_b_col(fb0, &sm.stage.x[0][kk], 40);
      q4_wmma_mma(acc0, fa, fb0);
      if (has_t1) {
        Q4WmmaB16Col fb1;
        q4_wmma_load_b_col(fb1, &sm.stage.x[16][kk], 40);
        q4_wmma_mma(acc1, fa, fb1);
      }
    }
    __syncthreads();
  }

  q4_wmma_store_row_sync(sm.ep[warp], acc0, 16);
  #pragma unroll
  for (int i = lane; i < 256; i += 32) {
    const int rl = i >> 4;
    const int tl = i & 15;
    const int gr = r_cta + warp * 16 + rl;
    const int gt = t0 + tl;
    if (gr < N && gt < T) {
      const size_t idx = size_t(gt) * N + gr;
      const float v = sm.ep[warp][i] * outer;
      Y[idx] = add ? (Y[idx] + v) : v;
    }
  }
  if (has_t1) {
    q4_wmma_lds_fence();
    q4_wmma_store_row_sync(sm.ep[warp], acc1, 16);
    #pragma unroll
    for (int i = lane; i < 256; i += 32) {
      const int rl = i >> 4;
      const int tl = i & 15;
      const int gr = r_cta + warp * 16 + rl;
      const int gt = t0 + 16 + tl;
      if (gr < N && gt < T) {
        const size_t idx = size_t(gt) * N + gr;
        const float v = sm.ep[warp][i] * outer;
        Y[idx] = add ? (Y[idx] + v) : v;
      }
    }
  }
#else
  __shared__ __align__(16) uint32_t s_x[32][18];  // 32 tokens x 32 bf16 (16 pairs) padded to avoid bank conflicts

  const int tid = threadIdx.x;
  const int warp = tid >> 5;       // 0..3 -> 4 x 16 = 64 output rows per CTA
  const int lane = tid & 31;
  const int groupID = lane >> 2;   // 0..7
  const int tid4 = lane & 3;       // 0..3

  const int r_base = (blockIdx.x * 4 + warp) * 16;
  const int r0 = r_base + groupID;
  const int r1 = r0 + 8;
  const bool ok0 = (r0 < N);
  const bool ok1 = (r1 < N);
  const int t0 = blockIdx.y * 32;
  if (t0 >= T) return;

  [[maybe_unused]] const float outer = (FMT == 0 && Wout) ? __ldg(Wout) : 1.0f;

  float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float d2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float d3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  // Cooperative X load mapping: 128 threads = 32 tokens x 4 groups of 8 floats!
  const int lx_t = tid >> 2;
  const int lx_q = tid & 3;
  const int t_abs = t0 + lx_t;
  const bool tx_ok = (t_abs < T);

  for (int k = 0; k < K; k += 32) {
    // 1. Cooperatively load & convert X[t0..t0+31, k..k+31] -> s_x (2.3 KiB SMEM)
    if (tx_ok) {
      const float4* xp = reinterpret_cast<const float4*>(X + size_t(t_abs) * K + k + lx_q * 8);
      const float4 v0 = xp[0];
      const float4 v1 = xp[1];
      s_x[lx_t][lx_q * 4 + 0] = q4_pack_bf16x2(v0.x, v0.y);
      s_x[lx_t][lx_q * 4 + 1] = q4_pack_bf16x2(v0.z, v0.w);
      s_x[lx_t][lx_q * 4 + 2] = q4_pack_bf16x2(v1.x, v1.y);
      s_x[lx_t][lx_q * 4 + 3] = q4_pack_bf16x2(v1.z, v1.w);
    } else {
      s_x[lx_t][lx_q * 4 + 0] = 0u;
      s_x[lx_t][lx_q * 4 + 1] = 0u;
      s_x[lx_t][lx_q * 4 + 2] = 0u;
      s_x[lx_t][lx_q * 4 + 3] = 0u;
    }
    __syncthreads();

    // 2. Dequantize 16x32 weight tile ONCE per warp and run 2 x 4 = 8 BF16 Tensor Core MMAs!
    // CRITICAL: warp-uniform predicate `r_base < N` (NEVER per-lane `ok0 || ok1`) so all 32 lanes hit mma.sync.aligned!
    if (r_base < N) {
      const int bk32 = k >> 5;
      (void)bk32;
      uint32_t a0_h0 = 0u, a1_h0 = 0u, a2_h0 = 0u, a3_h0 = 0u;
      uint32_t a0_h1 = 0u, a1_h1 = 0u, a2_h1 = 0u, a3_h1 = 0u;

      if constexpr (FMT == 0) {
        const uint8_t* W = static_cast<const uint8_t*>(W_v);
        const uint16_t* Ws = reinterpret_cast<const uint16_t*>(Ws_v);
        if (ok0) {
          const uint8_t* wp = W + size_t(r0) * (K >> 1) + (k >> 1);
          const float2 sc = lb_e4m3x2_f2(__ldg(Ws + size_t(r0) * (K >> 5) + bk32));
          a0_h0 = q4_fp4_byte_to_bf16x2(__ldg(wp + tid4), sc.x);
          a2_h0 = q4_fp4_byte_to_bf16x2(__ldg(wp + 4 + tid4), sc.x);
          a0_h1 = q4_fp4_byte_to_bf16x2(__ldg(wp + 8 + tid4), sc.y);
          a2_h1 = q4_fp4_byte_to_bf16x2(__ldg(wp + 12 + tid4), sc.y);
        }
        if (ok1) {
          const uint8_t* wp = W + size_t(r1) * (K >> 1) + (k >> 1);
          const float2 sc = lb_e4m3x2_f2(__ldg(Ws + size_t(r1) * (K >> 5) + bk32));
          a1_h0 = q4_fp4_byte_to_bf16x2(__ldg(wp + tid4), sc.x);
          a3_h0 = q4_fp4_byte_to_bf16x2(__ldg(wp + 4 + tid4), sc.x);
          a1_h1 = q4_fp4_byte_to_bf16x2(__ldg(wp + 8 + tid4), sc.y);
          a3_h1 = q4_fp4_byte_to_bf16x2(__ldg(wp + 12 + tid4), sc.y);
        }
      } else if constexpr (FMT == 1) {
        const int8_t* Wq = static_cast<const int8_t*>(W_v);
        const __half* Ws = static_cast<const __half*>(Ws_v);
        if (ok0) {
          const int8_t* wp = Wq + size_t(r0) * K + k;
          const float sc = __half2float(__ldg(Ws + size_t(r0) * (K >> 5) + bk32));
          a0_h0 = q4_pack_bf16x2(float(__ldg(wp + 2 * tid4)) * sc, float(__ldg(wp + 2 * tid4 + 1)) * sc);
          a2_h0 = q4_pack_bf16x2(float(__ldg(wp + 8 + 2 * tid4)) * sc, float(__ldg(wp + 9 + 2 * tid4)) * sc);
          a0_h1 = q4_pack_bf16x2(float(__ldg(wp + 16 + 2 * tid4)) * sc, float(__ldg(wp + 17 + 2 * tid4)) * sc);
          a2_h1 = q4_pack_bf16x2(float(__ldg(wp + 24 + 2 * tid4)) * sc, float(__ldg(wp + 25 + 2 * tid4)) * sc);
        }
        if (ok1) {
          const int8_t* wp = Wq + size_t(r1) * K + k;
          const float sc = __half2float(__ldg(Ws + size_t(r1) * (K >> 5) + bk32));
          a1_h0 = q4_pack_bf16x2(float(__ldg(wp + 2 * tid4)) * sc, float(__ldg(wp + 2 * tid4 + 1)) * sc);
          a3_h0 = q4_pack_bf16x2(float(__ldg(wp + 8 + 2 * tid4)) * sc, float(__ldg(wp + 9 + 2 * tid4)) * sc);
          a1_h1 = q4_pack_bf16x2(float(__ldg(wp + 16 + 2 * tid4)) * sc, float(__ldg(wp + 17 + 2 * tid4)) * sc);
          a3_h1 = q4_pack_bf16x2(float(__ldg(wp + 24 + 2 * tid4)) * sc, float(__ldg(wp + 25 + 2 * tid4)) * sc);
        }
      } else if constexpr (FMT == 2) {
        const uint32_t* W2 = reinterpret_cast<const uint32_t*>(W_v);
        const int k2 = k >> 1;
        if (ok0) {
          const uint32_t* wp = W2 + size_t(r0) * (K >> 1) + k2;
          a0_h0 = __ldg(wp + tid4);
          a2_h0 = __ldg(wp + 4 + tid4);
          a0_h1 = __ldg(wp + 8 + tid4);
          a2_h1 = __ldg(wp + 12 + tid4);
        }
        if (ok1) {
          const uint32_t* wp = W2 + size_t(r1) * (K >> 1) + k2;
          a1_h0 = __ldg(wp + tid4);
          a3_h0 = __ldg(wp + 4 + tid4);
          a1_h1 = __ldg(wp + 8 + tid4);
          a3_h1 = __ldg(wp + 12 + tid4);
        }
      } else {
        const uint16_t* W2 = reinterpret_cast<const uint16_t*>(W_v);
        const uint8_t* Ws = static_cast<const uint8_t*>(Ws_v);
        const int k2 = k >> 1;
        if (ok0) {
          const uint16_t* wp = W2 + size_t(r0) * (K >> 1) + k2;
          const float sc = q4_ue8m0_scale(__ldg(Ws + size_t(r0) * (K >> 5) + bk32));
          a0_h0 = q4_mxfp8_pair_to_bf16x2(__ldg(wp + tid4), sc);
          a2_h0 = q4_mxfp8_pair_to_bf16x2(__ldg(wp + 4 + tid4), sc);
          a0_h1 = q4_mxfp8_pair_to_bf16x2(__ldg(wp + 8 + tid4), sc);
          a2_h1 = q4_mxfp8_pair_to_bf16x2(__ldg(wp + 12 + tid4), sc);
        }
        if (ok1) {
          const uint16_t* wp = W2 + size_t(r1) * (K >> 1) + k2;
          const float sc = q4_ue8m0_scale(__ldg(Ws + size_t(r1) * (K >> 5) + bk32));
          a1_h0 = q4_mxfp8_pair_to_bf16x2(__ldg(wp + tid4), sc);
          a3_h0 = q4_mxfp8_pair_to_bf16x2(__ldg(wp + 4 + tid4), sc);
          a1_h1 = q4_mxfp8_pair_to_bf16x2(__ldg(wp + 8 + tid4), sc);
          a3_h1 = q4_mxfp8_pair_to_bf16x2(__ldg(wp + 12 + tid4), sc);
        }
      }

      #pragma unroll
      for (int tg = 0; tg < 4; ++tg) {
        const int row_x = tg * 8 + groupID;
        const uint32_t b0_h0 = s_x[row_x][tid4];
        const uint32_t b1_h0 = s_x[row_x][4 + tid4];
        q4_mma_m16n8k16_bf16(d0[tg], d1[tg], d2[tg], d3[tg],
                             a0_h0, a1_h0, a2_h0, a3_h0, b0_h0, b1_h0);
        const uint32_t b0_h1 = s_x[row_x][8 + tid4];
        const uint32_t b1_h1 = s_x[row_x][12 + tid4];
        q4_mma_m16n8k16_bf16(d0[tg], d1[tg], d2[tg], d3[tg],
                             a0_h1, a1_h1, a2_h1, a3_h1, b0_h1, b1_h1);
      }
    }
    __syncthreads();
  }

  const int c0 = 2 * tid4;
  const int c1 = 2 * tid4 + 1;
  #pragma unroll
  for (int tg = 0; tg < 4; ++tg) {
    const int ta = t0 + tg * 8 + c0;
    const int tb = t0 + tg * 8 + c1;
    if (ok0) {
      if (ta < T) {
        const size_t idx = size_t(ta) * N + r0;
        const float v = d0[tg] * outer;
        Y[idx] = add ? (Y[idx] + v) : v;
      }
      if (tb < T) {
        const size_t idx = size_t(tb) * N + r0;
        const float v = d1[tg] * outer;
        Y[idx] = add ? (Y[idx] + v) : v;
      }
    }
    if (ok1) {
      if (ta < T) {
        const size_t idx = size_t(ta) * N + r1;
        const float v = d2[tg] * outer;
        Y[idx] = add ? (Y[idx] + v) : v;
      }
      if (tb < T) {
        const size_t idx = size_t(tb) * N + r1;
        const float v = d3[tg] * outer;
        Y[idx] = add ? (Y[idx] + v) : v;
      }
    }
  }
#endif
}

template <int MT_CAP>
__global__ void __launch_bounds__(256) k_linear_q8_batch(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const float* __restrict__ X, float* __restrict__ Y, int N, int K, int T, bool add) {
  extern __shared__ uint8_t sm_raw[];
  const int t0 = blockIdx.y * MT_CAP;
  if (t0 >= T) return;
  const int mt = min(MT_CAP, T - t0);
  const int blks = K >> 5;
  int32_t* s_qx = reinterpret_cast<int32_t*>(sm_raw);
  float* s_xsc = reinterpret_cast<float*>(sm_raw + size_t(MT_CAP) * K);

  for (int m = 0; m < mt; ++m) {
    lb_quant_x_q8_smem(X + size_t(t0 + m) * K, s_qx + size_t(m) * (K >> 2), s_xsc + size_t(m) * blks, K);
  }
  __syncthreads();

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + warp;
  if (row >= N) return;
  const int4* wp = reinterpret_cast<const int4*>(Wq + size_t(row) * K);
  const __half* sp = Ws + size_t(row) * blks;

  float acc[MT_CAP];
  #pragma unroll
  for (int m = 0; m < MT_CAP; ++m) acc[m] = 0.0f;

  for (int b = lane; b < blks; b += 32) {
    const int4 w0 = lb_ldl2pf_i4(wp + b * 2 + 0);
    const int4 w1 = lb_ldl2pf_i4(wp + b * 2 + 1);
    const float ws = __half2float(__ldg(sp + b));
    #pragma unroll
    for (int m = 0; m < MT_CAP; ++m) {
      if (m < mt) {
        const int4* x4 = reinterpret_cast<const int4*>(s_qx + size_t(m) * (K >> 2));
        const int d = lb_dp4a_32(w0, w1, x4[b * 2 + 0], x4[b * 2 + 1]);
        acc[m] = fmaf(float(d), ws * s_xsc[m * blks + b], acc[m]);
      }
    }
  }
  #pragma unroll
  for (int m = 0; m < MT_CAP; ++m) {
    if (m < mt) {
      const float s = lb_warp_sum(acc[m]);
      if (lane == 0) {
        const size_t idx = size_t(t0 + m) * N + row;
        Y[idx] = add ? (Y[idx] + s) : s;
      }
    }
  }
}

__global__ void k_linear_nvfp4_f32in(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, const float* __restrict__ Wout,
    const float* __restrict__ X, float* __restrict__ Y, int N, int K, bool add) {
  extern __shared__ __half2 s_xh[];
  const int t = blockIdx.y;
  lb_load_x_h2_smem(X + size_t(t) * K, s_xh, K);
  __syncthreads();
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + warp;
  if (row >= N) return;
  const int b32 = K >> 5;
  const uint4* wp = reinterpret_cast<const uint4*>(W + size_t(row) * (K >> 1));
  const uint16_t* sp = reinterpret_cast<const uint16_t*>(Ws + size_t(row) * (K >> 4));
  float acc = 0.0f;
  for (int b = lane; b < b32; b += 32) {
    acc += lb_fp4_dot32_h2(lb_ldl2pf_u4(wp + b), __ldg(sp + b), s_xh + b * 16);
  }
  acc = lb_warp_sum(acc) * __ldg(Wout);
  if (lane == 0) {
    const size_t idx = size_t(t) * N + row;
    Y[idx] = add ? (Y[idx] + acc) : acc;
  }
}

// ---- ZERO-SMEM Fused GDN qkvz [12288, 2048] (NVFP4) + ab [64, 2048] (BF16) with L1::no_allocate.L2::256B + PDL ----
template <bool UsePDL>
__global__ void __launch_bounds__(128, 8) k_gdn_qkvz_ab_nvfp4_pdl(
    const uint8_t* __restrict__ Wqkvz, const uint8_t* __restrict__ Sqkvz, const float* __restrict__ Oqkvz,
    const uint16_t* __restrict__ Wab, const float* X, const __half2* Xh2,
    float* __restrict__ Yqkvz, float* __restrict__ Yab, int grid_qkvz) {
  __shared__ float s_ab_red[2][2];
  const int t = blockIdx.y;

  if (blockIdx.x < grid_qkvz) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 8 + warp * 2;
    const int row1 = row0 + 1;
    const float outer = __ldg(Oqkvz);
    const uint4* wp0 = reinterpret_cast<const uint4*>(Wqkvz + size_t(row0) * 1024);
    const uint16_t* sp0 = reinterpret_cast<const uint16_t*>(Sqkvz + size_t(row0) * 128);
    const uint4* wp1 = reinterpret_cast<const uint4*>(Wqkvz + size_t(row1) * 1024);
    const uint16_t* sp1 = reinterpret_cast<const uint16_t*>(Sqkvz + size_t(row1) * 128);

    // Preload chunk A BEFORE PDL wait!
    const uint4 w0a = lb_ldl2pf_u4(wp0 + lane);
    const uint16_t s0a = __ldg(sp0 + lane);
    const uint4 w1a = lb_ldl2pf_u4(wp1 + lane);
    const uint16_t s1a = __ldg(sp1 + lane);
    if constexpr (UsePDL) lb_pdl_wait();

    // Issue chunk B loads while computing chunk A!
    const uint4 w0b = lb_ldl2pf_u4(wp0 + lane + 32);
    const uint16_t s0b = __ldg(sp0 + lane + 32);
    const uint4 w1b = lb_ldl2pf_u4(wp1 + lane + 32);
    const uint16_t s1b = __ldg(sp1 + lane + 32);

    const __half2* x_row = Xh2 + size_t(t) * 1024;
    const uint4* xa4 = reinterpret_cast<const uint4*>(x_row + lane * 16);
    const uint4 a0 = lb_ldca_u4(xa4 + 0), a1 = lb_ldca_u4(xa4 + 1), a2 = lb_ldca_u4(xa4 + 2), a3 = lb_ldca_u4(xa4 + 3);
    const float2 sc0a = lb_e4m3x2_f2(s0a);
    const float2 sc1a = lb_e4m3x2_f2(s1a);
    float acc0 = fmaf(lb_fp4_dot16_h2_u4(w0a.x, w0a.y, a0, a1), sc0a.x,
                      lb_fp4_dot16_h2_u4(w0a.z, w0a.w, a2, a3) * sc0a.y);
    float acc1 = fmaf(lb_fp4_dot16_h2_u4(w1a.x, w1a.y, a0, a1), sc1a.x,
                      lb_fp4_dot16_h2_u4(w1a.z, w1a.w, a2, a3) * sc1a.y);

    if constexpr (UsePDL) lb_pdl_trigger();

    const uint4* xb4 = reinterpret_cast<const uint4*>(x_row + (lane + 32) * 16);
    const uint4 b0 = lb_ldca_u4(xb4 + 0), b1 = lb_ldca_u4(xb4 + 1), b2 = lb_ldca_u4(xb4 + 2), b3 = lb_ldca_u4(xb4 + 3);
    const float2 sc0b = lb_e4m3x2_f2(s0b);
    const float2 sc1b = lb_e4m3x2_f2(s1b);
    acc0 = fmaf(lb_fp4_dot16_h2_u4(w0b.x, w0b.y, b0, b1), sc0b.x, acc0);
    acc0 = fmaf(lb_fp4_dot16_h2_u4(w0b.z, w0b.w, b2, b3), sc0b.y, acc0);
    acc1 = fmaf(lb_fp4_dot16_h2_u4(w1b.x, w1b.y, b0, b1), sc1b.x, acc1);
    acc1 = fmaf(lb_fp4_dot16_h2_u4(w1b.z, w1b.w, b2, b3), sc1b.y, acc1);

    acc0 = lb_warp_sum(acc0) * outer;
    acc1 = lb_warp_sum(acc1) * outer;
    if (lane == 0) {
      Yqkvz[size_t(t) * 12288 + row0] = acc0;
      Yqkvz[size_t(t) * 12288 + row1] = acc1;
    }
  } else {
    const int ab_blk = blockIdx.x - grid_qkvz;
    const int warp = threadIdx.x >> 5;
    const int r_loc = warp >> 1;
    const int w_loc = warp & 1;
    const int lane = threadIdx.x & 31;
    const int row = ab_blk * 2 + r_loc;
    const uint4* wp = reinterpret_cast<const uint4*>(Wab + size_t(row) * 2048);
    const int i0 = w_loc * 32 + lane;
    // Prefetch first 2 chunks BEFORE PDL wait!
    const uint4 wv0 = lb_ldl2pf_u4(wp + i0);
    const uint4 wv1 = lb_ldl2pf_u4(wp + i0 + 64);
    if constexpr (UsePDL) lb_pdl_wait();

    const uint4 wv2 = lb_ldl2pf_u4(wp + i0 + 128);
    const uint4 wv3 = lb_ldl2pf_u4(wp + i0 + 192);
    const float4* xp = reinterpret_cast<const float4*>(X + size_t(t) * 2048);
    auto dot8 = [&](uint4 wv, int i) {
      const float4 x0 = lb_ldca_f4(xp + 2 * i + 0);
      const float4 x1 = lb_ldca_f4(xp + 2 * i + 1);
      return __uint_as_float(wv.x << 16) * x0.x + __uint_as_float(wv.x & 0xFFFF0000u) * x0.y +
             __uint_as_float(wv.y << 16) * x0.z + __uint_as_float(wv.y & 0xFFFF0000u) * x0.w +
             __uint_as_float(wv.z << 16) * x1.x + __uint_as_float(wv.z & 0xFFFF0000u) * x1.y +
             __uint_as_float(wv.w << 16) * x1.z + __uint_as_float(wv.w & 0xFFFF0000u) * x1.w;
    };
    float acc = dot8(wv0, i0) + dot8(wv1, i0 + 64) + dot8(wv2, i0 + 128) + dot8(wv3, i0 + 192);
    acc = lb_warp_sum(acc);
    if (lane == 0) s_ab_red[r_loc][w_loc] = acc;
    __syncthreads();
    if (w_loc == 0 && lane == 0) {
      Yab[size_t(t) * 64 + row] = s_ab_red[r_loc][0] + s_ab_red[r_loc][1];
    }
    if constexpr (UsePDL) lb_pdl_trigger();
  }
}

// ---- Parallel Warp-TopK8 Router + Shared Expert Gate Scalar (computes sh_gate BEFORE PDL wait!) ----
// Preserves ALL Issue #48 __syncthreads() barriers; #pragma unroll 2 eliminates REG:128 blowup; sm_80+ REDUX.MAX cuts SHFLs!
template <bool UsePDL>
__global__ void __launch_bounds__(256, 4) k_moe_route_256_shgate_pdl(
    const float* logits, const float* x, const float* __restrict__ sh_gate_w,
    uint32_t* __restrict__ eid, float* __restrict__ ew8, float* __restrict__ sh_g_out,
    int E, int K_top, int H) {
  __shared__ float s_val[8];
  __shared__ int s_idx[8];
  __shared__ float s_topv[8];
  __shared__ uint32_t s_topi[8];

  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Compute ENTIRE sh_gate dot product BEFORE PDL wait (x was written 2 kernels ago by HC_up_mix_mean!)
  float sh_sig = 0.0f;
  if (sh_gate_w) {
    const float4* x4 = reinterpret_cast<const float4*>(x + size_t(t) * H);
    const float4* w4 = reinterpret_cast<const float4*>(sh_gate_w);
    const int h4 = H >> 2;
    float gdot = 0.0f;
    #pragma unroll 2
    for (int i = tid; i < h4; i += 256) {
      const float4 xv = UsePDL ? lb_ldcg_f4(x4 + i) : x4[i];
      const float4 wv = lb_ldro_f4(w4 + i);
      gdot += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
    }
    gdot = lb_warp_sum(gdot);
    if (lane == 0) s_val[warp] = gdot;
    __syncthreads();
    if (tid == 0) {
      float gt = 0.0f;
      #pragma unroll
      for (int w = 0; w < 8; ++w) gt += s_val[w];
      sh_sig = 1.0f / (1.0f + expf(-gt));
    }
    __syncthreads();  // Ensure tid==0 finished reading s_val[] before warps overwrite it below!
  }

  if constexpr (UsePDL) lb_pdl_wait();

  const float lg = (tid < E) ? lb_ldca_f32(logits + size_t(t) * E + tid) : -1e30f;
  float mx = lb_warp_max(lg);
  if (lane == 0) s_val[warp] = mx;
  __syncthreads();
  mx = s_val[0];
  #pragma unroll
  for (int w = 1; w < 8; ++w) mx = fmaxf(mx, s_val[w]);
  __syncthreads();  // Prevent faster warps from overwriting s_val[] with sm before slower warps finish reading mx!

  const float ex = (tid < E) ? expf(lg - mx) : 0.0f;
  float sm = lb_warp_sum(ex);
  if (lane == 0) s_val[warp] = sm;
  __syncthreads();
  float tot = 0.0f;
  #pragma unroll
  for (int w = 0; w < 8; ++w) tot += s_val[w];
  __syncthreads();  // Prevent faster warps from overwriting s_val[] with top-k bv before slower warps finish reading tot!
  float p = ex / tot;

#if Q4_HAS_SM80
  uint32_t u = (tid < E) ? (__float_as_uint(p) + 1u) : 0u;
#endif
  float wsum = 0.0f;
  for (int k = 0; k < K_top; ++k) {
    if constexpr (UsePDL) {
      if (k == 4) lb_pdl_trigger();  // Let W13 launch early to zero out[] & prefetch sh_gu!
    }
#if Q4_HAS_SM80
    const uint32_t wmax = __reduce_max_sync(0xffffffffu, u);
    const int wlane = __ffs(__ballot_sync(0xffffffffu, u == wmax)) - 1;
    if (lane == 0) {
      s_val[warp] = (wmax > 0u) ? __uint_as_float(wmax - 1u) : -2.0f;
      s_idx[warp] = (warp << 5) + wlane;
    }
#else
    float bv = p;
    int bi = tid;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_val[warp] = bv; s_idx[warp] = bi; }
#endif
    __syncthreads();
    float fbv = s_val[0];
    int fbi = s_idx[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
      if (s_val[w] > fbv || (s_val[w] == fbv && s_idx[w] < fbi)) {
        fbv = s_val[w];
        fbi = s_idx[w];
      }
    }
#if Q4_HAS_SM80
    if (tid == fbi) u = 0u;
#else
    if (tid == fbi) p = -2.0f;
#endif
    wsum += fbv;
    if (tid == 0) {
      s_topv[k] = fbv;
      s_topi[k] = uint32_t(fbi);
    }
    __syncthreads();
  }

  if (tid < K_top) {
    const float inv = 1.0f / fmaxf(wsum, 1e-20f);
    eid[size_t(t) * K_top + tid] = s_topi[tid];
    ew8[size_t(t) * K_top + tid] = s_topv[tid] * inv;
  }
  if (tid == 0 && sh_gate_w && sh_g_out) {
    sh_g_out[t] = sh_sig;
  }
}

// ============================================================================
// CROWN JEWEL: M == 1 Cross-Slice Pipelined 9-Slot NVFP4 MoE + 1-Expert/CTA PDL Atomic W2 (> 1.3 TB/s!)
// ============================================================================
// W13: NW=2 (64 thr, 12 CTAs/SM), PPW=2 (4 SwiGLU dims/CTA), Grid=(128, nslots) = 1,152 CTAs!
//   - Direct __half2 x_h loads (4x uint4 -> ZERO float->half2 conversion!)
//   - Cross-slice software pipelining (Slice 0 pair 0 -> pair 1 -> Slice 1 pair 0 -> pair 1)
//   - CTA (0,0) zeros out[2048] BEFORE PDL wait; slot 8 prefetches sh_gu BEFORE PDL wait!
//   - Fires early q4_pdl_trigger() at start of Slice 1 so W2 prefetches ALL 4 rows during W13's tail!
template <bool UsePDL>
__global__ void __launch_bounds__(64, 12) k_q4_moe_nvfp4_w13_9_m1_pdl(
    const __half2* x_h2,
    const uint32_t* eid,
    const uint8_t* __restrict__ w13, const uint8_t* __restrict__ sc, const float* __restrict__ outer2,
    const uint8_t* __restrict__ sh_w, const uint8_t* __restrict__ sh_sc, const float* __restrict__ sh_outer,
    __half* __restrict__ act_h, float* __restrict__ out_zero) {
  const int tid = threadIdx.x;    // 0..63
  const int warp = tid >> 5;      // 0..1
  const int lane = tid & 31;      // 0..31
  const int slot = blockIdx.y;    // 0..7 routed, 8 shared
  const int j0 = (blockIdx.x * 2 + warp) * 2;  // 0, 2, ..., 510

  // Zero out[2048] BEFORE PDL wait (d_y_ was last consumed 5 kernels ago!)
  if (blockIdx.x == 0 && blockIdx.y == 0) {
    float4* o4 = reinterpret_cast<float4*>(out_zero);
    #pragma unroll
    for (int i = tid; i < 512; i += 64) {
      o4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
  }

  const bool is_sh = (slot == 8);
  const uint8_t* W_mat = sh_w;
  const uint8_t* S_mat = sh_sc;
  float out_g = 0.0f, out_u = 0.0f;
  uint4 g_cur{}, u_cur{};
  uint16_t sg_cur = 0, su_cur = 0;
  const size_t base_r = size_t(2 * j0);

  if (is_sh) {
    out_g = out_u = __ldg(sh_outer);
    g_cur = lb_ldl2pf_u4(reinterpret_cast<const uint4*>(W_mat + base_r * 1024) + lane);
    u_cur = lb_ldl2pf_u4(reinterpret_cast<const uint4*>(W_mat + (base_r + 1) * 1024) + lane);
    sg_cur = __ldg(reinterpret_cast<const uint16_t*>(S_mat + base_r * 128) + lane);
    su_cur = __ldg(reinterpret_cast<const uint16_t*>(S_mat + (base_r + 1) * 128) + lane);
  }

  if constexpr (UsePDL) lb_pdl_wait();  // Wait for MoE_route_shgate to finalize eid[0..7]!

  if (!is_sh) {
    const uint32_t e = lb_ldca_u32(eid + slot);
    W_mat = w13 + size_t(e) * 1024 * 1024;
    S_mat = sc + size_t(e) * 1024 * 128;
    out_g = __ldg(outer2 + 2 * e + 0);
    out_u = __ldg(outer2 + 2 * e + 1);
    g_cur = lb_ld_evict_u4(reinterpret_cast<const uint4*>(W_mat + base_r * 1024) + lane);
    u_cur = lb_ld_evict_u4(reinterpret_cast<const uint4*>(W_mat + (base_r + 1) * 1024) + lane);
    sg_cur = __ldg(reinterpret_cast<const uint16_t*>(S_mat + base_r * 128) + lane);
    su_cur = __ldg(reinterpret_cast<const uint16_t*>(S_mat + (base_r + 1) * 128) + lane);
  }

  auto ld_w13 = [&](const uint4* p) -> uint4 {
    return is_sh ? lb_ldl2pf_u4(p) : lb_ld_evict_u4(p);
  };

  float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;

  #pragma unroll
  for (int sl = 0; sl < 2; ++sl) {
    const int blk_off = lane + sl * 32;
    if constexpr (UsePDL) {
      if (sl == 1) lb_pdl_trigger();  // Early PDL launch of W2 so W2 prefetches ALL 4 rows during Slice 1!
    }

    const uint4* x4 = reinterpret_cast<const uint4*>(x_h2 + blk_off * 16);
    const uint4 xa0 = lb_ldca_u4(x4 + 0), xb0 = lb_ldca_u4(x4 + 1);
    const uint4 xa1 = lb_ldca_u4(x4 + 2), xb1 = lb_ldca_u4(x4 + 3);

    // Pair 0: prefetch pair 1 simultaneously!
    const uint4 g_p1 = ld_w13(reinterpret_cast<const uint4*>(W_mat + (base_r + 2) * 1024) + blk_off);
    const uint4 u_p1 = ld_w13(reinterpret_cast<const uint4*>(W_mat + (base_r + 3) * 1024) + blk_off);
    const uint16_t sg_p1 = __ldg(reinterpret_cast<const uint16_t*>(S_mat + (base_r + 2) * 128) + blk_off);
    const uint16_t su_p1 = __ldg(reinterpret_cast<const uint16_t*>(S_mat + (base_r + 3) * 128) + blk_off);

    const float2 sg0 = lb_e4m3x2_f2(sg_cur);
    const float2 su0 = lb_e4m3x2_f2(su_cur);
    ag0 = fmaf(lb_fp4_dot16_h2_u4(g_cur.x, g_cur.y, xa0, xb0), sg0.x, ag0);
    ag0 = fmaf(lb_fp4_dot16_h2_u4(g_cur.z, g_cur.w, xa1, xb1), sg0.y, ag0);
    au0 = fmaf(lb_fp4_dot16_h2_u4(u_cur.x, u_cur.y, xa0, xb0), su0.x, au0);
    au0 = fmaf(lb_fp4_dot16_h2_u4(u_cur.z, u_cur.w, xa1, xb1), su0.y, au0);

    // Pair 1: cross-slice prefetch Slice 1 pair 0 when sl == 0!
    if (sl == 0) {
      g_cur = ld_w13(reinterpret_cast<const uint4*>(W_mat + base_r * 1024) + (lane + 32));
      u_cur = ld_w13(reinterpret_cast<const uint4*>(W_mat + (base_r + 1) * 1024) + (lane + 32));
      sg_cur = __ldg(reinterpret_cast<const uint16_t*>(S_mat + base_r * 128) + (lane + 32));
      su_cur = __ldg(reinterpret_cast<const uint16_t*>(S_mat + (base_r + 1) * 128) + (lane + 32));
    }

    const float2 sg1 = lb_e4m3x2_f2(sg_p1);
    const float2 su1 = lb_e4m3x2_f2(su_p1);
    ag1 = fmaf(lb_fp4_dot16_h2_u4(g_p1.x, g_p1.y, xa0, xb0), sg1.x, ag1);
    ag1 = fmaf(lb_fp4_dot16_h2_u4(g_p1.z, g_p1.w, xa1, xb1), sg1.y, ag1);
    au1 = fmaf(lb_fp4_dot16_h2_u4(u_p1.x, u_p1.y, xa0, xb0), su1.x, au1);
    au1 = fmaf(lb_fp4_dot16_h2_u4(u_p1.z, u_p1.w, xa1, xb1), su1.y, au1);
  }

  ag0 = lb_warp_sum(ag0); au0 = lb_warp_sum(au0);
  ag1 = lb_warp_sum(ag1); au1 = lb_warp_sum(au1);
  if (lane == 0) {
    const float gv0 = ag0 * out_g, uv0 = au0 * out_u;
    const float gv1 = ag1 * out_g, uv1 = au1 * out_u;
    act_h[slot * 512 + j0 + 0] = __float2half_rn((gv0 / (1.0f + expf(-gv0))) * uv0);
    act_h[slot * 512 + j0 + 1] = __float2half_rn((gv1 / (1.0f + expf(-gv1))) * uv1);
  }
}

// W2: NHW=8 (128 thr, 8 CTAs/SM), R=4 (32 rows/CTA), Grid=(64, nslots) = 576 CTAs!
//   - 1 expert per CTA -> 100% contiguous DRAM bursts! ZERO SMEM, ZERO __syncthreads(), ZERO spills!
//   - Prefetches ALL 4 rows (wv[0..3], scv[0..3]) BEFORE q4_pdl_wait()!
template <bool UsePDL>
__global__ void __launch_bounds__(128, 8) k_q4_moe_nvfp4_w2_9_m1_pdl(
    const __half* act_h,
    const uint32_t* eid, const float* ew8, const float* sh_g,
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ w2_sc, const float* __restrict__ w2_outer,
    const uint8_t* __restrict__ sh_w, const uint8_t* __restrict__ sh_sc, const float* __restrict__ sh_outer,
    float* __restrict__ out) {
  const int tid = threadIdx.x;   // 0..127
  const int hw = tid >> 4;       // 0..7
  const int sub = tid & 15;      // 0..15 (16 lanes x 16B = 256B = full row!)
  const int slot = blockIdx.y;   // 0..8
  const int n0 = (blockIdx.x * 8 + hw) * 4;

  const uint8_t* W_mat;
  const uint8_t* S_mat;
  float scale_w;
  if (slot < 8) {
    const uint32_t e = lb_ldcg_u32(eid + slot);
    W_mat = w2 + size_t(e) * 2048 * 256;
    S_mat = w2_sc + size_t(e) * 2048 * 32;
    scale_w = lb_ldcg_f32(ew8 + slot) * __ldg(w2_outer + e);
  } else {
    W_mat = sh_w;
    S_mat = sh_sc;
    scale_w = lb_ldcg_f32(sh_g) * __ldg(sh_outer);
  }

  // Prefetch ALL 4 cold-DRAM rows BEFORE PDL wait (evict-first for routed experts, L2-retained for shared!)
  uint4 wv[4];
  uint16_t scv[4];
  const bool is_sh = (slot >= 8);
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const uint4* wp = reinterpret_cast<const uint4*>(W_mat + size_t(n0 + r) * 256) + sub;
    wv[r] = is_sh ? lb_ldl2pf_u4(wp) : lb_ld_evict_u4(wp);
    scv[r] = __ldg(reinterpret_cast<const uint16_t*>(S_mat + size_t(n0 + r) * 32) + sub);
  }

  if constexpr (UsePDL) lb_pdl_wait();  // Wait for W13 to finish act_h & zeroing out[]!

  const uint4* a4 = reinterpret_cast<const uint4*>(act_h + slot * 512 + sub * 32);
  const uint4 xa0 = lb_ldca_u4(a4 + 0), xb0 = lb_ldca_u4(a4 + 1);
  const uint4 xa1 = lb_ldca_u4(a4 + 2), xb1 = lb_ldca_u4(a4 + 3);

  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    if constexpr (UsePDL) {
      if (r == 3) lb_pdl_trigger();
    }
    const float2 sc = lb_e4m3x2_f2(scv[r]);
    float acc = lb_fp4_dot16_h2_u4(wv[r].x, wv[r].y, xa0, xb0) * sc.x;
    acc = fmaf(lb_fp4_dot16_h2_u4(wv[r].z, wv[r].w, xa1, xb1), sc.y, acc);
    acc = lb_halfwarp_sum(acc) * scale_w;
    if (sub == 0) atomicAdd(out + n0 + r, acc);
  }
}

// ---- Batched T > 1 Fallback 9-Slot NVFP4 MoE (replaced by turbo_work in Step 2) ----
__global__ void k_q4_moe_nvfp4_w13_9_batch(
    const __half2* __restrict__ x_h2, const uint32_t* __restrict__ eid,
    const uint8_t* __restrict__ w13, const uint8_t* __restrict__ sc, const float* __restrict__ outer2,
    const uint8_t* __restrict__ sh_w, const uint8_t* __restrict__ sh_sc, const float* __restrict__ sh_outer,
    __half* __restrict__ act_h, int H, int I, int K_top, int nslots) {
  const int hw = threadIdx.x >> 4;
  const int sub = threadIdx.x & 15;
  const int j = blockIdx.x * 8 + hw;
  if (j >= I) return;
  const int slot = blockIdx.y;
  const int t = blockIdx.z;
  const int half_h = H >> 1;
  const int s_stride = H >> 4;
  const __half2* x_row = x_h2 + size_t(t) * (H >> 1);

  const uint4* wgp;
  const uint4* wup;
  const uint16_t* sgp;
  const uint16_t* sup;
  float og, ou;
  if (slot < K_top) {
    const uint32_t e = eid[size_t(t) * K_top + slot];
    const size_t wg_row = size_t(e) * (2 * I) + size_t(2 * j);
    wgp = reinterpret_cast<const uint4*>(w13 + wg_row * half_h);
    wup = reinterpret_cast<const uint4*>(w13 + (wg_row + 1) * half_h);
    sgp = reinterpret_cast<const uint16_t*>(sc + wg_row * s_stride);
    sup = reinterpret_cast<const uint16_t*>(sc + (wg_row + 1) * s_stride);
    og = __ldg(outer2 + 2 * e + 0);
    ou = __ldg(outer2 + 2 * e + 1);
  } else {
    const size_t wg_row = size_t(2 * j);
    wgp = reinterpret_cast<const uint4*>(sh_w + wg_row * half_h);
    wup = reinterpret_cast<const uint4*>(sh_w + (wg_row + 1) * half_h);
    sgp = reinterpret_cast<const uint16_t*>(sh_sc + wg_row * s_stride);
    sup = reinterpret_cast<const uint16_t*>(sh_sc + (wg_row + 1) * s_stride);
    og = ou = __ldg(sh_outer);
  }

  float ag = 0.0f, au = 0.0f;
  #pragma unroll
  for (int pair = 0; pair < 2; ++pair) {
    const int b0 = sub + pair * 32;
    const int b1 = b0 + 16;
    const uint4 g0 = lb_ldl2pf_u4(wgp + b0), u0 = lb_ldl2pf_u4(wup + b0);
    const uint4 g1 = lb_ldl2pf_u4(wgp + b1), u1 = lb_ldl2pf_u4(wup + b1);
    const uint16_t sg0 = __ldg(sgp + b0), su0 = __ldg(sup + b0);
    const uint16_t sg1 = __ldg(sgp + b1), su1 = __ldg(sup + b1);

    const uint4* x0p = reinterpret_cast<const uint4*>(x_row + b0 * 16);
    const uint4 v0 = __ldg(x0p + 0), v1 = __ldg(x0p + 1), v2 = __ldg(x0p + 2), v3 = __ldg(x0p + 3);
    const float2 fsg0 = lb_e4m3x2_f2(sg0), fsu0 = lb_e4m3x2_f2(su0);
    ag = fmaf(lb_fp4_dot16_h2_u4(g0.x, g0.y, v0, v1), fsg0.x, ag);
    ag = fmaf(lb_fp4_dot16_h2_u4(g0.z, g0.w, v2, v3), fsg0.y, ag);
    au = fmaf(lb_fp4_dot16_h2_u4(u0.x, u0.y, v0, v1), fsu0.x, au);
    au = fmaf(lb_fp4_dot16_h2_u4(u0.z, u0.w, v2, v3), fsu0.y, au);

    const uint4* x1p = reinterpret_cast<const uint4*>(x_row + b1 * 16);
    const uint4 q0 = __ldg(x1p + 0), q1 = __ldg(x1p + 1), q2 = __ldg(x1p + 2), q3 = __ldg(x1p + 3);
    const float2 fsg1 = lb_e4m3x2_f2(sg1), fsu1 = lb_e4m3x2_f2(su1);
    ag = fmaf(lb_fp4_dot16_h2_u4(g1.x, g1.y, q0, q1), fsg1.x, ag);
    ag = fmaf(lb_fp4_dot16_h2_u4(g1.z, g1.w, q2, q3), fsg1.y, ag);
    au = fmaf(lb_fp4_dot16_h2_u4(u1.x, u1.y, q0, q1), fsu1.x, au);
    au = fmaf(lb_fp4_dot16_h2_u4(u1.z, u1.w, q2, q3), fsu1.y, au);
  }
  ag = lb_halfwarp_sum(ag);
  au = lb_halfwarp_sum(au);
  if (sub == 0) {
    const float g = ag * og;
    const float u = au * ou;
    act_h[(size_t(t) * nslots + slot) * I + j] = __float2half_rn((g / (1.0f + expf(-g))) * u);
  }
}

template <int NSLOTS>
__global__ void k_q4_moe_nvfp4_w2_fused_batch(
    const __half* __restrict__ act_h, const uint32_t* __restrict__ eid,
    const float* __restrict__ ew8, const float* __restrict__ sh_g,
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ sc, const float* __restrict__ outer,
    const uint8_t* __restrict__ sh_w, const uint8_t* __restrict__ sh_sc, const float* __restrict__ sh_outer,
    float* __restrict__ out, int H, int I) {
  __shared__ float s_part[4][NSLOTS];
  const int slot = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n0 = blockIdx.x * 4;
  const int t = blockIdx.y;

  const uint8_t* w_base;
  const uint8_t* s_base;
  float scale_w;
  if (slot < 8) {
    const uint32_t e = eid[size_t(t) * 8 + slot];
    w_base = w2 + size_t(e) * H * (I >> 1);
    s_base = sc + size_t(e) * H * (I >> 4);
    scale_w = ew8[size_t(t) * 8 + slot] * __ldg(outer + e);
  } else {
    w_base = sh_w;
    s_base = sh_sc;
    scale_w = sh_g[t] * __ldg(sh_outer);
  }

  const uint4* a4 = reinterpret_cast<const uint4*>(act_h + (size_t(t) * NSLOTS + slot) * I + lane * 16);
  const uint4 av0 = __ldg(a4 + 0), av1 = __ldg(a4 + 1);
  const int half_i = I >> 1;
  const int blocks = I >> 4;
  const uint2 w0 = lb_ldcs_u2(reinterpret_cast<const uint2*>(w_base + size_t(n0 + 0) * half_i) + lane);
  const uint2 w1 = lb_ldcs_u2(reinterpret_cast<const uint2*>(w_base + size_t(n0 + 1) * half_i) + lane);
  const uint2 w2v = lb_ldcs_u2(reinterpret_cast<const uint2*>(w_base + size_t(n0 + 2) * half_i) + lane);
  const uint2 w3 = lb_ldcs_u2(reinterpret_cast<const uint2*>(w_base + size_t(n0 + 3) * half_i) + lane);
  const uint8_t s0 = __ldg(s_base + size_t(n0 + 0) * blocks + lane);
  const uint8_t s1 = __ldg(s_base + size_t(n0 + 1) * blocks + lane);
  const uint8_t s2 = __ldg(s_base + size_t(n0 + 2) * blocks + lane);
  const uint8_t s3 = __ldg(s_base + size_t(n0 + 3) * blocks + lane);

  float d0 = lb_warp_sum(lb_fp4_dot16_h2_u4(w0.x, w0.y, av0, av1) * lb_e4m3_f32(s0)) * scale_w;
  float d1 = lb_warp_sum(lb_fp4_dot16_h2_u4(w1.x, w1.y, av0, av1) * lb_e4m3_f32(s1)) * scale_w;
  float d2 = lb_warp_sum(lb_fp4_dot16_h2_u4(w2v.x, w2v.y, av0, av1) * lb_e4m3_f32(s2)) * scale_w;
  float d3 = lb_warp_sum(lb_fp4_dot16_h2_u4(w3.x, w3.y, av0, av1) * lb_e4m3_f32(s3)) * scale_w;

  if (lane == 0) {
    s_part[0][slot] = d0; s_part[1][slot] = d1; s_part[2][slot] = d2; s_part[3][slot] = d3;
  }
  __syncthreads();
  if (threadIdx.x < 4) {
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < NSLOTS; ++k) sum += s_part[threadIdx.x][k];
    out[size_t(t) * H + n0 + threadIdx.x] = sum;
  }
}

__global__ void k_shared_swiglu(const float* __restrict__ gu, float* __restrict__ act,
                                __half* __restrict__ act_h, int I, bool contiguous_gu) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  if (j >= I) return;
  const size_t base = size_t(t) * (2 * I);
  const float g = contiguous_gu ? gu[base + j] : gu[base + 2 * j];
  const float u = contiguous_gu ? gu[base + I + j] : gu[base + 2 * j + 1];
  const float v = (g / (1.0f + expf(-g))) * u;
  act[size_t(t) * I + j] = v;
  if (act_h) act_h[size_t(t) * I + j] = __float2half_rn(v);
}

// Fused Shared Expert SwiGLU + Per-32 Q8_32 Quant (ZERO SMEM, ZERO sync, PDL-aware, saves 40 quant launches/tok on p1_max32!)
// Grid: dim3(I / 32, T), Block: 32 (1 warp = 1 Q8_32 block of 32 elements)
template <bool UsePDL>
__global__ void __launch_bounds__(32, 12) k_shared_swiglu_q8(
    const float* gu, int32_t* __restrict__ qx_out, float* __restrict__ xsc_out,
    int I, bool contiguous_gu) {
  const int blk = blockIdx.x;
  const int t   = blockIdx.y;
  const int lane = threadIdx.x;
  const int j = blk * 32 + lane;
  if constexpr (UsePDL) lb_pdl_wait();
  const size_t base = size_t(t) * (2 * I);
  const float g = contiguous_gu ? lb_ldca_f32(gu + base + j) : lb_ldca_f32(gu + base + 2 * j);
  const float u = contiguous_gu ? lb_ldca_f32(gu + base + I + j) : lb_ldca_f32(gu + base + 2 * j + 1);
  const float v = (g / (1.0f + expf(-g))) * u;
  const float am = lb_warp_max(fabsf(v));
  const float sc = am * (1.0f / 127.0f);
  const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  const int qi = max(-127, min(127, __float2int_rn(v * inv)));
  const uint32_t q0 = uint32_t(qi) & 0xFFu;
  const uint32_t q1 = __shfl_down_sync(0xffffffffu, q0, 1);
  const uint32_t q2 = __shfl_down_sync(0xffffffffu, q0, 2);
  const uint32_t q3 = __shfl_down_sync(0xffffffffu, q0, 3);
  const int blks = I >> 5;
  if ((lane & 3) == 0) {
    qx_out[(size_t(t) * blks + blk) * 8 + (lane >> 2)] =
        int32_t(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
  }
  if (lane == 0) xsc_out[size_t(t) * blks + blk] = sc;
  if constexpr (UsePDL) lb_pdl_trigger();
}

__global__ void k_shared_gate_add_pre(const float* __restrict__ sh_g, const float* __restrict__ sh_out,
                                      float* __restrict__ moe_out, int H) {
  const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  if (c4 >= (H >> 2)) return;
  const float g = sh_g[t];
  const float4 sv = reinterpret_cast<const float4*>(sh_out + size_t(t) * H)[c4];
  float4* dst = reinterpret_cast<float4*>(moe_out + size_t(t) * H) + c4;
  float4 mv = *dst;
  mv.x += g * sv.x; mv.y += g * sv.y; mv.z += g * sv.z; mv.w += g * sv.w;
  *dst = mv;
}

__global__ void k_shared_gate_add(const float* __restrict__ x, const float* __restrict__ w,
                                  const float* __restrict__ sh_out, float* __restrict__ moe_out, int H) {
  __shared__ float s_dot[8];
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  float acc = 0.0f;
  for (int c = tid; c < H; c += 256) acc += x[size_t(t) * H + c] * w[c];
  acc = lb_warp_sum(acc);
  if ((tid & 31) == 0) s_dot[tid >> 5] = acc;
  __syncthreads();
  float tot = 0.0f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) tot += s_dot[k];
  const float g = 1.0f / (1.0f + expf(-tot));
  for (int c = tid; c < H; c += 256) {
    moe_out[size_t(t) * H + c] += g * sh_out[size_t(t) * H + c];
  }
}

// ---- 2-Stage Parallel Argmax (PDL for T==1, Batched for T>=1) ----
constexpr int32_t kArgmaxInvalidScore = INT32_MIN;

// Order FP32 scores without flushing subnormals in fast-math builds. Both zeros tie.
__device__ __forceinline__ int32_t argmax_score(float value) {
  const int32_t bits = __float_as_int(value);
  if ((bits & 0x7fffffff) > 0x7f800000) return kArgmaxInvalidScore;  // Below every non-NaN score.
  return bits < 0 ? INT32_MIN - bits : bits;
}

template <bool UsePDL>
__global__ void k_argmax_stage1_pdl(const float* lg, int V, float* __restrict__ bv_out, int32_t* __restrict__ bi_out) {
  __shared__ int32_t sv[8];
  __shared__ int si[8];
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int t = blockIdx.y;
  const int stride = gridDim.x * 256;
  if constexpr (UsePDL) lb_pdl_wait();
  const float* row = lg + size_t(t) * V;
  int32_t bv = kArgmaxInvalidScore;
  int bi = 0;  // A row with no valid score returns token zero.
  for (int i = bid * 256 + tid; i < V; i += stride) {
    const int32_t v = argmax_score(lb_ldca_f32(row + i));
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const int32_t ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
  __syncthreads();
  if (tid == 0) {
    int32_t fv = sv[0];
    int fi = si[0];
    #pragma unroll
    for (int k = 1; k < 8; ++k) {
      if (sv[k] > fv || (sv[k] == fv && si[k] < fi)) { fv = sv[k]; fi = si[k]; }
    }
    bv_out[size_t(t) * gridDim.x + bid] = __int_as_float(fv);
    bi_out[size_t(t) * gridDim.x + bid] = fi;
  }
  if constexpr (UsePDL) lb_pdl_trigger();
}

template <bool UsePDL>
__global__ void k_argmax_stage2_pdl(const float* bv_in, const int32_t* bi_in,
                                    int n, int32_t* __restrict__ out_tok) {
  __shared__ int32_t sv[8];
  __shared__ int si[8];
  const int tid = threadIdx.x;
  const int t = blockIdx.y;
  if constexpr (UsePDL) lb_pdl_wait();
  const float* bvr = bv_in + size_t(t) * n;
  const int32_t* bir = bi_in + size_t(t) * n;
  int32_t bv = (tid < n) ? __float_as_int(lb_ldca_f32(bvr + tid)) : kArgmaxInvalidScore;
  int bi = (tid < n) ? lb_ldca_i32(bir + tid) : 0;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const int32_t ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
  __syncthreads();
  if (tid == 0) {
    int32_t fv = sv[0];
    int fi = si[0];
    #pragma unroll
    for (int k = 1; k < 8; ++k) {
      if (sv[k] > fv || (sv[k] == fv && si[k] < fi)) { fv = sv[k]; fi = si[k]; }
    }
    out_tok[t] = fi;
  }
  if constexpr (UsePDL) lb_pdl_trigger();
}

// ============================================================================
// Ultra-Fast M=2..8 Zero-SMEM Tensor Core GEMM & 1020-CTA Fused LM Head+Argmax
//   - NVFP4 : Native FP16 TC `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`
//             (unscaled E2M1 -> F16x2 + per-16 FP32 scale -> BIT-EXACT w/ M=1!)
//   - Q8_32 : Native INT8 TC `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`
//             (zero dequant, BIT-EXACT w/ M=1 dp4a!)
//   - BF16/MXFP8 : BF16 TC `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`
// ============================================================================

__device__ __forceinline__ uint32_t q4_e2m1x2_f16x2_u32(uint32_t byte) {
  return lb_e2m1x2_f16x2_u32(byte);
}

__device__ __forceinline__ void q4_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if Q4_HAS_SM80
#if defined(YSKN_HIP_RDNA4)
  { float _c[4] = {d0, d1, d2, d3}; const unsigned _a[4] = {a0, a1, a2, a3}; yskn_hip::mma_f16(_c, _a, b0, b1); d0 = _c[0]; d1 = _c[1]; d2 = _c[2]; d3 = _c[3]; }
#else
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
#else
  const int tig = static_cast<int>(threadIdx.x) & 3;
  const float2 fa0 = __half22float2(lb_u32_as_h2(a0));
  const float2 fa1 = __half22float2(lb_u32_as_h2(a1));
  const float2 fa2 = __half22float2(lb_u32_as_h2(a2));
  const float2 fa3 = __half22float2(lb_u32_as_h2(a3));
  float r0_e[4], r0_o[4], r1_e[4], r1_o[4];
  #pragma unroll
  for (int g = 0; g < 4; ++g) {
    const int ce = ((2 * g) << 2) | tig;
    const float2 fbe0 = __half22float2(lb_u32_as_h2(__shfl_sync(0xffffffffu, b0, ce)));
    const float2 fbe1 = __half22float2(lb_u32_as_h2(__shfl_sync(0xffffffffu, b1, ce)));
    r0_e[g] = fmaf(fa2.y, fbe1.y, fmaf(fa2.x, fbe1.x, fmaf(fa0.y, fbe0.y, fa0.x * fbe0.x)));
    r1_e[g] = fmaf(fa3.y, fbe1.y, fmaf(fa3.x, fbe1.x, fmaf(fa1.y, fbe0.y, fa1.x * fbe0.x)));

    const int co = ((2 * g + 1) << 2) | tig;
    const float2 fbo0 = __half22float2(lb_u32_as_h2(__shfl_sync(0xffffffffu, b0, co)));
    const float2 fbo1 = __half22float2(lb_u32_as_h2(__shfl_sync(0xffffffffu, b1, co)));
    r0_o[g] = fmaf(fa2.y, fbo1.y, fmaf(fa2.x, fbo1.x, fmaf(fa0.y, fbo0.y, fa0.x * fbo0.x)));
    r1_o[g] = fmaf(fa3.y, fbo1.y, fmaf(fa3.x, fbo1.x, fmaf(fa1.y, fbo0.y, fa1.x * fbo0.x)));
  }
  d0 += lb_reduce_scatter4_f32(r0_e[0], r0_e[1], r0_e[2], r0_e[3], tig);
  d1 += lb_reduce_scatter4_f32(r0_o[0], r0_o[1], r0_o[2], r0_o[3], tig);
  d2 += lb_reduce_scatter4_f32(r1_e[0], r1_e[1], r1_e[2], r1_e[3], tig);
  d3 += lb_reduce_scatter4_f32(r1_o[0], r1_o[1], r1_o[2], r1_o[3], tig);
#endif
}

__device__ __forceinline__ void q4_mma_m16n8k32_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if Q4_HAS_SM80
#if defined(YSKN_HIP_RDNA4)
  { int _d[4] = {d0, d1, d2, d3}; const unsigned _a[4] = {a0, a1, a2, a3}; yskn_hip::mma_s8s8_wmma(_d, _a, b0, b1); d0 = _d[0]; d1 = _d[1]; d2 = _d[2]; d3 = _d[3]; }
#else
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
#else
  const int tig = static_cast<int>(threadIdx.x) & 3;
  int r0_e[4], r0_o[4], r1_e[4], r1_o[4];
  #pragma unroll
  for (int g = 0; g < 4; ++g) {
    const int ce = ((2 * g) << 2) | tig;
    const int be0 = static_cast<int>(__shfl_sync(0xffffffffu, b0, ce));
    const int be1 = static_cast<int>(__shfl_sync(0xffffffffu, b1, ce));
    r0_e[g] = q4_dp4a_s8(static_cast<int>(a2), be1, q4_dp4a_s8(static_cast<int>(a0), be0, 0));
    r1_e[g] = q4_dp4a_s8(static_cast<int>(a3), be1, q4_dp4a_s8(static_cast<int>(a1), be0, 0));

    const int co = ((2 * g + 1) << 2) | tig;
    const int bo0 = static_cast<int>(__shfl_sync(0xffffffffu, b0, co));
    const int bo1 = static_cast<int>(__shfl_sync(0xffffffffu, b1, co));
    r0_o[g] = q4_dp4a_s8(static_cast<int>(a2), bo1, q4_dp4a_s8(static_cast<int>(a0), bo0, 0));
    r1_o[g] = q4_dp4a_s8(static_cast<int>(a3), bo1, q4_dp4a_s8(static_cast<int>(a1), bo0, 0));
  }
  d0 += lb_reduce_scatter4_i32(r0_e[0], r0_e[1], r0_e[2], r0_e[3], tig);
  d1 += lb_reduce_scatter4_i32(r0_o[0], r0_o[1], r0_o[2], r0_o[3], tig);
  d2 += lb_reduce_scatter4_i32(r1_e[0], r1_e[1], r1_e[2], r1_e[3], tig);
  d3 += lb_reduce_scatter4_i32(r1_o[0], r1_o[1], r1_o[2], r1_o[3], tig);
#endif
}

// Compute 1 tile of 16 rows x <=8 tokens for NVFP4 using FP16 TC m16n8k16 over K-range [bk_beg, bk_end) (in 32-elem blocks)
__device__ __forceinline__ void q4_nvfp4_tc_tile16_m8_range(
    const uint4* __restrict__ W_u4, const uint16_t* __restrict__ Ws_u2,
    const uint32_t* xh_u32, int r_base, int N, int K, int T,
    int bk_beg, int bk_end,
    float& acc0, float& acc1, float& acc2, float& acc3) {
  const int lane = threadIdx.x & 31;
  const int gi = lane >> 2;   // 0..7
  const int tig = lane & 3;   // 0..3
  const int r0 = r_base + gi;
  const int r1 = r0 + 8;
  const bool ok0 = (r0 < N);
  const bool ok1 = (r1 < N);
  const int b32 = K >> 5;
  const int x_stride = K >> 1;  // in uint32_t (__half2) units
  const int sh = tig * 8;

  acc0 = 0.0f; acc1 = 0.0f; acc2 = 0.0f; acc3 = 0.0f;
  const uint4* wp0 = ok0 ? (W_u4 + size_t(r0) * b32) : nullptr;
  const uint4* wp1 = ok1 ? (W_u4 + size_t(r1) * b32) : nullptr;
  const uint16_t* sp0 = ok0 ? (Ws_u2 + size_t(r0) * b32) : nullptr;
  const uint16_t* sp1 = ok1 ? (Ws_u2 + size_t(r1) * b32) : nullptr;
  const uint32_t* xrow = (gi < T) ? (xh_u32 + size_t(gi) * x_stride) : nullptr;

  for (int bk = bk_beg; bk < bk_end; bk += 4) {
    // 4 lanes load 4 consecutive 16B weight blocks (= 64B burst!) via L1::no_allocate.L2::256B!
    const uint4 w0_l = ok0 ? lb_ldl2pf_u4(wp0 + bk + tig) : make_uint4(0, 0, 0, 0);
    const uint4 w1_l = ok1 ? lb_ldl2pf_u4(wp1 + bk + tig) : make_uint4(0, 0, 0, 0);
    const uint32_t sc0_l = ok0 ? uint32_t(__ldg(sp0 + bk + tig)) : 0u;
    const uint32_t sc1_l = ok1 ? uint32_t(__ldg(sp1 + bk + tig)) : 0u;

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int src = (gi << 2) | s;
      const uint32_t w0x = __shfl_sync(0xffffffffu, w0_l.x, src);
      const uint32_t w0y = __shfl_sync(0xffffffffu, w0_l.y, src);
      const uint32_t w0z = __shfl_sync(0xffffffffu, w0_l.z, src);
      const uint32_t w0w = __shfl_sync(0xffffffffu, w0_l.w, src);
      const uint32_t w1x = __shfl_sync(0xffffffffu, w1_l.x, src);
      const uint32_t w1y = __shfl_sync(0xffffffffu, w1_l.y, src);
      const uint32_t w1z = __shfl_sync(0xffffffffu, w1_l.z, src);
      const uint32_t w1w = __shfl_sync(0xffffffffu, w1_l.w, src);
      const float2 sc0 = lb_e4m3x2_f2(uint16_t(__shfl_sync(0xffffffffu, sc0_l, src)));
      const float2 sc1 = lb_e4m3x2_f2(uint16_t(__shfl_sync(0xffffffffu, sc1_l, src)));

      const int xoff = (bk + s) * 16;
      {
        const uint32_t a0 = q4_e2m1x2_f16x2_u32(w0x >> sh);
        const uint32_t a1 = q4_e2m1x2_f16x2_u32(w1x >> sh);
        const uint32_t a2 = q4_e2m1x2_f16x2_u32(w0y >> sh);
        const uint32_t a3 = q4_e2m1x2_f16x2_u32(w1y >> sh);
        const uint32_t b0 = xrow ? lb_ldca_u32(xrow + xoff + tig) : 0u;
        const uint32_t b1 = xrow ? lb_ldca_u32(xrow + xoff + 4 + tig) : 0u;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        q4_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        acc0 = fmaf(d0, sc0.x, acc0); acc1 = fmaf(d1, sc0.x, acc1);
        acc2 = fmaf(d2, sc1.x, acc2); acc3 = fmaf(d3, sc1.x, acc3);
      }
      {
        const uint32_t a0 = q4_e2m1x2_f16x2_u32(w0z >> sh);
        const uint32_t a1 = q4_e2m1x2_f16x2_u32(w1z >> sh);
        const uint32_t a2 = q4_e2m1x2_f16x2_u32(w0w >> sh);
        const uint32_t a3 = q4_e2m1x2_f16x2_u32(w1w >> sh);
        const uint32_t b0 = xrow ? lb_ldca_u32(xrow + xoff + 8 + tig) : 0u;
        const uint32_t b1 = xrow ? lb_ldca_u32(xrow + xoff + 12 + tig) : 0u;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        q4_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        acc0 = fmaf(d0, sc0.y, acc0); acc1 = fmaf(d1, sc0.y, acc1);
        acc2 = fmaf(d2, sc1.y, acc2); acc3 = fmaf(d3, sc1.y, acc3);
      }
    }
  }
}

__device__ __forceinline__ void q4_nvfp4_tc_tile16_m8(
    const uint4* __restrict__ W_u4, const uint16_t* __restrict__ Ws_u2, float outer,
    const uint32_t* xh_u32, int r_base, int N, int K, int T,
    float& acc0, float& acc1, float& acc2, float& acc3) {
  q4_nvfp4_tc_tile16_m8_range(W_u4, Ws_u2, xh_u32, r_base, N, K, T, 0, K >> 5, acc0, acc1, acc2, acc3);
  acc0 *= outer; acc1 *= outer; acc2 *= outer; acc3 *= outer;
}

// 128-Bit Burst-Load (LDG.128 uint4) + 2-Stage Register Prefetch INT8 TC m16n8k32 for Q8_32!
//   - Keeps peak 128-bit LSU throughput (4x fewer LSU ops than LDG.32!) + overlaps bk+2 DRAM fetch with MMA!
template <bool UsePDL>
__device__ __forceinline__ void q4_q8_tc_tile16_m8_range_pdl(
    const uint32_t* __restrict__ W_u32, const __half* __restrict__ Ws,
    const uint32_t* qx_u32, const float* xsc, int r_base, int N, int K, int T,
    int bk_beg, int bk_end,
    float& acc0, float& acc1, float& acc2, float& acc3) {
  const int lane = threadIdx.x & 31;
  const int gi   = lane >> 2;
  const int tig  = lane & 3;
  const int r0   = r_base + gi;
  const int r1   = r0 + 8;
  const bool ok0 = (r0 < N);
  const bool ok1 = (r1 < N);
  const int blks = K >> 5;
  const int u4_stride = blks * 2;
  const int k4_stride = K >> 2;
  const int c0 = 2 * tig;
  const int c1 = c0 + 1;

  acc0 = 0.0f; acc1 = 0.0f; acc2 = 0.0f; acc3 = 0.0f;
  const uint4* W_u4 = reinterpret_cast<const uint4*>(W_u32);
  const uint4* wp0 = ok0 ? (W_u4 + size_t(r0) * u4_stride) : nullptr;
  const uint4* wp1 = ok1 ? (W_u4 + size_t(r1) * u4_stride) : nullptr;
  const __half* sp0 = ok0 ? (Ws + size_t(r0) * blks) : nullptr;
  const __half* sp1 = ok1 ? (Ws + size_t(r1) * blks) : nullptr;

  // Pre-PDL 128-bit burst prefetch (L2::evict_first on sm_90+ to protect 60 MiB gdn_S_pool in L2!) + half2 scale prefetch
  uint4 w0_l = (bk_beg < bk_end && ok0) ? lb_ld_evict_u4(wp0 + bk_beg * 2 + tig) : make_uint4(0, 0, 0, 0);
  uint4 w1_l = (bk_beg < bk_end && ok1) ? lb_ld_evict_u4(wp1 + bk_beg * 2 + tig) : make_uint4(0, 0, 0, 0);
  uint32_t s0_l = (bk_beg < bk_end && ok0) ? lb_ld_evict_u32(reinterpret_cast<const uint32_t*>(sp0 + bk_beg)) : 0u;
  uint32_t s1_l = (bk_beg < bk_end && ok1) ? lb_ld_evict_u32(reinterpret_cast<const uint32_t*>(sp1 + bk_beg)) : 0u;
  if constexpr (UsePDL) lb_pdl_wait();

  const uint32_t* xrow = (gi < T) ? (qx_u32 + size_t(gi) * k4_stride) : nullptr;

  for (int bk = bk_beg; bk < bk_end; bk += 2) {
    uint4 nw0 = make_uint4(0, 0, 0, 0), nw1 = make_uint4(0, 0, 0, 0);
    uint32_t ns0 = 0u, ns1 = 0u;
    if (bk + 2 < bk_end) {
      if (ok0) { nw0 = lb_ld_evict_u4(wp0 + (bk + 2) * 2 + tig); ns0 = lb_ld_evict_u32(reinterpret_cast<const uint32_t*>(sp0 + bk + 2)); }
      if (ok1) { nw1 = lb_ld_evict_u4(wp1 + (bk + 2) * 2 + tig); ns1 = lb_ld_evict_u32(reinterpret_cast<const uint32_t*>(sp1 + bk + 2)); }
    }
    const uint4 tw0 = lb_transpose4x4_u4(w0_l, tig);
    const uint4 tw1 = lb_transpose4x4_u4(w1_l, tig);
    const __half2 h2_0 = lb_u32_as_h2(s0_l);
    const __half2 h2_1 = lb_u32_as_h2(s1_l);
    const float2 sf0 = __half22float2(h2_0);
    const float2 sf1 = __half22float2(h2_1);
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
      const uint32_t v0_lo = (s == 0) ? tw0.x : tw0.z;
      const uint32_t v0_hi = (s == 0) ? tw0.y : tw0.w;
      const uint32_t v1_lo = (s == 0) ? tw1.x : tw1.z;
      const uint32_t v1_hi = (s == 0) ? tw1.y : tw1.w;
      const int b = bk + s;
      const int off = b * 8;
      const uint32_t b0 = xrow ? lb_ldca_u32(xrow + off + tig)     : 0u;
      const uint32_t b1 = xrow ? lb_ldca_u32(xrow + off + 4 + tig) : 0u;
      int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
      q4_mma_m16n8k32_s8(d0, d1, d2, d3, v0_lo, v1_lo, v0_hi, v1_hi, b0, b1);
      const float ws0 = ok0 ? ((s == 0) ? sf0.x : sf0.y) : 0.0f;
      const float ws1 = ok1 ? ((s == 0) ? sf1.x : sf1.y) : 0.0f;
      const float xs0 = (c0 < T) ? lb_ldca_f32(xsc + size_t(c0) * blks + b) : 0.0f;
      const float xs1 = (c1 < T) ? lb_ldca_f32(xsc + size_t(c1) * blks + b) : 0.0f;
      acc0 = fmaf(float(d0), ws0 * xs0, acc0);
      acc1 = fmaf(float(d1), ws0 * xs1, acc1);
      acc2 = fmaf(float(d2), ws1 * xs0, acc2);
      acc3 = fmaf(float(d3), ws1 * xs1, acc3);
    }
    w0_l = nw0; w1_l = nw1; s0_l = ns0; s1_l = ns1;
  }
}

__device__ __forceinline__ void q4_q8_tc_tile16_m8(
    const uint32_t* __restrict__ W_u32, const __half* __restrict__ Ws,
    const uint32_t* qx_u32, const float* xsc, int r_base, int N, int K, int T,
    float& acc0, float& acc1, float& acc2, float& acc3) {
  q4_q8_tc_tile16_m8_range_pdl<false>(W_u32, Ws, qx_u32, xsc,
                                      r_base, N, K, T, 0, K >> 5, acc0, acc1, acc2, acc3);
}

#if defined(YSKN_HIP_RDNA4)
using q4_v4i_hip = int32_t __attribute__((ext_vector_type(4)));
__device__ __forceinline__ int4 q4_nt_i4_hip(const int4* p) {
  const q4_v4i_hip v = __builtin_nontemporal_load(reinterpret_cast<const q4_v4i_hip*>(p));
  return make_int4(v[0], v[1], v[2], v[3]);
}

// 100% coalesced 512B-burst (4 full 128B cache lines per global_load_b128 nt!) 1-row-per-wave dp4a_ss for Q8_32 M=2..8.
// Computes row `row` over Q8_32 blocks [bk_beg, bk_end). On lane == 0, out_acc[t] holds exact dot product for t < T.
__device__ __forceinline__ void q4_q8_row_dp4a_m8_range_hip(
    const int4* __restrict__ W_i4, const __half* __restrict__ Ws,
    const int4* __restrict__ X_i4, const float* __restrict__ xsc,
    int row, int K, int T, int bk_beg, int bk_end,
    float (&out_acc)[8]) {
  const int lane = threadIdx.x & 31;
  const int blks = K >> 5;
  const int u4_stride = blks * 2;
  const int u_beg = bk_beg * 2;
  const int u_end = bk_end * 2;

  const int4*   wp = W_i4 + size_t(row) * u4_stride;
  const __half* sp = Ws   + size_t(row) * blks;

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  const int u0 = u_beg + lane;
  int4 w_cur = (u0 < u_end) ? q4_nt_i4_hip(wp + u0) : make_int4(0, 0, 0, 0);
  __half s_cur = ((lane & 1) == 0 && u0 < u_end) ? __ldg(sp + (u0 >> 1)) : __float2half(0.0f);

  for (int u = u0; u < u_end; u += 32) {
    const int un = u + 32;
    int4 w_nxt;
    __half s_nxt;
    if (un < u_end) {
      w_nxt = q4_nt_i4_hip(wp + un);
      if ((lane & 1) == 0) s_nxt = __ldg(sp + (un >> 1));
    }
    const int b = u >> 1;
    const float ws = ((lane & 1) == 0) ? __half2float(s_cur) : 0.0f;
    if (T == 8) {
      int dt[8];
      #pragma unroll
      for (int t = 0; t < 8; ++t) {
        const int4 xv = q4_ldca_i4(X_i4 + size_t(t) * u4_stride + u);
        int d = yskn_hip::dp4a_ss(static_cast<unsigned>(w_cur.x), static_cast<unsigned>(xv.x), 0);
        d = yskn_hip::dp4a_ss(static_cast<unsigned>(w_cur.y), static_cast<unsigned>(xv.y), d);
        d = yskn_hip::dp4a_ss(static_cast<unsigned>(w_cur.z), static_cast<unsigned>(xv.z), d);
        d = yskn_hip::dp4a_ss(static_cast<unsigned>(w_cur.w), static_cast<unsigned>(xv.w), d);
        dt[t] = d + __shfl_xor_sync(0xffffffffu, d, 1);
      }
      if ((lane & 1) == 0) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
          acc[t] = fmaf(static_cast<float>(dt[t]), ws * lb_ldca_f32(xsc + size_t(t) * blks + b), acc[t]);
        }
      }
    } else {
      int dt[8];
      #pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (t < T) {
          const int4 xv = q4_ldca_i4(X_i4 + size_t(t) * u4_stride + u);
          int d = yskn_hip::dp4a_ss(static_cast<unsigned>(w_cur.x), static_cast<unsigned>(xv.x), 0);
          d = yskn_hip::dp4a_ss(static_cast<unsigned>(w_cur.y), static_cast<unsigned>(xv.y), d);
          d = yskn_hip::dp4a_ss(static_cast<unsigned>(w_cur.z), static_cast<unsigned>(xv.z), d);
          d = yskn_hip::dp4a_ss(static_cast<unsigned>(w_cur.w), static_cast<unsigned>(xv.w), d);
          dt[t] = d + __shfl_xor_sync(0xffffffffu, d, 1);
        }
      }
      if ((lane & 1) == 0) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
          if (t < T) {
            acc[t] = fmaf(static_cast<float>(dt[t]), ws * lb_ldca_f32(xsc + size_t(t) * blks + b), acc[t]);
          }
        }
      }
    }
    if (un < u_end) { w_cur = w_nxt; s_cur = s_nxt; }
  }

  #pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t < T) {
      float v = acc[t];
      v += __shfl_xor_sync(0xffffffffu, v, 16);
      v += __shfl_xor_sync(0xffffffffu, v, 8);
      v += __shfl_xor_sync(0xffffffffu, v, 4);
      v += __shfl_xor_sync(0xffffffffu, v, 2);
      out_acc[t] = v;
    } else {
      out_acc[t] = 0.0f;
    }
  }
}
#endif

// High-occupancy M=2..8 TC Linear:
//   KW == 1: 1 warp/CTA = 16 rows/CTA (16 CTAs/SM = 512 thr/SM on Q8 Zero-SHFL!)
//   KW == 4: 4 warps/CTA Split-K=4 on 16 rows/CTA (6 CTAs/SM = 768 thr/SM!)
template <int FMT, int KW, bool UsePDL = false>
#if defined(YSKN_HIP_RDNA4)
__global__ void __launch_bounds__((FMT == 1 && KW == 1) ? 256 : KW * 32, 4) k_linear_tc_m8_fast(
#else
__global__ void __launch_bounds__(KW * 32, KW == 1 ? (FMT == 1 ? 16 : 8) : (FMT == 1 ? 6 : 4)) k_linear_tc_m8_fast(
#endif
    const void* __restrict__ W_v, const void* __restrict__ Ws_v, const float* __restrict__ Wout,
    const uint32_t* x_u32, const float* xsc_opt, float* __restrict__ Y,
    int N, int K, int T, bool add) {
#if !Q4_HAS_SM80
  if constexpr (FMT == 1) {
    // V100/AMD delayed-reduction dp4a/sudot4 path: 2 rows/pass per warp, 1 final warp_sum, 0 s_red, 0 syncs!
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int r_base = static_cast<int>(blockIdx.x) * 16;
    if (r_base >= N) return;
    const int blks   = K >> 5;
    const int row_i4 = blks * 2;
    const int4*   W_i4 = reinterpret_cast<const int4*>(W_v);
    const __half* Ws   = static_cast<const __half*>(Ws_v);
    const int4*   X_i4 = reinterpret_cast<const int4*>(x_u32);
    constexpr int ROWS_PER_WARP = 16 / KW;
    const int rw_base = r_base + warp * ROWS_PER_WARP;
    for (int rp = 0; rp < ROWS_PER_WARP; rp += 2) {
      const int ra = rw_base + rp;
      if (ra >= N) break;
      const int rb = ra + 1;
      const bool ok_b = (rb < N);
      const int4*   wa_p = W_i4 + size_t(ra) * row_i4;
      const __half* sa_p = Ws   + size_t(ra) * blks;
      const int4*   wb_p = ok_b ? (wa_p + row_i4) : nullptr;
      const __half* sb_p = ok_b ? (sa_p + blks)   : nullptr;
      float acc_a[8], acc_b[8];
      #pragma unroll
      for (int t = 0; t < 8; ++t) { acc_a[t] = 0.0f; acc_b[t] = 0.0f; }
      #pragma unroll 1
      for (int b = lane; b < blks; b += 32) {
        const int4 wa0 = lb_ldl2pf_i4(wa_p + 2 * b + 0);
        const int4 wa1 = lb_ldl2pf_i4(wa_p + 2 * b + 1);
        const float wsa = __half2float(__ldg(sa_p + b));
        int4 wb0 = make_int4(0, 0, 0, 0), wb1 = make_int4(0, 0, 0, 0);
        float wsb = 0.0f;
        if (ok_b) {
          wb0 = lb_ldl2pf_i4(wb_p + 2 * b + 0);
          wb1 = lb_ldl2pf_i4(wb_p + 2 * b + 1);
          wsb = __half2float(__ldg(sb_p + b));
        }
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
          if (t < T) {
            const int4 x0 = lb_ldca_i4(X_i4 + size_t(t) * row_i4 + 2 * b + 0);
            const int4 x1 = lb_ldca_i4(X_i4 + size_t(t) * row_i4 + 2 * b + 1);
            const float xs = lb_ldca_f32(xsc_opt + size_t(t) * blks + b);
            acc_a[t] = fmaf(float(q4_dp4a_32(wa0, wa1, x0, x1)), wsa * xs, acc_a[t]);
            if (ok_b) acc_b[t] = fmaf(float(q4_dp4a_32(wb0, wb1, x0, x1)), wsb * xs, acc_b[t]);
          }
        }
      }
      #pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (t < T) {
          const float sa = lb_warp_sum(acc_a[t]);
          if (lane == 0) { const size_t i = size_t(t) * N + ra; Y[i] = add ? (Y[i] + sa) : sa; }
          if (ok_b) {
            const float sb = lb_warp_sum(acc_b[t]);
            if (lane == 0) { const size_t i = size_t(t) * N + rb; Y[i] = add ? (Y[i] + sb) : sb; }
          }
        }
      }
    }
    return;
  }
#endif
  __shared__ float s_red[KW > 1 ? KW : 1][16 * 8];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
#if defined(YSKN_HIP_RDNA4)
  if constexpr (FMT == 1) {
    const int blks = K >> 5;
    const int u4_stride = blks * 2;
    const int4* X_i4 = reinterpret_cast<const int4*>(x_u32);
    if constexpr (KW == 1) {
      const int row = static_cast<int>(blockIdx.x) * 8 + warp;
      if (row >= N) return;
      for (int t0 = 0; t0 < T; t0 += 8) {
        const int tb = min(8, T - t0);
        float acc[8];
        q4_q8_row_dp4a_m8_range_hip(
            static_cast<const int4*>(W_v), static_cast<const __half*>(Ws_v),
            X_i4 + size_t(t0) * u4_stride, xsc_opt + size_t(t0) * blks,
            row, K, tb, 0, blks, acc);
        if (lane == 0) {
          #pragma unroll
          for (int t = 0; t < 8; ++t) {
            if (t < tb) {
              const size_t idx = size_t(t0 + t) * N + row;
              Y[idx] = add ? (Y[idx] + acc[t]) : acc[t];
            }
          }
        }
      }
    } else {
      const int row = static_cast<int>(blockIdx.x);
      if (row >= N) return;
      const int bk_step = blks / KW;
      const int bk_beg  = warp * bk_step;
      const int bk_end  = bk_beg + bk_step;
      for (int t0 = 0; t0 < T; t0 += 8) {
        const int tb = min(8, T - t0);
        float acc[8];
        q4_q8_row_dp4a_m8_range_hip(
            static_cast<const int4*>(W_v), static_cast<const __half*>(Ws_v),
            X_i4 + size_t(t0) * u4_stride, xsc_opt + size_t(t0) * blks,
            row, K, tb, bk_beg, bk_end, acc);
        if (lane == 0) {
          #pragma unroll
          for (int t = 0; t < 8; ++t) {
            if (t < tb) s_red[warp][t0 + t] = acc[t];
          }
        }
      }
      __syncthreads();
      const int tid = threadIdx.x;
      if (tid < T) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < KW; ++w) sum += s_red[w][tid];
        const size_t idx = size_t(tid) * N + row;
        Y[idx] = add ? (Y[idx] + sum) : sum;
      }
    }
    return;
  }
#endif
  const int gi   = lane >> 2;
  const int tig  = lane & 3;
  const int r_base = blockIdx.x * 16;
  if (r_base >= N) return;

  const int blks = K >> 5;
  const int bk_step = blks / KW;
  const int bk_beg  = warp * bk_step;
  const int bk_end  = bk_beg + bk_step;

  float a0, a1, a2, a3;
  if constexpr (FMT == 0) {
    if constexpr (UsePDL) lb_pdl_wait();
    q4_nvfp4_tc_tile16_m8_range(static_cast<const uint4*>(W_v), static_cast<const uint16_t*>(Ws_v),
                                x_u32, r_base, N, K, T, bk_beg, bk_end, a0, a1, a2, a3);
  } else {
    q4_q8_tc_tile16_m8_range_pdl<UsePDL>(static_cast<const uint32_t*>(W_v), static_cast<const __half*>(Ws_v),
                                         x_u32, xsc_opt, r_base, N, K, T, bk_beg, bk_end, a0, a1, a2, a3);
  }

  const float outer = (FMT == 0 && Wout) ? __ldg(Wout) : 1.0f;
  const int r0 = r_base + gi, r1 = r0 + 8;
  const int c0 = 2 * tig, c1 = c0 + 1;

  if constexpr (KW == 1) {
    a0 *= outer; a1 *= outer; a2 *= outer; a3 *= outer;
    if (r0 < N) {
      if (c0 < T) { size_t i = size_t(c0) * N + r0; Y[i] = add ? (Y[i] + a0) : a0; }
      if (c1 < T) { size_t i = size_t(c1) * N + r0; Y[i] = add ? (Y[i] + a1) : a1; }
    }
    if (r1 < N) {
      if (c0 < T) { size_t i = size_t(c0) * N + r1; Y[i] = add ? (Y[i] + a2) : a2; }
      if (c1 < T) { size_t i = size_t(c1) * N + r1; Y[i] = add ? (Y[i] + a3) : a3; }
    }
  } else {
    s_red[warp][c0 * 16 + gi]     = a0;
    s_red[warp][c1 * 16 + gi]     = a1;
    s_red[warp][c0 * 16 + gi + 8] = a2;
    s_red[warp][c1 * 16 + gi + 8] = a3;
    __syncthreads();
    const int tid = threadIdx.x;  // 0..127 -> tok = tid>>4 (0..7), rloc = tid&15 (0..15)
    const int tok  = tid >> 4;
    const int rloc = tid & 15;
    const int row  = r_base + rloc;
    if (tok < T && row < N) {
      float sum = 0.0f;
      #pragma unroll
      for (int w = 0; w < KW; ++w) sum += s_red[w][tid];
      sum *= outer;
      const size_t idx = size_t(tok) * N + row;
      Y[idx] = add ? (Y[idx] + sum) : sum;
    }
  }
  if constexpr (UsePDL) lb_pdl_trigger();
}

// Split-K=2 (256-CTA) Zero-SHFL Q8_32 INT8-TC for [2048, 4096] (gdn.out & qsa.o on p1_max32 M=2..8!)
//   - Grid: dim3(ntiles=128, 2) = 256 CTAs (saturates all 170 SMs!), Block: 128 thr (4 warps, 16 blocks/warp)
//   - Writes [2, T, N] partials into L2-resident y_part2 for zero-atomic fused HC_combine_norm!
template <bool UsePDL>
#if defined(YSKN_HIP_RDNA4)
__global__ void __launch_bounds__(256, 4) k_linear_tc_m8_q8_sk2_pdl(
    const uint32_t* __restrict__ W_u32, const __half* __restrict__ Ws,
    const uint32_t* qx_u32, const float* xsc,
    float* __restrict__ y_part2, int N, int K, int T) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row  = static_cast<int>(blockIdx.x) * 8 + warp;
  const int ks   = static_cast<int>(blockIdx.y);
  if (row >= N) return;

  const int blks      = K >> 5;
  const int u4_stride = blks * 2;
  const int half_blks = K >> 6;
  const int bk_beg    = ks * half_blks;
  const int bk_end    = bk_beg + half_blks;
  const int4* X_i4    = reinterpret_cast<const int4*>(qx_u32);
  for (int t0 = 0; t0 < T; t0 += 8) {
    const int tb = min(8, T - t0);
    float acc[8];
    q4_q8_row_dp4a_m8_range_hip(
        reinterpret_cast<const int4*>(W_u32), Ws,
        X_i4 + size_t(t0) * u4_stride, xsc + size_t(t0) * blks,
        row, K, tb, bk_beg, bk_end, acc);
    if (lane == 0) {
      #pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (t < tb) y_part2[(size_t(ks) * T + t0 + t) * N + row] = acc[t];
      }
    }
  }
}
#else
__global__ void __launch_bounds__(128, 6) k_linear_tc_m8_q8_sk2_pdl(
    const uint32_t* __restrict__ W_u32, const __half* __restrict__ Ws,
    const uint32_t* qx_u32, const float* xsc,
    float* __restrict__ y_part2, int N, int K, int T) {
#if !Q4_HAS_SM80
  // V100/AMD delayed-reduction dp4a/sudot4 Split-K=2: each warp owns 4 rows (2 rows/pass), 0 s_red, 0 syncs!
  const int warp      = threadIdx.x >> 5;
  const int lane      = threadIdx.x & 31;
  const int r_base    = static_cast<int>(blockIdx.x) * 16;
  const int ks        = static_cast<int>(blockIdx.y);
  if (r_base >= N) return;
  const int blks      = K >> 5;
  const int row_i4    = blks * 2;
  const int half_blks = K >> 6;
  const int bk_beg    = ks * half_blks;
  const int bk_end    = bk_beg + half_blks;
  const int4* W_i4    = reinterpret_cast<const int4*>(W_u32);
  const int4* X_i4    = reinterpret_cast<const int4*>(qx_u32);
  const int rw_base   = r_base + warp * 4;
  for (int rp = 0; rp < 4; rp += 2) {
    const int ra = rw_base + rp;
    if (ra >= N) break;
    const int rb = ra + 1;
    const bool ok_b = (rb < N);
    const int4*   wa_p = W_i4 + size_t(ra) * row_i4;
    const __half* sa_p = Ws   + size_t(ra) * blks;
    const int4*   wb_p = ok_b ? (wa_p + row_i4) : nullptr;
    const __half* sb_p = ok_b ? (sa_p + blks)   : nullptr;
    float acc_a[8], acc_b[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) { acc_a[t] = 0.0f; acc_b[t] = 0.0f; }
    #pragma unroll 1
    for (int b = bk_beg + lane; b < bk_end; b += 32) {
      const int4 wa0 = lb_ldl2pf_i4(wa_p + 2 * b + 0);
      const int4 wa1 = lb_ldl2pf_i4(wa_p + 2 * b + 1);
      const float wsa = __half2float(__ldg(sa_p + b));
      int4 wb0 = make_int4(0, 0, 0, 0), wb1 = make_int4(0, 0, 0, 0);
      float wsb = 0.0f;
      if (ok_b) {
        wb0 = lb_ldl2pf_i4(wb_p + 2 * b + 0);
        wb1 = lb_ldl2pf_i4(wb_p + 2 * b + 1);
        wsb = __half2float(__ldg(sb_p + b));
      }
      #pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (t < T) {
          const int4 x0 = lb_ldca_i4(X_i4 + size_t(t) * row_i4 + 2 * b + 0);
          const int4 x1 = lb_ldca_i4(X_i4 + size_t(t) * row_i4 + 2 * b + 1);
          const float xs = lb_ldca_f32(xsc + size_t(t) * blks + b);
          acc_a[t] = fmaf(float(q4_dp4a_32(wa0, wa1, x0, x1)), wsa * xs, acc_a[t]);
          if (ok_b) acc_b[t] = fmaf(float(q4_dp4a_32(wb0, wb1, x0, x1)), wsb * xs, acc_b[t]);
        }
      }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < T) {
        const float sa = lb_warp_sum(acc_a[t]);
        if (lane == 0) y_part2[(size_t(ks) * T + t) * N + ra] = sa;
        if (ok_b) {
          const float sb = lb_warp_sum(acc_b[t]);
          if (lane == 0) y_part2[(size_t(ks) * T + t) * N + rb] = sb;
        }
      }
    }
  }
#else
  __shared__ float s_red[4][128];
  const int warp   = threadIdx.x >> 5;
  const int lane   = threadIdx.x & 31;
  const int gi     = lane >> 2;
  const int tig    = lane & 3;
  const int r_base = static_cast<int>(blockIdx.x) * 16;
  const int ks     = static_cast<int>(blockIdx.y);  // 0 or 1
  if (r_base >= N) return;

  const int half_blks = K >> 6;           // 64 for K=4096
  const int bk_step   = half_blks >> 2;   // 16 per warp
  const int bk_beg    = ks * half_blks + warp * bk_step;
  const int bk_end    = bk_beg + bk_step;

  float a0, a1, a2, a3;
  q4_q8_tc_tile16_m8_range_pdl<UsePDL>(W_u32, Ws, qx_u32, xsc, r_base, N, K, T, bk_beg, bk_end, a0, a1, a2, a3);

  const int c0 = 2 * tig, c1 = c0 + 1;
  s_red[warp][c0 * 16 + gi]     = a0;
  s_red[warp][c1 * 16 + gi]     = a1;
  s_red[warp][c0 * 16 + gi + 8] = a2;
  s_red[warp][c1 * 16 + gi + 8] = a3;
  __syncthreads();

  const int tid  = threadIdx.x;
  const int tok  = tid >> 4;
  const int rloc = tid & 15;
  const int row  = r_base + rloc;
  if (tok < T && row < N) {
    const float sum = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
    y_part2[(size_t(ks) * T + tok) * N + row] = sum;
  }
  if constexpr (UsePDL) lb_pdl_trigger();
#endif
}
#endif

#if defined(YSKN_HIP_RDNA4)
// Zero-tail 0-ULP-exact LDS-staged-X persistent NR=2 512B-burst dp4a_ss for Q8_32 M=2..8 (linear & sk2).
// Grid: dim3(gdim, IsSk2 ? 2 : 1), Block: 256 thr (8 warps x 2 rows = 16 rows/group), 18 KiB LDS (3 CTAs/WGP!).
template <int K_SEG, bool IsSk2>
__global__ void __launch_bounds__(256, 3) k_linear_q8_lds_m8_hip(
    const uint32_t* __restrict__ W_u32, const __half* __restrict__ Ws,
    const uint32_t* __restrict__ qx_u32, const float* __restrict__ xsc,
    float* __restrict__ Y, int N, int K, int T, bool add) {
  constexpr int BLKS_SEG = K_SEG >> 5;
  constexpr int U_SEG    = K_SEG >> 4;
  __shared__ __align__(16) int4 s_qx[8][U_SEG];
  __shared__ float s_xsc[8][BLKS_SEG];

  const int bid       = static_cast<int>(blockIdx.x);
  const int gdim      = static_cast<int>(gridDim.x);
  const int ks        = IsSk2 ? static_cast<int>(blockIdx.y) : 0;
  const int tid       = threadIdx.x;
  const int warp      = tid >> 5;
  const int lane      = tid & 31;
  const int b_lane    = lane >> 1;
  const int blks      = K >> 5;
  const int u4_stride = blks * 2;
  const int bk_beg    = IsSk2 ? (ks * BLKS_SEG) : 0;
  const int u_beg     = bk_beg * 2;

  const int4* W_i4 = reinterpret_cast<const int4*>(W_u32);
  const int4* X_i4 = reinterpret_cast<const int4*>(qx_u32);

  // Stage qx[T][U_SEG] & xsc[T][BLKS_SEG] into LDS once per CTA (0 bank conflicts!)
  const int n_u4 = T * U_SEG;
  for (int i = tid; i < n_u4; i += 256) {
    const int tok = i / U_SEG;
    const int u   = i - tok * U_SEG;
    s_qx[tok][u] = q4_ldca_i4(X_i4 + size_t(tok) * u4_stride + u_beg + u);
  }
  const int n_sc = T * BLKS_SEG;
  for (int i = tid; i < n_sc; i += 256) {
    const int tok = i / BLKS_SEG;
    const int b   = i - tok * BLKS_SEG;
    s_xsc[tok][b] = lb_ldca_f32(xsc + size_t(tok) * blks + bk_beg + b);
  }
  __syncthreads();

  const int n_grp  = N >> 4;
  const int base_g = n_grp / gdim;
  const int rem_g  = n_grp % gdim;
  const int g0     = bid * base_g + min(bid, rem_g);
  const int g1     = g0 + base_g + (bid < rem_g ? 1 : 0);

  for (int g = g0; g < g1; ++g) {
    const int r = g * 16 + warp * 2;
    const int4*   wp0 = W_i4 + size_t(r)     * u4_stride + u_beg;
    const int4*   wp1 = W_i4 + size_t(r + 1) * u4_stride + u_beg;
    const __half* sp0 = Ws   + size_t(r)     * blks + bk_beg;
    const __half* sp1 = Ws   + size_t(r + 1) * blks + bk_beg;

    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    int4   w0_cur = q4_nt_i4_hip(wp0 + lane);
    int4   w1_cur = q4_nt_i4_hip(wp1 + lane);
    __half s0_cur = ((lane & 1) == 0) ? __ldg(sp0 + b_lane) : __float2half(0.0f);
    __half s1_cur = ((lane & 1) == 0) ? __ldg(sp1 + b_lane) : __float2half(0.0f);

    #pragma unroll 1
    for (int u_base = 0; u_base < U_SEG; u_base += 32) {
      const int un = u_base + 32;
      int4 w0_nxt, w1_nxt;
      __half s0_nxt, s1_nxt;
      if (un < U_SEG) {
        w0_nxt = q4_nt_i4_hip(wp0 + un + lane);
        w1_nxt = q4_nt_i4_hip(wp1 + un + lane);
        if ((lane & 1) == 0) {
          s0_nxt = __ldg(sp0 + ((un + lane) >> 1));
          s1_nxt = __ldg(sp1 + ((un + lane) >> 1));
        }
      }
      const int u = u_base + lane;
      const int b = (u_base >> 1) + b_lane;
      const float ws0 = ((lane & 1) == 0) ? __half2float(s0_cur) : 0.0f;
      const float ws1 = ((lane & 1) == 0) ? __half2float(s1_cur) : 0.0f;
      if (T == 8) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
          const int4 xv = s_qx[t][u];
          int d0 = yskn_hip::dp4a_ss(static_cast<unsigned>(w0_cur.x), static_cast<unsigned>(xv.x), 0);
          d0 = yskn_hip::dp4a_ss(static_cast<unsigned>(w0_cur.y), static_cast<unsigned>(xv.y), d0);
          d0 = yskn_hip::dp4a_ss(static_cast<unsigned>(w0_cur.z), static_cast<unsigned>(xv.z), d0);
          d0 = yskn_hip::dp4a_ss(static_cast<unsigned>(w0_cur.w), static_cast<unsigned>(xv.w), d0);
          int d1 = yskn_hip::dp4a_ss(static_cast<unsigned>(w1_cur.x), static_cast<unsigned>(xv.x), 0);
          d1 = yskn_hip::dp4a_ss(static_cast<unsigned>(w1_cur.y), static_cast<unsigned>(xv.y), d1);
          d1 = yskn_hip::dp4a_ss(static_cast<unsigned>(w1_cur.z), static_cast<unsigned>(xv.z), d1);
          d1 = yskn_hip::dp4a_ss(static_cast<unsigned>(w1_cur.w), static_cast<unsigned>(xv.w), d1);
          d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
          d1 += __shfl_xor_sync(0xffffffffu, d1, 1);
          if ((lane & 1) == 0) {
            const float xs = s_xsc[t][b];
            acc0[t] = fmaf(static_cast<float>(d0), __fmul_rn(ws0, xs), acc0[t]);
            acc1[t] = fmaf(static_cast<float>(d1), __fmul_rn(ws1, xs), acc1[t]);
          }
        }
      } else {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
          if (t < T) {
            const int4 xv = s_qx[t][u];
            int d0 = yskn_hip::dp4a_ss(static_cast<unsigned>(w0_cur.x), static_cast<unsigned>(xv.x), 0);
            d0 = yskn_hip::dp4a_ss(static_cast<unsigned>(w0_cur.y), static_cast<unsigned>(xv.y), d0);
            d0 = yskn_hip::dp4a_ss(static_cast<unsigned>(w0_cur.z), static_cast<unsigned>(xv.z), d0);
            d0 = yskn_hip::dp4a_ss(static_cast<unsigned>(w0_cur.w), static_cast<unsigned>(xv.w), d0);
            int d1 = yskn_hip::dp4a_ss(static_cast<unsigned>(w1_cur.x), static_cast<unsigned>(xv.x), 0);
            d1 = yskn_hip::dp4a_ss(static_cast<unsigned>(w1_cur.y), static_cast<unsigned>(xv.y), d1);
            d1 = yskn_hip::dp4a_ss(static_cast<unsigned>(w1_cur.z), static_cast<unsigned>(xv.z), d1);
            d1 = yskn_hip::dp4a_ss(static_cast<unsigned>(w1_cur.w), static_cast<unsigned>(xv.w), d1);
            d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
            d1 += __shfl_xor_sync(0xffffffffu, d1, 1);
            if ((lane & 1) == 0) {
              const float xs = s_xsc[t][b];
              acc0[t] = fmaf(static_cast<float>(d0), __fmul_rn(ws0, xs), acc0[t]);
              acc1[t] = fmaf(static_cast<float>(d1), __fmul_rn(ws1, xs), acc1[t]);
            }
          }
        }
      }
      if (un < U_SEG) { w0_cur = w0_nxt; w1_cur = w1_nxt; s0_cur = s0_nxt; s1_cur = s1_nxt; }
    }

    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < T) {
        float v0 = acc0[t];
        float v1 = acc1[t];
        v0 += __shfl_xor_sync(0xffffffffu, v0, 16);
        v1 += __shfl_xor_sync(0xffffffffu, v1, 16);
        v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
        v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
        v0 += __shfl_xor_sync(0xffffffffu, v0, 4);
        v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
        v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
        v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
        if (lane == 0) {
          if constexpr (IsSk2) {
            const size_t base = (size_t(ks) * T + t) * N + r;
            Y[base]     = v0;
            Y[base + 1] = v1;
          } else {
            const size_t base = size_t(t) * N + r;
            Y[base]     = add ? (Y[base] + v0) : v0;
            Y[base + 1] = add ? (Y[base + 1] + v1) : v1;
          }
        }
      }
    }
  }
}

// Zero-tail 0-ULP-exact LDS-staged-X persistent NR=2 512B-burst dp4a_ss for Q8_32 M=9..16 (linear & sk2).
// Grid: dim3(gdim, IsSk2 ? 2 : 1), Block: 256 thr (8 warps x 2 rows = 16 rows/group), 32 KiB LDS (2 CTAs/WGP).
template <int K_SEG, bool IsSk2>
__global__ void __launch_bounds__(256, 2) k_linear_q8_lds_m16_hip(
    const uint32_t* __restrict__ W_u32, const __half* __restrict__ Ws,
    const uint32_t* __restrict__ qx_u32, const float* __restrict__ xsc,
    float* __restrict__ Y, int N, int K, int T, bool add) {
  constexpr int BLKS_SEG = K_SEG >> 5;
  constexpr int U_SEG    = K_SEG >> 4;
  __shared__ __align__(16) int4 s_qx[16][U_SEG];

  const int bid       = static_cast<int>(blockIdx.x);
  const int gdim      = static_cast<int>(gridDim.x);
  const int ks        = IsSk2 ? static_cast<int>(blockIdx.y) : 0;
  const int tid       = threadIdx.x;
  const int warp      = tid >> 5;
  const int lane      = tid & 31;
  const int b_lane    = lane >> 1;
  const int blks      = K >> 5;
  const int u4_stride = blks * 2;
  const int bk_beg    = IsSk2 ? (ks * BLKS_SEG) : 0;
  const int u_beg     = bk_beg * 2;

  const int4* W_i4 = reinterpret_cast<const int4*>(W_u32);
  const int4* X_i4 = reinterpret_cast<const int4*>(qx_u32);

  // Stage qx[T][U_SEG] into 32 KiB LDS once per CTA (xsc is only 4 KiB total -> 100% L1 hit)
  const int n_u4 = T * U_SEG;
  for (int i = tid; i < n_u4; i += 256) {
    const int tok = i / U_SEG;
    const int u   = i - tok * U_SEG;
    s_qx[tok][u] = q4_ldca_i4(X_i4 + size_t(tok) * u4_stride + u_beg + u);
  }
  __syncthreads();

  const int n_grp  = N >> 4;
  const int base_g = n_grp / gdim;
  const int rem_g  = n_grp % gdim;
  const int g0     = bid * base_g + min(bid, rem_g);
  const int g1     = g0 + base_g + (bid < rem_g ? 1 : 0);

  for (int g = g0; g < g1; ++g) {
    const int r = g * 16 + warp * 2;
    const int4*   wp0 = W_i4 + size_t(r)     * u4_stride + u_beg;
    const int4*   wp1 = W_i4 + size_t(r + 1) * u4_stride + u_beg;
    const __half* sp0 = Ws   + size_t(r)     * blks + bk_beg;
    const __half* sp1 = Ws   + size_t(r + 1) * blks + bk_beg;

    float acc0[16], acc1[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    int4   w0_cur = q4_nt_i4_hip(wp0 + lane);
    int4   w1_cur = q4_nt_i4_hip(wp1 + lane);
    __half s0_cur = ((lane & 1) == 0) ? __ldg(sp0 + b_lane) : __float2half(0.0f);
    __half s1_cur = ((lane & 1) == 0) ? __ldg(sp1 + b_lane) : __float2half(0.0f);

    #pragma unroll 1
    for (int u_base = 0; u_base < U_SEG; u_base += 32) {
      const int un = u_base + 32;
      int4 w0_nxt, w1_nxt;
      __half s0_nxt, s1_nxt;
      if (un < U_SEG) {
        w0_nxt = q4_nt_i4_hip(wp0 + un + lane);
        w1_nxt = q4_nt_i4_hip(wp1 + un + lane);
        if ((lane & 1) == 0) {
          s0_nxt = __ldg(sp0 + ((un + lane) >> 1));
          s1_nxt = __ldg(sp1 + ((un + lane) >> 1));
        }
      }
      const int u = u_base + lane;
      const int b = bk_beg + (u_base >> 1) + b_lane;
      const float ws0 = ((lane & 1) == 0) ? __half2float(s0_cur) : 0.0f;
      const float ws1 = ((lane & 1) == 0) ? __half2float(s1_cur) : 0.0f;
      if (T == 16) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
          const int4 xv = s_qx[t][u];
          int d0 = yskn_hip::dp4a_ss(static_cast<unsigned>(w0_cur.x), static_cast<unsigned>(xv.x), 0);
          d0 = yskn_hip::dp4a_ss(static_cast<unsigned>(w0_cur.y), static_cast<unsigned>(xv.y), d0);
          d0 = yskn_hip::dp4a_ss(static_cast<unsigned>(w0_cur.z), static_cast<unsigned>(xv.z), d0);
          d0 = yskn_hip::dp4a_ss(static_cast<unsigned>(w0_cur.w), static_cast<unsigned>(xv.w), d0);
          int d1 = yskn_hip::dp4a_ss(static_cast<unsigned>(w1_cur.x), static_cast<unsigned>(xv.x), 0);
          d1 = yskn_hip::dp4a_ss(static_cast<unsigned>(w1_cur.y), static_cast<unsigned>(xv.y), d1);
          d1 = yskn_hip::dp4a_ss(static_cast<unsigned>(w1_cur.z), static_cast<unsigned>(xv.z), d1);
          d1 = yskn_hip::dp4a_ss(static_cast<unsigned>(w1_cur.w), static_cast<unsigned>(xv.w), d1);
          d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
          d1 += __shfl_xor_sync(0xffffffffu, d1, 1);
          if ((lane & 1) == 0) {
            const float xs = lb_ldca_f32(xsc + size_t(t) * blks + b);
            acc0[t] = fmaf(static_cast<float>(d0), __fmul_rn(ws0, xs), acc0[t]);
            acc1[t] = fmaf(static_cast<float>(d1), __fmul_rn(ws1, xs), acc1[t]);
          }
        }
      } else {
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
          if (t < T) {
            const int4 xv = s_qx[t][u];
            int d0 = yskn_hip::dp4a_ss(static_cast<unsigned>(w0_cur.x), static_cast<unsigned>(xv.x), 0);
            d0 = yskn_hip::dp4a_ss(static_cast<unsigned>(w0_cur.y), static_cast<unsigned>(xv.y), d0);
            d0 = yskn_hip::dp4a_ss(static_cast<unsigned>(w0_cur.z), static_cast<unsigned>(xv.z), d0);
            d0 = yskn_hip::dp4a_ss(static_cast<unsigned>(w0_cur.w), static_cast<unsigned>(xv.w), d0);
            int d1 = yskn_hip::dp4a_ss(static_cast<unsigned>(w1_cur.x), static_cast<unsigned>(xv.x), 0);
            d1 = yskn_hip::dp4a_ss(static_cast<unsigned>(w1_cur.y), static_cast<unsigned>(xv.y), d1);
            d1 = yskn_hip::dp4a_ss(static_cast<unsigned>(w1_cur.z), static_cast<unsigned>(xv.z), d1);
            d1 = yskn_hip::dp4a_ss(static_cast<unsigned>(w1_cur.w), static_cast<unsigned>(xv.w), d1);
            d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
            d1 += __shfl_xor_sync(0xffffffffu, d1, 1);
            if ((lane & 1) == 0) {
              const float xs = lb_ldca_f32(xsc + size_t(t) * blks + b);
              acc0[t] = fmaf(static_cast<float>(d0), __fmul_rn(ws0, xs), acc0[t]);
              acc1[t] = fmaf(static_cast<float>(d1), __fmul_rn(ws1, xs), acc1[t]);
            }
          }
        }
      }
      if (un < U_SEG) { w0_cur = w0_nxt; w1_cur = w1_nxt; s0_cur = s0_nxt; s1_cur = s1_nxt; }
    }

    #pragma unroll
    for (int t = 0; t < 16; ++t) {
      if (t < T) {
        float v0 = acc0[t];
        float v1 = acc1[t];
        v0 += __shfl_xor_sync(0xffffffffu, v0, 16);
        v1 += __shfl_xor_sync(0xffffffffu, v1, 16);
        v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
        v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
        v0 += __shfl_xor_sync(0xffffffffu, v0, 4);
        v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
        v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
        v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
        if (lane == 0) {
          if constexpr (IsSk2) {
            const size_t base = (size_t(ks) * T + t) * N + r;
            Y[base]     = v0;
            Y[base + 1] = v1;
          } else {
            const size_t base = size_t(t) * N + r;
            Y[base]     = add ? (Y[base] + v0) : v0;
            Y[base + 1] = add ? (Y[base + 1] + v1) : v1;
          }
        }
      }
    }
  }
}
#endif

// 1020-CTA 128-Bit Burst + 2-Stage Prefetch + Bank-Conflict-Free SMEM-Staged Persistent M=2..8 Q8_32 LM Head!
//   - Stages s_qx[8][516] (+4 padding = 0 SMEM bank conflicts!) and s_xsc[8][64] once per CTA!
//   - 128-bit q4_ldl2pf_u4 (4x fewer LSU ops than LDG.32!) + 2-stage register prefetch across 64 Q8 blocks!
template <bool UsePDL>
#if defined(YSKN_HIP_RDNA4)
__global__ void __launch_bounds__(256, 3) k_lm_head_tc_m8_q8_1020_pdl(
    const uint32_t* __restrict__ W_u32, const __half* __restrict__ Ws,
    const uint32_t* qx_u32, const float* xsc,
    float* __restrict__ logits_8, float* __restrict__ cta_val, int32_t* __restrict__ cta_idx,
    int V, int T) {
  __shared__ __align__(16) int4 s_qx[8][128];
  __shared__ float s_xsc[8][64];
  __shared__ float s_bv[8][8];
  __shared__ int32_t s_bi[8][8];

  const int bid    = static_cast<int>(blockIdx.x);
  const int gdim   = static_cast<int>(gridDim.x);
  const int tid    = threadIdx.x;
  const int warp   = tid >> 5;
  const int lane   = tid & 31;
  const int b_lane = lane >> 1;  // 0..15

  const int4* W_i4 = reinterpret_cast<const int4*>(W_u32);
  const int4* X_i4 = reinterpret_cast<const int4*>(qx_u32);

  // Stage qx[T][128] & xsc[T][64] into LDS once per CTA (18 KiB -> 3 CTAs/WGP, 0 bank conflicts!)
  const int n_u4 = T * 128;
  for (int i = tid; i < n_u4; i += 256) {
    s_qx[i >> 7][i & 127] = q4_ldca_i4(X_i4 + i);
  }
  const int n_sc = T * 64;
  for (int i = tid; i < n_sc; i += 256) {
    s_xsc[i >> 6][i & 63] = lb_ldca_f32(xsc + i);
  }
  if (lane < 8) {
    s_bv[warp][lane] = -1e30f;
    s_bi[warp][lane] = 0x7fffffff;
  }
  __syncthreads();

  auto upd = [](float v, int32_t idx, float& bv_r, int32_t& bi_r) {
    if (v > bv_r || (v == bv_r && idx < bi_r)) { bv_r = v; bi_r = idx; }
  };

  const int n_grp  = V >> 4;
  const int base_g = n_grp / gdim;
  const int rem_g  = n_grp % gdim;
  const int g0     = bid * base_g + min(bid, rem_g);
  const int g1     = g0 + base_g + (bid < rem_g ? 1 : 0);

  for (int g = g0; g < g1; ++g) {
    const int r = g * 16 + warp * 2;
    const int4*   wp0 = W_i4 + size_t(r)     * 128;
    const int4*   wp1 = W_i4 + size_t(r + 1) * 128;
    const __half* sp0 = Ws   + size_t(r)     * 64;
    const __half* sp1 = Ws   + size_t(r + 1) * 64;

    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    int4   w0_cur = q4_nt_i4_hip(wp0 + lane);
    int4   w1_cur = q4_nt_i4_hip(wp1 + lane);
    __half s0_cur = ((lane & 1) == 0) ? __ldg(sp0 + b_lane) : __float2half(0.0f);
    __half s1_cur = ((lane & 1) == 0) ? __ldg(sp1 + b_lane) : __float2half(0.0f);

    #pragma unroll 1
    for (int u_base = 0; u_base < 128; u_base += 32) {
      const int un = u_base + 32;
      int4 w0_nxt, w1_nxt;
      __half s0_nxt, s1_nxt;
      if (un < 128) {
        w0_nxt = q4_nt_i4_hip(wp0 + un + lane);
        w1_nxt = q4_nt_i4_hip(wp1 + un + lane);
        if ((lane & 1) == 0) {
          s0_nxt = __ldg(sp0 + ((un + lane) >> 1));
          s1_nxt = __ldg(sp1 + ((un + lane) >> 1));
        }
      }
      const int u = u_base + lane;
      const int b = (u_base >> 1) + b_lane;
      const float ws0 = ((lane & 1) == 0) ? __half2float(s0_cur) : 0.0f;
      const float ws1 = ((lane & 1) == 0) ? __half2float(s1_cur) : 0.0f;
      if (T == 8) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
          const int4 xv = s_qx[t][u];
          int d0 = yskn_hip::dp4a_ss(static_cast<unsigned>(w0_cur.x), static_cast<unsigned>(xv.x), 0);
          d0 = yskn_hip::dp4a_ss(static_cast<unsigned>(w0_cur.y), static_cast<unsigned>(xv.y), d0);
          d0 = yskn_hip::dp4a_ss(static_cast<unsigned>(w0_cur.z), static_cast<unsigned>(xv.z), d0);
          d0 = yskn_hip::dp4a_ss(static_cast<unsigned>(w0_cur.w), static_cast<unsigned>(xv.w), d0);
          int d1 = yskn_hip::dp4a_ss(static_cast<unsigned>(w1_cur.x), static_cast<unsigned>(xv.x), 0);
          d1 = yskn_hip::dp4a_ss(static_cast<unsigned>(w1_cur.y), static_cast<unsigned>(xv.y), d1);
          d1 = yskn_hip::dp4a_ss(static_cast<unsigned>(w1_cur.z), static_cast<unsigned>(xv.z), d1);
          d1 = yskn_hip::dp4a_ss(static_cast<unsigned>(w1_cur.w), static_cast<unsigned>(xv.w), d1);
          d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
          d1 += __shfl_xor_sync(0xffffffffu, d1, 1);
          if ((lane & 1) == 0) {
            const float xs = s_xsc[t][b];
            acc0[t] = fmaf(static_cast<float>(d0), __fmul_rn(ws0, xs), acc0[t]);
            acc1[t] = fmaf(static_cast<float>(d1), __fmul_rn(ws1, xs), acc1[t]);
          }
        }
      } else {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
          if (t < T) {
            const int4 xv = s_qx[t][u];
            int d0 = yskn_hip::dp4a_ss(static_cast<unsigned>(w0_cur.x), static_cast<unsigned>(xv.x), 0);
            d0 = yskn_hip::dp4a_ss(static_cast<unsigned>(w0_cur.y), static_cast<unsigned>(xv.y), d0);
            d0 = yskn_hip::dp4a_ss(static_cast<unsigned>(w0_cur.z), static_cast<unsigned>(xv.z), d0);
            d0 = yskn_hip::dp4a_ss(static_cast<unsigned>(w0_cur.w), static_cast<unsigned>(xv.w), d0);
            int d1 = yskn_hip::dp4a_ss(static_cast<unsigned>(w1_cur.x), static_cast<unsigned>(xv.x), 0);
            d1 = yskn_hip::dp4a_ss(static_cast<unsigned>(w1_cur.y), static_cast<unsigned>(xv.y), d1);
            d1 = yskn_hip::dp4a_ss(static_cast<unsigned>(w1_cur.z), static_cast<unsigned>(xv.z), d1);
            d1 = yskn_hip::dp4a_ss(static_cast<unsigned>(w1_cur.w), static_cast<unsigned>(xv.w), d1);
            d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
            d1 += __shfl_xor_sync(0xffffffffu, d1, 1);
            if ((lane & 1) == 0) {
              const float xs = s_xsc[t][b];
              acc0[t] = fmaf(static_cast<float>(d0), __fmul_rn(ws0, xs), acc0[t]);
              acc1[t] = fmaf(static_cast<float>(d1), __fmul_rn(ws1, xs), acc1[t]);
            }
          }
        }
      }
      if (un < 128) { w0_cur = w0_nxt; w1_cur = w1_nxt; s0_cur = s0_nxt; s1_cur = s1_nxt; }
    }

    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < T) {
        float v0 = acc0[t];
        float v1 = acc1[t];
        v0 += __shfl_xor_sync(0xffffffffu, v0, 16);
        v1 += __shfl_xor_sync(0xffffffffu, v1, 16);
        v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
        v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
        v0 += __shfl_xor_sync(0xffffffffu, v0, 4);
        v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
        v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
        v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
        if (lane == 0) {
          if (logits_8) {
            logits_8[size_t(t) * V + r]     = v0;
            logits_8[size_t(t) * V + r + 1] = v1;
          }
          upd(v0, r,     s_bv[warp][t], s_bi[warp][t]);
          upd(v1, r + 1, s_bv[warp][t], s_bi[warp][t]);
        }
      }
    }
  }

  if (bid == gdim - 1) {
    for (int rt = (n_grp << 4) + warp; rt < V; rt += 8) {
      float acc[8];
      q4_q8_row_dp4a_m8_range_hip(W_i4, Ws, X_i4, xsc, rt, 2048, T, 0, 64, acc);
      if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
          if (t < T) {
            if (logits_8) logits_8[size_t(t) * V + rt] = acc[t];
            upd(acc[t], rt, s_bv[warp][t], s_bi[warp][t]);
          }
        }
      }
    }
  }

  __syncthreads();
  if (tid < T) {
    float fv = s_bv[0][tid];
    int32_t fi = s_bi[0][tid];
    #pragma unroll
    for (int w = 1; w < 8; ++w) upd(s_bv[w][tid], s_bi[w][tid], fv, fi);
    cta_val[size_t(tid) * gdim + bid] = fv;
    cta_idx[size_t(tid) * gdim + bid] = fi;
  }
}
#else
__global__ void __launch_bounds__(128, 4) k_lm_head_tc_m8_q8_1020_pdl(
    const uint32_t* __restrict__ W_u32, const __half* __restrict__ Ws,
    const uint32_t* qx_u32, const float* xsc,
    float* __restrict__ logits_8, float* __restrict__ cta_val, int32_t* __restrict__ cta_idx,
    int V, int T) {
#if !Q4_HAS_SM80
  // V100/AMD SMEM-staged delayed-reduction dp4a/sudot4 LM Head (LDS = 18.25 KiB, 0 MMA shuffles!)
  __shared__ __align__(16) int4  s_qx[8][128];  // 16 KiB
  __shared__ __align__(16) float s_xsc[8][64];  //  2 KiB
  __shared__ float   s_bv[4][8];
  __shared__ int32_t s_bi[4][8];

  const int bid  = static_cast<int>(blockIdx.x);
  const int gdim = static_cast<int>(gridDim.x);
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int4*   qx4  = reinterpret_cast<const int4*>(qx_u32);
  const float4* xsc4 = reinterpret_cast<const float4*>(xsc);
  for (int t = 0; t < T; ++t) {
    s_qx[t][tid] = lb_ldca_i4(qx4 + size_t(t) * 128 + tid);
  }
  const int n_f4 = T * 16;
  for (int i = tid; i < n_f4; i += 128) {
    reinterpret_cast<float4*>(s_xsc[i >> 4])[i & 15] = lb_ldca_f4(xsc4 + i);
  }
  __syncthreads();

  const int base_r  = V / gdim;
  const int rem_r   = V % gdim;
  const int r_start = bid * base_r + min(bid, rem_r);
  const int r_end   = r_start + base_r + (bid < rem_r ? 1 : 0);
  const int4* W_i4  = reinterpret_cast<const int4*>(W_u32);

  float   bv[8];
  int32_t bi[8];
  #pragma unroll
  for (int t = 0; t < 8; ++t) { bv[t] = -1e30f; bi[t] = 0x7fffffff; }
  auto upd = [](float v, int32_t idx, float& bvv, int32_t& bii) {
    if (v > bvv || (v == bvv && idx < bii)) { bvv = v; bii = idx; }
  };

  for (int r = r_start + warp; r < r_end; r += 4) {
    const int4*   wp = W_i4 + size_t(r) * 128;
    const __half* sp = Ws   + size_t(r) * 64;
    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int b = lane + p * 32;
      const int4 w0 = lb_ldl2pf_i4(wp + 2 * b + 0);
      const int4 w1 = lb_ldl2pf_i4(wp + 2 * b + 1);
      const float ws = __half2float(__ldg(sp + b));
      #pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (t < T) {
          acc[t] = fmaf(float(q4_dp4a_32(w0, w1, s_qx[t][2 * b + 0], s_qx[t][2 * b + 1])), ws * s_xsc[t][b], acc[t]);
        }
      }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < T) {
        const float val = lb_warp_sum(acc[t]);
        if (lane == 0) {
          if (logits_8) logits_8[size_t(t) * V + r] = val;
          upd(val, r, bv[t], bi[t]);
        }
      }
    }
  }
  if (lane == 0) {
    #pragma unroll
    for (int t = 0; t < 8; ++t) { s_bv[warp][t] = bv[t]; s_bi[warp][t] = bi[t]; }
  }
  __syncthreads();
  if (tid < T) {
    float fv = s_bv[0][tid];
    int32_t fi = s_bi[0][tid];
    #pragma unroll
    for (int w = 1; w < 4; ++w) upd(s_bv[w][tid], s_bi[w][tid], fv, fi);
    cta_val[size_t(tid) * gdim + bid] = fv;
    cta_idx[size_t(tid) * gdim + bid] = fi;
  }
#else
  __shared__ __align__(16) uint32_t s_qx[8][516];  // +4 word pad -> (gi*4 + tig) % 32 = 0 bank conflicts!
  __shared__ float s_xsc[8][64];
  __shared__ float s_bv[4][8];
  __shared__ int32_t s_bi[4][8];

  const int bid  = static_cast<int>(blockIdx.x);
  const int gdim = static_cast<int>(gridDim.x);
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gi   = lane >> 2;
  const int tig  = lane & 3;
  const int c0   = 2 * tig;
  const int c1   = c0 + 1;

  const int ntiles  = (V + 15) >> 4;
  const int base_t  = ntiles / gdim;
  const int rem_t   = ntiles % gdim;
  const int t_start = bid * base_t + min(bid, rem_t);
  const int t_end   = t_start + base_t + (bid < rem_t ? 1 : 0);

  const uint4* W_u4 = reinterpret_cast<const uint4*>(W_u32);
  const int first_tile = t_start + warp;
  uint4 pf_w0 = make_uint4(0, 0, 0, 0), pf_w1 = make_uint4(0, 0, 0, 0);
  if (first_tile < t_end) {
    const int fr0 = first_tile * 16 + gi;
    const int fr1 = fr0 + 8;
    if (fr0 < V) pf_w0 = lb_ldl2pf_u4(W_u4 + size_t(fr0) * 128 + tig);
    if (fr1 < V) pf_w1 = lb_ldl2pf_u4(W_u4 + size_t(fr1) * 128 + tig);
  }
  if constexpr (UsePDL) lb_pdl_wait();

  // Stage qx[T][512] & xsc[T][64] into SMEM once per CTA (100% vectorized uint4!)
  const uint4* qx4 = reinterpret_cast<const uint4*>(qx_u32);
  const int n_u4 = T * 128;
  for (int i = tid; i < n_u4; i += 128) {
    reinterpret_cast<uint4*>(s_qx[i >> 7])[i & 127] = lb_ldca_u4(qx4 + i);
  }
  const int n_sc = T * 64;
  for (int i = tid; i < n_sc; i += 128) {
    s_xsc[i >> 6][i & 63] = lb_ldca_f32(xsc + i);
  }
  __syncthreads();

  float bv0 = -1e30f, bv1 = -1e30f;
  int32_t bi0 = 0x7fffffff, bi1 = 0x7fffffff;
  auto upd = [](float v, int32_t idx, float& bv, int32_t& bi) {
    if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
  };

  const uint32_t* xrow = (gi < T) ? s_qx[gi] : nullptr;
  for (int tile = first_tile; tile < t_end; tile += 4) {
    const int r_base = tile * 16;
    const int r0 = r_base + gi;
    const int r1 = r0 + 8;
    const bool ok0 = (r0 < V);
    const bool ok1 = (r1 < V);
    const uint4* wp0 = ok0 ? (W_u4 + size_t(r0) * 128) : nullptr;
    const uint4* wp1 = ok1 ? (W_u4 + size_t(r1) * 128) : nullptr;
    const __half* sp0 = ok0 ? (Ws + size_t(r0) * 64) : nullptr;
    const __half* sp1 = ok1 ? (Ws + size_t(r1) * 64) : nullptr;

    uint4 w0_l = (tile == first_tile) ? pf_w0 : (ok0 ? lb_ldl2pf_u4(wp0 + tig) : make_uint4(0, 0, 0, 0));
    uint4 w1_l = (tile == first_tile) ? pf_w1 : (ok1 ? lb_ldl2pf_u4(wp1 + tig) : make_uint4(0, 0, 0, 0));

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#if Q4_HAS_SM80
    #pragma unroll 4
#else
    #pragma unroll 1
#endif
    for (int bk = 0; bk < 64; bk += 2) {
      uint4 nw0 = make_uint4(0, 0, 0, 0), nw1 = make_uint4(0, 0, 0, 0);
      if (bk + 2 < 64) {
        if (ok0) nw0 = lb_ldl2pf_u4(wp0 + (bk + 2) * 2 + tig);
        if (ok1) nw1 = lb_ldl2pf_u4(wp1 + (bk + 2) * 2 + tig);
      }
      const uint4 tw0 = lb_transpose4x4_u4(w0_l, tig);
      const uint4 tw1 = lb_transpose4x4_u4(w1_l, tig);
      #pragma unroll
      for (int s = 0; s < 2; ++s) {
        const uint32_t v0_lo = (s == 0) ? tw0.x : tw0.z;
        const uint32_t v0_hi = (s == 0) ? tw0.y : tw0.w;
        const uint32_t v1_lo = (s == 0) ? tw1.x : tw1.z;
        const uint32_t v1_hi = (s == 0) ? tw1.y : tw1.w;
        const int b = bk + s;
        const int off = b * 8;
        const uint32_t b0 = xrow ? xrow[off + tig]     : 0u;
        const uint32_t b1 = xrow ? xrow[off + 4 + tig] : 0u;
        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        q4_mma_m16n8k32_s8(d0, d1, d2, d3, v0_lo, v1_lo, v0_hi, v1_hi, b0, b1);
        const float ws0 = ok0 ? __half2float(__ldg(sp0 + b)) : 0.0f;
        const float ws1 = ok1 ? __half2float(__ldg(sp1 + b)) : 0.0f;
        const float xs0 = (c0 < T) ? s_xsc[c0][b] : 0.0f;
        const float xs1 = (c1 < T) ? s_xsc[c1][b] : 0.0f;
        acc0 = fmaf(float(d0), ws0 * xs0, acc0);
        acc1 = fmaf(float(d1), ws0 * xs1, acc1);
        acc2 = fmaf(float(d2), ws1 * xs0, acc2);
        acc3 = fmaf(float(d3), ws1 * xs1, acc3);
      }
      w0_l = nw0; w1_l = nw1;
    }

    if (ok0) {
      if (c0 < T) { if (logits_8) logits_8[size_t(c0) * V + r0] = acc0; upd(acc0, r0, bv0, bi0); }
      if (c1 < T) { if (logits_8) logits_8[size_t(c1) * V + r0] = acc1; upd(acc1, r0, bv1, bi1); }
    }
    if (ok1) {
      if (c0 < T) { if (logits_8) logits_8[size_t(c0) * V + r1] = acc2; upd(acc2, r1, bv0, bi0); }
      if (c1 < T) { if (logits_8) logits_8[size_t(c1) * V + r1] = acc3; upd(acc3, r1, bv1, bi1); }
    }
  }

  #pragma unroll
  for (int m = 4; m <= 16; m <<= 1) {
    const float ov0 = __shfl_xor_sync(0xffffffffu, bv0, m);
    const int32_t oi0 = __shfl_xor_sync(0xffffffffu, bi0, m);
    upd(ov0, oi0, bv0, bi0);
    const float ov1 = __shfl_xor_sync(0xffffffffu, bv1, m);
    const int32_t oi1 = __shfl_xor_sync(0xffffffffu, bi1, m);
    upd(ov1, oi1, bv1, bi1);
  }
  if (gi == 0) {
    s_bv[warp][c0] = bv0; s_bi[warp][c0] = bi0;
    s_bv[warp][c1] = bv1; s_bi[warp][c1] = bi1;
  }
  __syncthreads();
  if (tid < T) {
    float fv = s_bv[0][tid];
    int32_t fi = s_bi[0][tid];
    #pragma unroll
    for (int w = 1; w < 4; ++w) upd(s_bv[w][tid], s_bi[w][tid], fv, fi);
    cta_val[size_t(tid) * gdim + bid] = fv;
    cta_idx[size_t(tid) * gdim + bid] = fi;
  }
  if constexpr (UsePDL) lb_pdl_trigger();
#endif
}
#endif

// 1020-CTA Persistent Fused M=2..8 Tensor Core LM Head + Per-Token Argmax (FMT: 0=NVFP4, 1=Q8_32)
template <int FMT>
__global__ void __launch_bounds__(128, 6) k_lm_head_tc_m8_1020(
    const void* __restrict__ W_v, const void* __restrict__ Ws_v, const float* __restrict__ Wout,
    const uint32_t* x_u32, const float* xsc_opt,
    float* __restrict__ logits_8, float* __restrict__ cta_val, int32_t* __restrict__ cta_idx,
    int V, int K, int T) {
  __shared__ float s_bv[4][8];
  __shared__ int32_t s_bi[4][8];

  const int bid = blockIdx.x;
  const int gdim = gridDim.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
#if !Q4_HAS_SM80
  if constexpr (FMT == 1) {
    // V100/AMD general-K delayed-reduction dp4a/sudot4 LM Head (0 MMA shuffles!)
    const int base_r  = V / gdim;
    const int rem_r   = V % gdim;
    const int r_start = bid * base_r + min(bid, rem_r);
    const int r_end   = r_start + base_r + (bid < rem_r ? 1 : 0);
    const int blks    = K >> 5;
    const int row_i4  = blks * 2;
    const int4*   W_i4 = reinterpret_cast<const int4*>(W_v);
    const __half* Ws   = static_cast<const __half*>(Ws_v);
    const int4*   X_i4 = reinterpret_cast<const int4*>(x_u32);

    float   bv[8];
    int32_t bi[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) { bv[t] = -1e30f; bi[t] = 0x7fffffff; }
    auto upd = [](float v, int32_t idx, float& bvv, int32_t& bii) {
      if (v > bvv || (v == bvv && idx < bii)) { bvv = v; bii = idx; }
    };
    for (int r = r_start + warp; r < r_end; r += 4) {
      const int4*   wp = W_i4 + size_t(r) * row_i4;
      const __half* sp = Ws   + size_t(r) * blks;
      float acc[8];
      #pragma unroll
      for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
      #pragma unroll 1
      for (int b = lane; b < blks; b += 32) {
        const int4 w0 = lb_ldl2pf_i4(wp + 2 * b + 0);
        const int4 w1 = lb_ldl2pf_i4(wp + 2 * b + 1);
        const float ws = __half2float(__ldg(sp + b));
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
          if (t < T) {
            const int4 x0 = lb_ldca_i4(X_i4 + size_t(t) * row_i4 + 2 * b + 0);
            const int4 x1 = lb_ldca_i4(X_i4 + size_t(t) * row_i4 + 2 * b + 1);
            const float xs = lb_ldca_f32(xsc_opt + size_t(t) * blks + b);
            acc[t] = fmaf(float(q4_dp4a_32(w0, w1, x0, x1)), ws * xs, acc[t]);
          }
        }
      }
      #pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (t < T) {
          const float val = lb_warp_sum(acc[t]);
          if (lane == 0) {
            if (logits_8) logits_8[size_t(t) * V + r] = val;
            upd(val, r, bv[t], bi[t]);
          }
        }
      }
    }
    if (lane == 0) {
      #pragma unroll
      for (int t = 0; t < 8; ++t) { s_bv[warp][t] = bv[t]; s_bi[warp][t] = bi[t]; }
    }
    __syncthreads();
    if (tid < T) {
      float fv = s_bv[0][tid];
      int32_t fi = s_bi[0][tid];
      #pragma unroll
      for (int w = 1; w < 4; ++w) upd(s_bv[w][tid], s_bi[w][tid], fv, fi);
      cta_val[size_t(tid) * gdim + bid] = fv;
      cta_idx[size_t(tid) * gdim + bid] = fi;
    }
    return;
  }
#endif
  const int gi = lane >> 2;
  const int tig = lane & 3;
  const int c0 = 2 * tig;
  const int c1 = c0 + 1;

  const int ntiles = (V + 15) >> 4;
  const int base_t = ntiles / gdim;
  const int rem_t = ntiles % gdim;
  const int t_start = bid * base_t + min(bid, rem_t);
  const int t_end = t_start + base_t + (bid < rem_t ? 1 : 0);

  [[maybe_unused]] const float outer = (FMT == 0 && Wout) ? __ldg(Wout) : 1.0f;
  float bv0 = -1e30f, bv1 = -1e30f;
  int32_t bi0 = 0x7fffffff, bi1 = 0x7fffffff;

  auto upd = [](float v, int32_t idx, float& bv, int32_t& bi) {
    if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
  };

  for (int tile = t_start + warp; tile < t_end; tile += 4) {
    const int r_base = tile * 16;
    float a0, a1, a2, a3;
    if constexpr (FMT == 0) {
      q4_nvfp4_tc_tile16_m8(static_cast<const uint4*>(W_v), static_cast<const uint16_t*>(Ws_v),
                            outer, x_u32, r_base, V, K, T, a0, a1, a2, a3);
    } else {
      q4_q8_tc_tile16_m8(static_cast<const uint32_t*>(W_v), static_cast<const __half*>(Ws_v),
                         x_u32, xsc_opt, r_base, V, K, T, a0, a1, a2, a3);
    }
    const int r0 = r_base + gi;
    const int r1 = r0 + 8;
    if (r0 < V) {
      if (c0 < T) {
        if (logits_8) logits_8[size_t(c0) * V + r0] = a0;
        upd(a0, r0, bv0, bi0);
      }
      if (c1 < T) {
        if (logits_8) logits_8[size_t(c1) * V + r0] = a1;
        upd(a1, r0, bv1, bi1);
      }
    }
    if (r1 < V) {
      if (c0 < T) {
        if (logits_8) logits_8[size_t(c0) * V + r1] = a2;
        upd(a2, r1, bv0, bi0);
      }
      if (c1 < T) {
        if (logits_8) logits_8[size_t(c1) * V + r1] = a3;
        upd(a3, r1, bv1, bi1);
      }
    }
  }

  // Reduce across gi = 0..7 in-warp (keeping tig constant: XOR masks 4, 8, 16!)
  #pragma unroll
  for (int m = 4; m <= 16; m <<= 1) {
    const float ov0 = __shfl_xor_sync(0xffffffffu, bv0, m);
    const int32_t oi0 = __shfl_xor_sync(0xffffffffu, bi0, m);
    upd(ov0, oi0, bv0, bi0);
    const float ov1 = __shfl_xor_sync(0xffffffffu, bv1, m);
    const int32_t oi1 = __shfl_xor_sync(0xffffffffu, bi1, m);
    upd(ov1, oi1, bv1, bi1);
  }
  if (gi == 0) {
    s_bv[warp][c0] = bv0; s_bi[warp][c0] = bi0;
    s_bv[warp][c1] = bv1; s_bi[warp][c1] = bi1;
  }
  __syncthreads();
  if (tid < T) {
    float fv = s_bv[0][tid];
    int32_t fi = s_bi[0][tid];
    #pragma unroll
    for (int w = 1; w < 4; ++w) upd(s_bv[w][tid], s_bi[w][tid], fv, fi);
    cta_val[size_t(tid) * gdim + bid] = fv;
    cta_idx[size_t(tid) * gdim + bid] = fi;
  }
}

template <bool UsePDL = false>
__global__ void __launch_bounds__(256) k_argmax_stage2_1020(
    const float* bv_in, const int32_t* bi_in, int n, int32_t* __restrict__ out_tok) {
  __shared__ float sv[8];
  __shared__ int32_t si[8];
  const int tid = threadIdx.x;
  const int t = blockIdx.y;
  const float* bvr = bv_in + size_t(t) * n;
  const int32_t* bir = bi_in + size_t(t) * n;
  if constexpr (UsePDL) lb_pdl_wait();
  float bv = -1e30f;
  int32_t bi = 0x7fffffff;
  for (int i = tid; i < n; i += 256) {
    const float v = lb_ldca_f32(bvr + i);
    const int32_t idx = lb_ldca_i32(bir + i);
    if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
  __syncthreads();
  if (tid == 0) {
    float fv = sv[0];
    int32_t fi = si[0];
    #pragma unroll
    for (int k = 1; k < 8; ++k) {
      if (sv[k] > fv || (sv[k] == fv && si[k] < fi)) { fv = sv[k]; fi = si[k]; }
    }
    out_tok[t] = (fi == 0x7fffffff) ? 0 : fi;
  }
}

// ============================================================================
// Round 4 Prefill Rockets:
//   1) Fast Prefill Q8_32 Quantizer + Native INT8 Tensor Core GEMM (m16n8k32)
//   2) Fused Split-K=8 HC_down+inj + Fused HC_up+sigmoid*Hn+mean (NVFP4 & Q8_32)
// ============================================================================

__global__ void __launch_bounds__(128, 8) k_quant_q8_prefill(
    const float* __restrict__ x, int32_t* __restrict__ qx, float* __restrict__ xsc, int K) {
  const int blks = K >> 5;
  const int b    = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int t    = static_cast<int>(blockIdx.y);
  if (b >= blks) return;

  const float v   = lb_ldca_f32(x + size_t(t) * K + b * 32 + lane);
  const float am  = lb_warp_max(fabsf(v));
  const float sc  = am * (1.0f / 127.0f);
  const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  const int qi    = max(-127, min(127, __float2int_rn(v * inv)));
  const uint32_t q0 = uint32_t(qi) & 0xFFu;
  const uint32_t q1 = __shfl_down_sync(0xffffffffu, q0, 1);
  const uint32_t q2 = __shfl_down_sync(0xffffffffu, q0, 2);
  const uint32_t q3 = __shfl_down_sync(0xffffffffu, q0, 3);
  if ((lane & 3) == 0) {
    qx[(size_t(t) * blks + b) * 8 + (lane >> 2)] =
        static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
  }
  if (lane == 0) xsc[size_t(t) * blks + b] = sc;
}

#if defined(YSKN_HIP_RDNA4)
__device__ __forceinline__ float q8_scale_to_f32(__half h) { return __half2float(h); }
__device__ __forceinline__ float q8_scale_to_f32(float f)  { return f; }

__device__ __forceinline__ uint32_t i8x4_to_fp8x4_hip(uint32_t pk, float m) {
  const uint32_t u = pk ^ 0x80808080u;
  const float neg128m = -128.0f * m;
  const float f0 = fmaf(static_cast<float>(u & 0xFFu), m, neg128m);
  const float f1 = fmaf(static_cast<float>((u >> 8) & 0xFFu), m, neg128m);
  const float f2 = fmaf(static_cast<float>((u >> 16) & 0xFFu), m, neg128m);
  const float f3 = fmaf(static_cast<float>(u >> 24), m, neg128m);
  return yskn_hip::cvt_pk4_fp8_f32(f0, f1, f2, f3);
}

// Convert Q8_32 [R, K] -> Pre-Permuted Per-Row OCP FP8 E4M3FN [R, K] + float fp8_sc[R]
// Per 32-element block b, stores 2 uint4s in WMMA-ready layout:
//   u4[2*b + 0] = (k 0..7, k 16..23) [h=0 for kk=0,1]
//   u4[2*b + 1] = (k 8..15, k 24..31) [h=1 for kk=0,1]
// 100% 128B coalesced read + write, 2 shuffles/block, zero NaN risk (max_abs / 432.0f)
template <typename ScaleT>
__global__ void __launch_bounds__(128, 8) k_q8_to_fp8_preperm_hip(
    const uint32_t* __restrict__ Q8_u32, const ScaleT* __restrict__ Sc,
    uint8_t* __restrict__ fp8_out, float* __restrict__ fp8_sc, int K) {
  const int row  = static_cast<int>(blockIdx.x);
  const int tid  = threadIdx.x;  // 0..127
  const int blks = K >> 5;

  float lm = 0.0f;
  for (int b = tid; b < blks; b += 128) {
    const float sc = q8_scale_to_f32(Sc[size_t(row) * blks + b]);
    lm = fmaxf(lm, fabsf(sc));
  }
  lm = lb_warp_max(lm);
  __shared__ float s_rmax[4];
  if ((tid & 31) == 0) s_rmax[tid >> 5] = lm;
  __syncthreads();
  if (tid == 0) {
    const float m = fmaxf(fmaxf(s_rmax[0], s_rmax[1]), fmaxf(s_rmax[2], s_rmax[3]));
    const float row_sc = m * (127.0f / 432.0f);
    const bool ok = (row_sc > 1e-30f);
    s_rmax[0]   = ok ? (1.0f / row_sc) : 0.0f;
    fp8_sc[row] = ok ? row_sc : 0.0f;
  }
  __syncthreads();
  const float inv_row_sc = s_rmax[0];

  const int hf = tid & 1;
  const int u4_stride = blks * 2;
  const uint4* src_u4 = reinterpret_cast<const uint4*>(Q8_u32) + size_t(row) * u4_stride;
  uint4*       dst_u4 = reinterpret_cast<uint4*>(fp8_out)      + size_t(row) * u4_stride;
  for (int b0 = 0; b0 < blks; b0 += 64) {
    const int b = b0 + (tid >> 1);
    if (b < blks) {
      const float sc_b = q8_scale_to_f32(Sc[size_t(row) * blks + b]);
      const float m = sc_b * inv_row_sc;
      const uint4 qv = src_u4[b * 2 + hf];
      const uint32_t f0 = i8x4_to_fp8x4_hip(qv.x, m);
      const uint32_t f1 = i8x4_to_fp8x4_hip(qv.y, m);
      const uint32_t f2 = i8x4_to_fp8x4_hip(qv.z, m);
      const uint32_t f3 = i8x4_to_fp8x4_hip(qv.w, m);
      const uint32_t o0 = __shfl_xor_sync(0xffffffffu, hf ? f0 : f2, 1);
      const uint32_t o1 = __shfl_xor_sync(0xffffffffu, hf ? f1 : f3, 1);
      dst_u4[b * 2 + hf] = hf ? make_uint4(o0, o1, f2, f3) : make_uint4(f0, f1, o0, o1);
    }
  }
}

// Single-Pass Register-Resident FP32 -> Pre-Permuted Per-Row OCP FP8 E4M3FN [T, K_FIXED] (ZERO second read of X):
//   - K_FIXED=2048 (2 float4/thr = 8 regs) or K_FIXED=4096 (4 float4/thr = 16 regs), 256 thr/CTA, 100% 128B coalesced
template <int K_FIXED>
__global__ void __launch_bounds__(256, 4) k_f32_to_fp8_preperm_fixed_hip(
    const float* __restrict__ X, uint8_t* __restrict__ fp8_out, float* __restrict__ fp8_sc) {
  constexpr int K4    = K_FIXED >> 2;
  constexpr int ITERS = K4 >> 8;  // 2 for 2048, 4 for 4096
  __shared__ float s_am[8];
  const int row  = static_cast<int>(blockIdx.x);
  const int tid  = threadIdx.x;  // 0..255
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float4* src = reinterpret_cast<const float4*>(X + size_t(row) * K_FIXED);
  float4 v[ITERS];
  float lm = 0.0f;
  #pragma unroll
  for (int it = 0; it < ITERS; ++it) {
    v[it] = lb_ldca_f4(src + it * 256 + tid);
    lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v[it].x), fabsf(v[it].y)), fmaxf(fabsf(v[it].z), fabsf(v[it].w))));
  }
  lm = lb_warp_max(lm);
  if (lane == 0) s_am[warp] = lm;
  __syncthreads();

  float am = s_am[0];
  #pragma unroll
  for (int w = 1; w < 8; ++w) am = fmaxf(am, s_am[w]);
  const float sc  = am * (1.0f / 432.0f);
  const float inv = (sc > 1e-30f) ? (1.0f / sc) : 0.0f;
  if (tid == 0) fp8_sc[row] = (sc > 1e-30f) ? sc : 0.0f;

  uint32_t* dst = reinterpret_cast<uint32_t*>(fp8_out) + size_t(row) * K4;
  #pragma unroll
  for (int it = 0; it < ITERS; ++it) {
    const int u     = it * 256 + tid;
    const int dst_u = (u & ~6) | ((u & 2) << 1) | ((u & 4) >> 1);
    dst[dst_u] = yskn_hip::cvt_pk4_fp8_f32(v[it].x * inv, v[it].y * inv, v[it].z * inv, v[it].w * inv);
  }
}

__global__ void __launch_bounds__(256, 4) k_f32_to_fp8_preperm_gen_hip(
    const float* __restrict__ X, uint8_t* __restrict__ fp8_out, float* __restrict__ fp8_sc, int K) {
  __shared__ float s_am[8];
  const int row  = static_cast<int>(blockIdx.x);
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int k4   = K >> 2;
  const float4* src = reinterpret_cast<const float4*>(X + size_t(row) * K);

  float lm = 0.0f;
  for (int u = tid; u < k4; u += 256) {
    const float4 fv = lb_ldca_f4(src + u);
    lm = fmaxf(lm, fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w))));
  }
  lm = lb_warp_max(lm);
  if (lane == 0) s_am[warp] = lm;
  __syncthreads();
  float am = s_am[0];
  #pragma unroll
  for (int w = 1; w < 8; ++w) am = fmaxf(am, s_am[w]);
  const float sc  = am * (1.0f / 432.0f);
  const float inv = (sc > 1e-30f) ? (1.0f / sc) : 0.0f;
  if (tid == 0) fp8_sc[row] = (sc > 1e-30f) ? sc : 0.0f;

  uint32_t* dst = reinterpret_cast<uint32_t*>(fp8_out) + size_t(row) * k4;
  for (int u = tid; u < k4; u += 256) {
    const float4 fv = lb_ldca_f4(src + u);
    const int dst_u = (u & ~6) | ((u & 2) << 1) | ((u & 4) >> 1);
    dst[dst_u] = yskn_hip::cvt_pk4_fp8_f32(fv.x * inv, fv.y * inv, fv.z * inv, fv.w * inv);
  }
}

// Fused Shared Expert SwiGLU + Direct Pre-Permuted OCP FP8 E4M3FN Quant (128 thr/tok, I=512 -> 0 Q8 roundtrip)
__global__ void __launch_bounds__(128, 8) k_shared_swiglu_fp8_hip(
    const float* __restrict__ gu, uint8_t* __restrict__ x_fp8_out, float* __restrict__ x_fp8_sc_out,
    int I, bool contiguous_gu) {
  __shared__ float s_am[4];
  const int t    = static_cast<int>(blockIdx.x);
  const int tid  = threadIdx.x;  // 0..127 -> 4 contiguous dims (512 total for I=512)
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int i4   = I >> 2;
  const size_t base = size_t(t) * (2 * I);

  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
  if (tid < i4) {
    float g0, g1, g2, g3, u0, u1, u2, u3;
    if (contiguous_gu) {
      const float4 gv = lb_ldca_f4(reinterpret_cast<const float4*>(gu + base) + tid);
      const float4 uv = lb_ldca_f4(reinterpret_cast<const float4*>(gu + base + I) + tid);
      g0 = gv.x; g1 = gv.y; g2 = gv.z; g3 = gv.w;
      u0 = uv.x; u1 = uv.y; u2 = uv.z; u3 = uv.w;
    } else {
      const float4 p0 = lb_ldca_f4(reinterpret_cast<const float4*>(gu + base) + tid * 2 + 0);
      const float4 p1 = lb_ldca_f4(reinterpret_cast<const float4*>(gu + base) + tid * 2 + 1);
      g0 = p0.x; u0 = p0.y; g1 = p0.z; u1 = p0.w;
      g2 = p1.x; u2 = p1.y; g3 = p1.z; u3 = p1.w;
    }
    v0 = (g0 / (1.0f + expf(-g0))) * u0;
    v1 = (g1 / (1.0f + expf(-g1))) * u1;
    v2 = (g2 / (1.0f + expf(-g2))) * u2;
    v3 = (g3 / (1.0f + expf(-g3))) * u3;
  }
  float lm = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
  lm = lb_warp_max(lm);
  if (lane == 0) s_am[warp] = lm;
  __syncthreads();
  const float am  = fmaxf(fmaxf(s_am[0], s_am[1]), fmaxf(s_am[2], s_am[3]));
  const float sc  = am * (1.0f / 432.0f);
  const float inv = (sc > 1e-30f) ? (1.0f / sc) : 0.0f;
  if (tid == 0) x_fp8_sc_out[t] = (sc > 1e-30f) ? sc : 0.0f;
  if (tid < i4) {
    const int dst_u = (tid & ~6) | ((tid & 2) << 1) | ((tid & 4) >> 1);
    reinterpret_cast<uint32_t*>(x_fp8_out)[size_t(t) * i4 + dst_u] =
        yskn_hip::cvt_pk4_fp8_f32(v0 * inv, v1 * inv, v2 * inv, v3 * inv);
  }
}

// Pure Native gfx12 FP8 E4M3FN WMMA Prefill GEMM (BM=128, BN=128, BK=64, 16.0 KiB LDS -> 4 CTAs/WGP):
//   - Zero conversion, zero scaling, zero dequant inside the entire K-loop: 32 back-to-back FP8 WMMAs per BK=64
//   - XOR-swizzled uint4 LDS s_W[128][4] + s_X[128][4]: 100% 0-conflict ds_write_b128 AND 0-conflict ds_read_b128
//   - Single per-row * per-token FP32 scale multiply at the epilogue
__global__ void __launch_bounds__(256, 4) k_linear_fp8_wmma_prefill_hip(
    const uint8_t* __restrict__ W_fp8, const float* __restrict__ W_sc,
    const uint8_t* __restrict__ X_fp8, const float* __restrict__ X_sc,
    float* __restrict__ Y, int N, int K, int T, bool add) {
  __shared__ __align__(16) union {
    struct {
      uint4 W[128][4];  // 8,192 B (XOR-swizzled -> 0 write & 0 read conflicts)
      uint4 X[128][4];  // 8,192 B (total 16,384 B -> 4 CTAs/WGP)
    } tile;
    float Y[32][128];   // 16,384 B (4-pass 128-bit float4 coalesced full-512B-line epilogue)
  } sm;

  // 2D L2-swizzled CTA scheduling: group 8 row-blocks x all token-blocks so W stays hot in 8 MiB L2
  const int num_m = static_cast<int>(gridDim.x);
  const int num_n = static_cast<int>(gridDim.y);
  const int cta   = static_cast<int>(blockIdx.y) * num_m + static_cast<int>(blockIdx.x);
  constexpr int GROUP_M = 8;
  const int ctas_per_grp = GROUP_M * num_n;
  const int grp_id   = cta / ctas_per_grp;
  const int first_m  = grp_id * GROUP_M;
  const int in_grp   = cta - grp_id * ctas_per_grp;
  const int bm_idx   = first_m + (in_grp / num_n);
  const int bn_idx   = in_grp - (bm_idx - first_m) * num_n;

  const int r_cta = bm_idx * 128;
  const int t0    = bn_idx * 128;
  if (t0 >= T || r_cta >= N) return;

  const int tid    = threadIdx.x;
  const int warp   = tid >> 5;   // 0..7
  const int lane   = tid & 31;   // 0..31
  const int rc     = lane & 15;  // 0..15
  const int h      = lane >> 4;  // 0..1
  const int w_r    = warp >> 2;  // 0..1 -> 64 output rows/warp (4 tiles of 16)
  const int w_t    = warp & 3;   // 0..3 -> 32 tokens/warp (2 tiles of 16)
  const int rc_swz = (rc >> 1) & 3;

  const int r_ld   = tid >> 2;   // 0..63
  const int c_i4   = tid & 3;    // 0..3 (4 uint4 = 64B = BK)
  const int w_col  = c_i4 ^ ((r_ld >> 1) & 3);  // same for r_ld and r_ld + 64 since 64 % 8 == 0

  const int u4_stride = K >> 4;
  const uint4* W_u4   = reinterpret_cast<const uint4*>(W_fp8);
  const uint4* X_u4   = reinterpret_cast<const uint4*>(X_fp8);

  yskn_hip::wmma_v8f acc[4][2];
  #pragma unroll
  for (int rt = 0; rt < 4; ++rt) {
    acc[rt][0] = yskn_hip::wmma_f_zero();
    acc[rt][1] = yskn_hip::wmma_f_zero();
  }

  uint4 w_pf[2], x_pf[2];
  auto load_tile = [&](int k_u4) {
    const int kc = k_u4 + c_i4;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int row = r_cta + p * 64 + r_ld;
      w_pf[p] = (row < N) ? q4_ldca_u4(W_u4 + size_t(row) * u4_stride + kc) : make_uint4(0u, 0u, 0u, 0u);
      const int ta = t0 + p * 64 + r_ld;
      x_pf[p] = (ta < T)  ? q4_ldca_u4(X_u4 + size_t(ta)  * u4_stride + kc) : make_uint4(0u, 0u, 0u, 0u);
    }
  };
  auto store_tile = [&]() {
    sm.tile.W[r_ld][w_col]      = w_pf[0];
    sm.tile.W[r_ld + 64][w_col] = w_pf[1];
    sm.tile.X[r_ld][w_col]      = x_pf[0];
    sm.tile.X[r_ld + 64][w_col] = x_pf[1];
  };

  if (u4_stride > 0) {
    load_tile(0);
    store_tile();
    __syncthreads();
  }

  #pragma unroll 1
  for (int ku = 0; ku < u4_stride; ku += 4) {
    const bool has_next = (ku + 4 < u4_stride);
    if (has_next) {
      load_tile(ku + 4);
      __builtin_amdgcn_sched_barrier(0);
    }

    #pragma unroll
    for (int bs = 0; bs < 2; ++bs) {
      const int c_swz = (bs * 2 + h) ^ rc_swz;
      yskn_hip::wmma_v2i a0[2], a1[2];
      #pragma unroll
      for (int tt = 0; tt < 2; ++tt) {
        const int tl = (w_t * 2 + tt) * 16 + rc;
        const uint4 xu = sm.tile.X[tl][c_swz];
        a0[tt].x = static_cast<int>(xu.x); a0[tt].y = static_cast<int>(xu.y);
        a1[tt].x = static_cast<int>(xu.z); a1[tt].y = static_cast<int>(xu.w);
      }
      #pragma unroll
      for (int rt = 0; rt < 4; ++rt) {
        const int rl = (w_r * 4 + rt) * 16 + rc;
        const uint4 wu = sm.tile.W[rl][c_swz];
        yskn_hip::wmma_v2i b0, b1;
        b0.x = static_cast<int>(wu.x); b0.y = static_cast<int>(wu.y);
        b1.x = static_cast<int>(wu.z); b1.y = static_cast<int>(wu.w);
        yskn_hip::wmma_fp8(acc[rt][0], a0[0], b0);
        yskn_hip::wmma_fp8(acc[rt][1], a0[1], b0);
        yskn_hip::wmma_fp8(acc[rt][0], a1[0], b1);
        yskn_hip::wmma_fp8(acc[rt][1], a1[1], b1);
      }
    }

    if (has_next) {
      __syncthreads();
      store_tile();
      __syncthreads();
    }
  }

  float wsc[4];
  #pragma unroll
  for (int rt = 0; rt < 4; ++rt) {
    const int row = r_cta + (w_r * 4 + rt) * 16 + rc;
    wsc[rt] = (row < N) ? __ldg(W_sc + row) : 0.0f;
  }
  float xsc[2][8];
  #pragma unroll
  for (int tt = 0; tt < 2; ++tt) {
    const int ta_base = t0 + (w_t * 2 + tt) * 16 + 8 * h;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int ta = ta_base + i;
      xsc[tt][i] = (ta < T) ? __ldg(X_sc + ta) : 0.0f;
    }
  }

  // Wait for all warps to finish reading sm.tile before staging 128-bit coalesced full-512B-line Y stores
  __syncthreads();
  const bool full_row_vec = (r_cta + 128 <= N) && ((N & 3) == 0);
  #pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int tt = p >> 1;
    const int i0 = (p & 1) * 4;
    #pragma unroll
    for (int rt = 0; rt < 4; ++rt) {
      const int rl    = (w_r * 4 + rt) * 16 + rc;
      const int col_s = rl ^ (h << 4);
      const float ws  = wsc[rt];
      #pragma unroll
      for (int ii = 0; ii < 4; ++ii) {
        const int tl = w_t * 8 + ii * 2 + h;
        sm.Y[tl][col_s] = acc[rt][tt][i0 + ii] * (ws * xsc[tt][i0 + ii]);
      }
    }
    __syncthreads();
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int tl = warp * 4 + s;
      const int wt = tl >> 3;
      const int ii = (tl >> 1) & 3;
      const int hh = tl & 1;
      const int ta = t0 + (wt * 2 + tt) * 16 + hh * 8 + i0 + ii;
      if (ta < T) {
        const float4 v = *reinterpret_cast<const float4*>(&sm.Y[tl][(lane * 4) ^ (hh << 4)]);
        const int col0 = lane * 4;
        if (full_row_vec) {
          float4* yp = reinterpret_cast<float4*>(Y + size_t(ta) * N + r_cta + col0);
          if (add) {
            const float4 o = *yp;
            *yp = make_float4(o.x + v.x, o.y + v.y, o.z + v.z, o.w + v.w);
          } else {
            *yp = v;
          }
        } else {
          float* yp = Y + size_t(ta) * N + r_cta + col0;
          const int gr = r_cta + col0;
          if (gr + 0 < N) yp[0] = add ? (yp[0] + v.x) : v.x;
          if (gr + 1 < N) yp[1] = add ? (yp[1] + v.y) : v.y;
          if (gr + 2 < N) yp[2] = add ? (yp[2] + v.z) : v.z;
          if (gr + 3 < N) yp[3] = add ? (yp[3] + v.w) : v.w;
        }
      }
    }
    if (p < 3) __syncthreads();
  }
}

struct Q4Fp8CacheKey {
  int dev = 0;
  const void* ptr = nullptr;
  bool operator==(const Q4Fp8CacheKey& o) const noexcept { return dev == o.dev && ptr == o.ptr; }
};

struct Q4Fp8CacheKeyHash {
  size_t operator()(const Q4Fp8CacheKey& k) const noexcept {
    return std::hash<const void*>{}(k.ptr) ^
           (static_cast<size_t>(static_cast<uint32_t>(k.dev)) * 0x9E3779B97F4A7C15ULL);
  }
};

struct Q4Fp8WeightCacheEntry {
  uint8_t* w_fp8 = nullptr;
  float*   w_sc  = nullptr;
  const void* scale_ptr = nullptr;
  int N = 0;
  int K = 0;
  int dev = 0;
};

struct Q4Fp8DevScratch {
  uint8_t* x_buf = nullptr;
  float*   xsc_buf = nullptr;
  size_t   x_cap = 0;
  size_t   xsc_cap = 0;
};

static std::mutex g_fp8_cache_mu;
static std::unordered_map<Q4Fp8CacheKey, Q4Fp8WeightCacheEntry, Q4Fp8CacheKeyHash> g_fp8_w_cache;
static std::unordered_map<int, Q4Fp8DevScratch> g_fp8_dev_scratch;

static bool q4_get_or_build_fp8_weight(const Q4Weight& w, cudaStream_t s,
                                       const uint8_t*& w_fp8_out, const float*& w_sc_out) {
  if (!q4_rdna4_fp8_enabled()) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  std::lock_guard<std::mutex> lk(g_fp8_cache_mu);
  const Q4Fp8CacheKey key{dev, w.data};
  auto it = g_fp8_w_cache.find(key);
  if (it != g_fp8_w_cache.end() && it->second.scale_ptr == w.scale &&
      it->second.N == w.rows && it->second.K == w.cols) {
    w_fp8_out = it->second.w_fp8;
    w_sc_out  = it->second.w_sc;
    return true;
  }
  const size_t w_bytes = size_t(w.rows) * w.cols;
  const size_t sc_bytes = size_t(w.rows) * sizeof(float);
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess ||
      free_b < w_bytes + sc_bytes + (512ull << 20)) {
    (void)cudaGetLastError();
    return false;
  }
  uint8_t* wf = nullptr;
  float*   ws = nullptr;
  if (cudaMalloc(&wf, w_bytes) != cudaSuccess || cudaMalloc(&ws, sc_bytes) != cudaSuccess) {
    (void)cudaGetLastError();
    if (wf) (void)cudaFree(wf);
    if (ws) (void)cudaFree(ws);
    return false;
  }
  if (it != g_fp8_w_cache.end()) {
    (void)cudaStreamSynchronize(s);
    if (it->second.w_fp8) (void)cudaFree(it->second.w_fp8);
    if (it->second.w_sc)  (void)cudaFree(it->second.w_sc);
  }
  k_q8_to_fp8_preperm_hip<__half><<<w.rows, 128, 0, s>>>(
      static_cast<const uint32_t*>(w.data), static_cast<const __half*>(w.scale), wf, ws, w.cols);
  g_fp8_w_cache[key] = Q4Fp8WeightCacheEntry{wf, ws, w.scale, w.rows, w.cols, dev};
  w_fp8_out = wf;
  w_sc_out  = ws;
  return true;
}

static bool q4_ensure_fp8_x_scratch(int T, int K, cudaStream_t s,
                                    uint8_t*& x_fp8_out, float*& x_sc_out) {
  if (!q4_rdna4_fp8_enabled()) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  std::lock_guard<std::mutex> lk(g_fp8_cache_mu);
  Q4Fp8DevScratch& sc = g_fp8_dev_scratch[dev];
  const size_t need_x  = size_t(T) * K;
  const size_t need_sc = size_t(T) * sizeof(float);
  bool synced = false;
  if (need_x > sc.x_cap) {
    uint8_t* nb = nullptr;
    if (cudaMalloc(&nb, need_x) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    if (sc.x_buf) {
      if (!synced) {
        (void)cudaStreamSynchronize(s);
        synced = true;
      }
      (void)cudaFree(sc.x_buf);
    }
    sc.x_buf = nb;
    sc.x_cap = need_x;
  }
  if (need_sc > sc.xsc_cap) {
    float* ns = nullptr;
    if (cudaMalloc(&ns, need_sc) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    if (sc.xsc_buf) {
      if (!synced) {
        (void)cudaStreamSynchronize(s);
      }
      (void)cudaFree(sc.xsc_buf);
    }
    sc.xsc_buf = ns;
    sc.xsc_cap = need_sc;
  }
  x_fp8_out = sc.x_buf;
  x_sc_out  = sc.xsc_buf;
  return true;
}

// Pure FP8 E4M3FN Split-K=8 HC_down [256, 8192] (BM=128, BN=64, BK=64, 12.0 KiB LDS -> 4+ CTAs/WGP):
//   - Reads pre-permuted per-stream FP8 Hn directly from hc_combine_norm/hc_norm (zero extra convert kernel).
//   - Each split ks in 0..7 lies 100% inside stream (ks>>1) -> 1 single Hn_fp8_sc multiply at epilogue
__global__ void __launch_bounds__(256, 4) k_hc_down_fp8_sk8_hip(
    const uint8_t* __restrict__ W_fp8, const float* __restrict__ W_sc,
    const uint8_t* __restrict__ Hn_fp8, const float* __restrict__ Hn_fp8_sc,
    float* __restrict__ part_lo, int T) {
  __shared__ __align__(16) uint4 s_W[128][4];  // 8,192 B (XOR-swizzled -> 0 write & 0 read conflicts)
  __shared__ __align__(16) uint4 s_X[64][4];   // 4,096 B (total 12,288 B -> 4+ CTAs/WGP)

  const int num_t = static_cast<int>(gridDim.y);
  const int cta   = static_cast<int>(blockIdx.y) * 2 + static_cast<int>(blockIdx.x);
  const int r_blk = cta / num_t;
  const int t_idx = cta - r_blk * num_t;
  const int r_cta = r_blk * 128;
  const int t0    = t_idx * 64;
  const int ks    = static_cast<int>(blockIdx.z);  // 0..7
  if (t0 >= T) return;

  const int tid    = threadIdx.x;
  const int warp   = tid >> 5;   // 0..7
  const int lane   = tid & 31;   // 0..31
  const int w_r    = warp >> 1;  // 0..3 -> 32 rows/warp (2 tiles of 16)
  const int w_t    = warp & 1;   // 0..1 -> 32 toks/warp (2 tiles of 16)
  const int rc     = lane & 15;
  const int h      = lane >> 4;
  const int rc_swz = (rc >> 1) & 3;
  const int r_ld   = tid >> 2;   // 0..63
  const int c_i4   = tid & 3;    // 0..3
  const int w_col  = c_i4 ^ ((r_ld >> 1) & 3);

  const uint4* W_u4 = reinterpret_cast<const uint4*>(W_fp8);
  const uint4* X_u4 = reinterpret_cast<const uint4*>(Hn_fp8);
  const int ku_beg  = ks * 64;
  const int ku_end  = ku_beg + 64;

  yskn_hip::wmma_v8f acc[2][2];
  acc[0][0] = yskn_hip::wmma_f_zero(); acc[0][1] = yskn_hip::wmma_f_zero();
  acc[1][0] = yskn_hip::wmma_f_zero(); acc[1][1] = yskn_hip::wmma_f_zero();

  uint4 w_pf[2], x_pf;
  auto load_tile = [&](int ku) {
    const int kc = ku + c_i4;
    w_pf[0] = q4_ldca_u4(W_u4 + size_t(r_cta + r_ld)      * 512 + kc);
    w_pf[1] = q4_ldca_u4(W_u4 + size_t(r_cta + 64 + r_ld) * 512 + kc);
    const int ta = t0 + r_ld;
    x_pf = (ta < T) ? q4_ldca_u4(X_u4 + size_t(ta) * 512 + kc) : make_uint4(0u, 0u, 0u, 0u);
  };
  auto store_tile = [&]() {
    s_W[r_ld][w_col]      = w_pf[0];
    s_W[r_ld + 64][w_col] = w_pf[1];
    s_X[r_ld][w_col]      = x_pf;
  };

  load_tile(ku_beg);
  store_tile();
  __syncthreads();

  #pragma unroll 1
  for (int ku = ku_beg; ku < ku_end; ku += 4) {
    const bool has_next = (ku + 4 < ku_end);
    if (has_next) {
      load_tile(ku + 4);
      __builtin_amdgcn_sched_barrier(0);
    }

    #pragma unroll
    for (int bs = 0; bs < 2; ++bs) {
      const int c_swz = (bs * 2 + h) ^ rc_swz;
      yskn_hip::wmma_v2i a0[2], a1[2];
      #pragma unroll
      for (int tt = 0; tt < 2; ++tt) {
        const int tl = (w_t * 2 + tt) * 16 + rc;
        const uint4 xu = s_X[tl][c_swz];
        a0[tt].x = static_cast<int>(xu.x); a0[tt].y = static_cast<int>(xu.y);
        a1[tt].x = static_cast<int>(xu.z); a1[tt].y = static_cast<int>(xu.w);
      }
      #pragma unroll
      for (int rt = 0; rt < 2; ++rt) {
        const int rl = (w_r * 2 + rt) * 16 + rc;
        const uint4 wu = s_W[rl][c_swz];
        yskn_hip::wmma_v2i b0, b1;
        b0.x = static_cast<int>(wu.x); b0.y = static_cast<int>(wu.y);
        b1.x = static_cast<int>(wu.z); b1.y = static_cast<int>(wu.w);
        yskn_hip::wmma_fp8(acc[rt][0], a0[0], b0);
        yskn_hip::wmma_fp8(acc[rt][1], a0[1], b0);
        yskn_hip::wmma_fp8(acc[rt][0], a1[0], b1);
        yskn_hip::wmma_fp8(acc[rt][1], a1[1], b1);
      }
    }

    if (has_next) {
      __syncthreads();
      store_tile();
      __syncthreads();
    }
  }

  const int stream = ks >> 1;
  const int row0 = r_cta + (w_r * 2 + 0) * 16 + rc;
  const int row1 = r_cta + (w_r * 2 + 1) * 16 + rc;
  const float ws0 = __ldg(W_sc + row0);
  const float ws1 = __ldg(W_sc + row1);
  #pragma unroll
  for (int tt = 0; tt < 2; ++tt) {
    const int ta_base = t0 + (w_t * 2 + tt) * 16 + 8 * h;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int ta = ta_base + i;
      if (ta < T) {
        const float xs = __ldg(Hn_fp8_sc + size_t(ta) * 4 + stream);
        const size_t base = (size_t(ks) * T + ta) * 256;
        part_lo[base + row0] = acc[0][tt][i] * (ws0 * xs);
        part_lo[base + row1] = acc[1][tt][i] * (ws1 * xs);
      }
    }
  }
}

// Reduce Split-K=8 part_lo + InjSplits part_inj AND quantize lo[T, 256] directly to pre-permuted per-token FP8
template <int InjSplits = 4>
__global__ void __launch_bounds__(256, 4) k_hc_post_down_inj_sk8_fp8_hip(
    const float* __restrict__ part_lo, const float* __restrict__ part_inj,
    float* __restrict__ lo_buf, int32_t* __restrict__ lo_fp8_u32, float* __restrict__ lo_fp8_sc,
    float* __restrict__ inj_out, int T) {
  __shared__ float s_am[8];
  const int t    = static_cast<int>(blockIdx.y);
  const int tid  = threadIdx.x;  // 0..255
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (t >= T) return;

  float sum = 0.0f;
  #pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    sum += lb_ldca_f32(part_lo + (size_t(ks) * T + t) * 256 + tid);
  }
  const float v   = sum * 0.25f;
  const float act = v / (1.0f + expf(-v));
  if (lo_buf) lo_buf[size_t(t) * 256 + tid] = act;

  const float wam = lb_warp_max(fabsf(act));
  if (lane == 0) s_am[warp] = wam;
  __syncthreads();

  float am = s_am[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) am = fmaxf(am, s_am[k]);
  const float sc  = am * (1.0f / 432.0f);
  const float inv = (sc > 1e-30f) ? (1.0f / sc) : 0.0f;
  const float a0  = act * inv;
  const float a1  = __shfl_down_sync(0xffffffffu, a0, 1);
  const float a2  = __shfl_down_sync(0xffffffffu, a0, 2);
  const float a3  = __shfl_down_sync(0xffffffffu, a0, 3);
  if ((lane & 3) == 0) {
    const int u = tid >> 2;
    const int dst_u = (u & ~6) | ((u & 2) << 1) | ((u & 4) >> 1);
    lo_fp8_u32[size_t(t) * 64 + dst_u] = static_cast<int32_t>(yskn_hip::cvt_pk4_fp8_f32(a0, a1, a2, a3));
  }
  if (tid == 0) lo_fp8_sc[t] = (sc > 1e-30f) ? sc : 0.0f;

  if (inj_out && tid < 4) {
    float isum = 0.0f;
    #pragma unroll
    for (int ks = 0; ks < InjSplits; ++ks) {
      isum += lb_ldca_f32(part_inj + (size_t(ks) * T + t) * 4 + tid);
    }
    inj_out[size_t(t) * 4 + tid] = 2.0f / (1.0f + expf(-isum * 0.25f));
  }
}

// Pure FP8 E4M3FN HC_up [8192, 256] + Sigmoid*Hn + 4-Stream Mean + optional Fused Q8_32 Quant (16.0 KiB LDS -> 4 CTAs/WGP)
template <bool UseHnH = false, bool DoQ8 = true, bool UseHDirect = false>
__global__ void __launch_bounds__(256, 4) k_hc_up_mix_fp8_hip(
    const uint8_t* __restrict__ Wu_fp8, const float* __restrict__ Wu_sc,
    const uint8_t* __restrict__ lo_fp8, const float* __restrict__ lo_fp8_sc,
    const float* __restrict__ Hn, const __half* __restrict__ Hn_h,
    float* __restrict__ x_out, __half* __restrict__ x_h_out,
    int32_t* __restrict__ x_qx_out, float* __restrict__ x_xsc_out, int T,
    const float* __restrict__ H_in = nullptr,
    const float* __restrict__ w1p = nullptr,
    const float* __restrict__ r_inv = nullptr) {
  __shared__ __align__(16) union {
    struct {
      uint4 W[128][4];      // 8,192 B (XOR-swizzled -> 0 write & 0 read conflicts)
      uint4 X[64][4];       // 4,096 B (total 12,288 B)
    } fp8;
    float mix[4][32][32];   // 16,384 B EXACTLY (XOR-swizzled -> 0 conflicts, 4 CTAs/WGP)
  } sm;

  // Pair adjacent 32-col tiles (2*k, 2*k+1) on the same token block so 64B halves of 128B Hn_h lines hit L2 together
  const int num_c = static_cast<int>(gridDim.x);  // 64
  const int num_t = static_cast<int>(gridDim.y);
  const int cta   = static_cast<int>(blockIdx.y) * num_c + static_cast<int>(blockIdx.x);
  const int pair_c = cta / (num_t * 2);
  const int rem    = cta - pair_c * (num_t * 2);
  const int t_idx  = rem >> 1;
  const int c_idx  = (pair_c << 1) | (rem & 1);
  const int c0     = c_idx * 32;
  const int t0     = t_idx * 64;
  if (t0 >= T) return;

  const int tid    = threadIdx.x;
  const int warp   = tid >> 5;
  const int lane   = tid & 31;
  const int w_s    = warp >> 1;  // 0..3 = HC stream s
  const int w_t    = warp & 1;   // 0..1 = tok half
  const int rc     = lane & 15;
  const int h      = lane >> 4;
  const int rc_swz = (rc >> 1) & 3;
  const int r_ld   = tid >> 2;   // 0..63
  const int c_i4   = tid & 3;    // 0..3
  const int w_col  = c_i4 ^ ((r_ld >> 1) & 3);

  const uint4* W_u4 = reinterpret_cast<const uint4*>(Wu_fp8);
  const uint4* X_u4 = reinterpret_cast<const uint4*>(lo_fp8);

  yskn_hip::wmma_v8f acc[2][2];
  acc[0][0] = yskn_hip::wmma_f_zero(); acc[0][1] = yskn_hip::wmma_f_zero();
  acc[1][0] = yskn_hip::wmma_f_zero(); acc[1][1] = yskn_hip::wmma_f_zero();

  const int row_p0 = (r_ld >> 5) * 2048 + c0 + (r_ld & 31);
  const int row_p1 = ((64 + r_ld) >> 5) * 2048 + c0 + (r_ld & 31);
  uint4 w_pf[2], x_pf;
  auto load_tile = [&](int ku) {
    const int kc = ku + c_i4;
    w_pf[0] = q4_ldca_u4(W_u4 + size_t(row_p0) * 16 + kc);
    w_pf[1] = q4_ldca_u4(W_u4 + size_t(row_p1) * 16 + kc);
    const int ta = t0 + r_ld;
    x_pf = (ta < T) ? q4_ldca_u4(X_u4 + size_t(ta) * 16 + kc) : make_uint4(0u, 0u, 0u, 0u);
  };
  auto store_tile = [&]() {
    sm.fp8.W[r_ld][w_col]      = w_pf[0];
    sm.fp8.W[r_ld + 64][w_col] = w_pf[1];
    sm.fp8.X[r_ld][w_col]      = x_pf;
  };

  load_tile(0);
  store_tile();
  __syncthreads();

  #pragma unroll 1
  for (int ku = 0; ku < 16; ku += 4) {
    const bool has_next = (ku + 4 < 16);
    if (has_next) {
      load_tile(ku + 4);
      __builtin_amdgcn_sched_barrier(0);
    }

    #pragma unroll
    for (int bs = 0; bs < 2; ++bs) {
      const int c_swz = (bs * 2 + h) ^ rc_swz;
      yskn_hip::wmma_v2i a0[2], a1[2];
      #pragma unroll
      for (int tt = 0; tt < 2; ++tt) {
        const int tl = (w_t * 2 + tt) * 16 + rc;
        const uint4 xu = sm.fp8.X[tl][c_swz];
        a0[tt].x = static_cast<int>(xu.x); a0[tt].y = static_cast<int>(xu.y);
        a1[tt].x = static_cast<int>(xu.z); a1[tt].y = static_cast<int>(xu.w);
      }
      #pragma unroll
      for (int ct = 0; ct < 2; ++ct) {
        const int rl = w_s * 32 + ct * 16 + rc;
        const uint4 wu = sm.fp8.W[rl][c_swz];
        yskn_hip::wmma_v2i b0, b1;
        b0.x = static_cast<int>(wu.x); b0.y = static_cast<int>(wu.y);
        b1.x = static_cast<int>(wu.z); b1.y = static_cast<int>(wu.w);
        yskn_hip::wmma_fp8(acc[ct][0], a0[0], b0);
        yskn_hip::wmma_fp8(acc[ct][1], a0[1], b0);
        yskn_hip::wmma_fp8(acc[ct][0], a1[0], b1);
        yskn_hip::wmma_fp8(acc[ct][1], a1[1], b1);
      }
    }
    __syncthreads();
    if (has_next) {
      store_tile();
      __syncthreads();
    }
  }

  const float ws0 = __ldg(Wu_sc + w_s * 2048 + c0 + rc);
  const float ws1 = __ldg(Wu_sc + w_s * 2048 + c0 + 16 + rc);
  float wn0 = 0.0f, wn1 = 0.0f;
  if constexpr (UseHDirect) {
    wn0 = __ldg(w1p + w_s * 2048 + c0 + rc);
    wn1 = __ldg(w1p + w_s * 2048 + c0 + 16 + rc);
  }
  const bool do_q8 = DoQ8 && (x_qx_out != nullptr && x_xsc_out != nullptr);
  #pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int tl_base = w_t * 16 + 8 * h;
    const int ta_base = t0 + (w_t * 2 + pass) * 16 + 8 * h;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int ta = ta_base + i;
      if (ta < T) {
        float h0, h1;
        if constexpr (UseHDirect) {
          const float* hp = H_in + (size_t(ta) * 4 + w_s) * 2048 + c0;
          const float r   = __ldg(r_inv + size_t(ta) * 4 + w_s);
          const float hn0 = __fmul_rn(__fmul_rn(lb_ldca_f32(hp + rc), wn0), r);
          const float hn1 = __fmul_rn(__fmul_rn(lb_ldca_f32(hp + 16 + rc), wn1), r);
          // 0-ULP match to k_hc_combine_norm's __float22half2_rn (v_cvt_pkrtz_f16_f32)
          const float2 h01 = __half22float2(__float22half2_rn(make_float2(hn0, hn1)));
          h0 = h01.x;
          h1 = h01.y;
        } else if constexpr (UseHnH) {
          const __half* hp = Hn_h + (size_t(ta) * 4 + w_s) * 2048 + c0;
          h0 = __half2float(__ldg(hp + rc));
          h1 = __half2float(__ldg(hp + 16 + rc));
        } else {
          const float* hp = Hn + (size_t(ta) * 4 + w_s) * 2048 + c0;
          h0 = lb_ldca_f32(hp + rc);
          h1 = lb_ldca_f32(hp + 16 + rc);
        }
        const float xsc = __ldg(lo_fp8_sc + ta);
        const float g0  = acc[0][pass][i] * (ws0 * xsc);
        const float g1  = acc[1][pass][i] * (ws1 * xsc);
        sm.mix[w_s][tl_base + i][rc ^ (h << 4)]        = (1.0f / (1.0f + expf(-g0))) * h0;
        sm.mix[w_s][tl_base + i][(16 + rc) ^ (h << 4)] = (1.0f / (1.0f + expf(-g1))) * h1;
      }
    }
    __syncthreads();
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int tl_local = warp + it * 8;
      const int half_w   = tl_local >> 4;
      const int sub_off  = tl_local & 15;
      const int ta       = t0 + (half_w * 2 + pass) * 16 + sub_off;
      if (ta < T) {
        const int col_s = lane ^ ((tl_local & 8) << 1);
        const float o = (sm.mix[0][tl_local][col_s] + sm.mix[1][tl_local][col_s] +
                         sm.mix[2][tl_local][col_s] + sm.mix[3][tl_local][col_s]) * 0.25f;
        const size_t idx = size_t(ta) * 2048 + c0 + lane;
        x_out[idx] = o;
        if constexpr (DoQ8) {
          if (x_h_out) x_h_out[idx] = __float2half_rn(o);
          if (do_q8) {
            const float am  = lb_warp_max(fabsf(o));
            const float sc  = am * (1.0f / 127.0f);
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            const int qi    = max(-127, min(127, __float2int_rn(o * inv)));
            const uint32_t q0 = uint32_t(qi) & 0xFFu;
            const uint32_t q1 = __shfl_down_sync(0xffffffffu, q0, 1);
            const uint32_t q2 = __shfl_down_sync(0xffffffffu, q0, 2);
            const uint32_t q3 = __shfl_down_sync(0xffffffffu, q0, 3);
            if ((lane & 3) == 0) {
              x_qx_out[(size_t(ta) * 64 + c_idx) * 8 + (lane >> 2)] =
                  static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
            }
            if (lane == 0) x_xsc_out[size_t(ta) * 64 + c_idx] = sc;
          }
        } else {
          if (x_h_out) x_h_out[idx] = __float2half_rn(o);
        }
      }
    }
    if (pass == 0) __syncthreads();
  }
}
#endif

template <int BN, bool PreQuant>
#if defined(YSKN_HIP_RDNA4)
__global__ void __launch_bounds__(BN >= 128 ? 256 : 128, BN == 256 ? 1 : (BN == 128 ? 2 : (BN == 64 ? 3 : 4)))
k_linear_q8_tc_prefill(
    const uint32_t* __restrict__ W_u32, const __half* __restrict__ Ws,
    const float* __restrict__ X_f32, const uint32_t* __restrict__ Qx_u32, const float* __restrict__ Xsc,
    float* __restrict__ Y, int N, int K, int T, bool add) {
  constexpr int NWARPS      = (BN >= 128) ? 8 : 4;
  constexpr int NTHR        = NWARPS * 32;
  constexpr int T_WARPS     = (BN >= 128) ? 4 : 2;
  constexpr int NT_W        = BN / (T_WARPS * 16);  // 4 for BN=256, 2 for BN=128/64, 1 for BN=32
  constexpr int ROWS_PER_LD = NTHR / 8;             // 32 for 256 thr, 16 for 128 thr
  constexpr int W_ITERS     = 64 / ROWS_PER_LD;     // 2 for 256 thr, 4 for 128 thr
  constexpr int X_ITERS     = BN / ROWS_PER_LD;     // 4 for BN=128/64, 2 for BN=32
  __shared__ __align__(16) uint32_t s_W[64][34];    // 8704 B: stride 34 u32 -> 0 bank conflicts on uint2
  __shared__ __align__(16) uint32_t s_X[BN][34];    // 4.3/8.7/17.4/34.8 KiB: stride 34 u32 -> 0 conflicts
  __shared__ __align__(16) float s_ws[4][64];       // 1024 B: [b][r_loc] -> 0 bank conflicts
  __shared__ __align__(16) float s_xsc[4][BN];      // 512/1024/2048/4096 B: transposed for float4 ds_read_b128

  // 2D L2-swizzled CTA scheduling: group 8 row-blocks x all token-blocks so W stays hot in 8 MiB L2
  const int num_m = static_cast<int>(gridDim.x);
  const int num_n = static_cast<int>(gridDim.y);
  const int cta   = static_cast<int>(blockIdx.y) * num_m + static_cast<int>(blockIdx.x);
  constexpr int GROUP_M = 8;
  const int ctas_per_grp = GROUP_M * num_n;
  const int grp_id   = cta / ctas_per_grp;
  const int first_m  = grp_id * GROUP_M;
  const int in_grp   = cta - grp_id * ctas_per_grp;
  const int bm_idx   = first_m + (in_grp / num_n);
  const int bn_idx   = in_grp - (bm_idx - first_m) * num_n;

  const int r_cta = bm_idx * 64;
  const int t0    = bn_idx * BN;
  if (t0 >= T || r_cta >= N) return;

  const int tid   = threadIdx.x;
  const int warp  = tid >> 5;
  const int lane  = tid & 31;
  const int rc    = lane & 15;    // 0..15 -> A row (tok) / B col (output row)
  const int h     = lane >> 4;    // 0 or 1
  const int w_r   = (BN >= 128) ? (warp >> 2) : (warp >> 1);  // 0..1 -> 32 rows/warp (2 tiles of 16)
  const int w_t   = (BN >= 128) ? (warp & 3)  : (warp & 1);   // 0..3 or 0..1 -> BN/T_WARPS tokens/warp

  const int blks      = K >> 5;
  const bool blks_m4  = ((blks & 3) == 0);
  const int u4_stride = blks * 2;
  const int4* W_i4    = reinterpret_cast<const int4*>(W_u32);
  [[maybe_unused]] const int4* Qx_i4 = PreQuant ? reinterpret_cast<const int4*>(Qx_u32) : nullptr;

  const int r_ld = tid >> 3;  // 0..31 (256 thr) or 0..15 (128 thr)
  const int c_i4 = tid & 7;   // 0..7 -> 128B exact cache line

  float acc[2][NT_W][8];
  #pragma unroll
  for (int rt = 0; rt < 2; ++rt) {
    #pragma unroll
    for (int tt = 0; tt < NT_W; ++tt) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) acc[rt][tt][i] = 0.0f;
    }
  }

  int4   w_pf[W_ITERS];
  uint2  ws_pf = make_uint2(0u, 0u);
  int4   x_pf[PreQuant ? X_ITERS : 1];
  float4 xsc_pf = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  auto load_tile_regs = [&](int bk_cur) {
    const bool ok_c = (bk_cur * 2 + c_i4 < u4_stride);
    // Cached L2/MALL 128B-coalesced W loads (reused across all num_n token tiles)
    #pragma unroll
    for (int p = 0; p < W_ITERS; ++p) {
      const int rl  = p * ROWS_PER_LD + r_ld;
      const int row = r_cta + rl;
      w_pf[p] = (row < N && ok_c) ? q4_ldca_i4(W_i4 + size_t(row) * u4_stride + bk_cur * 2 + c_i4)
                                  : make_int4(0, 0, 0, 0);
    }
    if (tid < 64) {
      const int row = r_cta + tid;
      if (row < N) {
        if (blks_m4) {
          ws_pf = *reinterpret_cast<const uint2*>(Ws + size_t(row) * blks + bk_cur);
        } else {
          const uint16_t* sp16 = reinterpret_cast<const uint16_t*>(Ws + size_t(row) * blks + bk_cur);
          const uint32_t h0 = (bk_cur + 0 < blks) ? uint32_t(__ldg(sp16 + 0)) : 0u;
          const uint32_t h1 = (bk_cur + 1 < blks) ? uint32_t(__ldg(sp16 + 1)) : 0u;
          const uint32_t h2 = (bk_cur + 2 < blks) ? uint32_t(__ldg(sp16 + 2)) : 0u;
          const uint32_t h3 = (bk_cur + 3 < blks) ? uint32_t(__ldg(sp16 + 3)) : 0u;
          ws_pf = make_uint2(h0 | (h1 << 16), h2 | (h3 << 16));
        }
      } else {
        ws_pf = make_uint2(0u, 0u);
      }
    }
    if constexpr (PreQuant) {
      #pragma unroll
      for (int p = 0; p < X_ITERS; ++p) {
        const int tl = p * ROWS_PER_LD + r_ld;
        const int ta = t0 + tl;
        x_pf[p] = (ta < T && ok_c) ? q4_ldca_i4(Qx_i4 + size_t(ta) * u4_stride + bk_cur * 2 + c_i4)
                                   : make_int4(0, 0, 0, 0);
      }
      if (tid < BN) {
        const int ta = t0 + tid;
        if (ta < T) {
          if (blks_m4) {
            xsc_pf = lb_ldca_f4(reinterpret_cast<const float4*>(Xsc + size_t(ta) * blks + bk_cur));
          } else {
            xsc_pf = make_float4(
                (bk_cur + 0 < blks) ? lb_ldca_f32(Xsc + size_t(ta) * blks + bk_cur + 0) : 0.0f,
                (bk_cur + 1 < blks) ? lb_ldca_f32(Xsc + size_t(ta) * blks + bk_cur + 1) : 0.0f,
                (bk_cur + 2 < blks) ? lb_ldca_f32(Xsc + size_t(ta) * blks + bk_cur + 2) : 0.0f,
                (bk_cur + 3 < blks) ? lb_ldca_f32(Xsc + size_t(ta) * blks + bk_cur + 3) : 0.0f);
          }
        } else {
          xsc_pf = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
      }
    }
  };

  auto store_tile_lds = [&](int bk_cur) {
    #pragma unroll
    for (int p = 0; p < W_ITERS; ++p) {
      const int rl = p * ROWS_PER_LD + r_ld;
      *reinterpret_cast<uint2*>(&s_W[rl][c_i4 * 4 + 0]) =
          make_uint2(static_cast<uint32_t>(w_pf[p].x), static_cast<uint32_t>(w_pf[p].y));
      *reinterpret_cast<uint2*>(&s_W[rl][c_i4 * 4 + 2]) =
          make_uint2(static_cast<uint32_t>(w_pf[p].z), static_cast<uint32_t>(w_pf[p].w));
    }
    if (tid < 64) {
      __half2 h01, h23;
      memcpy(&h01, &ws_pf.x, 4);
      memcpy(&h23, &ws_pf.y, 4);
      const float2 f01 = __half22float2(h01);
      const float2 f23 = __half22float2(h23);
      s_ws[0][tid] = f01.x;
      s_ws[1][tid] = f01.y;
      s_ws[2][tid] = f23.x;
      s_ws[3][tid] = f23.y;
    }
    if constexpr (PreQuant) {
      #pragma unroll
      for (int p = 0; p < X_ITERS; ++p) {
        const int tl = p * ROWS_PER_LD + r_ld;
        *reinterpret_cast<uint2*>(&s_X[tl][c_i4 * 4 + 0]) =
            make_uint2(static_cast<uint32_t>(x_pf[p].x), static_cast<uint32_t>(x_pf[p].y));
        *reinterpret_cast<uint2*>(&s_X[tl][c_i4 * 4 + 2]) =
            make_uint2(static_cast<uint32_t>(x_pf[p].z), static_cast<uint32_t>(x_pf[p].w));
      }
      if (tid < BN) {
        s_xsc[0][tid] = xsc_pf.x;
        s_xsc[1][tid] = xsc_pf.y;
        s_xsc[2][tid] = xsc_pf.z;
        s_xsc[3][tid] = xsc_pf.w;
      }
    } else {
      for (int bidx = warp; bidx < BN * 4; bidx += NWARPS) {
        const int tl  = bidx >> 2;
        const int b_s = bidx & 3;
        const int ta  = t0 + tl;
        if (ta < T && bk_cur + b_s < blks) {
          const float v   = lb_ldca_f32(X_f32 + size_t(ta) * K + (bk_cur + b_s) * 32 + lane);
          const float am  = lb_warp_max(fabsf(v));
          const float sc  = am * (1.0f / 127.0f);
          const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
          const int qi    = max(-127, min(127, __float2int_rn(v * inv)));
          const uint32_t q0 = uint32_t(qi) & 0xFFu;
          const uint32_t q1 = __shfl_down_sync(0xffffffffu, q0, 1);
          const uint32_t q2 = __shfl_down_sync(0xffffffffu, q0, 2);
          const uint32_t q3 = __shfl_down_sync(0xffffffffu, q0, 3);
          if ((lane & 3) == 0) {
            s_X[tl][b_s * 8 + (lane >> 2)] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
          }
          if (lane == 0) s_xsc[b_s][tl] = sc;
        } else {
          if ((lane & 3) == 0) s_X[tl][b_s * 8 + (lane >> 2)] = 0u;
          if (lane == 0) s_xsc[b_s][tl] = 0.0f;
        }
      }
    }
  };

  if (blks > 0) {
    load_tile_regs(0);
    store_tile_lds(0);
    __syncthreads();
  }

  #pragma unroll 1
  for (int bk = 0; bk < blks; bk += 4) {
    const bool has_next = (bk + 4 < blks);
    if (has_next) load_tile_regs(bk + 4);

    #pragma unroll 1
    for (int b = 0; b < 4; ++b) {
      if (blks_m4 || (bk + b < blks)) {
        const int kb = b * 8 + h * 2;
        yskn_hip::wmma_v2i a0[NT_W], a1[NT_W];
        float4 xs0[NT_W], xs1[NT_W];
        #pragma unroll
        for (int tt = 0; tt < NT_W; ++tt) {
          const int tl = (w_t * NT_W + tt) * 16 + rc;
          const uint2 u0 = *reinterpret_cast<const uint2*>(&s_X[tl][kb]);
          const uint2 u1 = *reinterpret_cast<const uint2*>(&s_X[tl][kb + 4]);
          a0[tt].x = static_cast<int>(u0.x); a0[tt].y = static_cast<int>(u0.y);
          a1[tt].x = static_cast<int>(u1.x); a1[tt].y = static_cast<int>(u1.y);
          const int t_base = (w_t * NT_W + tt) * 16 + 8 * h;
          xs0[tt] = *reinterpret_cast<const float4*>(&s_xsc[b][t_base + 0]);
          xs1[tt] = *reinterpret_cast<const float4*>(&s_xsc[b][t_base + 4]);
        }
        #pragma unroll
        for (int rt = 0; rt < 2; ++rt) {
          const int rl = (w_r * 2 + rt) * 16 + rc;
          const uint2 w0 = *reinterpret_cast<const uint2*>(&s_W[rl][kb]);
          const uint2 w1 = *reinterpret_cast<const uint2*>(&s_W[rl][kb + 4]);
          yskn_hip::wmma_v2i b0, b1;
          b0.x = static_cast<int>(w0.x); b0.y = static_cast<int>(w0.y);
          b1.x = static_cast<int>(w1.x); b1.y = static_cast<int>(w1.y);
          const float ws = s_ws[b][rl];
          if constexpr (NT_W >= 2) {
            #pragma unroll
            for (int tp = 0; tp < NT_W; tp += 2) {
              yskn_hip::wmma_v8i d0 = yskn_hip::wmma_i8_zero();
              yskn_hip::wmma_v8i d1 = yskn_hip::wmma_i8_zero();
              yskn_hip::wmma_s8s8(d0, a0[tp + 0], b0);
              yskn_hip::wmma_s8s8(d1, a0[tp + 1], b0);
              yskn_hip::wmma_s8s8(d0, a1[tp + 0], b1);
              yskn_hip::wmma_s8s8(d1, a1[tp + 1], b1);
              acc[rt][tp + 0][0] = fmaf(static_cast<float>(d0[0]), ws * xs0[tp + 0].x, acc[rt][tp + 0][0]);
              acc[rt][tp + 0][1] = fmaf(static_cast<float>(d0[1]), ws * xs0[tp + 0].y, acc[rt][tp + 0][1]);
              acc[rt][tp + 0][2] = fmaf(static_cast<float>(d0[2]), ws * xs0[tp + 0].z, acc[rt][tp + 0][2]);
              acc[rt][tp + 0][3] = fmaf(static_cast<float>(d0[3]), ws * xs0[tp + 0].w, acc[rt][tp + 0][3]);
              acc[rt][tp + 0][4] = fmaf(static_cast<float>(d0[4]), ws * xs1[tp + 0].x, acc[rt][tp + 0][4]);
              acc[rt][tp + 0][5] = fmaf(static_cast<float>(d0[5]), ws * xs1[tp + 0].y, acc[rt][tp + 0][5]);
              acc[rt][tp + 0][6] = fmaf(static_cast<float>(d0[6]), ws * xs1[tp + 0].z, acc[rt][tp + 0][6]);
              acc[rt][tp + 0][7] = fmaf(static_cast<float>(d0[7]), ws * xs1[tp + 0].w, acc[rt][tp + 0][7]);
              acc[rt][tp + 1][0] = fmaf(static_cast<float>(d1[0]), ws * xs0[tp + 1].x, acc[rt][tp + 1][0]);
              acc[rt][tp + 1][1] = fmaf(static_cast<float>(d1[1]), ws * xs0[tp + 1].y, acc[rt][tp + 1][1]);
              acc[rt][tp + 1][2] = fmaf(static_cast<float>(d1[2]), ws * xs0[tp + 1].z, acc[rt][tp + 1][2]);
              acc[rt][tp + 1][3] = fmaf(static_cast<float>(d1[3]), ws * xs0[tp + 1].w, acc[rt][tp + 1][3]);
              acc[rt][tp + 1][4] = fmaf(static_cast<float>(d1[4]), ws * xs1[tp + 1].x, acc[rt][tp + 1][4]);
              acc[rt][tp + 1][5] = fmaf(static_cast<float>(d1[5]), ws * xs1[tp + 1].y, acc[rt][tp + 1][5]);
              acc[rt][tp + 1][6] = fmaf(static_cast<float>(d1[6]), ws * xs1[tp + 1].z, acc[rt][tp + 1][6]);
              acc[rt][tp + 1][7] = fmaf(static_cast<float>(d1[7]), ws * xs1[tp + 1].w, acc[rt][tp + 1][7]);
            }
          } else {
            yskn_hip::wmma_v8i d = yskn_hip::wmma_i8_zero();
            yskn_hip::wmma_s8s8(d, a0[0], b0);
            yskn_hip::wmma_s8s8(d, a1[0], b1);
            acc[rt][0][0] = fmaf(static_cast<float>(d[0]), ws * xs0[0].x, acc[rt][0][0]);
            acc[rt][0][1] = fmaf(static_cast<float>(d[1]), ws * xs0[0].y, acc[rt][0][1]);
            acc[rt][0][2] = fmaf(static_cast<float>(d[2]), ws * xs0[0].z, acc[rt][0][2]);
            acc[rt][0][3] = fmaf(static_cast<float>(d[3]), ws * xs0[0].w, acc[rt][0][3]);
            acc[rt][0][4] = fmaf(static_cast<float>(d[4]), ws * xs1[0].x, acc[rt][0][4]);
            acc[rt][0][5] = fmaf(static_cast<float>(d[5]), ws * xs1[0].y, acc[rt][0][5]);
            acc[rt][0][6] = fmaf(static_cast<float>(d[6]), ws * xs1[0].z, acc[rt][0][6]);
            acc[rt][0][7] = fmaf(static_cast<float>(d[7]), ws * xs1[0].w, acc[rt][0][7]);
          }
        }
      }
    }
    if (has_next) {
      __syncthreads();
      store_tile_lds(bk + 4);
      __syncthreads();
    }
  }

  #pragma unroll
  for (int rt = 0; rt < 2; ++rt) {
    const int row = r_cta + (w_r * 2 + rt) * 16 + rc;
    if (row < N) {
      #pragma unroll
      for (int tt = 0; tt < NT_W; ++tt) {
        const int ta_base = t0 + (w_t * NT_W + tt) * 16 + 8 * h;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int ta = ta_base + i;
          if (ta < T) {
            const size_t idx = size_t(ta) * N + row;
            Y[idx] = add ? (Y[idx] + acc[rt][tt][i]) : acc[rt][tt][i];
          }
        }
      }
    }
  }
}
#else
__global__ void __launch_bounds__(128, BN == 64 ? 4 : 6) k_linear_q8_tc_prefill(
    const uint32_t* __restrict__ W_u32, const __half* __restrict__ Ws,
    const float* __restrict__ X_f32, const uint32_t* __restrict__ Qx_u32, const float* __restrict__ Xsc,
    float* __restrict__ Y, int N, int K, int T, bool add) {
#if !Q4_HAS_SM80
  // V100 (sm_70) HMMA.884 & AMD RDNA 3/4 v_wmma_f32_16x16x16_f16 (BM=64, BN=32/64, BK=32, LDS <= 10.0 KiB!)
  constexpr int NT = BN / 16;  // 2 for BN=32, 4 for BN=64
  union SmemQ8PrefWmma {
    struct {
      __half w[64][40];  // 5120 B
      __half x[BN][40];  // 2560 B (BN=32) or 5120 B (BN=64)
    } stage;
    float ep[4][256];    // 4096 B
  };
  __shared__ __align__(16) SmemQ8PrefWmma sm;

  const int tid    = threadIdx.x;
  const int warp   = tid >> 5;
  const int lane   = tid & 31;
  const int r_cta  = static_cast<int>(blockIdx.x) * 64;
  const int t0     = static_cast<int>(blockIdx.y) * BN;
  if (t0 >= T) return;

  const int blks    = K >> 5;
  const int row_u32 = blks * 8;
  const int row_f4  = K >> 2;
  [[maybe_unused]] const float4* X_f4 = PreQuant ? nullptr : reinterpret_cast<const float4*>(X_f32);

  Q4WmmaAcc16 acc[NT];
  #pragma unroll
  for (int nt = 0; nt < NT; ++nt) q4_wmma_zero(acc[nt]);

  for (int b = 0; b < blks; ++b) {
    // 1. Dequantize W[r_cta..r_cta+63, b*32..+31] -> FP16 sm.stage.w[64][40]
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx   = tid + it * 128;
      const int row_l = idx >> 3;  // 0..63
      const int k4    = idx & 7;   // 0..7
      const int gr    = r_cta + row_l;
      __half2 h01 = __float2half2_rn(0.0f), h23 = __float2half2_rn(0.0f);
      if (gr < N) {
        const uint32_t pk = __ldg(W_u32 + size_t(gr) * row_u32 + b * 8 + k4);
        const __half   ws = __ldg(Ws + size_t(gr) * blks + b);
        q4_i8x4_hscaled_to_h2x2(pk, ws, h01, h23);
      }
      __half2* dst = reinterpret_cast<__half2*>(&sm.stage.w[row_l][k4 * 4]);
      dst[0] = h01; dst[1] = h23;
    }

    // 2. Stage X[t0..t0+BN-1, b*32..+31] -> FP16 sm.stage.x[BN][40]
    if constexpr (PreQuant) {
      constexpr int X_ITERS = (BN * 8) / 128;  // 2 for BN=32, 4 for BN=64
      #pragma unroll
      for (int it = 0; it < X_ITERS; ++it) {
        const int idx   = tid + it * 128;
        const int tok_l = idx >> 3;
        const int k4    = idx & 7;
        const int gt    = t0 + tok_l;
        __half2 h01 = __float2half2_rn(0.0f), h23 = __float2half2_rn(0.0f);
        if (gt < T) {
          const uint32_t pk = lb_ldca_u32(Qx_u32 + size_t(gt) * row_u32 + b * 8 + k4);
          const float    xs = lb_ldca_f32(Xsc + size_t(gt) * blks + b);
          q4_i8x4_scaled_to_h2x2(pk, xs, h01, h23);
        }
        __half2* dst = reinterpret_cast<__half2*>(&sm.stage.x[tok_l][k4 * 4]);
        dst[0] = h01; dst[1] = h23;
      }
    } else {
      // Direct FP32 -> FP16 (faster AND higher precision than Q8 round-trip!)
      constexpr int X_ITERS = (BN * 8) / 128;  // 2 for BN=32, 4 for BN=64 (8 float4 per token = 32 floats)
      #pragma unroll
      for (int it = 0; it < X_ITERS; ++it) {
        const int idx   = tid + it * 128;
        const int tok_l = idx >> 3;
        const int k4    = idx & 7;
        const int gt    = t0 + tok_l;
        __half2* dst = reinterpret_cast<__half2*>(&sm.stage.x[tok_l][k4 * 4]);
        if (gt < T) {
          const float4 fv = lb_ldca_f4(X_f4 + size_t(gt) * row_f4 + b * 8 + k4);
          dst[0] = q4_f32x2_to_h2(fv.x, fv.y);
          dst[1] = q4_f32x2_to_h2(fv.z, fv.w);
        } else {
          const __half2 z = __float2half2_rn(0.0f);
          dst[0] = z; dst[1] = z;
        }
      }
    }
    __syncthreads();

    #pragma unroll
    for (int kk = 0; kk < 32; kk += 16) {
      Q4WmmaA16Row fa;
      q4_wmma_load_a(fa, &sm.stage.w[warp * 16][kk], 40);
      #pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        if (t0 + nt * 16 < T) {
          Q4WmmaB16Col fb;
          q4_wmma_load_b_col(fb, &sm.stage.x[nt * 16][kk], 40);
          q4_wmma_mma(acc[nt], fa, fb);
        }
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    if (t0 + nt * 16 < T) {
      if (nt > 0) q4_wmma_lds_fence();
      q4_wmma_store_row_sync(sm.ep[warp], acc[nt], 16);
      #pragma unroll
      for (int i = lane; i < 256; i += 32) {
        const int rl = i >> 4;
        const int tl = i & 15;
        const int gr = r_cta + warp * 16 + rl;
        const int gt = t0 + nt * 16 + tl;
        if (gr < N && gt < T) {
          const size_t idx = size_t(gt) * N + gr;
          const float v = sm.ep[warp][i];
          Y[idx] = add ? (Y[idx] + v) : v;
        }
      }
    }
  }
#else
  constexpr int NB = BN / 8;
  __shared__ __align__(16) uint32_t s_qx[BN][20];  // +4 word pad -> 0 bank conflicts & 16B aligned!
  __shared__ float s_xsc[BN][2];

  const int tid    = threadIdx.x;
  const int warp   = tid >> 5;
  const int lane   = tid & 31;
  const int gi     = lane >> 2;
  const int tig    = lane & 3;
  const int c0     = 2 * tig;
  const int c1     = c0 + 1;
  const int r_base = (static_cast<int>(blockIdx.x) * 4 + warp) * 16;
  const int r0     = r_base + gi;
  const int r1     = r0 + 8;
  const bool ok0   = (r0 < N);
  const bool ok1   = (r1 < N);
  const int t0     = static_cast<int>(blockIdx.y) * BN;
  if (t0 >= T) return;

  const int blks      = K >> 5;
  const int u4_stride = blks * 2;
  const uint4* W_u4   = reinterpret_cast<const uint4*>(W_u32);
  const uint4* wp0    = ok0 ? (W_u4 + size_t(r0) * u4_stride) : nullptr;
  const uint4* wp1    = ok1 ? (W_u4 + size_t(r1) * u4_stride) : nullptr;
  const __half* sp0   = ok0 ? (Ws + size_t(r0) * blks) : nullptr;
  const __half* sp1   = ok1 ? (Ws + size_t(r1) * blks) : nullptr;
  [[maybe_unused]] const uint4* Qx_u4 = PreQuant ? reinterpret_cast<const uint4*>(Qx_u32) : nullptr;

  float acc0[NB], acc1[NB], acc2[NB], acc3[NB];
  #pragma unroll
  for (int tg = 0; tg < NB; ++tg) {
    acc0[tg] = acc1[tg] = acc2[tg] = acc3[tg] = 0.0f;
  }

  for (int bk = 0; bk < blks; bk += 2) {
    if constexpr (PreQuant) {
      #pragma unroll
      for (int i = tid; i < BN * 4; i += 128) {
        const int tok = i >> 2;
        const int q   = i & 3;
        const int ta  = t0 + tok;
        reinterpret_cast<uint4*>(s_qx[tok])[q] =
            (ta < T) ? lb_ldca_u4(Qx_u4 + size_t(ta) * u4_stride + bk * 2 + q) : make_uint4(0u, 0u, 0u, 0u);
      }
      #pragma unroll
      for (int i = tid; i < BN * 2; i += 128) {
        const int tok = i >> 1;
        const int s   = i & 1;
        const int ta  = t0 + tok;
        s_xsc[tok][s] = (ta < T) ? lb_ldca_f32(Xsc + size_t(ta) * blks + bk + s) : 0.0f;
      }
    } else {
      for (int bidx = warp; bidx < BN * 2; bidx += 4) {
        const int tok = bidx >> 1;
        const int s   = bidx & 1;
        const int ta  = t0 + tok;
        if (ta < T) {
          const float v   = lb_ldca_f32(X_f32 + size_t(ta) * K + (bk + s) * 32 + lane);
          const float am  = lb_warp_max(fabsf(v));
          const float sc  = am * (1.0f / 127.0f);
          const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
          const int qi    = max(-127, min(127, __float2int_rn(v * inv)));
          const uint32_t q0 = uint32_t(qi) & 0xFFu;
          const uint32_t q1 = __shfl_down_sync(0xffffffffu, q0, 1);
          const uint32_t q2 = __shfl_down_sync(0xffffffffu, q0, 2);
          const uint32_t q3 = __shfl_down_sync(0xffffffffu, q0, 3);
          if ((lane & 3) == 0) {
            s_qx[tok][s * 8 + (lane >> 2)] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
          }
          if (lane == 0) s_xsc[tok][s] = sc;
        } else {
          if ((lane & 3) == 0) s_qx[tok][s * 8 + (lane >> 2)] = 0u;
          if (lane == 0) s_xsc[tok][s] = 0.0f;
        }
      }
    }
    __syncthreads();

    if (r_base < N) {
      const uint4 w0_l = ok0 ? lb_ldl2pf_u4(wp0 + bk * 2 + tig) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 w1_l = ok1 ? lb_ldl2pf_u4(wp1 + bk * 2 + tig) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 tw0  = lb_transpose4x4_u4(w0_l, tig);
      const uint4 tw1  = lb_transpose4x4_u4(w1_l, tig);
      #pragma unroll
      for (int s = 0; s < 2; ++s) {
        const uint32_t v0_lo = (s == 0) ? tw0.x : tw0.z;
        const uint32_t v0_hi = (s == 0) ? tw0.y : tw0.w;
        const uint32_t v1_lo = (s == 0) ? tw1.x : tw1.z;
        const uint32_t v1_hi = (s == 0) ? tw1.y : tw1.w;
        const float ws0 = ok0 ? __half2float(__ldg(sp0 + bk + s)) : 0.0f;
        const float ws1 = ok1 ? __half2float(__ldg(sp1 + bk + s)) : 0.0f;
        #pragma unroll
        for (int tg = 0; tg < NB; ++tg) {
          const uint32_t b0 = s_qx[tg * 8 + gi][s * 8 + tig];
          const uint32_t b1 = s_qx[tg * 8 + gi][s * 8 + 4 + tig];
          int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
          q4_mma_m16n8k32_s8(d0, d1, d2, d3, v0_lo, v1_lo, v0_hi, v1_hi, b0, b1);
          const float xs0 = s_xsc[tg * 8 + c0][s];
          const float xs1 = s_xsc[tg * 8 + c1][s];
          acc0[tg] = fmaf(float(d0), ws0 * xs0, acc0[tg]);
          acc1[tg] = fmaf(float(d1), ws0 * xs1, acc1[tg]);
          acc2[tg] = fmaf(float(d2), ws1 * xs0, acc2[tg]);
          acc3[tg] = fmaf(float(d3), ws1 * xs1, acc3[tg]);
        }
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int tg = 0; tg < NB; ++tg) {
    const int ta = t0 + tg * 8 + c0;
    const int tb = t0 + tg * 8 + c1;
    if (ok0) {
      if (ta < T) { const size_t i = size_t(ta) * N + r0; Y[i] = add ? (Y[i] + acc0[tg]) : acc0[tg]; }
      if (tb < T) { const size_t i = size_t(tb) * N + r0; Y[i] = add ? (Y[i] + acc1[tg]) : acc1[tg]; }
    }
    if (ok1) {
      if (ta < T) { const size_t i = size_t(ta) * N + r1; Y[i] = add ? (Y[i] + acc2[tg]) : acc2[tg]; }
      if (tb < T) { const size_t i = size_t(tb) * N + r1; Y[i] = add ? (Y[i] + acc3[tg]) : acc3[tg]; }
    }
  }
#endif
}
#endif

#if defined(YSKN_HIP_RDNA4)
// Dedicated low-VGPR BK=64 BN=32 Split-K=8 exact FP32 HC_inj [4, 8192] (9.3 KiB LDS -> 6 CTAs/WGP, 256 CTAs @ T=1024)
__global__ void __launch_bounds__(128, 6) k_hc_inj_prefill_sk8_hip(
    const uint16_t* __restrict__ W_inj, const float* __restrict__ Hn,
    float* __restrict__ part_inj, int T) {
  __shared__ __align__(16) float s_x[32][65];  // 8,320 B: +1 pad -> 0 bank conflicts on reads
  __shared__ __align__(16) float s_w[4][64];   // 1,024 B: 4 rows x 64 f32 (16B-aligned float4 broadcasts)

  const int t0   = static_cast<int>(blockIdx.x) * 32;
  const int ks   = static_cast<int>(blockIdx.y);  // 0..7
  if (t0 >= T) return;

  const int tid      = threadIdx.x;  // 0..127
  const int warp     = tid >> 5;     // 0..3 = r_inj
  const int lane     = tid & 31;     // 0..31 = token offset
  const int tok_base = tid >> 4;     // 0..7
  const int q        = tid & 15;     // 0..15 -> 256B coalesced (2x 128B cache lines/token)
  const int k_beg    = ks * 1024;
  const int k_end    = k_beg + 1024;

  float acc = 0.0f;
  float w0_pf = 0.0f, w1_pf = 0.0f;
  float4 x_pf[4];

  auto load_inj_regs = [&](int k_cur) {
    const uint16_t* wp = W_inj + size_t(warp) * 8192 + k_cur;
    w0_pf = __uint_as_float(uint32_t(__ldg(wp + lane)) << 16);
    w1_pf = __uint_as_float(uint32_t(__ldg(wp + 32 + lane)) << 16);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int tok = p * 8 + tok_base;
      const int ta  = t0 + tok;
      x_pf[p] = (ta < T) ? lb_ldca_f4(reinterpret_cast<const float4*>(Hn + size_t(ta) * 8192 + k_cur) + q)
                         : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
  };
  auto store_inj_lds = [&]() {
    s_w[warp][lane]      = w0_pf;
    s_w[warp][32 + lane] = w1_pf;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int tok = p * 8 + tok_base;
      s_x[tok][q * 4 + 0] = x_pf[p].x;
      s_x[tok][q * 4 + 1] = x_pf[p].y;
      s_x[tok][q * 4 + 2] = x_pf[p].z;
      s_x[tok][q * 4 + 3] = x_pf[p].w;
    }
  };

  load_inj_regs(k_beg);
  store_inj_lds();
  __syncthreads();

  #pragma unroll 1
  for (int k = k_beg; k < k_end; k += 64) {
    const bool has_next = (k + 64 < k_end);
    if (has_next) load_inj_regs(k + 64);

    const float4* sw4 = reinterpret_cast<const float4*>(s_w[warp]);
    #pragma unroll 4
    for (int j4 = 0; j4 < 16; ++j4) {
      const float4 wv = sw4[j4];
      const int j = j4 * 4;
      acc = fmaf(wv.x, s_x[lane][j + 0], acc);
      acc = fmaf(wv.y, s_x[lane][j + 1], acc);
      acc = fmaf(wv.z, s_x[lane][j + 2], acc);
      acc = fmaf(wv.w, s_x[lane][j + 3], acc);
    }

    if (has_next) {
      __syncthreads();
      store_inj_lds();
      __syncthreads();
    }
  }
  if (t0 + lane < T) {
    part_inj[(size_t(ks) * T + t0 + lane) * 4 + warp] = acc;
  }
}

// L2-swizzled BM=128 / BN=64 Split-K=8 Q8_32 HC_down [256, 8192]:
//   - Halves Hn_qx global reads (2 row-blocks vs 4), keeps 128 KiB W_down 100% L2-hot across all token tiles
//   - Permuted LDS layout enables single ds_read_b128 (uint4) per WMMA pair (0 bank conflicts, 30 KiB LDS -> 2 CTAs/WGP)
__global__ void __launch_bounds__(256, 2) k_hc_down_prefill_sk8_bm128_bn64_hip(
    const void* __restrict__ Wd_v, const void* __restrict__ Wds_v,
    const uint32_t* __restrict__ Hn_qx, const float* __restrict__ Hn_xsc,
    float* __restrict__ part_lo, int T) {
  __shared__ __align__(16) uint32_t s_W[128][36];  // 18,432 B: permuted for conflict-free uint4 ds_read_b128
  __shared__ __align__(16) uint32_t s_X[64][36];   //  9,216 B: permuted for conflict-free uint4 ds_read_b128
  __shared__ __align__(16) float    s_ws[4][128];  //  2,048 B
  __shared__ __align__(16) float    s_xsc[4][64];  //  1,024 B (total 30,720 B -> 2 CTAs/WGP)

  const int num_t = static_cast<int>(gridDim.y);
  const int cta   = static_cast<int>(blockIdx.y) * 2 + static_cast<int>(blockIdx.x);
  const int r_blk = cta / num_t;
  const int t_idx = cta - r_blk * num_t;
  const int r_cta = r_blk * 128;
  const int t0    = t_idx * 64;
  const int ks    = static_cast<int>(blockIdx.z);  // 0..7
  if (t0 >= T) return;

  const int tid   = threadIdx.x;
  const int warp  = tid >> 5;
  const int lane  = tid & 31;
  const int w_r   = warp >> 1;  // 0..3 -> 32 rows/warp (2 tiles of 16)
  const int w_t   = warp & 1;   // 0..1 -> 32 toks/warp (2 tiles of 16)
  const int rc    = lane & 15;
  const int h     = lane >> 4;
  const int r_ld  = tid >> 3;   // 0..31
  const int c_i4  = tid & 7;    // 0..7 -> 128B exact cache line
  const int c_b   = c_i4 >> 1;  // 0..3
  const int c_odd = c_i4 & 1;   // 0..1

  const int4* W_i4  = reinterpret_cast<const int4*>(Wd_v);
  const __half* Ws  = static_cast<const __half*>(Wds_v);
  const int4* Qx_i4 = reinterpret_cast<const int4*>(Hn_qx);
  const int bk_beg  = ks * 32;
  const int bk_end  = bk_beg + 32;

  float acc[2][2][8];
  #pragma unroll
  for (int rt = 0; rt < 2; ++rt) {
    #pragma unroll
    for (int tt = 0; tt < 2; ++tt) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) acc[rt][tt][i] = 0.0f;
    }
  }

  int4   w_pf[4];
  int4   x_pf[2];
  uint2  ws_pf  = make_uint2(0u, 0u);
  float4 xsc_pf = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  auto load_down_regs = [&](int bk_cur) {
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int rl  = p * 32 + r_ld;
      const int row = r_cta + rl;
      w_pf[p] = q4_ldca_i4(W_i4 + size_t(row) * 512 + bk_cur * 2 + c_i4);
    }
    if (tid < 128) {
      ws_pf = *reinterpret_cast<const uint2*>(Ws + size_t(r_cta + tid) * 256 + bk_cur);
    }
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int tl = p * 32 + r_ld;
      const int ta = t0 + tl;
      x_pf[p] = (ta < T) ? q4_ldca_i4(Qx_i4 + size_t(ta) * 512 + bk_cur * 2 + c_i4)
                         : make_int4(0, 0, 0, 0);
    }
    if (tid < 64) {
      const int ta = t0 + tid;
      xsc_pf = (ta < T) ? lb_ldca_f4(reinterpret_cast<const float4*>(Hn_xsc + size_t(ta) * 256 + bk_cur))
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
  };

  auto store_down_lds = [&]() {
    const int off_lo = c_b * 8 + c_odd * 2;
    const int off_hi = off_lo + 4;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int rl = p * 32 + r_ld;
      *reinterpret_cast<uint2*>(&s_W[rl][off_lo]) =
          make_uint2(static_cast<uint32_t>(w_pf[p].x), static_cast<uint32_t>(w_pf[p].y));
      *reinterpret_cast<uint2*>(&s_W[rl][off_hi]) =
          make_uint2(static_cast<uint32_t>(w_pf[p].z), static_cast<uint32_t>(w_pf[p].w));
    }
    if (tid < 128) {
      __half2 h01, h23;
      memcpy(&h01, &ws_pf.x, 4);
      memcpy(&h23, &ws_pf.y, 4);
      const float2 f01 = __half22float2(h01);
      const float2 f23 = __half22float2(h23);
      s_ws[0][tid] = f01.x;
      s_ws[1][tid] = f01.y;
      s_ws[2][tid] = f23.x;
      s_ws[3][tid] = f23.y;
    }
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int tl = p * 32 + r_ld;
      *reinterpret_cast<uint2*>(&s_X[tl][off_lo]) =
          make_uint2(static_cast<uint32_t>(x_pf[p].x), static_cast<uint32_t>(x_pf[p].y));
      *reinterpret_cast<uint2*>(&s_X[tl][off_hi]) =
          make_uint2(static_cast<uint32_t>(x_pf[p].z), static_cast<uint32_t>(x_pf[p].w));
    }
    if (tid < 64) {
      s_xsc[0][tid] = xsc_pf.x;
      s_xsc[1][tid] = xsc_pf.y;
      s_xsc[2][tid] = xsc_pf.z;
      s_xsc[3][tid] = xsc_pf.w;
    }
  };

  load_down_regs(bk_beg);
  store_down_lds();
  __syncthreads();

  #pragma unroll 1
  for (int bk = bk_beg; bk < bk_end; bk += 4) {
    const bool has_next = (bk + 4 < bk_end);
    if (has_next) load_down_regs(bk + 4);

    #pragma unroll 1
    for (int b = 0; b < 4; ++b) {
      const int kb = b * 8 + h * 4;
      yskn_hip::wmma_v2i a0[2], a1[2];
      float4 xs0[2], xs1[2];
      #pragma unroll
      for (int tt = 0; tt < 2; ++tt) {
        const int tl = (w_t * 2 + tt) * 16 + rc;
        const uint4 u = *reinterpret_cast<const uint4*>(&s_X[tl][kb]);
        a0[tt].x = static_cast<int>(u.x); a0[tt].y = static_cast<int>(u.y);
        a1[tt].x = static_cast<int>(u.z); a1[tt].y = static_cast<int>(u.w);
        const int tb = (w_t * 2 + tt) * 16 + 8 * h;
        xs0[tt] = *reinterpret_cast<const float4*>(&s_xsc[b][tb + 0]);
        xs1[tt] = *reinterpret_cast<const float4*>(&s_xsc[b][tb + 4]);
      }
      #pragma unroll
      for (int rt = 0; rt < 2; ++rt) {
        const int rl = (w_r * 2 + rt) * 16 + rc;
        const uint4 wv = *reinterpret_cast<const uint4*>(&s_W[rl][kb]);
        yskn_hip::wmma_v2i b0, b1;
        b0.x = static_cast<int>(wv.x); b0.y = static_cast<int>(wv.y);
        b1.x = static_cast<int>(wv.z); b1.y = static_cast<int>(wv.w);
        const float ws = s_ws[b][rl];
        yskn_hip::wmma_v8i d0 = yskn_hip::wmma_i8_zero();
        yskn_hip::wmma_v8i d1 = yskn_hip::wmma_i8_zero();
        yskn_hip::wmma_s8s8(d0, a0[0], b0);
        yskn_hip::wmma_s8s8(d1, a0[1], b0);
        yskn_hip::wmma_s8s8(d0, a1[0], b1);
        yskn_hip::wmma_s8s8(d1, a1[1], b1);
        acc[rt][0][0] = fmaf(static_cast<float>(d0[0]), ws * xs0[0].x, acc[rt][0][0]);
        acc[rt][0][1] = fmaf(static_cast<float>(d0[1]), ws * xs0[0].y, acc[rt][0][1]);
        acc[rt][0][2] = fmaf(static_cast<float>(d0[2]), ws * xs0[0].z, acc[rt][0][2]);
        acc[rt][0][3] = fmaf(static_cast<float>(d0[3]), ws * xs0[0].w, acc[rt][0][3]);
        acc[rt][0][4] = fmaf(static_cast<float>(d0[4]), ws * xs1[0].x, acc[rt][0][4]);
        acc[rt][0][5] = fmaf(static_cast<float>(d0[5]), ws * xs1[0].y, acc[rt][0][5]);
        acc[rt][0][6] = fmaf(static_cast<float>(d0[6]), ws * xs1[0].z, acc[rt][0][6]);
        acc[rt][0][7] = fmaf(static_cast<float>(d0[7]), ws * xs1[0].w, acc[rt][0][7]);
        acc[rt][1][0] = fmaf(static_cast<float>(d1[0]), ws * xs0[1].x, acc[rt][1][0]);
        acc[rt][1][1] = fmaf(static_cast<float>(d1[1]), ws * xs0[1].y, acc[rt][1][1]);
        acc[rt][1][2] = fmaf(static_cast<float>(d1[2]), ws * xs0[1].z, acc[rt][1][2]);
        acc[rt][1][3] = fmaf(static_cast<float>(d1[3]), ws * xs0[1].w, acc[rt][1][3]);
        acc[rt][1][4] = fmaf(static_cast<float>(d1[4]), ws * xs1[1].x, acc[rt][1][4]);
        acc[rt][1][5] = fmaf(static_cast<float>(d1[5]), ws * xs1[1].y, acc[rt][1][5]);
        acc[rt][1][6] = fmaf(static_cast<float>(d1[6]), ws * xs1[1].z, acc[rt][1][6]);
        acc[rt][1][7] = fmaf(static_cast<float>(d1[7]), ws * xs1[1].w, acc[rt][1][7]);
      }
    }
    if (has_next) {
      __syncthreads();
      store_down_lds();
      __syncthreads();
    }
  }

  #pragma unroll
  for (int rt = 0; rt < 2; ++rt) {
    const int row = r_cta + (w_r * 2 + rt) * 16 + rc;
    #pragma unroll
    for (int tt = 0; tt < 2; ++tt) {
      const int ta_base = t0 + (w_t * 2 + tt) * 16 + 8 * h;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int ta = ta_base + i;
        if (ta < T) {
          part_lo[(size_t(ks) * T + ta) * 256 + row] = acc[rt][tt][i];
        }
      }
    }
  }
}

// Coalesced 128B-line BM=128 (4 streams x 32 ch = 1 exact Q8_32 block) / BN=64 Q8_32 HC_up + Sigmoid*Hn + Mean + Fused Q8 Quant
template <bool UseHnH = false>
__global__ void __launch_bounds__(256, 2) k_hc_up_mix_prefill_bm128_bn64_hip(
    const void* __restrict__ Wu_v, const void* __restrict__ Wus_v,
    const uint32_t* __restrict__ lo_qx, const float* __restrict__ lo_xsc,
    const float* __restrict__ Hn, const __half* __restrict__ Hn_h,
    float* __restrict__ x_out, __half* __restrict__ x_h_out,
    int32_t* __restrict__ x_qx_out, float* __restrict__ x_xsc_out, int T) {
  __shared__ __align__(16) union {
    struct {
      uint32_t W[128][36];   // 18,432 B: 4 streams x 32 ch x 128 int8 (permuted for uint4 ds_read_b128)
      uint32_t X[64][36];    //  9,216 B: 64 tok x 128 int8 (permuted for uint4 ds_read_b128)
      float    ws[4][128];   //  2,048 B
      float    xsc[4][64];   //  1,024 B (total 30,720 B -> 2 CTAs/WGP)
    } q8;
    float mix[4][32][34];    // 17,408 B: +2 pad -> 0 bank conflicts on both epilogue write & read
  } sm;

  const int num_c = static_cast<int>(gridDim.x);  // 64
  const int num_t = static_cast<int>(gridDim.y);
  const int cta   = static_cast<int>(blockIdx.y) * num_c + static_cast<int>(blockIdx.x);
  const int c_idx = cta / num_t;
  const int t_idx = cta - c_idx * num_t;
  const int c0    = c_idx * 32;  // 0..2016 (128B exact cache line & 1 exact Q8_32 block)
  const int t0    = t_idx * 64;
  if (t0 >= T) return;

  const int tid   = threadIdx.x;
  const int warp  = tid >> 5;
  const int lane  = tid & 31;
  const int w_s   = warp >> 1;  // 0..3 = HC stream s
  const int w_t   = warp & 1;   // 0..1 = tok half (0..31 vs 32..63)
  const int rc    = lane & 15;
  const int h     = lane >> 4;
  const int r_ld  = tid >> 3;   // 0..31
  const int c_i4  = tid & 7;    // 0..7 -> 128B cache line
  const int c_b   = c_i4 >> 1;  // 0..3
  const int c_odd = c_i4 & 1;   // 0..1

  const int4* qx_i4 = reinterpret_cast<const int4*>(lo_qx);
  const int4* Wu_i4 = reinterpret_cast<const int4*>(Wu_v);
  const __half* Wus = static_cast<const __half*>(Wus_v);

  float acc[2][2][8];
  #pragma unroll
  for (int ct = 0; ct < 2; ++ct) {
    #pragma unroll
    for (int tt = 0; tt < 2; ++tt) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) acc[ct][tt][i] = 0.0f;
    }
  }

  int4   w_pf[4];
  int4   x_pf[2];
  uint2  ws_pf  = make_uint2(0u, 0u);
  float4 xsc_pf = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  auto load_up_regs = [&](int bk_cur) {
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int row = p * 2048 + c0 + r_ld;
      w_pf[p] = q4_ldca_i4(Wu_i4 + size_t(row) * 16 + bk_cur * 2 + c_i4);
    }
    if (tid < 128) {
      const int row = (tid >> 5) * 2048 + c0 + (tid & 31);
      ws_pf = *reinterpret_cast<const uint2*>(Wus + size_t(row) * 8 + bk_cur);
    }
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int tl = p * 32 + r_ld;
      const int ta = t0 + tl;
      x_pf[p] = (ta < T) ? q4_ldca_i4(qx_i4 + size_t(ta) * 16 + bk_cur * 2 + c_i4)
                         : make_int4(0, 0, 0, 0);
    }
    if (tid < 64) {
      const int ta = t0 + tid;
      xsc_pf = (ta < T) ? lb_ldca_f4(reinterpret_cast<const float4*>(lo_xsc + size_t(ta) * 8 + bk_cur))
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
  };

  auto store_up_lds = [&]() {
    const int off_lo = c_b * 8 + c_odd * 2;
    const int off_hi = off_lo + 4;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int rl = p * 32 + r_ld;
      *reinterpret_cast<uint2*>(&sm.q8.W[rl][off_lo]) =
          make_uint2(static_cast<uint32_t>(w_pf[p].x), static_cast<uint32_t>(w_pf[p].y));
      *reinterpret_cast<uint2*>(&sm.q8.W[rl][off_hi]) =
          make_uint2(static_cast<uint32_t>(w_pf[p].z), static_cast<uint32_t>(w_pf[p].w));
    }
    if (tid < 128) {
      __half2 h01, h23;
      memcpy(&h01, &ws_pf.x, 4);
      memcpy(&h23, &ws_pf.y, 4);
      const float2 f01 = __half22float2(h01);
      const float2 f23 = __half22float2(h23);
      sm.q8.ws[0][tid] = f01.x;
      sm.q8.ws[1][tid] = f01.y;
      sm.q8.ws[2][tid] = f23.x;
      sm.q8.ws[3][tid] = f23.y;
    }
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int tl = p * 32 + r_ld;
      *reinterpret_cast<uint2*>(&sm.q8.X[tl][off_lo]) =
          make_uint2(static_cast<uint32_t>(x_pf[p].x), static_cast<uint32_t>(x_pf[p].y));
      *reinterpret_cast<uint2*>(&sm.q8.X[tl][off_hi]) =
          make_uint2(static_cast<uint32_t>(x_pf[p].z), static_cast<uint32_t>(x_pf[p].w));
    }
    if (tid < 64) {
      sm.q8.xsc[0][tid] = xsc_pf.x;
      sm.q8.xsc[1][tid] = xsc_pf.y;
      sm.q8.xsc[2][tid] = xsc_pf.z;
      sm.q8.xsc[3][tid] = xsc_pf.w;
    }
  };

  load_up_regs(0);
  store_up_lds();
  __syncthreads();

  #pragma unroll 1
  for (int kh = 0; kh < 2; ++kh) {
    if (kh == 0) load_up_regs(4);

    #pragma unroll 1
    for (int b_loc = 0; b_loc < 4; ++b_loc) {
      const int kb = b_loc * 8 + h * 4;
      yskn_hip::wmma_v2i a0[2], a1[2];
      float4 xs0[2], xs1[2];
      #pragma unroll
      for (int tt = 0; tt < 2; ++tt) {
        const int tl = (w_t * 2 + tt) * 16 + rc;
        const uint4 u = *reinterpret_cast<const uint4*>(&sm.q8.X[tl][kb]);
        a0[tt].x = static_cast<int>(u.x); a0[tt].y = static_cast<int>(u.y);
        a1[tt].x = static_cast<int>(u.z); a1[tt].y = static_cast<int>(u.w);
        const int tb = (w_t * 2 + tt) * 16 + 8 * h;
        xs0[tt] = *reinterpret_cast<const float4*>(&sm.q8.xsc[b_loc][tb + 0]);
        xs1[tt] = *reinterpret_cast<const float4*>(&sm.q8.xsc[b_loc][tb + 4]);
      }
      #pragma unroll
      for (int ct = 0; ct < 2; ++ct) {
        const int rl = w_s * 32 + ct * 16 + rc;
        const uint4 wv = *reinterpret_cast<const uint4*>(&sm.q8.W[rl][kb]);
        yskn_hip::wmma_v2i b0, b1;
        b0.x = static_cast<int>(wv.x); b0.y = static_cast<int>(wv.y);
        b1.x = static_cast<int>(wv.z); b1.y = static_cast<int>(wv.w);
        const float ws = sm.q8.ws[b_loc][rl];
        yskn_hip::wmma_v8i d0 = yskn_hip::wmma_i8_zero();
        yskn_hip::wmma_v8i d1 = yskn_hip::wmma_i8_zero();
        yskn_hip::wmma_s8s8(d0, a0[0], b0);
        yskn_hip::wmma_s8s8(d1, a0[1], b0);
        yskn_hip::wmma_s8s8(d0, a1[0], b1);
        yskn_hip::wmma_s8s8(d1, a1[1], b1);
        acc[ct][0][0] = fmaf(static_cast<float>(d0[0]), ws * xs0[0].x, acc[ct][0][0]);
        acc[ct][0][1] = fmaf(static_cast<float>(d0[1]), ws * xs0[0].y, acc[ct][0][1]);
        acc[ct][0][2] = fmaf(static_cast<float>(d0[2]), ws * xs0[0].z, acc[ct][0][2]);
        acc[ct][0][3] = fmaf(static_cast<float>(d0[3]), ws * xs0[0].w, acc[ct][0][3]);
        acc[ct][0][4] = fmaf(static_cast<float>(d0[4]), ws * xs1[0].x, acc[ct][0][4]);
        acc[ct][0][5] = fmaf(static_cast<float>(d0[5]), ws * xs1[0].y, acc[ct][0][5]);
        acc[ct][0][6] = fmaf(static_cast<float>(d0[6]), ws * xs1[0].z, acc[ct][0][6]);
        acc[ct][0][7] = fmaf(static_cast<float>(d0[7]), ws * xs1[0].w, acc[ct][0][7]);
        acc[ct][1][0] = fmaf(static_cast<float>(d1[0]), ws * xs0[1].x, acc[ct][1][0]);
        acc[ct][1][1] = fmaf(static_cast<float>(d1[1]), ws * xs0[1].y, acc[ct][1][1]);
        acc[ct][1][2] = fmaf(static_cast<float>(d1[2]), ws * xs0[1].z, acc[ct][1][2]);
        acc[ct][1][3] = fmaf(static_cast<float>(d1[3]), ws * xs0[1].w, acc[ct][1][3]);
        acc[ct][1][4] = fmaf(static_cast<float>(d1[4]), ws * xs1[1].x, acc[ct][1][4]);
        acc[ct][1][5] = fmaf(static_cast<float>(d1[5]), ws * xs1[1].y, acc[ct][1][5]);
        acc[ct][1][6] = fmaf(static_cast<float>(d1[6]), ws * xs1[1].z, acc[ct][1][6]);
        acc[ct][1][7] = fmaf(static_cast<float>(d1[7]), ws * xs1[1].w, acc[ct][1][7]);
      }
    }
    __syncthreads();
    if (kh == 0) {
      store_up_lds();
      __syncthreads();
    }
  }

  // 2-pass 32-tok epilogue: 128B-coalesced Hn reads, 128B-coalesced x_out writes, and 0-ULP fused Q8_32 activation quant
  const bool do_q8 = (x_qx_out != nullptr && x_xsc_out != nullptr);
  #pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int tl_base = w_t * 16 + 8 * h;
    const int ta_base = t0 + (w_t * 2 + pass) * 16 + 8 * h;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int ta = ta_base + i;
      if (ta < T) {
        float h0, h1;
        if constexpr (UseHnH) {
          const __half* hp = Hn_h + (size_t(ta) * 4 + w_s) * 2048 + c0;
          h0 = __half2float(__ldg(hp + rc));
          h1 = __half2float(__ldg(hp + 16 + rc));
        } else {
          const float* hp = Hn + (size_t(ta) * 4 + w_s) * 2048 + c0;
          h0 = lb_ldca_f32(hp + rc);
          h1 = lb_ldca_f32(hp + 16 + rc);
        }
        sm.mix[w_s][tl_base + i][rc]      = (1.0f / (1.0f + expf(-acc[0][pass][i]))) * h0;
        sm.mix[w_s][tl_base + i][16 + rc] = (1.0f / (1.0f + expf(-acc[1][pass][i]))) * h1;
      }
    }
    __syncthreads();
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int tl_local = warp + it * 8;  // 0..31
      const int half_w   = tl_local >> 4;  // 0..1 (matches w_t)
      const int sub_off  = tl_local & 15;  // 0..15
      const int ta       = t0 + (half_w * 2 + pass) * 16 + sub_off;
      if (ta < T) {
        const float o = (sm.mix[0][tl_local][lane] + sm.mix[1][tl_local][lane] +
                         sm.mix[2][tl_local][lane] + sm.mix[3][tl_local][lane]) * 0.25f;
        const size_t idx = size_t(ta) * 2048 + c0 + lane;
        x_out[idx] = o;
        if (x_h_out) x_h_out[idx] = __float2half_rn(o);
        if (do_q8) {
          const float am  = lb_warp_max(fabsf(o));
          const float sc  = am * (1.0f / 127.0f);
          const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
          const int qi    = max(-127, min(127, __float2int_rn(o * inv)));
          const uint32_t q0 = uint32_t(qi) & 0xFFu;
          const uint32_t q1 = __shfl_down_sync(0xffffffffu, q0, 1);
          const uint32_t q2 = __shfl_down_sync(0xffffffffu, q0, 2);
          const uint32_t q3 = __shfl_down_sync(0xffffffffu, q0, 3);
          if ((lane & 3) == 0) {
            x_qx_out[(size_t(ta) * 64 + c_idx) * 8 + (lane >> 2)] =
                static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
          }
          if (lane == 0) x_xsc_out[size_t(ta) * 64 + c_idx] = sc;
        }
      }
    }
    if (pass == 0) __syncthreads();
  }
}
#endif

// Fused Split-K=8 HC_down [256, 8192] (NVFP4 FP16-TC or Q8_32 INT8-TC) + HC_inj [4, 8192] (Exact FP32 BF16)
// Grid: dim3(4 + has_inj, (T + 31)/32, 8), Block: 128 (4 warps)
template <int FMT>
#if defined(YSKN_HIP_RDNA4)
__global__ void __launch_bounds__(128, 4) k_hc_down_inj_prefill_sk8(
#else
__global__ void __launch_bounds__(128, 6) k_hc_down_inj_prefill_sk8(
#endif
    const void* __restrict__ Wd_v, const void* __restrict__ Wds_v, const float* __restrict__ Wd_out,
    const uint16_t* __restrict__ W_inj,
    const float* __restrict__ Hn, const __half* __restrict__ Hn_h,
    const uint32_t* __restrict__ Hn_qx, const float* __restrict__ Hn_xsc,
    float* __restrict__ part_lo, float* __restrict__ part_inj, int T) {
  __shared__ union {
#if Q4_HAS_SM80
    uint32_t xh[32][68];   // FMT==0: 32 tok x 128 halfs (+4 pad -> 0 bank conflicts, 8.7 KiB)
#if defined(YSKN_HIP_RDNA4)
    struct {
      uint32_t W[64][34];  // FMT==1: 64 rows x 128 int8 (8704 B, 0 bank conflicts on uint2)
      uint32_t X[32][34];  //         32 tok  x 128 int8 (4352 B, 0 bank conflicts on uint2)
      float    ws[4][64];  //         1024 B
      float    xsc[32][4]; //          512 B (total 14,592 B -> 4 CTAs/WGP!)
    } q8_hip;
#else
    struct {
      uint32_t qx[32][20]; // FMT==1: 32 tok x 64 int8 (+4 pad -> 0 bank conflicts, 2.5 KiB)
      float xsc[32][2];
    } q8;
#endif
#else
    struct {
      __half w[64][40];    // 5120 B (LD=40 halfs, 16B-aligned)
      __half x[32][40];    // 2560 B (total 7.5 KiB LDS)
    } wm;
    float ep[4][256];      // 4096 B
#endif
    struct {
      float x[32][33];     // inj: 32 tok x 32 f32 (+1 pad -> 0 bank conflicts, 4.2 KiB)
      float w[4][32];
    } inj;
  } sm;

  const int bid_x = static_cast<int>(blockIdx.x);
  const int t0    = static_cast<int>(blockIdx.y) * 32;
  const int ks    = static_cast<int>(blockIdx.z);  // 0..7
  const int tid   = threadIdx.x;
  const int warp  = tid >> 5;
  const int lane  = tid & 31;
  if (t0 >= T) return;

  if (bid_x == 4) {
    // 100%-active FP32-exact HC_inj [4, 8192]: warp r owns row r (0..3), lane owns token (0..31)!
    const int k_beg = ks * 1024;
    const int k_end = k_beg + 1024;
    float acc = 0.0f;
    for (int k = k_beg; k < k_end; k += 32) {
      sm.inj.w[warp][lane] = __uint_as_float(uint32_t(__ldg(W_inj + size_t(warp) * 8192 + k + lane)) << 16);
      #pragma unroll
      for (int i = tid; i < 256; i += 128) {
        const int tok = i >> 3;
        const int q   = i & 7;
        const int ta  = t0 + tok;
        const float4 v = (ta < T) ? lb_ldca_f4(reinterpret_cast<const float4*>(Hn + size_t(ta) * 8192 + k) + q)
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        sm.inj.x[tok][q * 4 + 0] = v.x;
        sm.inj.x[tok][q * 4 + 1] = v.y;
        sm.inj.x[tok][q * 4 + 2] = v.z;
        sm.inj.x[tok][q * 4 + 3] = v.w;
      }
      __syncthreads();
      #pragma unroll
      for (int j = 0; j < 32; ++j) {
        acc = fmaf(sm.inj.w[warp][j], sm.inj.x[lane][j], acc);
      }
      __syncthreads();
    }
    if (t0 + lane < T) {
      part_inj[(size_t(ks) * T + t0 + lane) * 4 + warp] = acc;
    }
    return;
  }

#if !Q4_HAS_SM80
  // V100 (sm_70) HMMA.884 & AMD RDNA 3/4 v_wmma_f32_16x16x16_f16 HC_down [256, 8192] Split-K=8 (LDS = 7.5 KiB!)
  const int r_cta  = bid_x * 64;
  const bool has_t1 = (t0 + 16 < T);
  [[maybe_unused]] const float outer = (FMT == 0 && Wd_out) ? __ldg(Wd_out) : 1.0f;
  const int bk_beg = ks * 32;
  const int bk_end = bk_beg + 32;

  Q4WmmaAcc16 acc0, acc1;
  q4_wmma_zero(acc0);
  q4_wmma_zero(acc1);

  for (int bk = bk_beg; bk < bk_end; ++bk) {
    if constexpr (FMT == 0) {
      // Hn_h[32][32 halfs] = 128 uint4 -> 1 uint4 (8 halfs) per thread!
      const uint4* xh_u4 = reinterpret_cast<const uint4*>(Hn_h);
      {
        const int tok = tid >> 2;  // 0..31
        const int q   = tid & 3;   // 0..3 (8 halfs each)
        const int ta  = t0 + tok;
        reinterpret_cast<uint4*>(&sm.wm.x[tok][q * 8])[0] =
            (ta < T) ? lb_ldca_u4(xh_u4 + size_t(ta) * 1024 + bk * 4 + q) : make_uint4(0u, 0u, 0u, 0u);
      }
      // NVFP4 Wd[64][32] = 256 uint32_t -> 2 iters/thread
      const uint32_t* W_u32 = reinterpret_cast<const uint32_t*>(Wd_v);
      const uint16_t* Ws2   = reinterpret_cast<const uint16_t*>(Wds_v);
      #pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx   = tid + it * 128;
        const int row_l = idx >> 2;
        const int q     = idx & 3;
        const int gr    = r_cta + row_l;
        const uint32_t pk = __ldg(W_u32 + size_t(gr) * 1024 + bk * 4 + q);
        const float2 sc = lb_e4m3x2_f2(__ldg(Ws2 + size_t(gr) * 256 + bk));
        const float s = (q < 2) ? sc.x : sc.y;
        __half2* wd = reinterpret_cast<__half2*>(&sm.wm.w[row_l][q * 8]);
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
          const float2 f2 = __half22float2(lb_e2m1x2_to_h2(pk >> (b * 8)));
          wd[b] = q4_f32x2_to_h2(f2.x * s, f2.y * s);
        }
      }
    } else {
      // Q8_32 Hn_qx[32][32 int8] = 256 u32 -> 2 iters/thread
      #pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx   = tid + it * 128;
        const int tok_l = idx >> 3;
        const int k4    = idx & 7;
        const int gt    = t0 + tok_l;
        __half2 h01 = __float2half2_rn(0.0f), h23 = __float2half2_rn(0.0f);
        if (gt < T) {
          const uint32_t pk = lb_ldca_u32(Hn_qx + size_t(gt) * 2048 + bk * 8 + k4);
          const float    xs = lb_ldca_f32(Hn_xsc + size_t(gt) * 256 + bk);
          q4_i8x4_scaled_to_h2x2(pk, xs, h01, h23);
        }
        __half2* dst = reinterpret_cast<__half2*>(&sm.wm.x[tok_l][k4 * 4]);
        dst[0] = h01; dst[1] = h23;
      }
      // Q8_32 Wd[64][32 int8] = 512 u32 -> 4 iters/thread
      const uint32_t* W_u32 = reinterpret_cast<const uint32_t*>(Wd_v);
      const __half*   Ws    = static_cast<const __half*>(Wds_v);
      #pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx   = tid + it * 128;
        const int row_l = idx >> 3;
        const int k4    = idx & 7;
        const int gr    = r_cta + row_l;
        const uint32_t pk = __ldg(W_u32 + size_t(gr) * 2048 + bk * 8 + k4);
        const __half   ws = __ldg(Ws + size_t(gr) * 256 + bk);
        __half2 h01, h23;
        q4_i8x4_hscaled_to_h2x2(pk, ws, h01, h23);
        __half2* dst = reinterpret_cast<__half2*>(&sm.wm.w[row_l][k4 * 4]);
        dst[0] = h01; dst[1] = h23;
      }
    }
    __syncthreads();

    #pragma unroll
    for (int kk = 0; kk < 32; kk += 16) {
      Q4WmmaA16Row fa;
      Q4WmmaB16Col fb0;
      q4_wmma_load_a(fa, &sm.wm.w[warp * 16][kk], 40);
      q4_wmma_load_b_col(fb0, &sm.wm.x[0][kk], 40);
      q4_wmma_mma(acc0, fa, fb0);
      if (has_t1) {
        Q4WmmaB16Col fb1;
        q4_wmma_load_b_col(fb1, &sm.wm.x[16][kk], 40);
        q4_wmma_mma(acc1, fa, fb1);
      }
    }
    __syncthreads();
  }

  q4_wmma_store_row_sync(sm.ep[warp], acc0, 16);
  #pragma unroll
  for (int i = lane; i < 256; i += 32) {
    const int rl = i >> 4;
    const int tl = i & 15;
    const int gr = r_cta + warp * 16 + rl;
    const int gt = t0 + tl;
    if (gt < T) part_lo[(size_t(ks) * T + gt) * 256 + gr] = sm.ep[warp][i] * outer;
  }
  if (has_t1) {
    q4_wmma_lds_fence();
    q4_wmma_store_row_sync(sm.ep[warp], acc1, 16);
    #pragma unroll
    for (int i = lane; i < 256; i += 32) {
      const int rl = i >> 4;
      const int tl = i & 15;
      const int gr = r_cta + warp * 16 + rl;
      const int gt = t0 + 16 + tl;
      if (gt < T) part_lo[(size_t(ks) * T + gt) * 256 + gr] = sm.ep[warp][i] * outer;
    }
  }
#else
  const int gi     = lane >> 2;
  const int tig    = lane & 3;
  const int c0     = 2 * tig;
  const int c1     = c0 + 1;
  const int r_base = (bid_x * 4 + warp) * 16;
  const int r0     = r_base + gi;
  const int r1     = r0 + 8;

  float acc0[4] = {0, 0, 0, 0}, acc1[4] = {0, 0, 0, 0};
  float acc2[4] = {0, 0, 0, 0}, acc3[4] = {0, 0, 0, 0};

  if constexpr (FMT == 0) {
    // NVFP4 down [256, 8192] using pre-converted Hn_h (__half[T, 8192]) + FP16 TC m16n8k16!
    const float outer    = __ldg(Wd_out);
    const uint4* W_u4    = reinterpret_cast<const uint4*>(Wd_v);
    const uint16_t* Ws2  = reinterpret_cast<const uint16_t*>(Wds_v);
    const uint4* wp0     = W_u4 + size_t(r0) * 256;
    const uint4* wp1     = W_u4 + size_t(r1) * 256;
    const uint16_t* sp0  = Ws2 + size_t(r0) * 256;
    const uint16_t* sp1  = Ws2 + size_t(r1) * 256;
    const uint4* xh_u4   = reinterpret_cast<const uint4*>(Hn_h);
    const int sh         = tig * 8;
    const int bk_beg     = ks * 32;
    const int bk_end     = bk_beg + 32;

    for (int bk = bk_beg; bk < bk_end; bk += 4) {
      // Load 32 tok x 128 halfs = 512 uint4 into sm.xh[32][68]
      const int u4_off = bk * 4;  // bk*32 halfs / 8 halfs_per_u4 = bk * 4
      #pragma unroll
      for (int i = tid; i < 512; i += 128) {
        const int tok = i >> 4;
        const int q   = i & 15;
        const int ta  = t0 + tok;
        reinterpret_cast<uint4*>(sm.xh[tok])[q] =
            (ta < T) ? lb_ldca_u4(xh_u4 + size_t(ta) * 1024 + u4_off + q) : make_uint4(0u, 0u, 0u, 0u);
      }
      __syncthreads();

      const uint4 w0_l     = lb_ldl2pf_u4(wp0 + bk + tig);
      const uint4 w1_l     = lb_ldl2pf_u4(wp1 + bk + tig);
      const uint32_t sc0_l = uint32_t(__ldg(sp0 + bk + tig));
      const uint32_t sc1_l = uint32_t(__ldg(sp1 + bk + tig));

      #pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int src = (gi << 2) | s;
        const uint32_t w0x = __shfl_sync(0xffffffffu, w0_l.x, src);
        const uint32_t w0y = __shfl_sync(0xffffffffu, w0_l.y, src);
        const uint32_t w0z = __shfl_sync(0xffffffffu, w0_l.z, src);
        const uint32_t w0w = __shfl_sync(0xffffffffu, w0_l.w, src);
        const uint32_t w1x = __shfl_sync(0xffffffffu, w1_l.x, src);
        const uint32_t w1y = __shfl_sync(0xffffffffu, w1_l.y, src);
        const uint32_t w1z = __shfl_sync(0xffffffffu, w1_l.z, src);
        const uint32_t w1w = __shfl_sync(0xffffffffu, w1_l.w, src);
        const float2 sc0   = lb_e4m3x2_f2(uint16_t(__shfl_sync(0xffffffffu, sc0_l, src)));
        const float2 sc1   = lb_e4m3x2_f2(uint16_t(__shfl_sync(0xffffffffu, sc1_l, src)));
        const int boff     = s * 16;
        {
          const uint32_t a0 = q4_e2m1x2_f16x2_u32(w0x >> sh);
          const uint32_t a1 = q4_e2m1x2_f16x2_u32(w1x >> sh);
          const uint32_t a2 = q4_e2m1x2_f16x2_u32(w0y >> sh);
          const uint32_t a3 = q4_e2m1x2_f16x2_u32(w1y >> sh);
          #pragma unroll
          for (int tg = 0; tg < 4; ++tg) {
            const uint32_t b0 = sm.xh[tg * 8 + gi][boff + tig];
            const uint32_t b1 = sm.xh[tg * 8 + gi][boff + 4 + tig];
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            q4_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            acc0[tg] = fmaf(d0, sc0.x, acc0[tg]); acc1[tg] = fmaf(d1, sc0.x, acc1[tg]);
            acc2[tg] = fmaf(d2, sc1.x, acc2[tg]); acc3[tg] = fmaf(d3, sc1.x, acc3[tg]);
          }
        }
        {
          const uint32_t a0 = q4_e2m1x2_f16x2_u32(w0z >> sh);
          const uint32_t a1 = q4_e2m1x2_f16x2_u32(w1z >> sh);
          const uint32_t a2 = q4_e2m1x2_f16x2_u32(w0w >> sh);
          const uint32_t a3 = q4_e2m1x2_f16x2_u32(w1w >> sh);
          #pragma unroll
          for (int tg = 0; tg < 4; ++tg) {
            const uint32_t b0 = sm.xh[tg * 8 + gi][boff + 8 + tig];
            const uint32_t b1 = sm.xh[tg * 8 + gi][boff + 12 + tig];
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            q4_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            acc0[tg] = fmaf(d0, sc0.y, acc0[tg]); acc1[tg] = fmaf(d1, sc0.y, acc1[tg]);
            acc2[tg] = fmaf(d2, sc1.y, acc2[tg]); acc3[tg] = fmaf(d3, sc1.y, acc3[tg]);
          }
        }
      }
      __syncthreads();
    }
    #pragma unroll
    for (int tg = 0; tg < 4; ++tg) {
      acc0[tg] *= outer; acc1[tg] *= outer; acc2[tg] *= outer; acc3[tg] *= outer;
    }
  } else {
#if defined(YSKN_HIP_RDNA4)
    // Q8_32 down [256, 8192] using 128B-coalesced zero-shuffle native gfx12 wmma_s8s8!
    const int r_cta   = bid_x * 64;
    const int rc      = lane & 15;
    const int h       = lane >> 4;
    const int r_ld    = tid >> 3;
    const int c_i4    = tid & 7;
    const int4* W_i4  = reinterpret_cast<const int4*>(Wd_v);
    const __half* Ws  = static_cast<const __half*>(Wds_v);
    const int4* Qx_i4 = reinterpret_cast<const int4*>(Hn_qx);
    const int bk_beg  = ks * 32;
    const int bk_end  = bk_beg + 32;

    float acc[2][8];
    #pragma unroll
    for (int tt = 0; tt < 2; ++tt) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) acc[tt][i] = 0.0f;
    }

    for (int bk = bk_beg; bk < bk_end; bk += 4) {
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int rl  = p * 16 + r_ld;
        const int row = r_cta + rl;
        const int4 wv = q4_nt_i4_hip(W_i4 + size_t(row) * 512 + bk * 2 + c_i4);
        *reinterpret_cast<uint2*>(&sm.q8_hip.W[rl][c_i4 * 4 + 0]) =
            make_uint2(static_cast<uint32_t>(wv.x), static_cast<uint32_t>(wv.y));
        *reinterpret_cast<uint2*>(&sm.q8_hip.W[rl][c_i4 * 4 + 2]) =
            make_uint2(static_cast<uint32_t>(wv.z), static_cast<uint32_t>(wv.w));
      }
      #pragma unroll
      for (int i = tid; i < 256; i += 128) {
        const int rl  = i >> 2;
        const int b_s = i & 3;
        sm.q8_hip.ws[b_s][rl] = __half2float(__ldg(Ws + size_t(r_cta + rl) * 256 + bk + b_s));
      }
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int tl  = p * 16 + r_ld;
        const int ta  = t0 + tl;
        const int4 xv = (ta < T) ? q4_ldca_i4(Qx_i4 + size_t(ta) * 512 + bk * 2 + c_i4)
                                 : make_int4(0, 0, 0, 0);
        *reinterpret_cast<uint2*>(&sm.q8_hip.X[tl][c_i4 * 4 + 0]) =
            make_uint2(static_cast<uint32_t>(xv.x), static_cast<uint32_t>(xv.y));
        *reinterpret_cast<uint2*>(&sm.q8_hip.X[tl][c_i4 * 4 + 2]) =
            make_uint2(static_cast<uint32_t>(xv.z), static_cast<uint32_t>(xv.w));
      }
      {
        const int tl  = tid >> 2;
        const int b_s = tid & 3;
        const int ta  = t0 + tl;
        sm.q8_hip.xsc[tl][b_s] = (ta < T) ? lb_ldca_f32(Hn_xsc + size_t(ta) * 256 + bk + b_s) : 0.0f;
      }
      __syncthreads();

      const int rl = warp * 16 + rc;
      #pragma unroll
      for (int b = 0; b < 4; ++b) {
        const int kb = b * 8 + h * 2;
        const uint2 w0 = *reinterpret_cast<const uint2*>(&sm.q8_hip.W[rl][kb]);
        const uint2 w1 = *reinterpret_cast<const uint2*>(&sm.q8_hip.W[rl][kb + 4]);
        yskn_hip::wmma_v2i b0, b1;
        b0.x = static_cast<int>(w0.x); b0.y = static_cast<int>(w0.y);
        b1.x = static_cast<int>(w1.x); b1.y = static_cast<int>(w1.y);
        const float ws = sm.q8_hip.ws[b][rl];
        #pragma unroll
        for (int tt = 0; tt < 2; ++tt) {
          const int tl = tt * 16 + rc;
          const uint2 u0 = *reinterpret_cast<const uint2*>(&sm.q8_hip.X[tl][kb]);
          const uint2 u1 = *reinterpret_cast<const uint2*>(&sm.q8_hip.X[tl][kb + 4]);
          yskn_hip::wmma_v2i a0, a1;
          a0.x = static_cast<int>(u0.x); a0.y = static_cast<int>(u0.y);
          a1.x = static_cast<int>(u1.x); a1.y = static_cast<int>(u1.y);
          yskn_hip::wmma_v8i d = yskn_hip::wmma_i8_zero();
          yskn_hip::wmma_s8s8(d, a0, b0);
          yskn_hip::wmma_s8s8(d, a1, b1);
          const int t_base = tt * 16 + 8 * h;
          #pragma unroll
          for (int i = 0; i < 8; ++i) {
            acc[tt][i] = fmaf(static_cast<float>(d[i]), ws * sm.q8_hip.xsc[t_base + i][b], acc[tt][i]);
          }
        }
      }
      __syncthreads();
    }

    const int row = r_cta + warp * 16 + rc;
    #pragma unroll
    for (int tt = 0; tt < 2; ++tt) {
      const int ta_base = t0 + tt * 16 + 8 * h;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int ta = ta_base + i;
        if (ta < T) {
          part_lo[(size_t(ks) * T + ta) * 256 + row] = acc[tt][i];
        }
      }
    }
    return;
#else
    // Q8_32 down [256, 8192] using pre-quantized Hn_qx + Hn_xsc + Native INT8 TC m16n8k32!
    const uint4* W_u4   = reinterpret_cast<const uint4*>(Wd_v);
    const __half* Ws    = static_cast<const __half*>(Wds_v);
    const uint4* wp0    = W_u4 + size_t(r0) * 512;
    const uint4* wp1    = W_u4 + size_t(r1) * 512;
    const __half* sp0   = Ws + size_t(r0) * 256;
    const __half* sp1   = Ws + size_t(r1) * 256;
    const uint4* qx_u4  = reinterpret_cast<const uint4*>(Hn_qx);
    const int bk_beg    = ks * 32;
    const int bk_end    = bk_beg + 32;

    for (int bk = bk_beg; bk < bk_end; bk += 2) {
      // Load 32 tok x 4 uint4 = 128 uint4 -> 1 uint4 per thread!
      {
        const int tok = tid >> 2;
        const int q   = tid & 3;
        const int ta  = t0 + tok;
        reinterpret_cast<uint4*>(sm.q8.qx[tok])[q] =
            (ta < T) ? lb_ldca_u4(qx_u4 + size_t(ta) * 512 + bk * 2 + q) : make_uint4(0u, 0u, 0u, 0u);
      }
      if (tid < 64) {
        const int tok = tid >> 1;
        const int s   = tid & 1;
        const int ta  = t0 + tok;
        sm.q8.xsc[tok][s] = (ta < T) ? lb_ldca_f32(Hn_xsc + size_t(ta) * 256 + bk + s) : 0.0f;
      }
      __syncthreads();

      const uint4 w0_l = lb_ldl2pf_u4(wp0 + bk * 2 + tig);
      const uint4 w1_l = lb_ldl2pf_u4(wp1 + bk * 2 + tig);
      const uint4 tw0  = lb_transpose4x4_u4(w0_l, tig);
      const uint4 tw1  = lb_transpose4x4_u4(w1_l, tig);
      #pragma unroll
      for (int s = 0; s < 2; ++s) {
        const uint32_t v0_lo = (s == 0) ? tw0.x : tw0.z;
        const uint32_t v0_hi = (s == 0) ? tw0.y : tw0.w;
        const uint32_t v1_lo = (s == 0) ? tw1.x : tw1.z;
        const uint32_t v1_hi = (s == 0) ? tw1.y : tw1.w;
        const float ws0 = __half2float(__ldg(sp0 + bk + s));
        const float ws1 = __half2float(__ldg(sp1 + bk + s));
        #pragma unroll
        for (int tg = 0; tg < 4; ++tg) {
          const uint32_t b0 = sm.q8.qx[tg * 8 + gi][s * 8 + tig];
          const uint32_t b1 = sm.q8.qx[tg * 8 + gi][s * 8 + 4 + tig];
          int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
          q4_mma_m16n8k32_s8(d0, d1, d2, d3, v0_lo, v1_lo, v0_hi, v1_hi, b0, b1);
          const float xs0 = sm.q8.xsc[tg * 8 + c0][s];
          const float xs1 = sm.q8.xsc[tg * 8 + c1][s];
          acc0[tg] = fmaf(float(d0), ws0 * xs0, acc0[tg]);
          acc1[tg] = fmaf(float(d1), ws0 * xs1, acc1[tg]);
          acc2[tg] = fmaf(float(d2), ws1 * xs0, acc2[tg]);
          acc3[tg] = fmaf(float(d3), ws1 * xs1, acc3[tg]);
        }
      }
      __syncthreads();
    }
#endif
  }

  #pragma unroll
  for (int tg = 0; tg < 4; ++tg) {
    const int ta = t0 + tg * 8 + c0;
    const int tb = t0 + tg * 8 + c1;
    if (ta < T) {
      part_lo[(size_t(ks) * T + ta) * 256 + r0] = acc0[tg];
      part_lo[(size_t(ks) * T + ta) * 256 + r1] = acc2[tg];
    }
    if (tb < T) {
      part_lo[(size_t(ks) * T + tb) * 256 + r0] = acc1[tg];
      part_lo[(size_t(ks) * T + tb) * 256 + r1] = acc3[tg];
    }
  }
#endif
}

template <bool NeedQ8, int InjSplits = 8>
__global__ void __launch_bounds__(256, 4) k_hc_post_down_inj_sk8(
    const float* __restrict__ part_lo, const float* __restrict__ part_inj,
    float* __restrict__ lo_buf, __half* __restrict__ lo_h_buf,
    int32_t* __restrict__ lo_qx, float* __restrict__ lo_xsc,
    float* __restrict__ inj_out, int T) {
  const int t   = static_cast<int>(blockIdx.y);
  const int tid = threadIdx.x;  // 0..255
  if (t >= T) return;

  float sum = 0.0f;
  #pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    sum += lb_ldca_f32(part_lo + (size_t(ks) * T + t) * 256 + tid);
  }
  const float v   = sum * 0.25f;
  const float act = v / (1.0f + expf(-v));
  if (lo_buf) lo_buf[size_t(t) * 256 + tid] = act;
  if (lo_h_buf) lo_h_buf[size_t(t) * 256 + tid] = __float2half_rn(act);

  if constexpr (NeedQ8) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float am  = lb_warp_max(fabsf(act));
    const float sc  = am * (1.0f / 127.0f);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const int qi    = max(-127, min(127, __float2int_rn(act * inv)));
    const uint32_t q0 = uint32_t(qi) & 0xFFu;
    const uint32_t q1 = __shfl_down_sync(0xffffffffu, q0, 1);
    const uint32_t q2 = __shfl_down_sync(0xffffffffu, q0, 2);
    const uint32_t q3 = __shfl_down_sync(0xffffffffu, q0, 3);
    if ((lane & 3) == 0) {
      lo_qx[size_t(t) * 64 + warp * 8 + (lane >> 2)] =
          static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    }
    if (lane == 0) lo_xsc[size_t(t) * 8 + warp] = sc;
  }

  if (inj_out && tid < 4) {
    float isum = 0.0f;
    #pragma unroll
    for (int ks = 0; ks < InjSplits; ++ks) {
      isum += lb_ldca_f32(part_inj + (size_t(ks) * T + t) * 4 + tid);
    }
    inj_out[size_t(t) * 4 + tid] = 2.0f / (1.0f + expf(-isum * 0.25f));
  }
}

// Fused HC_up [8192, 256] + sigmoid(gate) * Hn + 4-Stream Mean -> x_out[T, 2048] (ZERO 16MB gate buffer!)
//   - FMT == 0 (NVFP4): BN=32, 16.9 KiB SMEM, 2x 64B weight bursts/row, FP16 TC m16n8k16
//   - FMT == 1 (Q8_32): BN=32, 9.7 KiB SMEM, 4x 64B weight bursts/row, INT8 TC m16n8k32 (0 B spills, 6 CTAs/SM!)
template <int FMT>
#if defined(YSKN_HIP_RDNA4)
__global__ void __launch_bounds__(128, 3) k_hc_up_mix_prefill(
#else
__global__ void __launch_bounds__(128, Q4_IS_HIP ? 2 : (FMT == 1 ? 6 : 4)) k_hc_up_mix_prefill(
#endif
    const void* __restrict__ Wu_v, const void* __restrict__ Wus_v, const float* __restrict__ Wu_out,
    const __half* __restrict__ lo_h, const uint32_t* __restrict__ lo_qx, const float* __restrict__ lo_xsc,
    const float* __restrict__ Hn, float* __restrict__ x_out, __half* __restrict__ x_h_out, int T) {
#if !Q4_HAS_SM80
  // V100 (sm_70) HMMA.884 & AMD RDNA 3/4 v_wmma_f32_16x16x16_f16 HC_up+Mix (4 streams x 16 ch, LDS = 12.0 KiB!)
  constexpr int BN = 32;
  __shared__ __align__(16) union {
    struct {
      __half w[64][40];      // 4 streams x 16 ch x 40 halfs = 5120 B
      __half x[32][40];      // 32 tok x 40 halfs = 2560 B
    } wm;
    struct {
      float mix[4][32][16];  // 8192 B
      float ep[4][256];      // 4096 B (total 12.0 KiB LDS)
    } out;
  } sm;

  const int c0     = static_cast<int>(blockIdx.x) * 16;  // 0..2032
  const int t0     = static_cast<int>(blockIdx.y) * BN;
  const int tid    = threadIdx.x;
  const int warp   = tid >> 5;  // 0..3 = HC stream s!
  const int lane   = tid & 31;
  if (t0 >= T) return;

  const bool has_t1 = (t0 + 16 < T);
  [[maybe_unused]] const float outer = (FMT == 0 && Wu_out) ? __ldg(Wu_out) : 1.0f;

  Q4WmmaAcc16 acc0, acc1;
  q4_wmma_zero(acc0);
  q4_wmma_zero(acc1);

  for (int bk = 0; bk < 8; ++bk) {
    if constexpr (FMT == 0) {
      const uint4* lh_u4 = reinterpret_cast<const uint4*>(lo_h);
      {
        const int tok = tid >> 2;
        const int q   = tid & 3;
        const int ta  = t0 + tok;
        reinterpret_cast<uint4*>(&sm.wm.x[tok][q * 8])[0] =
            (ta < T) ? lb_ldca_u4(lh_u4 + size_t(ta) * 32 + bk * 4 + q) : make_uint4(0u, 0u, 0u, 0u);
      }
      const uint32_t* W_u32 = reinterpret_cast<const uint32_t*>(Wu_v);
      const uint16_t* Ws2   = reinterpret_cast<const uint16_t*>(Wus_v);
      #pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx   = tid + it * 128;
        const int row_l = idx >> 2;  // 0..63 -> st = row_l>>4, cl = row_l&15
        const int q     = idx & 3;
        const int gr    = (row_l >> 4) * 2048 + c0 + (row_l & 15);
        const uint32_t pk = __ldg(W_u32 + size_t(gr) * 32 + bk * 4 + q);
        const float2 sc = lb_e4m3x2_f2(__ldg(Ws2 + size_t(gr) * 8 + bk));
        const float s = (q < 2) ? sc.x : sc.y;
        __half2* wd = reinterpret_cast<__half2*>(&sm.wm.w[row_l][q * 8]);
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
          const float2 f2 = __half22float2(lb_e2m1x2_to_h2(pk >> (b * 8)));
          wd[b] = q4_f32x2_to_h2(f2.x * s, f2.y * s);
        }
      }
    } else {
      #pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx   = tid + it * 128;
        const int tok_l = idx >> 3;
        const int k4    = idx & 7;
        const int gt    = t0 + tok_l;
        __half2 h01 = __float2half2_rn(0.0f), h23 = __float2half2_rn(0.0f);
        if (gt < T) {
          const uint32_t pk = lb_ldca_u32(lo_qx + size_t(gt) * 64 + bk * 8 + k4);
          const float    xs = lb_ldca_f32(lo_xsc + size_t(gt) * 8 + bk);
          q4_i8x4_scaled_to_h2x2(pk, xs, h01, h23);
        }
        __half2* dst = reinterpret_cast<__half2*>(&sm.wm.x[tok_l][k4 * 4]);
        dst[0] = h01; dst[1] = h23;
      }
      const uint32_t* W_u32 = reinterpret_cast<const uint32_t*>(Wu_v);
      const __half*   Ws    = static_cast<const __half*>(Wus_v);
      #pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx   = tid + it * 128;
        const int row_l = idx >> 3;
        const int k4    = idx & 7;
        const int gr    = (row_l >> 4) * 2048 + c0 + (row_l & 15);
        const uint32_t pk = __ldg(W_u32 + size_t(gr) * 64 + bk * 8 + k4);
        const __half   ws = __ldg(Ws + size_t(gr) * 8 + bk);
        __half2 h01, h23;
        q4_i8x4_hscaled_to_h2x2(pk, ws, h01, h23);
        __half2* dst = reinterpret_cast<__half2*>(&sm.wm.w[row_l][k4 * 4]);
        dst[0] = h01; dst[1] = h23;
      }
    }
    __syncthreads();

    #pragma unroll
    for (int kk = 0; kk < 32; kk += 16) {
      Q4WmmaA16Row fa;
      Q4WmmaB16Col fb0;
      q4_wmma_load_a(fa, &sm.wm.w[warp * 16][kk], 40);
      q4_wmma_load_b_col(fb0, &sm.wm.x[0][kk], 40);
      q4_wmma_mma(acc0, fa, fb0);
      if (has_t1) {
        Q4WmmaB16Col fb1;
        q4_wmma_load_b_col(fb1, &sm.wm.x[16][kk], 40);
        q4_wmma_mma(acc1, fa, fb1);
      }
    }
    __syncthreads();
  }

  q4_wmma_store_row_sync(sm.out.ep[warp], acc0, 16);
  #pragma unroll
  for (int i = lane; i < 256; i += 32) {
    const int cl = i >> 4;
    const int tl = i & 15;
    const int ta = t0 + tl;
    if (ta < T) {
      const float val = sm.out.ep[warp][i] * outer;
      sm.out.mix[warp][tl][cl] = (1.0f / (1.0f + expf(-val))) *
                                 lb_ldca_f32(Hn + (size_t(ta) * 4 + warp) * 2048 + c0 + cl);
    }
  }
  if (has_t1) {
    q4_wmma_lds_fence();
    q4_wmma_store_row_sync(sm.out.ep[warp], acc1, 16);
    #pragma unroll
    for (int i = lane; i < 256; i += 32) {
      const int cl = i >> 4;
      const int tl = 16 + (i & 15);
      const int ta = t0 + tl;
      if (ta < T) {
        const float val = sm.out.ep[warp][i] * outer;
        sm.out.mix[warp][tl][cl] = (1.0f / (1.0f + expf(-val))) *
                                   lb_ldca_f32(Hn + (size_t(ta) * 4 + warp) * 2048 + c0 + cl);
      }
    }
  }
  __syncthreads();

  #pragma unroll
  for (int i = tid; i < BN * 16; i += 128) {
    const int tl = i >> 4;
    const int cl = i & 15;
    const int ta = t0 + tl;
    if (ta < T) {
      const float o = (sm.out.mix[0][tl][cl] + sm.out.mix[1][tl][cl] +
                       sm.out.mix[2][tl][cl] + sm.out.mix[3][tl][cl]) * 0.25f;
      const size_t idx = size_t(ta) * 2048 + c0 + cl;
      x_out[idx] = o;
      if (x_h_out) x_h_out[idx] = __float2half_rn(o);
    }
  }
#else
  constexpr int BN = 32;
  constexpr int NB = BN / 8;
  __shared__ union {
    uint32_t lo_h[32][132];          // FMT==0: 32 tok x 256 halfs (+4 pad -> 0 bank conflicts, 16.9 KiB)
#if defined(YSKN_HIP_RDNA4)
    struct {
      uint32_t qx[32][66];           // 8448 B: stride 66 u32 -> 0 read bank conflicts on uint2!
      float    xsc[32][8];           // 1024 B
      uint32_t W[64][34];            // 8704 B: 4 streams x 16 ch x 128 int8 -> 0 bank conflicts!
      float    ws[4][64];            // 1024 B (total 19,200 B -> 3 CTAs/WGP!)
    } q8_hip;
#else
    struct {
      uint32_t qx[32][68];           // FMT==1: 32 tok x 256 int8 (+4 pad -> 0 bank conflicts, 8.7 KiB)
      float xsc[32][8];              // 1.0 KiB
    } q8;
#endif
    float mix[4][32][16];            // Epilogue 4-stream reduction (8 KiB)
  } sm;

  const int c0   = static_cast<int>(blockIdx.x) * 16;  // 0..2032
  const int t0   = static_cast<int>(blockIdx.y) * BN;
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;  // 0..3 = HC stream s!
  const int lane = tid & 31;
  const int gi   = lane >> 2;
  const int tig  = lane & 3;
  const int col0 = 2 * tig;
  const int col1 = col0 + 1;
  if (t0 >= T) return;

  const int r0 = warp * 2048 + c0 + gi;
  const int r1 = r0 + 8;

  float acc0[NB], acc1[NB], acc2[NB], acc3[NB];
  #pragma unroll
  for (int tg = 0; tg < NB; ++tg) acc0[tg] = acc1[tg] = acc2[tg] = acc3[tg] = 0.0f;

  if constexpr (FMT == 0) {
    const uint4* lh_u4 = reinterpret_cast<const uint4*>(lo_h);
    #pragma unroll
    for (int i = tid; i < 32 * 32; i += 128) {
      const int tok = i >> 5;
      const int q   = i & 31;
      const int ta  = t0 + tok;
      reinterpret_cast<uint4*>(sm.lo_h[tok])[q] =
          (ta < T) ? lb_ldca_u4(lh_u4 + size_t(ta) * 32 + q) : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    const float outer   = __ldg(Wu_out);
    const uint4* W_u4   = reinterpret_cast<const uint4*>(Wu_v);
    const uint16_t* Ws2 = reinterpret_cast<const uint16_t*>(Wus_v);
    const uint4* wp0    = W_u4 + size_t(r0) * 8;
    const uint4* wp1    = W_u4 + size_t(r1) * 8;
    const uint16_t* sp0 = Ws2 + size_t(r0) * 8;
    const uint16_t* sp1 = Ws2 + size_t(r1) * 8;
    const int sh        = tig * 8;

    #pragma unroll
    for (int bk = 0; bk < 8; bk += 4) {
      const uint4 w0_l     = lb_ldl2pf_u4(wp0 + bk + tig);
      const uint4 w1_l     = lb_ldl2pf_u4(wp1 + bk + tig);
      const uint32_t sc0_l = uint32_t(__ldg(sp0 + bk + tig));
      const uint32_t sc1_l = uint32_t(__ldg(sp1 + bk + tig));
      #pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int src = (gi << 2) | s;
        const uint32_t w0x = __shfl_sync(0xffffffffu, w0_l.x, src);
        const uint32_t w0y = __shfl_sync(0xffffffffu, w0_l.y, src);
        const uint32_t w0z = __shfl_sync(0xffffffffu, w0_l.z, src);
        const uint32_t w0w = __shfl_sync(0xffffffffu, w0_l.w, src);
        const uint32_t w1x = __shfl_sync(0xffffffffu, w1_l.x, src);
        const uint32_t w1y = __shfl_sync(0xffffffffu, w1_l.y, src);
        const uint32_t w1z = __shfl_sync(0xffffffffu, w1_l.z, src);
        const uint32_t w1w = __shfl_sync(0xffffffffu, w1_l.w, src);
        const float2 sc0   = lb_e4m3x2_f2(uint16_t(__shfl_sync(0xffffffffu, sc0_l, src)));
        const float2 sc1   = lb_e4m3x2_f2(uint16_t(__shfl_sync(0xffffffffu, sc1_l, src)));
        const int boff     = (bk + s) * 16;
        {
          const uint32_t a0 = q4_e2m1x2_f16x2_u32(w0x >> sh);
          const uint32_t a1 = q4_e2m1x2_f16x2_u32(w1x >> sh);
          const uint32_t a2 = q4_e2m1x2_f16x2_u32(w0y >> sh);
          const uint32_t a3 = q4_e2m1x2_f16x2_u32(w1y >> sh);
          #pragma unroll
          for (int tg = 0; tg < NB; ++tg) {
            const uint32_t b0 = sm.lo_h[tg * 8 + gi][boff + tig];
            const uint32_t b1 = sm.lo_h[tg * 8 + gi][boff + 4 + tig];
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            q4_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            acc0[tg] = fmaf(d0, sc0.x, acc0[tg]); acc1[tg] = fmaf(d1, sc0.x, acc1[tg]);
            acc2[tg] = fmaf(d2, sc1.x, acc2[tg]); acc3[tg] = fmaf(d3, sc1.x, acc3[tg]);
          }
        }
        {
          const uint32_t a0 = q4_e2m1x2_f16x2_u32(w0z >> sh);
          const uint32_t a1 = q4_e2m1x2_f16x2_u32(w1z >> sh);
          const uint32_t a2 = q4_e2m1x2_f16x2_u32(w0w >> sh);
          const uint32_t a3 = q4_e2m1x2_f16x2_u32(w1w >> sh);
          #pragma unroll
          for (int tg = 0; tg < NB; ++tg) {
            const uint32_t b0 = sm.lo_h[tg * 8 + gi][boff + 8 + tig];
            const uint32_t b1 = sm.lo_h[tg * 8 + gi][boff + 12 + tig];
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            q4_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            acc0[tg] = fmaf(d0, sc0.y, acc0[tg]); acc1[tg] = fmaf(d1, sc0.y, acc1[tg]);
            acc2[tg] = fmaf(d2, sc1.y, acc2[tg]); acc3[tg] = fmaf(d3, sc1.y, acc3[tg]);
          }
        }
      }
    }
    #pragma unroll
    for (int tg = 0; tg < NB; ++tg) {
      acc0[tg] *= outer; acc1[tg] *= outer; acc2[tg] *= outer; acc3[tg] *= outer;
    }
  } else {
#if defined(YSKN_HIP_RDNA4)
    const int rc = lane & 15;
    const int h  = lane >> 4;
    const int4* qx_i4 = reinterpret_cast<const int4*>(lo_qx);
    const int4* Wu_i4 = reinterpret_cast<const int4*>(Wu_v);
    const __half* Wus = static_cast<const __half*>(Wus_v);

    // Load lo_qx[32][256B] into sm.q8_hip.qx[32][66] and lo_xsc[32][8]
    #pragma unroll
    for (int i = tid; i < 32 * 16; i += 128) {
      const int tl = i >> 4;
      const int q  = i & 15;
      const int ta = t0 + tl;
      const int4 xv = (ta < T) ? q4_ldca_i4(qx_i4 + size_t(ta) * 16 + q) : make_int4(0, 0, 0, 0);
      *reinterpret_cast<uint2*>(&sm.q8_hip.qx[tl][q * 4 + 0]) =
          make_uint2(static_cast<uint32_t>(xv.x), static_cast<uint32_t>(xv.y));
      *reinterpret_cast<uint2*>(&sm.q8_hip.qx[tl][q * 4 + 2]) =
          make_uint2(static_cast<uint32_t>(xv.z), static_cast<uint32_t>(xv.w));
    }
    #pragma unroll
    for (int i = tid; i < 32 * 8; i += 128) {
      const int tl = i >> 3;
      const int b  = i & 7;
      const int ta = t0 + tl;
      sm.q8_hip.xsc[tl][b] = (ta < T) ? lb_ldca_f32(lo_xsc + size_t(ta) * 8 + b) : 0.0f;
    }

    float acc_h[2][8];
    #pragma unroll
    for (int tt = 0; tt < 2; ++tt) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) acc_h[tt][i] = 0.0f;
    }

    const int r_ld = tid >> 3;  // 0..15
    const int c_i4 = tid & 7;   // 0..7 -> 128B exact cache line!
    #pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      const int bk = kh * 4;
      // Load all 4 streams x 16 ch x 128B (100% 128B-coalesced NT loads!)
      #pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int rl  = s * 16 + r_ld;
        const int row = s * 2048 + c0 + r_ld;
        const int4 wv = q4_nt_i4_hip(Wu_i4 + size_t(row) * 16 + bk * 2 + c_i4);
        *reinterpret_cast<uint2*>(&sm.q8_hip.W[rl][c_i4 * 4 + 0]) =
            make_uint2(static_cast<uint32_t>(wv.x), static_cast<uint32_t>(wv.y));
        *reinterpret_cast<uint2*>(&sm.q8_hip.W[rl][c_i4 * 4 + 2]) =
            make_uint2(static_cast<uint32_t>(wv.z), static_cast<uint32_t>(wv.w));
      }
      #pragma unroll
      for (int i = tid; i < 256; i += 128) {
        const int rl  = i >> 2;
        const int b_s = i & 3;
        const int row = (rl >> 4) * 2048 + c0 + (rl & 15);
        sm.q8_hip.ws[b_s][rl] = __half2float(__ldg(Wus + size_t(row) * 8 + bk + b_s));
      }
      __syncthreads();

      const int rl = warp * 16 + rc;
      #pragma unroll
      for (int b_loc = 0; b_loc < 4; ++b_loc) {
        const int b    = bk + b_loc;
        const int kb_w = b_loc * 8 + h * 2;
        const int kb_x = b * 8 + h * 2;
        const uint2 w0 = *reinterpret_cast<const uint2*>(&sm.q8_hip.W[rl][kb_w]);
        const uint2 w1 = *reinterpret_cast<const uint2*>(&sm.q8_hip.W[rl][kb_w + 4]);
        yskn_hip::wmma_v2i b0, b1;
        b0.x = static_cast<int>(w0.x); b0.y = static_cast<int>(w0.y);
        b1.x = static_cast<int>(w1.x); b1.y = static_cast<int>(w1.y);
        const float ws = sm.q8_hip.ws[b_loc][rl];
        #pragma unroll
        for (int tt = 0; tt < 2; ++tt) {
          const int tl = tt * 16 + rc;
          const uint2 u0 = *reinterpret_cast<const uint2*>(&sm.q8_hip.qx[tl][kb_x]);
          const uint2 u1 = *reinterpret_cast<const uint2*>(&sm.q8_hip.qx[tl][kb_x + 4]);
          yskn_hip::wmma_v2i a0, a1;
          a0.x = static_cast<int>(u0.x); a0.y = static_cast<int>(u0.y);
          a1.x = static_cast<int>(u1.x); a1.y = static_cast<int>(u1.y);
          yskn_hip::wmma_v8i d = yskn_hip::wmma_i8_zero();
          yskn_hip::wmma_s8s8(d, a0, b0);
          yskn_hip::wmma_s8s8(d, a1, b1);
          const int t_base = tt * 16 + 8 * h;
          #pragma unroll
          for (int i = 0; i < 8; ++i) {
            acc_h[tt][i] = fmaf(static_cast<float>(d[i]), ws * sm.q8_hip.xsc[t_base + i][b], acc_h[tt][i]);
          }
        }
      }
      __syncthreads();
    }

    // Epilogue: 100%-coalesced Hn load + sigmoid mix into sm.mix[4][32][16]
    #pragma unroll
    for (int tt = 0; tt < 2; ++tt) {
      const int tl_base = tt * 16 + 8 * h;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int tl = tl_base + i;
        const int ta = t0 + tl;
        if (ta < T) {
          const float* hp = Hn + (size_t(ta) * 4 + warp) * 2048 + c0;
          sm.mix[warp][tl][rc] = (1.0f / (1.0f + expf(-acc_h[tt][i]))) * lb_ldca_f32(hp + rc);
        }
      }
    }
    __syncthreads();
    #pragma unroll
    for (int i = tid; i < BN * 16; i += 128) {
      const int tl = i >> 4;
      const int cl = i & 15;
      const int ta = t0 + tl;
      if (ta < T) {
        const float o = (sm.mix[0][tl][cl] + sm.mix[1][tl][cl] + sm.mix[2][tl][cl] + sm.mix[3][tl][cl]) * 0.25f;
        const size_t idx = size_t(ta) * 2048 + c0 + cl;
        x_out[idx] = o;
        if (x_h_out) x_h_out[idx] = __float2half_rn(o);
      }
    }
    return;
#else
    const uint4* qx_u4 = reinterpret_cast<const uint4*>(lo_qx);
    #pragma unroll
    for (int i = tid; i < 32 * 16; i += 128) {
      const int tok = i >> 4;
      const int q   = i & 15;
      const int ta  = t0 + tok;
      reinterpret_cast<uint4*>(sm.q8.qx[tok])[q] =
          (ta < T) ? lb_ldca_u4(qx_u4 + size_t(ta) * 16 + q) : make_uint4(0u, 0u, 0u, 0u);
    }
    #pragma unroll
    for (int i = tid; i < 32 * 8; i += 128) {
      const int tok = i >> 3;
      const int b   = i & 7;
      const int ta  = t0 + tok;
      sm.q8.xsc[tok][b] = (ta < T) ? lb_ldca_f32(lo_xsc + size_t(ta) * 8 + b) : 0.0f;
    }
    __syncthreads();

    const uint4* W_u4 = reinterpret_cast<const uint4*>(Wu_v);
    const __half* Ws  = static_cast<const __half*>(Wus_v);
    const uint4* wp0  = W_u4 + size_t(r0) * 16;
    const uint4* wp1  = W_u4 + size_t(r1) * 16;
    const __half* sp0 = Ws + size_t(r0) * 8;
    const __half* sp1 = Ws + size_t(r1) * 8;

#if Q4_HAS_SM80
    #pragma unroll
#else
    #pragma unroll 1
#endif
    for (int bk = 0; bk < 8; bk += 2) {
      const uint4 w0_l = lb_ldl2pf_u4(wp0 + bk * 2 + tig);
      const uint4 w1_l = lb_ldl2pf_u4(wp1 + bk * 2 + tig);
      const uint4 tw0  = lb_transpose4x4_u4(w0_l, tig);
      const uint4 tw1  = lb_transpose4x4_u4(w1_l, tig);
      #pragma unroll
      for (int s = 0; s < 2; ++s) {
        const uint32_t v0_lo = (s == 0) ? tw0.x : tw0.z;
        const uint32_t v0_hi = (s == 0) ? tw0.y : tw0.w;
        const uint32_t v1_lo = (s == 0) ? tw1.x : tw1.z;
        const uint32_t v1_hi = (s == 0) ? tw1.y : tw1.w;
        const int b      = bk + s;
        const float ws0  = __half2float(__ldg(sp0 + b));
        const float ws1  = __half2float(__ldg(sp1 + b));
        #pragma unroll
        for (int tg = 0; tg < NB; ++tg) {
          const uint32_t b0 = sm.q8.qx[tg * 8 + gi][b * 8 + tig];
          const uint32_t b1 = sm.q8.qx[tg * 8 + gi][b * 8 + 4 + tig];
          int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
          q4_mma_m16n8k32_s8(d0, d1, d2, d3, v0_lo, v1_lo, v0_hi, v1_hi, b0, b1);
          const float xs0 = sm.q8.xsc[tg * 8 + col0][b];
          const float xs1 = sm.q8.xsc[tg * 8 + col1][b];
          acc0[tg] = fmaf(float(d0), ws0 * xs0, acc0[tg]);
          acc1[tg] = fmaf(float(d1), ws0 * xs1, acc1[tg]);
          acc2[tg] = fmaf(float(d2), ws1 * xs0, acc2[tg]);
          acc3[tg] = fmaf(float(d3), ws1 * xs1, acc3[tg]);
        }
      }
    }
#endif
  }

  // Wait for all warps to finish reading SMEM input before reusing union for sm.mix!
  __syncthreads();

  #pragma unroll
  for (int tg = 0; tg < NB; ++tg) {
    const int tl0 = tg * 8 + col0;
    const int tl1 = tg * 8 + col1;
    const int ta  = t0 + tl0;
    const int tb  = t0 + tl1;
    if (ta < T) {
      const float* hp = Hn + (size_t(ta) * 4 + warp) * 2048 + c0;
      sm.mix[warp][tl0][gi]     = (1.0f / (1.0f + expf(-acc0[tg]))) * lb_ldca_f32(hp + gi);
      sm.mix[warp][tl0][gi + 8] = (1.0f / (1.0f + expf(-acc2[tg]))) * lb_ldca_f32(hp + gi + 8);
    }
    if (tb < T) {
      const float* hp = Hn + (size_t(tb) * 4 + warp) * 2048 + c0;
      sm.mix[warp][tl1][gi]     = (1.0f / (1.0f + expf(-acc1[tg]))) * lb_ldca_f32(hp + gi);
      sm.mix[warp][tl1][gi + 8] = (1.0f / (1.0f + expf(-acc3[tg]))) * lb_ldca_f32(hp + gi + 8);
    }
  }
  __syncthreads();

  #pragma unroll
  for (int i = tid; i < BN * 16; i += 128) {
    const int tl = i >> 4;
    const int cl = i & 15;
    const int ta = t0 + tl;
    if (ta < T) {
      const float o = (sm.mix[0][tl][cl] + sm.mix[1][tl][cl] + sm.mix[2][tl][cl] + sm.mix[3][tl][cl]) * 0.25f;
      const size_t idx = size_t(ta) * 2048 + c0 + cl;
      x_out[idx] = o;
      if (x_h_out) x_h_out[idx] = __float2half_rn(o);
    }
  }
#endif
}

// High-Occupancy In-CTA Split-K BF16 Tensor Core GEMM for Small-N Prefill (gdn.ab [64,2048] & moe.router [256,2048])!
//   - WM=1, BN=16 -> SK=4, BM=16: gdn.ab launches 128 CTAs (vs 16!), 4.3 KiB SMEM, 8 CTAs/SM
//   - WM=2, BN=16 -> SK=2, BM=32: moe.router launches 256 CTAs (vs 64!), 4.0 KiB SMEM, 8 CTAs/SM
template <int WM, int BN>
__global__ void __launch_bounds__(128, 8) k_linear_bf16_tc_prefill_sk(
    const uint16_t* __restrict__ W, const float* __restrict__ X,
    float* __restrict__ Y, int N, int K, int T, bool add) {
  constexpr int SK     = 4 / WM;
  constexpr int BM     = WM * 16;
  constexpr int NB     = BN / 8;
  constexpr int BK     = SK * 32;
  constexpr int BK_U32 = BK / 2;
  constexpr int BK_F4  = BK / 4;

#if !Q4_HAS_SM80
  // V100 (sm_70) HMMA.884 & AMD RDNA 3/4 v_wmma_f32_16x16x16_f16 (LDS = 6.75..8.5 KiB!)
  constexpr int LD = BK + 8;  // 136 (WM=1) or 72 (WM=2): multiple of 8 halfs, 16B aligned!
  __shared__ __align__(16) union {
    struct {
      __half x[BN][LD];
      __half w[BM][LD];
    } stage;
    float red[SK][BM][BN];
  } sm;
  (void)NB; (void)BK_U32;

  const int tid   = threadIdx.x;
  const int warp  = tid >> 5;
  const int w_m   = warp % WM;
  const int w_k   = warp / WM;
  const int r_cta = static_cast<int>(blockIdx.x) * BM;
  const int t0    = static_cast<int>(blockIdx.y) * BN;
  if (t0 >= T) return;

  const int k_f4_stride = K >> 2;
  const uint2*  W_u2    = reinterpret_cast<const uint2*>(W);
  const float4* X_f4    = reinterpret_cast<const float4*>(X);

  Q4WmmaAcc16 acc;
  q4_wmma_zero(acc);

  for (int k = 0; k < K; k += BK) {
    #pragma unroll
    for (int i = tid; i < BN * BK_F4; i += 128) {
      const int tok = i / BK_F4;
      const int q   = i % BK_F4;
      const int ta  = t0 + tok;
      __half2* xd = reinterpret_cast<__half2*>(&sm.stage.x[tok][q * 4]);
      if (ta < T) {
        const float4 fv = lb_ldca_f4(X_f4 + size_t(ta) * k_f4_stride + (k >> 2) + q);
        xd[0] = q4_f32x2_to_h2(fv.x, fv.y);
        xd[1] = q4_f32x2_to_h2(fv.z, fv.w);
      } else {
        const __half2 z = __float2half2_rn(0.0f);
        xd[0] = z; xd[1] = z;
      }
    }
    #pragma unroll
    for (int i = tid; i < BM * BK_F4; i += 128) {
      const int rl = i / BK_F4;
      const int q  = i % BK_F4;
      const int gr = r_cta + rl;
      __half2* wd = reinterpret_cast<__half2*>(&sm.stage.w[rl][q * 4]);
      if (gr < N) {
        const uint2 pk = __ldg(W_u2 + size_t(gr) * k_f4_stride + (k >> 2) + q);
        wd[0] = q4_bf16x2_to_h2(pk.x);
        wd[1] = q4_bf16x2_to_h2(pk.y);
      } else {
        const __half2 z = __float2half2_rn(0.0f);
        wd[0] = z; wd[1] = z;
      }
    }
    __syncthreads();

    const int k_off = w_k * 32;
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
      q4_wmma_mma_rc_f16(acc, &sm.stage.w[w_m * 16][k_off + s * 16], LD, &sm.stage.x[0][k_off + s * 16], LD);
    }
    __syncthreads();
  }

  nvcuda::wmma::store_matrix_sync(&sm.red[w_k][w_m * 16][0], acc, BN, nvcuda::wmma::mem_row_major);
  __syncthreads();

  #pragma unroll
  for (int i = tid; i < BM * BN; i += 128) {
    const int tl = i / BM;
    const int rl = i % BM;
    const int ta = t0 + tl;
    const int r  = r_cta + rl;
    if (ta < T && r < N) {
      float sum = 0.0f;
      #pragma unroll
      for (int ks = 0; ks < SK; ++ks) sum += sm.red[ks][rl][tl];
      const size_t idx = size_t(ta) * N + r;
      Y[idx] = add ? (Y[idx] + sum) : sum;
    }
  }
#else
  __shared__ __align__(16) union {
    uint32_t x[BN][BK_U32 + 4];
    float red[SK][BM][BN];
  } sm;

  const int tid   = threadIdx.x;
  const int warp  = tid >> 5;
  const int lane  = tid & 31;
  const int gi    = lane >> 2;
  const int tig   = lane & 3;
  const int c0    = 2 * tig;
  const int c1    = c0 + 1;
  const int w_m   = warp % WM;
  const int w_k   = warp / WM;
  const int r_cta = static_cast<int>(blockIdx.x) * BM;
  const int r0    = r_cta + w_m * 16 + gi;
  const int r1    = r0 + 8;
  const bool ok0  = (r0 < N);
  const bool ok1  = (r1 < N);
  const int t0    = static_cast<int>(blockIdx.y) * BN;
  if (t0 >= T) return;

  const int u4_stride   = K >> 3;
  const int k_f4_stride = K >> 2;
  const uint4* W_u4     = reinterpret_cast<const uint4*>(W);
  const uint4* wp0      = ok0 ? (W_u4 + size_t(r0) * u4_stride) : nullptr;
  const uint4* wp1      = ok1 ? (W_u4 + size_t(r1) * u4_stride) : nullptr;
  const float4* X_f4    = reinterpret_cast<const float4*>(X);

  float acc0[NB], acc1[NB], acc2[NB], acc3[NB];
  #pragma unroll
  for (int tg = 0; tg < NB; ++tg) {
    acc0[tg] = acc1[tg] = acc2[tg] = acc3[tg] = 0.0f;
  }

  for (int k = 0; k < K; k += BK) {
    #pragma unroll
    for (int i = tid; i < BN * BK_F4; i += 128) {
      const int tok = i / BK_F4;
      const int q   = i % BK_F4;
      const int ta  = t0 + tok;
      const float4 fv = (ta < T) ? lb_ldca_f4(X_f4 + size_t(ta) * k_f4_stride + (k >> 2) + q)
                                 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      const uint32_t u0 = lb_pack_bf16x2(fv.x, fv.y);
      const uint32_t u1 = lb_pack_bf16x2(fv.z, fv.w);
      reinterpret_cast<uint2*>(sm.x[tok])[q] = make_uint2(u0, u1);
    }
    __syncthreads();

    const int k_w = k + w_k * 32;
    const uint4 w0 = ok0 ? lb_ldl2pf_u4(wp0 + (k_w >> 3) + tig) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 w1 = ok1 ? lb_ldl2pf_u4(wp1 + (k_w >> 3) + tig) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 tw0 = lb_transpose4x4_u4(w0, tig);
    const uint4 tw1 = lb_transpose4x4_u4(w1, tig);

    #pragma unroll
    for (int s = 0; s < 2; ++s) {
      const uint32_t a0 = (s == 0) ? tw0.x : tw0.z;
      const uint32_t a1 = (s == 0) ? tw1.x : tw1.z;
      const uint32_t a2 = (s == 0) ? tw0.y : tw0.w;
      const uint32_t a3 = (s == 0) ? tw1.y : tw1.w;
      const int k_off = w_k * 16 + s * 8;
      #pragma unroll
      for (int tg = 0; tg < NB; ++tg) {
        const uint32_t b0 = sm.x[tg * 8 + gi][k_off + tig];
        const uint32_t b1 = sm.x[tg * 8 + gi][k_off + 4 + tig];
        q4_mma_m16n8k16_bf16(acc0[tg], acc1[tg], acc2[tg], acc3[tg], a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int tg = 0; tg < NB; ++tg) {
    sm.red[w_k][w_m * 16 + gi][tg * 8 + c0]     = acc0[tg];
    sm.red[w_k][w_m * 16 + gi][tg * 8 + c1]     = acc1[tg];
    sm.red[w_k][w_m * 16 + gi + 8][tg * 8 + c0] = acc2[tg];
    sm.red[w_k][w_m * 16 + gi + 8][tg * 8 + c1] = acc3[tg];
  }
  __syncthreads();

  #pragma unroll
  for (int i = tid; i < BM * BN; i += 128) {
    const int tl = i / BM;
    const int rl = i % BM;
    const int ta = t0 + tl;
    const int r  = r_cta + rl;
    if (ta < T && r < N) {
      float sum = 0.0f;
      #pragma unroll
      for (int ks = 0; ks < SK; ++ks) sum += sm.red[ks][rl][tl];
      const size_t idx = size_t(ta) * N + r;
      Y[idx] = add ? (Y[idx] + sum) : sum;
    }
  }
#endif
}

#if defined(YSKN_HIP_RDNA4)
using q4_v4u_hip = uint32_t __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 q4_nt_u4_hip(const uint4* p) {
  const q4_v4u_hip v = __builtin_nontemporal_load(reinterpret_cast<const q4_v4u_hip*>(p));
  return make_uint4(v[0], v[1], v[2], v[3]);
}

// Native gfx12 BF16 WMMA Prefill GEMM for Small-N (gdn.ab [64,2048] & moe.router [256,2048]):
//   - Replaces scalar mma_bf16 emulation with __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12
//   - 256B-coalesced NT W loads + 512B-coalesced X loads + 0-conflict ds_read_b128 LDS tiles
template <int WM, int WN, int SK>
__global__ void __launch_bounds__(WM * WN * SK * 32, 2) k_linear_bf16_wmma_prefill_hip(
    const uint16_t* __restrict__ W, const float* __restrict__ X,
    float* __restrict__ Y, int N, int K, int T, bool add) {
  constexpr int NWARPS     = WM * WN * SK;
  constexpr int THRS       = NWARPS * 32;
  constexpr int BM         = WM * 16;
  constexpr int BN         = WN * 32;
  constexpr int K_STEP_U32 = 64 / SK;

  __shared__ __align__(16) union {
    struct {
      uint32_t w[BM][68];
      uint32_t x[BN][68];
    } tiles;
    float red[SK][BN][BM + 1];
  } sm;

  const int tid   = threadIdx.x;
  const int warp  = tid >> 5;
  const int lane  = tid & 31;
  const int rc    = lane & 15;
  const int hl    = lane >> 4;
  const int w_k   = warp / (WM * WN);
  const int w_mn  = warp % (WM * WN);
  const int w_m   = w_mn / WN;
  const int w_n   = w_mn % WN;
  const int r_cta = static_cast<int>(blockIdx.x) * BM;
  const int t0    = static_cast<int>(blockIdx.y) * BN;
  if (t0 >= T) return;

  const int u4_stride   = K >> 3;
  const int k_f4_stride = K >> 2;
  const uint4*  W_u4    = reinterpret_cast<const uint4*>(W);
  const float4* X_f4    = reinterpret_cast<const float4*>(X);

  yskn_hip::wmma_v8f acc0 = yskn_hip::wmma_f_zero();
  yskn_hip::wmma_v8f acc1 = yskn_hip::wmma_f_zero();

  const int r_w        = w_m * 16 + rc;
  const int t_w0       = w_n * 32 + rc;
  const int t_w1       = t_w0 + 16;
  const int k_u32_base = w_k * K_STEP_U32 + hl * 4;

  #pragma unroll 1
  for (int k = 0; k < K; k += 128) {
    #pragma unroll
    for (int i = tid; i < BM * 16; i += THRS) {
      const int rl = i >> 4;
      const int q  = i & 15;
      const int r  = r_cta + rl;
      const uint4 wv = (r < N) ? q4_nt_u4_hip(W_u4 + size_t(r) * u4_stride + (k >> 3) + q)
                               : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sm.tiles.w[rl][q * 4]) = wv;
    }
    #pragma unroll
    for (int i = tid; i < BN * 32; i += THRS) {
      const int tl = i >> 5;
      const int q  = i & 31;
      const int ta = t0 + tl;
      const float4 fv = (ta < T) ? lb_ldca_f4(X_f4 + size_t(ta) * k_f4_stride + (k >> 2) + q)
                                 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      const __nv_bfloat162 p0 = __floats2bfloat162_rn(fv.x, fv.y);
      const __nv_bfloat162 p1 = __floats2bfloat162_rn(fv.z, fv.w);
      uint32_t u0, u1;
      memcpy(&u0, &p0, 4);
      memcpy(&u1, &p1, 4);
      *reinterpret_cast<uint2*>(&sm.tiles.x[tl][q * 2]) = make_uint2(u0, u1);
    }
    __syncthreads();

    #pragma unroll
    for (int kk = 0; kk < K_STEP_U32; kk += 8) {
      const uint4 a  = *reinterpret_cast<const uint4*>(&sm.tiles.w[r_w][k_u32_base + kk]);
      const uint4 b0 = *reinterpret_cast<const uint4*>(&sm.tiles.x[t_w0][k_u32_base + kk]);
      const uint4 b1 = *reinterpret_cast<const uint4*>(&sm.tiles.x[t_w1][k_u32_base + kk]);
      yskn_hip::wmma_16<false>(acc0, a, b0);
      yskn_hip::wmma_16<false>(acc1, a, b1);
    }
    __syncthreads();
  }

  const int r_d = w_m * 16 + 8 * hl;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    sm.red[w_k][t_w0][r_d + i] = acc0[i];
    sm.red[w_k][t_w1][r_d + i] = acc1[i];
  }
  __syncthreads();

  #pragma unroll
  for (int i = tid; i < BM * BN; i += THRS) {
    const int tl = i / BM;
    const int rl = i % BM;
    const int ta = t0 + tl;
    const int r  = r_cta + rl;
    if (ta < T && r < N) {
      float sum = 0.0f;
      #pragma unroll
      for (int ks = 0; ks < SK; ++ks) sum += sm.red[ks][tl][rl];
      const size_t idx = size_t(ta) * N + r;
      Y[idx] = add ? (Y[idx] + sum) : sum;
    }
  }
}

// 1x-X-Read Cached-W Software-Pipelined Native BF16 WMMA for Small-N Prefill (gdn.ab [64,2048] & moe.router [256,2048]):
//   - BM=64/BK=64 (128 thr, 11.5 KiB LDS) for N<=128, BM=256/BK=32 (256 thr, 21.8 KiB LDS) for N<=256, BN=16
//   - Reads 8 MiB FP32 X EXACTLY ONCE (vs 4x/8x before) and keeps 0.25/1.0 MiB W 100% L2-hot (cached, NOT NT).
//   - Direct register epilogue -> zero sm.red, zero split-K barrier, 0-ULP-like BF16 accuracy
template <int BM, int BK, int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32, (BM == 64) ? 4 : 3)
k_linear_bf16_1x_wmma_prefill_hip(
    const uint16_t* __restrict__ W, const float* __restrict__ X,
    float* __restrict__ Y, int N, int K, int T, bool add) {
  constexpr int THRS       = NWARPS * 32;
  constexpr int RT         = BM / (NWARPS * 16);   // 1 for BM=64, 2 for BM=256
  constexpr int BK_U4_W    = BK / 8;               // 8 for BK=64, 4 for BK=32
  constexpr int BK_F4_X    = BK / 4;               // 16 for BK=64, 8 for BK=32
  constexpr int LDS_LD     = (BK / 2) + 4;         // 36 for BK=64, 20 for BK=32 (0-conflict ds_read_b128)
  constexpr int W_ROWS_LD  = THRS / BK_U4_W;       // 16 for BM=64/BK=64, 64 for BM=256/BK=32
  constexpr int W_ITERS    = BM / W_ROWS_LD;       // 4 for both
  constexpr int X_TOT_F4   = 16 * BK_F4_X;         // 256 for BK=64, 128 for BK=32
  constexpr int X_ITERS    = (X_TOT_F4 + THRS - 1) / THRS;  // 2 for BK=64, 1 for BK=32

  __shared__ __align__(16) uint32_t s_w[BM][LDS_LD];
  __shared__ __align__(16) uint32_t s_x[16][LDS_LD];

  const int r_cta = static_cast<int>(blockIdx.x) * BM;
  const int t0    = static_cast<int>(blockIdx.y) * 16;
  if (t0 >= T || r_cta >= N) return;

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int rc   = lane & 15;
  const int hl   = lane >> 4;

  const int u4_stride   = K >> 3;
  const int k_f4_stride = K >> 2;
  const uint4*  W_u4    = reinterpret_cast<const uint4*>(W);
  const float4* X_f4    = reinterpret_cast<const float4*>(X);

  const int rw_ld = tid / BK_U4_W;
  const int qw_ld = tid % BK_U4_W;

  yskn_hip::wmma_v8f acc[RT];
  #pragma unroll
  for (int rt = 0; rt < RT; ++rt) acc[rt] = yskn_hip::wmma_f_zero();

  uint4  w_pf[W_ITERS];
  float4 x_pf[X_ITERS];

  auto load_tile = [&](int k) {
    const int kw = (k >> 3) + qw_ld;
    #pragma unroll
    for (int p = 0; p < W_ITERS; ++p) {
      const int rl  = p * W_ROWS_LD + rw_ld;
      const int row = r_cta + rl;
      w_pf[p] = (row < N) ? q4_ldca_u4(W_u4 + size_t(row) * u4_stride + kw) : make_uint4(0u, 0u, 0u, 0u);
    }
    #pragma unroll
    for (int p = 0; p < X_ITERS; ++p) {
      const int idx = p * THRS + tid;
      if (idx < X_TOT_F4) {
        const int tl = idx / BK_F4_X;
        const int qx = idx % BK_F4_X;
        const int ta = t0 + tl;
        x_pf[p] = (ta < T) ? lb_ldca_f4(X_f4 + size_t(ta) * k_f4_stride + (k >> 2) + qx)
                           : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
    }
  };

  auto store_tile = [&]() {
    #pragma unroll
    for (int p = 0; p < W_ITERS; ++p) {
      const int rl = p * W_ROWS_LD + rw_ld;
      *reinterpret_cast<uint4*>(&s_w[rl][qw_ld * 4]) = w_pf[p];
    }
    #pragma unroll
    for (int p = 0; p < X_ITERS; ++p) {
      const int idx = p * THRS + tid;
      if (idx < X_TOT_F4) {
        const int tl = idx / BK_F4_X;
        const int qx = idx % BK_F4_X;
        const uint32_t u0 = yskn_hip::f2bf2(x_pf[p].x, x_pf[p].y);
        const uint32_t u1 = yskn_hip::f2bf2(x_pf[p].z, x_pf[p].w);
        *reinterpret_cast<uint2*>(&s_x[tl][qx * 2]) = make_uint2(u0, u1);
      }
    }
  };

  if (K > 0) {
    load_tile(0);
    store_tile();
    __syncthreads();
  }

  #pragma unroll 1
  for (int k = 0; k < K; k += BK) {
    const bool has_next = (k + BK < K);
    if (has_next) {
      load_tile(k + BK);
      __builtin_amdgcn_sched_barrier(0);
    }

    #pragma unroll
    for (int ks = 0; ks < (BK / 16); ++ks) {
      const int koff = ks * 8 + hl * 4;
      const uint4 a = *reinterpret_cast<const uint4*>(&s_x[rc][koff]);
      #pragma unroll
      for (int rt = 0; rt < RT; ++rt) {
        const int rl = (warp * RT + rt) * 16 + rc;
        const uint4 b = *reinterpret_cast<const uint4*>(&s_w[rl][koff]);
        yskn_hip::wmma_16<false>(acc[rt], a, b);
      }
    }

    if (has_next) {
      __syncthreads();
      store_tile();
      __syncthreads();
    }
  }

  const int ta_base = t0 + 8 * hl;
  #pragma unroll
  for (int rt = 0; rt < RT; ++rt) {
    const int row = r_cta + (warp * RT + rt) * 16 + rc;
    if (row < N) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int ta = ta_base + i;
        if (ta < T) {
          const size_t idx = size_t(ta) * N + row;
          Y[idx] = add ? (Y[idx] + acc[rt][i]) : acc[rt][i];
        }
      }
    }
  }
}
#endif

int lb_sm_count() {
  static int cached = 0;
  if (cached <= 0) {
    int dev = 0;
    (void)cudaGetDevice(&dev);
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
      cached = sms;
    } else {
      cached = 170;
    }
  }
  return cached;
}

}  // namespace

void launch_q4_embed_inject_vision(float* d_H, const uint16_t* d_vis_bf16,
                                   const int32_t* d_vis_pos_indices, int n_vis_toks,
                                   int H_dim, cudaStream_t s) {
  if (n_vis_toks <= 0) return;
  k_embed_inject_vision<<<dim3((H_dim + 255) / 256, n_vis_toks), 256, 0, s>>>(
      d_H, d_vis_bf16, d_vis_pos_indices, n_vis_toks, H_dim);
}

void launch_q4_linear_tc_m8(const Q4Weight& w, const float* x, const __half* x_h_opt,
                            const int32_t* qx_opt, const float* xsc_opt,
                            float* y, int T, cudaStream_t s, bool add) {
  if (T >= 2 && T <= 8 && w.dtype == 3 && x_h_opt && (w.cols & 127) == 0) {
    const int ntiles = (w.rows + 15) / 16;
    if (w.rows <= 4096 && (w.cols & 511) == 0) {
      k_linear_tc_m8_fast<0, 4><<<ntiles, 128, 0, s>>>(
          w.data, w.scale, w.outer, reinterpret_cast<const uint32_t*>(x_h_opt), nullptr, y, w.rows, w.cols, T, add);
    } else {
      k_linear_tc_m8_fast<0, 1><<<ntiles, 32, 0, s>>>(
          w.data, w.scale, w.outer, reinterpret_cast<const uint32_t*>(x_h_opt), nullptr, y, w.rows, w.cols, T, add);
    }
    return;
  }
#if defined(YSKN_HIP_RDNA4)
  if (T >= 2 && T <= 16 && w.dtype == 2 && qx_opt && xsc_opt && (w.cols & 63) == 0) {
    if (w.rows < 1024 && (w.cols & 255) == 0) {
      k_linear_tc_m8_fast<1, 4, false><<<w.rows, 128, 0, s>>>(
          w.data, w.scale, nullptr, reinterpret_cast<const uint32_t*>(qx_opt), xsc_opt, y, w.rows, w.cols, T, add);
    } else if (T > 8 && w.cols == 2048 && (w.rows & 15) == 0) {
      const int gdim = (w.rows >= 4096) ? 64 : std::min(w.rows >> 4, 64);
      k_linear_q8_lds_m16_hip<2048, false><<<gdim, 256, 0, s>>>(
          static_cast<const uint32_t*>(w.data), static_cast<const __half*>(w.scale),
          reinterpret_cast<const uint32_t*>(qx_opt), xsc_opt, y, w.rows, w.cols, T, add);
    } else if (T > 8 && w.cols == 512 && (w.rows & 15) == 0) {
      const int gdim = std::min(w.rows >> 4, 128);
      k_linear_q8_lds_m16_hip<512, false><<<gdim, 256, 0, s>>>(
          static_cast<const uint32_t*>(w.data), static_cast<const __half*>(w.scale),
          reinterpret_cast<const uint32_t*>(qx_opt), xsc_opt, y, w.rows, w.cols, T, add);
    } else if (w.cols == 2048 && (w.rows & 15) == 0) {
      const int gdim = (w.rows >= 4096) ? 96 : std::min(w.rows >> 4, 64);
      k_linear_q8_lds_m8_hip<2048, false><<<gdim, 256, 0, s>>>(
          static_cast<const uint32_t*>(w.data), static_cast<const __half*>(w.scale),
          reinterpret_cast<const uint32_t*>(qx_opt), xsc_opt, y, w.rows, w.cols, T, add);
    } else if (w.cols == 512 && (w.rows & 15) == 0) {
      const int gdim = std::min(w.rows >> 4, 64);
      k_linear_q8_lds_m8_hip<512, false><<<gdim, 256, 0, s>>>(
          static_cast<const uint32_t*>(w.data), static_cast<const __half*>(w.scale),
          reinterpret_cast<const uint32_t*>(qx_opt), xsc_opt, y, w.rows, w.cols, T, add);
    } else {
      k_linear_tc_m8_fast<1, 1, false><<<(w.rows + 7) / 8, 256, 0, s>>>(
          w.data, w.scale, nullptr, reinterpret_cast<const uint32_t*>(qx_opt), xsc_opt, y, w.rows, w.cols, T, add);
    }
    return;
  }
  if (T >= 2 && T <= 16 && w.dtype == 1 && w.rows <= 512 && w.cols >= 1024 && (w.cols & 127) == 0) {
    if (T <= 8) {
      k_linear_bf16_m8_hip<8><<<w.rows, 128, 0, s>>>(
          static_cast<const uint16_t*>(w.data), x, y, w.rows, w.cols, T, add);
    } else {
      k_linear_bf16_m8_hip<16><<<w.rows, 128, 0, s>>>(
          static_cast<const uint16_t*>(w.data), x, y, w.rows, w.cols, T, add);
    }
    return;
  }
#else
  if (T >= 2 && T <= 8 && w.dtype == 2 && qx_opt && xsc_opt && (w.cols & 63) == 0) {
    const int ntiles = (w.rows + 15) / 16;
    const bool pdl8 = lb_pdl_enabled(8);
    if (w.rows <= 4096 && (w.cols & 255) == 0) {
      if (pdl8) {
        lb_launch_pdl<8>(dim3(ntiles), dim3(128), 0, s, k_linear_tc_m8_fast<1, 4, true>,
                         w.data, w.scale, static_cast<const float*>(nullptr),
                         reinterpret_cast<const uint32_t*>(qx_opt), xsc_opt, y, w.rows, w.cols, T, add);
      } else {
        k_linear_tc_m8_fast<1, 4, false><<<ntiles, 128, 0, s>>>(
            w.data, w.scale, nullptr, reinterpret_cast<const uint32_t*>(qx_opt), xsc_opt, y, w.rows, w.cols, T, add);
      }
    } else {
      if (pdl8) {
        lb_launch_pdl<8>(dim3(ntiles), dim3(32), 0, s, k_linear_tc_m8_fast<1, 1, true>,
                         w.data, w.scale, static_cast<const float*>(nullptr),
                         reinterpret_cast<const uint32_t*>(qx_opt), xsc_opt, y, w.rows, w.cols, T, add);
      } else {
        k_linear_tc_m8_fast<1, 1, false><<<ntiles, 32, 0, s>>>(
            w.data, w.scale, nullptr, reinterpret_cast<const uint32_t*>(qx_opt), xsc_opt, y, w.rows, w.cols, T, add);
      }
    }
    return;
  }
#endif
  if (T >= 2 && T <= 8 && (w.dtype == 1 || w.dtype == 6) && (w.cols & 31) == 0) {
    const dim3 tc_grid((w.rows + 63) / 64, 1);
    if (w.dtype == 1) {
      k_linear_tc_gemm<2><<<tc_grid, 128, 0, s>>>(w.data, nullptr, nullptr, x, y, w.rows, w.cols, T, add);
    } else {
      k_linear_tc_gemm<3><<<tc_grid, 128, 0, s>>>(w.data, w.scale, nullptr, x, y, w.rows, w.cols, T, add);
    }
    return;
  }
  launch_q4_linear(w, x, x_h_opt, y, T, s, add);
}

void launch_q4_linear_tc_m8_q8_sk2(const Q4Weight& w, const int32_t* qx, const float* xsc,
                                   float* y_part2, int T, cudaStream_t s) {
#if defined(YSKN_HIP_RDNA4)
  if (T > 8 && T <= 16 && w.cols == 4096 && (w.rows & 15) == 0) {
    const dim3 grid(std::min(w.rows >> 4, 32), 2);
    k_linear_q8_lds_m16_hip<2048, true><<<grid, 256, 0, s>>>(
        static_cast<const uint32_t*>(w.data), static_cast<const __half*>(w.scale),
        reinterpret_cast<const uint32_t*>(qx), xsc, y_part2, w.rows, w.cols, T, false);
  } else if (T <= 8 && w.cols == 4096 && (w.rows & 15) == 0) {
    const dim3 grid(std::min(w.rows >> 4, 32), 2);
    k_linear_q8_lds_m8_hip<2048, true><<<grid, 256, 0, s>>>(
        static_cast<const uint32_t*>(w.data), static_cast<const __half*>(w.scale),
        reinterpret_cast<const uint32_t*>(qx), xsc, y_part2, w.rows, w.cols, T, false);
  } else {
    const dim3 grid((w.rows + 7) / 8, 2);
    k_linear_tc_m8_q8_sk2_pdl<false><<<grid, 256, 0, s>>>(
        static_cast<const uint32_t*>(w.data), static_cast<const __half*>(w.scale),
        reinterpret_cast<const uint32_t*>(qx), xsc, y_part2, w.rows, w.cols, T);
  }
#else
  const int ntiles = (w.rows + 15) / 16;
  const dim3 grid(ntiles, 2);
  if (T <= 8 && lb_pdl_enabled(8)) {
    lb_launch_pdl<8>(grid, dim3(128), 0, s, k_linear_tc_m8_q8_sk2_pdl<true>,
                     static_cast<const uint32_t*>(w.data), static_cast<const __half*>(w.scale),
                     reinterpret_cast<const uint32_t*>(qx), xsc, y_part2, w.rows, w.cols, T);
  } else {
    k_linear_tc_m8_q8_sk2_pdl<false><<<grid, 128, 0, s>>>(
        static_cast<const uint32_t*>(w.data), static_cast<const __half*>(w.scale),
        reinterpret_cast<const uint32_t*>(qx), xsc, y_part2, w.rows, w.cols, T);
  }
#endif
}

void launch_q4_lm_head_tc_m8_argmax(const Q4Weight& w, const float* x, const __half* x_h_opt,
                                    const int32_t* qx_opt, const float* xsc_opt,
                                    float* logits_8, float* cta_val_8x1024, int32_t* cta_idx_8x1024,
                                    int32_t* out_toks_8, int T, cudaStream_t s) {
  const int kG = std::max(1, std::min(1024, lb_sm_count() * 6));  // 170 SMs x 6 = 1020 on RTX 5090; scales cleanly on small-SM GPUs
  if (T >= 2 && T <= 8 && w.dtype == 3 && x_h_opt && (w.cols & 127) == 0) {
    k_lm_head_tc_m8_1020<0><<<kG, 128, 0, s>>>(
        w.data, w.scale, w.outer, reinterpret_cast<const uint32_t*>(x_h_opt), nullptr,
        logits_8, cta_val_8x1024, cta_idx_8x1024, w.rows, w.cols, T);
    k_argmax_stage2_1020<false><<<dim3(1, T), 256, 0, s>>>(cta_val_8x1024, cta_idx_8x1024, kG, out_toks_8);
    return;
  }
  if (T >= 2 && T <= 8 && w.dtype == 2 && qx_opt && xsc_opt && (w.cols & 31) == 0) {
    if (w.cols == 2048) {
#if defined(YSKN_HIP_RDNA4)
      constexpr int kG_hip = 96;
      k_lm_head_tc_m8_q8_1020_pdl<false><<<kG_hip, 256, 0, s>>>(
          static_cast<const uint32_t*>(w.data), static_cast<const __half*>(w.scale),
          reinterpret_cast<const uint32_t*>(qx_opt), xsc_opt,
          logits_8, cta_val_8x1024, cta_idx_8x1024, w.rows, T);
      k_argmax_stage2_1020<false><<<dim3(1, T), 256, 0, s>>>(cta_val_8x1024, cta_idx_8x1024, kG_hip, out_toks_8);
#else
      if (lb_pdl_enabled(32)) {
        lb_launch_pdl<32>(dim3(kG), dim3(128), 0, s, k_lm_head_tc_m8_q8_1020_pdl<true>,
                          static_cast<const uint32_t*>(w.data), static_cast<const __half*>(w.scale),
                          reinterpret_cast<const uint32_t*>(qx_opt), xsc_opt,
                          logits_8, cta_val_8x1024, cta_idx_8x1024, w.rows, T);
        lb_launch_pdl<32>(dim3(1, T), dim3(256), 0, s, k_argmax_stage2_1020<true>,
                          cta_val_8x1024, cta_idx_8x1024, kG, out_toks_8);
      } else {
        k_lm_head_tc_m8_q8_1020_pdl<false><<<kG, 128, 0, s>>>(
            static_cast<const uint32_t*>(w.data), static_cast<const __half*>(w.scale),
            reinterpret_cast<const uint32_t*>(qx_opt), xsc_opt,
            logits_8, cta_val_8x1024, cta_idx_8x1024, w.rows, T);
        k_argmax_stage2_1020<false><<<dim3(1, T), 256, 0, s>>>(cta_val_8x1024, cta_idx_8x1024, kG, out_toks_8);
      }
#endif
      return;
    }
    k_lm_head_tc_m8_1020<1><<<kG, 128, 0, s>>>(
        w.data, w.scale, nullptr, reinterpret_cast<const uint32_t*>(qx_opt), xsc_opt,
        logits_8, cta_val_8x1024, cta_idx_8x1024, w.rows, w.cols, T);
    k_argmax_stage2_1020<false><<<dim3(1, T), 256, 0, s>>>(cta_val_8x1024, cta_idx_8x1024, kG, out_toks_8);
    return;
  }
  launch_q4_linear_tc_m8(w, x, x_h_opt, qx_opt, xsc_opt, logits_8, T, s, false);
  launch_q4_argmax_batch(logits_8, w.rows, T, cta_val_8x1024, cta_idx_8x1024, out_toks_8, s);
}

void launch_q4_embed_broadcast(const Q4Weight& emb, const int32_t* d_ids, float* d_H, int T, cudaStream_t s) {
  if (emb.dtype == 10) {
    launch_q4_lnord_embed_broadcast(
        static_cast<const uint32_t*>(emb.data), static_cast<const uint16_t*>(emb.scale),
        emb.lut_f16, emb.sg_in, emb.lnord_k, d_ids, d_H, T, s);
    return;
  }
  const int H = emb.cols;
  const int V = emb.rows;
  const dim3 grid((H + 255) / 256, T);
  const bool pdl8 = (T == 1 && lb_pdl_enabled(8));
  if (emb.dtype == 1) {
    if (pdl8) lb_launch_pdl<8>(grid, dim3(256), 0, s, k_embed_bf16<true>, static_cast<const uint16_t*>(emb.data), d_ids, d_H, 1, H, V);
    else k_embed_bf16<false><<<grid, 256, 0, s>>>(static_cast<const uint16_t*>(emb.data), d_ids, d_H, T, H, V);
  } else if (emb.dtype == 2) {
    if (pdl8) lb_launch_pdl<8>(grid, dim3(256), 0, s, k_embed_q8<true>, static_cast<const int8_t*>(emb.data), static_cast<const __half*>(emb.scale), d_ids, d_H, 1, H, V);
    else k_embed_q8<false><<<grid, 256, 0, s>>>(static_cast<const int8_t*>(emb.data), static_cast<const __half*>(emb.scale), d_ids, d_H, T, H, V);
  } else {
    throw std::runtime_error("Unsupported embed dtype");
  }
}

void launch_q4_quant_q8_prefill(const float* x, int32_t* qx, float* xsc, int T, int K, cudaStream_t s) {
  const int blks = K >> 5;
  k_quant_q8_prefill<<<dim3((blks + 3) / 4, T), 128, 0, s>>>(x, qx, xsc, K);
}

void launch_q4_linear_q8_prepped(const Q4Weight& w, const int32_t* qx, const float* xsc, float* y,
                                 int T, cudaStream_t s, bool add) {
#if defined(YSKN_HIP_RDNA4)
  if (w.rows >= 1024 && w.rows <= 16384 && T >= 128 && (w.cols & 127) == 0) {
    const uint8_t* w_fp8 = nullptr;
    const float*   w_sc  = nullptr;
    uint8_t*       x_fp8 = nullptr;
    float*         x_sc  = nullptr;
    if (q4_get_or_build_fp8_weight(w, s, w_fp8, w_sc) &&
        q4_ensure_fp8_x_scratch(T, w.cols, s, x_fp8, x_sc)) {
      k_q8_to_fp8_preperm_hip<float><<<T, 128, 0, s>>>(
          reinterpret_cast<const uint32_t*>(qx), xsc, x_fp8, x_sc, w.cols);
      const dim3 g((w.rows + 127) / 128, (T + 127) / 128);
      k_linear_fp8_wmma_prefill_hip<<<g, 256, 0, s>>>(
          w_fp8, w_sc, x_fp8, x_sc, y, w.rows, w.cols, T, add);
      return;
    }
  }
  if (w.rows >= 1024 && T >= 128) {
    const dim3 g((w.rows + 63) / 64, (T + 127) / 128);
    k_linear_q8_tc_prefill<128, true><<<g, 256, 0, s>>>(
        static_cast<const uint32_t*>(w.data), static_cast<const __half*>(w.scale),
        nullptr, reinterpret_cast<const uint32_t*>(qx), xsc, y, w.rows, w.cols, T, add);
  } else if (w.rows >= 256 && T >= 64) {
    const dim3 g((w.rows + 63) / 64, (T + 63) / 64);
    k_linear_q8_tc_prefill<64, true><<<g, 128, 0, s>>>(
        static_cast<const uint32_t*>(w.data), static_cast<const __half*>(w.scale),
        nullptr, reinterpret_cast<const uint32_t*>(qx), xsc, y, w.rows, w.cols, T, add);
  } else {
    const dim3 g((w.rows + 63) / 64, (T + 31) / 32);
    k_linear_q8_tc_prefill<32, true><<<g, 128, 0, s>>>(
        static_cast<const uint32_t*>(w.data), static_cast<const __half*>(w.scale),
        nullptr, reinterpret_cast<const uint32_t*>(qx), xsc, y, w.rows, w.cols, T, add);
  }
#else
  if (w.rows >= 2048 && T >= 64) {
    const dim3 g((w.rows + 63) / 64, (T + 63) / 64);
    k_linear_q8_tc_prefill<64, true><<<g, 128, 0, s>>>(
        static_cast<const uint32_t*>(w.data), static_cast<const __half*>(w.scale),
        nullptr, reinterpret_cast<const uint32_t*>(qx), xsc, y, w.rows, w.cols, T, add);
  } else {
    const dim3 g((w.rows + 63) / 64, (T + 31) / 32);
    k_linear_q8_tc_prefill<32, true><<<g, 128, 0, s>>>(
        static_cast<const uint32_t*>(w.data), static_cast<const __half*>(w.scale),
        nullptr, reinterpret_cast<const uint32_t*>(qx), xsc, y, w.rows, w.cols, T, add);
  }
#endif
}

#if defined(YSKN_HIP_RDNA4)
bool q4_rdna4_fp8_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("YSKN_Q4_RDNA4_FP8");
    if (!env || !env[0]) return true;
    return !(std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0 ||
             std::strcmp(env, "FALSE") == 0 || std::strcmp(env, "off") == 0 ||
             std::strcmp(env, "OFF") == 0 || std::strcmp(env, "no") == 0 ||
             std::strcmp(env, "NO") == 0);
  }();
  return enabled;
}

void q4_fp8_cache_release_ptrs(const void* const* ptrs, size_t count, bool free_scratch) {
  std::lock_guard<std::mutex> lk(g_fp8_cache_mu);
  int prev_dev = -1;
  if (cudaGetDevice(&prev_dev) != cudaSuccess) {
    (void)cudaGetLastError();
    prev_dev = -1;
  }
  int active_dev = prev_dev;
  auto switch_dev = [&](int target_dev) {
    if (target_dev >= 0 && target_dev != active_dev) {
      if (cudaSetDevice(target_dev) == cudaSuccess) {
        active_dev = target_dev;
      } else {
        (void)cudaGetLastError();
      }
    }
  };
  struct RestoreDevGuard {
    int prev;
    int& cur;
    ~RestoreDevGuard() {
      if (prev >= 0 && cur != prev) {
        if (cudaSetDevice(prev) != cudaSuccess) (void)cudaGetLastError();
      }
    }
  } restore_guard{prev_dev, active_dev};

  if (free_scratch) {
    for (auto& kv : g_fp8_w_cache) {
      switch_dev(kv.second.dev);
      if (kv.second.w_fp8) (void)cudaFree(kv.second.w_fp8);
      if (kv.second.w_sc)  (void)cudaFree(kv.second.w_sc);
    }
    g_fp8_w_cache.clear();
    for (auto& kv : g_fp8_dev_scratch) {
      switch_dev(kv.first);
      if (kv.second.x_buf)   (void)cudaFree(kv.second.x_buf);
      if (kv.second.xsc_buf) (void)cudaFree(kv.second.xsc_buf);
    }
    g_fp8_dev_scratch.clear();
    return;
  }
  if (!ptrs || count == 0) return;
  if (prev_dev >= 0) {
    for (size_t i = 0; i < count; ++i) {
      auto it = g_fp8_w_cache.find(Q4Fp8CacheKey{prev_dev, ptrs[i]});
      if (it != g_fp8_w_cache.end()) {
        switch_dev(it->second.dev);
        if (it->second.w_fp8) (void)cudaFree(it->second.w_fp8);
        if (it->second.w_sc)  (void)cudaFree(it->second.w_sc);
        g_fp8_w_cache.erase(it);
      }
    }
  } else {
    for (size_t i = 0; i < count; ++i) {
      for (auto it = g_fp8_w_cache.begin(); it != g_fp8_w_cache.end();) {
        if (it->first.ptr == ptrs[i]) {
          switch_dev(it->second.dev);
          if (it->second.w_fp8) (void)cudaFree(it->second.w_fp8);
          if (it->second.w_sc)  (void)cudaFree(it->second.w_sc);
          it = g_fp8_w_cache.erase(it);
        } else {
          ++it;
        }
      }
    }
  }
}

bool q4_fp8_weight_ensure_ready(const Q4Weight& w, cudaStream_t s) {
  if (w.dtype != 2 || w.rows < 1024 || w.rows > 16384 || (w.cols & 127) != 0) return false;
  const uint8_t* w_fp8 = nullptr;
  const float*   w_sc  = nullptr;
  return q4_get_or_build_fp8_weight(w, s, w_fp8, w_sc);
}

bool launch_q4_linear_fp8_f32_hip(const Q4Weight& w, const float* x,
                                  uint8_t* x_fp8_buf, float* x_fp8_sc,
                                  float* y, int T, cudaStream_t s,
                                  bool add, bool fp8_prepped) {
  if (w.dtype != 2 || w.rows < 1024 || w.rows > 16384 || T < 512 || (w.cols & 127) != 0) return false;
  const uint8_t* w_fp8 = nullptr;
  const float*   w_sc  = nullptr;
  if (!q4_get_or_build_fp8_weight(w, s, w_fp8, w_sc)) return false;
  if (!fp8_prepped) {
    if (w.cols == 2048) {
      k_f32_to_fp8_preperm_fixed_hip<2048><<<T, 256, 0, s>>>(x, x_fp8_buf, x_fp8_sc);
    } else if (w.cols == 4096) {
      k_f32_to_fp8_preperm_fixed_hip<4096><<<T, 256, 0, s>>>(x, x_fp8_buf, x_fp8_sc);
    } else {
      k_f32_to_fp8_preperm_gen_hip<<<T, 256, 0, s>>>(x, x_fp8_buf, x_fp8_sc, w.cols);
    }
  }
  const dim3 g((w.rows + 127) / 128, (T + 127) / 128);
  k_linear_fp8_wmma_prefill_hip<<<g, 256, 0, s>>>(w_fp8, w_sc, x_fp8_buf, x_fp8_sc, y, w.rows, w.cols, T, add);
  return true;
}

void launch_q4_shared_swiglu_fp8_hip(const float* gu, uint8_t* x_fp8_out, float* x_fp8_sc_out,
                                     int T, int I, bool contiguous_gu, cudaStream_t s) {
  k_shared_swiglu_fp8_hip<<<T, 128, 0, s>>>(gu, x_fp8_out, x_fp8_sc_out, I, contiguous_gu);
}

bool q4_hc_fp8_ensure_ready(const Q4Weight& down, const Q4Weight& up, cudaStream_t s) {
  if (down.dtype != 2 || up.dtype != 2 ||
      down.rows != 256 || down.cols != 8192 || up.rows != 8192 || up.cols != 256) {
    return false;
  }
  const uint8_t* wd_fp8 = nullptr;
  const float*   wd_sc  = nullptr;
  const uint8_t* wu_fp8 = nullptr;
  const float*   wu_sc  = nullptr;
  return q4_get_or_build_fp8_weight(down, s, wd_fp8, wd_sc) &&
         q4_get_or_build_fp8_weight(up,   s, wu_fp8, wu_sc);
}

void launch_q4_hc_pre_prefill_hdirect_hip(const Q4Weight& down, const Q4Weight& up,
                                          const float* H_in, const float* w1p, const float* r_inv,
                                          const int32_t* Hn_fp8_qx, const float* Hn_fp8_xsc,
                                          const float* inj_part4, float* scratch_f32,
                                          float* x_out, __half* x_h_out, float* inj_out,
                                          int T, cudaStream_t s) {
  const uint8_t* wd_fp8 = nullptr;
  const float*   wd_sc  = nullptr;
  const uint8_t* wu_fp8 = nullptr;
  const float*   wu_sc  = nullptr;
  q4_get_or_build_fp8_weight(down, s, wd_fp8, wd_sc);
  q4_get_or_build_fp8_weight(up,   s, wu_fp8, wu_sc);
  float*   part_lo = scratch_f32;
  int32_t* lo_qx   = reinterpret_cast<int32_t*>(scratch_f32 + size_t(8) * T * 264);
  float*   lo_xsc  = scratch_f32 + size_t(8) * T * 264 + size_t(T) * 64;
  k_hc_down_fp8_sk8_hip<<<dim3(2, (T + 63) / 64, 8), 256, 0, s>>>(
      wd_fp8, wd_sc, reinterpret_cast<const uint8_t*>(Hn_fp8_qx), Hn_fp8_xsc, part_lo, T);
  k_hc_post_down_inj_sk8_fp8_hip<4><<<dim3(1, T), 256, 0, s>>>(
      part_lo, inj_part4, nullptr, lo_qx, lo_xsc, inj_out, T);
  k_hc_up_mix_fp8_hip<false, false, true><<<dim3(64, (T + 63) / 64), 256, 0, s>>>(
      wu_fp8, wu_sc, reinterpret_cast<const uint8_t*>(lo_qx), lo_xsc,
      nullptr, nullptr, x_out, x_h_out, nullptr, nullptr, T, H_in, w1p, r_inv);
}
#endif

void launch_q4_hc_pre_prefill(const Q4Weight& down, const Q4Weight* inj_opt, const Q4Weight& up,
                              const float* Hn, const __half* Hn_h, const int32_t* Hn_qx, const float* Hn_xsc,
                              float* lo_buf, __half* lo_h_buf, float* scratch_f32,
                              float* x_out, __half* x_h_out, float* inj_out, int T, cudaStream_t s,
                              int32_t* x_qx_out, float* x_xsc_out,
                              const float* inj_part4_opt, bool use_hn_h,
                              bool hn_fp8_in) {
  const bool has_inj = (inj_opt != nullptr && inj_opt->dtype == 1 && inj_out != nullptr);
  const uint16_t* w_inj = has_inj ? static_cast<const uint16_t*>(inj_opt->data) : nullptr;
  float* part_lo  = scratch_f32;
  float* part_inj = scratch_f32 + size_t(8) * T * 256;
  const dim3 g_down(4 + (has_inj ? 1 : 0), (T + 31) / 32, 8);
  if (down.dtype == 3) {
    (void)x_qx_out; (void)x_xsc_out; (void)inj_part4_opt; (void)use_hn_h; (void)hn_fp8_in;
    k_hc_down_inj_prefill_sk8<0><<<g_down, 128, 0, s>>>(
        down.data, down.scale, down.outer, w_inj, Hn, Hn_h, nullptr, nullptr, part_lo, part_inj, T);
    k_hc_post_down_inj_sk8<false><<<dim3(1, T), 256, 0, s>>>(
        part_lo, part_inj, lo_buf, lo_h_buf, nullptr, nullptr, has_inj ? inj_out : nullptr, T);
    k_hc_up_mix_prefill<0><<<dim3(128, (T + 31) / 32), 128, 0, s>>>(
        up.data, up.scale, up.outer, lo_h_buf, nullptr, nullptr, Hn, x_out, x_h_out, T);
  } else {
    int32_t* lo_qx = reinterpret_cast<int32_t*>(scratch_f32 + size_t(8) * T * 264);
    float* lo_xsc  = scratch_f32 + size_t(8) * T * 264 + size_t(T) * 64;
#if defined(YSKN_HIP_RDNA4)
    if (T >= 128 && hn_fp8_in && has_inj && inj_part4_opt != nullptr) {
      const uint8_t* wd_fp8 = nullptr;
      const float*   wd_sc  = nullptr;
      const uint8_t* wu_fp8 = nullptr;
      const float*   wu_sc  = nullptr;
      if (q4_get_or_build_fp8_weight(down, s, wd_fp8, wd_sc) &&
          q4_get_or_build_fp8_weight(up,   s, wu_fp8, wu_sc)) {
        k_hc_down_fp8_sk8_hip<<<dim3(2, (T + 63) / 64, 8), 256, 0, s>>>(
            wd_fp8, wd_sc, reinterpret_cast<const uint8_t*>(Hn_qx), Hn_xsc, part_lo, T);
        k_hc_post_down_inj_sk8_fp8_hip<4><<<dim3(1, T), 256, 0, s>>>(
            part_lo, inj_part4_opt, nullptr, lo_qx, lo_xsc, inj_out, T);
        const bool want_q8 = (x_qx_out != nullptr && x_xsc_out != nullptr);
        if (use_hn_h && Hn_h != nullptr) {
          if (want_q8) {
            k_hc_up_mix_fp8_hip<true, true><<<dim3(64, (T + 63) / 64), 256, 0, s>>>(
                wu_fp8, wu_sc, reinterpret_cast<const uint8_t*>(lo_qx), lo_xsc,
                nullptr, Hn_h, x_out, x_h_out, x_qx_out, x_xsc_out, T);
          } else {
            k_hc_up_mix_fp8_hip<true, false><<<dim3(64, (T + 63) / 64), 256, 0, s>>>(
                wu_fp8, wu_sc, reinterpret_cast<const uint8_t*>(lo_qx), lo_xsc,
                nullptr, Hn_h, x_out, x_h_out, nullptr, nullptr, T);
          }
        } else {
          if (want_q8) {
            k_hc_up_mix_fp8_hip<false, true><<<dim3(64, (T + 63) / 64), 256, 0, s>>>(
                wu_fp8, wu_sc, reinterpret_cast<const uint8_t*>(lo_qx), lo_xsc,
                Hn, nullptr, x_out, x_h_out, x_qx_out, x_xsc_out, T);
          } else {
            k_hc_up_mix_fp8_hip<false, false><<<dim3(64, (T + 63) / 64), 256, 0, s>>>(
                wu_fp8, wu_sc, reinterpret_cast<const uint8_t*>(lo_qx), lo_xsc,
                Hn, nullptr, x_out, x_h_out, nullptr, nullptr, T);
          }
        }
        return;
      }
    }
    if (T >= 128) {
      k_hc_down_prefill_sk8_bm128_bn64_hip<<<dim3(2, (T + 63) / 64, 8), 256, 0, s>>>(
          down.data, down.scale, reinterpret_cast<const uint32_t*>(Hn_qx), Hn_xsc, part_lo, T);
      if (has_inj && inj_part4_opt != nullptr) {
        k_hc_post_down_inj_sk8<true, 4><<<dim3(1, T), 256, 0, s>>>(
            part_lo, inj_part4_opt, lo_buf, nullptr, lo_qx, lo_xsc, inj_out, T);
      } else {
        if (has_inj) {
          k_hc_inj_prefill_sk8_hip<<<dim3((T + 31) / 32, 8), 128, 0, s>>>(w_inj, Hn, part_inj, T);
        }
        k_hc_post_down_inj_sk8<true, 8><<<dim3(1, T), 256, 0, s>>>(
            part_lo, part_inj, lo_buf, nullptr, lo_qx, lo_xsc, has_inj ? inj_out : nullptr, T);
      }
      if (use_hn_h && Hn_h != nullptr) {
        k_hc_up_mix_prefill_bm128_bn64_hip<true><<<dim3(64, (T + 63) / 64), 256, 0, s>>>(
            up.data, up.scale, reinterpret_cast<const uint32_t*>(lo_qx), lo_xsc,
            nullptr, Hn_h, x_out, x_h_out, x_qx_out, x_xsc_out, T);
      } else {
        k_hc_up_mix_prefill_bm128_bn64_hip<false><<<dim3(64, (T + 63) / 64), 256, 0, s>>>(
            up.data, up.scale, reinterpret_cast<const uint32_t*>(lo_qx), lo_xsc,
            Hn, nullptr, x_out, x_h_out, x_qx_out, x_xsc_out, T);
      }
    } else {
      k_hc_down_inj_prefill_sk8<1><<<g_down, 128, 0, s>>>(
          down.data, down.scale, nullptr, w_inj, Hn, nullptr,
          reinterpret_cast<const uint32_t*>(Hn_qx), Hn_xsc, part_lo, part_inj, T);
      k_hc_post_down_inj_sk8<true><<<dim3(1, T), 256, 0, s>>>(
          part_lo, part_inj, lo_buf, nullptr, lo_qx, lo_xsc, has_inj ? inj_out : nullptr, T);
      k_hc_up_mix_prefill<1><<<dim3(128, (T + 31) / 32), 128, 0, s>>>(
          up.data, up.scale, nullptr, nullptr, reinterpret_cast<const uint32_t*>(lo_qx), lo_xsc,
          Hn, x_out, x_h_out, T);
    }
#else
    (void)x_qx_out; (void)x_xsc_out; (void)inj_part4_opt; (void)use_hn_h; (void)hn_fp8_in;
    k_hc_down_inj_prefill_sk8<1><<<g_down, 128, 0, s>>>(
        down.data, down.scale, nullptr, w_inj, Hn, nullptr,
        reinterpret_cast<const uint32_t*>(Hn_qx), Hn_xsc, part_lo, part_inj, T);
    k_hc_post_down_inj_sk8<true><<<dim3(1, T), 256, 0, s>>>(
        part_lo, part_inj, lo_buf, nullptr, lo_qx, lo_xsc, has_inj ? inj_out : nullptr, T);
    k_hc_up_mix_prefill<1><<<dim3(128, (T + 31) / 32), 128, 0, s>>>(
        up.data, up.scale, nullptr, nullptr, reinterpret_cast<const uint32_t*>(lo_qx), lo_xsc,
        Hn, x_out, x_h_out, T);
#endif
  }
}

void launch_q4_linear(const Q4Weight& w, const float* x, const __half* x_h_opt, float* y,
                      int T, cudaStream_t s, bool add) {
  if (T >= 16 && (w.cols & 31) == 0) {
    if (w.dtype == 2 && (w.cols & 63) == 0) {
#if defined(YSKN_HIP_RDNA4)
      if (w.rows >= 1024 && T >= 128) {
        const dim3 g((w.rows + 63) / 64, (T + 127) / 128);
        k_linear_q8_tc_prefill<128, false><<<g, 256, 0, s>>>(
            static_cast<const uint32_t*>(w.data), static_cast<const __half*>(w.scale),
            x, nullptr, nullptr, y, w.rows, w.cols, T, add);
      } else if (w.rows >= 256 && T >= 64) {
        const dim3 g((w.rows + 63) / 64, (T + 63) / 64);
        k_linear_q8_tc_prefill<64, false><<<g, 128, 0, s>>>(
            static_cast<const uint32_t*>(w.data), static_cast<const __half*>(w.scale),
            x, nullptr, nullptr, y, w.rows, w.cols, T, add);
      } else {
        const dim3 g((w.rows + 63) / 64, (T + 31) / 32);
        k_linear_q8_tc_prefill<32, false><<<g, 128, 0, s>>>(
            static_cast<const uint32_t*>(w.data), static_cast<const __half*>(w.scale),
            x, nullptr, nullptr, y, w.rows, w.cols, T, add);
      }
#else
      if (w.rows >= 2048 && T >= 64) {
        const dim3 g((w.rows + 63) / 64, (T + 63) / 64);
        k_linear_q8_tc_prefill<64, false><<<g, 128, 0, s>>>(
            static_cast<const uint32_t*>(w.data), static_cast<const __half*>(w.scale),
            x, nullptr, nullptr, y, w.rows, w.cols, T, add);
      } else {
        const dim3 g((w.rows + 63) / 64, (T + 31) / 32);
        k_linear_q8_tc_prefill<32, false><<<g, 128, 0, s>>>(
            static_cast<const uint32_t*>(w.data), static_cast<const __half*>(w.scale),
            x, nullptr, nullptr, y, w.rows, w.cols, T, add);
      }
#endif
      return;
    }
    const dim3 tc_grid((w.rows + 63) / 64, (T + 31) / 32);
    if (w.dtype == 3) {
      k_linear_tc_gemm<0><<<tc_grid, 128, 0, s>>>(w.data, w.scale, w.outer, x, y, w.rows, w.cols, T, add);
      return;
    } else if (w.dtype == 2) {
      k_linear_tc_gemm<1><<<tc_grid, 128, 0, s>>>(w.data, w.scale, nullptr, x, y, w.rows, w.cols, T, add);
      return;
    } else if (w.dtype == 1) {
      if (w.rows <= 256 && (w.cols & 127) == 0) {
#if defined(YSKN_HIP_RDNA4)
        if (T >= 128 && w.rows <= 128) {
          k_linear_bf16_1x_wmma_prefill_hip<64, 64, 4><<<dim3((w.rows + 63) / 64, (T + 15) / 16), 128, 0, s>>>(
              static_cast<const uint16_t*>(w.data), x, y, w.rows, w.cols, T, add);
        } else if (T >= 128) {
          k_linear_bf16_1x_wmma_prefill_hip<256, 32, 8><<<dim3((w.rows + 255) / 256, (T + 15) / 16), 256, 0, s>>>(
              static_cast<const uint16_t*>(w.data), x, y, w.rows, w.cols, T, add);
        } else if (w.rows <= 128) {
          k_linear_bf16_wmma_prefill_hip<1, 1, 4><<<dim3((w.rows + 15) / 16, (T + 31) / 32), 128, 0, s>>>(
              static_cast<const uint16_t*>(w.data), x, y, w.rows, w.cols, T, add);
        } else {
          k_linear_bf16_wmma_prefill_hip<2, 2, 2><<<dim3((w.rows + 31) / 32, (T + 63) / 64), 256, 0, s>>>(
              static_cast<const uint16_t*>(w.data), x, y, w.rows, w.cols, T, add);
        }
#else
        if (w.rows <= 128) {
          k_linear_bf16_tc_prefill_sk<1, 16><<<dim3((w.rows + 15) / 16, (T + 15) / 16), 128, 0, s>>>(
              static_cast<const uint16_t*>(w.data), x, y, w.rows, w.cols, T, add);
        } else {
          k_linear_bf16_tc_prefill_sk<2, 16><<<dim3((w.rows + 31) / 32, (T + 15) / 16), 128, 0, s>>>(
              static_cast<const uint16_t*>(w.data), x, y, w.rows, w.cols, T, add);
        }
#endif
        return;
      }
      k_linear_tc_gemm<2><<<tc_grid, 128, 0, s>>>(w.data, nullptr, nullptr, x, y, w.rows, w.cols, T, add);
      return;
    } else if (w.dtype == 6) {
      k_linear_tc_gemm<3><<<tc_grid, 128, 0, s>>>(w.data, w.scale, nullptr, x, y, w.rows, w.cols, T, add);
      return;
    }
  }
  const bool pdl8 = (T == 1 && lb_pdl_enabled(8));
  if (w.dtype == 1) {
#if defined(YSKN_HIP_RDNA4)
    if (T >= 2 && T <= 8 && w.rows <= 512 && w.cols >= 1024 && (w.cols & 127) == 0) {
      k_linear_bf16_m8_hip<8><<<dim3(w.rows), 128, 0, s>>>(
          static_cast<const uint16_t*>(w.data), x, y, w.rows, w.cols, T, add);
      return;
    }
#endif
    if (w.rows <= 512 && w.cols >= 1024) {
      if (pdl8) {
        lb_launch_pdl<8>(dim3(w.rows, 1), dim3(128), 0, s, k_linear_bf16_pdl<4, true>,
                         static_cast<const uint16_t*>(w.data), x, y, w.rows, w.cols, add);
      } else {
        k_linear_bf16_pdl<4, false><<<dim3(w.rows, T), 128, 0, s>>>(
            static_cast<const uint16_t*>(w.data), x, y, w.rows, w.cols, add);
      }
    } else {
      if (pdl8) {
        lb_launch_pdl<8>(dim3((w.rows + 3) / 4, 1), dim3(128), 0, s, k_linear_bf16_pdl<1, true>,
                         static_cast<const uint16_t*>(w.data), x, y, w.rows, w.cols, add);
      } else {
        k_linear_bf16_pdl<1, false><<<dim3((w.rows + 3) / 4, T), 128, 0, s>>>(
            static_cast<const uint16_t*>(w.data), x, y, w.rows, w.cols, add);
      }
    }
  } else if (w.dtype == 2) {
    const int8_t* wq = static_cast<const int8_t*>(w.data);
    const __half* ws = static_cast<const __half*>(w.scale);
    if (T >= 2) {
      if (w.cols <= 4096) {
        const size_t smem = size_t(8) * w.cols + size_t(8) * (w.cols / 32) * sizeof(float);
        k_linear_q8_batch<8><<<dim3((w.rows + 7) / 8, (T + 7) / 8), 256, smem, s>>>(wq, ws, x, y, w.rows, w.cols, T, add);
      } else if (w.cols <= 8192) {
        const size_t smem = size_t(4) * w.cols + size_t(4) * (w.cols / 32) * sizeof(float);
        k_linear_q8_batch<4><<<dim3((w.rows + 7) / 8, (T + 3) / 4), 256, smem, s>>>(wq, ws, x, y, w.rows, w.cols, T, add);
      } else {
        const size_t smem = size_t(2) * w.cols + size_t(2) * (w.cols / 32) * sizeof(float);
        k_linear_q8_batch<2><<<dim3((w.rows + 7) / 8, (T + 1) / 2), 256, smem, s>>>(wq, ws, x, y, w.rows, w.cols, T, add);
      }
    } else {
      const size_t smem = size_t(w.cols) + size_t(w.cols / 32) * sizeof(float);
      if (w.rows >= 4096) {
        if (pdl8) lb_launch_pdl<8>(dim3((w.rows + 15) / 16, 1), dim3(256), smem, s, k_linear_q8_32_dp4a_pdl<1, 2, true>, wq, ws, x, y, w.rows, w.cols, add);
        else k_linear_q8_32_dp4a_pdl<1, 2, false><<<dim3((w.rows + 15) / 16, 1), 256, smem, s>>>(wq, ws, x, y, w.rows, w.cols, add);
      } else if (w.rows <= 512 && w.cols >= 4096) {
        if (pdl8) lb_launch_pdl<8>(dim3((w.rows + 1) / 2, 1), dim3(256), smem, s, k_linear_q8_32_dp4a_pdl<4, 1, true>, wq, ws, x, y, w.rows, w.cols, add);
        else k_linear_q8_32_dp4a_pdl<4, 1, false><<<dim3((w.rows + 1) / 2, 1), 256, smem, s>>>(wq, ws, x, y, w.rows, w.cols, add);
      } else if (w.rows <= 512 && w.cols >= 2048) {
        if (pdl8) lb_launch_pdl<8>(dim3((w.rows + 3) / 4, 1), dim3(256), smem, s, k_linear_q8_32_dp4a_pdl<2, 1, true>, wq, ws, x, y, w.rows, w.cols, add);
        else k_linear_q8_32_dp4a_pdl<2, 1, false><<<dim3((w.rows + 3) / 4, 1), 256, smem, s>>>(wq, ws, x, y, w.rows, w.cols, add);
      } else {
        if (pdl8) lb_launch_pdl<8>(dim3((w.rows + 7) / 8, 1), dim3(256), smem, s, k_linear_q8_32_dp4a_pdl<1, 1, true>, wq, ws, x, y, w.rows, w.cols, add);
        else k_linear_q8_32_dp4a_pdl<1, 1, false><<<dim3((w.rows + 7) / 8, 1), 256, smem, s>>>(wq, ws, x, y, w.rows, w.cols, add);
      }
    }
  } else if (w.dtype == 3) {
    if (x_h_opt) {
      const __half2* xh2 = reinterpret_cast<const __half2*>(x_h_opt);
      const uint8_t* wd = static_cast<const uint8_t*>(w.data);
      const uint8_t* ws = static_cast<const uint8_t*>(w.scale);
      if (T >= 2) {
        k_linear_nvfp4_batch8<<<dim3((w.rows + 3) / 4, (T + 7) / 8), 128, 0, s>>>(
            wd, ws, w.outer, xh2, y, w.rows, w.cols, T, add);
      } else if (w.rows >= 4096) {
        if (pdl8) lb_launch_pdl<8>(dim3((w.rows + 7) / 8, 1), dim3(128), 0, s, k_linear_nvfp4_direct_pdl<2, true>, wd, ws, w.outer, xh2, y, w.rows, w.cols, add);
        else k_linear_nvfp4_direct_pdl<2, false><<<dim3((w.rows + 7) / 8, 1), 128, 0, s>>>(wd, ws, w.outer, xh2, y, w.rows, w.cols, add);
      } else if (w.cols == 4096 && (w.rows & 1) == 0) {
        if (pdl8) lb_launch_pdl<8>(dim3(w.rows / 2, 1), dim3(128), 0, s, k_linear_nvfp4_k4096_p2_pdl<true>, wd, ws, w.outer, xh2, y, w.rows, add);
        else k_linear_nvfp4_k4096_p2_pdl<false><<<dim3(w.rows / 2, 1), 128, 0, s>>>(wd, ws, w.outer, xh2, y, w.rows, add);
      } else {
        if (pdl8) lb_launch_pdl<8>(dim3((w.rows + 3) / 4, 1), dim3(128), 0, s, k_linear_nvfp4_direct_pdl<1, true>, wd, ws, w.outer, xh2, y, w.rows, w.cols, add);
        else k_linear_nvfp4_direct_pdl<1, false><<<dim3((w.rows + 3) / 4, 1), 128, 0, s>>>(wd, ws, w.outer, xh2, y, w.rows, w.cols, add);
      }
    } else {
      const size_t smem = size_t(w.cols) * sizeof(__half);
      k_linear_nvfp4_f32in<<<dim3((w.rows + 7) / 8, T), 256, smem, s>>>(
          static_cast<const uint8_t*>(w.data), static_cast<const uint8_t*>(w.scale), w.outer, x, y, w.rows, w.cols, add);
    }
  } else {
    throw std::runtime_error("Unsupported linear dtype");
  }
}

void launch_q4_gdn_qkvz_ab(const Q4Weight& qkvz, const Q4Weight& ab_bf16,
                           const float* x, const __half* x_h,
                           float* qkvz_out, float* ab_out, int T, cudaStream_t s) {
  if (T == 1 && qkvz.dtype == 3 && ab_bf16.dtype == 1 && x_h && qkvz.rows == 12288 && qkvz.cols == 2048 && ab_bf16.rows == 64) {
    const int gq = 12288 / 8;  // 1536
    if (lb_pdl_enabled(8)) {
      lb_launch_pdl<8>(dim3(gq + 32, 1), dim3(128), 0, s, k_gdn_qkvz_ab_nvfp4_pdl<true>,
                       static_cast<const uint8_t*>(qkvz.data), static_cast<const uint8_t*>(qkvz.scale), qkvz.outer,
                       static_cast<const uint16_t*>(ab_bf16.data), x, reinterpret_cast<const __half2*>(x_h),
                       qkvz_out, ab_out, gq);
    } else {
      k_gdn_qkvz_ab_nvfp4_pdl<false><<<dim3(gq + 32, 1), 128, 0, s>>>(
          static_cast<const uint8_t*>(qkvz.data), static_cast<const uint8_t*>(qkvz.scale), qkvz.outer,
          static_cast<const uint16_t*>(ab_bf16.data), x, reinterpret_cast<const __half2*>(x_h),
          qkvz_out, ab_out, gq);
    }
  } else {
    launch_q4_linear(qkvz, x, x_h, qkvz_out, T, s);
    launch_q4_linear(ab_bf16, x, x_h, ab_out, T, s);
  }
}

void launch_q4_moe_router_route(const Q4Weight& router_bf16, const float* x, const float* sh_gate_w_opt,
                                float* rlog_buf, uint32_t* d_eid, float* d_ew8, float* d_sh_g_opt,
                                int T, int E, int K_top, int H, cudaStream_t s,
                                const int8_t* sg_in_opt, int8_t* d_qx_out, float* d_al_out,
                                int32_t* d_gcount_opt, int32_t* d_gexp_opt,
                                int32_t* d_goff_opt, int32_t* d_gpairs_opt,
                                uint32_t* d_arrived_opt) {
#if defined(YSKN_HIP_RDNA4)
  if (router_bf16.dtype == 1 && E == 256 && K_top == 8 && H == 2048 && T == 1 && d_arrived_opt != nullptr) {
    const bool has_sh = (sh_gate_w_opt != nullptr && d_sh_g_opt != nullptr);
    const bool do_rot = (sg_in_opt != nullptr && d_qx_out != nullptr && d_al_out != nullptr);
    const int gx = (has_sh || do_rot) ? 65 : 64;
    k_moe_router_route_m1_hip<<<dim3(gx), dim3(256), 0, s>>>(
        static_cast<const uint16_t*>(router_bf16.data), x, sh_gate_w_opt, rlog_buf,
        d_eid, d_ew8, d_sh_g_opt, sg_in_opt, d_qx_out, d_al_out, d_arrived_opt);
    return;
  }
#else
  (void)d_arrived_opt;
#endif
#if defined(YSKN_HIP_RDNA4)
  const bool use_tc_m8_router =
      (router_bf16.dtype == 1 && E == 256 && K_top == 8 && H == 2048 &&
       ((T >= 2 && T <= 8) || (T <= 16 && d_gcount_opt != nullptr && d_gexp_opt != nullptr &&
                               d_goff_opt != nullptr && d_gpairs_opt != nullptr)));
  if (use_tc_m8_router) {
#else
  if (router_bf16.dtype == 1 && E == 256 && K_top == 8 && H == 2048 && T >= 2 && T <= 8) {
#endif
    const bool has_sh = (sh_gate_w_opt != nullptr && d_sh_g_opt != nullptr);
    const bool do_rot = (sg_in_opt != nullptr && d_qx_out != nullptr && d_al_out != nullptr);
    const bool do_grp = (d_gcount_opt != nullptr && d_gexp_opt != nullptr &&
                         d_goff_opt != nullptr && d_gpairs_opt != nullptr);
    constexpr int SK = 4;  // Bit-exact v0.6.4 FP32 reduction order (0 ULP drift, 64/64 parity & exact tau across P1-P4!)
    const int n_sh = has_sh ? T : 0;
    const int n_ctas = 16 * SK + n_sh + (do_rot ? T : 0);
    if (lb_pdl_enabled(8)) {
      lb_launch_pdl<8>(dim3(n_ctas), dim3(128), 0, s, k_moe_router_bf16_tc_m8_pdl<SK, true>,
                       static_cast<const uint16_t*>(router_bf16.data), x, sh_gate_w_opt, rlog_buf, d_sh_g_opt,
                       sg_in_opt, d_qx_out, d_al_out, T, n_sh);
      if (do_grp) {
        lb_launch_pdl<8>(dim3(1), dim3(256), 0, s, k_moe_route_and_group_m8_pdl<SK, true, true>,
                         rlog_buf, d_eid, d_ew8, T,
                         d_gcount_opt, d_gexp_opt, d_goff_opt, d_gpairs_opt);
      } else {
        lb_launch_pdl<8>(dim3(1), dim3(256), 0, s, k_moe_route_and_group_m8_pdl<SK, false, true>,
                         rlog_buf, d_eid, d_ew8, T,
                         static_cast<int32_t*>(nullptr), static_cast<int32_t*>(nullptr),
                         static_cast<int32_t*>(nullptr), static_cast<int32_t*>(nullptr));
      }
    } else {
#if defined(YSKN_HIP_RDNA4)
      if (T <= 8) {
        k_moe_router_bf16_tc_m8_pdl<SK, false, 8><<<n_ctas, 128, 0, s>>>(
            static_cast<const uint16_t*>(router_bf16.data), x, sh_gate_w_opt, rlog_buf, d_sh_g_opt,
            sg_in_opt, d_qx_out, d_al_out, T, n_sh);
      } else {
        k_moe_router_bf16_tc_m8_pdl<SK, false, 16><<<n_ctas, 128, 0, s>>>(
            static_cast<const uint16_t*>(router_bf16.data), x, sh_gate_w_opt, rlog_buf, d_sh_g_opt,
            sg_in_opt, d_qx_out, d_al_out, T, n_sh);
      }
#else
      k_moe_router_bf16_tc_m8_pdl<SK, false><<<n_ctas, 128, 0, s>>>(
          static_cast<const uint16_t*>(router_bf16.data), x, sh_gate_w_opt, rlog_buf, d_sh_g_opt,
          sg_in_opt, d_qx_out, d_al_out, T, n_sh);
#endif
      if (do_grp) {
        k_moe_route_and_group_m8_pdl<SK, true, false><<<1, 256, 0, s>>>(
            rlog_buf, d_eid, d_ew8, T, d_gcount_opt, d_gexp_opt, d_goff_opt, d_gpairs_opt);
      } else {
        k_moe_route_and_group_m8_pdl<SK, false, false><<<1, 256, 0, s>>>(
            rlog_buf, d_eid, d_ew8, T, nullptr, nullptr, nullptr, nullptr);
      }
    }
    return;
  }
  if (router_bf16.dtype == 1 && E == 256 && K_top == 8 && H == 2048 && T < 16) {
    const bool do_rot = (sg_in_opt != nullptr && d_qx_out != nullptr && d_al_out != nullptr &&
                         sh_gate_w_opt != nullptr && d_sh_g_opt != nullptr);
    const int gx = do_rot ? 258 : (256 + ((sh_gate_w_opt && d_sh_g_opt) ? 1 : 0));
    if (T == 1 && lb_pdl_enabled(8)) {
      lb_launch_pdl<8>(dim3(gx, 1), dim3(128), 0, s, k_moe_router_shgate_pdl<true>,
                       static_cast<const uint16_t*>(router_bf16.data), x, sh_gate_w_opt, rlog_buf, d_sh_g_opt,
                       sg_in_opt, d_qx_out, d_al_out);
      lb_launch_pdl<8>(dim3(1), dim3(32), 0, s, k_moe_route_256_warp_pdl<true>, rlog_buf, d_eid, d_ew8);
    } else {
      k_moe_router_shgate_pdl<false><<<dim3(gx, T), 128, 0, s>>>(
          static_cast<const uint16_t*>(router_bf16.data), x, sh_gate_w_opt, rlog_buf, d_sh_g_opt,
          sg_in_opt, d_qx_out, d_al_out);
      k_moe_route_256_warp_pdl<false><<<T, 32, 0, s>>>(rlog_buf, d_eid, d_ew8);
    }
    return;
  }
  launch_q4_linear(router_bf16, x, nullptr, rlog_buf, T, s);
  launch_q4_moe_route_shgate(rlog_buf, x, sh_gate_w_opt, d_eid, d_ew8, d_sh_g_opt, T, E, K_top, H, s);
}

void launch_q4_moe_route_shgate(const float* router_logits, const float* x, const float* sh_gate_w,
                                uint32_t* d_eid, float* d_ew8, float* d_sh_g_opt,
                                int T, int E, int K_top, int H, cudaStream_t s) {
  if (T == 1 && lb_pdl_enabled(8)) {
    lb_launch_pdl<8>(dim3(1), dim3(256), 0, s, k_moe_route_256_shgate_pdl<true>,
                     router_logits, x, sh_gate_w, d_eid, d_ew8, d_sh_g_opt, E, K_top, H);
  } else {
    k_moe_route_256_shgate_pdl<false><<<T, 256, 0, s>>>(
        router_logits, x, sh_gate_w, d_eid, d_ew8, d_sh_g_opt, E, K_top, H);
  }
}

void launch_q4_moe_nvfp4_fused9(
    const __half* x_h, const uint32_t* d_eid, const float* d_ew8, const float* d_sh_g_opt,
    const uint8_t* w13, const uint8_t* w13_sc, const float* w13_outer2,
    const uint8_t* w2, const uint8_t* w2_sc, const float* w2_outer,
    const Q4Weight* sh_gu_nvfp4, const Q4Weight* sh_down_nvfp4,
    __half* act_h_buf, float* out, int T, int H, int I, int K_top, cudaStream_t s) {
  const bool fuse_sh = (sh_gu_nvfp4 != nullptr && sh_down_nvfp4 != nullptr && d_sh_g_opt != nullptr &&
                        sh_gu_nvfp4->dtype == 3 && sh_down_nvfp4->dtype == 3);
  const int nslots = fuse_sh ? 9 : 8;
  if (T == 1 && H == 2048 && I == 512 && K_top == 8) {
    // Ultra-fast >1.3 TB/s Cross-Slice Pipelined W13 + 1-Expert-Per-CTA 4-Row Prefetch Atomic W2 (PDL!)
    if (lb_pdl_enabled(16)) {
      lb_launch_pdl<16>(dim3(128, nslots), dim3(64), 0, s, k_q4_moe_nvfp4_w13_9_m1_pdl<true>,
                        reinterpret_cast<const __half2*>(x_h), d_eid, w13, w13_sc, w13_outer2,
                        fuse_sh ? static_cast<const uint8_t*>(sh_gu_nvfp4->data) : nullptr,
                        fuse_sh ? static_cast<const uint8_t*>(sh_gu_nvfp4->scale) : nullptr,
                        fuse_sh ? sh_gu_nvfp4->outer : nullptr,
                        act_h_buf, out);
      lb_launch_pdl<16>(dim3(64, nslots), dim3(128), 0, s, k_q4_moe_nvfp4_w2_9_m1_pdl<true>,
                        act_h_buf, d_eid, d_ew8, d_sh_g_opt, w2, w2_sc, w2_outer,
                        fuse_sh ? static_cast<const uint8_t*>(sh_down_nvfp4->data) : nullptr,
                        fuse_sh ? static_cast<const uint8_t*>(sh_down_nvfp4->scale) : nullptr,
                        fuse_sh ? sh_down_nvfp4->outer : nullptr,
                        out);
    } else {
      k_q4_moe_nvfp4_w13_9_m1_pdl<false><<<dim3(128, nslots), 64, 0, s>>>(
          reinterpret_cast<const __half2*>(x_h), d_eid, w13, w13_sc, w13_outer2,
          fuse_sh ? static_cast<const uint8_t*>(sh_gu_nvfp4->data) : nullptr,
          fuse_sh ? static_cast<const uint8_t*>(sh_gu_nvfp4->scale) : nullptr,
          fuse_sh ? sh_gu_nvfp4->outer : nullptr,
          act_h_buf, out);
      k_q4_moe_nvfp4_w2_9_m1_pdl<false><<<dim3(64, nslots), 128, 0, s>>>(
          act_h_buf, d_eid, d_ew8, d_sh_g_opt, w2, w2_sc, w2_outer,
          fuse_sh ? static_cast<const uint8_t*>(sh_down_nvfp4->data) : nullptr,
          fuse_sh ? static_cast<const uint8_t*>(sh_down_nvfp4->scale) : nullptr,
          fuse_sh ? sh_down_nvfp4->outer : nullptr,
          out);
    }
    return;
  }

  k_q4_moe_nvfp4_w13_9_batch<<<dim3((I + 7) / 8, nslots, T), 128, 0, s>>>(
      reinterpret_cast<const __half2*>(x_h), d_eid, w13, w13_sc, w13_outer2,
      fuse_sh ? static_cast<const uint8_t*>(sh_gu_nvfp4->data) : nullptr,
      fuse_sh ? static_cast<const uint8_t*>(sh_gu_nvfp4->scale) : nullptr,
      fuse_sh ? sh_gu_nvfp4->outer : nullptr,
      act_h_buf, H, I, K_top, nslots);
  if (fuse_sh) {
    k_q4_moe_nvfp4_w2_fused_batch<9><<<dim3((H + 3) / 4, T), 288, 0, s>>>(
        act_h_buf, d_eid, d_ew8, d_sh_g_opt, w2, w2_sc, w2_outer,
        static_cast<const uint8_t*>(sh_down_nvfp4->data),
        static_cast<const uint8_t*>(sh_down_nvfp4->scale),
        sh_down_nvfp4->outer, out, H, I);
  } else {
    k_q4_moe_nvfp4_w2_fused_batch<8><<<dim3((H + 3) / 4, T), 256, 0, s>>>(
        act_h_buf, d_eid, d_ew8, nullptr, w2, w2_sc, w2_outer,
        nullptr, nullptr, nullptr, out, H, I);
  }
}

void launch_q4_shared_swiglu(const float* gu, float* act, __half* act_h_opt,
                             int T, int I, bool contiguous_gu, cudaStream_t s) {
  k_shared_swiglu<<<dim3((I + 255) / 256, T), 256, 0, s>>>(gu, act, act_h_opt, I, contiguous_gu);
}

void launch_q4_shared_swiglu_q8(const float* gu, int32_t* qx_out, float* xsc_out,
                                int T, int I, bool contiguous_gu, cudaStream_t s) {
  if (T <= 8 && lb_pdl_enabled(16)) {
    lb_launch_pdl<16>(dim3(I >> 5, T), dim3(32), 0, s, k_shared_swiglu_q8<true>,
                      gu, qx_out, xsc_out, I, contiguous_gu);
  } else {
    k_shared_swiglu_q8<false><<<dim3(I >> 5, T), 32, 0, s>>>(gu, qx_out, xsc_out, I, contiguous_gu);
  }
}

void launch_q4_shared_gate_add(const float* x, const float* sh_gate_w, const float* sh_g_pre_opt,
                               const float* sh_out, float* moe_out, int T, int H, cudaStream_t s) {
  if (sh_g_pre_opt) {
    k_shared_gate_add_pre<<<dim3(((H >> 2) + 255) / 256, T), 256, 0, s>>>(sh_g_pre_opt, sh_out, moe_out, H);
  } else {
    k_shared_gate_add<<<T, 256, 0, s>>>(x, sh_gate_w, sh_out, moe_out, H);
  }
}

void launch_q4_argmax(const float* logits, int V, float* d_tmp_val, int32_t* d_tmp_idx,
                      int32_t* d_out_tok, cudaStream_t s) {
  constexpr int kBlks = 256;
  if (lb_pdl_enabled(32)) {
    lb_launch_pdl<32>(dim3(kBlks, 1), dim3(256), 0, s, k_argmax_stage1_pdl<true>, logits, V, d_tmp_val, d_tmp_idx);
    lb_launch_pdl<32>(dim3(1, 1), dim3(256), 0, s, k_argmax_stage2_pdl<true>, d_tmp_val, d_tmp_idx, kBlks, d_out_tok);
  } else {
    k_argmax_stage1_pdl<false><<<dim3(kBlks, 1), 256, 0, s>>>(logits, V, d_tmp_val, d_tmp_idx);
    k_argmax_stage2_pdl<false><<<dim3(1, 1), 256, 0, s>>>(d_tmp_val, d_tmp_idx, kBlks, d_out_tok);
  }
}

void launch_q4_argmax_batch(const float* logits, int V, int T, float* d_tmp_val, int32_t* d_tmp_idx,
                            int32_t* d_out_toks, cudaStream_t s) {
  constexpr int kBlks = 256;
  k_argmax_stage1_pdl<false><<<dim3(kBlks, T), 256, 0, s>>>(logits, V, d_tmp_val, d_tmp_idx);
  k_argmax_stage2_pdl<false><<<dim3(1, T), 256, 0, s>>>(d_tmp_val, d_tmp_idx, kBlks, d_out_toks);
}

}  // namespace yskn_q4
