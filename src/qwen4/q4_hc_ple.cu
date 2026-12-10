// SPDX-License-Identifier: Apache-2.0
// YASAKANI Qwen4-35B-A3B v5-PDL Multi-Stream HC (Vectorized float4 + L1::no_allocate.L2::256B + Blackwell PDL) & PLE
#include "q4_kernels.cuh"
#include "q4_quant_dev.cuh"
#include <cmath>
#include <stdexcept>

namespace yskn_q4 {
namespace {

__device__ __forceinline__ uint4 hc_ldl2ef_u4(const uint4* p) {
#if Q4_HAS_SM90
  uint4 r;
  asm volatile(
      "{\n\t"
      ".reg .b64 p;\n\t"
      "createpolicy.fractional.L2::evict_first.b64 p, 1.0;\n\t"
      "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], p;\n\t"
      "}"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ int4 hc_ldl2ef_i4(const int4* p) {
#if Q4_HAS_SM90
  int4 r;
  asm volatile(
      "{\n\t"
      ".reg .b64 p;\n\t"
      "createpolicy.fractional.L2::evict_first.b64 p, 1.0;\n\t"
      "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.s32 {%0,%1,%2,%3}, [%4], p;\n\t"
      "}"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ int hc_dp4a_16(int4 w, int4 x) {
  int d = 0;
  d = __dp4a(w.x, x.x, d);
  d = __dp4a(w.y, x.y, d);
  d = __dp4a(w.z, x.z, d);
  d = __dp4a(w.w, x.w, d);
  return d;
}

// 100%-coalesced 16-sector LDG.128 -> exact 0-ULP 32-elem int32 dot for block `lane` (0..31).
__device__ __forceinline__ int hc_dp4a_32_coalesced_warp(int4 wA, int4 wB, int4 xA, int4 xB, int lane) {
  const int dA = hc_dp4a_16(wA, xA);
  const int dB = hc_dp4a_16(wB, xB);
  const bool odd = (lane & 1) != 0;
  const int peer = __shfl_xor_sync(0xffffffffu, odd ? dA : dB, 1);
  const int d_blk = (odd ? dB : dA) + peer;
  const int src = ((lane & 15) << 1) | (lane >> 4);
  return __shfl_sync(0xffffffffu, d_blk, src);
}

// 100%-coalesced 4-sector LDG.128 per 8-lane sub-warp -> exact 0-ULP 32-elem int32 dot for block `sub` (0..7).
__device__ __forceinline__ int hc_dp4a_32_coalesced_sub8(int4 wA, int4 wB, int4 xA, int4 xB, int lane) {
  const int dA = hc_dp4a_16(wA, xA);
  const int dB = hc_dp4a_16(wB, xB);
  const bool odd = (lane & 1) != 0;
  const int peer = __shfl_xor_sync(0xffffffffu, odd ? dA : dB, 1);
  const int d_blk = (odd ? dB : dA) + peer;
  const int sub = lane & 7;
  const int src = (lane & ~7) | ((sub & 3) << 1) | (sub >> 2);
  return __shfl_sync(0xffffffffu, d_blk, src);
}

__device__ __forceinline__ float ple_e4m3(uint8_t b) {
  const uint16_t h = uint16_t(((uint32_t(b) & 0x80u) << 8) | ((uint32_t(b) & 0x7Fu) << 7));
  return __half2float(__ushort_as_half(h)) * 256.0f;
}

// ---- Fast float4 512-thread Grouped RMSNorm (for NVFP4 / BF16 HC, 1 float4 per thread!) ----
template <bool UsePDL>
__global__ void __launch_bounds__(512, 2) k_hc_grouped_norm_f4(
    const float* H, const float* __restrict__ w1p,
    float* __restrict__ Hn, __half* __restrict__ Hn_h,
    int H_dim, int hc, float eps) {
  __shared__ float s_ss[16];
  const int s = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;  // 0..511 (512 * 4 = 2048 floats!)
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const size_t base4 = (size_t(t) * hc + s) * 512;

  // Prefetch static norm weight BEFORE PDL wait!
  const float4 wv = __ldg(reinterpret_cast<const float4*>(w1p + size_t(s) * 2048) + tid);
  if constexpr (UsePDL) q4_pdl_wait();

  const float4 hv = q4_ldca_f4(reinterpret_cast<const float4*>(H) + base4 + tid);
  float ss = hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
  ss = q4_warp_sum(ss);
  if (lane == 0) s_ss[warp] = ss;
  __syncthreads();
  float tot = 0.0f;
  #pragma unroll
  for (int k = 0; k < 16; ++k) tot += s_ss[k];
  const float r = rsqrtf(tot * (1.0f / 2048.0f) + eps);

  const float4 hn = make_float4(hv.x * r * wv.x, hv.y * r * wv.y, hv.z * r * wv.z, hv.w * r * wv.w);
  reinterpret_cast<float4*>(Hn)[base4 + tid] = hn;
  if (Hn_h) {
    const __half2 h0 = __float22half2_rn(make_float2(hn.x, hn.y));
    const __half2 h1 = __float22half2_rn(make_float2(hn.z, hn.w));
    uint2 pk;
    memcpy(&pk.x, &h0, 4);
    memcpy(&pk.y, &h1, 4);
    reinterpret_cast<uint2*>(Hn_h)[base4 + tid] = pk;
  }
  if constexpr (UsePDL) q4_pdl_trigger();
}

// ---- Fast float4 512-thread Fused Combine (H_s += inj_s * (y0 [+ y1])) + Optional Next Grouped RMSNorm ----
template <bool HasPart1, bool UsePDL>
__global__ void __launch_bounds__(512, 2) k_hc_combine_norm_f4(
    float* H, const float* y, const float* y_part1, const float* inj4,
    const float* __restrict__ next_w1p,
    float* __restrict__ Hn_next, __half* __restrict__ Hn_h_next,
    int H_dim, int hc, float eps) {
  __shared__ float s_ss[16];
  const int s = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;  // 0..511
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const size_t base4 = (size_t(t) * hc + s) * 512;

  // Prefetch H, inj4 (coherent L2 via ldcg!), and static next_w1p BEFORE PDL wait!
  float4* h4 = reinterpret_cast<float4*>(H) + base4;
  float4 hv = UsePDL ? q4_ldcg_f4(h4 + tid) : h4[tid];
  const float alpha = UsePDL ? q4_ldcg_f32(inj4 + size_t(t) * hc + s) : inj4[size_t(t) * hc + s];
  const float4 wv = Hn_next ? __ldg(reinterpret_cast<const float4*>(next_w1p + size_t(s) * 2048) + tid)
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  if constexpr (UsePDL) q4_pdl_wait();

  float4 yv = q4_ldca_f4(reinterpret_cast<const float4*>(y + size_t(t) * 2048) + tid);
  if constexpr (HasPart1) {
    const float4 yv1 = q4_ldca_f4(reinterpret_cast<const float4*>(y_part1 + size_t(t) * 2048) + tid);
    yv.x += yv1.x;
    yv.y += yv1.y;
    yv.z += yv1.z;
    yv.w += yv1.w;
  }
  hv.x = fmaf(alpha, yv.x, hv.x);
  hv.y = fmaf(alpha, yv.y, hv.y);
  hv.z = fmaf(alpha, yv.z, hv.z);
  hv.w = fmaf(alpha, yv.w, hv.w);
  h4[tid] = hv;
  if (!Hn_next) {
    if constexpr (UsePDL) q4_pdl_trigger();
    return;
  }

  float ss = hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
  ss = q4_warp_sum(ss);
  if (lane == 0) s_ss[warp] = ss;
  __syncthreads();
  float tot = 0.0f;
  #pragma unroll
  for (int k = 0; k < 16; ++k) tot += s_ss[k];
  const float r = rsqrtf(tot * (1.0f / 2048.0f) + eps);
  if constexpr (UsePDL) q4_pdl_trigger();

  const float4 hn = make_float4(hv.x * r * wv.x, hv.y * r * wv.y, hv.z * r * wv.z, hv.w * r * wv.w);
  reinterpret_cast<float4*>(Hn_next)[base4 + tid] = hn;
  if (Hn_h_next) {
    const __half2 h0 = __float22half2_rn(make_float2(hn.x, hn.y));
    const __half2 h1 = __float22half2_rn(make_float2(hn.z, hn.w));
    uint2 pk;
    memcpy(&pk.x, &h0, 4);
    memcpy(&pk.y, &h1, 4);
    reinterpret_cast<uint2*>(Hn_h_next)[base4 + tid] = pk;
  }
}

// ---- 512-thread float4 Grouped RMSNorm + Zero-SMEM 8-Lane Sub-Warp Q8_32 Pre-Quant ----
template <bool UsePDL>
__global__ void __launch_bounds__(512, 2) k_hc_grouped_norm_q8(
    const float* H, const float* __restrict__ w1p,
    float* __restrict__ Hn, __half* __restrict__ Hn_h,
    int32_t* __restrict__ Hn_qx, float* __restrict__ Hn_xsc,
    int H_dim, int hc, float eps) {
  __shared__ float s_ss[16];
  const int s     = blockIdx.x;
  const int t     = blockIdx.y;
  const int tid   = threadIdx.x;  // 0..511 (512 * float4 = 2048 floats!)
  const int warp  = tid >> 5;
  const int lane  = tid & 31;
  const int sub   = lane >> 3;
  const int slane = lane & 7;
  const size_t base4 = (size_t(t) * hc + s) * 512;

  const float4 wv = __ldg(reinterpret_cast<const float4*>(w1p + size_t(s) * 2048) + tid);
  if constexpr (UsePDL) q4_pdl_wait();

  const float4 hv = q4_ldca_f4(reinterpret_cast<const float4*>(H) + base4 + tid);
  // Trigger dependent HC_pre early so its static 2.23 MB W_down DRAM prefetch overlaps RMSNorm + Q8 quant!
  if constexpr (UsePDL) q4_pdl_trigger();
  float ss = hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
  ss = q4_warp_sum(ss);
  if (lane == 0) s_ss[warp] = ss;
  __syncthreads();
  float tot = 0.0f;
  #pragma unroll
  for (int k = 0; k < 16; ++k) tot += s_ss[k];
  const float r = rsqrtf(tot * (1.0f / 2048.0f) + eps);

  const float4 hn = make_float4(hv.x * r * wv.x, hv.y * r * wv.y, hv.z * r * wv.z, hv.w * r * wv.w);
  reinterpret_cast<float4*>(Hn)[base4 + tid] = hn;
  if (Hn_h) {
    const __half2 h0 = __float22half2_rn(make_float2(hn.x, hn.y));
    const __half2 h1 = __float22half2_rn(make_float2(hn.z, hn.w));
    uint2 pk;
    memcpy(&pk.x, &h0, 4);
    memcpy(&pk.y, &h1, 4);
    reinterpret_cast<uint2*>(Hn_h)[base4 + tid] = pk;
  }

  float am = fmaxf(fmaxf(fabsf(hn.x), fabsf(hn.y)), fmaxf(fabsf(hn.z), fabsf(hn.w)));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
  const float sc  = am * (1.0f / 127.0f);
  const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  const uint32_t q0 = uint32_t(max(-127, min(127, __float2int_rn(hn.x * inv)))) & 0xFFu;
  const uint32_t q1 = uint32_t(max(-127, min(127, __float2int_rn(hn.y * inv)))) & 0xFFu;
  const uint32_t q2 = uint32_t(max(-127, min(127, __float2int_rn(hn.z * inv)))) & 0xFFu;
  const uint32_t q3 = uint32_t(max(-127, min(127, __float2int_rn(hn.w * inv)))) & 0xFFu;
  int32_t* dst_qx = Hn_qx + (size_t(t) * hc + s) * 512;
  float* dst_xsc  = Hn_xsc + (size_t(t) * hc + s) * 64;
  dst_qx[tid] = int32_t(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
  if (slane == 0) dst_xsc[warp * 4 + sub] = sc;
}

// ---- Fast float4 512-thread Fused Combine (+ Optional Split-K=2 Reduce) + Grouped RMSNorm + Zero-SMEM 8-Lane Q8_32 Quant! ----
template <bool HasPart1, bool UsePDL>
__global__ void __launch_bounds__(512, 2) k_hc_combine_norm_f4_q8(
    float* H, const float* y, const float* y_part1, const float* inj4,
    const float* __restrict__ next_w1p,
    float* __restrict__ Hn_next, __half* __restrict__ Hn_h_next,
    int32_t* __restrict__ Hn_qx_next, float* __restrict__ Hn_xsc_next,
    int H_dim, int hc, float eps) {
  __shared__ float s_ss[16];
  const int s = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;  // 0..511 (512 * float4 = 2048 floats!)
  const int warp = tid >> 5;    // 0..15
  const int lane = tid & 31;    // 0..31
  const int sub  = lane >> 3;   // 0..3 (4 Q8_32 blocks per warp!)
  const int slane = lane & 7;   // 0..7 (8 lanes * 4 floats = 32 floats = 1 Q8_32 block!)
  const size_t base4 = (size_t(t) * hc + s) * 512;

  // Prefetch H, inj4 (coherent L2 via ldcg!), and static next_w1p BEFORE PDL wait!
  float4* h4 = reinterpret_cast<float4*>(H) + base4;
  float4 hv = UsePDL ? q4_ldcg_f4(h4 + tid) : h4[tid];
  const float alpha = UsePDL ? q4_ldcg_f32(inj4 + size_t(t) * hc + s) : inj4[size_t(t) * hc + s];
  const float4 wv = __ldg(reinterpret_cast<const float4*>(next_w1p + size_t(s) * 2048) + tid);

  if constexpr (UsePDL) q4_pdl_wait();

  float4 yv = q4_ldca_f4(reinterpret_cast<const float4*>(y + size_t(t) * 2048) + tid);
  if constexpr (HasPart1) {
    const float4 yv1 = q4_ldca_f4(reinterpret_cast<const float4*>(y_part1 + size_t(t) * 2048) + tid);
    yv.x += yv1.x;
    yv.y += yv1.y;
    yv.z += yv1.z;
    yv.w += yv1.w;
  }
  // Trigger dependent HC_pre early so its 2.23 MB static W_down DRAM prefetch overlaps H update + RMSNorm + Q8 quant!
  if constexpr (UsePDL) q4_pdl_trigger();
  hv.x = fmaf(alpha, yv.x, hv.x);
  hv.y = fmaf(alpha, yv.y, hv.y);
  hv.z = fmaf(alpha, yv.z, hv.z);
  hv.w = fmaf(alpha, yv.w, hv.w);
  h4[tid] = hv;

  float ss = hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
  ss = q4_warp_sum(ss);
  if (lane == 0) s_ss[warp] = ss;
  __syncthreads();
  float tot = 0.0f;
  #pragma unroll
  for (int k = 0; k < 16; ++k) tot += s_ss[k];
  const float r = rsqrtf(tot * (1.0f / 2048.0f) + eps);

  const float4 hn = make_float4(hv.x * r * wv.x, hv.y * r * wv.y, hv.z * r * wv.z, hv.w * r * wv.w);
  reinterpret_cast<float4*>(Hn_next)[base4 + tid] = hn;
  if (Hn_h_next) {
    const __half2 h0 = __float22half2_rn(make_float2(hn.x, hn.y));
    const __half2 h1 = __float22half2_rn(make_float2(hn.z, hn.w));
    uint2 pk;
    memcpy(&pk.x, &h0, 4);
    memcpy(&pk.y, &h1, 4);
    reinterpret_cast<uint2*>(Hn_h_next)[base4 + tid] = pk;
  }

  // Zero-SMEM 8-lane sub-warp Q8_32 quant (100% coalesced 128B int32 stores!)
  float am = fmaxf(fmaxf(fabsf(hn.x), fabsf(hn.y)), fmaxf(fabsf(hn.z), fabsf(hn.w)));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
  const float sc  = am * (1.0f / 127.0f);
  const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  const uint32_t q0 = uint32_t(max(-127, min(127, __float2int_rn(hn.x * inv)))) & 0xFFu;
  const uint32_t q1 = uint32_t(max(-127, min(127, __float2int_rn(hn.y * inv)))) & 0xFFu;
  const uint32_t q2 = uint32_t(max(-127, min(127, __float2int_rn(hn.z * inv)))) & 0xFFu;
  const uint32_t q3 = uint32_t(max(-127, min(127, __float2int_rn(hn.w * inv)))) & 0xFFu;
  int32_t* dst_qx = Hn_qx_next + (size_t(t) * hc + s) * 512;
  float* dst_xsc  = Hn_xsc_next + (size_t(t) * hc + s) * 64;
  dst_qx[tid] = int32_t(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
  if (slane == 0) dst_xsc[warp * 4 + sub] = sc;
}

#if defined(YSKN_HIP_RDNA4)
// Fused Grouped RMSNorm + Q8_32/FP8 Pre-Quant + HC_inj [4, 8192] per-stream dot product (eliminates 32 MB Hn re-read)
template <bool WriteHnF32, bool OutFp8 = false, bool WriteHnH = true>
__global__ void __launch_bounds__(512, 2) k_hc_grouped_norm_q8_inj_hip(
    const float* __restrict__ H, const float* __restrict__ w1p,
    const uint16_t* __restrict__ next_w_inj,
    float* __restrict__ Hn, __half* __restrict__ Hn_h,
    int32_t* __restrict__ Hn_qx, float* __restrict__ Hn_xsc,
    float* __restrict__ inj_part4_out, float eps,
    float* __restrict__ r_inv_out = nullptr) {
  __shared__ float s_ss[16];
  __shared__ float s_inj[4][16];
  __shared__ float s_am[16];
  const int s     = blockIdx.x;
  const int t     = blockIdx.y;
  const int T     = gridDim.y;
  const int tid   = threadIdx.x;  // 0..511
  const int warp  = tid >> 5;
  const int lane  = tid & 31;
  const int sub   = lane >> 3;
  const int slane = lane & 7;
  const size_t base4 = (size_t(t) * 4 + s) * 512;
  const size_t winj_s_off = size_t(s) * 2048;

  const float4 wv = __ldg(reinterpret_cast<const float4*>(w1p + winj_s_off) + tid);
  const float4 hv = q4_ldca_f4(reinterpret_cast<const float4*>(H) + base4 + tid);
  const uint2 wi0 = __ldg(reinterpret_cast<const uint2*>(next_w_inj + 0 * 8192 + winj_s_off) + tid);
  const uint2 wi1 = __ldg(reinterpret_cast<const uint2*>(next_w_inj + 1 * 8192 + winj_s_off) + tid);
  const uint2 wi2 = __ldg(reinterpret_cast<const uint2*>(next_w_inj + 2 * 8192 + winj_s_off) + tid);
  const uint2 wi3 = __ldg(reinterpret_cast<const uint2*>(next_w_inj + 3 * 8192 + winj_s_off) + tid);

  float ss = hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
  const float hw_x = hv.x * wv.x;
  const float hw_y = hv.y * wv.y;
  const float hw_z = hv.z * wv.z;
  const float hw_w = hv.w * wv.w;
  auto dot_bf16_4 = [&](uint2 w2) -> float {
    float d = __uint_as_float(w2.x << 16) * hw_x;
    d = fmaf(__uint_as_float(w2.x & 0xFFFF0000u), hw_y, d);
    d = fmaf(__uint_as_float(w2.y << 16), hw_z, d);
    d = fmaf(__uint_as_float(w2.y & 0xFFFF0000u), hw_w, d);
    return d;
  };
  float d0 = q4_warp_sum(dot_bf16_4(wi0));
  float d1 = q4_warp_sum(dot_bf16_4(wi1));
  float d2 = q4_warp_sum(dot_bf16_4(wi2));
  float d3 = q4_warp_sum(dot_bf16_4(wi3));
  ss = q4_warp_sum(ss);
  float am_w = 0.0f;
  if constexpr (OutFp8) {
    am_w = q4_warp_max(fmaxf(fmaxf(fabsf(hw_x), fabsf(hw_y)), fmaxf(fabsf(hw_z), fabsf(hw_w))));
  }
  if (lane == 0) {
    s_ss[warp] = ss;
    s_inj[0][warp] = d0;
    s_inj[1][warp] = d1;
    s_inj[2][warp] = d2;
    s_inj[3][warp] = d3;
    if constexpr (OutFp8) s_am[warp] = am_w;
  }
  __syncthreads();

  float tot = 0.0f;
  #pragma unroll
  for (int k = 0; k < 16; ++k) tot += s_ss[k];
  const float r = rsqrtf(tot * (1.0f / 2048.0f) + eps);
  if (r_inv_out && tid == 0) {
    r_inv_out[size_t(t) * 4 + s] = r;
  }

  if (tid < 4) {
    float itot = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) itot += s_inj[tid][k];
    inj_part4_out[(size_t(s) * T + t) * 4 + tid] = itot * r;
  }

  float4 hn{};
  if constexpr (WriteHnF32 || WriteHnH || !OutFp8) {
    hn = make_float4(hw_x * r, hw_y * r, hw_z * r, hw_w * r);
  }
  if constexpr (WriteHnF32) {
    reinterpret_cast<float4*>(Hn)[base4 + tid] = hn;
  }
  if constexpr (WriteHnH) {
    if (Hn_h) {
      const __half2 h0 = __float22half2_rn(make_float2(hn.x, hn.y));
      const __half2 h1 = __float22half2_rn(make_float2(hn.z, hn.w));
      uint2 pk;
      memcpy(&pk.x, &h0, 4);
      memcpy(&pk.y, &h1, 4);
      reinterpret_cast<uint2*>(Hn_h)[base4 + tid] = pk;
    }
  }

  int32_t* dst_qx = Hn_qx + (size_t(t) * 4 + s) * 512;
  if constexpr (OutFp8) {
    float am_tot = s_am[0];
    #pragma unroll
    for (int k = 1; k < 16; ++k) am_tot = fmaxf(am_tot, s_am[k]);
    const float fp8_sc = (am_tot * r) * (1.0f / 432.0f);
    const float inv_hw = (am_tot > 1e-30f) ? (432.0f / am_tot) : 0.0f;
    const uint32_t pk = yskn_hip::cvt_pk4_fp8_f32(
        hw_x * inv_hw, hw_y * inv_hw, hw_z * inv_hw, hw_w * inv_hw);
    const int dst_tid = (tid & ~6) | ((tid & 2) << 1) | ((tid & 4) >> 1);
    dst_qx[dst_tid] = static_cast<int32_t>(pk);
    if (tid == 0) Hn_xsc[size_t(t) * 4 + s] = (fp8_sc > 1e-30f) ? fp8_sc : 0.0f;
  } else {
    float am = fmaxf(fmaxf(fabsf(hn.x), fabsf(hn.y)), fmaxf(fabsf(hn.z), fabsf(hn.w)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    const float sc  = am * (1.0f / 127.0f);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const uint32_t q0 = uint32_t(max(-127, min(127, __float2int_rn(hn.x * inv)))) & 0xFFu;
    const uint32_t q1 = uint32_t(max(-127, min(127, __float2int_rn(hn.y * inv)))) & 0xFFu;
    const uint32_t q2 = uint32_t(max(-127, min(127, __float2int_rn(hn.z * inv)))) & 0xFFu;
    const uint32_t q3 = uint32_t(max(-127, min(127, __float2int_rn(hn.w * inv)))) & 0xFFu;
    float* dst_xsc = Hn_xsc + (size_t(t) * 4 + s) * 64;
    dst_qx[tid] = int32_t(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    if (slane == 0) dst_xsc[warp * 4 + sub] = sc;
  }
}

// Fused Combine + Grouped RMSNorm + Q8_32/FP8 Quant + HC_inj [4, 8192] per-stream dot + Optional FP16/Zero-Hn_h + Fused ShGate
template <bool HasPart1, bool WriteHnF32, bool OutFp8 = false, bool WriteHnH = true, bool HasShGate = false>
__global__ void __launch_bounds__(512, 2) k_hc_combine_norm_f4_q8_inj_hip(
    float* __restrict__ H, const float* __restrict__ y, const float* __restrict__ y_part1,
    const float* __restrict__ inj4, const float* __restrict__ next_w1p,
    const uint16_t* __restrict__ next_w_inj,
    float* __restrict__ Hn_next, __half* __restrict__ Hn_h_next,
    int32_t* __restrict__ Hn_qx_next, float* __restrict__ Hn_xsc_next,
    float* __restrict__ inj_part4_out, float eps,
    float* __restrict__ r_inv_out = nullptr,
    const float* __restrict__ sh_out = nullptr,
    const float* __restrict__ sh_g = nullptr) {
  __shared__ float s_ss[16];
  __shared__ float s_inj[4][16];
  __shared__ float s_am[16];
  const int s     = blockIdx.x;
  const int t     = blockIdx.y;
  const int T     = gridDim.y;
  const int tid   = threadIdx.x;  // 0..511
  const int warp  = tid >> 5;
  const int lane  = tid & 31;
  const int sub   = lane >> 3;
  const int slane = lane & 7;
  const size_t base4 = (size_t(t) * 4 + s) * 512;
  const size_t winj_s_off = size_t(s) * 2048;

  float4* h4 = reinterpret_cast<float4*>(H) + base4;
  float4 hv = h4[tid];
  const float alpha = inj4[size_t(t) * 4 + s];
  const float4 wv = __ldg(reinterpret_cast<const float4*>(next_w1p + winj_s_off) + tid);
  float4 yv = q4_ldca_f4(reinterpret_cast<const float4*>(y + size_t(t) * 2048) + tid);
  if constexpr (HasPart1) {
    const float4 yv1 = q4_ldca_f4(reinterpret_cast<const float4*>(y_part1 + size_t(t) * 2048) + tid);
    yv.x += yv1.x;
    yv.y += yv1.y;
    yv.z += yv1.z;
    yv.w += yv1.w;
  }
  if constexpr (HasShGate) {
    const float sg = sh_g[t];
    const float4 sv = q4_ldca_f4(reinterpret_cast<const float4*>(sh_out + size_t(t) * 2048) + tid);
    yv.x += sg * sv.x;
    yv.y += sg * sv.y;
    yv.z += sg * sv.z;
    yv.w += sg * sv.w;
  }
  const uint2 wi0 = __ldg(reinterpret_cast<const uint2*>(next_w_inj + 0 * 8192 + winj_s_off) + tid);
  const uint2 wi1 = __ldg(reinterpret_cast<const uint2*>(next_w_inj + 1 * 8192 + winj_s_off) + tid);
  const uint2 wi2 = __ldg(reinterpret_cast<const uint2*>(next_w_inj + 2 * 8192 + winj_s_off) + tid);
  const uint2 wi3 = __ldg(reinterpret_cast<const uint2*>(next_w_inj + 3 * 8192 + winj_s_off) + tid);

  hv.x = fmaf(alpha, yv.x, hv.x);
  hv.y = fmaf(alpha, yv.y, hv.y);
  hv.z = fmaf(alpha, yv.z, hv.z);
  hv.w = fmaf(alpha, yv.w, hv.w);
  h4[tid] = hv;

  float ss = hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
  const float hw_x = hv.x * wv.x;
  const float hw_y = hv.y * wv.y;
  const float hw_z = hv.z * wv.z;
  const float hw_w = hv.w * wv.w;
  auto dot_bf16_4 = [&](uint2 w2) -> float {
    float d = __uint_as_float(w2.x << 16) * hw_x;
    d = fmaf(__uint_as_float(w2.x & 0xFFFF0000u), hw_y, d);
    d = fmaf(__uint_as_float(w2.y << 16), hw_z, d);
    d = fmaf(__uint_as_float(w2.y & 0xFFFF0000u), hw_w, d);
    return d;
  };
  float d0 = q4_warp_sum(dot_bf16_4(wi0));
  float d1 = q4_warp_sum(dot_bf16_4(wi1));
  float d2 = q4_warp_sum(dot_bf16_4(wi2));
  float d3 = q4_warp_sum(dot_bf16_4(wi3));
  ss = q4_warp_sum(ss);
  float am_w = 0.0f;
  if constexpr (OutFp8) {
    am_w = q4_warp_max(fmaxf(fmaxf(fabsf(hw_x), fabsf(hw_y)), fmaxf(fabsf(hw_z), fabsf(hw_w))));
  }
  if (lane == 0) {
    s_ss[warp] = ss;
    s_inj[0][warp] = d0;
    s_inj[1][warp] = d1;
    s_inj[2][warp] = d2;
    s_inj[3][warp] = d3;
    if constexpr (OutFp8) s_am[warp] = am_w;
  }
  __syncthreads();

  float tot = 0.0f;
  #pragma unroll
  for (int k = 0; k < 16; ++k) tot += s_ss[k];
  const float r = rsqrtf(tot * (1.0f / 2048.0f) + eps);
  if (r_inv_out && tid == 0) {
    r_inv_out[size_t(t) * 4 + s] = r;
  }

  if (tid < 4) {
    float itot = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) itot += s_inj[tid][k];
    inj_part4_out[(size_t(s) * T + t) * 4 + tid] = itot * r;
  }

  float4 hn{};
  if constexpr (WriteHnF32 || WriteHnH || !OutFp8) {
    hn = make_float4(hw_x * r, hw_y * r, hw_z * r, hw_w * r);
  }
  if constexpr (WriteHnF32) {
    reinterpret_cast<float4*>(Hn_next)[base4 + tid] = hn;
  }
  if constexpr (WriteHnH) {
    if (Hn_h_next) {
      const __half2 h0 = __float22half2_rn(make_float2(hn.x, hn.y));
      const __half2 h1 = __float22half2_rn(make_float2(hn.z, hn.w));
      uint2 pk;
      memcpy(&pk.x, &h0, 4);
      memcpy(&pk.y, &h1, 4);
      reinterpret_cast<uint2*>(Hn_h_next)[base4 + tid] = pk;
    }
  }

  int32_t* dst_qx = Hn_qx_next + (size_t(t) * 4 + s) * 512;
  if constexpr (OutFp8) {
    float am_tot = s_am[0];
    #pragma unroll
    for (int k = 1; k < 16; ++k) am_tot = fmaxf(am_tot, s_am[k]);
    const float fp8_sc = (am_tot * r) * (1.0f / 432.0f);
    const float inv_hw = (am_tot > 1e-30f) ? (432.0f / am_tot) : 0.0f;
    const uint32_t pk = yskn_hip::cvt_pk4_fp8_f32(
        hw_x * inv_hw, hw_y * inv_hw, hw_z * inv_hw, hw_w * inv_hw);
    const int dst_tid = (tid & ~6) | ((tid & 2) << 1) | ((tid & 4) >> 1);
    dst_qx[dst_tid] = static_cast<int32_t>(pk);
    if (tid == 0) Hn_xsc_next[size_t(t) * 4 + s] = (fp8_sc > 1e-30f) ? fp8_sc : 0.0f;
  } else {
    float am = fmaxf(fmaxf(fabsf(hn.x), fabsf(hn.y)), fmaxf(fabsf(hn.z), fabsf(hn.w)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    const float sc  = am * (1.0f / 127.0f);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const uint32_t q0 = uint32_t(max(-127, min(127, __float2int_rn(hn.x * inv)))) & 0xFFu;
    const uint32_t q1 = uint32_t(max(-127, min(127, __float2int_rn(hn.y * inv)))) & 0xFFu;
    const uint32_t q2 = uint32_t(max(-127, min(127, __float2int_rn(hn.z * inv)))) & 0xFFu;
    const uint32_t q3 = uint32_t(max(-127, min(127, __float2int_rn(hn.w * inv)))) & 0xFFu;
    float* dst_xsc  = Hn_xsc_next + (size_t(t) * 4 + s) * 64;
    dst_qx[tid] = int32_t(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    if (slane == 0) dst_xsc[warp * 4 + sub] = sc;
  }
}
#endif

// ---- ZERO-SMEM 260-CTA FUSED HC Down [256, 8192] (+ /4 + SiLU) + HC Inj [4, 8192] (+ /4 + 2*Sigmoid) ----
template <bool UsePDL>
__device__ __forceinline__ void hc_inj_cta_bf16_128(
    const uint16_t* __restrict__ W_inj, const float* __restrict__ Hn_row,
    float* __restrict__ inj_out, int r, int t) {
  __shared__ float s_w[4];
  const int tid = threadIdx.x;  // 0..127
  const uint4* wp = reinterpret_cast<const uint4*>(W_inj + size_t(r) * 8192);
  const float4* xp = reinterpret_cast<const float4*>(Hn_row);

  // Prefetch FIRST 4 weight chunks (50% of W_inj!) BEFORE PDL wait for 4x MLP!
  const uint4 wv0 = q4_ldl2pf_u4(wp + tid + 0);
  const uint4 wv1 = q4_ldl2pf_u4(wp + tid + 128);
  const uint4 wv2 = q4_ldl2pf_u4(wp + tid + 256);
  const uint4 wv3 = q4_ldl2pf_u4(wp + tid + 384);
  if constexpr (UsePDL) q4_pdl_wait();

  // Issue remaining 4 weight chunks simultaneously while computing first 4!
  const uint4 wv4 = q4_ldl2pf_u4(wp + tid + 512);
  const uint4 wv5 = q4_ldl2pf_u4(wp + tid + 640);
  const uint4 wv6 = q4_ldl2pf_u4(wp + tid + 768);
  const uint4 wv7 = q4_ldl2pf_u4(wp + tid + 896);

  auto dot8 = [&](uint4 wv, int i) {
    const float4 x0 = q4_ldca_f4(xp + 2 * i + 0);
    const float4 x1 = q4_ldca_f4(xp + 2 * i + 1);
    return __uint_as_float(wv.x << 16) * x0.x + __uint_as_float(wv.x & 0xFFFF0000u) * x0.y +
           __uint_as_float(wv.y << 16) * x0.z + __uint_as_float(wv.y & 0xFFFF0000u) * x0.w +
           __uint_as_float(wv.z << 16) * x1.x + __uint_as_float(wv.z & 0xFFFF0000u) * x1.y +
           __uint_as_float(wv.w << 16) * x1.z + __uint_as_float(wv.w & 0xFFFF0000u) * x1.w;
  };
  float acc = dot8(wv0, tid + 0) + dot8(wv1, tid + 128) + dot8(wv2, tid + 256) + dot8(wv3, tid + 384);
  if constexpr (UsePDL) q4_pdl_trigger();
  acc += dot8(wv4, tid + 512) + dot8(wv5, tid + 640) + dot8(wv6, tid + 768) + dot8(wv7, tid + 896);

  acc = q4_warp_sum(acc);
  if ((tid & 31) == 0) s_w[tid >> 5] = acc;
  __syncthreads();
  if (tid == 0) {
    const float v = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * 0.25f;
    inj_out[size_t(t) * 4 + r] = 2.0f / (1.0f + expf(-v));
  }
}

template <bool UsePDL>
__global__ void __launch_bounds__(128, 8) k_hc_down_inj_q8_pdl(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const uint16_t* __restrict__ W_inj, const float* Hn,
    const int32_t* Hn_qx, const float* Hn_xsc,
    float* __restrict__ lo_out, __half* __restrict__ lo_h_out, float* __restrict__ inj_out) {
  __shared__ float s_red[4];
  const int t = blockIdx.y;
  if (blockIdx.x >= 256) {
    hc_inj_cta_bf16_128<UsePDL>(W_inj, Hn + size_t(t) * 8192, inj_out, blockIdx.x - 256, t);
    return;
  }
  const int row = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int b0 = warp * 32 + lane;
  const int b1 = b0 + 128;
  const int i4_0 = warp * 64 + lane;
  const int i4_1 = 256 + i4_0;

  const int4* wp = reinterpret_cast<const int4*>(Wq + size_t(row) * 8192);
  const __half* sp = Ws + size_t(row) * 256;

  // Prefetch ALL streaming weights via 100%-coalesced 16-sector LDG.128 (L2::evict_first) + scales BEFORE PDL wait!
  const int4 w0a = hc_ldl2ef_i4(wp + i4_0),      w0b = hc_ldl2ef_i4(wp + i4_0 + 32);
  const int4 w1a = hc_ldl2ef_i4(wp + i4_1),      w1b = hc_ldl2ef_i4(wp + i4_1 + 32);
  const __half s0 = __ldg(sp + b0), s1 = __ldg(sp + b1);
  if constexpr (UsePDL) q4_pdl_wait();

  const int4* x4 = reinterpret_cast<const int4*>(Hn_qx + size_t(t) * 2048);
  const float* xsc = Hn_xsc + size_t(t) * 256;
  const int4 x0a = q4_ldca_i4(x4 + i4_0),      x0b = q4_ldca_i4(x4 + i4_0 + 32);
  const int4 x1a = q4_ldca_i4(x4 + i4_1),      x1b = q4_ldca_i4(x4 + i4_1 + 32);

  const int d0 = hc_dp4a_32_coalesced_warp(w0a, w0b, x0a, x0b, lane);
  const int d1 = hc_dp4a_32_coalesced_warp(w1a, w1b, x1a, x1b, lane);
  float acc = float(d0) * (__half2float(s0) * q4_ldca_f32(xsc + b0)) +
              float(d1) * (__half2float(s1) * q4_ldca_f32(xsc + b1));
  if constexpr (UsePDL) q4_pdl_trigger();

  acc = q4_warp_sum(acc);
  if (lane == 0) s_red[warp] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    const float v = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * 0.25f;
    const float act = v / (1.0f + expf(-v));
    lo_out[size_t(t) * 256 + row] = act;
    if (lo_h_out) lo_h_out[size_t(t) * 256 + row] = __float2half_rn(act);
  }
}

template <bool UsePDL>
__global__ void __launch_bounds__(128, 8) k_hc_down_inj_nvfp4_pdl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, const float* __restrict__ Wout,
    const uint16_t* __restrict__ W_inj, const float* __restrict__ Hn, const __half2* __restrict__ Hn_h2,
    float* __restrict__ lo_out, __half* __restrict__ lo_h_out, float* __restrict__ inj_out) {
  __shared__ float s_red[4];
  const int t = blockIdx.y;
  if (blockIdx.x >= 256) {
    hc_inj_cta_bf16_128<UsePDL>(W_inj, Hn + size_t(t) * 8192, inj_out, blockIdx.x - 256, t);
    return;
  }
  const int row = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int b0 = warp * 32 + lane;
  const int b1 = b0 + 128;

  const uint4* wp = reinterpret_cast<const uint4*>(W + size_t(row) * 4096);
  const uint16_t* sp = reinterpret_cast<const uint16_t*>(Ws + size_t(row) * 512);

  // Prefetch ALL streaming weights (L2::evict_first on sm_90+) + scales BEFORE PDL wait!
  const uint4 w0 = hc_ldl2ef_u4(wp + b0), w1 = hc_ldl2ef_u4(wp + b1);
  const uint16_t s0 = __ldg(sp + b0), s1 = __ldg(sp + b1);
  const float outer = __ldg(Wout);
  if constexpr (UsePDL) q4_pdl_wait();

  const __half2* x_row = Hn_h2 + size_t(t) * 4096;
  float acc = q4_fp4_dot32_h2_ldg(w0, s0, x_row + b0 * 16) +
              q4_fp4_dot32_h2_ldg(w1, s1, x_row + b1 * 16);
  if constexpr (UsePDL) q4_pdl_trigger();

  acc = q4_warp_sum(acc);
  if (lane == 0) s_red[warp] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    const float v = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * outer * 0.25f;
    const float act = v / (1.0f + expf(-v));
    lo_out[size_t(t) * 256 + row] = act;
    if (lo_h_out) lo_h_out[size_t(t) * 256 + row] = __float2half_rn(act);
  }
}

template <bool UsePDL>
__global__ void __launch_bounds__(128, 8) k_hc_down_inj_bf16_pdl(
    const uint16_t* __restrict__ W, const uint16_t* __restrict__ W_inj, const float* __restrict__ Hn,
    float* __restrict__ lo_out, __half* __restrict__ lo_h_out, float* __restrict__ inj_out) {
  __shared__ float s_red[4];
  const int t = blockIdx.y;
  const float* Hn_row = Hn + size_t(t) * 8192;
  if (blockIdx.x >= 256) {
    hc_inj_cta_bf16_128<UsePDL>(W_inj, Hn_row, inj_out, blockIdx.x - 256, t);
    return;
  }
  const int row = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const uint4* wp = reinterpret_cast<const uint4*>(W + size_t(row) * 8192);
  const float4* xp = reinterpret_cast<const float4*>(Hn_row);
  if constexpr (UsePDL) q4_pdl_wait();
  float acc = 0.0f;
  for (int i = warp * 32 + lane; i < 1024; i += 128) {
    const uint4 wv = hc_ldl2ef_u4(wp + i);
    const float4 x0 = q4_ldca_f4(xp + 2 * i + 0);
    const float4 x1 = q4_ldca_f4(xp + 2 * i + 1);
    acc += __uint_as_float(wv.x << 16) * x0.x + __uint_as_float(wv.x & 0xFFFF0000u) * x0.y +
           __uint_as_float(wv.y << 16) * x0.z + __uint_as_float(wv.y & 0xFFFF0000u) * x0.w +
           __uint_as_float(wv.z << 16) * x1.x + __uint_as_float(wv.z & 0xFFFF0000u) * x1.y +
           __uint_as_float(wv.w << 16) * x1.z + __uint_as_float(wv.w & 0xFFFF0000u) * x1.w;
  }
  if constexpr (UsePDL) q4_pdl_trigger();
  acc = q4_warp_sum(acc);
  if (lane == 0) s_red[warp] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    const float v = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * 0.25f;
    const float act = v / (1.0f + expf(-v));
    lo_out[size_t(t) * 256 + row] = act;
    if (lo_h_out) lo_h_out[size_t(t) * 256 + row] = __float2half_rn(act);
  }
}

// ---- 512-CTA x 64-thr (2 warps/CTA, 2 cols/warp = 12 CTAs/SM!) 100%-Coalesced Fused HC Up [8192, 256] + Mix ----
template <bool UsePDL>
__global__ void __launch_bounds__(64, 12) k_hc_up_mix_mean_q8_pdl(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const float* __restrict__ Hn, const float* __restrict__ lo256,
    float* __restrict__ x_out, __half* __restrict__ x_h_out) {
  __shared__ __align__(16) int32_t s_qx[64];
  __shared__ float s_xsc[8];
  const int t = blockIdx.y;
  const int tid = threadIdx.x;  // 0..63 (100% busy during lo256 float4 quant!)
  const int warp = tid >> 5;    // 0..1
  const int lane = tid & 31;
  const int c0 = (blockIdx.x * 2 + warp) * 2;
  const int c1 = c0 + 1;
  const int stream = lane >> 3;
  const int sub = lane & 7;
  const int row0 = stream * 2048 + c0;
  const int row1 = stream * 2048 + c1;

  // Prefetch BOTH cols' streaming weights via 100%-coalesced 4-sector LDG.128 + scales + Hn BEFORE PDL wait!
  const int4* wp0 = reinterpret_cast<const int4*>(Wq + size_t(row0) * 256);
  const int4* wp1 = reinterpret_cast<const int4*>(Wq + size_t(row1) * 256);
  const int4 w0A = hc_ldl2ef_i4(wp0 + sub), w0B = hc_ldl2ef_i4(wp0 + 8 + sub);
  const int4 w1A = hc_ldl2ef_i4(wp1 + sub), w1B = hc_ldl2ef_i4(wp1 + 8 + sub);
  const float ws0 = __half2float(__ldg(Ws + size_t(row0) * 8 + sub));
  const float ws1 = __half2float(__ldg(Ws + size_t(row1) * 8 + sub));
  const float hn0 = (sub == 0)
                        ? (UsePDL ? q4_ldcg_f32(Hn + (size_t(t) * 4 + stream) * 2048 + c0)
                                  : Hn[(size_t(t) * 4 + stream) * 2048 + c0])
                        : 0.0f;
  const float hn1 = (sub == 0)
                        ? (UsePDL ? q4_ldcg_f32(Hn + (size_t(t) * 4 + stream) * 2048 + c1)
                                  : Hn[(size_t(t) * 4 + stream) * 2048 + c1])
                        : 0.0f;

  if constexpr (UsePDL) q4_pdl_wait();

  // 1-Pass 100%-busy 64-thread float4 SMEM quant of lo256 (0 idle threads, 0 branch!)
  {
    const int b = tid >> 3;
    const int sl = tid & 7;
    const float4 lv = q4_ldca_f4(reinterpret_cast<const float4*>(lo256 + size_t(t) * 256) + tid);
    float am = fmaxf(fmaxf(fabsf(lv.x), fabsf(lv.y)), fmaxf(fabsf(lv.z), fabsf(lv.w)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    const float sc  = am * (1.0f / 127.0f);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const uint32_t q0 = uint32_t(max(-127, min(127, __float2int_rn(lv.x * inv)))) & 0xFFu;
    const uint32_t q1 = uint32_t(max(-127, min(127, __float2int_rn(lv.y * inv)))) & 0xFFu;
    const uint32_t q2 = uint32_t(max(-127, min(127, __float2int_rn(lv.z * inv)))) & 0xFFu;
    const uint32_t q3 = uint32_t(max(-127, min(127, __float2int_rn(lv.w * inv)))) & 0xFFu;
    s_qx[tid] = int32_t(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    if (sl == 0) s_xsc[b] = sc;
  }
  __syncthreads();

  // Load s_qx ONCE and reuse across BOTH columns c0 and c1!
  const int4* x4 = reinterpret_cast<const int4*>(s_qx);
  const int4 xA = x4[sub];
  const int4 xB = x4[8 + sub];
  const float xs = s_xsc[sub];
  float v0 = float(hc_dp4a_32_coalesced_sub8(w0A, w0B, xA, xB, lane)) * (ws0 * xs);
  float v1 = float(hc_dp4a_32_coalesced_sub8(w1A, w1B, xA, xB, lane)) * (ws1 * xs);
  if constexpr (UsePDL) q4_pdl_trigger();

  v0 += __shfl_xor_sync(0xffffffffu, v0, 4); v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
  v0 += __shfl_xor_sync(0xffffffffu, v0, 2); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
  v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 1);

  float t0 = (sub == 0) ? ((1.0f / (1.0f + expf(-v0))) * hn0) : 0.0f;
  float t1 = (sub == 0) ? ((1.0f / (1.0f + expf(-v1))) * hn1) : 0.0f;
  t0 += __shfl_xor_sync(0xffffffffu, t0, 16); t1 += __shfl_xor_sync(0xffffffffu, t1, 16);
  t0 += __shfl_xor_sync(0xffffffffu, t0, 8);  t1 += __shfl_xor_sync(0xffffffffu, t1, 8);
  if (lane == 0) {
    const float o0 = t0 * 0.25f, o1 = t1 * 0.25f;
    reinterpret_cast<float2*>(x_out + size_t(t) * 2048 + c0)[0] = make_float2(o0, o1);
    if (x_h_out) {
      reinterpret_cast<__half2*>(x_h_out + size_t(t) * 2048 + c0)[0] = __float22half2_rn(make_float2(o0, o1));
    }
  }
}

#if defined(YSKN_HIP_RDNA4)
using hc_v4u_hip = unsigned int __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 hc_nt_u4_hip(const uint4* p) {
  const hc_v4u_hip v = __builtin_nontemporal_load(reinterpret_cast<const hc_v4u_hip*>(p));
  return make_uint4(v[0], v[1], v[2], v[3]);
}

// 512B-burst contiguous NT M=1 HC_down+inj (Q8_32) for RDNA4: all 4 bursts/warp issued upfront!
__global__ void __launch_bounds__(128, 8) k_hc_down_inj_q8_m1_hip(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const uint16_t* __restrict__ W_inj, const float* __restrict__ Hn,
    const int32_t* __restrict__ Hn_qx, const float* __restrict__ Hn_xsc,
    float* __restrict__ lo_out, __half* __restrict__ lo_h_out, float* __restrict__ inj_out) {
  __shared__ float s_red[4];
  const int t = static_cast<int>(blockIdx.y);
  if (static_cast<int>(blockIdx.x) >= 256) {
    hc_inj_cta_bf16_128<false>(W_inj, Hn + size_t(t) * 8192, inj_out, static_cast<int>(blockIdx.x) - 256, t);
    return;
  }
  const int row    = static_cast<int>(blockIdx.x);
  const int warp   = threadIdx.x >> 5;
  const int lane   = threadIdx.x & 31;
  const int b_lane = lane >> 1;  // 0..15
  const int h      = lane & 1;   // 0..1

  const uint4*  W_u4 = reinterpret_cast<const uint4*>(Wq + size_t(row) * 8192);
  const __half* W_sc = Ws + size_t(row) * 256;
  const uint4*  X_u4 = reinterpret_cast<const uint4*>(Hn_qx + size_t(t) * 2048);
  const float*  X_sc = Hn_xsc + size_t(t) * 256;

  const int b0 = (warp * 4 + 0) * 16 + b_lane;
  const int b1 = b0 + 16;
  const int b2 = b0 + 32;
  const int b3 = b0 + 48;

  const uint4 w0 = hc_nt_u4_hip(W_u4 + b0 * 2 + h);
  const uint4 w1 = hc_nt_u4_hip(W_u4 + b1 * 2 + h);
  const uint4 w2 = hc_nt_u4_hip(W_u4 + b2 * 2 + h);
  const uint4 w3 = hc_nt_u4_hip(W_u4 + b3 * 2 + h);
  const float s0 = (h == 0) ? __half2float(__ldg(W_sc + b0)) : 0.0f;
  const float s1 = (h == 0) ? __half2float(__ldg(W_sc + b1)) : 0.0f;
  const float s2 = (h == 0) ? __half2float(__ldg(W_sc + b2)) : 0.0f;
  const float s3 = (h == 0) ? __half2float(__ldg(W_sc + b3)) : 0.0f;

  auto acc_burst = [&](uint4 wv, float ws, int b, float acc_in) -> float {
    const uint4 xv = X_u4[b * 2 + h];
    int d = 0;
    d = yskn_hip::dp4a_ss(wv.x, xv.x, d);
    d = yskn_hip::dp4a_ss(wv.y, xv.y, d);
    d = yskn_hip::dp4a_ss(wv.z, xv.z, d);
    d = yskn_hip::dp4a_ss(wv.w, xv.w, d);
    d += __shfl_xor_sync(0xffffffffu, d, 1);
    return fmaf(static_cast<float>(d), ws * X_sc[b], acc_in);
  };

  float acc = acc_burst(w0, s0, b0, 0.0f);
  acc = acc_burst(w1, s1, b1, acc);
  acc = acc_burst(w2, s2, b2, acc);
  acc = acc_burst(w3, s3, b3, acc);

  acc += __shfl_xor_sync(0xffffffffu, acc, 16);
  acc += __shfl_xor_sync(0xffffffffu, acc, 8);
  acc += __shfl_xor_sync(0xffffffffu, acc, 4);
  acc += __shfl_xor_sync(0xffffffffu, acc, 2);
  if (lane == 0) s_red[warp] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    const float v = ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) * 0.25f;
    const float act = v / (1.0f + expf(-v));
    lo_out[size_t(t) * 256 + row] = act;
    if (lo_h_out) lo_h_out[size_t(t) * 256 + row] = __float2half_rn(act);
  }
}

// 64-CTA x 256-thr (8 warps = 32 ch = 1 exact Q8_32 block/CTA!) pipelined 512B-burst HC_up + fused Q8 activation quant!
__global__ void __launch_bounds__(256, 4) k_hc_up_mix_mean_q8_m1_hip(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const float* __restrict__ Hn, const float* __restrict__ lo256,
    float* __restrict__ x_out, __half* __restrict__ x_h_out,
    int32_t* __restrict__ x_qx_out, float* __restrict__ x_xsc_out) {
  __shared__ __align__(16) int32_t s_qx[64];
  __shared__ float s_xsc[8];
  __shared__ float s_d[4][32];

  const int bid    = static_cast<int>(blockIdx.x);   // 0..63 (1 Q8_32 block = 32 ch)
  const int t      = static_cast<int>(blockIdx.y);
  const int tid    = static_cast<int>(threadIdx.x);  // 0..255 (8 warps)
  const int warp   = tid >> 5;                       // 0..7
  const int lane   = tid & 31;
  const int half_w = lane >> 4;                      // 0..1 (2 adjacent ch -> 512B burst!)
  const int sub    = lane & 15;                      // 0..15 (uint4 index in 256B row)
  const int blk    = sub >> 1;                       // 0..7  (Q8_32 block index)
  const int c_base = bid * 32;
  const int c0     = c_base + warp * 4 + half_w;
  const int c1     = c0 + 2;

  const uint4*  Wu_u4 = reinterpret_cast<const uint4*>(Wq);
  const __half* Wu_sc = Ws;

  uint4 wa = hc_nt_u4_hip(Wu_u4 + size_t(c0) * 16 + sub);
  uint4 wb = hc_nt_u4_hip(Wu_u4 + size_t(c1) * 16 + sub);
  float sa = __half2float(__ldg(Wu_sc + size_t(c0) * 8 + blk));
  float sb = __half2float(__ldg(Wu_sc + size_t(c1) * 8 + blk));

  {
    const float v = lo256[size_t(t) * 256 + tid];
    const float am = q4_warp_max(fabsf(v));
    const float sc = am * (1.0f / 127.0f);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const int qi = max(-127, min(127, __float2int_rn(v * inv)));
    const uint32_t q0 = uint32_t(qi) & 0xFFu;
    const uint32_t q1 = __shfl_down_sync(0xffffffffu, q0, 1);
    const uint32_t q2 = __shfl_down_sync(0xffffffffu, q0, 2);
    const uint32_t q3 = __shfl_down_sync(0xffffffffu, q0, 3);
    if ((lane & 3) == 0) {
      s_qx[warp * 8 + (lane >> 2)] = int32_t(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    }
    if (lane == 0) s_xsc[warp] = sc;
  }
  __syncthreads();

  const uint4 xv = reinterpret_cast<const uint4*>(s_qx)[sub];
  const float xs = s_xsc[blk];

  #pragma unroll
  for (int s = 0; s < 4; ++s) {
    uint4 wa_n, wb_n;
    float sa_n = 0.0f, sb_n = 0.0f;
    if (s < 3) {
      const size_t rn0 = size_t((s + 1) * 2048 + c0);
      const size_t rn1 = size_t((s + 1) * 2048 + c1);
      wa_n = hc_nt_u4_hip(Wu_u4 + rn0 * 16 + sub);
      wb_n = hc_nt_u4_hip(Wu_u4 + rn1 * 16 + sub);
      sa_n = __half2float(__ldg(Wu_sc + rn0 * 8 + blk));
      sb_n = __half2float(__ldg(Wu_sc + rn1 * 8 + blk));
    }
    int da = 0, db = 0;
    da = yskn_hip::dp4a_ss(wa.x, xv.x, da); da = yskn_hip::dp4a_ss(wa.y, xv.y, da);
    da = yskn_hip::dp4a_ss(wa.z, xv.z, da); da = yskn_hip::dp4a_ss(wa.w, xv.w, da);
    db = yskn_hip::dp4a_ss(wb.x, xv.x, db); db = yskn_hip::dp4a_ss(wb.y, xv.y, db);
    db = yskn_hip::dp4a_ss(wb.z, xv.z, db); db = yskn_hip::dp4a_ss(wb.w, xv.w, db);
    da += __shfl_xor_sync(0xffffffffu, da, 1);
    db += __shfl_xor_sync(0xffffffffu, db, 1);
    float fa = static_cast<float>(da) * (sa * xs);
    float fb = static_cast<float>(db) * (sb * xs);
    #pragma unroll
    for (int o = 2; o <= 8; o <<= 1) {
      fa += __shfl_xor_sync(0xffffffffu, fa, o);
      fb += __shfl_xor_sync(0xffffffffu, fb, o);
    }
    if (sub == 0) {
      s_d[s][warp * 4 + half_w]     = fa;
      s_d[s][warp * 4 + 2 + half_w] = fb;
    }
    if (s < 3) { wa = wa_n; wb = wb_n; sa = sa_n; sb = sb_n; }
  }
  __syncthreads();

  if (tid < 32) {
    const int co = c_base + tid;
    const size_t hbase = size_t(t) * 8192 + co;
    float sum = (1.0f / (1.0f + expf(-s_d[0][tid]))) * Hn[hbase + 0 * 2048];
    sum = fmaf(1.0f / (1.0f + expf(-s_d[1][tid])), Hn[hbase + 1 * 2048], sum);
    sum = fmaf(1.0f / (1.0f + expf(-s_d[2][tid])), Hn[hbase + 2 * 2048], sum);
    sum = fmaf(1.0f / (1.0f + expf(-s_d[3][tid])), Hn[hbase + 3 * 2048], sum);
    const float out_v = 0.25f * sum;
    x_out[size_t(t) * 2048 + co] = out_v;
    if (x_h_out) x_h_out[size_t(t) * 2048 + co] = __float2half_rn(out_v);
    if (x_qx_out && x_xsc_out) {
      const float am = q4_warp_max(fabsf(out_v));
      const float sc = am * (1.0f / 127.0f);
      const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      const int qi = max(-127, min(127, __float2int_rn(out_v * inv)));
      const uint32_t q0 = uint32_t(qi) & 0xFFu;
      const uint32_t q1 = __shfl_down_sync(0xffffffffu, q0, 1);
      const uint32_t q2 = __shfl_down_sync(0xffffffffu, q0, 2);
      const uint32_t q3 = __shfl_down_sync(0xffffffffu, q0, 3);
      if ((tid & 3) == 0) {
        x_qx_out[(size_t(t) * 64 + bid) * 8 + (tid >> 2)] =
            int32_t(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
      }
      if (tid == 0) x_xsc_out[size_t(t) * 64 + bid] = sc;
    }
  }
}
#endif

// 512 CTAs x 64 thr (2 warps/CTA, 2 cols/warp = 12 CTAs/SM -> 2x MLP + 2x fewer lo256 L1 reads!)
template <bool UsePDL>
__global__ void __launch_bounds__(64, 12) k_hc_up_mix_mean_nvfp4_pdl(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, const float* __restrict__ Wout,
    const float* __restrict__ Hn, const __half2* __restrict__ lo256_h2,
    float* __restrict__ x_out, __half* __restrict__ x_h_out) {
  const int t = blockIdx.y;
  const int warp = threadIdx.x >> 5;  // 0..1
  const int lane = threadIdx.x & 31;
  const int c0 = (blockIdx.x * 2 + warp) * 2;
  const int c1 = c0 + 1;
  const int stream = lane >> 3;
  const int sub = lane & 7;
  const int row0 = stream * 2048 + c0;
  const int row1 = stream * 2048 + c1;

  // Prefetch BOTH cols' streaming weights (L2::evict_first on sm_90+) + scales + Wout + Hn BEFORE PDL wait!
  const uint4 wv0 = hc_ldl2ef_u4(reinterpret_cast<const uint4*>(W + size_t(row0) * 128) + sub);
  const uint16_t sv0 = __ldg(reinterpret_cast<const uint16_t*>(Ws + size_t(row0) * 16) + sub);
  const uint4 wv1 = hc_ldl2ef_u4(reinterpret_cast<const uint4*>(W + size_t(row1) * 128) + sub);
  const uint16_t sv1 = __ldg(reinterpret_cast<const uint16_t*>(Ws + size_t(row1) * 16) + sub);
  const float outer = __ldg(Wout);
  const float hn0 = (sub == 0)
                        ? (UsePDL ? q4_ldcg_f32(Hn + (size_t(t) * 4 + stream) * 2048 + c0)
                                  : Hn[(size_t(t) * 4 + stream) * 2048 + c0])
                        : 0.0f;
  const float hn1 = (sub == 0)
                        ? (UsePDL ? q4_ldcg_f32(Hn + (size_t(t) * 4 + stream) * 2048 + c1)
                                  : Hn[(size_t(t) * 4 + stream) * 2048 + c1])
                        : 0.0f;

  if constexpr (UsePDL) q4_pdl_wait();

  // Load lo256_h2 ONCE via coherent L1 (ca) and reuse across BOTH columns!
  const uint4* lx4 = reinterpret_cast<const uint4*>(lo256_h2 + size_t(t) * 128 + sub * 16);
  const uint4 a0 = q4_ldca_u4(lx4 + 0), a1 = q4_ldca_u4(lx4 + 1), a2 = q4_ldca_u4(lx4 + 2), a3 = q4_ldca_u4(lx4 + 3);
  const float2 sc0 = q4_e4m3x2_f2(sv0);
  const float2 sc1 = q4_e4m3x2_f2(sv1);
  float v0 = fmaf(q4_fp4_dot16_h2_u4(wv0.x, wv0.y, a0, a1), sc0.x,
                  q4_fp4_dot16_h2_u4(wv0.z, wv0.w, a2, a3) * sc0.y);
  float v1 = fmaf(q4_fp4_dot16_h2_u4(wv1.x, wv1.y, a0, a1), sc1.x,
                  q4_fp4_dot16_h2_u4(wv1.z, wv1.w, a2, a3) * sc1.y);
  if constexpr (UsePDL) q4_pdl_trigger();

  v0 += __shfl_xor_sync(0xffffffffu, v0, 4); v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
  v0 += __shfl_xor_sync(0xffffffffu, v0, 2); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
  v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 1);

  float t0 = (sub == 0) ? ((1.0f / (1.0f + expf(-(v0 * outer)))) * hn0) : 0.0f;
  float t1 = (sub == 0) ? ((1.0f / (1.0f + expf(-(v1 * outer)))) * hn1) : 0.0f;
  t0 += __shfl_xor_sync(0xffffffffu, t0, 16); t1 += __shfl_xor_sync(0xffffffffu, t1, 16);
  t0 += __shfl_xor_sync(0xffffffffu, t0, 8);  t1 += __shfl_xor_sync(0xffffffffu, t1, 8);
  if (lane == 0) {
    const float o0 = t0 * 0.25f, o1 = t1 * 0.25f;
    reinterpret_cast<float2*>(x_out + size_t(t) * 2048 + c0)[0] = make_float2(o0, o1);
    if (x_h_out) {
      reinterpret_cast<__half2*>(x_h_out + size_t(t) * 2048 + c0)[0] = __float22half2_rn(make_float2(o0, o1));
    }
  }
}

template <bool UsePDL>
__global__ void __launch_bounds__(128, 8) k_hc_up_mix_mean_bf16_pdl(
    const uint16_t* __restrict__ W,
    const float* __restrict__ Hn, const float* __restrict__ lo256,
    float* __restrict__ x_out, __half* __restrict__ x_h_out) {
  const int t = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int c = blockIdx.x * 4 + warp;
  const int stream = lane >> 3;
  const int sub = lane & 7;
  const int row = stream * 2048 + c;

  const uint4* wp = reinterpret_cast<const uint4*>(W + size_t(row) * 256);
  const float4* xp = reinterpret_cast<const float4*>(lo256 + size_t(t) * 256);
  if constexpr (UsePDL) q4_pdl_wait();
  float val = 0.0f;
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = sub * 4 + k;
    const uint4 wv = hc_ldl2ef_u4(wp + i);
    const float4 x0 = q4_ldca_f4(xp + 2 * i + 0);
    const float4 x1 = q4_ldca_f4(xp + 2 * i + 1);
    val += __uint_as_float(wv.x << 16) * x0.x + __uint_as_float(wv.x & 0xFFFF0000u) * x0.y +
           __uint_as_float(wv.y << 16) * x0.z + __uint_as_float(wv.y & 0xFFFF0000u) * x0.w +
           __uint_as_float(wv.z << 16) * x1.x + __uint_as_float(wv.z & 0xFFFF0000u) * x1.y +
           __uint_as_float(wv.w << 16) * x1.z + __uint_as_float(wv.w & 0xFFFF0000u) * x1.w;
  }
  if constexpr (UsePDL) q4_pdl_trigger();
  val += __shfl_xor_sync(0xffffffffu, val, 4);
  val += __shfl_xor_sync(0xffffffffu, val, 2);
  val += __shfl_xor_sync(0xffffffffu, val, 1);
  float term = (sub == 0)
                   ? ((1.0f / (1.0f + expf(-val))) * q4_ldca_f32(Hn + (size_t(t) * 4 + stream) * 2048 + c))
                   : 0.0f;
  term += __shfl_xor_sync(0xffffffffu, term, 16);
  term += __shfl_xor_sync(0xffffffffu, term, 8);
  if (lane == 0) {
    const float out_v = term * 0.25f;
    x_out[size_t(t) * 2048 + c] = out_v;
    if (x_h_out) x_h_out[size_t(t) * 2048 + c] = __float2half_rn(out_v);
  }
}

// ---- Zero-Copy GPU PLE N-gram Hash & Direct Host FP8 Gather ----
__global__ void k_ple_hash_gather(
    PleGpuMeta meta, const int32_t* __restrict__ d_ids, int32_t* __restrict__ d_ctx2,
    float* __restrict__ d_emb_out, __half* __restrict__ d_emb_h_out, int T) {
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  const int d = threadIdx.x;

  const int32_t eos = meta.eos_id;
  const int32_t c0 = d_ids[t];
  int32_t c1 = (t >= 1) ? d_ids[t - 1] : d_ctx2[1];
  int32_t c2 = (t >= 2) ? d_ids[t - 2] : ((t == 1) ? d_ctx2[1] : d_ctx2[0]);
  if (c1 == eos) { c1 = eos; c2 = eos; }
  else if (c2 == eos) { c2 = eos; }

  const uint64_t m0 = uint64_t(meta.mult[0]);
  const uint64_t m1 = uint64_t(meta.mult[1]);
  const uint64_t m2 = uint64_t(meta.mult[2]);
  uint64_t mixed = (uint64_t(uint32_t(c0)) * m0) ^ (uint64_t(uint32_t(c1)) * m1);
  if (h >= 8) mixed ^= (uint64_t(uint32_t(c2)) * m2);
  const int64_t row = int64_t(mixed % uint64_t(meta.vsizes[h])) + meta.offsets[h];
  float val = 0.0f;
  if (!meta.is_ple4) {
    const uint8_t b = meta.d_ple_fp8[size_t(row) * 128u + d];
    val = ple_e4m3(b) * meta.weight_scale;
  } else {
    // PLE4 66-byte record: [uint16_t scale_f16 (2B), uint8_t q[64] (128 symmetric 4-bit nibbles +8)]
    const uint8_t* rec = meta.d_ple_fp8 + size_t(row) * 66u;
    uint16_t s16 = uint16_t(rec[0]) | (uint16_t(rec[1]) << 8);
    const float sc = __half2float(__ushort_as_half(s16));
    const uint8_t qb = rec[2 + (d >> 1)];
    const int nib = (d & 1) ? int(qb >> 4) : int(qb & 0x0Fu);
    val = float(nib - 8) * sc;
  }
  const size_t idx = size_t(t) * 2048u + h * 128 + d;
  d_emb_out[idx] = val;
  if (d_emb_h_out) d_emb_h_out[idx] = __float2half_rn(val);
}

__global__ void k_ple_ctx_update(const int32_t* __restrict__ d_ids, int32_t* __restrict__ d_ctx2, int T) {
  if (threadIdx.x != 0) return;
  if (T >= 2) {
    d_ctx2[0] = d_ids[T - 2];
    d_ctx2[1] = d_ids[T - 1];
  } else if (T == 1) {
    d_ctx2[0] = d_ctx2[1];
    d_ctx2[1] = d_ids[0];
  }
}

__global__ void k_ple_gate_and_norm(
    const float* __restrict__ H, const float* __restrict__ ple_key, const float* __restrict__ ple_val,
    const float* __restrict__ wk, const float* __restrict__ wq, const float* __restrict__ wc,
    float* __restrict__ gv_out, float* __restrict__ gvn_out, float eps) {
  __shared__ float s0[8], s1[8], s2[8];
  const int s = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  constexpr int H_dim = 2048;
  const size_t base = (size_t(t) * 4 + s) * H_dim;
  const float* hs = H + base;
  const float* ks = ple_key + base;
  const float* vt = ple_val + size_t(t) * H_dim;
  const float* w_k = wk + size_t(s) * H_dim;
  const float* w_q = wq + size_t(s) * H_dim;
  const float* w_c = wc + size_t(s) * H_dim;

  float sk = 0.0f, sq = 0.0f;
  for (int c = tid; c < H_dim; c += 256) {
    const float kv = ks[c], qv = hs[c];
    sk += kv * kv;
    sq += qv * qv;
  }
  sk = q4_warp_sum(sk); sq = q4_warp_sum(sq);
  if ((tid & 31) == 0) { s0[tid >> 5] = sk; s1[tid >> 5] = sq; }
  __syncthreads();
  float tk = 0.0f, tq = 0.0f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) { tk += s0[k]; tq += s1[k]; }
  __syncthreads();  // Finish all norm reads before any warp reuses s0 for dot partials.
  const float rk = rsqrtf(tk * (1.0f / 2048.0f) + eps);
  const float rq = rsqrtf(tq * (1.0f / 2048.0f) + eps);

  float dot = 0.0f, sv = 0.0f;
  for (int c = tid; c < H_dim; c += 256) {
    const float kn = ks[c] * rk * w_k[c];
    const float qn = hs[c] * rq * w_q[c];
    dot += kn * qn;
    const float vv = vt[c];
    sv += vv * vv;
  }
  dot = q4_warp_sum(dot); sv = q4_warp_sum(sv);
  if ((tid & 31) == 0) { s0[tid >> 5] = dot; s2[tid >> 5] = sv; }
  __syncthreads();
  float td = 0.0f, tv = 0.0f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) { td += s0[k]; tv += s2[k]; }

  const float sc = td * 0.02209708691207961f;
  const float sg_in = copysignf(sqrtf(fmaxf(fabsf(sc), 1e-6f)), sc);
  const float g = 1.0f / (1.0f + expf(-sg_in));
  const float rgv = rsqrtf((g * g) * (tv * (1.0f / 2048.0f)) + eps);
  float* gv_s = gv_out + base;
  float* gvn_s = gvn_out + base;
  for (int c = tid; c < H_dim; c += 256) {
    const float gv = g * vt[c];
    gv_s[c] = gv;
    gvn_s[c] = gv * rgv * w_c[c];
  }
}

template <bool WriteState = true>
__global__ void k_ple_dilated_conv_add(
    float* __restrict__ H, const float* __restrict__ gv, const float* __restrict__ gvn,
    const float* __restrict__ cw, float* __restrict__ state, int T) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= 8192) return;
  const float w0 = cw[c * 4 + 0];
  const float w1 = cw[c * 4 + 1];
  const float w2 = cw[c * 4 + 2];
  const float w3 = cw[c * 4 + 3];
  float st[9];
  float* st_ptr = state + size_t(c) * 9;
  #pragma unroll
  for (int i = 0; i < 9; ++i) st[i] = st_ptr[i];

  for (int t = 0; t < T; ++t) {
    const size_t idx = size_t(t) * 8192 + c;
    const float x = gvn[idx];
    const float y = w0 * st[0] + w1 * st[3] + w2 * st[6] + w3 * x;
    const float act = y / (1.0f + expf(-y));
    H[idx] += gv[idx] + act;
    #pragma unroll
    for (int i = 0; i < 8; ++i) st[i] = st[i + 1];
    st[8] = x;
  }
  if constexpr (WriteState) {
    #pragma unroll
    for (int i = 0; i < 9; ++i) st_ptr[i] = st[i];
  }
}

}  // namespace

void launch_q4_hc_norm(const float* H, const float* w_norm_1plus,
                       float* Hn, __half* Hn_h, int32_t* Hn_qx, float* Hn_xsc,
                       int T, int H_dim, int hc, float eps, cudaStream_t s,
                       const uint16_t* next_w_inj, float* inj_part4_out,
                       bool hn_fp8_out, float* r_inv_out) {
#if defined(YSKN_HIP_RDNA4)
  if (Hn_qx != nullptr && next_w_inj != nullptr && inj_part4_out != nullptr && hc == 4 && H_dim == 2048) {
    if (hn_fp8_out) {
      if (Hn != nullptr) {
        k_hc_grouped_norm_q8_inj_hip<true, true, true><<<dim3(4, T), 512, 0, s>>>(
            H, w_norm_1plus, next_w_inj, Hn, Hn_h, Hn_qx, Hn_xsc, inj_part4_out, eps, r_inv_out);
      } else if (Hn_h != nullptr) {
        k_hc_grouped_norm_q8_inj_hip<false, true, true><<<dim3(4, T), 512, 0, s>>>(
            H, w_norm_1plus, next_w_inj, nullptr, Hn_h, Hn_qx, Hn_xsc, inj_part4_out, eps, r_inv_out);
      } else {
        k_hc_grouped_norm_q8_inj_hip<false, true, false><<<dim3(4, T), 512, 0, s>>>(
            H, w_norm_1plus, next_w_inj, nullptr, nullptr, Hn_qx, Hn_xsc, inj_part4_out, eps, r_inv_out);
      }
    } else if (Hn != nullptr) {
      k_hc_grouped_norm_q8_inj_hip<true, false, true><<<dim3(4, T), 512, 0, s>>>(
          H, w_norm_1plus, next_w_inj, Hn, Hn_h, Hn_qx, Hn_xsc, inj_part4_out, eps, r_inv_out);
    } else {
      k_hc_grouped_norm_q8_inj_hip<false, false, true><<<dim3(4, T), 512, 0, s>>>(
          H, w_norm_1plus, next_w_inj, nullptr, Hn_h, Hn_qx, Hn_xsc, inj_part4_out, eps, r_inv_out);
    }
    return;
  }
#else
  (void)next_w_inj; (void)inj_part4_out; (void)hn_fp8_out; (void)r_inv_out;
#endif
  const bool pdl1 = (T <= 8 && q4_pdl_enabled(1));
  if (Hn_qx == nullptr) {
    if (pdl1) {
      q4_launch_pdl<1>(dim3(hc, T), dim3(512), 0, s, k_hc_grouped_norm_f4<true>,
                       H, w_norm_1plus, Hn, Hn_h, H_dim, hc, eps);
    } else {
      k_hc_grouped_norm_f4<false><<<dim3(hc, T), 512, 0, s>>>(H, w_norm_1plus, Hn, Hn_h, H_dim, hc, eps);
    }
  } else {
    if (pdl1) {
      q4_launch_pdl<1>(dim3(hc, T), dim3(512), 0, s, k_hc_grouped_norm_q8<true>,
                       H, w_norm_1plus, Hn, Hn_h, Hn_qx, Hn_xsc, H_dim, hc, eps);
    } else {
      k_hc_grouped_norm_q8<false><<<dim3(hc, T), 512, 0, s>>>(H, w_norm_1plus, Hn, Hn_h, Hn_qx, Hn_xsc, H_dim, hc, eps);
    }
  }
}

void launch_q4_hc_down_inj_act(const Q4Weight& down_w, const Q4Weight* inj_bf16_opt,
                               const float* Hn, const __half* Hn_h, const int32_t* Hn_qx, const float* Hn_xsc,
                               float* lo_out, __half* lo_h_out, float* inj_out_opt,
                               int T, cudaStream_t s) {
  const int gx = 256 + (inj_bf16_opt ? 4 : 0);
  const uint16_t* winj = inj_bf16_opt ? static_cast<const uint16_t*>(inj_bf16_opt->data) : nullptr;
  const bool pdl1 = (T == 1 && q4_pdl_enabled(1));
  if (down_w.dtype == 2) {
#if defined(YSKN_HIP_RDNA4)
    k_hc_down_inj_q8_m1_hip<<<dim3(gx, T), 128, 0, s>>>(
        static_cast<const int8_t*>(down_w.data), static_cast<const __half*>(down_w.scale),
        winj, Hn, Hn_qx, Hn_xsc, lo_out, lo_h_out, inj_out_opt);
#else
    if (pdl1) {
      q4_launch_pdl<1>(dim3(gx, 1), dim3(128), 0, s, k_hc_down_inj_q8_pdl<true>,
                       static_cast<const int8_t*>(down_w.data), static_cast<const __half*>(down_w.scale),
                       winj, Hn, Hn_qx, Hn_xsc, lo_out, lo_h_out, inj_out_opt);
    } else {
      k_hc_down_inj_q8_pdl<false><<<dim3(gx, T), 128, 0, s>>>(
          static_cast<const int8_t*>(down_w.data), static_cast<const __half*>(down_w.scale),
          winj, Hn, Hn_qx, Hn_xsc, lo_out, lo_h_out, inj_out_opt);
    }
#endif
  } else if (down_w.dtype == 3) {
    if (pdl1) {
      q4_launch_pdl<1>(dim3(gx, 1), dim3(128), 0, s, k_hc_down_inj_nvfp4_pdl<true>,
                       static_cast<const uint8_t*>(down_w.data), static_cast<const uint8_t*>(down_w.scale), down_w.outer,
                       winj, Hn, reinterpret_cast<const __half2*>(Hn_h), lo_out, lo_h_out, inj_out_opt);
    } else {
      k_hc_down_inj_nvfp4_pdl<false><<<dim3(gx, T), 128, 0, s>>>(
          static_cast<const uint8_t*>(down_w.data), static_cast<const uint8_t*>(down_w.scale), down_w.outer,
          winj, Hn, reinterpret_cast<const __half2*>(Hn_h), lo_out, lo_h_out, inj_out_opt);
    }
  } else if (down_w.dtype == 1) {
    if (pdl1) {
      q4_launch_pdl<1>(dim3(gx, 1), dim3(128), 0, s, k_hc_down_inj_bf16_pdl<true>,
                       static_cast<const uint16_t*>(down_w.data), winj, Hn, lo_out, lo_h_out, inj_out_opt);
    } else {
      k_hc_down_inj_bf16_pdl<false><<<dim3(gx, T), 128, 0, s>>>(
          static_cast<const uint16_t*>(down_w.data), winj, Hn, lo_out, lo_h_out, inj_out_opt);
    }
  } else {
    throw std::runtime_error("Unsupported hc_down dtype");
  }
}

void launch_q4_hc_up_mix_mean(const Q4Weight& up_w, const float* Hn,
                              const float* lo256, const __half* lo256_h,
                              float* x_out, __half* x_h_out, int T, cudaStream_t s,
                              int32_t* x_qx_out, float* x_xsc_out) {
  const dim3 grid(512, T);
  const bool pdl1 = (T == 1 && q4_pdl_enabled(1));
  if (up_w.dtype == 2) {
#if defined(YSKN_HIP_RDNA4)
    k_hc_up_mix_mean_q8_m1_hip<<<dim3(64, T), 256, 0, s>>>(
        static_cast<const int8_t*>(up_w.data), static_cast<const __half*>(up_w.scale),
        Hn, lo256, x_out, x_h_out, x_qx_out, x_xsc_out);
#else
    (void)x_qx_out; (void)x_xsc_out;
    if (pdl1) {
      q4_launch_pdl<1>(grid, dim3(64), 0, s, k_hc_up_mix_mean_q8_pdl<true>,
                       static_cast<const int8_t*>(up_w.data), static_cast<const __half*>(up_w.scale),
                       Hn, lo256, x_out, x_h_out);
    } else {
      k_hc_up_mix_mean_q8_pdl<false><<<grid, 64, 0, s>>>(
          static_cast<const int8_t*>(up_w.data), static_cast<const __half*>(up_w.scale),
          Hn, lo256, x_out, x_h_out);
    }
#endif
  } else if (up_w.dtype == 3) {
    if (pdl1) {
      q4_launch_pdl<1>(grid, dim3(64), 0, s, k_hc_up_mix_mean_nvfp4_pdl<true>,
                       static_cast<const uint8_t*>(up_w.data), static_cast<const uint8_t*>(up_w.scale), up_w.outer,
                       Hn, reinterpret_cast<const __half2*>(lo256_h), x_out, x_h_out);
    } else {
      k_hc_up_mix_mean_nvfp4_pdl<false><<<grid, 64, 0, s>>>(
          static_cast<const uint8_t*>(up_w.data), static_cast<const uint8_t*>(up_w.scale), up_w.outer,
          Hn, reinterpret_cast<const __half2*>(lo256_h), x_out, x_h_out);
    }
  } else if (up_w.dtype == 1) {
    if (pdl1) {
      q4_launch_pdl<1>(grid, dim3(128), 0, s, k_hc_up_mix_mean_bf16_pdl<true>,
                       static_cast<const uint16_t*>(up_w.data), Hn, lo256, x_out, x_h_out);
    } else {
      k_hc_up_mix_mean_bf16_pdl<false><<<grid, 128, 0, s>>>(
          static_cast<const uint16_t*>(up_w.data), Hn, lo256, x_out, x_h_out);
    }
  } else {
    throw std::runtime_error("Unsupported hc_up dtype");
  }
}

void launch_q4_hc_combine_norm(float* H, const float* y, const float* inj4,
                               const float* next_norm_1plus,
                               float* Hn_next, __half* Hn_h_next, int32_t* Hn_qx_next, float* Hn_xsc_next,
                               int T, int H_dim, int hc, float eps, cudaStream_t s,
                               const float* y_part1_opt,
                               const uint16_t* next_w_inj, float* inj_part4_out,
                               bool hn_fp8_out, float* r_inv_out,
                               const float* sh_out_opt, const float* sh_g_opt) {
  const bool pdl1 = (T <= 8 && q4_pdl_enabled(1));
  const bool has_p1 = (y_part1_opt != nullptr);
#if defined(YSKN_HIP_RDNA4)
  if (next_norm_1plus != nullptr && (Hn_next != nullptr || Hn_h_next != nullptr || r_inv_out != nullptr) &&
      Hn_qx_next != nullptr && next_w_inj != nullptr && inj_part4_out != nullptr && hc == 4 && H_dim == 2048) {
    if (hn_fp8_out && !has_p1) {
      const bool has_sh = (sh_out_opt != nullptr && sh_g_opt != nullptr);
      if (Hn_next != nullptr) {
        k_hc_combine_norm_f4_q8_inj_hip<false, true, true, true, false><<<dim3(4, T), 512, 0, s>>>(
            H, y, nullptr, inj4, next_norm_1plus, next_w_inj,
            Hn_next, Hn_h_next, Hn_qx_next, Hn_xsc_next, inj_part4_out, eps, r_inv_out);
      } else if (Hn_h_next != nullptr) {
        k_hc_combine_norm_f4_q8_inj_hip<false, false, true, true, false><<<dim3(4, T), 512, 0, s>>>(
            H, y, nullptr, inj4, next_norm_1plus, next_w_inj,
            nullptr, Hn_h_next, Hn_qx_next, Hn_xsc_next, inj_part4_out, eps, r_inv_out);
      } else if (has_sh) {
        k_hc_combine_norm_f4_q8_inj_hip<false, false, true, false, true><<<dim3(4, T), 512, 0, s>>>(
            H, y, nullptr, inj4, next_norm_1plus, next_w_inj,
            nullptr, nullptr, Hn_qx_next, Hn_xsc_next, inj_part4_out, eps, r_inv_out, sh_out_opt, sh_g_opt);
      } else {
        k_hc_combine_norm_f4_q8_inj_hip<false, false, true, false, false><<<dim3(4, T), 512, 0, s>>>(
            H, y, nullptr, inj4, next_norm_1plus, next_w_inj,
            nullptr, nullptr, Hn_qx_next, Hn_xsc_next, inj_part4_out, eps, r_inv_out);
      }
      return;
    }
    if (has_p1) {
      if (Hn_next != nullptr) {
        k_hc_combine_norm_f4_q8_inj_hip<true, true, false><<<dim3(4, T), 512, 0, s>>>(
            H, y, y_part1_opt, inj4, next_norm_1plus, next_w_inj,
            Hn_next, Hn_h_next, Hn_qx_next, Hn_xsc_next, inj_part4_out, eps, r_inv_out);
      } else {
        k_hc_combine_norm_f4_q8_inj_hip<true, false, false><<<dim3(4, T), 512, 0, s>>>(
            H, y, y_part1_opt, inj4, next_norm_1plus, next_w_inj,
            nullptr, Hn_h_next, Hn_qx_next, Hn_xsc_next, inj_part4_out, eps, r_inv_out);
      }
    } else {
      if (Hn_next != nullptr) {
        k_hc_combine_norm_f4_q8_inj_hip<false, true, false><<<dim3(4, T), 512, 0, s>>>(
            H, y, nullptr, inj4, next_norm_1plus, next_w_inj,
            Hn_next, Hn_h_next, Hn_qx_next, Hn_xsc_next, inj_part4_out, eps, r_inv_out);
      } else {
        k_hc_combine_norm_f4_q8_inj_hip<false, false, false><<<dim3(4, T), 512, 0, s>>>(
            H, y, nullptr, inj4, next_norm_1plus, next_w_inj,
            nullptr, Hn_h_next, Hn_qx_next, Hn_xsc_next, inj_part4_out, eps, r_inv_out);
      }
    }
    return;
  }
#else
  (void)next_w_inj; (void)inj_part4_out; (void)hn_fp8_out; (void)r_inv_out; (void)sh_out_opt; (void)sh_g_opt;
#endif
  if (Hn_qx_next == nullptr || Hn_next == nullptr) {
    if (has_p1) {
      if (pdl1) q4_launch_pdl<1>(dim3(hc, T), dim3(512), 0, s, k_hc_combine_norm_f4<true, true>,
                                 H, y, y_part1_opt, inj4, next_norm_1plus, Hn_next, Hn_h_next, H_dim, hc, eps);
      else k_hc_combine_norm_f4<true, false><<<dim3(hc, T), 512, 0, s>>>(
               H, y, y_part1_opt, inj4, next_norm_1plus, Hn_next, Hn_h_next, H_dim, hc, eps);
    } else {
      if (pdl1) q4_launch_pdl<1>(dim3(hc, T), dim3(512), 0, s, k_hc_combine_norm_f4<false, true>,
                                 H, y, nullptr, inj4, next_norm_1plus, Hn_next, Hn_h_next, H_dim, hc, eps);
      else k_hc_combine_norm_f4<false, false><<<dim3(hc, T), 512, 0, s>>>(
               H, y, nullptr, inj4, next_norm_1plus, Hn_next, Hn_h_next, H_dim, hc, eps);
    }
  } else {
    if (has_p1) {
      if (pdl1) q4_launch_pdl<1>(dim3(hc, T), dim3(512), 0, s, k_hc_combine_norm_f4_q8<true, true>,
                                 H, y, y_part1_opt, inj4, next_norm_1plus, Hn_next, Hn_h_next, Hn_qx_next, Hn_xsc_next, H_dim, hc, eps);
      else k_hc_combine_norm_f4_q8<true, false><<<dim3(hc, T), 512, 0, s>>>(
               H, y, y_part1_opt, inj4, next_norm_1plus, Hn_next, Hn_h_next, Hn_qx_next, Hn_xsc_next, H_dim, hc, eps);
    } else {
      if (pdl1) q4_launch_pdl<1>(dim3(hc, T), dim3(512), 0, s, k_hc_combine_norm_f4_q8<false, true>,
                                 H, y, nullptr, inj4, next_norm_1plus, Hn_next, Hn_h_next, Hn_qx_next, Hn_xsc_next, H_dim, hc, eps);
      else k_hc_combine_norm_f4_q8<false, false><<<dim3(hc, T), 512, 0, s>>>(
               H, y, nullptr, inj4, next_norm_1plus, Hn_next, Hn_h_next, Hn_qx_next, Hn_xsc_next, H_dim, hc, eps);
    }
  }
}

namespace {
__global__ void k_hc_post_down_inj(float* __restrict__ lo, __half* __restrict__ lo_h,
                                   float* __restrict__ inj_opt, int T) {
  const int t = blockIdx.y;
  const int i = threadIdx.x;
  if (t >= T) return;
  if (i < 256) {
    const size_t idx = size_t(t) * 256 + i;
    const float v = lo[idx] * 0.25f;
    const float act = v / (1.0f + expf(-v));
    lo[idx] = act;
    if (lo_h) lo_h[idx] = __float2half_rn(act);
  }
  if (inj_opt && i < 4) {
    const size_t idx = size_t(t) * 4 + i;
    const float v = inj_opt[idx] * 0.25f;
    inj_opt[idx] = 2.0f / (1.0f + expf(-v));
  }
}

__global__ void k_hc_post_up_mix(const float* __restrict__ gate_8192, const float* __restrict__ Hn,
                                 float* __restrict__ x_out, __half* __restrict__ x_h_out, int T) {
  const int t = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= T || c >= 2048) return;
  const float* gp = gate_8192 + size_t(t) * 8192 + c;
  const float* hp = Hn + size_t(t) * 8192 + c;
  float sum = 0.0f;
  #pragma unroll
  for (int s = 0; s < 4; ++s) {
    const float g = gp[s * 2048];
    sum += (1.0f / (1.0f + expf(-g))) * hp[s * 2048];
  }
  const float xv = sum * 0.25f;
  const size_t idx = size_t(t) * 2048 + c;
  x_out[idx] = xv;
  if (x_h_out) x_h_out[idx] = __float2half_rn(xv);
}
}  // namespace

void launch_q4_hc_post_down_inj(float* lo, __half* lo_h, float* inj_opt, int T, cudaStream_t s) {
  k_hc_post_down_inj<<<dim3(1, T), 256, 0, s>>>(lo, lo_h, inj_opt, T);
}

void launch_q4_hc_post_up_mix(const float* gate_8192, const float* Hn,
                              float* x_out, __half* x_h_out, int T, cudaStream_t s) {
  k_hc_post_up_mix<<<dim3(2048 / 256, T), 256, 0, s>>>(gate_8192, Hn, x_out, x_h_out, T);
}

void launch_q4_ple_hash_gather(const PleGpuMeta& meta, const int32_t* d_ids, int32_t* d_ple_ctx2,
                               float* d_emb_out, __half* d_emb_h_out, int T, cudaStream_t s,
                               bool update_ctx2) {
  k_ple_hash_gather<<<dim3(16, T), 128, 0, s>>>(meta, d_ids, d_ple_ctx2, d_emb_out, d_emb_h_out, T);
  if (update_ctx2) {
    k_ple_ctx_update<<<1, 1, 0, s>>>(d_ids, d_ple_ctx2, T);
  }
}

void launch_q4_ple_gate_conv(
    float* H, const float* ple_key, const float* ple_val,
    const float* norm_key_1p, const float* norm_query_1p, const float* norm_conv_1p,
    const float* conv_w, float* conv_state,
    float* gv_buf, float* gvn_buf, int T, float eps, cudaStream_t s, bool write_state) {
  k_ple_gate_and_norm<<<dim3(4, T), 256, 0, s>>>(
      H, ple_key, ple_val, norm_key_1p, norm_query_1p, norm_conv_1p, gv_buf, gvn_buf, eps);
  if (write_state) {
    k_ple_dilated_conv_add<true><<<8192 / 256, 256, 0, s>>>(H, gv_buf, gvn_buf, conv_w, conv_state, T);
  } else {
    k_ple_dilated_conv_add<false><<<8192 / 256, 256, 0, s>>>(H, gv_buf, gvn_buf, conv_w, conv_state, T);
  }
}

namespace {
// 1-Kernel In-Place PLE Conv + ctx2 Commit (zero snapshot copy, zero H2D ctx2!)
__global__ void k_ple_commit_all(float* __restrict__ conv_st, const float* gvn_8,
                                 const int32_t* d_ids, int32_t* __restrict__ d_ctx2,
                                 const int32_t* d_n_commit) {
  const int n_commit = q4_ldca_i32(d_n_commit);
  if (n_commit <= 0) return;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c == 0) {
    if (n_commit >= 2) {
      d_ctx2[0] = q4_ldca_i32(d_ids + n_commit - 2);
      d_ctx2[1] = q4_ldca_i32(d_ids + n_commit - 1);
    } else {
      d_ctx2[0] = d_ctx2[1];
      d_ctx2[1] = q4_ldca_i32(d_ids);
    }
  }
  if (c >= 8192 || !conv_st) return;
  float* st = conv_st + size_t(c) * 9;
  float orig[9];
  #pragma unroll
  for (int i = 0; i < 9; ++i) orig[i] = st[i];
  #pragma unroll
  for (int i = 0; i < 9; ++i) {
    const int idx = n_commit + i;
    st[i] = (idx < 9) ? orig[idx] : q4_ldca_f32(gvn_8 + size_t(idx - 9) * 8192 + c);
  }
}
}  // namespace

void launch_q4_ple_commit_all(float* conv_state, const float* gvn_8, const int32_t* d_ids,
                              int32_t* d_ple_ctx2, const int32_t* d_n_commit, cudaStream_t s) {
  k_ple_commit_all<<<8192 / 256, 256, 0, s>>>(conv_state, gvn_8, d_ids, d_ple_ctx2, d_n_commit);
}

}  // namespace yskn_q4
