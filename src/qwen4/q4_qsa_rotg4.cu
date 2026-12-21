// SPDX-License-Identifier: Apache-2.0
// YASAKANI Qwen4-35B-A3B v5-PDL QSA + FP8 Indexer + 4-bit RotG4-256 KV Cache (Full Blackwell PDL)
#include "q4_kernels.cuh"
#include "q4_quant_dev.cuh"
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>

namespace yskn_q4 {
namespace {

constexpr int QSA_SPLITS_DECODE = 32;
constexpr int QSA_SPLITS_PREFILL = 2;

__device__ __constant__ float R4_G4[16] = {
  -2.734375f, -2.078125f, -1.6171875f, -1.2578125f, -0.9453125f, -0.65625f, -0.38671875f, -0.126953125f,
   0.126953125f, 0.38671875f, 0.65625f, 0.9453125f, 1.2578125f, 1.6171875f, 2.078125f, 2.734375f
};
__device__ __constant__ float R4_M4[16] = {
  -15.f/5.5f, -13.f/5.5f, -11.f/5.5f, -9.f/5.5f, -7.f/5.5f, -5.f/5.5f, -3.f/5.5f, -1.f/5.5f,
    1.f/5.5f,   3.f/5.5f,   5.f/5.5f,  7.f/5.5f,  9.f/5.5f, 11.f/5.5f, 13.f/5.5f, 15.f/5.5f
};

__device__ __forceinline__ float q4_kvx_sign(int d) {
  unsigned x = unsigned(d) + 1u;
  x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
  return (x & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ uint16_t f32_to_bf16_u16(float f) {
  return q4_f32_to_bf16_u16(f);
}

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t u) {
  return q4_bf16_u16_to_f32(u);
}

#if defined(YSKN_HIP_RDNA4)
__device__ __forceinline__ uint32_t qsa_pack_bf16x2_hip(float a, float b) {
  uint32_t ua = __float_as_uint(a);
  uint32_t ub = __float_as_uint(b);
  ua += 0x7FFFu + ((ua >> 16) & 1u);
  ub += 0x7FFFu + ((ub >> 16) & 1u);
  return (ua >> 16) | (ub & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t qsa_pack_f16x2_hip(float a, float b) {
  const __half2 h2 = __float22half2_rn(make_float2(a, b));
  uint32_t u;
  memcpy(&u, &h2, 4);
  return u;
}

__device__ __forceinline__ uint4 qsa_bf16x8_to_f16x8_hip(uint4 v) {
  return make_uint4(
      qsa_pack_f16x2_hip(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xFFFF0000u)),
      qsa_pack_f16x2_hip(__uint_as_float(v.y << 16), __uint_as_float(v.y & 0xFFFF0000u)),
      qsa_pack_f16x2_hip(__uint_as_float(v.z << 16), __uint_as_float(v.z & 0xFFFF0000u)),
      qsa_pack_f16x2_hip(__uint_as_float(v.w << 16), __uint_as_float(v.w & 0xFFFF0000u)));
}

__device__ __forceinline__ uint4 rotg4_decode_8_bf16_shfl_hip(
    const uint8_t* pay128, uint64_t pk, int lane, float lut_g4, float lut_m4) {
  const uint16_t svb = uint16_t(pk & 0x7FFFu);
  if (svb == 0u) return make_uint4(0u, 0u, 0u, 0u);
  const uint32_t rg = uint32_t((pk >> (16 + 6 * (lane >> 2))) & 63ull);
  const float gsc = bf16_u16_to_f32(svb) * (float(rg) * (1.0f / 63.0f));
  const float lut = ((pk >> 15) & 1ull) ? lut_m4 : lut_g4;
  const uint32_t b4 = q4_ldca_u32(reinterpret_cast<const uint32_t*>(pay128) + lane);
  const uint32_t m  = (rg == 0u) ? 0u : 0xFFFFFFFFu;
  auto pair_bf = [&](uint32_t byte) -> uint32_t {
    const float v0 = __shfl_sync(0xffffffffu, lut, int(byte & 15u)) * gsc;
    const float v1 = __shfl_sync(0xffffffffu, lut, int((byte >> 4) & 15u)) * gsc;
    return qsa_pack_bf16x2_hip(v0, v1) & m;
  };
  return make_uint4(pair_bf(b4), pair_bf(b4 >> 8), pair_bf(b4 >> 16), pair_bf(b4 >> 24));
}

__device__ __forceinline__ uint4 rotg4_decode_8_f16_shfl_hip(
    const uint8_t* pay128, uint64_t pk, int lane, float lut_g4, float lut_m4) {
  const uint16_t svb = uint16_t(pk & 0x7FFFu);
  if (svb == 0u) return make_uint4(0u, 0u, 0u, 0u);
  const uint32_t rg = uint32_t((pk >> (16 + 6 * (lane >> 2))) & 63ull);
  const float gsc = bf16_u16_to_f32(svb) * (float(rg) * (1.0f / 63.0f));
  const float lut = ((pk >> 15) & 1ull) ? lut_m4 : lut_g4;
  const uint32_t b4 = q4_ldca_u32(reinterpret_cast<const uint32_t*>(pay128) + lane);
  const uint32_t m  = (rg == 0u) ? 0u : 0xFFFFFFFFu;
  auto pair_f16 = [&](uint32_t byte) -> uint32_t {
    const float v0 = __shfl_sync(0xffffffffu, lut, int(byte & 15u)) * gsc;
    const float v1 = __shfl_sync(0xffffffffu, lut, int((byte >> 4) & 15u)) * gsc;
    return qsa_pack_f16x2_hip(v0, v1) & m;
  };
  return make_uint4(pair_f16(b4), pair_f16(b4 >> 8), pair_f16(b4 >> 16), pair_f16(b4 >> 24));
}

__device__ __forceinline__ void qsa_bf16x8_to_f32x8_hip(uint4 v, float (&f)[8]) {
  f[0] = __uint_as_float(v.x << 16); f[1] = __uint_as_float(v.x & 0xFFFF0000u);
  f[2] = __uint_as_float(v.y << 16); f[3] = __uint_as_float(v.y & 0xFFFF0000u);
  f[4] = __uint_as_float(v.z << 16); f[5] = __uint_as_float(v.z & 0xFFFF0000u);
  f[6] = __uint_as_float(v.w << 16); f[7] = __uint_as_float(v.w & 0xFFFF0000u);
}

__device__ __forceinline__ void rotg4_decode_8_f32_shfl_hip(
    const uint8_t* pay128, uint64_t pk, int lane, float lut_g4, float lut_m4, float (&f)[8]) {
  const uint16_t svb = uint16_t(pk & 0x7FFFu);
  if (svb == 0u) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = 0.0f;
    return;
  }
  const uint32_t rg = uint32_t((pk >> (16 + 6 * (lane >> 2))) & 63ull);
  const float gsc = (rg == 0u) ? 0.0f : (bf16_u16_to_f32(svb) * (float(rg) * (1.0f / 63.0f)));
  const float lut = ((pk >> 15) & 1ull) ? lut_m4 : lut_g4;
  const uint32_t b4 = q4_ldca_u32(reinterpret_cast<const uint32_t*>(pay128) + lane);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t byte = (b4 >> (8 * i)) & 0xFFu;
    f[2 * i + 0] = __shfl_sync(0xffffffffu, lut, int(byte & 15u)) * gsc;
    f[2 * i + 1] = __shfl_sync(0xffffffffu, lut, int((byte >> 4) & 15u)) * gsc;
  }
}

__device__ __forceinline__ uint2 qsa_quant8_fp8_warp_hip(const float (&fv)[8], float& sc_out) {
  const float lm = fmaxf(
      fmaxf(fmaxf(fabsf(fv[0]), fabsf(fv[1])), fmaxf(fabsf(fv[2]), fabsf(fv[3]))),
      fmaxf(fmaxf(fabsf(fv[4]), fabsf(fv[5])), fmaxf(fabsf(fv[6]), fabsf(fv[7]))));
  const float am = q4_warp_max(lm);
  const float sc = am * (1.0f / 432.0f);
  const float inv = (sc > 1e-30f) ? (1.0f / sc) : 0.0f;
  sc_out = (sc > 1e-30f) ? sc : 0.0f;
  return make_uint2(
      yskn_hip::cvt_pk4_fp8_f32(fv[0] * inv, fv[1] * inv, fv[2] * inv, fv[3] * inv),
      yskn_hip::cvt_pk4_fp8_f32(fv[4] * inv, fv[5] * inv, fv[6] * inv, fv[7] * inv));
}
#endif

__device__ __forceinline__ float block_fwht256(float x, float* sh256, bool inverse) {
  const int d = threadIdx.x;
  sh256[d] = inverse ? x : (x * q4_kvx_sign(d));
  __syncthreads();
  #pragma unroll
  for (int h = 1; h < 256; h <<= 1) {
    const float a = sh256[d];
    const float b = sh256[d ^ h];
    __syncthreads();
    sh256[d] = (d & h) ? (b - a) : (a + b);
    __syncthreads();
  }
  float y = sh256[d] * 0.0625f;
  if (inverse) y *= q4_kvx_sign(d);
  return y;
}

__device__ __forceinline__ void rotg4_encode_256(
    float xr, uint8_t* dst_pay128, uint64_t* dst_scl) {
  __shared__ float s_gmax[8];
  __shared__ uint8_t s_q[256];
  __shared__ float s_err_g4[8], s_err_m4[8];
  const int d = threadIdx.x;
  const int g = d >> 5;
  const int lane = d & 31;

  float am = q4_warp_max(fabsf(xr));
  if (lane == 0) s_gmax[g] = am;
  __syncthreads();

  float vmax = 0.0f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) vmax = fmaxf(vmax, s_gmax[k]);

  const float sv_f = fmaxf(vmax / 2.734375f, 1e-12f);
  const uint16_t sv_b = f32_to_bf16_u16(sv_f) & 0x7FFFu;
  const float sv = bf16_u16_to_f32(sv_b);
  const float gm = s_gmax[g];
  const uint32_t rg = (sv > 0.0f) ? min(63u, max(0u, uint32_t(rintf((gm / (2.734375f * sv)) * 63.0f)))) : 0u;
  const float gscale = sv * (float(rg) * (1.0f / 63.0f));
  const float inv = (gscale > 0.0f) ? (1.0f / gscale) : 0.0f;
  const float xn = xr * inv;

  int q_g4 = 0;
  float best_g4 = 1e30f;
  #pragma unroll
  for (int c = 0; c < 16; ++c) {
    const float e = fabsf(xn - R4_G4[c]);
    if (e < best_g4) { best_g4 = e; q_g4 = c; }
  }
  int q_m4 = max(0, min(15, int(floorf(xn * 2.75f + 8.0f))));
  const float eg4 = (xn - R4_G4[q_g4]) * (xn - R4_G4[q_g4]) * (gscale * gscale);
  const float em4 = (xn - R4_M4[q_m4]) * (xn - R4_M4[q_m4]) * (gscale * gscale);

  float sg4 = q4_warp_sum(eg4), sm4 = q4_warp_sum(em4);
  if (lane == 0) { s_err_g4[g] = sg4; s_err_m4[g] = sm4; }
  __syncthreads();
  float tg4 = 0.0f, tm4 = 0.0f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) { tg4 += s_err_g4[k]; tm4 += s_err_m4[k]; }
  const uint32_t mode = (tm4 < tg4) ? 1u : 0u;
  s_q[d] = uint8_t(mode ? q_m4 : q_g4);
  __syncthreads();

  if (d < 128) dst_pay128[d] = uint8_t((s_q[2 * d + 1] << 4) | s_q[2 * d]);
  if (d == 0) {
    uint64_t pk = uint64_t(sv_b) | (uint64_t(mode) << 15);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint32_t rk = (sv > 0.0f) ? min(63u, max(0u, uint32_t(rintf((s_gmax[k] / (2.734375f * sv)) * 63.0f)))) : 0u;
      pk |= (uint64_t(rk) << (16 + 6 * k));
    }
    *dst_scl = pk;
  }
}

[[maybe_unused]] __device__ __forceinline__ float rotg4_decode_elem(
    const uint8_t* pay128, uint64_t pk, int d) {
  const uint16_t svb = uint16_t(pk & 0x7FFFu);
  if (svb == 0u) return 0.0f;
  const uint32_t rg = uint32_t((pk >> (16 + 6 * (d >> 5))) & 63ull);
  if (rg == 0u) return 0.0f;
  const int mode = int((pk >> 15) & 1ull);
  const uint8_t b = pay128[d >> 1];
  const int code = (d & 1) ? (b >> 4) : (b & 15);
  const float lv = mode ? R4_M4[code] : R4_G4[code];
  return lv * (bf16_u16_to_f32(svb) * (float(rg) * (1.0f / 63.0f)));
}

__device__ __forceinline__ uint4 rotg4_decode_8_bf16(
    const uint8_t* pay128, uint64_t pk, int lane) {
  const uint16_t svb = uint16_t(pk & 0x7FFFu);
  const uint32_t rg = uint32_t((pk >> (16 + 6 * (lane >> 2))) & 63ull);
  if (svb == 0u || rg == 0u) return make_uint4(0u, 0u, 0u, 0u);
  const float gsc = bf16_u16_to_f32(svb) * (float(rg) * (1.0f / 63.0f));
  const int mode = int((pk >> 15) & 1ull);
  const float* lut = mode ? R4_M4 : R4_G4;
  const uint32_t b4 = q4_ldca_u32(reinterpret_cast<const uint32_t*>(pay128) + lane);
  auto pair_bf = [&](uint32_t byte) -> uint32_t {
    const uint16_t h0 = f32_to_bf16_u16(lut[byte & 15u] * gsc);
    const uint16_t h1 = f32_to_bf16_u16(lut[(byte >> 4) & 15u] * gsc);
    return uint32_t(h0) | (uint32_t(h1) << 16);
  };
  return make_uint4(pair_bf(b4), pair_bf(b4 >> 8), pair_bf(b4 >> 16), pair_bf(b4 >> 24));
}

// Exact Qwen4 Interleaved 3D MRoPE for 64 rotary dims (mrope_section = [11, 11, 10], mrope_interleaved = true):
//   freq index i = d & 31 in 0..31:
//     i % 3 == 0 -> pos_t (11 dims: 0,3,6,...,30)
//     i % 3 == 1 -> pos_h (11 dims: 1,4,7,...,31)
//     i % 3 == 2 -> pos_w (10 dims: 2,5,8,...,29)
//   When pt == ph == pw (text-only), identical to standard 1D RoPE!
__device__ __forceinline__ void apply_mrope64_sh(float* sh, int pt, int ph, int pw, float rope_theta) {
  const int d = threadIdx.x;
  float rot_val = 0.0f;
  if (d < 64) {
    const int i = d & 31;
    const int rem = i % 3;
    const int pos = (rem == 0) ? pt : ((rem == 1) ? ph : pw);
    const float inv_freq = powf(rope_theta, -float(2 * i) * (1.0f / 64.0f));
    float sn, cs;
    sincosf(float(pos) * inv_freq, &sn, &cs);
    const float v_self = sh[d];
    const float v_pair = sh[d ^ 32];
    rot_val = (d < 32) ? (v_self * cs - v_pair * sn) : (v_self * cs + v_pair * sn);
  }
  __syncthreads();
  if (d < 64) sh[d] = rot_val;
}

__global__ void k_qsa_save_prefill_evictions(Q4RotG4Layer rotg4, Q4QsaPrefillView prefill) {
  const int t = blockIdx.x;
  const int head = blockIdx.y;
  const int key = prefill.pos0 + t - kQsaRing;
  const int ring_slot = key & Q4RotG4Layer::kRingMask;
  const int tag = key >= kQsaSinks ? rotg4.rtag[ring_slot] : 0;
  if (head == 0 && threadIdx.x == 0) prefill.tags[t] = tag;
  if (key < kQsaSinks || !qsa_ring_tag_matches(tag, key)) return;
  const size_t src = (size_t(head) * kQsaRing + ring_slot) * 256 + threadIdx.x;
  const size_t dst = (size_t(head) * prefill.rows + t) * 256 + threadIdx.x;
  prefill.k[dst] = rotg4.kring[src];
  prefill.v[dst] = rotg4.vring[src];
}

__device__ __forceinline__ int qsa_saved_slot(Q4QsaPrefillView prefill, int pos, int key) {
  if (!prefill.tags) return -1;
  const int slot = qsa_eviction_slot(prefill.pos0, prefill.pos0 + prefill.rows, pos, key);
  return slot >= 0 && qsa_ring_tag_matches(q4_ldca_i32(prefill.tags + slot), key) ? slot : -1;
}

__device__ __forceinline__ uint4 qsa_load_saved(
    const uint16_t* src, Q4QsaPrefillView prefill, int slot, int head, int lane) {
  return q4_ldca_u4(reinterpret_cast<const uint4*>(src + (size_t(head) * prefill.rows + slot) * 256) + lane);
}

template <bool UsePDL>
__global__ void __launch_bounds__(256, 4) k_qsa_prep_fused_pdl(
    const float* qkv_idx,
    const float* __restrict__ q_norm_1p, const float* __restrict__ k_norm_1p,
    const float* __restrict__ iq_norm_1p, const float* __restrict__ ik_norm_1p,
    const int32_t* d_pos0, int T, int max_ctx, float rope_theta, float eps,
    float* __restrict__ q_out, float* __restrict__ gate_out, float* __restrict__ iq_out,
    uint16_t* __restrict__ k_bf16, uint16_t* __restrict__ v_bf16, Q4RotG4Layer rotg4,
    uint8_t* __restrict__ kp_fp8, float* __restrict__ kp_sc,
    float* __restrict__ tail_k, int32_t* __restrict__ tail_pos0, int32_t* __restrict__ tail_len,
    float* __restrict__ tail_k_snap8, int32_t* __restrict__ tail_meta_snap8,
    const int32_t* d_mrope_pos3, int rope_delta,
    const float* idx_split_opt, Q4QsaPrefillView prefill) {
  __shared__ float sh[256];
  __shared__ float sm[8];
  const int blk = blockIdx.x;
  const int t = blockIdx.y;
  const int d = threadIdx.x;  // 0..255
  const int pos0 = UsePDL ? q4_ldcg_i32(d_pos0) : *d_pos0;
  const int pos = pos0 + t;
  const int pt = d_mrope_pos3 ? q4_ldca_i32(d_mrope_pos3 + t) : (pos + rope_delta);
  const int ph = d_mrope_pos3 ? q4_ldca_i32(d_mrope_pos3 + T + t) : pt;
  const int pw = d_mrope_pos3 ? q4_ldca_i32(d_mrope_pos3 + 2 * T + t) : pt;

  // Prefetch static norm weight BEFORE PDL wait!
  float norm_w = 1.0f;
  if (blk < 16) norm_w = __ldg(q_norm_1p + d);
  else if (blk < 18) norm_w = __ldg(k_norm_1p + d);
  else if (blk >= 20 && blk < 24 && d < 128) norm_w = __ldg(iq_norm_1p + d);
  else if (blk == 24 && d < 128) norm_w = __ldg(ik_norm_1p + d);

  if constexpr (UsePDL) q4_pdl_wait();

  const size_t qkv_stride = idx_split_opt ? 9216u : 9856u;
  const float* row = qkv_idx + size_t(t) * qkv_stride;
  auto idx_row_ptr = [&](int tt) -> const float* {
    return idx_split_opt ? (idx_split_opt + size_t(tt) * 640u)
                         : (qkv_idx + size_t(tt) * 9856u + 9216u);
  };

  if (blk < 16) {
    const float qv = q4_ldca_f32(row + blk * 512 + d);
    const float gv = q4_ldca_f32(row + blk * 512 + 256 + d);
    gate_out[(size_t(t) * 16 + blk) * 256 + d] = gv;
    float ss = q4_warp_sum(qv * qv);
    if ((d & 31) == 0) sm[d >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) tot += sm[k];
    sh[d] = qv * rsqrtf(tot * (1.0f / 256.0f) + eps) * norm_w;
    __syncthreads();
    apply_mrope64_sh(sh, pt, ph, pw, rope_theta);
    __syncthreads();
    float qf = sh[d];
    if (rotg4.enabled) qf = block_fwht256(qf, sh, false);
    q_out[(size_t(t) * 16 + blk) * 256 + d] = qf;
    if constexpr (UsePDL) q4_pdl_trigger();
  } else if (blk < 18) {
    const int kh = blk - 16;
    const float kv = q4_ldca_f32(row + 8192 + kh * 256 + d);
    float ss = q4_warp_sum(kv * kv);
    if ((d & 31) == 0) sm[d >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) tot += sm[k];
    sh[d] = kv * rsqrtf(tot * (1.0f / 256.0f) + eps) * norm_w;
    __syncthreads();
    apply_mrope64_sh(sh, pt, ph, pw, rope_theta);
    __syncthreads();
    const float kf = sh[d];
    if (!rotg4.enabled) {
      k_bf16[(size_t(kh) * max_ctx + pos) * 256 + d] = f32_to_bf16_u16(kf);
      if constexpr (UsePDL) q4_pdl_trigger();
    } else {
      const float kr = block_fwht256(kf, sh, false);
      const uint16_t kbf = f32_to_bf16_u16(kr);
      if (pos < Q4RotG4Layer::kSinks) {
        rotg4.ksink[(size_t(kh) * Q4RotG4Layer::kSinks + pos) * 256 + d] = kbf;
      }
      // Only the last writer of each ring slot installs its KV. Earlier rows
      // save their BF16 value at the slot for the write that will evict it.
      if (t + Q4RotG4Layer::kRing >= T) {
        const int rslot = pos & Q4RotG4Layer::kRingMask;
        rotg4.kring[(size_t(kh) * Q4RotG4Layer::kRing + rslot) * 256 + d] = kbf;
        if (kh == 0 && d == 0) rotg4.rtag[rslot] = pos + 1;
      } else if (prefill.tags) {
        const int slot = t + kQsaRing;
        if (pos >= kQsaSinks) {
          prefill.k[(size_t(kh) * T + slot) * 256 + d] = kbf;
        }
        if (kh == 0 && d == 0) prefill.tags[slot] = pos + 1;
      }
      rotg4_encode_256(kr,
                       rotg4.kp + (size_t(kh) * max_ctx + pos) * 128,
                       rotg4.ks + (size_t(kh) * max_ctx + pos));
      if constexpr (UsePDL) q4_pdl_trigger();
    }
  } else if (blk < 20) {
    const int vh = blk - 18;
    const float vf = q4_ldca_f32(row + 8192 + 512 + vh * 256 + d);
    if (!rotg4.enabled) {
      v_bf16[(size_t(vh) * max_ctx + pos) * 256 + d] = f32_to_bf16_u16(vf);
      if constexpr (UsePDL) q4_pdl_trigger();
    } else {
      const float vr = block_fwht256(vf, sh, false);
      const uint16_t vbf = f32_to_bf16_u16(vr);
      if (pos < Q4RotG4Layer::kSinks) {
        rotg4.vsink[(size_t(vh) * Q4RotG4Layer::kSinks + pos) * 256 + d] = vbf;
      }
      if (t + Q4RotG4Layer::kRing >= T) {
        const int rslot = pos & Q4RotG4Layer::kRingMask;
        rotg4.vring[(size_t(vh) * Q4RotG4Layer::kRing + rslot) * 256 + d] = vbf;
      } else if (prefill.tags && pos >= kQsaSinks) {
        const int slot = t + kQsaRing;
        prefill.v[(size_t(vh) * T + slot) * 256 + d] = vbf;
      }
      rotg4_encode_256(vr,
                       rotg4.vp + (size_t(vh) * max_ctx + pos) * 128,
                       rotg4.vs + (size_t(vh) * max_ctx + pos));
      if constexpr (UsePDL) q4_pdl_trigger();
    }
  } else if (blk < 24) {
    const int h = blk - 20;
    const float v = (d < 128) ? q4_ldca_f32(idx_row_ptr(t) + h * 128 + d) : 0.0f;
    float ss = q4_warp_sum(v * v);
    if ((d & 31) == 0) sm[d >> 5] = ss;
    __syncthreads();
    const float r = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + eps);
    if (d < 128) sh[d] = v * r * norm_w;
    __syncthreads();
    apply_mrope64_sh(sh, pt, ph, pw, rope_theta);
    __syncthreads();
    if (d < 128) iq_out[(size_t(t) * 4 + h) * 128 + d] = sh[d];
    if constexpr (UsePDL) q4_pdl_trigger();
  } else {
#if defined(YSKN_HIP_RDNA4)
    if (!UsePDL && T >= 16 && !tail_k_snap8) {
      const int init_tlen = q4_ldca_i32(tail_len);
      const int n_grp = (init_tlen + T) >> 2;
      if (t >= n_grp) return;
      int tpos, tpt, tph, tpw;
      float acc;
      if (t == 0 && init_tlen > 0) {
        tpos = q4_ldca_i32(tail_pos0);
        tpt = tpos + rope_delta;
        tph = tpt;
        tpw = tpt;
        acc = (d < 128) ? q4_ldca_f32(tail_k + d) : 0.0f;
        const int need = 4 - init_tlen;
        for (int k = 0; k < need; ++k) {
          if (d < 128) acc += q4_ldca_f32(idx_row_ptr(k) + 512 + d);
        }
      } else {
        const int tt0 = t * 4 - init_tlen;
        tpos = pos0 + tt0;
        tpt = d_mrope_pos3 ? q4_ldca_i32(d_mrope_pos3 + tt0) : (tpos + rope_delta);
        tph = d_mrope_pos3 ? q4_ldca_i32(d_mrope_pos3 + T + tt0) : tpt;
        tpw = d_mrope_pos3 ? q4_ldca_i32(d_mrope_pos3 + 2 * T + tt0) : tpt;
        acc = 0.0f;
        if (d < 128) {
          acc += q4_ldca_f32(idx_row_ptr(tt0 + 0) + 512 + d);
          acc += q4_ldca_f32(idx_row_ptr(tt0 + 1) + 512 + d);
          acc += q4_ldca_f32(idx_row_ptr(tt0 + 2) + 512 + d);
          acc += q4_ldca_f32(idx_row_ptr(tt0 + 3) + 512 + d);
        }
      }
      const float mean_v = acc * 0.25f;
      float ss = q4_warp_sum(mean_v * mean_v);
      if ((d & 31) == 0) sm[d >> 5] = ss;
      __syncthreads();
      const float r = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + eps);
      if (d < 128) sh[d] = mean_v * r * norm_w;
      __syncthreads();
      apply_mrope64_sh(sh, tpt, tph, tpw, rope_theta);
      __syncthreads();
      const float val = (d < 128) ? sh[d] : 0.0f;
      float am = q4_warp_max(fabsf(val));
      if ((d & 31) == 0) sm[d >> 5] = am;
      __syncthreads();
      const float vmax = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
      const float sc = fmaxf(vmax * (1.0f / 448.0f), 1e-12f);
      const int g_idx = tpos >> 2;
      if (d < 128) {
        kp_fp8[size_t(g_idx) * 128 + d] = q4_f32_to_e4m3_u8(val / sc);
      }
      if (d == 0) kp_sc[g_idx] = sc;
      return;
    }
#endif
    if (t == 0) {
      int tlen = q4_ldca_i32(tail_len);
      int tpos = q4_ldca_i32(tail_pos0);
      int tpt = tpos + rope_delta, tph = tpt, tpw = tpt;
      float acc = (d < 128 && tlen > 0) ? q4_ldca_f32(tail_k + d) : 0.0f;
      for (int tt = 0; tt < T; ++tt) {
        const float kv = (d < 128) ? q4_ldca_f32(idx_row_ptr(tt) + 512 + d) : 0.0f;
        if (tlen == 0) {
          tpos = pos0 + tt;
          tpt = d_mrope_pos3 ? q4_ldca_i32(d_mrope_pos3 + tt) : (tpos + rope_delta);
          tph = d_mrope_pos3 ? q4_ldca_i32(d_mrope_pos3 + T + tt) : tpt;
          tpw = d_mrope_pos3 ? q4_ldca_i32(d_mrope_pos3 + 2 * T + tt) : tpt;
        }
        acc += kv;
        tlen += 1;
        if (tlen == 4) {
          const float mean_v = acc * 0.25f;
          float ss = q4_warp_sum(mean_v * mean_v);
          if ((d & 31) == 0) sm[d >> 5] = ss;
          __syncthreads();
          const float r = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + eps);
          if (d < 128) sh[d] = mean_v * r * norm_w;
          __syncthreads();
          apply_mrope64_sh(sh, tpt, tph, tpw, rope_theta);
          __syncthreads();
          const float val = (d < 128) ? sh[d] : 0.0f;
          float am = q4_warp_max(fabsf(val));
          if ((d & 31) == 0) sm[d >> 5] = am;
          __syncthreads();
          const float vmax = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
          const float sc = fmaxf(vmax * (1.0f / 448.0f), 1e-12f);
          const int g_idx = tpos >> 2;
          if (d < 128) {
            kp_fp8[size_t(g_idx) * 128 + d] = q4_f32_to_e4m3_u8(val / sc);
          }
          if (d == 0) kp_sc[g_idx] = sc;
          acc = 0.0f;
          tlen = 0;
          __syncthreads();
        }
#if defined(YSKN_HIP_RDNA4)
        if (tail_k_snap8 && tt < 16) {
#else
        if (tail_k_snap8 && tt < 8) {
#endif
          if (d < 128) tail_k_snap8[tt * 128 + d] = acc;
          if (d == 0) {
            tail_meta_snap8[tt * 2 + 0] = tpos;
            tail_meta_snap8[tt * 2 + 1] = tlen;
          }
        }
      }
      if (d < 128) tail_k[d] = acc;
      if (d == 0) {
        *tail_len = tlen;
        *tail_pos0 = tpos;
      }
      if constexpr (UsePDL) q4_pdl_trigger();
    }
  }
}

#if defined(YSKN_HIP_RDNA4)
__global__ void __launch_bounds__(128) k_qsa_prep_idx_tail_commit_hip(
    const float* __restrict__ qkv_idx, const float* __restrict__ idx_split_opt,
    const int32_t* __restrict__ d_pos0, int T,
    float* __restrict__ tail_k, int32_t* __restrict__ tail_pos0, int32_t* __restrict__ tail_len) {
  const int d = threadIdx.x;  // 0..127
  const int pos0 = *d_pos0;
  const int init_tlen = q4_ldca_i32(tail_len);
  const int total = init_tlen + T;
  const int n_grp = total >> 2;
  const int rem = total & 3;
  const int tt_rem0 = n_grp * 4 - init_tlen;
  float acc = 0.0f;
  for (int k = 0; k < rem; ++k) {
    const float* ip = idx_split_opt ? (idx_split_opt + size_t(tt_rem0 + k) * 640u)
                                    : (qkv_idx + size_t(tt_rem0 + k) * 9856u + 9216u);
    acc += q4_ldca_f32(ip + 512 + d);
  }
  tail_k[d] = acc;
  if (d == 0) {
    *tail_len = rem;
    *tail_pos0 = (rem > 0) ? (pos0 + tt_rem0) : (pos0 + tt_rem0 - 4);
  }
}
#endif

#if defined(YSKN_HIP_RDNA4)
// Exact 2-op E4M3 -> FP16 * (1/256) bit-shift unpack for all 254 finite E4M3 values (normal, subnormal, ±0).
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2_div256_hip(uint32_t b01) {
  const uint32_t p = __byte_perm(b01, 0u, 0x4140u);
  return ((p & 0x00800080u) << 8) | ((p & 0x007F007Fu) << 7);
}

// Native gfx12 FP16 WMMA QSA Indexer Score (BT=16 tokens = 64 Q-rows x BG=64 groups x BK=64, 18 KiB LDS -> 3 CTAs/WGP!).
// Zero cross-lane head reduction: each lane holds all 4 Q heads of 2 tokens for its K-group!
__global__ void __launch_bounds__(128, 3) k_qsa_idx_score_wmma_hip(
    const float* __restrict__ iq, const uint8_t* __restrict__ kp_fp8, const float* __restrict__ kp_sc,
    const int32_t* __restrict__ d_pos0, int tb, int G_cap,
    float* __restrict__ scores, int t_off) {
  const int g_base = static_cast<int>(blockIdx.x) * 64;
  const int t_base = static_cast<int>(blockIdx.y) * 16;
  const int tid    = threadIdx.x;
  const int pos0   = q4_ldca_i32(d_pos0) + t_off;
  const int t_end  = min(t_base + 16, tb);
  const int max_complete_g = (pos0 + t_end) >> 2;

  if (g_base >= max_complete_g) {
    const int n_t = t_end - t_base;
    for (int i = tid; i < n_t * 64; i += 128) {
      const int tl = i >> 6;
      const int gl = i & 63;
      const int g  = g_base + gl;
      if (g < G_cap) scores[size_t(t_base + tl) * G_cap + g] = -1e30f;
    }
    return;
  }

  __shared__ __align__(16) uint32_t s_Q[64][36];  // 9,216 B: stride 36 u32 (9 uint4) -> 0 bank conflicts on ds_read_b128!
  __shared__ __align__(16) uint32_t s_K[64][36];  // 9,216 B: stride 36 u32 (9 uint4) -> 0 bank conflicts on ds_read_b128!

  const int warp = tid >> 5;   // 0..3
  const int lane = tid & 31;   // 0..31
  const int w_q  = warp >> 1;  // 0..1 -> 32 Q-rows = 8 tokens
  const int w_g  = warp & 1;   // 0..1 -> 32 K-groups
  const int r    = lane & 15;  // 0..15
  const int h    = lane >> 4;  // 0..1

  yskn_hip::wmma_v8f acc[2][2];
  #pragma unroll
  for (int qt = 0; qt < 2; ++qt) {
    #pragma unroll
    for (int gt = 0; gt < 2; ++gt) acc[qt][gt] = yskn_hip::wmma_f_zero();
  }

  #pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    const int k_off = ks * 64;

    // 1. Load 64 Q-rows x 64 floats -> FP16x2 into s_Q[64][32]
    #pragma unroll
    for (int i = tid; i < 64 * 16; i += 128) {
      const int qrow = i >> 4;
      const int q4   = i & 15;
      const int ta   = t_base + (qrow >> 2);
      if (ta < tb) {
        const float4 fv = q4_ldca_f4(reinterpret_cast<const float4*>(
            iq + (size_t(ta) * 4 + (qrow & 3)) * 128 + k_off) + q4);
        const __half2 h01 = __float22half2_rn(make_float2(fv.x, fv.y));
        const __half2 h23 = __float22half2_rn(make_float2(fv.z, fv.w));
        uint32_t u01, u23;
        memcpy(&u01, &h01, 4);
        memcpy(&u23, &h23, 4);
        reinterpret_cast<uint2*>(s_Q[qrow])[q4] = make_uint2(u01, u23);
      } else {
        reinterpret_cast<uint2*>(s_Q[qrow])[q4] = make_uint2(0u, 0u);
      }
    }

    // 2. Load 64 K-groups x 64 E4M3 bytes -> exact FP16*1/256 into s_K[64][32]
    #pragma unroll
    for (int i = tid; i < 64 * 4; i += 128) {
      const int gl = i >> 2;
      const int q  = i & 3;
      const int g  = g_base + gl;
      const uint4 kb = (g < G_cap && g < max_complete_g)
          ? q4_ldca_u4(reinterpret_cast<const uint4*>(kp_fp8 + size_t(g) * 128 + k_off) + q)
          : make_uint4(0u, 0u, 0u, 0u);
      const uint4 kh0 = make_uint4(
          e4m3x2_to_f16x2_div256_hip(kb.x),
          e4m3x2_to_f16x2_div256_hip(kb.x >> 16),
          e4m3x2_to_f16x2_div256_hip(kb.y),
          e4m3x2_to_f16x2_div256_hip(kb.y >> 16));
      const uint4 kh1 = make_uint4(
          e4m3x2_to_f16x2_div256_hip(kb.z),
          e4m3x2_to_f16x2_div256_hip(kb.z >> 16),
          e4m3x2_to_f16x2_div256_hip(kb.w),
          e4m3x2_to_f16x2_div256_hip(kb.w >> 16));
      reinterpret_cast<uint4*>(s_K[gl])[q * 2 + 0] = kh0;
      reinterpret_cast<uint4*>(s_K[gl])[q * 2 + 1] = kh1;
    }
    __syncthreads();

    // 3. Native gfx12 FP16 WMMA 16x16x16 (A = s_Q, B = s_K)
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const int dk = kk * 8 + h * 4;
      uint4 a[2], b[2];
      #pragma unroll
      for (int qt = 0; qt < 2; ++qt) {
        a[qt] = *reinterpret_cast<const uint4*>(&s_Q[(w_q * 2 + qt) * 16 + r][dk]);
      }
      #pragma unroll
      for (int gt = 0; gt < 2; ++gt) {
        b[gt] = *reinterpret_cast<const uint4*>(&s_K[(w_g * 2 + gt) * 16 + r][dk]);
      }
      #pragma unroll
      for (int qt = 0; qt < 2; ++qt) {
        #pragma unroll
        for (int gt = 0; gt < 2; ++gt) {
          yskn_hip::wmma_16<true>(acc[qt][gt], a[qt], b[gt]);
        }
      }
    }
    if (ks == 0) __syncthreads();
  }

  // 4. Direct in-register ReLU + 4-head sum + 256/sqrt(128) scale -> coalesced global stores!
  #pragma unroll
  for (int gt = 0; gt < 2; ++gt) {
    const int g = g_base + (w_g * 2 + gt) * 16 + r;
    if (g < G_cap) {
      const float gscale = (g < max_complete_g) ? (q4_ldca_f32(kp_sc + g) * 22.627416997969522f) : 0.0f;
      #pragma unroll
      for (int qt = 0; qt < 2; ++qt) {
        const int tl0 = (w_q * 2 + qt) * 4 + 2 * h;
        const int t0  = t_base + tl0;
        const int t1  = t0 + 1;
        if (t0 < tb) {
          const int cg0 = (pos0 + t0 + 1) >> 2;
          scores[size_t(t0) * G_cap + g] = (g < cg0)
              ? ((fmaxf(acc[qt][gt][0], 0.0f) + fmaxf(acc[qt][gt][1], 0.0f) +
                  fmaxf(acc[qt][gt][2], 0.0f) + fmaxf(acc[qt][gt][3], 0.0f)) * gscale)
              : -1e30f;
        }
        if (t1 < tb) {
          const int cg1 = (pos0 + t1 + 1) >> 2;
          scores[size_t(t1) * G_cap + g] = (g < cg1)
              ? ((fmaxf(acc[qt][gt][4], 0.0f) + fmaxf(acc[qt][gt][5], 0.0f) +
                  fmaxf(acc[qt][gt][6], 0.0f) + fmaxf(acc[qt][gt][7], 0.0f)) * gscale)
              : -1e30f;
        }
      }
    }
  }
}
#endif

template <bool UsePDL>
__global__ void __launch_bounds__(256, 4) k_qsa_idx_score_pdl(
    const float* iq, const uint8_t* kp_fp8, const float* kp_sc,
    const int32_t* d_pos0, int G_cap, float* __restrict__ scores, int t_off = 0) {
  const int g = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int t = blockIdx.y;
#if defined(YSKN_HIP_RDNA4)
  __shared__ __align__(16) float4 s_iq[4][32];
  const int tid = threadIdx.x;
  if (tid < 128) {
    s_iq[tid >> 5][tid & 31] = q4_ldca_f4(reinterpret_cast<const float4*>(iq + size_t(t) * 512) + tid);
  }
  __syncthreads();
  if (g >= G_cap) return;
  const int q_count = q4_ldca_i32(d_pos0) + t_off + t + 1;
  const int complete_g = qsa_complete_groups(q_count - 1);
  if (g >= complete_g) {
    if (lane == 0) scores[size_t(t) * G_cap + g] = -1e30f;
    return;
  }
  const float sc = q4_ldca_f32(kp_sc + g) * 256.0f;
  const uint32_t kb_u32 = q4_ldca_u32(reinterpret_cast<const uint32_t*>(kp_fp8 + size_t(g) * 128) + lane);
  const uint32_t h01_u = e4m3x2_to_f16x2_div256_hip(kb_u32);
  const uint32_t h23_u = e4m3x2_to_f16x2_div256_hip(kb_u32 >> 16);
  __half2 h01, h23;
  memcpy(&h01, &h01_u, 4);
  memcpy(&h23, &h23_u, 4);
  const float2 f01 = __half22float2(h01);
  const float2 f23 = __half22float2(h23);
  const float k0 = f01.x * sc, k1 = f01.y * sc, k2 = f23.x * sc, k3 = f23.y * sc;
  float total = 0.0f;
  #pragma unroll
  for (int h = 0; h < 4; ++h) {
    const float4 qv = s_iq[h][lane];
    float d = qv.x * k0 + qv.y * k1 + qv.z * k2 + qv.w * k3;
    d = q4_warp_sum(d);
    if (d > 0.0f) total += d;
  }
  if (lane == 0) scores[size_t(t) * G_cap + g] = total * 0.08838834764831845f;
#else
  if (g >= G_cap) return;
  if constexpr (UsePDL) q4_pdl_wait();
  const int q_count = q4_ldca_i32(d_pos0) + t_off + t + 1;
  const int complete_g = qsa_complete_groups(q_count - 1);
  if (g >= complete_g) {
    if (lane == 0) scores[size_t(t) * G_cap + g] = -1e30f;
    if constexpr (UsePDL) q4_pdl_trigger();
    return;
  }
  const float sc = q4_ldca_f32(kp_sc + g);
  const uint32_t kb_u32 = q4_ldca_u32(reinterpret_cast<const uint32_t*>(kp_fp8 + size_t(g) * 128) + lane);
  const float k0 = q4_e4m3_f32(uint8_t(kb_u32)) * sc,
              k1 = q4_e4m3_f32(uint8_t(kb_u32 >> 8)) * sc,
              k2 = q4_e4m3_f32(uint8_t(kb_u32 >> 16)) * sc,
              k3 = q4_e4m3_f32(uint8_t(kb_u32 >> 24)) * sc;
  float total = 0.0f;
  #pragma unroll
  for (int h = 0; h < 4; ++h) {
    const float4 qv = q4_ldca_f4(reinterpret_cast<const float4*>(iq + (size_t(t) * 4 + h) * 128) + lane);
    float d = qv.x * k0 + qv.y * k1 + qv.z * k2 + qv.w * k3;
    d = q4_warp_sum(d);
    if (d > 0.0f) total += d;
  }
  if (lane == 0) scores[size_t(t) * G_cap + g] = total * 0.08838834764831845f;
  if constexpr (UsePDL) q4_pdl_trigger();
#endif
}

// V100 (sm_70) HMMA.884 & AMD RDNA 3/4 v_wmma_f32_16x16x16_f16 QSA Indexer Scoring (T >= 16, LDS = 25.5 KiB)
// Computes exact ReLU-summed 4-head indexer scores [T, G_cap]; k_qsa_idx_topk512_pdl compaction stays 100% untouched!
__global__ void __launch_bounds__(128, 2) k_qsa_idx_score_wmma(
    const float* __restrict__ iq, const uint8_t* __restrict__ kp_fp8,
    const float* __restrict__ kp_sc, const int32_t* __restrict__ d_pos0,
    int T, int G_cap, float* __restrict__ scores, int t_off = 0) {
#if !Q4_HAS_SM80
  __shared__ __align__(16) __half s_k[64][136];  // 17,408 B (LD=136 halfs, 16B aligned)
  __shared__ __align__(16) __half s_q[16][136];  //  4,352 B
  __shared__ __align__(16) float  s_ep[4][256];  //  4,096 B
  __shared__ float s_ksc[64];                    //    256 B (total LDS = 25.5 KiB <= 48 KiB)

  const int g0   = static_cast<int>(blockIdx.x) * 64;
  const int t0   = static_cast<int>(blockIdx.y) * 16;
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int pos0   = q4_ldca_i32(d_pos0) + t_off;  // query row t of this call is global row t_off + t
  const int t_end  = min(T, t0 + 16);
  const int max_cg = (pos0 + t_end) >> 2;

  // Causal fast-skip: entire [64 groups x 16 tokens] tile is strictly beyond complete_g
  if (g0 >= max_cg) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int idx = lane + 32 * j;
      const int gg  = g0 + warp * 16 + (idx >> 4);
      const int gt  = t0 + (idx & 15);
      if (gt < T && gg < G_cap) scores[size_t(gt) * G_cap + gg] = -1e30f;
    }
    return;
  }

  // 1. Dequantize 64 FP8 key groups x 128 dims ONCE into FP16 s_k[64][136]
  if (tid < 64) {
    const int gg = g0 + tid;
    s_ksc[tid] = (gg < G_cap && gg < max_cg) ? q4_ldca_f32(kp_sc + gg) : 0.0f;
  }
  __syncthreads();

  const uint32_t* kp_u32 = reinterpret_cast<const uint32_t*>(kp_fp8);
  #pragma unroll
  for (int it = 0; it < 16; ++it) {
    const int idx = tid + it * 128;
    const int gl  = idx >> 5;  // 0..63
    const int d4  = idx & 31;  // 0..31
    const int gg  = g0 + gl;
    __half2* kd = reinterpret_cast<__half2*>(&s_k[gl][d4 * 4]);
    if (gg < G_cap && gg < max_cg) {
      const float sc = s_ksc[gl];
      const uint32_t kb = q4_ldca_u32(kp_u32 + size_t(gg) * 32 + d4);
      kd[0] = q4_f32x2_to_h2(q4_e4m3_f32(uint8_t(kb)) * sc,
                             q4_e4m3_f32(uint8_t(kb >> 8)) * sc);
      kd[1] = q4_f32x2_to_h2(q4_e4m3_f32(uint8_t(kb >> 16)) * sc,
                             q4_e4m3_f32(uint8_t(kb >> 24)) * sc);
    } else {
      const __half2 z = __float2half2_rn(0.0f);
      kd[0] = z; kd[1] = z;
    }
  }

  float tot[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) tot[j] = 0.0f;

  const float4* iq_f4 = reinterpret_cast<const float4*>(iq);
  #pragma unroll 1
  for (int h = 0; h < 4; ++h) {
    // 2. Stage 16 tokens x 128 dims of head h into FP16 s_q[16][136]
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * 128;
      const int tl  = idx >> 5;  // 0..15
      const int d4  = idx & 31;  // 0..31
      const int gt  = t0 + tl;
      __half2* qd = reinterpret_cast<__half2*>(&s_q[tl][d4 * 4]);
      if (gt < T) {
        const float4 fv = q4_ldca_f4(iq_f4 + (size_t(gt) * 4 + h) * 32 + d4);
        qd[0] = q4_f32x2_to_h2(fv.x, fv.y);
        qd[1] = q4_f32x2_to_h2(fv.z, fv.w);
      } else {
        const __half2 z = __float2half2_rn(0.0f);
        qd[0] = z; qd[1] = z;
      }
    }
    __syncthreads();

    Q4WmmaAcc16 acc;
    q4_wmma_zero(acc);
    #pragma unroll
    for (int kk = 0; kk < 128; kk += 16) {
      q4_wmma_mma_rc_f16(acc, &s_k[warp * 16][kk], 136, &s_q[0][kk], 136);
    }
    q4_wmma_store_row_sync(s_ep[warp], acc, 16);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float v = s_ep[warp][lane + 32 * j];
      if (v > 0.0f) tot[j] += v;
    }
    __syncthreads();
  }

  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int idx = lane + 32 * j;
    const int gg  = g0 + warp * 16 + (idx >> 4);
    const int gt  = t0 + (idx & 15);
    if (gt < T && gg < G_cap) {
      const int complete_g = qsa_complete_groups(pos0 + gt);
      scores[size_t(gt) * G_cap + gg] = (gg < complete_g) ? (tot[j] * 0.08838834764831845f) : -1e30f;
    }
  }
#else
  (void)iq; (void)kp_fp8; (void)kp_sc; (void)d_pos0; (void)T; (void)G_cap; (void)scores; (void)t_off;
#endif
}

template <bool UsePDL>
#if defined(YSKN_HIP_RDNA4)
__global__ void __launch_bounds__(256, 4) k_qsa_idx_topk512_pdl(
#else
__global__ void __launch_bounds__(256, 2) k_qsa_idx_topk512_pdl(
#endif
    float* scores, const int32_t* d_pos0, int G_cap,
    int32_t* __restrict__ sel_idx, int t_off = 0) {
#if defined(YSKN_HIP_RDNA4)
  // 15.1 KiB LDS (4 CTAs/WGP = 2x occupancy), float4 vectorized, 0-barrier Pass 2 + 0-ULP bit-exact Top-512
  // Pass 1: 11-bit top histogram skipping bin==0 atomic storm (derived from complete_g - sum(bin>=1)).
  // Pass 2: barrier-free float4 streaming with __any_sync fast-skip + warp-aggregated atomicAdd.
  // LDS-only: 2x 10-bit exact radix + tie break + 512-item bitonic sort -> exact ascending g order
  __shared__ union {
    uint32_t hist11[2048];         // 8,192 B (Pass 1 & rare fallback)
    struct {
      uint32_t cand_u[1024];       // 4,096 B
      int32_t  cand_g[1024];       // 4,096 B
      uint32_t hist10[1280];       // 5,120 B (also tie-break scratch <=1024)
      int32_t  gt_g[512];          // 2,048 B (final 512 winners)
    } p2;                          // 15,360 B total
  } sm;
  __shared__ uint32_t s_wpack[2][8];
  __shared__ uint32_t s_piv_bin;
  __shared__ uint32_t s_gt_cnt;
  __shared__ uint32_t s_piv_cnt;
  __shared__ uint32_t s_prefix;
  __shared__ uint32_t s_n_gt;
  __shared__ uint32_t s_n_eq;
  __shared__ int      s_rem;

  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const uint32_t lower_mask = (1u << lane) - 1u;

  const int q_count = q4_ldca_i32(d_pos0) + t_off + t + 1;
  const int complete_g = qsa_complete_groups(q_count - 1);
  const float* sc = scores + size_t(t) * G_cap;
  int32_t* out = sel_idx + size_t(t) * 2051;

  if (complete_g <= 512) {
    for (int i = tid; i < 2048; i += 256) out[i] = (i < complete_g * 4) ? i : -1;
  } else {
    const uintptr_t sc_addr = reinterpret_cast<uintptr_t>(sc);
    const int align_g = min(complete_g, static_cast<int>(((16u - (sc_addr & 15u)) & 15u) >> 2));
    const int vec_g   = align_g + (((complete_g - align_g) >> 2) << 2);

    // Global Pass 1: 11-bit top histogram (bits 30..20), skipping bin==0 atomic storm
    #pragma unroll
    for (int i = tid; i < 2048; i += 256) sm.hist11[i] = 0u;
    __syncthreads();

    auto hist_one = [&](float sv) {
      if (sv > 0.0f) {
        const uint32_t bin = __float_as_uint(sv) >> 20;
        if (bin > 0u) atomicAdd(&sm.hist11[bin], 1u);
      }
    };
    if (tid < align_g) hist_one(q4_ldca_f32(sc + tid));
    const float4* sc4 = reinterpret_cast<const float4*>(sc + align_g);
    const int n_vec4  = (vec_g - align_g) >> 2;
    for (int i = tid; i < n_vec4; i += 256) {
      const float4 fv = sc4[i];
      hist_one(fv.x);
      hist_one(fv.y);
      hist_one(fv.z);
      hist_one(fv.w);
    }
    if (vec_g + tid < complete_g) hist_one(q4_ldca_f32(sc + vec_g + tid));
    __syncthreads();

    // Parallel coarse 8-bin sum (uses s_wpack? no, store into sm.hist11? wait: read hist11 first)
    // Store 256 coarse sums into registers -> warp-reduce or use 256-int scratch?
    // Wait: we can write 256 sums via 8-warp scan or reuse hist11 after __syncthreads()? No, tid==0 needs hist11
    // Even faster: 8 warps each scan 32 blocks (256 bins) -> s_wpack[0][warp] holds warp total, then ONLY 1 winning warp scans
    {
      const int b0 = 2047 - tid * 8;
      uint32_t c8 = 0u;
      #pragma unroll
      for (int k = 0; k < 8; ++k) c8 += sm.hist11[b0 - k];
      // Inclusive warp prefix sum of c8 (descending bin order)
      uint32_t wpref = c8;
      #pragma unroll
      for (int off = 1; off <= 16; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, wpref, off);
        if (lane >= off) wpref += up;
      }
      if (lane == 31) s_wpack[0][warp] = wpref;
      __syncthreads();

      uint32_t wbase = 0u, tot_pos = 0u;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        const uint32_t v = s_wpack[0][w];
        if (w < warp) wbase += v;
        tot_pos += v;
      }
      const uint32_t acc_hi = wbase + wpref;
      const uint32_t acc_lo = acc_hi - c8;
      if (acc_lo < 512u && acc_hi >= 512u) {
        uint32_t acc = acc_lo;
        for (int k = 0; k < 8; ++k) {
          const uint32_t cnt = sm.hist11[b0 - k];
          if (acc + cnt >= 512u) {
            s_piv_bin = static_cast<uint32_t>(b0 - k);
            s_gt_cnt  = acc;
            s_piv_cnt = cnt;
            break;
          }
          acc += cnt;
        }
      } else if (tid == 0 && tot_pos < 512u) {
        s_piv_bin = 0u;
        s_gt_cnt  = tot_pos;
        s_piv_cnt = static_cast<uint32_t>(complete_g) - tot_pos;
      }
      if (tid == 0) {
        s_n_gt = 0u;
        s_n_eq = 0u;
      }
    }
    __syncthreads();

    const uint32_t piv = s_piv_bin;
    const uint32_t piv_cnt = s_piv_cnt;

    if (piv_cnt <= 1024u) {
      // Global Pass 2: ZERO-BARRIER float4 streaming + __any_sync fast-skip + warp-aggregated atomicAdd
      auto emit_lane = [&](bool valid, int g, float sv) {
        uint32_t u = 0u;
        bool is_gt = false, is_eq = false;
        if (valid) {
          u = (sv > 0.0f) ? __float_as_uint(sv) : 0u;
          const uint32_t bin = u >> 20;
          is_gt = (bin > piv);
          is_eq = (bin == piv);
        }
        const uint32_t m_gt = __ballot_sync(0xffffffffu, is_gt);
        if (m_gt) {
          uint32_t base = 0u;
          if (lane == 0) base = atomicAdd(&s_n_gt, static_cast<uint32_t>(__popc(m_gt)));
          base = __shfl_sync(0xffffffffu, base, 0);
          if (is_gt) sm.p2.gt_g[base + static_cast<uint32_t>(__popc(m_gt & lower_mask))] = g;
        }
        const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
        if (m_eq) {
          uint32_t base = 0u;
          if (lane == 0) base = atomicAdd(&s_n_eq, static_cast<uint32_t>(__popc(m_eq)));
          base = __shfl_sync(0xffffffffu, base, 0);
          if (is_eq) {
            const uint32_t slot = base + static_cast<uint32_t>(__popc(m_eq & lower_mask));
            sm.p2.cand_u[slot] = u;
            sm.p2.cand_g[slot] = g;
          }
        }
      };

      if (align_g > 0) emit_lane(tid < align_g, tid, (tid < align_g) ? q4_ldca_f32(sc + tid) : 0.0f);

      const uint32_t piv_lo_u = piv << 20;
      for (int i_base = 0; i_base < n_vec4; i_base += 256) {
        const int i = i_base + tid;
        float4 fv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        uint32_t hit = 0u;
        const bool in_r = (i < n_vec4);
        if (in_r) {
          fv = sc4[i];
          const uint32_t u0 = (fv.x > 0.0f) ? __float_as_uint(fv.x) : 0u;
          const uint32_t u1 = (fv.y > 0.0f) ? __float_as_uint(fv.y) : 0u;
          const uint32_t u2 = (fv.z > 0.0f) ? __float_as_uint(fv.z) : 0u;
          const uint32_t u3 = (fv.w > 0.0f) ? __float_as_uint(fv.w) : 0u;
          hit = (u0 >= piv_lo_u) | (u1 >= piv_lo_u) | (u2 >= piv_lo_u) | (u3 >= piv_lo_u);
        }
        if (__any_sync(0xffffffffu, hit != 0u)) {
          const int g0 = align_g + i * 4;
          emit_lane(in_r, g0 + 0, fv.x);
          emit_lane(in_r, g0 + 1, fv.y);
          emit_lane(in_r, g0 + 2, fv.z);
          emit_lane(in_r, g0 + 3, fv.w);
        }
      }
      if (vec_g < complete_g) {
        const int g = vec_g + tid;
        emit_lane(g < complete_g, g, (g < complete_g) ? q4_ldca_f32(sc + g) : 0.0f);
      }
      __syncthreads();

      const uint32_t n_gt = s_n_gt;
      const uint32_t n_eq = s_n_eq;
      if (tid == 0) {
        s_prefix = piv << 20;
        s_rem    = 512 - static_cast<int>(n_gt);
      }
      __syncthreads();

      // LDS-Only 2x 10-bit exact radix over sm.p2.cand_u[0..n_eq-1] (0 global reads)
      uint32_t mask = 0xFFF00000u;
      #pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int shift = (pass == 0) ? 10 : 0;
        #pragma unroll
        for (int i = tid; i < 1024; i += 256) sm.p2.hist10[i] = 0u;
        __syncthreads();

        const uint32_t pref = s_prefix;
        for (int i = tid; i < static_cast<int>(n_eq); i += 256) {
          const uint32_t u = sm.p2.cand_u[i];
          if (pass == 0 || (u & mask) == pref) {
            atomicAdd(&sm.p2.hist10[(u >> shift) & 0x3FFu], 1u);
          }
        }
        __syncthreads();

        {
          const int b0 = 1023 - tid * 4;
          const uint32_t c4 = sm.p2.hist10[b0] + sm.p2.hist10[b0 - 1] +
                              sm.p2.hist10[b0 - 2] + sm.p2.hist10[b0 - 3];
          uint32_t wpref = c4;
          #pragma unroll
          for (int off = 1; off <= 16; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, wpref, off);
            if (lane >= off) wpref += up;
          }
          if (lane == 31) s_wpack[0][warp] = wpref;
          __syncthreads();

          uint32_t wbase = 0u;
          #pragma unroll
          for (int w = 0; w < 8; ++w) if (w < warp) wbase += s_wpack[0][w];
          const uint32_t rem_u  = static_cast<uint32_t>(s_rem);
          const uint32_t acc_hi = wbase + wpref;
          const uint32_t acc_lo = acc_hi - c4;
          if (acc_lo < rem_u && acc_hi >= rem_u) {
            uint32_t acc = acc_lo;
            for (int k = 0; k < 4; ++k) {
              const uint32_t cnt = sm.p2.hist10[b0 - k];
              if (acc + cnt >= rem_u) {
                s_prefix = pref | (static_cast<uint32_t>(b0 - k) << shift);
                s_rem    = static_cast<int>(rem_u - acc);
                break;
              }
              acc += cnt;
            }
          }
        }
        mask |= (0x3FFu << shift);
        __syncthreads();
      }

      // Collect (u > thresh) into sm.p2.gt_g[n_gt..], and (u == thresh) into tie_buf (aliases sm.p2.hist10)
      int32_t* tie_buf = reinterpret_cast<int32_t*>(sm.p2.hist10);
      const uint32_t thresh  = s_prefix;
      const uint32_t need_eq = static_cast<uint32_t>(s_rem);
      if (tid == 0) s_n_eq = 0u;
      __syncthreads();

      for (int i_base = 0; i_base < static_cast<int>(n_eq); i_base += 256) {
        const int i = i_base + tid;
        bool is_gt = false, is_eq = false;
        int32_t gv = 0;
        if (i < static_cast<int>(n_eq)) {
          const uint32_t u = sm.p2.cand_u[i];
          gv    = sm.p2.cand_g[i];
          is_gt = (u > thresh);
          is_eq = (u == thresh);
        }
        const uint32_t m_gt = __ballot_sync(0xffffffffu, is_gt);
        if (m_gt) {
          uint32_t base = 0u;
          if (lane == 0) base = atomicAdd(&s_n_gt, static_cast<uint32_t>(__popc(m_gt)));
          base = __shfl_sync(0xffffffffu, base, 0);
          if (is_gt) sm.p2.gt_g[base + static_cast<uint32_t>(__popc(m_gt & lower_mask))] = gv;
        }
        const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
        if (m_eq) {
          uint32_t base = 0u;
          if (lane == 0) base = atomicAdd(&s_n_eq, static_cast<uint32_t>(__popc(m_eq)));
          base = __shfl_sync(0xffffffffu, base, 0);
          if (is_eq) tie_buf[base + static_cast<uint32_t>(__popc(m_eq & lower_mask))] = gv;
        }
      }
      __syncthreads();

      const uint32_t n_ties = s_n_eq;
      const uint32_t cur_gt = s_n_gt;
      if (n_ties > need_eq) {
        // Exact lowest-g tie breaking: pad tie_buf[n_ties..1023] with INT_MAX and 1024-item bitonic sort
        for (int i = static_cast<int>(n_ties) + tid; i < 1024; i += 256) tie_buf[i] = 0x7FFFFFFF;
        __syncthreads();
        for (int k = 2; k <= 1024; k <<= 1) {
          for (int j = k >> 1; j > 0; j >>= 1) {
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
              const int idx = tid + it * 256;
              const int p   = ((idx & ~(j - 1)) << 1) | (idx & (j - 1));
              const int q   = p | j;
              const bool asc = ((p & k) == 0);
              const int32_t a = tie_buf[p], b = tie_buf[q];
              if ((a > b) == asc) { tie_buf[p] = b; tie_buf[q] = a; }
            }
            __syncthreads();
          }
        }
      }
      for (int i = tid; i < static_cast<int>(need_eq); i += 256) {
        sm.p2.gt_g[cur_gt + i] = tie_buf[i];
      }
      __syncthreads();

      // Exact 512-element bitonic sort in LDS -> 100% bit-identical ascending g order
      for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
          const int p    = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
          const int q    = p | j;
          const bool asc = ((p & k) == 0);
          const int32_t a = sm.p2.gt_g[p], b = sm.p2.gt_g[q];
          if ((a > b) == asc) { sm.p2.gt_g[p] = b; sm.p2.gt_g[q] = a; }
          __syncthreads();
        }
      }

      #pragma unroll
      for (int slot = tid; slot < 512; slot += 256) {
        const int32_t g_val = sm.p2.gt_g[slot];
        out[4 * slot + 0] = 4 * g_val + 0;
        out[4 * slot + 1] = 4 * g_val + 1;
        out[4 * slot + 2] = 4 * g_val + 2;
        out[4 * slot + 3] = 4 * g_val + 3;
      }
      __syncthreads();
    } else {
      // Rare fallback (piv_cnt > 1024): remaining 2x 10-bit global passes + exact ascending compaction
      if (tid == 0) {
        s_prefix = piv << 20;
        s_rem    = 512 - static_cast<int>(s_gt_cnt);
      }
      __syncthreads();
      uint32_t mask = 0xFFF00000u;
      for (int pass = 0; pass < 2; ++pass) {
        const int shift = (pass == 0) ? 10 : 0;
        #pragma unroll
        for (int i = tid; i < 1024; i += 256) sm.hist11[i] = 0u;
        __syncthreads();
        const uint32_t pref = s_prefix;
        for (int g = tid; g < complete_g; g += 256) {
          const float sv = q4_ldca_f32(sc + g);
          const uint32_t u = (sv > 0.0f) ? __float_as_uint(sv) : 0u;
          if ((u & mask) == pref) atomicAdd(&sm.hist11[(u >> shift) & 0x3FFu], 1u);
        }
        __syncthreads();
        {
          const int b0 = 1023 - tid * 4;
          sm.hist11[1024 + tid] = sm.hist11[b0] + sm.hist11[b0 - 1] + sm.hist11[b0 - 2] + sm.hist11[b0 - 3];
        }
        __syncthreads();
        if (tid == 0) {
          int acc = 0;
          uint32_t p10 = 0u;
          for (int blk = 0; blk < 256; ++blk) {
            const int c4 = static_cast<int>(sm.hist11[1024 + blk]);
            if (acc + c4 >= s_rem) {
              const int b0 = 1023 - blk * 4;
              for (int k = 0; k < 4; ++k) {
                const int cnt = static_cast<int>(sm.hist11[b0 - k]);
                if (acc + cnt >= s_rem) {
                  p10 = static_cast<uint32_t>(b0 - k);
                  s_rem -= acc;
                  break;
                }
                acc += cnt;
              }
              break;
            }
            acc += c4;
          }
          s_prefix = pref | (p10 << shift);
        }
        mask |= (0x3FFu << shift);
        __syncthreads();
      }
      const uint32_t thresh = s_prefix;
      const uint32_t need_eq = static_cast<uint32_t>(s_rem);
      uint32_t written = 0u, eq_taken = 0u;
      int buf = 0;
      for (int g_base = 0; g_base < complete_g && written < 512u; g_base += 256) {
        const int g = g_base + tid;
        bool is_gt = false, is_eq = false;
        if (g < complete_g) {
          const float sv = q4_ldca_f32(sc + g);
          const uint32_t u = (sv > 0.0f) ? __float_as_uint(sv) : 0u;
          is_gt = (u > thresh);
          is_eq = (u == thresh) && (eq_taken < need_eq);
        }
        const uint32_t m_gt = __ballot_sync(0xffffffffu, is_gt);
        const uint32_t m_eq = __ballot_sync(0xffffffffu, is_eq);
        if (lane == 0) s_wpack[buf][warp] = (uint32_t(__popc(m_eq)) << 16) | uint32_t(__popc(m_gt));
        __syncthreads();
        uint32_t pref = 0u, tot = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
          const uint32_t v = s_wpack[buf][w];
          if (w < warp) pref += v;
          tot += v;
        }
        const uint32_t tile_gt = tot & 0xFFFFu;
        const uint32_t tile_eq = tot >> 16;
        const uint32_t eq_rem  = need_eq - eq_taken;
        const uint32_t take_eq = (tile_eq < eq_rem) ? tile_eq : eq_rem;
        if (is_gt || is_eq) {
          const uint32_t rank_gt = (pref & 0xFFFFu) + uint32_t(__popc(m_gt & lower_mask));
          const uint32_t rank_eq = (pref >> 16) + uint32_t(__popc(m_eq & lower_mask));
          if (is_gt || rank_eq < eq_rem) {
            const uint32_t eq_before = (rank_eq < eq_rem) ? rank_eq : eq_rem;
            const uint32_t slot = written + rank_gt + eq_before;
            if (slot < 512u) {
              out[4 * slot + 0] = 4 * g + 0;
              out[4 * slot + 1] = 4 * g + 1;
              out[4 * slot + 2] = 4 * g + 2;
              out[4 * slot + 3] = 4 * g + 3;
            }
          }
        }
        written  += tile_gt + take_eq;
        eq_taken += take_eq;
        buf ^= 1;
      }
      __syncthreads();
    }
  }
  if (tid < 3) {
    out[2048 + tid] = qsa_tail_key(q_count - 1, tid);
  }
#else
  __shared__ uint32_t hist[256];
  __shared__ uint32_t s_prefix;
  __shared__ int s_rem;

  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  if constexpr (UsePDL) q4_pdl_wait();
  const int q_count = q4_ldca_i32(d_pos0) + t_off + t + 1;
  const int complete_g = qsa_complete_groups(q_count - 1);
  const float* sc = scores + size_t(t) * G_cap;
  int32_t* out = sel_idx + size_t(t) * 2051;

  if (complete_g <= 512) {
    for (int i = tid; i < 2048; i += 256) out[i] = (i < complete_g * 4) ? i : -1;
  } else {
    if (tid == 0) { s_prefix = 0u; s_rem = 512; }
    __syncthreads();

    uint32_t mask = 0u;
    for (int byte_idx = 3; byte_idx >= 0; --byte_idx) {
      const int shift = byte_idx * 8;
      hist[tid] = 0u;
      __syncthreads();
      const uint32_t pref = s_prefix;
      for (int g = tid; g < complete_g; g += 256) {
        const float sv = q4_ldca_f32(sc + g);
        const uint32_t u = (sv > 0.0f) ? __float_as_uint(sv) : 0u;
        if ((u & mask) == pref) atomicAdd(&hist[(u >> shift) & 0xFFu], 1u);
      }
      __syncthreads();
      if (tid == 0) {
        int acc = 0;
        uint32_t piv = 0u;
        for (int b = 255; b >= 0; --b) {
          const int cnt = int(hist[b]);
          if (acc + cnt >= s_rem) {
            piv = uint32_t(b);
            s_rem -= acc;
            break;
          }
          acc += cnt;
        }
        s_prefix = pref | (piv << shift);
      }
      mask |= (0xFFu << shift);
      __syncthreads();
    }

    // 100% bit-deterministic 1-pass ascending compaction (warp ballot + double-buffered 8-warp prefix sum):
    // Emits all (u > thresh) and the lowest-index `need_eq` groups with (u == thresh) in strictly ascending `g` order.
    const uint32_t thresh = s_prefix;
    const uint32_t need_eq = uint32_t(s_rem);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lower_mask = (1u << lane) - 1u;
    uint32_t written = 0u;
    uint32_t eq_taken = 0u;
    int buf = 0;

    for (int g_base = 0; g_base < complete_g && written < 512u; g_base += 256) {
      const int g = g_base + tid;
      bool is_gt = false;
      bool is_eq = false;
      if (g < complete_g) {
        const float sv = q4_ldca_f32(sc + g);
        const uint32_t u = (sv > 0.0f) ? __float_as_uint(sv) : 0u;
        is_gt = (u > thresh);
        is_eq = (u == thresh) && (eq_taken < need_eq);
      }
      const uint32_t mask_gt = __ballot_sync(0xffffffffu, is_gt);
      const uint32_t mask_eq = __ballot_sync(0xffffffffu, is_eq);
      const uint32_t w_gt = uint32_t(__popc(mask_gt));
      const uint32_t w_eq = uint32_t(__popc(mask_eq));
      const int h_off = buf * 8;
      if (lane == 0) hist[h_off + warp] = (w_eq << 16) | w_gt;
      __syncthreads();

      uint32_t pref_pack = 0u;
      uint32_t tot_pack = 0u;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        const uint32_t v = hist[h_off + w];
        if (w < warp) pref_pack += v;
        tot_pack += v;
      }

      const uint32_t tile_gt = tot_pack & 0xFFFFu;
      const uint32_t tile_eq = tot_pack >> 16;
      const uint32_t eq_rem = need_eq - eq_taken;
      const uint32_t take_eq = (tile_eq < eq_rem) ? tile_eq : eq_rem;

      if (is_gt || is_eq) {
        const uint32_t rank_gt = (pref_pack & 0xFFFFu) + uint32_t(__popc(mask_gt & lower_mask));
        const uint32_t rank_eq = (pref_pack >> 16) + uint32_t(__popc(mask_eq & lower_mask));
        if (is_gt || rank_eq < eq_rem) {
          const uint32_t eq_before = (rank_eq < eq_rem) ? rank_eq : eq_rem;
          const uint32_t slot = written + rank_gt + eq_before;
          if (slot < 512u) {
            out[4 * slot + 0] = 4 * g + 0;
            out[4 * slot + 1] = 4 * g + 1;
            out[4 * slot + 2] = 4 * g + 2;
            out[4 * slot + 3] = 4 * g + 3;
          }
        }
      }
      written += tile_gt + take_eq;
      eq_taken += take_eq;
      buf ^= 1;
    }
    __syncthreads();
  }
  if (tid < 3) {
    out[2048 + tid] = qsa_tail_key(q_count - 1, tid);
  }
  if constexpr (UsePDL) q4_pdl_trigger();
#endif
}

// Ultra-Fast Vectorized GQA-8 Split-K QSA Attention (8x KV DRAM reuse, uint4 coalesced loads, ZERO inner sync!)
// Grid: dim3(2 KV heads, n_splits, T), Block: 256 threads = 8 warps (1 warp per Q head of kvh; 32 lanes x 8 dims = 256!)
template <bool UsePDL>
__global__ void __launch_bounds__(256, 4) k_qsa_attn_gqa8_split_pdl(
    const float* q,
    const uint16_t* k_bf16, const uint16_t* v_bf16,
    Q4RotG4Layer rotg4, const int32_t* sel_idx,
    const int32_t* d_pos0, int max_ctx, int n_splits,
    float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o,
    Q4QsaRingSnapshot ring_snapshot, Q4QsaPrefillView prefill) {
  __shared__ __align__(16) uint4 s_k[8][32];  // 8 KV tokens x 256 bf16 (32 uint4s = 4 KiB)
  __shared__ __align__(16) uint4 s_v[8][32];  // 8 KV tokens x 256 bf16 (32 uint4s = 4 KiB)
  __shared__ int32_t s_valid[8];

  const int kvh = blockIdx.x;   // 0..1
  const int sp = blockIdx.y;    // 0..n_splits-1
  const int t = blockIdx.z;     // 0..T-1
  const int warp = threadIdx.x >> 5;  // 0..7 -> Q head local idx AND tile KV slot!
  const int lane = threadIdx.x & 31;  // 0..31 -> dims [lane*8 .. lane*8+7]
  const int qh = kvh * 8 + warp;

  if constexpr (UsePDL) q4_pdl_wait();

  const int pos0 = q4_ldca_i32(d_pos0);
  const int pos = pos0 + t;
  const int T = gridDim.z;
  // A captured sparse-capable block can still contain dense rows.
  const bool sparse = sel_idx && q4_qsa_is_sparse(pos);
  const int32_t* sel_t = sparse ? sel_idx + size_t(t) * kQsaSelectedKeys : nullptr;
  const int n_kv = sparse ? kQsaSelectedKeys : (pos + 1);
  const int chunk = (n_kv + n_splits - 1) / n_splits;
  const int j0 = sp * chunk;
  const int j1 = min(n_kv, j0 + chunk);

  const float4* q4 = reinterpret_cast<const float4*>(q + (size_t(t) * 16 + qh) * 256);
  const float4 qa = q4_ldca_f4(q4 + 2 * lane + 0);
  const float4 qb = q4_ldca_f4(q4 + 2 * lane + 1);
  const float qr[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};

  const size_t kv_base = size_t(kvh) * max_ctx;
#if defined(YSKN_HIP_RDNA4)
  const float r_lut_g4 = R4_G4[lane & 15];
  const float r_lut_m4 = R4_M4[lane & 15];
#endif

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (int j_base = j0; j_base < j1; j_base += 8) {
    // 1. All 8 warps cooperatively load 8 KV tokens (warp s loads j_base + s, lane loads 8 consecutive dims!)
    const int j = j_base + warp;
    const int kp = (j < j1) ? (sel_t ? int(q4_ldca_u32(reinterpret_cast<const uint32_t*>(sel_t + j))) : j) : -1;
    if (lane == 0) s_valid[warp] = (kp >= 0) ? 1 : 0;
    if (kp >= 0) {
      uint4 kv_u4, vv_u4;
      if (!rotg4.enabled) {
        kv_u4 = q4_ldca_u4(reinterpret_cast<const uint4*>(k_bf16 + (kv_base + kp) * 256) + lane);
        vv_u4 = q4_ldca_u4(reinterpret_cast<const uint4*>(v_bf16 + (kv_base + kp) * 256) + lane);
      } else {
        const int rslot = kp & Q4RotG4Layer::kRingMask;
        if (kp < Q4RotG4Layer::kSinks) {
          kv_u4 = q4_ldca_u4(reinterpret_cast<const uint4*>(rotg4.ksink + (size_t(kvh) * Q4RotG4Layer::kSinks + kp) * 256) + lane);
          vv_u4 = q4_ldca_u4(reinterpret_cast<const uint4*>(rotg4.vsink + (size_t(kvh) * Q4RotG4Layer::kSinks + kp) * 256) + lane);
        } else if (const int row = ring_snapshot.tags ? Q4QsaRingSnapshot::row_for_key(kp, pos0, t, T) : -1;
                   row >= 0 && q4_ldca_i32(ring_snapshot.tags + row) == kp + 1) {
          const int offset = (row * 2 + kvh) * 256;
          kv_u4 = q4_ldca_u4(reinterpret_cast<const uint4*>(ring_snapshot.keys + offset) + lane);
          vv_u4 = q4_ldca_u4(reinterpret_cast<const uint4*>(ring_snapshot.values + offset) + lane);
        } else if (const int saved = qsa_saved_slot(prefill, pos, kp); saved >= 0) {
          kv_u4 = qsa_load_saved(prefill.k, prefill, saved, kvh, lane);
          vv_u4 = qsa_load_saved(prefill.v, prefill, saved, kvh, lane);
        } else if (int(q4_ldca_u32(reinterpret_cast<const uint32_t*>(rotg4.rtag + rslot))) == kp + 1) {
          kv_u4 = q4_ldca_u4(reinterpret_cast<const uint4*>(rotg4.kring + (size_t(kvh) * Q4RotG4Layer::kRing + rslot) * 256) + lane);
          vv_u4 = q4_ldca_u4(reinterpret_cast<const uint4*>(rotg4.vring + (size_t(kvh) * Q4RotG4Layer::kRing + rslot) * 256) + lane);
        } else {
          const uint64_t ks = q4_ldca_u64(rotg4.ks + kv_base + kp);
          const uint64_t vs = q4_ldca_u64(rotg4.vs + kv_base + kp);
#if defined(YSKN_HIP_RDNA4)
          kv_u4 = rotg4_decode_8_bf16_shfl_hip(rotg4.kp + (kv_base + kp) * 128, ks, lane, r_lut_g4, r_lut_m4);
          vv_u4 = rotg4_decode_8_bf16_shfl_hip(rotg4.vp + (kv_base + kp) * 128, vs, lane, r_lut_g4, r_lut_m4);
#else
          kv_u4 = rotg4_decode_8_bf16(rotg4.kp + (kv_base + kp) * 128, ks, lane);
          vv_u4 = rotg4_decode_8_bf16(rotg4.vp + (kv_base + kp) * 128, vs, lane);
#endif
        }
      }
      s_k[warp][lane] = kv_u4;
      s_v[warp][lane] = vv_u4;
    }
    __syncthreads();

    // 2. Each warp (1 Q head) processes all 8 cached KV tokens with ZERO __syncthreads()!
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (!s_valid[s]) continue;
      const uint4 kv = s_k[s][lane];
      float dot = fmaf(__uint_as_float(kv.x << 16), qr[0],
                  fmaf(__uint_as_float(kv.x & 0xFFFF0000u), qr[1],
                  fmaf(__uint_as_float(kv.y << 16), qr[2],
                  fmaf(__uint_as_float(kv.y & 0xFFFF0000u), qr[3],
                  fmaf(__uint_as_float(kv.z << 16), qr[4],
                  fmaf(__uint_as_float(kv.z & 0xFFFF0000u), qr[5],
                  fmaf(__uint_as_float(kv.w << 16), qr[6],
                       __uint_as_float(kv.w & 0xFFFF0000u) * qr[7])))))));
      const float sc = q4_warp_sum(dot) * 0.0625f;

      const float m_new = fmaxf(m_max, sc);
      const float alpha = expf(m_max - m_new);
      const float p = expf(sc - m_new);
      l_sum = fmaf(l_sum, alpha, p);
      m_max = m_new;

      const uint4 vv = s_v[s][lane];
      acc[0] = fmaf(p, __uint_as_float(vv.x << 16), acc[0] * alpha);
      acc[1] = fmaf(p, __uint_as_float(vv.x & 0xFFFF0000u), acc[1] * alpha);
      acc[2] = fmaf(p, __uint_as_float(vv.y << 16), acc[2] * alpha);
      acc[3] = fmaf(p, __uint_as_float(vv.y & 0xFFFF0000u), acc[3] * alpha);
      acc[4] = fmaf(p, __uint_as_float(vv.z << 16), acc[4] * alpha);
      acc[5] = fmaf(p, __uint_as_float(vv.z & 0xFFFF0000u), acc[5] * alpha);
      acc[6] = fmaf(p, __uint_as_float(vv.w << 16), acc[6] * alpha);
      acc[7] = fmaf(p, __uint_as_float(vv.w & 0xFFFF0000u), acc[7] * alpha);
    }
    __syncthreads();
  }

  const size_t idx_sp = (size_t(t) * 16 + qh) * n_splits + sp;
  if (lane == 0) {
    part_m[idx_sp] = m_max;
    part_l[idx_sp] = l_sum;
  }
  float4* po4 = reinterpret_cast<float4*>(part_o + idx_sp * 256);
  po4[2 * lane + 0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  po4[2 * lane + 1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
  if constexpr (UsePDL) q4_pdl_trigger();
}

template <bool UsePDL>
__global__ void __launch_bounds__(256, 4) k_qsa_attn_combine_pdl(
    const float* part_m, const float* part_l, const float* part_o,
    const float* gate, bool rotg4_on, int n_splits, float* __restrict__ out4096, __half* __restrict__ out4096_h) {
  __shared__ float sh_o[256];
  const int qh = blockIdx.x;
  const int t = blockIdx.y;
  const int d = threadIdx.x;
  const size_t idx = (size_t(t) * 16 + qh) * 256 + d;

  // Prefetch gate (L2-coherent ldcg from QSA_prep 2+ kernels ago!) BEFORE PDL wait!
  const float gv = UsePDL ? q4_ldcg_f32(gate + idx) : gate[idx];
  const float g = 1.0f / (1.0f + expf(-gv));
  if constexpr (UsePDL) {
    q4_pdl_wait();
  }

  const size_t base = (size_t(t) * 16 + qh) * n_splits;
  float gm = -1e30f;
  for (int s = 0; s < n_splits; ++s) gm = fmaxf(gm, q4_ldca_f32(part_m + base + s));

  float gl = 0.0f;
  float go = 0.0f;
  for (int s = 0; s < n_splits; ++s) {
    const float ls = q4_ldca_f32(part_l + base + s);
    if (ls > 0.0f) {
      const float w = expf(q4_ldca_f32(part_m + base + s) - gm);
      gl += ls * w;
      go += q4_ldca_f32(part_o + (base + s) * 256 + d) * w;
    }
  }
  float ov = (gl > 0.0f) ? (go / gl) : 0.0f;
  if (rotg4_on) ov = block_fwht256(ov, sh_o, true);
  const float y = ov * g;
  out4096[idx] = y;
  if (out4096_h) out4096_h[idx] = __float2half_rn(y);
  if constexpr (UsePDL) q4_pdl_trigger();
}

// ============================================================================
// Round 4 Prefill Rocket: BF16 Tensor Core FlashAttention for QSA (Dense & Sparse Top-2051!)
//   - Grid: dim3(2 KV heads, T), Block: 128 thr (4 warps), 24.6 KiB SMEM (4 CTAs/SM!)
//   - Fuses QK^T (m16n8k16 BF16 TC) + 32-KV-block Online Softmax + PV (m16n8k16 BF16 TC)
//     + In-Warp Inv-FWHT-256 + Sigmoid Output Gate -> ZERO Split-K partials, ZERO combine launch!
//   - SMEM LUT + native cvt.rn.bf16x2.f32 eliminates constant-cache replay in RotG4 KV decode!
// ============================================================================
__device__ __forceinline__ uint32_t qsa_pack_bf16x2(float a, float b) {
  return q4_pack_bf16x2_u32(a, b);
}

__device__ __forceinline__ void qsa_mma_m16n8k16_bf16(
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
  (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint4 rotg4_decode_8_bf16_smem(
    const uint8_t* pay128, uint64_t pk, int lane, const float* s_g4, const float* s_m4) {
  const uint16_t svb = uint16_t(pk & 0x7FFFu);
  const uint32_t rg = uint32_t((pk >> (16 + 6 * (lane >> 2))) & 63ull);
  if (svb == 0u || rg == 0u) return make_uint4(0u, 0u, 0u, 0u);
  const float gsc = bf16_u16_to_f32(svb) * (float(rg) * (1.0f / 63.0f));
  const int mode = int((pk >> 15) & 1ull);
  const float* lut = mode ? s_m4 : s_g4;
  const uint32_t b4 = q4_ldca_u32(reinterpret_cast<const uint32_t*>(pay128) + lane);
  auto pair_bf = [&](uint32_t byte) -> uint32_t {
    return qsa_pack_bf16x2(lut[byte & 15u] * gsc, lut[(byte >> 4) & 15u] * gsc);
  };
  return make_uint4(pair_bf(b4), pair_bf(b4 >> 8), pair_bf(b4 >> 16), pair_bf(b4 >> 24));
}

__device__ __forceinline__ void qsa_wfwht256_inv(float (&v)[8], int lane) {
  #pragma unroll
  for (int h = 1; h < 32; h <<= 1) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float q = __shfl_xor_sync(0xffffffffu, v[i], h);
      v[i] = (lane & h) ? (q - v[i]) : (v[i] + q);
    }
  }
  #pragma unroll
  for (int k = 1; k < 8; k <<= 1) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (!(i & k)) {
        const float a = v[i], b = v[i | k];
        v[i]     = a + b;
        v[i | k] = a - b;
      }
    }
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i] = v[i] * 0.0625f * q4_kvx_sign(lane + 32 * i);
  }
}

#if defined(YSKN_HIP_RDNA4)
__global__ void __launch_bounds__(256) k_qsa_mark_used_kv(
    const int32_t* __restrict__ sel_idx, int total, int n_ctx, uint32_t* __restrict__ mask) {
  const int i = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  if (i >= total) return;
  const int kp = sel_idx[i];
  if (static_cast<unsigned>(kp) < static_cast<unsigned>(n_ctx)) {
    const uint32_t bit = 1u << (kp & 31);
    uint32_t* p = mask + (kp >> 5);
    if ((*p & bit) == 0u) atomicOr(p, bit);
  }
}
#endif

// 1-Pass RotG4 KV Pre-Decode into contiguous [2, n_ctx, 256] BF16 scratch (reuses idle d_qkvz_ & d_qsa_po_!).
// Eliminates 512x redundant 4-bit RotG4 KV decodes per chunk during prefill (n_ctx <= 16384)!
__global__ void __launch_bounds__(128, 8) k_qsa_rotg4_decode_all_kv(
    Q4RotG4Layer rotg4, int max_ctx, int n_ctx,
    uint16_t* __restrict__ k_dec, uint16_t* __restrict__ v_dec,
    const uint32_t* __restrict__ used_mask = nullptr) {
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
#if defined(YSKN_HIP_RDNA4)
  const float r_lut_g4 = R4_G4[lane & 15];
  const float r_lut_m4 = R4_M4[lane & 15];
#else
  (void)used_mask;
  __shared__ float s_lut_g4[16];
  __shared__ float s_lut_m4[16];
  if (tid < 16) {
    s_lut_g4[tid] = R4_G4[tid];
    s_lut_m4[tid] = R4_M4[tid];
  }
  __syncthreads();
#endif

  const int kvh = static_cast<int>(blockIdx.x);  // 0..1
  const int kp  = static_cast<int>(blockIdx.y) * 4 + warp;
  if (kp >= n_ctx) return;
#if defined(YSKN_HIP_RDNA4)
  if (used_mask && !((used_mask[kp >> 5] >> (kp & 31)) & 1u)) return;
#endif

  uint4 ku, vu;
  if (kp < Q4RotG4Layer::kSinks) {
    const size_t sidx = (size_t(kvh) * Q4RotG4Layer::kSinks + kp) * 256;
    ku = q4_ldca_u4(reinterpret_cast<const uint4*>(rotg4.ksink + sidx) + lane);
    vu = q4_ldca_u4(reinterpret_cast<const uint4*>(rotg4.vsink + sidx) + lane);
#if defined(YSKN_HIP_RDNA4)
    ku = qsa_bf16x8_to_f16x8_hip(ku);
    vu = qsa_bf16x8_to_f16x8_hip(vu);
#endif
  } else {
    const int rslot = kp & Q4RotG4Layer::kRingMask;
    if (int(q4_ldca_u32(reinterpret_cast<const uint32_t*>(rotg4.rtag + rslot))) == kp + 1) {
      const size_t ridx = (size_t(kvh) * Q4RotG4Layer::kRing + rslot) * 256;
      ku = q4_ldca_u4(reinterpret_cast<const uint4*>(rotg4.kring + ridx) + lane);
      vu = q4_ldca_u4(reinterpret_cast<const uint4*>(rotg4.vring + ridx) + lane);
#if defined(YSKN_HIP_RDNA4)
      ku = qsa_bf16x8_to_f16x8_hip(ku);
      vu = qsa_bf16x8_to_f16x8_hip(vu);
#endif
    } else {
      const size_t kv_idx = size_t(kvh) * max_ctx + kp;
#if defined(YSKN_HIP_RDNA4)
      ku = rotg4_decode_8_f16_shfl_hip(rotg4.kp + kv_idx * 128, q4_ldca_u64(rotg4.ks + kv_idx), lane, r_lut_g4, r_lut_m4);
      vu = rotg4_decode_8_f16_shfl_hip(rotg4.vp + kv_idx * 128, q4_ldca_u64(rotg4.vs + kv_idx), lane, r_lut_g4, r_lut_m4);
#else
      ku = rotg4_decode_8_bf16_smem(rotg4.kp + kv_idx * 128, q4_ldca_u64(rotg4.ks + kv_idx), lane, s_lut_g4, s_lut_m4);
      vu = rotg4_decode_8_bf16_smem(rotg4.vp + kv_idx * 128, q4_ldca_u64(rotg4.vs + kv_idx), lane, s_lut_g4, s_lut_m4);
#endif
    }
  }
  const size_t dst_off = (size_t(kvh) * n_ctx + kp) * 256;
  reinterpret_cast<uint4*>(k_dec + dst_off)[lane] = ku;
  reinterpret_cast<uint4*>(v_dec + dst_off)[lane] = vu;
}

#if defined(YSKN_HIP_RDNA4)
// 1-Pass RotG4 KV Pre-Decode directly into contiguous [2, n_ctx, 256] OCP FP8 E4M3FN + [2, n_ctx] FP32 scales
// Halves KV scratch footprint & memory traffic (260 B/tok vs 512 B/tok) and feeds 2x-rate FP8 WMMA sparse attention.
__global__ void __launch_bounds__(128, 8) k_qsa_rotg4_decode_all_kv_fp8_hip(
    Q4RotG4Layer rotg4, int max_ctx, int n_ctx, int kv_stride, Q4QsaPrefillView prefill,
    uint8_t* __restrict__ k_fp8, float* __restrict__ k_sc,
    uint8_t* __restrict__ v_fp8, float* __restrict__ v_sc,
    const uint32_t* __restrict__ used_mask) {
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float r_lut_g4 = R4_G4[lane & 15];
  const float r_lut_m4 = R4_M4[lane & 15];

  const int kvh = static_cast<int>(blockIdx.x);
  const int kp  = static_cast<int>(blockIdx.y) * 4 + warp;
  if (kp >= kv_stride) return;

  float kf[8], vf[8];
  if (kp >= n_ctx) {
    const int slot = kp - n_ctx;
    const int key = prefill.pos0 + slot - kQsaRing;
    if (key < kQsaSinks || !qsa_ring_tag_matches(q4_ldca_i32(prefill.tags + slot), key)) return;
    qsa_bf16x8_to_f32x8_hip(qsa_load_saved(prefill.k, prefill, slot, kvh, lane), kf);
    qsa_bf16x8_to_f32x8_hip(qsa_load_saved(prefill.v, prefill, slot, kvh, lane), vf);
  } else if (used_mask && !((used_mask[kp >> 5] >> (kp & 31)) & 1u)) {
    return;
  } else if (kp < Q4RotG4Layer::kSinks) {
    const size_t sidx = (size_t(kvh) * Q4RotG4Layer::kSinks + kp) * 256;
    qsa_bf16x8_to_f32x8_hip(q4_ldca_u4(reinterpret_cast<const uint4*>(rotg4.ksink + sidx) + lane), kf);
    qsa_bf16x8_to_f32x8_hip(q4_ldca_u4(reinterpret_cast<const uint4*>(rotg4.vsink + sidx) + lane), vf);
  } else {
    const int rslot = kp & Q4RotG4Layer::kRingMask;
    if (int(q4_ldca_u32(reinterpret_cast<const uint32_t*>(rotg4.rtag + rslot))) == kp + 1) {
      const size_t ridx = (size_t(kvh) * Q4RotG4Layer::kRing + rslot) * 256;
      qsa_bf16x8_to_f32x8_hip(q4_ldca_u4(reinterpret_cast<const uint4*>(rotg4.kring + ridx) + lane), kf);
      qsa_bf16x8_to_f32x8_hip(q4_ldca_u4(reinterpret_cast<const uint4*>(rotg4.vring + ridx) + lane), vf);
    } else {
      const size_t kv_idx = size_t(kvh) * max_ctx + kp;
      rotg4_decode_8_f32_shfl_hip(rotg4.kp + kv_idx * 128, q4_ldca_u64(rotg4.ks + kv_idx), lane, r_lut_g4, r_lut_m4, kf);
      rotg4_decode_8_f32_shfl_hip(rotg4.vp + kv_idx * 128, q4_ldca_u64(rotg4.vs + kv_idx), lane, r_lut_g4, r_lut_m4, vf);
    }
  }
  float ksc_val = 0.0f, vsc_val = 0.0f;
  const uint2 k_u2 = qsa_quant8_fp8_warp_hip(kf, ksc_val);
  const uint2 v_u2 = qsa_quant8_fp8_warp_hip(vf, vsc_val);
  const size_t tok_idx = size_t(kvh) * kv_stride + kp;
  reinterpret_cast<uint2*>(k_fp8 + tok_idx * 256)[lane] = k_u2;
  reinterpret_cast<uint2*>(v_fp8 + tok_idx * 256)[lane] = v_u2;
  if (lane == 0) {
    k_sc[tok_idx] = ksc_val;
    v_sc[tok_idx] = vsc_val;
  }
}

// Native gfx12 FP8 E4M3FN WMMA Sparse QSA Prefill Attention (BKV=64, 256 thr, 21.5 KiB LDS -> 3 CTAs/WGP)
// 2x WMMA rate (382 TOPS), 2x fewer loop iterations & barriers (33 vs 65), 2x smaller KV traffic,
// per-64-KV-block dynamic P*V_scale quantization preserving full FP8 dynamic range
__global__ void __launch_bounds__(256, 3) k_qsa_attn_prefill_fp8_hip(
    const float* __restrict__ q, const float* __restrict__ gate,
    const uint8_t* __restrict__ k_fp8, const float* __restrict__ k_sc,
    const uint8_t* __restrict__ v_fp8, const float* __restrict__ v_sc,
    const int32_t* __restrict__ sel_idx, const int32_t* __restrict__ d_pos0,
    int n_ctx, int kv_stride, Q4QsaPrefillView prefill, int row_offset, bool inv_fwht_out,
    float* __restrict__ out4096, __half* __restrict__ out4096_h) {
  __shared__ __align__(16) union {
    uint32_t k[64][66];         // 64 KV x 256 fp8 (+2 u32 pad -> 8B-aligned, 0 bank conflicts on uint2, 16,896 B)
    float    scores[2][8][65];  // 2 k-halves x 8 Q heads x 65 f32 (4,160 B)
    uint32_t vt[256][17];       // 256 dims x 16 u32 (64 fp8, XOR-swizzled -> 0 write conflicts, 17,408 B)
    float    out[8][256];       // Epilogue 8 Q heads x 256 f32 (8,192 B)
  } sm;
  __shared__ __align__(8) uint32_t s_q[8][66];    // 2,112 B
  __shared__ __align__(8) uint32_t s_p[8][18];    //   576 B
  __shared__ int32_t s_kp[2][64];                 //   512 B
  __shared__ float   s_ksc[2][64];                //   512 B
  __shared__ float   s_vsc[64];                   //   256 B
  __shared__ float   s_qsc[8];                    //    32 B
  __shared__ float   s_m[8];                      //    32 B
  __shared__ float   s_l[8];                      //    32 B
  __shared__ float   s_alpha[8];                  //    32 B
  __shared__ float   s_psc[8];                    //    32 B

  const int kvh  = static_cast<int>(blockIdx.x);  // 0..1
  const int t    = row_offset + static_cast<int>(blockIdx.y);
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;   // 0..7
  const int lane = tid & 31;   // 0..31
  const int r    = lane & 15;  // 0..15 (WMMA A row / B col / D col)
  const int h    = lane >> 4;  // 0..1  (WMMA k-half / D row-half)

  constexpr int n_kv = kQsaSelectedKeys;
  const int pos = q4_ldca_i32(d_pos0) + t;
  const size_t kv_base = size_t(kvh) * kv_stride;
  const int32_t* sel_t = sel_idx + size_t(t) * n_kv;
  const auto kv_index = [&](int j) {
    const int key = q4_ldca_i32(sel_t + j);
    const int saved = qsa_saved_slot(prefill, pos, key);
    return saved >= 0 ? n_ctx + saved : key;
  };

  if (tid < 8) {
    s_m[tid]     = -1e30f;
    s_l[tid]     = 0.0f;
    s_alpha[tid] = 1.0f;
    s_psc[tid]   = 0.0f;
  }
  if (tid < 64) {
    const int kp = kv_index(tid);
    s_kp[0][tid]  = kp;
    s_ksc[0][tid] = (kp >= 0) ? q4_ldca_f32(k_sc + kv_base + kp) : 0.0f;
  }

  // Stage all 8 Q heads (1 warp per Q head -> per-head FP8 quantization with 1/sqrt(256) folded into s_qsc)
  {
    const float* qp = q + (size_t(t) * 16 + kvh * 8 + warp) * 256;
    const float4 q0 = q4_ldca_f4(reinterpret_cast<const float4*>(qp) + lane * 2 + 0);
    const float4 q1 = q4_ldca_f4(reinterpret_cast<const float4*>(qp) + lane * 2 + 1);
    float qf[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    float qsc = 0.0f;
    const uint2 q_u2 = qsa_quant8_fp8_warp_hip(qf, qsc);
    reinterpret_cast<uint2*>(s_q[warp])[lane] = q_u2;
    if (lane == 0) s_qsc[warp] = qsc * 0.0625f;
  }
  __syncthreads();

  yskn_hip::wmma_v8f accO[2];
  accO[0] = yskn_hip::wmma_f_zero();
  accO[1] = yskn_hip::wmma_f_zero();

  auto load_fp8_u2 = [&](const uint8_t* base_ptr, int kp) -> uint2 {
    return (kp >= 0)
        ? *(reinterpret_cast<const uint2*>(base_ptr + (kv_base + kp) * 256) + lane)
        : make_uint2(0u, 0u);
  };

  const int wswz = lane >> 2;
  const int d_base = lane * 8;
  int kp_cur[8];
  uint2 kv_pf[8];
  #pragma unroll
  for (int s = 0; s < 8; ++s) kp_cur[s] = s_kp[0][warp * 8 + s];
  #pragma unroll
  for (int s = 0; s < 8; ++s) kv_pf[s] = load_fp8_u2(k_fp8, kp_cur[s]);
  #pragma unroll
  for (int s = 0; s < 8; ++s) reinterpret_cast<uint2*>(sm.k[warp * 8 + s])[lane] = kv_pf[s];
  __syncthreads();

  int buf = 0;
  for (int j_base = 0; j_base < n_kv; j_base += 64, buf ^= 1) {
    const int nxt = buf ^ 1;
    const bool has_next = (j_base + 64 < n_kv);

    // 1. Prefetch V[0..7], s_vsc, and next s_kp/s_ksc BEFORE QK^T WMMA
    if (tid < 64) {
      const int kp = s_kp[buf][tid];
      s_vsc[tid] = (kp >= 0) ? q4_ldca_f32(v_sc + kv_base + kp) : 0.0f;
    }
    if (has_next && tid < 64) {
      const int jn = j_base + 64 + tid;
      const int kpn = (jn < n_kv) ? kv_index(jn) : -1;
      s_kp[nxt][tid]  = kpn;
      s_ksc[nxt][tid] = (kpn >= 0) ? q4_ldca_f32(k_sc + kv_base + kpn) : 0.0f;
    }
    #pragma unroll
    for (int s = 0; s < 8; ++s) kv_pf[s] = load_fp8_u2(v_fp8, kp_cur[s]);
    __builtin_amdgcn_sched_barrier(0);

    // 2. QK^T via 8 warps = 4 KV-tiles (64 KV) x 2 K-halves (native gfx12 FP8 WMMA 16x16x16)
    const int kv_tile = warp >> 1;
    const int k_half  = warp & 1;
    yskn_hip::wmma_v8f acc = yskn_hip::wmma_f_zero();
    {
      const uint32_t* q_row = s_q[r & 7] + k_half * 32 + h * 2;
      const uint32_t* k_row = sm.k[kv_tile * 16 + r] + k_half * 32 + h * 2;
      #pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const uint2 qa = *reinterpret_cast<const uint2*>(q_row + kk * 4);
        const uint2 kb = *reinterpret_cast<const uint2*>(k_row + kk * 4);
        yskn_hip::wmma_v2i a_op, b_op;
        a_op[0] = static_cast<int>(qa.x); a_op[1] = static_cast<int>(qa.y);
        b_op[0] = static_cast<int>(kb.x); b_op[1] = static_cast<int>(kb.y);
        yskn_hip::wmma_fp8(acc, a_op, b_op);
      }
    }
    __syncthreads();  // sm.k reads complete before sm.scores overwrites sm union; s_vsc visible

    if (h == 0) {
      const int kv_col = kv_tile * 16 + r;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        sm.scores[k_half][i][kv_col] = acc[i];
      }
    }
    __syncthreads();

    // 3. Online Softmax over 64 KV tokens (8 warps = 1 warp per Q head, 2 KV tokens per lane)
    {
      const int qh_l = warp;
      const int j0 = lane * 2;
      const int j1 = j0 + 1;
      const bool v0 = (s_kp[buf][j0] >= 0);
      const bool v1 = (s_kp[buf][j1] >= 0);
      const float qscale = s_qsc[qh_l];
      const float sc0 = v0 ? ((sm.scores[0][qh_l][j0] + sm.scores[1][qh_l][j0]) * (qscale * s_ksc[buf][j0])) : -1e30f;
      const float sc1 = v1 ? ((sm.scores[0][qh_l][j1] + sm.scores[1][qh_l][j1]) * (qscale * s_ksc[buf][j1])) : -1e30f;
      const float bmax = q4_warp_max(fmaxf(sc0, sc1));
      const float m_old = s_m[qh_l];
      float m_new = m_old;
      float alpha = 1.0f;
      float p0 = 0.0f, p1 = 0.0f;
      if (bmax > -1e29f) {
        m_new = fmaxf(m_old, bmax);
        alpha = (m_old > -1e29f) ? expf(m_old - m_new) : 0.0f;
        p0 = v0 ? expf(sc0 - m_new) : 0.0f;
        p1 = v1 ? expf(sc1 - m_new) : 0.0f;
      }
      const float bsum = q4_warp_sum(p0 + p1);
      const float pe0 = p0 * s_vsc[j0];
      const float pe1 = p1 * s_vsc[j1];
      const float pmax = q4_warp_max(fmaxf(pe0, pe1));
      const float psc  = pmax * (1.0f / 432.0f);
      const float pinv = (psc > 1e-30f) ? (1.0f / psc) : 0.0f;
      const float q0 = pe0 * pinv;
      const float q1 = pe1 * pinv;
      const float q2 = __shfl_xor_sync(0xffffffffu, q0, 1);
      const float q3 = __shfl_xor_sync(0xffffffffu, q1, 1);
      if ((lane & 1) == 0) {
        s_p[qh_l][lane >> 1] = yskn_hip::cvt_pk4_fp8_f32(q0, q1, q2, q3);
      }
      if (lane == 0) {
        s_m[qh_l]     = m_new;
        s_l[qh_l]     = fmaf(s_l[qh_l], alpha, bsum);
        s_alpha[qh_l] = alpha;
        s_psc[qh_l]   = (psc > 1e-30f) ? psc : 0.0f;
      }
    }
    __syncthreads();  // sm.scores reads complete before sm.vt overwrites sm union

    // 4. 4x4 byte transpose of prefetched V[64][256] into XOR-swizzled sm.vt[256][17] (0 write conflicts)
    #pragma unroll
    for (int sp = 0; sp < 2; ++sp) {
      const uint2 v0 = kv_pf[sp * 4 + 0];
      const uint2 v1 = kv_pf[sp * 4 + 1];
      const uint2 v2 = kv_pf[sp * 4 + 2];
      const uint2 v3 = kv_pf[sp * 4 + 3];
      const int col  = (warp * 2 + sp) ^ wswz;
      const uint32_t tx0 = __byte_perm(v0.x, v1.x, 0x5140u);
      const uint32_t tx1 = __byte_perm(v2.x, v3.x, 0x5140u);
      const uint32_t tx2 = __byte_perm(v0.x, v1.x, 0x7362u);
      const uint32_t tx3 = __byte_perm(v2.x, v3.x, 0x7362u);
      sm.vt[d_base + 0][col] = __byte_perm(tx0, tx1, 0x5410u);
      sm.vt[d_base + 1][col] = __byte_perm(tx0, tx1, 0x7632u);
      sm.vt[d_base + 2][col] = __byte_perm(tx2, tx3, 0x5410u);
      sm.vt[d_base + 3][col] = __byte_perm(tx2, tx3, 0x7632u);
      const uint32_t ty0 = __byte_perm(v0.y, v1.y, 0x5140u);
      const uint32_t ty1 = __byte_perm(v2.y, v3.y, 0x5140u);
      const uint32_t ty2 = __byte_perm(v0.y, v1.y, 0x7362u);
      const uint32_t ty3 = __byte_perm(v2.y, v3.y, 0x7362u);
      sm.vt[d_base + 4][col] = __byte_perm(ty0, ty1, 0x5410u);
      sm.vt[d_base + 5][col] = __byte_perm(ty0, ty1, 0x7632u);
      sm.vt[d_base + 6][col] = __byte_perm(ty2, ty3, 0x5410u);
      sm.vt[d_base + 7][col] = __byte_perm(ty2, ty3, 0x7632u);
    }
    __syncthreads();

    // 5. Prefetch K_next[0..7] BEFORE PV WMMA (100% overlapped with PV)
    if (has_next) {
      #pragma unroll
      for (int s = 0; s < 8; ++s) kp_cur[s] = s_kp[nxt][warp * 8 + s];
      #pragma unroll
      for (int s = 0; s < 8; ++s) kv_pf[s] = load_fp8_u2(k_fp8, kp_cur[s]);
      __builtin_amdgcn_sched_barrier(0);
    }

    // 6. PV via 8 warps = 32 dims/warp (native gfx12 FP8 WMMA 16x16x16, 4 steps = 64 KV)
    yskn_hip::wmma_v8f pv0 = yskn_hip::wmma_f_zero();
    yskn_hip::wmma_v8f pv1 = yskn_hip::wmma_f_zero();
    const int d_warp = warp * 32;
    const uint32_t* vrow0 = sm.vt[d_warp + r];
    const uint32_t* vrow1 = sm.vt[d_warp + 16 + r];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int koff = ks * 4 + h * 2;
      const uint2 bp = *reinterpret_cast<const uint2*>(&s_p[r & 7][koff]);
      yskn_hip::wmma_v2i b_op, a0_op, a1_op;
      b_op[0] = static_cast<int>(bp.x); b_op[1] = static_cast<int>(bp.y);
      const int c0 = (koff + 0) ^ warp;
      const int c1 = (koff + 1) ^ warp;
      a0_op[0] = static_cast<int>(vrow0[c0]); a0_op[1] = static_cast<int>(vrow0[c1]);
      a1_op[0] = static_cast<int>(vrow1[c0]); a1_op[1] = static_cast<int>(vrow1[c1]);
      yskn_hip::wmma_fp8(pv0, a0_op, b_op);
      yskn_hip::wmma_fp8(pv1, a1_op, b_op);
    }
    const float al = (r < 8) ? s_alpha[r] : 0.0f;
    const float ps = (r < 8) ? s_psc[r] : 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      accO[0][i] = fmaf(pv0[i], ps, accO[0][i] * al);
      accO[1][i] = fmaf(pv1[i], ps, accO[1][i] * al);
    }
    __syncthreads();

    // 7. Store K_next into sm.k
    if (has_next) {
      #pragma unroll
      for (int s = 0; s < 8; ++s) reinterpret_cast<uint2*>(sm.k[warp * 8 + s])[lane] = kv_pf[s];
      __syncthreads();
    }
  }

  // Fused Epilogue (8 warps = 1 warp per Q head)
  if (r < 8) {
    const float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
    const int d_warp = warp * 32;
    #pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
      const int d0 = d_warp + dt * 16 + 8 * h;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        sm.out[r][d0 + i] = accO[dt][i] * inv_l;
      }
    }
  }
  __syncthreads();

  {
    const int qh_l = warp;
    const int qh   = kvh * 8 + qh_l;
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = sm.out[qh_l][lane + 32 * i];
    if (inv_fwht_out) qsa_wfwht256_inv(v, lane);
    const size_t base = (size_t(t) * 16 + qh) * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int d = lane + 32 * i;
      const float gv = q4_ldca_f32(gate + base + d);
      const float y  = v[i] * (1.0f / (1.0f + expf(-gv)));
      out4096[base + d] = y;
      if (out4096_h) out4096_h[base + d] = __float2half_rn(y);
    }
  }
}
#endif

template <bool UsePreDec>
#if defined(YSKN_HIP_RDNA4)
__global__ void __launch_bounds__(256, 2) k_qsa_attn_prefill_tc(
    const float* __restrict__ q, const float* __restrict__ gate,
    const uint16_t* __restrict__ k_bf16, const uint16_t* __restrict__ v_bf16,
    Q4RotG4Layer rotg4, const int32_t* __restrict__ sel_idx, Q4QsaPrefillView prefill,
    const int32_t* __restrict__ d_pos0, int kv_stride, bool inv_fwht_out,
    float* __restrict__ out4096, __half* __restrict__ out4096_h) {
  __shared__ __align__(16) union {
    uint32_t k[32][132];   // 32 KV x 256 f16 (+4 u32 pad -> 16B aligned, 0 bank conflicts on ds_read_b128)
    uint32_t vt[256][17];  // 256 dims x 16 f16x2 pairs (XOR-swizzled -> 0 write conflicts)
    float    out[8][256];  // Epilogue 8 Q heads x 256 f32 (8 KiB)
  } sm;
  __shared__ __align__(16) uint32_t s_q[8][132];
  __shared__ float    s_scores[4][8][33];
  __shared__ __align__(16) uint32_t s_p[8][20];
  __shared__ int32_t  s_kp[2][32];
  __shared__ float    s_m[8];
  __shared__ float    s_l[8];
  __shared__ float    s_alpha[8];

  const int kvh  = static_cast<int>(blockIdx.x);  // 0..1
  const int t    = static_cast<int>(blockIdx.y);  // 0..T-1
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;   // 0..7
  const int lane = tid & 31;   // 0..31
  const int r    = lane & 15;  // 0..15 (WMMA A row / B col / D col)
  const int h    = lane >> 4;  // 0..1  (WMMA k-half / D row-half)

  [[maybe_unused]] const float r_lut_g4 = UsePreDec ? 0.0f : R4_G4[r];
  [[maybe_unused]] const float r_lut_m4 = UsePreDec ? 0.0f : R4_M4[r];

  const int pos = q4_ldca_i32(d_pos0) + t;
  const bool sparse = sel_idx && q4_qsa_is_sparse(pos);
  const int n_kv = sparse ? kQsaSelectedKeys : (pos + 1);
  const size_t kv_base = size_t(kvh) * kv_stride;
  const int32_t* sel_t = sparse ? (sel_idx + size_t(t) * kQsaSelectedKeys) : nullptr;

  if (tid < 8) {
    s_m[tid] = -1e30f;
    s_l[tid] = 0.0f;
    s_alpha[tid] = 1.0f;
  }
  if (tid < 32) {
    s_kp[0][tid] = (tid < n_kv) ? (sel_t ? q4_ldca_i32(sel_t + tid) : tid) : -1;
  }

  // Stage all 8 Q heads (2048 floats -> 1024 f16x2 pairs via 1-inst v_cvt_pk_f16_f32) into s_q[8][132]
  const float* q_base = q + (size_t(t) * 16 + kvh * 8) * 256;
  #pragma unroll
  for (int i = tid; i < 8 * 64; i += 256) {
    const int qh_l = i >> 6;
    const int q4i  = i & 63;
    const float4 fv = q4_ldca_f4(reinterpret_cast<const float4*>(q_base + qh_l * 256) + q4i);
    s_q[qh_l][q4i * 2 + 0] = qsa_pack_f16x2_hip(fv.x, fv.y);
    s_q[qh_l][q4i * 2 + 1] = qsa_pack_f16x2_hip(fv.z, fv.w);
  }
  __syncthreads();

  yskn_hip::wmma_v8f accO[2];
  #pragma unroll
  for (int dt = 0; dt < 2; ++dt) accO[dt] = yskn_hip::wmma_f_zero();

  auto fetch_kv_u4 = [&](int kp, bool is_v) -> uint4 {
    const int saved = qsa_saved_slot(prefill, pos, kp);
    if (saved >= 0) {
      return qsa_bf16x8_to_f16x8_hip(
          qsa_load_saved(is_v ? prefill.v : prefill.k, prefill, saved, kvh, lane));
    }
    if constexpr (UsePreDec) {
      const uint16_t* src = is_v ? v_bf16 : k_bf16;
      return q4_ldca_u4(reinterpret_cast<const uint4*>(src + (kv_base + kp) * 256) + lane);
    } else {
      if (!rotg4.enabled) {
        const uint16_t* src = is_v ? v_bf16 : k_bf16;
        return qsa_bf16x8_to_f16x8_hip(q4_ldca_u4(reinterpret_cast<const uint4*>(src + (kv_base + kp) * 256) + lane));
      }
      const int rslot = kp & Q4RotG4Layer::kRingMask;
      if (kp < Q4RotG4Layer::kSinks) {
        const uint16_t* src = is_v ? rotg4.vsink : rotg4.ksink;
        return qsa_bf16x8_to_f16x8_hip(
            q4_ldca_u4(reinterpret_cast<const uint4*>(src + (size_t(kvh) * Q4RotG4Layer::kSinks + kp) * 256) + lane));
      }
      if (int(q4_ldca_u32(reinterpret_cast<const uint32_t*>(rotg4.rtag + rslot))) == kp + 1) {
        const uint16_t* src = is_v ? rotg4.vring : rotg4.kring;
        return qsa_bf16x8_to_f16x8_hip(
            q4_ldca_u4(reinterpret_cast<const uint4*>(src + (size_t(kvh) * Q4RotG4Layer::kRing + rslot) * 256) + lane));
      }
      const uint64_t sc = q4_ldca_u64((is_v ? rotg4.vs : rotg4.ks) + kv_base + kp);
      const uint8_t* pay = (is_v ? rotg4.vp : rotg4.kp) + (kv_base + kp) * 128;
      return rotg4_decode_8_f16_shfl_hip(pay, sc, lane, r_lut_g4, r_lut_m4);
    }
  };

  const int wswz = lane >> 2;
  const int d_base = lane * 8;
  int kp_cur[4];
  uint4 kv_pf[4];
  if (n_kv > 0) {
    #pragma unroll
    for (int s = 0; s < 4; ++s) kp_cur[s] = s_kp[0][warp * 4 + s];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
      kv_pf[s] = (kp_cur[s] >= 0) ? fetch_kv_u4(kp_cur[s], false) : make_uint4(0u, 0u, 0u, 0u);
    }
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
      reinterpret_cast<uint4*>(sm.k[warp * 4 + s])[lane] = kv_pf[s];
    }
    __syncthreads();
  }

  int buf = 0;
  for (int j_base = 0; j_base < n_kv; j_base += 32, buf ^= 1) {
    const int nxt = buf ^ 1;
    const bool has_next = (j_base + 32 < n_kv);

    // 1. Issue all 4 V global loads + next s_kp BEFORE QK^T WMMA (100% overlapped with QK^T + Softmax)
    if (has_next && tid < 32) {
      const int jn = j_base + 32 + tid;
      s_kp[nxt][tid] = (jn < n_kv) ? (sel_t ? q4_ldca_i32(sel_t + jn) : jn) : -1;
    }
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
      kv_pf[s] = (kp_cur[s] >= 0) ? fetch_kv_u4(kp_cur[s], true) : make_uint4(0u, 0u, 0u, 0u);
    }
    __builtin_amdgcn_sched_barrier(0);

    // 2. QK^T via 8 warps = 2 KV-halves x 4 K-quarters (native gfx12 FP16 WMMA 16x16x16!)
    {
      const int kv0 = (warp >> 2) * 16;
      const int k_q = warp & 3;
      yskn_hip::wmma_v8f acc = yskn_hip::wmma_f_zero();
      const uint32_t* q_row = s_q[r & 7] + k_q * 32 + h * 4;
      const uint32_t* k_row = sm.k[kv0 + r] + k_q * 32 + h * 4;
      #pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint4 a = *reinterpret_cast<const uint4*>(q_row + kk * 8);
        const uint4 b = *reinterpret_cast<const uint4*>(k_row + kk * 8);
        yskn_hip::wmma_16<true>(acc, a, b);
      }
      if (h == 0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          s_scores[k_q][i][kv0 + r] = acc[i];
        }
      }
    }
    __syncthreads();

    // 3. Online Softmax over all 32 KV tokens (8 warps = 1 warp per Q head!)
    const bool kv_valid = (s_kp[buf][lane] >= 0);
    {
      const int qh_l = warp;
      const float sc = kv_valid
          ? (((s_scores[0][qh_l][lane] + s_scores[1][qh_l][lane]) +
              (s_scores[2][qh_l][lane] + s_scores[3][qh_l][lane])) * 0.0625f)
          : -1e30f;
      const float bmax = q4_warp_max(sc);
      const float m_old = s_m[qh_l];
      float m_new = m_old;
      float alpha = 1.0f;
      float pv = 0.0f;
      if (bmax > -1e29f) {
        m_new = fmaxf(m_old, bmax);
        alpha = (m_old > -1e29f) ? expf(m_old - m_new) : 0.0f;
        pv = kv_valid ? expf(sc - m_new) : 0.0f;
      }
      const float bsum = q4_warp_sum(pv);
      if (lane == 0) {
        s_m[qh_l]     = m_new;
        s_l[qh_l]     = fmaf(s_l[qh_l], alpha, bsum);
        s_alpha[qh_l] = alpha;
      }
      const float pv_odd = __shfl_xor_sync(0xffffffffu, pv, 1);
      if ((lane & 1) == 0) {
        s_p[qh_l][lane >> 1] = qsa_pack_f16x2_hip(pv, pv_odd);
      }
    }

    // 4. Pack prefetched V[32][256] into XOR-swizzled sm.vt[256][17] (0 global load stalls)
    #pragma unroll
    for (int sp = 0; sp < 2; ++sp) {
      const uint4 v0 = kv_pf[sp * 2 + 0];
      const uint4 v1 = kv_pf[sp * 2 + 1];
      const int col  = (warp * 2 + sp) ^ wswz;
      sm.vt[d_base + 0][col] = __byte_perm(v0.x, v1.x, 0x5410u);
      sm.vt[d_base + 1][col] = __byte_perm(v0.x, v1.x, 0x7632u);
      sm.vt[d_base + 2][col] = __byte_perm(v0.y, v1.y, 0x5410u);
      sm.vt[d_base + 3][col] = __byte_perm(v0.y, v1.y, 0x7632u);
      sm.vt[d_base + 4][col] = __byte_perm(v0.z, v1.z, 0x5410u);
      sm.vt[d_base + 5][col] = __byte_perm(v0.z, v1.z, 0x7632u);
      sm.vt[d_base + 6][col] = __byte_perm(v0.w, v1.w, 0x5410u);
      sm.vt[d_base + 7][col] = __byte_perm(v0.w, v1.w, 0x7632u);
    }
    __syncthreads();

    // 5. Issue all 4 K_next global loads BEFORE PV WMMA (100% overlapped with PV)
    if (has_next) {
      #pragma unroll
      for (int s = 0; s < 4; ++s) kp_cur[s] = s_kp[nxt][warp * 4 + s];
      #pragma unroll
      for (int s = 0; s < 4; ++s) {
        kv_pf[s] = (kp_cur[s] >= 0) ? fetch_kv_u4(kp_cur[s], false) : make_uint4(0u, 0u, 0u, 0u);
      }
      __builtin_amdgcn_sched_barrier(0);
    }

    // 6. Rescale accO[2] + PV via 8 warps = 32 dims/warp (native gfx12 FP16 WMMA 16x16x16)
    const float al = (r < 8) ? s_alpha[r] : 0.0f;
    #pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) accO[dt][i] *= al;
    }
    const int d_warp = warp * 32;
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int koff = ks * 8 + h * 4;
      const uint4 b = *reinterpret_cast<const uint4*>(&s_p[r & 7][koff]);
      #pragma unroll
      for (int dt = 0; dt < 2; ++dt) {
        const int d0   = d_warp + dt * 16;
        const int rswz = (d0 >> 5) & 7;
        const uint32_t* vrow = sm.vt[d0 + r];
        const uint4 a = make_uint4(
            vrow[(koff + 0) ^ rswz], vrow[(koff + 1) ^ rswz],
            vrow[(koff + 2) ^ rswz], vrow[(koff + 3) ^ rswz]);
        yskn_hip::wmma_16<true>(accO[dt], a, b);
      }
    }
    __syncthreads();

    if (has_next) {
      #pragma unroll
      for (int s = 0; s < 4; ++s) {
        reinterpret_cast<uint4*>(sm.k[warp * 4 + s])[lane] = kv_pf[s];
      }
      __syncthreads();
    }
  }

  // 6. Fused Epilogue (8 warps = 1 warp per Q head!)
  if (r < 8) {
    const float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
    const int d_warp = warp * 32;
    #pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
      const int d0 = d_warp + dt * 16 + 8 * h;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        sm.out[r][d0 + i] = accO[dt][i] * inv_l;
      }
    }
  }
  __syncthreads();

  {
    const int qh_l = warp;
    const int qh   = kvh * 8 + qh_l;
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = sm.out[qh_l][lane + 32 * i];
    if (inv_fwht_out) qsa_wfwht256_inv(v, lane);
    const size_t base = (size_t(t) * 16 + qh) * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int d = lane + 32 * i;
      const float gv = q4_ldca_f32(gate + base + d);
      const float y  = v[i] * (1.0f / (1.0f + expf(-gv)));
      out4096[base + d] = y;
      if (out4096_h) out4096_h[base + d] = __float2half_rn(y);
    }
  }
}

// 2-Token-Per-CTA (BT=2, 16 Q heads = 100% WMMA utilization, 2x fewer KV loads) Dense Prefill Attention (sel_idx == nullptr)
// Strictly 0-ULP bit-exact to k_qsa_attn_prefill_tc<true> (27.3 KiB LDS -> 2 CTAs/WGP).
__global__ void __launch_bounds__(256, 2) k_qsa_attn_prefill_dense2_hip(
    const float* __restrict__ q, const float* __restrict__ gate,
    const uint16_t* __restrict__ k_dec, const uint16_t* __restrict__ v_dec,
    const int32_t* __restrict__ d_pos0, int T, int kv_stride, bool inv_fwht_out,
    float* __restrict__ out4096, __half* __restrict__ out4096_h) {
  __shared__ __align__(16) union {
    uint32_t k[32][132];          // 16,896 B
    float    scores[4][16][33];   //  8,448 B (0-conflict write & read, aliases sm.k/sm.vt)
    uint32_t vt[256][17];         // 17,408 B
    float    out[16][256];        // 16,384 B
  } sm;
  __shared__ __align__(16) uint32_t s_q[16][132];  // 8,448 B
  __shared__ __align__(16) uint32_t s_p[16][20];   // 1,280 B
  __shared__ float s_m[16];
  __shared__ float s_l[16];
  __shared__ float s_alpha[16];

  const int kvh  = static_cast<int>(blockIdx.x);      // 0..1
  const int t0   = static_cast<int>(blockIdx.y) * 2;  // 0, 2, 4, ...
  const int t1   = t0 + 1;
  const bool has_t1 = (t1 < T);
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;   // 0..7
  const int lane = tid & 31;   // 0..31
  const int r    = lane & 15;  // 0..15
  const int h    = lane >> 4;  // 0..1

  const int pos0_v = q4_ldca_i32(d_pos0);
  const int pos_t0 = pos0_v + t0;
  const int pos_t1 = pos_t0 + 1;
  const int n_kv   = (has_t1 ? pos_t1 : pos_t0) + 1;
  const size_t kv_base = size_t(kvh) * kv_stride;

  if (tid < 16) {
    s_m[tid]     = -1e30f;
    s_l[tid]     = 0.0f;
    s_alpha[tid] = 1.0f;
  }

  // Stage 16 Q heads (t0 in rows 0..7, t1 in rows 8..15) into s_q[16][132]
  #pragma unroll
  for (int i = tid; i < 16 * 64; i += 256) {
    const int qrow = i >> 6;  // 0..15
    const int q4i  = i & 63;  // 0..63
    const int tk   = qrow >> 3;
    const int qh_l = qrow & 7;
    if (tk == 0 || has_t1) {
      const float* qp = q + (size_t(t0 + tk) * 16 + kvh * 8 + qh_l) * 256;
      const float4 fv = q4_ldca_f4(reinterpret_cast<const float4*>(qp) + q4i);
      s_q[qrow][q4i * 2 + 0] = qsa_pack_f16x2_hip(fv.x, fv.y);
      s_q[qrow][q4i * 2 + 1] = qsa_pack_f16x2_hip(fv.z, fv.w);
    } else {
      s_q[qrow][q4i * 2 + 0] = 0u;
      s_q[qrow][q4i * 2 + 1] = 0u;
    }
  }
  __syncthreads();

  yskn_hip::wmma_v8f accO[2];
  #pragma unroll
  for (int dt = 0; dt < 2; ++dt) accO[dt] = yskn_hip::wmma_f_zero();

  auto load_k = [&](int kp) -> uint4 {
    return (kp < n_kv) ? q4_ldca_u4(reinterpret_cast<const uint4*>(k_dec + (kv_base + kp) * 256) + lane)
                       : make_uint4(0u, 0u, 0u, 0u);
  };
  auto load_v = [&](int kp) -> uint4 {
    return (kp < n_kv) ? q4_ldca_u4(reinterpret_cast<const uint4*>(v_dec + (kv_base + kp) * 256) + lane)
                       : make_uint4(0u, 0u, 0u, 0u);
  };

  const int wswz = lane >> 2;
  const int d_base = lane * 8;
  uint4 kv_pf[4];
  if (n_kv > 0) {
    #pragma unroll
    for (int s = 0; s < 4; ++s) kv_pf[s] = load_k(warp * 4 + s);
    #pragma unroll
    for (int s = 0; s < 4; ++s) reinterpret_cast<uint4*>(sm.k[warp * 4 + s])[lane] = kv_pf[s];
    __syncthreads();
  }

  for (int j_base = 0; j_base < n_kv; j_base += 32) {
    const bool has_next = (j_base + 32 < n_kv);

    // 1. Prefetch V[0..3] BEFORE QK^T WMMA
    #pragma unroll
    for (int s = 0; s < 4; ++s) kv_pf[s] = load_v(j_base + warp * 4 + s);
    __builtin_amdgcn_sched_barrier(0);

    // 2. QK^T (100% WMMA utilization: rows 0..7 = t0, rows 8..15 = t1)
    yskn_hip::wmma_v8f acc = yskn_hip::wmma_f_zero();
    const int kv0 = (warp >> 2) * 16;
    const int k_q = warp & 3;
    {
      const uint32_t* q_row = s_q[r] + k_q * 32 + h * 4;
      const uint32_t* k_row = sm.k[kv0 + r] + k_q * 32 + h * 4;
      #pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint4 a = *reinterpret_cast<const uint4*>(q_row + kk * 8);
        const uint4 b = *reinterpret_cast<const uint4*>(k_row + kk * 8);
        yskn_hip::wmma_16<true>(acc, a, b);
      }
    }
    __syncthreads();  // sm.k reads complete before sm.scores overwrites sm union

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      sm.scores[k_q][8 * h + i][kv0 + r] = acc[i];
    }
    __syncthreads();

    // 3. Online Softmax for all 16 Q heads (8 warps x 2 tokens)
    const int j_lane = j_base + lane;
    #pragma unroll
    for (int tk = 0; tk < 2; ++tk) {
      const int qh_g = tk * 8 + warp;
      const bool kv_valid = (tk == 0) ? (j_lane <= pos_t0) : (has_t1 && j_lane <= pos_t1);
      const float sc = kv_valid
          ? (((sm.scores[0][qh_g][lane] + sm.scores[1][qh_g][lane]) +
              (sm.scores[2][qh_g][lane] + sm.scores[3][qh_g][lane])) * 0.0625f)
          : -1e30f;
      const float bmax = q4_warp_max(sc);
      const float m_old = s_m[qh_g];
      float m_new = m_old;
      float alpha = 1.0f;
      float pv = 0.0f;
      if (bmax > -1e29f) {
        m_new = fmaxf(m_old, bmax);
        alpha = (m_old > -1e29f) ? expf(m_old - m_new) : 0.0f;
        pv = kv_valid ? expf(sc - m_new) : 0.0f;
      }
      const float bsum = q4_warp_sum(pv);
      if (lane == 0) {
        s_m[qh_g]     = m_new;
        s_l[qh_g]     = fmaf(s_l[qh_g], alpha, bsum);
        s_alpha[qh_g] = alpha;
      }
      const float pv_odd = __shfl_xor_sync(0xffffffffu, pv, 1);
      if ((lane & 1) == 0) {
        s_p[qh_g][lane >> 1] = qsa_pack_f16x2_hip(pv, pv_odd);
      }
    }
    __syncthreads();  // sm.scores reads complete before sm.vt overwrites sm union

    // 4. Pack prefetched V into sm.vt[256][17]
    #pragma unroll
    for (int sp = 0; sp < 2; ++sp) {
      const uint4 v0 = kv_pf[sp * 2 + 0];
      const uint4 v1 = kv_pf[sp * 2 + 1];
      const int col  = (warp * 2 + sp) ^ wswz;
      sm.vt[d_base + 0][col] = __byte_perm(v0.x, v1.x, 0x5410u);
      sm.vt[d_base + 1][col] = __byte_perm(v0.x, v1.x, 0x7632u);
      sm.vt[d_base + 2][col] = __byte_perm(v0.y, v1.y, 0x5410u);
      sm.vt[d_base + 3][col] = __byte_perm(v0.y, v1.y, 0x7632u);
      sm.vt[d_base + 4][col] = __byte_perm(v0.z, v1.z, 0x5410u);
      sm.vt[d_base + 5][col] = __byte_perm(v0.z, v1.z, 0x7632u);
      sm.vt[d_base + 6][col] = __byte_perm(v0.w, v1.w, 0x5410u);
      sm.vt[d_base + 7][col] = __byte_perm(v0.w, v1.w, 0x7632u);
    }
    __syncthreads();

    // 5. Prefetch K_next BEFORE PV WMMA
    if (has_next) {
      #pragma unroll
      for (int s = 0; s < 4; ++s) kv_pf[s] = load_k(j_base + 32 + warp * 4 + s);
      __builtin_amdgcn_sched_barrier(0);
    }

    // 6. Rescale accO[2] + PV (100% WMMA utilization across all 16 Q heads)
    const float al = s_alpha[r];
    #pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) accO[dt][i] *= al;
    }
    const int d_warp = warp * 32;
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int koff = ks * 8 + h * 4;
      const uint4 b = *reinterpret_cast<const uint4*>(&s_p[r][koff]);
      #pragma unroll
      for (int dt = 0; dt < 2; ++dt) {
        const int d0   = d_warp + dt * 16;
        const int rswz = (d0 >> 5) & 7;
        const uint32_t* vrow = sm.vt[d0 + r];
        const uint4 a = make_uint4(
            vrow[(koff + 0) ^ rswz], vrow[(koff + 1) ^ rswz],
            vrow[(koff + 2) ^ rswz], vrow[(koff + 3) ^ rswz]);
        yskn_hip::wmma_16<true>(accO[dt], a, b);
      }
    }
    __syncthreads();

    if (has_next) {
      #pragma unroll
      for (int s = 0; s < 4; ++s) reinterpret_cast<uint4*>(sm.k[warp * 4 + s])[lane] = kv_pf[s];
      __syncthreads();
    }
  }

  // 7. Fused Epilogue for both tokens (16 Q heads)
  {
    const float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
    const int d_warp = warp * 32;
    #pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
      const int d0 = d_warp + dt * 16 + 8 * h;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        sm.out[r][d0 + i] = accO[dt][i] * inv_l;
      }
    }
  }
  __syncthreads();

  #pragma unroll
  for (int tk = 0; tk < 2; ++tk) {
    if (tk == 0 || has_t1) {
      const int qh_g = tk * 8 + warp;
      const int qh   = kvh * 8 + warp;
      float v[8];
      #pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = sm.out[qh_g][lane + 32 * i];
      if (inv_fwht_out) qsa_wfwht256_inv(v, lane);
      const size_t base = (size_t(t0 + tk) * 16 + qh) * 256;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int d = lane + 32 * i;
        const float gv = q4_ldca_f32(gate + base + d);
        const float y  = v[i] * (1.0f / (1.0f + expf(-gv)));
        out4096[base + d] = y;
        if (out4096_h) out4096_h[base + d] = __float2half_rn(y);
      }
    }
  }
}
#else
__global__ void __launch_bounds__(128, 4) k_qsa_attn_prefill_tc(
    const float* __restrict__ q, const float* __restrict__ gate,
    const uint16_t* __restrict__ k_bf16, const uint16_t* __restrict__ v_bf16,
    Q4RotG4Layer rotg4, const int32_t* __restrict__ sel_idx, Q4QsaPrefillView prefill,
    const int32_t* __restrict__ d_pos0, int kv_stride, bool inv_fwht_out,
    float* __restrict__ out4096, __half* __restrict__ out4096_h) {
#if Q4_HAS_SM80
  __shared__ union {
    uint32_t k[32][132];   // 32 KV x 256 bf16 (+4 u32 pad -> 0 bank conflicts, 16.9 KiB)
    uint32_t vt[256][17];  // 256 dims x 16 bf16x2 pairs (XOR-swizzled -> 0 write conflicts, 17.4 KiB)
    float    out[8][256];  // Epilogue 8 Q heads x 256 f32 (8 KiB)
  } sm;
  __shared__ __align__(16) uint32_t s_q[8][132];
  __shared__ float    s_scores[2][8][33];
  __shared__ uint32_t s_p[8][18];
  __shared__ float    s_lut_g4[16];
  __shared__ float    s_lut_m4[16];
  __shared__ int32_t  s_kp[32];
  __shared__ float    s_m[8];
  __shared__ float    s_l[8];
  __shared__ float    s_alpha[8];

  const int kvh  = static_cast<int>(blockIdx.x);  // 0..1
  const int t    = static_cast<int>(blockIdx.y);  // 0..T-1
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;   // 0..3
  const int lane = tid & 31;   // 0..31
  const int gi   = lane >> 2;  // 0..7
  const int tig  = lane & 3;   // 0..3
  const int c0   = 2 * tig;
  const int c1   = c0 + 1;

  if constexpr (!UsePreDec) {
    if (tid < 16) {
      s_lut_g4[tid] = R4_G4[tid];
      s_lut_m4[tid] = R4_M4[tid];
    }
  } else {
    (void)s_lut_g4;
    (void)s_lut_m4;
  }
  if (tid < 8) {
    s_m[tid] = -1e30f;
    s_l[tid] = 0.0f;
    s_alpha[tid] = 1.0f;
  }

  // Stage all 8 Q heads (2048 floats -> 1024 bf16x2 pairs) into s_q[8][132]
  const float* q_base = q + (size_t(t) * 16 + kvh * 8) * 256;
  #pragma unroll
  for (int i = tid; i < 8 * 64; i += 128) {
    const int qh_l = i >> 6;
    const int q4i  = i & 63;
    const float4 fv = q4_ldca_f4(reinterpret_cast<const float4*>(q_base + qh_l * 256) + q4i);
    s_q[qh_l][q4i * 2 + 0] = qsa_pack_bf16x2(fv.x, fv.y);
    s_q[qh_l][q4i * 2 + 1] = qsa_pack_bf16x2(fv.z, fv.w);
  }
  __syncthreads();

  const int pos = q4_ldca_i32(d_pos0) + t;
  const bool sparse = sel_idx && q4_qsa_is_sparse(pos);
  const int n_kv = sparse ? kQsaSelectedKeys : (pos + 1);
  const size_t kv_base = size_t(kvh) * kv_stride;
  const int32_t* sel_t = sparse ? (sel_idx + size_t(t) * kQsaSelectedKeys) : nullptr;

  // Each warp owns 64 output dims (4 tiles of 16 dims) across all 8 Q heads!
  float accO[4][4];
  #pragma unroll
  for (int dt = 0; dt < 4; ++dt) accO[dt][0] = accO[dt][1] = accO[dt][2] = accO[dt][3] = 0.0f;

  auto fetch_kv_u4 = [&](int kp, bool is_v) -> uint4 {
    const int saved = qsa_saved_slot(prefill, pos, kp);
    if (saved >= 0) {
      return qsa_load_saved(is_v ? prefill.v : prefill.k, prefill, saved, kvh, lane);
    }
    if constexpr (UsePreDec) {
      const uint16_t* src = is_v ? v_bf16 : k_bf16;
      return q4_ldca_u4(reinterpret_cast<const uint4*>(src + (kv_base + kp) * 256) + lane);
    } else {
      if (!rotg4.enabled) {
        const uint16_t* src = is_v ? v_bf16 : k_bf16;
        return q4_ldca_u4(reinterpret_cast<const uint4*>(src + (kv_base + kp) * 256) + lane);
      }
      const int rslot = kp & Q4RotG4Layer::kRingMask;
      if (kp < Q4RotG4Layer::kSinks) {
        const uint16_t* src = is_v ? rotg4.vsink : rotg4.ksink;
        return q4_ldca_u4(reinterpret_cast<const uint4*>(src + (size_t(kvh) * Q4RotG4Layer::kSinks + kp) * 256) + lane);
      }
      if (int(q4_ldca_u32(reinterpret_cast<const uint32_t*>(rotg4.rtag + rslot))) == kp + 1) {
        const uint16_t* src = is_v ? rotg4.vring : rotg4.kring;
        return q4_ldca_u4(reinterpret_cast<const uint4*>(src + (size_t(kvh) * Q4RotG4Layer::kRing + rslot) * 256) + lane);
      }
      const uint64_t sc = q4_ldca_u64((is_v ? rotg4.vs : rotg4.ks) + kv_base + kp);
      const uint8_t* pay = (is_v ? rotg4.vp : rotg4.kp) + (kv_base + kp) * 128;
      return rotg4_decode_8_bf16_smem(pay, sc, lane, s_lut_g4, s_lut_m4);
    }
  };

  const int wswz = lane >> 2;  // 0..7 -> exact bank-conflict-free swizzle for sm.vt!
  for (int j_base = 0; j_base < n_kv; j_base += 32) {
    // 1. Resolve 32 KV positions & cooperatively load/decode K[32][256] into sm.k
    if (tid < 32) {
      const int j = j_base + tid;
      s_kp[tid] = (j < n_kv) ? (sel_t ? q4_ldca_i32(sel_t + j) : j) : -1;
    }
    __syncthreads();

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int kvi = warp * 8 + s;
      const int kp  = s_kp[kvi];
      reinterpret_cast<uint4*>(sm.k[kvi])[lane] =
          (kp >= 0) ? fetch_kv_u4(kp, false) : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    // 2. QK^T via BF16 Tensor Core m16n8k16: (kv_half = warp>>1, k_half = warp&1)
    {
      const int kv0    = (warp >> 1) * 16;
      const int k_half = warp & 1;
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
      #pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const int dk = k_half * 64 + kk * 8;
        const uint32_t a0 = sm.k[kv0 + gi][dk + tig];
        const uint32_t a1 = sm.k[kv0 + gi + 8][dk + tig];
        const uint32_t a2 = sm.k[kv0 + gi][dk + 4 + tig];
        const uint32_t a3 = sm.k[kv0 + gi + 8][dk + 4 + tig];
        const uint32_t b0 = s_q[gi][dk + tig];
        const uint32_t b1 = s_q[gi][dk + 4 + tig];
        qsa_mma_m16n8k16_bf16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
      }
      s_scores[k_half][c0][kv0 + gi]     = s0;
      s_scores[k_half][c1][kv0 + gi]     = s1;
      s_scores[k_half][c0][kv0 + gi + 8] = s2;
      s_scores[k_half][c1][kv0 + gi + 8] = s3;
    }
    __syncthreads();

    // 3. Online Softmax over all 32 KV tokens (4 warps x 2 Q-heads = 8 Q-heads!)
    const bool kv_valid = (s_kp[lane] >= 0);
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int qh_l = warp * 2 + p;
      const float sc = kv_valid ? ((s_scores[0][qh_l][lane] + s_scores[1][qh_l][lane]) * 0.0625f) : -1e30f;
      const float bmax = q4_warp_max(sc);
      const float m_old = s_m[qh_l];
      float m_new = m_old;
      float alpha = 1.0f;
      float pv = 0.0f;
      if (bmax > -1e29f) {
        m_new = fmaxf(m_old, bmax);
        alpha = (m_old > -1e29f) ? expf(m_old - m_new) : 0.0f;
        pv = kv_valid ? expf(sc - m_new) : 0.0f;
      }
      const float bsum = q4_warp_sum(pv);
      if (lane == 0) {
        s_m[qh_l]     = m_new;
        s_l[qh_l]     = fmaf(s_l[qh_l], alpha, bsum);
        s_alpha[qh_l] = alpha;
      }
      const float pv_odd = __shfl_xor_sync(0xffffffffu, pv, 1);
      if ((lane & 1) == 0) {
        s_p[qh_l][lane >> 1] = qsa_pack_bf16x2(pv, pv_odd);
      }
    }

    // 4. Cooperatively load/decode V[32][256] packed as bf16x2 into XOR-swizzled sm.vt[256][17] (0 bank conflicts!)
    const int d_base = lane * 8;
    #pragma unroll
    for (int sp = 0; sp < 4; ++sp) {
      const int kvi0 = warp * 8 + sp * 2;
      const int kp0  = s_kp[kvi0];
      const int kp1  = s_kp[kvi0 + 1];
      const uint4 v0 = (kp0 >= 0) ? fetch_kv_u4(kp0, true) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 v1 = (kp1 >= 0) ? fetch_kv_u4(kp1, true) : make_uint4(0u, 0u, 0u, 0u);
      const int col  = (warp * 4 + sp) ^ wswz;
      sm.vt[d_base + 0][col] = __byte_perm(v0.x, v1.x, 0x5410u);
      sm.vt[d_base + 1][col] = __byte_perm(v0.x, v1.x, 0x7632u);
      sm.vt[d_base + 2][col] = __byte_perm(v0.y, v1.y, 0x5410u);
      sm.vt[d_base + 3][col] = __byte_perm(v0.y, v1.y, 0x7632u);
      sm.vt[d_base + 4][col] = __byte_perm(v0.z, v1.z, 0x5410u);
      sm.vt[d_base + 5][col] = __byte_perm(v0.z, v1.z, 0x7632u);
      sm.vt[d_base + 6][col] = __byte_perm(v0.w, v1.w, 0x5410u);
      sm.vt[d_base + 7][col] = __byte_perm(v0.w, v1.w, 0x7632u);
    }
    __syncthreads();

    // 5. Rescale accO + PV via BF16 Tensor Core m16n8k16 (each warp owns 64 output dims!)
    const float al0 = s_alpha[c0];
    const float al1 = s_alpha[c1];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      accO[dt][0] *= al0; accO[dt][1] *= al1;
      accO[dt][2] *= al0; accO[dt][3] *= al1;
    }
    const int d_warp = warp * 64;
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int koff = ks * 8;
      const uint32_t b0 = s_p[gi][koff + tig];
      const uint32_t b1 = s_p[gi][koff + 4 + tig];
      #pragma unroll
      for (int dt = 0; dt < 4; ++dt) {
        const int d0   = d_warp + dt * 16;
        const int rswz = (d0 >> 5) & 7;
        const int c_lo = (koff + tig) ^ rswz;
        const int c_hi = (koff + 4 + tig) ^ rswz;
        const uint32_t a0 = sm.vt[d0 + gi][c_lo];
        const uint32_t a1 = sm.vt[d0 + gi + 8][c_lo];
        const uint32_t a2 = sm.vt[d0 + gi][c_hi];
        const uint32_t a3 = sm.vt[d0 + gi + 8][c_hi];
        qsa_mma_m16n8k16_bf16(accO[dt][0], accO[dt][1], accO[dt][2], accO[dt][3],
                              a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }

  // 6. Fused Epilogue: Normalize + Optional In-Warp Inv-FWHT-256 + Sigmoid Gate -> out4096!
  const float inv_l0 = (s_l[c0] > 0.0f) ? (1.0f / s_l[c0]) : 0.0f;
  const float inv_l1 = (s_l[c1] > 0.0f) ? (1.0f / s_l[c1]) : 0.0f;
  const int d_warp = warp * 64;
  #pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
    const int d0 = d_warp + dt * 16;
    sm.out[c0][d0 + gi]     = accO[dt][0] * inv_l0;
    sm.out[c1][d0 + gi]     = accO[dt][1] * inv_l1;
    sm.out[c0][d0 + gi + 8] = accO[dt][2] * inv_l0;
    sm.out[c1][d0 + gi + 8] = accO[dt][3] * inv_l1;
  }
  __syncthreads();

  #pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int qh_l = warp * 2 + p;
    const int qh   = kvh * 8 + qh_l;
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = sm.out[qh_l][lane + 32 * i];
    if (inv_fwht_out) qsa_wfwht256_inv(v, lane);
    const size_t base = (size_t(t) * 16 + qh) * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int d = lane + 32 * i;
      const float gv = q4_ldca_f32(gate + base + d);
      const float y  = v[i] * (1.0f / (1.0f + expf(-gv)));
      out4096[base + d] = y;
      if (out4096_h) out4096_h[base + d] = __float2half_rn(y);
    }
  }
#else
  (void)q; (void)gate; (void)k_bf16; (void)v_bf16; (void)rotg4; (void)sel_idx;
  (void)d_pos0; (void)kv_stride; (void)inv_fwht_out; (void)out4096; (void)out4096_h;
#endif
}
#endif

// ============================================================================
// V100 (sm_70) HMMA.884 & AMD RDNA 3/4 v_wmma_f32_16x16x16_f16 QSA Prefill Attention
//   - Grid: dim3(2 KV heads, T), Block: 128 thr (4 warps), LDS = 30.3 KiB <= 48 KiB
//   - Preserves exact RotG4-256 KV unpacking, 32-KV-block Online Softmax,
//     zero-transpose row-major PV WMMA, in-warp Inv-FWHT-256, and Sigmoid output gate!
//   - Strictly guarded under #if !Q4_HAS_SM80 -> 0 bytes on sm_86/89/120a!
// ============================================================================
template <bool UsePreDec>
__global__ void __launch_bounds__(128, 2) k_qsa_attn_prefill_wmma(
    const float* __restrict__ q, const float* __restrict__ gate,
    const uint16_t* __restrict__ k_bf16, const uint16_t* __restrict__ v_bf16,
    Q4RotG4Layer rotg4, const int32_t* __restrict__ sel_idx, Q4QsaPrefillView prefill,
    const int32_t* __restrict__ d_pos0, int kv_stride, bool inv_fwht_out,
    float* __restrict__ out4096, __half* __restrict__ out4096_h) {
#if !Q4_HAS_SM80
  __shared__ __align__(16) union {
    __half k[32][264];        // 16,896 B (LD=264 halfs, 16B aligned)
    __half v[32][264];        // 16,896 B (row-major V, 0 transpose!)
    float  out[8][256];       //  8,192 B (epilogue 8 Q heads x 256 f32)
  } sm;
  __shared__ __align__(16) __half s_q[16][264];   // 8,448 B (8 Q heads + 8 zero pad)
  __shared__ __align__(16) __half s_p[16][40];    // 1,280 B (8 Q heads + 8 zero pad)
  __shared__ __align__(16) union {
    float scores[2][16][32];  // 4,096 B (2 k-halves x 16 x 32)
    float ep[4][256];         // 4,096 B (4 warps x 16x16 FP32)
  } sc_buf;
  __shared__ float   s_lut_g4[16];
  __shared__ float   s_lut_m4[16];
  __shared__ int32_t s_kp[32];
  __shared__ float   s_m[8];
  __shared__ float   s_l[8];
  __shared__ float   s_alpha[8];

  const int kvh  = static_cast<int>(blockIdx.x);  // 0..1
  const int t    = static_cast<int>(blockIdx.y);  // 0..T-1
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;   // 0..3
  const int lane = tid & 31;   // 0..31

  if constexpr (!UsePreDec) {
    if (tid < 16) {
      s_lut_g4[tid] = R4_G4[tid];
      s_lut_m4[tid] = R4_M4[tid];
    }
  } else {
    (void)s_lut_g4;
    (void)s_lut_m4;
  }
  if (tid < 8) {
    s_m[tid]     = -1e30f;
    s_l[tid]     = 0.0f;
    s_alpha[tid] = 1.0f;
  }

  // Stage 8 Q heads (rows 0..7) + zero pad (rows 8..15) into FP16 s_q[16][264]
  const float* q_base = q + (size_t(t) * 16 + kvh * 8) * 256;
  #pragma unroll
  for (int i = tid; i < 16 * 64; i += 128) {
    const int qh_l = i >> 6;  // 0..15
    const int q4i  = i & 63;  // 0..63
    __half2* qd = reinterpret_cast<__half2*>(&s_q[qh_l][q4i * 4]);
    if (qh_l < 8) {
      const float4 fv = q4_ldca_f4(reinterpret_cast<const float4*>(q_base + qh_l * 256) + q4i);
      qd[0] = q4_f32x2_to_h2(fv.x, fv.y);
      qd[1] = q4_f32x2_to_h2(fv.z, fv.w);
    } else {
      const __half2 z = __float2half2_rn(0.0f);
      qd[0] = z; qd[1] = z;
    }
  }
  // Zero pad rows 8..15 of s_p once upfront
  reinterpret_cast<__half2*>(s_p[8 + (tid >> 4)])[tid & 15] = __float2half2_rn(0.0f);
  __syncthreads();

  const int pos = q4_ldca_i32(d_pos0) + t;
  const bool sparse = sel_idx && q4_qsa_is_sparse(pos);
  const int n_kv = sparse ? kQsaSelectedKeys : (pos + 1);
  const size_t kv_base = size_t(kvh) * kv_stride;
  const int32_t* sel_t = sparse ? (sel_idx + size_t(t) * kQsaSelectedKeys) : nullptr;

  // Per-lane FP32 output accumulator: 4 dim tiles x 4 elements/lane = 16 regs (100% WMMA-layout portable!)
  float o_acc[4][4];
  #pragma unroll
  for (int dt = 0; dt < 4; ++dt) o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;

  auto fetch_kv_u4 = [&](int kp, bool is_v) -> uint4 {
    const int saved = qsa_saved_slot(prefill, pos, kp);
    if (saved >= 0) {
      return qsa_load_saved(is_v ? prefill.v : prefill.k, prefill, saved, kvh, lane);
    }
    if constexpr (UsePreDec) {
      const uint16_t* src = is_v ? v_bf16 : k_bf16;
      return q4_ldca_u4(reinterpret_cast<const uint4*>(src + (kv_base + kp) * 256) + lane);
    } else {
      if (!rotg4.enabled) {
        const uint16_t* src = is_v ? v_bf16 : k_bf16;
        return q4_ldca_u4(reinterpret_cast<const uint4*>(src + (kv_base + kp) * 256) + lane);
      }
      const int rslot = kp & Q4RotG4Layer::kRingMask;
      if (kp < Q4RotG4Layer::kSinks) {
        const uint16_t* src = is_v ? rotg4.vsink : rotg4.ksink;
        return q4_ldca_u4(reinterpret_cast<const uint4*>(src + (size_t(kvh) * Q4RotG4Layer::kSinks + kp) * 256) + lane);
      }
      if (int(q4_ldca_u32(reinterpret_cast<const uint32_t*>(rotg4.rtag + rslot))) == kp + 1) {
        const uint16_t* src = is_v ? rotg4.vring : rotg4.kring;
        return q4_ldca_u4(reinterpret_cast<const uint4*>(src + (size_t(kvh) * Q4RotG4Layer::kRing + rslot) * 256) + lane);
      }
      const uint64_t sc = q4_ldca_u64((is_v ? rotg4.vs : rotg4.ks) + kv_base + kp);
      const uint8_t* pay = (is_v ? rotg4.vp : rotg4.kp) + (kv_base + kp) * 128;
      return rotg4_decode_8_bf16_smem(pay, sc, lane, s_lut_g4, s_lut_m4);
    }
  };

  auto store_bf16u4_as_h2x4 = [](__half* dst8, uint4 bf8) {
    __half2* d2 = reinterpret_cast<__half2*>(dst8);
    d2[0] = q4_bf16x2_to_h2(bf8.x);
    d2[1] = q4_bf16x2_to_h2(bf8.y);
    d2[2] = q4_bf16x2_to_h2(bf8.z);
    d2[3] = q4_bf16x2_to_h2(bf8.w);
  };

  for (int j_base = 0; j_base < n_kv; j_base += 32) {
    // 1. Resolve 32 KV positions & load/decode K[32][256] -> FP16 sm.k[32][264]
    if (tid < 32) {
      const int j = j_base + tid;
      s_kp[tid] = (j < n_kv) ? (sel_t ? q4_ldca_i32(sel_t + j) : j) : -1;
    }
    __syncthreads();

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int kvi = warp * 8 + s;
      const int kp  = s_kp[kvi];
      const uint4 ku = (kp >= 0) ? fetch_kv_u4(kp, false) : make_uint4(0u, 0u, 0u, 0u);
      store_bf16u4_as_h2x4(&sm.k[kvi][lane * 8], ku);
    }
    __syncthreads();

    // 2. QK^T via native FP16 16x16x16 WMMA: (kv_half = warp>>1, k_half = warp&1)
    {
      const int kv0    = (warp >> 1) * 16;
      const int k_half = warp & 1;
      const int d_off  = k_half * 128;
      Q4WmmaAcc16 acc_qk;
      q4_wmma_zero(acc_qk);
      #pragma unroll
      for (int kk = 0; kk < 128; kk += 16) {
        q4_wmma_mma_rc_f16(acc_qk, &s_q[0][d_off + kk], 264, &sm.k[kv0][d_off + kk], 264);
      }
      nvcuda::wmma::store_matrix_sync(&sc_buf.scores[k_half][0][kv0], acc_qk, 32, nvcuda::wmma::mem_row_major);
    }
    __syncthreads();

    // 3. Online Softmax over all 32 KV tokens (4 warps x 2 Q-heads = 8 Q-heads!)
    const bool kv_valid = (s_kp[lane] >= 0);
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int qh_l = warp * 2 + p;
      const float sc = kv_valid ? ((sc_buf.scores[0][qh_l][lane] + sc_buf.scores[1][qh_l][lane]) * 0.0625f) : -1e30f;
      const float bmax = q4_warp_max(sc);
      const float m_old = s_m[qh_l];
      float m_new = m_old;
      float alpha = 1.0f;
      float pv = 0.0f;
      if (bmax > -1e29f) {
        m_new = fmaxf(m_old, bmax);
        alpha = (m_old > -1e29f) ? expf(m_old - m_new) : 0.0f;
        pv = kv_valid ? expf(sc - m_new) : 0.0f;
      }
      const float bsum = q4_warp_sum(pv);
      if (lane == 0) {
        s_m[qh_l]     = m_new;
        s_l[qh_l]     = fmaf(s_l[qh_l], alpha, bsum);
        s_alpha[qh_l] = alpha;
      }
      s_p[qh_l][lane] = __float2half_rn(pv);
    }

    // 4. Load/decode V[32][256] -> FP16 row-major sm.v[32][264] (0 transpose!)
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int kvi = warp * 8 + s;
      const int kp  = s_kp[kvi];
      const uint4 vu = (kp >= 0) ? fetch_kv_u4(kp, true) : make_uint4(0u, 0u, 0u, 0u);
      store_bf16u4_as_h2x4(&sm.v[kvi][lane * 8], vu);
    }
    __syncthreads();

    // 5. PV via native FP16 16x16x16 WMMA (row_major s_p x row_major sm.v) + alpha rescale
    const int d_warp = warp * 64;
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      const int d0 = d_warp + dt * 16;
      Q4WmmaAcc16 pv_tile;
      q4_wmma_zero(pv_tile);
      q4_wmma_mma_rr_f16(pv_tile, &s_p[0][0],  40, &sm.v[0][d0],  264);
      q4_wmma_mma_rr_f16(pv_tile, &s_p[0][16], 40, &sm.v[16][d0], 264);
      if (dt > 0) q4_wmma_lds_fence();
      q4_wmma_store_row_sync(sc_buf.ep[warp], pv_tile, 16);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int idx  = lane + 32 * j;
        const int qh_l = idx >> 4;
        o_acc[dt][j] = fmaf(o_acc[dt][j], s_alpha[qh_l], sc_buf.ep[warp][idx]);
      }
    }
    __syncthreads();
  }

  // 6. Fused Epilogue: Normalize + Optional In-Warp Inv-FWHT-256 + Sigmoid Gate -> out4096!
  const int d_warp = warp * 64;
  #pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
    const int d0 = d_warp + dt * 16;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int idx   = lane + 32 * j;
      const int qh_l  = idx >> 4;
      const int dl    = idx & 15;
      const float inv = (s_l[qh_l] > 0.0f) ? (1.0f / s_l[qh_l]) : 0.0f;
      sm.out[qh_l][d0 + dl] = o_acc[dt][j] * inv;
    }
  }
  __syncthreads();

  #pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int qh_l = warp * 2 + p;
    const int qh   = kvh * 8 + qh_l;
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = sm.out[qh_l][lane + 32 * i];
    if (inv_fwht_out) qsa_wfwht256_inv(v, lane);
    const size_t base = (size_t(t) * 16 + qh) * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int d = lane + 32 * i;
      const float gv = q4_ldca_f32(gate + base + d);
      const float y  = v[i] * (1.0f / (1.0f + expf(-gv)));
      out4096[base + d] = y;
      if (out4096_h) out4096_h[base + d] = __float2half_rn(y);
    }
  }
#else
  (void)q; (void)gate; (void)k_bf16; (void)v_bf16; (void)rotg4; (void)sel_idx;
  (void)d_pos0; (void)kv_stride; (void)inv_fwht_out; (void)out4096; (void)out4096_h;
#endif
}

// One warp per (query head, tap, source token), before index selection or softmax.
// Both cache modes use the same Q/K representation as split attention.
__global__ void k_qsa_pointer(const float* q, const uint16_t* k_bf16, Q4RotG4Layer rotg4, int max_ctx,
                              int source, int width, int taps_per_head, float* scores) {
  const int col = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (col >= width) return;
  const int lane = threadIdx.x & 31;
  const int head = blockIdx.y, tap = blockIdx.z;
  const int kh = head / 8;
  const int pos = source + col;
  const size_t idx = size_t(kh) * max_ctx + pos;
  const int slot = pos & Q4RotG4Layer::kRingMask;
  uint4 k;
  if (!rotg4.enabled) {
    k = q4_ldca_u4(reinterpret_cast<const uint4*>(k_bf16 + idx * 256) + lane);
  } else if (pos < Q4RotG4Layer::kSinks) {
    k = q4_ldca_u4(reinterpret_cast<const uint4*>(rotg4.ksink + (kh * Q4RotG4Layer::kSinks + pos) * 256) + lane);
  } else if (rotg4.rtag[slot] == pos + 1) {
    k = q4_ldca_u4(reinterpret_cast<const uint4*>(rotg4.kring + (kh * Q4RotG4Layer::kRing + slot) * 256) + lane);
  } else {
    k = rotg4_decode_8_bf16(rotg4.kp + idx * 128, rotg4.ks[idx], lane);
  }
  const float* v = q + (tap * 16 + head) * 256 + lane * 8;
  const uint32_t pairs[] = {k.x, k.y, k.z, k.w};
  float dot = 0.0f;
  #pragma unroll
  for (int i = 3; i >= 0; --i) {
    dot = fmaf(__uint_as_float(pairs[i] & 0xffff0000u), v[2 * i + 1], dot);
    dot = fmaf(__uint_as_float(pairs[i] << 16), v[2 * i], dot);
  }
  const float affinity = q4_warp_sum(dot) * 0.0625f;
  if (lane == 0) scores[(head * taps_per_head + tap) * width + col] = affinity;
}

}  // namespace

void launch_q4_qsa_pointer(const float* q, const uint16_t* k_bf16, Q4RotG4Layer rotg4, int max_ctx,
                           int source, int width, int taps, int taps_per_head, float* scores, cudaStream_t s) {
  k_qsa_pointer<<<dim3((width + 7) / 8, 16, taps), 256, 0, s>>>(
      q, k_bf16, rotg4, max_ctx, source, width, taps_per_head, scores);
}

void launch_q4_qsa_prep(
    const float* qkv_idx, const float* q_norm_1p, const float* k_norm_1p,
    const float* iq_norm_1p, const float* ik_norm_1p,
    const int32_t* d_pos0, int T, int max_ctx, float rope_theta, float eps,
    float* q_out, float* gate_out, float* iq_out,
    uint16_t* k_bf16, uint16_t* v_bf16, Q4RotG4Layer rotg4,
    uint8_t* idx_kp_fp8, float* idx_kp_sc,
    float* idx_tail_k, int32_t* idx_tail_pos0, int32_t* idx_tail_len,
    cudaStream_t s,
    float* idx_tail_k_snap8, int32_t* idx_tail_meta_snap8,
    const int32_t* d_mrope_pos3, int rope_delta,
    const float* idx_split_opt, Q4QsaPrefillView prefill) {
  if (prefill.tags) {
    k_qsa_save_prefill_evictions<<<dim3(std::min(T, kQsaRing), 2), 256, 0, s>>>(rotg4, prefill);
  }
  if (T == 1 && !d_mrope_pos3 && q4_pdl_enabled(4)) {
    q4_launch_pdl<4>(dim3(25, 1), dim3(256), 0, s, k_qsa_prep_fused_pdl<true>,
                     qkv_idx, q_norm_1p, k_norm_1p, iq_norm_1p, ik_norm_1p,
                     d_pos0, 1, max_ctx, rope_theta, eps,
                     q_out, gate_out, iq_out, k_bf16, v_bf16, rotg4,
                     idx_kp_fp8, idx_kp_sc, idx_tail_k, idx_tail_pos0, idx_tail_len,
                     nullptr, nullptr, nullptr, rope_delta, idx_split_opt, prefill);
  } else {
    k_qsa_prep_fused_pdl<false><<<dim3(25, T), 256, 0, s>>>(
        qkv_idx, q_norm_1p, k_norm_1p, iq_norm_1p, ik_norm_1p,
        d_pos0, T, max_ctx, rope_theta, eps,
        q_out, gate_out, iq_out, k_bf16, v_bf16, rotg4,
        idx_kp_fp8, idx_kp_sc, idx_tail_k, idx_tail_pos0, idx_tail_len,
        idx_tail_k_snap8, idx_tail_meta_snap8, d_mrope_pos3, rope_delta, idx_split_opt, prefill);
#if defined(YSKN_HIP_RDNA4)
    if (T >= 16 && !idx_tail_k_snap8) {
      k_qsa_prep_idx_tail_commit_hip<<<1, 128, 0, s>>>(
          qkv_idx, idx_split_opt, d_pos0, T, idx_tail_k, idx_tail_pos0, idx_tail_len);
    }
#endif
  }
}

namespace {
__global__ void k_qsa_rotg4_snap_all10(const Q4QsaVerifyMeta* __restrict__ metas, const int32_t* d_pos0) {
  const Q4QsaVerifyMeta& m = metas[blockIdx.z];
  if (!m.rotg4.enabled) return;
  const int t = blockIdx.x;   // snapshot row
  const int kh = blockIdx.y;  // 0..1
  const int d = threadIdx.x;  // 0..255
  const int pos0 = q4_ldca_i32(d_pos0);
  const int rslot = (pos0 + t) & Q4RotG4Layer::kRingMask;
  if (kh == 0 && d == 0) m.ring_snapshot.tags[t] = m.rotg4.rtag[rslot];
  m.ring_snapshot.keys[(t * 2 + kh) * 256 + d] = m.rotg4.kring[(size_t(kh) * Q4RotG4Layer::kRing + rslot) * 256 + d];
  m.ring_snapshot.values[(t * 2 + kh) * 256 + d] = m.rotg4.vring[(size_t(kh) * Q4RotG4Layer::kRing + rslot) * 256 + d];
}

template <int VER_MAX>
__global__ void k_qsa_restore_all10(const Q4QsaVerifyMeta* __restrict__ metas,
                                    const int32_t* d_pos0, const int32_t* d_n_commit) {
  const Q4QsaVerifyMeta& m = metas[blockIdx.z];
  const int n_commit = q4_ldca_i32(d_n_commit);
  const int blk = blockIdx.x;  // 0..VER_MAX-1 = RotG4 ring slots, VER_MAX = Indexer tail restore
  const int kh = blockIdx.y;   // 0..1
  const int d = threadIdx.x;   // 0..255
  if (blk < VER_MAX) {
    if (!m.rotg4.enabled || blk < n_commit) return;
    const int pos0 = q4_ldca_i32(d_pos0);
    const int rslot = (pos0 + blk) & Q4RotG4Layer::kRingMask;
    if (kh == 0 && d == 0) m.rotg4.rtag[rslot] = m.ring_snapshot.tags[blk];
    m.rotg4.kring[(size_t(kh) * Q4RotG4Layer::kRing + rslot) * 256 + d] = m.ring_snapshot.keys[(blk * 2 + kh) * 256 + d];
    m.rotg4.vring[(size_t(kh) * Q4RotG4Layer::kRing + rslot) * 256 + d] = m.ring_snapshot.values[(blk * 2 + kh) * 256 + d];
  } else if (kh == 0) {
    const int slot = n_commit - 1;
    if (slot < 0) return;
    if (d < 128) m.idx_tail_k[d] = q4_ldca_f32(m.snap_idx_k8 + slot * 128 + d);
    if (d == 0) {
      *m.idx_tail_pos0 = q4_ldca_i32(m.snap_idx_m8 + slot * 2 + 0);
      *m.idx_tail_len = q4_ldca_i32(m.snap_idx_m8 + slot * 2 + 1);
    }
  }
}
}  // namespace

void launch_q4_qsa_rotg4_snap_all(const Q4QsaVerifyMeta* d_metas, const int32_t* d_pos0,
                                  int n_qsa, cudaStream_t s, int ver_max) {
  if (n_qsa <= 0) return;
#if defined(YSKN_HIP_RDNA4)
  const int slots = (ver_max > 8) ? 16 : 8;
  k_qsa_rotg4_snap_all10<<<dim3(slots, 2, n_qsa), 256, 0, s>>>(d_metas, d_pos0);
#else
  (void)ver_max;
  k_qsa_rotg4_snap_all10<<<dim3(8, 2, n_qsa), 256, 0, s>>>(d_metas, d_pos0);
#endif
}

void launch_q4_qsa_restore_all(const Q4QsaVerifyMeta* d_metas, const int32_t* d_pos0,
                               const int32_t* d_n_commit, int n_qsa, cudaStream_t s, int ver_max) {
  if (n_qsa <= 0) return;
#if defined(YSKN_HIP_RDNA4)
  if (ver_max > 8) {
    k_qsa_restore_all10<16><<<dim3(17, 2, n_qsa), 256, 0, s>>>(d_metas, d_pos0, d_n_commit);
  } else {
    k_qsa_restore_all10<8><<<dim3(9, 2, n_qsa), 256, 0, s>>>(d_metas, d_pos0, d_n_commit);
  }
#else
  (void)ver_max;
  k_qsa_restore_all10<8><<<dim3(9, 2, n_qsa), 256, 0, s>>>(d_metas, d_pos0, d_n_commit);
#endif
}

void launch_q4_qsa_index_select(
    const float* iq, const uint8_t* idx_kp_fp8, const float* idx_kp_sc,
    const int32_t* d_pos0, int T, int max_groups_cap, int32_t* d_sel_idx,
    float* d_idx_scores, cudaStream_t s, int score_batch_cap) {
  if (T == 1 && q4_pdl_enabled(4)) {
    q4_launch_pdl<4>(dim3((max_groups_cap + 7) / 8, 1), dim3(256), 0, s, k_qsa_idx_score_pdl<true>,
                     iq, idx_kp_fp8, idx_kp_sc, d_pos0, max_groups_cap, d_idx_scores, 0);
    q4_launch_pdl<4>(dim3(1), dim3(256), 0, s, k_qsa_idx_topk512_pdl<true>,
                     d_idx_scores, d_pos0, max_groups_cap, d_sel_idx, 0);
#if !defined(YSKN_HIP_RDNA4)
  } else if (T >= 16 && q4_runtime_use_wmma(k_qsa_idx_score_wmma)) {
    // Score + select in slices of score_batch_cap rows so the [rows, G] score scratch does not have to grow with the
    // prefill chunk (long contexts keep a 64-row scratch and still read the prompt in kTmax-token chunks).
    const int step = (score_batch_cap > 0 && score_batch_cap < T) ? score_batch_cap : T;
    for (int t0 = 0; t0 < T; t0 += step) {
      const int tb = (t0 + step <= T) ? step : (T - t0);
      k_qsa_idx_score_wmma<<<dim3((max_groups_cap + 63) / 64, (tb + 15) / 16), 128, 0, s>>>(
          iq + size_t(t0) * 512, idx_kp_fp8, idx_kp_sc, d_pos0, tb, max_groups_cap, d_idx_scores, t0);
      k_qsa_idx_topk512_pdl<false><<<tb, 256, 0, s>>>(d_idx_scores, d_pos0, max_groups_cap,
                                                    d_sel_idx + size_t(t0) * 2051, t0);
    }
#endif
  } else {
    const int step = (score_batch_cap > 0) ? score_batch_cap : T;
    for (int t0 = 0; t0 < T; t0 += step) {
      const int tb = (t0 + step <= T) ? step : (T - t0);
#if defined(YSKN_HIP_RDNA4)
      if (tb >= 8) {
        k_qsa_idx_score_wmma_hip<<<dim3((max_groups_cap + 63) / 64, (tb + 15) / 16), 128, 0, s>>>(
            iq + size_t(t0) * 512, idx_kp_fp8, idx_kp_sc, d_pos0, tb, max_groups_cap, d_idx_scores, t0);
      } else {
        k_qsa_idx_score_pdl<false><<<dim3((max_groups_cap + 7) / 8, tb), 256, 0, s>>>(
            iq + size_t(t0) * 512, idx_kp_fp8, idx_kp_sc, d_pos0, max_groups_cap, d_idx_scores, t0);
      }
#else
      k_qsa_idx_score_pdl<false><<<dim3((max_groups_cap + 7) / 8, tb), 256, 0, s>>>(
          iq + size_t(t0) * 512, idx_kp_fp8, idx_kp_sc, d_pos0, max_groups_cap, d_idx_scores, t0);
#endif
      k_qsa_idx_topk512_pdl<false><<<tb, 256, 0, s>>>(
          d_idx_scores, d_pos0, max_groups_cap, d_sel_idx + size_t(t0) * 2051, t0);
    }
  }
}

void launch_q4_qsa_attn(
    const float* q, const float* gate,
    const uint16_t* k_bf16, const uint16_t* v_bf16, Q4RotG4Layer rotg4,
    const int32_t* d_sel_idx, const int32_t* d_pos0, int T, int max_ctx,
    float* part_m, float* part_l, float* part_o,
    float* out4096, __half* out4096_h, cudaStream_t s,
    uint16_t* k_dec_scratch, uint16_t* v_dec_scratch, int host_ctx_len,
    uint32_t* used_mask_scratch, bool force_split,
    Q4QsaRingSnapshot ring_snapshot, Q4QsaPrefillView prefill) {
  const bool use_tiled = !force_split && T >= 16;
  if (use_tiled && q4_runtime_has_sm80(k_qsa_attn_prefill_tc<false>)) {
    if (rotg4.enabled && k_dec_scratch && v_dec_scratch && host_ctx_len > 0) {
#if defined(YSKN_HIP_RDNA4)
      if (d_sel_idx && q4_rdna4_fp8_enabled()) {
        const int dense_rows = prefill.rows ? qsa_dense_rows(prefill.pos0, T) : 0;
        if (dense_rows > 0) {
          k_qsa_rotg4_decode_all_kv<<<dim3(2, (host_ctx_len + 3) / 4), 128, 0, s>>>(
              rotg4, max_ctx, host_ctx_len, k_dec_scratch, v_dec_scratch);
          k_qsa_attn_prefill_tc<true><<<dim3(2, dense_rows), 256, 0, s>>>(
              q, gate, k_dec_scratch, v_dec_scratch, rotg4, nullptr, prefill, d_pos0,
              host_ctx_len, /*inv_fwht_out=*/true, out4096, out4096_h);
        }
        if (dense_rows == T) return;
        const uint32_t* umask = nullptr;
        if (used_mask_scratch) {
          const int n_words = (host_ctx_len + 31) >> 5;
          cudaMemsetAsync(used_mask_scratch, 0, size_t(n_words) * sizeof(uint32_t), s);
          const int total_sel = (T - dense_rows) * kQsaSelectedKeys;
          k_qsa_mark_used_kv<<<(total_sel + 255) / 256, 256, 0, s>>>(
              d_sel_idx + size_t(dense_rows) * kQsaSelectedKeys, total_sel, host_ctx_len, used_mask_scratch);
          umask = used_mask_scratch;
        }
        // Packed FP8 and its scales fit both the base keys and saved BF16
        // overrides within the two-byte-per-element predecode allocation.
        const int kv_stride = host_ctx_len + (prefill.tags ? prefill.rows : 0);
        const size_t fp8_bytes = size_t(2) * kv_stride * 256;
        uint8_t* k_fp8 = reinterpret_cast<uint8_t*>(k_dec_scratch);
        float*   k_sc  = reinterpret_cast<float*>(k_fp8 + fp8_bytes);
        uint8_t* v_fp8 = reinterpret_cast<uint8_t*>(v_dec_scratch);
        float*   v_sc  = reinterpret_cast<float*>(v_fp8 + fp8_bytes);
        k_qsa_rotg4_decode_all_kv_fp8_hip<<<dim3(2, (kv_stride + 3) / 4), 128, 0, s>>>(
            rotg4, max_ctx, host_ctx_len, kv_stride, prefill, k_fp8, k_sc, v_fp8, v_sc, umask);
        k_qsa_attn_prefill_fp8_hip<<<dim3(2, T - dense_rows), 256, 0, s>>>(
            q, gate, k_fp8, k_sc, v_fp8, v_sc, d_sel_idx, d_pos0,
            host_ctx_len, kv_stride, prefill, dense_rows, /*inv_fwht_out=*/true, out4096, out4096_h);
      } else {
        k_qsa_rotg4_decode_all_kv<<<dim3(2, (host_ctx_len + 3) / 4), 128, 0, s>>>(
            rotg4, max_ctx, host_ctx_len, k_dec_scratch, v_dec_scratch, nullptr);
        if (!d_sel_idx && !prefill.tags && T >= 2) {
          k_qsa_attn_prefill_dense2_hip<<<dim3(2, (T + 1) / 2), 256, 0, s>>>(
              q, gate, k_dec_scratch, v_dec_scratch, d_pos0, T,
              host_ctx_len, /*inv_fwht_out=*/true, out4096, out4096_h);
        } else {
          k_qsa_attn_prefill_tc<true><<<dim3(2, T), 256, 0, s>>>(
              q, gate, k_dec_scratch, v_dec_scratch, rotg4, d_sel_idx, prefill, d_pos0,
              host_ctx_len, /*inv_fwht_out=*/true, out4096, out4096_h);
        }
      }
    } else {
      k_qsa_attn_prefill_tc<false><<<dim3(2, T), 256, 0, s>>>(
          q, gate, k_bf16, v_bf16, rotg4, d_sel_idx, prefill, d_pos0,
          max_ctx, rotg4.enabled, out4096, out4096_h);
    }
#else
      (void)used_mask_scratch;
      k_qsa_rotg4_decode_all_kv<<<dim3(2, (host_ctx_len + 3) / 4), 128, 0, s>>>(
          rotg4, max_ctx, host_ctx_len, k_dec_scratch, v_dec_scratch);
      k_qsa_attn_prefill_tc<true><<<dim3(2, T), 128, 0, s>>>(
          q, gate, k_dec_scratch, v_dec_scratch, rotg4, d_sel_idx, prefill, d_pos0,
          host_ctx_len, /*inv_fwht_out=*/true, out4096, out4096_h);
    } else {
      k_qsa_attn_prefill_tc<false><<<dim3(2, T), 128, 0, s>>>(
          q, gate, k_bf16, v_bf16, rotg4, d_sel_idx, prefill, d_pos0,
          max_ctx, rotg4.enabled, out4096, out4096_h);
    }
#endif
    return;
  }
  if (use_tiled && q4_runtime_use_wmma(k_qsa_attn_prefill_wmma<false>)) {
    if (rotg4.enabled && k_dec_scratch && v_dec_scratch && host_ctx_len > 0) {
      k_qsa_rotg4_decode_all_kv<<<dim3(2, (host_ctx_len + 3) / 4), 128, 0, s>>>(
          rotg4, max_ctx, host_ctx_len, k_dec_scratch, v_dec_scratch);
      k_qsa_attn_prefill_wmma<true><<<dim3(2, T), 128, 0, s>>>(
          q, gate, k_dec_scratch, v_dec_scratch, rotg4, d_sel_idx, prefill, d_pos0,
          host_ctx_len, /*inv_fwht_out=*/true, out4096, out4096_h);
    } else {
      k_qsa_attn_prefill_wmma<false><<<dim3(2, T), 128, 0, s>>>(
          q, gate, k_bf16, v_bf16, rotg4, d_sel_idx, prefill, d_pos0,
          max_ctx, rotg4.enabled, out4096, out4096_h);
    }
    return;
  }
  const int n_splits = (force_split || T <= 8) ? QSA_SPLITS_DECODE : QSA_SPLITS_PREFILL;
  if (T <= 8 && q4_pdl_enabled(4)) {
    q4_launch_pdl<4>(dim3(2, n_splits, T), dim3(256), 0, s, k_qsa_attn_gqa8_split_pdl<true>,
                     q, k_bf16, v_bf16, rotg4, d_sel_idx, d_pos0, max_ctx, n_splits,
                     part_m, part_l, part_o, ring_snapshot, prefill);
    q4_launch_pdl<4>(dim3(16, T), dim3(256), 0, s, k_qsa_attn_combine_pdl<true>,
                     part_m, part_l, part_o, gate, rotg4.enabled, n_splits, out4096, out4096_h);
  } else {
    k_qsa_attn_gqa8_split_pdl<false><<<dim3(2, n_splits, T), 256, 0, s>>>(
        q, k_bf16, v_bf16, rotg4, d_sel_idx, d_pos0, max_ctx, n_splits,
        part_m, part_l, part_o, ring_snapshot, prefill);
    k_qsa_attn_combine_pdl<false><<<dim3(16, T), 256, 0, s>>>(
        part_m, part_l, part_o, gate, rotg4.enabled, n_splits, out4096, out4096_h);
  }
}

}  // namespace yskn_q4
