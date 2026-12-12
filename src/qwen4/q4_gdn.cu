// SPDX-License-Identifier: Apache-2.0
// YASAKANI Qwen4-35B-A3B v5-PDL Gated DeltaNet (GDN) Kernels (128B-Coalesced S + Full Blackwell PDL)
#include "q4_kernels.cuh"
#include "q4_quant_dev.cuh"
#include "q4_gdn_chunk64.cuh"
#include <cmath>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace yskn_q4 {
namespace {

// Step 1: 65-CTA 0-Barrier float4 Warp-Shuffle Conv1d(k=4, 8192ch) + SiLU + L2-norm Q/K + beta/g + Fused qkvz8 Save (PDL!)
//   - CTAs 0..15  : Q (16 heads, 1 warp/head, float4, 0 barriers!)
//   - CTAs 16..31 : K (16 heads, 1 warp/head, float4, 0 barriers!)
//   - CTAs 32..63 : V (32 CTAs x 32 lanes x float4 = 4096 ch, 100% coalesced 128B conv_state/qkvz/v_out, 0 barriers!)
//   - CTA  64     : ab (32 heads = 1 full warp, 0 idle threads!)
//   - Total = 65 CTAs -> leaves 105 SMs free on RTX 5090 for concurrent PDL preload of 128-CTA gdn.state_m8!
template <bool UsePDL, bool WriteState = true>
__global__ void __launch_bounds__(32, 16) k_gdn_conv_l2_ab_pdl(
    const float* qkvz,  // [T, 12288] (mutable! MUST NOT be __restrict__ -> avoids LDG.E.CONSTANT on Blackwell PDL)
    const float* ab,    // [T, 64] (mutable!)
    const float* __restrict__ cw,    // [8192, 4]
    float* state,                    // [8192, 3] (mutable across steps!)
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ q_out, float* __restrict__ k_out, float* __restrict__ v_out,
    float* __restrict__ beta_out, float* __restrict__ g_out,
    float* __restrict__ qkvz8_save_opt, int T) {
  const int blk  = static_cast<int>(blockIdx.x);
  const int lane = threadIdx.x;  // 0..31

  if (blk == 64) {
    const float a_exp = -expf(__ldg(A_log + lane));
    const float dtb   = __ldg(dt_bias + lane);
    if constexpr (UsePDL) q4_pdl_wait();
    for (int t = 0; t < T; ++t) {
      const float a = q4_ldca_f32(ab + size_t(t) * 64 + lane);
      const float b = q4_ldca_f32(ab + size_t(t) * 64 + 32 + lane);
      beta_out[size_t(t) * 32 + lane] = 1.0f / (1.0f + expf(-b));
      const float x = a + dtb;
      const float sp = (x > 20.0f) ? x : log1pf(expf(x));
      g_out[size_t(t) * 32 + lane] = a_exp * sp;
    }
    if constexpr (UsePDL) q4_pdl_trigger();
    return;
  }

  if (blk < 32) {
    // Q (blk 0..15) or K (blk 16..31): 1 warp = 1 head (128 dims = 32 lanes x float4!)
    const bool is_q = (blk < 16);
    const int head = is_q ? blk : (blk - 16);
    const float qscale = is_q ? 0.08838834764831845f : 1.0f;
    float* dst_base = is_q ? q_out : k_out;
    const int c0 = blk * 128 + lane * 4;

    // Prefetch conv weights (4 x float4) & conv_state (3 x float4 = 12 contiguous floats!) BEFORE PDL wait!
    const float4* cw4 = reinterpret_cast<const float4*>(cw) + c0;
    const float4 w0 = __ldg(cw4 + 0);
    const float4 w1 = __ldg(cw4 + 1);
    const float4 w2 = __ldg(cw4 + 2);
    const float4 w3 = __ldg(cw4 + 3);
    float4* sp4 = reinterpret_cast<float4*>(state + size_t(c0) * 3);
    const float4 st0 = UsePDL ? q4_ldcg_f4(sp4 + 0) : q4_ldca_f4(sp4 + 0);
    const float4 st1 = UsePDL ? q4_ldcg_f4(sp4 + 1) : q4_ldca_f4(sp4 + 1);
    const float4 st2 = UsePDL ? q4_ldcg_f4(sp4 + 2) : q4_ldca_f4(sp4 + 2);
    float s00 = st0.x, s01 = st0.y, s02 = st0.z;
    float s10 = st0.w, s11 = st1.x, s12 = st1.y;
    float s20 = st1.z, s21 = st1.w, s22 = st2.x;
    float s30 = st2.y, s31 = st2.z, s32 = st2.w;

    if constexpr (UsePDL) q4_pdl_wait();

    for (int t = 0; t < T; ++t) {
      const float4 xv = q4_ldca_f4(reinterpret_cast<const float4*>(qkvz + size_t(t) * 12288 + c0));
      if (qkvz8_save_opt) {
        reinterpret_cast<float4*>(qkvz8_save_opt + size_t(t) * 8192 + c0)[0] = xv;
      }
      const float y0 = fmaf(w0.w, xv.x, fmaf(w0.z, s02, fmaf(w0.y, s01, w0.x * s00)));
      const float y1 = fmaf(w1.w, xv.y, fmaf(w1.z, s12, fmaf(w1.y, s11, w1.x * s10)));
      const float y2 = fmaf(w2.w, xv.z, fmaf(w2.z, s22, fmaf(w2.y, s21, w2.x * s20)));
      const float y3 = fmaf(w3.w, xv.w, fmaf(w3.z, s32, fmaf(w3.y, s31, w3.x * s30)));
      s00 = s01; s01 = s02; s02 = xv.x;
      s10 = s11; s11 = s12; s12 = xv.y;
      s20 = s21; s21 = s22; s22 = xv.z;
      s30 = s31; s31 = s32; s32 = xv.w;
      const float a0 = y0 / (1.0f + expf(-y0));
      const float a1 = y1 / (1.0f + expf(-y1));
      const float a2 = y2 / (1.0f + expf(-y2));
      const float a3 = y3 / (1.0f + expf(-y3));
      const float ss = q4_warp_sum(fmaf(a3, a3, fmaf(a2, a2, fmaf(a1, a1, a0 * a0))));
      const float inv = rsqrtf(ss + 1e-6f) * qscale;
      reinterpret_cast<float4*>(dst_base + (size_t(t) * 16 + head) * 128 + lane * 4)[0] =
          make_float4(a0 * inv, a1 * inv, a2 * inv, a3 * inv);
    }
    if constexpr (UsePDL) q4_pdl_trigger();
    if constexpr (WriteState) {
      sp4[0] = make_float4(s00, s01, s02, s10);
      sp4[1] = make_float4(s11, s12, s20, s21);
      sp4[2] = make_float4(s22, s30, s31, s32);
    }
    return;
  }

  // V (blk 32..63): 32 CTAs x 32 lanes x float4 = 4096 channels (100% coalesced 128B conv_state/qkvz/v_out, 0 barriers!)
  const int v_ch0 = (blk - 32) * 128 + lane * 4;
  const int c0    = 4096 + v_ch0;
  const float4* cw4 = reinterpret_cast<const float4*>(cw) + c0;
  const float4 w0 = __ldg(cw4 + 0);
  const float4 w1 = __ldg(cw4 + 1);
  const float4 w2 = __ldg(cw4 + 2);
  const float4 w3 = __ldg(cw4 + 3);
  float4* sp4 = reinterpret_cast<float4*>(state + size_t(c0) * 3);
  const float4 st0 = UsePDL ? q4_ldcg_f4(sp4 + 0) : q4_ldca_f4(sp4 + 0);
  const float4 st1 = UsePDL ? q4_ldcg_f4(sp4 + 1) : q4_ldca_f4(sp4 + 1);
  const float4 st2 = UsePDL ? q4_ldcg_f4(sp4 + 2) : q4_ldca_f4(sp4 + 2);
  float s00 = st0.x, s01 = st0.y, s02 = st0.z;
  float s10 = st0.w, s11 = st1.x, s12 = st1.y;
  float s20 = st1.z, s21 = st1.w, s22 = st2.x;
  float s30 = st2.y, s31 = st2.z, s32 = st2.w;

  if constexpr (UsePDL) q4_pdl_wait();

  for (int t = 0; t < T; ++t) {
    const float4 xv = q4_ldca_f4(reinterpret_cast<const float4*>(qkvz + size_t(t) * 12288 + c0));
    if (qkvz8_save_opt) {
      reinterpret_cast<float4*>(qkvz8_save_opt + size_t(t) * 8192 + c0)[0] = xv;
    }
    const float y0 = fmaf(w0.w, xv.x, fmaf(w0.z, s02, fmaf(w0.y, s01, w0.x * s00)));
    const float y1 = fmaf(w1.w, xv.y, fmaf(w1.z, s12, fmaf(w1.y, s11, w1.x * s10)));
    const float y2 = fmaf(w2.w, xv.z, fmaf(w2.z, s22, fmaf(w2.y, s21, w2.x * s20)));
    const float y3 = fmaf(w3.w, xv.w, fmaf(w3.z, s32, fmaf(w3.y, s31, w3.x * s30)));
    s00 = s01; s01 = s02; s02 = xv.x;
    s10 = s11; s11 = s12; s12 = xv.y;
    s20 = s21; s21 = s22; s22 = xv.z;
    s30 = s31; s31 = s32; s32 = xv.w;
    reinterpret_cast<float4*>(v_out + size_t(t) * 4096 + v_ch0)[0] = make_float4(
        y0 / (1.0f + expf(-y0)),
        y1 / (1.0f + expf(-y1)),
        y2 / (1.0f + expf(-y2)),
        y3 / (1.0f + expf(-y3)));
  }
  if constexpr (UsePDL) q4_pdl_trigger();
  if constexpr (WriteState) {
    sp4[0] = make_float4(s00, s01, s02, s10);
    sp4[1] = make_float4(s11, s12, s20, s21);
    sp4[2] = make_float4(s22, s30, s31, s32);
  }
}

// Step 2a: M=1 128-CTA x 256-Thread 128B-Coalesced L2-Hot Recurrent Delta Rule (NO stcs!)
//   - Full 128B cache-line coalesced reads & L2-writeback stores keep 60 MiB S_pool HOT in RTX 5090 96 MiB L2!
//   - Only 1 token -> 2 barriers total; 4x fewer memory transactions per LDG/STG than 32B-sector layout!
template <bool UsePDL, bool WriteState = true>
__global__ void __launch_bounds__(256, 3) k_gdn_state_m1_128b_pdl(
    const float* q, const float* k, const float* v,
    const float* beta, const float* g,
    float* S, float* __restrict__ core) {
  __shared__ __align__(16) float s_k[128];
  __shared__ __align__(16) float s_q[128];
  __shared__ __align__(16) float s_v[32];
  __shared__ float s_kv[8][32];
  __shared__ float s_out[8][32];

  const int h   = static_cast<int>(blockIdx.x);        // 0..31 (V head)
  const int kh  = h >> 1;                              // 0..15 (QK head)
  const int vc0 = static_cast<int>(blockIdx.y) * 32;   // 0, 32, 64, 96
  const int tid = threadIdx.x;                         // 0..255
  const int rg  = tid >> 5;                            // 0..7 (8 K-row groups of 16)
  const int col = tid & 31;                            // 0..31 (32 contiguous V-cols = full 128B cache line!)

  // 128B-coalesced L2-cached cg loads of S BEFORE PDL wait (NO L2::256B overfetch!)
  float sreg[16];
  float* S_h = S + size_t(h) * 128 * 128 + vc0;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
#if defined(YSKN_HIP_RDNA4)
    sreg[i] = S_h[(rg * 16 + i) * 128 + col];
#else
    sreg[i] = q4_ldcg_f32(S_h + (rg * 16 + i) * 128 + col);
#endif
  }

  if constexpr (UsePDL) q4_pdl_wait();

  if (tid < 32) {
    reinterpret_cast<float4*>(s_k)[tid] = q4_ldca_f4(reinterpret_cast<const float4*>(k + size_t(kh) * 128) + tid);
    reinterpret_cast<float4*>(s_q)[tid] = q4_ldca_f4(reinterpret_cast<const float4*>(q + size_t(kh) * 128) + tid);
  } else if (tid < 40) {
    reinterpret_cast<float4*>(s_v)[tid - 32] = q4_ldca_f4(reinterpret_cast<const float4*>(v + size_t(h) * 128 + vc0) + (tid - 32));
  }
  __syncthreads();

  const float dec = expf(q4_ldca_f32(g + h));
  const float bt  = q4_ldca_f32(beta + h);

  const float4* sk4 = reinterpret_cast<const float4*>(s_k + rg * 16);
  const float4* sq4 = reinterpret_cast<const float4*>(s_q + rg * 16);
  const float4 k0 = sk4[0], k1 = sk4[1], k2 = sk4[2], k3 = sk4[3];

  float kv_p = 0.0f;
  sreg[0] *= dec; kv_p = fmaf(sreg[0], k0.x, kv_p);
  sreg[1] *= dec; kv_p = fmaf(sreg[1], k0.y, kv_p);
  sreg[2] *= dec; kv_p = fmaf(sreg[2], k0.z, kv_p);
  sreg[3] *= dec; kv_p = fmaf(sreg[3], k0.w, kv_p);
  sreg[4] *= dec; kv_p = fmaf(sreg[4], k1.x, kv_p);
  sreg[5] *= dec; kv_p = fmaf(sreg[5], k1.y, kv_p);
  sreg[6] *= dec; kv_p = fmaf(sreg[6], k1.z, kv_p);
  sreg[7] *= dec; kv_p = fmaf(sreg[7], k1.w, kv_p);
  sreg[8] *= dec; kv_p = fmaf(sreg[8], k2.x, kv_p);
  sreg[9] *= dec; kv_p = fmaf(sreg[9], k2.y, kv_p);
  sreg[10] *= dec; kv_p = fmaf(sreg[10], k2.z, kv_p);
  sreg[11] *= dec; kv_p = fmaf(sreg[11], k2.w, kv_p);
  sreg[12] *= dec; kv_p = fmaf(sreg[12], k3.x, kv_p);
  sreg[13] *= dec; kv_p = fmaf(sreg[13], k3.y, kv_p);
  sreg[14] *= dec; kv_p = fmaf(sreg[14], k3.z, kv_p);
  sreg[15] *= dec; kv_p = fmaf(sreg[15], k3.w, kv_p);
  s_kv[rg][col] = kv_p;
  __syncthreads();

  const float kv_mem =
      ((s_kv[0][col] + s_kv[1][col]) + (s_kv[2][col] + s_kv[3][col])) +
      ((s_kv[4][col] + s_kv[5][col]) + (s_kv[6][col] + s_kv[7][col]));
  const float delta = (s_v[col] - kv_mem) * bt;

  const float4 q0 = sq4[0], q1 = sq4[1], q2 = sq4[2], q3 = sq4[3];
  float o_p = 0.0f;
  sreg[0] = fmaf(k0.x, delta, sreg[0]); o_p = fmaf(sreg[0], q0.x, o_p);
  sreg[1] = fmaf(k0.y, delta, sreg[1]); o_p = fmaf(sreg[1], q0.y, o_p);
  sreg[2] = fmaf(k0.z, delta, sreg[2]); o_p = fmaf(sreg[2], q0.z, o_p);
  sreg[3] = fmaf(k0.w, delta, sreg[3]); o_p = fmaf(sreg[3], q0.w, o_p);
  sreg[4] = fmaf(k1.x, delta, sreg[4]); o_p = fmaf(sreg[4], q1.x, o_p);
  sreg[5] = fmaf(k1.y, delta, sreg[5]); o_p = fmaf(sreg[5], q1.y, o_p);
  sreg[6] = fmaf(k1.z, delta, sreg[6]); o_p = fmaf(sreg[6], q1.z, o_p);
  sreg[7] = fmaf(k1.w, delta, sreg[7]); o_p = fmaf(sreg[7], q1.w, o_p);
  sreg[8] = fmaf(k2.x, delta, sreg[8]); o_p = fmaf(sreg[8], q2.x, o_p);
  sreg[9] = fmaf(k2.y, delta, sreg[9]); o_p = fmaf(sreg[9], q2.y, o_p);
  sreg[10] = fmaf(k2.z, delta, sreg[10]); o_p = fmaf(sreg[10], q2.z, o_p);
  sreg[11] = fmaf(k2.w, delta, sreg[11]); o_p = fmaf(sreg[11], q2.w, o_p);
  sreg[12] = fmaf(k3.x, delta, sreg[12]); o_p = fmaf(sreg[12], q3.x, o_p);
  sreg[13] = fmaf(k3.y, delta, sreg[13]); o_p = fmaf(sreg[13], q3.y, o_p);
  sreg[14] = fmaf(k3.z, delta, sreg[14]); o_p = fmaf(sreg[14], q3.z, o_p);
  sreg[15] = fmaf(k3.w, delta, sreg[15]); o_p = fmaf(sreg[15], q3.w, o_p);
  s_out[rg][col] = o_p;
  __syncthreads();

  if (rg == 0) {
    const float ot =
        ((s_out[0][col] + s_out[1][col]) + (s_out[2][col] + s_out[3][col])) +
        ((s_out[4][col] + s_out[5][col]) + (s_out[6][col] + s_out[7][col]));
    core[size_t(h) * 128 + vc0 + col] = ot;
  }

  // Trigger GDN_norm_gate BEFORE draining 2.0 MB S writeback!
  if constexpr (UsePDL) q4_pdl_trigger();

  if constexpr (WriteState) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      S_h[(rg * 16 + i) * 128 + col] = sreg[i];  // L2-writeback (NO stcs!) keeps 60 MiB S_pool hot in L2!
    }
  }
}

// Step 2b: M=2..8 128-CTA (dim3(32, 4)) x 256-Thread 1-WAVE 128B-Coalesced Double-Buffered Recurrent Delta Rule!
//   - 128 CTAs <= 170 SMs (1.00 SINGLE WAVE, zero 1.5x wave tail vs 256 CTAs!)
//   - Full 128B cache-line coalesced L2-hot reads of S (4x fewer L2 tag/MSHR requests vs 32B-sector layout!)
//   - sreg[16] -> REG ~60 (vs 104!), 8 warps/SM, float4 LDS.128, double-buffered s_kv[2] + deferred parallel s_out[T_MAX]
//     -> ONLY 1 __syncthreads()/token + all T warps reduce/store core in parallel!
//   - BIT-EXACT reduction order across T=1 decode, T<=8 verify, and commit_all30!
template <int T_MAX, bool UsePDL, bool WriteState>
__global__ void __launch_bounds__(256, 3) k_gdn_state_m8_128b_pdl(
    const float* q, const float* k, const float* v,
    const float* beta, const float* g,
    float* S, float* __restrict__ core, int T) {
  __shared__ __align__(16) float s_k[T_MAX][128];
  __shared__ __align__(16) float s_q[T_MAX][128];
  __shared__ __align__(16) float s_v[T_MAX][32];
  __shared__ float s_kv[2][8][32];
  __shared__ float s_out[T_MAX][8][32];
  __shared__ float s_dec[T_MAX];
  __shared__ float s_bt[T_MAX];

  const int h   = static_cast<int>(blockIdx.x);        // 0..31 (V head)
  const int kh  = h >> 1;                              // 0..15 (QK head)
  const int vc0 = static_cast<int>(blockIdx.y) * 32;   // 0, 32, 64, 96
  const int tid = threadIdx.x;                         // 0..255
  const int rg  = tid >> 5;                            // 0..7 (8 K-row groups of 16)
  const int col = tid & 31;                            // 0..31 (32 contiguous V-cols = full 128B cache line!)

  // 128B-coalesced L2-cached cg loads of S BEFORE PDL wait (NO L2::256B overfetch!)
  float sreg[16];
  float* S_h = S + size_t(h) * 128 * 128 + vc0;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
#if defined(YSKN_HIP_RDNA4)
    sreg[i] = S_h[(rg * 16 + i) * 128 + col];
#else
    sreg[i] = q4_ldcg_f32(S_h + (rg * 16 + i) * 128 + col);
#endif
  }

  if constexpr (UsePDL) q4_pdl_wait();

  // 1-Pass float4 preload of ALL T <= T_MAX tokens into SMEM (256 threads = 1 iter for T=8!)
  if (tid < T * 32) {
    const int t  = tid >> 5;
    const int d4 = tid & 31;
    reinterpret_cast<float4*>(s_k[t])[d4] =
        q4_ldca_f4(reinterpret_cast<const float4*>(k + (size_t(t) * 16 + kh) * 128) + d4);
    reinterpret_cast<float4*>(s_q[t])[d4] =
        q4_ldca_f4(reinterpret_cast<const float4*>(q + (size_t(t) * 16 + kh) * 128) + d4);
  }
  if (tid < T * 8) {
    const int t  = tid >> 3;
    const int c4 = tid & 7;
    reinterpret_cast<float4*>(s_v[t])[c4] =
        q4_ldca_f4(reinterpret_cast<const float4*>(v + (size_t(t) * 32 + h) * 128 + vc0) + c4);
  }
  if (tid < T) {
    s_dec[tid] = expf(q4_ldca_f32(g + size_t(tid) * 32 + h));
    s_bt[tid]  = q4_ldca_f32(beta + size_t(tid) * 32 + h);
  }
  __syncthreads();

  for (int t = 0; t < T; ++t) {
    const int slot = t & 1;
    const float dec = s_dec[t];
    const float bt  = s_bt[t];
    const float4* sk4 = reinterpret_cast<const float4*>(s_k[t] + rg * 16);
    const float4* sq4 = reinterpret_cast<const float4*>(s_q[t] + rg * 16);
    const float4 k0 = sk4[0], k1 = sk4[1], k2 = sk4[2], k3 = sk4[3];

    float kv_p = 0.0f;
    sreg[0] *= dec; kv_p = fmaf(sreg[0], k0.x, kv_p);
    sreg[1] *= dec; kv_p = fmaf(sreg[1], k0.y, kv_p);
    sreg[2] *= dec; kv_p = fmaf(sreg[2], k0.z, kv_p);
    sreg[3] *= dec; kv_p = fmaf(sreg[3], k0.w, kv_p);
    sreg[4] *= dec; kv_p = fmaf(sreg[4], k1.x, kv_p);
    sreg[5] *= dec; kv_p = fmaf(sreg[5], k1.y, kv_p);
    sreg[6] *= dec; kv_p = fmaf(sreg[6], k1.z, kv_p);
    sreg[7] *= dec; kv_p = fmaf(sreg[7], k1.w, kv_p);
    sreg[8] *= dec; kv_p = fmaf(sreg[8], k2.x, kv_p);
    sreg[9] *= dec; kv_p = fmaf(sreg[9], k2.y, kv_p);
    sreg[10] *= dec; kv_p = fmaf(sreg[10], k2.z, kv_p);
    sreg[11] *= dec; kv_p = fmaf(sreg[11], k2.w, kv_p);
    sreg[12] *= dec; kv_p = fmaf(sreg[12], k3.x, kv_p);
    sreg[13] *= dec; kv_p = fmaf(sreg[13], k3.y, kv_p);
    sreg[14] *= dec; kv_p = fmaf(sreg[14], k3.z, kv_p);
    sreg[15] *= dec; kv_p = fmaf(sreg[15], k3.w, kv_p);
    s_kv[slot][rg][col] = kv_p;
    __syncthreads();

    const float kv_mem =
        ((s_kv[slot][0][col] + s_kv[slot][1][col]) + (s_kv[slot][2][col] + s_kv[slot][3][col])) +
        ((s_kv[slot][4][col] + s_kv[slot][5][col]) + (s_kv[slot][6][col] + s_kv[slot][7][col]));
    const float delta = (s_v[t][col] - kv_mem) * bt;

    const float4 q0 = sq4[0], q1 = sq4[1], q2 = sq4[2], q3 = sq4[3];
    float o_p = 0.0f;
    sreg[0] = fmaf(k0.x, delta, sreg[0]); o_p = fmaf(sreg[0], q0.x, o_p);
    sreg[1] = fmaf(k0.y, delta, sreg[1]); o_p = fmaf(sreg[1], q0.y, o_p);
    sreg[2] = fmaf(k0.z, delta, sreg[2]); o_p = fmaf(sreg[2], q0.z, o_p);
    sreg[3] = fmaf(k0.w, delta, sreg[3]); o_p = fmaf(sreg[3], q0.w, o_p);
    sreg[4] = fmaf(k1.x, delta, sreg[4]); o_p = fmaf(sreg[4], q1.x, o_p);
    sreg[5] = fmaf(k1.y, delta, sreg[5]); o_p = fmaf(sreg[5], q1.y, o_p);
    sreg[6] = fmaf(k1.z, delta, sreg[6]); o_p = fmaf(sreg[6], q1.z, o_p);
    sreg[7] = fmaf(k1.w, delta, sreg[7]); o_p = fmaf(sreg[7], q1.w, o_p);
    sreg[8] = fmaf(k2.x, delta, sreg[8]); o_p = fmaf(sreg[8], q2.x, o_p);
    sreg[9] = fmaf(k2.y, delta, sreg[9]); o_p = fmaf(sreg[9], q2.y, o_p);
    sreg[10] = fmaf(k2.z, delta, sreg[10]); o_p = fmaf(sreg[10], q2.z, o_p);
    sreg[11] = fmaf(k2.w, delta, sreg[11]); o_p = fmaf(sreg[11], q2.w, o_p);
    sreg[12] = fmaf(k3.x, delta, sreg[12]); o_p = fmaf(sreg[12], q3.x, o_p);
    sreg[13] = fmaf(k3.y, delta, sreg[13]); o_p = fmaf(sreg[13], q3.y, o_p);
    sreg[14] = fmaf(k3.z, delta, sreg[14]); o_p = fmaf(sreg[14], q3.z, o_p);
    sreg[15] = fmaf(k3.w, delta, sreg[15]); o_p = fmaf(sreg[15], q3.w, o_p);
    s_out[t][rg][col] = o_p;
  }
  __syncthreads();

  // All T warps reduce & write 128B-coalesced core[] in parallel (zero idle warps!)
  if (rg < T) {
    const float ot =
        ((s_out[rg][0][col] + s_out[rg][1][col]) + (s_out[rg][2][col] + s_out[rg][3][col])) +
        ((s_out[rg][4][col] + s_out[rg][5][col]) + (s_out[rg][6][col] + s_out[rg][7][col]));
    core[(size_t(rg) * 32 + h) * 128 + vc0 + col] = ot;
  }

  // Trigger GDN_norm_gate BEFORE draining optional S writeback!
  if constexpr (UsePDL) q4_pdl_trigger();

  if constexpr (WriteState) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      S_h[(rg * 16 + i) * 128 + col] = sreg[i];
    }
  }
}

#if defined(YSKN_HIP_RDNA4)
// Step 2b-hip: M=9..16 128-CTA x 256-Thread 128B-Coalesced Recurrent Delta Rule (28 KiB LDS, 0-ULP exact to M=8)
template <bool WriteState = true>
__global__ void __launch_bounds__(256, 2) k_gdn_state_m16_128b_hip(
    const float* q, const float* k, const float* v,
    const float* beta, const float* g,
    float* S, float* __restrict__ core, int T) {
  __shared__ __align__(16) float s_k[16][128];
  __shared__ __align__(16) float s_q[16][128];
  __shared__ __align__(16) float s_v[16][32];
  __shared__ float s_kv[2][8][32];
  __shared__ float s_out[8][8][32];
  __shared__ float s_dec[16];
  __shared__ float s_bt[16];

  const int h   = static_cast<int>(blockIdx.x);        // 0..31 (V head)
  const int kh  = h >> 1;                              // 0..15 (QK head)
  const int vc0 = static_cast<int>(blockIdx.y) * 32;   // 0, 32, 64, 96
  const int tid = threadIdx.x;                         // 0..255
  const int rg  = tid >> 5;                            // 0..7
  const int col = tid & 31;                            // 0..31

  float sreg[16];
  float* S_h = S + size_t(h) * 128 * 128 + vc0;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    sreg[i] = S_h[(rg * 16 + i) * 128 + col];
  }

  for (int i = tid; i < T * 32; i += 256) {
    const int t  = i >> 5;
    const int d4 = i & 31;
    reinterpret_cast<float4*>(s_k[t])[d4] =
        q4_ldca_f4(reinterpret_cast<const float4*>(k + (size_t(t) * 16 + kh) * 128) + d4);
    reinterpret_cast<float4*>(s_q[t])[d4] =
        q4_ldca_f4(reinterpret_cast<const float4*>(q + (size_t(t) * 16 + kh) * 128) + d4);
  }
  for (int i = tid; i < T * 8; i += 256) {
    const int t  = i >> 3;
    const int c4 = i & 7;
    reinterpret_cast<float4*>(s_v[t])[c4] =
        q4_ldca_f4(reinterpret_cast<const float4*>(v + (size_t(t) * 32 + h) * 128 + vc0) + c4);
  }
  if (tid < T) {
    s_dec[tid] = expf(q4_ldca_f32(g + size_t(tid) * 32 + h));
    s_bt[tid]  = q4_ldca_f32(beta + size_t(tid) * 32 + h);
  }
  __syncthreads();

  for (int t = 0; t < T; ++t) {
    const int slot = t & 1;
    const float dec = s_dec[t];
    const float bt  = s_bt[t];
    const float4* sk4 = reinterpret_cast<const float4*>(s_k[t] + rg * 16);
    const float4* sq4 = reinterpret_cast<const float4*>(s_q[t] + rg * 16);
    const float4 k0 = sk4[0], k1 = sk4[1], k2 = sk4[2], k3 = sk4[3];

    float kv_p = 0.0f;
    sreg[0] *= dec; kv_p = fmaf(sreg[0], k0.x, kv_p);
    sreg[1] *= dec; kv_p = fmaf(sreg[1], k0.y, kv_p);
    sreg[2] *= dec; kv_p = fmaf(sreg[2], k0.z, kv_p);
    sreg[3] *= dec; kv_p = fmaf(sreg[3], k0.w, kv_p);
    sreg[4] *= dec; kv_p = fmaf(sreg[4], k1.x, kv_p);
    sreg[5] *= dec; kv_p = fmaf(sreg[5], k1.y, kv_p);
    sreg[6] *= dec; kv_p = fmaf(sreg[6], k1.z, kv_p);
    sreg[7] *= dec; kv_p = fmaf(sreg[7], k1.w, kv_p);
    sreg[8] *= dec; kv_p = fmaf(sreg[8], k2.x, kv_p);
    sreg[9] *= dec; kv_p = fmaf(sreg[9], k2.y, kv_p);
    sreg[10] *= dec; kv_p = fmaf(sreg[10], k2.z, kv_p);
    sreg[11] *= dec; kv_p = fmaf(sreg[11], k2.w, kv_p);
    sreg[12] *= dec; kv_p = fmaf(sreg[12], k3.x, kv_p);
    sreg[13] *= dec; kv_p = fmaf(sreg[13], k3.y, kv_p);
    sreg[14] *= dec; kv_p = fmaf(sreg[14], k3.z, kv_p);
    sreg[15] *= dec; kv_p = fmaf(sreg[15], k3.w, kv_p);
    s_kv[slot][rg][col] = kv_p;
    __syncthreads();

    const float kv_mem =
        ((s_kv[slot][0][col] + s_kv[slot][1][col]) + (s_kv[slot][2][col] + s_kv[slot][3][col])) +
        ((s_kv[slot][4][col] + s_kv[slot][5][col]) + (s_kv[slot][6][col] + s_kv[slot][7][col]));
    const float delta = (s_v[t][col] - kv_mem) * bt;

    const float4 q0 = sq4[0], q1 = sq4[1], q2 = sq4[2], q3 = sq4[3];
    float o_p = 0.0f;
    sreg[0] = fmaf(k0.x, delta, sreg[0]); o_p = fmaf(sreg[0], q0.x, o_p);
    sreg[1] = fmaf(k0.y, delta, sreg[1]); o_p = fmaf(sreg[1], q0.y, o_p);
    sreg[2] = fmaf(k0.z, delta, sreg[2]); o_p = fmaf(sreg[2], q0.z, o_p);
    sreg[3] = fmaf(k0.w, delta, sreg[3]); o_p = fmaf(sreg[3], q0.w, o_p);
    sreg[4] = fmaf(k1.x, delta, sreg[4]); o_p = fmaf(sreg[4], q1.x, o_p);
    sreg[5] = fmaf(k1.y, delta, sreg[5]); o_p = fmaf(sreg[5], q1.y, o_p);
    sreg[6] = fmaf(k1.z, delta, sreg[6]); o_p = fmaf(sreg[6], q1.z, o_p);
    sreg[7] = fmaf(k1.w, delta, sreg[7]); o_p = fmaf(sreg[7], q1.w, o_p);
    sreg[8] = fmaf(k2.x, delta, sreg[8]); o_p = fmaf(sreg[8], q2.x, o_p);
    sreg[9] = fmaf(k2.y, delta, sreg[9]); o_p = fmaf(sreg[9], q2.y, o_p);
    sreg[10] = fmaf(k2.z, delta, sreg[10]); o_p = fmaf(sreg[10], q2.z, o_p);
    sreg[11] = fmaf(k2.w, delta, sreg[11]); o_p = fmaf(sreg[11], q2.w, o_p);
    sreg[12] = fmaf(k3.x, delta, sreg[12]); o_p = fmaf(sreg[12], q3.x, o_p);
    sreg[13] = fmaf(k3.y, delta, sreg[13]); o_p = fmaf(sreg[13], q3.y, o_p);
    sreg[14] = fmaf(k3.z, delta, sreg[14]); o_p = fmaf(sreg[14], q3.z, o_p);
    sreg[15] = fmaf(k3.w, delta, sreg[15]); o_p = fmaf(sreg[15], q3.w, o_p);
    s_out[t & 7][rg][col] = o_p;
    if (t == 7) {
      __syncthreads();
      const float ot =
          ((s_out[rg][0][col] + s_out[rg][1][col]) + (s_out[rg][2][col] + s_out[rg][3][col])) +
          ((s_out[rg][4][col] + s_out[rg][5][col]) + (s_out[rg][6][col] + s_out[rg][7][col]));
      core[(size_t(rg) * 32 + h) * 128 + vc0 + col] = ot;
      __syncthreads();
    }
  }
  __syncthreads();

  const int rem = T - 8;
  if (rg < rem) {
    const float ot =
        ((s_out[rg][0][col] + s_out[rg][1][col]) + (s_out[rg][2][col] + s_out[rg][3][col])) +
        ((s_out[rg][4][col] + s_out[rg][5][col]) + (s_out[rg][6][col] + s_out[rg][7][col]));
    core[(size_t(8 + rg) * 32 + h) * 128 + vc0 + col] = ot;
  }

  if constexpr (WriteState) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      S_h[(rg * 16 + i) * 128 + col] = sreg[i];
    }
  }
}
#endif

// Generic T > 8 fallback (e.g. 9 <= T < 64) using identical 4-quarter warp-owned math
template <bool WriteState = true>
__global__ void __launch_bounds__(64, 8) k_gdn_state_generic_t(
    const float* q, const float* k, const float* v,
    const float* beta, const float* g,
    float* S, float* __restrict__ core, int T) {
  __shared__ __align__(16) float s_k[128];
  __shared__ __align__(16) float s_q[128];
  __shared__ __align__(16) float s_v[16];

  const int h      = static_cast<int>(blockIdx.x);
  const int kh     = h >> 1;
  const int vc0    = static_cast<int>(blockIdx.y) * 16;
  const int tid    = threadIdx.x;
  const int warp   = tid >> 5;
  const int lane   = tid & 31;
  const int kq     = lane >> 3;
  const int k_base = kq * 32;
  const int v_off  = warp * 8 + (lane & 7);

  float sreg[32];
  float* S_h = S + size_t(h) * 128 * 128 + vc0 + v_off;
  #pragma unroll
  for (int i = 0; i < 32; ++i) {
#if defined(YSKN_HIP_RDNA4)
    sreg[i] = S_h[(k_base + i) * 128];
#else
    sreg[i] = q4_ldcg_f32(S_h + (k_base + i) * 128);
#endif
  }

  for (int t = 0; t < T; ++t) {
    if (tid < 32) {
      reinterpret_cast<float4*>(s_k)[tid] =
          q4_ldca_f4(reinterpret_cast<const float4*>(k + (size_t(t) * 16 + kh) * 128) + tid);
      reinterpret_cast<float4*>(s_q)[tid] =
          q4_ldca_f4(reinterpret_cast<const float4*>(q + (size_t(t) * 16 + kh) * 128) + tid);
    } else if (tid < 36) {
      reinterpret_cast<float4*>(s_v)[tid - 32] =
          q4_ldca_f4(reinterpret_cast<const float4*>(v + (size_t(t) * 32 + h) * 128 + vc0) + (tid - 32));
    }
    __syncthreads();

    const float dec = expf(q4_ldca_f32(g + size_t(t) * 32 + h));
    const float bt  = q4_ldca_f32(beta + size_t(t) * 32 + h);
    const float* kt = s_k + k_base;
    const float* qt = s_q + k_base;

    float kv_lo = 0.0f, kv_hi = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      sreg[i] *= dec;
      kv_lo = fmaf(sreg[i], kt[i], kv_lo);
    }
    #pragma unroll
    for (int i = 16; i < 32; ++i) {
      sreg[i] *= dec;
      kv_hi = fmaf(sreg[i], kt[i], kv_hi);
    }
    float kv_p = kv_lo + kv_hi;
    kv_p += __shfl_xor_sync(0xffffffffu, kv_p, 8);
    kv_p += __shfl_xor_sync(0xffffffffu, kv_p, 16);
    const float delta = (s_v[v_off] - kv_p) * bt;

    float o_lo = 0.0f, o_hi = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      sreg[i] = fmaf(kt[i], delta, sreg[i]);
      o_lo = fmaf(sreg[i], qt[i], o_lo);
    }
    #pragma unroll
    for (int i = 16; i < 32; ++i) {
      sreg[i] = fmaf(kt[i], delta, sreg[i]);
      o_hi = fmaf(sreg[i], qt[i], o_hi);
    }
    float o_p = o_lo + o_hi;
    o_p += __shfl_xor_sync(0xffffffffu, o_p, 8);
    o_p += __shfl_xor_sync(0xffffffffu, o_p, 16);

    if (kq == 0) {
      core[(size_t(t) * 32 + h) * 128 + vc0 + v_off] = o_p;
    }
    if (t + 1 < T) __syncthreads();
  }

  if constexpr (WriteState) {
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
      S_h[(k_base + i) * 128] = sreg[i];
    }
  }
}

// Step 3b: 100%-Active 4-Warp Cooperative GDN Norm+Gate + BIT-EXACT LNORD H512 rot_in_a8 (PDL!)
//   - ALL 4 warps (128 threads) stay 100% active during FWHT512 (bits 0..1 in-reg, bits 2..6 in-warp, bits 7..8 SMEM),
//     absmax, exact __fdiv_rn, and coalesced 128B INT8 stores! (Fixes 75% idle threads!)
template <bool UsePDL>
__global__ void __launch_bounds__(128, 6) k_gdn_norm_gate_lnord_rot_pdl(
    const float* core, const float* qkvz, const float* __restrict__ raw_w,
    const int8_t* __restrict__ sg_in, int8_t* __restrict__ qx_out, float* __restrict__ alpha_out, float eps) {
  __shared__ __align__(16) float s_512[4][128];
  __shared__ unsigned s_mx[4];
  const int g    = static_cast<int>(blockIdx.x);   // 0..7 (each block = 4 heads = 512 dims)
  const int t    = static_cast<int>(blockIdx.y);
  const int tid  = threadIdx.x;                    // 0..127
  const int w    = tid >> 5;                       // 0..3
  const int lane = tid & 31;                       // 0..31
  const int h    = g * 4 + w;                      // 0..31

  const size_t base4  = (size_t(t) * 32 + h) * 32 + lane;
  const size_t z4_idx = size_t(t) * 3072 + 2048 + size_t(h) * 32 + lane;
  const float4 rw = __ldg(reinterpret_cast<const float4*>(raw_w) + lane);
  const float4 zv = UsePDL ? q4_ldcg_f4(reinterpret_cast<const float4*>(qkvz) + z4_idx)
                           : q4_ldca_f4(reinterpret_cast<const float4*>(qkvz) + z4_idx);
  const float4 sg = make_float4(
      rw.x / (1.0f + expf(-zv.x)),
      rw.y / (1.0f + expf(-zv.y)),
      rw.z / (1.0f + expf(-zv.z)),
      rw.w / (1.0f + expf(-zv.w)));
  const uint32_t sg4 = __ldg(reinterpret_cast<const uint32_t*>(sg_in + g * 512) + tid);
  const float sgi0 = static_cast<float>(static_cast<int8_t>(sg4 & 0xFFu));
  const float sgi1 = static_cast<float>(static_cast<int8_t>((sg4 >> 8) & 0xFFu));
  const float sgi2 = static_cast<float>(static_cast<int8_t>((sg4 >> 16) & 0xFFu));
  const float sgi3 = static_cast<float>(static_cast<int8_t>((sg4 >> 24) & 0xFFu));

  if constexpr (UsePDL) q4_pdl_wait();

  const float4 xv = q4_ldca_f4(reinterpret_cast<const float4*>(core) + base4);
  const float ss = q4_warp_sum(xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w);
  const float r  = rsqrtf(ss * (1.0f / 128.0f) + eps);

  // Multiply by gate + sg_in, then EXACT bit-order FWHT512 (bits 0,1 in-reg -> bits 2..6 in-warp -> bits 7,8 SMEM contiguous float4!)
  float v0 = __fmul_rn(xv.x * r * sg.x, sgi0);
  float v1 = __fmul_rn(xv.y * r * sg.y, sgi1);
  float v2 = __fmul_rn(xv.z * r * sg.z, sgi2);
  float v3 = __fmul_rn(xv.w * r * sg.w, sgi3);

  // Bit 0
  const float t0 = __fadd_rn(v0, v1), t1 = __fsub_rn(v0, v1);
  const float t2 = __fadd_rn(v2, v3), t3 = __fsub_rn(v2, v3);
  // Bit 1
  v0 = __fadd_rn(t0, t2); v2 = __fsub_rn(t0, t2);
  v1 = __fadd_rn(t1, t3); v3 = __fsub_rn(t1, t3);

  // Bits 2..6 (4x fewer shuffles than 1-warp version!)
  #pragma unroll
  for (int step = 1; step < 32; step <<= 1) {
    const float q0 = __shfl_xor_sync(0xffffffffu, v0, step);
    const float q1 = __shfl_xor_sync(0xffffffffu, v1, step);
    const float q2 = __shfl_xor_sync(0xffffffffu, v2, step);
    const float q3 = __shfl_xor_sync(0xffffffffu, v3, step);
    v0 = (lane & step) ? __fsub_rn(q0, v0) : __fadd_rn(v0, q0);
    v1 = (lane & step) ? __fsub_rn(q1, v1) : __fadd_rn(v1, q1);
    v2 = (lane & step) ? __fsub_rn(q2, v2) : __fadd_rn(v2, q2);
    v3 = (lane & step) ? __fsub_rn(q3, v3) : __fadd_rn(v3, q3);
  }
  reinterpret_cast<float4*>(s_512[w])[lane] = make_float4(v0, v1, v2, v3);
  __syncthreads();

  // Bits 7 & 8 via contiguous float4 LDS.128 -> coalesced uint32_t (4x int8) STG.32 store!
  const float4 f0 = reinterpret_cast<const float4*>(s_512[0])[lane];
  const float4 f1 = reinterpret_cast<const float4*>(s_512[1])[lane];
  const float4 f2 = reinterpret_cast<const float4*>(s_512[2])[lane];
  const float4 f3 = reinterpret_cast<const float4*>(s_512[3])[lane];
  auto fwht78 = [&](float a0, float a1, float a2, float a3) -> float {
    const float lo = (w & 1) ? __fsub_rn(a0, a1) : __fadd_rn(a0, a1);
    const float hi = (w & 1) ? __fsub_rn(a2, a3) : __fadd_rn(a2, a3);
    const float y  = (w & 2) ? __fsub_rn(lo, hi) : __fadd_rn(lo, hi);
    return __half2float(__float2half_rn(__fmul_rn(y, 0.044194173824159216f)));
  };
  const float c0 = fwht78(f0.x, f1.x, f2.x, f3.x);
  const float c1 = fwht78(f0.y, f1.y, f2.y, f3.y);
  const float c2 = fwht78(f0.z, f1.z, f2.z, f3.z);
  const float c3 = fwht78(f0.w, f1.w, f2.w, f3.w);

  unsigned mx = max(max(__float_as_uint(fabsf(c0)), __float_as_uint(fabsf(c1))),
                    max(__float_as_uint(fabsf(c2)), __float_as_uint(fabsf(c3))));
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  if (lane == 0) s_mx[w] = mx;
  __syncthreads();

  const unsigned tot_mx = max(max(s_mx[0], s_mx[1]), max(s_mx[2], s_mx[3]));
  const float al = __fdiv_rn(__uint_as_float(tot_mx), 127.0f);
  // Early PDL trigger so gdn.out loads s_lut + prefetches lno weights while qx_out drains!
  if constexpr (UsePDL) q4_pdl_trigger();
  if (tid == 0) alpha_out[size_t(t) * 8 + g] = al;

  auto q_b = [&](float x) -> uint32_t {
    const float ratio = (al > 0.0f) ? __fdiv_rn(x, al) : 0.0f;
    int qi = __float2int_rn(ratio);
    qi = (qi < -127) ? -127 : ((qi > 127) ? 127 : qi);
    return static_cast<uint32_t>(static_cast<int8_t>(qi)) & 0xFFu;
  };
  const uint32_t pk = q_b(c0) | (q_b(c1) << 8) | (q_b(c2) << 16) | (q_b(c3) << 24);
  reinterpret_cast<uint32_t*>(qx_out + size_t(t) * 4096 + g * 512)[tid] = pk;
}

// Step 3c: Fused GDN Norm+Gate + Per-32 Q8_32 Quant (ZERO SMEM, ZERO SYNC, 8-lane sub-warp max -> -30 launches!)
template <bool UsePDL>
__global__ void __launch_bounds__(32, 12) k_gdn_norm_gate_q8_pdl(
    const float* core, const float* qkvz, const float* __restrict__ raw_w,
    int32_t* __restrict__ qx_out, float* __restrict__ xsc_out, float eps) {
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  const int lane = threadIdx.x;  // 0..31 -> 4 contiguous floats = 1/8 of a Q8_32 block!
  const size_t base4  = (size_t(t) * 32 + h) * 32 + lane;
  const size_t z4_idx = size_t(t) * 3072 + 2048 + size_t(h) * 32 + lane;

  const float4 rw = __ldg(reinterpret_cast<const float4*>(raw_w) + lane);
  const float4 zv = UsePDL ? q4_ldcg_f4(reinterpret_cast<const float4*>(qkvz) + z4_idx)
                           : reinterpret_cast<const float4*>(qkvz)[z4_idx];
  const float4 sg = make_float4(
      rw.x / (1.0f + expf(-zv.x)),
      rw.y / (1.0f + expf(-zv.y)),
      rw.z / (1.0f + expf(-zv.z)),
      rw.w / (1.0f + expf(-zv.w)));

  if constexpr (UsePDL) q4_pdl_wait();

  const float4 xv = q4_ldca_f4(reinterpret_cast<const float4*>(core) + base4);
  const float ss = q4_warp_sum(xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w);
  const float r  = rsqrtf(ss * (1.0f / 128.0f) + eps);
  const float y0 = xv.x * r * sg.x;
  const float y1 = xv.y * r * sg.y;
  const float y2 = xv.z * r * sg.z;
  const float y3 = xv.w * r * sg.w;

  // 8-lane sub-warp max (lanes 0..7, 8..15, 16..23, 24..31 = 4 Q8_32 blocks of 32 floats!)
  float am = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
  const float sc  = am * (1.0f / 127.0f);
  const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  const uint32_t q0 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(y0 * inv)))) & 0xFFu;
  const uint32_t q1 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(y1 * inv)))) & 0xFFu;
  const uint32_t q2 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(y2 * inv)))) & 0xFFu;
  const uint32_t q3 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(y3 * inv)))) & 0xFFu;
  qx_out[base4] = static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
  if ((lane & 7) == 0) {
    xsc_out[(size_t(t) * 32 + h) * 4 + (lane >> 3)] = sc;
  }
  if constexpr (UsePDL) q4_pdl_trigger();
}

#if defined(YSKN_HIP_RDNA4)
#if defined(YSKN_HIP_RDNA4)
// 1-Launch 0-ULP M=1 Fused GDN (Conv1d + SiLU + L2(Q/K) + ab + Recurrent State + Norm+Gate+Q8):
//   - 32 CTAs x 512 thr (1 CTA/WGP = 16 waves/WGP, 1 CTA = 1 V-head h = 0..31, 8.7 KiB LDS)
//   - Eliminates 60 launches/step + zero d_gq/k/v/beta/g/core DRAM traffic
//   - Self-resetting mod-2 atomic qk_arrived[16] guarantees race-free Q/K conv_state writeback (HIP-graph safe)
//   - Exact binary-tree reduction & 32-lane norm+gate+Q8 order -> 0-ULP bit-identical to 3-kernel path
__global__ void __launch_bounds__(512, 1) k_gdn_m1_fused_q8_hip(
    const float* __restrict__ qkvz,
    const float* __restrict__ ab,
    const float* __restrict__ cw,
    float* __restrict__ conv_state,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ S,
    const float* __restrict__ raw_norm_w,
    int32_t* __restrict__ qx_out,
    float* __restrict__ xsc_out,
    uint32_t* __restrict__ qk_arrived,
    float eps) {
  __shared__ __align__(16) float  s_q[128];
  __shared__ __align__(16) float  s_k[128];
  __shared__ __align__(16) float  s_v[128];
  __shared__ __align__(16) float  s_kv[4][4][32];
  __shared__ __align__(16) float  s_out[4][4][32];
  __shared__ __align__(16) float4 s_qst[32][3];
  __shared__ __align__(16) float4 s_kst[32][3];
  __shared__ float    s_bt;
  __shared__ float    s_dec;
  __shared__ uint32_t s_write_qk;

  const int h    = static_cast<int>(blockIdx.x);   // 0..31 (V head)
  const int kh   = h >> 1;                         // 0..15 (QK head)
  const int tid  = static_cast<int>(threadIdx.x);  // 0..511
  const int warp = tid >> 5;                       // 0..15
  const int lane = tid & 31;                       // 0..31
  const int rg4  = warp >> 2;                      // 0..3 (4x32 K-rows)
  const int vg   = warp & 3;                       // 0..3 (4x32 V-cols)
  const int col  = lane;

  // 1. All 16 warps prefetch S[h] (128B coalesced) while Warps 0..3 run Conv1d+L2+ab
  float sreg[32];
  float* S_h = S + size_t(h) * 16384 + vg * 32;
  #pragma unroll
  for (int i = 0; i < 32; ++i) {
    sreg[i] = S_h[(rg4 * 32 + i) * 128 + col];
  }

  float4* sp4_qk = nullptr;
  if (warp == 0 || warp == 1) {
    const bool is_q = (warp == 0);
    const float qscale = is_q ? 0.08838834764831845f : 1.0f;
    const int c0 = (is_q ? 0 : 2048) + kh * 128 + lane * 4;
    const float4* cw4 = reinterpret_cast<const float4*>(cw) + c0;
    const float4 w0 = __ldg(cw4 + 0);
    const float4 w1 = __ldg(cw4 + 1);
    const float4 w2 = __ldg(cw4 + 2);
    const float4 w3 = __ldg(cw4 + 3);
    sp4_qk = reinterpret_cast<float4*>(conv_state + size_t(c0) * 3);
    const float4 st0 = q4_ldca_f4(sp4_qk + 0);
    const float4 st1 = q4_ldca_f4(sp4_qk + 1);
    const float4 st2 = q4_ldca_f4(sp4_qk + 2);
    const float4 xv  = q4_ldca_f4(reinterpret_cast<const float4*>(qkvz + c0));
    const float y0 = fmaf(w0.w, xv.x, fmaf(w0.z, st0.z, fmaf(w0.y, st0.y, w0.x * st0.x)));
    const float y1 = fmaf(w1.w, xv.y, fmaf(w1.z, st1.y, fmaf(w1.y, st1.x, w1.x * st0.w)));
    const float y2 = fmaf(w2.w, xv.z, fmaf(w2.z, st2.x, fmaf(w2.y, st1.w, w2.x * st1.z)));
    const float y3 = fmaf(w3.w, xv.w, fmaf(w3.z, st2.w, fmaf(w3.y, st2.z, w3.x * st2.y)));
    const float a0 = y0 / (1.0f + expf(-y0));
    const float a1 = y1 / (1.0f + expf(-y1));
    const float a2 = y2 / (1.0f + expf(-y2));
    const float a3 = y3 / (1.0f + expf(-y3));
    const float ss = q4_warp_sum(fmaf(a3, a3, fmaf(a2, a2, fmaf(a1, a1, a0 * a0))));
    const float inv = rsqrtf(ss + 1e-6f) * qscale;
    const float4 qkv = make_float4(a0 * inv, a1 * inv, a2 * inv, a3 * inv);
    const float4 ns0 = make_float4(st0.y, st0.z, xv.x, st1.x);
    const float4 ns1 = make_float4(st1.y, xv.y, st1.w, st2.x);
    const float4 ns2 = make_float4(xv.z, st2.z, st2.w, xv.w);
    if (is_q) {
      reinterpret_cast<float4*>(s_q)[lane] = qkv;
      s_qst[lane][0] = ns0; s_qst[lane][1] = ns1; s_qst[lane][2] = ns2;
    } else {
      reinterpret_cast<float4*>(s_k)[lane] = qkv;
      s_kst[lane][0] = ns0; s_kst[lane][1] = ns1; s_kst[lane][2] = ns2;
    }
  } else if (warp == 2) {
    const int c0 = 4096 + h * 128 + lane * 4;
    const float4* cw4 = reinterpret_cast<const float4*>(cw) + c0;
    const float4 w0 = __ldg(cw4 + 0);
    const float4 w1 = __ldg(cw4 + 1);
    const float4 w2 = __ldg(cw4 + 2);
    const float4 w3 = __ldg(cw4 + 3);
    float4* sp4 = reinterpret_cast<float4*>(conv_state + size_t(c0) * 3);
    const float4 st0 = q4_ldca_f4(sp4 + 0);
    const float4 st1 = q4_ldca_f4(sp4 + 1);
    const float4 st2 = q4_ldca_f4(sp4 + 2);
    const float4 xv  = q4_ldca_f4(reinterpret_cast<const float4*>(qkvz + c0));
    const float y0 = fmaf(w0.w, xv.x, fmaf(w0.z, st0.z, fmaf(w0.y, st0.y, w0.x * st0.x)));
    const float y1 = fmaf(w1.w, xv.y, fmaf(w1.z, st1.y, fmaf(w1.y, st1.x, w1.x * st0.w)));
    const float y2 = fmaf(w2.w, xv.z, fmaf(w2.z, st2.x, fmaf(w2.y, st1.w, w2.x * st1.z)));
    const float y3 = fmaf(w3.w, xv.w, fmaf(w3.z, st2.w, fmaf(w3.y, st2.z, w3.x * st2.y)));
    reinterpret_cast<float4*>(s_v)[lane] = make_float4(
        y0 / (1.0f + expf(-y0)), y1 / (1.0f + expf(-y1)),
        y2 / (1.0f + expf(-y2)), y3 / (1.0f + expf(-y3)));
    // V conv_state is 100% private to head h -> write immediately
    sp4[0] = make_float4(st0.y, st0.z, xv.x, st1.x);
    sp4[1] = make_float4(st1.y, xv.y, st1.w, st2.x);
    sp4[2] = make_float4(xv.z, st2.z, st2.w, xv.w);
  } else if (warp == 3 && lane == 0) {
    const float a_exp = -expf(__ldg(A_log + h));
    const float dtb   = __ldg(dt_bias + h);
    const float a     = q4_ldca_f32(ab + h);
    const float b     = q4_ldca_f32(ab + 32 + h);
    s_bt = 1.0f / (1.0f + expf(-b));
    const float x  = a + dtb;
    const float sp = (x > 20.0f) ? x : log1pf(expf(x));
    s_dec = expf(a_exp * sp);
  }
  __syncthreads();

  if (tid == 0) {
    s_write_qk = __hip_atomic_fetch_add(&qk_arrived[kh], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) & 1u;
  }

  const float dec = s_dec;
  const float bt  = s_bt;
  const float4* sk4 = reinterpret_cast<const float4*>(s_k + rg4 * 32);
  const float4* sq4 = reinterpret_cast<const float4*>(s_q + rg4 * 32);

  const float4 k0 = sk4[0], k1 = sk4[1], k2 = sk4[2], k3 = sk4[3];
  const float4 k4 = sk4[4], k5 = sk4[5], k6 = sk4[6], k7 = sk4[7];

  float kv_a = 0.0f;
  sreg[0]  *= dec; kv_a = fmaf(sreg[0],  k0.x, kv_a);
  sreg[1]  *= dec; kv_a = fmaf(sreg[1],  k0.y, kv_a);
  sreg[2]  *= dec; kv_a = fmaf(sreg[2],  k0.z, kv_a);
  sreg[3]  *= dec; kv_a = fmaf(sreg[3],  k0.w, kv_a);
  sreg[4]  *= dec; kv_a = fmaf(sreg[4],  k1.x, kv_a);
  sreg[5]  *= dec; kv_a = fmaf(sreg[5],  k1.y, kv_a);
  sreg[6]  *= dec; kv_a = fmaf(sreg[6],  k1.z, kv_a);
  sreg[7]  *= dec; kv_a = fmaf(sreg[7],  k1.w, kv_a);
  sreg[8]  *= dec; kv_a = fmaf(sreg[8],  k2.x, kv_a);
  sreg[9]  *= dec; kv_a = fmaf(sreg[9],  k2.y, kv_a);
  sreg[10] *= dec; kv_a = fmaf(sreg[10], k2.z, kv_a);
  sreg[11] *= dec; kv_a = fmaf(sreg[11], k2.w, kv_a);
  sreg[12] *= dec; kv_a = fmaf(sreg[12], k3.x, kv_a);
  sreg[13] *= dec; kv_a = fmaf(sreg[13], k3.y, kv_a);
  sreg[14] *= dec; kv_a = fmaf(sreg[14], k3.z, kv_a);
  sreg[15] *= dec; kv_a = fmaf(sreg[15], k3.w, kv_a);

  float kv_b = 0.0f;
  sreg[16] *= dec; kv_b = fmaf(sreg[16], k4.x, kv_b);
  sreg[17] *= dec; kv_b = fmaf(sreg[17], k4.y, kv_b);
  sreg[18] *= dec; kv_b = fmaf(sreg[18], k4.z, kv_b);
  sreg[19] *= dec; kv_b = fmaf(sreg[19], k4.w, kv_b);
  sreg[20] *= dec; kv_b = fmaf(sreg[20], k5.x, kv_b);
  sreg[21] *= dec; kv_b = fmaf(sreg[21], k5.y, kv_b);
  sreg[22] *= dec; kv_b = fmaf(sreg[22], k5.z, kv_b);
  sreg[23] *= dec; kv_b = fmaf(sreg[23], k5.w, kv_b);
  sreg[24] *= dec; kv_b = fmaf(sreg[24], k6.x, kv_b);
  sreg[25] *= dec; kv_b = fmaf(sreg[25], k6.y, kv_b);
  sreg[26] *= dec; kv_b = fmaf(sreg[26], k6.z, kv_b);
  sreg[27] *= dec; kv_b = fmaf(sreg[27], k6.w, kv_b);
  sreg[28] *= dec; kv_b = fmaf(sreg[28], k7.x, kv_b);
  sreg[29] *= dec; kv_b = fmaf(sreg[29], k7.y, kv_b);
  sreg[30] *= dec; kv_b = fmaf(sreg[30], k7.z, kv_b);
  sreg[31] *= dec; kv_b = fmaf(sreg[31], k7.w, kv_b);

  s_kv[vg][rg4][col] = kv_a + kv_b;
  __syncthreads();

  const float kv_mem =
      (s_kv[vg][0][col] + s_kv[vg][1][col]) +
      (s_kv[vg][2][col] + s_kv[vg][3][col]);
  const float delta = (s_v[vg * 32 + col] - kv_mem) * bt;

  const float4 q0 = sq4[0], q1 = sq4[1], q2 = sq4[2], q3 = sq4[3];
  const float4 q4 = sq4[4], q5 = sq4[5], q6 = sq4[6], q7 = sq4[7];

  float o_a = 0.0f;
  sreg[0]  = fmaf(k0.x, delta, sreg[0]);  o_a = fmaf(sreg[0],  q0.x, o_a);
  sreg[1]  = fmaf(k0.y, delta, sreg[1]);  o_a = fmaf(sreg[1],  q0.y, o_a);
  sreg[2]  = fmaf(k0.z, delta, sreg[2]);  o_a = fmaf(sreg[2],  q0.z, o_a);
  sreg[3]  = fmaf(k0.w, delta, sreg[3]);  o_a = fmaf(sreg[3],  q0.w, o_a);
  sreg[4]  = fmaf(k1.x, delta, sreg[4]);  o_a = fmaf(sreg[4],  q1.x, o_a);
  sreg[5]  = fmaf(k1.y, delta, sreg[5]);  o_a = fmaf(sreg[5],  q1.y, o_a);
  sreg[6]  = fmaf(k1.z, delta, sreg[6]);  o_a = fmaf(sreg[6],  q1.z, o_a);
  sreg[7]  = fmaf(k1.w, delta, sreg[7]);  o_a = fmaf(sreg[7],  q1.w, o_a);
  sreg[8]  = fmaf(k2.x, delta, sreg[8]);  o_a = fmaf(sreg[8],  q2.x, o_a);
  sreg[9]  = fmaf(k2.y, delta, sreg[9]);  o_a = fmaf(sreg[9],  q2.y, o_a);
  sreg[10] = fmaf(k2.z, delta, sreg[10]); o_a = fmaf(sreg[10], q2.z, o_a);
  sreg[11] = fmaf(k2.w, delta, sreg[11]); o_a = fmaf(sreg[11], q2.w, o_a);
  sreg[12] = fmaf(k3.x, delta, sreg[12]); o_a = fmaf(sreg[12], q3.x, o_a);
  sreg[13] = fmaf(k3.y, delta, sreg[13]); o_a = fmaf(sreg[13], q3.y, o_a);
  sreg[14] = fmaf(k3.z, delta, sreg[14]); o_a = fmaf(sreg[14], q3.z, o_a);
  sreg[15] = fmaf(k3.w, delta, sreg[15]); o_a = fmaf(sreg[15], q3.w, o_a);

  float o_b = 0.0f;
  sreg[16] = fmaf(k4.x, delta, sreg[16]); o_b = fmaf(sreg[16], q4.x, o_b);
  sreg[17] = fmaf(k4.y, delta, sreg[17]); o_b = fmaf(sreg[17], q4.y, o_b);
  sreg[18] = fmaf(k4.z, delta, sreg[18]); o_b = fmaf(sreg[18], q4.z, o_b);
  sreg[19] = fmaf(k4.w, delta, sreg[19]); o_b = fmaf(sreg[19], q4.w, o_b);
  sreg[20] = fmaf(k5.x, delta, sreg[20]); o_b = fmaf(sreg[20], q5.x, o_b);
  sreg[21] = fmaf(k5.y, delta, sreg[21]); o_b = fmaf(sreg[21], q5.y, o_b);
  sreg[22] = fmaf(k5.z, delta, sreg[22]); o_b = fmaf(sreg[22], q5.z, o_b);
  sreg[23] = fmaf(k5.w, delta, sreg[23]); o_b = fmaf(sreg[23], q5.w, o_b);
  sreg[24] = fmaf(k6.x, delta, sreg[24]); o_b = fmaf(sreg[24], q6.x, o_b);
  sreg[25] = fmaf(k6.y, delta, sreg[25]); o_b = fmaf(sreg[25], q6.y, o_b);
  sreg[26] = fmaf(k6.z, delta, sreg[26]); o_b = fmaf(sreg[26], q6.z, o_b);
  sreg[27] = fmaf(k6.w, delta, sreg[27]); o_b = fmaf(sreg[27], q6.w, o_b);
  sreg[28] = fmaf(k7.x, delta, sreg[28]); o_b = fmaf(sreg[28], q7.x, o_b);
  sreg[29] = fmaf(k7.y, delta, sreg[29]); o_b = fmaf(sreg[29], q7.y, o_b);
  sreg[30] = fmaf(k7.z, delta, sreg[30]); o_b = fmaf(sreg[30], q7.z, o_b);
  sreg[31] = fmaf(k7.w, delta, sreg[31]); o_b = fmaf(sreg[31], q7.w, o_b);

  s_out[vg][rg4][col] = o_a + o_b;
  __syncthreads();

  if (warp == 0) {
    const int vg_q = lane >> 3;
    const int c_q  = (lane & 7) * 4;
    const float4 r0 = *reinterpret_cast<const float4*>(&s_out[vg_q][0][c_q]);
    const float4 r1 = *reinterpret_cast<const float4*>(&s_out[vg_q][1][c_q]);
    const float4 r2 = *reinterpret_cast<const float4*>(&s_out[vg_q][2][c_q]);
    const float4 r3 = *reinterpret_cast<const float4*>(&s_out[vg_q][3][c_q]);
    const float4 xv = make_float4(
        (r0.x + r1.x) + (r2.x + r3.x),
        (r0.y + r1.y) + (r2.y + r3.y),
        (r0.z + r1.z) + (r2.z + r3.z),
        (r0.w + r1.w) + (r2.w + r3.w));
    const float4 rw = __ldg(reinterpret_cast<const float4*>(raw_norm_w) + lane);
    const float4 zv = reinterpret_cast<const float4*>(qkvz)[2048 + size_t(h) * 32 + lane];
    const float4 sg = make_float4(
        rw.x / (1.0f + expf(-zv.x)),
        rw.y / (1.0f + expf(-zv.y)),
        rw.z / (1.0f + expf(-zv.z)),
        rw.w / (1.0f + expf(-zv.w)));
    const float ss = q4_warp_sum(xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w);
    const float r  = rsqrtf(ss * (1.0f / 128.0f) + eps);
    const float y0 = xv.x * r * sg.x;
    const float y1 = xv.y * r * sg.y;
    const float y2 = xv.z * r * sg.z;
    const float y3 = xv.w * r * sg.w;
    float am = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    const float sc  = am * (1.0f / 127.0f);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const uint32_t q0 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(y0 * inv)))) & 0xFFu;
    const uint32_t q1 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(y1 * inv)))) & 0xFFu;
    const uint32_t q2 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(y2 * inv)))) & 0xFFu;
    const uint32_t q3 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(y3 * inv)))) & 0xFFu;
    qx_out[size_t(h) * 32 + lane] = static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    if ((lane & 7) == 0) {
      xsc_out[size_t(h) * 4 + (lane >> 3)] = sc;
    }
    if (s_write_qk) {
      sp4_qk[0] = s_qst[lane][0];
      sp4_qk[1] = s_qst[lane][1];
      sp4_qk[2] = s_qst[lane][2];
    }
  } else if (warp == 1 && s_write_qk) {
    sp4_qk[0] = s_kst[lane][0];
    sp4_qk[1] = s_kst[lane][1];
    sp4_qk[2] = s_kst[lane][2];
  }

  #pragma unroll
  for (int i = 0; i < 32; ++i) {
    S_h[(rg4 * 32 + i) * 128 + col] = sreg[i];
  }
}
#endif

// Step 3d: Fused GDN Norm+Gate + Direct Pre-Permuted OCP FP8 E4M3FN Quant (256 thr/tok -> 0 Q8 roundtrip, -240 launches)
__global__ void __launch_bounds__(256, 4) k_gdn_norm_gate_fp8_hip(
    const float* __restrict__ core, const float* __restrict__ qkvz, const float* __restrict__ raw_w,
    uint8_t* __restrict__ x_fp8_out, float* __restrict__ x_fp8_sc_out, float eps) {
  __shared__ float s_am[8];
  const int t    = static_cast<int>(blockIdx.x);
  const int tid  = threadIdx.x;  // 0..255 (8 warps x 4 heads/warp = 32 heads = 4096 dims)
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float4 rw = __ldg(reinterpret_cast<const float4*>(raw_w) + lane);
  float4 y[4];
  float lm = 0.0f;
  #pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int h = warp + p * 8;
    const size_t base4  = (size_t(t) * 32 + h) * 32 + lane;
    const size_t z4_idx = size_t(t) * 3072 + 2048 + size_t(h) * 32 + lane;
    const float4 zv = reinterpret_cast<const float4*>(qkvz)[z4_idx];
    const float4 xv = q4_ldca_f4(reinterpret_cast<const float4*>(core) + base4);
    const float ss  = q4_warp_sum(xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w);
    const float r   = rsqrtf(ss * (1.0f / 128.0f) + eps);
    y[p] = make_float4(
        xv.x * r * (rw.x / (1.0f + expf(-zv.x))),
        xv.y * r * (rw.y / (1.0f + expf(-zv.y))),
        xv.z * r * (rw.z / (1.0f + expf(-zv.z))),
        xv.w * r * (rw.w / (1.0f + expf(-zv.w))));
    lm = fmaxf(lm, fmaxf(fmaxf(fabsf(y[p].x), fabsf(y[p].y)), fmaxf(fabsf(y[p].z), fabsf(y[p].w))));
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, o));
  if (lane == 0) s_am[warp] = lm;
  __syncthreads();

  float am = s_am[0];
  #pragma unroll
  for (int w = 1; w < 8; ++w) am = fmaxf(am, s_am[w]);
  const float sc  = am * (1.0f / 432.0f);
  const float inv = (sc > 1e-30f) ? (1.0f / sc) : 0.0f;
  if (tid == 0) x_fp8_sc_out[t] = (sc > 1e-30f) ? sc : 0.0f;

  uint32_t* dst = reinterpret_cast<uint32_t*>(x_fp8_out) + size_t(t) * 1024;
  #pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int h     = warp + p * 8;
    const int u     = h * 32 + lane;
    const int dst_u = (u & ~6) | ((u & 2) << 1) | ((u & 4) >> 1);
    dst[dst_u] = yskn_hip::cvt_pk4_fp8_f32(y[p].x * inv, y[p].y * inv, y[p].z * inv, y[p].w * inv);
  }
}
#endif

// Step 3: 0-SMEM 0-SYNC 1-Warp-Per-Head float4 Qwen4MoeTextRMSNormGated(core, z, raw_w, sigmoid)!
// Grid: (32 heads, T), Block: 32 threads (1 warp/head, 4 floats/lane = 128 dims!)
template <bool UsePDL>
__global__ void __launch_bounds__(32, 12) k_gdn_norm_sigmoid_gate_pdl(
    const float* core, const float* qkvz, const float* __restrict__ raw_w,
    float* __restrict__ out, __half* __restrict__ out_h, float eps) {
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  const int lane = threadIdx.x;  // 0..31 -> dims [lane*4 .. lane*4+3]
  const size_t base4 = (size_t(t) * 32 + h) * 32 + lane;
  const size_t z4_idx = size_t(t) * 3072 + 2048 + size_t(h) * 32 + lane;

  // Prefetch raw_w (static) and z (L2-coherent ldcg from qkvz written 2 kernels ago!) BEFORE PDL wait!
  const float4 rw = __ldg(reinterpret_cast<const float4*>(raw_w) + lane);
  const float4 zv = UsePDL ? q4_ldcg_f4(reinterpret_cast<const float4*>(qkvz) + z4_idx)
                           : reinterpret_cast<const float4*>(qkvz)[z4_idx];
  const float4 sg = make_float4(
      rw.x / (1.0f + expf(-zv.x)),
      rw.y / (1.0f + expf(-zv.y)),
      rw.z / (1.0f + expf(-zv.z)),
      rw.w / (1.0f + expf(-zv.w)));

  if constexpr (UsePDL) q4_pdl_wait();

  const float4 xv = q4_ldca_f4(reinterpret_cast<const float4*>(core) + base4);
  float ss = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
  ss = q4_warp_sum(ss);
  const float r = rsqrtf(ss * (1.0f / 128.0f) + eps);
  const float4 yv = make_float4(xv.x * r * sg.x, xv.y * r * sg.y, xv.z * r * sg.z, xv.w * r * sg.w);
  reinterpret_cast<float4*>(out)[base4] = yv;
  if (out_h) {
    const __half2 h0 = __float22half2_rn(make_float2(yv.x, yv.y));
    const __half2 h1 = __float22half2_rn(make_float2(yv.z, yv.w));
    uint2 pk;
    memcpy(&pk.x, &h0, 4);
    memcpy(&pk.y, &h1, 4);
    reinterpret_cast<uint2*>(out_h)[base4] = pk;
  }
  if constexpr (UsePDL) q4_pdl_trigger();
}

}  // namespace

namespace {

inline bool gdn_wy_env_disabled() {
  const char* gc = std::getenv("YSKN_Q4_GDN_CHUNK64");
  return (gc && gc[0] && std::atoi(gc) == 0);
}

// Lazily allocated 4-chunk (20 MiB) WY scratch used when V100 / AMD HIP prefill (T >= 64)
// enters `launch_q4_gdn_state(..., write_state=true)` directly without an explicit handle.
// Intentionally omits static-destructor cudaFree to avoid driver-shutdown ordering issues.
const Q4GdnChunkWorkspace* gdn_try_get_fallback_wy_ws(cudaStream_t s) {
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
    return nullptr;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;

  struct DevSlot {
    int dev = -1;
    bool failed = false;
    Q4GdnChunkWorkspace ws;
  };
  static std::mutex mu;
  static std::vector<DevSlot> slots;

  std::lock_guard<std::mutex> lk(mu);
  for (auto& sl : slots) {
    if (sl.dev == dev) {
      return (!sl.failed && sl.ws.max_chunks > 0) ? &sl.ws : nullptr;
    }
  }
  slots.emplace_back();
  auto& sl = slots.back();
  sl.dev = dev;
  if (sl.ws.allocate(4) != cudaSuccess) {
    (void)cudaGetLastError();
    sl.failed = true;
    return nullptr;
  }
  return &sl.ws;
}

}  // namespace

void launch_q4_gdn_conv_l2_ab(
    const float* qkvz, const float* ab, const float* conv_w, float* conv_state,
    const float* A_log, const float* dt_bias,
    float* q_out, float* k_out, float* v_out, float* beta_out, float* g_out,
    int T, cudaStream_t s, bool write_state, float* qkvz8_save_opt) {
  if (T >= Q4_GDN_C && write_state && !qkvz8_save_opt && !gdn_wy_env_disabled() &&
      !q4_runtime_has_sm80(q4_gdn_detail::k_q4_gdn_wy_stage1)) {
    launch_q4_gdn_conv_prep_fast(qkvz, ab, conv_w, conv_state, A_log, dt_bias,
                                 q_out, k_out, v_out, /*z_out=*/nullptr, beta_out, g_out, T, s);
    return;
  }
  const bool use_pdl = (T <= 8 && q4_pdl_enabled(2));
  if (!write_state) {
    if (use_pdl) {
      q4_launch_pdl<2>(dim3(65), dim3(32), 0, s, k_gdn_conv_l2_ab_pdl<true, false>,
                       qkvz, ab, conv_w, conv_state, A_log, dt_bias,
                       q_out, k_out, v_out, beta_out, g_out, qkvz8_save_opt, T);
    } else {
      k_gdn_conv_l2_ab_pdl<false, false><<<65, 32, 0, s>>>(
          qkvz, ab, conv_w, conv_state, A_log, dt_bias,
          q_out, k_out, v_out, beta_out, g_out, qkvz8_save_opt, T);
    }
    return;
  }
  if (use_pdl) {
    q4_launch_pdl<2>(dim3(65), dim3(32), 0, s, k_gdn_conv_l2_ab_pdl<true, true>,
                     qkvz, ab, conv_w, conv_state, A_log, dt_bias,
                     q_out, k_out, v_out, beta_out, g_out, qkvz8_save_opt, T);
  } else {
    k_gdn_conv_l2_ab_pdl<false, true><<<65, 32, 0, s>>>(
        qkvz, ab, conv_w, conv_state, A_log, dt_bias,
        q_out, k_out, v_out, beta_out, g_out, qkvz8_save_opt, T);
  }
}

void launch_q4_gdn_state(
    const float* q, const float* k, const float* v, const float* beta, const float* g,
    float* S_state, float* core_out, int T, cudaStream_t s, bool write_state) {
  const bool use_pdl = (T <= 8 && q4_pdl_enabled(2));
  if (!write_state) {
    if (T == 1) {
      if (use_pdl) q4_launch_pdl<2>(dim3(32, 4), dim3(256), 0, s, k_gdn_state_m1_128b_pdl<true, false>, q, k, v, beta, g, S_state, core_out);
      else k_gdn_state_m1_128b_pdl<false, false><<<dim3(32, 4), 256, 0, s>>>(q, k, v, beta, g, S_state, core_out);
    } else if (T <= 8) {
      if (use_pdl) q4_launch_pdl<2>(dim3(32, 4), dim3(256), 0, s, k_gdn_state_m8_128b_pdl<8, true, false>, q, k, v, beta, g, S_state, core_out, T);
      else k_gdn_state_m8_128b_pdl<8, false, false><<<dim3(32, 4), 256, 0, s>>>(q, k, v, beta, g, S_state, core_out, T);
#if defined(YSKN_HIP_RDNA4)
    } else if (T <= 16) {
      k_gdn_state_m16_128b_hip<false><<<dim3(32, 4), 256, 0, s>>>(q, k, v, beta, g, S_state, core_out, T);
#endif
    } else {
      k_gdn_state_generic_t<false><<<dim3(32, 8), 64, 0, s>>>(q, k, v, beta, g, S_state, core_out, T);
    }
    return;
  }
  if (T == 1) {
    if (use_pdl) q4_launch_pdl<2>(dim3(32, 4), dim3(256), 0, s, k_gdn_state_m1_128b_pdl<true, true>, q, k, v, beta, g, S_state, core_out);
    else k_gdn_state_m1_128b_pdl<false, true><<<dim3(32, 4), 256, 0, s>>>(q, k, v, beta, g, S_state, core_out);
  } else if (T <= 8) {
    if (use_pdl) q4_launch_pdl<2>(dim3(32, 4), dim3(256), 0, s, k_gdn_state_m8_128b_pdl<8, true, true>, q, k, v, beta, g, S_state, core_out, T);
    else k_gdn_state_m8_128b_pdl<8, false, true><<<dim3(32, 4), 256, 0, s>>>(q, k, v, beta, g, S_state, core_out, T);
  } else {
    if (T >= Q4_GDN_C && !gdn_wy_env_disabled() &&
        !q4_runtime_has_sm80(q4_gdn_detail::k_q4_gdn_wy_stage1)) {
      if (const Q4GdnChunkWorkspace* ws = gdn_try_get_fallback_wy_ws(s)) {
        launch_q4_gdn_state_chunk64(q, k, v, beta, g, S_state, core_out, T, *ws, s,
                                    /*force_min_chunk_T=*/Q4_GDN_C, /*max_l2_chunks=*/4);
        return;
      }
    }
    k_gdn_state_generic_t<true><<<dim3(32, 8), 64, 0, s>>>(q, k, v, beta, g, S_state, core_out, T);
  }
}

void launch_q4_gdn_norm_gate(
    const float* core, const float* qkvz_12288, const float* raw_norm_w,
    float* out4096, __half* out4096_h, int T, float eps, cudaStream_t s) {
  if (T <= 8 && q4_pdl_enabled(2)) {
    q4_launch_pdl<2>(dim3(32, T), dim3(32), 0, s, k_gdn_norm_sigmoid_gate_pdl<true>,
                     core, qkvz_12288, raw_norm_w, out4096, out4096_h, eps);
  } else {
    k_gdn_norm_sigmoid_gate_pdl<false><<<dim3(32, T), 32, 0, s>>>(core, qkvz_12288, raw_norm_w, out4096, out4096_h, eps);
  }
}

void launch_q4_gdn_norm_gate_lnord_rot(
    const float* core, const float* qkvz_12288, const float* raw_norm_w,
    const int8_t* sg_in_4096, int8_t* qx_out, float* alpha_out, int T, float eps, cudaStream_t s) {
  if (T <= 8 && q4_pdl_enabled(2)) {
    q4_launch_pdl<2>(dim3(8, T), dim3(128), 0, s, k_gdn_norm_gate_lnord_rot_pdl<true>,
                     core, qkvz_12288, raw_norm_w, sg_in_4096, qx_out, alpha_out, eps);
  } else {
    k_gdn_norm_gate_lnord_rot_pdl<false><<<dim3(8, T), 128, 0, s>>>(
        core, qkvz_12288, raw_norm_w, sg_in_4096, qx_out, alpha_out, eps);
  }
}

void launch_q4_gdn_norm_gate_q8(
    const float* core, const float* qkvz_12288, const float* raw_norm_w,
    int32_t* qx_out, float* xsc_out, int T, float eps, cudaStream_t s) {
  if (T <= 8 && q4_pdl_enabled(2)) {
    q4_launch_pdl<2>(dim3(32, T), dim3(32), 0, s, k_gdn_norm_gate_q8_pdl<true>,
                     core, qkvz_12288, raw_norm_w, qx_out, xsc_out, eps);
  } else {
    k_gdn_norm_gate_q8_pdl<false><<<dim3(32, T), 32, 0, s>>>(
        core, qkvz_12288, raw_norm_w, qx_out, xsc_out, eps);
  }
}

#if defined(YSKN_HIP_RDNA4)
void launch_q4_gdn_norm_gate_fp8_hip(
    const float* core, const float* qkvz_12288, const float* raw_norm_w,
    uint8_t* x_fp8_out, float* x_fp8_sc_out, int T, float eps, cudaStream_t s) {
  k_gdn_norm_gate_fp8_hip<<<T, 256, 0, s>>>(core, qkvz_12288, raw_norm_w, x_fp8_out, x_fp8_sc_out, eps);
}

void launch_q4_gdn_m1_fused_q8_hip(
    const float* qkvz, const float* ab, const float* conv_w, float* conv_state,
    const float* A_log, const float* dt_bias, float* S_state,
    const float* raw_norm_w, int32_t* qx_out, float* xsc_out,
    uint32_t* qk_arrived, float eps, cudaStream_t s) {
  k_gdn_m1_fused_q8_hip<<<32, 512, 0, s>>>(
      qkvz, ab, conv_w, conv_state, A_log, dt_bias, S_state,
      raw_norm_w, qx_out, xsc_out, qk_arrived, eps);
}
#endif

struct Q4GdnChunkHandle {
  Q4GdnChunkWorkspace ws;
};

Q4GdnChunkHandle* q4_gdn_chunk_create(int max_chunks) {
  auto* h = new Q4GdnChunkHandle();
  if (h->ws.allocate(max_chunks) != cudaSuccess) {
    delete h;
    throw std::runtime_error("q4_gdn_chunk_create: cudaMalloc failed");
  }
  return h;
}

void q4_gdn_chunk_destroy(Q4GdnChunkHandle* h) {
  if (!h) return;
  h->ws.free_all();
  delete h;
}

void launch_q4_gdn_prefill_chunk64(
    const float* qkvz, const float* ab, const float* conv_w, float* conv_state,
    const float* A_log, const float* dt_bias,
    float* q_buf, float* k_buf, float* v_buf, float* z_buf, float* beta_buf, float* g_buf,
    float* S_state, float* core_out, int T, Q4GdnChunkHandle* wy_handle, cudaStream_t s) {
#if defined(YSKN_HIP_RDNA4)
  if (T > 1024) {
    // Tile Conv+L2+AB and WY Chunk-64 in 1024-token (16x64) MALL-resident passes so q/k/v (32 MiB) stay L2/MALL-hot
    for (int t0 = 0; t0 < T; t0 += 1024) {
      const int subT = (T - t0 < 1024) ? (T - t0) : 1024;
      launch_q4_gdn_conv_prep_fast(
          qkvz + static_cast<size_t>(t0) * 12288, ab + static_cast<size_t>(t0) * 64,
          conv_w, conv_state, A_log, dt_bias,
          q_buf, k_buf, v_buf, nullptr, beta_buf, g_buf, subT, s);
      launch_q4_gdn_state_chunk64(
          q_buf, k_buf, v_buf, beta_buf, g_buf, S_state,
          core_out + static_cast<size_t>(t0) * 4096,
          subT, wy_handle->ws, s, /*force_min_chunk_T=*/64, /*max_l2_chunks=*/16);
    }
    return;
  }
#endif
  // Z is not copied: the gated norm reads it straight from qkvz (z_buf stays unused, as on HIP).
  (void)z_buf;
  launch_q4_gdn_conv_prep_fast(qkvz, ab, conv_w, conv_state, A_log, dt_bias,
                               q_buf, k_buf, v_buf, /*z_out=*/nullptr, beta_buf, g_buf, T, s);
  launch_q4_gdn_state_chunk64(q_buf, k_buf, v_buf, beta_buf, g_buf, S_state, core_out,
                              T, wy_handle->ws, s, /*force_min_chunk_T=*/64,
#if defined(YSKN_HIP_RDNA4)
                              /*max_l2_chunks=*/16
#else
                              /*max_l2_chunks=*/8
#endif
                              );
}

namespace {
// (L2-writeback loads/stores keep 60 MiB S_pool hot in RTX 5090's 96 MB L2 cache.)

// 1-Kernel All-30-Layer Device-Parameterized GDN S Commit (128B-Coalesced, BIT-EXACT w/ M=1 & M=8 Verify!):
//   - dim3(32, 4, n_gdn) x 256 thr = 3,840 CTAs (full 128B-coalesced L2-hot reads & stores, NO stcs!)
//   - Exact binary tree ((0+1)+(2+3))+((4+5)+(6+7)) matches both k_gdn_state_m1_128b_pdl & k_gdn_state_warp_owned_pdl!
template <int MAX_COMMIT = 8>
__global__ void __launch_bounds__(256, 3) k_gdn_commit_all30(
    const float* k8_pool, const float* v8_pool,
    const float* b8_pool, const float* g8_pool,
    float* S_pool, const int32_t* d_n_commit) {
#if defined(YSKN_HIP_RDNA4)
  constexpr int VER_MAX = 16;
#else
  constexpr int VER_MAX = 8;
#endif
  __shared__ __align__(16) float s_k[MAX_COMMIT][128];
  __shared__ __align__(16) float s_v[MAX_COMMIT][32];
  __shared__ float s_dec[MAX_COMMIT];
  __shared__ float s_bt[MAX_COMMIT];
  __shared__ float s_kv[2][8][32];

  const int n_commit = min(MAX_COMMIT, q4_ldca_i32(d_n_commit));
  if (n_commit <= 0) return;

  const int h     = static_cast<int>(blockIdx.x);       // 0..31 (V head)
  const int kh    = h >> 1;                             // 0..15 (QK head)
  const int vc0   = static_cast<int>(blockIdx.y) * 32;  // 0, 32, 64, 96
  const int g_idx = static_cast<int>(blockIdx.z);       // 0..n_gdn-1
  const int tid   = threadIdx.x;                        // 0..255
  const int rg    = tid >> 5;                           // 0..7
  const int col   = tid & 31;                           // 0..31 (128B cache line!)

  float* S_h = S_pool + size_t(g_idx) * 32ull * 128 * 128 + size_t(h) * 128 * 128 + vc0;
  const float* k_g = k8_pool + size_t(g_idx) * size_t(VER_MAX) * 2048;
  const float* v_g = v8_pool + size_t(g_idx) * size_t(VER_MAX) * 4096;
  const float* b_g = b8_pool + size_t(g_idx) * size_t(VER_MAX) * 32;
  const float* g_g = g8_pool + size_t(g_idx) * size_t(VER_MAX) * 32;

  float sreg[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
#if defined(YSKN_HIP_RDNA4)
    sreg[i] = S_h[(rg * 16 + i) * 128 + col];
#else
    sreg[i] = q4_ldcg_f32(S_h + (rg * 16 + i) * 128 + col);
#endif
  }

  for (int i = tid; i < n_commit * 32; i += 256) {
    const int t  = i >> 5;
    const int d4 = i & 31;
    reinterpret_cast<float4*>(s_k[t])[d4] =
        q4_ldca_f4(reinterpret_cast<const float4*>(k_g + (size_t(t) * 16 + kh) * 128) + d4);
  }
  for (int i = tid; i < n_commit * 8; i += 256) {
    const int t  = i >> 3;
    const int c4 = i & 7;
    reinterpret_cast<float4*>(s_v[t])[c4] =
        q4_ldca_f4(reinterpret_cast<const float4*>(v_g + (size_t(t) * 32 + h) * 128 + vc0) + c4);
  }
  if (tid < n_commit) {
    s_dec[tid] = expf(q4_ldca_f32(g_g + size_t(tid) * 32 + h));
    s_bt[tid]  = q4_ldca_f32(b_g + size_t(tid) * 32 + h);
  }
  __syncthreads();

  for (int t = 0; t < n_commit; ++t) {
    const int slot  = t & 1;
    const float dec = s_dec[t];
    const float bt  = s_bt[t];
    const float4* sk4 = reinterpret_cast<const float4*>(s_k[t] + rg * 16);
    const float4 k0 = sk4[0], k1 = sk4[1], k2 = sk4[2], k3 = sk4[3];

    float kv_p = 0.0f;
    sreg[0] *= dec; kv_p = fmaf(sreg[0], k0.x, kv_p);
    sreg[1] *= dec; kv_p = fmaf(sreg[1], k0.y, kv_p);
    sreg[2] *= dec; kv_p = fmaf(sreg[2], k0.z, kv_p);
    sreg[3] *= dec; kv_p = fmaf(sreg[3], k0.w, kv_p);
    sreg[4] *= dec; kv_p = fmaf(sreg[4], k1.x, kv_p);
    sreg[5] *= dec; kv_p = fmaf(sreg[5], k1.y, kv_p);
    sreg[6] *= dec; kv_p = fmaf(sreg[6], k1.z, kv_p);
    sreg[7] *= dec; kv_p = fmaf(sreg[7], k1.w, kv_p);
    sreg[8] *= dec; kv_p = fmaf(sreg[8], k2.x, kv_p);
    sreg[9] *= dec; kv_p = fmaf(sreg[9], k2.y, kv_p);
    sreg[10] *= dec; kv_p = fmaf(sreg[10], k2.z, kv_p);
    sreg[11] *= dec; kv_p = fmaf(sreg[11], k2.w, kv_p);
    sreg[12] *= dec; kv_p = fmaf(sreg[12], k3.x, kv_p);
    sreg[13] *= dec; kv_p = fmaf(sreg[13], k3.y, kv_p);
    sreg[14] *= dec; kv_p = fmaf(sreg[14], k3.z, kv_p);
    sreg[15] *= dec; kv_p = fmaf(sreg[15], k3.w, kv_p);
    s_kv[slot][rg][col] = kv_p;
    __syncthreads();

    const float kv_mem =
        ((s_kv[slot][0][col] + s_kv[slot][1][col]) + (s_kv[slot][2][col] + s_kv[slot][3][col])) +
        ((s_kv[slot][4][col] + s_kv[slot][5][col]) + (s_kv[slot][6][col] + s_kv[slot][7][col]));
    const float delta = (s_v[t][col] - kv_mem) * bt;

    sreg[0] = fmaf(k0.x, delta, sreg[0]); sreg[1] = fmaf(k0.y, delta, sreg[1]);
    sreg[2] = fmaf(k0.z, delta, sreg[2]); sreg[3] = fmaf(k0.w, delta, sreg[3]);
    sreg[4] = fmaf(k1.x, delta, sreg[4]); sreg[5] = fmaf(k1.y, delta, sreg[5]);
    sreg[6] = fmaf(k1.z, delta, sreg[6]); sreg[7] = fmaf(k1.w, delta, sreg[7]);
    sreg[8] = fmaf(k2.x, delta, sreg[8]); sreg[9] = fmaf(k2.y, delta, sreg[9]);
    sreg[10] = fmaf(k2.z, delta, sreg[10]); sreg[11] = fmaf(k2.w, delta, sreg[11]);
    sreg[12] = fmaf(k3.x, delta, sreg[12]); sreg[13] = fmaf(k3.y, delta, sreg[13]);
    sreg[14] = fmaf(k3.z, delta, sreg[14]); sreg[15] = fmaf(k3.w, delta, sreg[15]);
  }

  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    S_h[(rg * 16 + i) * 128 + col] = sreg[i];
  }
}

// 1-Kernel All-30-Layer In-Place GDN Conv Commit (replaces 2.8 MB snap + 30x launches!)
__global__ void __launch_bounds__(256) k_gdn_conv_commit_all30(
    const float* qkvz8_pool, float* __restrict__ conv_pool, const int32_t* d_n_commit) {
  const int n_commit = q4_ldca_i32(d_n_commit);
  if (n_commit <= 0) return;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int g_idx = blockIdx.y;
  if (c >= 8192) return;
  float* st = conv_pool + size_t(g_idx) * 8192ull * 3 + size_t(c) * 3;
#if defined(YSKN_HIP_RDNA4)
  const float* q8 = qkvz8_pool + size_t(g_idx) * 16ull * 8192;
#else
  const float* q8 = qkvz8_pool + size_t(g_idx) * 8ull * 8192;
#endif
  const float o0 = st[0], o1 = st[1], o2 = st[2];
  auto pick = [&](int k) -> float {
    const int r = n_commit - 3 + k;
    if (r >= 0) return q4_ldca_f32(q8 + size_t(r) * 8192 + c);
    const int oi = 3 + r;
    return (oi == 0) ? o0 : ((oi == 1) ? o1 : o2);
  };
  st[0] = pick(0);
  st[1] = pick(1);
  st[2] = pick(2);
}
}  // namespace

void launch_q4_gdn_commit_all(
    const float* /*q8_pool*/, const float* k8_pool, const float* v8_pool,
    const float* b8_pool, const float* g8_pool,
    float* S_pool, const int32_t* d_n_commit, int n_gdn, cudaStream_t s, int ver_max) {
  if (n_gdn <= 0) return;
#if defined(YSKN_HIP_RDNA4)
  if (ver_max > 8) {
    k_gdn_commit_all30<16><<<dim3(32, 4, n_gdn), 256, 0, s>>>(
        k8_pool, v8_pool, b8_pool, g8_pool, S_pool, d_n_commit);
    return;
  }
#else
  (void)ver_max;
#endif
  k_gdn_commit_all30<8><<<dim3(32, 4, n_gdn), 256, 0, s>>>(
      k8_pool, v8_pool, b8_pool, g8_pool, S_pool, d_n_commit);
}

void launch_q4_gdn_conv_commit_all(
    const float* qkvz8_pool, float* conv_pool, const int32_t* d_n_commit, int n_gdn, cudaStream_t s) {
  if (n_gdn <= 0) return;
  k_gdn_conv_commit_all30<<<dim3(8192 / 256, n_gdn), 256, 0, s>>>(qkvz8_pool, conv_pool, d_n_commit);
}

}  // namespace yskn_q4
