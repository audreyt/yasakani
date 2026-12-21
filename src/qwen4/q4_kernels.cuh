// SPDX-License-Identifier: Apache-2.0
// YASAKANI Qwen4-35B-A3B Standalone CUDA Kernel Declarations (Phase 2A v3 Ultra-Turbo)
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "q4_qsa_causal.hpp"

namespace yskn_q4 {

struct Q4Weight {
  int dtype = 1;                 // 1=BF16, 2=Q8_32, 3=NVFP4, 6=MXFP8, 7=LNORD_K4, 8=LNORD_K6, 9=LNORD_K8, 10=LNORD_ROW
  int rows = 0;                  // N (output dim)
  int cols = 0;                  // K (input dim)
  const void* data = nullptr;    // BF16: uint16[N,K], Q8_32: int8[N,K], NVFP4: uint8[N,K/2], MXFP8: u8[N,K], LNORD: uint4* lno or uint32* row
  const void* scale = nullptr;   // Q8_32: __half[N,K/32], NVFP4: u8[N,K/16], MXFP8: u8[N,K/32], LNORD: float* tau (or uint16* sc for ROW)
  const float* outer = nullptr;  // NVFP4: float[1]
  // Optional LNORD metadata (nullptr for non-LNORD weights)
  const uint16_t* lut8 = nullptr;     // [4096] packed 2x int8 codebook LUT
  const uint16_t* lut_f16 = nullptr;  // [4096, 2] FP16 codebook LUT (for DT_LNORD_ROW embed)
  const int8_t* sg_in = nullptr;      // [cols] H512 input signs
  const int8_t* sg_out = nullptr;     // [rows] H512 output signs (nullptr -> no output rotation)
  int lnord_k = 0;                    // 4, 6, or 8
};

struct Q4RotG4Layer {
  bool enabled = false;
  uint8_t* kp = nullptr;
  uint8_t* vp = nullptr;
  uint64_t* ks = nullptr;
  uint64_t* vs = nullptr;
  uint16_t* ksink = nullptr;
  uint16_t* vsink = nullptr;
  uint16_t* kring = nullptr;
  uint16_t* vring = nullptr;
  int32_t* rtag = nullptr;
  int max_ctx = 0;
  static constexpr int kSinks = kQsaSinks;
  static constexpr int kRing = kQsaRing;
  static constexpr int kRingMask = kRing - 1;
};

struct Q4QsaPrefillView {
  int pos0 = 0;
  int rows = 0;
  uint16_t* k = nullptr;  // [2, rows, 256]
  uint16_t* v = nullptr;
  int32_t* tags = nullptr;  // [rows], absolute position plus one
};

// ---- Linear / Embed / MoE (`q4_linear_moe.cu`) ----
void launch_q4_embed_broadcast(const Q4Weight& emb, const int32_t* d_ids, float* d_H, int T, cudaStream_t s);
void launch_q4_embed_inject_vision(float* d_H, const uint16_t* d_vis_bf16,
                                   const int32_t* d_vis_pos_indices, int n_vis_toks,
                                   int H_dim, cudaStream_t s);
// x_h_opt: pre-converted __half[T, K] (when non-null & w.dtype==NVFP4, avoids ALL SMEM & float->half2!)
void launch_q4_linear(const Q4Weight& w, const float* x, const __half* x_h_opt, float* y,
                      int T, cudaStream_t s, bool add = false);
// Fast Prefill Q8_32 activation quantizer & Native INT8 Tensor Core GEMM (m16n8k32, T >= 16!)
void launch_q4_quant_q8_prefill(const float* x, int32_t* qx, float* xsc, int T, int K, cudaStream_t s);
void launch_q4_linear_q8_prepped(const Q4Weight& w, const int32_t* qx, const float* xsc, float* y,
                                 int T, cudaStream_t s, bool add = false);
// Ultra-Fast Prefill Fused Split-K=8 HC_down+inj + Fused HC_up+sigmoid*Hn+mean (NVFP4 FP16-TC & Q8 INT8-TC, T >= 16!)
void launch_q4_hc_pre_prefill(const Q4Weight& down, const Q4Weight* inj_opt, const Q4Weight& up,
                              const float* Hn, const __half* Hn_h, const int32_t* Hn_qx, const float* Hn_xsc,
                              float* lo_buf, __half* lo_h_buf, float* scratch_f32,
                              float* x_out, __half* x_h_out, float* inj_out, int T, cudaStream_t s,
                              int32_t* x_qx_out = nullptr, float* x_xsc_out = nullptr,
                              const float* inj_part4_opt = nullptr, bool use_hn_h = false,
                              bool hn_fp8_in = false);
#if defined(YSKN_HIP_RDNA4)
bool q4_rdna4_fp8_enabled();
void q4_fp8_cache_release_ptrs(const void* const* ptrs, size_t count, bool free_scratch);
bool q4_hc_fp8_ensure_ready(const Q4Weight& down, const Q4Weight& up, cudaStream_t s);
bool q4_fp8_weight_ensure_ready(const Q4Weight& w, cudaStream_t s);
bool launch_q4_linear_fp8_f32_hip(const Q4Weight& w, const float* x,
                                  uint8_t* x_fp8_buf, float* x_fp8_sc,
                                  float* y, int T, cudaStream_t s,
                                  bool add = false, bool fp8_prepped = false);
void launch_q4_shared_swiglu_fp8_hip(const float* gu, uint8_t* x_fp8_out, float* x_fp8_sc_out,
                                     int T, int I, bool contiguous_gu, cudaStream_t s);
void launch_q4_gdn_norm_gate_fp8_hip(const float* core, const float* qkvz_12288, const float* raw_norm_w,
                                     uint8_t* x_fp8_out, float* x_fp8_sc_out, int T, float eps, cudaStream_t s);
void launch_q4_hc_pre_prefill_hdirect_hip(const Q4Weight& down, const Q4Weight& up,
                                          const float* H_in, const float* w1p, const float* r_inv,
                                          const int32_t* Hn_fp8_qx, const float* Hn_fp8_xsc,
                                          const float* inj_part4, float* scratch_f32,
                                          float* x_out, __half* x_h_out, float* inj_out,
                                          int T, cudaStream_t s);
#endif
// Fast M=2..8 Tensor Core GEMM (NVFP4 FP16-TC m16n8k16, Q8_32 INT8-TC m16n8k32, BF16/MXFP8 BF16-TC m16n8k16)
void launch_q4_linear_tc_m8(const Q4Weight& w, const float* x, const __half* x_h_opt,
                            const int32_t* qx_opt, const float* xsc_opt,
                            float* y, int T, cudaStream_t s, bool add = false);
// Split-K=2 (256-CTA) Zero-SHFL Q8_32 INT8-TC for [2048, 4096] -> writes [2, T, 2048] partials for fused HC combine!
void launch_q4_linear_tc_m8_q8_sk2(const Q4Weight& w, const int32_t* qx, const float* xsc,
                                   float* y_part2, int T, cudaStream_t s);
// 1020-CTA Fused M=2..8 Tensor Core LM Head + Per-Token Argmax (also writes d_logits_8 for get_logits)
void launch_q4_lm_head_tc_m8_argmax(const Q4Weight& w, const float* x, const __half* x_h_opt,
                                    const int32_t* qx_opt, const float* xsc_opt,
                                    float* logits_8, float* cta_val_8x1024, int32_t* cta_idx_8x1024,
                                    int32_t* out_toks_8, int T, cudaStream_t s);
void launch_q4_gdn_qkvz_ab(const Q4Weight& qkvz, const Q4Weight& ab_bf16,
                           const float* x, const __half* x_h,
                           float* qkvz_out, float* ab_out, int T, cudaStream_t s);
void launch_q4_moe_router_route(const Q4Weight& router_bf16, const float* x, const float* sh_gate_w_opt,
                                float* rlog_buf, uint32_t* d_eid, float* d_ew8, float* d_sh_g_opt,
                                int T, int E, int K_top, int H, cudaStream_t s,
                                const int8_t* sg_in_opt = nullptr, int8_t* d_qx_out = nullptr,
                                float* d_al_out = nullptr,
                                int32_t* d_gcount_opt = nullptr, int32_t* d_gexp_opt = nullptr,
                                int32_t* d_goff_opt = nullptr, int32_t* d_gpairs_opt = nullptr,
                                uint32_t* d_arrived_opt = nullptr);
void launch_q4_moe_route_shgate(const float* router_logits, const float* x, const float* sh_gate_w,
                                uint32_t* d_eid, float* d_ew8, float* d_sh_g_opt,
                                int T, int E, int K_top, int H, cudaStream_t s);
void launch_q4_moe_nvfp4_fused9(
    const __half* x_h, const uint32_t* d_eid, const float* d_ew8, const float* d_sh_g_opt,
    const uint8_t* w13, const uint8_t* w13_sc, const float* w13_outer2,
    const uint8_t* w2, const uint8_t* w2_sc, const float* w2_outer,
    const Q4Weight* sh_gu_nvfp4, const Q4Weight* sh_down_nvfp4,
    __half* act_h_buf, float* out, int T, int H, int I, int K_top, cudaStream_t s);
void launch_q4_shared_swiglu(const float* gu, float* act, __half* act_h_opt,
                             int T, int I, bool contiguous_gu, cudaStream_t s);
void launch_q4_shared_swiglu_q8(const float* gu, int32_t* qx_out, float* xsc_out,
                                int T, int I, bool contiguous_gu, cudaStream_t s);
void launch_q4_shared_gate_add(const float* x, const float* sh_gate_w, const float* sh_g_pre_opt,
                               const float* sh_out, float* moe_out, int T, int H, cudaStream_t s);
void launch_q4_argmax(const float* logits, int V, float* d_tmp_val, int32_t* d_tmp_idx,
                      int32_t* d_out_tok, cudaStream_t s);
void launch_q4_argmax_batch(const float* logits, int V, int T, float* d_tmp_val, int32_t* d_tmp_idx,
                            int32_t* d_out_toks, cudaStream_t s);

// ---- Gated Residual / HC & PLE (`q4_hc_ple.cu`) ----
// Writes Hn (FP32), Hn_h (__half[T,8192]), and pre-quantized Q8_32 (Hn_qx[T,2048] int32 + Hn_xsc[T,256] float)!
void launch_q4_hc_norm(const float* H, const float* w_norm_1plus,
                       float* Hn, __half* Hn_h, int32_t* Hn_qx, float* Hn_xsc,
                       int T, int H_dim, int hc, float eps, cudaStream_t s,
                       const uint16_t* next_w_inj = nullptr, float* inj_part4_out = nullptr,
                       bool hn_fp8_out = false, float* r_inv_out = nullptr);
// Fused HC down [256, 8192] (+ /4 + SiLU -> lo_f32 + lo_h) AND optional HC inj [4, 8192] (+ /4 + 2*Sigmoid)
void launch_q4_hc_down_inj_act(const Q4Weight& down_w, const Q4Weight* inj_bf16_opt,
                               const float* Hn, const __half* Hn_h, const int32_t* Hn_qx, const float* Hn_xsc,
                               float* lo_out, __half* lo_h_out, float* inj_out_opt,
                               int T, cudaStream_t s);
// Fused HC up [8192, 256] + sigmoid(gate) * Hn + 4-stream mean -> x_out (FP32) + x_h_out (__half) [+ optional Q8 quant]
void launch_q4_hc_up_mix_mean(const Q4Weight& up_w, const float* Hn,
                              const float* lo256, const __half* lo256_h,
                              float* x_out, __half* x_h_out, int T, cudaStream_t s,
                              int32_t* x_qx_out = nullptr, float* x_xsc_out = nullptr);
// Fused residual combine (H_s += inj_s * y) + optional Split-K=2 reduce + optional next grouped RMSNorm (Hn + Hn_h + Hn_qx/xsc)
void launch_q4_hc_combine_norm(float* H, const float* y, const float* inj4,
                               const float* next_norm_1plus,
                               float* Hn_next, __half* Hn_h_next, int32_t* Hn_qx_next, float* Hn_xsc_next,
                               int T, int H_dim, int hc, float eps, cudaStream_t s,
                               const float* y_part1_opt = nullptr,
                               const uint16_t* next_w_inj = nullptr, float* inj_part4_out = nullptr,
                               bool hn_fp8_out = false, float* r_inv_out = nullptr,
                               const float* sh_out_opt = nullptr, const float* sh_g_opt = nullptr);
void launch_q4_hc_post_down_inj(float* lo, __half* lo_h, float* inj_opt, int T, cudaStream_t s);
void launch_q4_hc_post_up_mix(const float* gate_8192, const float* Hn,
                              float* x_out, __half* x_h_out, int T, cudaStream_t s);

struct PleGpuMeta {
  const uint8_t* d_ple_fp8 = nullptr;  // PLE8 raw bytes OR PLE4 66B/row records
  bool is_ple4 = false;
  float weight_scale = 1.0f;
  int32_t eos_id = 248044;
  int64_t mult[3] = {};
  int64_t vsizes[16] = {};
  int64_t offsets[16] = {};
};
void launch_q4_ple_hash_gather(const PleGpuMeta& meta, const int32_t* d_ids, int32_t* d_ple_ctx2,
                               float* d_emb_out, __half* d_emb_h_out, int T, cudaStream_t s,
                               bool update_ctx2 = true);
void launch_q4_ple_gate_conv(
    float* H, const float* ple_key, const float* ple_val,
    const float* norm_key_1p, const float* norm_query_1p, const float* norm_conv_1p,
    const float* conv_w, float* conv_state,
    float* gv_buf, float* gvn_buf,
    int T, float eps, cudaStream_t s, bool write_state = true);
void launch_q4_ple_commit_all(float* conv_state, const float* gvn_8, const int32_t* d_ids,
                              int32_t* d_ple_ctx2, const int32_t* d_n_commit, cudaStream_t s);

// ---- Gated DeltaNet (`q4_gdn.cu` + WY Chunk-64 TF32 Prefill) ----
struct Q4GdnChunkHandle;
// Create with a stream from cudaStreamCreate* and its context current. Launch
// captured work on that stream, then drain it and release graphs before destroy.
Q4GdnChunkHandle* q4_gdn_chunk_create(int max_chunks, cudaStream_t stream);
Q4GdnChunkHandle* q4_gdn_chunk_try_create_fallback(cudaStream_t stream);
void q4_gdn_chunk_destroy(Q4GdnChunkHandle* h);
void launch_q4_gdn_conv_l2_ab(
    const float* qkvz, const float* ab, const float* conv_w, float* conv_state,
    const float* A_log, const float* dt_bias,
    float* q_out, float* k_out, float* v_out, float* beta_out, float* g_out,
    int T, cudaStream_t s, bool write_state = true, float* qkvz8_save_opt = nullptr);
void launch_q4_gdn_state(
    const float* q, const float* k, const float* v, const float* beta, const float* g,
    float* S_state, float* core_out, int T, cudaStream_t s, bool write_state = true);
void launch_q4_gdn_commit_all(
    const float* q8_pool, const float* k8_pool, const float* v8_pool,
    const float* b8_pool, const float* g8_pool,
    float* S_pool, const int32_t* d_n_commit, int n_gdn, cudaStream_t s, int ver_max = 8);
void launch_q4_gdn_conv_commit_all(
    const float* qkvz8_pool, float* conv_pool, const int32_t* d_n_commit, int n_gdn, cudaStream_t s);
void launch_q4_gdn_prefill_chunk64(
    const float* qkvz, const float* ab, const float* conv_w, float* conv_state,
    const float* A_log, const float* dt_bias,
    float* q_buf, float* k_buf, float* v_buf, float* z_buf, float* beta_buf, float* g_buf,
    float* S_state, float* core_out, int T, const Q4GdnChunkHandle& wy);
void launch_q4_gdn_norm_gate(
    const float* core, const float* qkvz_12288, const float* raw_norm_w,
    float* out4096, __half* out4096_h, int T, float eps, cudaStream_t s);
void launch_q4_gdn_norm_gate_lnord_rot(
    const float* core, const float* qkvz_12288, const float* raw_norm_w,
    const int8_t* sg_in_4096, int8_t* qx_out, float* alpha_out, int T, float eps, cudaStream_t s);
void launch_q4_gdn_norm_gate_q8(
    const float* core, const float* qkvz_12288, const float* raw_norm_w,
    int32_t* qx_out, float* xsc_out, int T, float eps, cudaStream_t s);
#if defined(YSKN_HIP_RDNA4)
void launch_q4_gdn_m1_fused_q8_hip(
    const float* qkvz, const float* ab, const float* conv_w, float* conv_state,
    const float* A_log, const float* dt_bias, float* S_state,
    const float* raw_norm_w, int32_t* qx_out, float* xsc_out,
    uint32_t* qk_arrived, float eps, cudaStream_t s);
#endif

// ---- Qwen Sparse Attention + Indexer + RotG4-256 (`q4_qsa_rotg4.cu`) ----
void launch_q4_qsa_pointer(const float* q, const uint16_t* k_bf16, Q4RotG4Layer rotg4, int max_ctx,
                           int source, int width, int taps, int taps_per_head, float* scores, cudaStream_t s);

struct Q4QsaRingSnapshot {
  int32_t* tags = nullptr;
  uint16_t* keys = nullptr;
  uint16_t* values = nullptr;

  // Rows are saved in candidate order. A later write can evict a past key
  // that should still be exact for the current query.
  __host__ __device__ static constexpr int row_for_key(int kp, int pos0, int query_row, int T) {
    const int row = unsigned(kp - pos0) & Q4RotG4Layer::kRingMask;
    return kp < pos0 && row > query_row && row < T ? row : -1;
  }
};

struct Q4QsaVerifyMeta {
  Q4RotG4Layer rotg4;
  Q4QsaRingSnapshot ring_snapshot;
  float* idx_tail_k = nullptr;
  int32_t* idx_tail_pos0 = nullptr;
  int32_t* idx_tail_len = nullptr;
  float* snap_idx_k8 = nullptr;
  int32_t* snap_idx_m8 = nullptr;
};

void launch_q4_qsa_prep(
    const float* qkv_idx,
    const float* q_norm_1p, const float* k_norm_1p,
    const float* iq_norm_1p, const float* ik_norm_1p,
    const int32_t* d_pos0, int T, int max_ctx, float rope_theta, float eps,
    float* q_out, float* gate_out, float* iq_out,
    uint16_t* k_bf16, uint16_t* v_bf16, Q4RotG4Layer rotg4,
    uint8_t* idx_kp_fp8, float* idx_kp_sc,
    float* idx_tail_k, int32_t* idx_tail_pos0, int32_t* idx_tail_len,
    cudaStream_t s,
    float* idx_tail_k_snap8 = nullptr, int32_t* idx_tail_meta_snap8 = nullptr,
    const int32_t* d_mrope_pos3 = nullptr, int rope_delta = 0,
    const float* idx_split_opt = nullptr, Q4QsaPrefillView prefill = {});

void launch_q4_qsa_rotg4_snap_all(const Q4QsaVerifyMeta* d_metas, const int32_t* d_pos0,
                                  int n_qsa, cudaStream_t s, int ver_max = 8);
void launch_q4_qsa_restore_all(const Q4QsaVerifyMeta* d_metas, const int32_t* d_pos0,
                               const int32_t* d_n_commit, int n_qsa, cudaStream_t s, int ver_max = 8);

void launch_q4_qsa_index_select(
    const float* iq, const uint8_t* idx_kp_fp8, const float* idx_kp_sc,
    const int32_t* d_pos0, int T, int max_groups_cap, int32_t* d_sel_idx,
    float* d_idx_scores, cudaStream_t s, int score_batch_cap = 0);

void launch_q4_qsa_attn(
    const float* q, const float* gate,
    const uint16_t* k_bf16, const uint16_t* v_bf16, Q4RotG4Layer rotg4,
    const int32_t* d_sel_idx,
    const int32_t* d_pos0, int T, int max_ctx,
    float* part_m, float* part_l, float* part_o,
    float* out4096, __half* out4096_h, cudaStream_t s,
    uint16_t* k_dec_scratch = nullptr, uint16_t* v_dec_scratch = nullptr,
    int host_ctx_len = 0, uint32_t* used_mask_scratch = nullptr,
    bool force_split = false, Q4QsaRingSnapshot ring_snapshot = {},
    Q4QsaPrefillView prefill = {});

void q4_set_pdl_mask(int mask);
int q4_get_pdl_mask();

}  // namespace yskn_q4
