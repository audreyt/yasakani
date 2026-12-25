// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Standalone mock-linked unit test for Module 4 (`vk-engine-abi-py`):
// verifies all 36 C99 `YSKN_Q4_API` exports, `EngineQwen4Vk` orchestration,
// `Q4VkStateSnapshot` + `kv_prefix_hash_` guard, `HybridSpecController`,
// `set_suppress`, `set_sampling` + lossless `spec_sample`, `add_steer`/`clear_steer`,
// `loop_info`/`set_loop_omega`, `cancel`, `truncate`, `selfcheck`, `prefill_multimodal`,
// Phase-A Vision stubs, and `build_info`.
#include "../../../include/yskn_qwen4_abi.h"
#include "../engine_qwen4_vk.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// ===================================================================================================================
// Deterministic In-Process Mock Implementations of Modules 1, 2, and 3
// Uses real Vulkan Context + HostCoherent Arenas so every buffer copy, alignment, and state snapshot runs live!
// ===================================================================================================================
namespace {

struct MockTelemetry {
  int gdn_calls = 0;
  int gdn_wy_calls = 0;
  int gdn_commit_calls = 0;
  int qsa_prep_calls = 0;
  int qsa_verify_snap_calls = 0;
  int qsa_verify_restore_calls = 0;
  int ple_gather_calls = 0;
  int ple_commit_calls = 0;
  int vision_inject_calls = 0;
  int steer_attn_calls = 0;
  int steer_ffn_calls = 0;
  int dflash_draft_calls = 0;
  int dflash_commit_calls = 0;
  int loop_ws_calls = 0;
  int loop_mixer_calls = 0;
  int loop_cd_calls = 0;
  int loop_think_commit_calls = 0;
  int32_t last_n_commit = 0;
  int32_t next_draft_offset = 1;  // controls whether drafts match target predictions
  int mock_vocab = 256;
  int mock_layers = 4;  // 3 GDN (L0, L1[PLE], L2) + 1 QSA (L3)
};

MockTelemetry g_mock;

inline uint32_t mix_u32(uint32_t x) noexcept {
  x ^= x >> 16;
  x *= 0x7FEB352Du;
  x ^= x >> 15;
  x *= 0x846CA68Bu;
  x ^= x >> 16;
  return x;
}

inline int32_t mock_predict_from_state(uint32_t state_val, int V) noexcept {
  return static_cast<int32_t>(mix_u32(state_val + 17u) % static_cast<uint32_t>(V));
}

}  // namespace

namespace yskn_q4_vk {

// ---- Module 1 Mocks ----

void q4_vk_load_model(
    yskn_vk::rt::Context& ctx, yskn_vk::rt::Transfer& /*xfer*/,
    const std::string& yq4_path, int max_ctx, bool use_rotg4,
    int extra_loop_passes, int loop_core_start, int loop_core_end,
    Q4VkModelWeights& out) {
  if (yq4_path.find("missing") != std::string::npos) {
    throw std::runtime_error("Cannot open file: " + yq4_path);
  }
  out.cfg = Q4VkConfig{};
  out.cfg.H = kH;
  out.cfg.L = g_mock.mock_layers;
  out.cfg.V = g_mock.mock_vocab;
  out.cfg.hc = kHc;
  out.cfg.hc_lr = kHcLowRank;
  out.cfg.max_ctx = max_ctx;
  out.cfg.max_tokens = kTmax;
  out.cfg.ple_layer_idx = 1;
  out.cfg.use_rotg4 = use_rotg4;
  out.cfg.hc_is_q8 = false;
  out.cfg.has_lnord = true;
  out.cfg.moe_is_lnord = true;
  out.cfg.layer_types = {0, 0, 0, 1};  // L0,L1,L2 = GDN; L3 = QSA

  const int n_gdn_base = 3;
  const int n_qsa_base = 1;
  int core_gdn = 0;
  int core_qsa = 0;
  if (extra_loop_passes > 0) {
    const int cs = std::max(0, std::min(out.cfg.L, loop_core_start));
    const int ce = std::max(cs, std::min(out.cfg.L, loop_core_end));
    for (int i = cs; i < ce; ++i) {
      if (out.cfg.layer_types[static_cast<size_t>(i)] == 1) ++core_qsa;
      else ++core_gdn;
    }
  }
  out.cfg.n_gdn_base = n_gdn_base;
  out.cfg.n_qsa_base = n_qsa_base;
  out.cfg.n_gdn_total = n_gdn_base + extra_loop_passes * core_gdn;
  out.cfg.n_qsa_total = n_qsa_base + extra_loop_passes * core_qsa;

  out.weight_arena = std::make_unique<yskn_vk::rt::Arena>(
      ctx, 4ull << 20, "mock_weights", yskn_vk::rt::MemKind::HostCoherent);
  out.state_arena = std::make_unique<yskn_vk::rt::Arena>(
      ctx, 16ull << 20, "mock_state", yskn_vk::rt::MemKind::HostCoherent);
  out.scratch_arena = std::make_unique<yskn_vk::rt::Arena>(
      ctx, 16ull << 20, "mock_scratch", yskn_vk::rt::MemKind::HostCoherent);
  out.host_arena = std::make_unique<yskn_vk::rt::Arena>(
      ctx, 4ull << 20, "mock_host", yskn_vk::rt::MemKind::HostCoherent);

  auto dummy_slice = [&](size_t bytes) { return out.weight_arena->alloc(std::max<size_t>(256, bytes)); };
  out.embed.data = dummy_slice(256);
  out.embed.rows = out.cfg.V;
  out.embed.cols = kH;
  out.lm_head.data = dummy_slice(256);
  out.lm_head.rows = out.cfg.V;
  out.lm_head.cols = kH;
  out.final_hc_norm = dummy_slice(256);
  out.final_hc_down.data = dummy_slice(256);
  out.final_hc_down.rows = kHcLowRank;
  out.final_hc_down.cols = kHcDim;
  out.final_hc_up.data = dummy_slice(256);
  out.final_hc_up.rows = kHcDim;
  out.final_hc_up.cols = kHcLowRank;

  constexpr size_t kGdnSBytes = 32ull * 128u * 128u * sizeof(float);
  constexpr size_t kGdnConvBytes = 8192ull * 3u * sizeof(float);
  out.gdn_S_pool = out.state_arena->alloc(static_cast<size_t>(out.cfg.n_gdn_total) * kGdnSBytes);
  out.gdn_conv_pool = out.state_arena->alloc(static_cast<size_t>(out.cfg.n_gdn_total) * kGdnConvBytes);

  auto init_qsa_state = [&](Q4VkRotG4Layer& rg, VkBufSlice& tail_k, VkBufSlice& tail_p0, VkBufSlice& tail_len) {
    if (use_rotg4) {
      rg.enabled = true;
      rg.max_ctx = max_ctx;
      rg.rtag = out.state_arena->alloc(static_cast<size_t>(Q4VkRotG4Layer::kRing) * sizeof(int32_t));
      rg.kring = out.state_arena->alloc(static_cast<size_t>(2) * Q4VkRotG4Layer::kRing * 256u * sizeof(uint16_t));
      rg.vring = out.state_arena->alloc(static_cast<size_t>(2) * Q4VkRotG4Layer::kRing * 256u * sizeof(uint16_t));
    }
    tail_k = out.state_arena->alloc(128u * sizeof(float));
    tail_p0 = out.state_arena->alloc(256u);
    tail_len = out.state_arena->alloc(256u);
  };

  out.layers.resize(static_cast<size_t>(out.cfg.L));
  int gi = 0;
  int qi = 0;
  for (int i = 0; i < out.cfg.L; ++i) {
    auto& lw = out.layers[static_cast<size_t>(i)];
    lw.is_qsa = (out.cfg.layer_types[static_cast<size_t>(i)] == 1);
    lw.has_ple = (i == out.cfg.ple_layer_idx);
    lw.attn_hc_norm = dummy_slice(256);
    lw.mlp_hc_norm = dummy_slice(256);
    if (lw.has_ple) {
      lw.ple_conv_st = out.state_arena->alloc(8192ull * 9u * sizeof(float));
    }
    if (!lw.is_qsa) {
      lw.gdn_idx = gi++;
      lw.gdn_S = out.gdn_S_pool.sub(static_cast<size_t>(lw.gdn_idx) * kGdnSBytes, kGdnSBytes);
      lw.gdn_conv_st = out.gdn_conv_pool.sub(static_cast<size_t>(lw.gdn_idx) * kGdnConvBytes, kGdnConvBytes);
    } else {
      lw.qsa_idx = qi++;
      init_qsa_state(lw.rotg4, lw.idx_tail_k, lw.idx_tail_pos0, lw.idx_tail_len);
    }
  }

  out.loop_slots.clear();
  if (extra_loop_passes > 0) {
    const int cs = std::max(0, std::min(out.cfg.L, loop_core_start));
    const int ce = std::max(cs, std::min(out.cfg.L, loop_core_end));
    const int clen = ce - cs;
    out.loop_slots.resize(static_cast<size_t>(extra_loop_passes));
    for (int e = 0; e < extra_loop_passes; ++e) {
      out.loop_slots[static_cast<size_t>(e)].resize(static_cast<size_t>(clen));
      for (int j = 0; j < clen; ++j) {
        auto& sl = out.loop_slots[static_cast<size_t>(e)][static_cast<size_t>(j)];
        sl.layer_id = cs + j;
        sl.is_qsa = out.layers[static_cast<size_t>(sl.layer_id)].is_qsa;
        if (!sl.is_qsa) {
          sl.gdn_slot_idx = gi++;
          sl.gdn_S = out.gdn_S_pool.sub(static_cast<size_t>(sl.gdn_slot_idx) * kGdnSBytes, kGdnSBytes);
          sl.gdn_conv_st = out.gdn_conv_pool.sub(static_cast<size_t>(sl.gdn_slot_idx) * kGdnConvBytes, kGdnConvBytes);
        } else {
          sl.qsa_slot_idx = qi++;
          init_qsa_state(sl.rotg4, sl.idx_tail_k, sl.idx_tail_pos0, sl.idx_tail_len);
        }
      }
    }
  }
}

void q4_vk_alloc_scratch(yskn_vk::rt::Context& /*ctx*/, Q4VkModelWeights& m, int max_tokens) {
  auto& sc = m.scratch;
  sc.max_tokens = max_tokens;
  sc.max_groups = (m.cfg.max_ctx + 3) / 4;
  sc.ids = m.host_arena->alloc(static_cast<size_t>(max_tokens) * sizeof(int32_t));
  sc.pos0 = m.host_arena->alloc(256u);
  sc.n_commit = m.host_arena->alloc(256u);
  sc.tok_out = m.host_arena->alloc(256u);
  sc.ple_emb = m.host_arena->alloc(static_cast<size_t>(max_tokens) * kPleEmbDim * sizeof(float));
  sc.ple_ctx2 = m.host_arena->alloc(256u);
  sc.mrope_pos3 = m.host_arena->alloc(static_cast<size_t>(3 * max_tokens) * sizeof(int32_t));
  sc.vis_pos_idx = m.host_arena->alloc(static_cast<size_t>(max_tokens) * sizeof(int32_t));
  sc.hidden_out = m.host_arena->alloc(static_cast<size_t>(max_tokens) * kH * sizeof(float));
  sc.suppress_bits = m.host_arena->alloc(static_cast<size_t>(kSuppressWords) * sizeof(uint32_t));

  sc.H = m.scratch_arena->alloc(static_cast<size_t>(max_tokens) * kHcDim * sizeof(float));
  sc.Hn = m.scratch_arena->alloc(static_cast<size_t>(max_tokens) * kHcDim * sizeof(float));
  sc.hc_lo = m.scratch_arena->alloc(static_cast<size_t>(max_tokens) * kHcLowRank * sizeof(float));
  sc.hc_inj = m.scratch_arena->alloc(static_cast<size_t>(max_tokens) * kHc * sizeof(float));
  sc.x = m.scratch_arena->alloc(static_cast<size_t>(max_tokens) * kH * sizeof(float));
  sc.y = m.scratch_arena->alloc(static_cast<size_t>(max_tokens) * kH * sizeof(float));
  sc.qkvz = m.scratch_arena->alloc(static_cast<size_t>(max_tokens) * kGdnQkvzDim * sizeof(float));
  sc.qsa_in = m.scratch_arena->alloc(static_cast<size_t>(max_tokens) * kQsaUnifiedDim * sizeof(float));
  sc.ple_gvn = m.scratch_arena->alloc(static_cast<size_t>(kVerifyM) * kHcDim * sizeof(float));
  sc.logits = m.scratch_arena->alloc(static_cast<size_t>(m.cfg.V) * sizeof(float));
  sc.arg_val = m.scratch_arena->alloc(8u * 1024u * sizeof(float));
  sc.arg_idx = m.scratch_arena->alloc(8u * 1024u * sizeof(int32_t));
}

void q4_vk_alloc_verify_buffers(yskn_vk::rt::Context& ctx, Q4VkModelWeights& m) {
  auto& sc = m.scratch;
  if (sc.verify_ready) return;
  m.verify_arena = std::make_unique<yskn_vk::rt::Arena>(
      ctx, 16ull << 20, "mock_verify", yskn_vk::rt::MemKind::HostCoherent);
  const size_t ng = static_cast<size_t>(std::max(1, m.cfg.n_gdn_total));
  sc.logits_8 = m.verify_arena->alloc(static_cast<size_t>(kVerifyM) * static_cast<size_t>(m.cfg.V) * sizeof(float));
  sc.ver_gdn_qkvz8 = m.verify_arena->alloc(ng * kVerifyM * kGdnConvCh * sizeof(float));
  sc.ver_gdn_q8 = m.verify_arena->alloc(ng * kVerifyM * 2048u * sizeof(float));
  sc.ver_gdn_k8 = m.verify_arena->alloc(ng * kVerifyM * 2048u * sizeof(float));
  sc.ver_gdn_v8 = m.verify_arena->alloc(ng * kVerifyM * 4096u * sizeof(float));
  sc.ver_gdn_b8 = m.verify_arena->alloc(ng * kVerifyM * kGdnVHeads * sizeof(float));
  sc.ver_gdn_g8 = m.verify_arena->alloc(ng * kVerifyM * kGdnVHeads * sizeof(float));
  sc.ver_ple_gvn8 = m.verify_arena->alloc(static_cast<size_t>(kVerifyM) * kHcDim * sizeof(float));
  sc.ver_x8 = m.verify_arena->alloc(static_cast<size_t>(kVerifyM) * kH * sizeof(float));
  sc.ver_qsa.resize(static_cast<size_t>(std::max(1, m.cfg.n_qsa_total)));
  for (auto& vq : sc.ver_qsa) {
    vq.snap_rtag8 = m.verify_arena->alloc(256u);
    vq.snap_rk8 = m.verify_arena->alloc(8u * 2u * 256u * sizeof(uint16_t));
    vq.snap_rv8 = m.verify_arena->alloc(8u * 2u * 256u * sizeof(uint16_t));
    vq.snap_idx_k8 = m.verify_arena->alloc(8u * 128u * sizeof(float));
    vq.snap_idx_m8 = m.verify_arena->alloc(256u);
  }
  sc.verify_ready = true;
}

VkBufSlice q4_vk_get_lnord_sign(Q4VkModelWeights& m, yskn_vk::rt::Transfer&, int n, int) {
  return m.weight_arena->alloc(static_cast<size_t>(std::max(256, n)));
}

void q4_vk_reset_model_states(yskn_vk::rt::CommandBatch& /*cb*/, Q4VkModelWeights& m) {
  auto zero_slice = [](const VkBufSlice& s) {
    if (s.valid() && s.mapped()) std::memset(s.mapped(), 0, static_cast<size_t>(s.size));
  };
  zero_slice(m.gdn_S_pool);
  zero_slice(m.gdn_conv_pool);
  for (const auto& lw : m.layers) {
    if (lw.has_ple) zero_slice(lw.ple_conv_st);
    if (lw.is_qsa) {
      zero_slice(lw.rotg4.rtag);
      zero_slice(lw.idx_tail_k);
      zero_slice(lw.idx_tail_pos0);
      zero_slice(lw.idx_tail_len);
    }
  }
  for (const auto& ps : m.loop_slots) {
    for (const auto& sl : ps) {
      if (sl.is_qsa) {
        zero_slice(sl.rotg4.rtag);
        zero_slice(sl.idx_tail_k);
        zero_slice(sl.idx_tail_pos0);
        zero_slice(sl.idx_tail_len);
      }
    }
  }
}

void q4_vk_embed_broadcast(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                           const Q4VkWeight&, const VkBufSlice& ids, const VkBufSlice& H_out, int T) {
  const auto* idp = static_cast<const int32_t*>(ids.mapped());
  auto* hp = static_cast<float*>(H_out.mapped());
  if (!idp || !hp) return;
  for (int t = 0; t < T; ++t) {
    const float base = static_cast<float>(idp[t] + 1);
    float* row = hp + static_cast<size_t>(t) * kHcDim;
    for (int c = 0; c < kHcDim; ++c) row[c] = base * 0.01f;
    row[0] = base;
  }
}

void q4_vk_embed_inject_vision(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                               const VkBufSlice& H_inout, const VkBufSlice& vis_bf16,
                               const VkBufSlice& vis_pos_idx, int n_vis_toks, int H_dim) {
  ++g_mock.vision_inject_calls;
  auto* hp = static_cast<float*>(H_inout.mapped());
  const auto* vp = static_cast<const uint16_t*>(vis_bf16.mapped());
  const auto* idxp = static_cast<const int32_t*>(vis_pos_idx.mapped());
  if (!hp || !vp || !idxp) return;
  for (int i = 0; i < n_vis_toks; ++i) {
    const int t = idxp[i];
    const float v0 = q4_vk_bf16_to_f32(vp[static_cast<size_t>(i) * static_cast<size_t>(H_dim)]);
    hp[static_cast<size_t>(t) * kHcDim] += v0;
  }
}

void q4_vk_quant_q8(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                    const VkBufSlice&, const VkBufSlice&, const VkBufSlice&, int, int) {}
void q4_vk_linear(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                  const Q4VkWeight&, const VkBufSlice&, const VkBufSlice&, int, Q4VkScratch&, bool) {}
void q4_vk_linear_q8_prepped(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                             const Q4VkWeight&, const VkBufSlice&, const VkBufSlice&, const VkBufSlice&, int, bool) {}
void q4_vk_h512_quant(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                      const VkBufSlice&, const VkBufSlice&, const VkBufSlice&, const VkBufSlice&, int, int) {}
void q4_vk_h512_rot_out_inplace(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                                const VkBufSlice&, const VkBufSlice&, int, int) {}

void q4_vk_lm_head_logits(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                          const Q4VkWeight& lm_head, const VkBufSlice& x,
                          const VkBufSlice& logits_out, int T, Q4VkScratch&) {
  const auto* xp = static_cast<const float*>(x.mapped());
  auto* lp = static_cast<float*>(logits_out.mapped());
  if (!xp || !lp) return;
  const int V = lm_head.rows;
  for (int t = 0; t < T; ++t) {
    uint32_t st = 0;
    std::memcpy(&st, &xp[static_cast<size_t>(t) * kH], sizeof(uint32_t));
    const int32_t top = mock_predict_from_state(st, V);
    const int32_t alt = (top + 1) % V;
    float* row = lp + static_cast<size_t>(t) * static_cast<size_t>(V);
    for (int v = 0; v < V; ++v) {
      row[v] = -2.0f + 0.001f * static_cast<float>((v * 7 + static_cast<int>(st & 15u)) % 17);
    }
    row[top] = 8.0f;
    row[alt] = 6.5f;
  }
}

void q4_vk_apply_suppress_mask(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                               const VkBufSlice& logits_inout, const VkBufSlice& suppress_bits, int T, int V) {
  auto* lp = static_cast<float*>(logits_inout.mapped());
  const auto* bits = static_cast<const uint32_t*>(suppress_bits.mapped());
  if (!lp || !bits) return;
  for (int t = 0; t < T; ++t) {
    float* row = lp + static_cast<size_t>(t) * static_cast<size_t>(V);
    for (int v = 0; v < V; ++v) {
      if ((bits[static_cast<size_t>(v) >> 5] >> (static_cast<uint32_t>(v) & 31u)) & 1u) {
        row[v] = -std::numeric_limits<float>::infinity();
      }
    }
  }
}

void q4_vk_argmax_batch(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                        const VkBufSlice& logits, const VkBufSlice& suppress_bits_opt, bool suppress_active,
                        const VkBufSlice&, const VkBufSlice&, const VkBufSlice& out_toks, int T, int V) {
  const auto* lp = static_cast<const float*>(logits.mapped());
  const auto* bits = suppress_active ? static_cast<const uint32_t*>(suppress_bits_opt.mapped()) : nullptr;
  auto* out = static_cast<int32_t*>(out_toks.mapped());
  if (!lp || !out) return;
  for (int t = 0; t < T; ++t) {
    const float* row = lp + static_cast<size_t>(t) * static_cast<size_t>(V);
    int32_t best = 0;
    float best_v = -std::numeric_limits<float>::infinity();
    for (int v = 0; v < V; ++v) {
      if (bits && ((bits[static_cast<size_t>(v) >> 5] >> (static_cast<uint32_t>(v) & 31u)) & 1u)) continue;
      if (row[v] > best_v) {
        best_v = row[v];
        best = v;
      }
    }
    out[t] = best;
  }
}

void q4_vk_qsa_concat_qkv_idx(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                              const VkBufSlice&, const VkBufSlice&, const VkBufSlice&, int) {}
void q4_vk_moe_router_topk(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                           const Q4VkWeight&, const VkBufSlice&, const VkBufSlice&,
                           const VkBufSlice&, const VkBufSlice&, const VkBufSlice&, const VkBufSlice&,
                           int, int, int, int) {}
void q4_vk_moe_lnord_forward(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                             const VkBufSlice&, const VkBufSlice&, const VkBufSlice&,
                             const Q4VkMoeLnordWeights&, const VkBufSlice&, int, int, Q4VkScratch&) {}
void q4_vk_shared_expert_add(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                             const Q4VkWeight&, const Q4VkWeight&, bool,
                             const VkBufSlice&, const VkBufSlice&, const VkBufSlice&, int, Q4VkScratch&) {}

// ---- Module 2 Mocks ----

void q4_vk_ple_open_host(const std::string& ple_path, int ple_mode_req,
                         Q4VkPleMeta& meta_out, yskn_q4::MmapFile&, std::vector<uint8_t>&) {
  meta_out = Q4VkPleMeta{};
  meta_out.is_ple4 = (ple_path.find(".ple4") != std::string::npos) || (ple_mode_req == YSKN_Q4_PLE_Q4_PINNED);
  meta_out.is_mmap = (ple_mode_req == YSKN_Q4_PLE_MMAP);
  meta_out.table_bytes = meta_out.is_ple4 ? 10560236544ull : 20480458752ull;
  meta_out.eos_id = kPleEosDefault;
}

void q4_vk_ple_gather_host(const Q4VkPleMeta&, const int32_t* ids, int T,
                           int32_t ple_ctx2[2], float* dst_ple_emb_mapped, bool update_ctx2) {
  ++g_mock.ple_gather_calls;
  if (dst_ple_emb_mapped && ids && T > 0) {
    for (int t = 0; t < T; ++t) {
      dst_ple_emb_mapped[static_cast<size_t>(t) * kPleEmbDim] =
          static_cast<float>((ids[t] ^ ple_ctx2[1]) & 0xFF);
    }
  }
  if (update_ctx2 && ids && T > 0) {
    if (T >= 2) {
      ple_ctx2[0] = ids[T - 2];
      ple_ctx2[1] = ids[T - 1];
    } else {
      ple_ctx2[0] = ple_ctx2[1];
      ple_ctx2[1] = ids[0];
    }
  }
}

void q4_vk_hc_norm(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                   const VkBufSlice& H, const VkBufSlice&, const VkBufSlice& Hn,
                   const VkBufSlice&, const VkBufSlice&, int T, int, int, float) {
  if (H.mapped() && Hn.mapped()) {
    std::memcpy(Hn.mapped(), H.mapped(), static_cast<size_t>(T) * kHcDim * sizeof(float));
  }
}

void q4_vk_hc_down_inj_act(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                           const Q4VkWeight&, const Q4VkWeight*,
                           const VkBufSlice&, const VkBufSlice&, const VkBufSlice&,
                           const VkBufSlice&, const VkBufSlice&, int, Q4VkScratch&) {}

void q4_vk_hc_up_mix_mean(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                          const Q4VkWeight&, const VkBufSlice& Hn, const VkBufSlice&,
                          const VkBufSlice& x_out, int T, Q4VkScratch&) {
  const auto* hnp = static_cast<const float*>(Hn.mapped());
  auto* xp = static_cast<float*>(x_out.mapped());
  if (!hnp || !xp) return;
  for (int t = 0; t < T; ++t) {
    xp[static_cast<size_t>(t) * kH] = hnp[static_cast<size_t>(t) * kHcDim];
  }
}

void q4_vk_hc_combine_norm(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                           const VkBufSlice& H_inout, const VkBufSlice& y, const VkBufSlice&,
                           const VkBufSlice& next_norm_1p_opt, const VkBufSlice& Hn_next_opt,
                           const VkBufSlice&, const VkBufSlice&, int T, int, int, float) {
  auto* hp = static_cast<float*>(H_inout.mapped());
  const auto* yp = static_cast<const float*>(y.mapped());
  if (hp && yp) {
    for (int t = 0; t < T; ++t) {
      hp[static_cast<size_t>(t) * kHcDim] += yp[static_cast<size_t>(t) * kH];
    }
  }
  if (next_norm_1p_opt.valid() && Hn_next_opt.valid() && hp && Hn_next_opt.mapped()) {
    std::memcpy(Hn_next_opt.mapped(), hp, static_cast<size_t>(T) * kHcDim * sizeof(float));
  }
}

void q4_vk_stream_mean(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                       const VkBufSlice&, const VkBufSlice&, int) {}

void q4_vk_ple_gate_conv(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                         const VkBufSlice&, const VkBufSlice&, const VkBufSlice&,
                         const VkBufSlice&, const VkBufSlice&, const VkBufSlice&,
                         const VkBufSlice&, const VkBufSlice& conv_state,
                         const VkBufSlice&, const VkBufSlice& gvn_buf, int T, float, bool write_state) {
  auto* cs = static_cast<float*>(conv_state.mapped());
  auto* gvn = static_cast<float*>(gvn_buf.mapped());
  if (gvn) {
    for (int t = 0; t < T; ++t) gvn[static_cast<size_t>(t) * kHcDim] = static_cast<float>(t + 1);
  }
  if (write_state && cs) {
    cs[0] += static_cast<float>(T);
  }
}

void q4_vk_ple_commit_conv(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                           const VkBufSlice& conv_state, const VkBufSlice&, int n_commit) {
  ++g_mock.ple_commit_calls;
  if (auto* cs = static_cast<float*>(conv_state.mapped())) {
    cs[0] += static_cast<float>(n_commit);
  }
}

void q4_vk_gdn_conv_l2_ab(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                          const VkBufSlice&, const VkBufSlice&, const VkBufSlice&,
                          const VkBufSlice& conv_state, const VkBufSlice&, const VkBufSlice&,
                          const VkBufSlice& q_out, const VkBufSlice&, const VkBufSlice&,
                          const VkBufSlice&, const VkBufSlice&, int T, bool write_state,
                          const VkBufSlice& qkvz8_save_opt) {
  if (q_out.mapped()) {
    auto* qp = static_cast<float*>(q_out.mapped());
    for (int t = 0; t < T; ++t) qp[static_cast<size_t>(t) * 2048u] = static_cast<float>(t + 1);
  }
  if (qkvz8_save_opt.valid() && qkvz8_save_opt.mapped()) {
    auto* sp = static_cast<float*>(qkvz8_save_opt.mapped());
    for (int t = 0; t < T; ++t) sp[static_cast<size_t>(t) * kGdnConvCh] = static_cast<float>(t + 1);
  }
  if (write_state && conv_state.mapped()) {
    auto* cs = static_cast<float*>(conv_state.mapped());
    cs[0] += static_cast<float>(T);
  }
}

void q4_vk_gdn_state_recur(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                           const VkBufSlice&, const VkBufSlice&, const VkBufSlice&,
                           const VkBufSlice&, const VkBufSlice&,
                           const VkBufSlice& S_state, const VkBufSlice&, int T, bool write_state) {
  ++g_mock.gdn_calls;
  auto* sp = static_cast<uint32_t*>(S_state.mapped());
  if (!sp) return;
  uint32_t acc = sp[0];
  for (int t = 0; t < T; ++t) {
    acc = acc * 131u + static_cast<uint32_t>(t + 3);
  }
  if (write_state) sp[0] = acc;
}

void q4_vk_gdn_wy_chunk32(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                          const VkBufSlice&, const VkBufSlice&, const VkBufSlice&,
                          const VkBufSlice&, const VkBufSlice&,
                          const VkBufSlice& S_state, const VkBufSlice&,
                          const VkBufSlice&, const VkBufSlice&, const VkBufSlice&, int T) {
  ++g_mock.gdn_wy_calls;
  auto* sp = static_cast<uint32_t*>(S_state.mapped());
  if (!sp) return;
  uint32_t acc = sp[0];
  for (int t = 0; t < T; ++t) {
    acc = acc * 131u + static_cast<uint32_t>(t + 3);
  }
  sp[0] = acc;
}

void q4_vk_gdn_norm_gate(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                         const VkBufSlice&, const VkBufSlice&, const VkBufSlice&,
                         const VkBufSlice&, int, float) {}

void q4_vk_gdn_commit_layer(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                            const VkBufSlice&, const VkBufSlice&, const VkBufSlice&,
                            const VkBufSlice&, const VkBufSlice&, const VkBufSlice&,
                            const VkBufSlice& conv_state, const VkBufSlice& S_state, int n_commit) {
  ++g_mock.gdn_commit_calls;
  g_mock.last_n_commit = n_commit;
  if (auto* cs = static_cast<float*>(conv_state.mapped())) cs[0] += static_cast<float>(n_commit);
  if (auto* sp = static_cast<uint32_t*>(S_state.mapped())) {
    uint32_t acc = sp[0];
    for (int t = 0; t < n_commit; ++t) acc = acc * 131u + static_cast<uint32_t>(t + 3);
    sp[0] = acc;
  }
}

void q4_vk_qsa_prep(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                    const VkBufSlice&, const VkBufSlice&, const VkBufSlice&,
                    const VkBufSlice&, const VkBufSlice&,
                    int pos0, int T, int, float, float,
                    const VkBufSlice&, const VkBufSlice&, const VkBufSlice&,
                    const VkBufSlice&, const VkBufSlice&, const Q4VkRotG4Layer& rotg4,
                    const VkBufSlice&, const VkBufSlice&,
                    const VkBufSlice& idx_tail_k, const VkBufSlice& idx_tail_pos0, const VkBufSlice& idx_tail_len,
                    const VkBufSlice&, const VkBufSlice&, const VkBufSlice&, int) {
  ++g_mock.qsa_prep_calls;
  if (rotg4.enabled && rotg4.rtag.mapped()) {
    auto* rt = static_cast<int32_t*>(rotg4.rtag.mapped());
    for (int t = 0; t < T; ++t) {
      rt[(pos0 + t) & Q4VkRotG4Layer::kRingMask] = pos0 + t + 1;
    }
  }
  if (auto* tl = static_cast<int32_t*>(idx_tail_len.mapped())) *tl = (pos0 + T) & 3;
  if (auto* tp = static_cast<int32_t*>(idx_tail_pos0.mapped())) *tp = (pos0 + T) & ~3;
  if (auto* tk = static_cast<float*>(idx_tail_k.mapped())) tk[0] = static_cast<float>(pos0 + T);
}

void q4_vk_qsa_index_select(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                            const VkBufSlice&, const VkBufSlice&, const VkBufSlice&,
                            int, int, int, const VkBufSlice&, const VkBufSlice&) {}

void q4_vk_qsa_attn(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                    const VkBufSlice&, const VkBufSlice&,
                    const VkBufSlice&, const VkBufSlice&, const Q4VkRotG4Layer&,
                    const VkBufSlice&, bool, int, int, int,
                    const VkBufSlice&, const VkBufSlice&, const VkBufSlice&,
                    const VkBufSlice&) {}

void q4_vk_qsa_verify_snap(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                           const Q4VkRotG4Layer&, const Q4VkQsaVerifyBufs&, int) {
  ++g_mock.qsa_verify_snap_calls;
}

void q4_vk_qsa_verify_restore(yskn_vk::rt::CommandBatch&, yskn_vk::rt::PipelineSet&,
                              const Q4VkRotG4Layer&, const VkBufSlice&, const VkBufSlice&, const VkBufSlice&,
                              const Q4VkQsaVerifyBufs&, int, int) {
  ++g_mock.qsa_verify_restore_calls;
}

// ---- Module 3 Mocks ----

struct Q4VkDFlash2::Impl {
  int kv_pos = 0;
  std::array<int, kDFlashLayers> tap_ids{0, 1, 2, 3, 3};
  std::vector<uint8_t> kv_data;
};

Q4VkDFlash2::Q4VkDFlash2(yskn_vk::rt::Context&, yskn_vk::rt::PipelineSet&, yskn_vk::rt::Transfer&)
    : impl_(std::make_unique<Impl>()) {}
Q4VkDFlash2::~Q4VkDFlash2() = default;

void Q4VkDFlash2::init(const std::string&, const Q4VkWeight&, int) {
  impl_->kv_data.assign(kv_snapshot_bytes(), 0u);
}
void Q4VkDFlash2::reset(yskn_vk::rt::CommandBatch&) {
  impl_->kv_pos = 0;
  std::fill(impl_->kv_data.begin(), impl_->kv_data.end(), uint8_t(0));
}
void Q4VkDFlash2::save_kv_snapshot(void* dst_host) const {
  if (dst_host && !impl_->kv_data.empty()) {
    std::memcpy(dst_host, impl_->kv_data.data(), impl_->kv_data.size());
  }
}
void Q4VkDFlash2::restore_kv_snapshot(const void* src_host, int saved_kv_pos) {
  if (src_host && !impl_->kv_data.empty()) {
    std::memcpy(impl_->kv_data.data(), src_host, impl_->kv_data.size());
  }
  impl_->kv_pos = saved_kv_pos;
}
int Q4VkDFlash2::tap_slot(int layer) const noexcept {
  for (int i = 0; i < kDFlashLayers; ++i) {
    if (impl_->tap_ids[static_cast<size_t>(i)] == layer) return i;
  }
  return -1;
}
void Q4VkDFlash2::capture_tap(yskn_vk::rt::CommandBatch&, int, const VkBufSlice&, int, int) {}
void Q4VkDFlash2::capture_tap_1stream(yskn_vk::rt::CommandBatch&, int, const VkBufSlice&, int, int) {}
void Q4VkDFlash2::commit_kv(yskn_vk::rt::CommandBatch&, int n_accept, int pos0) {
  ++g_mock.dflash_commit_calls;
  if (pos0 >= 0) impl_->kv_pos = pos0 + n_accept;
  else impl_->kv_pos += n_accept;
  if (!impl_->kv_data.empty()) impl_->kv_data[0] = static_cast<uint8_t>(impl_->kv_pos & 0xFF);
}
void Q4VkDFlash2::draft_block(yskn_vk::rt::CommandBatch&, int32_t prev_tok, int /*pos*/, int32_t out_toks[7],
                              const Q4VkWeight& lm_head, const VkBufSlice&, bool) {
  ++g_mock.dflash_draft_calls;
  const int V = lm_head.rows;
  // Predict matching target token for slot 0..1, then diverge at slot 2 when next_draft_offset == 0.
  int32_t cur = prev_tok;
  for (int k = 0; k < kDFlashNumDraft; ++k) {
    float f = static_cast<float>(cur + 1);
    uint32_t st = 0;
    std::memcpy(&st, &f, sizeof(uint32_t));
    int32_t pred = mock_predict_from_state(st, V);
    if (k >= 2) pred = (pred + g_mock.next_draft_offset) % V;
    out_toks[k] = pred;
    cur = pred;
  }
}
int Q4VkDFlash2::kv_pos() const noexcept { return impl_->kv_pos; }
void Q4VkDFlash2::set_kv_pos(int new_pos) noexcept { impl_->kv_pos = new_pos; }
size_t Q4VkDFlash2::vram_bytes() const noexcept { return 1024u * 1024u; }
const std::array<int, kDFlashLayers>& Q4VkDFlash2::target_layer_ids() const noexcept { return impl_->tap_ids; }
int Q4VkDFlash2::block_size() const noexcept { return kDFlashBlockSize; }
int Q4VkDFlash2::mask_token_id() const noexcept { return 0; }

struct Q4VkSteerEngine::Impl {
  int count = 0;
  mutable uint64_t fired = 0;
  mutable uint64_t total = 0;
};
Q4VkSteerEngine::Q4VkSteerEngine(yskn_vk::rt::Context&, yskn_vk::rt::PipelineSet&, yskn_vk::rt::Transfer&)
    : impl_(std::make_unique<Impl>()) {}
Q4VkSteerEngine::~Q4VkSteerEngine() = default;
void Q4VkSteerEngine::clear() noexcept {
  impl_->count = 0;
  impl_->fired = 0;
  impl_->total = 0;
}
void Q4VkSteerEngine::add_spec(const std::string& raw_spec, int, int) {
  if (raw_spec.find("bad_spec") != std::string::npos) {
    throw std::runtime_error("Invalid steer spec");
  }
  ++impl_->count;
}
bool Q4VkSteerEngine::has_any() const noexcept { return impl_->count > 0; }
bool Q4VkSteerEngine::has_attn(int layer) const noexcept { return impl_->count > 0 && layer == 0; }
bool Q4VkSteerEngine::has_ffn(int layer) const noexcept { return impl_->count > 0 && layer == 0; }
int Q4VkSteerEngine::count() const noexcept { return impl_->count; }
size_t Q4VkSteerEngine::vram_bytes() const noexcept { return static_cast<size_t>(impl_->count) * 4096u; }
uint64_t Q4VkSteerEngine::steer_hash() const noexcept {
  return impl_->count > 0 ? (0xA5A5A5A500000000ULL | static_cast<uint64_t>(impl_->count)) : 0ULL;
}
void Q4VkSteerEngine::apply_attn(yskn_vk::rt::CommandBatch&, int, const VkBufSlice& y_inout, int T) const {
  ++g_mock.steer_attn_calls;
  impl_->total += static_cast<uint64_t>(T);
  impl_->fired += static_cast<uint64_t>(T);
  if (auto* yp = static_cast<float*>(y_inout.mapped())) {
    for (int t = 0; t < T; ++t) yp[static_cast<size_t>(t) * kH] += 0.25f;
  }
}
void Q4VkSteerEngine::apply_ffn(yskn_vk::rt::CommandBatch&, int, const VkBufSlice& y_inout, int T) const {
  ++g_mock.steer_ffn_calls;
  impl_->total += static_cast<uint64_t>(T);
  if (auto* yp = static_cast<float*>(y_inout.mapped())) {
    for (int t = 0; t < T; ++t) yp[static_cast<size_t>(t) * kH] += 0.5f;
  }
}
void Q4VkSteerEngine::get_cast_stats(uint64_t* out_fired, uint64_t* out_total) const {
  if (out_fired) *out_fired = impl_->fired;
  if (out_total) *out_total = impl_->total;
}
void Q4VkSteerEngine::reset_cast_stats() {
  impl_->fired = 0;
  impl_->total = 0;
}

struct Q4VkLoopEngine::Impl {
  bool on = false;
  yskn_q4::Q4LoopConfig cfg{};
  int32_t think_state = 0;
};
Q4VkLoopEngine::Q4VkLoopEngine(yskn_vk::rt::Context&, yskn_vk::rt::PipelineSet&, yskn_vk::rt::Transfer&)
    : impl_(std::make_unique<Impl>()) {}
Q4VkLoopEngine::~Q4VkLoopEngine() = default;
void Q4VkLoopEngine::load(const yskn_q4::Q4LoopLoadOptions& opt, int) {
  if (opt.ckpt_path == "mock_loop") {
    impl_->on = true;
    impl_->cfg.core_start = 2;
    impl_->cfg.core_end = 4;
    impl_->cfg.num_passes = 3;
    impl_->cfg.cd_omega = 0.0f;
    impl_->cfg.cd_ref_first = true;
    impl_->cfg.mixer_mask = (1ull << 3);
  }
}
void Q4VkLoopEngine::unload() noexcept { impl_->on = false; }
bool Q4VkLoopEngine::on() const noexcept { return impl_->on; }
const yskn_q4::Q4LoopConfig& Q4VkLoopEngine::config() const noexcept { return impl_->cfg; }
void Q4VkLoopEngine::set_omega(float omega) { impl_->cfg.cd_omega = omega; }
size_t Q4VkLoopEngine::adapter_bytes() const noexcept { return impl_->on ? 65536u : 0u; }
size_t Q4VkLoopEngine::scratch_bytes() const noexcept { return impl_->on ? 65536u : 0u; }
bool Q4VkLoopEngine::has_mixer(int lid) const noexcept {
  return impl_->on && lid >= 0 && lid < 64 && ((impl_->cfg.mixer_mask >> lid) & 1ull) != 0ull;
}
void Q4VkLoopEngine::reset_state(yskn_vk::rt::CommandBatch&) { impl_->think_state = 0; }
int32_t Q4VkLoopEngine::get_think_state() const { return impl_->think_state; }
void Q4VkLoopEngine::set_think_state(int32_t state) { impl_->think_state = state; }
void Q4VkLoopEngine::save_anchor(yskn_vk::rt::CommandBatch&, const VkBufSlice&, int) {}
void Q4VkLoopEngine::save_m0(yskn_vk::rt::CommandBatch&, const VkBufSlice&, int) {}
void Q4VkLoopEngine::save_m_prev(yskn_vk::rt::CommandBatch&, const VkBufSlice&, int) {}
void Q4VkLoopEngine::save_m_penult(yskn_vk::rt::CommandBatch&, const VkBufSlice&, int) {}
void Q4VkLoopEngine::workspace_entry(yskn_vk::rt::CommandBatch&, int, const VkBufSlice&, const VkBufSlice&,
                                     const VkBufSlice&, const VkBufSlice&, int) {
  ++g_mock.loop_ws_calls;
}
void Q4VkLoopEngine::cross_mixer(yskn_vk::rt::CommandBatch&, int, int, const VkBufSlice&, const VkBufSlice&, int) {
  ++g_mock.loop_mixer_calls;
}
void Q4VkLoopEngine::update_think_mask(yskn_vk::rt::CommandBatch&, const VkBufSlice&, int, bool commit_now) {
  if (commit_now) impl_->think_state = 1;
}
void Q4VkLoopEngine::commit_think_mask(yskn_vk::rt::CommandBatch&, int) {
  ++g_mock.loop_think_commit_calls;
  impl_->think_state = 1;
}
void Q4VkLoopEngine::apply_cd_hidden(yskn_vk::rt::CommandBatch&, const VkBufSlice&, int) {
  ++g_mock.loop_cd_calls;
}

}  // namespace yskn_q4_vk

// ===================================================================================================================
// Module 4 Unit Tests
// ===================================================================================================================

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
      std::exit(1);                                                                      \
    }                                                                                    \
  } while (0)

namespace {

void test_all_abi_symbols_and_build_info() {
  // Compile-time + link-time verification that every `YSKN_Q4_API` symbol exists with exact C99 types.
  const void* syms[] = {
      reinterpret_cast<const void*>(&yskn_q4_create),
      reinterpret_cast<const void*>(&yskn_q4_free),
      reinterpret_cast<const void*>(&yskn_q4_reset),
      reinterpret_cast<const void*>(&yskn_q4_prefill),
      reinterpret_cast<const void*>(&yskn_q4_prefill_hidden),
      reinterpret_cast<const void*>(&yskn_qwen4_prefill_pointer),
      reinterpret_cast<const void*>(&yskn_q4_step),
      reinterpret_cast<const void*>(&yskn_q4_step_draft),
      reinterpret_cast<const void*>(&yskn_q4_get_logits),
      reinterpret_cast<const void*>(&yskn_q4_selfcheck),
      reinterpret_cast<const void*>(&yskn_q4_kv_bytes_per_tok),
      reinterpret_cast<const void*>(&yskn_q4_ple_mode),
      reinterpret_cast<const void*>(&yskn_q4_position),
      reinterpret_cast<const void*>(&yskn_q4_vocab_size),
      reinterpret_cast<const void*>(&yskn_q4_info_get),
      reinterpret_cast<const void*>(&yskn_q4_cancel),
      reinterpret_cast<const void*>(&yskn_q4_truncate),
      reinterpret_cast<const void*>(&yskn_q4_set_sampling),
      reinterpret_cast<const void*>(&yskn_q4_last_error),
      reinterpret_cast<const void*>(&yskn_q4_build_info),
      reinterpret_cast<const void*>(&yskn_q4_load_vision),
      reinterpret_cast<const void*>(&yskn_q4_unload_vision),
      reinterpret_cast<const void*>(&yskn_q4_vision_loaded),
      reinterpret_cast<const void*>(&yskn_q4_vision_vram_bytes),
      reinterpret_cast<const void*>(&yskn_q4_encode_image_patches),
      reinterpret_cast<const void*>(&yskn_q4_encode_rgb_u8),
      reinterpret_cast<const void*>(&yskn_q4_prefill_multimodal),
      reinterpret_cast<const void*>(&yskn_q4_loop_info),
      reinterpret_cast<const void*>(&yskn_q4_set_loop_omega),
      reinterpret_cast<const void*>(&yskn_q4_add_steer),
      reinterpret_cast<const void*>(&yskn_q4_clear_steer),
      reinterpret_cast<const void*>(&yskn_q4_steer_count),
      reinterpret_cast<const void*>(&yskn_q4_steer_stats),
      reinterpret_cast<const void*>(&yskn_q4_steer_reset_stats),
      reinterpret_cast<const void*>(&yskn_q4_steer_test_apply),
      reinterpret_cast<const void*>(&yskn_q4_set_suppress),
      reinterpret_cast<const void*>(&yskn_q4_verify_nll),
      reinterpret_cast<const void*>(&yskn_q4_verify_batch_logits),
      reinterpret_cast<const void*>(&yskn_q4_state_version),
      reinterpret_cast<const void*>(&yskn_q4_state_bytes),
      reinterpret_cast<const void*>(&yskn_q4_state_save),
      reinterpret_cast<const void*>(&yskn_q4_state_restore),
      reinterpret_cast<const void*>(&yskn_q4_host_pinned),
      reinterpret_cast<const void*>(&yskn_q4_host_pinned_free),
  };
  for (const void* sym : syms) CHECK(sym != nullptr);
  CHECK(yskn_q4_state_version() == 3);

  const std::string bi = yskn_q4_build_info();
  CHECK(bi == yskn_q4_vk::kQ4VkBuildInfo);
  CHECK(bi.find("backend=vulkan") != std::string::npos);
  CHECK(bi.find("driver=honeykrisp") != std::string::npos);
  CHECK(bi.find("vision=1") != std::string::npos);
  CHECK(bi.find("spec_sample=1") != std::string::npos);
  CHECK(bi.find("suppress=1") != std::string::npos);
  CHECK(bi.find("steer=1") != std::string::npos);
  CHECK(bi.find("cast=1") != std::string::npos);
  CHECK(bi.find("loop_q4=1") != std::string::npos);
  CHECK(bi.find("prefill_hidden=1") != std::string::npos);
  CHECK(bi.find("prefill_pointer=1") != std::string::npos);

  // NULL handle defaults
  CHECK(yskn_q4_kv_bytes_per_tok(nullptr) == YSKN_Q4_ROTG4_TOTAL_BYTES);
  CHECK(yskn_q4_vocab_size(nullptr) == YSKN_Q4_VOCAB_SIZE);
  CHECK(yskn_q4_position(nullptr) == 0);
  CHECK(yskn_q4_vision_loaded(nullptr) == 0);
  CHECK(yskn_q4_vision_vram_bytes(nullptr) == 0u);
  yskn_q4_free(nullptr);

  // Invalid create params
  CHECK(yskn_q4_create(nullptr) == nullptr);
  CHECK(std::strlen(yskn_q4_last_error()) > 0);
  yskn_q4_create_params bad{};
  bad.struct_size = sizeof(bad);
  bad.yq4_path = "missing_model.yskn";
  bad.ple_path = "mock.ple4";
  CHECK(yskn_q4_create(&bad) == nullptr);
  CHECK(std::string(yskn_q4_last_error()).find("Cannot open file") != std::string::npos);
}

void test_hybrid_spec_controller() {
  yskn_q4::HybridSpecController hc;
  hc.configure(/*enabled=*/true, /*min_cand=*/3, /*min_ngram=*/3, /*debug_log=*/false, /*min_hist=*/8);
  const int32_t seq[16] = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 10, 11, 12, 13, 14, 15};
  hc.append_tokens(seq, 12);  // ends with 10, 11
  int32_t cands[7] = {};
  yskn_q4::HybridProposal prop{};
  // Query suffix [10, 11, 12] -> matches pos 2 (10, 11, 12) -> continues with 13, 14, 15, 16, 17, 18, 19!
  CHECK(hc.try_propose(12, 7, cands, prop));
  CHECK(prop.used_lookup);
  CHECK(prop.match_n == 3);
  CHECK(prop.n_cand == 7);
  CHECK(cands[0] == 13 && cands[1] == 14 && cands[2] == 15);
  hc.observe_lookup_result(prop, 7, 7);
  CHECK(hc.stats().lookup_accepted_toks == 7u);
  hc.truncate(5);
  CHECK(hc.history_size() == 5);
}

void test_core_engine_state_suppress_spec_steer_multimodal() {
  unsetenv("YSKN_Q4_LOOP_ADAPTER");
  unsetenv("YSKN_LOOP_ADAPTER");
  unsetenv("YSKN_Q4_MAX_DRAFT");
  g_mock = MockTelemetry{};

  yskn_q4_create_params p{};
  p.struct_size = sizeof(p);
  p.yq4_path = "mock.yskn";
  p.ple_path = "mock.ple4";
  p.draft_path = "mock_dflash2.yskn";
  p.max_ctx = 128;
  p.device = 0;
  p.kv_mode = YSKN_Q4_KV_ROTG4;
  p.ple_mode = YSKN_Q4_PLE_AUTO;
  p.draft_mode = YSKN_Q4_DRAFT_DFLASH2;
  p.use_graph = 1;

  yskn_q4_engine* e = yskn_q4_create(&p);
  CHECK(e != nullptr);

  // 1. Info & geometry
  yskn_q4_info info{};
  info.struct_size = sizeof(info);
  CHECK(yskn_q4_info_get(e, &info) == YSKN_Q4_OK);
  CHECK(info.abi_version == YSKN_Q4_ABI_VERSION);
  CHECK(info.vocab_size == g_mock.mock_vocab);
  CHECK(info.hidden_size == yskn_q4_vk::kH);
  CHECK(info.num_layers == g_mock.mock_layers);
  CHECK(info.max_ctx == 128);
  CHECK(info.kv_mode == YSKN_Q4_KV_ROTG4);
  CHECK(info.ple_mode == YSKN_Q4_PLE_Q4_PINNED);
  CHECK(info.draft_mode == YSKN_Q4_DRAFT_DFLASH2);
  CHECK(info.draft_block_size == 8);
  CHECK(info.vram_bytes > 0);
  CHECK(info.host_ple_bytes > 0);
  CHECK(yskn_q4_ple_mode(e) == YSKN_Q4_PLE_Q4_PINNED);
  CHECK(yskn_q4_kv_bytes_per_tok(e) == 576LL);  // 1 QSA layer * 576 B/tok

  // 2. Multi-chunk prefill (> kTmax=64) exercises chunking + GDN chunk32 WY
  std::vector<int32_t> long_prompt(70);
  for (int i = 0; i < 70; ++i) long_prompt[static_cast<size_t>(i)] = (i * 5 + 3) % g_mock.mock_vocab;
  // Reject malformed requests before any chunk runs. The small mock model
  // also lacks the ten QSA layers required for an otherwise valid request.
  const int32_t spans[] = {1, 3, 62, 66, 66, 70};
  const int32_t overlap[] = {1, 3, 62, 66, 65, 69};
  float scores[160 * 2 * 4 * 2] = {};
  CHECK(yskn_qwen4_prefill_pointer(e, long_prompt.data(), 70, spans, 3, scores, 2559) == YSKN_Q4_ERR_INVALID_ARG);
  CHECK(std::strstr(yskn_q4_last_error(), "buffer too small"));
  CHECK(yskn_qwen4_prefill_pointer(e, long_prompt.data(), 70, overlap, 3, scores, 2560) == YSKN_Q4_ERR_INVALID_ARG);
  CHECK(std::strstr(yskn_q4_last_error(), "ordered"));
  CHECK(yskn_qwen4_prefill_pointer(e, long_prompt.data(), 70, spans, 3, scores, 2560) == YSKN_Q4_ERR_INVALID_ARG);
  CHECK(std::strstr(yskn_q4_last_error(), "ten full-attention layers"));
  CHECK(yskn_q4_position(e) == 0);
  int32_t next_tok = -1;
  CHECK(yskn_q4_prefill(e, long_prompt.data(), 70, &next_tok) == YSKN_Q4_OK);
  CHECK(yskn_q4_position(e) == 70);
  CHECK(next_tok >= 0 && next_tok < g_mock.mock_vocab);
  CHECK(g_mock.gdn_wy_calls > 0);
  CHECK(g_mock.ple_gather_calls >= 2);

  // 3. Internal C++ EngineQwen4Vk state snapshot / branching restore / kv_prefix_hash guard
  const int32_t prefix[5] = {10, 20, 30, 40, 50};
  {
    yskn_q4_vk::EngineQwen4Vk ce1("mock.yskn", "mock.ple4", 128, true, "mock_dflash2.yskn", YSKN_Q4_PLE_AUTO, 0);
    ce1.prefill({prefix, prefix + 5});
    std::vector<float> lp1;
    ce1.get_logits(lp1);
    auto csnap = ce1.save_state();
    CHECK(csnap != nullptr && csnap->pos == 5 && csnap->host_bytes > 1024u * 1024u);
    const int32_t suf_a[2] = {60, 61};
    const int32_t suf_b[2] = {70, 71};
    const int32_t ta1 = ce1.prefill({suf_a, suf_a + 2});
    std::vector<float> la1;
    ce1.get_logits(la1);
    ce1.restore_state(*csnap);
    CHECK(ce1.position() == 5);
    ce1.prefill({suf_b, suf_b + 2});
    ce1.restore_state(*csnap);
    const int32_t ta2 = ce1.prefill({suf_a, suf_a + 2});
    CHECK(ta1 == ta2);
    std::vector<float> la2;
    ce1.get_logits(la2);
    CHECK(la1 == la2);
    yskn_q4_vk::EngineQwen4Vk ce2("mock.yskn", "mock.ple4", 128, true, "mock_dflash2.yskn", YSKN_Q4_PLE_AUTO, 0);
    bool cross_rejected = false;
    try { ce2.restore_state(*csnap); } catch (const std::invalid_argument&) { cross_rejected = true; }
    CHECK(cross_rejected);
    ce1.reset();
    bool stale_rejected = false;
    try { ce1.restore_state(*csnap); } catch (const std::invalid_argument&) { stale_rejected = true; }
    CHECK(stale_rejected);
  }
  CHECK(yskn_q4_reset(e) == YSKN_Q4_OK);
  CHECK(yskn_q4_position(e) == 0);

  // prefill_hidden: argument checks, then the same next token as prefill and one hidden row per token.
  int32_t plain_tok = -1;
  CHECK(yskn_q4_prefill(e, prefix, 5, &plain_tok) == YSKN_Q4_OK);
  CHECK(yskn_q4_reset(e) == YSKN_Q4_OK);
  std::vector<float> hidden(static_cast<size_t>(5) * yskn_q4_vk::kH, -1.0f);
  const int64_t hidden_cap = static_cast<int64_t>(hidden.size());
  int32_t hidden_tok = -1;
  CHECK(yskn_q4_prefill_hidden(nullptr, prefix, 5, hidden.data(), hidden_cap, &hidden_tok) == YSKN_Q4_ERR_INVALID_ARG);
  CHECK(yskn_q4_prefill_hidden(e, prefix, 5, hidden.data(), hidden_cap - 1, &hidden_tok) == YSKN_Q4_ERR_INVALID_ARG);
  CHECK(yskn_q4_prefill_hidden(e, prefix, 5, hidden.data(), hidden_cap, &hidden_tok) == YSKN_Q4_OK);
  CHECK(hidden_tok == plain_tok);
  CHECK(yskn_q4_position(e) == 5);
  for (int t = 0; t < 5; ++t) CHECK(hidden[static_cast<size_t>(t) * yskn_q4_vk::kH] != -1.0f);
  CHECK(yskn_q4_reset(e) == YSKN_Q4_OK);

  // 4. Token suppression
  int32_t unmasked_tok = -1;
  CHECK(yskn_q4_prefill(e, prefix, 5, &unmasked_tok) == YSKN_Q4_OK);
  const int32_t bad_id = 999999;
  CHECK(yskn_q4_set_suppress(e, &bad_id, 1) == YSKN_Q4_ERR_INVALID_ARG);
  CHECK(yskn_q4_set_suppress(e, &unmasked_tok, 1) == YSKN_Q4_OK);
  CHECK(yskn_q4_reset(e) == YSKN_Q4_OK);
  int32_t masked_tok = -1;
  CHECK(yskn_q4_prefill(e, prefix, 5, &masked_tok) == YSKN_Q4_OK);
  CHECK(masked_tok != unmasked_tok);
  std::vector<float> masked_logits(static_cast<size_t>(g_mock.mock_vocab));
  CHECK(yskn_q4_get_logits(e, masked_logits.data(), g_mock.mock_vocab) == YSKN_Q4_OK);
  CHECK(std::isinf(masked_logits[static_cast<size_t>(unmasked_tok)]) &&
        masked_logits[static_cast<size_t>(unmasked_tok)] < 0.0f);
  // Bug C-5 regression check: clearing suppress restores finite raw logits without re-running forward!
  CHECK(yskn_q4_set_suppress(e, nullptr, 0) == YSKN_Q4_OK);  // clear
  std::vector<float> restored_raw_logits(static_cast<size_t>(g_mock.mock_vocab));
  CHECK(yskn_q4_get_logits(e, restored_raw_logits.data(), g_mock.mock_vocab) == YSKN_Q4_OK);
  CHECK(std::isfinite(restored_raw_logits[static_cast<size_t>(unmasked_tok)]));

  // ConvCache v3 C API (`yskn_q4_state_*` & `yskn_q4_host_pinned*`) + Bug C-1 steer_hash rejection
  {
    uint64_t sb = 0;
    CHECK(yskn_q4_state_bytes(e, &sb) == YSKN_Q4_OK && sb > sizeof(yskn_q4::Q4StateHeader));
    void* pin = nullptr;
    CHECK(yskn_q4_host_pinned(sb, &pin) == YSKN_Q4_OK && pin != nullptr);
    uint64_t written = 0;
    CHECK(yskn_q4_state_save(e, pin, sb, &written) == YSKN_Q4_OK && written == sb);
    int32_t adv_tok = -1;
    CHECK(yskn_q4_step(e, masked_tok, 1, &adv_tok) == YSKN_Q4_OK);
    CHECK(yskn_q4_position(e) == 6);
    // Changing steering invalidates saved state (YSKN_Q4_ERR_FORMAT)
    CHECK(yskn_q4_add_steer(e, "pack1.steer.safetensors:scale=1.0") == YSKN_Q4_OK);
    CHECK(yskn_q4_state_restore(e, pin, written) == YSKN_Q4_ERR_FORMAT);
    CHECK(yskn_q4_clear_steer(e) == YSKN_Q4_OK);
    // Matching steering restores cleanly back to pos == 5
    CHECK(yskn_q4_state_restore(e, pin, written) == YSKN_Q4_OK);
    CHECK(yskn_q4_position(e) == 5);
    CHECK(yskn_q4_host_pinned_free(pin) == YSKN_Q4_OK);
  }

  // 5. Speculative step_draft (greedy + stop_ids + stochastic spec_sample determinism)
  int32_t out_toks[8] = {};
  yskn_q4_draft_out dout{};
  g_mock.next_draft_offset = 1;  // slots 0,1 accept; slot 2 diverges -> 3 emitted, 2 accepted
  const int pos_before = yskn_q4_position(e);
  CHECK(yskn_q4_step_draft(e, masked_tok, 7, nullptr, 0, out_toks, 8, &dout) == YSKN_Q4_OK);
  CHECK(dout.n_drafted == 7);
  CHECK(dout.n_accepted == 2);
  CHECK(dout.n_tokens == 3);
  CHECK(dout.stopped == 0);
  CHECK(yskn_q4_position(e) == pos_before + dout.n_tokens);
  CHECK(g_mock.dflash_draft_calls >= 1);
  CHECK(g_mock.gdn_commit_calls >= 1);
  CHECK(g_mock.qsa_verify_snap_calls >= 1);
  CHECK(g_mock.qsa_verify_restore_calls >= 1);
  CHECK(g_mock.ple_commit_calls >= 1);

  // Stop-token halts emission cleanly
  const int32_t stop_tok = out_toks[0];
  CHECK(yskn_q4_reset(e) == YSKN_Q4_OK);
  CHECK(yskn_q4_prefill(e, prefix, 5, &unmasked_tok) == YSKN_Q4_OK);
  CHECK(yskn_q4_step_draft(e, masked_tok, 7, &stop_tok, 1, out_toks, 8, &dout) == YSKN_Q4_OK);
  CHECK(dout.stopped == 1);
  CHECK(dout.n_tokens == 1);
  CHECK(out_toks[0] == stop_tok);

  // Stochastic spec_sample determinism (same seed -> identical outputs)
  int32_t samp1[8] = {}, samp2[8] = {};
  yskn_q4_draft_out sd1{}, sd2{};
  CHECK(yskn_q4_set_sampling(e, 0.7f, 0.9f, 16, 0.05f, 12345ULL) == YSKN_Q4_OK);
  CHECK(yskn_q4_reset(e) == YSKN_Q4_OK);
  CHECK(yskn_q4_prefill(e, prefix, 5, &unmasked_tok) == YSKN_Q4_OK);
  CHECK(yskn_q4_step_draft(e, unmasked_tok, 7, nullptr, 0, samp1, 8, &sd1) == YSKN_Q4_OK);

  CHECK(yskn_q4_set_sampling(e, 0.7f, 0.9f, 16, 0.05f, 12345ULL) == YSKN_Q4_OK);
  CHECK(yskn_q4_reset(e) == YSKN_Q4_OK);
  CHECK(yskn_q4_prefill(e, prefix, 5, &unmasked_tok) == YSKN_Q4_OK);
  CHECK(yskn_q4_step_draft(e, unmasked_tok, 7, nullptr, 0, samp2, 8, &sd2) == YSKN_Q4_OK);
  CHECK(sd1.n_tokens == sd2.n_tokens && sd1.n_accepted == sd2.n_accepted);
  for (int i = 0; i < sd1.n_tokens; ++i) CHECK(samp1[i] == samp2[i]);
  CHECK(yskn_q4_set_sampling(e, 0.0f, 1.0f, 0, 0.0f, 0ULL) == YSKN_Q4_OK);

  // 6. Cancel & truncate
  CHECK(yskn_q4_cancel(e) == YSKN_Q4_OK);
  CHECK(yskn_q4_step_draft(e, unmasked_tok, 7, nullptr, 0, out_toks, 8, &dout) == YSKN_Q4_ERR_CANCELLED);
  const int cur_pos = yskn_q4_position(e);
  CHECK(yskn_q4_truncate(e, cur_pos) == YSKN_Q4_OK);
  CHECK(yskn_q4_truncate(e, cur_pos - 1) == YSKN_Q4_ERR_UNSUPPORTED);
  CHECK(yskn_q4_truncate(e, -1) == YSKN_Q4_ERR_INVALID_ARG);
  CHECK(yskn_q4_truncate(e, 0) == YSKN_Q4_OK);
  CHECK(yskn_q4_position(e) == 0);

  // 7. Steer
  CHECK(yskn_q4_steer_count(e) == 0);
  CHECK(yskn_q4_add_steer(e, "pack1.steer.safetensors:scale=1.0") == YSKN_Q4_OK);
  CHECK(yskn_q4_add_steer(e, "pack2.steer.safetensors:scale=0.5") == YSKN_Q4_OK);
  CHECK(yskn_q4_steer_count(e) == 2);
  CHECK(yskn_q4_step(e, 12, 1, &next_tok) == YSKN_Q4_OK);
  CHECK(g_mock.steer_attn_calls > 0 && g_mock.steer_ffn_calls > 0);
  CHECK(yskn_q4_clear_steer(e) == YSKN_Q4_OK);
  CHECK(yskn_q4_steer_count(e) == 0);
  CHECK(yskn_q4_add_steer(e, "pack_cast.steer.safetensors:alpha=0.5,tau_shift=-0.1") == YSKN_Q4_OK);
  CHECK(yskn_q4_step(e, 12, 1, &next_tok) == YSKN_Q4_OK);
  uint64_t sf = 999, st_cnt = 999;
  CHECK(yskn_q4_steer_stats(e, &sf, &st_cnt) == YSKN_Q4_OK);
  CHECK(st_cnt > 0 && sf > 0);
  CHECK(yskn_q4_steer_reset_stats(e) == YSKN_Q4_OK);
  CHECK(yskn_q4_steer_stats(e, &sf, &st_cnt) == YSKN_Q4_OK);
  CHECK(sf == 0 && st_cnt == 0);
  CHECK(yskn_q4_clear_steer(e) == YSKN_Q4_OK);
  CHECK(yskn_q4_steer_count(e) == 0);
  std::vector<float> ta_y(static_cast<size_t>(2) * yskn_q4_vk::kH, 1.0f);
  const char* ta_specs[1] = {"pack_cast.steer.safetensors:alpha=0.5"};
  uint64_t ta_f = 0, ta_t = 0;
  CHECK(yskn_q4_steer_test_apply(ta_specs, 1, 0, 0, 2, yskn_q4_vk::kH, 4, ta_y.data(), &ta_f, &ta_t) == YSKN_Q4_OK);
  CHECK(ta_f == 2 && ta_t == 2);

  // 8. Loop inactive checks
  int32_t l_passes = -1;
  float l_omega = -1.0f;
  CHECK(yskn_q4_loop_info(e, &l_passes, &l_omega) == YSKN_Q4_OK);
  CHECK(l_passes == 1 && l_omega == 0.0f);
  CHECK(yskn_q4_set_loop_omega(e, 0.0f) == YSKN_Q4_OK);
  CHECK(yskn_q4_set_loop_omega(e, 0.15f) == YSKN_Q4_ERR_UNSUPPORTED);
  CHECK(yskn_q4_set_loop_omega(e, std::numeric_limits<float>::quiet_NaN()) == YSKN_Q4_ERR_INVALID_ARG);

  // 9. Native Vulkan Vision Tower ABI checks & 3D MRoPE multimodal prefill
  CHECK(yskn_q4_vision_loaded(e) == 0);
  CHECK(yskn_q4_vision_vram_bytes(e) == 0u);
  CHECK(yskn_q4_load_vision(e, "/nonexistent/missing_vision.yskn") == YSKN_Q4_ERR_IO);
  CHECK(yskn_q4_vision_loaded(e) == 0);
  CHECK(yskn_q4_vision_vram_bytes(e) == 0u);
  CHECK(yskn_q4_unload_vision(e) == YSKN_Q4_OK);
  float dummy_patch[16] = {};
  uint8_t dummy_rgb[16] = {};
  uint16_t dummy_out[2048] = {};
  int32_t dummy_ntok = 0;
  // Encoding before load_vision fails cleanly (never succeeds silently); odd dims rejected with INVALID_ARG
  CHECK(yskn_q4_encode_image_patches(e, dummy_patch, 1, 2, 2, dummy_out, 1, &dummy_ntok) != YSKN_Q4_OK);
  CHECK(yskn_q4_encode_rgb_u8(e, dummy_rgb, 1, 32, 32, dummy_out, 1, &dummy_ntok) != YSKN_Q4_OK);
  CHECK(yskn_q4_encode_image_patches(e, nullptr, 1, 2, 2, dummy_out, 1, &dummy_ntok) == YSKN_Q4_ERR_INVALID_ARG);
  CHECK(yskn_q4_encode_rgb_u8(e, nullptr, 1, 32, 32, dummy_out, 1, &dummy_ntok) == YSKN_Q4_ERR_INVALID_ARG);

  // Multimodal prefill with 1 image (1x4x4 -> 4 merged tokens of <|image_pad|>=248056)
  CHECK(yskn_q4_reset(e) == YSKN_Q4_OK);
  const int32_t mm_ids[6] = {10, 248056, 248056, 248056, 248056, 11};
  const int32_t img_grid[3] = {1, 4, 4};
  std::vector<uint16_t> vis_emb(4u * yskn_q4_vk::kH, yskn_q4_vk::q4_vk_f32_to_bf16(1.5f));
  // Malformed multimodal args rejected cleanly
  CHECK(yskn_q4_prefill_multimodal(e, mm_ids, 6, nullptr, 4, img_grid, 1, nullptr, 0, &next_tok) == YSKN_Q4_ERR_INVALID_ARG);
  CHECK(yskn_q4_prefill_multimodal(e, mm_ids, 6, vis_emb.data(), 4, nullptr, 1, nullptr, 0, &next_tok) == YSKN_Q4_ERR_INVALID_ARG);
  const int32_t bad_grid[3] = {1, 3, 4};
  CHECK(yskn_q4_prefill_multimodal(e, mm_ids, 6, vis_emb.data(), 4, bad_grid, 1, nullptr, 0, &next_tok) == YSKN_Q4_ERR_INVALID_ARG);
  CHECK(yskn_q4_prefill_multimodal(e, mm_ids, 6, vis_emb.data(), 4, img_grid, 1, nullptr, 0, &next_tok) == YSKN_Q4_OK);
  CHECK(yskn_q4_position(e) == 6);
  CHECK(g_mock.vision_inject_calls == 1);
  // state_save must refuse live multimodal state (even for 1-token image where rope_delta == 0)
  uint64_t sb_n = 0;
  CHECK(yskn_q4_state_bytes(e, &sb_n) == YSKN_Q4_OK);
  std::vector<uint8_t> sb_buf(static_cast<size_t>(sb_n));
  uint64_t sb_written = 0;
  CHECK(yskn_q4_state_save(e, sb_buf.data(), sb_buf.size(), &sb_written) == YSKN_Q4_ERR_INVALID_ARG);
  // Also test 1x2x2 image (rope_delta == 0) still refuses state_save
  CHECK(yskn_q4_reset(e) == YSKN_Q4_OK);
  const int32_t mm_ids_1[3] = {10, 248056, 11};
  const int32_t img_grid_1[3] = {1, 2, 2};
  CHECK(yskn_q4_prefill_multimodal(e, mm_ids_1, 3, vis_emb.data(), 1, img_grid_1, 1, nullptr, 0, &next_tok) == YSKN_Q4_OK);
  CHECK(yskn_q4_state_bytes(e, &sb_n) == YSKN_Q4_OK);
  sb_buf.resize(static_cast<size_t>(sb_n));
  CHECK(yskn_q4_state_save(e, sb_buf.data(), sb_buf.size(), &sb_written) == YSKN_Q4_ERR_INVALID_ARG);

  // 10. Selfcheck
  int32_t gen_ids[4] = {};
  yskn_q4_layer_checksum chks[8] = {};
  int32_t n_chks = 0;
  CHECK(yskn_q4_selfcheck(e, prefix, 5, 4, gen_ids, chks, 8, &n_chks) == YSKN_Q4_OK);
  CHECK(n_chks == 4);  // layers 0, 1, 2, 3
  for (int i = 0; i < n_chks; ++i) {
    CHECK(chks[i].layer == i);
    CHECK(std::isfinite(chks[i].rms));
  }

  yskn_q4_free(e);
}

void test_loop_active_and_max_draft_escape_hatch() {
  setenv("YSKN_Q4_LOOP_ADAPTER", "mock_loop", 1);
  setenv("YSKN_Q4_MAX_DRAFT", "0", 1);
  g_mock = MockTelemetry{};

  yskn_q4_create_params p{};
  p.struct_size = sizeof(p);
  p.yq4_path = "mock.yskn";
  p.ple_path = "mock.ple4";
  p.draft_path = "mock_dflash2.yskn";
  p.max_ctx = 64;
  p.kv_mode = YSKN_Q4_KV_ROTG4;
  p.draft_mode = YSKN_Q4_DRAFT_DFLASH2;

  yskn_q4_engine* e = yskn_q4_create(&p);
  CHECK(e != nullptr);

  int32_t passes = 0;
  float omega = -1.0f;
  CHECK(yskn_q4_loop_info(e, &passes, &omega) == YSKN_Q4_OK);
  CHECK(passes == 3 && omega == 0.0f);
  CHECK(yskn_q4_set_loop_omega(e, 0.15f) == YSKN_Q4_OK);
  CHECK(yskn_q4_loop_info(e, &passes, &omega) == YSKN_Q4_OK);
  CHECK(passes == 3 && std::fabs(omega - 0.15f) < 1e-6f);

  const int32_t prompt[3] = {5, 6, 7};
  int32_t nxt = -1;
  CHECK(yskn_q4_prefill(e, prompt, 3, &nxt) == YSKN_Q4_OK);
  CHECK(g_mock.loop_ws_calls == 2);     // 2 extra passes
  CHECK(g_mock.loop_mixer_calls == 2);  // mixer on layer 3 in both extra passes
  CHECK(g_mock.loop_cd_calls == 1);     // LoopCD applied once after extra passes


  // YSKN_Q4_MAX_DRAFT=0 forces clean 1-token fallback without calling DFlash2!
  int32_t out_toks[8] = {};
  yskn_q4_draft_out dout{};
  CHECK(yskn_q4_step_draft(e, nxt, 7, nullptr, 0, out_toks, 8, &dout) == YSKN_Q4_OK);
  CHECK(dout.n_tokens == 1 && dout.n_drafted == 0 && dout.n_accepted == 0);
  CHECK(g_mock.dflash_draft_calls == 0);

  yskn_q4_free(e);
  unsetenv("YSKN_Q4_LOOP_ADAPTER");
  unsetenv("YSKN_Q4_MAX_DRAFT");
}

}  // namespace

int main() {
  test_all_abi_symbols_and_build_info();
  test_hybrid_spec_controller();
  test_core_engine_state_suppress_spec_steer_multimodal();
  test_loop_active_and_max_draft_escape_hatch();
  std::printf("PASS test_engine_abi (all ABI exports, state_snap, kv_prefix_hash, HybridLookup, suppress, spec_sample, steer, loop, mrope3d, cancel)\n");
  return 0;
}
