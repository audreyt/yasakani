// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Native Vulkan Qwen4-35B-A3B Engine Orchestrator (`EngineQwen4Vk`) & Host State Snapshot (`Q4VkStateSnapshot`).
// Matches `src/qwen4/engine_qwen4.hpp` layer-for-layer with zero CUDA/HIP dependencies.
#pragma once

#ifndef YSKN_Q4_HYBRID_LOOKUP_ONLY
#define YSKN_Q4_HYBRID_LOOKUP_ONLY 1
#endif

#include "../qwen4/engine_qwen4.hpp"
#include "../qwen4/q4_state_blob.hpp"
#include "../qwen4/q4_vision.hpp"
#include "q4_vk_types.hpp"
#include "q4_vk_vision.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#if defined(_WIN32)
#include <malloc.h>
#endif
#include <memory>
#include <string>
#include <vector>

namespace yskn_q4_vk {

inline size_t q4_vk_align64(size_t v) noexcept {
  return (v + 63u) & ~size_t(63u);
}

inline uint8_t* q4_vk_aligned_alloc64(size_t bytes) noexcept {
  void* ptr = nullptr;
  const size_t sz = q4_vk_align64(std::max<size_t>(64u, bytes));
#if defined(_WIN32)
  ptr = _aligned_malloc(sz, 64u);
#else
  if (posix_memalign(&ptr, 64u, sz) != 0) {
    ptr = nullptr;
  }
#endif
  return static_cast<uint8_t*>(ptr);
}

inline void q4_vk_aligned_free64(void* ptr) noexcept {
  if (!ptr) return;
#if defined(_WIN32)
  _aligned_free(ptr);
#else
  std::free(ptr);
#endif
}

struct LayerChecksum {
  int layer = 0;
  float rms = 0.0f;
  float sum = 0.0f;
  float head4[4] = {};
};

struct SpecRoundResult {
  int n_tokens = 0;    // Total emitted tokens written to out_tokens (1..8)
  int n_drafted = 0;   // Draft tokens proposed (up to 7 for DFlash2/HybridLookup, 0 if disabled)
  int n_accepted = 0;  // Draft tokens matched (0..7)
  bool stopped = false;
};

class EngineQwen4Vk;

// Exact host-RAM state snapshot (~82.5 MiB at T=1, 64B-aligned) matching `yskn_q4::Q4StateSnapshot`.
struct Q4VkStateSnapshot {
  const EngineQwen4Vk* owner = nullptr;
  int pos = 0;
  int rope_delta = 0;
  bool has_multimodal = false;
  uint64_t kv_prefix_hash = 0;
  int32_t ple_ctx2[2] = {kPleEosDefault, kPleEosDefault};
  int32_t last_tok_out = 0;
  int32_t loop_think_state = 0;
  bool has_loop_think = false;
  bool has_logits = false;
  bool has_dflash = false;
  int dflash_kv_pos = 0;

  int n_gdn_total = 0;
  int n_qsa_total = 0;
  int vocab_size = 0;
  bool use_rotg4 = true;
  bool has_ple = false;

  uint8_t* host_buf = nullptr;
  size_t host_bytes = 0;

  size_t off_gdn_S = 0;
  size_t bytes_gdn_S = 0;
  size_t off_gdn_conv = 0;
  size_t bytes_gdn_conv = 0;
  size_t off_ple_conv = 0;
  size_t bytes_ple_conv = 0;
  size_t off_qsa_ring = 0;
  size_t stride_qsa_ring = 0;
  size_t off_qsa_idx_tail = 0;
  size_t stride_qsa_idx_tail = 0;
  size_t off_dflash_kv = 0;
  size_t bytes_dflash_kv = 0;
  size_t off_logits = 0;
  size_t bytes_logits = 0;

  std::vector<uint8_t> hybrid_state;

  Q4VkStateSnapshot() = default;
  ~Q4VkStateSnapshot() {
    if (host_buf) {
      q4_vk_aligned_free64(host_buf);
      host_buf = nullptr;
    }
  }
  Q4VkStateSnapshot(const Q4VkStateSnapshot&) = delete;
  Q4VkStateSnapshot& operator=(const Q4VkStateSnapshot&) = delete;
};

class EngineQwen4Vk {
 public:
  EngineQwen4Vk(const std::string& yq4_path, const std::string& ple_path,
                int max_ctx, bool use_rotg4 = true, const std::string& dflash2_path = "",
                int ple_mode_req = 0, int device_index = -1);
  ~EngineQwen4Vk();

  EngineQwen4Vk(const EngineQwen4Vk&) = delete;
  EngineQwen4Vk& operator=(const EngineQwen4Vk&) = delete;

  void load_dflash2(const std::string& yskn_path);
  void set_dflash_tap_mode(int mode) noexcept { dflash_tap_mode_ = mode; }

  // Stackable directional steering (`steer_v1`, `steer_v2` CAST .safetensors and raw .f32)
  void add_steer(const std::string& steer_spec);
  void clear_steer();
  int steer_count() const noexcept { return steer_ ? steer_->count() : 0; }
  void steer_stats(uint64_t* out_fired, uint64_t* out_total) const;
  void steer_reset_stats();

  // Process-wide output token suppression (host bitset + GPU u32 bitmask)
  void set_suppress(const int32_t* ids, int n);
  const std::vector<int32_t>& suppress_ids() const noexcept { return suppress_ids_; }
  bool suppress_active() const noexcept { return suppress_active_; }

  // Native Vulkan Vision Tower (on-demand YQV4 sidecar load/unload, 0 B VRAM when unloaded)
  void load_vision(const std::string& yskn_path);
  void unload_vision();
  bool has_vision() const noexcept { return vision_ && vision_->is_loaded(); }
  size_t vision_vram_bytes() const noexcept {
    return (vision_ && vision_->is_loaded()) ? vision_->vram_bytes() : 0u;
  }
  int encode_image_patches(const float* patches_f32, int grid_t, int grid_h, int grid_w,
                           uint16_t* out_embeds_bf16, int max_out_toks);
  int encode_rgb_u8(const uint8_t* rgb_u8, int n_frames, int height_px, int width_px,
                    uint16_t* out_embeds_bf16, int max_out_toks);

  // Multimodal prefill (text-only or pre-encoded BF16 embeds with 3D Interleaved mRoPE)
  int32_t prefill_multimodal(const std::vector<int32_t>& ids,
                             const uint16_t* vis_embeds_bf16, int n_vis_toks,
                             const std::vector<yskn_q4::GridTHW>& image_grids,
                             const std::vector<yskn_q4::GridTHW>& video_grids = {},
                             std::vector<LayerChecksum>* out_chk = nullptr);

  void reset();
  void truncate_history(int new_pos);
  std::unique_ptr<Q4VkStateSnapshot> save_state();
  void restore_state(const Q4VkStateSnapshot& snap);

  // With `out_hidden` ([ids.size(), hidden_size] f32), also copies every token's final hidden state (the lm_head input).
  int32_t prefill(const std::vector<int32_t>& ids, std::vector<LayerChecksum>* out_chk = nullptr,
                  float* out_hidden = nullptr);
  void prefill_pointer(const int32_t* ids, int n_tokens, const int32_t* spans, int n_spans,
                       float* out, int out_floats);
  int32_t decode_one(int32_t tok_id, bool use_graph = true, bool update_draft = true);
  SpecRoundResult decode_speculative_round(
      int32_t frontier_tok, int max_draft,
      const int32_t* stop_ids, int n_stop_ids,
      int32_t* out_tokens, int max_out, bool use_graph = true);
  void get_logits(std::vector<float>& out);
  void verify_nll(const int32_t* tokens, int32_t n_tokens, int32_t eval_start,
                  float* nll_out, int32_t* argmax_out, float* margin_out,
                  int32_t* nonfinite_out);
  void verify_batch_logits(const int32_t* tokens, int32_t n,
                           float* logits_out, int32_t* argmax_out,
                           float* top1_val_out);

  // Saved conversation state (`ConvCache v3`, `q4_state_blob.hpp`)
  yskn_q4::Q4StateConfig state_config() const;
  uint64_t state_bytes() const;
  uint64_t state_save(void* host, uint64_t cap);
  void state_restore(const void* host, uint64_t n);
  uint64_t instance_id() const noexcept { return instance_id_; }

  const yskn_q4::HybridLookupStats& hybrid_lookup_stats() const noexcept { return hybrid_.stats(); }
  void print_hybrid_lookup_stats() const { hybrid_.print_stats(stdout); }

  void request_cancel() noexcept { cancel_flag_.store(true, std::memory_order_relaxed); }
  void clear_cancel() noexcept { cancel_flag_.store(false, std::memory_order_relaxed); }
  bool is_cancelled() const noexcept { return cancel_flag_.load(std::memory_order_relaxed); }

  void set_sampling(float temperature, float top_p, int32_t top_k, float min_p, uint64_t seed) noexcept {
    samp_cfg_.temperature = (std::isfinite(temperature) && temperature > 0.0f) ? temperature : 0.0f;
    samp_cfg_.top_p = std::isfinite(top_p) ? top_p : 1.0f;
    samp_cfg_.top_k = top_k;
    samp_cfg_.min_p = (std::isfinite(min_p) && min_p > 0.0f) ? min_p : 0.0f;
    samp_cfg_.seed = seed;
    rng_.reseed(seed);
  }
  const yskn_q4::Q4SamplingParams& sampling_params() const noexcept { return samp_cfg_; }

  int vocab_size() const noexcept { return V_; }
  int hidden_size() const noexcept { return H_; }
  int num_layers() const noexcept { return L_; }
  int max_ctx() const noexcept { return max_ctx_; }
  int position() const noexcept { return pos_; }
  bool kv_is_rotg4() const noexcept { return use_rotg4_; }
  bool has_dflash2() const noexcept { return dflash_ != nullptr; }
  bool is_lnord() const noexcept { return model_.cfg.has_lnord; }
  int ple_mode() const noexcept {
    if (ple_meta_.is_mmap) return YSKN_Q4_PLE_MMAP;
    return ple_meta_.is_ple4 ? YSKN_Q4_PLE_Q4_PINNED : YSKN_Q4_PLE_FP8_PINNED;
  }
  bool has_loop() const noexcept { return loop_ && loop_->on(); }
  int loop_passes() const noexcept { return (loop_ && loop_->on()) ? loop_->config().num_passes : 1; }
  float loop_omega() const noexcept { return (loop_ && loop_->on()) ? loop_->config().cd_omega : 0.0f; }
  void set_loop_omega(float omega);
  const yskn_q4::Q4LoopConfig& loop_config() const { return loop_->config(); }

  int64_t kv_bytes_per_tok() const noexcept {
    const int64_t nq = (n_qsa_total_ > 0) ? static_cast<int64_t>(n_qsa_total_) : 10LL;
    return nq * (use_rotg4_ ? 576LL : 2112LL);
  }
  size_t vram_bytes() const noexcept {
    return ctx_ ? static_cast<size_t>(ctx_->allocated_device_bytes()) : 0u;
  }
  size_t fixed_state_bytes() const noexcept {
    const size_t extra_gdn = (n_gdn_total_ > n_gdn_base_) ? static_cast<size_t>(n_gdn_total_ - n_gdn_base_) : 0u;
    const size_t extra_gdn_bytes = extra_gdn * (32ull * 128u * 128u + 8192ull * 3u) * sizeof(float);
    return static_cast<size_t>(YSKN_Q4_FIXED_STATE_BYTES) + extra_gdn_bytes;
  }
  size_t host_ple_bytes() const noexcept { return host_ple_bytes_; }
  const std::string& device_name() const noexcept { return device_name_; }

 private:
  void ensure_verify_buffers();
  void materialize_dirty_logits();

  void write_slice(const VkBufSlice& dst, const void* src, size_t bytes);
  void read_slice(const VkBufSlice& src, void* dst, size_t bytes);
  void gather_ple_for_tokens(const int32_t* ids_host, int T);
  void update_ple_ctx2_host(const int32_t* ids, int count);

  void apply_suppress_host(float* logits) const noexcept;
  int32_t argmax_unmasked_host(const float* logits) const noexcept;
  int32_t resolve_unmasked_greedy_last_tok(int32_t gpu_tok);
  void compute_slot_logits_to_host(int slot, float* h_out, bool apply_suppress = true);
  void commit_verify_tokens(const int32_t* ids_batch, int n_commit, int pos0);
  template <class F> void state_segments(F&& f) const;

  void reset_kv_prefix_hash();
  void record_kv_prefix_tokens(int pos0, const int32_t* ids, int count, uint64_t salt = 0);

  void run_decoder_layer(int lid, const Q4VkLoopSlot* extra_slot,
                         int T, int pos0, bool verify_m8, bool sparse_now, int max_groups_cap,
                         bool capture_dflash_tap,
                         const VkBufSlice& next_norm, const VkBufSlice& next_Hn,
                         const VkBufSlice& mrope_pos3_opt,
                         std::vector<LayerChecksum>* out_chk);
  void forward_tokens(int T, int pos0, bool need_logits, std::vector<LayerChecksum>* out_chk,
                      int sparse_gcap_override = -1, bool verify_m8 = false,
                      const VkBufSlice& mrope_pos3_opt = {},
                      const VkBufSlice& vis_bf16_opt = {},
                      const VkBufSlice& vis_pos_idx_opt = {}, int n_vis_toks = 0);

  // Vulkan runtime objects (destruction order: cb/modules/model before ctx_)
  std::unique_ptr<yskn_vk::rt::Context> ctx_;
  std::unique_ptr<yskn_vk::rt::PipelineSet> ps_;
  std::unique_ptr<yskn_vk::rt::Transfer> xfer_;
  std::unique_ptr<yskn_vk::rt::CommandBatch> cb_;

  Q4VkModelWeights model_{};

  // Host-UMA Layer-1 PLE table (0 B Vulkan VA)
  Q4VkPleMeta ple_meta_{};
  yskn_q4::MmapFile ple_mmap_{};
  std::vector<uint8_t> ple_owned_ram_;
  std::vector<float> ple_emb_stage_;
  int32_t ple_ctx2_h_[2] = {kPleEosDefault, kPleEosDefault};
  size_t host_ple_bytes_ = 0;

  // Optional Module 3 & Vision subsystems
  std::unique_ptr<Q4VkDFlash2> dflash_;
  std::unique_ptr<Q4VkSteerEngine> steer_;
  std::unique_ptr<Q4VkLoopEngine> loop_;
  std::unique_ptr<Q4VkVisionEngine> vision_;

  // Geometry & runtime state
  int H_ = kH;
  int L_ = kL;
  int V_ = kV;
  int hc_ = kHc;
  int max_ctx_ = 32768;
  int pos_ = 0;
  int rope_delta_ = 0;
  bool has_multimodal_ = false;
  int n_gdn_base_ = 30;
  int n_qsa_base_ = 10;
  int n_gdn_total_ = 30;
  int n_qsa_total_ = 10;
  int ple_layer_idx_ = 1;
  int loop_max_tokens_ = kTmax;
  int dflash_tap_mode_ = 4;
  int env_max_draft_ = -1;  // <0 = unset (use caller max_draft up to 7); >=0 = YSKN_Q4_MAX_DRAFT cap
  float eps_ = kDefaultEps;
  float rope_theta_ = kDefaultRopeTheta;
  bool use_rotg4_ = true;
  bool hc_is_q8_ = false;
  bool capture_hidden_ = false;
  struct PointerCapture;
  const PointerCapture* pointer_capture_ = nullptr;
  std::string device_name_;

  // Cancellation, sampling, speculative decoding & suppression
  std::atomic<bool> cancel_flag_{false};
  yskn_q4::HybridSpecController hybrid_{};
  yskn_q4::Q4SamplingParams samp_cfg_{};
  yskn_q4::Q4SplitMix64Rng rng_{0};
  std::vector<yskn_q4::Q4TokenProb> spec_dist_scratch_;
  std::vector<float> h_spec_logits_;
  bool logits_dirty_ = false;
  int last_logits_slot_ = 0;
  int32_t last_tok_out_ = 0;

  std::vector<int32_t> suppress_ids_;
  std::vector<uint8_t> suppress_mask_;
  std::vector<uint32_t> suppress_words_;
  bool suppress_active_ = false;

  // Prefix KV validity guard for state snapshots & per-load ConvCache instance ID
  uint64_t instance_id_ = 0;
  uint64_t kv_write_nonce_ = 1;
  std::vector<uint64_t> kv_prefix_hash_{0x9E3779B97F4A7C15ULL};
};

}  // namespace yskn_q4_vk
