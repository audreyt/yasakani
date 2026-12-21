// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Native Vulkan Qwen4-35B-A3B Engine Orchestrator Implementation (`EngineQwen4Vk`).
// Zero CUDA/HIP dependencies; mirrors `src/qwen4/engine_qwen4.cpp` layer-for-layer.
#include "engine_qwen4_vk.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>

namespace yskn_q4_vk {

namespace {

inline bool is_checksum_layer(int lid) noexcept {
  return lid == 0 || lid == 1 || lid == 2 || lid == 3 ||
         lid == 19 || lid == 23 || lid == 27 || lid == 31 || lid == 35 || lid == 39;
}

inline VkBufSlice slice_sub_checked(const VkBufSlice& base, VkDeviceSize off, VkDeviceSize bytes) {
  if (!base.valid()) return VkBufSlice{};
  if (off + bytes > base.size) {
    throw std::runtime_error("EngineQwen4Vk: slice sub-range exceeds buffer bounds");
  }
  return base.sub(off, bytes);
}

}  // namespace

// Lives for one prefill. Source positions address the KV cache, while queries
// address the current chunk's scratch. A four-token tap can straddle chunks.
struct EngineQwen4Vk::PointerCapture {
  struct Push {
    uint32_t max_ctx, rotg4_on, source_begin, source_tokens;
    uint32_t query_begin, head_begin, tap_begin, taps_per_head;
  };
  const yskn_vk::rt::Pipeline& pipeline;
  VkBufSlice scores;
  const int32_t* spans;
  int fields;
  int start_pos;

  void record(yskn_vk::rt::CommandBatch& cb, int pos0, int T, int max_ctx, int qsa_idx,
              const VkBufSlice& q, const VkBufSlice& k, const Q4VkRotG4Layer& rg) const {
    const int off = pos0 - start_pos;
    if (off + T <= spans[2] || off >= spans[2 * fields + 1]) return;

    // The unused cache mode needs valid descriptors but is never read.
    const auto view = [&](const VkBufSlice& s) { return s.valid() ? s.view() : q.view(); };
    const uint32_t source_tokens = static_cast<uint32_t>(spans[1] - spans[0]);
    for (int f = 0; f < fields; ++f) {
      const int query = spans[2 * f + 2];
      const int begin = std::max(off, query);
      const int end = std::min(off + T, query + 4);
      if (begin >= end) continue;

      const Push pc{static_cast<uint32_t>(max_ctx), rg.enabled ? 1u : 0u,
                    static_cast<uint32_t>(start_pos + spans[0]), source_tokens,
                    static_cast<uint32_t>(begin - off), static_cast<uint32_t>(qsa_idx * kQsaQHeads),
                    static_cast<uint32_t>(4 * f + begin - query), static_cast<uint32_t>(4 * fields)};
      cb.dispatch(pipeline,
                  {q.view(), view(rg.kp), view(rg.vp), view(rg.ks), view(rg.vs),
                   view(rg.ksink), view(rg.vsink), view(rg.kring), view(rg.vring), view(rg.rtag),
                   view(k), scores.view()},
                  &pc, sizeof(pc), (source_tokens + 7u) / 8u, kQsaQHeads, static_cast<uint32_t>(end - begin));
    }
  }
};

EngineQwen4Vk::EngineQwen4Vk(const std::string& yq4_path, const std::string& ple_path,
                             int max_ctx, bool use_rotg4, const std::string& dflash2_path,
                             int ple_mode_req, int device_index)
    : max_ctx_(max_ctx), use_rotg4_(use_rotg4) {
  if (max_ctx_ <= 0) {
    throw std::invalid_argument("EngineQwen4Vk: max_ctx must be positive");
  }
  {
    std::random_device rd;
    instance_id_ = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd()) ^
                   static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) *
                       0x9E3779B97F4A7C15ULL;
    if (instance_id_ == 0ULL) instance_id_ = 1ULL;
  }

  if (const char* tm = std::getenv("Q4_DFLASH_TAP")) {
    dflash_tap_mode_ = std::atoi(tm);
  }
  if (const char* md = std::getenv("YSKN_Q4_MAX_DRAFT")) {
    if (md[0] != '\0') {
      const int v = std::atoi(md);
      env_max_draft_ = std::max(0, std::min(kDFlashNumDraft, v));
    }
  }
  hybrid_.init_from_env();

  // 1. Initialize Vulkan runtime (Context, PipelineSet, Transfer, CommandBatch).
  yskn_vk::rt::ContextOptions copt{};
  copt.device_index = device_index;
  ctx_ = yskn_vk::rt::Context::create(copt);
  device_name_ = ctx_->caps().device_name;
  ps_ = std::make_unique<yskn_vk::rt::PipelineSet>(*ctx_);
  xfer_ = std::make_unique<yskn_vk::rt::Transfer>(*ctx_);
  cb_ = std::make_unique<yskn_vk::rt::CommandBatch>(*ctx_);

  // 2. Open Host-UMA PLE4/PLE8 sidecar (0 B Vulkan GPU VA!).
  q4_vk_ple_open_host(ple_path, ple_mode_req, ple_meta_, ple_mmap_, ple_owned_ram_);
  host_ple_bytes_ = ple_meta_.is_mmap
                        ? (static_cast<size_t>(kTmax) * static_cast<size_t>(kPleEmbDim) * sizeof(float))
                        : ple_meta_.table_bytes;

  // 3. Optional Open-Channel Pure-Recurrence Loop Adapter (`Looped-Qwen4-35B-A3B`).
  loop_ = std::make_unique<Q4VkLoopEngine>(*ctx_, *ps_, *xfer_);
  const char* loop_env = std::getenv("YSKN_Q4_LOOP_ADAPTER");
  if (!loop_env || !loop_env[0]) {
    loop_env = std::getenv("YSKN_LOOP_ADAPTER");
  }
  int extra_loop_passes = 0;
  int loop_core_start = 12;
  int loop_core_end = 28;
  if (loop_env && loop_env[0]) {
    loop_max_tokens_ = kTmax;
    if (const char* lc = std::getenv("YSKN_Q4_LOOP_CHUNK")) {
      const int v = std::atoi(lc);
      if (v >= 8) loop_max_tokens_ = std::min(v, kTmax);
    }
    yskn_q4::Q4LoopLoadOptions lopt{};
    lopt.ckpt_path = loop_env;
    lopt.num_layers = kL;
    lopt.hc_count = kHc;
    lopt.hidden_size = kH;
    lopt.read_env = true;
    loop_->load(lopt, loop_max_tokens_);
    if (loop_->on()) {
      const auto& lcfg = loop_->config();
      extra_loop_passes = std::max(0, lcfg.num_passes - 1);
      loop_core_start = lcfg.core_start;
      loop_core_end = lcfg.core_end;
    }
  }

  // 4. Load YQK4 model weights + allocate recurrent/KV states (including optional loop extra passes).
  q4_vk_load_model(*ctx_, *xfer_, yq4_path, max_ctx_, use_rotg4_,
                   extra_loop_passes, loop_core_start, loop_core_end, model_);
  q4_vk_alloc_scratch(*ctx_, model_, kTmax);

  H_ = model_.cfg.H;
  L_ = model_.cfg.L;
  V_ = model_.cfg.V;
  hc_ = model_.cfg.hc;
  max_ctx_ = model_.cfg.max_ctx;
  eps_ = model_.cfg.eps;
  rope_theta_ = model_.cfg.rope_theta;
  use_rotg4_ = model_.cfg.use_rotg4;
  hc_is_q8_ = model_.cfg.hc_is_q8;
  ple_layer_idx_ = model_.cfg.ple_layer_idx;
  n_gdn_base_ = model_.cfg.n_gdn_base;
  n_qsa_base_ = model_.cfg.n_qsa_base;
  n_gdn_total_ = model_.cfg.n_gdn_total;
  n_qsa_total_ = model_.cfg.n_qsa_total;

  if (loop_->on()) {
    const auto& lcfg = loop_->config();
    if (ple_layer_idx_ >= lcfg.core_start && ple_layer_idx_ < lcfg.core_end) {
      throw std::runtime_error("EngineQwen4Vk: PLE layer cannot lie inside looped core range");
    }
    if (lcfg.core_start < 0 || lcfg.core_end > L_ || lcfg.core_start >= lcfg.core_end) {
      throw std::runtime_error("EngineQwen4Vk: loop core range out of bounds for model num_layers");
    }
  }

  // 5. Steering engine (0 B VRAM until specs are added).
  steer_ = std::make_unique<Q4VkSteerEngine>(*ctx_, *ps_, *xfer_);

  // 6. Optional DFlash2 Q8/BF16 block drafter.
  if (!dflash2_path.empty()) {
    load_dflash2(dflash2_path);
  }

  // Zero suppress bitmask buffer on device.
  suppress_words_.assign(static_cast<size_t>((V_ + 31) / 32), 0u);
  if (model_.scratch.suppress_bits.valid()) {
    const size_t nbytes = std::min(static_cast<size_t>(model_.scratch.suppress_bits.size),
                                   suppress_words_.size() * sizeof(uint32_t));
    if (nbytes > 0) write_slice(model_.scratch.suppress_bits, suppress_words_.data(), nbytes);
  }
  model_.scratch.suppress_active = false;

  reset();

  const char* ple_s = ple_meta_.is_mmap
                          ? (ple_meta_.is_ple4 ? "PLE4-mmap" : "PLE8-mmap")
                          : (ple_meta_.is_ple4 ? "PLE4-host" : "PLE8-host");
  std::printf("[EngineQwen4Vk] Ready! Device='%s' | VRAM=%.2f GiB | Host PLE=%.2f GiB (%s) | "
              "KV=%s | DFlash2=%s | HybridLookup=%s(n>=%d,min=%d,hist>=%d) | Loop=T%d\n",
              device_name_.c_str(),
              static_cast<double>(vram_bytes()) / (1024.0 * 1024.0 * 1024.0),
              static_cast<double>(host_ple_bytes_) / (1024.0 * 1024.0 * 1024.0),
              ple_s,
              use_rotg4_ ? "RotG4-256" : "BF16",
              dflash_ ? "ON" : "OFF",
              hybrid_.enabled() ? "ON" : "OFF",
              hybrid_.min_ngram(), hybrid_.min_cand(), hybrid_.min_hist(),
              loop_passes());
  std::fflush(stdout);
}

EngineQwen4Vk::~EngineQwen4Vk() {
  if (hybrid_.debug_log() && hybrid_.stats().total_rounds > 0) {
    hybrid_.print_stats(stderr);
  }
  if (ctx_) {
    try {
      ctx_->wait_idle();
    } catch (...) {
    }
  }
  vision_.reset();
  loop_.reset();
  steer_.reset();
  dflash_.reset();
  model_.verify_arena.reset();
  model_.scratch_arena.reset();
  model_.state_arena.reset();
  model_.weight_arena.reset();
  model_.host_arena.reset();
  ple_mmap_.close();
  ple_owned_ram_.clear();
  cb_.reset();
  xfer_.reset();
  ps_.reset();
  ctx_.reset();
}

void EngineQwen4Vk::write_slice(const VkBufSlice& dst, const void* src, size_t bytes) {
  if (bytes == 0) return;
  if (!dst.valid() || bytes > dst.size) {
    throw std::runtime_error("EngineQwen4Vk::write_slice: invalid destination slice or size overflow");
  }
  if (void* mapped = dst.mapped()) {
    std::memcpy(mapped, src, bytes);
    dst.buffer->flush(dst.offset, bytes);
  } else {
    xfer_->upload(dst, src, bytes);
  }
}

void EngineQwen4Vk::read_slice(const VkBufSlice& src, void* dst, size_t bytes) {
  if (bytes == 0) return;
  if (!src.valid() || bytes > src.size) {
    throw std::runtime_error("EngineQwen4Vk::read_slice: invalid source slice or size overflow");
  }
  if (void* mapped = src.mapped()) {
    src.buffer->invalidate(src.offset, bytes);
    std::memcpy(dst, mapped, bytes);
  } else {
    xfer_->download(src, dst, bytes);
  }
}

void EngineQwen4Vk::gather_ple_for_tokens(const int32_t* ids_host, int T) {
  if (ple_layer_idx_ < 0 || T <= 0 || !ids_host) return;
  const auto& sc = model_.scratch;
  if (!sc.ple_emb.valid()) return;
  int32_t ctx2_local[2] = {ple_ctx2_h_[0], ple_ctx2_h_[1]};
  const size_t bytes = static_cast<size_t>(T) * static_cast<size_t>(kPleEmbDim) * sizeof(float);
  if (void* mapped = sc.ple_emb.mapped()) {
    q4_vk_ple_gather_host(ple_meta_, ids_host, T, ctx2_local, static_cast<float*>(mapped), /*update_ctx2=*/false);
    sc.ple_emb.buffer->flush(sc.ple_emb.offset, bytes);
  } else {
    ple_emb_stage_.resize(static_cast<size_t>(T) * static_cast<size_t>(kPleEmbDim));
    q4_vk_ple_gather_host(ple_meta_, ids_host, T, ctx2_local, ple_emb_stage_.data(), /*update_ctx2=*/false);
    xfer_->upload(sc.ple_emb, ple_emb_stage_.data(), bytes);
  }
}

void EngineQwen4Vk::update_ple_ctx2_host(const int32_t* ids, int count) {
  if (!ids || count <= 0) return;
  if (count >= 2) {
    ple_ctx2_h_[0] = ids[count - 2];
    ple_ctx2_h_[1] = ids[count - 1];
  } else {
    ple_ctx2_h_[0] = ple_ctx2_h_[1];
    ple_ctx2_h_[1] = ids[0];
  }
  if (model_.scratch.ple_ctx2.valid()) {
    write_slice(model_.scratch.ple_ctx2, ple_ctx2_h_, sizeof(ple_ctx2_h_));
  }
}

void EngineQwen4Vk::ensure_verify_buffers() {
  if (model_.scratch.verify_ready) return;
  q4_vk_alloc_verify_buffers(*ctx_, model_);
}

void EngineQwen4Vk::load_dflash2(const std::string& yskn_path) {
  ensure_verify_buffers();
  dflash_ = std::make_unique<Q4VkDFlash2>(*ctx_, *ps_, *xfer_);
  dflash_->init(yskn_path, model_.embed, kTmax);
  std::printf("[EngineQwen4Vk] DFlash2 loaded: %s (%.2f MiB VRAM, block=%d, tap_mode=%d)\n",
              yskn_path.c_str(),
              static_cast<double>(dflash_->vram_bytes()) / (1024.0 * 1024.0),
              dflash_->block_size(),
              dflash_tap_mode_);
  std::fflush(stdout);
}

void EngineQwen4Vk::set_loop_omega(float omega) {
  if (!std::isfinite(omega)) {
    throw std::invalid_argument("EngineQwen4Vk::set_loop_omega: non-finite omega");
  }
  if (!loop_ || !loop_->on()) {
    if (omega == 0.0f) return;
    throw std::runtime_error("EngineQwen4Vk::set_loop_omega: loop adapter is not active");
  }
  if (omega == loop_->config().cd_omega) return;
  loop_->set_omega(omega);
  reset_kv_prefix_hash();
}

void EngineQwen4Vk::add_steer(const std::string& steer_spec) {
  if (!steer_) steer_ = std::make_unique<Q4VkSteerEngine>(*ctx_, *ps_, *xfer_);
  steer_->add_spec(steer_spec, H_, L_);
  reset_kv_prefix_hash();
  std::printf("[EngineQwen4Vk] Steer #%d loaded (%zu KiB VRAM active)\n",
              steer_->count(), steer_->vram_bytes() / 1024u);
  std::fflush(stdout);
}

void EngineQwen4Vk::clear_steer() {
  if (steer_) steer_->clear();
  reset_kv_prefix_hash();
}

void EngineQwen4Vk::steer_stats(uint64_t* out_fired, uint64_t* out_total) const {
  if (steer_) {
    steer_->get_cast_stats(out_fired, out_total);
    return;
  }
  if (out_fired) *out_fired = 0u;
  if (out_total) *out_total = 0u;
}

void EngineQwen4Vk::steer_reset_stats() {
  if (steer_) steer_->reset_cast_stats();
}

void EngineQwen4Vk::set_suppress(const int32_t* ids, int n) {
  if (n < 0 || (n > 0 && !ids)) {
    throw std::invalid_argument("Invalid yskn_q4_set_suppress arguments");
  }
  std::vector<uint8_t> new_mask(static_cast<size_t>(V_), 0u);
  std::vector<int32_t> uniq;
  uniq.reserve(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    const int32_t id = ids[i];
    if (id < 0 || id >= V_) {
      throw std::invalid_argument(
          "Suppress token ID out of range [0, " + std::to_string(V_) + "): " + std::to_string(id));
    }
    if (!new_mask[static_cast<size_t>(id)]) {
      new_mask[static_cast<size_t>(id)] = 1u;
      uniq.push_back(id);
    }
  }
  if (V_ - static_cast<int>(uniq.size()) < 20) {
    throw std::invalid_argument("Suppression mask must leave at least 20 unmasked tokens");
  }
  std::sort(uniq.begin(), uniq.end());

  const size_t n_words = static_cast<size_t>((V_ + 31) / 32);
  std::vector<uint32_t> words(n_words, 0u);
  for (const int32_t id : uniq) {
    words[static_cast<size_t>(id) >> 5] |= (1u << (static_cast<uint32_t>(id) & 31u));
  }

  suppress_mask_ = std::move(new_mask);
  suppress_ids_ = std::move(uniq);
  suppress_words_ = std::move(words);
  suppress_active_ = !suppress_ids_.empty();
  model_.scratch.suppress_active = suppress_active_;

  if (model_.scratch.suppress_bits.valid()) {
    const size_t dst_words = static_cast<size_t>(model_.scratch.suppress_bits.size) / sizeof(uint32_t);
    if (dst_words > suppress_words_.size()) {
      std::vector<uint32_t> padded(dst_words, 0u);
      std::memcpy(padded.data(), suppress_words_.data(), suppress_words_.size() * sizeof(uint32_t));
      write_slice(model_.scratch.suppress_bits, padded.data(), padded.size() * sizeof(uint32_t));
    } else if (dst_words > 0) {
      write_slice(model_.scratch.suppress_bits, suppress_words_.data(), dst_words * sizeof(uint32_t));
    }
  }
}

void EngineQwen4Vk::apply_suppress_host(float* logits) const noexcept {
  if (!suppress_active_ || !logits) return;
  for (const int32_t id : suppress_ids_) {
    if (id >= 0 && id < V_) logits[id] = -INFINITY;
  }
}

int32_t EngineQwen4Vk::argmax_unmasked_host(const float* logits) const noexcept {
  int32_t best_id = -1;
  float best_val = 0.0f;
  const bool check_mask = suppress_active_ && static_cast<int>(suppress_mask_.size()) >= V_;
  for (int i = 0; i < V_; ++i) {
    if (check_mask && suppress_mask_[static_cast<size_t>(i)]) continue;
    const float v = logits[i];
    if (!std::isfinite(v)) continue;
    if (best_id < 0 || v > best_val) {
      best_id = i;
      best_val = v;
    }
  }
  if (best_id >= 0) return best_id;
  for (int i = 0; i < V_; ++i) {
    if (!check_mask || !suppress_mask_[static_cast<size_t>(i)]) return i;
  }
  return 0;
}

int32_t EngineQwen4Vk::resolve_unmasked_greedy_last_tok(int32_t gpu_tok) {
  if (!suppress_active_) return gpu_tok;
  if (gpu_tok >= 0 && gpu_tok < V_ && !suppress_mask_[static_cast<size_t>(gpu_tok)]) {
    return gpu_tok;
  }
  h_spec_logits_.resize(static_cast<size_t>(V_));
  read_slice(model_.scratch.logits, h_spec_logits_.data(), static_cast<size_t>(V_) * sizeof(float));
  apply_suppress_host(h_spec_logits_.data());
  return argmax_unmasked_host(h_spec_logits_.data());
}

void EngineQwen4Vk::compute_slot_logits_to_host(int slot, float* h_out, bool apply_suppress) {
  auto& sc = model_.scratch;
  const size_t row_bytes = static_cast<size_t>(V_) * sizeof(float);
  if (sc.logits_8.valid() && static_cast<size_t>(slot + 1) * row_bytes <= sc.logits_8.size) {
    const VkBufSlice row = sc.logits_8.sub(static_cast<size_t>(slot) * row_bytes, row_bytes);
    read_slice(row, h_out, row_bytes);
    if (apply_suppress) apply_suppress_host(h_out);
    return;
  }
  // Fallback: compute 1-row lm_head from saved ver_x8[slot] (or sc.x[slot]) without mutating sc.logits in-place.
  const VkBufSlice x_base = sc.ver_x8.valid() ? sc.ver_x8 : sc.x;
  const size_t x_row_bytes = static_cast<size_t>(H_) * sizeof(float);
  const VkBufSlice x_row = slice_sub_checked(x_base, static_cast<size_t>(slot) * x_row_bytes, x_row_bytes);
  cb_->begin();
  q4_vk_lm_head_logits(*cb_, *ps_, model_.lm_head, x_row, sc.logits, 1, sc);
  cb_->barrier_compute_to_host();
  cb_->submit_and_wait();
  read_slice(sc.logits, h_out, row_bytes);
  if (apply_suppress) apply_suppress_host(h_out);
}

void EngineQwen4Vk::materialize_dirty_logits() {
  if (!logits_dirty_ || pos_ <= 0) return;
  auto& sc = model_.scratch;
  const size_t row_bytes = static_cast<size_t>(V_) * sizeof(float);
  cb_->begin();
  if (sc.logits_8.valid() && static_cast<size_t>(last_logits_slot_ + 1) * row_bytes <= sc.logits_8.size) {
    const VkBufSlice src_row = sc.logits_8.sub(static_cast<size_t>(last_logits_slot_) * row_bytes, row_bytes);
    cb_->copy(src_row, sc.logits, row_bytes);
    cb_->barrier_transfer_to_host();
  } else {
    const VkBufSlice x_base = sc.ver_x8.valid() ? sc.ver_x8 : sc.x;
    const size_t x_row_bytes = static_cast<size_t>(H_) * sizeof(float);
    const VkBufSlice x_row = slice_sub_checked(
        x_base, static_cast<size_t>(last_logits_slot_) * x_row_bytes, x_row_bytes);
    q4_vk_lm_head_logits(*cb_, *ps_, model_.lm_head, x_row, sc.logits, 1, sc);
    cb_->barrier_compute_to_host();
  }
  cb_->submit_and_wait();
  logits_dirty_ = false;
}

void EngineQwen4Vk::load_vision(const std::string& yskn_path) {
  if (yskn_path.empty()) {
    throw std::invalid_argument("EngineQwen4Vk::load_vision: empty path");
  }
  auto vis = std::make_unique<Q4VkVisionEngine>(*ctx_, *ps_, *xfer_);
  std::string err;
  if (!vis->load(yskn_path, /*initial_max_patches=*/1280, &err)) {
    throw std::runtime_error("EngineQwen4Vk::load_vision failed: " + err);
  }
  vision_ = std::move(vis);
  std::printf("[EngineQwen4Vk] Vision Tower loaded on-demand: %s (mode=%s, %.2f GiB VRAM)\n",
              yskn_path.c_str(), vision_->mode().c_str(),
              static_cast<double>(vision_vram_bytes()) / (1024.0 * 1024.0 * 1024.0));
  std::fflush(stdout);
}

void EngineQwen4Vk::unload_vision() {
  if (vision_) {
    vision_->unload();
    vision_.reset();
  }
}

int EngineQwen4Vk::encode_image_patches(const float* patches_f32, int grid_t, int grid_h, int grid_w,
                                        uint16_t* out_embeds_bf16, int max_out_toks) {
  if (!has_vision()) {
    throw std::runtime_error("Vision tower not loaded; call load_vision() first");
  }
  if (!patches_f32 || !out_embeds_bf16 ||
      grid_t <= 0 || grid_h <= 0 || grid_w <= 0 ||
      (grid_h % yskn_q4::kVisMerge) != 0 || (grid_w % yskn_q4::kVisMerge) != 0 ||
      max_out_toks <= 0) {
    throw std::invalid_argument(
        "Invalid encode_image_patches arguments (grid_h and grid_w must be positive multiples of 2)");
  }
  int n_toks = 0;
  std::string err;
  if (!vision_->encode_image(*cb_, patches_f32, grid_t, grid_h, grid_w,
                             out_embeds_bf16, max_out_toks, &n_toks, &err)) {
    if (err.find("exceed max_out_toks") != std::string::npos || err.find("Invalid") != std::string::npos) {
      throw std::invalid_argument("encode_image_patches failed: " + err);
    }
    throw std::runtime_error("encode_image_patches failed: " + err);
  }
  return n_toks;
}

int EngineQwen4Vk::encode_rgb_u8(const uint8_t* rgb_u8, int n_frames, int height_px, int width_px,
                                 uint16_t* out_embeds_bf16, int max_out_toks) {
  if (!has_vision()) {
    throw std::runtime_error("Vision tower not loaded; call load_vision() first");
  }
  if (!rgb_u8 || !out_embeds_bf16 ||
      n_frames <= 0 || height_px <= 0 || width_px <= 0 ||
      (height_px % 32) != 0 || (width_px % 32) != 0 || max_out_toks <= 0) {
    throw std::invalid_argument(
        "Invalid encode_rgb_u8 arguments (height_px and width_px must be positive multiples of 32)");
  }
  int n_toks = 0;
  std::string err;
  if (!vision_->encode_rgb_u8(*cb_, rgb_u8, n_frames, height_px, width_px,
                              out_embeds_bf16, max_out_toks, &n_toks, &err)) {
    if (err.find("exceed max_out_toks") != std::string::npos || err.find("Invalid") != std::string::npos ||
        err.find("requires positive") != std::string::npos || err.find("overflow") != std::string::npos) {
      throw std::invalid_argument("encode_rgb_u8 failed: " + err);
    }
    throw std::runtime_error("encode_rgb_u8 failed: " + err);
  }
  return n_toks;
}

void EngineQwen4Vk::reset() {
  pos_ = 0;
  rope_delta_ = 0;
  has_multimodal_ = false;
  logits_dirty_ = false;
  last_logits_slot_ = 0;
  last_tok_out_ = 0;
  rng_.reseed(samp_cfg_.seed);
  cancel_flag_.store(false, std::memory_order_relaxed);

  ple_ctx2_h_[0] = ple_meta_.eos_id;
  ple_ctx2_h_[1] = ple_meta_.eos_id;
  if (model_.scratch.ple_ctx2.valid()) {
    write_slice(model_.scratch.ple_ctx2, ple_ctx2_h_, sizeof(ple_ctx2_h_));
  }

  cb_->begin();
  q4_vk_reset_model_states(*cb_, model_);
  if (loop_ && loop_->on()) {
    loop_->reset_state(*cb_);
  }
  if (dflash_) {
    dflash_->reset(*cb_);
  }
  cb_->barrier_full();
  cb_->submit_and_wait();

  hybrid_.reset();
  reset_kv_prefix_hash();
}

void EngineQwen4Vk::truncate_history(int new_pos) {
  hybrid_.truncate(new_pos);
}

void EngineQwen4Vk::run_decoder_layer(
    int lid, const Q4VkLoopSlot* extra_slot,
    int T, int pos0, bool verify_m8, bool sparse_now, int max_groups_cap,
    bool capture_dflash_tap,
    const VkBufSlice& next_norm, const VkBufSlice& next_Hn,
    const VkBufSlice& mrope_pos3_opt,
    std::vector<LayerChecksum>* out_chk) {
  auto& sc = model_.scratch;
  const auto& lw = model_.layers[static_cast<size_t>(lid)];
  const VkBufSlice hn_qx = hc_is_q8_ ? sc.Hn_qx : VkBufSlice{};
  const VkBufSlice hn_xsc = hc_is_q8_ ? sc.Hn_xsc : VkBufSlice{};

  // DFlash2 Tap Mode 0: 4-stream mean hidden state at ENTRY of tap layers.
  if (capture_dflash_tap && dflash_ && dflash_tap_mode_ == 0 && dflash_->is_tap_layer(lid)) {
    dflash_->capture_tap(*cb_, lid, sc.H, T, 0);
    cb_->barrier_compute_to_compute();
  }

  // Layer-1 Host-UMA PLE block (base pass only).
  if (lw.has_ple && !extra_slot) {
    q4_vk_linear(*cb_, *ps_, lw.ple_key, sc.ple_emb, sc.ple_k, T, sc, /*add=*/false);
    q4_vk_linear(*cb_, *ps_, lw.ple_val, sc.ple_emb, sc.ple_v, T, sc, /*add=*/false);
    cb_->barrier_compute_to_compute();
    q4_vk_ple_gate_conv(*cb_, *ps_, sc.H, sc.ple_k, sc.ple_v,
                        lw.ple_norm_key, lw.ple_norm_query, lw.ple_norm_conv,
                        lw.ple_conv1d, lw.ple_conv_st, sc.ple_gv, sc.ple_gvn,
                        T, eps_, /*write_state=*/!verify_m8);
    cb_->barrier_compute_to_compute();
    if (verify_m8 && sc.ver_ple_gvn8.valid()) {
      cb_->barrier_compute_to_transfer();
      cb_->copy(sc.ple_gvn, sc.ver_ple_gvn8, static_cast<VkDeviceSize>(T) * kHcDim * sizeof(float));
      cb_->barrier_transfer_to_compute();
    }
    q4_vk_hc_norm(*cb_, *ps_, sc.H, lw.attn_hc_norm, sc.Hn, hn_qx, hn_xsc, T, H_, hc_, eps_);
    cb_->barrier_compute_to_compute();
  }

  // 1. Attention HC Pre-Mix: down+inj -> up+mix_mean -> sc.x
  q4_vk_hc_down_inj_act(*cb_, *ps_, lw.attn_hc_down, &lw.attn_hc_inj,
                        sc.Hn, hn_qx, hn_xsc, sc.hc_lo, sc.hc_inj, T, sc);
  cb_->barrier_compute_to_compute();
  q4_vk_hc_up_mix_mean(*cb_, *ps_, lw.attn_hc_up, sc.Hn, sc.hc_lo, sc.x, T, sc);
  cb_->barrier_compute_to_compute();

  // DFlash2 Tap Modes 4 (default SGLang), 5, and 2.
  if (capture_dflash_tap && dflash_) {
    if (dflash_tap_mode_ == 4 && lid > 0 && dflash_->is_tap_layer(lid - 1)) {
      dflash_->capture_tap_1stream(*cb_, lid - 1, sc.x, T, 0);
      cb_->barrier_compute_to_compute();
    } else if (dflash_tap_mode_ == 5 && lid > 0 && dflash_->is_tap_layer(lid - 1)) {
      dflash_->capture_tap(*cb_, lid - 1, sc.Hn, T, 0);
      cb_->barrier_compute_to_compute();
    } else if (dflash_tap_mode_ == 2 && dflash_->is_tap_layer(lid)) {
      dflash_->capture_tap_1stream(*cb_, lid, sc.x, T, 0);
      cb_->barrier_compute_to_compute();
    }
  }

  // 2. Attention subblock: GDN (30L) or QSA Sparse Attention (10L).
  if (!lw.is_qsa) {
    const int gdn_idx = extra_slot ? extra_slot->gdn_slot_idx : lw.gdn_idx;
    const VkBufSlice gdn_conv_st = extra_slot ? extra_slot->gdn_conv_st : lw.gdn_conv_st;
    const VkBufSlice gdn_S = extra_slot ? extra_slot->gdn_S : lw.gdn_S;

    q4_vk_linear(*cb_, *ps_, lw.gdn_qkvz, sc.x, sc.qkvz, T, sc, /*add=*/false);
    q4_vk_linear(*cb_, *ps_, lw.gdn_ab, sc.x, sc.ab, T, sc, /*add=*/false);
    cb_->barrier_compute_to_compute();

    if (verify_m8) {
      const size_t gi = static_cast<size_t>(gdn_idx);
      const VkDeviceSize qkvz8_stride = static_cast<VkDeviceSize>(kVerifyM) * kGdnConvCh * sizeof(float);
      const VkDeviceSize q8_stride = static_cast<VkDeviceSize>(kVerifyM) * 2048u * sizeof(float);
      const VkDeviceSize k8_stride = static_cast<VkDeviceSize>(kVerifyM) * 2048u * sizeof(float);
      const VkDeviceSize v8_stride = static_cast<VkDeviceSize>(kVerifyM) * 4096u * sizeof(float);
      const VkDeviceSize b8_stride = static_cast<VkDeviceSize>(kVerifyM) * kGdnVHeads * sizeof(float);
      const VkDeviceSize g8_stride = static_cast<VkDeviceSize>(kVerifyM) * kGdnVHeads * sizeof(float);

      const VkBufSlice qkvz8_dst = slice_sub_checked(sc.ver_gdn_qkvz8, gi * qkvz8_stride, qkvz8_stride);
      const VkBufSlice q_dst = slice_sub_checked(sc.ver_gdn_q8, gi * q8_stride, q8_stride);
      const VkBufSlice k_dst = slice_sub_checked(sc.ver_gdn_k8, gi * k8_stride, k8_stride);
      const VkBufSlice v_dst = slice_sub_checked(sc.ver_gdn_v8, gi * v8_stride, v8_stride);
      const VkBufSlice b_dst = slice_sub_checked(sc.ver_gdn_b8, gi * b8_stride, b8_stride);
      const VkBufSlice g_dst = slice_sub_checked(sc.ver_gdn_g8, gi * g8_stride, g8_stride);

      q4_vk_gdn_conv_l2_ab(*cb_, *ps_, sc.qkvz, sc.ab, lw.gdn_conv1d, gdn_conv_st,
                           lw.gdn_A_log, lw.gdn_dt_bias,
                           q_dst, k_dst, v_dst, b_dst, g_dst,
                           T, /*write_state=*/false, qkvz8_dst);
      cb_->barrier_compute_to_compute();
      q4_vk_gdn_state_recur(*cb_, *ps_, q_dst, k_dst, v_dst, b_dst, g_dst,
                            gdn_S, sc.gcore, T, /*write_state=*/false);
    } else {
      q4_vk_gdn_conv_l2_ab(*cb_, *ps_, sc.qkvz, sc.ab, lw.gdn_conv1d, gdn_conv_st,
                           lw.gdn_A_log, lw.gdn_dt_bias,
                           sc.gq, sc.gk, sc.gv, sc.gbeta, sc.gg,
                           T, /*write_state=*/true);
      cb_->barrier_compute_to_compute();
      if (T >= kGdnWyChunk) {
        q4_vk_gdn_wy_chunk32(*cb_, *ps_, sc.gq, sc.gk, sc.gv, sc.gbeta, sc.gg,
                             gdn_S, sc.gcore, sc.gdn_wy_w, sc.gdn_wy_u, sc.gdn_wy_a, T);
      } else {
        q4_vk_gdn_state_recur(*cb_, *ps_, sc.gq, sc.gk, sc.gv, sc.gbeta, sc.gg,
                              gdn_S, sc.gcore, T, /*write_state=*/true);
      }
    }
    cb_->barrier_compute_to_compute();

    q4_vk_gdn_norm_gate(*cb_, *ps_, sc.gcore, sc.qkvz, lw.gdn_norm, sc.gout, T, eps_);
    cb_->barrier_compute_to_compute();
    q4_vk_linear(*cb_, *ps_, lw.gdn_out, sc.gout, sc.y, T, sc, /*add=*/false);
    cb_->barrier_compute_to_compute();
  } else {
    const int qsa_idx = extra_slot ? extra_slot->qsa_slot_idx : lw.qsa_idx;
    const VkBufSlice k_bf16 = extra_slot ? extra_slot->k_bf16 : lw.k_bf16;
    const VkBufSlice v_bf16 = extra_slot ? extra_slot->v_bf16 : lw.v_bf16;
    const Q4VkRotG4Layer& rotg4 = extra_slot ? extra_slot->rotg4 : lw.rotg4;
    const VkBufSlice idx_kp_fp8 = extra_slot ? extra_slot->idx_kp_fp8 : lw.idx_kp_fp8;
    const VkBufSlice idx_kp_sc = extra_slot ? extra_slot->idx_kp_sc : lw.idx_kp_sc;
    const VkBufSlice idx_tail_k = extra_slot ? extra_slot->idx_tail_k : lw.idx_tail_k;
    const VkBufSlice idx_tail_pos0 = extra_slot ? extra_slot->idx_tail_pos0 : lw.idx_tail_pos0;
    const VkBufSlice idx_tail_len = extra_slot ? extra_slot->idx_tail_len : lw.idx_tail_len;

    if (lw.qsa_split_qkv) {
      q4_vk_linear(*cb_, *ps_, lw.qsa_qkv, sc.x, sc.qsa_qkv_tmp, T, sc, /*add=*/false);
      q4_vk_linear(*cb_, *ps_, lw.qsa_idx_qk, sc.x, sc.qsa_idx_tmp, T, sc, /*add=*/false);
      cb_->barrier_compute_to_compute();
      q4_vk_qsa_concat_qkv_idx(*cb_, *ps_, sc.qsa_qkv_tmp, sc.qsa_idx_tmp, sc.qsa_in, T);
    } else {
      q4_vk_linear(*cb_, *ps_, lw.qsa_qkv_idx, sc.x, sc.qsa_in, T, sc, /*add=*/false);
    }
    cb_->barrier_compute_to_compute();

    VkBufSlice idx_k_snap8{};
    VkBufSlice idx_m_snap8{};
    if (verify_m8 && qsa_idx >= 0 && static_cast<size_t>(qsa_idx) < sc.ver_qsa.size()) {
      idx_k_snap8 = sc.ver_qsa[static_cast<size_t>(qsa_idx)].snap_idx_k8;
      idx_m_snap8 = sc.ver_qsa[static_cast<size_t>(qsa_idx)].snap_idx_m8;
    }

    q4_vk_qsa_prep(*cb_, *ps_, sc.qsa_in,
                   lw.qsa_q_norm, lw.qsa_k_norm, lw.qsa_iq_norm, lw.qsa_ik_norm,
                   pos0, T, max_ctx_, rope_theta_, eps_,
                   sc.qsa_q, sc.qsa_gate, sc.qsa_iq,
                   k_bf16, v_bf16, rotg4,
                   idx_kp_fp8, idx_kp_sc, idx_tail_k, idx_tail_pos0, idx_tail_len,
                   idx_k_snap8, idx_m_snap8, mrope_pos3_opt, rope_delta_);
    cb_->barrier_compute_to_compute();

    // Score before scratch reuse or ring eviction. Extra loop passes have
    // separate cache slots and do not add heads to the ten base layers.
    if (pointer_capture_ && !extra_slot) {
      pointer_capture_->record(*cb_, pos0, T, max_ctx_, qsa_idx, sc.qsa_q, k_bf16, rotg4);
    }

    if (sparse_now) {
      q4_vk_qsa_index_select(*cb_, *ps_, sc.qsa_iq, idx_kp_fp8, idx_kp_sc,
                             pos0, T, max_groups_cap, sc.sel_idx, sc.idx_scores);
      cb_->barrier_compute_to_compute();
    }
    q4_vk_qsa_attn(*cb_, *ps_, sc.qsa_q, sc.qsa_gate, k_bf16, v_bf16, rotg4,
                   sparse_now ? sc.sel_idx : VkBufSlice{}, sparse_now,
                   pos0, T, max_ctx_,
                   sc.qsa_pm, sc.qsa_pl, sc.qsa_po, sc.qsa_out);
    cb_->barrier_compute_to_compute();
    q4_vk_linear(*cb_, *ps_, lw.qsa_o, sc.qsa_out, sc.y, T, sc, /*add=*/false);
    cb_->barrier_compute_to_compute();
  }

  // 3. Optional `attn_out` steering + Attention HC Combine + MLP HC Norm.
  if (steer_ && steer_->has_attn(lid)) {
    steer_->apply_attn(*cb_, lid, sc.y, T);
    cb_->barrier_compute_to_compute();
  }
  q4_vk_hc_combine_norm(*cb_, *ps_, sc.H, sc.y, sc.hc_inj,
                        lw.mlp_hc_norm, sc.Hn, hn_qx, hn_xsc,
                        T, H_, hc_, eps_);
  cb_->barrier_compute_to_compute();

  // 4. MLP HC Pre-Mix.
  q4_vk_hc_down_inj_act(*cb_, *ps_, lw.mlp_hc_down, &lw.mlp_hc_inj,
                        sc.Hn, hn_qx, hn_xsc, sc.hc_lo, sc.hc_inj, T, sc);
  cb_->barrier_compute_to_compute();
  q4_vk_hc_up_mix_mean(*cb_, *ps_, lw.mlp_hc_up, sc.Hn, sc.hc_lo, sc.x, T, sc);
  cb_->barrier_compute_to_compute();

  if (capture_dflash_tap && dflash_ && dflash_tap_mode_ == 3 && dflash_->is_tap_layer(lid)) {
    dflash_->capture_tap_1stream(*cb_, lid, sc.x, T, 0);
    cb_->barrier_compute_to_compute();
  }

  // 5. MoE 256E Top-8 (LNORD) + Shared Expert.
  q4_vk_moe_router_topk(*cb_, *ps_, lw.moe_router, sc.x, lw.sh_gate,
                        sc.rlog, sc.eid, sc.ew, sc.sh_g, T, kMoeE, kMoeTopK, H_);
  cb_->barrier_compute_to_compute();
  q4_vk_moe_lnord_forward(*cb_, *ps_, sc.x, sc.eid, sc.ew, lw.moe_lnord, sc.y, T, kMoeTopK, sc);
  cb_->barrier_compute_to_compute();
  q4_vk_shared_expert_add(*cb_, *ps_, lw.sh_gu, lw.sh_down, lw.sh_gu_contiguous,
                          sc.x, sc.sh_g, sc.y, T, sc);
  cb_->barrier_compute_to_compute();

  // 6. Optional `ffn_out` steering + MLP HC Combine + Next-Layer HC Norm.
  if (steer_ && steer_->has_ffn(lid)) {
    steer_->apply_ffn(*cb_, lid, sc.y, T);
    cb_->barrier_compute_to_compute();
  }
  q4_vk_hc_combine_norm(*cb_, *ps_, sc.H, sc.y, sc.hc_inj,
                        next_norm, next_Hn,
                        next_Hn.valid() ? hn_qx : VkBufSlice{},
                        next_Hn.valid() ? hn_xsc : VkBufSlice{},
                        T, H_, hc_, eps_);
  cb_->barrier_compute_to_compute();

  // DFlash2 Tap Mode 1: 4-stream mean hidden state at EXIT of tap layers.
  if (capture_dflash_tap && dflash_ && dflash_tap_mode_ == 1 && dflash_->is_tap_layer(lid)) {
    dflash_->capture_tap(*cb_, lid, sc.H, T, 0);
    cb_->barrier_compute_to_compute();
  }

  // Self-check layer checksums (layers {0, 1, 2, 3, 19, 23, 27, 31, 35, 39}).
  if (out_chk && is_checksum_layer(lid)) {
    cb_->barrier_compute_to_transfer();
    cb_->submit_and_wait();
    std::vector<float> h_last(static_cast<size_t>(kHcDim), 0.0f);
    const size_t row_bytes = static_cast<size_t>(kHcDim) * sizeof(float);
    const VkBufSlice last_row = slice_sub_checked(
        sc.H, static_cast<size_t>(T - 1) * row_bytes, row_bytes);
    read_slice(last_row, h_last.data(), row_bytes);
    double ss = 0.0;
    double sm = 0.0;
    for (float v : h_last) {
      ss += static_cast<double>(v) * static_cast<double>(v);
      sm += static_cast<double>(v);
    }
    LayerChecksum lc{};
    lc.layer = lid;
    lc.rms = static_cast<float>(std::sqrt(ss / static_cast<double>(kHcDim)));
    lc.sum = static_cast<float>(sm);
    for (int k = 0; k < 4; ++k) lc.head4[k] = h_last[static_cast<size_t>(k)];
    out_chk->push_back(lc);
    cb_->begin();
  } else if (T >= 16 && cb_->dispatch_count() >= 768) {
    // Keep Honeykrisp DRM submissions bounded well below watchdog timeout on large prefill chunks.
    cb_->flush_and_rebegin();
  }
}

void EngineQwen4Vk::forward_tokens(
    int T, int pos0, bool need_logits, std::vector<LayerChecksum>* out_chk,
    int sparse_gcap_override, bool verify_m8,
    const VkBufSlice& mrope_pos3_opt,
    const VkBufSlice& vis_bf16_opt,
    const VkBufSlice& vis_pos_idx_opt, int n_vis_toks) {
  auto& sc = model_.scratch;
  if (T <= 0 || T > sc.max_tokens) {
    throw std::runtime_error("EngineQwen4Vk::forward_tokens T=" + std::to_string(T) +
                             " outside [1, " + std::to_string(sc.max_tokens) + "]");
  }
  if (loop_ && loop_->on() && T > loop_max_tokens_) {
    throw std::runtime_error("EngineQwen4Vk::forward_tokens T=" + std::to_string(T) +
                             " exceeds loop_max_tokens=" + std::to_string(loop_max_tokens_));
  }

  const VkBufSlice hn_qx = hc_is_q8_ ? sc.Hn_qx : VkBufSlice{};
  const VkBufSlice hn_xsc = hc_is_q8_ ? sc.Hn_xsc : VkBufSlice{};

  // In M=8 speculative verify mode: snapshot all QSA RotG4 ring slots (base + Extra Passes).
  if (verify_m8 && n_qsa_total_ > 0) {
    for (const auto& lw : model_.layers) {
      if (!lw.is_qsa || !lw.rotg4.enabled) continue;
      if (lw.qsa_idx >= 0 && static_cast<size_t>(lw.qsa_idx) < sc.ver_qsa.size()) {
        q4_vk_qsa_verify_snap(*cb_, *ps_, lw.rotg4, sc.ver_qsa[static_cast<size_t>(lw.qsa_idx)], pos0);
      }
    }
    for (const auto& pass_slots : model_.loop_slots) {
      for (const auto& sl : pass_slots) {
        if (!sl.is_qsa || !sl.rotg4.enabled) continue;
        if (sl.qsa_slot_idx >= 0 && static_cast<size_t>(sl.qsa_slot_idx) < sc.ver_qsa.size()) {
          q4_vk_qsa_verify_snap(*cb_, *ps_, sl.rotg4, sc.ver_qsa[static_cast<size_t>(sl.qsa_slot_idx)], pos0);
        }
      }
    }
    cb_->barrier_compute_to_compute();
  }

  q4_vk_embed_broadcast(*cb_, *ps_, model_.embed, sc.ids, sc.H, T);
  cb_->barrier_compute_to_compute();
  if (n_vis_toks > 0 && vis_bf16_opt.valid() && vis_pos_idx_opt.valid()) {
    q4_vk_embed_inject_vision(*cb_, *ps_, sc.H, vis_bf16_opt, vis_pos_idx_opt, n_vis_toks, H_);
    cb_->barrier_compute_to_compute();
  }

  const bool sparse_now = (pos0 + T > kQsaMaxSel);
  const int max_groups_alloc = (max_ctx_ + 3) / 4;
  int max_groups_cap = (sparse_gcap_override > 0) ? sparse_gcap_override : ((pos0 + T) / 4);
  if (max_groups_cap > max_groups_alloc) max_groups_cap = max_groups_alloc;

  q4_vk_hc_norm(*cb_, *ps_, sc.H, model_.layers[0].attn_hc_norm, sc.Hn, hn_qx, hn_xsc, T, H_, hc_, eps_);
  cb_->barrier_compute_to_compute();

  if (!loop_ || !loop_->on()) {
    for (int i = 0; i < L_; ++i) {
      VkBufSlice next_norm{};
      VkBufSlice next_Hn{};
      if (i + 1 < L_) {
        if (!model_.layers[static_cast<size_t>(i + 1)].has_ple) {
          next_norm = model_.layers[static_cast<size_t>(i + 1)].attn_hc_norm;
          next_Hn = sc.Hn;
        }
      } else {
        next_norm = model_.final_hc_norm;
        next_Hn = sc.Hn;
      }
      run_decoder_layer(i, nullptr, T, pos0, verify_m8, sparse_now, max_groups_cap,
                        /*capture_dflash_tap=*/true, next_norm, next_Hn, mrope_pos3_opt, out_chk);
    }
  } else {
    const auto& lcfg = loop_->config();
    const int cs = lcfg.core_start;
    const int ce = lcfg.core_end;
    const int clen = ce - cs;
    const int n_extra = lcfg.num_passes - 1;
    const VkDeviceSize h_bytes =
        static_cast<VkDeviceSize>(T) * static_cast<VkDeviceSize>(hc_) * static_cast<VkDeviceSize>(H_) * sizeof(float);
    const bool use_cd = (lcfg.cd_omega != 0.0f);

    // 1. Prelude L0..core_start-1 (includes Layer-1 PLE, executed once).
    for (int i = 0; i < cs; ++i) {
      VkBufSlice next_norm{};
      VkBufSlice next_Hn{};
      if (!model_.layers[static_cast<size_t>(i + 1)].has_ple) {
        next_norm = model_.layers[static_cast<size_t>(i + 1)].attn_hc_norm;
        next_Hn = sc.Hn;
      }
      run_decoder_layer(i, nullptr, T, pos0, verify_m8, sparse_now, max_groups_cap,
                        /*capture_dflash_tap=*/true, next_norm, next_Hn, mrope_pos3_opt, out_chk);
    }
    cb_->barrier_full();
    loop_->save_anchor(*cb_, sc.H, T);
    cb_->barrier_full();

    // 2. Core Pass 0: core_start..core_end-1 (base slots; DFlash2 tap deferred to final pass).
    for (int i = cs; i < ce; ++i) {
      VkBufSlice next_norm{};
      VkBufSlice next_Hn{};
      if (i + 1 < ce) {
        next_norm = model_.layers[static_cast<size_t>(i + 1)].attn_hc_norm;
        next_Hn = sc.Hn;
      }
      run_decoder_layer(i, nullptr, T, pos0, verify_m8, sparse_now, max_groups_cap,
                        /*capture_dflash_tap=*/false, next_norm, next_Hn, mrope_pos3_opt, nullptr);
    }
    cb_->barrier_full();
    loop_->save_m_prev(*cb_, sc.H, T);
    if (use_cd && lcfg.cd_ref_first) {
      loop_->save_m0(*cb_, sc.H, T);
    }
    if (use_cd && !lcfg.cd_ref_first && n_extra == 1) {
      loop_->save_m_penult(*cb_, sc.H, T);
    }
    cb_->barrier_full();

    // 3. Extra Passes e = 0..T-2 (independent GDN & QSA slots, shared weights).
    for (int e = 0; e < n_extra; ++e) {
      const bool is_last_pass = (e == n_extra - 1);
      // Copy s_prev = sc.H into sc.Hn so workspace_entry reads s_prev without aliasing h_out = sc.H.
      cb_->barrier_compute_to_transfer();
      cb_->copy(sc.H, sc.Hn, h_bytes);
      cb_->barrier_transfer_to_compute();

      loop_->workspace_entry(*cb_, e, sc.Hn, sc.H, sc.qkvz, sc.qsa_in, T);
      cb_->barrier_compute_to_compute();
      if (!loop_->has_mixer(cs)) {
        q4_vk_hc_norm(*cb_, *ps_, sc.H, model_.layers[static_cast<size_t>(cs)].attn_hc_norm,
                      sc.Hn, hn_qx, hn_xsc, T, H_, hc_, eps_);
        cb_->barrier_compute_to_compute();
      }

      for (int j = 0; j < clen; ++j) {
        const int lid = cs + j;
        if (loop_->has_mixer(lid)) {
          loop_->cross_mixer(*cb_, lid, e, sc.H, sc.qkvz, T);
          cb_->barrier_compute_to_compute();
          q4_vk_hc_norm(*cb_, *ps_, sc.H, model_.layers[static_cast<size_t>(lid)].attn_hc_norm,
                        sc.Hn, hn_qx, hn_xsc, T, H_, hc_, eps_);
          cb_->barrier_compute_to_compute();
        }

        VkBufSlice next_norm{};
        VkBufSlice next_Hn{};
        if (j + 1 < clen) {
          if (!loop_->has_mixer(lid + 1)) {
            next_norm = model_.layers[static_cast<size_t>(lid + 1)].attn_hc_norm;
            next_Hn = sc.Hn;
          }
        } else if (is_last_pass && !use_cd) {
          if (ce < L_) {
            if (!model_.layers[static_cast<size_t>(ce)].has_ple) {
              next_norm = model_.layers[static_cast<size_t>(ce)].attn_hc_norm;
              next_Hn = sc.Hn;
            }
          } else {
            next_norm = model_.final_hc_norm;
            next_Hn = sc.Hn;
          }
        }

        run_decoder_layer(lid, &model_.loop_slots[static_cast<size_t>(e)][static_cast<size_t>(j)],
                          T, pos0, verify_m8, sparse_now, max_groups_cap,
                          /*capture_dflash_tap=*/is_last_pass,
                          next_norm, next_Hn, mrope_pos3_opt,
                          is_last_pass ? out_chk : nullptr);
      }

      if (!is_last_pass) {
        cb_->barrier_full();
        loop_->save_m_prev(*cb_, sc.H, T);
        if (use_cd && !lcfg.cd_ref_first && e == n_extra - 2) {
          loop_->save_m_penult(*cb_, sc.H, T);
        }
        cb_->barrier_full();
      }
    }

    // 4. <think> state machine + optional LoopCD-Hidden contrast extrapolation.
    loop_->update_think_mask(*cb_, sc.ids, T, /*commit_now=*/!verify_m8);
    cb_->barrier_compute_to_compute();
    if (use_cd) {
      loop_->apply_cd_hidden(*cb_, sc.H, T);
      cb_->barrier_compute_to_compute();
      VkBufSlice coda_norm{};
      if (ce < L_) {
        if (!model_.layers[static_cast<size_t>(ce)].has_ple) {
          coda_norm = model_.layers[static_cast<size_t>(ce)].attn_hc_norm;
        }
      } else {
        coda_norm = model_.final_hc_norm;
      }
      if (coda_norm.valid()) {
        q4_vk_hc_norm(*cb_, *ps_, sc.H, coda_norm, sc.Hn, hn_qx, hn_xsc, T, H_, hc_, eps_);
        cb_->barrier_compute_to_compute();
      }
    }

    // 5. Coda core_end..L_-1 (base slots, DFlash2 tap enabled).
    for (int i = ce; i < L_; ++i) {
      VkBufSlice next_norm{};
      VkBufSlice next_Hn{};
      if (i + 1 < L_) {
        if (!model_.layers[static_cast<size_t>(i + 1)].has_ple) {
          next_norm = model_.layers[static_cast<size_t>(i + 1)].attn_hc_norm;
          next_Hn = sc.Hn;
        }
      } else {
        next_norm = model_.final_hc_norm;
        next_Hn = sc.Hn;
      }
      run_decoder_layer(i, nullptr, T, pos0, verify_m8, sparse_now, max_groups_cap,
                        /*capture_dflash_tap=*/true, next_norm, next_Hn, mrope_pos3_opt, out_chk);
    }
  }

  if (capture_hidden_) {
    q4_vk_hc_down_inj_act(*cb_, *ps_, model_.final_hc_down, nullptr,
                          sc.Hn, hn_qx, hn_xsc, sc.hc_lo, VkBufSlice{}, T, sc);
    cb_->barrier_compute_to_compute();
    q4_vk_hc_up_mix_mean(*cb_, *ps_, model_.final_hc_up, sc.Hn, sc.hc_lo, sc.hidden_out, T, sc);
    cb_->barrier_compute_to_compute();
  }

  // 6. Final HC collapse + LM Head + GPU Suppress + Argmax.
  if (need_logits) {
    if (verify_m8) {
      q4_vk_hc_down_inj_act(*cb_, *ps_, model_.final_hc_down, nullptr,
                            sc.Hn, hn_qx, hn_xsc, sc.hc_lo, VkBufSlice{}, T, sc);
      cb_->barrier_compute_to_compute();
      q4_vk_hc_up_mix_mean(*cb_, *ps_, model_.final_hc_up, sc.Hn, sc.hc_lo, sc.x, T, sc);
      cb_->barrier_compute_to_compute();
      if (sc.ver_x8.valid()) {
        cb_->barrier_compute_to_transfer();
        cb_->copy(sc.x, sc.ver_x8, static_cast<VkDeviceSize>(T) * static_cast<VkDeviceSize>(H_) * sizeof(float));
        cb_->barrier_transfer_to_compute();
      }
      q4_vk_lm_head_logits(*cb_, *ps_, model_.lm_head, sc.x, sc.logits_8, T, sc);
      cb_->barrier_compute_to_compute();
      // Do NOT overwrite sc.logits_8 in-place with -INFINITY: q4_vk_argmax_batch honors
      // sc.suppress_bits directly, keeping raw unmasked logits intact for save_state()/verify_nll().
      q4_vk_argmax_batch(*cb_, *ps_, sc.logits_8, sc.suppress_bits, suppress_active_,
                         sc.arg_val, sc.arg_idx, sc.tok_out, T, V_);
    } else {
      const VkBufSlice hn_last = slice_sub_checked(
          sc.Hn, static_cast<VkDeviceSize>(T - 1) * kHcDim * sizeof(float),
          static_cast<VkDeviceSize>(kHcDim) * sizeof(float));
      const VkBufSlice hn_qx_last =
          hc_is_q8_ ? slice_sub_checked(sc.Hn_qx, static_cast<VkDeviceSize>(T - 1) * 2048u * sizeof(int32_t),
                                        2048u * sizeof(int32_t))
                    : VkBufSlice{};
      const VkBufSlice hn_xsc_last =
          hc_is_q8_ ? slice_sub_checked(sc.Hn_xsc, static_cast<VkDeviceSize>(T - 1) * 256u * sizeof(float),
                                        256u * sizeof(float))
                    : VkBufSlice{};
      q4_vk_hc_down_inj_act(*cb_, *ps_, model_.final_hc_down, nullptr,
                            hn_last, hn_qx_last, hn_xsc_last, sc.hc_lo, VkBufSlice{}, 1, sc);
      cb_->barrier_compute_to_compute();
      q4_vk_hc_up_mix_mean(*cb_, *ps_, model_.final_hc_up, hn_last, sc.hc_lo, sc.x, 1, sc);
      cb_->barrier_compute_to_compute();
      q4_vk_lm_head_logits(*cb_, *ps_, model_.lm_head, sc.x, sc.logits, 1, sc);
      cb_->barrier_compute_to_compute();
      // Keep sc.logits clean (unmasked) for save_state()/state_save(); argmax_batch applies
      // sc.suppress_bits on the fly and get_logits() masks the host copy.
      q4_vk_argmax_batch(*cb_, *ps_, sc.logits, sc.suppress_bits, suppress_active_,
                         sc.arg_val, sc.arg_idx, sc.tok_out, 1, V_);
    }
  }
}

int32_t EngineQwen4Vk::prefill(const std::vector<int32_t>& ids, std::vector<LayerChecksum>* out_chk,
                               float* out_hidden) {
  const int N = static_cast<int>(ids.size());
  if (N <= 0) {
    throw std::invalid_argument("EngineQwen4Vk::prefill requires at least one token");
  }
  if (pos_ + N > max_ctx_) {
    throw std::runtime_error("EngineQwen4Vk::prefill exceeds max_ctx");
  }

  const int chunk_cap = std::min(model_.scratch.max_tokens, (loop_ && loop_->on()) ? loop_max_tokens_ : kTmax);
  const int pos_end = pos_ + N;
  const int dfl_keep_start = std::max(0, pos_end - kDFlashWin);

  auto check_cancel = [&]() {
    if (cancel_flag_.load(std::memory_order_relaxed)) {
      throw std::runtime_error("EngineQwen4Vk::prefill cancelled");
    }
  };

  capture_hidden_ = out_hidden != nullptr;
  struct CaptureReset {
    bool& flag;
    ~CaptureReset() { flag = false; }
  } capture_reset{capture_hidden_};

  int off = 0;
  while (off < N) {
    check_cancel();
    const int T = std::min(chunk_cap, N - off);
    const bool is_last = (off + T == N);

    write_slice(model_.scratch.ids, ids.data() + off, static_cast<size_t>(T) * sizeof(int32_t));
    write_slice(model_.scratch.pos0, &pos_, sizeof(int32_t));
    gather_ple_for_tokens(ids.data() + off, T);

    cb_->begin();
    cb_->barrier_host_to_compute();
    forward_tokens(T, pos_, is_last, is_last ? out_chk : nullptr);
    if (dflash_) {
      if (pos_ + T <= dfl_keep_start) {
        dflash_->set_kv_pos(pos_ + T);
      } else {
        cb_->barrier_compute_to_compute();
        dflash_->commit_kv(*cb_, T, pos_);
      }
    }
    cb_->barrier_compute_to_host();
    cb_->submit_and_wait();
    if (out_hidden) {
      read_slice(model_.scratch.hidden_out, out_hidden + static_cast<size_t>(off) * static_cast<size_t>(H_),
                 static_cast<size_t>(T) * static_cast<size_t>(H_) * sizeof(float));
    }

    update_ple_ctx2_host(ids.data() + off, T);
    record_kv_prefix_tokens(pos_, ids.data() + off, T);
    pos_ += T;
    off += T;

    if (!is_last) {
      check_cancel();
    }
  }

  int32_t next_tok = 0;
  logits_dirty_ = false;
  read_slice(model_.scratch.tok_out, &next_tok, sizeof(int32_t));
  hybrid_.append_tokens(ids.data(), N);
  check_cancel();
  next_tok = resolve_unmasked_greedy_last_tok(next_tok);
  last_tok_out_ = next_tok;
  return next_tok;
}

void EngineQwen4Vk::prefill_pointer(const int32_t* ids, int n_tokens, const int32_t* spans,
                                    int n_spans, float* out, int out_floats) {
  if (pos_ + n_tokens > std::min(max_ctx_, 16384)) {
    throw std::runtime_error("Clef pointer prefill exceeds max_ctx");
  }
  if (spans[0] < 0 || spans[1] <= spans[0] || spans[1] > n_tokens) {
    throw std::invalid_argument("Invalid Clef source span");
  }
  const int fields = n_spans - 1;
  const int source_tokens = spans[1] - spans[0];
  if (source_tokens * fields > 32768) {
    throw std::invalid_argument("Clef source tokens times fields exceeds 32768");
  }
  for (int i = 1; i < n_spans; ++i) {
    const int begin = spans[2 * i], end = spans[2 * i + 1];
    if (begin < spans[2 * i - 1] || end > n_tokens || end <= begin || end - begin != 4) {
      throw std::invalid_argument("Clef queries must be ordered four-token spans after the source");
    }
  }
  constexpr int heads = (kL / 4) * kQsaQHeads;
  const int count = heads * fields * 4 * source_tokens;
  if (out_floats < count) {
    throw std::invalid_argument("Clef pointer output buffer too small");
  }
  for (int i = 0; i < n_tokens; ++i) {
    if (ids[i] < 0 || ids[i] >= V_) throw std::invalid_argument("Invalid Clef token ID");
  }
  if (L_ != kL || n_qsa_base_ != kL / 4) {
    throw std::invalid_argument("Clef requires ten full-attention layers in a 40-layer model");
  }
  for (int lid = 3; lid < L_; lid += 4) {
    if (!model_.layers[static_cast<size_t>(lid)].is_qsa) {
      throw std::invalid_argument("Clef requires full attention at layers 3, 7, ..., 39");
    }
  }

  const auto& pipe = ps_->embedded("shaders/qsa/qsa_pointer", 12, sizeof(PointerCapture::Push));
  const size_t bytes = static_cast<size_t>(count) * sizeof(float);
  yskn_vk::rt::Buffer scores(*ctx_, bytes, yskn_vk::rt::kStorageUsage,
                             yskn_vk::rt::MemKind::Readback, "Clef pointer scores");
  const PointerCapture capture{pipe, scores.full_slice(), spans, fields, pos_};
  pointer_capture_ = &capture;
  struct CaptureReset {
    const PointerCapture*& active;
    ~CaptureReset() { active = nullptr; }
  } reset_capture{pointer_capture_};

  prefill(std::vector<int32_t>(ids, ids + n_tokens));
  read_slice(capture.scores, out, bytes);
  if (!std::all_of(out, out + count, [](float x) { return std::isfinite(x); })) {
    throw std::runtime_error("Nonfinite Clef pointer scores");
  }
}

int32_t EngineQwen4Vk::prefill_multimodal(
    const std::vector<int32_t>& ids,
    const uint16_t* vis_embeds_bf16, int n_vis_toks,
    const std::vector<yskn_q4::GridTHW>& image_grids,
    const std::vector<yskn_q4::GridTHW>& video_grids,
    std::vector<LayerChecksum>* out_chk) {
  if (n_vis_toks == 0 && image_grids.empty() && video_grids.empty()) {
    return prefill(ids, out_chk);
  }
  const int N = static_cast<int>(ids.size());
  if (N <= 0) {
    throw std::invalid_argument("EngineQwen4Vk::prefill_multimodal empty ids");
  }
  if (pos_ + N > max_ctx_) {
    throw std::runtime_error("EngineQwen4Vk::prefill_multimodal exceeds max_ctx");
  }
  if (n_vis_toks > 0 && !vis_embeds_bf16) {
    throw std::invalid_argument("EngineQwen4Vk::prefill_multimodal vis_embeds_bf16 is null");
  }

  std::vector<int64_t> ids64(static_cast<size_t>(N));
  int n_img_placeholders = 0;
  int n_vid_placeholders = 0;
  for (int i = 0; i < N; ++i) {
    const int32_t tid = ids[static_cast<size_t>(i)];
    const bool is_vis_tok = (tid == yskn_q4::kVisImageTokenId || tid == yskn_q4::kVisVideoTokenId);
    if (!is_vis_tok && (tid < 0 || tid >= V_)) {
      throw std::invalid_argument("EngineQwen4Vk::prefill_multimodal token ID out of range: " +
                                  std::to_string(tid));
    }
    ids64[static_cast<size_t>(i)] = static_cast<int64_t>(tid);
    if (ids64[static_cast<size_t>(i)] == yskn_q4::kVisImageTokenId) {
      ++n_img_placeholders;
    } else if (ids64[static_cast<size_t>(i)] == yskn_q4::kVisVideoTokenId) {
      ++n_vid_placeholders;
    }
  }
  const int n_placeholders = n_img_placeholders + n_vid_placeholders;
  if (n_placeholders != n_vis_toks) {
    throw std::invalid_argument("EngineQwen4Vk::prefill_multimodal placeholder count (" +
                                std::to_string(n_placeholders) + ") != n_vis_toks (" +
                                std::to_string(n_vis_toks) + ")");
  }

  auto validate_grids = [](const std::vector<yskn_q4::GridTHW>& grids, const char* kind) -> int64_t {
    int64_t total = 0;
    for (const auto& g : grids) {
      if (g.t <= 0 || g.h <= 0 || g.w <= 0 ||
          (g.h % yskn_q4::kVisMerge) != 0 || (g.w % yskn_q4::kVisMerge) != 0) {
        throw std::invalid_argument(std::string("EngineQwen4Vk::prefill_multimodal invalid ") + kind + " grid_thw");
      }
      const int64_t lh = static_cast<int64_t>(g.h / yskn_q4::kVisMerge);
      const int64_t lw = static_cast<int64_t>(g.w / yskn_q4::kVisMerge);
      if (lh > std::numeric_limits<int64_t>::max() / lw ||
          static_cast<int64_t>(g.t) > std::numeric_limits<int64_t>::max() / (lh * lw)) {
        throw std::invalid_argument(std::string("EngineQwen4Vk::prefill_multimodal ") + kind + " grid_thw overflow");
      }
      const int64_t toks = static_cast<int64_t>(g.t) * lh * lw;
      if (toks > std::numeric_limits<int64_t>::max() - total) {
        throw std::invalid_argument(std::string("EngineQwen4Vk::prefill_multimodal ") + kind + " total tokens overflow");
      }
      total += toks;
    }
    return total;
  };
  if (validate_grids(image_grids, "image") != static_cast<int64_t>(n_img_placeholders)) {
    throw std::invalid_argument("EngineQwen4Vk::prefill_multimodal image_grids token count mismatch");
  }
  if (validate_grids(video_grids, "video") != static_cast<int64_t>(n_vid_placeholders)) {
    throw std::invalid_argument("EngineQwen4Vk::prefill_multimodal video_grids token count mismatch");
  }

  const yskn_q4::MRoPEPositions mrope = yskn_q4::compute_mrope_position_ids(ids64, image_grids, video_grids);
  const int base_rope = pos_ + rope_delta_;
  const int chunk_cap = std::min(model_.scratch.max_tokens, (loop_ && loop_->on()) ? loop_max_tokens_ : kTmax);
  const int pos_end = pos_ + N;
  const int dfl_keep_start = std::max(0, pos_end - kDFlashWin);

  std::unique_ptr<yskn_vk::rt::Buffer> vis_buf;
  if (n_vis_toks > 0) {
    const int vis_cap = std::min(n_vis_toks, chunk_cap);
    const VkDeviceSize vis_bytes =
        static_cast<VkDeviceSize>(vis_cap) * static_cast<VkDeviceSize>(H_) * sizeof(uint16_t);
    vis_buf = std::make_unique<yskn_vk::rt::Buffer>(
        *ctx_, vis_bytes, yskn_vk::rt::kStorageUsage, yskn_vk::rt::MemKind::HostCoherent, "mm_vis");
  }

  std::vector<int32_t> h_mrope3(static_cast<size_t>(3) * static_cast<size_t>(chunk_cap));
  std::vector<int32_t> h_vpos;
  h_vpos.reserve(static_cast<size_t>(chunk_cap));

  auto check_cancel = [&]() {
    if (cancel_flag_.load(std::memory_order_relaxed)) {
      throw std::runtime_error("EngineQwen4Vk::prefill_multimodal cancelled");
    }
  };

  int off = 0;
  int vis_cursor = 0;
  while (off < N) {
    check_cancel();
    const int T = std::min(chunk_cap, N - off);
    const bool is_last = (off + T == N);

    h_vpos.clear();
    for (int t = 0; t < T; ++t) {
      h_mrope3[static_cast<size_t>(t)] =
          base_rope + static_cast<int32_t>(mrope.pos_t[static_cast<size_t>(off + t)]);
      h_mrope3[static_cast<size_t>(T + t)] =
          base_rope + static_cast<int32_t>(mrope.pos_h[static_cast<size_t>(off + t)]);
      h_mrope3[static_cast<size_t>(2 * T + t)] =
          base_rope + static_cast<int32_t>(mrope.pos_w[static_cast<size_t>(off + t)]);
      if (ids64[static_cast<size_t>(off + t)] == yskn_q4::kVisImageTokenId ||
          ids64[static_cast<size_t>(off + t)] == yskn_q4::kVisVideoTokenId) {
        h_vpos.push_back(t);
      }
    }
    const int n_vis_chunk = static_cast<int>(h_vpos.size());

    write_slice(model_.scratch.ids, ids.data() + off, static_cast<size_t>(T) * sizeof(int32_t));
    write_slice(model_.scratch.pos0, &pos_, sizeof(int32_t));
    write_slice(model_.scratch.mrope_pos3, h_mrope3.data(), static_cast<size_t>(3 * T) * sizeof(int32_t));
    gather_ple_for_tokens(ids.data() + off, T);

    VkBufSlice vis_slice{};
    VkBufSlice vpos_slice{};
    if (n_vis_chunk > 0 && vis_buf) {
      const size_t vis_chunk_bytes =
          static_cast<size_t>(n_vis_chunk) * static_cast<size_t>(H_) * sizeof(uint16_t);
      vis_slice = vis_buf->full_slice().sub(0, vis_chunk_bytes);
      write_slice(vis_slice, vis_embeds_bf16 + static_cast<size_t>(vis_cursor) * static_cast<size_t>(H_),
                  vis_chunk_bytes);
      vpos_slice = model_.scratch.vis_pos_idx.sub(0, static_cast<size_t>(n_vis_chunk) * sizeof(int32_t));
      write_slice(vpos_slice, h_vpos.data(), static_cast<size_t>(n_vis_chunk) * sizeof(int32_t));
    }

    cb_->begin();
    cb_->barrier_host_to_compute();
    forward_tokens(T, pos_, is_last, is_last ? out_chk : nullptr, -1, false,
                   model_.scratch.mrope_pos3, vis_slice, vpos_slice, n_vis_chunk);
    if (dflash_) {
      if (pos_ + T <= dfl_keep_start) {
        dflash_->set_kv_pos(pos_ + T);
      } else {
        cb_->barrier_compute_to_compute();
        dflash_->commit_kv(*cb_, T, pos_);
      }
    }
    cb_->barrier_compute_to_host();
    cb_->submit_and_wait();

    update_ple_ctx2_host(ids.data() + off, T);
    record_kv_prefix_tokens(pos_, ids.data() + off, T, 0x517CC1B727220A95ULL);
    pos_ += T;
    vis_cursor += n_vis_chunk;
    off += T;

    if (!is_last) {
      check_cancel();
    }
  }

  rope_delta_ += static_cast<int>(mrope.mrope_position_delta);
  has_multimodal_ = true;

  int32_t next_tok = 0;
  logits_dirty_ = false;
  read_slice(model_.scratch.tok_out, &next_tok, sizeof(int32_t));
  hybrid_.append_tokens(ids.data(), N);
  check_cancel();
  next_tok = resolve_unmasked_greedy_last_tok(next_tok);
  last_tok_out_ = next_tok;
  return next_tok;
}

int32_t EngineQwen4Vk::decode_one(int32_t tok_id, bool /*use_graph*/, bool update_draft) {
  if (pos_ + 1 > max_ctx_) {
    throw std::runtime_error("EngineQwen4Vk::decode_one exceeds max_ctx");
  }

  write_slice(model_.scratch.ids, &tok_id, sizeof(int32_t));
  write_slice(model_.scratch.pos0, &pos_, sizeof(int32_t));
  gather_ple_for_tokens(&tok_id, 1);

  cb_->begin();
  cb_->barrier_host_to_compute();
  forward_tokens(1, pos_, /*need_logits=*/true, nullptr);
  if (dflash_ && update_draft) {
    cb_->barrier_compute_to_compute();
    dflash_->commit_kv(*cb_, 1, pos_);
  }
  cb_->barrier_compute_to_host();
  cb_->submit_and_wait();

  update_ple_ctx2_host(&tok_id, 1);
  hybrid_.append_token(tok_id);
  record_kv_prefix_tokens(pos_, &tok_id, 1);
  pos_ += 1;

  int32_t next_tok = 0;
  logits_dirty_ = false;
  read_slice(model_.scratch.tok_out, &next_tok, sizeof(int32_t));
  next_tok = resolve_unmasked_greedy_last_tok(next_tok);
  last_tok_out_ = next_tok;
  return next_tok;
}

SpecRoundResult EngineQwen4Vk::decode_speculative_round(
    int32_t frontier_tok, int max_draft,
    const int32_t* stop_ids, int n_stop_ids,
    int32_t* out_tokens, int max_out, bool use_graph) {
  SpecRoundResult res{};
  auto is_stop = [&](int32_t id) -> bool {
    for (int i = 0; i < n_stop_ids; ++i) {
      if (stop_ids && stop_ids[i] == id) return true;
    }
    return false;
  };

  if (env_max_draft_ >= 0) {
    max_draft = std::min(max_draft, env_max_draft_);
  }

  if (!dflash_ || max_draft <= 0 || max_out <= 1 || pos_ + kVerifyM > max_ctx_) {
    int32_t nxt = decode_one(frontier_tok, use_graph, /*update_draft=*/true);
    if (samp_cfg_.stochastic()) {
      h_spec_logits_.resize(static_cast<size_t>(V_));
      read_slice(model_.scratch.logits, h_spec_logits_.data(), static_cast<size_t>(V_) * sizeof(float));
      apply_suppress_host(h_spec_logits_.data());
      nxt = yskn_q4::q4_sample_from_logits(h_spec_logits_.data(), V_, samp_cfg_, rng_, spec_dist_scratch_);
      last_tok_out_ = nxt;
    }
    if (out_tokens && max_out > 0) out_tokens[0] = nxt;
    res.n_tokens = 1;
    res.n_drafted = 0;
    res.n_accepted = 0;
    res.stopped = is_stop(nxt);
    return res;
  }

  ensure_verify_buffers();
  auto& sc = model_.scratch;
  const int pos0 = pos_;
  const int draft_cap_req = std::min(kDFlashNumDraft, std::min(max_draft, max_out - 1));

  // 0. Host-side O(1) Prompt & History N-gram Lookup (bypass DFlash2 on long verbatim matches).
  int32_t lookup_cands[kDFlashNumDraft] = {};
  yskn_q4::HybridProposal lprop{};
  const bool use_lookup = hybrid_.try_propose(frontier_tok, draft_cap_req, lookup_cands, lprop);

  int32_t verify_ids[kVerifyM] = {};
  verify_ids[0] = frontier_tok;
  if (use_lookup) {
    for (int k = 0; k < lprop.n_cand; ++k) verify_ids[1 + k] = lookup_cands[k];
    for (int k = lprop.n_cand; k < kDFlashNumDraft; ++k) verify_ids[1 + k] = lookup_cands[lprop.n_cand - 1];
  } else {
    // 1. DFlash2 Q8/BF16 block draft (7 candidate tokens).
    int32_t drafted_buf[kDFlashNumDraft] = {};
    dflash_->draft_block(*cb_, frontier_tok, pos0, drafted_buf, model_.lm_head,
                         sc.suppress_bits, suppress_active_);
    if (cb_->recording()) {
      cb_->submit_and_wait();
    }
    for (int k = 0; k < kDFlashNumDraft; ++k) verify_ids[1 + k] = drafted_buf[k];
  }

  // 2. M=8 read-only target verification forward pass.
  write_slice(sc.ids, verify_ids, sizeof(verify_ids));
  write_slice(sc.pos0, &pos0, sizeof(int32_t));
  gather_ple_for_tokens(verify_ids, kVerifyM);

  cb_->begin();
  cb_->barrier_host_to_compute();
  forward_tokens(kVerifyM, pos0, /*need_logits=*/true, nullptr, -1, /*verify_m8=*/true);
  cb_->barrier_compute_to_host();
  cb_->submit_and_wait();

  int32_t ver_toks[kVerifyM] = {};
  read_slice(sc.tok_out, ver_toks, sizeof(ver_toks));
  const int32_t* drafted = verify_ids + 1;

  // 3. Exact verification + lossless Leviathan et al. (2023) Theorem 1 rejection sampling.
  const int draft_cap = use_lookup ? std::min(lprop.n_cand, draft_cap_req) : draft_cap_req;
  int n_draft_acc = 0;
  bool hit_stop = false;
  int n_emit = 0;
  int32_t final_emitted_tok = ver_toks[0];

  if (!samp_cfg_.stochastic()) {
    auto pick_unmasked_slot = [&](int slot, int32_t gpu_tok) -> int32_t {
      if (!suppress_active_) return gpu_tok;
      if (gpu_tok >= 0 && gpu_tok < V_ && !suppress_mask_[static_cast<size_t>(gpu_tok)]) {
        return gpu_tok;
      }
      h_spec_logits_.resize(static_cast<size_t>(V_));
      compute_slot_logits_to_host(slot, h_spec_logits_.data());
      return argmax_unmasked_host(h_spec_logits_.data());
    };
    for (int k = 0; k < draft_cap; ++k) {
      const int32_t tok = pick_unmasked_slot(k, ver_toks[k]);
      if (out_tokens) out_tokens[n_emit] = tok;
      final_emitted_tok = tok;
      ++n_emit;
      if (is_stop(tok)) {
        hit_stop = true;
        break;
      }
      if (tok == drafted[k]) {
        ++n_draft_acc;
      } else {
        break;
      }
    }
    if (!hit_stop && n_draft_acc == draft_cap && n_emit < max_out) {
      const int32_t bonus_tok = pick_unmasked_slot(draft_cap, ver_toks[draft_cap]);
      if (out_tokens) out_tokens[n_emit] = bonus_tok;
      final_emitted_tok = bonus_tok;
      ++n_emit;
      if (is_stop(bonus_tok)) hit_stop = true;
    }
  } else {
    h_spec_logits_.resize(static_cast<size_t>(V_));
    for (int k = 0; k < draft_cap; ++k) {
      compute_slot_logits_to_host(k, h_spec_logits_.data());
      const yskn_q4::Q4SpecAcceptResult vr = yskn_q4::q4_speculative_verify_slot(
          h_spec_logits_.data(), V_, drafted[k], samp_cfg_, rng_, spec_dist_scratch_);
      if (out_tokens) out_tokens[n_emit] = vr.token;
      final_emitted_tok = vr.token;
      ++n_emit;
      if (vr.accepted) {
        ++n_draft_acc;
        if (is_stop(vr.token)) {
          hit_stop = true;
          break;
        }
      } else {
        if (is_stop(vr.token)) hit_stop = true;
        break;
      }
    }
    if (!hit_stop && n_draft_acc == draft_cap && n_emit < max_out) {
      compute_slot_logits_to_host(draft_cap, h_spec_logits_.data());
      const int32_t bonus_tok = yskn_q4::q4_sample_from_logits(
          h_spec_logits_.data(), V_, samp_cfg_, rng_, spec_dist_scratch_);
      if (out_tokens) out_tokens[n_emit] = bonus_tok;
      final_emitted_tok = bonus_tok;
      ++n_emit;
      if (is_stop(bonus_tok)) hit_stop = true;
    }
  }

  if (use_lookup) {
    hybrid_.observe_lookup_result(lprop, draft_cap, n_draft_acc);
  } else {
    hybrid_.observe_dflash_result(draft_cap, n_draft_acc);
  }

  // 4. Single-submission batched commit (GDN + QSA rollback/restore + PLE conv + loop think + DFlash2 KV).
  const int32_t n_commit = n_emit;
  write_slice(sc.n_commit, &n_commit, sizeof(int32_t));

  const VkDeviceSize qkvz8_stride = static_cast<VkDeviceSize>(kVerifyM) * kGdnConvCh * sizeof(float);
  const VkDeviceSize q8_stride = static_cast<VkDeviceSize>(kVerifyM) * 2048u * sizeof(float);
  const VkDeviceSize k8_stride = static_cast<VkDeviceSize>(kVerifyM) * 2048u * sizeof(float);
  const VkDeviceSize v8_stride = static_cast<VkDeviceSize>(kVerifyM) * 4096u * sizeof(float);
  const VkDeviceSize b8_stride = static_cast<VkDeviceSize>(kVerifyM) * kGdnVHeads * sizeof(float);
  const VkDeviceSize g8_stride = static_cast<VkDeviceSize>(kVerifyM) * kGdnVHeads * sizeof(float);

  cb_->begin();
  cb_->barrier_host_to_compute();

  auto commit_gdn_slot = [&](int gdn_idx, const VkBufSlice& conv_st, const VkBufSlice& S_st) {
    const size_t gi = static_cast<size_t>(gdn_idx);
    q4_vk_gdn_commit_layer(*cb_, *ps_,
                           slice_sub_checked(sc.ver_gdn_qkvz8, gi * qkvz8_stride, qkvz8_stride),
                           slice_sub_checked(sc.ver_gdn_q8, gi * q8_stride, q8_stride),
                           slice_sub_checked(sc.ver_gdn_k8, gi * k8_stride, k8_stride),
                           slice_sub_checked(sc.ver_gdn_v8, gi * v8_stride, v8_stride),
                           slice_sub_checked(sc.ver_gdn_b8, gi * b8_stride, b8_stride),
                           slice_sub_checked(sc.ver_gdn_g8, gi * g8_stride, g8_stride),
                           conv_st, S_st, n_commit);
  };

  for (const auto& lw : model_.layers) {
    if (!lw.is_qsa) {
      commit_gdn_slot(lw.gdn_idx, lw.gdn_conv_st, lw.gdn_S);
    } else if (lw.qsa_idx >= 0 && static_cast<size_t>(lw.qsa_idx) < sc.ver_qsa.size()) {
      q4_vk_qsa_verify_restore(*cb_, *ps_, lw.rotg4,
                               lw.idx_tail_k, lw.idx_tail_pos0, lw.idx_tail_len,
                               sc.ver_qsa[static_cast<size_t>(lw.qsa_idx)], pos0, n_commit);
    }
  }
  for (const auto& pass_slots : model_.loop_slots) {
    for (const auto& sl : pass_slots) {
      if (!sl.is_qsa) {
        commit_gdn_slot(sl.gdn_slot_idx, sl.gdn_conv_st, sl.gdn_S);
      } else if (sl.qsa_slot_idx >= 0 && static_cast<size_t>(sl.qsa_slot_idx) < sc.ver_qsa.size()) {
        q4_vk_qsa_verify_restore(*cb_, *ps_, sl.rotg4,
                                 sl.idx_tail_k, sl.idx_tail_pos0, sl.idx_tail_len,
                                 sc.ver_qsa[static_cast<size_t>(sl.qsa_slot_idx)], pos0, n_commit);
      }
    }
  }
  if (ple_layer_idx_ >= 0 && model_.layers[static_cast<size_t>(ple_layer_idx_)].ple_conv_st.valid()) {
    const VkBufSlice gvn8 = sc.ver_ple_gvn8.valid() ? sc.ver_ple_gvn8 : sc.ple_gvn;
    q4_vk_ple_commit_conv(*cb_, *ps_, model_.layers[static_cast<size_t>(ple_layer_idx_)].ple_conv_st, gvn8, n_commit);
  }
  if (loop_ && loop_->on()) {
    loop_->commit_think_mask(*cb_, n_commit);
  }
  cb_->barrier_compute_to_compute();
  dflash_->commit_kv(*cb_, n_commit, pos0);
  cb_->barrier_compute_to_host();
  cb_->submit_and_wait();
  dflash_->set_kv_pos(pos0 + n_commit);

  update_ple_ctx2_host(verify_ids, n_commit);
  hybrid_.append_tokens(verify_ids, n_commit);
  record_kv_prefix_tokens(pos0, verify_ids, n_commit);

  pos_ = pos0 + n_commit;
  logits_dirty_ = true;
  last_logits_slot_ = n_commit - 1;
  last_tok_out_ = final_emitted_tok;

  res.n_tokens = n_emit;
  res.n_drafted = draft_cap;
  res.n_accepted = n_draft_acc;
  res.stopped = hit_stop;
  return res;
}

void EngineQwen4Vk::get_logits(std::vector<float>& out) {
  if (logits_dirty_) {
    materialize_dirty_logits();
  }
  out.resize(static_cast<size_t>(V_));
  read_slice(model_.scratch.logits, out.data(), static_cast<size_t>(V_) * sizeof(float));
  apply_suppress_host(out.data());
}

void EngineQwen4Vk::commit_verify_tokens(const int32_t* ids_batch, int n_commit, int pos0) {
  auto& sc = model_.scratch;
  const int32_t nc = static_cast<int32_t>(n_commit);
  write_slice(sc.n_commit, &nc, sizeof(int32_t));

  const VkDeviceSize qkvz8_stride = static_cast<VkDeviceSize>(kVerifyM) * kGdnConvCh * sizeof(float);
  const VkDeviceSize q8_stride = static_cast<VkDeviceSize>(kVerifyM) * 2048u * sizeof(float);
  const VkDeviceSize k8_stride = static_cast<VkDeviceSize>(kVerifyM) * 2048u * sizeof(float);
  const VkDeviceSize v8_stride = static_cast<VkDeviceSize>(kVerifyM) * 4096u * sizeof(float);
  const VkDeviceSize b8_stride = static_cast<VkDeviceSize>(kVerifyM) * kGdnVHeads * sizeof(float);
  const VkDeviceSize g8_stride = static_cast<VkDeviceSize>(kVerifyM) * kGdnVHeads * sizeof(float);

  cb_->begin();
  cb_->barrier_host_to_compute();

  auto commit_gdn_slot = [&](int gdn_idx, const VkBufSlice& conv_st, const VkBufSlice& S_st) {
    const size_t gi = static_cast<size_t>(gdn_idx);
    q4_vk_gdn_commit_layer(*cb_, *ps_,
                           slice_sub_checked(sc.ver_gdn_qkvz8, gi * qkvz8_stride, qkvz8_stride),
                           slice_sub_checked(sc.ver_gdn_q8, gi * q8_stride, q8_stride),
                           slice_sub_checked(sc.ver_gdn_k8, gi * k8_stride, k8_stride),
                           slice_sub_checked(sc.ver_gdn_v8, gi * v8_stride, v8_stride),
                           slice_sub_checked(sc.ver_gdn_b8, gi * b8_stride, b8_stride),
                           slice_sub_checked(sc.ver_gdn_g8, gi * g8_stride, g8_stride),
                           conv_st, S_st, nc);
  };

  for (const auto& lw : model_.layers) {
    if (!lw.is_qsa) {
      commit_gdn_slot(lw.gdn_idx, lw.gdn_conv_st, lw.gdn_S);
    } else if (lw.qsa_idx >= 0 && static_cast<size_t>(lw.qsa_idx) < sc.ver_qsa.size()) {
      q4_vk_qsa_verify_restore(*cb_, *ps_, lw.rotg4,
                               lw.idx_tail_k, lw.idx_tail_pos0, lw.idx_tail_len,
                               sc.ver_qsa[static_cast<size_t>(lw.qsa_idx)], pos0, nc);
    }
  }
  for (const auto& pass_slots : model_.loop_slots) {
    for (const auto& sl : pass_slots) {
      if (!sl.is_qsa) {
        commit_gdn_slot(sl.gdn_slot_idx, sl.gdn_conv_st, sl.gdn_S);
      } else if (sl.qsa_slot_idx >= 0 && static_cast<size_t>(sl.qsa_slot_idx) < sc.ver_qsa.size()) {
        q4_vk_qsa_verify_restore(*cb_, *ps_, sl.rotg4,
                                 sl.idx_tail_k, sl.idx_tail_pos0, sl.idx_tail_len,
                                 sc.ver_qsa[static_cast<size_t>(sl.qsa_slot_idx)], pos0, nc);
      }
    }
  }
  if (ple_layer_idx_ >= 0 && model_.layers[static_cast<size_t>(ple_layer_idx_)].ple_conv_st.valid()) {
    const VkBufSlice gvn8 = sc.ver_ple_gvn8.valid() ? sc.ver_ple_gvn8 : sc.ple_gvn;
    q4_vk_ple_commit_conv(*cb_, *ps_, model_.layers[static_cast<size_t>(ple_layer_idx_)].ple_conv_st, gvn8, nc);
  }
  if (loop_ && loop_->on()) {
    loop_->commit_think_mask(*cb_, nc);
  }
  if (dflash_) {
    cb_->barrier_compute_to_compute();
    dflash_->commit_kv(*cb_, nc, pos0);
  }
  cb_->barrier_compute_to_host();
  cb_->submit_and_wait();
  if (dflash_) {
    dflash_->set_kv_pos(pos0 + nc);
  }

  update_ple_ctx2_host(ids_batch, n_commit);
  hybrid_.append_tokens(ids_batch, n_commit);
  record_kv_prefix_tokens(pos0, ids_batch, n_commit);
  pos_ = pos0 + n_commit;
}

void EngineQwen4Vk::verify_batch_logits(
    const int32_t* tokens, int32_t n,
    float* logits_out, int32_t* argmax_out, float* top1_val_out) {
  if (!tokens || n < 1 || n > kVerifyM) {
    throw std::invalid_argument("EngineQwen4Vk::verify_batch_logits requires 1 <= n <= 8 and non-null tokens");
  }
  if (!logits_out && !argmax_out && !top1_val_out) {
    throw std::invalid_argument("EngineQwen4Vk::verify_batch_logits requires at least one non-null output buffer");
  }
  for (int32_t i = 0; i < n; ++i) {
    if (tokens[i] < 0 || tokens[i] >= V_) {
      throw std::invalid_argument("EngineQwen4Vk::verify_batch_logits token ID out of range: " +
                                  std::to_string(tokens[i]));
    }
  }
  if (pos_ + n > max_ctx_) {
    throw std::runtime_error("EngineQwen4Vk::verify_batch_logits exceeds max_ctx");
  }
  if (cancel_flag_.load(std::memory_order_relaxed)) {
    throw std::runtime_error("EngineQwen4Vk::verify_batch_logits cancelled");
  }

  auto scan_row_top1 = [&](const float* row, int32_t& out_id, float& out_val) {
    int32_t best_id = -1;
    float best_val = 0.0f;
    const bool check_mask = suppress_active_ && static_cast<int>(suppress_mask_.size()) >= V_;
    for (int v = 0; v < V_; ++v) {
      if (check_mask && suppress_mask_[static_cast<size_t>(v)]) continue;
      const float x = row[v];
      if (!std::isfinite(x)) continue;
      if (best_id < 0 || x > best_val) {
        best_id = static_cast<int32_t>(v);
        best_val = x;
      }
    }
    if (best_id < 0) {
      best_id = argmax_unmasked_host(row);
      best_val = (best_id >= 0 && best_id < V_) ? row[best_id] : std::numeric_limits<float>::quiet_NaN();
    }
    out_id = best_id;
    out_val = best_val;
  };

  if (pos_ + kVerifyM <= max_ctx_ && (!(loop_ && loop_->on()) || loop_max_tokens_ >= kVerifyM)) {
    ensure_verify_buffers();
    auto& sc = model_.scratch;
    int32_t ids8[kVerifyM] = {};
    for (int i = 0; i < n; ++i) ids8[i] = tokens[i];
    for (int i = n; i < kVerifyM; ++i) ids8[i] = tokens[n - 1];

    const int pos0 = pos_;
    write_slice(sc.ids, ids8, sizeof(ids8));
    write_slice(sc.pos0, &pos0, sizeof(int32_t));
    gather_ple_for_tokens(ids8, kVerifyM);

    cb_->begin();
    cb_->barrier_host_to_compute();
    forward_tokens(kVerifyM, pos0, /*need_logits=*/true, nullptr, -1, /*verify_m8=*/true);
    cb_->barrier_compute_to_host();
    cb_->submit_and_wait();

    int32_t last_best_id = 0;
    if (logits_out || top1_val_out || suppress_active_) {
      if (!logits_out) h_spec_logits_.resize(static_cast<size_t>(V_));
      for (int k = 0; k < n; ++k) {
        float* row = logits_out ? (logits_out + static_cast<size_t>(k) * static_cast<size_t>(V_))
                                : h_spec_logits_.data();
        compute_slot_logits_to_host(k, row, /*apply_suppress=*/true);
        int32_t best_id = 0;
        float best_val = 0.0f;
        scan_row_top1(row, best_id, best_val);
        if (argmax_out) argmax_out[k] = best_id;
        if (top1_val_out) top1_val_out[k] = best_val;
        last_best_id = best_id;
      }
    } else {
      int32_t ver_toks[kVerifyM] = {};
      read_slice(sc.tok_out, ver_toks, sizeof(ver_toks));
      for (int k = 0; k < n; ++k) {
        if (argmax_out) argmax_out[k] = ver_toks[k];
        last_best_id = ver_toks[k];
      }
    }

    commit_verify_tokens(ids8, n, pos0);
    logits_dirty_ = true;
    last_logits_slot_ = n - 1;
    last_tok_out_ = last_best_id;
    return;
  }

  if (!logits_out && top1_val_out) h_spec_logits_.resize(static_cast<size_t>(V_));
  for (int k = 0; k < n; ++k) {
    const int32_t nxt = decode_one(tokens[k], /*use_graph=*/false, /*update_draft=*/true);
    if (logits_out || top1_val_out) {
      if (logits_dirty_) materialize_dirty_logits();
      float* row = logits_out ? (logits_out + static_cast<size_t>(k) * static_cast<size_t>(V_))
                              : h_spec_logits_.data();
      read_slice(model_.scratch.logits, row, static_cast<size_t>(V_) * sizeof(float));
      apply_suppress_host(row);
      int32_t best_id = 0;
      float best_val = 0.0f;
      scan_row_top1(row, best_id, best_val);
      if (argmax_out) argmax_out[k] = best_id;
      if (top1_val_out) top1_val_out[k] = best_val;
    } else if (argmax_out) {
      argmax_out[k] = nxt;
    }
  }
}

void EngineQwen4Vk::verify_nll(
    const int32_t* tokens, int32_t n_tokens, int32_t eval_start,
    float* nll_out, int32_t* argmax_out, float* margin_out,
    int32_t* nonfinite_out) {
  if (!tokens || n_tokens < 2 || eval_start < 0 || eval_start >= n_tokens - 1) {
    throw std::invalid_argument("EngineQwen4Vk::verify_nll requires n_tokens >= 2 and 0 <= eval_start < n_tokens - 1");
  }
  if (!nll_out && !argmax_out && !margin_out && !nonfinite_out) {
    throw std::invalid_argument("EngineQwen4Vk::verify_nll requires at least one non-null output buffer");
  }
  for (int32_t i = 0; i < n_tokens; ++i) {
    if (tokens[i] < 0 || tokens[i] >= V_) {
      throw std::invalid_argument("EngineQwen4Vk::verify_nll token ID out of range: " + std::to_string(tokens[i]));
    }
  }
  const int32_t n_feed = n_tokens - 1;
  if (pos_ + n_feed > max_ctx_) {
    throw std::runtime_error("EngineQwen4Vk::verify_nll exceeds max_ctx");
  }
  if (cancel_flag_.load(std::memory_order_relaxed)) {
    throw std::runtime_error("EngineQwen4Vk::verify_nll cancelled");
  }

  if (eval_start > 0) {
    std::vector<int32_t> prefix(tokens, tokens + eval_start);
    (void)prefill(prefix, nullptr);
  }

  h_spec_logits_.resize(static_cast<size_t>(V_));
  const int32_t n_eval = n_tokens - eval_start - 1;
  int64_t total_nonfinite = 0;

  auto eval_row = [&](const float* logits, int32_t target, int32_t out_i) {
    double top1_val = -std::numeric_limits<double>::infinity();
    double top2_val = -std::numeric_limits<double>::infinity();
    int32_t top1_id = 0;
    int64_t row_nf = 0;
    for (int v = 0; v < V_; ++v) {
      const float xf = logits[v];
      if (!std::isfinite(xf)) {
        ++row_nf;
        continue;
      }
      const double x = static_cast<double>(xf);
      if (x > top1_val) {
        top2_val = top1_val;
        top1_val = x;
        top1_id = static_cast<int32_t>(v);
      } else if (x > top2_val) {
        top2_val = x;
      }
    }
    if (row_nf > 0) {
      const int64_t cap = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
      total_nonfinite = std::min<int64_t>(cap, total_nonfinite + row_nf);
      if (nll_out) nll_out[out_i] = std::numeric_limits<float>::quiet_NaN();
      if (argmax_out) argmax_out[out_i] = top1_id;
      if (margin_out) margin_out[out_i] = std::numeric_limits<float>::quiet_NaN();
      return;
    }
    if (nll_out) {
      double sum_exp = 0.0;
      for (int v = 0; v < V_; ++v) {
        sum_exp += std::exp(static_cast<double>(logits[v]) - top1_val);
      }
      const double lse = top1_val + std::log(sum_exp);
      double nll = lse - static_cast<double>(logits[target]);
      if (nll < 0.0 && nll > -1e-6) nll = 0.0;
      nll_out[out_i] = static_cast<float>(nll);
    }
    if (argmax_out) argmax_out[out_i] = top1_id;
    if (margin_out) {
      margin_out[out_i] = (V_ >= 2 && std::isfinite(top2_val))
                              ? static_cast<float>(top1_val - top2_val)
                              : 0.0f;
    }
  };

  int32_t done = 0;
  while (done < n_eval) {
    if (cancel_flag_.load(std::memory_order_relaxed)) {
      throw std::runtime_error("EngineQwen4Vk::verify_nll cancelled");
    }
    const int chunk = std::min<int>(kVerifyM, n_eval - done);
    const int32_t* chunk_toks = tokens + eval_start + done;

    if (pos_ + kVerifyM <= max_ctx_ && (!(loop_ && loop_->on()) || loop_max_tokens_ >= kVerifyM)) {
      ensure_verify_buffers();
      auto& sc = model_.scratch;
      int32_t ids8[kVerifyM] = {};
      for (int i = 0; i < chunk; ++i) ids8[i] = chunk_toks[i];
      for (int i = chunk; i < kVerifyM; ++i) ids8[i] = chunk_toks[chunk - 1];

      const int pos0 = pos_;
      write_slice(sc.ids, ids8, sizeof(ids8));
      write_slice(sc.pos0, &pos0, sizeof(int32_t));
      gather_ple_for_tokens(ids8, kVerifyM);

      cb_->begin();
      cb_->barrier_host_to_compute();
      forward_tokens(kVerifyM, pos0, /*need_logits=*/true, nullptr, -1, /*verify_m8=*/true);
      cb_->barrier_compute_to_host();
      cb_->submit_and_wait();

      for (int k = 0; k < chunk; ++k) {
        compute_slot_logits_to_host(k, h_spec_logits_.data(), /*apply_suppress=*/false);
        eval_row(h_spec_logits_.data(), tokens[eval_start + done + k + 1], done + k);
      }
      commit_verify_tokens(ids8, chunk, pos0);
      logits_dirty_ = true;
      last_logits_slot_ = chunk - 1;
      last_tok_out_ = argmax_unmasked_host(h_spec_logits_.data());
    } else {
      for (int k = 0; k < chunk; ++k) {
        (void)decode_one(chunk_toks[k], /*use_graph=*/false, /*update_draft=*/true);
        if (logits_dirty_) materialize_dirty_logits();
        read_slice(model_.scratch.logits, h_spec_logits_.data(), static_cast<size_t>(V_) * sizeof(float));
        eval_row(h_spec_logits_.data(), tokens[eval_start + done + k + 1], done + k);
      }
    }
    done += chunk;
  }

  if (nonfinite_out) {
    *nonfinite_out = static_cast<int32_t>(total_nonfinite);
  }
}

}  // namespace yskn_q4_vk
