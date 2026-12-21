// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Native Vulkan Qwen4-35B-A3B C99 ABI Implementation (`libyskn_qwen4.so`).
// Exports the `YSKN_Q4_API` symbols in `include/yskn_qwen4_abi.h` and `runtime/yskn_qwen4.map`.
// Zero CUDA/HIP dependencies.
#include "../../include/yskn_qwen4_abi.h"
#include "engine_qwen4_vk.hpp"
#include "runtime/buffers.hpp"
#include "runtime/pipelines.hpp"
#include "runtime/transfer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct yskn_q4_engine {
  std::unique_ptr<yskn_q4_vk::EngineQwen4Vk> eng;
  int32_t device = 0;
  int32_t default_use_graph = 1;
  float temperature = 0.0f;
  float top_p = 1.0f;
  int32_t top_k = 0;
  float min_p = 0.0f;
  uint64_t seed = 0;
};

namespace {

thread_local std::string g_last_error;

inline void clear_err() { g_last_error.clear(); }

inline int32_t set_err(int32_t code, const std::string& msg) {
  g_last_error = msg;
  return code;
}

inline int32_t map_vk_error(const yskn_vk::rt::VkError& ex) {
  g_last_error = ex.what();
  if (ex.result == VK_ERROR_OUT_OF_DEVICE_MEMORY) return YSKN_Q4_ERR_OOM_VRAM;
  if (ex.result == VK_ERROR_OUT_OF_HOST_MEMORY) return YSKN_Q4_ERR_OOM_HOST;
  return YSKN_Q4_ERR_CUDA;
}

inline int32_t map_exception(const std::exception& ex) {
  if (const auto* vke = dynamic_cast<const yskn_vk::rt::VkError*>(&ex)) {
    return map_vk_error(*vke);
  }
  if (dynamic_cast<const std::invalid_argument*>(&ex) != nullptr) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, ex.what());
  }
  const std::string s = ex.what();
  g_last_error = s;
  if (s.find("exceeds max_ctx") != std::string::npos) return YSKN_Q4_ERR_CTX_FULL;
  if (s.find("cancelled") != std::string::npos) return YSKN_Q4_ERR_CANCELLED;
  if (s.find("Cannot open file") != std::string::npos || s.find("cannot open") != std::string::npos ||
      s.find("not found") != std::string::npos) {
    return YSKN_Q4_ERR_IO;
  }
  if (s.find("Invalid") != std::string::npos || s.find("Missing") != std::string::npos ||
      s.find("Truncated") != std::string::npos || s.find("Unsupported") != std::string::npos ||
      s.find("q4_loop: invalid") != std::string::npos || s.find("q4_loop: missing") != std::string::npos ||
      s.find("q4_loop: unrecognized") != std::string::npos || s.find("q4_loop: unsupported") != std::string::npos) {
    return YSKN_Q4_ERR_FORMAT;
  }
  if (s.find("out of host memory") != std::string::npos) return YSKN_Q4_ERR_OOM_HOST;
  if (s.find("out of memory") != std::string::npos) return YSKN_Q4_ERR_OOM_VRAM;
  if (s.find("Vulkan") != std::string::npos || s.find("VK_ERROR") != std::string::npos ||
      s.find("SPIR-V") != std::string::npos) {
    return YSKN_Q4_ERR_CUDA;
  }
  return YSKN_Q4_ERR_INTERNAL;
}

}  // namespace

extern "C" {

YSKN_Q4_API yskn_q4_engine* yskn_q4_create(const yskn_q4_create_params* params) {
  clear_err();
  if (!params || params->struct_size < sizeof(yskn_q4_create_params)) {
    set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid yskn_q4_create_params or struct_size");
    return nullptr;
  }
  if (!params->yq4_path || !params->yq4_path[0] || !params->ple_path || !params->ple_path[0]) {
    set_err(YSKN_Q4_ERR_INVALID_ARG, "yq4_path and ple_path are required");
    return nullptr;
  }
  const int max_ctx = (params->max_ctx > 0) ? params->max_ctx : 32768;
  const int dev = (params->device >= 0) ? params->device : 0;
  // Pass -1 when device == 0 so YSKN_VK_DEVICE or non-CPU Vulkan device auto-selection applies.
  const int vk_dev_idx = (params->device > 0) ? params->device : -1;
  const bool use_rotg4 = (params->kv_mode != YSKN_Q4_KV_BF16);
  std::string draft_path;
  if (params->draft_path && params->draft_path[0] &&
      (params->draft_mode == YSKN_Q4_DRAFT_DFLASH2 || params->draft_mode == YSKN_Q4_DRAFT_NONE)) {
    draft_path = params->draft_path;
  }

  try {
    auto handle = std::make_unique<yskn_q4_engine>();
    handle->device = dev;
    handle->eng = std::make_unique<yskn_q4_vk::EngineQwen4Vk>(
        params->yq4_path, params->ple_path, max_ctx, use_rotg4, draft_path, params->ple_mode, vk_dev_idx);
    handle->default_use_graph = params->use_graph ? 1 : 0;
    return handle.release();
  } catch (const std::exception& ex) {
    map_exception(ex);
    return nullptr;
  } catch (...) {
    set_err(YSKN_Q4_ERR_INTERNAL, "Unknown C++ exception in yskn_q4_create");
    return nullptr;
  }
}

YSKN_Q4_API void yskn_q4_free(yskn_q4_engine* e) {
  if (!e) return;
  try {
    delete e;
  } catch (...) {
  }
}

YSKN_Q4_API int32_t yskn_q4_reset(yskn_q4_engine* e) {
  clear_err();
  if (!e || !e->eng) return set_err(YSKN_Q4_ERR_INVALID_ARG, "Null engine handle");
  try {
    e->eng->reset();
    return YSKN_Q4_OK;
  } catch (const std::exception& ex) {
    return map_exception(ex);
  }
}

YSKN_Q4_API int32_t yskn_q4_prefill(yskn_q4_engine* e,
                                    const int32_t* ids,
                                    int32_t n_ids,
                                    int32_t* out_next_tok) {
  clear_err();
  if (!e || !e->eng || !ids || n_ids <= 0) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid prefill arguments");
  }
  try {
    e->eng->clear_cancel();
    std::vector<int32_t> v(ids, ids + n_ids);
    const int32_t nxt = e->eng->prefill(v, nullptr);
    if (out_next_tok) *out_next_tok = nxt;
    return YSKN_Q4_OK;
  } catch (const std::exception& ex) {
    return map_exception(ex);
  }
}

YSKN_Q4_API int32_t yskn_q4_prefill_hidden(yskn_q4_engine* e,
                                           const int32_t* ids,
                                           int32_t n_ids,
                                           float* out_hidden,
                                           int64_t out_capacity,
                                           int32_t* out_next_tok) {
  clear_err();
  if (!e || !e->eng || !ids || n_ids <= 0 || n_ids > 16384 || !out_hidden ||
      out_capacity < static_cast<int64_t>(n_ids) * e->eng->hidden_size()) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid prefill_hidden arguments");
  }
  if (n_ids > std::min(e->eng->max_ctx(), 16384) - e->eng->position()) {
    return set_err(YSKN_Q4_ERR_CTX_FULL, "Clef prefill exceeds max_ctx");
  }
  for (int i = 0; i < n_ids; ++i) {
    if (ids[i] < 0 || ids[i] >= e->eng->vocab_size())
      return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid Clef token ID");
  }
  try {
    e->eng->clear_cancel();
    std::vector<int32_t> v(ids, ids + n_ids);
    const int32_t nxt = e->eng->prefill(v, nullptr, out_hidden);
    if (out_next_tok) *out_next_tok = nxt;
    return YSKN_Q4_OK;
  } catch (const std::exception& ex) {
    return map_exception(ex);
  }
}

YSKN_Q4_API int32_t yskn_qwen4_prefill_pointer(yskn_q4_engine* e,
                                               const int32_t* ids,
                                               int32_t n_tokens,
                                               const int32_t* spans,
                                               int32_t n_spans,
                                               float* out,
                                               int32_t out_floats) {
  clear_err();
  if (!e || !e->eng || !ids || n_tokens <= 0 || n_tokens > 16384 ||
      !spans || n_spans < 2 || n_spans > 33 || !out) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid prefill_pointer arguments");
  }
  try {
    e->eng->clear_cancel();
    e->eng->prefill_pointer(ids, n_tokens, spans, n_spans, out, out_floats);
    return YSKN_Q4_OK;
  } catch (const std::exception& ex) {
    return map_exception(ex);
  }
}

YSKN_Q4_API int32_t yskn_q4_step(yskn_q4_engine* e,
                                 int32_t tok_id,
                                 int32_t use_graph,
                                 int32_t* out_next_tok) {
  clear_err();
  if (!e || !e->eng) return set_err(YSKN_Q4_ERR_INVALID_ARG, "Null engine handle");
  try {
    const int32_t nxt = e->eng->decode_one(tok_id, use_graph != 0);
    if (out_next_tok) *out_next_tok = nxt;
    return YSKN_Q4_OK;
  } catch (const std::exception& ex) {
    return map_exception(ex);
  }
}

YSKN_Q4_API int32_t yskn_q4_step_draft(yskn_q4_engine* e,
                                       int32_t frontier_tok,
                                       int32_t max_draft,
                                       const int32_t* stop_ids,
                                       int32_t n_stop_ids,
                                       int32_t* out_tokens,
                                       int32_t max_out,
                                       yskn_q4_draft_out* out_info) {
  clear_err();
  if (!e || !e->eng || !out_tokens || max_out <= 0 || !out_info) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid step_draft arguments");
  }
  try {
    if (e->eng->is_cancelled()) return set_err(YSKN_Q4_ERR_CANCELLED, "Cancelled");
    const auto r = e->eng->decode_speculative_round(
        frontier_tok, max_draft, stop_ids, std::max<int32_t>(0, n_stop_ids),
        out_tokens, max_out, e->default_use_graph != 0);
    out_info->n_tokens = r.n_tokens;
    out_info->n_drafted = r.n_drafted;
    out_info->n_accepted = r.n_accepted;
    out_info->stopped = r.stopped ? 1 : 0;
    return YSKN_Q4_OK;
  } catch (const std::exception& ex) {
    return map_exception(ex);
  }
}

YSKN_Q4_API int32_t yskn_q4_get_logits(yskn_q4_engine* e,
                                       float* out_logits,
                                       int32_t vocab_size) {
  clear_err();
  if (!e || !e->eng || !out_logits || vocab_size < e->eng->vocab_size()) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid get_logits arguments");
  }
  try {
    std::vector<float> tmp;
    e->eng->get_logits(tmp);
    std::memcpy(out_logits, tmp.data(), static_cast<size_t>(e->eng->vocab_size()) * sizeof(float));
    return YSKN_Q4_OK;
  } catch (const std::exception& ex) {
    return map_exception(ex);
  }
}

YSKN_Q4_API int32_t yskn_q4_selfcheck(yskn_q4_engine* e,
                                      const int32_t* prompt_ids,
                                      int32_t n_prompt,
                                      int32_t n_steps,
                                      int32_t* out_gen_ids,
                                      yskn_q4_layer_checksum* out_chks,
                                      int32_t max_chks,
                                      int32_t* out_n_chks) {
  clear_err();
  if (!e || !e->eng || !prompt_ids || n_prompt <= 0 || n_steps <= 0 || !out_gen_ids) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid selfcheck arguments");
  }
  try {
    e->eng->reset();
    std::vector<int32_t> pids(prompt_ids, prompt_ids + n_prompt);
    std::vector<yskn_q4_vk::LayerChecksum> chks;
    int32_t tok = e->eng->prefill(pids, (out_chks && max_chks > 0) ? &chks : nullptr);
    out_gen_ids[0] = tok;
    for (int32_t s = 1; s < n_steps; ++s) {
      tok = e->eng->decode_one(tok, e->default_use_graph != 0);
      out_gen_ids[s] = tok;
    }
    const size_t n = std::min<size_t>(chks.size(), static_cast<size_t>(std::max<int32_t>(0, max_chks)));
    if (out_n_chks) *out_n_chks = static_cast<int32_t>(n);
    if (out_chks && max_chks > 0) {
      for (size_t i = 0; i < n; ++i) {
        out_chks[i].layer = chks[i].layer;
        out_chks[i].rms = chks[i].rms;
        out_chks[i].sum = chks[i].sum;
        for (int k = 0; k < 4; ++k) out_chks[i].head4[k] = chks[i].head4[k];
      }
    }
    return YSKN_Q4_OK;
  } catch (const std::exception& ex) {
    return map_exception(ex);
  }
}

YSKN_Q4_API int64_t yskn_q4_kv_bytes_per_tok(const yskn_q4_engine* e) {
  if (!e || !e->eng) return YSKN_Q4_ROTG4_TOTAL_BYTES;
  return e->eng->kv_bytes_per_tok();
}

YSKN_Q4_API int32_t yskn_q4_ple_mode(const yskn_q4_engine* e) {
  if (!e || !e->eng) return YSKN_Q4_PLE_FP8_PINNED;
  return e->eng->ple_mode();
}

YSKN_Q4_API int32_t yskn_q4_position(const yskn_q4_engine* e) {
  if (!e || !e->eng) return 0;
  return e->eng->position();
}

YSKN_Q4_API int32_t yskn_q4_vocab_size(const yskn_q4_engine* e) {
  if (!e || !e->eng) return YSKN_Q4_VOCAB_SIZE;
  return e->eng->vocab_size();
}

YSKN_Q4_API int32_t yskn_q4_info_get(const yskn_q4_engine* e, yskn_q4_info* out_info) {
  clear_err();
  if (!e || !e->eng || !out_info || out_info->struct_size < sizeof(yskn_q4_info)) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid yskn_q4_info_get arguments");
  }
  out_info->abi_version = YSKN_Q4_ABI_VERSION;
  out_info->vocab_size = e->eng->vocab_size();
  out_info->hidden_size = e->eng->hidden_size();
  out_info->num_layers = e->eng->num_layers();
  out_info->max_ctx = e->eng->max_ctx();
  out_info->kv_mode = e->eng->kv_is_rotg4() ? YSKN_Q4_KV_ROTG4 : YSKN_Q4_KV_BF16;
  out_info->ple_mode = e->eng->ple_mode();
  out_info->draft_mode = e->eng->has_dflash2() ? YSKN_Q4_DRAFT_DFLASH2 : YSKN_Q4_DRAFT_NONE;
  out_info->draft_block_size = e->eng->has_dflash2() ? yskn_q4_vk::kDFlashBlockSize : 0;
  out_info->vram_bytes = static_cast<uint64_t>(e->eng->vram_bytes());
  out_info->host_ple_bytes = static_cast<uint64_t>(e->eng->host_ple_bytes());
  out_info->fixed_state_bytes = static_cast<uint64_t>(e->eng->fixed_state_bytes());
  return YSKN_Q4_OK;
}

YSKN_Q4_API int32_t yskn_q4_cancel(yskn_q4_engine* e) {
  if (!e || !e->eng) return YSKN_Q4_ERR_INVALID_ARG;
  e->eng->request_cancel();
  return YSKN_Q4_OK;
}

YSKN_Q4_API int32_t yskn_q4_truncate(yskn_q4_engine* e, int32_t new_pos) {
  clear_err();
  if (!e || !e->eng) return set_err(YSKN_Q4_ERR_INVALID_ARG, "Null engine handle");
  if (new_pos < 0 || new_pos > e->eng->position()) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid new_pos for yskn_q4_truncate");
  }
  if (new_pos == 0) {
    return yskn_q4_reset(e);
  }
  if (new_pos == e->eng->position()) {
    e->eng->truncate_history(new_pos);
    return YSKN_Q4_OK;
  }
  return set_err(YSKN_Q4_ERR_UNSUPPORTED,
                 "Snapshot truncate to arbitrary pos not enabled (use new_pos=0 for reset)");
}

YSKN_Q4_API int32_t yskn_q4_set_sampling(yskn_q4_engine* e,
                                         float temperature,
                                         float top_p,
                                         int32_t top_k,
                                         float min_p,
                                         uint64_t seed) {
  clear_err();
  if (!e || !e->eng) return set_err(YSKN_Q4_ERR_INVALID_ARG, "Null engine handle");
  e->temperature = temperature;
  e->top_p = top_p;
  e->top_k = top_k;
  e->min_p = min_p;
  e->seed = seed;
  e->eng->set_sampling(temperature, top_p, top_k, min_p, seed);
  return YSKN_Q4_OK;
}

YSKN_Q4_API const char* yskn_q4_last_error(void) {
  return g_last_error.c_str();
}

YSKN_Q4_API const char* yskn_q4_build_info(void) {
  return yskn_q4_vk::kQ4VkBuildInfo;
}

// ---- Native Vulkan Vision Tower (vision=1) + Full 3D MRoPE Multimodal Prefill ----

YSKN_Q4_API int32_t yskn_q4_load_vision(yskn_q4_engine* e, const char* vision_yskn_path) {
  clear_err();
  if (!e || !e->eng || !vision_yskn_path || !vision_yskn_path[0]) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid yskn_q4_load_vision arguments");
  }
  try {
    e->eng->load_vision(vision_yskn_path);
    return YSKN_Q4_OK;
  } catch (const std::exception& ex) {
    return map_exception(ex);
  }
}

YSKN_Q4_API int32_t yskn_q4_unload_vision(yskn_q4_engine* e) {
  clear_err();
  if (!e || !e->eng) return set_err(YSKN_Q4_ERR_INVALID_ARG, "Null engine handle");
  try {
    e->eng->unload_vision();
    return YSKN_Q4_OK;
  } catch (const std::exception& ex) {
    return map_exception(ex);
  }
}

YSKN_Q4_API int32_t yskn_q4_vision_loaded(const yskn_q4_engine* e) {
  if (!e || !e->eng) return 0;
  return e->eng->has_vision() ? 1 : 0;
}

YSKN_Q4_API uint64_t yskn_q4_vision_vram_bytes(const yskn_q4_engine* e) {
  if (!e || !e->eng) return 0u;
  return static_cast<uint64_t>(e->eng->vision_vram_bytes());
}

YSKN_Q4_API int32_t yskn_q4_encode_image_patches(yskn_q4_engine* e,
                                                 const float* patches_f32,
                                                 int32_t grid_t,
                                                 int32_t grid_h,
                                                 int32_t grid_w,
                                                 uint16_t* out_embeds_bf16,
                                                 int32_t max_out_toks,
                                                 int32_t* out_n_toks) {
  clear_err();
  if (!e || !e->eng || !patches_f32 || !out_embeds_bf16 ||
      grid_t <= 0 || grid_h <= 0 || grid_w <= 0 || max_out_toks <= 0) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid yskn_q4_encode_image_patches arguments");
  }
  try {
    const int n_toks = e->eng->encode_image_patches(
        patches_f32, grid_t, grid_h, grid_w, out_embeds_bf16, max_out_toks);
    if (out_n_toks) *out_n_toks = n_toks;
    return YSKN_Q4_OK;
  } catch (const std::exception& ex) {
    return map_exception(ex);
  }
}

YSKN_Q4_API int32_t yskn_q4_encode_rgb_u8(yskn_q4_engine* e,
                                          const uint8_t* rgb_u8,
                                          int32_t n_frames,
                                          int32_t height_px,
                                          int32_t width_px,
                                          uint16_t* out_embeds_bf16,
                                          int32_t max_out_toks,
                                          int32_t* out_n_toks) {
  clear_err();
  if (!e || !e->eng || !rgb_u8 || !out_embeds_bf16 ||
      n_frames <= 0 || height_px <= 0 || width_px <= 0 || max_out_toks <= 0) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid yskn_q4_encode_rgb_u8 arguments");
  }
  try {
    const int n_toks = e->eng->encode_rgb_u8(
        rgb_u8, n_frames, height_px, width_px, out_embeds_bf16, max_out_toks);
    if (out_n_toks) *out_n_toks = n_toks;
    return YSKN_Q4_OK;
  } catch (const std::exception& ex) {
    return map_exception(ex);
  }
}

YSKN_Q4_API int32_t yskn_q4_prefill_multimodal(yskn_q4_engine* e,
                                               const int32_t* ids,
                                               int32_t n_ids,
                                               const uint16_t* vis_embeds_bf16,
                                               int32_t n_vis_toks,
                                               const int32_t* image_grids_thw,
                                               int32_t n_images,
                                               const int32_t* video_grids_thw,
                                               int32_t n_videos,
                                               int32_t* out_next_tok) {
  clear_err();
  if (!e || !e->eng || !ids || n_ids <= 0 || n_vis_toks < 0 || n_images < 0 || n_videos < 0 ||
      (n_vis_toks > 0 && !vis_embeds_bf16) ||
      (n_images > 0 && !image_grids_thw) ||
      (n_videos > 0 && !video_grids_thw)) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid yskn_q4_prefill_multimodal arguments");
  }
  try {
    e->eng->clear_cancel();
    std::vector<int32_t> v(ids, ids + n_ids);
    std::vector<yskn_q4::GridTHW> imgs, vids;
    if (image_grids_thw && n_images > 0) {
      imgs.reserve(static_cast<size_t>(n_images));
      for (int i = 0; i < n_images; ++i) {
        imgs.push_back(yskn_q4::GridTHW{
            image_grids_thw[3 * i + 0], image_grids_thw[3 * i + 1], image_grids_thw[3 * i + 2]});
      }
    }
    if (video_grids_thw && n_videos > 0) {
      vids.reserve(static_cast<size_t>(n_videos));
      for (int i = 0; i < n_videos; ++i) {
        vids.push_back(yskn_q4::GridTHW{
            video_grids_thw[3 * i + 0], video_grids_thw[3 * i + 1], video_grids_thw[3 * i + 2]});
      }
    }
    const int32_t nxt = e->eng->prefill_multimodal(v, vis_embeds_bf16, n_vis_toks, imgs, vids, nullptr);
    if (out_next_tok) *out_next_tok = nxt;
    return YSKN_Q4_OK;
  } catch (const std::exception& ex) {
    return map_exception(ex);
  }
}

// ---- LoopCD-Hidden ----

YSKN_Q4_API int32_t yskn_q4_loop_info(const yskn_q4_engine* e,
                                      int32_t* out_passes,
                                      float* out_omega) {
  clear_err();
  if (!e || !e->eng) return set_err(YSKN_Q4_ERR_INVALID_ARG, "Null engine handle");
  if (out_passes) *out_passes = e->eng->loop_passes();
  if (out_omega) *out_omega = e->eng->loop_omega();
  return YSKN_Q4_OK;
}

YSKN_Q4_API int32_t yskn_q4_set_loop_omega(yskn_q4_engine* e, float omega) {
  clear_err();
  if (!e || !e->eng) return set_err(YSKN_Q4_ERR_INVALID_ARG, "Null engine handle");
  if (!std::isfinite(omega)) return set_err(YSKN_Q4_ERR_INVALID_ARG, "Non-finite loop omega");
  try {
    if (!e->eng->has_loop()) {
      if (omega == 0.0f) return YSKN_Q4_OK;
      return set_err(YSKN_Q4_ERR_UNSUPPORTED, "Loop adapter is not active");
    }
    e->eng->set_loop_omega(omega);
    return YSKN_Q4_OK;
  } catch (const std::exception& ex) {
    return map_exception(ex);
  }
}

// ---- Directional Steering ----

YSKN_Q4_API int32_t yskn_q4_add_steer(yskn_q4_engine* e, const char* steer_spec) {
  clear_err();
  if (!e || !e->eng || !steer_spec || !steer_spec[0]) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid yskn_q4_add_steer arguments");
  }
  try {
    e->eng->add_steer(steer_spec);
    return YSKN_Q4_OK;
  } catch (const std::exception& ex) {
    return map_exception(ex);
  }
}

YSKN_Q4_API int32_t yskn_q4_clear_steer(yskn_q4_engine* e) {
  clear_err();
  if (!e || !e->eng) return set_err(YSKN_Q4_ERR_INVALID_ARG, "Null engine handle");
  try {
    e->eng->clear_steer();
    return YSKN_Q4_OK;
  } catch (const std::exception& ex) {
    return map_exception(ex);
  }
}

YSKN_Q4_API int32_t yskn_q4_steer_count(const yskn_q4_engine* e) {
  if (!e || !e->eng) return 0;
  return e->eng->steer_count();
}

YSKN_Q4_API int32_t yskn_q4_steer_stats(const yskn_q4_engine* e,
                                        uint64_t* out_cast_fired,
                                        uint64_t* out_cast_total) {
  clear_err();
  if (!e || !e->eng) return set_err(YSKN_Q4_ERR_INVALID_ARG, "Null engine handle");
  try {
    e->eng->steer_stats(out_cast_fired, out_cast_total);
    return YSKN_Q4_OK;
  } catch (const std::exception& ex) {
    return map_exception(ex);
  }
}

YSKN_Q4_API int32_t yskn_q4_steer_reset_stats(yskn_q4_engine* e) {
  clear_err();
  if (!e || !e->eng) return set_err(YSKN_Q4_ERR_INVALID_ARG, "Null engine handle");
  try {
    e->eng->steer_reset_stats();
    return YSKN_Q4_OK;
  } catch (const std::exception& ex) {
    return map_exception(ex);
  }
}

YSKN_Q4_API int32_t yskn_q4_steer_test_apply(const char* const* specs,
                                             int32_t n_specs,
                                             int32_t layer,
                                             int32_t site,
                                             int32_t T,
                                             int32_t D,
                                             int32_t L,
                                             float* host_y_inout,
                                             uint64_t* out_fired,
                                             uint64_t* out_total) {
  clear_err();
  if (n_specs < 0 || (n_specs > 0 && !specs) || !host_y_inout || T <= 0 || D <= 0 || L <= 0 ||
      layer < 0 || layer >= L || (site != 0 && site != 1)) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid yskn_q4_steer_test_apply arguments");
  }
  try {
    yskn_vk::rt::ContextOptions opt{};
    opt.validation = 0;
    auto ctx = yskn_vk::rt::Context::create(opt);
    yskn_vk::rt::PipelineSet ps(*ctx);
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(T) * static_cast<VkDeviceSize>(D) * sizeof(float);
    yskn_vk::rt::Transfer xfer(*ctx, std::max<VkDeviceSize>(4ull << 20, bytes * 2u));
    yskn_vk::rt::CommandBatch cb(*ctx);
    yskn_q4_vk::Q4VkSteerEngine eng(*ctx, ps, xfer);
    for (int32_t i = 0; i < n_specs; ++i) {
      if (!specs[i] || !specs[i][0]) {
        return set_err(YSKN_Q4_ERR_INVALID_ARG, "Empty steer spec");
      }
      eng.add_spec(specs[i], D, L);
    }
    yskn_vk::rt::Buffer y_buf(*ctx, bytes, yskn_vk::rt::kStorageUsage, yskn_vk::rt::MemKind::Device, "steer_test");
    auto y_sl = y_buf.full_slice();
    xfer.upload(y_sl, host_y_inout, bytes);
    cb.begin();
    if (site == 0) eng.apply_attn(cb, layer, y_sl, T);
    else eng.apply_ffn(cb, layer, y_sl, T);
    cb.barrier_compute_to_transfer();
    cb.submit_and_wait();
    xfer.download(y_sl, host_y_inout, bytes);
    eng.get_cast_stats(out_fired, out_total);
    ctx->wait_idle();
    return YSKN_Q4_OK;
  } catch (const std::exception& ex) {
    return map_exception(ex);
  }
}

// ---- Output Token Suppression ----

YSKN_Q4_API int32_t yskn_q4_set_suppress(yskn_q4_engine* e, const int32_t* ids, int32_t n) {
  clear_err();
  if (!e || !e->eng || n < 0 || (n > 0 && !ids)) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid yskn_q4_set_suppress arguments");
  }
  try {
    e->eng->set_suppress(ids, static_cast<int>(n));
    return YSKN_Q4_OK;
  } catch (const std::exception& ex) {
    return map_exception(ex);
  }
}

// ---- Teacher-Forced NLL & Batched Logits Verification ----

YSKN_Q4_API int32_t yskn_q4_verify_nll(yskn_q4_engine* eng,
                                       const int32_t* tokens,
                                       int32_t n_tokens,
                                       int32_t eval_start,
                                       float* nll_out,
                                       int32_t* argmax_out,
                                       float* margin_out,
                                       int32_t* nonfinite_out) {
  clear_err();
  if (!eng || !eng->eng || !tokens || n_tokens < 2 || eval_start < 0 || eval_start >= n_tokens - 1) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid yskn_q4_verify_nll arguments");
  }
  if (!nll_out && !argmax_out && !margin_out && !nonfinite_out) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, "yskn_q4_verify_nll requires at least one non-null output buffer");
  }
  try {
    eng->eng->clear_cancel();
    eng->eng->verify_nll(tokens, n_tokens, eval_start, nll_out, argmax_out, margin_out, nonfinite_out);
    return YSKN_Q4_OK;
  } catch (const std::invalid_argument& ex) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, ex.what());
  } catch (const std::exception& ex) {
    return map_exception(ex);
  }
}

YSKN_Q4_API int32_t yskn_q4_verify_batch_logits(yskn_q4_engine* eng,
                                                const int32_t* tokens,
                                                int32_t n,
                                                float* logits_out,
                                                int32_t* argmax_out,
                                                float* top1_val_out) {
  clear_err();
  if (!eng || !eng->eng || !tokens || n < 1 || n > 8) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid yskn_q4_verify_batch_logits arguments");
  }
  if (!logits_out && !argmax_out && !top1_val_out) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG,
                   "yskn_q4_verify_batch_logits requires at least one non-null output buffer");
  }
  try {
    eng->eng->clear_cancel();
    eng->eng->verify_batch_logits(tokens, n, logits_out, argmax_out, top1_val_out);
    return YSKN_Q4_OK;
  } catch (const std::invalid_argument& ex) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, ex.what());
  } catch (const std::exception& ex) {
    return map_exception(ex);
  }
}

// ---- Saved Conversation State (`ConvCache v3`, `q4_state_blob.hpp`) ----

YSKN_Q4_API int32_t yskn_q4_state_version(void) {
  return static_cast<int32_t>(yskn_q4::kQ4StateVersion);
}

YSKN_Q4_API int32_t yskn_q4_state_bytes(const yskn_q4_engine* e, uint64_t* out_n) {
  clear_err();
  if (!e || !e->eng || !out_n) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid yskn_q4_state_bytes arguments");
  }
  try {
    *out_n = e->eng->state_bytes();
    return YSKN_Q4_OK;
  } catch (const yskn_q4::Q4StateBadCall& ex) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, ex.what());
  } catch (const std::exception& ex) {
    return map_exception(ex);
  }
}

YSKN_Q4_API int32_t yskn_q4_state_save(yskn_q4_engine* e, void* host, uint64_t cap, uint64_t* out_n) {
  clear_err();
  if (!e || !e->eng || !host || !out_n) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid yskn_q4_state_save arguments");
  }
  try {
    *out_n = e->eng->state_save(host, cap);
    return YSKN_Q4_OK;
  } catch (const yskn_q4::Q4StateBadCall& ex) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, ex.what());
  } catch (const std::exception& ex) {
    return map_exception(ex);
  }
}

YSKN_Q4_API int32_t yskn_q4_state_restore(yskn_q4_engine* e, const void* host, uint64_t n) {
  clear_err();
  if (!e || !e->eng || !host) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid yskn_q4_state_restore arguments");
  }
  try {
    e->eng->clear_cancel();
    e->eng->state_restore(host, n);
    return YSKN_Q4_OK;
  } catch (const yskn_q4::Q4StateRefused& ex) {
    return set_err(YSKN_Q4_ERR_FORMAT, ex.what());
  } catch (const yskn_q4::Q4StateBadCall& ex) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, ex.what());
  } catch (const std::exception& ex) {
    const int32_t rc = map_exception(ex);
    return rc == YSKN_Q4_ERR_FORMAT ? YSKN_Q4_ERR_INTERNAL : rc;
  }
}

YSKN_Q4_API int32_t yskn_q4_host_pinned(uint64_t bytes, void** out) {
  clear_err();
  if (!out) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, "yskn_q4_host_pinned: no output");
  }
  *out = nullptr;
  uint8_t* p = yskn_q4_vk::q4_vk_aligned_alloc64(static_cast<size_t>(bytes));
  if (!p) {
    return set_err(YSKN_Q4_ERR_OOM_HOST, "yskn_q4_host_pinned: out of host memory");
  }
  *out = p;
  return YSKN_Q4_OK;
}

YSKN_Q4_API int32_t yskn_q4_host_pinned_free(void* p) {
  clear_err();
  yskn_q4_vk::q4_vk_aligned_free64(p);
  return YSKN_Q4_OK;
}


}  // extern "C"
