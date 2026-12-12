// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// YASAKANI Qwen4-35B-A3B C99 ABI Implementation (`yskn_qwen4.dll`)
#include "yskn_qwen4_abi.h"
#include "engine_qwen4.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

struct yskn_q4_engine {
  std::unique_ptr<yskn_q4::EngineQwen4> eng;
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

inline int32_t map_exception(const std::exception& ex) {
  const std::string s = ex.what();
  g_last_error = s;
  if (s.find("exceeds max_ctx") != std::string::npos) return YSKN_Q4_ERR_CTX_FULL;
  if (s.find("cancelled") != std::string::npos) return YSKN_Q4_ERR_CANCELLED;
  if (s.find("Cannot open file") != std::string::npos || s.find("cannot open") != std::string::npos ||
      s.find("MappedFile::open") != std::string::npos || s.find("not found") != std::string::npos) return YSKN_Q4_ERR_IO;
  if (s.find("Invalid") != std::string::npos || s.find("Missing") != std::string::npos ||
      s.find("Truncated") != std::string::npos || s.find("Unsupported") != std::string::npos ||
      s.find("q4_loop: invalid") != std::string::npos || s.find("q4_loop: missing") != std::string::npos ||
      s.find("q4_loop: unrecognized") != std::string::npos || s.find("q4_loop: unsupported") != std::string::npos) {
    return YSKN_Q4_ERR_FORMAT;
  }
  if (s.find("out of memory") != std::string::npos) return YSKN_Q4_ERR_OOM_VRAM;
  if (s.find("CUDA") != std::string::npos || s.find("HIP") != std::string::npos ||
      s.find("LDS/SMEM") != std::string::npos) {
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
  const bool use_rotg4 = (params->kv_mode != YSKN_Q4_KV_BF16);
  std::string draft_path;
  if (params->draft_path && params->draft_path[0] &&
      (params->draft_mode == YSKN_Q4_DRAFT_DFLASH2 || params->draft_mode == YSKN_Q4_DRAFT_NONE)) {
    draft_path = params->draft_path;
  }

  try {
    cudaError_t ce = cudaSetDevice(dev);
    if (ce != cudaSuccess) {
      set_err(YSKN_Q4_ERR_CUDA, std::string("cudaSetDevice failed: ") + cudaGetErrorString(ce));
      return nullptr;
    }
    auto handle = std::make_unique<yskn_q4_engine>();
    handle->device = dev;
    handle->eng = std::make_unique<yskn_q4::EngineQwen4>(
        params->yq4_path, params->ple_path, max_ctx, use_rotg4, draft_path, params->ple_mode);
    handle->default_use_graph = (params->use_graph && handle->eng->graph_allowed()) ? 1 : 0;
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
    cudaSetDevice(e->device);
    delete e;
  } catch (...) {
  }
}

YSKN_Q4_API int32_t yskn_q4_reset(yskn_q4_engine* e) {
  clear_err();
  if (!e || !e->eng) return set_err(YSKN_Q4_ERR_INVALID_ARG, "Null engine handle");
  try {
    cudaSetDevice(e->device);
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
    cudaSetDevice(e->device);
    e->eng->clear_cancel();
    std::vector<int32_t> v(ids, ids + n_ids);
    const int32_t nxt = e->eng->prefill(v, nullptr);
    if (out_next_tok) *out_next_tok = nxt;
    return YSKN_Q4_OK;
  } catch (const std::exception& ex) {
    return map_exception(ex);
  }
}

YSKN_Q4_API int32_t yskn_q4_clef_features(yskn_q4_engine* e, const int32_t* ids, int32_t n_ids,
                                          const int32_t* options, int32_t n_options,
                                          float* hidden, float* lexical) {
  clear_err();
  if (!e || !e->eng || !ids || !options || !hidden || !lexical)
    return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid Clef buffers");
  try {
    cudaSetDevice(e->device);
    e->eng->clef_features(ids, n_ids, options, n_options, hidden, lexical);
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
    cudaSetDevice(e->device);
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
    cudaSetDevice(e->device);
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
    cudaSetDevice(e->device);
    std::vector<float> tmp;
    e->eng->get_logits(tmp);
    std::memcpy(out_logits, tmp.data(), size_t(e->eng->vocab_size()) * sizeof(float));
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
    cudaSetDevice(e->device);
    e->eng->reset();
    std::vector<int32_t> pids(prompt_ids, prompt_ids + n_prompt);
    std::vector<yskn_q4::LayerChecksum> chks;
    int32_t tok = e->eng->prefill(pids, (out_chks && max_chks > 0) ? &chks : nullptr);
    out_gen_ids[0] = tok;
    for (int32_t s = 1; s < n_steps; ++s) {
      tok = e->eng->decode_one(tok, e->default_use_graph != 0);
      out_gen_ids[s] = tok;
    }
    if (out_n_chks) *out_n_chks = int32_t(std::min<size_t>(chks.size(), size_t(std::max<int32_t>(0, max_chks))));
    if (out_chks && max_chks > 0) {
      const size_t n = std::min<size_t>(chks.size(), size_t(max_chks));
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
#if defined(YSKN_HIP_RDNA4)
  out_info->draft_block_size = e->eng->has_dflash2() ? 15 : 0;
#else
  out_info->draft_block_size = e->eng->has_dflash2() ? 8 : 0;
#endif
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
  try {
    cudaSetDevice(e->device);
    e->eng->clear_cancel();
    if (e->eng->truncate(new_pos)) {
      return YSKN_Q4_OK;
    }
    return set_err(YSKN_Q4_ERR_UNSUPPORTED,
                   "No matching recurrent checkpoint within replay window for yskn_q4_truncate");
  } catch (const std::exception& ex) {
    return map_exception(ex);
  }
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

// ---- saved conversation state (the conversation cache) -----------------------------------------------------------------------
YSKN_Q4_API int32_t yskn_q4_state_version(void) { return int32_t(yskn_q4::kQ4StateVersion); }

YSKN_Q4_API int32_t yskn_q4_state_bytes(const yskn_q4_engine* e, uint64_t* out_n) {
  clear_err();
  if (!e || !e->eng || !out_n) return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid yskn_q4_state_bytes arguments");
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
  if (!e || !e->eng || !host || !out_n) return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid yskn_q4_state_save arguments");
  try {
    cudaSetDevice(e->device);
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
  if (!e || !e->eng || !host) return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid yskn_q4_state_restore arguments");
  try {
    cudaSetDevice(e->device);
    e->eng->clear_cancel();
    e->eng->state_restore(host, n);
    return YSKN_Q4_OK;
  } catch (const yskn_q4::Q4StateRefused& ex) {
    return set_err(YSKN_Q4_ERR_FORMAT, ex.what());
  } catch (const yskn_q4::Q4StateBadCall& ex) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, ex.what());
  } catch (const std::exception& ex) {
    const int32_t rc = map_exception(ex);
    return rc == YSKN_Q4_ERR_FORMAT ? YSKN_Q4_ERR_INTERNAL : rc;  // only a refused blob leaves the live state untouched
  }
}

YSKN_Q4_API int32_t yskn_q4_host_pinned(uint64_t bytes, void** out) {
  clear_err();
  if (!out) return set_err(YSKN_Q4_ERR_INVALID_ARG, "yskn_q4_host_pinned: no output");
  *out = nullptr;
  const cudaError_t r = cudaHostAlloc(out, size_t(bytes), cudaHostAllocPortable);
  if (r != cudaSuccess) {
    *out = nullptr;
    return set_err(r == cudaErrorMemoryAllocation ? YSKN_Q4_ERR_OOM_HOST : YSKN_Q4_ERR_CUDA,
                   std::string("cudaHostAlloc: ") + cudaGetErrorString(r));
  }
  return YSKN_Q4_OK;
}

YSKN_Q4_API int32_t yskn_q4_host_pinned_free(void* p) {
  clear_err();
  if (!p) return YSKN_Q4_OK;
  const cudaError_t r = cudaFreeHost(p);
  return r == cudaSuccess ? YSKN_Q4_OK : set_err(YSKN_Q4_ERR_CUDA, std::string("cudaFreeHost: ") + cudaGetErrorString(r));
}

YSKN_Q4_API const char* yskn_q4_last_error(void) {
  return g_last_error.c_str();
}

#define YSKN_Q4_STR_(...) #__VA_ARGS__
#define YSKN_Q4_STR(...) YSKN_Q4_STR_(__VA_ARGS__)

YSKN_Q4_API const char* yskn_q4_build_info(void) {
#if defined(YSKN_HIP) || defined(__HIP_PLATFORM_AMD__)
  return "abi=1;arch=qwen4;backend=hip_amd;lds_cap=65536;pdl=0;rotg4=1;dflash2=1;lnord=1;ple4=1;vision=1;mrope3d=1;tc_m8=1;commit1g=1;hybrid_lookup=1;dfl_tc_q8=1;spec_sample=1;loop_q4=1;steer=1;suppress=1;verify_nll=1";
#elif defined(YSKN_FORCE_AMD_SIM_PATH)
  return "abi=1;arch=qwen4;backend=cuda;sim=amd_rdna_wave32_64k;lds_cap=65536;pdl=0;rotg4=1;dflash2=1;lnord=1;ple4=1;vision=1;mrope3d=1;tc_m8=1;commit1g=1;hybrid_lookup=1;dfl_tc_q8=1;spec_sample=1;loop_q4=1;steer=1;suppress=1;verify_nll=1";
#elif defined(YSKN_FORCE_SM70_PATH)
  return "abi=1;arch=qwen4;backend=cuda;sim=v100_sm70;smem_cap=98304;pdl=0;rotg4=1;dflash2=1;lnord=1;ple4=1;vision=1;mrope3d=1;tc_m8=1;commit1g=1;hybrid_lookup=1;dfl_tc_q8=1;spec_sample=1;loop_q4=1;steer=1;suppress=1;verify_nll=1";
#else
  static const std::string info = []() -> std::string {
#ifdef CUDART_VERSION
    const std::string cuda_ver = YSKN_Q4_STR(CUDART_VERSION);
#else
    const std::string cuda_ver = "0";
#endif
    std::string sm_str;
#ifdef YSKN_Q4_COMPILED_ARCHS
    {
      const std::string raw_sm = YSKN_Q4_STR(YSKN_Q4_COMPILED_ARCHS);
      sm_str.reserve(raw_sm.size());
      for (char ch : raw_sm) {
        if (ch == '"' || ch == '\\' || ch == ' ' || ch == '\t') continue;
        sm_str.push_back(ch == ';' ? ',' : ch);
      }
    }
#elif defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
    sm_str = "86,89,120a";
#elif defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    sm_str = "70,86,89,120a";
#else
    sm_str = "70,86,89";
#endif
    if (sm_str.empty()) sm_str = "unknown";

#ifdef YSKN_Q4_HAS_PDL
    const bool has_pdl = (YSKN_Q4_HAS_PDL) != 0;
#elif defined(YSKN_Q4_COMPILED_ARCHS)
    const bool has_pdl =
        (sm_str.find("90") != std::string::npos) ||
        (sm_str.find("100") != std::string::npos) ||
        (sm_str.find("120") != std::string::npos) ||
        (sm_str.find("121") != std::string::npos);
#elif defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
    const bool has_pdl = true;
#else
    const bool has_pdl = false;
#endif
    return "abi=1;arch=qwen4;cuda=" + cuda_ver +
           ";sm=" + sm_str +
           ";pdl=" + (has_pdl ? "1" : "0") +
           ";rotg4=1;dflash2=1;lnord=1;ple4=1;vision=1;mrope3d=1;tc_m8=1;commit1g=1;hybrid_lookup=1;dfl_tc_q8=1;spec_sample=1;loop_q4=1;steer=1;suppress=1;verify_nll=1";
  }();
  return info.c_str();
#endif
}

YSKN_Q4_API int32_t yskn_q4_load_vision(yskn_q4_engine* e, const char* vision_yskn_path) {
  clear_err();
  if (!e || !e->eng || !vision_yskn_path || !vision_yskn_path[0]) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid yskn_q4_load_vision arguments");
  }
  try {
    cudaSetDevice(e->device);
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
    cudaSetDevice(e->device);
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
  if (!e || !e->eng || !patches_f32 || !out_embeds_bf16 || grid_t <= 0 || grid_h <= 0 || grid_w <= 0 || max_out_toks <= 0) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid yskn_q4_encode_image_patches arguments");
  }
  try {
    cudaSetDevice(e->device);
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
  if (!e || !e->eng || !rgb_u8 || !out_embeds_bf16 || n_frames <= 0 || height_px <= 0 || width_px <= 0 || max_out_toks <= 0) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid yskn_q4_encode_rgb_u8 arguments");
  }
  try {
    cudaSetDevice(e->device);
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
  if (!e || !e->eng || !ids || n_ids <= 0 || n_vis_toks < 0 || n_images < 0 || n_videos < 0) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid yskn_q4_prefill_multimodal arguments");
  }
  try {
    cudaSetDevice(e->device);
    e->eng->clear_cancel();
    std::vector<int32_t> v(ids, ids + n_ids);
    std::vector<yskn_q4::GridTHW> imgs, vids;
    if (image_grids_thw && n_images > 0) {
      imgs.reserve(n_images);
      for (int i = 0; i < n_images; ++i) {
        imgs.push_back(yskn_q4::GridTHW{image_grids_thw[3 * i + 0], image_grids_thw[3 * i + 1], image_grids_thw[3 * i + 2]});
      }
    }
    if (video_grids_thw && n_videos > 0) {
      vids.reserve(n_videos);
      for (int i = 0; i < n_videos; ++i) {
        vids.push_back(yskn_q4::GridTHW{video_grids_thw[3 * i + 0], video_grids_thw[3 * i + 1], video_grids_thw[3 * i + 2]});
      }
    }
    const int32_t nxt = e->eng->prefill_multimodal(v, vis_embeds_bf16, n_vis_toks, imgs, vids, nullptr);
    if (out_next_tok) *out_next_tok = nxt;
    return YSKN_Q4_OK;
  } catch (const std::exception& ex) {
    return map_exception(ex);
  }
}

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
    cudaSetDevice(e->device);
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

YSKN_Q4_API int32_t yskn_q4_add_steer(yskn_q4_engine* e, const char* steer_spec) {
  clear_err();
  if (!e || !e->eng || !steer_spec || !steer_spec[0]) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid yskn_q4_add_steer arguments");
  }
  try {
    cudaSetDevice(e->device);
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
    cudaSetDevice(e->device);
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

YSKN_Q4_API int32_t yskn_q4_set_suppress(yskn_q4_engine* e, const int32_t* ids, int32_t n) {
  clear_err();
  if (!e || !e->eng || n < 0 || (n > 0 && !ids)) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, "Invalid yskn_q4_set_suppress arguments");
  }
  try {
    cudaSetDevice(e->device);
    e->eng->set_suppress(ids, static_cast<int>(n));
    return YSKN_Q4_OK;
  } catch (const std::invalid_argument& ex) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, ex.what());
  } catch (const std::exception& ex) {
    return map_exception(ex);
  }
}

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
    cudaSetDevice(eng->device);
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
    return set_err(YSKN_Q4_ERR_INVALID_ARG, "yskn_q4_verify_batch_logits requires at least one non-null output buffer");
  }
  try {
    cudaSetDevice(eng->device);
    eng->eng->clear_cancel();
    eng->eng->verify_batch_logits(tokens, n, logits_out, argmax_out, top1_val_out);
    return YSKN_Q4_OK;
  } catch (const std::invalid_argument& ex) {
    return set_err(YSKN_Q4_ERR_INVALID_ARG, ex.what());
  } catch (const std::exception& ex) {
    return map_exception(ex);
  }
}

YSKN_Q4_API int32_t yskn_q4_steer_stats(const yskn_q4_engine* e,
                                        uint64_t* out_cast_fired,
                                        uint64_t* out_cast_total) {
  clear_err();
  if (!e || !e->eng) return set_err(YSKN_Q4_ERR_INVALID_ARG, "Null engine handle");
  try {
    cudaSetDevice(e->device);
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
    cudaSetDevice(e->device);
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
  struct ScopedDevRestore {
    int prev_dev = -1;
    ScopedDevRestore() noexcept {
      if (cudaGetDevice(&prev_dev) != cudaSuccess) {
        (void)cudaGetLastError();
        prev_dev = -1;
      }
    }
    ~ScopedDevRestore() noexcept {
      if (prev_dev >= 0) {
        if (cudaSetDevice(prev_dev) != cudaSuccess) (void)cudaGetLastError();
      }
    }
  };

  float* d_y = nullptr;
  try {
    ScopedDevRestore dev_guard;
    cudaError_t dev_ce = cudaSetDevice(0);
    if (dev_ce != cudaSuccess) throw std::runtime_error(cudaGetErrorString(dev_ce));
    yskn_q4::Q4SteerEngine eng;
    for (int32_t i = 0; i < n_specs; ++i) {
      if (!specs[i] || !specs[i][0]) return set_err(YSKN_Q4_ERR_INVALID_ARG, "Empty steer spec");
      eng.add_spec(specs[i], D, L, nullptr);
    }
    const size_t bytes = static_cast<size_t>(T) * static_cast<size_t>(D) * sizeof(float);
    cudaError_t ce = cudaMalloc(&d_y, bytes);
    if (ce != cudaSuccess) throw std::runtime_error(cudaGetErrorString(ce));
    ce = cudaMemcpy(d_y, host_y_inout, bytes, cudaMemcpyHostToDevice);
    if (ce != cudaSuccess) throw std::runtime_error(cudaGetErrorString(ce));
    if (site == 0) eng.apply_attn(layer, d_y, T, nullptr);
    else eng.apply_ffn(layer, d_y, T, nullptr);
    ce = cudaMemcpy(host_y_inout, d_y, bytes, cudaMemcpyDeviceToHost);
    if (ce != cudaSuccess) throw std::runtime_error(cudaGetErrorString(ce));
    eng.stats(out_fired, out_total, nullptr);
    cudaFree(d_y);
    return YSKN_Q4_OK;
  } catch (const std::exception& ex) {
    if (d_y) cudaFree(d_y);
    return map_exception(ex);
  }
}

}  // extern "C"
