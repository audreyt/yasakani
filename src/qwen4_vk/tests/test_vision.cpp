// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Native Vulkan Qwen4 Vision Tower unit test (`test_vision`):
//   1. Independent CPU FP32/FP64 reference vs GPU parity for BF16, Q8_32, and OCP MXFP8 YQV4 sidecars
//      (including intermediate stages patch_embed / after_pos / block_0 / block_26 and full 27-layer + merger output).
//   2. Non-square grids, 32x32 edge case, multi-frame video (n_frames=3 -> grid_t=2) with zero cross-frame leakage.
//   3. Exact equivalence across encode_rgb_u8, encode_image (FP32 patches), and encode_image_bf16.
//   4. Malformed YQV4 headers/tensors, invalid arguments, overflow guards, and clean VRAM lifecycle (load/grow/unload/reload).
//   5. Optional CLI harness `--real <yqv4> <rgb.bin> <H> <W> <out.bin> [stage_dir]` for real-weight reference verification.
#include "../q4_vk_vision.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace {

std::string make_temp_yqv4_path(const std::string& tag) {
  static uint64_t seq = 0;
  const auto stamp = static_cast<uint64_t>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  const std::filesystem::path dir = std::filesystem::temp_directory_path();
  return (dir / ("yskn_vis_" + tag + "_" + std::to_string(stamp) + "_" +
                 std::to_string(++seq) + ".yskn")).string();
}

using namespace yskn_q4_vk;
using namespace yskn_q4;

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
      std::exit(1);                                                                      \
    }                                                                                    \
  } while (0)

struct TempFile {
  std::string path;
  explicit TempFile(std::string p) : path(std::move(p)) {}
  ~TempFile() {
    if (!path.empty()) std::remove(path.c_str());
  }
};

inline uint32_t splitmix32(uint32_t& state) {
  uint32_t z = (state += 0x9E3779B9u);
  z = (z ^ (z >> 16)) * 0x85EBCA6Bu;
  z = (z ^ (z >> 13)) * 0xC2B2AE35u;
  return z ^ (z >> 16);
}

inline float rand_sym(uint32_t& state, float scale) {
  const float u = static_cast<float>(splitmix32(state) & 0xFFFFFFu) / static_cast<float>(0x1000000u);
  return (u * 2.0f - 1.0f) * scale;
}

inline float ref_gelu_tanh(float x) {
  constexpr double kSqrt2OverPi = 0.7978845608028654;
  const double xd = static_cast<double>(x);
  const double inner = kSqrt2OverPi * (xd + 0.044715 * xd * xd * xd);
  return static_cast<float>(0.5 * xd * (1.0 + std::tanh(inner)));
}

inline float ref_gelu_erf(float x) {
  const double xd = static_cast<double>(x);
  return static_cast<float>(0.5 * xd * (1.0 + std::erf(xd * 0.7071067811865475244)));
}

inline void ref_patch_rc(int s, int grid_h, int grid_w, int& row, int& col) {
  const int hw = grid_h * grid_w;
  const int sl = s % hw;
  const int blk = sl >> 2;
  const int q = sl & 3;
  const int mw = grid_w >> 1;
  row = (blk / mw) * 2 + (q >> 1);
  col = (blk % mw) * 2 + (q & 1);
}

struct RefLinear {
  int N = 0;
  int K = 0;
  std::vector<float> w_f32;  // already quantized+dequantized exact weights [N, K]
  std::vector<float> b_f32;  // BF16-rounded bias [N]
};

struct RefBlock {
  std::vector<float> n1w, n1b, n2w, n2b;
  RefLinear qkv, proj, fc1, fc2;
};

struct RefModel {
  int inter_stride = kVisInter;
  float eps = 1e-6f;
  double rope_theta = 10000.0;
  RefLinear patch_proj;
  std::vector<float> pos_embed;
  RefBlock blk_even, blk_odd;
  std::vector<float> merger_nw, merger_nb;
  RefLinear merger_fc1, merger_fc2;
};

// Build a valid synthetic 27-layer YQV4 file for mode in {"bf16", "q8", "mxfp8"}
// while simultaneously filling `ref` with the exact dequantized FP32 weights.
void build_synthetic_yqv4(const std::string& path, const std::string& mode, uint32_t seed, RefModel& ref) {
  const int dt = (mode == "bf16") ? DT_BF16 : ((mode == "q8") ? DT_Q8_32 : DT_MXFP8);
  const int inter_pad = (dt == DT_BF16) ? kVisInter : kVisInterPad;
  ref = RefModel{};
  ref.inter_stride = inter_pad;
  ref.eps = 1e-6f;
  ref.rope_theta = 10000.0;

  std::vector<uint8_t> payload;
  payload.reserve(64u << 20);
  nlohmann::json tensors = nlohmann::json::array();

  auto pad64 = [&]() {
    while ((payload.size() & 63u) != 0u) payload.push_back(0u);
  };
  auto append_bytes = [&](const void* src, size_t n) -> uint64_t {
    pad64();
    const uint64_t rel = payload.size();
    const auto* p = static_cast<const uint8_t*>(src);
    payload.insert(payload.end(), p, p + n);
    return rel;
  };

  struct SavedEntry {
    int dtype = DT_BF16;
    std::vector<int> shape;
    uint64_t rel_off = 0;
    size_t bytes = 0;
    bool has_scale = false;
    uint64_t rel_sc_off = 0;
    size_t sc_bytes = 0;
  };

  auto add_tensor_ref = [&](const std::string& name, const SavedEntry& e, uint64_t data_off_placeholder) {
    nlohmann::json j;
    j["name"] = name;
    j["dtype"] = e.dtype;
    j["shape"] = e.shape;
    j["offset"] = data_off_placeholder + e.rel_off;
    j["bytes"] = e.bytes;
    if (e.has_scale) {
      j["scale_offset"] = data_off_placeholder + e.rel_sc_off;
      j["scale_bytes"] = e.sc_bytes;
    }
    tensors.push_back(std::move(j));
  };

  auto make_bf16_vec = [&](int n, float mean, float amp, std::vector<float>& ref_out) -> SavedEntry {
    std::vector<uint16_t> raw(static_cast<size_t>(n));
    ref_out.resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      const float v = mean + rand_sym(seed, amp);
      const uint16_t b = q4_vk_f32_to_bf16(v);
      raw[static_cast<size_t>(i)] = b;
      ref_out[static_cast<size_t>(i)] = q4_vk_bf16_to_f32(b);
    }
    SavedEntry e{};
    e.dtype = DT_BF16;
    e.shape = {n};
    e.bytes = raw.size() * sizeof(uint16_t);
    e.rel_off = append_bytes(raw.data(), e.bytes);
    return e;
  };

  auto make_linear = [&](int N, int K, int wdt, float amp, RefLinear& rl) -> std::pair<SavedEntry, SavedEntry> {
    rl.N = N;
    rl.K = K;
    rl.w_f32.assign(static_cast<size_t>(N) * static_cast<size_t>(K), 0.0f);
    SavedEntry ew{};
    ew.dtype = wdt;
    ew.shape = {N, K};

    if (wdt == DT_BF16) {
      std::vector<uint16_t> raw(static_cast<size_t>(N) * static_cast<size_t>(K));
      for (size_t i = 0; i < raw.size(); ++i) {
        const uint16_t b = q4_vk_f32_to_bf16(rand_sym(seed, amp));
        raw[i] = b;
        rl.w_f32[i] = q4_vk_bf16_to_f32(b);
      }
      ew.bytes = raw.size() * sizeof(uint16_t);
      ew.rel_off = append_bytes(raw.data(), ew.bytes);
    } else if (wdt == DT_Q8_32) {
      CHECK((K % 32) == 0);
      const int k_blks = K / 32;
      std::vector<int8_t> wq(static_cast<size_t>(N) * static_cast<size_t>(K));
      std::vector<uint16_t> wsc(static_cast<size_t>(N) * static_cast<size_t>(k_blks));
      for (int r = 0; r < N; ++r) {
        for (int b = 0; b < k_blks; ++b) {
          float blk[32];
          float amax = 0.0f;
          for (int k = 0; k < 32; ++k) {
            blk[k] = rand_sym(seed, amp);
            amax = std::max(amax, std::fabs(blk[k]));
          }
          const float sc_raw = std::max(amax / 127.0f, 1e-6f);
          const uint16_t sc_h = q4_vk_f32_to_f16(sc_raw);
          const float sc = q4_vk_f16_to_f32(sc_h);
          wsc[static_cast<size_t>(r) * static_cast<size_t>(k_blks) + static_cast<size_t>(b)] = sc_h;
          for (int k = 0; k < 32; ++k) {
            const int q = std::max(-127, std::min(127, static_cast<int>(std::lround(blk[k] / sc))));
            const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(b * 32 + k);
            wq[idx] = static_cast<int8_t>(q);
            rl.w_f32[idx] = static_cast<float>(q) * sc;
          }
        }
      }
      ew.bytes = wq.size();
      ew.rel_off = append_bytes(wq.data(), ew.bytes);
      ew.has_scale = true;
      ew.sc_bytes = wsc.size() * sizeof(uint16_t);
      ew.rel_sc_off = append_bytes(wsc.data(), ew.sc_bytes);
    } else {
      CHECK(wdt == DT_MXFP8 && (K % 32) == 0);
      const int k_blks = K / 32;
      std::vector<uint8_t> wq(static_cast<size_t>(N) * static_cast<size_t>(K));
      std::vector<uint8_t> wsc(static_cast<size_t>(N) * static_cast<size_t>(k_blks));
      for (int r = 0; r < N; ++r) {
        for (int b = 0; b < k_blks; ++b) {
          float blk[32];
          float amax = 0.0f;
          for (int k = 0; k < 32; ++k) {
            blk[k] = rand_sym(seed, amp);
            amax = std::max(amax, std::fabs(blk[k]));
          }
          // Pick exact E8M0 exponent so amax / sc <= 448
          int exp_unbiased = static_cast<int>(std::ceil(std::log2(std::max(amax / 224.0f, 1e-12f))));
          int eb = std::max(1, std::min(254, exp_unbiased + 127));
          uint32_t sc_bits = static_cast<uint32_t>(eb) << 23u;
          float sc = 0.0f;
          std::memcpy(&sc, &sc_bits, sizeof(float));
          wsc[static_cast<size_t>(r) * static_cast<size_t>(k_blks) + static_cast<size_t>(b)] = static_cast<uint8_t>(eb);
          for (int k = 0; k < 32; ++k) {
            const uint8_t q = q4_vk_f32_to_e4m3(blk[k] / sc);
            const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(b * 32 + k);
            wq[idx] = q;
            rl.w_f32[idx] = q4_vk_e4m3_to_f32(q) * sc;
          }
        }
      }
      ew.bytes = wq.size();
      ew.rel_off = append_bytes(wq.data(), ew.bytes);
      ew.has_scale = true;
      ew.sc_bytes = wsc.size();
      ew.rel_sc_off = append_bytes(wsc.data(), ew.sc_bytes);
    }

    SavedEntry eb = make_bf16_vec(N, 0.0f, amp * 0.5f, rl.b_f32);
    return {ew, eb};
  };

  // Scale weights small enough that 27 random residual layers stay well-conditioned (O(1) activations).
  auto [e_pp_w, e_pp_b] = make_linear(kVisHidden, kVisPatchDim, DT_BF16, 0.03f, ref.patch_proj);
  SavedEntry e_pos = make_bf16_vec(kVisNumPosEmbed * kVisHidden, 0.0f, 0.05f, ref.pos_embed);
  e_pos.shape = {kVisNumPosEmbed, kVisHidden};

  struct BlockEntries {
    SavedEntry n1w, n1b, n2w, n2b;
    SavedEntry qkv_w, qkv_b, proj_w, proj_b, fc1_w, fc1_b, fc2_w, fc2_b;
  };
  auto build_block = [&](RefBlock& rb) -> BlockEntries {
    BlockEntries be{};
    be.n1w = make_bf16_vec(kVisHidden, 1.0f, 0.05f, rb.n1w);
    be.n1b = make_bf16_vec(kVisHidden, 0.0f, 0.02f, rb.n1b);
    be.n2w = make_bf16_vec(kVisHidden, 1.0f, 0.05f, rb.n2w);
    be.n2b = make_bf16_vec(kVisHidden, 0.0f, 0.02f, rb.n2b);
    std::tie(be.qkv_w, be.qkv_b)   = make_linear(kVisQkvDim, kVisHidden, dt, 0.02f, rb.qkv);
    std::tie(be.proj_w, be.proj_b) = make_linear(kVisHidden, kVisHidden, dt, 0.01f, rb.proj);
    std::tie(be.fc1_w, be.fc1_b)   = make_linear(kVisInter, kVisHidden, dt, 0.015f, rb.fc1);
    std::tie(be.fc2_w, be.fc2_b)   = make_linear(kVisHidden, inter_pad, dt, 0.008f, rb.fc2);
    return be;
  };

  const BlockEntries be_even = build_block(ref.blk_even);
  const BlockEntries be_odd  = build_block(ref.blk_odd);
  const SavedEntry e_mnw = make_bf16_vec(kVisHidden, 1.0f, 0.05f, ref.merger_nw);
  const SavedEntry e_mnb = make_bf16_vec(kVisHidden, 0.0f, 0.02f, ref.merger_nb);
  auto [e_mfc1_w, e_mfc1_b] = make_linear(kVisMergedDim, kVisMergedDim, dt, 0.015f, ref.merger_fc1);
  auto [e_mfc2_w, e_mfc2_b] = make_linear(kVisOutDim, kVisMergedDim, dt, 0.015f, ref.merger_fc2);

  auto emit_all_tensors = [&](uint64_t data_off) {
    tensors = nlohmann::json::array();
    add_tensor_ref("patch_embed.proj.weight", e_pp_w, data_off);
    add_tensor_ref("patch_embed.proj.bias", e_pp_b, data_off);
    add_tensor_ref("pos_embed.weight", e_pos, data_off);
    for (int l = 0; l < kVisDepth; ++l) {
      const BlockEntries& be = (l % 2 == 0) ? be_even : be_odd;
      const std::string pf = "blocks." + std::to_string(l);
      add_tensor_ref(pf + ".norm1.weight", be.n1w, data_off);
      add_tensor_ref(pf + ".norm1.bias", be.n1b, data_off);
      add_tensor_ref(pf + ".norm2.weight", be.n2w, data_off);
      add_tensor_ref(pf + ".norm2.bias", be.n2b, data_off);
      add_tensor_ref(pf + ".attn.qkv.weight", be.qkv_w, data_off);
      add_tensor_ref(pf + ".attn.qkv.bias", be.qkv_b, data_off);
      add_tensor_ref(pf + ".attn.proj.weight", be.proj_w, data_off);
      add_tensor_ref(pf + ".attn.proj.bias", be.proj_b, data_off);
      add_tensor_ref(pf + ".mlp.linear_fc1.weight", be.fc1_w, data_off);
      add_tensor_ref(pf + ".mlp.linear_fc1.bias", be.fc1_b, data_off);
      add_tensor_ref(pf + ".mlp.linear_fc2.weight", be.fc2_w, data_off);
      add_tensor_ref(pf + ".mlp.linear_fc2.bias", be.fc2_b, data_off);
    }
    add_tensor_ref("merger.norm.weight", e_mnw, data_off);
    add_tensor_ref("merger.norm.bias", e_mnb, data_off);
    add_tensor_ref("merger.linear_fc1.weight", e_mfc1_w, data_off);
    add_tensor_ref("merger.linear_fc1.bias", e_mfc1_b, data_off);
    add_tensor_ref("merger.linear_fc2.weight", e_mfc2_w, data_off);
    add_tensor_ref("merger.linear_fc2.bias", e_mfc2_b, data_off);
  };

  // Fixed-point iterate data_off so header + JSON + padding matches exact offsets in JSON.
  uint64_t data_off = 65536u;
  std::string json_str;
  for (int it = 0; it < 4; ++it) {
    emit_all_tensors(data_off);
    nlohmann::json root;
    root["model"] = {
        {"kind", "qwen4_moe_vision"},
        {"mode", mode},
        {"depth", kVisDepth},
        {"hidden_size", kVisHidden},
        {"intermediate_size", kVisInter},
        {"intermediate_padded", inter_pad},
        {"num_heads", kVisHeads},
        {"head_dim", kVisHeadDim},
        {"in_channels", kVisInCh},
        {"patch_size", kVisPatch},
        {"temporal_patch_size", kVisTemporal},
        {"spatial_merge_size", kVisMerge},
        {"num_position_embeddings", kVisNumPosEmbed},
        {"out_hidden_size", kVisOutDim},
        {"rope_theta", 10000.0},
        {"eps", 1e-6},
    };
    root["tensors"] = tensors;
    json_str = root.dump();
    const uint64_t need_off = ((32u + json_str.size()) + 63u) & ~uint64_t(63u);
    if (need_off <= data_off) {
      data_off = need_off;
      emit_all_tensors(data_off);
      root["tensors"] = tensors;
      json_str = root.dump();
      const uint64_t final_off = ((32u + json_str.size()) + 63u) & ~uint64_t(63u);
      if (final_off == data_off) break;
      data_off = final_off;
    } else {
      data_off = need_off;
    }
  }

  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  CHECK(ofs.good());
  const uint32_t ver = 1u;
  const uint64_t jlen = json_str.size();
  const uint64_t data_sz = payload.size();
  ofs.write("YQV4", 4);
  ofs.write(reinterpret_cast<const char*>(&ver), 4);
  ofs.write(reinterpret_cast<const char*>(&jlen), 8);
  ofs.write(reinterpret_cast<const char*>(&data_off), 8);
  ofs.write(reinterpret_cast<const char*>(&data_sz), 8);
  ofs.write(json_str.data(), static_cast<std::streamsize>(json_str.size()));
  const size_t pad = static_cast<size_t>(data_off - (32u + jlen));
  if (pad > 0) {
    std::vector<char> zeros(pad, 0);
    ofs.write(zeros.data(), static_cast<std::streamsize>(pad));
  }
  ofs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
  CHECK(ofs.good());
}

std::vector<float> ref_patchify_u8_to_bf16f32(const uint8_t* rgb, int n_frames, int h_px, int w_px) {
  const int grid_t = (n_frames + 1) / 2;
  const int grid_h = h_px / kVisPatch;
  const int grid_w = w_px / kVisPatch;
  const int hw = grid_h * grid_w;
  const int S = grid_t * hw;
  std::vector<float> out(static_cast<size_t>(S) * kVisPatchDim);
  for (int s = 0; s < S; ++s) {
    const int ti = s / hw;
    int row = 0, col = 0;
    ref_patch_rc(s, grid_h, grid_w, row, col);
    for (int e = 0; e < kVisPatchDim; ++e) {
      const int c = e >> 9;
      const int rem1 = e & 511;
      const int tp = rem1 >> 8;
      const int rem2 = rem1 & 255;
      const int py = rem2 >> 4;
      const int px = rem2 & 15;
      const int f = std::min(ti * 2 + tp, n_frames - 1);
      const int y = row * kVisPatch + py;
      const int x = col * kVisPatch + px;
      const float pix = static_cast<float>(rgb[((static_cast<size_t>(f) * h_px + y) * w_px + x) * 3u + c]);
      const float val = (pix * (1.0f / 255.0f) - 0.5f) * 2.0f;
      out[static_cast<size_t>(s) * kVisPatchDim + static_cast<size_t>(e)] =
          q4_vk_bf16_to_f32(q4_vk_f32_to_bf16(val));
    }
  }
  return out;
}

struct RefRunOut {
  std::vector<float> patch_embed;
  std::vector<float> after_pos;
  std::vector<float> block_0;
  std::vector<float> block_26;
  std::vector<float> out_embeds;  // [S/4, 2048]
};

RefRunOut run_cpu_reference(const RefModel& m, const std::vector<float>& patches_bf16f32,
                            int grid_t, int grid_h, int grid_w) {
  const int hw = grid_h * grid_w;
  const int S = grid_t * hw;
  const int N_vis = S / 4;
  RefRunOut res{};

  auto bf_round = [](float x) -> float { return q4_vk_bf16_to_f32(q4_vk_f32_to_bf16(x)); };

  auto gemm = [&](const RefLinear& lw, const std::vector<float>& A, int M, int lda,
                  std::vector<float>& Y, int ldo, int mode) {
    if (mode != 2) Y.assign(static_cast<size_t>(M) * static_cast<size_t>(ldo), 0.0f);
    for (int r = 0; r < M; ++r) {
      for (int c = 0; c < lw.N; ++c) {
        double acc = 0.0;
        const float* ar = A.data() + static_cast<size_t>(r) * static_cast<size_t>(lda);
        const float* wr = lw.w_f32.data() + static_cast<size_t>(c) * static_cast<size_t>(lw.K);
        for (int k = 0; k < lw.K; ++k) acc += static_cast<double>(ar[k]) * static_cast<double>(wr[k]);
        float v = static_cast<float>(acc) + lw.b_f32[static_cast<size_t>(c)];
        float& dst = Y[static_cast<size_t>(r) * static_cast<size_t>(ldo) + static_cast<size_t>(c)];
        if (mode == 0) dst = v;
        else if (mode == 1) dst = bf_round(v);
        else if (mode == 2) dst += v;
        else if (mode == 3) dst = bf_round(ref_gelu_tanh(v));
        else dst = bf_round(ref_gelu_erf(v));
      }
    }
  };

  auto layernorm = [&](const std::vector<float>& X, const std::vector<float>& w, const std::vector<float>& b) {
    std::vector<float> Y(static_cast<size_t>(S) * kVisHidden);
    for (int r = 0; r < S; ++r) {
      const float* xr = X.data() + static_cast<size_t>(r) * kVisHidden;
      double sum = 0.0;
      for (int d = 0; d < kVisHidden; ++d) sum += xr[d];
      const double mean = sum / static_cast<double>(kVisHidden);
      double vsum = 0.0;
      for (int d = 0; d < kVisHidden; ++d) {
        const double a = xr[d] - mean;
        vsum += a * a;
      }
      const double rs = 1.0 / std::sqrt(vsum / static_cast<double>(kVisHidden) + static_cast<double>(m.eps));
      for (int d = 0; d < kVisHidden; ++d) {
        const float y = static_cast<float>((xr[d] - mean) * rs) * w[static_cast<size_t>(d)] + b[static_cast<size_t>(d)];
        Y[static_cast<size_t>(r) * kVisHidden + static_cast<size_t>(d)] = bf_round(y);
      }
    }
    return Y;
  };

  double inv_freq[18];
  for (int k = 0; k < 18; ++k) inv_freq[k] = 1.0 / std::pow(m.rope_theta, (2.0 * k) / 36.0);

  // 1. Patch embed
  std::vector<float> X;
  gemm(m.patch_proj, patches_bf16f32, S, kVisPatchDim, X, kVisHidden, 0);
  res.patch_embed = X;

  // 2. Bilinear pos embed
  for (int s = 0; s < S; ++s) {
    int row = 0, col = 0;
    ref_patch_rc(s, grid_h, grid_w, row, col);
    float h_idx = (grid_h > 1) ? (static_cast<float>(row) * 47.0f / static_cast<float>(grid_h - 1)) : 0.0f;
    float w_idx = (grid_w > 1) ? (static_cast<float>(col) * 47.0f / static_cast<float>(grid_w - 1)) : 0.0f;
    h_idx = std::min(std::max(h_idx, 0.0f), 47.0f);
    w_idx = std::min(std::max(w_idx, 0.0f), 47.0f);
    const int h0 = std::min(static_cast<int>(h_idx), 47);
    const int w0 = std::min(static_cast<int>(w_idx), 47);
    const int h1 = std::min(h0 + 1, 47);
    const int w1 = std::min(w0 + 1, 47);
    const float dh = h_idx - static_cast<float>(h0);
    const float dw = w_idx - static_cast<float>(w0);
    const float w00 = (1.0f - dh) * (1.0f - dw);
    const float w01 = (1.0f - dh) * dw;
    const float w10 = dh * (1.0f - dw);
    const float w11 = dh * dw;
    for (int d = 0; d < kVisHidden; ++d) {
      const float p00 = m.pos_embed[static_cast<size_t>(h0 * 48 + w0) * kVisHidden + d];
      const float p01 = m.pos_embed[static_cast<size_t>(h0 * 48 + w1) * kVisHidden + d];
      const float p10 = m.pos_embed[static_cast<size_t>(h1 * 48 + w0) * kVisHidden + d];
      const float p11 = m.pos_embed[static_cast<size_t>(h1 * 48 + w1) * kVisHidden + d];
      X[static_cast<size_t>(s) * kVisHidden + d] += w00 * p00 + w01 * p01 + w10 * p10 + w11 * p11;
    }
  }
  res.after_pos = X;

  // 3. 27 ViT blocks
  std::vector<float> qkv, Q, K, V, attn_out, mlp;
  Q.resize(static_cast<size_t>(kVisHeads) * S * kVisHeadDim);
  K.resize(static_cast<size_t>(kVisHeads) * S * kVisHeadDim);
  V.resize(static_cast<size_t>(kVisHeads) * S * kVisHeadDim);

  for (int l = 0; l < kVisDepth; ++l) {
    const RefBlock& b = (l % 2 == 0) ? m.blk_even : m.blk_odd;
    std::vector<float> lnb = layernorm(X, b.n1w, b.n1b);
    gemm(b.qkv, lnb, S, kVisHidden, qkv, kVisQkvDim, 1);

    for (int s = 0; s < S; ++s) {
      int r = 0, c = 0;
      ref_patch_rc(s, grid_h, grid_w, r, c);
      for (int h = 0; h < kVisHeads; ++h) {
        const float* qi = qkv.data() + static_cast<size_t>(s) * kVisQkvDim + h * kVisHeadDim;
        const float* ki = qkv.data() + static_cast<size_t>(s) * kVisQkvDim + kVisHidden + h * kVisHeadDim;
        const float* vi = qkv.data() + static_cast<size_t>(s) * kVisQkvDim + 2 * kVisHidden + h * kVisHeadDim;
        float* qo = Q.data() + (static_cast<size_t>(h) * S + s) * kVisHeadDim;
        float* ko = K.data() + (static_cast<size_t>(h) * S + s) * kVisHeadDim;
        float* vo = V.data() + (static_cast<size_t>(h) * S + s) * kVisHeadDim;
        for (int d = 0; d < 36; ++d) {
          const double ang = (d < 18) ? (static_cast<double>(r) * inv_freq[d])
                                      : (static_cast<double>(c) * inv_freq[d - 18]);
          const double sn = std::sin(ang);
          const double cs = std::cos(ang);
          qo[d]      = bf_round(static_cast<float>(qi[d] * cs - qi[d + 36] * sn));
          qo[d + 36] = bf_round(static_cast<float>(qi[d + 36] * cs + qi[d] * sn));
          ko[d]      = bf_round(static_cast<float>(ki[d] * cs - ki[d + 36] * sn));
          ko[d + 36] = bf_round(static_cast<float>(ki[d + 36] * cs + ki[d] * sn));
          vo[d]      = vi[d];
          vo[d + 36] = vi[d + 36];
        }
      }
    }

    attn_out.assign(static_cast<size_t>(S) * kVisHidden, 0.0f);
    const double scale = 1.0 / std::sqrt(static_cast<double>(kVisHeadDim));
    std::vector<double> probs(static_cast<size_t>(hw));
    for (int f = 0; f < grid_t; ++f) {
      const int f_base = f * hw;
      for (int h = 0; h < kVisHeads; ++h) {
        for (int qi_idx = 0; qi_idx < hw; ++qi_idx) {
          const float* qp = Q.data() + (static_cast<size_t>(h) * S + f_base + qi_idx) * kVisHeadDim;
          double mx = -1e300;
          for (int ki_idx = 0; ki_idx < hw; ++ki_idx) {
            const float* kp = K.data() + (static_cast<size_t>(h) * S + f_base + ki_idx) * kVisHeadDim;
            double dot = 0.0;
            for (int d = 0; d < kVisHeadDim; ++d) dot += static_cast<double>(qp[d]) * static_cast<double>(kp[d]);
            const double sc = dot * scale;
            probs[static_cast<size_t>(ki_idx)] = sc;
            if (sc > mx) mx = sc;
          }
          double denom = 0.0;
          for (int ki_idx = 0; ki_idx < hw; ++ki_idx) {
            probs[static_cast<size_t>(ki_idx)] = std::exp(probs[static_cast<size_t>(ki_idx)] - mx);
            denom += probs[static_cast<size_t>(ki_idx)];
          }
          for (int d = 0; d < kVisHeadDim; ++d) {
            double acc = 0.0;
            for (int ki_idx = 0; ki_idx < hw; ++ki_idx) {
              const float* vp = V.data() + (static_cast<size_t>(h) * S + f_base + ki_idx) * kVisHeadDim;
              acc += probs[static_cast<size_t>(ki_idx)] * static_cast<double>(vp[d]);
            }
            attn_out[static_cast<size_t>(f_base + qi_idx) * kVisHidden + h * kVisHeadDim + d] =
                bf_round(static_cast<float>(acc / denom));
          }
        }
      }
    }

    gemm(b.proj, attn_out, S, kVisHidden, X, kVisHidden, 2);

    lnb = layernorm(X, b.n2w, b.n2b);
    gemm(b.fc1, lnb, S, kVisHidden, mlp, m.inter_stride, 3);
    gemm(b.fc2, mlp, S, m.inter_stride, X, kVisHidden, 2);

    if (l == 0) res.block_0 = X;
    if (l == kVisDepth - 1) res.block_26 = X;
  }

  // 4. 2x2 Patch Merger
  std::vector<float> mln = layernorm(X, m.merger_nw, m.merger_nb);
  std::vector<float> m_mid;
  gemm(m.merger_fc1, mln, N_vis, kVisMergedDim, m_mid, kVisMergedDim, 4);
  gemm(m.merger_fc2, m_mid, N_vis, kVisMergedDim, res.out_embeds, kVisOutDim, 1);
  return res;
}

struct DiffStats {
  double max_abs = 0.0;
  double rel_l2 = 0.0;
  double cos_sim = 1.0;
};

DiffStats compare_vecs(const std::vector<float>& a, const std::vector<float>& b) {
  CHECK(a.size() == b.size() && !a.empty());
  double max_abs = 0.0;
  double num = 0.0, den_a = 0.0, den_b = 0.0, dot = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
    const double da = a[i];
    const double db = b[i];
    const double d = std::fabs(da - db);
    if (d > max_abs) max_abs = d;
    num += d * d;
    den_a += da * da;
    den_b += db * db;
    dot += da * db;
  }
  DiffStats s{};
  s.max_abs = max_abs;
  s.rel_l2 = (den_b > 0.0) ? std::sqrt(num / den_b) : std::sqrt(num);
  s.cos_sim = (den_a > 0.0 && den_b > 0.0) ? (dot / (std::sqrt(den_a) * std::sqrt(den_b))) : 1.0;
  return s;
}

void test_mode_parity(yskn_vk::rt::Context& ctx, yskn_vk::rt::PipelineSet& ps,
                      yskn_vk::rt::Transfer& xfer, yskn_vk::rt::CommandBatch& cb,
                      const std::string& mode, uint32_t seed) {
  const std::string tmp_path = make_temp_yqv4_path(mode);
  TempFile cleanup(tmp_path);

  RefModel ref_m;
  build_synthetic_yqv4(tmp_path, mode, seed, ref_m);

  const uint64_t base_vram = ctx.allocated_device_bytes();
  Q4VkVisionEngine vis(ctx, ps, xfer);
  vis.set_capture(true);
  std::string err;
  CHECK(vis.load(tmp_path, /*initial_max_patches=*/4, &err));
  CHECK(vis.is_loaded());
  CHECK(vis.mode() == mode);
  CHECK(vis.weight_bytes() > 0u);
  CHECK(vis.scratch_bytes() > 0u);
  CHECK(ctx.allocated_device_bytes() >= base_vram + vis.vram_bytes());

  // Test 1: Non-square 64x96 (grid_t=1, grid_h=4, grid_w=6 -> S=24, N_vis=6, forces scratch growth 4 -> 24)
  const int H_px = 64, W_px = 96;
  std::vector<uint8_t> rgb(static_cast<size_t>(H_px) * W_px * 3u);
  uint32_t ps_seed = seed ^ 0x12345678u;
  for (auto& px : rgb) px = static_cast<uint8_t>(splitmix32(ps_seed) & 0xFFu);

  std::vector<uint16_t> gpu_out_u8(6u * kVisOutDim, 0u);
  int n_toks = 0;
  CHECK(vis.encode_rgb_u8(cb, rgb.data(), 1, H_px, W_px, gpu_out_u8.data(), 6, &n_toks, &err));
  CHECK(n_toks == 6);

  const std::vector<float> ref_patches = ref_patchify_u8_to_bf16f32(rgb.data(), 1, H_px, W_px);
  const RefRunOut ref_out = run_cpu_reference(ref_m, ref_patches, 1, H_px / 16, W_px / 16);

  for (const char* stage : {"patch_embed", "after_pos", "block_0", "block_26"}) {
    std::vector<float> g_st;
    CHECK(vis.copy_stage_f32(stage, g_st, &err));
    const auto& r_st = (std::string(stage) == "patch_embed") ? ref_out.patch_embed
                       : (std::string(stage) == "after_pos") ? ref_out.after_pos
                       : (std::string(stage) == "block_0")   ? ref_out.block_0
                                                             : ref_out.block_26;
    const DiffStats ds = compare_vecs(g_st, r_st);
    std::printf("  [vis:%s] stage=%-11s max_abs=%.3e rel_l2=%.3e cos=%.7f\n",
                mode.c_str(), stage, ds.max_abs, ds.rel_l2, ds.cos_sim);
    CHECK(ds.rel_l2 < 2e-3 && ds.cos_sim > 0.99999);
  }

  std::vector<float> gpu_out_f32(gpu_out_u8.size());
  for (size_t i = 0; i < gpu_out_u8.size(); ++i) gpu_out_f32[i] = q4_vk_bf16_to_f32(gpu_out_u8[i]);
  const DiffStats ds_out = compare_vecs(gpu_out_f32, ref_out.out_embeds);
  std::printf("  [vis:%s] final_64x96 max_abs=%.3e rel_l2=%.3e cos=%.7f\n",
              mode.c_str(), ds_out.max_abs, ds_out.rel_l2, ds_out.cos_sim);
  CHECK(ds_out.rel_l2 < 5e-3 && ds_out.cos_sim > 0.99999);

  // Test 2: encode_image (FP32 patches) and encode_image_bf16 match encode_rgb_u8 BIT-FOR-BIT!
  std::vector<uint16_t> patches_bf16(ref_patches.size());
  for (size_t i = 0; i < ref_patches.size(); ++i) patches_bf16[i] = q4_vk_f32_to_bf16(ref_patches[i]);
  std::vector<uint16_t> gpu_out_f32in(6u * kVisOutDim, 0u);
  std::vector<uint16_t> gpu_out_bf16in(6u * kVisOutDim, 0u);
  int nt_f32 = 0, nt_bf16 = 0;
  CHECK(vis.encode_image(cb, ref_patches.data(), 1, H_px / 16, W_px / 16, gpu_out_f32in.data(), 6, &nt_f32, &err));
  CHECK(vis.encode_image_bf16(cb, patches_bf16.data(), 1, H_px / 16, W_px / 16, gpu_out_bf16in.data(), 6, &nt_bf16, &err));
  CHECK(nt_f32 == 6 && nt_bf16 == 6);
  CHECK(gpu_out_f32in == gpu_out_u8);
  CHECK(gpu_out_bf16in == gpu_out_u8);

  // Test 3: Multi-frame video (n_frames=3, 32x64 -> grid_t=2, grid_h=2, grid_w=4 -> S=16, N_vis=4)
  // Verify exact parity AND zero cross-frame attention leakage!
  if (mode == "q8") {
    const int fh = 32, fw = 64, nf = 3;
    std::vector<uint8_t> vid(static_cast<size_t>(nf) * fh * fw * 3u);
    for (auto& px : vid) px = static_cast<uint8_t>(splitmix32(ps_seed) & 0xFFu);
    std::vector<uint16_t> vid_out1(4u * kVisOutDim, 0u);
    int vnt1 = 0;
    CHECK(vis.encode_rgb_u8(cb, vid.data(), nf, fh, fw, vid_out1.data(), 4, &vnt1, &err));
    CHECK(vnt1 == 4);

    const std::vector<float> ref_vp = ref_patchify_u8_to_bf16f32(vid.data(), nf, fh, fw);
    const RefRunOut ref_vo = run_cpu_reference(ref_m, ref_vp, 2, fh / 16, fw / 16);
    std::vector<float> vid_f32(vid_out1.size());
    for (size_t i = 0; i < vid_out1.size(); ++i) vid_f32[i] = q4_vk_bf16_to_f32(vid_out1[i]);
    const DiffStats ds_vid = compare_vecs(vid_f32, ref_vo.out_embeds);
    std::printf("  [vis:q8] multi-frame(3x32x64) max_abs=%.3e rel_l2=%.3e cos=%.7f\n",
                ds_vid.max_abs, ds_vid.rel_l2, ds_vid.cos_sim);
    CHECK(ds_vid.rel_l2 < 5e-3 && ds_vid.cos_sim > 0.99999);

    // Mutate frame 2 completely; frame 0+1 tokens (first 2 output tokens) must stay BIT-FOR-BIT identical!
    const size_t frame_bytes = static_cast<size_t>(fh) * fw * 3u;
    for (size_t i = 2u * frame_bytes; i < 3u * frame_bytes; ++i) vid[i] ^= 0xFFu;
    std::vector<uint16_t> vid_out2(4u * kVisOutDim, 0u);
    int vnt2 = 0;
    CHECK(vis.encode_rgb_u8(cb, vid.data(), nf, fh, fw, vid_out2.data(), 4, &vnt2, &err));
    CHECK(vnt2 == 4);
    CHECK(std::memcmp(vid_out1.data(), vid_out2.data(), 2u * kVisOutDim * sizeof(uint16_t)) == 0);
    CHECK(std::memcmp(vid_out1.data() + 2u * kVisOutDim, vid_out2.data() + 2u * kVisOutDim,
                      2u * kVisOutDim * sizeof(uint16_t)) != 0);

    // Tiny 32x32 single-token edge case
    std::vector<uint8_t> tiny(32u * 32u * 3u, 128u);
    std::vector<uint16_t> tiny_out(kVisOutDim, 0u);
    int tnt = 0;
    CHECK(vis.encode_rgb_u8(cb, tiny.data(), 1, 32, 32, tiny_out.data(), 1, &tnt, &err));
    CHECK(tnt == 1);
    for (uint16_t v : tiny_out) CHECK(std::isfinite(q4_vk_bf16_to_f32(v)));
  }

  // Test 4: Unload releases 100% of VRAM and reload reproduces bit-for-bit identical output
  vis.unload();
  CHECK(!vis.is_loaded());
  CHECK(vis.weight_bytes() == 0u && vis.scratch_bytes() == 0u && vis.vram_bytes() == 0u);
  CHECK(ctx.allocated_device_bytes() == base_vram);

  vis.set_capture(false);
  CHECK(vis.load(tmp_path, 32, &err));
  std::vector<uint16_t> gpu_out_reload(6u * kVisOutDim, 0u);
  CHECK(vis.encode_rgb_u8(cb, rgb.data(), 1, H_px, W_px, gpu_out_reload.data(), 6, &n_toks, &err));
  CHECK(gpu_out_reload == gpu_out_u8);
  vis.unload();
  CHECK(ctx.allocated_device_bytes() == base_vram);
}

void test_malformed_and_errors(yskn_vk::rt::Context& ctx, yskn_vk::rt::PipelineSet& ps,
                               yskn_vk::rt::Transfer& xfer, yskn_vk::rt::CommandBatch& cb) {
  const uint64_t base_vram = ctx.allocated_device_bytes();
  Q4VkVisionEngine vis(ctx, ps, xfer);
  std::string err;

  // 1. Encode before load fails
  std::vector<uint8_t> rgb32(32u * 32u * 3u, 0u);
  std::vector<float> pf(4u * kVisPatchDim, 0.0f);
  std::vector<uint16_t> out(kVisOutDim, 0u);
  CHECK(!vis.encode_rgb_u8(cb, rgb32.data(), 1, 32, 32, out.data(), 1, nullptr, &err));
  CHECK(!vis.encode_image(cb, pf.data(), 1, 2, 2, out.data(), 1, nullptr, &err));

  // 2. Bad files: missing, empty, truncated, bad magic, bad version, corrupt JSON, bad config, OOB offset
  CHECK(!vis.load("", 16, &err));
  CHECK(!vis.load("/nonexistent/does_not_exist_yqv4.yskn", 16, &err));

  auto write_bad = [&](const std::string& tag, const std::vector<uint8_t>& data) {
    const std::string p = make_temp_yqv4_path("bad_" + tag);
    TempFile tf(p);
    {
      std::ofstream f(p, std::ios::binary | std::ios::trunc);
      if (!data.empty()) f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    }
    err.clear();
    CHECK(!vis.load(p, 16, &err));
    CHECK(!vis.is_loaded());
    CHECK(vis.vram_bytes() == 0u);
    CHECK(ctx.allocated_device_bytes() == base_vram);
  };

  write_bad("empty", {});
  write_bad("short", {'Y', 'Q', 'V', '4', 1, 0, 0, 0});
  write_bad("magic", std::vector<uint8_t>(64, 'X'));

  {
    std::vector<uint8_t> bad_ver(64, 0);
    std::memcpy(bad_ver.data(), "YQV4", 4);
    uint32_t v = 99u;
    std::memcpy(bad_ver.data() + 4, &v, 4);
    write_bad("ver", bad_ver);
  }
  {
    std::vector<uint8_t> bad_json(64, 0);
    std::memcpy(bad_json.data(), "YQV4", 4);
    uint32_t v = 1u;
    uint64_t jlen = 8u, doff = 40u, dsz = 24u;
    std::memcpy(bad_json.data() + 4, &v, 4);
    std::memcpy(bad_json.data() + 8, &jlen, 8);
    std::memcpy(bad_json.data() + 16, &doff, 8);
    std::memcpy(bad_json.data() + 24, &dsz, 8);
    std::memcpy(bad_json.data() + 32, "{notjson", 8);
    write_bad("json", bad_json);
  }
  {
    const std::string bad_cfg_js = R"({"model":{"kind":"wrong_kind","depth":27},"tensors":[]})";
    const uint64_t jlen = bad_cfg_js.size();
    const uint64_t doff = 32u + jlen;
    const uint64_t dsz = 64u;
    std::vector<uint8_t> buf(static_cast<size_t>(doff + dsz), 0);
    std::memcpy(buf.data(), "YQV4", 4);
    uint32_t v = 1u;
    std::memcpy(buf.data() + 4, &v, 4);
    std::memcpy(buf.data() + 8, &jlen, 8);
    std::memcpy(buf.data() + 16, &doff, 8);
    std::memcpy(buf.data() + 24, &dsz, 8);
    std::memcpy(buf.data() + 32, bad_cfg_js.data(), bad_cfg_js.size());
    write_bad("cfg", buf);
  }
  {
    // Overflowing jlen / data_sz
    std::vector<uint8_t> ovf(64, 0);
    std::memcpy(ovf.data(), "YQV4", 4);
    uint32_t v = 1u;
    uint64_t huge = UINT64_MAX - 8u;
    std::memcpy(ovf.data() + 4, &v, 4);
    std::memcpy(ovf.data() + 8, &huge, 8);
    std::memcpy(ovf.data() + 16, &huge, 8);
    std::memcpy(ovf.data() + 24, &huge, 8);
    write_bad("ovf", ovf);
  }

  // 3. Load a valid file and test invalid runtime arguments (must fail cleanly without crashing/leaking)
  const std::string valid_p = make_temp_yqv4_path("valid_argtest");
  TempFile vtf(valid_p);
  RefModel dummy_ref;
  build_synthetic_yqv4(valid_p, "q8", 777u, dummy_ref);
  CHECK(vis.load(valid_p, 8, &err));

  CHECK(!vis.encode_rgb_u8(cb, nullptr, 1, 32, 32, out.data(), 1, nullptr, &err));
  CHECK(!vis.encode_rgb_u8(cb, rgb32.data(), 1, 32, 32, nullptr, 1, nullptr, &err));
  CHECK(!vis.encode_rgb_u8(cb, rgb32.data(), 0, 32, 32, out.data(), 1, nullptr, &err));
  CHECK(!vis.encode_rgb_u8(cb, rgb32.data(), 1, 30, 32, out.data(), 1, nullptr, &err));
  CHECK(!vis.encode_rgb_u8(cb, rgb32.data(), 1, 32, 48, out.data(), 1, nullptr, &err));
  CHECK(!vis.encode_rgb_u8(cb, rgb32.data(), 1, 64, 64, out.data(), 3, nullptr, &err));  // needs 4 tokens, max=3
  CHECK(!vis.encode_rgb_u8(cb, rgb32.data(), 1, 1 << 20, 1 << 20, out.data(), 1, nullptr, &err));  // overflow
  CHECK(!vis.encode_image(cb, pf.data(), 1, 3, 2, out.data(), 2, nullptr, &err));  // odd grid_h
  CHECK(!vis.encode_image(cb, pf.data(), 1, 2, 3, out.data(), 2, nullptr, &err));  // odd grid_w
  CHECK(!vis.encode_image(cb, pf.data(), 0, 2, 2, out.data(), 1, nullptr, &err));  // grid_t == 0
  CHECK(!vis.encode_image(cb, pf.data(), 1, 4, 4, out.data(), 3, nullptr, &err));  // max_out_toks too small

  // Valid encode still succeeds cleanly right after all those rejected calls!
  int ok_nt = 0;
  CHECK(vis.encode_rgb_u8(cb, rgb32.data(), 1, 32, 32, out.data(), 1, &ok_nt, &err));
  CHECK(ok_nt == 1);

  vis.unload();
  CHECK(ctx.allocated_device_bytes() == base_vram);
  std::printf("  [PASS] malformed YQV4, invalid args, overflow guards, VRAM lifecycle\n");
}

int run_real_harness(int argc, char** argv) {
  if (argc < 7) {
    std::fprintf(stderr, "Usage: %s --real <yqv4.yskn> <rgb.bin> <H> <W> <out.bin> [stage_prefix]\n", argv[0]);
    return 2;
  }
  const std::string yqv4 = argv[2];
  const std::string rgb_path = argv[3];
  const int H = std::atoi(argv[4]);
  const int W = std::atoi(argv[5]);
  const std::string out_path = argv[6];
  const std::string stage_prefix = (argc >= 8) ? argv[7] : "";

  std::ifstream ifs(rgb_path, std::ios::binary);
  CHECK(ifs.good());
  std::vector<uint8_t> rgb(static_cast<size_t>(H) * static_cast<size_t>(W) * 3u);
  ifs.read(reinterpret_cast<char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
  CHECK(ifs.gcount() == static_cast<std::streamsize>(rgb.size()));

  auto ctx = yskn_vk::rt::Context::create();
  yskn_vk::rt::PipelineSet ps(*ctx);
  yskn_vk::rt::Transfer xfer(*ctx);
  yskn_vk::rt::CommandBatch cb(*ctx);

  const uint64_t base_vram = ctx->allocated_device_bytes();
  Q4VkVisionEngine vis(*ctx, ps, xfer);
  if (!stage_prefix.empty()) vis.set_capture(true);

  std::string err;
  const auto t0 = std::chrono::steady_clock::now();
  if (!vis.load(yqv4, (H / 16) * (W / 16), &err)) {
    std::fprintf(stderr, "load failed: %s\n", err.c_str());
    return 1;
  }
  const auto t1 = std::chrono::steady_clock::now();

  const int n_toks = (H / 32) * (W / 32);
  std::vector<uint16_t> out(static_cast<size_t>(n_toks) * kVisOutDim);
  int got_toks = 0;
  if (!vis.encode_rgb_u8(cb, rgb.data(), 1, H, W, out.data(), n_toks, &got_toks, &err)) {
    std::fprintf(stderr, "encode_rgb_u8 failed: %s\n", err.c_str());
    return 1;
  }
  const auto t2 = std::chrono::steady_clock::now();

  // Warm run timing
  std::vector<uint16_t> out2(static_cast<size_t>(n_toks) * kVisOutDim);
  if (!vis.encode_rgb_u8(cb, rgb.data(), 1, H, W, out2.data(), n_toks, &got_toks, &err)) {
    std::fprintf(stderr, "warm encode_rgb_u8 failed: %s\n", err.c_str());
    return 1;
  }
  const auto t3 = std::chrono::steady_clock::now();
  CHECK(out == out2);  // deterministic bit-for-bit

  const double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  const double cold_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
  const double warm_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
  std::printf("[real] device='%s' mode=%s H=%d W=%d toks=%d load=%.1f ms cold=%.1f ms warm=%.1f ms "
              "weights=%.1f MiB scratch=%.1f MiB\n",
              ctx->caps().device_name.c_str(), vis.mode().c_str(), H, W, got_toks,
              load_ms, cold_ms, warm_ms,
              static_cast<double>(vis.weight_bytes()) / (1024.0 * 1024.0),
              static_cast<double>(vis.scratch_bytes()) / (1024.0 * 1024.0));

  std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
  CHECK(ofs.good());
  ofs.write(reinterpret_cast<const char*>(out.data()),
            static_cast<std::streamsize>(out.size() * sizeof(uint16_t)));
  CHECK(ofs.good());

  if (!stage_prefix.empty()) {
    for (const char* st : {"patch_embed", "after_pos", "block_0", "block_26"}) {
      std::vector<float> buf;
      CHECK(vis.copy_stage_f32(st, buf, &err));
      std::ofstream sf(stage_prefix + "_" + st + ".f32", std::ios::binary | std::ios::trunc);
      sf.write(reinterpret_cast<const char*>(buf.data()),
               static_cast<std::streamsize>(buf.size() * sizeof(float)));
      CHECK(sf.good());
    }
  }

  vis.unload();
  CHECK(vis.vram_bytes() == 0u);
  CHECK(ctx->allocated_device_bytes() == base_vram);
  return 0;
}

}  // namespace

void test_individual_kernels(yskn_vk::rt::Context& ctx, yskn_vk::rt::PipelineSet& ps,
                             yskn_vk::rt::Transfer& xfer, yskn_vk::rt::CommandBatch& cb) {
  uint32_t seed = 424242u;
  auto arena = std::make_unique<yskn_vk::rt::Arena>(ctx, 32ull << 20, "kt_arena", yskn_vk::rt::MemKind::Device);

  // K2: LayerNorm (S=24, H=1152) including huge outlier values (~10,000 like real Qwen4 block_26!)
  {
    const int S = 24;
    std::vector<float> h_x(static_cast<size_t>(S) * kVisHidden);
    std::vector<uint16_t> h_w(kVisHidden), h_b(kVisHidden), h_gpu(static_cast<size_t>(S) * kVisHidden);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = rand_sym(seed, 50.0f);
    h_x[7 * kVisHidden + 100] = 10700.0f;
    h_x[7 * kVisHidden + 500] = -1550.0f;
    for (int d = 0; d < kVisHidden; ++d) {
      h_w[static_cast<size_t>(d)] = q4_vk_f32_to_bf16(1.0f + rand_sym(seed, 0.2f));
      h_b[static_cast<size_t>(d)] = q4_vk_f32_to_bf16(rand_sym(seed, 0.2f));
    }
    auto sl_x = arena->alloc(h_x.size() * 4);
    auto sl_w = arena->alloc(h_w.size() * 2);
    auto sl_b = arena->alloc(h_b.size() * 2);
    auto sl_y = arena->alloc(h_gpu.size() * 2);
    xfer.upload(sl_x, h_x.data(), h_x.size() * 4);
    xfer.upload(sl_w, h_w.data(), h_w.size() * 2);
    xfer.upload(sl_b, h_b.data(), h_b.size() * 2);
    struct { uint32_t S; float eps; } pc{static_cast<uint32_t>(S), 1e-6f};
    cb.begin();
    cb.dispatch(ps.embedded("shaders/vision/vis_layernorm", 4, sizeof(pc)),
                {sl_x.view(), sl_w.view(), sl_b.view(), sl_y.view()}, &pc, sizeof(pc), static_cast<uint32_t>(S), 1u, 1u);
    cb.barrier_compute_to_transfer();
    cb.submit_and_wait();
    xfer.download(sl_y, h_gpu.data(), h_gpu.size() * 2);
    int mismatches = 0;
    double max_abs = 0.0;
    for (int r = 0; r < S; ++r) {
      double sm = 0.0;
      for (int d = 0; d < kVisHidden; ++d) sm += h_x[static_cast<size_t>(r) * kVisHidden + d];
      const double mean = sm / kVisHidden;
      double sv = 0.0;
      for (int d = 0; d < kVisHidden; ++d) {
        const double a = h_x[static_cast<size_t>(r) * kVisHidden + d] - mean;
        sv += a * a;
      }
      const double rs = 1.0 / std::sqrt(sv / kVisHidden + 1e-6);
      for (int d = 0; d < kVisHidden; ++d) {
        const float ref_f = static_cast<float>((h_x[static_cast<size_t>(r) * kVisHidden + d] - mean) * rs) *
                            q4_vk_bf16_to_f32(h_w[static_cast<size_t>(d)]) +
                            q4_vk_bf16_to_f32(h_b[static_cast<size_t>(d)]);
        const uint16_t ref_bf = q4_vk_f32_to_bf16(ref_f);
        const uint16_t got_bf = h_gpu[static_cast<size_t>(r) * kVisHidden + d];
        if (ref_bf != got_bf) ++mismatches;
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(q4_vk_bf16_to_f32(got_bf)) - ref_f));
      }
    }
    std::printf("  [kern] vis_layernorm: max_abs=%.3e bf16_diff=%d/%zu\n", max_abs, mismatches, h_gpu.size());
  }

  // K4: vis_qkv_rope (S=1200, gh=30, gw=40)
  {
    const int S = 1200, gh = 30, gw = 40;
    std::vector<uint16_t> h_qkv(static_cast<size_t>(S) * kVisQkvDim);
    for (auto& v : h_qkv) v = q4_vk_f32_to_bf16(rand_sym(seed, 5.0f));
    std::vector<uint16_t> h_q(static_cast<size_t>(kVisHeads) * S * kVisHeadDim);
    std::vector<uint16_t> h_k(h_q.size()), h_v(h_q.size());
    auto sl_qkv = arena->alloc(h_qkv.size() * 2);
    auto sl_q = arena->alloc(h_q.size() * 2);
    auto sl_k = arena->alloc(h_k.size() * 2);
    auto sl_v = arena->alloc(h_v.size() * 2);
    xfer.upload(sl_qkv, h_qkv.data(), h_qkv.size() * 2);
    struct { uint32_t S, gh, gw, pad; float inv_freq[20]; } pc{};
    pc.S = S; pc.gh = gh; pc.gw = gw;
    for (int k = 0; k < 18; ++k) pc.inv_freq[k] = static_cast<float>(1.0 / std::pow(10000.0, (2.0 * k) / 36.0));
    cb.begin();
    cb.dispatch(ps.embedded("shaders/vision/vis_qkv_rope", 4, sizeof(pc)),
                {sl_qkv.view(), sl_q.view(), sl_k.view(), sl_v.view()}, &pc, sizeof(pc), S, kVisHeads, 1u);
    cb.barrier_compute_to_transfer();
    cb.submit_and_wait();
    xfer.download(sl_q, h_q.data(), h_q.size() * 2);
    xfer.download(sl_k, h_k.data(), h_k.size() * 2);
    xfer.download(sl_v, h_v.data(), h_v.size() * 2);
    int q_diff = 0, k_diff = 0, v_diff = 0;
    for (int s = 0; s < S; ++s) {
      int r = 0, c = 0;
      ref_patch_rc(s, gh, gw, r, c);
      for (int h = 0; h < kVisHeads; ++h) {
        const size_t q_off = static_cast<size_t>(s) * kVisQkvDim + h * kVisHeadDim;
        const size_t dst = (static_cast<size_t>(h) * S + s) * kVisHeadDim;
        for (int d = 0; d < 36; ++d) {
          const double ang = (d < 18) ? (r * static_cast<double>(pc.inv_freq[d]))
                                      : (c * static_cast<double>(pc.inv_freq[d - 18]));
          const double sn = std::sin(ang), cs = std::cos(ang);
          const float q0 = q4_vk_bf16_to_f32(h_qkv[q_off + d]);
          const float q1 = q4_vk_bf16_to_f32(h_qkv[q_off + d + 36]);
          if (h_q[dst + d] != q4_vk_f32_to_bf16(static_cast<float>(q0 * cs - q1 * sn))) ++q_diff;
          if (h_q[dst + d + 36] != q4_vk_f32_to_bf16(static_cast<float>(q1 * cs + q0 * sn))) ++q_diff;
          const float k0 = q4_vk_bf16_to_f32(h_qkv[q_off + kVisHidden + d]);
          const float k1 = q4_vk_bf16_to_f32(h_qkv[q_off + kVisHidden + d + 36]);
          if (h_k[dst + d] != q4_vk_f32_to_bf16(static_cast<float>(k0 * cs - k1 * sn))) ++k_diff;
          if (h_k[dst + d + 36] != q4_vk_f32_to_bf16(static_cast<float>(k1 * cs + k0 * sn))) ++k_diff;
          if (h_v[dst + d] != h_qkv[q_off + 2 * kVisHidden + d]) ++v_diff;
          if (h_v[dst + d + 36] != h_qkv[q_off + 2 * kVisHidden + d + 36]) ++v_diff;
        }
      }
    }
    std::printf("  [kern] vis_qkv_rope(S=1200): q_diff=%d k_diff=%d v_diff=%d / %zu\n", q_diff, k_diff, v_diff, h_q.size());
    CHECK(v_diff == 0 && q_diff < 500 && k_diff < 500);
  }

  // K5: vis_attn_hd72 (hw=130, non-multiple of 32, large scores like real ViT!)
  {
    const int hw = 130, S = hw;
    std::vector<uint16_t> h_q(static_cast<size_t>(kVisHeads) * S * kVisHeadDim);
    std::vector<uint16_t> h_k(h_q.size()), h_v(h_q.size());
    for (size_t i = 0; i < h_q.size(); ++i) {
      h_q[i] = q4_vk_f32_to_bf16(rand_sym(seed, 4.0f));
      h_k[i] = q4_vk_f32_to_bf16(rand_sym(seed, 4.0f));
      h_v[i] = q4_vk_f32_to_bf16(rand_sym(seed, 4.0f));
    }
    // Add an extreme peak key at k=100 (tile 3) to test online softmax rescaling!
    for (int d = 0; d < kVisHeadDim; ++d) {
      h_k[static_cast<size_t>(0) * S * kVisHeadDim + 100 * kVisHeadDim + d] =
          h_q[static_cast<size_t>(0) * S * kVisHeadDim + 5 * kVisHeadDim + d];
    }
    std::vector<uint16_t> h_out(static_cast<size_t>(S) * kVisHidden);
    auto sl_q = arena->alloc(h_q.size() * 2);
    auto sl_k = arena->alloc(h_k.size() * 2);
    auto sl_v = arena->alloc(h_v.size() * 2);
    auto sl_o = arena->alloc(h_out.size() * 2);
    xfer.upload(sl_q, h_q.data(), h_q.size() * 2);
    xfer.upload(sl_k, h_k.data(), h_k.size() * 2);
    xfer.upload(sl_v, h_v.data(), h_v.size() * 2);
    struct { uint32_t S, hw; } pc{static_cast<uint32_t>(S), static_cast<uint32_t>(hw)};
    cb.begin();
    cb.dispatch(ps.embedded("shaders/vision/vis_attn_hd72", 4, sizeof(pc)),
                {sl_q.view(), sl_k.view(), sl_v.view(), sl_o.view()},
                &pc, sizeof(pc), (hw + 31u) / 32u, kVisHeads, 1u);
    cb.barrier_compute_to_transfer();
    cb.submit_and_wait();
    xfer.download(sl_o, h_out.data(), h_out.size() * 2);

    std::vector<float> gpu_f(h_out.size()), ref_f(h_out.size());
    for (size_t i = 0; i < h_out.size(); ++i) gpu_f[i] = q4_vk_bf16_to_f32(h_out[i]);
    const double scale = 1.0 / std::sqrt(72.0);
    std::vector<double> probs(static_cast<size_t>(hw));
    for (int h = 0; h < kVisHeads; ++h) {
      for (int qi = 0; qi < hw; ++qi) {
        double mx = -1e300;
        for (int ki = 0; ki < hw; ++ki) {
          double dot = 0.0;
          for (int d = 0; d < kVisHeadDim; ++d) {
            dot += static_cast<double>(q4_vk_bf16_to_f32(h_q[(static_cast<size_t>(h) * S + qi) * kVisHeadDim + d])) *
                   static_cast<double>(q4_vk_bf16_to_f32(h_k[(static_cast<size_t>(h) * S + ki) * kVisHeadDim + d]));
          }
          probs[static_cast<size_t>(ki)] = dot * scale;
          if (probs[static_cast<size_t>(ki)] > mx) mx = probs[static_cast<size_t>(ki)];
        }
        double den = 0.0;
        for (int ki = 0; ki < hw; ++ki) {
          probs[static_cast<size_t>(ki)] = std::exp(probs[static_cast<size_t>(ki)] - mx);
          den += probs[static_cast<size_t>(ki)];
        }
        for (int d = 0; d < kVisHeadDim; ++d) {
          double acc = 0.0;
          for (int ki = 0; ki < hw; ++ki) {
            acc += probs[static_cast<size_t>(ki)] *
                   static_cast<double>(q4_vk_bf16_to_f32(h_v[(static_cast<size_t>(h) * S + ki) * kVisHeadDim + d]));
          }
          ref_f[static_cast<size_t>(qi) * kVisHidden + h * kVisHeadDim + d] =
              q4_vk_bf16_to_f32(q4_vk_f32_to_bf16(static_cast<float>(acc / den)));
        }
      }
    }
    const DiffStats ds = compare_vecs(gpu_f, ref_f);
    std::printf("  [kern] vis_attn_hd72(hw=130): max_abs=%.3e rel_l2=%.3e cos=%.7f\n", ds.max_abs, ds.rel_l2, ds.cos_sim);
    CHECK(ds.rel_l2 < 1e-3 && ds.cos_sim > 0.999999);
  }

  // K3: vis_gemm_q8 (M=130, N=4304, K=1152, ldo=4320, mode=3 GELU_TANH) + fc2 (M=130, N=1152, K=4320, mode=2 RESID)
  {
    const int M = 130, N = 4304, K = 1152, ldo = 4320;
    std::vector<uint16_t> h_a(static_cast<size_t>(M) * K);
    for (auto& v : h_a) v = q4_vk_f32_to_bf16(rand_sym(seed, 3.0f));
    std::vector<int8_t> h_wq(static_cast<size_t>(N) * K);
    std::vector<uint16_t> h_wsc(static_cast<size_t>(N) * (K / 32));
    std::vector<uint16_t> h_b(static_cast<size_t>(N));
    for (auto& v : h_wq) v = static_cast<int8_t>(static_cast<int>(splitmix32(seed) % 255u) - 127);
    for (auto& v : h_wsc) v = q4_vk_f32_to_f16(0.001f + std::fabs(rand_sym(seed, 0.01f)));
    for (auto& v : h_b) v = q4_vk_f32_to_bf16(rand_sym(seed, 0.5f));
    std::vector<uint16_t> h_out(static_cast<size_t>(M) * ldo, 0xFFFFu);
    auto sl_a = arena->alloc(h_a.size() * 2);
    auto sl_wq = arena->alloc(h_wq.size());
    auto sl_wsc = arena->alloc(h_wsc.size() * 2);
    auto sl_b = arena->alloc(h_b.size() * 2);
    auto sl_of = arena->alloc(256);
    auto sl_oh = arena->alloc(h_out.size() * 2);
    xfer.upload(sl_a, h_a.data(), h_a.size() * 2);
    xfer.upload(sl_wq, h_wq.data(), h_wq.size());
    xfer.upload(sl_wsc, h_wsc.data(), h_wsc.size() * 2);
    xfer.upload(sl_b, h_b.data(), h_b.size() * 2);
    xfer.upload(sl_oh, h_out.data(), h_out.size() * 2);
    struct { uint32_t M, N, K, lda, ldo, mode, has_bias; } pc{M, N, K, K, ldo, 3u, 1u};
    cb.begin();
    cb.dispatch(ps.embedded("shaders/vision/vis_gemm_q8", 6, sizeof(pc)),
                {sl_a.view(), sl_wq.view(), sl_wsc.view(), sl_b.view(), sl_of.view(), sl_oh.view()},
                &pc, sizeof(pc), (ldo + 63u) / 64u, (M + 63u) / 64u, 1u);
    cb.barrier_compute_to_transfer();
    cb.submit_and_wait();
    xfer.download(sl_oh, h_out.data(), h_out.size() * 2);
    // Verify padded tail columns 4304..4319 are strictly zero!
    int pad_nz = 0;
    for (int r = 0; r < M; ++r) {
      for (int c = N; c < ldo; ++c) {
        if (h_out[static_cast<size_t>(r) * ldo + c] != 0u) ++pad_nz;
      }
    }
    // Spot check 10 rows against FP64 reference
    double max_abs = 0.0;
    double err_sq = 0.0, ref_sq = 0.0;
    int ulp_gt1 = 0;
    int shown = 0;
    for (int r = 0; r < M; r += 13) {
      for (int c = 0; c < N; ++c) {
        double acc = 0.0;
        for (int b = 0; b < K / 32; ++b) {
          const double sc = q4_vk_f16_to_f32(h_wsc[static_cast<size_t>(c) * (K / 32) + b]);
          for (int k = 0; k < 32; ++k) {
            const double av = q4_vk_bf16_to_f32(h_a[static_cast<size_t>(r) * K + b * 32 + k]);
            const double wv = static_cast<double>(h_wq[static_cast<size_t>(c) * K + b * 32 + k]) * sc;
            acc += av * wv;
          }
        }
        const float rf = ref_gelu_tanh(static_cast<float>(acc) + q4_vk_bf16_to_f32(h_b[static_cast<size_t>(c)]));
        const uint16_t rbf = q4_vk_f32_to_bf16(rf);
        const uint16_t gbf = h_out[static_cast<size_t>(r) * ldo + c];
        const float gf = q4_vk_bf16_to_f32(gbf);
        const float rf_bf = q4_vk_bf16_to_f32(rbf);
        const double d = std::fabs(static_cast<double>(gf) - rf_bf);
        err_sq += d * d;
        ref_sq += static_cast<double>(rf_bf) * rf_bf;
        if (d > 1e-6 && std::abs(static_cast<int>(gbf) - static_cast<int>(rbf)) > 1) {
          ++ulp_gt1;
          if (shown < 5) {
            std::printf("    DIFF r=%d c=%d acc=%.6f rf=%.6f rbf=0x%04x gbf=0x%04x gf=%.6f\n",
                        r, c, acc, rf, rbf, gbf, gf);
            ++shown;
          }
        }
        max_abs = std::max(max_abs, d);
      }
    }
    const double rel_l2 = std::sqrt(err_sq / std::max(ref_sq, 1e-30));
    std::printf("  [kern] vis_gemm_q8(fc1_gelu_tanh,M=130): pad_nz=%d ulp_gt1=%d rel_l2=%.3e max_abs=%.3e\n",
                pad_nz, ulp_gt1, rel_l2, max_abs);
    CHECK(pad_nz == 0 && ulp_gt1 == 0 && rel_l2 < 5e-4);
  }
}

int main(int argc, char** argv) {
  if (argc >= 2 && std::string(argv[1]) == "--real") {
    return run_real_harness(argc, argv);
  }
  auto ctx = yskn_vk::rt::Context::create();
  yskn_vk::rt::PipelineSet ps(*ctx);
  yskn_vk::rt::Transfer xfer(*ctx);
  yskn_vk::rt::CommandBatch cb(*ctx);

  std::printf("test_vision on '%s'\n", ctx->caps().device_name.c_str());
  test_individual_kernels(*ctx, ps, xfer, cb);
  test_mode_parity(*ctx, ps, xfer, cb, "bf16", 101u);
  test_mode_parity(*ctx, ps, xfer, cb, "q8", 202u);
  test_mode_parity(*ctx, ps, xfer, cb, "mxfp8", 303u);
  test_malformed_and_errors(*ctx, ps, xfer, cb);
  std::printf("PASS test_vision (BF16/Q8_32/MXFP8 parity, multi-frame isolation, malformed/lifecycle)\n");
  return 0;
}
