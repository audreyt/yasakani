// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Native Vulkan Qwen4-35B-A3B Vision Tower Engine Implementation (`Q4VkVisionEngine`).
#include "q4_vk_vision.hpp"

#include "../core/mapped_file.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

namespace yskn_q4_vk {

namespace {

constexpr int kVisDtBf16  = yskn_q4::DT_BF16;   // 1
constexpr int kVisDtQ8    = yskn_q4::DT_Q8_32;  // 2
constexpr int kVisDtMxfp8 = yskn_q4::DT_MXFP8;  // 6

enum VisEpilogueMode : uint32_t {
  EP_BIAS_F32       = 0u,
  EP_BIAS_BF16      = 1u,
  EP_BIAS_RESID     = 2u,
  EP_BIAS_GELU_TANH = 3u,
  EP_BIAS_GELU_ERF  = 4u,
};

struct PatchifyPush {
  uint32_t n_frames;
  uint32_t h_px;
  uint32_t w_px;
  uint32_t grid_h;
  uint32_t grid_w;
};

struct F32ToBf16Push {
  uint32_t n_pairs;
};

struct AddPosPush {
  uint32_t S;
  uint32_t grid_h;
  uint32_t grid_w;
};

struct LayerNormPush {
  uint32_t S;
  float eps;
};

struct VisGemmPush {
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t lda;
  uint32_t ldo;
  uint32_t mode;
  uint32_t has_bias;
};

struct VisRopePush {
  uint32_t S;
  uint32_t grid_h;
  uint32_t grid_w;
  uint32_t pad0;
  float inv_freq[20];  // 5 vec4s (entries 0..17 used, 18..19 zero); total 96 B <= 128 B
};
static_assert(sizeof(VisRopePush) == 96, "VisRopePush layout must match vis_qkv_rope.comp");

struct VisAttnPush {
  uint32_t S;
  uint32_t hw;
};

inline uint32_t ceil_div(uint32_t a, uint32_t b) noexcept {
  return (a + b - 1u) / b;
}

inline VkDeviceSize align_up_16(VkDeviceSize bytes) noexcept {
  const VkDeviceSize v = std::max<VkDeviceSize>(bytes, 16u);
  return (v + 15u) & ~VkDeviceSize(15u);
}

inline VkDeviceSize align_up_view(VkDeviceSize bytes, VkDeviceSize align) noexcept {
  const VkDeviceSize v = align_up_16(bytes);
  return (v + align - 1u) & ~(align - 1u);
}

struct VisLinearWeight {
  VkBufSlice w{};
  VkBufSlice scale{};
  VkBufSlice bias{};
  int dtype = kVisDtBf16;
  int N = 0;
  int K = 0;
};

struct VisBlockWeights {
  VkBufSlice norm1_w{};
  VkBufSlice norm1_b{};
  VkBufSlice norm2_w{};
  VkBufSlice norm2_b{};
  VisLinearWeight qkv{};
  VisLinearWeight proj{};
  VisLinearWeight fc1{};
  VisLinearWeight fc2{};
};

bool validate_grid(int grid_t, int grid_h, int grid_w, int max_out_toks,
                   int& out_S, int& out_toks, std::string* err) {
  if (grid_t <= 0 || grid_h <= 0 || grid_w <= 0 ||
      (grid_h % yskn_q4::kVisMerge) != 0 || (grid_w % yskn_q4::kVisMerge) != 0) {
    if (err) *err = "Invalid vision grid_thw (grid_h and grid_w must be positive even integers)";
    return false;
  }
  const int64_t hw64 = static_cast<int64_t>(grid_h) * static_cast<int64_t>(grid_w);
  if (hw64 <= 0 || hw64 > std::numeric_limits<int32_t>::max() / static_cast<int64_t>(grid_t)) {
    if (err) *err = "Invalid vision grid_thw (patch count overflows 32-bit int)";
    return false;
  }
  const int64_t s64 = hw64 * static_cast<int64_t>(grid_t);
  constexpr int64_t kMerge2 = static_cast<int64_t>(yskn_q4::kVisMerge) * yskn_q4::kVisMerge;
  const int64_t toks64 = s64 / kMerge2;
  if (toks64 <= 0 || max_out_toks <= 0 || toks64 > static_cast<int64_t>(max_out_toks)) {
    if (err) *err = "Vision output tokens exceed max_out_toks";
    return false;
  }
  // Guard uint32 indexing in shaders (S * 4320 * 2 <= maxStorageBufferRange and S * 1536 * 4 <= UINT32_MAX).
  const uint64_t s_u64 = static_cast<uint64_t>(s64);
  if (s_u64 > std::numeric_limits<uint32_t>::max() / (static_cast<uint64_t>(yskn_q4::kVisInterPad) * 2ull) ||
      s_u64 > std::numeric_limits<size_t>::max() / (static_cast<size_t>(yskn_q4::kVisPatchDim) * sizeof(float))) {
    if (err) *err = "Invalid vision grid_thw (patch buffer size overflow)";
    return false;
  }
  out_S = static_cast<int>(s64);
  out_toks = static_cast<int>(toks64);
  return true;
}

}  // namespace

struct Q4VkVisionEngine::Impl {
  yskn_vk::rt::Context& ctx;
  yskn_vk::rt::PipelineSet& ps;
  yskn_vk::rt::Transfer& xfer;

  bool loaded = false;
  std::string mode_str;
  int inter_stride = yskn_q4::kVisInter;
  float eps = 1e-6f;
  std::array<float, 20> rope_inv_freq{};

  std::unique_ptr<yskn_vk::rt::Arena> weight_arena;
  std::unique_ptr<yskn_vk::rt::Arena> scratch_arena;
  std::unique_ptr<yskn_vk::rt::Buffer> d_in_f32_buf;
  std::unique_ptr<yskn_vk::rt::Buffer> d_rgb_u8_buf;

  VisLinearWeight patch_proj{};
  VkBufSlice pos_embed{};
  std::array<VisBlockWeights, yskn_q4::kVisDepth> blocks{};
  VkBufSlice merger_norm_w{};
  VkBufSlice merger_norm_b{};
  VisLinearWeight merger_fc1{};
  VisLinearWeight merger_fc2{};

  int cap_patches = 0;
  VkBufSlice d_x{};         // [S, 1152] FP32
  VkBufSlice d_lnb{};       // [S, 1152] BF16 (also [S/4, 4608] BF16 merger input)
  VkBufSlice d_qkv{};       // [S, 3456] BF16
  VkBufSlice d_q{};         // [16, S, 72] BF16
  VkBufSlice d_k{};         // [16, S, 72] BF16
  VkBufSlice d_v{};         // [16, S, 72] BF16
  VkBufSlice d_mlp{};       // [S, 4320] BF16 (reused for [S, 1536] patches & [S/4, 4608] merger hidden)
  VkBufSlice d_out{};       // [S/4, 2048] BF16

  bool capture = false;
  int last_S = 0;
  VkBufSlice d_cap_patch{};
  VkBufSlice d_cap_pos{};
  VkBufSlice d_cap_blk0{};
  VkBufSlice d_cap_blk26{};

  Impl(yskn_vk::rt::Context& c, yskn_vk::rt::PipelineSet& p, yskn_vk::rt::Transfer& x)
      : ctx(c), ps(p), xfer(x) {}

  size_t weight_bytes() const noexcept {
    return weight_arena ? static_cast<size_t>(weight_arena->alloc_bytes()) : 0u;
  }

  size_t scratch_bytes() const noexcept {
    size_t tot = 0u;
    if (scratch_arena) tot += static_cast<size_t>(scratch_arena->alloc_bytes());
    if (d_in_f32_buf) tot += static_cast<size_t>(d_in_f32_buf->alloc_bytes());
    if (d_rgb_u8_buf) tot += static_cast<size_t>(d_rgb_u8_buf->alloc_bytes());
    return tot;
  }

  void free_scratch() {
    d_x = {};
    d_lnb = {};
    d_qkv = {};
    d_q = {};
    d_k = {};
    d_v = {};
    d_mlp = {};
    d_out = {};
    d_cap_patch = {};
    d_cap_pos = {};
    d_cap_blk0 = {};
    d_cap_blk26 = {};
    d_in_f32_buf.reset();
    d_rgb_u8_buf.reset();
    scratch_arena.reset();
    cap_patches = 0;
    last_S = 0;
  }

  void unload() {
    try {
      ctx.wait_idle();
    } catch (...) {
    }
    free_scratch();
    patch_proj = {};
    pos_embed = {};
    blocks = {};
    merger_norm_w = {};
    merger_norm_b = {};
    merger_fc1 = {};
    merger_fc2 = {};
    weight_arena.reset();
    loaded = false;
    mode_str.clear();
  }

  bool ensure_scratch(int S, std::string* err) {
    if (S <= 0) return true;
    if (S <= cap_patches && (!capture || d_cap_patch.valid())) return true;
    const int new_cap = std::max(S, cap_patches);

    const VkDeviceSize align = std::max<VkDeviceSize>(
        yskn_vk::rt::kViewAlign, ctx.caps().min_storage_buffer_offset_alignment);
    const VkDeviceSize max_range = ctx.caps().max_storage_buffer_range;

    const VkDeviceSize s_x   = static_cast<VkDeviceSize>(new_cap) * yskn_q4::kVisHidden * sizeof(float);
    const VkDeviceSize s_lnb = static_cast<VkDeviceSize>(new_cap) * yskn_q4::kVisHidden * sizeof(uint16_t);
    const VkDeviceSize s_qkv = static_cast<VkDeviceSize>(new_cap) * yskn_q4::kVisQkvDim * sizeof(uint16_t);
    const VkDeviceSize s_qkv_h =
        static_cast<VkDeviceSize>(yskn_q4::kVisHeads) * new_cap * yskn_q4::kVisHeadDim * sizeof(uint16_t);
    const VkDeviceSize s_mlp = static_cast<VkDeviceSize>(new_cap) * yskn_q4::kVisInterPad * sizeof(uint16_t);
    const VkDeviceSize s_out =
        static_cast<VkDeviceSize>(std::max(1, new_cap / 4)) * yskn_q4::kVisOutDim * sizeof(uint16_t);
    const VkDeviceSize s_cap = capture ? s_x : 0u;

    for (VkDeviceSize sz : {s_x, s_lnb, s_qkv, s_qkv_h, s_mlp, s_out}) {
      if (sz > max_range) {
        if (err) *err = "Vision scratch slice exceeds Vulkan maxStorageBufferRange";
        return false;
      }
    }

    VkDeviceSize total = 0u;
    total += align_up_view(s_x, align);
    total += align_up_view(s_lnb, align);
    total += align_up_view(s_qkv, align);
    total += 3u * align_up_view(s_qkv_h, align);
    total += align_up_view(s_mlp, align);
    total += align_up_view(s_out, align);
    if (s_cap > 0u) total += 4u * align_up_view(s_cap, align);

    // Wait for any in-flight work before freeing previous scratch arena.
    ctx.wait_idle();
    free_scratch();

    try {
      const VkDeviceSize page_sz = std::min<VkDeviceSize>(total, yskn_vk::rt::kArenaPage256MiB);
      scratch_arena = std::make_unique<yskn_vk::rt::Arena>(
          ctx, std::max<VkDeviceSize>(page_sz, 1ull << 20), "vis_scratch", yskn_vk::rt::MemKind::Device);
      d_x   = scratch_arena->alloc(align_up_16(s_x));
      d_lnb = scratch_arena->alloc(align_up_16(s_lnb));
      d_qkv = scratch_arena->alloc(align_up_16(s_qkv));
      d_q   = scratch_arena->alloc(align_up_16(s_qkv_h));
      d_k   = scratch_arena->alloc(align_up_16(s_qkv_h));
      d_v   = scratch_arena->alloc(align_up_16(s_qkv_h));
      d_mlp = scratch_arena->alloc(align_up_16(s_mlp));
      d_out = scratch_arena->alloc(align_up_16(s_out));
      if (s_cap > 0u) {
        d_cap_patch = scratch_arena->alloc(align_up_16(s_cap));
        d_cap_pos   = scratch_arena->alloc(align_up_16(s_cap));
        d_cap_blk0  = scratch_arena->alloc(align_up_16(s_cap));
        d_cap_blk26 = scratch_arena->alloc(align_up_16(s_cap));
      }
      cap_patches = new_cap;
      return true;
    } catch (const std::exception& ex) {
      free_scratch();
      if (err) *err = std::string("Vulkan vision scratch allocation failed: ") + ex.what();
      return false;
    }
  }

  bool ensure_in_f32_buf(VkDeviceSize bytes, std::string* err) {
    const VkDeviceSize padded = align_up_16(bytes);
    if (padded > ctx.caps().max_storage_buffer_range) {
      if (err) *err = "Vision FP32 patch input exceeds Vulkan maxStorageBufferRange";
      return false;
    }
    if (d_in_f32_buf && d_in_f32_buf->size() >= padded) return true;
    try {
      ctx.wait_idle();
      d_in_f32_buf.reset();
      d_in_f32_buf = std::make_unique<yskn_vk::rt::Buffer>(
          ctx, padded, yskn_vk::rt::kStorageUsage, yskn_vk::rt::MemKind::Device, "vis_in_f32");
      return true;
    } catch (const std::exception& ex) {
      d_in_f32_buf.reset();
      if (err) *err = std::string("Vulkan vision FP32 staging allocation failed: ") + ex.what();
      return false;
    }
  }

  bool ensure_rgb_buf(VkDeviceSize bytes, std::string* err) {
    const VkDeviceSize padded = align_up_16(bytes);
    if (padded > ctx.caps().max_storage_buffer_range) {
      if (err) *err = "Vision RGB input exceeds Vulkan maxStorageBufferRange";
      return false;
    }
    if (d_rgb_u8_buf && d_rgb_u8_buf->size() >= padded) return true;
    try {
      ctx.wait_idle();
      d_rgb_u8_buf.reset();
      d_rgb_u8_buf = std::make_unique<yskn_vk::rt::Buffer>(
          ctx, padded, yskn_vk::rt::kStorageUsage, yskn_vk::rt::MemKind::Device, "vis_rgb_u8");
      return true;
    } catch (const std::exception& ex) {
      d_rgb_u8_buf.reset();
      if (err) *err = std::string("Vulkan vision RGB staging allocation failed: ") + ex.what();
      return false;
    }
  }

  void launch_gemm(yskn_vk::rt::CommandBatch& cb,
                   const VisLinearWeight& lw,
                   const VkBufSlice& a_bf16,
                   int M, int lda,
                   const VkBufSlice& of_opt,
                   const VkBufSlice& oh_opt,
                   int ldo,
                   VisEpilogueMode mode) {
    const int n_eff = (mode == EP_BIAS_GELU_TANH) ? std::max(lw.N, ldo) : lw.N;
    const VisGemmPush pc{
        static_cast<uint32_t>(M),
        static_cast<uint32_t>(lw.N),
        static_cast<uint32_t>(lw.K),
        static_cast<uint32_t>(lda),
        static_cast<uint32_t>(ldo),
        static_cast<uint32_t>(mode),
        lw.bias.valid() ? 1u : 0u,
    };
    const uint32_t gx = ceil_div(static_cast<uint32_t>(n_eff), 64u);
    const uint32_t gy = ceil_div(static_cast<uint32_t>(M), 64u);

    const yskn_vk::rt::View v_bias = lw.bias.valid() ? lw.bias.view() : a_bf16.view();
    const yskn_vk::rt::View v_of   = of_opt.valid() ? of_opt.view() : d_x.view();
    const yskn_vk::rt::View v_oh   = oh_opt.valid() ? oh_opt.view() : d_lnb.view();

    if (lw.dtype == kVisDtBf16) {
      const auto& pipe = ps.embedded("shaders/vision/vis_gemm_bf16", 5, sizeof(VisGemmPush));
      cb.dispatch(pipe, {a_bf16.view(), lw.w.view(), v_bias, v_of, v_oh}, &pc, sizeof(pc), gx, gy, 1u);
    } else if (lw.dtype == kVisDtQ8) {
      const auto& pipe = ps.embedded("shaders/vision/vis_gemm_q8", 6, sizeof(VisGemmPush));
      cb.dispatch(pipe, {a_bf16.view(), lw.w.view(), lw.scale.view(), v_bias, v_of, v_oh},
                  &pc, sizeof(pc), gx, gy, 1u);
    } else if (lw.dtype == kVisDtMxfp8) {
      const auto& pipe = ps.embedded("shaders/vision/vis_gemm_mxfp8", 6, sizeof(VisGemmPush));
      cb.dispatch(pipe, {a_bf16.view(), lw.w.view(), lw.scale.view(), v_bias, v_of, v_oh},
                  &pc, sizeof(pc), gx, gy, 1u);
    } else {
      throw std::runtime_error("Unsupported vision linear weight dtype: " + std::to_string(lw.dtype));
    }
    cb.barrier_compute_to_compute();
  }

  void launch_layernorm(yskn_vk::rt::CommandBatch& cb,
                        const VkBufSlice& x_f32,
                        const VkBufSlice& w_bf16,
                        const VkBufSlice& b_bf16,
                        const VkBufSlice& out_bf16,
                        int S) {
    const auto& pipe = ps.embedded("shaders/vision/vis_layernorm", 4, sizeof(LayerNormPush));
    const LayerNormPush pc{static_cast<uint32_t>(S), eps};
    cb.dispatch(pipe, {x_f32.view(), w_bf16.view(), b_bf16.view(), out_bf16.view()},
                &pc, sizeof(pc), static_cast<uint32_t>(S), 1u, 1u);
    cb.barrier_compute_to_compute();
  }

  bool record_and_run_tower(yskn_vk::rt::CommandBatch& cb,
                            const VkBufSlice& d_patches_bf16,
                            int grid_t, int grid_h, int grid_w,
                            uint16_t* out_embeds_bf16,
                            std::string* err) {
    const int hw = grid_h * grid_w;
    const int S = grid_t * hw;
    const int N_vis = S / 4;
    const VkDeviceSize x_bytes = static_cast<VkDeviceSize>(S) * yskn_q4::kVisHidden * sizeof(float);
    const VkDeviceSize out_bytes = static_cast<VkDeviceSize>(N_vis) * yskn_q4::kVisOutDim * sizeof(uint16_t);
    last_S = S;

    try {
      // 1. Patch Embed: [S, 1536] BF16 -> [S, 1152] FP32
      launch_gemm(cb, patch_proj, d_patches_bf16, S, yskn_q4::kVisPatchDim,
                  d_x, VkBufSlice{}, yskn_q4::kVisHidden, EP_BIAS_F32);
      if (capture && d_cap_patch.valid()) {
        cb.barrier_compute_to_transfer();
        cb.copy(d_x, d_cap_patch, x_bytes);
        cb.barrier_transfer_to_compute();
      }

      // 2. Bilinear 48x48 Pos Embed (align_corners=True)
      {
        const auto& pipe = ps.embedded("shaders/vision/vis_add_pos_embed", 2, sizeof(AddPosPush));
        const AddPosPush pc{static_cast<uint32_t>(S), static_cast<uint32_t>(grid_h), static_cast<uint32_t>(grid_w)};
        cb.dispatch(pipe, {d_x.view(), pos_embed.view()}, &pc, sizeof(pc), static_cast<uint32_t>(S), 1u, 1u);
        cb.barrier_compute_to_compute();
      }
      if (capture && d_cap_pos.valid()) {
        cb.barrier_compute_to_transfer();
        cb.copy(d_x, d_cap_pos, x_bytes);
        cb.barrier_transfer_to_compute();
      }

      // 3. 27 ViT Blocks
      const auto& p_rope = ps.embedded("shaders/vision/vis_qkv_rope", 4, sizeof(VisRopePush));
      const auto& p_attn = ps.embedded("shaders/vision/vis_attn_hd72", 4, sizeof(VisAttnPush));

      VisRopePush rope_pc{};
      rope_pc.S = static_cast<uint32_t>(S);
      rope_pc.grid_h = static_cast<uint32_t>(grid_h);
      rope_pc.grid_w = static_cast<uint32_t>(grid_w);
      rope_pc.pad0 = 0u;
      std::memcpy(rope_pc.inv_freq, rope_inv_freq.data(), sizeof(rope_pc.inv_freq));

      const VisAttnPush attn_pc{static_cast<uint32_t>(S), static_cast<uint32_t>(hw)};
      const uint32_t attn_gx = ceil_div(static_cast<uint32_t>(hw), 32u);

      for (int l = 0; l < yskn_q4::kVisDepth; ++l) {
        const VisBlockWeights& b = blocks[static_cast<size_t>(l)];

        // norm1 -> qkv -> axial 2D RoPE -> multi-frame bidirectional FlashAttn -> proj + resid
        launch_layernorm(cb, d_x, b.norm1_w, b.norm1_b, d_lnb, S);
        launch_gemm(cb, b.qkv, d_lnb, S, yskn_q4::kVisHidden,
                    VkBufSlice{}, d_qkv, yskn_q4::kVisQkvDim, EP_BIAS_BF16);
        cb.dispatch(p_rope, {d_qkv.view(), d_q.view(), d_k.view(), d_v.view()},
                    &rope_pc, sizeof(rope_pc), static_cast<uint32_t>(S), static_cast<uint32_t>(yskn_q4::kVisHeads), 1u);
        cb.barrier_compute_to_compute();
        cb.dispatch(p_attn, {d_q.view(), d_k.view(), d_v.view(), d_lnb.view()},
                    &attn_pc, sizeof(attn_pc), attn_gx, static_cast<uint32_t>(yskn_q4::kVisHeads),
                    static_cast<uint32_t>(grid_t));
        cb.barrier_compute_to_compute();
        launch_gemm(cb, b.proj, d_lnb, S, yskn_q4::kVisHidden,
                    d_x, VkBufSlice{}, yskn_q4::kVisHidden, EP_BIAS_RESID);

        // norm2 -> fc1 (gelu_pytorch_tanh) -> fc2 + resid
        launch_layernorm(cb, d_x, b.norm2_w, b.norm2_b, d_lnb, S);
        launch_gemm(cb, b.fc1, d_lnb, S, yskn_q4::kVisHidden,
                    VkBufSlice{}, d_mlp, inter_stride, EP_BIAS_GELU_TANH);
        launch_gemm(cb, b.fc2, d_mlp, S, inter_stride,
                    d_x, VkBufSlice{}, yskn_q4::kVisHidden, EP_BIAS_RESID);

        if (capture) {
          if (l == 0 && d_cap_blk0.valid()) {
            cb.barrier_compute_to_transfer();
            cb.copy(d_x, d_cap_blk0, x_bytes);
            cb.barrier_transfer_to_compute();
          } else if (l == yskn_q4::kVisDepth - 1 && d_cap_blk26.valid()) {
            cb.barrier_compute_to_transfer();
            cb.copy(d_x, d_cap_blk26, x_bytes);
            cb.barrier_transfer_to_compute();
          }
        }

        // Keep Honeykrisp DRM submissions short on large high-resolution images.
        if (S >= 1024 && ((l + 1) % 9 == 0) && (l + 1 < yskn_q4::kVisDepth)) {
          cb.flush_and_rebegin();
        }
      }

      // 4. 2x2 Patch Merger:
      //    merger.norm (H=1152) -> view [N_vis, 4608] -> linear_fc1 + exact GELU -> linear_fc2 -> d_out [N_vis, 2048]
      launch_layernorm(cb, d_x, merger_norm_w, merger_norm_b, d_lnb, S);
      launch_gemm(cb, merger_fc1, d_lnb, N_vis, yskn_q4::kVisMergedDim,
                  VkBufSlice{}, d_mlp, yskn_q4::kVisMergedDim, EP_BIAS_GELU_ERF);
      launch_gemm(cb, merger_fc2, d_mlp, N_vis, yskn_q4::kVisMergedDim,
                  VkBufSlice{}, d_out, yskn_q4::kVisOutDim, EP_BIAS_BF16);

      cb.barrier_compute_to_transfer();
      cb.submit_and_wait();

      xfer.download(d_out.sub(0, out_bytes), out_embeds_bf16, out_bytes);
      return true;
    } catch (const std::exception& ex) {
      if (cb.recording()) {
        try {
          cb.submit_and_wait();
        } catch (...) {
        }
      }
      if (err) *err = std::string("Vulkan vision forward failed: ") + ex.what();
      return false;
    }
  }
};

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

Q4VkVisionEngine::Q4VkVisionEngine(yskn_vk::rt::Context& ctx,
                                   yskn_vk::rt::PipelineSet& ps,
                                   yskn_vk::rt::Transfer& xfer)
    : impl_(std::make_unique<Impl>(ctx, ps, xfer)) {}

Q4VkVisionEngine::~Q4VkVisionEngine() {
  unload();
}

bool Q4VkVisionEngine::load(const std::string& yskn_path, int initial_max_patches, std::string* err) {
  unload();
  if (yskn_path.empty()) {
    if (err) *err = "Invalid vision path: empty";
    return false;
  }

  yskn_q4::MmapFile mf;
  try {
    mf.open(yskn_path);
  } catch (const std::exception& ex) {
    if (err) *err = ex.what();
    return false;
  }

  if (mf.size < 32u || std::memcmp(mf.base, "YQV4", 4) != 0) {
    if (err) *err = "Invalid YQV4 magic in: " + yskn_path;
    return false;
  }

  uint32_t ver = 0u;
  uint64_t jlen = 0u, data_off = 0u, data_sz = 0u;
  std::memcpy(&ver, mf.base + 4, 4);
  std::memcpy(&jlen, mf.base + 8, 8);
  std::memcpy(&data_off, mf.base + 16, 8);
  std::memcpy(&data_sz, mf.base + 24, 8);

  if (ver != 1u ||
      jlen == 0u ||
      jlen > static_cast<uint64_t>(mf.size) - 32u ||
      data_off < 32u + jlen ||
      data_off > static_cast<uint64_t>(mf.size) ||
      data_sz == 0u ||
      data_sz > static_cast<uint64_t>(mf.size) - data_off) {
    if (err) *err = "Invalid or truncated YQV4 header: " + yskn_path;
    return false;
  }

  nlohmann::json root;
  try {
    root = nlohmann::json::parse(mf.base + 32, mf.base + 32 + jlen);
  } catch (const std::exception& ex) {
    if (err) *err = std::string("Invalid YQV4 JSON header: ") + ex.what();
    return false;
  }

  if (!root.is_object() || !root.contains("model") || !root["model"].is_object() ||
      !root.contains("tensors") || !root["tensors"].is_array()) {
    if (err) *err = "Invalid YQV4 JSON schema (missing model/tensors)";
    return false;
  }

  const auto& meta = root.at("model");
  if (meta.value("kind", "") != "qwen4_moe_vision" ||
      meta.value("depth", 0) != yskn_q4::kVisDepth ||
      meta.value("hidden_size", 0) != yskn_q4::kVisHidden ||
      meta.value("intermediate_size", 0) != yskn_q4::kVisInter ||
      meta.value("num_heads", 0) != yskn_q4::kVisHeads ||
      meta.value("out_hidden_size", 0) != yskn_q4::kVisOutDim ||
      meta.value("patch_size", yskn_q4::kVisPatch) != yskn_q4::kVisPatch ||
      meta.value("spatial_merge_size", yskn_q4::kVisMerge) != yskn_q4::kVisMerge ||
      meta.value("num_position_embeddings", yskn_q4::kVisNumPosEmbed) != yskn_q4::kVisNumPosEmbed) {
    if (err) *err = "Invalid or incompatible Qwen4 vision config in YQV4 header";
    return false;
  }

  const int inter_stride = meta.value("intermediate_padded", yskn_q4::kVisInter);
  if (inter_stride < yskn_q4::kVisInter || inter_stride > yskn_q4::kVisInterPad || (inter_stride & 1) != 0) {
    if (err) *err = "Invalid intermediate_padded in YQV4 header: " + std::to_string(inter_stride);
    return false;
  }

  const float eps = meta.value("eps", 1e-6f);
  const double rope_theta = meta.value("rope_theta", 10000.0);
  if (!std::isfinite(eps) || eps <= 0.0f || !std::isfinite(rope_theta) || rope_theta <= 0.0) {
    if (err) *err = "Invalid eps or rope_theta in YQV4 header";
    return false;
  }

  impl_->mode_str = meta.value("mode", "bf16");
  impl_->inter_stride = inter_stride;
  impl_->eps = eps;
  impl_->rope_inv_freq.fill(0.0f);
  for (int k = 0; k < 18; ++k) {
    impl_->rope_inv_freq[static_cast<size_t>(k)] =
        static_cast<float>(1.0 / std::pow(rope_theta, (2.0 * static_cast<double>(k)) / 36.0));
  }

  struct TDesc {
    int dtype = 0;
    std::vector<int> shape;
    uint64_t offset = 0;
    uint64_t scale_offset = 0;
    bool has_scale = false;
  };
  std::unordered_map<std::string, TDesc> tmap;
  try {
    for (const auto& t : root.at("tensors")) {
      if (!t.is_object()) throw std::runtime_error("Invalid tensor entry in YQV4 JSON");
      TDesc d;
      d.dtype = t.at("dtype").get<int>();
      d.shape = t.at("shape").get<std::vector<int>>();
      d.offset = t.at("offset").get<uint64_t>();
      if (t.contains("scale_offset")) {
        d.scale_offset = t.at("scale_offset").get<uint64_t>();
        d.has_scale = true;
      }
      tmap.emplace(t.at("name").get<std::string>(), std::move(d));
    }
  } catch (const std::exception& ex) {
    if (err) *err = std::string("Invalid YQV4 tensor table: ") + ex.what();
    unload();
    return false;
  }

  const uint64_t data_end = data_off + data_sz;
  const VkDeviceSize align = std::max<VkDeviceSize>(
      yskn_vk::rt::kViewAlign, impl_->ctx.caps().min_storage_buffer_offset_alignment);

  struct UploadSpec {
    uint64_t file_off = 0;
    size_t bytes = 0;
    VkBufSlice* dst = nullptr;
  };
  std::vector<UploadSpec> uploads;
  uploads.reserve(450u);

  auto check_range = [&](uint64_t off, size_t bytes, const std::string& label) {
    if (bytes == 0u || off < data_off || off > data_end || static_cast<uint64_t>(bytes) > data_end - off) {
      throw std::runtime_error("Invalid or out-of-bounds YQV4 tensor slice: " + label);
    }
  };

  auto schedule_bf16 = [&](const std::string& name, const std::vector<int>& expected_shape, VkBufSlice* dst) {
    auto it = tmap.find(name);
    if (it == tmap.end()) throw std::runtime_error("Missing YQV4 tensor: " + name);
    const TDesc& d = it->second;
    if (d.dtype != kVisDtBf16) throw std::runtime_error("Invalid non-BF16 dtype for tensor: " + name);
    if (d.shape != expected_shape) throw std::runtime_error("Invalid shape for tensor: " + name);
    size_t elems = 1u;
    for (int dim : expected_shape) elems *= static_cast<size_t>(dim);
    const size_t bytes = elems * sizeof(uint16_t);
    check_range(d.offset, bytes, name);
    uploads.push_back(UploadSpec{d.offset, bytes, dst});
  };

  auto schedule_linear = [&](const std::string& prefix, int expect_N, int expect_K, VisLinearWeight* out_lw) {
    const std::string wname = prefix + ".weight";
    auto itw = tmap.find(wname);
    if (itw == tmap.end()) throw std::runtime_error("Missing YQV4 weight: " + wname);
    const TDesc& d = itw->second;
    if (d.shape.size() != 2u || d.shape[0] != expect_N || d.shape[1] != expect_K) {
      throw std::runtime_error("Invalid shape for linear weight: " + wname);
    }
    out_lw->dtype = d.dtype;
    out_lw->N = expect_N;
    out_lw->K = expect_K;

    if (d.dtype == kVisDtBf16) {
      if ((expect_K & 1) != 0) throw std::runtime_error("Invalid odd K for BF16 linear weight: " + wname);
      const size_t wbytes = static_cast<size_t>(expect_N) * static_cast<size_t>(expect_K) * sizeof(uint16_t);
      check_range(d.offset, wbytes, wname);
      uploads.push_back(UploadSpec{d.offset, wbytes, &out_lw->w});
    } else if (d.dtype == kVisDtQ8) {
      if ((expect_K % 32) != 0) throw std::runtime_error("Invalid K % 32 != 0 for Q8_32 weight: " + wname);
      if (!d.has_scale) throw std::runtime_error("Missing scale_offset for Q8_32 weight: " + wname);
      const size_t wbytes = static_cast<size_t>(expect_N) * static_cast<size_t>(expect_K);
      const size_t sbytes = static_cast<size_t>(expect_N) * static_cast<size_t>(expect_K / 32) * sizeof(uint16_t);
      check_range(d.offset, wbytes, wname);
      check_range(d.scale_offset, sbytes, wname + ".scale");
      uploads.push_back(UploadSpec{d.offset, wbytes, &out_lw->w});
      uploads.push_back(UploadSpec{d.scale_offset, sbytes, &out_lw->scale});
    } else if (d.dtype == kVisDtMxfp8) {
      if ((expect_K % 32) != 0) throw std::runtime_error("Invalid K % 32 != 0 for MXFP8 weight: " + wname);
      if (!d.has_scale) throw std::runtime_error("Missing scale_offset for MXFP8 weight: " + wname);
      const size_t wbytes = static_cast<size_t>(expect_N) * static_cast<size_t>(expect_K);
      const size_t sbytes = static_cast<size_t>(expect_N) * static_cast<size_t>(expect_K / 32);
      check_range(d.offset, wbytes, wname);
      check_range(d.scale_offset, sbytes, wname + ".scale");
      uploads.push_back(UploadSpec{d.offset, wbytes, &out_lw->w});
      uploads.push_back(UploadSpec{d.scale_offset, sbytes, &out_lw->scale});
    } else {
      throw std::runtime_error("Unsupported YQV4 weight dtype " + std::to_string(d.dtype) + " for " + wname);
    }

    schedule_bf16(prefix + ".bias", {expect_N}, &out_lw->bias);
  };

  try {
    schedule_linear("patch_embed.proj", yskn_q4::kVisHidden, yskn_q4::kVisPatchDim, &impl_->patch_proj);
    schedule_bf16("pos_embed.weight", {yskn_q4::kVisNumPosEmbed, yskn_q4::kVisHidden}, &impl_->pos_embed);
    for (int l = 0; l < yskn_q4::kVisDepth; ++l) {
      const std::string pf = "blocks." + std::to_string(l);
      VisBlockWeights& b = impl_->blocks[static_cast<size_t>(l)];
      schedule_bf16(pf + ".norm1.weight", {yskn_q4::kVisHidden}, &b.norm1_w);
      schedule_bf16(pf + ".norm1.bias",   {yskn_q4::kVisHidden}, &b.norm1_b);
      schedule_bf16(pf + ".norm2.weight", {yskn_q4::kVisHidden}, &b.norm2_w);
      schedule_bf16(pf + ".norm2.bias",   {yskn_q4::kVisHidden}, &b.norm2_b);
      schedule_linear(pf + ".attn.qkv",      yskn_q4::kVisQkvDim, yskn_q4::kVisHidden, &b.qkv);
      schedule_linear(pf + ".attn.proj",     yskn_q4::kVisHidden, yskn_q4::kVisHidden, &b.proj);
      schedule_linear(pf + ".mlp.linear_fc1", yskn_q4::kVisInter,  yskn_q4::kVisHidden, &b.fc1);
      schedule_linear(pf + ".mlp.linear_fc2", yskn_q4::kVisHidden, inter_stride,        &b.fc2);
    }
    schedule_bf16("merger.norm.weight", {yskn_q4::kVisHidden}, &impl_->merger_norm_w);
    schedule_bf16("merger.norm.bias",   {yskn_q4::kVisHidden}, &impl_->merger_norm_b);
    schedule_linear("merger.linear_fc1", yskn_q4::kVisMergedDim, yskn_q4::kVisMergedDim, &impl_->merger_fc1);
    schedule_linear("merger.linear_fc2", yskn_q4::kVisOutDim,    yskn_q4::kVisMergedDim, &impl_->merger_fc2);

    // Compute exact aligned weight footprint and upload sequentially into a dedicated Device Arena.
    VkDeviceSize total_aligned = 0u;
    for (const auto& u : uploads) {
      total_aligned += align_up_view(static_cast<VkDeviceSize>(u.bytes), align);
    }
    const VkDeviceSize max_page = std::min<VkDeviceSize>(
        yskn_vk::rt::kArenaPage512MiB, impl_->ctx.caps().max_storage_buffer_range);
    const VkDeviceSize page_bytes = (total_aligned <= max_page)
                                        ? std::max<VkDeviceSize>(total_aligned, 1ull << 20)
                                        : std::min<VkDeviceSize>(yskn_vk::rt::kArenaPage256MiB, max_page);
    impl_->weight_arena = std::make_unique<yskn_vk::rt::Arena>(
        impl_->ctx, page_bytes, "vis_weights", yskn_vk::rt::MemKind::Device);

    std::sort(uploads.begin(), uploads.end(), [](const UploadSpec& a, const UploadSpec& b) {
      return a.file_off < b.file_off;
    });
    for (const auto& u : uploads) {
      const VkDeviceSize alloc_sz = align_up_16(static_cast<VkDeviceSize>(u.bytes));
      VkBufSlice sl = impl_->weight_arena->alloc(alloc_sz, align);
      if (alloc_sz > u.bytes) {
        // Zero trailing padding bytes (<= 15 B) for deterministic reads on edge words.
        impl_->xfer.fill(sl.sub(alloc_sz - 16u, 16u), 0u);
      }
      impl_->xfer.upload(sl.sub(0, u.bytes), mf.base + u.file_off, u.bytes);
      *u.dst = sl;
    }
  } catch (const std::exception& ex) {
    if (err) *err = ex.what();
    unload();
    return false;
  }

  if (initial_max_patches > 0 && !impl_->ensure_scratch(initial_max_patches, err)) {
    unload();
    return false;
  }

  impl_->loaded = true;
  return true;
}

void Q4VkVisionEngine::unload() { impl_->unload(); }
bool Q4VkVisionEngine::is_loaded() const noexcept { return impl_->loaded; }
std::string Q4VkVisionEngine::mode() const { return impl_->mode_str; }
size_t Q4VkVisionEngine::weight_bytes() const noexcept { return impl_->weight_bytes(); }
size_t Q4VkVisionEngine::scratch_bytes() const noexcept { return impl_->scratch_bytes(); }
void Q4VkVisionEngine::set_capture(bool on) { impl_->capture = on; }

bool Q4VkVisionEngine::encode_image(yskn_vk::rt::CommandBatch& cb,
                                    const float* rgb_patches_f32,
                                    int grid_t, int grid_h, int grid_w,
                                    uint16_t* out_embeds_bf16,
                                    int max_out_toks,
                                    int* out_n_toks,
                                    std::string* err) {
  if (!impl_->loaded) {
    if (err) *err = "Qwen4 Vulkan Vision Tower not loaded; call load_vision() first";
    return false;
  }
  if (!rgb_patches_f32 || !out_embeds_bf16) {
    if (err) *err = "Invalid null input/output pointer for encode_image";
    return false;
  }
  int S = 0, n_toks = 0;
  if (!validate_grid(grid_t, grid_h, grid_w, max_out_toks, S, n_toks, err)) return false;
  if (!impl_->ensure_scratch(S, err)) return false;

  const VkDeviceSize f32_bytes = static_cast<VkDeviceSize>(S) * yskn_q4::kVisPatchDim * sizeof(float);
  if (!impl_->ensure_in_f32_buf(f32_bytes, err)) return false;

  try {
    impl_->xfer.upload(impl_->d_in_f32_buf->full_slice().sub(0, f32_bytes), rgb_patches_f32, f32_bytes);

    cb.begin();
    cb.barrier_transfer_to_compute();
    const uint32_t n_pairs = static_cast<uint32_t>((static_cast<uint64_t>(S) * yskn_q4::kVisPatchDim) / 2ull);
    const auto& p_cvt = impl_->ps.embedded("shaders/vision/vis_f32_to_bf16", 2, sizeof(F32ToBf16Push));
    const F32ToBf16Push cvt_pc{n_pairs};
    const uint32_t gx = std::min<uint32_t>(ceil_div(n_pairs, 256u), 65535u);
    cb.dispatch(p_cvt, {impl_->d_in_f32_buf->full_view(), impl_->d_mlp.view()}, &cvt_pc, sizeof(cvt_pc), gx, 1u, 1u);
    cb.barrier_compute_to_compute();
  } catch (const std::exception& ex) {
    if (cb.recording()) {
      try { cb.submit_and_wait(); } catch (...) {}
    }
    if (err) *err = std::string("Vulkan vision patch upload/convert failed: ") + ex.what();
    return false;
  }

  if (!impl_->record_and_run_tower(cb, impl_->d_mlp, grid_t, grid_h, grid_w, out_embeds_bf16, err)) {
    return false;
  }
  if (out_n_toks) *out_n_toks = n_toks;
  return true;
}

bool Q4VkVisionEngine::encode_image_bf16(yskn_vk::rt::CommandBatch& cb,
                                         const uint16_t* rgb_patches_bf16,
                                         int grid_t, int grid_h, int grid_w,
                                         uint16_t* out_embeds_bf16,
                                         int max_out_toks,
                                         int* out_n_toks,
                                         std::string* err) {
  if (!impl_->loaded) {
    if (err) *err = "Qwen4 Vulkan Vision Tower not loaded; call load_vision() first";
    return false;
  }
  if (!rgb_patches_bf16 || !out_embeds_bf16) {
    if (err) *err = "Invalid null input/output pointer for encode_image_bf16";
    return false;
  }
  int S = 0, n_toks = 0;
  if (!validate_grid(grid_t, grid_h, grid_w, max_out_toks, S, n_toks, err)) return false;
  if (!impl_->ensure_scratch(S, err)) return false;

  const VkDeviceSize bf16_bytes = static_cast<VkDeviceSize>(S) * yskn_q4::kVisPatchDim * sizeof(uint16_t);
  try {
    impl_->xfer.upload(impl_->d_mlp.sub(0, bf16_bytes), rgb_patches_bf16, bf16_bytes);
    cb.begin();
    cb.barrier_transfer_to_compute();
  } catch (const std::exception& ex) {
    if (cb.recording()) {
      try { cb.submit_and_wait(); } catch (...) {}
    }
    if (err) *err = std::string("Vulkan vision BF16 patch upload failed: ") + ex.what();
    return false;
  }

  if (!impl_->record_and_run_tower(cb, impl_->d_mlp, grid_t, grid_h, grid_w, out_embeds_bf16, err)) {
    return false;
  }
  if (out_n_toks) *out_n_toks = n_toks;
  return true;
}

bool Q4VkVisionEngine::encode_rgb_u8(yskn_vk::rt::CommandBatch& cb,
                                     const uint8_t* rgb_frames_u8,
                                     int n_frames, int height_px, int width_px,
                                     uint16_t* out_embeds_bf16,
                                     int max_out_toks,
                                     int* out_n_toks,
                                     std::string* err) {
  if (!impl_->loaded) {
    if (err) *err = "Qwen4 Vulkan Vision Tower not loaded; call load_vision() first";
    return false;
  }
  if (!rgb_frames_u8 || !out_embeds_bf16) {
    if (err) *err = "Invalid null input/output pointer for encode_rgb_u8";
    return false;
  }
  if (n_frames <= 0 || height_px <= 0 || width_px <= 0 ||
      (height_px % 32) != 0 || (width_px % 32) != 0) {
    if (err) *err = "encode_rgb_u8 requires positive n_frames and height/width multiples of 32";
    return false;
  }
  if (n_frames > std::numeric_limits<int>::max() - 1) {
    if (err) *err = "encode_rgb_u8 n_frames overflow";
    return false;
  }
  const int grid_t = (n_frames + 1) / 2;
  const int grid_h = height_px / yskn_q4::kVisPatch;
  const int grid_w = width_px / yskn_q4::kVisPatch;

  int S = 0, n_toks = 0;
  if (!validate_grid(grid_t, grid_h, grid_w, max_out_toks, S, n_toks, err)) return false;

  const uint64_t hw_px = static_cast<uint64_t>(height_px) * static_cast<uint64_t>(width_px);
  if (hw_px == 0u || hw_px > std::numeric_limits<size_t>::max() / (static_cast<uint64_t>(n_frames) * 3ull)) {
    if (err) *err = "encode_rgb_u8 frame byte count overflow";
    return false;
  }
  const VkDeviceSize rgb_bytes = static_cast<VkDeviceSize>(hw_px * static_cast<uint64_t>(n_frames) * 3ull);

  if (!impl_->ensure_scratch(S, err)) return false;
  if (!impl_->ensure_rgb_buf(rgb_bytes, err)) return false;

  try {
    impl_->xfer.upload(impl_->d_rgb_u8_buf->full_slice().sub(0, rgb_bytes), rgb_frames_u8, rgb_bytes);

    cb.begin();
    cb.barrier_transfer_to_compute();
    const auto& p_pat = impl_->ps.embedded("shaders/vision/vis_patchify_u8", 2, sizeof(PatchifyPush));
    const PatchifyPush pat_pc{
        static_cast<uint32_t>(n_frames),
        static_cast<uint32_t>(height_px),
        static_cast<uint32_t>(width_px),
        static_cast<uint32_t>(grid_h),
        static_cast<uint32_t>(grid_w),
    };
    cb.dispatch(p_pat, {impl_->d_rgb_u8_buf->full_view(), impl_->d_mlp.view()},
                &pat_pc, sizeof(pat_pc), static_cast<uint32_t>(S), 1u, 1u);
    cb.barrier_compute_to_compute();
  } catch (const std::exception& ex) {
    if (cb.recording()) {
      try { cb.submit_and_wait(); } catch (...) {}
    }
    if (err) *err = std::string("Vulkan vision RGB upload/patchify failed: ") + ex.what();
    return false;
  }

  if (!impl_->record_and_run_tower(cb, impl_->d_mlp, grid_t, grid_h, grid_w, out_embeds_bf16, err)) {
    return false;
  }
  if (out_n_toks) *out_n_toks = n_toks;
  return true;
}

bool Q4VkVisionEngine::copy_stage_f32(const std::string& stage_name,
                                      std::vector<float>& out,
                                      std::string* err) const {
  if (!impl_->loaded || impl_->last_S <= 0) {
    if (err) *err = "No vision encode result available";
    return false;
  }
  VkBufSlice src{};
  if (stage_name == "patch_embed") src = impl_->d_cap_patch;
  else if (stage_name == "after_pos") src = impl_->d_cap_pos;
  else if (stage_name == "block_0") src = impl_->d_cap_blk0;
  else if (stage_name == "block_26") src = impl_->d_cap_blk26;
  if (!src.valid()) {
    if (err) *err = "Stage not captured: " + stage_name;
    return false;
  }
  const size_t count = static_cast<size_t>(impl_->last_S) * yskn_q4::kVisHidden;
  out.resize(count);
  try {
    impl_->xfer.download(src.sub(0, count * sizeof(float)), out.data(), count * sizeof(float));
    return true;
  } catch (const std::exception& ex) {
    if (err) *err = std::string("Stage download failed: ") + ex.what();
    return false;
  }
}

}  // namespace yskn_q4_vk
