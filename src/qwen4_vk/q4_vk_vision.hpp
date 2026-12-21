// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Native Vulkan Qwen4-35B-A3B Vision Tower Engine (`Q4VkVisionEngine`).
// Mirrors `src/qwen4/q4_vision.{hpp,cu}` layer-for-layer with zero CUDA/HIP dependencies:
//   - PatchEmbed: Conv3d(3 -> 1152, k=[2, 16, 16], s=[2, 16, 16], bias)
//   - PosEmbed:   [2304, 1152] (48x48), bilinear align_corners=True
//   - Axial 2D RoPE: head_dim=72 (36 H + 36 W, theta=10000.0, rotate_half, Q40 trig)
//   - 27 ViT Blocks: LayerNorm(1152, 1e-6) + Multi-Frame Bidirectional FlashAttn(16 heads, d=72)
//                    + LayerNorm(1152, 1e-6) + MLP(1152 -> 4304 -> 1152, gelu_pytorch_tanh, bias)
//   - 2x2 Patch Merger: LayerNorm(1152, 1e-6) -> view(-1, 4608)
//                       -> Linear(4608 -> 4608, bias) + exact GELU -> Linear(4608 -> 2048, bias)
//   - Supports YQV4 `.yskn` sidecars in BF16 (DT_BF16), Q8_32 (DT_Q8_32), and OCP MXFP8 (DT_MXFP8)
//     with on-demand `load()` / `unload()` and zero text-only VRAM overhead.
#pragma once

#include "../qwen4/q4_vision.hpp"
#include "q4_vk_types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace yskn_q4_vk {

class Q4VkVisionEngine {
 public:
  Q4VkVisionEngine(yskn_vk::rt::Context& ctx,
                   yskn_vk::rt::PipelineSet& ps,
                   yskn_vk::rt::Transfer& xfer);
  ~Q4VkVisionEngine();

  Q4VkVisionEngine(const Q4VkVisionEngine&) = delete;
  Q4VkVisionEngine& operator=(const Q4VkVisionEngine&) = delete;

  // Load weights from a YQV4 `.yskn` sidecar (BF16 / Q8_32 / MXFP8 auto-detected)
  // and reserve scratch for up to `initial_max_patches` (grows automatically for larger images).
  bool load(const std::string& yskn_path,
            int initial_max_patches = 1280,
            std::string* err = nullptr);

  // Immediately release all Vision Tower GPU weights and scratch allocations.
  void unload();

  bool is_loaded() const noexcept;
  std::string mode() const;
  size_t weight_bytes() const noexcept;
  size_t scratch_bytes() const noexcept;
  size_t vram_bytes() const noexcept { return weight_bytes() + scratch_bytes(); }

  // Enable/disable intermediate stage capture ("patch_embed", "after_pos", "block_0", "block_26").
  void set_capture(bool on);

  // Encode pre-patchified FP32 patches [S, 1536] -> host BF16 [S / 4, 2048].
  bool encode_image(yskn_vk::rt::CommandBatch& cb,
                    const float* rgb_patches_f32,
                    int grid_t, int grid_h, int grid_w,
                    uint16_t* out_embeds_bf16,
                    int max_out_toks,
                    int* out_n_toks = nullptr,
                    std::string* err = nullptr);

  // Encode pre-patchified BF16 patches [S, 1536] -> host BF16 [S / 4, 2048].
  bool encode_image_bf16(yskn_vk::rt::CommandBatch& cb,
                         const uint16_t* rgb_patches_bf16,
                         int grid_t, int grid_h, int grid_w,
                         uint16_t* out_embeds_bf16,
                         int max_out_toks,
                         int* out_n_toks = nullptr,
                         std::string* err = nullptr);

  // Encode raw uint8 RGB frame(s) [n_frames, height_px, width_px, 3] (H,W multiples of 32)
  // -> host BF16 [n_toks, 2048].
  bool encode_rgb_u8(yskn_vk::rt::CommandBatch& cb,
                     const uint8_t* rgb_frames_u8,
                     int n_frames, int height_px, int width_px,
                     uint16_t* out_embeds_bf16,
                     int max_out_toks,
                     int* out_n_toks = nullptr,
                     std::string* err = nullptr);

  // Copy a captured intermediate stage ("patch_embed", "after_pos", "block_0", "block_26") to host FP32.
  bool copy_stage_f32(const std::string& stage_name,
                      std::vector<float>& out,
                      std::string* err = nullptr) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace yskn_q4_vk
