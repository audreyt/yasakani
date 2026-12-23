# Native Vulkan Vision Tower (`Q4VkVisionEngine`) CMake hook.
# Registers `q4_vk_vision.cpp`, `shaders/vision/*.comp`, and standalone `test_vision`.

set(Q4_VK_VISION_SRCS
  "${Q4_VK_ROOT}/q4_vk_vision.cpp"
)

set(Q4_VK_VISION_SHADERS
  "${Q4_VK_ROOT}/shaders/vision/vis_patchify_u8.comp"
  "${Q4_VK_ROOT}/shaders/vision/vis_f32_to_bf16.comp"
  "${Q4_VK_ROOT}/shaders/vision/vis_add_pos_embed.comp"
  "${Q4_VK_ROOT}/shaders/vision/vis_layernorm.comp"
  "${Q4_VK_ROOT}/shaders/vision/vis_gemm_bf16.comp"
  "${Q4_VK_ROOT}/shaders/vision/vis_gemm_q8.comp"
  "${Q4_VK_ROOT}/shaders/vision/vis_gemm_mxfp8.comp"
  "${Q4_VK_ROOT}/shaders/vision/vis_qkv_rope.comp"
  "${Q4_VK_ROOT}/shaders/vision/vis_attn_hd72.comp"
)

list(APPEND Q4_VK_ENGINE_SRCS ${Q4_VK_VISION_SRCS})
list(APPEND Q4_VK_ENGINE_SHADERS ${Q4_VK_VISION_SHADERS})

if(EXISTS "${Q4_VK_ROOT}/tests/test_vision.cpp")
  q4_vk_add_unit_test(test_vision
    SOURCES
      "${Q4_VK_ROOT}/tests/test_vision.cpp"
      ${Q4_VK_VISION_SRCS}
    SHADERS
      ${Q4_VK_VISION_SHADERS}
    LABELS vision
  )
  set_tests_properties(test_vision PROPERTIES TIMEOUT 240)
endif()
