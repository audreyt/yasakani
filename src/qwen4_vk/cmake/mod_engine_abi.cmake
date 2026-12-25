# Module 4 (`vk-engine-abi-py`) CMake hook — EXCLUSIVE write scope of Module 4 author.
#
# Owned files:
#   - src/qwen4_vk/cmake/mod_engine_abi.cmake (this file)
#   - src/qwen4_vk/engine_qwen4_vk.{hpp,cpp}
#   - src/qwen4_vk/qwen4_vk_{capi,state}.cpp
#   - src/qwen4_vk/tests/test_engine_abi.cpp
#   - tests/test_vulkan_parity.py
#   - python/yasakani/{qwen4_native.py,qwen4_gpu_plan.py,cli.py,gpu.py}
#   - deploy/qw4-pro-yskn.service

option(Q4_VK_LINK_ENGINE "Force registering Module 4 sources into Q4_VK_ENGINE_SRCS to link libyskn_qwen4.so" OFF)

# Detect whether Modules 1, 2, and 3 have all populated Q4_VK_ENGINE_SRCS so we never break
# parallel build_mod{1,2,3}/ with `-Wl,--no-undefined` while sibling modules are in flight.
set(_q4_vk_has_mod1 FALSE)
set(_q4_vk_has_mod2 FALSE)
set(_q4_vk_has_mod3 FALSE)
foreach(_src IN LISTS Q4_VK_ENGINE_SRCS)
  if(_src MATCHES "q4_vk_weights\\.cpp$")
    set(_q4_vk_has_mod1 TRUE)
  elseif(_src MATCHES "q4_vk_gdn\\.cpp$")
    set(_q4_vk_has_mod2 TRUE)
  elseif(_src MATCHES "q4_vk_dflash2\\.cpp$")
    set(_q4_vk_has_mod3 TRUE)
  endif()
endforeach()

set(_q4_vk_mod4_srcs
  "${Q4_VK_ROOT}/engine_qwen4_vk.cpp"
  "${Q4_VK_ROOT}/qwen4_vk_state.cpp"
  "${Q4_VK_ROOT}/qwen4_vk_capi.cpp"
)

if(Q4_VK_LINK_ENGINE OR (_q4_vk_has_mod1 AND _q4_vk_has_mod2 AND _q4_vk_has_mod3))
  list(APPEND Q4_VK_ENGINE_SRCS ${_q4_vk_mod4_srcs})
  message(STATUS "Module 4: all sibling modules present (or Q4_VK_LINK_ENGINE=ON); registered Module 4 in Q4_VK_ENGINE_SRCS for libyskn_qwen4.so")
else()
  # Compile Module 4 cleanly as an OBJECT library with strict -Wall -Wextra -Wpedantic -Werror
  # during standalone parallel development.
  add_library(q4_vk_mod4_objs OBJECT ${_q4_vk_mod4_srcs})
  target_compile_definitions(q4_vk_mod4_objs PRIVATE YSKN_Q4_BUILD)
  target_compile_options(q4_vk_mod4_objs PRIVATE ${YSKN_WARN_FLAGS} ${YSKN_NUMERIC_FLAGS})
  target_link_libraries(q4_vk_mod4_objs PRIVATE yskn_q4_vk_runtime)
  message(STATUS "Module 4: standalone mode (mod1=${_q4_vk_has_mod1}, mod2=${_q4_vk_has_mod2}, mod3=${_q4_vk_has_mod3}); building q4_vk_mod4_objs + test_engine_abi")
endif()

# Standalone mock-linked unit test verifying all 36 C99 ABI symbols, engine orchestration,
# state snapshots, kv_prefix_hash guard, HybridSpecController, suppress, sampling, cancel, build_info.
if(EXISTS "${Q4_VK_ROOT}/tests/test_engine_abi.cpp")
  q4_vk_add_unit_test(test_engine_abi
    SOURCES
      "${Q4_VK_ROOT}/tests/test_engine_abi.cpp"
      ${_q4_vk_mod4_srcs}
      ${Q4_VK_VISION_SRCS}
    SHADERS
      "${Q4_VK_ROOT}/shaders/smoke_common.comp"
      ${Q4_VK_VISION_SHADERS}
    LABELS engine_abi)
  target_compile_definitions(test_engine_abi PRIVATE YSKN_Q4_BUILD)
  set_tests_properties(test_engine_abi PROPERTIES TIMEOUT 120)
endif()
