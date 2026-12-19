cmake_minimum_required(VERSION 3.20)
project(yskn_qwen4_vk LANGUAGES CXX)

# Standalone, CUDA-free build of native Vulkan Qwen4 YASAKANI (`libyskn_qwen4.so`).
#
# Quick start:
#   cmake -S src/qwen4_vk -B build_qwen4_vk -DCMAKE_BUILD_TYPE=Release
#   cmake --build build_qwen4_vk -j
#   ctest --test-dir build_qwen4_vk --output-on-failure
#
# Modular layout (zero file collisions across 4 parallel module authors):
#   - Frozen foundation (owned by Step 0):
#       src/qwen4_vk/CMakeLists.txt
#       src/qwen4_vk/q4_vk_types.hpp
#       src/qwen4_vk/runtime/*
#       src/qwen4_vk/shaders/{vk_common.glsl,trig.glsl,smoke_common.comp}
#   - Parallel modules (each author edits ONLY its own cmake/mod_*.cmake + its own sources/shaders/tests):
#       cmake/mod_linear_moe.cmake        -> Module 1 (`vk-linear-moe`)
#       cmake/mod_attn_gdn_hc.cmake       -> Module 2 (`vk-attn-gdn-hc`)
#       cmake/mod_dflash_loop_steer.cmake -> Module 3 (`vk-dflash-loop-steer`)
#       cmake/mod_engine_abi.cmake        -> Module 4 (`vk-engine-abi-py`)
#
# Shader naming convention for `PipelineSet::embedded(name, n_bindings, push_bytes)`:
#   Path relative to `src/qwen4_vk/` with `.comp` stripped, e.g.:
#     shaders/smoke_common.comp       -> "shaders/smoke_common"
#     shaders/linear/q8_gemv.comp     -> "shaders/linear/q8_gemv"
#     shaders/gdn/gdn_wy_chunk32.comp -> "shaders/gdn/gdn_wy_chunk32"

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

option(YSKN_VK_WERROR "Treat C++ compiler and glslc warnings as errors" ON)
option(Q4_VK_BUILD_SHARED "Build libyskn_qwen4.so when qwen4_vk_capi.cpp is registered" ON)
set(YSKN_VK_GLSLC_OPT "-O" CACHE STRING "Optimization flag passed to glslc (-O, -Os, or -O0)")

find_package(Vulkan REQUIRED)
find_package(Threads REQUIRED)
find_program(YSKN_GLSLC NAMES glslc HINTS "${Vulkan_GLSLC_EXECUTABLE}")
if(NOT YSKN_GLSLC)
  message(FATAL_ERROR "glslc not found (install shaderc)")
endif()
find_program(YSKN_SPIRV_VAL NAMES spirv-val)
if(NOT YSKN_SPIRV_VAL)
  message(FATAL_ERROR "spirv-val not found (install spirv-tools)")
endif()
find_program(YSKN_PYTHON NAMES python3 python REQUIRED)

set(YSKN_WARN_FLAGS "")
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  list(APPEND YSKN_WARN_FLAGS -Wall -Wextra -Wpedantic)
  if(YSKN_VK_WERROR)
    list(APPEND YSKN_WARN_FLAGS -Werror)
  endif()
endif()
set(YSKN_NUMERIC_FLAGS "")
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  list(APPEND YSKN_NUMERIC_FLAGS -ffp-contract=off -fno-fast-math -fvisibility=hidden)
endif()

set(YSKN_WERROR_GLSLC "")
if(YSKN_VK_WERROR)
  set(YSKN_WERROR_GLSLC -Werror)
endif()

set(Q4_VK_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")
set(Q4_VK_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")

# ---- Shader Compilation, Validation (`spirv-val` + `<= 32768 B` SMEM), and Embedding ----------------------------

function(q4_vk_shader_rel src out_var)
  string(FIND "${src}" "${CMAKE_BINARY_DIR}/generated/" gen_pos)
  if(gen_pos EQUAL 0)
    file(RELATIVE_PATH r "${CMAKE_BINARY_DIR}/generated" "${src}")
  else()
    file(RELATIVE_PATH r "${Q4_VK_ROOT}" "${src}")
  endif()
  set(${out_var} "${r}" PARENT_SCOPE)
endfunction()

function(q4_vk_compile_shader src out_var)
  q4_vk_shader_rel("${src}" rel)
  set(spv "${CMAKE_BINARY_DIR}/spv/${rel}.spv")
  get_filename_component(spv_dir "${spv}" DIRECTORY)
  set(score_dep "")
  if(rel MATCHES "^shaders/qsa/qsa_(attn_split_.*|pointer)\\.comp$")
    set(score_dep "${Q4_VK_ROOT}/shaders/qsa/qsa_score.glsl")
  endif()
  add_custom_command(
    OUTPUT "${spv}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${spv_dir}"
    COMMAND ${YSKN_GLSLC} --target-env=vulkan1.3 -I "${Q4_VK_ROOT}/shaders"
            ${YSKN_VK_GLSLC_OPT} ${YSKN_WERROR_GLSLC} "${src}" -o "${spv}"
    COMMAND ${YSKN_PYTHON} "${Q4_VK_ROOT}/runtime/check_spirv.py"
            --max-smem 32768 --max-push 128 "${spv}"
    DEPENDS "${src}" ${score_dep}
            "${Q4_VK_ROOT}/runtime/check_spirv.py"
            "${Q4_VK_ROOT}/shaders/vk_common.glsl"
            "${Q4_VK_ROOT}/shaders/trig.glsl"
    COMMENT "glslc+check ${rel}"
    VERBATIM)
  set(${out_var} "${spv}" PARENT_SCOPE)
endfunction()

# Compiles and embeds `.comp` sources into `${CMAKE_BINARY_DIR}/generated/${tag}.cpp`
# defining `yskn_vk::rt::embedded_shader_table()`.
function(q4_vk_embed_shaders out_cpp tag)
  set(lines "")
  set(spvs "")
  foreach(src IN LISTS ARGN)
    q4_vk_compile_shader("${src}" spv)
    q4_vk_shader_rel("${src}" rel)
    string(REGEX REPLACE "\\.comp$" "" name "${rel}")
    string(APPEND lines "${name}|${spv}\n")
    list(APPEND spvs "${spv}")
  endforeach()
  set(list_file "${CMAKE_BINARY_DIR}/generated/${tag}.list")
  set(old "")
  if(EXISTS "${list_file}")
    file(READ "${list_file}" old)
  endif()
  if(NOT old STREQUAL lines)
    file(WRITE "${list_file}" "${lines}")
  endif()
  set(cpp "${CMAKE_BINARY_DIR}/generated/${tag}.cpp")
  add_custom_command(
    OUTPUT "${cpp}"
    COMMAND ${CMAKE_COMMAND} -DLIST_FILE=${list_file} -DOUT=${cpp} -P "${Q4_VK_ROOT}/runtime/embed_spv.cmake"
    DEPENDS ${spvs} "${list_file}" "${Q4_VK_ROOT}/runtime/embed_spv.cmake"
    COMMENT "embedding SPIR-V table ${tag}"
    VERBATIM)
  set(${out_cpp} "${cpp}" PARENT_SCOPE)
  set(${tag}_SPVS "${spvs}" PARENT_SCOPE)
endfunction()

# Helper for module authors: register a self-contained unit test executable + ctest entry.
# Usage:
#   q4_vk_add_unit_test(test_my_mod
#     SOURCES tests/test_my_mod.cpp q4_vk_my_mod.cpp
#     SHADERS shaders/my_mod/k1.comp shaders/my_mod/k2.comp
#     LABELS my_mod)
function(q4_vk_add_unit_test target_name)
  cmake_parse_arguments(UT "" "" "SOURCES;SHADERS;LABELS;ARGS" ${ARGN})
  set(embed_cpp "")
  if(UT_SHADERS)
    q4_vk_embed_shaders(embed_cpp "embedded_${target_name}" ${UT_SHADERS})
  else()
    q4_vk_embed_shaders(embed_cpp "embedded_${target_name}")
  endif()
  add_executable(${target_name} ${UT_SOURCES} "${embed_cpp}")
  target_compile_options(${target_name} PRIVATE ${YSKN_WARN_FLAGS} ${YSKN_NUMERIC_FLAGS})
  target_link_libraries(${target_name} PRIVATE yskn_q4_vk_runtime)
  add_test(NAME ${target_name} COMMAND ${target_name} ${UT_ARGS})
  if(UT_LABELS)
    set_tests_properties(${target_name} PROPERTIES LABELS "${UT_LABELS}")
  endif()
endfunction()

# ---- Core Runtime Static Library (`libyskn_q4_vk_runtime.a`) ----------------------------------------------------

add_library(yskn_q4_vk_runtime STATIC
  runtime/context.cpp
  runtime/buffers.cpp
  runtime/pipelines.cpp
  runtime/transfer.cpp)
target_include_directories(yskn_q4_vk_runtime PUBLIC
  "${Q4_VK_ROOT}"
  "${Q4_VK_ROOT}/runtime"
  "${Q4_VK_REPO_ROOT}/src"
  "${Q4_VK_REPO_ROOT}/include"
  "${Q4_VK_REPO_ROOT}/third_party")
target_compile_options(yskn_q4_vk_runtime PRIVATE ${YSKN_WARN_FLAGS} ${YSKN_NUMERIC_FLAGS})
target_link_libraries(yskn_q4_vk_runtime PUBLIC Vulkan::Vulkan Threads::Threads)

# ---- Step-0 Runtime & Common-GLSL Smoke Test --------------------------------------------------------------------

enable_testing()

q4_vk_embed_shaders(Q4_VK_SMOKE_EMBED_CPP embedded_smoke_spirv
  "${Q4_VK_ROOT}/shaders/smoke_common.comp")

add_executable(q4_vk_runtime_check
  runtime/q4_vk_runtime_check.cpp
  "${Q4_VK_SMOKE_EMBED_CPP}")
target_compile_options(q4_vk_runtime_check PRIVATE ${YSKN_WARN_FLAGS} ${YSKN_NUMERIC_FLAGS})
target_link_libraries(q4_vk_runtime_check PRIVATE yskn_q4_vk_runtime)

add_test(NAME q4_vk_runtime_check COMMAND q4_vk_runtime_check)
add_test(NAME q4_vk_runtime_check_fma COMMAND q4_vk_runtime_check)
set_tests_properties(q4_vk_runtime_check_fma PROPERTIES
  ENVIRONMENT "YSKN_VK_NO_DOT4X8=1" LABELS runtime TIMEOUT 120)
add_test(NAME q4_vk_runtime_check_validation COMMAND q4_vk_runtime_check --validation)
set_tests_properties(q4_vk_runtime_check q4_vk_runtime_check_validation PROPERTIES LABELS runtime TIMEOUT 120)
set_tests_properties(q4_vk_runtime_check_validation PROPERTIES SKIP_RETURN_CODE 77)

# ---- 4 Disjoint Module Hooks (Zero File Collisions) -------------------------------------------------------------
# Each module file appends its engine .cpp files to Q4_VK_ENGINE_SRCS, its engine .comp files to
# Q4_VK_ENGINE_SHADERS, and defines its own module unit tests via q4_vk_add_unit_test().

set(Q4_VK_ENGINE_SRCS "")
set(Q4_VK_ENGINE_SHADERS "")

include("${Q4_VK_ROOT}/cmake/mod_linear_moe.cmake")
include("${Q4_VK_ROOT}/cmake/mod_attn_gdn_hc.cmake")
include("${Q4_VK_ROOT}/cmake/mod_dflash_loop_steer.cmake")
include("${Q4_VK_ROOT}/cmake/mod_engine_abi.cmake")

if(Q4_VK_ENGINE_SHADERS)
  list(REMOVE_DUPLICATES Q4_VK_ENGINE_SHADERS)
  list(SORT Q4_VK_ENGINE_SHADERS)
  q4_vk_embed_shaders(Q4_VK_ENGINE_EMBED_CPP embedded_qwen4_engine_spirv ${Q4_VK_ENGINE_SHADERS})
  add_custom_target(q4_vk_engine_shaders DEPENDS ${embedded_qwen4_engine_spirv_SPVS})
endif()

# ---- Full Shared Library (`libyskn_qwen4.so`) when Module 4 registers `qwen4_vk_capi.cpp` -----------------------

set(_q4_vk_has_capi FALSE)
foreach(_src IN LISTS Q4_VK_ENGINE_SRCS)
  if(_src MATCHES "qwen4_vk_capi\\.cpp$")
    set(_q4_vk_has_capi TRUE)
  endif()
endforeach()

if(Q4_VK_BUILD_SHARED AND _q4_vk_has_capi)
  if(NOT DEFINED Q4_VK_ENGINE_EMBED_CPP)
    q4_vk_embed_shaders(Q4_VK_ENGINE_EMBED_CPP embedded_qwen4_engine_spirv)
  endif()
  add_library(yskn_qwen4 SHARED ${Q4_VK_ENGINE_SRCS} "${Q4_VK_ENGINE_EMBED_CPP}")
  target_compile_definitions(yskn_qwen4 PRIVATE YSKN_Q4_BUILD)
  target_compile_options(yskn_qwen4 PRIVATE ${YSKN_WARN_FLAGS} ${YSKN_NUMERIC_FLAGS})
  target_link_libraries(yskn_qwen4 PRIVATE yskn_q4_vk_runtime Vulkan::Vulkan Threads::Threads)
  set_target_properties(yskn_qwen4 PROPERTIES OUTPUT_NAME yskn_qwen4)
  if(UNIX AND NOT APPLE)
    target_link_options(yskn_qwen4 PRIVATE
      "-Wl,--version-script=${Q4_VK_ROOT}/runtime/yskn_qwen4.map"
      "-Wl,--no-undefined")
  endif()
else()
  message(STATUS "qwen4_vk_capi.cpp not registered yet (or Q4_VK_BUILD_SHARED=OFF): skipping libyskn_qwen4.so target")
endif()
