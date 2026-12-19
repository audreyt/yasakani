// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Qwen4 Vulkan runtime: instance, device, queue, capability report, validation capture,
// and accurate VkDeviceMemory byte tracking (VK_EXT_memory_budget-free).
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "common.hpp"

namespace yskn_vk::rt {

struct ContextOptions {
  // -1: take YSKN_VK_DEVICE (an index into the enumerated devices) and otherwise choose the first device
  // that has the required features, preferring non-CPU devices.
  int device_index = -1;
  // -1: take YSKN_VK_VALIDATION ("1" = on, anything else off). 1 = enable VK_LAYER_KHRONOS_validation with
  // synchronization validation; 0 = off.
  int validation = -1;
  // Echo every validation message to stderr as it arrives.
  bool echo_validation = true;
};

// Everything the kernel and engine modules need to know about the Vulkan device. Filled once at open.
struct DeviceCaps {
  std::string device_name, driver_name, driver_info;
  uint32_t instance_version = 0, api_version = 0, driver_version = 0, vendor_id = 0, device_id = 0;
  VkPhysicalDeviceType type = VK_PHYSICAL_DEVICE_TYPE_OTHER;

  uint64_t max_storage_buffer_range = 0, max_buffer_size = 0, max_memory_allocation_size = 0;
  uint64_t min_storage_buffer_offset_alignment = 0, non_coherent_atom_size = 0;
  uint64_t device_local_heap_bytes = 0;  // largest VK_MEMORY_HEAP_DEVICE_LOCAL_BIT heap (reflects HK_SYSMEM)
  uint32_t max_memory_allocation_count = 0, max_push_constants_size = 0, max_bound_descriptor_sets = 0;
  uint32_t max_per_stage_storage_buffers = 0, max_descriptor_set_storage_buffers = 0;
  uint32_t max_compute_shared_memory = 0, max_compute_wg_invocations = 0;
  uint32_t max_compute_wg_size[3] = {0, 0, 0}, max_compute_wg_count[3] = {0, 0, 0};
  uint32_t subgroup_size = 0, min_subgroup_size = 0, max_subgroup_size = 0;
  uint32_t max_compute_wg_subgroups = 0;
  VkSubgroupFeatureFlags subgroup_ops = 0;
  VkShaderStageFlags subgroup_stages = 0;
  VkShaderStageFlags required_subgroup_size_stages = 0;
  float timestamp_period = 0.0f;
  uint32_t timestamp_valid_bits = 0;

  bool shader_int64 = false, shader_integer_dot_product = false;  // required
  bool synchronization2 = false, subgroup_size_control = false, compute_full_subgroups = false;
  bool shader_int16 = false, shader_float16 = false, shader_int8 = false;
  bool storage_buffer_8bit = false, storage_buffer_16bit = false, robust_buffer_access = false;
  bool buffer_device_address = false;
  bool dot4x8_packed_signed_accelerated = false;
  bool dot4x8_packed_mixed_accelerated = false;
  bool cooperative_matrix_16 = false;    // subgroup 16x16x16 F16/F16/F32/F32
  uint32_t cooperative_matrix_i8_k = 0;  // subgroup 16x16xK S8/S8/S32/S32

  std::vector<VkMemoryType> memory_types;
  std::vector<VkMemoryHeap> memory_heaps;
  std::vector<std::string> device_extensions;
  std::vector<std::string> instance_layers;
};

// Messages captured from VK_EXT_debug_utils while validation is active.
struct ValidationState {
  std::atomic<uint32_t> errors{0}, warnings{0}, infos{0};
  std::mutex mutex;
  std::vector<std::string> messages;  // first 64 error/warning texts
  bool echo = true;
};

enum class MemKind {
  Device,        // device-local, not host visible when the driver offers a choice
  Upload,        // host visible (coherent preferred), written by the CPU, read by transfers
  Readback,      // host visible (cached + coherent preferred), written by transfers, read by the CPU
  HostCoherent,  // persistently mapped host-visible+coherent; prefers DEVICE_LOCAL+HOST_CACHED (UMA zero-copy)
};

class Context {
 public:
  static std::unique_ptr<Context> create(const ContextOptions& opt = ContextOptions());
  static bool validation_layer_available();

  ~Context();
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;

  VkInstance instance() const { return instance_; }
  VkPhysicalDevice physical_device() const { return phys_; }
  VkDevice device() const { return device_; }
  VkQueue queue() const { return queue_; }
  uint32_t queue_family() const { return queue_family_; }
  const DeviceCaps& caps() const { return caps_; }
  bool use_dot4x8() const { return use_dot4x8_; }

  // Choose a memory type for `kind` among `type_bits`; UINT32_MAX when none qualifies.
  uint32_t memory_type_for(uint32_t type_bits, MemKind kind) const;
  bool memory_type_coherent(uint32_t index) const;
  bool memory_type_host_visible(uint32_t index) const;
  bool is_unified_memory() const;

  void wait_idle() const;

  // Accurate device memory allocation accounting across all Buffer/Arena objects on this Context.
  void track_alloc(uint64_t bytes) noexcept { alloc_bytes_.fetch_add(bytes, std::memory_order_relaxed); }
  void track_free(uint64_t bytes) noexcept { alloc_bytes_.fetch_sub(bytes, std::memory_order_relaxed); }
  uint64_t allocated_device_bytes() const noexcept { return alloc_bytes_.load(std::memory_order_relaxed); }

  bool validation_active() const { return validation_ != nullptr; }
  uint32_t validation_errors() const { return validation_ ? validation_->errors.load() : 0; }
  uint32_t validation_warnings() const { return validation_ ? validation_->warnings.load() : 0; }
  std::vector<std::string> validation_messages() const;

  // Multi-line "key = value" report of identity, features, limits, memory heaps and types.
  std::string describe() const;

 private:
  Context() = default;
  void init(const ContextOptions& opt);

  VkInstance instance_ = VK_NULL_HANDLE;
  VkDebugUtilsMessengerEXT messenger_ = VK_NULL_HANDLE;
  VkPhysicalDevice phys_ = VK_NULL_HANDLE;
  VkDevice device_ = VK_NULL_HANDLE;
  VkQueue queue_ = VK_NULL_HANDLE;
  uint32_t queue_family_ = 0;
  DeviceCaps caps_;
  bool use_dot4x8_ = false;
  std::unique_ptr<ValidationState> validation_;
  std::atomic<uint64_t> alloc_bytes_{0};
};

}  // namespace yskn_vk::rt
