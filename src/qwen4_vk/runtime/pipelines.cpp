// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#include "pipelines.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iterator>
#include <sstream>

namespace yskn_vk::rt {

ExecutionCounters& execution_counters() {
  thread_local ExecutionCounters counters;
  return counters;
}

const EmbeddedShader* find_embedded_shader(const std::string& name) {
  size_t n = 0;
  const EmbeddedShader* table = embedded_shader_table(&n);
  for (size_t i = 0; i < n; i++) {
    if (name == table[i].name) return &table[i];
  }
  return nullptr;
}

SpirvInfo reflect_spirv(const uint32_t* w, size_t n) {
  constexpr uint32_t kMagic = 0x07230203u;
  constexpr uint32_t kOpExecutionMode = 16;
  constexpr uint32_t kOpDecorate = 71;
  constexpr uint32_t kModeLocalSize = 17;
  constexpr uint32_t kDecBinding = 33;
  constexpr uint32_t kDecSet = 34;
  SpirvInfo info;
  if (n < 5 || w[0] != kMagic) throw VkError("SPIR-V: bad magic or truncated header");
  for (size_t i = 5; i < n;) {
    const uint32_t count = w[i] >> 16, op = w[i] & 0xffffu;
    if (count == 0 || i + count > n) throw VkError("SPIR-V: malformed instruction stream");
    if (op == kOpExecutionMode && count >= 6 && w[i + 2] == kModeLocalSize) {
      info.local_size = {w[i + 3], w[i + 4], w[i + 5]};
    } else if (op == kOpDecorate && count >= 4) {
      if (w[i + 2] == kDecBinding) info.binding_count = std::max(info.binding_count, w[i + 3] + 1);
      if (w[i + 2] == kDecSet && w[i + 3] != 0) info.only_set_zero = false;
    }
    i += count;
  }
  return info;
}

std::vector<uint32_t> read_spirv_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw VkError("cannot open SPIR-V file " + path);
  std::vector<char> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (bytes.empty() || bytes.size() % 4 != 0) {
    throw VkError("SPIR-V file " + path + " has a size that is not a multiple of 4");
  }
  std::vector<uint32_t> words(bytes.size() / 4);
  std::memcpy(words.data(), bytes.data(), bytes.size());
  return words;
}

Pipeline::Pipeline(Context& ctx, const std::string& name, const uint32_t* spirv, size_t word_count,
                   uint32_t n_bindings, uint32_t push_bytes)
    : ctx_(ctx), name_(name), n_bindings_(n_bindings), push_bytes_(push_bytes) {
  if (n_bindings == 0 || n_bindings > kMaxBindings) {
    throw VkError(name + ": binding count " + std::to_string(n_bindings) + " outside 1.." +
                  std::to_string(kMaxBindings));
  }
  if (n_bindings > ctx.caps().max_per_stage_storage_buffers) {
    throw VkError(name + ": more bindings than maxPerStageDescriptorStorageBuffers");
  }
  if (push_bytes > kMaxPushBytes || push_bytes > ctx.caps().max_push_constants_size || push_bytes % 4 != 0) {
    throw VkError(name + ": push constant size " + std::to_string(push_bytes) + " not allowed");
  }
  info_ = reflect_spirv(spirv, word_count);
  if (!info_.only_set_zero) throw VkError(name + ": shader uses a descriptor set other than 0");
  if (info_.binding_count > n_bindings) {
    throw VkError(name + ": shader declares binding " + std::to_string(info_.binding_count - 1) +
                  " beyond the " + std::to_string(n_bindings) + " supplied");
  }
  const auto& l = ctx.caps();
  if (info_.local_size[0] == 0 ||
      info_.local_size[0] * info_.local_size[1] * info_.local_size[2] > l.max_compute_wg_invocations) {
    throw VkError(name + ": workgroup size exceeds maxComputeWorkGroupInvocations");
  }

  std::vector<VkDescriptorSetLayoutBinding> bindings(n_bindings);
  for (uint32_t i = 0; i < n_bindings; i++) {
    bindings[i] = VkDescriptorSetLayoutBinding{i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                               VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  }
  VkDescriptorSetLayoutCreateInfo dl{};
  dl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  dl.bindingCount = n_bindings;
  dl.pBindings = bindings.data();
  YV_VK(vkCreateDescriptorSetLayout(ctx.device(), &dl, nullptr, &set_layout_));
  try {
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &set_layout_;
    pli.pushConstantRangeCount = push_bytes ? 1 : 0;
    pli.pPushConstantRanges = &pcr;
    YV_VK(vkCreatePipelineLayout(ctx.device(), &pli, nullptr, &layout_));
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = word_count * 4;
    smi.pCode = spirv;
    YV_VK(vkCreateShaderModule(ctx.device(), &smi, nullptr, &module_));
    const uint64_t wg_invocations =
        static_cast<uint64_t>(info_.local_size[0]) *
        static_cast<uint64_t>(info_.local_size[1]) *
        static_cast<uint64_t>(info_.local_size[2]);
    const bool want_req_sg32 =
        l.subgroup_size_control &&
        (l.required_subgroup_size_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
        l.min_subgroup_size <= 32u && 32u <= l.max_subgroup_size &&
        (l.max_compute_wg_subgroups == 0u ||
         wg_invocations <= static_cast<uint64_t>(l.max_compute_wg_subgroups) * 32ull);
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rssi{};
    rssi.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    rssi.requiredSubgroupSize = 32u;

    // Reserve constant_id = 0 for Q4_USE_DOT4X8 (vk_common.glsl) across all Vulkan shaders.
    // YSKN_VK_NO_DOT4X8=1 supplies this entry even to shaders that omit the shared header.
    const uint32_t q4_use_dot4x8 = ctx.use_dot4x8() ? 1u : 0u;
    const VkSpecializationMapEntry spec_entry{0u, 0u, sizeof(uint32_t)};
    VkSpecializationInfo spec_info{};
    spec_info.mapEntryCount = 1u;
    spec_info.pMapEntries = &spec_entry;
    spec_info.dataSize = sizeof(uint32_t);
    spec_info.pData = &q4_use_dot4x8;
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = module_;
    cpi.stage.pName = "main";
    if (want_req_sg32) {
      cpi.stage.pNext = &rssi;
      if (l.compute_full_subgroups && (info_.local_size[0] % 32u) == 0u) {
        cpi.stage.flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
      }
    }
    if (!ctx.use_dot4x8()) cpi.stage.pSpecializationInfo = &spec_info;
    cpi.layout = layout_;
    YV_VK(vkCreateComputePipelines(ctx.device(), VK_NULL_HANDLE, 1, &cpi, nullptr, &pipeline_));
  } catch (...) {
    if (module_) vkDestroyShaderModule(ctx.device(), module_, nullptr);
    if (layout_) vkDestroyPipelineLayout(ctx.device(), layout_, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device(), set_layout_, nullptr);
    throw;
  }
}

Pipeline::~Pipeline() {
  vkDestroyPipeline(ctx_.device(), pipeline_, nullptr);
  vkDestroyShaderModule(ctx_.device(), module_, nullptr);
  vkDestroyPipelineLayout(ctx_.device(), layout_, nullptr);
  vkDestroyDescriptorSetLayout(ctx_.device(), set_layout_, nullptr);
}

namespace {
const Pipeline& remember(std::map<std::string, std::unique_ptr<Pipeline>>& m, const std::string& key,
                         uint32_t n_bindings, uint32_t push_bytes,
                         const std::function<std::unique_ptr<Pipeline>()>& make) {
  auto it = m.find(key);
  if (it == m.end()) it = m.emplace(key, make()).first;
  if (it->second->n_bindings() != n_bindings || it->second->push_bytes() != push_bytes) {
    throw VkError(key + ": requested again with a different binding count or push size");
  }
  return *it->second;
}

constexpr uint32_t kSetsPerPool = 1024;

VkPipelineStageFlags stage2_to_stage1(VkPipelineStageFlags2 s) {
  VkPipelineStageFlags out = 0;
  if (s & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) out |= VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
  if (s & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) out |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  if (s & VK_PIPELINE_STAGE_2_TRANSFER_BIT) out |= VK_PIPELINE_STAGE_TRANSFER_BIT;
  if (s & VK_PIPELINE_STAGE_2_HOST_BIT) out |= VK_PIPELINE_STAGE_HOST_BIT;
  if (out == 0) out = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
  return out;
}

VkAccessFlags access2_to_access1(VkAccessFlags2 a) {
  VkAccessFlags out = 0;
  if (a & VK_ACCESS_2_MEMORY_READ_BIT) out |= VK_ACCESS_MEMORY_READ_BIT;
  if (a & VK_ACCESS_2_MEMORY_WRITE_BIT) out |= VK_ACCESS_MEMORY_WRITE_BIT;
  if (a & VK_ACCESS_2_SHADER_READ_BIT) out |= VK_ACCESS_SHADER_READ_BIT;
  if (a & VK_ACCESS_2_SHADER_WRITE_BIT) out |= VK_ACCESS_SHADER_WRITE_BIT;
  if (a & VK_ACCESS_2_TRANSFER_READ_BIT) out |= VK_ACCESS_TRANSFER_READ_BIT;
  if (a & VK_ACCESS_2_TRANSFER_WRITE_BIT) out |= VK_ACCESS_TRANSFER_WRITE_BIT;
  if (a & VK_ACCESS_2_HOST_READ_BIT) out |= VK_ACCESS_HOST_READ_BIT;
  if (a & VK_ACCESS_2_HOST_WRITE_BIT) out |= VK_ACCESS_HOST_WRITE_BIT;
  return out;
}
}  // namespace

const Pipeline& PipelineSet::embedded(const std::string& name, uint32_t n_bindings, uint32_t push_bytes) {
  return remember(pipelines_, "embedded:" + name, n_bindings, push_bytes, [&] {
    const EmbeddedShader* s = find_embedded_shader(name);
    if (!s) throw VkError("no embedded shader named " + name);
    return std::make_unique<Pipeline>(ctx_, name, s->words, s->word_count, n_bindings, push_bytes);
  });
}

const Pipeline& PipelineSet::file(const std::string& path, uint32_t n_bindings, uint32_t push_bytes) {
  return remember(pipelines_, "file:" + path, n_bindings, push_bytes, [&] {
    const std::vector<uint32_t> words = read_spirv_file(path);
    return std::make_unique<Pipeline>(ctx_, path, words.data(), words.size(), n_bindings, push_bytes);
  });
}

CommandBatch::CommandBatch(Context& ctx, bool timestamps)
    : ctx_(ctx), use_sync2_(ctx.caps().synchronization2) {
  VkCommandPoolCreateInfo cpci{};
  cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  cpci.queueFamilyIndex = ctx.queue_family();
  cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  YV_VK(vkCreateCommandPool(ctx.device(), &cpci, nullptr, &pool_));
  try {
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = pool_;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    YV_VK(vkAllocateCommandBuffers(ctx.device(), &cbai, &cb_));
    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    YV_VK(vkCreateFence(ctx.device(), &fci, nullptr, &fence_));
    const char* trace = std::getenv("YSKN_VK_GPU_TRACE");
    kernel_trace_ = trace && std::string(trace) == "1";
    timestamps_ = (timestamps || kernel_trace_) && ctx.caps().timestamp_valid_bits > 0 && ctx.caps().timestamp_period > 0;
    if (kernel_trace_ && !timestamps_) throw VkError("GPU kernel tracing requires device timestamps");
    query_capacity_ = kernel_trace_ ? 65536 : 2;
    if (timestamps_) {
      VkQueryPoolCreateInfo qpi{};
      qpi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
      qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
      qpi.queryCount = query_capacity_;
      const VkResult result = vkCreateQueryPool(ctx.device(), &qpi, nullptr, &queries_);
      if (result == VK_ERROR_FEATURE_NOT_PRESENT) {
        if (kernel_trace_) throw VkError("GPU kernel tracing query pool unavailable", result);
        queries_ = VK_NULL_HANDLE;
        timestamps_ = false;
      } else if (result != VK_SUCCESS) {
        throw VkError("vkCreateQueryPool", result);
      }
    }
  } catch (...) {
    if (queries_) vkDestroyQueryPool(ctx.device(), queries_, nullptr);
    if (fence_) vkDestroyFence(ctx.device(), fence_, nullptr);
    vkDestroyCommandPool(ctx.device(), pool_, nullptr);
    throw;
  }
}

CommandBatch::~CommandBatch() {
  vkDeviceWaitIdle(ctx_.device());
  for (VkDescriptorPool p : desc_pools_) vkDestroyDescriptorPool(ctx_.device(), p, nullptr);
  if (queries_) vkDestroyQueryPool(ctx_.device(), queries_, nullptr);
  vkDestroyFence(ctx_.device(), fence_, nullptr);
  vkDestroyCommandPool(ctx_.device(), pool_, nullptr);
}

void CommandBatch::require_recording(const char* op) const {
  if (!recording_) {
    throw VkError(std::string("CommandBatch::") + op + " called outside begin()/submit_and_wait()");
  }
}

void CommandBatch::begin() {
  if (recording_) throw VkError("CommandBatch::begin called while already recording");
  record_begin_ = std::chrono::steady_clock::now();
  YV_VK(vkResetCommandBuffer(cb_, 0));
  VkCommandBufferBeginInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  YV_VK(vkBeginCommandBuffer(cb_, &bi));
  memory_barrier2_unchecked(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            VK_ACCESS_2_MEMORY_WRITE_BIT,
                            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
  if (timestamps_) {
    vkCmdResetQueryPool(cb_, queries_, 0, query_capacity_);
    if (use_sync2_) {
      vkCmdWriteTimestamp2(cb_, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, queries_, 0);
    } else {
      vkCmdWriteTimestamp(cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queries_, 0);
    }
  }
  recording_ = true;
  dispatches_ = 0;
  kernel_samples_.clear();
  profile_stage_ = "other";
}

VkDescriptorSet CommandBatch::allocate_set(VkDescriptorSetLayout layout) {
  for (;;) {
    if (desc_cursor_ < desc_pools_.size() && desc_used_ >= kSetsPerPool) {
      desc_cursor_++;
      desc_used_ = 0;
    }
    if (desc_cursor_ == desc_pools_.size()) {
      VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kSetsPerPool * kMaxBindings};
      VkDescriptorPoolCreateInfo dpi{};
      dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
      dpi.maxSets = kSetsPerPool;
      dpi.poolSizeCount = 1;
      dpi.pPoolSizes = &size;
      VkDescriptorPool p;
      YV_VK(vkCreateDescriptorPool(ctx_.device(), &dpi, nullptr, &p));
      desc_pools_.push_back(p);
    }
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = desc_pools_[desc_cursor_];
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &layout;
    VkDescriptorSet set;
    const VkResult r = vkAllocateDescriptorSets(ctx_.device(), &ai, &set);
    if (r == VK_SUCCESS) {
      desc_used_++;
      return set;
    }
    if (r != VK_ERROR_OUT_OF_POOL_MEMORY && r != VK_ERROR_FRAGMENTED_POOL) {
      throw VkError("vkAllocateDescriptorSets", r);
    }
    desc_cursor_++;
    desc_used_ = 0;
  }
}

void CommandBatch::dispatch(const Pipeline& p, const View* views, size_t n_views, const void* push,
                            uint32_t push_bytes, uint32_t gx, uint32_t gy, uint32_t gz) {
  require_recording("dispatch");
  const DeviceCaps& caps = ctx_.caps();
  if (n_views != p.n_bindings()) {
    throw VkError(p.name() + ": dispatch with " + std::to_string(n_views) + " views, pipeline has " +
                  std::to_string(p.n_bindings()));
  }
  if (push_bytes != p.push_bytes()) {
    throw VkError(p.name() + ": dispatch push size " + std::to_string(push_bytes) +
                  " differs from pipeline's " + std::to_string(p.push_bytes()));
  }
  if (gx == 0 || gy == 0 || gz == 0 || gx > caps.max_compute_wg_count[0] ||
      gy > caps.max_compute_wg_count[1] || gz > caps.max_compute_wg_count[2]) {
    throw VkError(p.name() + ": workgroup counts outside 1..maxComputeWorkGroupCount");
  }
  std::array<VkDescriptorBufferInfo, kMaxBindings> infos{};
  std::array<VkWriteDescriptorSet, kMaxBindings> writes{};
  const VkDescriptorSet set = allocate_set(p.set_layout());
  for (size_t i = 0; i < n_views; i++) {
    const View& v = views[i];
    if (v.buffer == VK_NULL_HANDLE || v.range == 0 || v.range > caps.max_storage_buffer_range) {
      throw VkError(p.name() + ": binding " + std::to_string(i) +
                    " has a null buffer or a range outside 1..maxStorageBufferRange");
    }
    if (v.offset % caps.min_storage_buffer_offset_alignment != 0) {
      throw VkError(p.name() + ": binding " + std::to_string(i) +
                    " offset violates minStorageBufferOffsetAlignment");
    }
    infos[i] = VkDescriptorBufferInfo{v.buffer, v.offset, v.range};
    writes[i] = VkWriteDescriptorSet{};
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = set;
    writes[i].dstBinding = static_cast<uint32_t>(i);
    writes[i].descriptorCount = 1;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[i].pBufferInfo = &infos[i];
  }
  vkUpdateDescriptorSets(ctx_.device(), static_cast<uint32_t>(n_views), writes.data(), 0, nullptr);
  vkCmdBindPipeline(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, p.handle());
  vkCmdBindDescriptorSets(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout(), 0, 1, &set, 0, nullptr);
  if (push_bytes) vkCmdPushConstants(cb_, p.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push);
  if (kernel_trace_) {
    if (2 + (kernel_samples_.size() + 1) * 2 > query_capacity_) {
      throw VkError("GPU trace query capacity exceeded");
    }
    KernelSample sample{p.name(), profile_stage_, {gx, gy, gz}, {}, std::min(push_bytes / 4, 8u)};
    if (sample.push_words) std::memcpy(sample.push.data(), push, sample.push_words * 4);
    if (use_sync2_) {
      vkCmdWriteTimestamp2(cb_, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, queries_,
                           uint32_t(2 + kernel_samples_.size() * 2));
    } else {
      vkCmdWriteTimestamp(cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, queries_,
                          uint32_t(2 + kernel_samples_.size() * 2));
    }
    kernel_samples_.push_back(std::move(sample));
  }
  vkCmdDispatch(cb_, gx, gy, gz);
  if (kernel_trace_) {
    if (use_sync2_) {
      vkCmdWriteTimestamp2(cb_, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, queries_,
                           uint32_t(1 + kernel_samples_.size() * 2));
    } else {
      vkCmdWriteTimestamp(cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, queries_,
                          uint32_t(1 + kernel_samples_.size() * 2));
    }
  }
  dispatches_++;
  execution_counters().dispatches++;
}

void CommandBatch::memory_barrier2(VkPipelineStageFlags2 src_stage, VkPipelineStageFlags2 dst_stage,
                                   VkAccessFlags2 src_access, VkAccessFlags2 dst_access) {
  require_recording("barrier");
  memory_barrier2_unchecked(src_stage, dst_stage, src_access, dst_access);
}

void CommandBatch::memory_barrier2_unchecked(VkPipelineStageFlags2 src_stage, VkPipelineStageFlags2 dst_stage,
                                             VkAccessFlags2 src_access, VkAccessFlags2 dst_access) {
  if (use_sync2_) {
    VkMemoryBarrier2 mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = src_stage;
    mb.srcAccessMask = src_access;
    mb.dstStageMask = dst_stage;
    mb.dstAccessMask = dst_access;
    VkDependencyInfo di{};
    di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cb_, &di);
  } else {
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = access2_to_access1(src_access);
    mb.dstAccessMask = access2_to_access1(dst_access);
    vkCmdPipelineBarrier(cb_, stage2_to_stage1(src_stage), stage2_to_stage1(dst_stage),
                         0, 1, &mb, 0, nullptr, 0, nullptr);
  }
}

void CommandBatch::barrier_compute_to_compute() {
  memory_barrier2(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  VK_ACCESS_2_SHADER_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
}

void CommandBatch::barrier_transfer_to_compute() {
  memory_barrier2(VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
}

void CommandBatch::barrier_compute_to_transfer() {
  memory_barrier2(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                  VK_ACCESS_2_SHADER_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
}

void CommandBatch::barrier_transfer_to_transfer() {
  memory_barrier2(VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                  VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
}

void CommandBatch::barrier_compute_to_host() {
  memory_barrier2(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
                  VK_ACCESS_2_SHADER_WRITE_BIT, VK_ACCESS_2_HOST_READ_BIT);
}

void CommandBatch::barrier_transfer_to_host() {
  memory_barrier2(VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
                  VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_HOST_READ_BIT);
}

void CommandBatch::barrier_host_to_compute() {
  memory_barrier2(VK_PIPELINE_STAGE_2_HOST_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  VK_ACCESS_2_HOST_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
}

void CommandBatch::barrier_host_to_transfer() {
  memory_barrier2(VK_PIPELINE_STAGE_2_HOST_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                  VK_ACCESS_2_HOST_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
}

void CommandBatch::barrier_full() {
  memory_barrier2(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                  VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
}

void CommandBatch::fill(const Slice& dst, uint32_t value) {
  fill(dst, 0, dst.size, value);
}

void CommandBatch::fill(const Slice& dst, VkDeviceSize off, VkDeviceSize bytes, uint32_t value) {
  require_recording("fill");
  if (bytes == 0) return;
  if (off + bytes > dst.size) throw VkError("fill: range exceeds destination slice");
  if ((dst.offset + off) % 4 != 0 || bytes % 4 != 0) {
    throw VkError("fill: offset and size must be multiples of 4");
  }
  vkCmdFillBuffer(cb_, dst.buffer->handle(), dst.offset + off, bytes, value);
}

void CommandBatch::copy(const Slice& src, const Slice& dst, VkDeviceSize bytes) {
  copy(src, 0, dst, 0, bytes);
}

void CommandBatch::copy(const Slice& src, VkDeviceSize src_off, const Slice& dst, VkDeviceSize dst_off,
                        VkDeviceSize bytes) {
  require_recording("copy");
  if (bytes == 0) return;
  if (src_off + bytes > src.size || dst_off + bytes > dst.size) {
    throw VkError("copy: byte range exceeds a slice");
  }
  VkBufferCopy region{src.offset + src_off, dst.offset + dst_off, bytes};
  vkCmdCopyBuffer(cb_, src.buffer->handle(), dst.buffer->handle(), 1, &region);
}

void CommandBatch::submit_and_wait(uint64_t timeout_ns) {
  require_recording("submit_and_wait");
  if (timestamps_) {
    if (use_sync2_) {
      vkCmdWriteTimestamp2(cb_, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, queries_, 1);
    } else {
      vkCmdWriteTimestamp(cb_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries_, 1);
    }
  }
  YV_VK(vkEndCommandBuffer(cb_));
  recording_ = false;
  const auto submit_begin = std::chrono::steady_clock::now();
  auto& counters = execution_counters();
  counters.record_ms += std::chrono::duration<double, std::milli>(submit_begin - record_begin_).count();

  if (use_sync2_) {
    VkCommandBufferSubmitInfo cbsi{};
    cbsi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cbsi.commandBuffer = cb_;
    VkSubmitInfo2 si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbsi;
    YV_VK(vkQueueSubmit2(ctx_.queue(), 1, &si, fence_));
  } else {
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb_;
    YV_VK(vkQueueSubmit(ctx_.queue(), 1, &si, fence_));
  }

  counters.submissions++;
  counters.fence_waits++;
  const VkResult w = vkWaitForFences(ctx_.device(), 1, &fence_, VK_TRUE, timeout_ns);
  if (w != VK_SUCCESS) throw VkError("vkWaitForFences", w);
  YV_VK(vkResetFences(ctx_.device(), 1, &fence_));
  counters.submit_wait_ms += std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - submit_begin)
                                 .count();
  submissions_++;
  if (timestamps_) {
    std::vector<uint64_t> ts(2 + kernel_samples_.size() * 2);
    YV_VK(vkGetQueryPoolResults(ctx_.device(), queries_, 0, uint32_t(ts.size()),
                                ts.size() * sizeof(uint64_t), ts.data(), sizeof(uint64_t),
                                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    const uint32_t bits = ctx_.caps().timestamp_valid_bits;
    const uint64_t mask = bits == 64 ? ~uint64_t(0) : (uint64_t(1) << bits) - 1;
    const double tick_ms = ctx_.caps().timestamp_period / 1e6;
    gpu_ms_ = double((ts[1] - ts[0]) & mask) * tick_ms;
    counters.gpu_ms += gpu_ms_;
    if (kernel_trace_) {
      const auto trace_begin = std::chrono::steady_clock::now();
      std::ostringstream trace;
      trace << std::fixed << std::setprecision(9);
      trace << "YSKN_VK_SUBMIT {\"gpu_ms\":" << gpu_ms_ << ",\"kernels\":" << kernel_samples_.size() << "}\n";
      for (size_t i = 0; i < kernel_samples_.size(); ++i) {
        const auto& sample = kernel_samples_[i];
        trace << "YSKN_VK_KERNEL {\"name\":\"" << sample.name << "\",\"stage\":\"" << sample.stage
              << "\",\"groups\":[" << sample.groups[0] << "," << sample.groups[1] << "," << sample.groups[2]
              << "],\"start_ms\":" << double((ts[2 + i * 2] - ts[0]) & mask) * tick_ms
              << ",\"gpu_ms\":" << double((ts[3 + i * 2] - ts[2 + i * 2]) & mask) * tick_ms << ",\"push\":[";
        for (uint32_t j = 0; j < sample.push_words; ++j) {
          trace << (j ? "," : "") << sample.push[j];
        }
        trace << "]}\n";
      }
      const auto text = trace.str();
      std::fwrite(text.data(), 1, text.size(), stderr);
      counters.trace_ms += std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - trace_begin)
                               .count();
    }
  }
  for (VkDescriptorPool p : desc_pools_) YV_VK(vkResetDescriptorPool(ctx_.device(), p, 0));
  desc_cursor_ = 0;
  desc_used_ = 0;
}

void CommandBatch::flush_and_rebegin(uint64_t timeout_ns) {
  submit_and_wait(timeout_ns);
  begin();
}

}  // namespace yskn_vk::rt
