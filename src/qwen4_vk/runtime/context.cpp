// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#include "context.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace yskn_vk::rt {

const char* vk_result_name(VkResult r) {
  switch (r) {
    case VK_SUCCESS: return "VK_SUCCESS";
    case VK_NOT_READY: return "VK_NOT_READY";
    case VK_TIMEOUT: return "VK_TIMEOUT";
    case VK_INCOMPLETE: return "VK_INCOMPLETE";
    case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
    case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
    case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
    case VK_ERROR_MEMORY_MAP_FAILED: return "VK_ERROR_MEMORY_MAP_FAILED";
    case VK_ERROR_LAYER_NOT_PRESENT: return "VK_ERROR_LAYER_NOT_PRESENT";
    case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
    case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
    case VK_ERROR_INCOMPATIBLE_DRIVER: return "VK_ERROR_INCOMPATIBLE_DRIVER";
    case VK_ERROR_TOO_MANY_OBJECTS: return "VK_ERROR_TOO_MANY_OBJECTS";
    case VK_ERROR_FRAGMENTED_POOL: return "VK_ERROR_FRAGMENTED_POOL";
    case VK_ERROR_OUT_OF_POOL_MEMORY: return "VK_ERROR_OUT_OF_POOL_MEMORY";
    case VK_ERROR_VALIDATION_FAILED: return "VK_ERROR_VALIDATION_FAILED";
    default: return "VK_RESULT_OTHER";
  }
}

namespace {

constexpr const char* kValidationLayer = "VK_LAYER_KHRONOS_validation";

VKAPI_ATTR VkBool32 VKAPI_CALL debug_callback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                              VkDebugUtilsMessageTypeFlagsEXT,
                                              const VkDebugUtilsMessengerCallbackDataEXT* data,
                                              void* user) {
  auto* state = static_cast<ValidationState*>(user);
  const char* text = data && data->pMessage ? data->pMessage : "(no message)";
  const bool is_error = (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0;
  const bool is_warning = (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) != 0;
  if (is_error) state->errors++;
  else if (is_warning) state->warnings++;
  else state->infos++;
  if (is_error || is_warning) {
    std::lock_guard<std::mutex> lock(state->mutex);
    if (state->messages.size() < 64) state->messages.emplace_back(text);
    if (state->echo) std::fprintf(stderr, "[vvl %s] %s\n", is_error ? "ERROR" : "WARNING", text);
  }
  return VK_FALSE;
}

bool env_flag(const char* name, bool fallback) {
  const char* v = std::getenv(name);
  if (!v || !*v) return fallback;
  return std::strcmp(v, "0") != 0;
}

struct Probe {
  VkPhysicalDeviceVulkan11Features f11{};
  VkPhysicalDeviceVulkan12Features f12{};
  VkPhysicalDeviceVulkan13Features f13{};
  VkPhysicalDeviceFeatures2 f2{};
  Probe() {
    f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f11.pNext = &f12;
    f12.pNext = &f13;
    f2.pNext = &f11;
  }
};

DeviceCaps read_caps(VkInstance instance, VkPhysicalDevice pd) {
  DeviceCaps c;
  VkPhysicalDeviceVulkan11Properties p11{};
  VkPhysicalDeviceVulkan12Properties p12{};
  VkPhysicalDeviceVulkan13Properties p13{};
  VkPhysicalDeviceProperties2 p2{};
  p11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;
  p12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES;
  p13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
  p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
  p11.pNext = &p12;
  p12.pNext = &p13;
  p2.pNext = &p11;
  vkGetPhysicalDeviceProperties2(pd, &p2);
  const VkPhysicalDeviceProperties& p = p2.properties;
  const VkPhysicalDeviceLimits& l = p.limits;
  c.device_name = p.deviceName;
  c.driver_name = p12.driverName;
  c.driver_info = p12.driverInfo;
  c.api_version = p.apiVersion;
  c.driver_version = p.driverVersion;
  c.vendor_id = p.vendorID;
  c.device_id = p.deviceID;
  c.type = p.deviceType;
  c.max_storage_buffer_range = l.maxStorageBufferRange;
  c.max_buffer_size = p13.maxBufferSize;
  c.max_memory_allocation_size = p11.maxMemoryAllocationSize;
  c.min_storage_buffer_offset_alignment = l.minStorageBufferOffsetAlignment;
  c.non_coherent_atom_size = l.nonCoherentAtomSize;
  c.max_memory_allocation_count = l.maxMemoryAllocationCount;
  c.max_push_constants_size = l.maxPushConstantsSize;
  c.max_bound_descriptor_sets = l.maxBoundDescriptorSets;
  c.max_per_stage_storage_buffers = l.maxPerStageDescriptorStorageBuffers;
  c.max_descriptor_set_storage_buffers = l.maxDescriptorSetStorageBuffers;
  c.max_compute_shared_memory = l.maxComputeSharedMemorySize;
  c.max_compute_wg_invocations = l.maxComputeWorkGroupInvocations;
  for (int i = 0; i < 3; i++) {
    c.max_compute_wg_size[i] = l.maxComputeWorkGroupSize[i];
    c.max_compute_wg_count[i] = l.maxComputeWorkGroupCount[i];
  }
  c.subgroup_size = p11.subgroupSize;
  c.min_subgroup_size = p13.minSubgroupSize;
  c.max_subgroup_size = p13.maxSubgroupSize;
  c.max_compute_wg_subgroups = p13.maxComputeWorkgroupSubgroups;
  c.subgroup_ops = p11.subgroupSupportedOperations;
  c.subgroup_stages = p11.subgroupSupportedStages;
  c.required_subgroup_size_stages = p13.requiredSubgroupSizeStages;
  c.timestamp_period = l.timestampPeriod;
  c.dot4x8_packed_signed_accelerated = p13.integerDotProduct4x8BitPackedSignedAccelerated == VK_TRUE;
  c.dot4x8_packed_mixed_accelerated = p13.integerDotProduct4x8BitPackedMixedSignednessAccelerated == VK_TRUE;

  Probe f;
  vkGetPhysicalDeviceFeatures2(pd, &f.f2);
  c.shader_int64 = f.f2.features.shaderInt64 == VK_TRUE;
  c.shader_int16 = f.f2.features.shaderInt16 == VK_TRUE;
  c.robust_buffer_access = f.f2.features.robustBufferAccess == VK_TRUE;
  c.shader_integer_dot_product = f.f13.shaderIntegerDotProduct == VK_TRUE;
  c.synchronization2 = f.f13.synchronization2 == VK_TRUE;
  c.subgroup_size_control = f.f13.subgroupSizeControl == VK_TRUE;
  c.compute_full_subgroups = f.f13.computeFullSubgroups == VK_TRUE;
  c.shader_float16 = f.f12.shaderFloat16 == VK_TRUE;
  c.shader_int8 = f.f12.shaderInt8 == VK_TRUE;
  c.storage_buffer_8bit = f.f12.storageBuffer8BitAccess == VK_TRUE;
  c.storage_buffer_16bit = f.f11.storageBuffer16BitAccess == VK_TRUE;
  c.buffer_device_address = f.f12.bufferDeviceAddress == VK_TRUE;

  VkPhysicalDeviceMemoryProperties mp;
  vkGetPhysicalDeviceMemoryProperties(pd, &mp);
  c.memory_types.assign(mp.memoryTypes, mp.memoryTypes + mp.memoryTypeCount);
  c.memory_heaps.assign(mp.memoryHeaps, mp.memoryHeaps + mp.memoryHeapCount);
  c.device_local_heap_bytes = 0;
  for (const auto& h : c.memory_heaps) {
    if (h.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
      c.device_local_heap_bytes = std::max<uint64_t>(c.device_local_heap_bytes, h.size);
    }
  }

  uint32_t n = 0;
  vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, nullptr);
  std::vector<VkExtensionProperties> ext(n);
  vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, ext.data());
  for (const auto& e : ext) c.device_extensions.emplace_back(e.extensionName);
  std::sort(c.device_extensions.begin(), c.device_extensions.end());

  const bool can_wave32 =
      (c.subgroup_size == 32u) ||
      (c.subgroup_size_control &&
       (c.required_subgroup_size_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
       c.min_subgroup_size <= 32u && 32u <= c.max_subgroup_size);
  if ((c.shader_float16 || c.shader_int8) && f.f12.vulkanMemoryModel && can_wave32 &&
      std::binary_search(c.device_extensions.begin(), c.device_extensions.end(),
                         std::string(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME))) {
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrix{};
    matrix.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    VkPhysicalDeviceFeatures2 query{};
    query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    query.pNext = &matrix;
    vkGetPhysicalDeviceFeatures2(pd, &query);
    auto enumerate = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
        vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
    if (matrix.cooperativeMatrix && enumerate) {
      uint32_t count = 0;
      YV_VK(enumerate(pd, &count, nullptr));
      std::vector<VkCooperativeMatrixPropertiesKHR> properties(count);
      for (auto& property : properties) property.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
      YV_VK(enumerate(pd, &count, properties.data()));
      for (const auto& pr : properties) {
        if (pr.MSize == 16 && pr.NSize == 16 && pr.KSize == 16 && pr.scope == VK_SCOPE_SUBGROUP_KHR &&
            c.shader_float16 &&
            pr.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && pr.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
            pr.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && pr.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR) {
          c.cooperative_matrix_16 = true;
        }
      }
      for (const auto& pr : properties) {
        if (pr.MSize == 16 && pr.NSize == 16 && (pr.KSize == 16 || pr.KSize == 32 || pr.KSize == 64) &&
            pr.scope == VK_SCOPE_SUBGROUP_KHR && c.shader_int8 && !pr.saturatingAccumulation &&
            pr.AType == VK_COMPONENT_TYPE_SINT8_KHR && pr.BType == VK_COMPONENT_TYPE_SINT8_KHR &&
            pr.CType == VK_COMPONENT_TYPE_SINT32_KHR && pr.ResultType == VK_COMPONENT_TYPE_SINT32_KHR) {
          c.cooperative_matrix_i8_k = std::max(c.cooperative_matrix_i8_k, pr.KSize);
        }
      }
    }
  }
  return c;
}

std::string missing_features(const DeviceCaps& c) {
  std::string m;
  if (!c.shader_int64) m += "shaderInt64 ";
  if (!c.shader_integer_dot_product) m += "shaderIntegerDotProduct ";
  return m;
}

}  // namespace

bool Context::validation_layer_available() {
  uint32_t n_layers = 0;
  if (vkEnumerateInstanceLayerProperties(&n_layers, nullptr) != VK_SUCCESS) return false;
  std::vector<VkLayerProperties> layers(n_layers);
  if (vkEnumerateInstanceLayerProperties(&n_layers, layers.data()) != VK_SUCCESS) return false;
  for (const auto& l : layers) {
    if (!std::strcmp(l.layerName, kValidationLayer)) return true;
  }
  return false;
}

std::unique_ptr<Context> Context::create(const ContextOptions& opt) {
  std::unique_ptr<Context> ctx(new Context());
  try {
    ctx->init(opt);
  } catch (...) {
    ctx.reset();
    throw;
  }
  return ctx;
}

void Context::init(const ContextOptions& opt) {
  const bool want_validation = opt.validation >= 0 ? opt.validation != 0 : env_flag("YSKN_VK_VALIDATION", false);

  uint32_t n_layers = 0;
  vkEnumerateInstanceLayerProperties(&n_layers, nullptr);
  std::vector<VkLayerProperties> layers(n_layers);
  vkEnumerateInstanceLayerProperties(&n_layers, layers.data());
  bool have_validation_layer = false;
  for (const auto& l : layers) {
    caps_.instance_layers.emplace_back(l.layerName);
    if (!std::strcmp(l.layerName, kValidationLayer)) have_validation_layer = true;
  }
  if (want_validation && !have_validation_layer) {
    throw VkError(std::string("validation requested but ") + kValidationLayer +
                  " is not installed (set VK_LAYER_PATH to a directory with its manifest)");
  }

  uint32_t n_inst_ext = 0;
  vkEnumerateInstanceExtensionProperties(nullptr, &n_inst_ext, nullptr);
  std::vector<VkExtensionProperties> inst_ext(n_inst_ext);
  vkEnumerateInstanceExtensionProperties(nullptr, &n_inst_ext, inst_ext.data());
  if (want_validation) {
    uint32_t n_validation_ext = 0;
    YV_VK(vkEnumerateInstanceExtensionProperties(kValidationLayer, &n_validation_ext, nullptr));
    std::vector<VkExtensionProperties> validation_ext(n_validation_ext);
    YV_VK(vkEnumerateInstanceExtensionProperties(kValidationLayer, &n_validation_ext, validation_ext.data()));
    inst_ext.insert(inst_ext.end(), validation_ext.begin(), validation_ext.begin() + n_validation_ext);
  }
  auto has_inst_ext = [&](const char* name) {
    return std::any_of(inst_ext.begin(), inst_ext.end(),
                       [&](const VkExtensionProperties& e) { return !std::strcmp(e.extensionName, name); });
  };
  vkEnumerateInstanceVersion(&caps_.instance_version);

  VkApplicationInfo app{};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "yskn_qwen4_vk";
  app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici{};
  ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ici.pApplicationInfo = &app;
  std::vector<const char*> enabled_ext;
  if (has_inst_ext(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
    enabled_ext.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
    ici.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
  }
  const char* enabled_layers[] = {kValidationLayer};
  VkBool32 setting_on = VK_TRUE;
  VkLayerSettingEXT layer_settings[] = {
      {kValidationLayer, "validate_sync", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &setting_on},
      {kValidationLayer, "syncval_shader_accesses_heuristic", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &setting_on},
  };
  VkLayerSettingsCreateInfoEXT lsci{};
  lsci.sType = VK_STRUCTURE_TYPE_LAYER_SETTINGS_CREATE_INFO_EXT;
  lsci.settingCount = 2;
  lsci.pSettings = layer_settings;
  if (want_validation) {
    enabled_ext.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    ici.enabledLayerCount = 1;
    ici.ppEnabledLayerNames = enabled_layers;
    if (has_inst_ext(VK_EXT_LAYER_SETTINGS_EXTENSION_NAME)) {
      enabled_ext.push_back(VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);
      ici.pNext = &lsci;
    } else {
      throw VkError(std::string("validation requested but ") + VK_EXT_LAYER_SETTINGS_EXTENSION_NAME +
                    " is unavailable, so synchronization validation cannot be configured");
    }
    validation_ = std::make_unique<ValidationState>();
    validation_->echo = opt.echo_validation;
  }
  ici.enabledExtensionCount = static_cast<uint32_t>(enabled_ext.size());
  ici.ppEnabledExtensionNames = enabled_ext.data();
  YV_VK(vkCreateInstance(&ici, nullptr, &instance_));

  if (want_validation) {
    auto create = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
        vkGetInstanceProcAddr(instance_, "vkCreateDebugUtilsMessengerEXT"));
    if (!create) throw VkError("vkCreateDebugUtilsMessengerEXT is unavailable although validation is enabled");
    VkDebugUtilsMessengerCreateInfoEXT mci{};
    mci.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
    mci.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT |
                          VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                          VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT;
    mci.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                      VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                      VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    mci.pfnUserCallback = debug_callback;
    mci.pUserData = validation_.get();
    YV_VK(create(instance_, &mci, nullptr, &messenger_));
  }

  uint32_t n_pd = 0;
  YV_VK(vkEnumeratePhysicalDevices(instance_, &n_pd, nullptr));
  if (n_pd == 0) throw VkError("no Vulkan physical device");
  std::vector<VkPhysicalDevice> pds(n_pd);
  YV_VK(vkEnumeratePhysicalDevices(instance_, &n_pd, pds.data()));

  int wanted = opt.device_index;
  if (wanted < 0) {
    const char* e = std::getenv("YSKN_VK_DEVICE");
    if (e && *e) wanted = std::atoi(e);
  }
  int chosen = -1;
  std::string rejected;
  if (wanted >= 0) {
    if (static_cast<uint32_t>(wanted) >= n_pd) throw VkError("YSKN_VK_DEVICE index out of range");
    const DeviceCaps c = read_caps(instance_, pds[wanted]);
    const std::string m = missing_features(c);
    if (!m.empty()) throw VkError("device " + c.device_name + " lacks required feature(s): " + m);
    chosen = wanted;
  } else {
    for (int pass = 0; pass < 2 && chosen < 0; pass++) {
      for (uint32_t i = 0; i < n_pd; i++) {
        const DeviceCaps c = read_caps(instance_, pds[i]);
        const std::string m = missing_features(c);
        if (!m.empty()) {
          if (pass == 0) rejected += c.device_name + " lacks " + m + "; ";
          continue;
        }
        if (pass == 0 && c.type == VK_PHYSICAL_DEVICE_TYPE_CPU) continue;
        chosen = static_cast<int>(i);
        break;
      }
    }
    if (chosen < 0) throw VkError("no Vulkan device with the required features: " + rejected);
  }
  phys_ = pds[chosen];
  const uint32_t instance_version = caps_.instance_version;
  const std::vector<std::string> instance_layers = caps_.instance_layers;
  caps_ = read_caps(instance_, phys_);
  caps_.instance_version = instance_version;
  caps_.instance_layers = instance_layers;

  uint32_t n_qf = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(phys_, &n_qf, nullptr);
  std::vector<VkQueueFamilyProperties> qfs(n_qf);
  vkGetPhysicalDeviceQueueFamilyProperties(phys_, &n_qf, qfs.data());
  uint32_t qf = n_qf;
  for (uint32_t i = 0; i < n_qf; i++) {
    if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
      qf = i;
      break;
    }
  }
  if (qf == n_qf) throw VkError("no queue family with compute support");
  queue_family_ = qf;
  caps_.timestamp_valid_bits = qfs[qf].timestampValidBits;

  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci{};
  qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  qci.queueFamilyIndex = qf;
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;

  VkPhysicalDeviceVulkan13Features f13{};
  f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
  f13.shaderIntegerDotProduct = VK_TRUE;
  f13.synchronization2 = caps_.synchronization2 ? VK_TRUE : VK_FALSE;
  f13.subgroupSizeControl = caps_.subgroup_size_control ? VK_TRUE : VK_FALSE;
  f13.computeFullSubgroups = caps_.compute_full_subgroups ? VK_TRUE : VK_FALSE;

  VkPhysicalDeviceVulkan12Features f12{};
  f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
  f12.shaderFloat16 = caps_.shader_float16 ? VK_TRUE : VK_FALSE;
  f12.shaderInt8 = caps_.shader_int8 ? VK_TRUE : VK_FALSE;
  f12.storageBuffer8BitAccess = caps_.storage_buffer_8bit ? VK_TRUE : VK_FALSE;
  const bool cooperative = caps_.cooperative_matrix_16 || caps_.cooperative_matrix_i8_k;
  f12.vulkanMemoryModel = cooperative ? VK_TRUE : VK_FALSE;
  f12.pNext = &f13;

  VkPhysicalDeviceVulkan11Features f11{};
  f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
  f11.storageBuffer16BitAccess = caps_.storage_buffer_16bit ? VK_TRUE : VK_FALSE;
  f11.pNext = &f12;

  VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrix{};
  matrix.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
  matrix.cooperativeMatrix = cooperative ? VK_TRUE : VK_FALSE;
  if (cooperative) f13.pNext = &matrix;

  VkPhysicalDeviceFeatures2 f2{};
  f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  f2.features.shaderInt64 = VK_TRUE;
  f2.features.shaderInt16 = caps_.shader_int16 ? VK_TRUE : VK_FALSE;
  f2.pNext = &f11;

  std::vector<const char*> dev_ext;
  if (cooperative) dev_ext.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
  if (std::binary_search(caps_.device_extensions.begin(), caps_.device_extensions.end(),
                         std::string("VK_KHR_portability_subset"))) {
    dev_ext.push_back("VK_KHR_portability_subset");
  }
  VkDeviceCreateInfo dci{};
  dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  dci.pNext = &f2;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = static_cast<uint32_t>(dev_ext.size());
  dci.ppEnabledExtensionNames = dev_ext.data();
  YV_VK(vkCreateDevice(phys_, &dci, nullptr, &device_));
  vkGetDeviceQueue(device_, queue_family_, 0, &queue_);
  use_dot4x8_ = !env_flag("YSKN_VK_NO_DOT4X8", false);
}

Context::~Context() {
  if (device_) {
    vkDeviceWaitIdle(device_);
    vkDestroyDevice(device_, nullptr);
  }
  if (messenger_) {
    auto destroy = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
        vkGetInstanceProcAddr(instance_, "vkDestroyDebugUtilsMessengerEXT"));
    if (destroy) destroy(instance_, messenger_, nullptr);
  }
  if (instance_) vkDestroyInstance(instance_, nullptr);
}

void Context::wait_idle() const { YV_VK(vkDeviceWaitIdle(device_)); }

std::vector<std::string> Context::validation_messages() const {
  if (!validation_) return {};
  std::lock_guard<std::mutex> lock(validation_->mutex);
  return validation_->messages;
}

bool Context::memory_type_host_visible(uint32_t index) const {
  return (caps_.memory_types.at(index).propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
}

bool Context::memory_type_coherent(uint32_t index) const {
  return (caps_.memory_types.at(index).propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
}

bool Context::is_unified_memory() const {
  const uint32_t idx = memory_type_for(UINT32_MAX, MemKind::Device);
  if (idx == UINT32_MAX) return false;
  const VkMemoryPropertyFlags f = caps_.memory_types[idx].propertyFlags;
  return (f & (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
         (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
}

uint32_t Context::memory_type_for(uint32_t type_bits, MemKind kind) const {
  const VkMemoryPropertyFlags dl = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  const VkMemoryPropertyFlags hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
  const VkMemoryPropertyFlags hc = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  const VkMemoryPropertyFlags hca = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
  uint32_t best = UINT32_MAX;
  int best_score = -1000;
  for (uint32_t i = 0; i < caps_.memory_types.size(); i++) {
    if (!(type_bits & (1u << i))) continue;
    const VkMemoryPropertyFlags f = caps_.memory_types[i].propertyFlags;
    if (f & VK_MEMORY_PROPERTY_PROTECTED_BIT) continue;
    int score = 0;
    switch (kind) {
      case MemKind::Device:
        score = ((f & dl) ? 4 : 0) - ((f & hv) ? 2 : 0);
        break;
      case MemKind::Upload:
        if (!(f & hv)) continue;
        score = ((f & hc) ? 4 : 0) - ((f & hca) ? 1 : 0);
        break;
      case MemKind::Readback:
        if (!(f & hv)) continue;
        score = ((f & hca) ? 4 : 0) + ((f & hc) ? 2 : 0);
        break;
      case MemKind::HostCoherent:
        if (!(f & hv)) continue;
        score = ((f & hc) ? 8 : 0) + ((f & dl) ? 4 : 0) + ((f & hca) ? 2 : 0);
        break;
    }
    if (score > best_score) {
      best_score = score;
      best = i;
    }
  }
  return best;
}

namespace {
std::string flags_text(VkMemoryPropertyFlags f) {
  std::string s;
  if (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) s += "DEVICE_LOCAL|";
  if (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) s += "HOST_VISIBLE|";
  if (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) s += "HOST_COHERENT|";
  if (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) s += "HOST_CACHED|";
  if (f & VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT) s += "LAZILY_ALLOCATED|";
  if (s.empty()) return "0";
  s.pop_back();
  return s;
}
}  // namespace

std::string Context::describe() const {
  const DeviceCaps& c = caps_;
  std::ostringstream o;
  auto ver = [](uint32_t v) {
    char b[48];
    std::snprintf(b, sizeof b, "%u.%u.%u", VK_API_VERSION_MAJOR(v), VK_API_VERSION_MINOR(v), VK_API_VERSION_PATCH(v));
    return std::string(b);
  };
  o << "device.name = " << c.device_name << "\n";
  o << "device.type = " << static_cast<int>(c.type) << " (1=integrated 2=discrete 4=cpu)\n";
  o << "device.vendor_id = 0x" << std::hex << c.vendor_id << " device_id = 0x" << c.device_id << std::dec << "\n";
  o << "driver.name = " << c.driver_name << " info = " << c.driver_info << " version = " << c.driver_version << "\n";
  o << "vulkan.instance = " << ver(c.instance_version) << " device_api = " << ver(c.api_version) << "\n";
  o << "validation.active = " << (validation_ ? "yes" : "no") << "\n";
  o << "feature.shaderInt64 = " << c.shader_int64 << " (required, enabled)\n";
  o << "feature.shaderIntegerDotProduct = " << c.shader_integer_dot_product << " (required, enabled)\n";
  o << "feature.synchronization2 = " << c.synchronization2 << " subgroupSizeControl = " << c.subgroup_size_control << "\n";
  o << "feature.dot4x8_packed_signed_accelerated = " << c.dot4x8_packed_signed_accelerated << "\n";
  o << "feature.dot4x8_packed_mixed_accelerated = " << c.dot4x8_packed_mixed_accelerated << "\n";
  o << "runtime.use_dot4x8 = " << use_dot4x8_ << "\n";
  o << "feature.cooperativeMatrix16 = " << c.cooperative_matrix_16 << "\n";
  o << "feature.cooperativeMatrixInt8K = " << c.cooperative_matrix_i8_k << "\n";
  o << "feature.shaderFloat16 = " << c.shader_float16 << " shaderInt8 = " << c.shader_int8
    << " shaderInt16 = " << c.shader_int16 << "\n";
  o << "feature.storageBuffer8bit = " << c.storage_buffer_8bit
    << " storageBuffer16bit = " << c.storage_buffer_16bit
    << " unifiedMemory = " << is_unified_memory() << "\n";
  o << "limit.maxStorageBufferRange = " << c.max_storage_buffer_range << "\n";
  o << "limit.maxBufferSize = " << c.max_buffer_size << "\n";
  o << "limit.maxMemoryAllocationSize = " << c.max_memory_allocation_size << "\n";
  o << "limit.maxMemoryAllocationCount = " << c.max_memory_allocation_count << "\n";
  o << "limit.minStorageBufferOffsetAlignment = " << c.min_storage_buffer_offset_alignment << "\n";
  o << "limit.nonCoherentAtomSize = " << c.non_coherent_atom_size << "\n";
  o << "limit.maxPushConstantsSize = " << c.max_push_constants_size << "\n";
  o << "limit.maxBoundDescriptorSets = " << c.max_bound_descriptor_sets << "\n";
  o << "limit.maxPerStageDescriptorStorageBuffers = " << c.max_per_stage_storage_buffers << "\n";
  o << "limit.maxDescriptorSetStorageBuffers = " << c.max_descriptor_set_storage_buffers << "\n";
  o << "limit.maxComputeSharedMemorySize = " << c.max_compute_shared_memory << "\n";
  o << "limit.maxComputeWorkGroupInvocations = " << c.max_compute_wg_invocations << "\n";
  o << "limit.maxComputeWorkGroupSize = " << c.max_compute_wg_size[0] << " " << c.max_compute_wg_size[1] << " "
    << c.max_compute_wg_size[2] << "\n";
  o << "limit.maxComputeWorkGroupCount = " << c.max_compute_wg_count[0] << " " << c.max_compute_wg_count[1] << " "
    << c.max_compute_wg_count[2] << "\n";
  o << "limit.subgroupSize = " << c.subgroup_size << " min = " << c.min_subgroup_size
    << " max = " << c.max_subgroup_size << " ops = 0x" << std::hex << c.subgroup_ops
    << " stages = 0x" << c.subgroup_stages << std::dec << "\n";
  o << "limit.timestampPeriod = " << c.timestamp_period << " valid_bits = " << c.timestamp_valid_bits << "\n";
  o << "queue.family = " << queue_family_ << "\n";
  for (size_t i = 0; i < c.memory_heaps.size(); i++) {
    o << "memory.heap[" << i << "] = " << c.memory_heaps[i].size << " bytes flags = 0x" << std::hex
      << c.memory_heaps[i].flags << std::dec << "\n";
  }
  for (size_t i = 0; i < c.memory_types.size(); i++) {
    o << "memory.type[" << i << "] = heap " << c.memory_types[i].heapIndex << " "
      << flags_text(c.memory_types[i].propertyFlags) << "\n";
  }
  o << "memory.type.device = " << memory_type_for(UINT32_MAX, MemKind::Device)
    << " upload = " << memory_type_for(UINT32_MAX, MemKind::Upload)
    << " readback = " << memory_type_for(UINT32_MAX, MemKind::Readback)
    << " host_coherent = " << memory_type_for(UINT32_MAX, MemKind::HostCoherent) << "\n";
  o << "extensions.count = " << c.device_extensions.size() << "\n";
  return o.str();
}

}  // namespace yskn_vk::rt
