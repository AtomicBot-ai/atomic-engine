#pragma once

#include <vulkan/vulkan_core.h>

// Only the core Vulkan 1.2 feature is enabled for Android Qwen4.
static inline PFN_vkGetBufferDeviceAddress ggml_vk_android_address_proc(VkDevice                device,
                                                                        uint32_t                api_version,
                                                                        bool                    enabled,
                                                                        PFN_vkGetDeviceProcAddr resolve) {
    if (!enabled || api_version < VK_API_VERSION_1_2) {
        return nullptr;
    }
    return reinterpret_cast<PFN_vkGetBufferDeviceAddress>(resolve(device, "vkGetBufferDeviceAddress"));
}
