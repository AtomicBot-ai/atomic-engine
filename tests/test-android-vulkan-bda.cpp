// c++ -std=c++17 -I"$VULKAN_HEADERS" tests/test-android-vulkan-bda.cpp -o /tmp/test-bda && /tmp/test-bda
#include "../ggml/src/ggml-vulkan/ggml-vulkan-android-bda.h"

#include <cstring>

static const auto supported = reinterpret_cast<VkDevice>(1);
static const auto missing   = reinterpret_cast<VkDevice>(2);

static VKAPI_ATTR VkDeviceAddress VKAPI_CALL address(VkDevice, const VkBufferDeviceAddressInfo *) {
    return 0x12340000;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL resolve(VkDevice device, const char * name) {
    if (device == supported && std::strcmp(name, "vkGetBufferDeviceAddress") == 0) {
        return reinterpret_cast<PFN_vkVoidFunction>(address);
    }
    return nullptr;
}

int main() {
    // The feature bit alone does not guarantee a callable entry on every device.
    const auto proc = ggml_vk_android_address_proc(supported, VK_API_VERSION_1_2, true, resolve);
    return proc != address || ggml_vk_android_address_proc(missing, VK_API_VERSION_1_3, true, resolve) ||
           ggml_vk_android_address_proc(supported, VK_API_VERSION_1_1, true, resolve) ||
           ggml_vk_android_address_proc(supported, VK_API_VERSION_1_2, false, resolve);
}
