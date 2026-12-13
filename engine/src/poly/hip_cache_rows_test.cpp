// Host geometry and error forwarding for PolyStrata #554. No HIP device required.
#include "hip_cache_rows.hpp"
#include <cstdio>

using strata::poly::hip_cache_rows;

static bool check(size_t width, size_t host_pitch, size_t device_pitch, size_t rows, size_t budget) {
    // No spare bytes after the last row, including when a chunk ends mid-pitch.
    std::vector<uint8_t> host((rows - 1) * host_pitch + width, 0xcc);
    std::vector<uint8_t> device((rows - 1) * device_pitch + width, 0xab);
    auto restored = host;
    auto expected = device;
    for (size_t r = 0; r < rows; ++r)
        for (size_t i = 0; i < width; ++i)
            host[r * host_pitch + i] = expected[r * device_pitch + i] = uint8_t(r * 131 + i * 17 + 5);
    auto copy = [](void* d, const void* s, size_t n) {
        std::memcpy(d, s, n);
        return 0;
    };
    if (hip_cache_rows(device.data(), device_pitch, host.data(), host_pitch, width, rows, false, copy, budget)
        || device != expected) return false;
    return !hip_cache_rows(restored.data(), host_pitch, device.data(), device_pitch, width, rows, true, copy, budget)
        && restored == host;
}

int main() {
    if (!check(512, 2048, 512, 1074, 65536) || !check(34, 34, 102, 17, 510) ||
        !check(34, 51, 102, 5, 16) || !check(32, 32, 32, 4, 64)) return 1;
    int calls = 0;
    auto fail = [&](void*, const void*, size_t) { ++calls; return 42; };
    uint8_t bytes[8] = {};
    if (hip_cache_rows(bytes, 2, bytes, 1, 1, 0, true, fail) || calls) return 2;
    if (hip_cache_rows(bytes, 2, bytes, 1, 1, 4, true, fail) != 42 || calls != 1) return 3;
    if (hip_cache_rows(bytes, 2, bytes, 1, 1, 4, false, fail) != 42 || calls != 2) return 4;
    std::puts("PASS HIP cache row layout, padding, final spans and errors (host only)");
}
