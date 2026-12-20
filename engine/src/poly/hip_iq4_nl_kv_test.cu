// Compare packed KV and expanded attention inputs with a scalar search.
#include "hip_iq4_nl_kv.cuh"
#include <cmath>
#include <cstdio>
#include <vector>

using namespace strata::poly;

static void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
template<class T> static T* device(size_t n) {
    T* ptr = nullptr;
    check(hipMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)));
    return ptr;
}

int main() {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || !devices) return 77;
    constexpr int width = 768, rows = 11, n = rows * width, pad = width / 32;
    const int level[] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    std::vector<float> x(n);
    for (int i = 32; i < n; ++i) x[i] = float((i * 379 + i / 3) % 509 - 254) / 32;
    x[32] = 12; x[33] = -12;
    float* input = device<float>(n);
    auto* packed = device<block_q4_0>(n / 32 + pad);
    auto* codes = device<int8_t>(n + width);
    auto* scales = device<uint16_t>(n / 32 + pad);
    auto* at = device<long long>(1);
    const long long pos = 1;
    check(hipMemcpy(input, x.data(), n * sizeof(float), hipMemcpyHostToDevice));
    check(hipMemcpy(at, &pos, sizeof(pos), hipMemcpyHostToDevice));
    for (int mode = 0; mode < 3; ++mode) {
        check(hipMemset(codes, 0, n + width));
        check(hipMemset(scales, 0, (n / 32 + pad) * sizeof(uint16_t)));
        hip_iq4_nl_kv(mode == 2 ? nullptr : input, packed, codes, scales, width, rows,
                      mode == 1 ? 0 : pos, mode == 1 ? at : nullptr, nullptr);
        check(hipDeviceSynchronize());
        std::vector<block_q4_0> b(n / 32);
        std::vector<int8_t> c(n);
        std::vector<uint16_t> s(n / 32);
        check(hipMemcpy(b.data(), packed + pad, b.size() * sizeof(b[0]), hipMemcpyDeviceToHost));
        check(hipMemcpy(c.data(), codes + width, n, hipMemcpyDeviceToHost));
        check(hipMemcpy(s.data(), scales + pad, s.size() * 2, hipMemcpyDeviceToHost));
        for (int i = 0; i < n / 32; ++i) {
            const float* row = x.data() + 32 * i;
            float peak = 0;
            for (int j = 0; j < 32; ++j)
                if (fabsf(row[j]) > fabsf(peak)) peak = row[j];
            const float inv = peak ? 1.f / (peak / -127.f) : 0;
            double num = 0, den = 0;
            for (int j = 0; j < 32; ++j) {
                const float value = row[j] * inv;
                int best = 0;
                for (int k = 1; k < 16; ++k)
                    if (fabsf(value - level[k]) <= fabsf(value - level[best])) best = k;
                const int nibble = (b[i].qs[j % 16] >> (j < 16 ? 0 : 4)) & 15;
                if (best != nibble || c[32 * i + j] != level[best]) return 1;
                const double w = double(row[j]) * row[j], v = level[best];
                num += w * v * row[j];
                den += w * v * v;
            }
            const double ref = den ? num / den : 0;
            if (s[i] != b[i].d || std::abs(float(__ushort_as_half(s[i])) - ref) > 0.00051 * std::abs(ref))
                return 2;
        }
    }
    check(hipFree(at)); check(hipFree(input)); check(hipFree(packed)); check(hipFree(codes)); check(hipFree(scales));
    std::printf("IQ4_NL KV: %d values, host and device offsets and packed restore OK\n", n);
}
