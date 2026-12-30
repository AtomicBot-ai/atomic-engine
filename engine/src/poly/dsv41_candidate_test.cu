// CUDA regression for L20 selection and the later layers' gather. No model needed.
#include "dsv41_kernels.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t count) { check(cudaMalloc(&p, sizeof(T) * count)); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

// Use the word offset itself as a fingerprint. The first quarter of the
// same allocation can represent 128-wide keys instead of 512-wide KV.
__global__ void stamp(uint32_t* words, int size) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x)
        words[i] = i;
}

void run(int stride, int pos, int rows) {
    constexpr int blocks = 2048, width = 8 * blocks, top = 512;
    Buffer<float> scores(size_t(stride) * rows), maxima(size_t((stride + 7) / 8) * rows);
    Buffer<int32_t> picks(rows * blocks), sel(rows * top), slots(rows * top);
    Buffer<uint16_t> kv(size_t(stride) * 512), keys(rows * width * 128), stage(rows * top * 512);
    stamp<<<4096, 256>>>(reinterpret_cast<uint32_t*>(kv.p), stride * 256);
    check(cudaGetLastError());
    // Equal scores keep the lowest 2047 blocks and the pinned final block.
    check(cudaMemset(scores.p, 0, size_t(stride) * rows * sizeof(float)));
    check(cudaMemset(picks.p, 0xff, rows * blocks * sizeof(int32_t)));
    check(cudaMemset(keys.p, 0xff, rows * width * 128 * sizeof(uint16_t)));
    strata::poly::dsv41_candidates(scores.p, stride, maxima.p, picks.p, kv.p, keys.p, pos, rows, nullptr);
    std::vector<int32_t> ids(rows * top), chosen(rows * blocks);
    check(cudaMemcpy(chosen.data(), picks.p, chosen.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    std::vector<uint32_t> tail(8 * 64);
    for (int t = 0; t < rows; ++t) {
        const int end = pos + t + 1, last = (end - 1) / 8;
        const int count = end <= width ? end : width - 8 + (end - last * 8);
        for (int i = 0; i < top; ++i) ids[t * top + i] = count - top + i;
        for (int b = 0; b < blocks; ++b) {
            const int want = end <= width ? -1 : b == blocks - 1 ? last : b;
            if (chosen[t * blocks + b] != want) throw std::runtime_error("wrong candidate block");
        }
        check(cudaMemcpy(tail.data(), keys.p + (t * width + width - 8) * 128,
                         tail.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (int i = 0; i < 8 * 64; ++i) {
            const int word = last * 8 * 64 + i;
            const uint32_t want = end > width && word < end * 64 ? uint32_t(word) : UINT32_MAX;
            if (tail[i] != want) throw std::runtime_error("wrong compacted tail");
        }
    }
    check(cudaMemcpy(sel.p, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    strata::poly::dsv41_stage(kv.p, sel.p, picks.p, stage.p, slots.p, 1, pos, rows, nullptr);
    std::vector<uint32_t> out(rows * top * 256);
    check(cudaMemcpy(out.data(), stage.p, out.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    for (int t = 0; t < rows; ++t) {
        const int end = pos + t + 1;
        for (int i = 0; i < top; ++i) {
            int row = ids[t * top + i];
            if (end > width && row >= width - 8) row = ((end - 1) / 8) * 8 + row % 8;
            for (int j = 0; j < 256; ++j)
                if (out[(t * top + i) * 256 + j] != uint32_t(row * 256 + j))
                    throw std::runtime_error("wrong selected KV row");
        }
    }
    std::printf("DS41 candidates context=%d pos=%d rows=%d passed\n", stride, pos, rows);
}
}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    run(16385, 16379, 6);
    run(32769, 16353, 64);
    run(65536, 65530, 6);
    run(1048576, 1048570, 6);
}
