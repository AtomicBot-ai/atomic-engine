// Standalone CUDA check. Link like far_cache_plan_test.cu, in place of main.cpp.o.
#include "strata/poly/far_cache.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace strata::poly;

namespace {
constexpr int kMost = 128;
constexpr int kElements = 4 * 16 * 128 + 17;  // One unrolled compact pass plus a partial warp.
constexpr size_t kBytes = kElements * sizeof(uint4);
constexpr int kGuard = 0xa5;
constexpr const char* kModes[] = {"regular", "compact", "split", "compact without stats"};
constexpr int kSlots = 4 * kMost;

struct Slot {
    uint4 before, data[kElements], after;
};

void check(cudaError_t status, const char* call, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "far_direct_pull line %d: %s: %s\n", line, call, cudaGetErrorString(status));
        std::exit(1);
    }
}
#define CUDA_CHECK(call) check((call), #call, __LINE__)
}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    uint4 *host, *mapped;
    CUDA_CHECK(cudaHostAlloc(&host, kMost * kBytes, cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&mapped, host, 0));
    for (unsigned i = 0; i < kMost * kElements; ++i)
        host[i] = make_uint4(i, ~i, i ^ 0x12345678u, i + 37);

    Slot* output;
    FarFetch* fetch;
    int* count;
    FarPullStats* stats;
    FarPullStats actual[3];
    FarFetch plan[kSlots];
    CUDA_CHECK(cudaMalloc(&output, kSlots * sizeof(Slot)));
    CUDA_CHECK(cudaMalloc(&fetch, sizeof(plan)));
    CUDA_CHECK(cudaMalloc(&count, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&stats, sizeof(actual)));
    // Reverse the sources so a copy assuming consecutive expert addresses fails.
    for (int j = 0; j < kSlots; ++j)
        plan[j] = {mapped + (kMost - 1 - j % kMost) * kElements, output[j].data};
    CUDA_CHECK(cudaMemcpyAsync(fetch, plan, sizeof(plan), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemsetAsync(count, 0, sizeof(int), stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    far_direct_pull(fetch, count, kMost, kBytes, stream, false, stats);
    far_direct_pull(fetch + kMost, count, kMost, kBytes, stream, true, stats + 1);
    constexpr size_t prefix = (kElements * 2 / 3) * sizeof(uint4);
    far_direct_pull(fetch + 2 * kMost, count, kMost, prefix, stream, true, stats + 2);
    far_direct_pull(fetch + 2 * kMost, count, kMost, kBytes - prefix, stream, true, stats + 2, prefix);
    far_direct_pull(fetch + 3 * kMost, count, kMost, kBytes, stream, true, nullptr);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));

    std::vector<Slot> result(kSlots);
    for (int n : {0, 1, 7, kMost, 0}) {
        CUDA_CHECK(cudaMemcpyAsync(count, &n, sizeof(n), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemsetAsync(output, kGuard, kSlots * sizeof(Slot), stream));
        CUDA_CHECK(cudaMemsetAsync(stats, 0, sizeof(actual), stream));
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaMemcpyAsync(result.data(), output, kSlots * sizeof(Slot), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(actual, stats, sizeof(actual), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        for (int m = 0; m < 3; ++m) {
            const auto& s = actual[m];
            if (s.calls != 1 || s.empty != (n == 0) || s.experts != uint64_t(n) || s.bytes != n * kBytes) {
                std::fprintf(stderr, "%s count=%d: calls=%llu empty=%llu experts=%llu bytes=%llu\n",
                             kModes[m], n, (unsigned long long)s.calls, (unsigned long long)s.empty,
                             (unsigned long long)s.experts, (unsigned long long)s.bytes);
                return 1;
            }
        }
        // Compare both guards and the entire payload, including every inactive slot.
        Slot expected;
        for (int i = 0; i < kMost; ++i) {
            std::memset(&expected, kGuard, sizeof(expected));
            if (i < n) std::memcpy(expected.data, host + (kMost - 1 - i) * kElements, kBytes);
            for (int m = 0; m < 4; ++m) {
                if (std::memcmp(&result[m * kMost + i], &expected, sizeof(expected))) {
                    std::fprintf(stderr, "%s count=%d: data or guard mismatch at slot %d\n", kModes[m], n, i);
                    return 1;
                }
            }
        }
    }
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaFree(stats));
    CUDA_CHECK(cudaFree(count));
    CUDA_CHECK(cudaFree(fetch));
    CUDA_CHECK(cudaFree(output));
    CUDA_CHECK(cudaFreeHost(host));
    CUDA_CHECK(cudaStreamDestroy(stream));
    std::puts("far_direct_pull OK");
}
