// Restore the CPU experts to router order before the usual CUDA MoE sum.
#include <cuda_runtime.h>
#include "bell.cuh"

#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {
__global__ void scatter_iq_kernel(const ExpertBell* bell, const uint32_t* seq, const float* cpu,
                                  const int32_t* ids, float* down, int dim, int used) {
    const uint32_t s = seq[1];
    if (!s) return;
    if (threadIdx.x == 0) bell_wait(bell, s);
    __syncthreads();
    __threadfence_system();

    // A single bell lists each missed (row, expert) once, in CPU job order.
    // The slot table can change between calls, so remap on every graph replay.
    __shared__ int dst[kBellJobs];
    const int jobs = bell->n;
    if (threadIdx.x < jobs) {
        const int j = threadIdx.x, first = bell->row[j] * used, expert = bell->e[j];
        int slot = -1;
        for (int k = 0; k < used; ++k)
            if (ids[first + k] == expert) slot = first + k;
        dst[j] = slot;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < jobs * dim; i += blockDim.x) {
        const int j = i / dim;
        if (dst[j] >= 0) down[dst[j] * dim + i % dim] = *(volatile const float*)(cpu + i);
    }
}
}  // namespace

void scatter_iq(const ExpertBell* bell, const uint32_t* seq, const float* cpu,
                const int32_t* ids, float* down, int dim, int used, void* stream) {
    scatter_iq_kernel<<<1, 512, 0, static_cast<cudaStream_t>(stream)>>>(bell, seq, cpu, ids, down, dim, used);
    if (const auto err = cudaGetLastError(); err != cudaSuccess)
        throw std::runtime_error(std::string("scatter_iq: ") + cudaGetErrorString(err));
}
}  // namespace strata::poly
