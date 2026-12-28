// R2 resident expert activation. Keep the existing FP32 projection,
// clipping, addition, division and multiplication boundaries. A one-ulp
// change at a block maximum can change the Q8_K scale for all 256 values.
#include <cuda_runtime.h>

namespace strata::poly {
namespace {
__global__ void r2_swiglu_rows(const float* gate_up, float* out, int n, float limit) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const int row = int(blockIdx.y);
    const auto* src = gate_up + row * 2 * n;
    const float g = fminf(src[i], limit);
    const float u = fminf(fmaxf(src[n+i], -limit), limit);
    // Round exp to float before adding the unit offset, as on the host.
    const float ex = __double2float_rn(exp(-double(g)));
    out[row*n+i] = __fmul_rn(__fdiv_rn(g,__fadd_rn(1.f,ex)),u);
}
}  // namespace

void ds41_r2_swiglu(const float* gate_up, float* out, int n, int rows, float limit, void* stream) {
    r2_swiglu_rows<<<dim3((n+255)/256, rows),256,0,static_cast<cudaStream_t>(stream)>>>(gate_up,out,n,limit);
}
}  // namespace strata::poly
