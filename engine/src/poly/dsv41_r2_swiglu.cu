// R2 resident expert activation. Keep the existing FP32 projection,
// clipping, addition, division and multiplication boundaries. A one-ulp
// change at a block maximum can change the Q8_K scale for all 256 values.
#include "dsv41_kernels.hpp"
#include <cuda_runtime.h>

namespace strata::poly {
namespace {
#ifdef __linux__
// Match the 32-entry single-precision exp used by the measured Linux host.
// CUDA adaptation of math/expf.c and math/exp2f_data.c (MIT)
// https://github.com/ARM-software/optimized-routines/tree/v23.01/math
// Copyright (c) 2017-2019, Arm Limited.
/*
Copyright (c) 1999-2022, Arm Limited.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
__device__ __constant__ unsigned long long exp_scale[32] = {
    0x3ff0000000000000ULL, 0x3fefd9b0d3158574ULL, 0x3fefb5586cf9890fULL, 0x3fef9301d0125b51ULL,
    0x3fef72b83c7d517bULL, 0x3fef54873168b9aaULL, 0x3fef387a6e756238ULL, 0x3fef1e9df51fdee1ULL,
    0x3fef06fe0a31b715ULL, 0x3feef1a7373aa9cbULL, 0x3feedea64c123422ULL, 0x3feece086061892dULL,
    0x3feebfdad5362a27ULL, 0x3feeb42b569d4f82ULL, 0x3feeab07dd485429ULL, 0x3feea47eb03a5585ULL,
    0x3feea09e667f3bcdULL, 0x3fee9f75e8ec5f74ULL, 0x3feea11473eb0187ULL, 0x3feea589994cce13ULL,
    0x3feeace5422aa0dbULL, 0x3feeb737b0cdc5e5ULL, 0x3feec49182a3f090ULL, 0x3feed503b23e255dULL,
    0x3feee89f995ad3adULL, 0x3feeff76f2fb5e47ULL, 0x3fef199bdd85529cULL, 0x3fef3720dcef9069ULL,
    0x3fef5818dcfba487ULL, 0x3fef7c97337b9b5fULL, 0x3fefa4afa2a490daULL, 0x3fefd0765b6e4540ULL,
};

__device__ __forceinline__ float r2_linux_exp(float x) {
    // Limit the integer conversion. Beyond these endpoints the correctly
    // rounded float is already zero or infinity, and NaN propagates.
    if (!(x >= -104.f && x <= 89.f)) return __double2float_rn(exp(double(x)));
    const double z = __dmul_rn(double(x), 0x1.71547652b82fep+5);
    const int k = __double2int_rn(z);
    const double r = z - double(k);
    const auto bits = exp_scale[k & 31] + (static_cast<unsigned long long>(k) << 47);
    const double scale = __longlong_as_double(static_cast<long long>(bits));
    const double high = __fma_rn(0x1.c6af84b912394p-20, r, 0x1.ebfce50fac4f3p-13);
    const double low = __fma_rn(0x1.62e42ff0c52d6p-6, r, 1.);
    return __double2float_rn(__dmul_rn(scale, __fma_rn(high, __dmul_rn(r,r), low)));
}
#endif

__global__ void r2_swiglu_rows(const float* gate_up, float* out, int n, float limit) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const int row = int(blockIdx.y);
    const auto* src = gate_up + row * 2 * n;
    const float g = fminf(src[i], limit);
    const float u = fminf(fmaxf(src[n+i], -limit), limit);
    // Round exp to float before adding the unit offset, as on the host.
#ifdef __linux__
    const float ex = r2_linux_exp(-g);
#else
    // Keep the Windows wide-exp path. The table above models Linux expf,
    // and neither approximation guarantees bit parity with the host CRT.
    const float ex = __double2float_rn(exp(-double(g)));
#endif
    out[row*n+i] = __fmul_rn(__fdiv_rn(g,__fadd_rn(1.f,ex)),u);
}
}  // namespace

void ds41_r2_swiglu(const float* gate_up, float* out, int n, int rows, float limit, void* stream) {
    r2_swiglu_rows<<<dim3((n+255)/256, rows),256,0,static_cast<cudaStream_t>(stream)>>>(gate_up,out,n,limit);
}
}  // namespace strata::poly
