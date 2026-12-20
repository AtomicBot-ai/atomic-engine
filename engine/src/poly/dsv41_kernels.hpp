// CUDA kernels for the dense and Engram paths of DeepSeek V4.1.
#pragma once

namespace strata::poly {

// Each sublayer writes the four coefficients used to read the next one.
void dsv41_hc(const float* r, const float* fn, const float* scale, const float* base, float* mix, float* hcw,
              const float* prev, float* next, float* cur, int dim, int rows, float eps, float hc_eps, int iters,
              void* stream);
void dsv41_read(const float* r, const float* pre, float* y, int dim, int rows, void* stream);
void dsv41_engram(float* r, const float* kv, const float* gate, int dim, int rows, float eps, void* stream);

// Taps are indexed by absolute position, even on CUDA graph replay.
void dsv41_tap(const float* r, float* features, int dim, int layer, long long pos, int n,
               const long long* at, void* stream);

}  // namespace strata::poly
