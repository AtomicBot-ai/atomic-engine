// CUDA kernels for the dense and Engram paths of DeepSeek V4.1.
#pragma once
#include <cstdint>

namespace strata::poly {

#ifdef STRATA_DS41_R2_CUDA
void ds41_r2_swiglu(const float* gate_up, float* out, int n, int rows, float limit, void* stream);
#endif

// Each sublayer writes the four coefficients used to read the next one.
void dsv41_hc(const float* r, const float* fn, const float* scale, const float* base, float* mix, float* hcw,
              const float* prev, float* next, float* cur, int dim, int rows, float eps, float hc_eps, int iters,
              void* stream);
void dsv41_read(const float* r, const float* pre, float* y, int dim, int rows, void* stream);
void dsv41_engram(float* r, const float* kv, const float* gate, int dim, int rows, float eps, void* stream);

// All DSpark rows see the same last key, including the full noise block.
void dsv41_spark_attend(const float* q, const uint16_t* raw, int ring, int window, const float* sinks,
                        float* out, int dim, int n_head, float scale, int64_t last, int rows, void* stream);

struct Likeliest;
// DSpark only. Scratch holds 256 partial winners, and the host supplies confidence.
void dsv41_spark_pick(const float* col, const float* bias, int n, Likeliest* scratch, Likeliest* out,
                      void* stream);

struct Rope;
void dsv41_compress(const float* kv, const float* score, int ring, int ratio, const float* norm, float eps,
                    const Rope& r, int64_t pos, int n, uint16_t* cache, float* latent, void* stream);
void dsv41_fp4(float* values, uint16_t* keys, int count, void* stream);
void dsv41_candidates(const float* scores, int stride, float* maxima, int32_t* picks, const uint16_t* keys,
                      uint16_t* compact, int pos, int n, void* stream);
void dsv41_stage(const uint16_t* cache, const int32_t* sel, const int32_t* picks, uint16_t* stage,
                 int32_t* slots, int ratio, int pos, int n, void* stream);

// Taps are indexed by absolute position, even on CUDA graph replay.
void dsv41_tap(const float* r, float* features, int dim, int layer, long long pos, int n,
               const long long* at, void* stream);

}  // namespace strata::poly
