#include "qwen4_ops.hpp"
#include "dflash_rank.hpp"
#if !defined(STRATA_USE_HIP)
#include "strata/kernels/pdl.hpp"
#endif
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda_fp16.h>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <algorithm>
#include <atomic>
#include <stdexcept>
#if defined(STRATA_ARV_CUDA) && !defined(STRATA_USE_HIP)
#include "draft_head_q4.cuh"
#include "draft_head2.cuh"
#endif
namespace strata::poly::q4_device {
#if !defined(STRATA_USE_HIP)
#define Q4_CUDA_RANK
// Only lane zero runs this once per draft. Reuse the shortlist and the
// selector scores already in shared memory. No extra launch or host read.
static __device__ __noinline__ unsigned rank_first(const float* top, const unsigned* scores,
                                                    int n, int anchor, int flags, float* out,
                                                    float& probability) {
    using namespace df_rank;
    unsigned order[candidates] = {};
    for (unsigned j = 0; j < candidates; ++j) {
        unsigned best = 16;
        for (unsigned k = 0; k < 16; ++k) {
            const float v = __uint_as_float(scores[k]);
            if (j) {
                unsigned prev = order[j - 1];
                float last = __uint_as_float(scores[prev]);
                if (v > last || (v == last && top[2*k+1] <= top[2*prev+1])) continue;
            }
            if (best == 16 || v > __uint_as_float(scores[best]) ||
                (v == __uint_as_float(scores[best]) && top[2*k+1] < top[2*best+1])) best = k;
        }
        if (best == 16) return 0xffffffffu;
        order[j] = best;
    }
    const float max_score = __uint_as_float(scores[order[0]]);
    const float gap = fminf(4.f, max_score - __uint_as_float(scores[order[1]]));
    const float p0 = probability;
    float best = -CUDART_INF_F;
    unsigned winner = order[0];
    for (int j = 0; j < candidates; ++j) {
        const unsigned k = order[j];
        const int id = int(top[2*k+1]);
        const float v = __uint_as_float(scores[k]), raw = top[2*k];
        const float delta = v - max_score, head = raw - top[0];
        const float correction = v - raw;
        const float freq = log1pf(float(id)) / 12.f;
        float next = 0.f, present = 0.f;
        if (n > 1) {
            for (int h = 0; h < 16; ++h) {
                if (int(top[33+2*h]) == id) {
                    present = 1.f;
                    next = expf(top[32+2*h] - top[32]);
                }
            }
        }
        // All features are available before verification. The selector
        // correction depends on Gufo's projected hidden state and anchor.
        const float x[features] = {
            delta, head, correction, float(j == 0), float(k == 0),
            float(j) / 3.f, float(k) / 15.f, freq, float(id < 256), float(id == anchor),
            present, next, expf(delta), expf(head), correction * p0,
            freq * p0, freq * gap, correction * freq, present * p0, next * p0
        };
        float* row = out + offset + j * record;
        if (flags & trace) row[0] = float(id);
        float score = delta;
        for (int h = 0; h < features; ++h) {
            if (flags & trace) row[1+h] = x[h];
            if (flags & enable) score = fmaf(out[weights+h], x[h], score);
        }
        if (score > best) { best = score; winner = k; }
    }
    // Keep auto8 on the original selector probability scale.
    probability = p0 * expf(__uint_as_float(scores[winner]) - max_score);
    return unsigned(top[2*winner+1]);
}
#endif
#include "../../metal/src/poly/qwen4.metal"
#if !defined(STRATA_USE_HIP)
__global__ void ple_rows(Q4Args a) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned t = i / 8192, j = i % 8192;
    // Match the serial CUDA recurrence: round the oldest tap first,
    // then accumulate the current sample and the other two taps with FMA.
    const float oldest = t < 9 ? a.u[i] : a.y[i - 9 * 8192];
    float sum = __fmul_rn(a.w[j * 4], oldest);
    sum = __fmaf_rn(a.w[j * 4 + 3], a.y[i], sum);
    for (unsigned k = 1; k < 3; ++k) {
        unsigned r = t + 3 * k;
        float x = r < 9 ? a.u[r * 8192 + j] : a.y[(r - 9) * 8192 + j];
        sum = __fmaf_rn(a.w[j * 4 + k], x, sum);
    }
    a.x[i] += a.z[i] + sum / (1.f + exp(-sum));
}

// Like PolyStrata c297bf19, retain FP32 summaries and just the unfinished
// group across calls. This eager path has one monotonically growing sequence.
__global__ void pool_keys(const float* raw, const float* norm, float* index, int pos, float theta, float eps,
                          const long long* live = nullptr) {
    if (live) {
        pos += int(*live);
        if (pos % 4 != 3) {
            index[(pos % 4) * 128 + threadIdx.x] = raw[threadIdx.x];
            return;
        }
    }
    const int d = threadIdx.x, first = (pos / 4 + blockIdx.x) * 4;
    float mean = 0;
    for (int j = first; j < first + 4; ++j)
        mean += j < pos ? index[(j % 4) * 128 + d] : raw[(j - pos) * 128 + d];
    mean *= .25f;
    __shared__ float sums[4], vec[128];
    const float sum = warp_sum(mean * mean);
    if (!(d % 32)) sums[d / 32] = sum;
    __syncthreads();
    const float total = sums[0] + sums[1] + sums[2] + sums[3];
    vec[d] = mean * rsqrtf(total / 128.f + eps) * norm[d];
    __syncthreads();
    float value = vec[d];
    if (d < 64) {
        const float angle = first * powf(theta, float(d % 32));
        value = value * cosf(angle) + (d < 32 ? -vec[d + 32] : vec[d - 32]) * sinf(angle);
    }
    index[(4 + first / 4) * 128 + d] = value;
}

// Tile the index product like Strata's qsa_score_mm, directly on Poly's
// interleaved summaries. Keep the four FP32 lane reductions and head order
// of ScorePools: rounding a close score can change the selected KV rows.
__global__ void score_tile(Q4Args a, bool compact = false) {
    unsigned b = blockIdx.x, sg = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (a.v) a.pos = int(*reinterpret_cast<const long long*>(a.v)) + int(compact);
    unsigned tiles = (a.stride + 7) / 8, first = (b / tiles) * 4, pool = (b % tiles) * 8 + sg;
    unsigned end = min(first + 4, unsigned(a.n));
    if (pool >= (a.pos + end - 1) / 4) return;
    const float* summary = compact ? a.y + (4 + pool) * 128 : a.y + (4 * pool + 3) * 256 + 128;
    float key[4];
    for (unsigned j = 0; j < 4; ++j) key[j] = summary[compact ? lane * 4 + j : lane + j * 32];
    for (unsigned t = first; t < end; ++t) {
        if (pool >= (a.pos + t) / 4) continue;
        float score = 0;
        for (unsigned h = 0; h < 4; ++h) {
            float dot = 0;
            for (unsigned j = 0; j < 4; ++j)
                dot += a.x[t * 512 + h * 128 + (compact ? lane * 4 + j : lane + j * 32)] * key[j];
            score += fmaxf(warp_sum(dot), 0.f);
        }
        if (!lane) a.z[t * a.stride + pool] = score;
    }
}

// Eight scores per block. Match the shared kernel's 64,32,...,1 tree
// including separate product rounding, so near ties keep the same candidates.
template<bool Pdl = false>
__global__ void df_score_warps(Q4Args a) {
    if constexpr (Pdl) {
        strata::kernels::pdl_trigger();
        strata::kernels::pdl_wait();
    }
    if (a.pos < 0) a.pos = reinterpret_cast<const int*>(a.v)[0];
    const unsigned row = blockIdx.x * 8 + threadIdx.x / 32;
    const unsigned lane = threadIdx.x % 32, head = row / a.stride, j = row % a.stride;
    if (head >= unsigned(a.n) * 16) return;
    const int end = a.pos + int(head / 16);
    const int pos = (end > 2047 ? end - 2047 : 0) + int(j);
    if (pos > end) return;
    const unsigned slot = pos < a.pos ? unsigned(pos) % 2048 : 2048 + unsigned(pos - a.pos);
    const float* q = a.x + head * 128 + lane;
    const float* k = a.y + slot * 256 + (head % 16 / 8) * 128 + lane;
    const float lo = __fmul_rn(q[0], k[0]) + __fmul_rn(q[64], k[64]);
    const float hi = __fmul_rn(q[32], k[32]) + __fmul_rn(q[96], k[96]);
    const float dot = warp_sum(lo + hi);
    if (!lane) a.z[head * 2048 + j] = dot * 0.08838834764831845f;
}

// Each block handles up to 64 valid positions. Empty blocks contribute zero. Keep
// the local maximum and denominator to merge without exponent overflow.
// Only proposal arithmetic changes. Target verification uses its own kernels.
template<bool Pdl = false>
__global__ void df_value_parts(Q4Args a) {
    if constexpr (Pdl) {
        strata::kernels::pdl_trigger();
        strata::kernels::pdl_wait();
    }
    const int pos = a.pos < 0 ? reinterpret_cast<const int*>(a.v)[0] : a.pos;
    const unsigned h = blockIdx.x / 32, part = blockIdx.x % 32, i = threadIdx.x;
    const int end = pos + int(h / 16);
    const int first = max(0, end - 2047) + int(part * 64);
    const int valid = min(64, end + 1 - first);
    __shared__ float weight[64], sums[64];
    float* out = a.w + blockIdx.x * 130;
    if (valid <= 0) {
        out[i] = 0.f;
        if (!i) { out[128] = -CUDART_INF_F; out[129] = 0.f; }
        return;
    }
    const float x = int(i) < valid ? a.x[h * 2048 + part * 64 + i] : -CUDART_INF_F;
    if (i < 64) weight[i] = x;
    __syncthreads();
    for (unsigned step = 32; step; step /= 2) {
        if (i < step) weight[i] = fmaxf(weight[i], weight[i + step]);
        __syncthreads();
    }
    const float mx = weight[0];
    __syncthreads();
    if (i < 64) weight[i] = sums[i] = expf(x - mx);
    for (unsigned step = 32; step; step /= 2) {
        __syncthreads();
        if (i < step) sums[i] += sums[i + step];
    }
    if (!i) { out[128] = mx; out[129] = sums[0]; }
    __syncthreads();
    float v = 0;
    #pragma unroll 8
    for (int j = 0; j < valid; ++j) {
        const int row = first + j;
        const int slot = row < pos ? row % 2048 : 2048 + row - pos;
        v += weight[j] * a.y[slot * 256 + (h % 16 / 8) * 128 + i];
    }
    out[i] = v;
}

template<bool Pdl = false>
__global__ void df_value_merge(Q4Args a) {
    if constexpr (Pdl) {
        strata::kernels::pdl_trigger();
        strata::kernels::pdl_wait();
    }
    const unsigned h = blockIdx.x, i = threadIdx.x;
    const float* parts = a.w + h * 32 * 130;
    __shared__ float scale[32], denom;
    if (i < 32) {
        float mx = parts[i * 130 + 128];
        for (int step = 16; step; step /= 2)
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, step));
        const float w = expf(parts[i * 130 + 128] - mx);
        scale[i] = w;
        const float sum = warp_sum(w * parts[i * 130 + 129]);
        if (!i) denom = sum;
    }
    __syncthreads();
    float v = 0;
    #pragma unroll
    for (int j = 0; j < 32; ++j) v += scale[j] * parts[j * 130 + i];
    a.z[h * 128 + i] = v / denom;
}

#endif
}
void strata::poly::q4_run(void* stream, unsigned groups, Q4Args a) {
    q4_device::Q4Args args;
    static_assert(sizeof(args) == sizeof(a));
    std::memcpy(&args, &a, sizeof(a));
#if !defined(STRATA_USE_HIP)
    // DfPack runs in the target graph too. Leave those writes fully
    // serialized. Proposal inputs, including the live anchor, are mutable
    // and must only be read after the grid dependency wait.
    if (a.op > Q4Op::DfPack && strata::kernels::pdl_scope()) {
        using strata::kernels::launch_pdl;
        auto st = static_cast<cudaStream_t>(stream);
        if (a.op == Q4Op::DfValues && (a.pos < 0 || a.pos >= 2048)) {
            launch_pdl(q4_device::df_value_parts<true>, dim3(groups * 32), dim3(128), 0, st, args);
            launch_pdl(q4_device::df_value_merge<true>, dim3(groups), dim3(128), 0, st, args);
        } else if (a.op == Q4Op::DfScores) {
            launch_pdl(q4_device::df_score_warps<true>, dim3((groups + 7) / 8), dim3(256), 0, st, args);
        } else {
            launch_pdl(q4_device::q4_df<true>, dim3(groups), dim3(256), 0, st, args);
        }
        return;
    }
    if (a.op == Q4Op::DfValues && (a.pos < 0 || a.pos >= 2048)) {
        auto st = static_cast<cudaStream_t>(stream);
        q4_device::df_value_parts<<<groups * 32, 128, 0, st>>>(args);
        q4_device::df_value_merge<<<groups, 128, 0, st>>>(args);
        return;
    }
    if (a.op == Q4Op::DfScores) {
        q4_device::df_score_warps<<<(groups + 7) / 8, 256, 0, static_cast<cudaStream_t>(stream)>>>(args);
        return;
    }
#endif
    if (a.op >= Q4Op::DfPack) {
        q4_device::q4_df<<<groups, 256, 0, static_cast<cudaStream_t>(stream)>>>(args);
        return;
    }
#if !defined(STRATA_USE_HIP)
    auto st = static_cast<cudaStream_t>(stream);
    if (a.op == Q4Op::PleConv && a.n >= 9) {
        q4_device::ple_rows<<<32 * a.n, 256, 0, st>>>(args);
        return;
    }
    if (a.op == Q4Op::ScorePools) {
        q4_device::score_tile<<<((a.n + 3) / 4) * ((a.stride + 7) / 8), 256, 0, st>>>(args);
        return;
    }
#endif
    q4_device::q4_op<<<groups, 256, 0, static_cast<cudaStream_t>(stream)>>>(args);
}

#if !defined(STRATA_USE_HIP)
namespace strata::poly {
// Match moe_sum, mul_sigmoid and Inject, including the rounding boundary
// after scaling the shared expert. Only the residual survives this layer.
static __global__ void combine(const float* experts, const float* weights, const float* shared,
                               const float* gate, const float* inject, float* residual) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, row = j / 2048, col = j % 2048;
    float sum = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int e = row * 8 + k;
        sum = __fmaf_rn(weights[e], experts[e * 2048 + col], sum);
    }
    sum += __fmul_rn(shared[j], 1.f / (1.f + expf(-gate[row])));
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int h = row * 4 + k;
        float scale = 2.f / (1.f + expf(-.25f * inject[h]));
        float& r = residual[h * 2048 + col];
        r = __fmaf_rn(scale, sum, r);
    }
}

void q4_combine(void* stream, const float* experts, const float* weights, const float* shared,
                const float* gate, const float* inject, float* residual, int n) {
    combine<<<8 * n, 256, 0, static_cast<cudaStream_t>(stream)>>>(experts, weights, shared, gate, inject, residual);
}

// Two top-eight lists, each distinct. Put a shared expert's second
// activation immediately after its first. Keep Poly's original output
// indices and resolve addresses through the current slot table on device.
static __global__ void plan_pair(Q4PairPlan* p, const void* const* slots, const int* ids, int entries) {
    int i = threadIdx.x;
    int id = i < entries ? ids[i] : -1;
    if (entries > 16) {
        // Rank by expert, then by original slot. Each distinct expert
        // publishes one interval, including experts shared by 3 or 4 rows.
        unsigned peers = 0;
        for (int j = 0; j < entries; ++j)
            if (__shfl_sync(~0u, id, j) == id) peers |= 1u << j;
        const bool leader = i < entries && __ffs(peers) == i + 1;
        const unsigned heads = __ballot_sync(~0u, leader);
        int group = 0, at = __popc(peers & ((1u << i) - 1));
        for (int j = 0; j < entries; ++j) {
            const bool lower = __shfl_sync(~0u, id, j) < id;
            at += lower;
            group += lower && (heads & (1u << j));
        }
        if (!i) {
            p->count = __popc(heads);
            p->start[__popc(heads)] = entries;
        }
        if (i < entries) {
            p->dst[at] = i;
            p->token[at] = i / 8;
            if (leader) {
                p->ptr[group] = reinterpret_cast<unsigned long long>(slots[id]);
                p->start[group] = at;
            }
        }
        return;
    }
    int other = -1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int k = i < 8 ? j + 8 : j;
        if (k < entries && ids[k] == id) other = k;
    }
    unsigned first = __ballot_sync(0xffffffffu, i < entries && (i < 8 || other < 0));
    unsigned twice = __ballot_sync(0xffffffffu, i < 8 && other >= 0);
    if (!i) {
        p->count = __popc(first);
        p->start[__popc(first)] = entries;
    }
    if (!(first & (1u << i))) return;
    unsigned before = (1u << i) - 1;
    int g = __popc(first & before);
    int at = g + __popc(twice & before);
    p->ptr[g] = reinterpret_cast<unsigned long long>(slots[id]);
    p->start[g] = at;
    p->dst[at] = i;
    p->token[at] = i / 8;
    if (other >= 0) {
        p->dst[at + 1] = other;
        p->token[at + 1] = 1;
    }
}

// Five to eight rows span two warps. Stable rank preserves each output slot.
// Split long runs so grouped products see at most four activations per expert.
static __global__ void plan_wide(Q4PairPlan* p, const void* const* slots, const int* ids, int entries) {
    __shared__ int expert[64], head[64];
    __shared__ unsigned heads[2];
    const int i = threadIdx.x, warp = i / 32, lane = i % 32;
    const int id = i < entries ? ids[i] : -1;
    expert[i] = id;
    __syncthreads();
    if (i < entries) {
        int lower = 0, equal = 0;
        for (int j = 0; j < entries; ++j) {
            lower += expert[j] < id;
            equal += j < i && expert[j] == id;
        }
        const int at = lower + equal;
        p->dst[at] = i;
        p->token[at] = i / 8;
        head[at] = equal % 4 == 0 ? id : -1;
    }
    __syncthreads();
    const bool first = i < entries && head[i] >= 0;
    const unsigned mask = __ballot_sync(~0u, first);
    if (!lane) heads[warp] = mask;
    __syncthreads();
    if (first) {
        const int group = (warp ? __popc(heads[0]) : 0) + __popc(mask & ((1u << lane) - 1));
        p->ptr[group] = reinterpret_cast<unsigned long long>(slots[head[i]]);
        p->start[group] = i;
    }
    if (!i) {
        const int count = __popc(heads[0]) + __popc(heads[1]);
        p->count = count;
        p->start[count] = entries;
    }
}

// Qwen4 has 256 experts. Compare against all 64 routes in eight bit
// planes, counting smaller IDs and earlier ties to preserve stable order.
static __global__ void plan_bits(Q4PairPlan* p, const void* const* slots, const int* ids, int entries) {
    __shared__ unsigned plane[8][2], heads[2];
    __shared__ int head[64];
    const int i = threadIdx.x, warp = i / 32, lane = i % 32;
    const unsigned id = i < entries ? ids[i] : 0;
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        const unsigned bits = __ballot_sync(~0u, (id >> b) & 1u);
        if (!lane) plane[b][warp] = bits;
    }
    __syncthreads();
    if (i < entries) {
        int lower = 0, equal = 0;
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            const int valid = min(32, max(0, entries - 32 * w));
            unsigned same = valid == 32 ? ~0u : (1u << valid) - 1u;
            unsigned less = 0;
#pragma unroll
            for (int b = 7; b >= 0; --b) {
                const unsigned ones = plane[b][w];
                if ((id >> b) & 1u) {
                    less |= same & ~ones;
                    same &= ones;
                } else {
                    same &= ~ones;
                }
            }
            lower += __popc(less);
            if (w <= warp) equal += __popc(same & (w < warp ? ~0u : (1u << lane) - 1u));
        }
        const int at = lower + equal;
        p->dst[at] = i;
        p->token[at] = i / 8;
        head[at] = equal % 4 == 0 ? int(id) : -1;
    }
    __syncthreads();
    const bool first = i < entries && head[i] >= 0;
    const unsigned mask = __ballot_sync(~0u, first);
    if (!lane) heads[warp] = mask;
    __syncthreads();
    if (first) {
        const int g = (warp ? __popc(heads[0]) : 0) + __popc(mask & ((1u << lane) - 1));
        p->ptr[g] = reinterpret_cast<unsigned long long>(slots[head[i]]);
        p->start[g] = i;
    }
    if (!i) {
        const int count = __popc(heads[0]) + __popc(heads[1]);
        p->count = count;
        p->start[count] = entries;
    }
}

void q4_plan_pair(void* stream, Q4PairPlan* plan, const void* const* slots, const int* ids, int entries) {
    static const bool bits = [] {
        const char* v = std::getenv("STRATA_VERIFY_ROUTES");
        return v && v[0] == '1';
    }();
    if (bits && entries > 16 && entries <= 64) {
        plan_bits<<<1, 64, 0, static_cast<cudaStream_t>(stream)>>>(plan, slots, ids, entries);
        return;
    }
    if (entries > 32) {
        plan_wide<<<1, 64, 0, static_cast<cudaStream_t>(stream)>>>(plan, slots, ids, entries);
        return;
    }
    plan_pair<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(plan, slots, ids, entries);
}
} // namespace strata::poly
#endif

#if !defined(STRATA_USE_HIP)
#include <cub/block/block_scan.cuh>
#include <math_constants.h>
namespace strata::poly {
// PolyStrata 97f5f2cd9c4f, adapted from Strata 744b5d74b. Qwen4 in
// Atomic has no FP16 host ring. Its per-sequence pools use BasinKV.
bool q4_batch_kv_f16_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_POLY_BATCH_KV_F16");
        return v && !std::strcmp(v, "1");
    }();
    return on;
}

static __global__ void append_kv_f16(half* keys, half* vals, const float* k, const float* v,
                                      int width, int64_t pos, const long long* live, int offset) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= width) return;
    const int t = offset + blockIdx.y;
    const size_t src = size_t(t) * width + d;
    const size_t dst = size_t(live ? *live : pos) * width + src;
    keys[dst] = __float2half(k[src]);
    vals[dst] = __float2half(v[src]);
}

void q4_kv_append_f16(uint16_t* keys, uint16_t* vals, const float* k, const float* v,
                      int width, int64_t pos, int rows, void* stream, const long long* live) {
    constexpr int chunk = 32768;
    for (int first = 0; first < rows; first += chunk) {
        const dim3 grid((width + 255) / 256, std::min(chunk, rows - first));
        append_kv_f16<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<half*>(keys), reinterpret_cast<half*>(vals), k, v, width, pos, live, first);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
    }
    static const int logged = std::fprintf(stderr, "Qwen4 CUDA: paired FP16 KV append active\n");
    (void) logged;
}

static __global__ void identity_pages(int* pages, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) pages[i] = i;
}

void q4_pages(void* stream, int* pages, int n) {
    identity_pages<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(pages, n);
}

// Keep 512 groups, breaking ties chronologically. Native attention always
// includes the current group. Basin QSA ranks it once the fourth key arrives.
// Strata's attention consumes ascending cell IDs and the live count per row.
template <int Threads, bool Coalesced = false>
static __device__ void select_groups(const float* scores, int last, int* ids, int* steps, bool complete) {
    using Scan = cub::BlockScan<int, Threads>;
    __shared__ typename Scan::TempStorage temp;
    __shared__ int hist[256], digit, remaining, whole_bin;
    int i = threadIdx.x, count = (last + int(complete)) / 4;
    int full = min(count, 512), tail = last + 1 - count * 4;
    if (!i) {
        steps[0] = last;
        steps[1] = last + 1;
        steps[2] = (last + 1) / 4;
        steps[3] = full * 4 + tail;
    }
    if (i < tail) ids[full * 4 + i] = count * 4 + i;
    if (count <= 512) {
        for (int j = i; j < count * 4; j += Threads) ids[j] = j;
        return;
    }
    unsigned prefix = 0, mask = 0;
    int need = 512;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (i < 256) hist[i] = 0;
        __syncthreads();
        for (int j = i; j < count; j += Threads) {
            unsigned k = __float_as_uint(scores[j]);
            if ((k & mask) == prefix) atomicAdd(hist + ((k >> shift) & 255), 1);
        }
        __syncthreads();
        int n = i < 256 ? hist[255 - i] : 0, above;
        Scan(temp).ExclusiveSum(n, above);
        if (above < need && need <= above + n) {
            digit = 255 - i;
            remaining = need - above;
            whole_bin = remaining == n;
        }
        __syncthreads();
        prefix |= unsigned(digit) << shift;
        mask |= 255u << shift;
        need = remaining;
        // Every key in this bin is selected. Zero low bits give its lower
        // bound, and need covers all ties at that bound.
        const bool done = whole_bin;
        __syncthreads();
        if (done) break;
    }
    if constexpr (Coalesced) {
        // #563. Keep Atomic's radix cutoff and tie budget. Consecutive
        // lanes scan consecutive groups and emit in chronological order.
        static_assert(Threads == 256);
        __shared__ int s_wg[8], s_we[8];
        const int lane = i & 31, warp = i >> 5;
        const unsigned lt = (1u << lane) - 1u;
        int eq_seen = 0, written = 0;
        for (int base = 0; base < count; base += 256) {
            const int b = base + i;
            const uint32_t k = b < count ? __float_as_uint(scores[b]) : 0u;
            const bool g = b < count && k > prefix;
            const bool e = b < count && k == prefix;
            const unsigned me = __ballot_sync(0xffffffffu, e);
            if (lane == 0) s_we[warp] = __popc(me);
            __syncthreads();
            int e_before = eq_seen, e_round = 0;
            for (int w = 0; w < 8; ++w) {
                e_before += w < warp ? s_we[w] : 0;
                e_round += s_we[w];
            }
            const bool sel = g || (e && e_before + __popc(me & lt) < need);
            const unsigned ms = __ballot_sync(0xffffffffu, sel);
            if (lane == 0) s_wg[warp] = __popc(ms);
            __syncthreads();
            int s_before = written, s_round = 0;
            for (int w = 0; w < 8; ++w) {
                s_before += w < warp ? s_wg[w] : 0;
                s_round += s_wg[w];
            }
            if (sel) {
                const int j = s_before + __popc(ms & lt);
                reinterpret_cast<int4*>(ids)[j] = make_int4(4*b, 4*b+1, 4*b+2, 4*b+3);
            }
            eq_seen += e_round;
            written += s_round;
            __syncthreads();   // s_we / s_wg are rewritten next round
        }
        return;
    }
    int lo = int((long long)count * i / Threads), hi = int((long long)count * (i + 1) / Threads);
    int equal = 0, greater = 0, before, offset;
    for (int j = lo; j < hi; ++j) {
        unsigned k = __float_as_uint(scores[j]);
        equal += k == prefix;
        greater += k > prefix;
    }
    Scan(temp).ExclusiveSum(equal, before);
    __syncthreads();
    int take = min(equal, max(0, need - before));
    Scan(temp).ExclusiveSum(greater + take, offset);
    for (int j = lo; j < hi; ++j) {
        unsigned k = __float_as_uint(scores[j]);
        if (k > prefix || (k == prefix && take > 0)) {
            if (k == prefix) --take;
            reinterpret_cast<int4*>(ids)[offset++] = make_int4(4*j, 4*j+1, 4*j+2, 4*j+3);
        }
    }
}

template <int Threads>
static __global__ void compact_cells(const float* scores, int stride, const long long* live, int pos,
                                     int* ids, int* steps, bool complete) {
    const int row = blockIdx.x;
    select_groups<Threads>(scores + size_t(row) * stride, (live ? int(*live) : pos) + row,
                           ids + row * 2052, steps + row * 4, complete);
}

static __global__ void prefill_cells_tiled(const float* scores, int stride, int pos, int* ids, int* steps) {
    const int row = blockIdx.x;
    select_groups<256, true>(scores + size_t(row) * stride, pos + row, ids + row * 2052, steps + row * 4, true);
}

void q4_cells_tiled(void* stream, const float* scores, int stride, int pos, int n, int* ids, int* steps) {
    prefill_cells_tiled<<<n, 256, 0, static_cast<cudaStream_t>(stream)>>>(scores, stride, pos, ids, steps);
}

static __global__ void restore_parent(float* past, const float* snap, size_t stride, int count,
                                      const long long* at, int row) {
    const int parent = (unsigned(at[1]) >> (3 * row)) & 7;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (parent != row - 1 && i < count) past[i] = snap[parent * stride + i];
}

void q4_tree_parent(void* stream, float* past, const float* snap, size_t stride, int count,
                    const long long* at, int row) {
    restore_parent<<<(count + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(past, snap, stride, count, at, row);
}

// One CTA per query, one launch for the tree. History summaries are immutable.
// At most two new groups close on an eight-node path. Build them privately,
// rank the causal groups, then translate logical positions to physical nodes.
static __global__ void tree_select(const long long* at, const float* index, const float* norm,
                                   const float* raw, const float* query, const float* k, const float* v,
                                   int width, float theta, float eps, float* branches, half* keys, half* vals,
                                   float* scores, int stride, int* ids, int* steps, int* owner) {
    const int node = blockIdx.x, t = threadIdx.x, lane = t % 32;
    const int base = int(at[0]), last = int(at[2 * node]), depth = last - base;
    const unsigned parents = unsigned(at[1]);
    __shared__ int path[8];
    __shared__ float tail[2][128], tmp[128], sums[4];
    if (!t) {
        int p = node;
        for (int j = depth; j >= 0; --j) {
            path[j] = p;
            p = (parents >> (3 * p)) & 7;
        }
    }
    float* saved = branches + node * (128 + 2 * width);
    if (t < 128) saved[t] = raw[node * 128 + t];
    for (int d = t; d < width; d += blockDim.x) {
        const float key = k[node * width + d], value = v[node * width + d];
        saved[128 + d] = key;
        saved[128 + width + d] = value;
        keys[(base + node) * width + d] = __float2half(key);
        vals[(base + node) * width + d] = __float2half(value);
    }
    __syncthreads();
    const int old = base / 4, count = (last + 1) / 4;
    for (int g = old; g < count; ++g) {
        float mean = 0;
        if (t < 128) {
            for (int j = 4 * g; j < 4 * g + 4; ++j)
                mean += j < base ? index[(j % 4) * 128 + t] : raw[path[j - base] * 128 + t];
            mean *= .25f;
            const float sum = q4_device::warp_sum(mean * mean);
            if (!lane) sums[t / 32] = sum;
        }
        __syncthreads();
        if (t < 128) {
            const float total = sums[0] + sums[1] + sums[2] + sums[3];
            tmp[t] = mean * rsqrtf(total / 128.f + eps) * norm[t];
        }
        __syncthreads();
        if (t < 128) {
            float x = tmp[t];
            if (t < 64) {
                const float angle = (4 * g) * powf(theta, float(t % 32));
                x = x * cosf(angle) + (t < 32 ? -tmp[t + 32] : tmp[t - 32]) * sinf(angle);
            }
            tail[g - old][t] = x;
        }
        __syncthreads();
    }
    scores += size_t(node) * stride;
    query += node * 512;
    float q[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h)
        for (int j = 0; j < 4; ++j) q[h][j] = query[h * 128 + lane * 4 + j];
    for (int g = t / 32; g < count; g += blockDim.x / 32) {
        const float* key = g < old ? index + (4 + g) * 128 : tail[g - old];
        float score = 0;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float dot = 0;
            for (int j = 0; j < 4; ++j) dot += q[h][j] * key[lane * 4 + j];
            score += fmaxf(q4_device::warp_sum(dot), 0.f);
        }
        if (!lane) scores[g] = score;
    }
    __syncthreads();
    ids += node * 2052;
    steps += node * 4;
    select_groups<256>(scores, last, ids, steps, true);
    __syncthreads();
    for (int j = t; j < steps[3]; j += blockDim.x) {
        const int logical = ids[j];
        if (logical >= base) ids[j] = base + path[logical - base];
        else if (!(logical & 3)) atomicMin(owner + logical / 4, node);
    }
}

void q4_tree_select(void* stream, const long long* at, const float* index, const float* norm,
                    const float* raw, const float* query, const float* k, const float* v,
                    int width, float theta, float eps, float* branches, uint16_t* keys, uint16_t* vals,
                    float* scores, int stride, int* ids, int* steps, int* owner, int n) {
    auto st = static_cast<cudaStream_t>(stream);
    cudaMemsetAsync(owner, 0x7f, stride * sizeof(int), st);
    tree_select<<<n, 256, 0, st>>>(at, index, norm, raw, query, k, v, width, theta, eps, branches,
        reinterpret_cast<half*>(keys), reinterpret_cast<half*>(vals), scores, stride, ids, steps, owner);
}

void q4_live_index(void* stream, const float* raw, const float* norm, float* index,
                   const long long* live, int n, float theta, float eps) {
    for (int i = 0; i < n; ++i)
        q4_device::pool_keys<<<1, 128, 0, static_cast<cudaStream_t>(stream)>>>(
            raw + i * 128, norm, index, i, theta, eps, live);
}

// PolyStrata aa9fda40898f, adapted from Infernix / NInfer (Ian Ranson,
// Neroued and contributors) and Basalt under Apache-2.0. Preserve Atomic's
// unscaled FP32 scores, untouched future rows and four raw rollback slots.
// Transposed 4-head butterfly sum: bit-for-bit identical pairing to score_tile.
__device__ __forceinline__ float live_heads_score(float a0, float a1, float a2, float a3, int lane) {
    const bool hi = (lane & 16) != 0, b = (lane & 8) != 0;
    const float r0 = __shfl_xor_sync(0xffffffffu, hi ? a0 : a2, 16);
    const float r1 = __shfl_xor_sync(0xffffffffu, hi ? a1 : a3, 16);
    const float e0 = (hi ? a2 : a0) + r0, e1 = (hi ? a3 : a1) + r1;
    const float r2 = __shfl_xor_sync(0xffffffffu, b ? e0 : e1, 8);
    float f = (b ? e1 : e0) + r2;
    f += __shfl_xor_sync(0xffffffffu, f, 4);
    f += __shfl_xor_sync(0xffffffffu, f, 2);
    f += __shfl_xor_sync(0xffffffffu, f, 1);
    const float r = f > 0.0f ? f : 0.0f;
    const float g1 = __shfl_sync(0xffffffffu, r, 8);
    const float g2 = __shfl_sync(0xffffffffu, r, 16);
    const float g3 = __shfl_sync(0xffffffffu, r, 24);
    return ((r + g1) + g2) + g3;
}

template<int NQ>
static __global__ void score_registers(const float4* query, const float4* summaries, float* scores,
                                       const long long* live, int rows, int stride) {
    const int first = blockIdx.y * NQ, lane = threadIdx.x & 31;
    const int n = min(NQ, rows - first);
    const int base = int(*live) + first;
    const int limit = min(stride, (base + n) / 4);
    int pool = blockIdx.x * 8 + threadIdx.x / 32;
    if (pool >= limit) return;
    float4 qr[NQ][4];
#pragma unroll
    for (int i = 0; i < NQ; ++i) {
#pragma unroll
        for (int h = 0; h < 4; ++h)
            qr[i][h] = query[((first + min(i, n - 1)) * 4 + h) * 32 + lane];
    }
    const int step = gridDim.x * 8;
    float4 next = summaries[pool * 32 + lane];
    for (; pool < limit; pool += step) {
        const float4 k = next;
        if (pool + step < limit) next = summaries[(pool + step) * 32 + lane];
#pragma unroll
        for (int i = 0; i < NQ; ++i) {
            if (i >= n || pool >= (base + i + 1) / 4) continue;
            float dot[4];
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float4 q = qr[i][h];
                float v = fmaf(q.x, k.x, 0.f);
                v = fmaf(q.y, k.y, v);
                v = fmaf(q.z, k.z, v);
                dot[h] = fmaf(q.w, k.w, v);
            }
            const float value = live_heads_score(dot[0], dot[1], dot[2], dot[3], lane);
            if (!lane) scores[size_t(first + i) * stride + pool] = value;
        }
    }
}

void q4_live_score(void* stream, float* query, float* index, float* scores,
                   const long long* live, int n, int pools) {
    static const bool registers = [] {
        const char* v = std::getenv("STRATA_QSA_SELECT_V2_RG");
        return v && !std::strcmp(v, "1");
    }();
    if (registers && live && n > 0 && n <= 8 && pools > 0 &&
        !((reinterpret_cast<uintptr_t>(query) | reinterpret_cast<uintptr_t>(index)) & 15u)) {
        int device = 0, sms = 0;
        if (cudaGetDevice(&device) != cudaSuccess ||
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess || sms <= 0)
            throw std::runtime_error("QSA register scoring requires CUDA device properties");
        const int slices = (n + 3) / 4;
        const dim3 grid(std::max(1, std::min(2 * sms, (pools + 7) / 8) / slices), slices);
        auto st = static_cast<cudaStream_t>(stream);
        auto q = reinterpret_cast<const float4*>(query);
        auto keys = reinterpret_cast<const float4*>(index + 4 * 128);
        if (n <= 2) score_registers<2><<<grid, 256, 0, st>>>(q, keys, scores, live, n, pools);
        else score_registers<4><<<grid, 256, 0, st>>>(q, keys, scores, live, n, pools);
        static const int logged = std::fprintf(stderr, "Qwen4 CUDA: QSA register scoring active\n");
        (void) logged;
        return;
    }
    Q4Args a{{query, index, scores, nullptr, nullptr, live}, Q4Op::ScorePools, n, 0, pools};
    q4_device::Q4Args args;
    std::memcpy(&args, &a, sizeof(a));
    q4_device::score_tile<<<((n + 3) / 4) * ((pools + 7) / 8), 256, 0, static_cast<cudaStream_t>(stream)>>>(args, true);
}

void q4_index_append(void* stream, const float* raw, const float* norm, float* index,
                     int pos, int n, float theta, float eps) {
    auto st = static_cast<cudaStream_t>(stream);
    const int groups = (pos + n) / 4 - pos / 4;
    if (groups) q4_device::pool_keys<<<groups, 128, 0, st>>>(raw, norm, index, pos, theta, eps);
    const int tail = (pos + n) % 4, keep = tail < n ? tail : n;
    if (keep) cudaMemcpyAsync(index + (tail - keep) * 128, raw + (n - keep) * 128,
                              keep * 128 * sizeof(float), cudaMemcpyDeviceToDevice, st);
}

// Adapted from PolyStrata #563 (0e9f8b600928). A 32-query by 64-group
// tile reuses both inputs. Bit-reversed lanes and the binary carry tree
// reproduce the 16, 8, 4, 2, 1 reduction in score_tile. Horizon consumes
// unscaled scores and leaves invisible groups untouched.
constexpr int kScT = 32, kScB = 64;
__device__ __forceinline__ int sc_swz(int r, int l) { return ((l ^ r) & 31) * 4; }   // a row's quad l in shared memory

__global__ void __launch_bounds__(256)
score_tiled(const float* __restrict__ idx_q, const float* __restrict__ idx_pool,
            float* __restrict__ score, int score_stride, int rows, int pos) {
    __shared__ __align__(16) float sk[kScB][128];
    __shared__ __align__(16) float sq[kScT][128];
    const int tid = threadIdx.x;
    const int tx = tid & 15, ty = tid >> 4;
    const int b0 = blockIdx.x * kScB, t0 = blockIdx.y * kScT;
    constexpr int idx_heads = 4, idx_block = 4;
    // the pooled blocks this CTA can see: none past the last row's
    const long long nv_last = (pos + min(t0 + kScT, rows)) / idx_block;
    for (int i = tid; i < kScB * 32; i += 256) {
        const int r = i >> 5, l = i & 31;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (b0 + r < score_stride && b0 + r < nv_last)
            v = *reinterpret_cast<const float4*>(idx_pool + (size_t) (b0 + r) * 128 + l * 4);
        *reinterpret_cast<float4*>(&sk[r][sc_swz(r, l)]) = v;
    }
    float total[2][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int c = 0; c < 4; ++c) total[a][c] = 0.0f;

    for (int h = 0; h < idx_heads; ++h) {
        __syncthreads();
        for (int i = tid; i < kScT * 32; i += 256) {
            const int r = i >> 5, l = i & 31;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t0 + r < rows)
                v = *reinterpret_cast<const float4*>(idx_q + ((size_t) (t0 + r) * idx_heads + h) * 128 + l * 4);
            *reinterpret_cast<float4*>(&sq[r][sc_swz(r, l)]) = v;
        }
        __syncthreads();
        float st[2][4][5];   // a binary counter's partial sums, by level
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int l = ((j & 1) << 4) | ((j & 2) << 2) | (j & 4) | ((j & 8) >> 2) | ((j & 16) >> 4);
            float4 qv[2], kv[4];
#pragma unroll
            for (int a = 0; a < 2; ++a) {
                const int r = ty + 16 * a;
                qv[a] = *reinterpret_cast<const float4*>(&sq[r][sc_swz(r, l)]);
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int r = tx + 16 * c;
                kv[c] = *reinterpret_cast<const float4*>(&sk[r][sc_swz(r, l)]);
            }
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float4 k4 = kv[c], q4 = qv[a];
                    float v = fmaf(q4.x, k4.x, 0.f);
                    v = fmaf(q4.y, k4.y, v);
                    v = fmaf(q4.z, k4.z, v);
                    v = fmaf(q4.w, k4.w, v);
                    int lvl = 0;
#pragma unroll
                    for (; lvl < 5 && ((j >> lvl) & 1); ++lvl) v = st[a][c][lvl] + v;
                    if (lvl < 5) st[a][c][lvl] = v;
                    else total[a][c] += (v > 0.0f ? v : 0.0f);
                }
        }
    }
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        const int t = t0 + ty + 16 * a;
        if (t >= rows) continue;
        const long long nv = (pos + t + 1) / idx_block;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int b = b0 + tx + 16 * c;
            if (b < score_stride && b < nv) score[(size_t) t * score_stride + b] = total[a][c];
        }
    }
}

void q4_index_score_tiled(void* stream, const float* query, const float* index, float* scores,
                          int pos, int n, int pools) {
    const dim3 grid((pools + kScB - 1) / kScB, (n + kScT - 1) / kScT);
    score_tiled<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        query, index + 4 * 128, scores, pools, n, pos);
}

// As in PolyStrata c297bf19c, each lane reads four adjacent FP32 components.
// Reuse each query across eight pools and each summary across four queries.
// During reduction, exchange the half of the pools owned by the other lanes.
// The surviving dot products keep score_tile's 16, 8, 4, 2, 1 addition tree.
static __global__ void score_grouped(const float* __restrict__ query, const float* __restrict__ summaries,
                                     float* __restrict__ scores, int pos, int n, int stride) {
    const int lane = threadIdx.x & 31;
    const int first = 4 * blockIdx.x;
    const int base = (4 * blockIdx.y + threadIdx.x / 32) * 8;
    const int visible = (pos + min(first + 4, n)) / 4;
    if (base >= visible) return;
    float4 key[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int pool = min(base + j, visible - 1);
        key[j] = reinterpret_cast<const float4*>(summaries)[pool * 32 + lane];
    }
    const int pool = base + lane / 4;
    for (int t = first; t < min(first + 4, n); ++t) {
        float total = 0.f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float4 q = reinterpret_cast<const float4*>(query)[(t * 4 + h) * 32 + lane];
            float dot[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float v = fmaf(q.x, key[j].x, 0.f);
                v = fmaf(q.y, key[j].y, v);
                v = fmaf(q.z, key[j].z, v);
                dot[j] = fmaf(q.w, key[j].w, v);
            }
#pragma unroll
            for (int half_count = 4; half_count; half_count >>= 1) {
                const int distance = half_count * 4;
                const bool high = lane & distance;
#pragma unroll
                for (int j = 0; j < half_count; ++j) {
                    const float keep = high ? dot[j + half_count] : dot[j];
                    const float send = high ? dot[j] : dot[j + half_count];
                    dot[j] = keep + __shfl_xor_sync(0xffffffffu, send, distance);
                }
            }
            float v = dot[0];
            v += __shfl_down_sync(0xffffffffu, v, 2);
            v += __shfl_down_sync(0xffffffffu, v, 1);
            total += fmaxf(v, 0.f);
        }
        // Only complete four-token groups are causal. Keep the unscaled
        // scores and leave the invisible suffix untouched, as score_tile does.
        if (!(lane & 3) && pool < (pos + t + 1) / 4)
            scores[size_t(t) * stride + pool] = total;
    }
}

void q4_index_score_grouped(void* stream, const float* query, const float* index, float* scores,
                            int pos, int n, int pools) {
    // The first four index rows hold the incomplete group.
    const dim3 grid((n + 3) / 4, (pools + 31) / 32);
    score_grouped<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        query, index + 4 * 128, scores, pos, n, pools);
}

void q4_index_score(void* stream, float* query, float* index, float* scores, int pos, int n, int pools) {
    // score_tile uses an exclusive group boundary. Include a newly completed fourth key.
    Q4Args a{{query, index, scores}, Q4Op::ScorePools, n, pos + 1, pools};
    q4_device::Q4Args args;
    std::memcpy(&args, &a, sizeof(a));
    q4_device::score_tile<<<((n + 3) / 4) * ((pools + 7) / 8), 256, 0, static_cast<cudaStream_t>(stream)>>>(args, true);
}

// The selected-row reader skips negative entries and writes to the original
// logical offset. Atomic exchange makes repeated selections a single map entry.
static __global__ void mark_selected_rows(const int* ids, const int* steps, int* rows) {
    const int query = blockIdx.x;
    const int width = steps[4 * query + 3];
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        const int row = ids[2052 * query + i];
        atomicExch(rows + row, row);
    }
}

// Adapted from PolyStrata c297bf19c q4_qsa_attend_batch_kernel (MIT, see LICENSE).
// Horizon already has the causal IDs for each query. Only their union was
// staged, so never read padding, holes or another query's selection.
template <bool ReferenceOrder>
static __global__ void __launch_bounds__(256)
prefill_g8(const float* q, const half* keys, const half* vals,
           const int* ids, const int* steps, float* out) {
    constexpr int chunk = 64;
    const int row = blockIdx.y, kv = blockIdx.x, d = threadIdx.x;
    const int lane = d % 32, warp = d / 32, width = steps[4 * row + 3];
    const int base = row * 4096 + kv * 2048;
    __shared__ int cells[chunk];
    __shared__ float score[8][chunk], alpha[8], denom[8];
    __shared__ __align__(16) float weight[chunk][8];
    float query[8][8], acc[8] = {};
    // Each warp handles different keys but uses the same eight query heads.
#pragma unroll
    for (int h = 0; h < 8; ++h) {
#pragma unroll
        for (int j = 0; j < 8; ++j) query[h][j] = q[base + h * 256 + lane * 8 + j];
    }
    float peak = -CUDART_INF_F, sum = 0.f;
    for (int start = 0; start < width; start += chunk) {
        const int count = min(chunk, width - start);
        if (d < count) cells[d] = ids[row * 2052 + start + d];
        __syncthreads();
        for (int c = warp; c < count; c += 8) {
            const half* k = keys + (size_t(cells[c]) * 2 + kv) * 256 + lane * 8;
            const uint4 packed = *reinterpret_cast<const uint4*>(k);
            float dot[8] = {};
            if constexpr (ReferenceOrder) {
                // Use the eight-product expression of PolyStrata a5063ce43087
                // before the XOR reduction. An explicit chain of fmaf calls
                // can round a different product first.
                float key[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) key[j] = __half2float(reinterpret_cast<const half*>(&packed)[j]);
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    dot[h] += key[0] * query[h][0] + key[1] * query[h][1] + key[2] * query[h][2] +
                              key[3] * query[h][3] + key[4] * query[h][4] + key[5] * query[h][5] +
                              key[6] * query[h][6] + key[7] * query[h][7];
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float v = __half2float(reinterpret_cast<const half*>(&packed)[j]);
#pragma unroll
                    for (int h = 0; h < 8; ++h) dot[h] = fmaf(v, query[h][j], dot[h]);
                }
            }
            // Transpose the eight warp reductions. Each exchange halves
            // the number of heads per lane and doubles the covered dimensions.
#pragma unroll
            for (int groups = 4; groups; groups >>= 1) {
                const bool high = lane & (groups * 4);
#pragma unroll
                for (int j = 0; j < groups; ++j) {
                    const float keep = high ? dot[j + groups] : dot[j];
                    const float send = high ? dot[j] : dot[j + groups];
                    dot[j] = keep + __shfl_xor_sync(0xffffffffu, send, groups * 4);
                }
            }
            float t = dot[0];
            t += __shfl_xor_sync(0xffffffffu, t, 2);
            t += __shfl_xor_sync(0xffffffffu, t, 1);
            if (!(lane & 3)) score[lane / 4][c] = t * (1.f / 16.f);
        }
        __syncthreads();
        // One warp per head maintains online softmax across chunks.
        const float a = lane < count ? score[warp][lane] : -CUDART_INF_F;
        const float b = lane + 32 < count ? score[warp][lane + 32] : -CUDART_INF_F;
        float next = fmaxf(peak, fmaxf(a, b));
#pragma unroll
        for (int i = 16; i; i >>= 1) next = fmaxf(next, __shfl_xor_sync(0xffffffffu, next, i));
        const float scale = expf(peak - next);
        peak = next;
        const float wa = expf(a - peak), wb = expf(b - peak);
        weight[lane][warp] = wa;
        weight[lane + 32][warp] = wb;
        float mass = wa + wb;
#pragma unroll
        for (int i = 16; i; i >>= 1) mass += __shfl_xor_sync(0xffffffffu, mass, i);
        if (!lane) {
            sum = fmaf(sum, scale, mass);
            denom[warp] = sum;
            alpha[warp] = scale;
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 8; ++h) acc[h] *= alpha[h];
        for (int c = 0; c < count; ++c) {
            const float v = __half2float(vals[(size_t(cells[c]) * 2 + kv) * 256 + d]);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float4 w = *reinterpret_cast<const float4*>(&weight[c][4 * i]);
                acc[4*i]     = fmaf(w.x, v, acc[4*i]);
                acc[4*i + 1] = fmaf(w.y, v, acc[4*i + 1]);
                acc[4*i + 2] = fmaf(w.z, v, acc[4*i + 2]);
                acc[4*i + 3] = fmaf(w.w, v, acc[4*i + 3]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int h = 0; h < 8; ++h) out[base + h * 256 + d] = acc[h] / denom[h];
}

void q4_prefill_g8(void* stream, const float* q, const void* keys, const void* vals,
                   const int* ids, const int* steps, float* out, int n, bool reference_order) {
    auto st = static_cast<cudaStream_t>(stream);
    if (reference_order)
        prefill_g8<true><<<dim3(2, n), 256, 0, st>>>(
            q, static_cast<const half*>(keys), static_cast<const half*>(vals), ids, steps, out);
    else
        prefill_g8<false><<<dim3(2, n), 256, 0, st>>>(
            q, static_cast<const half*>(keys), static_cast<const half*>(vals), ids, steps, out);
}

void q4_mark_selected(void* stream, const int* ids, const int* steps, int n, int* rows) {
    mark_selected_rows<<<n, 256, 0, static_cast<cudaStream_t>(stream)>>>(ids, steps, rows);
}

// PolyStrata aa9fda40898f, based on Infernix / NInfer (Ian Ranson,
// Neroued and contributors) and Basalt, Apache-2.0. Select V2 on Ada.
// Both variants rank the nonnegative FP32 bit patterns used by select_groups.
// The cutoff is shared, but the wider variant streams scores a warp at a time.
namespace qsa_topk {
#include "qwen4_qsa_cluster.cuh"
constexpr int TK_T = 1024;
constexpr int TK_PER = 33;

__device__ __forceinline__ int block_excl_scan_1024(int v, int* s_warp, int& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        const int w = s_warp[lane];
        int z = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        s_warp[lane] = z - w;
        if (lane == 31) s_warp[32] = z;
    }
    __syncthreads();
    total = s_warp[32];
    const int r = s_warp[warp] + x - v;
    __syncthreads();
    return r;
}

__device__ __forceinline__ void choose_topk_digit(const int* bins, int target, int above,
                                                  int& digit, int& above_digit) {
    const int lane = threadIdx.x & 31;
    int h[8], loc = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        h[i] = bins[lane * 8 + i];
        loc += h[i];
    }
    int sfx = loc;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_down_sync(0xffffffffu, sfx, o);
        if (lane + o < 32) sfx += y;
    }
    int cum = above + sfx - loc;
    int d = -1, ca = 0;
#pragma unroll
    for (int i = 7; i >= 0; --i) {
        if (d < 0 && cum + h[i] >= target) {
            d = lane * 8 + i;
            ca = cum;
        }
        cum += h[i];
    }
    const unsigned hit = __ballot_sync(0xffffffffu, d >= 0);
    if (hit) {
        const int src = 31 - __clz(hit);
        d = __shfl_sync(0xffffffffu, d, src);
        ca = __shfl_sync(0xffffffffu, ca, src);
    } else {
        d = 0;
        ca = above + sfx - h[0];
    }
    if (lane == 0) {
        digit = d;
        above_digit = ca;
    }
}

template <bool Wide>
static __global__ void __launch_bounds__(TK_T)
select_live(const float* scores, int stride, const long long* live, int* ids, int* steps) {
    constexpr int top_blocks = 512, idx_block = 4;
    constexpr int PER = Wide ? 1 : TK_PER;
    __shared__ int hist[TK_T / 32][256];
    __shared__ int s_digit, s_above;
    const int qi = blockIdx.x;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int n_kv = int(*live) + qi + 1;
    const int nv = n_kv / idx_block, n_tail = n_kv % idx_block;
    int* out = ids + size_t(qi) * 2052;
    if (!t) {
        steps[qi * 4] = n_kv - 1;
        steps[qi * 4 + 1] = n_kv;
        steps[qi * 4 + 2] = nv;
        steps[qi * 4 + 3] = min(nv, top_blocks) * idx_block + n_tail;
    }
    if (nv <= top_blocks) {
        for (int j = t; j < n_kv; j += TK_T) out[j] = j;
        return;
    }
    if (t < n_tail) out[2048 + t] = nv * idx_block + t;
    const float* sc = scores + size_t(qi) * stride;
    const int per = (nv + TK_T - 1) / TK_T;
    const int b0 = t * per, b1 = min(b0 + per, nv);
    uint32_t key[PER];
    if constexpr (!Wide) {
#pragma unroll
        for (int j = 0; j < PER; ++j) key[j] = b0 + j < b1 ? __float_as_uint(sc[b0 + j]) : 0u;
    }
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        __syncwarp();
        const uint32_t mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        if constexpr (Wide) {
            for (int b = t; b < nv; b += TK_T) {
                const uint32_t k = __float_as_uint(sc[b]);
                if ((k & mask) == prefix) atomicAdd(&hist[warp][(k >> shift) & 255u], 1);
            }
        } else {
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                if (b0 + j >= b1) break;
                if ((key[j] & mask) == prefix) atomicAdd(&hist[warp][(key[j] >> shift) & 255u], 1);
            }
        }
        __syncthreads();
        if (t < 256) {
            int sum = 0;
#pragma unroll
            for (int w = 0; w < TK_T / 32; ++w) sum += hist[w][t];
            hist[0][t] = sum;
        }
        __syncthreads();
        if (warp == 0) choose_topk_digit(hist[0], top_blocks, above, s_digit, s_above);
        __syncthreads();
        prefix |= uint32_t(s_digit) << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = top_blocks - above;
    if constexpr (!Wide) {
        __shared__ int s_warp[33];
        int gt = 0, eq = 0;
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            if (b0 + j >= b1) break;
            if (key[j] > thr) ++gt;
            else if (key[j] == thr) ++eq;
        }
        int tot;
        const int eq_before = block_excl_scan_1024(eq, s_warp, tot);
        int my_eq = eq_budget - eq_before;
        if (my_eq < 0) my_eq = 0;
        if (my_eq > eq) my_eq = eq;
        const int sel = gt + my_eq;
        int wblk = block_excl_scan_1024(sel, s_warp, tot);
        int eq_left = my_eq;
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int b = b0 + j;
            if (b >= b1) break;
            bool take = false;
            if (key[j] > thr) take = true;
            else if (key[j] == thr && eq_left > 0) {
                take = true;
                --eq_left;
            }
            if (take) {
                const int base = wblk * idx_block;
                for (int c = 0; c < idx_block; ++c) out[base + c] = b * idx_block + c;
                ++wblk;
            }
        }
    } else {
        __shared__ int s_gt[32], s_eq[32];
        const int w0 = warp * 32 * per;
        const int w_end = min(nv, w0 + 32 * per);
        int gt = 0, eq = 0;
        for (int b = w0 + lane; b < w_end; b += 32) {
            const uint32_t k = __float_as_uint(sc[b]);
            if (k > thr) ++gt;
            else if (k == thr) ++eq;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            gt += __shfl_xor_sync(0xffffffffu, gt, o);
            eq += __shfl_xor_sync(0xffffffffu, eq, o);
        }
        if (lane == 0) {
            s_gt[warp] = gt;
            s_eq[warp] = eq;
        }
        __syncthreads();
        if (t == 0) {
            int eb = 0, sb = 0;
            for (int w2 = 0; w2 < TK_T / 32; ++w2) {
                const int g2 = s_gt[w2], e2 = s_eq[w2];
                const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
                s_gt[w2] = sb;
                s_eq[w2] = eb;
                sb += g2 + take;
                eb += e2;
            }
        }
        __syncthreads();
        int run_sel = s_gt[warp], run_eq = s_eq[warp];
        for (int r0 = w0; r0 < w_end; r0 += 32) {
            const int b = r0 + lane;
            const bool ok = b < w_end;
            const uint32_t k = ok ? __float_as_uint(sc[b]) : 0u;
            const int my_gt = (ok && k > thr) ? 1 : 0;
            const int my_eq = (ok && k == thr) ? 1 : 0;
            if (__ballot_sync(0xffffffffu, (my_gt | my_eq) != 0) == 0u) continue;
            int pe = my_eq;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, pe, o);
                if (lane >= o) pe += y;
            }
            const int left = eq_budget - (run_eq + pe - my_eq);
            const int take = (left > 0 && my_eq) ? 1 : 0;
            const int my_sel = my_gt + take;
            int ps = my_sel;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, ps, o);
                if (lane >= o) ps += y;
            }
            if (my_sel) {
                const int base = (run_sel + ps - 1) * idx_block;
                for (int c = 0; c < idx_block; ++c) out[base + c] = b * idx_block + c;
            }
            run_eq += __shfl_sync(0xffffffffu, pe, 31);
            run_sel += __shfl_sync(0xffffffffu, ps, 31);
        }
    }
}
} // namespace qsa_topk

void q4_cells(void* stream, const float* scores, int stride, const long long* live, int pos, int n,
              int* ids, int* steps, bool complete) {
    // Decode has only one or two blocks. Spread the long scan over more
    // warps while retaining contiguous ranges for chronological tie breaks.
    auto st = static_cast<cudaStream_t>(stream);
    static const int topk = [] {
        const char* v = std::getenv("STRATA_QSA_SELECT_V2_TOPK");
        if (v && !std::strcmp(v, "2")) return 2;
        return v && !std::strcmp(v, "1") ? 1 : 0;
    }();
    if (topk && live && complete && n > 0 && n <= 16) {
        using namespace qsa_topk;
#if CUDART_VERSION >= 12000
        if (topk == 2 && launch_cluster_topk(scores, stride, live, n, ids, steps, st)) {
            static const int logged = std::fprintf(stderr, "Qwen4 CUDA: QSA cluster top-k active\n");
            (void) logged;
            return;
        }
#endif
        if (stride <= TK_T * TK_PER) {
            select_live<false><<<n, TK_T, 0, st>>>(scores, stride, live, ids, steps);
            static const int logged = std::fprintf(stderr, "Qwen4 CUDA: QSA register top-k active\n");
            (void) logged;
        } else {
            select_live<true><<<n, TK_T, 0, st>>>(scores, stride, live, ids, steps);
            static const int logged = std::fprintf(stderr, "Qwen4 CUDA: QSA wide top-k active\n");
            (void) logged;
        }
        return;
    }
    if (n <= 2 && stride >= 4096)
        compact_cells<512><<<n, 512, 0, st>>>(scores, stride, live, pos, ids, steps, complete);
    else
        compact_cells<256><<<n, 256, 0, st>>>(scores, stride, live, pos, ids, steps, complete);
}
} // namespace strata::poly
#endif

#ifdef STRATA_ARV_CUDA
#include "qwen4_deferred.cuh"
#endif
