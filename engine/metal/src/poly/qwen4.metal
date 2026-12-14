// Shared Metal/CUDA operations for Qwen4-35B. One group per stream or token.
// The host checks the fixed geometry before dispatch.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define HALF half
#define BITS(x) as_type<uint>(x)
#define WARP_SUM(x) simd_sum(x)
#define PTR device
#define LOCAL threadgroup
#define SYNC threadgroup_barrier(mem_flags::mem_threadgroup)
#define ENTRY                                                                                                          \
    kernel void q4_op(constant Q4Args& a [[buffer(0)]], uint i [[thread_position_in_threadgroup]],                     \
                      uint b [[threadgroup_position_in_grid]])
#else
#define HALF __half
#define BITS(x) __float_as_uint(x)
__device__ float warp_sum(float x) {
    for (int d = 16; d; d /= 2)
        x += __shfl_down_sync(0xffffffff, x, d);
    return x;
}
#define WARP_SUM(x) warp_sum(x)
#define PTR
#define LOCAL __shared__
#define SYNC __syncthreads()
#define ENTRY __global__ void q4_op(Q4Args a)
#endif
struct Q4Args {
    PTR float *x, *y, *z, *w, *u, *v;
#ifdef __METAL_VERSION__
    device float* value_scales;
#endif
    int op, n, pos, stride;
    float theta;
};
// Metal stores Q8_0 codes and one half scale per 32 consecutive channels
// in separate growing buffers. A null scale selects the original FP16 layout.
#ifdef __METAL_VERSION__
inline float q4_kv(device const float* data, device const float* scales, uint index) {
    if (scales)
        return float(((device const char*)data)[index]) * float(((device const half*)scales)[index / 32]);
    return float(((device const half*)data)[index]);
}
#else
#define q4_kv(data, scales, index) float(((PTR HALF*)(data))[index])
#endif
ENTRY {
#ifndef __METAL_VERSION__
    unsigned i = threadIdx.x, b = blockIdx.x;
    // CUDA graph replay supplies the live window position for index updates.
    if ((a.op == 6 || a.op == 7 || a.op == 8) && a.v)
        a.pos = int(*reinterpret_cast<const long long*>(a.v));
#endif
    LOCAL float tmp[256];
    const unsigned h = b % 4, t = b / 4, base = b * 2048;
    if (a.op == 0 || a.op == 4) {
        // Independent RMS per stream. The learned scale differs across streams.
        float sum = 0;
        for (unsigned j = i; j < 2048; j += 256) {
            float x = a.x[base + j];
            sum += x * (a.op == 0 ? x : a.y[base + j]);
        }
        tmp[i] = sum;
        SYNC;
        for (unsigned d = 128; d; d /= 2) {
            if (i < d)
                tmp[i] += tmp[i + d];
            SYNC;
        }
        if (a.op == 0) {
            float s = 1.f / sqrt(tmp[0] / 2048.f + 1.e-6f);
            for (unsigned j = i; j < 2048; j += 256)
                a.z[base + j] = a.x[base + j] * s * a.y[h * 2048 + j];
        } else {
            float s = tmp[0] / sqrt(2048.f);
            float g = s == 0 ? 0 : copysign(sqrt(fmax(fabs(s), 1.e-6f)), s);
            for (unsigned j = i; j < 2048; j += 256)
                a.z[base + j] = a.w[t * 2048 + j] / (1.f + exp(-g));
        }
    } else if (a.op == 1) { // LowSilu
        float x = .25f * a.x[b * 256 + i];
        a.x[b * 256 + i] = x / (1.f + exp(-x));
    } else if (a.op == 2) { // MixStreams
        for (unsigned j = i; j < 2048; j += 256) {
            float s = 0;
            for (unsigned k = 0; k < 4; ++k) {
                unsigned p = b * 8192 + k * 2048 + j;
                s += a.x[p] / (1.f + exp(-a.y[p]));
            }
            a.z[b * 2048 + j] = .25f * s;
        }
    } else if (a.op == 3) { // Inject
        float s = 2.f / (1.f + exp(-.25f * a.y[b]));
        for (unsigned j = i; j < 2048; j += 256)
            a.x[base + j] += s * a.z[t * 2048 + j];
    } else if (a.op == 5) { // PleConv
        // Dilated causal convolution. Each lane owns its channel's nine samples.
        unsigned j = b * 256 + i;
        for (int r = 0; r < a.n; ++r) {
            float sum = a.w[4 * j + 3] * a.y[r * 8192 + j];
            for (int k = 0; k < 3; ++k)
                sum += a.w[4 * j + k] * a.u[3 * k * 8192 + j];
            for (int k = 0; k < 8; ++k)
                a.u[k * 8192 + j] = a.u[(k + 1) * 8192 + j];
            a.u[8 * 8192 + j] = a.y[r * 8192 + j];
            a.x[r * 8192 + j] += a.z[r * 8192 + j] + sum / (1.f + exp(-sum));
        }
    } else if (a.op == 6) { // StoreIndex
        // Keep the raw keys. A rejected token can complete a pool, but its
        // summary is invisible until the replacement fourth key overwrites it.
        a.y[(a.pos + b) * 256 + i] = i < 128 ? float(HALF(a.x[b * 128 + i])) : 0.f;
    } else if (a.op == 7) { // PoolIndex
        unsigned end = a.pos + b;
        if ((end & 3) != 3)
            return;
        unsigned first = end - 3;
        float x = 0;
        if (i < 128)
            for (unsigned j = 0; j < 4; ++j)
                x += .25f * a.x[(first + j) * 256 + i];
        tmp[i] = x * x;
        SYNC;
        for (unsigned d = 64; d; d /= 2) {
            if (i < d)
                tmp[i] += tmp[i + d];
            SYNC;
        }
        float inv = 1.f / sqrt(tmp[0] / 128.f + 1.e-6f);
        SYNC;
        if (i < 128)
            tmp[i] = x * inv * a.y[i];
        SYNC;
        if (i < 128) {
            float y = tmp[i];
            if (i < 64) {
                float angle = float(first) * pow(a.theta, float(i % 32));
                y = y * cos(angle) + (i < 32 ? -tmp[i + 32] : tmp[i - 32]) * sin(angle);
            }
            a.x[end * 256 + 128 + i] = y;
        }
    } else if (a.op == 8) { // ScorePools
        // Sum the four rectified index scores. The common positive scale
        // cancels in top-k. The current pool always attends causally.
        unsigned row = b / a.stride, pool = b % a.stride;
        if (pool >= (a.pos + row) / 4)
            return;
        unsigned lane = i % 32, head = i / 32;
        float dot = 0;
        if (head < 4)
            for (unsigned j = lane; j < 128; j += 32)
                dot += a.x[row * 512 + head * 128 + j] * a.y[(4 * pool + 3) * 256 + 128 + j];
        dot = WARP_SUM(dot);
        if (!lane)
            tmp[head] = fmax(dot, 0.f);
        SYNC;
        if (!i)
            a.z[b] = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    } else if (a.op == 9) { // SelectPools
        // Nonnegative float bit patterns sort in unsigned order. Resolve
        // ties by pool index so that exactly 512 complete pools survive.
        unsigned count = (a.pos + b) / 4;
        PTR float* scores = a.x + b * a.stride;
        if (count <= 512) {
            for (unsigned j = i; j < count; j += 256)
                scores[j] = 1;
            return;
        }
        unsigned threshold = 0, rank = 512;
        for (unsigned bit = 0x40000000u; bit; bit >>= 1) {
            unsigned candidate = threshold | bit, hits = 0;
            for (unsigned j = i; j < count; j += 256)
                hits += BITS(scores[j]) >= candidate;
            tmp[i] = float(hits);
            SYNC;
            for (unsigned d = 128; d; d /= 2) {
                if (i < d)
                    tmp[i] += tmp[i + d];
                SYNC;
            }
            if (tmp[0] >= float(rank))
                threshold = candidate;
            SYNC;
        }
        if (!i) {
            for (unsigned j = 0; j < count; ++j)
                if (BITS(scores[j]) > threshold)
                    --rank;
            for (unsigned j = 0; j < count; ++j) {
                unsigned v = BITS(scores[j]);
                bool tie = v == threshold && rank > 0;
                scores[j] = (v > threshold || tie) ? 1.f : 0.f;
                if (tie)
                    --rank;
            }
        }
    } else if (a.op == 10) { // ScoreKeys
        unsigned tiles = (a.stride + 7) / 8, head = b / tiles, row = head / 16;
        unsigned cell = (b % tiles) * 8 + i / 32, lane = i % 32;
        if (cell > a.pos + row)
            return;
        unsigned pools = (a.stride + 3) / 4;
        bool live = cell / 4 == (a.pos + row) / 4 || a.z[row * pools + cell / 4] > 0;
        float dot = 0;
        if (live)
            for (unsigned j = lane; j < 256; j += 32)
                dot += a.x[head * 256 + j] * q4_kv(a.y, a.v, cell * 512 + (head % 16) / 8 * 256 + j);
        dot = WARP_SUM(dot);
        if (!lane)
            a.w[head * a.stride + cell] = live ? dot / 16.f : -INFINITY;
    } else if (a.op == 12) { // JoinDraft
        for (unsigned j = i; j < 2048; j += 256) {
            a.z[b * 4096 + j] = a.x[t * 2048 + j];
            a.z[b * 4096 + 2048 + j] = a.y[base + j];
        }
    } else if (a.op == 11) { // SumValues
        unsigned count = a.pos + b / 16 + 1;
        PTR float* scores = a.x + b * a.stride;
        float mx = -INFINITY;
        for (unsigned j = i; j < count; j += 256)
            mx = fmax(mx, scores[j]);
        tmp[i] = mx;
        SYNC;
        for (unsigned d = 128; d; d /= 2) {
            if (i < d)
                tmp[i] = fmax(tmp[i], tmp[i + d]);
            SYNC;
        }
        mx = tmp[0];
        SYNC;
        float denom = 0;
        for (unsigned j = i; j < count; j += 256) {
            float w = exp(scores[j] - mx);
            scores[j] = w;
            denom += w;
        }
        tmp[i] = denom;
#ifdef __METAL_VERSION__
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
#else
        SYNC;
#endif
        for (unsigned d = 128; d; d /= 2) {
            if (i < d)
                tmp[i] += tmp[i + d];
            SYNC;
        }
        float sum = 0;
        for (unsigned j = 0; j < count; ++j)
            if (scores[j] > 0)
                sum += scores[j] * q4_kv(a.y, a.v, j * 512 + (b % 16) / 8 * 256 + i);
        a.z[b * 256 + i] = sum / tmp[0];
    }
}

#ifdef __METAL_VERSION__
// Like Strata's prompt convolution, each output reads its four taps
// directly. The caller publishes the last nine rows after this dispatch.
kernel void q4_ple_rows(constant Q4Args& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    uint t = i / 8192, j = i % 8192;
    float sum = a.w[j * 4 + 3] * a.y[i];
    for (uint k = 0; k < 3; ++k) {
        uint r = t + 3 * k;
        float x = r < 9 ? a.u[r * 8192 + j] : a.y[(r - 9) * 8192 + j];
        sum += a.w[j * 4 + k] * x;
    }
    a.x[i] += a.z[i] + sum / (1.f + exp(-sum));
}

// Tile the index product like Strata's qsa_score_mm, directly on Poly's
// interleaved summaries. Keep the four FP32 lane reductions and head order
// of ScorePools: rounding a close score can change the selected KV rows.
kernel void q4_score_tile(constant Q4Args& a [[buffer(0)]], uint b [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint tiles = (a.stride + 7) / 8, first = (b / tiles) * 4, pool = (b % tiles) * 8 + sg;
    uint end = min(first + 4, uint(a.n));
    if (pool >= (a.pos + end - 1) / 4) return;
    device const float* summary = a.y + (4 * pool + 3) * 256 + 128;
    float key[4];
    for (uint j = 0; j < 4; ++j) key[j] = summary[lane + j * 32];
    for (uint t = first; t < end; ++t) {
        if (pool >= (a.pos + t) / 4) continue;
        float score = 0;
        for (uint h = 0; h < 4; ++h) {
            float dot = 0;
            for (uint j = 0; j < 4; ++j)
                dot += a.x[t * 512 + h * 128 + lane + j * 32] * key[j];
            score += max(simd_sum(dot), 0.f);
        }
        if (!lane) a.z[t * a.stride + pool] = score;
    }
}

// Select 512 complete pools by four radix passes over nonnegative scores.
// Prefix sums preserve chronological order, including ties at the cutoff.
kernel void q4_select(constant Q4Args& a [[buffer(0)]], uint i [[thread_position_in_threadgroup]],
                      uint b [[threadgroup_position_in_grid]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint totals[8], chosen[2];
    const uint count = (a.pos + b) / 4, sg = i / 32;
    device float* scores = a.x + b * a.stride;
    device uint* ids = (device uint*)a.y + b * 512;
    uint prefix = 0, mask = 0, need = 512;
    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = i; j < count; j += 256) {
            uint k = as_type<uint>(scores[j]);
            if ((k & mask) == prefix)
                atomic_fetch_add_explicit(&hist[(k >> shift) & 255], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n = atomic_load_explicit(&hist[255 - i], memory_order_relaxed);
        uint above = simd_prefix_exclusive_sum(n);
        if (i % 32 == 31)
            totals[sg] = above + n;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < sg; ++j)
            above += totals[j];
        if (above < need && above + n >= need) {
            chosen[0] = 255 - i;
            chosen[1] = need - above;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= chosen[0] << shift;
        mask |= 255u << shift;
        need = chosen[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint lo = uint(ulong(count) * i / 256), hi = uint(ulong(count) * (i + 1) / 256);
    uint equal = 0, greater = 0;
    for (uint j = lo; j < hi; ++j) {
        uint k = as_type<uint>(scores[j]);
        equal += k == prefix;
        greater += k > prefix;
    }
    uint before = simd_prefix_exclusive_sum(equal);
    if (i % 32 == 31)
        totals[sg] = before + equal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < sg; ++j)
        before += totals[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint take = min(equal, need - min(need, before));
    uint offset = simd_prefix_exclusive_sum(greater + take);
    if (i % 32 == 31)
        totals[sg] = offset + greater + take;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < sg; ++j)
        offset += totals[j];
    for (uint j = lo; j < hi; ++j) {
        uint k = as_type<uint>(scores[j]);
        if (k > prefix || (k == prefix && take)) {
            ids[offset++] = j;
            if (k == prefix)
                --take;
        }
    }
}

// Each group reads eight selected pools. The last also reads the causal tail.
// Keep the local softmax maximum and denominator for the cross-group merge.
kernel void q4_partial(constant Q4Args& a [[buffer(0)]], uint i [[thread_position_in_threadgroup]],
                       uint b [[threadgroup_position_in_grid]]) {
    const uint tiles = a.stride, head = b / tiles, part = b % tiles, pos = a.pos + head / 16;
    const uint lo = (pos + 1) * part / tiles;
    const uint n = a.w ? 32 + (part == 63 ? pos % 4 + 1 : 0) : (pos + 1) * (part + 1) / tiles - lo;
    const uint lane = i % 32;
    const uint offset = (head % 16) / 8 * 256;
    device float* out = a.u + b * 258;
    threadgroup uint cell[36];
    threadgroup float score[36];
    if (i < n) {
        if (!a.w)
            cell[i] = lo + i;
        else {
            device uint* ids = (device uint*)a.w + (head / 16) * 512 + part * 8;
            cell[i] = i < 32 ? ids[i / 4] * 4 + i % 4 : pos / 4 * 4 + i - 32;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = i / 32; j < n; j += 8) {
        float dot = 0;
        for (uint k = lane; k < 256; k += 32)
            dot += a.x[head * 256 + k] * q4_kv(a.y, a.v, cell[j] * 512 + offset + k);
        dot = simd_sum(dot);
        if (!lane)
            score[j] = dot / 16.f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = lane < n ? score[lane] : -INFINITY;
    if (lane + 32 < n)
        mx = max(mx, score[lane + 32]);
    mx = simd_max(mx);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < n)
        score[i] = exp(score[i] - mx);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0, denom = 0;
    for (uint j = 0; j < n; ++j) {
        sum += score[j] * q4_kv(a.z, a.value_scales, cell[j] * 512 + offset + i);
        denom += score[j];
    }
    out[i] = sum;
    if (!i) {
        out[256] = mx;
        out[257] = denom;
    }
}

// Like Strata's qsa_attn, share each KV read across its eight query heads.
// Keep Poly's chronological cell order and partial layout for q4_merge.
kernel void q4_sparse_group(constant Q4Args& a [[buffer(0)]], uint i [[thread_position_in_threadgroup]],
                            uint b [[threadgroup_position_in_grid]]) {
    uint tile = b % 64, kv = b / 64, row = kv / 2, pos = a.pos + row;
    uint n = 32 + (tile == 63 ? pos % 4 + 1 : 0), lane = i % 32, sg = i / 32;
    device const uint* ids = (device const uint*)a.w + row * 512 + tile * 8;
    const uint offset = (kv % 2) * 256;
    threadgroup uint cell[36];
    // Strata qsa_attn stages the eight query heads once per KV tile.
    threadgroup float query[8][256];
    for (uint h = 0; h < 8; ++h) query[h][i] = a.x[(kv * 8 + h) * 256 + i];
    threadgroup float score[8][36], peak[8], denom[8];
    if (i < n) cell[i] = i < 32 ? ids[i / 4] * 4 + i % 4 : pos / 4 * 4 + i - 32;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = sg; j < n; j += 8) {
        float dot[8] = {};
        for (uint k = lane; k < 256; k += 32) {
            float x = q4_kv(a.y, a.v, cell[j] * 512 + offset + k);
            for (uint h = 0; h < 8; ++h)
                dot[h] += query[h][k] * x;
        }
        for (uint h = 0; h < 8; ++h) {
            float d = simd_sum(dot[h]);
            if (!lane) score[h][j] = d / 16.f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = score[sg][lane];
    if (lane + 32 < n) mx = max(mx, score[sg][lane + 32]);
    mx = simd_max(mx);
    for (uint j = lane; j < n; j += 32) score[sg][j] = exp(score[sg][j] - mx);
    if (!lane) peak[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < 8) {
        float d = 0;
        for (uint j = 0; j < n; ++j) d += score[i][j];
        denom[i] = d;
    }
    float sum[8] = {};
    for (uint j = 0; j < n; ++j) {
        float v = q4_kv(a.z, a.value_scales, cell[j] * 512 + offset + i);
        for (uint h = 0; h < 8; ++h) sum[h] += score[h][j] * v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 0; h < 8; ++h) {
        device float* out = a.u + ((kv * 8 + h) * 64 + tile) * 258;
        out[i] = sum[h];
        if (!i) { out[256] = peak[h]; out[257] = denom[h]; }
    }
}

kernel void q4_merge(constant Q4Args& a [[buffer(0)]], uint i [[thread_position_in_threadgroup]],
                     uint b [[threadgroup_position_in_grid]]) {
    const uint tiles = a.stride;
    device float* p = a.x + b * tiles * 258;
    threadgroup float weight[64];
    float mx = -INFINITY;
    for (uint j = i % 32; j < tiles; j += 32)
        mx = max(mx, p[j * 258 + 256]);
    mx = simd_max(mx);
    if (i < tiles)
        weight[i] = exp(p[i * 258 + 256] - mx);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0, denom = 0;
    for (uint j = 0; j < tiles; ++j) {
        sum += weight[j] * p[j * 258 + i];
        denom += weight[j] * p[j * 258 + 257];
    }
    // As in Strata qsa_merge, apply the output gate while the value is
    // still in registers. The standalone attention check omits the gate.
    float y = sum / denom;
    if (a.z) y /= 1.f + exp(-a.z[b * 512 + i]);
    a.y[b * 256 + i] = y;
}

// Strata's Q8_0 unit (quant.metal), applied directly to Poly's float rows.
// GGUF only guarantees two-byte alignment within a 34-byte block.
inline float q4_q8_dot(device const ushort* w, device const float4* x) {
    // Strata units.metal unit_combine<32> keeps four independent FMA chains.
    float4 sums = 0;
    for (uint j = 0; j < 4; ++j) {
        float4 lo = float4(as_type<char4>(ushort2(w[1 + 2 * j], w[2 + 2 * j])));
        float4 hi = float4(as_type<char4>(ushort2(w[9 + 2 * j], w[10 + 2 * j])));
        sums = fma(float4(lo.xy, hi.xy), float4(x[j].xy, x[j + 4].xy), sums);
        sums = fma(float4(lo.zw, hi.zw), float4(x[j].zw, x[j + 4].zw), sums);
    }
    float scale = float(as_type<half>(w[0]));
    return scale * (sums.x + sums.y) + scale * (sums.z + sums.w);
}

// Both verification rows use the same packed block. Decode it once and
// keep independent accumulators, in the same order as q4_q8_dot.
inline float2 q4_pair_dot(device const ushort* w, device const float4* x, uint stride) {
    float4 s[2] = {0, 0};
    for (uint j = 0; j < 4; ++j) {
        float4 lo = float4(as_type<char4>(ushort2(w[1 + 2 * j], w[2 + 2 * j])));
        float4 hi = float4(as_type<char4>(ushort2(w[9 + 2 * j], w[10 + 2 * j])));
        for (uint t = 0; t < 2; ++t) {
            device const float4* v = x + t * stride;
            s[t] = fma(float4(lo.xy, hi.xy), float4(v[j].xy, v[j + 4].xy), s[t]);
            s[t] = fma(float4(lo.zw, hi.zw), float4(v[j].zw, v[j + 4].zw), s[t]);
        }
    }
    float d = float(as_type<half>(w[0]));
    return float2(d * (s[0].x + s[0].y) + d * (s[0].z + s[0].w), d * (s[1].x + s[1].y) + d * (s[1].z + s[1].w));
}

kernel void q4_dense_pair(constant Q4Args& a [[buffer(0)]], uint i [[thread_position_in_threadgroup]],
                          uint b [[threadgroup_position_in_grid]]) {
    uint lanes = a.pos <= 640 ? 32 : 16, row = b * (128 / lanes) + i / lanes, blocks = a.stride / 32;
    float2 sum = 0;
    if (row < uint(a.pos)) {
        device const ushort* w = (device const ushort*)a.x + ulong(row) * blocks * 17;
        for (uint j = i % lanes; j < blocks; j += lanes)
            sum += q4_pair_dot(w + 17 * j, (device const float4*)a.y + 8 * j, a.stride / 4);
    }
    for (uint d = lanes / 2; d; d /= 2)
        sum += simd_shuffle_xor(sum, d);
    if (row < uint(a.pos) && !(i % lanes)) {
        a.z[row] = sum.x;
        a.z[a.pos + row] = sum.y;
    }
}

// Window::gemv uses 16 lanes per ordinary output and 32 for narrow matrices.
kernel void q4_dense_q8(constant Q4Args& a [[buffer(0)]], uint i [[thread_position_in_threadgroup]],
                        uint b [[threadgroup_position_in_grid]]) {
    const uint rows = a.pos, lanes = rows <= 640 ? 32 : 16, tile = 128 / lanes;
    const uint groups = (rows + tile - 1) / tile;
    const uint token = b / groups, row = b % groups * tile + i / lanes;
    const uint blocks = a.stride / 32;
    float acc = 0;
    if (row < rows) {
        device const ushort* w = (device const ushort*)a.x + ulong(row) * blocks * 17;
        device const float4* x = (device const float4*)(a.y + token * a.stride);
        for (uint u = i % lanes; u < blocks; u += lanes)
            acc += q4_q8_dot(w + 17 * u, x + 8 * u);
    }
    for (uint d = lanes / 2; d; d /= 2)
        acc += simd_shuffle_xor(acc, d);
    if (row < rows && !(i % lanes))
        a.z[token * rows + row] = acc;
}

// Window::layer's M4 expert tiles. Read two adjacent 32-value subblocks
// from a common packed byte plane. Each has its own scale and minimum.
template <bool Five, bool Pair>
inline float2 q4_k64_rows(device const uchar* block, uint pair, device const float4* x, uint stride) {
    device const uchar* sc = block + 4;
    device const uint* q = (device const uint*)(block + (Five ? 48 : 16)) + pair * 8;
    device const uint* high = (device const uint*)(block + 16);
    float2 sum = 0;
    for (uint side = 0; side < 2; ++side) {
        uint k = 2 * pair + side;
        uint scale = k < 4 ? sc[k] & 63 : (sc[k + 4] & 15) | ((sc[k - 4] >> 6) << 4);
        uint bias = k < 4 ? sc[k + 4] & 63 : (sc[k + 4] >> 4) | ((sc[k] >> 6) << 4);
        float4 dot = 0, xs = 0, dot1 = 0, xs1 = 0;
        for (uint j = 0; j < 8; ++j) {
            uint codes = (q[j] >> (4 * side)) & 0x0f0f0f0fu;
            if (Five)
                codes |= ((high[j] >> k) & 0x01010101u) << 4;
            float4 v = x[8 * side + j];
            dot = fma(float4(as_type<uchar4>(codes)), v, dot);
            xs += v;
            if (Pair) {
                float4 next = x[stride + 8 * side + j];
                dot1 = fma(float4(as_type<uchar4>(codes)), next, dot1);
                xs1 += next;
            }
        }
        device const half* d = (device const half*)block;
        float4 p = float(d[0]) * float(scale) * dot - float(d[1]) * float(bias) * xs;
        sum.x += (p.x + p.y) + (p.z + p.w);
        if (Pair) {
            float4 p1 = float(d[0]) * float(scale) * dot1 - float(d[1]) * float(bias) * xs1;
            sum.y += (p1.x + p1.y) + (p1.z + p1.w);
        }
    }
    return sum;
}

template <bool Five> inline float q4_k64(device const uchar* block, uint pair, device const float4* x) {
    return q4_k64_rows<Five, false>(block, pair, x, 0).x;
}

template <bool Five>
kernel void q4_down_pair_impl(constant Q4Args& a [[buffer(0)]], uint i [[thread_position_in_threadgroup]],
                              uint row [[threadgroup_position_in_grid]]) {
    device const uchar* w = (device const uchar*)(row < 256 ? a.x : a.y);
    device const float4* x = (device const float4*)a.z;
    threadgroup float2 part[8];
    float2 v;
    if (Five)
        v = q4_k64_rows<true, true>(w + ((row % 256) * 32 + i / 4) * 176, i % 4, x + 16 * i, 2048);
    else
        v = q4_pair_dot((device const ushort*)w + ((row % 256) * 256 + i) * 17, x + 8 * i, 2048);
    v = simd_sum(v);
    if (!(i % 32))
        part[i / 32] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!i) {
        v = 0;
        for (uint k = 0; k < (Five ? 4 : 8); ++k)
            v += part[k];
        if (row < 256) {
            v *= .25f;
            v /= 1.f + exp(-v);
            a.w[row] = v.x;
            a.w[256 + row] = v.y;
        } else {
            a.u[row - 256] = v.x;
            a.u[4 + row - 256] = v.y;
        }
    }
}

template <bool Five>
kernel void q4_up_pair_impl(constant Q4Args& a [[buffer(0)]], uint i [[thread_position_in_threadgroup]],
                            uint b [[threadgroup_position_in_grid]]) {
    uint d = b * 16, c = i / 64, j = (i / 4) % 16, lane = i % 4;
    uint row = c * 2048 + d + j;
    device const float4* x = (device const float4*)a.y;
    float2 v;
    if (Five)
        v = q4_k64_rows<true, true>((device const uchar*)a.x + row * 176, lane, x + 16 * lane, 64);
    else {
        device const ushort* w = (device const ushort*)a.x + row * 8 * 17;
        v = q4_pair_dot(w + 17 * lane, x + 8 * lane, 64) + q4_pair_dot(w + 17 * (lane + 4), x + 8 * (lane + 4), 64);
    }
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    threadgroup float2 gate[64];
    if (!lane)
        gate[c * 16 + j] = 1.f / (1.f + exp(-v));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < 16) {
        float2 sum = 0;
        for (uint k = 0; k < 4; ++k) {
            uint off = k * 2048 + d + i;
            sum = fma(float2(a.z[off], a.z[8192 + off]), gate[k * 16 + i], sum);
        }
        a.w[d + i] = .25f * sum.x;
        a.w[2048 + d + i] = .25f * sum.y;
    }
}

template [[host_name("q4_down_pair_5")]] kernel decltype(q4_down_pair_impl<true>) q4_down_pair_impl<true>;
template [[host_name("q4_down_pair")]] kernel decltype(q4_down_pair_impl<false>) q4_down_pair_impl<false>;
template [[host_name("q4_up_pair_5")]] kernel decltype(q4_up_pair_impl<true>) q4_up_pair_impl<true>;
template [[host_name("q4_up_pair")]] kernel decltype(q4_up_pair_impl<false>) q4_up_pair_impl<false>;

// Adapted from Strata gr.metal gr_down_f<8,8> and gr_up_f. Each down
// row spans eight SIMD groups. The last four rows produce the injection.
template <bool Five> kernel void q4_hc_down_impl(constant Q4Args& a [[buffer(0)]], uint i [[thread_position_in_threadgroup]],
                       uint b [[threadgroup_position_in_grid]]) {
    const uint row = b % a.pos, t = b / a.pos;
    device const uchar* weights = (device const uchar*)(row < 256 ? a.x : a.y);
    device const float4* x = (device const float4*)(a.z + t * 8192);
    threadgroup float part[8];
    float dot;
    if (Five) {
        // A row spans 32 blocks of four 64-value slices.
        dot = q4_k64<true>(weights + ((row % 256) * 32 + i / 4) * 176, i % 4, x + 16 * i);
    } else {
        device const ushort* w = (device const ushort*)weights + (row % 256) * 256 * 17;
        dot = q4_q8_dot(w + 17 * i, x + 8 * i);
    }
    dot = simd_sum(dot);
    if (!(i % 32))
        part[i / 32] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!i) {
        float v = 0;
        for (uint k = 0; k < (Five ? 4 : 8); ++k)
            v += part[k];
        if (row < 256) {
            v *= .25f;
            a.w[t * 256 + row] = v / (1.f + exp(-v));
        } else
            a.u[t * 4 + row - 256] = v;
    }
}

// Four lanes per up row. Mix sixteen output channels in the same dispatch.
template <bool Five> kernel void q4_hc_up_impl(constant Q4Args& a [[buffer(0)]], uint i [[thread_position_in_threadgroup]],
                     uint b [[threadgroup_position_in_grid]]) {
    const uint t = b / 128, d = (b % 128) * 16, c = i / 64, j = (i / 4) % 16, lane = i % 4;
    const uint row = c * 2048 + d + j;
    device const float4* x = (device const float4*)(a.y + t * 256);
    float v;
    if (Five)
        v = q4_k64<true>((device const uchar*)a.x + row * 176, lane, x + 16 * lane);
    else {
        device const ushort* w = (device const ushort*)a.x + row * 8 * 17;
        v = q4_q8_dot(w + 17 * lane, x + 8 * lane) + q4_q8_dot(w + 17 * (lane + 4), x + 8 * (lane + 4));
    }
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    threadgroup float gate[64];
    if (!lane)
        gate[c * 16 + j] = 1.f / (1.f + exp(-v));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < 16) {
        float sum = 0;
        for (uint k = 0; k < 4; ++k)
            sum = fma(a.z[t * 8192 + k * 2048 + d + i], gate[k * 16 + i], sum);
        a.w[t * 2048 + d + i] = .25f * sum;
    }
}

template [[host_name("q4_hc_down")]] kernel decltype(q4_hc_down_impl<false>) q4_hc_down_impl<false>;
template [[host_name("q4_hc_down_5")]] kernel decltype(q4_hc_down_impl<true>) q4_hc_down_impl<true>;
template [[host_name("q4_hc_up")]] kernel decltype(q4_hc_up_impl<false>) q4_hc_up_impl<false>;
template [[host_name("q4_hc_up_5")]] kernel decltype(q4_hc_up_impl<true>) q4_hc_up_impl<true>;

// Q6_K stores two 128-value halves, each with four 32-value planes.
// Its 210-byte block stride only guarantees two-byte alignment.
template <bool Pair> inline float2 q6_dot(device const uchar* block, uint pair, device const float4* x, uint stride) {
    device const char* scales = (device const char*)(block + 192);
    float2 sum = 0;
    for (uint side = 0; side < 2; ++side) {
        uint plane = (pair % 2) * 2 + side;
        device const uchar* low = block + (pair / 2) * 64 + (plane % 2) * 32;
        device const uchar* high = block + 128 + (pair / 2) * 32;
        for (uint halfrow = 0; halfrow < 2; ++halfrow) {
            float4 acc = 0, other = 0;
            for (uint j = 0; j < 4; ++j) {
                uint off = 16 * halfrow + 4 * j;
                uchar4 l = uchar4(low[off], low[off + 1], low[off + 2], low[off + 3]);
                uchar4 h = uchar4(high[off], high[off + 1], high[off + 2], high[off + 3]);
                uchar4 q = ((l >> (plane >= 2 ? 4 : 0)) & 15) | (((h >> (2 * plane)) & 3) << 4);
                const uint k = side * 8 + halfrow * 4 + j;
                acc = fma(float4(q) - 32.f, x[k], acc);
                if (Pair) other = fma(float4(q) - 32.f, x[stride + k], other);
            }
            float scale = float(scales[pair * 4 + side * 2 + halfrow]);
            sum.x += scale * (acc.x + acc.y + acc.z + acc.w);
            if (Pair) sum.y += scale * (other.x + other.y + other.z + other.w);
        }
    }
    return float(*(device const half*)(block + 208)) * sum;
}

inline float q6_dot64(device const uchar* block, uint pair, device const float4* x) {
    return q6_dot<false>(block, pair, x, 0).x;
}

// Read neighbouring bytes together. Sixteen lanes cover a Q6_K block,
// each applying both low nibbles and all four pairs of high bits.
// Verification shares each unpacked weight, with the single-row reduction order.
template <bool Pair>
kernel void q4_dense_k(constant Q4Args& a [[buffer(0)]], uint i [[thread_position_in_threadgroup]],
                       uint b [[threadgroup_position_in_grid]]) {
    uint row = b * 8 + i / 16, lane = i % 16;
    if (row >= uint(a.pos))
        return;
    uint blocks = a.stride / 256, side = lane / 8, col = lane % 8;
    device const uchar* w = (device const uchar*)a.x + ulong(row) * blocks * 210;
    device const float4* x = (device const float4*)a.y + side * 32 + col;
    float2 sum = 0;
    for (uint j = 0; j < blocks; ++j, w += 210, x += 64) {
        device const packed_ushort2* low = (device const packed_ushort2*)(w + side * 64);
        device const packed_ushort2* high = (device const packed_ushort2*)(w + 128 + side * 32);
        uint l = as_type<uint>(ushort2(low[col])), r = as_type<uint>(ushort2(low[col + 8]));
        uint h = as_type<uint>(ushort2(high[col]));
        uint bits[4] = {l, r, l >> 4, r >> 4};
        device const char* sc = (device const char*)(w + 192 + side * 8 + col / 4);
        float2 v = 0;
        for (uint plane = 0; plane < 4; ++plane) {
            uint code = (bits[plane] & 0x0f0f0f0fu) | (((h >> (2 * plane)) & 0x03030303u) << 4);
            const float4 q = float4(as_type<uchar4>(code)) - 32.f;
            v.x += float(sc[2 * plane]) * dot(q, x[8 * plane]);
            if (Pair)
                v.y += float(sc[2 * plane]) * dot(q, x[a.stride / 4 + 8 * plane]);
        }
        sum += float(*(device const half*)(w + 208)) * v;
    }
    for (uint d = 8; d; d >>= 1)
        sum += simd_shuffle_xor(sum, d);
    if (!lane) {
        a.z[row] = sum.x;
        if (Pair)
            a.z[a.pos + row] = sum.y;
    }
}
template [[host_name("q4_dense_q6")]] kernel decltype(q4_dense_k<false>) q4_dense_k<false>;
template [[host_name("q4_dense_q6_pair")]] kernel decltype(q4_dense_k<true>) q4_dense_k<true>;

template <bool Five>
kernel void q4_expert_gate(constant Q4Args& a [[buffer(0)]], uint i [[thread_position_in_threadgroup]],
                           uint b [[threadgroup_position_in_grid]]) {
    const uint r = b / 128, row = b % 128 * 4 + i / 32, lane = i % 32;
    const int id = ((device int*)a.y)[r];
    device const uchar* slot = ((device const uchar* device const*)a.x)[id];
    constexpr uint bytes = Five ? 176 : 144;
    device const uchar* w = slot + (row * 8 + lane / 4) * bytes;
    device const float4* x = (device const float4*)(a.z + (r / 8) * 2048 + lane * 64);
    float g = simd_sum(q4_k64<Five>(w, lane % 4, x));
    float u = simd_sum(q4_k64<Five>(w + 512 * 8 * bytes, lane % 4, x));
    if (!lane) {
        g = min(g, a.theta);
        a.w[r * 512 + row] = g / (1.f + exp(-g)) * clamp(u, -a.theta, a.theta);
    }
}

template <bool Six>
kernel void q4_expert_down(constant Q4Args& a [[buffer(0)]], uint i [[thread_position_in_threadgroup]],
                           uint b [[threadgroup_position_in_grid]]) {
    const uint r = b / 32, row = b % 32 * 64 + (i / 4) * 2, lane = i % 4;
    const int id = ((device int*)a.y)[r];
    device const uchar* slot = ((device const uchar* device const*)a.x)[id] + a.stride;
    device const float4* x = (device const float4*)(a.z + r * 512 + lane * 64);
    for (uint j = 0; j < 2; ++j) {
        device const uchar* w = slot + (row + j) * (Six ? 420 : 352);
        float v = Six ? q6_dot64(w, lane, x) + q6_dot64(w + 210, lane, x + 64)
                      : q4_k64<true>(w, lane, x) + q4_k64<true>(w + 176, lane, x + 64);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        if (!lane)
            a.w[r * 2048 + row + j] = v;
    }
}
template [[host_name("q4_gate_4")]] kernel decltype(q4_expert_gate<false>) q4_expert_gate<false>;
template [[host_name("q4_gate_5")]] kernel decltype(q4_expert_gate<true>) q4_expert_gate<true>;
template [[host_name("q4_down_5")]] kernel decltype(q4_expert_down<false>) q4_expert_down<false>;
template [[host_name("q4_down_6")]] kernel decltype(q4_expert_down<true>) q4_expert_down<true>;

// One or two consecutive GDN rows, following Strata gdn_step's one group per value head.
// Poly keeps S transposed and owns the convolution history separately.
// Four adjacent lanes update each contiguous 128-float column in place.
struct Q4GdnArgs {
    device float *qkv, *alpha, *beta, *dt, *decay, *state, *z, *norm, *out, *snapshot;
};
template <uint Rows>
kernel void q4_recurrent(constant Q4GdnArgs& a [[buffer(0)]], uint i [[thread_position_in_threadgroup]],
                         uint h [[threadgroup_position_in_grid]]) {
    const uint j = i / 4, lane = i % 4, col = h * 128 + j;
    threadgroup float q[128], k[128], sums[8], y[128], gates[2];
    device float4* state = (device float4*)(a.state + col * 128);
    float4 st[8];
    for (uint r = 0; r < 8; ++r)
        st[r] = state[lane + 4 * r];
    for (uint t = 0; t < Rows; ++t) {
        if (t)
            threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i < 256) {
            float v = a.qkv[t * 8192 + (i / 128) * 2048 + (h % 16) * 128 + i % 128];
            float ss = simd_sum(v * v);
            if (!(i % 32))
                sums[i / 32] = ss;
            if (i < 128)
                q[i] = v;
            else
                k[i - 128] = v;
        }
        if (!i) {
            float g = a.alpha[t * 32 + h] + a.dt[h];
            gates[0] = exp((g > 20 ? g : log(1.f + exp(g))) * a.decay[h]);
            gates[1] = 1.f / (1.f + exp(-a.beta[t * 32 + h]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i < 128) {
            q[i] *= rsqrt(sums[0] + sums[1] + sums[2] + sums[3] + 1.e-6f) * rsqrt(128.f);
            k[i] *= rsqrt(sums[4] + sums[5] + sums[6] + sums[7] + 1.e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 sk = 0, sq = 0;
        for (uint r = 0; r < 8; ++r) {
            uint u = lane + 4 * r;
            st[r] *= gates[0];
            sk = fma(st[r], ((threadgroup float4*)k)[u], sk);
        }
        float v = sk.x + sk.y + sk.z + sk.w;
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        float delta = (a.qkv[t * 8192 + 4096 + col] - v) * gates[1];
        for (uint r = 0; r < 8; ++r) {
            uint u = lane + 4 * r;
            float4 next = fma(((threadgroup float4*)k)[u], float4(delta), st[r]);
            st[r] = next;
            if (t == 0 && a.snapshot)
                ((device float4*)(a.snapshot + col * 128))[u] = next;
            if (t + 1 == Rows)
                state[u] = next;
            sq = fma(next, ((threadgroup float4*)q)[u], sq);
        }
        v = sq.x + sq.y + sq.z + sq.w;
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        if (!lane)
            y[j] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i < 128) {
            float ss = simd_sum(y[i] * y[i]);
            if (!(i % 32))
                sums[i / 32] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i < 128) {
            float inv = rsqrt((sums[0] + sums[1] + sums[2] + sums[3]) / 128.f + 1.e-6f);
            a.out[t * 4096 + h * 128 + i] = y[i] * inv * a.norm[i] / (1.f + exp(-a.z[t * 4096 + h * 128 + i]));
        }
    }
}
template [[host_name("q4_gdn")]] kernel decltype(q4_recurrent<1>) q4_recurrent<1>;
template [[host_name("q4_gdn_pair")]] kernel decltype(q4_recurrent<2>) q4_recurrent<2>;

// gr_norm2: fold the pending attention injection into the normalization.
kernel void q4_hc_norm(constant Q4Args& a [[buffer(0)]], uint i [[thread_position_in_threadgroup]],
                       uint b [[threadgroup_position_in_grid]]) {
    threadgroup float part[8];
    float v[8], ss = 0;
    float scale = a.w ? 2.f / (1.f + exp(-.25f * a.u[b])) : 0.f;
    for (uint j = 0; j < 8; ++j) {
        uint d = j * 256 + i, at = b * 2048 + d;
        v[j] = a.x[at];
        if (a.w) {
            v[j] = fma(scale, a.w[b / 4 * 2048 + d], v[j]);
            a.x[at] = v[j];
        }
        ss = fma(v[j], v[j], ss);
    }
    ss = simd_sum(ss);
    if (!(i % 32))
        part[i / 32] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0;
    for (uint j = 0; j < 8; ++j)
        ss += part[j];
    float inv = rsqrt(ss / 2048.f + 1.e-6f);
    for (uint j = 0; j < 8; ++j) {
        uint d = j * 256 + i;
        a.z[b * 2048 + d] = v[j] * a.y[b % 4 * 2048 + d] * inv;
    }
}

// PolyStrata 3d19c032f6f0, q4_gr_norm_vec4_kernel. Atomic has four
// 2048-wide streams, FP32 outputs and an optional pending injection.
kernel void q4_hc_norm_vec4(constant Q4Args& a [[buffer(0)]], uint i [[thread_position_in_threadgroup]],
                            uint b [[threadgroup_position_in_grid]]) {
    threadgroup float part[8];
    device float4* r = (device float4*)a.x + b * 512;
    device const float4* weight = (device const float4*)a.y + (b % 4) * 512;
    device float4* out = (device float4*)a.z + b * 512;
    const float scale = a.w ? 2.f / (1.f + exp(-.25f * a.u[b])) : 0.f;
    float4 v[2], ss = float4(0.f);
    for (uint j = 0; j < 2; ++j) {
        const uint d = j * 256 + i;
        v[j] = r[d];
        if (a.w) {
            v[j] = fma(float4(scale), ((device const float4*)a.w)[b / 4 * 512 + d], v[j]);
            r[d] = v[j];
        }
        ss = fma(v[j], v[j], ss);
    }
    const float sum = simd_sum((ss.x + ss.y) + (ss.z + ss.w));
    if (!(i % 32)) part[i / 32] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.f;
    for (uint j = 0; j < 8; ++j) total += part[j];
    const float inv = rsqrt(total / 2048.f + 1.e-6f);
    for (uint j = 0; j < 2; ++j) {
        const uint d = j * 256 + i;
        out[d] = v[j] * weight[d] * inv;
    }
}

// Strata schedules the router and shared projections together. Poly's router
// still picks the eight IDs. The shared SwiGLU feeds its down projection.
struct Q4SharedArgs {
    device float *x, *router, *shared;
    device ushort *gate, *up;
    device float *scores, *sg, *hidden;
    float limit;
};
template <bool Six, bool Pair>
kernel void q4_shared_impl(constant Q4SharedArgs& a [[buffer(0)]], uint i [[thread_position_in_threadgroup]],
                           uint b [[threadgroup_position_in_grid]]) {
    const uint t = b / 193, row = (b % 193) * 4 + i / 32, lane = i % 32;
    device float4* x = (device float4*)(a.x + t * 2048);
    if (row < 512) {
        float2 g = 0, u = 0;
        if (Six) {
            const uint off = (row * 8 + lane / 4) * 210;
            g = q6_dot<Pair>((device const uchar*)a.gate + off, lane % 4, x + lane * 16, 512);
            u = q6_dot<Pair>((device const uchar*)a.up + off, lane % 4, x + lane * 16, 512);
        } else
            for (uint j = lane; j < 64; j += 32) {
                uint off = (row * 64 + j) * 17;
                if (Pair) {
                    g += q4_pair_dot(a.gate + off, x + 8 * j, 512);
                    u += q4_pair_dot(a.up + off, x + 8 * j, 512);
                } else {
                    g.x += q4_q8_dot(a.gate + off, x + 8 * j);
                    u.x += q4_q8_dot(a.up + off, x + 8 * j);
                }
            }
        g = min(simd_sum(g), a.limit);
        u = clamp(simd_sum(u), -a.limit, a.limit);
        if (!lane) {
            float2 h = g / (1.f + exp(-g)) * u;
            a.hidden[t * 512 + row] = h.x;
            if (Pair)
                a.hidden[512 + row] = h.y;
        }
    } else if (row <= 768) {
        device float4* w = (device float4*)(row == 768 ? a.shared : a.router + (row - 512) * 2048);
        float4 acc = 0, other = 0;
        for (uint j = lane; j < 512; j += 32) {
            acc = fma(w[j], x[j], acc);
            if (Pair)
                other = fma(w[j], x[512 + j], other);
        }
        if (Pair) {
            float second = simd_sum(other.x + other.y + other.z + other.w);
            if (!lane) {
                if (row == 768)
                    a.sg[1] = second;
                else
                    a.scores[256 + row - 512] = second;
            }
        }
        float v = simd_sum(acc.x + acc.y + acc.z + acc.w);
        if (!lane) {
            if (row == 768)
                a.sg[t] = v;
            else
                a.scores[t * 256 + row - 512] = v;
        }
    }
}

template [[host_name("q4_shared")]] kernel decltype(q4_shared_impl<false, false>) q4_shared_impl<false, false>;
template [[host_name("q4_shared_pair")]] kernel decltype(q4_shared_impl<false, true>) q4_shared_impl<false, true>;
template [[host_name("q4_shared_q6")]] kernel decltype(q4_shared_impl<true, false>) q4_shared_impl<true, false>;

template [[host_name("q4_shared_q6_pair")]] kernel decltype(q4_shared_impl<true, true>) q4_shared_impl<true, true>;

// One SIMD group per token, keeping Poly's softmax, lower-ID tie break
// and selected-weight normalization. Only the 256-expert, top-eight case.
kernel void q4_route(constant Q4Args& a [[buffer(0)]], uint t [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    float p[8], mx = -INFINITY;
    for (uint k = 0; k < 8; ++k) {
        p[k] = a.x[t * 256 + 32 * k + lane];
        mx = max(mx, p[k]);
    }
    mx = simd_max(mx);
    float sum = 0;
    for (uint k = 0; k < 8; ++k) {
        p[k] = exp(p[k] - mx);
        sum += p[k];
    }
    for (uint d = 16; d; d >>= 1)
        sum += simd_shuffle_xor(sum, d);
    float inv = 1.f / sum;
    for (uint k = 0; k < 8; ++k)
        p[k] *= inv;
    float total = 0, mine = 0;
    for (uint rank = 0; rank < 8; ++rank) {
        float best = p[0];
        uint id = lane;
        for (uint k = 1; k < 8; ++k)
            if (p[k] > best) {
                best = p[k];
                id = 32 * k + lane;
            }
        float top = simd_max(best);
        uint winner = simd_min(best == top ? id : 256u);
        // Nonfinite scores can leave no matching lane. Never index slot 256.
        if (winner == 256u)
            winner = rank;
        for (uint k = 0; k < 8; ++k)
            if (32 * k + lane == winner)
                p[k] = -INFINITY;
        total += top;
        if (lane == rank) {
            ((device int*)a.y)[t * 8 + rank] = winner;
            mine = top;
        }
    }
    if (lane < 8)
        a.z[t * 8 + lane] = mine / max(total, 6.103515625e-5f);
}

// Fold moe_combine_sh and the residual write into a single pass.
kernel void q4_combine(constant Q4Args& a [[buffer(0)]], uint j [[thread_position_in_grid]]) {
    const uint t = j / 2048, d = j % 2048;
    float sum = 0;
    for (uint k = 0; k < 8; ++k)
        sum += a.y[t * 8 + k] * a.x[(t * 8 + k) * 2048 + d];
    sum += a.z[j] / (1.f + exp(-a.w[t]));
    for (uint c = 0; c < 4; ++c)
        a.v[(t * 4 + c) * 2048 + d] += sum * (2.f / (1.f + exp(-.25f * a.u[t * 4 + c])));
}
#endif

// Qwen4 DFlash2. Separate entry point keeps the target kernels unchanged.
// One row per token: a Q4_K superblock or 256 BF16 selector values.
#ifdef __METAL_VERSION__
inline float df_code(device const float* table, unsigned id, unsigned i, bool bf16) {
#else
__device__ float df_code(const float* table, unsigned id, unsigned i, bool bf16) {
#endif
    if (bf16) {
        const unsigned bits = unsigned(reinterpret_cast<PTR const unsigned short*>(table)[id * 256 + i]) << 16;
#ifdef __METAL_VERSION__
        return as_type<float>(bits);
#else
        return __uint_as_float(bits);
#endif
    }
    PTR const unsigned char* p = (PTR const unsigned char*)table + id * 144;
    PTR const unsigned char* s = p + 4;
    unsigned g = i / 32;
    unsigned scale = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
    unsigned bias = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
    unsigned q = (p[16 + (g / 2) * 32 + i % 32] >> (4 * (g % 2))) & 15;
    PTR const HALF* d = (PTR const HALF*)p;
    return float(d[0]) * float(scale * q) - float(d[1]) * float(bias);
}

#ifdef __METAL_VERSION__
kernel void q4_df(constant Q4Args& a [[buffer(0)]], uint i [[thread_position_in_threadgroup]],
                  uint b [[threadgroup_position_in_grid]]) {
#else
#if !defined(STRATA_USE_HIP)
template<bool Pdl = false>
#endif
__global__ void q4_df(Q4Args a) {
#if !defined(STRATA_USE_HIP)
    if constexpr (Pdl) {
        strata::kernels::pdl_trigger();
        strata::kernels::pdl_wait();
    }
#endif
    if (a.pos < 0) a.pos = reinterpret_cast<const int*>(a.v)[a.op == 31 ? 1 : 0];
    unsigned i = threadIdx.x, b = blockIdx.x;
#endif
    LOCAL float tmp[256];
    LOCAL unsigned ids[256];
    if (a.op == 23) { // Pack one mixed input into each pending row.
        unsigned j = b * 256 + i;
        a.y[(j / 2048) * 10240 + a.pos * 2048 + j % 2048] = a.x[j];
    } else if (a.op == 24) { // Causal two-tap dynamic convolution, pre or post projection.
        unsigned j = b * 256 + i, t = j / 2048, c = j % 2048, side = unsigned(a.pos);
        unsigned p = side * 4096 + c, q = t * 512 + side * 256 + c / 16;
        float v = a.x[j] * (a.y[p] + a.z[q]);
        if (t)
            v += a.x[j - 2048] * (a.y[p + 2048] + a.z[q + 128]);
        a.w[j] = v + (side ? a.w[j] : 0.f);
    } else if (a.op == 25) { // NeoX rotation of already normalized heads.
        if (i >= 64)
            return;
        float angle = float(a.pos + int(b) / a.stride) * pow(10000000.f, -float(i) / 64.f);
        float x = a.x[b * 128 + i], y = a.x[b * 128 + i + 64];
        a.x[b * 128 + i] = x * cos(angle) - y * sin(angle);
        a.x[b * 128 + i + 64] = x * sin(angle) + y * cos(angle);
    } else if (a.op == 26) { // Committed K,V wrap. Draft rows occupy a separate tail.
        unsigned slot = a.stride ? 2048 + b : (unsigned(a.pos) + b) % 2048;
        a.z[slot * 256 + i] = a.x[b * 256 + i];
        a.w[slot * 256 + i] = a.y[b * 256 + i];
    } else if (a.op == 27) {
        unsigned head = b / unsigned(a.stride), j = b % unsigned(a.stride);
        int end = a.pos + int(head / 16), start = end > 2047 ? end - 2047 : 0;
        int pos = start + int(j);
        if (pos > end)
            return;
        unsigned slot = pos < a.pos ? unsigned(pos) % 2048 : 2048 + unsigned(pos - a.pos);
        if (i < 128)
            tmp[i] = a.x[head * 128 + i] * a.y[slot * 256 + (head % 16 / 8) * 128 + i];
        SYNC;
        for (unsigned d = 64; d; d /= 2) {
            if (i < d)
                tmp[i] += tmp[i + d];
            SYNC;
        }
        if (!i)
            a.z[head * 2048 + j] = tmp[0] * 0.08838834764831845f;
    } else if (a.op == 28) {
        int end = a.pos + int(b / 16), start = end > 2047 ? end - 2047 : 0;
        unsigned n = unsigned(end - start + 1);
        PTR float* scores = a.x + b * 2048;
        float mx = -3.40282346e38f;
        for (unsigned j = i; j < n; j += 256)
            mx = fmax(mx, scores[j]);
        tmp[i] = mx;
        SYNC;
        for (unsigned d = 128; d; d /= 2) {
            if (i < d)
                tmp[i] = fmax(tmp[i], tmp[i + d]);
            SYNC;
        }
        mx = tmp[0];
        SYNC;
        float sum = 0;
        for (unsigned j = i; j < n; j += 256)
            sum += (scores[j] = exp(scores[j] - mx));
        tmp[i] = sum;
#ifdef __METAL_VERSION__
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
#else
        SYNC;
#endif
        for (unsigned d = 128; d; d /= 2) {
            if (i < d)
                tmp[i] += tmp[i + d];
            SYNC;
        }
        if (i < 128) {
            float v = 0;
#if defined(__CUDACC__) && !defined(STRATA_USE_HIP)
            // Expose independent value loads while retaining the serial FP32 sum.
#pragma unroll 8
#endif
            for (unsigned j = 0; j < n; ++j) {
                int pos = start + int(j);
                unsigned slot = pos < a.pos ? unsigned(pos) % 2048 : 2048 + unsigned(pos - a.pos);
                v += scores[j] * a.y[slot * 256 + (b % 16 / 8) * 128 + i];
            }
            a.z[b * 128 + i] = v / tmp[0];
        }
    } else if (a.op == 29) {
        unsigned j = b * 256 + i;
        a.x[j] = a.x[j] * a.y[j] / (1.f + exp(-a.x[j]));
    } else if (a.op == 30) { // Tile vocabulary, then merge tile lists. Stable lower-ID tie break.
        unsigned groups = unsigned(a.stride), t = b / groups, tile = b % groups;
        unsigned length = unsigned(a.n); // logits per row, then candidates per row
        unsigned first = a.pos ? 0 : tile * 1024;
        unsigned last = a.pos || first + 1024 > length ? length : first + 1024;
        float ceiling = 3.40282346e38f;
        unsigned previous = 0;
        for (unsigned k = 0; k < 16; ++k) {
            float best = -3.40282346e38f;
            unsigned id = 0xffffffffu;
            for (unsigned j = first + i; j < last; j += 256) {
                unsigned p = t * length + j;
                float v = a.pos ? a.x[2 * p] : a.x[p];
                // A short final tile can have fewer than 16 candidates.
                if (a.pos && v == -3.40282346e38f) continue;
                unsigned token = a.pos ? unsigned(a.x[2 * p + 1]) : j;
                if (k && (v > ceiling || (v == ceiling && token <= previous)))
                    continue;
                if (v > best || (v == best && token < id)) {
                    best = v;
                    id = token;
                }
            }
            tmp[i] = best;
            ids[i] = id;
            SYNC;
            for (unsigned d = 128; d; d /= 2) {
                if (i < d && (tmp[i + d] > tmp[i] || (tmp[i + d] == tmp[i] && ids[i + d] < ids[i]))) {
                    tmp[i] = tmp[i + d];
                    ids[i] = ids[i + d];
                }
                SYNC;
            }
            ceiling = tmp[0];
            previous = ids[0];
            if (!i) {
                a.y[b * 32 + 2 * k] = ceiling;
                // Keep the tie break in proposal row order. Only the merged
                // shortlist indexes the full predecessor and successor tables.
                const bool mapped = a.pos && a.z && previous != 0xffffffffu;
                a.y[b * 32 + 2 * k + 1] = mapped ? float(reinterpret_cast<PTR const int*>(a.z)[previous])
                                                  : float(previous);
            }
            SYNC;
        }
    } else if (a.op == 31) {
        // Flags in stride: trace (1), score all edges (2), solve the chain (4), reuse greedy edges (8).
        // One root row, then 16 parent rows per subsequent position.
        // Return contiguous IDs and conditional probabilities in one host transfer.
        const unsigned trace_base = 2 * a.n, edge_base = trace_base + 32 * a.n;
        // The tree already paid for every conditional edge. Walk the greedy
        // chain directly, preserving the original running softmax and tie rule.
        if (a.stride & 8) {
            if (i) return;
            unsigned parent = 0;
            for (int t = 0; t < a.n; ++t) {
                unsigned row = t ? 1 + (t - 1) * 16 + parent : 0;
                float best = -3.40282346e38f, sum = 0;
                unsigned id = 0xffffffffu;
                for (unsigned k = 0; k < 16; ++k) {
                    unsigned p = t * 32 + 2 * k;
                    float candidate = a.x[p + 1];
                    if (!(candidate >= 0 && candidate < 248320)) {
                        a.u[0] = -1.f;
                        return;
                    }
                    float v = a.u[edge_base + row * 16 + k];
                    a.u[trace_base + p] = v;
                    a.u[trace_base + p + 1] = candidate;
                    sum = v > best ? sum * exp(best - v) + 1.f : sum + exp(v - best);
                    if (v > best || (v == best && unsigned(candidate) < id)) {
                        best = v;
                        id = unsigned(candidate);
                        parent = k;
                    }
                }
                a.u[t] = float(id);
                a.u[a.n + t] = 1.f / sum;
            }
            return;
        }
        if (a.stride & 4) {
            // Reject incomplete shortlists before consulting any edge row.
            if (i < unsigned(a.n) * 16) {
                float token = a.x[2 * i + 1];
                ids[i] = token >= 0 && token < 248320 ? 0 : 1;
            }
            SYNC;
            if (!i) {
                unsigned bad = 0;
                for (int k = 0; k < a.n * 16; ++k) bad |= ids[k];
                tmp[0] = float(bad);
                if (bad) a.u[0] = -1.f;
            }
            SYNC;
            const bool invalid = tmp[0] != 0;
            SYNC;
            if (invalid) return;
            for (int t = a.n - 1; t >= 0; --t) {
                if (i < (t ? 16u : 1u)) {
                    unsigned row = t ? 1 + (t - 1) * 16 + i : 0;
                    unsigned base = edge_base + row * 16;
                    float mx = a.u[base];
                    for (unsigned k = 1; k < 16; ++k)
                        mx = max(mx, a.u[base + k]);
                    float sum = 0, best = -1, selected_mass = 0;
                    unsigned pick = 0;
                    for (unsigned k = 0; k < 16; ++k) {
                        float mass = exp(a.u[base + k] - mx);
                        sum += mass;
                        // Expected accepted prefix length, or probability of the entire path.
                        float tail = t + 1 == a.n ? 1.f : tmp[(t + 1) * 16 + k] + (a.theta == 0 ? 1.f : 0.f);
                        float value = mass * tail;
                        if (value > best || (value == best && a.x[t * 32 + 2 * k + 1] < a.x[t * 32 + 2 * pick + 1])) {
                            best = value;
                            pick = k;
                            selected_mass = mass;
                        }
                    }
                    // Seven positions fit in each half of tmp. The path objective
                    // can choose a lower-probability token, so keep its own mass.
                    tmp[128 + t * 16 + i] = selected_mass / sum;
                    tmp[t * 16 + i] = best / sum;
                    ids[t * 16 + i] = pick;
                }
                SYNC;
            }
            if (!i) {
                unsigned parent = 0;
                for (int t = 0; t < a.n; ++t) {
                    unsigned row = t ? 1 + (t - 1) * 16 + parent : 0;
                    a.u[a.n + t] = tmp[128 + t * 16 + parent];
                    parent = ids[t * 16 + parent];
                    a.u[t] = a.x[t * 32 + 2 * parent + 1];
                    if (a.stride & 1) for (unsigned k = 0; k < 16; ++k) {
                        unsigned p = t * 32 + 2 * k;
                        a.u[trace_base + p] = a.u[edge_base + row * 16 + k];
                        a.u[trace_base + p + 1] = a.x[p + 1];
                    }
                }
            }
            return;
        }
        const bool edges = (a.stride & 2) != 0;
        const bool bf16 = (a.stride & 64) != 0; // kDFlashBf16Codes
        int first = edges && b ? 1 + int((b - 1) / 16) : 0;
        unsigned prev = unsigned(a.pos);
        if (first) {
            float parent = a.x[(first - 1) * 32 + 2 * ((b - 1) % 16) + 1];
            if (!(parent >= 0 && parent < 248320)) return;
            prev = unsigned(parent);
        }
        for (int t = first; t < (edges ? first + 1 : a.n); ++t) {
            float h = a.y[t * 256 + i] * df_code(a.z, prev, i, bf16);
            float best = -3.40282346e38f, sum = 0;
            unsigned id = 0xffffffffu;
            for (unsigned k = 0; k < 16; ++k) {
                unsigned p = unsigned(t) * 32 + 2 * k;
                float candidate = a.x[p + 1];
                if (!(candidate >= 0 && candidate < 248320)) {
                    if (!i && !edges) a.u[t] = -1.f;
                    return;
                }
                unsigned token = unsigned(candidate);
                tmp[i] = h * df_code(a.w, token, i, bf16);
                SYNC;
                for (unsigned d = 128; d; d /= 2) {
                    if (i < d)
                        tmp[i] += tmp[i + d];
                    SYNC;
                }
                float v = a.x[p] + tmp[0];
#ifdef Q4_CUDA_RANK
                if (!i && !t && (a.stride & (df_rank::enable | df_rank::trace))) ids[k] = __float_as_uint(v);
#endif
                // Optional trace in the original head order, after selector adjustment.
                if (!i && edges) a.u[edge_base + b * 16 + k] = v;
                if (!i && (a.stride & 1)) {
                    a.u[trace_base + p] = v;
                    a.u[trace_base + p + 1] = float(token);
                }
                // Accumulate the softmax denominator relative to the running maximum.
                if (!i && !edges)
                    sum = v > best ? sum * exp(best - v) + 1.f : sum + exp(v - best);
                if (v > best || (v == best && token < id)) {
                    best = v;
                    id = token;
                }
                SYNC;
            }
#ifdef Q4_CUDA_RANK
            // Publish the new parent before computing the remaining conditional scores.
            if (!t && (a.stride & (df_rank::enable | df_rank::trace))) {
                if (!i) {
                    float probability = 1.f / sum;
                    if (!(a.stride & 1)) a.u[2*a.n] = float(id);
                    ids[16] = rank_first(a.x, ids, a.n, a.pos, a.stride, a.u, probability);
                    a.u[a.n] = probability;
                    a.u[0] = float(ids[16]);
                }
                SYNC;
                prev = ids[16];
                if (prev >= 248320) return;
                continue;
            }
#endif
            if (!i && !edges) {
                a.u[t] = float(id);
                a.u[a.n + t] = 1.f / sum;
            }
            if (id >= 248320)
                return;
            prev = id;
        }
    }
}
