// Adapted from PolyStrata dbfda7b9d5b5 (VecSzn), pinned at 0903bdb96a62.
// Ordinary stream ordering. No dependency on PDL or on the runtime graph.
#include "qwen4_loop_cuda.hpp"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {
constexpr int WARP = 32;

void launched(const char* what) {
    if (const auto e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, WARP);
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* part) {
    const int tid = threadIdx.x;
    const int lane = tid & (WARP - 1);
    const int warp = tid >> 5;
    v = warp_sum(v);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    float s = (tid < 8) ? part[tid] : 0.0f;
    if (warp == 0) {
        s = warp_sum(s);
        if (lane == 0) part[0] = s;
    }
    __syncthreads();
    const float tot = part[0];
    __syncthreads();
    return tot;
}

__global__ void __launch_bounds__(256)
q4_loop_entry_prep_kernel(const float* __restrict__ anchor, const float* __restrict__ s_prev,
                          const float* __restrict__ w_norm_s, const float* __restrict__ w_norm_a,
                          float* __restrict__ cat_in, float* __restrict__ stats,
                          int n_embd, int hc, float eps, int s_hat_mul_ref_rms) {
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = threadIdx.x;
    const size_t hc_dim = (size_t) hc * (size_t) n_embd;
    const size_t row_off = (size_t) t * hc_dim + (size_t) c * (size_t) n_embd;
    const size_t w_off = (size_t) c * (size_t) n_embd;
    const float* a_row = anchor + row_off;
    const float* s_row = s_prev + row_off;
    const float* ws = w_norm_s + w_off;
    const float* wa = w_norm_a + w_off;
    float* ns_out = cat_in + (size_t) t * (2 * hc_dim) + (size_t) c * (size_t) n_embd;
    float* na_out = ns_out + hc_dim;

    float ss_s = 0.0f, ss_a = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float sv = s_row[d];
        const float av = a_row[d];
        ss_s += sv * sv;
        ss_a += av * av;
    }
    const float rms_s = sqrtf(block_sum_256(ss_s, part) / float(n_embd) + eps);
    const float rms_a = sqrtf(block_sum_256(ss_a, part) / float(n_embd) + eps);
    const float inv_s = 1.0f / rms_s;
    const float inv_a = 1.0f / rms_a;

    float ss_ns = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float ns = s_row[d] * inv_s * ws[d];
        const float na = a_row[d] * inv_a * wa[d];
        ns_out[d] = ns;
        na_out[d] = na;
        ss_ns += ns * ns;
    }
    const float rms_ns = sqrtf(block_sum_256(ss_ns, part) / float(n_embd) + eps);
    if (tid == 0) {
        stats[(size_t) b * 2 + 0] = rms_a;
        stats[(size_t) b * 2 + 1] = s_hat_mul_ref_rms ? rms_a : (rms_a / rms_ns);
    }
}

template <bool DELTA_RMS_MATCH>
__global__ void __launch_bounds__(256)
q4_loop_entry_combine_kernel(const float* __restrict__ anchor, const float* __restrict__ cat_in,
                             const float* __restrict__ delta, const float* __restrict__ stats,
                             const float* __restrict__ gs_tanh, const float* __restrict__ gm_eff,
                             float* __restrict__ out,
                             int n_embd, int hc, float eps) {
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = threadIdx.x;
    const size_t hc_dim = (size_t) hc * (size_t) n_embd;
    const size_t row_off = (size_t) t * hc_dim + (size_t) c * (size_t) n_embd;
    const size_t w_off = (size_t) c * (size_t) n_embd;
    const float* a_row = anchor + row_off;
    const float* ns_row = cat_in + (size_t) t * (2 * hc_dim) + (size_t) c * (size_t) n_embd;
    const float* d_row = delta + row_off;
    const float* gs = gs_tanh + w_off;
    const float* gm = gm_eff + w_off;
    float* o_row = out + row_off;

    const float rms_a = stats[(size_t) b * 2 + 0];
    const float s_hat_scale = stats[(size_t) b * 2 + 1];
    float d_scale = 1.0f;
    if constexpr (DELTA_RMS_MATCH) {
        float ss_d = 0.0f;
        for (int d = tid; d < n_embd; d += 256) {
            const float dv = d_row[d];
            ss_d += dv * dv;
        }
        const float rms_d = sqrtf(block_sum_256(ss_d, part) / float(n_embd) + eps);
        d_scale = rms_a / rms_d;
    }
    for (int d = tid; d < n_embd; d += 256) {
        const float af = a_row[d];
        const float s_hat = ns_row[d] * s_hat_scale;
        const float dv = d_row[d] * d_scale;
        o_row[d] = af + gs[d] * (s_hat - af) + gm[d] * dv;
    }
}

template <bool DELTA_RMS_MATCH>
__global__ void __launch_bounds__(256)
q4_loop_mixer_combine_kernel(float* __restrict__ x_io, const float* __restrict__ delta,
                             const float* __restrict__ one_plus_dk_eff, const float* __restrict__ gamma_eff,
                             int n_embd, int hc, float eps) {
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = threadIdx.x;
    const size_t hc_dim = (size_t) hc * (size_t) n_embd;
    const size_t row_off = (size_t) t * hc_dim + (size_t) c * (size_t) n_embd;
    const size_t w_off = (size_t) c * (size_t) n_embd;
    float* x_row = x_io + row_off;
    const float* d_row = delta + row_off;
    const float* opdk = one_plus_dk_eff + w_off;
    const float* gam = gamma_eff + w_off;

    float d_scale = 1.0f;
    if constexpr (DELTA_RMS_MATCH) {
        float ss_x = 0.0f, ss_d = 0.0f;
        for (int d = tid; d < n_embd; d += 256) {
            const float xv = x_row[d];
            const float dv = d_row[d];
            ss_x += xv * xv;
            ss_d += dv * dv;
        }
        const float rms_x = sqrtf(block_sum_256(ss_x, part) / float(n_embd) + eps);
        const float rms_d = sqrtf(block_sum_256(ss_d, part) / float(n_embd) + eps);
        d_scale = rms_x / rms_d;
    }
    for (int d = tid; d < n_embd; d += 256) {
        x_row[d] = opdk[d] * x_row[d] + gam[d] * (d_row[d] * d_scale);
    }
}

__global__ void __launch_bounds__(256)
q4_loop_cd_hidden_kernel(float* __restrict__ s_final, const float* __restrict__ s_ref,
                         float omega, int group_w, float eps) {
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t off = (size_t) b * (size_t) group_w;
    float* mf = s_final + off;
    const float* rf = s_ref + off;

    float ss_orig = 0.0f, ss_ext = 0.0f;
    for (int i = tid; i < group_w; i += 256) {
        const float m = mf[i];
        const float e = m + omega * (m - rf[i]);
        ss_orig += m * m;
        ss_ext += e * e;
    }
    const float rms_orig = sqrtf(block_sum_256(ss_orig, part) / float(group_w) + eps);
    const float rms_ext = sqrtf(block_sum_256(ss_ext, part) / float(group_w) + eps);
    const float scale = rms_orig / rms_ext;
    for (int i = tid; i < group_w; i += 256) {
        const float m = mf[i];
        mf[i] = (m + omega * (m - rf[i])) * scale;
    }
}

}  // namespace

void q4_loop_entry_prep(const float* anchor, const float* s_prev,
                        const float* w_norm_s, const float* w_norm_a,
                        float* cat_in, float* stats,
                        int n_embd, int hc, int rows, float eps, bool s_hat_mul_ref_rms, void* stream) {
    if (rows <= 0) return;
    q4_loop_entry_prep_kernel<<<rows * hc, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            anchor, s_prev, w_norm_s, w_norm_a, cat_in, stats, n_embd, hc, eps, s_hat_mul_ref_rms ? 1 : 0);
    launched("q4_loop_entry_prep");
}

void q4_loop_entry_combine(const float* anchor, const float* cat_in, const float* delta, const float* stats,
                           const float* gs_tanh, const float* gm_eff, float* out,
                           int n_embd, int hc, int rows, float eps, bool delta_rms_match, void* stream) {
    if (rows <= 0) return;
    if (delta_rms_match) {
        q4_loop_entry_combine_kernel<true><<<rows * hc, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            anchor, cat_in, delta, stats, gs_tanh, gm_eff, out, n_embd, hc, eps);
    } else {
        q4_loop_entry_combine_kernel<false><<<rows * hc, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            anchor, cat_in, delta, stats, gs_tanh, gm_eff, out, n_embd, hc, eps);
    }
    launched("q4_loop_entry_combine");
}

void q4_loop_mixer_combine(float* x_io, const float* delta,
                           const float* one_plus_dk_eff, const float* gamma_eff,
                           int n_embd, int hc, int rows, float eps, bool delta_rms_match, void* stream) {
    if (rows <= 0) return;
    if (delta_rms_match) {
        q4_loop_mixer_combine_kernel<true><<<rows * hc, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            x_io, delta, one_plus_dk_eff, gamma_eff, n_embd, hc, eps);
    } else {
        q4_loop_mixer_combine_kernel<false><<<rows * hc, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            x_io, delta, one_plus_dk_eff, gamma_eff, n_embd, hc, eps);
    }
    launched("q4_loop_mixer_combine");
}

void q4_loop_cd_hidden(float* s_final, const float* s_ref, float omega,
                       int n_embd, int hc, int rows, bool per_stream, float eps, void* stream) {
    if (rows <= 0 || omega == 0.0f) return;
    const int groups = per_stream ? (rows * hc) : rows;
    const int group_w = per_stream ? n_embd : (hc * n_embd);
    q4_loop_cd_hidden_kernel<<<groups, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            s_final, s_ref, omega, group_w, eps);
    launched("q4_loop_cd_hidden");
}

} // namespace strata::poly
