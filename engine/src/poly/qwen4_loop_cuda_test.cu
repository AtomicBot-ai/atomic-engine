// Adapted from PolyStrata dbfda7b9d5b5 (VecSzn), pinned at 0903bdb96a62.
#include "qwen4_loop_cuda.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
using namespace strata::poly;

void ck(cudaError_t status, const char* op) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", op, cudaGetErrorString(status));
        std::exit(1);
    }
}

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float scale) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

float max_diff(const std::vector<float>& got, const std::vector<float>& want) {
    if (got.size() != want.size()) std::exit(1);
    float error = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(want[i])) std::exit(1);
        error = std::max(error, std::abs(got[i] - want[i]));
    }
    return error;
}

void test_loop_kernels(std::mt19937& rng, cudaStream_t st, int n_embd) {
    const int hc = 4, hc_dim = hc * n_embd;
    const float eps = 1e-6f;
    for (int rows : {1, 5}) {
        const auto anc = rand_vec((size_t) rows * hc_dim, rng, 2.0f);
        const auto sprev = rand_vec((size_t) rows * hc_dim, rng, 2.0f);
        const auto delta = rand_vec((size_t) rows * hc_dim, rng, 0.1f);
        auto ws = rand_vec(hc_dim, rng, 0.2f);
        auto wa = rand_vec(hc_dim, rng, 0.2f);
        for (float& x : ws) x += 1.0f;
        for (float& x : wa) x += 1.0f;
        const auto gs = rand_vec(hc_dim, rng, 0.05f);
        const auto gm = rand_vec(hc_dim, rng, 0.05f);
        const auto opdk = [&] {
            auto v = rand_vec(hc_dim, rng, 0.05f);
            for (float& x : v) x += 1.0f;
            return v;
        }();
        const auto gam = rand_vec(hc_dim, rng, 0.05f);

        float *d_anc = nullptr, *d_sp = nullptr, *d_del = nullptr, *d_ws = nullptr, *d_wa = nullptr;
        float *d_gs = nullptr, *d_gm = nullptr, *d_opdk = nullptr, *d_gam = nullptr;
        float *d_cat = nullptr, *d_stats = nullptr, *d_out = nullptr, *d_x = nullptr;
        ck(cudaMalloc(&d_anc, anc.size() * 4), "m");
        ck(cudaMalloc(&d_sp, sprev.size() * 4), "m");
        ck(cudaMalloc(&d_del, delta.size() * 4), "m");
        ck(cudaMalloc(&d_ws, ws.size() * 4), "m");
        ck(cudaMalloc(&d_wa, wa.size() * 4), "m");
        ck(cudaMalloc(&d_gs, gs.size() * 4), "m");
        ck(cudaMalloc(&d_gm, gm.size() * 4), "m");
        ck(cudaMalloc(&d_opdk, opdk.size() * 4), "m");
        ck(cudaMalloc(&d_gam, gam.size() * 4), "m");
        ck(cudaMalloc(&d_cat, (size_t) rows * 2 * hc_dim * 4), "m");
        ck(cudaMalloc(&d_stats, (size_t) rows * hc * 2 * 4), "m");
        ck(cudaMalloc(&d_out, anc.size() * 4), "m");
        ck(cudaMalloc(&d_x, anc.size() * 4), "m");

        ck(cudaMemcpy(d_anc, anc.data(), anc.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_sp, sprev.data(), sprev.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_del, delta.data(), delta.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_ws, ws.data(), ws.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_wa, wa.data(), wa.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_gs, gs.data(), gs.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_gm, gm.data(), gm.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_opdk, opdk.data(), opdk.size() * 4, cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(d_gam, gam.data(), gam.size() * 4, cudaMemcpyHostToDevice), "c");

        for (bool mul_ref : {false, true}) {
            for (bool drms : {false, true}) {
                // FP64 reference for HCWorkspaceEntry prep + combine
                std::vector<float> cat_ref((size_t) rows * 2 * hc_dim), out_ref(anc.size());
                for (int t = 0; t < rows; ++t) {
                    for (int c = 0; c < hc; ++c) {
                        double ss_s = 0, ss_a = 0, ss_d = 0;
                        for (int d = 0; d < n_embd; ++d) {
                            const size_t i = (size_t) (t * hc + c) * n_embd + d;
                            ss_s += (double) sprev[i] * sprev[i];
                            ss_a += (double) anc[i] * anc[i];
                            ss_d += (double) delta[i] * delta[i];
                        }
                        const double rms_s = std::sqrt(ss_s / n_embd + eps);
                        const double rms_a = std::sqrt(ss_a / n_embd + eps);
                        const double rms_d = std::sqrt(ss_d / n_embd + eps);
                        double ss_ns = 0;
                        for (int d = 0; d < n_embd; ++d) {
                            const size_t i = (size_t) (t * hc + c) * n_embd + d;
                            const size_t wi = (size_t) c * n_embd + d;
                            const double ns = (double) sprev[i] / rms_s * ws[wi];
                            const double na = (double) anc[i] / rms_a * wa[wi];
                            cat_ref[(size_t) t * 2 * hc_dim + wi] = (float) ns;
                            cat_ref[(size_t) t * 2 * hc_dim + hc_dim + wi] = (float) na;
                            ss_ns += ns * ns;
                        }
                        const double rms_ns = std::sqrt(ss_ns / n_embd + eps);
                        const double s_scale = mul_ref ? rms_a : (rms_a / rms_ns);
                        const double d_scale = drms ? (rms_a / rms_d) : 1.0;
                        for (int d = 0; d < n_embd; ++d) {
                            const size_t i = (size_t) (t * hc + c) * n_embd + d;
                            const size_t wi = (size_t) c * n_embd + d;
                            const double ns = cat_ref[(size_t) t * 2 * hc_dim + wi];
                            const double s_hat = ns * s_scale;
                            out_ref[i] = (float) ((double) anc[i] + gs[wi] * (s_hat - anc[i]) + gm[wi] * (delta[i] * d_scale));
                        }
                    }
                }
                q4_loop_entry_prep(d_anc, d_sp, d_ws, d_wa, d_cat, d_stats, n_embd, hc, rows, eps, mul_ref, st);
                q4_loop_entry_combine(d_anc, d_cat, d_del, d_stats, d_gs, d_gm, d_out, n_embd, hc, rows, eps, drms, st);
                ck(cudaStreamSynchronize(st), "sync");
                std::vector<float> cat_got(cat_ref.size()), out_got(out_ref.size());
                ck(cudaMemcpy(cat_got.data(), d_cat, cat_got.size() * 4, cudaMemcpyDeviceToHost), "c");
                ck(cudaMemcpy(out_got.data(), d_out, out_got.size() * 4, cudaMemcpyDeviceToHost), "c");
                if (max_diff(cat_got, cat_ref) > 1e-5f || max_diff(out_got, out_ref) > 1e-5f) {
                    std::fprintf(stderr, "FAIL q4_loop_entry (rows=%d mul_ref=%d drms=%d): cat=%.2e out=%.2e\n",
                                 rows, (int) mul_ref, (int) drms, max_diff(cat_got, cat_ref), max_diff(out_got, out_ref));
                    std::exit(1);
                }
            }
        }

        for (bool drms : {false, true}) {
            std::vector<float> x_ref = anc;
            for (int t = 0; t < rows; ++t) {
                for (int c = 0; c < hc; ++c) {
                    double ss_x = 0, ss_d = 0;
                    for (int d = 0; d < n_embd; ++d) {
                        const size_t i = (size_t) (t * hc + c) * n_embd + d;
                        ss_x += (double) x_ref[i] * x_ref[i];
                        ss_d += (double) delta[i] * delta[i];
                    }
                    const double d_scale = drms ? (std::sqrt(ss_x / n_embd + eps) / std::sqrt(ss_d / n_embd + eps)) : 1.0;
                    for (int d = 0; d < n_embd; ++d) {
                        const size_t i = (size_t) (t * hc + c) * n_embd + d;
                        const size_t wi = (size_t) c * n_embd + d;
                        x_ref[i] = (float) ((double) opdk[wi] * x_ref[i] + gam[wi] * (delta[i] * d_scale));
                    }
                }
            }
            ck(cudaMemcpy(d_x, anc.data(), anc.size() * 4, cudaMemcpyHostToDevice), "c");
            q4_loop_mixer_combine(d_x, d_del, d_opdk, d_gam, n_embd, hc, rows, eps, drms, st);
            ck(cudaStreamSynchronize(st), "sync");
            std::vector<float> x_got(x_ref.size());
            ck(cudaMemcpy(x_got.data(), d_x, x_got.size() * 4, cudaMemcpyDeviceToHost), "c");
            if (max_diff(x_got, x_ref) > 1e-5f) {
                std::fprintf(stderr, "FAIL q4_loop_mixer_combine (rows=%d drms=%d): diff=%.2e\n",
                             rows, (int) drms, max_diff(x_got, x_ref));
                std::exit(1);
            }
        }

        for (bool per_stream : {true, false}) {
            const float omega = 0.15f;
            std::vector<float> cd_ref = anc;
            const int groups = per_stream ? (rows * hc) : rows;
            const int gw = per_stream ? n_embd : hc_dim;
            for (int g = 0; g < groups; ++g) {
                double ss0 = 0, sse = 0;
                for (int i = 0; i < gw; ++i) {
                    const size_t idx = (size_t) g * gw + i;
                    const double m = cd_ref[idx];
                    const double e = m + (double) omega * (m - (double) sprev[idx]);
                    ss0 += m * m;
                    sse += e * e;
                }
                const double sc = std::sqrt(ss0 / gw + eps) / std::sqrt(sse / gw + eps);
                for (int i = 0; i < gw; ++i) {
                    const size_t idx = (size_t) g * gw + i;
                    const double m = cd_ref[idx];
                    cd_ref[idx] = (float) ((m + (double) omega * (m - (double) sprev[idx])) * sc);
                }
            }
            ck(cudaMemcpy(d_x, anc.data(), anc.size() * 4, cudaMemcpyHostToDevice), "c");
            q4_loop_cd_hidden(d_x, d_sp, omega, n_embd, hc, rows, per_stream, eps, st);
            ck(cudaStreamSynchronize(st), "sync");
            std::vector<float> cd_got(cd_ref.size());
            ck(cudaMemcpy(cd_got.data(), d_x, cd_got.size() * 4, cudaMemcpyDeviceToHost), "c");
            if (max_diff(cd_got, cd_ref) > 1e-5f) {
                std::fprintf(stderr, "FAIL q4_loop_cd_hidden (rows=%d per_stream=%d): diff=%.2e\n",
                             rows, (int) per_stream, max_diff(cd_got, cd_ref));
                std::exit(1);
            }
        }

        cudaFree(d_anc); cudaFree(d_sp); cudaFree(d_del); cudaFree(d_ws); cudaFree(d_wa);
        cudaFree(d_gs); cudaFree(d_gm); cudaFree(d_opdk); cudaFree(d_gam);
        cudaFree(d_cat); cudaFree(d_stats); cudaFree(d_out); cudaFree(d_x);
    }
    std::printf("PASS loop_kernels (D=%d, entry_prep, entry_combine, mixer_combine, loop_cd_hidden; v3+v4, rows=1/5)\n", n_embd);
}

} // namespace

int main() {
    std::mt19937 rng(578);
    cudaStream_t st;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
    for (int d : {256, 2048}) test_loop_kernels(rng, st, d);
    ck(cudaStreamDestroy(st), "destroy");
}
