#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace strata::poly {
// Predictor1214 head. Layout is fixed by pack_micro.py. The four matrices
// are transposed at export so each input updates contiguous output values.
class Ds41MicroPredictor {
    struct Parameters {
        float layer[40][12], slot[40 * 384][8];
        float proj[256][24], pb[24], a[90][96], ab[96];
        float b[96][64], bb[64], c[64][21], cb[21];
    };
    static_assert(sizeof(Parameters) == 145837 * sizeof(float));
    Parameters p;

    template<size_t N, size_t M>
    static void linear(const float* x, const float (&w)[N][M], const float (&bias)[M],
                       float* y, bool silu = true) {
        std::copy_n(bias, M, y);
        for (size_t i = 0; i < N; ++i) {
            const float v = x[i];
            for (size_t j = 0; j < M; ++j) y[j] += v * w[i][j];
        }
        if (silu)
            for (size_t j = 0; j < M; ++j) y[j] /= 1.f + std::exp(-y[j]);
    }

    static float rounded(float x, unsigned shift) {
        std::uint32_t u;
        std::memcpy(&u, &x, sizeof(u));
        const unsigned mask = (1u << shift) - 1;
        u = (u + (mask >> 1) + ((u >> shift) & 1u)) & ~mask;
        std::memcpy(&x, &u, sizeof(u));
        return x;
    }

    // Error caps are calibrated at a 1% violation budget. Neither the cap
    // nor the predicted-error cutoff specifies a target skip rate.
    static float cutoff(const char* cap) {
        if (!cap || !*cap || !std::strcmp(cap, "40")) return 0.3330230712890625f;
        if (!std::strcmp(cap, "35")) return 0.2885284423828125f;
        // RD03 local calibration on 600 positions per layer.
        if (!std::strcmp(cap, "30")) return 0.2284698486328125f;
        if (!std::strcmp(cap, "25")) return 0.1911163330078125f;
        throw std::invalid_argument("DS41 micro cap must be 25, 30, 35, 40 or adaptive");
    }

    static std::array<float, 40> calibrated_cutoffs(const char* cap) {
        if (cap && !std::strcmp(cap, "adaptive")) {
            // Zero-based 1214 layers ranked by the mean SHARED probe KL
            // on Code, Math and Logic. Each group uses its own RD03 cutoff.
            constexpr float c15 = 0.1274871826171875f;
            constexpr float c20 = 0.15234375f;
            constexpr float c40 = 0.308441162109375f;
            constexpr float c45 = 0.3506927490234375f;
            return {{
                c20, c40, c40, c45, c45, c45, c40, c20, c40, c15,
                c15, c20, c20, c20, c15, c20, c20, c15, c15, c15,
                c20, c15, c15, c40, c40, c15, c45, c40, c20, c15,
                c45, c40, c45, c45, c45, c20, c45, c40, c40, c45,
            }};
        }
        std::array<float, 40> result;
        result.fill(cutoff(cap));
        return result;
    }

    const std::array<float, 40> cutoffs_;

public:
    float threshold(int il) const {
        if (il < 0 || il >= 40) throw std::logic_error("DS41 predictor layer");
        return cutoffs_[il];
    }

    explicit Ds41MicroPredictor(const char* path, const char* cap = nullptr)
        : cutoffs_(calibrated_cutoffs(cap)) {
        std::FILE* f = std::fopen(path, "rb");
        if (!f) throw std::runtime_error("DS41 predictor open");
        char magic[8];
        const bool ok = std::fread(magic, 1, 8, f) == 8 && !std::memcmp(magic, "DS41MH01", 8) &&
                        std::fread(&p, 1, sizeof(p), f) == sizeof(p) && std::fgetc(f) == EOF && !std::ferror(f);
        std::fclose(f);
        if (!ok) throw std::runtime_error("DS41 predictor format");
    }

    // RD03 stored the input as BF16, then the normalized sketch as FP16.
    static void sketch(const float* x, float* s) {
        std::fill_n(s, 256, 0.f);
        for (int i = 0; i < 20; ++i)
            for (int j = 0; j < 256; ++j) s[j] += rounded(x[i * 256 + j], 16);
        float norm = 0;
        for (int j = 0; j < 256; ++j) norm += s[j] * s[j];
        norm = std::max(std::sqrt(norm), 1.e-12f);
        for (int j = 0; j < 256; ++j) {
            const float v = (s[j] / norm) * 16.f;
            s[j] = std::abs(v) < 0x1p-14f ? std::nearbyint(v * 0x1p24f) * 0x1p-24f : rounded(v, 13);
        }
    }

    // At most C(6, 3) masks can tie for the largest feasible skip count.
    struct Options {
        int size;
        unsigned mask[20];
        float error[20];
    };

    // Bit k refers to the original router position. No reordering or rescaling.
    unsigned omit(const float* s, int il, const int* ids, const float* weights,
                  Options* options = nullptr) const {
        const float limit = threshold(il);
        float features[90], a[96], b[64], c[21];
        linear(s, p.proj, p.pb, features);
        std::copy_n(p.layer[il], 12, features + 24);
        for (int i = 0; i < 6; ++i) {
            if (ids[i] < 0 || ids[i] >= 384 || !(weights[i] >= 0.f) || !std::isfinite(weights[i]))
                throw std::logic_error("DS41 predictor route");
            std::copy_n(p.slot[il * 384 + ids[i]], 8, features + 36 + i * 8);
            features[84 + i] = 4.f * weights[i];
        }
        linear(features, p.a, p.ab, a);
        linear(a, p.b, p.bb, b);
        linear(b, p.c, p.cb, c, false);
        float v[6], pair[6][6]{};
        for (int i = 0; i < 6; ++i)
            v[i] = weights[i] * std::exp(1.6f * std::tanh(features[36 + i * 8] + c[i]));
        int k = 6;
        for (int i = 0; i < 6; ++i)
            for (int j = i + 1; j < 6; ++j)
                pair[i][j] = v[i] * v[j] * .36f * std::tanh(c[k++]);

        // Extend subsets by their highest bit, adding its norm and cross terms.
        float q[64]{};
        unsigned count[64]{};
        for (int j = 0; j < 6; ++j) {
            const unsigned bit = 1u << j;
            for (unsigned m = 0; m < bit; ++m) {
                float val = q[m] + v[j] * v[j];
                for (int i = 0; i < j; ++i) if (m & (1u << i)) val += pair[i][j];
                q[m | bit] = val;
                count[m | bit] = count[m] + 1;
            }
        }
        if (!std::isfinite(q[63])) throw std::runtime_error("DS41 predictor nonfinite");
        const float denom = std::max(.02f, q[63]);
        unsigned best = 0;
        float best_err = 0;
        if (options) options->size = 0;
        // Always retain one real expert, as in the training selector.
        for (unsigned m = 1; m < 63; ++m) {
            if (count[m] < count[best]) continue;
            const float err = std::sqrt(std::max(q[m], 1.e-10f) / denom);
            if (!(err <= limit)) continue;
            if (options) {
                if (count[m] > count[best]) options->size = 0;
                const int i = options->size++;
                options->mask[i] = m;
                options->error[i] = err;
            }
            if (count[m] > count[best] || err < best_err) {
                best = m;
                best_err = err;
            }
        }
        return best;
    }

    struct CostStats {
        uint64_t before = 0, after = 0;
        int switched = 0;
        double extra_error = 0;
        float max_error = 0;
    };

    // Start from the regular masks. Charge only for expert matrices no
    // other row still needs. One deterministic pass cannot raise the sum
    // of unique cold bytes at this snapshot. Break ties by predicted error.
    template<size_t Stride>
    static CostStats prefer_resident(int rows, const int (*ids)[Stride], const Options* options,
                                     const uint64_t* cold, unsigned* masks) {
        static_assert(Stride >= 6);
        unsigned uses[384]{};
        auto update = [&](int r, unsigned mask, bool add) {
            for (int k = 0; k < 6; ++k) if (!(mask & (1u << k))) {
                auto& n = uses[ids[r][k]];
                if (add) ++n;
                else --n;
            }
        };
        auto bytes = [&] {
            uint64_t sum = 0;
            for (int id = 0; id < 384; ++id) if (uses[id]) sum += cold[id];
            return sum;
        };
        CostStats stats;
        for (int r = 0; r < rows; ++r) update(r, masks[r], true);
        stats.before = bytes();
        for (int r = 0; r < rows; ++r) {
            const auto& opts = options[r];
            if (opts.size < 2) continue;
            update(r, masks[r], false);
            uint64_t least = 0;
            int choice = 0, original = -1;
            for (int j = 0; j < opts.size; ++j) {
                const unsigned mask = opts.mask[j];
                if (mask == masks[r]) original = j;
                uint64_t added = 0;
                for (int k = 0; k < 6; ++k) {
                    const int id = ids[r][k];
                    if (!(mask & (1u << k)) && !uses[id]) added += cold[id];
                }
                if (!j || added < least || (added == least && opts.error[j] < opts.error[choice])) {
                    least = added;
                    choice = j;
                }
            }
            if (original < 0) throw std::logic_error("DS41 missing baseline mask");
            if (choice != original) {
                ++stats.switched;
                stats.extra_error += opts.error[choice] - opts.error[original];
                stats.max_error = std::max(stats.max_error, opts.error[choice]);
                masks[r] = opts.mask[choice];
            }
            update(r, masks[r], true);
        }
        stats.after = bytes();
        if (stats.after > stats.before) throw std::logic_error("DS41 expert cost increased");
        return stats;
    }
};
}  // namespace strata::poly
