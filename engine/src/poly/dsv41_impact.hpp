// Research-only, single-sequence DeepSeek 1214 intervention. This header is
// used only in a diagnostic build. No gains or expert masks live in a GGUF.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace strata::poly {

struct Dsv41Impact {
    static constexpr int layers = 40, width = 5120, chunk = 6;
    static inline thread_local Dsv41Impact* active = nullptr;
    std::uint64_t mask = 0;
    bool fitting = false, scaled = false;
    std::array<int, layers> visited{}, omitted{}, trained{};
    std::vector<float> shared, total, gain;
    std::vector<double> ss, sy;

    Dsv41Impact() : shared(chunk * width), total(chunk * width), gain(layers * width, 1.f),
                    ss(layers * width), sy(layers * width) {
        if (active) throw std::logic_error("nested DS41 diagnostic");
        active = this;
    }
    Dsv41Impact(const Dsv41Impact&) = delete;
    ~Dsv41Impact() { active = nullptr; }

    bool begin_layer(int il, int n) {
        if (il < 0 || il >= layers || n < 1 || n > chunk)
            throw std::logic_error("unexpected diagnostic layer or row count");
        visited[il] += n;
        if (!(mask & (std::uint64_t(1) << il))) return false;
        omitted[il] += n;
        return true;
    }
    void check(int rows) const {
        for (int l = 0; l < layers; ++l)
            if (visited[l] != rows || omitted[l] != (((mask >> l) & 1) ? rows : 0))
                throw std::logic_error("DS41 intervention coverage mismatch");
    }
    // Fit a diagonal map from the shared expert to the normal FFN sum.
    // No target logits, continuation IDs or test rows are used here.
    void accumulate(int il, int n) {
        for (int j = 0; j < n * width; ++j) {
            const int k = il * width + j % width;
            const double a = shared[j], b = total[j];
            if (!std::isfinite(a) || !std::isfinite(b))
                throw std::runtime_error("nonfinite DS41 calibration");
            ss[k] += a * a;
            sy[k] += a * b;
        }
        trained[il] += n;
    }
    void seal() {
        for (int l = 0; l < layers; ++l) {
            if (trained[l] < 16 || trained[l] != trained.front())
                throw std::logic_error("incomplete DS41 calibration");
            double power = 0.;
            for (int j = 0; j < width; ++j) power += ss[l * width + j];
            if (!(power > 0.)) throw std::logic_error("empty shared expert");
            // Shrink toward the identity with 16 pseudo-observations
            // of layer-average energy. Bound extrapolation to [0,2].
            const double prior = 16. * power / (double(width) * trained[l]);
            for (int j = 0; j < width; ++j) {
                const int k = l * width + j;
                gain[k] = float(std::clamp((sy[k] + prior) / (ss[k] + prior), 0., 2.));
            }
        }
        fitting = false;
    }
    void adjust(int il, int n) {
        for (int j = 0; j < n * width; ++j)
            shared[j] *= gain[il * width + j % width];
    }
};

}  // namespace strata::poly
