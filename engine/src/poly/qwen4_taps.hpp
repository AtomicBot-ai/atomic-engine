#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

namespace strata::poly {
// Short, single-sequence fixtures only. Keep both interpretations of the RadixArk
// layer IDs until an independent reference resolves the alignment.
class Qwen4Taps {
    static constexpr int layers[] = {19, 20, 23, 24, 27, 28, 31, 32, 35, 36};
    static constexpr int slots = sizeof(layers) / sizeof(*layers), width = 2048;
    std::unique_ptr<std::FILE, decltype(&std::fclose)> file_;
    std::vector<float> packed_, scratch_;
    int next_ = 0, slot_ = 0, rows_ = 0;

  public:
    explicit Qwen4Taps(const char* path) : file_(std::fopen(path, "wbx"), &std::fclose) {
        if (!file_) throw std::runtime_error("DFlash2 taps require a new writable file");
    }

    int positions() const { return next_; }

    // read copies contiguous rows from the mixed attention input before reuse.
    template<class Read> void capture(int layer, int64_t pos, int n, Read read, bool speculative = false) {
        if (std::find(layers, layers + slots, layer) == layers + slots) return;
        if (slot_ == slots || pos != next_ || n < 1 || n > 256 - next_ || layer != layers[slot_] || (slot_ && n != rows_))
            throw std::runtime_error("DFlash2 taps require ordered rows from position zero, at most 256");
        if (!slot_) {
            rows_ = n;
            packed_.resize(n * slots * width);
            scratch_.resize(n * width);
        }
        read(scratch_.data(), scratch_.size());
        for (int i = 0; i < n; ++i)
            std::copy_n(scratch_.data() + i * width, width, packed_.data() + (i * slots + slot_) * width);
        if (++slot_ != slots) return;
        if (!speculative) commit(n);
    }

    // Publish only the prefix retained by the target. A rejected row must
    // never become context for the next proposal at the same position.
    void commit(int n) {
        if (slot_ != slots || n < 1 || n > rows_) throw std::logic_error("invalid DFlash2 tap commit");
        const size_t count = n * slots * width;
        if (std::fwrite(packed_.data(), sizeof(float), count, file_.get()) != count ||
            std::fflush(file_.get()))
            throw std::runtime_error("cannot write DFlash2 taps");
        next_ += n;
        slot_ = 0;
    }
};
} // namespace strata::poly
