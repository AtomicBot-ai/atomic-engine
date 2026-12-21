#pragma once

#include <memory>
#include <string>

namespace strata::poly {

// Nano's three-stream recurrence and latent experts currently support one
// sequence. The caller supplies the complete prompt for each new request.
struct NemoChonk {
    static constexpr int context = 2048;
    static constexpr int vocab = 262144;
    static constexpr int eos = 2;

    virtual ~NemoChonk() = default;
    virtual void reset() = 0;
    static constexpr int max_batch = 256;
    virtual void prefill(const int* ids, int count, int batch) = 0;
    virtual void step(int id, int pos) = 0;
    virtual const float* logits() = 0;
    static std::unique_ptr<NemoChonk> open(const std::string& path, int capacity);
};

}  // namespace strata::poly
