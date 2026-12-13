// Qwen4 mapped token table (#656). Check the first and last row, repeated IDs,
// all four residual streams, and the device bounds guard for invalid IDs.
#include "test_utils.hpp"
#include "../src/poly/quantized.hpp"
#include "ggml.h"
#include <cstdint>

int main() {
    g::Stream stream = nullptr;
    ck(g::stream_create(&stream));
    constexpr int vocab = 5, dim = 2048, rows = 6;
    const int32_t tokens[rows] = {4, 0, 2, 4, -1, 5};
    Buffer ids(sizeof(tokens)), out(rows * 4 * dim * sizeof(float));
    ids.put(tokens, sizeof(tokens));
    const auto src = values(vocab * dim, 0.75f);
    std::vector<float> importance(dim, 1.f);
    int bad = 0;
    for (int type : {2,3,6,7,8,10,11,12,13,14,16,17,18,19,20,21,22,23,29,39,42}) {
        auto t = ggml_type(type);
        ggml_quantize_init(t);
        const auto stride = ggml_row_size(t, dim);
        std::vector<uint8_t> table(vocab * stride);
        if (ggml_quantize_chunk(t, src.data(), table.data(), 0, vocab, dim, importance.data()) != table.size())
            throw std::runtime_error("token quantization size");
        Buffer d_tab(table.size());
        d_tab.put(table.data(), table.size());
        strata::poly::q4_embed_gather(d_tab.ptr, type, stride, vocab, ids.as<int32_t>(), out.as<float>(), rows, stream);
        ck(g::stream_synchronize(stream));
        std::vector<float> ref(rows * 4 * dim);
        for (int i = 0; i < rows; ++i) {
            if (tokens[i] < 0 || tokens[i] >= vocab) continue;
            for (int c = 0; c < 4; ++c)
                ggml_get_type_traits(t)->to_float(table.data() + tokens[i] * stride,
                                                   ref.data() + (i * 4 + c) * dim, dim);
        }
        bad += compare(out.read<float>(ref.size()), ref, ggml_type_name(t), 1e-4f);
    }
    ck(g::stream_destroy(stream));
    return bad != 0;
}
