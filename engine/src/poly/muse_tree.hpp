#pragma once
#include "poly_tree.hpp"
namespace strata::poly {
// The current eight rows, updated before each graph launch on its own stream.
struct MuseGraphStep {
    long long offsets[16]; // physical KV row and rotary position per input
    PolyTreeSpec tree;
    int pos, local_start, local_count, local_stride;
    unsigned dropped; // number of expired prefix keys per query, four bits each
};
void muse_graph_step(MuseGraphStep* dst, const MuseGraphStep& step, void* stream);
void muse_graph_norm(const float* x, const float* w, float* y, int heads, int rot, float theta,
                     float eps, const MuseGraphStep* step, void* stream);
void muse_graph_attend(const float* q, const uint16_t* keys, const uint16_t* vals, float* score,
                       float* out, int window, int ring, const MuseGraphStep* step, void* stream, bool pair_values);

struct MuseTreePicks {
    int32_t tokens[8];
    int8_t parents[8];
    int matches, extras, selected;
};
constexpr int muse_tree_params = 1634;
constexpr int muse_prompt_params = muse_tree_params + 32*4 + 2;
constexpr int muse_prompt_limit = 2048;
constexpr int muse_transformer_params = 1000000;
void muse_transformer_select(const int32_t* ids, const float* logits, const float* gate,
                             const void* prev, const void* next, const float* hidden, int anchor,
                             float* scratch, const float* weights, MuseTreePicks* out, void* stream);
void muse_value_select(const int32_t* ids, const float* logits, const float* gate, const void* prev, const void* next,
                       float* scratch, const float* weights, const int32_t* history, int n, int width, MuseTreePicks* out, void* stream);
void muse_tree_select(const int32_t* ids, const float* logits, const float* gate, const void* prev, const void* next,
                      float* edges, const float* weights, const int32_t* history, int n, int prompt_n, bool repeat, MuseTreePicks* out, void* stream);
void muse_tree_norm(const float* x, const float* w, float* y, int heads, int rot, float theta,
                    int64_t pos, float eps, const PolyTreeSpec& tree, void* stream);
void muse_tree_attend(const float* q, const uint16_t* keys, const uint16_t* vals, int64_t pos, float* score,
                      float* out, int window, int ring, const PolyTreeSpec& tree, bool share_prefix, void* stream);
void muse_tree_commit(uint16_t* keys, uint16_t* vals, int64_t pos, int ring, float* features, int width, int n,
                      const PolyCommitPath& path, void* stream);
}
