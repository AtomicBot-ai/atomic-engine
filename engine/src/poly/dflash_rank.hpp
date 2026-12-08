#pragma once

namespace strata::poly::df_rank {
// Version 1. The selector result reserves 7 rows of 34 floats before this
// extension. Replay metadata follows the weights and is updated separately.
constexpr int features = 20, candidates = 4, offset = 7 * 34;
constexpr int record = features + 1, trace_words = record * candidates;
constexpr int weights = offset + trace_words, end = weights + features;
constexpr int enable = 16, trace = 32;
}
