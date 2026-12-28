#pragma once
#include <cstdint>

namespace strata::poly::muse {
// A split FFN contains 78 tiles of 32 octets. Round cumulatively to avoid
// bias at 40% (12.8 octets per tile). Phase depends only on the layer.
#ifdef __CUDACC__
__host__ __device__
#endif
inline int fixed_prefix(int tile, int pct, int layer) {
    return (32 * tile * pct + (layer % 5) * 20 + 10) / 100;
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline bool fixed_drop(uint32_t cold, int rank, int tile, int pct, int layer) {
    const uint32_t bit = 1u << rank;
    const uint32_t earlier = cold & (bit - 1);
#ifdef __CUDA_ARCH__
    const int position = __popc(earlier);
#else
    int position = 0;
    for (uint32_t x = earlier; x; x &= x - 1) ++position;
#endif
    return (cold & bit) && position < fixed_prefix(tile+1,pct,layer) - fixed_prefix(tile,pct,layer);
}
}
