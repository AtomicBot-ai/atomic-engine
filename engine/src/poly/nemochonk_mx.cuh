// Each descriptor belongs to one expert. Preserve the routed row index
// for the down projection and for restoring the original top-k order.
struct MxTiles {
    static constexpr int Count = 80;
    struct Tile {
        const block_mxfp4* w;
        uint16_t row[16];
        int cols;
    } tiles[Count];
};
static_assert(Batch*Top <= 65536 && sizeof(MxTiles) <= 4000);

// Decode four consecutive E2M1 nibbles to signed integers at twice
// their value. Raw PRMT sign-extends positive table bytes to zero for
// negative codes. The masked lookup supplies 128 - magnitude in either
// case. Bytes stay in [116,140], so no carry can cross byte boundaries.
__device__ __forceinline__ unsigned mx_codes(unsigned sel) {
    unsigned twice;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(twice) :
        "r"(0x06040200u), "r"(0x18100c08u), "r"(sel));
    return (twice + __byte_perm(0x7d7e7f80u, 0x74787a7cu, sel)) ^ 0x80808080u;
}

// One block computes 16 outputs for up to 16 tokens. Interleave the
// two activation halves to match the low/high nibble order in GGUF.
template<int K>
__global__ void nano_mx_tc(MxTiles tiles, const block_q8_1* input, float* output) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int Rows = K == Wide ? Latent : Wide;
    constexpr int Parts = 4;
    const auto& tile = tiles.tiles[blockIdx.y];
    const int lane = threadIdx.x, part = threadIdx.y;
    const int g = lane/4, t = lane%4, row = blockIdx.x*16 + g;
    const auto* w = tile.w + row*(K/32);
    const block_q8_1* x[2];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int idx = tile.row[g+c*8 < tile.cols ? g+c*8 : 0];
        x[c] = input + (K == Wide ? idx : idx/Top)*(K/32);
    }
    float sum[2][4] = {};
#pragma unroll 2
    for (int b = part; b < K/32; b += Parts) {
        unsigned a[4];
        float dw[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const auto& block = w[b + r*8*(K/32)];
            const auto* p = block.qs + t*4;
            // Rows start on four-byte boundaries and each block is 17
            // bytes. For an aligned word avoid reading past the last block.
            const int shift = (part+1)&3;
            const auto* words = reinterpret_cast<const unsigned*>(p-shift);
            unsigned sel = __funnelshift_r(words[0], words[shift != 0], shift*8);
            a[r] = mx_codes(sel);
            a[r+2] = mx_codes(sel>>16);
            dw[r] = __uint_as_float(block.e ? unsigned(block.e)<<23 : 0x00400000u)*0.5f;
        }
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            if (c && tile.cols <= 8) break;
            const auto& q = x[c][b];
            const auto* v = reinterpret_cast<const unsigned*>(q.qs) + t;
            unsigned lo = __byte_perm(v[0],v[4],0x5140), hi = __byte_perm(v[0],v[4],0x7362);
            float dx = __low2float(q.ds);
            float sx[2] = {__shfl_sync(0xffffffff, dx, t*8), __shfl_sync(0xffffffff, dx, t*8+4)};
            int d[4];
            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "r"(0));
#pragma unroll
            for (int i = 0; i < 4; ++i) sum[c][i] += (dw[i/2]*sx[i%2])*d[i];
        }
    }
    __shared__ float partial[2][4][Parts][32];
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int i = 0; i < 4; ++i) partial[c][i][part][lane] = sum[c][i];
    __syncthreads();
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        int col = c*8 + 2*t + part%2;
        if (col >= tile.cols) continue;
        const auto& p = partial[c][part];
        output[tile.row[col]*Rows + row + 8*(part/2)] =
            (p[0][lane]+p[2][lane]) + (p[1][lane]+p[3][lane]);
    }
#endif
}

// Four routed columns reuse a weight decode. Match the MMVQ layout:
// two lanes per 32 codes, each lane accumulates blocks b and b+64,
// then reduce warps in order and lanes by xor 16, 8, 4, 2, 1.
struct StreamTiles {
    static constexpr int Count = 144;
    struct Tile {
        const block_mxfp4* w;
        uint16_t row[4];
        int cols;
    } tiles[Count];
};
static_assert(sizeof(StreamTiles) <= 4000 && StreamBatch*Top <= 65536);

template<int K>
__global__ void mx_stream_mmvq(StreamTiles tiles, const block_q8_1* input, float* output) {
    constexpr int Rows = K == Wide ? Latent : Wide;
    constexpr int Warps = K == Wide ? 4 : 2;
    constexpr int M = 4;
    const auto& tile = tiles.tiles[blockIdx.y];
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int row = blockIdx.x*M;
    const int offset = (lane%2)*2;
    float sum[M][4] = {};
#pragma unroll
    for (int step = 0; step < K/32; step += 64) {
        const int b = step + 16*warp + lane/2;
        if (b >= K/32) continue;
        int w[M][4];
        float scale[M];
#pragma unroll
        for (int r = 0; r < M; ++r) {
            const auto& block = tile.w[(row+r)*(K/32)+b];
            const int shift = (b+1)&3;
            const auto* words = reinterpret_cast<const unsigned*>(block.qs + offset*4 - shift);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                unsigned v = __funnelshift_r(words[i], words[i+(shift!=0)], shift*8);
                unsigned a = mx_codes(v), h = mx_codes(v>>16);
                w[r][i] = __byte_perm(a, h, 0x6420);
                w[r][i+2] = __byte_perm(a, h, 0x7531);
            }
            scale[r] = __uint_as_float(block.e ? unsigned(block.e)<<23 : 0x00400000u)*0.5f;
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int j = tile.row[c];
            const auto& x = input[(K == Wide ? j : j/Top)*(K/32) + b];
            const auto* q = reinterpret_cast<const int*>(x.qs) + offset;
#pragma unroll
            for (int r = 0; r < M; ++r) {
                int d = __dp4a(w[r][0], q[0], 0);
                d = __dp4a(w[r][1], q[1], d);
                d = __dp4a(w[r][2], q[4], d);
                d = __dp4a(w[r][3], q[5], d);
                sum[r][c] += (scale[r]*__low2float(x.ds))*d;
            }
        }
    }
    __shared__ float partial[Warps][4][M][32];
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int r = 0; r < M; ++r) partial[warp][c][r][lane] = sum[r][c];
    __syncthreads();
#pragma unroll
    for (int c = warp; c < 4; c += Warps) {
        if (c >= tile.cols) continue;
#pragma unroll
        for (int r = 0; r < M; ++r) {
            float v = partial[0][c][r][lane];
#pragma unroll
            for (int j = 1; j < Warps; ++j) v += partial[j][c][r][lane];
            if constexpr (Warps == 2) v = (v + 0.f) + 0.f;
            v = warp_sum(v);
            if (lane == r) output[tile.row[c]*Rows + row + r] = v;
        }
    }
}
