// Included in nemochonk.cu's private namespace. One CTA shares 16 IQ2_S
// rows across up to eight Q8_1 columns. Keep the two integer divisions
// and the floating point addition tree of iq_kernels.cu's row_dot<22>.
struct NanoTiles {
    struct Tile { int start, width; };
    static constexpr int Min = 5;
    Tile tile[kMmvqSlotsMax / Min];
};

template<int K>
__global__ void nano_iq2s_tc(MmvqSlots slots, NanoTiles tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const auto tile = tiles.tile[blockIdx.y];
    const int lane = threadIdx.x, part = threadIdx.y;
    const int g = lane / 4, t = lane % 4;
    const int row = blockIdx.x * 16 + g;
    const auto* w = static_cast<const block_iq2_s*>(slots.w[tile.start]) + row * (K/256);
    // Duplicate column zero in padding lanes. Only real columns are stored.
    const auto* x = static_cast<const block_q8_1*>(slots.x[tile.start + (g < tile.width ? g : 0)]);
    float sums[4][4] = {};
    // Warp 'part' handles virtual lanes part, part+8, part+16, part+24.
    // Successive sets of four blocks accumulate in the same lane.
#pragma unroll 4
    for (int b = 0; b < K/256; ++b) {
        const auto& q = x[b*8 + part];
        const float dx = __low2float(q.ds);
        const float sx[2] = {__shfl_sync(0xffffffff, dx, t*8), __shfl_sync(0xffffffff, dx, t*8+4)};
        int a[2][2], scales[2];
        float dw[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const auto& block = w[b + r*8*(K/256)];
            dw[r] = __half2float(block.d);
            scales[r] = block.scales[part];
            const unsigned hi = block.qh[part];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int i = h*2 + t/2;
                const int j = part*4 + i;
                const unsigned idx = block.qs[j] | (((hi >> (2*i)) & 3) << 8);
                const unsigned mag = unsigned(iq2s_grid[idx] >> (32*(t%2)));
                const unsigned mask = (block.qs[32+j] >> (4*(t%2))) & 15;
                // Same byte sign expansion as iq_kernels.cu's signed_grid.
                const unsigned ones = (mask * 0x00204081u) & 0x01010101u;
                a[h][r] = (mag ^ (ones * 255u)) + ones;
            }
        }
        int dot[2][4];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int v = reinterpret_cast<const int*>(q.qs)[h*4+t];
            asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
                : "=r"(dot[h][0]), "=r"(dot[h][1]), "=r"(dot[h][2]), "=r"(dot[h][3])
                : "r"(a[h][0]), "r"(a[h][1]), "r"(v), "r"(0));
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int s = scales[i/2], lo = dot[0][i], hi = dot[1][i];
            const int value = (lo*(s & 15) + hi*(s >> 4) + (lo+hi)/2)/4;
            sums[b%4][i] += (dw[i/2]*sx[i%2])*value;
        }
    }
    __shared__ float partial[4][8][32];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        partial[i][part][lane] = (sums[0][i]+sums[2][i]) + (sums[1][i]+sums[3][i]);
    __syncthreads();
    if (part < 4) {
        const int col = 2*t + part%2;
        if (col >= tile.width) return;
        const auto& p = partial[part];
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = p[i][lane]+p[i+4][lane];
        slots.y[tile.start+col][row+8*(part/2)] = (v[0]+v[2]) + (v[1]+v[3]);
    }
#endif
}

int grouped_iq2s(const MmvqSlots& slots, int count, int in, int out, cudaStream_t stream) {
    NanoTiles tiles{};
    MmvqSlots tail{};
    int nt = 0, left = 0;
    for (int j = 0; j < count; ) {
        int end = j+1;
        while (end < count && slots.w[end] == slots.w[j]) ++end;
        while (end-j >= NanoTiles::Min) {
            int width = std::min(8, end-j);
            tiles.tile[nt++] = {j, width};
            j += width;
        }
        for (; j < end; ++j, ++left) {
            tail.w[left] = slots.w[j];
            tail.x[left] = slots.x[j];
            tail.y[left] = slots.y[j];
        }
    }
    if (nt) {
        dim3 grid(out/16, nt), block(32, 8);
        if (in == Latent) nano_iq2s_tc<Latent><<<grid,block,0,stream>>>(slots, tiles);
        else nano_iq2s_tc<Wide><<<grid,block,0,stream>>>(slots, tiles);
        check(cudaGetLastError());
    }
    if (left) require(native_mmvq_slots(22, tail, left, in, out, stream), "unsupported IQ2_S tail");
    return count - left;
}
