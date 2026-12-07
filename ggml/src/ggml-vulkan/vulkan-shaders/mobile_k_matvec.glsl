// The Honor Adreno compiler fails to link the unrolled K kernels. Keep
// the work per lane small and reuse the standard offsets and reduction.
// Block indexing follows dequantize_row_q{4,5,6}_K in ggml-quants.c.
float mobile_k_weight(uint block, uint k) {
#ifdef DATA_A_Q6_K
    uint group = (k / 32) & 3u;
    uint low = uint(data_a[block].ql[(k / 128) * 64 + (k & 63u)]);
    uint high = uint(data_a[block].qh[(k / 128) * 32 + (k & 31u)]);
    uint q = ((low >> (4 * (group / 2))) & 15u) | (((high >> (2 * group)) & 3u) << 4);
    return float(data_a[block].d) * float(data_a[block].scales[k / 16]) * (float(q) - 32.0);
#else
    uint group = k / 32;
    uint slot = group & 3u;
    uint s = uint(data_a[block].scales[slot]);
    uint m = uint(data_a[block].scales[slot + 4]);
    uint extra = uint(data_a[block].scales[slot + 8]);
    uint scale = group < 4 ? s & 63u : (extra & 15u) | ((s >> 6) << 4);
    uint minimum = group < 4 ? m & 63u : (extra >> 4) | ((m >> 6) << 4);
    uint pair = uint(data_a[block].qs[(k / 64) * 32 + (k & 31u)]);
    uint q = (pair >> (4 * (group & 1u))) & 15u;
#ifdef DATA_A_Q5_K
    q |= ((uint(data_a[block].qh[k & 31u]) >> group) & 1u) << 4;
#endif
    vec2 dm = vec2(data_a[block].dm);
    return dm.x * float(scale) * float(q) - dm.y * float(minimum);
#endif
}

void compute_outputs(uint first_row, uint num_rows) {
    uint a, b, d;
    get_offsets(a, b, d);
    uint lane = gl_LocalInvocationID.x;
    for (uint n = 0; n < num_rows; ++n) {
        for (uint j = 0; j < NUM_COLS; ++j) {
            temp[j][n] = FLOAT_TYPE(0);
        }
        uint base = a + (first_row + n) * (p.ncols / QUANT_K);
        [[dont_unroll]] for (uint k = lane; k < p.ncols; k += gl_WorkGroupSize.x) {
            FLOAT_TYPE w = FLOAT_TYPE(mobile_k_weight(base + k / QUANT_K, k % QUANT_K));
            for (uint j = 0; j < NUM_COLS; ++j) {
                temp[j][n] = fma(w, FLOAT_TYPE(data_b[b + j * p.batch_stride_b + k]), temp[j][n]);
            }
        }
    }
    reduce_result(temp, d, first_row, num_rows, lane);
}
