#pragma once
#include "strata/gpu/metal.hpp"
#include <string>
namespace strata::poly::metal_detail {
void qwen_iq3_gate(void* stream, const void* slots, const void* ids, const void* xq, void* hidden_q8,
                   unsigned rows, float limit, bool iq3);
void qwen_iq(void* stream, const void* slots, const void* ids, const void* input, void* hidden, void* output,
             unsigned rows, unsigned offset, float limit, bool xs);
struct QArgs {
    const void* p[24]{};
    uint64_t stride=0,xstride=0,ystride=0,offset=0;
    int ni=0,no=0,rows=0,count=0,every=1,kind=0;
};
static_assert(sizeof(QArgs)==248);

void qrun(const std::string&,const QArgs&,void*,gpu::metal::Grid,size_t=0);
const char* quant_name(int);
/// Mmq::quantize() keeps rows of `cols` values in fp16 and Mmq::mul() multiplies them on the matrix units (mm.metal):
/// with --metal-optimize, where matmul2d compiles (Metal 4) and cols is whole 64-value steps.  Else q8_1 rows and
/// poly_mul, as before.
bool mm_rows(int64_t cols);
bool mm_gemm_ready();
enum class GemmPrec : int { F32 = 0, F16 = 1, F16_BF16 = 2, BF16 = 3 };
/// y (m rows of n floats) = a (m rows of k values) times b (n rows of k values) by matmul2d, fp32/fp16/bf16 rows where
/// they lie (mm.metal's poly_gemm).  False when the matrix units are not there (as mm_rows()): nothing is queued.
bool mm_gemm(const void* a,const void* b,float* y,int m,int n,int k,bool f32,void* stream);
bool mm_gemm_ex(const void* a,const void* b,float* y,int m,int n,int k,GemmPrec prec,void* stream);
void to_half(const float* x,void* out_h,int64_t cols,int64_t ld,int64_t rows,void* stream);
/// Off: q8_1 rows and poly_mul even where mm_rows() could hold (STRATA_METAL_MM=0 sets it at start), for tests and
/// comparisons.
void allow_mm_rows(bool on);
/// mm.metal's tile as "rows,outputs,values,simdgroups" (an instance mm.metal has); null: the default.  For benchmarks.
void set_mm_tile(const char* tile);
}

namespace strata::poly {
size_t metal_max_buffer_length() noexcept;
// ctx has (current, previous, older) IDs per token. The three metadata arrays live on the CPU.
void q4_ple_gather_dequant(const void* table, int type, size_t stride, uint64_t count,
                           const int32_t* ctx, const uint64_t* mult, const uint64_t* offsets,
                           const uint64_t* vocab, float* out, int rows, void* stream);
void q4_embed_gather(const void* table, int type, size_t stride, int vocab, const int32_t* tokens,
                     float* out, int rows, void* stream);
/// Read validated vocabulary rows directly from the resident verifier matrix.
void mmvq_rows_indexed(int ggml_type, const void* weights, const int32_t* row_ids, const void* x_q8_1, float* y,
                       int n_in, int n_out, int rows, void* stream);
}
