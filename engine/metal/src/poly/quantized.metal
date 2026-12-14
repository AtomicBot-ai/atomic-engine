// dequant.metal (the block decoders, after the quant header) is prepended by quantized.cpp.
struct QArgs {
    device void* p[24]; ulong stride,xstride,ystride,offset;
    int ni,no,rows,count,every,kind;
};
kernel void poly_quantize(constant QArgs& a [[buffer(0)]],uint2 group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]],uint2 shape [[threads_per_threadgroup]]) {
    int row=a.p[2]?static_cast<device int*>(a.p[2])[group.y]:int(group.y);
    float v=static_cast<device float*>(a.p[0])[ulong(row)*a.xstride+group.x*32+lane];
    if(a.kind==1) {float u=static_cast<device float*>(a.p[3])[ulong(row)*a.xstride+group.x*32+lane];v=v/(1+exp(-v))*u;}
    float d=simd_max(abs(v))/127.0f,sum=v;
    for(uint k=16;k;k>>=1) sum+=simd_shuffle_xor(sum,k);
    device uchar* dst=static_cast<device uchar*>(a.p[1])+(ulong(group.y)*(a.ni/32)+group.x)*36;
    reinterpret_cast<device char*>(dst+4)[lane]=char(d?round(v/d):0);
    if(!lane) { reinterpret_cast<device half*>(dst)[0]=half(d);reinterpret_cast<device half*>(dst)[1]=half(sum); }
}
// Mmq::quantize() on the matrix-unit path (mm.metal): the rows in fp16, row i from row ids[i] of x; four values a
// thread (a row is whole 64-value steps), a threadgroup row of them to each row
kernel void poly_tohalf(constant QArgs& a [[buffer(0)]],uint2 tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],uint2 shape [[threads_per_threadgroup]]) {
    const uint k=(tg.x*shape.x+tid)*4,row=tg.y;
    if(k>=uint(a.ni)) return;
    const int from=a.p[2]?static_cast<device int*>(a.p[2])[row]:int(row);
    device const float* x=static_cast<device float*>(a.p[0])+ulong(from)*a.xstride+k;
    const float4 v=a.xstride%4?float4(x[0],x[1],x[2],x[3]):*reinterpret_cast<device const float4*>(x);
    *reinterpret_cast<device half4*>(static_cast<device half*>(a.p[1])+ulong(row)*a.ni+k)=half4(v);
}
// Sum over the 16-value piece il of a block of its weights times xv (the row's values there; xs their sum, where the
// dot asks for it with kSum): from the block decoder, or with a dot of the type's own (dot_<type>)
template<typename Block,void Deq(device const Block*,short,thread float4x4&)>
struct DeqDot {
    enum { kSum=0 };
    static float run(device const Block* b,short il,thread const float* xv,float) {
        float4x4 d; Deq(b,il,d);
        float s=0;
        for(int j=0;j<16;++j) s+=d[j/4][j%4]*xv[j];
        return s;
    }
};
// The types' own dots: the decoders' values with their scales (and minimums, against xs) out of the sum, and wider
// loads.  The same values as dequant.metal's decoders, summed in another order.
struct dot_q8_0 {
    enum { kSum=0 };
    static float run(device const block_q8_0* b,short il,thread const float* xv,float) {
        device const ushort* q=reinterpret_cast<device const ushort*>(b->qs+16*il);   // 2-byte aligned (34-byte blocks)
        float s=0;
        for(int j=0;j<8;++j) {
            const ushort v=q[j];
            s+=float(as_type<char>(uchar(v&255)))*xv[2*j]+float(as_type<char>(uchar(v>>8)))*xv[2*j+1];
        }
        return float(b->d)*s;
    }
};
struct dot_q2_0 {   // 2-bit codes, the lowest first, minus 1
    enum { kSum=1 };
    static float run(device const block_q2_0* b,short il,thread const float* xv,float xs) {
        device const ushort* q=reinterpret_cast<device const ushort*>(b->qs+4*il);
        const uint v=uint(q[0])|(uint(q[1])<<16);
        float s=0;
        for(int j=0;j<16;++j) s+=float((v>>(2*j))&3)*xv[j];
        return float(b->d)*(s-xs);
    }
};
struct dot_nvfp4 {
    enum { kSum=0 };
    static float run(device const block_nvfp4* b,short il,thread const float* xv,float) {
        device const uint* q=reinterpret_cast<device const uint*>(b->qs+8*il);
        const uint lo=q[0],hi=q[1];
        float s=0;
        for(int j=0;j<4;++j)
            s+=kvalues_nvfp4_f[(lo>>(8*j))&15]*xv[j]+kvalues_nvfp4_f[(hi>>(8*j))&15]*xv[4+j]+
               kvalues_nvfp4_f[(lo>>(8*j+4))&15]*xv[8+j]+kvalues_nvfp4_f[(hi>>(8*j+4))&15]*xv[12+j];
        return nvfp4_scale(b->d[il])*s;
    }
};
// Adapted from PolyStrata 8f5251751854. Preserve poly_mul's 32-lane
// reduction for each projection. Eight SIMD groups produce one Q8_1 block.
struct GuSituArgs {
    device void* p[6];
    ulong stride, offset;
    int ni, ff, every;
    float beta, lb;
};
kernel void poly_gu_situ_q8_0(constant GuSituArgs& a [[buffer(0)]], uint2 group [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    const uint row = group.y, lane = tid & 31, warp = tid >> 5;
    const int id = static_cast<device int*>(a.p[3])[row];
    if (id < 0) return;
    device const uchar* w = static_cast<device const uchar* device const*>(a.p[0])[id] + a.offset;
    device const uchar* x = static_cast<device uchar*>(a.p[1]) + ulong(row / a.every) * a.stride;
    const ulong per = a.ni / 32;
    device const block_q8_0* g = reinterpret_cast<device const block_q8_0*>(w) + (group.x * 32 + warp * 4) * per;
    device const block_q8_0* u = g + a.ff * per;
    float ag[4] = {}, au[4] = {};
    for (int start = lane * 16; start < a.ni; start += 512) {
        device const uchar* b = x + (start / 32) * 36;
        const float d = float(*reinterpret_cast<device const half*>(b));
        device const char4* q = reinterpret_cast<device const char4*>(b + 4 + start % 32);
        float xv[16];
        for (int j = 0; j < 4; ++j) {
            const float4 v = d * float4(q[j]);
            for (int k = 0; k < 4; ++k) xv[4*j+k] = v[k];
        }
        for (int j = 0; j < 4; ++j) {
            const ulong off = j * per + start / 32;
            ag[j] += dot_q8_0::run(g + off, short((start % 32) / 16), xv, 0.f);
            au[j] += dot_q8_0::run(u + off, short((start % 32) / 16), xv, 0.f);
        }
    }
    threadgroup float sh[32];
    for (int j = 0; j < 4; ++j) {
        float gv = simd_sum(ag[j]), uv = simd_sum(au[j]);
        if (!lane) {
            if (a.p[4]) gv *= static_cast<device float*>(a.p[4])[id];
            if (a.p[5]) uv *= static_cast<device float*>(a.p[5])[id];
            if (a.lb > 0.f) uv = a.lb * precise::tanh(uv / a.lb);
            sh[warp * 4 + j] = a.beta * precise::tanh(gv / a.beta) * (1.f / (1.f + exp(-gv))) * uv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!warp) {
        const float v = sh[lane], d = simd_max(abs(v)) / 127.f;
        float sum = v;
        for (uint k = 16; k; k >>= 1) sum += simd_shuffle_xor(sum, k);
        device uchar* dst = static_cast<device uchar*>(a.p[2]) + (ulong(row) * (a.ff / 32) + group.x) * 36;
        reinterpret_cast<device char*>(dst + 4)[lane] = char(d ? round(v / d) : 0);
        if (!lane) {
            reinterpret_cast<device half*>(dst)[0] = half(d);
            reinterpret_cast<device half*>(dst)[1] = half(sum);
        }
    }
}

struct dot_q4_K {
    enum { kSum=1 };
    static float run(device const block_q4_K* b,short il,thread const float* xv,float xs) {
        const uchar2 sc=get_scale_min_k4_just2((il/4)*2,(il&3)/2,b->scales);
        device const uint* q=reinterpret_cast<device const uint*>(b->qs+(il/4)*32+16*(il&1));   // 144-byte blocks
        const uint sh=(il&2)?4:0;
        float s=0;
        for(int i=0;i<4;++i) {
            const uchar4 c=as_type<uchar4>((q[i]>>sh)&0x0F0F0F0Fu);
            s+=float(c[0])*xv[4*i]+float(c[1])*xv[4*i+1]+float(c[2])*xv[4*i+2]+float(c[3])*xv[4*i+3];
        }
        return float(b->d)*float(sc[0])*s-float(b->dmin)*float(sc[1])*xs;
    }
};
struct dot_q6_K {   // dequantize_q6_K's 6-bit codes, four a word, minus 32
    enum { kSum=1 };
    static float run(device const block_q6_K* b,short il,thread const float* xv,float xs) {
        device const ushort* ql=reinterpret_cast<device const ushort*>(b->ql)+32*(il/8)+16*((il/2)&1)+8*(il&1);
        device const ushort* qh=reinterpret_cast<device const ushort*>(b->qh)+16*(il/8)+8*(il&1);
        const float sc=reinterpret_cast<device const int8_t*>(b->scales)[(il%2)+2*(il/2)];
        const short k=(il/2)&3;
        const uint mask1=k>1?(k>2?0xC0C0C0C0u:0x30303030u):(k>0?0x0C0C0C0Cu:0x03030303u),mask2=k>1?0xF0F0F0F0u:0x0F0F0F0Fu;
        const uint shr_h=k>2?2:0,shl_h=k>1?0:(k>0?2:4),shr_l=k>1?4:0;
        float s=0;
        for(int i=0;i<4;++i) {
            const uint low=(uint(ql[2*i])|(uint(ql[2*i+1])<<16))&mask2,high=(uint(qh[2*i])|(uint(qh[2*i+1])<<16))&mask1;
            const uchar4 c=as_type<uchar4>(((high<<shl_h)>>shr_h)|(low>>shr_l));
            s+=float(c[0])*xv[4*i]+float(c[1])*xv[4*i+1]+float(c[2])*xv[4*i+2]+float(c[3])*xv[4*i+3];
        }
        return float(b->d)*sc*(s-32*xs);
    }
};
// eight grid bytes (two words) times xv with the signs' bits flipping xv's
static inline float signed_grid8(uint2 g,uint signs,thread const float* xv) {
    float s=0;
    for(int j=0;j<4;++j)
        s+=float((g.x>>(8*j))&255)*((signs>>j)&1?-xv[j]:xv[j])+float((g.y>>(8*j))&255)*((signs>>(j+4))&1?-xv[4+j]:xv[4+j]);
    return s;
}
struct dot_iq2_s {
    enum { kSum=0 };
    static float run(device const block_iq2_s* b,short il,thread const float* xv,float) {
        const int ib32=il/2,h=il%2;
        device const uint8_t* qs=b->qs+4*ib32+2*h;
        device const uint8_t* signs=qs+QK_K/8;
        const uint8_t qh=b->qh[ib32]>>4*h;
        const float dl=float(b->d)*(0.5f+((b->scales[ib32]>>4*h)&0xf))*0.25f;
        const uint2 g1=as_type<uint2>(iq2s_grid[qs[0]|((qh<<8)&0x300)]),g2=as_type<uint2>(iq2s_grid[qs[1]|((qh<<6)&0x300)]);
        return dl*(signed_grid8(g1,signs[0],xv)+signed_grid8(g2,signs[1],xv+8));
    }
};
struct dot_iq2_xxs {
    enum { kSum=0 };
    static float run(device const block_iq2_xxs* b,short il,thread const float* xv,float) {
        const int ib32=il/2,h=il%2;
        device const uint16_t* q2=b->qs+4*ib32;
        const uint aux_g=uint(q2[0])|(uint(q2[1])<<16),aux_s=uint(q2[2])|(uint(q2[3])<<16);
        const float dl=float(b->d)*(0.5f+(aux_s>>28))*0.25f;
        const uint2 g1=as_type<uint2>(iq2xxs_grid[(aux_g>>(16*h))&255]),g2=as_type<uint2>(iq2xxs_grid[(aux_g>>(16*h+8))&255]);
        return dl*(signed_grid8(g1,ksigns_iq2xs[(aux_s>>(14*h))&127],xv)+signed_grid8(g2,ksigns_iq2xs[(aux_s>>(14*h+7))&127],xv+8));
    }
};
struct dot_iq1_s {   // dl (grid + 1) + ml: dl (the grid's sum) + (dl + ml) xs
    enum { kSum=1 };
    static float run(device const block_iq1_s* b,short il,thread const float* xv,float xs) {
        const int ib32=il/2,h=il%2;
        device const uint8_t* qs=b->qs+4*ib32+2*h;
        const uint16_t qh=b->qh[ib32];
        const float dl=float(b->d)*(2*((qh>>12)&7)+1);
        const float ml=dl*(qh&0x8000?-1-IQ1S_DELTA:-1+IQ1S_DELTA);
        const uint16_t hh=qh>>6*h;
        const uint2 g1=as_type<uint2>(iq1s_grid[qs[0]|((hh<<8)&0x700)]),g2=as_type<uint2>(iq1s_grid[qs[1]|((hh<<5)&0x700)]);
        const char4 c0=as_type<char4>(g1.x),c1=as_type<char4>(g1.y),c2=as_type<char4>(g2.x),c3=as_type<char4>(g2.y);
        float s=0;
        for(int j=0;j<4;++j) s+=float(c0[j])*xv[j]+float(c1[j])*xv[4+j]+float(c2[j])*xv[8+j]+float(c3[j])*xv[12+j];
        return dl*s+(dl+ml)*xs;
    }
};
// A threadgroup is a SIMD group of NR outputs, the rows' values read once for them: 4 where a launch has 8,192 outputs
// or more (qrun() in quantized.cpp), else 1 (poly_mul_<type>_1).  Its 32 lanes take 16 values at a time, 512 apart.
template<typename Block,int QK,void Deq(device const Block*,short,thread float4x4&),typename Dot,int NR>
kernel void poly_mul(constant QArgs& a [[buffer(0)]],uint3 group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_threadgroup]]) {
    uint row=group.y,gx=group.x,mj=0; ulong yrow=row;
    int no=a.no;
    device const uchar* w=static_cast<device uchar*>(a.p[0]);
    device float* out_y=static_cast<device float*>(a.p[2]);
    if(a.kind==9) {   // native_mmvq_many: matrix j's outputs, NR a group, after the groups of the ones before it
        constant uint* outputs=reinterpret_cast<constant uint*>(&a.stride);   // n_out[j], 32 bits each (quantized.cpp)
        while(mj+1<uint(a.count) && gx>=(outputs[mj]+NR-1)/NR) gx-=(outputs[mj++]+NR-1)/NR;
        w=static_cast<device const uchar*>(a.p[3*mj]);
        out_y=static_cast<device float*>(a.p[3*mj+2]);
        no=int(outputs[mj]);
        yrow=0;
    }
    else if(a.kind==1) {
        // Pruned and missed slots have no matrix. Keep the existing output row.
        const int id=static_cast<device int*>(a.p[3])[row];
        if(id<0) return;
        w=static_cast<device const uchar* device const*>(a.p[0])[id]+a.offset;
    }
    else if(a.kind==2 || a.kind==6) {
        if(a.kind==6 && a.p[4]) row+=static_cast<device int*>(a.p[4])[group.z];
        if(row>=uint(a.rows)) return;
        yrow=row;
        if(a.p[4]) { device const int* bounds=static_cast<device int*>(a.p[4]); if(row<uint(bounds[group.z]) || row>=uint(bounds[group.z+1])) return; }
        w+=ulong(group.z)*a.stride;
        if(a.p[3]) yrow=static_cast<device int*>(a.p[3])[row];
    }
    else if(a.kind==7) {
        device const int* bounds=static_cast<device int*>(a.p[4]);
        if(row<uint(bounds[0]) || row>=uint(bounds[a.count])) return;
        uint lo=0,hi=uint(a.count);
        while(lo+1<hi) {
            uint mid=(lo+hi)>>1;
            if(row<uint(bounds[mid])) hi=mid;
            else lo=mid;
        }
        w+=ulong(lo)*a.stride;
        if(a.p[3]) yrow=static_cast<device int*>(a.p[3])[row];
    }
    else if(a.kind==8) {
        w=static_cast<device const uchar*>(a.p[3*row]);
        out_y=static_cast<device float*>(a.p[3*row+2]);
        yrow=0;
    }
    ulong xrow=row;
    if(a.kind==4 || a.kind==5){
        if(group.z>=uint(*static_cast<device int*>(a.p[5])))return;
        device int* bounds=static_cast<device int*>(a.p[4]);
        if(row<uint(bounds[group.z]) || row>=uint(bounds[group.z+1]))return;
        w=static_cast<device const uchar* device const*>(a.p[0])[group.z]+a.offset;
        if(a.kind==4)xrow=static_cast<device int*>(a.p[3])[row];
        else yrow=static_cast<device int*>(a.p[3])[row];
    }
    device const uchar* x=a.kind==8 || a.kind==9
        ? static_cast<device const uchar*>(a.p[3*(a.kind==8?row:mj)+1])
        : static_cast<device uchar*>(a.p[1])+ulong(xrow/a.every)*a.xstride;
    // fewer in the last group; one a constant, so its loops are straight code (counted at run time, dense matrices
    // were 3-15% slower than before the 4)
    const int o0=int(gx)*NR,nr=NR==1?1:min(NR,no-o0);
    const ulong per=a.ni/QK;
    device const Block* weights=reinterpret_cast<device const Block*>(w)+ulong(o0)*per;
    float acc[NR]={};
    for(int start=lane*16;start<a.ni;start+=32*16) {
        float xv[16];
        if(a.kind==3) for(int j=0;j<16;++j) xv[j]=float(reinterpret_cast<device const half*>(x)[start+j]);
        else {   // a q8_1 block: its scale, then 32 codes (4-byte aligned: 36-byte blocks)
            device const uchar* block=x+(start/32)*36;
            const float d=float(*reinterpret_cast<device const half*>(block));
            device const char4* q=reinterpret_cast<device const char4*>(block+4+start%32);
            for(int j=0;j<4;++j) { const float4 v=d*float4(q[j]); xv[4*j]=v[0];xv[4*j+1]=v[1];xv[4*j+2]=v[2];xv[4*j+3]=v[3]; }
        }
        float xs=0;
        if(Dot::kSum) for(int j=0;j<16;++j) xs+=xv[j];
        for(int r=0;r<nr;++r) {
            device const Block* b=weights+r*per+start/QK;
            const short il=short((start%QK)/16);
            if(a.kind==3) { float4x4 deq; Deq(b,il,deq); for(int j=0;j<16;++j) acc[r]+=float(half(deq[j/4][j%4]))*xv[j]; }
            else acc[r]+=Dot::run(b,il,xv,xs);
        }
    }
    for(int r=0;r<nr;++r) {
        const float sum=simd_sum(acc[r]);
        if(!lane) out_y[yrow*a.ystride+o0+r]=sum;
    }
}
// native_mmvq() of 2 to 8 rows (kind 0: the rows' Q8_1 blocks xstride apart, outputs ystride apart): a SIMD group
// takes NR outputs for every row, so a weight block is read once for all of them where poly_mul reads it once a row.
// Each row's sum is the one poly_mul gives it alone: the same values in the same order, the same simd_sum.
template<typename Block,int QK,void Deq(device const Block*,short,thread float4x4&),typename Dot,int NR>
kernel void poly_mulr(constant QArgs& a [[buffer(0)]],uint3 group [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_threadgroup]]) {
    const int no=a.no,rows=a.rows;
    const int o0=int(group.x)*NR,nr=NR==1?1:min(NR,no-o0);
    const ulong per=a.ni/QK;
    device const Block* weights=reinterpret_cast<device const Block*>(static_cast<device uchar*>(a.p[0]))+ulong(o0)*per;
    device const uchar* x0=static_cast<device uchar*>(a.p[1]);
    device float* out_y=static_cast<device float*>(a.p[2]);
    float acc[8][NR]={};
    for(int start=lane*16;start<a.ni;start+=32*16) {
        const short il=short((start%QK)/16);
        for(int t=0;t<8;++t) {
            if(t>=rows) break;
            float xv[16];
            device const uchar* block=x0+ulong(t)*a.xstride+(start/32)*36;
            const float d=float(*reinterpret_cast<device const half*>(block));
            device const char4* q=reinterpret_cast<device const char4*>(block+4+start%32);
            for(int j=0;j<4;++j) { const float4 v=d*float4(q[j]); xv[4*j]=v[0];xv[4*j+1]=v[1];xv[4*j+2]=v[2];xv[4*j+3]=v[3]; }
            float xs=0;
            if(Dot::kSum) for(int j=0;j<16;++j) xs+=xv[j];
            for(int r=0;r<nr;++r) acc[t][r]+=Dot::run(weights+r*per+start/QK,il,xv,xs);
        }
    }
    for(int t=0;t<8;++t) {
        if(t>=rows) break;
        for(int r=0;r<nr;++r) {
            const float sum=simd_sum(acc[t][r]);
            if(!lane) out_y[ulong(t)*a.ystride+o0+r]=sum;
        }
    }
}
// A dot split in two for poly_mulr2: the block's piece decoded once (w, k), then applied to each row's values with the
// very expressions of the type's dot, so each row's sum keeps its bits.
template<typename Block,void Deq(device const Block*,short,thread float4x4&)>
struct SplitDeq {   // DeqDot's
    enum { kSum=0 };
    static void decode(device const Block* b,short il,thread float* w,thread float& k) {
        float4x4 d; Deq(b,il,d);
        for(int j=0;j<16;++j) w[j]=d[j/4][j%4];
        k=1;
    }
    static float apply(thread const float* w,float,thread const float* xv,float) {
        float s=0;
        for(int j=0;j<16;++j) s+=w[j]*xv[j];
        return s;
    }
};
struct split_q8_0 {   // dot_q8_0's
    enum { kSum=0 };
    static void decode(device const block_q8_0* b,short il,thread float* w,thread float& k) {
        device const ushort* q=reinterpret_cast<device const ushort*>(b->qs+16*il);
        for(int j=0;j<8;++j) {
            const ushort v=q[j];
            w[2*j]=float(as_type<char>(uchar(v&255)));
            w[2*j+1]=float(as_type<char>(uchar(v>>8)));
        }
        k=float(b->d);
    }
    static float apply(thread const float* w,float k,thread const float* xv,float) {
        float s=0;
        for(int j=0;j<8;++j) s+=w[2*j]*xv[2*j]+w[2*j+1]*xv[2*j+1];
        return k*s;
    }
};
struct split_q6_K {   // dot_q6_K's
    enum { kSum=1 };
    static void decode(device const block_q6_K* b,short il,thread float* w,thread float& k) {
        device const ushort* ql=reinterpret_cast<device const ushort*>(b->ql)+32*(il/8)+16*((il/2)&1)+8*(il&1);
        device const ushort* qh=reinterpret_cast<device const ushort*>(b->qh)+16*(il/8)+8*(il&1);
        const float sc=reinterpret_cast<device const int8_t*>(b->scales)[(il%2)+2*(il/2)];
        const short kk=(il/2)&3;
        const uint mask1=kk>1?(kk>2?0xC0C0C0C0u:0x30303030u):(kk>0?0x0C0C0C0Cu:0x03030303u),mask2=kk>1?0xF0F0F0F0u:0x0F0F0F0Fu;
        const uint shr_h=kk>2?2:0,shl_h=kk>1?0:(kk>0?2:4),shr_l=kk>1?4:0;
        for(int i=0;i<4;++i) {
            const uint low=(uint(ql[2*i])|(uint(ql[2*i+1])<<16))&mask2,high=(uint(qh[2*i])|(uint(qh[2*i+1])<<16))&mask1;
            const uchar4 c=as_type<uchar4>(((high<<shl_h)>>shr_h)|(low>>shr_l));
            for(int j=0;j<4;++j) w[4*i+j]=float(c[j]);
        }
        k=float(b->d)*sc;
    }
    static float apply(thread const float* w,float k,thread const float* xv,float xs) {
        float s=0;
        for(int i=0;i<4;++i) s+=w[4*i]*xv[4*i]+w[4*i+1]*xv[4*i+1]+w[4*i+2]*xv[4*i+2]+w[4*i+3]*xv[4*i+3];
        return k*(s-32*xs);
    }
};
// poly_mulr with each weight piece decoded once for all the rows (Split: the type's dot in two), where poly_mulr decodes
// it again for every row.  The same sums, bit for bit.  kind==9: native_mmvq_many_rows() (up to 8 matrices in one launch).
template<typename Block,int QK,typename Split,int NR,int MAXR>
kernel void poly_mulr2(constant QArgs& a [[buffer(0)]],uint3 group [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_threadgroup]]) {
    uint gx=group.x,mj=0;
    int no=a.no;
    const int rows=a.rows;
    device const uchar* w0=static_cast<device uchar*>(a.p[0]);
    device const uchar* x0=static_cast<device uchar*>(a.p[1]);
    device float* out_y=static_cast<device float*>(a.p[2]);
    ulong xstride=a.xstride,ystride=a.ystride;
    if(a.kind==9) {
        constant uint* outputs=reinterpret_cast<constant uint*>(&a.stride);
        while(mj+1<uint(a.count) && gx>=(outputs[mj]+NR-1)/NR) gx-=(outputs[mj++]+NR-1)/NR;
        w0=static_cast<device const uchar*>(a.p[3*mj]);
        x0=static_cast<device const uchar*>(a.p[3*mj+1]);
        out_y=static_cast<device float*>(a.p[3*mj+2]);
        no=int(outputs[mj]);
        xstride=ulong(a.ni/32)*36;
        ystride=ulong(no);
    }
    const int o0=int(gx)*NR,nr=NR==1?1:min(NR,no-o0);
    const ulong per=a.ni/QK;
    device const Block* weights=reinterpret_cast<device const Block*>(w0)+ulong(o0)*per;
    float acc[MAXR][NR]={};
    for(int start=lane*16;start<a.ni;start+=32*16) {
        const short il=short((start%QK)/16);
        float w[NR][16],k[NR];
        for(int r=0;r<nr;++r) Split::decode(weights+r*per+start/QK,il,w[r],k[r]);
        for(int t=0;t<MAXR;++t) {
            if(t>=rows) break;
            float xv[16];
            device const uchar* block=x0+ulong(t)*xstride+(start/32)*36;
            const float d=float(*reinterpret_cast<device const half*>(block));
            device const char4* q=reinterpret_cast<device const char4*>(block+4+start%32);
            for(int j=0;j<4;++j) { const float4 v=d*float4(q[j]); xv[4*j]=v[0];xv[4*j+1]=v[1];xv[4*j+2]=v[2];xv[4*j+3]=v[3]; }
            float xs=0;
            if(Split::kSum) for(int j=0;j<16;++j) xs+=xv[j];
            for(int r=0;r<nr;++r) acc[t][r]+=Split::apply(w[r],k[r],xv,xs);
        }
    }
    for(int t=0;t<MAXR;++t) {
        if(t>=rows) break;
        for(int r=0;r<nr;++r) {
            const float sum=simd_sum(acc[t][r]);
            if(!lane) out_y[ulong(t)*ystride+o0+r]=sum;
        }
    }
}
struct split_nvfp4 {   // dot_nvfp4's
    enum { kSum=0 };
    static void decode(device const block_nvfp4* b,short il,thread float* w,thread float& k) {
        device const uint* q=reinterpret_cast<device const uint*>(b->qs+8*il);
        const uint lo=q[0],hi=q[1];
        for(int j=0;j<4;++j) {
            w[4*j]=kvalues_nvfp4_f[(lo>>(8*j))&15];
            w[4*j+1]=kvalues_nvfp4_f[(hi>>(8*j))&15];
            w[4*j+2]=kvalues_nvfp4_f[(lo>>(8*j+4))&15];
            w[4*j+3]=kvalues_nvfp4_f[(hi>>(8*j+4))&15];
        }
        k=nvfp4_scale(b->d[il]);
    }
    static float apply(thread const float* w,float k,thread const float* xv,float) {
        float s=0;
        for(int j=0;j<4;++j) s+=w[4*j]*xv[j]+w[4*j+1]*xv[4+j]+w[4*j+2]*xv[8+j]+w[4*j+3]*xv[12+j];
        return k*s;
    }
};
#define MULR2_(name,QK,SPLIT,NR,MAXR,SUFFIX) template [[host_name("poly_mulr2_" #name SUFFIX)]] kernel decltype(poly_mulr2<block_##name,QK,SPLIT,NR,MAXR>) poly_mulr2<block_##name,QK,SPLIT,NR,MAXR>;
#define MULR2(name,QK,SPLIT) MULR2_(name,QK,SPLIT,4,8,"") MULR2_(name,QK,SPLIT,1,8,"_1")
MULR2(q8_0,32,split_q8_0)
MULR2_(q8_0,32,split_q8_0,1,4,"_1r4")
#if defined(STRATA_METAL_IQ3S_K1)
// One group reads one routed expert. Each of its eight SIMD groups
// produces eight rows using a shared lookup table.
struct lut_iq2_xxs {
    enum { kHasLut=1, kNeedsNeg=1 };
    struct Storage { short4 grid_lo[256]; short4 grid_hi[256]; uchar signs[128]; };
    static inline void load(threadgroup Storage& s, uint tid, uint nthreads) {
        for (uint i = tid; i < 256u; i += nthreads) {
            const uint2 g = as_type<uint2>(iq2xxs_grid[i]);
            s.grid_lo[i] = short4(as_type<uchar4>(g.x));
            s.grid_hi[i] = short4(as_type<uchar4>(g.y));
        }
        for (uint i = tid; i < 128u; i += nthreads) s.signs[i] = ksigns_iq2xs[i];
    }
};
struct lut_iq3_s {
    enum { kHasLut=1, kNeedsNeg=1 };
    struct Storage { short4 grid[512]; };
    static inline void load(threadgroup Storage& s, uint tid, uint nthreads) {
        for (uint i = tid; i < 512u; i += nthreads) s.grid[i] = short4(as_type<uchar4>(iq3s_grid[i]));
    }
};
// Each short lane adds four signed products, bounded by 4 * 128 * 43.
static inline int signed_grid16_s4_i16(short4 g0, short4 g1, short4 g2, short4 g3, uint s1, uint s2,
                                       thread const short4* qv, thread const short4* nqv) {
    const bool4 b0 = (ushort4(s1) & ushort4(1u, 2u, 4u, 8u)) != 0u;
    const bool4 b1 = (ushort4(s1) & ushort4(16u, 32u, 64u, 128u)) != 0u;
    const bool4 b2 = (ushort4(s2) & ushort4(1u, 2u, 4u, 8u)) != 0u;
    const bool4 b3 = (ushort4(s2) & ushort4(16u, 32u, 64u, 128u)) != 0u;
    const short4 p = select(qv[0], nqv[0], b0) * g0 + select(qv[1], nqv[1], b1) * g1
                   + select(qv[2], nqv[2], b2) * g2 + select(qv[3], nqv[3], b3) * g3;
    return (int(p.x) + int(p.y)) + (int(p.z) + int(p.w));
}
struct dot_iq2_xxs_tg {
    enum { kSum=0 };
    static inline float run(device const block_iq2_xxs* b, short il, float dx, thread const short4* qv,
                            thread const short4* nqv, short, threadgroup const lut_iq2_xxs::Storage& lut) {
        const int ib32=il>>1, h=il&1;
        device const uint16_t* q2=b->qs+4*ib32;
        const uint aux_g=uint(q2[0])|(uint(q2[1])<<16u);
        const uint aux_s=uint(q2[2])|(uint(q2[3])<<16u);
        const float dl=float(b->d)*(0.5f+float(aux_s>>28u))*0.25f;
        const uint idx0=(aux_g>>(16*h))&255u, idx1=(aux_g>>(16*h+8))&255u;
        const uint s1=lut.signs[(aux_s>>(14*h))&127u], s2=lut.signs[(aux_s>>(14*h+7))&127u];
        return (dl*dx)*float(signed_grid16_s4_i16(lut.grid_lo[idx0],lut.grid_hi[idx0],lut.grid_lo[idx1],lut.grid_hi[idx1],
                                                  s1,s2,qv,nqv));
    }
};
struct dot_iq3_s_tg {
    enum { kSum=0 };
    static inline float run(device const block_iq3_s* b, short il, float dx, thread const short4* qv,
                            thread const short4* nqv, short, threadgroup const lut_iq3_s::Storage& lut) {
        const int ib32=il>>1, h=il&1;
        device const uint8_t* qs=b->qs+8*ib32+4*h;
        device const uint8_t* signs=b->signs+4*ib32+2*h;
        const uint qh=uint(b->qh[ib32])>>(4*h);
        const float dl=float(b->d)*float(1u+2u*((uint(b->scales[ib32>>1])>>(4*(ib32&1)))&0xfu));
        const uint i0=uint(qs[0])|((qh<<8u)&256u);
        const uint i1=uint(qs[1])|((qh<<7u)&256u);
        const uint i2=uint(qs[2])|((qh<<6u)&256u);
        const uint i3=uint(qs[3])|((qh<<5u)&256u);
        return (dl*dx)*float(signed_grid16_s4_i16(lut.grid[i0],lut.grid[i1],lut.grid[i2],lut.grid[i3],
                                                  signs[0],signs[1],qv,nqv));
    }
};
#endif

#if defined(STRATA_METAL_Q568_K1)
// PolyStrata #652. Four SIMD groups, four output rows per group.
struct lut_none {
    enum { kHasLut=0, kNeedsNeg=0 };
    struct Storage { uint dummy; };
    static inline void load(threadgroup Storage&, uint, uint) {}
};
struct dot_q5_K_tg {
    enum { kSum=1 };
    static inline float run(device const block_q5_K* b, short il, float dx, thread const short4* qv,
                            thread const short4*, short xsum, threadgroup const lut_none::Storage&) {
        const short is=(il>>2)*2, il3=il&3;
        const uint bit=uint(il>>1);
        const uchar2 sc=get_scale_min_k4_just2(is,il3>>1,b->scales);
        const uint4 qv4=uint4(*reinterpret_cast<device const packed_uint4*>(b->qs+32*(il>>2)+16*(il&1)));
        const uint4 qhv4=uint4(*reinterpret_cast<device const packed_uint4*>(b->qh+16*(il&1)));
        const uint sh=(il3>=2)?4u:0u;
        const uint w0=((qv4.x>>sh)&0x0F0F0F0Fu)|(((qhv4.x>>bit)&0x01010101u)<<4u);
        const uint w1=((qv4.y>>sh)&0x0F0F0F0Fu)|(((qhv4.y>>bit)&0x01010101u)<<4u);
        const uint w2=((qv4.z>>sh)&0x0F0F0F0Fu)|(((qhv4.z>>bit)&0x01010101u)<<4u);
        const uint w3=((qv4.w>>sh)&0x0F0F0F0Fu)|(((qhv4.w>>bit)&0x01010101u)<<4u);
        const short4 p=short4(as_type<uchar4>(w0))*qv[0]+short4(as_type<uchar4>(w1))*qv[1]
                      +short4(as_type<uchar4>(w2))*qv[2]+short4(as_type<uchar4>(w3))*qv[3];
        const int s=(int(p.x)+int(p.y))+(int(p.z)+int(p.w));
        return dx*fma(float(b->d)*float(sc[0]),float(s),-float(b->dmin)*float(sc[1])*float(xsum));
    }
};
struct dot_q6_K_tg {
    enum { kSum=0 };
    static inline float run(device const block_q6_K* b, short il, float dx, thread const short4* qv,
                            thread const short4*, short, threadgroup const lut_none::Storage&) {
        device const ushort* ql=reinterpret_cast<device const ushort*>(b->ql)+32*(il>>3)+16*((il>>1)&1)+8*(il&1);
        device const ushort* qh=reinterpret_cast<device const ushort*>(b->qh)+16*(il>>3)+8*(il&1);
        const float sc=float(reinterpret_cast<device const int8_t*>(b->scales)[il]);
        const short kk=(il>>1)&3;
        const uint mask1=kk>1?(kk>2?0xC0C0C0C0u:0x30303030u):(kk>0?0x0C0C0C0Cu:0x03030303u);
        const uint mask2=kk>1?0xF0F0F0F0u:0x0F0F0F0Fu;
        const uint shr_h=kk>2?2u:0u, shl_h=kk>1?0u:(kk>0?2u:4u), shr_l=kk>1?4u:0u;
        short4 p=short4(0);
#pragma clang loop unroll(full)
        for(int i=0;i<4;++i) {
            const uint low=(uint(ql[2*i])|(uint(ql[2*i+1])<<16u))&mask2;
            const uint high=(uint(qh[2*i])|(uint(qh[2*i+1])<<16u))&mask1;
            const char4 c=as_type<char4>(((high<<shl_h)>>shr_h)|(low>>shr_l))-char4(32);
            p+=short4(c)*qv[i];
        }
        const int s=(int(p.x)+int(p.y))+(int(p.z)+int(p.w));
        return (float(b->d)*sc*dx)*float(s);
    }
};
struct dot_q8_0_tg {
    enum { kSum=0 };
    static inline float run(device const block_q8_0* b, short il, float dx, thread const short4* qv,
                            thread const short4*, short, threadgroup const lut_none::Storage&) {
        device const packed_ushort4* wp=reinterpret_cast<device const packed_ushort4*>(b->qs+16*il);
        const ushort4 u0=ushort4(wp[0]), u1=ushort4(wp[1]);
        const int4 p=int4(short4(as_type<char4>(u0.xy))*qv[0])
                    +int4(short4(as_type<char4>(u0.zw))*qv[1])
                    +int4(short4(as_type<char4>(u1.xy))*qv[2])
                    +int4(short4(as_type<char4>(u1.zw))*qv[3]);
        const int s=(p.x+p.y)+(p.z+p.w);
        return (float(b->d)*dx)*float(s);
    }
};
#endif

#if defined(STRATA_METAL_IQ3S_K1) || defined(STRATA_METAL_Q568_K1)
template<typename Block,int QK,typename Lut,typename DotTg,int NSG,int NR>
kernel void poly_mul_k1(constant QArgs& a [[buffer(0)]],uint3 group [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    const uint warp=tid>>5u, lane=tid&31u;
    const uint row=group.y;
    const int eid=static_cast<device int*>(a.p[3])[row];
    if(eid<0) return;
    device float* out_y=static_cast<device float*>(a.p[2]);
    const int o0=(int(group.x)*NSG+int(warp))*NR;
    threadgroup typename Lut::Storage lut;
    if(Lut::kHasLut) {
        Lut::load(lut,tid,uint(NSG*32));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(o0>=a.no) return;
    device const uchar* w=static_cast<device const uchar* device const*>(a.p[0])[eid]+a.offset;
    device const uchar* x=static_cast<device uchar*>(a.p[1])+ulong(row/a.every)*a.xstride;
    const ulong per=ulong(a.ni/QK);
    device const Block* w_base=reinterpret_cast<device const Block*>(w);
    device const Block* w_row[NR];
    for(int r=0;r<NR;++r) w_row[r]=w_base+ulong(min(o0+r,a.no-1))*per;
    float acc[NR];
    for(int r=0;r<NR;++r) acc[r]=0.0f;
    for(int start=int(lane)*16;start<a.ni;start+=32*16) {
        device const uchar* block=x+ulong(start>>5)*36ul;
        const float dx=float(*reinterpret_cast<device const half*>(block));
        device const char4* q=reinterpret_cast<device const char4*>(block+4+(start&16));
        short4 qv[4], nqv[4];
        qv[0]=short4(q[0]); qv[1]=short4(q[1]); qv[2]=short4(q[2]); qv[3]=short4(q[3]);
        if(Lut::kNeedsNeg) { nqv[0]=-qv[0]; nqv[1]=-qv[1]; nqv[2]=-qv[2]; nqv[3]=-qv[3]; }
        short xsum=0;
        if(DotTg::kSum) {
            const short4 s=(qv[0]+qv[1])+(qv[2]+qv[3]);
            xsum=(s.x+s.y)+(s.z+s.w);
        }
        const short il=short((start%QK)>>4);
        const int sb=start/QK;
        for(int r=0;r<NR;++r) acc[r]+=DotTg::run(w_row[r]+sb,il,dx,qv,nqv,xsum,lut);
    }
    for(int r=0;r<NR;++r) {
        const float sum=simd_sum(acc[r]);
        if(lane==0u && o0+r<a.no) out_y[ulong(row)*a.ystride+o0+r]=sum;
    }
}
#define MULK1(name,QK,LUT,NSG,NR) template [[host_name("poly_mul_" #name "_k1")]] kernel decltype(poly_mul_k1<block_##name,QK,LUT,dot_##name##_tg,NSG,NR>) poly_mul_k1<block_##name,QK,LUT,dot_##name##_tg,NSG,NR>;
#if defined(STRATA_METAL_Q568_K1)
MULK1(q5_K,256,lut_none,4,4)
MULK1(q6_K,256,lut_none,4,4)
MULK1(q8_0,32,lut_none,4,4)
#endif
#if defined(STRATA_METAL_IQ3S_K1)
MULK1(iq2_xxs,256,lut_iq2_xxs,8,8)
MULK1(iq3_s,256,lut_iq3_s,8,8)
#endif
#undef MULK1
#endif

// Dedicated low-register MoE indirect NVFP4 matvec (kind 1, NR = 4): identical AST to poly_mul<..., dot_nvfp4, 4>
// without dead kind/deq branches (eliminates float4x4 deq register pressure, 0 ULP).
kernel void poly_mul_nvfp4_k1(constant QArgs& a [[buffer(0)]],uint3 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_threadgroup]]) {
    constexpr int NR=4;
    uint row=group.y,gx=group.x; ulong yrow=row;
    int no=a.no;
    const int id=static_cast<device int*>(a.p[3])[row];
    if(id<0) return;
    device const uchar* w=static_cast<device const uchar* device const*>(a.p[0])[id]+a.offset;
    device float* out_y=static_cast<device float*>(a.p[2]);
    ulong xrow=row;
    device const uchar* x=static_cast<device uchar*>(a.p[1])+ulong(xrow/a.every)*a.xstride;
    const int o0=int(gx)*NR,nr=min(NR,no-o0);
    const ulong per=a.ni/64;
    device const block_nvfp4* weights=reinterpret_cast<device const block_nvfp4*>(w)+ulong(o0)*per;
    float acc[NR]={};
    for(int start=lane*16;start<a.ni;start+=32*16) {
        float xv[16];
        device const uchar* block=x+(start/32)*36;
        const float d=float(*reinterpret_cast<device const half*>(block));
        device const char4* q=reinterpret_cast<device const char4*>(block+4+start%32);
        for(int j=0;j<4;++j) { const float4 v=d*float4(q[j]); xv[4*j]=v[0];xv[4*j+1]=v[1];xv[4*j+2]=v[2];xv[4*j+3]=v[3]; }
        for(int r=0;r<nr;++r) {
            device const block_nvfp4* b=weights+r*per+start/64;
            const short il=short((start%64)/16);
            acc[r]+=dot_nvfp4::run(b,il,xv,0);
        }
    }
    for(int r=0;r<nr;++r) {
        const float sum=simd_sum(acc[r]);
        if(!lane) out_y[yrow*a.ystride+o0+r]=sum;
    }
}
MULR2(q6_K,256,split_q6_K)
MULR2_(q6_K,256,split_q6_K,1,4,"_1r4")
MULR2(nvfp4,64,split_nvfp4)
#define MUL_(name,QK,DOT,NR,SUFFIX) template [[host_name("poly_mul_" #name SUFFIX)]] kernel decltype(poly_mul<block_##name,QK,dequantize_##name<float4x4>,DOT,NR>) poly_mul<block_##name,QK,dequantize_##name<float4x4>,DOT,NR>; \
    template [[host_name("poly_mulr_" #name SUFFIX)]] kernel decltype(poly_mulr<block_##name,QK,dequantize_##name<float4x4>,DOT,NR>) poly_mulr<block_##name,QK,dequantize_##name<float4x4>,DOT,NR>;
#define MUL(name,QK) MUL_(name,QK,dot_##name,4,"") MUL_(name,QK,dot_##name,1,"_1")
#define DEQDOT(name,QK) typedef DeqDot<block_##name,dequantize_##name<float4x4>> dot_##name;
#define MV_TYPES(M) M(q4_0,32) M(q4_1,32) M(q5_0,32) M(q5_1,32) M(q8_0,32) M(q2_0,64) M(mxfp4,32) M(nvfp4,64) \
    M(q2_K,256) M(q3_K,256) M(q4_K,256) M(q5_K,256) M(q6_K,256) M(iq2_xxs,256) M(iq2_xs,256) M(iq3_xxs,256) M(iq1_s,256) \
    M(iq4_nl,32) M(iq3_s,256) M(iq2_s,256) M(iq4_xs,256) M(iq1_m,256)
#define MV_TYPES_DEQ(M) M(q4_0,32) M(q4_1,32) M(q5_0,32) M(q5_1,32) M(mxfp4,32) M(q2_K,256) M(q3_K,256) M(q5_K,256) \
    M(iq2_xs,256) M(iq3_xxs,256) M(iq4_nl,32) M(iq3_s,256) M(iq4_xs,256) M(iq1_m,256)
MV_TYPES_DEQ(DEQDOT)
MV_TYPES(MUL)

#if defined(STRATA_METAL_ROUTED_K1)
// PolyStrata #498's routed-only launch. Preserve Atomic's floating-point
// scale placement and dot order: reducing signed codes first can change
// the greedy continuation even when the per-matrix error is small.
template<typename Block,typename Dot,int NSG,int NR>
kernel void poly_mul_routed(constant QArgs& a [[buffer(0)]],uint2 group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    const uint row=group.y,lane=tid%32;
    const int eid=static_cast<device int*>(a.p[3])[row];
    const int o0=(int(group.x)*NSG+int(tid/32))*NR;
    if(eid<0 || o0>=a.no) return;
    const ulong per=ulong(a.ni/256);
    device const uchar* w=static_cast<device const uchar* device const*>(a.p[0])[eid]+a.offset;
    device const Block* weights=reinterpret_cast<device const Block*>(w)+ulong(o0)*per;
    device const uchar* x=static_cast<device uchar*>(a.p[1])+ulong(row/a.every)*a.xstride;
    device float* out=static_cast<device float*>(a.p[2])+ulong(row)*a.ystride+o0;
    float acc[NR]={};
    const int nr=min(NR,a.no-o0);
    for(int start=int(lane)*16;start<a.ni;start+=32*16) {
        device const uchar* block=x+(start/32)*36;
        const float d=float(*reinterpret_cast<device const half*>(block));
        device const char4* q=reinterpret_cast<device const char4*>(block+4+start%32);
        float xv[16];
        for(int j=0;j<4;++j) {
            const float4 v=d*float4(q[j]);
            xv[4*j]=v[0]; xv[4*j+1]=v[1]; xv[4*j+2]=v[2]; xv[4*j+3]=v[3];
        }
        float xs=0;
        if(Dot::kSum) for(int j=0;j<16;++j) xs+=xv[j];
        for(int r=0;r<nr;++r)
            acc[r]+=Dot::run(weights+r*per+start/256,short((start%256)/16),xv,xs);
    }
    for(int r=0;r<nr;++r) {
        const float sum=simd_sum(acc[r]);
        if(!lane) out[r]=sum;
    }
}
#define ROUTED_K1(name,NSG,NR) template [[host_name("poly_mul_" #name "_k1")]] kernel decltype(poly_mul_routed<block_##name,dot_##name,NSG,NR>) poly_mul_routed<block_##name,dot_##name,NSG,NR>;
ROUTED_K1(q4_K,4,4)
ROUTED_K1(iq2_xs,8,8)
ROUTED_K1(iq2_s,8,8)
ROUTED_K1(iq3_xxs,8,8)
#undef ROUTED_K1
#endif

// --draft-vocab-file's MTP head, zero-copy: output o is weight row ids[o] (a.p[3]), x row group.y.  poly_mul's dot
// with NR 1, kept apart so the default kernels stay as they are.
template<typename Block,int QK,typename Dot>
kernel void poly_mul_idx(constant QArgs& a [[buffer(0)]],uint3 group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]]) {
    const int o=int(group.x);
    if(o>=a.no || int(group.y)>=a.rows) return;
    const ulong per=a.ni/QK;
    device const Block* weights=reinterpret_cast<device const Block*>(a.p[0])+
                                ulong(reinterpret_cast<device const int*>(a.p[3])[o])*per;
    device const uchar* x=static_cast<device uchar*>(a.p[1])+ulong(group.y)*a.xstride;
    float acc=0;
    for(int start=lane*16;start<a.ni;start+=32*16) {
        float xv[16];
        device const uchar* block=x+(start/32)*36;
        const float d=float(*reinterpret_cast<device const half*>(block));
        device const char4* q=reinterpret_cast<device const char4*>(block+4+start%32);
        for(int j=0;j<4;++j) { const float4 v=d*float4(q[j]); xv[4*j]=v[0];xv[4*j+1]=v[1];xv[4*j+2]=v[2];xv[4*j+3]=v[3]; }
        float xs=0;
        if(Dot::kSum) for(int j=0;j<16;++j) xs+=xv[j];
        acc+=Dot::run(weights+start/QK,short((start%QK)/16),xv,xs);
    }
    const float sum=simd_sum(acc);
    if(!lane) static_cast<device float*>(a.p[2])[ulong(group.y)*a.ystride+o]=sum;
}
#define MULIDX(name,QK) template [[host_name("poly_mul_idx_" #name)]] kernel decltype(poly_mul_idx<block_##name,QK,dot_##name>) poly_mul_idx<block_##name,QK,dot_##name>;
MV_TYPES(MULIDX)
#undef MULIDX
#define DEQSPLIT(name,QK) typedef SplitDeq<block_##name,dequantize_##name<float4x4>> split_##name; MULR2(name,QK,split_##name)
MV_TYPES_DEQ(DEQSPLIT)
#if defined(STRATA_METAL_DEDUP_256)
// GPU expert deduplication table (3080 B <= kMmvqIdsGroupBytes = 4096 B) for multi-token verify & batch-MTP (count <= 256).
struct MmvqIdsGroup {
    int n_groups;
    int expert_id[256];
    int start[257];
    int member[256];
};
kernel void poly_mmvq_ids_group(constant QArgs& a [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int s_ids[256];
    threadgroup int s_gid[256];
    threadgroup int s_cnt[256];
    threadgroup int s_pos[256];
    threadgroup int s_sg[8];
    const int count = a.rows;
    const uint sg = tid >> 5u, lane = tid & 31u;
    device const int* ids = static_cast<device const int*>(a.p[0]);
    device MmvqIdsGroup* g = static_cast<device MmvqIdsGroup*>(a.p[1]);

    const int my_id = (int(tid) < count) ? ids[tid] : -1;
    s_ids[tid] = my_id;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool valid = int(tid) < count && my_id >= 0;
    int first_idx = int(tid), rank = 0, gsize = 0;
    if (valid) {
        for (int j = 0; j < count; ++j) {
            if (s_ids[j] == my_id) {
                if (j < int(tid)) {
                    if (first_idx == int(tid)) first_idx = j;
                    ++rank;
                } else {
                    ++gsize;
                }
            }
        }
    }
    const int is_rep = (valid && first_idx == int(tid)) ? 1 : 0;
    const int rep_pre = simd_prefix_exclusive_sum(is_rep);
    const int rep_tot = simd_sum(is_rep);
    if (lane == 0u) s_sg[sg] = rep_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int ng = 0, sg_rep_base = 0;
    for (uint s = 0u; s < 8u; ++s) {
        if (s < sg) sg_rep_base += s_sg[s];
        ng += s_sg[s];
    }
    if (is_rep) {
        const int my_g = sg_rep_base + rep_pre;
        s_gid[tid] = my_g;
        s_cnt[my_g] = gsize;
        g->expert_id[my_g] = my_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int c0 = (int(tid) < ng) ? s_cnt[tid] : 0;
    const int p0 = simd_prefix_exclusive_sum(c0);
    const int tot0 = simd_sum(c0);
    if (lane == 0u) s_sg[sg] = tot0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int sg_pos_base = 0;
    for (uint s = 0u; s < sg; ++s) sg_pos_base += s_sg[s];
    if (int(tid) < ng) {
        const int base_off = sg_pos_base + p0;
        s_pos[tid] = base_off;
        g->start[tid] = base_off;
    }
    if (tid == 0u) {
        g->n_groups = ng;
        int tot = 0;
        for (uint s = 0u; s < 8u; ++s) tot += s_sg[s];
        g->start[ng] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid) {
        const int my_g = s_gid[first_idx];
        g->member[s_pos[my_g] + rank] = int(tid);
    }
}

// #652: reuse one decoded weight tile across up to eight routes to
// this expert. Keep the same floating-point split dots as poly_mulr2.
template<typename Block,int QK,typename Split>
kernel void poly_mul_k1g(constant QArgs& a [[buffer(0)]],uint2 group [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    device const MmvqIdsGroup* grp=static_cast<device const MmvqIdsGroup*>(a.p[4]);
    const int g=int(group.y),lane=int(tid&31u),o0=int(group.x)*16+int(tid>>5u)*4;
    if(g>=grp->n_groups || o0>=a.no) return;
    device const uchar* w=static_cast<device const uchar* device const*>(a.p[0])[grp->expert_id[g]]+a.offset;
    device const uchar* x=static_cast<device const uchar*>(a.p[1]);
    device float* out=static_cast<device float*>(a.p[2]);
    const int end=grp->start[g+1];
    for(int base=grp->start[g];base<end;base+=8) {
        const int rows=min(8,end-base);
        int slot[8];
        for(int i=0;i<rows;++i) slot[i]=grp->member[base+i];
        for(int o=o0;o<min(o0+4,a.no);++o) {
            device const Block* weights=reinterpret_cast<device const Block*>(w)+ulong(o)*(a.ni/QK);
            float acc[8]={};
            for(int start=lane*16;start<a.ni;start+=32*16) {
                float decoded[16],k;
                Split::decode(weights+start/QK,short((start%QK)/16),decoded,k);
                for(int i=0;i<rows;++i) {
                    device const uchar* block=x+ulong(slot[i]/a.every)*a.xstride+(start/32)*36;
                    const float d=float(*reinterpret_cast<device const half*>(block));
                    device const char4* q=reinterpret_cast<device const char4*>(block+4+start%32);
                    float xv[16];
                    for(int j=0;j<4;++j) {
                        const float4 v=d*float4(q[j]);
                        xv[4*j]=v[0]; xv[4*j+1]=v[1]; xv[4*j+2]=v[2]; xv[4*j+3]=v[3];
                    }
                    float xs=0;
                    if(Split::kSum) for(int j=0;j<16;++j) xs+=xv[j];
                    acc[i]+=Split::apply(decoded,k,xv,xs);
                }
            }
            for(int i=0;i<rows;++i) {
                const float sum=simd_sum(acc[i]);
                if(!lane) out[ulong(slot[i])*a.ystride+o]=sum;
            }
        }
    }
}
#define MULK1G(name,QK) template [[host_name("poly_mul_" #name "_k1g")]] kernel decltype(poly_mul_k1g<block_##name,QK,split_##name>) poly_mul_k1g<block_##name,QK,split_##name>;
MULK1G(q5_K,256) MULK1G(q6_K,256) MULK1G(q8_0,32)
MULK1G(iq2_xs,256) MULK1G(iq3_xxs,256) MULK1G(iq3_s,256)
#undef MULK1G
#endif

// Fast uint4-load split for Q5_K: decodes 16 weights once for all rows (bit-identical to dequantize_q5_K) with 2 uint4
// loads instead of 32 byte loads, keeping NR=1 MAXR=4 at ~36 regs with zero spills.
struct split_q5_K_fast {
    enum { kSum=0 };
    static void decode(device const block_q5_K* b,short il,thread float* w,thread float& k) {
        const short is=(il/4)*2, il3=il&3;
        const uchar ul=uchar(1<<(il/2));
        const ushort mask=il3<2?0x0F:0xF0;
        const float qh_val=il3<2?16.f:256.f;
        const uchar2 sc=get_scale_min_k4_just2(is,il3/2,b->scales);
        const float d=il3<2?float(b->d):float(b->d)/16.f;
        const float dl=d*sc[0], ml=float(b->dmin)*sc[1];
        const uint4 qv=uint4(*reinterpret_cast<device const packed_uint4*>(b->qs+32*(il/4)+16*(il&1)));
        const uint4 qhv=uint4(*reinterpret_cast<device const packed_uint4*>(b->qh+16*(il&1)));
        const uint qs[4]={qv.x,qv.y,qv.z,qv.w};
        const uint hs[4]={qhv.x,qhv.y,qhv.z,qhv.w};
        for(int j=0;j<4;++j) {
            const uchar4 qb=as_type<uchar4>(qs[j]);
            const uchar4 hb=as_type<uchar4>(hs[j]);
            for(int c=0;c<4;++c) w[4*j+c]=dl*((qb[c]&mask)+(hb[c]&ul?qh_val:0.f))-ml;
        }
        k=1;
    }
    static float apply(thread const float* w,float,thread const float* xv,float) {
        float s=0;
        for(int j=0;j<16;++j) s+=w[j]*xv[j];
        return s;
    }
};
MULR2_(q5_K,256,split_q5_K_fast,1,4,"_1r4")
#ifdef MV_DEQ   // poly_mv_bench's: poly_mul_<type>_deq4 and _deq1, every type from its block decoder
template<typename Block,void Deq(device const Block*,short,thread float4x4&)> struct BenchDot {
    enum { kSum=0 };
    static float run(device const Block* b,short il,thread const float* xv,float xs) { return DeqDot<Block,Deq>::run(b,il,xv,xs); }
};
#define MULD(name,QK) typedef BenchDot<block_##name,dequantize_##name<float4x4>> benchdot_##name; \
    MUL_(name,QK,benchdot_##name,4,"_deq4") MUL_(name,QK,benchdot_##name,1,"_deq1")
MV_TYPES(MULD)
#endif

template<typename Block,int QK,void Deq(device const Block*,short,thread float4x4&)>
kernel void q36_embed(constant QArgs& a [[buffer(0)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {
    uint col=(group.x*32+lane)*16;if(col>=uint(a.ni))return;
    int id=static_cast<device int*>(a.p[3])[group.y];
    device const Block* w=reinterpret_cast<device const Block*>(static_cast<device uchar*>(a.p[0])+ulong(id)*a.stride);
    float4x4 d;Deq(w+col/QK,short(col%QK/16),d);
    for(int j=0;j<16;++j)static_cast<device float*>(a.p[2])[ulong(group.y)*a.ni+col+j]=d[j/4][j%4];
}
#define EMB(name,QK) template [[host_name("q36_embed_" #name)]] kernel decltype(q36_embed<block_##name,QK,dequantize_##name<float4x4>>) q36_embed<block_##name,QK,dequantize_##name<float4x4>>;
EMB(q4_0,32) EMB(q4_1,32) EMB(q5_0,32) EMB(q5_1,32) EMB(q8_0,32) EMB(q2_0,64) EMB(iq4_nl,32) EMB(iq4_xs,256)
EMB(iq2_xxs,256) EMB(iq2_xs,256) EMB(iq3_xxs,256) EMB(iq1_s,256) EMB(iq3_s,256) EMB(iq2_s,256) EMB(iq1_m,256) EMB(mxfp4,32) EMB(nvfp4,64)
EMB(q2_K,256) EMB(q3_K,256) EMB(q4_K,256) EMB(q5_K,256) EMB(q6_K,256)
template [[host_name("q36_embed_f32")]] kernel decltype(q36_embed<float4x4,16,dequantize_f32<float4x4>>) q36_embed<float4x4,16,dequantize_f32<float4x4>>;
template [[host_name("q36_embed_f16")]] kernel decltype(q36_embed<half4x4,16,dequantize_f16<float4x4>>) q36_embed<half4x4,16,dequantize_f16<float4x4>>;
// bfloat vectors require Metal 3.1; decode BF16 without that device feature.
kernel void q36_embed_bf16(constant QArgs& a [[buffer(0)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {
    uint col=group.x*32+lane;if(col>=uint(a.ni))return;int id=static_cast<device int*>(a.p[3])[group.y];
    device const ushort* w=reinterpret_cast<device const ushort*>(static_cast<device uchar*>(a.p[0])+ulong(id)*a.stride);
    static_cast<device float*>(a.p[2])[ulong(group.y)*a.ni+col]=as_type<float>(uint(w[col])<<16);
}

// Qwen4 IQ2_XS uses IQ2_XS/IQ2_S or IQ2_S/IQ3_XXS per layer. Read Poly's
// live slots directly. A SIMD group shares one input across gate and up.
struct QwenIQ {
    device const ulong* slots;
    device const int* ids;
    device const float* x;
    device float* y;
    uint offset;
    float limit;
};
// Like Strata's MoE gate/up pass, share the input and prepare the down
// product in place. Keep poly_mul's Q8_1 inputs, dot order and rounding.
// Each group produces one 32-value block from the current expert slots.
template <class Block, class Dot>
kernel void q4_iq_gu(constant QwenIQ& a [[buffer(0)]], uint b [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = b / 16, col = b % 16 * 32 + sg * 4;
    device const Block* w = (device const Block*)a.slots[a.ids[row]] + col * 8;
    device const uchar* x = (device const uchar*)a.x + (row / 8) * 64 * 36;
    float g[4] = {}, u[4] = {};
    for (uint j = lane; j < 128; j += 32) {
        device const uchar* q = x + (j / 2) * 36;
        float scale = float(*(device const half*)q);
        device const char4* codes = (device const char4*)(q + 4 + (j % 2) * 16);
        float v[16];
        for (uint k = 0; k < 4; ++k) {
            float4 f = scale * float4(codes[k]);
            for (uint l = 0; l < 4; ++l) v[k * 4 + l] = f[l];
        }
        for (uint r = 0; r < 4; ++r) {
            device const Block* gate = w + r * 8 + j / 16;
            g[r] += Dot::run(gate, j % 16, v, 0);
            u[r] += Dot::run(gate + 512 * 8, j % 16, v, 0);
        }
    }
    threadgroup float y[32];
    for (uint r = 0; r < 4; ++r) {
        float gate = min(simd_sum(g[r]), a.limit);
        float up = clamp(simd_sum(u[r]), -a.limit, a.limit);
        if (!lane) y[sg * 4 + r] = gate / (1.f + exp(-gate)) * up;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
    float v = y[lane], scale = simd_max(abs(v)) / 127.f, sum = v;
    for (uint k = 16; k; k >>= 1) sum += simd_shuffle_xor(sum, k);
    device char* dst = (device char*)a.y + b * 36;
    dst[4 + lane] = char(scale ? round(v / scale) : 0);
    if (!lane) *(device half2*)dst = half2(scale, sum);
}
template [[host_name("q4_gu_iq3")]] kernel decltype(q4_iq_gu<block_iq3_s, dot_iq3_s>) q4_iq_gu<block_iq3_s, dot_iq3_s>;
template [[host_name("q4_gu_iq4")]] kernel decltype(q4_iq_gu<block_iq4_xs, dot_iq4_xs>) q4_iq_gu<block_iq4_xs, dot_iq4_xs>;

// Apply the grid signs in four-byte groups and scale once per 16 values.
inline float iq_grid(uint2 grid, uint signs, thread const float* x) {
    const uint4 mask = uint4(1, 2, 4, 8);
    float4 lo = float4(as_type<uchar4>(grid.x)), hi = float4(as_type<uchar4>(grid.y));
    lo = select(lo, -lo, (mask & signs) != 0);
    hi = select(hi, -hi, (mask & (signs >> 4)) != 0);
    return dot(lo, float4(x[0], x[1], x[2], x[3])) + dot(hi, float4(x[4], x[5], x[6], x[7]));
}
inline float iq_piece(device const block_iq2_xs* b, short k, thread const float* x) {
    uint u = b->qs[2 * k], v = b->qs[2 * k + 1];
    float scale = float(b->d) * (0.5f + ((b->scales[k / 2] >> (4 * (k % 2))) & 15)) * .25f;
    return scale * (iq_grid(as_type<uint2>(iq2xs_grid[u & 511]), ksigns_iq2xs[u >> 9], x) +
                    iq_grid(as_type<uint2>(iq2xs_grid[v & 511]), ksigns_iq2xs[v >> 9], x + 8));
}
inline float iq_piece(device const block_iq3_xxs* b, short k, thread const float* x) {
    device const ushort* aux = (device const ushort*)(b->qs + 64) + 2 * (k / 2);
    uint bits = uint(aux[0]) | (uint(aux[1]) << 16);
    float scale = float(b->d) * (0.5f + (bits >> 28)) * .5f;
    uint signs = bits >> (14 * (k % 2));
    device const uchar* q = b->qs + 4 * k;
    return scale * (iq_grid(uint2(iq3xxs_grid[q[0]], iq3xxs_grid[q[1]]), ksigns_iq2xs[signs & 127], x) +
                    iq_grid(uint2(iq3xxs_grid[q[2]], iq3xxs_grid[q[3]]), ksigns_iq2xs[(signs >> 7) & 127], x + 8));
}
inline float iq_piece(device const block_iq2_s* b, short k, thread const float* x) {
    uint h = b->qh[k / 2] >> (4 * (k % 2));
    uint u = b->qs[2 * k] | ((h & 3) << 8), v = b->qs[2 * k + 1] | ((h & 12) << 6);
    float scale = float(b->d) * (0.5f + ((b->scales[k / 2] >> (4 * (k % 2))) & 15)) * .25f;
    return scale * (iq_grid(as_type<uint2>(iq2s_grid[u]), b->qs[32 + 2 * k], x) +
                    iq_grid(as_type<uint2>(iq2s_grid[v]), b->qs[33 + 2 * k], x + 8));
}
template <class B>
kernel void iq_gate(constant QwenIQ& a [[buffer(0)]], uint i [[thread_position_in_threadgroup]],
                    uint b [[threadgroup_position_in_grid]]) {
    uint r = b / 128, row = b % 128 * 4 + i / 32, lane = i % 32;
    device const B* w = (device const B*)a.slots[a.ids[r]] + row * 8;
    float g = 0, u = 0;
    for (uint j = lane; j < 128; j += 32) {
        float x[16];
        for (uint k = 0; k < 16; ++k)
            x[k] = a.x[(r / 8) * 2048 + j * 16 + k];
        g += iq_piece(w + j / 16, j % 16, x);
        u += iq_piece(w + 4096 + j / 16, j % 16, x);
    }
    g = min(simd_sum(g), a.limit);
    u = clamp(simd_sum(u), -a.limit, a.limit);
    if (!lane)
        a.y[r * 512 + row] = g / (1.f + exp(-g)) * u;
}
template <class B>
kernel void iq_down(constant QwenIQ& a [[buffer(0)]], uint i [[thread_position_in_threadgroup]],
                    uint b [[threadgroup_position_in_grid]]) {
    uint r = b / 64, row = b % 64 * 32 + i / 4, lane = i % 4;
    device const B* w = (device const B*)((device const uchar*)a.slots[a.ids[r]] + a.offset) + row * 2;
    float v = 0;
    for (uint j = lane; j < 32; j += 4) {
        float x[16];
        for (uint k = 0; k < 16; ++k)
            x[k] = a.x[r * 512 + j * 16 + k];
        v += iq_piece(w + j / 16, j % 16, x);
    }
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    if (!lane)
        a.y[r * 2048 + row] = v;
}
template [[host_name("q4_gate_xs")]] kernel decltype(iq_gate<block_iq2_xs>) iq_gate<block_iq2_xs>;
template [[host_name("q4_gate_s")]] kernel decltype(iq_gate<block_iq2_s>) iq_gate<block_iq2_s>;
template [[host_name("q4_down_s")]] kernel decltype(iq_down<block_iq2_s>) iq_down<block_iq2_s>;
template [[host_name("q4_down_xxs")]] kernel decltype(iq_down<block_iq3_xxs>) iq_down<block_iq3_xxs>;

// Qwen4 PLE (#656). Each group decodes one of the 16 heads from the mapped GGUF.
// An end-of-text token hides all older IDs, just as in Qwen4::ple_hashes.
struct Q4PleArgs {
    device const uchar* table;
    device const int* ctx;
    device float* out;
    ulong stride, count, mult[3], offsets[16], vocab[16];
};

template<typename Block, void Deq(device const Block*, short, thread float4x4&)>
kernel void q4_ple_gather_q(constant Q4PleArgs& a [[buffer(0)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_threadgroup]]) {
    if (lane >= 8) return;
    const uint h = tg.x;
    device const int* ctx = a.ctx + 3 * tg.y;
    ulong mixed = ulong(ctx[0]) * a.mult[0] ^ ulong(ctx[1]) * a.mult[1];
    if (h >= 8) mixed ^= ulong(ctx[1] == 248044 ? 248044 : ctx[2]) * a.mult[2];
    const ulong row = mixed % a.vocab[h] + a.offsets[h];
    device float* dst = a.out + (ulong(tg.y) * 16 + h) * 128 + lane * 16;
    float4x4 d = float4x4(0.0f);
    if (row < a.count) {
        device const Block* w = reinterpret_cast<device const Block*>(a.table + row * a.stride);
        Deq(w + lane / 2, short(lane % 2), d);
    }
    for (int j = 0; j < 16; ++j) dst[j] = d[j >> 2][j & 3];
}
#define PLE_Q(name) \
    template [[host_name("q4_ple_gather_" #name)]] kernel decltype( \
        q4_ple_gather_q<block_##name, dequantize_##name<float4x4>>) \
        q4_ple_gather_q<block_##name, dequantize_##name<float4x4>>;
PLE_Q(q4_0) PLE_Q(q4_1) PLE_Q(q5_0) PLE_Q(q5_1) PLE_Q(q8_0) PLE_Q(iq4_nl)
#undef PLE_Q

// Qwen4 (#656) broadcasts each unscaled token vector to all four residual streams.
template<typename Block, int QK, void Deq(device const Block*, short, thread float4x4&)>
kernel void q4_embed_gather_q(constant QArgs& a [[buffer(0)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_threadgroup]]) {
    const uint col = (tg.x * 32 + lane) * 16;
    const int tok = static_cast<device const int*>(a.p[1])[tg.y];
    device float* out = static_cast<device float*>(a.p[2]) + ulong(tg.y) * 4 * 2048 + col;
    float4x4 d = float4x4(0.0f);
    if (tok >= 0 && tok < a.no) {
        device const Block* w = reinterpret_cast<device const Block*>(
            static_cast<device const uchar*>(a.p[0]) + ulong(tok) * a.stride);
        Deq(w + col / QK, short((col % QK) / 16), d);
    }
    for (int c = 0; c < 4; ++c)
        for (int j = 0; j < 16; ++j) out[c * 2048 + j] = d[j >> 2][j & 3];
}
#define Q4_EMB(name,QK) \
    template [[host_name("q4_embed_gather_" #name)]] kernel decltype( \
        q4_embed_gather_q<block_##name, QK, dequantize_##name<float4x4>>) \
        q4_embed_gather_q<block_##name, QK, dequantize_##name<float4x4>>;
MV_TYPES(Q4_EMB)
#undef Q4_EMB
