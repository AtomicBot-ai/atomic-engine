#include <metal_stdlib>
using namespace metal;
struct Args {
    device void* p[11]; long pos;
    int dim,heads,kv,rows,window,ring,whole,stride,rot,sections,kind;
    float scale,eps;
    char depth[8],anc[8][8];
};
kernel void poly_store(constant Args& a [[buffer(0)]],uint i [[thread_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {
    if(i>=uint(a.dim)*a.rows) return;
    long pos=(a.p[3]?*static_cast<device long*>(a.p[3]):a.pos)+i/a.dim;
    if(a.ring) pos%=a.ring;
    ulong j=ulong(pos)*a.dim+i%a.dim;
    float x=static_cast<device float*>(a.p[0])[i];
    if(!a.kind) static_cast<device half*>(a.p[1])[j]=half(x);
    else {
        float d=simd_max(abs(x))/127.0f;
        static_cast<device char*>(a.p[1])[j]=char(d?round(x/d):0);
        if(!lane) static_cast<device half*>(a.p[2])[j/32]=half(d);
    }
}
kernel void poly_store_q4(constant Args& a [[buffer(0)]],uint gb [[thread_position_in_grid]]) {
    const int nb=a.dim/32;
    if(int(gb)>=nb*a.rows) return;
    const int trow=int(gb)/nb,blk=int(gb)%nb;
    long row=(a.p[3]?*static_cast<device const long*>(a.p[3]):a.pos)+trow;
    if(a.ring>0) row%=a.ring;
    device const float* xr=static_cast<device const float*>(a.p[0])+ulong(trow)*a.dim+blk*32;
    float amax=0.0f,mval=0.0f;
    for(int j=0;j<32;++j) {
        const float v=xr[j],av=abs(v);
        if(av>amax || (av==amax && v>mval)) { amax=av; mval=v; }
    }
    const float d=mval/-8.0f,id=d!=0.0f?1.0f/d:0.0f;
    device uchar* dst=static_cast<device uchar*>(a.p[1])+(ulong(row)*nb+blk)*18;
    *reinterpret_cast<device half*>(dst)=half(d);
    for(int j=0;j<16;++j) {
        const int q0=int(trunc(xr[j]*id+8.5f)),q1=int(trunc(xr[j+16]*id+8.5f));
        dst[2+j]=uchar(clamp(q0,0,15)|(clamp(q1,0,15)<<4));
    }
}
kernel void poly_dequant_q4_to_q8(constant Args& a [[buffer(0)]],uint gb [[thread_position_in_grid]]) {
    const int nb=a.dim/32;
    if(int(gb)>=nb*a.rows) return;
    const int trow=int(gb)/nb,blk=int(gb)%nb;
    const long row=a.p[3]?(*static_cast<device const long*>(a.p[3])+trow):long(trow);
    device const uchar* b=static_cast<device const uchar*>(a.p[0])+(ulong(row)*nb+blk)*18;
    static_cast<device half*>(a.p[2])[ulong(row)*nb+blk]=*reinterpret_cast<device const half*>(b);
    device char* cr=static_cast<device char*>(a.p[1])+ulong(row)*a.dim+blk*32;
    for(int j=0;j<16;++j) {
        const uchar byte=b[2+j];
        cr[j]=char(int(byte&0x0Fu)-8);
        cr[j+16]=char(int(byte>>4)-8);
    }
}
kernel void poly_merge_attn_piece(constant Args& a [[buffer(0)]],uint row [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],uint nt [[threads_per_threadgroup]]) {
    device float* acc_out=static_cast<device float*>(a.p[0]);
    device float* acc_ml=static_cast<device float*>(a.p[1]);
    device const float* piece_out=static_cast<device const float*>(a.p[2]);
    device const float* piece_ml=static_cast<device const float*>(a.p[3]);
    const float m0=acc_ml[2*ulong(row)+0],s0=acc_ml[2*ulong(row)+1];
    const float m1=piece_ml[2*ulong(row)+0],s1=piece_ml[2*ulong(row)+1];
    if(s1<=0.0f || m1==-INFINITY) return;
    threadgroup_barrier(mem_flags::mem_device);
    if(s0<=0.0f || m0==-INFINITY) {
        for(int i=int(tid);i<a.dim;i+=int(nt)) acc_out[ulong(row)*a.dim+i]=piece_out[ulong(row)*a.dim+i];
        if(tid==0) { acc_ml[2*ulong(row)+0]=m1; acc_ml[2*ulong(row)+1]=s1; }
        return;
    }
    const float mx=max(m0,m1),w0=s0*exp(m0-mx),w1=s1*exp(m1-mx),s=w0+w1;
    for(int i=int(tid);i<a.dim;i+=int(nt))
        acc_out[ulong(row)*a.dim+i]=s>0.0f?(w0*acc_out[ulong(row)*a.dim+i]+w1*piece_out[ulong(row)*a.dim+i])/s:0.0f;
    if(tid==0) { acc_ml[2*ulong(row)+0]=mx; acc_ml[2*ulong(row)+1]=s; }
}
// A rank-256 code uses eight GGUF Q4_0 blocks. Each byte holds lanes j and j+16.
inline float muse_code(device const uchar* table, int token, int block, uint lane) {
    device const uchar* b = table + (ulong(token) * 8 + block) * 18;
    const float d = float(as_type<half>(ushort(ushort(b[0]) | (ushort(b[1]) << 8))));
    const uint bits = (b[2 + lane % 16] >> (lane < 16 ? 0 : 4)) & 15;
    return d * float(int(bits) - 8);
}

// One SIMD group scores one candidate. The selected token conditions the next row.
kernel void poly_muse_select_q4(constant Args& a [[buffer(0)]], uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    device const int* ids = static_cast<device int*>(a.p[0]);
    device const float* values = static_cast<device float*>(a.p[1]);
    device const float* gate = static_cast<device float*>(a.p[2]);
    device const uchar* prev = static_cast<device uchar*>(a.p[3]);
    device const uchar* next = static_cast<device uchar*>(a.p[4]);
    device int* out = static_cast<device int*>(a.p[5]);
    threadgroup float scores[16];
    threadgroup int anchor;
    if (tid == 0) anchor = int(a.pos);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int step = 0; step < a.rows; ++step) {
        const int row = step * 16;
        const int id = ids[row + sg];
        const bool valid = id >= 0 && id < a.dim;
        float sum = 0;
        if (valid) {
            for (int i = 0; i < 8; ++i) {
                float p = muse_code(prev, anchor, i, lane) * gate[step * 256 + i * 32 + lane];
                sum = fma(p, muse_code(next, id, i, lane), sum);
            }
        }
        sum = simd_sum(sum);
        if (lane == 0) scores[sg] = valid ? values[row + sg] + sum : -INFINITY;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            int best = 0;
            for (int j = 1; j < 16; ++j)
                if (scores[j] > scores[best] || (scores[j] == scores[best] && ids[row+j] < ids[row+best])) best = j;
            float denom = 0;
            if (isfinite(scores[best])) {
                anchor = ids[row + best];
                for (int j = 0; j < 16; ++j) denom += exp(scores[j] - scores[best]);
            }
            out[2 * step] = anchor;
            out[2 * step + 1] = as_type<int>(denom > 0 ? 1.f / denom : 0.f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Muse GGUF keeps rotary pairs adjacent. One simdgroup owns a whole head.
// Each head has one SIMD group. Rotate by logical depth, but store by
// physical tree row so siblings never overwrite each other's keys.
kernel void muse_qkv8(constant Args& a [[buffer(0)]],uint head [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    bool key=head>=256;
    uint h=key ? head-256 : head;
    uint row=key ? h/2 : h/32;
    device const float* x=static_cast<device const float*>(a.p[key?3:0])+h*128;
    device const float* w=static_cast<device const float*>(a.p[key?4:1]);
    float ss=0;
    for (uint i=lane;i<128;i+=32) ss+=x[i]*x[i];
    float inv=rsqrt(simd_sum(ss)/128.f+a.eps);
    float pos=float(a.pos+int(a.depth[row]));
    for (uint i=2*lane;i<128;i+=64) {
        float u=x[i]*inv*w[i], v=x[i+1]*inv*w[i+1];
        float2 y=float2(u,v);
        if (i<uint(a.rot)) {
            float angle=pos*pow(a.scale,float(i/2));
            float c=cos(angle), s=sin(angle);
            y=float2(u*c-v*s,u*s+v*c);
        }
        uint j=(h*128+i)/2;
        if (key) {
            static_cast<device half2*>(a.p[6])[j]=half2(y);
            static_cast<device half2*>(a.p[7])[j]=half2(static_cast<device const float2*>(a.p[5])[j]);
        } else static_cast<device float2*>(a.p[2])[j]=y;
    }
}

kernel void poly_muse_head_norm(constant Args& a [[buffer(0)]], uint head [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    const ulong offset = ulong(head) * a.dim;
    device const float* x = static_cast<device float*>(a.p[0]) + offset;
    device const float* w = static_cast<device float*>(a.p[1]);
    device float* y = static_cast<device float*>(a.p[2]) + offset;
    float ss = 0;
    for (int i = lane; i < a.dim; i += 32) ss += x[i] * x[i];
    float inv = rsqrt(simd_sum(ss) / a.dim + a.eps);
    const int row = head / a.heads;
    const float pos = float(a.pos + (a.kind ? int(a.depth[row]) : row));
    for (int i = 2 * lane; i < a.dim; i += 64) {
        float a0 = x[i] * inv * w[i], a1 = x[i + 1] * inv * w[i + 1];
        if (i < a.rot) {
            float angle = pos * pow(a.scale, float(i / 2));
            float c = cos(angle), s = sin(angle);
            y[i] = a0 * c - a1 * s;
            y[i + 1] = a0 * s + a1 * c;
        } else {
            y[i] = a0;
            y[i + 1] = a1;
        }
    }
}

kernel void poly_rope(constant Args& a [[buffer(0)]],uint head [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    device const float* x=static_cast<device float*>(a.p[0])+ulong(head)*a.stride;
    device const float* w=static_cast<device float*>(a.p[1]);
    device float* y=static_cast<device float*>(a.p[2])+ulong(head)*a.dim;
    float values[32]; float sum=0;
    for(int i=lane;i<a.dim;i+=32) { float v=x[i];sum+=v*v; }
    float inv=rsqrt(simd_sum(sum)/a.dim+a.eps);
    int token=head/a.heads,half_rot=a.rot/2;
    long own=(a.p[5]?(a.kind?static_cast<device long*>(a.p[5])[2*token]:(*static_cast<device long*>(a.p[5])+token)):(a.pos+token));
    for(int i=lane;i<a.dim;i+=32) {
        float value=x[i]*inv*(w?w[i]:1.0f);
        if(i<a.rot) {
            int j=i%half_rot;
            float position=a.p[4]?float(static_cast<device int*>(a.p[4])[token*3+(j%a.sections)%3]):float(own);
            float theta=position*pow(a.scale,float(j));
            if(a.p[3]) theta/=static_cast<device float*>(a.p[3])[j];
            float x0=x[j]*inv*(w?w[j]:1.0f),x1=x[j+half_rot]*inv*(w?w[j+half_rot]:1.0f);
            value=i<half_rot?x0*cos(theta)-x1*sin(theta):x0*sin(theta)+x1*cos(theta);
        }
        values[i/32]=value;
    }
    threadgroup_barrier(mem_flags::mem_device); // x and y may alias
    for(int i=lane;i<a.dim;i+=32) y[i]=values[i/32];
}
inline float cache_value(device void* raw,device void* codes,device void* scales,ulong at) {
    return codes?float(static_cast<device char*>(codes)[at])*float(static_cast<device half*>(scales)[at/32]):float(static_cast<device half*>(raw)[at]);
}
// One threadgroup per (kv head * gqa_tile, token, split), grouping up to G_MAX query heads in VGPRs so K and V are
// read & dequantized once across G_MAX query heads.
template<int PER,int G_MAX,bool Tree=false,bool Muse=false,bool Contiguous=false,bool VectorHeads=false,bool Ring4=false>
kernel void poly_attention(constant Args& a [[buffer(0)]],threadgroup float* part [[threadgroup(0)]],
                           uint3 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],uint groups [[simdgroups_per_threadgroup]]) {
    // A fixed Muse window always has four heads per group and FP16 KV.
    const int dim=Muse ? 128 : a.dim, kv=Muse ? 2 : a.kv, heads=Muse ? 32 : a.heads;
    const int per_kv=heads/kv,n_gqa=(per_kv+G_MAX-1)/G_MAX;
    const int kh=int(group.x)/n_gqa,gt=int(group.x)%n_gqa,hp0=gt*G_MAX,nh_tile=Muse ? 4 : min(G_MAX,per_kv-hp0);
    const int t=int(group.y);
    const ulong head0=ulong(t)*heads+ulong(kh*per_kv+hp0);
    long start=a.p[4]?*static_cast<device long*>(a.p[4]):a.pos,own=start+(Tree?int(a.depth[t]):t);
    long lo=a.window>0?max(0L,own-a.window+1):0,hi=a.whole?start+a.rows-1:own;
    const int splits=max(a.stride,1);
    if(splits>1) {
        // The physical dispatch covers all eight rows, but each query splits its
        // own logical prefix independently of the other branches in the batch.
        const int count=Tree && a.kind==2 ? clamp(int((hi-lo+128)/128),2,splits) : splits;
        const long span=max((hi-lo+count)/count,32L),first=lo+long(group.z)*span;
        hi=min(hi,first+span-1);lo=first;
        if(lo>hi) {
            if(sg==0 && lane==0) {
                for(int hp=0;hp<nh_tile;++hp) {
                    device float* run=static_cast<device float*>(a.p[9])+((head0+hp)*splits+group.z)*(dim+2);
                    run[0]=-INFINITY;run[1]=0.0f;
                }
            }
            return;
        }
    }
    const long per=splits>1?8:128;
    const uint used=Contiguous ? 4 : uint(clamp((hi-lo+per)/per,1L,long(groups)));
    if(used==1 && sg) return;
    const bool is_q8=!Muse && a.p[5]!=nullptr;
    device const half* k16=static_cast<device const half*>(a.p[1]);
    device const half* v16=static_cast<device const half*>(a.p[2]);
    device const char* kc=static_cast<device const char*>(a.p[5]);
    device const half* ks=static_cast<device const half*>(a.p[6]);
    device const char* vc=static_cast<device const char*>(a.p[7]);
    device const half* vs=static_cast<device const half*>(a.p[8]);
    if (VectorHeads) {
        // Four GQA heads share a key and value. Each component of a
        // float4 follows one head in the original lane and token order.
        float4 sums[4]={}, queries[4];
        float4 maximum=-INFINITY, denom=0;
        for (uint k=0;k<4;k++) {
            device const float* q=static_cast<device const float*>(a.p[0])+head0*128+lane+32*k;
            queries[k]=float4(q[0],q[128],q[256],q[384]);
        }
        // Indexed from the root's oldest key. Map the DFS suffix before
        // wrapping. Displacement is in [0, window+6], less than ring.
        const uint oldest=uint(start)+1u-uint(a.window);
        for (uint p=uint(lo)+sg;p<=uint(hi);p+=4) {
            uint slot=p>=uint(start) ? uint(start)+uint(a.anc[t][p-uint(start)]) : p;
            if constexpr (Ring4) {
                slot=uint(a.rot)+(slot-oldest);
                if (slot>=uint(a.ring)) slot-=uint(a.ring);
            }
            const uint offset=(slot*2+kh)*128+lane;
            float4 dots=0;
            for (uint k=0;k<4;k++) dots=fma(queries[k],float4(k16[offset+32*k]),dots);
            dots=simd_sum(dots)*a.scale;
            const float4 next=max(maximum,dots);
            const float4 keep=exp(maximum-next), weight=exp(dots-next);
            maximum=next;
            denom=denom*keep+weight;
            for (uint k=0;k<4;k++) sums[k]=fma(weight,float4(v16[offset+32*k]),sums[k]*keep);
        }
        // Transpose the four partials. One SIMD group now merges one head.
        threadgroup float* m=part;
        threadgroup float* l=part+16;
        threadgroup float* v=part+32;
        for (uint h=0;h<4;h++) {
            const uint i=h*4+sg;
            if (!lane) { m[i]=maximum[h]; l[i]=denom[h]; }
            for (uint k=0;k<4;k++) v[i*128+lane+32*k]=sums[k][h];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float top=-INFINITY,total=0,coeff[4];
        for (uint g=0;g<4;g++) top=max(top,m[sg*4+g]);
        for (uint g=0;g<4;g++) {
            coeff[g]=exp(m[sg*4+g]-top);
            total+=l[sg*4+g]*coeff[g];
        }
        device float* run=static_cast<device float*>(a.p[9])+((head0+sg)*splits+group.z)*130;
        if (!lane) { run[0]=total>0.f?top:-INFINITY; run[1]=total; }
        for (uint d=lane;d<128;d+=32) {
            float sum=0;
            for (uint g=0;g<4;g++) sum+=v[(sg*4+g)*128+d]*coeff[g];
            run[2+d]=sum;
        }
        return;
    }
    if(G_MAX==1) {
        float acc[PER],query[PER];
        float maximum=-INFINITY,denom=0.0f;
        device const float* q=static_cast<device float*>(a.p[0])+head0*dim;
        for(int d=lane;d<dim;d+=32) { query[d/32]=q[d]; acc[d/32]=0.0f; }
        for(long p=lo+long(sg);sg<used && p<=hi;p+=long(used)) {
            const ulong offset=(ulong(a.ring?p%a.ring:p)*kv+kh)*dim;
            float dot=0.0f;
            if(is_q8) {
                for(int d=lane;d<dim;d+=32) {
                    const ulong at=offset+d;
                    dot=fma(query[d/32],float(kc[at])*float(ks[at>>5]),dot);
                }
            } else {
                for(int d=lane;d<dim;d+=32) dot=fma(query[d/32],float(k16[offset+d]),dot);
            }
            dot=simd_sum(dot)*a.scale;
            const float next=max(maximum,dot);
            const float kp=exp(maximum-next),wt=exp(dot-next);
            denom=denom*kp+wt;maximum=next;
            if(is_q8) {
                for(int d=lane;d<dim;d+=32) {
                    const ulong at=offset+d;
                    acc[d/32]=fma(wt,float(vc[at])*float(vs[at>>5]),acc[d/32]*kp);
                }
            } else {
                for(int d=lane;d<dim;d+=32) acc[d/32]=fma(wt,float(v16[offset+d]),acc[d/32]*kp);
            }
        }
        if(used==1) {
            if(splits>1) {
                device float* run=static_cast<device float*>(a.p[9])+(head0*splits+group.z)*(dim+2);
                if(!lane) { run[0]=denom>0.0f?maximum:-INFINITY;run[1]=denom; }
                for(int d=lane;d<dim;d+=32) run[2+d]=acc[d/32];
            } else {
                device float* out=static_cast<device float*>(a.p[3])+head0*dim;
                const float inv_d=denom>0.0f?1.0f/denom:0.0f;
                for(int d=lane;d<dim;d+=32) out[d]=acc[d/32]*inv_d;
                if(a.p[10] && !lane) {
                    device float* ml=static_cast<device float*>(a.p[10])+2*head0;
                    ml[0]=denom>0.0f?maximum:-INFINITY;ml[1]=denom;
                }
            }
            return;
        }
        threadgroup float* m=part;
        threadgroup float* l=part+used;
        threadgroup float* v=part+2*used;
        if(sg<used) {
            if(lane==0) { m[sg]=maximum;l[sg]=denom; }
            for(int d=lane;d<dim;d+=32) v[ulong(sg)*dim+d]=acc[d/32];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(sg==0) {
            float top=-INFINITY,total=0.0f;
            float w[16];
            for(uint g=0;g<used;++g) top=max(top,m[g]);
            for(uint g=0;g<used;++g) { w[g]=l[g]>0.0f?exp(m[g]-top):0.0f; total+=l[g]*w[g]; }
            device float* run=splits>1?static_cast<device float*>(a.p[9])+(head0*splits+group.z)*(dim+2):nullptr;
            device float* out=static_cast<device float*>(a.p[3])+head0*dim;
            if(run && !lane) { run[0]=total>0.0f?top:-INFINITY;run[1]=total; }
            else if(!run && a.p[10] && !lane) {
                device float* ml=static_cast<device float*>(a.p[10])+2*head0;
                ml[0]=total>0.0f?top:-INFINITY;ml[1]=total;
            }
            const float inv_t=total>0.0f?1.0f/total:0.0f;
            for(int d=lane;d<dim;d+=32) {
                float sum=0.0f;
                for(uint g=0;g<used;++g) sum=fma(v[ulong(g)*dim+d],w[g],sum);
                if(run) run[2+d]=sum;
                else out[d]=sum*inv_t;
            }
        }
        return;
    }
    float acc[G_MAX][PER],query[G_MAX][PER],maximum[G_MAX],denom[G_MAX];
    for(int hp=0;hp<G_MAX;++hp) {
        maximum[hp]=-INFINITY;denom[hp]=0.0f;
        for(int k=0;k<PER;++k) acc[hp][k]=0.0f;
        if(hp<nh_tile) {
            device const float* q=static_cast<device float*>(a.p[0])+(head0+hp)*dim;
            for(int d=lane;d<dim;d+=32) query[hp][d/32]=q[d];
        } else {
            for(int k=0;k<PER;++k) query[hp][k]=0.0f;
        }
    }
    for(long p=lo+long(sg);sg<used && p<=hi;p+=long(used)) {
        // Keep the linear reduction order. A tree reads only its ancestors after start.
        const long slot = Tree && p>=start ? start+a.anc[t][p-start] : p;
        ulong offset=Contiguous ? ulong((uint(slot)*2+kh)*128)
                                : (ulong(a.ring?slot%a.ring:slot)*kv+kh)*dim;
        float kv_reg[PER];
        if(is_q8) {
            for(int d=lane;d<dim;d+=32) { const ulong at=offset+d; kv_reg[d/32]=float(kc[at])*float(ks[at>>5]); }
        } else {
            for(int d=lane;d<dim;d+=32) kv_reg[d/32]=float(k16[offset+d]);
        }
        float keep[G_MAX],weight[G_MAX];
        for(int hp=0;hp<nh_tile;++hp) {
            float dot=0;
            for(int d=lane;d<dim;d+=32) dot=fma(query[hp][d/32],kv_reg[d/32],dot);
            dot=simd_sum(dot)*a.scale;
            float next=max(maximum[hp],dot);
            keep[hp]=exp(maximum[hp]-next);weight[hp]=exp(dot-next);
            denom[hp]=denom[hp]*keep[hp]+weight[hp];maximum[hp]=next;
        }
        if(is_q8) {
            for(int d=lane;d<dim;d+=32) { const ulong at=offset+d; kv_reg[d/32]=float(vc[at])*float(vs[at>>5]); }
        } else {
            for(int d=lane;d<dim;d+=32) kv_reg[d/32]=float(v16[offset+d]);
        }
        for(int hp=0;hp<nh_tile;++hp) {
            const float kp=keep[hp],wt=weight[hp];
            for(int d=lane;d<dim;d+=32) acc[hp][d/32]=fma(wt,kv_reg[d/32],acc[hp][d/32]*kp);
        }
    }
    if(used==1) {
        for(int hp=0;hp<nh_tile;++hp) {
            if(splits>1) {
                device float* run=static_cast<device float*>(a.p[9])+((head0+hp)*splits+group.z)*(dim+2);
                if(!lane) { run[0]=denom[hp]>0.0f?maximum[hp]:-INFINITY;run[1]=denom[hp]; }
                for(int d=lane;d<dim;d+=32) run[2+d]=acc[hp][d/32];
            } else {
                device float* out=static_cast<device float*>(a.p[3])+(head0+hp)*dim;
                const float inv_d=denom[hp]>0.0f?1.0f/denom[hp]:0.0f;
                for(int d=lane;d<dim;d+=32) out[d]=acc[hp][d/32]*inv_d;
                if(a.p[10] && !lane) {
                    device float* ml=static_cast<device float*>(a.p[10])+2*(head0+hp);
                    ml[0]=denom[hp]>0.0f?maximum[hp]:-INFINITY;ml[1]=denom[hp];
                }
            }
        }
        return;
    }
    threadgroup float* m=part;
    threadgroup float* l=part+nh_tile*used;
    threadgroup float* v=part+2*nh_tile*used;
    if(sg<used) {
        for(int hp=0;hp<nh_tile;++hp) {
            if(lane==0) { m[ulong(hp)*used+sg]=maximum[hp];l[ulong(hp)*used+sg]=denom[hp]; }
            for(int d=lane;d<dim;d+=32) v[(ulong(hp)*used+sg)*dim+d]=acc[hp][d/32];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(int hp=int(sg);hp<nh_tile;hp+=int(groups)) {
        float top=-INFINITY,total=0;
        for(uint g=0;g<used;++g) top=max(top,m[ulong(hp)*used+g]);
        for(uint g=0;g<used;++g) {
            const float lg=l[ulong(hp)*used+g];
            if(lg>0.0f) total+=lg*exp(m[ulong(hp)*used+g]-top);
        }
        device float* run=splits>1?static_cast<device float*>(a.p[9])+((head0+hp)*splits+group.z)*(dim+2):nullptr;
        device float* out=static_cast<device float*>(a.p[3])+(head0+hp)*dim;
        if(run && !lane) { run[0]=total>0.0f?top:-INFINITY;run[1]=total; }
        else if(!run && a.p[10] && !lane) {
            device float* ml=static_cast<device float*>(a.p[10])+2*(head0+hp);
            ml[0]=total>0.0f?top:-INFINITY;ml[1]=total;
        }
        const float inv_t=total>0.0f?1.0f/total:0.0f;
        for(int d=lane;d<dim;d+=32) {
            float sum=0;
            for(uint g=0;g<used;++g) {
                const float lg=l[ulong(hp)*used+g];
                if(lg>0.0f) sum+=v[(ulong(hp)*used+g)*dim+d]*exp(m[ulong(hp)*used+g]-top);
            }
            if(run) run[2+d]=sum;
            else out[d]=sum*inv_t;
        }
    }
}
// The splits' runs of a head and token (poly_attention with stride splits) into its output; an empty run has a
// maximum of -infinity and adds nothing.  grid (heads, rows), 32 threads.
kernel void poly_attention_join(constant Args& a [[buffer(0)]],uint2 group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    const int h=group.x,t=group.y,splits=a.stride,n=a.dim+2;
    device const float* run=static_cast<device float*>(a.p[9])+(ulong(t)*a.heads+h)*splits*n;
    device float* out=static_cast<device float*>(a.p[3])+(ulong(t)*a.heads+h)*a.dim;
    float top=-INFINITY,total=0;
    float w[32];
    for(int s=0;s<splits;++s) top=max(top,run[s*n]);
    for(int s=0;s<splits;++s) {
        const float den=run[s*n+1];
        const float ws=den>0?exp(run[s*n]-top):0.0f;
        w[s]=ws;
        total+=den*ws;
    }
    if(a.p[10] && !lane) {
        device float* ml=static_cast<device float*>(a.p[10])+2*(ulong(t)*a.heads+h);
        ml[0]=total>0.0f?top:-INFINITY;ml[1]=total;
    }
    const float inv_total=total>0.0f?1.0f/total:0.0f;
    for(int d=lane;d<a.dim;d+=32) {
        float sum=0;
        for(int s=0;s<splits;++s) if(w[s]!=0.0f) sum+=run[s*n+2+d]*w[s];
        out[d]=sum*inv_total;
    }
}
template [[host_name("poly_attention")]] kernel decltype(poly_attention<32,1>) poly_attention<32,1>;
template [[host_name("poly_muse_ring4")]] kernel decltype(poly_attention<4,4,true,true,true,true,true>) poly_attention<4,4,true,true,true,true,true>;
template [[host_name("poly_muse_vec4")]] kernel decltype(poly_attention<4,4,true,true,true,true>) poly_attention<4,4,true,true,true,true>;
template [[host_name("poly_muse_contiguous")]] kernel decltype(poly_attention<4,4,true,true,true>) poly_attention<4,4,true,true,true>;
template [[host_name("poly_muse_tree_fast")]] kernel decltype(poly_attention<4,4,true,true>) poly_attention<4,4,true,true>;
template [[host_name("poly_muse_tree_attention")]] kernel decltype(poly_attention<4,4,true>) poly_attention<4,4,true>;
template [[host_name("poly_attention_128")]] kernel decltype(poly_attention<4,4>) poly_attention<4,4>;
template [[host_name("poly_attention_256")]] kernel decltype(poly_attention<8,1>) poly_attention<8,1>;

// Vectorized 64-bit coalesced uint2 + single-scale Q8_0 GQA-4 attention for dim == 256.
// Eliminates 4x redundant K/V reads and 8x redundant scale/byte loads vs poly_attention<8,1>.
kernel void poly_attention_256_q8_g4(constant Args& a [[buffer(0)]], threadgroup float* part [[threadgroup(0)]],
                                     uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]]) {
    threadgroup float sq[4][256];
    const int per_kv = a.heads / a.kv;
    const int n_gqa = (per_kv + 3) / 4;
    const int kh = int(group.x) / n_gqa;
    const int gt = int(group.x) % n_gqa;
    const int hp0 = gt * 4;
    const int nh_tile = min(4, per_kv - hp0);
    const int t = int(group.y);
    const ulong head0 = ulong(t) * ulong(a.heads) + ulong(kh * per_kv + hp0);
    const long start = a.p[4] ? *static_cast<device long*>(a.p[4]) : a.pos;
    const long own = start + t;
    long lo = a.window > 0 ? max(0L, own - a.window + 1) : 0;
    long hi = a.whole ? start + a.rows - 1 : own;
    const int splits = max(a.stride, 1);
    if (splits > 1) {
        const long span = max((hi - lo + splits) / splits, 32L);
        const long first = lo + long(group.z) * span;
        hi = min(hi, first + span - 1);
        lo = first;
        if (lo > hi) {
            if (sg == 0u && lane == 0u) {
                for (int hp = 0; hp < nh_tile; ++hp) {
                    device float* run = static_cast<device float*>(a.p[9]) + ((head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 258ul;
                    run[0] = -INFINITY;
                    run[1] = 0.0f;
                }
            }
            return;
        }
    }
    const long per = splits > 1 ? 8 : 128;
    const uint used = uint(clamp((hi - lo + per) / per, 1L, long(groups)));
    const uint tid = sg * 32u + lane;
    const uint nthreads = groups * 32u;
    for (int i = int(tid); i < nh_tile * 256; i += int(nthreads)) {
        sq[i >> 8][i & 255] = static_cast<device const float*>(a.p[0])[head0 * 256ul + ulong(i)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (used == 1u && sg != 0u) return;

    device const char* kc = static_cast<device const char*>(a.p[5]);
    device const half* ks = static_cast<device const half*>(a.p[6]);
    device const char* vc = static_cast<device const char*>(a.p[7]);
    device const half* vs = static_cast<device const half*>(a.p[8]);

    const uint d0 = lane * 8u;
    const uint sb = lane >> 2u;
    float4 q0[4], q1[4];
    float4 acc0[4], acc1[4];
    float maximum[4], denom[4];
#pragma clang loop unroll(full)
    for (int hp = 0; hp < 4; ++hp) {
        maximum[hp] = -INFINITY;
        denom[hp] = 0.0f;
        acc0[hp] = float4(0.0f);
        acc1[hp] = float4(0.0f);
        if (hp < nh_tile) {
            q0[hp] = *reinterpret_cast<threadgroup const float4*>(&sq[hp][d0]);
            q1[hp] = *reinterpret_cast<threadgroup const float4*>(&sq[hp][d0 + 4u]);
        } else {
            q0[hp] = float4(0.0f);
            q1[hp] = float4(0.0f);
        }
    }

    for (long p = lo + long(sg); sg < used && p <= hi; p += long(used)) {
        const ulong row_kv = ulong(a.ring ? p % a.ring : p) * ulong(a.kv) + ulong(kh);
        const ulong off_c = row_kv * 256ul + ulong(d0);
        const ulong off_s = row_kv * 8ul + ulong(sb);
        const uint2 kw = *reinterpret_cast<device const uint2*>(kc + off_c);
        const float ksc = float(ks[off_s]);
        const float4 k0 = float4(as_type<char4>(kw.x)) * ksc;
        const float4 k1 = float4(as_type<char4>(kw.y)) * ksc;

        float keep[4], weight[4];
#pragma clang loop unroll(full)
        for (int hp = 0; hp < 4; ++hp) {
            if (hp >= nh_tile) break;
            const float s = simd_sum(dot(q0[hp], k0) + dot(q1[hp], k1)) * a.scale;
            const float next = max(maximum[hp], s);
            keep[hp] = exp(maximum[hp] - next);
            weight[hp] = exp(s - next);
            denom[hp] = fma(denom[hp], keep[hp], weight[hp]);
            maximum[hp] = next;
        }

        const uint2 vw = *reinterpret_cast<device const uint2*>(vc + off_c);
        const float vsc = float(vs[off_s]);
        const float4 v0 = float4(as_type<char4>(vw.x)) * vsc;
        const float4 v1 = float4(as_type<char4>(vw.y)) * vsc;
#pragma clang loop unroll(full)
        for (int hp = 0; hp < 4; ++hp) {
            if (hp >= nh_tile) break;
            const float kp = keep[hp], wt = weight[hp];
            acc0[hp] = fma(float4(wt), v0, acc0[hp] * kp);
            acc1[hp] = fma(float4(wt), v1, acc1[hp] * kp);
        }
    }

    if (used == 1u) {
        for (int hp = 0; hp < nh_tile; ++hp) {
            if (splits > 1) {
                device float* run = static_cast<device float*>(a.p[9]) + ((head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 258ul;
                if (lane == 0u) { run[0] = denom[hp] > 0.0f ? maximum[hp] : -INFINITY; run[1] = denom[hp]; }
                *reinterpret_cast<device packed_float4*>(run + 2u + d0)      = packed_float4(acc0[hp]);
                *reinterpret_cast<device packed_float4*>(run + 2u + d0 + 4u) = packed_float4(acc1[hp]);
            } else {
                device float* out = static_cast<device float*>(a.p[3]) + (head0 + ulong(hp)) * 256ul;
                const float inv_d = denom[hp] > 0.0f ? 1.0f / denom[hp] : 0.0f;
                *reinterpret_cast<device packed_float4*>(out + d0)      = packed_float4(acc0[hp] * inv_d);
                *reinterpret_cast<device packed_float4*>(out + d0 + 4u) = packed_float4(acc1[hp] * inv_d);
                if (a.p[10] && lane == 0u) {
                    device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (head0 + ulong(hp));
                    ml[0] = denom[hp] > 0.0f ? maximum[hp] : -INFINITY;
                    ml[1] = denom[hp];
                }
            }
        }
        return;
    }

    threadgroup float* m = part;
    threadgroup float* l = part + nh_tile * used;
    threadgroup float* v = part + ((2u * uint(nh_tile) * used + 3u) & ~3u);
    if (sg < used) {
        for (int hp = 0; hp < nh_tile; ++hp) {
            if (lane == 0u) { m[ulong(hp) * used + sg] = maximum[hp]; l[ulong(hp) * used + sg] = denom[hp]; }
            threadgroup float* vp = v + (ulong(hp) * used + sg) * 256ul;
            *reinterpret_cast<threadgroup float4*>(vp + d0)      = acc0[hp];
            *reinterpret_cast<threadgroup float4*>(vp + d0 + 4u) = acc1[hp];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int hp = int(sg); hp < nh_tile; hp += int(groups)) {
        float top = -INFINITY, total = 0.0f;
        float w[16];
        for (uint g = 0u; g < used; ++g) top = max(top, m[ulong(hp) * used + g]);
        for (uint g = 0u; g < used; ++g) {
            const float lg = l[ulong(hp) * used + g];
            w[g] = lg > 0.0f ? exp(m[ulong(hp) * used + g] - top) : 0.0f;
            total += lg * w[g];
        }
        device float* run = splits > 1 ? (static_cast<device float*>(a.p[9]) + ((head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 258ul) : nullptr;
        device float* out = static_cast<device float*>(a.p[3]) + (head0 + ulong(hp)) * 256ul;
        if (run && lane == 0u) { run[0] = total > 0.0f ? top : -INFINITY; run[1] = total; }
        else if (!run && a.p[10] && lane == 0u) {
            device float* ml = static_cast<device float*>(a.p[10]) + 2ul * (head0 + ulong(hp));
            ml[0] = total > 0.0f ? top : -INFINITY;
            ml[1] = total;
        }
        const float inv_t = total > 0.0f ? 1.0f / total : 0.0f;
        float4 s0 = float4(0.0f), s1 = float4(0.0f);
        for (uint g = 0u; g < used; ++g) {
            if (w[g] != 0.0f) {
                threadgroup const float* vp = v + (ulong(hp) * used + g) * 256ul;
                s0 = fma(*reinterpret_cast<threadgroup const float4*>(vp + d0),      w[g], s0);
                s1 = fma(*reinterpret_cast<threadgroup const float4*>(vp + d0 + 4u), w[g], s1);
            }
        }
        if (run) {
            *reinterpret_cast<device packed_float4*>(run + 2u + d0)      = packed_float4(s0);
            *reinterpret_cast<device packed_float4*>(run + 2u + d0 + 4u) = packed_float4(s1);
        } else {
            *reinterpret_cast<device packed_float4*>(out + d0)      = packed_float4(s0 * inv_t);
            *reinterpret_cast<device packed_float4*>(out + d0 + 4u) = packed_float4(s1 * inv_t);
        }
    }
}


// Each lane moves a single column forward through the increasing DFS indices.
// No lane overwrites a column that another lane will read.
kernel void poly_muse_tree_commit(constant Args& a [[buffer(0)]], uint col [[thread_position_in_grid]]) {
    device half* keys=static_cast<device half*>(a.p[0]);
    device half* values=static_cast<device half*>(a.p[1]);
    device float* features=static_cast<device float*>(a.p[2]);
    for (int i=0;i<a.rows;++i) {
        const int j=a.depth[i];
        if (i==j) continue;
        if (col<256) {
            ulong src=a.pos+j,dst=a.pos+i;
            if (a.ring) { src%=a.ring; dst%=a.ring; }
            keys[dst*256+col]=keys[src*256+col];
            values[dst*256+col]=values[src*256+col];
        }
        if (col<uint(a.dim)) features[i*a.dim+col]=features[j*a.dim+col];
    }
}

kernel void poly_muse_tree_edges(constant Args& a [[buffer(0)]],uint block [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]],uint candidate [[simdgroup_index_in_threadgroup]]) {
    device const int* ids=static_cast<device int*>(a.p[0]);
    device const float* logits=static_cast<device float*>(a.p[1]);
    device const float* gate=static_cast<device float*>(a.p[2]);
    device const uchar* prev=static_cast<device uchar*>(a.p[3]);
    device const uchar* next=static_cast<device uchar*>(a.p[4]);
    device const int* hist=static_cast<device int*>(a.p[5]);
    device float* out=static_cast<device float*>(a.p[6]);
    const uint step=block?1+(block-1)/16:0;
    const int parent=block?ids[block-1]:hist[a.rows-1];
    const uint k=step*16+candidate;
    float sum=0;
    for (uint j=0;j<8;++j) {
        float x=muse_code(prev,parent,j,lane)*gate[256*step+32*j+lane];
        sum=fma(x,muse_code(next,ids[k],j,lane),sum);
    }
    sum=simd_sum(sum);
    if (!lane) out[16*block+candidate]=logits[k]+sum;
}

struct MuseTreePicks { int tokens[8]; char parents[8]; };
inline float top_gap(device const float* x) {
    float hi = -INFINITY, second = -INFINITY;
    for (int j=0; j<16; ++j) {
        second = max(second, min(hi,x[j]));
        hi = max(hi,x[j]);
    }
    return (hi-second)/6.f;
}
inline void distribution(device const float* x, int k, threadgroup float* f) {
    float hi = -INFINITY, mean = 0;
    for (int j=0;j<16;++j) {hi=max(hi,x[j]);mean+=x[j];}
    mean /= 16;
    float den=0, entropy=0, var=0;
    for (int j=0;j<16;++j) {
        den+=exp((x[j]-hi)/1.5f);
        var+=(x[j]-mean)*(x[j]-mean);
    }
    for (int j=0;j<16;++j) {
        float p=exp((x[j]-hi)/1.5f)/den;
        entropy-=p*log(max(p,1e-12f));
    }
    f[0]=(x[k]-hi)/6.f; f[1]=x[k]==hi; f[2]=exp((x[k]-hi)/1.5f)/den; f[3]=entropy;
    f[4]=top_gap(x); f[5]=(hi-44.f)/10.f; f[6]=(x[k]-mean)/7.f; f[7]=sqrt(var/15.f)/6.f;
}
inline float tree_dot(threadgroup const float* x,device const float* w,int n,float b) {
    for (int j=0;j<n;++j) b=fma(x[j],w[j],b);
    return b;
}
inline float tree_silu(float x) {return x/(1.f+exp(-x));}

// One SIMD group per candidate. The fixed frontier includes all children of already
// selected nodes. Output is topologically ordered, then canonicalized on host.
kernel void poly_muse_tree_mlp(constant Args& a [[buffer(0)]],uint tid [[thread_index_in_threadgroup]]) {
    device const int* ids=static_cast<device int*>(a.p[0]);
    device const float* logits=static_cast<device float*>(a.p[1]);
    device const float* edges=static_cast<device float*>(a.p[2]);
    device const float* w=static_cast<device float*>(a.p[3]);
    device const int* hist=static_cast<device int*>(a.p[4]);
    device MuseTreePicks* out=static_cast<device MuseTreePicks*>(a.p[5]);
    const int n=a.rows;
    threadgroup float input[16][32],first[16][32],hidden[16][16],head[17],pool[32],front[112],mass;
    threadgroup int depth[8],choice[8],parents[8],par;
    const int k=tid/32, lane=tid%32;
    if (!tid) {
        depth[0]=0;choice[0]=0;mass=0;par=0;
        out->parents[0]=-1;out->tokens[0]=hist[n-1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int step=0;step<7;++step) {
        const int d=depth[par], cp=choice[par];
        // The history ends at the committed anchor. A tentative path can
        // extend the suffix to match, but never contributes to the corpus.
        int next_token=-1, span=0;
        if (a.kind && !k && d+n>=3) {
            const int count=min(n,2048);
            int suffix[16];
            int node=par;
            for (int i=0;i<d;i++) {
                suffix[i]=ids[16*(depth[node]-1)+choice[node]];
                node=parents[node];
            }
            const int length=min(16,d+n);
            for (int i=d;i<length;i++) suffix[i]=hist[n-1-(i-d)];
            device const int* recent=hist+n-count;
            int best=0;
            for (int j=3+lane;j<count;j+=32) {
                if (recent[j-1]!=suffix[0]) continue;
                int size=1;
                while (size<min(j,length) && recent[j-size-1]==suffix[size]) ++size;
                best=max(best,(size<<12)|j);
            }
            best=simd_max(best);
            span=best>>12;
            if (span>=3) next_token=recent[best&4095];
        }

        device const float* u=logits+16*d;
        device const float* s=edges+(d ? 16*(1+16*(d-1)+cp) : 0);
        const int token=ids[16*d+k], parent=d ? ids[16*(d-1)+cp] : hist[n-1];
        threadgroup float* f=input[k];
        int nt=0,np=0,pair=0;
        for (int j=lane;j<n;j+=32) {
            nt+=hist[j]==token;
            np+=hist[j]==parent;
            pair+=j>0 && hist[j-1]==parent && hist[j]==token;
        }
        nt=int(simd_sum(float(nt)));np=int(simd_sum(float(np)));pair=int(simd_sum(float(pair)));
        if (!lane) {
            distribution(s,k,f);distribution(u,k,f+8);
            float maxdiff=-INFINITY, previous=-INFINITY;
            for (int j=0;j<16;++j) {
                maxdiff=max(maxdiff,s[j]-u[j]);
                if (d) previous=max(previous,u[j-16]);
            }
            f[16]=(s[k]-u[k])/8.f; f[17]=(s[k]-u[k]-maxdiff)/8.f;
            f[18]=d/6.f; f[19]=d==0; f[20]=d ? (u[cp-16]-previous)/6.f : 0.f;
            f[21]=d<6 ? top_gap(u+16) : 0.f;
            f[22]=token==parent; f[23]=token==hist[n-1]; f[24]=token>=200000; f[25]=token<256;
            f[26]=log(1.f+float(token))/12.f; f[27]=parent<256;
            f[28]=log(1.f+float(nt))/3.f; f[29]=log(1.f+float(pair))/2.f; f[30]=pair/(np+.5f); f[31]=log(1.f+float(np))/3.f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        f[lane]=max(-5.f,min(5.f,f[lane]));
        simdgroup_barrier(mem_flags::mem_threadgroup);
        first[k][lane]=tree_silu(tree_dot(f,w+32*lane,32,w[1024+lane]));
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane<16) hidden[k][lane]=tree_silu(tree_dot(first[k],w+1056+32*lane,32,w[1568+lane]));
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (!lane) head[k]=4*f[0]+tree_dot(hidden[k],w+1584,16,w[1600]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid<16) {
            float sum=0,hi=-INFINITY;
            for (int j=0;j<16;++j) {sum+=hidden[j][tid];hi=max(hi,hidden[j][tid]);}
            pool[tid]=sum/16.f;pool[16+tid]=hi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!tid) {
            head[16]=tree_dot(pool,w+1601,32,w[1633]);
            if (span>=3) {
                // Same bounded prior as the CUDA selector. Only existing
                // top-16 candidates are eligible. Muse verifies every edge.
                for (int j=0;j<16;j++) if (ids[16*d+j]==next_token) {
                    head[j]+=min(2.f,.5f*float(span-2));
                    break;
                }
            }
            float hi=-INFINITY, den=0;
            for (int j=0;j<17;++j) hi=max(hi,head[j]);
            for (int j=0;j<17;++j) den+=exp(head[j]-hi);
            for (int j=0;j<16;++j) front[16*step+j]=mass+(head[j]-hi-log(den));
            int best=0;
            for (int j=1;j<16*(step+1);++j) if (front[j]>front[best]) best=j;
            mass=front[best]; front[best]=-INFINITY;
            int p=best/16;
            par=step+1;parents[par]=p;choice[par]=best%16;depth[par]=depth[p]+1;
            out->parents[par]=char(p);out->tokens[par]=ids[depth[p]*16+choice[par]];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Mirror poly_norm's 1024-thread reduction for the 6656-wide residual.
// Round the weighted activation before the add, just as a separate kernel does.
inline float muse_post_sum(float v,threadgroup float* part,uint tid) {
    for(uint k=16;k;k>>=1) v+=simd_shuffle_xor(v,k);
    if (!(tid&31)) part[tid>>5]=v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum=0;
    for(uint i=0;i<32;i++) sum+=part[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sum;
}
kernel void muse_post(constant Args& a [[buffer(0)]],uint row [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint width=6656;
    threadgroup float part[32];
    device const float* x=static_cast<device const float*>(a.p[0])+row*width;
    device const float* w=static_cast<device const float*>(a.p[1]);
    device float* r=static_cast<device float*>(a.p[2])+row*width;
    float ss=0;
    for(uint i=tid;i<width;i+=1024) ss+=x[i]*x[i];
    float inv=rsqrt(muse_post_sum(ss,part,tid)/float(width)+a.scale);
    float rr=0;
    for(uint i=tid;i<width;i+=1024) {
        float branch=(x[i]*inv)*w[i];
        float value=r[i]+branch;
        r[i]=value;
        rr+=value*value;
    }
    if (a.p[3]) {
        device const float* pre=static_cast<device const float*>(a.p[3]);
        device float* out=static_cast<device float*>(a.p[4])+row*width;
        float norm=rsqrt(muse_post_sum(rr,part,tid)/float(width)+a.eps);
        for(uint i=tid;i<width;i+=1024) out[i]=r[i]*norm*pre[i];
    }
}
