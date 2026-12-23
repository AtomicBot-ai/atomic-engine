#include <metal_stdlib>
using namespace metal;

// Nano is a single sequence. One group for each time-dependent row
// keeps its state in registers across the entire prompt tile.
struct Args {
    device void* p[8];
    int n, pos;
    float scale;
    uint paths;
};
#define KERNEL(name) kernel void name(constant Args& a [[buffer(0)]], uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]])
#define F(i) ((device float*)a.p[i])
#define I(i) ((device int*)a.p[i])
constant int D=3072, Inner=1536, Channels=16896, Experts=512, Top=10, Latent=768;
inline float sigmoid(float v) { return 1.f/(1.f+exp(-v)); }

KERNEL(nano_start) {
    int i=g.x*256+t;
    device const char* block=(device const char*)a.p[0]+(g.y*(D/32)+i/32)*34;
    float v=float(*(device const half*)block)*float(block[2+i%32]);
    if (a.n) { F(1)[g.y*D+i]=v; return; }
    device float* s=F(1)+g.y*3*D+i;
    s[0]=s[D]=s[2*D]=v;
}

// One SIMD group per row. All lanes finish reading before any in-place write.
KERNEL(nano_read) {
    device float* s=F(0)+g.x*3*D;
    device float* x=F(3)+g.x*D;
    float sum=0;
    for (int i=t;i<D;i+=32) {
        float v=s[i]*F(1)[0]+s[D+i]*F(1)[1]+s[2*D+i]*F(1)[2];
        x[i]=v;
        sum+=v*v;
    }
    float inv=rsqrt(simd_sum(sum)/D+1e-5f);
    for (int i=t;i<D;i+=32) x[i]*=inv*F(2)[i];
}

KERNEL(nano_write) {
    int i=g.x*256+t;
    device float* s=F(0)+g.y*3*D+i;
    float x=s[0],y=s[D],z=s[2*D];
    float u=F(3)[g.y*D+i]+(a.p[4]?F(4)[g.y*D+i]:0.f);
    for (int j=0;j<3;++j) {
        device const half* m=(device const half*)a.p[1]+3*j;
        s[j*D]=x*float(m[0])+y*float(m[1])+z*float(m[2])+u*F(2)[j];
    }
}

// A zero path table is a linear batch. Tree bits name physical rows in
// ancestor order. The prompt before pos is shared by every branch.
inline uint nano_path(uint paths, uint row) {
    return paths ? (paths >> (5u*row)) & 31u : 0u;
}
inline int nano_parent(uint paths, uint row) {
    return 31-int(clz(nano_path(paths,row) ^ (1u<<row)));
}
inline int nano_slot(int j, int pos, uint path) {
    if (!path || j<pos) return j;
    for (int i=pos;i<j;++i) path&=path-1;
    return pos+int(ctz(path));
}

KERNEL(nano_conv) {
    int i=g.x*256+t;
    int start=i<D?0:i<4*D?D:4*D;
    int width=i<D?D:i<4*D?3*D:3*Inner;
    device float* src=F(0)+start*a.n+i-start;
    device float* h=F(1)+3*i;
    device float* w=F(2)+4*i;
    float x=h[0],y=h[1],z=h[2];
    for (int j=0;j<a.n;++j) {
        if (a.paths && j>1) {
            int parent=nano_parent(a.paths,j);
            if (parent!=j-1) {
                device float* saved=F(4)+(parent*Channels+i)*3;
                x=saved[0]; y=saved[1]; z=saved[2];
            }
        }
        float v=src[j*width];
        float f=x*w[0]+y*w[1]+z*w[2]+v*w[3];
        x=y; y=z; z=v;
        if (a.p[4] && j+1<a.n) {
            device float* save=F(4)+(j*Channels+i)*3;
            save[0]=x; save[1]=y; save[2]=z;
        }
        F(3)[j*Channels+i]=f*sigmoid(f);
    }
    h[0]=x; h[1]=y; h[2]=z;
}

KERNEL(nano_keys) {
    device float4* p=(device float4*)(F(0)+g.y*Channels+g.x*128)+t;
    float4 v=*p;
    *p=v*rsqrt(simd_sum(dot(v,v))+1e-6f);
}

KERNEL(nano_delta) {
    int h=g.x/64;
    device float4* state=(device float4*)a.p[0]+g.x*32+t;
    float4 s=*state;
    for (int j=0;j<a.n;++j) {
        if (a.paths && j>1) {
            int parent=nano_parent(a.paths,j);
            if (parent!=j-1) s=((device float4*)a.p[7])[(parent*Inner+g.x)*32+t];
        }
        device float* row=F(1)+j*Channels;
        device float4* q=(device float4*)(row+h*128)+t;
        float z=F(2)[j*24+h]+F(5)[h];
        // Metal has no log1p. Avoid losing a small negative-tail decay
        // when adding the exponential to one rounds back to one.
        float e=exp(-abs(z));
        float softplus=max(z,0.f)+(e<0.001f?e*(1.f-0.5f*e):log(1.f+e));
        s*=exp(F(4)[h]*softplus);
        for (int k=0;k<3;++k) {
            float4 key=q[(1+k)*D/4];
            float residual=row[4*D+k*Inner+g.x]-simd_sum(dot(s,key));
            s+=key*(residual*sigmoid(F(3)[j*72+k*24+h]));
        }
        if (a.p[7] && j+1<a.n) ((device float4*)a.p[7])[(j*Inner+g.x)*32+t]=s;
        float out=simd_sum(dot(s,*q))*rsqrt(128.f);
        if (!t) {
            device float* gate=F(6)+j*Inner+g.x;
            float v=*gate;
            *gate=out*(v*sigmoid(v));
        }
    }
    *state=s;
}

KERNEL(nano_groups) {
    int i=g.x*32+t;
    device float2* p=(device float2*)a.p[0]+g.y*(Inner/2)+i;
    float2 v=*p;
    *p=v*rsqrt(simd_sum(dot(v,v))/64+1e-5f)*((device float2*)a.p[1])[i];
}

KERNEL(nano_index_norm) {
    device float* x=F(0)+g.x*a.n;
    float sum=0;
    for (int i=t;i<a.n;i+=32) sum+=x[i];
    float mean=simd_sum(sum)/a.n;
    sum=0;
    for (int i=t;i<a.n;i+=32) { float v=x[i]-mean; sum+=v*v; }
    float inv=rsqrt(simd_sum(sum)/a.n+1e-6f);
    for (int i=t;i<a.n;i+=32) F(3)[g.x*a.n+i]=(x[i]-mean)*inv*F(1)[i]+F(2)[i];
}

// Shared K/V head, no rotary embedding. Sparse rows carry physical positions.
KERNEL(nano_mqa) {
    threadgroup float score[2048], reduce[8];
    uint path=nano_path(a.paths,g.y);
    int count=min(2048,a.pos+(path ? int(popcount(path)) : int(g.y)+1)), lane=t%32;
    int base=g.y*4096+g.x*256;
    device int* selected=a.p[4]?I(4)+g.y*2048:nullptr;
    float peak=-INFINITY;
    for (int j=t/32;j<count;j+=8) {
        ulong k=ulong(selected?selected[j]:nano_slot(j,a.pos,path))*256;
        float dotq=0;
        for (int i=lane;i<256;i+=32) dotq+=F(0)[base+i]*F(1)[k+i];
        float v=simd_sum(dotq)/16.f;
        if (!lane) score[j]=v;
        peak=max(peak,v);
    }
    if (!lane) reduce[t/32]=peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak=simd_max(reduce[lane%8]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum=0;
    for (int j=t;j<count;j+=256) {
        score[j]=exp(score[j]-peak);
        sum+=score[j];
    }
    sum=simd_sum(sum);
    if (!lane) reduce[t/32]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float denom=simd_sum(lane<8?reduce[lane]:0.f);
    float out=0;
    for (int j=0;j<count;++j) out+=score[j]*F(2)[ulong(selected?selected[j]:nano_slot(j,a.pos,path))*256+t];
    F(3)[base+t]=out/denom;
}

KERNEL(nano_act) {
    device float* p=F(0)+g.x*256+t;
    float v=max(0.f,16.f*tanh(*p/16.f));
    *p=v*v;
}

KERNEL(nano_route) {
    float v=0;
    for (int i=t;i<D;i+=32) v+=F(0)[g.y*D+i]*F(1)[g.x*D+i];
    float p=sigmoid(simd_sum(v));
    if (!t) F(2)[g.y*Experts+g.x]=p;
}

// Bias affects rank only. Resolve ties by the lowest expert ID.
KERNEL(nano_top) {
    device float* probs=F(0)+g.x*Experts;
    float rank[16], weights[Top], sum=0;
    for (int i=0;i<16;++i) {
        float v=probs[32*i+t]+F(1)[32*i+t];
        if (!isfinite(v)) atomic_store_explicit((device atomic_uint*)a.p[4],1u,memory_order_relaxed);
        rank[i]=isfinite(v)?v:0.f;
    }
    for (int j=0;j<Top;++j) {
        int id=t;
        float best=rank[0];
        for (int i=1;i<16;++i) if (rank[i]>best) { best=rank[i]; id=32*i+t; }
        float mx=simd_max(best);
        int chosen=simd_min(best==mx?id:INT_MAX);
        if (chosen%32==int(t)) rank[chosen/32]=-INFINITY;
        if (!t) I(2)[g.x*Top+j]=chosen;
        weights[j]=probs[chosen];
        sum+=weights[j];
    }
    if (!t) for (int j=0;j<Top;++j) F(3)[g.x*Top+j]=weights[j]*a.scale/max(sum,6.103515625e-5f);
}

KERNEL(nano_combine) {
    device float* out=F(3)+g.x*Latent;
    float sum=0;
    for (int i=t;i<Latent;i+=32) {
        float v=0;
        for (int j=0;j<Top;++j) v+=F(1)[g.x*Top+j]*F(0)[(g.x*Top+j)*Latent+i];
        out[i]=v;
        sum+=v*v;
    }
    float inv=rsqrt(simd_sum(sum)/Latent+1e-5f);
    for (int i=t;i<Latent;i+=32) out[i]*=inv*F(2)[i];
}

// Interleave normalized block readouts by token for TensorFold's FC input.
KERNEL(nano_capture) {
    int i=g.x*256+t;
    F(1)[(g.y*a.pos+a.n)*D+i]=F(0)[g.y*D+i];
}
// Q4_0 weights and Q8_1 inputs. Two SIMD groups share a tile of all
// sixteen draft positions. Accumulate unscaled products as exact integers
// in FP32 before applying each pair of block scales.
KERNEL(nano_dproject16) {
    threadgroup half x[16][32];
    threadgroup float dx[16];
    uint lane=t%32;
    // Coordinates of this lane's pair in an Apple 8 by 8 matrix.
    uint row=(lane/16)*4+(lane/2)%4, col=((lane/8)%2)*4+(lane%2)*2;
    uint out=g.x*16+(t/32)*8+row;
    device const uchar* w=(device const uchar*)a.p[0]+out*a.n*18;
    device const uchar* src=(device const uchar*)a.p[1]+(t/4)*a.n*36;
    float2 acc[2]={};
    for (int k=0;k<a.n;++k) {
        uint off=t%4*8;
        device const char4* input=(device const char4*)(src+k*36+4+off);
        threadgroup half4* dest=(threadgroup half4*)&x[t/4][off];
        dest[0]=half4(input[0]);
        dest[1]=half4(input[1]);
        if (!off) dx[t/4]=float(*(device const half*)(src+k*36));
        device const uchar* block=w+k*18;
        float dw=float(*(device const half*)block);
        uchar2 lo=*(device const uchar2*)(block+2+col);
        uchar2 hi=*(device const uchar2*)(block+10+col);
        simdgroup_half8x8 weights[4];
        for (int i=0;i<4;++i) {
            uchar2 raw=i%2 ? hi : lo;
            half2 q=half2(i<2 ? (raw & uchar(15)) : (raw >> uchar(4)))-half(8);
            weights[i].thread_elements()[0]=q.x;
            weights[i].thread_elements()[1]=q.y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r=0;r<2;++r) {
            simdgroup_float8x8 dot=make_filled_simdgroup_matrix<float,8,8>(0.f);
            for (int i=0;i<4;++i) {
                simdgroup_half8x8 input_tile;
                simdgroup_load(input_tile,&x[r*8][i*8],32,ulong2(0,0),true);
                simdgroup_multiply_accumulate(dot,weights[i],input_tile,dot);
            }
            float2 scale=dw*float2(dx[r*8+col],dx[r*8+col+1]);
            acc[r]+=scale*float2(dot.thread_elements()[0],dot.thread_elements()[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int r=0;r<2;++r) {
        F(2)[(r*8+col)*a.pos+out]=acc[r].x;
        F(2)[(r*8+col+1)*a.pos+out]=acc[r].y;
    }
}

KERNEL(nano_dnorm) {
    device float* row=F(0)+g.x*D;
    float sum=0;
    for (int i=t;i<D;i+=32) sum+=row[i]*row[i];
    float inv=rsqrt(simd_sum(sum)/D+1e-6f);
    for (int i=t;i<D;i+=32) F(2)[g.x*D+i]=row[i]*inv*F(1)[i];
}
KERNEL(nano_dconv) {
    int i=g.x*256+t;
    float sum=0;
    for (int k=0;k<4 && k<=int(g.y);++k) {
        int f=a.n*4+k;
        float w=F(2)[f*D+i]+F(1)[g.y*1536+f*(D/16)+i/16];
        sum+=w*F(0)[(g.y-k)*D+i];
    }
    F(3)[g.y*D+i]=sum+(a.n?F(3)[g.y*D+i]:0.f);
}
KERNEL(nano_prepare) {
    device float* row=F(0)+(g.y*abs(a.n)+g.x)*128;
    float4 v=*((device float4*)row+t);
    float inv=rsqrt(simd_sum(dot(v,v))/128+1e-6f);
    float2 v0=*((device float2*)row+t)*inv*((device float2*)a.p[1])[t];
    float2 v1=*((device float2*)row+t+32)*inv*((device float2*)a.p[1])[t+32];
    if (a.n>0) {
        float2 theta=float(a.pos+g.y)*pow(float2(10000.f),-float2(t*2,t*2+1)/64.f);
        float2 c=cos(theta),s=sin(theta);
        float2 old=v0;
        v0=v0*c-v1*s;
        v1=v1*c+old*s;
    }
    simdgroup_barrier(mem_flags::mem_device);
    ((device float2*)row)[t]=v0;
    ((device float2*)row)[t+32]=v1;
}

// Split the history across eight SIMD groups per query. Combine their
// online softmax states with a shared maximum, including across ring wrap.
KERNEL(nano_dattn) {
    constexpr int parts=8;
    threadgroup float4 sums[parts*32];
    threadgroup float2 stats[parts];
    int lane=t%32, part=t/32;
    // A query sees the entire draft block, but its left edge advances
    // with its own absolute position, even inside a single block.
    int start=max(0,a.pos-16+int(g.y)+1-a.n);
    int offset=g.y*D+g.x*128;
    float4 q=((device float4*)(F(0)+offset))[lane];
    float peak=-INFINITY,total=0;
    float4 acc=0;
    for (int j=start+part;j<a.pos;j+=parts) {
        ulong k=ulong(j%(a.n+16))*1024+(g.x/3)*128;
        float v=simd_sum(dot(q,((device float4*)(F(1)+k))[lane]))*rsqrt(128.f);
        float mx=max(peak,v),weight=exp(v-mx),old=exp(peak-mx);
        acc=acc*old+weight*((device float4*)(F(2)+k))[lane];
        total=total*old+weight;
        peak=mx;
    }
    sums[t]=acc;
    if (!lane) stats[part]=float2(peak,total);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part) return;
    for (int i=1;i<parts;++i) peak=max(peak,stats[i].x);
    acc=0;
    total=0;
    for (int i=0;i<parts;++i) {
        float weight=exp(stats[i].x-peak);
        acc+=weight*sums[i*32+lane];
        total+=weight*stats[i].y;
    }
    ((device float4*)(F(3)+offset))[lane]=acc/total;
}
KERNEL(nano_swiglu) {
    int i=g.x*256+t;
    float v=F(0)[i];
    F(0)[i]=v*sigmoid(v)*F(1)[i];
}

// Four index heads per position. Pack eight positions in a SIMD group
// while keeping each head's serial 128-element FMA order.
KERNEL(nano_index) {
    uint path=nano_path(a.paths,g.y);
    int len=a.pos+(path ? int(popcount(path)) : int(g.y)+1);
    int j=g.x*8+t/4, head=t%4;
    int slot=nano_slot(min(j,len-1),a.pos,path);
    device float4* q=(device float4*)F(0)+(g.y*4+head)*32;
    device float4* k=(device float4*)F(2)+ulong(slot)*32;
    float sum=0;
    for (int i=0;i<32;++i) {
        float4 x=q[i],y=k[i];
        sum=fma(x.x,y.x,sum);
        sum=fma(x.y,y.y,sum);
        sum=fma(x.z,y.z,sum);
        sum=fma(x.w,y.w,sum);
    }
    float v=max(sum,0.f)*F(1)[g.y*4+head]*a.scale;
    v+=simd_shuffle_xor(v,1);
    v+=simd_shuffle_xor(v,2);
    if (!head && j<len) F(3)[ulong(g.y)*a.n+j]=v;
}

// Find the 2048th highest score by radix selection. A stable prefix scan
// then emits the positions in causal order, keeping early indices on ties.
inline uint nano_order(float x) {
    uint bits=as_type<uint>(x==0.f?0.f:x);
    return bits^(bits>>31?0xffffffffu:0x80000000u);
}
inline uint nano_prefix(uint bit, uint t, threadgroup uint* sums) {
    uint base=simd_prefix_exclusive_sum(bit);
    uint size=simd_sum(bit);
    if (!(t%32)) sums[t/32]=size;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j=0;j<t/32;++j) base+=sums[j];
    return base;
}
KERNEL(nano_select) {
    uint path=nano_path(a.paths,g.x);
    int len=a.pos+(path ? int(popcount(path)) : int(g.x)+1);
    device int* out=I(1)+g.x*2048;
    if (len<=2048) {
        for (int i=t;i<len;i+=256) out[i]=nano_slot(i,a.pos,path);
        return;
    }
    device float* scores=F(0)+ulong(g.x)*a.n;
    threadgroup atomic_uint hist[256];
    threadgroup uint threshold,need,sums[2][8],used,ties;
    if (!t) { threshold=0; need=2048; used=0; ties=0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint mask=0;
    for (int shift=24;shift>=0;shift-=8) {
        atomic_store_explicit(hist+t,0u,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j=t;j<len;j+=256) {
            uint word=nano_order(scores[j]);
            if ((word&mask)==threshold)
                atomic_fetch_add_explicit(hist+((word>>shift)&255),1u,memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Find the bin containing the remaining rank in parallel.
        uint size=atomic_load_explicit(hist+255-t,memory_order_relaxed);
        uint before=nano_prefix(size,t,sums[0]);
        uint target=need;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (before<target && target<=before+size) {
            threshold|=(255u-t)<<shift;
            need=target-before;
        }
        mask|=255u<<shift;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int first=0;first<len;first+=256) {
        int j=first+t;
        uint word=j<len?nano_order(scores[j]):0;
        uint equal=j<len && word==threshold;
        uint rank=nano_prefix(equal,t,sums[0]);
        uint take=j<len && (word>threshold || (equal && ties+rank<need));
        uint index=nano_prefix(take,t,sums[1]);
        if (take) out[used+index]=nano_slot(j,a.pos,path);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t==255) { used+=index+take; ties+=rank+equal; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
