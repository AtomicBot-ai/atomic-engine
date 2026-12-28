// MUSETR02. The serialized FP32 tensors follow TreeTransformer.named_parameters().
// Seven pre-head states, two bidirectional blocks, four heads of width 24.
// The draft vocabulary logits are dead after Top-16 and provide all scratch space.
namespace strata::poly {
namespace muse_transformer {
constexpr int block0 = 641582, block_stride = 74784, final_norm = 791150;
constexpr int token_table = 794446, gate0 = 985886, gate2 = 995198, out_head = 999854, miss_head = 999903;
static_assert(block0 + 2 * block_stride == final_norm && miss_head + 97 == muse_transformer_params);

__device__ float clip(float x) { return fminf(5.f, fmaxf(-5.f, x)); }

// One warp per output. Normalize each input to RMS 1 as in training.
__global__ void project(const float* hidden, const float* w, float* x) {
    const int row = blockIdx.x, col = blockIdx.y * 8 + threadIdx.x / 32;
    float dot = 0, ss = 0;
    for (int j = threadIdx.x % 32; j < 6656; j += 32) {
        const float a = hidden[row*6656+j];
        ss = fmaf(a, a, ss);
        dot = fmaf(a, w[686+col*6656+j], dot);
    }
    dot = warp_sum(dot);
    ss = warp_sum(ss);
    if (!(threadIdx.x % 32))
        x[row*96+col] = dot * rsqrtf(fmaxf(ss,1.e-24f)/6656.f) + w[639662+col];
}

// All 96 channels of one row are in shared memory. Return only after all
// readers have finished so the caller can reuse the input storage.
__device__ void norm(const float* src, float* dst, const float* w) {
    __shared__ float mu, inv;
    const int i = threadIdx.x;
    if (i < 32) {
        float a = src[i], b = src[i+32], c = src[i+64];
        float m = warp_sum(a+b+c)/96.f;
        a -= m; b -= m; c -= m;
        float s = warp_sum(a*a+b*b+c*c);
        if (!i) { mu = m; inv = rsqrtf(s/96.f + 1.e-5f); }
    }
    __syncthreads();
    if (i < 96) dst[i] = (src[i]-mu)*inv*w[i]+w[96+i];
    __syncthreads();
}

__global__ void qkv(float* x, const float* logits, const float* w, int layer, float* all) {
    __shared__ float row[96], u[96], aux[16];
    const int r = blockIdx.x, i = threadIdx.x;
    x += r*96;
    logits += r*16;
    if (i < 96) row[i] = x[i];
    if (i < 16) aux[i] = fmaxf(-8.f, fminf(0.f, (logits[i]-logits[0])/6.f));
    __syncthreads();
    if (!layer) {
        norm(row,u,w+639758);
        if (i < 96) {
            row[i] = u[i]+w[r*96+i]+tree_dot(aux,w+639950+16*i,16,w[641486+i]);
            x[i] = row[i];
        }
        __syncthreads();
    }
    w += block0 + layer*block_stride;
    norm(row,u,w);
    all[r*288+i] = tree_dot(u,w+192+96*i,96,w[27840+i]);
}

__global__ void attention_ff(float* x, const float* all, const float* params, int layer, float* context) {
    const int r = blockIdx.x, i = threadIdx.x;
    const float* w = params+block0+layer*block_stride;
    __shared__ float prob[4][7], a[96], res[96], u[96], h[192];
    if (i < 28) {
        int head = i/7;
        prob[head][i%7] = tree_dot(all+r*288+head*24,all+(i%7)*288+96+head*24,24,0.f)*0.20412414523f;
    }
    __syncthreads();
    if (i < 96) {
        auto p = prob[i/24];
        float hi = -INFINITY, den = 0, val = 0;
        for (int k=0;k<7;k++) hi=fmaxf(hi,p[k]);
        for (int k=0;k<7;k++) {
            float e=expf(p[k]-hi);
            den+=e; val=fmaf(e,all[k*288+192+i],val);
        }
        a[i]=val/den;
    }
    __syncthreads();
    if (i < 96) res[i]=x[r*96+i]+tree_dot(a,w+28128+96*i,96,w[37344+i]);
    __syncthreads();
    norm(res,u,w+37440);
    h[i]=tree_silu(tree_dot(u,w+37632+96*i,96,w[56064+i]));
    __syncthreads();
    if (i < 96) {
        res[i]+=tree_dot(h,w+56256+192*i,192,w[74688+i]);
        x[r*96+i]=res[i];
    }
    __syncthreads();
    if (layer==1) {
        norm(res,u,params+final_norm);
        if (i < 32) context[r*32+i]=tree_dot(u,params+791342+96*i,96,params[794414+i]);
    }
}

// One block per reachable (position, previous candidate) pair. Cache all
// conditional probabilities before best-first expansion of the seven nodes.
__global__ void conditional(const int* ids, const float* logits, const float* edges, const float* w,
                            const float* context, int anchor, float* scores) {
    const int b=blockIdx.x, d=b ? 1+(b-1)/16 : 0;
    const int tid=threadIdx.x, k=tid/32, lane=tid%32;
    const int token=ids[d*16+k], parent=b ? ids[b-1] : anchor;
    const float *l=logits+16*d, *e=edges+16*b;
    __shared__ float f[16][96], first[16][96], h[16][48], pool[96], pred[17];
    float* v=f[k];
    if (!lane) {
        distribution(l,k,v);
        v[8]=token<256; v[9]=token>=200000; v[10]=log1pf(float(token))/12.f; v[11]=token==anchor;
        v[12]=v[13]=v[14]=v[15]=0;
        if (d<6) {
            const float* next=edges+16*(1+16*d);
            const float* row=next+16*k;
            float hi=-INFINITY, all=-INFINITY, base=-INFINITY;
            for (int j=0;j<16;j++) {
                hi=fmaxf(hi,row[j]);
                base=fmaxf(base,l[16+j]);
            }
            for (int j=0;j<256;j++) all=fmaxf(all,next[j]);
            float den=0, other=0, cross=0;
            for (int j=0;j<16;j++) {
                float p=expf((row[j]-hi)/1.5f), q=expf((l[16+j]-base)/1.5f);
                den+=p;other+=q;cross+=p*q;
            }
            v[12]=1.f/den; v[13]=top_gap(row); v[14]=(hi-all)/6.f; v[15]=cross/(den*other);
        }
        distribution(e,k,v+16);
        float maxdiff=-INFINITY, prev=-INFINITY;
        for (int j=0;j<16;j++) {
            maxdiff=fmaxf(maxdiff,e[j]-l[j]);
            if (d) prev=fmaxf(prev,l[j-16]);
        }
        v[24]=(e[k]-l[k])/8.f; v[25]=(e[k]-l[k]-maxdiff)/8.f;
        v[26]=d/6.f; v[27]=d==0; v[28]=b ? (logits[b-1]-prev)/6.f : 0.f;
        v[29]=parent==token; v[30]=parent<256; v[31]=d==6;
    }
    if (lane<16) {
        float a=w[token_table+(token%11965)*16+lane];
        v[32+lane]=a;
        v[48+lane]=a*w[token_table+(parent%11965)*16+lane];
    }
    v[64+lane]=context[d*32+lane];
    __syncwarp();
    v[lane]=clip(v[lane]);
    __syncwarp();
    for (int i=lane;i<96;i+=32)
        first[k][i]=tree_silu(tree_dot(v,w+gate0+i*96,96,w[995102+i]));
    __syncwarp();
    for (int i=lane;i<48;i+=32)
        h[k][i]=tree_silu(tree_dot(first[k],w+gate2+i*96,96,w[999806+i]));
    __syncwarp();
    if (!lane) pred[k]=4.f*v[16]+tree_dot(h[k],w+out_head,48,w[999902]);
    __syncthreads();
    if (tid<48) {
        float sum=0,hi=-INFINITY;
        for (int j=0;j<16;j++) {sum+=h[j][tid];hi=fmaxf(hi,h[j][tid]);}
        pool[tid]=sum/16.f; pool[48+tid]=hi;
    }
    __syncthreads();
    if (!tid) {
        pred[16]=tree_dot(pool,w+miss_head,96,w[999999])+w[673+2*d];
        const float inv=expf(-w[672+2*d]);
        float hi=-INFINITY,den=0;
        for (int j=0;j<17;j++) hi=fmaxf(hi,pred[j]);
        for (int j=0;j<17;j++) den+=expf((pred[j]-hi)*inv);
        for (int j=0;j<16;j++) scores[b*16+j]=(pred[j]-hi)*inv-logf(den);
    }
}

__global__ void choose(const int* ids, const float* scores, int anchor, MuseTreePicks* out) {
    __shared__ float front[112];
    __shared__ int depths[8], row;
    __shared__ float mass;
    const int t=threadIdx.x;
    if (!t) {
        depths[0]=0; row=0; mass=0;
        out->tokens[0]=anchor; out->parents[0]=-1;
    }
    __syncwarp();
    for (int step=0;step<7;step++) {
        if (t<16) front[16*step+t]=mass+scores[row*16+t];
        __syncwarp();
        if (!t) {
            int best=0;
            for (int i=1;i<(step+1)*16;i++) if (front[i]>front[best]) best=i;
            mass=front[best];front[best]=-INFINITY;
            int parent=best/16, col=depths[parent]*16+best%16;
            depths[step+1]=depths[parent]+1;
            out->tokens[step+1]=ids[col];
            out->parents[step+1]=int8_t(parent);
            row=1+col;
        }
        __syncwarp();
    }
}

void forward(const int* ids, const float* logits, const float* hidden, int anchor,
             float* edges, const float* w, MuseTreePicks* out, cudaStream_t st) {
    float *x=edges+97*16, *all=x+7*96, *context=all+7*288, *scores=context+7*32;
    project<<<dim3(7,12),256,0,st>>>(hidden,w,x);
    for (int layer=0;layer<2;layer++) {
        qkv<<<7,288,0,st>>>(x,logits,w,layer,all);
        attention_ff<<<7,192,0,st>>>(x,all,w,layer,context);
    }
    conditional<<<97,512,0,st>>>(ids,logits,edges,w,context,anchor,scores);
    choose<<<1,32,0,st>>>(ids,scores,anchor,out);
    launched("Muse transformer");
}
} // namespace muse_transformer

void muse_transformer_select(const int* ids, const float* logits, const float* gate,
                             const void* prev, const void* next, const float* hidden, int anchor,
                             float* scratch, const float* weights, MuseTreePicks* out, void* stream) {
    auto st=static_cast<cudaStream_t>(stream);
    tree_edges<<<97,512,0,st>>>(ids,logits,gate,static_cast<const unsigned char*>(prev),
        static_cast<const unsigned char*>(next),nullptr,scratch,anchor);
    muse_transformer::forward(ids,logits,hidden,anchor,scratch,weights,out,st);
}
} // namespace strata::poly
