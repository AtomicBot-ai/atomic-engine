// Muse 1.5, 32 query heads, two KV heads of width 128, FP16 KV. Only B=8.
#include "muse_tree.hpp"
namespace strata::poly {
namespace {
// Top-16 at seven depths, conditioned on the previous candidate. Blocks 1..96
// index the six previous sets of 16. The first step has only the anchor.
__global__ void tree_edges(const int* ids, const float* logits, const float* gate, const unsigned char* prev,
                           const unsigned char* next, const int* anchor, float* out, int token) {
    const int block = blockIdx.x, step = block ? 1 + (block-1)/16 : 0;
    const int parent = block ? ids[block-1] : (anchor ? *anchor : token);
    const int lane = threadIdx.x % 32, candidate = threadIdx.x / 32, k = 16*step + candidate;
    float sum = 0;
    for (int j=0; j<8; ++j) {
        const float u = code(prev,parent,j,lane) * gate[256*step + 32*j + lane];
        sum = fmaf(u,code(next,ids[k],j,lane),sum);
    }
    sum = warp_sum(sum);
    if (!lane) out[16*block + candidate] = logits[k] + sum;
}

__device__ float top_gap(const float* x) {
    float hi = -INFINITY, second = -INFINITY;
    for (int j=0; j<16; ++j) {
        second = fmaxf(second, fminf(hi,x[j]));
        hi = fmaxf(hi,x[j]);
    }
    return (hi-second)/6.f;
}
__device__ void distribution(const float* x, int k, float* f) {
    float hi = -INFINITY, mean = 0;
    for (int j=0;j<16;++j) {hi=fmaxf(hi,x[j]);mean+=x[j];}
    mean /= 16;
    float den=0, entropy=0, var=0;
    for (int j=0;j<16;++j) {
        den+=expf((x[j]-hi)/1.5f);
        var+=(x[j]-mean)*(x[j]-mean);
    }
    for (int j=0;j<16;++j) {
        float p=expf((x[j]-hi)/1.5f)/den;
        entropy-=p*logf(fmaxf(p,1e-12f));
    }
    f[0]=(x[k]-hi)/6.f; f[1]=x[k]==hi; f[2]=expf((x[k]-hi)/1.5f)/den; f[3]=entropy;
    f[4]=top_gap(x); f[5]=(hi-44.f)/10.f; f[6]=(x[k]-mean)/7.f; f[7]=sqrtf(var/15.f)/6.f;
}
__device__ float tree_dot(const float* x,const float* w,int n,float b) {
    for (int j=0;j<n;++j) b=fmaf(x[j],w[j],b);
    return b;
}
__device__ float tree_silu(float x) {return x/(1.f+expf(-x));}

// One warp per candidate. Match against the input only, never future
// output. The suffix is the emitted answer followed by this node's path.
// Resolve ties in favour of the last occurrence in the prompt.
__device__ int prompt_features(const int* prompt, int pn, const int* suffix, int length,
                               int token, int lane, float* f) {
    int nt = 0, pairs = 0, span = 0, best = 0;
    for (int j = lane; j < pn; j += 32) {
        const int id = prompt[j];
        nt += id == token;
        if (!j || prompt[j-1] != suffix[0]) continue;
        int count = 1;
        while (count < length && count < j && prompt[j-1-count] == suffix[count]) ++count;
        best = max(best, (count << 12) | j);
        if (id == token) {
            ++pairs;
            span = max(span, count);
        }
    }
    for (int off = 16; off; off >>= 1) {
        nt += __shfl_down_sync(0xffffffffu, nt, off);
        pairs += __shfl_down_sync(0xffffffffu, pairs, off);
        span = max(span, __shfl_down_sync(0xffffffffu, span, off));
        best = max(best, __shfl_down_sync(0xffffffffu, best, off));
    }
    if (!lane) {
        f[0] = log1pf(float(nt))/3.f;
        f[1] = log1pf(float(pairs))/2.f;
        f[2] = log1pf(float(span));
        f[3] = best && prompt[best & 4095] == token ? log1pf(float(best >> 12)) : 0.f;
    }
    return best;
}

// One warp per candidate. The fixed frontier includes all children of already
// selected nodes. Output is topologically ordered, then canonicalized on host.
template<bool Prompt, int W=32, int H=16, bool Repeat=false>
__global__ void __launch_bounds__(512) tree_mlp(const int* ids,const float* logits,float* edges,const float* w,
                         const int* hist,int n,int pn,MuseTreePicks* out) {
    constexpr int stride = Prompt ? 17 : 16;
    __shared__ int suffix[16], extra[7];
    __shared__ float add[16][4];
    constexpr bool Value = W != 32;
    static_assert(!Value || (!Prompt && H<=512));
    __shared__ float input[16][32],first[16][W],hidden[16][16],head[17],pool[2*H],front[7*stride],mass;
    __shared__ float bonus[16],priority[7*stride];
    __shared__ int depth[8],choice[8],par;
    const int tid=threadIdx.x, k=tid/32, lane=tid%32;
    if (!tid) {
        out->matches=out->extras=out->selected=0;
        depth[0]=0;choice[0]=0;mass=0;par=0;
        out->parents[0]=-1;out->tokens[0]=hist[n-1];
    }
    __syncthreads();
    for (int step=0;step<7;++step) {
        // The draft has no transition logits for an outside parent. It
        // is a leaf. Keep all threads on the same synchronization path.
        const bool leaf = Prompt && choice[par]==16;
        const int d=depth[par], cp=leaf ? 0 : choice[par];
        const int* prompt = hist-pn;
        int match = 0;
        if constexpr (Prompt || Repeat) {
            if (!tid) {
                int node = par;
                for (int j=0;j<d;++j) {
                    suffix[j]=out->tokens[node];
                    node=out->parents[node];
                }
                for (int j=d;j<16 && j<d+n;++j) suffix[j]=hist[n-1-(j-d)];
            }
            __syncthreads();
            if constexpr (Repeat) {
                // Search only committed answer tokens, including the anchor.
                // The proposed path participates in the suffix, never in the corpus.
                const int size=min(n,muse_prompt_limit);
                match=prompt_features(hist+n-size,size,suffix,min(16,d+n),ids[16*d+k],lane,add[k]);
            } else match=prompt_features(prompt,pn,suffix,min(16,d+n),ids[16*d+k],lane,add[k]);
        }
        const float* u=logits+16*d;
        const float* s=edges+(d ? 16*(1+16*(d-1)+cp) : 0);
        const int token=ids[16*d+k], parent=d ? ids[16*(d-1)+cp] : hist[n-1];
        float* f=input[k];
        int nt=0,np=0,pair=0;
        for (int j=lane;j<n;j+=32) {
            nt+=hist[j]==token;
            np+=hist[j]==parent;
            pair+=j>0 && hist[j-1]==parent && hist[j]==token;
        }
        nt=int(warp_sum(float(nt)));np=int(warp_sum(float(np)));pair=int(warp_sum(float(pair)));
        if (!lane) {
            distribution(s,k,f);distribution(u,k,f+8);
            float maxdiff=-INFINITY, previous=-INFINITY;
            for (int j=0;j<16;++j) {
                maxdiff=fmaxf(maxdiff,s[j]-u[j]);
                if (d) previous=fmaxf(previous,u[j-16]);
            }
            f[16]=(s[k]-u[k])/8.f; f[17]=(s[k]-u[k]-maxdiff)/8.f;
            f[18]=d/6.f; f[19]=d==0; f[20]=d ? (u[cp-16]-previous)/6.f : 0.f;
            f[21]=d<6 ? top_gap(u+16) : 0.f;
            f[22]=token==parent; f[23]=token==hist[n-1]; f[24]=token>=200000; f[25]=token<256;
            f[26]=log1pf(float(token))/12.f; f[27]=parent<256;
            f[28]=log1pf(float(nt))/3.f; f[29]=log1pf(float(pair))/2.f; f[30]=pair/(np+.5f); f[31]=log1pf(float(np))/3.f;
        }
        __syncwarp();
        f[lane]=fmaxf(-5.f,fminf(5.f,f[lane]));
        __syncwarp();
        if constexpr (Value) {
            // [in,out] matrices keep consecutive output channels in one transaction.
            // Reuse draft logits after the edge table. Neither model needs these rows now.
            float* h=edges+97*16;
            const float* a=w+4;
            const float* b=a+33*W;
            const float* c=b+(W+1)*H;
            const float* miss=c+3*(H+1);
            #pragma unroll 1
            for (int j=lane;j<W;j+=32) {
                float z=a[32*W+j];
                for (int i=0;i<32;++i) z=fmaf(f[i],a[i*W+j],z);
                first[k][j]=tree_silu(z);
            }
            __syncwarp();
            #pragma unroll 1
            for (int j=lane;j<H;j+=32) {
                float z=b[W*H+j];
                #pragma unroll 8
                for (int i=0;i<W;++i) z=fmaf(first[k][i],b[i*H+j],z);
                h[k*H+j]=tree_silu(z);
            }
            __syncthreads();
            float pred[3]={};
            for (int i=lane;i<H;i+=32)
                for (int j=0;j<3;++j) pred[j]=fmaf(h[k*H+i],c[j*H+i],pred[j]);
            for (int j=0;j<3;++j) pred[j]=warp_sum(pred[j])+c[3*H+j];
            if (!lane) {
                head[k]=4*f[0]+pred[0];
                bonus[k]=log1pf(w[2]/(1.f+expf(-pred[1])) + w[3]/(1.f+expf(-pred[2])));
            }
            if (tid<H) {
                float sum=0,hi=-INFINITY;
                for (int j=0;j<16;++j) {sum+=h[j*H+tid];hi=fmaxf(hi,h[j*H+tid]);}
                pool[tid]=sum/16.f;pool[H+tid]=hi;
            }
            __syncthreads();
            if (!k) {
                float z=0;
                for (int j=lane;j<2*H;j+=32) z=fmaf(pool[j],miss[j],z);
                z=warp_sum(z);
                if (!lane) head[16]=z+miss[2*H];
            }
        } else {
            float stem=tree_dot(f,w+32*lane,32,w[1024+lane]);
            if constexpr (Prompt) stem=tree_dot(add[k],w+muse_tree_params+4*lane,4,stem);
            first[k][lane]=tree_silu(stem);
            __syncwarp();
            if (lane<16) hidden[k][lane]=tree_silu(tree_dot(first[k],w+1056+32*lane,32,w[1568+lane]));
            __syncwarp();
            if (!lane) head[k]=4*f[0]+tree_dot(hidden[k],w+1584,16,w[1600]);
            __syncthreads();
            if (tid<16) {
                float sum=0,hi=-INFINITY;
                for (int j=0;j<16;++j) {sum+=hidden[j][tid];hi=fmaxf(hi,hidden[j][tid]);}
                pool[tid]=sum/16.f;pool[16+tid]=hi;
            }
            __syncthreads();
            if (!tid) head[16]=tree_dot(pool,w+1601,32,w[1633]);
        }
        if (!tid) {
            if constexpr (Repeat) {
                const int span=match>>12;
                if (span>=3) {
                    const int id=hist[n-min(n,muse_prompt_limit)+(match & 4095)];
                    for (int j=0;j<16;++j) if (ids[d*16+j]==id) {
                        // Bounded logit prior. The target still verifies every edge.
                        head[j]+=fminf(2.f, .5f*float(span-2));
                        ++out->matches;
                        break;
                    }
                }
            }
            float hi=-INFINITY, den=0;
            for (int j=0;j<17;++j) hi=fmaxf(hi,head[j]);
            for (int j=0;j<17;++j) den+=expf(head[j]-hi);
            for (int j=0;j<16;++j) front[stride*step+j]=leaf ? -INFINITY : mass+(head[j]-hi-logf(den));
            if constexpr (Prompt) {
                // Allocate a fraction of the existing miss probability to one
                // copy candidate. Never evict a Top-16 child or add a duplicate.
                front[stride*step+16]=-INFINITY;
                const int span=match>>12;
                if (!leaf && span>=2) {
                    ++out->matches;
                    const int id=prompt[match & 4095];
                    bool present=false;
                    for (int j=0;j<16;++j) present |= ids[d*16+j]==id;
                    if (!present) {
                        ++out->extras;
                        extra[step]=id;
                        const float z=w[muse_prompt_params-2]+w[muse_prompt_params-1]*log1pf(float(span));
                        front[stride*step+16]=mass+(head[16]-hi-logf(den))-log1pf(expf(-z));
                    }
                }
            }
            // Bonuses change expansion order only. Propagate the unmodified path probability.
            float* rank=front;
            if constexpr (Value) {
                for (int j=0;j<16;++j) priority[step*16+j]=front[step*16+j]+bonus[j];
                rank=priority;
            }
            int best=0;
            for (int j=1;j<stride*(step+1);++j) if (rank[j]>rank[best]) best=j;
            mass=front[best]; rank[best]=-INFINITY;
            int p=best/stride;
            par=step+1;choice[par]=best%stride;depth[par]=depth[p]+1;
            out->parents[par]=int8_t(p);
            if (Prompt && choice[par]==16) {
                out->tokens[par]=extra[p];
                ++out->selected;
            } else out->tokens[par]=ids[depth[p]*16+choice[par]];
        }
        __syncthreads();
    }
}
} // namespace
void muse_value_select(const int* ids,const float* logits,const float* gate,const void* prev,const void* next,
                       float* edges,const float* w,const int* hist,int n,int width,MuseTreePicks* out,void* stream) {
    auto st=static_cast<cudaStream_t>(stream);
    tree_edges<<<97,512,0,st>>>(ids,logits,gate,static_cast<const unsigned char*>(prev),
        static_cast<const unsigned char*>(next),hist+n-1,edges,0);
    if (width==128) tree_mlp<false,128,88><<<1,512,0,st>>>(ids,logits,edges,w,hist,n,0,out);
    else if (width==224) tree_mlp<false,224,248><<<1,512,0,st>>>(ids,logits,edges,w,hist,n,0,out);
    else tree_mlp<false,480,496><<<1,512,0,st>>>(ids,logits,edges,w,hist,n,0,out);
    launched("Muse value selector");
}
void muse_tree_select(const int* ids,const float* logits,const float* gate,const void* prev,const void* next,
                      float* edges,const float* w,const int* hist,int n,int pn,bool repeat,MuseTreePicks* out,void* stream) {
    auto st=static_cast<cudaStream_t>(stream);
    tree_edges<<<97,512,0,st>>>(ids,logits,gate,static_cast<const unsigned char*>(prev),
        static_cast<const unsigned char*>(next),hist+n-1,edges,0);
    if (repeat) tree_mlp<false,32,16,true><<<1,512,0,st>>>(ids,logits,edges,w,hist,n,0,out);
    else if (pn) tree_mlp<true><<<1,512,0,st>>>(ids,logits,edges,w,hist,n,pn,out);
    else tree_mlp<false><<<1,512,0,st>>>(ids,logits,edges,w,hist,n,0,out);
    launched("Muse tree selector");
}

void muse_tree_norm(const float* x,const float* w,float* y,int heads,int rot,float theta,int64_t pos,
                    float eps,const PolyTreeSpec& tree,void* stream) {
    unsigned depths=0;
    for (int j=0;j<tree.n;++j) depths |= unsigned(tree.depth[j]) << (j*4);
    head_kernel<<<int(tree.n)*heads,32,0,static_cast<cudaStream_t>(stream)>>>(x,w,y,128,heads,rot,theta,pos,eps,depths);
    launched("Muse tree RoPE");
}
namespace {
// Use the logical column along the root-to-query path for every reduction.
// Merely zeroing sibling scores changes the reduction order of the accepted path.
__device__ int tree_slot(const PolyTreeSpec& tree,int node,int pos,int logical,int ring) {
    int physical=logical<pos ? logical : pos+tree.anc[node][logical-pos];
    return ring ? physical%ring : physical;
}
// Four queries share a prefix key. Preserve the dot and warp reduction
// order; leave each branch's path and the entire softmax in tree_scores.
template<bool sliding = false, bool dynamic = false>
__global__ void tree_prefix4(const float* q,const half* keys,float* scores,int count,int stride,float scale,
                             int start=0,int ring=0,unsigned depths=0,const MuseGraphStep* step=nullptr) {
    if constexpr (dynamic) {
        count=sliding ? step->local_count : step->pos;
        if (blockIdx.y*64>=count) return;
        stride=sliding ? step->local_stride : step->pos+8;
        if constexpr (sliding) {
            start=step->local_start;
            depths=step->dropped;
        }
    }
    const int lane=threadIdx.x%32,warp=threadIdx.x/32,h=blockIdx.x;
    const int node=blockIdx.z*4,first=blockIdx.y*64;
    float4 query[4];
    #pragma unroll
    for(int i=0;i<4;++i)
        query[i]=reinterpret_cast<const float4*>(q)[((node+i)*32+h)*32+lane];
    // A bounded grid covers an arbitrary prefix in 64-key tiles. Every
    // final tile stops at this launch's actual prefix, including after reset.
    for (int tile=first;tile<count;tile+=gridDim.y*64)
    for(int j=tile+warp;j<min(tile+64,count);j+=8) {
        int slot=j;
        if constexpr (sliding) {
            slot+=start;
            if(slot>=ring) slot-=ring;
        }
        const half2* x=reinterpret_cast<const half2*>(keys+slot*256+(h/16)*128+4*lane);
        const float2 a=__half22float2(x[0]),b=__half22float2(x[1]);
        #pragma unroll
        for(int i=0;i<4;++i) {
            float v=0;
            v+=query[i].x*a.x;v+=query[i].y*a.y;
            v+=query[i].z*b.x;v+=query[i].w*b.y;
            v=warp_sum(v);
            // j starts at the root's first key. A deeper path drops one
            // additional old key per ancestor, shifting its softmax row.
            const int col=sliding ? j-int((depths>>(4*(node+i)))&15u) : j;
            if(!lane && col>=0) scores[((node+i)*32+h)*stride+col]=v*scale;
        }
    }
}
__device__ const PolyTreeSpec& graph_tree(const PolyTreeSpec& tree,int&,int&,int) {
    return tree;
}
__device__ const PolyTreeSpec& graph_tree(const MuseGraphStep* step,int& pos,int& stride,int window) {
    pos=step->pos;
    stride=window ? step->local_stride : pos+8;
    return step->tree;
}
template<bool prefix, class Args>
__global__ void tree_scores(const float* q,const half* keys,float* scores,int pos,int stride,
                            int window,int ring,Args args,float scale) {
    const auto& tree=graph_tree(args,pos,stride,window);
    const int node=blockIdx.y,h=blockIdx.x,end=pos+tree.depth[node]+1;
    const int first=window ? max(0,end-window) : 0, len=end-first;
    const int lane=threadIdx.x%32,warp=threadIdx.x/32;
    const float4 query=reinterpret_cast<const float4*>(q)[(node*32+h)*32+lane];
    float* row=scores+(node*32+h)*stride;
    for (int j=(prefix ? pos-first : 0)+warp;j<len;j+=8) {
        const int address=tree_slot(tree,node,pos,first+j,ring);
        const half* x=keys+address*256+(h/16)*128+4*lane;
        float v=0;
        v+=query.x*__half2float(x[0]);v+=query.y*__half2float(x[1]);
        v+=query.z*__half2float(x[2]);v+=query.w*__half2float(x[3]);
        v=warp_sum(v);
        if (!lane) row[j]=v*scale;
    }
    __shared__ float part[8];
    __syncthreads();
    float mx=-INFINITY;
    for (int j=threadIdx.x;j<len;j+=256) mx=fmaxf(mx,row[j]);
    for (int o=16;o;o>>=1) mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,o));
    if (!lane) part[warp]=mx;
    __syncthreads();
    mx=part[0];
    for (int j=1;j<8;++j) mx=fmaxf(mx,part[j]);
    __syncthreads();
    float sum=0;
    for (int j=threadIdx.x;j<len;j+=256) {
        float v=expf(row[j]-mx);row[j]=v;sum+=v;
    }
    sum=warp_sum(sum);
    if (!lane) part[warp]=sum;
    __syncthreads();
    sum=0;
    for(int j=0;j<8;++j) sum+=part[j];
    const float inv=sum>0 ? 1.f/sum : 0.f;
    for(int j=threadIdx.x;j<len;j+=256) row[j]*=inv;
}
template<class Args, bool PairValues = false>
__global__ void __launch_bounds__(1024) tree_values(const float* scores,const half* values,float* out,int pos,int stride,
                            int window,int ring,Args args) {
    const auto& tree=graph_tree(args,pos,stride,window);
    __shared__ float share[8][32][32];
    if constexpr (PairValues) {
        // A graph captured on a short warmup may replay at any position.
        // Keep 32 partial sums in logical order. Each score now feeds two
        // adjacent FP32 accumulators, with four heads per 64-column tile.
        if (pos>=8192) {
            const int node=blockIdx.y, h=(blockIdx.x/2)*4;
            const int lane=threadIdx.x%32, s=threadIdx.x/32;
            const int d=(blockIdx.x%2)*64+2*lane;
            const int depth=tree.depth[node];
            const int prefix=window ? window-1-depth : pos;
            const int start=window ? args->local_start+depth : 0;
            const half2* v=reinterpret_cast<const half2*>(values)+(h/16)*64+d/2;
            const float* row=scores+(node*32+h)*stride;
            float2 acc[4]={};
            for (int j=s;j<prefix+depth+1;j+=32) {
                // Root-relative ring start, shifted by this path's dropped
                // tokens. Only the last depth+1 positions use DFS slots.
                int slot=start+j;
                if (j>=prefix) slot=pos+tree.anc[node][j-prefix];
                if (window) {
                    if (j>=prefix) slot%=2560;
                    else if (slot>=2560) slot-=2560;
                }
                const float2 x=__half22float2(v[slot*128]);
                #pragma unroll
                for (int i=0;i<4;++i) {
                    const float w=row[i*stride+j];
                    acc[i].x+=w*x.x;
                    acc[i].y+=w*x.y;
                }
            }
            #pragma unroll
            for (int i=0;i<4;++i) {
                share[2*i][s][lane]=acc[i].x;
                share[2*i+1][s][lane]=acc[i].y;
            }
            __syncthreads();
            if (s<8) {
                float sum=share[s][0][lane];
                for (int j=1;j<32;++j) sum+=share[s][j][lane];
                out[(node*32+h+s/2)*128+d+s%2]=sum;
            }
            return;
        }
    }
    const int node=blockIdx.y,h=blockIdx.x/4*8,end=pos+tree.depth[node]+1;
    const int lane=threadIdx.x%32,s=threadIdx.x/32,d=(blockIdx.x%4)*32+lane;
    const int first=window ? max(0,end-window) : 0;
    float acc[8]={};
    for(int j=s;j<end-first;j+=32) {
        int address=tree_slot(tree,node,pos,first+j,ring);
        const float x=__half2float(values[address*256+(h/16)*128+d]);
        #pragma unroll
        for(int i=0;i<8;++i) acc[i]+=scores[(node*32+h+i)*stride+j]*x;
    }
    #pragma unroll
    for(int i=0;i<8;++i) share[i][s][lane]=acc[i];
    __syncthreads();
    if(s<8) {
        float v=share[s][0][lane];
        for(int j=1;j<32;++j) v+=share[s][j][lane];
        out[(node*32+h+s)*128+d]=v;
    }
}
// Each thread owns a column. DFS row indices increase along a committed path,
// so moving them in order cannot destroy a later source in the ring.
__global__ void tree_gather(half* keys,half* vals,int pos,int ring,float* features,int width,int n,PolyCommitPath path) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    for(int i=1;i<n;++i) {
        int from=path.idx[i];
        if (from==i) continue;
        if(j<256) {
            int r=ring ? (pos+from)%ring : pos+from;
            int w=ring ? (pos+i)%ring : pos+i;
            keys[w*256+j]=keys[r*256+j];vals[w*256+j]=vals[r*256+j];
        }
        if(j<width) features[i*width+j]=features[from*width+j];
    }
}
} // namespace
void muse_tree_attend(const float* q,const uint16_t* keys,const uint16_t* vals,int64_t pos,float* score,
                      float* out,int window,int ring,const PolyTreeSpec& tree,bool share_prefix,void* stream) {
    auto st=static_cast<cudaStream_t>(stream);
    const int stride=window ? std::min(int(pos)+tree.n,window) : int(pos)+tree.n;
    const half* k = reinterpret_cast<const half*>(keys);
    const float scale = 1.f/sqrtf(128.f);
    // A full sliding window has window-1 prefix keys at the root.
    // Only [first, pos) is shared. Keep the DFS suffix in tree_scores.
    const bool sliding=window>=8 && pos>=window && ring>=window;
    if (share_prefix && tree.n==8 && pos>=128 &&
        (sliding || ((!window || pos+tree.n<=window) && (!ring || pos+tree.n<=ring)))) {
        if (sliding) {
            unsigned depths=0;
            for(int i=0;i<8;++i) depths|=unsigned(tree.depth[i])<<(4*i);
            const int count=window-1, start=(int(pos)-count)%ring;
            tree_prefix4<true><<<dim3(32,(count+63)/64,2),256,0,st>>>(q,k,score,count,stride,scale,start,ring,depths);
        } else {
            tree_prefix4<false><<<dim3(32,(int(pos)+63)/64,2),256,0,st>>>(q,k,score,int(pos),stride,scale);
        }
        tree_scores<true><<<dim3(32,tree.n),256,0,st>>>(q,k,score,int(pos),stride,window,ring,tree,scale);
    } else {
        tree_scores<false><<<dim3(32,tree.n),256,0,st>>>(q,k,score,int(pos),stride,window,ring,tree,scale);
    }
    tree_values<<<dim3(16,tree.n),1024,0,st>>>(score,reinterpret_cast<const half*>(vals),out,int(pos),stride,window,ring,tree);
    launched("Muse tree attention");
}
// By-value kernel arguments snapshot the host descriptor at submission.
__global__ void put_step(MuseGraphStep* dst,MuseGraphStep src) {
    *dst=src;
}
void muse_graph_step(MuseGraphStep* dst,const MuseGraphStep& step,void* stream) {
    put_step<<<1,1,0,static_cast<cudaStream_t>(stream)>>>(dst,step);
    launched("Muse graph step");
}
void muse_graph_norm(const float* x,const float* w,float* y,int heads,int rot,float theta,
                     float eps,const MuseGraphStep* step,void* stream) {
    head_kernel<<<8*heads,32,0,static_cast<cudaStream_t>(stream)>>>(x,w,y,128,heads,rot,theta,0,eps,0,step);
    launched("Muse graph RoPE");
}
void muse_graph_attend(const float* q,const uint16_t* keys,const uint16_t* vals,float* score,
                       float* out,int window,int ring,const MuseGraphStep* step,void* stream,bool pair_values) {
    auto st=static_cast<cudaStream_t>(stream);
    const half* k=reinterpret_cast<const half*>(keys);
    const float scale=1.f/sqrtf(128.f);
    // Up to 1024 blocks per sweep. Further tiles use the same queries.
    const int tiles=window ? std::min(16,(window+62)/64) : 16;
    const dim3 grid(32,tiles,2);
    if (window)
        tree_prefix4<true,true><<<grid,256,0,st>>>(q,k,score,0,0,scale,0,ring,0,step);
    else
        tree_prefix4<false,true><<<grid,256,0,st>>>(q,k,score,0,0,scale,0,0,0,step);
    tree_scores<true><<<dim3(32,8),256,0,st>>>(q,k,score,0,0,window,ring,step,scale);
    if (pair_values)
        tree_values<const MuseGraphStep*,true><<<dim3(16,8),1024,0,st>>>(
            score,reinterpret_cast<const half*>(vals),out,0,0,window,ring,step);
    else
        tree_values<<<dim3(16,8),1024,0,st>>>(score,reinterpret_cast<const half*>(vals),out,0,0,window,ring,step);
    launched("Muse graph attention");
}
void muse_tree_commit(uint16_t* keys,uint16_t* vals,int64_t pos,int ring,float* features,int width,int n,
                      const PolyCommitPath& path,void* stream) {
    tree_gather<<<width ? (width+255)/256 : 1,256,0,static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<half*>(keys),reinterpret_cast<half*>(vals),int(pos),ring,features,width,n,path);
    launched("Muse tree gather");
}
} // namespace strata::poly

#include "muse_transformer.cuh"
