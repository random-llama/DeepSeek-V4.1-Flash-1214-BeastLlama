// Engineered by Robert Hattala • Random Llama Software, LLC • randomllama.dev.
// Private BeastLlama TP2 experiment. Keep DeepSeek-AI, TensorFold, ExLlamaV3 credits and licenses.
// Derived from Robert's pinned offline58/chain58.cu. Keep its scalar entry points.
#include "chain58.cu"

// One tile grid per draft step. Parent and logits already point to that step.
// Cold bias rows are dense, cache hits still use the shared token slot index.
extern "C" __global__ __launch_bounds__(256)
void packBlock58(const float *logits,Word58 *tiles,int vocab_lo,
             const Word58 *parent,const int *slot,const __half *cache,const __half *stage,
             int stride) {
    __shared__ Sort58::TempStorage sm;
    Word58 keys[8];
    int t=threadIdx.x;
    int r=blockIdx.y;
    const __half *bias=nullptr;
    if(parent) {
        const int s=slot[parent[16*r]];
        bias=s<0?stage+size_t(r)*N58:cache+size_t(s)*N58;
    }
    #pragma unroll
    for(int j=0;j<8;j++) {
        const int c=blockIdx.x*W58+j*256+t;
        Word58 x=0;
        if(c<N58) {
            float v=logits[size_t(r)*stride*N58+c];
            if(bias) v=__fadd_rn(v,__half2float(bias[c]));
            x=key58(v,vocab_lo+c);
        }
        keys[j]=x;
    }
    Sort58(sm).SortDescendingBlockedToStriped(keys,0,50);
    if(t<64)tiles[(r*F58+blockIdx.x)*K58+t]=keys[0];
}

// The exchange writes [rank][stream][64]. Read it directly without per-stream
// copies, preserving both rank order and the 16-word witness for every stream.
extern "C" __global__ __launch_bounds__(128)
void packDraw58(const Pair58 *gathered, Word58 *state,int j) {
    __shared__ Pair58 sorted[64];
    __shared__ double mass[64],score[64];
    __shared__ unsigned errors[4];
    int t=threadIdx.x;
    __shared__ Pair58 pairs[128];
    state+=size_t(blockIdx.x)*16;
    pairs[t]=gathered[((t/64)*gridDim.x+blockIdx.x)*64+(t&63)];
    __syncthreads();
    int k=int(state[8]);
    double p=cast58<double>(state[10]);
    double temperature=fmax(1e-6,cast58<double>(state[9]));
    Pair58 q=pairs[t];
    bool ok=isfinite(q.v)&&q.id/N58==unsigned(t/64);
    if(t%64) {
        Pair58 prev=pairs[t-1];
        ok=ok && (prev.v>q.v || (prev.v==q.v && prev.id<q.id));
    }
    unsigned bad=__ballot_sync(0xffffffffu,!ok);
    if(t%32==0)errors[t/32]=bad;
    __syncthreads();
    if(errors[0]|errors[1]|errors[2]|errors[3] || k<1 || k>56) {
        if(t==0){state[1+j]=0;state[11+j]=~0ull;}
        return;
    }
    int order=order58(pairs,t);
    if(order<k)sorted[order]=q;
    __syncthreads();
    if(t<k) {
        double z=double(sorted[t].v)/temperature;
        mass[t]=exp(z-double(sorted[0].v)/temperature);
        score[t]=z-lognoise58(state[6],state[7]+j,sorted[t].id);
    }
    __syncthreads();
    if(t==0) {
        const int w=winner58(mass,score,k,p);
        state[11+j]=(w<0)?~0ull:((state[j]<<32)|sorted[0].id);
        state[1+j]=(w<0)?0:sorted[w].id;
    }
}
