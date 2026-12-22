// Engineered by Robert Hattala • Random Llama Software, LLC • randomllama.dev.
// Private BeastLlama TP2 experiment. Keep DeepSeek-AI, TensorFold, ExLlamaV3 credits and licenses.
// Joint CTA selection and draft-only keyed sampling. The target continues to sample on host.
#include <stdint.h>
#include <math.h>
#include <string.h>
#ifdef __CUDACC__
#include <cuda_fp16.h>
#include <cub/block/block_radix_sort.cuh>
#define HD58 __host__ __device__ __forceinline__
#else
#define HD58 inline
#endif

using Word58 = unsigned long long;
static constexpr int N58=64640, V58=2*N58, F58=32, W58=2048, K58=64;
struct Pair58 {float v; unsigned id;};
static_assert(sizeof(Pair58)==8 && sizeof(Word58)==8 && F58*K58==W58 && F58*W58>=N58);

template<class T, class S>
HD58 T cast58(S x) {
    static_assert(sizeof(S)==sizeof(T));
    T y;
    memcpy(&y,&x,sizeof(T));
    return y;
}
// Exact descending (value, -id), including both zero signs. Zero key is padding only.
// As in TensorFold, NaNs participate as -infinity. A tile can contribute all 64 winners.
HD58 Word58 key58(float v, unsigned id) {
    unsigned u=cast58<unsigned>(v);
    if((u&0x7fffffffu)>0x7f800000u) u=0xff800000u;
    unsigned negzero=(u==0x80000000u);
    if(negzero) u=0;
    unsigned ordered=u^((u>>31)?0xffffffffu:0x80000000u);
    return (Word58(ordered)<<18) | ((131071u-id)<<1) | negzero;
}
HD58 Pair58 unpack58(Word58 x) {
    unsigned u=unsigned(x>>18);
    u^=(u>>31)?0x80000000u:0xffffffffu;
    if(x&1) u=0x80000000u;
    return {cast58<float>(u),131071u-(unsigned(x>>1)&131071u)};
}
HD58 Word58 mix58(Word58 x) {
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ull;
    x=(x^(x>>27))*0x94d049bb133111ebull;
    return x^(x>>31);
}
HD58 double lognoise58(Word58 seed,Word58 pos,unsigned id) {
    Word58 x=mix58(seed+0x9e3779b97f4a7c15ull);
    Word58 t=mix58(mix58(x^(pos*0xd1b54a32d192ed03ull))^id)>>11;
    Word58 m=(t<<1)+1;
    return m==((1ull<<54)-1)? log(-log1p(-0x1p-54)) : log(-log(double(m)*0x1p-54));
}
HD58 double denom58(const double *p,int k) {
    double z=0;
    int i=0;
    if(k>=8) {
        double a[8];
        for(;i<8;i++)a[i]=p[i];
        for(;i+7<k;i+=8)for(int j=0;j<8;j++)a[j]+=p[i+j];
        z=((a[0]+a[1])+(a[2]+a[3]))+((a[4]+a[5])+(a[6]+a[7]));
    }
    for(;i<k;i++)z+=p[i];
    return z;
}
// Independent rank shards sorted value descending, id ascending. Binary-search the
// other shard. Each element's global rank is its local index plus that insertion point.
HD58 int order58(const Pair58 *pairs,int i) {
    const Pair58 a=pairs[i];
    int lo=0,hi=64;
    int off=i<64?64:0;
    while(lo<hi) {
        const int mid=(lo+hi)/2;
        const Pair58 b=pairs[off+mid];
        if(b.v>a.v || (b.v==a.v && b.id<a.id))lo=mid+1;else hi=mid;
    }
    return (i&63)+lo;
}
HD58 int winner58(const double *mass,const double *scores,int k,double top_p) {
    double denominator=denom58(mass,k);
    if(!isfinite(denominator)||!(denominator>0))return -1;
    double prefix=0;
    int winner=0;
    for(int i=0;i<k;i++) {
        if(scores[i]>scores[winner])winner=i;
        prefix+=mass[i]/denominator;
        if(top_p<1.0 && prefix>=top_p) break;
    }
    return winner;
}
#ifdef __CUDACC__
// Two disjoint sorts. No global atomics, no capacity bound per lane, no re-read of logits.
using Sort58=cub::BlockRadixSort<Word58,256,8>;
static_assert(sizeof(Sort58::TempStorage)<=48*1024);
extern "C" __global__ __launch_bounds__(256)
void block58(const float *logits,Word58 *tiles,int vocab_lo,
             const Word58 *parent,const int *slot,const __half *cache,const __half *stage) {
    __shared__ Sort58::TempStorage sm;
    Word58 keys[8];
    int t=threadIdx.x;
    int r=blockIdx.y;
    const __half *bias=nullptr;
    if(parent) {
        const int s=slot[*parent];
        bias=s<0?stage:cache+size_t(s)*N58;
    }
    #pragma unroll
    for(int j=0;j<8;j++) {
        const int c=blockIdx.x*W58+j*256+t;
        Word58 x=0;
        if(c<N58) {
            float v=logits[r*N58+c];
            if(bias) v=__fadd_rn(v,__half2float(bias[c]));
            x=key58(v,vocab_lo+c);
        }
        keys[j]=x;
    }
    Sort58(sm).SortDescendingBlockedToStriped(keys,0,50);
    if(t<64)tiles[(r*F58+blockIdx.x)*K58+t]=keys[0];
}
extern "C" __global__ __launch_bounds__(256)
void merge58(const Word58 *tiles, Pair58 *pairs) {
    __shared__ Sort58::TempStorage sm;
    Word58 keys[8];
    int t=threadIdx.x;
    #pragma unroll
    for(int j=0;j<8;j++)keys[j]=tiles[blockIdx.x*W58+j*256+t];
    Sort58(sm).SortDescendingBlockedToStriped(keys,0,50);
    if(t<64)pairs[blockIdx.x*K58+t]=unpack58(keys[0]);
}
// state[0:6] = anchor and five children. [6:11] = immutable per-request sampling
// packet. [11:16] = ingress witnesses recording parent and primary. No RNG cursor.
extern "C" __global__ __launch_bounds__(128)
void draw58(const Pair58 *pairs, Word58 *state,int j) {
    __shared__ Pair58 sorted[64];
    __shared__ double mass[64],score[64];
    __shared__ unsigned errors[4];
    int t=threadIdx.x;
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
#endif
