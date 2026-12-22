// BeastLlama • Engineered by Robert Hattala • Random Llama Software, LLC • randomllama.dev.
// Fixed-order verification for 1214 BF16 controls. Keep R=1 arithmetic.
// One subwarp owns an output. Different rows share weights, never reductions.
#include <cuda_bf16.h>
using BF = __nv_bfloat16;

template<int K, int LANES, bool CONTIGUOUS, int M, bool F32>
__device__ __forceinline__ void fixed_dot(const BF* __restrict__ x, const BF* __restrict__ w,
    void* __restrict__ y, int rows, int n, int xs, int ys) {
    const int lane = threadIdx.x % LANES;
    const int j = (blockIdx.x * blockDim.x + threadIdx.x) / LANES;
    const int lo = blockIdx.y * M;
    if(j >= n) return;
    float acc[M] = {};
    // Give the load scheduler a uniform inner loop, including the last tile.
    // The unwritten tail aliases a valid input in this tile, never a padding row.
    const BF* ptr[M];
    #pragma unroll
    for(int a=0;a<M;++a) ptr[a] = x + ((lo+a < rows) ? (lo+a) : lo)*xs;
    #pragma unroll 16
    for(int t=0;t<K/LANES;++t){
        const int k = CONTIGUOUS ? lane*(K/LANES)+t : t*LANES+lane;
        const float weight = __bfloat162float(w[j*K+k]);
        #pragma unroll
        for(int a=0;a<M;++a){
            acc[a] = __fmaf_rn(__bfloat162float(ptr[a][k]),weight,acc[a]);
        }
    }
    #pragma unroll
    for(int d=LANES/2;d;d>>=1){
        #pragma unroll
        for(int a=0;a<M;++a)
            acc[a] = __fadd_rn(acc[a],__shfl_down_sync(0xffffffffu,acc[a],d,LANES));
    }
    if(!lane){
        #pragma unroll
        for(int a=0;a<M;++a) if(lo+a<rows){
            if constexpr(F32) reinterpret_cast<float*>(y)[(lo+a)*ys+j]=acc[a];
            else reinterpret_cast<BF*>(y)[(lo+a)*ys+j]=__float2bfloat16_rn(acc[a]);
        }
    }
}
#define KERN(N,K,L,C,M,F) extern "C" __global__ void ordered_##N##_##M( \
        const BF* x, const BF* w, void* y, int rows, int n, int xs, int ys) { \
    fixed_dot<K,L,C,M,F>(x,w,y,rows,n,xs,ys); }
#define ALL(N,K,L,C,F) KERN(N,K,L,C,2,F) KERN(N,K,L,C,4,F)
ALL(gate,5120,32,false,true)
ALL(latent,5120,32,false,false)
ALL(query,1280,16,false,false)
ALL(key,512,32,true,false)
