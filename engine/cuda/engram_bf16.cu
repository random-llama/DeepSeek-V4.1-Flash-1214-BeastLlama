// SPDX-License-Identifier: Apache-2.0
// BeastLlama v1.2.1: standalone BF16+BF16->BF16 Engram TP2 reduction kernel.
// Split out of dsv41_ops.cu so dsv41_ops.fatbin stays byte-identical to CUDA 13.3 v1.1.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

extern "C" __global__ void tf_ds_add2_bf16_bf16_kernel(const __nv_bfloat16* g0, const __nv_bfloat16* g1,
                                                       __nv_bfloat16* output, uint64_t count) {
    const uint64_t pairs = count >> 1;
    const __nv_bfloat162* a = reinterpret_cast<const __nv_bfloat162*>(g0);
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(g1);
    __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(output);
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < pairs;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const float2 fa = __bfloat1622float2(a[i]);
        const float2 fb = __bfloat1622float2(b[i]);
        o[i] = __floats2bfloat162_rn(__fadd_rn(fa.x, fb.x), __fadd_rn(fa.y, fb.y));
    }
    if ((count & 1u) != 0u && blockIdx.x == 0 && threadIdx.x == 0) {
        output[count - 1] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(g0[count - 1]), __bfloat162float(g1[count - 1])));
    }
}
