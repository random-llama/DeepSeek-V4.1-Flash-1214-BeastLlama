// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Jay Leaton (https://x.com/jayleaton)
// Copyright 2026 TensorFold contributors
// Adapted from zig/kernels/cuda/dsv41/prefill.cu, PR04_HC_MIX.
// BeastLlama changes, 2026-12-21. Fuse BF16 post and collapse, batch coefficients.
// Retain upstream notices and licenses with redistributed copies.

#include <cuda_runtime.h>
#include <cuda_bf16.h>

// Match dsv41_prefill's -O3 and default contraction settings. The host keeps
// its original cuBLAS projection after each tile. G_stride_R spans all tiles.
extern "C" __global__ void __launch_bounds__(256) tf_dsv41_hc_post_ss_out_bf16g(
    const __nv_bfloat16* __restrict__ G,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ XO,
    const float* __restrict__ POST,
    const float* __restrict__ COMB,
    float* __restrict__ SS,
    int R, int D, int world, int G_stride_R,
    const float* __restrict__ PRE_IN,
    const __nv_bfloat16* __restrict__ NW,
    __nv_bfloat16* __restrict__ OUT,
    float eps
) {
    const int r = blockIdx.x;
    if (r >= R) return;
    if (D != 5120 || blockDim.x != 256) __trap();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float p0 = POST[r * 4 + 0], p1 = POST[r * 4 + 1], p2 = POST[r * 4 + 2], p3 = POST[r * 4 + 3];
    float c[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) c[i] = COMB[r * 16 + i];
    const size_t rd = (size_t)G_stride_R * D;
    const int d8 = D >> 3;
    const float pre[4] = { PRE_IN[r * 4], PRE_IN[r * 4 + 1], PRE_IN[r * 4 + 2], PRE_IN[r * 4 + 3] };
    // One bank per lane, including the final half-tile. Cache the FP32 input
    // to the RMS normalization until the entire row's norm is available.
    __shared__ float mixed[8][5120 / 8];
    float lss = 0.0f;
    float rms_ss = 0.0f;
    for (int idx = tid; idx < d8; idx += 256) {
        const int col = idx * 8;
        const size_t ro = (size_t)r * D + col;
        const uint4 g0_raw = *reinterpret_cast<const uint4*>(G + ro);
        const __nv_bfloat162* g0p = reinterpret_cast<const __nv_bfloat162*>(&g0_raw);
        float ga[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(g0p[k]);
            ga[k * 2] = f.x;
            ga[k * 2 + 1] = f.y;
        }
        if (world == 2) {
            const uint4 g1_raw = *reinterpret_cast<const uint4*>(G + rd + ro);
            const __nv_bfloat162* g1p = reinterpret_cast<const __nv_bfloat162*>(&g1_raw);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f = __bfloat1622float2(g1p[k]);
                ga[k * 2] += f.x;
                ga[k * 2 + 1] += f.y;
            }
        }
        const size_t xbase = (size_t)r * 4 * D + col;
        float xv[4][8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint4 raw = *reinterpret_cast<const uint4*>(X + xbase + (size_t)j * D);
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f = __bfloat1622float2(bp[k]);
                xv[j][k * 2] = f.x;
                xv[j][k * 2 + 1] = f.y;
            }
        }
        float acc[8] = { 0 };
        const float ps[4] = { p0, p1, p2, p3 };
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint4 out4;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out4);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float y0 = ps[s] * ga[k * 2 + 0] + c[0 * 4 + s] * xv[0][k * 2 + 0] + c[1 * 4 + s] * xv[1][k * 2 + 0] + c[2 * 4 + s] * xv[2][k * 2 + 0] + c[3 * 4 + s] * xv[3][k * 2 + 0];
                const float y1 = ps[s] * ga[k * 2 + 1] + c[0 * 4 + s] * xv[0][k * 2 + 1] + c[1 * 4 + s] * xv[1][k * 2 + 1] + c[2 * 4 + s] * xv[2][k * 2 + 1] + c[3 * 4 + s] * xv[3][k * 2 + 1];
                lss += y0 * y0 + y1 * y1;
                op[k] = __floats2bfloat162_rn(y0, y1);
            }
            *reinterpret_cast<uint4*>(XO + xbase + (size_t)s * D) = out4;
            // SS uses unrounded y above. Collapse consumes the same BF16
            // pairs as the original XO loads, with PRE_IN in stream order.
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f = __bfloat1622float2(op[k]);
                acc[k * 2] += pre[s] * f.x;
                acc[k * 2 + 1] += pre[s] * f.y;
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            rms_ss += acc[i] * acc[i];
            mixed[i][idx] = acc[i];
        }
    }

    // Keep both reduction trees and the mapping of eight columns to a lane.
    for (int off = 16; off > 0; off >>= 1) {
        lss += __shfl_xor_sync(0xffffffffu, lss, off);
        rms_ss += __shfl_xor_sync(0xffffffffu, rms_ss, off);
    }
    __shared__ float sw[8], rw[8], inv_rms;
    if (lane == 0) {
        sw[warp] = lss;
        rw[warp] = rms_ss;
    }
    __syncthreads();
    if (warp == 0) {
        float t = lane < 8 ? sw[lane] : 0.0f;
        float u = lane < 8 ? rw[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            t += __shfl_xor_sync(0xffffffffu, t, off);
            u += __shfl_xor_sync(0xffffffffu, u, off);
        }
        if (lane == 0) {
            SS[r] = t;
            inv_rms = rsqrtf(u / (float)D + eps);
        }
    }
    __syncthreads();
    const float ir = inv_rms;
    for (int idx = tid; idx < d8; idx += 256) {
        const int col = idx * 8;
        float acc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = mixed[i][idx];
        const uint4 nw_raw = *reinterpret_cast<const uint4*>(NW + col);
        const __nv_bfloat162* nwp = reinterpret_cast<const __nv_bfloat162*>(&nw_raw);
        uint4 out4;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out4);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 nf = __bfloat1622float2(nwp[k]);
            op[k] = __floats2bfloat162_rn(acc[k * 2] * ir * nf.x, acc[k * 2 + 1] * ir * nf.y);
        }
        *reinterpret_cast<uint4*>(OUT + (size_t)r * D + col) = out4;
    }
}

// Once all tile projections are complete, POST and COMB can be overwritten.
// One lane per row executes the original 20-step normalization in order.
extern "C" __global__ void __launch_bounds__(32) tf_dsv41_hc_coeff_l2(
    const float* __restrict__ Y,
    const float* __restrict__ SS,
    const float* __restrict__ BASE,
    const float* __restrict__ SCALE,
    float* __restrict__ PRE_OUT,
    float* __restrict__ POST_OUT,
    float* __restrict__ COMB_OUT,
    float eps, float hc_eps, int R, int D
) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;
    const float inv = rsqrtf(SS[r] / (float)(4 * D) + eps);
    for (int i = 0; i < 4; ++i) {
        PRE_OUT[r * 4 + i] = 1.0f / (1.0f + expf(-(Y[r * 24 + i] * inv * SCALE[0] + BASE[i]))) + hc_eps;
    }
    for (int i = 0; i < 4; ++i) {
        POST_OUT[r * 4 + i] = 2.0f / (1.0f + expf(-(Y[r * 24 + 4 + i] * inv * SCALE[1] + BASE[4 + i])));
    }
    float M[4][4];
    for (int row = 0; row < 4; ++row) {
        float rmx = -1e30f;
        for (int c = 0; c < 4; ++c) {
            const float z = Y[r * 24 + 8 + row * 4 + c] * inv * SCALE[2] + BASE[8 + row * 4 + c];
            M[row][c] = z;
            if (z > rmx) rmx = z;
        }
        float rs = hc_eps;
        for (int c = 0; c < 4; ++c) {
            const float ev = expf(M[row][c] - rmx);
            M[row][c] = ev;
            rs += ev;
        }
        const float is = 1.0f / rs;
        for (int c = 0; c < 4; ++c) M[row][c] = M[row][c] * is + hc_eps;
    }
    for (int j = 0; j < 4; ++j) {
        float cs = hc_eps;
        for (int i = 0; i < 4; ++i) cs += M[i][j];
        const float is = 1.0f / cs;
        for (int i = 0; i < 4; ++i) M[i][j] *= is;
    }
    for (int it = 1; it < 20; ++it) {
        for (int i = 0; i < 4; ++i) {
            const float is = 1.0f / (M[i][0] + M[i][1] + M[i][2] + M[i][3] + hc_eps);
            M[i][0] *= is; M[i][1] *= is; M[i][2] *= is; M[i][3] *= is;
        }
        for (int j = 0; j < 4; ++j) {
            const float is = 1.0f / (M[0][j] + M[1][j] + M[2][j] + M[3][j] + hc_eps);
            M[0][j] *= is; M[1][j] *= is; M[2][j] *= is; M[3][j] *= is;
        }
    }
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) COMB_OUT[r * 16 + i * 4 + j] = M[i][j];
}
