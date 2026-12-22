// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Jay Leaton (https://x.com/jayleaton)
// Copyright 2026 TensorFold contributors
// Related sources: Copyright 2026 MiaAI-Lab | Copyright © 2025 Turboderp
// Copyright 2026 Luke Alonso and the b12x contributors (RoCE)
// BeastLlama modifications, 2026-12-17. Applicable MIT notices retained in NOTICE and LICENSES/.
// BeastLlama 2026-12-22. Private GU160 variant of TensorFold GU128.
// x3gm3_fp8: SM121 FP8 QMMA.16832 (mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32) routed EXL3 MoE prefill kernels
// Supports all widths K2 in {3, 4, 5, 6, 7, 8, 10, 12} (mul1 codebook) within <= 49,152 B dynamic SMEM (2 CTAs/SM on GB10).

#include <cuda_fp8.h>
#define DSV41_X3GM_NO_INSTANCES
#include "x3gm.cu"

namespace dsv41_x3gm_fp8 {

using namespace dsv41_x3gm;

struct ArgsFp8 {
    const uint8_t* x0;        // [P, K] k16-permuted E4M3 activations (gate / down input)
    const uint8_t* x1;        // [P, K] k16-permuted E4M3 activations (up input when XM == 2)
    const float* xsc0;        // [P] per-row FP32 activation scale for x0 (amax / 448.0f)
    const float* xsc1;        // [P] per-row FP32 activation scale for x1
    const uint32_t* t0;       // [E, K/16, N/16, 4*K2] trellis words (or null if tp0 != null)
    const uint32_t* t1;
    const int64_t* tp0;       // [E] pointer table per expert (ragged stack), or null
    const int64_t* tp1;
    const int* k2e;           // [E] expert bitwidth K2
    const int* order;         // [P] sorted pair indices
    const int* pe;            // [npass] pass -> expert
    const int* poff;          // [npass] pass -> offset in order
    const int* pcnt;          // [npass] pass -> member count <= BM
    const int* npass;         // [1] number of passes
    int* ticket;              // [1] dynamic work-stealing counter (or null)
    const half* sv0;          // [E, N] output scale (gate / down)
    const half* sv1;          // [E, N] output scale (up)
    const half* sd;           // [E, N] suh_d (down input scale fused into gate/up epilogue)
    half* xd;                 // [P, I] gate/up rotated FP16 intermediate output
    float* y;                 // [P, D] or striped [P, n_blk_sub * 128] down FP32 output
    int K, N, nb_off, n_blk_sub;
    float limit;
};

__device__ __forceinline__ uint32_t cvt_f16x2_e4m3x4(uint32_t h01, uint32_t h23) {
#if __CUDA_ARCH__ >= 890
    uint16_t f01, f23;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(f01) : "r"(h01));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(f23) : "r"(h23));
    return (uint32_t)f01 | ((uint32_t)f23 << 16);
#else
    (void)h01; (void)h23;
    return 0u;
#endif
}

template <int OFF>
__device__ __forceinline__ uint32_t window32(uint32_t mm) {
    if constexpr (OFF == 0) return mm & 0xffffu;
    else if constexpr (OFF == 8) return __byte_perm(mm, 0u, 0x4421);
    else if constexpr (OFF == 16) return mm >> 16;
    else return (mm >> OFF) & 0xffffu;
}

template <int K2, int G, int J>
__device__ __forceinline__ void windows32(uint32_t mm, uint32_t (&st)[8]) {
    if constexpr (J < Fmt<K2>::GV) {
        st[G * Fmt<K2>::GV + J] = window32<Fmt<K2>::off(J)>(mm);
        windows32<K2, G, J + 1>(mm, st);
    }
}

template <int K2>
__device__ __forceinline__ void decode_a_lean(const uint32_t* tile, const LaneMap<K2>& m, uint32_t (&a)[4]) {
    constexpr int GV = Fmt<K2>::GV, NG = Fmt<K2>::NG, SPAN = Fmt<K2>::off(0) + 16;
    uint32_t st[8];
#pragma unroll
    for (int g = 0; g < NG; ++g) {
        const uint32_t whi = tile[m.hi[g]], wlo = tile[m.lo[g]];
        if constexpr (SPAN <= 32) {
            const uint32_t mm = __funnelshift_r(whi, wlo, m.sh[g]);
            if (g == 0) windows32<K2, 0, 0>(mm, st);
            else if (g == 1) windows32<K2, 1, 0>(mm, st);
            else if (g == 2) { if constexpr (NG > 2) windows32<K2, 2, 0>(mm, st); }
            else if (g == 3) { if constexpr (NG > 3) windows32<K2, 3, 0>(mm, st); }
        } else {
            const uint64_t mm = ((((uint64_t)wlo) << 32) | whi) >> m.sh[g];
#pragma unroll
            for (int j = 0; j < GV; ++j) st[g * GV + j] = (uint32_t)(mm >> Fmt<K2>::off(j)) & 0xffffu;
        }
    }
    a[0] = cb_pair<MUL1>(st[0], st[1]);
    a[1] = cb_pair<MUL1>(st[4], st[5]);
    a[2] = cb_pair<MUL1>(st[2], st[3]);
    a[3] = cb_pair<MUL1>(st[6], st[7]);
}

// Decode two k16 weight tiles (k=0..15 and k=16..31) into one m16n8k32 E4M3 A fragment:
// af[0]: row g,   k={2t, 2t+1, 2t+8, 2t+9}
// af[1]: row g+8, k={2t, 2t+1, 2t+8, 2t+9}
// af[2]: row g,   k={16+2t, 16+2t+1, 16+2t+8, 16+2t+9}
// af[3]: row g+8, k={16+2t, 16+2t+1, 16+2t+8, 16+2t+9}
template <int K2>
__device__ __forceinline__ void decode_a_e4m3(const uint32_t* tile_k0, const uint32_t* tile_k1,
                                              const LaneMap<K2>& map, uint32_t (&af)[4]) {
    uint32_t h0[4], h1[4];
    decode_a_lean<K2>(tile_k0, map, h0);
    decode_a_lean<K2>(tile_k1, map, h1);
    af[0] = cvt_f16x2_e4m3x4(h0[0], h0[2]);
    af[1] = cvt_f16x2_e4m3x4(h0[1], h0[3]);
    af[2] = cvt_f16x2_e4m3x4(h1[0], h1[2]);
    af[3] = cvt_f16x2_e4m3x4(h1[1], h1[3]);
}

__device__ __forceinline__ void mma16832_e4m3(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

template <int MATS, int XM, int K2, int MTL, int NG, int KS, int NSA, int NGR>
struct CfgFp8 {
    static constexpr int BM = NG * 8, WPM = NB / MTL, W = MATS * WPM, THREADS = W * 32;
    static constexpr int CPR = KS, LDA_B = KS * 16, TW = 4 * K2; // KS k16 tiles -> KS*16 bytes per row -> CPR=KS 16B chunks
    static constexpr int LDE = 132, ER = NGR * 8, ROUNDS = NG / NGR;
    static constexpr size_t A_BYTES = (size_t)XM * BM * LDA_B;   // 1 byte per E4M3 activation
    static constexpr size_t W_BYTES = (size_t)MATS * KS * NB * TW * sizeof(uint32_t);
    static constexpr size_t STAGE = A_BYTES + W_BYTES;
    static constexpr size_t RING = (size_t)NSA * STAGE;
    static constexpr size_t EPI = (size_t)MATS * ER * LDE * sizeof(float);
    static constexpr size_t SMEM = RING > EPI ? RING : EPI;
    static_assert(KS % 2 == 0 && (CPR == 4 || CPR == 8), "KS even (2*k32 steps); CPR 4 or 8");
    static_assert(NG % 2 == 0 && NG % NGR == 0 && NGR % 2 == 0 && NB % MTL == 0, "tiling");
    static_assert(A_BYTES % 16 == 0 && (TW * 4) % 16 == 0, "16B align");
    static_assert(XM == 1 || XM == MATS, "XM 1 or MATS");
};

// Dynamic ring depth capped to keep 2 CTAs/SM (<= 49,152 B total SMEM incl ~600 B static) on sm_121
template <int MATS, int XM, int K2, int MTL, int NG, int KS, int NSA, int NGR>
struct RingFp8 {
    using Base = CfgFp8<MATS, XM, K2, MTL, NG, KS, 2, NGR>;
    static constexpr size_t sm(int n) {
        const size_t rg = (size_t)n * Base::STAGE;
        return rg > Base::EPI ? rg : Base::EPI;
    }
    static constexpr int cut(int n) {
        return n <= 2 || 2 * (sm(n) + 1024) <= 100864 ? n : cut(n - 1);
    }
    static constexpr int value = cut(NSA);
};

template <int N8, int MATS, int XM, int K2, int MTL, int NG, int KS, int NSA, int NGR, typename LoadFn, typename SideFn>
__device__ __forceinline__ void kloop_fp8(float (&acc)[MTL][NG][4], const unsigned char* smem, int S, int xmat, int mat,
                                          int slice, int lr, int lc, const LaneMap<K2>& map, LoadFn&& load_stage,
                                          SideFn&& side) {
    using C = CfgFp8<MATS, XM, K2, MTL, NG, KS, NSA, NGR>;
    constexpr int BM = C::BM, LDA_B = C::LDA_B, CPR = C::CPR, TW = C::TW, PAIRS = N8 / 2, K32 = KS / 2;
#pragma unroll
    for (int s = 0; s < NSA - 1; ++s) {
        if (s < S) load_stage(s);
        cp_commit();
    }
    cp_wait<NSA - 2>();
    __syncthreads();
    for (int s = 0; s < S; ++s) {
        side(s);
        if (s + NSA - 1 < S) load_stage(s + NSA - 1);
        cp_commit();
        const unsigned char* st = smem + (size_t)(s % NSA) * C::STAGE;
        const uint8_t* A = st + (size_t)xmat * BM * LDA_B;
        const uint32_t* Wd = reinterpret_cast<const uint32_t*>(st + C::A_BYTES) + (size_t)mat * KS * NB * TW +
                             slice * MTL * TW;
        // Bound the live decoded fragments in the 512-thread GU fallback.
#pragma unroll (MATS == 2 && MTL == 1 ? 1 : K32)
        for (int kq = 0; kq < K32; ++kq) {
            uint32_t af[MTL][4];
#pragma unroll
            for (int l = 0; l < MTL; ++l) {
                decode_a_e4m3<K2>(Wd + ((2 * kq + 0) * NB + l) * TW,
                                  Wd + ((2 * kq + 1) * NB + l) * TW, map, af[l]);
            }
            const int chunk = swz<CPR>(lr, 2 * kq + lc);
#pragma unroll
            for (int np = 0; np < PAIRS; ++np) {
                uint32_t b[4];
                ldmatrix4(b, A + (16 * np + lr) * LDA_B + chunk * 16);
#pragma unroll
                for (int l = 0; l < MTL; ++l) {
                    mma16832_e4m3(acc[l][2 * np + 0], af[l], b[0], b[1]);
                    mma16832_e4m3(acc[l][2 * np + 1], af[l], b[2], b[3]);
                }
            }
            if constexpr ((N8 & 1) != 0) {
                uint32_t b[2];
                ldmatrix2(b, A + (16 * PAIRS + lr) * LDA_B + chunk * 16);
#pragma unroll
                for (int l = 0; l < MTL; ++l) mma16832_e4m3(acc[l][2 * PAIRS], af[l], b[0], b[1]);
            }
        }
        cp_wait<NSA - 2>();
        __syncthreads();
    }
}

template <int MATS, int XM, int K2, int MTL, int NG, int KS, int NSA, int NGR, typename SideFn>
__device__ __forceinline__ void gm3_fp8_item(const ArgsFp8& a, unsigned char* smem, const int* rows_sh, int e,
                                             int cnt, int nb, SideFn&& side) {
    using C = CfgFp8<MATS, XM, K2, MTL, NG, KS, NSA, NGR>;
    constexpr int THREADS = C::THREADS, BM = C::BM, LDA_B = C::LDA_B, LDE = C::LDE, ER = C::ER,
                  CPR = C::CPR, TW = C::TW, W = C::W;
    constexpr int ACH = XM * BM * CPR, WCH = MATS * KS * NB * K2;
    constexpr int APT = (ACH + THREADS - 1) / THREADS, WPT = (WCH + THREADS - 1) / THREADS;
    float* ep = reinterpret_cast<float*>(smem);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int mat = warp / C::WPM, slice = warp % C::WPM;
    const int xmat = XM == 1 ? 0 : mat;
    const int g = lane >> 2, t = lane & 3;
    const int K = a.K, N = a.N, KT = K >> 4, NTILES = N >> 4, S = KT / KS;
    const size_t se = (size_t)KT * NTILES * TW;
    const int lr = (lane & 7) + ((lane >> 4) << 3), lc = (lane >> 3) & 1;
    const LaneMap<K2> map(lane);
    const uint32_t* te0 = a.tp0 ? reinterpret_cast<const uint32_t*>(a.tp0[e]) : a.t0 + (size_t)e * se;
    const uint32_t* te1 = a.tp1 ? reinterpret_cast<const uint32_t*>(a.tp1[e]) : a.t1 + (size_t)e * se;
    const int cnt16 = (cnt + 15) & ~15;

    int a_src[APT], w_src[WPT];
#pragma unroll
    for (int j = 0; j < APT; ++j) {
        const int i = threadIdx.x + j * THREADS, r = (i / CPR) % BM, c = i % CPR;
        int v = -1;
        if (i < ACH && r < cnt16) v = rows_sh[r] < 0 ? -2 : rows_sh[r] * K + c * 16;
        a_src[j] = v;
    }
#pragma unroll
    for (int j = 0; j < WPT; ++j) {
        const int i = threadIdx.x + j * THREADS, q = i % K2, n = (i / K2) % NB, kk = (i / (K2 * NB)) % KS;
        w_src[j] = (kk * NTILES + (a.nb_off + nb) * NB + n) * TW + q * 4;
    }
    auto load_stage = [&](int s) {
        unsigned char* st = smem + (size_t)(s % NSA) * C::STAGE;
        uint8_t* ra = st;
        uint32_t* rw = reinterpret_cast<uint32_t*>(st + C::A_BYTES);
        const int k0 = s * KS * 16;
#pragma unroll
        for (int j = 0; j < APT; ++j) {
            const int i = threadIdx.x + j * THREADS, v = a_src[j];
            if (v != -1) {
                const int m = i / (BM * CPR), r = (i / CPR) % BM, c = i % CPR;
                cp_async16(ra + ((size_t)m * BM + r) * LDA_B + swz<CPR>(r, c) * 16,
                           (m ? a.x1 : a.x0) + (v < 0 ? 0 : v + k0), v >= 0);
            }
        }
        const size_t ws = (size_t)s * KS * NTILES * TW;
#pragma unroll
        for (int j = 0; j < WPT; ++j) {
            const int i = threadIdx.x + j * THREADS;
            if (WCH % THREADS == 0 || i < WCH) {
                const int q = i % K2, n = (i / K2) % NB, kk = (i / (K2 * NB)) % KS, m = i / (K2 * NB * KS);
                cp_async16(rw + ((m * KS + kk) * NB + n) * TW + q * 4, (m ? te1 : te0) + ws + w_src[j], true);
            }
        }
    };

    float acc[MTL][NG][4];
#pragma unroll
    for (int l = 0; l < MTL; ++l)
#pragma unroll
        for (int n = 0; n < NG; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[l][n][c] = 0.f;

    const int n8 = (cnt + 7) >> 3;
#define FP8_K(G) \
    kloop_fp8<G, MATS, XM, K2, MTL, NG, KS, NSA, NGR>(acc, smem, S, xmat, mat, slice, lr, lc, map, load_stage, side)
    switch (n8 <= 8 ? n8 : (n8 + 1) & ~1) {
        case 1: FP8_K(1); break;
        case 2: FP8_K(2); break;
        case 3: FP8_K(3); break;
        case 4: FP8_K(4); break;
        case 5: if constexpr (NG >= 6) FP8_K(5); break;
        case 6: if constexpr (NG >= 6) FP8_K(6); break;
        case 7: if constexpr (NG >= 8) FP8_K(7); break;
        case 8: if constexpr (NG >= 8) FP8_K(8); break;
        default: if constexpr (NG >= 8) FP8_K(8); break;
    }
#undef FP8_K

#pragma unroll
    for (int rd = 0; rd < C::ROUNDS; ++rd) {
        if (rd) __syncthreads();
        if (ER * rd < cnt) {
#pragma unroll
            for (int n = 0; n < NGR; ++n) {
                const int ng = rd * NGR + n;
                float* E = ep + ((size_t)mat * ER + 8 * n + 2 * t) * LDE + slice * 16 * MTL + g;
#pragma unroll
                for (int l = 0; l < MTL; ++l) {
                    E[l * 16] = acc[l][ng][0];
                    E[LDE + l * 16] = acc[l][ng][1];
                    E[l * 16 + 8] = acc[l][ng][2];
                    E[LDE + l * 16 + 8] = acc[l][ng][3];
                }
            }
        }
        __syncthreads();
        for (int r = warp; r < ER && ER * rd + r < cnt; r += W) {
            const int row = rows_sh[ER * rd + r];
            const int c0 = 4 * lane;
            const size_t col = (size_t)e * N + (a.nb_off + nb) * 128 + c0;
            const float xsc0 = a.xsc0[row];
            float v[4];
            *reinterpret_cast<float4*>(v) = *reinterpret_cast<const float4*>(ep + (size_t)r * LDE + c0);
            tf_exl3::fwht128(v, lane);
            if constexpr (MATS == 2) {
                const float xsc1 = (XM == 2) ? a.xsc1[row] : xsc0;
                float u[4];
                *reinterpret_cast<float4*>(u) = *reinterpret_cast<const float4*>(ep + ((size_t)ER + r) * LDE + c0);
                tf_exl3::fwht128(u, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float gg = fminf(v[j] * xsc0 * HAD * __half2float(a.sv0[col + j]), a.limit);
                    const float uu = fminf(fmaxf(u[j] * xsc1 * HAD * __half2float(a.sv1[col + j]), -a.limit), a.limit);
                    const float act = gg / (1.f + expf(-gg)) * uu;
                    v[j] = act * __half2float(a.sd[col + j]);
                }
                tf_exl3::fwht128(v, lane);
                half2* o = reinterpret_cast<half2*>(a.xd + (size_t)row * N + nb * 128 + c0);
                o[0] = __halves2half2(__float2half_rn(v[0] * HAD), __float2half_rn(v[1] * HAD));
                o[1] = __halves2half2(__float2half_rn(v[2] * HAD), __float2half_rn(v[3] * HAD));
            } else {
                float4 o;
                o.x = v[0] * xsc0 * HAD * __half2float(a.sv0[col + 0]);
                o.y = v[1] * xsc0 * HAD * __half2float(a.sv0[col + 1]);
                o.z = v[2] * xsc0 * HAD * __half2float(a.sv0[col + 2]);
                o.w = v[3] * xsc0 * HAD * __half2float(a.sv0[col + 3]);
                const int y_stride = (a.n_blk_sub > 0) ? (a.n_blk_sub * 128) : N;
                *reinterpret_cast<float4*>(a.y + (size_t)row * y_stride + nb * 128 + c0) = o;
            }
        }
    }
}

__device__ __forceinline__ int ld_rel(const int* p) {
    int v;
    asm volatile("ld.global.relaxed.gpu.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

template <int MATS, int XM, int MTL, int NG, int KS, int NSA, int NGR>
__device__ __forceinline__ void gm3_fp8_body(const ArgsFp8 a) {
    constexpr int BM = NG * 8, W = MATS * (NB / MTL), THREADS = W * 32, RPT = (BM + THREADS - 1) / THREADS;
    constexpr int AHEAD = 5;
    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ int rows_sh[2][BM];
    __shared__ int meta_sh[2][4];
    const int NBLK = (a.n_blk_sub > 0) ? a.n_blk_sub : (a.N >> 7), total = a.npass[0] * NBLK;

    int next = blockIdx.x;
    if (threadIdx.x == 0) {
        const int item = a.ticket ? atomicAdd(a.ticket, 1) : next;
        meta_sh[0][0] = item;
        if (item < total) {
            const int tt = item / NBLK;
            meta_sh[0][1] = a.pe[tt];
            meta_sh[0][2] = a.poff[tt];
            meta_sh[0][3] = a.pcnt[tt];
        }
    }
    next += gridDim.x;
    __syncthreads();
    if (meta_sh[0][0] < total)
        for (int i = threadIdx.x; i < BM; i += THREADS) rows_sh[0][i] = i < meta_sh[0][3] ? a.order[meta_sh[0][2] + i] : -1;
    int cur = 0;
    for (;;) {
        __syncthreads();
        const int item = meta_sh[cur][0];
        if (item >= total) break;
        const int nb = item % NBLK, e = meta_sh[cur][1], cnt = meta_sh[cur][3];
        const int nx = cur ^ 1;
        int claim = 0, pe_v = 0, off_v = 0, cnt_v = 0, rows_v[RPT];
        auto side = [&](int s) {
            if (s == 0) {
                if (threadIdx.x == 0) claim = a.ticket ? atomicAdd(a.ticket, 1) : next;
                next += gridDim.x;
            } else if (s == 1) {
                if (threadIdx.x == 0 && claim < total) {
                    const int tt = claim / NBLK;
                    pe_v = ld_rel(a.pe + tt);
                    off_v = ld_rel(a.poff + tt);
                    cnt_v = ld_rel(a.pcnt + tt);
                }
            } else if (s == 2) {
                if (threadIdx.x == 0) {
                    meta_sh[nx][0] = claim;
                    meta_sh[nx][1] = pe_v;
                    meta_sh[nx][2] = off_v;
                    meta_sh[nx][3] = cnt_v;
                }
            } else if (s == 3) {
                const bool live = meta_sh[nx][0] < total;
                const int o = meta_sh[nx][2], c = meta_sh[nx][3];
#pragma unroll
                for (int j = 0; j < RPT; ++j) {
                    const int i = threadIdx.x + j * THREADS;
                    rows_v[j] = live && i < BM && i < c ? ld_rel(a.order + o + i) : -1;
                }
            } else if (s == 4) {
#pragma unroll
                for (int j = 0; j < RPT; ++j) {
                    const int i = threadIdx.x + j * THREADS;
                    if (i < BM) rows_sh[nx][i] = rows_v[j];
                }
            }
        };
        switch (a.k2e[e]) {
#define FP8_CASE(K) \
    case K: \
        gm3_fp8_item<MATS, XM, K, MTL, NG, KS, RingFp8<MATS, XM, K, MTL, NG, KS, NSA, NGR>::value, NGR>( \
            a, smem, rows_sh[cur], e, cnt, nb, side); \
        break;
            FP8_CASE(2) FP8_CASE(3) FP8_CASE(4) FP8_CASE(5) FP8_CASE(6) FP8_CASE(7) FP8_CASE(8) FP8_CASE(9) FP8_CASE(10) FP8_CASE(12) FP8_CASE(16)
#undef FP8_CASE
            default: break;
        }
        const int S = (a.K >> 4) / KS;
        for (int s = S; s < AHEAD; ++s) {
            __syncthreads();
            side(s);
        }
        cur = nx;
    }
}

template <typename TIN, int MATS>
__device__ __forceinline__ void rot_quant_e4m3_body(const TIN* __restrict__ x, int x_stride, const int* __restrict__ pick,
                                                    const half* __restrict__ suh0, const half* __restrict__ suh1,
                                                    uint8_t* __restrict__ x8_0, uint8_t* __restrict__ x8_1,
                                                    float* __restrict__ xsc0, float* __restrict__ xsc1,
                                                    int K, int slots, int P) {
    const int p = blockIdx.x;
    if (p >= P) return;
    extern __shared__ __align__(16) half sm_xh[];
    __shared__ float sm_max[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = pick[p];
    if (e < 0) {
        if (threadIdx.x == 0) {
            xsc0[p] = 0.0f;
            if constexpr (MATS == 2) xsc1[p] = 0.0f;
        }
        return;
    }
    const TIN* xr = x + (size_t)(p / slots) * x_stride;
    const int nblk = K >> 7;
    const int q = lane & 3, base = lane & ~3;

#pragma unroll
    for (int m = 0; m < MATS; ++m) {
        if (m > 0) __syncthreads();
        const half* suh = (m ? suh1 : suh0) + (size_t)e * K;
        float amax = 0.0f;
        for (int blk = warp; blk < nblk; blk += 8) {
            const int col = blk * 128 + 4 * lane;
            float v[4];
            const uint2 xraw = __ldg(reinterpret_cast<const uint2*>(xr + col));
            if constexpr (sizeof(TIN) == 2 && !std::is_same_v<TIN, __half>) {
                const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&xraw);
                const float2 a0 = __bfloat1622float2(bp[0]), a1 = __bfloat1622float2(bp[1]);
                v[0] = a0.x; v[1] = a0.y; v[2] = a1.x; v[3] = a1.y;
            } else {
                const half2* hp = reinterpret_cast<const half2*>(&xraw);
                const float2 a0 = __half22float2(hp[0]), a1 = __half22float2(hp[1]);
                v[0] = a0.x; v[1] = a0.y; v[2] = a1.x; v[3] = a1.y;
            }
            const uint2 su = __ldg(reinterpret_cast<const uint2*>(suh + col));
            const float2 sa = __half22float2(*reinterpret_cast<const half2*>(&su.x));
            const float2 sb = __half22float2(*reinterpret_cast<const half2*>(&su.y));
            v[0] *= sa.x; v[1] *= sa.y; v[2] *= sb.x; v[3] *= sb.y;
            tf_exl3::fwht128(v, lane);
            const half2 h0 = __floats2half2_rn(v[0] * HAD, v[1] * HAD);
            const half2 h1 = __floats2half2_rn(v[2] * HAD, v[3] * HAD);
            uint2 hu;
            hu.x = *reinterpret_cast<const uint32_t*>(&h0);
            hu.y = *reinterpret_cast<const uint32_t*>(&h1);
            *reinterpret_cast<uint2*>(sm_xh + col) = hu;
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        if (lane == 0) sm_max[warp] = amax;
        __syncthreads();
        if (warp == 0) {
            float mm = (lane < 8) ? sm_max[lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) mm = fmaxf(mm, __shfl_xor_sync(0xffffffffu, mm, off));
            if (lane == 0) {
                const float sc = fmaxf(mm, 1e-12f) / 448.0f;
                sm_max[0] = 1.0f / sc;
                (m ? xsc1 : xsc0)[p] = sc;
            }
        }
        __syncthreads();
        const float inv_s = sm_max[0];
        uint8_t* orow = (m ? x8_1 : x8_0) + (size_t)p * K;
        for (int col = threadIdx.x * 4; col < K; col += 256 * 4) {
            const uint2 raw = *reinterpret_cast<const uint2*>(sm_xh + col);
            const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
            const __nv_fp8_storage_t b0 = __nv_cvt_float_to_fp8(f0.x * inv_s, __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8_storage_t b1 = __nv_cvt_float_to_fp8(f0.y * inv_s, __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8_storage_t b2 = __nv_cvt_float_to_fp8(f1.x * inv_s, __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8_storage_t b3 = __nv_cvt_float_to_fp8(f1.y * inv_s, __NV_SATFINITE, __NV_E4M3);
            const uint32_t pk = (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
            const uint32_t pa = __shfl_sync(0xffffffffu, pk, base | (q >> 1));
            const uint32_t pb = __shfl_sync(0xffffffffu, pk, base | ((q >> 1) + 2));
            *reinterpret_cast<uint32_t*>(orow + col) = (q & 1) ? __byte_perm(pa, pb, 0x7632) : __byte_perm(pa, pb, 0x5410);
        }
    }
}

// PR03 zero-spill BM=128 k2-specialized item & persistent body (with BF16 sc.y support)
template <int MATS, int XM, int K2, int MTL, int NG, int KS, int NSA, int NGR, typename SideFn>
__device__ __forceinline__ void gm_v2_item(
    const ArgsFp8& a, unsigned char* smem, const int* rows_sh, int e,
    int cnt, int nb, SideFn&& side, int mode_dn
) {
    using C = CfgFp8<MATS, XM, K2, MTL, NG, KS, NSA, NGR>;
    constexpr int THREADS = C::THREADS, BM = C::BM, LDA_B = C::LDA_B, LDE = C::LDE, ER = C::ER,
                  CPR = C::CPR, TW = C::TW, W = C::W, PAIRS = NG / 2;
    float* ep = reinterpret_cast<float*>(smem);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int mat = warp / C::WPM, slice = warp % C::WPM;
    const int xmat = XM == 1 ? 0 : mat;
    const int g = lane >> 2, t = lane & 3;
    const int K = a.K, N = a.N, KT = K >> 4, NTILES = N >> 4, S = KT / KS;
    const size_t se = (size_t)KT * NTILES * TW;
    const int lr = (lane & 7) + ((lane >> 4) << 3), lc = (lane >> 3) & 1;
    const LaneMap<K2> map(lane);
    const uint32_t* te0 = a.tp0 ? reinterpret_cast<const uint32_t*>(a.tp0[e]) : a.t0 + (size_t)e * se;
    const uint32_t* te1 = a.tp1 ? reinterpret_cast<const uint32_t*>(a.tp1[e]) : a.t1 + (size_t)e * se;
    const int cnt16 = (cnt + 15) & ~15;

    auto load_stage = [&](int s) {
        unsigned char* st = smem + (size_t)(s % NSA) * C::STAGE;
        uint8_t* ra = st;
        const int k0 = s * KS * 16;
        for (int i = threadIdx.x; i < XM * BM * CPR; i += THREADS) {
            const int m = i / (BM * CPR), r = (i / CPR) % BM, c = i % CPR;
            if (r < cnt16) {
                const int row = rows_sh[r];
                const uint8_t* src = (m ? a.x1 : a.x0) + (size_t)(row < 0 ? 0 : row) * K + k0 + c * 16;
                cp_async16(ra + ((size_t)m * BM + r) * LDA_B + swz<CPR>(r, c) * 16, src, row >= 0);
            }
        }
        uint32_t* rw = reinterpret_cast<uint32_t*>(st + C::A_BYTES);
        constexpr int WCH = MATS * KS * NB * K2;
        for (int i = threadIdx.x; i < WCH; i += THREADS) {
            const int q = i % K2, n = (i / K2) % NB, kk = (i / (K2 * NB)) % KS, m = i / (K2 * NB * KS);
            const uint32_t* src = (m ? te1 : te0) + ((size_t)(s * KS + kk) * NTILES + (a.nb_off + nb) * NB + n) * TW + q * 4;
            cp_async16(rw + ((m * KS + kk) * NB + n) * TW + q * 4, src, true);
        }
    };

    float acc[MTL][NG][4];
#pragma unroll
    for (int l = 0; l < MTL; ++l)
#pragma unroll
        for (int n = 0; n < NG; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[l][n][c] = 0.0f;

#pragma unroll
    for (int s = 0; s < NSA - 1; ++s) {
        if (s < S) load_stage(s);
        cp_commit();
    }
    cp_wait<NSA - 2>();
    __syncthreads();

    for (int s = 0; s < S; ++s) {
        side(s, S);
        if (s + NSA - 1 < S) load_stage(s + NSA - 1);
        cp_commit();
        const unsigned char* st = smem + (size_t)(s % NSA) * C::STAGE;
        const uint8_t* A = st + (size_t)xmat * BM * LDA_B;
        const uint32_t* Wd = reinterpret_cast<const uint32_t*>(st + C::A_BYTES) + (size_t)mat * KS * NB * TW + slice * MTL * TW;
#pragma unroll
        for (int kq = 0; kq < KS / 2; ++kq) {
            uint32_t af[MTL][4];
#pragma unroll
            for (int l = 0; l < MTL; ++l) {
                decode_a_e4m3<K2>(Wd + ((2 * kq + 0) * NB + l) * TW,
                                  Wd + ((2 * kq + 1) * NB + l) * TW, map, af[l]);
            }
            const int chunk = swz<CPR>(lr, 2 * kq + lc);
#pragma unroll
            for (int np = 0; np < PAIRS; ++np) {
                if (16 * np < cnt) {
                    uint32_t b[4];
                    ldmatrix4(b, A + (16 * np + lr) * LDA_B + chunk * 16);
#pragma unroll
                    for (int l = 0; l < MTL; ++l) {
                        mma16832_e4m3(acc[l][2 * np + 0], af[l], b[0], b[1]);
                        mma16832_e4m3(acc[l][2 * np + 1], af[l], b[2], b[3]);
                    }
                }
            }
        }
        cp_wait<NSA - 2>();
        __syncthreads();
    }

#pragma unroll
    for (int rd = 0; rd < C::ROUNDS; ++rd) {
        if (rd) __syncthreads();
        if (ER * rd < cnt) {
#pragma unroll
            for (int n = 0; n < NGR; ++n) {
                const int ng = rd * NGR + n;
                float* E = ep + ((size_t)mat * ER + 8 * n + 2 * t) * LDE + slice * 16 * MTL + g;
#pragma unroll
                for (int l = 0; l < MTL; ++l) {
                    E[l * 16] = acc[l][ng][0];
                    E[LDE + l * 16] = acc[l][ng][1];
                    E[l * 16 + 8] = acc[l][ng][2];
                    E[LDE + l * 16 + 8] = acc[l][ng][3];
                }
            }
        }
        __syncthreads();
        for (int r = warp; r < ER && ER * rd + r < cnt; r += W) {
            const int row = rows_sh[ER * rd + r];
            const int c0 = 4 * lane;
            const size_t col = (size_t)e * N + (a.nb_off + nb) * 128 + c0;
            const float xsc0 = a.xsc0[row];
            float v[4];
            *reinterpret_cast<float4*>(v) = *reinterpret_cast<const float4*>(ep + (size_t)r * LDE + c0);
            tf_exl3::fwht128(v, lane);
            if constexpr (MATS == 2) {
                const float xsc1 = (XM == 2) ? a.xsc1[row] : xsc0;
                float u[4];
                *reinterpret_cast<float4*>(u) = *reinterpret_cast<const float4*>(ep + ((size_t)ER + r) * LDE + c0);
                tf_exl3::fwht128(u, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float gg = fminf(v[j] * xsc0 * HAD * __half2float(a.sv0[col + j]), a.limit);
                    const float uu = fminf(fmaxf(u[j] * xsc1 * HAD * __half2float(a.sv1[col + j]), -a.limit), a.limit);
                    const float act = gg / (1.f + expf(-gg)) * uu;
                    v[j] = act * __half2float(a.sd[col + j]);
                }
                tf_exl3::fwht128(v, lane);
                half2* o = reinterpret_cast<half2*>(a.xd + (size_t)row * N + nb * 128 + c0);
                o[0] = __halves2half2(__float2half_rn(v[0] * HAD), __float2half_rn(v[1] * HAD));
                o[1] = __halves2half2(__float2half_rn(v[2] * HAD), __float2half_rn(v[3] * HAD));
            } else {
                const float sc_tot = xsc0 * HAD;
                float4 o;
                o.x = v[0] * sc_tot * __half2float(a.sv0[col + 0]);
                o.y = v[1] * sc_tot * __half2float(a.sv0[col + 1]);
                o.z = v[2] * sc_tot * __half2float(a.sv0[col + 2]);
                o.w = v[3] * sc_tot * __half2float(a.sv0[col + 3]);
                if (mode_dn == 2) {
                    __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(a.y) + (size_t)row * N + (a.nb_off + nb) * 128 + c0;
                    const __nv_bfloat162 p0 = __floats2bfloat162_rn(o.x, o.y);
                    const __nv_bfloat162 p1 = __floats2bfloat162_rn(o.z, o.w);
                    *reinterpret_cast<uint2*>(yb) = make_uint2(*reinterpret_cast<const uint32_t*>(&p0), *reinterpret_cast<const uint32_t*>(&p1));
                } else {
                    const int y_stride = (a.n_blk_sub > 0) ? (a.n_blk_sub * 128) : N;
                    *reinterpret_cast<float4*>(a.y + (size_t)row * y_stride + nb * 128 + c0) = o;
                }
            }
        }
    }
}

template <int MATS, int XM, int K2, int MTL, int NG, int KS, int NSA, int NGR>
__device__ __forceinline__ void gm_v2_body(const ArgsFp8 a, int mode_dn) {
    constexpr int BM = NG * 8, W = MATS * (NB / MTL), THREADS = W * 32, RPT = (BM + THREADS - 1) / THREADS;
    constexpr int AHEAD = 5;
    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ int rows_sh[2][BM];
    __shared__ int meta_sh[2][4];
    const int NBLK = (a.n_blk_sub > 0) ? a.n_blk_sub : (a.N >> 7), total = a.npass[0] * NBLK;

    int next = blockIdx.x;
    if (threadIdx.x == 0) {
        const int item = a.ticket ? atomicAdd(a.ticket, 1) : next;
        meta_sh[0][0] = item;
        if (item < total) {
            const int tt = item / NBLK;
            const int e = a.pe[tt];
            meta_sh[0][1] = e;
            meta_sh[0][2] = (a.k2e[e] == K2) ? a.pcnt[tt] : 0;
            meta_sh[0][3] = item % NBLK;
        }
    }
    __syncthreads();
    if (meta_sh[0][0] < total && meta_sh[0][2] > 0) {
        const int tt = meta_sh[0][0] / NBLK;
        const int off = a.poff[tt], cnt = meta_sh[0][2], cnt16 = (cnt + 15) & ~15;
        for (int r = threadIdx.x; r < cnt16; r += THREADS)
            rows_sh[0][r] = (r < cnt) ? a.order[off + r] : -1;
    }
    __syncthreads();

    int cur = 0;
    while (meta_sh[cur][0] < total) {
        const int e = meta_sh[cur][1], cnt = meta_sh[cur][2], nb = meta_sh[cur][3];
        const int nxt = cur ^ 1;
        auto load_rows_nxt = [&](int lo, int hi) {
            if (meta_sh[nxt][0] < total && meta_sh[nxt][2] > 0) {
                const int tt = meta_sh[nxt][0] / NBLK;
                const int off = a.poff[tt], nc = meta_sh[nxt][2], nc16 = (nc + 15) & ~15;
                for (int r = lo + threadIdx.x; r < hi && r < nc16; r += THREADS)
                    rows_sh[nxt][r] = (r < nc) ? a.order[off + r] : -1;
            }
        };
        if (cnt > 0) {
            gm_v2_item<MATS, XM, K2, MTL, NG, KS, NSA, NGR>(
                a, smem, rows_sh[cur], e, cnt, nb,
                [&](int s, int S) {
                    if (s == 0) {
                        if (threadIdx.x == 0) {
                            int item = total;
                            if (a.ticket) {
                                item = atomicAdd(a.ticket, 1);
                                while (item < total && a.k2e[a.pe[item / NBLK]] != K2) item = atomicAdd(a.ticket, 1);
                            } else {
                                next += gridDim.x;
                                item = next;
                            }
                            meta_sh[nxt][0] = item;
                            if (item < total) {
                                const int tt = item / NBLK;
                                const int ne = a.pe[tt];
                                meta_sh[nxt][1] = ne;
                                meta_sh[nxt][2] = (a.k2e[ne] == K2) ? a.pcnt[tt] : 0;
                                meta_sh[nxt][3] = item % NBLK;
                            }
                        }
                        if (S <= 1) { __syncthreads(); load_rows_nxt(0, BM); }
                    } else if (s <= AHEAD) {
                        const int span = AHEAD - 1;
                        const int chunk_r = (BM + span - 1) / span;
                        if (S <= AHEAD && s == S - 1) {
                            load_rows_nxt((s - 1) * chunk_r, BM);
                        } else {
                            load_rows_nxt((s - 1) * chunk_r, s * chunk_r);
                        }
                    }
                },
                mode_dn);
        } else {
            if (threadIdx.x == 0) {
                int item = total;
                if (a.ticket) {
                    item = atomicAdd(a.ticket, 1);
                    while (item < total && a.k2e[a.pe[item / NBLK]] != K2) item = atomicAdd(a.ticket, 1);
                } else {
                    next += gridDim.x;
                    item = next;
                }
                meta_sh[nxt][0] = item;
                if (item < total) {
                    const int tt = item / NBLK;
                    const int ne = a.pe[tt];
                    meta_sh[nxt][1] = ne;
                    meta_sh[nxt][2] = (a.k2e[ne] == K2) ? a.pcnt[tt] : 0;
                    meta_sh[nxt][3] = item % NBLK;
                }
            }
            __syncthreads();
            load_rows_nxt(0, BM);
        }
        __syncthreads();
        cur = nxt;
    }
}

}  // namespace dsv41_x3gm_fp8

// C-linkage entrypoints (zero mangling ambiguity across Zig / fatbin)

extern "C" {
#define DEF_FP8_GU_BM160(K2) \
__global__ void __launch_bounds__(512, 1) \
w10_gu160_k##K2(dsv41_x3gm_fp8::ArgsFp8 a) { \
    dsv41_x3gm_fp8::gm_v2_body<2, 2, K2, 1, 20, 4, 2, 4>(a, 0); \
}

DEF_FP8_GU_BM160(6)
DEF_FP8_GU_BM160(16)

// Exact 32-bit word comparisons, including signed zero. A word contains
// two FP16/BF16s, four E4M3 values or one scale. No sampled positions.
__global__ void w10_gu160_compare(const unsigned* ref, const unsigned* got,
                                    int words, int kind, unsigned* errors) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= words) return;
    const unsigned u = got[i];
    if (u != ref[i]) atomicAdd(errors + kind, 1u);
    bool bad = false;
    if (kind == 1) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) bad |= ((u >> (8*j)) & 127u) == 127u;
    } else if (kind == 2) {
        bad = !isfinite(__uint_as_float(u));
    } else {
        const unsigned mask = kind == 0 ? 0x7c00u : 0x7f80u;
        bad = (u & mask) == mask || ((u >> 16) & mask) == mask;
    }
    if (bad) atomicAdd(errors + 5, 1u);
}
}
