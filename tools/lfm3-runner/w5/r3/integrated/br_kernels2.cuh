// w5/batchrows v2: unified fp16 "xpk4" packed-activation layout + row-batched kernels to NT=10
// (m up to 80). Included after lfm3_mix.cu (helpers) and br_kernels.cuh. No canonical edits.
#pragma once

// ---------------- xpk4 layout (one packed layout for W4 and W8 row kernels) ----------------
// xpk4[(chunk * KPS + kp) * 32 + lane] uint4; chunk = tok >> 3; lane = (tok & 7) * 4 + t;
// KPS = K / 32; words: x = half2(k=32kp+2t,+1), y = half2(32kp+8+2t,+1),
//                      z = half2(32kp+16+2t,+1), w = half2(32kp+24+2t,+1)  (fp16, bf16->f32->f16 rn)
// A pair of k16 mma steps shares one 16-byte load (x,y = step 2kp, z,w = step 2kp+1).
// Buffer bytes = NT * 16 * K (same as the r3 xpk layout, so the existing xpk buffers fit).
__device__ __forceinline__ void xpk4_put(__half* xpk4, int kps, int tok, int k, bf16 v) {
    const int chunk = tok >> 3, t8 = tok & 7, kp = k >> 5;
    const int tt = (k & 7) >> 1, word = (k >> 3) & 3, hf = k & 1;
    const size_t idx = ((((size_t)chunk * kps + kp) * 32 + t8 * 4 + tt) * 4 + word) * 2 + hf;
    xpk4[idx] = __float2half_rn(b2f(v));
}
__global__ void k_pack_xpk4_br(const bf16* __restrict__ x, int ldx, int m, int k, __half* __restrict__ xpk4) {
    const int kps = k >> 5;
    const size_t n = (size_t)m * k;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const int tok = (int)(i / (size_t)k), kk = (int)(i - (size_t)tok * k);
        xpk4_put(xpk4, kps, tok, kk, x[((size_t)tok * ldx) + kk]);
    }
}
// pack from a bf16 activation buffer of row stride ldx into xpk4 (rows >= m are zeroed by memset)
__device__ __forceinline__ uint32_t f16h2_to_bf16h2(uint32_t v) {  // exact round-trip for bf16-origin values
    const float2 f = __half22float2(*reinterpret_cast<__half2*>(&v));
    const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&b);
}

// ---------------- Q8 row-batched kernel on xpk4 (NT <= 10) ----------------
// Same per-row arithmetic/reduction order as r3 k_q8v_px2t (bit-identical for NT == 1 and for
// rows 0..7 of any NT when NW == 4, TPB == 2). Every 128-k group's 4 uint4 weight words feed
// 2 ksteps x NT mma; one xpk4 uint4 per (chunk, kp) covers both ksteps.
template <int NW, int TPB, int NT, int PF, int MINB = (NW * TPB == 4 ? 4 : 2)>
__global__ void __launch_bounds__(NW * 32 * TPB, MINB)
k_q8v_x4(const uint4* __restrict__ q, const bf16* __restrict__ s, int K, const uint4* __restrict__ xpk4,
         float* __restrict__ y, int ldy, int m, int tiles) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int half = warp / NW, wl = warp % NW;
    const int r = blockIdx.x * TPB + half;
    const bool ok = r < tiles;
    const int g = lane >> 2, t = lane & 3;
    const int groups = K >> 7, KPS = K >> 5;
    const int gb = wl * groups / NW, ge = (wl + 1) * groups / NW;
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    if (ok && gb < ge) {
        const uint4* qp = q + (size_t)r * (K >> 5) * 32 + lane;
        const bf16* sp = s + (size_t)r * groups * 16;
        uint4 wa[4], wb[4];
        bf16 sa_g = __float2bfloat16(0.f), sa_8 = sa_g, sb_g = sa_g, sb_8 = sa_g;
        if (PF) {
#pragma unroll
            for (int i = 0; i < 4; i++) wa[i] = ldg_stream_v2(qp + (size_t)(gb * 4 + i) * 32);
            sa_g = sp[gb * 16 + g]; sa_8 = sp[gb * 16 + g + 8];
        }
        for (int gi = gb; gi < ge; gi++) {
            uint4 w[4];
            if (PF) {
                if (gi + 1 < ge) {
#pragma unroll
                    for (int i = 0; i < 4; i++) wb[i] = ldg_stream_v2(qp + (size_t)((gi + 1) * 4 + i) * 32);
                    sb_g = sp[(gi + 1) * 16 + g]; sb_8 = sp[(gi + 1) * 16 + g + 8];
                }
#pragma unroll
                for (int i = 0; i < 4; i++) w[i] = wa[i];
            } else {
#pragma unroll
                for (int i = 0; i < 4; i++) w[i] = ldg_stream_v2(qp + (size_t)(gi * 4 + i) * 32);
                sa_g = sp[gi * 16 + g]; sa_8 = sp[gi * 16 + g + 8];
            }
            const float sg = __bfloat162float(sa_g), sg8 = __bfloat162float(sa_8);
            float c[NT][4];
#pragma unroll
            for (int nt = 0; nt < NT; nt++) c[nt][0] = c[nt][1] = c[nt][2] = c[nt][3] = 0.f;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint32_t u0 = w[i].x ^ 0x80808080u, u1 = w[i].y ^ 0x80808080u;
                const uint32_t u2 = w[i].z ^ 0x80808080u, u3 = w[i].w ^ 0x80808080u;
                const uint32_t a0[4] = {q8_i2_v2(u0, 0x4240u), q8_i2_v2(u1, 0x4240u),
                                        q8_i2_v2(u0, 0x4341u), q8_i2_v2(u1, 0x4341u)};
                const uint32_t a1[4] = {q8_i2_v2(u2, 0x4240u), q8_i2_v2(u3, 0x4240u),
                                        q8_i2_v2(u2, 0x4341u), q8_i2_v2(u3, 0x4341u)};
#pragma unroll
                for (int nt = 0; nt < NT; nt++) {
                    const uint4 b = xpk4[((size_t)nt * KPS + gi * 4 + i) * 32 + lane];
                    float cc[4] = {0.f, 0.f, 0.f, 0.f};
                    mma_f16_v2(cc, a0, b.x, b.y);
                    c[nt][0] += cc[0]; c[nt][1] += cc[1]; c[nt][2] += cc[2]; c[nt][3] += cc[3];
                    float cd[4] = {0.f, 0.f, 0.f, 0.f};
                    mma_f16_v2(cd, a1, b.z, b.w);
                    c[nt][0] += cd[0]; c[nt][1] += cd[1]; c[nt][2] += cd[2]; c[nt][3] += cd[3];
                }
            }
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                acc[nt][0] += c[nt][0] * sg; acc[nt][1] += c[nt][1] * sg;
                acc[nt][2] += c[nt][2] * sg8; acc[nt][3] += c[nt][3] * sg8;
            }
            if (PF) {
#pragma unroll
                for (int i = 0; i < 4; i++) wa[i] = wb[i];
                sa_g = sb_g; sa_8 = sb_8;
            }
        }
    }
    __shared__ float red[TPB][NW][32][NT][4];
    if (ok) {
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++) red[half][wl][lane][nt][i] = acc[nt][i];
    }
    __syncthreads();
    if (!ok || wl != 0) return;
#pragma unroll
    for (int ww = 1; ww < NW; ww++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[nt][i] += red[half][ww][lane][nt][i];
    const int row0 = r * 16;
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
        const int n0 = 8 * nt + 2 * t, n1 = n0 + 1;
        if (n0 < m) { y[(size_t)n0 * ldy + row0 + g] = acc[nt][0]; y[(size_t)n0 * ldy + row0 + g + 8] = acc[nt][2]; }
        if (n1 < m) { y[(size_t)n1 * ldy + row0 + g] = acc[nt][1]; y[(size_t)n1 * ldy + row0 + g + 8] = acc[nt][3]; }
    }
}

// ---------------- Q8 split-K row kernel on xpk4 ----------------
// grid = (tiles, SPLIT): each block owns one 16-row tile and 1/SPLIT of K; partials are
// written to part[(s * m + tok) * ldy + col] and summed in order by k_q8v_red. Raises the
// block count for the 128-193 tile shapes (w2, qkvg, out_proj, op) - not bit-identical to
// the single-block K order (sum of SPLIT fp32 parts instead), max rel diff ~1e-6.
template <int NW, int SPLIT, int NT>
__global__ void __launch_bounds__(NW * 32, (NW == 4 ? 4 : 2))
k_q8v_x4sp(const uint4* __restrict__ q, const bf16* __restrict__ s, int K, const uint4* __restrict__ xpk4,
           float* __restrict__ part, int ldy, int m, int tiles) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x, sp = blockIdx.y;
    const int g = lane >> 2, t = lane & 3;
    const int groups = K >> 7, KPS = K >> 5, gs = groups / SPLIT;
    const int wl = warp;
    const int gb = sp * gs + wl * gs / NW, ge = sp * gs + (wl + 1) * gs / NW;
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    if (gb < ge) {
        const uint4* qp = q + (size_t)r * (K >> 5) * 32 + lane;
        const bf16* sp_ = s + (size_t)r * groups * 16;
        for (int gi = gb; gi < ge; gi++) {
            uint4 w[4];
#pragma unroll
            for (int i = 0; i < 4; i++) w[i] = ldg_stream_v2(qp + (size_t)(gi * 4 + i) * 32);
            const float sg = __bfloat162float(sp_[gi * 16 + g]), sg8 = __bfloat162float(sp_[gi * 16 + g + 8]);
            float c[NT][4];
#pragma unroll
            for (int nt = 0; nt < NT; nt++) c[nt][0] = c[nt][1] = c[nt][2] = c[nt][3] = 0.f;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint32_t u0 = w[i].x ^ 0x80808080u, u1 = w[i].y ^ 0x80808080u;
                const uint32_t u2 = w[i].z ^ 0x80808080u, u3 = w[i].w ^ 0x80808080u;
                const uint32_t a0[4] = {q8_i2_v2(u0, 0x4240u), q8_i2_v2(u1, 0x4240u),
                                        q8_i2_v2(u0, 0x4341u), q8_i2_v2(u1, 0x4341u)};
                const uint32_t a1[4] = {q8_i2_v2(u2, 0x4240u), q8_i2_v2(u3, 0x4240u),
                                        q8_i2_v2(u2, 0x4341u), q8_i2_v2(u3, 0x4341u)};
#pragma unroll
                for (int nt = 0; nt < NT; nt++) {
                    const uint4 b = xpk4[((size_t)nt * KPS + gi * 4 + i) * 32 + lane];
                    float cc[4] = {0.f, 0.f, 0.f, 0.f};
                    mma_f16_v2(cc, a0, b.x, b.y);
                    c[nt][0] += cc[0]; c[nt][1] += cc[1]; c[nt][2] += cc[2]; c[nt][3] += cc[3];
                    float cd[4] = {0.f, 0.f, 0.f, 0.f};
                    mma_f16_v2(cd, a1, b.z, b.w);
                    c[nt][0] += cd[0]; c[nt][1] += cd[1]; c[nt][2] += cd[2]; c[nt][3] += cd[3];
                }
            }
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                acc[nt][0] += c[nt][0] * sg; acc[nt][1] += c[nt][1] * sg;
                acc[nt][2] += c[nt][2] * sg8; acc[nt][3] += c[nt][3] * sg8;
            }
        }
    }
    __shared__ float red[NW][32][NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
#pragma unroll
        for (int i = 0; i < 4; i++) red[warp][lane][nt][i] = acc[nt][i];
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int ww = 1; ww < NW; ww++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[nt][i] += red[ww][lane][nt][i];
    const int row0 = r * 16;
    float* dst = part + (size_t)sp * m * ldy;
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
        const int n0 = 8 * nt + 2 * t, n1 = n0 + 1;
        if (n0 < m) { dst[(size_t)n0 * ldy + row0 + g] = acc[nt][0]; dst[(size_t)n0 * ldy + row0 + g + 8] = acc[nt][2]; }
        if (n1 < m) { dst[(size_t)n1 * ldy + row0 + g] = acc[nt][1]; dst[(size_t)n1 * ldy + row0 + g + 8] = acc[nt][3]; }
    }
}
template <int SPLIT>
__global__ void k_q8v_red(const float* __restrict__ part, float* __restrict__ y, int m, int ldy) {
    const size_t n = (size_t)m * ldy;
    const size_t stride = (size_t)blockDim.x * 4;
    for (size_t i = (size_t)blockIdx.x * stride + threadIdx.x * 4; i < n; i += (size_t)gridDim.x * stride) {
        if (i + 4 <= n) {
            float4 a = *(const float4*)(part + i);
#pragma unroll
            for (int sp = 1; sp < SPLIT; sp++) {
                const float4 b = *(const float4*)(part + (size_t)sp * n + i);
                a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
            }
            *(float4*)(y + i) = a;
        } else {
            for (size_t j = i; j < n && j < i + 4; j++) {
                float v = part[j];
#pragma unroll
                for (int sp = 1; sp < SPLIT; sp++) v += part[(size_t)sp * n + j];
                y[j] = v;
            }
        }
    }
}

// ---------------- W4 row-batched kernel on xpk4 (w13g GLU, head) ----------------
// Same per-row arithmetic as r3 k_w4v / lib gemv_w4_kernel (bf16 A dequant + bf16 scale,
// mma bf16 -> fp32 accumulate in k order). B comes from the shared fp16 xpk4 layout and is
// converted fp16->bf16 in flight (exact for bf16-origin values: bf16->f16 is lossless).
//   TW: 16-row tiles per block (warps split K over one tile set, B shared across TW tiles)
//   D : 0 = load weights per group, 1 = prefetch next group
//   YPK: 0 = bf16 act / float y, 1 = also pack r3 fp16 xpk (uint2/kstep), 2 = pack xpk4
template <int NW, int N, int MINB, bool GLU, int NT, int D, int TW, int YPK = 0>
__global__ void __launch_bounds__(NW * 32, MINB)
k_w4v_p4(const uint4* __restrict__ q, const bf16* __restrict__ s, const uint4* __restrict__ xpk4,
         float* __restrict__ y, int ldy, int m, int tiles, __half* __restrict__ ypk) {
    constexpr int K = NW * N * 128;
    constexpr int KPS = K >> 5;
    const int base_tile = blockIdx.x * TW;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    bool valid[TW];
    const uint4* qp[TW];
    const bf16* sp[TW];
#pragma unroll
    for (int tw = 0; tw < TW; tw++) {
        valid[tw] = base_tile + tw < tiles;
        const int rt = valid[tw] ? base_tile + tw : 0;
        qp[tw] = q + (size_t)rt * (K >> 6) * 32 + lane;
        sp[tw] = s + (size_t)rt * (K >> 7) * 16;
    }
    float acc[TW][NT][4];
#pragma unroll
    for (int tw = 0; tw < TW; tw++)
#pragma unroll
        for (int j = 0; j < NT; j++) acc[tw][j][0] = acc[tw][j][1] = acc[tw][j][2] = acc[tw][j][3] = 0.f;
    uint4 w0[TW], w1[TW];
    bf16 s0[TW], s8[TW];
    if (D) {
#pragma unroll
        for (int tw = 0; tw < TW; tw++) {
            w0[tw] = ldg_stream_v2(qp[tw] + (size_t)(2 * (warp * N)) * 32);
            w1[tw] = ldg_stream_v2(qp[tw] + (size_t)(2 * (warp * N) + 1) * 32);
            s0[tw] = sp[tw][(warp * N) * 16 + g];
            s8[tw] = sp[tw][(warp * N) * 16 + g + 8];
        }
    }
#pragma unroll
    for (int i = 0; i < N; i++) {
        uint4 cw0[TW], cw1[TW];
        bf16 cs0[TW], cs8[TW];
        if (D) {
#pragma unroll
            for (int tw = 0; tw < TW; tw++) { cw0[tw] = w0[tw]; cw1[tw] = w1[tw]; cs0[tw] = s0[tw]; cs8[tw] = s8[tw]; }
            if (i + 1 < N) {
#pragma unroll
                for (int tw = 0; tw < TW; tw++) {
                    w0[tw] = ldg_stream_v2(qp[tw] + (size_t)(2 * (warp * N + i + 1)) * 32);
                    w1[tw] = ldg_stream_v2(qp[tw] + (size_t)(2 * (warp * N + i + 1) + 1) * 32);
                    s0[tw] = sp[tw][(warp * N + i + 1) * 16 + g];
                    s8[tw] = sp[tw][(warp * N + i + 1) * 16 + g + 8];
                }
            }
        } else {
#pragma unroll
            for (int tw = 0; tw < TW; tw++) {
                cw0[tw] = ldg_stream_v2(qp[tw] + (size_t)(2 * (warp * N + i)) * 32);
                cw1[tw] = ldg_stream_v2(qp[tw] + (size_t)(2 * (warp * N + i) + 1) * 32);
                cs0[tw] = sp[tw][(warp * N + i) * 16 + g];
                cs8[tw] = sp[tw][(warp * N + i) * 16 + g + 8];
            }
        }
#pragma unroll
        for (int kp = 0; kp < 4; kp++) {
            if constexpr (TW == 1) {
                const uint32_t words[8] = {cw0[0].x, cw0[0].y, cw0[0].z, cw0[0].w,
                                           cw1[0].x, cw1[0].y, cw1[0].z, cw1[0].w};
                const __nv_bfloat162 sg = __bfloat162bfloat162(cs0[0]);
                const __nv_bfloat162 sg8 = __bfloat162bfloat162(cs8[0]);
                uint32_t a0[4], a1[4];
                dequant_w4_v2(words[2 * kp], a0);
                dequant_w4_v2(words[2 * kp + 1], a1);
#pragma unroll
                for (int qq = 0; qq < 4; qq++) {
                    __nv_bfloat162 h0 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a0[qq]), (qq & 1) ? sg8 : sg);
                    a0[qq] = *reinterpret_cast<uint32_t*>(&h0);
                    __nv_bfloat162 h1 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a1[qq]), (qq & 1) ? sg8 : sg);
                    a1[qq] = *reinterpret_cast<uint32_t*>(&h1);
                }
                if (valid[0]) {
#pragma unroll
                    for (int nt = 0; nt < NT; nt++) {
                        uint4 v = xpk4[((size_t)nt * KPS + (warp * N + i) * 4 + kp) * 32 + lane];
                        v.x = f16h2_to_bf16h2(v.x); v.y = f16h2_to_bf16h2(v.y);
                        v.z = f16h2_to_bf16h2(v.z); v.w = f16h2_to_bf16h2(v.w);
                        mma_bf16_v2(acc[0][nt], a0, v.x, v.y);
                        mma_bf16_v2(acc[0][nt], a1, v.z, v.w);
                    }
                }
            } else {
                uint4 b[NT];
#pragma unroll
                for (int nt = 0; nt < NT; nt++) {
                    uint4 v = xpk4[((size_t)nt * KPS + (warp * N + i) * 4 + kp) * 32 + lane];
                    v.x = f16h2_to_bf16h2(v.x); v.y = f16h2_to_bf16h2(v.y);
                    v.z = f16h2_to_bf16h2(v.z); v.w = f16h2_to_bf16h2(v.w);
                    b[nt] = v;
                }
#pragma unroll
                for (int tw = 0; tw < TW; tw++) {
                    if (!valid[tw]) continue;
                    const __nv_bfloat162 sg = __bfloat162bfloat162(cs0[tw]);
                    const __nv_bfloat162 sg8 = __bfloat162bfloat162(cs8[tw]);
                    const uint32_t words[8] = {cw0[tw].x, cw0[tw].y, cw0[tw].z, cw0[tw].w,
                                               cw1[tw].x, cw1[tw].y, cw1[tw].z, cw1[tw].w};
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        uint32_t a[4];
                        dequant_w4_v2(words[2 * kp + h], a);
#pragma unroll
                        for (int qq = 0; qq < 4; qq++) {
                            __nv_bfloat162 hh = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a[qq]), (qq & 1) ? sg8 : sg);
                            a[qq] = *reinterpret_cast<uint32_t*>(&hh);
                        }
#pragma unroll
                        for (int nt = 0; nt < NT; nt++)
                            mma_bf16_v2(acc[tw][nt], a, h ? b[nt].z : b[nt].x, h ? b[nt].w : b[nt].y);
                    }
                }
            }
        }
    }
    __shared__ float red[NW][32][TW][NT][4];
#pragma unroll
    for (int tw = 0; tw < TW; tw++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++) red[warp][lane][tw][nt][i] = acc[tw][nt][i];
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int w = 1; w < NW; w++)
#pragma unroll
        for (int tw = 0; tw < TW; tw++)
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
#pragma unroll
                for (int i = 0; i < 4; i++) acc[tw][nt][i] += red[w][lane][tw][nt][i];
#pragma unroll
    for (int tw = 0; tw < TW; tw++) {
        if (!valid[tw]) continue;
        const int row0 = (base_tile + tw) * 16;
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            const int n0 = 8 * nt + 2 * t, n1 = n0 + 1;
            if constexpr (GLU) {
                const int col = row0 / 2 + g;
                bf16* actb = reinterpret_cast<bf16*>(y);
                const float v0 = silu_v2(acc[tw][nt][0]) * acc[tw][nt][2];
                const float v1 = silu_v2(acc[tw][nt][1]) * acc[tw][nt][3];
                const bf16 o0 = __float2bfloat16(v0), o1 = __float2bfloat16(v1);
                const float v0n = __shfl_down_sync(0xffffffffu, v0, 4);
                const float v1n = __shfl_down_sync(0xffffffffu, v1, 4);
                const bf16 o0n = __float2bfloat16(v0n), o1n = __float2bfloat16(v1n);
                if (YPK == 0) {
                    if (n0 < m) actb[(size_t)n0 * ldy + col] = o0;
                    if (n1 < m) actb[(size_t)n1 * ldy + col] = o1;
                }
                if (YPK == 1 && (g & 1) == 0) {
                    const int KS = ldy >> 4, ks = col >> 4, hf = (col >> 3) & 1, ttx = (col & 7) >> 1;
                    uint32_t* xw = reinterpret_cast<uint32_t*>(ypk);
                    if (n0 < m) xw[((((size_t)nt * KS + ks) * 32 + (n0 & 7) * 4 + ttx) * 2 + hf)] =
                        h2_from_bf16_pair_v2(o0, o0n);
                    if (n1 < m) xw[((((size_t)nt * KS + ks) * 32 + (n1 & 7) * 4 + ttx) * 2 + hf)] =
                        h2_from_bf16_pair_v2(o1, o1n);
                }
                if (YPK == 2 && (g & 1) == 0) {
                    const int KPS4 = ldy >> 5, kp = col >> 5, wd = (col >> 3) & 3, ttx = (col & 7) >> 1;
                    uint32_t* xw = reinterpret_cast<uint32_t*>(ypk);
                    if (n0 < m) xw[((((size_t)nt * KPS4 + kp) * 32 + (n0 & 7) * 4 + ttx) * 4 + wd)] =
                        h2_from_bf16_pair_v2(o0, o0n);
                    if (n1 < m) xw[((((size_t)nt * KPS4 + kp) * 32 + (n1 & 7) * 4 + ttx) * 4 + wd)] =
                        h2_from_bf16_pair_v2(o1, o1n);
                }
            } else {
                if (n0 < m) { y[(size_t)n0 * ldy + row0 + g] = acc[tw][nt][0]; y[(size_t)n0 * ldy + row0 + g + 8] = acc[tw][nt][2]; }
                if (n1 < m) { y[(size_t)n1 * ldy + row0 + g] = acc[tw][nt][1]; y[(size_t)n1 * ldy + row0 + g + 8] = acc[tw][nt][3]; }
            }
        }
    }
}
