// kv4_direct_kernels.cuh — direct packed-4bit KV attention (W5/attn4 prototype).
//
// Reads the packed KV4 rows directly ([slot][NKV][72 B] = 64 nibble bytes + 4 fp16
// group scales) and dequantizes on the fly into the attention shared-memory tiles,
// eliminating the per-slot BF16 staging cache (M.kv4_sk / M.kv4_sv) and the
// whole-prefix k_kv4_dequant_layer launch for full-attention (kind==1) layers.
//
// Included from lfm3_mix_serveN.cu after mma_bf16_f / ldm_x4b / ldm_x2_tb are
// defined; expects the constants NKV, HD, KV4_ROW, NHEADS, HID, QKVG_N, EPS and
// helpers b2f/f2b, warp_sum, warp_maxf, f2b, mma_bf16_f, ldm_x4b, ldm_x2_tb.

// Decode one 32-dim group of a packed KV4 row into 32 bf16 values.
// row layout: bytes [0..63] nibbles (dim d -> byte d>>1, low nibble even dim),
//             bytes [64..71] 4 x fp16 group scale (group = d>>5).
__device__ __forceinline__ void kv4d_deq_group(const uint8_t* row, const uint8_t* srow, int grp, bf16 out32[32]) {
    const uint8_t* p = row + grp * 16;
    uint32_t w[4];
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0) {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(p);
        w[0] = p32[0]; w[1] = p32[1]; w[2] = p32[2]; w[3] = p32[3];
    } else {
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
        #pragma unroll
        for (int i = 0; i < 4; i++) w[i] = (uint32_t)p16[2 * i] | ((uint32_t)p16[2 * i + 1] << 16);
    }
    float sc = kv4d_get_scale(row, srow, grp);
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        uint32_t byte = (w[i >> 2] >> ((i & 3) * 8)) & 0xffu;
        out32[2 * i]     = f2b(((float)(byte & 15u) - 7.5f) * sc);
        out32[2 * i + 1] = f2b(((float)(byte >> 4) - 7.5f) * sc);
    }
}

// Quantize + pack one 128-dim head row from the fused-prep warp layout:
// lane l holds dims l, l+32, l+64, l+96 (one per 32-dim group).
// Matches k_attn_prep_batch (kind==1, d_kvq4==1) bit-exactly:
//   km = max_lane |v|; sc = km*(1/7.5f); q = rint(v/sc + 7.5) clamped 0..15;
//   byte[g*16 + (lane>>1)] = q_even | (q_odd << 4); half scale at row+64+2*g.
__device__ __forceinline__ void kv4d_pack_row_warp(uint8_t* row, uint8_t* srow, float v0, float v1, float v2, float v3, int lane) {
    float vals[4] = {v0, v1, v2, v3};
    int sh = d_kv4_grp_shift;
    int nsc = 4 >> sh;  // scales per row: 4 (group32), 2 (group64), 1 (group128)
    float scarr[4];
    #pragma unroll
    for (int s = 0; s < 4; s++) {
        if (s >= nsc) break;
        float mx = 0.f;
        #pragma unroll
        for (int z = 0; z < 4; z++) {
            if (z >= (1 << sh)) break;
            mx = fmaxf(mx, fabsf(vals[(s << sh) + z]));
        }
        mx = warp_maxf(mx);
        mx = __shfl_sync(0xffffffffu, mx, 0);
        float sc = mx * (1.0f / 7.5f);
        scarr[s] = sc;
        if (lane == 0 && !kv4d_split_mode()) {
            if (d_kv4_s8) srow[s] = kv_s8_enc(sc);
            else reinterpret_cast<__half*>(srow)[s] = __float2half(sc);
        }
        #pragma unroll
        for (int z = 0; z < 4; z++) {
            if (z >= (1 << sh)) break;
            int g = (s << sh) + z;
            int q = (sc > 0.f) ? (int)fminf(fmaxf(rintf(vals[g] / sc + 7.5f), 0.f), 15.f) : 0;
            int q1 = __shfl_xor_sync(0xffffffffu, q, 1);
            if ((lane & 1) == 0) row[g * 16 + (lane >> 1)] = (uint8_t)(q | (q1 << 4));
        }
    }
    if (lane == 0 && kv4d_split_mode()) {
        if (d_kv4_s14) kv_s14_pack4(srow, scarr);
        else kv_s12_pack4(srow, scarr);
    }
}

// Direct packed-4bit prefill/long path (replaces prep + dequant + k_attn_mma<false>
// for full-attention layers). kind==1 only; qbuf is produced by k_attn_prep_batch.
// Reads packed rows for ALL keys (including the current chunk), exactly mirroring
// the staged path where k_kv4_dequant_layer dequantizes up to p0+T.
__global__ void k_attn_kv4_direct_mma(const bf16* qbuf, const float* fbase, const int* p0d, int T,
                                      const bf16* kc_packed, const bf16* vc_packed, bf16* out, int S,
                                      const bf16* qw, const bf16* kw, const float* invf, __half* xpk = nullptr) {
    int h = blockIdx.x, qb = blockIdx.y;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int p0 = *p0d;
    int q0 = qb * 16;
    int tlast = (q0 + 15 < T) ? q0 + 15 : T - 1;
    int p_last = p0 + tlast;
    int kvh = h / 4;
    __shared__ __align__(16) bf16 qs[16 * 136];
    __shared__ __align__(16) bf16 kt[64 * 136];
    __shared__ __align__(16) bf16 vt[64 * 136];
    __shared__ __align__(16) bf16 pmat[16 * 72];
    __shared__ float sc[16 * 68];
    __shared__ float sh_m[16], sh_l[16], sh_fac[16];
    __shared__ int sh_pos[16], sh_first[16];
    for (int i = tid; i < 16 * 128; i += 256) {
        int rr = i >> 7, dd = i & 127;
        int tt = q0 + rr; if (tt >= T) tt = T - 1;
        qs[rr * 136 + dd] = qbuf[(size_t)tt * NHEADS * HD + h * HD + dd];
    }
    if (tid < 16) {
        int tt = q0 + tid; if (tt >= T) tt = T - 1;
        int posq = p0 + tt;
        sh_pos[tid] = posq; sh_first[tid] = 0;
        sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; sh_fac[tid] = 1.0f;
    }
    __syncthreads();
    float oA[4] = {0, 0, 0, 0}, oB[4] = {0, 0, 0, 0};
    int nkeys = p_last + 1;  // jmin == 0 for full attention
    const uint8_t* kc = (const uint8_t*)kc_packed;
    const uint8_t* vc = (const uint8_t*)vc_packed;
    const int rowb = d_kv4_row;
    const int dkey = tid >> 2;   // 0..63 local key row
    const int dgrp = tid & 3;    // 32-dim group
    for (int base = 0; base < nkeys; base += 64) {
        int cnt = nkeys - base; if (cnt > 64) cnt = 64;
        // Decode packed K/V rows for this 64-key tile straight into the shared tiles.
        if (dkey < cnt) {
            int j = base + dkey;
            const uint8_t *kr, *vr, *ksr, *vsr;
            if (kv4d_split_mode()) {
                size_t idx = (size_t)j * NKV + kvh;
                kr = kc + idx * 64; vr = vc + idx * 64;
                size_t soff = (size_t)S * NKV * 64 + idx * kv4d_split_sb();
                ksr = kc + soff; vsr = vc + soff;
            } else {
                kr = kc + ((size_t)j * NKV + kvh) * rowb;
                vr = vc + ((size_t)j * NKV + kvh) * rowb;
                ksr = kr + 64; vsr = vr + 64;
            }
            bf16 tmp[32];
            kv4d_deq_group(kr, ksr, dgrp, tmp);
            #pragma unroll
            for (int u = 0; u < 4; u++)
                *(uint4*)(kt + dkey * 136 + dgrp * 32 + u * 8) = *(const uint4*)(tmp + u * 8);
            kv4d_deq_group(vr, vsr, dgrp, tmp);
            #pragma unroll
            for (int u = 0; u < 4; u++)
                *(uint4*)(vt + dkey * 136 + dgrp * 32 + u * 8) = *(const uint4*)(tmp + u * 8);
        } else {
            uint4 z = make_uint4(0, 0, 0, 0);
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                *(uint4*)(kt + dkey * 136 + dgrp * 32 + u * 8) = z;
                *(uint4*)(vt + dkey * 136 + dgrp * 32 + u * 8) = z;
            }
        }
        __syncthreads();
        {
            float sacc[4] = {0, 0, 0, 0};
            int key0 = warp * 8 + g;
            const bf16* krow = kt + key0 * 136;
            for (int kk = 0; kk < 8; kk++) {
                uint32_t a[4];
                int koff = kk * 16 + 2 * t;
                a[0] = *(const uint32_t*)(qs + g * 136 + koff);
                a[1] = *(const uint32_t*)(qs + (g + 8) * 136 + koff);
                a[2] = *(const uint32_t*)(qs + g * 136 + koff + 8);
                a[3] = *(const uint32_t*)(qs + (g + 8) * 136 + koff + 8);
                uint32_t b0 = *(const uint32_t*)(krow + kk * 16 + 2 * t);
                uint32_t b1 = *(const uint32_t*)(krow + kk * 16 + 8 + 2 * t);
                mma_bf16_f(sacc, a, b0, b1);
            }
            int kcol = warp * 8 + 2 * t;
            int j0 = base + kcol, j1 = j0 + 1;
            float v0 = sacc[0] * 0.08838834764831845f, v1 = sacc[1] * 0.08838834764831845f;
            if (j0 < sh_first[g] || j0 > sh_pos[g]) v0 = -1e30f;
            if (j1 < sh_first[g] || j1 > sh_pos[g]) v1 = -1e30f;
            sc[g * 68 + kcol] = v0;
            sc[g * 68 + kcol + 1] = v1;
            float v2 = sacc[2] * 0.08838834764831845f, v3 = sacc[3] * 0.08838834764831845f;
            if (j0 < sh_first[g + 8] || j0 > sh_pos[g + 8]) v2 = -1e30f;
            if (j1 < sh_first[g + 8] || j1 > sh_pos[g + 8]) v3 = -1e30f;
            sc[(g + 8) * 68 + kcol] = v2;
            sc[(g + 8) * 68 + kcol + 1] = v3;
        }
        __syncthreads();
        for (int qq = 0; qq < 2; qq++) {
            int rr = (T <= 8) ? (qq == 0 ? warp : 16) : (warp * 2 + qq);
            if (T <= 8) { if (qq == 1 || warp >= T) break; }
            if (rr >= T) continue;
            float v0 = sc[rr * 68 + lane], v1 = sc[rr * 68 + lane + 32];
            float tm = warp_maxf(fmaxf(v0, v1));
            tm = __shfl_sync(0xffffffffu, tm, 0);
            float m_old = sh_m[rr];
            float nm = fmaxf(m_old, tm);
            float fac = expf(m_old - nm);
            float e0 = (v0 > -1e29f) ? expf(v0 - nm) : 0.f;
            float e1 = (v1 > -1e29f) ? expf(v1 - nm) : 0.f;
            float ts = warp_sum(e0 + e1);
            ts = __shfl_sync(0xffffffffu, ts, 0);
            sc[rr * 68 + lane] = e0;
            sc[rr * 68 + lane + 32] = e1;
            pmat[rr * 72 + lane] = f2b(e0);
            pmat[rr * 72 + lane + 32] = f2b(e1);
            if (lane == 0) { sh_m[rr] = nm; sh_l[rr] = sh_l[rr] * fac + ts; sh_fac[rr] = fac; }
        }
        __syncthreads();
        float fg = sh_fac[g], fg8 = sh_fac[g + 8];
        oA[0] *= fg; oA[1] *= fg; oA[2] *= fg8; oA[3] *= fg8;
        oB[0] *= fg; oB[1] *= fg; oB[2] *= fg8; oB[3] *= fg8;
        int ntA = warp * 2, ntB = warp * 2 + 1;
        int dA = ntA * 8 + g, dB = ntB * 8 + g;
        for (int kk = 0; kk < 4; kk++) {
            uint32_t a[4];
            int koff = kk * 16 + 2 * t;
            a[0] = *(const uint32_t*)(pmat + g * 72 + koff);
            a[1] = *(const uint32_t*)(pmat + (g + 8) * 72 + koff);
            a[2] = *(const uint32_t*)(pmat + g * 72 + koff + 8);
            a[3] = *(const uint32_t*)(pmat + (g + 8) * 72 + koff + 8);
            int k0 = kk * 16 + 2 * t;
            const bf16* v0p = vt + (k0) * 136;
            const bf16* v1p = vt + (k0 + 1) * 136;
            const bf16* v2p = vt + (k0 + 8) * 136;
            const bf16* v3p = vt + (k0 + 9) * 136;
            uint32_t b0A = (uint32_t)__bfloat16_as_ushort(v0p[dA]) | ((uint32_t)__bfloat16_as_ushort(v1p[dA]) << 16);
            uint32_t b1A = (uint32_t)__bfloat16_as_ushort(v2p[dA]) | ((uint32_t)__bfloat16_as_ushort(v3p[dA]) << 16);
            uint32_t b0B = (uint32_t)__bfloat16_as_ushort(v0p[dB]) | ((uint32_t)__bfloat16_as_ushort(v1p[dB]) << 16);
            uint32_t b1B = (uint32_t)__bfloat16_as_ushort(v2p[dB]) | ((uint32_t)__bfloat16_as_ushort(v3p[dB]) << 16);
            mma_bf16_f(oA, a, b0A, b1A);
            mma_bf16_f(oB, a, b0B, b1B);
        }
        __syncthreads();
    }
    {
        int ntA = warp * 2, ntB = warp * 2 + 1;
        int c0 = ntA * 8 + 2 * t, c1 = ntB * 8 + 2 * t;
        int tg0 = q0 + g, tg8 = q0 + g + 8;
        uint32_t* xw = reinterpret_cast<uint32_t*>(xpk);
        const int ks = h * (HD / 16) + warp;
        if (tg0 < T) {
            float inv = sh_l[g];
            float gt = 1.0f / (1.0f + expf(-fbase[(size_t)tg0 * QKVG_N + 3072 + h]));
            bf16* op = out + (size_t)tg0 * HID + h * HD;
            bf16 a0 = f2b((oA[0] / inv) * gt), a1 = f2b((oA[1] / inv) * gt);
            bf16 b0 = f2b((oB[0] / inv) * gt), b1 = f2b((oB[1] / inv) * gt);
            op[c0] = a0; op[c0 + 1] = a1;
            op[c1] = b0; op[c1 + 1] = b1;
            if (xpk) {
                const int ln = tg0 * 4 + t;
                xw[((size_t)ks * 32 + ln) * 2 + 0] = h2_from_bf16_pair_v2(a0, a1);
                xw[((size_t)ks * 32 + ln) * 2 + 1] = h2_from_bf16_pair_v2(b0, b1);
            }
        }
        if (tg8 < T) {
            float inv = sh_l[g + 8];
            float gt = 1.0f / (1.0f + expf(-fbase[(size_t)tg8 * QKVG_N + 3072 + h]));
            bf16* op = out + (size_t)tg8 * HID + h * HD;
            bf16 a0 = f2b((oA[2] / inv) * gt), a1 = f2b((oA[3] / inv) * gt);
            bf16 b0 = f2b((oB[2] / inv) * gt), b1 = f2b((oB[3] / inv) * gt);
            op[c0] = a0; op[c0 + 1] = a1;
            op[c1] = b0; op[c1 + 1] = b1;
            if (xpk) {
                const int ln = tg8 * 4 + t;
                xw[((size_t)ks * 32 + ln) * 2 + 0] = h2_from_bf16_pair_v2(a0, a1);
                xw[((size_t)ks * 32 + ln) * 2 + 1] = h2_from_bf16_pair_v2(b0, b1);
            }
        }
    }
}

// Direct packed-4bit verify/decode path (T<=8, full attention layers).
// Replaces prep + dequant + k_attn_small<1>: fused prep computes q/k/v, writes packed
// KV rows for this kv head (h%4==0) exactly like k_attn_prep_batch, keeps unquantized
// kcur/vcur for the current chunk, and dequantizes packed rows on the fly for past keys.
__global__ void __launch_bounds__(256, 1) k_attn_kv4_direct_small(
        const bf16* qbuf, const float* fbase, int kind, const int* p0d, int T,
        bf16* kc_packed, bf16* vc_packed, bf16* out, int S,
        const bf16* qw, const bf16* kw, const float* invf, __half* xpk = nullptr,
        int xrow0 = 0, int xpk4m = 0) {
    int h = blockIdx.x;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int p0 = *p0d;
    int q0 = 0;
    int kvh = h / 4;
    int jmin = 0;
    int tlast = (T - 1 < 15) ? T - 1 : 15;
    int p_last = p0 + tlast;
    __shared__ __align__(16) bf16 qs[16 * 136];
    __shared__ __align__(16) bf16 kt[128 * 64];
    __shared__ __align__(16) bf16 vt[64 * 128];
    __shared__ __align__(16) bf16 pmat[16 * 72];
    __shared__ float sc[8 * 68];
    __shared__ float sh_m[16], sh_l[16], sh_fac[16];
    __shared__ int sh_pos[16], sh_first[16];
    __shared__ __align__(16) bf16 kcur[8 * 136];
    __shared__ __align__(16) bf16 vcur[8 * 136];
    int tok = warp;
    if (tok < T) {
        const float* fb = fbase + (size_t)tok * QKVG_N;
        int pos = p0 + tok;
        int slot = pos;
        int d0 = lane, d1 = lane + 32, d2 = lane + 64, d3 = lane + 96;
        float q0v = b2f(f2b(fb[h * HD + d0]));
        float q1v = b2f(f2b(fb[h * HD + d1]));
        float q2v = b2f(f2b(fb[h * HD + d2]));
        float q3v = b2f(f2b(fb[h * HD + d3]));
        float k0 = b2f(f2b(fb[2048 + kvh * HD + d0]));
        float k1 = b2f(f2b(fb[2048 + kvh * HD + d1]));
        float k2 = b2f(f2b(fb[2048 + kvh * HD + d2]));
        float k3 = b2f(f2b(fb[2048 + kvh * HD + d3]));
        float sq0 = __fmul_rn(q0v, q0v), sq1 = __fmul_rn(q1v, q1v);
        float sq2 = __fmul_rn(q2v, q2v), sq3 = __fmul_rn(q3v, q3v);
        float sk0 = __fmul_rn(k0, k0), sk1 = __fmul_rn(k1, k1);
        float sk2 = __fmul_rn(k2, k2), sk3 = __fmul_rn(k3, k3);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sq0 += __shfl_down_sync(0xffffffffu, sq0, o);
            sq1 += __shfl_down_sync(0xffffffffu, sq1, o);
            sq2 += __shfl_down_sync(0xffffffffu, sq2, o);
            sq3 += __shfl_down_sync(0xffffffffu, sq3, o);
            sk0 += __shfl_down_sync(0xffffffffu, sk0, o);
            sk1 += __shfl_down_sync(0xffffffffu, sk1, o);
            sk2 += __shfl_down_sync(0xffffffffu, sk2, o);
            sk3 += __shfl_down_sync(0xffffffffu, sk3, o);
        }
        float rq = 0.f, rk = 0.f;
        if (lane == 0) {
            rq = rsqrtf((sq0 + sq1 + sq2 + sq3) / (float)HD + EPS);
            rk = rsqrtf((sk0 + sk1 + sk2 + sk3) / (float)HD + EPS);
        }
        rq = __shfl_sync(0xffffffffu, rq, 0);
        rk = __shfl_sync(0xffffffffu, rk, 0);
        float qn0 = b2f(f2b(q0v * rq * b2f(qw[d0])));
        float qn1 = b2f(f2b(q1v * rq * b2f(qw[d1])));
        float qn2 = b2f(f2b(q2v * rq * b2f(qw[d2])));
        float qn3 = b2f(f2b(q3v * rq * b2f(qw[d3])));
        float kn0 = b2f(f2b(k0 * rk * b2f(kw[d0])));
        float kn1 = b2f(f2b(k1 * rk * b2f(kw[d1])));
        float kn2 = b2f(f2b(k2 * rk * b2f(kw[d2])));
        float kn3 = b2f(f2b(k3 * rk * b2f(kw[d3])));
        bf16 vv0 = f2b(fb[2560 + kvh * HD + d0]);
        bf16 vv1 = f2b(fb[2560 + kvh * HD + d1]);
        bf16 vv2 = f2b(fb[2560 + kvh * HD + d2]);
        bf16 vv3 = f2b(fb[2560 + kvh * HD + d3]);
        vcur[tok * 136 + d0] = vv0;
        vcur[tok * 136 + d1] = vv1;
        vcur[tok * 136 + d2] = vv2;
        vcur[tok * 136 + d3] = vv3;
        float c0 = cosf((float)pos * invf[lane]), s0 = sinf((float)pos * invf[lane]);
        float c1 = cosf((float)pos * invf[lane + 32]), s1 = sinf((float)pos * invf[lane + 32]);
        bf16 q00 = f2b(__fmaf_rn(qn0, c0, -__fmul_rn(qn2, s0)));
        bf16 q20 = f2b(__fmaf_rn(qn0, s0, __fmul_rn(qn2, c0)));
        bf16 q11 = f2b(__fmaf_rn(qn1, c1, -__fmul_rn(qn3, s1)));
        bf16 q31 = f2b(__fmaf_rn(qn1, s1, __fmul_rn(qn3, c1)));
        qs[tok * 136 + d0] = q00;
        qs[tok * 136 + d2] = q20;
        qs[tok * 136 + d1] = q11;
        qs[tok * 136 + d3] = q31;
        bf16 k00 = f2b(__fmaf_rn(kn0, c0, -__fmul_rn(kn2, s0)));
        bf16 k20 = f2b(__fmaf_rn(kn0, s0, __fmul_rn(kn2, c0)));
        bf16 k11 = f2b(__fmaf_rn(kn1, c1, -__fmul_rn(kn3, s1)));
        bf16 k31 = f2b(__fmaf_rn(kn1, s1, __fmul_rn(kn3, c1)));
        kcur[tok * 136 + d0] = k00;
        kcur[tok * 136 + d2] = k20;
        kcur[tok * 136 + d1] = k11;
        kcur[tok * 136 + d3] = k31;
        if ((h & 3) == 0) {
            uint8_t *krow, *vrow, *ksrow, *vsrow;
            if (kv4d_split_mode()) {
                size_t idx = (size_t)slot * NKV + kvh;
                krow = (uint8_t*)kc_packed + idx * 64;
                vrow = (uint8_t*)vc_packed + idx * 64;
                size_t soff = (size_t)S * NKV * 64 + idx * kv4d_split_sb();
                ksrow = (uint8_t*)kc_packed + soff;
                vsrow = (uint8_t*)vc_packed + soff;
            } else {
                const int rowb = d_kv4_row;
                krow = (uint8_t*)kc_packed + ((size_t)slot * NKV + kvh) * rowb;
                vrow = (uint8_t*)vc_packed + ((size_t)slot * NKV + kvh) * rowb;
                ksrow = krow + 64; vsrow = vrow + 64;
            }
            kv4d_pack_row_warp(krow, ksrow, b2f(k00), b2f(k11), b2f(k20), b2f(k31), lane);
            kv4d_pack_row_warp(vrow, vsrow, b2f(vv0), b2f(vv1), b2f(vv2), b2f(vv3), lane);
        }
        if (tok == T - 1) {
            for (int rr = T; rr < 16; rr++) {
                qs[rr * 136 + d0] = q00;
                qs[rr * 136 + d1] = q11;
                qs[rr * 136 + d2] = q20;
                qs[rr * 136 + d3] = q31;
            }
        }
    }
    if (tid < 16) {
        int tt = tid; if (tt >= T) tt = T - 1;
        int posq = p0 + tt;
        sh_pos[tid] = posq; sh_first[tid] = 0;
        sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; sh_fac[tid] = 1.0f;
    }
    __syncthreads();
    uint32_t qa[8][4];
    #pragma unroll
    for (int kk = 0; kk < 8; kk++) {
        int grp = lane >> 3, r = lane & 7;
        int row = ((grp & 1) << 3) + r;
        int col = kk * 16 + ((grp >> 1) << 3);
        ldm_x4b(qa[kk], qs + row * 136 + col);
    }
    float oA[4] = {0, 0, 0, 0}, oB[4] = {0, 0, 0, 0};
    int nkeys = p_last - jmin + 1;
    const int rowb = d_kv4_row;
    const int dkey = tid >> 2;
    const int dgrp = tid & 3;
    for (int base = 0; base < nkeys; base += 64) {
        int cnt = nkeys - base; if (cnt > 64) cnt = 64;
        // Decode packed rows into swizzled kt/vt tiles.
        if (dkey < cnt) {
            int j = jmin + base + dkey;
            const uint8_t *kr, *vr, *ksr, *vsr;
            if (kv4d_split_mode()) {
                size_t idx = (size_t)j * NKV + kvh;
                kr = (const uint8_t*)kc_packed + idx * 64;
                vr = (const uint8_t*)vc_packed + idx * 64;
                size_t soff = (size_t)S * NKV * 64 + idx * kv4d_split_sb();
                ksr = (const uint8_t*)kc_packed + soff;
                vsr = (const uint8_t*)vc_packed + soff;
            } else {
                kr = (const uint8_t*)kc_packed + ((size_t)j * NKV + kvh) * rowb;
                vr = (const uint8_t*)vc_packed + ((size_t)j * NKV + kvh) * rowb;
                ksr = kr + 64; vsr = vr + 64;
            }
            bf16 tmp[32];
            kv4d_deq_group(kr, ksr, dgrp, tmp);
            #pragma unroll
            for (int i = 0; i < 32; i++) {
                int dim = dgrp * 32 + i;
                int pch = (dkey >> 3) ^ (dim & 7);
                kt[dim * 64 + pch * 8 + (dkey & 7)] = tmp[i];
            }
            kv4d_deq_group(vr, vsr, dgrp, tmp);
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                int ch = dgrp * 4 + c;
                int pch = ch ^ (dkey & 7);
                *(uint4*)(vt + dkey * 128 + pch * 8) = *(const uint4*)(tmp + c * 8);
            }
        } else {
            uint4 z = make_uint4(0, 0, 0, 0);
            #pragma unroll
            for (int i = 0; i < 32; i++) {
                int dim = dgrp * 32 + i;
                int pch = (dkey >> 3) ^ (dim & 7);
                kt[dim * 64 + pch * 8 + (dkey & 7)] = f2b(0.f);
            }
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                int ch = dgrp * 4 + c;
                int pch = ch ^ (dkey & 7);
                *(uint4*)(vt + dkey * 128 + pch * 8) = z;
            }
        }
        __syncthreads();
        // Current chunk keys stay unquantized locally (matches k_attn_small fused prep).
        if (jmin + base + cnt - 1 >= p0) {
            int lk0 = p0 - (jmin + base);
            for (int idx = tid; idx < T * 128; idx += 256) {
                int tk = idx >> 7, dim = idx & 127;
                int lk = lk0 + tk;
                if (lk >= 0 && lk < 64) {
                    int pch = (lk >> 3) ^ (dim & 7);
                    kt[dim * 64 + pch * 8 + (lk & 7)] = kcur[tk * 136 + dim];
                    int vpch = (dim >> 3) ^ (lk & 7);
                    vt[lk * 128 + vpch * 8 + (dim & 7)] = vcur[tk * 136 + dim];
                }
            }
        }
        __syncthreads();
        {
            float sacc[4] = {0, 0, 0, 0};
            int lsg = warp;
            #pragma unroll
            for (int kk = 0; kk < 8; kk++) {
                int dim = kk * 16 + (lane & 15);
                int pchunk = lsg ^ (dim & 7);
                uint32_t bb[2];
                ldm_x2_tb(bb, kt + dim * 64 + pchunk * 8);
                mma_bf16_f(sacc, qa[kk], bb[0], bb[1]);
            }
            int kcol = warp * 8 + 2 * t;
            int j0 = jmin + base + kcol, j1 = j0 + 1;
            float v0 = sacc[0] * 0.08838834764831845f, v1 = sacc[1] * 0.08838834764831845f;
            if (j0 < sh_first[g] || j0 > sh_pos[g]) v0 = -1e30f;
            if (j1 < sh_first[g] || j1 > sh_pos[g]) v1 = -1e30f;
            sc[g * 68 + kcol] = v0;
            sc[g * 68 + kcol + 1] = v1;
        }
        __syncthreads();
        if (warp < T) {
            int rr = warp;
            float v0 = sc[rr * 68 + lane], v1 = sc[rr * 68 + lane + 32];
            float tm = warp_maxf(fmaxf(v0, v1));
            tm = __shfl_sync(0xffffffffu, tm, 0);
            float m_old = sh_m[rr];
            float nm = fmaxf(m_old, tm);
            float fac = (nm == m_old) ? 1.0f : expf(m_old - nm);
            float e0 = (v0 > -1e29f) ? expf(v0 - nm) : 0.f;
            float e1 = (v1 > -1e29f) ? expf(v1 - nm) : 0.f;
            float ts = warp_sum(e0 + e1);
            ts = __shfl_sync(0xffffffffu, ts, 0);
            pmat[rr * 72 + lane] = f2b(e0);
            pmat[rr * 72 + lane + 32] = f2b(e1);
            if (lane == 0) { sh_m[rr] = nm; sh_l[rr] = sh_l[rr] * fac + ts; sh_fac[rr] = fac; }
        }
        __syncthreads();
        float fg = sh_fac[g], fg8 = sh_fac[g + 8];
        oA[0] *= fg; oA[1] *= fg; oA[2] *= fg8; oA[3] *= fg8;
        oB[0] *= fg; oB[1] *= fg; oB[2] *= fg8; oB[3] *= fg8;
        #pragma unroll
        for (int kk = 0; kk < 4; kk++) {
            int grp = lane >> 3, r = lane & 7;
            int prow = ((grp & 1) << 3) + r;
            int pcol = kk * 16 + ((grp >> 1) << 3);
            uint32_t a[4];
            ldm_x4b(a, pmat + prow * 72 + pcol);
            int k0 = kk * 16;
            int kl = lane & 15;
            int cA = warp * 2, cB = cA + 1;
            uint32_t bA[2], bB[2];
            int key = k0 + kl;
            ldm_x2_tb(bA, vt + key * 128 + ((cA ^ (key & 7)) * 8));
            ldm_x2_tb(bB, vt + key * 128 + ((cB ^ (key & 7)) * 8));
            mma_bf16_f(oA, a, bA[0], bA[1]);
            mma_bf16_f(oB, a, bB[0], bB[1]);
        }
        __syncthreads();
    }
    {
        int ntA = warp * 2, ntB = warp * 2 + 1;
        int c0 = ntA * 8 + 2 * t, c1 = ntB * 8 + 2 * t;
        int tg0 = q0 + g, tg8 = q0 + g + 8;
        uint32_t* xw = reinterpret_cast<uint32_t*>(xpk);
        const int ks = h * (HD / 16) + warp;
        if (tg0 < T) {
            float inv = sh_l[g];
            float gt = 1.0f / (1.0f + expf(-fbase[(size_t)tg0 * QKVG_N + 3072 + h]));
            bf16* op = out + (size_t)tg0 * HID + h * HD;
            bf16 a0 = f2b((oA[0] / inv) * gt), a1 = f2b((oA[1] / inv) * gt);
            bf16 b0 = f2b((oB[0] / inv) * gt), b1 = f2b((oB[1] / inv) * gt);
            op[c0] = a0; op[c0 + 1] = a1;
            op[c1] = b0; op[c1 + 1] = b1;
            if (xpk) {
                if (xpk4m) {
                    xpk4_put_pair0(xpk, HID >> 5, xrow0 + tg0, h * HD + c0, a0, a1);
                    xpk4_put_pair0(xpk, HID >> 5, xrow0 + tg0, h * HD + c1, b0, b1);
                } else {
                    const int ln = tg0 * 4 + t;
                    xw[((size_t)ks * 32 + ln) * 2 + 0] = h2_from_bf16_pair_v2(a0, a1);
                    xw[((size_t)ks * 32 + ln) * 2 + 1] = h2_from_bf16_pair_v2(b0, b1);
                }
            }
        }
        if (tg8 < T) {
            float inv = sh_l[g + 8];
            float gt = 1.0f / (1.0f + expf(-fbase[(size_t)tg8 * QKVG_N + 3072 + h]));
            bf16* op = out + (size_t)tg8 * HID + h * HD;
            bf16 a0 = f2b((oA[2] / inv) * gt), a1 = f2b((oA[3] / inv) * gt);
            bf16 b0 = f2b((oB[2] / inv) * gt), b1 = f2b((oB[3] / inv) * gt);
            op[c0] = a0; op[c0 + 1] = a1;
            op[c1] = b0; op[c1 + 1] = b1;
            if (xpk) {
                if (xpk4m) {
                    xpk4_put_pair0(xpk, HID >> 5, xrow0 + tg8, h * HD + c0, a0, a1);
                    xpk4_put_pair0(xpk, HID >> 5, xrow0 + tg8, h * HD + c1, b0, b1);
                } else {
                    const int ln = tg8 * 4 + t;
                    xw[((size_t)ks * 32 + ln) * 2 + 0] = h2_from_bf16_pair_v2(a0, a1);
                    xw[((size_t)ks * 32 + ln) * 2 + 1] = h2_from_bf16_pair_v2(b0, b1);
                }
            }
        }
    }
}

// ---------------- w5/r3/wide batched N-slot variant ----------------
// w5/r3/wide: batched multi-slot direct packed-4bit verify/decode path (T<=8, kind==1).
// Grid (NHEADS, N): blockIdx.y = active-slot index; per-slot packed KV pointers / p0 /
// output slices and xpk4 row offset (slot*T) mirror k_attn_kv4_direct_small per slot.
__global__ void __launch_bounds__(256, 1) k_attn_kv4_direct_smallN(
        const bf16* qbuf, const float* fbase, int kind, const int* p0arr, int T,
        bf16* const* kc_ptrs, bf16* const* vc_ptrs, bf16* out, int S,
        const bf16* qw, const bf16* kw, const float* invf, __half* xpk = nullptr) {
    int h = blockIdx.x, sslot = blockIdx.y;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int p0 = p0arr[sslot];
    bf16* kc_packed = kc_ptrs[sslot];
    bf16* vc_packed = vc_ptrs[sslot];
    const float* fbase_s = fbase + (size_t)sslot * T * QKVG_N;
    bf16* out_s = out + (size_t)sslot * T * HID;
    const int xrow0 = sslot * T;
    const int xpk4m = 1;
    int q0 = 0;
    int kvh = h / 4;
    int jmin = 0;
    int tlast = (T - 1 < 15) ? T - 1 : 15;
    int p_last = p0 + tlast;
    __shared__ __align__(16) bf16 qs[16 * 136];
    __shared__ __align__(16) bf16 kt[128 * 64];
    __shared__ __align__(16) bf16 vt[64 * 128];
    __shared__ __align__(16) bf16 pmat[16 * 72];
    __shared__ float sc[8 * 68];
    __shared__ float sh_m[16], sh_l[16], sh_fac[16];
    __shared__ int sh_pos[16], sh_first[16];
    __shared__ __align__(16) bf16 kcur[8 * 136];
    __shared__ __align__(16) bf16 vcur[8 * 136];
    int tok = warp;
    if (tok < T) {
        const float* fb = fbase_s + (size_t)tok * QKVG_N;
        int pos = p0 + tok;
        int slot = pos;
        int d0 = lane, d1 = lane + 32, d2 = lane + 64, d3 = lane + 96;
        float q0v = b2f(f2b(fb[h * HD + d0]));
        float q1v = b2f(f2b(fb[h * HD + d1]));
        float q2v = b2f(f2b(fb[h * HD + d2]));
        float q3v = b2f(f2b(fb[h * HD + d3]));
        float k0 = b2f(f2b(fb[2048 + kvh * HD + d0]));
        float k1 = b2f(f2b(fb[2048 + kvh * HD + d1]));
        float k2 = b2f(f2b(fb[2048 + kvh * HD + d2]));
        float k3 = b2f(f2b(fb[2048 + kvh * HD + d3]));
        float sq0 = __fmul_rn(q0v, q0v), sq1 = __fmul_rn(q1v, q1v);
        float sq2 = __fmul_rn(q2v, q2v), sq3 = __fmul_rn(q3v, q3v);
        float sk0 = __fmul_rn(k0, k0), sk1 = __fmul_rn(k1, k1);
        float sk2 = __fmul_rn(k2, k2), sk3 = __fmul_rn(k3, k3);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sq0 += __shfl_down_sync(0xffffffffu, sq0, o);
            sq1 += __shfl_down_sync(0xffffffffu, sq1, o);
            sq2 += __shfl_down_sync(0xffffffffu, sq2, o);
            sq3 += __shfl_down_sync(0xffffffffu, sq3, o);
            sk0 += __shfl_down_sync(0xffffffffu, sk0, o);
            sk1 += __shfl_down_sync(0xffffffffu, sk1, o);
            sk2 += __shfl_down_sync(0xffffffffu, sk2, o);
            sk3 += __shfl_down_sync(0xffffffffu, sk3, o);
        }
        float rq = 0.f, rk = 0.f;
        if (lane == 0) {
            rq = rsqrtf((sq0 + sq1 + sq2 + sq3) / (float)HD + EPS);
            rk = rsqrtf((sk0 + sk1 + sk2 + sk3) / (float)HD + EPS);
        }
        rq = __shfl_sync(0xffffffffu, rq, 0);
        rk = __shfl_sync(0xffffffffu, rk, 0);
        float qn0 = b2f(f2b(q0v * rq * b2f(qw[d0])));
        float qn1 = b2f(f2b(q1v * rq * b2f(qw[d1])));
        float qn2 = b2f(f2b(q2v * rq * b2f(qw[d2])));
        float qn3 = b2f(f2b(q3v * rq * b2f(qw[d3])));
        float kn0 = b2f(f2b(k0 * rk * b2f(kw[d0])));
        float kn1 = b2f(f2b(k1 * rk * b2f(kw[d1])));
        float kn2 = b2f(f2b(k2 * rk * b2f(kw[d2])));
        float kn3 = b2f(f2b(k3 * rk * b2f(kw[d3])));
        bf16 vv0 = f2b(fb[2560 + kvh * HD + d0]);
        bf16 vv1 = f2b(fb[2560 + kvh * HD + d1]);
        bf16 vv2 = f2b(fb[2560 + kvh * HD + d2]);
        bf16 vv3 = f2b(fb[2560 + kvh * HD + d3]);
        vcur[tok * 136 + d0] = vv0;
        vcur[tok * 136 + d1] = vv1;
        vcur[tok * 136 + d2] = vv2;
        vcur[tok * 136 + d3] = vv3;
        float c0 = cosf((float)pos * invf[lane]), s0 = sinf((float)pos * invf[lane]);
        float c1 = cosf((float)pos * invf[lane + 32]), s1 = sinf((float)pos * invf[lane + 32]);
        bf16 q00 = f2b(__fmaf_rn(qn0, c0, -__fmul_rn(qn2, s0)));
        bf16 q20 = f2b(__fmaf_rn(qn0, s0, __fmul_rn(qn2, c0)));
        bf16 q11 = f2b(__fmaf_rn(qn1, c1, -__fmul_rn(qn3, s1)));
        bf16 q31 = f2b(__fmaf_rn(qn1, s1, __fmul_rn(qn3, c1)));
        qs[tok * 136 + d0] = q00;
        qs[tok * 136 + d2] = q20;
        qs[tok * 136 + d1] = q11;
        qs[tok * 136 + d3] = q31;
        bf16 k00 = f2b(__fmaf_rn(kn0, c0, -__fmul_rn(kn2, s0)));
        bf16 k20 = f2b(__fmaf_rn(kn0, s0, __fmul_rn(kn2, c0)));
        bf16 k11 = f2b(__fmaf_rn(kn1, c1, -__fmul_rn(kn3, s1)));
        bf16 k31 = f2b(__fmaf_rn(kn1, s1, __fmul_rn(kn3, c1)));
        kcur[tok * 136 + d0] = k00;
        kcur[tok * 136 + d2] = k20;
        kcur[tok * 136 + d1] = k11;
        kcur[tok * 136 + d3] = k31;
        if ((h & 3) == 0) {
            uint8_t *krow, *vrow, *ksrow, *vsrow;
            if (kv4d_split_mode()) {
                size_t idx = (size_t)slot * NKV + kvh;
                krow = (uint8_t*)kc_packed + idx * 64;
                vrow = (uint8_t*)vc_packed + idx * 64;
                size_t soff = (size_t)S * NKV * 64 + idx * kv4d_split_sb();
                ksrow = (uint8_t*)kc_packed + soff;
                vsrow = (uint8_t*)vc_packed + soff;
            } else {
                const int rowb = d_kv4_row;
                krow = (uint8_t*)kc_packed + ((size_t)slot * NKV + kvh) * rowb;
                vrow = (uint8_t*)vc_packed + ((size_t)slot * NKV + kvh) * rowb;
                ksrow = krow + 64; vsrow = vrow + 64;
            }
            kv4d_pack_row_warp(krow, ksrow, b2f(k00), b2f(k11), b2f(k20), b2f(k31), lane);
            kv4d_pack_row_warp(vrow, vsrow, b2f(vv0), b2f(vv1), b2f(vv2), b2f(vv3), lane);
        }
        if (tok == T - 1) {
            for (int rr = T; rr < 16; rr++) {
                qs[rr * 136 + d0] = q00;
                qs[rr * 136 + d1] = q11;
                qs[rr * 136 + d2] = q20;
                qs[rr * 136 + d3] = q31;
            }
        }
    }
    if (tid < 16) {
        int tt = tid; if (tt >= T) tt = T - 1;
        int posq = p0 + tt;
        sh_pos[tid] = posq; sh_first[tid] = 0;
        sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; sh_fac[tid] = 1.0f;
    }
    __syncthreads();
    uint32_t qa[8][4];
    #pragma unroll
    for (int kk = 0; kk < 8; kk++) {
        int grp = lane >> 3, r = lane & 7;
        int row = ((grp & 1) << 3) + r;
        int col = kk * 16 + ((grp >> 1) << 3);
        ldm_x4b(qa[kk], qs + row * 136 + col);
    }
    float oA[4] = {0, 0, 0, 0}, oB[4] = {0, 0, 0, 0};
    int nkeys = p_last - jmin + 1;
    const int dkey = tid >> 2;
    const int dgrp = tid & 3;
    for (int base = 0; base < nkeys; base += 64) {
        int cnt = nkeys - base; if (cnt > 64) cnt = 64;
        // Decode packed rows into swizzled kt/vt tiles.
        if (dkey < cnt) {
            int j = jmin + base + dkey;
            const uint8_t *kr, *vr, *ksr, *vsr;
            if (kv4d_split_mode()) {
                size_t idx = (size_t)j * NKV + kvh;
                kr = (const uint8_t*)kc_packed + idx * 64;
                vr = (const uint8_t*)vc_packed + idx * 64;
                size_t soff = (size_t)S * NKV * 64 + idx * kv4d_split_sb();
                ksr = (const uint8_t*)kc_packed + soff;
                vsr = (const uint8_t*)vc_packed + soff;
            } else {
                const int rowb = d_kv4_row;
                kr = (const uint8_t*)kc_packed + ((size_t)j * NKV + kvh) * rowb;
                vr = (const uint8_t*)vc_packed + ((size_t)j * NKV + kvh) * rowb;
                ksr = kr + 64; vsr = vr + 64;
            }
            bf16 tmp[32];
            kv4d_deq_group(kr, ksr, dgrp, tmp);
            #pragma unroll
            for (int i = 0; i < 32; i++) {
                int dim = dgrp * 32 + i;
                int pch = (dkey >> 3) ^ (dim & 7);
                kt[dim * 64 + pch * 8 + (dkey & 7)] = tmp[i];
            }
            kv4d_deq_group(vr, vsr, dgrp, tmp);
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                int ch = dgrp * 4 + c;
                int pch = ch ^ (dkey & 7);
                *(uint4*)(vt + dkey * 128 + pch * 8) = *(const uint4*)(tmp + c * 8);
            }
        } else {
            uint4 z = make_uint4(0, 0, 0, 0);
            #pragma unroll
            for (int i = 0; i < 32; i++) {
                int dim = dgrp * 32 + i;
                int pch = (dkey >> 3) ^ (dim & 7);
                kt[dim * 64 + pch * 8 + (dkey & 7)] = f2b(0.f);
            }
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                int ch = dgrp * 4 + c;
                int pch = ch ^ (dkey & 7);
                *(uint4*)(vt + dkey * 128 + pch * 8) = z;
            }
        }
        __syncthreads();
        // Current chunk keys stay unquantized locally (matches k_attn_small fused prep).
        if (jmin + base + cnt - 1 >= p0) {
            int lk0 = p0 - (jmin + base);
            for (int idx = tid; idx < T * 128; idx += 256) {
                int tk = idx >> 7, dim = idx & 127;
                int lk = lk0 + tk;
                if (lk >= 0 && lk < 64) {
                    int pch = (lk >> 3) ^ (dim & 7);
                    kt[dim * 64 + pch * 8 + (lk & 7)] = kcur[tk * 136 + dim];
                    int vpch = (dim >> 3) ^ (lk & 7);
                    vt[lk * 128 + vpch * 8 + (dim & 7)] = vcur[tk * 136 + dim];
                }
            }
        }
        __syncthreads();
        {
            float sacc[4] = {0, 0, 0, 0};
            int lsg = warp;
            #pragma unroll
            for (int kk = 0; kk < 8; kk++) {
                int dim = kk * 16 + (lane & 15);
                int pchunk = lsg ^ (dim & 7);
                uint32_t bb[2];
                ldm_x2_tb(bb, kt + dim * 64 + pchunk * 8);
                mma_bf16_f(sacc, qa[kk], bb[0], bb[1]);
            }
            int kcol = warp * 8 + 2 * t;
            int j0 = jmin + base + kcol, j1 = j0 + 1;
            float v0 = sacc[0] * 0.08838834764831845f, v1 = sacc[1] * 0.08838834764831845f;
            if (j0 < sh_first[g] || j0 > sh_pos[g]) v0 = -1e30f;
            if (j1 < sh_first[g] || j1 > sh_pos[g]) v1 = -1e30f;
            sc[g * 68 + kcol] = v0;
            sc[g * 68 + kcol + 1] = v1;
        }
        __syncthreads();
        if (warp < T) {
            int rr = warp;
            float v0 = sc[rr * 68 + lane], v1 = sc[rr * 68 + lane + 32];
            float tm = warp_maxf(fmaxf(v0, v1));
            tm = __shfl_sync(0xffffffffu, tm, 0);
            float m_old = sh_m[rr];
            float nm = fmaxf(m_old, tm);
            float fac = (nm == m_old) ? 1.0f : expf(m_old - nm);
            float e0 = (v0 > -1e29f) ? expf(v0 - nm) : 0.f;
            float e1 = (v1 > -1e29f) ? expf(v1 - nm) : 0.f;
            float ts = warp_sum(e0 + e1);
            ts = __shfl_sync(0xffffffffu, ts, 0);
            pmat[rr * 72 + lane] = f2b(e0);
            pmat[rr * 72 + lane + 32] = f2b(e1);
            if (lane == 0) { sh_m[rr] = nm; sh_l[rr] = sh_l[rr] * fac + ts; sh_fac[rr] = fac; }
        }
        __syncthreads();
        float fg = sh_fac[g], fg8 = sh_fac[g + 8];
        oA[0] *= fg; oA[1] *= fg; oA[2] *= fg8; oA[3] *= fg8;
        oB[0] *= fg; oB[1] *= fg; oB[2] *= fg8; oB[3] *= fg8;
        #pragma unroll
        for (int kk = 0; kk < 4; kk++) {
            int grp = lane >> 3, r = lane & 7;
            int prow = ((grp & 1) << 3) + r;
            int pcol = kk * 16 + ((grp >> 1) << 3);
            uint32_t a[4];
            ldm_x4b(a, pmat + prow * 72 + pcol);
            int k0 = kk * 16;
            int kl = lane & 15;
            int cA = warp * 2, cB = cA + 1;
            uint32_t bA[2], bB[2];
            int key = k0 + kl;
            ldm_x2_tb(bA, vt + key * 128 + ((cA ^ (key & 7)) * 8));
            ldm_x2_tb(bB, vt + key * 128 + ((cB ^ (key & 7)) * 8));
            mma_bf16_f(oA, a, bA[0], bA[1]);
            mma_bf16_f(oB, a, bB[0], bB[1]);
        }
        __syncthreads();
    }
    {
        int ntA = warp * 2, ntB = warp * 2 + 1;
        int c0 = ntA * 8 + 2 * t, c1 = ntB * 8 + 2 * t;
        int tg0 = q0 + g, tg8 = q0 + g + 8;
        uint32_t* xw = reinterpret_cast<uint32_t*>(xpk);
        const int ks = h * (HD / 16) + warp;
        if (tg0 < T) {
            float inv = sh_l[g];
            float gt = 1.0f / (1.0f + expf(-fbase_s[(size_t)tg0 * QKVG_N + 3072 + h]));
            bf16* op = out_s + (size_t)tg0 * HID + h * HD;
            bf16 a0 = f2b((oA[0] / inv) * gt), a1 = f2b((oA[1] / inv) * gt);
            bf16 b0 = f2b((oB[0] / inv) * gt), b1 = f2b((oB[1] / inv) * gt);
            op[c0] = a0; op[c0 + 1] = a1;
            op[c1] = b0; op[c1 + 1] = b1;
            if (xpk) {
                if (xpk4m) {
                    xpk4_put_pair0(xpk, HID >> 5, xrow0 + tg0, h * HD + c0, a0, a1);
                    xpk4_put_pair0(xpk, HID >> 5, xrow0 + tg0, h * HD + c1, b0, b1);
                } else {
                    const int ln = tg0 * 4 + t;
                    xw[((size_t)ks * 32 + ln) * 2 + 0] = h2_from_bf16_pair_v2(a0, a1);
                    xw[((size_t)ks * 32 + ln) * 2 + 1] = h2_from_bf16_pair_v2(b0, b1);
                }
            }
        }
        if (tg8 < T) {
            float inv = sh_l[g + 8];
            float gt = 1.0f / (1.0f + expf(-fbase_s[(size_t)tg8 * QKVG_N + 3072 + h]));
            bf16* op = out_s + (size_t)tg8 * HID + h * HD;
            bf16 a0 = f2b((oA[2] / inv) * gt), a1 = f2b((oA[3] / inv) * gt);
            bf16 b0 = f2b((oB[2] / inv) * gt), b1 = f2b((oB[3] / inv) * gt);
            op[c0] = a0; op[c0 + 1] = a1;
            op[c1] = b0; op[c1 + 1] = b1;
            if (xpk) {
                if (xpk4m) {
                    xpk4_put_pair0(xpk, HID >> 5, xrow0 + tg8, h * HD + c0, a0, a1);
                    xpk4_put_pair0(xpk, HID >> 5, xrow0 + tg8, h * HD + c1, b0, b1);
                } else {
                    const int ln = tg8 * 4 + t;
                    xw[((size_t)ks * 32 + ln) * 2 + 0] = h2_from_bf16_pair_v2(a0, a1);
                    xw[((size_t)ks * 32 + ln) * 2 + 1] = h2_from_bf16_pair_v2(b0, b1);
                }
            }
        }
    }
}

// Head-packed + multi-slot batched direct packed-4bit verify/decode attention.
//
// One block serves HPP Q heads of one KV head for one slot, packing them into the
// 16 mma query rows as qs[hh * TPH + tk] (TPH = 16/HPP: HPP=4/T<=4, HPP=2/T<=8).
// The packed K/V rows are decoded ONCE per block and shared by all HPP heads, and the
// whole active-slot set runs as a single launch (grid.y = N) when NPTRS=true.
// Math/order matches k_attn_kv4_direct_small / k_attn_small<1> bit-for-bit:
// fused prep, packed-row writes by the first head group of each KV head, unquantized
// current-chunk keys via kcur/vcur, per-row softmax/PV, and epilogue.
template <int HPP, bool NPTRS>
__global__ void __launch_bounds__(256, 1) k_attn_kv4_direct_smallT(
        const float* fbase, const int* p0arr, const int* p0d, int T,
        bf16* kc_direct, bf16* vc_direct,
        bf16* const* kc_ptrs, bf16* const* vc_ptrs,
        bf16* out, int S,
        const bf16* qw, const bf16* kw, const float* invf, __half* xpk = nullptr,
        int xpk4m = 0) {
    static_assert(HPP == 2 || HPP == 4, "HPP must be 2 or 4");
    constexpr int TPH = 16 / HPP;
    const int group = blockIdx.x;
    const int sslot = blockIdx.y;
    const int h0 = group * HPP;
    const int kvh = h0 >> 2;
    const int p0 = NPTRS ? p0arr[sslot] : *p0d;
    bf16* kc_packed = NPTRS ? kc_ptrs[sslot] : kc_direct;
    bf16* vc_packed = NPTRS ? vc_ptrs[sslot] : vc_direct;
    const float* fbase_s = NPTRS ? fbase + (size_t)sslot * T * QKVG_N : fbase;
    bf16* out_s = NPTRS ? out + (size_t)sslot * T * HID : out;
    const int xrow0 = NPTRS ? sslot * T : 0;
    const bool write_packed = (h0 == kvh * 4);  // exactly one block per (slot, kv head)
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    __shared__ __align__(16) bf16 qs[16 * 136];
    __shared__ __align__(16) bf16 kt[128 * 64];
    __shared__ __align__(16) bf16 vt[64 * 128];
    __shared__ __align__(16) bf16 pmat[16 * 72];
    __shared__ float sc[16 * 68];
    __shared__ float sh_m[16], sh_l[16], sh_fac[16];
    __shared__ int sh_pos[16], sh_first[16];
    __shared__ __align__(16) bf16 kcur[8 * 136];
    __shared__ __align__(16) bf16 vcur[8 * 136];
    for (int i = tid; i < 16 * 136; i += 256) qs[i] = f2b(0.f);
    for (int i = tid; i < 16 * 72; i += 256) pmat[i] = f2b(0.f);
    __syncthreads();
    // Fused prep: one warp per (head-within-block, token) task.
    for (int pp = warp; pp < HPP * T; pp += 8) {
        int hh = pp / T;
        int tk = pp - hh * T;
        int hq = h0 + hh;
        const float* fb = fbase_s + (size_t)tk * QKVG_N;
        int pos = p0 + tk;
        int d0 = lane, d1 = lane + 32, d2 = lane + 64, d3 = lane + 96;
        float q0v = b2f(f2b(fb[hq * HD + d0]));
        float q1v = b2f(f2b(fb[hq * HD + d1]));
        float q2v = b2f(f2b(fb[hq * HD + d2]));
        float q3v = b2f(f2b(fb[hq * HD + d3]));
        float sq0 = __fmul_rn(q0v, q0v), sq1 = __fmul_rn(q1v, q1v);
        float sq2 = __fmul_rn(q2v, q2v), sq3 = __fmul_rn(q3v, q3v);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sq0 += __shfl_down_sync(0xffffffffu, sq0, o);
            sq1 += __shfl_down_sync(0xffffffffu, sq1, o);
            sq2 += __shfl_down_sync(0xffffffffu, sq2, o);
            sq3 += __shfl_down_sync(0xffffffffu, sq3, o);
        }
        float rq = 0.f;
        if (lane == 0) rq = rsqrtf((sq0 + sq1 + sq2 + sq3) / (float)HD + EPS);
        rq = __shfl_sync(0xffffffffu, rq, 0);
        float qn0 = b2f(f2b(q0v * rq * b2f(qw[d0])));
        float qn1 = b2f(f2b(q1v * rq * b2f(qw[d1])));
        float qn2 = b2f(f2b(q2v * rq * b2f(qw[d2])));
        float qn3 = b2f(f2b(q3v * rq * b2f(qw[d3])));
        float c0 = cosf((float)pos * invf[lane]), s0 = sinf((float)pos * invf[lane]);
        float c1 = cosf((float)pos * invf[lane + 32]), s1 = sinf((float)pos * invf[lane + 32]);
        bf16 q00 = f2b(__fmaf_rn(qn0, c0, -__fmul_rn(qn2, s0)));
        bf16 q20 = f2b(__fmaf_rn(qn0, s0, __fmul_rn(qn2, c0)));
        bf16 q11 = f2b(__fmaf_rn(qn1, c1, -__fmul_rn(qn3, s1)));
        bf16 q31 = f2b(__fmaf_rn(qn1, s1, __fmul_rn(qn3, c1)));
        int qr = hh * TPH + tk;
        qs[qr * 136 + d0] = q00;
        qs[qr * 136 + d2] = q20;
        qs[qr * 136 + d1] = q11;
        qs[qr * 136 + d3] = q31;
        if (hh == 0) {
            float k0 = b2f(f2b(fb[2048 + kvh * HD + d0]));
            float k1 = b2f(f2b(fb[2048 + kvh * HD + d1]));
            float k2 = b2f(f2b(fb[2048 + kvh * HD + d2]));
            float k3 = b2f(f2b(fb[2048 + kvh * HD + d3]));
            float sk0 = __fmul_rn(k0, k0), sk1 = __fmul_rn(k1, k1);
            float sk2 = __fmul_rn(k2, k2), sk3 = __fmul_rn(k3, k3);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                sk0 += __shfl_down_sync(0xffffffffu, sk0, o);
                sk1 += __shfl_down_sync(0xffffffffu, sk1, o);
                sk2 += __shfl_down_sync(0xffffffffu, sk2, o);
                sk3 += __shfl_down_sync(0xffffffffu, sk3, o);
            }
            float rk = 0.f;
            if (lane == 0) rk = rsqrtf((sk0 + sk1 + sk2 + sk3) / (float)HD + EPS);
            rk = __shfl_sync(0xffffffffu, rk, 0);
            float kn0 = b2f(f2b(k0 * rk * b2f(kw[d0])));
            float kn1 = b2f(f2b(k1 * rk * b2f(kw[d1])));
            float kn2 = b2f(f2b(k2 * rk * b2f(kw[d2])));
            float kn3 = b2f(f2b(k3 * rk * b2f(kw[d3])));
            bf16 vv0 = f2b(fb[2560 + kvh * HD + d0]);
            bf16 vv1 = f2b(fb[2560 + kvh * HD + d1]);
            bf16 vv2 = f2b(fb[2560 + kvh * HD + d2]);
            bf16 vv3 = f2b(fb[2560 + kvh * HD + d3]);
            vcur[tk * 136 + d0] = vv0;
            vcur[tk * 136 + d1] = vv1;
            vcur[tk * 136 + d2] = vv2;
            vcur[tk * 136 + d3] = vv3;
            if (write_packed) {
                uint8_t *vrow, *vsrow;
                if (kv4d_split_mode()) {
                    size_t idx = (size_t)pos * NKV + kvh;
                    vrow = (uint8_t*)vc_packed + idx * 64;
                    size_t soff = (size_t)S * NKV * 64 + idx * kv4d_split_sb();
                    vsrow = (uint8_t*)vc_packed + soff;
                } else {
                    vrow = (uint8_t*)vc_packed + ((size_t)pos * NKV + kvh) * d_kv4_row;
                    vsrow = vrow + 64;
                }
                kv4d_pack_row_warp(vrow, vsrow, b2f(vv0), b2f(vv1), b2f(vv2), b2f(vv3), lane);
            }
            bf16 k00 = f2b(__fmaf_rn(kn0, c0, -__fmul_rn(kn2, s0)));
            bf16 k20 = f2b(__fmaf_rn(kn0, s0, __fmul_rn(kn2, c0)));
            bf16 k11 = f2b(__fmaf_rn(kn1, c1, -__fmul_rn(kn3, s1)));
            bf16 k31 = f2b(__fmaf_rn(kn1, s1, __fmul_rn(kn3, c1)));
            kcur[tk * 136 + d0] = k00;
            kcur[tk * 136 + d2] = k20;
            kcur[tk * 136 + d1] = k11;
            kcur[tk * 136 + d3] = k31;
            if (write_packed) {
                uint8_t *krow, *ksrow;
                if (kv4d_split_mode()) {
                    size_t idx = (size_t)pos * NKV + kvh;
                    krow = (uint8_t*)kc_packed + idx * 64;
                    size_t soff = (size_t)S * NKV * 64 + idx * kv4d_split_sb();
                    ksrow = (uint8_t*)kc_packed + soff;
                } else {
                    krow = (uint8_t*)kc_packed + ((size_t)pos * NKV + kvh) * d_kv4_row;
                    ksrow = krow + 64;
                }
                kv4d_pack_row_warp(krow, ksrow, b2f(k00), b2f(k11), b2f(k20), b2f(k31), lane);
            }
        }
    }
    if (tid < 16) {
        int tk = tid & (TPH - 1);
        int tt = (tk < T) ? tk : T - 1;
        int posq = p0 + tt;
        sh_pos[tid] = posq; sh_first[tid] = 0;
        sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; sh_fac[tid] = 1.0f;
    }
    __syncthreads();
    uint32_t qa[8][4];
    #pragma unroll
    for (int kk = 0; kk < 8; kk++) {
        int grp = lane >> 3, r = lane & 7;
        int row = ((grp & 1) << 3) + r;
        int col = kk * 16 + ((grp >> 1) << 3);
        ldm_x4b(qa[kk], qs + row * 136 + col);
    }
    float oA[4] = {0, 0, 0, 0}, oB[4] = {0, 0, 0, 0};
    int nkeys = p0 + T;
    const int dkey = tid >> 2;
    const int dgrp = tid & 3;
    for (int base = 0; base < nkeys; base += 64) {
        int cnt = nkeys - base; if (cnt > 64) cnt = 64;
        if (dkey < cnt) {
            int j = base + dkey;
            const uint8_t *kr, *vr, *ksr, *vsr;
            if (kv4d_split_mode()) {
                size_t idx = (size_t)j * NKV + kvh;
                kr = (const uint8_t*)kc_packed + idx * 64;
                vr = (const uint8_t*)vc_packed + idx * 64;
                size_t soff = (size_t)S * NKV * 64 + idx * kv4d_split_sb();
                ksr = (const uint8_t*)kc_packed + soff;
                vsr = (const uint8_t*)vc_packed + soff;
            } else {
                const int rowb = d_kv4_row;
                kr = (const uint8_t*)kc_packed + ((size_t)j * NKV + kvh) * rowb;
                vr = (const uint8_t*)vc_packed + ((size_t)j * NKV + kvh) * rowb;
                ksr = kr + 64; vsr = vr + 64;
            }
            bf16 tmp[32];
            kv4d_deq_group(kr, ksr, dgrp, tmp);
            #pragma unroll
            for (int i = 0; i < 32; i++) {
                int dim = dgrp * 32 + i;
                int pch = (dkey >> 3) ^ (dim & 7);
                kt[dim * 64 + pch * 8 + (dkey & 7)] = tmp[i];
            }
            kv4d_deq_group(vr, vsr, dgrp, tmp);
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                int ch = dgrp * 4 + c;
                int pch = ch ^ (dkey & 7);
                *(uint4*)(vt + dkey * 128 + pch * 8) = *(const uint4*)(tmp + c * 8);
            }
        } else {
            uint4 z = make_uint4(0, 0, 0, 0);
            #pragma unroll
            for (int i = 0; i < 32; i++) {
                int dim = dgrp * 32 + i;
                int pch = (dkey >> 3) ^ (dim & 7);
                kt[dim * 64 + pch * 8 + (dkey & 7)] = f2b(0.f);
            }
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                int ch = dgrp * 4 + c;
                int pch = ch ^ (dkey & 7);
                *(uint4*)(vt + dkey * 128 + pch * 8) = z;
            }
        }
        __syncthreads();
        if (base + cnt - 1 >= p0) {
            int lk0 = p0 - base;
            for (int idx = tid; idx < T * 128; idx += 256) {
                int tk = idx >> 7, dim = idx & 127;
                int lk = lk0 + tk;
                if (lk >= 0 && lk < 64) {
                    int pch = (lk >> 3) ^ (dim & 7);
                    kt[dim * 64 + pch * 8 + (lk & 7)] = kcur[tk * 136 + dim];
                    int vpch = (dim >> 3) ^ (lk & 7);
                    vt[lk * 128 + vpch * 8 + (dim & 7)] = vcur[tk * 136 + dim];
                }
            }
        }
        __syncthreads();
        {
            float sacc[4] = {0, 0, 0, 0};
            int lsg = warp;
            #pragma unroll
            for (int kk = 0; kk < 8; kk++) {
                int dim = kk * 16 + (lane & 15);
                int pchunk = lsg ^ (dim & 7);
                uint32_t bb[2];
                ldm_x2_tb(bb, kt + dim * 64 + pchunk * 8);
                mma_bf16_f(sacc, qa[kk], bb[0], bb[1]);
            }
            int kcol = warp * 8 + 2 * t;
            int j0 = base + kcol, j1 = j0 + 1;
            float v0 = sacc[0] * 0.08838834764831845f, v1 = sacc[1] * 0.08838834764831845f;
            float v2 = sacc[2] * 0.08838834764831845f, v3 = sacc[3] * 0.08838834764831845f;
            if (j0 < sh_first[g] || j0 > sh_pos[g]) v0 = -1e30f;
            if (j1 < sh_first[g] || j1 > sh_pos[g]) v1 = -1e30f;
            sc[g * 68 + kcol] = v0;
            sc[g * 68 + kcol + 1] = v1;
            if (j0 < sh_first[g + 8] || j0 > sh_pos[g + 8]) v2 = -1e30f;
            if (j1 < sh_first[g + 8] || j1 > sh_pos[g + 8]) v3 = -1e30f;
            sc[(g + 8) * 68 + kcol] = v2;
            sc[(g + 8) * 68 + kcol + 1] = v3;
        }
        __syncthreads();
        for (int rr = warp; rr < 16; rr += 8) {
            int tk = rr & (TPH - 1);
            if (tk >= T) continue;
            float v0 = sc[rr * 68 + lane], v1 = sc[rr * 68 + lane + 32];
            float tm = warp_maxf(fmaxf(v0, v1));
            tm = __shfl_sync(0xffffffffu, tm, 0);
            float m_old = sh_m[rr];
            float nm = fmaxf(m_old, tm);
            float fac = (nm == m_old) ? 1.0f : expf(m_old - nm);
            float e0 = (v0 > -1e29f) ? expf(v0 - nm) : 0.f;
            float e1 = (v1 > -1e29f) ? expf(v1 - nm) : 0.f;
            float ts = warp_sum(e0 + e1);
            ts = __shfl_sync(0xffffffffu, ts, 0);
            pmat[rr * 72 + lane] = f2b(e0);
            pmat[rr * 72 + lane + 32] = f2b(e1);
            if (lane == 0) { sh_m[rr] = nm; sh_l[rr] = sh_l[rr] * fac + ts; sh_fac[rr] = fac; }
        }
        __syncthreads();
        float fg = sh_fac[g], fg8 = sh_fac[g + 8];
        oA[0] *= fg; oA[1] *= fg; oA[2] *= fg8; oA[3] *= fg8;
        oB[0] *= fg; oB[1] *= fg; oB[2] *= fg8; oB[3] *= fg8;
        #pragma unroll
        for (int kk = 0; kk < 4; kk++) {
            int grp = lane >> 3, r = lane & 7;
            int prow = ((grp & 1) << 3) + r;
            int pcol = kk * 16 + ((grp >> 1) << 3);
            uint32_t a[4];
            ldm_x4b(a, pmat + prow * 72 + pcol);
            int k0 = kk * 16;
            int kl = lane & 15;
            int cA = warp * 2, cB = cA + 1;
            uint32_t bA[2], bB[2];
            int key = k0 + kl;
            ldm_x2_tb(bA, vt + key * 128 + ((cA ^ (key & 7)) * 8));
            ldm_x2_tb(bB, vt + key * 128 + ((cB ^ (key & 7)) * 8));
            mma_bf16_f(oA, a, bA[0], bA[1]);
            mma_bf16_f(oB, a, bB[0], bB[1]);
        }
        __syncthreads();
    }
    {
        int ntA = warp * 2, ntB = warp * 2 + 1;
        int c0 = ntA * 8 + 2 * t, c1 = ntB * 8 + 2 * t;
        uint32_t* xw = reinterpret_cast<uint32_t*>(xpk);
        int rowA = g, rowB = g + 8;
        int hhA = rowA / TPH, tkA = rowA - hhA * TPH;
        int hhB = rowB / TPH, tkB = rowB - hhB * TPH;
        int hA = h0 + hhA, hB = h0 + hhB;
        if (tkA < T) {
            float inv = sh_l[rowA];
            float gt = 1.0f / (1.0f + expf(-fbase_s[(size_t)tkA * QKVG_N + 3072 + hA]));
            bf16* op = out_s + (size_t)tkA * HID + hA * HD;
            bf16 a0 = f2b((oA[0] / inv) * gt), a1 = f2b((oA[1] / inv) * gt);
            bf16 b0 = f2b((oB[0] / inv) * gt), b1 = f2b((oB[1] / inv) * gt);
            op[c0] = a0; op[c0 + 1] = a1;
            op[c1] = b0; op[c1 + 1] = b1;
            if (xpk) {
                if (xpk4m) {
                    xpk4_put_pair0(xpk, HID >> 5, xrow0 + tkA, hA * HD + c0, a0, a1);
                    xpk4_put_pair0(xpk, HID >> 5, xrow0 + tkA, hA * HD + c1, b0, b1);
                } else {
                    const int ks = hA * (HD / 16) + warp;
                    const int ln = tkA * 4 + t;
                    xw[((size_t)ks * 32 + ln) * 2 + 0] = h2_from_bf16_pair_v2(a0, a1);
                    xw[((size_t)ks * 32 + ln) * 2 + 1] = h2_from_bf16_pair_v2(b0, b1);
                }
            }
        }
        if (tkB < T) {
            float inv = sh_l[rowB];
            float gt = 1.0f / (1.0f + expf(-fbase_s[(size_t)tkB * QKVG_N + 3072 + hB]));
            bf16* op = out_s + (size_t)tkB * HID + hB * HD;
            bf16 a0 = f2b((oA[2] / inv) * gt), a1 = f2b((oA[3] / inv) * gt);
            bf16 b0 = f2b((oB[2] / inv) * gt), b1 = f2b((oB[3] / inv) * gt);
            op[c0] = a0; op[c0 + 1] = a1;
            op[c1] = b0; op[c1 + 1] = b1;
            if (xpk) {
                if (xpk4m) {
                    xpk4_put_pair0(xpk, HID >> 5, xrow0 + tkB, hB * HD + c0, a0, a1);
                    xpk4_put_pair0(xpk, HID >> 5, xrow0 + tkB, hB * HD + c1, b0, b1);
                } else {
                    const int ks = hB * (HD / 16) + warp;
                    const int ln = tkB * 4 + t;
                    xw[((size_t)ks * 32 + ln) * 2 + 0] = h2_from_bf16_pair_v2(a0, a1);
                    xw[((size_t)ks * 32 + ln) * 2 + 1] = h2_from_bf16_pair_v2(b0, b1);
                }
            }
        }
    }
}

// ===== r3/prefill: optimized packed-4bit prefill attention (QG=32 queries/CTA) =====
// 16 warps (512 threads), 64-key tiles:
//  - warp (qh,kg), qh=warp>>3, kg=warp&7: QK 16 queries x 8 keys (1 unit/warp, 8 mma)
//  - softmax: half-warp per query row (2 rows/warp); lane ll holds keys
//    {ll, ll+32, ll+16, ll+48} via permuted sc layout (float4 load), local+16-lane
//    butterfly reductions in the exact base warp_sum addition order; branchless expf
//  - PV: warp w = dim chunk dg=w (8 dims), both query halves (2 units/warp, 8 mma)
//  - decoded K/V tile shared across 32 queries (2x fewer decodes vs 16-query CTA)
//  - Q fragments preloaded to regs once; PV B via swizzled vt + ldmatrix.trans;
//    P A via ldmatrix.x4; packed KV next-tile prefetch in registers; unified stores.
// Dequant math (I2FP + fma with -7.5*sc) is bitwise identical to kv4d_deq_group.
__device__ __forceinline__ uint32_t kv4d_f2b2(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}

__device__ __forceinline__ void kv4d_deq_reg(uint2 a, uint2 b, float sc, uint32_t out16[16]) {
    float m75 = -7.5f * sc;
    uint32_t w[4] = {a.x, a.y, b.x, b.y};
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        uint32_t byte = (w[i >> 2] >> ((i & 3) * 8)) & 0xffu;
        float f0 = __fmaf_rn((float)(byte & 15u), sc, m75);
        float f1 = __fmaf_rn((float)(byte >> 4), sc, m75);
        out16[i] = kv4d_f2b2(f0, f1);
    }
}

__device__ __forceinline__ int kv4_pos(int k) {
    return 4 * (k & 15) + 2 * ((k >> 4) & 1) + ((k >> 5) & 1);
}

__global__ void __launch_bounds__(512, 2) k_attn_kv4_direct_mma_q32(
        const bf16* qbuf, const float* fbase, const int* p0d, int T,
        const bf16* kc_packed, const bf16* vc_packed, bf16* out, int S,
        const bf16* qw, const bf16* kw, const float* invf) {
    const int h = blockIdx.x, qb = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int p0 = *p0d;
    const int q0 = qb * 32;
    const int qh = warp >> 3, kg = warp & 7, kvh = h / 4;
    __shared__ __align__(16) bf16 kt[64 * 136];
    __shared__ __align__(16) bf16 vt[64 * 128];
    __shared__ __align__(16) bf16 pmat[32 * 72];
    __shared__ __align__(16) float sc[32 * 68];
    __shared__ float sh_m[32], sh_l[32], sh_fac[32];
    if (tid < 32) { sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; sh_fac[tid] = 1.0f; }
    uint32_t qa[8][4];
    {
        int r0 = q0 + qh * 16 + g;     if (r0 >= T) r0 = T - 1;
        int r1 = q0 + qh * 16 + g + 8; if (r1 >= T) r1 = T - 1;
        const bf16* qp0 = qbuf + (size_t)r0 * NHEADS * HD + h * HD;
        const bf16* qp1 = qbuf + (size_t)r1 * NHEADS * HD + h * HD;
        #pragma unroll
        for (int kk = 0; kk < 8; kk++) {
            int koff = kk * 16 + 2 * t;
            qa[kk][0] = *(const uint32_t*)(qp0 + koff);
            qa[kk][1] = *(const uint32_t*)(qp1 + koff);
            qa[kk][2] = *(const uint32_t*)(qp0 + koff + 8);
            qa[kk][3] = *(const uint32_t*)(qp1 + koff + 8);
        }
    }
    float oA[4] = {0, 0, 0, 0}, oB[4] = {0, 0, 0, 0};
    const int dkey = tid >> 3, dsub = tid & 7;
    const int dgrp = dsub & 3;
    const bool isK = (dsub < 4);
    const uint8_t* pkbase = isK ? (const uint8_t*)kc_packed : (const uint8_t*)vc_packed;
    auto ld_packed = [&](int j, uint2& a, uint2& b, float& sc) {
        const size_t idx = (size_t)j * NKV + kvh;
        if (kv4d_split_mode()) {
            const uint8_t* rb = pkbase + idx * 64;
            const uint8_t* sr = pkbase + (size_t)S * NKV * 64 + idx * kv4d_split_sb();
            a = *(const uint2*)(rb + dgrp * 16); b = *(const uint2*)(rb + dgrp * 16 + 8);
            sc = kv4d_get_scale(rb, sr, dgrp);
        } else {
            const uint8_t* rb = pkbase + idx * (size_t)d_kv4_row;
            a = *(const uint2*)(rb + dgrp * 16); b = *(const uint2*)(rb + dgrp * 16 + 8);
            sc = kv4d_get_scale(rb, rb + 64, dgrp);
        }
    };
    int tlast = (q0 + 31 < T) ? q0 + 31 : T - 1;
    int nkeys = p0 + tlast + 1;
    const int dg = warp;
    uint2 pa = make_uint2(0, 0), pb = make_uint2(0, 0); float psc = 1.0f;
    {
        int j = dkey;
        if (j < nkeys) ld_packed(j, pa, pb, psc);
    }
    int lh = lane >> 4, ll = lane & 15;
    for (int base = 0; base < nkeys; base += 64) {
        int cnt = nkeys - base; if (cnt > 64) cnt = 64;
        uint32_t pk[16];
        if (dkey < cnt) kv4d_deq_reg(pa, pb, psc, pk);
        else {
            #pragma unroll
            for (int i = 0; i < 16; i++) pk[i] = 0;
        }
        {
            int jn = base + 64 + dkey;
            if (jn < nkeys) ld_packed(jn, pa, pb, psc);
        }
        {
            bf16* kb = kt + dkey * 136 + dgrp * 32;
            bf16* vb = vt + dkey * 128;
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                bf16* dst = isK ? (kb + c * 8) : (vb + (((dgrp * 4 + c) ^ (dkey & 7)) * 8));
                *(uint4*)dst = make_uint4(pk[4 * c], pk[4 * c + 1], pk[4 * c + 2], pk[4 * c + 3]);
            }
        }
        __syncthreads();
        {
            float sacc[4] = {0, 0, 0, 0};
            int key0 = kg * 8 + g;
            const bf16* krow = kt + key0 * 136;
            #pragma unroll
            for (int kk = 0; kk < 8; kk++) {
                uint32_t b0 = *(const uint32_t*)(krow + kk * 16 + 2 * t);
                uint32_t b1 = *(const uint32_t*)(krow + kk * 16 + 8 + 2 * t);
                mma_bf16_f(sacc, qa[kk], b0, b1);
            }
            int kcol = kg * 8 + 2 * t;
            int j0 = base + kcol, j1 = j0 + 1;
            int rr0 = qh * 16 + g, rr1 = rr0 + 8;
            int tt0 = q0 + rr0; if (tt0 >= T) tt0 = T - 1;
            int tt1 = q0 + rr1; if (tt1 >= T) tt1 = T - 1;
            int pos0 = p0 + tt0, pos1 = p0 + tt1;
            int pbase = kv4_pos(kcol);
            float v0 = sacc[0] * 0.08838834764831845f, v1 = sacc[1] * 0.08838834764831845f;
            if (j0 > pos0) v0 = -1e30f;
            if (j1 > pos0) v1 = -1e30f;
            sc[rr0 * 68 + pbase] = v0;
            sc[rr0 * 68 + pbase + 4] = v1;
            float v2 = sacc[2] * 0.08838834764831845f, v3 = sacc[3] * 0.08838834764831845f;
            if (j0 > pos1) v2 = -1e30f;
            if (j1 > pos1) v3 = -1e30f;
            sc[rr1 * 68 + pbase] = v2;
            sc[rr1 * 68 + pbase + 4] = v3;
        }
        __syncthreads();
        {
            int row = warp * 2 + lh;
            const float4 vv = *(const float4*)(sc + row * 68 + 4 * ll);
            float tm = fmaxf(fmaxf(vv.x, vv.y), fmaxf(vv.z, vv.w));
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, o));
            float m_old = sh_m[row];
            float nm = fmaxf(m_old, tm);
            float fac = expf(m_old - nm);
            float e0 = expf(vv.x - nm), e1 = expf(vv.y - nm), e2 = expf(vv.z - nm), e3 = expf(vv.w - nm);
            float r = (e0 + e1) + (e2 + e3);
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) r += __shfl_xor_sync(0xffffffffu, r, o);
            pmat[row * 72 + ll] = f2b(e0);
            pmat[row * 72 + ll + 32] = f2b(e1);
            pmat[row * 72 + ll + 16] = f2b(e2);
            pmat[row * 72 + ll + 48] = f2b(e3);
            if (ll == 0) { sh_m[row] = nm; sh_l[row] = sh_l[row] * fac + r; sh_fac[row] = fac; }
        }
        __syncthreads();
        {
            int rA0 = g, rA1 = g + 8, rB0 = 16 + g, rB1 = 16 + g + 8;
            float fA0 = sh_fac[rA0], fA1 = sh_fac[rA1], fB0 = sh_fac[rB0], fB1 = sh_fac[rB1];
            oA[0] *= fA0; oA[1] *= fA0; oA[2] *= fA1; oA[3] *= fA1;
            oB[0] *= fB0; oB[1] *= fB0; oB[2] *= fB1; oB[3] *= fB1;
            int grp = lane >> 3, r = lane & 7;
            int prow = ((grp & 1) << 3) + r;
            int pcoloff = (grp >> 1) << 3;
            #pragma unroll
            for (int kk = 0; kk < 4; kk++) {
                int pcol = kk * 16 + pcoloff;
                uint32_t a0[4], a1[4];
                ldm_x4b(a0, pmat + prow * 72 + pcol);
                ldm_x4b(a1, pmat + (16 + prow) * 72 + pcol);
                int key = kk * 16 + (lane & 15);
                uint32_t bb[2];
                ldm_x2_tb(bb, vt + key * 128 + ((dg ^ (key & 7)) * 8));
                mma_bf16_f(oA, a0, bb[0], bb[1]);
                mma_bf16_f(oB, a1, bb[0], bb[1]);
            }
        }
        __syncthreads();
    }
    {
        const int dims = dg * 8 + 2 * t;
#define KV4Q32_EMIT(rr_in, o0, o1) do { \
            int _rr = (rr_in); int _tt = q0 + _rr; \
            if (_tt < T) { \
                float _inv = sh_l[_rr]; \
                float _gt = 1.0f / (1.0f + expf(-fbase[(size_t)_tt * QKVG_N + 3072 + h])); \
                bf16* _op = out + (size_t)_tt * HID + h * HD + dims; \
                _op[0] = f2b(((o0) / _inv) * _gt); \
                _op[1] = f2b(((o1) / _inv) * _gt); \
            } \
        } while (0)
        KV4Q32_EMIT(g, oA[0], oA[1]);
        KV4Q32_EMIT(g + 8, oA[2], oA[3]);
        KV4Q32_EMIT(16 + g, oB[0], oB[1]);
        KV4Q32_EMIT(24 + g, oB[2], oB[3]);
#undef KV4Q32_EMIT
    }
}
