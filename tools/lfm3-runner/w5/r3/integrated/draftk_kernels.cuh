// w5/draftk: batched small-kernel set for the S=16 batched Lottolabs drafter.
// Included from lfm3_mix_serveN.cu after the canonical ld_* kernels. All kernels keep the
// per-row arithmetic/reduction order of the corresponding per-slot kernels (bitwise-identical
// per slot when given the same inputs); only the slot dimension is folded into one grid.
#pragma once

struct LdPN {
    const int* anc;
    const int* ad;
    const bf16* ctx;
    const bf16* kring;
    const bf16* vring;
    int* tok;
    float* margin;
};

// batched k_ld_init_rmsw: one launch for N slots (grid N*8 rows, 256 threads/row)
__global__ void k_ld_init_rmsw_b(const LdPN* __restrict__ pn, const bf16* __restrict__ embed,
                                 const bf16* __restrict__ gain, const bf16* __restrict__ mask,
                                 const bf16* __restrict__ w, float* __restrict__ h, bf16* __restrict__ out) {
    int row = blockIdx.x;
    int s = row >> 3, t = row & 7;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float ws[8];
    const LdPN& p = pn[s];
    int a = *p.ad;
    const bf16* erow = embed + (size_t)(*p.anc) * LD_D;
    const bf16* crow = p.ctx + (size_t)((a - 1) & (LD_WIN - 1)) * LD_D;
    float* hp = h + (size_t)row * LD_D;
    bf16* op = out + (size_t)row * LD_D;
    float hv[8];
    float ssum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int j = tid + i * 256;
        float v = b2f(erow[j]) + b2f(gain[j]) * b2f(crow[j]) + b2f(mask[(size_t)t * LD_D + j]);
        hp[j] = v;
        hv[i] = v;
        ssum += v * v;
    }
    ssum = warp_sum(ssum);
    if (lane == 0) ws[warp] = ssum;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int q = 0; q < 8; q++) tot += ws[q];
    float r = rsqrtf(tot / (float)LD_D + 1e-5f);
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int j = tid + i * 256;
        op[j] = f2b(hv[i] * r * b2f(w[j]));
    }
}

// batched k_ld_addrmsw: rows = N*8 contiguous rows of h/adds/out, grid rows
__global__ void k_ld_addrmsw_b(float* __restrict__ h, const float* __restrict__ adds,
                               const bf16* __restrict__ w, bf16* __restrict__ out, int rows) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float ws[8];
    float* hp = h + (size_t)row * LD_D;
    const float* ap = adds + (size_t)row * LD_D;
    bf16* op = out + (size_t)row * LD_D;
    float hv[8];
    float ssum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int j = tid + i * 256;
        float v = hp[j] + ap[j];
        hp[j] = v;
        hv[i] = v;
        ssum += v * v;
    }
    ssum = warp_sum(ssum);
    if (lane == 0) ws[warp] = ssum;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int q = 0; q < 8; q++) tot += ws[q];
    float r = rsqrtf(tot / (float)LD_D + 1e-5f);
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int j = tid + i * 256;
        op[j] = f2b(hv[i] * r * b2f(w[j]));
    }
}

// batched k_ld_addrmsw_b_sel: r3/draft head row subset: only local block rows t = 1..kneed
// (the verify rows) of each slot, written compactly to rows i = s*kneed + (t-1).
// Same per-row arithmetic/reduction order as k_ld_addrmsw_b (bitwise same for those rows).
__global__ void k_ld_addrmsw_b_sel(float* __restrict__ h, const float* __restrict__ adds,
                                   const bf16* __restrict__ w, bf16* __restrict__ out, int kneed) {
    int i = blockIdx.x;
    int s = i / kneed, t = 1 + i - s * kneed;
    int row = s * 8 + t;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float ws[8];
    float* hp = h + (size_t)row * LD_D;
    const float* ap = adds + (size_t)row * LD_D;
    bf16* op = out + (size_t)i * LD_D;
    float hv[8];
    float ssum = 0.f;
#pragma unroll
    for (int q = 0; q < 8; q++) {
        int j = tid + q * 256;
        float v = hp[j] + ap[j];
        hp[j] = v;
        hv[q] = v;
        ssum += v * v;
    }
    ssum = warp_sum(ssum);
    if (lane == 0) ws[warp] = ssum;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int q = 0; q < 8; q++) tot += ws[q];
    float r = rsqrtf(tot / (float)LD_D + 1e-5f);
#pragma unroll
    for (int q = 0; q < 8; q++) {
        int j = tid + q * 256;
        op[j] = f2b(hv[q] * r * b2f(w[j]));
    }
}

// batched k_ld_argmax_b_sel: head rows are compacted (i = s*kneed + t-1, t in 1..kneed);
// writes pn[s].tok[t]/margin[t]. Same top-2 arithmetic/tie order as k_ld_argmax_b.
__global__ void k_ld_argmax_b_sel(const float* __restrict__ logits, const LdPN* __restrict__ pn,
                                  const int* __restrict__ vocab, int kneed) {
    int row = blockIdx.x, s = row / kneed, t = 1 + row - s * kneed;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float sv1[32], sv2[32];
    __shared__ int si1[32];
    const float* x = logits + (size_t)row * LD_VD;
    float v1 = -1e30f, v2 = -1e30f;
    int i1 = 0;
    int n4 = LD_VD >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int i = tid; i < n4; i += blockDim.x) {
        float4 v = x4[i];
        int b = i * 4;
        float a[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float val = a[j];
            if (val > v1) { v2 = v1; v1 = val; i1 = b + j; }
            else if (val > v2) v2 = val;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        float ov1 = __shfl_down_sync(0xffffffffu, v1, o), ov2 = __shfl_down_sync(0xffffffffu, v2, o);
        int oi1 = __shfl_down_sync(0xffffffffu, i1, o);
        if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) { v2 = fmaxf(v1, ov2); v1 = ov1; i1 = oi1; }
        else v2 = fmaxf(ov1, v2);
    }
    if (lane == 0) { sv1[warp] = v1; sv2[warp] = v2; si1[warp] = i1; }
    __syncthreads();
    if (tid == 0) {
        float a1 = sv1[0], a2 = sv2[0];
        int ai = si1[0];
        for (int q = 1; q < 32; q++) {
            float b1 = sv1[q], b2 = sv2[q];
            int bi = si1[q];
            if (b1 > a1 || (b1 == a1 && bi < ai)) { a2 = fmaxf(a1, b2); a1 = b1; ai = bi; }
            else a2 = fmaxf(b1, a2);
        }
        pn[s].tok[t] = vocab[ai];
        pn[s].margin[t] = a1 - a2;
    }
}

// r3/draft: scatter fused head top-2 (raw vocab row index + margin) into pn[s].tok/margin
// rows t = 1..kneed of each slot (compact row i = s*kneed + t-1).
__global__ void k_ld_scatter_sel(const int* __restrict__ ridx, const float* __restrict__ rmrg,
                                 const int* __restrict__ vocab, const LdPN* __restrict__ pn,
                                 int kneed, int hd) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hd) return;
    int s = i / kneed, t = 1 + i - s * kneed;
    pn[s].tok[t] = vocab[ridx[i]];
    pn[s].margin[t] = rmrg[i];
}
// compare two float buffers (bitwise) and record diff count + max abs diff (debug)
__global__ void k_cmp_f32(const float* a, const float* b, size_t n, int* bad, float* maxd) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    float md = 0.f; int nb = 0;
    for (; i < n; i += (size_t)gridDim.x * blockDim.x) {
        if (__float_as_int(a[i]) != __float_as_int(b[i])) {
            nb++;
            float d = fabsf(a[i] - b[i]); if (d > md) md = d;
        }
    }
    if (nb) atomicAdd(bad, nb);
    if (md > 0.f) atomicMax(reinterpret_cast<int*>(maxd), __float_as_int(md));
}

// parity check: pn[s].tok/margin rows 1..kneed must equal vocab[ridx]/rmrg
__global__ void k_ld_chk_htop(const int* __restrict__ ridx, const float* __restrict__ rmrg,
                              const int* __restrict__ vocab, const LdPN* __restrict__ pn,
                              int kneed, int hd, int* __restrict__ bad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hd) return;
    int s = i / kneed, t = 1 + i - s * kneed;
    if (pn[s].tok[t] != vocab[ridx[i]] || __float_as_int(pn[s].margin[t]) != __float_as_int(rmrg[i])) {
        printf("HTOPCHKBAD i=%d s=%d t=%d pn(%d,%.9g,%08x) fused(%d,%.9g,%08x)\n", i, s, t,
               pn[s].tok[t], pn[s].margin[t], __float_as_int(pn[s].margin[t]),
               vocab[ridx[i]], rmrg[i], __float_as_int(rmrg[i]));
        atomicAdd(bad, 1);
    }
}

// batched k_ld_argmax: grid N*8, one block per (slot, row); writes pn[s].tok[r]/margin[r]
__global__ void k_ld_argmax_b(const float* __restrict__ logits, const LdPN* __restrict__ pn,
                              const int* __restrict__ vocab) {
    int row = blockIdx.x, s = row >> 3, r = row & 7;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float sv1[32], sv2[32];
    __shared__ int si1[32];
    const float* x = logits + (size_t)row * LD_VD;
    float v1 = -1e30f, v2 = -1e30f;
    int i1 = 0;
    int n4 = LD_VD >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int i = tid; i < n4; i += blockDim.x) {
        float4 v = x4[i];
        int b = i * 4;
        float a[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float val = a[j];
            if (val > v1) { v2 = v1; v1 = val; i1 = b + j; }
            else if (val > v2) v2 = val;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        float ov1 = __shfl_down_sync(0xffffffffu, v1, o), ov2 = __shfl_down_sync(0xffffffffu, v2, o);
        int oi1 = __shfl_down_sync(0xffffffffu, i1, o);
        if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) { v2 = fmaxf(v1, ov2); v1 = ov1; i1 = oi1; }
        else v2 = fmaxf(ov1, v2);
    }
    if (lane == 0) { sv1[warp] = v1; sv2[warp] = v2; si1[warp] = i1; }
    __syncthreads();
    if (tid == 0) {
        float a1 = sv1[0], a2 = sv2[0];
        int ai = si1[0];
        for (int q = 1; q < 32; q++) {
            float b1 = sv1[q], b2 = sv2[q];
            int bi = si1[q];
            if (b1 > a1 || (b1 == a1 && bi < ai)) { a2 = fmaxf(a1, b2); a1 = b1; ai = bi; }
            else a2 = fmaxf(b1, a2);
        }
        pn[s].tok[r] = vocab[ai];
        pn[s].margin[r] = a1 - a2;
    }
}

// batched k_ld_attn2sb: grid dim3(16*(8/RPB), N); bitwise same per-row math as k_ld_attn2sb
template <int RPB, int NW = RPB>
__global__ void __launch_bounds__(NW * 32, 1)
k_ld_attn2sb_b(const float* __restrict__ fqkv_base, const bf16* __restrict__ qn,
               const bf16* __restrict__ kn, const float* __restrict__ invf,
               const LdPN* __restrict__ pn, int l, int T, bf16* __restrict__ out_base) {
    constexpr int RB = 8 / RPB;
    int s = blockIdx.y;
    int h = blockIdx.x / RB;
    int r0 = (blockIdx.x % RB) * RPB;
    int kvh = h / 4;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const LdPN& p = pn[s];
    int a = *p.ad;
    int nctx = (a < LD_WIN) ? a : LD_WIN;
    int wstart = a - nctx;
    int nkeys = nctx + T;
    const float* fqkv = fqkv_base + (size_t)s * 8 * 3072;
    bf16* out = out_base + (size_t)s * 8 * LD_D;
    const bf16* kring_l = p.kring + (size_t)l * LD_WIN * 512;
    const bf16* vring_l = p.vring + (size_t)l * LD_WIN * 512;
    __shared__ __align__(16) float qf[RPB][128];
    __shared__ __align__(16) bf16 kbs[8][128];
    __shared__ __align__(16) bf16 vbs[8][128];
    __shared__ __align__(16) bf16 ktf[32 * 132];
    __shared__ __align__(16) bf16 vtf[32 * 132];
    __shared__ float sc[RPB][32];
    __shared__ float sh_m[RPB], sh_l[RPB];
    constexpr int SW = (NW < 8) ? NW : 8;
    int qstart = (NW > 8) ? (warp - 8) : warp;
    if (qstart >= 0) for (int r = qstart; r < RPB; r += NW) {
        int gr = r0 + r, ln = lane;
        {
            const float* src = fqkv + (size_t)gr * 3072 + h * 128;
            float v0 = src[ln], v1 = src[ln + 32], v2 = src[ln + 64], v3 = src[ln + 96];
            float s0 = warp_sum(v0 * v0), s1 = warp_sum(v1 * v1), s2 = warp_sum(v2 * v2), s3 = warp_sum(v3 * v3);
            s0 = __shfl_sync(0xffffffffu, s0, 0); s1 = __shfl_sync(0xffffffffu, s1, 0);
            s2 = __shfl_sync(0xffffffffu, s2, 0); s3 = __shfl_sync(0xffffffffu, s3, 0);
            float rn = rsqrtf((s0 + s1 + s2 + s3) / 128.f + 1e-5f);
            float a0 = v0 * rn * b2f(qn[ln]), a1 = v2 * rn * b2f(qn[ln + 64]);
            float ang = (float)(a + gr) * invf[ln];
            float c = __cosf(ang), sn = __sinf(ang);
            qf[r][ln] = b2f(f2b(a0 * c - a1 * sn));
            qf[r][ln + 64] = b2f(f2b(a1 * c + a0 * sn));
            float b0 = v1 * rn * b2f(qn[ln + 32]), b1 = v3 * rn * b2f(qn[ln + 96]);
            float ang2 = (float)(a + gr) * invf[ln + 32];
            float c2 = __cosf(ang2), s2n = __sinf(ang2);
            qf[r][ln + 32] = b2f(f2b(b0 * c2 - b1 * s2n));
            qf[r][ln + 96] = b2f(f2b(b1 * c2 + b0 * s2n));
        }
    }
    for (int gr = warp; gr < 8; gr += NW) {
        int ln = lane;
        {
            const float* src = fqkv + (size_t)gr * 3072 + 2048 + kvh * 128;
            float v0 = src[ln], v1 = src[ln + 32], v2 = src[ln + 64], v3 = src[ln + 96];
            float s0 = warp_sum(v0 * v0), s1 = warp_sum(v1 * v1), s2 = warp_sum(v2 * v2), s3 = warp_sum(v3 * v3);
            s0 = __shfl_sync(0xffffffffu, s0, 0); s1 = __shfl_sync(0xffffffffu, s1, 0);
            s2 = __shfl_sync(0xffffffffu, s2, 0); s3 = __shfl_sync(0xffffffffu, s3, 0);
            float rn = rsqrtf((s0 + s1 + s2 + s3) / 128.f + 1e-5f);
            float a0 = v0 * rn * b2f(kn[ln]), a1 = v2 * rn * b2f(kn[ln + 64]);
            float ang = (float)(a + gr) * invf[ln];
            float c = __cosf(ang), sn = __sinf(ang);
            kbs[gr][ln] = f2b(a0 * c - a1 * sn);
            kbs[gr][ln + 64] = f2b(a1 * c + a0 * sn);
            float b0 = v1 * rn * b2f(kn[ln + 32]), b1 = v3 * rn * b2f(kn[ln + 96]);
            float ang2 = (float)(a + gr) * invf[ln + 32];
            float c2 = __cosf(ang2), s2n = __sinf(ang2);
            kbs[gr][ln + 32] = f2b(b0 * c2 - b1 * s2n);
            kbs[gr][ln + 96] = f2b(b1 * c2 + b0 * s2n);
        }
        {
            const float* src = fqkv + (size_t)gr * 3072 + 2560 + kvh * 128;
            vbs[gr][ln] = f2b(src[ln]); vbs[gr][ln + 32] = f2b(src[ln + 32]);
            vbs[gr][ln + 64] = f2b(src[ln + 64]); vbs[gr][ln + 96] = f2b(src[ln + 96]);
        }
    }
    if (tid < RPB) { sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; }
    __syncthreads();
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const int kg = lane >> 3, dc = lane & 7;
    const int swj = warp * (32 / SW) + kg;
    const bool loader = (warp < SW);
    uint4 pk0, pk1, pv0, pv1;
    #define LD_STAGE(BASE) do { \
        int _b = (BASE); \
        int jj = swj; \
        if (loader && jj < 32) { \
            int j = _b + jj; \
            const bf16* kp; const bf16* vp; \
            if (j < nctx) { \
                int slot = (wstart + j) & (LD_WIN - 1); \
                kp = kring_l + (size_t)slot * 512 + kvh * 128; \
                vp = vring_l + (size_t)slot * 512 + kvh * 128; \
            } else { \
                int r = j - nctx; \
                kp = kbs[r]; vp = vbs[r]; \
            } \
            pk0 = *reinterpret_cast<const uint4*>(kp + dc * 8); \
            pk1 = *reinterpret_cast<const uint4*>(kp + 64 + dc * 8); \
            pv0 = *reinterpret_cast<const uint4*>(vp + dc * 8); \
            pv1 = *reinterpret_cast<const uint4*>(vp + 64 + dc * 8); \
        } \
    } while (0)
    #define ST_STAGE(BASE, CNT) do { \
        int _b = (BASE), _cnt = (CNT); \
        int jj = swj; \
        if (loader && jj < _cnt) { \
            uint2* kd0 = reinterpret_cast<uint2*>(ktf + jj * 132 + dc * 8); \
            kd0[0] = make_uint2(pk0.x, pk0.y); kd0[1] = make_uint2(pk0.z, pk0.w); \
            uint2* kd1 = reinterpret_cast<uint2*>(ktf + jj * 132 + 64 + dc * 8); \
            kd1[0] = make_uint2(pk1.x, pk1.y); kd1[1] = make_uint2(pk1.z, pk1.w); \
            uint2* vd0 = reinterpret_cast<uint2*>(vtf + jj * 132 + dc * 8); \
            vd0[0] = make_uint2(pv0.x, pv0.y); vd0[1] = make_uint2(pv0.z, pv0.w); \
            uint2* vd1 = reinterpret_cast<uint2*>(vtf + jj * 132 + 64 + dc * 8); \
            vd1[0] = make_uint2(pv1.x, pv1.y); vd1[1] = make_uint2(pv1.z, pv1.w); \
        } \
    } while (0)
    if (nkeys > 0) {
        int c0 = nkeys; if (c0 > 32) c0 = 32;
        LD_STAGE(0); ST_STAGE(0, c0);
        __syncthreads();
    }
    for (int base = 0; base < nkeys; base += 32) {
        int cnt = nkeys - base; if (cnt > 32) cnt = 32;
        int next = base + 32;
        if (next < nkeys) {
            int cn = nkeys - next; if (cn > 32) cn = 32;
            LD_STAGE(next);
        }
        if (warp < RPB) {
            float score = -1e30f;
            if (lane < cnt) {
                const float* qp = qf[warp];
                const bf16* kp = ktf + lane * 132;
                #define LD_B(l) ( (ld_qk_p4b(qp, kp, (l)) + ld_qk_p4b(qp, kp, (l) + 16)) + (ld_qk_p4b(qp, kp, (l) + 8) + ld_qk_p4b(qp, kp, (l) + 24)) )
                float c0 = LD_B(0) + LD_B(4), c1 = LD_B(1) + LD_B(5), c2 = LD_B(2) + LD_B(6), c3 = LD_B(3) + LD_B(7);
                #undef LD_B
                score = (((c0 + c2) + (c1 + c3))) * 0.08838834764831845f;
            }
            float tm = (lane < cnt) ? score : -1e30f;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) tm = fmaxf(tm, __shfl_down_sync(0xffffffffu, tm, o));
            tm = __shfl_sync(0xffffffffu, tm, 0);
            float m_old = sh_m[warp];
            float nm = fmaxf(m_old, tm);
            float fac = (nm == m_old) ? 1.0f : expf(m_old - nm);
            float e = (lane < cnt) ? expf(score - nm) : 0.f;
            float ts = e;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ts += __shfl_down_sync(0xffffffffu, ts, o);
            ts = __shfl_sync(0xffffffffu, ts, 0);
            if (lane < cnt) sc[warp][lane] = e;
            if (lane == 0) { sh_m[warp] = nm; sh_l[warp] = sh_l[warp] * fac + ts; }
            #pragma unroll
            for (int k = 0; k < 4; k++) acc[k] *= fac;
            if (cnt == 32) {
                #pragma unroll
                for (int jj = 0; jj < 32; jj++) {
                    float w = sc[warp][jj];
                    uint2 vw = *reinterpret_cast<const uint2*>(vtf + jj * 132 + 4 * lane);
                    float2 va = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw.x));
                    float2 vb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw.y));
                    acc[0] = fmaf(w, va.x, acc[0]); acc[1] = fmaf(w, va.y, acc[1]);
                    acc[2] = fmaf(w, vb.x, acc[2]); acc[3] = fmaf(w, vb.y, acc[3]);
                }
            } else {
                for (int jj = 0; jj < cnt; jj++) {
                    float w = sc[warp][jj];
                    uint2 vw = *reinterpret_cast<const uint2*>(vtf + jj * 132 + 4 * lane);
                    float2 va = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw.x));
                    float2 vb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw.y));
                    acc[0] = fmaf(w, va.x, acc[0]); acc[1] = fmaf(w, va.y, acc[1]);
                    acc[2] = fmaf(w, vb.x, acc[2]); acc[3] = fmaf(w, vb.y, acc[3]);
                }
            }
        }
        __syncthreads();
        if (next < nkeys) {
            int cn = nkeys - next; if (cn > 32) cn = 32;
            ST_STAGE(next, cn);
            __syncthreads();
        }
    }
    #undef LD_STAGE
    #undef ST_STAGE
    __syncthreads();
    if (warp < RPB) {
        float inv = 1.0f / sh_l[warp];
        bf16* op = out + (size_t)(r0 + warp) * LD_D + h * 128;
        #pragma unroll
        for (int k = 0; k < 4; k++) op[4 * lane + k] = f2b(acc[k] * inv);
    }
}



// ===== r3/draft: 4-head (one KV head) shared attention block =====
// One block per (kvh, slot, row group of RG rows), 8 warps. Each block handles RG rows x 4 GQA
// heads of the kv head (tasks = RG*4; warp w handles tasks w, w+8, ...), so the context k/v
// ring rows and the kv head's block-row k/v vectors are staged once per RG rows instead of once
// per (head, row-group) block. Per (slot,row,head) score / softmax / value arithmetic and
// accumulation order are copied verbatim from k_ld_attn2sb_b (bitwise identical outputs).
template <int RG>
__global__ void __launch_bounds__(256, 1)
k_ld_attn2sb_b4(const float* __restrict__ fqkv_base, const bf16* __restrict__ qn,
                const bf16* __restrict__ kn, const float* __restrict__ invf,
                const LdPN* __restrict__ pn, int l, int T, bf16* __restrict__ out_base) {
    static_assert(RG == 2 || RG == 4 || RG == 8, "row group");
    constexpr int NTASK = RG * 4;
    constexpr int TPC = NTASK / 8;  // tasks per warp
    int kvh = blockIdx.x;
    int s = blockIdx.y;
    int r0 = blockIdx.z * RG;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const LdPN& p = pn[s];
    int a = *p.ad;
    int nctx = (a < LD_WIN) ? a : LD_WIN;
    int wstart = a - nctx;
    int nkeys = nctx + T;
    const float* fqkv = fqkv_base + (size_t)s * 8 * 3072;
    bf16* out = out_base + (size_t)s * 8 * LD_D;
    const bf16* kring_l = p.kring + (size_t)l * LD_WIN * 512;
    const bf16* vring_l = p.vring + (size_t)l * LD_WIN * 512;
    __shared__ __align__(16) float qf[NTASK][128];
    __shared__ __align__(16) bf16 kbs[8][128];
    __shared__ __align__(16) bf16 vbs[8][128];
    __shared__ __align__(16) bf16 ktf[32 * 132];
    __shared__ __align__(16) bf16 vtf[32 * 132];
    __shared__ float sc[NTASK][32];
    __shared__ float sh_m[NTASK], sh_l[NTASK];
    {
        int ln = lane;
        // q for this warp's tasks
        for (int i = 0; i < TPC; i++) {
            int t = warp + i * 8;
            int lr = t >> 2, hh = t & 3;
            int gr = r0 + lr, h = kvh * 4 + hh;
            const float* src = fqkv + (size_t)gr * 3072 + h * 128;
            float v0 = src[ln], v1 = src[ln + 32], v2 = src[ln + 64], v3 = src[ln + 96];
            float s0 = warp_sum(v0 * v0), s1 = warp_sum(v1 * v1), s2 = warp_sum(v2 * v2), s3 = warp_sum(v3 * v3);
            s0 = __shfl_sync(0xffffffffu, s0, 0); s1 = __shfl_sync(0xffffffffu, s1, 0);
            s2 = __shfl_sync(0xffffffffu, s2, 0); s3 = __shfl_sync(0xffffffffu, s3, 0);
            float rn = rsqrtf((s0 + s1 + s2 + s3) / 128.f + 1e-5f);
            float a0 = v0 * rn * b2f(qn[ln]), a1 = v2 * rn * b2f(qn[ln + 64]);
            float ang = (float)(a + gr) * invf[ln];
            float c = __cosf(ang), sn = __sinf(ang);
            float* qrow = qf[t];
            qrow[ln] = b2f(f2b(a0 * c - a1 * sn));
            qrow[ln + 64] = b2f(f2b(a1 * c + a0 * sn));
            float b0 = v1 * rn * b2f(qn[ln + 32]), b1 = v3 * rn * b2f(qn[ln + 96]);
            float ang2 = (float)(a + gr) * invf[ln + 32];
            float c2 = __cosf(ang2), s2n = __sinf(ang2);
            qrow[ln + 32] = b2f(f2b(b0 * c2 - b1 * s2n));
            qrow[ln + 96] = b2f(f2b(b1 * c2 + b0 * s2n));
        }
        // kv head block-row k/v: warp w owns block row w (all T=8 rows)
        {
            int gr = warp;
            const float* src = fqkv + (size_t)gr * 3072 + 2048 + kvh * 128;
            float v0 = src[ln], v1 = src[ln + 32], v2 = src[ln + 64], v3 = src[ln + 96];
            float s0 = warp_sum(v0 * v0), s1 = warp_sum(v1 * v1), s2 = warp_sum(v2 * v2), s3 = warp_sum(v3 * v3);
            s0 = __shfl_sync(0xffffffffu, s0, 0); s1 = __shfl_sync(0xffffffffu, s1, 0);
            s2 = __shfl_sync(0xffffffffu, s2, 0); s3 = __shfl_sync(0xffffffffu, s3, 0);
            float rn = rsqrtf((s0 + s1 + s2 + s3) / 128.f + 1e-5f);
            float a0 = v0 * rn * b2f(kn[ln]), a1 = v2 * rn * b2f(kn[ln + 64]);
            float ang = (float)(a + gr) * invf[ln];
            float c = __cosf(ang), sn = __sinf(ang);
            kbs[gr][ln] = f2b(a0 * c - a1 * sn);
            kbs[gr][ln + 64] = f2b(a1 * c + a0 * sn);
            float b0 = v1 * rn * b2f(kn[ln + 32]), b1 = v3 * rn * b2f(kn[ln + 96]);
            float ang2 = (float)(a + gr) * invf[ln + 32];
            float c2 = __cosf(ang2), s2n = __sinf(ang2);
            kbs[gr][ln + 32] = f2b(b0 * c2 - b1 * s2n);
            kbs[gr][ln + 96] = f2b(b1 * c2 + b0 * s2n);
        }
        {
            int gr = warp;
            const float* src = fqkv + (size_t)gr * 3072 + 2560 + kvh * 128;
            vbs[gr][ln] = f2b(src[ln]); vbs[gr][ln + 32] = f2b(src[ln + 32]);
            vbs[gr][ln + 64] = f2b(src[ln + 64]); vbs[gr][ln + 96] = f2b(src[ln + 96]);
        }
    }
    if (tid < NTASK) { sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; }
    __syncthreads();
    float acc[TPC][4];
#pragma unroll
    for (int tl = 0; tl < TPC; tl++)
#pragma unroll
        for (int k = 0; k < 4; k++) acc[tl][k] = 0.f;
    const int kg = lane >> 3, dc = lane & 7;
    const int swj = warp * 4 + kg;
    uint4 pk0, pk1, pv0, pv1;
    #define LD_STAGE(BASE) do { \
        int _b = (BASE); \
        int jj = swj; \
        if (jj < 32) { \
            int j = _b + jj; \
            const bf16* kp; const bf16* vp; \
            if (j < nctx) { \
                int slot = (wstart + j) & (LD_WIN - 1); \
                kp = kring_l + (size_t)slot * 512 + kvh * 128; \
                vp = vring_l + (size_t)slot * 512 + kvh * 128; \
            } else { \
                int r = j - nctx; \
                kp = kbs[r]; vp = vbs[r]; \
            } \
            pk0 = *reinterpret_cast<const uint4*>(kp + dc * 8); \
            pk1 = *reinterpret_cast<const uint4*>(kp + 64 + dc * 8); \
            pv0 = *reinterpret_cast<const uint4*>(vp + dc * 8); \
            pv1 = *reinterpret_cast<const uint4*>(vp + 64 + dc * 8); \
        } \
    } while (0)
    #define ST_STAGE(BASE, CNT) do { \
        int _b = (BASE), _cnt = (CNT); \
        int jj = swj; \
        if (jj < _cnt) { \
            uint2* kd0 = reinterpret_cast<uint2*>(ktf + jj * 132 + dc * 8); \
            kd0[0] = make_uint2(pk0.x, pk0.y); kd0[1] = make_uint2(pk0.z, pk0.w); \
            uint2* kd1 = reinterpret_cast<uint2*>(ktf + jj * 132 + 64 + dc * 8); \
            kd1[0] = make_uint2(pk1.x, pk1.y); kd1[1] = make_uint2(pk1.z, pk1.w); \
            uint2* vd0 = reinterpret_cast<uint2*>(vtf + jj * 132 + dc * 8); \
            vd0[0] = make_uint2(pv0.x, pv0.y); vd0[1] = make_uint2(pv0.z, pv0.w); \
            uint2* vd1 = reinterpret_cast<uint2*>(vtf + jj * 132 + 64 + dc * 8); \
            vd1[0] = make_uint2(pv1.x, pv1.y); vd1[1] = make_uint2(pv1.z, pv1.w); \
        } \
    } while (0)
    if (nkeys > 0) {
        int c0 = nkeys; if (c0 > 32) c0 = 32;
        LD_STAGE(0); ST_STAGE(0, c0);
        __syncthreads();
    }
    for (int base = 0; base < nkeys; base += 32) {
        int cnt = nkeys - base; if (cnt > 32) cnt = 32;
        int next = base + 32;
        if (next < nkeys) {
            int cn = nkeys - next; if (cn > 32) cn = 32;
            LD_STAGE(next);
        }
        for (int tl = 0; tl < TPC; tl++) {
            int task = warp + tl * 8;
            float score = -1e30f;
            if (lane < cnt) {
                const float* qp = qf[task];
                const bf16* kp = ktf + lane * 132;
                #define LD_B(l) ( (ld_qk_p4b(qp, kp, (l)) + ld_qk_p4b(qp, kp, (l) + 16)) + (ld_qk_p4b(qp, kp, (l) + 8) + ld_qk_p4b(qp, kp, (l) + 24)) )
                float c0 = LD_B(0) + LD_B(4), c1 = LD_B(1) + LD_B(5), c2 = LD_B(2) + LD_B(6), c3 = LD_B(3) + LD_B(7);
                #undef LD_B
                score = (((c0 + c2) + (c1 + c3))) * 0.08838834764831845f;
            }
            float tm = (lane < cnt) ? score : -1e30f;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) tm = fmaxf(tm, __shfl_down_sync(0xffffffffu, tm, o));
            tm = __shfl_sync(0xffffffffu, tm, 0);
            float m_old = sh_m[task];
            float nm = fmaxf(m_old, tm);
            float fac = (nm == m_old) ? 1.0f : expf(m_old - nm);
            float e = (lane < cnt) ? expf(score - nm) : 0.f;
            float ts = e;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ts += __shfl_down_sync(0xffffffffu, ts, o);
            ts = __shfl_sync(0xffffffffu, ts, 0);
            if (lane < cnt) sc[task][lane] = e;
            if (lane == 0) { sh_m[task] = nm; sh_l[task] = sh_l[task] * fac + ts; }
            __syncwarp();
            #pragma unroll
            for (int k = 0; k < 4; k++) acc[tl][k] *= fac;
            if (cnt == 32) {
                #pragma unroll
                for (int jj = 0; jj < 32; jj++) {
                    float w = sc[task][jj];
                    uint2 vw = *reinterpret_cast<const uint2*>(vtf + jj * 132 + 4 * lane);
                    float2 va = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw.x));
                    float2 vb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw.y));
                    acc[tl][0] = fmaf(w, va.x, acc[tl][0]); acc[tl][1] = fmaf(w, va.y, acc[tl][1]);
                    acc[tl][2] = fmaf(w, vb.x, acc[tl][2]); acc[tl][3] = fmaf(w, vb.y, acc[tl][3]);
                }
            } else {
                for (int jj = 0; jj < cnt; jj++) {
                    float w = sc[task][jj];
                    uint2 vw = *reinterpret_cast<const uint2*>(vtf + jj * 132 + 4 * lane);
                    float2 va = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw.x));
                    float2 vb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw.y));
                    acc[tl][0] = fmaf(w, va.x, acc[tl][0]); acc[tl][1] = fmaf(w, va.y, acc[tl][1]);
                    acc[tl][2] = fmaf(w, vb.x, acc[tl][2]); acc[tl][3] = fmaf(w, vb.y, acc[tl][3]);
                }
            }
        }
        __syncthreads();
        if (next < nkeys) {
            int cn = nkeys - next; if (cn > 32) cn = 32;
            ST_STAGE(next, cn);
            __syncthreads();
        }
    }
    #undef LD_STAGE
    #undef ST_STAGE
    __syncthreads();
    for (int tl = 0; tl < TPC; tl++) {
        int task = warp + tl * 8;
        int lr = task >> 2, hh = task & 3;
        int row = r0 + lr, h = kvh * 4 + hh;
        float inv = 1.0f / sh_l[task];
        bf16* op = out + (size_t)row * LD_D + h * 128;
        #pragma unroll
        for (int k = 0; k < 4; k++) op[4 * lane + k] = f2b(acc[tl][k] * inv);
    }
}

// ===== deterministic self-check: batched kernels vs per-slot originals (LD_DKCHECK=1) =====
__global__ void k_dk_fillb(bf16* p, size_t n, float sc, float seed) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        float v = sinf((float)(i % 4093) * 0.013f + seed) * sc;
        p[i] = f2b(v);
    }
}
__global__ void k_dk_fillf(float* p, size_t n, float sc, float seed) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        p[i] = sinf((float)(i % 4093) * 0.017f + seed) * sc;
    }
}
static int dk_cmp(const char* nm, const void* a, const void* b, size_t nbytes) {
    const unsigned char* x = (const unsigned char*)a;
    const unsigned char* y = (const unsigned char*)b;
    size_t bad = 0; size_t first = 0;
    for (size_t i = 0; i < nbytes; i++) if (x[i] != y[i]) { if (!bad) first = i; bad++; }
    printf("DKCHECK %-12s %s bytes=%zu bad=%zu first=%zu\n", nm, bad ? "FAIL" : "OK", nbytes, bad, first);
    return bad ? 1 : 0;
}
static int dk_selfcheck() {
    int fails = 0;
    const int D = LD_D, I = LD_I, VD = LD_VD, N = 16, DB = 8 * N;
    LdPN hp[16]; static LdPN dpn[16];
    int* d_anc = nullptr; int* d_ad = nullptr;
    CK(cudaMalloc(&d_anc, N * 4)); CK(cudaMalloc(&d_ad, N * 4));
    // ---- init ----
    {
        bf16 *embed, *gain, *mask, *ctx, *o_b, *o_s; float *h_b, *h_s;
        CK(cudaMalloc(&embed, (size_t)64 * D * 2)); CK(cudaMalloc(&gain, D * 2));
        CK(cudaMalloc(&mask, (size_t)8 * D * 2));
        CK(cudaMalloc(&ctx, (size_t)LD_WIN * D * 2));
        CK(cudaMalloc(&h_b, (size_t)DB * D * 4)); CK(cudaMalloc(&h_s, (size_t)DB * D * 4));
        CK(cudaMalloc(&o_b, (size_t)DB * D * 2)); CK(cudaMalloc(&o_s, (size_t)DB * D * 2));
        k_dk_fillb<<<256, 256>>>(embed, (size_t)64 * D, 0.05f, 1.f);
        k_dk_fillb<<<256, 256>>>(gain, D, 0.1f, 2.f);
        k_dk_fillb<<<256, 256>>>(mask, (size_t)8 * D, 0.05f, 3.f);
        k_dk_fillb<<<512, 256>>>(ctx, (size_t)LD_WIN * D, 0.1f, 4.f);
        int hanc[16], had[16];
        for (int s = 0; s < N; s++) {
            hanc[s] = (s * 5) % 64;
            had[s] = 1 + s * 17 + (s == 3 ? 100 : 0); if (had[s] >= LD_WIN) had[s] = LD_WIN - 1;
            hp[s].anc = d_anc + s; hp[s].ad = d_ad + s; hp[s].ctx = ctx;
        }
        CK(cudaMemcpy(d_anc, hanc, N * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ad, had, N * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dpn, hp, N * sizeof(LdPN), cudaMemcpyHostToDevice));
        k_ld_init_rmsw_b<<<DB, 256>>>(dpn, embed, gain, mask, mask, h_b, o_b);  // w=mask arbitrary
        for (int s = 0; s < N; s++)
            k_ld_init_rmsw<<<8, 256>>>(embed, hp[s].anc, gain, hp[s].ctx, hp[s].ad, mask, mask,
                                       h_s + (size_t)s * 8 * D, o_s + (size_t)s * 8 * D);
        CK(cudaDeviceSynchronize());
        size_t nb = (size_t)DB * D * 4;
        float *hb = (float*)malloc(nb), *hs = (float*)malloc(nb);
        CK(cudaMemcpy(hb, h_b, nb, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hs, h_s, nb, cudaMemcpyDeviceToHost));
        fails += dk_cmp("init_h", hb, hs, nb); free(hb); free(hs);
        bf16 *ob = (bf16*)malloc((size_t)DB * D * 2), *os = (bf16*)malloc((size_t)DB * D * 2);
        CK(cudaMemcpy(ob, o_b, (size_t)DB * D * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(os, o_s, (size_t)DB * D * 2, cudaMemcpyDeviceToHost));
        fails += dk_cmp("init_out", ob, os, (size_t)DB * D * 2); free(ob); free(os);
        cudaFree(embed); cudaFree(gain); cudaFree(mask); cudaFree(ctx); cudaFree(h_b); cudaFree(h_s); cudaFree(o_b); cudaFree(o_s);
    }
    // ---- addrmsw ----
    {
        float *h0, *adds, *hb1, *hs1; bf16 *w, *ob1, *os1;
        CK(cudaMalloc(&h0, (size_t)DB * D * 4)); CK(cudaMalloc(&adds, (size_t)DB * D * 4));
        CK(cudaMalloc(&hb1, (size_t)DB * D * 4)); CK(cudaMalloc(&hs1, (size_t)DB * D * 4));
        CK(cudaMalloc(&w, D * 2)); CK(cudaMalloc(&ob1, (size_t)DB * D * 2)); CK(cudaMalloc(&os1, (size_t)DB * D * 2));
        k_dk_fillf<<<512, 256>>>(h0, (size_t)DB * D, 0.5f, 5.f); k_dk_fillf<<<512, 256>>>(adds, (size_t)DB * D, 0.3f, 6.f);
        k_dk_fillb<<<64, 256>>>(w, D, 0.1f, 7.f);
        CK(cudaMemcpy(hb1, h0, (size_t)DB * D * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(hs1, h0, (size_t)DB * D * 4, cudaMemcpyDeviceToDevice));
        k_ld_addrmsw_b<<<DB, 256>>>(hb1, adds, w, ob1, DB);
        for (int s = 0; s < N; s++)
            k_ld_addrmsw<<<8, 256>>>(hs1 + (size_t)s * 8 * D, adds + (size_t)s * 8 * D, w, os1 + (size_t)s * 8 * D);
        CK(cudaDeviceSynchronize());
        size_t nf = (size_t)DB * D * 4, nb = (size_t)DB * D * 2;
        float *a = (float*)malloc(nf), *b = (float*)malloc(nf);
        CK(cudaMemcpy(a, hb1, nf, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b, hs1, nf, cudaMemcpyDeviceToHost));
        fails += dk_cmp("arms_h", a, b, nf); free(a); free(b);
        bf16 *oa = (bf16*)malloc(nb), *ob = (bf16*)malloc(nb);
        CK(cudaMemcpy(oa, ob1, nb, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(ob, os1, nb, cudaMemcpyDeviceToHost));
        fails += dk_cmp("arms_out", oa, ob, nb); free(oa); free(ob);
        cudaFree(h0); cudaFree(adds); cudaFree(hb1); cudaFree(hs1); cudaFree(w); cudaFree(ob1); cudaFree(os1);
    }
    // ---- argmax ----
    {
        float *logits; int *vocab, *tb, *ts; float *mb, *ms;
        CK(cudaMalloc(&logits, (size_t)DB * VD * 4));
        CK(cudaMalloc(&vocab, (size_t)VD * 4));
        CK(cudaMalloc(&tb, DB * 4)); CK(cudaMalloc(&ts, DB * 4));
        CK(cudaMalloc(&mb, DB * 4)); CK(cudaMalloc(&ms, DB * 4));
        k_dk_fillf<<<2048, 256>>>(logits, (size_t)DB * VD, 3.f, 8.f);
        int* hv = (int*)malloc((size_t)VD * 4);
        for (int i = 0; i < VD; i++) hv[i] = (i * 7919 + 13) % 124000;
        CK(cudaMemcpy(vocab, hv, (size_t)VD * 4, cudaMemcpyHostToDevice)); free(hv);
        for (int s = 0; s < N; s++) { hp[s].tok = tb + s * 8; hp[s].margin = mb + s * 8; }
        CK(cudaMemcpy(dpn, hp, N * sizeof(LdPN), cudaMemcpyHostToDevice));
        k_ld_argmax_b<<<DB, 1024>>>(logits, dpn, vocab);
        for (int s = 0; s < N; s++)
            k_ld_argmax<<<8, 1024>>>(logits + (size_t)s * 8 * VD, VD, ts + s * 8, vocab, ms + s * 8);
        CK(cudaDeviceSynchronize());
        int *a = (int*)malloc(DB * 4), *b = (int*)malloc(DB * 4);
        CK(cudaMemcpy(a, tb, DB * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b, ts, DB * 4, cudaMemcpyDeviceToHost));
        fails += dk_cmp("argmax_tok", a, b, DB * 4);
        CK(cudaMemcpy(a, (void*)mb, DB * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b, (void*)ms, DB * 4, cudaMemcpyDeviceToHost));
        fails += dk_cmp("argmax_mrg", a, b, DB * 4); free(a); free(b);
        cudaFree(logits); cudaFree(vocab); cudaFree(tb); cudaFree(ts); cudaFree(mb); cudaFree(ms);
    }
    // ---- attention (per-layer ring, T=8) ----
    {
        float *fqkv, *b_b, *b_s, *invf;
        bf16 *qn, *kn, *ring, *ob, *os;
        CK(cudaMalloc(&fqkv, (size_t)DB * 3072 * 4));
        CK(cudaMalloc(&qn, 128 * 2)); CK(cudaMalloc(&kn, 128 * 2)); CK(cudaMalloc(&invf, 64 * 4));
        CK(cudaMalloc(&ring, (size_t)2 * 3 * LD_WIN * 512 * 2));
        CK(cudaMalloc(&ob, (size_t)DB * D * 2)); CK(cudaMalloc(&os, (size_t)DB * D * 2));
        k_dk_fillf<<<2048, 256>>>(fqkv, (size_t)DB * 3072, 1.5f, 9.f);
        k_dk_fillb<<<16, 256>>>(qn, 128, 0.2f, 10.f); k_dk_fillb<<<16, 256>>>(kn, 128, 0.2f, 11.f);
        k_dk_fillf<<<8, 256>>>(invf, 64, 1.f, 12.f);
        float hif[64]; CK(cudaMemcpy(hif, invf, 64 * 4, cudaMemcpyDeviceToHost));
        for (int i = 0; i < 64; i++) hif[i] = 1.0f / powf(10000.0f, (2.0f * i) / 128.0f);
        CK(cudaMemcpy(invf, hif, 64 * 4, cudaMemcpyHostToDevice));
        k_dk_fillb<<<512, 256>>>(ring, (size_t)2 * 3 * LD_WIN * 512, 0.5f, 13.f);
        int had[16] = {1, 2, 7, 8, 31, 32, 33, 63, 64, 127, 128, 255, 511, 1023, 2047, 3000};
        CK(cudaMemcpy(d_ad, had, N * 4, cudaMemcpyHostToDevice));
        for (int s = 0; s < N; s++) {
            hp[s].ad = d_ad + s;
            hp[s].kring = ring; hp[s].vring = ring + (size_t)3 * LD_WIN * 512;
        }
        CK(cudaMemcpy(dpn, hp, N * sizeof(LdPN), cudaMemcpyHostToDevice));
        for (int l = 0; l < 3; l++) {
            k_ld_attn2sb_b<4, 8><<<dim3(32, N), 256>>>(fqkv, qn, kn, invf, dpn, l, 8, ob);
            for (int s = 0; s < N; s++)
                k_ld_attn2sb<4, 8><<<32, 256>>>(fqkv + (size_t)s * 8 * 3072, qn, kn, invf, d_ad + s,
                    ring + (size_t)l * LD_WIN * 512, ring + (size_t)3 * LD_WIN * 512 + (size_t)l * LD_WIN * 512,
                    8, os + (size_t)s * 8 * D);
            CK(cudaDeviceSynchronize());
            size_t nb = (size_t)DB * D * 2;
            bf16 *a = (bf16*)malloc(nb), *b = (bf16*)malloc(nb);
            CK(cudaMemcpy(a, ob, nb, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b, os, nb, cudaMemcpyDeviceToHost));
            char nm[32]; snprintf(nm, sizeof nm, "attn4_l%d", l); fails += dk_cmp(nm, a, b, nb);
            k_ld_attn2sb_b<8, 8><<<dim3(16, N), 256>>>(fqkv, qn, kn, invf, dpn, l, 8, ob);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(a, ob, nb, cudaMemcpyDeviceToHost));
            snprintf(nm, sizeof nm, "attn8_l%d", l); fails += dk_cmp(nm, a, b, nb);
            k_ld_attn2sb_b4<8><<<dim3(4, N, 1), 256>>>(fqkv, qn, kn, invf, dpn, l, 8, ob);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(a, ob, nb, cudaMemcpyDeviceToHost));
            snprintf(nm, sizeof nm, "attn4h_l%d", l); fails += dk_cmp(nm, a, b, nb);
            free(a); free(b);
        }
        cudaFree(fqkv); cudaFree(qn); cudaFree(kn); cudaFree(invf); cudaFree(ring); cudaFree(ob); cudaFree(os);
    }
    // ---- r3/draft: compact head-row sel kernels vs the full per-slot originals (rows t=1..2) ----
    {
        const int KN = 2, HD = N * KN;
        float *h0, *adds, *hb, *hs; bf16 *w, *ob, *os;
        CK(cudaMalloc(&h0, (size_t)DB * D * 4)); CK(cudaMalloc(&adds, (size_t)DB * D * 4));
        CK(cudaMalloc(&hb, (size_t)DB * D * 4)); CK(cudaMalloc(&hs, (size_t)DB * D * 4));
        CK(cudaMalloc(&w, D * 2)); CK(cudaMalloc(&ob, (size_t)HD * D * 2)); CK(cudaMalloc(&os, (size_t)DB * D * 2));
        k_dk_fillf<<<512, 256>>>(h0, (size_t)DB * D, 0.5f, 5.f); k_dk_fillf<<<512, 256>>>(adds, (size_t)DB * D, 0.3f, 6.f);
        k_dk_fillb<<<64, 256>>>(w, D, 0.1f, 7.f);
        CK(cudaMemcpy(hb, h0, (size_t)DB * D * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(hs, h0, (size_t)DB * D * 4, cudaMemcpyDeviceToDevice));
        k_ld_addrmsw_b_sel<<<HD, 256>>>(hb, adds, w, ob, KN);
        for (int s = 0; s < N; s++)
            k_ld_addrmsw<<<8, 256>>>(hs + (size_t)s * 8 * D, adds + (size_t)s * 8 * D, w, os + (size_t)s * 8 * D);
        CK(cudaDeviceSynchronize());
        // compact h rows vs original selected rows
        float *a = (float*)malloc((size_t)HD * D * 4), *b = (float*)malloc((size_t)HD * D * 4);
        for (int s = 0; s < N; s++)
            for (int t = 1; t <= KN; t++) {
                CK(cudaMemcpy(a + ((size_t)s * KN + t - 1) * D, hb + (size_t)(s * 8 + t) * D, (size_t)D * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(b + ((size_t)s * KN + t - 1) * D, hs + (size_t)(s * 8 + t) * D, (size_t)D * 4, cudaMemcpyDeviceToHost));
            }
        fails += dk_cmp("sel_arms_h", a, b, (size_t)HD * D * 4); free(a); free(b);
        bf16 *oa = (bf16*)malloc((size_t)HD * D * 2), *obb = (bf16*)malloc((size_t)HD * D * 2);
        CK(cudaMemcpy(oa, ob, (size_t)HD * D * 2, cudaMemcpyDeviceToHost));
        for (int s = 0; s < N; s++)
            for (int t = 1; t <= KN; t++)
                CK(cudaMemcpy(obb + ((size_t)s * KN + t - 1) * D, os + (size_t)(s * 8 + t) * D, (size_t)D * 2, cudaMemcpyDeviceToHost));
        fails += dk_cmp("sel_arms_out", oa, obb, (size_t)HD * D * 2); free(oa); free(obb);
        cudaFree(h0); cudaFree(adds); cudaFree(hb); cudaFree(hs); cudaFree(w); cudaFree(ob); cudaFree(os);
    }
    {
        const int KN = 2, HD = N * KN;
        float *logits, *mb, *ms; int *vocab, *tb, *ts;
        CK(cudaMalloc(&logits, (size_t)DB * VD * 4));
        CK(cudaMalloc(&vocab, (size_t)VD * 4));
        CK(cudaMalloc(&tb, DB * 4)); CK(cudaMalloc(&ts, DB * 4));
        CK(cudaMalloc(&mb, DB * 4)); CK(cudaMalloc(&ms, DB * 4));
        k_dk_fillf<<<2048, 256>>>(logits, (size_t)DB * VD, 3.f, 8.f);
        int* hv = (int*)malloc((size_t)VD * 4);
        for (int i = 0; i < VD; i++) hv[i] = (i * 7919 + 13) % 124000;
        CK(cudaMemcpy(vocab, hv, (size_t)VD * 4, cudaMemcpyHostToDevice)); free(hv);
        // build compact logits rows i = s*KN + (t-1) from full row s*8+t
        float* clog = nullptr; CK(cudaMalloc(&clog, (size_t)HD * VD * 4));
        for (int s = 0; s < N; s++)
            for (int t = 1; t <= KN; t++)
                CK(cudaMemcpy(clog + ((size_t)s * KN + t - 1) * VD, logits + (size_t)(s * 8 + t) * VD,
                              (size_t)VD * 4, cudaMemcpyDeviceToDevice));
        for (int s = 0; s < N; s++) { hp[s].tok = tb + s * 8; hp[s].margin = mb + s * 8; }
        CK(cudaMemcpy(dpn, hp, N * sizeof(LdPN), cudaMemcpyHostToDevice));
        k_ld_argmax_b_sel<<<HD, 1024>>>(clog, dpn, vocab, KN);
        for (int s = 0; s < N; s++)
            k_ld_argmax<<<8, 1024>>>(logits + (size_t)s * 8 * VD, VD, ts + s * 8, vocab, ms + s * 8);
        CK(cudaDeviceSynchronize());
        int *ta = (int*)malloc(DB * 4), *tb2 = (int*)malloc(DB * 4);
        CK(cudaMemcpy(ta, tb, DB * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(tb2, ts, DB * 4, cudaMemcpyDeviceToHost));
        float *ma = (float*)malloc(DB * 4), *mb2 = (float*)malloc(DB * 4);
        CK(cudaMemcpy(ma, (void*)mb, DB * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(mb2, (void*)ms, DB * 4, cudaMemcpyDeviceToHost));
        int bad = 0;
        for (int s = 0; s < N; s++)
            for (int t = 1; t <= KN; t++)
                if (ta[s * 8 + t] != tb2[s * 8 + t] || memcmp(&ma[s * 8 + t], &mb2[s * 8 + t], 4)) bad++;
        printf("DKCHECK %-12s %s rows=%d bad=%d\n", "sel_argmax", bad ? "FAIL" : "OK", HD, bad);
        fails += bad ? 1 : 0;
        free(ta); free(tb2); free(ma); free(mb2); cudaFree(clog);
        cudaFree(logits); cudaFree(vocab); cudaFree(tb); cudaFree(ts); cudaFree(mb); cudaFree(ms);
    }
    cudaFree(d_anc); cudaFree(d_ad);
    printf("DKCHECK %s fails=%d\n", fails ? "FAILED" : "ALL_OK", fails);
    return fails ? 1 : 0;
}


// ===== m=128 row-batched W4 kernel microbenchmark vs lib W4A8 (LD_DKMICRO=1) =====
template <class F>
static float dk_tm_us(F fn, int it) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int i = 0; i < 3; i++) fn();
    cudaDeviceSynchronize();
    cudaEventRecord(a);
    for (int i = 0; i < it; i++) fn();
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms = 0; cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a); cudaEventDestroy(b);
    return ms * 1000.0f / it;
}
static void dk_micro_run(const W4& wqkv, const W4& wo, const W4& w13, const W4& wdown, const W4& head,
                         const bf16* x2048, const bf16* x6144, bf16* act, float* ybig, float* logits) {
    const int M = 128;
    __half* xpk = nullptr;
    CK(cudaMalloc(&xpk, (size_t)16 * 16 * 6144));  // NT*16*K bytes, NT=16, K=6144
    float* y = ybig;
    auto pack = [&](const bf16* x, int K) { k_pack_xpk4_br<<<256, 256>>>(x, K, M, K, xpk); };
    // wqkv 3072x2048
    float t_pack, t_c, t_l;
    pack(x2048, 2048);
    t_pack = dk_tm_us([&]{ k_pack_xpk4_br<<<256, 256>>>(x2048, 2048, M, 2048, xpk); }, 100);
    t_c = dk_tm_us([&]{ k_w4v_p4<4, 4, 2, false, 16, 1, 1, 0><<<3072 / 16, 128>>>((const uint4*)wqkv.dq, (const bf16*)wqkv.ds, (const uint4*)xpk, y, 3072, M, 3072 / 16, nullptr); }, 100);
    t_l = dk_tm_us([&]{ g_gemm_w4_i8(wqkv.dq, wqkv.ds, 3072, 2048, x2048, y, M, 128, 2, 100); }, 100);
    printf("DK_MICRO wqkv 3072x2048  m=%d pack=%.1f custom=%.1f lib=%.1f us\n", M, t_pack, t_c, t_l);
    pack(x2048, 2048);
    t_pack = t_pack;
    t_c = dk_tm_us([&]{ k_w4v_p4<4, 4, 2, false, 16, 1, 1, 0><<<2048 / 16, 128>>>((const uint4*)wo.dq, (const bf16*)wo.ds, (const uint4*)xpk, y, 2048, M, 2048 / 16, nullptr); }, 100);
    t_l = dk_tm_us([&]{ g_gemm_w4_i8(wo.dq, wo.ds, 2048, 2048, x2048, y, M, 128, 2, 100); }, 100);
    printf("DK_MICRO wo   2048x2048  m=%d pack=%.1f custom=%.1f lib=%.1f us\n", M, t_pack, t_c, t_l);
    pack(x2048, 2048);
    t_c = dk_tm_us([&]{ k_w4v_p4<4, 4, 2, true, 16, 1, 1, 0><<<12288 / 16, 128>>>((const uint4*)w13.dq, (const bf16*)w13.ds, (const uint4*)xpk, (float*)act, 6144, M, 12288 / 16, nullptr); }, 100);
    t_l = dk_tm_us([&]{ g_gemm_w4_i8_glu(w13.dq, w13.ds, 12288, 2048, x2048, (void*)act, M, 128, 2, 100); }, 100);
    printf("DK_MICRO w13g 12288x2048 m=%d pack=%.1f custom=%.1f lib=%.1f us\n", M, t_pack, t_c, t_l);
    pack(x6144, 6144);
    t_pack = dk_tm_us([&]{ k_pack_xpk4_br<<<256, 256>>>(x6144, 6144, M, 6144, xpk); }, 100);
    t_c = dk_tm_us([&]{ k_w4v_p4<4, 12, 2, false, 16, 1, 1, 0><<<2048 / 16, 128>>>((const uint4*)wdown.dq, (const bf16*)wdown.ds, (const uint4*)xpk, y, 2048, M, 2048 / 16, nullptr); }, 100);
    t_l = dk_tm_us([&]{ g_gemm_w4_i8(wdown.dq, wdown.ds, 2048, 6144, x6144, y, M, 128, 2, 100); }, 100);
    printf("DK_MICRO wdown 2048x6144 m=%d pack=%.1f custom=%.1f lib=%.1f us\n", M, t_pack, t_c, t_l);
    pack(x2048, 2048);
    t_pack = dk_tm_us([&]{ k_pack_xpk4_br<<<256, 256>>>(x2048, 2048, M, 2048, xpk); }, 100);
    t_c = dk_tm_us([&]{ k_w4v_p4<4, 4, 2, false, 16, 1, 1, 0><<<65536 / 16, 128>>>((const uint4*)head.dq, (const bf16*)head.ds, (const uint4*)xpk, logits, 65536, M, 65536 / 16, nullptr); }, 30);
    t_l = dk_tm_us([&]{ g_gemm_w4_i8(head.dq, head.ds, 65536, 2048, x2048, logits, M, 64, 1, 100); }, 30);
    printf("DK_MICRO head 65536x2048 m=%d pack=%.1f custom=%.1f lib=%.1f us\n", M, t_pack, t_c, t_l);
    cudaFree(xpk);
}
