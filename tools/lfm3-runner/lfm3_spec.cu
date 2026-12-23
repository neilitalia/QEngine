// lfm3_runner2.cu — fused LFM3-1.7B runner over the qengine int4 checkpoint (graph + fused kernels).
// Optimizations over v1:
//  - q/k/v/gate projections merged into ONE W4 matrix [3088,2048] (one gemv)
//  - w1/w3 merged into ONE W4 matrix [15360,2048] (one gemv)
//  - k_attn_prep: cast+head-norm+rope+kv-store fused (8 kernels -> 1 per attn layer)
//  - k_conv_step: gate+k7 conv+gating fused (3 -> 1 per conv layer)
//  - k_post: postnorm(fc)+residual add+next rmsnorm fused (3 -> 1, x2 per layer)
// Numerics match v1 exactly (same rounding points); verified by decode comparison.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include "common/load_safetensors.h"

typedef __nv_bfloat16 bf16;
#define CK(x) do { cudaError_t _e=(x); if (_e != cudaSuccess) { fprintf(stderr, "CUDA error %s @ %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); exit(1);} } while(0)
__host__ __device__ static inline float b2f(bf16 v) { return __bfloat162float(v); }
__host__ __device__ static inline bf16 f2b(float v) { return __float2bfloat16(v); }

static const int HID = 2048, INTER = 7680, NLAYERS = 24, NHEADS = 16, NKV = 4, HD = 128, VOCAB = 128000;
static const float EPS = 1e-5f;
static const int SWA = 256;
static const int QKVG_N = 2048 + 512 + 512 + 16;   // merged q,k,v,gate rows
static const int W13_N = 2 * INTER;                  // merged w1,w3 rows
static const int LT[NLAYERS] = {0,0,1,0,2,0,1,0,2,0,1,0,2,0,1,0,2,0,1,0,2,0,1,0};

static void (*g_repack)(const int32_t*, const void*, int, int, void*, void*);
static void (*g_gemv_s)(const void*, const void*, int, int, const void*, float*, int, void*);
static void (*g_glu)(const void*, const void*, int, int, const void*, float*, int, int);
static int (*g_skinny)(const void*, const void*, int, int, const void*, float*, int, int);
static void (*g_glu_s)(const void*, const void*, int, int, const void*, float*, int, int, void*);
static void (*g_gemm_s)(const void*, const void*, int, int, const void*, float*, int, void*);
static void load_lib(const char* p) {
    void* h = dlopen(p, RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen %s: %s\n", p, dlerror()); exit(1); }
    g_repack = (decltype(g_repack))dlsym(h, "qe_repack_w4");
    g_gemv_s = (decltype(g_gemv_s))dlsym(h, "qe_gemv_w4_s");
    g_glu = (decltype(g_glu))dlsym(h, "qe_gemv_w4g");
    g_skinny = (decltype(g_skinny))dlsym(h, "qe_skinny_w4");
    g_glu_s = (decltype(g_glu_s))dlsym(h, "qe_gemv_w4g_s");
    g_gemm_s = (decltype(g_gemm_s))dlsym(h, "qe_gemm_w4_s");
    if (!g_repack || !g_gemv_s) { fprintf(stderr, "symbols missing in %s\n", p); exit(1); }
}

// ---------------- kernels
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_maxf(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    return v;
}

// [gemv2] packed fp16 activation fragments for the verify Q8 GEMV: xpk[ks][lane] uint2,
// lane = token * 4 + t (token 0..7, t 0..3); word0 = half2(x[token][ks*16 + 2t], .. +1),
// word1 = half2(x[token][ks*16 + 8 + 2t], .. +1). Exactly the mma_f16 B fragment (same
// bf16 -> float -> fp16 rounding as load_x2_f16), so one 8B load replaces two 4B loads and
// two conversions per k-step; written by the producer kernels at no extra launch.
__device__ __forceinline__ uint32_t h2_from_bf16_pair_v2(bf16 a, bf16 b) {
    __half2 h = __floats2half2_rn(b2f(a), b2f(b));
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void xpk_put_scalar(__half* xpk, int tok, int k, bf16 v) {
    const int ks = k >> 4, tt = (k & 7) >> 1, half = (k >> 3) & 1;
    xpk[(((size_t)ks * 32 + tok * 4 + tt) * 2 + half) * 2 + (k & 1)] = __float2half_rn(b2f(v));
}

__global__ void k_rmsnorm_b2b(const bf16* x, const bf16* w, int dim, float eps, bf16* out) {
    __shared__ float ws[8];
    int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    float s = 0;
    for (int i = t; i < dim; i += 256) { float v = b2f(x[i]); s += v * v; }
    s = warp_sum(s);
    if (lane == 0) ws[warp] = s;
    __syncthreads();
    float tot = 0; for (int q = 0; q < 8; q++) tot += ws[q];
    float r = rsqrtf(tot / (float)dim + eps);
    for (int i = t; i < dim; i += 256) out[i] = f2b(b2f(x[i]) * r * b2f(w[i]));
}

// fused: t = rmsnorm_f2b(fc, post_w); h += t (bf16 round); x = rmsnorm_b2b(h, next_w)   (same rounding as v1)
__global__ void k_post(bf16* h, const float* fc, const bf16* post_w, const bf16* next_w, float eps, bf16* x) {
    __shared__ float ws[16];
    int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    int i0 = t * 4;
    float4 a = *(const float4*)(fc + i0);
    float fv[4] = {a.x, a.y, a.z, a.w};
    float s = 0;
    #pragma unroll
    for (int j = 0; j < 4; j++) s += fv[j] * fv[j];
    s = warp_sum(s);
    if (lane == 0) ws[warp] = s;
    __syncthreads();
    float tot = 0;
    #pragma unroll
    for (int q = 0; q < 16; q++) tot += ws[q];
    float r1 = rsqrtf(tot / (float)HID + eps);
    const bf16* pw = post_w + i0;
    bf16* hh = h + i0;
    float hn[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        bf16 ti = f2b(fv[j] * r1 * b2f(pw[j]));
        bf16 hv = f2b(b2f(hh[j]) + b2f(ti));
        hh[j] = hv;
        hn[j] = b2f(hv);
    }
    __syncthreads();
    s = 0;
    #pragma unroll
    for (int j = 0; j < 4; j++) s += hn[j] * hn[j];
    s = warp_sum(s);
    if (lane == 0) ws[warp] = s;
    __syncthreads();
    tot = 0;
    #pragma unroll
    for (int q = 0; q < 16; q++) tot += ws[q];
    float r2 = rsqrtf(tot / (float)HID + eps);
    const bf16* nw = next_w + i0;
    bf16* xo = x + i0;
    #pragma unroll
    for (int j = 0; j < 4; j++) xo[j] = f2b(hn[j] * r2 * b2f(nw[j]));
}

// fused conv layer step: in_proj float pf[6144] -> g = C * conv7(B * x) in bf16 out[2048]; updates state
__global__ void k_conv_step(const float* pf, bf16* state, const bf16* w, int C, bf16* y) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= C) return;
    bf16* st = state + d * 6;
    const bf16* wd = w + d * 7;
    bf16 gf = f2b(pf[d] * pf[2 * C + d]);          // B * x (bf16 rounds)
    float acc = 0;
    for (int k = 0; k < 6; k++) acc += b2f(st[k]) * b2f(wd[k]);
    acc += b2f(gf) * b2f(wd[6]);
    bf16 conv = f2b(acc);
    y[d] = f2b(pf[C + d] * b2f(conv));             // C * conv
    for (int j = 0; j < 5; j++) st[j] = st[j + 1];
    st[5] = gf;
}

// fused attention prep: f = merged gemv output (q[0..2048), k[2048..2560), v[2560..3072), gate[3072..3088))
// grid 20 blocks x 128 threads: block b<16 = q head b; b>=16 = kv head b-16 (k norm+rope + kv store + v cast)
__global__ void k_attn_fused(const float* fq0, const float* fk0, const float* fv0,
                             const bf16* qw, const bf16* kw, const float* invf, int kind,
                             const int* posd, const float* gatef, bf16* out,
                             bf16* kcT, bf16* vc, int S) {
    extern __shared__ float dyn[];   // [0,n) scores, [n,5n) split dot partials (4 per score)
    __shared__ float qs[128];
    __shared__ float ksh[128];
    __shared__ float vsh[128];
    __shared__ float red[8];
    __shared__ float ws[32];
    __shared__ float part[7 * 128];
    int h = blockIdx.x, tid = threadIdx.x, kvh = h / 4;
    int warp = tid >> 5, lane = tid & 31;
    int pos = *posd;
    int first = 0, n = pos + 1;
    if (kind == 2) { first = pos - (SWA - 1); if (first < 0) first = 0; n = pos - first + 1; }
    int slot = (kind == 2) ? (pos & (S - 1)) : pos;
    float* sc = dyn;
    float* pd = dyn + n;
    // ---- prep: q (head h), k/v (kvh) ----
    float qt = 0, kt = 0, qsq = 0, ksq = 0;
    if (tid < 128) {
        qt = b2f(f2b(fq0[h * HD + tid]));
        qsq = qt * qt;
        kt = b2f(f2b(fk0[kvh * HD + tid]));
        ksq = kt * kt;
        qsq = warp_sum(qsq);
        ksq = warp_sum(ksq);
        if (lane == 0) { red[warp] = qsq; red[4 + warp] = ksq; }
    }
    __syncthreads();
    if (tid < 128) {
        float rq = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float)HD + EPS);
        float rk = rsqrtf((red[4] + red[5] + red[6] + red[7]) / (float)HD + EPS);
        float qn = b2f(f2b(qt * rq * b2f(qw[tid])));
        float kn = b2f(f2b(kt * rk * b2f(kw[tid])));
        vsh[tid] = b2f(f2b(fv0[kvh * HD + tid]));
        if ((h & 3) == 0) vc[slot * (NKV * HD) + kvh * HD + tid] = f2b(vsh[tid]);
        // hold normalized values; rope pairs need tid and tid+64 -> exchange via qs/ksh staging
        qs[tid] = qn;
        ksh[tid] = kn;
    }
    __syncthreads();
    if (tid < 64) {
        float c = cosf((float)pos * invf[tid]), s2 = sinf((float)pos * invf[tid]);
        float x0 = qs[tid], x1 = qs[tid + 64];
        float y0 = qs[tid], y1 = qs[tid + 64];
        (void)y0; (void)y1;
        float a0 = b2f(f2b(x0 * c - x1 * s2)), a1 = b2f(f2b(x1 * c + x0 * s2));
        float k0 = ksh[tid], k1 = ksh[tid + 64];
        float b0 = b2f(f2b(k0 * c - k1 * s2)), b1 = b2f(f2b(k1 * c + k0 * s2));
        qs[tid] = a0; qs[tid + 64] = a1;
        ksh[tid] = b0; ksh[tid + 64] = b1;
        if ((h & 3) == 0) {
            kcT[(kvh * HD + tid) * S + slot] = f2b(b0);
            kcT[(kvh * HD + tid + 64) * S + slot] = f2b(b1);
        }
    }
    __syncthreads();
    int nh = n - 1;
    const bf16* kb = kcT + (size_t)kvh * HD * S;
    {
        int idx0 = tid >> 2, qd = tid & 3;
        for (int idx = idx0; idx < nh; idx += 256) {
            int j = first + idx;
            int sl = (kind == 2) ? (j & (S - 1)) : j;
            float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            const bf16* dp = kb + (size_t)(qd * 32) * S + sl;
            const float* qp = qs + qd * 32;
            #pragma unroll
            for (int d = 0; d < 32; d += 4) {
                d0 += qp[d] * b2f(dp[(size_t)d * S]);
                d1 += qp[d + 1] * b2f(dp[(size_t)(d + 1) * S]);
                d2 += qp[d + 2] * b2f(dp[(size_t)(d + 2) * S]);
                d3 += qp[d + 3] * b2f(dp[(size_t)(d + 3) * S]);
            }
            pd[idx * 4 + qd] = (d0 + d1) + (d2 + d3);
        }
    }
    if (tid < 128) {
        float p = qs[tid] * ksh[tid];
        p = warp_sum(p);
        if (lane == 0) pd[nh * 4 + warp] = p;
    }
    __syncthreads();
    for (int i = tid; i < n; i += 1024) sc[i] = ((pd[4 * i] + pd[4 * i + 1]) + (pd[4 * i + 2] + pd[4 * i + 3])) * 0.08838834764831845f;
    __syncthreads();
    float mx = -1e30f;
    for (int i = tid; i < n; i += 1024) mx = fmaxf(mx, sc[i]);
    mx = warp_maxf(mx);
    if (lane == 0) ws[warp] = mx;
    __syncthreads();
    float gm = ws[0];
    for (int q2 = 1; q2 < 32; q2++) gm = fmaxf(gm, ws[q2]);
    __syncthreads();  // all reads of ws done before the sum reduction reuses it (race at long ctx)
    float ssum = 0;
    for (int i = tid; i < n; i += 1024) { float e = expf(sc[i] - gm); sc[i] = e; ssum += e; }
    ssum = warp_sum(ssum);
    if (lane == 0) ws[warp] = ssum;
    __syncthreads();
    float tot = 0; for (int q2 = 0; q2 < 32; q2++) tot += ws[q2];
    float inv = 1.0f / tot;
    int dsel = tid & 127, oct = tid >> 7;
    float a0 = 0, a1 = 0;
    int idx = oct;
    for (; idx + 8 < nh; idx += 16) {
        int s0 = (kind == 2) ? ((first + idx) & (S - 1)) : (first + idx);
        int s1 = (kind == 2) ? ((first + idx + 8) & (S - 1)) : (first + idx + 8);
        a0 += (sc[idx] * inv) * b2f(vc[s0 * (NKV * HD) + kvh * HD + dsel]);
        a1 += (sc[idx + 8] * inv) * b2f(vc[s1 * (NKV * HD) + kvh * HD + dsel]);
    }
    for (; idx < nh; idx += 8) {
        int sl = (kind == 2) ? ((first + idx) & (S - 1)) : (first + idx);
        a0 += (sc[idx] * inv) * b2f(vc[sl * (NKV * HD) + kvh * HD + dsel]);
    }
    float acc = a0 + a1;
    if (oct == 0) acc += (sc[nh] * inv) * vsh[dsel];
    if (oct) part[(oct - 1) * 128 + dsel] = acc;
    __syncthreads();
    if (!oct) {
        float v = acc + part[dsel] + part[128 + dsel] + part[256 + dsel]
                + part[384 + dsel] + part[512 + dsel] + part[640 + dsel] + part[768 + dsel];
        float gt = 1.0f / (1.0f + expf(-gatef[h]));
        out[h * HD + dsel] = f2b(v * gt);
    }
}

__global__ void k_silu_mul(const float* g, const float* u, int n, bf16* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = g[i]; out[i] = f2b((v / (1.0f + expf(-v))) * u[i]); }
}

// fused: h = embed[seq[pos]] ; x = rmsnorm(h, w). Single block 256 threads.
__global__ void k_bf16gemv(const bf16* W, const bf16* x, float* y, int n, int k) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= n) return;
    const bf16* wr = W + (size_t)row * k;
    float acc = 0;
    for (int i = lane * 2; i < k; i += 64)
        acc += b2f(wr[i]) * b2f(x[i]) + b2f(wr[i + 1]) * b2f(x[i + 1]);
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}
__global__ void k_embed_norm(const bf16* table, const int* seq, const int* posd, const bf16* w, float eps,
                             bf16* hout, bf16* xout) {
    __shared__ float ws[8];
    int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    int i0 = t * 8;
    int tok = seq[*posd];
    const bf16* row = table + (size_t)tok * HID + i0;
    bf16* h = hout + i0;
    float hv[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) { bf16 v = row[j]; h[j] = v; hv[j] = b2f(v); }
    float s = 0;
    #pragma unroll
    for (int j = 0; j < 8; j++) s += hv[j] * hv[j];
    s = warp_sum(s);
    if (lane == 0) ws[warp] = s;
    __syncthreads();
    float tot = 0; for (int q = 0; q < 8; q++) tot += ws[q];
    float r = rsqrtf(tot / (float)HID + eps);
    const bf16* ww = w + i0;
    bf16* x = xout + i0;
    #pragma unroll
    for (int j = 0; j < 8; j++) x[j] = f2b(hv[j] * r * b2f(ww[j]));
}

__global__ void k_embed_gather_g(const bf16* table, const int* seq, const int* posd, bf16* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < HID) out[i] = table[seq[*posd] * HID + i];
}

__global__ void k_argmax_seq(const float* x, int n, int* seq, int* posd) {
    __shared__ float sv[32]; __shared__ int si[32];
    int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    float best = -1e30f; int bi = 0x7fffffff;
    int n4 = n >> 2;
    const float4* x4 = (const float4*)x;
    for (int i = t; i < n4; i += 1024) {
        float4 v = x4[i];
        int base = i << 2;
        if (v.x > best || (v.x == best && base < bi)) { best = v.x; bi = base; }
        if (v.y > best || (v.y == best && base + 1 < bi)) { best = v.y; bi = base + 1; }
        if (v.z > best || (v.z == best && base + 2 < bi)) { best = v.z; bi = base + 2; }
        if (v.w > best || (v.w == best && base + 3 < bi)) { best = v.w; bi = base + 3; }
    }
    for (int i = (n4 << 2) + t; i < n; i += 1024) {
        float v = x[i];
        if (v > best || (v == best && i < bi)) { best = v; bi = i; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best, o);
        int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
    }
    if (lane == 0) { sv[warp] = best; si[warp] = bi; }
    __syncthreads();
    if (t == 0) {
        float bv = sv[0]; int bx = si[0];
        for (int q = 1; q < 32; q++)
            if (sv[q] > bv || (sv[q] == bv && si[q] < bx)) { bv = sv[q]; bx = si[q]; }
        int p = *posd;
        seq[p + 1] = bx;
        *posd = p + 1;
    }
}
__global__ void k_inc(int* posd) { (*posd)++; }

// ---------------- DFlash2 drafter shared bits ----------------
static int g_dfl_taps[5] = {3, 7, 11, 19, 23};
static int h_dfl_causal = 0, h_dfl_rope32 = 0, h_dfl_baseswap = 0;
__device__ int d_dfl_causal = 0, d_dfl_rope32 = 0, d_dfl_baseswap = 0;
static bf16* g_feat = nullptr;   // [pos][5][HID] target layer-input features
static bf16* g_gflog = nullptr;  // [layer][16][HID] conv gf log for verify rollback
static int g_tap_on = 0;
static int* g_p0d = nullptr;
__global__ void k_feat_cap1(const bf16* h, bf16* feat, const int* posd, int k) {
    int p = *posd;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < HID; j += gridDim.x * blockDim.x)
        feat[((size_t)p * 5 + k) * HID + j] = h[j];
}
__global__ void k_feat_capb(const bf16* ph, int T, const int* p0d, int k, bf16* feat) {
    int t = blockIdx.x;
    int p0 = *p0d;
    for (int j = threadIdx.x; j < HID; j += blockDim.x)
        feat[((size_t)(p0 + t) * 5 + k) * HID + j] = ph[(size_t)t * HID + j];
}

// ---------------- batched prefill path (chunked: embed -> per-layer batched ops -> caches/state)
__device__ __forceinline__ float silu_ex(float x) { return x / (1.f + __expf(-x)); }

__global__ void k_embed_norm_batch(const bf16* __restrict__ table, const int* __restrict__ seqd,
                                   const int* __restrict__ p0d, const bf16* __restrict__ w, float eps,
                                   bf16* __restrict__ hout, bf16* __restrict__ xout,
                                   __half* __restrict__ xpk = nullptr) {
    __shared__ float ws[8];
    int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, i0 = tid * 8;
    int tok = seqd[*p0d + t];
    const bf16* row = table + (size_t)tok * HID + i0;
    uint4 v0 = *(const uint4*)row;                 // 8 bf16 = 16B vectorized row/weight loads
    uint4 w0 = *(const uint4*)(w + i0);
    const bf16* vb = (const bf16*)&v0;
    const bf16* wb = (const bf16*)&w0;
    float hv[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) hv[j] = b2f(vb[j]);
    *(uint4*)(hout + (size_t)t * HID + i0) = v0;
    float s = 0;
    #pragma unroll
    for (int j = 0; j < 8; j++) s += hv[j] * hv[j];
    s = warp_sum(s);
    if (lane == 0) ws[warp] = s;
    __syncthreads();
    float tot = 0;
    #pragma unroll
    for (int q = 0; q < 8; q++) tot += ws[q];
    float r = rsqrtf(tot / (float)HID + eps);
    bf16 xo[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) xo[j] = f2b(hv[j] * r * b2f(wb[j]));
    *(uint4*)(xout + (size_t)t * HID + i0) = *(const uint4*)xo;
    if (xpk) {  // [gemv2] pack the fp16 mma B fragments of this token's 8 k values
        const int ks = i0 >> 4, half = (i0 >> 3) & 1;
        uint32_t* xw = reinterpret_cast<uint32_t*>(xpk);
        #pragma unroll
        for (int p = 0; p < 4; p++)
            xw[((size_t)ks * 32 + t * 4 + p) * 2 + half] = h2_from_bf16_pair_v2(xo[2 * p], xo[2 * p + 1]);
    }
}

__global__ void k_conv_prefill(const float* pf, bf16* state, const bf16* w, int T, bf16* y,
                               bf16* gflog = nullptr, __half* xpk = nullptr) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= HID) return;
    bf16* st = state + d * 6;
    float hist[6];
    #pragma unroll
    for (int k = 0; k < 6; k++) hist[k] = b2f(st[k]);
    const bf16* wd = w + d * 7;
    float wf[7];
    #pragma unroll
    for (int k = 0; k < 7; k++) wf[k] = b2f(wd[k]);
    for (int t = 0; t < T; t++) {
        const float* p = pf + (size_t)t * (3 * HID);
        bf16 gf = f2b(p[d] * p[2 * HID + d]);
        float gfv = b2f(gf);
        float acc = 0;
        #pragma unroll
        for (int k = 0; k < 6; k++) acc += hist[k] * wf[k];
        acc += gfv * wf[6];
        bf16 conv = f2b(acc);
        bf16 outv = f2b(p[HID + d] * b2f(conv));
        y[(size_t)t * HID + d] = outv;
        if (gflog) gflog[(size_t)t * HID + d] = gf;
        if (xpk) xpk_put_scalar(xpk, t, d, outv);
        #pragma unroll
        for (int k = 0; k < 5; k++) hist[k] = hist[k + 1];
        hist[5] = gfv;
    }
    #pragma unroll
    for (int k = 0; k < 6; k++) st[k] = f2b(hist[k]);
}

// T<=8 conv: same math/order as k_conv_prefill+k_conv_state, but all T input rows are
// prefetched into registers up front (24 independent loads/thread -> MLP across the small
// 8-block grid); one launch updates state, logs gf for verify rollback, and packs xpk
// (out_proj input) exactly like k_conv_par/k_conv_prefill.
__global__ void k_conv_small(const float* __restrict__ pf, bf16* __restrict__ state,
                             const bf16* __restrict__ w, int T, bf16* __restrict__ y,
                             bf16* __restrict__ gflog, __half* __restrict__ xpk = nullptr) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= HID) return;
    float a0[8], a1[8], a2[8];
    #pragma unroll
    for (int t = 0; t < 8; t++) {
        a0[t] = a1[t] = a2[t] = 0.f;
        if (t < T) {
            const float* p = pf + (size_t)t * (3 * HID);
            a0[t] = p[d]; a1[t] = p[HID + d]; a2[t] = p[2 * HID + d];
        }
    }
    float hist[6];
    #pragma unroll
    for (int k = 0; k < 6; k++) hist[k] = b2f(state[d * 6 + k]);
    const bf16* wd = w + d * 7;
    float wf[7];
    #pragma unroll
    for (int k = 0; k < 7; k++) wf[k] = b2f(wd[k]);
    #pragma unroll
    for (int t = 0; t < 8; t++) {
        if (t < T) {
            bf16 gf = f2b(a0[t] * a2[t]);
            float gfv = b2f(gf);
            float acc = 0;
            #pragma unroll
            for (int k = 0; k < 6; k++) acc += hist[k] * wf[k];
            acc += gfv * wf[6];
            bf16 conv = f2b(acc);
            bf16 outv = f2b(a1[t] * b2f(conv));
            y[(size_t)t * HID + d] = outv;
            if (gflog) gflog[(size_t)t * HID + d] = gf;
            if (xpk) xpk_put_scalar(xpk, t, d, outv);
            #pragma unroll
            for (int k = 0; k < 5; k++) hist[k] = hist[k + 1];
            hist[5] = gfv;
        }
    }
    #pragma unroll
    for (int k = 0; k < 6; k++) state[d * 6 + k] = f2b(hist[k]);
}

// 256 threads x 2x4 elems: bit-exact emulation of the 512-thread x4 reduction tree:
// thread (owarp, l16) holds original warp owarp lane l16 (chunk A) and lane l16+16 (chunk B);
// sA+sB reproduces the o=16 shuffle level, then width-16 shfl_down (8,4,2,1) matches the
// rest of the original warp tree; ws[owarp] order and ws[0..15] sequential block sum unchanged.
// Prefetch/vectorization from earlier rounds kept; xpk packing preserved for both chunks.
__global__ void k_post_batch(bf16* __restrict__ hbuf, const float* __restrict__ fcbuf,
                             const bf16* __restrict__ post_w, const bf16* __restrict__ next_w,
                             float eps, bf16* __restrict__ xbuf, __half* __restrict__ xpk = nullptr,
                             bf16* __restrict__ tapout = nullptr, const int* __restrict__ p0d = nullptr,
                             int tk = 0, int ntaps = 5) {
    __shared__ float ws[16], ws2[16];
    int t = blockIdx.x;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int i0 = tid * 4;
    bf16* h = hbuf + (size_t)t * HID + i0;
    const float* fc = fcbuf + (size_t)t * HID + i0;
    bf16* x = xbuf + (size_t)t * HID + i0;
    float4 a = *(const float4*)fc;
    uint2 hv0 = *(const uint2*)h;
    uint2 pw0 = *(const uint2*)(post_w + i0);
    uint2 nw0 = *(const uint2*)(next_w + i0);
    const bf16* hvb = (const bf16*)&hv0;
    const bf16* pwb = (const bf16*)&pw0;
    const bf16* nwb = (const bf16*)&nw0;
    float fv[4] = {a.x, a.y, a.z, a.w};
    float s = 0;
    #pragma unroll
    for (int j = 0; j < 4; j++) s += fv[j] * fv[j];
    s = warp_sum(s);
    if (lane == 0) ws[warp] = s;
    __syncthreads();
    float tot = 0;
    #pragma unroll
    for (int q = 0; q < 16; q++) tot += ws[q];
    float r1 = rsqrtf(tot / (float)HID + eps);
    bf16 hnew[4]; float hn[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        bf16 ti = f2b(fv[j] * r1 * b2f(pwb[j]));
        bf16 hv = f2b(b2f(hvb[j]) + b2f(ti));
        hnew[j] = hv; hn[j] = b2f(hv);
    }
    *(uint2*)h = *(const uint2*)hnew;
    s = 0;
    #pragma unroll
    for (int j = 0; j < 4; j++) s += hn[j] * hn[j];
    s = warp_sum(s);
    if (lane == 0) ws2[warp] = s;
    __syncthreads();
    tot = 0;
    #pragma unroll
    for (int q = 0; q < 16; q++) tot += ws2[q];
    float r2 = rsqrtf(tot / (float)HID + eps);
    bf16 xo[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) xo[j] = f2b(hn[j] * r2 * b2f(nwb[j]));
    *(uint2*)x = *(const uint2*)xo;
    if (xpk) {  // [gemv2] pack the fp16 mma B fragments of these 4 k values
        const int ks = i0 >> 4, jj = i0 & 15, half = jj >> 3, tt0 = (jj & 7) >> 1;
        uint32_t* xw = reinterpret_cast<uint32_t*>(xpk);
        const int lane0 = t * 4 + tt0;
        xw[((size_t)ks * 32 + lane0) * 2 + half] = h2_from_bf16_pair_v2(xo[0], xo[1]);
        xw[((size_t)ks * 32 + lane0 + 1) * 2 + half] = h2_from_bf16_pair_v2(xo[2], xo[3]);
    }
    if (tapout) {  // [tap fold] write the updated residual h as the next layer's tap feature
        const int p = *p0d + t;
        *(uint2*)(tapout + ((size_t)p * ntaps + tk) * HID + i0) = *(const uint2*)hnew;
    }
}

__global__ void k_glu_batch(const float* gu, bf16* act, int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = T * INTER;
    if (i >= tot) return;
    int t = i / INTER, j = i - t * INTER;
    int tile = j >> 3, g = j & 7;
    int rg = tile * 16 + g;
    const float* row = gu + (size_t)t * W13_N;
    act[i] = f2b(silu_ex(row[rg]) * row[rg + 8]);
}
__global__ void k_silu_batch(const float* gu, bf16* act, int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = T * INTER;
    if (i >= tot) return;
    int t = i / INTER, j = i - t * INTER;
    const float* row = gu + (size_t)t * W13_N;
    float g = row[j], u = row[INTER + j];
    act[i] = f2b((g / (1.0f + expf(-g))) * u);
}

// grid (20, T), block 128: b<16 = q head (norm+rope -> qout), b>=16 = kv head (norm+rope -> K cache, v -> V cache)
__global__ void k_attn_prep_batch(const float* fbase, const bf16* qw, const bf16* kw, const float* invf,
                                  int kind, const int* p0d, bf16* kcT, bf16* vc, bf16* qout, int S) {
    int b = blockIdx.x, t = blockIdx.y;
    int pos = *p0d + t;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float red[8];
    __shared__ float qks[128];
    int slot = (kind == 2) ? (pos & (S - 1)) : pos;
    const float* fb = fbase + (size_t)t * QKVG_N;
    if (b < NHEADS) {
        int h = b;
        float qt = b2f(f2b(fb[h * HD + tid]));
        float sq = warp_sum(qt * qt);
        if (lane == 0) red[warp] = sq;
        __syncthreads();
        float rq = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float)HD + EPS);
        qks[tid] = b2f(f2b(qt * rq * b2f(qw[tid])));
        __syncthreads();
        if (tid < 64) {
            float c = cosf((float)pos * invf[tid]), s2 = sinf((float)pos * invf[tid]);
            float x0 = qks[tid], x1 = qks[tid + 64];
            float a0 = b2f(f2b(x0 * c - x1 * s2)), a1 = b2f(f2b(x1 * c + x0 * s2));
            qout[(size_t)t * NHEADS * HD + h * HD + tid] = f2b(a0);
            qout[(size_t)t * NHEADS * HD + h * HD + tid + 64] = f2b(a1);
        }
    } else {
        int kvh = b - NHEADS;
        float kt = b2f(f2b(fb[2048 + kvh * HD + tid]));
        float sq = warp_sum(kt * kt);
        if (lane == 0) red[warp] = sq;
        __syncthreads();
        float rk = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float)HD + EPS);
        qks[tid] = b2f(f2b(kt * rk * b2f(kw[tid])));
        vc[slot * (NKV * HD) + kvh * HD + tid] = f2b(fb[2560 + kvh * HD + tid]);
        __syncthreads();
        if (tid < 64) {
            float c = cosf((float)pos * invf[tid]), s2 = sinf((float)pos * invf[tid]);
            float k0 = qks[tid], k1 = qks[tid + 64];
            float b0 = b2f(f2b(k0 * c - k1 * s2)), b1 = b2f(f2b(k1 * c + k0 * s2));
            kcT[((size_t)kvh * HD + tid) * S + slot] = f2b(b0);
            kcT[((size_t)kvh * HD + tid + 64) * S + slot] = f2b(b1);
        }
    }
}

__device__ __forceinline__ void mma_bf16_f(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// grid (NHEADS, ceil(T/16)), block 256 (8 warps): tensor-core prefill attention.
// scores: Q(16x128) @ K^T(128x64) via m16n8k16 (warp w computes the 8-key n-tile w)
// P@V:    P(16x64) @ V(64x128) via m16n8k16 (warp w computes the two 8-dim n-tiles 2w, 2w+1)
// SMALL=true: T<=8 fused prologue computes q (norm+rope) and k/v (norm+rope+v) exactly as
// k_attn_prep_batch, using local kcur/vcur shared for current-chunk keys and writing the KV
// cache from head blocks h%4==0; the separate prep kernel launch is eliminated. xpk packing
// for the out_proj input is preserved unchanged in the epilogue.
template<int SMALL>
__global__ void k_attn_mma(const bf16* qbuf, const float* fbase, int kind, const int* p0d, int T,
                           bf16* kcT, bf16* vc, bf16* out, int S,
                           const bf16* qw, const bf16* kw, const float* invf, __half* xpk = nullptr) {
    int h = blockIdx.x, qb = blockIdx.y;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int p0 = *p0d;
    int q0 = qb * 16;
    int tlast = (q0 + 15 < T) ? q0 + 15 : T - 1;
    int p_first = p0 + q0, p_last = p0 + tlast;
    int kvh = h / 4;
    int jmin = 0, jmax = p_last;
    if (kind == 2) { jmin = p_first - (SWA - 1); if (jmin < 0) jmin = 0; }
    __shared__ __align__(16) bf16 qs[16 * 136];
    __shared__ __align__(16) bf16 kt[64 * 136];
    __shared__ __align__(16) bf16 vt[64 * 136];
    __shared__ __align__(16) bf16 pmat[16 * 72];
    __shared__ float sc[SMALL ? 8 * 68 : 16 * 68];
    __shared__ float sh_m[16], sh_l[16], sh_fac[16];
    __shared__ int sh_pos[16], sh_first[16];
    __shared__ __align__(16) bf16 kcur[SMALL ? 8 * 136 : 1];
    __shared__ __align__(16) bf16 vcur[SMALL ? 8 * 136 : 1];
    if constexpr (SMALL) {
        // fused prep: one warp per token (warp=tok<T). Lane l holds original prep dims
        // l, l+32, l+64, l+96 = the 4 original rmsnorm warps at lane l; 5 shfl_down levels
        // on each of the 4 values reproduce the 128-thread reduction tree bit-exactly.
        // Norms stay in registers (no shared roundtrip), rope runs per lane without barriers.
        int tok = warp;
        if (tok < T) {
            const float* fb = fbase + (size_t)tok * QKVG_N;
            int pos = p0 + tok;
            int slot = (kind == 2) ? (pos & (S - 1)) : pos;
            int d0 = lane, d1 = lane + 32, d2 = lane + 64, d3 = lane + 96;
            float q0 = b2f(f2b(fb[h * HD + d0]));
            float q1 = b2f(f2b(fb[h * HD + d1]));
            float q2 = b2f(f2b(fb[h * HD + d2]));
            float q3 = b2f(f2b(fb[h * HD + d3]));
            float k0 = b2f(f2b(fb[2048 + kvh * HD + d0]));
            float k1 = b2f(f2b(fb[2048 + kvh * HD + d1]));
            float k2 = b2f(f2b(fb[2048 + kvh * HD + d2]));
            float k3 = b2f(f2b(fb[2048 + kvh * HD + d3]));
            float sq0 = __fmul_rn(q0, q0), sq1 = __fmul_rn(q1, q1);
            float sq2 = __fmul_rn(q2, q2), sq3 = __fmul_rn(q3, q3);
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
            float qn0 = b2f(f2b(q0 * rq * b2f(qw[d0])));
            float qn1 = b2f(f2b(q1 * rq * b2f(qw[d1])));
            float qn2 = b2f(f2b(q2 * rq * b2f(qw[d2])));
            float qn3 = b2f(f2b(q3 * rq * b2f(qw[d3])));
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
            if ((h & 3) == 0) {
                size_t vb = (size_t)slot * (NKV * HD) + kvh * HD;
                vc[vb + d0] = vv0; vc[vb + d1] = vv1; vc[vb + d2] = vv2; vc[vb + d3] = vv3;
            }
            float c0 = cosf((float)pos * invf[lane]), s0 = sinf((float)pos * invf[lane]);
            float c1 = cosf((float)pos * invf[lane + 32]), s1 = sinf((float)pos * invf[lane + 32]);
            // match k_attn_prep_batch's SASS rounding exactly (ptxas contracts its mul+sub):
            // minus = fma(x0*c, -(rn(x1*s))); plus = fma(x0*s, rn(x1*c)).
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
                kcT[((size_t)kvh * HD + d0) * S + slot] = k00;
                kcT[((size_t)kvh * HD + d2) * S + slot] = k20;
                kcT[((size_t)kvh * HD + d1) * S + slot] = k11;
                kcT[((size_t)kvh * HD + d3) * S + slot] = k31;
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
    } else {
        for (int i = tid; i < 16 * 128; i += 256) {
            int rr = i >> 7, dd = i & 127;
            int tt = q0 + rr; if (tt >= T) tt = T - 1;
            qs[rr * 136 + dd] = qbuf[(size_t)tt * NHEADS * HD + h * HD + dd];
        }
    }
    if (tid < 16) {
        int tt = q0 + tid; if (tt >= T) tt = T - 1;
        int posq = p0 + tt;
        int fq = 0;
        if (kind == 2) { fq = posq - (SWA - 1); if (fq < 0) fq = 0; }
        sh_pos[tid] = posq; sh_first[tid] = fq;
        sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; sh_fac[tid] = 1.0f;
    }
    __syncthreads();
    float oA[4] = {0, 0, 0, 0}, oB[4] = {0, 0, 0, 0};
    int nkeys = jmax - jmin + 1;
    for (int base = 0; base < nkeys; base += 64) {
        int cnt = nkeys - base; if (cnt > 64) cnt = 64;
        bool has_cur = true;
        if constexpr (SMALL) has_cur = (jmin + base + cnt - 1 >= p0);
        {
            // K tile load: warp w owns dims 16w..16w+15; lane l -> dim=16w+(l>>1), sg bit=l&1.
            // uint4 slot loads (8 keys) for coalescing + conflict-free padded kt stride 136.
            int dim = (warp * 16) + (lane >> 1);
            int sg0 = lane & 1;
            int ngroups = (cnt + 7) >> 3;
            const bf16* kbase = kcT + ((size_t)kvh * HD + dim) * S;
            uint4 uu[4];
            int sgs[4];
            #pragma unroll
            for (int it = 0; it < 4; it++) {
                int sg = sg0 + 2 * it;
                sgs[it] = sg;
                uu[it] = make_uint4(0, 0, 0, 0);
                if (sg < ngroups) {
                    int k0 = sg * 8;
                    int j0 = jmin + base + k0;
                    int sl0 = (kind == 2) ? (j0 & (S - 1)) : j0;
                    if (sl0 + 7 < S) {
                        int off = sl0 & 7;
                        if (off == 0) {
                            uu[it] = *(const uint4*)(kbase + sl0);
                        } else {
                            // kcT row [dim][slot] is 16B-aligned only at slot%8==0; assemble the
                            // 8-slot window from two aligned uint4 loads (funnel shift across bf16).
                            int a = sl0 - off;
                            const uint32_t* p = (const uint32_t*)(kbase + a);
                            uint4 A = *(const uint4*)p;
                            uint4 B = *(const uint4*)(p + 4);
                            uint32_t x[8] = {A.x, A.y, A.z, A.w, B.x, B.y, B.z, B.w};
                            int m = off >> 1;
                            if (off & 1) {
                                uu[it] = make_uint4(
                                    (x[m] >> 16) | (x[m + 1] << 16),
                                    (x[m + 1] >> 16) | (x[m + 2] << 16),
                                    (x[m + 2] >> 16) | (x[m + 3] << 16),
                                    (x[m + 3] >> 16) | (x[m + 4] << 16));
                            } else {
                                uu[it] = make_uint4(x[m], x[m + 1], x[m + 2], x[m + 3]);
                            }
                        }
                    } else {
                        bf16 tmp[8];
                        #pragma unroll
                        for (int u = 0; u < 8; u++) {
                            int j = jmin + base + k0 + u;
                            int sl = (kind == 2) ? (j & (S - 1)) : (j < S ? j : S - 1);
                            tmp[u] = kbase[sl];
                        }
                        uu[it] = *(const uint4*)tmp;
                    }
                }
            }
            if constexpr (SMALL) {
                if (has_cur) {
                    #pragma unroll
                    for (int it = 0; it < 4; it++) {
                        if (sgs[it] < ngroups) {
                            int k0 = sgs[it] * 8;
                            bf16 tmp[8];
                            *(uint4*)tmp = uu[it];
                            #pragma unroll
                            for (int u = 0; u < 8; u++) {
                                int j = jmin + base + k0 + u;
                                bf16 kv = (j >= p0 && j < p0 + T) ? kcur[(j - p0) * 136 + dim] : tmp[u];
                                kt[(k0 + u) * 136 + dim] = kv;
                            }
                        }
                    }
                } else {
                    #pragma unroll
                    for (int it = 0; it < 4; it++) {
                        if (sgs[it] < ngroups) {
                            int k0 = sgs[it] * 8;
                            bf16 tmp[8];
                            *(uint4*)tmp = uu[it];
                            #pragma unroll
                            for (int u = 0; u < 8; u++) kt[(k0 + u) * 136 + dim] = tmp[u];
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int it = 0; it < 4; it++) {
                    if (sgs[it] < ngroups) {
                        int k0 = sgs[it] * 8;
                        bf16 tmp[8];
                        *(uint4*)tmp = uu[it];
                        #pragma unroll
                        for (int u = 0; u < 8; u++) kt[(k0 + u) * 136 + dim] = tmp[u];
                    }
                }
            }
        }
        {
            // V tile load: 4 uint4 per thread prefetched in parallel; zero-fill invalid key rows.
            uint4 zero = make_uint4(0, 0, 0, 0);
            int ch = tid & 15, dim = ch * 8;
            int row0 = tid >> 4;
            uint4 vv[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int row = row0 + j * 16;
                vv[j] = zero;
                if (row < cnt) {
                    int jj = jmin + base + row;
                    if constexpr (SMALL) {
                        if (has_cur && jj >= p0 && jj < p0 + T) {
                            vv[j] = *(const uint4*)(vcur + (jj - p0) * 136 + dim);
                        } else {
                            int sl = (kind == 2) ? (jj & (S - 1)) : jj;
                            vv[j] = *(const uint4*)(vc + (size_t)sl * (NKV * HD) + kvh * HD + dim);
                        }
                    } else {
                        int sl = (kind == 2) ? (jj & (S - 1)) : jj;
                        vv[j] = *(const uint4*)(vc + (size_t)sl * (NKV * HD) + kvh * HD + dim);
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) *(uint4*)(vt + (row0 + j * 16) * 136 + dim) = vv[j];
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
            int j0 = jmin + base + kcol, j1 = j0 + 1;
            float v0 = sacc[0] * 0.08838834764831845f, v1 = sacc[1] * 0.08838834764831845f;
            if (j0 < sh_first[g] || j0 > sh_pos[g]) v0 = -1e30f;
            if (j1 < sh_first[g] || j1 > sh_pos[g]) v1 = -1e30f;
            sc[g * 68 + kcol] = v0;
            sc[g * 68 + kcol + 1] = v1;
            if constexpr (!SMALL) {
                float v2 = sacc[2] * 0.08838834764831845f, v3 = sacc[3] * 0.08838834764831845f;
                if (j0 < sh_first[g + 8] || j0 > sh_pos[g + 8]) v2 = -1e30f;
                if (j1 < sh_first[g + 8] || j1 > sh_pos[g + 8]) v3 = -1e30f;
                sc[(g + 8) * 68 + kcol] = v2;
                sc[(g + 8) * 68 + kcol + 1] = v3;
            }
        }
        __syncthreads();
        for (int qq = 0; qq < 2; qq++) {
            // T<=8: only rows 0..T-1 exist; assign one row per warp (fewer expf/serial rows).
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
        const int ks = h * (HD / 16) + warp;  // this warp's 16-column k-step block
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

__device__ __forceinline__ uint32_t smaddr2(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldm_x4b(uint32_t r[4], const void* p) {
    uint32_t a = smaddr2(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldm_x2_tb(uint32_t r[2], const void* p) {
    uint32_t a = smaddr2(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
// slow/general tile load+store (cold path: partial/has_cur/wrap chunks)
__device__ __noinline__ void attn_slow_tile(int KIND, int jmin, int base, int cnt, int p0, int T, int S, int kvh,
        int kdim, int sg0, int vch, int vdim, int vrow0,
        bf16* kt, bf16* vt, const bf16* kcT, const bf16* vc, const bf16* kcur, const bf16* vcur) {
    const bf16* kbase = kcT + ((size_t)kvh * HD + kdim) * S;
    int ngroups = (cnt + 7) >> 3;
    bool hc = (jmin + base + cnt - 1 >= p0);
    for (int it = 0; it < 4; it++) {
        int sg = sg0 + 2 * it;
        if (sg < ngroups) {
            int k0 = sg * 8;
            int j0 = jmin + base + k0;
            bf16 tmp[8];
            if (KIND == 2) {
                int sl0 = j0 & (S - 1);
                if (sl0 + 7 < S) {
                    int off = sl0 & 7;
                    int a0 = sl0 - off;
                    const uint32_t* p = (const uint32_t*)(kbase + a0);
                    uint4 A = *(const uint4*)p;
                    uint4 B = *(const uint4*)(p + 4);
                    uint32_t x[8] = {A.x, A.y, A.z, A.w, B.x, B.y, B.z, B.w};
                    int m = off >> 1;
                    if (off == 0) { *(uint4*)tmp = A; }
                    else if (off & 1) {
                        *(uint4*)tmp = make_uint4((x[m] >> 16) | (x[m + 1] << 16),
                                                  (x[m + 1] >> 16) | (x[m + 2] << 16),
                                                  (x[m + 2] >> 16) | (x[m + 3] << 16),
                                                  (x[m + 3] >> 16) | (x[m + 4] << 16));
                    } else {
                        *(uint4*)tmp = make_uint4(x[m], x[m + 1], x[m + 2], x[m + 3]);
                    }
                } else {
                    for (int u = 0; u < 8; u++) { int j = j0 + u; int sl = j & (S - 1); tmp[u] = kbase[sl]; }
                }
            } else {
                int sl0 = j0;
                if (sl0 + 7 < S) { *(uint4*)tmp = *(const uint4*)(kbase + sl0); }
                else { for (int u = 0; u < 8; u++) { int j = j0 + u; int sl = (j < S) ? j : (S - 1); tmp[u] = kbase[sl]; } }
            }
            if (hc) {
                for (int u = 0; u < 8; u++) {
                    int j = j0 + u;
                    if (j >= p0 && j < p0 + T) tmp[u] = kcur[(j - p0) * 136 + kdim];
                }
            }
            int pchunk = sg ^ (kdim & 7);
            *(uint4*)(kt + kdim * 64 + pchunk * 8) = *(uint4*)tmp;
        }
    }
    for (int j = 0; j < 4; j++) {
        int row = vrow0 + j * 16;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (row < cnt) {
            int jj = jmin + base + row;
            if (hc && jj >= p0 && jj < p0 + T) val = *(const uint4*)(vcur + (jj - p0) * 136 + vdim);
            else {
                int sl = (KIND == 2) ? (jj & (S - 1)) : jj;
                val = *(const uint4*)(vc + (size_t)sl * (NKV * HD) + kvh * HD + vdim);
            }
        }
        int vpc = vch ^ (vrow0 & 7);
        *(uint4*)(vt + row * 128 + vpc * 8) = val;
    }
}

template <int KIND>
__global__ void __launch_bounds__(256, 1) k_attn_small(const bf16* qbuf, const float* fbase, int kind, const int* p0d, int T,
                           bf16* kcT, bf16* vc, bf16* out, int S,
                           const bf16* qw, const bf16* kw, const float* invf, __half* xpk = nullptr) {
    int h = blockIdx.x, qb = blockIdx.y;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int p0 = *p0d;
    int q0 = qb * 16;
    int tlast = (q0 + 15 < T) ? q0 + 15 : T - 1;
    int p_first = p0 + q0, p_last = p0 + tlast;
    int kvh = h / 4;
    int jmin = 0, jmax = p_last;
    if (KIND == 2) { jmin = p_first - (SWA - 1); if (jmin < 0) jmin = 0; }
    __shared__ __align__(16) bf16 qs[16 * 136];
    __shared__ __align__(16) bf16 kt[128 * 64];
    __shared__ __align__(16) bf16 vt[64 * 128];
    __shared__ __align__(16) bf16 pmat[16 * 72];
    __shared__ float sc[8 * 68];
    __shared__ float sh_m[16], sh_l[16], sh_fac[16];
    __shared__ int sh_pos[16], sh_first[16];
    __shared__ __align__(16) bf16 kcur[8 * 136];
    __shared__ __align__(16) bf16 vcur[8 * 136];
        // fused prep: one warp per token (warp=tok<T). Lane l holds original prep dims
        // l, l+32, l+64, l+96 = the 4 original rmsnorm warps at lane l; 5 shfl_down levels
        // on each of the 4 values reproduce the 128-thread reduction tree bit-exactly.
        // Norms stay in registers (no shared roundtrip), rope runs per lane without barriers.
        int tok = warp;
        if (tok < T) {
            const float* fb = fbase + (size_t)tok * QKVG_N;
            int pos = p0 + tok;
            int slot = (kind == 2) ? (pos & (S - 1)) : pos;
            int d0 = lane, d1 = lane + 32, d2 = lane + 64, d3 = lane + 96;
            float q0 = b2f(f2b(fb[h * HD + d0]));
            float q1 = b2f(f2b(fb[h * HD + d1]));
            float q2 = b2f(f2b(fb[h * HD + d2]));
            float q3 = b2f(f2b(fb[h * HD + d3]));
            float k0 = b2f(f2b(fb[2048 + kvh * HD + d0]));
            float k1 = b2f(f2b(fb[2048 + kvh * HD + d1]));
            float k2 = b2f(f2b(fb[2048 + kvh * HD + d2]));
            float k3 = b2f(f2b(fb[2048 + kvh * HD + d3]));
            float sq0 = __fmul_rn(q0, q0), sq1 = __fmul_rn(q1, q1);
            float sq2 = __fmul_rn(q2, q2), sq3 = __fmul_rn(q3, q3);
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
            float qn0 = b2f(f2b(q0 * rq * b2f(qw[d0])));
            float qn1 = b2f(f2b(q1 * rq * b2f(qw[d1])));
            float qn2 = b2f(f2b(q2 * rq * b2f(qw[d2])));
            float qn3 = b2f(f2b(q3 * rq * b2f(qw[d3])));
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
            if ((h & 3) == 0) {
                size_t vb = (size_t)slot * (NKV * HD) + kvh * HD;
                vc[vb + d0] = vv0; vc[vb + d1] = vv1; vc[vb + d2] = vv2; vc[vb + d3] = vv3;
            }
            float c0 = cosf((float)pos * invf[lane]), s0 = sinf((float)pos * invf[lane]);
            float c1 = cosf((float)pos * invf[lane + 32]), s1 = sinf((float)pos * invf[lane + 32]);
            // match k_attn_prep_batch's SASS rounding exactly (ptxas contracts its mul+sub):
            // minus = fma(x0*c, -(rn(x1*s))); plus = fma(x0*s, rn(x1*c)).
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
                kcT[((size_t)kvh * HD + d0) * S + slot] = k00;
                kcT[((size_t)kvh * HD + d2) * S + slot] = k20;
                kcT[((size_t)kvh * HD + d1) * S + slot] = k11;
                kcT[((size_t)kvh * HD + d3) * S + slot] = k31;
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
        int tt = q0 + tid; if (tt >= T) tt = T - 1;
        int posq = p0 + tt;
        int fq = 0;
        if (KIND == 2) { fq = posq - (SWA - 1); if (fq < 0) fq = 0; }
        sh_pos[tid] = posq; sh_first[tid] = fq;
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
    int nkeys = jmax - jmin + 1;
    const int kdim = warp * 16 + (lane >> 1);
    const int sg0 = lane & 1;
    const int vch = tid & 15, vdim = vch * 8, vrow0 = tid >> 4;
    const bf16* kbase = kcT + ((size_t)kvh * HD + kdim) * S;
    const int off_c = jmin & 7;
    uint4 ku[4], vv[4];

    #define FAST_OK(BASE, CNT) ( (KIND == 1) ? (((CNT) == 64) && !(jmin + (BASE) + (CNT) - 1 >= p0)) : \
        ((((CNT) <= 64)) && ((((jmin + (BASE)) & (S - 1)) + 64 <= S))) )
    #define LOAD_FAST(BASE) do { \
        int _b = (BASE); \
        if (KIND == 1) { \
            _Pragma("unroll") \
            for (int it = 0; it < 4; it++) { int sg = sg0 + 2 * it; ku[it] = *(const uint4*)(kbase + _b + sg * 8); } \
        } else { \
            int of = off_c; \
            if (of == 0) { \
                _Pragma("unroll") \
                for (int it = 0; it < 4; it++) { int sg = sg0 + 2 * it; int sl = (_b + jmin + sg * 8) & (S - 1); ku[it] = *(const uint4*)(kbase + sl); } \
            } else if (of == 4) { \
                _Pragma("unroll") \
                for (int it = 0; it < 4; it++) { int sg = sg0 + 2 * it; int sl = (_b + jmin + sg * 8) & (S - 1); uint2 A = *(const uint2*)(kbase + sl); uint2 B = *(const uint2*)(kbase + sl + 4); ku[it] = make_uint4(A.x, A.y, B.x, B.y); } \
            } else if ((of & 1) == 0) { \
                _Pragma("unroll") \
                for (int it = 0; it < 4; it++) { int sg = sg0 + 2 * it; int sl = (_b + jmin + sg * 8) & (S - 1); const uint32_t* p = (const uint32_t*)(kbase + sl); ku[it] = make_uint4(p[0], p[1], p[2], p[3]); } \
            } else if (of == 1) { \
                _Pragma("unroll") \
                for (int it = 0; it < 4; it++) { \
                    int sg = sg0 + 2 * it; int sl = (_b + jmin + sg * 8) & (S - 1); \
                    const uint32_t* p = (const uint32_t*)(kbase + sl - 1); \
                    uint4 A = *(const uint4*)p; uint4 B = *(const uint4*)(p + 4); \
                    ku[it] = make_uint4((A.x >> 16) | (A.y << 16), (A.y >> 16) | (A.z << 16), (A.z >> 16) | (A.w << 16), (A.w >> 16) | (B.x << 16)); \
                } \
            } else if (of == 3) { \
                _Pragma("unroll") \
                for (int it = 0; it < 4; it++) { \
                    int sg = sg0 + 2 * it; int sl = (_b + jmin + sg * 8) & (S - 1); \
                    const uint32_t* p = (const uint32_t*)(kbase + sl - 3); \
                    uint4 A = *(const uint4*)p; uint4 B = *(const uint4*)(p + 4); \
                    ku[it] = make_uint4((A.y >> 16) | (A.z << 16), (A.z >> 16) | (A.w << 16), (A.w >> 16) | (B.x << 16), (B.x >> 16) | (B.y << 16)); \
                } \
            } else if (of == 5) { \
                _Pragma("unroll") \
                for (int it = 0; it < 4; it++) { \
                    int sg = sg0 + 2 * it; int sl = (_b + jmin + sg * 8) & (S - 1); \
                    const uint32_t* p = (const uint32_t*)(kbase + sl - 5); \
                    uint4 A = *(const uint4*)p; uint4 B = *(const uint4*)(p + 4); \
                    ku[it] = make_uint4((A.z >> 16) | (A.w << 16), (A.w >> 16) | (B.x << 16), (B.x >> 16) | (B.y << 16), (B.y >> 16) | (B.z << 16)); \
                } \
            } else { \
                _Pragma("unroll") \
                for (int it = 0; it < 4; it++) { \
                    int sg = sg0 + 2 * it; int sl = (_b + jmin + sg * 8) & (S - 1); \
                    const uint32_t* p = (const uint32_t*)(kbase + sl - 7); \
                    uint4 A = *(const uint4*)p; uint4 B = *(const uint4*)(p + 4); \
                    ku[it] = make_uint4((A.w >> 16) | (B.x << 16), (B.x >> 16) | (B.y << 16), (B.y >> 16) | (B.z << 16), (B.z >> 16) | (B.w << 16)); \
                } \
            } \
        } \
        _Pragma("unroll") \
        for (int j = 0; j < 4; j++) { \
            int row = vrow0 + j * 16; \
            int jj = jmin + _b + row; \
            int sl = (KIND == 2) ? (jj & (S - 1)) : jj; \
            vv[j] = *(const uint4*)(vc + (size_t)sl * (NKV * HD) + kvh * HD + vdim); \
        } \
    } while (0)
    #define WRITE_FAST() do { \
        _Pragma("unroll") \
        for (int it = 0; it < 4; it++) { \
            int sg = sg0 + 2 * it; \
            int pchunk = sg ^ (kdim & 7); \
            *(uint4*)(kt + kdim * 64 + pchunk * 8) = ku[it]; \
        } \
        int vpc = vch ^ (vrow0 & 7); \
        _Pragma("unroll") \
        for (int j = 0; j < 4; j++) { \
            *(uint4*)(vt + (vrow0 + j * 16) * 128 + vpc * 8) = vv[j]; \
        } \
    } while (0)
    #define POST_FAST(BASE, CNT) do { \
        if constexpr (KIND == 2) { \
        int _b = (BASE), _cnt = (CNT); \
        if (_cnt < 64) { \
            uint4 z4 = make_uint4(0, 0, 0, 0); \
            int nch = (64 - _cnt) * 16; \
            for (int idx = tid; idx < nch; idx += 256) { \
                int row = _cnt + (idx >> 4); \
                int ch = idx & 15; \
                int pc = ch ^ (row & 7); \
                *(uint4*)(vt + row * 128 + pc * 8) = z4; \
            } \
        } \
        if (jmin + _b + _cnt - 1 >= p0) { \
            int lk0 = p0 - (jmin + _b); \
            for (int idx = tid; idx < T * 128; idx += 256) { \
                int tok = idx >> 7, dim = idx & 127; \
                int lk = lk0 + tok; \
                if (lk >= 0 && lk < 64) { \
                    int pch = (lk >> 3) ^ (dim & 7); \
                    kt[dim * 64 + pch * 8 + (lk & 7)] = kcur[tok * 136 + dim]; \
                    int vpch = (dim >> 3) ^ (lk & 7); \
                    vt[lk * 128 + vpch * 8 + (dim & 7)] = vcur[tok * 136 + dim]; \
                } \
            } \
        } \
        } \
    } while (0)
    #define DO_SLOW(BASE, CNT) attn_slow_tile(KIND, jmin, (BASE), (CNT), p0, T, S, kvh, kdim, sg0, vch, vdim, vrow0, kt, vt, kcT, vc, kcur, vcur)

    if (nkeys > 0) {
        int cnt0 = nkeys; if (cnt0 > 64) cnt0 = 64;
        bool f0 = FAST_OK(0, cnt0);
        if (f0) { LOAD_FAST(0); WRITE_FAST(); POST_FAST(0, cnt0); }
        else DO_SLOW(0, cnt0);
        __syncthreads();
    }
    for (int base = 0; base < nkeys; base += 64) {
        int cnt = nkeys - base; if (cnt > 64) cnt = 64;
        int next = base + 64;
        bool has_next = (next < nkeys);
        int cntn = nkeys - next; if (cntn > 64) cntn = 64;
        bool fn = has_next && FAST_OK(next, cntn);
        if (fn) LOAD_FAST(next);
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
        if (has_next) {
            if (fn) { WRITE_FAST(); POST_FAST(next, cntn); }
            else DO_SLOW(next, cntn);
            __syncthreads();
        }
    }
    #undef POST_FAST
    #undef FAST_OK
    #undef LOAD_FAST
    #undef WRITE_FAST
    #undef DO_SLOW
    {
    {
        int ntA = warp * 2, ntB = warp * 2 + 1;
        int c0 = ntA * 8 + 2 * t, c1 = ntB * 8 + 2 * t;
        int tg0 = q0 + g, tg8 = q0 + g + 8;
        uint32_t* xw = reinterpret_cast<uint32_t*>(xpk);
        const int ks = h * (HD / 16) + warp;  // this warp's 16-column k-step block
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
}

// parallel-over-T depthwise k7 conv for the prefill chunk: grid (8, T), 256 threads.
// Reads conv_state read-only (history for s<0); state update is a separate kernel (stream-ordered).
__global__ void k_conv_par(const float* pf, const bf16* state, const bf16* w, int T, bf16* y, bf16* gflog,
                           __half* xpk = nullptr) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int tt = blockIdx.y;
    if (d >= HID) return;
    const bf16* wd = w + d * 7;
    float win[7];
    #pragma unroll
    for (int j = 0; j < 7; j++) {
        int s = tt - 6 + j;
        if (s >= 0) {
            const float* p = pf + (size_t)s * (3 * HID);
            win[j] = b2f(f2b(p[d] * p[2 * HID + d]));
        } else {
            win[j] = b2f(state[d * 6 + (s + 6)]);
        }
    }
    float acc = 0;
    #pragma unroll
    for (int j = 0; j < 7; j++) acc += win[j] * b2f(wd[j]);
    bf16 conv = f2b(acc);
    const float* pt = pf + (size_t)tt * (3 * HID);
    bf16 outv = f2b(pt[HID + d] * b2f(conv));
    y[(size_t)tt * HID + d] = outv;
    if (xpk) xpk_put_scalar(xpk, tt, d, outv);
    if (gflog) gflog[(size_t)tt * HID + d] = f2b(win[6]);
}
__global__ void k_conv_state(const float* pf, bf16* state, int T) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= HID) return;
    float old[6], nw[6];
    #pragma unroll
    for (int k = 0; k < 6; k++) old[k] = b2f(state[d * 6 + k]);
    #pragma unroll
    for (int k = 0; k < 6; k++) {
        int s = T - 6 + k;
        if (s >= 0) {
            const float* p = pf + (size_t)s * (3 * HID);
            nw[k] = b2f(f2b(p[d] * p[2 * HID + d]));
        } else {
            nw[k] = old[s + 6];
        }
    }
    #pragma unroll
    for (int k = 0; k < 6; k++) state[d * 6 + k] = f2b(nw[k]);
}

// grid (NHEADS, ceil(T/16)), block 256: query-tiled online-softmax attention: 16 queries x 16 dim-groups
// (8 dims each). K/V tiles are loaded once per 32 keys and shared across the 16 queries.
__global__ void k_attn_batch_q(const bf16* qbuf, const float* fbase, int kind, const int* p0d, int T,
                               const bf16* kcT, const bf16* vc, bf16* out, int S) {
    int h = blockIdx.x, qb = blockIdx.y;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int r = tid >> 4, dg = tid & 15;
    int p0 = *p0d;
    int q0 = qb * 16;
    int tlast = (q0 + 15 < T) ? q0 + 15 : T - 1;
    int p_first = p0 + q0, p_last = p0 + tlast;
    int kvh = h / 4;
    int jmin = 0, jmax = p_last;
    if (kind == 2) { jmin = p_first - (SWA - 1); if (jmin < 0) jmin = 0; }
    __shared__ bf16 qs[16 * 128];
    __shared__ bf16 kt[32 * 128];
    __shared__ bf16 vt[32 * 128];
    __shared__ float sc[16 * 32];
    __shared__ float sh_m[16], sh_l[16];
    for (int i = tid; i < 16 * 128; i += 256) {
        int rr = i >> 7, dd = i & 127;
        int tt = q0 + rr; if (tt >= T) tt = T - 1;
        qs[i] = qbuf[(size_t)tt * NHEADS * HD + h * HD + dd];
    }
    if (tid < 16) { sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; }
    __syncthreads();
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int nkeys = jmax - jmin + 1;
    for (int base = 0; base < nkeys; base += 32) {
        int cnt = nkeys - base; if (cnt > 32) cnt = 32;
        for (int dd = warp; dd < 128; dd += 8) {
            int jj = lane;
            if (jj < cnt) {
                int j = jmin + base + jj;
                int sl = (kind == 2) ? (j & (S - 1)) : j;
                kt[jj * 128 + dd] = kcT[((size_t)kvh * HD + dd) * S + sl];
            }
        }
        for (int i = tid; i < cnt * 128; i += 256) {
            int jj = i >> 7, dd = i & 127;
            int j = jmin + base + jj;
            int sl = (kind == 2) ? (j & (S - 1)) : j;
            vt[jj * 128 + dd] = vc[sl * (NKV * HD) + kvh * HD + dd];
        }
        __syncthreads();
        // scores for the warp's 2 query slots
        for (int qq = 0; qq < 2; qq++) {
            int rr = warp * 2 + qq;
            int tq = q0 + rr; if (tq >= T) tq = T - 1;
            int posq = p0 + tq;
            int firstq = 0;
            if (kind == 2) { firstq = posq - (SWA - 1); if (firstq < 0) firstq = 0; }
            const bf16* qp = qs + rr * 128;
            for (int jj = 0; jj < cnt; jj++) {
                int j = jmin + base + jj;
                float sv;
                if (j < firstq || j > posq) sv = -1e30f;
                else {
                    const bf16* kp = kt + jj * 128;
                    float v = 0.f;
                    #pragma unroll
                    for (int d = 0; d < 4; d++) {
                        int dd = lane * 4 + d;
                        v += b2f(qp[dd]) * b2f(kp[dd]);
                    }
                    v = warp_sum(v);
                    v = __shfl_sync(0xffffffffu, v, 0);
                    sv = v * 0.08838834764831845f;
                }
                if (lane == 0) sc[rr * 32 + jj] = sv;
            }
        }
        __syncwarp();
        float myfac = 1.0f;
        for (int qq = 0; qq < 2; qq++) {
            int rr = warp * 2 + qq;
            float v = (lane < cnt) ? sc[rr * 32 + lane] : -1e30f;
            float tm = warp_maxf(v);
            tm = __shfl_sync(0xffffffffu, tm, 0);
            float m_old = sh_m[rr];
            float nm = fmaxf(m_old, tm);
            float fac = expf(m_old - nm);
            float e = (lane < cnt && sc[rr * 32 + lane] > -1e29f) ? expf(sc[rr * 32 + lane] - nm) : 0.f;
            float ts = warp_sum(e);
            ts = __shfl_sync(0xffffffffu, ts, 0);
            if (lane < cnt) sc[rr * 32 + lane] = e;
            if (lane == 0) { sh_m[rr] = nm; sh_l[rr] = sh_l[rr] * fac + ts; }
            if (rr == r) myfac = fac;
        }
        __syncwarp();
        if (myfac != 1.0f) {
            #pragma unroll
            for (int k = 0; k < 8; k++) acc[k] *= myfac;
        }
        {
            const float* wrow = sc + r * 32;
            int d0 = dg * 8;
            for (int jj = 0; jj < cnt; jj++) {
                float w = wrow[jj];
                const bf16* vp = vt + jj * 128 + d0;
                #pragma unroll
                for (int k = 0; k < 8; k++) acc[k] += w * b2f(vp[k]);
            }
        }
        __syncthreads();
    }
    int t_out = q0 + r;
    if (t_out < T) {
        float gt = 1.0f / (1.0f + expf(-fbase[(size_t)t_out * QKVG_N + 3072 + h]));
        float inv = sh_l[r];
        bf16* op = out + (size_t)t_out * HID + h * HD + dg * 8;
        #pragma unroll
        for (int k = 0; k < 8; k++) op[k] = f2b((acc[k] / inv) * gt);
    }
}

// grid (NHEADS, T), block 128: online-softmax attention for one query token & head over keys [first, pos]
__global__ void k_attn_batch(const bf16* qbuf, const float* fbase, int kind, int p0,
                             const bf16* kcT, const bf16* vc, bf16* out, int S) {
    int h = blockIdx.x, t = blockIdx.y;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int pos = p0 + t;
    int first = 0, n = pos + 1;
    if (kind == 2) { first = pos - (SWA - 1); if (first < 0) first = 0; n = pos - first + 1; }
    int kvh = h / 4;
    __shared__ float qsh[128];
    __shared__ bf16 ktile[32 * 128];
    __shared__ float sc[32];
    __shared__ float sh_m, sh_l, sh_scale, sh_tsum;
    qsh[tid] = b2f(qbuf[(size_t)t * NHEADS * HD + h * HD + tid]);
    if (tid == 0) { sh_m = -1e30f; sh_l = 0.0f; }
    __syncthreads();
    float acc = 0.0f;
    for (int base = 0; base < n; base += 32) {
        int cnt = n - base; if (cnt > 32) cnt = 32;
        for (int dd = warp; dd < 128; dd += 4) {
            if (lane < cnt) {
                int j = first + base + lane;
                int sl = (kind == 2) ? (j & (S - 1)) : j;
                ktile[lane * 128 + dd] = kcT[((size_t)kvh * HD + dd) * S + sl];
            }
        }
        __syncthreads();
        for (int jj = warp; jj < cnt; jj += 4) {
            float s = 0.0f;
            const bf16* kp = ktile + jj * 128;
            #pragma unroll
            for (int d = 0; d < 4; d++) {
                int dd = lane * 4 + d;
                s += qsh[dd] * b2f(kp[dd]);
            }
            s = warp_sum(s);
            if (lane == 0) sc[jj] = s * 0.08838834764831845f;
        }
        __syncthreads();
        if (warp == 0) {
            float tm = (lane < cnt) ? sc[lane] : -1e30f;
            tm = warp_maxf(tm);
            tm = __shfl_sync(0xffffffffu, tm, 0);
            float m_old = sh_m;
            float nm = fmaxf(m_old, tm);
            float scale = expf(m_old - nm);
            float e = (lane < cnt) ? expf(sc[lane] - nm) : 0.0f;
            float tsum = warp_sum(e);
            if (lane < cnt) sc[lane] = e;
            if (lane == 0) { sh_m = nm; sh_scale = scale; sh_tsum = tsum; }
        }
        __syncthreads();
        acc *= sh_scale;
        for (int jj = 0; jj < cnt; jj++) {
            int j = first + base + jj;
            int sl = (kind == 2) ? (j & (S - 1)) : j;
            acc += sc[jj] * b2f(vc[sl * (NKV * HD) + kvh * HD + tid]);
        }
        if (tid == 0) sh_l = sh_l * sh_scale + sh_tsum;
        __syncthreads();
    }
    float gate = fbase[(size_t)t * QKVG_N + 3072 + h];
    float gt = 1.0f / (1.0f + expf(-gate));
    out[(size_t)t * HID + h * HD + tid] = f2b((acc / sh_l) * gt);
}


// ---- own W4 GEMV: raw compressed-tensors layout (packed I32 [N,K/8], nibble k = word k/8 >> 4*(k%8) & 15, -8 offset;
//      scales BF16 [N,K/128]). One warp per row, coalesced 4B word reads.
__global__ void k_w4gemv(const uint32_t* __restrict__ W, const bf16* __restrict__ S,
                         const bf16* __restrict__ x, float* __restrict__ y, int n, int k) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= n) return;
    const uint32_t* wr = W + (size_t)row * (k >> 3);
    const bf16* sr = S + (size_t)row * (k >> 7);
    int words = k >> 3;
    float acc = 0;
    for (int w = lane; w < words; w += 32) {
        uint32_t word = __ldg(wr + w);
        float sc = b2f(__ldg(sr + (w >> 4)));
        int kb = w << 3;
        float g = 0;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            int code = (int)((word >> (4 * j)) & 15u) - 8;
            g += (float)code * b2f(__ldg(x + kb + j));
        }
        acc = fmaf(sc, g, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}
static void own_gemv_p(const uint32_t* rq, const bf16* rs, const bf16* x, float* y, int n, int k, cudaStream_t st) {
    int blocks = (n + 7) / 8;
    k_w4gemv<<<blocks, 256, 0, st>>>(rq, rs, x, y, n, k);
}

// ---------------- [gemv2] custom verify GEMV kernels (merged canonical runner) ----------------
__device__ __forceinline__ uint4 ldg_stream_v2(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ void mma_bf16_v2(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16_v2(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void dequant_w4_v2(uint32_t q, uint32_t a[4]) {
    const __nv_bfloat162 bias = __halves2bfloat162(__float2bfloat16(136.f), __float2bfloat16(136.f));
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        uint32_t v = ((q >> (4 * j)) & 0x000F000Fu) | 0x43004300u;
        __nv_bfloat162 h = *reinterpret_cast<__nv_bfloat162*>(&v);
        h = __hsub2(h, bias);
        a[j] = *reinterpret_cast<uint32_t*>(&h);
    }
}
__device__ __forceinline__ uint32_t q8_i2_v2(uint32_t wx, uint32_t sel) {
    uint32_t v = __byte_perm(wx, 0x64u, sel);
    const __half2 h = __hsub2(*reinterpret_cast<__half2*>(&v), __float2half2_rn(1152.f));
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ float silu_v2(float x) { return __fdividef(x, 1.f + __expf(-x)); }  // lib built --use_fast_math

// W4 verify GEMV: per-row arithmetic/reduction order identical to QEngine gemv_w4_kernel<1> with
// nwarps = NW (QE_GEMV_NW_FORCE=4), deeper weight prefetch (D groups in flight). GLU=true uses the
// interleaved [gate 8][up 8] 16-row tiles and lib's silu_f epilogue; ypk (optional) additionally
// packs the bf16 activation output into fp16 B fragments for the following w2 Q8 PACKX GEMV.
template <int NW, int N, int MINB, bool GLU>
__global__ void __launch_bounds__(NW * 32, MINB) k_w4v(const uint4* __restrict__ q, const bf16* __restrict__ s,
        const bf16* __restrict__ x, int ldx, float* __restrict__ y, int ldy, int m, __half* __restrict__ ypk) {
    constexpr int K = NW * N * 128;
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const uint4* qp = q + (size_t)r * (K >> 6) * 32 + lane;
    const bf16* sp = s + (size_t)r * (K >> 7) * 16;
    const bool act = g < m;
    const bf16* xr = x + (size_t)(act ? g : 0) * ldx + 2 * t;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    constexpr int D = (N < 4) ? N : 4;
    uint4 wb[D][2];
    bf16 sb[D][2];
    #pragma unroll
    for (int i = 0; i < D; i++) {
        wb[i][0] = ldg_stream_v2(qp + (size_t)(2 * (warp * N + i)) * 32);
        wb[i][1] = ldg_stream_v2(qp + (size_t)(2 * (warp * N + i) + 1) * 32);
        sb[i][0] = sp[(warp * N + i) * 16 + g];
        sb[i][1] = sp[(warp * N + i) * 16 + g + 8];
    }
    #pragma unroll
    for (int i = 0; i < N; i++) {
        const uint4 w0 = wb[i % D][0], w1 = wb[i % D][1];
        const bf16 s0 = sb[i % D][0], s8 = sb[i % D][1];
        if (i + D < N) {
            wb[i % D][0] = ldg_stream_v2(qp + (size_t)(2 * (warp * N + i + D)) * 32);
            wb[i % D][1] = ldg_stream_v2(qp + (size_t)(2 * (warp * N + i + D) + 1) * 32);
            sb[i % D][0] = sp[(warp * N + i + D) * 16 + g];
            sb[i % D][1] = sp[(warp * N + i + D) * 16 + g + 8];
        }
        const __nv_bfloat162 sg = __bfloat162bfloat162(s0);
        const __nv_bfloat162 sg8 = __bfloat162bfloat162(s8);
        const uint32_t words[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            const int k0 = (warp * N + i) * 128 + j * 16;
            uint32_t a[4];
            dequant_w4_v2(words[j], a);
            #pragma unroll
            for (int qq = 0; qq < 4; qq++) {
                __nv_bfloat162 h = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a[qq]), (qq & 1) ? sg8 : sg);
                a[qq] = *reinterpret_cast<uint32_t*>(&h);
            }
            uint32_t b0 = act ? *reinterpret_cast<const uint32_t*>(xr + k0) : 0u;
            uint32_t b1 = act ? *reinterpret_cast<const uint32_t*>(xr + k0 + 8) : 0u;
            mma_bf16_v2(acc, a, b0, b1);
        }
    }
    __shared__ float red[NW][32][4];
    #pragma unroll
    for (int i = 0; i < 4; i++) red[warp][lane][i] = acc[i];
    __syncthreads();
    if (warp != 0) return;
    #pragma unroll
    for (int w = 1; w < NW; w++)
        #pragma unroll
        for (int i = 0; i < 4; i++) acc[i] += red[w][lane][i];
    const int n0 = 2 * t, n1 = n0 + 1;
    const int row0 = r * 16;
    if constexpr (GLU) {
        const int col = row0 / 2 + g;
        bf16* actb = reinterpret_cast<bf16*>(y);
        const float v0 = silu_v2(acc[0]) * acc[2];
        const float v1 = silu_v2(acc[1]) * acc[3];
        const bf16 o0 = __float2bfloat16(v0), o1 = __float2bfloat16(v1);
        const float v0n = __shfl_down_sync(0xffffffffu, v0, 4);
        const float v1n = __shfl_down_sync(0xffffffffu, v1, 4);
        const bf16 o0n = __float2bfloat16(v0n), o1n = __float2bfloat16(v1n);
        if (!ypk) {  // packed w2 consumer reads ypk only: skip the scattered bf16 act stores
            if (n0 < m) actb[(size_t)n0 * ldy + col] = o0;
            if (n1 < m) actb[(size_t)n1 * ldy + col] = o1;
        }
        if (ypk && (g & 1) == 0) {
            const int ks = col >> 4, half = (col >> 3) & 1, ttx = (col & 7) >> 1;
            uint32_t* xw = reinterpret_cast<uint32_t*>(ypk);
            if (n0 < m) xw[((size_t)ks * 32 + n0 * 4 + ttx) * 2 + half] = h2_from_bf16_pair_v2(o0, o0n);
            if (n1 < m) xw[((size_t)ks * 32 + n1 * 4 + ttx) * 2 + half] = h2_from_bf16_pair_v2(o1, o1n);
        }
    } else {
        if (n0 < m) { y[(size_t)n0 * ldy + row0 + g] = acc[0]; y[(size_t)n0 * ldy + row0 + g + 8] = acc[2]; }
        if (n1 < m) { y[(size_t)n1 * ldy + row0 + g] = acc[1]; y[(size_t)n1 * ldy + row0 + g + 8] = acc[3]; }
    }
}

// [gemv2] two 16-row tiles per block (NW warps per tile, same per-tile arithmetic and reduction
// order as gemv_q8_kernel<1> with nwarps=NW): the two tiles share one block (256 threads, 8 warps),
// which balances the 128-tile shapes over the SMs better than 128 x 4-warp blocks
template <int NW>
__global__ void __launch_bounds__(NW * 64) k_q8v_px2t(const uint4* __restrict__ q, const bf16* __restrict__ s, int K,
        const uint2* __restrict__ xpk, float* __restrict__ y, int ldy, int m, int tiles) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int half = warp / NW, wl = warp % NW;
    const int r = blockIdx.x * 2 + half;
    const bool ok = r < tiles;
    const int g = lane >> 2, t = lane & 3;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    if (ok) {
        const int groups = K >> 7;
        const int gb = wl * groups / NW, ge = (wl + 1) * groups / NW;
        const uint4* qp = q + (size_t)r * (K >> 5) * 32 + lane;
        const bf16* sp = s + (size_t)r * groups * 16;
        const bool act = g < m;
        if (gb < ge) {
            uint4 wa[4], wb[4];
            bf16 sa_g = __float2bfloat16(0.f), sa_8 = sa_g, sb_g = sa_g, sb_8 = sa_g;
            #pragma unroll
            for (int i = 0; i < 4; i++) wa[i] = ldg_stream_v2(qp + (size_t)(gb * 4 + i) * 32);
            sa_g = sp[gb * 16 + g]; sa_8 = sp[gb * 16 + g + 8];
            for (int gi = gb; gi < ge; gi++) {
                const bool hn = gi + 1 < ge;
                if (hn) {
                    #pragma unroll
                    for (int i = 0; i < 4; i++) wb[i] = ldg_stream_v2(qp + (size_t)((gi + 1) * 4 + i) * 32);
                    sb_g = sp[(gi + 1) * 16 + g]; sb_8 = sp[(gi + 1) * 16 + g + 8];
                }
                const float sg = __bfloat162float(sa_g), sg8 = __bfloat162float(sa_8);
                float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
                #pragma unroll
                for (int i = 0; i < 4; i++)
                    #pragma unroll
                    for (int st = 0; st < 2; st++) {
                        const int ks = gi * 8 + 2 * i + st;
                        const uint32_t w0 = (st ? wa[i].z : wa[i].x) ^ 0x80808080u, w1_ = (st ? wa[i].w : wa[i].y) ^ 0x80808080u;
                        const uint32_t a[4] = {q8_i2_v2(w0, 0x4240u), q8_i2_v2(w1_, 0x4240u), q8_i2_v2(w0, 0x4341u), q8_i2_v2(w1_, 0x4341u)};
                        float cc[4] = {0.f, 0.f, 0.f, 0.f};
                        uint32_t b0 = 0u, b1 = 0u;
                        if (act) { const uint2 b = xpk[(size_t)ks * 32 + lane]; b0 = b.x; b1 = b.y; }
                        mma_f16_v2(cc, a, b0, b1);
                        c0 += cc[0]; c1 += cc[1]; c2 += cc[2]; c3 += cc[3];
                    }
                acc[0] += c0 * sg; acc[1] += c1 * sg; acc[2] += c2 * sg8; acc[3] += c3 * sg8;
                if (hn) {
                    #pragma unroll
                    for (int i = 0; i < 4; i++) wa[i] = wb[i];
                    sa_g = sb_g; sa_8 = sb_8;
                }
            }
        }
    }
    __shared__ float red[2][NW][32][4];
    #pragma unroll
    for (int i = 0; i < 4; i++) red[half][wl][lane][i] = acc[i];
    __syncthreads();
    if (wl != 0) return;
    if (!ok) return;
    #pragma unroll
    for (int ww = 1; ww < NW; ww++)
        #pragma unroll
        for (int i = 0; i < 4; i++) acc[i] += red[half][ww][lane][i];
    const int row0 = r * 16;
    const int n0 = 2 * t, n1 = n0 + 1;
    if (n0 < m) { y[(size_t)n0 * ldy + row0 + g] = acc[0]; y[(size_t)n0 * ldy + row0 + g + 8] = acc[2]; }
    if (n1 < m) { y[(size_t)n1 * ldy + row0 + g] = acc[1]; y[(size_t)n1 * ldy + row0 + g + 8] = acc[3]; }
}

// ---------------- weights
struct W4 { int n = 0, k = 0; void* dq = nullptr; void* ds = nullptr; uint32_t* rq = nullptr; bf16* rs = nullptr; int bits = 4; };
struct Layer {
    int kind = 0;
    W4 in_proj, out_proj, qkvg, op, w13, w13g, w2;
    bf16 *conv_w = nullptr, *op_norm = nullptr, *ffn_norm = nullptr, *post_op = nullptr, *post_ffn = nullptr;
    bf16 *q_norm = nullptr, *k_norm = nullptr;
    bf16 *conv_state = nullptr, *kc = nullptr, *vc = nullptr;
    int maxseq = 0;
};

static bf16* load_bf16(SafeTensors& st, const std::string& nm) {
    const TensorInfo& t = st.get(nm);
    if (t.dtype != "BF16") { fprintf(stderr, "%s: dtype %s (BF16 expected)\n", nm.c_str(), t.dtype.c_str()); exit(1); }
    bf16* d; CK(cudaMalloc(&d, t.nbytes + 256)); CK(cudaMemcpy(d, t.data, t.nbytes, cudaMemcpyHostToDevice));
    return d;
}
static W4 repack_host(std::vector<int32_t>& pk, std::vector<uint16_t>& sc, int n, int k) {
    W4 w; w.n = n; w.k = k;
    CK(cudaMalloc(&w.dq, (size_t)n * k / 2 + 1024));
    CK(cudaMalloc(&w.ds, (size_t)n * (k / 128) * 2 + 1024));
    void *tp = nullptr, *ts = nullptr;
    CK(cudaMalloc(&tp, pk.size() * 4)); CK(cudaMalloc(&ts, sc.size() * 2));
    CK(cudaMemcpy(tp, pk.data(), pk.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ts, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice));
    g_repack((const int32_t*)tp, (const void*)ts, n, k, w.dq, w.ds);
    CK(cudaDeviceSynchronize());
    CK(cudaFree(tp)); CK(cudaFree(ts));
    CK(cudaMalloc(&w.rq, pk.size() * 4 + 256));
    CK(cudaMalloc(&w.rs, sc.size() * 2 + 256));
    CK(cudaMemcpy(w.rq, pk.data(), pk.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(w.rs, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice));
    return w;
}
static W4 load_w4(SafeTensors& st, const std::string& nm) {
    const TensorInfo& p = st.get(nm + ".weight_packed");
    const TensorInfo& s = st.get(nm + ".weight_scale");
    int n = (int)p.shape[0], k = (int)p.shape[1] * 8;
    std::vector<int32_t> pk((const int32_t*)p.data, (const int32_t*)p.data + p.nbytes / 4);
    std::vector<uint16_t> sc((const uint16_t*)s.data, (const uint16_t*)s.data + s.nbytes / 2);
    return repack_host(pk, sc, n, k);
}
// concat rows of several same-K W4 matrices into one (order given)
static W4 load_w4_concat(SafeTensors& st, const std::vector<std::string>& names) {
    int K = (int)st.get(names[0] + ".weight_packed").shape[1] * 8;
    std::vector<int32_t> pk; std::vector<uint16_t> sc;
    int rows = 0;
    for (auto& nm : names) {
        const TensorInfo& p = st.get(nm + ".weight_packed");
        const TensorInfo& s = st.get(nm + ".weight_scale");
        if ((int)p.shape[1] * 8 != K) { fprintf(stderr, "%s: K mismatch in concat\n", nm.c_str()); exit(1); }
        pk.insert(pk.end(), (const int32_t*)p.data, (const int32_t*)p.data + p.nbytes / 4);
        sc.insert(sc.end(), (const uint16_t*)s.data, (const uint16_t*)s.data + s.nbytes / 2);
        rows += (int)p.shape[0];
    }
    return repack_host(pk, sc, rows, K);
}

// w1/w3 -> GLU interleaved layout: per 16-row tile [gate 8][up 8] (what gemv_w4 glu=true expects)
static W4 load_w13_glu(SafeTensors& st, const std::string& nm1, const std::string& nm3) {
    const TensorInfo& p1 = st.get(nm1 + ".weight_packed");
    const TensorInfo& s1 = st.get(nm1 + ".weight_scale");
    const TensorInfo& p3 = st.get(nm3 + ".weight_packed");
    const TensorInfo& s3 = st.get(nm3 + ".weight_scale");
    int R = (int)p1.shape[0], W = (int)p1.shape[1], SW = (int)s1.shape[1];
    int K = W * 8;
    std::vector<int32_t> pk((size_t)2 * R * W);
    std::vector<uint16_t> sc((size_t)2 * R * SW);
    const int32_t* a = (const int32_t*)p1.data; const int32_t* b = (const int32_t*)p3.data;
    const uint16_t* sa = (const uint16_t*)s1.data; const uint16_t* sb = (const uint16_t*)s3.data;
    for (int blk = 0; blk < R / 8; blk++) {
        for (int r = 0; r < 8; r++) {
            int src = blk * 8 + r;
            int dstg = (blk * 16 + r), dstu = (blk * 16 + 8 + r);
            memcpy(&pk[(size_t)dstg * W], &a[(size_t)src * W], W * 4);
            memcpy(&pk[(size_t)dstu * W], &b[(size_t)src * W], W * 4);
            memcpy(&sc[(size_t)dstg * SW], &sa[(size_t)src * SW], SW * 2);
            memcpy(&sc[(size_t)dstu * SW], &sb[(size_t)src * SW], SW * 2);
        }
    }
    return repack_host(pk, sc, 2 * R, K);
}

struct Model {
    std::vector<Layer> L;
    bf16 *embed = nullptr, *final_norm = nullptr;
    W4 head;
};

static void load_model(Model& M, SafeTensors& st, int maxseq) {
    M.embed = load_bf16(st, "model.embed_tokens.weight");
    M.final_norm = load_bf16(st, "model.embedding_norm.weight");
    M.head = load_w4(st, "lm_head");
    M.L.resize(NLAYERS);
    for (int i = 0; i < NLAYERS; i++) {
        Layer& l = M.L[i];
        std::string b = "model.layers." + std::to_string(i) + ".";
        l.kind = LT[i];
        l.op_norm = load_bf16(st, b + "operator_norm.weight");
        l.ffn_norm = load_bf16(st, b + "ffn_norm.weight");
        l.post_op = load_bf16(st, b + "post_operator_norm.weight");
        l.post_ffn = load_bf16(st, b + "post_ffn_norm.weight");
        l.w13 = load_w4_concat(st, {b + "feed_forward.w1", b + "feed_forward.w3"});
        if (g_glu_s) l.w13g = load_w13_glu(st, b + "feed_forward.w1", b + "feed_forward.w3");
        l.w2 = load_w4(st, b + "feed_forward.w2");
        if (l.kind == 0) {
            l.in_proj = load_w4(st, b + "conv.in_proj");
            l.out_proj = load_w4(st, b + "conv.out_proj");
            l.conv_w = load_bf16(st, b + "conv.conv.weight");
            CK(cudaMalloc(&l.conv_state, HID * 6 * 2));
            CK(cudaMemset(l.conv_state, 0, HID * 6 * 2));
        } else {
            l.qkvg = load_w4_concat(st, {b + "self_attn.q_proj", b + "self_attn.k_proj",
                                         b + "self_attn.v_proj", b + "self_attn.gate_proj"});
            l.op = load_w4(st, b + "self_attn.o_proj");
            l.q_norm = load_bf16(st, b + "self_attn.q_norm.weight");
            l.k_norm = load_bf16(st, b + "self_attn.k_norm.weight");
            l.maxseq = (l.kind == 1) ? maxseq : 512;  // sliding ring 512: chunked prefill (T<=128) must not clobber window history
            size_t bytes = (size_t)l.maxseq * NKV * HD * 2;
            CK(cudaMalloc(&l.kc, bytes)); CK(cudaMalloc(&l.vc, bytes));
            CK(cudaMemset(l.kc, 0, bytes)); CK(cudaMemset(l.vc, 0, bytes));
        }
    }
}

struct Scratch {
    bf16 *h = nullptr, *x = nullptr, *g = nullptr, *act = nullptr, *q = nullptr, *attn = nullptr;
    float *fa = nullptr, *fc = nullptr, *fk = nullptr, *fv = nullptr, *fg = nullptr, *logits = nullptr;
    bf16 *ph = nullptr, *px = nullptr, *pz = nullptr, *pact = nullptr, *pq = nullptr;
    float *pfb = nullptr;
    __half *xpkx = nullptr, *xpkz = nullptr, *xpka = nullptr;  // [gemv2] packed fp16 x fragments
};
static void alloc_scratch(Scratch& S) {
    auto A = [](auto** p, size_t n) { CK(cudaMalloc(p, n * sizeof(**p) + 256)); };
    A(&S.h, HID); A(&S.x, HID); A(&S.g, HID); A(&S.act, INTER); A(&S.q, NHEADS * HD); A(&S.attn, HID);
    A(&S.fa, W13_N); A(&S.fc, HID); A(&S.fk, NKV * HD); A(&S.fv, NKV * HD); A(&S.fg, 16); A(&S.logits, VOCAB);
    A(&S.ph, 256 * HID); A(&S.px, 256 * HID); A(&S.pz, 256 * HID); A(&S.pact, 256 * INTER); A(&S.pq, 256 * NHEADS * HD);
    A(&S.pfb, 256 * W13_N);
    A(&S.xpkx, 8 * HID); A(&S.xpkz, 8 * HID); A(&S.xpka, 8 * INTER);  // [gemv2] 16*K bytes each (T <= 8)
}

static int g_mode = 0;  // 0 normal, 1 skip gemvs, 2 skip small kernels
static int g_prof = 0, g_nev = 0, g_noargmax = 0;
static cudaEvent_t g_ev[512];
static const char* g_lbl[256];
static inline void pr_b(const char* nm, cudaStream_t st) {
    if (!g_prof) return;
    g_lbl[g_nev >> 1] = nm;
    cudaEventRecord(g_ev[g_nev], st);
    g_nev++;
}
static inline void pr_e(cudaStream_t st) { if (g_prof) { cudaEventRecord(g_ev[g_nev], st); g_nev++; } }
static int g_use_glu = 0, g_use_skinny = 0, g_use_own = 0, g_bf16head = 0;
// [gemv2] verify GEMV fast-path bits (default 15, GV2 env overrides): 1 = packed-fp16-x Q8 GEMV for
// qkvg/in_proj/out_proj/op (T <= 8), 2 = custom W4 GLU w13g kernel, 4 = custom W4 head kernel,
// 8 = packed-fp16-x Q8 GEMV for w2 (producer = custom w13g kernel).
static int g_gv2 = -1;
static inline int gv2() { if (g_gv2 < 0) { const char* e = getenv("GV2"); g_gv2 = e ? atoi(e) : 15; } return g_gv2; }
static bf16* g_cap = nullptr;
static int g_cap_mode = 0, g_cap_idx = 0;
static float* g_capf = nullptr;
static bf16* g_capattn = nullptr;
static int g_cap_layer = 2;
static void cap_take(cudaStream_t st, const bf16* src) {
    if (g_cap && g_cap_mode) { cudaStreamSynchronize(st); cudaMemcpy(g_cap + (size_t)g_cap_idx * HID, src, HID * 2, cudaMemcpyDeviceToHost); g_cap_idx++; }
}
static void own_gemv_p(const uint32_t* rq, const bf16* rs, const bf16* x, float* y, int n, int k, cudaStream_t st);
static int g_gemm_max = 0;
static inline void gemv_call(const W4& w, const void* x, float* y, int n, int k, cudaStream_t st) {
    if (g_use_own) { own_gemv_p(w.rq, w.rs, (const bf16*)x, y, n, k, st); return; }
    if (g_gemm_max && n <= g_gemm_max && g_gemm_s) { g_gemm_s(w.dq, w.ds, n, k, x, y, 1, (void*)st); return; }
    if (g_use_skinny && g_skinny) { if (g_skinny(w.dq, w.ds, n, k, x, y, 1, 0)) return; }
    g_gemv_s(w.dq, w.ds, n, k, x, y, 1, (void*)st);
}
static void step_f(Model& M, Scratch& S, float* invf_full, float* invf_slide, int* seq, int* posd,
                   cudaStream_t st, int smFull) {
#define PB(nm) pr_b(nm, st)
#define PE() pr_e(st)
    if (g_mode != 2) { PB("embed"); k_embed_norm<<<1, 256, 0, st>>>(M.embed, seq, posd, M.L[0].op_norm, EPS, S.h, S.x); PE(); if (g_cap_mode == 1) cap_take(st, S.x); }
    for (int i = 0; i < NLAYERS; i++) {
        Layer& l = M.L[i];
        if (g_tap_on) {
            int tk = -1; for (int z = 0; z < 5; z++) if (g_dfl_taps[z] == i) tk = z;
            if (tk >= 0) k_feat_cap1<<<8, 256, 0, st>>>(S.h, g_feat, posd, tk);
        }
        if (l.kind == 0) {
            if (g_mode != 1) { PB("in_proj"); gemv_call(l.in_proj, S.x, S.fa, 6144, HID, st); PE(); }
            if (g_mode != 2) { PB("conv_step"); k_conv_step<<<8, 256, 0, st>>>(S.fa, l.conv_state, l.conv_w, HID, S.g); PE(); }
            if (g_mode != 1) { PB("out_proj"); gemv_call(l.out_proj, S.g, S.fc, HID, HID, st); PE(); }
        } else {
            if (g_mode != 1) { PB("qkvg"); gemv_call(l.qkvg, S.x, S.fa, QKVG_N, HID, st); PE(); }
            if (g_cap_mode == 1 && i == g_cap_layer && g_capf) { cudaStreamSynchronize(st); cudaMemcpy(g_capf, S.fa, QKVG_N * 4, cudaMemcpyDeviceToHost); }
            float* invf = (l.kind == 1) ? invf_full : invf_slide;
            int sm = (l.kind == 2) ? SWA : smFull;
            if (g_mode != 2 && g_mode != 3) { PB("attn_fused"); k_attn_fused<<<NHEADS, 1024, 5 * sm * 4, st>>>(S.fa, S.fa + 2048, S.fa + 2560, l.q_norm, l.k_norm, invf, l.kind, posd, S.fa + 3072, S.attn, l.kc, l.vc, l.maxseq); PE(); }
            if (g_cap_mode == 1 && i == g_cap_layer && g_capattn) { cudaStreamSynchronize(st); cudaMemcpy(g_capattn, S.attn, HID * 2, cudaMemcpyDeviceToHost); }
            if (g_mode != 1) { PB("o_proj"); gemv_call(l.op, S.attn, S.fc, HID, NHEADS * HD, st); PE(); }
        }
        if (g_mode != 2) { PB("post_op"); k_post<<<1, 512, 0, st>>>(S.h, S.fc, l.post_op, l.ffn_norm, EPS, S.x); PE(); if (g_cap_mode == 1) cap_take(st, S.x); }
        if (g_use_glu && g_glu_s) {
            if (g_mode != 1) { PB("w13g"); g_glu_s(l.w13g.dq, l.w13g.ds, W13_N, HID, S.x, (float*)S.act, 1, 1, (void*)st); PE(); }
        } else {
            if (g_mode != 1) { PB("w13"); gemv_call(l.w13, S.x, S.fa, W13_N, HID, st); PE(); }
            if (g_mode != 2) { PB("silu"); k_silu_mul<<<(INTER + 255) / 256, 256, 0, st>>>(S.fa, S.fa + INTER, INTER, S.act); PE(); }
        }
        if (g_mode != 1) { PB("w2"); gemv_call(l.w2, S.act, S.fc, HID, INTER, st); PE(); }
        const bf16* nextw = (i + 1 < NLAYERS) ? M.L[i + 1].op_norm : M.final_norm;
        if (g_mode != 2) { PB("post_ffn"); k_post<<<1, 512, 0, st>>>(S.h, S.fc, l.post_ffn, nextw, EPS, S.x); PE(); if (g_cap_mode == 1) cap_take(st, S.x); }
    }
    if (g_mode != 1) { PB("head"); if (g_bf16head) k_bf16gemv<<<VOCAB / 8, 256, 0, st>>>(M.embed, S.x, S.logits, VOCAB, HID); else gemv_call(M.head, S.x, S.logits, VOCAB, HID, st); PE(); }
    if (g_mode != 2 && !g_noargmax) { PB("argmax"); k_argmax_seq<<<1, 1024, 0, st>>>(S.logits, VOCAB, seq, posd); PE(); }
#undef PB
#undef PE
}

static int g_pref = 0, g_pref_ch = 256;
static int g_gemv16 = 0;
static inline void mm16(const W4& w, const void* x, float* y, int n, int k, int T, cudaStream_t st) {
    if (T <= 8 && (gv2() & 4) && w.bits == 4 && n == VOCAB && k == HID) {
        k_w4v<4, 4, 6, false><<<VOCAB / 16, 128, 0, st>>>((const uint4*)w.dq, (const bf16*)w.ds, (const bf16*)x, k, y, n, T, nullptr);
        return;
    }
    if (g_gemv16) g_gemv_s(w.dq, w.ds, n, k, x, y, T, (void*)st);
    else g_gemm_s(w.dq, w.ds, n, k, x, y, T, (void*)st);
}
static int g_pprof = 0, g_pn = 0;
static cudaEvent_t g_pev[32768];
static const char* g_plbl[16384];
#define PPB(nm) do { if (g_pprof) { g_plbl[g_pn] = nm; cudaEventRecord(g_pev[2 * g_pn], st); } } while (0)
#define PPE() do { if (g_pprof) { cudaEventRecord(g_pev[2 * g_pn + 1], st); g_pn++; } } while (0)
static void pref_chunk(Model& M, Scratch& S, float* invf_full, float* invf_slide, int* seqd, const int* p0d, int T, cudaStream_t st) {
    const int gv = gv2();
    const bool px8 = (T <= 8) && (gv & 1);   // packed-fp16-x Q8 GEMV for qkvg/in_proj/out_proj/op
    PPB("embed");
    k_embed_norm_batch<<<T, 256, 0, st>>>(M.embed, seqd, p0d, M.L[0].op_norm, EPS, S.ph, S.px, px8 ? S.xpkx : nullptr);
    PPE();
    if (g_cap_mode == 2) cap_take(st, S.px + (size_t)(T - 1) * HID);
    for (int i = 0; i < NLAYERS; i++) {
        Layer& l = M.L[i];
        if (g_tap_on && i == 0) {  // i>0 taps are folded into the previous layer's post_ffn kernel
            int tk = -1; for (int z = 0; z < 5; z++) if (g_dfl_taps[z] == i) tk = z;
            if (tk >= 0) k_feat_capb<<<T, 256, 0, st>>>(S.ph, T, p0d, tk, g_feat);
        }
        if (l.kind == 0) {
            PPB("gemm_inproj");
            if (px8 && l.in_proj.bits == 8)
                k_q8v_px2t<4><<<(l.in_proj.n / 16 + 1) / 2, 256, 0, st>>>((const uint4*)l.in_proj.dq, (const bf16*)l.in_proj.ds, l.in_proj.k, (const uint2*)S.xpkx, S.pfb, 3 * HID, T, l.in_proj.n / 16);
            else
                mm16(l.in_proj, S.px, S.pfb, 3 * HID, HID, T, st);
            PPE();
            PPB("conv");
            {
                bf16* gl = (g_gflog && T <= 16) ? g_gflog + (size_t)i * 16 * HID : nullptr;
                if (getenv("OLDCONV")) {
                    k_conv_prefill<<<8, 256, 0, st>>>(S.pfb, l.conv_state, l.conv_w, T, S.pz, gl, px8 ? S.xpkz : nullptr);
                } else if (T <= 8 && !getenv("NOCONVSMALL")) {
                    k_conv_small<<<8, 256, 0, st>>>(S.pfb, l.conv_state, l.conv_w, T, S.pz, gl, px8 ? S.xpkz : nullptr);
                } else {
                    k_conv_par<<<dim3(8, T), 256, 0, st>>>(S.pfb, l.conv_state, l.conv_w, T, S.pz, gl, px8 ? S.xpkz : nullptr);
                    k_conv_state<<<8, 256, 0, st>>>(S.pfb, l.conv_state, T);
                }
            }
            PPE();
            PPB("gemm_outproj");
            if (px8 && l.out_proj.bits == 8)
                k_q8v_px2t<4><<<(l.out_proj.n / 16 + 1) / 2, 256, 0, st>>>((const uint4*)l.out_proj.dq, (const bf16*)l.out_proj.ds, l.out_proj.k, (const uint2*)S.xpkz, S.pfb, HID, T, l.out_proj.n / 16);
            else
                mm16(l.out_proj, S.pz, S.pfb, HID, HID, T, st);
            PPE();
        } else {
            PPB("gemm_qkvg");
            if (px8 && l.qkvg.bits == 8)
                k_q8v_px2t<4><<<(l.qkvg.n / 16 + 1) / 2, 256, 0, st>>>((const uint4*)l.qkvg.dq, (const bf16*)l.qkvg.ds, l.qkvg.k, (const uint2*)S.xpkx, S.pfb, QKVG_N, T, l.qkvg.n / 16);
            else
                mm16(l.qkvg, S.px, S.pfb, QKVG_N, HID, T, st);
            PPE();
            if (g_cap_mode == 2 && i == g_cap_layer && g_capf) { cudaStreamSynchronize(st); cudaMemcpy(g_capf, S.pfb + (size_t)(T - 1) * QKVG_N, QKVG_N * 4, cudaMemcpyDeviceToHost); }
            float* invf = (l.kind == 1) ? invf_full : invf_slide;
            bool fuse_attn = (T <= 8) && !getenv("OLDATTN") && !getenv("NOFUSEATTN");
            if (!fuse_attn) {
                PPB("prep");
                k_attn_prep_batch<<<dim3(20, T), 128, 0, st>>>(S.pfb, l.q_norm, l.k_norm, invf, l.kind, p0d, l.kc, l.vc, S.pq, l.maxseq);
                PPE();
            }
            PPB("attn");
            if (getenv("OLDATTN"))
                k_attn_batch_q<<<dim3(NHEADS, (T + 15) / 16), 256, 0, st>>>(S.pq, S.pfb, l.kind, p0d, T, l.kc, l.vc, S.pz, l.maxseq);
            else if (!getenv("NOFUSEATTN") && T <= 8) {
                if (getenv("LDOLDATTN")) {
                    k_attn_mma<true><<<dim3(NHEADS, 1), 256, 0, st>>>(S.pq, S.pfb, l.kind, p0d, T, l.kc, l.vc, S.pz, l.maxseq, l.q_norm, l.k_norm, invf, px8 ? S.xpkz : nullptr);
                } else if (l.kind == 2) {
                    k_attn_small<2><<<dim3(NHEADS, 1), 256, 0, st>>>(S.pq, S.pfb, l.kind, p0d, T, l.kc, l.vc, S.pz, l.maxseq, l.q_norm, l.k_norm, invf, px8 ? S.xpkz : nullptr);
                } else {
                    k_attn_small<1><<<dim3(NHEADS, 1), 256, 0, st>>>(S.pq, S.pfb, l.kind, p0d, T, l.kc, l.vc, S.pz, l.maxseq, l.q_norm, l.k_norm, invf, px8 ? S.xpkz : nullptr);
                }
            }
            else
                k_attn_mma<false><<<dim3(NHEADS, (T + 15) / 16), 256, 0, st>>>(S.pq, S.pfb, l.kind, p0d, T, l.kc, l.vc, S.pz, l.maxseq, l.q_norm, l.k_norm, invf, px8 ? S.xpkz : nullptr);
            PPE();
            if (g_cap_mode == 2 && i == g_cap_layer && g_capattn) { cudaStreamSynchronize(st); cudaMemcpy(g_capattn, S.pz + (size_t)(T - 1) * HID, HID * 2, cudaMemcpyDeviceToHost); }
            PPB("gemm_op");
            if (px8 && l.op.bits == 8)
                k_q8v_px2t<4><<<(l.op.n / 16 + 1) / 2, 256, 0, st>>>((const uint4*)l.op.dq, (const bf16*)l.op.ds, l.op.k, (const uint2*)S.xpkz, S.pfb, HID, T, l.op.n / 16);
            else
                mm16(l.op, S.pz, S.pfb, HID, HID, T, st);
            PPE();
        }
        PPB("post");
        k_post_batch<<<T, 512, 0, st>>>(S.ph, S.pfb, l.post_op, l.ffn_norm, EPS, S.px, px8 ? S.xpkx : nullptr);
        PPE();
        if (g_cap_mode == 2) cap_take(st, S.px + (size_t)(T - 1) * HID);
        PPB("gemm_w13");
        const bool ld_fuseglu = (g_use_glu && g_glu_s && T <= 8);
        const bool w13cust = ld_fuseglu && (gv & 2) && l.w13g.bits == 4 && l.w13g.n == W13_N && l.w13g.k == HID;
        const bool w13pack = w13cust && (T <= 8) && (gv & 8) && l.w2.bits == 8;
        if (w13cust)
            k_w4v<4, 4, 12, true><<<W13_N / 16, 128, 0, st>>>((const uint4*)l.w13g.dq, (const bf16*)l.w13g.ds, S.px, HID, (float*)S.pact, INTER, T, w13pack ? S.xpka : nullptr);
        else if (ld_fuseglu) g_glu_s(l.w13g.dq, l.w13g.ds, W13_N, HID, S.px, (float*)S.pact, T, 1, (void*)st);
        else if (g_use_glu) mm16(l.w13g, S.px, S.pfb, W13_N, HID, T, st);
        else mm16(l.w13, S.px, S.pfb, W13_N, HID, T, st);
        PPE();
        if (!ld_fuseglu) {
            PPB("glu");
            if (g_use_glu) k_glu_batch<<<(T * INTER + 255) / 256, 256, 0, st>>>(S.pfb, S.pact, T);
            else k_silu_batch<<<(T * INTER + 255) / 256, 256, 0, st>>>(S.pfb, S.pact, T);
            PPE();
        }
        PPB("gemm_w2");
        if (w13pack && l.w2.bits == 8)
            k_q8v_px2t<4><<<(l.w2.n / 16 + 1) / 2, 256, 0, st>>>((const uint4*)l.w2.dq, (const bf16*)l.w2.ds, l.w2.k, (const uint2*)S.xpka, S.pfb, HID, T, l.w2.n / 16);
        else
            mm16(l.w2, S.pact, S.pfb, HID, INTER, T, st);
        PPE();
        const bf16* nextw = (i + 1 < NLAYERS) ? M.L[i + 1].op_norm : M.final_norm;
        PPB("post");
        int tapn = -1;
        if (g_tap_on && i + 1 < NLAYERS) {
            for (int z = 0; z < 5; z++) if (g_dfl_taps[z] == i + 1) tapn = z;
        }
        k_post_batch<<<T, 512, 0, st>>>(S.ph, S.pfb, l.post_ffn, nextw, EPS, S.px, px8 ? S.xpkx : nullptr,
                                        tapn >= 0 ? g_feat : nullptr, p0d, tapn, 5);
        PPE();
        if (g_cap_mode == 2) cap_take(st, S.px + (size_t)(T - 1) * HID);
    }
}
static void pref_prompt(Model& M, Scratch& S, float* invf_full, float* invf_slide, int* seqd, int ntok, cudaStream_t st) {
    int CH = g_pref_ch;
    for (int p0 = 0; p0 < ntok; p0 += CH) {
        int T = ntok - p0; if (T > CH) T = CH;
        int p0c = p0;
        CK(cudaMemcpy(g_p0d, &p0c, 4, cudaMemcpyHostToDevice));
        pref_chunk(M, S, invf_full, invf_slide, seqd, g_p0d, T, st);
    }
}

// ================= DFlash2 drafter (LFM3-1.7B dims) =================
static const int DFL_L = 5, DFL_BLK = 16, DFL_DG = 16, DFL_ND = 6144, DFL_MASK = 124893;
static const int DFL_GRP = 16, DFL_NG = HID / DFL_GRP;
static float* g_invf_dfl = nullptr;

struct DflLayer {
    W4 wq, wk, wv, wo, w13, w2, akp, fkp;
    bf16 *q_norm = nullptr, *k_norm = nullptr, *in_norm = nullptr, *post_norm = nullptr;
    bf16 *attn_base = nullptr, *ffn_base = nullptr;
};
struct Drafter {
    W4 fc;
    W4 sel_hidden;
    float *selgate = nullptr;
    const uint16_t *predCB = nullptr, *succCB = nullptr;  // host bf16 codebooks [128000][256]
    bf16 *fc_b = nullptr;
    struct { bf16 *wq, *wk, *wv, *wo, *w13, *w2, *akp, *fkp; } bL[DFL_L];
    bf16 *sel_b = nullptr;
    bf16 *hidden_norm = nullptr, *out_norm = nullptr;
    DflLayer L[DFL_L];
    int ctxcap = 0;
    bf16 *kctx = nullptr, *vctx = nullptr;
    bf16 *xb = nullptr, *xn = nullptr, *cur = nullptr, *ob = nullptr, *qb = nullptr, *kb = nullptr, *vb = nullptr;
    bf16 *act = nullptr, *hout = nullptr;
    float *fbig = nullptr, *fq = nullptr, *fk = nullptr, *fv = nullptr, *fout = nullptr, *dynf = nullptr;
    float *logits = nullptr;
    int *ids = nullptr, *argm = nullptr, *pos0d = nullptr;
    float *e_fc = nullptr; bf16 *e_inp = nullptr; float *e_fk = nullptr, *e_fv = nullptr;
};

static void dfl_load(Drafter& D, SafeTensors& st, int ctxcap) {
    D.ctxcap = ctxcap;
    D.fc = load_w4(st, "fc");
    D.sel_hidden = load_w4(st, "candidate_selector.hidden_projection");
    D.hidden_norm = load_bf16(st, "hidden_norm.weight");
    D.out_norm = load_bf16(st, "norm.weight");
    for (int i = 0; i < DFL_L; i++) {
        DflLayer& L = D.L[i];
        std::string b = "layers." + std::to_string(i) + ".";
        L.wq = load_w4(st, b + "self_attn.q_proj");
        L.wk = load_w4(st, b + "self_attn.k_proj");
        L.wv = load_w4(st, b + "self_attn.v_proj");
        L.wo = load_w4(st, b + "self_attn.out_proj");
        L.w13 = load_w4_concat(st, {b + "mlp.w1", b + "mlp.w3"});
        L.w2 = load_w4(st, b + "mlp.w2");
        L.akp = load_w4(st, b + "attention_conv.kernel_projection");
        L.fkp = load_w4(st, b + "mlp_conv.kernel_projection");
        L.q_norm = load_bf16(st, b + "self_attn.q_layernorm.weight");
        L.k_norm = load_bf16(st, b + "self_attn.k_layernorm.weight");
        L.in_norm = load_bf16(st, b + "input_layernorm.weight");
        L.post_norm = load_bf16(st, b + "post_attention_layernorm.weight");
        L.attn_base = load_bf16(st, b + "attention_conv.base_kernel");
        L.ffn_base = load_bf16(st, b + "mlp_conv.base_kernel");
    }
}
static void dfl_alloc(Drafter& D) {
    auto A = [](auto** p, size_t n) { CK(cudaMalloc(p, n * sizeof(**p) + 256)); };
    A(&D.xb, 16 * HID); A(&D.xn, 16 * HID); A(&D.cur, 16 * HID); A(&D.ob, 16 * HID);
    A(&D.qb, 16 * HID); A(&D.kb, 16 * 512); A(&D.vb, 16 * 512);
    A(&D.act, 16 * DFL_ND); A(&D.hout, 16 * HID);
    A(&D.fbig, 16 * 2 * DFL_ND); A(&D.fq, 16 * HID); A(&D.fk, 16 * 512); A(&D.fv, 16 * 512);
    A(&D.fout, 16 * HID); A(&D.dynf, 16 * 512);
    A(&D.logits, (size_t)16 * VOCAB);
    A(&D.selgate, 16 * 256);
    CK(cudaMalloc(&D.ids, 16 * 4)); CK(cudaMalloc(&D.argm, 16 * 4)); CK(cudaMalloc(&D.pos0d, 4));
    A(&D.kctx, (size_t)DFL_L * D.ctxcap * 512); A(&D.vctx, (size_t)DFL_L * D.ctxcap * 512);
    A(&D.e_fc, (size_t)D.ctxcap * HID); A(&D.e_inp, (size_t)D.ctxcap * HID);
    A(&D.e_fk, (size_t)D.ctxcap * 512); A(&D.e_fv, (size_t)D.ctxcap * 512);
}

__global__ void k_rms_rows_f(const float* x, int ldx, const bf16* w, float eps, int T, bf16* out) {
    __shared__ float ws[8];
    int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float s = 0;
    for (int i = tid; i < HID; i += 256) { float v = x[(size_t)t * ldx + i]; s += v * v; }
    s = warp_sum(s);
    if (lane == 0) ws[warp] = s;
    __syncthreads();
    float tot = 0; for (int q = 0; q < 8; q++) tot += ws[q];
    float r = rsqrtf(tot / (float)HID + eps);
    for (int i = tid; i < HID; i += 256) out[(size_t)t * HID + i] = f2b(x[(size_t)t * ldx + i] * r * b2f(w[i]));
}
__global__ void k_rms_rows_b(const bf16* x, const bf16* w, float eps, int T, bf16* out) {
    __shared__ float ws[8];
    int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float s = 0;
    for (int i = tid; i < HID; i += 256) { float v = b2f(x[(size_t)t * HID + i]); s += v * v; }
    s = warp_sum(s);
    if (lane == 0) ws[warp] = s;
    __syncthreads();
    float tot = 0; for (int q = 0; q < 8; q++) tot += ws[q];
    float r = rsqrtf(tot / (float)HID + eps);
    for (int i = tid; i < HID; i += 256) out[(size_t)t * HID + i] = f2b(b2f(x[(size_t)t * HID + i]) * r * b2f(w[i]));
}
__global__ void k_f2b_rows(const float* x, bf16* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f2b(x[i]);
}
__global__ void k_dfl_embed(const bf16* table, const int* ids, bf16* out) {
    int t = blockIdx.x;
    for (int j = threadIdx.x; j < HID; j += blockDim.x) out[(size_t)t * HID + j] = table[(size_t)ids[t] * HID + j];
}
// grid (4, T) blocks 128: encoder K/V store (norm+rope of k, raw v)
__global__ void k_dfl_enc_kv(const float* fk, const float* fv, const bf16* kn, const float* inv, int p0, int T,
                             bf16* kctx, bf16* vctx) {
    int kvh = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    int p = p0 + t;
    __shared__ float red[4];
    __shared__ float ks[128];
    float kt = b2f(f2b(fk[(size_t)t * 512 + kvh * 128 + tid]));
    float sq = warp_sum(kt * kt);
    if ((tid & 31) == 0) red[tid >> 5] = sq;
    __syncthreads();
    float r = rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.0f + EPS);
    ks[tid] = b2f(f2b(kt * r * b2f(kn[tid])));
    vctx[(size_t)p * 512 + kvh * 128 + tid] = f2b(fv[(size_t)t * 512 + kvh * 128 + tid]);
    __syncthreads();
    if (tid < 64) {
        int r32 = (d_dfl_rope32 && tid >= 32);
        float c = r32 ? 1.f : cosf((float)p * inv[tid]), s2 = r32 ? 0.f : sinf((float)p * inv[tid]);
        float x0 = ks[tid], x1 = ks[tid + 64];
        float b0 = b2f(f2b(x0 * c - x1 * s2)), b1 = b2f(f2b(x1 * c + x0 * s2));
        kctx[(size_t)p * 512 + kvh * 128 + tid] = f2b(b0);
        kctx[(size_t)p * 512 + kvh * 128 + tid + 64] = f2b(b1);
    }
}
// grid (20, T) blocks 128: block q/k norm+rope, v cast
__global__ void k_dfl_prep(const float* fq, const float* fk, const float* fv, const bf16* qn, const bf16* kn,
                           const float* inv, const int* p0d, bf16* qb, bf16* kb, bf16* vb) {
    int b = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    int pos = *p0d + t;
    __shared__ float red[4];
    __shared__ float qks[128];
    if (b < 16) {
        int h = b;
        float qt = b2f(f2b(fq[(size_t)t * HID + h * 128 + tid]));
        float sq = warp_sum(qt * qt);
        if ((tid & 31) == 0) red[tid >> 5] = sq;
        __syncthreads();
        float rq = rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.0f + EPS);
        qks[tid] = b2f(f2b(qt * rq * b2f(qn[tid])));
        __syncthreads();
        if (tid < 64) {
            int r32 = (d_dfl_rope32 && tid >= 32);
            float c = r32 ? 1.f : cosf((float)pos * inv[tid]), s2 = r32 ? 0.f : sinf((float)pos * inv[tid]);
            float x0 = qks[tid], x1 = qks[tid + 64];
            float a0 = b2f(f2b(x0 * c - x1 * s2)), a1 = b2f(f2b(x1 * c + x0 * s2));
            qb[(size_t)t * HID + h * 128 + tid] = f2b(a0);
            qb[(size_t)t * HID + h * 128 + tid + 64] = f2b(a1);
        }
    } else {
        int kvh = b - 16;
        float kt = b2f(f2b(fk[(size_t)t * 512 + kvh * 128 + tid]));
        float sq = warp_sum(kt * kt);
        if ((tid & 31) == 0) red[tid >> 5] = sq;
        __syncthreads();
        float rk = rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.0f + EPS);
        qks[tid] = b2f(f2b(kt * rk * b2f(kn[tid])));
        vb[(size_t)t * 512 + kvh * 128 + tid] = f2b(fv[(size_t)t * 512 + kvh * 128 + tid]);
        __syncthreads();
        if (tid < 64) {
            int r32 = (d_dfl_rope32 && tid >= 32);
            float c = r32 ? 1.f : cosf((float)pos * inv[tid]), s2 = r32 ? 0.f : sinf((float)pos * inv[tid]);
            float k0 = qks[tid], k1 = qks[tid + 64];
            float b0 = b2f(f2b(k0 * c - k1 * s2)), b1 = b2f(f2b(k1 * c + k0 * s2));
            kb[(size_t)t * 512 + kvh * 128 + tid] = f2b(b0);
            kb[(size_t)t * 512 + kvh * 128 + tid + 64] = f2b(b1);
        }
    }
}
// block-level dynamic conv (in-place): side 0 = in-conv, side 1 = out-conv; grid 8 blocks 256
__global__ void k_dfl_conv(bf16* x, const float* dyn, const bf16* base, int T, int side) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= HID) return;
    int g = ch / DFL_GRP;
    float b0 = b2f(base[d_dfl_baseswap ? (0 * 2 + side) * HID + ch : (side * 2 + 0) * HID + ch]);
    float b1 = b2f(base[d_dfl_baseswap ? (1 * 2 + side) * HID + ch : (side * 2 + 1) * HID + ch]);
    float prev = 0.f;
    for (int t = 0; t < T; t++) {
        float xc = b2f(x[(size_t)t * HID + ch]);
        float w0 = b0 + dyn[(size_t)t * 512 + side * 256 + g];
        float w1 = b1 + dyn[(size_t)t * 512 + side * 256 + 128 + g];
        float acc = w0 * xc;
        if (t > 0) acc += w1 * prev;
        prev = xc;
        x[(size_t)t * HID + ch] = f2b(acc);
    }
}
__global__ void k_dfl_add(bf16* a, const bf16* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = f2b(b2f(a[i]) + b2f(b[i]));
}
__global__ void k_dfl_silu2(const float* gu, bf16* act, int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * DFL_ND) return;
    int t = i / DFL_ND, j = i - t * DFL_ND;
    const float* row = gu + (size_t)t * (2 * DFL_ND);
    float g = row[j], u = row[DFL_ND + j];
    act[i] = f2b((g / (1.0f + __expf(-g))) * u);
}
// Split-block argmax: S=8 blocks of 128 threads per row; each thread owns the same "old thread"
// id told = bx*128+tid and scans i = told, told+1024, ... (ascending) with strict > comparison, so
// the local winner is bitwise identical to the 1024-thread kernel. Partials (val, idx, told) are
// merged by the last-arriving block with the same tie rule (higher value, then lower told id);
// g_ams_pc is reset by the last block so no per-call init is needed. Bitwise identical to the old
// kernel including exact ties.
__device__ float g_ams_pv[16 * 8];
__device__ int g_ams_pi[16 * 8], g_ams_pt[16 * 8], g_ams_pc[16];
__global__ void k_argmax_rows(const float* __restrict__ x, int n, int T, int* __restrict__ out) {
    constexpr int S = 8, BD = 128;
    int row = blockIdx.x / S, bx = blockIdx.x % S;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int told = bx * BD + tid;
    const float* xr = x + (size_t)row * n;
    float best = -1e30f; int bi = 0;
    for (int i = told; i < n; i += 1024) { float v = xr[i]; if (v > best) { best = v; bi = i; } }
    __shared__ float sv[BD / 32]; __shared__ int si[BD / 32];
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best, o);
        int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (ov > best) { best = ov; bi = oi; }
    }
    if (lane == 0) { sv[warp] = best; si[warp] = bi; }
    __syncthreads();
    __shared__ int islast;
    if (tid == 0) {
        float bv = sv[0]; int bix = si[0];
        for (int q = 1; q < BD / 32; q++) if (sv[q] > bv) { bv = sv[q]; bix = si[q]; }
        g_ams_pv[row * S + bx] = bv; g_ams_pi[row * S + bx] = bix; g_ams_pt[row * S + bx] = bix & 1023;
        __threadfence();
        int old = atomicAdd(&g_ams_pc[row], 1);
        islast = (old == S - 1);
    }
    __syncthreads();
    if (islast && tid == 0) {
        float bv = -1e30f; int bix = 0, bt = 0x7fffffff;
        for (int b = 0; b < S; b++) {
            float v = ((volatile float*)g_ams_pv)[row * S + b];
            int ti = ((volatile int*)g_ams_pt)[row * S + b];
            if (v > bv || (v == bv && ti < bt)) {
                bv = v; bix = ((volatile int*)g_ams_pi)[row * S + b]; bt = ti;
            }
        }
        out[row] = bix;
        g_ams_pc[row] = 0;
    }
}
// small bf16 GEMM: O[16][N] = X[16][K] @ W[N][K]^T via m16n8k16 (warp per 8-col n-tile)
__global__ void k_bf16_gemm16(const bf16* __restrict__ X, const bf16* __restrict__ W, float* __restrict__ O, int N, int K) {
    int n0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 8;
    if (n0 >= N) return;
    int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < K; k += 16) {
        uint32_t a[4];
        a[0] = *(const uint32_t*)(X + g * K + k + 2 * t);
        a[1] = *(const uint32_t*)(X + (g + 8) * K + k + 2 * t);
        a[2] = *(const uint32_t*)(X + g * K + k + 8 + 2 * t);
        a[3] = *(const uint32_t*)(X + (g + 8) * K + k + 8 + 2 * t);
        const bf16* wr = W + (size_t)(n0 + g) * K + k + 2 * t;
        uint32_t b0 = *(const uint32_t*)wr;
        uint32_t b1 = *(const uint32_t*)(wr + 8);
        mma_bf16_f(acc, a, b0, b1);
    }
    O[g * N + n0 + 2 * t] = acc[0];
    O[g * N + n0 + 2 * t + 1] = acc[1];
    O[(g + 8) * N + n0 + 2 * t] = acc[2];
    O[(g + 8) * N + n0 + 2 * t + 1] = acc[3];
}
static void g16(const bf16* X, const bf16* W, float* O, int N, int K, cudaStream_t st) {
    k_bf16_gemm16<<<(N + 31) / 32, 128, 0, st>>>(X, W, O, N, K);
}
static int g_dfl_bf16 = 0;
static bf16* g_layercap = nullptr;   // [5][16][HID] optional per-layer residual capture
// drafter attention: non-causal over context [0..nctx) + block [nctx..nctx+T); grid 16 blocks (one per head), 256 threads
__global__ void k_dfl_attn(const bf16* qb, const bf16* kb, const bf16* vb, const bf16* kctx, const bf16* vctx,
                           const int* nctxd, int T, bf16* out) {
    int h = blockIdx.x;
    int nctx = *nctxd;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int r = tid >> 4, dg = tid & 15;
    int kvh = h / 4;
    __shared__ __align__(4) bf16 qs[16 * 128];
    __shared__ __align__(4) bf16 kt[32 * 128];
    __shared__ __align__(4) bf16 vt[32 * 128];
    __shared__ float sc[16 * 32];
    __shared__ float sh_m[16], sh_l[16];
    for (int i = tid; i < 16 * 128; i += 256) qs[i] = qb[(size_t)(i >> 7) * HID + h * 128 + (i & 127)];
    if (tid < 16) { sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; }
    __syncthreads();
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int nkeys = nctx + T;
    for (int base = 0; base < nkeys; base += 32) {
        int cnt = nkeys - base; if (cnt > 32) cnt = 32;
        for (int i = tid; i < cnt * 128; i += 256) {
            int jj = i >> 7, dd = i & 127;
            int j = base + jj;
            bf16 kv_, vv_;
            if (j < nctx) {
                kv_ = kctx[(size_t)j * 512 + kvh * 128 + dd];
                vv_ = vctx[(size_t)j * 512 + kvh * 128 + dd];
            } else {
                kv_ = kb[(size_t)(j - nctx) * 512 + kvh * 128 + dd];
                vv_ = vb[(size_t)(j - nctx) * 512 + kvh * 128 + dd];
            }
            kt[jj * 128 + dd] = kv_;
            vt[jj * 128 + dd] = vv_;
        }
        __syncthreads();
        for (int qq = 0; qq < 2; qq++) {
            int rr = warp * 2 + qq;
            const bf16* qp = qs + rr * 128;
            for (int jj = 0; jj < cnt; jj++) {
                const bf16* kp2 = kt + jj * 128;
                float v = 0.f;
                #pragma unroll
                for (int d = 0; d < 4; d++) { int dd = lane * 4 + d; v += b2f(qp[dd]) * b2f(kp2[dd]); }
                v = warp_sum(v);
                v = __shfl_sync(0xffffffffu, v, 0);
                if (lane == 0) sc[rr * 32 + jj] = (d_dfl_causal && (base + jj) > nctx + rr) ? -1e30f : v * 0.08838834764831845f;
            }
        }
        __syncwarp();
        float myfac = 1.0f;
        for (int qq = 0; qq < 2; qq++) {
            int rr = warp * 2 + qq;
            float v = (lane < cnt) ? sc[rr * 32 + lane] : -1e30f;
            float tm = warp_maxf(v); tm = __shfl_sync(0xffffffffu, tm, 0);
            float m_old = sh_m[rr];
            float nm = fmaxf(m_old, tm);
            float fac = expf(m_old - nm);
            float e = (lane < cnt) ? expf(sc[rr * 32 + lane] - nm) : 0.f;
            float ts = warp_sum(e); ts = __shfl_sync(0xffffffffu, ts, 0);
            if (lane < cnt) sc[rr * 32 + lane] = e;
            if (lane == 0) { sh_m[rr] = nm; sh_l[rr] = sh_l[rr] * fac + ts; }
            if (rr == r) myfac = fac;
        }
        __syncwarp();
        #pragma unroll
        for (int k = 0; k < 8; k++) acc[k] *= myfac;
        const float* wrow = sc + r * 32;
        int d0 = dg * 8;
        for (int jj = 0; jj < cnt; jj++) {
            float w = wrow[jj];
            const bf16* vp = vt + jj * 128 + d0;
            #pragma unroll
            for (int k = 0; k < 8; k++) acc[k] += w * b2f(vp[k]);
        }
        __syncthreads();
    }
    __syncthreads();
    float inv = 1.0f / sh_l[r];
    bf16* op = out + (size_t)r * HID + h * 128 + dg * 8;
    #pragma unroll
    for (int k = 0; k < 8; k++) op[k] = f2b(acc[k] * inv);
}
// target state save / restore (verify rollback)
__global__ void k_save_kv(const bf16* kc, const bf16* vc, int kind, int S, int p0, bf16* bk, bf16* bv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = i >> 9, j = i & 511;
    if (t >= 16) return;
    int pos = p0 + t;
    int slot = (kind == 2) ? (pos & (S - 1)) : pos;
    int kvh = j >> 7, dd = j & 127;
    bk[(size_t)t * 512 + j] = kc[(size_t)(kvh * HD + dd) * S + slot];
    bv[(size_t)t * 512 + j] = vc[(size_t)slot * 512 + j];
}
__global__ void k_restore_kv(bf16* kc, bf16* vc, int kind, int S, int p0, const bf16* bk, const bf16* bv, int keep) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = i >> 9, j = i & 511;
    if (t >= 16 || t < keep) return;
    int pos = p0 + t;
    int slot = (kind == 2) ? (pos & (S - 1)) : pos;
    int kvh = j >> 7, dd = j & 127;
    kc[(size_t)(kvh * HD + dd) * S + slot] = bk[(size_t)t * 512 + j];
    vc[(size_t)slot * 512 + j] = bv[(size_t)t * 512 + j];
}
__global__ void k_conv_state_apply(bf16* state, const bf16* gflog, int nrows) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= HID) return;
    float hist[6];
    #pragma unroll
    for (int k = 0; k < 6; k++) hist[k] = b2f(state[d * 6 + k]);
    for (int t = 0; t < nrows; t++) {
        #pragma unroll
        for (int k = 0; k < 5; k++) hist[k] = hist[k + 1];
        hist[5] = b2f(gflog[(size_t)t * HID + d]);
    }
    #pragma unroll
    for (int k = 0; k < 6; k++) state[d * 6 + k] = f2b(hist[k]);
}

__global__ void k_topk16_rows(const float* logits, int n, int* ids_out, float* vals_out) {
    __shared__ int chosen[16];
    __shared__ float sv[32]; __shared__ int si[32];
    int row = blockIdx.x;
    int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const float* xr = logits + (size_t)row * n;
    if (t < 16) chosen[t] = -1;
    __syncthreads();
    for (int it = 0; it < 16; it++) {
        float best = -1e30f; int bi = -1;
        for (int i = t; i < n; i += 1024) {
            float v = xr[i];
            if (v <= best) continue;
            bool skip = false;
            for (int q = 0; q < it; q++) if (chosen[q] == i) { skip = true; break; }
            if (!skip) { best = v; bi = i; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, best, o);
            int oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > best) { best = ov; bi = oi; }
        }
        if (lane == 0) { sv[warp] = best; si[warp] = bi; }
        __syncthreads();
        if (t == 0) {
            float bv = sv[0]; int bx = si[0];
            for (int q = 1; q < 32; q++) if (sv[q] > bv) { bv = sv[q]; bx = si[q]; }
            chosen[it] = bx;
            ids_out[row * 16 + it] = bx;
            vals_out[row * 16 + it] = bv;
        }
        __syncthreads();
    }
}

static void dfl_encode(Drafter& D, int p0, int T, cudaStream_t st) {
    if (T <= 0) return;
    if (g_dfl_bf16) {
        for (int t = T; t < 16; t++) CK(cudaMemsetAsync(g_feat + (size_t)(p0 + t) * 5 * HID, 0, 5 * HID * 2, st));
        g16(g_feat + (size_t)p0 * 5 * HID, D.fc_b, D.e_fc, HID, 5 * HID, st);
        k_rms_rows_f<<<16, 256, 0, st>>>(D.e_fc, HID, D.hidden_norm, EPS, 16, D.e_inp);
        for (int l = 0; l < DFL_L; l++) {
            g16(D.e_inp, D.bL[l].wk, D.e_fk, 512, HID, st);
            g16(D.e_inp, D.bL[l].wv, D.e_fv, 512, HID, st);
            k_dfl_enc_kv<<<dim3(4, T), 128, 0, st>>>(D.e_fk, D.e_fv, D.L[l].k_norm, g_invf_dfl, p0, T,
                                                     D.kctx + (size_t)l * D.ctxcap * 512,
                                                     D.vctx + (size_t)l * D.ctxcap * 512);
        }
        return;
    }
    g_gemm_s(D.fc.dq, D.fc.ds, HID, 5 * HID, g_feat + (size_t)p0 * 5 * HID, D.e_fc, T, (void*)st);
    k_rms_rows_f<<<T, 256, 0, st>>>(D.e_fc, HID, D.hidden_norm, EPS, T, D.e_inp);
    for (int l = 0; l < DFL_L; l++) {
        g_gemm_s(D.L[l].wk.dq, D.L[l].wk.ds, 512, HID, D.e_inp, D.e_fk, T, (void*)st);
        g_gemm_s(D.L[l].wv.dq, D.L[l].wv.ds, 512, HID, D.e_inp, D.e_fv, T, (void*)st);
        k_dfl_enc_kv<<<dim3(4, T), 128, 0, st>>>(D.e_fk, D.e_fv, D.L[l].k_norm, g_invf_dfl, p0, T,
                                                 D.kctx + (size_t)l * D.ctxcap * 512,
                                                 D.vctx + (size_t)l * D.ctxcap * 512);
    }
}
static char* g_l0 = nullptr;
#define L0CAP(off, src, bytes) do { if (g_l0 && l == 0 && g_l0) CK(cudaMemcpyAsync(g_l0 + (off), (src), (bytes), cudaMemcpyDeviceToDevice, st)); } while (0)
static void dfl_draft(Drafter& D, Model& M, int* dev_ids_out, cudaStream_t st) {
    k_dfl_embed<<<16, 256, 0, st>>>(M.embed, D.ids, D.xb);
    for (int l = 0; l < DFL_L; l++) {
        DflLayer& L = D.L[l];
        k_rms_rows_b<<<16, 256, 0, st>>>(D.xb, L.in_norm, EPS, 16, D.xn);
        L0CAP(0 * 131072, D.xn, 16 * HID * 2);
        if (g_dfl_bf16) g16(D.xn, D.bL[l].akp, D.dynf, 512, HID, st);
        else mm16(L.akp, D.xn, D.dynf, 512, HID, 16, st);
        L0CAP(1 * 131072, D.dynf, 16 * 512 * 4);
        k_dfl_conv<<<8, 256, 0, st>>>(D.xn, D.dynf, L.attn_base, 16, 0);
        L0CAP(2 * 131072, D.xn, 16 * HID * 2);
        if (g_dfl_bf16) {
            g16(D.xn, D.bL[l].wq, D.fq, HID, HID, st);
            g16(D.xn, D.bL[l].wk, D.fk, 512, HID, st);
            g16(D.xn, D.bL[l].wv, D.fv, 512, HID, st);
        } else {
            mm16(L.wq, D.xn, D.fq, HID, HID, 16, st);
            mm16(L.wk, D.xn, D.fk, 512, HID, 16, st);
            mm16(L.wv, D.xn, D.fv, 512, HID, 16, st);
        }
        L0CAP(3 * 131072, D.fq, 16 * HID * 4);
        L0CAP(4 * 131072, D.fk, 16 * 512 * 4);
        L0CAP(5 * 131072, D.fv, 16 * 512 * 4);
        k_dfl_prep<<<dim3(20, 16), 128, 0, st>>>(D.fq, D.fk, D.fv, L.q_norm, L.k_norm, g_invf_dfl, D.pos0d, D.qb, D.kb, D.vb);
        L0CAP(6 * 131072, D.qb, 16 * HID * 2);
        L0CAP(7 * 131072, D.kb, 16 * 512 * 2);
        L0CAP(8 * 131072, D.vb, 16 * 512 * 2);
        k_dfl_attn<<<16, 256, 0, st>>>(D.qb, D.kb, D.vb, D.kctx + (size_t)l * D.ctxcap * 512,
                                       D.vctx + (size_t)l * D.ctxcap * 512, D.pos0d, 16, D.ob);
        L0CAP(9 * 131072, D.ob, 16 * HID * 2);
        if (g_dfl_bf16) g16(D.ob, D.bL[l].wo, D.fout, HID, HID, st);
        else mm16(L.wo, D.ob, D.fout, HID, HID, 16, st);
        L0CAP(10 * 131072, D.fout, 16 * HID * 4);
        k_f2b_rows<<<128, 256, 0, st>>>(D.fout, D.cur, 16 * HID);
        k_dfl_conv<<<8, 256, 0, st>>>(D.cur, D.dynf, L.attn_base, 16, 1);
        L0CAP(11 * 131072, D.cur, 16 * HID * 2);
        k_dfl_add<<<128, 256, 0, st>>>(D.xb, D.cur, 16 * HID);
        L0CAP(12 * 131072, D.xb, 16 * HID * 2);
        k_rms_rows_b<<<16, 256, 0, st>>>(D.xb, L.post_norm, EPS, 16, D.xn);
        L0CAP(13 * 131072, D.xn, 16 * HID * 2);
        if (g_dfl_bf16) g16(D.xn, D.bL[l].fkp, D.dynf, 512, HID, st);
        else mm16(L.fkp, D.xn, D.dynf, 512, HID, 16, st);
        L0CAP(14 * 131072, D.dynf, 16 * 512 * 4);
        k_dfl_conv<<<8, 256, 0, st>>>(D.xn, D.dynf, L.ffn_base, 16, 0);
        L0CAP(15 * 131072, D.xn, 16 * HID * 2);
        if (g_dfl_bf16) g16(D.xn, D.bL[l].w13, D.fbig, 2 * DFL_ND, HID, st);
        else mm16(L.w13, D.xn, D.fbig, 2 * DFL_ND, HID, 16, st);
        L0CAP(2097152, D.fbig, 16 * 12288 * 4);
        k_dfl_silu2<<<(16 * DFL_ND + 255) / 256, 256, 0, st>>>(D.fbig, D.act, 16);
        L0CAP(3145728, D.act, 16 * 6144 * 2);
        if (g_dfl_bf16) g16(D.act, D.bL[l].w2, D.fout, HID, DFL_ND, st);
        else mm16(L.w2, D.act, D.fout, HID, DFL_ND, 16, st);
        L0CAP(3407872, D.fout, 16 * HID * 4);
        k_f2b_rows<<<128, 256, 0, st>>>(D.fout, D.cur, 16 * HID);
        k_dfl_conv<<<8, 256, 0, st>>>(D.cur, D.dynf, L.ffn_base, 16, 1);
        L0CAP(3670016, D.cur, 16 * HID * 2);
        k_dfl_add<<<128, 256, 0, st>>>(D.xb, D.cur, 16 * HID);
        L0CAP(3735552, D.xb, 16 * HID * 2);
        if (g_layercap) CK(cudaMemcpyAsync(g_layercap + (size_t)l * 16 * HID, D.xb, 16 * HID * 2, cudaMemcpyDeviceToDevice, st));
    }
    k_rms_rows_b<<<16, 256, 0, st>>>(D.xb, D.out_norm, EPS, 16, D.hout);
    mm16(M.head, D.hout, D.logits, VOCAB, HID, 16, st);
    if (g_dfl_bf16) g16(D.hout, D.sel_b, D.selgate, 256, HID, st);
    else mm16(D.sel_hidden, D.hout, D.selgate, 256, HID, 16, st);
    (void)dev_ids_out;
}
static int* g_top_ids = nullptr;
static float* g_top_vals = nullptr;
static inline float b2f_host(uint16_t u) { uint32_t x = (uint32_t)u << 16; float f; memcpy(&f, &x, 4); return f; }
// CPU lattice walk over the DFlash2 selector (llama.cpp semantics): drafts[1..15]
static void dfl_select(Drafter& D, int anchor, int* drafts, int skip_topk = 0) {
    static int h_ids[16 * 16];
    static float h_vals[16 * 16];
    static float h_gate[16 * 256];
    if (!skip_topk) k_topk16_rows<<<16, 1024>>>(D.logits, VOCAB, g_top_ids, g_top_vals);
    CK(cudaMemcpy(h_ids, g_top_ids, sizeof(int) * 16 * 16, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_vals, g_top_vals, sizeof(float) * 16 * 16, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_gate, D.selgate, sizeof(float) * 16 * 256, cudaMemcpyDeviceToHost));
    int prev = 0;
    int prev_id = anchor;
    for (int i = 1; i < 16; i++) {
        const float* gate = h_gate + i * 256;
        const uint16_t* predrow = D.predCB + (size_t)prev_id * 256;
        float best = -1e30f; int bk = 0;
        for (int k = 0; k < 16; k++) {
            int id = h_ids[i * 16 + k];
            const uint16_t* succrow = D.succCB + (size_t)id * 256;
            float dot = 0.f;
            for (int dd = 0; dd < 256; dd++) dot += b2f_host(succrow[dd]) * (b2f_host(predrow[dd]) * gate[dd]);
            float sc = h_vals[i * 16 + k] + dot;
            if (sc > best) { best = sc; bk = k; }
        }
        prev = bk;
        prev_id = h_ids[i * 16 + bk];
        drafts[i] = prev_id;
    }
}
static bf16 *g_bakK = nullptr, *g_bakV = nullptr, *g_bakC = nullptr;
static void spec_save_state(Model& M, int p0, cudaStream_t st) {
    for (int l = 0; l < NLAYERS; l++) {
        Layer& L = M.L[l];
        if (L.kind == 0) CK(cudaMemcpyAsync(g_bakC + (size_t)l * HID * 6, L.conv_state, HID * 6 * 2, cudaMemcpyDeviceToDevice, st));
        else k_save_kv<<<32, 256, 0, st>>>(L.kc, L.vc, L.kind, L.maxseq, p0, g_bakK + (size_t)l * 16 * 512, g_bakV + (size_t)l * 16 * 512);
    }
}
static void spec_restore_state(Model& M, int p0, int keep_rows, cudaStream_t st) {
    for (int l = 0; l < NLAYERS; l++) {
        Layer& L = M.L[l];
        if (L.kind == 0) {
            CK(cudaMemcpyAsync(L.conv_state, g_bakC + (size_t)l * HID * 6, HID * 6 * 2, cudaMemcpyDeviceToDevice, st));
            k_conv_state_apply<<<8, 256, 0, st>>>(L.conv_state, g_gflog + (size_t)l * 16 * HID, keep_rows);
        } else {
            k_restore_kv<<<32, 256, 0, st>>>(L.kc, L.vc, L.kind, L.maxseq, p0, g_bakK + (size_t)l * 16 * 512,
                                             g_bakV + (size_t)l * 16 * 512, keep_rows);
        }
    }
}

int main(int argc, char** argv) {
    if (!getenv("QE_GEMV_NW_FORCE")) setenv("QE_GEMV_NW_FORCE", "4", 1);

    if (argc < 5) {
        fprintf(stderr, "usage: %s <ckpt_dir> <libqengine.so> <gen_len> <id,id,...>\n", argv[0]);
        return 1;
    }
    if (getenv("PREFILL")) {
        if (!getenv("QE_GEMM_H16")) setenv("QE_GEMM_H16", "0", 0);
        if (!getenv("QE_PREFILL_INT8")) setenv("QE_PREFILL_INT8", getenv("PREFILL_FAST") ? "1" : "0", 0);
        if (!getenv("QE_GEMM_TUNE")) setenv("QE_GEMM_TUNE", "0", 0);
    }
    std::string dir = argv[1]; load_lib(argv[2]);
    g_use_glu = (g_glu_s != nullptr);
    if (getenv("NOGLU")) g_use_glu = 0;
    if (getenv("GLU")) g_use_glu = 1;
    if (getenv("BF16HEAD")) g_bf16head = 1;
    if (getenv("OWN")) g_use_own = 1;
    if (getenv("GEMMMAX")) g_gemm_max = atoi(getenv("GEMMMAX"));
    if (getenv("SKINNY")) g_use_skinny = 1;
    if (getenv("PREFILL")) g_pref = 1;
    if (const char* pc = getenv("PREFCH")) { g_pref_ch = atoi(pc); if (g_pref_ch < 8) g_pref_ch = 8; if (g_pref_ch > 256) g_pref_ch = 256; }
    int genlen = atoi(argv[3]);
    std::vector<int> ids;
    { std::string s = argv[4]; size_t p = 0;
      while (p < s.size()) { size_t q = s.find(',', p); if (q == std::string::npos) q = s.size();
        ids.push_back(atoi(s.substr(p, q - p).c_str())); p = q + 1; } }
    int maxlen = (int)ids.size() + genlen + 8;
    cudaSetDevice(0);

    SafeTensors st; st.open(dir + "/model.safetensors");
    Model M; load_model(M, st, 8192);
    Scratch S; alloc_scratch(S);

    if (getenv("BATCHTEST")) {
        int M4 = 4;
        bf16 *xh = nullptr, *acth = nullptr; float* fch = nullptr;
        CK(cudaMalloc(&xh, M4 * HID * 2)); CK(cudaMalloc(&acth, M4 * INTER * 2));
        CK(cudaMalloc(&fch, M4 * W13_N * 4));
        cudaMemset(xh, 0, M4 * HID * 2); cudaMemset(acth, 0, M4 * INTER * 2);
        Layer& l = M.L[0];
        Layer* al = nullptr; for (int i = 0; i < NLAYERS; i++) if (M.L[i].kind != 0) { al = &M.L[i]; break; }
        auto tm = [&](auto fn) {
            cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
            for (int i = 0; i < 20; i++) fn();
            cudaDeviceSynchronize();
            cudaEventRecord(a);
            for (int i = 0; i < 500; i++) fn();
            cudaEventRecord(b); cudaEventSynchronize(b);
            float ms; cudaEventElapsedTime(&ms, a, b); cudaEventDestroy(a); cudaEventDestroy(b);
            return ms * 1000.0 / 500.0;
        };
        float t_in1 = tm([&]{ g_gemv_s(l.in_proj.dq, l.in_proj.ds, 6144, HID, xh, fch, 1, 0); });
        float t_in4 = tm([&]{ g_gemv_s(l.in_proj.dq, l.in_proj.ds, 6144, HID, xh, fch, 4, 0); });
        float t_w13g1 = tm([&]{ g_glu_s(al->w13g.dq, al->w13g.ds, W13_N, HID, xh, (float*)acth, 1, 1, 0); });
        float t_w13g4 = tm([&]{ g_glu_s(al->w13g.dq, al->w13g.ds, W13_N, HID, xh, (float*)acth, 4, 1, 0); });
        float t_w21 = tm([&]{ g_gemv_s(al->w2.dq, al->w2.ds, HID, INTER, acth, fch, 1, 0); });
        float t_w24 = tm([&]{ g_gemv_s(al->w2.dq, al->w2.ds, HID, INTER, acth, fch, 4, 0); });
        float t_qk1 = tm([&]{ g_gemv_s(al->qkvg.dq, al->qkvg.ds, QKVG_N, HID, xh, fch, 1, 0); });
        float t_qk4 = tm([&]{ g_gemv_s(al->qkvg.dq, al->qkvg.ds, QKVG_N, HID, xh, fch, 4, 0); });
        printf("BATCHTEST us: m=1 / m=4 / 4row-time-ratio / aggregate-gain\n");
        printf("  in_proj %6.2f %6.2f  %.2fx -> %.2fx agg\n", t_in1, t_in4, t_in4 / t_in1, 4 * t_in1 / t_in4);
        printf("  w13g    %6.2f %6.2f  %.2fx -> %.2fx agg\n", t_w13g1, t_w13g4, t_w13g4 / t_w13g1, 4 * t_w13g1 / t_w13g4);
        printf("  w2      %6.2f %6.2f  %.2fx -> %.2fx agg\n", t_w21, t_w24, t_w24 / t_w21, 4 * t_w21 / t_w24);
        printf("  qkvg    %6.2f %6.2f  %.2fx -> %.2fx agg\n", t_qk1, t_qk4, t_qk4 / t_qk1, 4 * t_qk1 / t_qk4);
        return 0;
    }

    if (const char* gt = getenv("GEMMTEST")) {
        int T = atoi(gt);
        void *xbuf = nullptr, *ybuf = nullptr;
        CK(cudaMalloc(&xbuf, (size_t)T * HID * 2));
        CK(cudaMalloc(&ybuf, (size_t)T * W13_N * 4));
        cudaMemset(xbuf, 0, (size_t)T * HID * 2);
        Layer& l = M.L[0];
        Layer* al = nullptr; for (int i = 0; i < NLAYERS; i++) if (M.L[i].kind != 0) { al = &M.L[i]; break; }
        auto tm = [&](auto fn) {
            cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
            for (int i = 0; i < 3; i++) fn();
            cudaDeviceSynchronize();
            cudaEventRecord(a);
            int it = 20;
            for (int i = 0; i < it; i++) fn();
            cudaEventRecord(b); cudaEventSynchronize(b);
            float ms; cudaEventElapsedTime(&ms, a, b); cudaEventDestroy(a); cudaEventDestroy(b);
            return ms * 1000.0 / it;
        };
        float u_in = tm([&]{ g_gemm_s(l.in_proj.dq, l.in_proj.ds, 6144, HID, (const bf16*)xbuf, (float*)ybuf, T, 0); });
        float u_qk = tm([&]{ g_gemm_s(al->qkvg.dq, al->qkvg.ds, QKVG_N, HID, (const bf16*)xbuf, (float*)ybuf, T, 0); });
        float u_w13 = tm([&]{ g_gemm_s(l.w13g.dq, l.w13g.ds, W13_N, HID, (const bf16*)xbuf, (float*)ybuf, T, 0); });
        float u_w2 = tm([&]{ g_gemm_s(l.w2.dq, l.w2.ds, HID, INTER, (const bf16*)xbuf, (float*)ybuf, T, 0); });
        float u_op = tm([&]{ g_gemm_s(al->op.dq, al->op.ds, HID, HID, (const bf16*)xbuf, (float*)ybuf, T, 0); });
        float u_out = tm([&]{ g_gemm_s(l.out_proj.dq, l.out_proj.ds, HID, HID, (const bf16*)xbuf, (float*)ybuf, T, 0); });
        double per_tok = (13.0 * (u_in + u_out + u_w13 + u_w2) + 11.0 * (u_qk + u_op + u_w13 + u_w2)) / T;
        printf("GEMMTEST T=%d us: in %.1f qkv %.1f w13 %.1f w2 %.1f op %.1f out %.1f\n", T, u_in, u_qk, u_w13, u_w2, u_op, u_out);
        printf("GEMM-only sum per token: %.2f us -> %.0f tok/s equivalent (layers only, no attn/conv/elementwise)\n", per_tok, 1e6 / per_tok);
        return 0;
    }
    float hf[64], hs[64];
    for (int j = 0; j < 64; j++) {
        hf[j] = (j < 32) ? (float)(1.0 / pow(1000000.0, (2.0 * j) / 128.0)) : 0.0f;
        hs[j] = (float)(1.0 / pow(10000.0, (2.0 * j) / 128.0));
    }
    float *invf_full = nullptr, *invf_slide = nullptr;
    CK(cudaMalloc(&invf_full, 64 * 4)); CK(cudaMalloc(&invf_slide, 64 * 4));
    CK(cudaMemcpy(invf_full, hf, 64 * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(invf_slide, hs, 64 * 4, cudaMemcpyHostToDevice));

    int* seq = nullptr; CK(cudaMalloc(&seq, (maxlen + 2) * sizeof(int)));
    CK(cudaMemset(seq, 0, (maxlen + 2) * sizeof(int)));
    int* posd = nullptr; CK(cudaMalloc(&posd, 4));
    CK(cudaMalloc(&g_p0d, 4));
    int* pin = nullptr; CK(cudaHostAlloc(&pin, 4, cudaHostAllocDefault));
    int smFull = maxlen > SWA ? maxlen : SWA;
    if (smFull > 2048) smFull = 2048;

    auto reset_state = [&]() {
        for (auto& l : M.L) {
            if (l.kind == 0) CK(cudaMemset(l.conv_state, 0, HID * 6 * 2));
            else {
                size_t bytes = (size_t)l.maxseq * NKV * HD * 2;
                CK(cudaMemset(l.kc, 0, bytes)); CK(cudaMemset(l.vc, 0, bytes));
            }
        }
    };
    auto prefill = [&]() {
        int P = (int)ids.size();
        if (g_pref && P > 1) {
            CK(cudaMemcpy(seq, ids.data(), (size_t)P * 4, cudaMemcpyHostToDevice));
            pref_prompt(M, S, invf_full, invf_slide, seq, P - 1, 0);
            CK(cudaStreamSynchronize(0));
            *pin = P - 1; CK(cudaMemcpyAsync(posd, pin, 4, cudaMemcpyHostToDevice, 0));
            step_f(M, S, invf_full, invf_slide, seq, posd, 0, smFull);
            CK(cudaDeviceSynchronize());
        } else {
            for (size_t i = 0; i < ids.size(); i++) {
                int id = ids[i]; CK(cudaMemcpy(seq + (long)i, &id, 4, cudaMemcpyHostToDevice));
                *pin = (int)i; CK(cudaMemcpyAsync(posd, pin, 4, cudaMemcpyHostToDevice, 0));
                step_f(M, S, invf_full, invf_slide, seq, posd, 0, smFull);
                CK(cudaDeviceSynchronize());
            }
        }
    };
    if (getenv("SPEC")) {
        int genlen_s = genlen;
        const char* dd = getenv("DFL_DIR") ? getenv("DFL_DIR") : "/mnt/nvme/lfm3-lab/lfm3-1.7b-dflash2-qe-int4";
        SafeTensors dst; dst.open(std::string(dd) + "/model.safetensors");
        static Drafter D;
        dfl_load(D, dst, 2064);
        {
            const char* od = getenv("DFL_BF16_DIR") ? getenv("DFL_BF16_DIR") : "/mnt/nvme/lfm3-lab/models/dflash2-bf16/model.safetensors";
            static SafeTensors dst2;
            dst2.open(od);
            D.predCB = (const uint16_t*)dst2.get("candidate_selector.predecessor_codebook").data;
            D.succCB = (const uint16_t*)dst2.get("candidate_selector.successor_codebook").data;
            if (getenv("DFL_BF16")) {
                g_dfl_bf16 = 1;
                D.fc_b = load_bf16(dst2, "fc.weight");
                for (int i = 0; i < DFL_L; i++) {
                    std::string b = "layers." + std::to_string(i) + ".";
                    D.bL[i].wq = load_bf16(dst2, b + "self_attn.q_proj.weight");
                    D.bL[i].wk = load_bf16(dst2, b + "self_attn.k_proj.weight");
                    D.bL[i].wv = load_bf16(dst2, b + "self_attn.v_proj.weight");
                    D.bL[i].wo = load_bf16(dst2, b + "self_attn.out_proj.weight");
                    {
                        CK(cudaMalloc(&D.bL[i].w13, (size_t)2 * 6144 * HID * 2));
                        const TensorInfo& t1 = dst2.get(b + "mlp.w1.weight");
                        const TensorInfo& t3 = dst2.get(b + "mlp.w3.weight");
                        CK(cudaMemcpy(D.bL[i].w13, t1.data, t1.nbytes, cudaMemcpyHostToDevice));
                        CK(cudaMemcpy(D.bL[i].w13 + (size_t)6144 * HID, t3.data, t3.nbytes, cudaMemcpyHostToDevice));
                    }
                    D.bL[i].w2 = load_bf16(dst2, b + "mlp.w2.weight");
                    D.bL[i].akp = load_bf16(dst2, b + "attention_conv.kernel_projection.weight");
                    D.bL[i].fkp = load_bf16(dst2, b + "mlp_conv.kernel_projection.weight");
                }
                D.sel_b = load_bf16(dst2, "candidate_selector.hidden_projection.weight");
            }
        }
        dfl_alloc(D);
        CK(cudaMalloc(&g_layercap, (size_t)5 * 16 * HID * 2));
        if (getenv("SPECDMP")) CK(cudaMalloc(&g_l0, 4 * 1024 * 1024));
        CK(cudaMalloc(&g_top_ids, sizeof(int) * 16 * 16));
        CK(cudaMalloc(&g_top_vals, sizeof(float) * 16 * 16));
        int maxctx = 2064;
        float hinv[64];
        for (int j = 0; j < 64; j++) hinv[j] = (float)(1.0 / pow(1000000.0, (2.0 * j) / 128.0));
        CK(cudaMalloc(&g_invf_dfl, 64 * 4));
        CK(cudaMemcpy(g_invf_dfl, hinv, 64 * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&g_feat, (size_t)maxctx * 5 * HID * 2));
        CK(cudaMalloc(&g_gflog, (size_t)NLAYERS * 16 * HID * 2));
        CK(cudaMalloc(&g_bakK, (size_t)NLAYERS * 16 * 512 * 2));
        CK(cudaMalloc(&g_bakV, (size_t)NLAYERS * 16 * 512 * 2));
        CK(cudaMalloc(&g_bakC, (size_t)NLAYERS * HID * 6 * 2));
        static float* vlogits = nullptr; static int* vargm = nullptr;
        CK(cudaMalloc(&vlogits, (size_t)16 * VOCAB * 4));
        CK(cudaMalloc(&vargm, 16 * 4));
        g_tap_on = 1;
        if (getenv("DFL_CAUSAL")) h_dfl_causal = 1;
        if (getenv("DFL_ROPE32")) h_dfl_rope32 = 1;
        if (getenv("DFL_BASESWAP")) h_dfl_baseswap = 1;
        if (getenv("SPECGEMV")) g_gemv16 = 1;
        if (getenv("DFL_TAPS2")) { g_dfl_taps[0] = 2; g_dfl_taps[1] = 6; g_dfl_taps[2] = 10; g_dfl_taps[3] = 18; g_dfl_taps[4] = 22; }
        CK(cudaMemcpyToSymbol(d_dfl_causal, &h_dfl_causal, 4));
        CK(cudaMemcpyToSymbol(d_dfl_rope32, &h_dfl_rope32, 4));
        CK(cudaMemcpyToSymbol(d_dfl_baseswap, &h_dfl_baseswap, 4));
        int P = (int)ids.size();
        int* seqs = nullptr; CK(cudaMalloc(&seqs, 4096 * 4)); CK(cudaMemset(seqs, 0, 4096 * 4));
        int* posp = nullptr; CK(cudaMalloc(&posp, 4));
        reset_state(); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(seqs, ids.data(), (size_t)P * 4, cudaMemcpyHostToDevice));
        pref_prompt(M, S, invf_full, invf_slide, seqs, P - 1, 0);
        CK(cudaStreamSynchronize(0));
        *pin = P - 1; CK(cudaMemcpyAsync(posp, pin, 4, cudaMemcpyHostToDevice, 0));
        step_f(M, S, invf_full, invf_slide, seqs, posp, 0, smFull);
        CK(cudaDeviceSynchronize());
        int tok0 = 0; CK(cudaMemcpy(&tok0, seqs + P, 4, cudaMemcpyDeviceToHost));
        dfl_encode(D, 0, P, 0);
        CK(cudaDeviceSynchronize());
        std::vector<int> out; out.push_back(tok0);
        int ctx_len = P, anchor = tok0;
        int rounds = 0, acc_tot = 0, draft_tot = 0;
        auto t0 = std::chrono::steady_clock::now();
        int prof = getenv("SPECTIME") != nullptr;
        double t_draft = 0, t_save = 0, t_ver = 0, t_head = 0, t_rest = 0, t_enc = 0;
        cudaStream_t cs; CK(cudaStreamCreate(&cs));
        cudaGraph_t g_gg_d = nullptr, g_gg_v = nullptr;
        cudaGraphExec_t g_ge_d = nullptr, g_ge_v = nullptr;
        while ((int)out.size() < genlen_s) {
            auto tp0 = std::chrono::steady_clock::now();
            int hids[16]; hids[0] = anchor; for (int i = 1; i < 16; i++) hids[i] = DFL_MASK;
            int dv[16];
            if (!g_ge_d) {
                CK(cudaMemcpyAsync(D.ids, hids, 16 * 4, cudaMemcpyHostToDevice, cs));
                CK(cudaMemcpyAsync(D.pos0d, &ctx_len, 4, cudaMemcpyHostToDevice, cs));
                dfl_draft(D, M, D.argm, cs);
                CK(cudaStreamSynchronize(cs));
                dfl_select(D, anchor, dv);
            } else {
                CK(cudaMemcpyAsync(D.ids, hids, 16 * 4, cudaMemcpyHostToDevice, cs));
                CK(cudaMemcpyAsync(D.pos0d, &ctx_len, 4, cudaMemcpyHostToDevice, cs));
                CK(cudaGraphLaunch(g_ge_d, cs));
                CK(cudaStreamSynchronize(cs));
                dfl_select(D, anchor, dv, 1);
            }
            CK(cudaDeviceSynchronize());
            auto tp1 = std::chrono::steady_clock::now();
            if (rounds == 0 && getenv("SPECDMP")) {
                CK(cudaDeviceSynchronize());
                FILE* f = fopen(getenv("SPECDMP"), "wb");
                int hdr[4] = {ctx_len, anchor, P, 0};
                fwrite(hdr, 4, 4, f);
                std::vector<uint16_t> hb(ctx_len * 5 * HID);
                CK(cudaMemcpy(hb.data(), g_feat, (size_t)ctx_len * 5 * HID * 2, cudaMemcpyDeviceToHost));
                fwrite(hb.data(), 2, hb.size(), f);
                std::vector<uint16_t> hh(16 * HID), xc(5 * 16 * HID), kk(5 * ctx_len * 512), vv(5 * ctx_len * 512);
                CK(cudaMemcpy(hh.data(), D.hout, hh.size() * 2, cudaMemcpyDeviceToHost));
                fwrite(hh.data(), 2, hh.size(), f);
                if (g_layercap) { CK(cudaMemcpy(xc.data(), g_layercap, xc.size() * 2, cudaMemcpyDeviceToHost)); fwrite(xc.data(), 2, xc.size(), f); }
                std::vector<float> gg(16 * 256);
                CK(cudaMemcpy(gg.data(), D.selgate, gg.size() * 4, cudaMemcpyDeviceToHost));
                fwrite(gg.data(), 4, gg.size(), f);
                for (int l = 0; l < 5; l++) { CK(cudaMemcpy(kk.data() + l * ctx_len * 512, D.kctx + (size_t)l * D.ctxcap * 512, ctx_len * 512 * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(vv.data() + l * ctx_len * 512, D.vctx + (size_t)l * D.ctxcap * 512, ctx_len * 512 * 2, cudaMemcpyDeviceToHost)); }
                fwrite(kk.data(), 2, kk.size(), f);
                fwrite(vv.data(), 2, vv.size(), f);
                fwrite(dv, 4, 16, f);
                if (g_l0) {
                    std::vector<char> l0(4 * 1024 * 1024);
                    CK(cudaMemcpy(l0.data(), g_l0, l0.size(), cudaMemcpyDeviceToHost));
                    fwrite(l0.data(), 1, l0.size(), f);
                }
                fclose(f);
                printf("DUMPED %s ctx=%d\n", getenv("SPECDMP"), ctx_len);
            }
            int vt[16]; vt[0] = anchor; for (int i = 1; i < 16; i++) vt[i] = dv[i];
            auto tp2 = std::chrono::steady_clock::now();
            spec_save_state(M, ctx_len, 0);
            CK(cudaDeviceSynchronize());
            auto tp3 = std::chrono::steady_clock::now();
            if (!g_ge_v) {
                CK(cudaMemcpy(seqs + ctx_len, vt, 16 * 4, cudaMemcpyHostToDevice));
                { int p0c = ctx_len; CK(cudaMemcpy(g_p0d, &p0c, 4, cudaMemcpyHostToDevice)); }
                pref_chunk(M, S, invf_full, invf_slide, seqs, g_p0d, 16, 0);
                CK(cudaStreamSynchronize(0));
                mm16(M.head, S.px, vlogits, VOCAB, HID, 16, 0);
                k_argmax_rows<<<16 * 8, 128>>>(vlogits, VOCAB, 16, vargm);
                CK(cudaDeviceSynchronize());
            } else {
                CK(cudaMemcpyAsync(seqs + ctx_len, vt, 16 * 4, cudaMemcpyHostToDevice, cs));
                CK(cudaMemcpyAsync(g_p0d, &ctx_len, 4, cudaMemcpyHostToDevice, cs));
                CK(cudaGraphLaunch(g_ge_v, cs));
                CK(cudaStreamSynchronize(cs));
            }
            auto tp4 = std::chrono::steady_clock::now();
            auto tp5 = tp4;
            int av[16]; CK(cudaMemcpy(av, vargm, 16 * 4, cudaMemcpyDeviceToHost));
            int n_acc = 0;
            while (n_acc < 15 && av[n_acc] == dv[n_acc + 1]) n_acc++;
            if (getenv("SPECD") && rounds < 6) {
                printf("R%d acc=%d dv:", rounds, n_acc);
                for (int i = 1; i < 16; i++) printf(" %d", dv[i]);
                printf(" | av:");
                for (int i = 0; i < 16; i++) printf(" %d", av[i]);
                printf("\n");
            }
            rounds++; draft_tot += 15; acc_tot += n_acc;
            for (int i = 1; i <= n_acc; i++) if ((int)out.size() < genlen_s) out.push_back(dv[i]);
            int newlen, next_anchor;
            if (n_acc < 15) {
                int corr = av[n_acc];
                if ((int)out.size() < genlen_s) out.push_back(corr);
                newlen = ctx_len + 1 + n_acc;
                spec_restore_state(M, ctx_len, n_acc + 1, 0);
                CK(cudaDeviceSynchronize());
                next_anchor = corr;
            } else {
                int bonus = av[15];
                if ((int)out.size() < genlen_s) out.push_back(bonus);
                newlen = ctx_len + 16;
                next_anchor = bonus;
            }
            auto tp6 = std::chrono::steady_clock::now();
            dfl_encode(D, ctx_len, newlen - ctx_len, 0);
            CK(cudaDeviceSynchronize());
            auto tp7 = std::chrono::steady_clock::now();
            if (prof) {
                auto msx = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
                t_draft += msx(tp0, tp1); t_save += msx(tp2, tp3); t_ver += msx(tp3, tp4);
                t_head += msx(tp4, tp5); t_enc += msx(tp6, tp7);
            }
            ctx_len = newlen; anchor = next_anchor;
            if (!g_ge_d && rounds >= 1) {
                CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
                dfl_draft(D, M, D.argm, cs);
                k_topk16_rows<<<16, 1024, 0, cs>>>(D.logits, VOCAB, g_top_ids, g_top_vals);
                CK(cudaStreamEndCapture(cs, &g_gg_d));
                CK(cudaGraphInstantiate(&g_ge_d, g_gg_d, 0));
                CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
                pref_chunk(M, S, invf_full, invf_slide, seqs, g_p0d, 16, cs);
                mm16(M.head, S.px, vlogits, VOCAB, HID, 16, cs);
                k_argmax_rows<<<16 * 8, 128, 0, cs>>>(vlogits, VOCAB, 16, vargm);
                CK(cudaStreamEndCapture(cs, &g_gg_v));
                CK(cudaGraphInstantiate(&g_ge_v, g_gg_v, 0));
                CK(cudaStreamSynchronize(cs));
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (prof) printf("SPECTIME per-round ms: draft %.2f save %.2f verify %.2f head %.2f encode %.2f (of %.2f total)\n",
                         t_draft / rounds, t_save / rounds, t_ver / rounds, t_head / rounds, t_enc / rounds, ms / rounds);
        printf("SPEC gen=%d in %.1f ms -> %.1f tok/s (%.2f ms/round) rounds=%d drafts=%d acc=%d acc/round=%.2f\n",
               genlen_s, ms, genlen_s / (ms / 1000.0), rounds ? ms / rounds : 0.0, rounds, draft_tot, acc_tot,
               rounds ? (double)acc_tot / rounds : 0.0);
        printf("SPEC_GEN:");
        for (int i = 0; i < genlen_s; i++) printf("%s%d", i ? "," : "", out[i]);
        printf("\n");
        return 0;
    }
    if (getenv("PREFDBG")) {
        int P = (int)ids.size();
        if (P < 2) { printf("PREFDBG needs P>=2\n"); return 1; }
        g_noargmax = 1;
        std::vector<bf16> capA(49 * HID), capB(49 * HID);
        std::vector<float> capfA(QKVG_N), capfB(QKVG_N);
        std::vector<bf16> capaA(HID), capaB(HID);
        if (const char* gl = getenv("PREFDBGLAYER")) g_cap_layer = atoi(gl);
        g_capf = capfA.data(); g_capattn = capaA.data();
        g_cap_mode = 1;
        reset_state(); CK(cudaDeviceSynchronize());
        for (int i = 0; i < P - 1; i++) {
            int id = ids[i]; CK(cudaMemcpy(seq + (long)i, &id, 4, cudaMemcpyHostToDevice));
            *pin = i; CK(cudaMemcpyAsync(posd, pin, 4, cudaMemcpyHostToDevice, 0));
            g_cap = (i == P - 2) ? capA.data() : nullptr; g_cap_idx = 0; g_cap_mode = (i == P - 2) ? 1 : 0;
            step_f(M, S, invf_full, invf_slide, seq, posd, 0, smFull);
            CK(cudaDeviceSynchronize());
        }
        g_cap = nullptr;
        printf("capA idx=%d\n", g_cap_idx);
        {
            Layer& al = M.L[2];
            int pos_t = P - 2;
            size_t csz = (size_t)al.maxseq * NKV * HD;
            std::vector<bf16> kcD(csz), vcD(csz), kcP(csz), vcP(csz);
            CK(cudaMemcpy(kcD.data(), al.kc, csz * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(vcD.data(), al.vc, csz * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(S.fa, capfA.data(), QKVG_N * 4, cudaMemcpyHostToDevice));
            CK(cudaMemset(S.pq, 0, 128 * NHEADS * HD * 2));
            { int p0c = pos_t; CK(cudaMemcpy(g_p0d, &p0c, 4, cudaMemcpyHostToDevice)); }
            k_attn_prep_batch<<<dim3(20, 1), 128>>>(S.fa, al.q_norm, al.k_norm, invf_full, al.kind, g_p0d, al.kc, al.vc, S.pq, al.maxseq);
            k_attn_batch<<<dim3(NHEADS, 1), 128>>>(S.pq, S.fa, al.kind, pos_t, al.kc, al.vc, S.pz, al.maxseq);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(kcP.data(), al.kc, csz * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(vcP.data(), al.vc, csz * 2, cudaMemcpyDeviceToHost));
            std::vector<bf16> o(HID), qb(HID), qnw(HD), knw(HD);
            CK(cudaMemcpy(o.data(), S.pz, HID * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(qb.data(), S.pq, HID * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(qnw.data(), al.q_norm, HD * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(knw.data(), al.k_norm, HD * 2, cudaMemcpyDeviceToHost));
            std::vector<float> invh(64);
            CK(cudaMemcpy(invh.data(), invf_full, 64 * 4, cudaMemcpyDeviceToHost));
            std::vector<uint16_t> kcDe(4 * 128 * (pos_t + 1)), vcDe((pos_t + 1) * 512);
            std::vector<uint16_t> kcPe(4 * 128 * (pos_t + 1)), vcPe((pos_t + 1) * 512);
            int S = al.maxseq;
            for (int kvh = 0; kvh < 4; kvh++)
                for (int dd = 0; dd < 128; dd++)
                    for (int sl = 0; sl <= pos_t; sl++) {
                        kcDe[(kvh * 128 + dd) * (pos_t + 1) + sl] = *(uint16_t*)&kcD[(size_t)(kvh * HD + dd) * S + sl];
                        kcPe[(kvh * 128 + dd) * (pos_t + 1) + sl] = *(uint16_t*)&kcP[(size_t)(kvh * HD + dd) * S + sl];
                    }
            for (int sl = 0; sl <= pos_t; sl++)
                for (int j = 0; j < 512; j++) {
                    vcDe[sl * 512 + j] = *(uint16_t*)&vcD[(size_t)sl * 512 + j];
                    vcPe[sl * 512 + j] = *(uint16_t*)&vcP[(size_t)sl * 512 + j];
                }
            int mn = 0, nv = 0, nsh = 0;
            for (int kvh = 0; kvh < 4; kvh++) for (int dd = 0; dd < 128; dd++) { int s0 = (kvh*128+dd)*(pos_t+1)+pos_t; if (kcDe[s0] != kcPe[s0]) nsh++; }
            for (int j = 0; j < 512; j++) if (vcDe[pos_t*512+j] != vcPe[pos_t*512+j]) nv++;
            for (int kvh = 0; kvh < 4; kvh++) for (int dd = 0; dd < 128; dd++) for (int sl = 0; sl < pos_t; sl++) if (kcDe[(kvh*128+dd)*(pos_t+1)+sl] != kcPe[(kvh*128+dd)*(pos_t+1)+sl]) mn++;
            printf("KERNELTEST prep-vs-decode: cur-slot k diffs %d/512, v diffs %d/512, hist-slot k diffs %d\n", nsh, nv, mn);
            FILE* f = fopen("/home/neil/attn_dbg.bin", "wb");
            int hdr[4] = {pos_t, S, P, 0};
            fwrite(hdr, 4, 4, f);
            fwrite(capfA.data(), 4, QKVG_N, f);
            fwrite(qnw.data(), 2, HD, f); fwrite(knw.data(), 2, HD, f);
            fwrite(invh.data(), 4, 64, f);
            fwrite(kcDe.data(), 2, kcDe.size(), f); fwrite(vcDe.data(), 2, vcDe.size(), f);
            fwrite(kcPe.data(), 2, kcPe.size(), f); fwrite(vcPe.data(), 2, vcPe.size(), f);
            fwrite(qb.data(), 2, HID, f);
            fwrite(o.data(), 2, HID, f);
            fwrite(capaA.data(), 2, HID, f);
            fclose(f);
            double md = 0, ma = 0;
            for (int j = 0; j < HID; j++) { double d = fabs((double)b2f(o[j]) - (double)b2f(capaA[j])); if (d > md) md = d; ma += d; }
            printf("KERNELTEST attn_batch exact inputs: max %.5f mean %.6f (dumped)\n", md, ma / HID);
        }
        g_capf = capfB.data(); g_capattn = capaB.data();
        reset_state(); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(seq, ids.data(), (size_t)P * 4, cudaMemcpyHostToDevice));
        int ntok = P - 1, CH = g_pref_ch;
        for (int p0 = 0; p0 < ntok; p0 += CH) {
            int T = ntok - p0; if (T > CH) T = CH;
            bool last = (p0 + CH >= ntok);
            g_cap = last ? capB.data() : nullptr; g_cap_idx = 0; g_cap_mode = last ? 2 : 0;
            { int p0c = p0; CK(cudaMemcpy(g_p0d, &p0c, 4, cudaMemcpyHostToDevice)); }
            pref_chunk(M, S, invf_full, invf_slide, seq, g_p0d, T, 0);
            CK(cudaStreamSynchronize(0));
        }
        g_cap = nullptr; g_cap_mode = 0;
        printf("capB idx=%d\n", g_cap_idx);
        {
            double md = 0, ma = 0, mrel = 0, den = 0;
            for (int j = 0; j < QKVG_N; j++) {
                double d = fabs(capfA[j] - capfB[j]);
                if (d > md) md = d;
                ma += d; den += fabs(capfA[j]);
            }
            printf("L%d raw qkvg (float): max %.6f mean %.6f rel %.2e\n", g_cap_layer, md, ma / QKVG_N, ma / (den + 1e-9));
            md = 0; ma = 0; int nd = 0;
            for (int j = 0; j < HID; j++) {
                double d = fabs((double)b2f(capaA[j]) - (double)b2f(capaB[j]));
                if (d > md) md = d;
                ma += d;
                if (d > 0) nd++;
            }
            printf("L%d attn out: max %.5f mean %.6f ndiff %d/%d\n", g_cap_layer, md, ma / HID, nd, HID);
            for (int h = 0; h < NHEADS; h++) {
                double hm = 0, sa = 0, sb = 0, dot = 0, rat = 0; int nr = 0;
                for (int j = 0; j < HD; j++) {
                    double a = b2f(capaA[h * HD + j]), b = b2f(capaB[h * HD + j]);
                    double d = fabs(a - b);
                    if (d > hm) hm = d;
                    sa += a * a; sb += b * b; dot += a * b;
                    if (fabs(a) > 0.5) { rat += b / a; nr++; }
                }
                printf("  head %2d max %.5f corr %.5f rmsA %.3f rmsB %.3f meanratio %.4f\n", h, hm,
                       dot / (sqrt(sa * sb) + 1e-12), sqrt(sa / HD), sqrt(sb / HD), nr ? rat / nr : 0.0);
            }
            printf("h0 A: "); for (int j = 0; j < 8; j++) printf("%.3f ", b2f(capaA[j])); printf("\nh0 B: ");
            for (int j = 0; j < 8; j++) printf("%.3f ", b2f(capaB[j])); printf("\n");
        }
        g_capf = nullptr; g_capattn = nullptr;
        for (int k = 0; k < 49; k++) {
            char buf[64];
            const char* lbl;
            if (k == 0) lbl = "embed";
            else {
                int i = (k - 1) / 2, w = (k - 1) & 1;
                snprintf(buf, sizeof buf, "L%d %s", i, w ? "post_ffn" : "post_op");
                lbl = buf;
            }
            double md = 0, ma = 0;
            for (int j = 0; j < HID; j++) {
                double d = fabs((double)b2f(capA[k * HID + j]) - (double)b2f(capB[k * HID + j]));
                if (d > md) md = d;
                ma += d;
            }
            printf("%-16s max %.5f mean %.6f%s\n", lbl, md, ma / HID, md > 0.03 ? "   <<<<" : "");
        }
        g_noargmax = 0;
        return 0;
    }
    if (getenv("PREFCHECK")) {
        int P = (int)ids.size();
        g_noargmax = 1;
        std::vector<float> l1(VOCAB), l2(VOCAB);
        reset_state(); CK(cudaDeviceSynchronize());
        for (int i = 0; i < P; i++) {
            int id = ids[i]; CK(cudaMemcpy(seq + (long)i, &id, 4, cudaMemcpyHostToDevice));
            *pin = i; CK(cudaMemcpyAsync(posd, pin, 4, cudaMemcpyHostToDevice, 0));
            step_f(M, S, invf_full, invf_slide, seq, posd, 0, smFull);
            CK(cudaDeviceSynchronize());
        }
        CK(cudaMemcpy(l1.data(), S.logits, VOCAB * 4, cudaMemcpyDeviceToHost));
        reset_state(); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(seq, ids.data(), (size_t)P * 4, cudaMemcpyHostToDevice));
        pref_prompt(M, S, invf_full, invf_slide, seq, P - 1, 0);
        CK(cudaStreamSynchronize(0));
        reset_state(); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(seq, ids.data(), (size_t)P * 4, cudaMemcpyHostToDevice));
        int want_prof = getenv("PREFTIME") != nullptr;
        if (want_prof) { for (int i = 0; i < 32768; i++) cudaEventCreate(&g_pev[i]); g_pn = 0; g_pprof = 1; }
        auto tb = std::chrono::steady_clock::now();
        pref_prompt(M, S, invf_full, invf_slide, seq, P - 1, 0);
        CK(cudaStreamSynchronize(0));
        double pre_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb).count();
        if (want_prof) {
            g_pprof = 0;
            struct PS { const char* n; double sum; int cnt; } ps[16]; int ns = 0;
            for (int i = 0; i < g_pn; i++) {
                float el = 0; cudaEventElapsedTime(&el, g_pev[2 * i], g_pev[2 * i + 1]);
                int j = 0; while (j < ns && strcmp(ps[j].n, g_plbl[i]) != 0) j++;
                if (j == ns) { ps[ns].n = g_plbl[i]; ps[ns].sum = 0; ps[ns].cnt = 0; ns++; }
                ps[j].sum += el; ps[j].cnt++;
            }
            for (int i = 0; i < ns; i++) for (int j = i + 1; j < ns; j++) if (ps[j].sum > ps[i].sum) { auto t2 = ps[i]; ps[i] = ps[j]; ps[j] = t2; }
            printf("PREFTIME P=%d CH=%d total %.2f ms, %d stages\n", P, g_pref_ch, pre_ms, g_pn);
            for (int i = 0; i < ns; i++)
                printf("  %-14s n=%4d sum %8.3f ms  avg %7.2f us\n", ps[i].n, ps[i].cnt, ps[i].sum, ps[i].sum * 1000.0 / ps[i].cnt);
        }
        *pin = P - 1; CK(cudaMemcpyAsync(posd, pin, 4, cudaMemcpyHostToDevice, 0));
        step_f(M, S, invf_full, invf_slide, seq, posd, 0, smFull);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(l2.data(), S.logits, VOCAB * 4, cudaMemcpyDeviceToHost));
        double md = 0, mean = 0; int a1 = 0, a2 = 0;
        for (int j = 0; j < VOCAB; j++) {
            double d = fabs(l1[j] - l2[j]);
            if (d > md) md = d;
            mean += d;
            if (l1[j] > l1[a1]) a1 = j;
            if (l2[j] > l2[a2]) a2 = j;
        }
        mean /= VOCAB;
        { unsigned long long h1 = 0, h2 = 0; for (int j = 0; j < VOCAB; j++) { unsigned u1, u2; memcpy(&u1, &l1[j], 4); memcpy(&u2, &l2[j], 4); h1 = h1 * 131 + u1; h2 = h2 * 131 + u2; } printf("HASH l1=%016llx l2=%016llx\n", h1, h2); }
        printf("PREFCHECK P=%d CH=%d prefill_ms=%.2f (%.0f tok/s prefix) max_abs_diff=%.4f mean_abs=%.5f argmax %d/%d %s\n",
               P, g_pref_ch, pre_ms, (P - 1) / (pre_ms / 1000.0), md, mean, a1, a2, a1 == a2 ? "MATCH" : "DIFF");
        if (getenv("PREFCHECK2")) {
            reset_state(); CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(seq, ids.data(), (size_t)P * 4, cudaMemcpyHostToDevice));
            pref_prompt(M, S, invf_full, invf_slide, seq, P - 1, 0);
            CK(cudaStreamSynchronize(0));
            *pin = P - 1; CK(cudaMemcpyAsync(posd, pin, 4, cudaMemcpyHostToDevice, 0));
            step_f(M, S, invf_full, invf_slide, seq, posd, 0, smFull);
            CK(cudaDeviceSynchronize());
            std::vector<float> l3(VOCAB);
            CK(cudaMemcpy(l3.data(), S.logits, VOCAB * 4, cudaMemcpyDeviceToHost));
            double md2 = 0, mean2 = 0; int nd = 0;
            for (int j = 0; j < VOCAB; j++) { double d = fabs(l2[j] - l3[j]); if (d > md2) md2 = d; mean2 += d; if (d != 0) nd++; }
            printf("PREFCHECK2 pref-vs-pref: max %.5f mean %.6f ndiff %d\n", md2, mean2 / VOCAB, nd);
        }
        g_noargmax = 0;
        return 0;
    }
    if (const char* pf = getenv("PPLFILE")) {
        std::vector<int> toks;
        FILE* fp = fopen(pf, "r");
        if (!fp) { fprintf(stderr, "no %s\n", pf); return 1; }
        int v; while (fscanf(fp, "%d", &v) == 1) toks.push_back(v);
        fclose(fp);
        int N = (int)toks.size();
        int* seqp = nullptr; CK(cudaMalloc(&seqp, (size_t)(N + 2) * 4));
        CK(cudaMemcpy(seqp, toks.data(), (size_t)N * 4, cudaMemcpyHostToDevice));
        int* posp = nullptr; CK(cudaMalloc(&posp, 4));
        int CH = getenv("PPLCHUNK") ? atoi(getenv("PPLCHUNK")) : N;
        g_noargmax = 1;
        std::vector<float> lg(VOCAB);
        double nll = 0; int tot = 0;
        for (int cs = 0; cs < N; cs += CH) {
            int ce = cs + CH; if (ce > N) ce = N;
            int len = ce - cs;
            if (len < 2) break;
            smFull = len < 2048 ? len : 2048;
            reset_state();
            CK(cudaDeviceSynchronize());
            for (int i = 0; i < len - 1; i++) {
                *pin = i; CK(cudaMemcpyAsync(posp, pin, 4, cudaMemcpyHostToDevice, 0));
                step_f(M, S, invf_full, invf_slide, seqp + cs, posp, 0, smFull);
                CK(cudaStreamSynchronize(0));
                CK(cudaMemcpy(lg.data(), S.logits, VOCAB * 4, cudaMemcpyDeviceToHost));
                double mx = -1e30;
                for (int j = 0; j < VOCAB; j++) if (lg[j] > mx) mx = lg[j];
                double sum = 0;
                for (int j = 0; j < VOCAB; j++) sum += exp((double)lg[j] - mx);
                double lse = mx + log(sum);
                double ce1 = lse - lg[toks[cs + i + 1]];
                nll += ce1;
                tot++;
                if (getenv("PPLDUMP")) fprintf(stderr, "pos %d ce %.3f tok %d\n", i, ce1, toks[cs + i + 1]);
            }
        }
        g_noargmax = 0;
        printf("PPL tokens=%d chunk=%d mean_nll=%.5f ppl=%.3f\n", tot, CH, nll / tot, exp(nll / tot));
        return 0;
    }
    if (getenv("SERVE")) {
        setvbuf(stdout, nullptr, _IOLBF, 0);
        cudaStream_t cs; CK(cudaStreamCreate(&cs));
        int* seqv = nullptr; CK(cudaMalloc(&seqv, 2052 * 4));
        int* posv = nullptr; CK(cudaMalloc(&posv, 4));
        char* line = nullptr; size_t cap = 0;
        while (getline(&line, &cap, stdin) > 0) {
            if (line[0] != 'R') continue;
            char* p = line + 1;
            int maxgen = (int)strtol(p, &p, 10);
            int np = (int)strtol(p, &p, 10);
            std::vector<int> pr; pr.reserve(np);
            for (int i = 0; i < np; i++) pr.push_back((int)strtol(p, &p, 10));
            if (np < 1) { printf("E\n"); continue; }
            if (np + maxgen > 2048) maxgen = 2048 - np;
            if (maxgen < 1) { printf("E\n"); continue; }
            CK(cudaMemset(seqv, 0, 2052 * 4));
            reset_state();
            smFull = np + maxgen < 2048 ? np + maxgen : 2048;
            g_noargmax = 0;
            auto t0 = std::chrono::steady_clock::now();
            if (g_pref && np > 1) {
                CK(cudaMemcpyAsync(seqv, pr.data(), (size_t)np * 4, cudaMemcpyHostToDevice, cs));
                pref_prompt(M, S, invf_full, invf_slide, seqv, np - 1, cs);
                CK(cudaStreamSynchronize(cs));
                *pin = np - 1; CK(cudaMemcpyAsync(posv, pin, 4, cudaMemcpyHostToDevice, cs));
                step_f(M, S, invf_full, invf_slide, seqv, posv, cs, smFull);
                CK(cudaStreamSynchronize(cs));
            } else {
                for (int i = 0; i < np; i++) {
                    CK(cudaMemcpyAsync(seqv + i, &pr[i], 4, cudaMemcpyHostToDevice, cs));
                    *pin = i; CK(cudaMemcpyAsync(posv, pin, 4, cudaMemcpyHostToDevice, cs));
                    step_f(M, S, invf_full, invf_slide, seqv, posv, cs, smFull);
                    CK(cudaStreamSynchronize(cs));
                }
            }
            int tok = 0;
            CK(cudaMemcpy(&tok, seqv + np, 4, cudaMemcpyDeviceToHost));
            auto ms = [&]() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
            printf("F %d %.2f\n", tok, ms());
            cudaGraph_t gg = nullptr; cudaGraphExec_t ge = nullptr;
            CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
            step_f(M, S, invf_full, invf_slide, seqv, posv, cs, smFull);
            CK(cudaStreamEndCapture(cs, &gg));
            CK(cudaGraphInstantiate(&ge, gg, 0));
            int gen = 1, posh = np;
            while (gen < maxgen) {
                CK(cudaGraphLaunch(ge, cs));
                CK(cudaStreamSynchronize(cs));
                posh++;
                CK(cudaMemcpy(&tok, seqv + posh, 4, cudaMemcpyDeviceToHost));
                printf("T %d %.2f\n", tok, ms());
                gen++;
            }
            CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(gg));
            printf("E\n");
            fflush(stdout);
        }
        return 0;
    }
    reset_state(); prefill();
    // ungraphed decode reference
    cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0, 0);
    for (int g = 0; g < genlen; g++) {
        *pin = (int)ids.size() + g; CK(cudaMemcpyAsync(posd, pin, 4, cudaMemcpyHostToDevice, 0));
        step_f(M, S, invf_full, invf_slide, seq, posd, 0, smFull);
        CK(cudaStreamSynchronize(0));
    }
    cudaEventRecord(ev1, 0);
    CK(cudaDeviceSynchronize());
    float ms = 0; cudaEventElapsedTime(&ms, ev0, ev1);
    std::vector<int> out(maxlen + 2);
    CK(cudaMemcpy(out.data(), seq, (maxlen + 2) * 4, cudaMemcpyDeviceToHost));
    printf("fused ungraphed: gen %d in %.1f ms -> %.1f tok/s (%.3f ms/token)\n",
           genlen, ms, genlen / (ms / 1000.0), ms / genlen);

    // graph
    reset_state(); prefill();
    int P = (int)ids.size(); CK(cudaMemcpy(posd, &P, 4, cudaMemcpyHostToDevice));
    cudaStream_t cs; CK(cudaStreamCreate(&cs));
    cudaGraph_t graph = nullptr; cudaGraphExec_t gexec = nullptr;
    int prof = getenv("PROF") != nullptr;
    if (prof) for (int i = 0; i < 512; i++) cudaEventCreate(&g_ev[i]);
    CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
    if (prof) { g_prof = 1; g_nev = 0; }
    step_f(M, S, invf_full, invf_slide, seq, posd, cs, smFull);
    if (prof) g_prof = 0;
    CK(cudaStreamEndCapture(cs, &graph));
    CK(cudaGraphInstantiate(&gexec, graph, 0));
    CK(cudaStreamSynchronize(cs));
    cudaEventRecord(ev0, cs);
    for (int g = 0; g < genlen; g++) CK(cudaGraphLaunch(gexec, cs));
    cudaEventRecord(ev1, cs);
    CK(cudaStreamSynchronize(cs));
    float ms2 = 0; cudaEventElapsedTime(&ms2, ev0, ev1);
    std::vector<int> out2(maxlen + 2);
    CK(cudaMemcpy(out2.data(), seq, (maxlen + 2) * 4, cudaMemcpyDeviceToHost));
    int mism = 0;
    for (int i = 0; i < genlen; i++) if (out2[ids.size() + i] != out[ids.size() + i]) mism++;
    printf("fused GRAPH:     gen %d in %.1f ms -> %.1f tok/s (%.3f ms/token) mismatch=%d\n",
           genlen, ms2, genlen / (ms2 / 1000.0), ms2 / genlen, mism);
    if (prof) {
        CK(cudaStreamSynchronize(cs));
        struct Stat { const char* n; double ksum; double gsum; int cnt; } st_[32];
        int ns = 0;
        int nodes = g_nev / 2;
        for (int i = 0; i < nodes; i++) {
            float k = 0, g = 0;
            cudaEventElapsedTime(&k, g_ev[2 * i], g_ev[2 * i + 1]);
            if (i + 1 < nodes) cudaEventElapsedTime(&g, g_ev[2 * i + 1], g_ev[2 * i + 2]);
            const char* nm = g_lbl[i];
            int j = 0;
            while (j < ns && strcmp(st_[j].n, nm) != 0) j++;
            if (j == ns) { st_[ns].n = nm; st_[ns].ksum = st_[ns].gsum = 0; st_[ns].cnt = 0; ns++; }
            st_[ns].ksum += k * 1000.0; st_[ns].gsum += g * 1000.0; st_[ns].cnt++;
        }
        for (int i = 0; i < ns; i++)
            for (int j = i + 1; j < ns; j++)
                if (st_[j].ksum > st_[i].ksum) { auto t = st_[i]; st_[i] = st_[j]; st_[j] = t; }
        double tk = 0, tg = 0;
        printf("PROFILE (last graph launch, %d nodes):\n", nodes);
        for (int i = 0; i < ns; i++) {
            tk += st_[i].ksum; tg += st_[i].gsum;
            if (st_[i].cnt > 0)
                printf("  %-11s n=%3d  kernel avg %7.2f us  sum %8.3f ms  gap avg %5.2f us\n",
                       st_[i].n, st_[i].cnt, st_[i].ksum / st_[i].cnt, st_[i].ksum / 1000.0, st_[i].gsum / st_[i].cnt);
        }
        printf("  TOTAL kernels %.3f ms, gaps %.3f ms, nodes %d -> %.3f ms\n", tk / 1000.0, tg / 1000.0, nodes, (tk + tg) / 1000.0);
        return 0;
    }
    for (int mode = 1; mode <= 3; mode++) {
        reset_state(); prefill();
        g_mode = mode;
        CK(cudaMemcpy(posd, &P, 4, cudaMemcpyHostToDevice));
        cudaGraph_t g2 = nullptr; cudaGraphExec_t e2 = nullptr;
        CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
        step_f(M, S, invf_full, invf_slide, seq, posd, cs, smFull);
        CK(cudaStreamEndCapture(cs, &g2));
        CK(cudaGraphInstantiate(&e2, g2, 0));
        CK(cudaStreamSynchronize(cs));
        cudaEventRecord(ev0, cs);
        for (int g = 0; g < genlen; g++) CK(cudaGraphLaunch(e2, cs));
        cudaEventRecord(ev1, cs);
        CK(cudaStreamSynchronize(cs));
        float m2 = 0; cudaEventElapsedTime(&m2, ev0, ev1);
        printf("ablation %s: %.3f ms/token\n", mode == 1 ? "small-kernels-only" : mode == 2 ? "gemvs-only" : "all-except-attn", m2 / genlen);
        g_mode = 0;
    }
    if (getenv("MICRO")) {
        // prepare: run prefill so state valid
        reset_state(); prefill();
        int P0 = (int)ids.size(); CK(cudaMemcpy(posd, &P0, 4, cudaMemcpyHostToDevice));
        auto timeit = [&](const char* nm, auto fn, int iters) {
            cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
            for (int i = 0; i < 20; i++) fn();
            CK(cudaDeviceSynchronize());
            cudaEventRecord(a);
            for (int i = 0; i < iters; i++) fn();
            cudaEventRecord(b); CK(cudaEventSynchronize(b));
            float m; cudaEventElapsedTime(&m, a, b);
            printf("  %-16s %7.2f us\n", nm, m * 1000.0f / iters);
            cudaEventDestroy(a); cudaEventDestroy(b);
        };
        Layer& l0 = M.L[0];  // conv layer
        Layer& l2 = M.L[2];  // full attn layer
        Layer& l4 = M.L[4];  // sliding attn layer
        int sm = smFull;
        timeit("k_post", [&]{ k_post<<<1, 512>>>(S.h, S.fc, l0.post_op, l0.ffn_norm, EPS, S.x); }, 1000);
        timeit("k_rmsnorm_b2b", [&]{ k_rmsnorm_b2b<<<1, 256>>>(S.h, l0.op_norm, HID, EPS, S.x); }, 1000);
        timeit("k_conv_step", [&]{ k_conv_step<<<8, 256>>>(S.fa, l0.conv_state, l0.conv_w, HID, S.g); }, 1000);
        timeit("k_attn_fused(full)", [&]{ k_attn_fused<<<NHEADS, 1024, 5 * sm * 4>>>(S.fa, S.fa+2048, S.fa+2560, l2.q_norm, l2.k_norm, invf_full, 1, posd, S.fa + 3072, S.attn, l2.kc, l2.vc, l2.maxseq); }, 1000);
        timeit("k_attn_fused(slide)", [&]{ k_attn_fused<<<NHEADS, 1024, 5 * SWA * 4>>>(S.fa, S.fa+2048, S.fa+2560, l4.q_norm, l4.k_norm, invf_full, 2, posd, S.fa + 3072, S.attn, l4.kc, l4.vc, l4.maxseq); }, 1000);
        timeit("k_embed_gather", [&]{ k_embed_gather_g<<<HID / 256, 256>>>(M.embed, seq, posd, S.h); }, 1000);
        timeit("k_argmax", [&]{ k_argmax_seq<<<1, 256>>>(S.logits, VOCAB, seq, posd); }, 1000);
        timeit("k_silu_mul", [&]{ k_silu_mul<<<(INTER + 255) / 256, 256>>>(S.fa, S.fa + INTER, INTER, S.act); }, 1000);
        timeit("k_inc", [&]{ k_inc<<<1, 1>>>(posd); }, 1000);
        return 0;
    }
    printf("GEN_IDS:");
    for (int i = 0; i < genlen; i++) printf("%s%d", i ? "," : "", out2[ids.size() + i]);
    printf("\n");
    return 0;
}
