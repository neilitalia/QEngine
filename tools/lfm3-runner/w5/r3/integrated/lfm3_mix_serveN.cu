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
#include <array>
#include <algorithm>
#include <type_traits>
#include "common/load_safetensors.h"

typedef __nv_bfloat16 bf16;
#define CK(x) do { cudaError_t _e=(x); if (_e != cudaSuccess) { fprintf(stderr, "CUDA error %s @ %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); exit(1);} } while(0)
__host__ __device__ static inline float b2f(bf16 v) { return __bfloat162float(v); }
__host__ __device__ static inline bf16 f2b(float v) { return __float2bfloat16(v); }

static const int HID = 2048, INTER = 7680, NLAYERS = 24, NHEADS = 16, NKV = 4, HD = 128, VOCAB = 128000;
#define SLOTMIX_MAX_SLOTS 64
static const float EPS = 1e-5f;
static const int SWA = 256;
#define KV4_ROW 72  // 128 dims at 4 bits (64 B) + 4 fp16 group scales (8 B)
#define KV4_ROW_S8 68  // [r3/history] KV4_SCALE8: 64 B nibbles + 4 x 8-bit FP8(E4M3) group scales
#define KV4_ROW_S12 70 // [r3/history] KV4_SCALE12: 64 B nibbles + 4 x 12-bit (4e/8m) group scales
#define KV4_ROW_S14 71 // [r3/history] KV4_SCALE14: 64 B nibbles + 4 x 14-bit (4e/10m) group scales
static int g_kv4_s8 = 0;  // KV4_SCALE8 env guard: 0=base 72B fp16 scales, 1=68B fp8 scales
static int g_kv4_s12 = 0; // KV4_SCALE12 env guard: 0=off, 1=70B row (4x 12-bit scales)
static int g_kv4_s14 = 0; // KV4_SCALE14 env guard: 0=off, 1=71B row (4x 14-bit scales, fp16 precision)
static int g_kv4_grp_shift = 0;  // KV4_COARSE=64 ->1 (2 fp16 scales/128), =128 ->2 (1 fp16 scale/128)
__device__ int d_kv4_s8 = 0;
__device__ int d_kv4_s12 = 0;
__device__ int d_kv4_s14 = 0;
__device__ int d_kv4_grp_shift = 0;
__device__ int d_kv4_row = KV4_ROW;
// 12-bit non-negative scale: custom 4-bit exp (bias 12) + 8-bit mantissa, subnormal down to 2^-19.
// Range ~2e-6..32, relative precision ~0.2% (0.1% half-step); 4x tighter than fp16[5e7m].
__device__ __forceinline__ uint16_t kv_s12_enc(float x) {
    if (!(x > 0.f)) return 0;
    uint32_t fb = __float_as_uint(x);
    int e = (int)((fb >> 23) & 0xff) - 127;
    if (e < -11) {
        int q = (int)rintf(x * 524288.0f);
        if (q < 0) q = 0; if (q > 255) q = 255;
        return (uint16_t)q;
    }
    uint32_t m = fb & 0x7fffffu;
    uint32_t m8 = m >> 15;
    uint32_t rem = m & ((1u << 15) - 1);
    if (rem > (1u << 14) || (rem == (1u << 14) && (m8 & 1u))) {
        m8++; if (m8 == 256) { m8 = 0; e++; }
    }
    int E = e + 12;
    if (E > 15) { E = 15; m8 = 255; }
    if (E < 1) {
        int q = (int)rintf(x * 524288.0f);
        if (q < 0) q = 0; if (q > 255) q = 255;
        return (uint16_t)q;
    }
    return (uint16_t)((E << 8) | (int)m8);
}
__device__ __forceinline__ float kv_s12_dec(uint16_t v) {
    int E = (v >> 8) & 15, M = v & 255;
    if (E == 0) return (float)M * (1.0f / 524288.0f);
    uint32_t bits = ((uint32_t)(E + 115) << 23) | ((uint32_t)M << 15);
    return __uint_as_float(bits);
}
// Split 6-byte scale row layout for KV4_SCALE12: hi[4] = top 8 bits (E<<4 | M>>4),
// lo[2] = packed low nibbles for groups (0,1) and (2,3). Faster decode: 2 byte loads/group.
__device__ __forceinline__ void kv_s12_pack4(uint8_t* dst, const float* sc) {
    uint8_t nib[4];
    #pragma unroll
    for (int g = 0; g < 4; g++) {
        uint16_t v = kv_s12_enc(sc[g]);
        dst[g] = (uint8_t)((v >> 4) & 0xffu);
        nib[g] = (uint8_t)(v & 15u);
    }
    dst[4] = (uint8_t)(nib[0] | (nib[1] << 4));
    dst[5] = (uint8_t)(nib[2] | (nib[3] << 4));
}
__device__ __forceinline__ float kv_s12_get(const uint8_t* srow, int grp) {
    uint8_t hi = srow[grp];
    uint8_t nib = (grp < 2) ? (srow[4] >> (4 * grp)) : (srow[5] >> (4 * (grp - 2)));
    uint16_t v = (uint16_t)(((uint16_t)hi << 4) | (nib & 0x0fu));
    return kv_s12_dec(v);
}
// 14-bit non-negative scale: 4-bit exp (bias 12) + 10-bit mantissa = same precision as fp16.
// Split 7-byte layout: hi[4] = (E<<4)|(M>>6), low24 = packed low 6 bits per group.
__device__ __forceinline__ uint16_t kv_s14_enc(float x) {
    if (!(x > 0.f)) return 0;
    uint32_t fb = __float_as_uint(x);
    int e = (int)((fb >> 23) & 0xff) - 127;
    if (e < -11) {
        int q = (int)rintf(x * 2097152.0f);
        if (q < 0) q = 0; if (q > 1023) q = 1023;
        return (uint16_t)q;
    }
    uint32_t m = fb & 0x7fffffu;
    uint32_t m10 = m >> 13;
    uint32_t rem = m & ((1u << 13) - 1);
    if (rem > (1u << 12) || (rem == (1u << 12) && (m10 & 1u))) {
        m10++; if (m10 == 1024) { m10 = 0; e++; }
    }
    int E = e + 12;
    if (E > 15) { E = 15; m10 = 1023; }
    if (E < 1) {
        int q = (int)rintf(x * 2097152.0f);
        if (q < 0) q = 0; if (q > 1023) q = 1023;
        return (uint16_t)q;
    }
    return (uint16_t)((E << 10) | (int)m10);
}
__device__ __forceinline__ float kv_s14_dec(uint16_t v) {
    int E = (v >> 10) & 15, M = v & 1023;
    if (E == 0) return (float)M * (1.0f / 2097152.0f);
    uint32_t bits = ((uint32_t)(E + 115) << 23) | ((uint32_t)M << 13);
    return __uint_as_float(bits);
}
__device__ __forceinline__ void kv_s14_pack4(uint8_t* dst, const float* sc) {
    uint32_t low = 0;
    #pragma unroll
    for (int g = 0; g < 4; g++) {
        uint16_t v = kv_s14_enc(sc[g]);
        dst[g] = (uint8_t)((v >> 6) & 0xffu);
        low |= ((uint32_t)(v & 63u)) << (6 * g);
    }
    dst[4] = (uint8_t)(low & 0xffu);
    dst[5] = (uint8_t)((low >> 8) & 0xffu);
    dst[6] = (uint8_t)((low >> 16) & 0xffu);
}
__device__ __forceinline__ float kv_s14_get(const uint8_t* srow, int grp) {
    uint32_t low = (uint32_t)srow[4] | ((uint32_t)srow[5] << 8) | ((uint32_t)srow[6] << 16);
    uint16_t v = (uint16_t)(((uint32_t)srow[grp] << 6) | ((low >> (6 * grp)) & 63u));
    return kv_s14_dec(v);
}
__device__ __forceinline__ uint8_t kv_s8_enc(float x) {
    // OCP FP8 E4M3 (non-negative scales): 1 sign(0), 4 exp bias 7, 3 mantissa; max 448.
    if (!(x > 0.f)) return 0;
    if (x >= 448.f) return 0x7E;
    uint32_t fb = __float_as_uint(x);
    int e = (int)((fb >> 23) & 0xff) - 127;
    if (e < -6) {  // subnormal: units of 2^-9, 0..7
        int q = (int)rintf(x * 512.0f);
        if (q < 0) q = 0; if (q > 7) q = 7;
        return (uint8_t)q;
    }
    uint32_t m = fb & 0x7fffffu;
    uint32_t m3 = m >> 20;
    uint32_t rem = m & ((1u << 20) - 1);
    if (rem > (1u << 19) || (rem == (1u << 19) && (m3 & 1u))) {
        m3++; if (m3 == 8) { m3 = 0; e++; }
    }
    int qe = e + 7;
    if (qe > 15) { qe = 15; m3 = 6; }  // clamp to max finite 448 (0x7E)
    return (uint8_t)((qe << 3) | (int)m3);
}
__device__ __forceinline__ float kv_s8_dec(uint8_t b) {
    int e = (b >> 3) & 15, m = b & 7;
    if (e == 0) return (float)m * (1.0f / 512.0f);
    if (e == 15 && m == 7) return 448.f;
    uint32_t bits = ((uint32_t)(e + 120) << 23) | ((uint32_t)m << 20);
    return __uint_as_float(bits);
}
__device__ __forceinline__ float kv4d_get_scale(const uint8_t* row, const uint8_t* srow, int grp) {
    if (d_kv4_s14) return kv_s14_get(srow, grp);
    if (d_kv4_s12) return kv_s12_get(srow, grp);
    if (d_kv4_s8) return kv_s8_dec(row[64 + grp]);
    int idx = grp >> d_kv4_grp_shift;
    return __half2float(reinterpret_cast<const __half*>(row + 64)[idx]);
}
__device__ __forceinline__ int kv4d_split_sb() { return d_kv4_s14 ? 7 : 6; }
__device__ __forceinline__ bool kv4d_split_mode() { return d_kv4_s12 || d_kv4_s14; }
#define FEAT_RING 4096  // drafter feature history ring (LD_WIN=2048, extra slack for verify rows)
// [r3/history] FEAT_Q8: symmetric int8 feature ring, one fp32 scale per 128-channel group
// (16 groups per 2048-wide tap row). Row = 2048 int8 data + 16*4 B scales = 2112 B
// vs 4096 B bf16: ~48->24.75 MiB/slot. Guarded by FEAT_Q8 env; default path unchanged.
#define FEAT_Q8_ROW 2112
#define FEAT_Q8_NGRP 16
#define FEAT_Q8_GSZ 128
static int g_feat_q8 = 0;
static int g_feat_ring_n = FEAT_RING;
static int g_draft_share = 0;  // [r3/history] DRAFT_SHARE=1: alias per-slot drafter scratch to slot 0
static int g_early_kvfree = 0; // [r3/history] EARLY_KVFREE=1: free template M KV/staging before per-slot alloc peak
__device__ int d_feat_q8 = 0;
static int g_kv4 = 0;
static int g_kv4_direct = 0;  // KVQ4_DIRECT: packed-4bit attention without BF16 staging
static int g_kv4_mq = 32;     // KV4_MQ: prefill attention queries/CTA (32=optimized QG32, <32=legacy QG16)
static int g_kv4_xpk = 0;     // KVQ4_XPK: allow T==48 hyb48 Q8 GEMM/xpk4 verify path under KV4 (optional)
static int g_kv4_slideb = 0;  // KVQ4_SLIDEB: use batched smallN/smallN4 for multi-slot sliding attention under KV4
__device__ int d_feat_mask = 0;
__device__ int d_feat_ring = 0;  // [r3/history] generic feature ring size (modulo index when non-pow2)
__device__ __forceinline__ int feat_pos(int p) {
    if (d_feat_mask) return p & d_feat_mask;
    if (d_feat_ring) return p % d_feat_ring;
    return p;
}
static const int QKVG_N = 2048 + 512 + 512 + 16;   // merged q,k,v,gate rows
static const int W13_N = 2 * INTER;                  // merged w1,w3 rows
static const int LT[NLAYERS] = {0,0,1,0,2,0,1,0,2,0,1,0,2,0,1,0,2,0,1,0,2,0,1,0};

static void (*g_repack)(const int32_t*, const void*, int, int, void*, void*);
static void (*g_gemv_s)(const void*, const void*, int, int, const void*, float*, int, void*);
static void (*g_glu)(const void*, const void*, int, int, const void*, float*, int, int);
static int (*g_skinny)(const void*, const void*, int, int, const void*, float*, int, int);
static void (*g_glu_s)(const void*, const void*, int, int, const void*, float*, int, int, void*);
static void (*g_gemm_s)(const void*, const void*, int, int, const void*, float*, int, void*);
static void (*g_repack_q8)(const int32_t*, const void*, int, int, void*, void*);
static void (*g_gemv_q8_s)(const void*, const void*, int, int, const void*, float*, int, int, void*);
static void (*g_gemm_q8)(const void*, const void*, int, int, const void*, float*, int, int, int, int);
static void (*g_gemm_w4_i8)(const void*, const void*, int, int, const void*, float*, int, int, int, int);
static void (*g_gemm_w4_i8_glu)(const void*, const void*, int, int, const void*, void*, int, int, int, int);
static void (*g_gemm_d8)(const void*, const void*, int, int, const bf16*, float*, int);
// [w5/r2/graphs] libqengine exports the internal C++ gemm_* entry points with an explicit
// cudaStream_t argument, while the C wrappers qe_gemm_q8/qe_gemm_w4_i8/qe_gemm_d8 hardcode
// stream 0 (legacy) and therefore cannot be captured into a CUDA graph. Rebuild the exact
// internal W4 argument layout and call those exported symbols directly so the same kernels
// run on our stream (capturable), falling back to the C wrappers if symbols are absent.
struct QeW4 {
    const void* q = nullptr;
    const void* s = nullptr;
    int n = 0, k = 0;
    bool glu = false;
    int bits = 4;
};
static_assert(sizeof(QeW4) == 32, "QeW4 layout must match libqengine W4");
typedef void (*qe_gemm_w4_st_fn)(const QeW4&, const bf16*, int, float*, int, int, void*);
typedef void (*qe_gemm_w4_i8_st_fn)(const QeW4&, const bf16*, int, float*, int, int, void*, int, int, int);
typedef void (*qe_gemm_d8_st_fn)(const QeW4&, const bf16*, int, float*, int, int, void*);
static qe_gemm_w4_st_fn g_qe_gemm_w4_st = nullptr;
static qe_gemm_w4_i8_st_fn g_qe_gemm_w4_i8_st = nullptr;
static qe_gemm_d8_st_fn g_qe_gemm_d8_st = nullptr;
// [headfuse] qe_gemm_d8_quant/run (C++ mangled symbols in libqengine.so): let us run the exact
// W4A8 quantization on our own stream and feed our fused head+argmax kernel.
static void (*g_d8_quant)(const bf16*, int, int, int, int8_t*, float*, void*);
static int g_hyb = -1;
static inline int hyb_on() { if (g_hyb < 0) g_hyb = getenv("LDHYB") ? atoi(getenv("LDHYB")) : 1; return g_hyb; }
static void load_lib(const char* p) {
    void* h = dlopen(p, RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen %s: %s\n", p, dlerror()); exit(1); }
    g_repack = (decltype(g_repack))dlsym(h, "qe_repack_w4");
    g_gemv_s = (decltype(g_gemv_s))dlsym(h, "qe_gemv_w4_s");
    g_glu = (decltype(g_glu))dlsym(h, "qe_gemv_w4g");
    g_skinny = (decltype(g_skinny))dlsym(h, "qe_skinny_w4");
    g_glu_s = (decltype(g_glu_s))dlsym(h, "qe_gemv_w4g_s");
    g_gemm_s = (decltype(g_gemm_s))dlsym(h, "qe_gemm_w4_s");
    g_repack_q8 = (decltype(g_repack_q8))dlsym(h, "qe_repack_q8");
    g_gemv_q8_s = (decltype(g_gemv_q8_s))dlsym(h, "qe_gemv_q8_s");
    g_gemm_q8 = (decltype(g_gemm_q8))dlsym(h, "qe_gemm_q8");
    g_gemm_w4_i8 = (decltype(g_gemm_w4_i8))dlsym(h, "qe_gemm_w4_i8");
    g_gemm_w4_i8_glu = (decltype(g_gemm_w4_i8_glu))dlsym(h, "qe_gemm_w4_i8_glu");
    g_gemm_d8 = (decltype(g_gemm_d8))dlsym(h, "qe_gemm_d8");
    g_qe_gemm_w4_st = (decltype(g_qe_gemm_w4_st))dlsym(h, "_Z7gemm_w4RK2W4PK13__nv_bfloat16iPfiiP11CUstream_st");
    g_qe_gemm_w4_i8_st = (decltype(g_qe_gemm_w4_i8_st))dlsym(h, "_Z10gemm_w4_i8RK2W4PK13__nv_bfloat16iPfiiP11CUstream_stiii");
    g_qe_gemm_d8_st = (decltype(g_qe_gemm_d8_st))dlsym(h, "_Z7gemm_d8RK2W4PK13__nv_bfloat16iPfiiP11CUstream_st");
    if (g_qe_gemm_w4_st && g_qe_gemm_w4_i8_st && g_qe_gemm_d8_st)
        fprintf(stderr, "[qeabi] stream-explicit gemm symbols loaded\n");
    else
        fprintf(stderr, "[qeabi] WARNING: stream-explicit gemm symbols missing; graph capture limited\n");
    g_d8_quant = (decltype(g_d8_quant))dlsym(h, "_Z13gemm_d8_quantPK13__nv_bfloat16iiiPaPfP11CUstream_st");
    if (!g_repack || !g_gemv_s) { fprintf(stderr, "symbols missing in %s\n", p); exit(1); }
    if (!g_repack_q8 || !g_gemv_q8_s || !g_gemm_q8) { fprintf(stderr, "q8 symbols missing in %s\n", p); exit(1); }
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
// [r3/history] FEAT_Q8 helpers: one warp owns one 128-channel group (32 lanes x 4 values).
// Quantize 4 bf16 values held by this lane to signed int8 with group absmax scale;
// returns packed 4 bytes and the shared group scale (identical in all lanes).
__device__ __forceinline__ uint32_t feat_q8_pack4(const bf16 v[4], float& sc_out) {
    float mx = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; j++) mx = fmaxf(mx, fabsf(b2f(v[j])));
    mx = warp_maxf(mx);
    mx = __shfl_sync(0xffffffffu, mx, 0);
    float sc = mx * (1.0f / 127.0f);
    uint32_t w = 0;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        int q = (sc > 0.f) ? (int)fminf(fmaxf(rintf(b2f(v[j]) / sc), -127.f), 127.f) : 0;
        w |= ((uint32_t)(uint8_t)(int8_t)q) << (8 * j);
    }
    sc_out = sc;
    return w;
}
// Normalize one quantized tap row (RMS without weight) into xout[0..LD_D-1].
// Same RMS formula as k_ld_taps_norm; uses 8 warps, each owning groups warp and warp+8.
__device__ __forceinline__ void ld_taps_row_q8(const uint8_t* qrow, bf16* xout, int tid, float* ws) {
    int warp = tid >> 5, lane = tid & 31;
    const float* scs = reinterpret_cast<const float*>(qrow + HID);
    int8_t qv[8]; float sv[2];
    float s = 0.f;
    #pragma unroll
    for (int u = 0; u < 2; u++) {
        int g = warp + u * 8;
        float sc = scs[g];
        uint32_t w = *(const uint32_t*)(qrow + g * 128 + lane * 4);
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int8_t q = (int8_t)((w >> (8 * j)) & 0xffu);
            qv[u * 4 + j] = q;
            float v = (float)q * sc;
            s += v * v;
        }
        sv[u] = sc;
    }
    s = warp_sum(s);
    if (lane == 0) ws[warp] = s;
    __syncthreads();
    float tot = 0.f;
    #pragma unroll
    for (int q = 0; q < 8; q++) tot += ws[q];
    float r = rsqrtf(tot / (float)HID + 1e-6f);
    #pragma unroll
    for (int u = 0; u < 2; u++) {
        int g = warp + u * 8;
        bf16 o[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) o[j] = f2b((float)qv[u * 4 + j] * sv[u] * r);
        *(uint2*)(xout + g * 128 + lane * 4) = *(const uint2*)o;
    }
    __syncthreads();
}
__device__ int d_kvq4 = 0;  // 0=off, 1=packed 4-bit KV (full layers), 2=fake-quant BF16 test
__device__ __forceinline__ float kvq4_deq(float x, float absmax) {
    if (!(absmax > 1e-12f) || !isfinite(x)) return 0.f;
    float sc = absmax * (1.0f / 7.5f);
    float q = rintf(x / sc + 7.5f);
    q = fminf(fmaxf(q, 0.f), 15.f);
    return (q - 7.5f) * sc;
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
__device__ __forceinline__ void xpk4_put_pair0(__half* xpk4, int kps, int tok, int k, bf16 a, bf16 b) {
    const int chunk = tok >> 3, t8 = tok & 7, kp = k >> 5, tt = (k & 7) >> 1, word = (k >> 3) & 3;
    const size_t idx = ((((size_t)chunk * kps + kp) * 32 + t8 * 4 + tt) * 4 + word) * 2;
    *reinterpret_cast<uint32_t*>(xpk4 + idx) = h2_from_bf16_pair_v2(a, b);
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
    }
    __syncthreads();
    if (kind == 1 && d_kvq4 == 2) {
        if (tid < 128) {
            float km = warp_maxf(fabsf(ksh[tid])); km = __shfl_sync(0xffffffffu, km, 0);
            float vm = warp_maxf(fabsf(vsh[tid])); vm = __shfl_sync(0xffffffffu, vm, 0);
            ksh[tid] = kvq4_deq(ksh[tid], km);
            vsh[tid] = kvq4_deq(vsh[tid], vm);
        }
        __syncthreads();
    }
    if ((h & 3) == 0) {
        if (tid < 128) vc[slot * (NKV * HD) + kvh * HD + tid] = f2b(vsh[tid]);
        if (tid < 64) {
            kcT[(kvh * HD + tid) * S + slot] = f2b(ksh[tid]);
            kcT[(kvh * HD + tid + 64) * S + slot] = f2b(ksh[tid + 64]);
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
static int g_tap_n = 5;
static int g_ld_post23 = 0;
static int* g_p0d = nullptr;
__global__ void k_feat_cap1(const bf16* h, bf16* feat, const int* posd, int k) {
    int p = *posd;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < HID; j += gridDim.x * blockDim.x)
        feat[((size_t)p * 5 + k) * HID + j] = h[j];
}
__global__ void k_feat_capb(const bf16* ph, int T, const int* p0d, int k, int nt, bf16* feat) {
    int t = blockIdx.x;
    int p0 = *p0d;
    int pos = feat_pos(p0 + t);
    if (d_feat_q8) {
        int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
        uint8_t* qrow = reinterpret_cast<uint8_t*>(feat) + ((size_t)pos * nt + k) * FEAT_Q8_ROW;
        float* scs = reinterpret_cast<float*>(qrow + HID);
        const bf16* phb = ph + (size_t)t * HID;
        #pragma unroll
        for (int u = 0; u < 2; u++) {
            int g = warp + u * 8;
            uint2 vv = *(const uint2*)(phb + g * 128 + lane * 4);
            const bf16* vp = (const bf16*)&vv;
            bf16 vb[4] = {vp[0], vp[1], vp[2], vp[3]};
            float sc; uint32_t wq = feat_q8_pack4(vb, sc);
            *(uint32_t*)(qrow + g * 128 + lane * 4) = wq;
            if (lane == 0) scs[g] = sc;
        }
        return;
    }
    for (int j = threadIdx.x; j < HID; j += blockDim.x)
        feat[((size_t)pos * nt + k) * HID + j] = ph[(size_t)t * HID + j];
}

// [smalls] multi-slot tap capture: one launch for all N slots (grid (VT, N))
__global__ void k_feat_capb_multi(const bf16* __restrict__ ph, const int* __restrict__ p0arr, int VT,
                                  int k, int nt, bf16* const* __restrict__ featptrs) {
    int t = blockIdx.x, s = blockIdx.y;
    int p0 = p0arr[s];
    bf16* feat = featptrs[s];
    int pos = feat_pos(p0 + t);
    if (d_feat_q8) {
        int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
        uint8_t* qrow = reinterpret_cast<uint8_t*>(feat) + ((size_t)pos * nt + k) * FEAT_Q8_ROW;
        float* scs = reinterpret_cast<float*>(qrow + HID);
        const bf16* phb = ph + (size_t)(s * VT + t) * HID;
        #pragma unroll
        for (int u = 0; u < 2; u++) {
            int g = warp + u * 8;
            uint2 vv = *(const uint2*)(phb + g * 128 + lane * 4);
            const bf16* vp = (const bf16*)&vv;
            bf16 vb[4] = {vp[0], vp[1], vp[2], vp[3]};
            float sc; uint32_t wq = feat_q8_pack4(vb, sc);
            *(uint32_t*)(qrow + g * 128 + lane * 4) = wq;
            if (lane == 0) scs[g] = sc;
        }
        return;
    }
    for (int j = threadIdx.x; j < HID; j += blockDim.x)
        feat[((size_t)pos * nt + k) * HID + j] = ph[(size_t)(s * VT + t) * HID + j];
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
        int p = feat_pos(*p0d + t);
        if (d_feat_q8) {
            uint8_t* qrow = reinterpret_cast<uint8_t*>(tapout) + ((size_t)p * ntaps + tk) * FEAT_Q8_ROW;
            float sc; uint32_t wq = feat_q8_pack4(hnew, sc);
            *(uint32_t*)(qrow + i0) = wq;
            if (lane == 0) reinterpret_cast<float*>(qrow + HID)[warp] = sc;
        } else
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
        float vraw = b2f(f2b(fb[2560 + kvh * HD + tid]));
        __syncthreads();
        if (tid < 64) {
            float c = cosf((float)pos * invf[tid]), s2 = sinf((float)pos * invf[tid]);
            float k0 = qks[tid], k1 = qks[tid + 64];
            float b0 = b2f(f2b(k0 * c - k1 * s2)), b1 = b2f(f2b(k1 * c + k0 * s2));
            qks[tid] = b0; qks[tid + 64] = b1;
        }
        __syncthreads();
        if (kind == 1 && d_kvq4 == 1) {
            int sh = d_kv4_grp_shift;
            float km, vm;
            if (sh == 0) {
                km = warp_maxf(fabsf(qks[tid])); km = __shfl_sync(0xffffffffu, km, 0);
                vm = warp_maxf(fabsf(vraw)); vm = __shfl_sync(0xffffffffu, vm, 0);
            } else {
                float lk = warp_maxf(fabsf(qks[tid]));
                float lv = warp_maxf(fabsf(vraw));
                if ((tid & 31) == 0) { red[warp] = lk; red[4 + warp] = lv; }
                __syncthreads();
                int gi = tid >> (sh + 5);
                int base = gi << sh;
                float mk = red[base], mv = red[4 + base];
                for (int z = 1; z < (1 << sh); z++) {
                    mk = fmaxf(mk, red[base + z]);
                    mv = fmaxf(mv, red[4 + base + z]);
                }
                km = mk; vm = mv;
            }
            float ks = km * (1.0f / 7.5f), vs = vm * (1.0f / 7.5f);
            int kq = ks > 0.f ? (int)fminf(fmaxf(rintf(qks[tid] / ks + 7.5f), 0.f), 15.f) : 0;
            int vq = vs > 0.f ? (int)fminf(fmaxf(rintf(vraw / vs + 7.5f), 0.f), 15.f) : 0;
            int kq1 = __shfl_down_sync(0xffffffffu, kq, 1);
            int vq1 = __shfl_down_sync(0xffffffffu, vq, 1);
            uint8_t *kr, *vr, *ksrow, *vsrow;
            if (kv4d_split_mode()) {
                size_t idx = (size_t)slot * NKV + kvh;
                kr = (uint8_t*)kcT + idx * 64;
                vr = (uint8_t*)vc  + idx * 64;
                size_t soff = (size_t)S * NKV * 64 + idx * kv4d_split_sb();
                ksrow = (uint8_t*)kcT + soff;
                vsrow = (uint8_t*)vc  + soff;
            } else {
                const int rowb = d_kv4_row;
                kr = (uint8_t*)kcT + ((size_t)slot * NKV + kvh) * rowb;
                vr = (uint8_t*)vc  + ((size_t)slot * NKV + kvh) * rowb;
                ksrow = kr + 64; vsrow = vr + 64;
            }
            if ((tid & 1) == 0) { kr[tid >> 1] = (uint8_t)(kq | (kq1 << 4)); vr[tid >> 1] = (uint8_t)(vq | (vq1 << 4)); }
            if (kv4d_split_mode()) {
                if ((tid & 31) == 0) { red[tid >> 5] = ks; red[4 + (tid >> 5)] = vs; }
                __syncthreads();
                if (tid == 0) {
                    if (d_kv4_s14) { kv_s14_pack4(ksrow, red); kv_s14_pack4(vsrow, red + 4); }
                    else { kv_s12_pack4(ksrow, red); kv_s12_pack4(vsrow, red + 4); }
                }
            } else if ((tid & ((1 << (sh + 5)) - 1)) == 0) {
                int idx = tid >> (sh + 5);
                if (d_kv4_s8) {
                    ksrow[idx] = kv_s8_enc(ks);
                    vsrow[idx] = kv_s8_enc(vs);
                } else {
                    reinterpret_cast<__half*>(ksrow)[idx] = __float2half(ks);
                    reinterpret_cast<__half*>(vsrow)[idx] = __float2half(vs);
                }
            }
            return;
        }
        if (kind == 1 && d_kvq4 == 2) {
            float km = warp_maxf(fabsf(qks[tid])); km = __shfl_sync(0xffffffffu, km, 0);
            float vm = warp_maxf(fabsf(vraw)); vm = __shfl_sync(0xffffffffu, vm, 0);
            qks[tid] = kvq4_deq(qks[tid], km);
            vraw = kvq4_deq(vraw, vm);
        }
        vc[slot * (NKV * HD) + kvh * HD + tid] = f2b(vraw);
        kcT[((size_t)kvh * HD + tid) * S + slot] = f2b(qks[tid]);
    }
}

// Dequantize one layer of packed 4-bit KV into the per-slot BF16 staging cache.
// Layout matches the BF16 attention kernels: K dim-major [kvh][hd][S], V row-major [pos][kvh*HD+hd].
__global__ void k_kv4_dequant_layer(bf16* sk, bf16* sv, const bf16* kcT, const bf16* vc,
                                    int Sstage, const int* p0d, int T) {
    const uint8_t* kc = (const uint8_t*)kcT;
    const uint8_t* vc8 = (const uint8_t*)vc;
    const int rowb = d_kv4_row;
    int n = *p0d + T;
    for (int p = blockIdx.x; p < n; p += gridDim.x) {
        for (int i = threadIdx.x; i < NKV * HD; i += blockDim.x) {
            int kvh = i / HD, d = i - kvh * HD;
            const uint8_t *kr, *vr, *ksrow, *vsrow;
            if (kv4d_split_mode()) {
                size_t idx = (size_t)p * NKV + kvh;
                kr = kc + idx * 64; vr = vc8 + idx * 64;
                size_t soff = (size_t)Sstage * NKV * 64 + idx * kv4d_split_sb();
                ksrow = kc + soff; vsrow = vc8 + soff;
            } else {
                kr = kc + ((size_t)p * NKV + kvh) * rowb;
                vr = vc8 + ((size_t)p * NKV + kvh) * rowb;
                ksrow = kr + 64; vsrow = vr + 64;
            }
            uint8_t kb = kr[d >> 1], vb = vr[d >> 1];
            int kq = (d & 1) ? (kb >> 4) : (kb & 15);
            int vq = (d & 1) ? (vb >> 4) : (vb & 15);
            float ks = kv4d_get_scale(kr, ksrow, d >> 5);
            float vs = kv4d_get_scale(vr, vsrow, d >> 5);
            sk[((size_t)kvh * HD + d) * Sstage + p] = f2b((kq - 7.5f) * ks);
            sv[(size_t)p * (NKV * HD) + i] = f2b((vq - 7.5f) * vs);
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
                           const bf16* qw, const bf16* kw, const float* invf, __half* xpk = nullptr,
                           int xrow0 = 0, int xpk4m = 0) {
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
                    int a = sl0 & ~7;
                    if (a + 16 <= S) {
                        int off = sl0 & 7;
                        if (off == 0) {
                            uu[it] = *(const uint4*)(kbase + sl0);
                        } else {
                            // kcT row [dim][slot] is 16B-aligned only at slot%8==0; assemble the
                            // 8-slot window from two aligned uint4 loads (funnel shift across bf16).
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
#include "kv4_direct_kernels.cuh"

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
                int a0 = sl0 & ~7;
                if (a0 + 16 <= S) {
                    int off = sl0 & 7;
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
                           const bf16* qw, const bf16* kw, const float* invf, __half* xpk = nullptr,
                           int xrow0 = 0, int xpk4m = 0) {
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
        ((((CNT) <= 64)) && ((((jmin + (BASE)) & (S - 1)) + ((((CNT) - 1) >> 3) * 8) + 15 <= S))) )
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
}


// [smalls] 4-head bundled small-T attention: one block per (kvh, slot), grid (4, N),
// packs 4 query heads x T tokens into the 16 mma query rows (T<=4), sharing K/V tiles.
template <int KIND>
__global__ void __launch_bounds__(256, 1) k_attn_smallN4(const bf16* qbuf, const float* fbase, int kind,
                           const int* p0arr, int T,
                           bf16* const* kc_ptrs, bf16* const* vc_ptrs, bf16* out, int S,
                           const bf16* qw, const bf16* kw, const float* invf, __half* xpk = nullptr) {
    int kvh = blockIdx.x, sslot = blockIdx.y;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    bf16* kcT = kc_ptrs[sslot];
    bf16* vc = vc_ptrs[sslot];
    int p0 = p0arr[sslot];
    int q0 = 0;
    int tlast = T - 1;
    int p_first = p0, p_last = p0 + tlast;
    bf16* out_s = out + (size_t)sslot * T * HID;
    const float* fbase_s = fbase + (size_t)sslot * T * QKVG_N;
    int xrow0 = sslot * T;
    const int xpk4m = 1;
    int jmin = 0, jmax = p_last;
    if (KIND == 2) { jmin = p_first - (SWA - 1); if (jmin < 0) jmin = 0; }
    __shared__ __align__(16) bf16 qs[16 * 136];
    __shared__ __align__(16) bf16 kt[128 * 64];
    __shared__ __align__(16) bf16 vt[64 * 128];
    __shared__ __align__(16) bf16 pmat[16 * 72];
    __shared__ float sc[16 * 68];
    __shared__ float sh_m[16], sh_l[16], sh_fac[16];
    __shared__ int sh_pos[16], sh_first[16];
    __shared__ __align__(16) bf16 kcur[8 * 136];
    __shared__ __align__(16) bf16 vcur[8 * 136];
        // fused prep: one warp per token (warp=tok<T). Lane l holds original prep dims
        // l, l+32, l+64, l+96 = the 4 original rmsnorm warps at lane l; 5 shfl_down levels
        // on each of the 4 values reproduce the 128-thread reduction tree bit-exactly.
        // Norms stay in registers (no shared roundtrip), rope runs per lane without barriers.
    for (int i = tid; i < 16 * 136; i += 256) qs[i] = f2b(0.f);
    for (int i = tid; i < 16 * 72; i += 256) pmat[i] = f2b(0.f);
    __syncthreads();
    for (int pp = warp; pp < 4 * T; pp += 8) {
        int hh = pp / T, tk = pp - hh * T;
        int hq = kvh * 4 + hh;
        const float* fb = fbase_s + (size_t)tk * QKVG_N;
        int pos = p0 + tk;
        int slotp = (kind == 2) ? (pos & (S - 1)) : pos;
        int d0 = lane, d1 = lane + 32, d2 = lane + 64, d3 = lane + 96;
        float q0v = b2f(f2b(fb[hq * HD + d0]));
        float q1v = b2f(f2b(fb[hq * HD + d1]));
        float q2v = b2f(f2b(fb[hq * HD + d2]));
        float q3v = b2f(f2b(fb[hq * HD + d3]));
        float sq0 = __fmul_rn(q0v, q0v), sq1 = __fmul_rn(q1v, q1v);
        float sq2 = __fmul_rn(q2v, q2v), sq3 = __fmul_rn(q3v, q3v);
        float k0 = 0.f, k1 = 0.f, k2 = 0.f, k3 = 0.f;
        float sk0 = 0.f, sk1 = 0.f, sk2 = 0.f, sk3 = 0.f;
        if (hh == 0) {
            k0 = b2f(f2b(fb[2048 + kvh * HD + d0]));
            k1 = b2f(f2b(fb[2048 + kvh * HD + d1]));
            k2 = b2f(f2b(fb[2048 + kvh * HD + d2]));
            k3 = b2f(f2b(fb[2048 + kvh * HD + d3]));
            sk0 = __fmul_rn(k0, k0); sk1 = __fmul_rn(k1, k1);
            sk2 = __fmul_rn(k2, k2); sk3 = __fmul_rn(k3, k3);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sq0 += __shfl_down_sync(0xffffffffu, sq0, o);
            sq1 += __shfl_down_sync(0xffffffffu, sq1, o);
            sq2 += __shfl_down_sync(0xffffffffu, sq2, o);
            sq3 += __shfl_down_sync(0xffffffffu, sq3, o);
        }
        if (hh == 0) {
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                sk0 += __shfl_down_sync(0xffffffffu, sk0, o);
                sk1 += __shfl_down_sync(0xffffffffu, sk1, o);
                sk2 += __shfl_down_sync(0xffffffffu, sk2, o);
                sk3 += __shfl_down_sync(0xffffffffu, sk3, o);
            }
        }
        float rq = 0.f, rk = 0.f;
        if (lane == 0) {
            rq = rsqrtf((sq0 + sq1 + sq2 + sq3) / (float)HD + EPS);
            if (hh == 0) rk = rsqrtf((sk0 + sk1 + sk2 + sk3) / (float)HD + EPS);
        }
        rq = __shfl_sync(0xffffffffu, rq, 0);
        if (hh == 0) rk = __shfl_sync(0xffffffffu, rk, 0);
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
        int qr = hh * 4 + tk;
        qs[qr * 136 + d0] = q00;
        qs[qr * 136 + d2] = q20;
        qs[qr * 136 + d1] = q11;
        qs[qr * 136 + d3] = q31;
        if (hh == 0) {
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
            size_t vb = (size_t)slotp * (NKV * HD) + kvh * HD;
            vc[vb + d0] = vv0; vc[vb + d1] = vv1; vc[vb + d2] = vv2; vc[vb + d3] = vv3;
            bf16 k00 = f2b(__fmaf_rn(kn0, c0, -__fmul_rn(kn2, s0)));
            bf16 k20 = f2b(__fmaf_rn(kn0, s0, __fmul_rn(kn2, c0)));
            bf16 k11 = f2b(__fmaf_rn(kn1, c1, -__fmul_rn(kn3, s1)));
            bf16 k31 = f2b(__fmaf_rn(kn1, s1, __fmul_rn(kn3, c1)));
            kcur[tk * 136 + d0] = k00;
            kcur[tk * 136 + d2] = k20;
            kcur[tk * 136 + d1] = k11;
            kcur[tk * 136 + d3] = k31;
            kcT[((size_t)kvh * HD + d0) * S + slotp] = k00;
            kcT[((size_t)kvh * HD + d2) * S + slotp] = k20;
            kcT[((size_t)kvh * HD + d1) * S + slotp] = k11;
            kcT[((size_t)kvh * HD + d3) * S + slotp] = k31;
        }
    }
    if (tid < 16) {
        int tt = tid & 3; if (tt >= T) tt = T - 1;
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
        ((((CNT) <= 64)) && ((((jmin + (BASE)) & (S - 1)) + ((((CNT) - 1) >> 3) * 8) + 15 <= S))) )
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
            float v2 = sacc[2] * 0.08838834764831845f, v3 = sacc[3] * 0.08838834764831845f;
            if (j0 < sh_first[g] || j0 > sh_pos[g]) v0 = -1e30f;
            if (j1 < sh_first[g] || j1 > sh_pos[g]) v1 = -1e30f;
            if (j0 < sh_first[g + 8] || j0 > sh_pos[g + 8]) v2 = -1e30f;
            if (j1 < sh_first[g + 8] || j1 > sh_pos[g + 8]) v3 = -1e30f;
            sc[g * 68 + kcol] = v0;
            sc[g * 68 + kcol + 1] = v1;
            sc[(g + 8) * 68 + kcol] = v2;
            sc[(g + 8) * 68 + kcol + 1] = v3;
        }
        __syncthreads();
        for (int rr = warp; rr < 16; rr += 8) {
            if ((rr & 3) >= T) continue;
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
        int tok = g & 3;
        uint32_t* xw = reinterpret_cast<uint32_t*>(xpk);
        if (tok < T) {
            int hA = kvh * 4 + (g >> 2);
            int hB = hA + 2;
            int ks = hA * (HD / 16) + warp;
            float inv = sh_l[g];
            float gt = 1.0f / (1.0f + expf(-fbase_s[(size_t)tok * QKVG_N + 3072 + hA]));
            bf16* op = out_s + (size_t)tok * HID + hA * HD;
            bf16 a0 = f2b((oA[0] / inv) * gt), a1 = f2b((oA[1] / inv) * gt);
            bf16 b0 = f2b((oB[0] / inv) * gt), b1 = f2b((oB[1] / inv) * gt);
            op[c0] = a0; op[c0 + 1] = a1;
            op[c1] = b0; op[c1 + 1] = b1;
            if (xpk) {
                if (xpk4m) {
                    xpk4_put_pair0(xpk, HID >> 5, xrow0 + tok, hA * HD + c0, a0, a1);
                    xpk4_put_pair0(xpk, HID >> 5, xrow0 + tok, hA * HD + c1, b0, b1);
                } else {
                    const int ln = tok * 4 + t;
                    xw[((size_t)ks * 32 + ln) * 2 + 0] = h2_from_bf16_pair_v2(a0, a1);
                    xw[((size_t)ks * 32 + ln) * 2 + 1] = h2_from_bf16_pair_v2(b0, b1);
                }
            }
            inv = sh_l[g + 8];
            gt = 1.0f / (1.0f + expf(-fbase_s[(size_t)tok * QKVG_N + 3072 + hB]));
            op = out_s + (size_t)tok * HID + hB * HD;
            a0 = f2b((oA[2] / inv) * gt); a1 = f2b((oA[3] / inv) * gt);
            b0 = f2b((oB[2] / inv) * gt); b1 = f2b((oB[3] / inv) * gt);
            op[c0] = a0; op[c0 + 1] = a1;
            op[c1] = b0; op[c1 + 1] = b1;
            if (xpk) {
                if (xpk4m) {
                    xpk4_put_pair0(xpk, HID >> 5, xrow0 + tok, hB * HD + c0, a0, a1);
                    xpk4_put_pair0(xpk, HID >> 5, xrow0 + tok, hB * HD + c1, b0, b1);
                } else {
                    const int ln = tok * 4 + t;
                    const int ksb = hB * (HD / 16) + warp;
                    xw[((size_t)ksb * 32 + ln) * 2 + 0] = h2_from_bf16_pair_v2(a0, a1);
                    xw[((size_t)ksb * 32 + ln) * 2 + 1] = h2_from_bf16_pair_v2(b0, b1);
                }
            }
        }
    }
    }
}

// unified grid (NHEADS, N): per-slot cache/p0/out/xpk row slices
template <int KIND>
__global__ void __launch_bounds__(256, 1) k_attn_smallN(const bf16* qbuf, const float* fbase, int kind,
                           const int* p0arr, int T,
                           bf16* const* kc_ptrs, bf16* const* vc_ptrs, bf16* out, int S,
                           const bf16* qw, const bf16* kw, const float* invf, __half* xpk = nullptr) {
    int h = blockIdx.x, sslot = blockIdx.y;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    bf16* kcT = kc_ptrs[sslot];
    bf16* vc = vc_ptrs[sslot];
    int p0 = p0arr[sslot];
    int q0 = 0;
    int tlast = T - 1;
    int p_first = p0, p_last = p0 + tlast;
    int kvh = h / 4;
    bf16* out_s = out + (size_t)sslot * T * HID;
    const float* fbase_s = fbase + (size_t)sslot * T * QKVG_N;
    int xrow0 = sslot * T;
    const int xpk4m = 1;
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
            const float* fb = fbase_s + (size_t)tok * QKVG_N;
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
        ((((CNT) <= 64)) && ((((jmin + (BASE)) & (S - 1)) + ((((CNT) - 1) >> 3) * 8) + 15 <= S))) )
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
#include "br_kernels2.cuh"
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
static W4 repack_q8_host(std::vector<int32_t>& pk, std::vector<uint16_t>& sc, int n, int k) {
    W4 w; w.n = n; w.k = k; w.bits = 8;
    CK(cudaMalloc(&w.dq, (size_t)n * k + 1024));
    CK(cudaMalloc(&w.ds, (size_t)n * (k / 128) * 2 + 1024));
    void *tp = nullptr, *ts = nullptr;
    CK(cudaMalloc(&tp, pk.size() * 4)); CK(cudaMalloc(&ts, sc.size() * 2));
    CK(cudaMemcpy(tp, pk.data(), pk.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ts, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice));
    g_repack_q8((const int32_t*)tp, (const bf16*)ts, n, k, w.dq, w.ds);
    CK(cudaDeviceSynchronize());
    CK(cudaFree(tp)); CK(cudaFree(ts));
    return w;
}
static W4 load_w8(SafeTensors& st, const std::string& nm) {
    const TensorInfo& p = st.get(nm + ".weight_packed");
    const TensorInfo& s = st.get(nm + ".weight_scale");
    int n = (int)p.shape[0], k = (int)p.shape[1] * 4;
    std::vector<int32_t> pk((const int32_t*)p.data, (const int32_t*)p.data + p.nbytes / 4);
    std::vector<uint16_t> sc((const uint16_t*)s.data, (const uint16_t*)s.data + s.nbytes / 2);
    return repack_q8_host(pk, sc, n, k);
}
static W4 load_w8_concat(SafeTensors& st, const std::vector<std::string>& names) {
    int K = (int)st.get(names[0] + ".weight_packed").shape[1] * 4;
    std::vector<int32_t> pk; std::vector<uint16_t> sc;
    int rows = 0;
    for (auto& nm : names) {
        const TensorInfo& p = st.get(nm + ".weight_packed");
        const TensorInfo& s = st.get(nm + ".weight_scale");
        if ((int)p.shape[1] * 4 != K) { fprintf(stderr, "%s: K mismatch in concat\n", nm.c_str()); exit(1); }
        pk.insert(pk.end(), (const int32_t*)p.data, (const int32_t*)p.data + p.nbytes / 4);
        sc.insert(sc.end(), (const uint16_t*)s.data, (const uint16_t*)s.data + s.nbytes / 2);
        rows += (int)p.shape[0];
    }
    return repack_q8_host(pk, sc, rows, K);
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

static int g_mix = 0;
static int g_groups = 0;  // bit0=head, bit1=w2, bit2=attn, bit3=conv, bit4=qkvg-only, bit5=o-only
struct Model {
    std::vector<Layer> L;
    bf16 *embed = nullptr, *final_norm = nullptr;
    W4 head;
    bf16 *kv4_sk = nullptr, *kv4_sv = nullptr;  // per-slot staging (one layer K/V in BF16 dim-major/row-major)
    int kv4_S = 0;
};
static inline size_t layer_kv_bytes(const Layer& l) {
    if (l.kind == 1 && g_kv4) {
        int rowb = g_kv4_s14 ? KV4_ROW_S14 : (g_kv4_s12 ? KV4_ROW_S12 : (g_kv4_s8 ? KV4_ROW_S8 : (64 + (8 >> g_kv4_grp_shift))));
        return (size_t)l.maxseq * NKV * rowb;
    }
    // +64B tail pad for SWA ring (kind==2): the 64-key fast tile loader may read up to
    // 31 bytes past the end of a dim row at ring-boundary alignment (extra lanes are
    // discarded by the shift, but the last dim/kv head could cross the allocation end).
    return (size_t)l.maxseq * NKV * HD * 2 + (l.kind == 2 ? 64 : 0);
}

static void load_model(Model& M, SafeTensors& st, int maxseq) {
    M.embed = load_bf16(st, "model.embed_tokens.weight");
    M.final_norm = load_bf16(st, "model.embedding_norm.weight");
    M.head = (g_groups & 1) ? load_w8(st, "lm_head") : load_w4(st, "lm_head");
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
        l.w2 = (g_groups & 2) ? load_w8(st, b + "feed_forward.w2") : load_w4(st, b + "feed_forward.w2");
        if (l.kind == 0) {
            l.in_proj = (g_groups & 8) ? load_w8(st, b + "conv.in_proj") : load_w4(st, b + "conv.in_proj");
            l.out_proj = (g_groups & 8) ? load_w8(st, b + "conv.out_proj") : load_w4(st, b + "conv.out_proj");
            l.conv_w = load_bf16(st, b + "conv.conv.weight");
            CK(cudaMalloc(&l.conv_state, HID * 6 * 2));
            CK(cudaMemset(l.conv_state, 0, HID * 6 * 2));
        } else {
            if ((g_groups & 4) || (g_groups & 16)) {
                l.qkvg = load_w8_concat(st, {b + "self_attn.q_proj", b + "self_attn.k_proj",
                                             b + "self_attn.v_proj", b + "self_attn.gate_proj"});
            } else {
                l.qkvg = load_w4_concat(st, {b + "self_attn.q_proj", b + "self_attn.k_proj",
                                             b + "self_attn.v_proj", b + "self_attn.gate_proj"});
            }
            if ((g_groups & 4) || (g_groups & 32)) l.op = load_w8(st, b + "self_attn.o_proj");
            else l.op = load_w4(st, b + "self_attn.o_proj");
            l.q_norm = load_bf16(st, b + "self_attn.q_norm.weight");
            l.k_norm = load_bf16(st, b + "self_attn.k_norm.weight");
            l.maxseq = (l.kind == 1) ? maxseq : 512;  // sliding ring 512: chunked prefill (T<=128) must not clobber window history
            size_t bytes = layer_kv_bytes(l);
            CK(cudaMalloc(&l.kc, bytes)); CK(cudaMalloc(&l.vc, bytes));
            CK(cudaMemset(l.kc, 0, bytes)); CK(cudaMemset(l.vc, 0, bytes));
        }
    }
    if (g_kv4 && maxseq > 0) {
        M.kv4_S = maxseq;
        if (!g_kv4_direct) {
            size_t sb = (size_t)maxseq * NKV * HD * 2;
            CK(cudaMalloc(&M.kv4_sk, sb)); CK(cudaMalloc(&M.kv4_sv, sb));
        }
    }
}

struct Scratch {
    bf16 *h = nullptr, *x = nullptr, *g = nullptr, *act = nullptr, *q = nullptr, *attn = nullptr;
    float *fa = nullptr, *fc = nullptr, *fk = nullptr, *fv = nullptr, *fg = nullptr, *logits = nullptr;
    bf16 *ph = nullptr, *px = nullptr, *pz = nullptr, *pact = nullptr, *pq = nullptr;
    float *pfb = nullptr;
    __half *xpkx = nullptr, *xpkz = nullptr, *xpka = nullptr;  // [gemv2] packed fp16 x fragments
    float* brpart = nullptr;  // split-K LDSHYB partials
};
static void alloc_scratch(Scratch& S) {
    auto A = [](auto** p, size_t n) { CK(cudaMalloc(p, n * sizeof(**p) + 256)); };
    const size_t SCR_ROWS = 512;  // slotmix: nact*VT <= 64 slots * 8 rows
    A(&S.h, HID); A(&S.x, HID); A(&S.g, HID); A(&S.act, INTER); A(&S.q, NHEADS * HD); A(&S.attn, HID);
    A(&S.fa, W13_N); A(&S.fc, HID); A(&S.fk, NKV * HD); A(&S.fv, NKV * HD); A(&S.fg, 16); A(&S.logits, VOCAB);
    A(&S.ph, SCR_ROWS * HID); A(&S.px, SCR_ROWS * HID); A(&S.pz, SCR_ROWS * HID);
    A(&S.pact, SCR_ROWS * INTER); A(&S.pq, SCR_ROWS * NHEADS * HD);
    A(&S.pfb, SCR_ROWS * W13_N);
    A(&S.xpkx, 80 * HID); A(&S.xpkz, 80 * HID); A(&S.xpka, 80 * INTER);  // xpk4 NT=10 chunks
    A(&S.brpart, 4 * 80 * 6144);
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
    if (w.bits == 8) { g_gemv_q8_s(w.dq, w.ds, n, k, (const bf16*)x, y, 1, 0, (void*)st); return; }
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
            if (g_kv4 && l.kind == 1) {
                if (g_mode != 2 && g_mode != 3) {
                    PB("attn_kv4");
                    if (g_kv4_direct) {
                        k_attn_kv4_direct_small<<<dim3(NHEADS, 1), 256, 0, st>>>(S.pq, S.fa, 1, posd, 1, l.kc, l.vc, S.attn, l.maxseq, l.q_norm, l.k_norm, invf, nullptr);
                    } else {
                        k_attn_prep_batch<<<dim3(20, 1), 128, 0, st>>>(S.fa, l.q_norm, l.k_norm, invf, 1, posd, l.kc, l.vc, S.pq, l.maxseq);
                        k_kv4_dequant_layer<<<1024, 256, 0, st>>>(M.kv4_sk, M.kv4_sv, l.kc, l.vc, M.kv4_S, posd, 1);
                        k_attn_small<1><<<dim3(NHEADS, 1), 256, 0, st>>>(S.pq, S.fa, 1, posd, 1, M.kv4_sk, M.kv4_sv, S.attn, M.kv4_S, l.q_norm, l.k_norm, invf, nullptr);
                    }
                    PE();
                }
            } else if (g_mode != 2 && g_mode != 3) { PB("attn_fused"); k_attn_fused<<<NHEADS, 1024, 5 * sm * 4, st>>>(S.fa, S.fa + 2048, S.fa + 2560, l.q_norm, l.k_norm, invf, l.kind, posd, S.fa + 3072, S.attn, l.kc, l.vc, l.maxseq); PE(); }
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
// [w5/r2/graphs] stream-explicit versions of the libqengine C wrappers (same kernels/math).
static inline void gemm_q8_stream(const W4& w, const void* x, float* y, int n, int k, int T,
                                  int glu, int G, int ci, cudaStream_t st) {
    if (G > 0 ? (g_qe_gemm_w4_i8_st != nullptr) : (g_qe_gemm_w4_st != nullptr)) {
        QeW4 q{(const void*)w.dq, (const void*)w.ds, n, k, glu != 0, 8};
        if (G > 0) g_qe_gemm_w4_i8_st(q, (const bf16*)x, k, y, glu ? n / 2 : n, T, (void*)st, G, ci, 0);
        else g_qe_gemm_w4_st(q, (const bf16*)x, k, y, glu ? n / 2 : n, T, (void*)st);
    } else {
        g_gemm_q8(w.dq, w.ds, n, k, (const bf16*)x, y, T, glu, G, ci);
    }
}
static inline void gemm_w4_i8_stream(const W4& w, const void* x, float* y, int n, int k, int T,
                                     int G, int ci, int ks, cudaStream_t st) {
    if (g_qe_gemm_w4_i8_st) {
        QeW4 q{(const void*)w.dq, (const void*)w.ds, n, k, false, 4};
        g_qe_gemm_w4_i8_st(q, (const bf16*)x, k, y, n, T, (void*)st, G, ci, ks);
    } else {
        g_gemm_w4_i8(w.dq, w.ds, n, k, x, y, T, G, ci, ks);
    }
}
static inline void gemm_w4_i8_glu_stream(const W4& w, const void* x, void* act, int n, int k, int T,
                                         int G, int ci, int ks, cudaStream_t st) {
    if (g_qe_gemm_w4_i8_st) {
        QeW4 q{(const void*)w.dq, (const void*)w.ds, n, k, true, 4};
        g_qe_gemm_w4_i8_st(q, (const bf16*)x, k, (float*)act, n / 2, T, (void*)st, G, ci, ks);
    } else {
        g_gemm_w4_i8_glu(w.dq, w.ds, n, k, x, act, T, G, ci, ks);
    }
}
static inline void gemm_d8_stream(const W4& w, const void* x, float* y, int n, int k, int T, cudaStream_t st) {
    if (g_qe_gemm_d8_st) {
        QeW4 q{(const void*)w.dq, (const void*)w.ds, n, k, false, 4};
        g_qe_gemm_d8_st(q, (const bf16*)x, k, y, n, T, (void*)st);
    } else {
        g_gemm_d8(w.dq, w.ds, n, k, (const bf16*)x, y, T);
    }
}
static inline void mm16(const W4& w, const void* x, float* y, int n, int k, int T, cudaStream_t st) {
    if (w.bits == 8) {
        if (T <= 16) g_gemv_q8_s(w.dq, w.ds, n, k, (const bf16*)x, y, T, 0, (void*)st);
        else gemm_q8_stream(w, x, y, n, k, T, 0, 0, 0, st);
        return;
    }
    if (T <= 8 && (gv2() & 4) && w.bits == 4 && n == VOCAB && k == HID) {
        k_w4v<4, 4, 6, false><<<VOCAB / 16, 128, 0, st>>>((const uint4*)w.dq, (const bf16*)w.ds, (const bf16*)x, k, y, n, T, nullptr);
        return;
    }
    static int g_mm16max = -1;
    if (g_mm16max < 0) { const char* e = getenv("LDMM16MAX"); g_mm16max = e ? atoi(e) : 64; }
    if (g_gemv16 && T <= g_mm16max) g_gemv_s(w.dq, w.ds, n, k, x, y, T, (void*)st);
    else g_gemm_s(w.dq, w.ds, n, k, x, y, T, (void*)st);
}
static int g_pprof = 0, g_pn = 0;
static cudaEvent_t g_pev[32768];
static const char* g_plbl[16384];
#define PPB(nm) do { if (g_pprof) { g_plbl[g_pn] = nm; cudaEventRecord(g_pev[2 * g_pn], st); } } while (0)
#define PPE() do { if (g_pprof) { cudaEventRecord(g_pev[2 * g_pn + 1], st); g_pn++; } } while (0)
static void pref_chunk(Model& M, Scratch& S, float* invf_full, float* invf_slide, int* seqd, const int* p0d, int T, cudaStream_t st) {
    const int gv = gv2();
    const bool px8 = (T <= 8) && (gv & 1) && !g_kv4;   // packed-fp16-x Q8 GEMV for qkvg/in_proj/out_proj/op (off for kv4 attention until it packs xpk)
    PPB("embed");
    k_embed_norm_batch<<<T, 256, 0, st>>>(M.embed, seqd, p0d, M.L[0].op_norm, EPS, S.ph, S.px, px8 ? S.xpkx : nullptr);
    PPE();
    if (g_cap_mode == 2) cap_take(st, S.px + (size_t)(T - 1) * HID);
    for (int i = 0; i < NLAYERS; i++) {
        Layer& l = M.L[i];
        if (g_tap_on && i == 0) {  // i>0 taps folded into previous layer's post_ffn
            int tk = -1; for (int z = 0; z < g_tap_n; z++) if (g_dfl_taps[z] == i) tk = z;
            if (tk >= 0) k_feat_capb<<<T, 256, 0, st>>>(S.ph, T, p0d, tk, g_tap_n, g_feat);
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
            const bool kv4_l = g_kv4 && l.kind == 1;
            const bool kv4_slide = g_kv4 && l.kind == 2;
            bool fuse_attn = !(kv4_l || kv4_slide) && (T <= 8) && !getenv("OLDATTN") && !getenv("NOFUSEATTN");
            const bool kv4d_small = kv4_l && g_kv4_direct && T <= 8;  // fused prep+packed-write inside direct kernel
            if (!fuse_attn && !kv4d_small) {
                PPB("prep");
                k_attn_prep_batch<<<dim3(20, T), 128, 0, st>>>(S.pfb, l.q_norm, l.k_norm, invf, l.kind, p0d, l.kc, l.vc, S.pq, l.maxseq);
                PPE();
            }
            PPB("attn");
            if (kv4_l) {
                if (g_kv4_direct) {
                    if (T <= 8)
                        k_attn_kv4_direct_small<<<dim3(NHEADS, 1), 256, 0, st>>>(S.pq, S.pfb, 1, p0d, T, l.kc, l.vc, S.pz, l.maxseq, l.q_norm, l.k_norm, invf, nullptr);
                    else if (g_kv4_mq >= 32)
                        k_attn_kv4_direct_mma_q32<<<dim3(NHEADS, (T + 31) / 32), 512, 0, st>>>(S.pq, S.pfb, p0d, T, l.kc, l.vc, S.pz, l.maxseq, l.q_norm, l.k_norm, invf);
                    else
                        k_attn_kv4_direct_mma<<<dim3(NHEADS, (T + 15) / 16), 256, 0, st>>>(S.pq, S.pfb, p0d, T, l.kc, l.vc, S.pz, l.maxseq, l.q_norm, l.k_norm, invf, nullptr);
                } else {
                k_kv4_dequant_layer<<<1024, 256, 0, st>>>(M.kv4_sk, M.kv4_sv, l.kc, l.vc, M.kv4_S, p0d, T);
                if (T <= 8)
                    k_attn_small<1><<<dim3(NHEADS, 1), 256, 0, st>>>(S.pq, S.pfb, 1, p0d, T, M.kv4_sk, M.kv4_sv, S.pz, M.kv4_S, l.q_norm, l.k_norm, invf, nullptr);
                else
                    k_attn_mma<false><<<dim3(NHEADS, (T + 15) / 16), 256, 0, st>>>(S.pq, S.pfb, 1, p0d, T, M.kv4_sk, M.kv4_sv, S.pz, M.kv4_S, l.q_norm, l.k_norm, invf, nullptr);
                }
            } else if (kv4_slide) {
                k_attn_mma<false><<<dim3(NHEADS, (T + 15) / 16), 256, 0, st>>>(S.pq, S.pfb, 2, p0d, T, l.kc, l.vc, S.pz, l.maxseq, l.q_norm, l.k_norm, invf, nullptr);
            } else if (getenv("OLDATTN"))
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
        if (g_tap_on) {
            if (i + 1 < NLAYERS) { for (int z = 0; z < g_tap_n; z++) if (g_dfl_taps[z] == i + 1) tapn = z; }
            else if (g_ld_post23) tapn = 2;
        }
        k_post_batch<<<T, 512, 0, st>>>(S.ph, S.pfb, l.post_ffn, nextw, EPS, S.px, px8 ? S.xpkx : nullptr,
                                        tapn >= 0 ? g_feat : nullptr, p0d, tapn, g_tap_n);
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

// ===== w5/batchn: N-slot batched target verify (T = N*VT rows) =====
// rows [s*VT .. (s+1)*VT) = slot s. Linear projections run once over T rows; attention runs per
// slot (one k_attn_small launch per slot per attn layer); embed/conv/post are single slot-array
// kernels over all T rows with per-slot state/feature pointers.
__global__ void k_embed_norm_slots(const bf16* __restrict__ table, int* const* __restrict__ seqptr,
                                   const int* __restrict__ p0arr, const bf16* __restrict__ w, float eps,
                                   bf16* __restrict__ hout, bf16* __restrict__ xout, int VT,
                                   __half* __restrict__ xpk4) {
    __shared__ float ws[8];
    int r = blockIdx.x, s = r / VT, t = r - s * VT;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, i0 = tid * 8;
    int tok = seqptr[s][p0arr[s] + t];
    const bf16* row = table + (size_t)tok * HID + i0;
    uint4 v0 = *(const uint4*)row;
    uint4 w0 = *(const uint4*)(w + i0);
    const bf16* vb = (const bf16*)&v0;
    const bf16* wb = (const bf16*)&w0;
    float hv[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) hv[j] = b2f(vb[j]);
    *(uint4*)(hout + (size_t)r * HID + i0) = v0;
    float ssum = 0;
    #pragma unroll
    for (int j = 0; j < 8; j++) ssum += hv[j] * hv[j];
    ssum = warp_sum(ssum);
    if (lane == 0) ws[warp] = ssum;
    __syncthreads();
    float tot = 0;
    #pragma unroll
    for (int q = 0; q < 8; q++) tot += ws[q];
    float rr = rsqrtf(tot / (float)HID + eps);
    bf16 xo[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) xo[j] = f2b(hv[j] * rr * b2f(wb[j]));
    *(uint4*)(xout + (size_t)r * HID + i0) = *(const uint4*)xo;
    if (xpk4) {
        const int kps = HID >> 5;
        #pragma unroll
        for (int j = 0; j < 8; j++) xpk4_put(xpk4, kps, r, i0 + j, xo[j]);
    }
}

__global__ void k_conv_slots(const float* __restrict__ pf, bf16* const* __restrict__ state_ptrs,
                             const bf16* __restrict__ w, int VT, bf16* __restrict__ y,
                             bf16* const* __restrict__ gflog_ptrs, __half* __restrict__ xpk4) {
    int s = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= HID) return;
    bf16* state = state_ptrs[s];
    bf16* gflog = gflog_ptrs[s];
    const float* pfb = pf + (size_t)s * VT * (3 * HID);
    bf16* yb = y + (size_t)s * VT * HID;
    int T = VT;
    float a0[8], a1[8], a2[8];
    #pragma unroll
    for (int t = 0; t < 8; t++) {
        a0[t] = a1[t] = a2[t] = 0.f;
        if (t < T) {
            const float* p = pfb + (size_t)t * (3 * HID);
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
            yb[(size_t)t * HID + d] = outv;
            if (xpk4) xpk4_put(xpk4, HID >> 5, s * VT + t, d, outv);
            if (gflog) gflog[(size_t)t * HID + d] = gf;
            #pragma unroll
            for (int k = 0; k < 5; k++) hist[k] = hist[k + 1];
            hist[5] = gfv;
        }
    }
    #pragma unroll
    for (int k = 0; k < 6; k++) state[d * 6 + k] = f2b(hist[k]);
}

template <int RPB>
__global__ void k_post_batch_slotsN(bf16* __restrict__ hbuf, const float* __restrict__ fcbuf,
                                   const bf16* __restrict__ post_w, const bf16* __restrict__ next_w,
                                   float eps, bf16* __restrict__ xbuf,
                                   bf16* const* __restrict__ tapout_ptrs, const int* __restrict__ p0arr,
                                   int tk, int ntaps, int VT, __half* __restrict__ xpk4, int T) {
    __shared__ float ws[16], ws2[16];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int i0 = tid * 4;
    for (int rb = 0; rb < RPB; rb++) {
    int r = blockIdx.x * RPB + rb;
    if (r >= T) break;
    int s = r / VT, t = r - s * VT;
    bf16* h = hbuf + (size_t)r * HID + i0;
    const float* fc = fcbuf + (size_t)r * HID + i0;
    bf16* x = xbuf + (size_t)r * HID + i0;
    float4 a = *(const float4*)fc;
    uint2 hv0 = *(const uint2*)h;
    uint2 pw0 = *(const uint2*)(post_w + i0);
    uint2 nw0 = *(const uint2*)(next_w + i0);
    const bf16* hvb = (const bf16*)&hv0;
    const bf16* pwb = (const bf16*)&pw0;
    const bf16* nwb = (const bf16*)&nw0;
    float fv[4] = {a.x, a.y, a.z, a.w};
    float ssum = 0;
    #pragma unroll
    for (int j = 0; j < 4; j++) ssum += fv[j] * fv[j];
    ssum = warp_sum(ssum);
    if (lane == 0) ws[warp] = ssum;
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
    ssum = 0;
    #pragma unroll
    for (int j = 0; j < 4; j++) ssum += hn[j] * hn[j];
    ssum = warp_sum(ssum);
    if (lane == 0) ws2[warp] = ssum;
    __syncthreads();
    tot = 0;
    #pragma unroll
    for (int q = 0; q < 16; q++) tot += ws2[q];
    float r2 = rsqrtf(tot / (float)HID + eps);
    bf16 xo[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) xo[j] = f2b(hn[j] * r2 * b2f(nwb[j]));
    *(uint2*)x = *(const uint2*)xo;
    if (xpk4) {
        const int kps = HID >> 5;
        #pragma unroll
        for (int j = 0; j < 4; j++) xpk4_put(xpk4, kps, r, i0 + j, xo[j]);
    }
    if (tapout_ptrs) {
        bf16* tapout = tapout_ptrs[s];
        if (tapout) {
            int p = feat_pos(p0arr[s] + t);
            if (d_feat_q8) {
                uint8_t* qrow = reinterpret_cast<uint8_t*>(tapout) + ((size_t)p * ntaps + tk) * FEAT_Q8_ROW;
                float sc; uint32_t wq = feat_q8_pack4(hnew, sc);
                *(uint32_t*)(qrow + i0) = wq;
                if (lane == 0) reinterpret_cast<float*>(qrow + HID)[warp] = sc;
            } else
                *(uint2*)(tapout + ((size_t)p * ntaps + tk) * HID + i0) = *(const uint2*)hnew;
        }
    }
    __syncthreads();
    }
}


__global__ void k_post_batch_slots(bf16* __restrict__ hbuf, const float* __restrict__ fcbuf,
                                   const bf16* __restrict__ post_w, const bf16* __restrict__ next_w,
                                   float eps, bf16* __restrict__ xbuf,
                                   bf16* const* __restrict__ tapout_ptrs, const int* __restrict__ p0arr,
                                   int tk, int ntaps, int VT, __half* __restrict__ xpk4) {
    __shared__ float ws[16], ws2[16];
    int r = blockIdx.x, s = r / VT, t = r - s * VT;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int i0 = tid * 4;
    bf16* h = hbuf + (size_t)r * HID + i0;
    const float* fc = fcbuf + (size_t)r * HID + i0;
    bf16* x = xbuf + (size_t)r * HID + i0;
    float4 a = *(const float4*)fc;
    uint2 hv0 = *(const uint2*)h;
    uint2 pw0 = *(const uint2*)(post_w + i0);
    uint2 nw0 = *(const uint2*)(next_w + i0);
    const bf16* hvb = (const bf16*)&hv0;
    const bf16* pwb = (const bf16*)&pw0;
    const bf16* nwb = (const bf16*)&nw0;
    float fv[4] = {a.x, a.y, a.z, a.w};
    float ssum = 0;
    #pragma unroll
    for (int j = 0; j < 4; j++) ssum += fv[j] * fv[j];
    ssum = warp_sum(ssum);
    if (lane == 0) ws[warp] = ssum;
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
    ssum = 0;
    #pragma unroll
    for (int j = 0; j < 4; j++) ssum += hn[j] * hn[j];
    ssum = warp_sum(ssum);
    if (lane == 0) ws2[warp] = ssum;
    __syncthreads();
    tot = 0;
    #pragma unroll
    for (int q = 0; q < 16; q++) tot += ws2[q];
    float r2 = rsqrtf(tot / (float)HID + eps);
    bf16 xo[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) xo[j] = f2b(hn[j] * r2 * b2f(nwb[j]));
    *(uint2*)x = *(const uint2*)xo;
    if (xpk4) {
        const int kps = HID >> 5;
        #pragma unroll
        for (int j = 0; j < 4; j++) xpk4_put(xpk4, kps, r, i0 + j, xo[j]);
    }
    if (tapout_ptrs) {
        bf16* tapout = tapout_ptrs[s];
        if (tapout) {
            int p = feat_pos(p0arr[s] + t);
            if (d_feat_q8) {
                uint8_t* qrow = reinterpret_cast<uint8_t*>(tapout) + ((size_t)p * ntaps + tk) * FEAT_Q8_ROW;
                float sc; uint32_t wq = feat_q8_pack4(hnew, sc);
                *(uint32_t*)(qrow + i0) = wq;
                if (lane == 0) reinterpret_cast<float*>(qrow + HID)[warp] = sc;
            } else
                *(uint2*)(tapout + ((size_t)p * ntaps + tk) * HID + i0) = *(const uint2*)hnew;
        }
    }
}

// wide: env-gated per-stage profiler for pref_chunkN (LDSN_VPROF=<call index>, one round)
static int g_vp_on = -1, g_vp_call = 0, g_vp_n = 0;
static cudaEvent_t g_vp_ev[4096];
static const char* g_vp_lbl[2048];
static void vp_begin(const char* nm, cudaStream_t st) {
    g_vp_lbl[g_vp_n] = nm;
    cudaEventRecord(g_vp_ev[2 * g_vp_n], st);
}
static void vp_end(cudaStream_t st) {
    cudaEventRecord(g_vp_ev[2 * g_vp_n + 1], st);
    g_vp_n++;
}
static void launch_q8v_x4(int nw, const W4& w, const __half* xpk4, float* y, int ldy, int m, cudaStream_t st) {
    const int tiles = w.n / 16;
    const int nt = (m + 7) / 8;
    const uint4* q = (const uint4*)w.dq;
    const bf16* s = (const bf16*)w.ds;
    const uint4* x = (const uint4*)xpk4;
#define LX(NT_) do { if (nw == 8) k_q8v_x4<8, 1, NT_, 0><<<tiles, 256, 0, st>>>(q, s, w.k, x, y, ldy, m, tiles); \
                     else              k_q8v_x4<4, 1, NT_, 0><<<tiles, 128, 0, st>>>(q, s, w.k, x, y, ldy, m, tiles); } while (0)
    switch (nt) {
    case 1: LX(1); break; case 2: LX(2); break; case 3: LX(3); break; case 4: LX(4); break;
    case 5: LX(5); break; case 6: LX(6); break; case 7: LX(7); break; case 8: LX(8); break;
    case 9: LX(9); break; case 10: LX(10); break;
    default: break;  // custom path is limited to T<=80 (NT<=10)
    }
#undef LX
}

static void pref_chunkN(Model& M, Model* MS, int N, Scratch& S, float* invf_full, float* invf_slide,
                        int** seqptrs, const int* p0d, bf16* const* featptrs,
                        bf16* const* convstate_ptrs, bf16* const* convgflog_ptrs,
                        bf16* const* kc_ptrs, bf16* const* vc_ptrs,
                        int VT, cudaStream_t st) {
    const int T = N * VT;
    if (g_vp_on == -1) {
        const char* e = getenv("LDSN_VPROF");
        g_vp_on = e ? atoi(e) : -2;
        if (g_vp_on >= 0) for (int z = 0; z < 4096; z++) cudaEventCreate(&g_vp_ev[z]);
    }
    const bool vp_this = (g_vp_on >= 0 && g_vp_call == g_vp_on);
    g_vp_call++;
#define VPB(nm) do { if (vp_this) vp_begin(nm, st); } while (0)
#define VPE() do { if (vp_this) vp_end(st); } while (0)
    // w5/r3/wide: wide-batch verify dispatch.
    //   T in [17,80] (KV4-direct or non-KV4): custom xpk4 row kernels for out_proj/qkvg/op
    //     + lib INT8 GEMM (W8A8 / W4A8 GLU) for in_proj/w13g/w2.
    //   T >= 81 or LDSN_WIDE=2: all-lib INT8 GEMM (measured best at m=72/96).
    //   LDSN_WIDE=0: disable hybrid (old mm16 path) for A/B profiling only.
    const int wmode = getenv("LDSN_WIDE") ? atoi(getenv("LDSN_WIDE")) : 1;
    const bool hyb_ok = hyb_on() && g_gemm_q8 && g_gemm_w4_i8_glu && wmode != 0;
    const bool hyb_custom = hyb_ok && wmode == 1 && T >= 17 && T <= 80 && !(g_kv4 && !g_kv4_direct);
    const bool hyb_lib = hyb_ok && T >= 17 && !hyb_custom;
    const bool hyb = hyb_custom || hyb_lib;
    const bool skip_attn = getenv("LD_SKIP_ATTN") != nullptr;
    const bool noxpk = getenv("LD_SKIP_XPK") != nullptr;
    const bool batchfeat = getenv("LDSN_NOBATCH") == nullptr;
    const char* epr = getenv("LDSN_POSTRPB"); const int post_rpb = epr ? atoi(epr) : 1;
    VPB("embed");
    k_embed_norm_slots<<<T, 256, 0, st>>>(M.embed, seqptrs, p0d, M.L[0].op_norm, EPS, S.ph, S.px, VT,
                                          (hyb_custom && !noxpk && M.L[0].kind != 0) ? S.xpkx : nullptr);
    VPE();
    for (int i = 0; i < NLAYERS; i++) {
        Layer& l = M.L[i];
        if (g_tap_on && i == 0) {
            int tk = -1; for (int z = 0; z < g_tap_n; z++) if (g_dfl_taps[z] == 0) tk = z;
            if (tk >= 0) {
                VPB("taps");
                if (batchfeat && N > 1)
                    k_feat_capb_multi<<<dim3(VT, N), 256, 0, st>>>(S.ph, p0d, VT, tk, g_tap_n, featptrs);
                else
                    for (int s = 0; s < N; s++)
                        k_feat_capb<<<VT, 256, 0, st>>>(S.ph + (size_t)s * VT * HID, VT, p0d + s, tk, g_tap_n, featptrs[s]);
                VPE();
            }
        }
        if (l.kind == 0) {
            VPB("inproj");
            if (hyb) {
                gemm_q8_stream(l.in_proj, S.px, S.pfb, l.in_proj.n, l.in_proj.k, T, 0, 128, 0, st);
            } else mm16(l.in_proj, S.px, S.pfb, 3 * HID, HID, T, st);
            VPE();
            VPB("conv");
            k_conv_slots<<<dim3(8, N), 256, 0, st>>>(S.pfb, convstate_ptrs + (size_t)i * N, l.conv_w, VT, S.pz,
                                                     convgflog_ptrs + (size_t)i * N,
                                                     (hyb_custom && !noxpk) ? S.xpkz : nullptr);
            VPE();
            VPB("outproj");
            if (hyb_custom) {
                launch_q8v_x4(8, l.out_proj, S.xpkz, S.pfb, HID, T, st);
            } else if (hyb) {
                const int G = (T <= 64) ? 128 : 64;
                gemm_q8_stream(l.out_proj, S.pz, S.pfb, l.out_proj.n, l.out_proj.k, T, 0, G, 3, st);
            } else mm16(l.out_proj, S.pz, S.pfb, HID, HID, T, st);
            VPE();
        } else {
            VPB("qkvg");
            if (hyb_custom) {
                launch_q8v_x4(4, l.qkvg, S.xpkx, S.pfb, QKVG_N, T, st);
            } else if (hyb) {
                const int G = (T <= 64) ? 64 : 128;
                const int ci = (T <= 64) ? 3 : 0;
                gemm_q8_stream(l.qkvg, S.px, S.pfb, l.qkvg.n, l.qkvg.k, T, 0, G, ci, st);
            } else mm16(l.qkvg, S.px, S.pfb, QKVG_N, HID, T, st);
            VPE();
            float* invf = (l.kind == 1) ? invf_full : invf_slide;
            if (!skip_attn && g_kv4 && l.kind == 1) {
                VPB("attn_full");
                if (g_kv4_direct && VT <= 8 && N > 1) {
                    // r2/direct head-packed batched direct attention (4 heads/block VT<=4, 2 heads VT<=8);
                    // output + xpk4 rows use slot*VT layout matching the wide custom op kernel.
                    bf16* const* kpl = kc_ptrs + (size_t)i * N;
                    bf16* const* vpl = vc_ptrs + (size_t)i * N;
                    __half* xpk = (hyb_custom && !noxpk) ? S.xpkz : nullptr;
                    if (VT <= 4)
                        k_attn_kv4_direct_smallT<4, true><<<dim3(NHEADS / 4, N), 256, 0, st>>>(
                            S.pfb, p0d, nullptr, VT, nullptr, nullptr, kpl, vpl,
                            S.pz, l.maxseq, l.q_norm, l.k_norm, invf, xpk, 1);
                    else
                        k_attn_kv4_direct_smallT<2, true><<<dim3(NHEADS / 2, N), 256, 0, st>>>(
                            S.pfb, p0d, nullptr, VT, nullptr, nullptr, kpl, vpl,
                            S.pz, l.maxseq, l.q_norm, l.k_norm, invf, xpk, 1);
                } else {
                    for (int sidx = 0; sidx < N; sidx++) {
                        Layer& ls = MS[sidx].L[i];
                        const bf16* fbs_b = (const bf16*)((const char*)S.pfb + (size_t)sidx * VT * QKVG_N * sizeof(float));
                        const float* fbs = (const float*)fbs_b;
                        const bf16* pq = (const bf16*)((const char*)S.pq + (size_t)sidx * VT * NHEADS * HD * sizeof(bf16));
                        bf16* oz = S.pz + (size_t)sidx * VT * HID;
                        if (g_kv4_direct && VT <= 8) {
                            k_attn_kv4_direct_small<<<dim3(NHEADS, 1), 256, 0, st>>>(
                                pq, fbs, 1, p0d + sidx, VT, ls.kc, ls.vc, oz,
                                ls.maxseq, l.q_norm, l.k_norm, invf, nullptr);
                        } else {
                            k_attn_prep_batch<<<dim3(20, VT), 128, 0, st>>>(
                                fbs, l.q_norm, l.k_norm, invf, 1, p0d + sidx, ls.kc, ls.vc,
                                S.pq + (size_t)sidx * VT * NHEADS * HD, ls.maxseq);
                            if (g_kv4_direct) {
                                if (g_kv4_mq >= 32)
                                    k_attn_kv4_direct_mma_q32<<<dim3(NHEADS, (VT + 31) / 32), 512, 0, st>>>(
                                        pq, fbs, p0d + sidx, VT, ls.kc, ls.vc, oz,
                                        ls.maxseq, l.q_norm, l.k_norm, invf);
                                else
                                    k_attn_kv4_direct_mma<<<dim3(NHEADS, (VT + 15) / 16), 256, 0, st>>>(
                                        pq, fbs, p0d + sidx, VT, ls.kc, ls.vc, oz,
                                        ls.maxseq, l.q_norm, l.k_norm, invf, nullptr);
                            } else {
                            k_kv4_dequant_layer<<<1024, 256, 0, st>>>(MS[sidx].kv4_sk, MS[sidx].kv4_sv,
                                ls.kc, ls.vc, MS[sidx].kv4_S, p0d + sidx, VT);
                            if (VT <= 8)
                                k_attn_small<1><<<dim3(NHEADS, 1), 256, 0, st>>>(
                                    pq, fbs, 1, p0d + sidx, VT, MS[sidx].kv4_sk, MS[sidx].kv4_sv,
                                    oz, MS[sidx].kv4_S, l.q_norm, l.k_norm, invf, nullptr);
                            else
                                k_attn_mma<false><<<dim3(NHEADS, (VT + 15) / 16), 256, 0, st>>>(
                                    pq, fbs, 1, p0d + sidx, VT, MS[sidx].kv4_sk, MS[sidx].kv4_sv,
                                    oz, MS[sidx].kv4_S, l.q_norm, l.k_norm, invf, nullptr);
                            }
                        }
                    }
                }
                VPE();
            } else if (!skip_attn) {
                __half* xzp = (hyb_custom && !noxpk) ? S.xpkz : nullptr;
                const bool a4 = VT <= 4 && getenv("LDSN_OLDATTN") == nullptr;
                VPB((l.kind == 2) ? "attn_slide" : "attn");
                if (l.kind == 2) {
                    // w5/r3/wide: sliding KV is BF16 even in KV4 mode; ring-wrap-safe batched
                    // fused attention (FAST_OK/slow-tile uint4 guard fixed) replaces the
                    // per-slot prep+mma loop.
                    if (g_kv4 && !g_kv4_slideb) {
                        // direct KVQ4_SLIDEB=0 escape hatch: per-slot prep+mma (use xpk row offset for wide custom op layout)
                        for (int sidx = 0; sidx < N; sidx++) {
                            Layer& ls = MS[sidx].L[i];
                            const float* fbs = (const float*)((const char*)S.pfb + (size_t)sidx * VT * QKVG_N * sizeof(float));
                            k_attn_prep_batch<<<dim3(20, VT), 128, 0, st>>>(
                                fbs, l.q_norm, l.k_norm, invf, 2, p0d + sidx, ls.kc, ls.vc,
                                S.pq + (size_t)sidx * VT * NHEADS * HD, ls.maxseq);
                            k_attn_mma<false><<<dim3(NHEADS, (VT + 15) / 16), 256, 0, st>>>(
                                S.pq + (size_t)sidx * VT * NHEADS * HD, fbs, 2, p0d + sidx, VT,
                                ls.kc, ls.vc, S.pz + (size_t)sidx * VT * HID, ls.maxseq, l.q_norm, l.k_norm, invf,
                                xzp, sidx * VT, 1);
                        }
                    } else if (a4)
                        k_attn_smallN4<2><<<dim3(4, N), 256, 0, st>>>(S.pq, S.pfb, l.kind, p0d, VT,
                            kc_ptrs + (size_t)i * N, vc_ptrs + (size_t)i * N, S.pz, l.maxseq,
                            l.q_norm, l.k_norm, invf, xzp);
                    else
                        k_attn_smallN<2><<<dim3(NHEADS, N), 256, 0, st>>>(S.pq, S.pfb, l.kind, p0d, VT,
                            kc_ptrs + (size_t)i * N, vc_ptrs + (size_t)i * N, S.pz, l.maxseq,
                            l.q_norm, l.k_norm, invf, xzp);
                } else {
                    if (a4)
                        k_attn_smallN4<1><<<dim3(4, N), 256, 0, st>>>(S.pq, S.pfb, l.kind, p0d, VT,
                            kc_ptrs + (size_t)i * N, vc_ptrs + (size_t)i * N, S.pz, l.maxseq,
                            l.q_norm, l.k_norm, invf, xzp);
                    else
                        k_attn_smallN<1><<<dim3(NHEADS, N), 256, 0, st>>>(S.pq, S.pfb, l.kind, p0d, VT,
                            kc_ptrs + (size_t)i * N, vc_ptrs + (size_t)i * N, S.pz, l.maxseq,
                            l.q_norm, l.k_norm, invf, xzp);
                }
                VPE();
            }
            VPB("op");
            if (hyb_custom) {
                launch_q8v_x4(8, l.op, S.xpkz, S.pfb, HID, T, st);
            } else if (hyb) {
                const int G = (T <= 64) ? 128 : 64;
                gemm_q8_stream(l.op, S.pz, S.pfb, l.op.n, l.op.k, T, 0, G, 3, st);
            } else mm16(l.op, S.pz, S.pfb, HID, HID, T, st);
            VPE();
        }
        VPB("post_op");
        if (post_rpb == 2)
            k_post_batch_slotsN<2><<<(T + 1) / 2, 512, 0, st>>>(S.ph, S.pfb, l.post_op, l.ffn_norm, EPS, S.px,
                                              nullptr, p0d, 0, g_tap_n, VT, nullptr, T);
        else if (post_rpb == 4)
            k_post_batch_slotsN<4><<<(T + 3) / 4, 512, 0, st>>>(S.ph, S.pfb, l.post_op, l.ffn_norm, EPS, S.px,
                                              nullptr, p0d, 0, g_tap_n, VT, nullptr, T);
        else
            k_post_batch_slots<<<T, 512, 0, st>>>(S.ph, S.pfb, l.post_op, l.ffn_norm, EPS, S.px,
                                              nullptr, p0d, 0, g_tap_n, VT, nullptr);
        VPE();
        VPB("w13");
        if (hyb) {
            const int ci13 = (T <= 64) ? 1 : 2;
            gemm_w4_i8_glu_stream(l.w13g, S.px, (void*)S.pact, W13_N, HID, T, 128, ci13, 100, st);
        } else {
            mm16(l.w13, S.px, S.pfb, W13_N, HID, T, st);
            k_silu_batch<<<(T * INTER + 255) / 256, 256, 0, st>>>(S.pfb, S.pact, T);
        }
        VPE();
        VPB("w2");
        if (hyb) {
            const int G = (T <= 64) ? 64 : 128;
            const int ci = (T <= 64) ? 2 : 0;
            gemm_q8_stream(l.w2, S.pact, S.pfb, l.w2.n, l.w2.k, T, 0, G, ci, st);
        } else mm16(l.w2, S.pact, S.pfb, HID, INTER, T, st);
        VPE();
        const bf16* nextw = (i + 1 < NLAYERS) ? M.L[i + 1].op_norm : M.final_norm;
        int tapn = -1;
        if (g_tap_on) {
            if (i + 1 < NLAYERS) { for (int z = 0; z < g_tap_n; z++) if (g_dfl_taps[z] == i + 1) tapn = z; }
            else if (g_ld_post23) tapn = 2;
        }
        const bool need_xpkx = hyb_custom && !noxpk && (i + 1 < NLAYERS) && (M.L[i + 1].kind != 0);
        VPB("post_ffn");
        if (post_rpb == 2)
            k_post_batch_slotsN<2><<<(T + 1) / 2, 512, 0, st>>>(S.ph, S.pfb, l.post_ffn, nextw, EPS, S.px,
                                              tapn >= 0 ? featptrs : nullptr, p0d, tapn, g_tap_n, VT,
                                              need_xpkx ? S.xpkx : nullptr, T);
        else if (post_rpb == 4)
            k_post_batch_slotsN<4><<<(T + 3) / 4, 512, 0, st>>>(S.ph, S.pfb, l.post_ffn, nextw, EPS, S.px,
                                              tapn >= 0 ? featptrs : nullptr, p0d, tapn, g_tap_n, VT,
                                              need_xpkx ? S.xpkx : nullptr, T);
        else
            k_post_batch_slots<<<T, 512, 0, st>>>(S.ph, S.pfb, l.post_ffn, nextw, EPS, S.px,
                                              tapn >= 0 ? featptrs : nullptr, p0d, tapn, g_tap_n, VT,
                                              need_xpkx ? S.xpkx : nullptr);
        VPE();
    }
    if (vp_this) {
        cudaStreamSynchronize(st);
        struct VAcc { const char* nm; double ms; int cnt; };
        std::vector<VAcc> acc;
        for (int z = 0; z < g_vp_n; z++) {
            float ms = 0; cudaEventElapsedTime(&ms, g_vp_ev[2 * z], g_vp_ev[2 * z + 1]);
            int f = -1;
            for (size_t q = 0; q < acc.size(); q++) if (strcmp(acc[q].nm, g_vp_lbl[z]) == 0) { f = (int)q; break; }
            if (f < 0) { acc.push_back({g_vp_lbl[z], 0.0, 0}); f = (int)acc.size() - 1; }
            acc[f].ms += ms; acc[f].cnt++;
        }
        double tot = 0;
        fprintf(stderr, "VPROF N=%d VT=%d T=%d stages=%d\n", N, VT, T, g_vp_n);
        for (auto& a : acc) {
            fprintf(stderr, "VPROF %-12s total %.3f ms  per-call %.2f us  n=%d\n", a.nm, a.ms, a.ms * 1000.0 / a.cnt, a.cnt);
            tot += a.ms;
        }
        fprintf(stderr, "VPROF sum %.3f ms\n", tot);
        g_vp_n = 0; g_vp_on = -2;
    }
#undef VPB
#undef VPE
#undef PCNDBG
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
__device__ float g_ams_pv[256 * 8];
__device__ int g_ams_pi[256 * 8], g_ams_pt[256 * 8], g_ams_pc[256];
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


static float* g_ldcap = nullptr;
// ================= Lottolabs DFlash-style drafter (block 8, 3 layers, taps 2/12/23) =================
#define LD_D 2048
#define LD_I 6144
#define LD_HD 128
#define LD_H 16
#define LD_KV 4
#define LD_BLK 8
#define LD_WIN 2048
#define LD_VD 65536
#define LD_KVD 512

struct LdLayer { bf16 *n1,*n2,*qnorm,*knorm,*wq,*wk,*wv,*wo,*wgate,*wup,*wdown; W4 wq4,wk4,wv4,wo4,wgate4,wup4,wdown4, wqkv4, w13g4, w13gu4; };
struct LdCtx {
    bf16 *fc,*hnorm,*gain,*maskbuf,*fnorm,*head;
    W4 fc4, head4, kv3_4;
    int quant;
    LdLayer L[3];
    int *vocab;
    bf16 *feat;             // per-slot target feature buffer [pos][3][HID] (w5/batch2)
    bf16 *ctxring;          // [WIN][D]
    bf16 *kring,*vring;     // [3][WIN][512]
    bf16 *b_x;              // [16][6144]
    bf16 *b_x2;             // [16][2048]
    bf16 *b_act;            // [16][6144]
    bf16 *qb,*kb,*vb,*ob,*hout;  // [16][2048],[16][512],[16][512],[16][2048],[16][2048]
    float *h;               // [16][2048]
    float *f_fc,*f_q,*f_k,*f_v,*f_o,*f_g,*f_u,*f_logits,*f_qkv,*f_gu,*f_kv3;
    int *dev_tok; float *dev_margin;
    int *a_dev, *anc_dev;
    float *argpart; int *argidx;
};

static float* g_ld_invf = nullptr;

__global__ void k_ld_taps_norm(const bf16* feat, int pos0, int T, bf16* xout) {
    int t = blockIdx.x;
    if (t >= 16) return;
    __shared__ float ws[8];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (t >= T) { for (int i = tid; i < LD_I; i += 256) xout[(size_t)t * LD_I + i] = f2b(0.f); return; }
    for (int k = 0; k < 3; k++) {
        int pos = feat_pos(pos0 + t);
        if (d_feat_q8) {
            const uint8_t* qrow = reinterpret_cast<const uint8_t*>(feat) + ((size_t)pos * 3 + k) * FEAT_Q8_ROW;
            ld_taps_row_q8(qrow, xout + (size_t)t * LD_I + k * LD_D, tid, ws);
            continue;
        }
        const bf16* fp = feat + ((size_t)pos * 3 + k) * LD_D;
        float s = 0.f;
        for (int i = tid; i < LD_D; i += 256) { float v = b2f(fp[i]); s += v * v; }
        s = warp_sum(s);
        if (lane == 0) ws[warp] = s;
        __syncthreads();
        float tot = 0.f; for (int q = 0; q < 8; q++) tot += ws[q];
        float r = rsqrtf(tot / (float)LD_D + 1e-6f);
        for (int i = tid; i < LD_D; i += 256) xout[(size_t)t * LD_I + k * LD_D + i] = f2b(b2f(fp[i]) * r);
        __syncthreads();
    }
}

__global__ void k_ld_ctx_norm(const float* fc_out, const bf16* w, int from, int T, bf16* ctxring, bf16* xrows) {
    int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float ws[8];
    if (t >= 16) return;
    bf16* xr = xrows + (size_t)t * LD_D;
    if (t >= T) { for (int i = tid; i < LD_D; i += 256) xr[i] = f2b(0.f); return; }
    const float* fp = fc_out + (size_t)t * LD_D;
    float s = 0.f; for (int i = tid; i < LD_D; i += 256) { float v = fp[i]; s += v * v; }
    s = warp_sum(s); if (lane == 0) ws[warp] = s; __syncthreads();
    float tot = 0.f; for (int q = 0; q < 8; q++) tot += ws[q];
    float r = rsqrtf(tot / (float)LD_D + 1e-5f);
    bf16* dst = ctxring + (size_t)((from + t) & (LD_WIN - 1)) * LD_D;
    for (int i = tid; i < LD_D; i += 256) { float v = fp[i] * r * b2f(w[i]); xr[i] = f2b(v); dst[i] = f2b(v); }
}

__global__ void k_ld_kvprep(const float* fk, const float* fv, const bf16* kn, const float* invf, int from, int T,
                            bf16* kring_l, bf16* vring_l) {
    int hh = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    if (t >= T) return;
    int pos = from + t;
    __shared__ float ws[4];
    int warp = tid >> 5, lane = tid & 31;
    const float* kp = fk + (size_t)t * 512 + hh * 128;
    float s = kp[tid] * kp[tid]; s = warp_sum(s);
    if (lane == 0) ws[warp] = s; __syncthreads();
    float r = rsqrtf((ws[0] + ws[1] + ws[2] + ws[3]) / 128.f + 1e-5f);
    int slot = pos & (LD_WIN - 1);
    if (tid < 64) {
        float a0 = kp[tid] * r * b2f(kn[tid]);
        float a1 = kp[tid + 64] * r * b2f(kn[tid + 64]);
        float ang = (float)pos * invf[tid];
        float c = __cosf(ang), sn = __sinf(ang);
        kring_l[(size_t)slot * 512 + hh * 128 + tid] = f2b(a0 * c - a1 * sn);
        kring_l[(size_t)slot * 512 + hh * 128 + tid + 64] = f2b(a1 * c + a0 * sn);
    }
    const float* vp = fv + (size_t)t * 512 + hh * 128;
    vring_l[(size_t)slot * 512 + hh * 128 + tid] = f2b(vp[tid]);
}

__global__ void k_ld_rmsw(const float* h, const bf16* w, bf16* out, int nrows) {
    int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float ws[8];
    if (t >= 16) return;
    if (t >= nrows) { for (int i = tid; i < LD_D; i += 256) out[(size_t)t * LD_D + i] = f2b(0.f); return; }
    const float* hp = h + (size_t)t * LD_D;
    float s = 0.f; for (int i = tid; i < LD_D; i += 256) { float v = hp[i]; s += v * v; }
    s = warp_sum(s); if (lane == 0) ws[warp] = s; __syncthreads();
    float tot = 0.f; for (int q = 0; q < 8; q++) tot += ws[q];
    float r = rsqrtf(tot / (float)LD_D + 1e-5f);
    for (int i = tid; i < LD_D; i += 256) out[(size_t)t * LD_D + i] = f2b(hp[i] * r * b2f(w[i]));
}

// fused k_ld_init + first rmsw: h = embed[anc] + gain*ctxring[a-1] + mask; out = rmsnorm(h)*w
__global__ void k_ld_init_rmsw(const bf16* embed, const int* anc, const bf16* gain, const bf16* ctxring, const int* ad,
                               const bf16* mask, const bf16* w, float* h, bf16* out) {
    int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float ws[8];
    if (t >= 8) return;
    int a = *ad;
    const bf16* erow = embed + (size_t)(*anc) * LD_D;
    const bf16* crow = ctxring + (size_t)((a - 1) & (LD_WIN - 1)) * LD_D;
    float hv[8];
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int j = tid + i * 256;
        float v = b2f(erow[j]) + b2f(gain[j]) * b2f(crow[j]) + b2f(mask[(size_t)t * LD_D + j]);
        h[(size_t)t * LD_D + j] = v;
        hv[i] = v;
        s += v * v;
    }
    s = warp_sum(s);
    if (lane == 0) ws[warp] = s;
    __syncthreads();
    float tot = 0.f;
    #pragma unroll
    for (int q = 0; q < 8; q++) tot += ws[q];
    float r = rsqrtf(tot / (float)LD_D + 1e-5f);
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int j = tid + i * 256;
        out[(size_t)t * LD_D + j] = f2b(hv[i] * r * b2f(w[j]));
    }
}

// multi-row-per-block addrmsw variant (same per-row 256-thread reduction order; fewer blocks, more warps/SM)
template <int RPB>
__global__ void __launch_bounds__(256 * RPB, 1) k_ld_addrmsw_p(float* h, const float* adds, const bf16* w, bf16* out) {
    int rl = threadIdx.x >> 8;
    int row = blockIdx.x * RPB + rl;
    int tid = threadIdx.x & 255, warp = tid >> 5, lane = tid & 31;
    __shared__ float ws[RPB][8];
    if (row >= 8) return;
    float* hp = h + (size_t)row * LD_D;
    const float* ap = adds + (size_t)row * LD_D;
    float hv[8];
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int j = tid + i * 256;
        float v = hp[j] + ap[j];
        hp[j] = v;
        hv[i] = v;
        s += v * v;
    }
    s = warp_sum(s);
    if (lane == 0) ws[rl][warp] = s;
    __syncthreads();
    float tot = 0.f;
    #pragma unroll
    for (int q = 0; q < 8; q++) tot += ws[rl][q];
    float r = rsqrtf(tot / (float)LD_D + 1e-5f);
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int j = tid + i * 256;
        out[(size_t)row * LD_D + j] = f2b(hv[i] * r * b2f(w[j]));
    }
}
// fused addh + rmsw: h += adds (in place); out = rmsnorm(h) * w  (bitwise same reduction order as k_ld_addh + k_ld_rmsw)
__global__ void k_ld_addrmsw(float* h, const float* adds, const bf16* w, bf16* out) {
    int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float ws[8];
    if (t >= 8) return;
    float* hp = h + (size_t)t * LD_D;
    const float* ap = adds + (size_t)t * LD_D;
    float hv[8];
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int j = tid + i * 256;
        float v = hp[j] + ap[j];
        hp[j] = v;
        hv[i] = v;
        s += v * v;
    }
    s = warp_sum(s);
    if (lane == 0) ws[warp] = s;
    __syncthreads();
    float tot = 0.f;
    #pragma unroll
    for (int q = 0; q < 8; q++) tot += ws[q];
    float r = rsqrtf(tot / (float)LD_D + 1e-5f);
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int j = tid + i * 256;
        out[(size_t)t * LD_D + j] = f2b(hv[i] * r * b2f(w[j]));
    }
}

__global__ void k_ld_init(const bf16* embed, const int* anc, const bf16* gain, const bf16* ctxring, const int* ad,
                          const bf16* mask, float* h) {
    int t = blockIdx.x;
    int a = *ad;
    const bf16* erow = embed + (size_t)(*anc) * LD_D;
    const bf16* crow = ctxring + (size_t)((a - 1) & (LD_WIN - 1)) * LD_D;
    if (t >= 16) return;
    if (t >= 8) { for (int j = threadIdx.x; j < LD_D; j += blockDim.x) h[(size_t)t * LD_D + j] = 0.f; return; }
    for (int j = threadIdx.x; j < LD_D; j += blockDim.x)
        h[(size_t)t * LD_D + j] = b2f(erow[j]) + b2f(gain[j]) * b2f(crow[j]) + b2f(mask[(size_t)t * LD_D + j]);
}

__global__ void k_ld_qkvprep(const float* fq, const float* fk, const float* fv, const bf16* qn, const bf16* kn,
                             const float* invf, const int* ad, bf16* qb, bf16* kb, bf16* vb) {
    int b = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    __shared__ float ws[4];
    int warp = tid >> 5, lane = tid & 31;
    int pos = *ad + t;
    const float* src = (b < 16) ? (fq + (size_t)t * LD_D + b * 128) : (fk + (size_t)t * 512 + (b - 16) * 128);
    const bf16* nw = (b < 16) ? qn : kn;
    float s = src[tid] * src[tid]; s = warp_sum(s);
    if (lane == 0) ws[warp] = s; __syncthreads();
    float r = rsqrtf((ws[0] + ws[1] + ws[2] + ws[3]) / 128.f + 1e-5f);
    if (tid < 64) {
        float a0 = src[tid] * r * b2f(nw[tid]);
        float a1 = src[tid + 64] * r * b2f(nw[tid + 64]);
        float ang = (float)pos * invf[tid];
        float c = __cosf(ang), sn = __sinf(ang);
        bf16* dst = (b < 16) ? (qb + (size_t)t * LD_D + b * 128) : (kb + (size_t)t * 512 + (b - 16) * 128);
        dst[tid] = f2b(a0 * c - a1 * sn);
        dst[tid + 64] = f2b(a1 * c + a0 * sn);
    }
    if (b >= 16) {
        const float* vp = fv + (size_t)t * 512 + (b - 16) * 128;
        vb[(size_t)t * 512 + (b - 16) * 128 + tid] = f2b(vp[tid]);
    }
}

// non-causal attention over context window ring [a-nctx, a) + block rows [0..T)
__global__ void k_ld_attn(const bf16* qb, const bf16* kb, const bf16* vb, const bf16* kring_l, const bf16* vring_l,
                          const int* ad, int T, bf16* out) {
    int h = blockIdx.x;
    int a = *ad;
    int nctx = (a < LD_WIN) ? a : LD_WIN;
    int wstart = a - nctx;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int r = tid >> 4, dg = tid & 15;
    int kvh = h / 4;
    __shared__ __align__(4) bf16 qs[16 * 128];
    __shared__ __align__(4) bf16 kt[32 * 128];
    __shared__ __align__(4) bf16 vt[32 * 128];
    __shared__ float sc[16 * 32];
    __shared__ float sh_m[16], sh_l[16];
    for (int i = tid; i < 16 * 128; i += 256) qs[i] = qb[(size_t)(i >> 7) * LD_D + h * 128 + (i & 127)];
    if (tid < 16) { sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; }
    __syncthreads();
    float acc[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    int nkeys = nctx + T;
    for (int base = 0; base < nkeys; base += 32) {
        int cnt = nkeys - base; if (cnt > 32) cnt = 32;
        for (int i = tid; i < cnt * 128; i += 256) {
            int jj = i >> 7, dd = i & 127;
            int j = base + jj;
            bf16 kv_, vv_;
            if (j < nctx) {
                int slot = (wstart + j) & (LD_WIN - 1);
                kv_ = kring_l[(size_t)slot * 512 + kvh * 128 + dd];
                vv_ = vring_l[(size_t)slot * 512 + kvh * 128 + dd];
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
                if (lane == 0) sc[rr * 32 + jj] = v * 0.08838834764831845f;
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
    if (r < 8) {
        float inv = 1.0f / sh_l[r];
        bf16* op = out + (size_t)r * LD_D + h * 128 + dg * 8;
        #pragma unroll
        for (int k = 0; k < 8; k++) op[k] = f2b(acc[k] * inv);
    }
}

__global__ void k_ld_addh(float* h, const float* adds) {
    int t = blockIdx.x;
    if (t >= 8) return;
    for (int j = threadIdx.x; j < LD_D; j += blockDim.x) h[(size_t)t * LD_D + j] += adds[(size_t)t * LD_D + j];
}

// GLU from concatenated [gate LD_I | up LD_I] float rows (stride 2*LD_I); same formula/order as k_ld_glu
__global__ void k_ld_glu2(const float* gu, bf16* out) {
    int c = blockIdx.x * 256 + threadIdx.x;
    int t = blockIdx.y;
    if (c >= LD_I || t >= 8) return;
    float gv = gu[(size_t)t * 2 * LD_I + c];
    float uv = gu[(size_t)t * 2 * LD_I + LD_I + c];
    out[(size_t)t * LD_I + c] = f2b((gv / (1.f + __expf(-gv))) * uv);
}

__global__ void k_ld_glu(const float* g, const float* u, bf16* out) {
    // 24 x-blocks of 256 cover LD_I=6144 for one row; blockIdx.y = row (0..7): 1 element per thread
    int c = blockIdx.x * 256 + threadIdx.x;
    int t = blockIdx.y;
    if (c >= LD_I || t >= 8) return;
    float gv = g[(size_t)t * LD_I + c];
    out[(size_t)t * LD_I + c] = f2b((gv / (1.f + __expf(-gv))) * u[(size_t)t * LD_I + c]);
}

__global__ void k_ld_gather_head(const bf16* embed, const int* vocab, bf16* head, int rows) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const bf16* src = embed + (size_t)vocab[r] * LD_D;
    bf16* dst = head + (size_t)r * LD_D;
    for (int i = threadIdx.x; i < LD_D; i += blockDim.x) dst[i] = src[i];
}

// single vectorized pass: per-thread top-2, deterministic merge (same best/margin values as the two-pass version)
__global__ void k_ld_argmax(const float* logits, int n, int* tokout, const int* vocab, float* margin) {
    int row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float sv1[32], sv2[32]; __shared__ int si1[32];
    const float* x = logits + (size_t)row * n;
    float v1 = -1e30f, v2 = -1e30f; int i1 = 0;
    int n4 = n >> 2;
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
    for (int i = (n4 << 2) + tid; i < n; i += blockDim.x) {
        float val = x[i];
        if (val > v1) { v2 = v1; v1 = val; i1 = i; }
        else if (val > v2) v2 = val;
    }
    // merge top-2 within warp: lane tree, deterministic
    for (int o = 16; o > 0; o >>= 1) {
        float ov1 = __shfl_down_sync(0xffffffffu, v1, o), ov2 = __shfl_down_sync(0xffffffffu, v2, o);
        int oi1 = __shfl_down_sync(0xffffffffu, i1, o);
        if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) { v2 = fmaxf(v1, ov2); v1 = ov1; i1 = oi1; }
        else v2 = fmaxf(ov1, v2);
    }
    if (lane == 0) { sv1[warp] = v1; sv2[warp] = v2; si1[warp] = i1; }
    __syncthreads();
    if (tid == 0) {
        float a1 = sv1[0], a2 = sv2[0]; int ai = si1[0];
        for (int q = 1; q < 32; q++) {
            float b1 = sv1[q], b2 = sv2[q]; int bi = si1[q];
            if (b1 > a1 || (b1 == a1 && bi < ai)) { a2 = fmaxf(a1, b2); a1 = b1; ai = bi; }
            else a2 = fmaxf(b1, a2);
        }
        tokout[row] = vocab[ai];
        margin[row] = a1 - a2;
    }
}

// Custom int4 m<=8 gemv: per-row arithmetic/reduction order identical to QEngine gemv_w4_kernel<1>
// with nwarps=4 (QE_GEMV_NW_FORCE=4), deeper weight load pipeline. NW=4, N = K/(128*NW) groups per warp.
__device__ __forceinline__ uint4 ld_ldg_stream(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ void ld_mma_bf16(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ld_dequant_w4(uint32_t q, uint32_t a[4]) {
    const __nv_bfloat162 bias = __halves2bfloat162(__float2bfloat16(136.f), __float2bfloat16(136.f));
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        uint32_t v = ((q >> (4 * j)) & 0x000F000Fu) | 0x43004300u;
        __nv_bfloat162 h = *reinterpret_cast<__nv_bfloat162*>(&v);
        h = __hsub2(h, bias);
        a[j] = *reinterpret_cast<uint32_t*>(&h);
    }
}
template <int NW, int N, int MINB, int GLU = 0, int PT = 1, int DMAX = 0, int ARG = 0>
__global__ void __launch_bounds__(NW * 32 * PT, MINB) k_ld_gemv4(const uint4* __restrict__ q, const bf16* __restrict__ s,
                                                      const bf16* __restrict__ x, int ldx,
                                                      float* __restrict__ y, int ldy, int m,
                                                      const float* __restrict__ gsrc = nullptr,
                                                      bf16* __restrict__ actout = nullptr,
                                                      float* __restrict__ argp = nullptr,
                                                      int* __restrict__ argi = nullptr) {
    constexpr int K = NW * N * 128;
    const int wg = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int tile = wg / NW, warp = wg % NW;
    const int r = blockIdx.x * PT + tile;
    const int g = lane >> 2, t = lane & 3;
    const uint4* qp = q + (size_t)r * (K >> 6) * 32 + lane;
    const bf16* sp = s + (size_t)r * (K >> 7) * 16;
    const bool act = g < m;
    const bf16* xr = x + (size_t)(act ? g : 0) * ldx + 2 * t;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    constexpr int D = (DMAX > 0) ? ((DMAX < N) ? DMAX : N) : ((N < 4) ? N : 4);
    uint4 wb[D][2];
    bf16 sb[D][2];
    #pragma unroll
    for (int i = 0; i < D; i++) {
        wb[i][0] = ld_ldg_stream(qp + (size_t)(2 * (warp * N + i)) * 32);
        wb[i][1] = ld_ldg_stream(qp + (size_t)(2 * (warp * N + i) + 1) * 32);
        sb[i][0] = sp[(warp * N + i) * 16 + g];
        sb[i][1] = sp[(warp * N + i) * 16 + g + 8];
    }
    #pragma unroll
    for (int i = 0; i < N; i++) {
        const uint4 w0 = wb[i % D][0], w1 = wb[i % D][1];
        const bf16 s0 = sb[i % D][0], s8 = sb[i % D][1];
        if (i + D < N) {
            wb[i % D][0] = ld_ldg_stream(qp + (size_t)(2 * (warp * N + i + D)) * 32);
            wb[i % D][1] = ld_ldg_stream(qp + (size_t)(2 * (warp * N + i + D) + 1) * 32);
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
            ld_dequant_w4(words[j], a);
            #pragma unroll
            for (int qq = 0; qq < 4; qq++) {
                __nv_bfloat162 h = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a[qq]), (qq & 1) ? sg8 : sg);
                a[qq] = *reinterpret_cast<uint32_t*>(&h);
            }
            uint32_t b0 = act ? *reinterpret_cast<const uint32_t*>(xr + k0) : 0u;
            uint32_t b1 = act ? *reinterpret_cast<const uint32_t*>(xr + k0 + 8) : 0u;
            ld_mma_bf16(acc, a, b0, b1);
        }
    }
    __shared__ float red[PT][NW][32][4];
    #pragma unroll
    for (int i = 0; i < 4; i++) red[tile][warp][lane][i] = acc[i];
    __syncthreads();
    if (warp != 0) return;
    #pragma unroll
    for (int w = 1; w < NW; w++)
        #pragma unroll
        for (int i = 0; i < 4; i++) acc[i] += red[tile][w][lane][i];
    const int n0 = 2 * t, n1 = 2 * t + 1;
    const int row0 = r * 16;
    if (GLU) {
        // fused GLU epilogue: act = bf16(silu(gsrc) * acc), same operand order as k_ld_glu
        const int c0 = row0 + g, c1 = row0 + g + 8;
        if (n0 < m) {
            float gv0 = gsrc[(size_t)n0 * ldy + c0];
            actout[(size_t)n0 * ldy + c0] = f2b((gv0 / (1.f + __expf(-gv0))) * acc[0]);
            float gv2 = gsrc[(size_t)n0 * ldy + c1];
            actout[(size_t)n0 * ldy + c1] = f2b((gv2 / (1.f + __expf(-gv2))) * acc[2]);
        }
        if (n1 < m) {
            float gv1 = gsrc[(size_t)n1 * ldy + c0];
            actout[(size_t)n1 * ldy + c0] = f2b((gv1 / (1.f + __expf(-gv1))) * acc[1]);
            float gv3 = gsrc[(size_t)n1 * ldy + c1];
            actout[(size_t)n1 * ldy + c1] = f2b((gv3 / (1.f + __expf(-gv3))) * acc[3]);
        }
    } else {
        if (n0 < m) { y[(size_t)n0 * ldy + row0 + g] = acc[0]; y[(size_t)n0 * ldy + row0 + g + 8] = acc[2]; }
        if (n1 < m) { y[(size_t)n1 * ldy + row0 + g] = acc[1]; y[(size_t)n1 * ldy + row0 + g + 8] = acc[3]; }
    }
    if (ARG) {
        // per-token top-2 over this block's 16 vocab rows (lanes sharing t cover g=0..7)
        int c0 = row0 + g, c1 = row0 + g + 8;
        float a1, a2; int ai;
        // token n0: acc[0]@c0, acc[2]@c1
        if (acc[2] > acc[0]) { a1 = acc[2]; ai = c1; a2 = acc[0]; }
        else { a1 = acc[0]; ai = c0; a2 = acc[2]; }
        float b1, b2; int bi;
        if (acc[3] > acc[1]) { b1 = acc[3]; bi = c1; b2 = acc[1]; }
        else { b1 = acc[1]; bi = c0; b2 = acc[3]; }
        #pragma unroll
        for (int o = 4; o <= 16; o <<= 1) {
            float ov1 = __shfl_xor_sync(0xffffffffu, a1, o), ov2 = __shfl_xor_sync(0xffffffffu, a2, o);
            int oi = __shfl_xor_sync(0xffffffffu, ai, o);
            if (ov1 > a1 || (ov1 == a1 && oi < ai)) { float n2 = fmaxf(a1, ov2); a1 = ov1; a2 = n2; ai = oi; }
            else a2 = fmaxf(ov1, a2);
            float pv1 = __shfl_xor_sync(0xffffffffu, b1, o), pv2 = __shfl_xor_sync(0xffffffffu, b2, o);
            int pi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (pv1 > b1 || (pv1 == b1 && pi < bi)) { float n2 = fmaxf(b1, pv2); b1 = pv1; b2 = n2; bi = pi; }
            else b2 = fmaxf(pv1, b2);
        }
        if (g == 0) {
            size_t pb = (size_t)r * 8;
            argp[(pb + n0) * 2 + 0] = a1; argp[(pb + n0) * 2 + 1] = a2; argi[pb + n0] = ai;
            argp[(pb + n1) * 2 + 0] = b1; argp[(pb + n1) * 2 + 1] = b2; argi[pb + n1] = bi;
        }
    }
}

// [smalls] row-batched W4 gemv: same per-token mma order as k_ld_gemv4, MCH*8 rows max.
// Weights are loaded once per tile and reused across token chunks (m up to 48 for S=16 VT=3).
template <int NW, int N, int MINB, int MCH, int DMAX = 0>
__global__ void __launch_bounds__(NW * 32, MINB) k_ld_gemv4_batch(
        const uint4* __restrict__ q, const bf16* __restrict__ s,
        const bf16* __restrict__ x, int ldx, float* __restrict__ y, int ldy, int m) {
    constexpr int K = NW * N * 128;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x;
    const int g = lane >> 2, t = lane & 3;
    const uint4* qp = q + (size_t)r * (K >> 6) * 32 + lane;
    const bf16* sp = s + (size_t)r * (K >> 7) * 16;
    float acc[MCH][4];
    const bf16* xr[MCH];
    bool act[MCH];
#pragma unroll
    for (int c = 0; c < MCH; c++) {
        int row = c * 8 + g;
        act[c] = row < m;
        xr[c] = x + (size_t)(act[c] ? row : 0) * ldx + 2 * t;
        acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f;
    }
    constexpr int D = (DMAX > 0) ? ((DMAX < N) ? DMAX : N) : ((N < 4) ? N : 4);
    uint4 wb[D][2];
    bf16 sb[D][2];
#pragma unroll
    for (int i = 0; i < D; i++) {
        wb[i][0] = ld_ldg_stream(qp + (size_t)(2 * (warp * N + i)) * 32);
        wb[i][1] = ld_ldg_stream(qp + (size_t)(2 * (warp * N + i) + 1) * 32);
        sb[i][0] = sp[(warp * N + i) * 16 + g];
        sb[i][1] = sp[(warp * N + i) * 16 + g + 8];
    }
#pragma unroll
    for (int i = 0; i < N; i++) {
        const uint4 w0 = wb[i % D][0], w1 = wb[i % D][1];
        const bf16 s0 = sb[i % D][0], s8 = sb[i % D][1];
        if (i + D < N) {
            wb[i % D][0] = ld_ldg_stream(qp + (size_t)(2 * (warp * N + i + D)) * 32);
            wb[i % D][1] = ld_ldg_stream(qp + (size_t)(2 * (warp * N + i + D) + 1) * 32);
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
            ld_dequant_w4(words[j], a);
#pragma unroll
            for (int qq = 0; qq < 4; qq++) {
                __nv_bfloat162 h = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a[qq]), (qq & 1) ? sg8 : sg);
                a[qq] = *reinterpret_cast<uint32_t*>(&h);
            }
#pragma unroll
            for (int c = 0; c < MCH; c++) {
                if (c * 8 < m) {
                    uint32_t b0 = act[c] ? *reinterpret_cast<const uint32_t*>(xr[c] + k0) : 0u;
                    uint32_t b1 = act[c] ? *reinterpret_cast<const uint32_t*>(xr[c] + k0 + 8) : 0u;
                    ld_mma_bf16(acc[c], a, b0, b1);
                }
            }
        }
    }
    __shared__ float red[NW][32][MCH * 4];
#pragma unroll
    for (int c = 0; c < MCH; c++)
#pragma unroll
        for (int i = 0; i < 4; i++) red[warp][lane][c * 4 + i] = acc[c][i];
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int w = 1; w < NW; w++)
#pragma unroll
        for (int c = 0; c < MCH; c++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[c][i] += red[w][lane][c * 4 + i];
    const int row0 = r * 16;
#pragma unroll
    for (int c = 0; c < MCH; c++) {
        int n0 = c * 8 + 2 * t, n1 = n0 + 1;
        if (n0 < m) { y[(size_t)n0 * ldy + row0 + g] = acc[c][0]; y[(size_t)n0 * ldy + row0 + g + 8] = acc[c][2]; }
        if (n1 < m) { y[(size_t)n1 * ldy + row0 + g] = acc[c][1]; y[(size_t)n1 * ldy + row0 + g + 8] = acc[c][3]; }
    }
}

// merge per-block top-2 partials deterministically (values identical to k_ld_argmax)
__global__ void k_ld_argmax_merge(const float* __restrict__ argp, const int* __restrict__ argi, int nblk,
                                  int* __restrict__ tokout, const int* __restrict__ vocab, float* __restrict__ margin) {
    int row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float sv1[8], sv2[8]; __shared__ int si1[8];
    float v1 = -1e30f, v2 = -1e30f; int i1 = 0;
    for (int b = tid; b < nblk; b += blockDim.x) {
        size_t idx = (size_t)b * 8 + row;
        float w1 = argp[idx * 2], w2 = argp[idx * 2 + 1]; int j1 = argi[idx];
        if (w1 > v1 || (w1 == v1 && j1 < i1)) { float n2 = fmaxf(v1, w2); v1 = w1; v2 = n2; i1 = j1; }
        else v2 = fmaxf(w1, v2);
    }
    for (int o = 16; o > 0; o >>= 1) {
        float ov1 = __shfl_down_sync(0xffffffffu, v1, o), ov2 = __shfl_down_sync(0xffffffffu, v2, o);
        int oi1 = __shfl_down_sync(0xffffffffu, i1, o);
        if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) { float n2 = fmaxf(v1, ov2); v1 = ov1; v2 = n2; i1 = oi1; }
        else v2 = fmaxf(ov1, v2);
    }
    if (lane == 0) { sv1[warp] = v1; sv2[warp] = v2; si1[warp] = i1; }
    __syncthreads();
    if (tid == 0) {
        float a1 = sv1[0], a2 = sv2[0]; int ai = si1[0];
        for (int q = 1; q < 8; q++) {
            float b1 = sv1[q], b2 = sv2[q]; int bi = si1[q];
            if (b1 > a1 || (b1 == a1 && bi < ai)) { float n2 = fmaxf(a1, b2); a1 = b1; a2 = n2; ai = bi; }
            else a2 = fmaxf(b1, a2);
        }
        tokout[row] = vocab[ai];
        margin[row] = a1 - a2;
    }
}

// Interleaved gate/up GLU gemv: matrix rows are [gate 8 | up 8] per 16-row tile (load_w4_glu layout).
// One launch replaces gate gemv + up_glu gemv; exact per-row math identical, epilogue computes
// bf16(silu(gate) * up) with the same operand order as k_ld_glu. Output is actout[8 x LD_I].
template <int NW, int N, int MINB, int PT = 1, int DMAX = 0>
__global__ void __launch_bounds__(NW * 32 * PT, MINB) k_ld_gemv4i(const uint4* __restrict__ q, const bf16* __restrict__ s,
                                                      const bf16* __restrict__ x, int ldx,
                                                      bf16* __restrict__ actout, int ldy, int m) {
    constexpr int K = NW * N * 128;
    const int wg = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int tile = wg / NW, warp = wg % NW;
    const int r = blockIdx.x * PT + tile;
    const int g = lane >> 2, t = lane & 3;
    const uint4* qp = q + (size_t)r * (K >> 6) * 32 + lane;
    const bf16* sp = s + (size_t)r * (K >> 7) * 16;
    const bool act = g < m;
    const bf16* xr = x + (size_t)(act ? g : 0) * ldx + 2 * t;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    constexpr int D = (DMAX > 0) ? ((DMAX < N) ? DMAX : N) : ((N < 4) ? N : 4);
    uint4 wb[D][2];
    bf16 sb[D][2];
    #pragma unroll
    for (int i = 0; i < D; i++) {
        wb[i][0] = ld_ldg_stream(qp + (size_t)(2 * (warp * N + i)) * 32);
        wb[i][1] = ld_ldg_stream(qp + (size_t)(2 * (warp * N + i) + 1) * 32);
        sb[i][0] = sp[(warp * N + i) * 16 + g];
        sb[i][1] = sp[(warp * N + i) * 16 + g + 8];
    }
    #pragma unroll
    for (int i = 0; i < N; i++) {
        const uint4 w0 = wb[i % D][0], w1 = wb[i % D][1];
        const bf16 s0 = sb[i % D][0], s8 = sb[i % D][1];
        if (i + D < N) {
            wb[i % D][0] = ld_ldg_stream(qp + (size_t)(2 * (warp * N + i + D)) * 32);
            wb[i % D][1] = ld_ldg_stream(qp + (size_t)(2 * (warp * N + i + D) + 1) * 32);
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
            ld_dequant_w4(words[j], a);
            #pragma unroll
            for (int qq = 0; qq < 4; qq++) {
                __nv_bfloat162 h = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a[qq]), (qq & 1) ? sg8 : sg);
                a[qq] = *reinterpret_cast<uint32_t*>(&h);
            }
            uint32_t b0 = act ? *reinterpret_cast<const uint32_t*>(xr + k0) : 0u;
            uint32_t b1 = act ? *reinterpret_cast<const uint32_t*>(xr + k0 + 8) : 0u;
            ld_mma_bf16(acc, a, b0, b1);
        }
    }
    __shared__ float red[PT][NW][32][4];
    #pragma unroll
    for (int i = 0; i < 4; i++) red[tile][warp][lane][i] = acc[i];
    __syncthreads();
    if (warp != 0) return;
    #pragma unroll
    for (int w = 1; w < NW; w++)
        #pragma unroll
        for (int i = 0; i < 4; i++) acc[i] += red[tile][w][lane][i];
    const int n0 = 2 * t, n1 = 2 * t + 1;
    const int c = r * 8 + g;
    if (n0 < m) {
        float gv = acc[0], uv = acc[2];
        actout[(size_t)n0 * ldy + c] = f2b((gv / (1.f + __expf(-gv))) * uv);
    }
    if (n1 < m) {
        float gv = acc[1], uv = acc[3];
        actout[(size_t)n1 * ldy + c] = f2b((gv / (1.f + __expf(-gv))) * uv);
    }
}

__device__ __forceinline__ float ld_qk_p4(const float* qp, const float* kp, int g) {
    float4 q4 = *reinterpret_cast<const float4*>(qp + 4 * g);
    float4 k4 = *reinterpret_cast<const float4*>(kp + 4 * g);
    float s = 0.f;
    s = fmaf(q4.x, k4.x, s); s = fmaf(q4.y, k4.y, s);
    s = fmaf(q4.z, k4.z, s); s = fmaf(q4.w, k4.w, s);
    return s;
}
__device__ __forceinline__ float ld_qk_p4r(float4 q4, const float* kp, int g) {
    float4 k4 = *reinterpret_cast<const float4*>(kp + 4 * g);
    float s = 0.f;
    s = fmaf(q4.x, k4.x, s); s = fmaf(q4.y, k4.y, s);
    s = fmaf(q4.z, k4.z, s); s = fmaf(q4.w, k4.w, s);
    return s;
}

// Fused q/k/v prep (rmsnorm + rope on q,k; v copy) + attention for T<=8 rows, one warp per query row.
// Bitwise-equivalent to k_ld_qkvprep + k_ld_attn (same reduction trees / op order), QKV input is the
// concatenated [q 2048 | k 512 | v 512] gemv output (row stride 3072).
// reference copy of round-1 attention (kept for bitwise A/B tests via LDATTEST)
__global__ void __launch_bounds__(256, 1) k_ld_attn2_ref(const float* fqkv, const bf16* qn, const bf16* kn, const float* invf, const int* ad,
                           const bf16* kring_l, const bf16* vring_l, int T, bf16* out) {
    int h = blockIdx.x;
    int kvh = h / 4;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int a = *ad;
    int nctx = (a < LD_WIN) ? a : LD_WIN;
    int wstart = a - nctx;
    int nkeys = nctx + T;
    __shared__ __align__(16) float qf[8][128];
    __shared__ __align__(16) bf16 kbs[8][128];
    __shared__ __align__(16) bf16 vbs[8][128];
    __shared__ __align__(16) float ktf[32 * 132];
    __shared__ __align__(16) float vtf[32 * 132];
    __shared__ float sc[8][32];
    __shared__ float sh_m[8], sh_l[8];
    __shared__ float ws[2][4];

    // ---- prologue: q/k norm+rope for this head/kvh (rows 0..7), one warp per row; v copy
    {
        int w = warp, ln = lane;
        // q row w
        {
            const float* src = fqkv + (size_t)w * 3072 + h * 128;
            float v0 = src[ln], v1 = src[ln + 32], v2 = src[ln + 64], v3 = src[ln + 96];
            float s0 = warp_sum(v0 * v0), s1 = warp_sum(v1 * v1), s2 = warp_sum(v2 * v2), s3 = warp_sum(v3 * v3);
            s0 = __shfl_sync(0xffffffffu, s0, 0); s1 = __shfl_sync(0xffffffffu, s1, 0);
            s2 = __shfl_sync(0xffffffffu, s2, 0); s3 = __shfl_sync(0xffffffffu, s3, 0);
            float r = rsqrtf((s0 + s1 + s2 + s3) / 128.f + 1e-5f);
            float a0 = v0 * r * b2f(qn[ln]), a1 = v2 * r * b2f(qn[ln + 64]);
            float ang = (float)(a + w) * invf[ln];
            float c = __cosf(ang), sn = __sinf(ang);
            qf[w][ln] = b2f(f2b(a0 * c - a1 * sn));
            qf[w][ln + 64] = b2f(f2b(a1 * c + a0 * sn));
            float b0 = v1 * r * b2f(qn[ln + 32]), b1 = v3 * r * b2f(qn[ln + 96]);
            float ang2 = (float)(a + w) * invf[ln + 32];
            float c2 = __cosf(ang2), s2n = __sinf(ang2);
            qf[w][ln + 32] = b2f(f2b(b0 * c2 - b1 * s2n));
            qf[w][ln + 96] = b2f(f2b(b1 * c2 + b0 * s2n));
        }
        // k row w (kvh slice)
        {
            const float* src = fqkv + (size_t)w * 3072 + 2048 + kvh * 128;
            float v0 = src[ln], v1 = src[ln + 32], v2 = src[ln + 64], v3 = src[ln + 96];
            float s0 = warp_sum(v0 * v0), s1 = warp_sum(v1 * v1), s2 = warp_sum(v2 * v2), s3 = warp_sum(v3 * v3);
            s0 = __shfl_sync(0xffffffffu, s0, 0); s1 = __shfl_sync(0xffffffffu, s1, 0);
            s2 = __shfl_sync(0xffffffffu, s2, 0); s3 = __shfl_sync(0xffffffffu, s3, 0);
            float r = rsqrtf((s0 + s1 + s2 + s3) / 128.f + 1e-5f);
            float a0 = v0 * r * b2f(kn[ln]), a1 = v2 * r * b2f(kn[ln + 64]);
            float ang = (float)(a + w) * invf[ln];
            float c = __cosf(ang), sn = __sinf(ang);
            kbs[w][ln] = f2b(a0 * c - a1 * sn);
            kbs[w][ln + 64] = f2b(a1 * c + a0 * sn);
            float b0 = v1 * r * b2f(kn[ln + 32]), b1 = v3 * r * b2f(kn[ln + 96]);
            float ang2 = (float)(a + w) * invf[ln + 32];
            float c2 = __cosf(ang2), s2n = __sinf(ang2);
            kbs[w][ln + 32] = f2b(b0 * c2 - b1 * s2n);
            kbs[w][ln + 96] = f2b(b1 * c2 + b0 * s2n);
        }
        // v row w copy
        {
            const float* src = fqkv + (size_t)w * 3072 + 2560 + kvh * 128;
            vbs[w][ln] = f2b(src[ln]); vbs[w][ln + 32] = f2b(src[ln + 32]);
            vbs[w][ln + 64] = f2b(src[ln + 64]); vbs[w][ln + 96] = f2b(src[ln + 96]);
        }
    }
    if (tid < 8) { sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; }
    __syncthreads();

    // ---- attention: warp = query row (0..7), lane = key within 32-key chunk
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int base = 0; base < nkeys; base += 32) {
        int cnt = nkeys - base; if (cnt > 32) cnt = 32;
        {
            int jj = tid & 31, wb = tid >> 5;
            if (jj < cnt) {
                int j = base + jj;
                int dd0 = wb * 16;
                const bf16* kp; const bf16* vp;
                if (j < nctx) {
                    int slot = (wstart + j) & (LD_WIN - 1);
                    kp = kring_l + (size_t)slot * 512 + kvh * 128 + dd0;
                    vp = vring_l + (size_t)slot * 512 + kvh * 128 + dd0;
                } else {
                    int r = j - nctx;
                    kp = &kbs[r][dd0]; vp = &vbs[r][dd0];
                }
                const uint4* k4 = reinterpret_cast<const uint4*>(kp);
                const uint4* v4 = reinterpret_cast<const uint4*>(vp);
                uint4 ka = k4[0], kb = k4[1], va = v4[0], vb = v4[1];
                uint32_t kw[8] = {ka.x, ka.y, ka.z, ka.w, kb.x, kb.y, kb.z, kb.w};
                uint32_t vw[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    float2 k0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kw[2 * u]));
                    float2 k1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kw[2 * u + 1]));
                    float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw[2 * u]));
                    float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw[2 * u + 1]));
                    *reinterpret_cast<float4*>(&ktf[jj * 132 + dd0 + 4 * u]) = make_float4(k0.x, k0.y, k1.x, k1.y);
                    *reinterpret_cast<float4*>(&vtf[jj * 132 + dd0 + 4 * u]) = make_float4(v0.x, v0.y, v1.x, v1.y);
                }
            }
        }
        __syncthreads();
        // scores: lane jj = key jj; exact warp_sum tree over the 32 4-dim partial dots
        float score = -1e30f;
        if (lane < cnt) {
            const float* qp = qf[warp];
            const float* kp = ktf + lane * 132;
            // exact warp_sum tree over the 32 4-dim partials: A_l=p_l+p_{l+16}, B_l=A_l+A_{l+8},
            // C_l=B_l+B_{l+4}, D_l=C_l+C_{l+2}, E=D_0+D_1
            #define LD_B(l) ( (ld_qk_p4(qp, kp, (l)) + ld_qk_p4(qp, kp, (l) + 16)) + (ld_qk_p4(qp, kp, (l) + 8) + ld_qk_p4(qp, kp, (l) + 24)) )
            float c0 = LD_B(0) + LD_B(4), c1 = LD_B(1) + LD_B(5), c2 = LD_B(2) + LD_B(6), c3 = LD_B(3) + LD_B(7);
            #undef LD_B
            score = (((c0 + c2) + (c1 + c3))) * 0.08838834764831845f;
        }
        // softmax (same tree as warp_maxf / warp_sum)
        float tm = (lane < cnt) ? score : -1e30f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) tm = fmaxf(tm, __shfl_down_sync(0xffffffffu, tm, o));
        tm = __shfl_sync(0xffffffffu, tm, 0);
        float m_old = sh_m[warp];
        float nm = fmaxf(m_old, tm);
        float fac = expf(m_old - nm);
        float e = (lane < cnt) ? expf(score - nm) : 0.f;
        float ts = e;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ts += __shfl_down_sync(0xffffffffu, ts, o);
        ts = __shfl_sync(0xffffffffu, ts, 0);
        if (lane < cnt) sc[warp][lane] = e;
        if (lane == 0) { sh_m[warp] = nm; sh_l[warp] = sh_l[warp] * fac + ts; }
        #pragma unroll
        for (int k = 0; k < 4; k++) acc[k] *= fac;
        __syncwarp();
        if (cnt == 32) {
            #pragma unroll
            for (int jj = 0; jj < 32; jj++) {
                float w = sc[warp][jj];
                float4 v4 = *reinterpret_cast<const float4*>(&vtf[jj * 132 + 4 * lane]);
                acc[0] = fmaf(w, v4.x, acc[0]);
                acc[1] = fmaf(w, v4.y, acc[1]);
                acc[2] = fmaf(w, v4.z, acc[2]);
                acc[3] = fmaf(w, v4.w, acc[3]);
            }
        } else {
            for (int jj = 0; jj < cnt; jj++) {
                float w = sc[warp][jj];
                float4 v4 = *reinterpret_cast<const float4*>(&vtf[jj * 132 + 4 * lane]);
                acc[0] = fmaf(w, v4.x, acc[0]);
                acc[1] = fmaf(w, v4.y, acc[1]);
                acc[2] = fmaf(w, v4.z, acc[2]);
                acc[3] = fmaf(w, v4.w, acc[3]);
            }
        }
        __syncthreads();
    }
    __syncthreads();
    {
        float inv = 1.0f / sh_l[warp];
        bf16* op = out + (size_t)warp * LD_D + h * 128;
        #pragma unroll
        for (int k = 0; k < 4; k++) op[4 * lane + k] = f2b(acc[k] * inv);
    }
}

__device__ __forceinline__ float ld_qk_p4b(const float* qp, const bf16* kp, int g) {
    float4 q4 = *reinterpret_cast<const float4*>(qp + 4 * g);
    uint2 kw = *reinterpret_cast<const uint2*>(kp + 4 * g);
    float2 k0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kw.x));
    float2 k1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kw.y));
    float s = 0.f;
    s = fmaf(q4.x, k0.x, s); s = fmaf(q4.y, k0.y, s);
    s = fmaf(q4.z, k1.x, s); s = fmaf(q4.w, k1.y, s);
    return s;
}
// bf16-shared variant of k_ld_attn2s: same arithmetic/order (bitwise identical), half shared traffic,
// no bf16->float conversion in staging, register prefetch of next 32-key tile.
template <int RPB, int NW = RPB>
__global__ void __launch_bounds__(NW * 32, 1) k_ld_attn2sb(const float* fqkv, const bf16* qn, const bf16* kn, const float* invf, const int* ad,
                           const bf16* kring_l, const bf16* vring_l, int T, bf16* out) {
    constexpr int RB = 8 / RPB;
    int h = blockIdx.x / RB;
    int r0 = (blockIdx.x % RB) * RPB;
    int kvh = h / 4;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int a = *ad;
    int nctx = (a < LD_WIN) ? a : LD_WIN;
    int wstart = a - nctx;
    int nkeys = nctx + T;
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

// Round-2 split-row attention: RPB query rows per block (NWARPS=RPB warps, one warp per row),
// exact same per-row score/softmax/value arithmetic and order as k_ld_attn2_ref. Grid = 16*(8/RPB):
// spreads the 16 heads over more SMs (32 blocks for RPB=4, 64 for RPB=2) at the cost of duplicating the
// k/v staging/prologue per block; per-block shared-memory pipe contention is reduced proportionally.
template <int RPB, int NW = RPB>
__global__ void __launch_bounds__(NW * 32, 1) k_ld_attn2s(const float* fqkv, const bf16* qn, const bf16* kn, const float* invf, const int* ad,
                           const bf16* kring_l, const bf16* vring_l, int T, bf16* out) {
    constexpr int RB = 8 / RPB;
    int h = blockIdx.x / RB;
    int r0 = (blockIdx.x % RB) * RPB;
    int kvh = h / 4;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int a = *ad;
    int nctx = (a < LD_WIN) ? a : LD_WIN;
    int wstart = a - nctx;
    int nkeys = nctx + T;
    __shared__ __align__(16) float qf[RPB][128];
    __shared__ __align__(16) bf16 kbs[8][128];
    __shared__ __align__(16) bf16 vbs[8][128];
    __shared__ __align__(16) float ktf[32 * 132];
    __shared__ __align__(16) float vtf[32 * 132];
    __shared__ float sc[RPB][32];
    __shared__ float sh_m[RPB], sh_l[RPB];

    // prologue: q norm+rope for this block's rows; k norm+rope + v copy for all 8 block rows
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
    for (int base = 0; base < nkeys; base += 32) {
        int cnt = nkeys - base; if (cnt > 32) cnt = 32;
        {
            const int kg = lane >> 3, dc = lane & 7;
            #pragma unroll
            for (int p = 0; p < 8 / SW; p++) {
                int jj = warp * (32 / SW) + p * 4 + kg;
                if (warp < SW && jj < cnt) {
                    int j = base + jj;
                    const bf16* kp; const bf16* vp;
                    if (j < nctx) {
                        int slot = (wstart + j) & (LD_WIN - 1);
                        kp = kring_l + (size_t)slot * 512 + kvh * 128;
                        vp = vring_l + (size_t)slot * 512 + kvh * 128;
                    } else {
                        int r = j - nctx;
                        kp = kbs[r]; vp = vbs[r];
                    }
                    uint4 k0 = *reinterpret_cast<const uint4*>(kp + dc * 8);
                    uint4 k1 = *reinterpret_cast<const uint4*>(kp + 64 + dc * 8);
                    uint4 v0 = *reinterpret_cast<const uint4*>(vp + dc * 8);
                    uint4 v1 = *reinterpret_cast<const uint4*>(vp + 64 + dc * 8);
                    uint32_t kw[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
                    uint32_t vw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                    int o0 = jj * 132 + dc * 8;
                    #pragma unroll
                    for (int u = 0; u < 2; u++) {
                        float2 ka = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kw[2 * u]));
                        float2 kb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kw[2 * u + 1]));
                        float2 va = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw[2 * u]));
                        float2 vb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw[2 * u + 1]));
                        *reinterpret_cast<float4*>(&ktf[o0 + 4 * u]) = make_float4(ka.x, ka.y, kb.x, kb.y);
                        *reinterpret_cast<float4*>(&vtf[o0 + 4 * u]) = make_float4(va.x, va.y, vb.x, vb.y);
                    }
                    #pragma unroll
                    for (int u = 0; u < 2; u++) {
                        float2 ka = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kw[4 + 2 * u]));
                        float2 kb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kw[4 + 2 * u + 1]));
                        float2 va = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw[4 + 2 * u]));
                        float2 vb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw[4 + 2 * u + 1]));
                        *reinterpret_cast<float4*>(&ktf[o0 + 64 + 4 * u]) = make_float4(ka.x, ka.y, kb.x, kb.y);
                        *reinterpret_cast<float4*>(&vtf[o0 + 64 + 4 * u]) = make_float4(va.x, va.y, vb.x, vb.y);
                    }
                }
            }
        }
        __syncthreads();
        if (warp < RPB) {
            float score = -1e30f;
            if (lane < cnt) {
                const float* qp = qf[warp];
                const float* kp = ktf + lane * 132;
                #define LD_B(l) ( (ld_qk_p4(qp, kp, (l)) + ld_qk_p4(qp, kp, (l) + 16)) + (ld_qk_p4(qp, kp, (l) + 8) + ld_qk_p4(qp, kp, (l) + 24)) )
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
            float fac = expf(m_old - nm);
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
                    float4 v4 = *reinterpret_cast<const float4*>(&vtf[jj * 132 + 4 * lane]);
                    acc[0] = fmaf(w, v4.x, acc[0]); acc[1] = fmaf(w, v4.y, acc[1]);
                    acc[2] = fmaf(w, v4.z, acc[2]); acc[3] = fmaf(w, v4.w, acc[3]);
                }
            } else {
                for (int jj = 0; jj < cnt; jj++) {
                    float w = sc[warp][jj];
                    float4 v4 = *reinterpret_cast<const float4*>(&vtf[jj * 132 + 4 * lane]);
                    acc[0] = fmaf(w, v4.x, acc[0]); acc[1] = fmaf(w, v4.y, acc[1]);
                    acc[2] = fmaf(w, v4.z, acc[2]); acc[3] = fmaf(w, v4.w, acc[3]);
                }
            }
        }
        __syncthreads();
    }
    __syncthreads();
    if (warp < RPB) {
        float inv = 1.0f / sh_l[warp];
        bf16* op = out + (size_t)(r0 + warp) * LD_D + h * 128;
        #pragma unroll
        for (int k = 0; k < 4; k++) op[4 * lane + k] = f2b(acc[k] * inv);
    }
}

// device-position variants for the encode path run inside the verify CUDA graph (same math as k_ld_taps_norm / k_ld_ctx_norm / k_ld_kvprep3)
__global__ void k_ld_taps_norm_d(const bf16* feat, const int* p0d, int T, bf16* xout) {
    int t = blockIdx.x;
    if (t >= T) return;
    int pos0 = *p0d;
    __shared__ float ws[8];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int k = 0; k < 3; k++) {
        int pos = feat_pos(pos0 + t);
        if (d_feat_q8) {
            const uint8_t* qrow = reinterpret_cast<const uint8_t*>(feat) + ((size_t)pos * 3 + k) * FEAT_Q8_ROW;
            ld_taps_row_q8(qrow, xout + (size_t)t * LD_I + k * LD_D, tid, ws);
            continue;
        }
        const bf16* fp = feat + ((size_t)pos * 3 + k) * LD_D;
        float s = 0.f;
        for (int i = tid; i < LD_D; i += 256) { float v = b2f(fp[i]); s += v * v; }
        s = warp_sum(s);
        if (lane == 0) ws[warp] = s;
        __syncthreads();
        float tot = 0.f; for (int q = 0; q < 8; q++) tot += ws[q];
        float r = rsqrtf(tot / (float)LD_D + 1e-6f);
        for (int i = tid; i < LD_D; i += 256) xout[(size_t)t * LD_I + k * LD_D + i] = f2b(b2f(fp[i]) * r);
        __syncthreads();
    }
}
__global__ void k_ld_ctx_norm_d(const float* fc_out, const bf16* w, const int* p0d, int T, bf16* ctxring, bf16* xrows) {
    int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (t >= T) return;
    int from = *p0d;
    __shared__ float ws[8];
    bf16* xr = xrows + (size_t)t * LD_D;
    const float* fp = fc_out + (size_t)t * LD_D;
    float s = 0.f; for (int i = tid; i < LD_D; i += 256) { float v = fp[i]; s += v * v; }
    s = warp_sum(s); if (lane == 0) ws[warp] = s; __syncthreads();
    float tot = 0.f; for (int q = 0; q < 8; q++) tot += ws[q];
    float r = rsqrtf(tot / (float)LD_D + 1e-5f);
    bf16* dst = ctxring + (size_t)((from + t) & (LD_WIN - 1)) * LD_D;
    for (int i = tid; i < LD_D; i += 256) { float v = fp[i] * r * b2f(w[i]); xr[i] = f2b(v); dst[i] = f2b(v); }
}
__global__ void k_ld_kvprep3_d(const float* fkv, const bf16* kn0, const bf16* kn1, const bf16* kn2, const float* invf,
                               const int* p0d, int T, bf16* kring_base, bf16* vring_base) {
    int hh = blockIdx.x, t = blockIdx.y, l = blockIdx.z, tid = threadIdx.x;
    if (t >= T) return;
    int pos = *p0d + t;
    __shared__ float ws[4];
    int warp = tid >> 5, lane = tid & 31;
    const float* kp = fkv + (size_t)t * 3072 + l * 512 + hh * 128;
    const bf16* kn = (l == 0) ? kn0 : ((l == 1) ? kn1 : kn2);
    bf16* kring_l = kring_base + (size_t)l * LD_WIN * 512;
    bf16* vring_l = vring_base + (size_t)l * LD_WIN * 512;
    float s = kp[tid] * kp[tid]; s = warp_sum(s);
    if (lane == 0) ws[warp] = s; __syncthreads();
    float r = rsqrtf((ws[0] + ws[1] + ws[2] + ws[3]) / 128.f + 1e-5f);
    int slot = pos & (LD_WIN - 1);
    if (tid < 64) {
        float a0 = kp[tid] * r * b2f(kn[tid]);
        float a1 = kp[tid + 64] * r * b2f(kn[tid + 64]);
        float ang = (float)pos * invf[tid];
        float c = __cosf(ang), sn = __sinf(ang);
        kring_l[(size_t)slot * 512 + hh * 128 + tid] = f2b(a0 * c - a1 * sn);
        kring_l[(size_t)slot * 512 + hh * 128 + tid + 64] = f2b(a1 * c + a0 * sn);
    }
    const float* vp = fkv + (size_t)t * 3072 + 1536 + l * 512 + hh * 128;
    vring_l[(size_t)slot * 512 + hh * 128 + tid] = f2b(vp[tid]);
}

// fused encode kvprep for all 3 drafter layers: fkv rows are [k0|k1|k2|v0|v1|v2] (512 each)
__global__ void k_ld_kvprep3(const float* fkv, const bf16* kn0, const bf16* kn1, const bf16* kn2, const float* invf,
                             int from, int T, bf16* kring_base, bf16* vring_base) {
    int hh = blockIdx.x, t = blockIdx.y, l = blockIdx.z, tid = threadIdx.x;
    if (t >= T) return;
    int pos = from + t;
    __shared__ float ws[4];
    int warp = tid >> 5, lane = tid & 31;
    const float* kp = fkv + (size_t)t * 3072 + l * 512 + hh * 128;
    const bf16* kn = (l == 0) ? kn0 : ((l == 1) ? kn1 : kn2);
    bf16* kring_l = kring_base + (size_t)l * LD_WIN * 512;
    bf16* vring_l = vring_base + (size_t)l * LD_WIN * 512;
    float s = kp[tid] * kp[tid]; s = warp_sum(s);
    if (lane == 0) ws[warp] = s; __syncthreads();
    float r = rsqrtf((ws[0] + ws[1] + ws[2] + ws[3]) / 128.f + 1e-5f);
    int slot = pos & (LD_WIN - 1);
    if (tid < 64) {
        float a0 = kp[tid] * r * b2f(kn[tid]);
        float a1 = kp[tid + 64] * r * b2f(kn[tid + 64]);
        float ang = (float)pos * invf[tid];
        float c = __cosf(ang), sn = __sinf(ang);
        kring_l[(size_t)slot * 512 + hh * 128 + tid] = f2b(a0 * c - a1 * sn);
        kring_l[(size_t)slot * 512 + hh * 128 + tid + 64] = f2b(a1 * c + a0 * sn);
    }
    const float* vp = fkv + (size_t)t * 3072 + 1536 + l * 512 + hh * 128;
    vring_l[(size_t)slot * 512 + hh * 128 + tid] = f2b(vp[tid]);
}

// fused target-state save/restore for all NLAYERS layers (one launch instead of 13 copies + 11 kv kernels)
struct LdSaveLay { bf16* state; bf16* kc; bf16* vc; bf16* bk; bf16* bv; const bf16* gflog; int kind; int S; };
static LdSaveLay* g_ld_savelay = nullptr;

// [smalls3] device-side verify-row prep: seqs[p0..p0+T-1] = {anchor, dev_tok[1..T-1]}; *p0d = p0
__global__ void k_ld_fill_vt(int* seqs, int* p0d, const int* anc_dev, const int* dev_tok, int T) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        int a = anc_dev[1];
        seqs[a] = anc_dev[0];
        for (int i = 1; i < T; i++) seqs[a + i] = dev_tok[i];
        *p0d = a;
    }
}

// [smalls3] conv-state only: attn K/V cache entries beyond the accepted rows are never read
// (the next verify batch rewrites every slot up to its p_last before attention reads them, and the
// ring/linear history is untouched), so only the recurrent conv state needs save/rollback.
__global__ void k_ld_save_all(const LdSaveLay* sl, int p0) {
    int l = blockIdx.y, bx = blockIdx.x, tid = threadIdx.x;
    const LdSaveLay& s = sl[l];
    if (s.kind != 0) return;
    int idx = bx * blockDim.x + tid;
    if (idx < (HID * 6) / 8) ((uint4*)s.bk)[idx] = ((const uint4*)s.state)[idx];
}
__global__ void k_ld_restore_all(const LdSaveLay* sl, int p0, int keep) {
    int l = blockIdx.y, bx = blockIdx.x, tid = threadIdx.x;
    const LdSaveLay& s = sl[l];
    if (s.kind != 0) return;
    int d = bx * blockDim.x + tid;
    if (d >= HID) return;
    float hist[6];
    #pragma unroll
    for (int k = 0; k < 6; k++) hist[k] = b2f(s.bk[d * 6 + k]);
    for (int t = 0; t < keep; t++) {
        #pragma unroll
        for (int k = 0; k < 5; k++) hist[k] = hist[k + 1];
        hist[5] = b2f(s.gflog[(size_t)t * HID + d]);
    }
    #pragma unroll
    for (int k = 0; k < 6; k++) s.state[d * 6 + k] = f2b(hist[k]);
}
// [w5/r2/graphs] device-keep variant: reads the rollback row count from device memory so a
// captured graph can be replayed with different acceptance lengths (keep<=0 is a true no-op,
// including before the first k_ld_save_all has initialised s.bk).
__global__ void k_ld_restore_all_keepd(const LdSaveLay* sl, const int* keepd) {
    int l = blockIdx.y, bx = blockIdx.x, tid = threadIdx.x;
    const LdSaveLay& s = sl[l];
    if (s.kind != 0) return;
    int keep = *keepd;
    if (keep <= 0) return;
    int d = bx * blockDim.x + tid;
    if (d >= HID) return;
    float hist[6];
    #pragma unroll
    for (int k = 0; k < 6; k++) hist[k] = b2f(s.bk[d * 6 + k]);
    for (int t = 0; t < keep; t++) {
        #pragma unroll
        for (int k = 0; k < 5; k++) hist[k] = hist[k + 1];
        hist[5] = b2f(s.gflog[(size_t)t * HID + d]);
    }
    #pragma unroll
    for (int k = 0; k < 6; k++) s.state[d * 6 + k] = f2b(hist[k]);
}

// [smalls] batched multi-slot encode for serve path (all slots quant, VT rows each)
struct SnEncPtrs { int* a; bf16* feat; bf16* ctx; bf16* kr; bf16* vr; };
__global__ void k_ld_taps_norm_multi(const SnEncPtrs* __restrict__ ep, int VT, bf16* __restrict__ xout) {
    int t = blockIdx.x, slot = blockIdx.y, k = blockIdx.z;
    if (t >= VT) return;
    int pos0 = *ep[slot].a;
    const bf16* feat = ep[slot].feat;
    int row = slot * VT + t;
    __shared__ float ws[8];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int pos = feat_pos(pos0 + t);
    if (d_feat_q8) {
        const uint8_t* qrow = reinterpret_cast<const uint8_t*>(feat) + ((size_t)pos * 3 + k) * FEAT_Q8_ROW;
        ld_taps_row_q8(qrow, xout + (size_t)row * LD_I + k * LD_D, tid, ws);
        return;
    }
    const bf16* fp = feat + ((size_t)pos * 3 + k) * LD_D;
    float s = 0.f;
    for (int i = tid; i < LD_D; i += 256) { float v = b2f(fp[i]); s += v * v; }
    s = warp_sum(s);
    if (lane == 0) ws[warp] = s;
    __syncthreads();
    float tot = 0.f; for (int q = 0; q < 8; q++) tot += ws[q];
    float r = rsqrtf(tot / (float)LD_D + 1e-6f);
    for (int i = tid; i < LD_D; i += 256) xout[(size_t)row * LD_I + k * LD_D + i] = f2b(b2f(fp[i]) * r);
}
__global__ void k_ld_ctx_norm_multi(const float* __restrict__ fc_all, const bf16* __restrict__ w,
                                    const SnEncPtrs* __restrict__ ep, int VT, bf16* __restrict__ xrows_all) {
    int t = blockIdx.x, slot = blockIdx.y;
    if (t >= VT) return;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int row = slot * VT + t;
    int from = *ep[slot].a;
    __shared__ float ws[8];
    bf16* xr = xrows_all + (size_t)row * LD_D;
    const float* fp = fc_all + (size_t)row * LD_D;
    float s = 0.f; for (int i = tid; i < LD_D; i += 256) { float v = fp[i]; s += v * v; }
    s = warp_sum(s); if (lane == 0) ws[warp] = s; __syncthreads();
    float tot = 0.f; for (int q = 0; q < 8; q++) tot += ws[q];
    float r = rsqrtf(tot / (float)LD_D + 1e-5f);
    bf16* dst = ep[slot].ctx + (size_t)((from + t) & (LD_WIN - 1)) * LD_D;
    for (int i = tid; i < LD_D; i += 256) { float v = fp[i] * r * b2f(w[i]); xr[i] = f2b(v); dst[i] = f2b(v); }
}
__global__ void k_ld_kvprep3_multi(const float* __restrict__ fkv_all, const bf16* __restrict__ kn0,
                                   const bf16* __restrict__ kn1, const bf16* __restrict__ kn2,
                                   const float* __restrict__ invf, const SnEncPtrs* __restrict__ ep, int VT) {
    int hh = blockIdx.x, t = blockIdx.y, z = blockIdx.z;
    int l = z % 3, slot = z / 3;
    if (t >= VT) return;
    int pos = *ep[slot].a + t;
    __shared__ float ws[4];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* kp = fkv_all + (size_t)(slot * VT + t) * 3072 + l * 512 + hh * 128;
    const bf16* kn = (l == 0) ? kn0 : ((l == 1) ? kn1 : kn2);
    bf16* kring_l = ep[slot].kr + (size_t)l * LD_WIN * 512;
    bf16* vring_l = ep[slot].vr + (size_t)l * LD_WIN * 512;
    float s = kp[tid] * kp[tid]; s = warp_sum(s);
    if (lane == 0) ws[warp] = s; __syncthreads();
    float r = rsqrtf((ws[0] + ws[1] + ws[2] + ws[3]) / (float)128.f + 1e-5f);
    int slotr = pos & (LD_WIN - 1);
    if (tid < 64) {
        float a0 = kp[tid] * r * b2f(kn[tid]);
        float a1 = kp[tid + 64] * r * b2f(kn[tid + 64]);
        float ang = (float)pos * invf[tid];
        float c = __cosf(ang), sn = __sinf(ang);
        kring_l[(size_t)slotr * 512 + hh * 128 + tid] = f2b(a0 * c - a1 * sn);
        kring_l[(size_t)slotr * 512 + hh * 128 + tid + 64] = f2b(a1 * c + a0 * sn);
    }
    const float* vp = fkv_all + (size_t)(slot * VT + t) * 3072 + 1536 + l * 512 + hh * 128;
    vring_l[(size_t)slotr * 512 + hh * 128 + tid] = f2b(vp[tid]);
}
static void hf_gemm_y(const W4& w, int N, int K, const bf16* x, float* y, int ldy, int T, cudaStream_t st);
static void ld_encode_batch(const SnEncPtrs* ep, int nact, int VT, LdCtx& W,
                            bf16* b_x_all, float* f_fc_all, bf16* b_x2_all, float* f_kv3_all, cudaStream_t st) {
    int M = nact * VT;
    static int enct = -1;
    if (enct < 0) enct = getenv("LDSN_ENCT") ? 1 : 0;
    static cudaEvent_t et[6];
    static bool ecreated = false;
    if (enct && !ecreated) { for (int i = 0; i < 6; i++) cudaEventCreate(&et[i]); ecreated = true; }
    auto ET = [&](int i) { if (enct) cudaEventRecord(et[i], st); };
    ET(0);
    k_ld_taps_norm_multi<<<dim3(VT, nact, 3), 256, 0, st>>>(ep, VT, b_x_all);
    ET(1);
    if (g_d8_quant && getenv("LDSN_NOFCD8") == nullptr && getenv("LDSN_FCNW4") == nullptr) {
        // [headfuse] W4A8 fc4 on cs (lib gemm_d8_quant + our exact d8 kernel), no default-stream crossing
        hf_gemm_y(W.fc4, LD_D, LD_I, b_x_all, f_fc_all, LD_D, M, st);
    } else if (g_gemm_d8 && M >= 17 && M <= 48 && getenv("LDSN_NOFCD8") == nullptr && getenv("LDSN_FCNW4") == nullptr) {
        // schedk cap 48 rows (M=49..64 uses deterministic MCH=8 gemv); graphs stream-explicit d8.
        gemm_d8_stream(W.fc4, b_x_all, f_fc_all, LD_D, LD_I, M, st);
    } else if (getenv("LDSN_FCNW4") != nullptr) {
        if (M <= 48)
            k_ld_gemv4_batch<4, 12, 1, 6><<<LD_D / 16, 128, 0, st>>>((const uint4*)W.fc4.dq, (const bf16*)W.fc4.ds,
                b_x_all, LD_I, f_fc_all, LD_D, M);
        else
            k_ld_gemv4_batch<4, 12, 1, 8><<<LD_D / 16, 128, 0, st>>>((const uint4*)W.fc4.dq, (const bf16*)W.fc4.ds,
                b_x_all, LD_I, f_fc_all, LD_D, M);
    } else {
        if (M <= 48)
            k_ld_gemv4_batch<8, 6, 1, 6><<<LD_D / 16, 256, 0, st>>>((const uint4*)W.fc4.dq, (const bf16*)W.fc4.ds,
                b_x_all, LD_I, f_fc_all, LD_D, M);
        else
            k_ld_gemv4_batch<8, 6, 1, 8><<<LD_D / 16, 256, 0, st>>>((const uint4*)W.fc4.dq, (const bf16*)W.fc4.ds,
                b_x_all, LD_I, f_fc_all, LD_D, M);
    }
    ET(2);
    k_ld_ctx_norm_multi<<<dim3(VT, nact), 256, 0, st>>>(f_fc_all, W.hnorm, ep, VT, b_x2_all);
    ET(3);
    if (g_d8_quant && getenv("LDSN_NOKV3D8") == nullptr) {
        // [headfuse] W4A8 kv3 GEMM on cs (N=3072, K=2048) instead of the bf16 row-batched GEMV
        hf_gemm_y(W.kv3_4, 3072, LD_D, b_x2_all, f_kv3_all, 3072, M, st);
    } else if (M <= 48)
        k_ld_gemv4_batch<4, 4, 1, 6><<<3072 / 16, 128, 0, st>>>((const uint4*)W.kv3_4.dq, (const bf16*)W.kv3_4.ds,
            b_x2_all, LD_D, f_kv3_all, 3072, M);
    else
        k_ld_gemv4_batch<4, 4, 1, 8><<<3072 / 16, 128, 0, st>>>((const uint4*)W.kv3_4.dq, (const bf16*)W.kv3_4.ds,
            b_x2_all, LD_D, f_kv3_all, 3072, M);
    ET(4);
    k_ld_kvprep3_multi<<<dim3(4, VT, 3 * nact), 128, 0, st>>>(f_kv3_all, W.L[0].knorm, W.L[1].knorm,
        W.L[2].knorm, g_ld_invf, ep, VT);
    if (enct) {
        ET(5);
        CK(cudaEventSynchronize(et[5]));
        float t[5];
        for (int i = 0; i < 5; i++) cudaEventElapsedTime(&t[i], et[i], et[i + 1]);
        printf("ENCT us taps=%.1f fc4=%.1f ctx=%.1f kv3=%.1f kvprep=%.1f total=%.1f M=%d\n",
               t[0] * 1e3, t[1] * 1e3, t[2] * 1e3, t[3] * 1e3, t[4] * 1e3,
               (t[0] + t[1] + t[2] + t[3] + t[4]) * 1e3, M);
        fflush(stdout);
    }
}
// ---------------- [headfuse] fused verify head + argmax ----------------
// Fork of libqengine gemm_d8_kernel (W4A8 decode GEMM, 17..64 rows) specialized for the
// lm_head (N=VOCAB, K=HID, MT=1, no GLU): same per-chunk integer mma sums and the same
// float accumulation order / stream-K split as the lib kernel (identical grid and unit
// assignment -> bitwise identical logits), but the owner block reduces its 256 output
// rows per token to a (max value, lowest index) pair instead of materialising the
// T x VOCAB float logits, so k_argmax_rows is not needed. Tie rule matches
// k_argmax_rows: highest value, lowest vocabulary index on exact ties.
#define HF_D8_ROWS 256
#define HF_D8_MAXT 64
#define HF_ARG_STRIDE 96
__device__ __forceinline__ void hf_cp16(unsigned smem, const void* gmem, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem), "l"(gmem), "r"(bytes));
}
__device__ __forceinline__ void hf_commit() { asm volatile("cp.async.commit_group;"); }
template <int N> __device__ __forceinline__ void hf_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }
__device__ __forceinline__ uint32_t hf_lo(uint32_t q) { return ((q & 0x0F0F0F0Fu) << 4) ^ 0x80808080u; }
__device__ __forceinline__ uint32_t hf_hi(uint32_t q) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0x6A;" : "=r"(r) : "r"(q), "n"(0xF0F0F0F0u), "n"(0x80808080u));
    return r;
}
__device__ __forceinline__ void hf_mma_init(uint32_t c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0x4B400000u));
}
__device__ __forceinline__ void hf_mma(uint32_t c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                       uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __noinline__ void hf_wait_flag(int* f) {
    unsigned v = 0;
    const long long t0 = clock64();
    do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(f) : "memory");
        if (!v && clock64() - t0 > (1ll << 34)) __trap();
    } while (v == 0);
}
template <int NT> struct HfSmem {
    static constexpr int W = HF_D8_ROWS * 64;
    static constexpr int X = NT * 8 * 128;
    static constexpr int S = NT * 8 * 16;
    static constexpr int STAGE = W + X + S;
};
template <int NT> constexpr int hf_nst() { return 4 * HfSmem<NT>::STAGE + 4096 <= 101376 ? 4 : 3; }
template <int NT, int NST, bool FUSE>
__global__ void __launch_bounds__(512, 1)
hf_d8_kernel(const uint4* __restrict__ wq, const bf16* __restrict__ ws, int N, int K,
             const int8_t* __restrict__ xq, const float* __restrict__ xs, int xstride, int T,
             float* __restrict__ y, int ldy,
             float* __restrict__ aval, int* __restrict__ aidx,
             float4* __restrict__ part, int* __restrict__ flags) {
    using S = HfSmem<NT>;
    constexpr int TH = 512;
    extern __shared__ __align__(128) unsigned char hf_smem[];
    __shared__ float shv[16][8];
    __shared__ int shi[16][8];
    const unsigned sm0 = __cvta_generic_to_shared(hf_smem);
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int C = K >> 6, P = C >> 1;
    const int G = gridDim.x, b = blockIdx.x;
    const int total = (N / HF_D8_ROWS) * P;
    auto bstart = [&](int bb) { return (int)((long long)total * bb / G); };
    const int start = bstart(b), end = bstart(b + 1);
    const int n_u = end - start;
    int lrb = start / P, lp = start % P, li = 0;
    constexpr int XP = NT * 64;
    const bool sld = tid < NT * 8;
    const int sch = tid / (NT * 4), st0 = (tid % (NT * 4)) * 2, snb = min(16, max(0, (T - st0) * 8));
    const float* ssrc = xs + ((size_t)sch * xstride + (snb ? st0 : 0)) * 2;
    auto load = [&](int s) {
        const unsigned base = sm0 + s * S::STAGE;
        if (li < n_u) {
            const int tl = w;
            const uint4* wsrc = wq + ((size_t)(lrb * 16 + tl) * C + 2 * lp) * 32 + lane;
            hf_cp16(base + tl * 512 + lane * 16, wsrc, 16);
            hf_cp16(base + (16 + tl) * 512 + lane * 16, wsrc + 32, 16);
#pragma unroll
            for (int j = 0; j < (XP + TH - 1) / TH; j++) {
                const int idx = tid + j * TH;
                if (idx < XP) {
                    const int xtok = idx >> 3, xpt = idx & 7;
                    const bool ok = xtok < T;
                    hf_cp16(base + S::W + xtok * 128 + ((xpt * 16) ^ ((xtok & 1) * 64)),
                            xq + (size_t)(ok ? xtok : 0) * K + lp * 128 + xpt * 16, ok ? 16 : 0);
                }
            }
            if (sld) hf_cp16(base + S::W + S::X + tid * 16, ssrc + (size_t)(2 * lp) * xstride * 2, snb);
            li++;
            if (++lp == P) { lp = 0; lrb++; }
        }
        hf_commit();
    };
#pragma unroll
    for (int s = 0; s < NST - 1; s++) load(s);
    float f[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; nt++) f[nt][0] = f[nt][1] = f[nt][2] = f[nt][3] = 0.f;
    int rb = start / P, p = start % P;
    bool owner = p == 0;
    int slot = 0;
    for (int i = 0; i < n_u; i++) {
        const bf16* wsp = ws + ((size_t)(rb * 16 + w) * P + p) * 16 + g;
        const float swr0 = __bfloat162float(wsp[0]), swr1 = __bfloat162float(wsp[8]);
        hf_wait<NST - 2>();
        __syncthreads();
        load(slot == 0 ? NST - 1 : slot - 1);
        const unsigned char* sb = hf_smem + slot * S::STAGE;
        uint32_t a[2][8];
#pragma unroll
        for (int ch = 0; ch < 2; ch++) {
            const uint4 q = *reinterpret_cast<const uint4*>(sb + (ch * 16 + w) * 512 + lane * 16);
            a[ch][0] = hf_lo(q.x); a[ch][1] = hf_hi(q.x); a[ch][2] = hf_lo(q.y); a[ch][3] = hf_hi(q.y);
            a[ch][4] = hf_lo(q.z); a[ch][5] = hf_hi(q.z); a[ch][6] = hf_lo(q.w); a[ch][7] = hf_hi(q.w);
        }
        const float sw0 = swr0 * 0.0625f, sw1 = swr1 * 0.0625f;
        const float* ss = reinterpret_cast<const float*>(sb + S::W + S::X);
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            const unsigned char* xr = sb + S::W + (nt * 8 + g) * 128 + t * 16;
            const int sx = (g & 1) * 64;
            const uint4 x0 = *reinterpret_cast<const uint4*>(xr + sx);
            const uint4 x1 = *reinterpret_cast<const uint4*>(xr + (64 ^ sx));
            const float4 s0 = *reinterpret_cast<const float4*>(ss + (nt * 8 + 2 * t) * 2);
            const float4 s1 = *reinterpret_cast<const float4*>(ss + NT * 16 + (nt * 8 + 2 * t) * 2);
            uint32_t c0[4], c1[4];
            hf_mma_init(c0, a[0][0], a[0][1], a[0][2], a[0][3], x0.x, x0.y);
            hf_mma(c0, a[0][4], a[0][5], a[0][6], a[0][7], x0.z, x0.w);
            hf_mma_init(c1, a[1][0], a[1][1], a[1][2], a[1][3], x1.x, x1.y);
            hf_mma(c1, a[1][4], a[1][5], a[1][6], a[1][7], x1.z, x1.w);
            f[nt][0] = fmaf(fmaf(__uint_as_float(c0[0]), s0.x, s0.y) + fmaf(__uint_as_float(c1[0]), s1.x, s1.y), sw0, f[nt][0]);
            f[nt][1] = fmaf(fmaf(__uint_as_float(c0[1]), s0.z, s0.w) + fmaf(__uint_as_float(c1[1]), s1.z, s1.w), sw0, f[nt][1]);
            f[nt][2] = fmaf(fmaf(__uint_as_float(c0[2]), s0.x, s0.y) + fmaf(__uint_as_float(c1[2]), s1.x, s1.y), sw1, f[nt][2]);
            f[nt][3] = fmaf(fmaf(__uint_as_float(c0[3]), s0.z, s0.w) + fmaf(__uint_as_float(c1[3]), s1.z, s1.w), sw1, f[nt][3]);
        }
        slot = slot + 1 == NST ? 0 : slot + 1;
        const bool last = p == P - 1 || i + 1 == n_u;
        if (!last) { p++; continue; }
        if (!owner) {
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
                part[((size_t)b * NT + nt) * TH + tid] = make_float4(f[nt][0], f[nt][1], f[nt][2], f[nt][3]);
            __threadfence();
            __syncthreads();
            if (tid == 0) asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(flags + b), "r"(1) : "memory");
        } else {
            const int rend = (rb + 1) * P;
            for (int bb = b + 1; bb < G && bstart(bb) < rend; bb++) {
                if (tid == 0) hf_wait_flag(flags + bb);
                __syncthreads();
#pragma unroll
                for (int nt = 0; nt < NT; nt++) {
                    const float4 pp = __ldcg(part + ((size_t)bb * NT + nt) * TH + tid);
                    f[nt][0] += pp.x; f[nt][1] += pp.y; f[nt][2] += pp.z; f[nt][3] += pp.w;
                }
                __syncthreads();
                if (tid == 0) flags[bb] = 0;
            }
            const int row0 = (rb * 16 + w) * 16;
            if constexpr (FUSE) {
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                float v0 = f[nt][0]; int i0 = row0 + g;
                if (f[nt][2] > v0) { v0 = f[nt][2]; i0 = row0 + g + 8; }
                float v1 = f[nt][1]; int i1 = row0 + g;
                if (f[nt][3] > v1) { v1 = f[nt][3]; i1 = row0 + g + 8; }
#pragma unroll
                for (int o = 4; o < 32; o <<= 1) {
                    const float ov0 = __shfl_xor_sync(0xffffffffu, v0, o);
                    const int oi0 = __shfl_xor_sync(0xffffffffu, i0, o);
                    if (ov0 > v0 || (ov0 == v0 && oi0 < i0)) { v0 = ov0; i0 = oi0; }
                    const float ov1 = __shfl_xor_sync(0xffffffffu, v1, o);
                    const int oi1 = __shfl_xor_sync(0xffffffffu, i1, o);
                    if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) { v1 = ov1; i1 = oi1; }
                }
                if (g == 0) {
                    shv[w][2 * t] = v0; shi[w][2 * t] = i0;
                    shv[w][2 * t + 1] = v1; shi[w][2 * t + 1] = i1;
                }
                __syncthreads();
                if (tid < 8) {
                    const int tok = nt * 8 + tid;
                    if (tok < T) {
                        float bv = shv[0][tid]; int bi = shi[0][tid];
#pragma unroll
                        for (int ww = 1; ww < 16; ww++) {
                            const float v = shv[ww][tid]; const int ix = shi[ww][tid];
                            if (v > bv || (v == bv && ix < bi)) { bv = v; bi = ix; }
                        }
                        aval[(size_t)rb * HF_ARG_STRIDE + tok] = bv;
                        aidx[(size_t)rb * HF_ARG_STRIDE + tok] = bi;
                    }
                }
                __syncthreads();
            }
            } else {
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                const int t0 = nt * 8 + 2 * t, t1 = t0 + 1;
                if (t0 < T) { y[(size_t)t0 * ldy + row0 + g] = f[nt][0]; y[(size_t)t0 * ldy + row0 + g + 8] = f[nt][2]; }
                if (t1 < T) { y[(size_t)t1 * ldy + row0 + g] = f[nt][1]; y[(size_t)t1 * ldy + row0 + g + 8] = f[nt][3]; }
            }
            }
        }
#pragma unroll
        for (int nt = 0; nt < NT; nt++) f[nt][0] = f[nt][1] = f[nt][2] = f[nt][3] = 0.f;
        rb++; p = 0; owner = true;
    }
    hf_wait<0>();
}
__global__ void hf_argmax_final(const float* __restrict__ aval, const int* __restrict__ aidx,
                                int nrb, int stride, int T, int* __restrict__ out) {
    const int tok = blockIdx.x;
    if (tok >= T) return;
    const int tid = threadIdx.x;
    float bv = -1e30f; int bi = 0;
    for (int rb = tid; rb < nrb; rb += blockDim.x) {
        const float v = aval[(size_t)rb * stride + tok];
        const int ix = aidx[(size_t)rb * stride + tok];
        if (v > bv || (v == bv && ix < bi)) { bv = v; bi = ix; }
    }
    __shared__ float sv[256]; __shared__ int si[256];
    sv[tid] = bv; si[tid] = bi; __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (tid < o) {
            const float v = sv[tid + o]; const int ix = si[tid + o];
            if (v > sv[tid] || (v == sv[tid] && ix < si[tid])) { sv[tid] = v; si[tid] = ix; }
        }
        __syncthreads();
    }
    if (tid == 0) out[tok] = si[0];
}
struct HfWs {
    bool ready = false;
    int sms = 0, grid_h[13] = {0}, cap = 0;
    int8_t* xq = nullptr; float* xs = nullptr; float* xs2 = nullptr; float* xs96 = nullptr;
    float4* part = nullptr; int* flags = nullptr;
    float* aval = nullptr; int* aidx = nullptr;
};
static HfWs g_hf;
#define HF_SC_TMAX 96
template <int NT, bool FUSE> static void hf_prep_inst(int sms, int* grids) {
    constexpr int NST = hf_nst<NT>();
    const size_t smem = (size_t)NST * HfSmem<NT>::STAGE;
    CK(cudaFuncSetAttribute(hf_d8_kernel<NT, NST, FUSE>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    int nb = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, hf_d8_kernel<NT, NST, FUSE>, 512, smem));
    if (nb < 1) nb = 1;
    const int total = (VOCAB / HF_D8_ROWS) * (HID / 128);
    grids[NT] = nb * sms < total ? nb * sms : total;
}
static void hf_prepare() {
    if (g_hf.ready) return;
    int dev = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&g_hf.sms, cudaDevAttrMultiProcessorCount, dev));
    for (int nt = 1; nt <= 12; nt++) {
        // dispatch explicitly (template NT is a compile-time constant)
        switch (nt) {
            case 1: hf_prep_inst<1, true>(g_hf.sms, g_hf.grid_h); break;
            case 2: hf_prep_inst<2, true>(g_hf.sms, g_hf.grid_h); break;
            case 3: hf_prep_inst<3, true>(g_hf.sms, g_hf.grid_h); break;
            case 4: hf_prep_inst<4, true>(g_hf.sms, g_hf.grid_h); break;
            case 5: hf_prep_inst<5, true>(g_hf.sms, g_hf.grid_h); break;
            case 6: hf_prep_inst<6, true>(g_hf.sms, g_hf.grid_h); break;
            case 7: hf_prep_inst<7, true>(g_hf.sms, g_hf.grid_h); break;
            case 8: hf_prep_inst<8, true>(g_hf.sms, g_hf.grid_h); break;
            case 9: hf_prep_inst<9, true>(g_hf.sms, g_hf.grid_h); break;
            case 10: hf_prep_inst<10, true>(g_hf.sms, g_hf.grid_h); break;
            case 11: hf_prep_inst<11, true>(g_hf.sms, g_hf.grid_h); break;
            default: hf_prep_inst<12, true>(g_hf.sms, g_hf.grid_h); break;
        }
    }
    int gmax = 0;
    for (int nt = 1; nt <= 12; nt++) {
        if (g_hf.grid_h[nt] > gmax) gmax = g_hf.grid_h[nt];
    }
    g_hf.cap = gmax;
    CK(cudaMalloc(&g_hf.xq, (size_t)HF_D8_MAXT * LD_I + 256));
    CK(cudaMalloc(&g_hf.xs, (size_t)(LD_I / 64) * HF_D8_MAXT * 2 * sizeof(float) + 256));
    CK(cudaMalloc(&g_hf.part, (size_t)gmax * 16 * 512 * sizeof(float4)));
    CK(cudaMalloc(&g_hf.flags, (size_t)gmax * sizeof(int)));
    CK(cudaMemset(g_hf.flags, 0, (size_t)gmax * sizeof(int)));
    CK(cudaMalloc(&g_hf.aval, (size_t)(VOCAB / HF_D8_ROWS) * HF_ARG_STRIDE * sizeof(float)));
    CK(cudaMalloc(&g_hf.aidx, (size_t)(VOCAB / HF_D8_ROWS) * HF_ARG_STRIDE * sizeof(int)));
    CK(cudaMalloc(&g_hf.xs2, (size_t)(LD_I / 64) * HF_D8_MAXT * 2 * sizeof(float) + 256));
    CK(cudaMalloc(&g_hf.xs96, (size_t)(HID / 64) * HF_SC_TMAX * 2 * sizeof(float) + 256));
    g_hf.ready = true;
    if (getenv("LDSN_HFLOG"))
        fprintf(stderr, "[headfuse] sms=%d grid=%d cap=%d\n", g_hf.sms, g_hf.grid_h[6], gmax);
}
template <int NT> static void hf_launch(const W4& w, int T, int* out, const float* xsv, int xstride, cudaStream_t st) {
    constexpr int NST = hf_nst<NT>();
    const size_t smem = (size_t)NST * HfSmem<NT>::STAGE;
    const int total = (VOCAB / HF_D8_ROWS) * (HID / 128);
    int grid = g_hf.grid_h[NT] < total ? g_hf.grid_h[NT] : total;
    hf_d8_kernel<NT, NST, true><<<grid, 512, smem, st>>>(
        (const uint4*)w.dq, (const bf16*)w.ds, VOCAB, HID, g_hf.xq, xsv, xstride, T,
        nullptr, 0, g_hf.aval, g_hf.aidx, g_hf.part, g_hf.flags);
    hf_argmax_final<<<T, 256, 0, st>>>(g_hf.aval, g_hf.aidx, VOCAB / HF_D8_ROWS, HF_ARG_STRIDE, T, out);
}
// copy two lib-quant xs blocks (stride 64, tokens [0,split) and [split,T)) into a stride-96
// layout for the single-pass T>64 head kernel
__global__ void hf_xs_repack_kernel(const float* __restrict__ xsA, const float* __restrict__ xsB,
                                    float* __restrict__ xs96, int C, int split, int T) {
    const int n = C * T;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int c = i / T, tok = i - c * T;
        const float* src = (tok < split) ? (xsA + ((size_t)c * 64 + tok) * 2)
                                         : (xsB + ((size_t)c * 64 + (tok - split)) * 2);
        float* dst = xs96 + ((size_t)c * 96 + tok) * 2;
        dst[0] = src[0]; dst[1] = src[1];
    }
}
// split-K parallel-reduce variant of the exact W4A8 GEMM for the small encode matrices
// (fc4 N=2048/K=6144, kv3 N=3072/K=2048): every (rowblock, k-split) block computes its
// contiguous group range and writes a partial; a coalesced reduce sums the splits in k order
// and stores y. Avoids the stream-K owner wait serialisation on small N.
template <int NT, int NST>
__global__ void __launch_bounds__(512, 1)
hf_d8_sk_kernel(const uint4* __restrict__ wq, const bf16* __restrict__ ws, int N, int K,
                const int8_t* __restrict__ xq, const float* __restrict__ xs, int T, int splits,
                float4* __restrict__ part) {
    using S = HfSmem<NT>;
    constexpr int TH = 512;
    extern __shared__ __align__(128) unsigned char hf_smem[];
    const unsigned sm0 = __cvta_generic_to_shared(hf_smem);
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int C = K >> 6, P = C >> 1;
    const int rb = blockIdx.x / splits, sp = blockIdx.x % splits;
    const int gb = sp * P / splits, ge = (sp + 1) * P / splits;
    const int n_u = ge - gb;
    int lp = gb, li = 0;
    constexpr int XP = NT * 64;
    const bool sld = tid < NT * 8;
    const int sch = tid / (NT * 4), st0 = (tid % (NT * 4)) * 2, snb = min(16, max(0, (T - st0) * 8));
    const float* ssrc = xs + ((size_t)sch * 64 + (snb ? st0 : 0)) * 2;
    auto load = [&](int s) {
        const unsigned base = sm0 + s * S::STAGE;
        if (li < n_u) {
            const int tl = w;
            const uint4* wsrc = wq + ((size_t)(rb * 16 + tl) * C + 2 * lp) * 32 + lane;
            hf_cp16(base + tl * 512 + lane * 16, wsrc, 16);
            hf_cp16(base + (16 + tl) * 512 + lane * 16, wsrc + 32, 16);
#pragma unroll
            for (int j = 0; j < (XP + TH - 1) / TH; j++) {
                const int idx = tid + j * TH;
                if (idx < XP) {
                    const int xtok = idx >> 3, xpt = idx & 7;
                    const bool ok = xtok < T;
                    hf_cp16(base + S::W + xtok * 128 + ((xpt * 16) ^ ((xtok & 1) * 64)),
                            xq + (size_t)(ok ? xtok : 0) * K + lp * 128 + xpt * 16, ok ? 16 : 0);
                }
            }
            if (sld) hf_cp16(base + S::W + S::X + tid * 16, ssrc + (size_t)(2 * lp) * 64 * 2, snb);
            li++; lp++;
        }
        hf_commit();
    };
#pragma unroll
    for (int s = 0; s < NST - 1; s++) load(s);
    float f[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; nt++) f[nt][0] = f[nt][1] = f[nt][2] = f[nt][3] = 0.f;
    int slot = 0;
    for (int i = 0; i < n_u; i++) {
        const int p = gb + i;
        const bf16* wsp = ws + ((size_t)(rb * 16 + w) * P + p) * 16 + g;
        const float swr0 = __bfloat162float(wsp[0]), swr1 = __bfloat162float(wsp[8]);
        hf_wait<NST - 2>();
        __syncthreads();
        load(slot == 0 ? NST - 1 : slot - 1);
        const unsigned char* sb = hf_smem + slot * S::STAGE;
        uint32_t a[2][8];
#pragma unroll
        for (int ch = 0; ch < 2; ch++) {
            const uint4 q = *reinterpret_cast<const uint4*>(sb + (ch * 16 + w) * 512 + lane * 16);
            a[ch][0] = hf_lo(q.x); a[ch][1] = hf_hi(q.x); a[ch][2] = hf_lo(q.y); a[ch][3] = hf_hi(q.y);
            a[ch][4] = hf_lo(q.z); a[ch][5] = hf_hi(q.z); a[ch][6] = hf_lo(q.w); a[ch][7] = hf_hi(q.w);
        }
        const float sw0 = swr0 * 0.0625f, sw1 = swr1 * 0.0625f;
        const float* ss = reinterpret_cast<const float*>(sb + S::W + S::X);
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            const unsigned char* xr = sb + S::W + (nt * 8 + g) * 128 + t * 16;
            const int sx = (g & 1) * 64;
            const uint4 x0 = *reinterpret_cast<const uint4*>(xr + sx);
            const uint4 x1 = *reinterpret_cast<const uint4*>(xr + (64 ^ sx));
            const float4 s0 = *reinterpret_cast<const float4*>(ss + (nt * 8 + 2 * t) * 2);
            const float4 s1 = *reinterpret_cast<const float4*>(ss + NT * 16 + (nt * 8 + 2 * t) * 2);
            uint32_t c0[4], c1[4];
            hf_mma_init(c0, a[0][0], a[0][1], a[0][2], a[0][3], x0.x, x0.y);
            hf_mma(c0, a[0][4], a[0][5], a[0][6], a[0][7], x0.z, x0.w);
            hf_mma_init(c1, a[1][0], a[1][1], a[1][2], a[1][3], x1.x, x1.y);
            hf_mma(c1, a[1][4], a[1][5], a[1][6], a[1][7], x1.z, x1.w);
            f[nt][0] = fmaf(fmaf(__uint_as_float(c0[0]), s0.x, s0.y) + fmaf(__uint_as_float(c1[0]), s1.x, s1.y), sw0, f[nt][0]);
            f[nt][1] = fmaf(fmaf(__uint_as_float(c0[1]), s0.z, s0.w) + fmaf(__uint_as_float(c1[1]), s1.z, s1.w), sw0, f[nt][1]);
            f[nt][2] = fmaf(fmaf(__uint_as_float(c0[2]), s0.x, s0.y) + fmaf(__uint_as_float(c1[2]), s1.x, s1.y), sw1, f[nt][2]);
            f[nt][3] = fmaf(fmaf(__uint_as_float(c0[3]), s0.z, s0.w) + fmaf(__uint_as_float(c1[3]), s1.z, s1.w), sw1, f[nt][3]);
        }
        slot = slot + 1 == NST ? 0 : slot + 1;
    }
    hf_wait<0>();
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
        part[((size_t)blockIdx.x * NT + nt) * TH + tid] = make_float4(f[nt][0], f[nt][1], f[nt][2], f[nt][3]);
}
template <int NT>
__global__ void hf_d8_sk_red_kernel(const float4* __restrict__ part, int splits,
                                    float* __restrict__ y, int ldy, int T) {
    const int rb = blockIdx.x, tid = threadIdx.x;
    const int w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    float4 a[NT];
#pragma unroll
    for (int nt = 0; nt < NT; nt++) a[nt] = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int sp = 0; sp < splits; sp++) {
        const float4* base = part + ((size_t)(rb * splits + sp) * NT) * 512 + tid;
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            const float4 pp = __ldcg(base + nt * 512);
            a[nt].x += pp.x; a[nt].y += pp.y; a[nt].z += pp.z; a[nt].w += pp.w;
        }
    }
    const int row0 = (rb * 16 + w) * 16;
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
        const int t0 = nt * 8 + 2 * t, t1 = t0 + 1;
        if (t0 < T) { y[(size_t)t0 * ldy + row0 + g] = a[nt].x; y[(size_t)t0 * ldy + row0 + g + 8] = a[nt].z; }
        if (t1 < T) { y[(size_t)t1 * ldy + row0 + g] = a[nt].y; y[(size_t)t1 * ldy + row0 + g + 8] = a[nt].w; }
    }
}
template <int NT> static void hf_sk_prep() {
    constexpr int NST = hf_nst<NT>();
    const size_t smem = (size_t)NST * HfSmem<NT>::STAGE;
    CK(cudaFuncSetAttribute(hf_d8_sk_kernel<NT, NST>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
}
// Generic W4A8 GEMM y[T][ldy] = x[T][K] @ W[N][K]^T on stream st (T chunks <= 64 rows,
// lib gemm_d8_quant layout + split-K exact d8 arithmetic for small N).
static void hf_gemm_y(const W4& w, int N, int K, const bf16* x, float* y, int ldy, int T, cudaStream_t st) {
    hf_prepare();
    static bool skprep = false;
    if (!skprep) {
        hf_sk_prep<1>(); hf_sk_prep<2>(); hf_sk_prep<3>(); hf_sk_prep<4>();
        hf_sk_prep<5>(); hf_sk_prep<6>(); hf_sk_prep<7>(); hf_sk_prep<8>();
        skprep = true;
    }
    static int hfch = -1;
    if (hfch < 0) { const char* e = getenv("LDSN_HFCHUNK"); hfch = e ? atoi(e) : 64; if (hfch < 8 || hfch > 64) hfch = 64; }
    const int nrb = N / HF_D8_ROWS;
    const int P = K >> 7;
    int splits = 64 / nrb;
    if (splits < 1) splits = 1;
    if (splits > P) splits = P;
    if (nrb * splits > g_hf.cap) splits = g_hf.cap / nrb > 0 ? g_hf.cap / nrb : 1;
    if (const char* es = getenv("LDSN_YSPLIT")) { int v = atoi(es); if (v >= 1 && v <= P && nrb * v <= g_hf.cap) splits = v; }
    for (int off = 0; off < T; ) {
        int mc = T - off;
        if (mc > hfch) mc = hfch;
        g_d8_quant(x + (size_t)off * K, K, K, mc, g_hf.xq, g_hf.xs, (void*)st);
        const int nt = (mc + 7) / 8;
        auto launch = [&](auto nt_c) {
            constexpr int NT_ = decltype(nt_c)::value;
            constexpr int NST = hf_nst<NT_>();
            const size_t smem = (size_t)NST * HfSmem<NT_>::STAGE;
            hf_d8_sk_kernel<NT_, NST><<<nrb * splits, 512, smem, st>>>(
                (const uint4*)w.dq, (const bf16*)w.ds, N, K, g_hf.xq, g_hf.xs, mc, splits, g_hf.part);
            CK(cudaGetLastError());
            hf_d8_sk_red_kernel<NT_><<<nrb, 512, 0, st>>>(g_hf.part, splits, y + (size_t)off * ldy, ldy, mc);
        };
        switch (nt) {
            case 1: launch(std::integral_constant<int, 1>{}); break;
            case 2: launch(std::integral_constant<int, 2>{}); break;
            case 3: launch(std::integral_constant<int, 3>{}); break;
            case 4: launch(std::integral_constant<int, 4>{}); break;
            case 5: launch(std::integral_constant<int, 5>{}); break;
            case 6: launch(std::integral_constant<int, 6>{}); break;
            case 7: launch(std::integral_constant<int, 7>{}); break;
            default: launch(std::integral_constant<int, 8>{}); break;
        }
        off += mc;
    }
}
// Head+argmax for T rows: chunks <=64 rows (lib gemm_d8_quant layout), exact lib W4A8 math.
static void hf_head_argmax(const W4& w, const bf16* x, int T, int* out, cudaStream_t st) {
    hf_prepare();
    static int hfch = -1;
    if (hfch < 0) { const char* e = getenv("LDSN_HFCHUNK"); hfch = e ? atoi(e) : 96; if (hfch < 8 || hfch > 96) hfch = 96; }
    for (int off = 0; off < T; ) {
        int mc = T - off;
        if (mc > hfch) mc = hfch;
        const float* xsv = g_hf.xs;
        int xstride = 64;
        if (mc <= 64) {
            g_d8_quant(x + (size_t)off * HID, HID, HID, mc, g_hf.xq, g_hf.xs, (void*)st);
        } else {
            const int split = 48;
            g_d8_quant(x + (size_t)off * HID, HID, HID, split, g_hf.xq, g_hf.xs, (void*)st);
            g_d8_quant(x + (size_t)(off + split) * HID, HID, HID, mc - split,
                       g_hf.xq + (size_t)split * HID, g_hf.xs2, (void*)st);
            hf_xs_repack_kernel<<<32, 256, 0, st>>>(g_hf.xs, g_hf.xs2, g_hf.xs96, HID / 64, split, mc);
            xsv = g_hf.xs96;
            xstride = 96;
        }
        const int nt = (mc + 7) / 8;
        switch (nt) {
            case 1: hf_launch<1>(w, mc, out + off, xsv, xstride, st); break;
            case 2: hf_launch<2>(w, mc, out + off, xsv, xstride, st); break;
            case 3: hf_launch<3>(w, mc, out + off, xsv, xstride, st); break;
            case 4: hf_launch<4>(w, mc, out + off, xsv, xstride, st); break;
            case 5: hf_launch<5>(w, mc, out + off, xsv, xstride, st); break;
            case 6: hf_launch<6>(w, mc, out + off, xsv, xstride, st); break;
            case 7: hf_launch<7>(w, mc, out + off, xsv, xstride, st); break;
            case 8: hf_launch<8>(w, mc, out + off, xsv, xstride, st); break;
            case 9: hf_launch<9>(w, mc, out + off, xsv, xstride, st); break;
            case 10: hf_launch<10>(w, mc, out + off, xsv, xstride, st); break;
            case 11: hf_launch<11>(w, mc, out + off, xsv, xstride, st); break;
            default: hf_launch<12>(w, mc, out + off, xsv, xstride, st); break;
        }
        off += mc;
    }
}
// Slot-chunked wrapper: keeps each ld_encode_batch call at <= 64 rows (max MCH=8 / d8 limit).
static void ld_encode_batch_chunked(const SnEncPtrs* ep, int nact, int VT, LdCtx* CSact,
                                    bf16* b_x_all, float* f_fc_all, bf16* b_x2_all, float* f_kv3_all, cudaStream_t st) {
    int maxslots = 64 / VT; if (maxslots < 1) maxslots = 1;
    for (int off = 0; off < nact; off += maxslots) {
        int c = nact - off; if (c > maxslots) c = maxslots;
        ld_encode_batch(ep + off, c, VT, CSact[off], b_x_all, f_fc_all, b_x2_all, f_kv3_all, st);
    }
}
struct SnSlotPtrs { int* seqs; int* p0d; int* anc; int* dev_tok; LdSaveLay* slv; float* margin; };
__global__ void k_ld_set_anc_multi(const SnSlotPtrs* __restrict__ sp, const int* __restrict__ aa, int n) {
    int s = threadIdx.x;
    if (s >= n) return;
    sp[s].anc[0] = aa[2 * s];
    sp[s].anc[1] = aa[2 * s + 1];
}
__global__ void k_ld_fill_vt_multi(const SnSlotPtrs* __restrict__ sp, int n, int T) {
    int s = threadIdx.x;
    if (s >= n) return;
    int* seqs = sp[s].seqs;
    int* anc = sp[s].anc;
    int* dev_tok = sp[s].dev_tok;
    int a = anc[1];
    seqs[a] = anc[0];
    for (int i = 1; i < T; i++) seqs[a + i] = dev_tok[i];
    *sp[s].p0d = a;
}
__global__ void k_ld_save_all_multi(const SnSlotPtrs* __restrict__ sp, int n) {
    int l = blockIdx.y, bx = blockIdx.x, s = blockIdx.z, tid = threadIdx.x;
    const LdSaveLay& lay = sp[s].slv[l];
    if (lay.kind != 0) return;
    int idx = bx * blockDim.x + tid;
    if (idx < (HID * 6) / 8) ((uint4*)lay.bk)[idx] = ((const uint4*)lay.state)[idx];
}
// [w5/r2/graphs] multi-slot conv-state rollback with per-slot keep counts read from device memory
// (capturable in a batched round graph; keep<=0 is a no-op).
__global__ void k_ld_restore_all_multi_keepd(const SnSlotPtrs* __restrict__ sp, const int* __restrict__ keepd, int n) {
    int l = blockIdx.y, bx = blockIdx.x, s = blockIdx.z, tid = threadIdx.x;
    if (s >= n) return;
    int keep = keepd[s];
    if (keep <= 0) return;
    const LdSaveLay& lay = sp[s].slv[l];
    if (lay.kind != 0) return;
    int d = bx * blockDim.x + tid;
    if (d >= HID) return;
    float hist[6];
    #pragma unroll
    for (int k = 0; k < 6; k++) hist[k] = b2f(lay.bk[d * 6 + k]);
    for (int t = 0; t < keep; t++) {
        #pragma unroll
        for (int k = 0; k < 5; k++) hist[k] = hist[k + 1];
        hist[5] = b2f(lay.gflog[(size_t)t * HID + d]);
    }
    #pragma unroll
    for (int k = 0; k < 6; k++) lay.state[d * 6 + k] = f2b(hist[k]);
}
__global__ void k_gather_devtok_multi(int* __restrict__ out, const SnSlotPtrs* __restrict__ sp, int n) {
    int i = threadIdx.x;
    if (i >= n * 8) return;
    out[i] = sp[i >> 3].dev_tok[i & 7];
}
// pack the T argmax tokens and n*8 draft tokens into one device buffer so the serve round
// needs a single D2H copy (argmax at [0,T), draft tokens at [off, off+n*8))
__global__ void k_pack_av_dv_multi(int* __restrict__ out, const int* __restrict__ av, int T, int off,
                                   const SnSlotPtrs* __restrict__ sp, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T) out[i] = av[i];
    if (i < n * 8) out[off + i] = sp[i >> 3].dev_tok[i & 7];
}

// LDDPROF: env-gated stage profiler for ld_draft (cudaEvents on an ungraphed round; inert during graph capture)
static int g_ldprof = 0, g_ldpn = 0;
static cudaEvent_t g_ldpev[128];
static const char* g_ldplbl[128];
static inline void ldp_mark(const char* nm, cudaStream_t st) {
    if (g_ldprof) { g_ldplbl[g_ldpn] = nm; cudaEventRecord(g_ldpev[g_ldpn], st); g_ldpn++; }
}

static int g_pt_wo = 1, g_pt_wqkv = 1, g_pt_wqkv_mb = 8, g_pt_down = 1, g_pt_inter = 1, g_pt_head = 1, g_pt_head_mb = 1;
static int g_use_int = 1;
static int g_down_d = 0;
static int g_arpb = 4, g_anw = 8;
static int g_ldoldattn = -1;
static int g_head_lr = 0, g_ilr = 2, g_use_arg = 0;
static int g_ablate = 0;

static void ld_alloc(LdCtx& C, bool alloc_scratch = true) {
    CK(cudaMalloc(&C.ctxring, (size_t)LD_WIN * LD_D * 2));
    CK(cudaMalloc(&C.kring, (size_t)3 * LD_WIN * 512 * 2));
    CK(cudaMalloc(&C.vring, (size_t)3 * LD_WIN * 512 * 2));
    CK(cudaMalloc(&C.dev_tok, 32));
    CK(cudaMalloc(&C.dev_margin, 32));
    { int* ab = nullptr; CK(cudaMalloc(&ab, 8)); C.anc_dev = ab; C.a_dev = ab + 1; }
    if (alloc_scratch) {
        CK(cudaMalloc(&C.b_x, (size_t)16 * LD_I * 2));
        CK(cudaMalloc(&C.b_x2, (size_t)16 * LD_D * 2));
        CK(cudaMalloc(&C.b_act, (size_t)16 * LD_I * 2));
        CK(cudaMalloc(&C.qb, (size_t)16 * LD_D * 2));
        CK(cudaMalloc(&C.kb, (size_t)16 * 512 * 2));
        CK(cudaMalloc(&C.vb, (size_t)16 * 512 * 2));
        CK(cudaMalloc(&C.ob, (size_t)16 * LD_D * 2));
        CK(cudaMalloc(&C.hout, (size_t)16 * LD_D * 2));
        CK(cudaMalloc(&C.h, (size_t)16 * LD_D * 4));
        CK(cudaMalloc(&C.f_fc, (size_t)16 * LD_D * 4));
        CK(cudaMalloc(&C.f_q, (size_t)16 * LD_D * 4));
        CK(cudaMalloc(&C.f_k, (size_t)16 * 512 * 4));
        CK(cudaMalloc(&C.f_v, (size_t)16 * 512 * 4));
        CK(cudaMalloc(&C.f_o, (size_t)16 * LD_D * 4));
        CK(cudaMalloc(&C.f_g, (size_t)16 * LD_I * 4));
        CK(cudaMalloc(&C.f_u, (size_t)16 * LD_I * 4));
        CK(cudaMalloc(&C.f_logits, (size_t)(g_draft_share ? 8 : 16) * LD_VD * 4));
        CK(cudaMalloc(&C.f_qkv, (size_t)16 * 3072 * 4));
        CK(cudaMalloc(&C.f_gu, (size_t)16 * 2 * LD_I * 4));
        CK(cudaMalloc(&C.f_kv3, (size_t)16 * 3072 * 4));
        CK(cudaMalloc(&C.argpart, (size_t)(LD_VD / 16) * 8 * 2 * 4));
        CK(cudaMalloc(&C.argidx, (size_t)(LD_VD / 16) * 8 * 4));
    }
    float hinv[64];
    for (int j = 0; j < 64; j++) hinv[j] = (float)(1.0 / pow(10000.0, (2.0 * j) / 128.0));
    CK(cudaMalloc(&g_ld_invf, 64 * 4));
    CK(cudaMemcpy(g_ld_invf, hinv, 64 * 4, cudaMemcpyHostToDevice));
    const char* e;
    if ((e = getenv("LD_PT_WO"))) g_pt_wo = atoi(e);
    if ((e = getenv("LD_PT_WQKV"))) g_pt_wqkv = atoi(e);
    if ((e = getenv("LD_PT_WQKV_MB"))) g_pt_wqkv_mb = atoi(e);
    if ((e = getenv("LD_PT_DOWN"))) g_pt_down = atoi(e);
    if ((e = getenv("LD_PT_INTER"))) g_pt_inter = atoi(e);
    if ((e = getenv("LD_PT_HEAD"))) g_pt_head = atoi(e);
    if ((e = getenv("LD_PT_HEAD_MB"))) g_pt_head_mb = atoi(e);
    if (getenv("LD_NOINT")) g_use_int = 0;
    if (getenv("LD_USEINT")) g_use_int = 1;
    if ((e = getenv("LD_DOWN_D"))) g_down_d = atoi(e);
    if ((e = getenv("LD_ARPB"))) g_arpb = atoi(e);
    if ((e = getenv("LD_ANW"))) g_anw = atoi(e);
    if ((e = getenv("LD_HEAD_LR"))) g_head_lr = atoi(e);
    if (getenv("LD_NOARGFUSE")) g_use_arg = 0;
    if ((e = getenv("LD_ILR"))) g_ilr = atoi(e);
    if ((e = getenv("LD_ABLATE"))) g_ablate = atoi(e);
}

static inline void ldmm(LdCtx& C, const W4& w4, const bf16* wbf, const void* x, float* y, int n, int k, int m, cudaStream_t st) {
    if (C.quant) g_gemv_s(w4.dq, w4.ds, n, k, x, y, m, (void*)st);
    else g16((const bf16*)x, wbf, y, n, k, st);
}
static void ld_encode(LdCtx& C, int from, int n, cudaStream_t st) {
    for (int off = 0; off < n; off += 16) {
        int T = n - off; if (T > 16) T = 16;
        k_ld_taps_norm<<<T, 256, 0, st>>>(C.feat, from + off, T, C.b_x);
        if (C.quant) {
            if (T <= 8) {
                k_ld_gemv4<4, 12, 1><<<LD_D / 16, 128, 0, st>>>((const uint4*)C.fc4.dq, (const bf16*)C.fc4.ds, C.b_x, LD_I, C.f_fc, LD_D, T);
            } else {
                k_ld_gemv4<4, 12, 1><<<LD_D / 16, 128, 0, st>>>((const uint4*)C.fc4.dq, (const bf16*)C.fc4.ds, C.b_x, LD_I, C.f_fc, LD_D, 8);
                k_ld_gemv4<4, 12, 1><<<LD_D / 16, 128, 0, st>>>((const uint4*)C.fc4.dq, (const bf16*)C.fc4.ds, C.b_x + (size_t)8 * LD_I, LD_I, C.f_fc + (size_t)8 * LD_D, LD_D, T - 8);
            }
        } else {
            ldmm(C, C.fc4, C.fc, C.b_x, C.f_fc, LD_D, LD_I, 16, st);
        }
        k_ld_ctx_norm<<<T, 256, 0, st>>>(C.f_fc, C.hnorm, from + off, T, C.ctxring, C.b_x2);
        if (C.quant) {
            if (T <= 8) {
                k_ld_gemv4<4, 4, 1><<<3072 / 16, 128, 0, st>>>((const uint4*)C.kv3_4.dq, (const bf16*)C.kv3_4.ds, C.b_x2, LD_D, C.f_kv3, 3072, T);
            } else {
                k_ld_gemv4<4, 4, 1><<<3072 / 16, 128, 0, st>>>((const uint4*)C.kv3_4.dq, (const bf16*)C.kv3_4.ds, C.b_x2, LD_D, C.f_kv3, 3072, 8);
                k_ld_gemv4<4, 4, 1><<<3072 / 16, 128, 0, st>>>((const uint4*)C.kv3_4.dq, (const bf16*)C.kv3_4.ds, C.b_x2 + (size_t)8 * LD_D, LD_D, C.f_kv3 + (size_t)8 * 3072, 3072, T - 8);
            }
            k_ld_kvprep3<<<dim3(4, T, 3), 128, 0, st>>>(C.f_kv3, C.L[0].knorm, C.L[1].knorm, C.L[2].knorm, g_ld_invf,
                                                       from + off, T, C.kring, C.vring);
        } else {
            for (int l = 0; l < 3; l++) {
                ldmm(C, C.L[l].wk4, C.L[l].wk, C.b_x2, C.f_k, 512, LD_D, 16, st);
                ldmm(C, C.L[l].wv4, C.L[l].wv, C.b_x2, C.f_v, 512, LD_D, 16, st);
                k_ld_kvprep<<<dim3(4, 16), 128, 0, st>>>(C.f_k, C.f_v, C.L[l].knorm, g_ld_invf, from + off, T,
                                                        C.kring + (size_t)l * LD_WIN * 512, C.vring + (size_t)l * LD_WIN * 512);
            }
        }
    }
}

// graph-capturable encode for the T=VT verify rows at positions *C.a_dev (same math/order as ld_encode with T<=8)
static void ld_encode_dev(LdCtx& C, int T, cudaStream_t st) {
    k_ld_taps_norm_d<<<T, 256, 0, st>>>(C.feat, C.a_dev, T, C.b_x);
    if (C.quant) {
        k_ld_gemv4<4, 12, 1><<<LD_D / 16, 128, 0, st>>>((const uint4*)C.fc4.dq, (const bf16*)C.fc4.ds, C.b_x, LD_I, C.f_fc, LD_D, T);
    } else {
        ldmm(C, C.fc4, C.fc, C.b_x, C.f_fc, LD_D, LD_I, 16, st);
    }
    k_ld_ctx_norm_d<<<T, 256, 0, st>>>(C.f_fc, C.hnorm, C.a_dev, T, C.ctxring, C.b_x2);
    // int4 path only (non-quant keeps the post-accept ld_encode)
    k_ld_gemv4<4, 4, 1><<<3072 / 16, 128, 0, st>>>((const uint4*)C.kv3_4.dq, (const bf16*)C.kv3_4.ds, C.b_x2, LD_D, C.f_kv3, 3072, T);
    k_ld_kvprep3_d<<<dim3(4, T, 3), 128, 0, st>>>(C.f_kv3, C.L[0].knorm, C.L[1].knorm, C.L[2].knorm, g_ld_invf, C.a_dev, T, C.kring, C.vring);
}

static inline void ld_run_attn(LdCtx& C, LdLayer& L, int l, cudaStream_t st) {
    const bf16* kr = C.kring + (size_t)l * LD_WIN * 512;
    const bf16* vr = C.vring + (size_t)l * LD_WIN * 512;
    if (g_arpb == 8) k_ld_attn2s<8,8><<<16, 256, 0, st>>>(C.f_qkv, L.qnorm, L.knorm, g_ld_invf, C.a_dev, kr, vr, 8, C.ob);
    else if (g_arpb == 4) {
        if (g_anw == 4) k_ld_attn2s<4,4><<<32, 128, 0, st>>>(C.f_qkv, L.qnorm, L.knorm, g_ld_invf, C.a_dev, kr, vr, 8, C.ob);
        else if (g_anw == 16) k_ld_attn2s<4,16><<<32, 512, 0, st>>>(C.f_qkv, L.qnorm, L.knorm, g_ld_invf, C.a_dev, kr, vr, 8, C.ob);
        else {
            if (g_ldoldattn < 0) g_ldoldattn = getenv("LDOLDATTN") ? 1 : 0;
            if (g_ldoldattn) k_ld_attn2s<4,8><<<32, 256, 0, st>>>(C.f_qkv, L.qnorm, L.knorm, g_ld_invf, C.a_dev, kr, vr, 8, C.ob);
            else k_ld_attn2sb<4,8><<<32, 256, 0, st>>>(C.f_qkv, L.qnorm, L.knorm, g_ld_invf, C.a_dev, kr, vr, 8, C.ob);
        }
    } else k_ld_attn2s<2,2><<<64, 64, 0, st>>>(C.f_qkv, L.qnorm, L.knorm, g_ld_invf, C.a_dev, kr, vr, 8, C.ob);
}

#define LD_GEMM_ARGS(w, x, ldx, y, ldy) (const uint4*)(w).dq, (const bf16*)(w).ds, (const bf16*)(x), ldx, y, ldy, 8

static inline void ld_run_wqkv(LdCtx& C, LdLayer& L, cudaStream_t st) {
    const W4& w = L.wqkv4; const int tiles = 3072 / 16;
    const uint4* q = (const uint4*)w.dq; const bf16* s = (const bf16*)w.ds;
    if (g_pt_wqkv_mb == 8) {
        switch (g_pt_wqkv) {
            case 1: k_ld_gemv4<4,4,8,0,1><<<tiles,128,0,st>>>(q,s,C.b_x2,LD_D,C.f_qkv,3072,8); break;
            case 2: k_ld_gemv4<4,4,4,0,2><<<tiles/2,256,0,st>>>(q,s,C.b_x2,LD_D,C.f_qkv,3072,8); break;
            default: k_ld_gemv4<4,4,2,0,4><<<tiles/4,512,0,st>>>(q,s,C.b_x2,LD_D,C.f_qkv,3072,8); break;
        }
    } else {
        switch (g_pt_wqkv) {
            case 1: k_ld_gemv4<4,4,1,0,1><<<tiles,128,0,st>>>(q,s,C.b_x2,LD_D,C.f_qkv,3072,8); break;
            case 2: k_ld_gemv4<4,4,1,0,2><<<tiles/2,256,0,st>>>(q,s,C.b_x2,LD_D,C.f_qkv,3072,8); break;
            default: k_ld_gemv4<4,4,1,0,4><<<tiles/4,512,0,st>>>(q,s,C.b_x2,LD_D,C.f_qkv,3072,8); break;
        }
    }
}
static inline void ld_run_wo(LdCtx& C, LdLayer& L, cudaStream_t st) {
    const W4& w = L.wo4; const int tiles = LD_D / 16;
    const uint4* q = (const uint4*)w.dq; const bf16* s = (const bf16*)w.ds;
    switch (g_pt_wo) {
        case 1: k_ld_gemv4<4,4,8,0,1><<<tiles,128,0,st>>>(q,s,C.ob,LD_D,C.f_o,LD_D,8); break;
        case 2: k_ld_gemv4<4,4,4,0,2><<<tiles/2,256,0,st>>>(q,s,C.ob,LD_D,C.f_o,LD_D,8); break;
        case 4: k_ld_gemv4<4,4,2,0,4><<<tiles/4,512,0,st>>>(q,s,C.ob,LD_D,C.f_o,LD_D,8); break;
        default: k_ld_gemv4<4,4,1,0,8><<<tiles/8,1024,0,st>>>(q,s,C.ob,LD_D,C.f_o,LD_D,8); break;
    }
}
static inline void ld_run_down(LdCtx& C, LdLayer& L, cudaStream_t st) {
    const W4& w = L.wdown4; const int tiles = LD_D / 16;
    const uint4* q = (const uint4*)w.dq; const bf16* s = (const bf16*)w.ds;
    if (g_down_d == 2) { k_ld_gemv4<4,12,1,0,1,2><<<tiles,128,0,st>>>(q,s,C.b_act,LD_I,C.f_o,LD_D,8); return; }
    if (g_down_d == 6) { k_ld_gemv4<4,12,1,0,1,6><<<tiles,128,0,st>>>(q,s,C.b_act,LD_I,C.f_o,LD_D,8); return; }
    if (g_down_d == 3) { k_ld_gemv4<4,12,1,0,1,3><<<tiles,128,0,st>>>(q,s,C.b_act,LD_I,C.f_o,LD_D,8); return; }
    switch (g_pt_down) {
        case 1: k_ld_gemv4<4,12,1,0,1><<<tiles,128,0,st>>>(q,s,C.b_act,LD_I,C.f_o,LD_D,8); break;
        case 2: k_ld_gemv4<4,12,2,0,2><<<tiles/2,256,0,st>>>(q,s,C.b_act,LD_I,C.f_o,LD_D,8); break;
        default: k_ld_gemv4<4,12,1,0,4><<<tiles/4,512,0,st>>>(q,s,C.b_act,LD_I,C.f_o,LD_D,8); break;
    }
}
static inline void ld_run_inter(LdCtx& C, LdLayer& L, cudaStream_t st) {
    const W4& w = L.w13gu4; const int tiles = LD_I / 8;   // 2*LD_I rows / 16 = LD_I/8 tiles
    const uint4* q = (const uint4*)w.dq; const bf16* s = (const bf16*)w.ds;
    if (g_ilr == 1) { k_ld_gemv4i<4,4,10,1,2><<<tiles,128,0,st>>>(q,s,C.b_x2,LD_D,C.b_act,LD_I,8); return; }
    if (g_ilr == 2) { k_ld_gemv4i<4,4,12,1,1><<<tiles,128,0,st>>>(q,s,C.b_x2,LD_D,C.b_act,LD_I,8); return; }
    switch (g_pt_inter) {
        case 1: k_ld_gemv4i<4,4,8,1><<<tiles,128,0,st>>>(q,s,C.b_x2,LD_D,C.b_act,LD_I,8); break;
        case 2: k_ld_gemv4i<4,4,4,2><<<tiles/2,256,0,st>>>(q,s,C.b_x2,LD_D,C.b_act,LD_I,8); break;
        case 4: k_ld_gemv4i<4,4,2,4><<<tiles/4,512,0,st>>>(q,s,C.b_x2,LD_D,C.b_act,LD_I,8); break;
        default: k_ld_gemv4i<4,4,1,8><<<tiles/8,1024,0,st>>>(q,s,C.b_x2,LD_D,C.b_act,LD_I,8); break;
    }
}
static inline void ld_run_head(LdCtx& C, cudaStream_t st) {
    const W4& w = C.head4; const int tiles = LD_VD / 16;
    const uint4* q = (const uint4*)w.dq; const bf16* s = (const bf16*)w.ds;
    if (g_head_lr == 1) { k_ld_gemv4<4,4,10,0,1,2><<<tiles,128,0,st>>>(q,s,C.hout,LD_D,C.f_logits,LD_VD,8); return; }
    if (g_head_lr == 2) { k_ld_gemv4<4,4,12,0,1,1><<<tiles,128,0,st>>>(q,s,C.hout,LD_D,C.f_logits,LD_VD,8); return; }
    if (g_use_arg && g_pt_head == 1 && g_pt_head_mb != 8) { k_ld_gemv4<4,4,1,0,1,0,1><<<tiles,128,0,st>>>(q,s,C.hout,LD_D,C.f_logits,LD_VD,8,nullptr,nullptr,C.argpart,C.argidx); return; }
    if (g_pt_head_mb == 8) {
        switch (g_pt_head) {
            case 1: k_ld_gemv4<4,4,8,0,1><<<tiles,128,0,st>>>(q,s,C.hout,LD_D,C.f_logits,LD_VD,8); break;
            case 2: k_ld_gemv4<4,4,4,0,2><<<tiles/2,256,0,st>>>(q,s,C.hout,LD_D,C.f_logits,LD_VD,8); break;
            default: k_ld_gemv4<4,4,2,0,4><<<tiles/4,512,0,st>>>(q,s,C.hout,LD_D,C.f_logits,LD_VD,8); break;
        }
    } else {
        switch (g_pt_head) {
            case 1: k_ld_gemv4<4,4,1,0,1><<<tiles,128,0,st>>>(q,s,C.hout,LD_D,C.f_logits,LD_VD,8); break;
            case 2: k_ld_gemv4<4,4,1,0,2><<<tiles/2,256,0,st>>>(q,s,C.hout,LD_D,C.f_logits,LD_VD,8); break;
            default: k_ld_gemv4<4,4,1,0,4><<<tiles/4,512,0,st>>>(q,s,C.hout,LD_D,C.f_logits,LD_VD,8); break;
        }
    }
}

static void ld_draft(LdCtx& C, bf16* embed, cudaStream_t st) {
    ldp_mark("init_rmsw", st);
    if (!(g_ablate & 1)) k_ld_init_rmsw<<<8, 256, 0, st>>>(embed, C.anc_dev, C.gain, C.ctxring, C.a_dev, C.maskbuf, C.L[0].n1, C.h, C.b_x2);
    for (int l = 0; l < 3; l++) {
        LdLayer& L = C.L[l];
        if (C.quant) {
            ldp_mark("wqkv", st);
            if (!(g_ablate & 256)) ld_run_wqkv(C, L, st);
            ldp_mark("attn", st);
            if (!(g_ablate & 2)) ld_run_attn(C, L, l, st);
        } else {
            ldp_mark("wq", st);
            ldmm(C, L.wq4, L.wq, C.b_x2, C.f_q, LD_D, LD_D, 8, st);
            ldp_mark("wk", st);
            ldmm(C, L.wk4, L.wk, C.b_x2, C.f_k, 512, LD_D, 8, st);
            ldp_mark("wv", st);
            ldmm(C, L.wv4, L.wv, C.b_x2, C.f_v, 512, LD_D, 8, st);
            ldp_mark("qkvprep", st);
            k_ld_qkvprep<<<dim3(20, 8), 128, 0, st>>>(C.f_q, C.f_k, C.f_v, L.qnorm, L.knorm, g_ld_invf, C.a_dev, C.qb, C.kb, C.vb);
            ldp_mark("attn", st);
            k_ld_attn<<<16, 256, 0, st>>>(C.qb, C.kb, C.vb, C.kring + (size_t)l * LD_WIN * 512,
                                          C.vring + (size_t)l * LD_WIN * 512, C.a_dev, 8, C.ob);
        }
        ldp_mark("wo", st);
        if (C.quant) { if (!(g_ablate & 64)) ld_run_wo(C, L, st); }
        else ldmm(C, L.wo4, L.wo, C.ob, C.f_o, LD_D, LD_D, 8, st);
        ldp_mark("addrmsw_n2", st);
        if (!(g_ablate & 4)) k_ld_addrmsw<<<8, 256, 0, st>>>(C.h, C.f_o, L.n2, C.b_x2);
        ldp_mark("gate", st);
        if (C.quant && g_use_int) {
            if (!(g_ablate & 32)) ld_run_inter(C, L, st);
        } else if (C.quant) {
            if (!(g_ablate & 32)) {
                k_ld_gemv4<4, 4, 8, 0><<<LD_I / 16, 128, 0, st>>>((const uint4*)L.wgate4.dq, (const bf16*)L.wgate4.ds, C.b_x2, LD_D, C.f_g, LD_I, 8);
                ldp_mark("up_glu", st);
                k_ld_gemv4<4, 4, 8, 1><<<LD_I / 16, 128, 0, st>>>((const uint4*)L.wup4.dq, (const bf16*)L.wup4.ds, C.b_x2, LD_D, C.f_u, LD_I, 8, C.f_g, C.b_act);
            } else ldp_mark("up_glu", st);
        } else {
            ldmm(C, L.wgate4, L.wgate, C.b_x2, C.f_g, LD_I, LD_D, 8, st);
            ldp_mark("up", st);
            ldmm(C, L.wup4, L.wup, C.b_x2, C.f_u, LD_I, LD_D, 8, st);
            ldp_mark("glu", st);
            k_ld_glu<<<dim3(24, 8), 256, 0, st>>>(C.f_g, C.f_u, C.b_act);
        }
        ldp_mark("down", st);
        if (C.quant) { if (!(g_ablate & 128)) ld_run_down(C, L, st); }
        else ldmm(C, L.wdown4, L.wdown, C.b_act, C.f_o, LD_D, LD_I, 8, st);
        ldp_mark("addrmsw_out", st);
        if (!(g_ablate & 4)) {
            if (l < 2) k_ld_addrmsw<<<8, 256, 0, st>>>(C.h, C.f_o, C.L[l + 1].n1, C.b_x2);
            else k_ld_addrmsw<<<8, 256, 0, st>>>(C.h, C.f_o, C.fnorm, C.hout);
        }
        if (g_ldcap) CK(cudaMemcpyAsync(g_ldcap + (size_t)l * 8 * LD_D, C.h, 8 * LD_D * 4, cudaMemcpyDeviceToDevice, st));
    }
    ldp_mark("head", st);
    if (C.quant) { if (!(g_ablate & 8)) ld_run_head(C, st); }
    else ldmm(C, C.head4, C.head, C.hout, C.f_logits, LD_VD, LD_D, 8, st);
    ldp_mark("argmax", st);
    if (!(g_ablate & 16)) {
        if (g_use_arg && g_pt_head == 1 && g_pt_head_mb != 8)
            k_ld_argmax_merge<<<8, 256, 0, st>>>(C.argpart, C.argidx, LD_VD / 16, C.dev_tok, C.vocab, C.dev_margin);
        else
            k_ld_argmax<<<8, 1024, 0, st>>>(C.f_logits, LD_VD, C.dev_tok, C.vocab, C.dev_margin);
    }
    ldp_mark("end", st);
}



// ===== batched drafter across N slots: m = 8*N rows, projection weights read once =====
__global__ void k_ld_glu_batch(const float* gu, bf16* act, int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = T * LD_I;
    if (i >= tot) return;
    int t = i / LD_I, j = i - t * LD_I;
    int tile = j >> 3, g = j & 7;
    int rg = tile * 16 + g;
    const float* row = gu + (size_t)t * (2 * LD_I);
    act[i] = f2b((row[rg] / (1.f + __expf(-row[rg]))) * row[rg + 8]);
}

// draftk stage profiler: LD_DNPROF=1 prints per-stage ms averaged over rounds (events + sync per call)
static int g_dnp_on = -1, g_dnp_n = 0, g_dnp_rounds = 0;
static const int DNP_MAX = 24;
static cudaEvent_t g_dnp_ev[64];
static const char* g_dnp_nm[64];
static double g_dnp_acc[64];
static inline void dnp_start(cudaStream_t st) {
    if (g_dnp_on < 0) { g_dnp_on = getenv("LD_DNPROF") ? 1 : 0; if (g_dnp_on) for (int i = 0; i < 64; i++) cudaEventCreate(&g_dnp_ev[i]); }
    if (!g_dnp_on) return;
    g_dnp_n = 0; g_dnp_nm[0] = "s0";
    cudaEventRecord(g_dnp_ev[0], st); g_dnp_n = 1;
}
static inline void dnp_mark(const char* nm, cudaStream_t st) {
    if (!g_dnp_on || g_dnp_n >= 63) return;
    g_dnp_nm[g_dnp_n] = nm; cudaEventRecord(g_dnp_ev[g_dnp_n], st); g_dnp_n++;
}
static inline void dnp_end(cudaStream_t st) {
    if (!g_dnp_on) return;
    dnp_mark("end", st);
    cudaEventSynchronize(g_dnp_ev[g_dnp_n - 1]);
    for (int i = 1; i < g_dnp_n; i++) {
        float ms = 0; cudaEventElapsedTime(&ms, g_dnp_ev[i - 1], g_dnp_ev[i]);
        if (i < 64) g_dnp_acc[i] += ms;
    }
    g_dnp_rounds++;
    if (g_dnp_rounds % 10 == 0 && g_dnp_rounds <= 40) {
        fprintf(stderr, "DNPROF r=%d per-stage ms: ", g_dnp_rounds);
        for (int i = 1; i < g_dnp_n; i++) fprintf(stderr, "%s=%.3f ", g_dnp_nm[i], g_dnp_acc[i] / g_dnp_rounds);
        double tot = 0; for (int i = 1; i < g_dnp_n; i++) tot += g_dnp_acc[i] / g_dnp_rounds;
        fprintf(stderr, "| sum=%.3f\n", tot);
    }
}

#include "draftk_kernels.cuh"
#include "r3_gemm_kernels.cuh"

static char* hs_dup_env(const char* name) {
    const char* v = getenv(name);
    if (!v) return nullptr;
    char* o = (char*)malloc(strlen(v) + 1);
    strcpy(o, v);
    return o;
}
static void hs_restore_env(const char* name, char* olds) {
    if (olds) { setenv(name, olds, 1); free(olds); }
    else unsetenv(name);
}

// r3/draft: dispatch the W4A8 drafter layer GEMMs to the best measured tile plan (custom r3g
// W4A8 instantiations for the t ranges where the library plan underfills the SMs / takes a
// stream-K split; library default otherwise). Numerics are bit-identical row math (full tiles,
// parts=1 == the library's no-split plans). kind: 0 wqkv 3072x2048, 1 wo 2048x2048,
// 2 w13glu 12288x2048 (GLU), 3 wdown 2048x6144. LD_CGEMM=0 forces the library for A/B.
static void ld_draft_gemm(int kind, const W4& w, const bf16* x, float* y, int t, bool glu, cudaStream_t st) {
    static int g_cg = -1;
    if (g_cg < 0) g_cg = getenv("LD_CGEMM") ? atoi(getenv("LD_CGEMM")) : 1;
    int n = w.n, k = w.k;
    if (g_cg && g_gemm_w4_i8 && g_gemm_w4_i8_glu) {
        const int ldc = glu ? n / 2 : n;
        if (kind == 0) {
            if (t <= 96) { r3g::r3_gemm_i8<1, 32, 128, 128>(w.dq, w.ds, n, k, x, y, ldc, t, glu, st); return; }
            if (t >= 224) { r3g::r3_gemm_i8<1, 64, 256, 128>(w.dq, w.ds, n, k, x, y, ldc, t, glu, st); return; }
        } else if (kind == 1) {
            if (t <= 168) { r3g::r3_gemm_i8<1, 32, 128, 128>(w.dq, w.ds, n, k, x, y, ldc, t, glu, st); return; }
        } else if (kind == 2) {
            if (t <= 32) { r3g::r3_gemm_i8<1, 32, 256, 128>(w.dq, w.ds, n, k, x, y, ldc, t, glu, st); return; }
            if (t <= 64) { r3g::r3_gemm_i8<1, 64, 256, 128>(w.dq, w.ds, n, k, x, y, ldc, t, glu, st); return; }
            if (t <= 104) { r3g::r3_gemm_i8<1, 32, 256, 128>(w.dq, w.ds, n, k, x, y, ldc, t, glu, st); return; }
            if (t >= 145 && t <= 172) { r3g::r3_gemm_i8<1, 32, 256, 128>(w.dq, w.ds, n, k, x, y, ldc, t, glu, st); return; }
            if (t >= 180 && t <= 200) { r3g::r3_gemm_i8<1, 64, 256, 128>(w.dq, w.ds, n, k, x, y, ldc, t, glu, st); return; }
        } else if (kind == 3) {
            // t <= 128: the library plan splits the 32 tiles into parts=2 K ranges; PARTS=2 keeps the
            // exact same partial-sum order. t 129..172: library plan is full-tile (no split).
            if (t >= 73 && t <= 128) { r3g::r3_gemm_i8<1, 32, 128, 128, 2>(w.dq, w.ds, n, k, x, y, ldc, t, glu, st); return; }
            if (t >= 129 && t <= 172) { r3g::r3_gemm_i8<1, 32, 128, 128>(w.dq, w.ds, n, k, x, y, ldc, t, glu, st); return; }
        }
    }
    if (glu) gemm_w4_i8_glu_stream(w, x, (void*)y, n, k, t, 128, 2, 100, st);
    else gemm_w4_i8_stream(w, x, y, n, k, t, 128, 2, 100, st);
}

// [w5/r2/graphs] pinned host staging + device table for ld_draftN's per-slot pointers.
// Pinned so the H2D copy can be captured into a batched round graph; the host refills the
// pinned table before each graph launch (the captured memcpy node reads it at replay).
static LdPN* g_ldpn_dev = nullptr;
static LdPN* g_ldpn_h = nullptr;
static void ld_draftN_prepare_pn(LdCtx* CS, int N) {
    if (!g_ldpn_h) CK(cudaHostAlloc(&g_ldpn_h, SLOTMIX_MAX_SLOTS * sizeof(LdPN), cudaHostAllocDefault));
    if (!g_ldpn_dev) CK(cudaMalloc(&g_ldpn_dev, SLOTMIX_MAX_SLOTS * sizeof(LdPN)));
    for (int s = 0; s < N; s++) {
        g_ldpn_h[s].anc = CS[s].anc_dev; g_ldpn_h[s].ad = CS[s].a_dev; g_ldpn_h[s].ctx = CS[s].ctxring;
        g_ldpn_h[s].kring = CS[s].kring; g_ldpn_h[s].vring = CS[s].vring;
        g_ldpn_h[s].tok = CS[s].dev_tok; g_ldpn_h[s].margin = CS[s].dev_margin;
    }
}

static void ld_draftN(LdCtx* CS, int N, Model& M,
                      bf16* bx2, float* h, float* fqkv, bf16* ob, float* fo, float* gu,
                      bf16* act, bf16* hout, float* logits, int kneed, cudaStream_t st) {
    const int DB = 8 * N;
    const int di8 = getenv("LD_DI8") ? atoi(getenv("LD_DI8")) : 1;
    const int dG = getenv("LD_DG") ? atoi(getenv("LD_DG")) : 128;
    const int dci = getenv("LD_DCI") ? atoi(getenv("LD_DCI")) : 2;
    static int g_ldbs = -1;
    if (g_ldbs < 0) g_ldbs = getenv("LDBATCHSM") ? atoi(getenv("LDBATCHSM")) : 1;
    static int g_ldba8 = -1;
    if (g_ldba8 < 0) g_ldba8 = getenv("LDBATTN8") ? atoi(getenv("LDBATTN8")) : 0;
    static int g_ldba4 = -1;
    if (g_ldba4 < 0) g_ldba4 = getenv("LDBATTN4") ? atoi(getenv("LDBATTN4")) : 1;
    static int g_ldhr = -1;
    if (g_ldhr < 0) g_ldhr = getenv("LD_HEADROWS") ? atoi(getenv("LD_HEADROWS")) : 1;
    // r3/draft: only block rows 1..kneed of each slot feed the verify rows, so the head GEMM
    // and argmax only run for those rows (kneed*N rows instead of 8*N). Layer math unchanged.
    if (kneed < 1) kneed = 1;
    if (kneed > 7) kneed = 7;
    const bool hsel = g_ldbs && g_ldhr;
    const int HD = hsel ? N * kneed : DB;
    if (g_ldbs) {
        ld_draftN_prepare_pn(CS, N);
        CK(cudaMemcpyAsync(g_ldpn_dev, g_ldpn_h, N * sizeof(LdPN), cudaMemcpyHostToDevice, st));
    }
    if (getenv("LD_DKMICRO") && !getenv("LD_DKMICRO_DONE")) {
        setenv("LD_DKMICRO_DONE", "1", 1);
        dk_micro_run(CS[0].L[0].wqkv4, CS[0].L[0].wo4, CS[0].L[0].w13gu4, CS[0].L[0].wdown4, CS[0].head4,
                     bx2, act, act, fo, logits);
    }
    {
        static int g_am = -1; if (g_am < 0) g_am = getenv("LD_ATTNMICRO") ? 1 : 0;
        static bool am_done = false;
        if (g_am && !am_done && g_ldbs) {
            am_done = true;
            LdLayer& L0 = CS[0].L[0];
            auto tm = [&](auto fn, int it) {
                cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
                for (int i = 0; i < 5; i++) fn();
                cudaDeviceSynchronize();
                cudaEventRecord(a);
                for (int i = 0; i < it; i++) fn();
                cudaEventRecord(b); cudaEventSynchronize(b);
                float ms = 0; cudaEventElapsedTime(&ms, a, b);
                cudaEventDestroy(a); cudaEventDestroy(b);
                return ms * 1000.0f / it;
            };
            float t_o4 = tm([&]{ k_ld_attn2sb_b<4, 8><<<dim3(32, N), 256, 0, st>>>(fqkv, L0.qnorm, L0.knorm, g_ld_invf, g_ldpn_dev, 0, 8, ob); }, 50);
            float t_o8 = tm([&]{ k_ld_attn2sb_b<8, 8><<<dim3(16, N), 256, 0, st>>>(fqkv, L0.qnorm, L0.knorm, g_ld_invf, g_ldpn_dev, 0, 8, ob); }, 50);
            float t_b8 = tm([&]{ k_ld_attn2sb_b4<8><<<dim3(4, N, 1), 256, 0, st>>>(fqkv, L0.qnorm, L0.knorm, g_ld_invf, g_ldpn_dev, 0, 8, ob); }, 50);
            float t_b4 = tm([&]{ k_ld_attn2sb_b4<4><<<dim3(4, N, 2), 256, 0, st>>>(fqkv, L0.qnorm, L0.knorm, g_ld_invf, g_ldpn_dev, 0, 8, ob); }, 50);
            float t_b2 = tm([&]{ k_ld_attn2sb_b4<2><<<dim3(4, N, 4), 256, 0, st>>>(fqkv, L0.qnorm, L0.knorm, g_ld_invf, g_ldpn_dev, 0, 8, ob); }, 50);
            int occ_o4 = 0, occ_b8 = 0, occ_b4 = 0, occ_b2 = 0;
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_o4, k_ld_attn2sb_b<4, 8>, 256, 0);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_b8, k_ld_attn2sb_b4<8>, 256, 0);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_b4, k_ld_attn2sb_b4<4>, 256, 0);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_b2, k_ld_attn2sb_b4<2>, 256, 0);
            fprintf(stderr, "ATTNMICRO N=%d: old4=%.2f occ=%d old8=%.2f b4_8=%.2f occ=%d b4_4=%.2f occ=%d b4_2=%.2f occ=%d us\n",
                    N, t_o4, occ_o4, t_o8, t_b8, occ_b8, t_b4, occ_b4, t_b2, occ_b2);
            fflush(stderr);
        }
    }
    dnp_start(st);
    if (g_ldbs)
        k_ld_init_rmsw_b<<<N * 8, 256, 0, st>>>(g_ldpn_dev, M.embed, CS[0].gain, CS[0].maskbuf, CS[0].L[0].n1, h, bx2);
    else
        for (int s = 0; s < N; s++)
            k_ld_init_rmsw<<<8, 256, 0, st>>>(M.embed, CS[s].anc_dev, CS[s].gain, CS[s].ctxring, CS[s].a_dev,
                                              CS[s].maskbuf, CS[s].L[0].n1, h + (size_t)s * 8 * LD_D, bx2 + (size_t)s * 8 * LD_D);
    dnp_mark("init", st);
    for (int l = 0; l < 3; l++) {
        LdLayer& L = CS[0].L[l];
        if (di8 && g_gemm_w4_i8 && g_gemm_w4_i8_glu) {
            ld_draft_gemm(0, L.wqkv4, (const bf16*)bx2, fqkv, DB, false, st);
        } else
            g_gemm_s(L.wqkv4.dq, L.wqkv4.ds, 3072, LD_D, (const bf16*)bx2, fqkv, DB, (void*)st);
        dnp_mark("wqkv", st);
        if (g_ldbs) {
            if (g_ldba4) {
                static int g_rg = -1; if (g_rg < 0) g_rg = getenv("LD_ATTNRG") ? atoi(getenv("LD_ATTNRG")) : 2;
                if (g_rg == 2) k_ld_attn2sb_b4<2><<<dim3(4, N, 4), 256, 0, st>>>(fqkv, L.qnorm, L.knorm, g_ld_invf, g_ldpn_dev, l, 8, ob);
                else if (g_rg == 4) k_ld_attn2sb_b4<4><<<dim3(4, N, 2), 256, 0, st>>>(fqkv, L.qnorm, L.knorm, g_ld_invf, g_ldpn_dev, l, 8, ob);
                else k_ld_attn2sb_b4<8><<<dim3(4, N, 1), 256, 0, st>>>(fqkv, L.qnorm, L.knorm, g_ld_invf, g_ldpn_dev, l, 8, ob);
            }
            else if (g_ldba8) k_ld_attn2sb_b<8, 8><<<dim3(16, N), 256, 0, st>>>(fqkv, L.qnorm, L.knorm, g_ld_invf, g_ldpn_dev, l, 8, ob);
            else k_ld_attn2sb_b<4, 8><<<dim3(32, N), 256, 0, st>>>(fqkv, L.qnorm, L.knorm, g_ld_invf, g_ldpn_dev, l, 8, ob);
        } else
            for (int s = 0; s < N; s++)
                k_ld_attn2sb<4, 8><<<32, 256, 0, st>>>(fqkv + (size_t)s * 8 * 3072, L.qnorm, L.knorm, g_ld_invf,
                    CS[s].a_dev, CS[s].kring + (size_t)l * LD_WIN * 512, CS[s].vring + (size_t)l * LD_WIN * 512,
                    8, ob + (size_t)s * 8 * LD_D);
        dnp_mark("attn", st);
        if (di8 && g_gemm_w4_i8 && g_gemm_w4_i8_glu) {
            ld_draft_gemm(1, L.wo4, (const bf16*)ob, fo, DB, false, st);
        } else
            g_gemm_s(L.wo4.dq, L.wo4.ds, LD_D, LD_D, (const bf16*)ob, fo, DB, (void*)st);
        dnp_mark("wo", st);
        if (g_ldbs)
            k_ld_addrmsw_b<<<DB, 256, 0, st>>>(h, fo, L.n2, bx2, DB);
        else
            for (int s = 0; s < N; s++)
                k_ld_addrmsw<<<8, 256, 0, st>>>(h + (size_t)s * 8 * LD_D, fo + (size_t)s * 8 * LD_D, L.n2,
                                                bx2 + (size_t)s * 8 * LD_D);
        dnp_mark("arms1", st);
        if (di8 && g_gemm_w4_i8 && g_gemm_w4_i8_glu) {
            ld_draft_gemm(2, L.w13gu4, (const bf16*)bx2, (float*)act, DB, true, st);
        } else {
            g_gemm_s(L.w13gu4.dq, L.w13gu4.ds, 2 * LD_I, LD_D, (const bf16*)bx2, gu, DB, (void*)st);
            k_ld_glu_batch<<<(DB * LD_I + 255) / 256, 256, 0, st>>>(gu, act, DB);
        }
        dnp_mark("w13glu", st);
        if (di8 && g_gemm_w4_i8 && g_gemm_w4_i8_glu) {
            ld_draft_gemm(3, L.wdown4, (const bf16*)act, fo, DB, false, st);
        } else
            g_gemm_s(L.wdown4.dq, L.wdown4.ds, LD_D, LD_I, (const bf16*)act, fo, DB, (void*)st);
        dnp_mark("down", st);
        if (g_ldbs) {
            if (l < 2) k_ld_addrmsw_b<<<DB, 256, 0, st>>>(h, fo, CS[0].L[l + 1].n1, bx2, DB);
            else if (hsel) k_ld_addrmsw_b_sel<<<HD, 256, 0, st>>>(h, fo, CS[0].fnorm, hout, kneed);
            else k_ld_addrmsw_b<<<DB, 256, 0, st>>>(h, fo, CS[0].fnorm, hout, DB);
        } else if (l < 2) {
            for (int s = 0; s < N; s++)
                k_ld_addrmsw<<<8, 256, 0, st>>>(h + (size_t)s * 8 * LD_D, fo + (size_t)s * 8 * LD_D,
                                                CS[s].L[l + 1].n1, bx2 + (size_t)s * 8 * LD_D);
        } else {
            for (int s = 0; s < N; s++)
                k_ld_addrmsw<<<8, 256, 0, st>>>(h + (size_t)s * 8 * LD_D, fo + (size_t)s * 8 * LD_D,
                                                CS[s].fnorm, hout + (size_t)s * 8 * LD_D);
        }
        dnp_mark("arms2", st);
    }
    static int g_htop = -1;
    if (g_htop < 0) g_htop = getenv("LD_HTOPFUSE") ? atoi(getenv("LD_HTOPFUSE")) : 1;
    static int g_hchk = -1;
    if (g_hchk < 0) g_hchk = getenv("LD_HTOPCHK") ? 1 : 0;
    static bool g_hchk_done = false;
    const bool fused_head = di8 && g_gemm_w4_i8 && g_gemm_w4_i8_glu && hsel && g_htop && CS[0].quant;
    if (fused_head) {
        r3g::r3_head_top2<1, 32, 256, 64>(CS[0].head4.dq, CS[0].head4.ds, LD_VD, LD_D, (const bf16*)hout, HD, st);
        dnp_mark("head", st);
        if (g_hchk && !g_hchk_done) {
            g_hchk_done = true;
            // reference: library head (nosplit, same config) + k_ld_argmax_b_sel -> pn, compared against the
            // fused kernel's raw outputs
            char* olds = hs_dup_env("QE_GEMM_SK_BLOCKS");
            setenv("QE_GEMM_SK_BLOCKS", "1024", 1);
            g_gemm_w4_i8(CS[0].head4.dq, CS[0].head4.ds, LD_VD, LD_D, (const bf16*)hout, logits, HD, 64, (HD > 64 ? 1 : 0), 100);
            hs_restore_env("QE_GEMM_SK_BLOCKS", olds);
            k_ld_argmax_b_sel<<<HD, 1024, 0, st>>>(logits, g_ldpn_dev, CS[0].vocab, kneed);
            static int* d_bad = nullptr;
            if (!d_bad) CK(cudaMalloc(&d_bad, 4));
            CK(cudaMemsetAsync(d_bad, 0, 4, st));
            k_ld_chk_htop<<<(HD + 127) / 128, 128, 0, st>>>(r3g::g_r3w.htok, r3g::g_r3w.hmrg, CS[0].vocab,
                                                            g_ldpn_dev, kneed, HD, d_bad);
            CK(cudaStreamSynchronize(st));
            int hbad = -1; CK(cudaMemcpy(&hbad, d_bad, 4, cudaMemcpyDeviceToHost));
            fprintf(stderr, "HTOPCHK HD=%d kneed=%d mismatches_lib=%d\n", HD, kneed, hbad);

        }
        k_ld_scatter_sel<<<(HD + 127) / 128, 128, 0, st>>>(r3g::g_r3w.htok, r3g::g_r3w.hmrg, CS[0].vocab,
                                                          g_ldpn_dev, kneed, HD);
        dnp_mark("argmax", st);
    } else {
    if (di8 && g_gemm_w4_i8 && g_gemm_w4_i8_glu) {
        const int hG = getenv("LD_HG") ? atoi(getenv("LD_HG")) : 64;
        const int hci = getenv("LD_HCI") ? atoi(getenv("LD_HCI")) : (HD > 64 ? 1 : 0);
        const int hvar = getenv("LD_HVAR") ? atoi(getenv("LD_HVAR")) : 100;
        // force full-tile (no stream-K split) head plans: bit-identical row math independent of
        // the row count / tile candidate (verified: t=32 ci0 == t=64 ci0 == t=128 ci1), and
        // faster than the split plan at t=32/64. Scoped env override, restored right after.
        bool hns = getenv("LD_HNOSPLIT") ? atoi(getenv("LD_HNOSPLIT")) != 0 : true;
        char* olds = hs_dup_env("QE_GEMM_SK_BLOCKS");
        if (hns) setenv("QE_GEMM_SK_BLOCKS", "1024", 1);
        gemm_w4_i8_stream(CS[0].head4, hout, logits, LD_VD, LD_D, HD, hG, hci, hvar, st);
        if (hns) hs_restore_env("QE_GEMM_SK_BLOCKS", olds);
    } else
        g_gemm_s(CS[0].head4.dq, CS[0].head4.ds, LD_VD, LD_D, (const bf16*)hout, logits, HD, (void*)st);
    dnp_mark("head", st);
    if (g_ldbs) {
        if (hsel) k_ld_argmax_b_sel<<<HD, 1024, 0, st>>>(logits, g_ldpn_dev, CS[0].vocab, kneed);
        else k_ld_argmax_b<<<DB, 1024, 0, st>>>(logits, g_ldpn_dev, CS[0].vocab);
    } else
        for (int s = 0; s < N; s++)
            k_ld_argmax<<<8, 1024, 0, st>>>(logits + (size_t)s * 8 * LD_VD, LD_VD, CS[s].dev_tok, CS[s].vocab, CS[s].dev_margin);
    dnp_mark("argmax", st);
    }
    dnp_end(st);
}


#include "serveN.inc"

int main(int argc, char** argv) {
    if (getenv("LD_SPIN")) cudaSetDeviceFlags(cudaDeviceScheduleSpin);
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
    if (getenv("LD_DKCHECK")) return dk_selfcheck();
    { std::string mp = dir + "/mix.json"; FILE* mf = fopen(mp.c_str(), "rb"); if (mf) { g_mix = 1; g_groups = 15; fclose(mf); } }
    { std::string gp = dir + "/groups.txt"; FILE* gf = fopen(gp.c_str(), "rb"); if (gf) { int v = 0; if (fscanf(gf, "%d", &v) == 1) g_groups = v; fclose(gf); } }
    if (const char* mg = getenv("MIX_GROUPS")) g_groups = (int)strtol(mg, nullptr, 0);
    fprintf(stderr, "[mix] groups=%d%c", g_groups, 10);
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
    {
        int v = 0;
        if (const char* e = getenv("KVQ4")) {
            if (!strcmp(e, "fake") || !strcmp(e, "2")) v = 2; else if (atoi(e) != 0) v = 1;
        }
        g_kv4 = (v == 1) ? 1 : 0;
        CK(cudaMemcpyToSymbol(d_kvq4, &v, sizeof(int)));
        if (v) fprintf(stderr, "[kvq4] mode=%s\n", v == 1 ? "packed-4bit" : "fake-bf16");
        if (const char* e = getenv("KVQ4_DIRECT")) {
            g_kv4_direct = (atoi(e) != 0 && g_kv4) ? 1 : 0;
            if (g_kv4_direct) fprintf(stderr, "[kvq4] direct packed attention enabled (no BF16 staging)\n");
        }
        if (const char* e = getenv("KV4_MQ")) {
            g_kv4_mq = atoi(e);
            fprintf(stderr, "[kvq4] prefill attn QG=%d (%s)\n", g_kv4_mq,
                    g_kv4_mq >= 32 ? "q32" : "legacy16");
        }
        g_kv4_s14 = 0;
        if (const char* e = getenv("KV4_SCALE14")) g_kv4_s14 = (atoi(e) != 0 && g_kv4) ? 1 : 0;
        g_kv4_s12 = 0;
        if (!g_kv4_s14) if (const char* e = getenv("KV4_SCALE12")) g_kv4_s12 = (atoi(e) != 0 && g_kv4) ? 1 : 0;
        g_kv4_s8 = 0;
        if (!g_kv4_s14 && !g_kv4_s12) if (const char* e = getenv("KV4_SCALE8")) g_kv4_s8 = (atoi(e) != 0 && g_kv4) ? 1 : 0;
        g_kv4_grp_shift = 0;
        if (!g_kv4_s14 && !g_kv4_s12 && !g_kv4_s8) {
            if (const char* e = getenv("KV4_COARSE")) {
                int cg = atoi(e);
                if (cg == 64) g_kv4_grp_shift = 1;
                else if (cg == 128) g_kv4_grp_shift = 2;
                else if (cg != 0) fprintf(stderr, "[kvq4] ignoring KV4_COARSE=%s (use 64 or 128)\n", e);
                if (!g_kv4) g_kv4_grp_shift = 0;
            }
        }
        int rowb = g_kv4_s14 ? KV4_ROW_S14 : (g_kv4_s12 ? KV4_ROW_S12 : (g_kv4_s8 ? KV4_ROW_S8 : (64 + (8 >> g_kv4_grp_shift))));
        CK(cudaMemcpyToSymbol(d_kv4_s14, &g_kv4_s14, sizeof(int)));
        CK(cudaMemcpyToSymbol(d_kv4_s12, &g_kv4_s12, sizeof(int)));
        CK(cudaMemcpyToSymbol(d_kv4_s8, &g_kv4_s8, sizeof(int)));
        CK(cudaMemcpyToSymbol(d_kv4_grp_shift, &g_kv4_grp_shift, sizeof(int)));
        CK(cudaMemcpyToSymbol(d_kv4_row, &rowb, sizeof(int)));
        g_draft_share = 0;
        if (const char* e = getenv("DRAFT_SHARE")) g_draft_share = atoi(e) != 0;
        g_early_kvfree = 0;
        if (const char* e = getenv("EARLY_KVFREE")) g_early_kvfree = atoi(e) != 0;
        if (g_kv4_s14) fprintf(stderr, "[kvq4] scale14: 71B row (4x 14-bit scales, fp16 precision, 1.4%% KV saving)\n");
        if (g_kv4_s12) fprintf(stderr, "[kvq4] scale12: 70B row (4x 12-bit scales, 2.8%% KV saving)\n");
        if (g_kv4_s8) fprintf(stderr, "[kvq4] scale8: 68B row (4x fp8 e4m3 scales, 5.6%% KV saving)\n");
        if (g_kv4_grp_shift) fprintf(stderr, "[kvq4] coarse scales: group=%d row=%dB (%d fp16 scales/128)\n",
                                     32 << g_kv4_grp_shift, rowb, 4 >> g_kv4_grp_shift);
        if (const char* e = getenv("KVQ4_XPK")) {
            g_kv4_xpk = (atoi(e) != 0 && g_kv4 && g_kv4_direct) ? 1 : 0;
            if (g_kv4_xpk) fprintf(stderr, "[kvq4] KVQ4_XPK set: wide hybrid (LDSN_WIDE) already covers T=48 when enabled; flag kept for compatibility\n");
        }
        g_kv4_slideb = g_kv4_direct ? 1 : 0;  // default on for direct; KVQ4_SLIDEB=0 restores per-slot prep+mma
        if (const char* e = getenv("KVQ4_SLIDEB")) {
            g_kv4_slideb = (atoi(e) != 0 && g_kv4 && g_kv4_direct) ? 1 : 0;
        }
        if (g_kv4_slideb) fprintf(stderr, "[kvq4] batched multi-slot sliding attention enabled\n");
    }
    int load_maxseq = 8192;
    if (g_kv4) {
        const bool has_tier = getenv("LDSLOTCTX") || getenv("LDSLOTDEEP") || getenv("LDSLOTTIERS");
        if (has_tier) {
            int tn = getenv("LDSLOTS") ? atoi(getenv("LDSLOTS")) : 2;
            if (tn < 2) tn = 2;
            if (tn > SLOTMIX_MAX_SLOTS) tn = SLOTMIX_MAX_SLOTS;
            std::vector<int> tc;
            load_maxseq = slotmix_build_caps(tn, tc);
        }
    }

    SafeTensors st; st.open(dir + "/model.safetensors");
    Model M; load_model(M, st, load_maxseq);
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
                size_t bytes = layer_kv_bytes(l);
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
    if (getenv("LDSPEC2") || getenv("LDSLOTS")) {
        int genlen_s = genlen;
        const char* lddir = getenv("LDDIR"); if (!lddir) lddir = "/mnt/nvme/lfm3-lab/lottolabs-dflash";
        int N = getenv("LDSLOTS") ? atoi(getenv("LDSLOTS")) : 2;
        if (N < 2) N = 2; if (N > SLOTMIX_MAX_SLOTS) N = SLOTMIX_MAX_SLOTS;
        int serve_mode = getenv("LDSERVE") != nullptr;
        std::vector<int> slot_caps;
        int max_slot_ctx = slotmix_build_caps(N, slot_caps);
        int slot_ctx = max_slot_ctx;  // legacy single-cap field = max tier cap
        if (slot_ctx < 64) slot_ctx = 64; if (slot_ctx > 262128) slot_ctx = 262128;
        std::vector<std::vector<int>> PIDS(N);
        auto read_ids_file = [&](const char* fn, std::vector<int>& dst) -> bool {
            FILE* f = fopen(fn, "rb"); if (!f) return false;
            int cur = -1, c;
            while ((c = fgetc(f)) != EOF) {
                if (c >= '0' && c <= '9') { if (cur < 0) cur = 0; cur = cur * 10 + (c - '0'); }
                else if (cur >= 0) { dst.push_back(cur); cur = -1; }
            }
            if (cur >= 0) dst.push_back(cur);
            fclose(f); return !dst.empty();
        };
        auto parse_ids_arg = [&](const char* a, std::vector<int>& dst) {
            std::string s = a; size_t p = 0;
            while (p < s.size()) { size_t q = s.find(',', p); if (q == std::string::npos) q = s.size();
                dst.push_back(atoi(s.substr(p, q - p).c_str())); p = q + 1; }
        };
        if (!serve_mode)
        for (int s = 0; s < N; s++) {
            char ev[32]; snprintf(ev, sizeof ev, "LDP%d", s);
            if (const char* p = getenv(ev)) { if (!read_ids_file(p, PIDS[s])) { fprintf(stderr, "cannot open %s=%s\n", ev, p); return 1; } }
            else if (argc >= 5 + s) parse_ids_arg(argv[4 + s], PIDS[s]);
            else if (s == 0) parse_ids_arg(argv[4], PIDS[s]);
            else { fprintf(stderr, "LDSLOTS=%d needs LDP%d or argv[%d]\n", N, s, 4 + s); return 1; }
        }
        int use_batch_draft = getenv("LDBATCHDRAFT") ? atoi(getenv("LDBATCHDRAFT")) != 0 : (N > 2);
        SafeTensors ldst; ldst.open(std::string(lddir) + "/model.safetensors");
        LdCtx C{}; int ldq = getenv("LD_INT4") != nullptr;
        C.hnorm = load_bf16(ldst, "hidden_norm.weight");
        C.gain = load_bf16(ldst, "ctx_gain"); C.maskbuf = load_bf16(ldst, "mask"); C.fnorm = load_bf16(ldst, "norm.weight");
        auto load_w4 = [&](SafeTensors& q, const std::string& b, int Nn, int K) -> W4 {
            const TensorInfo& tp = q.get(b + ".weight_packed");
            const TensorInfo& ts = q.get(b + ".weight_scale");
            if ((int)(tp.nbytes / 4) != Nn * (K / 8) || (int)(ts.nbytes / 2) != Nn * (K / 128)) {
                fprintf(stderr, "w4 size mismatch %s\n", b.c_str()); exit(1);
            }
            std::vector<int32_t> pk((size_t)Nn * (K / 8));
            std::memcpy(pk.data(), tp.data, tp.nbytes);
            std::vector<uint16_t> sc((size_t)Nn * (K / 128));
            std::memcpy(sc.data(), ts.data, ts.nbytes);
            return repack_host(pk, sc, Nn, K);
        };
        auto load_w4_concat_n = [&](SafeTensors& q, const std::vector<std::string>& bs, int K) -> W4 {
            int rows = 0; std::vector<int32_t> pk; std::vector<uint16_t> sc;
            for (auto& b : bs) {
                const TensorInfo& tp = q.get(b + ".weight_packed");
                const TensorInfo& ts = q.get(b + ".weight_scale");
                int Nn = (int)(ts.nbytes / 2) / (K / 128);
                if ((int)(tp.nbytes / 4) != Nn * (K / 8) || (int)(ts.nbytes / 2) != Nn * (K / 128)) { fprintf(stderr, "concat size %s\n", b.c_str()); exit(1); }
                pk.insert(pk.end(), (const int32_t*)tp.data, (const int32_t*)tp.data + (size_t)Nn * (K / 8));
                sc.insert(sc.end(), (const uint16_t*)ts.data, (const uint16_t*)ts.data + (size_t)Nn * (K / 128));
                rows += Nn;
            }
            return repack_host(pk, sc, rows, K);
        };
        auto load_w4_glu = [&](SafeTensors& q, const std::string& b1, const std::string& b3, int Nn, int K) -> W4 {
            const TensorInfo& p1 = q.get(b1 + ".weight_packed"); const TensorInfo& s1 = q.get(b1 + ".weight_scale");
            const TensorInfo& p3 = q.get(b3 + ".weight_packed"); const TensorInfo& s3 = q.get(b3 + ".weight_scale");
            int W = K / 8, SW = K / 128;
            if ((int)(p1.nbytes / 4) != Nn * W || (int)(p3.nbytes / 4) != Nn * W || (int)(s1.nbytes / 2) != Nn * SW || (int)(s3.nbytes / 2) != Nn * SW) { fprintf(stderr, "glu size %s\n", b1.c_str()); exit(1); }
            std::vector<int32_t> pk((size_t)2 * Nn * W); std::vector<uint16_t> sc((size_t)2 * Nn * SW);
            const int32_t* a = (const int32_t*)p1.data; const int32_t* b = (const int32_t*)p3.data;
            const uint16_t* sa = (const uint16_t*)s1.data; const uint16_t* sb = (const uint16_t*)s3.data;
            for (int blk = 0; blk < Nn / 8; blk++)
                for (int r = 0; r < 8; r++) {
                    int src = blk * 8 + r, dstg = blk * 16 + r, dstu = blk * 16 + 8 + r;
                    std::memcpy(&pk[(size_t)dstg * W], &a[(size_t)src * W], (size_t)W * 4);
                    std::memcpy(&pk[(size_t)dstu * W], &b[(size_t)src * W], (size_t)W * 4);
                    std::memcpy(&sc[(size_t)dstg * SW], &sa[(size_t)src * SW], (size_t)SW * 2);
                    std::memcpy(&sc[(size_t)dstu * SW], &sb[(size_t)src * SW], (size_t)SW * 2);
                }
            return repack_host(pk, sc, 2 * Nn, K);
        };
        if (ldq) {
            C.quant = 1;
            SafeTensors qst; qst.open(std::string(lddir) + "/model.int4.safetensors");
            C.fc4 = load_w4(qst, "fc.weight", LD_D, LD_I);
            C.head4 = load_w4(qst, "head", LD_VD, LD_D);
            C.kv3_4 = load_w4_concat_n(qst, {"layers.0.k.weight", "layers.1.k.weight", "layers.2.k.weight",
                                             "layers.0.v.weight", "layers.1.v.weight", "layers.2.v.weight"}, LD_D);
            for (int l = 0; l < 3; l++) {
                char nb[64]; snprintf(nb, sizeof nb, "layers.%d.", l); std::string b(nb);
                C.L[l].n1 = load_bf16(ldst, b + "n1.weight"); C.L[l].n2 = load_bf16(ldst, b + "n2.weight");
                C.L[l].qnorm = load_bf16(ldst, b + "q_norm.weight"); C.L[l].knorm = load_bf16(ldst, b + "k_norm.weight");
                C.L[l].wq4 = load_w4(qst, b + "q.weight", LD_D, LD_D);
                C.L[l].wk4 = load_w4(qst, b + "k.weight", 512, LD_D);
                C.L[l].wv4 = load_w4(qst, b + "v.weight", 512, LD_D);
                C.L[l].wo4 = load_w4(qst, b + "o.weight", LD_D, LD_D);
                C.L[l].wgate4 = load_w4(qst, b + "gate.weight", LD_I, LD_D);
                C.L[l].wup4 = load_w4(qst, b + "up.weight", LD_I, LD_D);
                C.L[l].wdown4 = load_w4(qst, b + "down.weight", LD_D, LD_I);
                C.L[l].wqkv4 = load_w4_concat_n(qst, {b + "q.weight", b + "k.weight", b + "v.weight"}, LD_D);
                C.L[l].w13gu4 = load_w4_glu(qst, b + "gate.weight", b + "up.weight", LD_I, LD_D);
            }
        } else {
            C.fc = load_bf16(ldst, "fc.weight");
            for (int l = 0; l < 3; l++) {
                char nb[64]; snprintf(nb, sizeof nb, "layers.%d.", l); std::string b(nb);
                C.L[l].n1 = load_bf16(ldst, b + "n1.weight"); C.L[l].n2 = load_bf16(ldst, b + "n2.weight");
                C.L[l].qnorm = load_bf16(ldst, b + "q_norm.weight"); C.L[l].knorm = load_bf16(ldst, b + "k_norm.weight");
                C.L[l].wq = load_bf16(ldst, b + "q.weight"); C.L[l].wk = load_bf16(ldst, b + "k.weight");
                C.L[l].wv = load_bf16(ldst, b + "v.weight"); C.L[l].wo = load_bf16(ldst, b + "o.weight");
                C.L[l].wgate = load_bf16(ldst, b + "gate.weight"); C.L[l].wup = load_bf16(ldst, b + "up.weight");
                C.L[l].wdown = load_bf16(ldst, b + "down.weight");
            }
        }
        std::vector<int> vocab;
        { std::string jp = std::string(lddir) + "/draft_vocab.json"; FILE* jf = fopen(jp.c_str(), "rb");
          if (!jf) { fprintf(stderr, "cannot open %s\n", jp.c_str()); return 1; }
          std::string js; char buf[1 << 16]; size_t rd;
          while ((rd = fread(buf, 1, sizeof buf, jf)) > 0) js.append(buf, rd);
          fclose(jf);
          long cur = -1;
          for (char c : js) {
              if (c >= '0' && c <= '9') { if (cur < 0) cur = 0; cur = cur * 10 + (c - '0'); }
              else if (cur >= 0) { vocab.push_back((int)cur); cur = -1; }
          }
          if (cur >= 0) vocab.push_back((int)cur);
        }
        if ((int)vocab.size() != LD_VD) { fprintf(stderr, "draft_vocab: %zu ids (65536 expected)\n", vocab.size()); return 1; }
        CK(cudaMalloc(&C.vocab, vocab.size() * 4));
        CK(cudaMemcpy(C.vocab, vocab.data(), vocab.size() * 4, cudaMemcpyHostToDevice));
        if (!ldq) { CK(cudaMalloc(&C.head, (size_t)LD_VD * LD_D * 2)); k_ld_gather_head<<<LD_VD, 256>>>(M.embed, C.vocab, C.head, LD_VD); }
        ld_alloc(C);
        LdCtx* CS = new LdCtx[N];
        CS[0] = C;
        for (int s = 1; s < N; s++) { CS[s] = C; ld_alloc(CS[s], !g_draft_share); }
        if (g_draft_share && N > 1)
            fprintf(stderr, "[draft] DRAFT_SHARE=1: per-slot drafter scratch aliased to slot 0\n");
        if (getenv("LD_GEMV16")) g_gemv16 = 1;
        if (use_batch_draft && !ldq) { fprintf(stderr, "LDBATCHDRAFT requires LD_INT4=1\n"); use_batch_draft = 0; }
        int maxP = 0;
        if (!serve_mode)
        for (int s = 0; s < N; s++) {
            int Ps = (int)PIDS[s].size();
            if (Ps + genlen_s + 8 > slot_caps[s]) { fprintf(stderr, "slot %d P=%d gen=%d exceeds KV maxseq %d\n", s, Ps, genlen_s, slot_caps[s]); return 1; }
            if (Ps > maxP) maxP = Ps;
        }
        int maxctx = serve_mode ? (slot_ctx + 32) : (maxP + 3 * genlen_s + 64); if (maxctx < 64) maxctx = 64;
        // [r3/history] guarded feature-ring shrink: FEAT_RING_N env (>=2048), generic modulo index
        g_feat_ring_n = FEAT_RING;
        if (serve_mode) {
            if (const char* fr = getenv("FEAT_RING_N")) {
                int v = atoi(fr);
                if (v >= 2048 && v <= 65536) g_feat_ring_n = v;
                else fprintf(stderr, "[slotmix] ignoring FEAT_RING_N=%s (need 2048..65536)\n", fr);
            }
        }
        const int feat_cap = serve_mode ? g_feat_ring_n : maxctx;
        {
            int fm = (serve_mode && ((g_feat_ring_n & (g_feat_ring_n - 1)) == 0)) ? (g_feat_ring_n - 1) : 0;
            int fr = serve_mode ? g_feat_ring_n : 0;
            CK(cudaMemcpyToSymbol(d_feat_mask, &fm, sizeof(int)));
            CK(cudaMemcpyToSymbol(d_feat_ring, &fr, sizeof(int)));
        }
        // [r3/history] guarded quantized feature history (FEAT_Q8=1)
        g_feat_q8 = 0;
        if (const char* fq = getenv("FEAT_Q8")) g_feat_q8 = atoi(fq) != 0;
        if (g_feat_q8) { int one = 1; CK(cudaMemcpyToSymbol(d_feat_q8, &one, sizeof(int))); }
        const size_t feat_row_bytes = g_feat_q8 ? (size_t)FEAT_Q8_ROW : (size_t)HID * 2;
        // host-visible per-slot arrays
        std::vector<bf16*> featv(N), gflv(N), bakCv(N);
        std::vector<int*> seqsv(N);
        std::vector<LdSaveLay*> slv(N);
        for (int s = 0; s < N; s++) {
            CK(cudaMalloc(&featv[s], (size_t)feat_cap * 3 * feat_row_bytes));
            CK(cudaMemset(featv[s], 0, (size_t)feat_cap * 3 * feat_row_bytes));
            CK(cudaMalloc(&gflv[s], (size_t)NLAYERS * 16 * HID * 2));
            CK(cudaMalloc(&bakCv[s], (size_t)NLAYERS * HID * 6 * 2));
            CK(cudaMalloc(&seqsv[s], (size_t)(maxctx + 32) * 4));
            CK(cudaMemset(seqsv[s], 0, (size_t)(maxctx + 32) * 4));
            CK(cudaMemcpy(seqsv[s], PIDS[s].data(), (size_t)PIDS[s].size() * 4, cudaMemcpyHostToDevice));
        }
        int* p0all = nullptr; CK(cudaMalloc(&p0all, (size_t)N * 4));
        float* vlog = nullptr; int* varg = nullptr;
        int maxT = N * 8;
        CK(cudaMalloc(&vlog, (size_t)maxT * VOCAB * 4)); CK(cudaMalloc(&varg, (size_t)maxT * 4));
        // per-slot target state arrays: MS[s] shares weights with M, own KV/conv state.
        // slotmix: each slot gets its own Layer::maxseq cap (tiers) and exactly-sized
        // KV allocations; the base M's temporarily allocated KV buffers are freed.
        Model* MS = new Model[N];
        if (g_early_kvfree) {
            // Free the base template's KV/staging/conv buffers before per-slot allocation to lower the setup peak.
            for (int i = 0; i < NLAYERS; i++) {
                Layer& lb = M.L[i];
                if (lb.kind == 0) { if (lb.conv_state) { cudaFree(lb.conv_state); lb.conv_state = nullptr; } }
                else { if (lb.kc) { cudaFree(lb.kc); lb.kc = nullptr; } if (lb.vc) { cudaFree(lb.vc); lb.vc = nullptr; } }
            }
            if (M.kv4_sk) { cudaFree(M.kv4_sk); M.kv4_sk = nullptr; }
            if (M.kv4_sv) { cudaFree(M.kv4_sv); M.kv4_sv = nullptr; }
        }
        for (int s = 0; s < N; s++) {
            MS[s] = M;
            for (int i = 0; i < NLAYERS; i++) {
                Layer& lb = MS[s].L[i];
                if (lb.kind == 0) {
                    CK(cudaMalloc(&lb.conv_state, HID * 6 * 2));
                    CK(cudaMemset(lb.conv_state, 0, HID * 6 * 2));
                } else {
                    if (lb.kind == 1) lb.maxseq = slot_caps[s];
                    size_t bytes = layer_kv_bytes(lb);
                    CK(cudaMalloc(&lb.kc, bytes)); CK(cudaMalloc(&lb.vc, bytes));
                    CK(cudaMemset(lb.kc, 0, bytes)); CK(cudaMemset(lb.vc, 0, bytes));
                }
            }
            if (g_kv4 && slot_caps[s] > 0) {
                MS[s].kv4_S = slot_caps[s];
                if (!g_kv4_direct) {
                    size_t sb = (size_t)slot_caps[s] * NKV * HD * 2;
                    CK(cudaMalloc(&MS[s].kv4_sk, sb)); CK(cudaMalloc(&MS[s].kv4_sv, sb));
                }
            }
        }
        // Release the base template's KV/staging/conv allocations (not weights).
        for (int i = 0; i < NLAYERS; i++) {
            Layer& lb = M.L[i];
            if (lb.kind == 0) { if (lb.conv_state) { cudaFree(lb.conv_state); lb.conv_state = nullptr; } }
            else { if (lb.kc) { cudaFree(lb.kc); lb.kc = nullptr; } if (lb.vc) { cudaFree(lb.vc); lb.vc = nullptr; } }
        }
        if (M.kv4_sk) { cudaFree(M.kv4_sk); M.kv4_sk = nullptr; }
        if (M.kv4_sv) { cudaFree(M.kv4_sv); M.kv4_sv = nullptr; }
        for (int s = 0; s < N; s++) {
            std::vector<LdSaveLay> h(NLAYERS);
            for (int l = 0; l < NLAYERS; l++) {
                Layer& la = MS[s].L[l];
                h[l].kind = la.kind; h[l].S = la.maxseq; h[l].gflog = gflv[s] + (size_t)l * 16 * HID;
                if (la.kind == 0) { h[l].state = la.conv_state; h[l].kc = nullptr; h[l].vc = nullptr;
                    h[l].bk = bakCv[s] + (size_t)l * HID * 6; h[l].bv = nullptr; }
                else { h[l].state = nullptr; h[l].kc = la.kc; h[l].vc = la.vc; h[l].bk = nullptr; h[l].bv = nullptr; }
            }
            CK(cudaMalloc(&slv[s], sizeof(LdSaveLay) * NLAYERS));
            CK(cudaMemcpy(slv[s], h.data(), sizeof(LdSaveLay) * NLAYERS, cudaMemcpyHostToDevice));
        }
        for (int s = 0; s < N; s++) CS[s].feat = featv[s];
        std::vector<int*> h_seqp(N); std::vector<bf16*> h_featp(N);
        std::vector<bf16*> h_cst((size_t)NLAYERS * N, nullptr), h_cgl((size_t)NLAYERS * N, nullptr);
        for (int s = 0; s < N; s++) { h_seqp[s] = seqsv[s]; h_featp[s] = featv[s]; }
        for (int l = 0; l < NLAYERS; l++)
            for (int s = 0; s < N; s++) {
                h_cst[(size_t)l * N + s] = (MS[s].L[l].kind == 0) ? MS[s].L[l].conv_state : nullptr;
                h_cgl[(size_t)l * N + s] = gflv[s] + (size_t)l * 16 * HID;
            }
        int** d_seqp = nullptr; bf16** d_featp = nullptr; bf16** d_cst = nullptr; bf16** d_cgl = nullptr;
        CK(cudaMalloc((void**)&d_seqp, (size_t)N * sizeof(int*)));
        CK(cudaMemcpy(d_seqp, h_seqp.data(), (size_t)N * sizeof(int*), cudaMemcpyHostToDevice));
        CK(cudaMalloc((void**)&d_featp, (size_t)N * sizeof(bf16*)));
        CK(cudaMemcpy(d_featp, h_featp.data(), (size_t)N * sizeof(bf16*), cudaMemcpyHostToDevice));
        CK(cudaMalloc((void**)&d_cst, (size_t)NLAYERS * N * sizeof(bf16*)));
        CK(cudaMemcpy(d_cst, h_cst.data(), (size_t)NLAYERS * N * sizeof(bf16*), cudaMemcpyHostToDevice));
        CK(cudaMalloc((void**)&d_cgl, (size_t)NLAYERS * N * sizeof(bf16*)));
        CK(cudaMemcpy(d_cgl, h_cgl.data(), (size_t)NLAYERS * N * sizeof(bf16*), cudaMemcpyHostToDevice));
        std::vector<bf16*> h_kc((size_t)NLAYERS * N, nullptr), h_vc((size_t)NLAYERS * N, nullptr);
        for (int l = 0; l < NLAYERS; l++)
            for (int s = 0; s < N; s++) {
                h_kc[(size_t)l * N + s] = (MS[s].L[l].kind != 0) ? MS[s].L[l].kc : nullptr;
                h_vc[(size_t)l * N + s] = (MS[s].L[l].kind != 0) ? MS[s].L[l].vc : nullptr;
            }
        bf16** d_kc = nullptr; bf16** d_vc = nullptr;
        CK(cudaMalloc((void**)&d_kc, (size_t)NLAYERS * N * sizeof(bf16*)));
        CK(cudaMemcpy(d_kc, h_kc.data(), (size_t)NLAYERS * N * sizeof(bf16*), cudaMemcpyHostToDevice));
        CK(cudaMalloc((void**)&d_vc, (size_t)NLAYERS * N * sizeof(bf16*)));
        CK(cudaMemcpy(d_vc, h_vc.data(), (size_t)NLAYERS * N * sizeof(bf16*), cudaMemcpyHostToDevice));
        // batched draft scratch
        bf16 *d_bx2 = nullptr, *d_ob = nullptr, *d_act = nullptr, *d_hout = nullptr;
        float *d_h = nullptr, *d_fqkv = nullptr, *d_fo = nullptr, *d_gu = nullptr, *d_logits = nullptr;
        if (use_batch_draft) {
            int DB = N * 8;
            CK(cudaMalloc(&d_bx2, (size_t)DB * LD_D * 2)); CK(cudaMalloc(&d_ob, (size_t)DB * LD_D * 2));
            CK(cudaMalloc(&d_act, (size_t)DB * LD_I * 2)); CK(cudaMalloc(&d_hout, (size_t)DB * LD_D * 2));
            CK(cudaMalloc(&d_h, (size_t)DB * LD_D * 4)); CK(cudaMalloc(&d_fqkv, (size_t)DB * 3072 * 4));
            CK(cudaMalloc(&d_fo, (size_t)DB * LD_D * 4)); CK(cudaMalloc(&d_gu, (size_t)DB * 2 * LD_I * 4));
            CK(cudaMalloc(&d_logits, (size_t)DB * LD_VD * 4));
        }
        g_tap_n = 3; g_dfl_taps[0] = 3; g_dfl_taps[1] = 13; g_dfl_taps[2] = 999; g_ld_post23 = 1; g_tap_on = 1;
        if (serve_mode) {
            int K = getenv("LDK") ? atoi(getenv("LDK")) : 4;
            if (K < 1) K = 1; if (K > 7) K = 7;
            BsArgs ba{};
            ba.N = N; ba.K = K; ba.VT = K + 1; ba.slot_ctx = slot_ctx; ba.use_batch_draft = use_batch_draft;
            ba.slot_cap = slot_caps.data(); ba.max_slot_ctx = max_slot_ctx;
            ba.maxT = maxT;
            ba.Mbase = &M; ba.MS = MS; ba.CS = CS; ba.Sp = &S;
            ba.invf_full = invf_full; ba.invf_slide = invf_slide;
            ba.featv = featv.data(); ba.seqsv = seqsv.data(); ba.slv = slv.data(); ba.gflv = gflv.data();
            ba.p0all = p0all; ba.d_seqp = d_seqp; ba.d_featp = d_featp; ba.d_cst = d_cst; ba.d_cgl = d_cgl; ba.d_kc = d_kc; ba.d_vc = d_vc;
            ba.vlog = vlog; ba.varg = varg;
            ba.d_bx2 = d_bx2; ba.d_ob = d_ob; ba.d_act = d_act; ba.d_hout = d_hout;
            ba.d_h = d_h; ba.d_fqkv = d_fqkv; ba.d_fo = d_fo; ba.d_gu = d_gu; ba.d_logits = d_logits;
            {
                CK(cudaDeviceSynchronize());
                size_t mf = 0, mt = 0;
                cudaMemGetInfo(&mf, &mt);
                fprintf(stderr, "[slotmix] N=%d tiers=", N);
                for (int s = 0; s < N; s++) fprintf(stderr, "%s%d", s ? "," : "", slot_caps[s]);
                fprintf(stderr, " mem_free_MB=%.0f mem_total_MB=%.0f", mf / 1048576.0, mt / 1048576.0);
                if (g_feat_q8) fprintf(stderr, " feat_q8=1");
                fprintf(stderr, "\n");
                fflush(stderr);
            }
            return bs_serve_loop(ba);
        }
        std::vector<int> Plen(N);
        for (int s = 0; s < N; s++) Plen[s] = (int)PIDS[s].size();
        // prefill each slot solo (same kernels as canonical)
        int ch = g_pref_ch;
        std::vector<std::vector<int>> outs(N);
        std::vector<int> ctx(N), anchor(N), pend_keep(N, 0), pend_p0(N, 0), acc_tot(N, 0);
        for (int s = 0; s < N; s++) {
            g_feat = featv[s];
            pref_prompt(MS[s], S, invf_full, invf_slide, seqsv[s], Plen[s], 0);
            CK(cudaStreamSynchronize(0));
            int lastp = ((Plen[s] - 1) / ch) * ch; int lastT = Plen[s] - lastp;
            gemv_call(M.head, S.px + (size_t)(lastT - 1) * HID, vlog, VOCAB, HID, 0);
            k_argmax_rows<<<1 * 8, 128>>>(vlog, VOCAB, 1, varg);
            CK(cudaDeviceSynchronize());
            int tok = 0; CK(cudaMemcpy(&tok, varg, 4, cudaMemcpyDeviceToHost));
            ld_encode(CS[s], 0, Plen[s], 0);
            CK(cudaDeviceSynchronize());
            outs[s].push_back(tok); ctx[s] = Plen[s]; anchor[s] = tok;
        }
        int K = getenv("LDK") ? atoi(getenv("LDK")) : 4;
        if (K < 1) K = 1; if (K > 7) K = 7;
        int VT = K + 1;
        size_t mem_free = 0, mem_tot = 0; cudaMemGetInfo(&mem_free, &mem_tot);
        printf("LDSLOTS=%d K=%d VT=%d T=%d batch_draft=%d mem_free_MB=%.0f mem_total_MB=%.0f Plen0=%d\n",
               N, K, VT, N * VT, use_batch_draft, mem_free / 1048576.0, mem_tot / 1048576.0, Plen[0]);
        int rounds = 0;
        auto t0 = std::chrono::steady_clock::now();
        int prof = getenv("LDTIME2") != nullptr || getenv("LDTIMEN") != nullptr;
        double t_draft = 0, t_state = 0, t_ver = 0, t_enc = 0;
        cudaStream_t cs; CK(cudaStreamCreate(&cs));
        int *h_av = nullptr, *h_dv = nullptr, *h_aa = nullptr;
        CK(cudaHostAlloc(&h_av, (size_t)maxT * 4, cudaHostAllocDefault));
        CK(cudaHostAlloc(&h_dv, (size_t)N * 8 * 4, cudaHostAllocDefault));
        CK(cudaHostAlloc(&h_aa, (size_t)N * 4 * 4, cudaHostAllocDefault));
        cudaEvent_t ev0, ev1, ev2, ev3, ev4;
        CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1)); CK(cudaEventCreate(&ev2));
        CK(cudaEventCreate(&ev3)); CK(cudaEventCreate(&ev4));
        const bool nobatch = getenv("LDSN_NOBATCH") != nullptr;
        bf16 *sn_bx = nullptr, *sn_bx2 = nullptr; float *sn_ffc = nullptr, *sn_fkv = nullptr;
        const int sn_maxM = N * 8;
        CK(cudaMalloc(&sn_bx, (size_t)sn_maxM * LD_I * 2));
        CK(cudaMalloc(&sn_ffc, (size_t)sn_maxM * LD_D * 4));
        CK(cudaMalloc(&sn_bx2, (size_t)sn_maxM * LD_D * 2));
        CK(cudaMalloc(&sn_fkv, (size_t)sn_maxM * 3072 * 4));
        SnEncPtrs *h_ep = nullptr, *d_ep = nullptr; SnSlotPtrs *h_slots = nullptr, *d_slots = nullptr;
        int *h_anc2 = nullptr, *d_anc2 = nullptr, *d_dvtmp = nullptr;
        CK(cudaHostAlloc(&h_ep, (size_t)N * sizeof(SnEncPtrs), cudaHostAllocDefault));
        CK(cudaHostAlloc(&h_slots, (size_t)N * sizeof(SnSlotPtrs), cudaHostAllocDefault));
        CK(cudaHostAlloc(&h_anc2, (size_t)N * 2 * 4, cudaHostAllocDefault));
        CK(cudaMalloc((void**)&d_ep, (size_t)N * sizeof(SnEncPtrs)));
        CK(cudaMalloc((void**)&d_slots, (size_t)N * sizeof(SnSlotPtrs)));
        CK(cudaMalloc(&d_anc2, (size_t)N * 2 * 4));
        CK(cudaMalloc(&d_dvtmp, (size_t)N * 8 * 4));
        for (int s = 0; s < N; s++) {
            SnEncPtrs& e = h_ep[s];
            e.a = CS[s].a_dev; e.feat = CS[s].feat; e.ctx = CS[s].ctxring; e.kr = CS[s].kring; e.vr = CS[s].vring;
            SnSlotPtrs& q = h_slots[s];
            q.seqs = seqsv[s]; q.p0d = p0all + s; q.anc = CS[s].anc_dev; q.dev_tok = CS[s].dev_tok; q.slv = slv[s]; q.margin = CS[s].dev_margin;
        }
        if (!nobatch) {
            CK(cudaMemcpy(d_ep, h_ep, (size_t)N * sizeof(SnEncPtrs), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_slots, h_slots, (size_t)N * sizeof(SnSlotPtrs), cudaMemcpyHostToDevice));
        }
        const char* ehdg = getenv("LDSN_HDG"); const char* ehdci = getenv("LDSN_HDCI");
        const int head_dg = ehdg ? atoi(ehdg) : 64, head_dci = ehdci ? atoi(ehdci) : 1;
        const char* ehmode = getenv("LDSN_HEAD"); const int head_mode = ehmode ? atoi(ehmode) : (g_gemm_d8 ? 3 : 0);
        std::vector<int> done_round(N, -1);
        std::vector<std::array<int, 8>> hist(N);
        for (int s = 0; s < N; s++) hist[s].fill(0);
        while (true) {
            bool any_left = false;
            for (int s = 0; s < N; s++) if ((int)outs[s].size() < genlen_s) any_left = true;
            if (!any_left) break;
            auto rp0 = std::chrono::steady_clock::now();
            if (!nobatch) {
                for (int s = 0; s < N; s++) { h_anc2[s * 2 + 0] = anchor[s]; h_anc2[s * 2 + 1] = ctx[s]; }
                CK(cudaMemcpyAsync(d_anc2, h_anc2, (size_t)N * 2 * 4, cudaMemcpyHostToDevice, cs));
                k_ld_set_anc_multi<<<1, N, 0, cs>>>(d_slots, d_anc2, N);
            } else {
                for (int s = 0; s < N; s++) {
                    h_aa[s * 4 + 0] = anchor[s]; h_aa[s * 4 + 1] = ctx[s];
                    CK(cudaMemcpyAsync(CS[s].anc_dev, h_aa + s * 4, 8, cudaMemcpyHostToDevice, cs));
                }
            }
            if (prof) CK(cudaEventRecord(ev0, cs));
            if (use_batch_draft)
                ld_draftN(CS, N, M, d_bx2, d_h, d_fqkv, d_ob, d_fo, d_gu, d_act, d_hout, d_logits, VT - 1, cs);
            else
                for (int s = 0; s < N; s++) ld_draft(CS[s], M.embed, cs);
            if (prof) CK(cudaEventRecord(ev1, cs));
            if (getenv("LDDBG")) { CK(cudaStreamSynchronize(cs)); fprintf(stderr, "DBG draft ok\n"); }
            if (!nobatch) {
                for (int s = 0; s < N; s++)
                    if (pend_keep[s] > 0) { k_ld_restore_all<<<dim3(8, NLAYERS), 256, 0, cs>>>(slv[s], pend_p0[s], pend_keep[s]); pend_keep[s] = 0; }
                k_ld_save_all_multi<<<dim3(8, NLAYERS, N), 256, 0, cs>>>(d_slots, N);
                k_ld_fill_vt_multi<<<1, N, 0, cs>>>(d_slots, N, VT);
            } else {
                for (int s = 0; s < N; s++) {
                    if (pend_keep[s] > 0) { k_ld_restore_all<<<dim3(8, NLAYERS), 256, 0, cs>>>(slv[s], pend_p0[s], pend_keep[s]); pend_keep[s] = 0; }
                    k_ld_save_all<<<dim3(8, NLAYERS), 256, 0, cs>>>(slv[s], ctx[s]);
                    k_ld_fill_vt<<<1, 1, 0, cs>>>(seqsv[s], p0all + s, CS[s].anc_dev, CS[s].dev_tok, VT);
                }
            }
            if (prof) CK(cudaEventRecord(ev2, cs));
            if (getenv("LDDBG")) { CK(cudaStreamSynchronize(cs)); fprintf(stderr, "DBG state ok\n"); }
            pref_chunkN(M, MS, N, S, invf_full, invf_slide, d_seqp, p0all, d_featp, d_cst, d_cgl, d_kc, d_vc, VT, cs);
            if (getenv("LDDBG")) { CK(cudaStreamSynchronize(cs)); fprintf(stderr, "DBG verify ok\n"); }
            if (prof) CK(cudaEventRecord(ev3, cs));
            int Ttot = N * VT;
            int hm2 = getenv("LDHYBMASK") ? (int)strtol(getenv("LDHYBMASK"), nullptr, 0) : 15;
            if (head_mode == 3 && g_gemm_d8 && Ttot >= 17 && Ttot <= 64) {
                g_gemm_d8(M.head.dq, M.head.ds, VOCAB, HID, (const bf16*)S.px, vlog, Ttot);
            } else if (head_mode == 2) {
                const int tiles = VOCAB / 16;
                k_w4v_p4<4, 4, 4, false, 6, 0, 1, 0><<<tiles, 128, 0, cs>>>((const uint4*)M.head.dq, (const bf16*)M.head.ds,
                    (const uint4*)S.xpkx, vlog, VOCAB, Ttot, tiles, nullptr);
            } else if (head_mode == 1 || (hyb_on() && Ttot == 48 && g_gemm_w4_i8 && (hm2 & 4))) {
                g_gemm_w4_i8(M.head.dq, M.head.ds, VOCAB, HID, (const bf16*)S.px, vlog, Ttot, head_dg, head_dci, 100);
            } else if (hyb_on() && Ttot == 48) {
                const int tiles = VOCAB / 16;
                k_w4v_p4<4, 4, 4, false, 6, 0, 1, 0><<<tiles, 128, 0, cs>>>((const uint4*)M.head.dq, (const bf16*)M.head.ds,
                    (const uint4*)S.xpkx, vlog, VOCAB, Ttot, tiles, nullptr);
            } else mm16(M.head, S.px, vlog, VOCAB, HID, Ttot, cs);
            if (getenv("LDDBG")) { CK(cudaStreamSynchronize(cs)); fprintf(stderr, "DBG head ok\n"); }
            k_argmax_rows<<<(Ttot) * 8, 128, 0, cs>>>(vlog, VOCAB, Ttot, varg);
            if (getenv("LDDBG")) { CK(cudaStreamSynchronize(cs)); fprintf(stderr, "DBG argmax ok\n"); }
            bool allq = !nobatch && getenv("LD_NOENCDEV") == nullptr && Ttot <= maxT;
            for (int s = 0; s < N && allq; s++) if (!CS[s].quant) allq = false;
            if (allq) ld_encode_batch_chunked(d_ep, N, VT, CS, sn_bx, sn_ffc, sn_bx2, sn_fkv, cs);
            else for (int s = 0; s < N; s++) if (CS[s].quant && !getenv("LD_NOENCDEV")) ld_encode_dev(CS[s], VT, cs);
            if (getenv("LDDBG")) { CK(cudaStreamSynchronize(cs)); fprintf(stderr, "DBG enc ok\n"); }
            if (prof) CK(cudaEventRecord(ev4, cs));
            CK(cudaMemcpyAsync(h_av, varg, (size_t)Ttot * 4, cudaMemcpyDeviceToHost, cs));
            if (!nobatch) {
                k_gather_devtok_multi<<<(N * 8 + 255) / 256, 256, 0, cs>>>(d_dvtmp, d_slots, N);
                CK(cudaMemcpyAsync(h_dv, d_dvtmp, (size_t)N * 8 * 4, cudaMemcpyDeviceToHost, cs));
            } else for (int s = 0; s < N; s++)
                CK(cudaMemcpyAsync(h_dv + s * 8, CS[s].dev_tok, 32, cudaMemcpyDeviceToHost, cs));
            CK(cudaStreamSynchronize(cs));
            if (prof) {
                float e1 = 0, e2 = 0, e3 = 0, e4 = 0;
                cudaEventElapsedTime(&e1, ev0, ev1); cudaEventElapsedTime(&e2, ev1, ev2);
                cudaEventElapsedTime(&e3, ev2, ev3); cudaEventElapsedTime(&e4, ev3, ev4);
                t_draft += e1; t_state += e2; t_ver += e3; t_enc += e4;
            }
            int av[256]; int dv[8];
            std::memcpy(av, h_av, (size_t)Ttot * 4);
            for (int s = 0; s < N; s++) {
                std::memcpy(dv, h_dv + s * 8, 32);
                int n_acc = 0;
                while (n_acc < K && av[s * VT + n_acc] == dv[n_acc + 1]) n_acc++;
                hist[s][n_acc]++; acc_tot[s] += n_acc;
                if (getenv("LDDN") && rounds < 4) {
                    printf("R%d s%d acc=%d dv:", rounds, s, n_acc);
                    for (int i = 1; i <= K; i++) printf(" %d", dv[i]);
                    printf(" | av:"); for (int i = 0; i < VT; i++) printf(" %d", av[s * VT + i]); printf("\n");
                }
                for (int i = 1; i <= n_acc; i++) if ((int)outs[s].size() < genlen_s) outs[s].push_back(dv[i]);
                int newlen, next_anchor;
                if (n_acc < K) {
                    int corr = av[s * VT + n_acc];
                    if ((int)outs[s].size() < genlen_s) outs[s].push_back(corr);
                    newlen = ctx[s] + 1 + n_acc; pend_keep[s] = n_acc + 1; pend_p0[s] = ctx[s]; next_anchor = corr;
                } else {
                    int bonus = av[s * VT + K];
                    if ((int)outs[s].size() < genlen_s) outs[s].push_back(bonus);
                    newlen = ctx[s] + 1 + K; next_anchor = bonus;
                }
                if (!CS[s].quant) {
                    ld_encode(CS[s], ctx[s], newlen - ctx[s], cs);
                    CK(cudaStreamSynchronize(cs));
                }
                ctx[s] = newlen; anchor[s] = next_anchor;
                if (done_round[s] < 0 && (int)outs[s].size() >= genlen_s) done_round[s] = rounds;
            }
            rounds++;
        }
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (prof) printf("LDSNTIME per-round ms: draft %.3f state %.3f verify %.3f head+enc %.3f total %.3f rounds=%d\n",
                         t_draft / rounds, t_state / rounds, t_ver / rounds, t_enc / rounds, ms / rounds, rounds);
        double agg = (double)(genlen_s * N) / (ms / 1000.0);
        printf("LDSPECN N=%d K=%d gen=%d in %.1f ms -> %.1f tok/s aggregate (%.2f ms/round) per-slot %.1f tok/s rounds=%d batch_draft=%d\n",
               N, K, genlen_s, ms, agg, ms / rounds, genlen_s / (ms / 1000.0), rounds, use_batch_draft);
        int dmin = rounds, dmax = 0;
        for (int s = 0; s < N; s++) { if (done_round[s] >= 0) { if (done_round[s] < dmin) dmin = done_round[s]; if (done_round[s] > dmax) dmax = done_round[s]; } }
        printf("LDSPECN_DONE finish_round min=%d max=%d (early-finish spread=%d rounds)\n", dmin, dmax, dmax - dmin);
        for (int s = 0; s < N; s++) {
            printf("LDSPECN_STAT s%d acc=%d acc/round=%.2f hist %d %d %d %d %d %d %d %d done=%d\n",
                   s, acc_tot[s], (double)acc_tot[s] / rounds, hist[s][0], hist[s][1], hist[s][2], hist[s][3],
                   hist[s][4], hist[s][5], hist[s][6], hist[s][7], done_round[s]);
        }
        for (int s = 0; s < N; s++) {
            printf("LDSPECN_GEN%d:", s);
            for (int i = 0; i < genlen_s && i < (int)outs[s].size(); i++) printf("%s%d", i ? "," : "", outs[s][i]);
            printf("\n");
        }
        return 0;
    }

    if (getenv("LDSPEC")) {
        int genlen_s = genlen;
        const char* lddir = getenv("LDDIR"); if (!lddir) lddir = "/mnt/nvme/lfm3-lab/lottolabs-dflash";
        SafeTensors ldst; ldst.open(std::string(lddir) + "/model.safetensors");
        LdCtx C{};
        int ldq = getenv("LD_INT4") != nullptr;
        C.hnorm = load_bf16(ldst, "hidden_norm.weight");
        C.gain = load_bf16(ldst, "ctx_gain"); C.maskbuf = load_bf16(ldst, "mask"); C.fnorm = load_bf16(ldst, "norm.weight");
        auto load_w4 = [&](SafeTensors& q, const std::string& b, int N, int K) -> W4 {
            const TensorInfo& tp = q.get(b + ".weight_packed");
            const TensorInfo& ts = q.get(b + ".weight_scale");
            if ((int)(tp.nbytes / 4) != N * (K / 8) || (int)(ts.nbytes / 2) != N * (K / 128)) {
                fprintf(stderr, "w4 size mismatch %s\n", b.c_str()); exit(1);
            }
            std::vector<int32_t> pk((size_t)N * (K / 8));
            std::memcpy(pk.data(), tp.data, tp.nbytes);
            std::vector<uint16_t> sc((size_t)N * (K / 128));
            std::memcpy(sc.data(), ts.data, ts.nbytes);
            return repack_host(pk, sc, N, K);
        };
        auto load_w4_concat_n = [&](SafeTensors& q, const std::vector<std::string>& bs, int K) -> W4 {
            int rows = 0; std::vector<int32_t> pk; std::vector<uint16_t> sc;
            for (auto& b : bs) {
                const TensorInfo& tp = q.get(b + ".weight_packed");
                const TensorInfo& ts = q.get(b + ".weight_scale");
                int N = (int)(ts.nbytes / 2) / (K / 128);
                if ((int)(tp.nbytes / 4) != N * (K / 8) || (int)(ts.nbytes / 2) != N * (K / 128)) { fprintf(stderr, "concat size %s\n", b.c_str()); exit(1); }
                pk.insert(pk.end(), (const int32_t*)tp.data, (const int32_t*)tp.data + (size_t)N * (K / 8));
                sc.insert(sc.end(), (const uint16_t*)ts.data, (const uint16_t*)ts.data + (size_t)N * (K / 128));
                rows += N;
            }
            return repack_host(pk, sc, rows, K);
        };
        auto load_w4_glu = [&](SafeTensors& q, const std::string& b1, const std::string& b3, int N, int K) -> W4 {
            const TensorInfo& p1 = q.get(b1 + ".weight_packed"); const TensorInfo& s1 = q.get(b1 + ".weight_scale");
            const TensorInfo& p3 = q.get(b3 + ".weight_packed"); const TensorInfo& s3 = q.get(b3 + ".weight_scale");
            int W = K / 8, SW = K / 128;
            if ((int)(p1.nbytes / 4) != N * W || (int)(p3.nbytes / 4) != N * W || (int)(s1.nbytes / 2) != N * SW || (int)(s3.nbytes / 2) != N * SW) { fprintf(stderr, "glu size %s\n", b1.c_str()); exit(1); }
            std::vector<int32_t> pk((size_t)2 * N * W); std::vector<uint16_t> sc((size_t)2 * N * SW);
            const int32_t* a = (const int32_t*)p1.data; const int32_t* b = (const int32_t*)p3.data;
            const uint16_t* sa = (const uint16_t*)s1.data; const uint16_t* sb = (const uint16_t*)s3.data;
            for (int blk = 0; blk < N / 8; blk++)
                for (int r = 0; r < 8; r++) {
                    int src = blk * 8 + r, dstg = blk * 16 + r, dstu = blk * 16 + 8 + r;
                    std::memcpy(&pk[(size_t)dstg * W], &a[(size_t)src * W], (size_t)W * 4);
                    std::memcpy(&pk[(size_t)dstu * W], &b[(size_t)src * W], (size_t)W * 4);
                    std::memcpy(&sc[(size_t)dstg * SW], &sa[(size_t)src * SW], (size_t)SW * 2);
                    std::memcpy(&sc[(size_t)dstu * SW], &sb[(size_t)src * SW], (size_t)SW * 2);
                }
            return repack_host(pk, sc, 2 * N, K);
        };
        if (ldq) {
            C.quant = 1;
            SafeTensors qst; qst.open(std::string(lddir) + "/model.int4.safetensors");
            C.fc4 = load_w4(qst, "fc.weight", LD_D, LD_I);
            C.head4 = load_w4(qst, "head", LD_VD, LD_D);
            C.kv3_4 = load_w4_concat_n(qst, {"layers.0.k.weight", "layers.1.k.weight", "layers.2.k.weight",
                                             "layers.0.v.weight", "layers.1.v.weight", "layers.2.v.weight"}, LD_D);
            for (int l = 0; l < 3; l++) {
                char nb[64]; snprintf(nb, sizeof nb, "layers.%d.", l); std::string b(nb);
                C.L[l].n1 = load_bf16(ldst, b + "n1.weight"); C.L[l].n2 = load_bf16(ldst, b + "n2.weight");
                C.L[l].qnorm = load_bf16(ldst, b + "q_norm.weight"); C.L[l].knorm = load_bf16(ldst, b + "k_norm.weight");
                C.L[l].wq4 = load_w4(qst, b + "q.weight", LD_D, LD_D);
                C.L[l].wk4 = load_w4(qst, b + "k.weight", 512, LD_D);
                C.L[l].wv4 = load_w4(qst, b + "v.weight", 512, LD_D);
                C.L[l].wo4 = load_w4(qst, b + "o.weight", LD_D, LD_D);
                C.L[l].wgate4 = load_w4(qst, b + "gate.weight", LD_I, LD_D);
                C.L[l].wup4 = load_w4(qst, b + "up.weight", LD_I, LD_D);
                C.L[l].wdown4 = load_w4(qst, b + "down.weight", LD_D, LD_I);
                C.L[l].wqkv4 = load_w4_concat_n(qst, {b + "q.weight", b + "k.weight", b + "v.weight"}, LD_D);
                C.L[l].w13gu4 = load_w4_glu(qst, b + "gate.weight", b + "up.weight", LD_I, LD_D);
            }
        } else {
            C.fc = load_bf16(ldst, "fc.weight");
            for (int l = 0; l < 3; l++) {
                char nb[64]; snprintf(nb, sizeof nb, "layers.%d.", l); std::string b(nb);
                C.L[l].n1 = load_bf16(ldst, b + "n1.weight"); C.L[l].n2 = load_bf16(ldst, b + "n2.weight");
                C.L[l].qnorm = load_bf16(ldst, b + "q_norm.weight"); C.L[l].knorm = load_bf16(ldst, b + "k_norm.weight");
                C.L[l].wq = load_bf16(ldst, b + "q.weight"); C.L[l].wk = load_bf16(ldst, b + "k.weight");
                C.L[l].wv = load_bf16(ldst, b + "v.weight"); C.L[l].wo = load_bf16(ldst, b + "o.weight");
                C.L[l].wgate = load_bf16(ldst, b + "gate.weight"); C.L[l].wup = load_bf16(ldst, b + "up.weight");
                C.L[l].wdown = load_bf16(ldst, b + "down.weight");
            }
        }
        std::vector<int> vocab;
        { std::string jp = std::string(lddir) + "/draft_vocab.json"; FILE* jf = fopen(jp.c_str(), "rb");
          if (!jf) { fprintf(stderr, "cannot open %s\n", jp.c_str()); return 1; }
          std::string js; char buf[1 << 16]; size_t rd;
          while ((rd = fread(buf, 1, sizeof buf, jf)) > 0) js.append(buf, rd);
          fclose(jf);
          long cur = -1;
          for (char c : js) {
              if (c >= '0' && c <= '9') { if (cur < 0) cur = 0; cur = cur * 10 + (c - '0'); }
              else if (cur >= 0) { vocab.push_back((int)cur); cur = -1; }
          }
          if (cur >= 0) vocab.push_back((int)cur);
        }
        if ((int)vocab.size() != LD_VD) { fprintf(stderr, "draft_vocab: %zu ids (65536 expected)\n", vocab.size()); return 1; }
        CK(cudaMalloc(&C.vocab, vocab.size() * 4));
        CK(cudaMemcpy(C.vocab, vocab.data(), vocab.size() * 4, cudaMemcpyHostToDevice));
        if (!ldq) { CK(cudaMalloc(&C.head, (size_t)LD_VD * LD_D * 2)); k_ld_gather_head<<<LD_VD, 256>>>(M.embed, C.vocab, C.head, LD_VD); }
        ld_alloc(C);
        int* h_aa = nullptr; int* h_dv = nullptr; int* h_av = nullptr;
        CK(cudaHostAlloc(&h_aa, 16, cudaHostAllocDefault));
        CK(cudaHostAlloc(&h_dv, 32, cudaHostAllocDefault));
        CK(cudaHostAlloc(&h_av, 32, cudaHostAllocDefault));
        if (getenv("LD_GEMV16")) g_gemv16 = 1;
        if (getenv("LDDUMP")) CK(cudaMalloc(&g_ldcap, (size_t)3 * 8 * LD_D * 4));
        CK(cudaMalloc(&g_gflog, (size_t)NLAYERS * 16 * HID * 2));
        CK(cudaMalloc(&g_bakK, (size_t)NLAYERS * 16 * 512 * 2));
        CK(cudaMalloc(&g_bakV, (size_t)NLAYERS * 16 * 512 * 2));
        CK(cudaMalloc(&g_bakC, (size_t)NLAYERS * HID * 6 * 2));
        {
            std::vector<LdSaveLay> hsl(NLAYERS);
            for (int l = 0; l < NLAYERS; l++) {
                Layer& L = M.L[l];
                hsl[l].kind = L.kind; hsl[l].S = L.maxseq; hsl[l].gflog = g_gflog + (size_t)l * 16 * HID;
                if (L.kind == 0) { hsl[l].state = L.conv_state; hsl[l].kc = nullptr; hsl[l].vc = nullptr;
                    hsl[l].bk = g_bakC + (size_t)l * HID * 6; hsl[l].bv = nullptr; }
                else { hsl[l].state = nullptr; hsl[l].kc = L.kc; hsl[l].vc = L.vc;
                    hsl[l].bk = g_bakK + (size_t)l * 16 * 512; hsl[l].bv = g_bakV + (size_t)l * 16 * 512; }
            }
            CK(cudaMalloc(&g_ld_savelay, sizeof(LdSaveLay) * NLAYERS));
            CK(cudaMemcpy(g_ld_savelay, hsl.data(), sizeof(LdSaveLay) * NLAYERS, cudaMemcpyHostToDevice));
        }
        int P = (int)ids.size();
        if (P + genlen_s + 8 > 8192) {
            fprintf(stderr, "LDSPEC error: P=%d gen=%d exceeds KV maxseq 8192 (P+gen+8 <= 8192 required)\n", P, genlen_s);
            return 1;
        }
        int maxctx = P + genlen + 32; if (maxctx < 64) maxctx = 64;
        g_feat_q8 = 0;
        if (const char* fq = getenv("FEAT_Q8")) g_feat_q8 = atoi(fq) != 0;
        if (g_feat_q8) { int one = 1; CK(cudaMemcpyToSymbol(d_feat_q8, &one, sizeof(int))); }
        {
            const size_t feat_row_bytes = g_feat_q8 ? (size_t)FEAT_Q8_ROW : (size_t)HID * 2;
            CK(cudaMalloc(&g_feat, (size_t)maxctx * 3 * feat_row_bytes));
            if (g_feat_q8) CK(cudaMemset(g_feat, 0, (size_t)maxctx * 3 * feat_row_bytes));
        }
        C.feat = g_feat;
        int* seqs = nullptr; CK(cudaMalloc(&seqs, (size_t)(maxctx + 32) * 4));
        CK(cudaMemset(seqs, 0, (size_t)(maxctx + 32) * 4));
        float* vlog = nullptr; int* varg = nullptr;
        CK(cudaMalloc(&vlog, (size_t)16 * VOCAB * 4)); CK(cudaMalloc(&varg, 64));
        CK(cudaMemcpy(seqs, ids.data(), (size_t)P * 4, cudaMemcpyHostToDevice));
        g_tap_n = 3; g_dfl_taps[0] = 3; g_dfl_taps[1] = 13; g_dfl_taps[2] = 999; g_ld_post23 = 1; g_tap_on = 1;
        pref_prompt(M, S, invf_full, invf_slide, seqs, P, 0);
        CK(cudaDeviceSynchronize());
        int CH = g_pref_ch; int lastp0 = ((P - 1) / CH) * CH; int lastT = P - lastp0;
        gemv_call(M.head, S.px + (size_t)(lastT - 1) * HID, vlog, VOCAB, HID, 0);
        k_argmax_rows<<<1 * 8, 128>>>(vlog, VOCAB, 1, varg);
        CK(cudaDeviceSynchronize());
        int tok0 = 0; CK(cudaMemcpy(&tok0, varg, 4, cudaMemcpyDeviceToHost));
        ld_encode(C, 0, P, 0);
        CK(cudaDeviceSynchronize());
        std::vector<int> out; out.push_back(tok0);
        int ctx_len = P, anchor = tok0;
        int rounds = 0, acc_tot = 0;
        auto t0 = std::chrono::steady_clock::now();
        int prof = getenv("LDTIME") != nullptr;
        double t_draft = 0, t_ver = 0, t_enc = 0, t_save = 0, t_pref = 0, t_head2 = 0, t_rest = 0;
        double h_h2d = 0, h_gl = 0, h_d2h = 0, h_sync = 0;
        int K = 4; bool adapt = true;
        if (getenv("LDK")) { K = atoi(getenv("LDK")); if (K < 1) K = 1; if (K > 7) K = 7; adapt = false; }
        if (getenv("LDADAPT")) adapt = atoi(getenv("LDADAPT")) != 0;
        int KMIN = 4, KMAX = 6;
        if (getenv("LDKMIN")) KMIN = atoi(getenv("LDKMIN"));
        if (getenv("LDKMAX")) KMAX = atoi(getenv("LDKMAX"));
        if (KMIN < 1) KMIN = 1;
        if (KMAX > 7) KMAX = 7;
        if (KMIN > KMAX) KMIN = KMAX;
        if (adapt) {
            if (getenv("LDK0")) K = atoi(getenv("LDK0"));
            else K = 6;  // default adaptive probe starts at KMAX=6
        }
        if (!adapt) { KMIN = K; KMAX = K; }
        else if (K < KMIN || K > KMAX) { K = (K < KMIN) ? KMIN : KMAX; }
        int VT = K + 1;
        int hi_streak = 0, lo_streak = 0;
        int apol = getenv("LDAPOL") ? atoi(getenv("LDAPOL")) : 2;  // default: windowed low-accept drop policy
        int hi_th = getenv("LD_HI") ? atoi(getenv("LD_HI")) : 2;
        int lo_th = getenv("LD_LO") ? atoi(getenv("LD_LO")) : 3;
        int hi_near = getenv("LD_HI_NEAR") ? atoi(getenv("LD_HI_NEAR")) : 0;
        int lo_near = getenv("LD_LO_NEAR") ? atoi(getenv("LD_LO_NEAR")) : 0;
        double ev_alpha = getenv("LD_ALPHA") ? atof(getenv("LD_ALPHA")) : 0.2;
        double ev_c0 = getenv("LD_C0") ? atof(getenv("LD_C0")) : 2.25;
        double ev_c1 = getenv("LD_C1") ? atof(getenv("LD_C1")) : 0.01;
        double ev_hyst = getenv("LD_HYST") ? atof(getenv("LD_HYST")) : 0.0;
        int ev_dwell = getenv("LD_DWELL") ? atoi(getenv("LD_DWELL")) : 0;
        int last_kchg = -100000;
        double q_surv[8];
        for (int j = 0; j < 8; j++) q_surv[j] = pow(0.5, (double)j);
        int win_n = getenv("LD_WIN") ? atoi(getenv("LD_WIN")) : 12;
        if (win_n < 1) win_n = 1; if (win_n > 64) win_n = 64;
        double lo_mean = getenv("LD_LO_MEAN") ? atof(getenv("LD_LO_MEAN")) : 1.0;
        int drop_max = getenv("LD_DROP_MAX") ? atoi(getenv("LD_DROP_MAX")) : 2;
        int hi_win = getenv("LD_HI_WIN") ? atoi(getenv("LD_HI_WIN")) : 8;
        if (hi_win < 1) hi_win = 1; if (hi_win > 64) hi_win = 64;
        int hi_cnt_th = getenv("LD_HI_CNT") ? atoi(getenv("LD_HI_CNT")) : 2;
        int hi_ge = getenv("LD_HI_GE") ? atoi(getenv("LD_HI_GE")) : 1;
        int win_buf[64]; for (int j = 0; j < 64; j++) win_buf[j] = 0;
        int win_pos = 0, win_cnt = 0;
        if (getenv("LD_PPROF")) {
            for (int i = 0; i < 32768; i++) cudaEventCreate(&g_pev[i]);
            g_pn = 0; g_pprof = 1;
            { int p0v = ctx_len; CK(cudaMemcpy(g_p0d, &p0v, 4, cudaMemcpyHostToDevice)); }
            auto tb = std::chrono::steady_clock::now();
            pref_chunk(M, S, invf_full, invf_slide, seqs, g_p0d, VT, 0);
            CK(cudaStreamSynchronize(0));
            double pre_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb).count();
            g_pprof = 0;
            struct PS { const char* n; double sum; int cnt; } ps[16]; int ns = 0;
            for (int i = 0; i < g_pn; i++) {
                float el = 0; cudaEventElapsedTime(&el, g_pev[2 * i], g_pev[2 * i + 1]);
                int j = 0; while (j < ns && strcmp(ps[j].n, g_plbl[i]) != 0) j++;
                if (j == ns) { ps[ns].n = g_plbl[i]; ps[ns].sum = 0; ps[ns].cnt = 0; ns++; }
                ps[j].sum += el; ps[j].cnt++;
            }
            for (int i = 0; i < ns; i++) for (int j = i + 1; j < ns; j++) if (ps[j].sum > ps[i].sum) { auto t2 = ps[i]; ps[i] = ps[j]; ps[j] = t2; }
            printf("LDPPROF VT=%d total %.3f ms, %d stages\n", VT, pre_ms, g_pn);
            for (int i = 0; i < ns; i++)
                printf("  %-14s n=%4d sum %8.3f ms  avg %7.2f us\n", ps[i].n, ps[i].cnt, ps[i].sum, ps[i].sum * 1000.0 / ps[i].cnt);
            return 0;
        }
        if (getenv("LDGBENCH")) {
            auto tm = [&](auto fn) {
                for (int i = 0; i < 20; i++) fn();
                CK(cudaDeviceSynchronize());
                cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
                cudaEventRecord(a);
                for (int i = 0; i < 200; i++) fn();
                cudaEventRecord(b); CK(cudaEventSynchronize(b));
                float ms; cudaEventElapsedTime(&ms, a, b); cudaEventDestroy(a); cudaEventDestroy(b);
                return ms * 1000.0 / 200.0;
            };
            auto chk = [&](const char* nm, int n, int k, const W4& w, const void* x, float* y) {
                CK(cudaMemset(y, 0, (size_t)8 * n * 4));
                g_gemv_s(w.dq, w.ds, n, k, x, y, 8, 0);
                CK(cudaDeviceSynchronize());
                std::vector<float> ref((size_t)8 * n);
                CK(cudaMemcpy(ref.data(), y, (size_t)8 * n * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemset(y, 0, (size_t)8 * n * 4));
                float tc;
                if (k == LD_D) tc = tm([&]{ k_ld_gemv4<4, 4, 1><<<n / 16, 128, 0, 0>>>((const uint4*)w.dq, (const bf16*)w.ds, (const bf16*)x, k, y, n, 8); });
                else tc = tm([&]{ k_ld_gemv4<4, 12, 1><<<n / 16, 128, 0, 0>>>((const uint4*)w.dq, (const bf16*)w.ds, (const bf16*)x, k, y, n, 8); });
                CK(cudaDeviceSynchronize());
                std::vector<float> got((size_t)8 * n);
                CK(cudaMemcpy(got.data(), y, (size_t)8 * n * 4, cudaMemcpyDeviceToHost));
                int nd = 0; for (size_t i = 0; i < ref.size(); i++) if (ref[i] != got[i]) nd++;
                float tl = tm([&]{ g_gemv_s(w.dq, w.ds, n, k, x, y, 8, 0); });
                printf("LDGBENCH %-6s n=%5d k=%4d lib %.2f us  custom %.2f us  ndiff=%d\n", nm, n, k, tl, tc, nd);
            };
            LdLayer& L0 = C.L[0];
            if (C.quant) {
                chk("qkv", 3072, LD_D, L0.wqkv4, C.b_x2, C.f_qkv);
                chk("gate", LD_I, LD_D, L0.wgate4, C.b_x2, C.f_g);
                chk("up", LD_I, LD_D, L0.wup4, C.b_x2, C.f_u);
                chk("wo", LD_D, LD_D, L0.wo4, C.b_x2, C.f_o);
                chk("down", LD_D, LD_I, L0.wdown4, C.b_act, C.f_o);
                chk("head", LD_VD, LD_D, C.head4, C.b_x2, C.f_logits);
            }
            return 0;
        }
        if (getenv("LDATTEST")) {
            std::vector<float> qv((size_t)8 * 3072);
            uint32_t stt = 12345u;
            auto rndf = [&]() { stt = stt * 1664525u + 1013904223u; return ((int)(stt >> 9) % 2001 - 1000) / 300.f; };
            for (auto& x : qv) x = rndf();
            CK(cudaMemcpy(C.f_qkv, qv.data(), qv.size() * 4, cudaMemcpyHostToDevice));
            std::vector<uint16_t> rk((size_t)3 * LD_WIN * 512), rv((size_t)3 * LD_WIN * 512);
            for (size_t i = 0; i < rk.size(); i++) { float v = rndf(); uint32_t u = *reinterpret_cast<uint32_t*>(&v); rk[i] = (uint16_t)(u >> 16); }
            for (size_t i = 0; i < rv.size(); i++) { float v = rndf(); uint32_t u = *reinterpret_cast<uint32_t*>(&v); rv[i] = (uint16_t)(u >> 16); }
            CK(cudaMemcpy(C.kring, rk.data(), rk.size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(C.vring, rv.data(), rv.size() * 2, cudaMemcpyHostToDevice));
            std::vector<uint16_t> ob1((size_t)8 * LD_D), ob2((size_t)8 * LD_D);
            int ctxs[] = {0, 1, 7, 31, 32, 33, 63, 64, 65, 127, 128, 129, 191, 255, 256, 512, 1000, 2047, 2048};
            auto tm = [&](auto fn) {
                for (int i = 0; i < 10; i++) fn();
                CK(cudaDeviceSynchronize());
                cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
                cudaEventRecord(a);
                for (int i = 0; i < 100; i++) fn();
                cudaEventRecord(b); CK(cudaEventSynchronize(b));
                float ms; cudaEventElapsedTime(&ms, a, b); cudaEventDestroy(a); cudaEventDestroy(b);
                return ms * 1000.0 / 100.0;
            };
            for (int ctx : ctxs) {
                int av = ctx; CK(cudaMemcpy(C.a_dev, &av, 4, cudaMemcpyHostToDevice));
                CK(cudaMemset(C.ob, 0, (size_t)8 * LD_D * 2));
                k_ld_attn2_ref<<<16, 256, 0, 0>>>(C.f_qkv, C.L[0].qnorm, C.L[0].knorm, g_ld_invf, C.a_dev, C.kring, C.vring, 8, C.ob);
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(ob1.data(), C.ob, ob1.size() * 2, cudaMemcpyDeviceToHost));
                float tr = tm([&]{ k_ld_attn2_ref<<<16, 256, 0, 0>>>(C.f_qkv, C.L[0].qnorm, C.L[0].knorm, g_ld_invf, C.a_dev, C.kring, C.vring, 8, C.ob); });
                printf("LDATTEST ctx=%4d ref %.2f", ctx, tr);
                for (int rpb : {8, 4, 42, 43, 2}) {
                    CK(cudaMemset(C.hout, 0, (size_t)8 * LD_D * 2));
                    if (rpb == 8) k_ld_attn2s<8,8><<<16, 256, 0, 0>>>(C.f_qkv, C.L[0].qnorm, C.L[0].knorm, g_ld_invf, C.a_dev, C.kring, C.vring, 8, C.hout);
                    else if (rpb == 4) k_ld_attn2s<4,4><<<32, 128, 0, 0>>>(C.f_qkv, C.L[0].qnorm, C.L[0].knorm, g_ld_invf, C.a_dev, C.kring, C.vring, 8, C.hout);
                    else if (rpb == 42) k_ld_attn2s<4,8><<<32, 256, 0, 0>>>(C.f_qkv, C.L[0].qnorm, C.L[0].knorm, g_ld_invf, C.a_dev, C.kring, C.vring, 8, C.hout);
                    else if (rpb == 43) k_ld_attn2s<4,16><<<32, 512, 0, 0>>>(C.f_qkv, C.L[0].qnorm, C.L[0].knorm, g_ld_invf, C.a_dev, C.kring, C.vring, 8, C.hout);
                    else k_ld_attn2s<2,2><<<64, 64, 0, 0>>>(C.f_qkv, C.L[0].qnorm, C.L[0].knorm, g_ld_invf, C.a_dev, C.kring, C.vring, 8, C.hout);
                    CK(cudaDeviceSynchronize());
                    CK(cudaMemcpy(ob2.data(), C.hout, ob2.size() * 2, cudaMemcpyDeviceToHost));
                    int nd = 0, first = -1;
                    for (size_t i = 0; i < ob1.size(); i++) if (ob1[i] != ob2[i]) { if (first < 0) first = (int)i; nd++; }
                    float tv;
                    if (rpb == 8) tv = tm([&]{ k_ld_attn2s<8,8><<<16, 256, 0, 0>>>(C.f_qkv, C.L[0].qnorm, C.L[0].knorm, g_ld_invf, C.a_dev, C.kring, C.vring, 8, C.hout); });
                    else if (rpb == 4) tv = tm([&]{ k_ld_attn2s<4,4><<<32, 128, 0, 0>>>(C.f_qkv, C.L[0].qnorm, C.L[0].knorm, g_ld_invf, C.a_dev, C.kring, C.vring, 8, C.hout); });
                    else if (rpb == 42) tv = tm([&]{ k_ld_attn2s<4,8><<<32, 256, 0, 0>>>(C.f_qkv, C.L[0].qnorm, C.L[0].knorm, g_ld_invf, C.a_dev, C.kring, C.vring, 8, C.hout); });
                    else if (rpb == 43) tv = tm([&]{ k_ld_attn2s<4,16><<<32, 512, 0, 0>>>(C.f_qkv, C.L[0].qnorm, C.L[0].knorm, g_ld_invf, C.a_dev, C.kring, C.vring, 8, C.hout); });
                    else tv = tm([&]{ k_ld_attn2s<2,2><<<64, 64, 0, 0>>>(C.f_qkv, C.L[0].qnorm, C.L[0].knorm, g_ld_invf, C.a_dev, C.kring, C.vring, 8, C.hout); });
                    printf(" | rpb%d nd=%d %.2f", rpb, nd, tv);
                }
                printf("\n");
            }
            return 0;
        }
        if (getenv("LDGBENCH2")) {
            auto tm = [&](auto fn) {
                for (int i = 0; i < 20; i++) fn();
                CK(cudaDeviceSynchronize());
                cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
                cudaEventRecord(a);
                for (int i = 0; i < 200; i++) fn();
                cudaEventRecord(b); CK(cudaEventSynchronize(b));
                float ms; cudaEventElapsedTime(&ms, a, b); cudaEventDestroy(a); cudaEventDestroy(b);
                return ms * 1000.0 / 200.0;
            };
            auto fill_rnd = [&](void* d, size_t n) {
                std::vector<uint16_t> h(n);
                uint32_t stt = 777u;
                for (auto& x : h) { stt = stt * 1664525u + 1013904223u; float v = ((int)(stt >> 9) % 2001 - 1000) / 333.f; uint32_t u = *reinterpret_cast<uint32_t*>(&v); x = (uint16_t)(u >> 16); }
                CK(cudaMemcpy(d, h.data(), n * 2, cudaMemcpyHostToDevice));
            };
            fill_rnd(C.b_x2, (size_t)8 * LD_D);
            fill_rnd(C.b_act, (size_t)8 * LD_I);
            LdLayer& L0 = C.L[0];
            auto chk_shape = [&](const char* nm, const W4& w, int n, int k, const void* x, float* y, bool is_down) {
                CK(cudaMemset(y, 0, (size_t)8 * n * 4));
                g_gemv_s(w.dq, w.ds, n, k, x, y, 8, 0);
                CK(cudaDeviceSynchronize());
                std::vector<float> ref((size_t)8 * n);
                CK(cudaMemcpy(ref.data(), y, ref.size() * 4, cudaMemcpyDeviceToHost));
                auto launch = [&](int pt, int minb) {
                    int tiles = n / 16;
                    if (is_down) {
                        if (pt == 1) k_ld_gemv4<4,12,1,0,1><<<tiles,128,0,0>>>((const uint4*)w.dq,(const bf16*)w.ds,(const bf16*)x,k,y,n,8);
                        else if (pt == 2) k_ld_gemv4<4,12,2,0,2><<<tiles/2,256,0,0>>>((const uint4*)w.dq,(const bf16*)w.ds,(const bf16*)x,k,y,n,8);
                        else k_ld_gemv4<4,12,1,0,4><<<tiles/4,512,0,0>>>((const uint4*)w.dq,(const bf16*)w.ds,(const bf16*)x,k,y,n,8);
                    } else if (minb == 8) {
                        if (pt == 1) k_ld_gemv4<4,4,8,0,1><<<tiles,128,0,0>>>((const uint4*)w.dq,(const bf16*)w.ds,(const bf16*)x,k,y,n,8);
                        else if (pt == 2) k_ld_gemv4<4,4,4,0,2><<<tiles/2,256,0,0>>>((const uint4*)w.dq,(const bf16*)w.ds,(const bf16*)x,k,y,n,8);
                        else if (pt == 4) k_ld_gemv4<4,4,2,0,4><<<tiles/4,512,0,0>>>((const uint4*)w.dq,(const bf16*)w.ds,(const bf16*)x,k,y,n,8);
                        else k_ld_gemv4<4,4,1,0,8><<<tiles/8,1024,0,0>>>((const uint4*)w.dq,(const bf16*)w.ds,(const bf16*)x,k,y,n,8);
                    } else {
                        if (pt == 1) k_ld_gemv4<4,4,1,0,1><<<tiles,128,0,0>>>((const uint4*)w.dq,(const bf16*)w.ds,(const bf16*)x,k,y,n,8);
                        else if (pt == 2) k_ld_gemv4<4,4,1,0,2><<<tiles/2,256,0,0>>>((const uint4*)w.dq,(const bf16*)w.ds,(const bf16*)x,k,y,n,8);
                        else k_ld_gemv4<4,4,1,0,4><<<tiles/4,512,0,0>>>((const uint4*)w.dq,(const bf16*)w.ds,(const bf16*)x,k,y,n,8);
                    }
                };
                auto run = [&](int pt, int minb) {
                    CK(cudaMemset(y, 0, (size_t)8 * n * 4));
                    launch(pt, minb);
                    CK(cudaDeviceSynchronize());
                    std::vector<float> got((size_t)8 * n);
                    CK(cudaMemcpy(got.data(), y, got.size() * 4, cudaMemcpyDeviceToHost));
                    int nd = 0; for (size_t i = 0; i < ref.size(); i++) if (ref[i] != got[i]) nd++;
                    return nd;
                };
                int pts[4] = {1, 2, 4, 8};
                for (int mi = 0; mi < (is_down ? 1 : 2); mi++) {
                    int mb = is_down ? 1 : (mi == 0 ? 1 : 8);
                    for (int pi = 0; pi < 3; pi++) {
                        int pt = pts[pi];
                        int nd = run(pt, mb);
                        float tc = tm([&]{ launch(pt, mb); });
                        printf("LDGBENCH2 %-5s n=%5d k=%4d minb=%d pt=%d  %.2f us  ndiff=%d\n", nm, n, k, mb, pt, tc, nd);
                    }
                }
            };
            chk_shape("qkv", L0.wqkv4, 3072, LD_D, C.b_x2, C.f_qkv, false);
            chk_shape("wo", L0.wo4, LD_D, LD_D, C.b_x2, C.f_o, false);
            chk_shape("down", L0.wdown4, LD_D, LD_I, C.b_act, C.f_o, true);
            chk_shape("head", C.head4, LD_VD, LD_D, C.b_x2, C.f_logits, false);
            // interleaved GLU vs current two-kernel gate+up_glu chain (and vs lib gate/up + k_ld_glu)
            {
                bf16* act_ref = nullptr; CK(cudaMalloc(&act_ref, (size_t)8 * LD_I * 2));
                CK(cudaMemset(act_ref, 0, (size_t)8 * LD_I * 2));
                g_gemv_s(L0.wgate4.dq, L0.wgate4.ds, LD_I, LD_D, C.b_x2, C.f_g, 8, 0);
                g_gemv_s(L0.wup4.dq, L0.wup4.ds, LD_I, LD_D, C.b_x2, C.f_u, 8, 0);
                k_ld_glu<<<dim3(24, 8), 256, 0, 0>>>(C.f_g, C.f_u, act_ref);
                CK(cudaDeviceSynchronize());
                std::vector<uint16_t> ref((size_t)8 * LD_I);
                CK(cudaMemcpy(ref.data(), act_ref, ref.size() * 2, cudaMemcpyDeviceToHost));
                auto launchi = [&](int pt) {
                    int tiles = LD_I / 8;
                    if (pt == 1) k_ld_gemv4i<4,4,8,1><<<tiles,128,0,0>>>((const uint4*)L0.w13gu4.dq,(const bf16*)L0.w13gu4.ds,C.b_x2,LD_D,C.b_act,LD_I,8);
                    else if (pt == 2) k_ld_gemv4i<4,4,4,2><<<tiles/2,256,0,0>>>((const uint4*)L0.w13gu4.dq,(const bf16*)L0.w13gu4.ds,C.b_x2,LD_D,C.b_act,LD_I,8);
                    else if (pt == 4) k_ld_gemv4i<4,4,2,4><<<tiles/4,512,0,0>>>((const uint4*)L0.w13gu4.dq,(const bf16*)L0.w13gu4.ds,C.b_x2,LD_D,C.b_act,LD_I,8);
                    else k_ld_gemv4i<4,4,1,8><<<tiles/8,1024,0,0>>>((const uint4*)L0.w13gu4.dq,(const bf16*)L0.w13gu4.ds,C.b_x2,LD_D,C.b_act,LD_I,8);
                };
                auto runi = [&](int pt) {
                    CK(cudaMemset(C.b_act, 0, (size_t)8 * LD_I * 2));
                    launchi(pt);
                    CK(cudaDeviceSynchronize());
                    std::vector<uint16_t> got((size_t)8 * LD_I);
                    CK(cudaMemcpy(got.data(), C.b_act, got.size() * 2, cudaMemcpyDeviceToHost));
                    int nd = 0; for (size_t i = 0; i < ref.size(); i++) if (ref[i] != got[i]) nd++;
                    return nd;
                };
                for (int pt : {1, 2, 4, 8}) {
                    int nd = runi(pt);
                    float tc = tm([&]{ launchi(pt); });
                    printf("LDGBENCH2 inter n=%d k=%4d pt=%d  %.2f us  ndiff=%d\n", 2 * LD_I, LD_D, pt, tc, nd);
                }
                float t2 = tm([&]{
                    k_ld_gemv4<4,4,8,0,1><<<LD_I/16,128,0,0>>>((const uint4*)L0.wgate4.dq,(const bf16*)L0.wgate4.ds,C.b_x2,LD_D,C.f_g,LD_I,8);
                    k_ld_gemv4<4,4,8,1,1><<<LD_I/16,128,0,0>>>((const uint4*)L0.wup4.dq,(const bf16*)L0.wup4.ds,C.b_x2,LD_D,C.f_u,LD_I,8,C.f_g,C.b_act);
                });
                printf("LDGBENCH2 chain gate+up_glu 2 launches: %.2f us\n", t2);
                CK(cudaFree(act_ref));
            }
            return 0;
        }
        if (getenv("LDTBENCH")) {
            int av = ctx_len + 128, anv = anchor;
            CK(cudaMemcpy(C.a_dev, &av, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(C.anc_dev, &anv, 4, cudaMemcpyHostToDevice));
            auto tm = [&](auto fn) {
                for (int i = 0; i < 20; i++) fn();
                CK(cudaDeviceSynchronize());
                cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
                cudaEventRecord(a);
                for (int i = 0; i < 200; i++) fn();
                cudaEventRecord(b); CK(cudaEventSynchronize(b));
                float ms; cudaEventElapsedTime(&ms, a, b); cudaEventDestroy(a); cudaEventDestroy(b);
                return ms * 1000.0 / 200.0;
            };
            float ti = tm([&]{ k_ld_init_rmsw<<<8, 256, 0, 0>>>(M.embed, C.anc_dev, C.gain, C.ctxring, C.a_dev, C.maskbuf, C.L[0].n1, C.h, C.b_x2); });
            float ta = tm([&]{ k_ld_addrmsw<<<8, 256, 0, 0>>>(C.h, C.f_o, C.L[0].n2, C.b_x2); });
            float tg = tm([&]{ k_ld_argmax<<<8, 1024, 0, 0>>>(C.f_logits, LD_VD, C.dev_tok, C.vocab, C.dev_margin); });
            float tn = tm([&]{ k_ld_attn2s<4,8><<<32, 256, 0, 0>>>(C.f_qkv, C.L[0].qnorm, C.L[0].knorm, g_ld_invf, C.a_dev, C.kring, C.vring, 8, C.ob); });
            float tr = tm([&]{ k_ld_attn2_ref<<<16, 256, 0, 0>>>(C.f_qkv, C.L[0].qnorm, C.L[0].knorm, g_ld_invf, C.a_dev, C.kring, C.vring, 8, C.ob); });
            float ta2 = tm([&]{ k_ld_addrmsw_p<2><<<4, 512, 0, 0>>>(C.h, C.f_o, C.L[0].n2, C.b_x2); });
            float ta4 = tm([&]{ k_ld_addrmsw_p<4><<<2, 1024, 0, 0>>>(C.h, C.f_o, C.L[0].n2, C.b_x2); });
            printf("LDTBENCH init %.2f addrmsw %.2f p2 %.2f p4 %.2f argmax %.2f attn128 %.2f ref %.2f us\n", ti, ta, ta2, ta4, tg, tn, tr);
            return 0;
        }
        if (getenv("LDABENCH")) {
            int dctx = 0; if (getenv("LDABENCH_CTX")) dctx = atoi(getenv("LDABENCH_CTX"));
            CK(cudaMemset(C.ctxring, 0, (size_t)LD_WIN * LD_D * 2));
            CK(cudaMemset(C.kring, 0, (size_t)3 * LD_WIN * 512 * 2));
            CK(cudaMemset(C.vring, 0, (size_t)3 * LD_WIN * 512 * 2));
            CK(cudaMemset(C.f_qkv, 0, (size_t)16 * 3072 * 4));
            int av = ctx_len + dctx; CK(cudaMemcpy(C.a_dev, &av, 4, cudaMemcpyHostToDevice));
            cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
            for (int r = 0; r < 10; r++) k_ld_attn2s<4,8><<<32, 256, 0, 0>>>(C.f_qkv, C.L[0].qnorm, C.L[0].knorm, g_ld_invf, C.a_dev, C.kring, C.vring, 8, C.ob);
            CK(cudaDeviceSynchronize());
            cudaEventRecord(a);
            for (int r = 0; r < 200; r++) k_ld_attn2s<4,8><<<32, 256, 0, 0>>>(C.f_qkv, C.L[0].qnorm, C.L[0].knorm, g_ld_invf, C.a_dev, C.kring, C.vring, 8, C.ob);
            cudaEventRecord(b); CK(cudaEventSynchronize(b));
            float ms; cudaEventElapsedTime(&ms, a, b);
            printf("LDABENCH attn2 ctx=%d: %.2f us/launch\n", dctx, ms * 1000.0 / 200);
            return 0;
        }
        if (getenv("LDDPROF")) {
            int dctx = 0; if (getenv("LDDPROF_CTX")) dctx = atoi(getenv("LDDPROF_CTX"));
            CK(cudaMemset(C.ctxring, 0, (size_t)LD_WIN * LD_D * 2));
            CK(cudaMemset(C.kring, 0, (size_t)3 * LD_WIN * 512 * 2));
            CK(cudaMemset(C.vring, 0, (size_t)3 * LD_WIN * 512 * 2));
            for (int i = 0; i < 128; i++) cudaEventCreate(&g_ldpev[i]);
            int av = ctx_len + dctx, anv = anchor;
            CK(cudaMemcpy(C.a_dev, &av, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(C.anc_dev, &anv, 4, cudaMemcpyHostToDevice));
            for (int r = 0; r < 4; r++) ld_draft(C, M.embed, 0);
            CK(cudaDeviceSynchronize());
            enum { LDREP = 30, LDSMAX = 64 };
            double ssum[LDSMAX]; int scnt[LDSMAX];
            for (int i = 0; i < LDSMAX; i++) { ssum[i] = 0; scnt[i] = 0; }
            const char* lbl[LDSMAX]; int nst = 0;
            for (int r = 0; r < LDREP; r++) {
                g_ldpn = 0; g_ldprof = 1;
                ld_draft(C, M.embed, 0);
                g_ldprof = 0;
                CK(cudaDeviceSynchronize());
                if (r == 0) { nst = g_ldpn; for (int i = 0; i < nst; i++) lbl[i] = g_ldplbl[i]; }
                for (int i = 0; i + 1 < g_ldpn && i < LDSMAX; i++) {
                    float el = 0; cudaEventElapsedTime(&el, g_ldpev[i], g_ldpev[i + 1]);
                    ssum[i] += el; scnt[i]++;
                }
            }
            double tots = 0;
            printf("LDDPROF ctx=%d (a=%d) ungraphed, %d reps, stages=%d\n", dctx, av, LDREP, nst - 1);
            for (int i = 0; i + 1 < nst && i < LDSMAX; i++) {
                printf("  %-8s n=%2d  sum %7.3f ms  avg %7.2f us\n", lbl[i], scnt[i], ssum[i], ssum[i] * 1000.0 / (scnt[i] ? scnt[i] : 1));
                tots += ssum[i];
            }
            printf("LDDPROF total stages %.3f ms/round (ungraphed+events)\n", tots / LDREP);
            return 0;
        }
        int hist[9] = {0};
        int use_g = getenv("LD_NOGRAPH") == nullptr;
        cudaStream_t cs; CK(cudaStreamCreate(&cs));
        cudaStream_t vs; CK(cudaStreamCreateWithFlags(&vs, cudaStreamNonBlocking));
        cudaStream_t ss; CK(cudaStreamCreateWithFlags(&ss, cudaStreamNonBlocking));  // [smalls3] side stream for state save/restore
        cudaEvent_t ev_fork[8] = {nullptr}, ev_join[8] = {nullptr};
        cudaEvent_t ev_save = nullptr; CK(cudaEventCreateWithFlags(&ev_save, cudaEventDisableTiming));
        for (int kk = 0; kk < 8; kk++) {
            CK(cudaEventCreateWithFlags(&ev_fork[kk], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&ev_join[kk], cudaEventDisableTiming));
        }
        cudaGraph_t g_gg_d = nullptr, g_gg_v[8] = {nullptr};
        cudaGraphExec_t g_ge_d = nullptr, g_ge_v[8] = {nullptr};
        if (use_g) {
            CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
            ld_draft(C, M.embed, cs);
            CK(cudaStreamEndCapture(cs, &g_gg_d));
            CK(cudaGraphInstantiate(&g_ge_d, g_gg_d, 0));
            for (int kk = KMIN; kk <= KMAX; kk++) {
                int t2 = kk + 1;
                CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
                k_ld_fill_vt<<<1, 1, 0, cs>>>(seqs, g_p0d, C.anc_dev, C.dev_tok, t2);
                pref_chunk(M, S, invf_full, invf_slide, seqs, g_p0d, t2, cs);
                if (C.quant && !getenv("LD_NOENCDEV") && !getenv("LD_NOENCOV")) {
                    CK(cudaEventRecord(ev_fork[kk], cs));
                    CK(cudaStreamWaitEvent(vs, ev_fork[kk], 0));
                    ld_encode_dev(C, t2, vs);
                    CK(cudaEventRecord(ev_join[kk], vs));
                }
                mm16(M.head, S.px, vlog, VOCAB, HID, t2, cs);
                k_argmax_rows<<<t2 * 8, 128, 0, cs>>>(vlog, VOCAB, t2, varg);
                if (C.quant && !getenv("LD_NOENCDEV")) {
                    if (!getenv("LD_NOENCOV")) CK(cudaStreamWaitEvent(cs, ev_join[kk], 0));
                    else ld_encode_dev(C, t2, cs);
                }
                CK(cudaStreamEndCapture(cs, &g_gg_v[kk]));
                CK(cudaGraphInstantiate(&g_ge_v[kk], g_gg_v[kk], 0));
            }
            CK(cudaStreamSynchronize(cs));
        }
        t0 = std::chrono::steady_clock::now();
        int pend_keep = 0, pend_p0 = 0;  // [smalls3] deferred conv-state restore (runs on side stream under next draft)
        while ((int)out.size() < genlen_s) {
            VT = K + 1;
            auto tp0 = std::chrono::steady_clock::now();
            int dv[8]; float marg[8];
            auto hq = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            h_aa[0] = anchor; h_aa[1] = ctx_len; h_aa[2] = ctx_len;
            CK(cudaMemcpyAsync(C.anc_dev, h_aa, 8, cudaMemcpyHostToDevice, cs));
            auto th1 = std::chrono::steady_clock::now();
            if (!g_ge_d) ld_draft(C, M.embed, cs);
            else CK(cudaGraphLaunch(g_ge_d, cs));
            // [smalls3] deferred conv-state restore + save on side stream overlap the draft graph
            if (pend_keep > 0) {
                k_ld_restore_all<<<dim3(8, NLAYERS), 256, 0, ss>>>(g_ld_savelay, pend_p0, pend_keep);
                pend_keep = 0;
            }
            k_ld_save_all<<<dim3(8, NLAYERS), 256, 0, ss>>>(g_ld_savelay, ctx_len);
            CK(cudaEventRecord(ev_save, ss));
            auto th2 = std::chrono::steady_clock::now();
            if (rounds == 0 && getenv("LDDUMP") && g_ldcap) {
                CK(cudaMemcpyAsync(h_dv, C.dev_tok, 32, cudaMemcpyDeviceToHost, cs));
                CK(cudaStreamSynchronize(cs));
                std::memcpy(dv, h_dv, 32);
                FILE* f = fopen(getenv("LDDUMP"), "wb");
                int hdr[4] = {ctx_len, anchor, P, 0}; fwrite(hdr, 4, 4, f);
                std::vector<uint16_t> tb((size_t)ctx_len * 3 * HID);
                CK(cudaMemcpy(tb.data(), g_feat, tb.size() * 2, cudaMemcpyDeviceToHost));
                fwrite(tb.data(), 2, tb.size(), f);
                std::vector<float> lc(3 * 8 * LD_D), hh(8 * LD_D);
                CK(cudaMemcpy(lc.data(), g_ldcap, lc.size() * 4, cudaMemcpyDeviceToHost));
                fwrite(lc.data(), 4, lc.size(), f);
                CK(cudaMemcpy(hh.data(), C.h, hh.size() * 4, cudaMemcpyDeviceToHost));
                fwrite(hh.data(), 4, hh.size(), f);
                std::vector<uint16_t> ho(8 * LD_D);
                CK(cudaMemcpy(ho.data(), C.hout, ho.size() * 2, cudaMemcpyDeviceToHost));
                fwrite(ho.data(), 2, ho.size(), f);
                std::vector<float> lg((size_t)8 * LD_VD);
                CK(cudaMemcpy(lg.data(), C.f_logits, lg.size() * 4, cudaMemcpyDeviceToHost));
                fwrite(lg.data(), 4, lg.size(), f);
                fwrite(dv, 4, 8, f);
                fclose(f);
                printf("LDDUMPED %s a=%d anchor=%d\n", getenv("LDDUMP"), ctx_len, anchor);
            }
            auto tp1 = std::chrono::steady_clock::now();
            auto tp2 = tp1;
            auto tp3 = std::chrono::steady_clock::now();
            CK(cudaStreamWaitEvent(cs, ev_save, 0));  // [smalls3] draft -> save/restore -> verify, single host sync
            auto tp3b = tp3;
            if (!g_ge_v[K]) {
                k_ld_fill_vt<<<1, 1, 0, cs>>>(seqs, g_p0d, C.anc_dev, C.dev_tok, VT);
                pref_chunk(M, S, invf_full, invf_slide, seqs, g_p0d, VT, cs);
                if (getenv("LD_BF16HEAD")) g16(S.px, M.embed, vlog, VOCAB, HID, 0);
                else mm16(M.head, S.px, vlog, VOCAB, HID, VT, cs);
                k_argmax_rows<<<VT * 8, 128, 0, cs>>>(vlog, VOCAB, VT, varg);
                if (C.quant && !getenv("LD_NOENCDEV")) ld_encode_dev(C, VT, cs);
            } else {
                CK(cudaGraphLaunch(g_ge_v[K], cs));
            }
            int av[8];
            CK(cudaMemcpyAsync(h_av, varg, VT * 4, cudaMemcpyDeviceToHost, cs));
            CK(cudaMemcpyAsync(h_dv, C.dev_tok, 32, cudaMemcpyDeviceToHost, cs));
            CK(cudaStreamSynchronize(cs));
            auto th4 = std::chrono::steady_clock::now();
            h_h2d += hq(tp0, th1); h_gl += hq(th1, th2); h_d2h += 0.0; h_sync += hq(th2, th4);
            std::memcpy(av, h_av, VT * 4);
            std::memcpy(dv, h_dv, 32);
            auto tp4 = std::chrono::steady_clock::now();
            int n_acc = 0;
            while (n_acc < K && av[n_acc] == dv[n_acc + 1]) n_acc++;
            hist[n_acc]++;
            if (getenv("LDD") && rounds < 8) {
                printf("R%d acc=%d dv:", rounds, n_acc);
                for (int i = 1; i <= K; i++) printf(" %d", dv[i]);
                printf(" | av:"); for (int i = 0; i < VT; i++) printf(" %d", av[i]); printf("\n");
            }
            rounds++; acc_tot += n_acc;
            for (int i = 1; i <= n_acc; i++) if ((int)out.size() < genlen_s) out.push_back(dv[i]);
            int newlen, next_anchor;
            if (n_acc < K) {
                int corr = av[n_acc];
                if ((int)out.size() < genlen_s) out.push_back(corr);
                newlen = ctx_len + 1 + n_acc;
                pend_keep = n_acc + 1; pend_p0 = ctx_len;  // [smalls3] restore deferred to next round (under its draft graph)
                next_anchor = corr;
            } else {
                int bonus = av[K];
                if ((int)out.size() < genlen_s) out.push_back(bonus);
                newlen = ctx_len + 1 + K;
                next_anchor = bonus;
            }
            auto tp5b = std::chrono::steady_clock::now();
            auto tp6 = tp5b;
            if (!C.quant) { ld_encode(C, ctx_len, newlen - ctx_len, 0); CK(cudaDeviceSynchronize()); }
            auto tp7 = std::chrono::steady_clock::now();
            if (prof) { auto msx = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
                t_draft += msx(tp0, tp1); t_save += msx(tp2, tp3); t_ver += msx(tp3, tp4); t_enc += msx(tp6, tp7);
                t_pref += msx(tp3, tp3b); t_head2 += msx(tp3b, tp4); t_rest += msx(tp4, tp6); }
            ctx_len = newlen; anchor = next_anchor;
            if (adapt) {
                int Kold = K;
                if (apol == 1) {
                    for (int j = 1; j <= Kold; j++) {
                        double obs = (n_acc >= j) ? 1.0 : 0.0;
                        q_surv[j] = (1.0 - ev_alpha) * q_surv[j] + ev_alpha * obs;
                    }
                    for (int j = 2; j <= 7; j++) if (q_surv[j] > q_surv[j - 1]) q_surv[j] = q_surv[j - 1];
                    double best_ev = -1.0; int best_k = KMIN;
                    for (int kk = KMIN; kk <= KMAX; kk++) {
                        double sum = 1.0; for (int j = 1; j <= kk; j++) sum += q_surv[j];
                        double ev = sum / (ev_c0 + ev_c1 * kk);
                        if (kk == Kold) ev *= (1.0 + ev_hyst);
                        if (ev > best_ev) { best_ev = ev; best_k = kk; }
                    }
                    if (ev_dwell > 0 && rounds - last_kchg < ev_dwell) best_k = Kold;
                    K = best_k;
                    if (K != Kold) last_kchg = rounds;
                } else if (apol == 2) {
                    win_buf[win_pos] = n_acc; win_pos = (win_pos + 1) % 64; if (win_cnt < 64) win_cnt++;
                    int hc = 0, hw = win_cnt < hi_win ? win_cnt : hi_win;
                    for (int t = 0; t < hw; t++) {
                        int v = win_buf[(win_pos - 1 - t + 64) % 64];
                        if (v >= Kold - hi_ge) hc++;
                    }
                    int sum = 0, mx = 0;
                    for (int t = 0; t < win_n; t++) {
                        int v = win_buf[(win_pos - 1 - t + 64) % 64];
                        sum += v; if (v > mx) mx = v;
                    }
                    if (hc >= hi_cnt_th && K < KMAX) { K++; win_pos = 0; win_cnt = 0; }
                    else if (win_cnt >= win_n && (double)sum / win_n <= lo_mean && mx <= drop_max && K > KMIN) {
                        K--; win_pos = 0; win_cnt = 0;
                    }
                } else {
                    bool is_hi = hi_near ? (n_acc >= Kold - 1) : (n_acc == Kold);
                    bool is_lo = lo_near ? (n_acc <= Kold - 1) : (n_acc <= Kold - 2);
                    if (is_hi) hi_streak++; else hi_streak = 0;
                    if (is_lo) lo_streak++; else lo_streak = 0;
                    if (hi_streak >= hi_th && K < KMAX) { K++; hi_streak = 0; lo_streak = 0; }
                    else if (lo_streak >= lo_th && K > KMIN) { K--; hi_streak = 0; lo_streak = 0; }
                }
                if (getenv("LDADAPTLOG")) fprintf(stderr, "ADAPT round=%d n_acc=%d K=%d->%d\n", rounds, n_acc, Kold, K);
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (prof) printf("LDTIME per-round ms: draft %.3f save %.3f verify %.3f (pref %.3f head %.3f) rest %.3f encode %.3f (of %.3f total) K=%d hist %d %d %d %d %d %d %d %d\n",
                         t_draft / rounds, t_save / rounds, t_ver / rounds, t_pref / rounds, t_head2 / rounds,
                         (t_rest - t_enc) / rounds, t_enc / rounds, ms / rounds, K,
                         hist[0], hist[1], hist[2], hist[3], hist[4], hist[5], hist[6], hist[7]);
        if (prof) printf("LDHOST per-round ms: h2d %.3f launch %.3f d2h %.3f sync %.3f (draft total %.3f)\n",
                         h_h2d / rounds, h_gl / rounds, h_d2h / rounds, h_sync / rounds, t_draft / rounds);
        printf("LDSPEC gen=%d in %.1f ms -> %.1f tok/s (%.2f ms/round) rounds=%d acc=%d acc/round=%.2f tok/round=%.2f\n",
               genlen_s, ms, genlen_s / (ms / 1000.0), rounds ? ms / rounds : 0.0, rounds, acc_tot,
               rounds ? (double)acc_tot / rounds : 0.0, rounds ? (double)genlen_s / rounds : 0.0);
        printf("LDSPEC_GEN:"); for (int i = 0; i < genlen_s; i++) printf("%s%d", i ? "," : "", out[i]); printf("\n");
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
