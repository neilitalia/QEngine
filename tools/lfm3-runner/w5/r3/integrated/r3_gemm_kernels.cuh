// r3/draft: custom tile instantiations of the QEngine W4A8 GEMM kernel (source copied from
// qengine common/kernels/gemm_w4.cuh, gemm_w4a8.cuh, gemm_w4a8_a.cuh on VIII, GPL-owned project code)
// for the small-m (8*N rows) Lottolabs drafter matrices. Differences vs the library launcher:
//  - extra tile instantiations (WT/TB/KTH) to fill all SMs at t=128/256;
//  - always full tiles, parts=1 (no stream-K split rounding; bit-identical row math to no-split lib plans);
//  - 128-thread block variant (KTH=128, WR = 4/WT).
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstddef>

namespace r3g {
typedef __nv_bfloat16 bf16;
typedef __nv_bfloat162 bf162;
constexpr int STAGES = 3;
constexpr int kThreads = 256;

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool pred) {
    const unsigned s = __cvta_generic_to_shared(smem);
    const int n = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(s), "l"(gmem), "r"(n));
}
__device__ __forceinline__ void cp_async8(void* smem, const void* gmem, bool pred) {
    const unsigned s = __cvta_generic_to_shared(smem);
    const int n = pred ? 8 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(s), "l"(gmem), "r"(n));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t r[4], const void* smem) {
    const unsigned s = __cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
}


constexpr int BKI = 128;                   // k per pipeline stage (one weight group)
constexpr float kMagic = 12582912.f;       // 1.5 * 2^23
constexpr uint32_t kMagicBits = 0x4B400000u;

__device__ __forceinline__ void mma_s8(uint32_t c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// first step of a group: C operand = the magic constant (no accumulator zeroing)
__device__ __forceinline__ void mma_s8_init(uint32_t c[4], const uint32_t a[4], uint32_t b0,
                                            uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%10,%10,%10,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(kMagicBits));
}

// 4 nibbles (u = w + 8, even or odd positions of q) -> 4 signed int8 bytes (w)
__device__ __forceinline__ uint32_t nib4_to_s8x4(uint32_t q) {
    const uint32_t u = (q & 0x0F0F0F0Fu) | 0x80808080u;
    return (u - 0x08080808u) ^ 0x80808080u;
}
// two 16-k W4 words -> A fragment of one k32 MMA step
__device__ __forceinline__ void dequant_s8(uint32_t q0, uint32_t q1, uint32_t a[4]) {
    a[0] = nib4_to_s8x4(q0);
    a[1] = nib4_to_s8x4(q0 >> 4);
    a[2] = nib4_to_s8x4(q1);
    a[3] = nib4_to_s8x4(q1 >> 4);
}


template <bool HI> __host__ __device__ constexpr int v_kinds() { return HI ? 3 : 2; }
template <int G, bool HI> __host__ __device__ constexpr int v_blk() { return (128 / G) * v_kinds<HI>() * 8; }  // float4 per (16-token tile, 128-k group)
__host__ __device__ constexpr size_t i8v_rec_floats(int k, int G, bool HI) {  // per token; buffers hold ceil16(t) tokens
    return (size_t)(k / 128) * (128 / G) * (HI ? 3 : 2) * 2;
}
// record of token r (GEMM-local), 128-k group grp, sub-group sub: scale sc, int8 sum of the sub-group
template <int G, bool HI>
__device__ __forceinline__ void i8v_rec_store(float* xsc, int r, int grp, int groups, int sub, float sc, int sum) {
    constexpr int SUB = 128 / G, KN = v_kinds<HI>();
    float2* p = reinterpret_cast<float2*>(reinterpret_cast<float4*>(xsc) + ((size_t)(r >> 4) * groups + grp) * (SUB * KN * 8) +
                                          sub * KN * 8 + (r & 7)) + ((r >> 3) & 1);
    const float c = __int_as_float((int)kMagicBits - 8 * sum);
    p[0] = make_float2(c, c);
    if constexpr (HI) {
        const float ch = __int_as_float((int)kMagicBits - 128 * sum);
        p[16] = make_float2(ch, ch);
    }
    p[(KN - 1) * 16] = make_float2(sc, -kMagic * sc);
}
// One block per token, thread j quantizes k [16j, 16j + 16): xq[t][k] int8 in the MMA
// permutation (byte 4u + i of each 16-k half <- k 2u + {0, 8, 1, 9}[i]); scale records per
// (token, 128-k group): ceil(SUB / 2) float4 {sx(0), C(0), sx(1), C(1)} for the SUB = 128 / G
// sub-groups, where C = M_bits - 8 * sum of the sub-group's int8 values is the MMA accumulator
// start of the u8 x s8 kernel (weights as nibbles u = w + 8: M + sum u x + C = M + sum w x
// exactly); -M sx is recomputed by the kernels (exact: sx has 22 significant bits).
// FMT: 1 = gemm_i8t_kernel records, 2 / 3 = gemm_i8v_kernel records (3: with C_hi)
template <int G, int FMT = 1>
__global__ void x_to_i8_kernel(const bf16* __restrict__ x, int ldx, int K, int8_t* __restrict__ xq,
                               float* __restrict__ xsc, int* __restrict__ ctr, int nctr) {
    const int t = blockIdx.x;
    if (t == 0)  // stream-K counters of the GEMM that follows on this stream
        for (int i = threadIdx.x; i < nctr; i += blockDim.x) ctr[i] = 0;
    const bf16* r = x + (size_t)t * ldx;
    constexpr int L = G / 16;  // lanes per group
    for (int j = threadIdx.x; j < K / 16; j += blockDim.x) {
        const uint4 p0 = *reinterpret_cast<const uint4*>(r + 16 * j);
        const uint4 p1 = *reinterpret_cast<const uint4*>(r + 16 * j + 8);
        const uint32_t w[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
        float v[16];
        float mx = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const bf162*>(&w[i]));
            v[2 * i] = f.x;
            v[2 * i + 1] = f.y;
            mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
#pragma unroll
        for (int o = 1; o < L; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        // scale with 22 significant bits: M * sc is then exact in fp32, so the kernel's
        // fma(f, sc, -M * sc) equals (f - M) * sc rounded once
        const float sc = mx > 0.f ? __uint_as_float(__float_as_uint(__fdividef(mx, 127.f)) & ~3u) : 1.f;
        const float inv = mx > 0.f ? __frcp_rn(sc) : 0.f;
        uint32_t o[4];
        int sum = 0;
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int q0 = __float2int_rn(v[2 * u] * inv), q1 = __float2int_rn(v[2 * u + 8] * inv);
            const int q2 = __float2int_rn(v[2 * u + 1] * inv), q3 = __float2int_rn(v[2 * u + 9] * inv);
            sum += q0 + q1 + q2 + q3;
            o[u] = (uint32_t)(q0 & 0xFF) | ((uint32_t)(q1 & 0xFF) << 8) | ((uint32_t)(q2 & 0xFF) << 16) |
                   ((uint32_t)(q3 & 0xFF) << 24);
        }
#pragma unroll
        for (int o2 = 1; o2 < L; o2 <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o2);
        constexpr int NREC = (128 / G + 1) / 2;
        if (FMT >= 2 && (j % L) == 0) i8v_rec_store<G, FMT == 3>(xsc, t, (16 * j) / 128, K / 128, ((16 * j) % 128) / G, sc, sum);
        else if ((j % L) == 0) {
            const int sub = ((16 * j) % 128) / G;
            *reinterpret_cast<float2*>(xsc + (((size_t)t * (K / 128) + (16 * j) / 128) * NREC + sub / 2) * 4 +
                                       (sub & 1) * 2) = make_float2(sc, __int_as_float((int)kMagicBits - 8 * sum));
        }
        *reinterpret_cast<uint4*>(xq + (size_t)t * K + 16 * j) = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

__device__ __forceinline__ void mma_s8u8(uint32_t c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// first step of a sub-group: C = the record constants of tokens g (c0, c1) and g + 8 (c2, c3)
__device__ __forceinline__ void mma_s8u8_init(uint32_t c[4], const uint32_t a[4], uint32_t b0,
                                              uint32_t b1, uint32_t cg, uint32_t cg8) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%10,%10,%11,%11};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(cg), "r"(cg8));
}


// init step with the C quad of the record (4 distinct PTX registers: ptxas uses the LDS.128 quad)
__device__ __forceinline__ void mma_s8u8_initq(uint32_t c[4], const uint32_t a[4], uint32_t b0, uint32_t b1, const float4 q) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%10,%11,%12,%13};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(__float_as_uint(q.x)),
          "r"(__float_as_uint(q.y)), "r"(__float_as_uint(q.z)), "r"(__float_as_uint(q.w)));
}

template <uint32_t M> __device__ __forceinline__ uint32_t and_v(uint32_t a) {
    uint32_t r;
    asm volatile("and.b32 %0, %1, %2;" : "=r"(r) : "r"(a), "n"(M));
    return r;
}
__device__ __forceinline__ uint4 ldg_v(const uint4* p) {
    uint4 r;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ uint4 ldg_v_na(const uint4* p) {  // streamed once per block: no L1 allocation
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

template <uint32_t M, uint32_t X> __device__ __forceinline__ uint32_t andxor_v(uint32_t a) {
    uint32_t r;  // (a & M) ^ X: one LOP3
    asm volatile("lop3.b32 %0, %1, %2, %3, 0x6A;" : "=r"(r) : "r"(a), "n"(M), "n"(X));
    return r;
}
__device__ __forceinline__ void mma_s8s8_initq(uint32_t c[4], const uint32_t a[4], uint32_t b0, uint32_t b1, const uint4 q) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%10,%11,%12,%13};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(q.x), "r"(q.y), "r"(q.z), "r"(q.w));
}
// x tile rows of 144 B (128 B + 16 B pad): ldmatrix rows of a matrix land in 8 distinct 16-B bank
// groups without an XOR swizzle, so every per-step offset is an immediate
constexpr int kXRow = 144;
template <int WT, int TB, int G, int HM, int NST = STAGES, int OPT = 0, int EXTRA = 0>
__host__ __device__ constexpr size_t i8v_smem() {
    return (size_t)NST * TB * kXRow + (size_t)NST * (TB / 16) * v_blk<G, HM == 1>() * 16 + 4 * 8 * 64 + 16 + 16 * NST + 16 + 4 * 32 +
           ((OPT & 524288) ? (size_t)NST * 8 * 4 * 32 * 16 : 0) + EXTRA;
}

// gemm_i8c_kernel: thread 0 decodes stream-K unit u (fields u, tile, kb, nk, part, rbi, tbi) into ring slot
// sl, releases tag n + 1 at tg and fetches the next unit id (returned); out of line so the integer
// divisions stay out of the K loop's register allocation
__device__ __noinline__ int i8c_publish(int u, int n, unsigned sl, unsigned tg, int total, int full, int parts, int nkt,
                                        int grp_rows, int rb, int tbn, int* ctr) {
    int f[7] = {u, 0, 0, 0, 0, 0, 0};
    if (u < total) {
        int tile, kb, ke, part;
        if (u < full) {
            tile = u; kb = 0; ke = nkt; part = -1;
        } else {
            const int r = (u - full) / parts;
            part = (u - full) % parts;
            tile = full + r;
            kb = part * nkt / parts;
            ke = (part + 1) * nkt / parts;
        }
        const int GRP = min(grp_rows, rb);
        const int grp = tile / (GRP * tbn);
        const int gsz = min(GRP, rb - grp * GRP), idx = tile - grp * GRP * tbn;
        f[1] = tile; f[2] = kb; f[3] = ke - kb; f[4] = part; f[5] = grp * GRP + idx % gsz; f[6] = idx / gsz;
    }
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(sl), "r"(f[0]), "r"(f[1]), "r"(f[2]), "r"(f[3]) : "memory");
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(sl + 16), "r"(f[4]), "r"(f[5]), "r"(f[6]), "r"(0) : "memory");
    asm volatile("st.release.cta.shared.u32 [%0], %1;" ::"r"(tg), "r"(n + 1) : "memory");
    return atomicAdd(ctr, 1);
}


// top-2 merge: (v1 = max value, i1 = smallest index achieving it, v2 = max of the rest).
// associative, so local top-2 slices from any partition merge to the exact global top-2
// (matches k_ld_argmax's scan: ties pick the lower vocab row, margin = v1 - v2).
struct R3Top2 { float v1, v2; int i1; };
__device__ __forceinline__ R3Top2 r3_top2_merge(R3Top2 a, R3Top2 b) {
    R3Top2 r;
    if (b.v1 > a.v1 || (b.v1 == a.v1 && b.i1 < a.i1)) {
        r.v1 = b.v1; r.i1 = b.i1; r.v2 = fmaxf(a.v1, b.v2);
    } else {
        r.v1 = a.v1; r.i1 = a.i1; r.v2 = fmaxf(b.v1, a.v2);
    }
    return r;
}
template <int WT, int TB, int G, int HM, int MINB = 1, int NST = STAGES, int OPT = 0, int KTH = 256,
          bool HEADTOP = false>
__global__ void __launch_bounds__(KTH, MINB) r3_i8v_kernel(const uint4* __restrict__ wq,
                                                           const bf16* __restrict__ ws, int N, int K,
                                                           const int8_t* __restrict__ x,
                                                           const float4* __restrict__ xsc, int T,
                                                           float* __restrict__ c, int ldc, bool glu,
                                                           int* __restrict__ ctr, float* __restrict__ wsp,
                                                           int full, int parts, int grp_rows,
                                                           int8_t* __restrict__ gq, float* __restrict__ gqs, bool o16,
                                                           float4* __restrict__ htmp, int hrb) {
    extern __shared__ __align__(128) uint4 dyn_smem[];
    __shared__ int s_unit, s_skf;
    __shared__ float s_gred[2][TB][8];  // GLU quantization: per-warp amax / int sums per token
    constexpr int NWB = 3;
    constexpr int SUB = BKI / G, KS = 4 / SUB;  // sub-groups per stage, k32 steps per sub-group
    constexpr bool MB = OPT & 1, PF = OPT & 2;
    constexpr bool CSL = OPT & 8;  // continuous stream across units (requires MB, nk >= 3)
    static_assert(!CSL || MB, "CSL needs the mbarrier pipeline");
    constexpr bool C1 = OPT & 4096;  // single accumulator set, immediate flush
    constexpr int NSL = (OPT & 8192) ? 32 : (OPT & 16384) ? 256 : (OPT & 2097152) ? 64 : (OPT & 4194304) ? 128
                      : (OPT & 8388608) ? 16 : 0;  // mbarrier spin back-off (ns)
    constexpr bool WSM = OPT & 524288;          // weight words through shared memory (x stream)
    constexpr bool NAL = OPT & 16777216;        // weight LDGs without L1 allocation
    constexpr bool CS2 = OPT & 1048576;         // one load stream across unit boundaries (needs WSM, MB)
    static_assert(!WSM || !CSL, "WSM replaces the register weight stream CSL switches");
    constexpr bool SKF = OPT & 131072;          // in-kernel stream-K fixup (tickets in ctr[1 + split tile])
    constexpr bool SEP = OPT & 65536;           // ... without the block barrier (spin on a published unit id)
    constexpr bool EP = (OPT & 32768) || SEP;  // next unit's prologue in the last stage (needs MB)
    static_assert(!EP || (MB && !CSL), "EP needs the mbarrier pipeline");
    constexpr int AB = OPT & ~15 & ~4096 & ~8192 & ~16384 & ~32768 & ~65536 & ~131072 & ~524288 & ~1048576 & ~2097152 &
                       ~4194304 & ~8388608 & ~16777216;  // ablation bits (bench only)
    constexpr bool HI = HM == 1, HS = HM == 2;  // HI: C_hi records; HS: high nibbles as signed 16 w
    constexpr int KN = v_kinds<HI>(), BLK = v_blk<G, HI>();
    constexpr int NWARPS = KTH / 32; constexpr int WR = NWARPS / WT, MT = TB / WT / 16, ROWS = 32 * WR;
    constexpr int XST = TB * kXRow, RST = (TB / 16) * BLK * 16;  // bytes per stage: x tile, records
    constexpr int NXI = TB * 8 / KTH, NRI = ((TB / 16) * BLK + KTH - 1) / KTH;
    static_assert(MT >= 1 && TB % (16 * WT) == 0, "token tile");
    static_assert(G == 32 || G == 64 || G == 128, "group");
    static_assert(TB * 8 % KTH == 0, "x chunks per thread");
    static_assert(NWB - 1 <= NST - 1, "weight prefetch distance");
    char* const smb = reinterpret_cast<char*>(dyn_smem);
    const unsigned sm0 = __cvta_generic_to_shared(smb);                 // x stages [NST][TB][144 B]
    const unsigned srec0 = sm0 + NST * XST;                             // records [NST][TB / 16][BLK]
    const unsigned ssm0 = srec0 + NST * RST;                            // weight scales [NWB + 1][8][64 B]
    const unsigned mb0 = ssm0 + 4 * 8 * 64 + 16;                        // mbarriers full[NST], empty[NST]
    const unsigned wsm0 = mb0 + 16 * NST + 16 + 4 * 32;                // WSM: weight words [NST][8 warps][4][32 lanes]
    char* const topb = reinterpret_cast<char*>(dyn_smem) + i8v_smem<WT, TB, G, HM, NST, OPT>();  // HEADTOP scratch
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wr = warp % WR, wt = warp / WR;
    const int g = lane >> 2, t = lane & 3;
    const int nkt = K / BKI;
    const int groups = K >> 7;
    const int rb = (N + ROWS - 1) / ROWS;
    const int tiles = rb * ((T + TB - 1) / TB);
    const int total = full + (tiles - full) * parts;
    const int tokw = wt * (TB / WT);
    // lane parts of the smem reads: ldmatrix row (tokens r, r + 8 of a 16-token tile) and the chunk
    // of the lane's 8 x 8 matrix, record pair g of the warp's first 16-token tile, scale words
    const unsigned a_lane = sm0 + (tokw + (lane & 7) + ((lane >> 3) & 1) * 8) * kXRow + (lane >> 4) * 16;
    const unsigned r_lane = srec0 + (tokw / 16) * BLK * 16 + g * 16;
    const unsigned s_lane = ssm0 + wr * 64 + t * 4;

    int tile, kb, nk, part, row0, tok0;
    bool v0, v1;
    // per-unit running sources of this thread (decode sets them, each stage advances them)
    const int8_t* xg[NXI];
    bool xok[NXI];
    const float4* rg[NRI];
    bool rok[NRI];
    const uint4 *wg0, *wg1;  // packed weight words, row tiles rt0 / rt0 + 1 (stage = 2 chunks = 64 uint4)
    const bf16* sg;          // weight-scale row of this lane (lane < 4 of the wt == 0 warps)
    int kx = 0, kw = 0;      // global counts of issued stage loads: x / records, weight scales
    auto ptr_q = [&](int rbi_, int kb_) {  // weight words of row block rbi_ from stage kb_
        const int rt = (rbi_ * ROWS + wr * 32) / 16;
        wg0 = wq + ((size_t)(rt < N / 16 ? rt : 0) * (K / 64) + kb_ * 2) * 32 + lane;
        wg1 = wq + ((size_t)(rt + 1 < N / 16 ? rt + 1 : 0) * (K / 64) + kb_ * 2) * 32 + lane;
    };
    auto ptr_s = [&](int rbi_, int kb_) {  // weight-scale row of row block rbi_ from stage kb_
        const int rt = (rbi_ * ROWS + wr * 32) / 16;
        const bool a0 = rt < N / 16, a1 = rt + 1 < N / 16;
        sg = ws + (size_t)((lane < 2 ? a0 : a1) ? rt + (lane >> 1 & 1) : 0) * groups * 16 + kb_ * 16 + (lane & 1) * 8;
    };
    auto ptr_x = [&](int tok0_, int kb_) {
#pragma unroll
        for (int i = 0; i < NXI; i++) {
            const int idx = tid + i * KTH, tok = tok0_ + (idx >> 3);
            xg[i] = x + (size_t)min(tok, T - 1) * K + kb_ * BKI + (idx & 7) * 16;
            xok[i] = tok < T;
        }
#pragma unroll
        for (int i = 0; i < NRI; i++) {
            const int idx = tid + i * KTH, tt = (tok0_ >> 4) + idx / BLK;
            rok[i] = tt * 16 < T;
            rg[i] = xsc + ((size_t)(rok[i] ? tt : 0) * groups + kb_) * BLK + idx % BLK;
        }
    };
    auto set_unit = [&](int tile_, int kb_, int nk_, int part_, int rbi_, int tbi_) {
        tile = tile_; kb = kb_; nk = nk_; part = part_;
        row0 = rbi_ * ROWS + wr * 32;
        tok0 = tbi_ * TB;
        const int rt0 = row0 / 16;
        v0 = rt0 < N / 16;
        v1 = rt0 + 1 < N / 16;
    };
    auto decode = [&](int u, bool with_ptr = true) {
        (void)with_ptr;
        int ke;
        if (u < full) {
            tile = u; kb = 0; ke = nkt; part = -1;
        } else {
            const int r = (u - full) / parts;
            part = (u - full) % parts;
            tile = full + r;
            kb = part * nkt / parts;
            ke = (part + 1) * nkt / parts;
        }
        nk = ke - kb;
        int rbi, tbi;
        {
            const int GRP = min(grp_rows, rb);
            const int tbn = (T + TB - 1) / TB, grp = tile / (GRP * tbn);
            const int gsz = min(GRP, rb - grp * GRP), idx = tile - grp * GRP * tbn;
            tbi = idx / gsz;
            rbi = grp * GRP + idx % gsz;
        }
        row0 = rbi * ROWS + wr * 32;
        tok0 = tbi * TB;
        const int rt0 = row0 / 16;
        v0 = rt0 < N / 16;
        v1 = rt0 + 1 < N / 16;
        if (EP && !with_ptr) return;
        wg0 = wq + ((size_t)(v0 ? rt0 : 0) * (K / 64) + kb * 2) * 32 + lane;
        wg1 = wq + ((size_t)(v1 ? rt0 + 1 : 0) * (K / 64) + kb * 2) * 32 + lane;
        sg = ws + (size_t)((lane < 2 ? v0 : v1) ? rt0 + (lane >> 1 & 1) : 0) * groups * 16 + kb * 16 + (lane & 1) * 8;
#pragma unroll
        for (int i = 0; i < NXI; i++) {
            const int idx = tid + i * KTH, tok = tok0 + (idx >> 3);
            xg[i] = x + (size_t)min(tok, T - 1) * K + kb * BKI + (idx & 7) * 16;
            xok[i] = tok < T;
        }
#pragma unroll
        for (int i = 0; i < NRI; i++) {
            const int idx = tid + i * KTH, tt = (tok0 >> 4) + idx / BLK;
            rok[i] = tt * 16 < T;
            rg[i] = xsc + ((size_t)(rok[i] ? tt : 0) * groups + kb) * BLK + idx % BLK;
        }
    };
    // CS2: the load stream's unit (sequence xs_n, stages left xs_left) and the on-demand unit ring
    int xs_n = -1, xs_left = 0, pub_n = 0, nxt2 = 0;
    bool xs_done = false;
    const unsigned ur2 = mb0 + 16 * NST;  // ring: tags[4], slots[4][8 ints] (same place as the CSL ring)
    auto cs_get = [&](int n, int f[7]) {
        const unsigned tg = ur2 + (n & 3) * 4, sl = ur2 + 16 + (n & 3) * 32;
        if (tid == 0 && n > pub_n) {
            nxt2 = i8c_publish(nxt2, n, sl, tg, total, full, parts, nkt, grp_rows, rb, (T + TB - 1) / TB, ctr);
            pub_n = n;
        } else if (tid != 0) {
            uint32_t v;
            do {
                asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(v) : "r"(tg) : "memory");
            } while (v != (uint32_t)(n + 1));
        }
        int dummy;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3]) : "r"(sl) : "memory");
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(f[4]), "=r"(f[5]), "=r"(f[6]), "=r"(dummy) : "r"(sl + 16) : "memory");
        (void)dummy;
    };
    auto load_x = [&]() {  // x tile + records of the next stage into buffer kx % NST, advance
        if constexpr (CS2) {  // the stream moves to the next unit by itself
            while (xs_left == 0 && !xs_done) {
                int f[7];
                cs_get(++xs_n, f);
                if (f[0] >= total) {
                    xs_done = true;
                } else {
                    ptr_x(f[6] * TB, f[2]);
                    ptr_q(f[5], f[2]);
                    ptr_s(f[5], f[2]);
                    xs_left = f[3];
                }
            }
            if (xs_done) return;
        }
        const int stage = kx % NST;
#pragma unroll
        for (int i = 0; i < NXI; i++) {
            const int idx = tid + i * KTH;
            if (MB && i == 0 && kx >= NST) {  // the buffer's previous stage must be consumed by all warps
                const unsigned eb = mb0 + NST * 8 + stage * 8;
                const unsigned par = ((kx / NST) + 1) & 1;
                uint32_t ok;
                do {
                    asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                                 : "=r"(ok) : "r"(eb), "r"(par) : "memory");
                    if (NSL && !ok) __nanosleep(NSL);
                } while (!ok);
            }
            const unsigned d = sm0 + stage * XST + (idx >> 3) * kXRow + (idx & 7) * 16;
            if (!(AB & 128)) asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(xg[i]), "r"(xok[i] ? 16 : 0));
            xg[i] += BKI;
        }
#pragma unroll
        for (int i = 0; i < NRI; i++) {
            const int idx = tid + i * KTH;
            if ((TB / 16) * BLK % KTH == 0 || idx < (TB / 16) * BLK) {
                const unsigned d = srec0 + stage * RST + idx * 16;
                if (!(AB & 128)) asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(rg[i]), "r"(rok[i] ? 16 : 0));
            }
            rg[i] += BLK;
        }
        if constexpr (WSM) {  // this lane's 4 packed weight words of the stage (row tiles rt0, rt0 + 1, 2 chunks)
            const unsigned d = wsm0 + ((stage * 8 + warp) * 4 * 32 + lane) * 16;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" ::"r"(d), "l"(wg0));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" ::"r"(d + 32 * 16), "l"(wg0 + 32));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" ::"r"(d + 2 * 32 * 16), "l"(wg1));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" ::"r"(d + 3 * 32 * 16), "l"(wg1 + 32));
            wg0 += 64;
            wg1 += 64;
        }
        if constexpr (CS2) {  // weight-scale rows of the same stage (ring by global stage)
            if (wt == 0 && lane < 4) {
                const unsigned d = ssm0 + ((kx & 3) * 8 + wr) * 64 + lane * 16;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" ::"r"(d), "l"(sg));
            }
            sg += 16;
            xs_left--;
        }
        if constexpr (MB) {
            const unsigned fb = mb0 + stage * 8;  // full[stage]: completes when every thread's copies landed
            asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(fb));
        }
        kx++;
    };
    auto load_w = [&]() {  // weight-scale rows of stage kw (16 B x 4 per row warp), advance
        if constexpr (CS2) return;  // (part of the load stream)
        if (wt == 0 && lane < 4) {
            const unsigned d = ssm0 + ((kw & 3) * 8 + wr) * 64 + lane * 16;  // ring by global stage
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" ::"r"(d), "l"(sg));
        }
        sg += 16;
        kw++;
    };
    uint4 qw[4];  // packed weight words of the next stage (in flight; unpacked at the stage top)
    auto load_wreg = [&]() {  // volatile: stays behind the (volatile) unpack of the previous words
        if constexpr (WSM) return;
        if (AB & 64) {
            qw[0] = make_uint4(tid, 1, 2, 3); qw[1] = make_uint4(4, tid, 6, 7); qw[2] = make_uint4(8, 9, tid, 11); qw[3] = make_uint4(12, 13, 14, tid);
        } else {
        if constexpr (NAL) {
            qw[0] = ldg_v_na(wg0);
            qw[1] = ldg_v_na(wg0 + 32);
            qw[2] = ldg_v_na(wg1);
            qw[3] = ldg_v_na(wg1 + 32);
        } else {
            qw[0] = ldg_v(wg0);
            qw[1] = ldg_v(wg0 + 32);
            qw[2] = ldg_v(wg1);
            qw[3] = ldg_v(wg1 + 32);
        }
        }
        wg0 += 64;
        wg1 += 64;
    };
    auto prologue = [&]() {
        if constexpr (CS2) {
#pragma unroll
            for (int s = 0; s < NST - 1; s++) load_x();
            return;
        }
#pragma unroll
        for (int s = 0; s < NST - 1; s++) {
            if (s < nk && s < NWB - 1) load_w();
            if (s < nk) load_x();
            cp_async_commit();
        }
        load_wreg();
    };
    // magic accumulator start of the signed high-nibble tiles, read from shared memory once per stage:
    // a constant would be rematerialized by ptxas into every init MMA's C quad (4 MOVs each)
    uint4* const mq_s = reinterpret_cast<uint4*>(smb + NST * XST + NST * RST + 4 * 8 * 64);
    if (HS && tid == 0) *mq_s = make_uint4(kMagicBits, kMagicBits, kMagicBits, kMagicBits);
    const unsigned ur0 = mb0 + 16 * NST;  // CSL unit ring: tags[4], then 4 slots of 8 ints
    int nun = 0, nxt = 0;                 // CSL: sequence number of the current unit; (thread 0) next unit id
    int ep_next = 0, ep_u = 0;            // EP: (thread 0) fetched next unit id; next unit id of all threads
    int ep_nk = 0;                        // EP: stages of the next unit
    auto sep_pub = [&](int n, int u) {    // SEP (thread 0): unit id of unit sequence n into ring slot n & 3
        asm volatile("st.shared.u32 [%0], %1;" ::"r"(ur0 + 16 + (n & 3) * 4), "r"(u) : "memory");
        asm volatile("st.release.cta.shared.u32 [%0], %1;" ::"r"(ur0 + (n & 3) * 4), "r"(n + 1) : "memory");
    };
    auto sep_get = [&](int n) -> int {
        uint32_t v;
        do {
            asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(v) : "r"(ur0 + (n & 3) * 4) : "memory");
        } while (v != (uint32_t)(n + 1));
        uint32_t u;
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(u) : "r"(ur0 + 16 + (n & 3) * 4) : "memory");
        return (int)u;
    };
    auto ring_read = [&](int n, int f[7], bool spin) {
        const unsigned tg = ur0 + (n & 3) * 4, sl = ur0 + 16 + (n & 3) * 32;
        if (spin) {
            uint32_t v;
            do {
                asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(v) : "r"(tg) : "memory");
            } while (v != (uint32_t)(n + 1));
        }
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3]) : "r"(sl) : "memory");
        int dummy;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(f[4]), "=r"(f[5]), "=r"(f[6]), "=r"(dummy) : "r"(sl + 16) : "memory");
        (void)dummy;
    };
    if (MB && tid == 0)
        for (int b = 0; b < NST; b++) {
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(mb0 + b * 8), "r"(KTH));
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(mb0 + NST * 8 + b * 8), "r"(NWARPS));
        }
    int gsc = 0;  // global count of consumed stages (buffer gsc % NST, phase gsc / NST)
    bool first = true;
    for (;;) {
        if (first) {
            first = false;
            if constexpr (CS2) {
                if (tid == 0) {
                    for (int i = 0; i < 4; i++) asm volatile("st.shared.u32 [%0], %1;" ::"r"(ur2 + i * 4), "r"(0) : "memory");
                    nxt2 = i8c_publish(atomicAdd(ctr, 1), 0, ur2 + 16, ur2, total, full, parts, nkt, grp_rows, rb,
                                       (T + TB - 1) / TB, ctr);
                }
                __syncthreads();
                int f[7];
                cs_get(0, f);
                if (f[0] >= total) break;
                set_unit(f[1], f[2], f[3], f[4], f[5], f[6]);  // (the load stream enters unit 0 in prologue())
            } else if constexpr (CSL) {
                if (tid == 0) {
                    for (int i = 0; i < 4; i++) asm volatile("st.shared.u32 [%0], %1;" ::"r"(ur0 + i * 4), "r"(0) : "memory");
                    nxt = i8c_publish(atomicAdd(ctr, 1), 0, ur0 + 16, ur0, total, full, parts, nkt, grp_rows, rb,
                                      (T + TB - 1) / TB, ctr);
                }
                __syncthreads();
                int f[7];
                ring_read(0, f, false);
                if (f[0] >= total) break;
                set_unit(f[1], f[2], f[3], f[4], f[5], f[6]);
                ptr_q(f[5], f[2]);
                ptr_s(f[5], f[2]);
                ptr_x(f[6] * TB, f[2]);
            } else {
                if (tid == 0) {
                    s_unit = atomicAdd(ctr, 1);
                    if (SEP)
                        for (int i = 0; i < 4; i++) asm volatile("st.shared.u32 [%0], %1;" ::"r"(ur0 + i * 4), "r"(0) : "memory");
                }
                __syncthreads();
                if (s_unit >= total) break;
                decode(s_unit);
            }
            prologue();
        }
        float acc[MT][4][4];
#pragma unroll
        for (int m = 0; m < MT; m++)
#pragma unroll
            for (int n = 0; n < 4; n++)
#pragma unroll
                for (int e = 0; e < 4; e++) acc[m][n][e] = 0.f;
        uint32_t cc[C1 ? 1 : 2][4][4];  // ring of integer accumulator sets (tile parity)
        static_assert((SUB * MT) % 2 == 0 || C1, "tile ring parity");
        auto load_sw = [&](int kcs, float swf[4][2]) {  // tile n/2, rows (n & 1) * 8 + 2t, +1; HI: odd n / 16
            const unsigned a = s_lane + (kcs & 3) * 8 * 64;
#pragma unroll
            for (int n = 0; n < 4; n++) {
                const uint32_t v = *reinterpret_cast<const uint32_t*>(smb + (a - sm0) + n * 16);
                const float2 f = __bfloat1622float2(*reinterpret_cast<const bf162*>(&v));
                swf[n][0] = ((HI || HS) && (n & 1)) ? f.x * 0.0625f : f.x;
                swf[n][1] = ((HI || HS) && (n & 1)) ? f.y * 0.0625f : f.y;
            }
        };
        auto flush = [&](int m, const uint32_t cm[4][4], const float4 r, const float swf[4][2]) {
#pragma unroll
            for (int n = 0; n < 4; n++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const float f = __int_as_float(cm[n][e]);
                    const float sx = (e >> 1) ? r.z : r.x, nm = (e >> 1) ? r.w : r.y;
                    if (AB & 256) acc[m][n][e] = fmaf(f, sx, acc[m][n][e]);
                    else acc[m][n][e] = fmaf(fmaf(f, sx, nm), swf[n][e & 1], acc[m][n][e]);
                }
        };
        float4 rec[2];  // ring: scales of tiles j - 1, j (slot j & 1); slot 1 carries a stage's last tile
        float sw[4][2];  // weight scales; at the top of a stage still the previous stage's (deferred flush)
        for (int kc = 0; kc < nk; kc++) {
            const int stage = gsc % NST;
            if constexpr (MB) {
                const unsigned fb = mb0 + stage * 8, par = (gsc / NST) & 1;
                uint32_t ok;
                do {
                    asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                                 : "=r"(ok) : "r"(fb), "r"(par) : "memory");
                    if (NSL && !ok) __nanosleep(NSL);
                } while (!ok);
            } else {
                cp_async_wait<NST - 2>();
                __syncthreads();
            }
            bool nv = false;  // CSL: a next unit exists (read at kc = nk - 2)
            if constexpr (EP) {
                if (tid == 0 && kc == max(0, nk - (SEP ? 4 : 3))) ep_next = atomicAdd(ctr, 1);
                if (SEP && tid == 0 && kc == max(0, nk - 2)) sep_pub(nun + 1, ep_next);
                if (kc == nk - 1) {
                    if constexpr (SEP) {
                        ep_u = sep_get(nun + 1);
                    } else {
                        if (tid == 0) s_unit = ep_next;
                        __syncthreads();  // every warp is past stage nk - 2: its buffers may be refilled
                        ep_u = s_unit;
                    }
                    if (ep_u < total) {  // sources of the next unit (this unit's are dead now)
                        const int c_tile = tile, c_kb = kb, c_nk = nk, c_part = part, c_row0 = row0, c_tok0 = tok0;
                        const bool c_v0 = v0, c_v1 = v1;
                        decode(ep_u);
                        ep_nk = nk;
                        tile = c_tile; kb = c_kb; nk = c_nk; part = c_part; row0 = c_row0; tok0 = c_tok0; v0 = c_v0; v1 = c_v1;
                        if constexpr (SEP) {  // stage 0 now (its buffer held stage nk - 3), stage 1 mid-stage
                            if (ep_nk > 0) { load_w(); load_x(); }
                        } else {
#pragma unroll
                            for (int s2 = 0; s2 < NST - 1; s2++)
                                if (s2 < ep_nk) { if (s2 < NWB - 1) load_w(); load_x(); }
                        }
                    }
                }
            }
            if constexpr (CSL) {
                if (tid == 0 && kc == 1)
                    nxt = i8c_publish(nxt, nun + 1, ur0 + 16 + ((nun + 1) & 3) * 32, ur0 + ((nun + 1) & 3) * 4, total, full,
                                      parts, nkt, grp_rows, rb, (T + TB - 1) / TB, ctr);
                if (kc >= nk - 2) {
                    int f[7];
                    ring_read(nun + 1, f, kc == nk - 2);
                    nv = f[0] < total;
                    if (nv && kc == nk - 2) ptr_s(f[5], f[2]);  // weight-scale stream moves to the next unit
                }
            }
            if (kc + NWB - 1 < nk || (CSL && nv)) load_w();
            cp_async_commit();
            // B fragments of the whole stage: bw[sub][n][ks] for row tile n (0/1: rows 0-7 / 8-15 of
            // 16-row tile 0, 2/3: tile 1); afterwards qw is free for the next stage's weights
            uint32_t bw[WSM ? 1 : SUB][4][KS][2];
            if constexpr (!WSM) {
                constexpr uint32_t M4 = 0x0F0F0F0Fu, M4H = 0xF0F0F0F0u;
#pragma unroll
                for (int sub = 0; sub < SUB; sub++)
#pragma unroll
                for (int i = 0; i < 2; i++)
#pragma unroll
                    for (int ks = 0; ks < KS; ks++) {
                        const int s = sub * KS + ks;
                        const uint4 q = qw[2 * i + (s >> 1)];
                        const uint32_t w0 = (s & 1) ? q.z : q.x, w1 = (s & 1) ? q.w : q.y;
                        bw[sub][2 * i][ks][0] = and_v<M4>(w0);
                        bw[sub][2 * i][ks][1] = and_v<M4>(w1);
                        if constexpr (HS) {
                            bw[sub][2 * i + 1][ks][0] = andxor_v<M4H, 0x80808080u>(w0);
                            bw[sub][2 * i + 1][ks][1] = andxor_v<M4H, 0x80808080u>(w1);
                        } else if constexpr (HI) {
                            bw[sub][2 * i + 1][ks][0] = and_v<M4H>(w0);
                            bw[sub][2 * i + 1][ks][1] = and_v<M4H>(w1);
                        } else {
                            bw[sub][2 * i + 1][ks][0] = (w0 >> 4) & M4;
                            bw[sub][2 * i + 1][ks][1] = (w1 >> 4) & M4;
                        }
                    }
            }
            if (kc + 1 < nk) {
                load_wreg();
            } else if (EP && ep_u < total) {  // weight registers: stage 0 of the next unit
                load_wreg();
            } else if (CSL && nv) {  // weight registers: first stage of the next unit
                int f[7];
                ring_read(nun + 1, f, false);
                ptr_q(f[5], f[2]);
                load_wreg();
            }
            const unsigned xa = a_lane + stage * XST, ra = r_lane + stage * RST;
            uint4 mq;
            if constexpr (HS) mq = *mq_s;
            uint32_t af[2][KS][4];  // PF: A fragments of tiles j (slot j & 1) and j + 1
            auto load_a = [&](int jj, uint32_t (&ad)[KS][4]) {
#pragma unroll
                for (int ks = 0; ks < KS; ks++)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(ad[ks][0]), "=r"(ad[ks][1]), "=r"(ad[ks][2]), "=r"(ad[ks][3])
                                 : "r"(xa + (jj % MT) * 16 * kXRow + ((jj / MT) * KS + ks) * 32));
            };
            if constexpr (PF) load_a(0, af[0]);
#pragma unroll
            for (int sub = 0; sub < SUB; sub++) {
                uint32_t bws[4][KS][2];  // WSM: this sub-group's B fragments, unpacked from shared memory
                if constexpr (WSM) {
                    constexpr uint32_t M4 = 0x0F0F0F0Fu, M4H = 0xF0F0F0F0u;
                    const char* wb = smb + (wsm0 - sm0) + ((stage * 8 + warp) * 4 * 32 + lane) * 16;
#pragma unroll
                    for (int i = 0; i < 2; i++)
#pragma unroll
                        for (int ks = 0; ks < KS; ks++) {
                            const int s = sub * KS + ks;
                            const uint4 q = *reinterpret_cast<const uint4*>(wb + (2 * i + (s >> 1)) * 32 * 16);
                            const uint32_t w0 = (s & 1) ? q.z : q.x, w1 = (s & 1) ? q.w : q.y;
                            bws[2 * i][ks][0] = and_v<M4>(w0);
                            bws[2 * i][ks][1] = and_v<M4>(w1);
                            if constexpr (HS) {
                                bws[2 * i + 1][ks][0] = andxor_v<M4H, 0x80808080u>(w0);
                                bws[2 * i + 1][ks][1] = andxor_v<M4H, 0x80808080u>(w1);
                            } else {
                                bws[2 * i + 1][ks][0] = (w0 >> 4) & M4;
                                bws[2 * i + 1][ks][1] = (w1 >> 4) & M4;
                            }
                        }
                }
                auto bwv = [&](int n, int ks, int h) -> uint32_t { return WSM ? bws[n][ks][h] : bw[WSM ? 0 : sub][n][ks][h]; };
#pragma unroll
                for (int m = 0; m < MT; m++) {
                    const int j = sub * MT + m;
                    const unsigned rm = ra + (m * BLK + sub * KN * 8) * 16;
                    const float4* rp = reinterpret_cast<const float4*>(smb + (rm - sm0));
                    float4 cq, cqh;
                    if (AB & 32) {
                        cq = make_float4(__int_as_float(kMagicBits), __int_as_float(kMagicBits), __int_as_float(kMagicBits + j), __int_as_float(kMagicBits));
                        cqh = cq;
                        rec[j & 1] = make_float4(1e-3f * (j + 1), -kMagic * 1e-3f, 2e-3f, -kMagic * 2e-3f);
                    } else {
                        cq = rp[0];
                        cqh = HI ? rp[8] : cq;
                        rec[j & 1] = rp[(KN - 1) * 8];
                    }
                    uint32_t (*cj)[4] = cc[C1 ? 0 : (j & 1)];
                    if (PF && j + 1 < SUB * MT) load_a(j + 1, af[(j + 1) & 1]);
#pragma unroll
                    for (int ks = 0; ks < KS; ks++) {
                        uint32_t a[4];
                        const int s = sub * KS + ks;
                        if constexpr (PF) {
#pragma unroll
                            for (int q = 0; q < 4; q++) a[q] = af[j & 1][ks][q];
                        } else if (AB & 16) {
                            a[0] = 0x01010101u * (m + 1) + s; a[1] = 0x02020202u + kc; a[2] = 0x03030303u + sub; a[3] = 0x04040404u + j;
                        } else {
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                         : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(xa + m * 16 * kXRow + s * 32));
                        }
#pragma unroll
                        for (int n = 0; n < 4; n++) {
                            if (HS && (n & 1)) {
                                if (ks == 0) mma_s8s8_initq(cj[n], a, bwv(n, ks, 0), bwv(n, ks, 1), mq);
                                else mma_s8(cj[n], a, bwv(n, ks, 0), bwv(n, ks, 1));
                            } else {
                                if (ks == 0) mma_s8u8_initq(cj[n], a, bwv(n, ks, 0), bwv(n, ks, 1), (n & 1) ? cqh : cq);
                                else mma_s8u8(cj[n], a, bwv(n, ks, 0), bwv(n, ks, 1));
                            }
                        }
                    }
                    if constexpr (C1) {
                        if (j == 0) load_sw(gsc, sw);
                        flush(m, cc[0], rec[j & 1], sw);
                    } else if (j == 0) {
                        if (kc > 0) flush(MT - 1, cc[1], rec[1], sw);
                        load_sw(gsc, sw);  // after the previous stage's last flush: no second register set
                    } else {
                        flush((j - 1) % MT, cc[(j - 1) & 1], rec[(j - 1) & 1], sw);
                    }
                    if (j == MT - 1) {  // next x stage, issued away from the barrier
                        if (CS2 || kc + NST - 1 < nk) {
                            load_x();
                        } else if (SEP && kc == nk - 1 && ep_u < total && ep_nk > 1) {  // next unit's stage 1
                            load_w();
                            load_x();
                        } else if (CSL && nv) {
                            if (kc == nk - 2) {
                                int f[7];
                                ring_read(nun + 1, f, false);
                                ptr_x(f[6] * TB, f[2]);
                            }
                            load_x();
                        }
                        cp_async_commit();
                    }
                }
            }
            if constexpr (MB) {  // this warp is done with the stage's buffer
                __syncwarp();
                if (lane == 0) {
                    uint64_t st;
                    asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(st) : "r"(mb0 + NST * 8 + stage * 8) : "memory");
                }
            }
            gsc++;
        }
        if (!C1 && nk > 0) flush(MT - 1, cc[C1 ? 0 : 1], rec[1], sw);
        const int e_part = part, e_tile = tile, e_row0 = row0, e_tok0 = tok0;
        const bool e_v0 = v0, e_v1 = v1;
        bool more;
        if constexpr (EP) {  // the next unit's first stages are in flight since the last stage's top
            more = ep_u < total;
            if (nk == 0) {  // (no last stage ran: fetch now)
                if constexpr (SEP) {
                    if (tid == 0) sep_pub(nun + 1, atomicAdd(ctr, 1));
                    ep_u = sep_get(nun + 1);
                } else {
                    if (tid == 0) s_unit = atomicAdd(ctr, 1);
                    __syncthreads();
                    ep_u = s_unit;
                }
                more = ep_u < total;
                if (more) { decode(ep_u); prologue(); }
                ep_u = total;  // unit variables already set
            }
            if constexpr (SEP) nun++;
        } else if constexpr (CS2) {  // the next unit's first stages are already in flight
            int f[7];
            cs_get(nun + 1, f);
            more = f[0] < total;
            if (more) set_unit(f[1], f[2], f[3], f[4], f[5], f[6]);
            nun++;
        } else if constexpr (CSL) {  // the next unit's first stages are already in flight
            int f[7];
            ring_read(nun + 1, f, true);
            more = f[0] < total;
            if (more) set_unit(f[1], f[2], f[3], f[4], f[5], f[6]);
            nun++;
        } else {
            cp_async_wait<0>();
            __syncthreads();
            if (tid == 0) s_unit = atomicAdd(ctr, 1);
            __syncthreads();
            more = s_unit < total;
            if (more) {
                decode(s_unit);
                prologue();
            }
        }

        if (AB & 512) {
            float sacc = 0.f;
#pragma unroll
            for (int m = 0; m < MT; m++)
#pragma unroll
                for (int n = 0; n < 4; n++)
#pragma unroll
                    for (int e = 0; e < 4; e++) sacc += acc[m][n][e];
            if (sacc == 12345.678f) c[tid] = sacc;
        } else if (e_part >= 0) {
            float* pw = wsp + ((size_t)(e_tile - full) * parts + e_part) * ROWS * TB;
#pragma unroll
            for (int m = 0; m < MT; m++)
#pragma unroll
                for (int n = 0; n < 4; n++) {
                    const int lt = tokw + m * 16 + g, lr = wr * 32 + n * 8 + 2 * t;
                    *reinterpret_cast<float2*>(pw + (size_t)lt * ROWS + lr) = make_float2(acc[m][n][0], acc[m][n][1]);
                    *reinterpret_cast<float2*>(pw + (size_t)(lt + 8) * ROWS + lr) = make_float2(acc[m][n][2], acc[m][n][3]);
                }
            if constexpr (SKF) {  // the block finishing the tile's last part sums all parts (order p = 0 .. parts - 1)
                __threadfence();
                __syncthreads();
                if (tid == 0) s_skf = atomicAdd(ctr + 1 + (e_tile - full), 1) == parts - 1;
                __syncthreads();
                if (s_skf) {
                    __threadfence();
                    const int rbase = e_row0 - wr * 32, tbase = e_tok0;
                    const float* pt = wsp + (size_t)(e_tile - full) * parts * ROWS * TB;
                    const size_t ps = (size_t)ROWS * TB;
                    if (glu) {
                        bf16* act = reinterpret_cast<bf16*>(c);
                        for (int i = tid; i < TB * (ROWS / 2); i += KTH) {
                            const int lt = i / (ROWS / 2), o = i % (ROWS / 2), lr = (o / 8) * 16 + o % 8;
                            const int tok = tbase + lt;
                            if (tok >= T || rbase + lr >= N) continue;
                            float gv = 0.f, uv = 0.f;
                            for (int p = 0; p < parts; p++) {
                                gv += __ldcg(pt + p * ps + (size_t)lt * ROWS + lr);
                                uv += __ldcg(pt + p * ps + (size_t)lt * ROWS + lr + 8);
                            }
                            act[(size_t)tok * ldc + rbase / 2 + o] = __float2bfloat16(gv / (1.f + __expf(-gv)) * uv);
                        }
                    } else {
                        for (int i = tid; i < TB * ROWS; i += KTH) {
                            const int lt = i / ROWS, o = i % ROWS, tok = tbase + lt;
                            if (tok >= T || rbase + o >= N) continue;
                            float v = 0.f;
                            for (int p = 0; p < parts; p++) v += __ldcg(pt + p * ps + (size_t)lt * ROWS + o);
                            if (o16) reinterpret_cast<bf16*>(c)[(size_t)tok * ldc + rbase + o] = __float2bfloat16(v);
                            else c[(size_t)tok * ldc + rbase + o] = v;
                        }
                    }
                }
            }
        } else if (glu && gq) {
            // GLU + int8 quantization of the activations for the next (down) GEMM, G = 64: the block's 128
            // activation columns are one 128-k group, warps 4j..4j+3 hold sub-group j; lane (g, t) holds
            // columns 2t, 2t + 1 of the 8-column halves i = 0, 1 of its warp's 16 columns, which are
            // exactly the 4 bytes of word t of the MMA k permutation (k 2t, 2t + 8, 2t + 1, 2t + 9)
            bf16* act = reinterpret_cast<bf16*>(c);
            const int K2 = N / 2, sj = wr >> 2;
            bf162 av[MT][2][2];
            float am[MT][2];
#pragma unroll
            for (int m = 0; m < MT; m++)
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    float mx = 0.f;
#pragma unroll
                    for (int i = 0; i < 2; i++) {
                        const float g0 = acc[m][2 * i][2 * h], g1 = acc[m][2 * i][2 * h + 1];
                        const float u0 = acc[m][2 * i + 1][2 * h], u1 = acc[m][2 * i + 1][2 * h + 1];
                        av[m][h][i] = __floats2bfloat162_rn(g0 / (1.f + __expf(-g0)) * u0, g1 / (1.f + __expf(-g1)) * u1);
                        const float2 f = __bfloat1622float2(av[m][h][i]);
                        mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
                    }
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                    am[m][h] = mx;
                    if (t == 0) s_gred[0][m * 16 + g + h * 8][wr] = mx;
                }
            asm volatile("bar.sync %0, 128;" ::"r"(1 + sj) : "memory");
            int sm[MT][2];
#pragma unroll
            for (int m = 0; m < MT; m++)
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int lt = m * 16 + g + h * 8, tk = e_tok0 + lt;
                    const float* r4 = s_gred[0][lt] + 4 * sj;
                    const float mx = fmaxf(fmaxf(r4[0], r4[1]), fmaxf(r4[2], r4[3]));
                    const float sc = mx > 0.f ? __uint_as_float(__float_as_uint(__fdividef(mx, 127.f)) & ~3u) : 1.f;
                    const float inv = mx > 0.f ? __frcp_rn(sc) : 0.f;
                    const float2 f0 = __bfloat1622float2(av[m][h][0]), f1 = __bfloat1622float2(av[m][h][1]);
                    const int q0 = __float2int_rn(f0.x * inv), q1 = __float2int_rn(f1.x * inv);
                    const int q2 = __float2int_rn(f0.y * inv), q3 = __float2int_rn(f1.y * inv);
                    int sum = q0 + q1 + q2 + q3;
                    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
                    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
                    sm[m][h] = sum;
                    am[m][h] = sc;
                    if (tk < T) {
                        const int col = (e_row0 + 0 * 16) / 2;  // warp's first activation column
                        *reinterpret_cast<bf162*>(act + (size_t)tk * ldc + col + 2 * t) = av[m][h][0];
                        *reinterpret_cast<bf162*>(act + (size_t)tk * ldc + col + 8 + 2 * t) = av[m][h][1];
                        *reinterpret_cast<uint32_t*>(gq + (size_t)tk * K2 + col + 4 * t) =
                            (uint32_t)(q0 & 0xFF) | ((uint32_t)(q1 & 0xFF) << 8) | ((uint32_t)(q2 & 0xFF) << 16) |
                            ((uint32_t)(q3 & 0xFF) << 24);
                    }
                    if (t == 0) s_gred[1][lt][wr] = __int_as_float(sum);
                }
            asm volatile("bar.sync %0, 128;" ::"r"(1 + sj) : "memory");
            if ((wr & 3) == 0 && t == 0) {
#pragma unroll
                for (int m = 0; m < MT; m++)
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int lt = m * 16 + g + h * 8, tk = e_tok0 + lt;
                        const float* r4 = s_gred[1][lt] + 4 * sj;
                        const int sum = __float_as_int(r4[0]) + __float_as_int(r4[1]) + __float_as_int(r4[2]) + __float_as_int(r4[3]);
                        if (tk < T) i8v_rec_store<64, false>(gqs, tk, (e_row0 / 2) / 128, K2 / 128, sj, am[m][h], sum);
                    }
            }
            (void)sm;
        } else if (glu) {
            bf16* act = reinterpret_cast<bf16*>(c);
#pragma unroll
            for (int i = 0; i < 2; i++) {
                if (!(i == 0 ? e_v0 : e_v1)) continue;
                const int col = (e_row0 + i * 16) / 2 + 2 * t;
#pragma unroll
                for (int m = 0; m < MT; m++)
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int tk = e_tok0 + tokw + m * 16 + g + h * 8;
                        if (tk < T) {
                            const float g0 = acc[m][2 * i][2 * h], g1 = acc[m][2 * i][2 * h + 1];
                            const float u0 = acc[m][2 * i + 1][2 * h], u1 = acc[m][2 * i + 1][2 * h + 1];
                            *reinterpret_cast<bf162*>(act + (size_t)tk * ldc + col) = __floats2bfloat162_rn(
                                g0 / (1.f + __expf(-g0)) * u0, g1 / (1.f + __expf(-g1)) * u1);
                        }
                    }
            }
        } else if constexpr (HEADTOP) {
            // fused head epilogue: per (token, 256-row block) top-2 written to htmp[token][rbi]
            float* tv1 = reinterpret_cast<float*>(topb);                  // [TB][NWARPS]
            float* tv2 = tv1 + TB * NWARPS;
            int* ti1 = reinterpret_cast<int*>(tv2 + TB * NWARPS);
#pragma unroll
            for (int m = 0; m < MT; m++)
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    R3Top2 a = {-1e30f, -1e30f, 0x7fffffff};
#pragma unroll
                    for (int n = 0; n < 4; n++) {
                        const int r = e_row0 + n * 8 + 2 * t;
                        R3Top2 b0 = {acc[m][n][2 * h], -1e30f, r};
                        R3Top2 b1 = {acc[m][n][2 * h + 1], -1e30f, r + 1};
                        a = r3_top2_merge(a, b0);
                        a = r3_top2_merge(a, b1);
                    }
#pragma unroll
                    for (int o = 2; o > 0; o >>= 1) {
                        R3Top2 b;
                        b.v1 = __shfl_xor_sync(0xffffffffu, a.v1, o);
                        b.v2 = __shfl_xor_sync(0xffffffffu, a.v2, o);
                        b.i1 = __shfl_xor_sync(0xffffffffu, a.i1, o);
                        R3Top2 aa = (lane & o) ? a : b;
                        R3Top2 bb = (lane & o) ? b : a;
                        a = r3_top2_merge(aa, bb);
                    }
                    const int lt = tokw + m * 16 + g + h * 8;
                    if (t == 0 && lt < TB && e_tok0 + lt < T) {
                        tv1[lt * NWARPS + wr] = a.v1;
                        tv2[lt * NWARPS + wr] = a.v2;
                        ti1[lt * NWARPS + wr] = a.i1;
                    }
                }
            __syncthreads();
            if (tid < TB && e_tok0 + tid < T) {
                R3Top2 a = {-1e30f, -1e30f, 0x7fffffff};
#pragma unroll
                for (int w = 0; w < NWARPS; w++) {
                    R3Top2 b = {tv1[tid * NWARPS + w], tv2[tid * NWARPS + w], ti1[tid * NWARPS + w]};
                    a = r3_top2_merge(a, b);
                }
                const int rbi = e_row0 / ROWS;
                htmp[(size_t)(e_tok0 + tid) * hrb + rbi] = make_float4(a.v1, a.v2, __int_as_float(a.i1), 0.f);
            }
            __syncthreads();
        } else {
#pragma unroll
            for (int n = 0; n < 4; n++) {
                if (!((n < 2) ? e_v0 : e_v1)) continue;
                const int r = e_row0 + n * 8 + 2 * t;
#pragma unroll
                for (int m = 0; m < MT; m++)
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int tk = e_tok0 + tokw + m * 16 + g + h * 8;
                        if (tk < T) {
                            if (o16)
                                *reinterpret_cast<bf162*>(reinterpret_cast<bf16*>(c) + (size_t)tk * ldc + r) =
                                    __floats2bfloat162_rn(acc[m][n][2 * h], acc[m][n][2 * h + 1]);
                            else
                                *reinterpret_cast<float2*>(c + (size_t)tk * ldc + r) =
                                    make_float2(acc[m][n][2 * h], acc[m][n][2 * h + 1]);
                        }
                    }
            }
        }
        if (!more) break;
        if (EP && ep_u < total) decode(ep_u, false);  // unit variables of the next unit (sources already advanced)
    }
}


// ===== r3/draft host launcher: custom tile configs of the lib W4A8 kernel =====
struct R3GemmWs { int8_t* xq = nullptr; float* xsc = nullptr; float* wsp = nullptr; int* ctr = nullptr;
                  float4* htmp = nullptr; size_t htmp_n = 0;
                  int* htok = nullptr; float* hmrg = nullptr; size_t ht_n = 0;
                  size_t xq_n = 0, xsc_n = 0, wsp_n = 0; };
static R3GemmWs g_r3w;
static inline void r3_ws_need(size_t xq_bytes, size_t xsc_floats, size_t wsp_floats = 0) {
    if (xq_bytes > g_r3w.xq_n) {
        if (g_r3w.xq) cudaFree(g_r3w.xq);
        cudaMalloc(&g_r3w.xq, xq_bytes); g_r3w.xq_n = xq_bytes;
    }
    if (xsc_floats > g_r3w.xsc_n) {
        if (g_r3w.xsc) cudaFree(g_r3w.xsc);
        cudaMalloc(&g_r3w.xsc, xsc_floats * sizeof(float)); g_r3w.xsc_n = xsc_floats;
    }
    if (wsp_floats > g_r3w.wsp_n) {
        if (g_r3w.wsp) cudaFree(g_r3w.wsp);
        cudaMalloc(&g_r3w.wsp, wsp_floats * sizeof(float)); g_r3w.wsp_n = wsp_floats;
    }
    if (!g_r3w.ctr) cudaMalloc(&g_r3w.ctr, 64 * sizeof(int));
}
// stream-K split partial reduction: sums parts in fixed order p = 0..PARTS-1 and applies the
// GLU epilogue (silu(gate) * up, bf16) when glu. Partial layout matches r3_i8v_kernel's
// epilogue: [tile][part][TB][ROWS] (token-major within a tile).
template <int ROWS, int TB, int PARTS>
__global__ void r3_sk_reduce_kernel(const float* __restrict__ wsp, int n, int t, float* __restrict__ c,
                                    int ldc, bool glu, int grp_rows, int rb, int tbn) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int cols = glu ? (n >> 1) : n;
    size_t total = (size_t)t * cols;
    if ((size_t)idx >= total) return;
    int tk = idx / cols, o = idx - tk * cols;
    int tbi = tk / TB, lt = tk - tbi * TB;
    int rbi, lr, lr2 = 0;
    if (glu) {
        int grow = (o / 8) * 16 + (o % 8);
        rbi = grow / ROWS; lr = grow - rbi * ROWS; lr2 = lr + 8;
    } else {
        rbi = o / ROWS; lr = o - rbi * ROWS;
    }
    int GRP = grp_rows < rb ? grp_rows : rb;
    int grp = rbi / GRP;
    int gsz = rb - grp * GRP; if (gsz > GRP) gsz = GRP;
    int tile = grp * GRP * tbn + tbi * gsz + (rbi - grp * GRP);
    size_t ps = (size_t)ROWS * TB;
    const float* base = wsp + (size_t)tile * PARTS * ps + (size_t)lt * ROWS;
    float v = 0.f;
    for (int p = 0; p < PARTS; p++) v += base[(size_t)p * ps + lr];
    if (glu) {
        float u = 0.f;
        for (int p = 0; p < PARTS; p++) u += base[(size_t)p * ps + lr2];
        reinterpret_cast<bf16*>(c)[(size_t)tk * ldc + o] = __float2bfloat16(v / (1.f + __expf(-v)) * u);
    } else {
        c[(size_t)tk * ldc + o] = v;
    }
}
// full=tiles / parts=1 (no stream-K partial sums => deterministic, bit-identical row math to
// the library's no-split plans); persistent grid of at most one block per SM.
template <int WT, int TB, int KTH, int G, int PARTS = 1>
static void r3_gemm_i8(const void* dq, const void* ds, int n, int k, const bf16* x, float* c, int ldc,
                       int t, bool glu, cudaStream_t st) {
    static_assert(G == 32 || G == 64 || G == 128, "group");
    static_assert(PARTS >= 1 && PARTS <= 8, "parts");
    constexpr int HM = 2;                        // HS: signed high nibbles (VF=4 in the lib dispatch)
    constexpr int OPT = 1 | 4096 | 8192;         // MB | C1 | 32 ns mbarrier back-off (var 100)
    constexpr int NWARPS = KTH / 32;
    constexpr int WR = NWARPS / WT;
    constexpr int ROWS = 32 * WR;
    const int rb = (n + ROWS - 1) / ROWS, tb = (t + TB - 1) / TB;
    const int tiles = rb * tb;
    static int sms = 0;
    if (!sms) {
        int dev = 0; cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        if (sms <= 0) sms = 80;
    }
    const int units = PARTS == 1 ? tiles : tiles * PARTS;
    const int grid = units < sms ? units : sms;
    const size_t t16 = (size_t)((t + 15) / 16) * 16;
    const size_t wsp_floats = (PARTS == 1) ? 0 : (size_t)tiles * PARTS * ROWS * TB;
    r3_ws_need((size_t)t * k, t16 * i8v_rec_floats(k, G, false), wsp_floats);
    constexpr size_t smem = i8v_smem<WT, TB, G, HM, STAGES, OPT>();
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(r3_i8v_kernel<WT, TB, G, HM, 1, STAGES, OPT, KTH>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        attr = true;
    }
    x_to_i8_kernel<G, 2><<<t, 256, 0, st>>>(x, k, k, g_r3w.xq, g_r3w.xsc, g_r3w.ctr, 1);
    r3_i8v_kernel<WT, TB, G, HM, 1, STAGES, OPT, KTH><<<grid, KTH, smem, st>>>(
        (const uint4*)dq, (const bf16*)ds, n, k, g_r3w.xq, (const float4*)g_r3w.xsc, t, c, ldc, glu,
        g_r3w.ctr, PARTS == 1 ? nullptr : g_r3w.wsp, PARTS == 1 ? tiles : 0, PARTS, 8, nullptr, nullptr, false,
        nullptr, 0);
    if (PARTS > 1) {
        int cols = glu ? (n >> 1) : n;
        size_t total = (size_t)t * cols;
        r3_sk_reduce_kernel<ROWS, TB, PARTS><<<(int)((total + 255) / 256), 256, 0, st>>>(
            g_r3w.wsp, n, t, c, ldc, glu, 8, rb, tb);
    }
}
// final top-2 reduction over the rb row blocks per head row (256 threads scan rb entries)
__global__ void r3_head_top2_merge(const float4* __restrict__ htmp, int rb, int t,
                                   int* __restrict__ otok, float* __restrict__ omrg) {
    int row = blockIdx.x;
    if (row >= t) return;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    R3Top2 a = {-1e30f, -1e30f, 0x7fffffff};
    for (int j = tid; j < rb; j += blockDim.x) {
        const float4 q = htmp[(size_t)row * rb + j];
        R3Top2 b = {q.x, q.y, __float_as_int(q.z)};
        a = r3_top2_merge(a, b);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        R3Top2 b;
        b.v1 = __shfl_down_sync(0xffffffffu, a.v1, o);
        b.v2 = __shfl_down_sync(0xffffffffu, a.v2, o);
        b.i1 = __shfl_down_sync(0xffffffffu, a.i1, o);
        a = r3_top2_merge(a, b);
    }
    __shared__ float sv1[8], sv2[8];
    __shared__ int si1[8];
    if (lane == 0) { sv1[warp] = a.v1; sv2[warp] = a.v2; si1[warp] = a.i1; }
    __syncthreads();
    if (tid == 0) {
        R3Top2 r = {sv1[0], sv2[0], si1[0]};
#pragma unroll
        for (int w = 1; w < 8; w++) {
            R3Top2 b = {sv1[w], sv2[w], si1[w]};
            r = r3_top2_merge(r, b);
        }
        otok[row] = r.i1;
        omrg[row] = r.v1 - r.v2;
    }
}
// fused W4A8 head GEMM + per-row top-2 (no logits materialization): results in g_r3w.htok
// (raw vocab row index) / g_r3w.hmrg for rows 0..t-1. Default config WT=1 TB=32 KTH=256 G=64.
template <int WT, int TB, int KTH, int G>
static void r3_head_top2(const void* dq, const void* ds, int n, int k, const bf16* x, int t, cudaStream_t st) {
    constexpr int HM = 2;
    constexpr int OPT = 1 | 4096 | 8192;
    constexpr int NWARPS = KTH / 32;
    constexpr int WR = NWARPS / WT;
    constexpr int ROWS = 32 * WR;
    constexpr int TOPB = ((TB * NWARPS * 12 + 15) / 16) * 16;
    const int rb = n / ROWS;
    const int tb = (t + TB - 1) / TB;
    const int tiles = rb * tb;
    static int sms = 0;
    if (!sms) {
        int dev = 0; cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        if (sms <= 0) sms = 80;
    }
    const int grid = tiles < sms ? tiles : sms;
    const size_t t16 = (size_t)((t + 15) / 16) * 16;
    r3_ws_need((size_t)t * k, t16 * i8v_rec_floats(k, G, false));
    if ((size_t)t * rb > g_r3w.htmp_n) {
        if (g_r3w.htmp) cudaFree(g_r3w.htmp);
        cudaMalloc(&g_r3w.htmp, (size_t)t * rb * sizeof(float4));
        g_r3w.htmp_n = (size_t)t * rb;
    }
    if ((size_t)t > g_r3w.ht_n) {
        if (g_r3w.htok) { cudaFree(g_r3w.htok); cudaFree(g_r3w.hmrg); }
        cudaMalloc(&g_r3w.htok, (size_t)t * sizeof(int));
        cudaMalloc(&g_r3w.hmrg, (size_t)t * sizeof(float));
        g_r3w.ht_n = (size_t)t;
    }
    constexpr size_t smem = i8v_smem<WT, TB, G, HM, STAGES, OPT>() + TOPB;
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(r3_i8v_kernel<WT, TB, G, HM, 1, STAGES, OPT, KTH, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        attr = true;
    }
    x_to_i8_kernel<G, 2><<<t, 256, 0, st>>>(x, k, k, g_r3w.xq, g_r3w.xsc, g_r3w.ctr, 1);
    r3_i8v_kernel<WT, TB, G, HM, 1, STAGES, OPT, KTH, true><<<grid, KTH, smem, st>>>(
        (const uint4*)dq, (const bf16*)ds, n, k, g_r3w.xq, (const float4*)g_r3w.xsc, t, nullptr, n, false,
        g_r3w.ctr, nullptr, tiles, 1, 8, nullptr, nullptr, false, g_r3w.htmp, rb);
    r3_head_top2_merge<<<t, 256, 0, st>>>(g_r3w.htmp, rb, t, g_r3w.htok, g_r3w.hmrg);
}

}  // namespace r3g
