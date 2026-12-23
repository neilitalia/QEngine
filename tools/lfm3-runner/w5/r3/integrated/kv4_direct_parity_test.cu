// kv4_direct_parity_test.cu — synthetic parity + tiny timing checks for direct
// packed-4bit KV attention (W5/attn4). Includes the runner source with main renamed
// so we exercise the exact staged reference kernels vs the new direct kernels.
#define main lfm3_runner_main
#include "lfm3_mix_serveN.cu"
#undef main

#include <random>
#include <vector>
#include <cstring>

static std::mt19937 rng(1234567u);
static float rndf(float a, float b) { return a + (b - a) * (rng() / (float)0xffffffffu); }
static uint16_t f2bf16_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)(u >> 16); }
static float bf16bits_to_f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }

static void fill_packed_host(std::vector<uint8_t>& buf, int S) {
    buf.assign((size_t)S * NKV * KV4_ROW, 0);
    for (int s = 0; s < S; s++)
        for (int kv = 0; kv < NKV; kv++) {
            uint8_t* row = &buf[((size_t)s * NKV + kv) * KV4_ROW];
            for (int i = 0; i < 64; i++) row[i] = (uint8_t)(rng() & 0xff);
            for (int g = 0; g < 4; g++) {
                uint16_t hb = (uint16_t)(0x2000 | (rng() & 0x0fff));  // positive fp16 scale ~0.008..0.016
                memcpy(row + 64 + 2 * g, &hb, 2);
            }
        }
}

struct CaseRes { float max_abs, mean_abs; long exact, total; int packed_diff; };

static void compare_out(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b,
                        float& max_abs, float& mean_abs, long& exact, long& total) {
    max_abs = 0.f; double sum = 0; exact = 0; total = (long)a.size();
    for (size_t i = 0; i < a.size(); i++) {
        if (a[i] == b[i]) exact++;
        float fa = bf16bits_to_f(a[i]), fb = bf16bits_to_f(b[i]);
        float d = fabsf(fa - fb);
        if (d > max_abs) max_abs = d;
        sum += d;
    }
    mean_abs = (float)(sum / (double)(total ? total : 1));
}

// Run one small-T (T<=8) parity case.
static void run_small_case(int S, int p0, int T) {
    printf("== small path S=%d p0=%d T=%d ==\n", S, p0, T);
    size_t pk_bytes = (size_t)S * NKV * KV4_ROW;
    std::vector<uint8_t> hpk0, hpk1;
    fill_packed_host(hpk0, S);
    hpk1 = hpk0;

    std::vector<float> hfbase((size_t)T * QKVG_N);
    for (auto& v : hfbase) v = rndf(-1.5f, 1.5f);
    std::vector<uint16_t> hqw(HD), hkw(HD);
    for (int i = 0; i < HD; i++) { hqw[i] = f2bf16_bits(rndf(0.5f, 1.5f)); hkw[i] = f2bf16_bits(rndf(0.5f, 1.5f)); }
    std::vector<float> hinvf(64);
    for (int i = 0; i < 64; i++) hinvf[i] = 1.0f / powf(10000.f, (2.0f * (float)(i % 64)) / 128.0f);

    bf16 *d_kc_ref, *d_vc_ref, *d_kc_dir, *d_vc_dir, *d_sk, *d_sv, *d_qw, *d_kw, *d_qbuf;
    bf16 *d_out_ref, *d_out_dir;
    float *d_fb, *d_invf;
    int *d_p0;
    size_t st_bytes = (size_t)S * NKV * HD * 2;
    CK(cudaMalloc(&d_kc_ref, pk_bytes)); CK(cudaMalloc(&d_vc_ref, pk_bytes));
    CK(cudaMalloc(&d_kc_dir, pk_bytes)); CK(cudaMalloc(&d_vc_dir, pk_bytes));
    CK(cudaMalloc(&d_sk, st_bytes)); CK(cudaMalloc(&d_sv, st_bytes));
    CK(cudaMemcpy(d_kc_ref, hpk0.data(), pk_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vc_ref, hpk0.data(), pk_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kc_dir, hpk1.data(), pk_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vc_dir, hpk1.data(), pk_bytes, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_fb, (size_t)T * QKVG_N * 4)); CK(cudaMemcpy(d_fb, hfbase.data(), (size_t)T * QKVG_N * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_qw, HD * 2)); CK(cudaMemcpy(d_qw, hqw.data(), HD * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_kw, HD * 2)); CK(cudaMemcpy(d_kw, hkw.data(), HD * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_invf, 64 * 4)); CK(cudaMemcpy(d_invf, hinvf.data(), 64 * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_qbuf, (size_t)T * NHEADS * HD * 2));
    CK(cudaMalloc(&d_out_ref, (size_t)T * HID * 2)); CK(cudaMalloc(&d_out_dir, (size_t)T * HID * 2));
    CK(cudaMalloc(&d_p0, 4)); CK(cudaMemcpy(d_p0, &p0, 4, cudaMemcpyHostToDevice));

    // Staged reference: prep -> dequant -> k_attn_small<1> (staging-based)
    k_attn_prep_batch<<<dim3(20, T), 128>>>(d_fb, d_qw, d_kw, d_invf, 1, d_p0, d_kc_ref, d_vc_ref, d_qbuf, S);
    k_kv4_dequant_layer<<<1024, 256>>>(d_sk, d_sv, d_kc_ref, d_vc_ref, S, d_p0, T);
    k_attn_small<1><<<dim3(NHEADS, 1), 256>>>(d_qbuf, d_fb, 1, d_p0, T, d_sk, d_sv, d_out_ref, S, d_qw, d_kw, d_invf, nullptr);
    // Direct: single fused kernel, packed rows written internally
    k_attn_kv4_direct_small<<<dim3(NHEADS, 1), 256>>>(d_qbuf, d_fb, 1, d_p0, T, d_kc_dir, d_vc_dir, d_out_dir, S, d_qw, d_kw, d_invf, nullptr);
    CK(cudaDeviceSynchronize());
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { printf("  CUDA ERROR: %s\n", cudaGetErrorString(err)); exit(2); }

    size_t nbytes = (size_t)T * NHEADS * HD * 2;
    std::vector<uint16_t> ho_ref((size_t)T * HID), ho_dir((size_t)T * HID);
    CK(cudaMemcpy(ho_ref.data(), d_out_ref, (size_t)T * HID * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ho_dir.data(), d_out_dir, (size_t)T * HID * 2, cudaMemcpyDeviceToHost));
    float max_abs, mean_abs; long exact, total;
    compare_out(ho_ref, ho_dir, max_abs, mean_abs, exact, total);
    // packed row parity for the current chunk positions
    std::vector<uint8_t> hk0((size_t)S * NKV * KV4_ROW), hk1((size_t)S * NKV * KV4_ROW);
    CK(cudaMemcpy(hk0.data(), d_kc_ref, pk_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hk1.data(), d_kc_dir, pk_bytes, cudaMemcpyDeviceToHost));
    int kdiff = 0;
    for (int t = 0; t < T; t++) {
        size_t off = (size_t)(p0 + t) * NKV * KV4_ROW;
        for (size_t i = 0; i < (size_t)NKV * KV4_ROW; i++) if (hk0[off + i] != hk1[off + i]) kdiff++;
    }
    std::vector<uint8_t> hv0((size_t)S * NKV * KV4_ROW), hv1((size_t)S * NKV * KV4_ROW);
    CK(cudaMemcpy(hv0.data(), d_vc_ref, pk_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hv1.data(), d_vc_dir, pk_bytes, cudaMemcpyDeviceToHost));
    int vdiff = 0;
    for (int t = 0; t < T; t++) {
        size_t off = (size_t)(p0 + t) * NKV * KV4_ROW;
        for (size_t i = 0; i < (size_t)NKV * KV4_ROW; i++) if (hv0[off + i] != hv1[off + i]) vdiff++;
    }
    printf("  out: max_abs=%.6g mean_abs=%.6g exact=%ld/%ld  packedK_diff=%d packedV_diff=%d  %s\n",
           max_abs, mean_abs, exact, total, kdiff, vdiff,
           (max_abs <= 1e-2f && kdiff == 0 && vdiff == 0) ? "PASS" : "FAIL");
    cudaFree(d_kc_ref); cudaFree(d_vc_ref); cudaFree(d_kc_dir); cudaFree(d_vc_dir);
    cudaFree(d_sk); cudaFree(d_sv); cudaFree(d_fb); cudaFree(d_qw); cudaFree(d_kw);
    cudaFree(d_invf); cudaFree(d_qbuf); cudaFree(d_out_ref); cudaFree(d_out_dir); cudaFree(d_p0);
}

// Multi-slot batched parity case: new head-packed smallT kernel vs per-slot staged reference.
static void run_smallN_case(int S, int N, const std::vector<int>& p0s, int T) {
    printf("== smallN path S=%d N=%d T=%d p0=[%d..%d] ==\n", S, N, T, p0s.front(), p0s.back());
    const size_t pk_one = (size_t)S * NKV * KV4_ROW;
    std::vector<uint8_t> hpk((size_t)N * pk_one);
    { std::vector<uint8_t> tmp; for (int s = 0; s < N; s++) { fill_packed_host(tmp, S); memcpy(&hpk[(size_t)s * pk_one], tmp.data(), pk_one); } }
    std::vector<float> hfbase((size_t)N * T * QKVG_N);
    for (auto& v : hfbase) v = rndf(-1.5f, 1.5f);
    std::vector<uint16_t> hqw(HD), hkw(HD);
    for (int i = 0; i < HD; i++) { hqw[i] = f2bf16_bits(rndf(0.5f, 1.5f)); hkw[i] = f2bf16_bits(rndf(0.5f, 1.5f)); }
    std::vector<float> hinvf(64);
    for (int i = 0; i < 64; i++) hinvf[i] = 1.0f / powf(10000.f, (2.0f * (float)(i % 64)) / 128.0f);

    bf16 *d_kc_ref, *d_vc_ref, *d_kc_dir, *d_vc_dir, *d_sk, *d_sv, *d_qw, *d_kw, *d_qbuf;
    bf16 *d_out_ref, *d_out_dir, *d_out_one;
    float *d_fb, *d_invf; int *d_p0arr, *d_p0one;
    bf16 **h_kc_ptrs, **h_vc_ptrs, **d_kc_ptrs, **d_vc_ptrs;
    size_t st_bytes = (size_t)S * NKV * HD * 2;
    CK(cudaMalloc(&d_kc_ref, pk_one * N)); CK(cudaMalloc(&d_vc_ref, pk_one * N));
    CK(cudaMalloc(&d_kc_dir, pk_one * N)); CK(cudaMalloc(&d_vc_dir, pk_one * N));
    CK(cudaMalloc(&d_sk, st_bytes)); CK(cudaMalloc(&d_sv, st_bytes));
    CK(cudaMemcpy(d_kc_ref, hpk.data(), pk_one * N, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vc_ref, hpk.data(), pk_one * N, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kc_dir, hpk.data(), pk_one * N, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vc_dir, hpk.data(), pk_one * N, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_fb, (size_t)N * T * QKVG_N * 4)); CK(cudaMemcpy(d_fb, hfbase.data(), (size_t)N * T * QKVG_N * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_qw, HD * 2)); CK(cudaMemcpy(d_qw, hqw.data(), HD * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_kw, HD * 2)); CK(cudaMemcpy(d_kw, hkw.data(), HD * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_invf, 64 * 4)); CK(cudaMemcpy(d_invf, hinvf.data(), 64 * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_qbuf, (size_t)T * NHEADS * HD * 2));
    CK(cudaMalloc(&d_out_ref, (size_t)N * T * HID * 2)); CK(cudaMalloc(&d_out_dir, (size_t)N * T * HID * 2));
    CK(cudaMalloc(&d_out_one, (size_t)T * HID * 2));
    CK(cudaMalloc(&d_p0arr, N * 4)); CK(cudaMemcpy(d_p0arr, p0s.data(), N * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_p0one, 4)); CK(cudaMemcpy(d_p0one, &p0s[0], 4, cudaMemcpyHostToDevice));
    CK(cudaHostAlloc(&h_kc_ptrs, N * sizeof(bf16*), cudaHostAllocDefault));
    CK(cudaHostAlloc(&h_vc_ptrs, N * sizeof(bf16*), cudaHostAllocDefault));
    for (int s = 0; s < N; s++) {
        h_kc_ptrs[s] = d_kc_dir + (size_t)s * S * NKV * (KV4_ROW / 2);
        h_vc_ptrs[s] = d_vc_dir + (size_t)s * S * NKV * (KV4_ROW / 2);
    }
    CK(cudaMalloc((void**)&d_kc_ptrs, N * sizeof(bf16*)));
    CK(cudaMalloc((void**)&d_vc_ptrs, N * sizeof(bf16*)));
    CK(cudaMemcpy(d_kc_ptrs, h_kc_ptrs, N * sizeof(bf16*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vc_ptrs, h_vc_ptrs, N * sizeof(bf16*), cudaMemcpyHostToDevice));

    for (int s = 0; s < N; s++) {
        bf16* kc_s = d_kc_ref + (size_t)s * S * NKV * (KV4_ROW / 2);
        bf16* vc_s = d_vc_ref + (size_t)s * S * NKV * (KV4_ROW / 2);
        const float* fb_s = d_fb + (size_t)s * T * QKVG_N;
        k_attn_prep_batch<<<dim3(20, T), 128>>>(fb_s, d_qw, d_kw, d_invf, 1, d_p0arr + s, kc_s, vc_s, d_qbuf, S);
        k_kv4_dequant_layer<<<1024, 256>>>(d_sk, d_sv, kc_s, vc_s, S, d_p0arr + s, T);
        k_attn_small<1><<<dim3(NHEADS, 1), 256>>>(d_qbuf, fb_s, 1, d_p0arr + s, T, d_sk, d_sv,
                                                 d_out_ref + (size_t)s * T * HID, S, d_qw, d_kw, d_invf, nullptr);
    }
    if (T <= 4)
        k_attn_kv4_direct_smallT<4, true><<<dim3(NHEADS / 4, N), 256>>>(d_fb, d_p0arr, nullptr, T,
            nullptr, nullptr, d_kc_ptrs, d_vc_ptrs, d_out_dir, S, d_qw, d_kw, d_invf, nullptr, 0);
    else
        k_attn_kv4_direct_smallT<2, true><<<dim3(NHEADS / 2, N), 256>>>(d_fb, d_p0arr, nullptr, T,
            nullptr, nullptr, d_kc_ptrs, d_vc_ptrs, d_out_dir, S, d_qw, d_kw, d_invf, nullptr, 0);
    // single-slot wrapper on slot 0 (writes into d_kc_ref slot0 / separate out buffer)
    bf16* kc0 = d_kc_ref;
    bf16* vc0 = d_vc_ref;
    if (T <= 4)
        k_attn_kv4_direct_smallT<4, false><<<dim3(NHEADS / 4, 1), 256>>>(d_fb, nullptr, d_p0one, T,
            kc0, vc0, nullptr, nullptr, d_out_one, S, d_qw, d_kw, d_invf, nullptr, 0);
    else
        k_attn_kv4_direct_smallT<2, false><<<dim3(NHEADS / 2, 1), 256>>>(d_fb, nullptr, d_p0one, T,
            kc0, vc0, nullptr, nullptr, d_out_one, S, d_qw, d_kw, d_invf, nullptr, 0);
    CK(cudaDeviceSynchronize());
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { printf("  CUDA ERROR: %s\n", cudaGetErrorString(err)); exit(2); }

    std::vector<uint16_t> ho_ref((size_t)N * T * HID), ho_dir((size_t)N * T * HID), ho_one((size_t)T * HID);
    CK(cudaMemcpy(ho_ref.data(), d_out_ref, (size_t)N * T * HID * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ho_dir.data(), d_out_dir, (size_t)N * T * HID * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ho_one.data(), d_out_one, (size_t)T * HID * 2, cudaMemcpyDeviceToHost));
    float max_abs, mean_abs; long exact, total;
    compare_out(ho_ref, ho_dir, max_abs, mean_abs, exact, total);
    float max1, mean1; long ex1, tot1;
    compare_out(std::vector<uint16_t>(ho_ref.begin(), ho_ref.begin() + (size_t)T * HID), ho_one, max1, mean1, ex1, tot1);
    std::vector<uint8_t> hk0(pk_one * N), hk1(pk_one * N), hv0(pk_one * N), hv1(pk_one * N);
    CK(cudaMemcpy(hk0.data(), d_kc_ref, pk_one * N, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hk1.data(), d_kc_dir, pk_one * N, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hv0.data(), d_vc_ref, pk_one * N, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hv1.data(), d_vc_dir, pk_one * N, cudaMemcpyDeviceToHost));
    int kdiff = 0, vdiff = 0;
    for (int s = 0; s < N; s++)
        for (int t = 0; t < T; t++) {
            size_t off = (size_t)s * pk_one + (size_t)(p0s[s] + t) * NKV * KV4_ROW;
            for (size_t i = 0; i < (size_t)NKV * KV4_ROW; i++) {
                if (hk0[off + i] != hk1[off + i]) kdiff++;
                if (hv0[off + i] != hv1[off + i]) vdiff++;
            }
        }
    printf("  out: max_abs=%.6g mean_abs=%.6g exact=%ld/%ld  single_slot: exact=%ld/%ld  packedK_diff=%d packedV_diff=%d  %s\n",
           max_abs, mean_abs, exact, total, ex1, tot1, kdiff, vdiff,
           (max_abs <= 1e-2f && max1 <= 1e-2f && kdiff == 0 && vdiff == 0) ? "PASS" : "FAIL");
    if (ex1 != tot1) {
        printf("  single mismatch by token x head (exact/128):\n");
        for (int tk = 0; tk < T; tk++) {
            printf("    tok%d:", tk);
            for (int h = 0; h < NHEADS; h++) {
                int ex = 0;
                for (int d = 0; d < HD; d++) {
                    size_t idx = (size_t)tk * HID + h * HD + d;
                    if (ho_one[idx] == ho_ref[idx]) ex++;
                }
                printf(" %3d", ex);
            }
            printf("\n");
        }
    }
    cudaFree(d_kc_ref); cudaFree(d_vc_ref); cudaFree(d_kc_dir); cudaFree(d_vc_dir);
    cudaFree(d_sk); cudaFree(d_fb); cudaFree(d_qw); cudaFree(d_kw);
    cudaFree(d_invf); cudaFree(d_qbuf); cudaFree(d_out_ref); cudaFree(d_out_dir); cudaFree(d_out_one);
    cudaFree(d_p0arr); cudaFree(d_p0one); cudaFree(d_kc_ptrs); cudaFree(d_vc_ptrs);
    cudaFreeHost(h_kc_ptrs); cudaFreeHost(h_vc_ptrs);
}

// Synthetic timing: per-slot loop of direct_small vs unified batched/head-packed smallT.
static void run_smallN_timing(int S, int N, int p0, int T, const char* label) {
    printf("== timing: %s S=%d N=%d p0=%d T=%d ==\n", label, S, N, p0, T);
    const size_t pk_one = (size_t)S * NKV * KV4_ROW;
    std::vector<uint8_t> hpk((size_t)N * pk_one);
    { std::vector<uint8_t> tmp; for (int s = 0; s < N; s++) { fill_packed_host(tmp, S); memcpy(&hpk[(size_t)s * pk_one], tmp.data(), pk_one); } }
    std::vector<float> hfbase((size_t)N * T * QKVG_N);
    for (auto& v : hfbase) v = rndf(-1.5f, 1.5f);
    std::vector<uint16_t> hqw(HD), hkw(HD);
    for (int i = 0; i < HD; i++) { hqw[i] = f2bf16_bits(rndf(0.5f, 1.5f)); hkw[i] = f2bf16_bits(rndf(0.5f, 1.5f)); }
    std::vector<float> hinvf(64);
    for (int i = 0; i < 64; i++) hinvf[i] = 1.0f / powf(10000.f, (2.0f * (float)(i % 64)) / 128.0f);
    std::vector<int> hp0(N, p0);
    bf16 *d_kc, *d_vc, *d_qw, *d_kw, *d_out; float *d_fb, *d_invf; int *d_p0arr, *d_p0one;
    bf16 **h_ptrs, **d_kc_ptrs, **d_vc_ptrs;
    CK(cudaMalloc(&d_kc, pk_one * N)); CK(cudaMalloc(&d_vc, pk_one * N));
    CK(cudaMemcpy(d_kc, hpk.data(), pk_one * N, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vc, hpk.data(), pk_one * N, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_fb, (size_t)N * T * QKVG_N * 4)); CK(cudaMemcpy(d_fb, hfbase.data(), (size_t)N * T * QKVG_N * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_qw, HD * 2)); CK(cudaMemcpy(d_qw, hqw.data(), HD * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_kw, HD * 2)); CK(cudaMemcpy(d_kw, hkw.data(), HD * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_invf, 64 * 4)); CK(cudaMemcpy(d_invf, hinvf.data(), 64 * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_out, (size_t)N * T * HID * 2));
    CK(cudaMalloc(&d_p0arr, N * 4)); CK(cudaMemcpy(d_p0arr, hp0.data(), N * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_p0one, 4)); CK(cudaMemcpy(d_p0one, &p0, 4, cudaMemcpyHostToDevice));
    CK(cudaHostAlloc(&h_ptrs, N * sizeof(bf16*), cudaHostAllocDefault));
    for (int s = 0; s < N; s++) h_ptrs[s] = d_kc + (size_t)s * S * NKV * (KV4_ROW / 2);
    CK(cudaMalloc((void**)&d_kc_ptrs, N * sizeof(bf16*))); CK(cudaMemcpy(d_kc_ptrs, h_ptrs, N * sizeof(bf16*), cudaMemcpyHostToDevice));
    for (int s = 0; s < N; s++) h_ptrs[s] = d_vc + (size_t)s * S * NKV * (KV4_ROW / 2);
    CK(cudaMalloc((void**)&d_vc_ptrs, N * sizeof(bf16*))); CK(cudaMemcpy(d_vc_ptrs, h_ptrs, N * sizeof(bf16*), cudaMemcpyHostToDevice));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    auto tm = [&](auto fn, int it) {
        for (int i = 0; i < 2; i++) fn();
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(a));
        for (int i = 0; i < it; i++) fn();
        CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        float ms; cudaEventElapsedTime(&ms, a, b);
        return ms * 1000.0f / it;
    };
    float t_old, t_new;
    if (N == 1) {
        t_old = tm([&]{
            k_attn_kv4_direct_small<<<dim3(NHEADS, 1), 256>>>(d_out, d_fb, 1, d_p0one, T,
                d_kc, d_vc, d_out, S, d_qw, d_kw, d_invf, nullptr);
        }, 20);
        t_new = (T <= 4) ? tm([&]{
            k_attn_kv4_direct_smallT<4, false><<<dim3(NHEADS / 4, 1), 256>>>(d_fb, nullptr, d_p0one, T,
                d_kc, d_vc, nullptr, nullptr, d_out, S, d_qw, d_kw, d_invf, nullptr, 0);
        }, 20) : tm([&]{
            k_attn_kv4_direct_smallT<2, false><<<dim3(NHEADS / 2, 1), 256>>>(d_fb, nullptr, d_p0one, T,
                d_kc, d_vc, nullptr, nullptr, d_out, S, d_qw, d_kw, d_invf, nullptr, 0);
        }, 20);
    } else {
        t_old = tm([&]{
            for (int s = 0; s < N; s++) {
                k_attn_kv4_direct_small<<<dim3(NHEADS, 1), 256>>>(d_out, d_fb + (size_t)s * T * QKVG_N, 1,
                    d_p0arr + s, T, d_kc + (size_t)s * S * NKV * (KV4_ROW / 2), d_vc + (size_t)s * S * NKV * (KV4_ROW / 2),
                    d_out + (size_t)s * T * HID, S, d_qw, d_kw, d_invf, nullptr);
            }
        }, 20);
        t_new = (T <= 4) ? tm([&]{
            k_attn_kv4_direct_smallT<4, true><<<dim3(NHEADS / 4, N), 256>>>(d_fb, d_p0arr, nullptr, T,
                nullptr, nullptr, d_kc_ptrs, d_vc_ptrs, d_out, S, d_qw, d_kw, d_invf, nullptr, 0);
        }, 20) : tm([&]{
            k_attn_kv4_direct_smallT<2, true><<<dim3(NHEADS / 2, N), 256>>>(d_fb, d_p0arr, nullptr, T,
                nullptr, nullptr, d_kc_ptrs, d_vc_ptrs, d_out, S, d_qw, d_kw, d_invf, nullptr, 0);
        }, 20);
    }
    printf("  per-layer: old_loop=%.1f us  batched=%.1f us  speedup=%.2fx  (x6 full layers: %.2f ms -> %.2f ms)\n",
           t_old, t_new, t_old / (t_new > 0 ? t_new : 1), t_old * 6 / 1000.0, t_new * 6 / 1000.0);
    cudaEventDestroy(a); cudaEventDestroy(b);
    cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_fb); cudaFree(d_qw); cudaFree(d_kw);
    cudaFree(d_invf); cudaFree(d_out); cudaFree(d_p0arr); cudaFree(d_p0one);
    cudaFree(d_kc_ptrs); cudaFree(d_vc_ptrs); cudaFreeHost(h_ptrs);
}

// Multi-slot sliding (kind==2, SWA ring S=512) parity: batched fused smallN4/smallN<2>
// vs per-slot prep + k_attn_mma<false> (the path KV4 uses by default), across ring wraps.
static void run_slideN_case(int N, const std::vector<int>& p0s, int T) {
    const int S = 512;
    const size_t kv_el = (size_t)S * NKV * HD;  // BF16 elements per slot K or V
    const size_t kv_bytes = kv_el * 2;
    std::vector<uint16_t> hinit(kv_el * N);
    for (size_t i = 0; i < hinit.size(); i++) hinit[i] = f2bf16_bits(rndf(-1.f, 1.f));
    std::vector<float> hfbase((size_t)N * T * QKVG_N);
    for (auto& v : hfbase) v = rndf(-1.5f, 1.5f);
    std::vector<uint16_t> hqw(HD), hkw(HD);
    for (int i = 0; i < HD; i++) { hqw[i] = f2bf16_bits(rndf(0.5f, 1.5f)); hkw[i] = f2bf16_bits(rndf(0.5f, 1.5f)); }
    std::vector<float> hinvf(64);
    for (int i = 0; i < 64; i++) hinvf[i] = 1.0f / powf(10000.f, (2.0f * (float)i) / 128.0f);
    bf16 *d_kc_ref, *d_vc_ref, *d_kc_dir, *d_vc_dir, *d_qw, *d_kw, *d_qbuf, *d_out_ref, *d_out_dir;
    float *d_fb, *d_invf; int *d_p0arr;
    bf16 **h_kc, **h_vc, **d_kc_ptrs, **d_vc_ptrs;
    CK(cudaMalloc(&d_kc_ref, kv_bytes * N)); CK(cudaMalloc(&d_vc_ref, kv_bytes * N));
    CK(cudaMalloc(&d_kc_dir, kv_bytes * N)); CK(cudaMalloc(&d_vc_dir, kv_bytes * N));
    CK(cudaMemcpy(d_kc_ref, hinit.data(), kv_bytes * N, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vc_ref, hinit.data(), kv_bytes * N, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kc_dir, hinit.data(), kv_bytes * N, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vc_dir, hinit.data(), kv_bytes * N, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_fb, (size_t)N * T * QKVG_N * 4)); CK(cudaMemcpy(d_fb, hfbase.data(), (size_t)N * T * QKVG_N * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_qw, HD * 2)); CK(cudaMemcpy(d_qw, hqw.data(), HD * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_kw, HD * 2)); CK(cudaMemcpy(d_kw, hkw.data(), HD * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_invf, 64 * 4)); CK(cudaMemcpy(d_invf, hinvf.data(), 64 * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_qbuf, (size_t)T * NHEADS * HD * 2));
    CK(cudaMalloc(&d_out_ref, (size_t)N * T * HID * 2)); CK(cudaMalloc(&d_out_dir, (size_t)N * T * HID * 2));
    CK(cudaMalloc(&d_p0arr, N * 4)); CK(cudaMemcpy(d_p0arr, p0s.data(), N * 4, cudaMemcpyHostToDevice));
    CK(cudaHostAlloc(&h_kc, N * sizeof(bf16*), cudaHostAllocDefault));
    CK(cudaHostAlloc(&h_vc, N * sizeof(bf16*), cudaHostAllocDefault));
    for (int s = 0; s < N; s++) {
        h_kc[s] = d_kc_dir + (size_t)s * kv_el;
        h_vc[s] = d_vc_dir + (size_t)s * kv_el;
    }
    CK(cudaMalloc((void**)&d_kc_ptrs, N * sizeof(bf16*))); CK(cudaMalloc((void**)&d_vc_ptrs, N * sizeof(bf16*)));
    CK(cudaMemcpy(d_kc_ptrs, h_kc, N * sizeof(bf16*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vc_ptrs, h_vc, N * sizeof(bf16*), cudaMemcpyHostToDevice));
    for (int s = 0; s < N; s++) {
        bf16* kc_s = d_kc_ref + (size_t)s * kv_el;
        bf16* vc_s = d_vc_ref + (size_t)s * kv_el;
        const float* fb_s = d_fb + (size_t)s * T * QKVG_N;
        k_attn_prep_batch<<<dim3(20, T), 128>>>(fb_s, d_qw, d_kw, d_invf, 2, d_p0arr + s, kc_s, vc_s, d_qbuf, S);
        k_attn_mma<false><<<dim3(NHEADS, (T + 15) / 16), 256>>>(d_qbuf, fb_s, 2, d_p0arr + s, T, kc_s, vc_s,
            d_out_ref + (size_t)s * T * HID, S, d_qw, d_kw, d_invf, nullptr);
    }
    if (T <= 4)
        k_attn_smallN4<2><<<dim3(4, N), 256>>>(d_qbuf, d_fb, 2, d_p0arr, T, d_kc_ptrs, d_vc_ptrs, d_out_dir,
            S, d_qw, d_kw, d_invf, nullptr);
    else
        k_attn_smallN<2><<<dim3(NHEADS, N), 256>>>(d_qbuf, d_fb, 2, d_p0arr, T, d_kc_ptrs, d_vc_ptrs, d_out_dir,
            S, d_qw, d_kw, d_invf, nullptr);
    CK(cudaDeviceSynchronize());
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { printf("  CUDA ERROR: %s\n", cudaGetErrorString(err)); exit(2); }
    std::vector<uint16_t> ho_ref((size_t)N * T * HID), ho_dir((size_t)N * T * HID);
    CK(cudaMemcpy(ho_ref.data(), d_out_ref, (size_t)N * T * HID * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ho_dir.data(), d_out_dir, (size_t)N * T * HID * 2, cudaMemcpyDeviceToHost));
    float mx, mean; long exact, total; compare_out(ho_ref, ho_dir, mx, mean, exact, total);
    std::vector<uint8_t> c0(kv_bytes * N), c1(kv_bytes * N), v0(kv_bytes * N), v1(kv_bytes * N);
    CK(cudaMemcpy(c0.data(), d_kc_ref, kv_bytes * N, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(c1.data(), d_kc_dir, kv_bytes * N, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(v0.data(), d_vc_ref, kv_bytes * N, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(v1.data(), d_vc_dir, kv_bytes * N, cudaMemcpyDeviceToHost));
    int cd = 0, vd = 0;
    for (size_t i = 0; i < c0.size(); i++) { if (c0[i] != c1[i]) cd++; if (v0[i] != v1[i]) vd++; }
    printf("== slideN S=%d N=%d T=%d p0=[%d..%d] ==  out exact=%ld/%ld max=%.3g cacheK_diff=%d cacheV_diff=%d  %s\n",
           S, N, T, p0s.front(), p0s.back(), exact, total, mx, cd, vd,
           (exact == total && cd == 0 && vd == 0) ? "PASS" : "FAIL");
    cudaFree(d_kc_ref); cudaFree(d_vc_ref); cudaFree(d_kc_dir); cudaFree(d_vc_dir);
    cudaFree(d_fb); cudaFree(d_qw); cudaFree(d_kw); cudaFree(d_invf); cudaFree(d_qbuf);
    cudaFree(d_out_ref); cudaFree(d_out_dir); cudaFree(d_p0arr); cudaFree(d_kc_ptrs); cudaFree(d_vc_ptrs);
    cudaFreeHost(h_kc); cudaFreeHost(h_vc);
}

// Run one T>8 prefill parity case.
static void run_mma_case(int S, int p0, int T) {
    printf("== mma path S=%d p0=%d T=%d ==\n", S, p0, T);
    size_t pk_bytes = (size_t)S * NKV * KV4_ROW;
    std::vector<uint8_t> hpk0, hpk1;
    fill_packed_host(hpk0, S);
    hpk1 = hpk0;
    std::vector<float> hfbase((size_t)T * QKVG_N);
    for (auto& v : hfbase) v = rndf(-1.5f, 1.5f);
    std::vector<uint16_t> hqw(HD), hkw(HD);
    for (int i = 0; i < HD; i++) { hqw[i] = f2bf16_bits(rndf(0.5f, 1.5f)); hkw[i] = f2bf16_bits(rndf(0.5f, 1.5f)); }
    std::vector<float> hinvf(64);
    for (int i = 0; i < 64; i++) hinvf[i] = 1.0f / powf(10000.f, (2.0f * (float)i) / 128.0f);

    bf16 *d_kc_ref, *d_vc_ref, *d_kc_dir, *d_vc_dir, *d_sk, *d_sv, *d_qw, *d_kw, *d_qbuf;
    bf16 *d_out_ref, *d_out_dir;
    float *d_fb, *d_invf; int *d_p0;
    size_t st_bytes = (size_t)S * NKV * HD * 2;
    CK(cudaMalloc(&d_kc_ref, pk_bytes)); CK(cudaMalloc(&d_vc_ref, pk_bytes));
    CK(cudaMalloc(&d_kc_dir, pk_bytes)); CK(cudaMalloc(&d_vc_dir, pk_bytes));
    CK(cudaMalloc(&d_sk, st_bytes)); CK(cudaMalloc(&d_sv, st_bytes));
    CK(cudaMemcpy(d_kc_ref, hpk0.data(), pk_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vc_ref, hpk0.data(), pk_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kc_dir, hpk1.data(), pk_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vc_dir, hpk1.data(), pk_bytes, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_fb, (size_t)T * QKVG_N * 4)); CK(cudaMemcpy(d_fb, hfbase.data(), (size_t)T * QKVG_N * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_qw, HD * 2)); CK(cudaMemcpy(d_qw, hqw.data(), HD * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_kw, HD * 2)); CK(cudaMemcpy(d_kw, hkw.data(), HD * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_invf, 64 * 4)); CK(cudaMemcpy(d_invf, hinvf.data(), 64 * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_qbuf, (size_t)T * NHEADS * HD * 2));
    CK(cudaMalloc(&d_out_ref, (size_t)T * HID * 2)); CK(cudaMalloc(&d_out_dir, (size_t)T * HID * 2));
    CK(cudaMalloc(&d_p0, 4)); CK(cudaMemcpy(d_p0, &p0, 4, cudaMemcpyHostToDevice));

    // Staged reference: prep -> dequant -> k_attn_mma<false>
    k_attn_prep_batch<<<dim3(20, T), 128>>>(d_fb, d_qw, d_kw, d_invf, 1, d_p0, d_kc_ref, d_vc_ref, d_qbuf, S);
    k_kv4_dequant_layer<<<1024, 256>>>(d_sk, d_sv, d_kc_ref, d_vc_ref, S, d_p0, T);
    k_attn_mma<false><<<dim3(NHEADS, (T + 15) / 16), 256>>>(d_qbuf, d_fb, 1, d_p0, T, d_sk, d_sv, d_out_ref, S, d_qw, d_kw, d_invf, nullptr);
    // Direct: prep (writes qbuf+packed rows) -> direct mma (reads packed rows)
    k_attn_prep_batch<<<dim3(20, T), 128>>>(d_fb, d_qw, d_kw, d_invf, 1, d_p0, d_kc_dir, d_vc_dir, d_qbuf, S);
    k_attn_kv4_direct_mma<<<dim3(NHEADS, (T + 15) / 16), 256>>>(d_qbuf, d_fb, d_p0, T, d_kc_dir, d_vc_dir, d_out_dir, S, d_qw, d_kw, d_invf, nullptr);
    CK(cudaDeviceSynchronize());
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { printf("  CUDA ERROR: %s\n", cudaGetErrorString(err)); exit(2); }

    std::vector<uint16_t> ho_ref((size_t)T * HID), ho_dir((size_t)T * HID);
    CK(cudaMemcpy(ho_ref.data(), d_out_ref, (size_t)T * HID * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ho_dir.data(), d_out_dir, (size_t)T * HID * 2, cudaMemcpyDeviceToHost));
    float max_abs, mean_abs; long exact, total;
    compare_out(ho_ref, ho_dir, max_abs, mean_abs, exact, total);
    std::vector<uint8_t> hk0(pk_bytes), hk1(pk_bytes);
    CK(cudaMemcpy(hk0.data(), d_kc_ref, pk_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hk1.data(), d_kc_dir, pk_bytes, cudaMemcpyDeviceToHost));
    int kdiff = 0;
    for (int t = 0; t < T; t++) {
        size_t off = (size_t)(p0 + t) * NKV * KV4_ROW;
        for (size_t i = 0; i < (size_t)NKV * KV4_ROW; i++) if (hk0[off + i] != hk1[off + i]) kdiff++;
    }
    printf("  out: max_abs=%.6g mean_abs=%.6g exact=%ld/%ld  packedK_diff=%d  %s\n",
           max_abs, mean_abs, exact, total, kdiff,
           (max_abs <= 1e-2f && kdiff == 0) ? "PASS" : "FAIL");
    cudaFree(d_kc_ref); cudaFree(d_vc_ref); cudaFree(d_kc_dir); cudaFree(d_vc_dir);
    cudaFree(d_sk); cudaFree(d_sv); cudaFree(d_fb); cudaFree(d_qw); cudaFree(d_kw);
    cudaFree(d_invf); cudaFree(d_qbuf); cudaFree(d_out_ref); cudaFree(d_out_dir); cudaFree(d_p0);
}

int main(int argc, char** argv) {
    cudaSetDevice(0);
    int dummy = 1;
    CK(cudaMemcpyToSymbol(d_kvq4, &dummy, sizeof(int)));
    printf("KV4 direct parity test: NHEADS=%d NKV=%d HD=%d KV4_ROW=%d\n", NHEADS, NKV, HD, KV4_ROW);

    run_small_case(512, 0, 1);
    run_small_case(512, 200, 1);
    run_small_case(512, 200, 5);
    run_small_case(512, 300, 8);
    {
        std::vector<int> p16(16);
        for (int i = 0; i < 16; i++) p16[i] = 200 + i * 17;
        run_smallN_case(512, 16, p16, 1);
        run_smallN_case(512, 16, p16, 3);
        std::vector<int> p4 = {300, 321, 100, 255};
        run_smallN_case(512, 4, p4, 4);
        run_smallN_case(512, 4, p4, 5);
        std::vector<int> p2 = {260, 200};
        run_smallN_case(512, 2, p2, 8);
        std::vector<int> s16 = {511, 512, 513, 1023, 1024, 1025, 2048, 3000, 3071, 3072, 3584, 4094, 4095, 4096, 4097, 4500};
        run_slideN_case(16, s16, 1);
        run_slideN_case(16, s16, 3);
        std::vector<int> s16b = {508, 509, 510, 511, 512, 513, 514, 515, 1020, 1021, 1022, 1023, 1024, 1025, 1026, 1027};
        run_slideN_case(16, s16b, 4);
        std::vector<int> s8 = {4090, 4091, 4092, 4093, 4094, 4095, 4096, 4097};
        run_slideN_case(8, s8, 5);
        std::vector<int> s8b = {505, 506, 507, 508, 509, 510, 511, 512};
        run_slideN_case(8, s8b, 8);
        // Exhaustive ring-alignment sweep: every p0 mod 512 at long context (window wraps).
        for (int rb = 0; rb < 512; rb += 16) {
            std::vector<int> p3(16), p4(16), p5(16), p8(16);
            for (int i = 0; i < 16; i++) {
                p3[i] = 3072 + rb + i; p4[i] = 3584 + rb + i;
                p5[i] = 3584 + rb + i; p8[i] = 3072 + rb + i;
            }
            run_slideN_case(16, p3, 3);
            run_slideN_case(16, p4, 4);
            run_slideN_case(16, p5, 5);
            run_slideN_case(16, p8, 8);
        }
    }
    run_mma_case(512, 0, 16);
    run_mma_case(512, 200, 32);
    run_mma_case(512, 300, 48);

    // Tiny timing comparison (synthetic, < 100 MiB): T=1 decode at 16k prefix and
    // T=64 prefill chunk at 8k prefix.
    {
        printf("== timing: decode T=1 S=16384 p0=16000 ==\n");
        int S = 16384, p0 = 16000, T = 1;
        size_t pk_bytes = (size_t)S * NKV * KV4_ROW, st_bytes = (size_t)S * NKV * HD * 2;
        std::vector<uint8_t> hpk; fill_packed_host(hpk, S);
        std::vector<float> hfbase((size_t)T * QKVG_N); for (auto& v : hfbase) v = rndf(-1.5f, 1.5f);
        std::vector<uint16_t> hqw(HD), hkw(HD);
        for (int i = 0; i < HD; i++) { hqw[i] = f2bf16_bits(rndf(0.5f, 1.5f)); hkw[i] = f2bf16_bits(rndf(0.5f, 1.5f)); }
        std::vector<float> hinvf(64); for (int i = 0; i < 64; i++) hinvf[i] = 1.0f / powf(10000.f, (2.0f * i) / 128.0f);
        bf16 *d_kc, *d_vc, *d_sk, *d_sv, *d_qw, *d_kw, *d_qbuf, *d_out; float *d_fb, *d_invf; int *d_p0;
        CK(cudaMalloc(&d_kc, pk_bytes)); CK(cudaMalloc(&d_vc, pk_bytes));
        CK(cudaMemcpy(d_kc, hpk.data(), pk_bytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vc, hpk.data(), pk_bytes, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_sk, st_bytes)); CK(cudaMalloc(&d_sv, st_bytes));
        CK(cudaMalloc(&d_fb, (size_t)T * QKVG_N * 4)); CK(cudaMemcpy(d_fb, hfbase.data(), (size_t)T * QKVG_N * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_qw, HD * 2)); CK(cudaMemcpy(d_qw, hqw.data(), HD * 2, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_kw, HD * 2)); CK(cudaMemcpy(d_kw, hkw.data(), HD * 2, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_invf, 64 * 4)); CK(cudaMemcpy(d_invf, hinvf.data(), 64 * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_qbuf, (size_t)T * NHEADS * HD * 2));
        CK(cudaMalloc(&d_out, (size_t)T * HID * 2));
        CK(cudaMalloc(&d_p0, 4)); CK(cudaMemcpy(d_p0, &p0, 4, cudaMemcpyHostToDevice));
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        auto tm = [&](auto fn, int it) {
            for (int i = 0; i < 2; i++) fn();
            cudaDeviceSynchronize();
            cudaEventRecord(a);
            for (int i = 0; i < it; i++) fn();
            cudaEventRecord(b); cudaEventSynchronize(b);
            float ms; cudaEventElapsedTime(&ms, a, b);
            return ms * 1000.0f / it;
        };
        float t_staged = tm([&]{
            k_attn_prep_batch<<<dim3(20, 1), 128>>>(d_fb, d_qw, d_kw, d_invf, 1, d_p0, d_kc, d_vc, d_qbuf, S);
            k_kv4_dequant_layer<<<1024, 256>>>(d_sk, d_sv, d_kc, d_vc, S, d_p0, 1);
            k_attn_small<1><<<dim3(NHEADS, 1), 256>>>(d_qbuf, d_fb, 1, d_p0, 1, d_sk, d_sv, d_out, S, d_qw, d_kw, d_invf, nullptr);
        }, 10);
        float t_direct = tm([&]{
            k_attn_kv4_direct_small<<<dim3(NHEADS, 1), 256>>>(d_qbuf, d_fb, 1, d_p0, 1, d_kc, d_vc, d_out, S, d_qw, d_kw, d_invf, nullptr);
        }, 10);
        printf("  staged(prep+dequant+small)=%.1f us  direct_small=%.1f us  speedup=%.2fx\n",
               t_staged, t_direct, t_staged / (t_direct > 0 ? t_direct : 1));
        cudaEventDestroy(a); cudaEventDestroy(b);
        cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_sk); cudaFree(d_sv); cudaFree(d_fb);
        cudaFree(d_qw); cudaFree(d_kw); cudaFree(d_invf); cudaFree(d_qbuf); cudaFree(d_out); cudaFree(d_p0);
    }
    {
        printf("== timing: prefill T=64 S=8192 p0=8000 ==\n");
        int S = 8192, p0 = 8000, T = 64;
        size_t pk_bytes = (size_t)S * NKV * KV4_ROW, st_bytes = (size_t)S * NKV * HD * 2;
        std::vector<uint8_t> hpk; fill_packed_host(hpk, S);
        std::vector<float> hfbase((size_t)T * QKVG_N); for (auto& v : hfbase) v = rndf(-1.5f, 1.5f);
        std::vector<uint16_t> hqw(HD), hkw(HD);
        for (int i = 0; i < HD; i++) { hqw[i] = f2bf16_bits(rndf(0.5f, 1.5f)); hkw[i] = f2bf16_bits(rndf(0.5f, 1.5f)); }
        std::vector<float> hinvf(64); for (int i = 0; i < 64; i++) hinvf[i] = 1.0f / powf(10000.f, (2.0f * i) / 128.0f);
        bf16 *d_kc, *d_vc, *d_sk, *d_sv, *d_qw, *d_kw, *d_qbuf, *d_out; float *d_fb, *d_invf; int *d_p0;
        CK(cudaMalloc(&d_kc, pk_bytes)); CK(cudaMalloc(&d_vc, pk_bytes));
        CK(cudaMemcpy(d_kc, hpk.data(), pk_bytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vc, hpk.data(), pk_bytes, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_sk, st_bytes)); CK(cudaMalloc(&d_sv, st_bytes));
        CK(cudaMalloc(&d_fb, (size_t)T * QKVG_N * 4)); CK(cudaMemcpy(d_fb, hfbase.data(), (size_t)T * QKVG_N * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_qw, HD * 2)); CK(cudaMemcpy(d_qw, hqw.data(), HD * 2, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_kw, HD * 2)); CK(cudaMemcpy(d_kw, hkw.data(), HD * 2, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_invf, 64 * 4)); CK(cudaMemcpy(d_invf, hinvf.data(), 64 * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_qbuf, (size_t)T * NHEADS * HD * 2));
        CK(cudaMalloc(&d_out, (size_t)T * HID * 2));
        CK(cudaMalloc(&d_p0, 4)); CK(cudaMemcpy(d_p0, &p0, 4, cudaMemcpyHostToDevice));
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        auto tm = [&](auto fn, int it) {
            for (int i = 0; i < 1; i++) fn();
            cudaDeviceSynchronize();
            cudaEventRecord(a);
            for (int i = 0; i < it; i++) fn();
            cudaEventRecord(b); cudaEventSynchronize(b);
            float ms; cudaEventElapsedTime(&ms, a, b);
            return ms * 1000.0f / it;
        };
        float t_prep = tm([&]{
            k_attn_prep_batch<<<dim3(20, T), 128>>>(d_fb, d_qw, d_kw, d_invf, 1, d_p0, d_kc, d_vc, d_qbuf, S);
        }, 3);
        float t_staged = tm([&]{
            k_attn_prep_batch<<<dim3(20, T), 128>>>(d_fb, d_qw, d_kw, d_invf, 1, d_p0, d_kc, d_vc, d_qbuf, S);
            k_kv4_dequant_layer<<<1024, 256>>>(d_sk, d_sv, d_kc, d_vc, S, d_p0, T);
            k_attn_mma<false><<<dim3(NHEADS, (T + 15) / 16), 256>>>(d_qbuf, d_fb, 1, d_p0, T, d_sk, d_sv, d_out, S, d_qw, d_kw, d_invf, nullptr);
        }, 3);
        float t_direct = tm([&]{
            k_attn_prep_batch<<<dim3(20, T), 128>>>(d_fb, d_qw, d_kw, d_invf, 1, d_p0, d_kc, d_vc, d_qbuf, S);
            k_attn_kv4_direct_mma<<<dim3(NHEADS, (T + 15) / 16), 256>>>(d_qbuf, d_fb, d_p0, T, d_kc, d_vc, d_out, S, d_qw, d_kw, d_invf, nullptr);
        }, 3);
        printf("  prep=%.1f us  staged(prep+dequant+mma)=%.1f us  direct(prep+direct_mma)=%.1f us  speedup=%.2fx\n",
               t_prep, t_staged, t_direct, t_staged / (t_direct > 0 ? t_direct : 1));
        cudaEventDestroy(a); cudaEventDestroy(b);
        cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_sk); cudaFree(d_sv); cudaFree(d_fb);
        cudaFree(d_qw); cudaFree(d_kw); cudaFree(d_invf); cudaFree(d_qbuf); cudaFree(d_out); cudaFree(d_p0);
    }

    // Batched/concurrent and single-slot smallT timing vs old per-slot loop.
    run_smallN_timing(3072, 16, 3000, 3, "S16 K2 3k concurrency");
    run_smallN_timing(3072, 16, 3000, 5, "S16 K4 3k concurrency");
    run_smallN_timing(16384, 1, 16000, 1, "single 16k decode T=1");
    run_smallN_timing(16384, 1, 16000, 6, "single 16k verify K5 T=6");
    run_smallN_timing(16384, 16, 16000, 3, "S16 K2 16k concurrency");

    // Memory accounting
    {
        size_t per_slot_layer = (size_t)NKV * HD * 2 * 2;  // K + V staging BF16 bytes per token
        size_t per_slot_64k = (size_t)65536 * per_slot_layer;
        printf("== memory ==\n");
        printf("  staging per slot @64k: %zu B = %.1f MiB (K+V BF16); 16 slots: %.2f GiB\n",
               per_slot_64k, per_slot_64k / 1048576.0, 16.0 * per_slot_64k / 1073741824.0);
        printf("  packed KV4 per layer per slot @64k: %zu B = %.1f MiB; 6 full layers: %.2f GiB (16 slots)\n",
               (size_t)65536 * NKV * KV4_ROW, 65536.0 * NKV * KV4_ROW / 1048576.0,
               16.0 * 6.0 * 65536.0 * NKV * KV4_ROW / 1073741824.0);
    }
    return 0;
}
