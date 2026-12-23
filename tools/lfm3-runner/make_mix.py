src = open('/home/neil/share/lfm3-runner/lfm3_ld.cu').read()
def rep(old, new, cnt=1):
    global src
    assert old in src, 'MISSING: ' + old[:90].replace('\n', ' | ')
    src = src.replace(old, new, cnt)

# [gemv2] struct W4 now carries `int bits = 4;` in lfm3_spec.cu itself (no rep needed)

rep('''static void (*g_gemm_s)(const void*, const void*, int, int, const void*, float*, int, void*);''',
    '''static void (*g_gemm_s)(const void*, const void*, int, int, const void*, float*, int, void*);
static void (*g_repack_q8)(const int32_t*, const void*, int, int, void*, void*);
static void (*g_gemv_q8_s)(const void*, const void*, int, int, const void*, float*, int, int, void*);
static void (*g_gemm_q8)(const void*, const void*, int, int, const void*, float*, int, int, int, int);''')

rep('''    g_gemm_s = (decltype(g_gemm_s))dlsym(h, "qe_gemm_w4_s");
    if (!g_repack || !g_gemv_s) { fprintf(stderr, "symbols missing in %s\\n", p); exit(1); }''',
    '''    g_gemm_s = (decltype(g_gemm_s))dlsym(h, "qe_gemm_w4_s");
    g_repack_q8 = (decltype(g_repack_q8))dlsym(h, "qe_repack_q8");
    g_gemv_q8_s = (decltype(g_gemv_q8_s))dlsym(h, "qe_gemv_q8_s");
    g_gemm_q8 = (decltype(g_gemm_q8))dlsym(h, "qe_gemm_q8");
    if (!g_repack || !g_gemv_s) { fprintf(stderr, "symbols missing in %s\\n", p); exit(1); }
    if (!g_repack_q8 || !g_gemv_q8_s || !g_gemm_q8) { fprintf(stderr, "q8 symbols missing in %s\\n", p); exit(1); }''')

rep('''static W4 load_w4(SafeTensors& st, const std::string& nm) {''',
    '''static W4 repack_q8_host(std::vector<int32_t>& pk, std::vector<uint16_t>& sc, int n, int k) {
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
        if ((int)p.shape[1] * 4 != K) { fprintf(stderr, "%s: K mismatch in concat\\n", nm.c_str()); exit(1); }
        pk.insert(pk.end(), (const int32_t*)p.data, (const int32_t*)p.data + p.nbytes / 4);
        sc.insert(sc.end(), (const uint16_t*)s.data, (const uint16_t*)s.data + s.nbytes / 2);
        rows += (int)p.shape[0];
    }
    return repack_q8_host(pk, sc, rows, K);
}
static W4 load_w4(SafeTensors& st, const std::string& nm) {''')

rep('''struct Model {
    std::vector<Layer> L;''', '''static int g_mix = 0;
static int g_groups = 0;  // bit0=head, bit1=w2, bit2=attn, bit3=conv, bit4=qkvg-only, bit5=o-only
struct Model {
    std::vector<Layer> L;''')

rep('''    M.head = load_w4(st, "lm_head");''', '''    M.head = (g_groups & 1) ? load_w8(st, "lm_head") : load_w4(st, "lm_head");''')
rep('''        l.w2 = load_w4(st, b + "feed_forward.w2");''', '''        l.w2 = (g_groups & 2) ? load_w8(st, b + "feed_forward.w2") : load_w4(st, b + "feed_forward.w2");''')
rep('''            l.in_proj = load_w4(st, b + "conv.in_proj");
            l.out_proj = load_w4(st, b + "conv.out_proj");''', '''            l.in_proj = (g_groups & 8) ? load_w8(st, b + "conv.in_proj") : load_w4(st, b + "conv.in_proj");
            l.out_proj = (g_groups & 8) ? load_w8(st, b + "conv.out_proj") : load_w4(st, b + "conv.out_proj");''')
rep('''            l.qkvg = load_w4_concat(st, {b + "self_attn.q_proj", b + "self_attn.k_proj",
                                         b + "self_attn.v_proj", b + "self_attn.gate_proj"});
            l.op = load_w4(st, b + "self_attn.o_proj");''', '''            if ((g_groups & 4) || (g_groups & 16)) {
                l.qkvg = load_w8_concat(st, {b + "self_attn.q_proj", b + "self_attn.k_proj",
                                             b + "self_attn.v_proj", b + "self_attn.gate_proj"});
            } else {
                l.qkvg = load_w4_concat(st, {b + "self_attn.q_proj", b + "self_attn.k_proj",
                                             b + "self_attn.v_proj", b + "self_attn.gate_proj"});
            }
            if ((g_groups & 4) || (g_groups & 32)) l.op = load_w8(st, b + "self_attn.o_proj");
            else l.op = load_w4(st, b + "self_attn.o_proj");''')

rep('''static inline void gemv_call(const W4& w, const void* x, float* y, int n, int k, cudaStream_t st) {
    if (g_use_own)''', '''static inline void gemv_call(const W4& w, const void* x, float* y, int n, int k, cudaStream_t st) {
    if (w.bits == 8) { g_gemv_q8_s(w.dq, w.ds, n, k, (const bf16*)x, y, 1, 0, (void*)st); return; }
    if (g_use_own)''')

rep('''static inline void mm16(const W4& w, const void* x, float* y, int n, int k, int T, cudaStream_t st) {
    if (T <= 8 && (gv2() & 4) && w.bits == 4 && n == VOCAB && k == HID) {
        k_w4v<4, 4, 6, false><<<VOCAB / 16, 128, 0, st>>>((const uint4*)w.dq, (const bf16*)w.ds, (const bf16*)x, k, y, n, T, nullptr);
        return;
    }
    if (g_gemv16)''', '''static inline void mm16(const W4& w, const void* x, float* y, int n, int k, int T, cudaStream_t st) {
    if (w.bits == 8) {
        if (T <= 16) g_gemv_q8_s(w.dq, w.ds, n, k, (const bf16*)x, y, T, 0, (void*)st);
        else g_gemm_q8(w.dq, w.ds, n, k, (const bf16*)x, y, T, 0, 0, 0);
        return;
    }
    if (T <= 8 && (gv2() & 4) && w.bits == 4 && n == VOCAB && k == HID) {
        k_w4v<4, 4, 6, false><<<VOCAB / 16, 128, 0, st>>>((const uint4*)w.dq, (const bf16*)w.ds, (const bf16*)x, k, y, n, T, nullptr);
        return;
    }
    if (g_gemv16 && T <= 16)''')  # gemv_w4 caps 64 rows; prefill chunks >16 use gemm

rep('''    std::string dir = argv[1]; load_lib(argv[2]);''',
    '''    std::string dir = argv[1]; load_lib(argv[2]);
    { std::string mp = dir + "/mix.json"; FILE* mf = fopen(mp.c_str(), "rb"); if (mf) { g_mix = 1; g_groups = 15; fclose(mf); } }
    { std::string gp = dir + "/groups.txt"; FILE* gf = fopen(gp.c_str(), "rb"); if (gf) { int v = 0; if (fscanf(gf, "%d", &v) == 1) g_groups = v; fclose(gf); } }
    if (const char* mg = getenv("MIX_GROUPS")) g_groups = (int)strtol(mg, nullptr, 0);
    fprintf(stderr, "[mix] groups=%d%c", g_groups, 10);''')

open('/home/neil/share/lfm3-runner/lfm3_mix.cu', 'w').write(src)
print('lfm3_mix.cu written', len(src))
