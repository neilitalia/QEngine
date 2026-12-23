import sys
src = open('/home/neil/share/lfm3-runner/lfm3_spec.cu').read()
ld_extra = '''
static float* g_ldcap = nullptr;
'''

ld = open('/home/neil/share/lfm3-runner/ld_block.txt').read()

def rep(old, new, cnt=1):
    global src
    assert old in src, 'MISSING: ' + old[:80].replace('\n', ' | ')
    src = src.replace(old, new, cnt)

# 0) GLU-fused w13 gemv for small-T verify chunks (now in lfm3_spec.cu pref_chunk directly;
#    [gemv2] adds the custom W4 GLU kernel + packed-fp16-x Q8 GEMV fast paths there)

# 1) generic tap count + post-23 flag
rep('''static int g_tap_on = 0;''', '''static int g_tap_on = 0;
static int g_tap_n = 5;
static int g_ld_post23 = 0;''')
# 2) k_feat_capb takes nt
rep('''__global__ void k_feat_capb(const bf16* ph, int T, const int* p0d, int k, bf16* feat) {
    int t = blockIdx.x;
    int p0 = *p0d;
    for (int j = threadIdx.x; j < HID; j += blockDim.x)
        feat[((size_t)(p0 + t) * 5 + k) * HID + j] = ph[(size_t)t * HID + j];
}''', '''__global__ void k_feat_capb(const bf16* ph, int T, const int* p0d, int k, int nt, bf16* feat) {
    int t = blockIdx.x;
    int p0 = *p0d;
    for (int j = threadIdx.x; j < HID; j += blockDim.x)
        feat[((size_t)(p0 + t) * nt + k) * HID + j] = ph[(size_t)t * HID + j];
}''')
# 3) pref_chunk tap loop generic + nt arg
rep('''        if (g_tap_on && i == 0) {  // i>0 taps are folded into the previous layer's post_ffn kernel
            int tk = -1; for (int z = 0; z < 5; z++) if (g_dfl_taps[z] == i) tk = z;
            if (tk >= 0) k_feat_capb<<<T, 256, 0, st>>>(S.ph, T, p0d, tk, g_feat);
        }''', '''        if (g_tap_on && i == 0) {  // i>0 taps folded into previous layer's post_ffn
            int tk = -1; for (int z = 0; z < g_tap_n; z++) if (g_dfl_taps[z] == i) tk = z;
            if (tk >= 0) k_feat_capb<<<T, 256, 0, st>>>(S.ph, T, p0d, tk, g_tap_n, g_feat);
        }''')
# 4) post-loop tap capture (residual after layer 23)
rep('''        PPB("post");
        int tapn = -1;
        if (g_tap_on && i + 1 < NLAYERS) {
            for (int z = 0; z < 5; z++) if (g_dfl_taps[z] == i + 1) tapn = z;
        }
        k_post_batch<<<T, 512, 0, st>>>(S.ph, S.pfb, l.post_ffn, nextw, EPS, S.px, px8 ? S.xpkx : nullptr,
                                        tapn >= 0 ? g_feat : nullptr, p0d, tapn, 5);
        PPE();
        if (g_cap_mode == 2) cap_take(st, S.px + (size_t)(T - 1) * HID);
    }
}''', '''        PPB("post");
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
}''')

# 5) insert LD code before main
ld = ld.replace('''        g16(C.ob, L.wo, C.f_o, LD_D, LD_D, st);''','''        g16(C.ob, L.wo, C.f_o, LD_D, LD_D, st);''')
# g_ldcap (LDDUMP) memcpy is part of ld_block.txt ld_draft now
rep('''int main(int argc, char** argv) {''', '''int main(int argc, char** argv) {
    if (getenv("LD_SPIN")) cudaSetDeviceFlags(cudaDeviceScheduleSpin);''')
rep('''int main(int argc, char** argv) {''', ld_extra + ld + '''

int main(int argc, char** argv) {''')

# 6) LDSPEC branch before PREFDBG
branch = r'''    if (getenv("LDSPEC")) {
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
        CK(cudaMalloc(&g_feat, (size_t)maxctx * 3 * HID * 2));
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
'''
rep('''    if (getenv("PREFDBG")) {''', branch + '''    if (getenv("PREFDBG")) {''')

open('/home/neil/share/lfm3-runner/lfm3_ld.cu', 'w').write(src)
print('lfm3_ld.cu written', len(src))
