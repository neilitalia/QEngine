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

# 0) GLU-fused w13 gemv for small-T verify chunks (T <= 8); prefill keeps gemm + k_glu_batch
rep('''        PPB("gemm_w13");
        if (g_use_glu) mm16(l.w13g, S.px, S.pfb, W13_N, HID, T, st);
        else mm16(l.w13, S.px, S.pfb, W13_N, HID, T, st);
        PPE();
        PPB("glu");
        if (g_use_glu) k_glu_batch<<<(T * INTER + 255) / 256, 256, 0, st>>>(S.pfb, S.pact, T);
        else k_silu_batch<<<(T * INTER + 255) / 256, 256, 0, st>>>(S.pfb, S.pact, T);
        PPE();''', '''        PPB("gemm_w13");
        bool ld_fuseglu = (g_use_glu && g_glu_s && T <= 8);
        if (ld_fuseglu) g_glu_s(l.w13g.dq, l.w13g.ds, W13_N, HID, S.px, (float*)S.pact, T, 1, (void*)st);
        else if (g_use_glu) mm16(l.w13g, S.px, S.pfb, W13_N, HID, T, st);
        else mm16(l.w13, S.px, S.pfb, W13_N, HID, T, st);
        PPE();
        if (!ld_fuseglu) {
            PPB("glu");
            if (g_use_glu) k_glu_batch<<<(T * INTER + 255) / 256, 256, 0, st>>>(S.pfb, S.pact, T);
            else k_silu_batch<<<(T * INTER + 255) / 256, 256, 0, st>>>(S.pfb, S.pact, T);
            PPE();
        }''')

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
rep('''        if (g_tap_on) {
            int tk = -1; for (int z = 0; z < 5; z++) if (g_dfl_taps[z] == i) tk = z;
            if (tk >= 0) k_feat_capb<<<T, 256, 0, st>>>(S.ph, T, p0d, tk, g_feat);
        }''', '''        if (g_tap_on) {
            int tk = -1; for (int z = 0; z < g_tap_n; z++) if (g_dfl_taps[z] == i) tk = z;
            if (tk >= 0) k_feat_capb<<<T, 256, 0, st>>>(S.ph, T, p0d, tk, g_tap_n, g_feat);
        }''')
# 4) post-loop tap capture (residual after layer 23)
rep('''        PPB("post");
        k_post_batch<<<T, 512, 0, st>>>(S.ph, S.pfb, l.post_ffn, nextw, EPS, S.px);
        PPE();
        if (g_cap_mode == 2) cap_take(st, S.px + (size_t)(T - 1) * HID);
    }
}''', '''        PPB("post");
        k_post_batch<<<T, 512, 0, st>>>(S.ph, S.pfb, l.post_ffn, nextw, EPS, S.px);
        PPE();
        if (g_cap_mode == 2) cap_take(st, S.px + (size_t)(T - 1) * HID);
    }
    if (g_tap_on && g_ld_post23) k_feat_capb<<<T, 256, 0, st>>>(S.ph, T, p0d, 2, g_tap_n, g_feat);
}''')

# 5) insert LD code before main
ld = ld.replace('''        g16(C.ob, L.wo, C.f_o, LD_D, LD_D, st);''','''        g16(C.ob, L.wo, C.f_o, LD_D, LD_D, st);''')
old_cap = '''        ldmm(C, L.wdown4, L.wdown, C.b_act, C.f_o, LD_D, LD_I, 8, st);
        k_ld_addh<<<8, 256, 0, st>>>(C.h, C.f_o);
    }'''
new_cap = '''        ldmm(C, L.wdown4, L.wdown, C.b_act, C.f_o, LD_D, LD_I, 8, st);
        k_ld_addh<<<8, 256, 0, st>>>(C.h, C.f_o);
        if (g_ldcap) CK(cudaMemcpyAsync(g_ldcap + (size_t)l * 8 * LD_D, C.h, 8 * LD_D * 4, cudaMemcpyDeviceToDevice, st));
    }'''
assert old_cap in ld
ld = ld.replace(old_cap, new_cap, 1)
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
        if (ldq) {
            C.quant = 1;
            SafeTensors qst; qst.open(std::string(lddir) + "/model.int4.safetensors");
            C.fc4 = load_w4(qst, "fc.weight", LD_D, LD_I);
            C.head4 = load_w4(qst, "head", LD_VD, LD_D);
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
        if (getenv("LD_GEMV16")) g_gemv16 = 1;
        if (getenv("LDDUMP")) CK(cudaMalloc(&g_ldcap, (size_t)3 * 8 * LD_D * 4));
        CK(cudaMalloc(&g_gflog, (size_t)NLAYERS * 16 * HID * 2));
        CK(cudaMalloc(&g_bakK, (size_t)NLAYERS * 16 * 512 * 2));
        CK(cudaMalloc(&g_bakV, (size_t)NLAYERS * 16 * 512 * 2));
        CK(cudaMalloc(&g_bakC, (size_t)NLAYERS * HID * 6 * 2));
        int P = (int)ids.size();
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
        k_argmax_rows<<<1, 1024>>>(vlog, VOCAB, 1, varg);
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
        int K = 4; if (getenv("LDK")) { K = atoi(getenv("LDK")); if (K < 1) K = 1; if (K > 7) K = 7; }
        int VT = K + 1;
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
        int hist[9] = {0};
        int use_g = getenv("LD_NOGRAPH") == nullptr;
        cudaStream_t cs; CK(cudaStreamCreate(&cs));
        cudaGraph_t g_gg_d = nullptr, g_gg_v = nullptr;
        cudaGraphExec_t g_ge_d = nullptr, g_ge_v = nullptr;
        while ((int)out.size() < genlen_s) {
            auto tp0 = std::chrono::steady_clock::now();
            int dv[8]; float marg[8];
            CK(cudaMemcpy(C.anc_dev, &anchor, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(C.a_dev, &ctx_len, 4, cudaMemcpyHostToDevice));
            if (!g_ge_d) ld_draft(C, M.embed, cs);
            else CK(cudaGraphLaunch(g_ge_d, cs));
            CK(cudaStreamSynchronize(cs));
            CK(cudaMemcpy(dv, C.dev_tok, 32, cudaMemcpyDeviceToHost));
            CK(cudaDeviceSynchronize());
            if (rounds == 0 && getenv("LDDUMP") && g_ldcap) {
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
            int vt[8]; vt[0] = anchor; for (int i = 1; i < VT; i++) vt[i] = dv[i];
            auto tp2 = tp1;
            spec_save_state(M, ctx_len, 0);
            CK(cudaDeviceSynchronize());
            auto tp3 = std::chrono::steady_clock::now();
            CK(cudaMemcpy(seqs + ctx_len, vt, VT * 4, cudaMemcpyHostToDevice));
            { int p0v = ctx_len; CK(cudaMemcpy(g_p0d, &p0v, 4, cudaMemcpyHostToDevice)); }
            auto tp3b = tp3;
            if (!g_ge_v) {
                pref_chunk(M, S, invf_full, invf_slide, seqs, g_p0d, VT, cs);
                CK(cudaStreamSynchronize(cs));
                tp3b = std::chrono::steady_clock::now();
                if (getenv("LD_BF16HEAD")) g16(S.px, M.embed, vlog, VOCAB, HID, 0);
                else mm16(M.head, S.px, vlog, VOCAB, HID, VT, cs);
                k_argmax_rows<<<VT, 1024, 0, cs>>>(vlog, VOCAB, VT, varg);
                CK(cudaStreamSynchronize(cs));
            } else {
                CK(cudaGraphLaunch(g_ge_v, cs));
                CK(cudaStreamSynchronize(cs));
                tp3b = tp3;
            }
            auto tp4 = std::chrono::steady_clock::now();
            int av[8]; CK(cudaMemcpy(av, varg, VT * 4, cudaMemcpyDeviceToHost));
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
                spec_restore_state(M, ctx_len, n_acc + 1, 0);
                CK(cudaDeviceSynchronize());
                next_anchor = corr;
            } else {
                int bonus = av[K];
                if ((int)out.size() < genlen_s) out.push_back(bonus);
                newlen = ctx_len + 1 + K;
                next_anchor = bonus;
            }
            auto tp5b = std::chrono::steady_clock::now();
            auto tp6 = tp5b;
            ld_encode(C, ctx_len, newlen - ctx_len, 0);
            CK(cudaDeviceSynchronize());
            auto tp7 = std::chrono::steady_clock::now();
            if (prof) { auto msx = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
                t_draft += msx(tp0, tp1); t_save += msx(tp2, tp3); t_ver += msx(tp3, tp4); t_enc += msx(tp6, tp7);
                t_pref += msx(tp3, tp3b); t_head2 += msx(tp3b, tp4); t_rest += msx(tp4, tp6); }
            ctx_len = newlen; anchor = next_anchor;
            if (use_g && !g_ge_d && rounds >= 1) {
                CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
                ld_draft(C, M.embed, cs);
                CK(cudaStreamEndCapture(cs, &g_gg_d));
                CK(cudaGraphInstantiate(&g_ge_d, g_gg_d, 0));
                CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
                pref_chunk(M, S, invf_full, invf_slide, seqs, g_p0d, VT, cs);
                mm16(M.head, S.px, vlog, VOCAB, HID, VT, cs);
                k_argmax_rows<<<VT, 1024, 0, cs>>>(vlog, VOCAB, VT, varg);
                CK(cudaStreamEndCapture(cs, &g_gg_v));
                CK(cudaGraphInstantiate(&g_ge_v, g_gg_v, 0));
                CK(cudaStreamSynchronize(cs));
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (prof) printf("LDTIME per-round ms: draft %.2f save %.2f verify %.2f (pref %.2f head %.2f) rest %.2f encode %.2f (of %.2f total) K=%d hist %d %d %d %d %d %d %d %d\n",
                         t_draft / rounds, t_save / rounds, t_ver / rounds, t_pref / rounds, t_head2 / rounds,
                         (t_rest - t_enc) / rounds, t_enc / rounds, ms / rounds, K,
                         hist[0], hist[1], hist[2], hist[3], hist[4], hist[5], hist[6], hist[7]);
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
