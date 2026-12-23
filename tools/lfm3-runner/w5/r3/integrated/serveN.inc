// w5/batchserve — concurrent batched serving loop over the generalized N-slot runner.
// Included from lfm3_mix_serveN.cu (built from w5/batchn/lfm3_mix_sN.cu by make_batchserve.py).
//
// Protocol (stdin/stdout of the runner process, line based):
//   in : A <rid> <maxgen> <np> <id> <id> ...   add request (queued until a slot frees)
//        C <rid>                              cancel (frees an active slot at the next boundary)
//        Q / EOF                              quit
//   out: READY N=<n> K=<k> VT=<vt> slot_ctx=<c> batch_draft=<b>
//        F <rid> <tok> <ms>                   first token (ms since the A line was parsed)
//        T <rid> <tok> <ms>                   following tokens, same clock
//        E <rid> <reason> <ntok> <total_ms>   reason: stop (EOS)|length|cancel|error
//        BS_EXIT rounds=<n>
//
// Design: physical slots keep their own KV/conv/drafter state; a round compacts the
// currently active slots (nact <= N) into slot-array order and runs the existing
// pref_chunkN/ld_draftN path with N=nact (T=nact*VT). Free slots are refilled FIFO at each
// round boundary: the new prompt is prefilled (chunked pref_prompt) into its slot, its
// first token is emitted immediately, and the slot joins the next verify round. Requests
// that hit max_tokens or EOS retire at the end of their round and the slot is reusable at
// the very next boundary (early retirement/reuse).

#include <deque>
#include <unordered_map>
#include <signal.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>

// w5/r2/slotmix: per-slot context tiers.
//   LDSLOTCTX=<ctx>                  default cap for all slots (legacy)
//   LDSLOTDEEP=<n> LDSLOTDEEPCTX=<c> first n slots get c, rest default
//   LDSLOTTIERS="n:ctx,n:ctx,..."    explicit sequential tiers (e.g. 2:65536,30:16384)
// The cap is the per-slot KV bound checked against prompt+maxgen+8 by admission.
#ifndef SLOTMIX_MAX_SLOTS
#define SLOTMIX_MAX_SLOTS 64
#endif
static inline int slotmix_clamp_ctx(int v) {
    if (v < 512) v = 512;
    if (v > 262160) v = 262160;
    return v;
}
static int slotmix_build_caps(int N, std::vector<int>& caps) {
    int defctx = 2048;
    if (const char* sc = getenv("LDSLOTCTX")) defctx = atoi(sc);
    defctx = slotmix_clamp_ctx(defctx);
    caps.assign(N, defctx);
    if (const char* e = getenv("LDSLOTDEEP")) {
        int d = atoi(e);
        int dc = defctx;
        if (const char* e2 = getenv("LDSLOTDEEPCTX")) dc = atoi(e2);
        dc = slotmix_clamp_ctx(dc);
        if (d < 0) d = 0;
        if (d > N) d = N;
        for (int i = 0; i < d; i++) caps[i] = dc;
    }
    const char* ts = getenv("LDSLOTTIERS");
    if (ts && *ts) {
        int idx = 0;
        std::string s(ts);
        size_t p = 0;
        while (p < s.size() && idx < N) {
            size_t q = s.find(',', p);
            if (q == std::string::npos) q = s.size();
            std::string tok = s.substr(p, q - p);
            size_t a = tok.find_first_not_of(" \t");
            if (a != std::string::npos) {
                size_t b = tok.find_last_not_of(" \t");
                tok = tok.substr(a, b - a + 1);
                size_t sep = tok.find_first_of(":xX*");
                if (sep != std::string::npos) {
                    int cnt = atoi(tok.substr(0, sep).c_str());
                    int cc = slotmix_clamp_ctx(atoi(tok.substr(sep + 1).c_str()));
                    for (int i = 0; i < cnt && idx < N; i++) caps[idx++] = cc;
                }
            }
            p = q + 1;
        }
    }
    int maxcap = 0;
    for (int c : caps) if (c > maxcap) maxcap = c;
    return maxcap;
}

struct BsArgs {
    int N, K, VT, slot_ctx, use_batch_draft, maxT;
    int* slot_cap;      // per-slot context caps (slotmix)
    int max_slot_ctx;   // max cap across slots
    Model* Mbase;
    Model* MS;
    LdCtx* CS;
    Scratch* Sp;
    float *invf_full, *invf_slide;
    bf16** featv;
    int** seqsv;
    LdSaveLay** slv;
    bf16** gflv;
    int* p0all;
    int** d_seqp;
    bf16** d_featp;
    bf16** d_cst;
    bf16** d_cgl;
    bf16** d_kc;
    bf16** d_vc;
    float* vlog;
    int* varg;
    bf16 *d_bx2, *d_ob, *d_act, *d_hout;
    float *d_h, *d_fqkv, *d_fo, *d_gu, *d_logits;
};

// ---- w5/r2/prefix2: production shared-prefix snapshot cache (LDPFX=1, KV4 only) ----
// Snapshot after prefilling P tokens: target packed-KV rows [0,P), full sliding
// rings, conv states, and the active rows of drafter ctx/k/v rings.  The target
// feature ring is not copied (rewritten by suffix/verify rows before read).
// Host buffers are pinned (cudaHostAlloc) and copies are stream-ordered async
// (cudaMemcpyAsync on stream 0), so capture/restore pay PCIe line rate instead
// of pageable synchronous copy.  Entries are grouped into per-family/session
// LRUs: each family (auto hash of the first LDPFX_FAM_N tokens, or explicit
// "@<key>" attached to the A line) gets up to LDPFX_FAM_ENTRIES cuts and the
// whole cache holds up to LDPFX_ENTRIES cuts spread over at most
// LDPFX_ENTRIES/LDPFX_FAM_ENTRIES families (LRU family eviction), so one
// request family cannot evict another family's hot prefix.
struct PfxComp { int type; int layer; size_t off; size_t bytes; };
enum { PFX_TK = 0, PFX_TV = 1, PFX_SK = 2, PFX_SV = 3, PFX_CONV = 4, PFX_DCTX = 5, PFX_DKR = 6, PFX_DVR = 7 };
struct PfxEntry {
    bool valid = false;
    bool keyed = false;
    long long used = 0;
    std::string fam;
    int P = 0;
    std::vector<int> toks;
    unsigned char* hbuf = nullptr;   // pinned host snapshot buffer
    size_t cap = 0;
    size_t bytes = 0;
    cudaEvent_t ev = nullptr;        // last capture D2H completion (free/realloc guard)
    std::vector<PfxComp> plan;
};
struct PfxCache {
    std::vector<PfxEntry> es;
    int total_cap = 8, fam_cap = 4, max_fams = 2;
    long long tick = 0;
    long long hits = 0, misses = 0, caps = 0, evicts = 0, reallocs = 0;
    std::unordered_map<std::string, long long> fam_last;
};
static void pfx_build_plan(Model* MS, int sidx, LdCtx* CS, int P, std::vector<PfxComp>& plan, size_t& total) {
    plan.clear();
    total = 0;
    auto add = [&](int type, int l, size_t bytes) {
        PfxComp c{type, l, total, bytes};
        plan.push_back(c);
        total += bytes;
    };
    for (int l = 0; l < NLAYERS; l++) {
        int k = MS[sidx].L[l].kind;
        if (k == 1) {
            size_t b = (size_t)P * NKV * KV4_ROW;
            add(PFX_TK, l, b);
            add(PFX_TV, l, b);
        } else if (k == 2) {
            size_t b = (size_t)MS[sidx].L[l].maxseq * NKV * HD * 2;
            add(PFX_SK, l, b);
            add(PFX_SV, l, b);
        } else {
            add(PFX_CONV, l, (size_t)HID * 6 * 2);
        }
    }
    // Only the rows that positions [0,P) can have written are live in the
    // drafter rings: positions index (pos & (LD_WIN-1)), so for P < LD_WIN
    // rows [P,LD_WIN) are unreachable until the suffix writes them.
    int dr = (P < LD_WIN) ? P : LD_WIN;
    add(PFX_DCTX, 0, (size_t)dr * LD_D * 2);
    for (int l = 0; l < 3; l++) {
        add(PFX_DKR, l, (size_t)dr * 512 * 2);
        add(PFX_DVR, l, (size_t)dr * 512 * 2);
    }
}
static void* pfx_comp_ptr(Model* MS, int sidx, LdCtx* CS, const PfxComp& c) {
    switch (c.type) {
        case PFX_TK: return (void*)MS[sidx].L[c.layer].kc;
        case PFX_TV: return (void*)MS[sidx].L[c.layer].vc;
        case PFX_SK: return (void*)MS[sidx].L[c.layer].kc;
        case PFX_SV: return (void*)MS[sidx].L[c.layer].vc;
        case PFX_CONV: return (void*)MS[sidx].L[c.layer].conv_state;
        case PFX_DCTX: return (void*)CS[sidx].ctxring;
        case PFX_DKR: return (void*)(CS[sidx].kring + (size_t)c.layer * LD_WIN * 512);
        case PFX_DVR: return (void*)(CS[sidx].vring + (size_t)c.layer * LD_WIN * 512);
    }
    return nullptr;
}
static std::string pfx_auto_family(const std::vector<int>& ids, int fam_n) {
    unsigned long long h = 1469598103934665603ULL;
    int n = (int)ids.size();
    if (fam_n > 0 && n > fam_n) n = fam_n;
    for (int i = 0; i < n; i++) {
        unsigned long long v = (unsigned int)ids[i];
        h ^= v + 0x9e3779b97f4a7c15ULL; h *= 1099511628211ULL;
    }
    char buf[40];
    snprintf(buf, sizeof buf, "a:%016llx", h);
    return std::string(buf);
}
static bool pfx_has_entry(const PfxCache& C, const std::vector<int>& ids, int P, bool keyed) {
    for (const auto& e : C.es)
        if (e.valid && e.keyed == keyed && e.P == P && (int)e.toks.size() == P &&
            std::equal(e.toks.begin(), e.toks.end(), ids.begin()))
            return true;
    return false;
}
static int pfx_match_slot(const PfxCache& C, const std::vector<int>& ids, const std::string& fam, bool keyed) {
    int best = -1, bestP = 0;
    int N = (int)ids.size();
    for (size_t i = 0; i < C.es.size(); i++) {
        const PfxEntry& e = C.es[i];
        if (!e.valid || e.keyed != keyed) continue;
        if (keyed && e.fam != fam) continue;  // explicit session key namespaces entries
        if (e.P >= N || e.P <= bestP || (int)e.toks.size() != e.P) continue;
        if (std::equal(e.toks.begin(), e.toks.end(), ids.begin())) { best = (int)i; bestP = e.P; }
    }
    return best;
}
static void pfx_evict_entry(PfxCache& C, int i) {
    PfxEntry& e = C.es[i];
    if (!e.valid) return;
    // Keep the pinned buffer for reuse; all captures/restores are ordered on
    // stream 0, so a later copy into it is safe.  Realloc waits on ev first.
    e.valid = false;
    e.toks.clear();
    e.bytes = 0;
    e.fam.clear();
    C.evicts++;
}
static void pfx_ensure_space(PfxCache& C, const std::string& fam) {
    int same = 0;
    for (const auto& e : C.es) if (e.valid && e.fam == fam) same++;
    while (same >= C.fam_cap) {
        int vic = -1; long long best = 0;
        for (size_t i = 0; i < C.es.size(); i++) {
            const PfxEntry& e = C.es[i];
            if (e.valid && e.fam == fam && (vic < 0 || e.used < best)) { vic = (int)i; best = e.used; }
        }
        if (vic < 0) break;
        pfx_evict_entry(C, vic);
        same--;
    }
    std::vector<std::string> uf;
    for (const auto& e : C.es) {
        if (!e.valid) continue;
        bool seen = false;
        for (const auto& f : uf) if (f == e.fam) { seen = true; break; }
        if (!seen) uf.push_back(e.fam);
    }
    bool fam_active = false;
    for (const auto& f : uf) if (f == fam) { fam_active = true; break; }
    while (!fam_active && (int)uf.size() >= C.max_fams) {
        // evict the least-recently-used family (whole family, per-family LRU)
        int lf = -1; long long bestt = 0;
        for (size_t k = 0; k < uf.size(); k++) {
            long long t = 0;
            auto it = C.fam_last.find(uf[k]);
            if (it != C.fam_last.end()) t = it->second;
            else { for (const auto& e : C.es) if (e.valid && e.fam == uf[k] && e.used > t) t = e.used; }
            if (lf < 0 || t < bestt) { lf = (int)k; bestt = t; }
        }
        if (lf < 0) break;
        std::string victim_fam = uf[lf];
        for (size_t i = 0; i < C.es.size(); i++)
            if (C.es[i].valid && C.es[i].fam == victim_fam) pfx_evict_entry(C, (int)i);
        C.fam_last.erase(victim_fam);
        uf.erase(uf.begin() + lf);
    }
    int cnt = 0;
    for (const auto& e : C.es) if (e.valid) cnt++;
    while (cnt >= C.total_cap) {
        int vic = -1; long long best = 0;
        for (size_t i = 0; i < C.es.size(); i++) {
            const PfxEntry& e = C.es[i];
            if (e.valid && (vic < 0 || e.used < best)) { vic = (int)i; best = e.used; }
        }
        if (vic < 0) break;
        pfx_evict_entry(C, vic);
        cnt--;
    }
}
static void pfx_capture_slot(PfxCache& C, Model* MS, int s, LdCtx* CS,
                             const std::vector<int>& ids, int P, const std::string& fam, bool keyed) {
    if (P <= 0 || P > (int)ids.size()) return;
    if (pfx_has_entry(C, ids, P, keyed)) return;
    pfx_ensure_space(C, fam);
    int slot = -1;
    for (size_t i = 0; i < C.es.size(); i++) if (!C.es[i].valid) { slot = (int)i; break; }
    if (slot < 0) return;
    PfxEntry& e = C.es[slot];
    if (!e.ev) CK(cudaEventCreateWithFlags(&e.ev, cudaEventDisableTiming));
    std::vector<PfxComp> plan;
    size_t total = 0;
    pfx_build_plan(MS, s, CS, P, plan, total);
    if (e.cap < total) {
        if (e.hbuf) { CK(cudaEventSynchronize(e.ev)); CK(cudaFreeHost(e.hbuf)); e.hbuf = nullptr; e.cap = 0; C.reallocs++; }
        size_t alloc = (total + (1u << 20) - 1) & ~((size_t)(1u << 20) - 1);
        CK(cudaHostAlloc((void**)&e.hbuf, alloc, cudaHostAllocDefault));
        e.cap = alloc;
    }
    for (const auto& c : plan) {
        void* src = pfx_comp_ptr(MS, s, CS, c);
        CK(cudaMemcpyAsync(e.hbuf + c.off, src, c.bytes, cudaMemcpyDeviceToHost, 0));
    }
    CK(cudaEventRecord(e.ev, 0));
    e.plan.swap(plan);
    e.toks.assign(ids.begin(), ids.begin() + P);
    e.P = P;
    e.fam = fam;
    e.keyed = keyed;
    e.bytes = total;
    e.valid = true;
    e.used = ++C.tick;
    C.fam_last[fam] = e.used;
    C.caps++;
    fprintf(stderr, "[pfx] capture P=%d bytes=%zu entry=%d fam=%s%s\n", P, total, slot,
            fam.c_str(), keyed ? " keyed" : "");
}
static void pfx_restore_slot(const PfxEntry& e, Model* MS, int s, LdCtx* CS) {
    // Async H2D on stream 0; subsequent suffix-prefill kernels are stream-ordered.
    for (const auto& c : e.plan) {
        void* dst = pfx_comp_ptr(MS, s, CS, c);
        CK(cudaMemcpyAsync(dst, e.hbuf + c.off, c.bytes, cudaMemcpyHostToDevice, 0));
    }
}

static int bs_serve_loop(BsArgs& a) {
    signal(SIGPIPE, SIG_IGN);
    const int N = a.N, slot_ctx = a.slot_ctx;
    const int* slot_cap = a.slot_cap;
    const int max_slot_ctx = a.max_slot_ctx;
    int K = a.K, VT = a.VT;
    const int EOST = 124900;
    Model* MS = a.MS;
    LdCtx* CS = a.CS;
    Scratch& S = *a.Sp;
    Model& Mb = *a.Mbase;
    // ---- w5/r2/prefix2 cache config ----
    const bool pfx_en = (getenv("LDPFX") != nullptr) && (atoi(getenv("LDPFX")) != 0) && g_kv4 == 1;
    int pfx_cap_n = getenv("LDPFX_ENTRIES") ? atoi(getenv("LDPFX_ENTRIES")) : 8;
    if (pfx_cap_n < 1) pfx_cap_n = 1;
    if (pfx_cap_n > 32) pfx_cap_n = 32;
    int pfx_fam_cap = getenv("LDPFX_FAM_ENTRIES") ? atoi(getenv("LDPFX_FAM_ENTRIES")) : 4;
    if (pfx_fam_cap < 1) pfx_fam_cap = 1;
    if (pfx_fam_cap > pfx_cap_n) pfx_fam_cap = pfx_cap_n;
    int pfx_max_fams = getenv("LDPFX_FAMILIES") ? atoi(getenv("LDPFX_FAMILIES")) : 0;
    if (pfx_max_fams < 1) pfx_max_fams = (pfx_cap_n + pfx_fam_cap - 1) / pfx_fam_cap;
    if (pfx_max_fams > pfx_cap_n) pfx_max_fams = pfx_cap_n;
    int pfx_fam_n = getenv("LDPFX_FAM_N") ? atoi(getenv("LDPFX_FAM_N")) : 256;
    if (pfx_fam_n < 16) pfx_fam_n = 16;
    if (pfx_fam_n > 8192) pfx_fam_n = 8192;
    std::vector<int> pfx_cuts;
    if (pfx_en) {
        const char* cuts = getenv("LDPFX_CUTS");
        if (!cuts) cuts = "512,1024,2048,4096";
        std::string cs_s(cuts);
        size_t pos = 0;
        while (pos < cs_s.size()) {
            size_t nx = cs_s.find(',', pos);
            if (nx == std::string::npos) nx = cs_s.size();
            int v = atoi(cs_s.substr(pos, nx - pos).c_str());
            pos = nx + 1;
            if (v <= 0) continue;
            v = (v / g_pref_ch) * g_pref_ch;  // must end on a prefill chunk boundary
            if (v <= 0) continue;
            if (std::find(pfx_cuts.begin(), pfx_cuts.end(), v) == pfx_cuts.end()) pfx_cuts.push_back(v);
        }
        std::sort(pfx_cuts.begin(), pfx_cuts.end());
    }
    PfxCache pfx;
    if (pfx_en) {
        pfx.es.resize((size_t)pfx_cap_n);
        pfx.total_cap = pfx_cap_n;
        pfx.fam_cap = pfx_fam_cap;
        pfx.max_fams = pfx_max_fams;
    }
    auto pfx_is_cut = [&](int P) {
        for (int c : pfx_cuts) if (c == P) return true;
        return false;
    };
    if (pfx_en) {
        fprintf(stderr, "[pfx] enabled entries=%d fam_entries=%d fams=%d fam_n=%d ch=%d pinned=1 cuts=",
                pfx_cap_n, pfx_fam_cap, pfx_max_fams, pfx_fam_n, g_pref_ch);
        for (size_t i = 0; i < pfx_cuts.size(); i++) fprintf(stderr, "%s%d", i ? "," : "", pfx_cuts[i]);
        fprintf(stderr, "\n");
    }
    int fl = fcntl(0, F_GETFL, 0);
    if (fl >= 0) fcntl(0, F_SETFL, fl | O_NONBLOCK);
    auto t_start = std::chrono::steady_clock::now();
    auto now_ms = [&]() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count(); };

    struct Req { long long rid; int maxgen; std::vector<int> ids; double t_arr; std::string fam; bool keyed = false; };
    std::deque<Req> q;
    std::vector<long long> slot_rid(N, 0);
    std::vector<int> slot_max(N, 0), slot_ntok(N, 0), slot_ctxv(N, 0), slot_anchor(N, 0);
    std::vector<int> slot_pkeep(N, 0), slot_pp0(N, 0);
    std::vector<double> slot_t0(N, 0.0);
    std::string inbuf;
    bool eof = false, quit = false;

    auto finish_slot = [&](int s, const char* reason) {
        if (slot_rid[s] == 0) return;
        printf("E %lld %s %d %.2f\n", slot_rid[s], reason, slot_ntok[s], now_ms() - slot_t0[s]);
        slot_rid[s] = 0;
        slot_pkeep[s] = 0;
    };

    auto read_input = [&]() {
        char buf[65536];
        for (;;) {
            ssize_t n = read(0, buf, sizeof buf);
            if (n > 0) { inbuf.append(buf, (size_t)n); continue; }
            if (n == 0) { eof = true; break; }
            if (errno == EINTR) continue;
            break;  // EAGAIN
        }
        size_t p;
        while ((p = inbuf.find('\n')) != std::string::npos) {
            std::string line = inbuf.substr(0, p);
            inbuf.erase(0, p + 1);
            if (line.empty()) continue;
            if (line[0] == 'A' && line.size() > 1 && line[1] == ' ') {
                char* cp = &line[0];
                char* save = nullptr;
                char* a1 = strtok_r(cp, " ", &save);
                a1 = strtok_r(nullptr, " ", &save);
                char* a2 = strtok_r(nullptr, " ", &save);
                char* a3 = strtok_r(nullptr, " ", &save);
                if (!a1 || !a2 || !a3) continue;
                Req rq;
                rq.rid = strtoll(a1, nullptr, 10);
                rq.maxgen = atoi(a2);
                int np = atoi(a3);
                rq.ids.reserve(np > 0 ? np : 0);
                for (int i = 0; i < np; i++) {
                    char* t = strtok_r(nullptr, " ", &save);
                    if (!t) break;
                    rq.ids.push_back(atoi(t));
                }
                rq.t_arr = now_ms();
                if (rq.ids.empty() || rq.maxgen < 1) { printf("E %lld error 0 0.00\n", rq.rid); continue; }
                rq.keyed = false;
                {
                    char* kt = strtok_r(nullptr, " ", &save);
                    if (kt && kt[0] == '@' && kt[1]) {
                        rq.keyed = true;
                        rq.fam = "k:";
                        rq.fam.append(kt + 1, strnlen(kt + 1, 128));
                    } else {
                        rq.fam = pfx_auto_family(rq.ids, pfx_fam_n);
                    }
                }
                q.push_back(std::move(rq));
            } else if (line[0] == 'C' && line.size() > 1 && line[1] == ' ') {
                long long rid = strtoll(line.c_str() + 2, nullptr, 10);
                bool found = false;
                for (int s = 0; s < N; s++)
                    if (slot_rid[s] == rid) { finish_slot(s, "cancel"); found = true; break; }
                if (!found) {
                    for (auto it = q.begin(); it != q.end(); ++it)
                        if (it->rid == rid) {
                            printf("E %lld cancel 0 %.2f\n", rid, now_ms() - it->t_arr);
                            q.erase(it);
                            found = true;
                            break;
                        }
                }
            } else if (line[0] == 'Q') {
                quit = true;
            }
        }
    };

    // prefill one prompt into physical slot s on stream 0; returns the first token.
    // With LDPFX=1 snapshots are captured at configured chunk-boundary cuts:
    // target state is exact at the cut; drafter rings are advanced incrementally
    // with ld_encode so the snapshot has drafter state through cut-1.  Capture
    // copies are pinned async D2H enqueued on stream 0 (no CPU sync at cuts).
    auto do_prefill = [&](int s, Req& rq) -> int {
        for (int l = 0; l < NLAYERS; l++)
            if (MS[s].L[l].kind == 0) CK(cudaMemsetAsync(MS[s].L[l].conv_state, 0, HID * 6 * 2, 0));
        CK(cudaMemsetAsync(a.gflv[s], 0, (size_t)NLAYERS * 16 * HID * 2, 0));
        int P = (int)rq.ids.size();
        CK(cudaMemcpyAsync(a.seqsv[s], rq.ids.data(), (size_t)P * 4, cudaMemcpyHostToDevice, 0));
        g_feat = a.featv[s];
        int ch = g_pref_ch;
        int enc_from = 0;
        if (pfx_en) {
            for (int p0 = 0; p0 < P; p0 += ch) {
                int T = P - p0; if (T > ch) T = ch;
                int p0c = p0;
                CK(cudaMemcpy(g_p0d, &p0c, 4, cudaMemcpyHostToDevice));
                pref_chunk(MS[s], S, a.invf_full, a.invf_slide, a.seqsv[s], g_p0d, T, 0);
                int end = p0 + T;
                if (end < P && pfx_is_cut(end) && !pfx_has_entry(pfx, rq.ids, end, rq.keyed)) {
                    if (end > enc_from) { ld_encode(CS[s], enc_from, end - enc_from, 0); enc_from = end; }
                    pfx_capture_slot(pfx, MS, s, CS, rq.ids, end, rq.fam, rq.keyed);
                }
            }
        } else {
            pref_prompt(MS[s], S, a.invf_full, a.invf_slide, a.seqsv[s], P, 0);
        }
        CK(cudaStreamSynchronize(0));
        int lastp = ((P - 1) / ch) * ch;
        int lastT = P - lastp;
        gemv_call(Mb.head, S.px + (size_t)(lastT - 1) * HID, a.vlog, VOCAB, HID, 0);
        k_argmax_rows<<<1 * 8, 128, 0, 0>>>(a.vlog, VOCAB, 1, a.varg);
        CK(cudaDeviceSynchronize());
        int tok = 0;
        CK(cudaMemcpy(&tok, a.varg, 4, cudaMemcpyDeviceToHost));
        if (enc_from < P) ld_encode(CS[s], enc_from, P - enc_from, 0);
        CK(cudaStreamSynchronize(0));
        if (pfx_en && pfx_is_cut(P) && !pfx_has_entry(pfx, rq.ids, P, rq.keyed)) {
            pfx_capture_slot(pfx, MS, s, CS, rq.ids, P, rq.fam, rq.keyed);
        }
        return tok;
    };

    // suffix-only prefill after restoring a prefix snapshot at position P0.
    // conv/KV/ring/drafter-ring state <= P0-1 comes from the snapshot (async
    // pinned H2D enqueued before this call, ordered on stream 0); suffix target
    // feature rows P0..P-1 are written by pref_chunk before ld_encode reads them.
    auto do_prefill_suffix = [&](int s, Req& rq, int P0) -> int {
        int P = (int)rq.ids.size();
        CK(cudaMemsetAsync(a.gflv[s], 0, (size_t)NLAYERS * 16 * HID * 2, 0));
        CK(cudaMemcpyAsync(a.seqsv[s], rq.ids.data(), (size_t)P * 4, cudaMemcpyHostToDevice, 0));
        g_feat = a.featv[s];
        int ch = g_pref_ch;
        for (int p0 = P0; p0 < P; p0 += ch) {
            int T = P - p0; if (T > ch) T = ch;
            int p0c = p0;
            CK(cudaMemcpy(g_p0d, &p0c, 4, cudaMemcpyHostToDevice));
            pref_chunk(MS[s], S, a.invf_full, a.invf_slide, a.seqsv[s], g_p0d, T, 0);
        }
        CK(cudaStreamSynchronize(0));
        int lastp = ((P - 1) / ch) * ch;
        int lastT = P - lastp;
        gemv_call(Mb.head, S.px + (size_t)(lastT - 1) * HID, a.vlog, VOCAB, HID, 0);
        k_argmax_rows<<<1 * 8, 128, 0, 0>>>(a.vlog, VOCAB, 1, a.varg);
        CK(cudaDeviceSynchronize());
        int tok = 0;
        CK(cudaMemcpy(&tok, a.varg, 4, cudaMemcpyDeviceToHost));
        ld_encode(CS[s], P0, P - P0, 0);
        CK(cudaStreamSynchronize(0));
        return tok;
    };

    int* h_keep1 = nullptr; int* d_keep1 = nullptr;  // w5/r2/graphs: pinned device-keep scalar
    cudaStream_t gcap = nullptr;                     // capture stream (never launched)
    cudaStream_t cs;
    CK(cudaStreamCreate(&cs));

    int* h_av = nullptr;
    int* h_dv = nullptr;
    int* h_aa = nullptr;
    int* h_avd = nullptr;
    int* d_pack = nullptr;
    CK(cudaHostAlloc(&h_avd, (size_t)(a.maxT + N * 8) * 4, cudaHostAllocDefault));
    h_av = h_avd; h_dv = h_avd + a.maxT;
    CK(cudaMalloc(&d_pack, (size_t)(a.maxT + N * 8) * 4));
    CK(cudaHostAlloc(&h_aa, (size_t)N * 4 * 4, cudaHostAllocDefault));
    const bool nobatch = getenv("LDSN_NOBATCH") != nullptr;
    // [smalls] batched encode/state scratch (allocated once, reused every round)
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
    const int prof = getenv("LDSNTIME") != nullptr;
    cudaEvent_t pev[8];
    if (prof) for (int z = 0; z < 8; z++) CK(cudaEventCreate(&pev[z]));
    double p_draft = 0, p_state = 0, p_ver = 0, p_head = 0, p_arg = 0, p_enc = 0, p_sync = 0, p_wall = 0;
    const char* ehdg = getenv("LDSN_HDG"); const char* ehdci = getenv("LDSN_HDCI");
    const int head_dg = ehdg ? atoi(ehdg) : 64, head_dci = ehdci ? atoi(ehdci) : 1;
    const char* ehmode = getenv("LDSN_HEAD");
    const int head_mode = ehmode ? atoi(ehmode) : (g_gemm_d8 ? 3 : 0);
    std::vector<Model> MSact(N);
    std::vector<LdCtx> CSact(N);
    std::vector<int*> h_seqp(N);
    std::vector<bf16*> h_featp(N);
    std::vector<bf16*> h_cst((size_t)NLAYERS * N), h_cgl((size_t)NLAYERS * N);
    std::vector<bf16*> h_kc((size_t)NLAYERS * N), h_vc((size_t)NLAYERS * N);
    std::vector<int> act;
    act.reserve(N);
    std::vector<int> prev_act;
    bool have_prev_act = false;
    int rounds = 0;

    // ---- w5/dynk: nact-aware dynamic K + single-slot fast path ----
    // K policy per round: nact==1 -> canonical adaptive window KMIN..KMAX (default 4..6,
    // K0=KMAX, windowed policy apol=2); nact <= LDDYN_MID_N (default 2) -> LDDYN_MID_K
    // (default 4); nact > mid -> LDDYN_HI_K (default 2). LDK=<k> forces fixed K unless
    // LDDYNK=1 is set explicitly; LDDYNK=0 without LDK gives fixed K=4 (old default).
    int fixedK = getenv("LDK") ? atoi(getenv("LDK")) : 0;
    int dynk = getenv("LDDYNK") ? (atoi(getenv("LDDYNK")) != 0) : (fixedK == 0);
    if (!dynk && fixedK == 0) fixedK = 4;
    if (fixedK < 1) fixedK = 1; if (fixedK > 7) fixedK = 7;
    int KMIN = 4, KMAX = 6;
    if (getenv("LDKMIN")) KMIN = atoi(getenv("LDKMIN"));
    if (getenv("LDKMAX")) KMAX = atoi(getenv("LDKMAX"));
    if (KMIN < 1) KMIN = 1; if (KMAX > 7) KMAX = 7; if (KMIN > KMAX) KMIN = KMAX;
    int K0 = 6;
    if (getenv("LDK0")) K0 = atoi(getenv("LDK0"));
    if (K0 < KMIN) K0 = KMIN; if (K0 > KMAX) K0 = KMAX;
    int mid_n = getenv("LDDYN_MID_N") ? atoi(getenv("LDDYN_MID_N")) : 2;
    int mid_k = getenv("LDDYN_MID_K") ? atoi(getenv("LDDYN_MID_K")) : 4;
    int hi_k = getenv("LDDYN_HI_K") ? atoi(getenv("LDDYN_HI_K")) : 2;
    int mid2_k = getenv("LDMIDK") ? atoi(getenv("LDMIDK")) : 0;
    if (mid_k < 1) mid_k = 1; if (mid_k > 7) mid_k = 7;
    if (hi_k < 1) hi_k = 1; if (hi_k > 7) hi_k = 7;
    if (mid2_k > 7) mid2_k = 7;
    // LDKSCHED: explicit nact->K tier override, e.g. "2-4:3,5-10:2,11-16:3" (inclusive ranges,
    // single "n:k" allowed, first match wins). Applied before mid_n/mid2_k/hi_k fallback.
    struct { int lo, hi, k; } ksched[16];
    int nksched = 0;
    if (const char* sc = getenv("LDKSCHED")) {
        std::string ss(sc);
        size_t pos = 0;
        while (pos < ss.size() && nksched < 16) {
            size_t comma = ss.find(',', pos);
            std::string tok = ss.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
            pos = (comma == std::string::npos) ? ss.size() : comma + 1;
            if (tok.empty()) continue;
            size_t colon = tok.find(':');
            if (colon == std::string::npos) continue;
            int kv = atoi(tok.c_str() + colon + 1);
            std::string rg = tok.substr(0, colon);
            size_t dash = rg.find('-');
            int lo = 0, hi = 0;
            if (dash == std::string::npos) { lo = hi = atoi(rg.c_str()); }
            else { lo = atoi(rg.substr(0, dash).c_str()); hi = atoi(rg.substr(dash + 1).c_str()); }
            if (lo < 1) lo = 1; if (hi > 16) hi = 16; if (hi < lo) continue;
            if (kv < 1) kv = 1; if (kv > 7) kv = 7;
            ksched[nksched].lo = lo; ksched[nksched].hi = hi; ksched[nksched].k = kv;
            nksched++;
        }
    }
    // schedk built-in default tier map (when no LDKSCHED and no legacy tier envs are set):
    // K3 at 3-4 (T<=16 fast path), K2 at 5 (T=15) and 9-10 (T=27-30 require K2 to avoid the
    // T=17-24 verify cliff), K3 at 6-8 and 11-16 (T=32-64). nact 2 -> mid_k=4 (V<=2),
    // nact 1 -> canonical adaptive KMIN..KMAX. Legacy K2 policy: LDDYN_HI_K=2. Mid-tier test:
    // LDMIDK=3 (K3 for nact 3..12, K2 for 13..16). Explicit map overrides: LDKSCHED=...
    if (nksched == 0 && !getenv("LDMIDK") && !getenv("LDDYN_HI_K") && !getenv("LDDYN_MID_K") && !getenv("LDDYN_MID_N")) {
        static const int def_lo[5] = {3, 5, 6, 9, 11};
        static const int def_hi[5] = {4, 5, 8, 10, 16};
        static const int def_k[5]  = {3, 2, 3, 2, 3};
        for (int z = 0; z < 5; z++) {
            ksched[nksched].lo = def_lo[z]; ksched[nksched].hi = def_hi[z]; ksched[nksched].k = def_k[z];
            nksched++;
        }
    }
    int win_n = getenv("LD_WIN") ? atoi(getenv("LD_WIN")) : 12;
    if (win_n < 1) win_n = 1; if (win_n > 64) win_n = 64;
    double lo_mean = getenv("LD_LO_MEAN") ? atof(getenv("LD_LO_MEAN")) : 1.0;
    int drop_max = getenv("LD_DROP_MAX") ? atoi(getenv("LD_DROP_MAX")) : 2;
    int hi_win = getenv("LD_HI_WIN") ? atoi(getenv("LD_HI_WIN")) : 8;
    if (hi_win < 1) hi_win = 1; if (hi_win > 64) hi_win = 64;
    int hi_cnt_th = getenv("LD_HI_CNT") ? atoi(getenv("LD_HI_CNT")) : 2;
    int hi_ge = getenv("LD_HI_GE") ? atoi(getenv("LD_HI_GE")) : 1;
    int win_buf[64];
    for (int j = 0; j < 64; j++) win_buf[j] = 0;
    int win_pos = 0, win_cnt = 0;
    int Kadapt = K0;
    long long adapt_rid = 0;
    int dynlog = getenv("LDDYNLOG") != nullptr;
    // LDQORDER: admission ordering when multiple requests are queued server-side:
    // 0 FIFO (default), 1 LPT by maxgen, 2 LPT by maxgen + prompt tokens, 3 SRPT.
    int qorder = getenv("LDQORDER") ? atoi(getenv("LDQORDER")) : 0;
    int fast_draft = getenv("LDFASTDRAFT") ? (atoi(getenv("LDFASTDRAFT")) != 0) : 1;
    int single_pref = getenv("LD_SINGLE_PREF") ? (atoi(getenv("LD_SINGLE_PREF")) != 0) : 1;
    if (dynk) K = K0; else K = fixedK;
    VT = K + 1;

    // Prebuilt 1-slot device pointer arrays per physical slot (nact==1 fast path skips all
    // per-round Model/LdCtx compaction and pointer-array rebuild/H2D copies).
    std::vector<int**> d1_seqp(N);
    std::vector<bf16**> d1_featp(N), d1_cst(N), d1_cgl(N), d1_kc(N), d1_vc(N);
    {
        std::vector<bf16*> h1(NLAYERS);
        for (int s = 0; s < N; s++) {
            int* sp = a.seqsv[s];
            CK(cudaMalloc(&d1_seqp[s], sizeof(int*)));
            CK(cudaMemcpy(d1_seqp[s], &sp, sizeof(int*), cudaMemcpyHostToDevice));
            bf16* fp = a.featv[s];
            CK(cudaMalloc(&d1_featp[s], sizeof(bf16*)));
            CK(cudaMemcpy(d1_featp[s], &fp, sizeof(bf16*), cudaMemcpyHostToDevice));
            for (int l = 0; l < NLAYERS; l++)
                h1[l] = (MS[s].L[l].kind == 0) ? MS[s].L[l].conv_state : nullptr;
            CK(cudaMalloc(&d1_cst[s], (size_t)NLAYERS * sizeof(bf16*)));
            CK(cudaMemcpy(d1_cst[s], h1.data(), (size_t)NLAYERS * sizeof(bf16*), cudaMemcpyHostToDevice));
            for (int l = 0; l < NLAYERS; l++)
                h1[l] = a.gflv[s] + (size_t)l * 16 * HID;
            CK(cudaMalloc(&d1_cgl[s], (size_t)NLAYERS * sizeof(bf16*)));
            CK(cudaMemcpy(d1_cgl[s], h1.data(), (size_t)NLAYERS * sizeof(bf16*), cudaMemcpyHostToDevice));
            for (int l = 0; l < NLAYERS; l++)
                h1[l] = (MS[s].L[l].kind != 0) ? MS[s].L[l].kc : nullptr;
            CK(cudaMalloc(&d1_kc[s], (size_t)NLAYERS * sizeof(bf16*)));
            CK(cudaMemcpy(d1_kc[s], h1.data(), (size_t)NLAYERS * sizeof(bf16*), cudaMemcpyHostToDevice));
            for (int l = 0; l < NLAYERS; l++)
                h1[l] = (MS[s].L[l].kind != 0) ? MS[s].L[l].vc : nullptr;
            CK(cudaMalloc(&d1_vc[s], (size_t)NLAYERS * sizeof(bf16*)));
            CK(cudaMemcpy(d1_vc[s], h1.data(), (size_t)NLAYERS * sizeof(bf16*), cudaMemcpyHostToDevice));
        }
    }

    // ---- w5/r2/graphs: env-guarded CUDA graph capture (off by default) ----
    // LDSN_GRAPH=1 enables; LDSN_GRAPH_NACT1=0 / _BATCH=0 / _FULL=0 / _HEAD=0 disable segments;
    // LDSN_GRAPH_LOG=1 prints builds; rounds outside the full-bucket shape fall back to eager.
    const int graph_on = getenv("LDSN_GRAPH") ? (atoi(getenv("LDSN_GRAPH")) != 0) : 0;
    const int graph_g1 = getenv("LDSN_GRAPH_NACT1") ? (atoi(getenv("LDSN_GRAPH_NACT1")) != 0) : 1;
    const int graph_gb = getenv("LDSN_GRAPH_BATCH") ? (atoi(getenv("LDSN_GRAPH_BATCH")) != 0) : 1;
    const int graph_head = getenv("LDSN_GRAPH_HEAD") ? (atoi(getenv("LDSN_GRAPH_HEAD")) != 0) : 1;
    const int graph_full = getenv("LDSN_GRAPH_FULL") ? (atoi(getenv("LDSN_GRAPH_FULL")) != 0) : 1;
    const int graph_log = getenv("LDSN_GRAPH_LOG") != nullptr;
    const int hybmask = getenv("LDHYBMASK") ? (int)strtol(getenv("LDHYBMASK"), nullptr, 0) : 15;
    struct GSlot {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t e = nullptr;
        int nodes = 0;
        double build_ms = 0.0;
    };
    std::vector<GSlot> g1c((size_t)N * 8);            // key: physical slot * 8 + K
    std::vector<GSlot> gbc((size_t)(N + 1) * 8);      // key: nact * 8 + K (verify/state)
    std::vector<GSlot> ghc((size_t)(N + 1) * 8);      // key: nact * 8 + K (head+argmax+encode+D2H)
    std::vector<GSlot> gfc((size_t)(N + 1) * 8);      // key: nact * 8 + K (full batched round)
    long long g1_builds = 0, gb_builds = 0, gh_builds = 0, gf_builds = 0;
    long long g1_launches = 0, gb_launches = 0, gh_launches = 0, gf_launches = 0, g_rounds = 0;
    long long g_fallbacks = 0;
    double p_graph = 0.0;
    int* h_keepN = nullptr; int* d_keepN = nullptr;  // per-slot rollback keep counts (pinned/device)
    if (graph_on) {
        CK(cudaHostAlloc(&h_keep1, 4, cudaHostAllocDefault));
        CK(cudaMalloc(&d_keep1, 4));
        *h_keep1 = 0;
        CK(cudaMemcpy(d_keep1, h_keep1, 4, cudaMemcpyHostToDevice));
        CK(cudaHostAlloc(&h_keepN, (size_t)N * 4, cudaHostAllocDefault));
        CK(cudaMalloc(&d_keepN, (size_t)N * 4));
        for (int i = 0; i < N; i++) h_keepN[i] = 0;
        CK(cudaMemcpy(d_keepN, h_keepN, (size_t)N * 4, cudaMemcpyHostToDevice));
        if (a.use_batch_draft) ld_draftN_prepare_pn(CS, N);  // allocate pinned/device LdPN table before capture
        CK(cudaStreamCreate(&gcap));  // blocking capture stream: a stray legacy-stream op fails capture
        if (g_qe_gemm_d8_st) {
            // gemm_d8 lazily cudaMalloc/cudaMemset's its workspace on first call; warm it once
            // outside capture so graph capture of the head/encode d8 nodes sees no unsupported ops.
            bf16* w_in = nullptr; float* w_out = nullptr;
            CK(cudaMalloc(&w_in, (size_t)17 * HID * 2));
            CK(cudaMalloc(&w_out, (size_t)17 * VOCAB * 4));
            CK(cudaMemset(w_in, 0, (size_t)17 * HID * 2));
            gemm_d8_stream(Mb.head, w_in, w_out, VOCAB, HID, 17, cs);
            CK(cudaStreamSynchronize(cs));
            CK(cudaFree(w_in)); CK(cudaFree(w_out));
        }
        if (g_d8_quant) {
            // [headfuse] hf_prepare/hf_sk_prep lazily allocate workspaces + set kernel attrs on first
            // call; warm both head and split-K encode paths outside capture.
            bf16* w_in = nullptr; float* w_out = nullptr; int* w_arg = nullptr;
            CK(cudaMalloc(&w_in, (size_t)17 * HID * 2));
            CK(cudaMalloc(&w_out, (size_t)17 * VOCAB * 4));
            CK(cudaMalloc(&w_arg, (size_t)17 * 4));
            CK(cudaMemset(w_in, 0, (size_t)17 * HID * 2));
            // warm hf_gemm_y with a small valid W4 shape (fc4-like N=2048); calling it with the
            // 128k-vocab head weights would exceed the split-K part buffer.
            W4 hf_w = Mb.head; hf_w.n = 2048; hf_w.k = HID;
            hf_gemm_y(hf_w, 2048, HID, w_in, w_out, 2048, 17, cs);
            hf_head_argmax(Mb.head, w_in, 17, w_arg, cs);
            CK(cudaStreamSynchronize(cs));
            CK(cudaFree(w_in)); CK(cudaFree(w_out)); CK(cudaFree(w_arg));
        }
        // [r3/draft] r3g custom W4A8 kernels set dynamic-smem attributes and grow workspaces on
        // first call; warm every dispatched template with the largest shape before capture.
        {
            const int tw = N * 8 > 256 ? N * 8 : 256;
            const size_t wbytes = (size_t)2 * LD_I * LD_D / 2 + 4096;
            void *wdq = nullptr, *wds = nullptr; bf16* dx = nullptr; float* dy = nullptr;
            CK(cudaMalloc(&wdq, wbytes));
            CK(cudaMalloc(&wds, (size_t)2 * LD_I * (LD_D / 128) * 2 + 4096));
            CK(cudaMemset(wdq, 0, wbytes));
            CK(cudaMemset(wds, 0, (size_t)2 * LD_I * (LD_D / 128) * 2 + 4096));
            CK(cudaMalloc(&dx, (size_t)tw * LD_I * 2));
            CK(cudaMemset(dx, 0, (size_t)tw * LD_I * 2));
            CK(cudaMalloc(&dy, (size_t)tw * W13_N * 4));
            W4 w; w.dq = wdq; w.ds = wds; w.bits = 4;
            w.n = 3072; w.k = LD_D; ld_draft_gemm(0, w, dx, dy, tw, false, cs);
            w.n = LD_D; w.k = LD_D; ld_draft_gemm(1, w, dx, dy, 168, false, cs);
            w.n = 2 * LD_I; w.k = LD_D;
            ld_draft_gemm(2, w, dx, dy, 172, true, cs);
            ld_draft_gemm(2, w, dx, dy, 200, true, cs);
            w.n = LD_D; w.k = LD_I;
            ld_draft_gemm(3, w, dx, dy, 128, false, cs);
            ld_draft_gemm(3, w, dx, dy, 172, false, cs);
            r3g::r3_head_top2<1, 32, 256, 64>(Mb.head.dq, Mb.head.ds, LD_VD, LD_D, dx, tw, cs);
            CK(cudaStreamSynchronize(cs));
            CK(cudaFree(wdq)); CK(cudaFree(wds)); CK(cudaFree(dx)); CK(cudaFree(dy));
        }
    }

    auto head_capture_safe = [&](int Ttot_) -> bool {
        if (head_mode == 3 && g_gemm_d8 && Ttot_ >= 17) {
            const char* ehf0 = getenv("LDSN_HEADFUSE");
            if (g_d8_quant && (!ehf0 || atoi(ehf0) != 0)) return true;  // headfuse kernels use st explicitly
            return g_qe_gemm_d8_st != nullptr;    // stream-explicit internal gemm_d8 (slotmix chunked >64 also uses it)
        }
        if (head_mode == 2) return true;
        if (head_mode == 1) return g_qe_gemm_w4_i8_st != nullptr;
        if (hyb_on() && Ttot_ == 48 && g_gemm_w4_i8 && (hybmask & 4)) return g_qe_gemm_w4_i8_st != nullptr;
        if (hyb_on() && Ttot_ == 48) return true;
        if (Mb.head.bits == 8 && Ttot_ > 16) return g_qe_gemm_w4_st != nullptr;
        return true;
    };
    auto enc_capture_safe = [&](int nact_, int VT_, const std::vector<int>& act_) -> bool {
        bool allq = nact_ > 1 && !nobatch && getenv("LD_NOENCDEV") == nullptr && nact_ * VT_ <= a.maxT;
        for (int i = 0; i < nact_ && allq; i++) if (!CS[act_[i]].quant) allq = false;
        if (allq) {
            const int M = nact_ * VT_;
            // schedk: d8 fc is capped at 48 rows; larger batches are chunked (<=64 rows/chunk,
            // MCH=8 deterministic gemv kernels are plain CUDA launches and capturable). Only the
            // d8 path (chunks in 17..48) needs the stream-explicit internal symbol.
            const bool hf_fc = g_d8_quant && getenv("LDSN_NOFCD8") == nullptr && getenv("LDSN_FCNW4") == nullptr;
            const bool d8patch = !hf_fc && g_gemm_d8 && M > 16
                                 && getenv("LDSN_NOFCD8") == nullptr && getenv("LDSN_FCNW4") == nullptr;
            if (d8patch && g_qe_gemm_d8_st == nullptr) return false;
        }
        return true;
    };
    auto g1_eligible = [&](int s, int K_) -> bool {
        if (!graph_on || !graph_g1) return false;
        if (!(g_kv4 && g_kv4_direct)) return false;
        if (!fast_draft) return false;                 // ld_draftN has legacy-stream GEMMs
        if (!single_pref) return false;
        if (!CS[s].quant) return false;
        if (getenv("LD_NOENCDEV") != nullptr) return false;
        if (g_ldcap != nullptr || g_cap_mode != 0) return false;
        if (getenv("LDDPROF") || getenv("LD_DNPROF") || getenv("LD_DKMICRO")) return false;
        if (!head_capture_safe(K_ + 1)) return false;
        return true;
    };
    // Emit head + argmax + encode + D2H (shared by eager baseline, single-slot graph, batched head graph)
    auto emit_head_enc = [&](int nact_, int VT_, const std::vector<int>& act_, cudaStream_t st, bool rec_ev) {
        const int Ttot_ = nact_ * VT_;
        const char* ehf = getenv("LDSN_HEADFUSE");
        const bool hf_use = (head_mode == 3 && g_gemm_d8 && g_d8_quant && Ttot_ >= 17 && (!ehf || atoi(ehf) != 0));
        if (hf_use) {
            // [headfuse] fused W4A8 head + per-row argmax on st (no logits materialisation)
            hf_head_argmax(Mb.head, (const bf16*)S.px, Ttot_, a.varg, st);
            if (rec_ev && prof) CK(cudaEventRecord(pev[4], st));
            if (rec_ev && prof) CK(cudaEventRecord(pev[5], st));
        } else {
        if (head_mode == 3 && g_gemm_d8 && Ttot_ >= 17 && Ttot_ <= 64) {
            gemm_d8_stream(Mb.head, S.px, a.vlog, VOCAB, HID, Ttot_, st);
        } else if (head_mode == 3 && g_gemm_d8 && Ttot_ > 64) {
            // slotmix: S24/S32 push Ttot (nact*VT) past the 17..64 gemm_d8 window;
            // run it in <=48-row chunks instead of falling back to generic GEMM.
            for (int off = 0; off < Ttot_; ) {
                int mc = Ttot_ - off;
                if (mc > 48) mc = 48;
                const bf16* xp = (const bf16*)S.px + (size_t)off * HID;
                float* yp = a.vlog + (size_t)off * VOCAB;
                if (mc >= 17) gemm_d8_stream(Mb.head, xp, yp, VOCAB, HID, mc, st);
                else mm16(Mb.head, xp, yp, VOCAB, HID, mc, st);
                off += mc;
            }
        } else if (head_mode == 2) {
            const int tiles = VOCAB / 16;
            k_w4v_p4<4, 4, 4, false, 6, 0, 1, 0><<<tiles, 128, 0, st>>>((const uint4*)Mb.head.dq, (const bf16*)Mb.head.ds,
                (const uint4*)S.xpkx, a.vlog, VOCAB, Ttot_, tiles, nullptr);
        } else if (head_mode == 1 || (hyb_on() && Ttot_ == 48 && g_gemm_w4_i8 && (hybmask & 4))) {
            gemm_w4_i8_stream(Mb.head, S.px, a.vlog, VOCAB, HID, Ttot_, head_dg, head_dci, 100, st);
        } else if (hyb_on() && Ttot_ == 48) {
            const int tiles = VOCAB / 16;
            k_w4v_p4<4, 4, 4, false, 6, 0, 1, 0><<<tiles, 128, 0, st>>>((const uint4*)Mb.head.dq, (const bf16*)Mb.head.ds,
                (const uint4*)S.xpkx, a.vlog, VOCAB, Ttot_, tiles, nullptr);
        } else mm16(Mb.head, S.px, a.vlog, VOCAB, HID, Ttot_, st);
        if (rec_ev && prof) CK(cudaEventRecord(pev[4], st));
        k_argmax_rows<<<Ttot_ * 8, 128, 0, st>>>(a.vlog, VOCAB, Ttot_, a.varg);
        if (rec_ev && prof) CK(cudaEventRecord(pev[5], st));
        }
        bool allq = nact_ > 1 && !nobatch && getenv("LD_NOENCDEV") == nullptr && nact_ * VT_ <= a.maxT;
        for (int i = 0; i < nact_ && allq; i++) if (!CS[act_[i]].quant) allq = false;
        if (allq) ld_encode_batch_chunked(d_ep, nact_, VT_, CSact.data(), sn_bx, sn_ffc, sn_bx2, sn_fkv, st);
        else for (int i = 0; i < nact_; i++) {
            int s = act_[i];
            if (CS[s].quant && !getenv("LD_NOENCDEV")) ld_encode_dev(CS[s], VT_, st);
        }
        if (rec_ev && prof) CK(cudaEventRecord(pev[6], st));
        if (nact_ > 1 && !nobatch) {
            // [headfuse] single packed D2H (varg + all draft tokens)
            const int nth = Ttot_ > nact_ * 8 ? Ttot_ : nact_ * 8;
            k_pack_av_dv_multi<<<(nth + 255) / 256, 256, 0, st>>>(d_pack, a.varg, Ttot_, a.maxT, d_slots, nact_);
            CK(cudaMemcpyAsync(h_av, d_pack, (size_t)(a.maxT + nact_ * 8) * 4, cudaMemcpyDeviceToHost, st));
        } else {
            CK(cudaMemcpyAsync(h_av, a.varg, (size_t)Ttot_ * 4, cudaMemcpyDeviceToHost, st));
            for (int i = 0; i < nact_; i++)
                CK(cudaMemcpyAsync(h_dv + i * 8, CS[act_[i]].dev_tok, 32, cudaMemcpyDeviceToHost, st));
        }
    };
    // Single-stream nact==1 full round: H2D anc/keep -> draft -> state -> verify -> head/argmax/encode -> D2H.
    auto emit_g1 = [&](int s, int K_, const std::vector<int>& act_, cudaStream_t st) {
        const int VT_ = K_ + 1;
        CK(cudaMemcpyAsync(CS[s].anc_dev, h_aa, 8, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_keep1, h_keep1, 4, cudaMemcpyHostToDevice, st));
        ld_draft(CS[s], Mb.embed, st);
        k_ld_restore_all_keepd<<<dim3(8, NLAYERS), 256, 0, st>>>(a.slv[s], d_keep1);
        k_ld_save_all<<<dim3(8, NLAYERS), 256, 0, st>>>(a.slv[s], 0);
        k_ld_fill_vt<<<1, 1, 0, st>>>(a.seqsv[s], g_p0d, CS[s].anc_dev, CS[s].dev_tok, VT_);
        g_feat = a.featv[s];
        bf16* gsave = g_gflog;
        g_gflog = a.gflv[s];
        pref_chunk(MS[s], S, a.invf_full, a.invf_slide, a.seqsv[s], g_p0d, VT_, st);
        g_gflog = gsave;
        emit_head_enc(1, VT_, act_, st, false);
    };
    // Batched bucket verify/state segment: save_all_multi + fill_vt_multi + pref_chunkN.
    // Anc/ctx are set eagerly before draft (baseline order); captured with canonical full-bucket
    // active set [0..nact-1] (MSact holds those per-slot models).
    auto emit_gb_verify = [&](int nact_, int K_, cudaStream_t st) {
        const int VT_ = K_ + 1;
        k_ld_save_all_multi<<<dim3(8, NLAYERS, nact_), 256, 0, st>>>(d_slots, nact_);
        k_ld_fill_vt_multi<<<1, nact_, 0, st>>>(d_slots, nact_, VT_);
        pref_chunkN(Mb, MSact.data(), nact_, S, a.invf_full, a.invf_slide, a.d_seqp, a.p0all,
                    a.d_featp, a.d_cst, a.d_cgl, a.d_kc, a.d_vc, VT_, st);
    };
    // Full batched round graph (canonical full-bucket active set [0..nact-1]):
    // anc/keep H2D -> set_anc -> draft -> restore -> save/fill -> verify -> head/argmax/encode -> D2H.
    auto emit_gb_full = [&](int nact_, int K_, const std::vector<int>& act_, cudaStream_t st) {
        const int VT_ = K_ + 1;
        CK(cudaMemcpyAsync(d_anc2, h_anc2, (size_t)nact_ * 2 * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_keepN, h_keepN, (size_t)nact_ * 4, cudaMemcpyHostToDevice, st));
        k_ld_set_anc_multi<<<1, nact_, 0, st>>>(d_slots, d_anc2, nact_);
        if (a.use_batch_draft)
            ld_draftN(CSact.data(), nact_, Mb, a.d_bx2, a.d_h, a.d_fqkv, a.d_ob, a.d_fo, a.d_gu, a.d_act, a.d_hout, a.d_logits, VT - 1, st);
        else
            for (int i = 0; i < nact_; i++) ld_draft(CSact[i], Mb.embed, st);
        k_ld_restore_all_multi_keepd<<<dim3(8, NLAYERS, nact_), 256, 0, st>>>(d_slots, d_keepN, nact_);
        k_ld_save_all_multi<<<dim3(8, NLAYERS, nact_), 256, 0, st>>>(d_slots, nact_);
        k_ld_fill_vt_multi<<<1, nact_, 0, st>>>(d_slots, nact_, VT_);
        pref_chunkN(Mb, MSact.data(), nact_, S, a.invf_full, a.invf_slide, a.d_seqp, a.p0all,
                    a.d_featp, a.d_cst, a.d_cgl, a.d_kc, a.d_vc, VT_, st);
        emit_head_enc(nact_, VT_, act_, st, false);
    };
    auto build_graph = [&](GSlot& G, const char* kind, int key, auto&& emit) {
        auto tb0 = std::chrono::steady_clock::now();
        CK(cudaStreamBeginCapture(gcap, cudaStreamCaptureModeThreadLocal));
        emit(gcap);
        CK(cudaStreamEndCapture(gcap, &G.g));
        CK(cudaGraphInstantiate(&G.e, G.g, 0));
        size_t nn = 0;
        cudaGraphGetNodes(G.g, nullptr, &nn);
        G.nodes = (int)nn;
        G.build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
        if (kind[1] == '1') g1_builds++; else if (kind[1] == 'v') gb_builds++;
        else if (kind[1] == 'f') gf_builds++; else gh_builds++;
        if (graph_log) { printf("GRAPHBUILD kind=%s key=%d nodes=%d build_ms=%.2f\n", kind, key, G.nodes, G.build_ms); fflush(stdout); }
    };

    printf("READY N=%d K=%d VT=%d slot_ctx=%d batch_draft=%d dynk=%d KMIN=%d KMAX=%d K0=%d mid_n=%d mid_k=%d hi_k=%d mid2_k=%d max_slot_ctx=%d caps=",
           N, K, VT, slot_ctx, a.use_batch_draft, dynk, KMIN, KMAX, K0, mid_n, mid_k, hi_k, mid2_k, max_slot_ctx);
    for (int s = 0; s < N; s++) printf("%s%d", s ? "," : "", slot_cap[s]);
    printf(" qorder=%d graph=%d\n", qorder, graph_on);
    fflush(stdout);

    while (!quit) {
        read_input();
        // ---- admission: best-fit into free slots, prefill synchronously, first token out ----
        // Tiers: each request needs P+maxgen+8 <= slot_cap[s]. Prefer the smallest
        // sufficient free slot so deep slots stay available for long requests; a
        // request that only fits a busy deep slot waits in the queue while later
        // short requests may still be admitted into shallow slots.
        bool admitted = false;
        for (;;) {
            // reject requests that exceed the max per-slot cap
            for (auto it = q.begin(); it != q.end(); ) {
                int need = (int)it->ids.size() + it->maxgen + 8;
                if (need > max_slot_ctx) {
                    printf("E %lld error 0 %.2f\n", it->rid, now_ms() - it->t_arr);
                    it = q.erase(it);
                } else ++it;
            }
            size_t qi = q.size();
            int best = -1;
            if (qorder > 0) {
                long long bw = 0;
                for (size_t j = 0; j < q.size(); j++) {
                    Req& cand = q[j];
                    int need = (int)cand.ids.size() + cand.maxgen + 8;
                    int slot = -1, cap0 = 0;
                    for (int s = 0; s < N; s++) {
                        if (slot_rid[s] != 0) continue;
                        int cap = slot_cap[s];
                        if (cap < need) continue;
                        if (slot < 0 || cap < cap0) { slot = s; cap0 = cap; }
                    }
                    if (slot < 0) continue;
                    long long w = (qorder == 2) ? ((long long)cand.maxgen + (long long)cand.ids.size())
                                                : (long long)cand.maxgen;
                    if (qi == q.size() || (qorder == 3 ? (w < bw) : (w > bw))) { qi = j; bw = w; best = slot; }
                }
            } else {
                for (size_t j = 0; j < q.size(); j++) {
                    Req& cand = q[j];
                    int need = (int)cand.ids.size() + cand.maxgen + 8;
                    int slot = -1, cap0 = 0;
                    for (int s = 0; s < N; s++) {
                        if (slot_rid[s] != 0) continue;
                        int cap = slot_cap[s];
                        if (cap < need) continue;
                        if (slot < 0 || cap < cap0) { slot = s; cap0 = cap; }
                    }
                    if (slot >= 0) { qi = j; best = slot; break; }
                }
            }
            if (qi == q.size()) break;
            Req rq = q[qi];
            q.erase(q.begin() + (long)qi);
            int P = (int)rq.ids.size();
            int tok;
            if (pfx_en) {
                int pi = pfx_match_slot(pfx, rq.ids, rq.fam, rq.keyed);
                if (pi >= 0) {
                    int hitP = pfx.es[pi].P;
                    std::string hitfam = pfx.es[pi].fam;
                    pfx_restore_slot(pfx.es[pi], MS, best, CS);
                    pfx.es[pi].used = ++pfx.tick;
                    pfx.fam_last[hitfam] = pfx.es[pi].used;
                    pfx.hits++;
                    tok = do_prefill_suffix(best, rq, hitP);
                    fprintf(stderr, "[pfx] hit rid=%lld P=%d N=%d fam=%s\n", rq.rid, hitP, P, hitfam.c_str());
                } else {
                    pfx.misses++;
                    tok = do_prefill(best, rq);
                }
            } else {
                tok = do_prefill(best, rq);
            }
            slot_rid[best] = rq.rid;
            slot_max[best] = rq.maxgen;
            slot_ntok[best] = 1;
            slot_ctxv[best] = P;
            slot_anchor[best] = tok;
            slot_pkeep[best] = 0;
            slot_pp0[best] = 0;
            slot_t0[best] = rq.t_arr;
            printf("F %lld %d %.2f\n", rq.rid, tok, now_ms() - rq.t_arr);
            if (tok == EOST) finish_slot(best, "stop");
            else if (rq.maxgen <= 1) finish_slot(best, "length");
            admitted = true;
        }
        if (admitted) fflush(stdout);

        act.clear();
        for (int s = 0; s < N; s++)
            if (slot_rid[s] != 0) act.push_back(s);
        if (act.empty()) {
            if (eof || quit) break;
            usleep(200);
            continue;
        }

        // ---- one batched verify round: nact-aware K, single-slot fast path ----
        int nact = (int)act.size();
        if (!dynk) K = fixedK;
        else if (nact == 1) {
            long long rid = slot_rid[act[0]];
            if (adapt_rid != rid) {
                adapt_rid = rid; Kadapt = K0; win_pos = 0; win_cnt = 0;
                for (int j = 0; j < 64; j++) win_buf[j] = 0;
            }
            K = Kadapt;
        } else {
            int Ksel = -1;
            for (int z = 0; z < nksched; z++)
                if (nact >= ksched[z].lo && nact <= ksched[z].hi) { Ksel = ksched[z].k; break; }
            if (Ksel > 0) K = Ksel;
            else if (nact <= mid_n) K = mid_k;
            else if (mid2_k > 0 && nact <= 12) K = mid2_k;
            else K = hi_k;
            adapt_rid = 0;
        }
        VT = K + 1;
        int Ttot = nact * VT;
        int p0base = (nact == 1) ? act[0] : 0;
        // w5/r2/graphs: choose graph segments for this round (strict full-bucket policy for nact>1)
        bool g1_use = false, gb_use = false, gh_use = false, gfull_use = false;
        if (nact == 1) {
            g1_use = g1_eligible(act[0], K);
        } else if (graph_on && graph_gb && nact >= 2 && !nobatch && g_kv4 && g_kv4_direct
                   && g_qe_gemm_w4_st != nullptr) {
            gb_use = true;
            for (int i = 0; i < nact; i++) if (act[i] != i) { gb_use = false; break; }
            if (gb_use && graph_head && head_capture_safe(Ttot) && enc_capture_safe(nact, VT, act)) gh_use = true;
            if (gb_use && graph_full && graph_head && head_capture_safe(Ttot) && enc_capture_safe(nact, VT, act)
                && (!a.use_batch_draft || g_qe_gemm_w4_i8_st != nullptr)
                && getenv("LD_DNPROF") == nullptr && getenv("LD_DKMICRO") == nullptr)
                gfull_use = true;
            // [merge note] full-bucket single-graph capture conflicts when draft's fused r3g
            // head (LD_HTOPFUSE=1, default) and headfuse kernels (hf_use) are both captured in
            // the same graph (capture invalidated at hf_gemm_y). Fall back to the two-graph
            // verify+head path (gb_use/gh_use), which keeps both features and graph launches.
            if (gfull_use) {
                const char* ehf = getenv("LDSN_HEADFUSE");
                const bool hf_use_round = (head_mode == 3 && g_gemm_d8 && g_d8_quant && Ttot >= 17 && (!ehf || atoi(ehf) != 0));
                const char* eht = getenv("LD_HTOPFUSE");
                const bool draft_fused = (!eht || atoi(eht) != 0);
                if (hf_use_round && draft_fused) gfull_use = false;
            }
        }
        if (graph_on && !g1_use && nact == 1) g_fallbacks++;
        if (graph_on && nact > 1 && !gb_use) g_fallbacks++;
        if (nact == 1) {
            int s = act[0];
            h_aa[0] = slot_anchor[s]; h_aa[1] = slot_ctxv[s];
            if (g1_use) *h_keep1 = slot_pkeep[s];  // graph carries the H2D + device-keep restore node
            else CK(cudaMemcpyAsync(CS[s].anc_dev, h_aa, 8, cudaMemcpyHostToDevice, cs));
        } else {
            // Active-set cache: compaction + device pointer uploads only when the active slot
            // list changes (steady concurrency keeps the same slots for many rounds).
            bool same = !nobatch && have_prev_act && (int)prev_act.size() == nact &&
                        std::equal(act.begin(), act.end(), prev_act.begin());
            if (!same) {
                for (int i = 0; i < nact; i++) {
                    int s = act[i];
                    MSact[i] = MS[s];
                    CSact[i] = CS[s];
                    h_seqp[i] = a.seqsv[s];
                    h_featp[i] = a.featv[s];
                    if (!nobatch) {
                        SnEncPtrs& e = h_ep[i];
                        e.a = CSact[i].a_dev; e.feat = CSact[i].feat; e.ctx = CSact[i].ctxring;
                        e.kr = CSact[i].kring; e.vr = CSact[i].vring;
                        SnSlotPtrs& q = h_slots[i];
                        q.seqs = a.seqsv[s]; q.p0d = a.p0all + i; q.anc = CSact[i].anc_dev;
                        q.dev_tok = CSact[i].dev_tok; q.slv = a.slv[s];
                    }
                }
                if (!nobatch) {
                    CK(cudaMemcpyAsync(d_ep, h_ep, (size_t)nact * sizeof(SnEncPtrs), cudaMemcpyHostToDevice, cs));
                    CK(cudaMemcpyAsync(d_slots, h_slots, (size_t)nact * sizeof(SnSlotPtrs), cudaMemcpyHostToDevice, cs));
                }
                for (int l = 0; l < NLAYERS; l++)
                    for (int i = 0; i < nact; i++) {
                        int s = act[i];
                        h_cst[(size_t)l * nact + i] = (MS[s].L[l].kind == 0) ? MS[s].L[l].conv_state : nullptr;
                        h_cgl[(size_t)l * nact + i] = a.gflv[s] + (size_t)l * 16 * HID;
                        h_kc[(size_t)l * nact + i] = (MS[s].L[l].kind != 0) ? MS[s].L[l].kc : nullptr;
                        h_vc[(size_t)l * nact + i] = (MS[s].L[l].kind != 0) ? MS[s].L[l].vc : nullptr;
                    }
                CK(cudaMemcpyAsync(a.d_seqp, h_seqp.data(), (size_t)nact * sizeof(int*), cudaMemcpyHostToDevice, cs));
                CK(cudaMemcpyAsync(a.d_featp, h_featp.data(), (size_t)nact * sizeof(bf16*), cudaMemcpyHostToDevice, cs));
                CK(cudaMemcpyAsync(a.d_cst, h_cst.data(), (size_t)NLAYERS * nact * sizeof(bf16*), cudaMemcpyHostToDevice, cs));
                CK(cudaMemcpyAsync(a.d_cgl, h_cgl.data(), (size_t)NLAYERS * nact * sizeof(bf16*), cudaMemcpyHostToDevice, cs));
                CK(cudaMemcpyAsync(a.d_kc, h_kc.data(), (size_t)NLAYERS * nact * sizeof(bf16*), cudaMemcpyHostToDevice, cs));
                CK(cudaMemcpyAsync(a.d_vc, h_vc.data(), (size_t)NLAYERS * nact * sizeof(bf16*), cudaMemcpyHostToDevice, cs));
                if (!nobatch) { prev_act = act; have_prev_act = true; }
            }
            // per-round anchor/context positions
            for (int i = 0; i < nact; i++) {
                int s = act[i];
                h_aa[i * 4 + 0] = slot_anchor[s];
                h_aa[i * 4 + 1] = slot_ctxv[s];
                h_anc2[i * 2 + 0] = slot_anchor[s];
                h_anc2[i * 2 + 1] = slot_ctxv[s];
            }
            if (!nobatch) {
                if (!gfull_use) {
                    CK(cudaMemcpyAsync(d_anc2, h_anc2, (size_t)nact * 2 * 4, cudaMemcpyHostToDevice, cs));
                    k_ld_set_anc_multi<<<1, nact, 0, cs>>>(d_slots, d_anc2, nact);
                }
            } else {
                for (int i = 0; i < nact; i++)
                    CK(cudaMemcpyAsync(CSact[i].anc_dev, h_aa + i * 4, 8, cudaMemcpyHostToDevice, cs));
            }
        }

        auto rw0 = std::chrono::steady_clock::now();
        const bool g_round = g1_use || gb_use || gfull_use;
        if (prof && !g_round) CK(cudaEventRecord(pev[0], cs));
        if (g1_use) {
            int s = act[0];
            GSlot& G = g1c[(size_t)s * 8 + K];
            if (!G.e) build_graph(G, "g1", s * 8 + K, [&](cudaStream_t st) { emit_g1(s, K, act, st); });
            if (prof) CK(cudaEventRecord(pev[0], cs));
            CK(cudaGraphLaunch(G.e, cs));
            g1_launches++;
            slot_pkeep[s] = 0;  // consumed by the captured restore node (*h_keep1 carried it)
            if (prof) CK(cudaEventRecord(pev[7], cs));
        } else if (gfull_use) {
            for (int i = 0; i < nact; i++) {
                int s = act[i];
                h_keepN[i] = slot_pkeep[s];
                slot_pkeep[s] = 0;  // consumed by the captured multi-slot restore node
            }
            if (a.use_batch_draft) ld_draftN_prepare_pn(CSact.data(), nact);
            GSlot& G = gfc[(size_t)nact * 8 + K];
            if (!G.e) build_graph(G, "gf", nact * 8 + K, [&](cudaStream_t st) { emit_gb_full(nact, K, act, st); });
            if (prof) CK(cudaEventRecord(pev[0], cs));
            CK(cudaGraphLaunch(G.e, cs));
            gf_launches++;
            if (prof) CK(cudaEventRecord(pev[7], cs));
        } else {
            // ---- draft phase (eager) ----
            if (nact == 1) {
                int s = act[0];
                if (fast_draft || !a.use_batch_draft) ld_draft(CS[s], Mb.embed, cs);
                else ld_draftN(&CS[s], 1, Mb, a.d_bx2, a.d_h, a.d_fqkv, a.d_ob, a.d_fo, a.d_gu, a.d_act, a.d_hout, a.d_logits, VT - 1, cs);
            } else if (a.use_batch_draft)
                ld_draftN(CSact.data(), nact, Mb, a.d_bx2, a.d_h, a.d_fqkv, a.d_ob, a.d_fo, a.d_gu, a.d_act, a.d_hout, a.d_logits, VT - 1, cs);
            else
                for (int i = 0; i < nact; i++) ld_draft(CSact[i], Mb.embed, cs);
            if (prof && !g_round) CK(cudaEventRecord(pev[1], cs));
            if (gb_use) {
                // conv-state restores stay eager (device-keep variant only for nact==1); rest is graphed
                for (int i = 0; i < nact; i++) {
                    int s = act[i];
                    if (slot_pkeep[s] > 0) {
                        k_ld_restore_all<<<dim3(8, NLAYERS), 256, 0, cs>>>(a.slv[s], slot_pp0[s], slot_pkeep[s]);
                        slot_pkeep[s] = 0;
                    }
                }
                GSlot& G = gbc[(size_t)nact * 8 + K];
                if (!G.e) build_graph(G, "gv", nact * 8 + K, [&](cudaStream_t st) { emit_gb_verify(nact, K, st); });
                if (prof) CK(cudaEventRecord(pev[0], cs));
                CK(cudaGraphLaunch(G.e, cs));
                gb_launches++;
                if (gh_use) {
                    GSlot& H = ghc[(size_t)nact * 8 + K];
                    if (!H.e) build_graph(H, "gh", nact * 8 + K, [&](cudaStream_t st) { emit_head_enc(nact, VT, act, st, false); });
                    CK(cudaGraphLaunch(H.e, cs));
                    gh_launches++;
                } else {
                    emit_head_enc(nact, VT, act, cs, false);
                }
                if (prof) CK(cudaEventRecord(pev[7], cs));
            } else {
                if (nact > 1 && !nobatch) {
                    for (int i = 0; i < nact; i++) {
                        int s = act[i];
                        if (slot_pkeep[s] > 0) {
                            k_ld_restore_all<<<dim3(8, NLAYERS), 256, 0, cs>>>(a.slv[s], slot_pp0[s], slot_pkeep[s]);
                            slot_pkeep[s] = 0;
                        }
                    }
                    k_ld_save_all_multi<<<dim3(8, NLAYERS, nact), 256, 0, cs>>>(d_slots, nact);
                    k_ld_fill_vt_multi<<<1, nact, 0, cs>>>(d_slots, nact, VT);
                } else {
                    for (int i = 0; i < nact; i++) {
                        int s = act[i];
                        if (slot_pkeep[s] > 0) {
                            k_ld_restore_all<<<dim3(8, NLAYERS), 256, 0, cs>>>(a.slv[s], slot_pp0[s], slot_pkeep[s]);
                            slot_pkeep[s] = 0;
                        }
                        k_ld_save_all<<<dim3(8, NLAYERS), 256, 0, cs>>>(a.slv[s], slot_ctxv[s]);
                        int* p0d_fill = (nact == 1 && single_pref) ? g_p0d : (a.p0all + p0base + i);
                        k_ld_fill_vt<<<1, 1, 0, cs>>>(a.seqsv[s], p0d_fill, CS[s].anc_dev, CS[s].dev_tok, VT);
                    }
                }
                if (prof) CK(cudaEventRecord(pev[2], cs));
                if (nact == 1) {
                    int s = act[0];
                    if (single_pref) {
                        // canonical single-slot verify kernels (T<=8 fused conv/attn paths); tap
                        // capture + conv gflog are redirected to this slot's buffers.
                        g_feat = a.featv[s];
                        bf16* gsave = g_gflog;
                        g_gflog = a.gflv[s];
                        pref_chunk(MS[s], S, a.invf_full, a.invf_slide, a.seqsv[s], g_p0d, VT, cs);
                        g_gflog = gsave;
                    } else {
                        pref_chunkN(Mb, &MS[s], 1, S, a.invf_full, a.invf_slide, d1_seqp[s], a.p0all + p0base,
                                    d1_featp[s], d1_cst[s], d1_cgl[s], d1_kc[s], d1_vc[s], VT, cs);
                    }
                } else {
                    pref_chunkN(Mb, MSact.data(), nact, S, a.invf_full, a.invf_slide, a.d_seqp, a.p0all, a.d_featp,
                                a.d_cst, a.d_cgl, a.d_kc, a.d_vc, VT, cs);
                }
                if (prof) CK(cudaEventRecord(pev[3], cs));
                emit_head_enc(nact, VT, act, cs, true);
            }
        }
        CK(cudaStreamSynchronize(cs));
        if (prof) {
            if (g_round) {
                float eg = 0.0f;
                cudaEventElapsedTime(&eg, pev[0], pev[7]);
                p_graph += eg;
                g_rounds++;
                p_wall += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rw0).count();
            } else {
                CK(cudaEventRecord(pev[7], cs));
                CK(cudaEventSynchronize(pev[7]));
                float e1 = 0, e2 = 0, e3 = 0, e4 = 0, e5 = 0, e6 = 0, e7 = 0;
                cudaEventElapsedTime(&e1, pev[0], pev[1]);
                cudaEventElapsedTime(&e2, pev[1], pev[2]);
                cudaEventElapsedTime(&e3, pev[2], pev[3]);
                cudaEventElapsedTime(&e4, pev[3], pev[4]);
                cudaEventElapsedTime(&e5, pev[4], pev[5]);
                cudaEventElapsedTime(&e6, pev[5], pev[6]);
                cudaEventElapsedTime(&e7, pev[6], pev[7]);
                p_draft += e1; p_state += e2; p_ver += e3; p_head += e4; p_arg += e5; p_enc += e6; p_sync += e7;
                p_wall += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rw0).count();
            }
        }

        int single_nacc = -1;
        for (int i = 0; i < nact; i++) {
            int s = act[i];
            int av[8], dv[8];
            std::memcpy(av, h_av + i * VT, (size_t)VT * 4);
            std::memcpy(dv, h_dv + i * 8, 32);
            int n_acc = 0;
            while (n_acc < K && av[n_acc] == dv[n_acc + 1]) n_acc++;
            if (nact == 1) single_nacc = n_acc;
            int toks[8], nnew = 0;
            for (int j = 0; j < n_acc; j++) toks[nnew++] = dv[j + 1];
            toks[nnew++] = (n_acc < K) ? av[n_acc] : av[K];
            bool eos = false;
            for (int j = 0; j < nnew; j++) {
                if (slot_ntok[s] >= slot_max[s]) break;
                int t = toks[j];
                slot_ntok[s]++;
                printf("T %lld %d %.2f\n", slot_rid[s], t, now_ms() - slot_t0[s]);
                if (t == EOST) { eos = true; break; }
            }
            int newlen, next_anchor;
            if (n_acc < K) {
                newlen = slot_ctxv[s] + 1 + n_acc;
                slot_pkeep[s] = n_acc + 1;
                slot_pp0[s] = slot_ctxv[s];
                next_anchor = av[n_acc];
            } else {
                newlen = slot_ctxv[s] + 1 + K;
                next_anchor = av[K];
            }
            if (!CS[s].quant) {
                ld_encode(CS[s], slot_ctxv[s], newlen - slot_ctxv[s], cs);
                CK(cudaStreamSynchronize(cs));
            }
            slot_ctxv[s] = newlen;
            slot_anchor[s] = next_anchor;
            if (eos) finish_slot(s, "stop");
            else if (slot_ntok[s] >= slot_max[s]) finish_slot(s, "length");
        }
        if (dynlog) fprintf(stderr, "DYN round=%d nact=%d K=%d VT=%d T=%d nacc=%d\n", rounds, nact, K, VT, Ttot, single_nacc);
        if (dynk && nact == 1) {
            // canonical apol=2 windowed adaptive update (uses K old = K of this round)
            int Kold = K;
            win_buf[win_pos] = single_nacc; win_pos = (win_pos + 1) & 63; if (win_cnt < 64) win_cnt++;
            int hc = 0, hw = win_cnt < hi_win ? win_cnt : hi_win;
            for (int t = 0; t < hw; t++) { int v = win_buf[(win_pos - 1 - t + 64) & 63]; if (v >= Kold - hi_ge) hc++; }
            int sum = 0, mx = 0;
            for (int t = 0; t < win_n; t++) { int v = win_buf[(win_pos - 1 - t + 64) & 63]; sum += v; if (v > mx) mx = v; }
            if (hc >= hi_cnt_th && Kadapt < KMAX) { Kadapt++; win_pos = 0; win_cnt = 0; }
            else if (win_cnt >= win_n && (double)sum / win_n <= lo_mean && mx <= drop_max && Kadapt > KMIN) { Kadapt--; win_pos = 0; win_cnt = 0; }
            if (dynlog) fprintf(stderr, "DYN_ADAPT round=%d n_acc=%d K=%d->%d\n", rounds, single_nacc, Kold, Kadapt);
        }
        rounds++;
        fflush(stdout);
    }
    for (int s = 0; s < N; s++)
        if (slot_rid[s] != 0) finish_slot(s, "eof");
    if (prof && rounds > 0) {
        printf("LDSNTIME per-round ms: draft %.3f state %.3f verify %.3f head %.3f argmax %.3f enc %.3f sync %.3f head+enc %.3f sum %.3f wall %.3f rounds=%d\n",
               p_draft / rounds, p_state / rounds, p_ver / rounds, p_head / rounds, p_arg / rounds,
               p_enc / rounds, p_sync / rounds, (p_head + p_arg + p_enc + p_sync) / rounds,
               (p_draft + p_state + p_ver + p_head + p_arg + p_enc + p_sync) / rounds, p_wall / rounds, rounds);
        if (g_rounds > 0)
            printf("LDSNTIME_GRAPH graph_rounds=%lld graph_gpu_ms=%.3f graph_wall_ms=%.3f graph_on=%d\n",
                   g_rounds, p_graph / g_rounds, p_wall / rounds, graph_on);
        fflush(stdout);
    }
    printf("GRAPHSTATS on=%d g1_build=%lld g1_launch=%lld gb_build=%lld gb_launch=%lld gh_build=%lld gh_launch=%lld gf_build=%lld gf_launch=%lld g_rounds=%lld fallbacks=%lld\n",
           graph_on, g1_builds, g1_launches, gb_builds, gb_launches, gh_builds, gh_launches, gf_builds, gf_launches, g_rounds, g_fallbacks);
    fflush(stdout);
    printf("BS_EXIT rounds=%d\n", rounds);
    if (pfx_en) {
        size_t b = 0, pin = 0, nf = 0;
        std::vector<std::string> uf;
        for (auto& e : pfx.es) {
            if (!e.valid) continue;
            b += e.bytes; pin += e.cap;
            bool seen = false;
            for (auto& f : uf) if (f == e.fam) { seen = true; break; }
            if (!seen) uf.push_back(e.fam);
        }
        nf = uf.size();
        fprintf(stderr, "[pfx] summary hits=%lld misses=%lld caps=%lld evicts=%lld reallocs=%lld bytes=%zu pinned=%zu entries=%zu fams=%zu\n",
                pfx.hits, pfx.misses, pfx.caps, pfx.evicts, pfx.reallocs, b, pin, (size_t)pfx_cap_n, nf);
        CK(cudaDeviceSynchronize());
        for (auto& e : pfx.es) {
            if (e.ev) { cudaEventSynchronize(e.ev); cudaEventDestroy(e.ev); e.ev = nullptr; }
            if (e.hbuf) { cudaFreeHost(e.hbuf); e.hbuf = nullptr; e.cap = 0; }
        }
    }
    fflush(stdout);
    CK(cudaStreamDestroy(cs));
    return 0;
}
