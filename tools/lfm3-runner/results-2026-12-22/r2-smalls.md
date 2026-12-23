# round-2 smalls: attn-prep fold, conv fusion, post tree/ILP, embed check

## Deliverables (this dir, local VII /home/neil/share/lfm3-runner/w2/smalls)
- `lfm3_spec.cu` — patched canonical base (all changes in spec; no canonical paths edited)
- `patch_lfm3_spec.diff` — unified diff vs canonical `/home/neil/share/lfm3-runner/lfm3_spec.cu`
- `make_ld.py`, `patch_make_ld.diff` — local copy differs from canonical ONLY in input/output
  directory paths AND anchor #4's two `k_post_batch<<<T, 512...` -> `256` lines (needed because
  the spec launch changed). `make_mix.py` differs only in path.
- `lfm3_ld.cu`, `lfm3_mix.cu` — regenerated with the local scripts.
- `lfm3-mix-w2` — built binary (same file also at remote
  `/home/neil/qengine-src-w2/smalls/lfm3-mix-w2`; md5 15cbba116a1c3a68b9bdf94bc6958270).
- Probe sources kept as evidence: `probe_post_conv.cu`, `probe_attn.cu`, `probe_modes2.cu`,
  `probe_prep.cu`, `probe_post128.cu`, `probe_embed.cu`, `probe_conv2.cu`.

## What changed in lfm3_spec.cu
1. **Conv T<=8: new `k_conv_small`** (grid 8x256, one launch per conv layer instead of
   `k_conv_par` + `k_conv_state`). Each thread prefetches all T rows' (A,C,B) pf floats into
   registers up front (3*8 loads) to expose MLP on the 8-block grid, then runs the exact same
   sequential hist/conv/gating arithmetic and state update as prefill, also writing
   `g_gflog[t*HID+d]` for verify rollback. `k_conv_prefill` got a `gflog` parameter (used by
   `OLDCONV=1` diagnostics; previously OLDCONV omitted gflog and would have broken rollback).
   T>8 prefill still uses `k_conv_par`+`k_conv_state`.
2. **Attn prep folded into `k_attn_mma<SMALL>` for T<=8**; no `k_attn_prep_batch` launch in
   verify. One warp per token (`tok=warp<T`): lane l holds original prep dims l, l+32, l+64,
   l+96, and 5 `shfl_down` levels on the four values reproduce the 128-thread rmsnorm reduction
   tree bit-exactly. Norms stay in registers (no shared roundtrip), rope runs per lane (two
   pairs) with no barriers; single end-of-prologue sync. Current-chunk K/V live in shared
   `kcur/vcur` and are patched into the K/V tiles only on the last tile (`has_cur` uniform
   branch; history tiles run the original vectorized path); only blocks `h%4==0` write the
   global KV cache. `sc` is 8 rows for SMALL and score rows g+8 are skipped (unused for T<=8).
   q/k rope uses the exact SASS rounding of canonical `k_attn_prep_batch` (see negatives below):
   minus `fma(x0,c, -rn(x1*s))`, plus `fma(x0,s, rn(x1*c))`. T>8 prefill uses
   `k_attn_mma<false>` (unchanged math) + separate prep.
3. **`k_post_batch` 512x4 -> 256x2x4 bit-exact tree emulation**: thread (owarp,l16) holds
   original warp owarp lanes l16 (chunk A) and l16+16 (chunk B); `sA+sB` reproduces the o=16
   shuffle level, then width-16 shfl_down 8,4,2,1; `ws[owarp]` order and sequential `ws[0..15]`
   block sum unchanged. Prefetch/vectorization from round 1 kept. Both pref_chunk launches
   changed to 256 threads (make_ld anchor updated).
4. Diagnostic env gates added (off by default): `NOCONVSMALL`, `NOFUSEATTN` for A/B isolation;
   `OLDCONV`, `OLDATTN` still work.
5. Embed: no kernel change beyond round 1; the ~22-28us LDPPROF outlier is an ungraphed
   first-event/host-launch artifact (probe_embed: graph avg 2.14us, b2b stream 2.42us, single
   cold event 7.07us for T=5).

## Bit-exactness gates (all verified)
- Unit probes (new vs canonical kernels, bitwise memcmp):
  - conv `k_conv_small` vs `k_conv_par+k_conv_state`: 0 diffs y/state/gflog for T=1,4,5,8.
  - attn fused vs prep+mma: probe_attn 0 diffs out/cache for kind 1/2, T=1,3,5,6,8, p0 0..1500
    (kind1 S=2048, kind2 ring S=512 including wrap).
  - prep prerope values exact; final rope formula 0 q/k/v diffs across 150 random cases
    (probe_modes2 mode1; modes 0/2/3/4/5/6 all failed rare 1-ulp cases).
  - post 256 vs 512: 0 diffs h/x on 3 random T=5 datasets; 128 exact-tree also 0 diffs.
- Full runs m14 (alternating base/final, clean build `lfm3-mix-w2`):
  - prose256: GENMD5 666b765ae1 both; hist 21/17/16/14/20; rounds 88 acc 171.
  - prose128: ce1dedfe8b both; hist 18/8/9/9/6.
  - code128: 0df9584ea6 both; hist 19/13/9/8/5.
  - math128: e452ba0ee7 both; hist 12/8/12/6/8.
  - prose1024: 9dc684a3bf3c both; hist 44/52/34/51/114; rounds 295 acc 729.
  - K=5 prose256: 666b765ae1 both; hist 20/18/11/15/3/16; rounds 83 acc 177.
  - PPL raw_ids_4k_boschunk CH1024: base and final both tokens=4095 chunk=1024
    mean_nll=2.89403 ppl=18.066.
  - PREFCHECK P=11: HASH l1=12e5e528ce03704f l2=388287ee9a70aad1 identical both; argmax MATCH;
    PREFCHECK2 pref-vs-pref ndiff=0.
  - Repeated runs deterministic; CUDA graph capture works for all runs (verify path graphed).

## Measured A/B (clean final vs canonical binary; alternating, m14)
| case | base | final |
|---|---|---|
| prose256 gen256 | 1207.0-1208.1 tok/s (2.41 ms/rd, verify 2.08, 211.9-212.1 ms) | 1213.3-1213.8 tok/s (2.40 ms/rd, verify 2.07, 210.9-211.0 ms) |
| prose128 gen128 | 1078.3 tok/s (2.37 ms/rd) | 1084.7 tok/s (2.36 ms/rd) |
| code128 gen128 | 994.1 tok/s (2.38 ms/rd) | 1001.5 tok/s (2.37 ms/rd) |
| math128 gen128 | 1156.3 tok/s (2.41 ms/rd) | 1165.9 tok/s (2.39 ms/rd) |
| prose1024 gen1024 | 1315.3 tok/s (2.64 ms/rd) | 1319.9 tok/s (2.63 ms/rd) |
| K=5 prose256 | 1264.2 tok/s (2.44 ms/rd, verify 2.11) | 1270.6 tok/s (2.43 ms/rd, verify 2.09) |
Net +0.4-0.7% (~10-15 us/round); acceptance histograms and all outputs identical.

## Graphed pref_chunk timing (authoritative; temporary LD_PBENCH hook, 100 graph launches)
T=5, median of 2 runs, same binary path gated by env:
| p0 (ctx) | off (old conv + old prep/attn, post256) | full | delta | conv-only | fused-attn-only |
|---|---|---|---|---|---|
| 11 | 1792.2 us | 1775.5 us | -16.7 us (-0.93%) | -11.1 us | -3.3 us |
| 311 | 1922.2 us | 1909.8 us | -12.4 us (-0.64%) | -10.8 us | -1.1 us |
(off still includes post256; round-1 post512->256 micro delta ~0.07us/call ~3us/round extra
vs stock canonical, so total vs stock is ~15-20us/round.)
LDPPROF ungraphed (stage sums incl host launch/event overhead, gemm noise ±30us; representative):
- VT=5 rep1: base post .205/conv .082/attn .074/prep .053; final post .198/conv .073/attn .100
  (no prep), 180->169 stages.
- VT=5 rep2: base .195/.081/.073/.051; final .198/.068/.100.
- VT=6 rep1: base post .204/conv .084/attn .076/prep .055; final post .191/conv .069/attn .106.
Ungraphed LDPPROF overstates launch-count reductions; graphed PBENCH used for decisions.

## K=5 / T=6 check
k_conv_small supports T=6 (same unrolled 8-slot prefetch, t<T guards), fused attn SMALL T<=8
covers T=6 (probe bit-exact), post256 grid-independent. Full K=5 prose256: +0.5% tok/s,
identical GEN/hist/LDPPROF small-stage scaling (conv avg 6.47 -> 5.30-5.51us; attn+prep
6.82+5.03 -> 9.68-10.05us fused; post noisy ~4.0).

## Honest negatives / notes
1. **Fused attn first attempts were slower in graphed verify**: 128-thread 2-token and 4x64
   token-group prologues cost +4-6us/round vs the separate 20*T-block prep kernel (fused
   prologue serialized token prep in 16 blocks). Rewritten as one warp/token with no barriers,
   now -1..-3us/round.
2. **Bit-exactness trap found via hist drift**: old vs new rope rounding differed only at rare
   bf16 rounding boundaries. Canonical prep PTX has `mul.f32; mul.f32; sub.f32`, but ptxas
   contracts the first mul+sub into FFMA in SASS; explicit `__fsub_rn(__fmul_rn...)` prevented
   that and caused 1-ulp drift (target GEN hash stayed identical, but acceptance hist changed
   rounds 295/acc729 -> 296/acc728). Matching exact FMA contractions
   (`__fmaf_rn(x0,c,-__fmul_rn(x1,s))`, `__fmaf_rn(x0,s,__fmul_rn(x1,c))`) fixes it; verified
   by full hist and 150-case probe.
3. Conv weight transpose `[7][HID]` gave no gain (28KB weights stay L2-resident; cold/warm
   probe equal) -> not implemented.
4. Post 128-thread exact-tree variant is bit-identical and ~0.1us faster in 2/3 micro reps
   (2.50 vs 2.53us launch-avg), within noise -> kept 256-thread version.
5. LDPPROF gemm stages vary run-to-run by ~30us (libqengine unchanged); total stage sums are
   only indicative. Embed ~22us is a profiling artifact (see probe_embed).
